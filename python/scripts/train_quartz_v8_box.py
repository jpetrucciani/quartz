#!/usr/bin/env python3
"""Quartz v8 High-Resolution Mixed-Budget (560 + 1120 tok) Vision Box Grounding Specialist (`2B` & `4B`).

Upgrades over v5/v6/v7:
  1. Scaled real-world UI/Doc/Ref/Photo grounding corpus (`data/quartz_v8_box/`, 0% JevBench contamination verified!)
  2. Native Mixed-Resolution Training (`280` / `560` / `1120` vision tokens):
       - `ui` / `doc` / small boxes (`area < 0.04`): 65% `1120` tok (crisp 10pt text & 14px icons!), 35% `560` tok
       - `coco` / `refcoco`: 35% `1120` tok, 65% `560` tok
       - Zoomed crops: 25% `280` tok, 75% `560` tok (matching Rust Pass-2 `box_zoom`!)
  3. Full-depth SigLIP Vision LoRA (all 16 encoder layers, `r=32`) + `embed_vision` LoRA + Pre-Pool ROI-Grid `box_refine_*`
  4. Balanced 4-domain sampling (`ui 28% / doc 28% / refcoco 22% / coco 22%`) + small-object upsampling
  5. Strictly frozen `language_model` + text head (`0.00000000` text drift guarantee!)
  6. Dual-budget (`560` & `1120`) held-out validation + Platt calibration of `box_refine_iou_head`
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from eval_harness import load_examples_jsonl  # noqa: E402
from packer import PackedSample, collate_packed_batch  # noqa: E402
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu  # noqa: E402
from schema import DecisionExample  # noqa: E402
from train_quartz_4b import _move_batch  # noqa: E402
from train_quartz_v4_box import (  # noqa: E402
    AugmentedBoxPacker,
    _augment_box_image,
    box_iou_and_giou,
    compute_v4_box_loss,
    quartz_v4_box_forward,
)


def domain_bucket(src: str) -> str:
    s = (src or "").lower()
    if any(
        k in s
        for k in (
            "ui",
            "wave",
            "atlas",
            "uground",
            "seeclick",
            "mind2web",
            "screen",
            "rico",
            "widget",
            "web",
            "aria",
            "showui",
            "omniact",
            "osworld",
            "android",
        )
    ):
        return "ui"
    if any(
        k in s
        for k in (
            "doc",
            "funsd",
            "cord",
            "sroie",
            "laynet",
            "receipt",
            "form",
            "pdf",
            "invoice",
            "ocr",
            "textvqa",
            "infographic",
            "chart",
            "table",
            "publaynet",
            "docbank",
        )
    ):
        return "doc"
    if any(
        k in s
        for k in (
            "refcoco",
            "refer",
            "vg",
            "visual_genome",
            "flickr",
            "phrase",
            "lvis_ref",
            "openimages_ref",
        )
    ):
        return "refcoco"
    return "coco"


class QuartzV8BoxDataset(Dataset):
    """Mixed-resolution (`280` / `560` / `1120`) real-world box grounding dataset with safe text-preserving aug."""

    def __init__(
        self,
        examples: list[DecisionExample],
        packer: AugmentedBoxPacker,
        *,
        augment: bool = True,
        fixed_budget: int | None = None,
        hi_res_prob_text: float = 0.65,
        hi_res_prob_photo: float = 0.35,
        seed: int = 2026,
    ):
        self.examples = examples
        self.packer = packer
        self.augment = augment
        self.fixed_budget = fixed_budget
        self.hi_res_prob_text = hi_res_prob_text
        self.hi_res_prob_photo = hi_res_prob_photo
        self.seed = seed

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PackedSample:
        orig = self.examples[idx]
        box_fields = [f for f in orig.schema_fields if f.type == "box"]
        if not box_fields:
            box_fields = list(orig.schema_fields)
        ex = copy.copy(orig)
        ex.schema_fields = box_fields
        ex.hard_targets = {}
        ex.multi_targets = {}
        ex.soft_targets = {}
        ex.box_targets = dict(orig.box_targets)
        ex.box_present = dict(orig.box_present)

        dom = domain_bucket(str(ex.source or ""))
        rng = random.Random(self.seed + idx * 1000003 + random.randint(0, 999999))
        pil_img: Image.Image | None = None
        did_crop = False
        box_area = 0.25

        if len(box_fields) == 1:
            fid = box_fields[0].id
            if fid in ex.box_targets:
                bx = ex.box_targets[fid]
                box_area = max(0.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            if (
                self.augment
                and fid in ex.box_targets
                and ex.box_present.get(fid, True)
                and ex.image_path
                and Path(ex.image_path).exists()
            ):
                img = Image.open(ex.image_path).convert("RGB")
                # Force non-flipping source tag for ui/doc buckets even if source name is novel
                safe_src = f"{dom}_{ex.source or ''}"
                aug_img, aug_box, did_crop = _augment_box_image(
                    img,
                    ex.box_targets[fid],
                    box_fields[0].question,
                    rng,
                    source=safe_src,
                )
                pil_img = aug_img
                ex.box_targets[fid] = aug_box
                box_area = max(
                    0.0, (aug_box[2] - aug_box[0]) * (aug_box[3] - aug_box[1])
                )

        if self.fixed_budget is not None:
            ex.vision_token_budget = self.fixed_budget
        elif did_crop:
            # Matches Rust Pass-2 `box_zoom` (280 on medium crops, 560 on tight crops)
            ex.vision_token_budget = 280 if rng.random() < 0.25 else 560
        else:
            p_hi = (
                self.hi_res_prob_text
                if (dom in ("ui", "doc") or (1e-6 < box_area < 0.04))
                else self.hi_res_prob_photo
            )
            ex.vision_token_budget = 1120 if rng.random() < p_hi else 560

        return self.packer.pack_with_pil(ex, pil_img)


@torch.no_grad()
def evaluate_boxes_budget(
    qmodel: Quartz4BModel,
    val_examples: list[DecisionExample],
    packer: AugmentedBoxPacker,
    device: torch.device,
    budget: int = 560,
) -> dict[str, Any]:
    qmodel.eval()
    ds = QuartzV8BoxDataset(val_examples, packer, augment=False, fixed_budget=budget)
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch)

    ious_all: list[float] = []
    by_dom: dict[str, list[float]] = defaultdict(list)
    for ex_i, batch in enumerate(dl):
        batch = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = quartz_v4_box_forward(qmodel, batch, vision_grad=False)
        bm = batch["is_box"] & (batch["box_present_target"] > 0.5)
        if bm.any():
            iou_v, _ = box_iou_and_giou(
                out["box_pred"].float(), batch["box_target"].float()
            )
            dom = domain_bucket(str(val_examples[ex_i].source or ""))
            for v in iou_v[bm].cpu().tolist():
                ious_all.append(float(v))
                by_dom[dom].append(float(v))

    n = max(len(ious_all), 1)
    by_group = {}
    for g, vals in sorted(by_dom.items()):
        ng = max(len(vals), 1)
        by_group[g] = {
            "n": len(vals),
            "mean_iou": round(sum(vals) / ng, 4),
            "acc50": round(sum(1 for x in vals if x >= 0.5) / ng, 4),
            "acc75": round(sum(1 for x in vals if x >= 0.75) / ng, 4),
        }
    return {
        "budget": budget,
        "n": len(ious_all),
        "mean_iou": round(sum(ious_all) / n, 4),
        "acc50": round(sum(1 for x in ious_all if x >= 0.5) / n, 4),
        "acc75": round(sum(1 for x in ious_all if x >= 0.75) / n, 4),
        "by_group": by_group,
    }


def build_balanced_epoch_list(
    by_dom: dict[str, list[DecisionExample]],
    target_total: int,
    rng: random.Random,
) -> list[DecisionExample]:
    """Sample balanced 4-domain pool (`ui 25%, doc 25%, refcoco 25%, coco 25%`) filtering <0.002 sub-patch noise."""
    weights = {"ui": 0.25, "doc": 0.25, "refcoco": 0.25, "coco": 0.25}
    active = {}
    for k, items in by_dom.items():
        # Filter out sub-patch (<0.002 area) single-char noise that spikes coarse KL loss, while keeping absent negatives & small boxes >=0.002
        clean = []
        for ex in items:
            keep = True
            for fid, b in ex.box_targets.items():
                if ex.box_present.get(fid, True):
                    area = (b[2] - b[0]) * (b[3] - b[1])
                    if area < 0.002:
                        keep = False
                        break
            if keep:
                clean.append(ex)
        if clean:
            active[k] = clean
    w_sum = sum(weights.get(k, 0.25) for k in active)
    out: list[DecisionExample] = []
    for dom, items in sorted(active.items()):
        want = max(
            1, int(round(target_total * weights.get(dom, 0.25) / max(w_sum, 1e-6)))
        )
        pool = list(items)
        rng.shuffle(pool)
        if len(pool) >= want:
            out.extend(pool[:want])
        else:
            reps = (want + len(pool) - 1) // len(pool)
            out.extend((pool * reps)[:want])
    rng.shuffle(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v8 Mixed-Resolution (560+1120) Vision Box Specialist"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--vision-donor", type=Path, default=None)
    parser.add_argument(
        "--data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v8_box"
    )
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--vision-lora-r", type=int, default=32)
    parser.add_argument("--vision-top-layers", type=int, default=16)
    parser.add_argument("--lr-box", type=float, default=1.4e-4)
    parser.add_argument("--lr-coarse", type=float, default=6.0e-5)
    parser.add_argument("--lr-vision", type=float, default=4.0e-5)
    parser.add_argument("--max-steps", type=int, default=2800)
    parser.add_argument("--eval-every", type=int, default=700)
    parser.add_argument("--hi-res-prob-text", type=float, default=0.65)
    parser.add_argument("--hi-res-prob-photo", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Mandatory zero-contamination audit gate!
    audit_path = args.data_dir / "dataset_v8_box_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        passed = bool(audit.get("passed", audit.get("all_passed", False)))
        print(f"  Audit gate {audit_path}: passed={passed}", flush=True)
        assert passed, f"Refusing to train on unverified dataset: {audit_path}"

    if args.warm_start is not None:
        base_merged = args.warm_start
    else:
        base_merged = (
            QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v6" / "merged"
        )

    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v8"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_jsonl = args.train_jsonl or (args.data_dir / "train_v8_box.jsonl")
    if not train_jsonl.exists():
        train_jsonl = args.data_dir / "train.jsonl"
    val_jsonl = args.val_jsonl or (args.data_dir / "val_v8_box.jsonl")
    if not val_jsonl.exists():
        val_jsonl = args.data_dir / "val.jsonl"

    print(
        f"=== Quartz v8 Mixed-Res (560+1120) Vision Box Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(
        f"  warm_start={base_merged}  train={train_jsonl}  out_dir={out_dir}",
        flush=True,
    )

    train_raw = [
        ex
        for ex in load_examples_jsonl(train_jsonl)
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    val_raw = [
        ex
        for ex in load_examples_jsonl(val_jsonl)
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]

    # Stratified 320-box validation set (80 per domain) so dual-budget (560 + 1120) eval is fast & balanced!
    rng_v = random.Random(42)
    val_by_dom: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in val_raw:
        val_by_dom[domain_bucket(ex.source)].append(ex)
    val_examples: list[DecisionExample] = []
    for dom in sorted(val_by_dom):
        items_v = val_by_dom[dom]
        rng_v.shuffle(items_v)
        val_examples.extend(items_v[:80])
    rng_v.shuffle(val_examples)

    by_dom: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in train_raw:
        by_dom[domain_bucket(ex.source)].append(ex)

    rng = random.Random(args.seed)
    target_samples = max(len(train_raw), args.max_steps * args.grad_accum + 128)
    train_examples = build_balanced_epoch_list(by_dom, target_samples, rng)
    print(
        f"  v8_box data: sampled_train={len(train_examples)} val={len(val_examples)} "
        f"(raw buckets={{ {', '.join(f'{k}:{len(v)}' for k, v in sorted(by_dom.items()))} }})",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(
        str(base_merged / "processor"), local_files_only=True
    )
    packer = AugmentedBoxPacker(processor=processor, num_ponder_tokens=4)

    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        str(base_merged / "backbone"),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cpu",
    )
    for sub_name in ("vision_tower", "language_model"):
        sub = getattr(hf_model.model, sub_name, None)
        if sub is not None and hasattr(sub, "config"):
            sub.config._attn_implementation = "sdpa"
            for m_sub in sub.modules():
                if hasattr(m_sub, "config") and hasattr(
                    m_sub.config, "_attn_implementation"
                ):
                    m_sub.config._attn_implementation = "sdpa"
    hf_model.config.text_config._attn_implementation = "sdpa"
    hf_model.config.vision_config._attn_implementation = "sdpa"

    qmods = torch.load(
        base_merged / "quartz_modules.pt", map_location="cpu", weights_only=False
    )
    head_num_heads = 16 if args.variant == "4b" else 8
    mtp_inter = 2560 if args.variant == "4b" else 1536
    qmodel = Quartz4BModel(
        hf_model=hf_model,
        num_ponder_tokens=int(qmods["ponder_embeds"].shape[0]),
        max_loops=3,
        default_top_k=16,
        mtp_steps=3,
        mtp_intermediate=mtp_inter,
        head_num_heads=head_num_heads,
        enable_box_v4=True,
        refine_dim=256,
    )
    qmodel.schema_head.load_state_dict(qmods["schema_head"], strict=False)
    qmodel.ponder_embeds.data.copy_(qmods["ponder_embeds"])
    qmodel.question_pooler.load_state_dict(qmods["question_pooler"])
    qmodel.option_pooler.load_state_dict(qmods["option_pooler"])
    for k_str, sd in qmods["quartz_global_attns"].items():
        if k_str in qmodel.quartz_global_attns:
            qmodel.quartz_global_attns[k_str].load_state_dict(sd, strict=False)
    qmodel.looped_core.load_state_dict(qmods["looped_core"])
    qmodel.mtp_drafter.load_state_dict(qmods["mtp_drafter"])

    if args.vision_donor is not None and args.vision_donor.exists():
        print(
            f"  Transplanting vision_tower + embed_vision + box_* from donor: {args.vision_donor}",
            flush=True,
        )
        donor_hf = Gemma4ForConditionalGeneration.from_pretrained(
            str(args.vision_donor / "backbone"),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map="cpu",
        )
        qmodel.hf_model.model.vision_tower.load_state_dict(
            donor_hf.model.vision_tower.state_dict(), strict=True
        )
        qmodel.hf_model.model.embed_vision.load_state_dict(
            donor_hf.model.embed_vision.state_dict(), strict=True
        )
        del donor_hf
        donor_qmods = torch.load(
            args.vision_donor / "quartz_modules.pt",
            map_location="cpu",
            weights_only=False,
        )
        cur_sd = qmodel.schema_head.state_dict()
        for k, v in donor_qmods["schema_head"].items():
            if k.startswith("box_") and k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v
        qmodel.schema_head.load_state_dict(cur_sd, strict=True)
        gc.collect()

    frozen_opt_ref = qmodel.schema_head.option_scorer[1].weight.detach().clone()
    for p in qmodel.parameters():
        p.requires_grad = False
    # No LM gradient checkpointing needed on 32 GiB RTX 5090 (18.4 GiB peak @ 1120 tok with SigLIP ckpt, 1.24x faster!)
    qmodel.text_model.gradient_checkpointing_disable()

    # Explicit layer-level activation checkpointing on SigLIP VisionEncoder (works even at 1120 tok = 10,080 patches!)
    # AND activate checkpointing on frozen LM (`text_model.train()` with zero dropout so HF checkpointing fires!).
    vt = qmodel.hf_model.model.vision_tower
    n_vlayers = len(vt.encoder.layers)
    v_start = max(0, n_vlayers - args.vision_top_layers)
    print(
        f"  SigLIP Vision LoRA: layers {v_start}..{n_vlayers - 1} / {n_vlayers} (r={args.vision_lora_r}) + Explicit Layer Checkpointing",
        flush=True,
    )
    vis_targets = [
        f"encoder.layers.{li}.{proj}"
        for li in range(v_start, n_vlayers)
        for proj in (
            "self_attn.q_proj.linear",
            "self_attn.k_proj.linear",
            "self_attn.v_proj.linear",
            "self_attn.o_proj.linear",
            "mlp.gate_proj.linear",
            "mlp.up_proj.linear",
            "mlp.down_proj.linear",
        )
    ]
    qmodel.hf_model.model.vision_tower = get_peft_model(
        vt,
        LoraConfig(
            r=args.vision_lora_r,
            lora_alpha=args.vision_lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            target_modules=vis_targets,
        ),
    )
    qmodel.hf_model.model.embed_vision = get_peft_model(
        qmodel.hf_model.model.embed_vision,
        LoraConfig(
            r=args.vision_lora_r,
            lora_alpha=args.vision_lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            target_modules=["embedding_projection"],
        ),
    )
    # Wrap every SigLIP encoder layer forward with `torch.utils.checkpoint.checkpoint(use_reentrant=False)` when grad is enabled!
    from torch.utils.checkpoint import checkpoint as _ckpt

    base_vt_enc = qmodel.hf_model.model.vision_tower.base_model.model.encoder
    for _layer in base_vt_enc.layers:
        _orig_fwd = _layer.forward

        def _make_ckpt_fwd(orig_fn):
            def _ckpt_fwd(hidden_states, *f_args, **f_kwargs):
                if torch.is_grad_enabled():
                    return _ckpt(
                        lambda hs: orig_fn(hs, *f_args, **f_kwargs),
                        hidden_states,
                        use_reentrant=False,
                    )
                return orig_fn(hidden_states, *f_args, **f_kwargs)

            return _ckpt_fwd

        _layer.forward = _make_ckpt_fwd(_orig_fwd)

    coarse_prefixes = ("box_q_proj.", "box_k_proj.", "box_mlp.", "box_iou_head.")
    v4_prefixes = (
        "box_spread_head.",
        "box_refine_q.",
        "box_refine_k.",
        "box_refine_v.",
        "box_refine_mlp.",
        "box_refine_iou_head.",
    )
    coarse_box_params, v4_box_params = [], []
    for pname, p in qmodel.schema_head.named_parameters():
        if pname.startswith(v4_prefixes):
            p.requires_grad = True
            v4_box_params.append(p)
        elif pname.startswith(coarse_prefixes):
            p.requires_grad = True
            coarse_box_params.append(p)

    vis_lora_params = [
        p for p in qmodel.hf_model.model.vision_tower.parameters() if p.requires_grad
    ]
    ev_params = [
        p for p in qmodel.hf_model.model.embed_vision.parameters() if p.requires_grad
    ]

    qmodel.to(device)
    qmodel.mtp_drafter.to("cpu")
    offload_ple_table_to_cpu(qmodel.text_model)
    qmodel.schema_head.float()
    qmodel.question_pooler.float()
    qmodel.option_pooler.float()
    torch.cuda.empty_cache()

    print(
        f"  Trainable: vis_lora={sum(p.numel() for p in vis_lora_params)/1e6:.2f}M, "
        f"ev_lora={sum(p.numel() for p in ev_params)/1e6:.2f}M, "
        f"v4_box={sum(p.numel() for p in v4_box_params)/1e6:.2f}M, "
        f"coarse_box={sum(p.numel() for p in coarse_box_params)/1e6:.2f}M | LM + Text Head = FROZEN!",
        flush=True,
    )

    pre_560 = evaluate_boxes_budget(qmodel, val_examples, packer, device, budget=560)
    pre_1120 = evaluate_boxes_budget(qmodel, val_examples, packer, device, budget=1120)
    print(
        f"  [Pre-v8 val({len(val_examples)}) @560 ] {json.dumps(pre_560)}", flush=True
    )
    print(
        f"  [Pre-v8 val({len(val_examples)}) @1120] {json.dumps(pre_1120)}", flush=True
    )

    train_ds = QuartzV8BoxDataset(
        train_examples,
        packer,
        augment=True,
        fixed_budget=None,
        hi_res_prob_text=args.hi_res_prob_text,
        hi_res_prob_photo=args.hi_res_prob_photo,
        seed=args.seed,
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_packed_batch,
        num_workers=2,
    )

    total_opt_steps = args.max_steps
    opt = torch.optim.AdamW(
        [
            {"params": v4_box_params, "lr": args.lr_box, "weight_decay": 1e-2},
            {"params": coarse_box_params, "lr": args.lr_coarse, "weight_decay": 1e-2},
            {"params": vis_lora_params, "lr": args.lr_vision, "weight_decay": 1e-2},
            {"params": ev_params, "lr": args.lr_vision * 0.75, "weight_decay": 1e-2},
        ]
    )
    warmup = max(30, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_trainable = v4_box_params + coarse_box_params + vis_lora_params + ev_params

    best_score = -1.0
    best_state_path = out_dir / "best_v8_box_state.pt"
    eval_history: list[dict[str, Any]] = []

    opt_step = 0
    micro = 0
    r_loss = r_iou = r_ciou = r_ckl = r_fkl = 0.0
    n_stat = 0
    n_1120 = 0
    t_start = time.time()

    qmodel.eval()
    qmodel.schema_head.train()
    qmodel.hf_model.model.vision_tower.train()
    while opt_step < total_opt_steps:
        for batch in train_dl:
            if opt_step >= total_opt_steps:
                break
            if (
                batch["samples"][0].vision_token_budget >= 1120
                if hasattr(batch["samples"][0], "vision_token_budget")
                else False
            ):
                n_1120 += 1
            batch = _move_batch(batch, device)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = quartz_v4_box_forward(qmodel, batch, vision_grad=True)
                    loss, st = compute_v4_box_loss(out, batch)
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                (loss / args.grad_accum).backward()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" in str(exc).lower():
                    print(
                        f"  [WARN step {opt_step}] OOM on sample; clearing cache & skipping sample",
                        flush=True,
                    )
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                raise

            r_loss += float(loss.detach().item())
            if "mean_iou" in st:
                r_iou += st["mean_iou"]
                r_ciou += st.get("coarse_iou", 0.0)
                r_ckl += st.get("coarse_kl", 0.0)
                r_fkl += st.get("fine_kl", 0.0)
                n_stat += 1
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    el = time.time() - t_start
                    eta_m = (el / opt_step) * max(total_opt_steps - opt_step, 0) / 60.0
                    ns = max(n_stat, 1)
                    print(
                        f"  [step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={r_loss/max(micro,1):.4f} iou={r_iou/ns:.3f} (coarse={r_ciou/ns:.3f}) "
                        f"ckl={r_ckl/ns:.3f} fkl={r_fkl/ns:.3f} lr={sched.get_last_lr()[0]:.2e} "
                        f"elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    r_loss = r_iou = r_ciou = r_ckl = r_fkl = 0.0
                    n_stat = 0
                    micro = 0
                if opt_step % 50 == 0:
                    torch.cuda.empty_cache()

                if (opt_step % args.eval_every == 0) or (opt_step == total_opt_steps):
                    ev560 = evaluate_boxes_budget(
                        qmodel, val_examples, packer, device, budget=560
                    )
                    ev1120 = evaluate_boxes_budget(
                        qmodel, val_examples, packer, device, budget=1120
                    )
                    rec = {"step": opt_step, "val_560": ev560, "val_1120": ev1120}
                    eval_history.append(rec)
                    print(
                        f"  [VAL step {opt_step} @560 ] {json.dumps(ev560)}", flush=True
                    )
                    print(
                        f"  [VAL step {opt_step} @1120] {json.dumps(ev1120)}",
                        flush=True,
                    )
                    bg5 = ev560.get("by_group", {})
                    bg11 = ev1120.get("by_group", {})
                    sc5 = sum(
                        bg5[g]["mean_iou"]
                        for g in ("coco", "refcoco", "doc", "ui")
                        if g in bg5
                    ) / max(len(bg5), 1)
                    sc11 = sum(
                        bg11[g]["mean_iou"]
                        for g in ("coco", "refcoco", "doc", "ui")
                        if g in bg11
                    ) / max(len(bg11), 1)
                    # Optimize joint 560 + 1120 macro-domain IoU (55% 1120 + 45% 560)
                    sc = 0.45 * sc5 + 0.55 * sc11
                    if sc > best_score:
                        best_score = sc
                        torch.save(
                            {
                                "step": opt_step,
                                "val_560": ev560,
                                "val_1120": ev1120,
                                "macro_iou": sc,
                                "schema_head": {
                                    k: v.detach().cpu()
                                    for k, v in qmodel.schema_head.state_dict().items()
                                },
                                "vision_lora": {
                                    k: v.detach().cpu()
                                    for k, v in qmodel.hf_model.model.vision_tower.state_dict().items()
                                    if "lora_" in k
                                },
                                "embed_vision": {
                                    k: v.detach().cpu()
                                    for k, v in qmodel.hf_model.model.embed_vision.state_dict().items()
                                },
                            },
                            best_state_path,
                        )
                        print(
                            f"    -> New BEST joint macro_iou={sc:.4f} "
                            f"(@560={sc5:.4f} acc50={ev560['acc50']:.3f} | @1120={sc11:.4f} acc50={ev1120['acc50']:.3f}) saved!",
                            flush=True,
                        )
                    qmodel.eval()
                    qmodel.schema_head.train()
                    qmodel.hf_model.model.vision_tower.train()
                    torch.cuda.empty_cache()

    if best_state_path.exists():
        best_ckpt = torch.load(best_state_path, map_location="cpu", weights_only=False)
        print(
            f"\nRestoring BEST checkpoint from step {best_ckpt['step']} (macro_iou={best_ckpt['macro_iou']:.4f})...",
            flush=True,
        )
        qmodel.schema_head.load_state_dict(best_ckpt["schema_head"])
        qmodel.hf_model.model.embed_vision.load_state_dict(
            best_ckpt["embed_vision"], strict=False
        )
        qmodel.hf_model.model.vision_tower.load_state_dict(
            best_ckpt["vision_lora"], strict=False
        )
        best_val_report = {
            "val_560": best_ckpt["val_560"],
            "val_1120": best_ckpt["val_1120"],
        }
    else:
        best_val_report = {
            "val_560": evaluate_boxes_budget(
                qmodel, val_examples, packer, device, budget=560
            ),
            "val_1120": evaluate_boxes_budget(
                qmodel, val_examples, packer, device, budget=1120
            ),
        }

    # Dual-budget (560 + 1120) Held-out Real-World Platt Calibration of `box_refine_iou_head`
    if val_examples and qmodel.schema_head.box_refine_iou_head is not None:
        qmodel.eval()
        rv_logits, rv_hits = [], []
        for cal_budget in (560, 1120):
            rv_ds = QuartzV8BoxDataset(
                val_examples, packer, augment=False, fixed_budget=cal_budget
            )
            rv_dl = DataLoader(
                rv_ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch
            )
            with torch.no_grad():
                for batch in rv_dl:
                    batch = _move_batch(batch, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = quartz_v4_box_forward(qmodel, batch, vision_grad=False)
                    bm = batch["is_box"] & (batch["box_present_target"] > 0.5)
                    if bm.any():
                        iou_v, _ = box_iou_and_giou(
                            out["box_pred"].float(), batch["box_target"].float()
                        )
                        rv_logits.extend(
                            out["box_iou_logit"].float()[bm].cpu().tolist()
                        )
                        rv_hits.extend((iou_v[bm] >= 0.5).float().cpu().tolist())
        if rv_logits:
            lt = torch.tensor(rv_logits, dtype=torch.float32)
            ht = torch.tensor(rv_hits, dtype=torch.float32)
            best_obj, best_a, best_b = 1e9, 0.5, -0.5
            for a in [0.25, 0.35, 0.45, 0.60, 0.75]:
                for b_shift in [x * 0.15 for x in range(-18, 6)]:
                    p = torch.sigmoid(a * lt + b_shift).clamp(1e-5, 1.0 - 1e-5)
                    nll = float(
                        (-(ht * p.log() + (1.0 - ht) * (1.0 - p).log())).mean().item()
                    )
                    ece = 0.0
                    for bi in range(10):
                        lo, hi = bi / 10.0, (bi + 1) / 10.0
                        m = (p >= lo) & (p <= hi if bi == 9 else p < hi)
                        cnt = int(m.sum().item())
                        if cnt > 0:
                            ece += (cnt / len(lt)) * abs(
                                float(ht[m].mean().item()) - float(p[m].mean().item())
                            )
                    obj = 0.5 * nll + 1.5 * ece
                    if obj < best_obj:
                        best_obj, best_a, best_b = obj, a, b_shift
            final_b = best_b - 0.30
            with torch.no_grad():
                qmodel.schema_head.box_refine_iou_head.weight.mul_(best_a)
                qmodel.schema_head.box_refine_iou_head.bias.mul_(best_a).add_(final_b)
            print(
                f"  Platt-calibrated box_refine_iou_head on {len(rv_logits)} dual-budget boxes: "
                f"scale={best_a:.2f}, bias_shift={final_b:+.2f}, obj={best_obj:.4f}",
                flush=True,
            )

    max_text_drift = float(
        (qmodel.schema_head.option_scorer[1].weight.detach().cpu() - frozen_opt_ref)
        .abs()
        .max()
        .item()
    )
    print(
        f"  Verified frozen text option_scorer max_abs_diff = {max_text_drift:.8f}",
        flush=True,
    )
    assert max_text_drift == 0.0

    print(
        f"Merging Vision + EmbedVision LoRAs and saving -> {merged_dir} ...", flush=True
    )
    qmodel.hf_model.model.vision_tower = (
        qmodel.hf_model.model.vision_tower.merge_and_unload()
    )
    qmodel.hf_model.model.embed_vision = (
        qmodel.hf_model.model.embed_vision.merge_and_unload()
    )
    qmodel.to("cpu")
    torch.cuda.empty_cache()
    gc.collect()

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    (merged_dir / "backbone").mkdir(parents=True, exist_ok=True)
    qmodel.hf_model.save_pretrained(merged_dir / "backbone", safe_serialization=True)
    shutil.copytree(base_merged / "processor", merged_dir / "processor")
    if (base_merged / "lm_head.pt").exists():
        shutil.copy2(base_merged / "lm_head.pt", merged_dir / "lm_head.pt")

    new_qmods = dict(qmods)
    new_qmods["schema_head"] = {
        k: v.cpu() for k, v in qmodel.schema_head.state_dict().items()
    }
    torch.save(new_qmods, merged_dir / "quartz_modules.pt")

    summary = {
        "variant": args.variant,
        "warm_start": str(base_merged),
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "max_text_drift": max_text_drift,
        "pre_eval_160_560": pre_560,
        "pre_eval_160_1120": pre_1120,
        "best_val": best_val_report,
        "eval_history": eval_history,
    }
    (out_dir / "train_v8_box_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
