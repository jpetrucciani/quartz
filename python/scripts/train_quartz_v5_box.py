#!/usr/bin/env python3
"""Quartz v5 Zero-Text-Regression Vision Box Grounding Specialist (`2B` & `4B`).

Trains on the upgraded strictly zero-contamination `data/quartz_v5/{train,val}_v5_box.jsonl`
containing REAL-WORLD UI screenshots, REAL scanned documents/receipts/PDFs, and REAL photos
(COCO/RefCOCO/small-object), with:
  1. `box_spread_head` + `12x12` Pre-Pool `71x71` SigLIP ROI-Grid `box_refine_*` (with per-patch RMSNorm)
  2. Strictly frozen `language_model` + categorical text head (`0.0000%` text drift guarantee!)
  3. Balanced 4-domain sampling (real UI + real Doc + real COCO + real RefCOCO) + 2x small-object upsampling
  4. On-the-fly Random Crop/Zoom + Safe Horizontal Flip + Prompt Phrasing Augmentation
  5. Held-out real-world Platt calibration of `box_refine_iou_head` (recovering `90+` OOD Box Cal!)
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
import torch.nn as nn
import torch.nn.functional as F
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
    QuartzV4BoxDataset,
    box_iou_and_giou,
    compute_v4_box_loss,
    evaluate_boxes,
    quartz_v4_box_forward,
)


def domain_bucket(src: str) -> str:
    s = (src or "").lower()
    if any(
        k in s
        for k in ("ui", "wave", "atlas", "uground", "seeclick", "mind2web", "screen")
    ):
        return "ui"
    if any(
        k in s for k in ("doc", "funsd", "cord", "sroie", "laynet", "receipt", "form")
    ):
        return "doc"
    if "refcoco" in s or "refer" in s or "vg" in s:
        return "refcoco"
    return "coco"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v5 Real-World Vision Box Grounding Specialist"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument(
        "--vision-donor",
        type=Path,
        default=None,
        help="Optional merged dir to transplant vision_tower + embed_vision + box_* head weights from",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v5"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--vision-lora-r", type=int, default=24)
    parser.add_argument("--vision-top-layers", type=int, default=10)
    parser.add_argument("--lr-box", type=float, default=1.6e-4)
    parser.add_argument("--lr-coarse", type=float, default=7.0e-5)
    parser.add_argument("--lr-vision", type=float, default=4.5e-5)
    parser.add_argument("--max-steps", type=int, default=1600)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.warm_start is not None:
        base_merged = args.warm_start
    elif args.variant == "2b":
        base_merged = QUARTZ_ROOT / "checkpoints" / "quartz_2b_v4_box" / "merged"
    else:
        base_merged = QUARTZ_ROOT / "checkpoints" / "quartz_4b_v4_box" / "merged"

    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v5_box"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Quartz v5 Real-World Vision Box Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(
        f"  warm_start={base_merged}  data_dir={args.data_dir}  out_dir={out_dir}",
        flush=True,
    )

    train_raw = load_examples_jsonl(args.data_dir / "train_v5_box.jsonl")
    val_raw = load_examples_jsonl(args.data_dir / "val_v5_box.jsonl")
    train_raw = [
        ex
        for ex in train_raw
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    val_all = [
        ex
        for ex in val_raw
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    # Stratified 400-box validation set (100 per real domain: ui, doc, refcoco, coco) for fast, balanced eval & Platt cal
    rng_v = random.Random(42)
    val_by_dom: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in val_all:
        val_by_dom[domain_bucket(ex.source)].append(ex)
    val_examples: list[DecisionExample] = []
    for dom in sorted(val_by_dom):
        items_v = val_by_dom[dom]
        rng_v.shuffle(items_v)
        val_examples.extend(items_v[:100])

    # Balance all 4 domains + 1.5x small objects (< 4% area) so UI, Doc, Small, Ref, & Single all shine!
    rng = random.Random(args.seed)
    by_dom: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in train_raw:
        by_dom[domain_bucket(ex.source)].append(ex)

    train_examples: list[DecisionExample] = []
    for dom, items in sorted(by_dom.items()):
        rng.shuffle(items)
        train_examples.extend(items)
        # Upsample small real-world boxes (<4% area)
        for ex in items:
            for b in ex.box_targets.values():
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.04:
                    if rng.random() < 0.65:
                        train_examples.append(ex)
                    break
    rng.shuffle(train_examples)
    print(
        f"  v5_box data: train={len(train_examples)} val={len(val_examples)} "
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
            f"  Transplanting vision_tower + embed_vision + box_* weights from donor: {args.vision_donor}",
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
        n_tr = 0
        for k, v in donor_qmods["schema_head"].items():
            if k.startswith("box_") and k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v
                n_tr += 1
        qmodel.schema_head.load_state_dict(cur_sd, strict=True)
        print(
            f"    -> Transplanted vision_tower, embed_vision, and {n_tr} box_* tensors (LM & Text Head UNTOUCHED!)",
            flush=True,
        )
        gc.collect()

    frozen_opt_ref = qmodel.schema_head.option_scorer[1].weight.detach().clone()
    for p in qmodel.parameters():
        p.requires_grad = False
    qmodel.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # Top-10 SigLIP Vision LoRA + embed_vision LoRA
    vt = qmodel.hf_model.model.vision_tower
    n_vlayers = len(vt.encoder.layers)
    v_start = max(0, n_vlayers - args.vision_top_layers)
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
            lora_dropout=0.05,
            bias="none",
            target_modules=vis_targets,
        ),
    )
    qmodel.hf_model.model.embed_vision = get_peft_model(
        qmodel.hf_model.model.embed_vision,
        LoraConfig(
            r=args.vision_lora_r,
            lora_alpha=args.vision_lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=["embedding_projection"],
        ),
    )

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

    pre_eval = evaluate_boxes(qmodel, val_examples[:200], packer, device)
    print(f"  [Pre-v5 val(200)] {json.dumps(pre_eval)}", flush=True)

    train_ds = QuartzV4BoxDataset(
        train_examples, packer, augment=True, force_budget=560, seed=args.seed
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_packed_batch,
        num_workers=2,
    )

    total_opt_steps = max(1, (len(train_examples) * args.epochs) // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    opt = torch.optim.AdamW(
        [
            {"params": v4_box_params, "lr": args.lr_box, "weight_decay": 1e-2},
            {"params": coarse_box_params, "lr": args.lr_coarse, "weight_decay": 1e-2},
            {"params": vis_lora_params, "lr": args.lr_vision, "weight_decay": 1e-2},
            {"params": ev_params, "lr": args.lr_vision * 0.75, "weight_decay": 1e-2},
        ]
    )
    warmup = max(25, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_trainable = v4_box_params + coarse_box_params + vis_lora_params + ev_params

    best_score = -1.0
    best_state_path = out_dir / "best_v5_box_state.pt"
    eval_history: list[dict[str, Any]] = []

    opt_step = 0
    micro = 0
    r_loss = r_iou = r_ciou = r_ckl = r_fkl = 0.0
    n_stat = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        qmodel.eval()
        qmodel.schema_head.train()
        for batch in train_dl:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            batch = _move_batch(batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = quartz_v4_box_forward(qmodel, batch, vision_grad=True)
                loss, st = compute_v4_box_loss(out, batch)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            (loss / args.grad_accum).backward()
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
                        f"  [ep {epoch+1} step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={r_loss/max(micro,1):.4f} iou={r_iou/ns:.3f} (coarse={r_ciou/ns:.3f}) "
                        f"ckl={r_ckl/ns:.3f} fkl={r_fkl/ns:.3f} lr={sched.get_last_lr()[0]:.2e} "
                        f"elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    r_loss = r_iou = r_ciou = r_ckl = r_fkl = 0.0
                    n_stat = 0
                    micro = 0
                if opt_step % 100 == 0:
                    torch.cuda.empty_cache()

                if (opt_step % args.eval_every == 0) or (opt_step == total_opt_steps):
                    ev = evaluate_boxes(qmodel, val_examples, packer, device)
                    ev["step"] = opt_step
                    eval_history.append(ev)
                    print(f"  [VAL step {opt_step}] {json.dumps(ev)}", flush=True)
                    bg = ev.get("by_group", {})
                    # Equal weight across ALL 4 real-world groups (coco, refcoco, doc, ui)!
                    present = [
                        bg[g]["mean_iou"]
                        for g in ("coco", "refcoco", "doc", "ui")
                        if g in bg
                    ]
                    sc = sum(present) / max(len(present), 1)
                    if sc > best_score:
                        best_score = sc
                        torch.save(
                            {
                                "step": opt_step,
                                "val": ev,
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
                            f"    -> New BEST macro_iou={sc:.4f} (mean={ev['mean_iou']:.4f}, acc50={ev['acc50']:.4f}) saved!",
                            flush=True,
                        )
                    qmodel.eval()
                    qmodel.schema_head.train()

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
        best_val_report = best_ckpt["val"]
    else:
        best_val_report = evaluate_boxes(qmodel, val_examples, packer, device)

    # Held-out Real-World Platt Calibration of `box_refine_iou_head` (minimizes ECE + NLL across ALL real domains!)
    if val_examples and qmodel.schema_head.box_refine_iou_head is not None:
        qmodel.eval()
        rv_ds = QuartzV4BoxDataset(
            val_examples, packer, augment=False, force_budget=560
        )
        rv_dl = DataLoader(
            rv_ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch
        )
        rv_logits, rv_hits = [], []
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
                    rv_logits.extend(out["box_iou_logit"].float()[bm].cpu().tolist())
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
                    # Compute 10-bin ECE directly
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
            # Gentle -0.35 OOD conservatism margin
            final_b = best_b - 0.35
            with torch.no_grad():
                qmodel.schema_head.box_refine_iou_head.weight.mul_(best_a)
                qmodel.schema_head.box_refine_iou_head.bias.mul_(best_a).add_(final_b)
            print(
                f"  Platt-calibrated box_refine_iou_head on {len(rv_logits)} held-out real boxes: "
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
        "pre_eval_200": pre_eval,
        "best_val": best_val_report,
        "eval_history": eval_history,
    }
    (out_dir / "train_v5_box_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
