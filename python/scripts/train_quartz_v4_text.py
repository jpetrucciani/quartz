#!/usr/bin/env python3
"""Quartz v4 Stage 4B: Text Hard-Reasoning Specialist (`2B` & `4B`) with Box-Anchor Protection.

Warm-starts from `checkpoints/quartz_{2b,4b}_v4_box/merged` (which already contains our trained
v4 `box_spread_head` + `12x12` pre-pool `71x71` SigLIP `box_refine_*` + Top-10 SigLIP LoRA!)
and upgrades System-1 text reasoning on:
  - 1,240+ zero-contamination teacher-distilled hard reasoning examples (`temporal_numeric`,
    `long_policy`, `multi_hop`, `ambiguous`, `tradeoff`, `judge_hard`, 2x upsampled!)
  - 2,200 programmatic `v3` hard reasoning examples
  - 3,500 balanced `v2` general/easy/original/probability/adversarial/trap replay
  - 1,000 stratified `v4` box-anchor replay (with `vision_tower`, `embed_vision`, & `schema_head.box_*`
    STRICTLY FROZEN so `language_model` LoRA stays 100% aligned with the v4 vision box head!)
  - Chat-KL anchor every 12 steps (preserving System-2 chat/code quality!)
  - Leak-free `T >= 1.0` Dirichlet calibration on combined `val_v3 + held-out v4_distill_hard`!
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from eval_harness import load_examples_jsonl  # noqa: E402
from head import CompositeDecisionLoss  # noqa: E402
from packer import DecisionPacker, PackedSample, collate_packed_batch  # noqa: E402
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu  # noqa: E402
from schema import DecisionExample, permute_example  # noqa: E402
from train_quartz_4b import _move_batch  # noqa: E402
from train_quartz_v3 import CHAT_ANCHOR_PROMPTS  # noqa: E402
from train_quartz_v4_box import (  # noqa: E402
    box_iou_and_giou,
    compute_v4_box_loss,
    encode_images_with_prepool,
)


class QuartzV4TextDataset(Dataset):
    def __init__(
        self,
        examples: list[DecisionExample],
        packer: DecisionPacker,
        permute: bool = True,
        seed: int = 2026,
    ):
        self.examples = examples
        self.packer = packer
        self.permute = permute
        self.seed = seed

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PackedSample:
        ex = self.examples[idx]
        if self.permute and not ex.box_targets:
            rng = random.Random(self.seed + idx * 1000003 + random.randint(0, 999999))
            ex = permute_example(ex, rng)
        return self.packer.pack(ex)


def quartz_v4_omni_forward(
    qmodel: Quartz4BModel,
    batch: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Full omni forward with frozen vision (no_grad) + pre-pool 71x71 support + trainable LM LoRA."""
    device = next(qmodel.schema_head.parameters()).device
    head_dtype = next(qmodel.schema_head.parameters()).dtype
    input_ids = batch["input_ids"].to(device)
    samples: list[PackedSample] = batch["samples"]
    B, _ = input_ids.shape

    bb = qmodel.hf_model.model
    cfg = qmodel.hf_model.config
    lm = bb.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )

    image_mask = input_ids == cfg.image_token_id
    video_mask = input_ids == cfg.video_token_id
    audio_mask = input_ids == cfg.audio_token_id
    multimodal_mask = image_mask | video_mask | audio_mask

    llm_input_ids = torch.where(
        multimodal_mask, cfg.text_config.pad_token_id, input_ids
    )
    inputs_embeds = base_lm.embed_tokens(llm_input_ids)

    per_layer_inputs = None
    if base_lm.hidden_size_per_layer_input:
        per_layer_inputs = base_lm.get_per_layer_inputs(llm_input_ids, inputs_embeds)

    pixel_values = batch.get("pixel_values")
    image_position_ids = batch.get("image_position_ids")
    prepool_vision_hidden = prepool_vision_coords = prepool_vision_mask = (
        prepool_vision_grid_hw
    ) = None
    if pixel_values is not None and image_position_ids is not None:
        with torch.no_grad():
            proj_splits, prepool_list, coords_list, grid_hw_list = (
                encode_images_with_prepool(
                    bb,
                    pixel_values.to(device=device, dtype=inputs_embeds.dtype),
                    image_position_ids.to(device=device),
                    vision_grad=False,
                )
            )
            image_features = torch.cat(proj_splits, dim=0).to(
                device=device, dtype=inputs_embeds.dtype
            )
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_features
        )
        max_np = max(p.shape[0] for p in prepool_list)
        d_vis = prepool_list[0].shape[-1]
        prepool_vision_hidden = torch.zeros(
            (B, max_np, d_vis), device=device, dtype=head_dtype
        )
        prepool_vision_coords = torch.zeros(
            (B, max_np, 2), device=device, dtype=head_dtype
        )
        prepool_vision_mask = torch.zeros((B, max_np), device=device, dtype=torch.bool)
        prepool_vision_grid_hw = torch.ones((B, 2), device=device, dtype=torch.long)
        img_cursor = 0
        for b, s in enumerate(samples):
            if s.image_token_span is not None and img_cursor < len(prepool_list):
                pp = prepool_list[img_cursor].to(dtype=head_dtype)
                pc = coords_list[img_cursor].to(dtype=head_dtype)
                gh_p, gw_p = grid_hw_list[img_cursor]
                np_b = pp.shape[0]
                prepool_vision_hidden[b, :np_b] = pp
                prepool_vision_coords[b, :np_b] = pc
                prepool_vision_mask[b, :np_b] = True
                prepool_vision_grid_hw[b, 0] = gh_p
                prepool_vision_grid_hw[b, 1] = gw_p
                img_cursor += 1

    if qmodel.num_ponder_tokens > 0:
        ponder_cast = qmodel.ponder_embeds.to(device=device, dtype=inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.clone()
        for b, s in enumerate(samples):
            if s.ponder_positions:
                pos_t = torch.tensor(
                    s.ponder_positions, dtype=torch.long, device=device
                )
                inputs_embeds[b, pos_t] = ponder_cast[: len(s.ponder_positions)]

    lm_out = lm(
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        attention_mask=batch["attention_mask"].to(device),
        use_cache=False,
    )
    hidden = lm_out.last_hidden_state.to(dtype=head_dtype)
    D = hidden.shape[-1]

    max_state = max(s.state_span[1] - s.state_span[0] for s in samples)
    max_q = batch["question_mask"].shape[1]
    max_o = batch["option_mask"].shape[2]

    state_hidden = torch.zeros((B, max_state, D), device=device, dtype=head_dtype)
    state_mask = torch.zeros((B, max_state), device=device, dtype=torch.bool)
    question_slots = torch.zeros((B, max_q, D), device=device, dtype=head_dtype)
    option_slots = torch.zeros((B, max_q, max_o, D), device=device, dtype=head_dtype)

    has_img = any(s.image_token_span is not None for s in samples)
    image_token_hidden = image_token_coords = image_token_mask = None
    if has_img:
        mi = max(
            (s.image_token_span[1] - s.image_token_span[0]) if s.image_token_span else 0
            for s in samples
        )
        image_token_hidden = torch.zeros(
            (B, max(mi, 1), D), device=device, dtype=head_dtype
        )
        image_token_coords = torch.zeros(
            (B, max(mi, 1), 2), device=device, dtype=head_dtype
        )
        image_token_mask = torch.zeros((B, max(mi, 1)), device=device, dtype=torch.bool)

    has_txt = any(s.text_token_span is not None for s in samples)
    text_token_hidden = text_token_mask = None
    if has_txt:
        mt = max(
            (s.text_token_span[1] - s.text_token_span[0]) if s.text_token_span else 0
            for s in samples
        )
        text_token_hidden = torch.zeros(
            (B, max(mt, 1), D), device=device, dtype=head_dtype
        )
        text_token_mask = torch.zeros((B, max(mt, 1)), device=device, dtype=torch.bool)

    for b, s in enumerate(samples):
        st_a, st_b = s.state_span
        state_hidden[b, : st_b - st_a] = hidden[b, st_a:st_b]
        state_mask[b, : st_b - st_a] = True

        if has_img and s.image_token_span is not None:
            ia, ib = s.image_token_span
            ilen = ib - ia
            image_token_hidden[b, :ilen] = hidden[b, ia:ib]
            image_token_mask[b, :ilen] = True
            gh, gw = s.image_grid_hw if s.image_grid_hw is not None else (1, ilen)
            idx_t = torch.arange(ilen, device=device)
            gy = torch.clamp(idx_t // max(gw, 1), max=max(gh - 1, 0))
            gx = idx_t % max(gw, 1)
            image_token_coords[b, :ilen, 0] = (gx.float() + 0.5) / max(gw, 1)
            image_token_coords[b, :ilen, 1] = (gy.float() + 0.5) / max(gh, 1)

        if has_txt and s.text_token_span is not None:
            ta, tb = s.text_token_span
            text_token_hidden[b, : tb - ta] = hidden[b, ta:tb]
            text_token_mask[b, : tb - ta] = True

        for q, (qa, qb) in enumerate(s.question_spans):
            question_slots[b, q] = qmodel.question_pooler.pool_span(hidden[b, qa:qb])
            for o, (oa, ob) in enumerate(s.option_spans[q]):
                option_slots[b, q, o] = qmodel.option_pooler.pool_span(hidden[b, oa:ob])

    return qmodel.schema_head(
        evidence_hidden=state_hidden,
        question_slots=question_slots,
        option_slots=option_slots,
        evidence_mask=state_mask,
        question_mask=batch["question_mask"].to(device),
        option_mask=batch["option_mask"].to(device),
        image_token_hidden=image_token_hidden,
        image_token_coords=image_token_coords,
        image_token_mask=image_token_mask,
        prepool_vision_hidden=prepool_vision_hidden,
        prepool_vision_coords=prepool_vision_coords,
        prepool_vision_mask=prepool_vision_mask,
        prepool_vision_grid_hw=prepool_vision_grid_hw,
        text_token_hidden=text_token_hidden,
        text_token_mask=text_token_mask,
    )


@torch.no_grad()
def evaluate_and_calibrate_text(
    qmodel: Quartz4BModel,
    val_general: list[DecisionExample],
    val_hard: list[DecisionExample],
    packer: DecisionPacker,
    device: torch.device,
) -> dict[str, Any]:
    qmodel.eval()
    combined = [(ex, False) for ex in val_general] + [(ex, True) for ex in val_hard]
    ds = QuartzV4TextDataset([x[0] for x in combined], packer, permute=False)
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch)

    rows_gen: list[tuple[torch.Tensor, int, torch.Tensor | None]] = []
    rows_hard: list[tuple[torch.Tensor, int, torch.Tensor | None]] = []
    box_ious: list[float] = []

    for (_, is_h), batch in zip(combined, dl):
        batch = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = quartz_v4_omni_forward(qmodel, batch)
        logits = out["logits"].float().cpu()
        opt_mask = batch["option_mask"].cpu()
        is_single = batch["is_single"].cpu()
        t_idx = batch["target_idx"].cpu()
        soft_t = batch["soft_targets"].cpu()
        has_soft = batch["has_soft"].cpu()
        B, N_q, _ = logits.shape
        for b in range(B):
            for q in range(N_q):
                if is_single[b, q] and int(t_idx[b, q].item()) >= 0:
                    m = opt_mask[b, q]
                    item = (
                        logits[b, q, m],
                        int(t_idx[b, q].item()),
                        soft_t[b, q, m] if has_soft[b, q] else None,
                    )
                    (rows_hard if is_h else rows_gen).append(item)
        if "box_pred" in out and batch["is_box"].any():
            bm = batch["is_box"] & (batch["box_present_target"] > 0.5)
            if bm.any():
                iou, _ = box_iou_and_giou(
                    out["box_pred"].float(), batch["box_target"].float()
                )
                box_ious.extend(iou[bm].cpu().tolist())

    def score_rows(
        rows: list[tuple[torch.Tensor, int, torch.Tensor | None]], temp: float
    ) -> dict[str, float]:
        if not rows:
            return {"n": 0, "acc": 0.0, "ece": 0.0, "brier": 0.0}
        correct = 0
        briers, pairs = [], []
        for l_vec, y, _ in rows:
            alpha = F.softplus(l_vec / temp) + 1.0
            probs = alpha / alpha.sum().clamp(min=1e-6)
            ok = int(torch.argmax(probs).item()) == y
            correct += int(ok)
            pairs.append((float(probs.max().item()), ok))
            oh = torch.zeros_like(probs)
            oh[y] = 1.0
            briers.append(float(((probs - oh) ** 2).sum().item()))
        n = len(pairs)
        ece = 0.0
        for bi in range(10):
            lo, hi = bi / 10.0, (bi + 1) / 10.0
            grp = [
                p for p in pairs if (lo <= p[0] <= hi if bi == 9 else lo <= p[0] < hi)
            ]
            if grp:
                ece += (len(grp) / n) * abs(
                    sum(x[1] for x in grp) / len(grp)
                    - sum(x[0] for x in grp) / len(grp)
                )
        return {
            "n": n,
            "acc": round(correct / n, 4),
            "ece": round(ece, 4),
            "brier": round(sum(briers) / n, 4),
        }

    all_rows = rows_gen + rows_hard
    best_temp = 1.0
    best_obj = 1e9
    best_all = {}
    for t in [1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.3, 2.7]:
        rg = score_rows(rows_gen, t)
        rh = score_rows(rows_hard, t)
        ra = score_rows(all_rows, t)
        # Weight hard calibration heavily so JevBench Hard ECE stays <= 0.15!
        obj = 0.4 * ra["brier"] + 0.35 * rh["ece"] + 0.25 * rg["ece"]
        if obj < best_obj:
            best_obj = obj
            best_temp = t
            best_all = {"temp": t, "general": rg, "hard_distill": rh, "combined": ra}

    return {
        "best": best_all,
        "at_t1": {
            "general": score_rows(rows_gen, 1.0),
            "hard_distill": score_rows(rows_hard, 1.0),
        },
        "anchor_box_mean_iou": (
            round(sum(box_ious) / max(len(box_ious), 1), 4) if box_ious else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v4 Stage 4B Text Hard-Reasoning Specialist"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument(
        "--distill-jsonl",
        type=Path,
        default=QUARTZ_ROOT / "data" / "quartz_v4" / "distilled_hard_text.jsonl",
    )
    parser.add_argument(
        "--v3-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v3"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr-lang", type=float, default=3.5e-5)
    parser.add_argument("--lr-head", type=float, default=1.5e-4)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_merged = args.warm_start or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v4_box" / "merged"
    )
    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v4"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Quartz v4 Stage 4B Text Hard-Reasoning Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(f"  warm_start={base_merged}  out_dir={out_dir}", flush=True)

    # 1. Load distilled hard text & hold out 10% stratified for validation/calibration
    distilled = load_examples_jsonl(args.distill_jsonl)
    rng = random.Random(42)
    by_fam: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in distilled:
        by_fam[ex.source or "unk"].append(ex)
    distill_train: list[DecisionExample] = []
    distill_val: list[DecisionExample] = []
    for fam, items in sorted(by_fam.items()):
        rng.shuffle(items)
        vn = max(10, len(items) // 10)
        distill_val.extend(items[:vn])
        distill_train.extend(items[vn:])

    # 2. Load v3 text + box anchor replay
    v3_train = load_examples_jsonl(args.v3_dir / "train_v3.jsonl")
    v3_val = load_examples_jsonl(args.v3_dir / "val_v3.jsonl")

    prog_hard = [
        ex
        for ex in v3_train
        if not ex.box_targets and (ex.source or "").startswith("v3_prog")
    ]
    gen_text = [
        ex
        for ex in v3_train
        if not ex.box_targets
        and not (ex.source or "").startswith("v3_prog")
        and not ex.image_path
        and not ex.audio_path
        and not ex.video_path
    ]
    box_all = [
        ex
        for ex in v3_train
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    rng.shuffle(gen_text)
    rng.shuffle(box_all)

    # Balanced Stage 4B mix: 87% text reasoning + 13% box anchor!
    train_examples = distill_train * 2 + prog_hard + gen_text[:3500] + box_all[:1000]
    rng.shuffle(train_examples)
    val_gen_text = [
        ex
        for ex in v3_val
        if not ex.box_targets
        and not ex.image_path
        and not ex.audio_path
        and not ex.video_path
    ][:400]
    val_anchor_boxes = [
        ex
        for ex in v3_val
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ][:60]
    print(
        f"  Dataset: distill_train={len(distill_train)}x2, prog_hard={len(prog_hard)}, "
        f"gen_replay={min(len(gen_text),3500)}, box_anchor={min(len(box_all),1000)} -> total={len(train_examples)}",
        flush=True,
    )
    print(
        f"  Val: distill_val={len(distill_val)}, val_gen_text={len(val_gen_text)}, val_anchor_boxes={len(val_anchor_boxes)}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(
        str(base_merged / "processor"), local_files_only=True
    )
    packer = DecisionPacker(
        processor=processor, num_ponder_tokens=4, max_text_tokens=768
    )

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

    # Precompute Chat-KL anchor logits (preserving System-2 chat!)
    hf_model.to(device)
    hf_model.eval()
    lm_head_w_gpu = hf_model.lm_head.weight.detach()
    anchor_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for p in CHAT_ANCHOR_PROMPTS:
            txt = f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
            ids = processor.tokenizer.encode(txt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_h = hf_model.model(input_ids=inp).last_hidden_state[0]
                sub_h = out_h[-min(24, out_h.shape[0]) :]
                logits_t = F.linear(sub_h, lm_head_w_gpu).float()
                topv, topi = torch.topk(logits_t, k=64, dim=-1)
                anchor_cache.append(
                    (inp.cpu(), topi.cpu(), F.log_softmax(topv, dim=-1).cpu())
                )
    lm_head_w_cpu = hf_model.lm_head.weight.detach().cpu().clone()
    hf_model.to("cpu")
    torch.cuda.empty_cache()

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
    qmodel.schema_head.load_state_dict(qmods["schema_head"], strict=True)
    qmodel.ponder_embeds.data.copy_(qmods["ponder_embeds"])
    qmodel.question_pooler.load_state_dict(qmods["question_pooler"])
    qmodel.option_pooler.load_state_dict(qmods["option_pooler"])
    for k_str, sd in qmods["quartz_global_attns"].items():
        if k_str in qmodel.quartz_global_attns:
            qmodel.quartz_global_attns[k_str].load_state_dict(sd, strict=False)
    qmodel.looped_core.load_state_dict(qmods["looped_core"])
    qmodel.mtp_drafter.load_state_dict(qmods["mtp_drafter"])

    for p in qmodel.parameters():
        p.requires_grad = False

    # Core+Coda Language LoRA ONLY (vision_tower, embed_vision, & schema_head.box_* STRICTLY FROZEN!)
    core_start = 12 if args.variant == "4b" else 5
    lang_targets = []
    for li in range(core_start, qmodel.num_layers):
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            lang_targets.append(f"layers.{li}.{proj}")

    qmodel.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qmodel.text_model.enable_input_require_grads()
    lang_lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=lang_targets,
    )
    qmodel.hf_model.model.language_model = get_peft_model(
        qmodel.hf_model.model.language_model, lang_lora_cfg
    )
    qmodel.text_model = qmodel.hf_model.model.language_model.base_model.model

    # Unfreeze ONLY non-box head params + poolers + ponder_embeds!
    box_prefixes = (
        "box_q_proj.",
        "box_k_proj.",
        "box_mlp.",
        "box_iou_head.",
        "box_spread_head.",
        "box_refine_q.",
        "box_refine_k.",
        "box_refine_v.",
        "box_refine_mlp.",
        "box_refine_iou_head.",
    )
    head_params = []
    for pname, p in qmodel.schema_head.named_parameters():
        if not pname.startswith(box_prefixes):
            p.requires_grad = True
            head_params.append(p)
    for mod in (qmodel.question_pooler, qmodel.option_pooler):
        for p in mod.parameters():
            p.requires_grad = True
            head_params.append(p)
    qmodel.ponder_embeds.requires_grad = True
    head_params.append(qmodel.ponder_embeds)

    lang_lora_params = [
        p for p in qmodel.hf_model.model.language_model.parameters() if p.requires_grad
    ]

    qmodel.to(device)
    qmodel.mtp_drafter.to("cpu")
    offload_ple_table_to_cpu(qmodel.text_model)
    qmodel.schema_head.float()
    qmodel.question_pooler.float()
    qmodel.option_pooler.float()
    torch.cuda.empty_cache()

    print(
        f"  Trainable: lang_lora={sum(p.numel() for p in lang_lora_params)/1e6:.2f}M, "
        f"text_head={sum(p.numel() for p in head_params)/1e6:.2f}M | vision & box_v4 = FROZEN!",
        flush=True,
    )

    pre_eval = evaluate_and_calibrate_text(
        qmodel, val_gen_text[:100] + val_anchor_boxes[:20], distill_val, packer, device
    )
    print(f"  [Pre-4B eval] {json.dumps(pre_eval)}", flush=True)

    train_ds = QuartzV4TextDataset(train_examples, packer, permute=True, seed=args.seed)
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
            {"params": lang_lora_params, "lr": args.lr_lang, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-2},
        ]
    )
    warmup = max(20, int(0.06 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    base_loss_fn = CompositeDecisionLoss()
    all_trainable = lang_lora_params + head_params

    opt_step = 0
    micro = 0
    r_loss = 0.0
    t_start = time.time()

    for epoch in range(args.epochs):
        qmodel.train()
        for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mod = getattr(qmodel.hf_model.model, nm, None)
            if mod is not None:
                mod.eval()

        for batch in train_dl:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            batch = _move_batch(batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = quartz_v4_omni_forward(qmodel, batch)
                if batch["is_box"].any() and not batch["is_single"].any():
                    # Pure box anchor: keep LM aligned with frozen v4 box head!
                    loss, _ = compute_v4_box_loss(out, batch)
                    loss = 0.4 * loss
                else:
                    ld = base_loss_fn(
                        outputs=out,
                        option_mask=batch["option_mask"],
                        question_mask=batch["question_mask"],
                        is_single=batch["is_single"],
                        is_ordinal=batch["is_ordinal"],
                        target_idx=batch["target_idx"],
                        soft_targets=batch["soft_targets"],
                        has_soft=batch["has_soft"],
                        is_multi=batch["is_multi"],
                        multi_targets=batch["multi_targets"],
                        is_abstention=batch["is_abstention"],
                        is_time_span=batch["is_time_span"],
                        time_present_target=batch["time_present_target"],
                        time_start_target=batch["time_start_target"],
                        time_end_target=batch["time_end_target"],
                        is_box=batch["is_box"],
                        box_present_target=batch["box_present_target"],
                        box_target=batch["box_target"],
                        is_text_span=batch["is_text_span"],
                        text_present_target=batch["text_present_target"],
                        text_start_target=batch["text_start_target"],
                        text_end_target=batch["text_end_target"],
                    )
                    loss = ld["loss"]
                    if batch["has_soft"].any():
                        sm = (
                            batch["has_soft"]
                            & batch["is_single"]
                            & (~batch["is_abstention"])
                        )
                        if sm.any():
                            p_pred = out["probs"].float().clamp(min=1e-6)
                            p_gold = batch["soft_targets"].float().clamp(min=1e-6)
                            om = batch["option_mask"].float()
                            kl_s = (
                                (om * p_gold * (p_gold.log() - p_pred.log()))
                                .sum(dim=-1)[sm]
                                .mean()
                            )
                            loss = loss + 0.6 * kl_s

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            r_loss += float(loss.detach().item())
            micro += 1

            if micro % args.grad_accum == 0:
                if opt_step % 12 == 0 and anchor_cache:
                    a_inp, a_topi, a_tlogp = anchor_cache[
                        (opt_step // 12) % len(anchor_cache)
                    ]
                    a_inp = a_inp.to(device)
                    a_tlogp = a_tlogp.to(device)
                    uniq_ids, inv_idx = torch.unique(a_topi, return_inverse=True)
                    sub_w = lm_head_w_cpu[uniq_ids].to(
                        device=device, dtype=torch.bfloat16
                    )
                    inv_idx = inv_idx.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lm_a = qmodel.hf_model.model.language_model
                        base_a = (
                            lm_a.base_model.model
                            if hasattr(lm_a, "base_model")
                            else lm_a
                        )
                        emb_a = base_a.embed_tokens(a_inp)
                        ple_a = (
                            base_a.get_per_layer_inputs(a_inp, emb_a)
                            if base_a.hidden_size_per_layer_input
                            else None
                        )
                        out_a = lm_a(
                            inputs_embeds=emb_a, per_layer_inputs=ple_a, use_cache=False
                        ).last_hidden_state[0]
                        sub_a = out_a[-a_topi.shape[0] :]
                        logits_u = F.linear(sub_a, sub_w).float()
                        sel_s = F.log_softmax(
                            torch.gather(logits_u, -1, inv_idx), dim=-1
                        )
                        kl_chat = (a_tlogp.exp() * (a_tlogp - sel_s)).sum(dim=-1).mean()
                        (0.15 * kl_chat).backward()

                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    el = time.time() - t_start
                    eta_m = (el / opt_step) * max(total_opt_steps - opt_step, 0) / 60.0
                    print(
                        f"  [ep {epoch+1} step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={r_loss/max(micro,1):.4f} lr={sched.get_last_lr()[0]:.2e} "
                        f"elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    r_loss = 0.0
                    micro = 0

    print(
        "\nRunning full Stage 4B evaluation & leak-free T >= 1.0 calibration...",
        flush=True,
    )
    cal = evaluate_and_calibrate_text(
        qmodel, val_gen_text + val_anchor_boxes, distill_val, packer, device
    )
    print(json.dumps(cal, indent=2), flush=True)
    best_temp = float(cal["best"]["temp"])

    print(f"\nMerging Language LoRA and saving -> {merged_dir} ...", flush=True)
    qmodel.hf_model.model.language_model = (
        qmodel.hf_model.model.language_model.merge_and_unload()
    )
    qmodel.text_model = qmodel.hf_model.model.language_model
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
    new_qmods["ponder_embeds"] = qmodel.ponder_embeds.detach().cpu()
    new_qmods["question_pooler"] = {
        k: v.cpu() for k, v in qmodel.question_pooler.state_dict().items()
    }
    new_qmods["option_pooler"] = {
        k: v.cpu() for k, v in qmodel.option_pooler.state_dict().items()
    }
    new_qmods["decision_temperature"] = best_temp
    torch.save(new_qmods, merged_dir / "quartz_modules.pt")

    summary = {
        "variant": args.variant,
        "warm_start": str(base_merged),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "pre_eval": pre_eval,
        "calibration": cal,
        "decision_temperature": best_temp,
    }
    (out_dir / "train_v4_text_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir} (decision_temperature={best_temp})", flush=True)


if __name__ == "__main__":
    main()
