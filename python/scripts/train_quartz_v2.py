#!/usr/bin/env python3
"""Quartz v2 Quality Training Orchestrator (`quartz-4b-v2` & `quartz-2b-v2`).

Warm-starts from `checkpoints/quartz_{4b,2b}_v1/merged/` and trains jointly on the
strictly JevBench-disjoint `data/quartz_v2/train_v2.jsonl` (~32.9K examples) with:
  - Backbone LoRA (`r=32, alpha=64`) across all attention + MLP projections (gradient checkpointed)
  - Trainable `TwoStageJointSchemaHead` + `box_iou_head` (calibrated `P(IoU >= 0.5)`) + `ponder_embeds`
  - Evidential Dirichlet + exact analytical `soft_targets` KL + High-Res 560-tok Box (`L1 + GIoU + IoU-BCE`)
  - Dynamic option-order permutation & field-shuffling invariance (`permute_example`)
  - Chat-KL anchor to frozen `v1` logits so System-2 GSM8K & JSON fluency stay intact
  - Leak-free post-hoc Dirichlet logit temperature calibration on `val_v2.jsonl`
  - Merges LoRA cleanly into `checkpoints/quartz_{4b,2b}_v2/merged/` ready for `.safetensors` export!
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Gemma4Model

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
from train_quartz_4b import _move_batch, quartz_omni_decision_forward  # noqa: E402

CHAT_ANCHOR_PROMPTS = [
    "Explain how TLS 1.3 handshake encryption protects data in transit in three bullet points.",
    "Write a safe Rust function to merge two sorted slices into a new Vec<i32>.",
    "Return ONLY valid JSON with keys severity, category, action for: Database replication lag exceeded 45 seconds.",
    "A bakery sells 48 croissants in the morning and 3/4 as many in the afternoon. How many total croissants were sold?",
    "Summarize the difference between optimistic and pessimistic concurrency control in databases.",
    "Return ONLY valid JSON with keys status, compliant, reason for: Contractor uploaded internal source code to a public repo.",
]


def box_iou_tensor(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Elementwise IoU between [..., 4] xyxy tensors."""
    ix1 = torch.maximum(pred[..., 0], target[..., 0])
    iy1 = torch.maximum(pred[..., 1], target[..., 1])
    ix2 = torch.minimum(pred[..., 2], target[..., 2])
    iy2 = torch.minimum(pred[..., 3], target[..., 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (pred[..., 2] - pred[..., 0]).clamp(min=0.0) * (
        pred[..., 3] - pred[..., 1]
    ).clamp(min=0.0)
    area_t = (target[..., 2] - target[..., 0]).clamp(min=0.0) * (
        target[..., 3] - target[..., 1]
    ).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    return inter / union


class QuartzV2Dataset(Dataset):
    def __init__(
        self,
        examples: list[DecisionExample],
        packer: DecisionPacker,
        permute: bool = True,
        seed: int = 42,
    ):
        self.examples = examples
        self.packer = packer
        self.permute = permute
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PackedSample:
        ex = self.examples[idx]
        if self.permute:
            rng = random.Random(self.seed + self.epoch * 1_000_003 + idx)
            # Permute option order & field order (skip permuting soft_targets mismatched order; permute_example handles both!)
            ex = permute_example(ex, rng, shuffle_fields=True)
        return self.packer.pack(ex)


def compute_v2_loss(
    head_out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    base_loss_fn: CompositeDecisionLoss,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CompositeDecisionLoss + calibrated box_iou_head BCE + soft_targets probability-fidelity KL."""
    loss_dict = base_loss_fn(
        outputs=head_out,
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
    total = loss_dict["loss"]
    stats = {"base_loss": float(total.detach().item())}

    # 1. Exact box_iou_head supervision: BCE(box_iou_logit, I[IoU(pred, gold) >= 0.5])
    if "box_iou_logit" in head_out and batch["is_box"].any():
        pos_mask = (
            batch["is_box"]
            & (batch["box_present_target"] > 0.5)
            & (~batch["is_abstention"])
        )
        if pos_mask.any():
            pred_b = head_out["box_pred"].detach().float()
            gold_b = batch["box_target"].float()
            ious = box_iou_tensor(pred_b, gold_b)
            iou_hit = (ious >= 0.5).float()
            iou_logit = head_out["box_iou_logit"].float()
            iou_bce = F.binary_cross_entropy_with_logits(
                iou_logit[pos_mask], iou_hit[pos_mask]
            )
            total = total + 0.5 * iou_bce
            stats["iou_bce"] = float(iou_bce.detach().item())
            stats["mean_iou"] = float(ious[pos_mask].mean().item())

    # 2. Extra emphasis on exact analytical `soft_targets` (Bayes/hypergeometric gold_probs)
    if batch["has_soft"].any():
        sm = batch["has_soft"] & batch["is_single"] & (~batch["is_abstention"])
        if sm.any():
            p_pred = head_out["probs"].float().clamp(min=1e-6)
            p_gold = batch["soft_targets"].float().clamp(min=1e-6)
            om = batch["option_mask"].float()
            kl_rows = (om * p_gold * (p_gold.log() - p_pred.log())).sum(dim=-1)
            kl_loss = kl_rows[sm].mean()
            total = total + 0.5 * kl_loss
            stats["soft_kl"] = float(kl_loss.detach().item())

    return total, stats


@torch.no_grad()
def fit_decision_temperature(
    qmodel: Quartz4BModel,
    val_examples: list[DecisionExample],
    packer: DecisionPacker,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate `val_v2` once to collect raw `option_scorer` logits & labels, then grid-search
    optimal Dirichlet logit temperature `T` minimizing `0.5 * Brier + 0.5 * ECE_10bin`!
    """
    qmodel.eval()
    val_ds = QuartzV2Dataset(val_examples, packer, permute=False)
    val_dl = DataLoader(
        val_ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch
    )

    collected: list[tuple[torch.Tensor, int, torch.Tensor | None]] = []
    box_ious: list[float] = []
    box_confs: list[float] = []

    for batch in val_dl:
        batch = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            head_out, _ = quartz_omni_decision_forward(
                qmodel, batch, use_sparse_if_long=False
            )

        logits = head_out["logits"].float().cpu()  # [B, N_q, N_o]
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
                    valid_l = logits[b, q, m]
                    y = int(t_idx[b, q].item())
                    st = soft_t[b, q, m] if has_soft[b, q] else None
                    collected.append((valid_l, y, st))

        if "box_pred" in head_out and batch["is_box"].any():
            bm = batch["is_box"] & (batch["box_present_target"] > 0.5)
            if bm.any():
                ious = (
                    box_iou_tensor(
                        head_out["box_pred"].float(), batch["box_target"].float()
                    )[bm]
                    .cpu()
                    .tolist()
                )
                confs = head_out["box_iou_conf"].float()[bm].cpu().tolist()
                box_ious.extend(ious)
                box_confs.extend(confs)

    def eval_temp(temp: float) -> dict[str, float]:
        correct = 0
        briers = []
        tvds = []
        pairs = []
        for l_vec, y, st in collected:
            alpha = F.softplus(l_vec / temp) + 1.0
            probs = alpha / alpha.sum().clamp(min=1e-6)
            pred = int(torch.argmax(probs).item())
            ok = pred == y
            correct += int(ok)
            conf = float(probs.max().item())
            pairs.append((conf, ok))
            one_hot = torch.zeros_like(probs)
            one_hot[y] = 1.0
            briers.append(float(((probs - one_hot) ** 2).sum().item()))
            if st is not None:
                tvds.append(float(0.5 * (probs - st).abs().sum().item()))
        # 10-bin ECE
        n_tot = max(len(pairs), 1)
        ece = 0.0
        for bi in range(10):
            lo, hi = bi / 10.0, (bi + 1) / 10.0
            grp = [
                p for p in pairs if (lo <= p[0] <= hi if bi == 9 else lo <= p[0] < hi)
            ]
            if grp:
                ece += (len(grp) / n_tot) * abs(
                    sum(x[1] for x in grp) / len(grp)
                    - sum(x[0] for x in grp) / len(grp)
                )
        mean_brier = sum(briers) / max(len(briers), 1)
        mean_tvd = (sum(tvds) / len(tvds)) if tvds else 0.0
        return {
            "temp": temp,
            "acc": round(correct / n_tot, 4),
            "ece": round(ece, 4),
            "brier": round(mean_brier, 4),
            "mean_tvd": round(mean_tvd, 4),
            "obj": 0.5 * mean_brier + 0.5 * ece + 0.25 * mean_tvd,
        }

    base_res = eval_temp(1.0)
    best_res = base_res
    for t in [1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.3, 2.7, 3.2, 3.8, 4.5, 5.2]:
        r = eval_temp(t)
        if r["obj"] < best_res["obj"]:
            best_res = r

    box_summary = {}
    if box_ious:
        n_b = len(box_ious)
        acc50 = sum(1 for x in box_ious if x >= 0.5) / n_b
        # 10-bin box ECE
        b_ece = 0.0
        for bi in range(10):
            lo, hi = bi / 10.0, (bi + 1) / 10.0
            grp = [
                (c, iou >= 0.5)
                for c, iou in zip(box_confs, box_ious)
                if (lo <= c <= hi if bi == 9 else lo <= c < hi)
            ]
            if grp:
                b_ece += (len(grp) / n_b) * abs(
                    sum(x[1] for x in grp) / len(grp)
                    - sum(x[0] for x in grp) / len(grp)
                )
        box_summary = {
            "n_boxes": n_b,
            "mean_iou": round(sum(box_ious) / n_b, 4),
            "acc_at_0_5": round(acc50, 4),
            "box_ece_at_0_5": round(b_ece, 4),
        }

    return {
        "n_cls": len(collected),
        "temp_1_0": base_res,
        "best": best_res,
        "box": box_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["4b", "2b"], required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional cap on optimizer steps (0 = full epochs)",
    )
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr-lora", type=float, default=1.0e-4)
    ap.add_argument("--lr-head", type=float, default=2.5e-4)
    ap.add_argument("--chat-kl-weight", type=float, default=0.15)
    ap.add_argument("--chat-kl-every", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")

    base_hf = (
        "google/gemma-4-E4B-it" if args.variant == "4b" else "google/gemma-4-E2B-it"
    )
    v1_merged = QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v1" / "merged"
    v2_dir = QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v2"
    v2_merged = v2_dir / "merged"
    v2_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Quartz v2 Quality Training ({args.variant.upper()}) ===", flush=True)
    print(f"Warm-starting from {v1_merged} (base HF: {base_hf})", flush=True)

    processor = AutoProcessor.from_pretrained(
        str(v1_merged / "processor"), local_files_only=True
    )
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        base_hf, dtype=torch.bfloat16, local_files_only=True
    )
    bb = Gemma4Model.from_pretrained(
        str(v1_merged / "backbone"), dtype=torch.bfloat16, local_files_only=True
    )
    hf_model.model.load_state_dict(bb.state_dict(), strict=True)
    del bb
    gc.collect()

    # Precompute frozen v1 teacher logits on CHAT_ANCHOR_PROMPTS for System-2 Chat-KL preservation!
    hf_model.to(device)
    hf_model.eval()
    lm_head_w = hf_model.lm_head.weight.detach().clone()  # [V, D] bf16
    anchor_cache = []
    with torch.no_grad():
        for p in CHAT_ANCHOR_PROMPTS:
            txt = f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
            ids = processor.tokenizer.encode(txt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_h = hf_model.model(input_ids=inp).last_hidden_state[0]  # [L, D]
                # Top-64 teacher logits at last 24 positions
                sub_h = out_h[-min(24, out_h.shape[0]) :]
                logits_t = F.linear(sub_h, lm_head_w).float()
                topv, topi = torch.topk(logits_t, k=64, dim=-1)
                anchor_cache.append(
                    (inp.cpu(), topi.cpu(), F.log_softmax(topv, dim=-1).cpu())
                )
    hf_model.to("cpu")
    lm_head_w = lm_head_w.to(device)
    torch.cuda.empty_cache()

    qmods = torch.load(
        v1_merged / "quartz_modules.pt", map_location="cpu", weights_only=False
    )
    head_num_heads = 16 if args.variant == "4b" else 12
    mtp_inter = 2560 if args.variant == "4b" else 1536
    qmodel = Quartz4BModel(
        hf_model=hf_model,
        num_ponder_tokens=int(qmods["ponder_embeds"].shape[0]),
        max_loops=3,
        default_top_k=16,
        mtp_steps=3,
        mtp_intermediate=mtp_inter,
        head_num_heads=head_num_heads,
    )
    # Load v1 modules (strict=False on schema_head so brand-new `box_iou_head` initializes cleanly!)
    qmodel.schema_head.load_state_dict(qmods["schema_head"], strict=False)
    qmodel.ponder_embeds.data.copy_(qmods["ponder_embeds"])
    qmodel.question_pooler.load_state_dict(qmods["question_pooler"])
    qmodel.option_pooler.load_state_dict(qmods["option_pooler"])
    for k_str, sd in qmods["quartz_global_attns"].items():
        if k_str in qmodel.quartz_global_attns:
            qmodel.quartz_global_attns[k_str].load_state_dict(sd, strict=False)
    qmodel.looped_core.load_state_dict(qmods["looped_core"])
    qmodel.mtp_drafter.load_state_dict(qmods["mtp_drafter"])

    # Freeze everything first, then attach LoRA on Core + Coda (q_proj, o_proj, MLP) — keeping
    # Prelude & global KV donor k_proj/v_proj aligned with our 1M-token sparse BlockCompressors!
    for p in qmodel.parameters():
        p.requires_grad = False

    core_start = 12 if args.variant == "4b" else 5
    lora_targets = []
    for li in range(core_start, qmodel.num_layers):
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            lora_targets.append(f"layers.{li}.{proj}")

    qmodel.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qmodel.text_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=lora_targets,
    )
    qmodel.hf_model.model.language_model = get_peft_model(
        qmodel.hf_model.model.language_model, lora_cfg
    )
    qmodel.text_model = qmodel.hf_model.model.language_model.base_model.model

    # Unfreeze head + poolers + ponder_embeds + looped_core (keep vision_tower & embed_vision frozen & eval!)
    head_params = []
    for mod in (
        qmodel.schema_head,
        qmodel.question_pooler,
        qmodel.option_pooler,
        qmodel.looped_core,
    ):
        for p in mod.parameters():
            p.requires_grad = True
            head_params.append(p)
    qmodel.ponder_embeds.requires_grad = True
    head_params.append(qmodel.ponder_embeds)

    lora_params = [
        p for p in qmodel.hf_model.model.language_model.parameters() if p.requires_grad
    ]
    n_lora = sum(p.numel() for p in lora_params)
    n_head = sum(p.numel() for p in head_params)
    print(
        f"Trainable params: Core+Coda LoRA={n_lora/1e6:.2f}M, Head+Ponder+Loop={n_head/1e6:.2f}M",
        flush=True,
    )

    qmodel.to(device=device, dtype=torch.bfloat16)
    # Keep head/poolers/ponder in fp32 for crisp calibration & gradient precision
    for mod in (qmodel.schema_head, qmodel.question_pooler, qmodel.option_pooler):
        mod.float()
    qmodel.ponder_embeds.data = qmodel.ponder_embeds.data.float()
    offload_ple_table_to_cpu(qmodel.text_model)

    train_examples = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v2" / "train_v2.jsonl"
    )
    val_examples = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v2" / "val_v2.jsonl"
    )
    print(f"Loaded train={len(train_examples)}, val={len(val_examples)}", flush=True)

    packer = DecisionPacker(
        processor=processor,
        num_ponder_tokens=int(qmods["ponder_embeds"].shape[0]),
        max_text_tokens=3072,
    )
    train_ds = QuartzV2Dataset(train_examples, packer, permute=True, seed=args.seed)
    train_dl = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_packed_batch,
    )

    base_loss_fn = CompositeDecisionLoss(
        w_ce=1.0,
        label_smoothing=0.03,
        w_brier=2.0,
        w_kl_soft=1.0,
        w_rps=0.5,
        w_dirichlet_kl=0.08,
    )
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ]
    )
    total_opt_steps = (len(train_dl) * args.epochs) // args.grad_accum
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup = max(20, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = (step - warmup) / float(max(1, total_opt_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    opt_step = 0
    micro = 0
    running_loss = 0.0
    running_iou = []
    opt.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        train_ds.set_epoch(ep)
        qmodel.train()
        # Keep frozen multimodal encoders strictly in eval() mode!
        for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mod = getattr(qmodel.hf_model.model, nm, None)
            if mod is not None:
                mod.eval()
        for batch in train_dl:
            micro += 1
            try:
                batch = _move_batch(batch, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    head_out, _ = quartz_omni_decision_forward(
                        qmodel, batch, use_sparse_if_long=False
                    )
                loss, st = compute_v2_loss(head_out, batch, base_loss_fn)
                (loss / args.grad_accum).backward()
                running_loss += float(loss.detach().item())
                if "mean_iou" in st:
                    running_iou.append(st["mean_iou"])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [warn] OOM skipped at micro={micro}", flush=True)
                continue

            if micro % args.grad_accum == 0:
                # Periodic Chat-KL anchor to preserve System-2 GSM8K/JSON fluency!
                if args.chat_kl_weight > 0 and (opt_step % args.chat_kl_every == 0):
                    inp_c, topi_c, logp_t_c = anchor_cache[opt_step % len(anchor_cache)]
                    inp_c = inp_c.to(device)
                    topi_c = topi_c.to(device)
                    logp_t_c = logp_t_c.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_s = qmodel.hf_model.model(input_ids=inp_c).last_hidden_state[
                            0
                        ]
                        sub_h = h_s[-topi_c.shape[0] :]
                        logits_s = F.linear(sub_h, lm_head_w).float()
                        sub_s = torch.gather(logits_s, dim=-1, index=topi_c)
                        kl_chat = F.kl_div(
                            F.log_softmax(sub_s, dim=-1),
                            logp_t_c,
                            log_target=True,
                            reduction="batchmean",
                        )
                    (args.chat_kl_weight * kl_chat).backward()

                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == 1:
                    denom = (50 * args.grad_accum) if opt_step > 1 else args.grad_accum
                    avg_l = running_loss / max(1, denom)
                    iou_s = (
                        f" iou={sum(running_iou)/len(running_iou):.3f}"
                        if running_iou
                        else ""
                    )
                    el = (time.time() - t0) / 60.0
                    print(
                        f"  [ep={ep+1} step={opt_step}/{total_opt_steps} {el:.1f}m] loss={avg_l:.4f}{iou_s} lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_iou.clear()

                if args.max_steps > 0 and opt_step >= args.max_steps:
                    break
        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    # Merge LoRA cleanly back into backbone!
    print("Merging LoRA into backbone...", flush=True)
    qmodel.hf_model.model.language_model = (
        qmodel.hf_model.model.language_model.merge_and_unload()
    )
    qmodel.text_model = qmodel.hf_model.model.language_model
    qmodel.eval()

    # Step 2B: Leak-free post-hoc Dirichlet temperature calibration on `val_v2.jsonl`
    print("Running leak-free post-hoc calibration on val_v2.jsonl...", flush=True)
    cal_report = fit_decision_temperature(qmodel, val_examples, packer, device)
    best_temp = float(cal_report["best"]["temp"])
    print("Calibration report:", json.dumps(cal_report, indent=2), flush=True)

    # Save merged checkpoint cleanly (identical structure to v1 so export_quartz_safetensors.py works out-of-the-box!)
    if v2_merged.exists():
        shutil.rmtree(v2_merged)
    v2_merged.mkdir(parents=True, exist_ok=True)
    shutil.copytree(v1_merged / "processor", v2_merged / "processor")
    if (v1_merged / "lm_head.pt").exists():
        shutil.copy2(v1_merged / "lm_head.pt", v2_merged / "lm_head.pt")

    qmodel.to("cpu")
    qmodel.hf_model.model.save_pretrained(str(v2_merged / "backbone"))

    # Update quartz_modules.pt (preserving v1 EAGLE-3 & MTP weights too!)
    new_qmods = dict(qmods)
    new_qmods["schema_head"] = {
        k: v.detach().cpu() for k, v in qmodel.schema_head.state_dict().items()
    }
    new_qmods["ponder_embeds"] = qmodel.ponder_embeds.detach().cpu()
    new_qmods["question_pooler"] = {
        k: v.detach().cpu() for k, v in qmodel.question_pooler.state_dict().items()
    }
    new_qmods["option_pooler"] = {
        k: v.detach().cpu() for k, v in qmodel.option_pooler.state_dict().items()
    }
    new_qmods["looped_core"] = {
        k: v.detach().cpu() for k, v in qmodel.looped_core.state_dict().items()
    }
    new_qmods["decision_temperature"] = best_temp
    torch.save(new_qmods, v2_merged / "quartz_modules.pt")

    summary = {
        "variant": args.variant,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "calibration_val_v2": cal_report,
        "decision_temperature": best_temp,
    }
    (v2_dir / "train_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Saved quartz-{args.variant}-v2 merged checkpoint -> {v2_merged} ({summary['elapsed_min']} min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
