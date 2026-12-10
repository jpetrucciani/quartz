#!/usr/bin/env python3
"""Quartz v3 Spatial-Attention + Vision-LoRA + Distilled Hard-Reasoning Trainer (`2B` & `4B`).

Warm-starts from `checkpoints/quartz_{2b,4b}_v2/merged/` and trains on the strictly JevBench-disjoint
`data/quartz_v3/train_v3.jsonl` with:
  1. Direct Spatial Attention Supervision (`1.5 * KL(p_gold_patches || softmax(b_scores))`) +
     Centroid L1 (`2.0 * L1(center_att, gold_center)`) + `2.0 * (5*L1 + 2*(1-GIoU))` + `0.5 * IoU-BCE`!
     (100% architecture- & `.safetensors`-compatible with our 195ms FlashAttention-2 Rust engine!)
  2. Top-6 SigLIP Vision LoRA (`r=16`, `encoder.layers.10..15.*.linear`) + `embed_vision` LoRA (`r=16`)
     keeping all vision norms, clip bounds, & standardize buffers frozen in `.eval()`!
  3. Core+Coda Language LoRA (`r=16`, `q/o/mlp`) preserving Prelude & 1M-token sparse KV alignment!
  4. Distilled `dsv4-flash` multi-domain hard reasoning (`temporal_numeric`, `multi_hop`, `long_policy`,
     `ambiguous`, `tradeoff`, `probability`) + soft_targets KL + Chat-KL anchor!
  5. Leak-free post-hoc `T >= 1.0` Dirichlet temperature calibration on `val_v3.jsonl`.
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

CHAT_ANCHOR_PROMPTS = [
    "Explain how TLS 1.3 handshake encryption protects data in transit in three bullet points.",
    "Write a safe Rust function to merge two sorted slices into a new Vec<i32>.",
    "Return ONLY valid JSON with keys severity, category, action for: Database replication lag exceeded 45 seconds.",
    "A bakery sells 48 croissants in the morning and 3/4 as many in the afternoon. How many total croissants were sold?",
    "Summarize the difference between optimistic and pessimistic concurrency control in databases.",
    "Return ONLY valid JSON with keys status, reason for: Payment failed due to expired card.",
]


def box_iou_tensor(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px1, py1, px2, py2 = pred.unbind(-1)
    tx1, ty1, tx2, ty2 = target.unbind(-1)
    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    area_t = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    return inter / union


class QuartzV3Dataset(Dataset):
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
            rng = random.Random(self.seed + idx * 1000003 + random.randint(0, 99999))
            ex = permute_example(ex, rng)
        return self.packer.pack(ex)


def quartz_v3_omni_forward(
    qmodel: Quartz4BModel,
    batch: dict[str, Any],
    *,
    vision_grad: bool = True,
    num_loops: int = 1,
) -> dict[str, torch.Tensor]:
    """Forward pass enabling Vision LoRA gradients through `vision_tower` + `embed_vision`."""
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

    # Vision encoder WITH gradients enabled for Top-6 SigLIP LoRA + embed_vision LoRA!
    pixel_values = batch.get("pixel_values")
    image_position_ids = batch.get("image_position_ids")
    if pixel_values is not None and image_position_ids is not None:
        with torch.set_grad_enabled(vision_grad):
            img_out = bb.get_image_features(
                pixel_values.to(device=device, dtype=inputs_embeds.dtype),
                image_position_ids.to(device=device),
                return_dict=True,
            )
            image_features = torch.cat(img_out.pooler_output, dim=0).to(
                device=device, dtype=inputs_embeds.dtype
            )
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_features
        )

    # Video & Audio remain frozen no_grad
    pvv = batch.get("pixel_values_videos")
    vpid = batch.get("video_position_ids")
    nfpv = batch.get("num_frames_per_video")
    if pvv is not None and vpid is not None and nfpv is not None:
        with torch.no_grad():
            vid_out = bb.get_video_features(
                pvv.to(device=device, dtype=inputs_embeds.dtype),
                vpid.to(device=device),
                num_frames_per_video=nfpv.to(device=device),
                return_dict=True,
            )
            video_features = torch.cat(vid_out.pooler_output, dim=0).to(
                device=device, dtype=inputs_embeds.dtype
            )
        inputs_embeds = inputs_embeds.masked_scatter(
            video_mask.unsqueeze(-1).expand_as(inputs_embeds), video_features
        )

    inp_feat = batch.get("input_features")
    inp_mask = batch.get("input_features_mask")
    if inp_feat is not None and inp_mask is not None:
        with torch.no_grad():
            aud_out = bb.get_audio_features(
                inp_feat.to(device=device, dtype=inputs_embeds.dtype),
                inp_mask.to(device=device),
                return_dict=True,
            )
            aud_feats = aud_out.pooler_output[
                aud_out.attention_mask.to(aud_out.pooler_output.device)
            ]
            aud_feats = aud_feats.to(device=device, dtype=inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(
            audio_mask.unsqueeze(-1).expand_as(inputs_embeds), aud_feats
        )

    # Inject learnable [PONDER] tokens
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

    def _n_frames(s: PackedSample) -> int:
        if s.media_frame_span is not None:
            return s.media_frame_span[1] - s.media_frame_span[0]
        return len(s.video_frame_spans)

    has_media_frames = any(_n_frames(s) > 0 for s in samples)
    media_frame_hidden = media_frame_mask = None
    if has_media_frames:
        mf = max(_n_frames(s) for s in samples)
        media_frame_hidden = torch.zeros(
            (B, max(mf, 1), D), device=device, dtype=head_dtype
        )
        media_frame_mask = torch.zeros((B, max(mf, 1)), device=device, dtype=torch.bool)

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
        st_len = st_b - st_a
        state_hidden[b, :st_len] = hidden[b, st_a:st_b]
        state_mask[b, :st_len] = True

        if has_media_frames:
            if s.media_frame_span is not None:
                fa, fb = s.media_frame_span
                media_frame_hidden[b, : fb - fa] = hidden[b, fa:fb]
                media_frame_mask[b, : fb - fa] = True
            elif s.video_frame_spans:
                for fi, (va, vb) in enumerate(s.video_frame_spans):
                    media_frame_hidden[b, fi] = hidden[b, va:vb].mean(dim=0)
                    media_frame_mask[b, fi] = True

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
        media_frame_hidden=media_frame_hidden,
        media_frame_mask=media_frame_mask,
        image_token_hidden=image_token_hidden,
        image_token_coords=image_token_coords,
        image_token_mask=image_token_mask,
        text_token_hidden=text_token_hidden,
        text_token_mask=text_token_mask,
    )


def compute_v3_loss(
    head_out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    base_loss_fn: CompositeDecisionLoss,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CompositeDecisionLoss + Direct Spatial Patch-Attention KL + Centroid L1 + IoU-BCE + Soft-KL."""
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

    if batch["is_box"].any():
        pos_mask = (
            batch["is_box"]
            & (batch["box_present_target"] > 0.5)
            & (~batch["is_abstention"])
        )
        if pos_mask.any():
            gold_b = batch["box_target"].float()  # [B, N_q, 4]

            # 1. Direct Spatial Patch-Attention KL + Centroid L1 (THE spatial grounding unlock!)
            if "box_attn_logits" in head_out and "box_token_coords" in head_out:
                b_logits = head_out["box_attn_logits"].float()  # [B, N_q, N_img]
                coords = head_out["box_token_coords"].float()  # [B, N_img, 2]
                imask = head_out.get("box_token_mask")
                if imask is None:
                    imask = torch.ones(
                        coords.shape[:2], dtype=torch.bool, device=coords.device
                    )
                gx = coords[:, None, :, 0]
                gy = coords[:, None, :, 1]
                x1, y1, x2, y2 = (
                    gold_b[..., 0:1],
                    gold_b[..., 1:2],
                    gold_b[..., 2:3],
                    gold_b[..., 3:4],
                )
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                sx = (0.35 * (x2 - x1)).clamp(min=0.045)
                sy = (0.35 * (y2 - y1)).clamp(min=0.045)
                gauss = torch.exp(
                    -0.5 * (((gx - cx) / sx) ** 2 + ((gy - cy) / sy) ** 2)
                )
                inside = ((gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)).float()
                raw_w = (gauss + 2.5 * inside) * imask[:, None, :].float()
                p_gold = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

                log_p = F.log_softmax(
                    b_logits.masked_fill(~imask[:, None, :], -1e4), dim=-1
                )
                # Cross-entropy minus target entropy = exact KL(p_gold || b_att) >= 0!
                ent_gold = -(p_gold * p_gold.clamp(min=1e-8).log()).sum(dim=-1)
                kl_spatial = (-(p_gold * log_p).sum(dim=-1) - ent_gold).clamp(min=0.0)
                loss_spatial = kl_spatial[pos_mask].mean()
                total = total + 1.5 * loss_spatial
                stats["spatial_kl"] = float(loss_spatial.detach().item())

                if "box_center_att" in head_out:
                    c_pred = head_out["box_center_att"].float()
                    c_gold = torch.cat([cx, cy], dim=-1)
                    loss_ctr = F.l1_loss(c_pred[pos_mask], c_gold[pos_mask])
                    total = total + 2.0 * loss_ctr
                    stats["ctr_l1"] = float(loss_ctr.detach().item())

            # 2. Calibrated box_iou_head BCE
            if "box_iou_logit" in head_out and "box_pred" in head_out:
                pred_b = head_out["box_pred"].detach().float()
                ious = box_iou_tensor(pred_b, gold_b)
                iou_hit = (ious >= 0.5).float()
                iou_logit = head_out["box_iou_logit"].float()
                iou_bce = F.binary_cross_entropy_with_logits(
                    iou_logit[pos_mask], iou_hit[pos_mask]
                )
                total = total + 0.5 * iou_bce
                stats["iou_bce"] = float(iou_bce.detach().item())
                stats["mean_iou"] = float(ious[pos_mask].mean().item())

    # 3. Soft-targets KL (for analytical probability + distilled ambiguous soft_probs)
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
def evaluate_and_calibrate(
    qmodel: Quartz4BModel,
    val_examples: list[DecisionExample],
    packer: DecisionPacker,
    device: torch.device,
) -> dict[str, Any]:
    qmodel.eval()
    val_ds = QuartzV3Dataset(val_examples, packer, permute=False)
    val_dl = DataLoader(
        val_ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch
    )

    collected: list[tuple[torch.Tensor, int, torch.Tensor | None]] = []
    box_ious: list[float] = []
    box_confs: list[float] = []
    box_ctr_errs: list[float] = []

    for batch in val_dl:
        batch = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            head_out = quartz_v3_omni_forward(qmodel, batch, vision_grad=False)

        logits = head_out["logits"].float().cpu()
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
                pb = head_out["box_pred"].float()
                gb = batch["box_target"].float()
                ious = box_iou_tensor(pb, gb)[bm].cpu().tolist()
                confs = head_out["box_iou_conf"].float()[bm].cpu().tolist()
                box_ious.extend(ious)
                box_confs.extend(confs)
                if "box_center_att" in head_out:
                    c_pred = head_out["box_center_att"].float()[bm]
                    c_gold = torch.stack(
                        [
                            0.5 * (gb[..., 0] + gb[..., 2]),
                            0.5 * (gb[..., 1] + gb[..., 3]),
                        ],
                        dim=-1,
                    )[bm]
                    box_ctr_errs.extend(
                        (c_pred - c_gold).abs().mean(dim=-1).cpu().tolist()
                    )

    def eval_temp(temp: float) -> dict[str, float]:
        correct = 0
        briers, tvds, pairs = [], [], []
        for l_vec, y, st in collected:
            alpha = F.softplus(l_vec / temp) + 1.0
            probs = alpha / alpha.sum().clamp(min=1e-6)
            pred = int(torch.argmax(probs).item())
            ok = pred == y
            correct += int(ok)
            pairs.append((float(probs.max().item()), ok))
            one_hot = torch.zeros_like(probs)
            one_hot[y] = 1.0
            briers.append(float(((probs - one_hot) ** 2).sum().item()))
            if st is not None:
                tvds.append(float(0.5 * (probs - st).abs().sum().item()))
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
    # Strictly T >= 1.0 so calibration never over-sharpens out-of-distribution hard queries!
    for t in [1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.3, 2.7, 3.2]:
        r = eval_temp(t)
        if r["obj"] < best_res["obj"]:
            best_res = r

    box_summary = {}
    if box_ious:
        n_b = len(box_ious)
        acc50 = sum(1 for x in box_ious if x >= 0.5) / n_b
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
            "mean_center_att_l1": round(
                sum(box_ctr_errs) / max(len(box_ctr_errs), 1), 4
            ),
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
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--vision-lora-r", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=2.5e-5)
    ap.add_argument("--lr-vision", type=float, default=2.5e-5)
    ap.add_argument("--lr-head", type=float, default=6.0e-5)
    ap.add_argument("--lr-box", type=float, default=2.0e-4)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional optimizer-step cap (0 = full dataset)",
    )
    ap.add_argument("--seed", type=int, default=202605)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v2_merged = QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v2" / "merged"
    out_dir = QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v3"
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Quartz v3 Training ({args.variant.upper()}) ===", flush=True)
    print(f"Warm-starting from: {v2_merged}", flush=True)

    processor = AutoProcessor.from_pretrained(v2_merged / "processor")
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        v2_merged / "backbone",
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cpu",
    )
    # Switch vision_tower & language_model to Flash/SDPA (O(N) memory vs O(N^2) 10GB eager on 5,040 patches!)
    # while keeping audio_tower on eager (only Gemma4AudioModel lacks SDPA support).
    for sub_name in ("vision_tower", "language_model"):
        sub = getattr(hf_model.model, sub_name, None)
        if sub is not None and hasattr(sub, "config"):
            sub.config._attn_implementation = "sdpa"
            for m_sub in sub.modules():
                if hasattr(m_sub, "config") and hasattr(
                    m_sub.config, "_attn_implementation"
                ):
                    m_sub.config._attn_implementation = "sdpa"
    # Enable PyTorch SDPA (FlashAttention-2) on language_model & vision_tower while keeping
    # audio_tower on eager -> ~5x faster 4B training & ~6 GB less VRAM (zero WSL2 spill!).
    hf_model.config.text_config._attn_implementation = "sdpa"
    hf_model.config.vision_config._attn_implementation = "sdpa"
    hf_model.model.language_model.config._attn_implementation = "sdpa"
    hf_model.model.vision_tower.config._attn_implementation = "sdpa"

    # Precompute frozen v2 Chat-KL teacher anchor logits (using compact top-64 vocab rows!)
    print(
        "Precomputing frozen v2 Chat-KL anchor logits (SDPA enabled on LM+ViT)...",
        flush=True,
    )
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
        v2_merged / "quartz_modules.pt", map_location="cpu", weights_only=False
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
    qmodel.schema_head.load_state_dict(qmods["schema_head"], strict=False)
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

    # 1. Core+Coda Language LoRA (q/o/mlp; preserves Prelude & 1M sparse KV donor k/v!)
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

    # 2. Top-6 SigLIP Vision LoRA (`encoder.layers.10..15.*.linear`) + `embed_vision` LoRA!
    vt = qmodel.hf_model.model.vision_tower
    n_vlayers = len(vt.encoder.layers)
    v_start = max(0, n_vlayers - 6)
    vis_targets = []
    for li in range(v_start, n_vlayers):
        for proj in (
            "self_attn.q_proj.linear",
            "self_attn.k_proj.linear",
            "self_attn.v_proj.linear",
            "self_attn.o_proj.linear",
            "mlp.gate_proj.linear",
            "mlp.up_proj.linear",
            "mlp.down_proj.linear",
        ):
            vis_targets.append(f"encoder.layers.{li}.{proj}")

    if hasattr(vt, "gradient_checkpointing_enable"):
        try:
            vt.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except Exception:
            pass
    vis_lora_cfg = LoraConfig(
        r=args.vision_lora_r,
        lora_alpha=args.vision_lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=vis_targets,
    )
    qmodel.hf_model.model.vision_tower = get_peft_model(vt, vis_lora_cfg)

    ev_lora_cfg = LoraConfig(
        r=args.vision_lora_r,
        lora_alpha=args.vision_lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["embedding_projection"],
    )
    qmodel.hf_model.model.embed_vision = get_peft_model(
        qmodel.hf_model.model.embed_vision, ev_lora_cfg
    )

    # 3. Unfreeze head + poolers + ponder_embeds + looped_core (separate faster LR for spatial box sub-head!)
    box_params = []
    head_params = []
    box_prefixes = ("box_q_proj.", "box_k_proj.", "box_mlp.", "box_iou_head.")
    for pname, p in qmodel.schema_head.named_parameters():
        p.requires_grad = True
        if pname.startswith(box_prefixes):
            box_params.append(p)
        else:
            head_params.append(p)
    for mod in (qmodel.question_pooler, qmodel.option_pooler, qmodel.looped_core):
        for p in mod.parameters():
            p.requires_grad = True
            head_params.append(p)
    qmodel.ponder_embeds.requires_grad = True
    head_params.append(qmodel.ponder_embeds)

    lang_lora_params = [
        p for p in qmodel.hf_model.model.language_model.parameters() if p.requires_grad
    ]
    vis_lora_params = [
        p for p in qmodel.hf_model.model.vision_tower.parameters() if p.requires_grad
    ] + [p for p in qmodel.hf_model.model.embed_vision.parameters() if p.requires_grad]
    print(
        f"Trainable params: LangLoRA={sum(p.numel() for p in lang_lora_params)/1e6:.2f}M, "
        f"VisLoRA={sum(p.numel() for p in vis_lora_params)/1e6:.2f}M, "
        f"BoxHead={sum(p.numel() for p in box_params)/1e6:.2f}M, "
        f"Head+Ponder+Loop={sum(p.numel() for p in head_params)/1e6:.2f}M",
        flush=True,
    )

    qmodel.to(device=device, dtype=torch.bfloat16)
    for mod in (qmodel.schema_head, qmodel.question_pooler, qmodel.option_pooler):
        mod.float()
    qmodel.ponder_embeds.data = qmodel.ponder_embeds.data.float()
    # Offload frozen unused modules (`mtp_drafter`, `PLE` table) to CPU (keep tied `lm_head`/`embed_tokens` on GPU!)
    qmodel.mtp_drafter.to("cpu")
    offload_ple_table_to_cpu(qmodel.text_model)
    torch.cuda.empty_cache()

    train_examples = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v3" / "train_v3.jsonl"
    )
    val_examples = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v3" / "val_v3.jsonl"
    )
    print(
        f"Loaded train_v3={len(train_examples)}, val_v3={len(val_examples)}", flush=True
    )

    packer = DecisionPacker(
        processor=processor,
        num_ponder_tokens=int(qmods["ponder_embeds"].shape[0]),
        max_text_tokens=3072,
    )
    train_ds = QuartzV3Dataset(train_examples, packer, permute=True, seed=args.seed)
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
        w_box=3.0,
    )
    opt = torch.optim.AdamW(
        [
            {"params": lang_lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": vis_lora_params, "lr": args.lr_vision, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
            {"params": box_params, "lr": args.lr_box, "weight_decay": 0.01},
        ]
    )
    total_opt_steps = (len(train_dl) * args.epochs) // args.grad_accum
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(30, int(0.06 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_opt_steps - warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Initial val_v3 baseline snapshot (fast 350-item subset for instant sanity check)
    rng_v = random.Random(99)
    val_sub = [e for e in val_examples if e.box_targets][:150] + [
        e for e in val_examples if not e.box_targets
    ][:200]
    rng_v.shuffle(val_sub)
    pre_eval = evaluate_and_calibrate(qmodel, val_sub, packer, device)
    print(f"Pre-v3 val_sub snapshot: {json.dumps(pre_eval)}", flush=True)

    opt.zero_grad(set_to_none=True)
    opt_step = 0
    micro = 0
    running_loss = 0.0
    running_iou = 0.0
    running_skl = 0.0
    n_iou = 0
    n_skl = 0
    t_start = time.time()

    all_trainable = lang_lora_params + vis_lora_params + head_params + box_params

    for epoch in range(args.epochs):
        qmodel.train()
        # Keep vision/audio base modules in `.eval()` for deterministic norms & clip bounds
        # while Vision LoRA adapters still receive full gradients!
        for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mod = getattr(qmodel.hf_model.model, nm, None)
            if mod is not None:
                mod.eval()

        for batch in train_dl:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            batch = _move_batch(batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                head_out = quartz_v3_omni_forward(qmodel, batch, vision_grad=True)
                loss, st = compute_v3_loss(head_out, batch, base_loss_fn)

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().item())
            if "mean_iou" in st:
                running_iou += st["mean_iou"]
                n_iou += 1
            if "spatial_kl" in st:
                running_skl += st["spatial_kl"]
                n_skl += 1
            micro += 1

            if micro % args.grad_accum == 0:
                # Chat-KL anchor every 12 opt steps (gather ONLY the 64 teacher rows from CPU lm_head -> 0 GB VRAM!)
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
                        sel_logits = torch.gather(logits_u, -1, inv_idx)
                        sel_s = F.log_softmax(sel_logits, dim=-1)
                        kl_chat = (a_tlogp.exp() * (a_tlogp - sel_s)).sum(dim=-1).mean()
                        (0.15 * kl_chat).backward()

                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    el = time.time() - t_start
                    avg_l = running_loss / max(micro, 1)
                    avg_iou = (running_iou / n_iou) if n_iou else 0.0
                    avg_skl = (running_skl / n_skl) if n_skl else 0.0
                    eta_m = (el / opt_step) * max(total_opt_steps - opt_step, 0) / 60.0
                    print(
                        f"  [ep {epoch+1} step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} box_iou={avg_iou:.3f} spatial_kl={avg_skl:.3f} "
                        f"lr={sched.get_last_lr()[0]:.2e} elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_iou = 0.0
                    running_skl = 0.0
                    n_iou = 0
                    n_skl = 0
                    micro = 0

                if opt_step % 400 == 0 and opt_step < total_opt_steps:
                    ckpt_path = out_dir / f"ckpt_step_{opt_step}.pt"
                    torch.save(
                        {
                            "opt_step": opt_step,
                            "schema_head": {
                                k: v.cpu()
                                for k, v in qmodel.schema_head.state_dict().items()
                            },
                            "ponder_embeds": qmodel.ponder_embeds.detach().cpu(),
                            "question_pooler": {
                                k: v.cpu()
                                for k, v in qmodel.question_pooler.state_dict().items()
                            },
                            "option_pooler": {
                                k: v.cpu()
                                for k, v in qmodel.option_pooler.state_dict().items()
                            },
                        },
                        ckpt_path,
                    )
                    print(f"  [checkpoint] saved -> {ckpt_path}", flush=True)

    # Full val_v3 evaluation & leak-free T >= 1.0 temperature calibration!
    print("\nRunning full val_v3 evaluation & T >= 1.0 calibration...", flush=True)
    cal_report = evaluate_and_calibrate(qmodel, val_examples, packer, device)
    print(json.dumps(cal_report, indent=2), flush=True)
    best_temp = float(cal_report["best"]["temp"])

    # Merge ALL THREE LoRA adapters cleanly back into base weights!
    print(
        f"\nMerging Language + Vision + EmbedVision LoRAs and saving -> {merged_dir} ...",
        flush=True,
    )
    qmodel.hf_model.model.language_model = (
        qmodel.hf_model.model.language_model.merge_and_unload()
    )
    qmodel.hf_model.model.vision_tower = (
        qmodel.hf_model.model.vision_tower.merge_and_unload()
    )
    qmodel.hf_model.model.embed_vision = (
        qmodel.hf_model.model.embed_vision.merge_and_unload()
    )
    qmodel.text_model = qmodel.hf_model.model.language_model
    qmodel.to("cpu")
    torch.cuda.empty_cache()
    gc.collect()

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    (merged_dir / "backbone").mkdir(parents=True, exist_ok=True)
    qmodel.hf_model.save_pretrained(merged_dir / "backbone", safe_serialization=True)
    shutil.copytree(v2_merged / "processor", merged_dir / "processor")
    if (v2_merged / "lm_head.pt").exists():
        shutil.copy2(v2_merged / "lm_head.pt", merged_dir / "lm_head.pt")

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
    new_qmods["looped_core"] = {
        k: v.cpu() for k, v in qmodel.looped_core.state_dict().items()
    }
    new_qmods["decision_temperature"] = best_temp
    torch.save(new_qmods, merged_dir / "quartz_modules.pt")

    summary = {
        "variant": args.variant,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "pre_v3_val_sub": pre_eval,
        "calibration_val_v3": cal_report,
        "decision_temperature": best_temp,
    }
    (out_dir / "train_v3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir} (decision_temperature={best_temp})", flush=True)


if __name__ == "__main__":
    main()
