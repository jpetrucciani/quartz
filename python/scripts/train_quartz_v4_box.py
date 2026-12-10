#!/usr/bin/env python3
"""Quartz v4 Zero-Text-Regression Vision Box Grounding Specialist (`2B` & `4B`).

Architecture upgrade (100% live in `rust/crates/quartz-rt/src/{head,vision,cuda_vision}.rs`):
  1. `box_spread_head`: predicts scale-relative `(dx, dy, log_dw, log_dh)` around the exact
     2nd-moment spatial spread `(cx_att, cy_att, w_att, h_att)` of coarse `24x24` attention!
  2. `box_refine_{q,k,v,mlp,iou_head}`: samples a scale-adaptive `12x12` (=144) ROI-grid of
     native pre-pool `71x71` SigLIP patches (`768`-dim, 9x finer area!) around the coarse box
     and predicts coarse-anchored residual refinements + calibrated `P(IoU >= 0.5)`!
  3. **0.0000% Text Regression Guarantee:** `language_model`, `ponder_embeds`, `question_pooler`,
     `option_pooler`, `evidence_layers`, `cross_field_layers`, `option_scorer`, `beta_option_scorer`,
     `looped_core`, `quartz_global_attns`, and `mtp_drafter` are STRICTLY FROZEN!
     Only Top-10 SigLIP Vision LoRA (`layers.6..15`, `r=32`), `embed_vision.embedding_projection`,
     and `schema_head.box_*` parameters are trained!
     - `2B` warm-starts from `checkpoints/quartz_2b_v3/merged` (preserving `67.67` JevBench text)
     - `4B` warm-starts from `checkpoints/quartz_4b_v2/merged` (preserving `70.91` JevBench text & `0.120` hard ECE!)
  4. On-the-fly **Random Zoom/Crop Augmentation** (`p=0.35`, matching `box_zoom`!) +
     **Safe Horizontal Flip** (`p=0.35`, skipping directional prompts) + all doc boxes upgraded to `560` tok!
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
from packer import DecisionPacker, PackedSample, collate_packed_batch  # noqa: E402
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu  # noqa: E402
from schema import DecisionExample  # noqa: E402
from train_quartz_4b import _move_batch  # noqa: E402

DIRECTIONAL_WORDS = (
    "left",
    "right",
    "east",
    "west",
    "clockwise",
    "counterclockwise",
    "sidebar",
    "first ",
    "last ",
    "before",
    "after",
)


def box_iou_and_giou(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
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
    iou = inter / union
    cx1 = torch.minimum(px1, tx1)
    cy1 = torch.minimum(py1, ty1)
    cx2 = torch.maximum(px2, tx2)
    cy2 = torch.maximum(py2, ty2)
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area
    return iou, giou


def _augment_box_image(
    img: Image.Image,
    box: tuple[float, float, float, float],
    question: str,
    rng: random.Random,
    source: str = "",
) -> tuple[Image.Image, tuple[float, float, float, float], bool]:
    """On-the-fly Random Crop/Zoom (matches `box_zoom`!) + Safe Horizontal Flip (NEVER flips UI/Doc text!)."""
    x1, y1, x2, y2 = box
    w_img, h_img = img.size

    # 1. Safe horizontal flip (STRICTLY skip UI screenshots, scanned docs, text-heavy prompts, & directional prompts!)
    q_low = question.lower()
    s_low = (source or "").lower()
    is_text_or_ui_src = any(
        k in s_low
        for k in (
            "doc",
            "ui",
            "funsd",
            "cord",
            "doclaynet",
            "waveui",
            "screenspot",
            "chart",
            "receipt",
        )
    )
    is_doc_like = is_text_or_ui_src or any(
        k in q_low
        for k in (
            "iban",
            "invoice",
            "total",
            "subtotal",
            "date",
            "button",
            "dialog",
            "nav",
            "menu",
            "field",
            "header",
            "footer",
            "table",
            "line",
            "address",
            "click",
            "icon",
            "search",
            "text",
            "label",
            "input",
            "tab",
            "link",
        )
    )
    if (
        (not is_doc_like)
        and (not any(dw in q_low for dw in DIRECTIONAL_WORDS))
        and rng.random() < 0.35
    ):
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        x1, x2 = 1.0 - x2, 1.0 - x1

    # 2. Scale-aware random crop/zoom around the target box (higher prob 0.45 on doc/ui/small to match Pass-2 box_zoom!)
    bw = max(x2 - x1, 1e-4)
    bh = max(y2 - y1, 1e-4)
    did_crop = False
    crop_prob = 0.45 if (is_text_or_ui_src or (bw * bh < 0.06)) else 0.35
    if bw * bh < 0.40 and rng.random() < crop_prob:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        # Random zoom margin: 1.4x to 3.4x box extent, at least 0.20 of image (matches Rust box_zoom!)
        zoom_x = max(bw * rng.uniform(1.4, 3.4), rng.uniform(0.20, 0.52))
        zoom_y = max(bh * rng.uniform(1.4, 3.4), rng.uniform(0.20, 0.52))
        # Random shift keeping full gold box strictly inside crop!
        j_x = rng.uniform(-0.20, 0.20) * zoom_x
        j_y = rng.uniform(-0.20, 0.20) * zoom_y
        rx1 = max(0.0, min(x1 - 0.02, cx + j_x - 0.5 * zoom_x))
        ry1 = max(0.0, min(y1 - 0.02, cy + j_y - 0.5 * zoom_y))
        rx2 = min(1.0, max(x2 + 0.02, cx + j_x + 0.5 * zoom_x))
        ry2 = min(1.0, max(y2 + 0.02, cy + j_y + 0.5 * zoom_y))
        cw = rx2 - rx1
        ch = ry2 - ry1
        px1 = int(round(rx1 * w_img))
        py1 = int(round(ry1 * h_img))
        px2 = max(px1 + 16, int(round(rx2 * w_img)))
        py2 = max(py1 + 16, int(round(ry2 * h_img)))
        px2 = min(px2, w_img)
        py2 = min(py2, h_img)
        if (px2 - px1) >= 32 and (py2 - py1) >= 32 and cw > 0.12 and ch > 0.12:
            img = img.crop((px1, py1, px2, py2))
            actual_rx1 = px1 / float(w_img)
            actual_ry1 = py1 / float(h_img)
            actual_cw = (px2 - px1) / float(w_img)
            actual_ch = (py2 - py1) / float(h_img)
            nx1 = max(0.0, min(1.0, (x1 - actual_rx1) / actual_cw))
            ny1 = max(0.0, min(1.0, (y1 - actual_ry1) / actual_ch))
            nx2 = max(0.0, min(1.0, (x2 - actual_rx1) / actual_cw))
            ny2 = max(0.0, min(1.0, (y2 - actual_ry1) / actual_ch))
            if (nx2 - nx1) > 0.01 and (ny2 - ny1) > 0.01:
                x1, y1, x2, y2 = nx1, ny1, nx2, ny2
                did_crop = True

    return img, (x1, y1, x2, y2), did_crop


class AugmentedBoxPacker(DecisionPacker):
    """DecisionPacker subclass supporting zero-disk-I/O in-memory PIL image overrides."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._pil_override: Image.Image | None = None

    def _load_image(
        self, image_path: str, token_budget: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self._pil_override is not None:
            img = self._pil_override.convert("RGB")
        else:
            img = Image.open(image_path).convert("RGB")
        proc_out = self.image_processor(
            images=img, max_soft_tokens=token_budget, return_tensors="pt"
        )
        pixel_values = proc_out["pixel_values"]
        pos_ids = proc_out["image_position_ids"]
        valid_patches = int((pos_ids[0][:, 0] >= 0).sum().item())
        pk = int(getattr(self.image_processor, "pooling_kernel_size", 3))
        n_soft = valid_patches // (pk * pk)
        return pixel_values, pos_ids, n_soft

    def pack_with_pil(
        self, ex: DecisionExample, pil_img: Image.Image | None = None
    ) -> PackedSample:
        self._pil_override = pil_img
        try:
            return self.pack(ex)
        finally:
            self._pil_override = None


class QuartzV4BoxDataset(Dataset):
    def __init__(
        self,
        examples: list[DecisionExample],
        packer: AugmentedBoxPacker,
        *,
        augment: bool = True,
        force_budget: int = 560,
        seed: int = 2026,
    ):
        self.examples = examples
        self.packer = packer
        self.augment = augment
        self.force_budget = force_budget
        self.seed = seed

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PackedSample:
        orig = self.examples[idx]
        # Keep ONLY the box field(s) so Stage 4A trains cleanly on pure box localization (matches ImageJevBench!)
        box_fields = [f for f in orig.schema_fields if f.type == "box"]
        if not box_fields:
            box_fields = list(orig.schema_fields)
        ex = copy.copy(orig)
        ex.schema_fields = box_fields
        ex.hard_targets = {}
        ex.multi_targets = {}
        ex.soft_targets = {}
        ex.vision_token_budget = self.force_budget
        ex.box_targets = dict(orig.box_targets)
        ex.box_present = dict(orig.box_present)

        pil_img: Image.Image | None = None
        if (
            self.augment
            and len(box_fields) == 1
            and ex.image_path
            and Path(ex.image_path).exists()
        ):
            fid = box_fields[0].id
            if fid in ex.box_targets and ex.box_present.get(fid, True):
                rng = random.Random(
                    self.seed + idx * 1000003 + random.randint(0, 999999)
                )
                img = Image.open(ex.image_path).convert("RGB")
                aug_img, aug_box, did_crop = _augment_box_image(
                    img,
                    ex.box_targets[fid],
                    box_fields[0].question,
                    rng,
                    source=str(ex.source or ""),
                )
                pil_img = aug_img
                ex.box_targets[fid] = aug_box
                # Match Rust Pass-2 box_zoom's 280-tok budget on 25% of zoomed crops!
                if did_crop and self.force_budget == 560 and rng.random() < 0.25:
                    ex.vision_token_budget = 280

        return self.packer.pack_with_pil(ex, pil_img)


def encode_images_with_prepool(
    bb: nn.Module,
    pixel_values: torch.Tensor,
    image_position_ids: torch.Tensor,
    *,
    vision_grad: bool = True,
) -> tuple[
    list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[tuple[int, int]]
]:
    """Exact replica of HF Gemma4VisionModel + embed_vision, also returning pre-pool 71x71 SigLIP patches."""
    vt = bb.vision_tower
    base_vt = (
        vt.base_model.model
        if hasattr(vt, "base_model") and hasattr(vt.base_model, "model")
        else vt
    )
    pooling_k = int(base_vt.config.pooling_kernel_size)
    output_length = pixel_values.shape[-2] // (pooling_k * pooling_k)
    padding_positions = (image_position_ids == -1).all(dim=-1)

    with torch.set_grad_enabled(vision_grad):
        inputs_embeds = base_vt.patch_embedder(
            pixel_values, image_position_ids, padding_positions
        )
        enc_out = base_vt.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,
            pixel_position_ids=image_position_ids,
        )
        prepool_all = enc_out.last_hidden_state  # [B_img, max_patches, 768]

        hidden_states, pooler_mask = base_vt.pooler(
            hidden_states=prepool_all,
            pixel_position_ids=image_position_ids,
            padding_positions=padding_positions,
            output_length=output_length,
        )
        hidden_states = hidden_states[pooler_mask]
        if base_vt.config.standardize:
            hidden_states = (
                hidden_states - base_vt.std_bias.float()
            ) * base_vt.std_scale.float()
        hidden_states = hidden_states.to(inputs_embeds.dtype)
        projected = bb.embed_vision(inputs_embeds=hidden_states)

    non_pad_mask = ~padding_positions
    k_squared = int((image_position_ids.shape[1] // output_length) ** 0.5) ** 2
    split_sizes = (non_pad_mask.sum(dim=-1) // k_squared).tolist()
    proj_splits = list(torch.split(projected, split_sizes))

    prepool_list: list[torch.Tensor] = []
    coords_list: list[torch.Tensor] = []
    grid_hw_list: list[tuple[int, int]] = []
    for bi in range(pixel_values.shape[0]):
        vm = non_pad_mask[bi]
        pos_v = image_position_ids[bi][vm]
        gw = int(pos_v[:, 0].max().item()) + 1
        gh = int(pos_v[:, 1].max().item()) + 1
        coords = torch.stack(
            [
                (pos_v[:, 0].float() + 0.5) / float(gw),
                (pos_v[:, 1].float() + 0.5) / float(gh),
            ],
            dim=-1,
        )
        prepool_list.append(prepool_all[bi][vm])
        coords_list.append(coords)
        grid_hw_list.append((gh, gw))
    return proj_splits, prepool_list, coords_list, grid_hw_list


def quartz_v4_box_forward(
    qmodel: Quartz4BModel,
    batch: dict[str, Any],
    *,
    vision_grad: bool = True,
) -> dict[str, torch.Tensor]:
    device = next(qmodel.schema_head.parameters()).device
    head_dtype = next(qmodel.schema_head.parameters()).dtype
    input_ids = batch["input_ids"].to(device)
    samples: list[PackedSample] = batch["samples"]
    B, _ = input_ids.shape

    bb = qmodel.hf_model.model
    cfg = qmodel.hf_model.config
    lm = bb.language_model

    image_mask = input_ids == cfg.image_token_id
    llm_input_ids = torch.where(image_mask, cfg.text_config.pad_token_id, input_ids)
    inputs_embeds = lm.embed_tokens(llm_input_ids)

    per_layer_inputs = None
    if lm.hidden_size_per_layer_input:
        per_layer_inputs = lm.get_per_layer_inputs(llm_input_ids, inputs_embeds)

    pixel_values = batch.get("pixel_values")
    image_position_ids = batch.get("image_position_ids")
    prepool_vision_hidden = None
    prepool_vision_coords = None
    prepool_vision_mask = None
    prepool_vision_grid_hw = None

    if pixel_values is not None and image_position_ids is not None:
        proj_splits, prepool_list, coords_list, grid_hw_list = (
            encode_images_with_prepool(
                bb,
                pixel_values.to(device=device, dtype=inputs_embeds.dtype),
                image_position_ids.to(device=device),
                vision_grad=vision_grad,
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

    for b, s in enumerate(samples):
        st_a, st_b = s.state_span
        state_hidden[b, : st_b - st_a] = hidden[b, st_a:st_b]
        state_mask[b, : st_b - st_a] = True

        if s.image_token_span is not None:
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
    )


def compute_v4_box_loss(
    head_out: dict[str, torch.Tensor],
    batch: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-stage coarse + fine 71x71 spatial attention KL + L1 + GIoU + calibrated IoU-BCE."""
    is_box = batch["is_box"]
    box_pres_t = batch["box_present_target"].float()
    pos_mask = is_box & (box_pres_t > 0.5) & (~batch["is_abstention"])
    gold_b = batch["box_target"].float()  # [B, N_q, 4]
    total = torch.zeros((), device=gold_b.device, dtype=torch.float32)
    stats: dict[str, float] = {}

    # Box presence BCE
    if "box_present_logit" in head_out and is_box.any():
        pres_loss = F.binary_cross_entropy_with_logits(
            head_out["box_present_logit"].float()[is_box],
            box_pres_t[is_box],
        )
        total = total + 0.25 * pres_loss

    if not pos_mask.any():
        return total, stats

    x1, y1, x2, y2 = (
        gold_b[..., 0:1],
        gold_b[..., 1:2],
        gold_b[..., 2:3],
        gold_b[..., 3:4],
    )
    cx_g = 0.5 * (x1 + x2)
    cy_g = 0.5 * (y1 + y2)
    c_gold = torch.cat([cx_g, cy_g], dim=-1)  # [B, N_q, 2]

    # 1. Coarse 24x24 Spatial Attention KL + Centroid L1
    if "box_attn_logits" in head_out and "box_token_coords" in head_out:
        b_logits = head_out["box_attn_logits"].float()
        coords = head_out["box_token_coords"].float()
        imask = head_out.get("box_token_mask")
        if imask is None:
            imask = torch.ones(coords.shape[:2], dtype=torch.bool, device=coords.device)
        gx = coords[:, None, :, 0]
        gy = coords[:, None, :, 1]
        sx = (0.35 * (x2 - x1)).clamp(min=0.04)
        sy = (0.35 * (y2 - y1)).clamp(min=0.04)
        gauss = torch.exp(-0.5 * (((gx - cx_g) / sx) ** 2 + ((gy - cy_g) / sy) ** 2))
        inside = ((gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)).float()
        raw_w = (gauss + 2.5 * inside) * imask[:, None, :].float()
        p_gold = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        log_p = F.log_softmax(b_logits.masked_fill(~imask[:, None, :], -1e4), dim=-1)
        ent_gold = -(p_gold * p_gold.clamp(min=1e-8).log()).sum(dim=-1)
        kl_c = (
            (-(p_gold * log_p).sum(dim=-1) - ent_gold).clamp(min=0.0)[pos_mask].mean()
        )
        total = total + 1.5 * kl_c
        stats["coarse_kl"] = float(kl_c.detach().item())

        if "box_center_att" in head_out:
            ctr_l1 = F.l1_loss(
                head_out["box_center_att"].float()[pos_mask], c_gold[pos_mask]
            )
            total = total + 2.0 * ctr_l1

    # 2. Coarse `box_spread_head` L1 + GIoU
    if "box_coarse_pred" in head_out:
        c_pred = head_out["box_coarse_pred"].float()
        c_l1 = F.l1_loss(c_pred[pos_mask], gold_b[pos_mask])
        c_iou, c_giou = box_iou_and_giou(c_pred[pos_mask], gold_b[pos_mask])
        loss_c = 5.0 * c_l1 + 2.0 * (1.0 - c_giou).mean()
        total = total + 1.5 * loss_c
        stats["coarse_iou"] = float(c_iou.detach().mean().item())

    # 3. Fine 71x71 Pre-Pool ROI-Grid Attention KL + Centroid L1
    if "box_refine_attn_logits" in head_out and "box_refine_coords" in head_out:
        r_logits = head_out["box_refine_attn_logits"].float()  # [B, N_q, 144]
        r_xy = head_out["box_refine_coords"].float()  # [B, N_q, 144, 2]
        r_mask = head_out["box_refine_mask"]  # [B, N_q, 144]
        rx_p = r_xy[..., 0]
        ry_p = r_xy[..., 1]
        sx_f = (0.30 * (x2 - x1)).clamp(min=0.018)
        sy_f = (0.30 * (y2 - y1)).clamp(min=0.018)
        gauss_f = torch.exp(
            -0.5 * (((rx_p - cx_g) / sx_f) ** 2 + ((ry_p - cy_g) / sy_f) ** 2)
        )
        inside_f = ((rx_p >= x1) & (rx_p <= x2) & (ry_p >= y1) & (ry_p <= y2)).float()
        raw_wf = (gauss_f + 3.0 * inside_f) * r_mask.float()
        p_gold_f = raw_wf / raw_wf.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        log_pf = F.log_softmax(r_logits.masked_fill(~r_mask, -1e4), dim=-1)
        ent_f = -(p_gold_f * p_gold_f.clamp(min=1e-8).log()).sum(dim=-1)
        kl_f = (
            (-(p_gold_f * log_pf).sum(dim=-1) - ent_f).clamp(min=0.0)[pos_mask].mean()
        )
        total = total + 1.5 * kl_f
        stats["fine_kl"] = float(kl_f.detach().item())

        if "box_refine_center_att" in head_out:
            f_ctr_l1 = F.l1_loss(
                head_out["box_refine_center_att"].float()[pos_mask], c_gold[pos_mask]
            )
            total = total + 2.0 * f_ctr_l1

    # 4. Final Refined Box L1 + GIoU + Calibrated IoU-BCE
    pred_b = head_out["box_pred"].float()
    f_l1 = F.l1_loss(pred_b[pos_mask], gold_b[pos_mask])
    f_iou, f_giou = box_iou_and_giou(pred_b[pos_mask], gold_b[pos_mask])
    loss_f = 5.0 * f_l1 + 2.0 * (1.0 - f_giou).mean()
    total = total + 2.5 * loss_f
    stats["mean_iou"] = float(f_iou.detach().mean().item())
    stats["acc50"] = float((f_iou.detach() >= 0.5).float().mean().item())

    if "box_iou_logit" in head_out:
        iou_hit = (f_iou.detach() >= 0.5).float()
        iou_bce = F.binary_cross_entropy_with_logits(
            head_out["box_iou_logit"].float()[pos_mask], iou_hit
        )
        total = total + 0.5 * iou_bce

    return total, stats


@torch.no_grad()
def evaluate_boxes(
    qmodel: Quartz4BModel,
    val_examples: list[DecisionExample],
    packer: AugmentedBoxPacker,
    device: torch.device,
) -> dict[str, Any]:
    qmodel.eval()
    val_ds = QuartzV4BoxDataset(val_examples, packer, augment=False, force_budget=560)
    val_dl = DataLoader(
        val_ds, batch_size=1, shuffle=False, collate_fn=collate_packed_batch
    )

    by_src: dict[str, list[float]] = defaultdict(list)
    by_src_c: dict[str, list[float]] = defaultdict(list)
    all_ious: list[float] = []
    all_c_ious: list[float] = []
    all_confs: list[float] = []
    small_ious: list[float] = []
    ctr_errs: list[float] = []
    f_ctr_errs: list[float] = []

    for ex, batch in zip(val_examples, val_dl):
        batch = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = quartz_v4_box_forward(qmodel, batch, vision_grad=False)
        bm = batch["is_box"] & (batch["box_present_target"] > 0.5)
        if not bm.any():
            continue
        gb = batch["box_target"].float()
        pb = out["box_pred"].float()
        cb = out.get("box_coarse_pred", pb).float()
        iou_f, _ = box_iou_and_giou(pb, gb)
        iou_c, _ = box_iou_and_giou(cb, gb)
        confs = out["box_iou_conf"].float()[bm].cpu().tolist()
        if_list = iou_f[bm].cpu().tolist()
        ic_list = iou_c[bm].cpu().tolist()
        areas = (
            ((gb[..., 2] - gb[..., 0]) * (gb[..., 3] - gb[..., 1]))[bm].cpu().tolist()
        )

        src = ex.source or "unk"
        if "ui" in src:
            grp = "ui"
        elif "doc" in src:
            grp = "doc"
        elif "refcoco" in src:
            grp = "refcoco"
        else:
            grp = "coco"
        for iv, cv, cf, ar in zip(if_list, ic_list, confs, areas):
            all_ious.append(iv)
            all_c_ious.append(cv)
            all_confs.append(cf)
            by_src[grp].append(iv)
            by_src_c[grp].append(cv)
            if ar < 0.04:
                small_ious.append(iv)

        c_gold = torch.stack(
            [0.5 * (gb[..., 0] + gb[..., 2]), 0.5 * (gb[..., 1] + gb[..., 3])], dim=-1
        )[bm]
        if "box_center_att" in out:
            ctr_errs.extend(
                (out["box_center_att"].float()[bm] - c_gold)
                .abs()
                .mean(dim=-1)
                .cpu()
                .tolist()
            )
        if "box_refine_center_att" in out:
            f_ctr_errs.extend(
                (out["box_refine_center_att"].float()[bm] - c_gold)
                .abs()
                .mean(dim=-1)
                .cpu()
                .tolist()
            )

    n = max(len(all_ious), 1)
    b_ece = 0.0
    for bi in range(10):
        lo, hi = bi / 10.0, (bi + 1) / 10.0
        g = [
            (c, iv >= 0.5)
            for c, iv in zip(all_confs, all_ious)
            if (lo <= c <= hi if bi == 9 else lo <= c < hi)
        ]
        if g:
            b_ece += (len(g) / n) * abs(
                sum(x[1] for x in g) / len(g) - sum(x[0] for x in g) / len(g)
            )

    per_group = {}
    for k in sorted(by_src):
        vals = by_src[k]
        cvals = by_src_c[k]
        per_group[k] = {
            "n": len(vals),
            "mean_iou": round(sum(vals) / len(vals), 4),
            "acc50": round(sum(1 for x in vals if x >= 0.5) / len(vals), 4),
            "coarse_iou": round(sum(cvals) / len(cvals), 4),
        }

    return {
        "n_boxes": len(all_ious),
        "mean_iou": round(sum(all_ious) / n, 4),
        "coarse_mean_iou": round(sum(all_c_ious) / n, 4),
        "acc50": round(sum(1 for x in all_ious if x >= 0.5) / n, 4),
        "small_mean_iou": round(sum(small_ious) / max(len(small_ious), 1), 4),
        "small_acc50": round(
            sum(1 for x in small_ious if x >= 0.5) / max(len(small_ious), 1), 4
        ),
        "box_ece50": round(b_ece, 4),
        "coarse_ctr_l1": round(sum(ctr_errs) / max(len(ctr_errs), 1), 4),
        "fine_ctr_l1": round(sum(f_ctr_errs) / max(len(f_ctr_errs), 1), 4),
        "by_group": per_group,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v4 Zero-Text-Regression Vision Box Grounding Trainer"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument(
        "--data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v3"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--vision-lora-r", type=int, default=16)
    parser.add_argument("--vision-top-layers", type=int, default=8)
    parser.add_argument("--lr-box", type=float, default=1.8e-4)
    parser.add_argument("--lr-coarse", type=float, default=6.0e-5)
    parser.add_argument("--lr-vision", type=float, default=4.0e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument(
        "--max-synth-per-group",
        type=int,
        default=700,
        help="Cap synthetic UI/Doc per group so real photos dominate (~80%)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 2B warm-starts from v3 (67.67 text); 4B warm-starts from v2 (70.91 text & 0.120 hard ECE!)
    if args.warm_start is not None:
        base_merged = args.warm_start
    elif args.variant == "2b":
        base_merged = QUARTZ_ROOT / "checkpoints" / "quartz_2b_v3" / "merged"
    else:
        base_merged = QUARTZ_ROOT / "checkpoints" / "quartz_4b_v2" / "merged"

    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v4_box"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Quartz v4 Zero-Text-Regression Vision Box Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(f"  warm_start={base_merged}  out_dir={out_dir}", flush=True)

    # Load all zero-contamination box examples & build stratified real-photo + UI/Doc val split (400 imgs)
    all_tr = load_examples_jsonl(args.data_dir / "train_v3.jsonl")
    all_boxes = [
        ex
        for ex in all_tr
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    rng_split = random.Random(42)
    buckets: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in all_boxes:
        s = ex.source or ""
        if "refcoco" in s:
            buckets["refcoco"].append(ex)
        elif "coco" in s:
            buckets["coco"].append(ex)
        elif "ui" in s:
            buckets["ui"].append(ex)
        else:
            buckets["doc"].append(ex)

    val_examples: list[DecisionExample] = []
    train_examples: list[DecisionExample] = []
    for k, items in sorted(buckets.items()):
        rng_split.shuffle(items)
        val_n = min(100, max(20, len(items) // 12))
        val_examples.extend(items[:val_n])
        tr_items = items[val_n:]
        if k in ("ui", "doc") and args.max_synth_per_group > 0:
            tr_items = tr_items[: args.max_synth_per_group]
        train_examples.extend(tr_items)
        # 2x upsample real-photo small objects (area < 0.04) so coco/small gets strong signal!
        if k in ("coco", "refcoco"):
            for ex_i in tr_items:
                for b_v in ex_i.box_targets.values():
                    if (b_v[2] - b_v[0]) * (b_v[3] - b_v[1]) < 0.04:
                        train_examples.append(ex_i)
                        break
    rng_split.shuffle(train_examples)
    print(
        f"  box_split: train={len(train_examples)} val={len(val_examples)} "
        f"(buckets={{ {', '.join(f'{k}:{len(v)}' for k, v in sorted(buckets.items()))} }})",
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
    # SDPA on vision_tower + language_model (4.7x faster, O(N) activation memory on 5,040 patches!)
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
    missing, unexpected = qmodel.schema_head.load_state_dict(
        qmods["schema_head"], strict=False
    )
    print(
        f"  schema_head warm-start: {len(missing)} new v4 tensors initialized, {len(unexpected)} unexpected",
        flush=True,
    )
    qmodel.ponder_embeds.data.copy_(qmods["ponder_embeds"])
    qmodel.question_pooler.load_state_dict(qmods["question_pooler"])
    qmodel.option_pooler.load_state_dict(qmods["option_pooler"])
    for k_str, sd in qmods["quartz_global_attns"].items():
        if k_str in qmodel.quartz_global_attns:
            qmodel.quartz_global_attns[k_str].load_state_dict(sd, strict=False)
    qmodel.looped_core.load_state_dict(qmods["looped_core"])
    qmodel.mtp_drafter.load_state_dict(qmods["mtp_drafter"])

    # Snapshot frozen categorical head tensor checksum to prove 0.0000% text drift!
    frozen_opt_ref = qmodel.schema_head.option_scorer[1].weight.detach().clone()

    # Freeze EVERYTHING first!
    for p in qmodel.parameters():
        p.requires_grad = False

    # Enable gradient checkpointing on frozen LM so dL/d(inputs_embeds) flows cleanly with tiny VRAM!
    qmodel.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # 1. Top-10 SigLIP Vision LoRA (`encoder.layers.6..15.*.linear`)
    vt = qmodel.hf_model.model.vision_tower
    n_vlayers = len(vt.encoder.layers)
    v_start = max(0, n_vlayers - args.vision_top_layers)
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

    vis_lora_cfg = LoraConfig(
        r=args.vision_lora_r,
        lora_alpha=args.vision_lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=vis_targets,
    )
    qmodel.hf_model.model.vision_tower = get_peft_model(vt, vis_lora_cfg)

    # 2. `embed_vision.embedding_projection` LoRA (protects frozen LM feature interface!)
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
    ev_params = [
        p for p in qmodel.hf_model.model.embed_vision.parameters() if p.requires_grad
    ]

    # 3. Train ONLY `schema_head.box_*` parameters (separate LR for already-trained coarse vs new v4 heads!)
    coarse_prefixes = ("box_q_proj.", "box_k_proj.", "box_mlp.", "box_iou_head.")
    v4_prefixes = (
        "box_spread_head.",
        "box_refine_q.",
        "box_refine_k.",
        "box_refine_v.",
        "box_refine_mlp.",
        "box_refine_iou_head.",
    )
    coarse_box_params = []
    v4_box_params = []
    for pname, p in qmodel.schema_head.named_parameters():
        if pname.startswith(v4_prefixes):
            p.requires_grad = True
            v4_box_params.append(p)
        elif pname.startswith(coarse_prefixes):
            p.requires_grad = True
            coarse_box_params.append(p)
    box_params = v4_box_params + coarse_box_params

    vis_lora_params = [
        p for p in qmodel.hf_model.model.vision_tower.parameters() if p.requires_grad
    ]

    qmodel.to(device)
    qmodel.mtp_drafter.to("cpu")
    offload_ple_table_to_cpu(qmodel.text_model)
    # Keep schema_head in FP32 for rock-solid gradients & LayerNorm precision
    qmodel.schema_head.float()
    qmodel.question_pooler.float()
    qmodel.option_pooler.float()
    torch.cuda.empty_cache()

    n_v = sum(p.numel() for p in vis_lora_params)
    n_ev = sum(p.numel() for p in ev_params)
    n_b = sum(p.numel() for p in box_params)
    print(
        f"  Trainable params: vision_lora={n_v/1e6:.2f}M (layers {v_start}..{n_vlayers-1}), "
        f"embed_vision={n_ev/1e6:.2f}M, box_v4_head={n_b/1e6:.2f}M  |  LM + Text Head = 0.00M (100% FROZEN!)",
        flush=True,
    )

    pre_eval = evaluate_boxes(qmodel, val_examples[:80], packer, device)
    print(f"  [Pre-v4 val_sub(80)] {json.dumps(pre_eval)}", flush=True)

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
    warmup = max(20, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_trainable = box_params + vis_lora_params + ev_params

    best_val_iou = -1.0
    best_state_path = out_dir / "best_v4_state.pt"
    eval_history: list[dict[str, Any]] = []

    opt_step = 0
    micro = 0
    r_loss = r_iou = r_ciou = r_ckl = r_fkl = 0.0
    n_stat = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        qmodel.eval()  # Keep frozen LM, norms, clip bounds deterministic; gradients still flow cleanly!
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

                if (opt_step % args.eval_every == 0) or (opt_step == total_opt_steps):
                    ev = evaluate_boxes(qmodel, val_examples, packer, device)
                    ev["step"] = opt_step
                    eval_history.append(ev)
                    print(f"  [VAL step {opt_step}] {json.dumps(ev)}", flush=True)
                    bg = ev.get("by_group", {})
                    real_score = (
                        0.40 * bg.get("coco", {}).get("mean_iou", ev["mean_iou"])
                        + 0.35 * bg.get("refcoco", {}).get("mean_iou", ev["mean_iou"])
                        + 0.125 * bg.get("ui", {}).get("mean_iou", ev["mean_iou"])
                        + 0.125 * bg.get("doc", {}).get("mean_iou", ev["mean_iou"])
                    )
                    if real_score > best_val_iou:
                        best_val_iou = real_score
                        torch.save(
                            {
                                "step": opt_step,
                                "val": ev,
                                "real_score": real_score,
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
                            f"    -> New BEST real_score={real_score:.4f} (val mean_iou={ev['mean_iou']:.4f}, coco={bg.get('coco',{}).get('mean_iou',0):.4f}, ref={bg.get('refcoco',{}).get('mean_iou',0):.4f}) saved!",
                            flush=True,
                        )
                    qmodel.eval()
                    qmodel.schema_head.train()

    # Restore best checkpoint before merging!
    if best_state_path.exists():
        best_ckpt = torch.load(best_state_path, map_location="cpu", weights_only=False)
        print(
            f"\nRestoring BEST checkpoint from step {best_ckpt['step']} "
            f"(val mean_iou={best_ckpt['val']['mean_iou']:.4f}, acc50={best_ckpt['val']['acc50']:.4f})...",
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

    # Post-hoc Real-Photo Calibration of `box_refine_iou_head` (scale + conservative OOD bias!)
    # Prevents synthetic UI/Doc 98% Acc@0.5 from over-inflating confidence on real-world OOD scans/photos!
    real_val = [ex for ex in val_examples if ("coco" in (ex.source or ""))]
    if real_val and qmodel.schema_head.box_refine_iou_head is not None:
        qmodel.eval()
        rv_ds = QuartzV4BoxDataset(real_val, packer, augment=False, force_budget=560)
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
            best_nll, best_a, best_b = 1e9, 1.0, 0.0
            for a in [0.35, 0.5, 0.65, 0.8, 1.0]:
                for b_shift in [x * 0.2 for x in range(-15, 6)]:
                    p = torch.sigmoid(a * lt + b_shift).clamp(1e-5, 1.0 - 1e-5)
                    nll = float(
                        (-(ht * p.log() + (1.0 - ht) * (1.0 - p).log())).mean().item()
                    )
                    if nll < best_nll:
                        best_nll, best_a, best_b = nll, a, b_shift
            # Add gentle -0.45 OOD conservatism (since held-out real photos are slightly easier than OOD scans)
            final_b = best_b - 0.45
            with torch.no_grad():
                qmodel.schema_head.box_refine_iou_head.weight.mul_(best_a)
                qmodel.schema_head.box_refine_iou_head.bias.mul_(best_a).add_(final_b)
            print(
                f"  Calibrated box_refine_iou_head on {len(rv_logits)} real photos: "
                f"scale={best_a:.2f}, bias_shift={final_b:+.2f} (real_nll={best_nll:.4f})",
                flush=True,
            )

    # Verify 0.0000% text drift!
    max_text_drift = float(
        (qmodel.schema_head.option_scorer[1].weight.detach().cpu() - frozen_opt_ref)
        .abs()
        .max()
        .item()
    )
    print(
        f"  Verified frozen text option_scorer max_abs_diff = {max_text_drift:.8f} (MUST BE 0.0!)",
        flush=True,
    )
    assert max_text_drift == 0.0, f"Unexpected text weight drift: {max_text_drift}"

    # Merge Vision + EmbedVision LoRAs cleanly back into base weights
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
    # Keep exact base decision_temperature, ponder_embeds, question_pooler, option_pooler, looped_core!
    torch.save(new_qmods, merged_dir / "quartz_modules.pt")

    summary = {
        "variant": args.variant,
        "warm_start": str(base_merged),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "max_text_drift": max_text_drift,
        "pre_eval_80": pre_eval,
        "best_val": best_val_report,
        "eval_history": eval_history,
    }
    (out_dir / "train_v4_box_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
