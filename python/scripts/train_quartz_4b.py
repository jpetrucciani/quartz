#!/usr/bin/env python3
"""
Full 3-Stage Homelab Training Orchestrator for `quartz-4b-v1` (Dual-Head Multimodal Long-Context Model).

Warm-starts from `../sift/checkpoints/e4b_v1/merged/` (`92.5%` omni-modal v3 accuracy + verified fluent
System-2 chat with E4B's tied `lm_head`) and executes all 4 checkpointed stages:
  - Stage 1: Sparse Global Distillation (4 unique BlockCompressors + 7 global query gates, L=1024..2048)
  - Stage 2: Gated Looped Core (`layers 12..23`) LoRA r=16 + (`beta_r`, `W_loop`) on 2/3-hop GraphWalks
             + Chat-KL anchor -> merges Core LoRA back into `layers 12..23`
  - Stage 3A: Full `v4` Dual-Head (`noul`, `choice`, `score`, `multi_choice`, `time_span`, `box`, `text_span`)
              + Haystack router supervision + Coda LoRA r=16 (`layers 24..41`) + Chat-KL anchor
              + leak-free post-hoc affine calibration -> merges Coda LoRA
  - Stage 3B: High-Acceptance Teacher-Aligned MTP (K=3) Distillation on self-distilled chat/JSON rollouts
              + `train_omni_v4` chunks (hybrid top-32 teacher KL + exact greedy argmax CE)

Saves full merged checkpoint ready for `.safetensors` (INT8 & Q4_0) + lazy-mmap `.lm_head.qshard` export!
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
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
from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Gemma4Model

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))

# Sift v4 omni-modal packer, composite loss, and evaluation harness (read-only imports!)
from eval_harness import evaluate_predictions, load_examples_jsonl
from head import CompositeDecisionLoss
from model import decode_batch_predictions
from packer import DecisionPacker, PackedSample, collate_packed_batch
from schema import DecisionExample, permute_example

from quartz.blocks import build_typed_blocks
from quartz.head import router_supervision_loss
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu
from quartz.mtp import QuartzMTPDrafter, verify_speculative_greedy
from quartz.train_stages import configure_trainable_params

# =============================================================================
# Helpers: Media Path Resolution, Dataset Wrappers, Synthetic Multi-Hop & Chat
# =============================================================================


def resolve_media_paths(
    examples: list[DecisionExample], base_dir: Path
) -> list[DecisionExample]:
    for ex in examples:
        for attr in ("image_path", "audio_path", "video_path"):
            val = getattr(ex, attr, None)
            if val and not Path(val).is_absolute():
                setattr(ex, attr, str((base_dir / val).resolve()))
        if getattr(ex, "video_frames", None):
            ex.video_frames = [
                (
                    str((base_dir / vf).resolve())
                    if vf and not Path(vf).is_absolute()
                    else vf
                )
                for vf in ex.video_frames
            ]
    return examples


class QuartzOmniDataset(Dataset):
    def __init__(
        self,
        examples: list[DecisionExample],
        packer: DecisionPacker,
        distractor_texts: list[str] | None = None,
        haystack_prob: float = 0.0,
        haystack_tokens: int = 1536,
        permute: bool = True,
        seed: int = 42,
    ):
        self.examples = examples
        self.packer = packer
        self.distractor_texts = distractor_texts or []
        self.haystack_prob = haystack_prob
        self.haystack_tokens = haystack_tokens
        self.permute = permute
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PackedSample:
        ex = self.examples[idx]
        rng = random.Random(self.base_seed + self.epoch * 1_000_003 + idx)
        if self.permute:
            ex = permute_example(ex, rng, shuffle_fields=True)

        # Dynamically wrap pure-text (non-span or span with exact char shift!) examples into a mini-haystack
        if (
            self.haystack_prob > 0.0
            and self.distractor_texts
            and ex.text
            and ex.image_path is None
            and ex.audio_path is None
            and ex.video_path is None
            and not getattr(ex, "video_frames", None)
            and rng.random() < self.haystack_prob
        ):
            ex = copy.deepcopy(ex)
            # Build prefix + suffix distractor text (~haystack_tokens tokens ≈ 4 chars/tok)
            target_chars = self.haystack_tokens * 4
            depth = rng.uniform(0.15, 0.85)
            pre_target = int(target_chars * depth)
            suf_target = max(200, target_chars - pre_target)
            pre_parts = []
            pre_len = 0
            while pre_len < pre_target:
                d = self.distractor_texts[rng.randrange(len(self.distractor_texts))]
                pre_parts.append(d)
                pre_len += len(d) + 2
            prefix = "\n\n".join(pre_parts) + "\n\n"
            suf_parts = []
            suf_len = 0
            while suf_len < suf_target:
                d = self.distractor_texts[rng.randrange(len(self.distractor_texts))]
                suf_parts.append(d)
                suf_len += len(d) + 2
            suffix = "\n\n" + "\n\n".join(suf_parts)
            shift = len(prefix)
            ex.text = prefix + ex.text + suffix
            if ex.text_span_targets:
                ex.text_span_targets = {
                    fid: (int(a) + shift, int(b) + shift)
                    for fid, (a, b) in ex.text_span_targets.items()
                }
        return self.packer.pack(ex)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"samples": batch["samples"]}
    for k, v in batch.items():
        if k == "samples":
            continue
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def load_texts(path: Path, max_n: int = 2000) -> list[str]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            t = (row.get("text") or "").strip()
            if len(t) >= 120:
                out.append(t)
            if len(out) >= max_n:
                break
    return out


def make_text_chunks(
    tokenizer, texts: list[str], seq_len: int, n: int, seed: int
) -> list[torch.LongTensor]:
    rng = random.Random(seed)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    chunks = []
    for _ in range(n):
        ids = list(bos)
        while len(ids) < seq_len:
            ids.extend(
                tokenizer.encode(
                    texts[rng.randrange(len(texts))] + "\n\n", add_special_tokens=False
                )
            )
        chunks.append(torch.tensor([ids[:seq_len]], dtype=torch.long))
    return chunks


CHAT_ANCHOR_PROMPTS = [
    "Explain concisely how paged KV block stores keep memory linear at 1M tokens.",
    "Write a short JSON incident triage checklist for a corrupted audio upload.",
    "Compare proportional RoPE (25% rotated) against full RoPE for block key pooling.",
    "Summarize the trade-offs between INT8 and Q4_0 weight quantization on AVX-512 vs CUDA.",
    "Give 3 actionable steps to verify calibration of an evidential Dirichlet classifier.",
    "Explain why speculative decoding with multi-token prediction is mathematically lossless.",
    "Draft a concise root-cause escalation summary when vision and text modalities conflict.",
    "How does hybrid cross-loop KV sharing save latency in a looped transformer core?",
    "Describe the difference between epistemic uncertainty and aleatoric noise in classification.",
    "Write a brief Rust design note on zero-copy mmap model loading with safetensors.",
    "Explain how sliding-window attention complements sparse global attention in Gemma 4.",
    "List 4 failure modes to monitor when deploying a low-latency multimodal triage server.",
    "Provide a concise JSON response classifying an urgent warehouse safety hazard with evidence.",
    "Why does keeping the decision head in FP16 prevent probability calibration drift?",
    "Summarize the benefits of preemptive System-1 scheduling over concurrent System-2 streams.",
    "Explain how block-level temporal grounding maps audio frames to millisecond timestamps.",
]


def make_multihop_sample(
    tokenizer,
    distractors: list[str],
    rng: random.Random,
    seq_len: int = 1024,
    hops: int = 2,
) -> tuple[torch.LongTensor, torch.LongTensor, int, str]:
    """
    Create a 2-hop or 3-hop pointer-chasing GraphWalk buried in real `train_omni_v4` distractors:
      2-hop: Entity A -> Relay B (block b1), Relay B -> Code C (block b2)
      3-hop: Entity A -> Relay B1 -> Relay B2 -> Code C
    Returns `(input_ids [1, L], labels [1, L] with -100 on prompt, last_hop_block_id, secret_code)`.
    """
    ent_a = f"NODE-{rng.randint(100, 999)}"
    relays = [
        f"RELAY-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
        for _ in range(hops - 1)
    ]
    decoy_r = f"RELAY-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
    code = f"{rng.choice(['ALPHA', 'BRAVO', 'DELTA', 'GAMMA', 'OMEGA', 'SIGMA', 'TITAN', 'ZETA'])}-{rng.randint(10, 99)}"
    decoy_code = f"{rng.choice(['ALPHA', 'BRAVO', 'DELTA', 'GAMMA', 'OMEGA', 'SIGMA', 'TITAN', 'ZETA'])}-{rng.randint(10, 99)}"

    facts = [f"Fact: {ent_a} forwards all messages to {relays[0]}."]
    for i in range(len(relays) - 1):
        facts.append(f"Fact: {relays[i]} forwards all messages to {relays[i+1]}.")
    facts.append(f"Fact: {relays[-1]} unlocks secret code {code}.")
    facts.append(f"Fact: {decoy_r} unlocks secret code {decoy_code}.")
    rng.shuffle(facts)

    # Build distractor stream and insert facts at separated offsets
    n_blocks = seq_len // 64
    query_str = f"\nQuestion: Follow the forwarding chain starting at {ent_a}. What is the final secret code?\nAnswer: {code}"
    q_ids = tokenizer.encode(query_str, add_special_tokens=False)
    ans_ids = tokenizer.encode(f" {code}", add_special_tokens=False)
    body_budget = seq_len - len(q_ids) - 1

    body_ids: list[int] = [tokenizer.bos_token_id]
    # Pick well-separated insertion token indices
    slot_positions = sorted(
        rng.sample(
            range(48, max(body_budget - 80, 128), 96),
            min(len(facts), max(1, (body_budget - 128) // 96)),
        )
    )
    while len(slot_positions) < len(facts):
        slot_positions.append(rng.randint(40, max(body_budget - 80, 64)))
    slot_positions.sort()

    last_hop_blk = 0
    fact_idx = 0
    while len(body_ids) < body_budget:
        if fact_idx < len(facts) and len(body_ids) >= slot_positions[fact_idx]:
            f_txt = "\n" + facts[fact_idx] + "\n"
            if f"unlocks secret code {code}" in f_txt:
                last_hop_blk = len(body_ids) // 64
            body_ids.extend(tokenizer.encode(f_txt, add_special_tokens=False))
            fact_idx += 1
        else:
            d = distractors[rng.randrange(len(distractors))]
            body_ids.extend(tokenizer.encode(d + "\n", add_special_tokens=False))
    while fact_idx < len(facts):
        f_txt = "\n" + facts[fact_idx] + "\n"
        if f"unlocks secret code {code}" in f_txt:
            last_hop_blk = max(0, min(n_blocks - 2, (body_budget - 40) // 64))
        body_ids = body_ids[: max(1, body_budget - 40)] + tokenizer.encode(
            f_txt, add_special_tokens=False
        )
        fact_idx += 1

    body_ids = body_ids[:body_budget]
    full_ids = (body_ids + q_ids)[:seq_len]
    labels = [-100] * len(full_ids)
    ans_len = min(len(ans_ids), len(full_ids) - 1)
    for j in range(ans_len):
        labels[len(full_ids) - ans_len + j] = full_ids[len(full_ids) - ans_len + j]

    return (
        torch.tensor([full_ids], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
        last_hop_blk,
        code,
    )


# =============================================================================
# Unified Quartz Omni-Modal Decision Forward (for Stage 3A & Evaluation)
# =============================================================================


def quartz_omni_decision_forward(
    qmodel: Quartz4BModel,
    batch: dict[str, Any],
    use_sparse_if_long: bool = True,
    long_thresh: int = 1024,
    top_k_blocks: int = 16,
    num_loops: int = 1,
) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
    """
    Runs omni-modal Gemma 4 E4B (Vision + Video + Audio + Text + [PONDER]) -> `TwoStageJointSchemaHead`.
    - For standard short batched examples (L < long_thresh), uses batched dense decoder (identical to
      `quartz` with top_k >= N_b, maximally fast on Tensor Cores!).
    - For single-item long haystacks (B == 1 and L >= long_thresh), runs through `Quartz4BModel.forward_backbone`
      (`regime="nsa_dual"`, returning `router_scores` for `router_supervision_loss`!).
    """
    samples: list[PackedSample] = batch["samples"]
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    device = input_ids.device
    head_dtype = next(qmodel.schema_head.parameters()).dtype

    bb = qmodel.hf_model.model
    cfg = bb.config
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

    # Frozen ViT / Conformer encoders
    pixel_values = batch.get("pixel_values")
    image_position_ids = batch.get("image_position_ids")
    if pixel_values is not None and image_position_ids is not None:
        with torch.no_grad():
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

    router_scores: dict[int, torch.Tensor] = {}
    if (
        use_sparse_if_long
        and input_ids.shape[0] == 1
        and input_ids.shape[1] >= long_thresh
    ):
        qout = qmodel.forward_backbone(
            input_ids=llm_input_ids,
            inputs_embeds=inputs_embeds,
            regime="nsa_dual",
            top_k=top_k_blocks,
            num_loops=num_loops,
            compute_lm_logits=False,
        )
        hidden = qout.last_hidden_state.to(dtype=head_dtype)
        router_scores = qout.router_scores
    else:
        lm_out = lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            per_layer_inputs=per_layer_inputs,
            use_cache=False,
            logits_to_keep=0,
            return_dict=True,
        )
        hidden = lm_out.last_hidden_state.to(dtype=head_dtype)

    B = len(samples)
    D = qmodel.d_model
    max_state_len = max(s.state_span[1] - s.state_span[0] for s in samples)
    max_nq = batch["question_mask"].shape[1]
    max_no = batch["option_mask"].shape[2]

    state_hidden = torch.zeros((B, max_state_len, D), device=device, dtype=head_dtype)
    state_mask = torch.zeros((B, max_state_len), device=device, dtype=torch.bool)
    question_slots = torch.zeros((B, max_nq, D), device=device, dtype=head_dtype)
    option_slots = torch.zeros((B, max_nq, max_no, D), device=device, dtype=head_dtype)

    def _n_frames(s: PackedSample) -> int:
        if s.media_frame_span is not None:
            return s.media_frame_span[1] - s.media_frame_span[0]
        if s.video_frame_spans:
            return len(s.video_frame_spans)
        return 0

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
            for idx_i in range(ilen):
                gy = min(idx_i // max(gw, 1), max(gh - 1, 0))
                gx = idx_i % max(gw, 1)
                image_token_coords[b, idx_i, 0] = (gx + 0.5) / max(gw, 1)
                image_token_coords[b, idx_i, 1] = (gy + 0.5) / max(gh, 1)

        if has_txt and s.text_token_span is not None:
            ta, tb = s.text_token_span
            text_token_hidden[b, : tb - ta] = hidden[b, ta:tb]
            text_token_mask[b, : tb - ta] = True

        for q, (qa, qb) in enumerate(s.question_spans):
            question_slots[b, q] = qmodel.question_pooler.pool_span(hidden[b, qa:qb])
            for o, (oa, ob) in enumerate(s.option_spans[q]):
                option_slots[b, q, o] = qmodel.option_pooler.pool_span(hidden[b, oa:ob])

    out = qmodel.schema_head(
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
    return out, router_scores


@torch.no_grad()
def evaluate_v4_omni(
    qmodel: Quartz4BModel,
    val_examples: list[DecisionExample],
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    qmodel.eval()
    all_preds: dict[str, dict[str, Any]] = {}
    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        out, _ = quartz_omni_decision_forward(qmodel, batch, use_sparse_if_long=False)
        all_preds.update(decode_batch_predictions(batch["samples"], out))
    return evaluate_predictions(val_examples, all_preds)


def fit_posthoc_calibration(
    qmodel: Quartz4BModel,
    calib_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    qmodel.eval()
    dir_logits_list, dir_tgt_list = [], []
    beta_logits_list, beta_tgt_list = [], []
    with torch.no_grad():
        for raw_batch in calib_loader:
            batch = _move_batch(raw_batch, device)
            out, _ = quartz_omni_decision_forward(
                qmodel, batch, use_sparse_if_long=False
            )
            is_abs = batch["is_abstention"]
            sv = (
                batch["question_mask"]
                & batch["is_single"]
                & (~is_abs)
                & (batch["target_idx"] >= 0)
            )
            if sv.any():
                for b, q in zip(*torch.where(sv)):
                    bi, qi = int(b.item()), int(q.item())
                    om = batch["option_mask"][bi, qi]
                    dir_logits_list.append(out["logits"][bi, qi][om].float().cpu())
                    dir_tgt_list.append(int(batch["target_idx"][bi, qi].item()))
            mv = batch["question_mask"] & batch["is_multi"] & (~is_abs)
            if mv.any():
                for b, q in zip(*torch.where(mv)):
                    bi, qi = int(b.item()), int(q.item())
                    om = batch["option_mask"][bi, qi]
                    beta_logits_list.append(
                        out["beta_logits"][bi, qi][om].float().cpu()
                    )
                    beta_tgt_list.append(
                        batch["multi_targets"][bi, qi][om].float().cpu()
                    )

    res = {"scale_dir": 1.0, "shift_dir": 0.0, "scale_beta": 1.0, "shift_beta": 0.0}
    if len(dir_logits_list) >= 32:
        log_s = torch.zeros(1, requires_grad=True)
        shift = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([log_s, shift], lr=0.05)
        for _ in range(150):
            opt.zero_grad()
            s = torch.exp(log_s).clamp(0.25, 4.0)
            loss_acc = torch.zeros(1)
            for lg, tgt in zip(dir_logits_list, dir_tgt_list):
                alpha = F.softplus(lg * s + shift) + 1.0
                probs = alpha / alpha.sum().clamp(min=1e-6)
                nll = -torch.log(probs[tgt].clamp(min=1e-6))
                oh = torch.zeros_like(probs)
                oh[tgt] = 1.0
                brier = ((probs - oh) ** 2).mean()
                loss_acc = loss_acc + (nll + 2.0 * brier)
            (loss_acc / len(dir_logits_list)).backward()
            opt.step()
        sd = float(torch.exp(log_s).clamp(0.25, 4.0).item())
        bd = float(shift.item())
        with torch.no_grad():
            lin = qmodel.schema_head.option_scorer[3]
            lin.weight.mul_(sd)
            lin.bias.mul_(sd).add_(bd)
        res["scale_dir"], res["shift_dir"] = sd, bd

    if len(beta_logits_list) >= 16:
        all_bl = torch.cat(beta_logits_list, dim=0)
        all_bt = torch.cat(beta_tgt_list, dim=0)
        log_sb = torch.zeros(1, requires_grad=True)
        shift_b = torch.zeros(1, requires_grad=True)
        opt_b = torch.optim.Adam([log_sb, shift_b], lr=0.05)
        for _ in range(150):
            opt_b.zero_grad()
            sb = torch.exp(log_sb).clamp(0.25, 4.0)
            ba = F.softplus(all_bl * sb + shift_b) + 1.0
            p = ba[:, 0] / ba.sum(dim=-1).clamp(min=1e-6)
            bce = -(
                all_bt * torch.log(p.clamp(min=1e-6))
                + (1.0 - all_bt) * torch.log((1.0 - p).clamp(min=1e-6))
            ).mean()
            brier = ((p - all_bt) ** 2).mean()
            (bce + 2.0 * brier).backward()
            opt_b.step()
        sb_v = float(torch.exp(log_sb).clamp(0.25, 4.0).item())
        bb_v = float(shift_b.item())
        with torch.no_grad():
            lin_b = qmodel.schema_head.beta_option_scorer[3]
            lin_b.weight.mul_(sb_v)
            lin_b.bias.mul_(sb_v).add_(bb_v)
        res["scale_beta"], res["shift_beta"] = sb_v, bb_v
    return res


def compute_chat_kl_anchor(
    qmodel: Quartz4BModel,
    anchor_ids: torch.LongTensor,
    teacher_top_vals: torch.Tensor,
    teacher_top_idx: torch.LongTensor,
) -> torch.Tensor:
    lm = qmodel.hf_model.model.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )
    embeds = base_lm.embed_tokens(anchor_ids)
    pli = (
        base_lm.get_per_layer_inputs(anchor_ids, embeds)
        if base_lm.hidden_size_per_layer_input
        else None
    )
    out = lm(
        inputs_embeds=embeds, per_layer_inputs=pli, use_cache=False, return_dict=True
    )
    logits = qmodel.lm_head(out.last_hidden_state).float()
    cap = float(getattr(qmodel.text_cfg, "final_logit_softcapping", 30.0) or 30.0)
    logits = torch.tanh(logits / cap) * cap
    logp = F.log_softmax(logits, dim=-1)
    sel = torch.gather(logp, dim=-1, index=teacher_top_idx)
    tp = F.softmax(teacher_top_vals.float(), dim=-1)
    tlp = F.log_softmax(teacher_top_vals.float(), dim=-1)
    return (tp * (tlp - sel)).sum(dim=-1).mean()


def teacher_aligned_mtp_hybrid_loss(
    drafter: QuartzMTPDrafter,
    coda_hidden: torch.Tensor,  # [B, L, D]
    input_ids: torch.LongTensor,  # [B, L]
    teacher_top_vals: torch.Tensor,  # [B, L, K_top]
    teacher_top_idx: torch.LongTensor,  # [B, L, K_top]
    embed_tokens: nn.Module,
    lm_head_fn,
    kl_weight: float = 0.6,
) -> tuple[torch.Tensor, list[float]]:
    """
    Hybrid EAGLE-2 / DeepSeek-V3 teacher-aligned MTP loss:
      `kl_weight * top-K_vocab KL(E4B_teacher || MTP_head) + (1 - kl_weight) * CE(argmax_teacher)`
    """
    _, L, _ = coda_hidden.shape
    tok_embeds = embed_tokens(input_ids).to(coda_hidden.dtype)
    total_loss = torch.zeros((), device=coda_hidden.device, dtype=torch.float32)
    per_head_acc: list[float] = []
    h_cur = coda_hidden
    valid = 0
    for k, head in enumerate(drafter.heads):
        shift_in = k + 1
        if L <= shift_in + 1:
            break
        T_len = L - shift_in
        h_in = h_cur[:, :T_len, :]
        e_in = tok_embeds[:, shift_in : shift_in + T_len, :]
        tv = teacher_top_vals[:, shift_in : shift_in + T_len, :].float()
        ti = teacher_top_idx[:, shift_in : shift_in + T_len, :]
        y_top1 = ti[..., 0]

        h_next = head(h_in, e_in)
        logits = lm_head_fn(h_next).float()
        logp = F.log_softmax(logits, dim=-1)
        sel = torch.gather(logp, dim=-1, index=ti)
        tp = F.softmax(tv, dim=-1)
        tlp = F.log_softmax(tv, dim=-1)
        kl_k = (tp * (tlp - sel)).sum(dim=-1).mean()
        ce_k = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_top1.reshape(-1))
        total_loss = total_loss + (kl_weight * kl_k + (1.0 - kl_weight) * ce_k)
        valid += 1
        with torch.no_grad():
            per_head_acc.append(
                float((logits.argmax(dim=-1) == y_top1).float().mean().item())
            )
        h_cur = h_next
    return total_loss / max(valid, 1), per_head_acc


# =============================================================================
# Main 3-Stage Training Orchestrator
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train quartz-4b-v1 or quartz-2b-v1 (3 Stages + MTP K=3)"
    )
    parser.add_argument("--variant", choices=["4b", "2b"], default="4b")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--warm-start-dir", type=Path, default=None)
    parser.add_argument("--base-hf", type=str, default=None)
    parser.add_argument("--s1-steps", type=int, default=220)
    parser.add_argument("--s2-steps", type=int, default=200)
    parser.add_argument("--s3a-warmup-samples", type=int, default=10000)
    parser.add_argument("--s3a-lora-samples", type=int, default=18000)
    parser.add_argument("--s3b-self-rollouts", type=int, default=144)
    parser.add_argument("--s3b-text-chunks", type=int, default=640)
    parser.add_argument("--s3b-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.variant == "2b":
        args.out_dir = args.out_dir or (QUARTZ_ROOT / "checkpoints" / "quartz_2b_v1")
        args.warm_start_dir = args.warm_start_dir or (
            SIFT_ROOT / "checkpoints" / "e2b_v4" / "merged"
        )
        args.base_hf = args.base_hf or "google/gemma-4-E2B-it"
        head_num_heads = 8
        mtp_inter = 1536
        model_label = "quartz-2b-v1"
    else:
        args.out_dir = args.out_dir or (QUARTZ_ROOT / "checkpoints" / "quartz_4b_v1")
        args.warm_start_dir = args.warm_start_dir or (
            SIFT_ROOT / "checkpoints" / "e4b_v1" / "merged"
        )
        args.base_hf = args.base_hf or "google/gemma-4-E4B-it"
        head_num_heads = 16
        mtp_inter = 2560
        model_label = "quartz-4b-v1"

    t_global = time.perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    stage_log: dict[str, Any] = {
        "variant": args.variant,
        "model": model_label,
        "args": {k: str(v) for k, v in vars(args).items()},
    }

    print("=" * 78)
    print(f"  {model_label.upper()} FULL 3-STAGE TRAINING ORCHESTRATOR (RTX 5090)")
    print("=" * 78)

    # 1. Load processor + base Gemma 4 IT (for lm_head) + warm-start sift merged weights
    processor = AutoProcessor.from_pretrained(
        str(args.warm_start_dir / "processor"), local_files_only=True
    )
    tokenizer = processor.tokenizer
    pad_id = int(tokenizer.pad_token_id)

    print(
        f"[Init] Loading stock {args.base_hf} + warm-starting backbone/head from {args.warm_start_dir}..."
    )
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        args.base_hf, dtype=torch.bfloat16, local_files_only=True
    )
    warm_bb = Gemma4Model.from_pretrained(
        str(args.warm_start_dir / "backbone"),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    hf_model.model.load_state_dict(warm_bb.state_dict(), strict=True)
    # Re-tie lm_head to embed_tokens (Gemma 4 default)
    hf_model.tie_weights()
    del warm_bb
    gc.collect()

    qmodel = Quartz4BModel(
        hf_model=hf_model,
        num_ponder_tokens=4,
        max_loops=3,
        default_top_k=16,
        mtp_steps=3,
        mtp_intermediate=mtp_inter,
        head_num_heads=head_num_heads,
    )
    # Offload 5.6 GB PLE lookup table to CPU (0.0 numerical diff, saves 5.6 GB VRAM!)
    offload_ple_table_to_cpu(qmodel.text_model)
    ple_tbl = qmodel.text_model.embed_tokens_per_layer
    qmodel.text_model.embed_tokens_per_layer = None
    qmodel.to(device)
    qmodel.text_model.embed_tokens_per_layer = ple_tbl

    # Keep head, poolers, ponder, global routers, looped core in FP32 for crisp calibration & gradients!
    qmodel.ponder_embeds.data = qmodel.ponder_embeds.data.float()
    qmodel.question_pooler.float()
    qmodel.option_pooler.float()
    qmodel.schema_head.float()
    qmodel.looped_core.float()
    for qa in qmodel.quartz_global_attns.values():
        if qa.compressor is not None:
            qa.compressor.float()
        qa.query_gate.float()
        qa.gate_scale.data = qa.gate_scale.data.float()

    # Warm-start System-1 head from e4b_v1 (strict=False initializes new v4 `box` & `text_span` sub-heads!)
    hp = torch.load(
        args.warm_start_dir / "head_and_ponder.pt",
        map_location="cpu",
        weights_only=False,
    )
    qmodel.ponder_embeds.data.copy_(hp["ponder_embeds"].float().to(device))
    qmodel.question_pooler.load_state_dict(hp["question_pooler"], strict=False)
    qmodel.option_pooler.load_state_dict(hp["option_pooler"], strict=False)
    missing, unexpected = qmodel.schema_head.load_state_dict(
        hp["schema_head"], strict=False
    )
    print(
        f"[Init] Warm-started e4b_v1 head (new v4 box/text_span keys={len(missing)}, unexpected={len(unexpected)}) "
        f"| VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # Pre-cache frozen E4B chat-KL anchor targets (16 prompts in ONE batched generate call!)
    print(
        "[Init] Pre-caching frozen E4B chat-KL anchor logits (16 prompts, batch=16)..."
    )
    chat_anchors = []
    qmodel.eval()
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    with torch.no_grad():
        cstrs = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for msg in CHAT_ANCHOR_PROMPTS
        ]
        enc = tokenizer(cstrs, return_tensors="pt", padding=True).to(device)
        gens = qmodel.hf_model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=48,
            do_sample=False,
        )
        cap = float(getattr(qmodel.text_cfg, "final_logit_softcapping", 30.0) or 30.0)
        for bi in range(gens.shape[0]):
            # Strip left padding tokens cleanly
            row = gens[bi]
            non_pad = (row != pad_id).nonzero(as_tuple=True)[0]
            seq = (
                row[non_pad[0] :].unsqueeze(0) if len(non_pad) > 0 else row.unsqueeze(0)
            )
            lm_out = qmodel.text_model(input_ids=seq, use_cache=False)
            logits = qmodel.lm_head(lm_out.last_hidden_state).float()
            logits = torch.tanh(logits / cap) * cap
            tv, ti = torch.topk(logits, k=32, dim=-1)
            chat_anchors.append((seq.cpu(), tv.to(torch.bfloat16).cpu(), ti.cpu()))
    tokenizer.padding_side = orig_pad_side
    print(
        f"[Init] Cached {len(chat_anchors)} chat-KL anchors (avg len {sum(x[0].shape[1] for x in chat_anchors)/len(chat_anchors):.1f} toks)"
    )

    train_texts = load_texts(SIFT_ROOT / "data" / "train_omni_v4.jsonl", 2000)
    val_texts = load_texts(SIFT_ROOT / "data" / "val_omni_v4.jsonl", 400)

    # =========================================================================
    # STAGE 1: Sparse Global Distillation (4 BlockCompressors + 7 query_gates)
    # =========================================================================
    s1_ckpt = args.out_dir / "stage1_sparse.pt"
    if s1_ckpt.exists():
        print(f"\n[Stage 1] Resuming from {s1_ckpt}")
        sd = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
        qmodel.quartz_global_attns.load_state_dict(sd["quartz_global_attns"])
        stage_log["stage1"] = sd.get("metrics", {})
    else:
        print(
            f"\n[Stage 1] Sparse Global Distillation ({args.s1_steps} steps, L=1024..1536, top_k in {{4,8,12}})..."
        )
        t_s1 = time.perf_counter()
        s1_params = configure_trainable_params(qmodel, stage=1)
        print(f"  Trainable params: {sum(p.numel() for p in s1_params):,}")
        opt_s1 = torch.optim.AdamW(s1_params, lr=2.5e-3, weight_decay=0.01)
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s1, T_max=args.s1_steps, eta_min=1e-4
        )

        tr_chunks_1k = make_text_chunks(
            tokenizer, train_texts, seq_len=1024, n=max(args.s1_steps, 256), seed=101
        )
        val_chunks_1k = make_text_chunks(
            tokenizer, val_texts, seq_len=1024, n=12, seed=202
        )
        tail_n = 192

        def _eval_sparse(chunks, top_k_eval: int) -> dict[str, float]:
            qmodel.eval()
            kls, ags, dnlls = [], [], []
            with torch.no_grad():
                for ch in chunks:
                    ids = ch.to(device)
                    d_out = qmodel.forward_backbone(
                        input_ids=ids,
                        regime="dense",
                        num_loops=1,
                        compute_lm_logits=True,
                        logits_last_n=tail_n,
                    )
                    s_out = qmodel.forward_backbone(
                        input_ids=ids,
                        regime="nsa_dual",
                        top_k=top_k_eval,
                        num_loops=1,
                        compute_lm_logits=True,
                        logits_last_n=tail_n,
                    )
                    dl = d_out.logits.float()
                    sl = s_out.logits.float()
                    tv, ti = torch.topk(dl, k=64, dim=-1)
                    slp = F.log_softmax(sl, dim=-1)
                    tp = F.softmax(tv, dim=-1)
                    tlp = F.log_softmax(tv, dim=-1)
                    kl = (tp * (tlp - torch.gather(slp, -1, ti))).sum(-1).mean().item()
                    ag = (dl.argmax(-1) == sl.argmax(-1)).float().mean().item()
                    tgt = ids[:, -tail_n + 1 :]
                    d_nll = F.cross_entropy(
                        dl[:, :-1].reshape(-1, dl.shape[-1]), tgt.reshape(-1)
                    ).item()
                    s_nll = F.cross_entropy(
                        sl[:, :-1].reshape(-1, sl.shape[-1]), tgt.reshape(-1)
                    ).item()
                    kls.append(kl)
                    ags.append(ag)
                    dnlls.append(s_nll - d_nll)
            return {
                "kl": round(sum(kls) / len(kls), 4),
                "top1_agree": round(sum(ags) / len(ags), 4),
                "delta_nll": round(sum(dnlls) / len(dnlls), 4),
            }

        s1_before = {f"top_{k}": _eval_sparse(val_chunks_1k, k) for k in (4, 8)}
        print("  Stage 1 before:", s1_before)

        for step in range(args.s1_steps):
            ids = tr_chunks_1k[step % len(tr_chunks_1k)].to(device)
            tk = [4, 6, 8, 12][step % 4]
            with torch.no_grad():
                d_out = qmodel.forward_backbone(
                    input_ids=ids,
                    regime="dense",
                    num_loops=1,
                    compute_lm_logits=True,
                    logits_last_n=tail_n,
                )
                tv, ti = torch.topk(d_out.logits.float(), k=64, dim=-1)
                del d_out
            qmodel.train()
            opt_s1.zero_grad(set_to_none=True)
            s_out = qmodel.forward_backbone(
                input_ids=ids,
                regime="nsa_dual",
                top_k=tk,
                num_loops=1,
                compute_lm_logits=True,
                logits_last_n=tail_n,
                grad_checkpoint=True,
            )
            sl = s_out.logits.float()
            slp = F.log_softmax(sl, dim=-1)
            tp = F.softmax(tv, dim=-1)
            tlp = F.log_softmax(tv, dim=-1)
            loss = (tp * (tlp - torch.gather(slp, -1, ti))).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            opt_s1.step()
            sched_s1.step()
            if (step + 1) % 25 == 0 or step == 0:
                print(
                    f"  [Stage 1 step {step+1:3d}/{args.s1_steps}] top_k={tk:2d} kl={loss.item():.4f} "
                    f"| {time.perf_counter()-t_s1:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB"
                )

        s1_after = {f"top_{k}": _eval_sparse(val_chunks_1k, k) for k in (4, 8)}
        s1_metrics = {
            "before": s1_before,
            "after": s1_after,
            "elapsed_sec": round(time.perf_counter() - t_s1, 1),
        }
        print("  Stage 1 after:", s1_after)
        torch.save(
            {
                "quartz_global_attns": qmodel.quartz_global_attns.state_dict(),
                "metrics": s1_metrics,
            },
            s1_ckpt,
        )
        stage_log["stage1"] = s1_metrics

    # =========================================================================
    # STAGE 2: Looped Core (12..23) LoRA r=16 + Zero-Init Gates (T=1..3)
    # =========================================================================
    s2_ckpt = args.out_dir / "stage2_looped_merged.pt"
    if s2_ckpt.exists():
        print(f"\n[Stage 2] Resuming from {s2_ckpt}")
        sd = torch.load(s2_ckpt, map_location="cpu", weights_only=False)
        qmodel.looped_core.load_state_dict(sd["looped_core"])
        qmodel.text_model.layers.load_state_dict(sd["core_layers_sd"], strict=False)
        stage_log["stage2"] = sd.get("metrics", {})
    else:
        print(
            f"\n[Stage 2] Looped Core (12..23) LoRA r=16 + Loop Gates ({args.s2_steps} steps, 2/3-hop GraphWalks)..."
        )
        t_s2 = time.perf_counter()
        for p in qmodel.parameters():
            p.requires_grad = False
        for p in qmodel.looped_core.parameters():
            p.requires_grad = True

        # Attach PEFT LoRA r=16 ONLY to Looped Core layers 12..23 (q/k/v/o_proj)
        core_targets = []
        for li in range(qmodel.looped_core.core_start, qmodel.looped_core.core_end):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                core_targets.append(f"layers.{li}.self_attn.{proj}")
        core_lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=core_targets,
            bias="none",
        )
        qmodel.hf_model.model.language_model = get_peft_model(
            qmodel.hf_model.model.language_model, core_lora_cfg
        )
        qmodel.text_model = qmodel.hf_model.model.language_model.base_model.model

        # Re-bind QuartzGlobalAttention base_attn references to the LoRA-wrapped self_attn modules
        for li_str, qa in qmodel.quartz_global_attns.items():
            qa.base_attn = qmodel.text_model.layers[int(li_str)].self_attn

        lora_core_params = [
            p
            for p in qmodel.hf_model.model.language_model.parameters()
            if p.requires_grad
        ]
        loop_gate_params = list(qmodel.looped_core.parameters())
        print(
            f"  Stage 2 trainable: Core-LoRA={sum(p.numel() for p in lora_core_params):,}, "
            f"LoopGates={sum(p.numel() for p in loop_gate_params):,}"
        )
        opt_s2 = torch.optim.AdamW(
            [
                {"params": lora_core_params, "lr": 1.5e-4, "weight_decay": 0.01},
                {"params": loop_gate_params, "lr": 3.0e-3, "weight_decay": 0.01},
            ]
        )
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=args.s2_steps, eta_min=1e-5
        )

        rng_tr = random.Random(2026)
        rng_val = random.Random(9090)
        val_mh = [
            make_multihop_sample(
                tokenizer, val_texts, rng_val, seq_len=1024, hops=(2 if i < 20 else 3)
            )
            for i in range(32)
        ]

        def _eval_multihop(n_loops: int) -> dict[str, float]:
            qmodel.eval()
            nlls, exacts, recalls = [], [], []
            with torch.no_grad():
                for ids_c, lbl_c, gold_b, code in val_mh:
                    ids = ids_c.to(device)
                    lbl = lbl_c.to(device)
                    out = qmodel.forward_backbone(
                        input_ids=ids,
                        regime="nsa_dual",
                        top_k=8,
                        num_loops=n_loops,
                        compute_lm_logits=True,
                        logits_last_n=32,
                    )
                    sl = out.logits[:, :-1, :].float()
                    tl = lbl[:, -31:]
                    nll = F.cross_entropy(
                        sl.reshape(-1, sl.shape[-1]), tl.reshape(-1), ignore_index=-100
                    ).item()
                    nlls.append(nll)
                    mask = tl[0] != -100
                    exacts.append(
                        float((sl[0].argmax(-1)[mask] == tl[0][mask]).all().item())
                    )
                    sel_donor = out.selected_blocks.get(qmodel.donor_global_layer)
                    hit = 0.0
                    if sel_donor is not None:
                        sel_last = (
                            sel_donor[0, :, -1, :]
                            if sel_donor.ndim == 4
                            else sel_donor[0]
                        )
                        hit = float(gold_b in sel_last.reshape(-1).tolist())
                    recalls.append(hit)
            return {
                "nll": round(sum(nlls) / len(nlls), 4),
                "exact_acc": round(sum(exacts) / len(exacts), 4),
                "hop_block_recall": round(sum(recalls) / len(recalls), 4),
            }

        for step in range(args.s2_steps):
            hops = 2 if (step % 3 != 2) else 3
            ids_c, lbl_c, _, _ = make_multihop_sample(
                tokenizer, train_texts, rng_tr, seq_len=1024, hops=hops
            )
            ids, lbl = ids_c.to(device), lbl_c.to(device)
            n_loops = 3 if (step % 2 == 0) else 2
            qmodel.train()
            opt_s2.zero_grad(set_to_none=True)
            out = qmodel.forward_backbone(
                input_ids=ids,
                regime="nsa_dual",
                top_k=8,
                num_loops=n_loops,
                compute_lm_logits=True,
                logits_last_n=32,
                grad_checkpoint=True,
            )
            sl = out.logits[:, :-1, :].float()
            tl = lbl[:, -31:]
            ce = F.cross_entropy(
                sl.reshape(-1, sl.shape[-1]), tl.reshape(-1), ignore_index=-100
            )
            halt_reg = 0.01 * qmodel.looped_core.beta.abs().mean()
            loss = ce + halt_reg
            # Every 5th step: chat-KL anchor so System-2 chat stays untouched!
            if step % 5 == 0:
                a_ids, a_tv, a_ti = chat_anchors[(step // 5) % len(chat_anchors)]
                kl_chat = compute_chat_kl_anchor(
                    qmodel, a_ids.to(device), a_tv.to(device), a_ti.to(device)
                )
                loss = loss + 0.15 * kl_chat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_core_params + loop_gate_params, 1.0)
            opt_s2.step()
            sched_s2.step()
            if (step + 1) % 25 == 0 or step == 0:
                bvals = [round(x, 4) for x in qmodel.looped_core.beta.detach().tolist()]
                print(
                    f"  [Stage 2 step {step+1:3d}/{args.s2_steps}] hops={hops} T={n_loops} ce={ce.item():.4f} "
                    f"beta={bvals} | {time.perf_counter()-t_s2:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB"
                )

        s2_eval = {f"T={t}": _eval_multihop(t) for t in (1, 2, 3)}
        print("  Stage 2 held-out multi-hop eval:", s2_eval)

        # Merge Core LoRA cleanly back into layers 12..23!
        qmodel.hf_model.model.language_model = (
            qmodel.hf_model.model.language_model.merge_and_unload()
        )
        qmodel.text_model = qmodel.hf_model.model.language_model
        for li_str, qa in qmodel.quartz_global_attns.items():
            qa.base_attn = qmodel.text_model.layers[int(li_str)].self_attn

        s2_metrics = {
            "eval": s2_eval,
            "learned_beta": [
                round(x, 4) for x in qmodel.looped_core.beta.detach().tolist()
            ],
            "elapsed_sec": round(time.perf_counter() - t_s2, 1),
        }
        core_sd = {
            k: v.detach().cpu()
            for k, v in qmodel.text_model.layers.state_dict().items()
            if any(
                k.startswith(f"{li}.")
                for li in range(
                    qmodel.looped_core.core_start, qmodel.looped_core.core_end
                )
            )
        }
        torch.save(
            {
                "looped_core": qmodel.looped_core.state_dict(),
                "core_layers_sd": core_sd,
                "metrics": s2_metrics,
            },
            s2_ckpt,
        )
        stage_log["stage2"] = s2_metrics
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3A: Dual-Head v4 (All 7 Field Types + Haystacks + Coda LoRA + Calib)
    # =========================================================================
    s3a_ckpt = args.out_dir / "stage3a_dualhead_merged.pt"
    packer = DecisionPacker(processor, num_ponder_tokens=4)
    val_examples = resolve_media_paths(
        load_examples_jsonl(SIFT_ROOT / "data" / "val_omni_v4.jsonl"), SIFT_ROOT
    )
    val_ds = QuartzOmniDataset(val_examples, packer, permute=False, seed=42)
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=lambda b: collate_packed_batch(b, pad_id=pad_id),
    )

    if s3a_ckpt.exists():
        print(f"\n[Stage 3A] Resuming from {s3a_ckpt}")
        sd = torch.load(s3a_ckpt, map_location="cpu", weights_only=False)
        qmodel.ponder_embeds.data.copy_(sd["ponder_embeds"].to(device))
        qmodel.question_pooler.load_state_dict(sd["question_pooler"])
        qmodel.option_pooler.load_state_dict(sd["option_pooler"])
        qmodel.schema_head.load_state_dict(sd["schema_head"])
        qmodel.text_model.layers.load_state_dict(sd["coda_layers_sd"], strict=False)
        stage_log["stage3a"] = sd.get("metrics", {})
    else:
        print(
            "\n[Stage 3A] Full v4 Omni-Modal Dual-Head + Box/Span + Haystack + Coda LoRA + Calibration..."
        )
        t_s3a = time.perf_counter()
        all_train = resolve_media_paths(
            load_examples_jsonl(SIFT_ROOT / "data" / "train_omni_v4.jsonl"), SIFT_ROOT
        )
        calib_examples = all_train[-600:]
        pool_train = all_train[:-600]

        by_src: dict[str, list[DecisionExample]] = defaultdict(list)
        for ex in pool_train:
            by_src[ex.source].append(ex)

        # Step 3A-i: Rapid Head Warmup focusing on new v4 `box` & `text_span` + replay (backbone frozen)
        s3a_warmup_ckpt = args.out_dir / "stage3a_warmup.pt"
        rng_s3 = random.Random(303)
        grounding_ex = (
            by_src["coco_box"] + by_src["refcoco_box"] + by_src["squad_v2_span"]
        )
        replay_ex = [
            ex
            for ex in pool_train
            if ex.source not in ("coco_box", "refcoco_box", "squad_v2_span")
        ]
        rng_s3.shuffle(replay_ex)
        s3_warmup_ex = (
            grounding_ex
            + replay_ex[: max(1500, args.s3a_warmup_samples - len(grounding_ex))]
        )
        rng_s3.shuffle(s3_warmup_ex)

        loss_fn = CompositeDecisionLoss(
            w_ce=1.0,
            label_smoothing=0.05,
            w_brier=2.0,
            w_kl_soft=0.5,
            w_rps=0.5,
            w_dirichlet_kl=0.1,
        )

        # Freeze entire backbone; train ONLY head + poolers + ponder
        for p in qmodel.parameters():
            p.requires_grad = False
        qmodel.ponder_embeds.requires_grad = True
        head_params = (
            [qmodel.ponder_embeds]
            + list(qmodel.question_pooler.parameters())
            + list(qmodel.option_pooler.parameters())
            + list(qmodel.schema_head.parameters())
        )
        for p in head_params:
            p.requires_grad = True

        if args.s3a_warmup_samples <= 0:
            print(
                "  [3A-i] Skipping head warmup (--s3a-warmup-samples=0, warm-start head already has all 7 v4 field types!)"
            )
        elif s3a_warmup_ckpt.exists():
            print(f"  [3A-i] Resuming warmed head from {s3a_warmup_ckpt}")
            wsd = torch.load(s3a_warmup_ckpt, map_location="cpu", weights_only=False)
            qmodel.ponder_embeds.data.copy_(wsd["ponder_embeds"].to(device))
            qmodel.question_pooler.load_state_dict(wsd["question_pooler"])
            qmodel.option_pooler.load_state_dict(wsd["option_pooler"])
            qmodel.schema_head.load_state_dict(wsd["schema_head"])
        else:
            print(
                f"  [3A-i] Head Warmup on {len(s3_warmup_ex)} v4 grounding+replay examples (frozen backbone)..."
            )
            qmodel.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            qmodel.text_model.enable_input_require_grads()
            w_ds = QuartzOmniDataset(s3_warmup_ex, packer, permute=True, seed=31)
            w_loader = DataLoader(
                w_ds,
                batch_size=2,
                shuffle=True,
                num_workers=4,
                pin_memory=True,
                collate_fn=lambda b: collate_packed_batch(b, pad_id=pad_id),
            )
            opt_w = torch.optim.AdamW(head_params, lr=2.0e-4, weight_decay=0.01)
            total_w_opt = max(1, math.ceil(len(w_loader) / 8))
            sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_w, T_max=total_w_opt, eta_min=2e-5
            )

            qmodel.train()
            for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                mod = getattr(qmodel.hf_model.model, nm, None)
                if mod is not None:
                    mod.eval()

            opt_w.zero_grad(set_to_none=True)
            run_l = 0.0
            for step_i, raw_b in enumerate(w_loader):
                batch = _move_batch(raw_b, device)
                out, _ = quartz_omni_decision_forward(
                    qmodel, batch, use_sparse_if_long=False
                )
                losses = loss_fn(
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
                    is_box=batch.get("is_box"),
                    box_present_target=batch.get("box_present_target"),
                    box_target=batch.get("box_target"),
                    is_text_span=batch.get("is_text_span"),
                    text_present_target=batch.get("text_present_target"),
                    text_start_target=batch.get("text_start_target"),
                    text_end_target=batch.get("text_end_target"),
                    dirichlet_kl_weight=0.08,
                )
                (losses["loss"] / 8.0).backward()
                run_l += float(losses["loss"].item())
                if (step_i + 1) % 8 == 0 or (step_i + 1) == len(w_loader):
                    torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                    opt_w.step()
                    sched_w.step()
                    opt_w.zero_grad(set_to_none=True)
                if (step_i + 1) % 1000 == 0:
                    print(
                        f"    [3A-i micro {step_i+1}/{len(w_loader)}] loss={run_l/1000:.4f} "
                        f"| {time.perf_counter()-t_s3a:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB"
                    )
                    run_l = 0.0
            torch.save(
                {
                    "ponder_embeds": qmodel.ponder_embeds.detach().cpu(),
                    "question_pooler": qmodel.question_pooler.state_dict(),
                    "option_pooler": qmodel.option_pooler.state_dict(),
                    "schema_head": qmodel.schema_head.state_dict(),
                },
                s3a_warmup_ckpt,
            )

        # Step 3A-ii: Coda LoRA r=16 (layers 24..41) + Head + Dynamic 15% Haystacks + Chat-KL Anchor!
        print(
            f"  [3A-ii] Coda LoRA r=16 (layers 24..41) + Full v4 + Haystacks + Chat-KL Anchor..."
        )
        qmodel.text_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        qmodel.text_model.enable_input_require_grads()
        coda_targets = []
        for li in range(qmodel.looped_core.core_end, qmodel.num_layers):
            for proj in (
                "self_attn.q_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                coda_targets.append(f"layers.{li}.{proj}")
        coda_lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=coda_targets,
            bias="none",
        )
        qmodel.hf_model.model.language_model = get_peft_model(
            qmodel.hf_model.model.language_model, coda_lora_cfg
        )
        qmodel.text_model = qmodel.hf_model.model.language_model.base_model.model

        coda_lora_params = [
            p
            for p in qmodel.hf_model.model.language_model.parameters()
            if p.requires_grad
        ]
        for p in head_params:
            p.requires_grad = True
        print(
            f"    Trainable: Coda-LoRA={sum(p.numel() for p in coda_lora_params):,}, "
            f"Head+Ponder={sum(p.numel() for p in head_params):,}"
        )

        # Stratified high-coverage subset across ALL 28 train sources (100% of grounding, video, audio, multifield, ordinal!)
        balanced_ex: list[DecisionExample] = []
        for src, items in sorted(by_src.items()):
            items_copy = list(items)
            rng_s3.shuffle(items_copy)
            if src in (
                "coco_box",
                "refcoco_box",
                "squad_v2_span",
                "yelp_ordinal",
                "go_emotions",
                "synth_audio_timespan",
            ) or src.startswith(("synth_video", "synth_multifield")):
                balanced_ex.extend(items_copy)
            else:
                balanced_ex.extend(items_copy[: min(len(items_copy), 1200)])
        rng_s3.shuffle(balanced_ex)
        balanced_ex = balanced_ex[: args.s3a_lora_samples]

        s3_ds = QuartzOmniDataset(
            balanced_ex,
            packer,
            distractor_texts=train_texts,
            haystack_prob=0.10,
            haystack_tokens=1024,
            permute=True,
            seed=303,
        )
        s3_loader = DataLoader(
            s3_ds,
            batch_size=2,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=lambda b: collate_packed_batch(b, pad_id=pad_id),
        )
        grad_accum = 8
        total_opt = max(1, math.ceil(len(s3_loader) / grad_accum))
        opt_s3 = torch.optim.AdamW(
            [
                {"params": coda_lora_params, "lr": 4.0e-5, "weight_decay": 0.01},
                {"params": head_params, "lr": 6.0e-5, "weight_decay": 0.01},
            ]
        )
        sched_s3 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s3, T_max=total_opt, eta_min=5e-6
        )

        qmodel.train()
        for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mod = getattr(qmodel.hf_model.model, nm, None)
            if mod is not None:
                mod.eval()

        opt_s3.zero_grad(set_to_none=True)
        run_l = 0.0
        opt_step = 0
        for step_i, raw_b in enumerate(s3_loader):
            batch = _move_batch(raw_b, device)
            out, _ = quartz_omni_decision_forward(
                qmodel, batch, use_sparse_if_long=False
            )
            losses = loss_fn(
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
                is_box=batch.get("is_box"),
                box_present_target=batch.get("box_present_target"),
                box_target=batch.get("box_target"),
                is_text_span=batch.get("is_text_span"),
                text_present_target=batch.get("text_present_target"),
                text_start_target=batch.get("text_start_target"),
                text_end_target=batch.get("text_end_target"),
                dirichlet_kl_weight=0.10,
            )
            (losses["loss"] / float(grad_accum)).backward()
            run_l += float(losses["loss"].item())

            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(s3_loader):
                # Every 4th optimizer step: add chat-KL anchor to lock in fluent System-2 chat!
                if opt_step % 4 == 0:
                    a_ids, a_tv, a_ti = chat_anchors[
                        (opt_step // 4) % len(chat_anchors)
                    ]
                    kl_chat = compute_chat_kl_anchor(
                        qmodel, a_ids.to(device), a_tv.to(device), a_ti.to(device)
                    )
                    (0.20 * kl_chat).backward()
                torch.nn.utils.clip_grad_norm_(coda_lora_params + head_params, 1.0)
                opt_s3.step()
                sched_s3.step()
                opt_s3.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0 or opt_step == total_opt:
                    print(
                        f"    [3A-ii opt {opt_step}/{total_opt}] avg_loss={run_l / max(1, (step_i % (100 * grad_accum)) + 1):.4f} "
                        f"| {time.perf_counter()-t_s3a:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB"
                    )
                    run_l = 0.0

        # Merge Coda LoRA cleanly & disable gradient checkpointing
        qmodel.text_model.gradient_checkpointing_disable()
        qmodel.hf_model.model.language_model = (
            qmodel.hf_model.model.language_model.merge_and_unload()
        )
        qmodel.text_model = qmodel.hf_model.model.language_model
        for li_str, qa in qmodel.quartz_global_attns.items():
            qa.base_attn = qmodel.text_model.layers[int(li_str)].self_attn

        # Leak-free post-hoc affine calibration folded directly into FP32/FP16 head
        calib_ds = QuartzOmniDataset(calib_examples, packer, permute=False, seed=777)
        calib_loader = DataLoader(
            calib_ds,
            batch_size=4,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda b: collate_packed_batch(b, pad_id=pad_id),
        )
        calib_params = fit_posthoc_calibration(qmodel, calib_loader, device)
        print("  [3A] Post-hoc calibration folded:", calib_params)

        # Full val_omni_v4.jsonl evaluation (6,200 examples across ALL 20 sources & 7 modalities!)
        print("  [3A] Running FULL val_omni_v4.jsonl evaluation (6,200 examples)...")
        val_report = evaluate_v4_omni(qmodel, val_examples, val_loader, device)
        ov = val_report["overall"]
        print(
            f"  [3A VAL OVERALL] acc={ov.get('accuracy',0):.4f} macro_f1={ov.get('macro_f1',0):.4f} "
            f"brier={ov.get('brier_score',0):.4f} ece15={ov.get('ece_15',0):.4f} "
            f"abs_auroc={ov.get('abstention_auroc',0):.4f} "
            f"time_iou={ov.get('temporal_iou',0):.4f} box_iou={ov.get('box_iou',0):.4f} "
            f"span_f1={ov.get('text_span_f1',0):.4f} span_em={ov.get('text_span_em',0):.4f}"
        )
        (args.out_dir / "val_omni_v4_metrics.json").write_text(
            json.dumps(val_report, indent=2), encoding="utf-8"
        )

        coda_sd = {
            k: v.detach().cpu()
            for k, v in qmodel.text_model.layers.state_dict().items()
            if any(
                k.startswith(f"{li}.")
                for li in range(qmodel.looped_core.core_end, qmodel.num_layers)
            )
        }
        s3a_metrics = {
            "calib": calib_params,
            "val_overall": ov,
            "elapsed_sec": round(time.perf_counter() - t_s3a, 1),
        }
        torch.save(
            {
                "ponder_embeds": qmodel.ponder_embeds.detach().cpu(),
                "question_pooler": qmodel.question_pooler.state_dict(),
                "option_pooler": qmodel.option_pooler.state_dict(),
                "schema_head": qmodel.schema_head.state_dict(),
                "coda_layers_sd": coda_sd,
                "metrics": s3a_metrics,
            },
            s3a_ckpt,
        )
        stage_log["stage3a"] = s3a_metrics
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3B: High-Acceptance Teacher-Aligned MTP (K=3) Distillation
    # =========================================================================
    s3b_ckpt = args.out_dir / "stage3b_mtp.pt"
    if s3b_ckpt.exists():
        print(f"\n[Stage 3B] Resuming from {s3b_ckpt}")
        sd = torch.load(s3b_ckpt, map_location="cpu", weights_only=False)
        qmodel.mtp_drafter.load_state_dict(sd["mtp_drafter"])
        stage_log["stage3b"] = sd.get("metrics", {})
    else:
        print(
            f"\n[Stage 3B] Teacher-Aligned MTP K=3 Distillation ({args.s3b_self_rollouts} self-rollouts + {args.s3b_text_chunks} chunks, {args.s3b_epochs} epochs)..."
        )
        t_s3b = time.perf_counter()
        qmodel.eval()
        for p in qmodel.parameters():
            p.requires_grad = False
        qmodel.mtp_drafter.float().to(device)
        for p in qmodel.mtp_drafter.parameters():
            p.requires_grad = True

        # Generate diverse self-distilled chat + structured JSON + rationale rollouts from FINAL merged quartz-4b!
        rollout_templates = [
            "Write a concise JSON triage report for this incident: {snippet}",
            "Summarize the key facts and evidence in 3 bullet points: {snippet}",
            "Explain the root cause and recommended escalation path for: {snippet}",
            "Return a structured JSON object with fields summary, risk_level, confidence, and action for: {snippet}",
            "Provide a clear technical explanation answering this question: {snippet}",
            "List the main entities, dates, and action items mentioned in: {snippet}",
        ]
        rng_m = random.Random(4040)
        rollout_prompts: list[str] = []
        for ri in range(args.s3b_self_rollouts):
            if ri < len(CHAT_ANCHOR_PROMPTS):
                msg = CHAT_ANCHOR_PROMPTS[ri]
            else:
                snip = train_texts[rng_m.randrange(len(train_texts))][:260]
                msg = rollout_templates[ri % len(rollout_templates)].format(
                    snippet=snip
                )
            rollout_prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        rollout_seqs: list[torch.LongTensor] = []
        orig_ps = tokenizer.padding_side
        tokenizer.padding_side = "left"
        gen_bs = 16
        with torch.no_grad():
            for s0 in range(0, len(rollout_prompts), gen_bs):
                batch_strs = rollout_prompts[s0 : s0 + gen_bs]
                enc = tokenizer(batch_strs, return_tensors="pt", padding=True).to(
                    device
                )
                gens = qmodel.hf_model.generate(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    max_new_tokens=96,
                    do_sample=False,
                )
                for bi in range(gens.shape[0]):
                    row = gens[bi]
                    non_pad = (row != pad_id).nonzero(as_tuple=True)[0]
                    seq = (
                        row[non_pad[0] :].unsqueeze(0)
                        if len(non_pad) > 0
                        else row.unsqueeze(0)
                    )
                    rollout_seqs.append(seq.cpu())
                print(
                    f"  [3B] Generated {len(rollout_seqs)}/{args.s3b_self_rollouts} self-distilled chat/JSON rollouts"
                )
        tokenizer.padding_side = orig_ps

        prose_chunks = make_text_chunks(
            tokenizer, train_texts, seq_len=384, n=args.s3b_text_chunks, seed=707
        )
        val_mtp_chunks = make_text_chunks(
            tokenizer, val_texts, seq_len=384, n=24, seed=808
        )

        # Pre-cache final merged E4B hidden states + top-32 teacher logits (hybrid KL + argmax!)
        print("  [3B] Caching merged-backbone hidden states & top-32 teacher logits...")
        cap = float(getattr(qmodel.text_cfg, "final_logit_softcapping", 30.0) or 30.0)

        def _cache_mtp_items(
            seqs: list[torch.LongTensor],
        ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
            cached = []
            with torch.no_grad():
                for seq in seqs:
                    ids = seq.to(device)
                    h = qmodel.text_model(
                        input_ids=ids, use_cache=False
                    ).last_hidden_state
                    lg = qmodel.lm_head(h).float()
                    lg = torch.tanh(lg / cap) * cap
                    tv, ti = torch.topk(lg, k=32, dim=-1)
                    cached.append(
                        (ids.cpu(), h.cpu(), tv.to(torch.bfloat16).cpu(), ti.cpu())
                    )
            return cached

        # Repeat high-value self-distilled chat/JSON rollouts 2x so chat & JSON acceptance soar!
        tr_cached = _cache_mtp_items(prose_chunks) + _cache_mtp_items(rollout_seqs) * 2
        val_cached = _cache_mtp_items(val_mtp_chunks)

        def lm_head_capped(x: torch.Tensor) -> torch.Tensor:
            lg = qmodel.lm_head(x.to(torch.bfloat16)).float()
            return torch.tanh(lg / cap) * cap

        opt_m = torch.optim.AdamW(
            qmodel.mtp_drafter.parameters(), lr=1.5e-3, weight_decay=0.01
        )
        sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_m, T_max=args.s3b_epochs * len(tr_cached), eta_min=8e-5
        )
        ep_losses = []
        for ep in range(args.s3b_epochs):
            rng_m.shuffle(tr_cached)
            qmodel.mtp_drafter.train()
            ls = []
            for ids_c, h_c, tv_c, ti_c in tr_cached:
                opt_m.zero_grad(set_to_none=True)
                loss, _ = teacher_aligned_mtp_hybrid_loss(
                    qmodel.mtp_drafter,
                    h_c.to(device).float(),
                    ids_c.to(device),
                    tv_c.to(device),
                    ti_c.to(device),
                    qmodel.text_model.embed_tokens,
                    lm_head_capped,
                    kl_weight=0.6,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qmodel.mtp_drafter.parameters(), 1.0)
                opt_m.step()
                sched_m.step()
                ls.append(float(loss.item()))
            ml = round(sum(ls) / len(ls), 4)
            ep_losses.append(ml)
            print(f"  [3B MTP epoch {ep+1}/{args.s3b_epochs}] hybrid_loss={ml:.4f}")

        qmodel.mtp_drafter.eval()
        with torch.no_grad():
            vaccs = [[], [], []]
            for ids_c, h_c, tv_c, ti_c in val_cached:
                _, accs = teacher_aligned_mtp_hybrid_loss(
                    qmodel.mtp_drafter,
                    h_c.to(device).float(),
                    ids_c.to(device),
                    tv_c.to(device),
                    ti_c.to(device),
                    qmodel.text_model.embed_tokens,
                    lm_head_capped,
                )
                for ki, a in enumerate(accs):
                    vaccs[ki].append(a)
            mean_vaccs = [round(sum(x) / len(x), 4) for x in vaccs]
        print(
            "  [3B] Held-out val MTP teacher-match top-1 acc (heads 1..3):", mean_vaccs
        )

        s3b_metrics = {
            "epoch_losses": ep_losses,
            "val_head_top1_acc": {f"head_{k+1}": mean_vaccs[k] for k in range(3)},
            "num_self_rollouts": args.s3b_self_rollouts,
            "num_text_chunks": args.s3b_text_chunks,
            "elapsed_sec": round(time.perf_counter() - t_s3b, 1),
        }
        torch.save(
            {"mtp_drafter": qmodel.mtp_drafter.state_dict(), "metrics": s3b_metrics},
            s3b_ckpt,
        )
        stage_log["stage3b"] = s3b_metrics

    # =========================================================================
    # FINAL SAVE: Merged Backbone + Processor + Quartz Modules + LM Head
    # =========================================================================
    merged_dir = args.out_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n[Final] Saving complete merged quartz-4b-v1 checkpoint to {merged_dir}..."
    )

    # Restore PLE table on language_model cleanly before saving pretrained backbone
    qmodel.hf_model.model.save_pretrained(merged_dir / "backbone")
    processor.save_pretrained(merged_dir / "processor")
    torch.save(
        {
            "ponder_embeds": qmodel.ponder_embeds.detach().cpu(),
            "question_pooler": qmodel.question_pooler.state_dict(),
            "option_pooler": qmodel.option_pooler.state_dict(),
            "schema_head": qmodel.schema_head.state_dict(),
            "quartz_global_attns": {
                k: {
                    "compressor": (
                        qa.compressor.state_dict()
                        if qa.compressor is not None
                        else None
                    ),
                    "query_gate": qa.query_gate.state_dict(),
                    "gate_scale": qa.gate_scale.detach().cpu(),
                }
                for k, qa in qmodel.quartz_global_attns.items()
            },
            "looped_core": qmodel.looped_core.state_dict(),
            "mtp_drafter": qmodel.mtp_drafter.state_dict(),
        },
        merged_dir / "quartz_modules.pt",
    )
    torch.save(
        {"lm_head.weight": qmodel.lm_head.weight.detach().cpu()},
        merged_dir / "lm_head.pt",
    )

    stage_log["total_elapsed_sec"] = round(time.perf_counter() - t_global, 1)
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(stage_log, indent=2), encoding="utf-8"
    )
    print(
        f"[DONE] quartz-4b-v1 training finished in {stage_log['total_elapsed_sec']}s!"
    )


if __name__ == "__main__":
    main()
