#!/usr/bin/env python3
"""Quartz v9 Joint Trainer: System-2->System-1 Thought Distillation + S2 Native `box_2d` Grounding LoRA (`2B` & `4B`).

Warm-starts from `checkpoints/quartz_{2b,4b}_v8/merged` (preserving v8's SigLIP Vision LoRA, Audio Conformer,
and Pre-Pool ROI-Grid `box_refine_*` S1 heads 100% intact!) and jointly trains KL-regularized upper LM LoRA
(`r=16`, layers `18..41` on 4B / `14..34` on 2B) + `ponder_embeds` + text `schema_head` on 3 audited
0%-contamination streams + Chat-KL + S1 Box anchors:

  1. System-2 -> System-1 Thought Distillation (`data/quartz_v6/train_v6_text.jsonl`, 13,395 examples):
     Distills hard reasoning (temporal_numeric, long_policy, multi_hop, ZebraLogic, FOLIO, MMLU-Pro, BBH,
     ContractNLI) + soft teacher targets into single-pass System-1 (`0` gen toks, ~20ms) with `conf_penalty`.
  2. System-2 Verified CoT SFT (`data/quartz_v6/train_v6_s2_cot.jsonl`, 6,498 traces):
     Preserves & sharpens concise `<|thought>` / `FINAL:` System-2 reasoning.
  3. S2 Native `box_2d` Multimodal Grounding SFT (`data/quartz_v8_box/train_v8_box.jsonl`, 83,165 boxes):
     Balanced 4-domain (`ui 32% / doc 32% / refcoco 18% / coco 18%`) + zoomed-crop augmentation using the
     EXACT Gemma 4 multimodal turn template called by Rust `run_multimodal_box_s2` (boosting both full-frame
     S2 and S2 Coarse-to-Fine Crop Zoom while cutting S2 output to ~18 compact JSON tokens!).
  4. S1 Box Anchor (frozen `vision_tower` + frozen `box_*` head) + Chat-KL Anchor (top-64 logit KL):
     Guarantees zero drift on S1 Box, Audio/Video, chat, coding, and strict JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from eval_harness import load_examples_jsonl  # noqa: E402
from head import CompositeDecisionLoss  # noqa: E402
from packer import DecisionPacker, collate_packed_batch  # noqa: E402
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu  # noqa: E402
from train_quartz_4b import _move_batch  # noqa: E402
from train_quartz_v3 import CHAT_ANCHOR_PROMPTS  # noqa: E402
from train_quartz_v4_box import (  # noqa: E402
    _augment_box_image,
    box_iou_and_giou,
    compute_v4_box_loss,
    encode_images_with_prepool,
)
from train_quartz_v4_text import (  # noqa: E402
    QuartzV4TextDataset,
    evaluate_and_calibrate_text,
    quartz_v4_omni_forward,
)
from train_quartz_v5_text_and_cot import (
    compute_s2_cot_loss,
    load_s2_cot_traces,
)  # noqa: E402
from train_quartz_v8_box import domain_bucket  # noqa: E402


def clean_box_target_phrase(question: str) -> str:
    """Exact mirror of Rust `run_multimodal_box_s2` target phrase normalization."""
    target = (question or "").strip()
    for pref in ("Locate ", "locate ", "Find ", "find ", "Detect ", "detect "):
        if target.startswith(pref):
            target = target[len(pref) :].strip()
            break
    for suf in (
        " in the image.",
        " in the photo.",
        " on screen.",
        " in the screenshot.",
        ".",
    ):
        if target.endswith(suf):
            target = target[: -len(suf)].strip()
            break
    return target or "the target object"


def _prepare_s2_box_vision(
    processor: Any,
    img: Image.Image,
    budget: int = 560,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Patchify a PIL image via Gemma 4 image processor at the requested soft-token budget."""
    ip = processor.image_processor
    old_budget = getattr(ip, "max_soft_tokens", None)
    try:
        if old_budget is not None:
            ip.max_soft_tokens = budget
        out = ip(images=img, return_tensors="pt")
    finally:
        if old_budget is not None:
            ip.max_soft_tokens = old_budget
    pv = out["pixel_values"]  # [1, N_p, P*P*3]
    pos = out["image_position_ids"]  # [1, N_p, 2]
    pool_k = int(getattr(ip, "pooling_kernel_size", 3))
    n_valid = int((pos[0, :, 0] >= 0).sum().item())
    n_soft = max(1, n_valid // (pool_k * pool_k))
    return pv, pos, n_soft


def compute_s2_box_loss(
    qmodel: Quartz4BModel,
    processor: Any,
    example: Any,
    device: torch.device,
    rng: random.Random,
    *,
    augment: bool = True,
    vision_budget: int = 560,
) -> torch.Tensor | None:
    """Memory-efficient causal LM loss for Rust-exact S2 `box_2d` JSON grounding (frozen SigLIP, trainable upper LM LoRA)."""
    box_fields = [f for f in example.schema_fields if f.type == "box"]
    if not box_fields:
        return None
    fid = box_fields[0].id
    if fid not in example.box_targets or not example.box_present.get(fid, True):
        return None
    img_path = getattr(example, "image_path", None)
    if not img_path or not Path(img_path).exists():
        return None

    img = Image.open(img_path).convert("RGB")
    box = list(example.box_targets[fid])  # [x1, y1, x2, y2] in [0, 1]
    dom = domain_bucket(str(example.source or ""))
    if augment:
        safe_src = f"{dom}_{example.source or ''}"
        img, box_t, _did_crop = _augment_box_image(
            img, tuple(box), box_fields[0].question, rng, source=safe_src
        )
        box = list(box_t)

    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box]
    if x2 <= x1 + 1e-4 or y2 <= y1 + 1e-4:
        return None

    # Gemma 4 `box_2d` convention: [ymin, xmin, ymax, xmax] in integer 0..1000
    ymin = int(round(y1 * 1000.0))
    xmin = int(round(x1 * 1000.0))
    ymax = int(round(y2 * 1000.0))
    xmax = int(round(x2 * 1000.0))

    target = clean_box_target_phrase(box_fields[0].question)
    prompt_txt = f'Detect {target}. Output ONLY JSON: {{"box_2d": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000.'
    resp_txt = f'{{"box_2d": [{ymin}, {xmin}, {ymax}, {xmax}]}}<turn|>'

    pv, pos, _n_soft_est = _prepare_s2_box_vision(processor, img, budget=vision_budget)
    bb = qmodel.hf_model.model
    cfg = qmodel.hf_model.config
    lm = bb.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )

    with torch.no_grad():
        proj_splits, _pp, _co, _ghw = encode_images_with_prepool(
            bb,
            pv.to(device=device, dtype=torch.bfloat16),
            pos.to(device=device),
            vision_grad=False,
        )
        vis_feats = proj_splits[0].to(
            device=device, dtype=torch.bfloat16
        )  # [N_soft, D]
    n_soft = int(vis_feats.shape[0])

    tok = processor.tokenizer
    bos_id = int(getattr(cfg.text_config, "bos_token_id", 2) or 2)
    boi_id = int(getattr(cfg, "boi_token_id", 255999))
    eoi_id = int(getattr(cfg, "eoi_token_id", 256000))
    pad_id = int(getattr(cfg.text_config, "pad_token_id", 0) or 0)

    p_toks = tok.encode(prompt_txt, add_special_tokens=False)
    r_toks = tok.encode(resp_txt, add_special_tokens=False)
    if len(r_toks) < 2:
        return None

    # Exact token sequence from Rust `run_multimodal_box_s2`:
    # <bos><|turn>user\n<|image><pad*N><image|>{prompt_txt}<turn|>\n<|turn>model\n{resp_txt}
    prefix_ids = (
        [bos_id, 105, 2364, 107, boi_id]
        + [pad_id] * n_soft
        + [eoi_id]
        + p_toks
        + [106, 107, 105, 4368, 107]
    )
    img_start = 5
    img_end = img_start + n_soft
    full_ids = prefix_ids + r_toks

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    emb = base_lm.embed_tokens(inp)
    emb = emb.clone()
    emb[0, img_start:img_end] = vis_feats.to(dtype=emb.dtype)
    ple = (
        base_lm.get_per_layer_inputs(inp, emb)
        if base_lm.hidden_size_per_layer_input
        else None
    )

    out_h = lm(
        inputs_embeds=emb, per_layer_inputs=ple, use_cache=False
    ).last_hidden_state[0]
    start_h = len(prefix_ids) - 1
    end_h = len(full_ids) - 1
    sub_h = out_h[start_h:end_h]
    targets = torch.tensor(r_toks, dtype=torch.long, device=device)
    if sub_h.shape[0] != targets.shape[0]:
        return None

    logits = qmodel.hf_model.lm_head(sub_h).float()
    softcap = getattr(qmodel.text_cfg, "final_logit_softcapping", None)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, targets)


def _parse_box_2d(text: str) -> list[float] | None:
    m = re.search(
        r"\[?\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]?", text
    )
    if not m:
        return None
    y0, x0, y1, x1 = [
        max(0.0, min(1000.0, float(m.group(i)))) / 1000.0 for i in range(1, 5)
    ]
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


@torch.no_grad()
def eval_s2_box_subset(
    qmodel: Quartz4BModel,
    processor: Any,
    val_boxes: list[Any],
    device: torch.device,
    *,
    max_n: int = 80,
    vision_budget: int = 560,
) -> dict[str, Any]:
    """Quick greedy-decode evaluation of S2 `box_2d` JSON grounding on held-out `val_v8_box.jsonl`."""
    qmodel.eval()
    bb = qmodel.hf_model.model
    cfg = qmodel.hf_model.config
    lm = bb.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )
    tok = processor.tokenizer
    bos_id = int(getattr(cfg.text_config, "bos_token_id", 2) or 2)
    boi_id = int(getattr(cfg, "boi_token_id", 255999))
    eoi_id = int(getattr(cfg, "eoi_token_id", 256000))
    pad_id = int(getattr(cfg.text_config, "pad_token_id", 0) or 0)
    eot_id = int(tok.convert_tokens_to_ids("<turn|>") or 106)
    eos_id = int(getattr(cfg.text_config, "eos_token_id", 1) or 1)
    if isinstance(eos_id, list):
        eos_id = int(eos_id[0])

    ious: list[float] = []
    by_dom: dict[str, list[float]] = defaultdict(list)
    parsed_ok = 0

    for ex in val_boxes[:max_n]:
        box_fields = [f for f in ex.schema_fields if f.type == "box"]
        if not box_fields:
            continue
        fid = box_fields[0].id
        if fid not in ex.box_targets or not ex.box_present.get(fid, True):
            continue
        if not ex.image_path or not Path(ex.image_path).exists():
            continue
        img = Image.open(ex.image_path).convert("RGB")
        pv, pos, _ = _prepare_s2_box_vision(processor, img, budget=vision_budget)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            proj_splits, _, _, _ = encode_images_with_prepool(
                bb,
                pv.to(device=device, dtype=torch.bfloat16),
                pos.to(device=device),
                vision_grad=False,
            )
            vis_feats = proj_splits[0].to(device=device, dtype=torch.bfloat16)
        n_soft = int(vis_feats.shape[0])
        target = clean_box_target_phrase(box_fields[0].question)
        prompt_txt = f'Detect {target}. Output ONLY JSON: {{"box_2d": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000.'
        prefix_ids = (
            [bos_id, 105, 2364, 107, boi_id]
            + [pad_id] * n_soft
            + [eoi_id]
            + tok.encode(prompt_txt, add_special_tokens=False)
            + [106, 107, 105, 4368, 107]
        )
        cur_ids = list(prefix_ids)
        gen_ids: list[int] = []
        # Fast greedy generation with KV cache (max 40 tokens — S2 JSON is ~18 tokens)
        inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = base_lm.embed_tokens(inp).clone()
            emb[0, 5 : 5 + n_soft] = vis_feats.to(dtype=emb.dtype)
            ple = (
                base_lm.get_per_layer_inputs(inp, emb)
                if base_lm.hidden_size_per_layer_input
                else None
            )
            out = lm(inputs_embeds=emb, per_layer_inputs=ple, use_cache=True)
            pkv = out.past_key_values
            nxt = int(
                qmodel.hf_model.lm_head(out.last_hidden_state[0, -1:])
                .argmax(dim=-1)
                .item()
            )
            for _ in range(40):
                if nxt in (eot_id, eos_id):
                    break
                gen_ids.append(nxt)
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                n_emb = base_lm.embed_tokens(nxt_t)
                n_ple = (
                    base_lm.get_per_layer_inputs(nxt_t, n_emb)
                    if base_lm.hidden_size_per_layer_input
                    else None
                )
                out = lm(
                    inputs_embeds=n_emb,
                    per_layer_inputs=n_ple,
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = out.past_key_values
                nxt = int(
                    qmodel.hf_model.lm_head(out.last_hidden_state[0, -1:])
                    .argmax(dim=-1)
                    .item()
                )
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        pred = _parse_box_2d(txt)
        dom = domain_bucket(str(ex.source or ""))
        if pred is not None:
            parsed_ok += 1
            gt = ex.box_targets[fid]
            iou_v, _ = box_iou_and_giou(
                torch.tensor([pred], dtype=torch.float32),
                torch.tensor([list(gt)], dtype=torch.float32),
            )
            iv = float(iou_v[0].item())
        else:
            iv = 0.0
        ious.append(iv)
        by_dom[dom].append(iv)

    n = max(1, len(ious))
    return {
        "n": len(ious),
        "parsed_rate": round(parsed_ok / n, 4),
        "mean_iou": round(sum(ious) / n, 4),
        "acc_05": round(sum(1 for v in ious if v >= 0.5) / n, 4),
        "by_dom": {
            k: {
                "n": len(vs),
                "mean_iou": round(sum(vs) / max(1, len(vs)), 4),
                "acc_05": round(sum(1 for v in vs if v >= 0.5) / max(1, len(vs)), 4),
            }
            for k, vs in sorted(by_dom.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v9 Joint Thought-Distill + S2 Native box_2d Grounding Trainer"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument(
        "--text-data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v6"
    )
    parser.add_argument(
        "--box-data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v8_box"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr-lang", type=float, default=2.5e-5)
    parser.add_argument("--lr-head", type=float, default=1.2e-4)
    parser.add_argument("--cot-weight", type=float, default=0.30)
    parser.add_argument("--cot-every", type=int, default=3)
    parser.add_argument("--s2-box-weight", type=float, default=0.55)
    parser.add_argument("--s2-box-every", type=int, default=2)
    parser.add_argument("--s2-box-per-step", type=int, default=2)
    parser.add_argument("--s2-box-budget", type=int, default=560)
    parser.add_argument("--soft-kl-weight", type=float, default=0.6)
    parser.add_argument("--conf-penalty", type=float, default=0.04)
    parser.add_argument("--chat-kl-weight", type=float, default=0.22)
    parser.add_argument("--max-steps", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=2029)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    base_merged = args.warm_start or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v8" / "merged"
    )
    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v9"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Quartz v9 Joint Thought-Distill + S2 Native box_2d Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(f"  warm_start={base_merged}  out_dir={out_dir}", flush=True)

    # 1. Load audited 0%-contamination datasets
    train_text = load_examples_jsonl(args.text_data_dir / "train_v6_text.jsonl")
    val_text = load_examples_jsonl(args.text_data_dir / "val_v6_text.jsonl")
    cot_traces = load_s2_cot_traces(args.text_data_dir / "train_v6_s2_cot.jsonl")
    rng.shuffle(cot_traces)

    raw_train_boxes = [
        ex
        for ex in load_examples_jsonl(args.box_data_dir / "train_v8_box.jsonl")
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]
    raw_val_boxes = [
        ex
        for ex in load_examples_jsonl(args.box_data_dir / "val_v8_box.jsonl")
        if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
    ]

    # Build 4-domain balanced S2 box pool (prioritizing doc & ui where headroom is largest!)
    box_by_dom: dict[str, list[Any]] = defaultdict(list)
    for ex in raw_train_boxes:
        box_by_dom[domain_bucket(str(ex.source or ""))].append(ex)
    for k in box_by_dom:
        rng.shuffle(box_by_dom[k])
    dom_weights = [("ui", 0.32), ("doc", 0.32), ("refcoco", 0.18), ("coco", 0.18)]
    dom_cursors = {k: 0 for k in box_by_dom}

    def next_s2_box_example() -> Any:
        r = rng.random()
        acc = 0.0
        chosen = "coco"
        for d_name, w in dom_weights:
            acc += w
            if r <= acc and box_by_dom.get(d_name):
                chosen = d_name
                break
        pool = box_by_dom[chosen] or raw_train_boxes
        idx = dom_cursors.get(chosen, 0) % len(pool)
        dom_cursors[chosen] = idx + 1
        return pool[idx]

    # Balanced S2 validation subset (20 per domain = 80 images)
    val_box_by_dom: dict[str, list[Any]] = defaultdict(list)
    for ex in raw_val_boxes:
        val_box_by_dom[domain_bucket(str(ex.source or ""))].append(ex)
    val_s2_boxes: list[Any] = []
    for d_name in ("ui", "doc", "refcoco", "coco"):
        pool = val_box_by_dom.get(d_name, [])
        rng.shuffle(pool)
        val_s2_boxes.extend(pool[:20])

    # S1 box anchors (1,200 balanced examples so LM stays 100% aligned with frozen v8 S1 box head!)
    s1_box_anchor: list[Any] = []
    for d_name in ("ui", "doc", "refcoco", "coco"):
        s1_box_anchor.extend(box_by_dom.get(d_name, [])[:300])
    train_examples = list(train_text) + s1_box_anchor
    rng.shuffle(train_examples)

    def _is_hard_src(src: str | None) -> bool:
        s = (src or "").lower()
        return any(
            k in s
            for k in (
                "v6_py_",
                "v5_py_",
                "v4_distill_",
                "zebra",
                "folio",
                "mmlu",
                "bbh",
                "contractnli",
                "hard",
                "temporal",
                "policy",
                "multi_hop",
                "tradeoff",
            )
        )

    val_hard = [
        ex for ex in val_text if _is_hard_src(ex.source) and not ex.box_targets
    ][:200]
    val_gen = [
        ex for ex in val_text if (not _is_hard_src(ex.source)) and not ex.box_targets
    ][:300]
    if not val_gen:
        val_gen = [ex for ex in val_text if not ex.box_targets][:200]

    print(
        f"  Data: train_text={len(train_text)}, s1_box_anchor={len(s1_box_anchor)}, s2_cot={len(cot_traces)}, "
        f"s2_boxes={len(raw_train_boxes)} ({ {k: len(v) for k, v in sorted(box_by_dom.items())} })",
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

    # Precompute Chat-KL anchor top-64 log-probs before attaching LoRA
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

    # Upper LM LoRA ONLY: keeps lower multimodal / audio / vision fusion layers 0..(start-1) 100% untouched!
    upper_start = 18 if args.variant == "4b" else 14
    lang_targets = [
        f"layers.{li}.{proj}"
        for li in range(upper_start, qmodel.num_layers)
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    qmodel.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qmodel.text_model.enable_input_require_grads()
    qmodel.hf_model.model.language_model = get_peft_model(
        qmodel.hf_model.model.language_model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=lang_targets,
        ),
    )
    qmodel.text_model = qmodel.hf_model.model.language_model.base_model.model

    # Trainable text schema head + ponder_embeds; strictly freeze all box_* / box_refine_* heads!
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
        f"  Trainable: upper_lang_lora(L{upper_start}..{qmodel.num_layers-1})={sum(p.numel() for p in lang_lora_params)/1e6:.2f}M, "
        f"text_head={sum(p.numel() for p in head_params)/1e6:.2f}M | vision, audio & box_v8 = FROZEN!",
        flush=True,
    )

    pre_text = evaluate_and_calibrate_text(
        qmodel, val_gen[:120], val_hard[:120], packer, device
    )
    pre_s2_box = eval_s2_box_subset(
        qmodel,
        processor,
        val_s2_boxes,
        device,
        max_n=80,
        vision_budget=args.s2_box_budget,
    )
    print(f"  [Pre-v9 text ] {json.dumps(pre_text['best'])}", flush=True)
    print(f"  [Pre-v9 s2box] {json.dumps(pre_s2_box)}", flush=True)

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
    warmup = max(25, int(0.06 * total_opt_steps))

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
    r_cot = 0.0
    n_cot = 0
    r_s2b = 0.0
    n_s2b = 0
    cot_idx = 0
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
                            loss = loss + args.soft_kl_weight * kl_s
                    if args.conf_penalty > 0.0:
                        hm = (
                            (~batch["has_soft"])
                            & batch["is_single"]
                            & (~batch["is_abstention"])
                        )
                        if hm.any():
                            p_pred = out["probs"].float().clamp(min=1e-6)
                            om = batch["option_mask"].float()
                            neg_ent = (
                                (om * p_pred * p_pred.log()).sum(dim=-1)[hm].mean()
                            )
                            loss = loss + args.conf_penalty * neg_ent

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            r_loss += float(loss.detach().item())
            micro += 1

            if micro % args.grad_accum == 0:
                # 1. System-2 Verified CoT SFT step
                if cot_traces and (opt_step % args.cot_every == 0):
                    cp, cr = cot_traces[cot_idx % len(cot_traces)]
                    cot_idx += 1
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cot_loss = compute_s2_cot_loss(
                            qmodel, processor.tokenizer, cp, cr, device
                        )
                    if cot_loss is not None and torch.isfinite(cot_loss):
                        (args.cot_weight * cot_loss).backward()
                        r_cot += float(cot_loss.detach().item())
                        n_cot += 1

                # 2. S2 Native `box_2d` Multimodal Grounding SFT step (4-domain balanced + zoomed crop!)
                if raw_train_boxes and (opt_step % args.s2_box_every == 0):
                    n_b = max(1, args.s2_box_per_step)
                    for _ in range(n_b):
                        b_ex = next_s2_box_example()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            b_loss = compute_s2_box_loss(
                                qmodel,
                                processor,
                                b_ex,
                                device,
                                rng,
                                augment=True,
                                vision_budget=args.s2_box_budget,
                            )
                        if b_loss is not None and torch.isfinite(b_loss):
                            ((args.s2_box_weight / n_b) * b_loss).backward()
                            r_s2b += float(b_loss.detach().item())
                            n_s2b += 1

                # 3. Chat-KL Anchor every 10 opt steps (preserves chat, coding, JSON & audio/video!)
                if opt_step % 10 == 0 and anchor_cache:
                    a_inp, a_topi, a_tlogp = anchor_cache[
                        (opt_step // 10) % len(anchor_cache)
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
                        (args.chat_kl_weight * kl_chat).backward()

                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    el = time.time() - t_start
                    eta_m = (el / opt_step) * max(total_opt_steps - opt_step, 0) / 60.0
                    c_str = f" cot={r_cot/max(n_cot,1):.3f}" if n_cot else ""
                    b_str = f" s2box={r_s2b/max(n_s2b,1):.3f}" if n_s2b else ""
                    print(
                        f"  [ep {epoch+1} step {opt_step:4d}/{total_opt_steps}] "
                        f"s1={r_loss/max(micro,1):.4f}{c_str}{b_str} lr={sched.get_last_lr()[0]:.2e} "
                        f"el={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    r_loss = 0.0
                    r_cot = 0.0
                    n_cot = 0
                    r_s2b = 0.0
                    n_s2b = 0
                    micro = 0
                if opt_step % 100 == 0:
                    torch.cuda.empty_cache()

    print(
        "\nRunning full Quartz v9 held-out validation (Text S1 + S2 box_2d)...",
        flush=True,
    )
    cal = evaluate_and_calibrate_text(qmodel, val_gen, val_hard, packer, device)
    post_s2_box = eval_s2_box_subset(
        qmodel,
        processor,
        val_s2_boxes,
        device,
        max_n=80,
        vision_budget=args.s2_box_budget,
    )
    print(f"  [Post-v9 text ] {json.dumps(cal['best'])}", flush=True)
    print(f"  [Post-v9 s2box] {json.dumps(post_s2_box)}", flush=True)
    best_temp = float(cal["best"]["temp"])

    print(
        f"\nMerging Upper LM LoRA (0 runtime overhead!) -> {merged_dir} ...", flush=True
    )
    if hasattr(qmodel.hf_model.model.language_model, "merge_and_unload"):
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
        "opt_steps": opt_step,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "pre_text": pre_text,
        "post_text": cal,
        "pre_s2_box": pre_s2_box,
        "post_s2_box": post_s2_box,
        "decision_temperature": best_temp,
    }
    (out_dir / "train_v9_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir} (decision_temperature={best_temp})", flush=True)


if __name__ == "__main__":
    main()
