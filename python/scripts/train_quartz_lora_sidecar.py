#!/usr/bin/env python3
"""Zero-Drift Specialist LoRA Sidecar Trainer for Quartz (`box_specialist` & `hard_reason`).

Trains compact (~37 MB FP16) upper-LM LoRA sidecars (`r=16`, layers `18..41` on 4B) on top of
100% FROZEN `quartz-4b-v8`, exporting directly to `artifacts/loras/<name>.lora.safetensors`
for zero-overhead runtime hot-swapping inside pure-Rust CUDA `quartz serve --lora ...`!

  - `--task box_specialist`: trains on noise-purged `data/quartz_v10_box_clean/` (63,469 clean
    boxes, 4-domain balanced + 40% zoomed-crop aug) matching the EXACT Rust `run_multimodal_box_s2`
    `<|thought>\n<thought|>{"box_2d": [` prefill template -> 100% dedicated to box coordinate accuracy!
  - `--task hard_reason`: trains on 0%-contamination Python-verified `data/quartz_v10_hard_reason/`
    (8K-14K char `long_policy`, `temporal_numeric`, `tradeoff`, `ambiguous/multi_hop`, + replay)
    in EXACT canonical Gemma 4 `<|think|>` format (`<|turn>system\n<|think|>\n<turn|>\n...<|thought>\n...<thought|>FINAL: <choice>`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from eval_harness import load_examples_jsonl  # noqa: E402
from quartz.model import offload_ple_table_to_cpu  # noqa: E402
from train_quartz_v4_box import (
    _augment_box_image,
    box_iou_and_giou,
    encode_images_with_prepool,
)  # noqa: E402
from train_quartz_v8_box import domain_bucket  # noqa: E402
from train_quartz_v9_joint import (
    _prepare_s2_box_vision,
    clean_box_target_phrase,
)  # noqa: E402


def export_peft_lora_sidecar(
    peft_lm: Any,
    out_path: Path,
    *,
    name: str,
    r: int,
    alpha: float,
) -> dict[str, Any]:
    """Export PEFT LoRA weights directly to a compact FP16 `.lora.safetensors` sidecar for Rust `quartz-rt`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in peft_lm.state_dict().items():
        if ".lora_A." not in k and ".lora_B." not in k:
            continue
        # Normalize `base_model.model.layers.18.self_attn.q_proj.lora_A.default.weight`
        # -> `backbone.language_model.layers.18.self_attn.q_proj.weight.lora_A`
        is_a = ".lora_A." in k
        prefix = k.split(".lora_A." if is_a else ".lora_B.")[0]
        for strip_p in (
            "base_model.model.",
            "model.language_model.",
            "backbone.language_model.",
        ):
            if prefix.startswith(strip_p):
                prefix = prefix[len(strip_p) :]
        suffix = "lora_A" if is_a else "lora_B"
        canon = f"backbone.language_model.{prefix}.weight.{suffix}"
        tensors[canon] = v.detach().to(device="cpu", dtype=torch.float16).contiguous()

    meta = {"name": name, "lora_r": str(r), "lora_alpha": f"{alpha:.4f}"}
    save_file(tensors, str(out_path), metadata=meta)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "path": str(out_path),
        "num_tensors": len(tensors),
        "size_mb": round(size_mb, 2),
    }


def compute_prefilled_box_s2_loss(
    hf_model: Any,
    processor: Any,
    example: Any,
    device: torch.device,
    rng: random.Random,
    *,
    augment: bool = True,
    vision_budget: int = 560,
) -> torch.Tensor | None:
    """Loss strictly over the ~12 coordinate tokens after `<|thought>\n<thought|>{"box_2d": [` (exact Rust prefill!)."""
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
    box = list(example.box_targets[fid])
    dom = domain_bucket(str(example.source or ""))
    if augment:
        safe_src = f"{dom}_{example.source or ''}"
        img, box_t, _ = _augment_box_image(
            img, tuple(box), box_fields[0].question, rng, source=safe_src
        )
        box = list(box_t)

    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box]
    if x2 <= x1 + 1e-4 or y2 <= y1 + 1e-4:
        return None
    ymin = int(round(y1 * 1000.0))
    xmin = int(round(x1 * 1000.0))
    ymax = int(round(y2 * 1000.0))
    xmax = int(round(x2 * 1000.0))

    target = clean_box_target_phrase(box_fields[0].question)
    prompt_txt = f'Detect {target}. Output ONLY JSON: {{"box_2d": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000.'
    prefill_txt = '<|thought>\n<thought|>{"box_2d": ['
    resp_tail = f"{ymin}, {xmin}, {ymax}, {xmax}]}}<turn|>"

    pv, pos, _ = _prepare_s2_box_vision(processor, img, budget=vision_budget)
    bb = hf_model.model
    cfg = hf_model.config
    lm = bb.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )

    with torch.no_grad():
        proj_splits, _, _, _ = encode_images_with_prepool(
            bb,
            pv.to(device=device, dtype=torch.bfloat16),
            pos.to(device=device),
            vision_grad=False,
        )
        vis_feats = proj_splits[0].to(device=device, dtype=torch.bfloat16)
    n_soft = int(vis_feats.shape[0])

    tok = processor.tokenizer
    bos_id = int(getattr(cfg.text_config, "bos_token_id", 2) or 2)
    boi_id = int(getattr(cfg, "boi_token_id", 255999))
    eoi_id = int(getattr(cfg, "eoi_token_id", 256000))
    pad_id = int(getattr(cfg.text_config, "pad_token_id", 0) or 0)

    p_toks = tok.encode(prompt_txt, add_special_tokens=False)
    pf_toks = tok.encode(prefill_txt, add_special_tokens=False)
    r_toks = tok.encode(resp_tail, add_special_tokens=False)
    if len(r_toks) < 2:
        return None

    prefix_ids = (
        [bos_id, 105, 2364, 107, boi_id]
        + [pad_id] * n_soft
        + [eoi_id]
        + p_toks
        + [106, 107, 105, 4368, 107]
        + pf_toks
    )
    full_ids = prefix_ids + r_toks
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    emb = base_lm.embed_tokens(inp).clone()
    emb[0, 5 : 5 + n_soft] = vis_feats.to(dtype=emb.dtype)
    ple = (
        base_lm.get_per_layer_inputs(inp, emb)
        if base_lm.hidden_size_per_layer_input
        else None
    )

    out_h = lm(
        inputs_embeds=emb, per_layer_inputs=ple, use_cache=False
    ).last_hidden_state[0]
    sub_h = out_h[len(prefix_ids) - 1 : len(full_ids) - 1]
    targets = torch.tensor(r_toks, dtype=torch.long, device=device)
    if sub_h.shape[0] != targets.shape[0]:
        return None

    logits = hf_model.lm_head(sub_h).float()
    softcap = getattr(cfg.text_config, "final_logit_softcapping", None)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, targets)


@torch.no_grad()
def eval_prefilled_box_s2(
    hf_model: Any,
    processor: Any,
    val_boxes: list[Any],
    device: torch.device,
    *,
    max_n: int = 80,
    vision_budget: int = 560,
) -> dict[str, Any]:
    hf_model.eval()
    bb = hf_model.model
    cfg = hf_model.config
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
    pf_toks = tok.encode('<|thought>\n<thought|>{"box_2d": [', add_special_tokens=False)

    ious: list[float] = []
    by_dom: dict[str, list[float]] = defaultdict(list)
    for ex in val_boxes[:max_n]:
        box_fields = [f for f in ex.schema_fields if f.type == "box"]
        if not box_fields:
            continue
        fid = box_fields[0].id
        if (
            fid not in ex.box_targets
            or not ex.box_present.get(fid, True)
            or not ex.image_path
            or not Path(ex.image_path).exists()
        ):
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
            + pf_toks
        )
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        gen_ids: list[int] = []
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
                hf_model.lm_head(out.last_hidden_state[0, -1:]).argmax(dim=-1).item()
            )
            for _ in range(22):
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
                    hf_model.lm_head(out.last_hidden_state[0, -1:])
                    .argmax(dim=-1)
                    .item()
                )
        tail = tok.decode(gen_ids, skip_special_tokens=True)
        m = re.search(
            r"(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})", tail
        )
        dom = domain_bucket(str(ex.source or ""))
        iv = 0.0
        if m:
            y0, x0, y1, x1 = [
                max(0.0, min(1000.0, float(m.group(i)))) / 1000.0 for i in range(1, 5)
            ]
            if x1 > x0 and y1 > y0:
                gt = ex.box_targets[fid]
                iou_v, _ = box_iou_and_giou(
                    torch.tensor([[x0, y0, x1, y1]]), torch.tensor([list(gt)])
                )
                iv = float(iou_v[0].item())
        ious.append(iv)
        by_dom[dom].append(iv)
    n = max(1, len(ious))
    return {
        "n": len(ious),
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


def compute_hard_think_loss(
    hf_model: Any,
    tokenizer: Any,
    row: dict[str, Any],
    device: torch.device,
    *,
    max_seq_len: int = 3400,
) -> torch.Tensor | None:
    """Canonical Gemma 4 `<|think|>` causal LM loss strictly over assistant `<|channel>thought ... <channel|>FINAL:` tokens."""
    # Real Gemma 4 special tokens: 98=<|think|>, 100=<|channel>, 101=<channel|>, 105=<|turn>, 106=<turn|>!
    prefix = f"<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{row['user_prompt']}<turn|>\n<|turn>model\n<|channel>thought\n"
    ans_tail = row.get("answer_text") or f"FINAL: {row['gold']}"
    suffix = f"{row['thought']}<channel|>{ans_tail}<turn|>"
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    r_ids = tokenizer.encode(suffix, add_special_tokens=False)
    if len(r_ids) < 2:
        return None
    if len(p_ids) + len(r_ids) > max_seq_len:
        keep_p = max(256, max_seq_len - len(r_ids) - 2)
        # Keep beginning + end of long prompt (where fact sheet & question live!)
        head_k = keep_p // 2
        tail_k = keep_p - head_k
        p_ids = p_ids[:head_k] + p_ids[-tail_k:]
    full_ids = p_ids + r_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lm = hf_model.model.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )
    emb = base_lm.embed_tokens(inp)
    ple = (
        base_lm.get_per_layer_inputs(inp, emb)
        if base_lm.hidden_size_per_layer_input
        else None
    )
    out_h = lm(
        inputs_embeds=emb, per_layer_inputs=ple, use_cache=False
    ).last_hidden_state[0]
    sub_h = out_h[len(p_ids) - 1 : len(full_ids) - 1]
    targets = torch.tensor(r_ids, dtype=torch.long, device=device)
    if sub_h.shape[0] != targets.shape[0]:
        return None
    logits = hf_model.lm_head(sub_h).float()
    softcap = getattr(hf_model.config.text_config, "final_logit_softcapping", None)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        choices=[
            "box_specialist",
            "box_specialist_v2",
            "hard_reason",
            "hard_reason_v2",
        ],
        required=True,
    )
    ap.add_argument(
        "--base-merged",
        type=Path,
        default=QUARTZ_ROOT / "checkpoints" / "quartz_4b_v8" / "merged",
    )
    ap.add_argument("--out-file", type=Path, default=None)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=550)
    ap.add_argument("--vision-budget", type=int, default=560)
    ap.add_argument("--seed", type=int, default=2030)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_file = args.out_file or (
        QUARTZ_ROOT / "artifacts" / "loras" / f"{args.task}.lora.safetensors"
    )

    print(
        f"=== Quartz Zero-Drift LoRA Sidecar Trainer: {args.task} (r={args.lora_r}, steps={args.max_steps}) ===",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(args.base_merged / "processor"), local_files_only=True
    )
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        str(args.base_merged / "backbone"),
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

    for p in hf_model.parameters():
        p.requires_grad = False

    num_layers = int(hf_model.config.text_config.num_hidden_layers)
    upper_start = 18 if num_layers >= 40 else 14
    targets = [
        f"layers.{li}.{proj}"
        for li in range(upper_start, num_layers)
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    hf_model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    hf_model.model.language_model.enable_input_require_grads()
    lora_alpha = float(args.lora_r * 2)
    hf_model.model.language_model = get_peft_model(
        hf_model.model.language_model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=targets,
        ),
    )
    lora_params = [
        p for p in hf_model.model.language_model.parameters() if p.requires_grad
    ]
    hf_model.to(device)
    offload_ple_table_to_cpu(hf_model.model.language_model.base_model.model)
    torch.cuda.empty_cache()
    print(
        f"  Trainable LoRA sidecar (L{upper_start}..{num_layers-1}): {sum(p.numel() for p in lora_params)/1e6:.2f}M params",
        flush=True,
    )

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)
    warmup = max(20, int(0.08 * args.max_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.max_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()

    if args.task in ("box_specialist", "box_specialist_v2"):
        is_v2 = args.task == "box_specialist_v2"
        if is_v2:
            train_boxes = load_examples_jsonl(
                QUARTZ_ROOT / "data" / "quartz_v11_box" / "train_v11_box.jsonl"
            )
            val_boxes_raw = load_examples_jsonl(
                QUARTZ_ROOT / "data" / "quartz_v11_box" / "val_v11_box.jsonl"
            )
            hn_path = (
                QUARTZ_ROOT / "data" / "quartz_v11_box" / "hard_negatives_v11.jsonl"
            )
            hard_negs = load_examples_jsonl(hn_path) if hn_path.exists() else []
            rng.shuffle(hard_negs)
            print(
                f"  [box_specialist_v2] loaded {len(train_boxes)} train, {len(val_boxes_raw)} val, {len(hard_negs)} mined hard negatives",
                flush=True,
            )
        else:
            train_boxes = load_examples_jsonl(
                QUARTZ_ROOT
                / "data"
                / "quartz_v10_box_clean"
                / "train_v10_box_clean.jsonl"
            )
            val_boxes_raw = load_examples_jsonl(
                QUARTZ_ROOT
                / "data"
                / "quartz_v10_box_clean"
                / "val_v10_box_clean.jsonl"
            )
            hard_negs = []

        def v2_bucket(src: str) -> str:
            s = src.lower()
            if "showui_desktop" in s or "screenspot" in s or "showui" in s:
                return "ui_tight"
            if "ui" in s:
                return "ui_web"
            if "doc" in s:
                return "doc"
            if "coco_small" in s:
                return "coco_small"
            if "refcoco" in s:
                return "refcoco"
            return "coco_other"

        by_dom: dict[str, list[Any]] = defaultdict(list)
        for ex in train_boxes:
            bkey = (
                v2_bucket(str(ex.source or ""))
                if is_v2
                else domain_bucket(str(ex.source or ""))
            )
            by_dom[bkey].append(ex)
        for k in by_dom:
            rng.shuffle(by_dom[k])
        val_by_dom: dict[str, list[Any]] = defaultdict(list)
        for ex in val_boxes_raw:
            val_by_dom[domain_bucket(str(ex.source or ""))].append(ex)
        val_bal = []
        for d_name in ("doc", "ui", "coco", "refcoco"):
            pool = val_by_dom[d_name]
            rng.shuffle(pool)
            val_bal.extend(pool[:20])

        pre_eval = eval_prefilled_box_s2(
            hf_model,
            processor,
            val_bal,
            device,
            max_n=80,
            vision_budget=args.vision_budget,
        )
        print(f"  [Pre-LoRA clean val] {json.dumps(pre_eval)}", flush=True)

        if is_v2:
            dom_weights = [
                ("ui_tight", 0.24),
                ("ui_web", 0.08),
                ("doc", 0.26),
                ("coco_small", 0.12),
                ("coco_other", 0.10),
                ("refcoco", 0.20),
            ]
        else:
            dom_weights = [
                ("doc", 0.30),
                ("ui", 0.30),
                ("coco", 0.20),
                ("refcoco", 0.20),
            ]
        cursors = {k: 0 for k in by_dom}
        hn_cursor = [0]

        def next_box() -> Any:
            if is_v2 and hard_negs and rng.random() < 0.22:
                i = hn_cursor[0] % len(hard_negs)
                hn_cursor[0] = i + 1
                return hard_negs[i]
            r = rng.random()
            acc = 0.0
            chosen = "doc"
            for dn, w in dom_weights:
                acc += w
                if r <= acc and by_dom.get(dn):
                    chosen = dn
                    break
            pool = by_dom[chosen]
            i = cursors[chosen] % len(pool)
            cursors[chosen] = i + 1
            return pool[i]

        hf_model.train()
        hf_model.model.vision_tower.eval()
        r_loss = 0.0
        n_ok = 0
        for step in range(1, args.max_steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                ex = next_box()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compute_prefilled_box_s2_loss(
                        hf_model,
                        processor,
                        ex,
                        device,
                        rng,
                        augment=True,
                        vision_budget=args.vision_budget,
                    )
                if loss is not None and torch.isfinite(loss):
                    (loss / args.grad_accum).backward()
                    r_loss += float(loss.detach().item())
                    n_ok += 1
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()
            if step % 50 == 0 or step == args.max_steps:
                el = (time.time() - t0) / 60.0
                eta = el * (args.max_steps - step) / max(1, step)
                print(
                    f"  [{args.task} step {step:4d}/{args.max_steps}] ce={r_loss/max(1,n_ok):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} el={el:.1f}m eta={eta:.1f}m",
                    flush=True,
                )
                r_loss = 0.0
                n_ok = 0
            if step % 100 == 0:
                torch.cuda.empty_cache()

        post_eval = eval_prefilled_box_s2(
            hf_model,
            processor,
            val_bal,
            device,
            max_n=80,
            vision_budget=args.vision_budget,
        )
        print(f"  [Post-LoRA clean val] {json.dumps(post_eval)}", flush=True)
        exp_info = export_peft_lora_sidecar(
            hf_model.model.language_model,
            out_file,
            name="box_specialist",
            r=args.lora_r,
            alpha=lora_alpha,
        )
        summary = {
            "task": args.task,
            "steps": args.max_steps,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "pre_eval": pre_eval,
            "post_eval": post_eval,
            "export": exp_info,
        }
    else:
        if args.task == "hard_reason_v2":
            tr_rows = [
                json.loads(l)
                for l in (
                    QUARTZ_ROOT
                    / "data"
                    / "quartz_v11_rlvr"
                    / "train_v11_onpolicy_rlvr.jsonl"
                )
                .read_text()
                .splitlines()
                if l.strip()
            ]
            va_rows = [
                json.loads(l)
                for l in (
                    QUARTZ_ROOT
                    / "data"
                    / "quartz_v11_rlvr"
                    / "val_v11_onpolicy_rlvr.jsonl"
                )
                .read_text()
                .splitlines()
                if l.strip()
            ]
            print(
                f"  [hard_reason_v2] loaded {len(tr_rows)} on-policy train, {len(va_rows)} val trajectories",
                flush=True,
            )
        else:
            tr_rows = [
                json.loads(l)
                for l in (
                    QUARTZ_ROOT
                    / "data"
                    / "quartz_v10_hard_reason"
                    / "train_v10_hard_think.jsonl"
                )
                .read_text()
                .splitlines()
                if l.strip()
            ]
            va_rows = [
                json.loads(l)
                for l in (
                    QUARTZ_ROOT
                    / "data"
                    / "quartz_v10_hard_reason"
                    / "val_v10_hard_think.jsonl"
                )
                .read_text()
                .splitlines()
                if l.strip()
            ]
        rng.shuffle(tr_rows)
        # Pre-LoRA val CE check for honest KL drift monitoring!
        hf_model.eval()
        pre_v_losses = []
        with torch.no_grad():
            for row in va_rows[:60]:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vl = compute_hard_think_loss(
                        hf_model, processor.tokenizer, row, device
                    )
                if vl is not None and torch.isfinite(vl):
                    pre_v_losses.append(float(vl.item()))
        pre_val_ce = round(sum(pre_v_losses) / max(1, len(pre_v_losses)), 4)
        print(f"  [{args.task} Pre-LoRA val_ce={pre_val_ce:.4f}]", flush=True)

        hf_model.train()
        r_loss = 0.0
        n_ok = 0
        cursor = 0
        for step in range(1, args.max_steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                row = tr_rows[cursor % len(tr_rows)]
                cursor += 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compute_hard_think_loss(
                        hf_model, processor.tokenizer, row, device
                    )
                if loss is not None and torch.isfinite(loss):
                    (loss / args.grad_accum).backward()
                    r_loss += float(loss.detach().item())
                    n_ok += 1
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()
            if step % 25 == 0 or step == args.max_steps:
                el = (time.time() - t0) / 60.0
                eta = el * (args.max_steps - step) / max(1, step)
                print(
                    f"  [{args.task} step {step:4d}/{args.max_steps}] ce={r_loss/max(1,n_ok):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} el={el:.1f}m eta={eta:.1f}m",
                    flush=True,
                )
                r_loss = 0.0
                n_ok = 0
            if step % 100 == 0:
                torch.cuda.empty_cache()

        # Post-LoRA val CE check
        hf_model.eval()
        v_losses = []
        with torch.no_grad():
            for row in va_rows[:60]:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vl = compute_hard_think_loss(
                        hf_model, processor.tokenizer, row, device
                    )
                if vl is not None and torch.isfinite(vl):
                    v_losses.append(float(vl.item()))
        val_ce = round(sum(v_losses) / max(1, len(v_losses)), 4)
        print(
            f"  [{args.task} Post-LoRA val_ce={val_ce:.4f} (pre={pre_val_ce:.4f})]",
            flush=True,
        )
        exp_info = export_peft_lora_sidecar(
            hf_model.model.language_model,
            out_file,
            name="hard_reason",
            r=args.lora_r,
            alpha=lora_alpha,
        )
        summary = {
            "task": args.task,
            "steps": args.max_steps,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "pre_val_ce": pre_val_ce,
            "val_ce": val_ce,
            "export": exp_info,
        }

    sum_p = out_file.with_suffix(".summary.json")
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"DONE! Exported {out_file} ({exp_info['size_mb']} MB, {exp_info['num_tensors']} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
