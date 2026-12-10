#!/usr/bin/env python3
"""Quartz v5 Unified Text Hard-Reasoning + Verified System-2 CoT Trainer (`2B` & `4B`).

Warm-starts from `checkpoints/quartz_{2b,4b}_v5_box/merged` and jointly trains:
  1. **System-1 Hard Decisions (`data/quartz_v5/train_v5_text.jsonl`):**
     All distilled + Python-verified temporal_numeric/long_policy/multi_hop + zero-contamination
     public hard reasoning (`ZebraLogic`, `FOLIO`, `MMLU-Pro`, `BBH`, `ContractNLI`) + balanced
     general replay + frozen-vision `v5` box anchors (so LM stays 100% aligned with v5 box head!).
  2. **System-2 Verified Concise CoT SFT (`data/quartz_v5/train_v5_s2_cot.jsonl`):**
     Every 4 optimizer steps, trains on verified 2-4 line reasoning traces ending in `FINAL: <choice>`
     (cross-entropy strictly masked to assistant response tokens, slicing hidden states BEFORE `lm_head`
     for < 60 MB VRAM overhead!) — directly supercharging Adaptive System-1 -> System-2 Cascade!
  3. **Chat-KL Anchor (every 12 steps):** preserves general chat, coding, and strict JSON quality!
  4. **Leak-free `T >= 1.0` Calibration** on held-out `val_v5_text.jsonl`.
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
from train_quartz_v4_box import compute_v4_box_loss  # noqa: E402
from train_quartz_v4_text import (  # noqa: E402
    QuartzV4TextDataset,
    evaluate_and_calibrate_text,
    quartz_v4_omni_forward,
)


def load_s2_cot_traces(path: Path) -> list[tuple[str, str]]:
    """Load verified System-2 CoT (prompt, response) pairs from JSONL."""
    pairs: list[tuple[str, str]] = []
    if not path.exists():
        return pairs
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "prompt" in row and "response" in row:
                p, r = str(row["prompt"]).strip(), str(row["response"]).strip()
                if p and r:
                    pairs.append((p, r))
            elif isinstance(row.get("messages"), list) and len(row["messages"]) >= 2:
                u = next(
                    (
                        m.get("content", "")
                        for m in row["messages"]
                        if m.get("role") == "user"
                    ),
                    "",
                )
                a = next(
                    (
                        m.get("content", "")
                        for m in row["messages"]
                        if m.get("role") == "assistant"
                    ),
                    "",
                )
                if u.strip() and a.strip():
                    pairs.append((u.strip(), a.strip()))
    return pairs


def compute_s2_cot_loss(
    qmodel: Quartz4BModel,
    tokenizer: Any,
    prompt: str,
    response: str,
    device: torch.device,
    max_seq_len: int = 1024,
) -> torch.Tensor | None:
    """Memory-efficient causal LM loss strictly over assistant response tokens (Gemma 4 chat format)."""
    prefix = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    suffix = f"{response}<turn|>"
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    r_ids = tokenizer.encode(suffix, add_special_tokens=False)
    if not r_ids or len(p_ids) + len(r_ids) > max_seq_len:
        # Keep full response, trim oldest prompt middle if needed
        keep_p = max(64, max_seq_len - len(r_ids) - 2)
        if len(p_ids) > keep_p:
            p_ids = p_ids[: keep_p // 2] + p_ids[-(keep_p - keep_p // 2) :]
    full_ids = p_ids + r_ids
    if len(full_ids) < 4 or len(r_ids) < 2:
        return None

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lm = qmodel.hf_model.model.language_model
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
    ).last_hidden_state[
        0
    ]  # [L, D]

    # Slice ONLY positions predicting response tokens: hidden[len(p_ids)-1 .. -1] -> targets = r_ids!
    start_h = len(p_ids) - 1
    end_h = len(full_ids) - 1
    sub_h = out_h[start_h:end_h]  # [len(r_ids), D]
    targets = torch.tensor(r_ids, dtype=torch.long, device=device)
    if sub_h.shape[0] != targets.shape[0]:
        return None

    # Use lm_head (tied to embed_tokens, already on GPU) on just ~80-150 tokens!
    logits = qmodel.hf_model.lm_head(sub_h).float()
    softcap = getattr(qmodel.text_cfg, "final_logit_softcapping", None)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, targets)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quartz v5 Unified Text Hard-Reasoning + Verified System-2 CoT Trainer"
    )
    parser.add_argument("--variant", choices=["2b", "4b"], required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument(
        "--data-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v5"
    )
    parser.add_argument("--train-file", type=str, default="train_v5_text.jsonl")
    parser.add_argument("--val-file", type=str, default="val_v5_text.jsonl")
    parser.add_argument("--cot-file", type=str, default="train_v5_s2_cot.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr-lang", type=float, default=3.0e-5)
    parser.add_argument("--lr-head", type=float, default=1.4e-4)
    parser.add_argument("--cot-weight", type=float, default=0.35)
    parser.add_argument("--cot-every", type=int, default=3)
    parser.add_argument("--cot-per-step", type=int, default=1)
    parser.add_argument("--soft-kl-weight", type=float, default=0.6)
    parser.add_argument("--skip-box-anchors", action="store_true")
    parser.add_argument(
        "--freeze-lm",
        action="store_true",
        help="Freeze 100% of language_model to preserve stock Gemma 4 <|think|> reasoning with 0% drift",
    )
    parser.add_argument(
        "--conf-penalty",
        type=float,
        default=0.0,
        help="Negative-entropy penalty on one-hot examples to prevent OOD overconfidence",
    )
    parser.add_argument("--max-steps", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_merged = args.warm_start or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v5_box" / "merged"
    )
    out_dir = args.out_dir or (
        QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v5"
    )
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Quartz v5 Unified Text + Verified System-2 CoT Trainer ({args.variant.upper()}) ===",
        flush=True,
    )
    print(
        f"  warm_start={base_merged}  data_dir={args.data_dir}  out_dir={out_dir}",
        flush=True,
    )

    train_text = load_examples_jsonl(args.data_dir / args.train_file)
    val_text = load_examples_jsonl(args.data_dir / args.val_file)
    cot_traces = load_s2_cot_traces(args.data_dir / args.cot_file)
    rng = random.Random(args.seed)
    rng.shuffle(cot_traces)

    # Add 1,000 box anchors from train_v5_box.jsonl unless --skip-box-anchors (e.g. Text-first -> Box-second schedule)
    box_anchor: list[Any] = []
    v5_box_p = args.data_dir / "train_v5_box.jsonl"
    if (not args.skip_box_anchors) and v5_box_p.exists():
        all_b = [
            ex
            for ex in load_examples_jsonl(v5_box_p)
            if ex.box_targets and ex.image_path and Path(ex.image_path).exists()
        ]
        rng.shuffle(all_b)
        box_anchor = all_b[:1000]

    train_examples = list(train_text) + box_anchor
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
        f"  Data: train_text={len(train_text)}, box_anchor={len(box_anchor)}, s2_cot={len(cot_traces)} | "
        f"val_hard={len(val_hard)}, val_gen={len(val_gen)}",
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

    # Precompute Chat-KL anchor logits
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

    if not args.freeze_lm:
        core_start = 12 if args.variant == "4b" else 5
        lang_targets = [
            f"layers.{li}.{proj}"
            for li in range(core_start, qmodel.num_layers)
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
    else:
        qmodel.text_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        qmodel.text_model.enable_input_require_grads()
        cot_traces = []
        anchor_cache = []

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
        f"text_head={sum(p.numel() for p in head_params)/1e6:.2f}M | vision & box_v5 = FROZEN!",
        flush=True,
    )

    pre_eval = evaluate_and_calibrate_text(
        qmodel, val_gen[:120], val_hard[:120], packer, device
    )
    print(f"  [Pre-v5 eval] {json.dumps(pre_eval)}", flush=True)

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

    opt_groups = [{"params": head_params, "lr": args.lr_head, "weight_decay": 1e-2}]
    if lang_lora_params:
        opt_groups.insert(
            0, {"params": lang_lora_params, "lr": args.lr_lang, "weight_decay": 1e-2}
        )
    opt = torch.optim.AdamW(opt_groups)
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
                # 1. Verified Concise System-2 CoT SFT step (directly boosts Adaptive S1->S2 Cascade!)
                if cot_traces and (opt_step % args.cot_every == 0):
                    n_c = max(1, args.cot_per_step)
                    for _ in range(n_c):
                        cp, cr = cot_traces[cot_idx % len(cot_traces)]
                        cot_idx += 1
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            cot_loss = compute_s2_cot_loss(
                                qmodel, processor.tokenizer, cp, cr, device
                            )
                        if cot_loss is not None and torch.isfinite(cot_loss):
                            ((args.cot_weight / n_c) * cot_loss).backward()
                            r_cot += float(cot_loss.detach().item())
                            n_cot += 1

                # 2. Chat-KL anchor every 12 opt steps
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
                    c_str = f" cot_ce={r_cot/max(n_cot,1):.3f}" if n_cot else ""
                    print(
                        f"  [ep {epoch+1} step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={r_loss/max(micro,1):.4f}{c_str} lr={sched.get_last_lr()[0]:.2e} "
                        f"elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )
                    r_loss = 0.0
                    r_cot = 0.0
                    n_cot = 0
                    micro = 0
                if opt_step % 100 == 0:
                    torch.cuda.empty_cache()

    print(
        "\nRunning full Stage 5B evaluation & leak-free T >= 1.0 calibration...",
        flush=True,
    )
    cal = evaluate_and_calibrate_text(qmodel, val_gen, val_hard, packer, device)
    print(json.dumps(cal, indent=2), flush=True)
    best_temp = float(cal["best"]["temp"])

    print(
        f"\nMerging Language LoRA (if enabled) and saving -> {merged_dir} ...",
        flush=True,
    )
    if not args.freeze_lm and hasattr(
        qmodel.hf_model.model.language_model, "merge_and_unload"
    ):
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
        "pre_eval": pre_eval,
        "calibration": cal,
        "decision_temperature": best_temp,
    }
    (out_dir / "train_v5_text_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved {merged_dir} (decision_temperature={best_temp})", flush=True)


if __name__ == "__main__":
    main()
