#!/usr/bin/env python3
"""Experiment #4B — Online ReTool + DAPO / Dr.GRPO RLVR for Hard Numeric/Temporal/Tradeoff Text Reasoning.

Trains a compact `r=16` (~35.4 MB FP16) zero-drift LoRA sidecar (`L18..41`) on frozen `quartz-4b-v8`
using true ONLINE RLVR (`G = 4` rollouts per prompt, DAPO Dynamic Sampling, Dr.GRPO un-normalized
advantage `A_i = R_i - mean(R)`, DAPO Clip-Higher `[0.80, 1.28]`, and KL regularization `beta = 0.02`)
with LIVE safe AST-whitelisted Python micro-execution in the loop!

Focuses specifically on our hardest quantitative/multi-step families (`temporal_numeric`, `tradeoff`,
`v6_py_temp_tz_overlap`, `v6_py_temp_fx_tax_tier`, `v6_py_temp_calendar_notice`, `v6_py_temp_uptime_sla`,
`v6_py_tradeoff_v2`, `v6_py_multihop_ledger`, `v6_py_prob_bayes_exact`, plus `long_policy` replay) —
all audited 0% JevBench contamination!

Exports `artifacts/loras/hard_reason_dapo_retool.lora.safetensors` (`35.4 MB`).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import decimal
import fractions
import io
import itertools
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from bench_jevbench_cascade import parse_choice_from_cot  # noqa: E402
from generate_v11_onpolicy_rlvr import load_v6_diverse_prompts  # noqa: E402
from quartz.model import offload_ple_table_to_cpu  # noqa: E402
from train_quartz_lora_sidecar import export_peft_lora_sidecar  # noqa: E402

V11_DIR = QUARTZ_ROOT / "data" / "quartz_v11_rlvr"
PY_BLOCK_RE = re.compile(r"```python\s*(.*?)```", flags=re.DOTALL)
ALLOWED_MODS = {
    "math",
    "datetime",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "re",
}
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
}


def run_safe_retool_py(text: str) -> str | None:
    """In-process AST-whitelisted Python micro-eval matching `quartz-rt/src/tools.rs`."""
    ms = PY_BLOCK_RE.findall(text)
    if not ms:
        return None
    code = ms[-1].strip()
    if not code or len(code) > 2500:
        return None
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] not in ALLOWED_MODS for a in node.names):
                return "Blocked import"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_MODS:
                return "Blocked import"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return "Blocked attr"
        elif isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_NAMES or node.id.startswith("__")
        ):
            return "Blocked name"
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    env: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "datetime": datetime,
        "date": datetime.date,
        "timedelta": datetime.timedelta,
        "fractions": fractions,
        "Fraction": fractions.Fraction,
        "decimal": decimal,
        "Decimal": decimal.Decimal,
        "statistics": statistics,
        "itertools": itertools,
        "re": re,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(tree, "<retool>", "exec"), env, env)
        out = buf.getvalue().strip()
        return out[:600] if out else "(no output)"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def build_retool_prompt(row: dict[str, Any]) -> str:
    opts = "\n".join(f"- {o}" for o in row["options"])
    return (
        f"Context:\n{row['context']}\n\nQuestion: {row['question']}\n\nValid choices:\n{opts}\n\n"
        f"Think step-by-step concisely. Whenever exact date/business-day arithmetic, timezone math, "
        f"overlapping intervals, taxes/FX, or weighted multi-criteria scoring is needed, write a short "
        f"```python ... ``` block (using only standard math/datetime/fractions/decimal/statistics and print() the key numbers) "
        f"to verify your math deterministically.\nThen end with a single line: FINAL: <exact choice label>"
    )


def score_rollout(
    raw_text: str, options: list[str], gold: str
) -> tuple[float, bool, bool]:
    """Exact verifiable reward: correctness (1.0) + clean `<channel|>` format (0.05) + valid python exec (0.12)."""
    has_channel = "<channel|>" in raw_text
    ans_part = raw_text.split("<channel|>", 1)[1] if has_channel else raw_text
    ans_clean = ans_part.replace("<turn|>", "").replace("<eos>", "").strip()
    pred = parse_choice_from_cot(ans_clean, options, options)
    ok = pred == gold
    py_out = run_safe_retool_py(raw_text)
    py_ok = py_out is not None and not py_out.startswith(
        ("Error:", "SyntaxError:", "Blocked")
    )
    r = (
        (1.0 if ok else 0.0)
        + (0.05 if has_channel else 0.0)
        + (0.12 if (ok and py_ok) else 0.0)
    )
    return r, ok, py_ok


def seq_logprobs_text(
    hf_model: Any,
    prefix_ids: list[int],
    comp_ids_list: list[list[int]],
    device: torch.device,
) -> list[torch.Tensor]:
    lm = hf_model.model.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )
    softcap = getattr(hf_model.config.text_config, "final_logit_softcapping", None)
    p_len = len(prefix_ids)
    out: list[torch.Tensor] = []
    for c_ids in comp_ids_list:
        if not c_ids:
            out.append(torch.zeros(1, device=device))
            continue
        full = prefix_ids + c_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        emb = base_lm.embed_tokens(inp)
        ple = (
            base_lm.get_per_layer_inputs(inp, emb)
            if base_lm.hidden_size_per_layer_input
            else None
        )
        h = lm(
            inputs_embeds=emb, per_layer_inputs=ple, use_cache=False
        ).last_hidden_state[0]
        sub_h = h[p_len - 1 : len(full) - 1]
        logits = hf_model.lm_head(sub_h).float()
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        lps = F.log_softmax(logits, dim=-1)
        tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
        out.append(lps.gather(1, tgt.unsqueeze(1)).squeeze(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Online ReTool + DAPO / Dr.GRPO RLVR Trainer"
    )
    ap.add_argument(
        "--base-merged",
        type=Path,
        default=QUARTZ_ROOT / "checkpoints" / "quartz_4b_v8" / "merged",
    )
    ap.add_argument(
        "--out-file",
        type=Path,
        default=QUARTZ_ROOT
        / "artifacts"
        / "loras"
        / "hard_reason_dapo_retool.lora.safetensors",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=45,
        help="DAPO optimizer steps (each step = grad_accum non-trivial groups)",
    )
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.025)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")

    print(
        f"=== Online ReTool + DAPO/Dr.GRPO RLVR: steps={args.max_steps}, G={args.group_size}, lr={args.lr:.1e} ===",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(args.base_merged / "processor"), local_files_only=True
    )
    tok = processor.tokenizer
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        str(args.base_merged / "backbone"),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cpu",
    )
    lm_init = hf_model.model.language_model
    if hasattr(lm_init, "config"):
        lm_init.config._attn_implementation = "sdpa"
        for m_sub in lm_init.modules():
            if hasattr(m_sub, "config") and hasattr(
                m_sub.config, "_attn_implementation"
            ):
                m_sub.config._attn_implementation = "sdpa"
    hf_model.config.text_config._attn_implementation = "sdpa"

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
            lora_dropout=0.0,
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

    # Build quantitative + multi-step RLVR prompt pool (temporal_numeric, tradeoff, v6 math/calendar/tz/fx/bayes!)
    v11_all = [
        json.loads(l)
        for l in (V11_DIR / "prompts_v11.jsonl").read_text().splitlines()
        if l.strip()
    ]
    pool = [
        r
        for r in v11_all
        if r["family"] in ("temporal_numeric", "tradeoff", "multi_hop")
    ]
    pool.extend(load_v6_diverse_prompts(rng, total_n=240))
    rng.shuffle(pool)
    print(
        f"  Loaded {len(pool)} quantitative/multi-step RLVR prompts: {Counter(r['family'] for r in pool).most_common(8)}",
        flush=True,
    )

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)
    warmup = max(5, int(0.10 * args.max_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.max_steps - warmup)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    eot_id = int(tok.convert_tokens_to_ids("<turn|>") or 106)
    eos_ids = [
        tid for tid in (eot_id, tok.eos_token_id) if tid is not None and tid >= 0
    ]

    cursor = 0
    n_used = 0
    n_skip = 0
    acc_r = 0.0
    acc_ok = 0.0
    acc_py = 0.0
    acc_loss = 0.0
    log_n = 0
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        used_in_step = 0
        tries = 0
        while used_in_step < args.grad_accum and tries < args.grad_accum * 5:
            tries += 1
            row = pool[cursor % len(pool)]
            cursor += 1
            uprompt = build_retool_prompt(row)
            prefix_txt = f"<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{uprompt}<turn|>\n<|turn>model\n<|channel>thought\n"
            p_ids = tok.encode(prefix_txt, add_special_tokens=False)
            if len(p_ids) > 1800:
                p_ids = p_ids[:900] + p_ids[-900:]

            hf_model.eval()
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                inp = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(
                    args.group_size, 1
                )
                attn = torch.ones_like(inp)
                out = hf_model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.70,
                    top_p=0.92,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    use_cache=True,
                )
            p_len = inp.shape[1]
            comp_ids: list[list[int]] = []
            rewards: list[float] = []
            oks: list[bool] = []
            pys: list[bool] = []
            for g in range(args.group_size):
                c = out[g, p_len:].tolist()
                # Trim trailing pads after eos
                trimmed = []
                for tid in c:
                    trimmed.append(tid)
                    if tid in eos_ids:
                        break
                comp_ids.append(trimmed)
                txt = tok.decode(trimmed, skip_special_tokens=False)
                rv, is_ok, is_py = score_rollout(txt, row["options"], row["gold"])
                rewards.append(rv)
                oks.append(is_ok)
                pys.append(is_py)

            # DAPO Dynamic Sampling: skip unanimous zero-variance groups!
            if max(rewards) - min(rewards) < 0.08:
                n_skip += 1
                continue

            mean_r = sum(rewards) / len(rewards)
            advs = [r - mean_r for r in rewards]

            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                with hf_model.model.language_model.disable_adapter():
                    ref_lps = seq_logprobs_text(hf_model, p_ids, comp_ids, device)

            hf_model.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_lps = seq_logprobs_text(hf_model, p_ids, comp_ids, device)
                g_loss = torch.zeros((), device=device, dtype=torch.float32)
                for g in range(args.group_size):
                    lp_c = cur_lps[g].float()
                    lp_r = ref_lps[g].detach().float()
                    lp_o = lp_c.detach()
                    ratio = torch.exp((lp_c - lp_o).clamp(-5.0, 5.0))
                    clipped = torch.clamp(ratio, 0.80, 1.28)
                    adv = float(advs[g])
                    pg = -torch.minimum(ratio * adv, clipped * adv).mean()
                    diff = (lp_r - lp_c).clamp(-10.0, 10.0)
                    kl = (torch.exp(diff) - diff - 1.0).mean()
                    g_loss = g_loss + (pg + args.kl_beta * kl) / float(args.group_size)

            if torch.isfinite(g_loss):
                (g_loss / float(args.grad_accum)).backward()
                used_in_step += 1
                n_used += 1
                acc_r += mean_r
                acc_ok += sum(oks) / len(oks)
                acc_py += sum(pys) / len(pys)
                acc_loss += float(g_loss.detach().item())
                log_n += 1

        if used_in_step > 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

        if step % 5 == 0 or step == args.max_steps:
            el = (time.time() - t0) / 60.0
            eta = el * (args.max_steps - step) / max(1, step)
            print(
                f"  [ReTool-DAPO step {step:2d}/{args.max_steps}] loss={acc_loss/max(1,log_n):.4f} "
                f"R={acc_r/max(1,log_n):.3f} ok={acc_ok/max(1,log_n)*100:.1f}% py={acc_py/max(1,log_n)*100:.1f}% "
                f"skip={n_skip}/{n_skip+n_used} el={el:.1f}m eta={eta:.1f}m",
                flush=True,
            )
            acc_r = acc_ok = acc_py = acc_loss = 0.0
            log_n = 0
        if step % 15 == 0:
            torch.cuda.empty_cache()

    exp_info = export_peft_lora_sidecar(
        hf_model.model.language_model,
        args.out_file,
        name="hard_reason_math",
        r=args.lora_r,
        alpha=lora_alpha,
    )
    summary = {
        "task": "hard_reason_dapo_retool",
        "steps": args.max_steps,
        "groups_used": n_used,
        "groups_skipped_zero_var": n_skip,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "export": exp_info,
    }
    args.out_file.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"DONE! Exported {args.out_file} ({exp_info['size_mb']} MB, {exp_info['num_tensors']} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
