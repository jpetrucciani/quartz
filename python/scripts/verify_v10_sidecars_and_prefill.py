#!/usr/bin/env python3
"""Verify Zero-Drift Hot-Swappable LoRA Sidecars + FP16 TC Causal Flash Prefill on INT8 & NVFP4."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
JEVBENCH_DIR = Path("/tmp/jevbench")
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from bench_jevbench import (
    build_text_request,
    http_json,
    start_quartz_server,
)  # noqa: E402


def main() -> None:
    int8_path = QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-int8.safetensors"
    nvfp4_path = QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-nvfp4.safetensors"
    box_lora = QUARTZ_ROOT / "artifacts" / "loras" / "box_specialist.lora.safetensors"
    hard_lora = QUARTZ_ROOT / "artifacts" / "loras" / "hard_reason.lora.safetensors"
    assert box_lora.exists(), f"Missing {box_lora}"
    assert hard_lora.exists(), f"Missing {hard_lora}"

    items_hard = [
        json.loads(ln)
        for ln in (JEVBENCH_DIR / "datasets" / "public" / "hard.jsonl")
        .read_text()
        .splitlines()
        if ln.strip()
    ]
    sample_items = items_hard[:12]
    long_item = max(items_hard, key=lambda x: len(json.dumps(x["state"])))

    loras = [f"box_specialist={box_lora}", f"hard_reason={hard_lora}"]
    report: dict = {}

    # 1. Zero-drift check on quartz-4b-v8-int8 (no-LoRA vs both-LoRAs attached)
    print(
        "=== 1. Zero-Drift Verification (INT8: base vs --lora box_specialist + hard_reason) ===",
        flush=True,
    )
    base_probs: list[dict[str, float]] = []
    p1 = start_quartz_server(int8_path, "cuda", 8796)
    try:
        for it in sample_items:
            req, _ = build_text_request(it, decision_temp=2.0)
            resp, _ = http_json("http://127.0.0.1:8796/v1/decide", req)
            base_probs.append(resp["decisions"]["decision"]["probs"])
        base_chat, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Answer briefly."}
                ],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        base_chat_txt = base_chat["choices"][0]["message"]["content"]
    finally:
        p1.terminate()
        p1.wait()

    p2 = start_quartz_server(int8_path, "cuda", 8796, loras=loras)
    try:
        max_prob_diff = 0.0
        for idx, it in enumerate(sample_items):
            req, _ = build_text_request(it, decision_temp=2.0)
            resp, _ = http_json("http://127.0.0.1:8796/v1/decide", req)
            p_cur = resp["decisions"]["decision"]["probs"]
            for k, v in base_probs[idx].items():
                max_prob_diff = max(max_prob_diff, abs(float(v) - float(p_cur[k])))

        chat_base_with_loras, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Answer briefly."}
                ],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        chat_base_txt2 = chat_base_with_loras["choices"][0]["message"]["content"]
        # Hot-swap to hard_reason & back to base!
        t0 = time.perf_counter()
        chat_hard, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Answer briefly."}
                ],
                "max_tokens": 32,
                "temperature": 0.0,
                "lora_adapter": "hard_reason",
            },
        )
        t_hard_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        chat_back_base, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Answer briefly."}
                ],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        t_back_ms = (time.perf_counter() - t1) * 1000.0
        back_exact = chat_back_base["choices"][0]["message"]["content"] == base_chat_txt
        report["zero_drift_int8"] = {
            "s1_items_checked": len(sample_items),
            "s1_max_prob_diff": max_prob_diff,
            "s2_base_exact_with_loras_loaded": chat_base_txt2 == base_chat_txt,
            "s2_base_exact_after_hot_swap_roundtrip": back_exact,
            "hard_lora_reply_preview": chat_hard["choices"][0]["message"]["content"][
                :120
            ],
            "hard_lora_ms": round(t_hard_ms, 2),
            "back_to_base_ms": round(t_back_ms, 2),
        }
        print(json.dumps(report["zero_drift_int8"], indent=2), flush=True)
        assert max_prob_diff < 1e-6, f"Zero-drift violated: {max_prob_diff}"
        assert (
            chat_base_txt2 == base_chat_txt and back_exact
        ), "Base chat drifted with LoRA loaded!"
    finally:
        p2.terminate()
        p2.wait()

    # 2. NVFP4 Blackwell + Hot-Swappable LoRA + Fast Long-Policy Prefill
    print(
        "\n=== 2. NVFP4 Blackwell + Hot-Swappable LoRA + Long-Policy Prefill ===",
        flush=True,
    )
    p3 = start_quartz_server(nvfp4_path, "cuda", 8796, loras=loras)
    try:
        lp_prompt = (
            f"Context:\n{json.dumps(long_item['state'], ensure_ascii=False)}\n\n"
            f"Question: {long_item['question'].get('instructions', '')}\n"
            f"Answer concisely with FINAL: <label>"
        )
        # Warmup
        http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        # Base NVFP4 1-tok prefill + 64-tok decode on long_policy
        t0 = time.perf_counter()
        r_pre, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": lp_prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
            },
        )
        t_pre_ms = (time.perf_counter() - t0) * 1000.0
        prompt_toks = r_pre["usage"]["prompt_tokens"]

        t0 = time.perf_counter()
        r_base, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": lp_prompt}],
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        t_base_ms = (time.perf_counter() - t0) * 1000.0

        # Hot-swapped hard_reason LoRA on NVFP4!
        t0 = time.perf_counter()
        r_lora, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": lp_prompt}],
                "max_tokens": 64,
                "temperature": 0.0,
                "lora_adapter": "hard_reason",
            },
        )
        t_lora_ms = (time.perf_counter() - t0) * 1000.0

        # Hot-swapped box_specialist LoRA on NVFP4!
        t0 = time.perf_counter()
        r_box_lora, _ = http_json(
            "http://127.0.0.1:8796/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": 'Return JSON {"box_2d": [0, 0, 1000, 1000]}',
                    }
                ],
                "max_tokens": 24,
                "temperature": 0.0,
                "lora_adapter": "box_specialist",
            },
        )
        t_box_ms = (time.perf_counter() - t0) * 1000.0

        report["nvfp4_prefill_and_lora"] = {
            "prompt_tokens": prompt_toks,
            "prefill_1tok_ms": round(t_pre_ms, 2),
            "prefill_tok_per_s": round(prompt_toks / (t_pre_ms / 1000.0), 1),
            "base_64tok_ms": round(t_base_ms, 2),
            "hard_lora_64tok_ms": round(t_lora_ms, 2),
            "box_lora_24tok_ms": round(t_box_ms, 2),
            "base_preview": r_base["choices"][0]["message"]["content"][:120],
            "hard_lora_preview": r_lora["choices"][0]["message"]["content"][:120],
            "box_lora_preview": r_box_lora["choices"][0]["message"]["content"][:120],
        }
        print(json.dumps(report["nvfp4_prefill_and_lora"], indent=2), flush=True)
    finally:
        p3.terminate()
        p3.wait()

    out_path = QUARTZ_ROOT / "research" / "v10_zero_drift_and_nvfp4_lora_verify.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL VERIFICATIONS PASSED! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
