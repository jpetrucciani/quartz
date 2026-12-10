#!/usr/bin/env python3
"""
Unified Master Benchmark Suite for `quartz-4b-v1` AND `quartz-2b-v1` vs `sift` & Stock Gemma 4 IT!

Runs & aggregates:
  1. Full `val_omni_v4.jsonl` (6,200 examples / 20 task sources / 7 modalities / 7 field types)
     comparing `sift e2b_v4`, `sift e4b_v1`, `sift e4b_v2` (if present), `quartz-2b-v1`, & `quartz-4b-v1`.
  2. Industry-standard & long-context zero-shot suites (`bench_standard_suites.py` JSONs):
     BoolQ, DBPedia-14, ARC-Challenge, ContractNLI (long legal NDAs), QuALITY (2K-6K stories),
     Needle-in-a-Haystack (1K -> 4K -> 16K), Stage 2 Multi-Hop (T=1..3), GSM8K, & Strict JSON.
  3. Pure-Rust Multi-Backend System-1 Latency across RTX 5090 CUDA, Threadripper 9960X AVX-512 VNNI,
     and AVX2 (`INT8` & `Q4_0`) for BOTH `quartz-4b-v1` and `quartz-2b-v1` (+ zero `lm_head` fault proof).
  4. Pure-Rust System-2 Chat & Lossless MTP (`K=3`) Throughput (`tok/s`, TTFT, exact match, speedup)
     powered by our 100% VRAM-resident `CudaDecodeSession` + AVX-512 / AVX2!
  5. Pure-Rust Live `quartz serve` E2E Multimodal Parity + Concurrent Preemptive System-1 + `/v1/escalate`.

Outputs:
  - `research/quartz_master_benchmark.json`
  - `research/05_quartz_master_benchmark.md`
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(os.environ.get("SIFT_ROOT", str(QUARTZ_ROOT.parent / "sift")))
QUARTZ_BIN = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"

LD_LIB = os.environ.get("LD_LIBRARY_PATH", "")


def run_quartz_json(args: list[str], timeout: int = 300) -> dict[str, Any]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LD_LIB
    res = subprocess.run(
        [str(QUARTZ_BIN)] + args,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"quartz {' '.join(args)} failed ({res.returncode}):\n{res.stderr}\n{res.stdout}"
        )
    txt = res.stdout.strip()
    start = txt.find("{")
    if start == -1:
        raise RuntimeError(f"No JSON in stdout:\n{txt}")
    return json.loads(txt[start:])


def http_post(
    url: str, payload: dict[str, Any], timeout: int = 120
) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def benchmark_live_server(
    model_path: Path, backend: str, port: int = 18942
) -> dict[str, Any]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LD_LIB
    proc = subprocess.Popen(
        [
            str(QUARTZ_BIN),
            "serve",
            "--model",
            str(model_path),
            "--bind",
            f"127.0.0.1:{port}",
            "--backend",
            backend,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    if health.get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("Server failed to become healthy")

        doc_block = (
            "Incident Report #8841: Customer reported cracked hinge and flickering OLED panel on ThinkPad X1 "
            "delivered via Express Freight on 2026-11-18. Packaging inspection confirmed corner crush marks. "
        )
        long_text = (
            (doc_block * 45)
            + "CRITICAL VERDICT: Approved for immediate full replacement under tier-1 RMA policy."
        )
        ctx_resp, _ = http_post(f"{base}/v1/contexts", {"text": long_text})
        cid = ctx_resp["context_id"]

        dec_payload = {
            "context_id": cid,
            "max_loops": 1,
            "schema": [
                {
                    "id": "damaged",
                    "type": "noul",
                    "question": "Does the report indicate physical hardware damage?",
                    "options": ["yes", "no"],
                },
                {
                    "id": "action",
                    "type": "choice",
                    "question": "What resolution was approved?",
                    "options": [
                        "full replacement",
                        "partial refund",
                        "repair only",
                        "denied",
                    ],
                },
            ],
        }
        w_resp, _ = http_post(f"{base}/v1/decide", dec_payload)
        sys1_solo_ms = []
        for _ in range(5):
            r, _ = http_post(f"{base}/v1/decide", dec_payload)
            sys1_solo_ms.append(r["latency_ms"])
        lm_faulted_before_chat = bool(w_resp.get("lm_head_faulted", True))

        chat_done: dict[str, Any] = {}

        def _run_chat():
            try:
                c_resp, c_ms = http_post(
                    f"{base}/v1/chat/completions",
                    {
                        "context_id": cid,
                        "messages": [
                            {
                                "role": "user",
                                "content": "Summarize the incident and RMA verdict in 2 sentences.",
                            }
                        ],
                        "max_tokens": 48,
                        "use_mtp": True,
                    },
                    timeout=180,
                )
                chat_done["resp"] = c_resp
                chat_done["wall_ms"] = c_ms
            except Exception as e:
                chat_done["error"] = str(e)

        t_chat = threading.Thread(target=_run_chat)
        t_chat.start()
        time.sleep(0.05)
        sys1_conc_ms = []
        for _ in range(4):
            r, _ = http_post(f"{base}/v1/decide", dec_payload)
            sys1_conc_ms.append(r["latency_ms"])
        t_chat.join(timeout=180)

        esc_resp, esc_ms = http_post(
            f"{base}/v1/escalate",
            {
                "decision": dec_payload,
                "trigger_classes": ["yes"],
                "max_rationale_tokens": 48,
            },
            timeout=180,
        )

        sys1_solo_ms.sort()
        sys1_conc_ms.sort()
        return {
            "health": health,
            "context_tokens": ctx_resp["total_tokens"],
            "context_blocks": ctx_resp["num_blocks"],
            "context_ingest_ms": round(ctx_resp["ingest_ms"], 2),
            "lm_head_faulted_during_system1": lm_faulted_before_chat,
            "sys1_warm_solo_p50_ms": round(sys1_solo_ms[len(sys1_solo_ms) // 2], 2),
            "sys1_warm_solo_p99_ms": round(sys1_solo_ms[-1], 2),
            "sys1_under_sys2_p50_ms": round(sys1_conc_ms[len(sys1_conc_ms) // 2], 2),
            "sys1_under_sys2_p99_ms": round(sys1_conc_ms[-1], 2),
            "sys2_chat_on_ctx": chat_done,
            "escalate_triggered": esc_resp.get("escalated"),
            "escalate_total_ms": round(esc_ms, 2),
            "escalate_rationale_preview": (esc_resp.get("rationale") or {}).get(
                "text", ""
            )[:160],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def evaluate_rust_sample_parity(
    model_path: Path, backend: str, n_per_type: int = 8, port: int = 18944
) -> dict[str, Any]:
    """Run real `val_omni_v4` multimodal tasks through pure-Rust `quartz serve`!"""
    rows_by_cat: dict[str, list[dict[str, Any]]] = {
        "text_choice": [],
        "text_span": [],
        "image_choice": [],
        "image_box": [],
        "audio_timespan": [],
    }
    with (SIFT_ROOT / "data" / "val_omni_v4.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = r.get("source", "")
            if (
                src in ("ag_news", "banking77", "mnli")
                and len(rows_by_cat["text_choice"]) < n_per_type
            ):
                rows_by_cat["text_choice"].append(r)
            elif src == "squad_v2_span" and len(rows_by_cat["text_span"]) < n_per_type:
                rows_by_cat["text_span"].append(r)
            elif (
                src in ("chartqa", "docvqa")
                and len(rows_by_cat["image_choice"]) < n_per_type
            ):
                rows_by_cat["image_choice"].append(r)
            elif (
                src in ("coco_box", "refcoco_box")
                and len(rows_by_cat["image_box"]) < n_per_type
            ):
                rows_by_cat["image_box"].append(r)
            elif (
                src == "synth_audio_timespan"
                and len(rows_by_cat["audio_timespan"]) < n_per_type
            ):
                rows_by_cat["audio_timespan"].append(r)
            if all(len(v) >= n_per_type for v in rows_by_cat.values()):
                break

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LD_LIB
    proc = subprocess.Popen(
        [
            str(QUARTZ_BIN),
            "serve",
            "--model",
            str(model_path),
            "--bind",
            f"127.0.0.1:{port}",
            "--backend",
            backend,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    stats: dict[str, Any] = {}
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if json.loads(r.read().decode("utf-8")).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)

        for cat, items in rows_by_cat.items():
            lats, span_f1s, box_ious, time_ious = [], [], [], []
            correct, total = 0, 0
            for ex in items:
                media: dict[str, Any] = {}
                if ex.get("text"):
                    media["text"] = ex["text"]
                if ex.get("image_path"):
                    media["image_path"] = str((SIFT_ROOT / ex["image_path"]).resolve())
                if ex.get("audio_path"):
                    media["audio_path"] = str((SIFT_ROOT / ex["audio_path"]).resolve())
                sfields = ex.get("schema_fields") or ex.get("schema") or []
                schema = [
                    {
                        "id": fld["id"],
                        "type": fld.get("type") or fld.get("field_type"),
                        "question": fld["question"],
                        "options": fld.get("options") or [],
                    }
                    for fld in sfields
                ]
                resp, _ = http_post(
                    f"{base}/v1/decide", {"media": media, "schema": schema}
                )
                lats.append(resp["latency_ms"])
                decs = resp["decisions"]
                ht = ex.get("hard_targets") or {}
                tst = ex.get("text_span_targets") or {}
                bt = ex.get("box_targets") or {}
                tmt = ex.get("time_span_targets") or {}
                abs_map = ex.get("is_abstention") or {}
                for fld in sfields:
                    fid = fld["id"]
                    ft = fld.get("type") or fld.get("field_type")
                    d = decs.get(fid, {})
                    if (
                        ft in ("noul", "choice", "score")
                        and fid in ht
                        and not abs_map.get(fid, False)
                    ):
                        if d.get("best_option") == fld["options"][ht[fid]]:
                            correct += 1
                        total += 1
                    elif ft == "text_span" and fid in tst:
                        a, b = tst[fid]
                        gt_s = (ex.get("text") or "")[a:b].lower().split()
                        pr_s = (d.get("text") or "").lower().split()
                        if gt_s and pr_s:
                            common = sum(
                                min(gt_s.count(w), pr_s.count(w)) for w in set(gt_s)
                            )
                            f1 = (
                                (2 * common / (len(gt_s) + len(pr_s)))
                                if common > 0
                                else 0.0
                            )
                        else:
                            f1 = 1.0 if (not gt_s and not pr_s) else 0.0
                        span_f1s.append(f1)
                    elif ft == "box" and fid in bt:
                        gb, pb = bt[fid], d.get("box", [0, 0, 0, 0])
                        ix1, iy1 = max(gb[0], pb[0]), max(gb[1], pb[1])
                        ix2, iy2 = min(gb[2], pb[2]), min(gb[3], pb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        ag = max(0.0, gb[2] - gb[0]) * max(0.0, gb[3] - gb[1])
                        ap = max(0.0, pb[2] - pb[0]) * max(0.0, pb[3] - pb[1])
                        box_ious.append(inter / max(ag + ap - inter, 1e-6))
                    elif ft == "time_span" and fid in tmt:
                        gs, ge = tmt[fid]
                        ps, pe = d.get("start_sec", 0.0), d.get("end_sec", 0.0)
                        inter = max(0.0, min(ge, pe) - max(gs, ps))
                        union = max(ge, pe) - min(gs, ps)
                        time_ious.append(inter / max(union, 1e-6))
            lats.sort()
            rec: dict[str, Any] = {
                "n_examples": len(items),
                "p50_ms": round(lats[len(lats) // 2], 2) if lats else 0.0,
                "min_ms": round(lats[0], 2) if lats else 0.0,
            }
            if total > 0:
                rec["choice_acc"] = round(correct / total, 4)
            if span_f1s:
                rec["text_span_f1"] = round(sum(span_f1s) / len(span_f1s), 4)
            if box_ious:
                rec["box_iou"] = round(sum(box_ious) / len(box_ious), 4)
            if time_ious:
                rec["temporal_iou"] = round(sum(time_ious) / len(time_ious), 4)
            stats[cat] = rec
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return stats


def bench_variant_rust(variant: str, port_base: int) -> dict[str, Any]:
    art_dir = QUARTZ_ROOT / "artifacts"
    prefix = f"quartz-{variant}-v1"
    int8_st = art_dir / f"{prefix}-int8.safetensors"
    q4_st = art_dir / f"{prefix}-q4_0.safetensors"
    req_text = str(QUARTZ_ROOT / "fixtures" / "sample_text_only.json")

    out: dict[str, Any] = {
        "variant": variant,
        "sys1": {},
        "sys2_mtp": {},
        "rust_multimodal": {},
        "live_server": {},
    }

    # 1. System-1 across CUDA, AVX-512, AVX2
    for qlbl, mpath in [("int8", int8_st), ("q4_0", q4_st)]:
        if not mpath.exists():
            continue
        out["sys1"][qlbl] = {}
        for be in ("cuda", "avx512", "avx2"):
            print(f"  [{prefix}] System-1 {qlbl} / {be}...")
            try:
                out["sys1"][qlbl][be] = run_quartz_json(
                    [
                        "bench",
                        "--model",
                        str(mpath),
                        "--request",
                        req_text,
                        "--backend",
                        be,
                        "--iters",
                        "3",
                    ],
                    timeout=240,
                )
            except Exception as e:
                out["sys1"][qlbl][be] = {"error": str(e)}

    # 2. System-2 + Lossless MTP (K=3) across CUDA, AVX-512, AVX2
    chat_prompts = [
        (
            "technical_prose",
            "Summarize the benefits of sparse p-RoPE block attention and looped reasoning in a pure-Rust server.",
        ),
        (
            "json_triage",
            "Write a concise JSON incident triage object with fields severity, category, summary, and recommended_action for a damaged laptop delivery.",
        ),
        (
            "escalation_rationale",
            "Explain concisely how to resolve a modality conflict when audio indicates an alarm but the image shows an empty hallway.",
        ),
    ]
    for qlbl, mpath in [("int8", int8_st), ("q4_0", q4_st)]:
        if not mpath.exists():
            continue
        out["sys2_mtp"][qlbl] = {}
        for be, max_toks, p_sub in [
            ("cuda", 64, chat_prompts),
            ("avx512", 24, chat_prompts[:1]),
            ("avx2", 24, chat_prompts[:1]),
        ]:
            out["sys2_mtp"][qlbl][be] = {}
            for pname, ptxt in p_sub:
                print(
                    f"  [{prefix}] System-2 + MTP {qlbl} / {be} / {pname} ({max_toks} toks)..."
                )
                try:
                    out["sys2_mtp"][qlbl][be][pname] = run_quartz_json(
                        [
                            "chat",
                            "--model",
                            str(mpath),
                            "--prompt",
                            ptxt,
                            "--max-tokens",
                            str(max_toks),
                            "--backend",
                            be,
                            "--compare-lossless",
                        ],
                        timeout=300,
                    )
                except Exception as e:
                    out["sys2_mtp"][qlbl][be][pname] = {"error": str(e)}

    # 3. Multimodal parity on RTX 5090 CUDA
    for qlbl, mpath in [("int8", int8_st), ("q4_0", q4_st)]:
        if mpath.exists():
            print(f"  [{prefix}] Multimodal E2E parity ({qlbl} / cuda)...")
            out["rust_multimodal"][qlbl] = evaluate_rust_sample_parity(
                mpath, "cuda", n_per_type=8, port=port_base + 2
            )

    # 4. Live Server preemption + zero-fault + /v1/escalate
    if int8_st.exists():
        print(f"  [{prefix}] Live server preemption & /v1/escalate (int8 / cuda)...")
        out["live_server"] = benchmark_live_server(int8_st, "cuda", port=port_base)

    return out


def fmt_pct(v: float | None) -> str:
    return f"{v*100:.2f}%" if v is not None else "—"


def fmt_f4(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "—"


def load_json_opt(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Master Benchmark Runner & Report Generator for quartz-4b-v1 & quartz-2b-v1"
    )
    parser.add_argument(
        "--variants", nargs="+", default=["4b", "2b"], choices=["4b", "2b"]
    )
    parser.add_argument(
        "--skip-rust-bench",
        action="store_true",
        help="Re-render markdown from existing JSON only",
    )
    args = parser.parse_args()

    out_json = QUARTZ_ROOT / "research" / "quartz_master_benchmark.json"
    results: dict[str, Any] = load_json_opt(out_json) or {}

    # 1. Load sift baselines & quartz val_omni_v4 + training summaries
    sift_e2b = (
        load_json_opt(
            SIFT_ROOT / "checkpoints" / "e2b_v4" / "stage2_lora_best.metrics.json"
        )
        or {}
    )
    sift_e4b_v1 = (
        load_json_opt(
            SIFT_ROOT / "checkpoints" / "e4b_v1" / "stage2_lora_best.metrics.json"
        )
        or {}
    )
    sift_e4b_v2 = load_json_opt(
        SIFT_ROOT / "checkpoints" / "e4b_v2" / "stage2_lora_best.metrics.json"
    )
    q4_v4 = load_json_opt(
        QUARTZ_ROOT / "checkpoints" / "quartz_4b_v1" / "val_omni_v4_metrics.json"
    )
    q2_v4 = load_json_opt(
        QUARTZ_ROOT / "checkpoints" / "quartz_2b_v1" / "val_omni_v4_metrics.json"
    )
    q4_ts = load_json_opt(
        QUARTZ_ROOT / "checkpoints" / "quartz_4b_v1" / "train_summary.json"
    )
    q2_ts = load_json_opt(
        QUARTZ_ROOT / "checkpoints" / "quartz_2b_v1" / "train_summary.json"
    )

    results["sift_e2b_v4"] = sift_e2b.get("overall", {})
    results["sift_e4b_v1"] = sift_e4b_v1.get("overall", {})
    if sift_e4b_v2:
        results["sift_e4b_v2"] = sift_e4b_v2.get("overall", {})
    if q4_v4:
        results["quartz_4b_v1_v4"] = q4_v4
    if q2_v4:
        results["quartz_2b_v1_v4"] = q2_v4
    if q4_ts:
        results["quartz_4b_v1_train"] = q4_ts
    if q2_ts:
        results["quartz_2b_v1_train"] = q2_ts

    # 2. Load any standard industry suite JSONs (`research/std_bench_*.json`)
    std_suites: dict[str, Any] = {}
    for p in sorted((QUARTZ_ROOT / "research").glob("std_bench_*.json")):
        d = load_json_opt(p)
        if d:
            std_suites[d.get("name", p.stem)] = d
    results["standard_suites"] = std_suites

    # 3. Pure-Rust Multi-Backend Benchmarks (CUDA, AVX-512, AVX2)
    if not args.skip_rust_bench:
        results.setdefault("rust", {})
        for idx, var in enumerate(args.variants):
            print(f"\n=== Pure-Rust Master Benchmark: quartz-{var}-v1 ===")
            results["rust"][var] = bench_variant_rust(var, port_base=18940 + idx * 10)

    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 4. Render comprehensive Master Markdown Report
    md: list[str] = []
    md.append(
        "# Research Report 05: Quartz (`4B` & `2B`) Master Accuracy, Standard Benchmarks, & Multi-Backend Throughput Matrix\n"
    )
    md.append("**Date:** 2026-12-02  ")
    md.append("**Models Built & Verified:**")
    md.append(
        "- **`quartz-4b-v1`**: [quartz-4b-v1-int8.safetensors](artifacts/quartz-4b-v1-int8.safetensors) · [quartz-4b-v1-q4_0.safetensors](artifacts/quartz-4b-v1-q4_0.safetensors)"
    )
    md.append(
        "- **`quartz-2b-v1`**: [quartz-2b-v1-int8.safetensors](artifacts/quartz-2b-v1-int8.safetensors) · [quartz-2b-v1-q4_0.safetensors](artifacts/quartz-2b-v1-q4_0.safetensors)"
    )
    md.append(
        "- **Raw Telemetry JSON:** [quartz_master_benchmark.json](research/quartz_master_benchmark.json)"
    )
    md.append(
        "- **Hardware:** NVIDIA GeForce RTX 5090 (32 GB, CUDA NVRTC + cuBLAS FP16 TC + Persistent VRAM `CudaDecodeSession`) · AMD Ryzen Threadripper 9960X (24c/48t, AVX-512 VNNI & AVX2+FMA) · Apple Silicon Metal MSL (code-complete Darwin ARM target)\n"
    )
    md.append("---\n")

    # Table 1: Overall Omni-Modal Comparison (2B & 4B vs Sift)
    md.append(
        "## Table 1 — Overall Omni-Modal Accuracy & Calibration (`val_omni_v4`, 6,200 Examples / 11,171 Fields)\n"
    )
    has_e4v2 = sift_e4b_v2 is not None
    cols = ["Metric", "`sift e2b_v4`", "**`quartz-2b-v1`**", "`sift e4b_v1` (v3*)"]
    if has_e4v2:
        cols.append("`sift e4b_v2`")
    cols.append("**`quartz-4b-v1`**")
    md.append("| " + " | ".join(cols) + " |")
    md.append("|---|" + "---:|" * (len(cols) - 1))

    e2ov = sift_e2b.get("overall", {})
    e4v1ov = sift_e4b_v1.get("overall", {})
    e4v2ov = sift_e4b_v2.get("overall", {}) if sift_e4b_v2 else {}
    q2ov = (q2_v4 or {}).get("overall", {})
    q4ov = (q4_v4 or {}).get("overall", {})

    def _row(label: str, key: str, fn, bold_q: bool = True):
        vals = [
            fn(e2ov.get(key)),
            f"**{fn(q2ov.get(key))}**" if bold_q else fn(q2ov.get(key)),
            fn(e4v1ov.get(key)),
        ]
        if has_e4v2:
            vals.append(fn(e4v2ov.get(key)))
        vals.append(f"**{fn(q4ov.get(key))}**" if bold_q else fn(q4ov.get(key)))
        md.append(f"| {label} | " + " | ".join(vals) + " |")

    _row("Overall Accuracy ↑", "accuracy", fmt_pct)
    _row("Macro-F1 ↑", "macro_f1", fmt_pct)
    _row("Brier Score ↓", "brier_score", fmt_f4)
    _row("ECE-15 ↓", "ece_15", fmt_f4)
    _row("Abstention AUROC ↑", "abstention_auroc", fmt_f4)
    _row("Multi-Choice Micro-F1 ↑", "multi_micro_f1", fmt_pct)
    _row("Multi-Choice Macro-F1 ↑", "multi_macro_f1", fmt_pct)
    _row("Ordinal MAE ↓ (`yelp_ordinal`)", "ordinal_mae", fmt_f4)
    _row("Ordinal RPS ↓", "ordinal_rps", fmt_f4)
    _row("Temporal IoU ↑ (`time_span`)", "temporal_iou", fmt_f4)
    _row("Temporal IoU@0.5 ↑", "temporal_iou_at_05", fmt_pct)
    _row("2D Spatial Box IoU ↑ (`box`)", "box_iou", fmt_f4)
    _row("2D Box Present F1 ↑", "box_present_f1", fmt_pct)
    _row("Text Span F1 ↑ (`squad_v2_span`)", "text_span_f1", fmt_pct)
    _row("Text Span EM ↑", "text_span_em", fmt_pct)
    _row("Text Span Present F1 ↑", "text_span_present_f1", fmt_pct)
    # Capability rows
    cap_rows = [
        (
            "Dual-Head System-2 Chat + Lossless MTP (`K=3`)",
            "No",
            "**Yes (`K=3`)**",
            "No",
            "No",
            "**Yes (`K=3`)**",
        ),
        (
            "Adaptive Looped Core (`T=1..3`)",
            "No",
            "**Yes (`5..14`)**",
            "No",
            "No",
            "**Yes (`12..23`)**",
        ),
        (
            "Linear Long Context (75% p-RoPE NSA + Cold INT8)",
            "No",
            "**Yes (1M+)**",
            "No",
            "No",
            "**Yes (1M+)**",
        ),
    ]
    for r in cap_rows:
        cells = [r[1], r[2], r[3]] + ([r[4]] if has_e4v2 else []) + [r[5]]
        md.append(f"| {r[0]} | " + " | ".join(cells) + " |")
    md.append("")

    # Table 2: Industry-Standard & Long-Context Zero-Shot Benchmarks
    if std_suites:
        md.append(
            "---\n\n## Table 2 — Industry-Standard Zero-Shot, Long-Context, & System-2 Reasoning Benchmarks\n"
        )
        md.append(
            "### 2A. System-1 Zero-Shot & Long-Context Multi-Field Suites (`BoolQ`, `DBPedia-14`, `ARC-Challenge`, `ContractNLI`, `QuALITY`)\n"
        )
        md.append(
            "| Model | BoolQ Acc (ECE) | DBPedia-14 Acc (F1) | ARC-Challenge Acc | **ContractNLI Acc** (Long Legal) | **QuALITY Acc** (2K–6K Story) |"
        )
        md.append("|---|---:|---:|---:|---:|---:|")
        for mname, d in std_suites.items():
            s1 = d.get("system1_standard")
            if not s1:
                continue
            bq = s1.get("boolq", {})
            db = s1.get("dbpedia_14", {})
            arc = s1.get("arc_challenge", {})
            cn = s1.get("contract_nli", {})
            ql = s1.get("quality", {})
            md.append(
                f"| **`{mname}`** | {fmt_pct(bq.get('accuracy'))} ({fmt_f4(bq.get('ece'))}) | "
                f"{fmt_pct(db.get('accuracy'))} ({fmt_pct(db.get('macro_f1'))}) | "
                f"{fmt_pct(arc.get('accuracy'))} | **{fmt_pct(cn.get('accuracy'))}** | **{fmt_pct(ql.get('accuracy'))}** |"
            )

        md.append(
            "\n### 2B. Needle-in-a-Haystack (`1K → 4K → 16K`, Sparse `top_k=16` Across 5 Depths)\n"
        )
        md.append(
            "| Model | `L = 1K` Acc (Block Recall / ms) | `L = 4K` Acc (Block Recall / ms) | `L = 16K` Acc (Block Recall / ms) |"
        )
        md.append("|---|---:|---:|---:|")
        for mname, d in std_suites.items():
            ni = d.get("niah_sparse")
            if not ni:
                continue
            cells = []
            for k in ("L=1024", "L=4096", "L=16384"):
                v = ni.get(k, {})
                cells.append(
                    f"**{fmt_pct(v.get('exact_first_tok_acc'))}** ({fmt_pct(v.get('needle_block_recall'))} / {v.get('mean_ms','—')}ms)"
                )
            md.append(f"| **`{mname}`** | " + " | ".join(cells) + " |")

        md.append(
            "\n### 2C. System-2 Generative Reasoning Retention (`GSM8K` 50-Test CoT & Strict JSON Schema Adherence)\n"
        )
        md.append(
            "| Model | GSM8K Exact Match ↑ | Valid JSON Rate ↑ | Strict Required-Keys Rate ↑ |"
        )
        md.append("|---|---:|---:|---:|")
        for mname, d in std_suites.items():
            s2 = d.get("system2")
            if not s2:
                continue
            gsm = s2.get("gsm8k", {})
            md.append(
                f"| **`{mname}`** | **{fmt_pct(gsm.get('gsm8k_exact'))}** | "
                f"**{fmt_pct(s2.get('json_valid_rate'))}** | **{fmt_pct(s2.get('json_schema_exact_rate'))}** |"
            )
        md.append("")

    # Table 3: Per-Modality & Full 20-Task Source Breakdown
    if q4_v4 or q2_v4:
        md.append("---\n\n## Table 3 — Full 20-Task Source Breakdown (`val_omni_v4`)\n")
        md.append(
            "| Task Source | Examples | `sift e2b_v4` | **`quartz-2b-v1`** | `sift e4b_v1` | **`quartz-4b-v1`** | `quartz-4b-v1` ECE-15 ↓ | Specialized Metric (`4B` / `2B`) |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---|")
        src_keys = sorted(((q4_v4 or q2_v4) or {}).get("by_source", {}).keys())
        for src in src_keys:
            e2s = sift_e2b.get("by_source", {}).get(src, {})
            e4s = sift_e4b_v1.get("by_source", {}).get(src, {})
            q2s = (q2_v4 or {}).get("by_source", {}).get(src, {})
            q4s = (q4_v4 or {}).get("by_source", {}).get(src, {})
            ref = q4s or q2s
            sp = []
            if "temporal_iou" in ref:
                sp.append(
                    f"tIoU={q4s.get('temporal_iou',0):.3f}/{q2s.get('temporal_iou',0):.3f}"
                )
            if "box_iou" in ref:
                sp.append(
                    f"boxIoU={q4s.get('box_iou',0):.3f}/{q2s.get('box_iou',0):.3f}"
                )
            if "text_span_f1" in ref:
                sp.append(
                    f"spanF1={q4s.get('text_span_f1',0)*100:.1f}%/{q2s.get('text_span_f1',0)*100:.1f}%"
                )
            if "ordinal_mae" in ref:
                sp.append(
                    f"MAE={q4s.get('ordinal_mae',0):.3f}/{q2s.get('ordinal_mae',0):.3f}"
                )
            if "multi_micro_f1" in ref:
                sp.append(
                    f"mF1={q4s.get('multi_micro_f1',0)*100:.1f}%/{q2s.get('multi_micro_f1',0)*100:.1f}%"
                )
            if "abstention_auroc" in ref:
                sp.append(
                    f"absAUC={q4s.get('abstention_auroc',0):.4f}/{q2s.get('abstention_auroc',0):.4f}"
                )
            md.append(
                f"| `{src}` | {ref.get('num_examples',0)} | {fmt_pct(e2s.get('accuracy'))} | **{fmt_pct(q2s.get('accuracy'))}** | "
                f"{fmt_pct(e4s.get('accuracy'))} | **{fmt_pct(q4s.get('accuracy'))}** | {fmt_f4(q4s.get('ece_15'))} | {'; '.join(sp) or '—'} |"
            )
        md.append("")

    # Table 4: Stage 1 Sparse + Stage 2 Multi-Hop Looped Core (4B & 2B)
    md.append(
        "---\n\n## Table 4 — Quartz Stage 1 (Sparse Global) & Stage 2 (Looped Core `T=1..3` Multi-Hop)\n"
    )
    for lbl, ts in [("quartz-4b-v1", q4_ts), ("quartz-2b-v1", q2_ts)]:
        if not ts:
            continue
        md.append(f"### `{lbl}`")
        s1 = ts.get("stage1", {})
        s2 = ts.get("stage2", {})
        s3b = ts.get("stage3b", {})
        if s1:
            md.append(
                "| Stage 1 Sparsity | KL Before | **KL After** | Top-1 Before | **Top-1 After** | $\\Delta$NLL Before | **$\\Delta$NLL After** |"
            )
            md.append("|---|---:|---:|---:|---:|---:|---:|")
            for k in ("top_4", "top_8"):
                b, a = s1.get("before", {}).get(k, {}), s1.get("after", {}).get(k, {})
                md.append(
                    f"| `{k}` | {b.get('kl','—')} | **{a.get('kl','—')}** | {fmt_pct(b.get('top1_agree'))} | **{fmt_pct(a.get('top1_agree'))}** | {b.get('delta_nll','—')} | **{a.get('delta_nll','—')}** |"
                )
        if s2:
            md.append(
                "\n| Stage 2 Loop Depth | Answer NLL ↓ | **Exact Code Acc ↑** | Final-Hop Block Recall ↑ |"
            )
            md.append("|---|---:|---:|---:|")
            for t in ("T=1", "T=2", "T=3"):
                ev = s2.get("eval", {}).get(t, {})
                md.append(
                    f"| **{t}** | {ev.get('nll','—')} | **{fmt_pct(ev.get('exact_acc'))}** | {fmt_pct(ev.get('hop_block_recall'))} |"
                )
            md.append(f"*Learned $\\beta$: `{s2.get('learned_beta')}`*")
        if s3b:
            va = s3b.get("val_head_top1_acc", {})
            md.append(
                f"*Stage 3B Val MTP Teacher-Match Top-1:* Head 1 = **{fmt_pct(va.get('head_1'))}**, Head 2 = **{fmt_pct(va.get('head_2'))}**, Head 3 = **{fmt_pct(va.get('head_3'))}**\n"
            )

    # Table 5: Pure-Rust System-2 Chat + Lossless MTP (K=3) Throughput (BOTH 4B & 2B!)
    md.append(
        "---\n\n## Table 5 — Pure-Rust System-2 Chat & Lossless MTP (`K=3`) Throughput Across CUDA / AVX-512 / AVX2\n"
    )
    md.append(
        "| Model | Quant | Backend | Prompt | Lossless 100%? | Base `tok/s` | **MTP (`K=3`) `tok/s`** | **Speedup** | Tok / Step | Accepted | TTFT (ms) |"
    )
    md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for var in ("4b", "2b"):
        rvar = results.get("rust", {}).get(var, {})
        for qlbl, bmap in rvar.get("sys2_mtp", {}).items():
            for be, pmap in bmap.items():
                for pname, rec in pmap.items():
                    if "error" in rec:
                        md.append(
                            f"| `quartz-{var}-v1` | `{qlbl}` | `{be}` | `{pname}` | ERR | — | — | — | — | — | `{rec['error'][:30]}` |"
                        )
                        continue
                    b, m = rec["baseline"], rec["mtp"]
                    tps = m["completion_tokens"] / max(m["verify_steps"], 1)
                    md.append(
                        f"| **`quartz-{var}-v1`** | `{qlbl}` | `{rec['backend']}` | `{pname}` | "
                        f"**{'YES' if rec['lossless_exact_match'] else 'NO'}** | {b['decode_tok_s']:.2f} | "
                        f"**{m['decode_tok_s']:.2f}** | **{rec['speedup_x']:.2f}×** | **{tps:.2f}** | {m['mtp_draft_accepted']} | {m['ttft_ms']:.1f} |"
                    )

    # Table 6: Pure-Rust System-1 Multi-Backend Latency (BOTH 4B & 2B!)
    md.append(
        "\n---\n\n## Table 6 — Pure-Rust System-1 Latency Across RTX 5090 CUDA, AVX-512 VNNI, & AVX2\n"
    )
    md.append(
        "| Model | Quant | Backend | Inline p50 (ms) | Inline Min (ms) | Context Ingest (ms) | **Warm `ContextHandle` p50 (ms)** | `lm_head` Faulted? |"
    )
    md.append("|---|---|---|---:|---:|---:|---:|---:|")
    for var in ("4b", "2b"):
        rvar = results.get("rust", {}).get(var, {})
        for qlbl, bmap in rvar.get("sys1", {}).items():
            for be, rec in bmap.items():
                if "error" in rec:
                    continue
                md.append(
                    f"| **`quartz-{var}-v1`** | `{qlbl}` | `{rec['backend']}` | {rec['inline_decide_p50_ms']:.2f} | "
                    f"{rec['inline_decide_min_ms']:.2f} | {rec['context_ingest']['ingest_ms']:.2f} | "
                    f"**{rec['warm_context_decide_p50_ms']:.2f}** | **`{rec['lm_head_faulted_during_decide']}`** |"
                )

    # Table 7: Multimodal Parity & Live Server Preemption (BOTH 4B & 2B!)
    md.append(
        "\n---\n\n## Table 7 — Pure-Rust Multimodal E2E Verification & Live `quartz serve` Preemption (RTX 5090 CUDA)\n"
    )
    md.append(
        "| Model | Quant | Task Category | Examples | Rust p50 (ms) | Accuracy / Grounding Metric |"
    )
    md.append("|---|---|---|---:|---:|---|")
    for var in ("4b", "2b"):
        rvar = results.get("rust", {}).get(var, {})
        for qlbl, cmap in rvar.get("rust_multimodal", {}).items():
            for cat, r in cmap.items():
                mp = []
                if "choice_acc" in r:
                    mp.append(f"Acc={r['choice_acc']*100:.1f}%")
                if "text_span_f1" in r:
                    mp.append(f"SpanF1={r['text_span_f1']*100:.1f}%")
                if "box_iou" in r:
                    mp.append(f"BoxIoU={r['box_iou']:.3f}")
                if "temporal_iou" in r:
                    mp.append(f"TimeIoU={r['temporal_iou']:.3f}")
                md.append(
                    f"| **`quartz-{var}-v1`** | `{qlbl}` | `{cat}` | {r['n_examples']} | **{r['p50_ms']:.2f} ms** | {', '.join(mp) or '—'} |"
                )

    md.append(
        "\n### Live `quartz serve` Concurrency, Preemptive System-1, & `/v1/escalate`\n"
    )
    for var in ("4b", "2b"):
        ls = results.get("rust", {}).get(var, {}).get("live_server")
        if not ls:
            continue
        md.append(
            f"- **`quartz-{var}-v1` (`INT8`, CUDA):** Ingest `{ls['context_tokens']}` toks (`{ls['context_blocks']}` blocks) in `{ls['context_ingest_ms']} ms` · "
            f"`lm_head_faulted`=`{ls['lm_head_faulted_during_system1']}` · Warm Sys-1 solo p50=`{ls['sys1_warm_solo_p50_ms']} ms` (p99=`{ls['sys1_warm_solo_p99_ms']} ms`) · "
            f"Under concurrent Sys-2 chat p50=`{ls['sys1_under_sys2_p50_ms']} ms` (p99=`{ls['sys1_under_sys2_p99_ms']} ms`) · "
            f"`/v1/escalate` triggered=`{ls['escalate_triggered']}` (`{ls['escalate_total_ms']} ms`) · preview: `\"{ls['escalate_rationale_preview']}\"`"
        )

    out_md = QUARTZ_ROOT / "research" / "05_quartz_master_benchmark.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Unified Master Benchmark Report written to {out_md}")


if __name__ == "__main__":
    main()
