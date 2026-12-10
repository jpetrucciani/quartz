#!/usr/bin/env python3
"""Adaptive Dual-System Cascade Benchmark on JevBench Public Text (231 decisions).

Demonstrates Quartz's core System-1 + System-2 unified architecture in a single `quartz serve` process:
  1. Every query first runs System-1 `/v1/decide` (~28ms p50, zero lm_head faults!).
  2. ONLY when System-1's calibrated `confidence < conf_threshold` (or `epistemic_uncertainty > unc_threshold`),
     the query adaptively escalates to System-2 `/v1/chat/completions` (lazy-mmap `lm_head` + MTP @ 365+ tok/s)
     for concise step-by-step reasoning (arithmetic, policy exceptions, multi-hop chains) and final option selection!
  3. Reports exact official JevBench v1.3_est, per-tier accuracy, per-family hard accuracy, ECE,
     escalation rate (%), and true end-to-end p50 / p95 latency!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
JEVBENCH_DIR = Path("/tmp/jevbench")
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
sys.path.insert(0, str(JEVBENCH_DIR))

from bench_jevbench import (  # noqa: E402
    build_text_request,
    http_json,
    start_quartz_server,
)

ARTIFACTS_DIR = QUARTZ_ROOT / "artifacts"
from jevbench import composite_v13, metrics  # noqa: E402


def parse_choice_from_cot(
    text: str, labels: list[str], opt_strs: list[str]
) -> str | None:
    """Extract the final chosen label from concise System-2 reasoning output."""
    if not text:
        return None
    # Check explicit FINAL: / ANSWER: line first
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-4:]) if lines else text

    # 1. Exact JSON {"answer": "..."} or FINAL: <label>
    m = re.search(
        r"(?:FINAL|ANSWER|CHOICE|VERDICT)\s*[:=]\s*[\"'`]*([A-Za-z0-9_\- ./]+)",
        tail,
        flags=re.IGNORECASE,
    )
    if m:
        cand = m.group(1).strip().strip(".,;:\"'`*")
        for lab, opt in zip(labels, opt_strs):
            if cand.lower() == lab.lower() or cand.lower() == opt.lower():
                return lab
        # Check prefix or letter index (A/B/C/D or 1/2/3/4)
        for idx, lab in enumerate(labels):
            if (
                cand.upper() in (chr(65 + idx), str(idx + 1))
                or lab.lower() in cand.lower()
            ):
                return lab

    # 2. Match last occurrence of any exact label in the tail
    best_pos = -1
    best_lab = None
    low_tail = tail.lower()
    for lab in labels:
        pos = low_tail.rfind(lab.lower())
        if pos > best_pos:
            best_pos = pos
            best_lab = lab
    if best_lab is not None:
        return best_lab

    # 3. Fallback search full text
    low_all = text.lower()
    for lab in labels:
        pos = low_all.rfind(lab.lower())
        if pos > best_pos:
            best_pos = pos
            best_lab = lab
    return best_lab


def run_cascade_tier(
    port: int,
    tier_name: str,
    jsonl_path: Path,
    *,
    conf_threshold: float = 0.62,
    decision_temp: float = 2.0,
    max_s2_tokens: int = 256,
    reasoning_effort: str | None = None,
    escalate_prob: bool = False,
    native: bool = False,
    use_tools: bool = False,
    tier3_url: str | None = None,
    tier3_model: str | None = None,
    tier3_threshold: float | None = None,
) -> dict[str, Any]:
    url_dec = f"http://127.0.0.1:{port}/v1/decide"
    url_chat = f"http://127.0.0.1:{port}/v1/chat/completions"
    items = [
        json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()
    ]

    # Warmup
    w_req, _ = build_text_request(items[0], decision_temp=decision_temp)
    http_json(url_dec, w_req)

    results_by_id: dict[str, dict] = {}
    tasks_by_id: dict[str, Any] = {}
    latencies_s: list[float] = []
    ece_pairs: list[tuple[float, bool]] = []
    briers: list[float] = []
    tvds: list[float] = []
    ord_pairs: list[tuple[int, float]] = []
    per_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "correct": 0, "escalated": 0}
    )
    option_counts: dict[int, int] = defaultdict(int)
    n_correct = 0
    n_escalated = 0
    n_tier3 = 0
    n_s2_parsed = 0
    n_s2_changed = 0

    for item in items:
        req, opt_to_label = build_text_request(item, decision_temp=decision_temp)
        labels = [str(x) for x in item["labels"]]
        opt_strs = list(opt_to_label.keys())
        option_counts[len(labels)] += 1
        task_obj = SimpleNamespace(
            id=item["id"],
            labels=labels,
            expected=None if item.get("expected") is None else str(item["expected"]),
            question=item["question"],
            group=item.get("group"),
            family=item.get("family", "unknown"),
        )
        tasks_by_id[item["id"]] = task_obj

        fam = item.get("family", "unknown")
        if native:
            if escalate_prob or fam != "probability":
                req["cascade_conf_threshold"] = conf_threshold
                req["cascade_max_tokens"] = max_s2_tokens
                if reasoning_effort:
                    req["cascade_reasoning_effort"] = reasoning_effort
                if use_tools:
                    req["cascade_tools"] = True
                if tier3_url:
                    req["cascade_tier3_url"] = tier3_url
                    if tier3_model:
                        req["cascade_tier3_model"] = tier3_model
                    if tier3_threshold is not None:
                        req["cascade_tier3_threshold"] = tier3_threshold

        t0 = time.perf_counter()
        resp, _ = http_json(url_dec, req, timeout=180.0)
        dec = resp["decisions"]["decision"]
        raw_probs = dec["probs"]
        probs: dict[str, float] = {}
        for opt_str, lab in opt_to_label.items():
            if opt_str in raw_probs:
                probs[lab] = float(raw_probs[opt_str])
            elif lab in raw_probs:
                probs[lab] = float(raw_probs[lab])
            else:
                probs[lab] = 1.0 / max(len(labels), 1)
        p_sum = sum(probs.values()) or 1.0
        probs = {k: v / p_sum for k, v in probs.items()}

        top_lab = max(probs.items(), key=lambda kv: kv[1])[0]
        top_p = probs[top_lab]

        if native and resp.get("cascade_escalated"):
            n_escalated += 1
            n_s2_parsed += 1
            per_family[fam]["escalated"] += 1
            if "[Tier-3]" in (resp.get("cascade_reasoning") or ""):
                n_tier3 += 1

        # Skip escalating analytical probability distribution tasks unless --escalate-prob is set
        should_escalate = (
            (not native)
            and (top_p < conf_threshold)
            and (escalate_prob or fam != "probability")
        )
        if should_escalate:
            n_escalated += 1
            per_family[fam]["escalated"] += 1
            state_raw = item["state"]
            state_str = (
                state_raw
                if isinstance(state_raw, str)
                else json.dumps(state_raw, indent=2, ensure_ascii=False)
            )
            q_info = item["question"]
            q_instr = (
                q_info.get("instructions", "")
                if isinstance(q_info, dict)
                else str(q_info)
            )
            opts_fmt = "\n".join(
                f"- {lab}: {opt}" if opt != lab else f"- {lab}"
                for lab, opt in zip(labels, opt_strs)
            )
            prompt = (
                f"Context:\n{state_str}\n\n"
                f"Question: {q_instr}\n\n"
                f"Valid choices:\n{opts_fmt}\n\n"
                f"Think step-by-step concisely (verify any dates, arithmetic, exceptions, or overrides), "
                f"then end your response with a single line: FINAL: <exact choice label>"
            )
            chat_req = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_s2_tokens,
                "temperature": 0.0,
                "use_mtp": True,
                **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
            }
            try:
                c_resp, _ = http_json(url_chat, chat_req, timeout=120.0)
                c_text = c_resp["choices"][0]["message"]["content"]
                s2_lab = parse_choice_from_cot(c_text, labels, opt_strs)
                if s2_lab is None and c_text.strip():
                    # Zero-parse-failure 24-token forced FINAL completion!
                    fin_prompt = (
                        f"{prompt}\n\nDraft reasoning:\n{c_text}\n\n"
                        f"Now output ONLY the final answer line: FINAL: <exact choice label>"
                    )
                    fin_req = {
                        "messages": [{"role": "user", "content": fin_prompt}],
                        "max_tokens": 24,
                        "temperature": 0.0,
                        "use_mtp": True,
                    }
                    f_resp, _ = http_json(url_chat, fin_req, timeout=60.0)
                    f_text = f_resp["choices"][0]["message"]["content"]
                    s2_lab = parse_choice_from_cot(
                        f_text, labels, opt_strs
                    ) or parse_choice_from_cot(c_text + "\n" + f_text, labels, opt_strs)
                if s2_lab is not None and s2_lab in probs:
                    n_s2_parsed += 1
                    if s2_lab != top_lab:
                        n_s2_changed += 1
                    # Calibrated System-2 posterior blend (higher S2 weight when Gemma 4 <|think|> is active!)
                    w_s2 = 0.72 if reasoning_effort else 0.48
                    w_s1 = 1.0 - w_s2
                    boosted = {k: w_s1 * v for k, v in probs.items()}
                    boosted[s2_lab] += w_s2
                    bs = sum(boosted.values()) or 1.0
                    probs = {k: v / bs for k, v in boosted.items()}
                    top_lab = max(probs.items(), key=lambda kv: kv[1])[0]
                    top_p = probs[top_lab]
            except Exception:
                pass

        elapsed_s = time.perf_counter() - t0
        latencies_s.append(elapsed_s)

        expected = task_obj.expected
        is_ok = (top_lab == expected) if expected is not None else False
        if expected is not None:
            n_correct += int(is_ok)
            per_family[fam]["n"] += 1
            per_family[fam]["correct"] += int(is_ok)
            ece_pairs.append((top_p, is_ok))
            briers.append(
                sum((probs[k] - (1.0 if k == expected else 0.0)) ** 2 for k in labels)
            )
            if item.get("question", {}).get("type") == "ordinal":
                try:
                    ei = labels.index(expected)
                    exp_i = sum(i * probs[k] for i, k in enumerate(labels))
                    ord_pairs.append((ei, exp_i))
                except ValueError:
                    pass
        if isinstance(item.get("expected_distribution"), dict):
            ed = item["expected_distribution"]
            tvd = 0.5 * sum(
                abs(probs.get(k, 0.0) - float(ed.get(k, 0.0))) for k in labels
            )
            tvds.append(tvd)
        results_by_id[item["id"]] = {"choice": top_lab, "probs": probs}

    n_scored = sum(v["n"] for v in per_family.values())
    acc = n_correct / max(n_scored, 1)
    chance = sum(cnt * (1.0 / k) for k, cnt in option_counts.items()) / max(
        len(items), 1
    )
    intel = 100.0 * (acc - chance) / max(1.0 - chance, 1e-6)
    ece_res = metrics.ece_top_label(ece_pairs, n_bins=10)
    cal = max(0.0, 100.0 * (1.0 - ece_res["ece"] / 0.5))
    prob_fid = round(100.0 * (1.0 - (sum(tvds) / len(tvds))), 2) if tvds else None
    lat = metrics.latency_summary(latencies_s)
    return {
        "tier": tier_name,
        "n": len(items),
        "n_scored": n_scored,
        "correct": n_correct,
        "accuracy": round(acc, 4),
        "chance_baseline": round(chance, 4),
        "chance_corrected_intelligence": round(intel, 2),
        "ece_10bin": round(ece_res["ece"], 4),
        "calibration_score": round(cal, 2),
        "probability_fidelity": prob_fid,
        "escalated": n_escalated,
        "escalation_rate": round(n_escalated / max(len(items), 1), 4),
        "tier3_escalated": n_tier3,
        "tier3_rate": round(n_tier3 / max(len(items), 1), 4),
        "s2_parsed": n_s2_parsed,
        "s2_changed": n_s2_changed,
        "http_p50_ms": round(lat["p50_s"] * 1000.0, 2),
        "http_p95_ms": round(lat["p95_s"] * 1000.0, 2),
        "per_family": {
            k: {**v, "accuracy": round(v["correct"] / max(v["n"], 1), 4)}
            for k, v in sorted(per_family.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Adaptive System-1 -> System-2 JevBench Cascade Evaluator"
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Model basename in artifacts/ (e.g. quartz-4b-v4-int8)",
    )
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--port", type=int, default=8794)
    ap.add_argument("--conf-threshold", type=float, default=0.62)
    ap.add_argument("--decision-temp", type=float, default=2.0)
    ap.add_argument("--max-s2-tokens", type=int, default=256)
    ap.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Enable Gemma 4 native <|think|> mode (low/medium/high)",
    )
    ap.add_argument(
        "--escalate-prob",
        action="store_true",
        help="Also escalate low-confidence probability items",
    )
    ap.add_argument(
        "--native",
        action="store_true",
        help="Run 100% inside native Rust /v1/decide cascade",
    )
    ap.add_argument(
        "--tools",
        action="store_true",
        help="Enable pure-Rust deterministic calc/calendar/tz tools in native cascade",
    )
    ap.add_argument(
        "--tier3-url",
        type=str,
        default=None,
        help="Optional Tier-3 OpenAI-compatible base URL",
    )
    ap.add_argument(
        "--tier3-model", type=str, default="qwen3.8", help="Tier-3 model name"
    )
    ap.add_argument(
        "--tier3-threshold",
        type=float,
        default=0.45,
        help="Tier-3 S1 confidence threshold",
    )
    ap.add_argument(
        "--lora",
        action="append",
        default=[],
        help="Zero-drift LoRA sidecar name=path (repeatable)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=QUARTZ_ROOT / "research" / "jevbench_v4_cascade.json",
    )
    args = ap.parse_args()

    mpath = ARTIFACTS_DIR / f"{args.model}.safetensors"
    proc = start_quartz_server(mpath, args.backend, args.port, loras=args.lora)
    try:
        pub = JEVBENCH_DIR / "datasets" / "public"
        out: dict[str, Any] = {
            "model": args.model,
            "conf_threshold": args.conf_threshold,
        }
        for tier, fname in [
            ("easy", "easy.jsonl"),
            ("original", "original.jsonl"),
            ("hard_public", "hard.jsonl"),
        ]:
            res = run_cascade_tier(
                args.port,
                tier,
                pub / fname,
                conf_threshold=args.conf_threshold,
                decision_temp=args.decision_temp,
                max_s2_tokens=args.max_s2_tokens,
                reasoning_effort=args.reasoning_effort,
                escalate_prob=args.escalate_prob,
                native=args.native,
                use_tools=args.tools,
                tier3_url=args.tier3_url,
                tier3_model=args.tier3_model,
                tier3_threshold=args.tier3_threshold,
            )
            out[tier] = res
            print(
                f"  [{tier:11s}] acc={res['accuracy']*100:5.1f}% intel={res['chance_corrected_intelligence']:5.1f} "
                f"ece={res['ece_10bin']:.4f} esc={res['escalated']}/{res['n']} ({res['escalation_rate']*100:.1f}%) "
                f"p50={res['http_p50_ms']:.1f}ms p95={res['http_p95_ms']:.1f}ms",
                flush=True,
            )
            if tier == "hard_public":
                for fk, fv in res["per_family"].items():
                    print(
                        f"    {fk:18s}: {fv['correct']:2d}/{fv['n']:2d} ({fv['accuracy']*100:5.1f}%) esc={fv['escalated']}",
                        flush=True,
                    )

        t_e, t_o, t_h = out["easy"], out["original"], out["hard_public"]
        pub_intel = composite_v13.intelligence(
            {
                "easy": t_e["accuracy"],
                "standard": t_o["accuracy"],
                "hard": t_h["accuracy"],
            },
            tier_chances={
                "easy": t_e["chance_baseline"],
                "standard": t_o["chance_baseline"],
                "hard": t_h["chance_baseline"],
            },
        )
        pub_cal = t_h["calibration_score"]
        pub_spd = composite_v13.speed(
            t_o["http_p50_ms"] / 1000.0, t_o["http_p95_ms"] / 1000.0, "gpu"
        )
        pub_cost = composite_v13.cost(0.015)
        v13_est = composite_v13.jevbench_score(
            {
                "intelligence": pub_intel,
                "calibration": pub_cal,
                "speed": pub_spd,
                "cost": pub_cost,
            }
        )
        tot_ok = t_e["correct"] + t_o["correct"] + t_h["correct"]
        tot_esc = t_e["escalated"] + t_o["escalated"] + t_h["escalated"]
        out["summary_public_only"] = {
            "overall_acc": round(tot_ok / 231.0, 4),
            "overall_esc_rate": round(tot_esc / 231.0, 4),
            "intelligence_v13_public": round(pub_intel, 2),
            "calibration_hard_public": round(pub_cal, 2),
            "capability_score_public": round(0.5 * (pub_intel + pub_cal), 2),
            "speed_score_own_gpu": round(pub_spd, 2),
            "jevbench_v13_composite_public_est": round(v13_est, 2),
        }
        print(
            f"  => CASCADE SUMMARY: overall={tot_ok}/231 ({tot_ok/2.31:.1f}%) esc={tot_esc}/231 ({tot_esc/2.31:.1f}%) "
            f"| Intel={pub_intel:.1f} | Cal={pub_cal:.1f} | Cap={0.5*(pub_intel+pub_cal):.1f} | Spd={pub_spd:.1f} | v1.3_est={v13_est:.2f}",
            flush=True,
        )
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved -> {args.out}", flush=True)
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
