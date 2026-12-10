#!/usr/bin/env python3
"""Head-to-Head JevBench + Latency/Throughput Benchmark: Quartz 4B v8 Flagship vs h2oai/h2o-lightning-4b (Titan Node).

Runs the EXACT same 231 JevBench Public Text decisions + serial/concurrent throughput probes on:
  1. `http://127.0.0.1:8015` (`h2oai/h2o-lightning-4b` via official `TypeSafeAdapter`)
  2. Local `quartz-4b-v8-int8` Pure System-1 (`0` gen toks, `0` lm_head faults — apples-to-apples readout!)
  3. Local `quartz-4b-v8-int8` Flagship Text MoE (`hard_reason` + `hard_reason_math` + `ReTool`, `t=0.75`)
  4. Local `quartz-4b-v8-int8` Flagship Text MoE Fast-Acc (`hard_reason` + base math+tools, `t=0.75`)
  5. Local `quartz-4b-v8-int8` Flagship ImageJevBench Box (300 imgs `@560`, promoted `r=48` Soup + default-ON SoM)
  6. Local `quartz-4b-v8-{int8,nvfp4}` Chat Decode & Long-Context Prefill Throughput (`tok/s`)
  7. Extracts official `2B-9B` peer rows from `/tmp/jevbench/results/v1.4.2.2/jevbench-v1.4.2.2-results.json`!
"""

from __future__ import annotations

import concurrent.futures
import json
import os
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

from bench_jevbench import (
    build_text_request,
    http_json,
    start_quartz_server,
)  # noqa: E402
from bench_jevbench_cascade import run_cascade_tier  # noqa: E402
from jevbench import composite_v13, metrics  # noqa: E402
from jevbench.adapters.typesafe import TypeSafeAdapter  # noqa: E402


def eval_h2o_tier(
    ad: TypeSafeAdapter, tier_name: str, jsonl_path: Path
) -> dict[str, Any]:
    items = [
        json.loads(ln)
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Warmup
    ad.run(SimpleNamespace(**items[0]))

    lat_http: list[float] = []
    lat_srv: list[float] = []
    ece_pairs: list[tuple[float, bool]] = []
    briers: list[float] = []
    tvds: list[float] = []
    ord_pairs: list[tuple[int, float]] = []
    per_family: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    option_counts: dict[int, int] = defaultdict(int)
    total_in_toks = 0
    n_ok = 0
    n_err = 0

    t_wall0 = time.perf_counter()
    for item in items:
        task = SimpleNamespace(**item)
        labels = [str(x) for x in item["labels"]]
        option_counts[len(labels)] += 1
        fam = item.get("family", "unknown")

        t0 = time.perf_counter()
        res = ad.run(task)
        dt = time.perf_counter() - t0
        lat_http.append(dt)
        if not res.ok or not res.probs:
            n_err += 1
            per_family[fam]["n"] += 1
            continue
        usage = res.usage or {}
        total_in_toks += int(usage.get("input_tokens") or 0)
        if usage.get("latency_ms") is not None:
            lat_srv.append(float(usage["latency_ms"]) / 1000.0)

        probs = {lab: float(res.probs.get(lab, 0.0)) for lab in labels}
        ps = sum(probs.values()) or 1.0
        probs = {k: v / ps for k, v in probs.items()}
        top_lab = max(probs.items(), key=lambda kv: kv[1])[0]
        top_p = probs[top_lab]

        expected = None if item.get("expected") is None else str(item["expected"])
        if expected is not None:
            is_ok = top_lab == expected
            n_ok += int(is_ok)
            per_family[fam]["n"] += 1
            per_family[fam]["correct"] += int(is_ok)
            ece_pairs.append((top_p, is_ok))
            briers.append(
                sum((probs[k] - (1.0 if k == expected else 0.0)) ** 2 for k in labels)
            )
            if item.get("question", {}).get("type") == "ordinal":
                try:
                    ord_pairs.append(
                        (
                            labels.index(expected),
                            sum(i * probs[l] for i, l in enumerate(labels)),
                        )
                    )
                except ValueError:
                    pass
        if isinstance(item.get("expected_distribution"), dict):
            ed = item["expected_distribution"]
            tvds.append(
                0.5
                * sum(abs(probs.get(k, 0.0) - float(ed.get(k, 0.0))) for k in labels)
            )

    wall_s = time.perf_counter() - t_wall0
    n_scored = sum(v["n"] for v in per_family.values())
    acc = n_ok / max(1, n_scored)
    chance = sum(cnt / k for k, cnt in option_counts.items()) / max(
        1, sum(option_counts.values())
    )
    intel = max(0.0, (acc - chance) / max(1e-9, 1.0 - chance)) * 100.0
    ece = (
        float(metrics.ece_top_label(ece_pairs, n_bins=10)["ece"]) if ece_pairs else 0.0
    )
    cal = max(0.0, (1.0 - 2.0 * ece) * 100.0)
    lat_h = metrics.latency_summary(lat_http)
    lat_s = (
        metrics.latency_summary(lat_srv) if lat_srv else {"p50_s": 0.0, "p95_s": 0.0}
    )
    prob_fid = round((1.0 - sum(tvds) / len(tvds)) * 100.0, 2) if tvds else None

    return {
        "tier": tier_name,
        "n": len(items),
        "n_scored": n_scored,
        "errors": n_err,
        "correct": n_ok,
        "accuracy": round(acc, 4),
        "chance_baseline": round(chance, 4),
        "chance_corrected_intelligence": round(intel, 2),
        "ece_10bin": round(ece, 4),
        "calibration_score": round(cal, 2),
        "brier": round(sum(briers) / max(1, len(briers)), 4),
        "probability_fidelity": prob_fid,
        "http_p50_ms": round(lat_h["p50_s"] * 1000.0, 2),
        "http_p95_ms": round(lat_h["p95_s"] * 1000.0, 2),
        "server_p50_ms": round(lat_s["p50_s"] * 1000.0, 2),
        "server_p95_ms": round(lat_s["p95_s"] * 1000.0, 2),
        "wall_s": round(wall_s, 2),
        "decisions_per_s": round(len(items) / max(1e-6, wall_s), 2),
        "input_tokens": total_in_toks,
        "input_tok_per_s": round(total_in_toks / max(1e-6, wall_s), 1),
        "per_family": {
            k: {**v, "accuracy": round(v["correct"] / max(1, v["n"]), 4)}
            for k, v in sorted(per_family.items())
        },
    }


def summarize_public(
    t_e: dict, t_o: dict, t_h: dict, *, use_server_lat: bool = False
) -> dict[str, Any]:
    pub_intel = composite_v13.intelligence(
        {"easy": t_e["accuracy"], "standard": t_o["accuracy"], "hard": t_h["accuracy"]},
        tier_chances={
            "easy": t_e["chance_baseline"],
            "standard": t_o["chance_baseline"],
            "hard": t_h["chance_baseline"],
        },
    )
    pub_cal = t_h["calibration_score"]
    p50_ms = (
        t_o["server_p50_ms"]
        if (use_server_lat and t_o.get("server_p50_ms"))
        else t_o["http_p50_ms"]
    )
    p95_ms = (
        t_o["server_p95_ms"]
        if (use_server_lat and t_o.get("server_p95_ms"))
        else t_o["http_p95_ms"]
    )
    pub_spd = composite_v13.speed(p50_ms / 1000.0, p95_ms / 1000.0, "gpu")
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
    return {
        "overall_acc": round(tot_ok / 231.0, 4),
        "overall_correct": tot_ok,
        "intelligence_v13_public": round(pub_intel, 2),
        "calibration_hard_public": round(pub_cal, 2),
        "capability_score_public": round(0.5 * (pub_intel + pub_cal), 2),
        "speed_score_own_gpu": round(pub_spd, 2),
        "jevbench_v13_composite_public_est": round(v13_est, 2),
    }


def concurrent_throughput_h2o(
    ad: TypeSafeAdapter, items: list[dict], conc: int
) -> dict[str, Any]:
    sub = items[:32]
    t0 = time.perf_counter()
    lats: list[float] = []
    tot_toks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(ad.run, SimpleNamespace(**it)) for it in sub]
        for f in futs:
            r = f.result()
            lats.append(r.latency_s or 0.0)
            tot_toks += int((r.usage or {}).get("input_tokens") or 0)
    wall = time.perf_counter() - t0
    ls = metrics.latency_summary(lats)
    return {
        "concurrency": conc,
        "n": len(sub),
        "wall_s": round(wall, 3),
        "decisions_per_s": round(len(sub) / max(1e-6, wall), 2),
        "input_tok_per_s": round(tot_toks / max(1e-6, wall), 1),
        "p50_ms": round(ls["p50_s"] * 1000.0, 2),
        "p95_ms": round(ls["p95_s"] * 1000.0, 2),
    }


def concurrent_throughput_quartz_s1(
    port: int, items: list[dict], conc: int
) -> dict[str, Any]:
    sub = items[:32]
    url = f"http://127.0.0.1:{port}/v1/decide"
    reqs = [build_text_request(it, decision_temp=2.0)[0] for it in sub]

    def call_one(req: dict) -> tuple[float, int]:
        t0 = time.perf_counter()
        resp, _ = http_json(url, req, timeout=60.0)
        return time.perf_counter() - t0, int(resp.get("num_prefill_tokens") or 0)

    t0 = time.perf_counter()
    lats: list[float] = []
    tot_toks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(call_one, r) for r in reqs]
        for f in futs:
            dt, tk = f.result()
            lats.append(dt)
            tot_toks += tk
    wall = time.perf_counter() - t0
    ls = metrics.latency_summary(lats)
    return {
        "concurrency": conc,
        "n": len(sub),
        "wall_s": round(wall, 3),
        "decisions_per_s": round(len(sub) / max(1e-6, wall), 2),
        "input_tok_per_s": round(tot_toks / max(1e-6, wall), 1),
        "p50_ms": round(ls["p50_s"] * 1000.0, 2),
        "p95_ms": round(ls["p95_s"] * 1000.0, 2),
    }


def extract_2b_to_9b_leaderboard() -> list[dict[str, Any]]:
    p = JEVBENCH_DIR / "results" / "v1.4.2.2" / "jevbench-v1.4.2.2-results.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for r in d.get("systems", []):
        name = str(r.get("display") or r.get("key") or "")
        und = str(r.get("underlying") or "")
        combo = (name + " " + und).lower()
        if any(
            k in combo
            for k in (
                "2b",
                "3b",
                "4b",
                "7b",
                "8b",
                "9b",
                "e2b",
                "e4b",
                "lightning",
                "imajev",
                "plumb",
                "decider",
                "reflex",
                "semif",
                "system-one",
                "malkuth",
            )
        ):
            if (
                "26b" in combo
                or "27b" in combo
                or "31b" in combo
                or "32b" in combo
                or "12b" in combo
            ):
                continue
            intel = r.get("intelligence") or {}
            tiers = intel.get("tiers") or {}
            cal = r.get("calibration") or {}
            spd = r.get("speed") or {}
            out.append(
                {
                    "rank": r.get("rank"),
                    "key": r.get("key"),
                    "display": name,
                    "underlying": und[:90],
                    "v14_score": round(
                        float(r.get("jevbench_score") or r.get("score") or 0.0), 2
                    ),
                    "v13_score": (
                        round(float(r.get("jevbench_v13") or 0.0), 2)
                        if r.get("jevbench_v13")
                        else None
                    ),
                    "hard_acc": (
                        round(
                            float((tiers.get("hard") or {}).get("accuracy") or 0.0), 4
                        )
                        if tiers.get("hard")
                        else None
                    ),
                    "std_acc": (
                        round(
                            float((tiers.get("standard") or {}).get("accuracy") or 0.0),
                            4,
                        )
                        if tiers.get("standard")
                        else None
                    ),
                    "cal_score": (
                        round(float(cal.get("score") or 0.0), 2)
                        if cal.get("score") is not None
                        else None
                    ),
                    "p50_ms_raw": (
                        round(float(spd.get("p50_s_raw") or 0.0) * 1000.0, 1)
                        if spd.get("p50_s_raw")
                        else None
                    ),
                    "hard_p50_ms": (
                        round(float(spd.get("hard_tier_p50_s") or 0.0) * 1000.0, 1)
                        if spd.get("hard_tier_p50_s")
                        else None
                    ),
                }
            )
    out.sort(key=lambda x: x["rank"] if x["rank"] is not None else 999)
    return out


def main() -> None:
    pub = JEVBENCH_DIR / "datasets" / "public"
    orig_items = [
        json.loads(ln)
        for ln in (pub / "original.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    hard_items = [
        json.loads(ln)
        for ln in (pub / "hard.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    long_item = max(hard_items, key=lambda x: len(json.dumps(x["state"])))

    report: dict[str, Any] = {}

    # 1. h2oai/h2o-lightning-4b on Titan GPU node
    print(
        "=== 1. Benchmarking h2oai/h2o-lightning-4b (http://127.0.0.1:8015) ===",
        flush=True,
    )
    ad = TypeSafeAdapter(
        endpoint="http://127.0.0.1:8015",
        model="h2oai/h2o-lightning-4b",
        key_env="",
        timeout_s=120.0,
    )
    h2o_res: dict[str, Any] = {
        "endpoint": "http://127.0.0.1:8015",
        "model": "h2oai/h2o-lightning-4b",
    }
    for tier, fname in [
        ("easy", "easy.jsonl"),
        ("original", "original.jsonl"),
        ("hard_public", "hard.jsonl"),
    ]:
        r = eval_h2o_tier(ad, tier, pub / fname)
        h2o_res[tier] = r
        print(
            f"  [h2o {tier:11s}] acc={r['accuracy']*100:5.1f}% intel={r['chance_corrected_intelligence']:5.1f} "
            f"ece={r['ece_10bin']:.4f} cal={r['calibration_score']:5.1f} "
            f"http_p50={r['http_p50_ms']:.1f}ms srv_p50={r['server_p50_ms']:.1f}ms "
            f"dec/s={r['decisions_per_s']:.2f} in_tok/s={r['input_tok_per_s']:.0f}",
            flush=True,
        )
        if tier == "hard_public":
            for fk, fv in r["per_family"].items():
                print(
                    f"    {fk:18s}: {fv['correct']:2d}/{fv['n']:2d} ({fv['accuracy']*100:5.1f}%)",
                    flush=True,
                )
    h2o_res["summary_http"] = summarize_public(
        h2o_res["easy"],
        h2o_res["original"],
        h2o_res["hard_public"],
        use_server_lat=False,
    )
    h2o_res["summary_server_lat"] = summarize_public(
        h2o_res["easy"],
        h2o_res["original"],
        h2o_res["hard_public"],
        use_server_lat=True,
    )
    print(
        f"  => H2O SUMMARY (HTTP):   {json.dumps(h2o_res['summary_http'])}", flush=True
    )
    print(
        f"  => H2O SUMMARY (Server): {json.dumps(h2o_res['summary_server_lat'])}",
        flush=True,
    )

    # Throughput probes (C=1, C=4, C=8)
    h2o_res["throughput"] = {
        "c1": concurrent_throughput_h2o(ad, orig_items, 1),
        "c4": concurrent_throughput_h2o(ad, orig_items, 4),
        "c8": concurrent_throughput_h2o(ad, orig_items, 8),
    }
    print(f"  => H2O THROUGHPUT: {json.dumps(h2o_res['throughput'])}", flush=True)
    report["h2o_lightning_4b"] = h2o_res

    # 2. Quartz 4B v8 Flagship — Pure System-1 (0 gen tokens, apples-to-apples!) + Chat/Prefill Throughput
    print(
        "\n=== 2. Benchmarking Quartz 4B v8 Flagship — Pure System-1 + Throughput (RTX 5090) ===",
        flush=True,
    )
    int8_path = QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-int8.safetensors"
    nvfp4_path = QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-nvfp4.safetensors"
    loras_all = [
        f"box_specialist={QUARTZ_ROOT / 'artifacts' / 'loras' / 'box_specialist.lora.safetensors'}",
        f"hard_reason={QUARTZ_ROOT / 'artifacts' / 'loras' / 'hard_reason.lora.safetensors'}",
        f"hard_reason_math={QUARTZ_ROOT / 'artifacts' / 'loras' / 'hard_reason_math.lora.safetensors'}",
    ]
    old_env = dict(os.environ)
    os.environ["QUARTZ_TEXT_MOE_LORA"] = "1"
    os.environ["QUARTZ_CASCADE_RETOOL"] = "1"
    proc = start_quartz_server(int8_path, "cuda", 8795, loras=loras_all)
    try:
        # 2a. Pure-S1 (conf_threshold = 0.0 -> 0 escalations, 0 lm_head faults!)
        q_s1: dict[str, Any] = {"model": "quartz-4b-v8-int8", "mode": "pure_s1"}
        for tier, fname in [
            ("easy", "easy.jsonl"),
            ("original", "original.jsonl"),
            ("hard_public", "hard.jsonl"),
        ]:
            t0 = time.perf_counter()
            r = run_cascade_tier(
                8795,
                tier,
                pub / fname,
                conf_threshold=0.0,
                decision_temp=2.0,
                native=True,
            )
            wall = time.perf_counter() - t0
            r["wall_s"] = round(wall, 2)
            r["decisions_per_s"] = round(r["n"] / max(1e-6, wall), 2)
            q_s1[tier] = r
            print(
                f"  [q-S1 {tier:11s}] acc={r['accuracy']*100:5.1f}% intel={r['chance_corrected_intelligence']:5.1f} "
                f"ece={r['ece_10bin']:.4f} p50={r['http_p50_ms']:.1f}ms p95={r['http_p95_ms']:.1f}ms dec/s={r['decisions_per_s']:.2f}",
                flush=True,
            )
        q_s1["summary"] = summarize_public(
            q_s1["easy"], q_s1["original"], q_s1["hard_public"]
        )
        q_s1["throughput"] = {
            "c1": concurrent_throughput_quartz_s1(8795, orig_items, 1),
            "c4": concurrent_throughput_quartz_s1(8795, orig_items, 4),
            "c8": concurrent_throughput_quartz_s1(8795, orig_items, 8),
        }
        print(f"  => QUARTZ PURE-S1 SUMMARY: {json.dumps(q_s1['summary'])}", flush=True)
        print(
            f"  => QUARTZ PURE-S1 THROUGHPUT: {json.dumps(q_s1['throughput'])}",
            flush=True,
        )
        report["quartz_4b_v8_pure_s1"] = q_s1

        # 2b. Flagship 100%-Local Text MoE (`hard_reason` + `hard_reason_math` + `ReTool`, t=0.75)
        print(
            "\n=== 3. Benchmarking Quartz 4B v8 Flagship — Text MoE + ReTool (`t=0.75`, 231 items) ===",
            flush=True,
        )
        q_moe: dict[str, Any] = {
            "model": "quartz-4b-v8-int8",
            "mode": "flagship_text_moe_retool",
        }
        for tier, fname in [
            ("easy", "easy.jsonl"),
            ("original", "original.jsonl"),
            ("hard_public", "hard.jsonl"),
        ]:
            t0 = time.perf_counter()
            r = run_cascade_tier(
                8795,
                tier,
                pub / fname,
                conf_threshold=0.75,
                decision_temp=2.0,
                max_s2_tokens=1280,
                reasoning_effort="medium",
                native=True,
                use_tools=True,
            )
            wall = time.perf_counter() - t0
            r["wall_s"] = round(wall, 2)
            q_moe[tier] = r
            print(
                f"  [q-MoE {tier:10s}] acc={r['accuracy']*100:5.1f}% intel={r['chance_corrected_intelligence']:5.1f} "
                f"ece={r['ece_10bin']:.4f} cal={r['calibration_score']:5.1f} p50={r['http_p50_ms']:.1f}ms p95={r['http_p95_ms']:.1f}ms",
                flush=True,
            )
            if tier == "hard_public":
                for fk, fv in r["per_family"].items():
                    print(
                        f"    {fk:18s}: {fv['correct']:2d}/{fv['n']:2d} ({fv['accuracy']*100:5.1f}%)",
                        flush=True,
                    )
        q_moe["summary"] = summarize_public(
            q_moe["easy"], q_moe["original"], q_moe["hard_public"]
        )
        print(
            f"  => QUARTZ FLAGSHIP MoE SUMMARY: {json.dumps(q_moe['summary'])}",
            flush=True,
        )
        report["quartz_4b_v8_flagship_moe_retool"] = q_moe

        # 2c. Chat Decode & Long-Context Prefill Throughput on INT8
        lp_prompt = f"Context:\n{json.dumps(long_item['state'], ensure_ascii=False)}\n\nQuestion: {long_item['question'].get('instructions', '')}\nAnswer concisely."
        http_json(
            "http://127.0.0.1:8795/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        t0 = time.perf_counter()
        c64, _ = http_json(
            "http://127.0.0.1:8795/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain TLS 1.3 handshake security concisely.",
                    }
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "use_mtp": True,
            },
        )
        dt64 = time.perf_counter() - t0
        t0 = time.perf_counter()
        cp1, _ = http_json(
            "http://127.0.0.1:8795/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": lp_prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
            },
        )
        dtp1 = time.perf_counter() - t0
        report["quartz_4b_v8_int8_chat_speed"] = {
            "decode_64tok_ms": round(dt64 * 1000.0, 2),
            "decode_tok_per_s": round(
                int(c64["usage"]["completion_tokens"]) / max(1e-6, dt64), 1
            ),
            "prefill_tokens": int(cp1["usage"]["prompt_tokens"]),
            "prefill_1tok_ms": round(dtp1 * 1000.0, 2),
            "prefill_tok_per_s": round(
                int(cp1["usage"]["prompt_tokens"]) / max(1e-6, dtp1), 1
            ),
        }
        print(
            f"  => QUARTZ INT8 CHAT/PREFILL: {json.dumps(report['quartz_4b_v8_int8_chat_speed'])}",
            flush=True,
        )
    finally:
        proc.terminate()
        proc.wait()
        os.environ.clear()
        os.environ.update(old_env)

    # 3. Quartz 4B v8 NVFP4 Pure-S1 + Prefill/Decode Speed Check
    print(
        "\n=== 4. Benchmarking Quartz 4B v8 NVFP4 Pure-S1 + Throughput (RTX 5090) ===",
        flush=True,
    )
    proc_fp4 = start_quartz_server(nvfp4_path, "cuda", 8795, loras=loras_all)
    try:
        q_fp4_s1: dict[str, Any] = {"model": "quartz-4b-v8-nvfp4", "mode": "pure_s1"}
        for tier, fname in [
            ("easy", "easy.jsonl"),
            ("original", "original.jsonl"),
            ("hard_public", "hard.jsonl"),
        ]:
            t0 = time.perf_counter()
            r = run_cascade_tier(
                8795,
                tier,
                pub / fname,
                conf_threshold=0.0,
                decision_temp=2.0,
                native=True,
            )
            wall = time.perf_counter() - t0
            r["wall_s"] = round(wall, 2)
            r["decisions_per_s"] = round(r["n"] / max(1e-6, wall), 2)
            q_fp4_s1[tier] = r
            print(
                f"  [fp4-S1 {tier:9s}] acc={r['accuracy']*100:5.1f}% intel={r['chance_corrected_intelligence']:5.1f} "
                f"ece={r['ece_10bin']:.4f} p50={r['http_p50_ms']:.1f}ms dec/s={r['decisions_per_s']:.2f}",
                flush=True,
            )
        q_fp4_s1["summary"] = summarize_public(
            q_fp4_s1["easy"], q_fp4_s1["original"], q_fp4_s1["hard_public"]
        )
        q_fp4_s1["throughput"] = {
            "c1": concurrent_throughput_quartz_s1(8795, orig_items, 1),
            "c8": concurrent_throughput_quartz_s1(8795, orig_items, 8),
        }
        print(
            f"  => QUARTZ NVFP4 PURE-S1 SUMMARY: {json.dumps(q_fp4_s1['summary'])}",
            flush=True,
        )
        report["quartz_4b_v8_nvfp4_pure_s1"] = q_fp4_s1
    finally:
        proc_fp4.terminate()
        proc_fp4.wait()

    # 4. Official 2B-9B JevBench v1.4.2.2 Peer Table
    report["jevbench_v1422_2b_to_9b_peers"] = extract_2b_to_9b_leaderboard()

    out_path = QUARTZ_ROOT / "research" / "quartz_vs_h2o_lightning_4b_bench.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL HEAD-TO-HEAD BENCHMARKS COMPLETE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
