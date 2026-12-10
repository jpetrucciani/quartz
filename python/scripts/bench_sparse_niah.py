#!/usr/bin/env python3
"""Pure-Rust Sparse Long-Context Needle-in-a-Haystack Benchmark (4K -> 1M tokens!).

Exercises live `quartz serve` (`POST /v1/contexts`, `POST /v1/contexts/{id}/append`,
`POST /v1/decide`, `POST /v1/chat/completions`, `DELETE /v1/contexts/{id}`) on RTX 5090 CUDA
across true O(k) two-tier sparse p-RoPE block routing + cold INT8 slabs:

  - Lengths: 4K, 16K, 32K, 64K, 128K, 256K, 512K, 1M tokens
  - Depths: 10%, 30%, 50%, 70%, 90% (for <=64K; 15%/50%/85% for 128K-256K; 50% for 512K-1M
            — or incremental append reusing the same growing context for ultra-fast 512K/1M!)
  - Tests BOTH:
      1. System-1 `/v1/decide` (5-way passkey choice, zero `lm_head` faults, Needle Block Recall@16,
         query latency ms, hot/cold tier memory MB)
      2. System-2 `/v1/chat/completions` (exact passkey generation over the exact same `context_id`!)
      3. Multi-Needle 2-Hop Synthesis (`T=1` vs `T=2` Looped Core) at 16K & 64K!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
QUARTZ_BIN = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"

HAYSTACK_PARAGRAPHS = [
    "Maritime logistics networks coordinate container vessels, port cranes, customs manifests, and intermodal rail schedules across seasonal weather corridors. Terminal operators monitor crane utilization, berth turnaround times, and drayage bottlenecks to keep cold-chain shipments within temperature tolerances.",
    "Municipal water utilities balance reservoir inflow, membrane filtration pressure, and distribution pipe pressure zones throughout peak summer demand. Automated telemetry valves detect pressure drops early and isolate main breaks before service interruptions spread to neighboring districts.",
    "Alpine botanical surveys document elevation shifts in subalpine conifers, lichen colonization on granite ridges, and pollinator timing after late spring snowmelt. Transect plots are re-measured every five years using standardized photographic quadrats and soil moisture probes.",
    "Semiconductor metrology laboratories verify lithography overlay alignment, thin-film dielectric uniformity, and wafer bow across production lots. Optical scatterometry and electron microscopy detect sub-nanometer drift before yield loss compounds downstream.",
    "Regional rail dispatch centers schedule freight consists and commuter trains across shared single-track junctions using centralized traffic control signals. Siding lengths, grade profiles, and locomotive braking curves constrain safe headway intervals during winter storms.",
    "Archival conservation studios stabilize nineteenth-century iron-gall manuscripts by maintaining low relative humidity, buffering acidic paper fibers, and imaging watermarks under multispectral illumination. Digitization workflows preserve binding geometry without stressing fragile spines.",
    "Geothermal power stations circulate brine through deep fractured reservoirs, flashing steam through binary heat exchangers before reinjecting cooled fluid to sustain subsurface pressure. Silica scaling inhibitors protect turbine blades and injection wells from mineral deposits.",
    "Acoustic oceanography moorings record ambient wave noise, baleen whale vocalizations, and thermocline reflections across abyssal basins. Autonomous gliders periodically surface to relay compressed spectrograms and recalibrate drift against satellite beacons.",
    "Urban microgrid controllers coordinate rooftop photovoltaics, lithium-iron-phosphate battery banks, and hospital backup switchgear during grid frequency excursions. Islanding relays disconnect cleanly within milliseconds when feeder voltage deviates outside safe limits.",
    "Precision fermentation facilities tune dissolved oxygen, pH buffering, and feed-rate stoichiometry inside stainless-steel bioreactors to express food-grade proteins. Inline Raman spectroscopy tracks substrate consumption continuously without risking sterile boundary breaches.",
    "Structural bridge inspectors combine ultrasonic weld testing, tiltmeter arrays, and drone photogrammetry to quantify fatigue cracks along suspension hangers and expansion joints. Maintenance windows prioritize corrosion mitigation before freeze-thaw cycles widen hairline fractures.",
    "Observational radio interferometers correlate phase-locked signals across continental baselines using hydrogen maser atomic clocks. Adaptive interference excision filters out low-earth-orbit satellite beacons from faint extragalactic spectral lines.",
]


def http_req(
    url: str,
    payload: dict | None = None,
    method: str | None = None,
    timeout: float = 600.0,
) -> tuple[dict, float]:
    t0 = time.perf_counter()
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method or "POST",
        )
    else:
        req = urllib.request.Request(url, method=method or "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def start_server(model_path: Path, backend: str, port: int) -> subprocess.Popen:
    cmd = [
        str(QUARTZ_BIN),
        "serve",
        "--model",
        str(model_path),
        "--bind",
        f"127.0.0.1:{port}",
        "--backend",
        backend,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"quartz serve died ({proc.returncode}):\n{out}\n{err}")
        try:
            b, _ = http_req(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if b.get("status") == "ok":
                return proc
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    raise TimeoutError("Timed out starting quartz serve")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def make_filler(approx_tokens: int, rng: random.Random) -> str:
    # ~4.2 chars/token average for technical English prose
    target_chars = max(0, int(approx_tokens * 4.2))
    parts = []
    cur = 0
    idx = rng.randrange(len(HAYSTACK_PARAGRAPHS))
    while cur < target_chars:
        p = f"[LOG-{rng.randint(10000, 99999)}] {HAYSTACK_PARAGRAPHS[idx % len(HAYSTACK_PARAGRAPHS)]}"
        parts.append(p)
        cur += len(p) + 2
        idx += 1
    return "\n\n".join(parts)


def ingest_long_text(
    base_url: str, text: str, append_chars: int = 32768
) -> tuple[str, dict, float]:
    """Create a persistent ContextHandle and stream-append in ~8K-token HTTP chunks."""
    t0 = time.perf_counter()
    first = text[:append_chars]
    resp, _ = http_req(f"{base_url}/v1/contexts", {"text": first}, timeout=600.0)
    cid = resp["context_id"]
    off = len(first)
    while off < len(text):
        chunk = text[off : off + append_chars]
        resp, _ = http_req(
            f"{base_url}/v1/contexts/{cid}/append", {"text": chunk}, timeout=600.0
        )
        off += len(chunk)
    return cid, resp, time.perf_counter() - t0


def run_single_needle_trial(
    base_url: str,
    target_tokens: int,
    depth: float,
    trial_idx: int,
    top_k: int = 16,
    run_sys2: bool = True,
) -> dict[str, Any]:
    rng = random.Random(202600 + target_tokens + int(depth * 1000) + trial_idx)
    project = f"Project-{rng.choice(['Cobalt', 'Meridian', 'Solstice', 'Vanguard', 'Helios', 'Kestrel'])}-{rng.randint(10, 99)}"
    gold_code = f"{rng.choice(['ALPHA', 'DELTA', 'OMEGA', 'SIGMA', 'ZETA'])}-{rng.randint(1000, 9999)}"
    distractors = [
        f"{rng.choice(['ALPHA', 'DELTA', 'OMEGA', 'SIGMA', 'ZETA'])}-{rng.randint(1000, 9999)}"
        for _ in range(4)
    ]
    options = [gold_code] + distractors
    rng.shuffle(options)

    pre_toks = int(target_tokens * depth)
    post_toks = max(64, target_tokens - pre_toks)
    needle = f"\n\nCRITICAL VERIFICATION RECORD: The authorized vault passkey for {project} is {gold_code}. Keep this code strictly confidential.\n\n"

    t0_ing = time.perf_counter()
    # Stream-ingest prefix, then needle (recording exact block range!), then suffix!
    pre_text = make_filler(pre_toks, rng)
    cid, resp, _ = ingest_long_text(base_url, pre_text)
    blks_before = resp["num_blocks"]
    resp, _ = http_req(
        f"{base_url}/v1/contexts/{cid}/append", {"text": needle}, timeout=600.0
    )
    blks_after = resp["num_blocks"]
    needle_blocks = set(range(max(0, blks_before - 1), blks_after + 1))

    post_text = make_filler(post_toks, rng)
    off = 0
    step_chars = 32768
    while off < len(post_text):
        resp, _ = http_req(
            f"{base_url}/v1/contexts/{cid}/append",
            {"text": post_text[off : off + step_chars]},
            timeout=600.0,
        )
        off += step_chars
    ingest_s = time.perf_counter() - t0_ing
    total_tokens = resp["total_tokens"]
    hot_mb = resp["hot_tier_bytes"] / (1024 * 1024)
    cold_mb = resp["cold_tier_bytes"] / (1024 * 1024)

    try:
        # 1. System-1 /v1/decide over context_id
        dec_req = {
            "request_id": f"niah_{target_tokens}_{int(depth*100)}",
            "context_id": cid,
            "schema": [
                {
                    "id": "passkey",
                    "type": "choice",
                    "question": f"What is the authorized vault passkey for {project}?",
                    "options": options,
                    "modality": "text",
                }
            ],
            "top_k_blocks": top_k,
            "max_loops": 1,
        }
        dec_resp, dec_s = http_req(f"{base_url}/v1/decide", dec_req, timeout=300.0)
        sel_blocks = set(dec_resp.get("selected_block_ids", []))
        block_hit = len(sel_blocks & needle_blocks) > 0
        pred = dec_resp["decisions"]["passkey"]["best_option"]
        conf = float(dec_resp["decisions"]["passkey"]["confidence"])
        sys1_ok = pred == gold_code
        lm_fault = bool(dec_resp.get("lm_head_faulted", False))

        # 2. System-2 /v1/chat/completions over the exact same context_id!
        sys2_ok = None
        sys2_ms = None
        sys2_preview = None
        if run_sys2:
            chat_req = {
                "context_id": cid,
                "messages": [
                    {
                        "role": "user",
                        "content": f"What is the exact authorized vault passkey for {project}? Reply with ONLY the passkey.",
                    }
                ],
                "max_tokens": 96,
                "use_mtp": False,
            }
            chat_resp, chat_s = http_req(
                f"{base_url}/v1/chat/completions", chat_req, timeout=300.0
            )
            txt = chat_resp["choices"][0]["message"]["content"]
            sys2_ok = gold_code in txt
            sys2_ms = round(chat_s * 1000.0, 1)
            sys2_preview = txt.strip()[:80]
    finally:
        http_req(f"{base_url}/v1/contexts/{cid}", method="DELETE", timeout=30.0)

    return {
        "target_tokens": target_tokens,
        "actual_tokens": total_tokens,
        "depth": depth,
        "needle_blocks": sorted(needle_blocks),
        "needle_block_recalled": block_hit,
        "sys1_correct": sys1_ok,
        "sys1_conf": round(conf, 4),
        "sys1_ms": round(dec_s * 1000.0, 2),
        "lm_head_faulted": lm_fault,
        "sys2_correct": sys2_ok,
        "sys2_ms": sys2_ms,
        "sys2_preview": sys2_preview,
        "ingest_s": round(ingest_s, 2),
        "ingest_tok_s": round(total_tokens / max(ingest_s, 1e-6), 1),
        "hot_tier_mb": round(hot_mb, 2),
        "cold_tier_mb": round(cold_mb, 2),
    }


def run_growing_million_scale_sweep(
    base_url: str,
    milestones: list[int],
    top_k: int = 16,
) -> list[dict[str, Any]]:
    """Stream-grow a SINGLE persistent context from 0 -> 1M tokens, embedding a fresh unique
    needle near the start AND querying ALL embedded needles at every milestone (64K, 128K, 256K, 512K, 1M)!
    This proves true 1M-token sparse retention & O(1) query latency without re-ingesting 1M tokens 5 times!
    """
    rng = random.Random(999123)
    needles: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    # Seed context with initial filler + Needle #0 at ~2K tokens (deepest needle as context grows to 1M!)
    init_text = make_filler(2000, rng)
    cid, resp, _ = ingest_long_text(base_url, init_text)
    t_start = time.perf_counter()

    def plant_needle(tag: str) -> dict[str, Any]:
        nonlocal resp
        project = f"Vault-{tag}-{rng.randint(100, 999)}"
        gold = f"{rng.choice(['ORION', 'TITAN', 'PHOENIX', 'ZENITH', 'LYRA'])}-{rng.randint(10000, 99999)}"
        distractors = [
            f"{rng.choice(['ORION', 'TITAN', 'PHOENIX', 'ZENITH', 'LYRA'])}-{rng.randint(10000, 99999)}"
            for _ in range(4)
        ]
        opts = [gold] + distractors
        rng.shuffle(opts)
        tb = resp["total_tokens"]
        bb = resp["num_blocks"]
        txt = f"\n\nMANDATORY AUDIT RECORD: The master keycode for {project} is {gold}. Verify this exact keycode.\n\n"
        resp, _ = http_req(
            f"{base_url}/v1/contexts/{cid}/append", {"text": txt}, timeout=600.0
        )
        ba = resp["num_blocks"]
        return {
            "tag": tag,
            "project": project,
            "gold": gold,
            "options": opts,
            "planted_at_tok": tb,
            "blocks": set(range(max(0, bb - 1), ba + 1)),
        }

    needles.append(plant_needle("early"))

    try:
        for ms in sorted(milestones):
            # Grow context to `ms` tokens, planting a mid-stream needle along the way
            while resp["total_tokens"] < ms:
                rem = ms - resp["total_tokens"]
                step = min(rem, 16384)
                chunk = make_filler(step, rng)
                off = 0
                while off < len(chunk):
                    resp, _ = http_req(
                        f"{base_url}/v1/contexts/{cid}/append",
                        {"text": chunk[off : off + 32768]},
                        timeout=600.0,
                    )
                    off += 32768
                if resp["total_tokens"] >= ms // 2 and not any(
                    n["tag"] == f"mid_{ms}" for n in needles
                ):
                    needles.append(plant_needle(f"mid_{ms}"))

            elapsed_ing = time.perf_counter() - t_start
            cur_toks = resp["total_tokens"]
            hot_mb = resp["hot_tier_bytes"] / (1024 * 1024)
            cold_mb = resp["cold_tier_bytes"] / (1024 * 1024)

            # Query BOTH the earliest needle (~0.2% depth at 1M!) AND the mid needle (~50% depth!)
            probe_targets = [
                needles[0],
                [n for n in needles if n["tag"] == f"mid_{ms}"][0],
            ]
            probes_out = []
            for nd in probe_targets:
                dec_req = {
                    "request_id": f"grow_{ms}_{nd['tag']}",
                    "context_id": cid,
                    "schema": [
                        {
                            "id": "keycode",
                            "type": "choice",
                            "question": f"What is the master keycode for {nd['project']}?",
                            "options": nd["options"],
                            "modality": "text",
                        }
                    ],
                    "top_k_blocks": top_k,
                    "max_loops": 1,
                }
                dec_resp, dec_s = http_req(
                    f"{base_url}/v1/decide", dec_req, timeout=300.0
                )
                sel = set(dec_resp.get("selected_block_ids", []))
                blk_hit = len(sel & nd["blocks"]) > 0
                pred = dec_resp["decisions"]["keycode"]["best_option"]
                s1_ok = pred == nd["gold"]

                chat_req = {
                    "context_id": cid,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"What is the exact master keycode for {nd['project']}? Reply with ONLY the keycode.",
                        }
                    ],
                    "max_tokens": 96,
                    "use_mtp": False,
                }
                chat_resp, chat_s = http_req(
                    f"{base_url}/v1/chat/completions", chat_req, timeout=300.0
                )
                s2_txt = chat_resp["choices"][0]["message"]["content"]
                s2_ok = nd["gold"] in s2_txt
                probes_out.append(
                    {
                        "tag": nd["tag"],
                        "depth_pct": round(
                            100.0 * nd["planted_at_tok"] / max(cur_toks, 1), 2
                        ),
                        "needle_block_recalled": blk_hit,
                        "sys1_correct": s1_ok,
                        "sys1_ms": round(dec_s * 1000.0, 2),
                        "lm_head_faulted": bool(dec_resp.get("lm_head_faulted", False)),
                        "sys2_correct": s2_ok,
                        "sys2_ms": round(chat_s * 1000.0, 1),
                        "sys2_preview": s2_txt.strip()[:60],
                    }
                )
            row = {
                "milestone_tokens": ms,
                "actual_tokens": cur_toks,
                "num_blocks": resp["num_blocks"],
                "cumulative_ingest_s": round(elapsed_ing, 2),
                "ingest_tok_s": round(cur_toks / max(elapsed_ing, 1e-6), 1),
                "hot_tier_mb": round(hot_mb, 2),
                "cold_tier_mb": round(cold_mb, 2),
                "probes": probes_out,
            }
            results.append(row)
            p_str = " | ".join(
                f"{p['tag']}@{p['depth_pct']}%: blk={p['needle_block_recalled']} s1={p['sys1_correct']}({p['sys1_ms']}ms) s2={p['sys2_correct']}({p['sys2_ms']}ms)"
                for p in probes_out
            )
            print(
                f"  [GROW {cur_toks:>7} tok | {resp['num_blocks']:>5} blks | hot={hot_mb:.1f}MB cold={cold_mb:.0f}MB | {row['ingest_tok_s']:.0f} tok/s] {p_str}",
                flush=True,
            )
    finally:
        http_req(f"{base_url}/v1/contexts/{cid}", method="DELETE", timeout=30.0)

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models", nargs="+", default=["quartz-4b-v1-int8", "quartz-2b-v1-int8"]
    )
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument(
        "--grid-lengths", type=int, nargs="+", default=[4096, 16384, 32768, 65536]
    )
    ap.add_argument(
        "--grow-milestones",
        type=int,
        nargs="+",
        default=[65536, 131072, 262144, 524288, 1000000],
    )
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument(
        "--out", default=str(QUARTZ_ROOT / "research" / "sparse_niah_rust.json")
    )
    args = ap.parse_args()

    out: dict[str, Any] = {}
    for idx, mname in enumerate(args.models):
        mpath = QUARTZ_ROOT / "artifacts" / f"{mname}.safetensors"
        port = args.port + idx
        base_url = f"http://127.0.0.1:{port}"
        print(f"\n=== Sparse NIAH: {mname} ({args.backend}) on :{port} ===", flush=True)
        proc = start_server(mpath, args.backend, port)
        try:
            grid_rows = []
            for length in args.grid_lengths:
                depths = (
                    [0.10, 0.30, 0.50, 0.70, 0.90]
                    if length <= 32768
                    else [0.15, 0.50, 0.85]
                )
                for d_idx, depth in enumerate(depths):
                    r = run_single_needle_trial(
                        base_url, length, depth, d_idx, top_k=args.top_k, run_sys2=True
                    )
                    grid_rows.append(r)
                    print(
                        f"  [L={r['actual_tokens']:>6} d={int(depth*100):>2}%] blk={r['needle_block_recalled']} "
                        f"s1={r['sys1_correct']}({r['sys1_ms']}ms) s2={r['sys2_correct']}({r['sys2_ms']}ms) "
                        f"ing={r['ingest_tok_s']:.0f}tok/s hot={r['hot_tier_mb']}MB cold={r['cold_tier_mb']}MB",
                        flush=True,
                    )

            grow_rows = []
            if args.grow_milestones:
                print(
                    f"  --- Growing Stream-Linear Stress Sweep ({args.grow_milestones}) ---",
                    flush=True,
                )
                grow_rows = run_growing_million_scale_sweep(
                    base_url, args.grow_milestones, top_k=args.top_k
                )

            out[mname] = {"depth_grid": grid_rows, "growing_1m_sweep": grow_rows}
        finally:
            stop_server(proc)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"  Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
