#!/usr/bin/env python3
"""Official JevBench (Public Text Track + ImageJevBench Box Track) Evaluator for Quartz!

Evaluates our pure-Rust `quartz serve` HTTP `/v1/decide` endpoint (RTX 5090 CUDA,
zero `lm_head` page faults) directly using JevBench's official scoring and metric
definitions from https://github.com/fstandhartinger/jevbench:

  1. Text Track (231 public decisions):
       - `datasets/public/easy.jsonl`     (48 items)
       - `datasets/public/original.jsonl` (72 items, standard public + paraphrase pairs + ordinal)
       - `datasets/public/hard.jsonl`     (111 items, up to 3.7K-tok policies + 10 exact `gold_probs`)
     Computes official accuracy, chance-corrected Intelligence, 10-bin ECE, Brier,
     probability fidelity (`100 * (1 - mean_TVD)`), paraphrase consistency, ordinal MAE,
     valid/exact-sum rate, raw & adjusted p50/p95 latency, and `lm_head_faulted`.

  2. ImageJevBench Box Track (300 public images):
       - `datasets/imagejev-box-v0.1/items.jsonl` (200 COCO single/referring/small, 50 Doc, 50 UI)
     Computes official Box Intelligence (`100 * mean IoU`), Acc@0.5, Acc@0.75,
     Calibration (`100 * (1 - ECE/0.5)` on `IoU >= 0.5`), Box Capability Score,
     per-family breakdown, and raw p50/p95 latency.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

JEVBENCH_DIR = Path("/tmp/jevbench")
QUARTZ_ROOT = Path(__file__).resolve().parents[2]
QUARTZ_BIN = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"

sys.path.insert(0, str(JEVBENCH_DIR))
from jevbench import composite_v13, metrics, scoring  # noqa: E402


def http_json(
    url: str, payload: dict | None = None, timeout: float = 120.0
) -> tuple[dict, float]:
    t0 = time.perf_counter()
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return body, elapsed


def start_quartz_server(
    model_path: Path, backend: str, port: int, loras: list[str] | None = None
) -> subprocess.Popen:
    env = os.environ.copy()
    # Ensure CUDA runtime libraries are visible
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
    for spec in loras or []:
        cmd.extend(["--lora", spec])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(
                f"quartz serve exited early ({proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        try:
            body, _ = http_json(health_url, None, timeout=2.0)
            if body.get("status") == "ok" or body.get("ok") is True or "model" in body:
                return proc
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    raise TimeoutError(f"Timed out waiting for quartz serve on port {port}")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def build_text_request(
    item: dict,
    readout: str = "head",
    logit_temp: float = 1.0,
    decision_temp: float | None = None,
) -> tuple[dict, dict[str, str]]:
    """Map a canonical JevBench text task into Quartz `/v1/decide` DecisionRequest.

    Returns (request_dict, option_text_to_label_map).
    """
    q = item["question"]
    qtype = q["type"]  # "choice" | "noul" | "score"
    labels = [str(x) for x in item["labels"]]
    instr = q.get("instructions", "").strip()
    criteria = q.get("criteria")

    opt_to_label: dict[str, str] = {}
    if qtype == "noul":
        q_text = instr
        if isinstance(criteria, dict):
            c_no = criteria.get("no") or criteria.get("false") or ""
            c_yes = criteria.get("yes") or criteria.get("true") or ""
            if c_no or c_yes:
                q_text = f"{instr}\n- no: {c_no}\n- yes: {c_yes}"
        options = ["no", "yes"]
        for lab in labels:
            opt_to_label[lab] = lab
        field_type = "noul"
    elif qtype == "choice":
        q_text = instr
        options = []
        for lab in labels:
            desc = criteria.get(lab) if isinstance(criteria, dict) else None
            opt_str = f"{lab}: {desc}" if desc else lab
            options.append(opt_str)
            opt_to_label[opt_str] = lab
        field_type = "choice"
    elif qtype == "score":
        q_text = instr
        options = []
        for idx, lab in enumerate(labels):
            desc = None
            if isinstance(criteria, list) and idx < len(criteria):
                desc = criteria[idx]
            elif isinstance(criteria, dict):
                desc = criteria.get(lab) or criteria.get(str(idx))
            opt_str = f"{lab}: {desc}" if desc else lab
            options.append(opt_str)
            opt_to_label[opt_str] = lab
        field_type = "score"
    else:
        raise ValueError(f"Unsupported question type: {qtype}")

    state_raw = item["state"]
    state_str = (
        state_raw
        if isinstance(state_raw, str)
        else json.dumps(state_raw, indent=2, ensure_ascii=False)
    )

    req = {
        "request_id": item["id"],
        "media": {"text": state_str},
        "schema": [
            {
                "id": "decision",
                "type": field_type,
                "question": q_text,
                "options": options,
                "modality": "text",
            }
        ],
        "abstain_threshold": 0.40,
        "max_loops": 1,
        "readout": readout,
        "logit_temperature": logit_temp,
        **(
            {"decision_temperature": decision_temp} if decision_temp is not None else {}
        ),
    }
    return req, opt_to_label


def run_text_tier(
    port: int,
    tier_name: str,
    jsonl_path: Path,
    readout: str = "head",
    logit_temp: float = 1.0,
    decision_temp: float | None = None,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/decide"
    items = [
        json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()
    ]

    # Warmup once on first item (uncounted) so CUDA kernels/graphs are hot
    w_req, _ = build_text_request(
        items[0], readout=readout, logit_temp=logit_temp, decision_temp=decision_temp
    )
    http_json(url, w_req)

    results_by_id: dict[str, dict] = {}
    tasks_by_id: dict[str, Any] = {}
    latencies_s: list[float] = []
    server_lat_ms: list[float] = []
    ece_pairs: list[tuple[float, bool]] = []
    briers: list[float] = []
    tvds: list[float] = []
    ord_pairs: list[tuple[int, float]] = []
    per_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "correct": 0, "valid": 0}
    )
    option_counts: dict[int, int] = defaultdict(int)
    lm_head_faulted_any = False
    n_valid = 0
    n_strict_valid = 0
    n_correct = 0
    n_tokens_total = 0

    for item in items:
        req, opt_to_label = build_text_request(
            item, readout=readout, logit_temp=logit_temp, decision_temp=decision_temp
        )
        labels = [str(x) for x in item["labels"]]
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

        resp, elapsed_s = http_json(url, req, timeout=120.0)
        latencies_s.append(elapsed_s)
        server_lat_ms.append(float(resp.get("latency_ms", elapsed_s * 1000.0)))
        n_tokens_total += int(resp.get("num_prefill_tokens", 0))
        if resp.get("lm_head_faulted"):
            lm_head_faulted_any = True

        dec = resp["decisions"]["decision"]
        raw_probs = dec["probs"]
        # Map Quartz option keys back to exact JevBench labels
        probs = {}
        for opt_str, lab in opt_to_label.items():
            if opt_str in raw_probs:
                probs[lab] = float(raw_probs[opt_str])
            elif lab in raw_probs:
                probs[lab] = float(raw_probs[lab])
            else:
                probs[lab] = 0.0

        sc = scoring.score_task(probs, task_obj)
        results_by_id[item["id"]] = sc
        fam = task_obj.family
        per_family[fam]["n"] += 1
        if sc["valid"]:
            n_valid += 1
            per_family[fam]["valid"] += 1
        if sc["strict_valid"]:
            n_strict_valid += 1
        if sc["correct"]:
            n_correct += 1
            per_family[fam]["correct"] += 1

        if sc["valid"] and task_obj.expected is not None:
            clean_p = sc["probs"]
            ece_pairs.append(
                (scoring.top_label_confidence(clean_p), bool(sc["correct"]))
            )
            briers.append(metrics.brier_score(clean_p, task_obj.expected, labels))
            if item["question"]["type"] == "score" and "ordinal_ev" in sc:
                ord_pairs.append((int(task_obj.expected), float(sc["ordinal_ev"])))
            gold_probs = (item.get("provenance") or {}).get("gold_probs")
            if gold_probs:
                tvds.append(composite_v13.tvd(clean_p, gold_probs, labels))

    n = len(items)
    acc = n_correct / n if n else 0.0
    chance = composite_v13.chance_from_option_counts(option_counts)
    intel = composite_v13.chance_corrected_accuracy(acc, chance)
    ece_res = metrics.ece_top_label(ece_pairs, n_bins=10)
    mean_brier = sum(briers) / len(briers) if briers else None
    mean_tvd = sum(tvds) / len(tvds) if tvds else None
    prob_fidelity = (100.0 * (1.0 - mean_tvd)) if mean_tvd is not None else None
    cal_score = composite_v13.calibration(ece_res["ece"], mean_tvd)
    lat = metrics.latency_summary(latencies_s)
    srv_p50_ms = metrics.percentile(server_lat_ms, 0.5)
    srv_p95_ms = metrics.percentile(server_lat_ms, 0.95)
    para = metrics.paraphrase_consistency(results_by_id, tasks_by_id)

    fam_summary = {
        fam: {
            "n": d["n"],
            "correct": d["correct"],
            "accuracy": round(d["correct"] / d["n"], 4) if d["n"] else 0.0,
        }
        for fam, d in sorted(per_family.items())
    }

    return {
        "tier": tier_name,
        "n": n,
        "correct": n_correct,
        "accuracy": round(acc, 4),
        "chance_baseline": round(chance, 4),
        "chance_corrected_intelligence": round(intel, 2),
        "valid_rate": round(n_valid / n, 4),
        "strict_valid_rate": round(n_strict_valid / n, 4),
        "ece_10bin": round(ece_res["ece"], 4),
        "brier": round(mean_brier, 4) if mean_brier is not None else None,
        "mean_tvd": round(mean_tvd, 4) if mean_tvd is not None else None,
        "probability_fidelity": (
            round(prob_fidelity, 2) if prob_fidelity is not None else None
        ),
        "calibration_score": round(cal_score, 2) if cal_score is not None else None,
        "ordinal_mae": round(metrics.ordinal_mae(ord_pairs), 4) if ord_pairs else None,
        "paraphrase_consistency": (
            round(para["consistency"], 4) if para["consistency"] is not None else None
        ),
        "paraphrase_pairs": para["pairs"],
        "http_p50_ms": round(lat["p50_s"] * 1000.0, 2),
        "http_p95_ms": round(lat["p95_s"] * 1000.0, 2),
        "server_p50_ms": round(srv_p50_ms, 2),
        "server_p95_ms": round(srv_p95_ms, 2),
        "mean_prefill_tokens": round(n_tokens_total / n, 1),
        "lm_head_faulted": lm_head_faulted_any,
        "per_family": fam_summary,
    }


def box_iou(a: list[float], b: dict[str, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b["left"], b["top"], b["right"], b["bottom"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-9 else 0.0


def run_image_box_track(
    port: int,
    box_dir: Path,
    vision_budget: int = 140,
    box_zoom: bool = False,
    box_tiled: bool = False,
    box_cascade: bool = False,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/decide"
    items = [
        json.loads(line)
        for line in (box_dir / "items.jsonl").read_text().splitlines()
        if line.strip()
    ]

    # Warmup on item 0
    def make_req(it: dict) -> dict:
        instr = it["instructions"].replace(" in `photo`", "").strip()
        return {
            "request_id": it["id"],
            "media": {
                "image_path": str(box_dir / it["image"]),
                "vision_token_budget": vision_budget,
            },
            "schema": [
                {
                    "id": "target_box",
                    "type": "box",
                    "question": f"Locate {instr} in the image.",
                    "options": [],
                    "modality": "image",
                }
            ],
            "abstain_threshold": 0.40,
            "max_loops": 1,
            "box_zoom": box_zoom,
            "box_tiled": box_tiled,
            "box_cascade": box_cascade,
        }

    http_json(url, make_req(items[0]), timeout=120.0)

    ious: list[float] = []
    acc50 = 0
    acc75 = 0
    ece_pairs: list[tuple[float, bool]] = []
    latencies_s: list[float] = []
    by_group: dict[str, list[float]] = defaultdict(list)
    full_img_ious: list[float] = []
    lm_head_faulted_any = False

    for idx, it in enumerate(items):
        resp, elapsed_s = http_json(url, make_req(it), timeout=120.0)
        latencies_s.append(elapsed_s)
        if resp.get("lm_head_faulted"):
            lm_head_faulted_any = True
        dec = resp["decisions"]["target_box"]
        pred_box = dec["box"]
        conf = float(
            dec.get("iou_conf")
            if dec.get("iou_conf") is not None
            else dec.get("present_prob", 0.5)
        )
        iou = box_iou(pred_box, it["gold"])
        ious.append(iou)
        full_img_ious.append(box_iou([0.0, 0.0, 1.0, 1.0], it["gold"]))
        hit50 = iou >= 0.5
        if hit50:
            acc50 += 1
        if iou >= 0.75:
            acc75 += 1
        ece_pairs.append((conf, hit50))
        grp = f"{it['family']}/{it['kind']}" if it.get("kind") else it["family"]
        by_group[grp].append(iou)
        if (idx + 1) % 50 == 0:
            print(
                f"    [imagejev-box] {idx + 1}/{len(items)} mean_iou={sum(ious)/len(ious):.4f} acc@0.5={acc50/len(ious)*100:.1f}%",
                flush=True,
            )

    n = len(items)
    mean_iou = sum(ious) / n
    box_intel = 100.0 * mean_iou
    ece_res = metrics.ece_top_label(ece_pairs, n_bins=10)
    cal = max(0.0, 100.0 * (1.0 - ece_res["ece"] / 0.5))
    cap = 0.5 * (box_intel + cal)
    lat = metrics.latency_summary(latencies_s)

    return {
        "n": n,
        "box_intelligence": round(box_intel, 2),
        "mean_iou": round(mean_iou, 4),
        "acc_at_0_5": round(acc50 / n, 4),
        "acc_at_0_75": round(acc75 / n, 4),
        "ece_at_0_5": round(ece_res["ece"], 4),
        "calibration": round(cal, 2),
        "box_capability_score": round(cap, 2),
        "full_image_baseline_intel": round(100.0 * sum(full_img_ious) / n, 2),
        "http_p50_ms": round(lat["p50_s"] * 1000.0, 2),
        "http_p95_ms": round(lat["p95_s"] * 1000.0, 2),
        "lm_head_faulted": lm_head_faulted_any,
        "by_group": {
            k: {
                "n": len(v),
                "box_intelligence": round(100.0 * sum(v) / len(v), 2),
                "acc_at_0_5": round(sum(1 for x in v if x >= 0.5) / len(v), 4),
            }
            for k, v in sorted(by_group.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "quartz-4b-v1-int8",
            "quartz-4b-v1-q4_0",
            "quartz-4b-v1-q3_0_mix",
            "quartz-2b-v1-int8",
            "quartz-2b-v1-q4_0",
        ],
    )
    ap.add_argument(
        "--box-models",
        nargs="+",
        default=[
            "quartz-4b-v1-int8",
            "quartz-2b-v1-int8",
        ],
    )
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--port", type=int, default=8789)
    ap.add_argument("--vision-budget", type=int, default=140)
    ap.add_argument("--readout", choices=["head", "logit", "ensemble"], default="head")
    ap.add_argument("--logit-temp", type=float, default=1.0)
    ap.add_argument("--decision-temp", type=float, default=None)
    ap.add_argument("--box-zoom", action="store_true")
    ap.add_argument("--box-tiled", action="store_true")
    ap.add_argument("--box-cascade", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument(
        "--lora",
        action="append",
        default=[],
        help="Zero-drift LoRA sidecar name=path (repeatable)",
    )
    ap.add_argument(
        "--out", default=str(QUARTZ_ROOT / "research" / "jevbench_results.json")
    )
    args = ap.parse_args()

    out_data: dict[str, Any] = {"text_public": {}, "image_box_public": {}}
    pub_dir = JEVBENCH_DIR / "datasets" / "public"
    box_dir = JEVBENCH_DIR / "datasets" / "imagejev-box-v0.1"

    for idx, mname in enumerate(args.models):
        mpath = QUARTZ_ROOT / "artifacts" / f"{mname}.safetensors"
        port = args.port + idx
        print(f"\n=== Starting {mname} ({args.backend}) on :{port} ===", flush=True)
        proc = start_quartz_server(mpath, args.backend, port, loras=args.lora)
        try:
            if not args.skip_text:
                t_easy = run_text_tier(
                    port,
                    "easy",
                    pub_dir / "easy.jsonl",
                    readout=args.readout,
                    logit_temp=args.logit_temp,
                    decision_temp=args.decision_temp,
                )
                print(
                    f"  [easy 48]     acc={t_easy['accuracy']*100:.1f}% intel={t_easy['chance_corrected_intelligence']:.1f} ece={t_easy['ece_10bin']:.4f} p50={t_easy['http_p50_ms']:.1f}ms fault={t_easy['lm_head_faulted']}",
                    flush=True,
                )

                t_orig = run_text_tier(
                    port,
                    "original",
                    pub_dir / "original.jsonl",
                    readout=args.readout,
                    logit_temp=args.logit_temp,
                    decision_temp=args.decision_temp,
                )
                print(
                    f"  [original 72] acc={t_orig['accuracy']*100:.1f}% intel={t_orig['chance_corrected_intelligence']:.1f} ece={t_orig['ece_10bin']:.4f} para={t_orig['paraphrase_consistency']} ordMAE={t_orig['ordinal_mae']} p50={t_orig['http_p50_ms']:.1f}ms",
                    flush=True,
                )

                t_hard = run_text_tier(
                    port,
                    "hard_public",
                    pub_dir / "hard.jsonl",
                    readout=args.readout,
                    logit_temp=args.logit_temp,
                    decision_temp=args.decision_temp,
                )
                print(
                    f"  [hard 111]    acc={t_hard['accuracy']*100:.1f}% intel={t_hard['chance_corrected_intelligence']:.1f} ece={t_hard['ece_10bin']:.4f} fid={t_hard['probability_fidelity']} cal={t_hard['calibration_score']} p50={t_hard['http_p50_ms']:.1f}ms",
                    flush=True,
                )

                # Compute official JevBench v1.3 public-split composite estimate (using easy/standard/hard_public;
                # judge tier is non-public so intelligence renormalizes across the 3 public tiers per composite_v13.intelligence!)
                pub_intel = composite_v13.intelligence(
                    {
                        "easy": t_easy["accuracy"],
                        "standard": t_orig["accuracy"],
                        "hard": t_hard["accuracy"],
                    },
                    tier_chances={
                        "easy": t_easy["chance_baseline"],
                        "standard": t_orig["chance_baseline"],
                        "hard": t_hard["chance_baseline"],
                    },
                )
                pub_cal = t_hard["calibration_score"]
                # Speed score using official own-GPU adjustment (x2 + 0.15s) on standard (original) tier
                pub_spd = composite_v13.speed(
                    t_orig["http_p50_ms"] / 1000.0,
                    t_orig["http_p95_ms"] / 1000.0,
                    "gpu",
                )
                # Reference cost estimate: $0.03/M input (same DeepInfra 4B ref basis as Imajev-4B; $0.015/M for 2B), 0 output tokens
                mean_toks = (
                    t_easy["mean_prefill_tokens"] * 48
                    + t_orig["mean_prefill_tokens"] * 72
                    + t_hard["mean_prefill_tokens"] * 111
                ) / 231.0
                rate_per_m = 0.015 if "2b" in mname else 0.030
                est_usd_per_1k = (mean_toks * 1000.0 / 1_000_000.0) * rate_per_m
                pub_cost = composite_v13.cost(est_usd_per_1k)
                axes = {
                    "intelligence": pub_intel,
                    "calibration": pub_cal,
                    "speed": pub_spd,
                    "cost": pub_cost,
                }
                v13_score = composite_v13.jevbench_score(axes)
                cap_score = 0.5 * (pub_intel + pub_cal)

                out_data["text_public"][mname] = {
                    "easy": t_easy,
                    "original": t_orig,
                    "hard_public": t_hard,
                    "summary_public_only": {
                        "total_decisions": 231,
                        "overall_acc": round(
                            (t_easy["correct"] + t_orig["correct"] + t_hard["correct"])
                            / 231.0,
                            4,
                        ),
                        "intelligence_v13_public": round(pub_intel, 2),
                        "calibration_hard_public": round(pub_cal, 2),
                        "capability_score_public": round(cap_score, 2),
                        "speed_score_own_gpu": round(pub_spd, 2),
                        "cost_score_est": round(pub_cost, 2),
                        "est_usd_per_1k_decisions": round(est_usd_per_1k, 5),
                        "jevbench_v13_composite_public_est": round(v13_score, 2),
                        "lm_head_faulted": any(
                            [
                                t_easy["lm_head_faulted"],
                                t_orig["lm_head_faulted"],
                                t_hard["lm_head_faulted"],
                            ]
                        ),
                    },
                }
                print(
                    f"  => {mname} PUBLIC SUMMARY: overall={out_data['text_public'][mname]['summary_public_only']['overall_acc']*100:.1f}% | Intel={pub_intel:.1f} | Cal={pub_cal:.1f} | Cap={cap_score:.1f} | Spd={pub_spd:.1f} | v1.3_est={v13_score:.2f}",
                    flush=True,
                )

            if mname in args.box_models:
                print(
                    f"  Running ImageJevBench Box track (300 images, budget={args.vision_budget}, zoom={args.box_zoom}, tiled={args.box_tiled}, cascade={args.box_cascade}) on {mname}...",
                    flush=True,
                )
                box_res = run_image_box_track(
                    port,
                    box_dir,
                    vision_budget=args.vision_budget,
                    box_zoom=args.box_zoom,
                    box_tiled=args.box_tiled,
                    box_cascade=args.box_cascade,
                )
                out_data["image_box_public"][mname] = box_res
                print(
                    f"  => {mname} IMAGE BOX: BoxIntel={box_res['box_intelligence']:.2f} Acc@0.5={box_res['acc_at_0_5']*100:.1f}% Cal={box_res['calibration']:.2f} Cap={box_res['box_capability_score']:.2f} p50={box_res['http_p50_ms']:.1f}ms",
                    flush=True,
                )
        finally:
            stop_server(proc)

        # Incremental save after every model
        Path(args.out).write_text(json.dumps(out_data, indent=2))
        print(f"  Saved checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
