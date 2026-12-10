#!/usr/bin/env python3
"""Live Pure-Rust CUDA Audio & Video End-to-End Benchmark for Quartz v8.

Evaluates held-out read-only splits from `../sift/data/val_omni_v4.jsonl` (Audio)
and `../sift/data/val_video.jsonl` (Multi-Frame Video + AV Conflict) directly
against a live pure-Rust `quartz serve` process:
  - Audio: ESC-50, FLEURS speech match, Audio Temporal `time_span` (tIoU / Acc@0.5),
           Silent/Corrupt Audio Abstention, Audio+Text Cross-Modal Conflict
  - Video: Multi-Frame Video `time_span` (tIoU / Acc@0.5), Multi-Frame Video QA,
           Multi-Frame Video+Audio AV Conflict
  - Reports accuracy, calibration (ECE), temporal IoU/Acc@0.5, p50/p95 latency,
    Audio Real-Time Factor (RTF), and Video frame throughput (FPS).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
QUARTZ_BIN = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 1e-6 else 0.0


def compute_ece(pairs: list[tuple[float, int]], n_bins: int = 10) -> float:
    if not pairs:
        return 0.0
    ece = 0.0
    n = len(pairs)
    for bi in range(n_bins):
        lo, hi = bi / n_bins, (bi + 1) / n_bins
        bucket = [
            p
            for p in pairs
            if (lo <= p[0] <= hi if bi == n_bins - 1 else lo <= p[0] < hi)
        ]
        if not bucket:
            continue
        avg_c = sum(p[0] for p in bucket) / len(bucket)
        avg_a = sum(p[1] for p in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_c - avg_a)
    return ece


def resolve_path(rel: str | None) -> str | None:
    if not rel:
        return None
    p = Path(rel)
    if p.is_absolute() and p.exists():
        return str(p)
    cand = SIFT_ROOT / rel
    if cand.exists():
        return str(cand.resolve())
    return None


def load_eval_samples(max_per_source: int) -> tuple[list[dict], list[dict]]:
    audio_sources = {
        "esc50",
        "fleurs",
        "synth_audio_timespan",
        "synth_abstention",
        "synth_xmodal_conflict",
    }
    video_sources = {
        "synth_video_timespan",
        "synth_video_qa",
        "synth_video_av_conflict",
    }

    audio_by_src: dict[str, list[dict]] = collections.defaultdict(list)
    with (SIFT_ROOT / "data" / "val_omni_v4.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = r.get("source")
            if src not in audio_sources:
                continue
            if not r.get("audio_path"):
                continue
            if len(audio_by_src[src]) < max_per_source:
                audio_by_src[src].append(r)

    video_by_src: dict[str, list[dict]] = collections.defaultdict(list)
    with (SIFT_ROOT / "data" / "val_video.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = r.get("source")
            if src not in video_sources:
                continue
            if len(video_by_src[src]) < max_per_source:
                video_by_src[src].append(r)

    audio_rows = [r for src in sorted(audio_by_src) for r in audio_by_src[src]]
    video_rows = [r for src in sorted(video_by_src) for r in video_by_src[src]]
    return audio_rows, video_rows


def post_decide(port: int, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/decide",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def eval_split(port: int, rows: list[dict], kind: str) -> dict:
    per_src = collections.defaultdict(
        lambda: {
            "n": 0,
            "cls_ok": 0,
            "cls_tot": 0,
            "ece_pairs": [],
            "ts_pos_ious": [],
            "ts_pres_ok": 0,
            "ts_pres_tot": 0,
            "abstain_unc": [],
            "lat_ms": [],
            "dur_s": 0.0,
            "frames": 0,
        }
    )

    for idx, r in enumerate(rows):
        src = r["source"]
        media: dict = {}
        if r.get("text"):
            media["text"] = r["text"]
        if r.get("audio_path"):
            ap = resolve_path(r["audio_path"])
            if ap:
                media["audio_path"] = ap
        if r.get("video_frames"):
            vfs = [resolve_path(fp) for fp in r["video_frames"]]
            vfs = [p for p in vfs if p]
            media["video_frames"] = vfs
            media["video_fps"] = float(r.get("video_fps") or 1.0)
            media["video_max_frames"] = int(r.get("video_max_frames") or len(vfs))
            media["video_token_budget"] = int(r.get("video_token_budget") or 70)
            media["video_extract_audio"] = bool(r.get("video_extract_audio") or False)

        schema = [
            {
                "id": f["id"],
                "type": f["type"],
                "question": f["question"],
                "options": f.get("options") or [],
                "modality": f.get("modality"),
            }
            for f in r["schema_fields"]
        ]
        payload = {"request_id": f"{kind}_{idx}", "media": media, "schema": schema}

        t0 = time.perf_counter()
        out = post_decide(port, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        st = per_src[src]
        st["n"] += 1
        st["lat_ms"].append(dt_ms)
        st["dur_s"] += float(
            r.get("audio_duration_sec") or r.get("video_duration_sec") or 0.0
        )
        st["frames"] += len(media.get("video_frames", []))

        decs = out.get("decisions", {})
        hard = r.get("hard_targets") or {}
        ts_t = r.get("time_span_targets") or {}
        ts_p = r.get("time_span_present") or {}
        abstain_map = r.get("is_abstention") or {}

        for f in r["schema_fields"]:
            fid = f["id"]
            d = decs.get(fid)
            if not d:
                continue
            if fid in hard:
                gt_idx = int(hard[fid])
                opts = f.get("options") or []
                if 0 <= gt_idx < len(opts):
                    gt_opt = opts[gt_idx]
                    pred_opt = d.get("best_option")
                    ok = int(pred_opt == gt_opt)
                    st["cls_ok"] += ok
                    st["cls_tot"] += 1
                    st["ece_pairs"].append((float(d.get("confidence", 0.5)), ok))
            if fid in abstain_map and abstain_map[fid]:
                st["abstain_unc"].append(float(d.get("epistemic_uncertainty", 0.0)))
            if f["type"] == "time_span":
                pres_gt = bool(ts_p.get(fid, fid in ts_t))
                pres_prob = float(d.get("present_prob", 0.0))
                st["ts_pres_ok"] += int((pres_prob >= 0.5) == pres_gt)
                st["ts_pres_tot"] += 1
                if pres_gt and fid in ts_t:
                    gt_span = (float(ts_t[fid][0]), float(ts_t[fid][1]))
                    pr_span = (
                        float(d.get("start_sec", 0.0)),
                        float(d.get("end_sec", 0.0)),
                    )
                    st["ts_pos_ious"].append(temporal_iou(pr_span, gt_span))

    summary = {}
    all_lats, all_pairs, all_ious = [], [], []
    tot_cls_ok = tot_cls = tot_dur = tot_frames = 0
    for src, st in sorted(per_src.items()):
        lats = sorted(st["lat_ms"])
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
        cls_acc = 100.0 * st["cls_ok"] / max(st["cls_tot"], 1)
        ece = compute_ece(st["ece_pairs"])
        entry = {
            "n": st["n"],
            "cls_acc": round(cls_acc, 2),
            "cls_ok": st["cls_ok"],
            "cls_tot": st["cls_tot"],
            "ece": round(ece, 4),
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
        }
        if st["ts_pres_tot"] > 0:
            entry["ts_pres_acc"] = round(
                100.0 * st["ts_pres_ok"] / st["ts_pres_tot"], 2
            )
        if st["ts_pos_ious"]:
            ious = st["ts_pos_ious"]
            entry["ts_mean_iou"] = round(sum(ious) / len(ious), 4)
            entry["ts_acc_05"] = round(
                100.0 * sum(1 for x in ious if x >= 0.5) / len(ious), 2
            )
            entry["ts_acc_075"] = round(
                100.0 * sum(1 for x in ious if x >= 0.75) / len(ious), 2
            )
            all_ious.extend(ious)
        if st["abstain_unc"]:
            entry["abstain_mean_unc"] = round(
                sum(st["abstain_unc"]) / len(st["abstain_unc"]), 4
            )
        if st["dur_s"] > 0:
            entry["rtf"] = round((sum(st["lat_ms"]) / 1000.0) / st["dur_s"], 4)
        if st["frames"] > 0:
            entry["fps"] = round(
                st["frames"] / max(sum(st["lat_ms"]) / 1000.0, 1e-6), 2
            )
        summary[src] = entry
        all_lats.extend(lats)
        all_pairs.extend(st["ece_pairs"])
        tot_cls_ok += st["cls_ok"]
        tot_cls += st["cls_tot"]
        tot_dur += st["dur_s"]
        tot_frames += st["frames"]

    all_lats.sort()
    agg = {
        "n": len(rows),
        "cls_acc": round(100.0 * tot_cls_ok / max(tot_cls, 1), 2),
        "ece": round(compute_ece(all_pairs), 4),
        "p50_ms": round(all_lats[len(all_lats) // 2], 1) if all_lats else 0.0,
        "p95_ms": (
            round(all_lats[min(len(all_lats) - 1, int(0.95 * len(all_lats)))], 1)
            if all_lats
            else 0.0
        ),
    }
    if all_ious:
        agg["ts_mean_iou"] = round(sum(all_ious) / len(all_ious), 4)
        agg["ts_acc_05"] = round(
            100.0 * sum(1 for x in all_ious if x >= 0.5) / len(all_ious), 2
        )
    if tot_dur > 0:
        agg["rtf"] = round((sum(all_lats) / 1000.0) / tot_dur, 4)
    if tot_frames > 0:
        agg["fps"] = round(tot_frames / max(sum(all_lats) / 1000.0, 1e-6), 2)
    return {"aggregate": agg, "by_source": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models", nargs="+", default=["4b-v8-int8", "2b-v8-int8", "4b-v8-nvfp4"]
    )
    ap.add_argument("--max-per-source", type=int, default=50)
    ap.add_argument("--port", type=int, default=18921)
    ap.add_argument("--profile-decide", action="store_true")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=QUARTZ_ROOT / "research" / "audio_video_v8_eval.json",
    )
    args = ap.parse_args()

    audio_rows, video_rows = load_eval_samples(args.max_per_source)
    print(
        f"Loaded {len(audio_rows)} Audio items and {len(video_rows)} Multi-Frame Video items (max {args.max_per_source}/source)"
    )

    results = {}
    for m in args.models:
        mpath = QUARTZ_ROOT / "artifacts" / f"quartz-{m}.safetensors"
        env = dict(os.environ)
        if args.profile_decide:
            env["QUARTZ_PROFILE_DECIDE"] = "1"
        proc = subprocess.Popen(
            [
                str(QUARTZ_BIN),
                "serve",
                "--model",
                str(mpath),
                "--backend",
                "cuda",
                "--bind",
                f"127.0.0.1:{args.port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=None if args.profile_decide else subprocess.DEVNULL,
            env=env,
        )
        try:
            for _ in range(160):
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{args.port}/health", timeout=1
                    )
                    break
                except Exception:
                    time.sleep(0.25)
            # Warmup 1 audio + 1 video item
            if audio_rows:
                eval_split(args.port, audio_rows[:1], "warm_a")
            if video_rows:
                eval_split(args.port, video_rows[:1], "warm_v")

            aud_res = eval_split(args.port, audio_rows, "audio")
            vid_res = eval_split(args.port, video_rows, "video")
            results[m] = {"audio": aud_res, "video": vid_res}

            print(f"\n================ {m} ================")
            print("AUDIO AGG:", aud_res["aggregate"])
            for s, v in aud_res["by_source"].items():
                print(f"  [Audio] {s:24s}: {v}")
            print("VIDEO AGG:", vid_res["aggregate"])
            for s, v in vid_res["by_source"].items():
                print(f"  [Video] {s:24s}: {v}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
