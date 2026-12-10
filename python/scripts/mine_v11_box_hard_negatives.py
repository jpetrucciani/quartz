#!/usr/bin/env python3
"""Hard-Negative Box Miner using Fast Pure-Rust `quartz serve --lora box_specialist=...`.

Evaluates `box_specialist` v1 across a stratified slice of `data/quartz_v11_box/train_v11_box.jsonl`
(STRICTLY training split, NEVER val or JevBench!) and saves every example where `IoU < 0.55`
(focusing on tight-bound misses & disambiguation failures) to `data/quartz_v11_box/hard_negatives_v11.jsonl`
so `box_specialist` v2 can upweight hard negatives cleanly!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
from bench_jevbench import http_json, start_quartz_server  # noqa: E402

V11_DIR = QUARTZ_ROOT / "data" / "quartz_v11_box"


def box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    uni = aa + ab - inter
    return inter / uni if uni > 1e-8 else 0.0


def sub_bucket(src: str) -> str:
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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mine Hard-Negative Box Examples from v11 Train Split"
    )
    ap.add_argument("--sample-n", type=int, default=1200)
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tr_rows = [
        json.loads(l)
        for l in (V11_DIR / "train_v11_box.jsonl").read_text().splitlines()
        if l.strip()
    ]
    by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tr_rows:
        if (
            r.get("image_path")
            and Path(r["image_path"]).exists()
            and r.get("box_targets")
        ):
            by_b[sub_bucket(str(r.get("source", "")))].append(r)
    for k in by_b:
        rng.shuffle(by_b[k])

    # Heavy focus on UI, Doc, and Small COCO where hard negatives yield maximum ImageJevBench ROI!
    quotas = {
        "ui_tight": int(args.sample_n * 0.32),
        "ui_web": int(args.sample_n * 0.13),
        "doc": int(args.sample_n * 0.27),
        "coco_small": int(args.sample_n * 0.16),
        "refcoco": int(args.sample_n * 0.12),
    }
    pool: list[dict[str, Any]] = []
    for bk, q in quotas.items():
        pool.extend(by_b[bk][:q])
    rng.shuffle(pool)

    mpath = QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-int8.safetensors"
    lora_spec = f"box_specialist={QUARTZ_ROOT / 'artifacts' / 'loras' / 'box_specialist.lora.safetensors'}"
    proc = start_quartz_server(mpath, "cuda", args.port, loras=[lora_spec])
    hard_negs: list[dict[str, Any]] = []
    stats = Counter()
    t0 = time.time()
    try:
        for i, row in enumerate(pool):
            fld = row["schema_fields"][0]
            gt = next(iter(row["box_targets"].values()))
            req = {
                "request_id": row["id"],
                "media": {"image_path": row["image_path"], "vision_token_budget": 560},
                "schema": [
                    {
                        "id": "target_box",
                        "type": "box",
                        "question": fld["question"],
                        "options": [],
                        "modality": "image",
                    }
                ],
                "abstain_threshold": 0.40,
                "max_loops": 1,
                "box_cascade": True,
                "box_zoom": False,
                "cascade_conf_threshold": 0.99,
            }
            try:
                resp, _ = http_json(
                    f"http://127.0.0.1:{args.port}/v1/decide", req, timeout=60.0
                )
                pred = resp["decisions"]["target_box"]["box_xyxy"]
                iou = box_iou(pred, gt)
            except Exception as exc:
                if i < 3:
                    print(f"  [HardNeg ERR on {row['id']}]: {exc}", flush=True)
                iou = 0.0
            bk = sub_bucket(str(row.get("source", "")))
            stats[f"eval_{bk}"] += 1
            if iou < 0.55:
                row_copy = dict(row)
                row_copy["mined_v1_iou"] = round(iou, 4)
                hard_negs.append(row_copy)
                stats[f"hard_{bk}"] += 1
                if iou >= 0.05:
                    stats["near_miss_005_055"] += 1
            if (i + 1) % 100 == 0 or (i + 1) == len(pool):
                el = (time.time() - t0) / 60.0
                print(
                    f"  [HardNeg Miner {i+1:4d}/{len(pool)}] mined={len(hard_negs)} ({len(hard_negs)/max(1,i+1)*100:.1f}%) "
                    f"near_miss={stats['near_miss_005_055']} el={el:.1f}m",
                    flush=True,
                )
    finally:
        proc.terminate()
        proc.wait()

    out_path = V11_DIR / "hard_negatives_v11.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in hard_negs) + "\n",
        encoding="utf-8",
    )
    audit = {
        "sampled_total": len(pool),
        "mined_hard_total": len(hard_negs),
        "mine_rate_pct": round(len(hard_negs) / max(1, len(pool)) * 100.0, 2),
        "stats": dict(stats),
    }
    (V11_DIR / "hard_negatives_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
