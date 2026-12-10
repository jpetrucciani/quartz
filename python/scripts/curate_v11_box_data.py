#!/usr/bin/env python3
"""Curate `data/quartz_v11_box/` — Tight Visual UI (`ShowUI-desktop` & `ShowUI-web`) + OCR-Anchored DocLayNet-v1.1 + DOM-Cleaned WaveUI.

Fixes the exact data-quality root causes identified in Report 17:
  1. Streams ~5,000 fresh tight pixel-aligned desktop UI icons/buttons/menus from `showlab/ShowUI-desktop` (`train`)
     and ~3,000 tight interactive web elements (`Button`/`Icon`/`Link`/`Input`/`Tab`) from `showlab/ShowUI-web` (`train`).
  2. Streams ~3,000 fresh OCR-anchored document regions from `ds4sd/DocLayNet-v1.1` (`train`) using actual `pdf_cells`
     text strings so every prompt uniquely identifies a specific caption, header, footnote, or table!
  3. Filters loose WaveUI DOM container boxes (`area > 0.08` or `width > 0.45 && height > 0.08`) from `v10_box_clean`.
  4. Enforces ZERO ImageJevBench / JevBench contamination via `JevBenchContaminationFilter` (0 COCO IDs, 0 SHA-256,
     0 decoded RGB SHA-256, 0 perceptual dHash <= 6, 0 text 12-gram overlaps) and strict RGB-hash train/val disjointness!
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from datasets import load_dataset
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
from audit_v5_contamination import (
    JevBenchContaminationFilter,
    compute_rgb_sha256,
)  # noqa: E402

V10_DIR = QUARTZ_ROOT / "data" / "quartz_v10_box_clean"
V11_DIR = QUARTZ_ROOT / "data" / "quartz_v11_box"
IMG_DIR = V11_DIR / "images"

DOCLAYNET_CATS = {
    1: "caption",
    2: "footnote",
    3: "formula",
    4: "list item",
    5: "page footer",
    6: "page header",
    7: "figure",
    8: "section header",
    9: "table",
    10: "text paragraph",
    11: "document title",
}

TIGHT_WEB_TYPES = {
    "button",
    "icon",
    "link",
    "input",
    "tab",
    "checkbox",
    "radio",
    "menuitem",
    "switch",
    "searchbox",
}


def clean_phrase(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    s = s.strip(" .,:;\"'")
    if len(s) > 95:
        s = s[:95].rsplit(" ", 1)[0].strip()
    return s


def save_resized_jpg(
    img: Image.Image, out_path: Path, max_side: int = 1600, quality: int = 94
) -> None:
    if out_path.exists():
        return
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize(
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=quality, subsampling=0)


def make_box_row(
    *,
    rid: str,
    source: str,
    img_path: Path,
    question: str,
    box_xyxy: list[float],
    budget: int = 560,
) -> dict[str, Any]:
    x1, y1, x2, y2 = [round(max(0.0, min(1.0, float(v))), 5) for v in box_xyxy]
    return {
        "id": rid,
        "source": source,
        "text": None,
        "image_path": str(img_path),
        "audio_path": None,
        "video_path": None,
        "video_frames": [],
        "video_fps": 1.0,
        "video_max_frames": 8,
        "video_token_budget": 70,
        "video_extract_audio": True,
        "audio_duration_sec": None,
        "video_duration_sec": None,
        "vision_token_budget": budget,
        "schema_fields": [
            {
                "id": "target_box",
                "type": "box",
                "question": question,
                "options": [],
                "modality": "image",
            }
        ],
        "hard_targets": {},
        "multi_targets": {},
        "soft_targets": {},
        "time_span_targets": {},
        "time_span_present": {},
        "box_targets": {"target_box": [x1, y1, x2, y2]},
        "box_present": {"target_box": True},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {},
        "is_conflict": False,
        "group_id": None,
        "is_hard": True,
    }


def valid_box(
    b: list[float], *, max_area: float = 0.55, max_aspect: float = 18.0
) -> bool:
    if len(b) != 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in b]
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        return False
    w, h = x2 - x1, y2 - y1
    if w < 0.008 or h < 0.008:
        return False
    area = w * h
    if area < 0.00015 or area > max_area:
        return False
    asp = max(w / h, h / w)
    return asp <= max_aspect


def main() -> None:
    rng = random.Random(20261208)
    V11_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    filt = JevBenchContaminationFilter()
    print(
        f"Contamination filter loaded: {json.dumps(filt.reference_summary())}",
        flush=True,
    )

    # Track val image paths from v10 so we NEVER leak any v10 val image into v11 train!
    v10_train_raw = [
        json.loads(l)
        for l in (V10_DIR / "train_v10_box_clean.jsonl").read_text().splitlines()
        if l.strip()
    ]
    v10_val_raw = [
        json.loads(l)
        for l in (V10_DIR / "val_v10_box_clean.jsonl").read_text().splitlines()
        if l.strip()
    ]
    val_img_paths = {r["image_path"] for r in v10_val_raw if r.get("image_path")}

    stats = Counter()
    kept_train: list[dict[str, Any]] = []
    # Filter loose DOM wrapper containers out of WaveUI in v10_train
    for r in v10_train_raw:
        src = str(r.get("source", ""))
        bt = r.get("box_targets", {})
        if src == "v8_ui_waveui" and bt:
            b = next(iter(bt.values()))
            w, h = max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1])
            area = w * h
            # Drop loose CSS wrapper containers & overly tall/wide divs in WaveUI
            if area > 0.075 or (w > 0.45 and h > 0.075):
                stats["waveui_dom_wrapper_dropped"] += 1
                continue
        kept_train.append(r)
        stats["v10_train_kept"] += 1

    new_rows: list[tuple[str, dict[str, Any]]] = []  # (rgb_sha, row)
    seen_img_clean: dict[str, tuple[bool, Path]] = {}

    # ------------------------------------------------------------------
    # 1. Stream `showlab/ShowUI-desktop` (tight pixel-aligned desktop UI!)
    # ------------------------------------------------------------------
    print(
        "Streaming showlab/ShowUI-desktop (target: 5,000 tight desktop UI widgets)...",
        flush=True,
    )
    try:
        ds_desk = load_dataset("showlab/ShowUI-desktop", split="train", streaming=True)
        got_desk = 0
        for row in ds_desk:
            if got_desk >= 5000:
                break
            img = row.get("image")
            if img is None:
                continue
            instr_raw = row.get("instruction")
            bbox_raw = row.get("bbox")
            # Handle either single or list format
            if isinstance(instr_raw, str):
                instrs = [instr_raw]
                bboxes = [bbox_raw]
            elif isinstance(instr_raw, list) and isinstance(bbox_raw, list):
                instrs = instr_raw
                bboxes = bbox_raw
            else:
                continue
            rsha = compute_rgb_sha256(img)
            if rsha not in seen_img_clean:
                ok_img, reason = filt.check_image(img=img)
                if not ok_img:
                    stats[f"blocked_desk_{reason.split(':')[0]}"] += 1
                    seen_img_clean[rsha] = (False, Path())
                    continue
                ipath = IMG_DIR / "showui_desktop" / f"desk_{rsha[:16]}.jpg"
                save_resized_jpg(img, ipath, max_side=1600, quality=95)
                seen_img_clean[rsha] = (True, ipath)
            ok_flag, ipath = seen_img_clean[rsha]
            if not ok_flag:
                continue
            # Sample up to 3 clean widgets per screenshot for diversity
            pairs = list(zip(instrs, bboxes))
            rng.shuffle(pairs)
            per_img = 0
            for ins, bb in pairs:
                if per_img >= 3 or got_desk >= 5000:
                    break
                if (
                    not isinstance(ins, str)
                    or not isinstance(bb, (list, tuple))
                    or len(bb) != 4
                ):
                    continue
                bb_f = [float(x) for x in bb]
                if not valid_box(bb_f, max_area=0.18, max_aspect=16.0):
                    continue
                ph = clean_phrase(ins)
                if len(ph) < 4:
                    continue
                q = f"Locate {ph}."
                if not filt.is_text_clean(q):
                    stats["blocked_text_overlap"] += 1
                    continue
                new_rows.append(
                    (
                        rsha,
                        make_box_row(
                            rid=f"v11_showui_desk_{got_desk:05d}",
                            source="v11_ui_showui_desktop",
                            img_path=ipath,
                            question=q,
                            box_xyxy=bb_f,
                            budget=560,
                        ),
                    )
                )
                got_desk += 1
                per_img += 1
                stats["added_showui_desktop"] += 1
    except Exception as e:
        print(f"  WARN ShowUI-desktop stopped early: {e}", flush=True)
    print(f"  Added {stats['added_showui_desktop']} ShowUI-desktop rows.", flush=True)

    # ------------------------------------------------------------------
    # 2. Stream `showlab/ShowUI-web` (tight interactive Buttons/Icons/Links!)
    # ------------------------------------------------------------------
    print(
        "Streaming showlab/ShowUI-web (target: 3,000 tight web widgets)...", flush=True
    )
    try:
        ds_web = load_dataset("showlab/ShowUI-web", split="train", streaming=True)
        got_web = 0
        for row in ds_web:
            if got_web >= 3000:
                break
            img = row.get("image")
            if img is None:
                continue
            instrs = row.get("instruction") or []
            bboxes = row.get("bbox") or []
            types = row.get("type") or []
            if not (isinstance(instrs, list) and isinstance(bboxes, list)):
                continue
            if not isinstance(types, list) or len(types) != len(instrs):
                types = ["element"] * len(instrs)
            # Filter strictly to tight interactive widgets with non-duplicate instructions on the same page
            cnt_ins = Counter(clean_phrase(str(x)).lower() for x in instrs)
            cands = []
            for ins, bb, tp in zip(instrs, bboxes, types):
                tp_l = str(tp or "").strip().lower()
                if tp_l not in TIGHT_WEB_TYPES:
                    continue
                ph = clean_phrase(str(ins))
                if len(ph) < 3 or cnt_ins[ph.lower()] != 1:
                    continue
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    bb_f = [float(x) for x in bb]
                    if valid_box(bb_f, max_area=0.06, max_aspect=14.0):
                        cands.append((ph, bb_f, tp_l))
            if not cands:
                continue
            rsha = compute_rgb_sha256(img)
            if rsha not in seen_img_clean:
                ok_img, reason = filt.check_image(img=img)
                if not ok_img:
                    stats[f"blocked_web_{reason.split(':')[0]}"] += 1
                    seen_img_clean[rsha] = (False, Path())
                    continue
                ipath = IMG_DIR / "showui_web" / f"web_{rsha[:16]}.jpg"
                save_resized_jpg(img, ipath, max_side=1600, quality=94)
                seen_img_clean[rsha] = (True, ipath)
            ok_flag, ipath = seen_img_clean[rsha]
            if not ok_flag:
                continue
            rng.shuffle(cands)
            for ph, bb_f, tp_l in cands[:2]:
                if got_web >= 3000:
                    break
                q = f"Locate the '{ph}' {tp_l}."
                if not filt.is_text_clean(q):
                    continue
                new_rows.append(
                    (
                        rsha,
                        make_box_row(
                            rid=f"v11_showui_web_{got_web:05d}",
                            source="v11_ui_showui_web",
                            img_path=ipath,
                            question=q,
                            box_xyxy=bb_f,
                            budget=560,
                        ),
                    )
                )
                got_web += 1
                stats["added_showui_web"] += 1
    except Exception as e:
        print(f"  WARN ShowUI-web stopped early: {e}", flush=True)
    print(f"  Added {stats['added_showui_web']} ShowUI-web rows.", flush=True)

    # ------------------------------------------------------------------
    # 3. Stream `ds4sd/DocLayNet-v1.1` (OCR-anchored unique document regions!)
    # ------------------------------------------------------------------
    print(
        "Streaming ds4sd/DocLayNet-v1.1 (target: 2,500 OCR-anchored doc regions)...",
        flush=True,
    )
    try:
        ds_doc = load_dataset("ds4sd/DocLayNet-v1.1", split="train", streaming=True)
        got_doc = 0
        for row in ds_doc:
            if got_doc >= 2500:
                break
            img = row.get("image")
            bboxes = row.get("bboxes") or []
            cat_ids = row.get("category_id") or []
            pdf_cells = row.get("pdf_cells") or []
            if img is None or not bboxes or not pdf_cells:
                continue
            iw, ih = img.size
            if iw < 100 or ih < 100:
                continue
            # Build OCR-anchored regions by matching pdf_cells inside each bbox
            meta = row.get("metadata") or {}
            pw = float(meta.get("coco_width") or iw)
            ph_img = float(meta.get("coco_height") or ih)
            doc_cands = []
            for bb, cid in zip(bboxes, cat_ids):
                cname = DOCLAYNET_CATS.get(int(cid))
                if cname not in (
                    "caption",
                    "footnote",
                    "section header",
                    "document title",
                    "table",
                    "page header",
                    "page footer",
                ):
                    continue
                if len(bb) != 4:
                    continue
                # DocLayNet bbox is [x, y, w, h] in coco coords
                bx1, by1, bw, bh = [float(v) for v in bb]
                if bw <= 4 or bh <= 4:
                    continue
                nx1, ny1, nx2, ny2 = (
                    bx1 / pw,
                    by1 / ph_img,
                    (bx1 + bw) / pw,
                    (by1 + bh) / ph_img,
                )
                if not valid_box([nx1, ny1, nx2, ny2], max_area=0.45, max_aspect=18.0):
                    continue
                # Collect text snippets whose center falls inside [bx1..bx1+bw, by1..by1+bh]
                texts = []
                for cell in pdf_cells:
                    cb = cell.get("bbox")
                    ct = (cell.get("text") or "").strip()
                    if not cb or len(cb) != 4 or not ct:
                        continue
                    cx = float(cb[0]) + 0.5 * float(cb[2])
                    cy = float(cb[1]) + 0.5 * float(cb[3])
                    if bx1 - 4 <= cx <= bx1 + bw + 4 and by1 - 4 <= cy <= by1 + bh + 4:
                        texts.append(ct)
                snippet = clean_phrase(" ".join(texts))
                if len(snippet) < 6:
                    continue
                if len(snippet) > 65:
                    snippet = snippet[:65].rsplit(" ", 1)[0].strip()
                if len(snippet) < 6:
                    continue
                doc_cands.append((cname, snippet, [nx1, ny1, nx2, ny2]))
            if not doc_cands:
                continue
            # Ensure snippet uniqueness within page
            snip_cnt = Counter(c[1].lower() for c in doc_cands)
            doc_cands = [c for c in doc_cands if snip_cnt[c[1].lower()] == 1]
            if not doc_cands:
                continue
            rsha = compute_rgb_sha256(img)
            if rsha not in seen_img_clean:
                ok_img, reason = filt.check_image(img=img)
                if not ok_img:
                    stats[f"blocked_doc_{reason.split(':')[0]}"] += 1
                    seen_img_clean[rsha] = (False, Path())
                    continue
                ipath = IMG_DIR / "doclaynet_ocr" / f"doc_{rsha[:16]}.jpg"
                save_resized_jpg(img, ipath, max_side=1600, quality=94)
                seen_img_clean[rsha] = (True, ipath)
            ok_flag, ipath = seen_img_clean[rsha]
            if not ok_flag:
                continue
            rng.shuffle(doc_cands)
            for cname, snip, nbox in doc_cands[:2]:
                if got_doc >= 2500:
                    break
                if cname == "table":
                    q = f"Locate the table containing '{snip}'."
                else:
                    q = f"Locate the {cname} '{snip}'."
                if not filt.is_text_clean(q):
                    continue
                new_rows.append(
                    (
                        rsha,
                        make_box_row(
                            rid=f"v11_doclaynet_ocr_{got_doc:05d}",
                            source="v11_doc_doclaynet_ocr",
                            img_path=ipath,
                            question=q,
                            box_xyxy=nbox,
                            budget=560,
                        ),
                    )
                )
                got_doc += 1
                stats["added_doclaynet_ocr"] += 1
    except Exception as e:
        print(f"  WARN DocLayNet-v1.1 stopped early: {e}", flush=True)
    print(f"  Added {stats['added_doclaynet_ocr']} DocLayNet OCR rows.", flush=True)

    # Split newly added images strictly by rsha (94% train / 6% val)
    new_rshas = sorted({h for h, _ in new_rows})
    rng.shuffle(new_rshas)
    val_rshas = set(new_rshas[: max(1, int(len(new_rshas) * 0.06))])

    v11_train = list(kept_train)
    v11_val = list(v10_val_raw)
    for h, r in new_rows:
        if r["image_path"] in val_img_paths or h in val_rshas:
            v11_val.append(r)
        else:
            v11_train.append(r)

    rng.shuffle(v11_train)
    (V11_DIR / "train_v11_box.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v11_train) + "\n",
        encoding="utf-8",
    )
    (V11_DIR / "val_v11_box.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v11_val) + "\n",
        encoding="utf-8",
    )

    audit = {
        "train_total": len(v11_train),
        "val_total": len(v11_val),
        "stats": dict(stats),
        "train_by_source": dict(Counter(r["source"] for r in v11_train).most_common()),
        "val_by_source": dict(Counter(r["source"] for r in v11_val).most_common()),
        "train_val_image_overlap": len(
            {r["image_path"] for r in v11_train} & {r["image_path"] for r in v11_val}
        ),
    }
    (V11_DIR / "v11_box_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)
    assert audit["train_val_image_overlap"] == 0, "Train/val image overlap detected!"


if __name__ == "__main__":
    main()
