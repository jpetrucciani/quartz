#!/usr/bin/env python3
"""Build Quartz v5 Zero-Contamination Multimodal Grounding + Hard Reasoning + System-2 CoT Dataset.

Outputs in `data/quartz_v5/`:
  - `train_v5_box.jsonl`   & `val_v5_box.jsonl`   (Real UI + Real Doc + Real Photo/Small/Ref, vision_token_budget=560)
  - `train_v5_text.jsonl`  & `val_v5_text.jsonl`  (Python-verified hard + v4 distill + public hard + balanced replay)
  - `train_v5_s2_cot.jsonl`                       (Verified concise System-2 CoT traces ending in `FINAL: <label>`)
  - `dataset_v5_audit.json`                       (Standalone proof of 0 text 12-gram, 0 COCO ID, 0 SHA-256, 0 dHash<=6 overlaps)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
V3_DIR = QUARTZ_ROOT / "data" / "quartz_v3"
V4_DIR = QUARTZ_ROOT / "data" / "quartz_v4"
V5_DIR = QUARTZ_ROOT / "data" / "quartz_v5"
MEDIA_DIR = V5_DIR / "media"

sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
from audit_v5_contamination import (  # noqa: E402
    JevBenchContaminationFilter,
    audit_directory,
    compute_rgb_sha256,
    extract_example_text,
)
from build_v5_verified_hard_text import (  # noqa: E402
    generate_verified_hard_text,
    make_decision_example,
    make_s2_cot_record,
)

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

CORD_FIELD_PROMPTS = {
    "total.total_price": [
        "Locate the total amount on the receipt.",
        "Find the grand total price on the receipt.",
    ],
    "sub_total.subtotal_price": [
        "Locate the subtotal amount on the receipt.",
        "Find the subtotal on the receipt.",
    ],
    "sub_total.tax_price": [
        "Locate the tax amount on the receipt.",
        "Find the tax line on the receipt.",
    ],
    "total.cashprice": [
        "Locate the cash tendered amount on the receipt.",
        "Find the cash payment amount on the receipt.",
    ],
    "total.changeprice": [
        "Locate the change amount on the receipt.",
        "Find the change due on the receipt.",
    ],
    "total.creditcardprice": [
        "Locate the card payment amount on the receipt.",
        "Find the credit card total on the receipt.",
    ],
    "sub_total.service_price": [
        "Locate the service charge on the receipt.",
        "Find the service fee amount on the receipt.",
    ],
    "sub_total.discount_price": [
        "Locate the discount amount on the receipt.",
        "Find the discount on the receipt.",
    ],
    "total.total_etc": [
        "Locate the summary total field on the receipt.",
    ],
    "total.menuqty_cnt": [
        "Locate the total item count on the receipt.",
    ],
}

COCO_CATEGORIES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def make_box_example(
    *,
    ex_id: str,
    source: str,
    image_path: str,
    question: str,
    box_norm: list[float],
    vision_token_budget: int = 560,
) -> dict[str, Any]:
    return {
        "id": ex_id,
        "source": source,
        "text": None,
        "image_path": image_path,
        "audio_path": None,
        "video_path": None,
        "video_frames": [],
        "video_fps": 1.0,
        "video_max_frames": 8,
        "video_token_budget": 70,
        "video_extract_audio": True,
        "audio_duration_sec": None,
        "video_duration_sec": None,
        "vision_token_budget": vision_token_budget,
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
        "box_targets": {"target_box": [round(float(c), 5) for c in box_norm]},
        "box_present": {"target_box": True},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {},
        "is_conflict": False,
        "group_id": None,
        "is_hard": True,
    }


def valid_norm_box(
    x1: float, y1: float, x2: float, y2: float, min_side: float = 0.005
) -> list[float] | None:
    x1 = max(0.0, min(1.0, float(x1)))
    y1 = max(0.0, min(1.0, float(y1)))
    x2 = max(0.0, min(1.0, float(x2)))
    y2 = max(0.0, min(1.0, float(y2)))
    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    if (x2 - x1) > 0.995 and (y2 - y1) > 0.995:
        return None
    return [x1, y1, x2, y2]


def save_pil_rgb(
    img: Image.Image, out_path: Path, max_side: int = 1280, quality: int = 92
) -> Path:
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    rgb.save(out_path, format="JPEG", quality=quality, optimize=True)
    return out_path


def clean_phrase(s: str, max_len: int = 90) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip()).strip("\"'`")
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0].strip()
    return s


def format_box_prompt(elem: str, kind: str, rng: random.Random) -> str:
    elem = clean_phrase(elem)
    if kind == "ui":
        templates = [
            f"Locate {elem} in the screenshot.",
            f"Find {elem} in the image.",
            f"Locate the UI element: {elem}.",
            f"Find the {elem} control on screen.",
            f"{elem}",
        ]
    elif kind == "doc":
        templates = [
            f"Locate {elem} in the document.",
            f"Find {elem} in the image.",
            f"Locate {elem} on the page.",
        ]
    else:
        templates = [
            f"Locate {elem} in the image.",
            f"Find {elem} in the photo.",
            f"{elem}",
        ]
    return rng.choice(templates)


# ===========================================================================
# PILLAR 1: REAL-WORLD UI SCREENSHOT GROUNDING (~5,200 boxes)
# ===========================================================================


def build_ui_boxes(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    target_waveui: int = 4200,
    target_screenspot: int = 1000,
    target_proc_replay: int = 300,
) -> list[dict[str, Any]]:
    ui_dir = MEDIA_DIR / "ui"
    ui_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    seen_img_count: Counter[str] = Counter()
    seen_img_clean: dict[str, bool] = {}

    # 1A. agentsea/wave-ui-25k (real web/desktop/mobile screenshots)
    print("[UI] Streaming agentsea/wave-ui-25k ...")
    n_wave = 0
    n_rej = 0
    try:
        ds = load_dataset("agentsea/wave-ui-25k", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if n_wave >= target_waveui:
                break
            img = row.get("image")
            bbox = row.get("bbox")
            if img is None or not bbox or len(bbox) != 4:
                continue
            w_img, h_img = img.size
            res = row.get("resolution") or [w_img, h_img]
            rw = float(res[0]) if res and res[0] else float(w_img)
            rh = float(res[1]) if res and res[1] else float(h_img)
            if rw <= 0 or rh <= 0:
                continue
            # Check if bbox is in pixels or already normalized
            bx1, by1, bx2, by2 = [float(c) for c in bbox]
            if max(bx1, by1, bx2, by2) > 1.5:
                bn = valid_norm_box(
                    bx1 / rw, by1 / rh, bx2 / rw, by2 / rh, min_side=0.005
                )
            else:
                bn = valid_norm_box(bx1, by1, bx2, by2, min_side=0.005)
            if bn is None:
                continue

            # Build clear, natural UI element description
            name = clean_phrase(str(row.get("name") or ""), 65)
            ocr = clean_phrase(str(row.get("OCR") or ""), 45)
            desc = clean_phrase(str(row.get("description") or ""), 75)
            purpose = clean_phrase(str(row.get("purpose") or ""), 75)
            ui_type = clean_phrase(str(row.get("type") or ""), 25)

            cand_elems = []
            if (
                name
                and len(name) >= 3
                and name.lower() not in ("button", "link", "icon", "text", "image")
            ):
                cand_elems.append(
                    f"the {name}" if not name.lower().startswith("the ") else name
                )
            if ocr and len(ocr) >= 2 and ui_type:
                cand_elems.append(f"the {ui_type} labeled '{ocr}'")
            elif ocr and len(ocr) >= 2:
                cand_elems.append(f"the element labeled '{ocr}'")
            if desc and len(desc) >= 6:
                cand_elems.append(desc)
            if purpose and len(purpose) >= 8:
                cand_elems.append(f"the control to {purpose}")
            if not cand_elems:
                continue
            elem = rng.choice(cand_elems)
            question = format_box_prompt(elem, "ui", rng)
            if not filt.is_text_clean(question):
                continue

            img_hash = compute_rgb_sha256(img)[:16]
            # Cap at 3 elements per unique screenshot for strong visual diversity
            if seen_img_count[img_hash] >= 3:
                continue
            if img_hash not in seen_img_clean:
                ok, _ = filt.check_image(img=img)
                seen_img_clean[img_hash] = ok
            if not seen_img_clean[img_hash]:
                n_rej += 1
                continue

            out_path = ui_dir / f"waveui_{img_hash}.jpg"
            save_pil_rgb(img, out_path, max_side=1280, quality=92)
            seen_img_count[img_hash] += 1
            n_wave += 1
            results.append(
                make_box_example(
                    ex_id=f"v5_ui_wave_{n_wave:05d}",
                    source="v5_ui_waveui",
                    image_path=str(out_path),
                    question=question,
                    box_norm=bn,
                    vision_token_budget=560,
                )
            )
            if n_wave % 1000 == 0:
                print(
                    f"  [wave-ui] collected {n_wave}/{target_waveui} (unique imgs={len(seen_img_count)}, rej={n_rej})"
                )
    except Exception as e:
        print(f"[UI] wave-ui-25k stopped early: {e}")
    print(f"[UI] wave-ui-25k done: {n_wave} boxes (rej={n_rej})")

    # 1B. rootsautomation/ScreenSpot (real desktop/web/mobile icons & text)
    print("[UI] Streaming rootsautomation/ScreenSpot ...")
    n_ss = 0
    n_ss_rej = 0
    try:
        ds = load_dataset("rootsautomation/ScreenSpot", split="test", streaming=True)
        for idx, row in enumerate(ds):
            if n_ss >= target_screenspot:
                break
            img = row.get("image")
            bbox = row.get("bbox")
            instr = clean_phrase(str(row.get("instruction") or ""), 80)
            if img is None or not bbox or len(bbox) != 4 or len(instr) < 2:
                continue
            bx1, by1, bx2, by2 = [float(c) for c in bbox]
            if max(bx1, by1, bx2, by2) > 1.5:
                w_img, h_img = img.size
                bn = valid_norm_box(
                    bx1 / w_img, by1 / h_img, bx2 / w_img, by2 / h_img, min_side=0.005
                )
            else:
                bn = valid_norm_box(bx1, by1, bx2, by2, min_side=0.005)
            if bn is None:
                continue

            question = format_box_prompt(instr, "ui", rng)
            if not filt.is_text_clean(question):
                continue

            img_hash = compute_rgb_sha256(img)[:16]
            if img_hash not in seen_img_clean:
                ok, _ = filt.check_image(img=img)
                seen_img_clean[img_hash] = ok
            if not seen_img_clean[img_hash]:
                n_ss_rej += 1
                continue

            out_path = ui_dir / f"ss_{img_hash}.jpg"
            save_pil_rgb(img, out_path, max_side=1280, quality=92)
            n_ss += 1
            results.append(
                make_box_example(
                    ex_id=f"v5_ui_ss_{n_ss:05d}",
                    source="v5_ui_screenspot",
                    image_path=str(out_path),
                    question=question,
                    box_norm=bn,
                    vision_token_budget=560,
                )
            )
    except Exception as e:
        print(f"[UI] ScreenSpot stopped early: {e}")
    print(f"[UI] ScreenSpot done: {n_ss} boxes (rej={n_ss_rej})")

    # 1C. Small clean procedural dashboard/chart UI replay from v3 (covers clean chart/dashboard semantics)
    if target_proc_replay > 0 and (V3_DIR / "train_v3.jsonl").exists():
        proc_cands = []
        for line in (
            (V3_DIR / "train_v3.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                r.get("source") == "v3_proc_ui_box"
                and r.get("image_path")
                and Path(r["image_path"]).exists()
            ):
                proc_cands.append(r)
        rng.shuffle(proc_cands)
        n_pr = 0
        for r in proc_cands:
            if n_pr >= target_proc_replay:
                break
            ok, _ = filt.check_image(file_path=Path(r["image_path"]))
            if not ok or not filt.is_text_clean(extract_example_text(r)):
                continue
            r["vision_token_budget"] = 560
            r["source"] = "v5_ui_proc_replay"
            results.append(r)
            n_pr += 1
        print(f"[UI] v3_proc_ui_box replay: {n_pr} boxes")

    return results


# ===========================================================================
# PILLAR 2: REAL-WORLD SCANNED DOCUMENT & LAYOUT GROUNDING (~5,200 boxes)
# ===========================================================================


def build_doc_boxes(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    target_doclaynet: int = 2800,
    target_cord: int = 1400,
    target_funsd: int = 1000,
    target_proc_replay: int = 300,
) -> list[dict[str, Any]]:
    doc_dir = MEDIA_DIR / "doc"
    doc_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    seen_img_clean: dict[str, bool] = {}

    # 2A. docling-project/DocLayNet-v1.1 (real PDF pages across financial, legal, scientific, patents)
    print("[DOC] Streaming docling-project/DocLayNet-v1.1 ...")
    n_dl = 0
    cat_counts: Counter[int] = Counter()
    max_per_cat = {
        9: 550,  # Table
        8: 450,  # Section-header
        11: 320,  # Title
        7: 350,  # Picture / Figure
        1: 280,  # Caption
        6: 260,  # Page-header
        5: 260,  # Page-footer
        2: 180,  # Footnote
        3: 180,  # Formula
        4: 200,  # List-item
        10: 150,  # Text paragraph (capped so structured layout dominates!)
    }
    try:
        ds = load_dataset(
            "docling-project/DocLayNet-v1.1", split="train", streaming=True
        )
        for idx, row in enumerate(ds):
            if n_dl >= target_doclaynet:
                break
            img = row.get("image")
            bboxes = row.get("bboxes") or []
            cat_ids = row.get("category_id") or []
            pdf_cells = row.get("pdf_cells") or []
            if img is None or not bboxes or len(bboxes) != len(cat_ids):
                continue
            w_img, h_img = img.size
            meta = row.get("metadata") or {}
            cw = float(meta.get("coco_width") or w_img)
            ch = float(meta.get("coco_height") or h_img)

            # Count categories on this page so category-only prompts are ONLY emitted when unique!
            page_cat_freq = Counter(int(c) for c in cat_ids)

            page_candidates = []
            for j, (bb, cid) in enumerate(zip(bboxes, cat_ids)):
                cid = int(cid)
                if cid not in DOCLAYNET_CATS or cat_counts[cid] >= max_per_cat.get(
                    cid, 250
                ):
                    continue
                x, y, bw, bh = [float(v) for v in bb]
                bn = valid_norm_box(
                    x / cw, y / ch, (x + bw) / cw, (y + bh) / ch, min_side=0.008
                )
                if bn is None:
                    continue
                cat_name = DOCLAYNET_CATS[cid]
                # Extract cell text if available
                cell_txt = ""
                if j < len(pdf_cells) and isinstance(pdf_cells[j], list):
                    cell_txt = clean_phrase(
                        " ".join(str(c.get("text") or "") for c in pdf_cells[j]), 55
                    )

                prompt = None
                if page_cat_freq[cid] == 1 and (
                    cid in (9, 7, 11, 5, 6, 3) or rng.random() < 0.5
                ):
                    prompt = format_box_prompt(f"the {cat_name}", "doc", rng)
                elif (
                    cell_txt
                    and 4 <= len(cell_txt) <= 55
                    and cid in (8, 11, 1, 5, 6, 2, 4)
                ):
                    prompt = format_box_prompt(
                        f"the {cat_name} '{cell_txt}'", "doc", rng
                    )
                elif page_cat_freq[cid] >= 2 and cid in (9, 7, 8, 1, 3):
                    # Check if uniquely topmost or bottommost of this category on the page
                    same_ys = [
                        (bboxes[k][1] / ch, k)
                        for k, c2 in enumerate(cat_ids)
                        if int(c2) == cid
                    ]
                    same_ys.sort()
                    if same_ys[0][1] == j and (same_ys[1][0] - same_ys[0][0]) >= 0.08:
                        prompt = format_box_prompt(
                            f"the topmost {cat_name}", "doc", rng
                        )
                    elif (
                        same_ys[-1][1] == j
                        and (same_ys[-1][0] - same_ys[-2][0]) >= 0.08
                    ):
                        prompt = format_box_prompt(
                            f"the bottommost {cat_name}", "doc", rng
                        )
                if prompt and filt.is_text_clean(prompt):
                    page_candidates.append((cid, bn, prompt))

            if not page_candidates:
                continue
            rng.shuffle(page_candidates)
            # Pick up to 2 boxes per PDF page for huge page diversity (~1,500+ unique real PDFs!)
            chosen = page_candidates[:2]
            img_hash = compute_rgb_sha256(img)[:16]
            if img_hash not in seen_img_clean:
                ok, _ = filt.check_image(img=img)
                seen_img_clean[img_hash] = ok
            if not seen_img_clean[img_hash]:
                continue

            out_path = doc_dir / f"doclaynet_{img_hash}.jpg"
            save_pil_rgb(img, out_path, max_side=1280, quality=90)
            for cid, bn, prompt in chosen:
                if n_dl >= target_doclaynet:
                    break
                n_dl += 1
                cat_counts[cid] += 1
                results.append(
                    make_box_example(
                        ex_id=f"v5_doc_dl_{n_dl:05d}",
                        source="v5_doc_doclaynet",
                        image_path=str(out_path),
                        question=prompt,
                        box_norm=bn,
                        vision_token_budget=560,
                    )
                )
            if n_dl % 700 == 0:
                print(f"  [DocLayNet] collected {n_dl}/{target_doclaynet}")
    except Exception as e:
        print(f"[DOC] DocLayNet stopped early: {e}")
    print(f"[DOC] DocLayNet done: {n_dl} boxes, cats={dict(cat_counts)}")

    # 2B. naver-clova-ix/cord-v2 (real receipts: totals, subtotals, tax, menu items)
    print("[DOC] Streaming naver-clova-ix/cord-v2 ...")
    n_cord = 0
    for split in ("train", "validation", "test"):
        if n_cord >= target_cord:
            break
        try:
            ds = load_dataset("naver-clova-ix/cord-v2", split=split, streaming=True)
            for idx, row in enumerate(ds):
                if n_cord >= target_cord:
                    break
                img = row.get("image")
                gt_str = row.get("ground_truth")
                if img is None or not gt_str:
                    continue
                gt = json.loads(gt_str)
                w_img, h_img = img.size
                vlines = gt.get("valid_line") or []
                cat_freq = Counter(vl.get("category") for vl in vlines)

                cands = []
                for vl in vlines:
                    cat = str(vl.get("category") or "")
                    words = vl.get("words") or []
                    if not words:
                        continue
                    xs, ys, txts = [], [], []
                    for wd in words:
                        q = wd.get("quad") or {}
                        for k in ("x1", "x2", "x3", "x4"):
                            if k in q:
                                xs.append(float(q[k]))
                        for k in ("y1", "y2", "y3", "y4"):
                            if k in q:
                                ys.append(float(q[k]))
                        if wd.get("text"):
                            txts.append(str(wd["text"]))
                    if not xs or not ys:
                        continue
                    bn = valid_norm_box(
                        min(xs) / w_img,
                        min(ys) / h_img,
                        max(xs) / w_img,
                        max(ys) / h_img,
                        min_side=0.008,
                    )
                    if bn is None:
                        continue
                    line_txt = clean_phrase(" ".join(txts), 45)
                    prompt = None
                    if cat in CORD_FIELD_PROMPTS and cat_freq[cat] == 1:
                        prompt = rng.choice(CORD_FIELD_PROMPTS[cat])
                    elif cat == "menu.nm" and 3 <= len(line_txt) <= 40:
                        prompt = (
                            f"Locate the receipt line item '{line_txt}' in the image."
                        )
                    elif (
                        cat == "menu.price"
                        and 2 <= len(line_txt) <= 20
                        and cat_freq[cat] <= 4
                    ):
                        prompt = f"Locate the price '{line_txt}' on the receipt."
                    if prompt and filt.is_text_clean(prompt):
                        cands.append((bn, prompt))

                if not cands:
                    continue
                rng.shuffle(cands)
                img_hash = compute_rgb_sha256(img)[:16]
                if img_hash not in seen_img_clean:
                    ok, _ = filt.check_image(img=img)
                    seen_img_clean[img_hash] = ok
                if not seen_img_clean[img_hash]:
                    continue

                out_path = doc_dir / f"cord_{img_hash}.jpg"
                save_pil_rgb(img, out_path, max_side=1280, quality=90)
                for bn, prompt in cands[:2]:
                    if n_cord >= target_cord:
                        break
                    n_cord += 1
                    results.append(
                        make_box_example(
                            ex_id=f"v5_doc_cord_{n_cord:05d}",
                            source="v5_doc_cord",
                            image_path=str(out_path),
                            question=prompt,
                            box_norm=bn,
                            vision_token_budget=560,
                        )
                    )
        except Exception as e:
            print(f"[DOC] cord-v2 ({split}) note: {e}")
    print(f"[DOC] cord-v2 done: {n_cord} boxes")

    # 2C. nielsr/funsd (real scanned forms: headers, questions, answers)
    print("[DOC] Streaming nielsr/funsd ...")
    n_funsd = 0
    tag_names = [
        "O",
        "B-HEADER",
        "I-HEADER",
        "B-QUESTION",
        "I-QUESTION",
        "B-ANSWER",
        "I-ANSWER",
    ]
    for split in ("train", "test"):
        if n_funsd >= target_funsd:
            break
        try:
            ds = load_dataset("nielsr/funsd", split=split, streaming=True)
            for idx, row in enumerate(ds):
                if n_funsd >= target_funsd:
                    break
                img = row.get("image")
                words = row.get("words") or []
                bboxes = row.get("bboxes") or []
                tags = row.get("ner_tags") or []
                if img is None or not words:
                    continue

                # Group BIO entities
                entities: list[tuple[str, list[str], list[list[int]]]] = []
                cur_type = None
                cur_w: list[str] = []
                cur_b: list[list[int]] = []
                for w, b, t in zip(words, bboxes, tags):
                    tname = tag_names[int(t)] if int(t) < len(tag_names) else "O"
                    if tname.startswith("B-"):
                        if cur_type and cur_w:
                            entities.append((cur_type, cur_w, cur_b))
                        cur_type = tname[2:]
                        cur_w = [str(w)]
                        cur_b = [b]
                    elif tname.startswith("I-") and cur_type == tname[2:]:
                        cur_w.append(str(w))
                        cur_b.append(b)
                    else:
                        if cur_type and cur_w:
                            entities.append((cur_type, cur_w, cur_b))
                        cur_type = None
                        cur_w, cur_b = [], []
                if cur_type and cur_w:
                    entities.append((cur_type, cur_w, cur_b))

                # Build unique entity prompts (skip duplicates on same page)
                txt_freq = Counter(
                    clean_phrase(" ".join(ws), 50).lower() for _, ws, _ in entities
                )
                cands = []
                for etype, ws, bs in entities:
                    etxt = clean_phrase(" ".join(ws), 50)
                    if len(etxt) < 3 or txt_freq[etxt.lower()] > 1:
                        continue
                    x1 = min(b[0] for b in bs) / 1000.0
                    y1 = min(b[1] for b in bs) / 1000.0
                    x2 = max(b[2] for b in bs) / 1000.0
                    y2 = max(b[3] for b in bs) / 1000.0
                    bn = valid_norm_box(x1, y1, x2, y2, min_side=0.008)
                    if bn is None:
                        continue
                    if etype == "HEADER":
                        prompt = (
                            f"Locate the form header '{etxt}' in the scanned document."
                        )
                    elif etype == "QUESTION":
                        prompt = f"Locate the field label '{etxt}' on the form."
                    else:
                        prompt = f"Locate the filled-in entry '{etxt}' on the form."
                    if filt.is_text_clean(prompt):
                        cands.append((bn, prompt))

                if not cands:
                    continue
                rng.shuffle(cands)
                img_hash = compute_rgb_sha256(img)[:16]
                if img_hash not in seen_img_clean:
                    ok, _ = filt.check_image(img=img)
                    seen_img_clean[img_hash] = ok
                if not seen_img_clean[img_hash]:
                    continue

                out_path = doc_dir / f"funsd_{img_hash}.jpg"
                save_pil_rgb(img, out_path, max_side=1280, quality=90)
                for bn, prompt in cands[:6]:
                    if n_funsd >= target_funsd:
                        break
                    n_funsd += 1
                    results.append(
                        make_box_example(
                            ex_id=f"v5_doc_funsd_{n_funsd:05d}",
                            source="v5_doc_funsd",
                            image_path=str(out_path),
                            question=prompt,
                            box_norm=bn,
                            vision_token_budget=560,
                        )
                    )
        except Exception as e:
            print(f"[DOC] funsd ({split}) note: {e}")
    print(f"[DOC] funsd done: {n_funsd} boxes")

    # 2D. Small clean procedural business doc replay from v3 (signatures, stamps, invoices, labels)
    if target_proc_replay > 0 and (V3_DIR / "train_v3.jsonl").exists():
        proc_cands = []
        for line in (
            (V3_DIR / "train_v3.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                r.get("source") == "v3_proc_doc_box"
                and r.get("image_path")
                and Path(r["image_path"]).exists()
            ):
                proc_cands.append(r)
        rng.shuffle(proc_cands)
        n_pr = 0
        for r in proc_cands:
            if n_pr >= target_proc_replay:
                break
            ok, _ = filt.check_image(file_path=Path(r["image_path"]))
            if not ok or not filt.is_text_clean(extract_example_text(r)):
                continue
            r["vision_token_budget"] = 560
            r["source"] = "v5_doc_proc_replay"
            results.append(r)
            n_pr += 1
        print(f"[DOC] v3_proc_doc_box replay: {n_pr} boxes")

    return results


# ===========================================================================
# PILLAR 3: REAL-WORLD PHOTO / SMALL-OBJECT / REFERRING GROUNDING (~8,200 boxes)
# ===========================================================================


def parse_refcoco_image_id(file_name: str) -> int | None:
    m = re.search(r"COCO_[a-z0-9]+_0*(\d+)_", file_name or "")
    if m:
        return int(m.group(1))
    m2 = re.search(r"000000(\d+)", file_name or "")
    if m2:
        return int(m2.group(1))
    return None


def build_photo_boxes(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    target_refcocog: int = 1200,
    target_refcocoplus: int = 800,
    target_coco_small: int = 850,
    target_coco_spatial: int = 750,
) -> list[dict[str, Any]]:
    photo_dir = MEDIA_DIR / "photo"
    photo_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 3A. Keep all verified zero-contamination COCO/RefCOCO boxes from v3 (strictly re-verified!)
    print("[PHOTO] Re-verifying v3 coco_box + refcoco_box ...")
    img_cache: dict[str, bool] = {}
    n_v3_keep = 0
    n_v3_rej = 0
    if (V3_DIR / "train_v3.jsonl").exists():
        for line in (
            (V3_DIR / "train_v3.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") not in ("coco_box", "refcoco_box"):
                continue
            ip = Path(r["image_path"])
            if not ip.exists():
                continue
            key = str(ip.resolve())
            if key not in img_cache:
                ok, _ = filt.check_image(
                    file_path=ip, extra_id_strings=[str(r.get("id") or ""), ip.name]
                )
                img_cache[key] = ok
            if not img_cache[key] or not filt.is_text_clean(extract_example_text(r)):
                n_v3_rej += 1
                continue
            # Also double-check row id specifically
            ok_id, _ = filt.check_image(extra_id_strings=[str(r.get("id") or "")])
            if not ok_id:
                n_v3_rej += 1
                continue
            r["vision_token_budget"] = 560
            results.append(r)
            n_v3_keep += 1
    print(f"[PHOTO] v3 verified keep={n_v3_keep}, rejected={n_v3_rej}")

    seen_coco_clean: dict[int, bool] = {}

    # 3B. lmms-lab/RefCOCOg + lmms-lab/RefCOCOplus (rich descriptive referring expressions!)
    for ds_name, splits, src_tag, target_n in [
        ("lmms-lab/RefCOCOg", ("val", "test"), "v5_photo_refcocog", target_refcocog),
        (
            "lmms-lab/RefCOCOplus",
            ("val", "testA", "testB"),
            "v5_photo_refcocoplus",
            target_refcocoplus,
        ),
    ]:
        print(f"[PHOTO] Streaming {ds_name} ...")
        n_got = 0
        n_skip = 0
        img_use: Counter[int] = Counter()
        for sp in splits:
            if n_got >= target_n:
                break
            try:
                ds = load_dataset(ds_name, split=sp, streaming=True)
                for row in ds:
                    if n_got >= target_n:
                        break
                    img = row.get("image")
                    bbox = row.get("bbox")
                    ans = row.get("answer") or []
                    fname = str(row.get("file_name") or "")
                    if img is None or not bbox or len(bbox) != 4 or not ans:
                        continue
                    cid = parse_refcoco_image_id(fname)
                    if cid is not None and not filt.is_coco_id_clean(cid):
                        n_skip += 1
                        continue
                    if cid is not None and img_use[cid] >= 2:
                        continue
                    w_img, h_img = img.size
                    x, y, bw, bh = [float(v) for v in bbox]
                    bn = valid_norm_box(
                        x / w_img,
                        y / h_img,
                        (x + bw) / w_img,
                        (y + bh) / h_img,
                        min_side=0.006,
                    )
                    if bn is None:
                        continue
                    expr = clean_phrase(rng.choice(ans), 90)
                    if len(expr) < 3:
                        continue
                    question = format_box_prompt(expr, "photo", rng)
                    if not filt.is_text_clean(question):
                        continue

                    if cid is not None and cid in seen_coco_clean:
                        ok = seen_coco_clean[cid]
                    else:
                        ok, _ = filt.check_image(
                            img=img, coco_id=cid, extra_id_strings=[fname]
                        )
                        if cid is not None:
                            seen_coco_clean[cid] = ok
                    if not ok:
                        n_skip += 1
                        continue

                    ihash = compute_rgb_sha256(img)[:14]
                    out_path = photo_dir / f"ref_{cid or 0}_{ihash}.jpg"
                    save_pil_rgb(img, out_path, max_side=1024, quality=92)
                    if cid is not None:
                        img_use[cid] += 1
                    n_got += 1
                    results.append(
                        make_box_example(
                            ex_id=f"{src_tag}_{n_got:05d}",
                            source=src_tag,
                            image_path=str(out_path),
                            question=question,
                            box_norm=bn,
                            vision_token_budget=560,
                        )
                    )
            except Exception as e:
                print(f"[PHOTO] {ds_name} ({sp}) note: {e}")
        print(f"[PHOTO] {ds_name} done: {n_got} boxes (skipped={n_skip})")

    # 3C. detection-datasets/coco train2017 -> targeted SMALL objects (<0.04 area) + SPATIAL relative referring!
    print(
        "[PHOTO] Streaming detection-datasets/coco (small objects & spatial referring) ..."
    )
    n_small = 0
    n_spatial = 0
    n_coco_rej = 0
    try:
        ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if n_small >= target_coco_small and n_spatial >= target_coco_spatial:
                break
            cid = row.get("image_id")
            if cid is not None and not filt.is_coco_id_clean(cid):
                n_coco_rej += 1
                continue
            img = row.get("image")
            objs = row.get("objects") or {}
            cats = objs.get("category") or []
            bboxes = objs.get("bbox") or []
            if img is None or not cats or len(cats) != len(bboxes):
                continue
            w_img, h_img = img.size

            # Group valid normalized boxes by category
            by_cat: dict[int, list[list[float]]] = defaultdict(list)
            for c, bb in zip(cats, bboxes):
                bn = valid_norm_box(
                    bb[0] / w_img,
                    bb[1] / h_img,
                    bb[2] / w_img,
                    bb[3] / h_img,
                    min_side=0.010,
                )
                if bn is not None and 0 <= int(c) < len(COCO_CATEGORIES):
                    by_cat[int(c)].append(bn)

            cands: list[tuple[str, list[float], str]] = []
            # 1) Unique small objects (0.0004 <= area < 0.04)
            if n_small < target_coco_small:
                for c, blist in by_cat.items():
                    if len(blist) == 1:
                        b = blist[0]
                        area = (b[2] - b[0]) * (b[3] - b[1])
                        if 0.0004 <= area < 0.04:
                            cname = COCO_CATEGORIES[c]
                            q = format_box_prompt(f"the {cname}", "photo", rng)
                            cands.append(("v5_photo_coco_small", b, q))

            # 2) Clear spatial relative referring (leftmost / rightmost / topmost / bottommost)
            if n_spatial < target_coco_spatial:
                for c, blist in by_cat.items():
                    if 2 <= len(blist) <= 5:
                        cname = COCO_CATEGORIES[c]
                        # Sort by center x
                        cx_sorted = sorted(blist, key=lambda b: 0.5 * (b[0] + b[2]))
                        cy_sorted = sorted(blist, key=lambda b: 0.5 * (b[1] + b[3]))
                        # Leftmost with clear separation >= 0.07
                        if (
                            0.5 * (cx_sorted[1][0] + cx_sorted[1][2])
                            - 0.5 * (cx_sorted[0][0] + cx_sorted[0][2])
                        ) >= 0.07:
                            q = format_box_prompt(f"the leftmost {cname}", "photo", rng)
                            cands.append(("v5_photo_coco_spatial", cx_sorted[0], q))
                        # Rightmost with clear separation >= 0.07
                        if (
                            0.5 * (cx_sorted[-1][0] + cx_sorted[-1][2])
                            - 0.5 * (cx_sorted[-2][0] + cx_sorted[-2][2])
                        ) >= 0.07:
                            q = format_box_prompt(
                                f"the rightmost {cname}", "photo", rng
                            )
                            cands.append(("v5_photo_coco_spatial", cx_sorted[-1], q))
                        # Topmost with clear separation >= 0.07
                        if (
                            0.5 * (cy_sorted[1][1] + cy_sorted[1][3])
                            - 0.5 * (cy_sorted[0][1] + cy_sorted[0][3])
                        ) >= 0.07:
                            q = format_box_prompt(f"the topmost {cname}", "photo", rng)
                            cands.append(("v5_photo_coco_spatial", cy_sorted[0], q))
                        # Bottommost with clear separation >= 0.07
                        if (
                            0.5 * (cy_sorted[-1][1] + cy_sorted[-1][3])
                            - 0.5 * (cy_sorted[-2][1] + cy_sorted[-2][3])
                        ) >= 0.07:
                            q = format_box_prompt(
                                f"the bottommost {cname}", "photo", rng
                            )
                            cands.append(("v5_photo_coco_spatial", cy_sorted[-1], q))

            if not cands:
                continue
            rng.shuffle(cands)
            chosen_src, chosen_box, chosen_q = cands[0]
            if chosen_src == "v5_photo_coco_small" and n_small >= target_coco_small:
                continue
            if (
                chosen_src == "v5_photo_coco_spatial"
                and n_spatial >= target_coco_spatial
            ):
                continue
            if not filt.is_text_clean(chosen_q):
                continue

            ok, _ = filt.check_image(img=img, coco_id=cid)
            if not ok:
                n_coco_rej += 1
                continue

            ihash = compute_rgb_sha256(img)[:12]
            out_path = photo_dir / f"coco_{cid}_{ihash}.jpg"
            save_pil_rgb(img, out_path, max_side=1024, quality=92)
            if chosen_src == "v5_photo_coco_small":
                n_small += 1
                eid = f"v5_coco_sm_{n_small:05d}"
            else:
                n_spatial += 1
                eid = f"v5_coco_sp_{n_spatial:05d}"
            results.append(
                make_box_example(
                    ex_id=eid,
                    source=chosen_src,
                    image_path=str(out_path),
                    question=chosen_q,
                    box_norm=chosen_box,
                    vision_token_budget=560,
                )
            )
            if (n_small + n_spatial) % 400 == 0:
                print(
                    f"  [coco small/spatial] small={n_small}/{target_coco_small}, spatial={n_spatial}/{target_coco_spatial}"
                )
    except Exception as e:
        print(f"[PHOTO] detection-datasets/coco stopped early: {e}")
    print(f"[PHOTO] coco small={n_small}, spatial={n_spatial} (rej={n_coco_rej})")

    return results


# ===========================================================================
# PILLAR 4: HARD TEXT REASONING + PUBLIC HARD + BALANCED REPLAY + S2 CoT
# ===========================================================================


def build_public_hard_text(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pull strictly 12-gram-clean slices of ZebraLogic, FOLIO, MMLU-Pro, BBH, ContractNLI."""
    out: list[dict[str, Any]] = []
    s2_out: list[dict[str, Any]] = []

    # 4A. WildEval/ZebraLogic (mc_mode)
    print("[TEXT] Loading WildEval/ZebraLogic ...")
    n_zl = 0
    try:
        ds = load_dataset(
            "WildEval/ZebraLogic", "mc_mode", split="test", streaming=True
        )
        for i, row in enumerate(ds):
            if n_zl >= 400:
                break
            puzzle = str(row.get("puzzle") or "").strip()
            q = str(row.get("question") or "").strip()
            choices = [str(c).strip() for c in (row.get("choices") or [])]
            ans = str(row.get("answer") or "").strip()
            if (
                not puzzle
                or not q
                or len(choices) < 2
                or len(choices) > 6
                or ans not in choices
            ):
                continue
            if len(puzzle) > 2600:
                continue
            ex = make_decision_example(
                ex_id=f"v5_pub_zl_{i:05d}",
                source="v5_pub_zebralogic",
                text=puzzle,
                question=q,
                options=choices,
                answer_idx=choices.index(ans),
            )
            if filt.is_text_clean(extract_example_text(ex)):
                out.append(ex)
                n_zl += 1
    except Exception as e:
        print(f"[TEXT] ZebraLogic note: {e}")
    print(f"[TEXT] ZebraLogic: {n_zl}")

    # 4B. tasksource/folio (first-order logic)
    print("[TEXT] Loading tasksource/folio ...")
    n_fo = 0
    try:
        ds = load_dataset("tasksource/folio", split="train", streaming=True)
        opts = ["True", "False", "Uncertain"]
        for i, row in enumerate(ds):
            if n_fo >= 550:
                break
            prem = str(row.get("premises") or "").strip()
            conc = str(row.get("conclusion") or "").strip()
            lab = str(row.get("label") or "").strip()
            if not prem or not conc or lab not in opts:
                continue
            state = f"Premises:\n{prem}\n\nConclusion:\n{conc}"
            q = "Based strictly on the premises above, is the conclusion True, False, or Uncertain?"
            ex = make_decision_example(
                ex_id=f"v5_pub_folio_{i:05d}",
                source="v5_pub_folio",
                text=state,
                question=q,
                options=opts,
                answer_idx=opts.index(lab),
            )
            if filt.is_text_clean(extract_example_text(ex)):
                out.append(ex)
                n_fo += 1
    except Exception as e:
        print(f"[TEXT] FOLIO note: {e}")
    print(f"[TEXT] FOLIO: {n_fo}")

    # 4C. TIGER-Lab/MMLU-Pro (hard multi-domain reasoning + validation CoT!)
    print("[TEXT] Loading TIGER-Lab/MMLU-Pro ...")
    n_mp = 0
    n_mp_cot = 0
    target_cats = {
        "law",
        "business",
        "economics",
        "math",
        "computer science",
        "engineering",
        "philosophy",
        "psychology",
    }
    try:
        # First pull validation split which has gold human-curated CoT traces!
        ds_val = load_dataset("TIGER-Lab/MMLU-Pro", split="validation", streaming=True)
        for i, row in enumerate(ds_val):
            q_txt = str(row.get("question") or "").strip()
            opts = [str(o).strip() for o in (row.get("options") or [])]
            aidx = int(row.get("answer_index", -1))
            cot = str(row.get("cot_content") or "").strip()
            if not q_txt or aidx < 0 or aidx >= len(opts) or len(opts) < 3:
                continue
            # Trim to <= 5 options (gold + 4 distractors) for clean System-1 & S2 format
            gold_opt = opts[aidx]
            distractors = [o for k, o in enumerate(opts) if k != aidx]
            rng.shuffle(distractors)
            sub_opts = [gold_opt] + distractors[:4]
            rng.shuffle(sub_opts)
            new_idx = sub_opts.index(gold_opt)
            if cot and len(cot) > 40:
                cot_clean = re.sub(r"The answer is \([A-J]\)\.?", "", cot).strip()
                s2 = make_s2_cot_record(
                    ex_id=f"v5_mp_val_{i:04d}",
                    source="v5_pub_mmlupro_cot",
                    context=q_txt,
                    question="Select the single best answer.",
                    options=sub_opts,
                    answer_label=gold_opt,
                    cot_steps=cot_clean,
                )
                if filt.is_text_clean(extract_example_text(s2)):
                    s2_out.append(s2)
                    n_mp_cot += 1

        ds_test = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
        for i, row in enumerate(ds_test):
            if n_mp >= 500:
                break
            cat = str(row.get("category") or "").lower()
            if cat not in target_cats:
                continue
            q_txt = str(row.get("question") or "").strip()
            opts = [str(o).strip() for o in (row.get("options") or [])]
            aidx = int(row.get("answer_index", -1))
            if (
                not q_txt
                or aidx < 0
                or aidx >= len(opts)
                or len(opts) < 4
                or len(q_txt) > 1800
            ):
                continue
            gold_opt = opts[aidx]
            distractors = [o for k, o in enumerate(opts) if k != aidx]
            rng.shuffle(distractors)
            sub_opts = [gold_opt] + distractors[:4]
            rng.shuffle(sub_opts)
            ex = make_decision_example(
                ex_id=f"v5_pub_mp_{i:05d}",
                source="v5_pub_mmlupro",
                text=f"[{cat.title()} Problem]\n{q_txt}",
                question="Which option is the correct answer?",
                options=sub_opts,
                answer_idx=sub_opts.index(gold_opt),
            )
            if filt.is_text_clean(extract_example_text(ex)):
                out.append(ex)
                n_mp += 1
    except Exception as e:
        print(f"[TEXT] MMLU-Pro note: {e}")
    print(f"[TEXT] MMLU-Pro: {n_mp} (+ {n_mp_cot} gold CoT)")

    # 4D. lukaemon/bbh (date understanding, temporal sequences, logical deduction, shuffled objects, causal, fallacies)
    print("[TEXT] Loading lukaemon/bbh ...")
    bbh_tasks = [
        ("date_understanding", 60),
        ("temporal_sequences", 60),
        ("logical_deduction_five_objects", 60),
        ("tracking_shuffled_objects_five_objects", 60),
        ("causal_judgement", 50),
        ("formal_fallacies", 50),
        ("disambiguation_qa", 50),
    ]
    n_bbh = 0
    for task, limit in bbh_tasks:
        got_t = 0
        try:
            ds = load_dataset("lukaemon/bbh", task, split="test", streaming=True)
            for i, row in enumerate(ds):
                if got_t >= limit:
                    break
                inp = str(row.get("input") or "").strip()
                tgt = str(row.get("target") or "").strip()
                if not inp or not tgt:
                    continue
                if "Options:" in inp:
                    body, opt_block = inp.split("Options:", 1)
                    parsed_opts = []
                    gold_idx = -1
                    for ln in opt_block.strip().splitlines():
                        m = re.match(r"^\(([A-Z])\)\s*(.+)$", ln.strip())
                        if m:
                            letter, text_o = m.group(1), m.group(2).strip()
                            if tgt.strip() == f"({letter})" or tgt.strip() == letter:
                                gold_idx = len(parsed_opts)
                            parsed_opts.append(text_o)
                    if gold_idx < 0 or len(parsed_opts) < 2:
                        continue
                    ex = make_decision_example(
                        ex_id=f"v5_pub_bbh_{task[:8]}_{i:04d}",
                        source="v5_pub_bbh",
                        text=body.strip(),
                        question="Select the correct answer.",
                        options=parsed_opts,
                        answer_idx=gold_idx,
                    )
                elif tgt in ("Yes", "No", "valid", "invalid"):
                    opts = (
                        ["Yes", "No"] if tgt in ("Yes", "No") else ["valid", "invalid"]
                    )
                    ex = make_decision_example(
                        ex_id=f"v5_pub_bbh_{task[:8]}_{i:04d}",
                        source="v5_pub_bbh",
                        text=inp,
                        question="Determine the correct verdict.",
                        options=opts,
                        answer_idx=opts.index(tgt),
                    )
                else:
                    continue
                if filt.is_text_clean(extract_example_text(ex)):
                    out.append(ex)
                    got_t += 1
                    n_bbh += 1
        except Exception as e:
            print(f"[TEXT] BBH {task} note: {e}")
    print(f"[TEXT] BBH total: {n_bbh}")

    # 4E. presencesw/contractnli (legal contract entailment / contradiction / neutral)
    print("[TEXT] Loading presencesw/contractnli ...")
    n_cnli = 0
    try:
        ds = load_dataset("presencesw/contractnli", split="train", streaming=True)
        opts = ["entailment", "contradiction", "neutral"]
        for i, row in enumerate(ds):
            if n_cnli >= 350:
                break
            s1 = str(row.get("sentence1") or "").strip()
            s2 = str(row.get("sentence2") or "").strip()
            gl = str(row.get("gold_label") or "").strip().lower()
            if not s1 or not s2 or gl not in opts or len(s1) < 40 or len(s1) > 2200:
                continue
            state = f"Contract Clause:\n{s1}\n\nHypothesis:\n{s2}"
            q = "Does the contract clause entail, contradict, or stay neutral regarding the hypothesis?"
            ex = make_decision_example(
                ex_id=f"v5_pub_cnli_{i:05d}",
                source="v5_pub_contractnli",
                text=state,
                question=q,
                options=opts,
                answer_idx=opts.index(gl),
            )
            if filt.is_text_clean(extract_example_text(ex)):
                out.append(ex)
                n_cnli += 1
    except Exception as e:
        print(f"[TEXT] ContractNLI note: {e}")
    print(f"[TEXT] ContractNLI: {n_cnli}")

    return out, s2_out


def distill_verified_s2_cot_for_examples(
    examples: list[dict[str, Any]],
    filt: JevBenchContaminationFilter,
    max_items: int = 300,
    seed: int = 202605,
) -> list[dict[str, Any]]:
    """Generate concise verified System-2 CoT traces via LAN LLM, keeping ONLY 100% gold-matching answers!"""
    api_base = os.environ.get("OPENAI_API_BASE", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_base or not api_key or max_items <= 0:
        return []

    rng = random.Random(seed)
    cands = [
        e
        for e in examples
        if e.get("text")
        and len(e.get("schema_fields") or []) == 1
        and e["schema_fields"][0].get("options")
    ]
    rng.shuffle(cands)
    chosen = cands[:max_items]
    models = ["qwen3.8", "inkling-2-mini"]

    def _work(idx: int, ex: dict[str, Any]) -> dict[str, Any] | None:
        sf = ex["schema_fields"][0]
        opts = [str(o) for o in sf["options"]]
        gold_idx = int(ex["hard_targets"][sf["id"]])
        gold_lab = opts[gold_idx]
        opts_fmt = "\n".join(f"- {o}" for o in opts)
        user_prompt = (
            f"Context:\n{ex['text']}\n\n"
            f"Question: {sf['question']}\n\n"
            f"Valid choices:\n{opts_fmt}\n\n"
            f"Think step-by-step concisely (verify any dates, arithmetic, exceptions, or overrides), "
            f"then end your response with a single line: FINAL: <exact choice label>"
        )
        payload = {
            "model": models[idx % len(models)],
            "messages": [
                {
                    "role": "system",
                    "content": "Give a concise 3-to-5 bullet verified reasoning trace (under 140 words) and end with exactly: FINAL: <exact choice label>",
                },
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 350,
            "reasoning_effort": "low",
        }
        req = urllib.request.Request(
            f"{api_base.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read().decode("utf-8"))
            content = (resp["choices"][0]["message"].get("content") or "").strip()
            if not content or len(content) < 30:
                return None
            # Verify final answer matches gold_lab EXACTLY!
            m = re.search(
                r"FINAL\s*:\s*(.+)$",
                content.strip(),
                flags=re.IGNORECASE | re.MULTILINE,
            )
            if not m:
                return None
            pred = m.group(1).strip().strip(".,;:\"'`*")
            if pred.lower() != gold_lab.lower():
                return None
            # Normalize final line cleanly
            body = content[: m.start()].strip()
            if len(body) < 25:
                return None
            rec = make_s2_cot_record(
                ex_id=ex["id"],
                source=f"s2_{ex['source']}",
                context=ex["text"],
                question=sf["question"],
                options=opts,
                answer_label=gold_lab,
                cot_steps=body,
            )
            if not filt.is_text_clean(extract_example_text(rec)):
                return None
            return rec
        except Exception:
            return None

    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_work, i, ex) for i, ex in enumerate(chosen)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                verified.append(res)
    print(
        f"[S2 CoT] Verified {len(verified)}/{len(chosen)} LAN-distilled traces (100% exact gold match)."
    )
    return verified


def load_v3_balanced_replay(
    filt: JevBenchContaminationFilter, rng: random.Random
) -> list[dict[str, Any]]:
    """Balanced general/easy/original/multifield/probability replay from train_v3.jsonl."""
    quotas = {
        "v2_probability_exact": 320,
        "v2_adversarial": 240,
        "v2_paraphrase_routing": 240,
        "v2_pub_arc": 180,
        "v2_pub_boolq": 180,
        "v2_pub_gsm_judge": 200,
        "v2_pub_mnli": 200,
        "ag_news": 70,
        "banking77": 70,
        "clinc_oos": 70,
        "go_emotions": 70,
        "yelp_ordinal": 70,
        "synth_abstention": 90,
        "synth_multifield_clinical_triage": 50,
        "synth_multifield_code_review_triage": 50,
        "synth_multifield_content_moderation": 50,
        "synth_multifield_customer_support": 50,
        "synth_multifield_fraud_risk": 50,
        "synth_multifield_incident_ops": 50,
        "synth_multifield_legal_contract_review": 50,
        "synth_multifield_security_phishing": 50,
    }
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if (V3_DIR / "train_v3.jsonl").exists():
        for line in (
            (V3_DIR / "train_v3.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            r = json.loads(line)
            src = str(r.get("source") or "")
            if (
                src in quotas
                and not r.get("box_targets")
                and not r.get("image_path")
                and not r.get("audio_path")
                and not r.get("video_path")
            ):
                if filt.is_text_clean(extract_example_text(r)):
                    by_src[src].append(r)

    out: list[dict[str, Any]] = []
    for src, q in quotas.items():
        items = by_src.get(src, [])
        rng.shuffle(items)
        out.extend(items[:q])
    print(
        f"[TEXT] Balanced v3 replay: {len(out)} examples across {len(by_src)} sources"
    )
    return out


# ===========================================================================
# STRATIFIED ZERO-LEAKAGE SPLITTING & WRITING
# ===========================================================================


def split_box_by_image(
    records: list[dict[str, Any]],
    val_ratio: float = 0.07,
    seed: int = 202605,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group by resolved image_path so ZERO images are shared between train & val."""
    rng = random.Random(seed)
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = str(Path(r["image_path"]).resolve())
        by_img[key].append(r)

    # Stratify image groups by their primary source
    src_to_imgs: dict[str, list[str]] = defaultdict(list)
    for img_key, grp in by_img.items():
        src_to_imgs[grp[0]["source"]].append(img_key)

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for src, img_keys in sorted(src_to_imgs.items()):
        rng.shuffle(img_keys)
        n_val_imgs = (
            max(1, int(round(len(img_keys) * val_ratio))) if len(img_keys) >= 10 else 0
        )
        val_set = set(img_keys[:n_val_imgs])
        for k in img_keys:
            if k in val_set:
                val_recs.extend(by_img[k])
            else:
                train_recs.extend(by_img[k])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    return train_recs, val_recs


def split_text_dedup(
    records: list[dict[str, Any]],
    val_ratio: float = 0.08,
    seed: int = 202605,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate by exact text hash, then stratify 92/8 train/val."""
    rng = random.Random(seed)
    seen_txt: set[str] = set()
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        txt = str(r.get("text") or "")
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if h in seen_txt:
            continue
        seen_txt.add(h)
        by_src[str(r.get("source") or "unknown")].append(r)

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for src, grp in sorted(by_src.items()):
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * val_ratio))) if len(grp) >= 12 else 0
        val_recs.extend(grp[:n_val])
        train_recs.extend(grp[n_val:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    return train_recs, val_recs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Quartz v5 zero-contamination dataset."
    )
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--verbalize", type=int, default=350)
    ap.add_argument("--s2-distill", type=int, default=320)
    ap.add_argument("--skip-box", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    V5_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    filt = JevBenchContaminationFilter()
    print(
        "[INIT] Loaded JevBench contamination reference:",
        json.dumps(filt.reference_summary()),
    )

    if not args.skip_box:
        ui_boxes = build_ui_boxes(filt, rng)
        doc_boxes = build_doc_boxes(filt, rng)
        photo_boxes = build_photo_boxes(filt, rng)
        all_boxes = ui_boxes + doc_boxes + photo_boxes
        train_box, val_box = split_box_by_image(
            all_boxes, val_ratio=0.07, seed=args.seed
        )
        write_jsonl(V5_DIR / "train_v5_box.jsonl", train_box)
        write_jsonl(V5_DIR / "val_v5_box.jsonl", val_box)
        print(
            f"[BOX] Wrote train_v5_box={len(train_box)}, val_v5_box={len(val_box)} (total={len(all_boxes)})"
        )

    if not args.skip_text:
        # 1. Python-verified hard reasoning + S2 CoT (+ optional LAN verbalization)
        py_decs, py_s2s = generate_verified_hard_text(
            n_temporal=1050,
            n_policy=850,
            n_multihop=850,
            n_tradeoff=450,
            n_probability=400,
            n_ambiguous=350,
            n_verbalize=args.verbalize,
            seed=args.seed,
            filt=filt,
        )
        print(
            f"[TEXT] Python-verified hard text: {len(py_decs)}, S2 CoT: {len(py_s2s)}"
        )

        # 2. v4 distilled hard text (1,021 verified zero-contamination)
        v4_decs: list[dict[str, Any]] = []
        v4_path = V4_DIR / "distilled_hard_text.jsonl"
        if v4_path.exists():
            for line in v4_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if filt.is_text_clean(extract_example_text(r)):
                    v4_decs.append(r)
        print(f"[TEXT] v4 distilled hard text kept: {len(v4_decs)}")

        # 3. Public hard reasoning datasets (ZebraLogic, FOLIO, MMLU-Pro, BBH, ContractNLI)
        pub_decs, pub_s2s = build_public_hard_text(filt, rng)

        # 4. Balanced v3 general replay
        replay_decs = load_v3_balanced_replay(filt, rng)

        all_text = py_decs + v4_decs + pub_decs + replay_decs
        train_text, val_text = split_text_dedup(
            all_text, val_ratio=0.08, seed=args.seed
        )
        write_jsonl(V5_DIR / "train_v5_text.jsonl", train_text)
        write_jsonl(V5_DIR / "val_v5_text.jsonl", val_text)
        print(
            f"[TEXT] Wrote train_v5_text={len(train_text)}, val_v5_text={len(val_text)}"
        )

        # 5. Build clean, train-only `train_v5_s2_cot.jsonl` (~1,800 verified traces!)
        val_ids = {r["id"] for r in val_text}
        train_py_s2 = [s for s in py_s2s if s["id"].removeprefix("s2_") not in val_ids]
        # Stratify Python S2 CoT (~1,450 traces, keeping ALL verbalized ones first!)
        verb_s2 = [s for s in train_py_s2 if s["source"].endswith("_verb")]
        nonverb_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in train_py_s2:
            if not s["source"].endswith("_verb"):
                nonverb_by_src[s["source"]].append(s)
        selected_s2 = list(verb_s2)
        s2_quotas = {
            "v5_py_temporal_numeric": 300,
            "v5_py_long_policy": 260,
            "v5_py_multi_hop": 280,
            "v5_py_tradeoff": 180,
            "v5_py_probability": 160,
            "v5_py_ambiguous": 160,
        }
        for src, q in s2_quotas.items():
            lst = nonverb_by_src.get(src, [])
            rng.shuffle(lst)
            selected_s2.extend(lst[:q])

        # Add MMLU-Pro validation gold CoT
        selected_s2.extend(pub_s2s)

        # Distill & verify ~250-300 concise CoT traces on v4_distill + ZebraLogic + FOLIO + BBH + ContractNLI (train-only!)
        distill_pool = [
            r
            for r in train_text
            if r["source"].startswith("v4_distill_")
            or r["source"]
            in ("v5_pub_zebralogic", "v5_pub_folio", "v5_pub_bbh", "v5_pub_contractnli")
        ]
        distilled_s2 = distill_verified_s2_cot_for_examples(
            distill_pool, filt, max_items=args.s2_distill, seed=args.seed
        )
        selected_s2.extend(distilled_s2)

        rng.shuffle(selected_s2)
        write_jsonl(V5_DIR / "train_v5_s2_cot.jsonl", selected_s2)
        print(f"[S2 CoT] Wrote train_v5_s2_cot={len(selected_s2)}")

    # 6. Run mandatory standalone zero-contamination audit & write `dataset_v5_audit.json`
    if not args.skip_audit:
        print("[AUDIT] Running standalone strict zero-contamination audit ...")
        report = audit_directory(
            V5_DIR, V5_DIR / "dataset_v5_audit.json", dhash_threshold=6
        )
        elapsed = time.perf_counter() - t0
        print(
            f"[DONE] Built & audited Quartz v5 dataset in {elapsed:.1f}s. PASSED={report['passed']}"
        )
        print(json.dumps(report["totals"], indent=2))
        if not report["passed"]:
            print(
                "CONTAMINATION FAILURE!",
                json.dumps(report["overlap_samples"][:10], indent=2),
            )
            sys.exit(1)
    else:
        elapsed = time.perf_counter() - t0
        print(f"[DONE] Stage finished in {elapsed:.1f}s (audit skipped).")


if __name__ == "__main__":
    main()
