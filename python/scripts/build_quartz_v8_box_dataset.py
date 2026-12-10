#!/usr/bin/env python3
"""Build & Strictly Zero-Contamination-Audit Quartz v8 High-Resolution Vision Grounding Dataset.

Produces `data/quartz_v8_box/`:
  - `train_v8_box.jsonl`         (~70,000-85,000 real-world UI + Doc/OCR + Photo/Ref/Small + hard neg boxes)
  - `val_v8_box.jsonl`           (stratified held-out validation split, strictly disjoint by image RGB hash)
  - `images/{ui,doc,photo}/`     (JPEG q=95 4:4:4 max_side=1600 for UI/Doc; JPEG q=92 max_side=1024 for Photo)
  - `dataset_v8_box_audit.json`  (standalone proof of 0% JevBench / ImageJevBench contamination + schema check)

Strict Zero-Contamination Guarantees (reusing `JevBenchContaminationFilter`):
  - 0 COCO ID overlaps against all 437 blocked IDs
  - 0 text 12-gram overlaps against ImageJevBench & JevBench public benchmarks
  - 0 file SHA-256 overlaps, 0 decoded RGB SHA-256 overlaps, 0 perceptual dHash (Hamming <= 6) overlaps
  - 0 invalid boxes (0 <= x1 < x2 <= 1, 0 <= y1 < y2 <= 1, width >= 0.004, height >= 0.004)
  - 0 missing image files
  - 0 train/val image overlap (split strictly by decoded RGB SHA-256!)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

# Prevent any HuggingFace Hub HTTP call from hanging indefinitely
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
V8_DIR = QUARTZ_ROOT / "data" / "quartz_v8_box"
IMG_DIR = V8_DIR / "images"
CACHE_DIR = V8_DIR / "_cache"

sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from audit_v5_contamination import (  # noqa: E402
    JevBenchContaminationFilter,
    compute_dhash,
    compute_file_sha256,
    compute_rgb_sha256,
    extract_coco_ids_from_str,
    extract_example_text,
    hamming64,
)

# ===========================================================================
# CONSTANTS & LABEL MAPS
# ===========================================================================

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

PUBLAYNET_CATS = {
    1: "text paragraph",
    2: "document title",
    3: "list",
    4: "table",
    5: "figure",
}

CORD_FIELD_PROMPTS = {
    "total.total_price": [
        "Locate the total amount on the receipt.",
        "Find the grand total price on the receipt.",
        "Locate the final total on the receipt.",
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
        "Find the total quantity count on the receipt.",
    ],
    "sub_total.othersvc_price": [
        "Locate the additional service charge on the receipt.",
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

# Scene-coherent groups for HARD negative / absent COCO queries
COCO_SCENE_GROUPS = [
    [
        "car",
        "bus",
        "truck",
        "bicycle",
        "motorcycle",
        "traffic light",
        "stop sign",
        "fire hydrant",
        "parking meter",
        "bench",
    ],
    [
        "cup",
        "bottle",
        "wine glass",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "dining table",
        "chair",
        "pizza",
        "cake",
        "sandwich",
        "banana",
        "apple",
    ],
    [
        "laptop",
        "keyboard",
        "mouse",
        "tv",
        "cell phone",
        "remote",
        "book",
        "clock",
        "chair",
        "couch",
        "potted plant",
        "vase",
    ],
    [
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "bottle",
        "cup",
        "bowl",
        "clock",
    ],
    [
        "dog",
        "cat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "bench",
        "backpack",
        "umbrella",
        "handbag",
    ],
    [
        "frisbee",
        "sports ball",
        "baseball bat",
        "baseball glove",
        "tennis racket",
        "skateboard",
        "surfboard",
        "skis",
        "kite",
    ],
    [
        "bed",
        "couch",
        "chair",
        "potted plant",
        "clock",
        "book",
        "lamp" if False else "vase",
        "teddy bear",
        "backpack",
        "suitcase",
    ],
    ["toilet", "sink", "toothbrush", "hair drier", "bottle", "cup"],
]
COCO_NAME_TO_ID = {name: idx for idx, name in enumerate(COCO_CATEGORIES)}
COCO_COOCCUR: dict[int, list[int]] = defaultdict(list)
for _grp in COCO_SCENE_GROUPS:
    _ids = [COCO_NAME_TO_ID[n] for n in _grp if n in COCO_NAME_TO_ID]
    for _i in _ids:
        for _j in _ids:
            if _j != _i and _j not in COCO_COOCCUR[_i]:
                COCO_COOCCUR[_i].append(_j)

GENERIC_UI_NAMES = {
    "button",
    "link",
    "icon",
    "text",
    "image",
    "div",
    "span",
    "element",
    "control",
    "statictext",
    "statictext, link",
    "generic",
    "container",
    "group",
    "region",
    "none",
    "null",
    "n/a",
    "unknown",
    "item",
    "box",
    "area",
    "click",
    "clickable",
}


# ===========================================================================
# CORE UTILITIES
# ===========================================================================


def make_box_example(
    *,
    ex_id: str,
    source: str,
    image_path: str,
    question: str,
    box_norm: list[float],
    vision_token_budget: int = 560,
    present: bool = True,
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
        "vision_token_budget": int(vision_token_budget),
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
        "box_targets": {
            "target_box": (
                [round(float(c), 5) for c in box_norm]
                if present
                else [0.0, 0.0, 0.0, 0.0]
            )
        },
        "box_present": {"target_box": bool(present)},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {},
        "is_conflict": False,
        "group_id": None,
        "is_hard": True,
    }


def valid_norm_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    min_side: float = 0.005,
    max_full_side: float = 0.995,
) -> list[float] | None:
    if not all(isinstance(v, (int, float)) and v == v for v in (x1, y1, x2, y2)):
        return None
    x1 = max(0.0, min(1.0, float(x1)))
    y1 = max(0.0, min(1.0, float(y1)))
    x2 = max(0.0, min(1.0, float(x2)))
    y2 = max(0.0, min(1.0, float(y2)))
    w = x2 - x1
    h = y2 - y1
    if w < min_side or h < min_side:
        return None
    if w > max_full_side and h > max_full_side:
        return None
    return [x1, y1, x2, y2]


def save_pil_image(
    img: Image.Image,
    out_path: Path,
    *,
    max_side: int = 1600,
    quality: int = 95,
    sharp_text: bool = True,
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
    save_kwargs: dict[str, Any] = {
        "format": "JPEG",
        "quality": quality,
        "optimize": True,
    }
    if sharp_text:
        save_kwargs["subsampling"] = (
            0  # 4:4:4 chroma keeps fine UI/OCR text razor-sharp
        )
    rgb.save(out_path, **save_kwargs)
    return out_path


def decode_parquet_image(val: Any) -> Image.Image | None:
    if val is None:
        return None
    if isinstance(val, Image.Image):
        return val
    raw = None
    if isinstance(val, dict):
        raw = val.get("bytes")
        if raw is None and val.get("path") and Path(val["path"]).exists():
            try:
                im = Image.open(val["path"])
                im.load()
                return im
            except Exception:
                return None
    elif isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
    if not raw:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im
    except Exception:
        return None


def clean_phrase(s: str, max_len: int = 95) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip()).strip("\"'`")
    s = re.sub(r"[\x00-\x1f\x7f]+", "", s).strip()
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0].strip()
    return s


def strip_leading_to(s: str) -> str:
    return re.sub(r"^(?:to\s+)+", "", s.strip(), flags=re.IGNORECASE)


def format_box_prompt(elem: str, kind: str, rng: random.Random) -> str:
    elem = clean_phrase(elem, 95)
    if kind == "ui":
        templates = [
            f"Locate {elem} in the screenshot.",
            f"Find {elem} on screen.",
            f"Locate the UI element: {elem}.",
            f"Find {elem} in the interface.",
            f"Locate {elem}.",
        ]
    elif kind == "doc":
        templates = [
            f"Locate {elem} in the document.",
            f"Find {elem} on the page.",
            f"Locate {elem} in the image.",
        ]
    else:
        templates = [
            f"Locate {elem} in the image.",
            f"Find {elem} in the photo.",
            f"Locate {elem}.",
        ]
    return rng.choice(templates)


def choose_vision_budget(
    kind: str, box_norm: list[float], img_size: tuple[int, int], rng: random.Random
) -> int:
    """Assign 1120 tokens for high-res/dense UI & Doc or tiny boxes; 560 tokens for standard boxes."""
    area = max(0.0, box_norm[2] - box_norm[0]) * max(0.0, box_norm[3] - box_norm[1])
    max_dim = max(img_size)
    if kind in ("ui", "doc"):
        if area < 0.025 or max_dim >= 1200:
            return 1120 if rng.random() < 0.70 else 560
        return 1120 if rng.random() < 0.45 else 560
    # Photos: mostly 560, with 1120 on tiny objects (< 0.01 area)
    if area < 0.01:
        return 1120 if rng.random() < 0.40 else 560
    return 560


def box_sig(bn: list[float]) -> tuple[int, int, int, int]:
    return (
        int(round(bn[0] * 100)),
        int(round(bn[1] * 100)),
        int(round(bn[2] * 100)),
        int(round(bn[3] * 100)),
    )


def list_parquet_shards(repo_id: str, split_prefixes: tuple[str, ...]) -> list[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id, repo_type="dataset")
    out: list[str] = []
    for pfx in split_prefixes:
        matched = sorted(
            f
            for f in files
            if f.endswith(".parquet")
            and (f.startswith(pfx) or f"/{pfx}" in f or Path(f).name.startswith(pfx))
        )
        for m in matched:
            if m not in out:
                out.append(m)
    return out


def iter_hf_parquet_rows(
    repo_id: str,
    split_prefixes: tuple[str, ...],
    columns: list[str] | None = None,
    max_shards: int | None = None,
    shuffle_shards: bool = False,
    seed: int = 202608,
    batch_size: int = 128,
) -> Iterator[dict[str, Any]]:
    """Download individual parquet shards via hf_hub_download (cached & timeout-protected) and stream locally."""
    shards = list_parquet_shards(repo_id, split_prefixes)
    if shuffle_shards:
        r = random.Random(seed)
        r.shuffle(shards)
    if max_shards is not None:
        shards = shards[:max_shards]
    print(
        f"  [parquet] {repo_id}: {len(shards)} shards selected (prefixes={split_prefixes})",
        flush=True,
    )
    for si, rel_path in enumerate(shards, 1):
        try:
            local_path = hf_hub_download(
                repo_id=repo_id, filename=rel_path, repo_type="dataset"
            )
        except Exception as e:
            print(
                f"  [parquet] WARN download failed {repo_id}/{rel_path}: {e}",
                flush=True,
            )
            continue
        try:
            pf = pq.ParquetFile(local_path)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in columns if c in avail] if columns else None
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                pydict = batch.to_pydict()
                keys = list(pydict.keys())
                n = len(pydict[keys[0]]) if keys else 0
                for i in range(n):
                    yield {k: pydict[k][i] for k in keys}
        except Exception as e:
            print(f"  [parquet] WARN read failed {repo_id}/{rel_path}: {e}", flush=True)
        if si % 5 == 0 or si == len(shards):
            print(
                f"  [parquet] {repo_id}: finished shard {si}/{len(shards)}", flush=True
            )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ===========================================================================
# PILLAR 1: REAL-WORLD UI SCREENSHOTS (~26,500 boxes)
# ===========================================================================


def build_ui_pillar(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    *,
    target_waveui: int = 18000,
    target_mind2web: int = 4500,
    target_screenspot: int = 1200,
    target_showui: int = 3000,
) -> list[dict[str, Any]]:
    ui_dir = IMG_DIR / "ui"
    ui_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    seen_img_clean: dict[str, bool] = {}

    # 1A. Full agentsea/wave-ui (train + validation + test, ~80K real desktop/web/mobile UI elements!)
    print(
        f"\n[PILLAR 1A] Loading agentsea/wave-ui (target={target_waveui}) ...",
        flush=True,
    )
    n_wave = 0
    n_wave_rej = 0
    wave_img_count: Counter[str] = Counter()
    wave_img_boxes: dict[str, set[tuple[int, int, int, int]]] = defaultdict(set)
    wave_cols = [
        "image",
        "bbox",
        "resolution",
        "instruction",
        "name",
        "description",
        "type",
        "OCR",
        "purpose",
        "platform",
    ]

    for row in iter_hf_parquet_rows(
        "agentsea/wave-ui",
        split_prefixes=("train", "validation", "test"),
        columns=wave_cols,
        max_shards=45,
        shuffle_shards=True,
        seed=202608,
    ):
        if n_wave >= target_waveui:
            break
        bbox = row.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue
        w_img, h_img = img.size
        if w_img < 64 or h_img < 64:
            continue
        res = row.get("resolution") or [w_img, h_img]
        rw = (
            float(res[0])
            if (isinstance(res, (list, tuple)) and len(res) >= 2 and res[0])
            else float(w_img)
        )
        rh = (
            float(res[1])
            if (isinstance(res, (list, tuple)) and len(res) >= 2 and res[1])
            else float(h_img)
        )
        if rw <= 0 or rh <= 0:
            continue

        bx1, by1, bx2, by2 = [float(c) for c in bbox]
        if max(bx1, by1, bx2, by2) > 1.5:
            bn = valid_norm_box(bx1 / rw, by1 / rh, bx2 / rw, by2 / rh, min_side=0.005)
        else:
            bn = valid_norm_box(bx1, by1, bx2, by2, min_side=0.005)
        if bn is None:
            continue

        name = clean_phrase(str(row.get("name") or ""), 65)
        ocr = clean_phrase(str(row.get("OCR") or ""), 50)
        desc = clean_phrase(str(row.get("description") or ""), 80)
        purpose = strip_leading_to(clean_phrase(str(row.get("purpose") or ""), 75))
        ui_type = clean_phrase(str(row.get("type") or ""), 25)
        instr = clean_phrase(str(row.get("instruction") or ""), 75)

        cand_elems: list[str] = []
        if name and len(name) >= 3 and name.lower() not in GENERIC_UI_NAMES:
            cand_elems.append(
                name if name.lower().startswith("the ") else f"the {name}"
            )
        if ocr and len(ocr) >= 2 and ocr.lower() not in ("none", "null"):
            if ui_type and ui_type.lower() not in ("none", "null", "other"):
                cand_elems.append(f"the {ui_type} labeled '{ocr}'")
            else:
                cand_elems.append(f"the element labeled '{ocr}'")
        if desc and len(desc) >= 8 and desc.lower() not in GENERIC_UI_NAMES:
            cand_elems.append(desc)
        if purpose and len(purpose) >= 8:
            cand_elems.append(f"the control to {purpose}")
        if (
            instr
            and len(instr) >= 4
            and instr.lower() not in GENERIC_UI_NAMES
            and "," not in instr[:20]
        ):
            cand_elems.append(instr)
        if not cand_elems:
            continue

        question = format_box_prompt(rng.choice(cand_elems), "ui", rng)
        if not filt.is_text_clean(question):
            continue

        img_hash = compute_rgb_sha256(img)[:16]
        if wave_img_count[img_hash] >= 6:
            continue
        bs = box_sig(bn)
        if bs in wave_img_boxes[img_hash]:
            continue

        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            n_wave_rej += 1
            continue

        out_path = ui_dir / f"waveui_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)
        wave_img_count[img_hash] += 1
        wave_img_boxes[img_hash].add(bs)
        n_wave += 1
        results.append(
            make_box_example(
                ex_id=f"v8_ui_wave_{n_wave:05d}",
                source="v8_ui_waveui",
                image_path=str(out_path),
                question=question,
                box_norm=bn,
                vision_token_budget=choose_vision_budget("ui", bn, img.size, rng),
            )
        )
        if n_wave % 3000 == 0:
            print(
                f"  [wave-ui] {n_wave}/{target_waveui} (unique_imgs={len(wave_img_count)}, rej={n_wave_rej})",
                flush=True,
            )
    print(
        f"[PILLAR 1A] wave-ui done: {n_wave} boxes, unique_imgs={len(wave_img_count)}, rej={n_wave_rej}",
        flush=True,
    )

    # 1B. osunlp/Multimodal-Mind2Web (real web pages, viewport-cropped around target!)
    print(
        f"\n[PILLAR 1B] Loading osunlp/Multimodal-Mind2Web (target={target_mind2web}) ...",
        flush=True,
    )
    n_m2w = 0
    n_m2w_rej = 0
    m2w_seen_pair: set[tuple[str, tuple[int, int, int, int]]] = set()
    m2w_cols = ["screenshot", "pos_candidates", "target_action_reprs", "confirmed_task"]
    role_map = {
        "button": "button",
        "link": "link",
        "a": "link",
        "textbox": "text box",
        "input": "input field",
        "combobox": "dropdown",
        "select": "dropdown",
        "checkbox": "checkbox",
        "radio": "radio button",
        "heading": "heading",
        "tab": "tab",
        "menuitem": "menu item",
        "option": "option",
        "searchbox": "search box",
        "img": "image",
        "label": "label",
        "span": "element",
        "div": "element",
    }

    for row in iter_hf_parquet_rows(
        "osunlp/Multimodal-Mind2Web",
        split_prefixes=("train", "test_website", "test_task", "test_domain"),
        columns=m2w_cols,
        max_shards=35,
        shuffle_shards=True,
        seed=202608,
    ):
        if n_m2w >= target_mind2web:
            break
        pcs = row.get("pos_candidates") or []
        if not pcs:
            continue
        try:
            pc = json.loads(pcs[0]) if isinstance(pcs[0], str) else pcs[0]
            attrs = (
                json.loads(pc.get("attributes") or "{}")
                if isinstance(pc.get("attributes"), str)
                else (pc.get("attributes") or {})
            )
            brect = attrs.get("bounding_box_rect")
            if not brect:
                continue
            bx, by, bw, bh = [float(v) for v in str(brect).split(",")[:4]]
        except Exception:
            continue
        if bw < 8 or bh < 8:
            continue

        repr_str = str(row.get("target_action_reprs") or "").strip()
        m_rep = re.match(r"^\[([^\]]+)\]\s*(.*?)\s*->\s*(CLICK|TYPE|SELECT)", repr_str)
        if not m_rep:
            continue
        raw_tag = m_rep.group(1).strip().lower()
        elem_txt = clean_phrase(m_rep.group(2), 65)
        if len(elem_txt) < 2 or elem_txt.lower() in GENERIC_UI_NAMES:
            continue
        role = role_map.get(raw_tag, "element")

        img = decode_parquet_image(row.get("screenshot"))
        if img is None:
            continue
        w_img, h_img = img.size
        if w_img < 300 or h_img < 200:
            continue
        if bx < 0 or by < 0 or (bx + bw) > w_img + 4 or (by + bh) > h_img + 4:
            continue

        # Check full screenshot cleanliness first
        full_hash = compute_rgb_sha256(img)[:16]
        if full_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[full_hash] = ok
        if not seen_img_clean[full_hash]:
            n_m2w_rej += 1
            continue

        # Crop realistic browser viewport around the target element if screenshot is tall
        if h_img > int(w_img * 1.15):
            vp_h = min(h_img, int(round(w_img * rng.uniform(0.65, 0.88))))
            vp_h = max(vp_h, int(bh) + 120)
            vp_h = min(vp_h, h_img)
            min_top = max(0, int(by + bh + 30) - vp_h)
            max_top = min(h_img - vp_h, max(0, int(by) - 30))
            if min_top > max_top:
                vp_top = max(0, min(h_img - vp_h, int(by - (vp_h - bh) * 0.5)))
            else:
                vp_top = rng.randint(min_top, max_top)
            crop_img = img.crop((0, vp_top, w_img, vp_top + vp_h))
            nx1 = bx / float(w_img)
            ny1 = (by - vp_top) / float(vp_h)
            nx2 = (bx + bw) / float(w_img)
            ny2 = (by + bh - vp_top) / float(vp_h)
        else:
            crop_img = img
            nx1, ny1, nx2, ny2 = (
                bx / float(w_img),
                by / float(h_img),
                (bx + bw) / float(w_img),
                (by + bh) / float(h_img),
            )

        bn = valid_norm_box(nx1, ny1, nx2, ny2, min_side=0.005)
        if bn is None:
            continue

        # Also check cropped viewport against ImageJevBench dHash!
        crop_hash = compute_rgb_sha256(crop_img)[:16]
        if crop_hash not in seen_img_clean:
            ok_c, _ = filt.check_image(img=crop_img)
            seen_img_clean[crop_hash] = ok_c
        if not seen_img_clean[crop_hash]:
            n_m2w_rej += 1
            continue

        pair_key = (
            full_hash,
            box_sig([bx / w_img, by / h_img, (bx + bw) / w_img, (by + bh) / h_img]),
        )
        if pair_key in m2w_seen_pair:
            continue
        m2w_seen_pair.add(pair_key)

        prompt_opts = [
            f"the {role} labeled '{elem_txt}'",
            f"the '{elem_txt}' {role}",
        ]
        question = format_box_prompt(rng.choice(prompt_opts), "ui", rng)
        if not filt.is_text_clean(question):
            continue

        out_path = ui_dir / f"m2w_{crop_hash}.jpg"
        save_pil_image(crop_img, out_path, max_side=1600, quality=95, sharp_text=True)
        n_m2w += 1
        results.append(
            make_box_example(
                ex_id=f"v8_ui_m2w_{n_m2w:05d}",
                source="v8_ui_mind2web",
                image_path=str(out_path),
                question=question,
                box_norm=bn,
                vision_token_budget=choose_vision_budget("ui", bn, crop_img.size, rng),
            )
        )
        if n_m2w % 1500 == 0:
            print(
                f"  [mind2web] {n_m2w}/{target_mind2web} (rej={n_m2w_rej})", flush=True
            )
    print(f"[PILLAR 1B] Mind2Web done: {n_m2w} boxes, rej={n_m2w_rej}", flush=True)

    # 1C. rootsautomation/ScreenSpot (strictly dHash <= 6 & SHA-256 filtered!)
    print(
        f"\n[PILLAR 1C] Loading rootsautomation/ScreenSpot (target={target_screenspot}) ...",
        flush=True,
    )
    n_ss = 0
    n_ss_rej = 0
    ss_seen: set[tuple[str, tuple[int, int, int, int]]] = set()
    for row in iter_hf_parquet_rows(
        "rootsautomation/ScreenSpot",
        split_prefixes=("test", "train", "data"),
        columns=["image", "bbox", "instruction"],
        max_shards=10,
    ):
        if n_ss >= target_screenspot:
            break
        bbox = row.get("bbox")
        instr = clean_phrase(str(row.get("instruction") or ""), 85)
        if not bbox or len(bbox) != 4 or len(instr) < 2:
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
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
        key = (img_hash, box_sig(bn))
        if key in ss_seen:
            continue
        ss_seen.add(key)

        out_path = ui_dir / f"ss_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)
        n_ss += 1
        results.append(
            make_box_example(
                ex_id=f"v8_ui_ss_{n_ss:05d}",
                source="v8_ui_screenspot",
                image_path=str(out_path),
                question=question,
                box_norm=bn,
                vision_token_budget=choose_vision_budget("ui", bn, img.size, rng),
            )
        )
    print(f"[PILLAR 1C] ScreenSpot done: {n_ss} boxes, rej={n_ss_rej}", flush=True)

    # 1D. showlab/ShowUI-desktop (direct shard download, crisp desktop screenshots, natural descriptions only!)
    print(
        f"\n[PILLAR 1D] Loading showlab/ShowUI-desktop (target={target_showui}) ...",
        flush=True,
    )
    n_su = 0
    n_su_rej = 0
    su_img_count: Counter[str] = Counter()
    su_img_boxes: dict[str, set[tuple[int, int, int, int]]] = defaultdict(set)
    for row in iter_hf_parquet_rows(
        "showlab/ShowUI-desktop",
        split_prefixes=("train", "data"),
        columns=["image", "bbox", "instruction", "type"],
        max_shards=10,
        shuffle_shards=True,
        seed=202608,
        batch_size=32,
    ):
        if n_su >= target_showui:
            break
        rtype = str(row.get("type") or "").strip().lower()
        # Skip raw internal IDs ('original' has strings like 'message_ash', 'type_message')
        if rtype == "original":
            continue
        instr = clean_phrase(str(row.get("instruction") or ""), 90)
        bbox = row.get("bbox")
        if len(instr) < 6 or not bbox or len(bbox) != 4:
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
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

        img_hash = compute_rgb_sha256(img)[:16]
        if su_img_count[img_hash] >= 6:
            continue
        bs = box_sig(bn)
        if bs in su_img_boxes[img_hash]:
            continue

        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            n_su_rej += 1
            continue

        question = format_box_prompt(instr, "ui", rng)
        if not filt.is_text_clean(question):
            continue

        out_path = ui_dir / f"showui_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)
        su_img_count[img_hash] += 1
        su_img_boxes[img_hash].add(bs)
        n_su += 1
        results.append(
            make_box_example(
                ex_id=f"v8_ui_showui_{n_su:05d}",
                source="v8_ui_showui",
                image_path=str(out_path),
                question=question,
                box_norm=bn,
                vision_token_budget=choose_vision_budget("ui", bn, img.size, rng),
            )
        )
        if n_su % 1000 == 0:
            print(
                f"  [showui] {n_su}/{target_showui} (unique_imgs={len(su_img_count)}, rej={n_su_rej})",
                flush=True,
            )
    print(
        f"[PILLAR 1D] ShowUI-desktop done: {n_su} boxes, unique_imgs={len(su_img_count)}, rej={n_su_rej}",
        flush=True,
    )

    return results


# ===========================================================================
# PILLAR 2: REAL SCANNED DOCUMENTS & OCR FIELDS (~26,000 boxes)
# ===========================================================================


def build_doc_pillar(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    *,
    target_doclaynet: int = 12500,
    target_doclaynet_neg: int = 500,
    target_cord: int = 5000,
    target_cord_neg: int = 300,
    target_funsd: int = 4500,
    target_publaynet: int = 4500,
) -> list[dict[str, Any]]:
    doc_dir = IMG_DIR / "doc"
    doc_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    seen_img_clean: dict[str, bool] = {}

    # 2A. docling-project/DocLayNet-v1.1 (layout + OCR-anchored cell queries + hard absent boxes!)
    print(
        f"\n[PILLAR 2A] Loading docling-project/DocLayNet-v1.1 (target={target_doclaynet} + {target_doclaynet_neg} neg) ...",
        flush=True,
    )
    n_dl = 0
    n_dl_neg = 0
    cat_counts: Counter[int] = Counter()
    max_per_cat = {
        9: 2100,  # Table
        8: 1900,  # Section-header
        11: 1200,  # Document title
        7: 1500,  # Figure
        1: 1200,  # Caption
        6: 1100,  # Page-header
        5: 1100,  # Page-footer
        2: 800,  # Footnote
        3: 800,  # Formula
        4: 1000,  # List-item
        10: 700,  # Text paragraph (OCR-anchored)
    }
    neg_doc_cats = [
        9,
        7,
        3,
        2,
        1,
        11,
    ]  # Table, Figure, Formula, Footnote, Caption, Document title
    dl_cols = ["image", "bboxes", "category_id", "pdf_cells", "metadata"]

    for row in iter_hf_parquet_rows(
        "docling-project/DocLayNet-v1.1",
        split_prefixes=("train", "val", "test"),
        columns=dl_cols,
        max_shards=32,
        shuffle_shards=True,
        seed=202608,
        batch_size=64,
    ):
        if n_dl >= target_doclaynet and n_dl_neg >= target_doclaynet_neg:
            break
        bboxes = row.get("bboxes") or []
        cat_ids = row.get("category_id") or []
        pdf_cells = row.get("pdf_cells") or []
        if not bboxes or len(bboxes) != len(cat_ids):
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue
        w_img, h_img = img.size
        meta = row.get("metadata") or {}
        cw = float(meta.get("coco_width") or w_img)
        ch = float(meta.get("coco_height") or h_img)
        if cw <= 0 or ch <= 0:
            continue

        page_cat_freq = Counter(int(c) for c in cat_ids)

        # Also count OCR cell texts on page so OCR-anchored queries are strictly unique!
        elem_texts: list[str] = []
        txt_freq: Counter[str] = Counter()
        for j in range(len(bboxes)):
            ct = ""
            if j < len(pdf_cells) and isinstance(pdf_cells[j], list):
                ct = clean_phrase(
                    " ".join(
                        str(c.get("text") or "")
                        for c in pdf_cells[j]
                        if isinstance(c, dict)
                    ),
                    55,
                )
            elem_texts.append(ct)
            if ct:
                txt_freq[ct.lower()] += 1

        page_cands: list[tuple[int, list[float], str]] = []
        if n_dl < target_doclaynet:
            for j, (bb, cid_raw) in enumerate(zip(bboxes, cat_ids)):
                cid = int(cid_raw)
                if cid not in DOCLAYNET_CATS or cat_counts[cid] >= max_per_cat.get(
                    cid, 1000
                ):
                    continue
                x, y, bw, bh = [float(v) for v in bb]
                bn = valid_norm_box(
                    x / cw, y / ch, (x + bw) / cw, (y + bh) / ch, min_side=0.006
                )
                if bn is None:
                    continue
                cat_name = DOCLAYNET_CATS[cid]
                cell_txt = elem_texts[j]

                prompt = None
                if page_cat_freq[cid] == 1 and (
                    cid in (9, 7, 11, 5, 6, 3) or rng.random() < 0.45
                ):
                    prompt = format_box_prompt(f"the {cat_name}", "doc", rng)
                elif (
                    cell_txt
                    and 4 <= len(cell_txt) <= 55
                    and txt_freq[cell_txt.lower()] == 1
                ):
                    if cid in (8, 11, 1, 5, 6, 2, 4, 10):
                        prompt = format_box_prompt(
                            f"the {cat_name} '{cell_txt}'", "doc", rng
                        )
                elif page_cat_freq[cid] >= 2 and cid in (9, 7, 8, 1, 3):
                    same_ys = [
                        (float(bboxes[k][1]) / ch, k)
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
                    page_cands.append((cid, bn, prompt))

        # Hard absent doc box candidate (strictly 0 occurrences of that category on page!)
        neg_prompt = None
        if n_dl_neg < target_doclaynet_neg and rng.random() < 0.12:
            absent_cats = [c for c in neg_doc_cats if page_cat_freq[c] == 0]
            if absent_cats:
                ac = rng.choice(absent_cats)
                cand_np = format_box_prompt(f"the {DOCLAYNET_CATS[ac]}", "doc", rng)
                if filt.is_text_clean(cand_np):
                    neg_prompt = cand_np

        if not page_cands and not neg_prompt:
            continue

        img_hash = compute_rgb_sha256(img)[:16]
        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            continue

        out_path = doc_dir / f"doclaynet_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)

        rng.shuffle(page_cands)
        for cid, bn, prompt in page_cands[:3]:
            if n_dl >= target_doclaynet:
                break
            n_dl += 1
            cat_counts[cid] += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_dl_{n_dl:05d}",
                    source="v8_doc_doclaynet",
                    image_path=str(out_path),
                    question=prompt,
                    box_norm=bn,
                    vision_token_budget=choose_vision_budget("doc", bn, img.size, rng),
                )
            )

        if neg_prompt and n_dl_neg < target_doclaynet_neg:
            n_dl_neg += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_dlneg_{n_dl_neg:05d}",
                    source="v8_doc_doclaynet_neg",
                    image_path=str(out_path),
                    question=neg_prompt,
                    box_norm=[0.0, 0.0, 0.0, 0.0],
                    vision_token_budget=560,
                    present=False,
                )
            )

        if n_dl > 0 and n_dl % 2500 == 0:
            print(
                f"  [DocLayNet] {n_dl}/{target_doclaynet}, neg={n_dl_neg}/{target_doclaynet_neg}",
                flush=True,
            )
    print(
        f"[PILLAR 2A] DocLayNet done: {n_dl} pos + {n_dl_neg} neg, cats={dict(cat_counts)}",
        flush=True,
    )

    # 2B. naver-clova-ix/cord-v2 (ALL train/val/test receipts: semantic fields + line items + prices + hard negs!)
    print(
        f"\n[PILLAR 2B] Loading naver-clova-ix/cord-v2 (target={target_cord} + {target_cord_neg} neg) ...",
        flush=True,
    )
    n_cord = 0
    n_cord_neg = 0
    cord_neg_cats = [
        "sub_total.discount_price",
        "sub_total.service_price",
        "sub_total.tax_price",
        "total.creditcardprice",
    ]
    for row in iter_hf_parquet_rows(
        "naver-clova-ix/cord-v2",
        split_prefixes=("train", "validation", "test"),
        columns=["image", "ground_truth"],
        max_shards=20,
    ):
        if n_cord >= target_cord and n_cord_neg >= target_cord_neg:
            break
        gt_str = row.get("ground_truth")
        if not gt_str:
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue
        try:
            gt = json.loads(gt_str)
        except Exception:
            continue
        w_img, h_img = img.size
        vlines = gt.get("valid_line") or []
        cat_freq = Counter(str(vl.get("category") or "") for vl in vlines)

        # Precompute line texts for uniqueness check
        parsed_lines: list[tuple[str, list[float], str]] = []
        line_txt_freq: Counter[str] = Counter()
        for vl in vlines:
            cat = str(vl.get("category") or "")
            words = vl.get("words") or []
            if not words:
                continue
            xs, ys, txts = [], [], []
            for wd in words:
                q = wd.get("quad") or {}
                for k in ("x1", "x2", "x3", "x4"):
                    if k in q and q[k] is not None:
                        xs.append(float(q[k]))
                for k in ("y1", "y2", "y3", "y4"):
                    if k in q and q[k] is not None:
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
                min_side=0.006,
            )
            if bn is None:
                continue
            ltxt = clean_phrase(" ".join(txts), 48)
            parsed_lines.append((cat, bn, ltxt))
            if ltxt:
                line_txt_freq[ltxt.lower()] += 1

        cands: list[tuple[list[float], str]] = []
        for cat, bn, ltxt in parsed_lines:
            prompt = None
            if cat in CORD_FIELD_PROMPTS and cat_freq[cat] == 1:
                prompt = rng.choice(CORD_FIELD_PROMPTS[cat])
            elif (
                cat == "menu.nm"
                and 3 <= len(ltxt) <= 44
                and line_txt_freq[ltxt.lower()] == 1
            ):
                prompt = f"Locate the receipt line item '{ltxt}' in the image."
            elif (
                cat == "menu.price"
                and 2 <= len(ltxt) <= 20
                and line_txt_freq[ltxt.lower()] == 1
            ):
                prompt = f"Locate the price '{ltxt}' on the receipt."
            elif (
                cat
                in (
                    "total.total_price",
                    "sub_total.subtotal_price",
                    "sub_total.tax_price",
                )
                and 2 <= len(ltxt) <= 24
                and line_txt_freq[ltxt.lower()] == 1
            ):
                prompt = f"Locate the amount '{ltxt}' on the receipt."
            if prompt and filt.is_text_clean(prompt):
                cands.append((bn, prompt))

        neg_prompt = None
        if n_cord_neg < target_cord_neg and rng.random() < 0.40:
            abs_c = [c for c in cord_neg_cats if cat_freq[c] == 0]
            if abs_c:
                ac = rng.choice(abs_c)
                cp = rng.choice(CORD_FIELD_PROMPTS[ac])
                if filt.is_text_clean(cp):
                    neg_prompt = cp

        if not cands and not neg_prompt:
            continue

        img_hash = compute_rgb_sha256(img)[:16]
        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            continue

        out_path = doc_dir / f"cord_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)

        rng.shuffle(cands)
        for bn, prompt in cands[:8]:
            if n_cord >= target_cord:
                break
            n_cord += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_cord_{n_cord:05d}",
                    source="v8_doc_cord",
                    image_path=str(out_path),
                    question=prompt,
                    box_norm=bn,
                    vision_token_budget=choose_vision_budget("doc", bn, img.size, rng),
                )
            )
        if neg_prompt and n_cord_neg < target_cord_neg:
            n_cord_neg += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_cordneg_{n_cord_neg:05d}",
                    source="v8_doc_cord_neg",
                    image_path=str(out_path),
                    question=neg_prompt,
                    box_norm=[0.0, 0.0, 0.0, 0.0],
                    vision_token_budget=560,
                    present=False,
                )
            )
    print(f"[PILLAR 2B] CORD-v2 done: {n_cord} pos + {n_cord_neg} neg", flush=True)

    # 2C. nielsr/funsd (ALL train + test real scanned forms: headers, field keys, filled values!)
    print(f"\n[PILLAR 2C] Loading nielsr/funsd (target={target_funsd}) ...", flush=True)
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
    for row in iter_hf_parquet_rows(
        "nielsr/funsd",
        split_prefixes=("train", "test"),
        columns=["image", "words", "bboxes", "ner_tags"],
        max_shards=10,
    ):
        if n_funsd >= target_funsd:
            break
        words = row.get("words") or []
        bboxes = row.get("bboxes") or []
        tags = row.get("ner_tags") or []
        if not words or len(words) != len(bboxes):
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue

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

        txt_freq = Counter(
            clean_phrase(" ".join(ws), 55).lower() for _, ws, _ in entities
        )
        cands: list[tuple[list[float], str]] = []
        for etype, ws, bs in entities:
            etxt = clean_phrase(" ".join(ws), 55)
            if len(etxt) < 3 or txt_freq[etxt.lower()] > 1:
                continue
            x1 = min(b[0] for b in bs) / 1000.0
            y1 = min(b[1] for b in bs) / 1000.0
            x2 = max(b[2] for b in bs) / 1000.0
            y2 = max(b[3] for b in bs) / 1000.0
            bn = valid_norm_box(x1, y1, x2, y2, min_side=0.006)
            if bn is None:
                continue
            if etype == "HEADER":
                prompt = f"Locate the form header '{etxt}' in the scanned document."
            elif etype == "QUESTION":
                prompt = f"Locate the field label '{etxt}' on the form."
            else:
                prompt = f"Locate the filled-in entry '{etxt}' on the form."
            if filt.is_text_clean(prompt):
                cands.append((bn, prompt))

        if not cands:
            continue
        img_hash = compute_rgb_sha256(img)[:16]
        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            continue

        out_path = doc_dir / f"funsd_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)

        rng.shuffle(cands)
        for bn, prompt in cands[:24]:
            if n_funsd >= target_funsd:
                break
            n_funsd += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_funsd_{n_funsd:05d}",
                    source="v8_doc_funsd",
                    image_path=str(out_path),
                    question=prompt,
                    box_norm=bn,
                    vision_token_budget=choose_vision_budget("doc", bn, img.size, rng),
                )
            )
    print(f"[PILLAR 2C] FUNSD done: {n_funsd} boxes", flush=True)

    # 2D. jordanparker6/publaynet (scientific PDF pages: tables, figures, titles, lists!)
    print(
        f"\n[PILLAR 2D] Loading jordanparker6/publaynet (target={target_publaynet}) ...",
        flush=True,
    )
    n_pl = 0
    pl_cat_counts: Counter[int] = Counter()
    pl_max_cat = {
        4: 1300,
        5: 1300,
        2: 1100,
        3: 600,
        1: 300,
    }  # table, figure, title, list, text
    for row in iter_hf_parquet_rows(
        "jordanparker6/publaynet",
        split_prefixes=("train", "validation"),
        columns=["image", "annotations"],
        max_shards=14,
        shuffle_shards=True,
        seed=202608,
        batch_size=64,
    ):
        if n_pl >= target_publaynet:
            break
        anns = row.get("annotations") or []
        if not anns:
            continue
        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue
        w_img, h_img = img.size
        if w_img < 100 or h_img < 100:
            continue

        cat_freq = Counter(int(a.get("category_id", 0)) for a in anns)
        cands: list[tuple[int, list[float], str]] = []
        for idx_a, a in enumerate(anns):
            cid = int(a.get("category_id", 0))
            if cid not in PUBLAYNET_CATS or pl_cat_counts[cid] >= pl_max_cat.get(
                cid, 500
            ):
                continue
            bb = a.get("bbox")
            if not bb or len(bb) != 4:
                continue
            x, y, bw, bh = [float(v) for v in bb]
            bn = valid_norm_box(
                x / w_img, y / h_img, (x + bw) / w_img, (y + bh) / h_img, min_side=0.008
            )
            if bn is None:
                continue
            cname = PUBLAYNET_CATS[cid]
            prompt = None
            if cat_freq[cid] == 1:
                prompt = format_box_prompt(f"the {cname}", "doc", rng)
            elif cat_freq[cid] >= 2 and cid in (4, 5, 2, 3):
                same_ys = [
                    (float(a2["bbox"][1]) / h_img, k2)
                    for k2, a2 in enumerate(anns)
                    if int(a2.get("category_id", 0)) == cid and a2.get("bbox")
                ]
                same_ys.sort()
                if same_ys[0][1] == idx_a and (same_ys[1][0] - same_ys[0][0]) >= 0.08:
                    prompt = format_box_prompt(f"the topmost {cname}", "doc", rng)
                elif (
                    same_ys[-1][1] == idx_a
                    and (same_ys[-1][0] - same_ys[-2][0]) >= 0.08
                ):
                    prompt = format_box_prompt(f"the bottommost {cname}", "doc", rng)
            if prompt and filt.is_text_clean(prompt):
                cands.append((cid, bn, prompt))

        if not cands:
            continue
        img_hash = compute_rgb_sha256(img)[:16]
        if img_hash not in seen_img_clean:
            ok, _ = filt.check_image(img=img)
            seen_img_clean[img_hash] = ok
        if not seen_img_clean[img_hash]:
            continue

        out_path = doc_dir / f"publaynet_{img_hash}.jpg"
        save_pil_image(img, out_path, max_side=1600, quality=95, sharp_text=True)

        rng.shuffle(cands)
        for cid, bn, prompt in cands[:2]:
            if n_pl >= target_publaynet:
                break
            n_pl += 1
            pl_cat_counts[cid] += 1
            results.append(
                make_box_example(
                    ex_id=f"v8_doc_pl_{n_pl:05d}",
                    source="v8_doc_publaynet",
                    image_path=str(out_path),
                    question=prompt,
                    box_norm=bn,
                    vision_token_budget=choose_vision_budget("doc", bn, img.size, rng),
                )
            )
        if n_pl > 0 and n_pl % 1500 == 0:
            print(f"  [PubLayNet] {n_pl}/{target_publaynet}", flush=True)
    print(
        f"[PILLAR 2D] PubLayNet done: {n_pl} boxes, cats={dict(pl_cat_counts)}",
        flush=True,
    )

    return results


# ===========================================================================
# PILLAR 3: REAL PHOTOS, REFERRING EXPRESSIONS, SMALL OBJECTS & HARD NEGS
# ===========================================================================


def load_refcoco_index(
    filt: JevBenchContaminationFilter, rng: random.Random
) -> dict[int, list[tuple[str, list[float], str]]]:
    """Load RefCOCO, RefCOCO+, RefCOCOg metadata indexed by clean COCO image_id!"""
    print(
        "\n[PILLAR 3] Indexing jxu124/{refcoco,refcocoplus,refcocog} metadata ...",
        flush=True,
    )
    by_img: dict[int, list[tuple[str, list[float], str]]] = defaultdict(list)
    seen_ann: set[tuple[str, int, int]] = set()
    n_blocked = 0

    for ds_name, src_tag in [
        ("jxu124/refcoco", "v8_refcoco"),
        ("jxu124/refcocoplus", "v8_refcocoplus"),
        ("jxu124/refcocog", "v8_refcocog"),
    ]:
        try:
            d = load_dataset(ds_name)
        except Exception as e:
            print(f"  [RefCOCO] WARN could not load {ds_name}: {e}", flush=True)
            continue
        cnt = 0
        for sp in d:
            for row in d[sp]:
                cid = int(row["image_id"])
                if not filt.is_coco_id_clean(cid):
                    n_blocked += 1
                    continue
                ann_id = int(row.get("ann_id", 0))
                if (src_tag, cid, ann_id) in seen_ann:
                    continue
                bbox = row.get("bbox")
                caps = row.get("captions") or []
                if not bbox or len(bbox) != 4 or not caps:
                    continue
                # Normalize using raw_image_info width/height
                try:
                    rinfo = (
                        json.loads(row["raw_image_info"])
                        if isinstance(row.get("raw_image_info"), str)
                        else {}
                    )
                    rw = float(rinfo.get("width", 0))
                    rh = float(rinfo.get("height", 0))
                except Exception:
                    rw, rh = 0.0, 0.0
                if rw <= 0 or rh <= 0:
                    continue
                # jxu124 bbox is [x1, y1, x2, y2] in pixels
                bn = valid_norm_box(
                    bbox[0] / rw,
                    bbox[1] / rh,
                    bbox[2] / rw,
                    bbox[3] / rh,
                    min_side=0.006,
                )
                if bn is None:
                    continue
                good_caps = [
                    clean_phrase(str(c), 90)
                    for c in caps
                    if len(clean_phrase(str(c), 90)) >= 3
                ]
                if not good_caps:
                    continue
                expr = rng.choice(good_caps)
                seen_ann.add((src_tag, cid, ann_id))
                by_img[cid].append((src_tag, bn, expr))
                cnt += 1
        print(f"  [RefCOCO] {ds_name}: indexed {cnt} clean annotations", flush=True)
    print(
        f"  [RefCOCO] Total unique clean COCO images indexed: {len(by_img)} (blocked_skipped={n_blocked})",
        flush=True,
    )
    return by_img


def build_photo_pillar(
    filt: JevBenchContaminationFilter,
    rng: random.Random,
    *,
    target_refcoco: int = 6500,
    target_refcocoplus: int = 6500,
    target_refcocog: int = 7000,
    target_coco_small: int = 4500,
    target_coco_spatial: int = 4000,
    target_coco_single: int = 2000,
    target_coco_neg: int = 1600,
) -> list[dict[str, Any]]:
    photo_dir = IMG_DIR / "photo"
    photo_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    ref_index = load_refcoco_index(filt, rng)
    ref_targets = {
        "v8_refcoco": target_refcoco,
        "v8_refcocoplus": target_refcocoplus,
        "v8_refcocog": target_refcocog,
    }
    ref_counts: Counter[str] = Counter()
    n_small = 0
    n_spatial = 0
    n_single = 0
    n_neg = 0
    n_rej = 0
    seen_coco_ids: set[int] = set()

    print(
        "\n[PILLAR 3] Single-pass streaming detection-datasets/coco shards for RefCOCO* + Small + Spatial + Single + HardNeg ...",
        flush=True,
    )

    for row in iter_hf_parquet_rows(
        "detection-datasets/coco",
        split_prefixes=("train", "val"),
        columns=["image_id", "image", "objects"],
        max_shards=45,
        shuffle_shards=True,
        seed=202608,
        batch_size=64,
    ):
        done_ref = all(ref_counts[k] >= v for k, v in ref_targets.items())
        if (
            done_ref
            and n_small >= target_coco_small
            and n_spatial >= target_coco_spatial
            and n_single >= target_coco_single
            and n_neg >= target_coco_neg
        ):
            break

        cid_raw = row.get("image_id")
        if cid_raw is None:
            continue
        cid = int(cid_raw)
        if cid in seen_coco_ids:
            continue
        seen_coco_ids.add(cid)

        if not filt.is_coco_id_clean(cid):
            n_rej += 1
            continue

        # Check what we can harvest from this image BEFORE decoding pixels if nothing needed!
        ref_cands_raw = ref_index.get(cid) or []
        need_ref = any(
            ref_counts[src] < ref_targets[src] for src, _, _ in ref_cands_raw
        )
        need_coco = (
            (n_small < target_coco_small)
            or (n_spatial < target_coco_spatial)
            or (n_single < target_coco_single)
            or (n_neg < target_coco_neg)
        )
        if not need_ref and not need_coco:
            continue

        img = decode_parquet_image(row.get("image"))
        if img is None:
            continue
        w_img, h_img = img.size
        if w_img < 64 or h_img < 64:
            continue

        # Prepare candidate records for this image
        img_records: list[tuple[str, str, list[float], bool]] = (
            []
        )  # (source, question, box_norm, present)

        # 3A. Referring expressions (up to 3 distinct objects across RefCOCO / RefCOCO+ / RefCOCOg)
        if need_ref:
            rc = list(ref_cands_raw)
            rng.shuffle(rc)
            used_boxes: set[tuple[int, int, int, int]] = set()
            added_ref = 0
            for src_tag, bn, expr in rc:
                if added_ref >= 3:
                    break
                if ref_counts[src_tag] >= ref_targets[src_tag]:
                    continue
                bs = box_sig(bn)
                if bs in used_boxes:
                    continue
                q = format_box_prompt(expr, "photo", rng)
                if not filt.is_text_clean(q):
                    continue
                used_boxes.add(bs)
                img_records.append((src_tag, q, bn, True))
                added_ref += 1

        # 3B. COCO small, spatial, single, and hard absent negatives
        objs = row.get("objects") or {}
        cats = objs.get("category") or []
        bboxes = objs.get("bbox") or []
        if need_coco and cats and len(cats) == len(bboxes):
            by_cat: dict[int, list[list[float]]] = defaultdict(list)
            present_cats: set[int] = set()
            for c_raw, bb in zip(cats, bboxes):
                c = int(c_raw)
                if 0 <= c < len(COCO_CATEGORIES):
                    present_cats.add(c)
                    bn = valid_norm_box(
                        bb[0] / w_img,
                        bb[1] / h_img,
                        bb[2] / w_img,
                        bb[3] / h_img,
                        min_side=0.008,
                    )
                    if bn is not None:
                        by_cat[c].append(bn)

            # Small unique object (< 0.04 area)
            if n_small < target_coco_small:
                sm_cands = []
                for c, blist in by_cat.items():
                    if len(blist) == 1:
                        b = blist[0]
                        area = (b[2] - b[0]) * (b[3] - b[1])
                        if 0.0003 <= area < 0.04:
                            q = format_box_prompt(
                                f"the {COCO_CATEGORIES[c]}", "photo", rng
                            )
                            if filt.is_text_clean(q):
                                sm_cands.append((b, q))
                if sm_cands:
                    b, q = rng.choice(sm_cands)
                    img_records.append(("v8_coco_small", q, b, True))

            # Spatial relative referring (leftmost / rightmost / topmost / bottommost / largest / smallest)
            if n_spatial < target_coco_spatial:
                sp_cands = []
                for c, blist in by_cat.items():
                    if 2 <= len(blist) <= 6:
                        cname = COCO_CATEGORIES[c]
                        cx_s = sorted(blist, key=lambda b: 0.5 * (b[0] + b[2]))
                        cy_s = sorted(blist, key=lambda b: 0.5 * (b[1] + b[3]))
                        ar_s = sorted(
                            blist, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
                        )
                        if (
                            0.5 * (cx_s[1][0] + cx_s[1][2])
                            - 0.5 * (cx_s[0][0] + cx_s[0][2])
                        ) >= 0.07:
                            sp_cands.append(
                                (
                                    cx_s[0],
                                    format_box_prompt(
                                        f"the leftmost {cname}", "photo", rng
                                    ),
                                )
                            )
                        if (
                            0.5 * (cx_s[-1][0] + cx_s[-1][2])
                            - 0.5 * (cx_s[-2][0] + cx_s[-2][2])
                        ) >= 0.07:
                            sp_cands.append(
                                (
                                    cx_s[-1],
                                    format_box_prompt(
                                        f"the rightmost {cname}", "photo", rng
                                    ),
                                )
                            )
                        if (
                            0.5 * (cy_s[1][1] + cy_s[1][3])
                            - 0.5 * (cy_s[0][1] + cy_s[0][3])
                        ) >= 0.07:
                            sp_cands.append(
                                (
                                    cy_s[0],
                                    format_box_prompt(
                                        f"the topmost {cname}", "photo", rng
                                    ),
                                )
                            )
                        if (
                            0.5 * (cy_s[-1][1] + cy_s[-1][3])
                            - 0.5 * (cy_s[-2][1] + cy_s[-2][3])
                        ) >= 0.07:
                            sp_cands.append(
                                (
                                    cy_s[-1],
                                    format_box_prompt(
                                        f"the bottommost {cname}", "photo", rng
                                    ),
                                )
                            )
                        a_big = (ar_s[-1][2] - ar_s[-1][0]) * (
                            ar_s[-1][3] - ar_s[-1][1]
                        )
                        a_sec = (ar_s[-2][2] - ar_s[-2][0]) * (
                            ar_s[-2][3] - ar_s[-2][1]
                        )
                        if a_sec > 1e-5 and (a_big / a_sec) >= 2.0:
                            sp_cands.append(
                                (
                                    ar_s[-1],
                                    format_box_prompt(
                                        f"the largest {cname}", "photo", rng
                                    ),
                                )
                            )
                sp_cands = [(b, q) for b, q in sp_cands if filt.is_text_clean(q)]
                if sp_cands:
                    b, q = rng.choice(sp_cands)
                    img_records.append(("v8_coco_spatial", q, b, True))

            # Clean single medium/large object
            if n_single < target_coco_single and not need_ref and rng.random() < 0.35:
                sg_cands = []
                for c, blist in by_cat.items():
                    if len(blist) == 1:
                        b = blist[0]
                        area = (b[2] - b[0]) * (b[3] - b[1])
                        if 0.04 <= area <= 0.75:
                            q = format_box_prompt(
                                f"the {COCO_CATEGORIES[c]}", "photo", rng
                            )
                            if filt.is_text_clean(q):
                                sg_cands.append((b, q))
                if sg_cands:
                    b, q = rng.choice(sg_cands)
                    img_records.append(("v8_coco_single", q, b, True))

            # Hard scene-coherent absent negative box (strictly 0 instances in exhaustive COCO annotations!)
            if n_neg < target_coco_neg and present_cats and rng.random() < 0.14:
                neg_pool: list[int] = []
                for pc in present_cats:
                    for cand_neg in COCO_COOCCUR.get(pc, []):
                        if cand_neg not in present_cats:
                            neg_pool.append(cand_neg)
                if neg_pool:
                    nc = rng.choice(neg_pool)
                    q_neg = format_box_prompt(
                        f"the {COCO_CATEGORIES[nc]}", "photo", rng
                    )
                    if filt.is_text_clean(q_neg):
                        img_records.append(
                            ("v8_coco_neg", q_neg, [0.0, 0.0, 0.0, 0.0], False)
                        )

        if not img_records:
            continue

        # Strict ImageJevBench contamination check (COCO ID + RGB SHA-256 + dHash <= 6)!
        ok, _ = filt.check_image(img=img, coco_id=cid)
        if not ok:
            n_rej += 1
            continue

        ihash = compute_rgb_sha256(img)[:14]
        out_path = photo_dir / f"coco_{cid}_{ihash}.jpg"
        save_pil_image(img, out_path, max_side=1024, quality=92, sharp_text=False)

        for src_tag, q, bn, pres in img_records:
            if src_tag in ref_targets:
                if ref_counts[src_tag] >= ref_targets[src_tag]:
                    continue
                ref_counts[src_tag] += 1
                eid = f"{src_tag}_{ref_counts[src_tag]:05d}"
            elif src_tag == "v8_coco_small":
                if n_small >= target_coco_small:
                    continue
                n_small += 1
                eid = f"v8_coco_sm_{n_small:05d}"
            elif src_tag == "v8_coco_spatial":
                if n_spatial >= target_coco_spatial:
                    continue
                n_spatial += 1
                eid = f"v8_coco_sp_{n_spatial:05d}"
            elif src_tag == "v8_coco_single":
                if n_single >= target_coco_single:
                    continue
                n_single += 1
                eid = f"v8_coco_sg_{n_single:05d}"
            elif src_tag == "v8_coco_neg":
                if n_neg >= target_coco_neg:
                    continue
                n_neg += 1
                eid = f"v8_coco_neg_{n_neg:05d}"
            else:
                continue

            results.append(
                make_box_example(
                    ex_id=eid,
                    source=src_tag,
                    image_path=str(out_path),
                    question=q,
                    box_norm=bn,
                    vision_token_budget=(
                        choose_vision_budget("photo", bn, img.size, rng)
                        if pres
                        else 560
                    ),
                    present=pres,
                )
            )

        tot_p3 = sum(ref_counts.values()) + n_small + n_spatial + n_single + n_neg
        if tot_p3 > 0 and tot_p3 % 4000 < len(img_records):
            print(
                f"  [COCO/Ref] ref={dict(ref_counts)} small={n_small}/{target_coco_small} "
                f"spatial={n_spatial}/{target_coco_spatial} single={n_single}/{target_coco_single} "
                f"neg={n_neg}/{target_coco_neg} rej={n_rej}",
                flush=True,
            )

    print(
        f"[PILLAR 3] Done! ref={dict(ref_counts)} small={n_small} spatial={n_spatial} "
        f"single={n_single} neg={n_neg} rej={n_rej}",
        flush=True,
    )
    return results


# ===========================================================================
# ZERO-LEAKAGE STRATIFIED SPLIT (STRICTLY BY DECODED IMAGE RGB SHA-256!)
# ===========================================================================


def split_by_image_rgb_hash(
    records: list[dict[str, Any]],
    filt: JevBenchContaminationFilter,
    val_ratio: float = 0.06,
    seed: int = 202608,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify saved files on disk (post-JPEG dHash/SHA-256) and group by decoded RGB SHA-256 for 0% leakage."""
    print(
        "\n[SPLIT] Verifying saved files (post-JPEG dHash/SHA-256) & computing RGB SHA-256 ...",
        flush=True,
    )
    unique_paths = sorted(
        {str(Path(r["image_path"]).resolve()) for r in records if r.get("image_path")}
    )

    def _inspect_path(p_str: str) -> tuple[str, bool, str, str]:
        p = Path(p_str)
        if not p.exists():
            return p_str, False, "missing", ""
        fsha = compute_file_sha256(p)
        if fsha in filt.file_sha256s:
            return p_str, False, f"file_sha256:{fsha[:12]}", ""
        with Image.open(p) as im:
            im.load()
            rsha = compute_rgb_sha256(im)
            if rsha in filt.rgb_sha256s:
                return p_str, False, f"rgb_sha256:{rsha[:12]}", rsha
            dh = compute_dhash(im)
            for ref_name, ref_dh in filt.dhashes:
                dist = hamming64(dh, ref_dh)
                if dist <= filt.dhash_threshold:
                    return p_str, False, f"dhash:{ref_name}:dist={dist}", rsha
        return p_str, True, "ok", rsha

    path_to_rgb: dict[str, str] = {}
    purged_paths: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for p_str, ok, reason, rsha in pool.map(_inspect_path, unique_paths):
            if ok:
                path_to_rgb[p_str] = rsha
            else:
                purged_paths.append((p_str, reason))
                try:
                    Path(p_str).unlink(missing_ok=True)
                except Exception:
                    pass

    if purged_paths:
        print(
            f"[SPLIT] Purged {len(purged_paths)} post-JPEG contaminated/near-dup image(s): {purged_paths[:5]}",
            flush=True,
        )

    by_rgb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_dropped = 0
    for r in records:
        p = str(Path(r["image_path"]).resolve())
        rsha = path_to_rgb.get(p)
        if not rsha:
            n_dropped += 1
            continue
        by_rgb[rsha].append(r)
    if n_dropped:
        print(
            f"[SPLIT] Dropped {n_dropped} records belonging to purged images.",
            flush=True,
        )

    src_to_rgbs: dict[str, list[str]] = defaultdict(list)
    for rgb_h, grp in by_rgb.items():
        # Primary source for stratification
        prim_src = Counter(g["source"] for g in grp).most_common(1)[0][0]
        src_to_rgbs[prim_src].append(rgb_h)

    rng = random.Random(seed)
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for src, rgb_keys in sorted(src_to_rgbs.items()):
        rng.shuffle(rgb_keys)
        n_val = (
            max(1, int(round(len(rgb_keys) * val_ratio))) if len(rgb_keys) >= 10 else 0
        )
        val_set = set(rgb_keys[:n_val])
        for rk in rgb_keys:
            if rk in val_set:
                val_recs.extend(by_rgb[rk])
            else:
                train_recs.extend(by_rgb[rk])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    return train_recs, val_recs


# ===========================================================================
# STANDALONE STRICT ZERO-CONTAMINATION AUDITOR & LOADER CHECK
# ===========================================================================


def audit_v8_box_dataset(
    data_dir: Path, out_json: Path, dhash_threshold: int = 6
) -> dict[str, Any]:
    """Independently verify 0% JevBench contamination, 0 invalid boxes, 0 missing files, 0 train/val leakage."""
    print(
        "\n[AUDIT] Running standalone strict zero-contamination audit on data/quartz_v8_box ...",
        flush=True,
    )
    filt = JevBenchContaminationFilter(dhash_threshold=dhash_threshold)
    jsonl_files = ["train_v8_box.jsonl", "val_v8_box.jsonl"]

    report: dict[str, Any] = {
        "reference": filt.reference_summary(),
        "files": {},
        "totals": {
            "total_records": 0,
            "positive_boxes": 0,
            "negative_absent_boxes": 0,
            "unique_image_paths_audited": 0,
            "unique_rgb_hashes_audited": 0,
            "text_12gram_overlaps": 0,
            "coco_id_overlaps": 0,
            "file_sha256_overlaps": 0,
            "rgb_sha256_overlaps": 0,
            "dhash_near_dup_overlaps": 0,
            "missing_image_files": 0,
            "invalid_boxes": 0,
            "train_val_image_path_leakage": 0,
            "train_val_image_rgb_leakage": 0,
            "load_examples_jsonl_verified": False,
        },
        "vision_token_budget_distribution": Counter(),
        "box_area_distribution": {
            "<0.005": 0,
            "0.005-0.02": 0,
            "0.02-0.04": 0,
            "0.04-0.15": 0,
            "0.15-0.40": 0,
            ">=0.40": 0,
        },
        "overlap_samples": [],
        "passed": False,
    }

    # Cache per resolved path -> (ok, reason, rgb_sha256), precomputed in parallel across all unique files!
    all_rows_by_file: dict[str, list[dict[str, Any]]] = {}
    unique_existing_paths: set[str] = set()
    for fname in jsonl_files:
        fpath = data_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected dataset file: {fpath}")
        rows_f = read_jsonl(fpath)
        all_rows_by_file[fname] = rows_f
        for row in rows_f:
            ips = row.get("image_path")
            if ips and Path(ips).exists():
                unique_existing_paths.add(str(Path(ips).resolve()))

    def _audit_one_image(key: str) -> tuple[str, bool, str, str]:
        ipath = Path(key)
        ok = True
        reason = "ok"
        for s_chk in (ipath.name, key):
            for cid_s in extract_coco_ids_from_str(s_chk):
                if not filt.is_coco_id_clean(cid_s):
                    ok, reason = False, f"coco_id_blocked:{cid_s}"
                    break
            if not ok:
                break
        fsha = compute_file_sha256(ipath)
        if ok and fsha in filt.file_sha256s:
            ok, reason = False, f"file_sha256_match:{fsha[:12]}"
        with Image.open(ipath) as im:
            im.load()
            rsha = compute_rgb_sha256(im)
            if ok and rsha in filt.rgb_sha256s:
                ok, reason = False, f"rgb_sha256_match:{rsha[:12]}"
            if ok:
                dh = compute_dhash(im)
                for ref_name, ref_dh in filt.dhashes:
                    dist = hamming64(dh, ref_dh)
                    if dist <= filt.dhash_threshold:
                        ok, reason = False, f"dhash_match:{ref_name}:dist={dist}"
                        break
        return key, ok, reason, rsha

    img_cache: dict[str, tuple[bool, str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for key, ok, reason, rsha in pool.map(
            _audit_one_image, sorted(unique_existing_paths)
        ):
            img_cache[key] = (ok, reason, rsha)

    train_paths: set[str] = set()
    val_paths: set[str] = set()
    train_rgbs: set[str] = set()
    val_rgbs: set[str] = set()

    for fname in jsonl_files:
        by_source: Counter[str] = Counter()
        n_rows = 0
        n_text_ov = 0
        n_img_ov = 0
        n_invalid_box = 0
        file_paths: set[str] = set()

        for row in all_rows_by_file[fname]:
            n_rows += 1
            report["totals"]["total_records"] += 1
            src = str(row.get("source") or "unknown")
            by_source[src] += 1
            report["vision_token_budget_distribution"][
                str(row.get("vision_token_budget", 560))
            ] += 1

            # 1. Text 12-gram check
            full_txt = extract_example_text(row)
            ov = filt.text_overlap_count(full_txt)
            if ov > 0:
                n_text_ov += 1
                report["totals"]["text_12gram_overlaps"] += 1
                if len(report["overlap_samples"]) < 20:
                    report["overlap_samples"].append(
                        {
                            "file": fname,
                            "id": row.get("id"),
                            "type": "text_12gram",
                            "count": ov,
                        }
                    )

            # 2. Box validity & area distribution
            btargets = row.get("box_targets") or {}
            bpres = row.get("box_present") or {}
            if not btargets:
                n_invalid_box += 1
            for bk, box in btargets.items():
                if not bpres.get(bk, True):
                    report["totals"]["negative_absent_boxes"] += 1
                    continue
                report["totals"]["positive_boxes"] += 1
                if not isinstance(box, list) or len(box) != 4:
                    n_invalid_box += 1
                    continue
                x1, y1, x2, y2 = [float(c) for c in box]
                w, h = x2 - x1, y2 - y1
                if not (
                    0.0 <= x1 < x2 <= 1.0001
                    and 0.0 <= y1 < y2 <= 1.0001
                    and w >= 0.004
                    and h >= 0.004
                ):
                    n_invalid_box += 1
                area = max(0.0, w) * max(0.0, h)
                if area < 0.005:
                    report["box_area_distribution"]["<0.005"] += 1
                elif area < 0.02:
                    report["box_area_distribution"]["0.005-0.02"] += 1
                elif area < 0.04:
                    report["box_area_distribution"]["0.02-0.04"] += 1
                elif area < 0.15:
                    report["box_area_distribution"]["0.04-0.15"] += 1
                elif area < 0.40:
                    report["box_area_distribution"]["0.15-0.40"] += 1
                else:
                    report["box_area_distribution"][">=0.40"] += 1

            # 3. Image & COCO ID checks (strictly against ALL 437 blocked IDs!)
            ipath_str = row.get("image_path")
            if not ipath_str:
                report["totals"]["missing_image_files"] += 1
                n_img_ov += 1
                continue
            ipath = Path(ipath_str)
            if not ipath.exists():
                report["totals"]["missing_image_files"] += 1
                n_img_ov += 1
                continue
            key = str(ipath.resolve())
            file_paths.add(key)

            ok, reason, rsha = img_cache[key]
            if ok and row.get("id"):
                for cid_s in extract_coco_ids_from_str(str(row["id"])):
                    if not filt.is_coco_id_clean(cid_s):
                        ok, reason = False, f"coco_id_blocked:{cid_s}"
                        break

            if fname == "train_v8_box.jsonl":
                train_paths.add(key)
                train_rgbs.add(rsha)
            else:
                val_paths.add(key)
                val_rgbs.add(rsha)

            if not ok:
                n_img_ov += 1
                if reason.startswith("coco_id"):
                    report["totals"]["coco_id_overlaps"] += 1
                elif reason.startswith("file_sha256"):
                    report["totals"]["file_sha256_overlaps"] += 1
                elif reason.startswith("rgb_sha256"):
                    report["totals"]["rgb_sha256_overlaps"] += 1
                elif reason.startswith("dhash"):
                    report["totals"]["dhash_near_dup_overlaps"] += 1
                if len(report["overlap_samples"]) < 20:
                    report["overlap_samples"].append(
                        {
                            "file": fname,
                            "id": row.get("id"),
                            "image": ipath_str,
                            "reason": reason,
                        }
                    )

        report["totals"]["invalid_boxes"] += n_invalid_box
        report["files"][fname] = {
            "count": n_rows,
            "unique_images": len(file_paths),
            "text_12gram_overlaps": n_text_ov,
            "image_overlaps": n_img_ov,
            "invalid_boxes": n_invalid_box,
            "by_source": dict(sorted(by_source.items())),
        }

    report["vision_token_budget_distribution"] = dict(
        report["vision_token_budget_distribution"]
    )
    report["totals"]["unique_image_paths_audited"] = len(img_cache)
    report["totals"]["unique_rgb_hashes_audited"] = len(train_rgbs | val_rgbs)
    report["totals"]["train_val_image_path_leakage"] = len(train_paths & val_paths)
    report["totals"]["train_val_image_rgb_leakage"] = len(train_rgbs & val_rgbs)

    # 4. Verify exact Quartz DecisionExample schema via `load_examples_jsonl`
    try:
        from eval_harness import load_examples_jsonl  # noqa: E402

        tr_ex = load_examples_jsonl(data_dir / "train_v8_box.jsonl")
        va_ex = load_examples_jsonl(data_dir / "val_v8_box.jsonl")
        ok_load = (
            len(tr_ex) == report["files"]["train_v8_box.jsonl"]["count"]
            and len(va_ex) == report["files"]["val_v8_box.jsonl"]["count"]
            and all(bool(ex.box_targets) and bool(ex.image_path) for ex in tr_ex)
            and all(bool(ex.box_targets) and bool(ex.image_path) for ex in va_ex)
        )
        report["totals"]["load_examples_jsonl_verified"] = bool(ok_load)
        print(
            f"[AUDIT] load_examples_jsonl verified: {ok_load} (train={len(tr_ex)}, val={len(va_ex)})",
            flush=True,
        )
    except Exception as e:
        print(f"[AUDIT] ERROR in load_examples_jsonl: {e}", flush=True)
        report["totals"]["load_examples_jsonl_verified"] = False

    t = report["totals"]
    report["passed"] = (
        t["text_12gram_overlaps"] == 0
        and t["coco_id_overlaps"] == 0
        and t["file_sha256_overlaps"] == 0
        and t["rgb_sha256_overlaps"] == 0
        and t["dhash_near_dup_overlaps"] == 0
        and t["missing_image_files"] == 0
        and t["invalid_boxes"] == 0
        and t["train_val_image_path_leakage"] == 0
        and t["train_val_image_rgb_leakage"] == 0
        and t["load_examples_jsonl_verified"] is True
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ===========================================================================
# MAIN ENTRYPOINT
# ===========================================================================


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build & audit Quartz v8 zero-contamination high-res box dataset."
    )
    ap.add_argument("--seed", type=int, default=202608)
    ap.add_argument("--val-ratio", type=float, default=0.06)
    ap.add_argument(
        "--pillar",
        choices=["all", "ui", "doc", "photo", "assemble", "audit"],
        default="all",
    )
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    V8_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    filt = JevBenchContaminationFilter(dhash_threshold=6)
    print(
        "[INIT] Loaded JevBench contamination reference:",
        json.dumps(filt.reference_summary()),
        flush=True,
    )

    ui_cache = CACHE_DIR / "pillar_ui.jsonl"
    doc_cache = CACHE_DIR / "pillar_doc.jsonl"
    photo_cache = CACHE_DIR / "pillar_photo.jsonl"

    if args.pillar in ("all", "ui"):
        if ui_cache.exists() and not args.force_rebuild:
            print(f"[CACHE] Reusing {ui_cache}", flush=True)
        else:
            ui_rows = build_ui_pillar(filt, random.Random(args.seed + 1))
            write_jsonl(ui_cache, ui_rows)
            print(f"[CACHE] Saved {len(ui_rows)} UI boxes -> {ui_cache}", flush=True)
            gc.collect()

    if args.pillar in ("all", "doc"):
        if doc_cache.exists() and not args.force_rebuild:
            print(f"[CACHE] Reusing {doc_cache}", flush=True)
        else:
            doc_rows = build_doc_pillar(filt, random.Random(args.seed + 2))
            write_jsonl(doc_cache, doc_rows)
            print(f"[CACHE] Saved {len(doc_rows)} Doc boxes -> {doc_cache}", flush=True)
            gc.collect()

    if args.pillar in ("all", "photo"):
        if photo_cache.exists() and not args.force_rebuild:
            print(f"[CACHE] Reusing {photo_cache}", flush=True)
        else:
            photo_rows = build_photo_pillar(filt, random.Random(args.seed + 3))
            write_jsonl(photo_cache, photo_rows)
            print(
                f"[CACHE] Saved {len(photo_rows)} Photo/Ref/Small boxes -> {photo_cache}",
                flush=True,
            )
            gc.collect()

    if args.pillar in ("all", "assemble"):
        all_rows: list[dict[str, Any]] = []
        for cp in (ui_cache, doc_cache, photo_cache):
            if cp.exists():
                part = read_jsonl(cp)
                print(f"[ASSEMBLE] Loaded {len(part)} rows from {cp.name}", flush=True)
                all_rows.extend(part)
        if not all_rows:
            raise RuntimeError("No pillar cache files found to assemble!")

        train_rows, val_rows = split_by_image_rgb_hash(
            all_rows, filt, val_ratio=args.val_ratio, seed=args.seed
        )
        write_jsonl(V8_DIR / "train_v8_box.jsonl", train_rows)
        write_jsonl(V8_DIR / "val_v8_box.jsonl", val_rows)
        print(
            f"[ASSEMBLE] Wrote train_v8_box={len(train_rows)}, val_v8_box={len(val_rows)} (total={len(all_rows)})",
            flush=True,
        )

    if args.pillar in ("all", "assemble", "audit"):
        report = audit_v8_box_dataset(
            V8_DIR, V8_DIR / "dataset_v8_box_audit.json", dhash_threshold=6
        )
        elapsed = time.perf_counter() - t0
        print(
            f"\n[DONE] Completed in {elapsed:.1f}s | PASSED={report['passed']}",
            flush=True,
        )
        print(json.dumps(report["totals"], indent=2), flush=True)
        if not report["passed"]:
            print(
                "CONTAMINATION / VALIDATION FAILURE:",
                json.dumps(report["overlap_samples"][:10], indent=2),
                flush=True,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
