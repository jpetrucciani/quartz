#!/usr/bin/env python3
"""Append 2,500 tight `ShowUI-web` + 2,500 OCR-anchored `DocLayNet-v1.1` regions into `data/quartz_v11_box/`.

Strictly enforces `JevBenchContaminationFilter` (0 COCO IDs, 0 SHA-256, 0 RGB SHA-256, 0 dHash<=6, 0 12-gram)
and 0 train/val image overlap. Calls `os._exit(0)` after flushing to avoid HF streaming socket teardown hang.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from datasets import load_dataset
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
from audit_v5_contamination import (
    JevBenchContaminationFilter,
    compute_rgb_sha256,
)  # noqa: E402
from curate_v11_box_data import (  # noqa: E402
    DOCLAYNET_CATS,
    IMG_DIR,
    V11_DIR,
    clean_phrase,
    make_box_row,
    save_resized_jpg,
    valid_box,
)


def main() -> None:
    rng = random.Random(20261209)
    filt = JevBenchContaminationFilter()

    tr_path = V11_DIR / "train_v11_box.jsonl"
    va_path = V11_DIR / "val_v11_box.jsonl"
    v11_train = [json.loads(l) for l in tr_path.read_text().splitlines() if l.strip()]
    v11_val = [json.loads(l) for l in va_path.read_text().splitlines() if l.strip()]
    val_img_paths = {r["image_path"] for r in v11_val if r.get("image_path")}
    train_img_paths = {r["image_path"] for r in v11_train if r.get("image_path")}

    new_rows: list[tuple[str, dict[str, Any]]] = []
    seen_img_clean: dict[str, tuple[bool, Path]] = {}
    stats = Counter()

    # 1. Stream ShowUI-web (accept all tight non-container elements with unique instruction!)
    print(
        "Streaming showlab/ShowUI-web (target: 2,500 tight web widgets)...", flush=True
    )
    ds_web = load_dataset("showlab/ShowUI-web", split="train", streaming=True)
    got_web = 0
    for row in ds_web:
        if got_web >= 2500:
            break
        img = row.get("image")
        instrs = row.get("instruction") or []
        bboxes = row.get("bbox") or []
        types = row.get("type") or []
        if img is None or not isinstance(instrs, list) or not isinstance(bboxes, list):
            continue
        if not isinstance(types, list) or len(types) != len(instrs):
            types = ["element"] * len(instrs)
        cnt_ins = Counter(clean_phrase(str(x)).lower() for x in instrs)
        cands = []
        for ins, bb, tp in zip(instrs, bboxes, types):
            ph = clean_phrase(str(ins))
            if len(ph) < 4 or cnt_ins[ph.lower()] != 1:
                continue
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                bb_f = [float(x) for x in bb]
                if valid_box(bb_f, max_area=0.055, max_aspect=14.0):
                    tp_clean = clean_phrase(str(tp or "element")).lower()
                    if tp_clean in (
                        "",
                        "generic",
                        "none",
                        "div",
                        "webarea",
                        "rootwebarea",
                    ):
                        tp_clean = "element"
                    cands.append((ph, bb_f, tp_clean))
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
        for ph, bb_f, tp_clean in cands[:2]:
            if got_web >= 2500:
                break
            q = (
                f"Locate '{ph}'."
                if tp_clean in ("listitem", "statictext", "element")
                else f"Locate the '{ph}' {tp_clean}."
            )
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
    print(f"  Added {got_web} ShowUI-web rows.", flush=True)

    # 2. Stream DocLayNet-v1.1 (pdf_cells[i] is the list of OCR cells for bboxes[i]!)
    print(
        "Streaming ds4sd/DocLayNet-v1.1 (target: 2,500 OCR-anchored doc regions)...",
        flush=True,
    )
    ds_doc = load_dataset("ds4sd/DocLayNet-v1.1", split="train", streaming=True)
    got_doc = 0
    for row in ds_doc:
        if got_doc >= 2500:
            break
        img = row.get("image")
        bboxes = row.get("bboxes") or []
        cat_ids = row.get("category_id") or []
        pdf_cells = row.get("pdf_cells") or []
        if img is None or not bboxes or len(pdf_cells) != len(bboxes):
            continue
        iw, ih = img.size
        meta = row.get("metadata") or {}
        pw = float(meta.get("coco_width") or iw)
        ph_img = float(meta.get("coco_height") or ih)
        doc_cands = []
        for bb, cid, cells in zip(bboxes, cat_ids, pdf_cells):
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
            if (
                not isinstance(bb, (list, tuple))
                or len(bb) != 4
                or not isinstance(cells, list)
            ):
                continue
            bx1, by1, bw, bh = [float(v) for v in bb]
            if bw <= 4 or bh <= 4:
                continue
            nbox = [bx1 / pw, by1 / ph_img, (bx1 + bw) / pw, (by1 + bh) / ph_img]
            if not valid_box(nbox, max_area=0.45, max_aspect=18.0):
                continue
            texts = [
                str(c.get("text", "")).strip()
                for c in cells
                if isinstance(c, dict) and c.get("text")
            ]
            snip = clean_phrase(" ".join(texts))
            if len(snip) < 6:
                continue
            if len(snip) > 65:
                snip = snip[:65].rsplit(" ", 1)[0].strip()
            if len(snip) < 6:
                continue
            doc_cands.append((cname, snip, nbox))
        if not doc_cands:
            continue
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
            q = (
                f"Locate the table containing '{snip}'."
                if cname == "table"
                else f"Locate the {cname} '{snip}'."
            )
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
    print(f"  Added {got_doc} DocLayNet-v1.1 OCR rows.", flush=True)

    # Split strictly by rsha (94% train / 6% val) with zero image overlap!
    new_rshas = sorted({h for h, _ in new_rows})
    rng.shuffle(new_rshas)
    val_rshas = set(new_rshas[: max(1, int(len(new_rshas) * 0.06))])

    for h, r in new_rows:
        ip = r["image_path"]
        if ip in val_img_paths:
            v11_val.append(r)
        elif ip in train_img_paths:
            v11_train.append(r)
        elif h in val_rshas:
            v11_val.append(r)
            val_img_paths.add(ip)
        else:
            v11_train.append(r)
            train_img_paths.add(ip)

    rng.shuffle(v11_train)
    tr_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v11_train) + "\n",
        encoding="utf-8",
    )
    va_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v11_val) + "\n",
        encoding="utf-8",
    )

    audit = {
        "train_total": len(v11_train),
        "val_total": len(v11_val),
        "appended_stats": dict(stats),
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
    assert audit["train_val_image_overlap"] == 0, "Train/val overlap!"
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
