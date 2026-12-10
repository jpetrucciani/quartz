#!/usr/bin/env python3
"""Curator #1: Noise-Purged, Quote-Fixed, High-Specificity Vision Box Dataset (`data/quartz_v10_box_clean/`).

Fixes the 5,542+ noisy/ambiguous rows uncovered by `audit_data_quality.py` in `data/quartz_v8_box/train_v8_box.jsonl`:
  1. Drops negative `[0,0,0,0]` boxes, degenerate slivers (`w < 0.008` or `h < 0.008` or aspect > 25:1),
     near-full-image boxes (`area > 0.80`), and short `<= 3`-char targets.
  2. Drops ambiguous generic layout labels (`"the table"`, `"the figure"`, `"the text paragraph"`, `"the list"`,
     `"the caption"`, etc.) that lack quotes or spatial disambiguators (`topmost/bottommost/leftmost/rightmost`).
  3. Drops contradictory `(image_path, target)` rows pointing to distinct GT boxes.
  4. Cleans broken single quotes (`'The Rustbelt`), double periods (`..`), and malformed `. in the interface.` suffixes.
  5. Outputs clean `train_v10_box_clean.jsonl` + `val_v10_box_clean.jsonl` + quality audit report.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
IN_DIR = QUARTZ_ROOT / "data" / "quartz_v8_box"
OUT_DIR = QUARTZ_ROOT / "data" / "quartz_v10_box_clean"

GENERIC_AMBIGUOUS = {
    "text",
    "text paragraph",
    "paragraph",
    "button",
    "icon",
    "link",
    "image",
    "box",
    "section",
    "section header",
    "title",
    "header",
    "footer",
    "table",
    "list",
    "list item",
    "figure",
    "picture",
    "caption",
    "label",
    "field",
    "item",
    "element",
    "widget",
    "input",
    "menu",
    "tab",
    "footnote",
    "page header",
    "page footer",
}
SPATIAL_CUES = (
    "top",
    "bottom",
    "left",
    "right",
    "upper",
    "lower",
    "first",
    "second",
    "third",
    "last",
    "largest",
    "smallest",
    "main",
    "center",
    "middle",
    "next to",
    "above",
    "below",
)


def clean_question_to_target(q: str) -> str:
    s = (q or "").strip()
    s = re.sub(r"^(locate|find|detect)\s+(the\s+ui\s+element:\s*)?", "", s, flags=re.I)
    s = re.sub(
        r"\.?\s+(in the image|in the photo|on screen|in the screenshot|in the interface|in the document|on the page|on the receipt|on the form)\.?$",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"\.\.+", ".", s).strip(" .")
    # Fix unbalanced single quotes like `'The Rustbelt` -> `'The Rustbelt'`
    if s.count("'") == 1:
        s = s.replace("'", "")
    if s.count('"') == 1:
        s = s.replace('"', "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_ambiguous_target(target: str, src: str) -> bool:
    tl = target.lower().strip()
    tl_no_art = re.sub(r"^(the|a|an)\s+", "", tl).strip()
    if len(tl_no_art) <= 3:
        return True
    # Drop pure generic layout names unless they have quoted text or spatial qualifiers
    has_quote = ("'" in target) or ('"' in target)
    has_spatial = any(c in tl for c in SPATIAL_CUES)
    if (tl_no_art in GENERIC_AMBIGUOUS) and not has_quote and not has_spatial:
        return True
    # In PubLayNet specifically, non-disambiguated layout labels are almost always multi-instance
    if "publaynet" in src.lower() and not has_quote and not has_spatial:
        return True
    return False


def filter_split(in_path: Path, out_path: Path) -> dict:
    stats = Counter()
    kept_rows = []
    img_target_boxes: dict[tuple[str, str], set[tuple[float, float, float, float]]] = (
        defaultdict(set)
    )

    raw_rows = []
    with in_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            stats["input_total"] += 1
            row = json.loads(line)
            src = str(row.get("source", ""))
            flds = [f for f in row.get("schema_fields", []) if f.get("type") == "box"]
            if not flds:
                stats["drop_no_box_field"] += 1
                continue
            fid = flds[0]["id"]
            if not row.get("box_present", {}).get(fid, True):
                stats["drop_negative"] += 1
                continue
            bt = row.get("box_targets", {}).get(fid)
            if not bt or len(bt) != 4:
                stats["drop_missing_target"] += 1
                continue
            img_p = str(row.get("image_path") or "")
            if not img_p or not Path(img_p).exists():
                stats["drop_missing_img"] += 1
                continue
            x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bt]
            w, h = x2 - x1, y2 - y1
            area = w * h
            if w < 0.008 or h < 0.008 or max(w / max(h, 1e-6), h / max(w, 1e-6)) > 25.0:
                stats["drop_sliver_or_aspect"] += 1
                continue
            if area > 0.80:
                stats["drop_near_full"] += 1
                continue
            target = clean_question_to_target(str(flds[0].get("question", "")))
            if is_ambiguous_target(target, src):
                stats["drop_ambiguous_or_short"] += 1
                continue
            # Store cleaned canonical question
            row["schema_fields"][0]["question"] = f"Locate {target}."
            row["box_targets"][fid] = [
                round(x1, 5),
                round(y1, 5),
                round(x2, 5),
                round(y2, 5),
            ]
            key = (img_p, target.lower())
            img_target_boxes[key].add(
                (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2))
            )
            raw_rows.append((key, row))

    by_src = Counter()
    with out_path.open("w", encoding="utf-8") as out_f:
        for key, row in raw_rows:
            if len(img_target_boxes[key]) > 1:
                stats["drop_contradictory_multi_gt"] += 1
                continue
            kept_rows.append(row)
            by_src[str(row.get("source", ""))] += 1
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats["kept_total"] = len(kept_rows)
    return {"stats": dict(stats), "by_source": dict(by_src.most_common())}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr = filter_split(
        IN_DIR / "train_v8_box.jsonl", OUT_DIR / "train_v10_box_clean.jsonl"
    )
    va = filter_split(IN_DIR / "val_v8_box.jsonl", OUT_DIR / "val_v10_box_clean.jsonl")
    rep = {"train": tr, "val": va}
    (OUT_DIR / "clean_audit.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8"
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
