#!/usr/bin/env python3
"""Deep Quantitative Data-Quality Audit of Quartz v8 Vision Box & v6 Hard Text/CoT Corpora."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]


def audit_box_dataset(path: Path) -> dict:
    total = 0
    by_src = Counter()
    area_hist = Counter()
    tiny_slivers = 0
    near_full = 0
    vague_q = 0
    short_q = 0
    img_q_boxes: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    vague_examples = Counter()

    generic_words = {
        "text",
        "button",
        "icon",
        "link",
        "image",
        "box",
        "paragraph",
        "section",
        "title",
        "header",
        "footer",
        "table",
        "list",
        "figure",
        "caption",
        "label",
        "field",
        "item",
        "element",
        "widget",
        "input",
        "menu",
        "tab",
        "div",
        "span",
    }

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            src = str(row.get("source", "unknown"))
            by_src[src] += 1
            flds = [f for f in row.get("schema_fields", []) if f.get("type") == "box"]
            if not flds:
                continue
            fid = flds[0]["id"]
            q = str(flds[0].get("question", "")).strip()
            bt = row.get("box_targets", {}).get(fid)
            if not bt or len(bt) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bt]
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            area = w * h
            asp = max(w / max(h, 1e-6), h / max(w, 1e-6))
            if w < 0.006 or h < 0.006 or asp > 35.0:
                tiny_slivers += 1
            if area > 0.80:
                near_full += 1
            if area < 0.01:
                area_hist["<1% (tiny)"] += 1
            elif area < 0.04:
                area_hist["1-4% (small)"] += 1
            elif area < 0.16:
                area_hist["4-16% (med)"] += 1
            elif area < 0.50:
                area_hist["16-50% (large)"] += 1
            else:
                area_hist[">=50% (huge)"] += 1

            # Clean phrase check
            t = re.sub(r"^(locate|find|detect)\s+", "", q, flags=re.I)
            t = re.sub(
                r"\s+(in the image|in the photo|on screen|in the screenshot)\.?$",
                "",
                t,
                flags=re.I,
            ).strip(" .\"'")
            tl = t.lower()
            if len(tl) <= 3:
                short_q += 1
            if tl in generic_words or re.fullmatch(
                r"(the\s+|a\s+|an\s+)?(" + "|".join(generic_words) + r")", tl
            ):
                vague_q += 1
                vague_examples[tl] += 1
            img_p = str(row.get("image_path", ""))
            img_q_boxes[(img_p, tl)].append(
                (round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3))
            )

    ambiguous_multi_gt = 0
    ambiguous_rows = 0
    for key, bxs in img_q_boxes.items():
        if len(bxs) > 1:
            # Check if boxes are genuinely distinct (not identical duplicates)
            uniq = set(bxs)
            if len(uniq) > 1:
                ambiguous_multi_gt += 1
                ambiguous_rows += len(bxs)

    return {
        "total_rows": total,
        "by_source_top12": by_src.most_common(12),
        "area_distribution": dict(area_hist),
        "tiny_slivers_or_extreme_aspect": tiny_slivers,
        "near_full_image_area_gt_080": near_full,
        "short_target_le_3chars": short_q,
        "vague_generic_target": vague_q,
        "vague_top10": vague_examples.most_common(10),
        "ambiguous_same_img_same_prompt_diff_boxes_groups": ambiguous_multi_gt,
        "ambiguous_same_img_same_prompt_diff_boxes_rows": ambiguous_rows,
    }


def audit_text_and_cot(text_path: Path, cot_path: Path) -> dict:
    by_src = Counter()
    ctx_len_buckets = Counter()
    hard_len_buckets = Counter()
    total_text = 0
    with text_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total_text += 1
            src = str(row.get("source", "unknown"))
            by_src[src] += 1
            txt = str(row.get("text") or "")
            n_ch = len(txt)
            bkt = (
                "<500c"
                if n_ch < 500
                else (
                    "500-2Kc"
                    if n_ch < 2000
                    else ("2K-6Kc" if n_ch < 6000 else ">=6Kc (long_policy scale)")
                )
            )
            ctx_len_buckets[bkt] += 1
            if any(
                k in src.lower()
                for k in (
                    "policy",
                    "multi_hop",
                    "temporal",
                    "tradeoff",
                    "v6_py",
                    "v5_py",
                    "contractnli",
                )
            ):
                hard_len_buckets[bkt] += 1

    cot_total = 0
    cot_has_final = 0
    cot_has_thought_tag = 0
    cot_short = 0
    cot_len_buckets = Counter()
    cot_by_src = Counter()
    with cot_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cot_total += 1
            cot_by_src[str(row.get("source", "unknown"))] += 1
            resp = str(row.get("response", ""))
            if "FINAL:" in resp.upper():
                cot_has_final += 1
            if "<|thought>" in resp or "<thought|>" in resp:
                cot_has_thought_tag += 1
            if len(resp) < 60:
                cot_short += 1
            bkt = (
                "<150c"
                if len(resp) < 150
                else ("150-500c" if len(resp) < 500 else ">=500c")
            )
            cot_len_buckets[bkt] += 1

    return {
        "text_total": total_text,
        "text_by_source_top15": by_src.most_common(15),
        "text_ctx_len_buckets": dict(ctx_len_buckets),
        "hard_ctx_len_buckets": dict(hard_len_buckets),
        "cot_total": cot_total,
        "cot_has_final_pct": round(100.0 * cot_has_final / max(1, cot_total), 2),
        "cot_has_gemma4_thought_tags_pct": round(
            100.0 * cot_has_thought_tag / max(1, cot_total), 2
        ),
        "cot_very_short_lt_60c": cot_short,
        "cot_len_buckets": dict(cot_len_buckets),
        "cot_by_source_top10": cot_by_src.most_common(10),
    }


def main() -> None:
    box_rep = audit_box_dataset(
        QUARTZ_ROOT / "data" / "quartz_v8_box" / "train_v8_box.jsonl"
    )
    txt_rep = audit_text_and_cot(
        QUARTZ_ROOT / "data" / "quartz_v6" / "train_v6_text.jsonl",
        QUARTZ_ROOT / "data" / "quartz_v6" / "train_v6_s2_cot.jsonl",
    )
    out = {"vision_box_audit": box_rep, "text_and_cot_audit": txt_rep}
    out_p = QUARTZ_ROOT / "research" / "data_quality_audit_v8_v6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
