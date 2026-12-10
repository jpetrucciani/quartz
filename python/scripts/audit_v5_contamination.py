#!/usr/bin/env python3
"""Quartz v5 Strict Zero-Contamination Filter & Standalone Auditor.

Verifies 0% overlap against ALL JevBench datasets:
  1. Text 12-gram overlap against ALL `/tmp/jevbench/datasets/public/*.jsonl`
     (`easy.jsonl`, `hard.jsonl`, `original.jsonl`) AND `imagejev-box-v0.1/items.jsonl`.
  2. COCO Image ID overlap against ALL ImageJevBench Box items (`provenance.coco_image_id`,
     `provenance.coco_file`, and all 6-12 digit IDs in `attribution`/`provenance`).
  3. Exact SHA-256 overlap (both raw file bytes AND decoded RGB pixel buffer) against all
     300 ImageJevBench images in `/tmp/jevbench/datasets/imagejev-box-v0.1/images/`.
  4. 64-bit Perceptual dHash (9x8 grayscale horizontal gradient, Hamming distance <= 6)
     against all 300 ImageJevBench images!

Can be imported as a fast live filter by dataset builders OR executed standalone to audit
`data/quartz_v5/` and generate `data/quartz_v5/dataset_v5_audit.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
JEVBENCH_DIR = Path("/tmp/jevbench/datasets")
V5_DIR = QUARTZ_ROOT / "data" / "quartz_v5"


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams_12(text: str) -> set[tuple[str, ...]]:
    ws = norm_words(text)
    if len(ws) < 12:
        return set()
    return {tuple(ws[i : i + 12]) for i in range(len(ws) - 11)}


def compute_dhash(img: Image.Image) -> int:
    """Compute 64-bit perceptual dHash (9x8 grayscale horizontal gradient)."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = gray.tobytes()
    bits = 0
    bit_idx = 0
    for row in range(8):
        row_off = row * 9
        for col in range(8):
            if px[row_off + col] > px[row_off + col + 1]:
                bits |= 1 << bit_idx
            bit_idx += 1
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_rgb_sha256(img: Image.Image) -> str:
    rgb = img.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def extract_coco_ids_from_str(text: str) -> set[str]:
    """Extract canonical zero-stripped COCO numeric image IDs from filenames/paths."""
    out: set[str] = set()
    if not text:
        return out
    # Match COCO_train2014_000000546154, COCO_val2017_000000170955
    for m in re.finditer(
        r"coco_(?:train|val|test)\d{4}_0*(\d{1,12})", text, flags=re.IGNORECASE
    ):
        out.add(m.group(1).lstrip("0") or "0")
    # Match our saved filenames coco_<id>_<hash>.jpg or ref_<id>_<hash>.jpg
    for m in re.finditer(
        r"(?:^|[/\\])(?:coco|ref)_0*(\d{1,12})_[0-9a-f]{8,}\.jpg$",
        text,
        flags=re.IGNORECASE,
    ):
        out.add(m.group(1).lstrip("0") or "0")
    # Match 12-digit zero-padded COCO filename 000000170955.jpg
    for m in re.finditer(
        r"(?:^|[/\\])0{4,}(\d{1,8})\.(?:jpg|jpeg|png)$", text, flags=re.IGNORECASE
    ):
        out.add(m.group(1).lstrip("0") or "0")
    return out


class JevBenchContaminationFilter:
    """Zero-contamination reference filter loaded from `/tmp/jevbench/datasets`."""

    def __init__(self, jevbench_dir: Path = JEVBENCH_DIR, dhash_threshold: int = 6):
        self.jevbench_dir = jevbench_dir
        self.dhash_threshold = dhash_threshold
        self.public_text_ngrams: set[tuple[str, ...]] = set()
        self.box_text_ngrams: set[tuple[str, ...]] = set()
        self.coco_ids: set[str] = set()
        self.true_coco_image_ids: set[str] = set()
        self.file_sha256s: set[str] = set()
        self.rgb_sha256s: set[str] = set()
        self.dhashes: list[tuple[str, int]] = []
        self.n_public_items: int = 0
        self.n_box_items: int = 0
        self.n_box_images: int = 0
        self._load()

    def _load(self) -> None:
        # 1. Load ALL public JevBench text 12-grams
        pub_dir = self.jevbench_dir / "public"
        if not pub_dir.exists():
            raise FileNotFoundError(f"JevBench public dir not found: {pub_dir}")
        for jf in sorted(pub_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.n_public_items += 1
                st = row.get("state", "")
                if isinstance(st, dict):
                    st = json.dumps(st, sort_keys=True)
                q = row.get("question", {})
                instr = q.get("instructions", "") if isinstance(q, dict) else str(q)
                labels = " ".join(str(x) for x in (row.get("labels") or []))
                self.public_text_ngrams |= ngrams_12(f"{st} {instr}")
                self.public_text_ngrams |= ngrams_12(f"{st} {instr} {labels}")

        # 2. Load ALL ImageJevBench Box items & images
        box_dir = self.jevbench_dir / "imagejev-box-v0.1"
        if not box_dir.exists():
            raise FileNotFoundError(f"ImageJevBench dir not found: {box_dir}")
        items_path = box_dir / "items.jsonl"
        for line in items_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            self.n_box_items += 1
            instr = str(row.get("instructions") or "")
            attrib = str(row.get("attribution") or "")
            self.box_text_ngrams |= ngrams_12(instr)
            self.box_text_ngrams |= ngrams_12(attrib)

            prov = row.get("provenance") or {}
            if "coco_image_id" in prov and prov["coco_image_id"] is not None:
                cid = str(int(prov["coco_image_id"]))
                self.true_coco_image_ids.add(cid)
                self.coco_ids.add(cid)
            if "coco_file" in prov and prov["coco_file"]:
                m = re.search(r"(\d+)\.jpg", str(prov["coco_file"]))
                if m:
                    cid = m.group(1).lstrip("0") or "0"
                    self.true_coco_image_ids.add(cid)
                    self.coco_ids.add(cid)
            # Also collect attribution/provenance numeric IDs (matches v3 237+ ID set)
            for val in (
                attrib,
                str(prov.get("coco_url") or ""),
                str(row.get("image") or ""),
            ):
                for m in re.finditer(r"(\d{6,12})", val):
                    self.coco_ids.add(m.group(1).lstrip("0") or "0")

        img_dir = box_dir / "images"
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file():
                continue
            self.n_box_images += 1
            self.file_sha256s.add(compute_file_sha256(img_path))
            with Image.open(img_path) as im:
                im.load()
                self.rgb_sha256s.add(compute_rgb_sha256(im))
                self.dhashes.append((img_path.name, compute_dhash(im)))

    @property
    def all_text_ngrams(self) -> set[tuple[str, ...]]:
        return self.public_text_ngrams | self.box_text_ngrams

    def text_overlap_count(self, text: str) -> int:
        if not text:
            return 0
        ngs = ngrams_12(text)
        if not ngs:
            return 0
        return len(ngs & self.public_text_ngrams) + len(ngs & self.box_text_ngrams)

    def is_text_clean(self, text: str) -> bool:
        return self.text_overlap_count(text) == 0

    def is_coco_id_clean(self, coco_id: int | str | None) -> bool:
        if coco_id is None:
            return True
        cid = str(coco_id).strip().lstrip("0") or "0"
        return cid not in self.coco_ids and cid not in self.true_coco_image_ids

    def check_image(
        self,
        *,
        img: Image.Image | None = None,
        file_path: Path | None = None,
        coco_id: int | str | None = None,
        extra_id_strings: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Return (is_clean, reason)."""
        if coco_id is not None and not self.is_coco_id_clean(coco_id):
            return False, f"coco_id_match:{coco_id}"

        if extra_id_strings:
            for s in extra_id_strings:
                for cid in extract_coco_ids_from_str(s):
                    if cid in self.true_coco_image_ids:
                        return False, f"coco_id_str_match:{cid}"

        if file_path is not None and file_path.exists():
            fsha = compute_file_sha256(file_path)
            if fsha in self.file_sha256s:
                return False, f"file_sha256_match:{fsha[:12]}"

        opened_local = False
        if img is None and file_path is not None and file_path.exists():
            img = Image.open(file_path)
            img.load()
            opened_local = True

        try:
            if img is not None:
                rsha = compute_rgb_sha256(img)
                if rsha in self.rgb_sha256s:
                    return False, f"rgb_sha256_match:{rsha[:12]}"
                dh = compute_dhash(img)
                for ref_name, ref_dh in self.dhashes:
                    dist = hamming64(dh, ref_dh)
                    if dist <= self.dhash_threshold:
                        return False, f"dhash_match:{ref_name}:dist={dist}"
        finally:
            if opened_local and img is not None:
                img.close()

        return True, "ok"

    def reference_summary(self) -> dict[str, Any]:
        return {
            "jevbench_public_items": self.n_public_items,
            "jevbench_public_text_12grams": len(self.public_text_ngrams),
            "imagejev_box_items": self.n_box_items,
            "imagejev_box_text_12grams": len(self.box_text_ngrams),
            "imagejev_true_coco_image_ids": len(self.true_coco_image_ids),
            "imagejev_all_blocked_numeric_ids": len(self.coco_ids),
            "imagejev_images_hashed": self.n_box_images,
            "dhash_hamming_threshold": self.dhash_threshold,
        }


def extract_example_text(row: dict[str, Any]) -> str:
    """Concatenate every textual field of a DecisionExample or S2 CoT JSONL record."""
    parts: list[str] = []
    if row.get("text"):
        parts.append(str(row["text"]))
    for sf in row.get("schema_fields") or []:
        if sf.get("question"):
            parts.append(str(sf["question"]))
        for opt in sf.get("options") or []:
            parts.append(str(opt))
    for msg in row.get("messages") or []:
        if msg.get("content"):
            parts.append(str(msg["content"]))
    if row.get("prompt"):
        parts.append(str(row["prompt"]))
    if row.get("response"):
        parts.append(str(row["response"]))
    return "\n".join(parts)


def audit_directory(
    data_dir: Path, out_json: Path, dhash_threshold: int = 6
) -> dict[str, Any]:
    filt = JevBenchContaminationFilter(dhash_threshold=dhash_threshold)
    jsonl_files = [
        "train_v5_box.jsonl",
        "val_v5_box.jsonl",
        "train_v5_text.jsonl",
        "val_v5_text.jsonl",
        "train_v5_s2_cot.jsonl",
    ]

    report: dict[str, Any] = {
        "reference": filt.reference_summary(),
        "files": {},
        "totals": {
            "total_records": 0,
            "unique_images_audited": 0,
            "text_12gram_overlaps": 0,
            "coco_id_overlaps": 0,
            "file_sha256_overlaps": 0,
            "rgb_sha256_overlaps": 0,
            "dhash_near_dup_overlaps": 0,
            "missing_image_files": 0,
            "invalid_boxes": 0,
            "negative_absent_boxes": 0,
            "train_val_image_leakage": 0,
            "train_val_text_id_leakage": 0,
        },
        "overlap_samples": [],
        "box_area_distribution": {
            "<0.005": 0,
            "0.005-0.02": 0,
            "0.02-0.04": 0,
            "0.04-0.15": 0,
            "0.15-0.40": 0,
            ">=0.40": 0,
        },
        "passed": False,
    }

    # Cache image audit results by resolved path
    img_audit_cache: dict[str, tuple[bool, str]] = {}
    train_box_imgs: set[str] = set()
    val_box_imgs: set[str] = set()
    train_text_hashes: set[str] = set()
    val_text_hashes: set[str] = set()

    for fname in jsonl_files:
        fpath = data_dir / fname
        if not fpath.exists():
            continue
        by_source: Counter[str] = Counter()
        n_rows = 0
        n_text_ov = 0
        n_img_ov = 0
        n_invalid_box = 0
        unique_imgs_in_file: set[str] = set()

        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                n_rows += 1
                report["totals"]["total_records"] += 1
                src = str(row.get("source") or "unknown")
                by_source[src] += 1

                # 1. Text 12-gram audit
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

                # Track train/val text hash leakage
                if fname == "train_v5_text.jsonl" and row.get("text"):
                    train_text_hashes.add(
                        hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()
                    )
                elif fname == "val_v5_text.jsonl" and row.get("text"):
                    val_text_hashes.add(
                        hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()
                    )

                # 2. Box validity & area distribution
                btargets = row.get("box_targets") or {}
                bpres = row.get("box_present") or {}
                for bk, box in btargets.items():
                    if not bpres.get(bk, True):
                        report["totals"]["negative_absent_boxes"] += 1
                        continue
                    if not isinstance(box, list) or len(box) != 4:
                        n_invalid_box += 1
                        continue
                    x1, y1, x2, y2 = [float(c) for c in box]
                    w, h = x2 - x1, y2 - y1
                    if not (
                        0.0 <= x1 < x2 <= 1.001
                        and 0.0 <= y1 < y2 <= 1.001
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

                # 3. Image SHA-256, RGB SHA-256, dHash, and COCO ID audit
                ipath_str = row.get("image_path")
                if ipath_str:
                    ipath = Path(ipath_str)
                    key = str(ipath.resolve()) if ipath.exists() else ipath_str
                    unique_imgs_in_file.add(key)
                    if fname == "train_v5_box.jsonl":
                        train_box_imgs.add(key)
                    elif fname == "val_v5_box.jsonl":
                        val_box_imgs.add(key)

                    if not ipath.exists():
                        report["totals"]["missing_image_files"] += 1
                        n_img_ov += 1
                        continue

                    if key not in img_audit_cache:
                        ok, reason = filt.check_image(
                            file_path=ipath,
                            extra_id_strings=[
                                str(row.get("id") or ""),
                                ipath.name,
                                ipath_str,
                            ],
                        )
                        img_audit_cache[key] = (ok, reason)
                    else:
                        ok, reason = img_audit_cache[key]
                        # Still check row id for COCO ID match
                        if ok and row.get("id"):
                            for cid in extract_coco_ids_from_str(str(row["id"])):
                                if cid in filt.true_coco_image_ids:
                                    ok, reason = False, f"coco_id_str_match:{cid}"
                                    break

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
            "unique_images": len(unique_imgs_in_file),
            "text_12gram_overlaps": n_text_ov,
            "image_overlaps": n_img_ov,
            "invalid_boxes": n_invalid_box,
            "by_source": dict(sorted(by_source.items())),
        }

    report["totals"]["unique_images_audited"] = len(img_audit_cache)
    report["totals"]["train_val_image_leakage"] = len(train_box_imgs & val_box_imgs)
    report["totals"]["train_val_text_id_leakage"] = len(
        train_text_hashes & val_text_hashes
    )

    t = report["totals"]
    report["passed"] = (
        t["text_12gram_overlaps"] == 0
        and t["coco_id_overlaps"] == 0
        and t["file_sha256_overlaps"] == 0
        and t["rgb_sha256_overlaps"] == 0
        and t["dhash_near_dup_overlaps"] == 0
        and t["missing_image_files"] == 0
        and t["invalid_boxes"] == 0
        and t["train_val_image_leakage"] == 0
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit Quartz v5 dataset for 0% JevBench contamination."
    )
    ap.add_argument("--data-dir", type=Path, default=V5_DIR)
    ap.add_argument("--out", type=Path, default=V5_DIR / "dataset_v5_audit.json")
    ap.add_argument("--dhash-threshold", type=int, default=6)
    args = ap.parse_args()

    report = audit_directory(
        args.data_dir, args.out, dhash_threshold=args.dhash_threshold
    )
    print(json.dumps(report["reference"], indent=2))
    print(json.dumps(report["totals"], indent=2))
    print("PASSED:", report["passed"])
    if not report["passed"]:
        print("OVERLAP SAMPLES:", json.dumps(report["overlap_samples"][:10], indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
