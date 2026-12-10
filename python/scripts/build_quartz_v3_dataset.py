#!/usr/bin/env python3
"""Build Quartz v3 Zero-Contamination Dataset (`data/quartz_v3/{train,val}_v3.jsonl`).

Combines:
  1. Frontier Reasoning Teacher Distillation (`dsv4-flash` via LAN OpenAI API, 24 concurrent workers):
     - ~1,800 genuinely diverse, multi-domain hard decision problems across 15 industries & 6 state formats
       targeting `temporal_numeric`, `multi_hop`, `long_policy`, `ambiguous`, `tradeoff`, and `probability`
       (including calibrated `soft_targets` for ambiguous & probabilistic problems!).
  2. High-Resolution Spatial Box Grounding (~9,900 zero-contamination box examples):
     - All 8,714 zero-contamination COCO/RefCOCO/doc/UI box examples from `train_v2.jsonl`
       (upgrading remaining 140-tok examples to 560/280-tok multi-scale budgets).
     - 1,200 NEW high-diversity procedural PIL documents & modern dark/light UIs (`v3_proc_doc_box`,
       `v3_proc_ui_box`) with dense tables, small icons, modals, forms, badges, and varied aspect ratios.
  3. Balanced High-Signal Replay (~6,500 examples from `train_v2.jsonl` covering easy/original/public/multimodal).
  4. Strict 12-gram & COCO-ID contamination filter against ALL JevBench datasets (`0` overlaps guaranteed!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
JEVBENCH_DIR = Path("/tmp/jevbench/datasets")
V2_DIR = QUARTZ_ROOT / "data" / "quartz_v2"
V3_DIR = QUARTZ_ROOT / "data" / "quartz_v3"
V3_MEDIA_DIR = V3_DIR / "media"

DOMAINS = [
    "cloud infrastructure and SRE incident response",
    "corporate fintech, treasury, and wire compliance",
    "hospital clinical operations and triage",
    "commercial aviation dispatch and crew scheduling",
    "enterprise SaaS billing, proration, and SLA credits",
    "privacy, GDPR/CCPA, and legal contract compliance",
    "cybersecurity SOC alert investigation and IAM",
    "global supply chain, customs, and freight logistics",
    "HR payroll, equity vesting, and parental leave",
    "e-commerce marketplace returns, disputes, and fraud",
    "telecom network routing and spectrum allocation",
    "biotech wet-lab assay and cold-chain storage",
    "rail/transit timetable and dispatch operations",
    "university registrar, financial aid, and grading",
    "commercial real estate leasing and HOA governance",
]

FORMATS = [
    "compact JSON object with nested fields and realistic distracting metadata",
    "timestamped operational log lines with UTC/local timezone tags",
    "short internal email or Slack thread between 3 colleagues with a correction at the end",
    "structured Markdown table plus 3 short policy footnotes",
    "YAML/key-value configuration record paired with an incoming request payload",
]

CATEGORY_SPECS = {
    "v3_distill_temporal_numeric": {
        "count": 480,
        "batch_n": 2,
        "prompt": (
            "Generate {n} HARD, realistic temporal/numeric decision problems in the domain of {domain}, "
            "formatted as a {fmt}. Each problem must require exact multi-step calculation: timezone/DST offsets, "
            "business-day vs calendar-day deadlines, overlapping intervals, tiered pricing/proration/tax brackets, "
            "SLA credit thresholds, or cumulative rate limits. Keep each state under 180 words. Double-check every calculation."
        ),
    },
    "v3_distill_multi_hop": {
        "count": 480,
        "batch_n": 2,
        "prompt": (
            "Generate {n} HARD, realistic multi-hop relational decision problems in the domain of {domain}, "
            "formatted as a {fmt}. Each problem must require chaining 3 to 5 facts across different entities, IDs, "
            "roles, dependencies, or status flags to reach the unique right option. Keep each state under 180 words."
        ),
    },
    "v3_distill_long_policy": {
        "count": 320,
        "batch_n": 1,
        "prompt": (
            "Generate {n} HARD, realistic policy compliance decision problem in the domain of {domain}. "
            "The `state` should be 300 to 500 words containing 4 numbered policy sections (Definitions, Standard Rule, "
            "Exceptions, Precedence/Amendment Override) followed by a concrete Case File. "
            "The right answer must hinge on a specific exception or precedence clause."
        ),
    },
    "v3_distill_ambiguous": {
        "count": 280,
        "batch_n": 2,
        "prompt": (
            "Generate {n} HARD, realistic ambiguous or partially-observed decision problems in the domain of {domain}, "
            "formatted as a {fmt}. Half should have `insufficient_information` as the right answer because a decisive "
            "field is missing/conflicting; the other half should have calibrated `soft_probs` summing to 1.0 reflecting real uncertainty."
        ),
    },
    "v3_distill_tradeoff": {
        "count": 280,
        "batch_n": 2,
        "prompt": (
            "Generate {n} HARD, realistic multi-criteria tradeoff decision problems in the domain of {domain}, "
            "formatted as a {fmt}. Present 3 to 4 candidates with numerical attributes, ONE hard disqualifier constraint "
            "eliminating the naive leader, plus a clear weighted rubric among valid candidates."
        ),
    },
    "v3_distill_probability": {
        "count": 180,
        "batch_n": 2,
        "prompt": (
            "Generate {n} HARD, realistic probabilistic/Bayesian decision problems in the domain of {domain}, "
            "formatted as a {fmt}. Compute exact `soft_probs` summing to 1.0 and set `answer_idx` to argmax(soft_probs)."
        ),
    },
}


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams_12(text: str) -> set[tuple[str, ...]]:
    ws = norm_words(text)
    if len(ws) < 12:
        return set()
    return {tuple(ws[i : i + 12]) for i in range(len(ws) - 11)}


def load_jevbench_blacklist() -> tuple[set[tuple[str, ...]], set[str]]:
    ngrams: set[tuple[str, ...]] = set()
    coco_ids: set[str] = set()
    pub = JEVBENCH_DIR / "public"
    if pub.exists():
        for jf in pub.glob("*.jsonl"):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                st = row.get("state", "")
                if isinstance(st, dict):
                    st = json.dumps(st, sort_keys=True)
                q = row.get("question", {})
                instr = q.get("instructions", "") if isinstance(q, dict) else str(q)
                ngrams |= ngrams_12(f"{st} {instr}")
    box_dir = JEVBENCH_DIR / "imagejev-box-v0.1"
    if box_dir.exists():
        for jf in box_dir.glob("*.jsonl"):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in (
                    "coco_image_id",
                    "source_id",
                    "image_id",
                    "image",
                    "image_path",
                    "attribution",
                ):
                    val = str(row.get(key) or "")
                    for m in re.finditer(r"(\d{6,12})", val):
                        coco_ids.add(m.group(1).lstrip("0") or "0")
    return ngrams, coco_ids


def make_example_dict(
    *,
    ex_id: str,
    source: str,
    text: str | None = None,
    image_path: str | None = None,
    vision_token_budget: int = 140,
    schema_fields: list[dict[str, Any]],
    hard_targets: dict[str, int] | None = None,
    soft_targets: dict[str, list[float]] | None = None,
    box_targets: dict[str, list[float]] | None = None,
    box_present: dict[str, bool] | None = None,
    is_hard: bool = True,
) -> dict[str, Any]:
    return {
        "id": ex_id,
        "source": source,
        "text": text,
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
        "schema_fields": schema_fields,
        "hard_targets": hard_targets or {},
        "multi_targets": {},
        "soft_targets": soft_targets or {},
        "time_span_targets": {},
        "time_span_present": {},
        "box_targets": box_targets or {},
        "box_present": box_present or {},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {},
        "is_conflict": False,
        "group_id": None,
        "is_hard": is_hard,
    }


def call_teacher(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 1800,
) -> list[dict[str, Any]]:
    sys_msg = (
        "You are an expert benchmark data generator creating strictly verified, realistic, non-trivial "
        "structured decision problems. Output ONLY a valid JSON array of objects — no markdown fences, "
        "no commentary. Each object MUST have keys:\n"
        '  "state": string (realistic context text, JSON, log, table, or policy),\n'
        '  "question": string (concise decision question),\n'
        '  "options": array of 2 to 6 distinct concise option strings,\n'
        '  "answer_idx": integer (0-based index into options),\n'
        '  "soft_probs": optional array of floats same length as options summing to 1.0 (include whenever genuinely uncertain or probabilistic, else null).\n'
        "Ensure every calculation and rule chain is 100% logically consistent."
    )
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = (data["choices"][0]["message"].get("content") or "").strip()
    # Strip optional ```json fences
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\n?", "", content)
        content = re.sub(r"\n?```$", "", content).strip()
    s_idx = content.find("[")
    e_idx = content.rfind("]")
    if s_idx < 0 or e_idx <= s_idx:
        return []
    arr = json.loads(content[s_idx : e_idx + 1])
    if not isinstance(arr, list):
        return []
    return [x for x in arr if isinstance(x, dict)]


def validate_teacher_item(
    item: dict[str, Any], source: str, idx: int, blacklist: set[tuple[str, ...]]
) -> dict[str, Any] | None:
    st = item.get("state")
    if isinstance(st, (dict, list)):
        st = json.dumps(st, indent=2)
    if not isinstance(st, str) or len(st.strip()) < 40:
        return None
    q = str(item.get("question") or "").strip()
    if len(q) < 10:
        return None
    opts_raw = item.get("options")
    if not isinstance(opts_raw, list) or not (2 <= len(opts_raw) <= 6):
        return None
    opts = [str(o).strip() for o in opts_raw if str(o).strip()]
    if len(opts) != len(opts_raw) or len(set(opts)) != len(opts):
        return None
    ans = item.get("answer_idx")
    if not isinstance(ans, int) or not (0 <= ans < len(opts)):
        return None

    # Contamination check
    if ngrams_12(f"{st} {q}") & blacklist:
        return None

    soft_targets: dict[str, list[float]] = {}
    sp = item.get("soft_probs")
    if isinstance(sp, list) and len(sp) == len(opts):
        try:
            vals = [max(0.0, float(v)) for v in sp]
            tot = sum(vals)
            if tot > 0.01:
                vals = [round(v / tot, 5) for v in vals]
                # Re-verify argmax aligns (or if near-tie within 0.03 keep ans)
                if max(vals) - vals[ans] <= 0.05:
                    soft_targets["decision"] = vals
        except (TypeError, ValueError):
            pass

    ftype = (
        "noul"
        if len(opts) == 2
        and {o.lower() for o in opts} <= {"yes", "no", "true", "false"}
        else "choice"
    )
    return make_example_dict(
        ex_id=f"q3_{source}_{idx:05d}",
        source=source,
        text=st.strip(),
        schema_fields=[
            {
                "id": "decision",
                "type": ftype,
                "question": q,
                "options": opts,
                "modality": "text",
            }
        ],
        hard_targets={"decision": ans},
        soft_targets=soft_targets,
        is_hard=True,
    )


def generate_distilled_dataset(
    out_cache: Path,
    api_base: str,
    api_key: str,
    model: str,
    blacklist: set[tuple[str, ...]],
    workers: int = 24,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    counts = Counter()
    if out_cache.exists():
        for line in out_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing.append(row)
                counts[row["source"]] += 1

    tasks: list[tuple[str, str, int]] = []
    rng = random.Random(202603)
    for src, spec in CATEGORY_SPECS.items():
        target_n = int(round(spec["count"] * scale))
        need = max(0, target_n - counts[src])
        batch_n = spec["batch_n"]
        n_calls = (need + batch_n - 1) // batch_n
        for ci in range(n_calls):
            dom = DOMAINS[(ci + rng.randint(0, len(DOMAINS) - 1)) % len(DOMAINS)]
            fmt = FORMATS[(ci + rng.randint(0, len(FORMATS) - 1)) % len(FORMATS)]
            prompt = spec["prompt"].format(n=batch_n, domain=dom, fmt=fmt)
            tasks.append((src, prompt, batch_n))

    if not tasks:
        print(
            f"[distill] Using cached {len(existing)} examples from {out_cache}",
            flush=True,
        )
        return existing

    print(
        f"[distill] Running {len(tasks)} calls against {model} ({workers} workers)...",
        flush=True,
    )
    rng.shuffle(tasks)
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    next_idx = len(existing)
    added = 0
    errors = 0
    t0 = time.time()

    def _run(job: tuple[str, str, int]) -> tuple[str, list[dict[str, Any]]]:
        src, prompt, _ = job
        for attempt in range(2):
            try:
                items = call_teacher(api_base, api_key, model, prompt)
                if items:
                    return src, items
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return src, []

    with out_cache.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, job) for job in tasks]
            for ci, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                src, items = fut.result()
                if not items:
                    errors += 1
                for it in items:
                    rec = validate_teacher_item(it, src, next_idx, blacklist)
                    if rec is not None:
                        next_idx += 1
                        added += 1
                        existing.append(rec)
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if ci % 10 == 0 or ci == len(tasks):
                    el = time.time() - t0
                    print(
                        f"  [distill] {ci}/{len(tasks)} calls | +{added} valid (total={len(existing)}) | errs={errors} | {el:.1f}s",
                        flush=True,
                    )

    return existing


# ---------------------------------------------------------------------------
# High-Diversity Procedural Document & Modern UI Box Generator (v3)
# ---------------------------------------------------------------------------


def _load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_v3_proc_boxes(
    n_doc: int = 600, n_ui: int = 600, seed: int = 202604
) -> list[dict[str, Any]]:
    """Generate diverse multi-theme procedural documents & crowded modern UIs with small/medium targets."""
    rng = random.Random(seed)
    doc_dir = V3_MEDIA_DIR / "docs"
    ui_dir = V3_MEDIA_DIR / "ui"
    doc_dir.mkdir(parents=True, exist_ok=True)
    ui_dir.mkdir(parents=True, exist_ok=True)

    f_sm = _load_font(14)
    f_md = _load_font(18)
    f_lg = _load_font(24)

    out: list[dict[str, Any]] = []

    # 1. Diverse multi-column documents / forms / receipts / lab reports
    doc_themes = [
        ((252, 252, 250), (25, 28, 34), (40, 82, 160), (235, 240, 248)),
        ((255, 255, 255), (20, 20, 20), (140, 35, 35), (245, 238, 238)),
        ((248, 250, 246), (24, 38, 28), (28, 115, 72), (232, 244, 236)),
        ((250, 248, 242), (42, 34, 26), (120, 75, 25), (242, 236, 224)),
    ]
    companies = [
        "Northstar Logistics",
        "Helios BioLabs",
        "Cinder Cloud Systems",
        "Redwood Freight",
        "Boreal Medical",
        "Solstice Energy",
        "Kestrel Legal LLP",
    ]
    doc_types = [
        "INVOICE",
        "PURCHASE ORDER",
        "LAB REPORT",
        "SHIPPING MANIFEST",
        "EXPENSE STATEMENT",
        "TAX RECEIPT",
    ]

    for i in range(n_doc):
        img_path = doc_dir / f"v3_doc_{i:05d}.png"
        W = rng.choice([768, 896, 1024])
        H = rng.choice([896, 1024, 1152])
        bg, fg, acc, band = rng.choice(doc_themes)
        im = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(im)

        targets: list[tuple[str, list[int]]] = []
        # Header banner
        hb_h = rng.randint(68, 96)
        dr.rectangle([0, 0, W, hb_h], fill=acc)
        comp = rng.choice(companies)
        dtype = rng.choice(doc_types)
        dr.text((28, 18), comp, fill=(255, 255, 255), font=f_lg)
        targets.append(
            (
                "the company name in the document header",
                [24, 14, 24 + min(340, len(comp) * 14), 52],
            )
        )
        dt_x = W - 260
        dr.text((dt_x, 22), dtype, fill=(255, 255, 255), font=f_lg)
        targets.append(
            ("the document type title in the top right", [dt_x - 6, 16, W - 20, 56])
        )

        # Metadata two-column block
        y = hb_h + 24
        doc_num = (
            f"{rng.choice(['INV', 'PO', 'LAB', 'DOC'])}-{rng.randint(10000, 99999)}"
        )
        date_str = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        acct = f"ACCT-{rng.randint(1000, 9999)}"
        dr.text((30, y), f"Reference ID: {doc_num}", fill=fg, font=f_md)
        targets.append(("the reference ID field", [26, y - 3, 280, y + 24]))
        dr.text((30, y + 32), f"Issue Date: {date_str}", fill=fg, font=f_md)
        targets.append(("the issue date", [26, y + 29, 270, y + 56]))
        rx = W // 2 + 20
        dr.text((rx, y), f"Account: {acct}", fill=fg, font=f_md)
        targets.append(
            ("the account number on the right", [rx - 4, y - 3, rx + 220, y + 24])
        )
        status_txt = rng.choice(["PAID", "NET-30 DUE", "APPROVED", "PENDING AUDIT"])
        st_color = rng.choice([(24, 130, 62), (190, 45, 45), (195, 120, 20)])
        sx1, sy1, sx2, sy2 = rx, y + 30, rx + 150, y + 58
        dr.rounded_rectangle([sx1, sy1, sx2, sy2], radius=6, fill=st_color)
        dr.text((sx1 + 12, sy1 + 5), status_txt, fill=(255, 255, 255), font=f_sm)
        targets.append((f"the {status_txt} status stamp", [sx1, sy1, sx2, sy2]))

        # Dense line-item table
        ty = y + 90
        dr.rectangle([24, ty, W - 24, ty + 32], fill=band, outline=acc, width=1)
        cols = [34, int(W * 0.45), int(W * 0.62), int(W * 0.78)]
        for cx, hdr in zip(cols, ["Description", "Qty", "Unit Price", "Line Total"]):
            dr.text((cx, ty + 7), hdr, fill=fg, font=f_sm)
        n_rows = rng.randint(5, 9)
        items = [
            "GPU Compute Node",
            "Fiber Uplink 40G",
            "Cold-Chain Pack",
            "Assay Reagent Kit",
            "Audit Consulting",
            "Priority Freight",
            "Storage Tier-2",
            "TLS Cert Renewal",
            "API Support SLA",
        ]
        rng.shuffle(items)
        subtotal = 0.0
        ry = ty + 36
        for r in range(n_rows):
            qty = rng.randint(1, 25)
            up = round(rng.uniform(12.0, 490.0), 2)
            lt = round(qty * up, 2)
            subtotal += lt
            if r % 2 == 1:
                dr.rectangle([24, ry, W - 24, ry + 32], fill=band)
            dr.text((cols[0], ry + 6), items[r % len(items)], fill=fg, font=f_sm)
            dr.text((cols[1], ry + 6), str(qty), fill=fg, font=f_sm)
            dr.text((cols[2], ry + 6), f"${up:,.2f}", fill=fg, font=f_sm)
            dr.text((cols[3], ry + 6), f"${lt:,.2f}", fill=fg, font=f_sm)
            if r == n_rows // 2:
                targets.append(
                    (
                        f"the table row for {items[r % len(items)]}",
                        [24, ry, W - 24, ry + 32],
                    )
                )
                targets.append(
                    (
                        f"the line total for {items[r % len(items)]}",
                        [cols[3] - 4, ry + 2, W - 28, ry + 28],
                    )
                )
            ry += 34

        # Summary box bottom-right
        tax = round(subtotal * 0.0825, 2)
        grand = round(subtotal + tax, 2)
        sy = ry + 24
        bx1, bx2 = int(W * 0.56), W - 24
        dr.rectangle([bx1, sy, bx2, sy + 106], fill=band, outline=acc, width=2)
        dr.text((bx1 + 14, sy + 10), f"Subtotal:  ${subtotal:,.2f}", fill=fg, font=f_sm)
        dr.text((bx1 + 14, sy + 38), f"Tax (8.25%): ${tax:,.2f}", fill=fg, font=f_sm)
        dr.text((bx1 + 14, sy + 68), f"TOTAL DUE: ${grand:,.2f}", fill=acc, font=f_md)
        targets.append(
            (
                "the TOTAL DUE amount in the summary box",
                [bx1 + 10, sy + 64, bx2 - 10, sy + 96],
            )
        )
        targets.append(("the entire totals summary box", [bx1, sy, bx2, sy + 106]))

        # Signature / barcode / footnote box bottom-left
        fx1, fy1, fx2, fy2 = 28, H - 96, int(W * 0.48), H - 30
        dr.rectangle([fx1, fy1, fx2, fy2], outline=(140, 140, 140), width=1)
        dr.text(
            (fx1 + 10, fy1 + 10),
            "Authorized Signature / Approval Stamp",
            fill=(100, 100, 100),
            font=f_sm,
        )
        dr.line([fx1 + 16, fy2 - 18, fx2 - 20, fy2 - 18], fill=fg, width=2)
        targets.append(("the signature box at the bottom left", [fx1, fy1, fx2, fy2]))

        im.save(img_path, format="PNG")
        q_desc, [x1, y1, x2, y2] = rng.choice(targets)
        box_norm = [
            round(max(0.0, min(1.0, x1 / W)), 4),
            round(max(0.0, min(1.0, y1 / H)), 4),
            round(max(0.0, min(1.0, x2 / W)), 4),
            round(max(0.0, min(1.0, y2 / H)), 4),
        ]
        out.append(
            make_example_dict(
                ex_id=f"q3_tr_docbox_{i:05d}",
                source="v3_proc_doc_box",
                image_path=str(img_path),
                vision_token_budget=560 if i % 6 != 0 else 280,
                schema_fields=[
                    {
                        "id": "target_box",
                        "type": "box",
                        "question": f"Locate {q_desc} in the image.",
                        "options": [],
                        "modality": "image",
                    }
                ],
                box_targets={"target_box": box_norm},
                box_present={"target_box": True},
                is_hard=True,
            )
        )

    # 2. Diverse modern dark/light/slate UI screens with small buttons, tabs, search bars, toggles, modals
    ui_themes = [
        (
            (18, 20, 28),
            (30, 34, 46),
            (235, 240, 248),
            (66, 133, 244),
            (48, 54, 70),
        ),  # Dark blue
        (
            (246, 248, 252),
            (255, 255, 255),
            (24, 28, 36),
            (16, 163, 127),
            (220, 226, 236),
        ),  # Light mint
        (
            (26, 24, 34),
            (40, 36, 52),
            (242, 238, 250),
            (168, 85, 247),
            (64, 58, 82),
        ),  # Dark purple
        (
            (250, 250, 250),
            (255, 255, 255),
            (30, 30, 30),
            (234, 88, 12),
            (228, 228, 232),
        ),  # Light orange
    ]
    nav_items = [
        "Dashboard",
        "Deployments",
        "Analytics",
        "Alerts",
        "Billing",
        "Settings",
        "Audit Log",
    ]
    for i in range(n_ui):
        img_path = ui_dir / f"v3_ui_{i:05d}.png"
        W = rng.choice([1024, 1152, 1280])
        H = rng.choice([640, 720, 800])
        bg, card, fg, accent, border = rng.choice(ui_themes)
        im = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(im)

        targets = []
        # Left sidebar
        sb_w = rng.randint(170, 220)
        dr.rectangle([0, 0, sb_w, H], fill=card, outline=border)
        dr.text(
            (20, 18),
            rng.choice(["QuartzOps", "CloudDeck", "PulseUI", "MeshHub"]),
            fill=accent,
            font=f_lg,
        )
        ny = 72
        for ni, nlabel in enumerate(nav_items):
            if ni == 1:
                dr.rounded_rectangle(
                    [12, ny - 4, sb_w - 12, ny + 28], radius=6, fill=accent
                )
                dr.text((24, ny + 2), nlabel, fill=(255, 255, 255), font=f_sm)
            else:
                dr.text((24, ny + 2), nlabel, fill=fg, font=f_sm)
            targets.append(
                (
                    f"the {nlabel} sidebar navigation item",
                    [12, ny - 4, sb_w - 12, ny + 28],
                )
            )
            ny += 42

        # Top header bar with search box & small action icon/avatar
        tb_h = 56
        dr.rectangle([sb_w, 0, W, tb_h], fill=card, outline=border)
        sx1, sy1, sx2, sy2 = sb_w + 24, 12, sb_w + 360, 44
        dr.rounded_rectangle(
            [sx1, sy1, sx2, sy2], radius=8, fill=bg, outline=border, width=2
        )
        dr.text(
            (sx1 + 12, sy1 + 7),
            "Search services, traces, or hosts...",
            fill=(130, 136, 150),
            font=f_sm,
        )
        targets.append(("the search input bar at the top", [sx1, sy1, sx2, sy2]))

        # Small notification bell & profile pill top-right
        bx1, by1, bx2, by2 = W - 156, 12, W - 120, 44
        dr.rounded_rectangle(
            [bx1, by1, bx2, by2], radius=8, fill=bg, outline=border, width=1
        )
        dr.ellipse([bx2 - 12, by1 + 2, bx2 - 2, by1 + 12], fill=(235, 64, 52))
        targets.append(("the notification alert icon button", [bx1, by1, bx2, by2]))

        px1, py1, px2, py2 = W - 108, 12, W - 18, 44
        dr.rounded_rectangle([px1, py1, px2, py2], radius=16, fill=accent)
        dr.text((px1 + 14, py1 + 8), "Admin", fill=(255, 255, 255), font=f_sm)
        targets.append(
            ("the Admin profile button in the top right", [px1, py1, px2, py2])
        )

        # 3 KPI metric cards
        cy = tb_h + 22
        cw = (W - sb_w - 80) // 3
        kpis = [
            ("Active Nodes", f"{rng.randint(12, 480)}"),
            ("P99 Latency", f"{rng.randint(14, 240)} ms"),
            ("Error Rate", f"0.{rng.randint(1, 9)}%"),
        ]
        for ki, (kl, kv) in enumerate(kpis):
            kx1 = sb_w + 24 + ki * (cw + 16)
            kx2 = kx1 + cw
            dr.rounded_rectangle(
                [kx1, cy, kx2, cy + 96], radius=10, fill=card, outline=border, width=1
            )
            dr.text((kx1 + 16, cy + 14), kl, fill=(140, 146, 160), font=f_sm)
            dr.text((kx1 + 16, cy + 44), kv, fill=fg, font=f_lg)
            targets.append((f"the {kl} metric card", [kx1, cy, kx2, cy + 96]))

        # Main form / action card or modal
        my = cy + 118
        mx1, mx2, my2 = sb_w + 24, W - 24, H - 24
        dr.rounded_rectangle(
            [mx1, my, mx2, my2], radius=10, fill=card, outline=border, width=1
        )
        dr.text((mx1 + 20, my + 16), "Deployment Configuration", fill=fg, font=f_md)

        # Toggle switch
        tx1, ty1, tx2, ty2 = mx1 + 20, my + 60, mx1 + 72, my + 86
        dr.rounded_rectangle([tx1, ty1, tx2, ty2], radius=13, fill=accent)
        dr.ellipse([tx2 - 24, ty1 + 2, tx2 - 2, ty2 - 2], fill=(255, 255, 255))
        dr.text((tx2 + 12, ty1 + 4), "Enable Auto-Rollback", fill=fg, font=f_sm)
        targets.append(("the Enable Auto-Rollback toggle switch", [tx1, ty1, tx2, ty2]))

        # Dropdown selector
        dx1, dy1, dx2, dy2 = mx1 + 20, my + 108, mx1 + 310, my + 144
        dr.rounded_rectangle(
            [dx1, dy1, dx2, dy2], radius=6, fill=bg, outline=border, width=2
        )
        dr.text(
            (dx1 + 12, dy1 + 9), "Region: us-east-1 (Virginia)  v", fill=fg, font=f_sm
        )
        targets.append(("the Region dropdown selector", [dx1, dy1, dx2, dy2]))

        # Primary + Secondary + Destructive action buttons at varied positions
        btn_y = my2 - 60
        b1x1, b1x2 = mx2 - 168, mx2 - 20
        act_lbl = rng.choice(
            ["Deploy Now", "Save Changes", "Confirm Release", "Create Cluster"]
        )
        dr.rounded_rectangle([b1x1, btn_y, b1x2, btn_y + 40], radius=8, fill=accent)
        dr.text((b1x1 + 18, btn_y + 11), act_lbl, fill=(255, 255, 255), font=f_sm)
        targets.append(
            (f"the primary {act_lbl} button", [b1x1, btn_y, b1x2, btn_y + 40])
        )

        b2x1, b2x2 = b1x1 - 120, b1x1 - 16
        dr.rounded_rectangle(
            [b2x1, btn_y, b2x2, btn_y + 40], radius=8, fill=bg, outline=border, width=2
        )
        dr.text((b2x1 + 24, btn_y + 11), "Cancel", fill=fg, font=f_sm)
        targets.append(("the Cancel button", [b2x1, btn_y, b2x2, btn_y + 40]))

        b3x1, b3x2 = mx1 + 20, mx1 + 170
        dr.rounded_rectangle(
            [b3x1, btn_y, b3x2, btn_y + 40], radius=8, fill=(205, 45, 45)
        )
        dr.text(
            (b3x1 + 18, btn_y + 11), "Delete Service", fill=(255, 255, 255), font=f_sm
        )
        targets.append(
            ("the red Delete Service button", [b3x1, btn_y, b3x2, btn_y + 40])
        )

        im.save(img_path, format="PNG")
        q_desc, [x1, y1, x2, y2] = rng.choice(targets)
        box_norm = [
            round(max(0.0, min(1.0, x1 / W)), 4),
            round(max(0.0, min(1.0, y1 / H)), 4),
            round(max(0.0, min(1.0, x2 / W)), 4),
            round(max(0.0, min(1.0, y2 / H)), 4),
        ]
        out.append(
            make_example_dict(
                ex_id=f"q3_tr_uibox_{i:05d}",
                source="v3_proc_ui_box",
                image_path=str(img_path),
                vision_token_budget=560 if i % 6 != 0 else 280,
                schema_fields=[
                    {
                        "id": "target_box",
                        "type": "box",
                        "question": f"Locate {q_desc} in the image.",
                        "options": [],
                        "modality": "image",
                    }
                ],
                box_targets={"target_box": box_norm},
                box_present={"target_box": True},
                is_hard=True,
            )
        )

    return out


# ---------------------------------------------------------------------------
# Ultra-Diverse 100%-Exact Programmatic Hard Reasoning Generators (2,200 ex)
# ---------------------------------------------------------------------------


def _add_business_days(d: date, n: int, holidays: set[date]) -> date:
    cur = d
    added = 0
    while added < n:
        cur += timedelta(days=1)
        if cur.weekday() < 5 and cur not in holidays:
            added += 1
    return cur


def generate_diverse_programmatic_hard(seed: int = 202609) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    tz_map = [
        ("UTC", 0),
        ("EST", -5),
        ("EDT", -4),
        ("PST", -8),
        ("PDT", -7),
        ("CET", 1),
        ("CEST", 2),
        ("JST", 9),
        ("AEST", 10),
        ("BRT", -3),
    ]

    # 1. Temporal & Numeric (600 ex across 4 completely distinct exact-math engines)
    for i in range(600):
        mode = i % 4
        if mode == 0:
            # Global timezone + cutoff/layover exact math (JSON or log format)
            tz_a, off_a = rng.choice(tz_map)
            tz_b, off_b = rng.choice([t for t in tz_map if t[0] != tz_a])
            base_utc = datetime(
                2026,
                rng.randint(1, 12),
                rng.randint(1, 25),
                rng.randint(6, 20),
                rng.choice([0, 15, 30, 45]),
            )
            t_a = base_utc + timedelta(hours=off_a)
            gap_min = rng.choice([-45, -15, -5, 5, 20, 45, 90])
            cutoff_utc = base_utc + timedelta(minutes=gap_min)
            t_b = cutoff_utc + timedelta(hours=off_b)
            # Distractor legacy cutoff
            legacy_b = t_b + timedelta(hours=rng.choice([-3, 2, 4]))
            fmt_json = i % 2 == 0
            if fmt_json:
                state = json.dumps(
                    {
                        "event_type": rng.choice(
                            [
                                "wire_settlement",
                                "flight_connection",
                                "auction_bid",
                                "regulatory_filing",
                            ]
                        ),
                        "submitted_at": f"{t_a.strftime('%Y-%m-%d %H:%M')} {tz_a} (UTC{off_a:+d})",
                        "active_cutoff": f"{t_b.strftime('%Y-%m-%d %H:%M')} {tz_b} (UTC{off_b:+d})",
                        "deprecated_2024_cutoff_ignored": f"{legacy_b.strftime('%Y-%m-%d %H:%M')} {tz_b}",
                        "grace_minutes": 10 if i % 3 == 0 else 0,
                    },
                    indent=2,
                )
            else:
                grace = 10 if i % 3 == 0 else 0
                state = (
                    f"[AUDIT LOG] Submission received at {t_a.strftime('%Y-%m-%d %H:%M')} {tz_a} (UTC{off_a:+d}).\n"
                    f"[POLICY] Active deadline is {t_b.strftime('%Y-%m-%d %H:%M')} {tz_b} (UTC{off_b:+d}) with {grace} min grace period.\n"
                    f"[NOTE] Superseded Q1 memo listed {legacy_b.strftime('%Y-%m-%d %H:%M')} {tz_b}; disregard."
                )
            grace = 10 if i % 3 == 0 else 0
            # gap_min = cutoff_utc - base_utc -> submitted is early if base_utc <= cutoff_utc + grace
            diff = (base_utc - cutoff_utc).total_seconds() / 60.0
            if diff <= 0:
                ans = 0  # on_time
            elif diff <= grace:
                ans = 1  # within_grace
            else:
                ans = 2  # late_rejected
            opts = ["on_time", "accepted_in_grace_period", "late_rejected"]
            q = "After converting timezones to UTC and applying the active cutoff and grace period, what is the status?"
        elif mode == 1:
            # Business-day vs calendar-day deadline skipping weekends + holidays
            start = date(2026, rng.randint(1, 11), rng.randint(1, 20))
            hol = start + timedelta(days=rng.randint(2, 6))
            while hol.weekday() >= 5:
                hol += timedelta(days=1)
            n_bdays = rng.randint(4, 10)
            deadline = _add_business_days(start, n_bdays, {hol})
            delta = rng.choice([-2, -1, 0, 1, 2])
            filed = deadline + timedelta(days=delta)
            state = json.dumps(
                {
                    "notice_date": start.isoformat(),
                    "rule": f"Response due within {n_bdays} business days (excluding Sat/Sun and listed public holidays).",
                    "public_holidays": [hol.isoformat()],
                    "received_date": filed.isoformat(),
                    "prior_contract_calendar_days_superseded": n_bdays,
                },
                indent=2,
            )
            ans = 0 if filed <= deadline else 1
            opts = ["timely", "untimely"]
            q = "Accounting for weekends and listed public holidays, was the response timely or untimely?"
        elif mode == 2:
            # Tiered pricing / tax / SLA credit calculation
            units = rng.randint(120, 950)
            t1_cap = 200
            t2_cap = 500
            r1 = rng.choice([2, 3, 4])
            r2 = rng.choice([1.5, 2.0, 2.5])
            r3 = rng.choice([0.5, 1.0])
            cost = (
                min(units, t1_cap) * r1
                + max(0, min(units, t2_cap) - t1_cap) * r2
                + max(0, units - t2_cap) * r3
            )
            budget = rng.choice(
                [round(cost - 85, 2), round(cost + 75, 2), round(cost + 240, 2)]
            )
            state = json.dumps(
                {
                    "usage_units": units,
                    "tiered_rates": [
                        {"range": f"1..{t1_cap}", "per_unit_usd": r1},
                        {"range": f"{t1_cap+1}..{t2_cap}", "per_unit_usd": r2},
                        {"range": f">{t2_cap}", "per_unit_usd": r3},
                    ],
                    "approved_budget_usd": budget,
                    "overage_escalation_threshold_usd": 100.0,
                },
                indent=2,
            )
            if cost <= budget:
                ans = 0
            elif cost - budget <= 100.0:
                ans = 1
            else:
                ans = 2
            opts = [
                "within_budget",
                "minor_overage_auto_approve",
                "exceeds_threshold_escalate",
            ]
            q = "Compute the exact tiered bill for usage_units and compare against approved_budget_usd."
        else:
            # Cumulative outage / SLA uptime credit bracket
            month_mins = 43200
            events = []
            counted = 0
            for ei in range(4):
                dur = rng.randint(8, 55)
                sched = ei == 1
                if not sched:
                    counted += dur
                events.append(
                    {
                        "id": f"INC-{ei+1}",
                        "duration_min": dur,
                        "scheduled_maintenance": sched,
                    }
                )
            uptime = (month_mins - counted) / month_mins * 100.0
            state = json.dumps(
                {
                    "month_minutes": month_mins,
                    "sla_policy": "Scheduled maintenance is excluded. Uptime >= 99.9%: 0% credit; 99.5%..99.9%: 10% credit; < 99.5%: 25% credit.",
                    "incidents": events,
                },
                indent=2,
            )
            ans = 0 if uptime >= 99.9 else (1 if uptime >= 99.5 else 2)
            opts = ["no_credit_0pct", "tier1_credit_10pct", "tier2_credit_25pct"]
            q = "Excluding scheduled maintenance, which SLA credit tier applies?"

        out.append(
            make_example_dict(
                ex_id=f"q3_prog_temp_{i:05d}",
                source="v3_prog_temporal_numeric",
                text=state,
                schema_fields=[
                    {
                        "id": "decision",
                        "type": "choice",
                        "question": q,
                        "options": opts,
                        "modality": "text",
                    }
                ],
                hard_targets={"decision": ans},
                is_hard=True,
            )
        )

    # 2. Multi-Hop Relational Chains (600 ex across 3 distinct graph domains)
    for i in range(600):
        mode = i % 3
        if mode == 0:
            # 4-hop microservice -> DB -> region -> failover policy -> owner
            svcs = ["auth-api", "billing-svc", "search-idx", "checkout-gw"]
            dbs = ["pg-alpha", "pg-beta", "redis-east", "mongo-eu"]
            regs = ["us-east-1", "eu-west-1", "ap-south-1"]
            teams = ["sre-core", "payments-ops", "data-platform", "edge-infra"]
            svc_db = {s: rng.choice(dbs) for s in svcs}
            db_reg = {d: rng.choice(regs) for d in dbs}
            reg_pol = {
                r: rng.choice(
                    ["active_active_auto", "manual_failover", "read_only_degrade"]
                )
                for r in regs
            }
            pol_team = {
                "active_active_auto": teams[0],
                "manual_failover": teams[1],
                "read_only_degrade": teams[2],
            }
            target_svc = rng.choice(svcs)
            ans_team = pol_team[reg_pol[db_reg[svc_db[target_svc]]]]
            opts = sorted(list(set(pol_team.values()) | {teams[3]}))
            ans = opts.index(ans_team)
            state = json.dumps(
                {
                    "alert": f"Primary latency spike on {target_svc}",
                    "service_to_datastore": svc_db,
                    "datastore_to_region": db_reg,
                    "region_failover_mode": reg_pol,
                    "escalation_team_by_mode": pol_team,
                },
                indent=2,
            )
            q = f"Following the dependency chain for {target_svc}, which team must be paged?"
        elif mode == 1:
            # 4-hop org approval + OOO delegation chain
            people = ["Alice", "Ben", "Cara", "Devon", "Elena", "Farid"]
            rng.shuffle(people)
            emp, mgr, dir_, vp, backup_mgr, backup_vp = people
            amt = rng.choice([4500, 18000, 62000])
            mgr_ooo = rng.choice([True, False])
            vp_ooo = rng.choice([True, False])
            state = json.dumps(
                {
                    "expense_request": {"requester": emp, "amount_usd": amt},
                    "reporting_line": {emp: mgr, mgr: dir_, dir_: vp},
                    "approval_limits": {
                        "manager": 10000,
                        "director": 50000,
                        "vp": 250000,
                    },
                    "out_of_office": {mgr: mgr_ooo, dir_: False, vp: vp_ooo},
                    "ooo_delegates": {mgr: backup_mgr, vp: backup_vp},
                },
                indent=2,
            )
            if amt <= 10000:
                approver = backup_mgr if mgr_ooo else mgr
            elif amt <= 50000:
                approver = dir_
            else:
                approver = backup_vp if vp_ooo else vp
            opts = sorted([mgr, dir_, vp, backup_mgr, backup_vp])
            ans = opts.index(approver)
            q = "Tracing the reporting line, spending threshold, and OOO delegates, who is the final approver?"
        else:
            # 4-hop hazmat / customs / carrier routing
            sku = f"SKU-{rng.randint(100,999)}"
            cls = rng.choice(["Class-3-Flammable", "Class-6-Bio", "General-Dry"])
            port = rng.choice(["Rotterdam", "Singapore", "LongBeach"])
            restricted = (cls != "General-Dry") and rng.choice([True, False])
            carrier = (
                "AeroCold"
                if (cls == "Class-6-Bio" and not restricted)
                else ("HazSea" if restricted else "StdFreight")
            )
            state = json.dumps(
                {
                    "shipment": {"sku": sku, "destination_port": port},
                    "sku_catalog": {
                        sku: {
                            "hazard_class": cls,
                            "temp_c": 4 if cls == "Class-6-Bio" else 20,
                        }
                    },
                    "port_restrictions": {port: {"blocks_air_hazmat": restricted}},
                    "routing_rules": {
                        "if_air_hazmat_blocked_and_hazmat": "HazSea",
                        "else_if_class_6_bio": "AeroCold",
                        "else": "StdFreight",
                    },
                },
                indent=2,
            )
            opts = ["AeroCold", "HazSea", "StdFreight", "HoldForCustoms"]
            ans = opts.index(carrier)
            q = f"Applying catalog lookup, port restrictions, and routing rules for {sku}, which carrier must be assigned?"

        out.append(
            make_example_dict(
                ex_id=f"q3_prog_mhop_{i:05d}",
                source="v3_prog_multi_hop",
                text=state,
                schema_fields=[
                    {
                        "id": "decision",
                        "type": "choice",
                        "question": q,
                        "options": opts,
                        "modality": "text",
                    }
                ],
                hard_targets={"decision": ans},
                is_hard=True,
            )
        )

    # 3. Multi-Industry Long Policies with Precedence & Exceptions (400 ex across 8 industries)
    industries = [
        ("Cloud Storage SLA", "data durability", "Enterprise-Plus", "sandbox"),
        ("Airline Fare Tariff", "rebooking fee waiver", "Platinum", "Basic-Economy"),
        (
            "Hospital Insurance Pre-Auth",
            "out-of-network coverage",
            "Emergency-Trauma",
            "Cosmetic",
        ),
        (
            "Banking Wire Compliance",
            "same-day settlement",
            "Verified-Treasury",
            "Unverified-Crypto",
        ),
        (
            "GDPR Data Breach SOP",
            "72h regulator filing",
            "Encrypted-KeySafe",
            "Unencrypted-PII",
        ),
        (
            "HR Parental Leave Handbook",
            "paid 16-week leave",
            "Tenure>=12mo",
            "Contractor",
        ),
        (
            "Marketplace Seller Protection",
            "chargeback reimbursement",
            "Tracked-Signature",
            "Untracked",
        ),
        (
            "University Grade Appeal",
            "retroactive withdrawal",
            "Documented-Medical",
            "Late-NoDoc",
        ),
    ]
    for i in range(400):
        ind_name, topic, exc_tier, excl_tier = industries[i % len(industries)]
        base_ok = rng.choice([True, False])
        is_exc = rng.choice([True, False])
        is_excl = rng.choice([True, False])
        amend_active = rng.choice([True, False])
        eff_date = date(2026, 4, 1)
        case_date = (
            date(2026, 5, rng.randint(1, 28))
            if amend_active
            else date(2026, 2, rng.randint(1, 28))
        )
        # Rules:
        # 1. Excluded tier ALWAYS denied unless Amendment (effective >= 2026-04-01) grants manual_review
        # 2. Exception tier overrides standard denial -> approved
        # 3. Otherwise standard rule (base_ok -> approved else denied)
        if is_excl:
            ans = 2 if amend_active else 1  # manual_review vs denied
        elif is_exc:
            ans = 0  # approved
        else:
            ans = 0 if base_ok else 1
        filler = (
            f"SECTION 1 — SCOPE: This {ind_name} policy governs all requests concerning {topic}. "
            "Administrative records must be retained for seven (7) years in immutable storage. "
            "Regional managers may audit compliance logs quarterly without prior notice.\n\n"
            f"SECTION 2 — STANDARD ELIGIBILITY: Requests meeting standard threshold documentation are eligible for approval. "
            "Incomplete packets lacking an internal tracking number are automatically queued for intake verification.\n\n"
            f"SECTION 3 — SPECIAL EXCEPTION ({exc_tier}): Regardless of Section 2 standard threshold checks, any case "
            f"verified under {exc_tier} status is approved, provided Section 4 exclusions do not apply.\n\n"
            f"SECTION 4 — EXCLUSIONS ({excl_tier}): Cases classified as {excl_tier} are strictly denied under all "
            "standard and Section 3 rules.\n\n"
            f"SECTION 5 — 2026 AMENDMENT (Effective {eff_date.isoformat()}): For events occurring on or after "
            f"{eff_date.isoformat()}, Section 4 {excl_tier} denials are converted into mandatory `escalate_manual_review` "
            "rather than outright denial.\n\n"
            f"CASE FILE #{1000+i}:\n"
            f"- Event Date: {case_date.isoformat()}\n"
            f"- Standard Section 2 Criteria Met: {'yes' if base_ok else 'no'}\n"
            f"- {exc_tier} Exception Verified: {'yes' if is_exc else 'no'}\n"
            f"- {excl_tier} Classification: {'yes' if is_excl else 'no'}\n"
        )
        opts = ["approve", "deny", "escalate_manual_review"]
        out.append(
            make_example_dict(
                ex_id=f"q3_prog_pol_{i:05d}",
                source="v3_prog_long_policy",
                text=filler,
                schema_fields=[
                    {
                        "id": "decision",
                        "type": "choice",
                        "question": "Applying Sections 1-5 including precedence and the 2026 Amendment effective date, what is the required outcome?",
                        "options": opts,
                        "modality": "text",
                    }
                ],
                hard_targets={"decision": ans},
                is_hard=True,
            )
        )

    # 4. Ambiguous / Underspecified & Calibrated Soft-Prob Cases (300 ex)
    for i in range(300):
        if i % 2 == 0:
            # Decisive field missing/redacted -> insufficient_information
            field_missing = rng.choice(
                [
                    "residency_country",
                    "signed_waiver_date",
                    "cholesterol_ldl",
                    "encryption_at_rest_status",
                ]
            )
            state = json.dumps(
                {
                    "policy": f"Approve ONLY if {field_missing} meets Tier-A requirement AND account_active is true.",
                    "record": {
                        "account_active": True,
                        field_missing: None,
                        "historical_score": rng.randint(70, 99),
                        "notes": "Pending verification from upstream system; do not guess.",
                    },
                },
                indent=2,
            )
            opts = ["approve", "deny", "insufficient_information"]
            out.append(
                make_example_dict(
                    ex_id=f"q3_prog_amb_{i:05d}",
                    source="v3_prog_ambiguous",
                    text=state,
                    schema_fields=[
                        {
                            "id": "decision",
                            "type": "choice",
                            "question": "Based strictly on the provided record, what is the right decision?",
                            "options": opts,
                            "modality": "text",
                        }
                    ],
                    hard_targets={"decision": 2},
                    is_hard=True,
                )
            )
        else:
            # Genuinely noisy/partial evidence with exact calibrated soft distribution
            p_a = rng.choice([0.45, 0.50, 0.55, 0.60, 0.35])
            p_b = round(1.0 - p_a - 0.10, 4)
            p_c = 0.10
            probs = [p_a, p_b, p_c]
            ans = max(range(3), key=lambda k: probs[k])
            state = json.dumps(
                {
                    "triage_evidence": {
                        "historical_base_rate": {
                            "cause_A": p_a,
                            "cause_B": p_b,
                            "cause_C": p_c,
                        },
                        "diagnostic_signal": "Inconclusive — sensor reading falls squarely in the overlap zone for all causes.",
                    },
                },
                indent=2,
            )
            opts = ["cause_A", "cause_B", "cause_C"]
            out.append(
                make_example_dict(
                    ex_id=f"q3_prog_amb_{i:05d}",
                    source="v3_prog_ambiguous",
                    text=state,
                    schema_fields=[
                        {
                            "id": "decision",
                            "type": "choice",
                            "question": "Given the inconclusive sensor reading and base rates, assign calibrated probabilities to the root causes.",
                            "options": opts,
                            "modality": "text",
                        }
                    ],
                    hard_targets={"decision": ans},
                    soft_targets={"decision": probs},
                    is_hard=True,
                )
            )

    # 5. Multi-Criteria Tradeoffs with Hard Disqualifiers (300 ex across 6 domains)
    td_domains = [
        (
            "database engine",
            "max_p99_ms",
            "p99_ms",
            "cost_score",
            "throughput_score",
            "durability_score",
        ),
        (
            "cloud GPU provider",
            "max_hourly_usd",
            "hourly_usd",
            "availability_score",
            "network_score",
            "support_score",
        ),
        (
            "shipping carrier",
            "max_transit_days",
            "transit_days",
            "price_score",
            "ontime_score",
            "damage_free_score",
        ),
        (
            "ML inference runtime",
            "max_vram_gb",
            "vram_gb",
            "speed_score",
            "accuracy_score",
            "ops_score",
        ),
        (
            "security vendor",
            "max_onboarding_days",
            "onboarding_days",
            "coverage_score",
            "price_score",
            "ux_score",
        ),
        (
            "payment processor",
            "max_fee_bps",
            "fee_bps",
            "auth_rate_score",
            "settlement_score",
            "fraud_score",
        ),
    ]
    for i in range(300):
        dom, cap_name, attr_name, s1, s2, s3 = td_domains[i % len(td_domains)]
        w1, w2 = rng.choice([(0.5, 0.3), (0.2, 0.5), (0.4, 0.4), (0.6, 0.2)])
        w3 = round(1.0 - w1 - w2, 2)
        cap_val = rng.randint(25, 60)
        names = [f"option_{k}" for k in ("alpha", "beta", "gamma", "delta")]
        cands = []
        valid_scores = []
        for ci, nm in enumerate(names):
            # Make candidate 0 look great on scores but violate hard cap half the time!
            if ci == 0:
                val = cap_val + rng.randint(5, 20)
                v1, v2, v3 = (
                    rng.randint(85, 99),
                    rng.randint(85, 99),
                    rng.randint(85, 99),
                )
            else:
                val = rng.randint(10, cap_val)
                v1, v2, v3 = (
                    rng.randint(45, 92),
                    rng.randint(45, 92),
                    rng.randint(45, 92),
                )
            cands.append({"name": nm, attr_name: val, s1: v1, s2: v2, s3: v3})
            if val <= cap_val:
                valid_scores.append((ci, w1 * v1 + w2 * v2 + w3 * v3))
        best_idx = max(valid_scores, key=lambda x: x[1])[0]
        state = json.dumps(
            {
                "selection_task": f"Choose the best {dom}",
                "hard_constraint": f"DISQUALIFY any candidate with {attr_name} > {cap_val}.",
                "weighted_rubric": f"Among remaining valid candidates, maximize {w1}*{s1} + {w2}*{s2} + {w3}*{s3}.",
                "candidates": cands,
            },
            indent=2,
        )
        out.append(
            make_example_dict(
                ex_id=f"q3_prog_td_{i:05d}",
                source="v3_prog_tradeoff",
                text=state,
                schema_fields=[
                    {
                        "id": "decision",
                        "type": "choice",
                        "question": f"Respecting the hard {cap_name} constraint and weighted rubric, which candidate wins?",
                        "options": names,
                        "modality": "text",
                    }
                ],
                hard_targets={"decision": best_idx},
                is_hard=True,
            )
        )

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--api-base",
        default=os.environ.get("OPENAI_API_BASE", "https://llm.cobi.dev/v1"),
    )
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--teacher-model", default="dsv4-flash")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--distill-scale", type=float, default=1.0)
    ap.add_argument("--n-proc-doc", type=int, default=600)
    ap.add_argument("--n-proc-ui", type=int, default=600)
    args = ap.parse_args()

    V3_DIR.mkdir(parents=True, exist_ok=True)
    blacklist, coco_blacklist = load_jevbench_blacklist()
    print(
        f"Loaded JevBench blacklist: {len(blacklist)} 12-grams, {len(coco_blacklist)} COCO IDs",
        flush=True,
    )

    # 1. Distill hard multi-domain reasoning examples from dsv4-flash
    distill_cache = V3_DIR / "distilled_dsv4.jsonl"
    distilled = generate_distilled_dataset(
        distill_cache,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.teacher_model,
        blacklist=blacklist,
        workers=args.workers,
        scale=args.distill_scale,
    )
    rng = random.Random(202605)
    rng.shuffle(distilled)
    n_val_distill = min(200, len(distilled) // 10)
    val_distill = distilled[:n_val_distill]
    train_distill = distilled[n_val_distill:]

    # 1b. Diverse 100%-exact programmatic hard reasoning (2,200 ex across 15+ domains & formats)
    print(
        "Generating 2,200 diverse programmatic hard reasoning examples...", flush=True
    )
    prog_hard = generate_diverse_programmatic_hard()
    rng.shuffle(prog_hard)
    val_prog_hard = prog_hard[:150]
    train_prog_hard = prog_hard[150:]

    # 2. Generate high-diversity v3 procedural doc & UI boxes
    print(
        f"Generating {args.n_proc_doc} v3_proc_doc_box + {args.n_proc_ui} v3_proc_ui_box...",
        flush=True,
    )
    proc_boxes = generate_v3_proc_boxes(n_doc=args.n_proc_doc, n_ui=args.n_proc_ui)
    rng.shuffle(proc_boxes)
    val_proc_box = proc_boxes[:120]
    train_proc_box = proc_boxes[120:]

    # 3. Load all zero-contamination box examples + balanced replay from train_v2.jsonl
    v2_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (V2_DIR / "train_v2.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ex = json.loads(line)
            v2_by_source[ex["source"]].append(ex)

    train_v2_boxes: list[dict[str, Any]] = []
    for bsrc in ("coco_box", "refcoco_box", "v2_proc_doc_box", "v2_proc_ui_box"):
        for i, ex in enumerate(v2_by_source.get(bsrc, [])):
            # Verify COCO ID blacklist
            ip = str(ex.get("image_path") or "")
            m = re.search(r"(\d{6,12})", ip)
            if m and (m.group(1).lstrip("0") or "0") in coco_blacklist:
                continue
            # Upgrade any 140-tok box example to 560/280 multi-scale high-res!
            ex = dict(ex)
            ex["vision_token_budget"] = 280 if (i % 7 == 0) else 560
            train_v2_boxes.append(ex)

    # Balanced replay of text/multimodal/public/hard v2 sources (prevents any regression!)
    replay_caps = {
        "v2_probability_exact": 600,
        "v2_temporal_numeric": 500,
        "v2_long_policy": 500,
        "v2_adversarial": 450,
        "v2_tradeoff": 450,
        "v2_paraphrase_routing": 450,
        "v2_pub_gsm_judge": 500,
        "v2_pub_mnli": 500,
        "v2_pub_arc": 450,
        "v2_pub_boolq": 450,
    }
    train_replay: list[dict[str, Any]] = []
    for src, rows in sorted(v2_by_source.items()):
        if src in ("coco_box", "refcoco_box", "v2_proc_doc_box", "v2_proc_ui_box"):
            continue
        cap = replay_caps.get(src, 140)
        rng.shuffle(rows)
        train_replay.extend(rows[:cap])

    train_all = (
        train_distill + train_prog_hard + train_proc_box + train_v2_boxes + train_replay
    )
    rng.shuffle(train_all)

    with (V2_DIR / "val_v2.jsonl").open("r", encoding="utf-8") as fh:
        val_v2 = [json.loads(l) for l in fh if l.strip()]
    val_all = val_v2 + val_distill + val_prog_hard + val_proc_box

    # Final contamination audit across EVERY train + val example
    overlaps = 0
    for ex in train_all + val_all:
        txt = ex.get("text") or ""
        qs = " ".join(f.get("question", "") for f in (ex.get("schema_fields") or []))
        if txt and (ngrams_12(f"{txt} {qs}") & blacklist):
            overlaps += 1
        ip = str(ex.get("image_path") or "")
        m = re.search(r"(\d{6,12})", ip)
        if m and (m.group(1).lstrip("0") or "0") in coco_blacklist:
            overlaps += 1
    assert overlaps == 0, f"Contamination detected: {overlaps} overlaps!"

    (V3_DIR / "train_v3.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_all) + "\n",
        encoding="utf-8",
    )
    (V3_DIR / "val_v3.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_all) + "\n",
        encoding="utf-8",
    )

    summary = {
        "train_total": len(train_all),
        "val_total": len(val_all),
        "contamination_overlaps": overlaps,
        "train_box_total": sum(1 for x in train_all if x.get("box_targets")),
        "train_distilled_total": len(train_distill),
        "train_by_source": dict(
            sorted(Counter(x["source"] for x in train_all).items())
        ),
        "val_by_source": dict(sorted(Counter(x["source"] for x in val_all).items())),
    }
    (V3_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== Quartz v3 Dataset Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
