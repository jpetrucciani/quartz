#!/usr/bin/env python3
"""Distill 1,200+ genuinely diverse, zero-contamination hard reasoning examples for Quartz v4
using the LAN reasoning models (`qwen3.8` + `inkling-2-mini`, `reasoning_effort="low"`).

Targets the exact 6 hard reasoning families where System-1 models have the highest upside:
  1. `temporal_numeric` (320): business-hour SLA math, timezones/DST, billing proration, rate limits, schedules
  2. `long_policy`      (300): 300-550 word multi-section policies with precedence & exception clauses
  3. `multi_hop`        (260): 3-5 hop entity/dependency/delegation/state-update chains with distractors
  4. `ambiguous`        (120): underspecified or conflicting evidence with calibrated `soft_targets`
  5. `tradeoff`         (120): multi-constraint optimization where 3 options each break 1 hard constraint
  6. `judge_hard`       (120): subtle rubric, factual, SQL/code-bug, and contract-compliance judgments

Strictly enforces 0 overlapping 12-grams against ALL JevBench public datasets!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
JEVBENCH_DIR = Path("/tmp/jevbench/datasets")
OUT_DIR = QUARTZ_ROOT / "data" / "quartz_v4"

DOMAINS = [
    "cloud SRE incident management and SLA credits",
    "fintech wire compliance, ACH settlement, and fraud ops",
    "hospital clinical triage and pharmacy dosing protocols",
    "commercial aviation crew scheduling and maintenance",
    "enterprise SaaS billing, seat proration, and renewals",
    "global freight logistics, customs clearance, and cold chain",
    "semiconductor fab yield control and cleanroom alerts",
    "e-commerce marketplace trust, chargebacks, and refunds",
    "cybersecurity SOC alert triage and IAM privilege escalation",
    "insurance underwriting, claims adjustment, and subrogation",
    "electric grid substation dispatch and outage restoration",
    "biotech clinical trial protocol compliance and IRB review",
    "corporate legal procurement, redlines, and vendor security",
    "railway signaling, timetable recovery, and depot routing",
    "telecommunications 5G roaming, spectrum, and peering SLA",
    "HR payroll, international leave compliance, and expense audits",
    "retail inventory allocation, markdowns, and warehouse SLAs",
    "autonomous fleet safety telemetry and geofence overrides",
]

FORMATS = [
    "concise structured incident log with timestamps",
    "realistic internal policy document with numbered sections and exceptions",
    "JSON/YAML operational state payload plus operator memo",
    "multi-message Slack/email thread where later messages supersede earlier ones",
    "tabular ledger or configuration summary with footnotes",
    "narrative operational handoff report",
]

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "temporal_numeric": {
        "count": 320,
        "prompt": (
            "Create 1 genuinely hard, realistic temporal/numeric reasoning multiple-choice decision problem "
            "in the domain of {domain}, presented as a {fmt}. "
            "Require multi-step arithmetic over dates, business hours, timezones, proration, tiered caps, "
            "rollover windows, or cumulative deltas. Make sure the distractors correspond to common off-by-one, "
            "weekend/lunch, or precedence mistakes. Double-check every arithmetic step carefully! "
            "Return ONLY a JSON object with keys: "
            "`context` (string, 90-260 words), `question` (string), `options` (array of 4 distinct short strings), "
            "`answer_idx` (integer 0-3)."
        ),
    },
    "long_policy": {
        "count": 300,
        "prompt": (
            "Create 1 genuinely hard, realistic multi-section policy compliance decision problem in the domain of {domain}. "
            "Write a realistic 280-480 word policy with 4-6 numbered sections INCLUDING explicit exceptions "
            "('unless', 'except when'), thresholds, and a precedence rule ('Section X overrides Section Y when...'), "
            "followed by a concrete case scenario at the end of `context`. "
            "A naive keyword matcher should pick the wrong option, while careful clause-by-clause reading uniquely determines `answer_idx`. "
            "Return ONLY a JSON object with keys: "
            "`context` (string), `question` (string), `options` (array of 4 distinct concise action/decision strings), "
            "`answer_idx` (integer 0-3)."
        ),
    },
    "multi_hop": {
        "count": 260,
        "prompt": (
            "Create 1 genuinely hard 3-to-5-hop relational/state-tracking multiple-choice decision problem "
            "in the domain of {domain}, presented as a {fmt}. "
            "Include at least 3 linked facts/entities, 1 superseded/updated fact (or explicit override/negation), "
            "and 2 plausible distractor facts so solving requires following the full dependency chain. "
            "Return ONLY a JSON object with keys: "
            "`context` (string, 120-280 words), `question` (string), `options` (array of 4 distinct strings), "
            "`answer_idx` (integer 0-3)."
        ),
    },
    "ambiguous": {
        "count": 120,
        "prompt": (
            "Create 1 realistic ambiguous or conflicting-evidence decision problem in the domain of {domain}, "
            "presented as a {fmt}. "
            "Two options should be genuinely plausible given partial/conflicting signals OR key deciding info should be missing. "
            "Provide calibrated probability weights `soft_probs` (array of 4 floats summing to 1.0, max prob between 0.35 and 0.65) "
            "reflecting true epistemic uncertainty, and set `answer_idx` to the argmax of `soft_probs` "
            "(for 50% of problems make the best option an explicit clarification/escalation option). "
            "Return ONLY a JSON object with keys: "
            "`context` (string, 100-220 words), `question` (string), `options` (array of 4 distinct strings), "
            "`answer_idx` (integer 0-3), `soft_probs` (array of 4 floats summing to 1.0)."
        ),
    },
    "tradeoff": {
        "count": 120,
        "prompt": (
            "Create 1 realistic multi-constraint engineering/operations tradeoff decision problem in the domain of {domain}, "
            "presented as a {fmt}. "
            "Specify 3-4 hard numeric/policy constraints (e.g., latency, budget, compliance, RTO) and 4 candidate choices "
            "where 3 candidates each violate exactly 1 subtle hard constraint and ONLY 1 candidate satisfies every hard constraint. "
            "Return ONLY a JSON object with keys: "
            "`context` (string, 130-280 words), `question` (string), `options` (array of 4 distinct strings), "
            "`answer_idx` (integer 0-3)."
        ),
    },
    "judge_hard": {
        "count": 120,
        "prompt": (
            "Create 1 hard evaluation/judgment decision problem in the domain of {domain}, presented as a {fmt}. "
            "Present a proposed action, code snippet, SQL query, clinical note, or contract clause alongside strict rubric criteria, "
            "where a subtle defect (edge case, off-by-one, missing guard, silent data leak, or hidden non-compliance) determines the verdict. "
            "Return ONLY a JSON object with keys: "
            "`context` (string, 120-260 words), `question` (string), `options` (array of 4 distinct verdict strings), "
            "`answer_idx` (integer 0-3)."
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


def load_jevbench_ngrams() -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()
    pub = JEVBENCH_DIR / "public"
    if pub.exists():
        for jf in pub.glob("*.jsonl"):
            with jf.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    st = row.get("state", "")
                    if isinstance(st, dict):
                        st = json.dumps(st, sort_keys=True)
                    q = row.get("question", {})
                    instr = q.get("instructions", "") if isinstance(q, dict) else str(q)
                    ngrams |= ngrams_12(f"{st} {instr}")
    return ngrams


def extract_json_obj(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if not s:
        return None
    # Strip markdown fences
    if "```" in s:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
        if m:
            s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
    except Exception:
        pass
    # Fallback: find outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def call_teacher(
    base_url: str, api_key: str, model: str, prompt: str, timeout: int = 90
) -> dict[str, Any] | None:
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert benchmark author creating original, rigorous, verified multiple-choice "
                    "decision scenarios. Return ONLY a single valid JSON object with no extra commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 3000,
        "temperature": 0.85,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content") or ""
            return extract_json_obj(content)
        except Exception:
            if attempt == 0:
                time.sleep(1.5)
    return None


def to_decision_example(
    obj: dict[str, Any],
    *,
    ex_id: str,
    family: str,
    model_name: str,
    jev_ngrams: set[tuple[str, ...]],
) -> dict[str, Any] | None:
    ctx = str(obj.get("context") or "").strip()
    q = str(obj.get("question") or "").strip()
    opts_raw = obj.get("options")
    ans_idx = obj.get("answer_idx")
    if not ctx or len(ctx) < 60 or not q or not isinstance(opts_raw, list):
        return None
    opts = [str(o).strip() for o in opts_raw if str(o).strip()]
    if len(opts) < 3 or len(opts) > 5 or len(set(o.lower() for o in opts)) != len(opts):
        return None
    if not isinstance(ans_idx, int) or ans_idx < 0 or ans_idx >= len(opts):
        return None

    # Strict 0-overlap JevBench 12-gram check!
    ex_ngrams = ngrams_12(f"{ctx} {q}")
    if ex_ngrams and (ex_ngrams & jev_ngrams):
        return None

    soft_targets: dict[str, list[float]] = {}
    if isinstance(obj.get("soft_probs"), list) and len(obj["soft_probs"]) == len(opts):
        try:
            sp = [max(0.0, float(x)) for x in obj["soft_probs"]]
            s_sum = sum(sp)
            if s_sum > 0.1:
                sp = [round(x / s_sum, 4) for x in sp]
                # Ensure argmax agrees with answer_idx
                ans_idx = int(max(range(len(sp)), key=lambda i: sp[i]))
                soft_targets["decision"] = sp
        except Exception:
            pass

    return {
        "id": ex_id,
        "source": f"v4_distill_{family}",
        "text": ctx,
        "image_path": None,
        "audio_path": None,
        "video_path": None,
        "video_frames": [],
        "video_fps": 1.0,
        "video_max_frames": 8,
        "video_token_budget": 70,
        "video_extract_audio": False,
        "audio_duration_sec": None,
        "video_duration_sec": None,
        "vision_token_budget": 140,
        "schema_fields": [
            {
                "id": "decision",
                "type": "noul",
                "question": q,
                "options": opts,
                "modality": "text",
            }
        ],
        "hard_targets": {"decision": ans_idx},
        "multi_targets": {},
        "soft_targets": soft_targets,
        "time_span_targets": {},
        "time_span_present": {},
        "box_targets": {},
        "box_present": {},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {},
        "is_conflict": False,
        "group_id": f"{family}_{model_name}",
        "is_hard": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distill zero-contamination v4 hard text reasoning examples"
    )
    parser.add_argument(
        "--out", type=Path, default=OUT_DIR / "distilled_hard_text.jsonl"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--models", nargs="+", default=["qwen3.8", "inkling-2-mini"])
    parser.add_argument(
        "--scale", type=float, default=1.0, help="Multiplier on target counts"
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    base_url = os.environ.get("OPENAI_API_BASE", "https://llm.cobi.dev/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "sk-local")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    jev_ngrams = load_jevbench_ngrams()
    print(
        f"Loaded {len(jev_ngrams):,} JevBench 12-grams for strict 0-overlap filtering.",
        flush=True,
    )

    # Resumable: count existing per family
    existing_counts: Counter[str] = Counter()
    seen_texts: set[str] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                fam = str(d.get("source", "")).replace("v4_distill_", "")
                existing_counts[fam] += 1
                seen_texts.add(str(d.get("text", ""))[:120].lower())
    print(f"Resuming from existing: {dict(existing_counts)}", flush=True)

    rng = random.Random(args.seed)
    tasks: list[tuple[str, int, str, str, str]] = []
    idx_counter = sum(existing_counts.values())
    for fam, spec in FAMILY_SPECS.items():
        target = int(round(spec["count"] * args.scale))
        need = max(0, target - existing_counts[fam])
        # Oversubscribe by 15% for parse/filter buffer
        for k in range(int(need * 1.15)):
            dom = DOMAINS[(idx_counter + k) % len(DOMAINS)]
            fmt = FORMATS[(idx_counter + k * 3) % len(FORMATS)]
            model = args.models[(idx_counter + k) % len(args.models)]
            prompt = spec["prompt"].format(domain=dom, fmt=fmt)
            tasks.append((fam, k, model, dom, prompt))
        idx_counter += need

    rng.shuffle(tasks)
    print(
        f"Scheduled {len(tasks)} teacher calls across {args.models} (workers={args.workers})...",
        flush=True,
    )

    lock = threading.Lock()
    saved_counts = Counter(existing_counts)
    targets = {
        fam: int(round(spec["count"] * args.scale))
        for fam, spec in FAMILY_SPECS.items()
    }
    total_target = sum(targets.values())
    ok_new = 0
    failed = 0
    t0 = time.time()

    fh_out = args.out.open("a", encoding="utf-8")

    def worker(task: tuple[str, int, str, str, str]) -> bool:
        nonlocal ok_new, failed
        fam, k, model, _dom, prompt = task
        with lock:
            if saved_counts[fam] >= targets[fam]:
                return False
        obj = call_teacher(base_url, api_key, model, prompt)
        if obj is None:
            with lock:
                failed += 1
            return False
        with lock:
            if saved_counts[fam] >= targets[fam]:
                return False
            ex_id = f"v4d_{fam}_{saved_counts[fam]:04d}"
            ex = to_decision_example(
                obj, ex_id=ex_id, family=fam, model_name=model, jev_ngrams=jev_ngrams
            )
            if ex is None:
                failed += 1
                return False
            sig = ex["text"][:120].lower()
            if sig in seen_texts:
                failed += 1
                return False
            seen_texts.add(sig)
            fh_out.write(json.dumps(ex, ensure_ascii=False) + "\n")
            fh_out.flush()
            saved_counts[fam] += 1
            ok_new += 1
            tot_now = sum(saved_counts.values())
            if ok_new % 25 == 0 or tot_now == total_target:
                el = time.time() - t0
                rate = ok_new / max(el, 0.1)
                print(
                    f"  [distill] saved={tot_now}/{total_target} (+{ok_new}, fail={failed}, {rate:.2f}/s, {el/60:.1f}m) "
                    f"by_fam={dict(saved_counts)}",
                    flush=True,
                )
            return True

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(worker, t) for t in tasks]
            for f in concurrent.futures.as_completed(futs):
                _ = f.result()
    finally:
        fh_out.close()

    print(
        f"DONE! Total distilled={sum(saved_counts.values())} -> {args.out} ({dict(saved_counts)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
