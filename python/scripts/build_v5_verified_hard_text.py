#!/usr/bin/env python3
"""Python-Verified Hard Reasoning & Concise System-2 CoT Generator for Quartz v5.

Generates 100% mathematically & logically exact hard reasoning problems across 6 families:
  1. `v5_py_temporal_numeric` : Real `zoneinfo` timezone/DST business-hour SLA deadlines,
                                tiered SaaS seat proration (leap-year aware), and sliding-window
                                duty/rate-limit audits with voided/amended entries.
  2. `v5_py_long_policy`      : 320-520 word 5-section policy documents with Definitions,
                                Standard Rules, Exceptions, Precedence/Amendment Overrides,
                                executed by a deterministic Python rule engine.
  3. `v5_py_multi_hop`        : 4-6 hop entity/owner/cluster/SLA dependency chains with
                                distractors and timestamped superseding updates.
  4. `v5_py_tradeoff`         : 4-candidate numerical tradeoff tables where naive leaders fail
                                hard disqualifiers and a weighted rubric decides survivors.
  5. `v5_py_probability`      : Exact Bayesian posteriors & series-parallel reliability math
                                emitting exact calibrated `soft_targets` + argmax + CoT.
  6. `v5_py_ambiguous`        : Balanced genuinely-ambiguous/conflicting vs resolvable-with-
                                irrelevant-missing-field cases with calibrated `soft_targets`.

Emits BOTH:
  - System-1 `DecisionExample` dicts (exact Quartz schema)
  - System-2 concise CoT chat records matching `bench_jevbench_cascade.py`'s exact prompt format
    ending with `FINAL: <exact choice label>`.

Optionally verbalizes a subset of `temporal_numeric` & `long_policy` items into richer natural
prose via LAN LLM (`OPENAI_API_BASE`, `qwen3.8` / `inkling-2-mini`, `reasoning_effort="low"`)
while programmatically verifying every critical number/date/ID is preserved and keeping Python's
100% verified answer & CoT!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from audit_v5_contamination import (
    JevBenchContaminationFilter,
    extract_example_text,
)  # noqa: E402

TIMEZONES = [
    ("America/New_York", "ET"),
    ("America/Chicago", "CT"),
    ("America/Los_Angeles", "PT"),
    ("Europe/London", "London"),
    ("Europe/Berlin", "CET"),
    ("Asia/Tokyo", "JST"),
    ("Asia/Singapore", "SGT"),
    ("UTC", "UTC"),
]

# Real dates including DST transitions in 2025/2026 & leap year Feb 2024/2028
CANDIDATE_DATES = [
    date(2025, 1, 14),
    date(2025, 2, 18),
    date(2025, 3, 7),
    date(2025, 3, 10),
    date(2025, 3, 28),
    date(2025, 4, 15),
    date(2025, 5, 22),
    date(2025, 6, 19),
    date(2025, 7, 10),
    date(2025, 8, 28),
    date(2025, 9, 12),
    date(2025, 10, 24),
    date(2025, 10, 31),
    date(2025, 11, 3),
    date(2025, 12, 11),
    date(2026, 1, 22),
    date(2026, 2, 26),
    date(2026, 3, 6),
    date(2026, 3, 9),
    date(2026, 3, 27),
    date(2026, 4, 21),
    date(2026, 5, 14),
    date(2026, 6, 25),
    date(2026, 7, 16),
    date(2026, 8, 13),
    date(2026, 9, 17),
    date(2026, 10, 23),
    date(2026, 10, 30),
    date(2026, 11, 2),
    date(2026, 11, 19),
]

COMPANIES = [
    "Helios Cloud",
    "Meridian Payments",
    "Cobalt Freight",
    "Vanguard BioLabs",
    "Northstar Grid",
    "Crestline Health",
    "Solstice Telecom",
    "Redwood Semiconductor",
    "Arbor Logistics",
    "Pinnacle Rail",
    "Stratos Aviation",
    "Veridian Insure",
    "Kestrel Security",
    "Boreal Treasury",
    "Cascade Biotech",
    "Aurelia Retail",
]

PEOPLE = [
    "Elena Vance",
    "Marcus Chen",
    "Priya Nair",
    "Tomasz Kowalski",
    "Hana Sato",
    "David Okafor",
    "Sofia Morales",
    "Liam Gallagher",
    "Nadia Al-Mansoor",
    "Owen Brooks",
    "Claire Beaumont",
    "Rohan Patel",
    "Ingrid Lindholm",
    "Gabriel Silva",
    "Mei-Ling Zhou",
    "Samuel Adeyemi",
    "Rachel Kim",
    "Victor Petrov",
    "Amara Diallo",
    "Lucas Meyer",
]

REGIONS = [
    "us-east",
    "us-west",
    "eu-central",
    "eu-west",
    "ap-northeast",
    "ap-southeast",
]
TIERS = ["Standard", "Business", "Enterprise", "Strategic"]


def make_decision_example(
    *,
    ex_id: str,
    source: str,
    text: str,
    question: str,
    options: list[str],
    answer_idx: int,
    soft_probs: list[float] | None = None,
    field_type: str = "choice",
    is_hard: bool = True,
) -> dict[str, Any]:
    soft_targets = {}
    if soft_probs is not None:
        s = sum(soft_probs) or 1.0
        soft_targets = {"decision": [round(float(p) / s, 6) for p in soft_probs]}
    return {
        "id": ex_id,
        "source": source,
        "text": text,
        "image_path": None,
        "audio_path": None,
        "video_path": None,
        "video_frames": [],
        "video_fps": 1.0,
        "video_max_frames": 8,
        "video_token_budget": 70,
        "video_extract_audio": True,
        "audio_duration_sec": None,
        "video_duration_sec": None,
        "vision_token_budget": 140,
        "schema_fields": [
            {
                "id": "decision",
                "type": field_type,
                "question": question,
                "options": options,
                "modality": None,
            }
        ],
        "hard_targets": {"decision": int(answer_idx)},
        "multi_targets": {},
        "soft_targets": soft_targets,
        "time_span_targets": {},
        "time_span_present": {},
        "box_targets": {},
        "box_present": {},
        "text_span_targets": {},
        "text_span_present": {},
        "is_abstention": {
            "decision": options[answer_idx]
            in ("insufficient_information", "escalate_for_verification")
        },
        "is_conflict": False,
        "group_id": None,
        "is_hard": is_hard,
    }


def make_s2_cot_record(
    *,
    ex_id: str,
    source: str,
    context: str,
    question: str,
    options: list[str],
    answer_label: str,
    cot_steps: str,
) -> dict[str, Any]:
    """Match exact `bench_jevbench_cascade.py` System-2 escalation prompt & FINAL format."""
    opts_fmt = "\n".join(f"- {opt}" for opt in options)
    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Valid choices:\n{opts_fmt}\n\n"
        f"Think step-by-step concisely (verify any dates, arithmetic, exceptions, or overrides), "
        f"then end your response with a single line: FINAL: <exact choice label>"
    )
    assistant_resp = f"{cot_steps.strip()}\nFINAL: {answer_label}"
    return {
        "id": f"s2_{ex_id}",
        "source": source,
        "label": answer_label,
        "labels": options,
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_resp},
        ],
    }


# ---------------------------------------------------------------------------
# 1. TEMPORAL & NUMERIC (ZoneInfo Business-Hour SLA, Proration, Window Audit)
# ---------------------------------------------------------------------------


def business_minutes_between(
    start_utc: datetime,
    end_utc: datetime,
    biz_tz: ZoneInfo,
    open_hour: int,
    close_hour: int,
    holidays: set[date],
    freeze_window_utc: tuple[datetime, datetime] | None = None,
) -> int:
    """Exact minute-by-minute business minutes between two UTC timestamps."""
    if end_utc <= start_utc:
        return 0
    total = 0
    # Iterate day-by-day in biz_tz for speed & exactness (DST-safe!)
    s_loc = start_utc.astimezone(biz_tz)
    e_loc = end_utc.astimezone(biz_tz)
    cur_d = s_loc.date()
    end_d = e_loc.date()
    while cur_d <= end_d:
        if cur_d.weekday() < 5 and cur_d not in holidays:
            day_open = datetime(
                cur_d.year, cur_d.month, cur_d.day, open_hour, 0, tzinfo=biz_tz
            ).astimezone(ZoneInfo("UTC"))
            day_close = datetime(
                cur_d.year, cur_d.month, cur_d.day, close_hour, 0, tzinfo=biz_tz
            ).astimezone(ZoneInfo("UTC"))
            seg_s = max(start_utc, day_open)
            seg_e = min(end_utc, day_close)
            if seg_e > seg_s:
                mins = int((seg_e - seg_s).total_seconds() // 60)
                if freeze_window_utc is not None:
                    fs, fe = freeze_window_utc
                    ov_s = max(seg_s, fs)
                    ov_e = min(seg_e, fe)
                    if ov_e > ov_s:
                        mins -= int((ov_e - ov_s).total_seconds() // 60)
                total += max(0, mins)
        cur_d += timedelta(days=1)
    return total


def gen_temporal_sla(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    tz_open_name, tz_open_abbr = rng.choice(TIMEZONES)
    tz_biz_name, tz_biz_abbr = rng.choice(TIMEZONES)
    tz_res_name, tz_res_abbr = rng.choice(TIMEZONES)
    tz_open = ZoneInfo(tz_open_name)
    tz_biz = ZoneInfo(tz_biz_name)
    tz_res = ZoneInfo(tz_res_name)

    base_d = rng.choice(CANDIDATE_DATES)
    open_h = rng.choice([8, 9])
    close_h = rng.choice([17, 18])
    start_h = rng.randint(7, 20)
    start_m = rng.choice([0, 15, 30, 45])
    t_open_loc = datetime(
        base_d.year, base_d.month, base_d.day, start_h, start_m, tzinfo=tz_open
    )
    t_open_utc = t_open_loc.astimezone(ZoneInfo("UTC"))

    # Add 4 to 96 wall-clock hours
    delta_h = rng.randint(4, 96)
    delta_m = rng.choice([0, 15, 30, 45])
    t_res_utc = t_open_utc + timedelta(hours=delta_h, minutes=delta_m)
    t_res_loc = t_res_utc.astimezone(tz_res)

    # Optional holiday on a nearby weekday
    holidays: set[date] = set()
    holiday_str = "none"
    if rng.random() < 0.55:
        for off in (1, 2, 3):
            hd = t_open_utc.astimezone(tz_biz).date() + timedelta(days=off)
            if hd.weekday() < 5:
                holidays.add(hd)
                holiday_str = hd.isoformat()
                break

    # Optional planned maintenance freeze window
    freeze_utc = None
    freeze_str = "none"
    if rng.random() < 0.45:
        f_start = t_open_utc + timedelta(hours=rng.randint(1, max(2, delta_h // 2)))
        f_dur = rng.choice([60, 90, 120, 180])
        freeze_utc = (f_start, f_start + timedelta(minutes=f_dur))
        freeze_str = f"{freeze_utc[0].strftime('%Y-%m-%d %H:%M UTC')} to {freeze_utc[1].strftime('%Y-%m-%d %H:%M UTC')} ({f_dur} min)"

    biz_mins = business_minutes_between(
        t_open_utc, t_res_utc, tz_biz, open_h, close_h, holidays, freeze_utc
    )
    biz_hrs = biz_mins / 60.0

    # SLA credit thresholds tailored around typical business-hour ranges
    t_minor = rng.choice([4, 6, 8])
    t_major = t_minor + rng.choice([4, 6, 8])
    t_crit = t_major + rng.choice([6, 8, 12])

    options = [
        "no_breach_0pct",
        "minor_breach_10pct",
        "major_breach_25pct",
        "critical_breach_50pct",
    ]
    if biz_mins <= t_minor * 60:
        ans_idx = 0
    elif biz_mins <= t_major * 60:
        ans_idx = 1
    elif biz_mins <= t_crit * 60:
        ans_idx = 2
    else:
        ans_idx = 3

    ticket_id = f"INC-{rng.randint(10400, 99800)}"
    fmt_choice = rng.choice(["json", "log", "memo"])
    if fmt_choice == "json":
        state = json.dumps(
            {
                "provider": company,
                "ticket_id": ticket_id,
                "opened_at": t_open_loc.strftime("%Y-%m-%d %H:%M %Z")
                + f" ({tz_open_name})",
                "resolved_at": t_res_loc.strftime("%Y-%m-%d %H:%M %Z")
                + f" ({tz_res_name})",
                "sla_clock": {
                    "timezone": tz_biz_name,
                    "business_hours": f"Mon-Fri {open_h:02d}:00-{close_h:02d}:00",
                    "company_holiday": holiday_str,
                    "paused_maintenance_window": freeze_str,
                },
                "credit_tiers_business_hours": {
                    "no_breach_0pct": f"<= {t_minor}h",
                    "minor_breach_10pct": f"> {t_minor}h and <= {t_major}h",
                    "major_breach_25pct": f"> {t_major}h and <= {t_crit}h",
                    "critical_breach_50pct": f"> {t_crit}h",
                },
            },
            indent=2,
        )
    elif fmt_choice == "log":
        state = (
            f"[{company} SLA Audit Log | {ticket_id}]\n"
            f"EVENT OPENED   : {t_open_loc.strftime('%Y-%m-%d %H:%M %Z')} (IANA: {tz_open_name})\n"
            f"EVENT RESOLVED : {t_res_loc.strftime('%Y-%m-%d %H:%M %Z')} (IANA: {tz_res_name})\n"
            f"SLA CLOCK TZ   : {tz_biz_name} (Mon-Fri {open_h:02d}:00-{close_h:02d}:00 local; weekends excluded)\n"
            f"HOLIDAY EXCL   : {holiday_str}\n"
            f"FREEZE PAUSE   : {freeze_str}\n"
            f"CREDIT BANDS   : <= {t_minor}h -> no_breach_0pct | <= {t_major}h -> minor_breach_10pct | "
            f"<= {t_crit}h -> major_breach_25pct | > {t_crit}h -> critical_breach_50pct"
        )
    else:
        state = (
            f"Subject: SLA Credit Review for {ticket_id} ({company})\n"
            f"The incident was logged at {t_open_loc.strftime('%Y-%m-%d %H:%M %Z')} ({tz_open_name}) "
            f"and closed at {t_res_loc.strftime('%Y-%m-%d %H:%M %Z')} ({tz_res_name}). "
            f"Under the Master Services Agreement, SLA time accrues strictly during {tz_biz_name} business hours "
            f"(Monday-Friday, {open_h:02d}:00-{close_h:02d}:00 local time), excluding weekends, holiday {holiday_str}, "
            f"and planned maintenance pause ({freeze_str}). "
            f"SLA credit tiers by accrued business time: <= {t_minor}h = no_breach_0pct; "
            f"> {t_minor}h to {t_major}h = minor_breach_10pct; > {t_major}h to {t_crit}h = major_breach_25pct; "
            f"> {t_crit}h = critical_breach_50pct."
        )

    question = f"Which SLA credit tier applies to {ticket_id} based on exact accrued business hours?"
    o_biz = t_open_utc.astimezone(tz_biz).strftime("%Y-%m-%d %H:%M %Z")
    r_biz = t_res_utc.astimezone(tz_biz).strftime("%Y-%m-%d %H:%M %Z")
    cot = (
        f"1. Convert timestamps to SLA timezone ({tz_biz_name}): opened = {o_biz} ({t_open_utc.strftime('%Y-%m-%d %H:%M UTC')}), "
        f"resolved = {r_biz} ({t_res_utc.strftime('%Y-%m-%d %H:%M UTC')}).\n"
        f"2. Count Mon-Fri {open_h:02d}:00-{close_h:02d}:00 local minutes excluding holiday ({holiday_str}) and maintenance freeze ({freeze_str}).\n"
        f"3. Exact accrued business time = {biz_mins} minutes ({biz_hrs:.2f} hours).\n"
        f"4. Compare {biz_hrs:.2f}h against thresholds ({t_minor}h / {t_major}h / {t_crit}h) -> {options[ans_idx]}."
    )
    ex_id = f"v5_py_tn_sla_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        text=state,
        question=question,
        options=options,
        answer_idx=ans_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        context=state,
        question=question,
        options=options,
        answer_label=options[ans_idx],
        cot_steps=cot,
    )
    anchors = [
        ticket_id,
        str(t_minor),
        str(t_major),
        str(t_crit),
        t_open_loc.strftime("%Y-%m-%d"),
        t_res_loc.strftime("%Y-%m-%d"),
    ]
    return dec, s2, anchors


def gen_temporal_proration(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    acct_id = f"ACC-{rng.randint(2000, 9999)}"
    year = rng.choice([2024, 2025, 2026, 2028])  # includes leap years!
    month = rng.choice([1, 2, 3, 4, 6, 9, 11, 12])
    # Exact days in month
    next_m = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    days_in_month = (next_m - date(year, month, 1)).days
    change_day = rng.randint(4, days_in_month - 3)
    change_date = date(year, month, change_day)
    # Inclusive of change_date: remaining days = days_in_month - change_day + 1
    rem_days = days_in_month - change_day + 1
    before_days = change_day - 1

    old_seats = rng.choice([20, 30, 40, 50, 60, 80])
    added_seats = rng.choice([15, 25, 30, 40, 50, 70])
    new_seats = old_seats + added_seats

    # Marginal tiered pricing per seat/month: first tier_cap seats @ rate1, above @ rate2
    tier_cap = rng.choice([50, 60, 75])
    rate1 = rng.choice([24, 30, 36, 40, 48])
    rate2 = rate1 - rng.choice([6, 8, 10])

    def monthly_cost(seats: int) -> float:
        if seats <= tier_cap:
            return float(seats * rate1)
        return float(tier_cap * rate1 + (seats - tier_cap) * rate2)

    old_monthly = monthly_cost(old_seats)
    new_monthly = monthly_cost(new_seats)
    exact_charge = round(
        old_monthly * (before_days / days_in_month)
        + new_monthly * (rem_days / days_in_month),
        2,
    )

    # Create 4 plausible distractors (off-by-1 day, flat rate1, unprorated new_monthly, wrong leap year)
    d1 = round(
        old_monthly * ((before_days + 1) / days_in_month)
        + new_monthly * ((rem_days - 1) / days_in_month),
        2,
    )
    d2 = round(
        (old_seats * rate1) * (before_days / days_in_month)
        + (new_seats * rate1) * (rem_days / days_in_month),
        2,
    )
    d3 = round(new_monthly, 2)
    d4 = round(old_monthly + (new_monthly - old_monthly) * (rem_days / 30.0), 2)

    cands = [exact_charge]
    for d in (
        d1,
        d2,
        d3,
        d4,
        round(exact_charge * 1.08, 2),
        round(exact_charge * 0.91, 2),
    ):
        if all(abs(d - c) >= 1.50 for c in cands):
            cands.append(d)
        if len(cands) == 4:
            break
    cands.sort()
    ans_idx = cands.index(exact_charge)
    options = [f"${c:,.2f}" for c in cands]

    state = (
        f"Billing Statement Spec — {company} ({acct_id})\n"
        f"- Billing cycle: {year}-{month:02d} (exact calendar days in month apply)\n"
        f"- Initial seat count on {year}-{month:02d}-01: {old_seats} seats\n"
        f"- Mid-cycle upgrade effective {change_date.isoformat()} (inclusive of effective date): +{added_seats} seats (total {new_seats} seats)\n"
        f"- Marginal monthly pricing: first {tier_cap} seats at ${rate1}/seat/mo; seats above {tier_cap} at ${rate2}/seat/mo\n"
        f"- Proration rule: daily exact ratio (days_at_old_count / days_in_month) * old_monthly + (days_at_new_count / days_in_month) * new_monthly, rounded to nearest cent."
    )
    question = f"What is the exact prorated invoice amount for {acct_id} in {year}-{month:02d}?"
    cot = (
        f"1. {year}-{month:02d} has {days_in_month} calendar days. Effective {change_date.isoformat()} inclusive gives "
        f"{before_days} days at {old_seats} seats and {rem_days} days at {new_seats} seats.\n"
        f"2. Monthly cost for {old_seats} seats = ${old_monthly:,.2f}; for {new_seats} seats "
        f"(first {tier_cap} @ ${rate1}, excess {max(0, new_seats - tier_cap)} @ ${rate2}) = ${new_monthly:,.2f}.\n"
        f"3. Prorated total = ${old_monthly:,.2f}*({before_days}/{days_in_month}) + ${new_monthly:,.2f}*({rem_days}/{days_in_month}) = ${exact_charge:,.2f}."
    )
    ex_id = f"v5_py_tn_pro_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        text=state,
        question=question,
        options=options,
        answer_idx=ans_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        context=state,
        question=question,
        options=options,
        answer_label=options[ans_idx],
        cot_steps=cot,
    )
    anchors = [
        acct_id,
        str(year),
        change_date.isoformat(),
        str(old_seats),
        str(added_seats),
        str(rate1),
        str(rate2),
    ]
    return dec, s2, anchors


def gen_temporal_window_audit(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    entity_id = f"UNIT-{rng.randint(100, 999)}"
    base_dt = datetime(
        2026, rng.randint(1, 11), rng.randint(1, 24), 8, 0, tzinfo=ZoneInfo("UTC")
    )
    window_hrs = rng.choice([6, 8, 12])
    limit = rng.choice([120, 180, 240, 300])

    # Generate 5 events + 1 void/correction
    n_ev = 5
    events = []
    cur = base_dt
    for k in range(n_ev):
        cur = cur + timedelta(minutes=rng.randint(35, 140))
        val = rng.randint(25, 95)
        events.append({"ev_id": f"E{k+1}", "ts": cur, "val": val, "void": False})

    void_idx = rng.randint(0, n_ev - 2)
    events[void_idx]["void"] = True
    # Check sliding window ending at last event timestamp
    end_ts = events[-1]["ts"]
    win_start = end_ts - timedelta(hours=window_hrs)

    active_sum = sum(
        e["val"] for e in events if not e["void"] and win_start <= e["ts"] <= end_ts
    )
    ratio = active_sum / limit
    options = [
        "compliant_normal",
        "warning_above_85pct",
        "breach_throttle",
        "severe_breach_halt",
    ]
    if active_sum <= int(0.85 * limit):
        ans_idx = 0
    elif active_sum <= limit:
        ans_idx = 1
    elif active_sum <= int(1.25 * limit):
        ans_idx = 2
    else:
        ans_idx = 3

    lines = [
        f"Operational Rate/Duty Audit — {company} ({entity_id})",
        f"Rule: Evaluate the trailing {window_hrs}-hour rolling window ending at the final event ({end_ts.strftime('%Y-%m-%d %H:%M UTC')}), inclusive of endpoints. Voided entries must be excluded.",
        f"Thresholds (limit = {limit} units): <= {int(0.85 * limit)} -> compliant_normal; <= {limit} -> warning_above_85pct; <= {int(1.25 * limit)} -> breach_throttle; > {int(1.25 * limit)} -> severe_breach_halt.",
        "Event Ledger:",
    ]
    for e in events:
        lines.append(
            f"  - {e['ev_id']} | {e['ts'].strftime('%Y-%m-%d %H:%M UTC')} | units={e['val']}"
        )
    lines.append(
        f"Audit Addendum: Entry {events[void_idx]['ev_id']} was VOIDED due to duplicate sensor ingestion and must be excluded."
    )

    state = "\n".join(lines)
    question = f"What is the exact compliance status for {entity_id} at {end_ts.strftime('%H:%M UTC')}?"
    kept = [
        f"{e['ev_id']}({e['val']})"
        for e in events
        if not e["void"] and win_start <= e["ts"] <= end_ts
    ]
    cot = (
        f"1. Rolling {window_hrs}h window ends {end_ts.strftime('%Y-%m-%d %H:%M UTC')} -> starts {win_start.strftime('%Y-%m-%d %H:%M UTC')}.\n"
        f"2. Exclude voided entry {events[void_idx]['ev_id']} and any event before {win_start.strftime('%H:%M UTC')}.\n"
        f"3. Active events in window: {', '.join(kept) if kept else 'none'} -> sum = {active_sum} units.\n"
        f"4. Compare {active_sum} against thresholds ({int(0.85*limit)} / {limit} / {int(1.25*limit)}) -> {options[ans_idx]}."
    )
    ex_id = f"v5_py_tn_win_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        text=state,
        question=question,
        options=options,
        answer_idx=ans_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_temporal_numeric",
        context=state,
        question=question,
        options=options,
        answer_label=options[ans_idx],
        cot_steps=cot,
    )
    anchors = [entity_id, str(limit), events[void_idx]["ev_id"], str(window_hrs)]
    return dec, s2, anchors


# ---------------------------------------------------------------------------
# 2. EXECUTABLE MULTI-SECTION POLICY ENGINE (Exceptions & Precedence Overrides)
# ---------------------------------------------------------------------------

POLICY_DOMAINS = [
    {
        "name": "Corporate Wire & Treasury Compliance",
        "actions": [
            "auto_approve",
            "dual_officer_review",
            "compliance_hold",
            "hard_reject",
        ],
        "metric_name": "wire_amount_usd",
        "metric_unit": "USD",
        "std_thresh": (25000, 100000),
        "risk_flag": "sanctioned_corridor",
        "waiver_flag": "pre_approved_treasury_waiver",
        "amend_cond": "quarter_end_freeze",
        "tier_attr": "counterparty_tier",
    },
    {
        "name": "Cloud IAM Production Privilege Escalation",
        "actions": ["auto_grant", "peer_lead_approval", "secops_review", "deny_access"],
        "metric_name": "requested_ttl_hours",
        "metric_unit": "hours",
        "std_thresh": (4, 24),
        "risk_flag": "unpatched_endpoint_posture",
        "waiver_flag": "active_sev1_incident_token",
        "amend_cond": "change_freeze_active",
        "tier_attr": "environment_tier",
    },
    {
        "name": "Marketplace Dispute & Chargeback Resolution",
        "actions": [
            "auto_refund",
            "partial_credit_offer",
            "trust_safety_review",
            "deny_claim",
        ],
        "metric_name": "dispute_value_usd",
        "metric_unit": "USD",
        "std_thresh": (150, 750),
        "risk_flag": "account_abuse_strike",
        "waiver_flag": "verified_carrier_loss_affidavit",
        "amend_cond": "holiday_surge_amendment",
        "tier_attr": "buyer_loyalty_tier",
    },
    {
        "name": "Clinical Pharmacy & Prior Authorization Protocol",
        "actions": [
            "standard_dispense",
            "pharmacist_consult",
            "medical_director_review",
            "contraindicated_block",
        ],
        "metric_name": "cumulative_dose_mg",
        "metric_unit": "mg",
        "std_thresh": (200, 600),
        "risk_flag": "severe_interaction_alert",
        "waiver_flag": "specialist_board_override",
        "amend_cond": "formulary_shortage_directive",
        "tier_attr": "acuity_tier",
    },
    {
        "name": "Customs Export Control & Cold-Chain Release",
        "actions": [
            "expedited_release",
            "broker_secondary_check",
            "regulatory_quarantine",
            "seize_and_reject",
        ],
        "metric_name": "declared_value_usd",
        "metric_unit": "USD",
        "std_thresh": (50000, 200000),
        "risk_flag": "restricted_end_user_match",
        "waiver_flag": "trusted_exporter_certificate",
        "amend_cond": "port_inspection_bulletin",
        "tier_attr": "shipment_tier",
    },
    {
        "name": "Enterprise SaaS Procurement & Vendor Security",
        "actions": [
            "fast_track_sign",
            "legal_redline_review",
            "ciso_full_audit",
            "reject_vendor",
        ],
        "metric_name": "annual_contract_usd",
        "metric_unit": "USD",
        "std_thresh": (40000, 150000),
        "risk_flag": "unencrypted_pii_subprocessor",
        "waiver_flag": "soc2_type2_clean_bridge",
        "amend_cond": "q4_audit_tightening",
        "tier_attr": "data_classification_tier",
    },
]


def gen_long_policy(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    dom = rng.choice(POLICY_DOMAINS)
    company = rng.choice(COMPANIES)
    case_id = f"CASE-{rng.randint(10000, 99999)}"
    actions = dom["actions"]
    a_auto, a_mid, a_esc, a_block = actions
    lo, hi = dom["std_thresh"]
    lo_val = int(lo * rng.choice([0.8, 1.0, 1.2]))
    hi_val = int(hi * rng.choice([0.8, 1.0, 1.2]))
    amend_lo = int(lo_val * 0.5)

    # Target balanced branch outcomes:
    # 0: standard rule, 1: exception 3.1 (waiver), 2: exception 3.2 (high-tier elevation),
    # 3: amendment 4.2 override (suspends waiver OR lowers threshold), 4: absolute hard block 4.1
    branch = idx % 5
    risk_flag = False
    waiver_flag = False
    amend_active = False
    tier = rng.choice(["Tier-1", "Tier-2", "Tier-3"])
    metric = rng.randint(int(lo_val * 0.4), int(hi_val * 1.2))
    prior_incidents = rng.randint(0, 3)

    if branch == 0:
        # Pure standard rule
        risk_flag = False
        waiver_flag = False
        amend_active = False
        tier = "Tier-2"
        prior_incidents = 0
        metric = rng.choice(
            [int(lo_val * 0.6), int((lo_val + hi_val) * 0.5), int(hi_val * 1.15)]
        )
    elif branch == 1:
        # Waiver downgrade applies (and NOT suspended by amendment, NOT blocked by risk_flag)
        risk_flag = False
        waiver_flag = True
        amend_active = False
        prior_incidents = 0
        tier = "Tier-2"
        metric = rng.randint(lo_val + 1, hi_val)
    elif branch == 2:
        # Exception 3.2: Tier-1 + prior_incidents >= 2 elevates by one level
        risk_flag = False
        waiver_flag = False
        amend_active = False
        tier = "Tier-1"
        prior_incidents = rng.choice([2, 3])
        metric = rng.randint(int(lo_val * 0.3), lo_val - 1)
    elif branch == 3:
        # Amendment 4.2 active: SUSPENDS Section 3.1 waiver AND lowers standard threshold to amend_lo!
        risk_flag = False
        waiver_flag = True  # trap: waiver looks valid under Section 3.1, but Amendment 4.2 suspends it!
        amend_active = True
        tier = "Tier-2"
        prior_incidents = 1
        metric = rng.randint(amend_lo + 1, hi_val)
    else:
        # Section 4.1 Absolute Hard Block overrides even an active waiver!
        risk_flag = True
        waiver_flag = True  # trap!
        amend_active = rng.choice([True, False])
        tier = rng.choice(["Tier-1", "Tier-2", "Tier-3"])
        metric = rng.randint(int(lo_val * 0.3), hi_val)

    # ---- EXECUTABLE PYTHON POLICY ENGINE (100% Ground Truth) ----
    eff_lo = amend_lo if amend_active else lo_val
    trace: list[str] = []

    if risk_flag:
        final_action = a_block
        trace.append(
            f"1. Check Section 4.1 (Absolute Precedence): `{dom['risk_flag']}` is TRUE. "
            f"Section 4.1 explicitly overrides all standard rules and Section 3.1 waivers -> `{a_block}`."
        )
    else:
        # Step A: Baseline from Section 2 (with Amendment 4.2 threshold if active)
        if amend_active:
            trace.append(
                f"1. Amendment 4.2 (`{dom['amend_cond']}` = TRUE) lowers the Section 2.1 threshold from {lo_val} to {amend_lo} "
                f"and suspends all Section 3.1 waivers."
            )
        else:
            trace.append(
                f"1. `{dom['risk_flag']}` is FALSE and `{dom['amend_cond']}` is FALSE; standard thresholds ({lo_val} / {hi_val}) apply."
            )

        if metric <= eff_lo:
            cur_idx = 0
            trace.append(
                f"2. Section 2 baseline: {dom['metric_name']}={metric} <= {eff_lo} -> `{actions[0]}`."
            )
        elif metric <= hi_val:
            cur_idx = 1
            trace.append(
                f"2. Section 2 baseline: {eff_lo} < {dom['metric_name']}={metric} <= {hi_val} -> `{actions[1]}`."
            )
        else:
            cur_idx = 2
            trace.append(
                f"2. Section 2 baseline: {dom['metric_name']}={metric} > {hi_val} -> `{actions[2]}`."
            )

        # Step B: Section 3.1 Waiver (downgrades 1 level if active, prior_incidents == 0, AND NOT suspended by Amendment 4.2)
        if waiver_flag:
            if amend_active:
                trace.append(
                    f"3. Section 3.1 waiver (`{dom['waiver_flag']}`=TRUE) is SUSPENDED by Amendment 4.2 -> no downgrade."
                )
            elif prior_incidents > 0:
                trace.append(
                    f"3. Section 3.1 waiver requires 0 prior incidents (case has {prior_incidents}) -> ineligible."
                )
            elif cur_idx in (1, 2):
                cur_idx -= 1
                trace.append(
                    f"3. Section 3.1 waiver applies (0 prior incidents, not suspended) -> downgrade to `{actions[cur_idx]}`."
                )
            else:
                trace.append(
                    f"3. Section 3.1 waiver present, already at lowest tier `{actions[cur_idx]}`."
                )
        else:
            trace.append("3. Section 3.1 waiver is FALSE.")

        # Step C: Section 3.2 Escalation (Tier-1 AND prior_incidents >= 2 elevates by 1 level up to a_esc)
        if tier == "Tier-1" and prior_incidents >= 2 and cur_idx < 2:
            cur_idx += 1
            trace.append(
                f"4. Section 3.2 risk elevation (`{dom['tier_attr']}`=Tier-1 and prior_incidents={prior_incidents} >= 2) -> elevate to `{actions[cur_idx]}`."
            )
        else:
            trace.append(
                f"4. Section 3.2 elevation does not trigger (tier={tier}, prior_incidents={prior_incidents}) -> remains `{actions[cur_idx]}`."
            )

        final_action = actions[cur_idx]

    ans_idx = actions.index(final_action)
    analyst = rng.choice(PEOPLE)
    region = rng.choice(REGIONS)

    policy_text = (
        f"POLICY DOCUMENT: {company} — {dom['name']} (Rev 5.{rng.randint(1, 9)})\n\n"
        f"Section 1 — Scope & Definitions:\n"
        f"This policy governs all {region} operational requests reviewed by {company}. "
        f"Primary quantitative measure is `{dom['metric_name']}` (in {dom['metric_unit']}). "
        f"Entities are classified into `{dom['tier_attr']}` bands (Tier-1 highest sensitivity, Tier-2 standard, Tier-3 low). "
        f"Historical compliance lookback counts `prior_incidents` recorded in the past 180 calendar days. "
        f"Four binding dispositions exist in ascending strictness: `{a_auto}`, `{a_mid}`, `{a_esc}`, and `{a_block}`.\n\n"
        f"Section 2 — Standard Decision Rules:\n"
        f"- Clause 2.1: If `{dom['metric_name']}` <= {lo_val} {dom['metric_unit']}, baseline disposition is `{a_auto}`.\n"
        f"- Clause 2.2: If `{dom['metric_name']}` > {lo_val} and <= {hi_val} {dom['metric_unit']}, baseline disposition is `{a_mid}`.\n"
        f"- Clause 2.3: If `{dom['metric_name']}` > {hi_val} {dom['metric_unit']}, baseline disposition is `{a_esc}`.\n\n"
        f"Section 3 — Exceptions & Carve-Outs:\n"
        f"- Clause 3.1 (Waiver Downgrade): If `{dom['waiver_flag']}` is TRUE AND `prior_incidents` == 0, "
        f"a baseline disposition of `{a_mid}` downgrades to `{a_auto}`, and `{a_esc}` downgrades to `{a_mid}`.\n"
        f"- Clause 3.2 (Repeat-Incident Elevation): If `{dom['tier_attr']}` is `Tier-1` AND `prior_incidents` >= 2, "
        f"elevate the disposition by one strictness level (from `{a_auto}` to `{a_mid}`, or from `{a_mid}` to `{a_esc}`).\n\n"
        f"Section 4 — Precedence & Active Amendments:\n"
        f"- Clause 4.1 (Absolute Block): If `{dom['risk_flag']}` is TRUE, immediately issue `{a_block}`. "
        f"Clause 4.1 supersedes Section 2, Section 3.1 waivers, and all regional directives.\n"
        f"- Clause 4.2 (Directive Override): Whenever `{dom['amend_cond']}` is TRUE, two overrides take effect simultaneously: "
        f"(a) the Clause 2.1 threshold drops from {lo_val} to {amend_lo} {dom['metric_unit']}, and "
        f"(b) all Clause 3.1 waivers are strictly SUSPENDED.\n\n"
        f"Section 5 — Case File ({case_id}):\n"
        f"- Reviewer on duty: {analyst} | Region: {region}\n"
        f"- `{dom['metric_name']}`: {metric} {dom['metric_unit']}\n"
        f"- `{dom['tier_attr']}`: {tier}\n"
        f"- `prior_incidents` (180d): {prior_incidents}\n"
        f"- `{dom['waiver_flag']}`: {'TRUE' if waiver_flag else 'FALSE'}\n"
        f"- `{dom['amend_cond']}`: {'TRUE' if amend_active else 'FALSE'}\n"
        f"- `{dom['risk_flag']}`: {'TRUE' if risk_flag else 'FALSE'}"
    )

    question = f"Under {company}'s policy and active amendments, what is the exact required disposition for {case_id}?"
    ex_id = f"v5_py_pol_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_long_policy",
        text=policy_text,
        question=question,
        options=actions,
        answer_idx=ans_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_long_policy",
        context=policy_text,
        question=question,
        options=actions,
        answer_label=final_action,
        cot_steps="\n".join(trace),
    )
    anchors = [
        case_id,
        str(metric),
        str(lo_val),
        str(hi_val),
        str(amend_lo),
        str(prior_incidents),
    ]
    return dec, s2, anchors


# ---------------------------------------------------------------------------
# 3. MULTI-HOP DEPENDENCY & SUPERSEDING-FACT GRAPH
# ---------------------------------------------------------------------------


def gen_multi_hop(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    n_services = 4
    svc_ids = [f"SVC-{rng.randint(10, 99)}{chr(65 + k)}" for k in range(n_services)]
    team_names = rng.sample(
        ["Atlas-Core", "Nova-Edge", "Pulse-Data", "Orion-Pay", "Kite-Auth", "Vega-Ops"],
        n_services,
    )
    cluster_ids = rng.sample(
        ["CLU-US1", "CLU-EU2", "CLU-AP3", "CLU-UK4", "CLU-CA5"], n_services
    )
    queues = rng.sample(
        ["queue_alpha", "queue_bravo", "queue_charlie", "queue_delta", "queue_echo"], 4
    )
    lead_names = rng.sample(PEOPLE, n_services)

    # Build initial mappings
    svc_to_team = {svc_ids[k]: team_names[k] for k in range(n_services)}
    team_to_cluster = {team_names[k]: cluster_ids[k] for k in range(n_services)}
    cluster_to_queue = {cluster_ids[k]: queues[k] for k in range(n_services)}
    cluster_to_lead = {cluster_ids[k]: lead_names[k] for k in range(n_services)}

    target_svc = svc_ids[0]
    ticket_id = f"TKT-{rng.randint(4000, 9999)}"
    # Superseding update: either reassign service->team OR migrate team->cluster OR reroute cluster->queue
    update_kind = rng.choice(["svc_team", "team_cluster", "cluster_queue"])
    new_team = team_names[1]
    new_cluster = cluster_ids[2]
    new_queue = queues[3]

    orig_team = svc_to_team[target_svc]
    orig_cluster = team_to_cluster[orig_team]
    orig_queue = cluster_to_queue[orig_cluster]

    records = [
        f"08:05 UTC | Ticket {ticket_id} reports latency degradation on service {target_svc} (secondary mention: {svc_ids[2]} unaffected).",
    ]
    # Shuffle initial topology facts with distractors
    topo_facts = []
    for k in range(n_services):
        topo_facts.append(
            f"08:10 UTC | Registry: {svc_ids[k]} is owned by team {team_names[k]}."
        )
        topo_facts.append(
            f"08:12 UTC | Topology: team {team_names[k]} deploys to cluster {cluster_ids[k]}."
        )
        topo_facts.append(
            f"08:15 UTC | Routing: cluster {cluster_ids[k]} escalates to {cluster_to_queue[cluster_ids[k]]} (on-call lead: {cluster_to_lead[cluster_ids[k]]})."
        )
    rng.shuffle(topo_facts)
    records.extend(topo_facts)

    # Apply 1-2 superseding updates!
    if update_kind == "svc_team":
        records.append(
            f"09:40 UTC | UPDATE (supersedes 08:10 Registry): ownership of {target_svc} transferred from {orig_team} to {new_team}."
        )
        svc_to_team[target_svc] = new_team
        hop_note = f"{target_svc} -> transferred to {new_team} (09:40 update)"
    elif update_kind == "team_cluster":
        records.append(
            f"09:45 UTC | UPDATE (supersedes 08:12 Topology): team {orig_team} migrated from {orig_cluster} to {new_cluster}."
        )
        team_to_cluster[orig_team] = new_cluster
        hop_note = f"{orig_team} -> migrated to {new_cluster} (09:45 update)"
    else:
        records.append(
            f"09:50 UTC | UPDATE (supersedes 08:15 Routing): cluster {orig_cluster} emergency reroute changed from {orig_queue} to {new_queue}."
        )
        cluster_to_queue[orig_cluster] = new_queue
        hop_note = f"{orig_cluster} -> rerouted to {new_queue} (09:50 update)"

    # Optional distractor update on a DIFFERENT service
    other_svc = svc_ids[3]
    records.append(
        f"09:55 UTC | NOTE: {other_svc} scheduled maintenance window postponed (no routing change for {target_svc})."
    )

    # Traverse exact final graph in Python
    final_team = svc_to_team[target_svc]
    final_cluster = team_to_cluster[final_team]
    final_queue = cluster_to_queue[final_cluster]
    ans_idx = queues.index(final_queue)

    state = f"=== {company} Incident Routing Ledger ===\n" + "\n".join(records)
    question = f"Accounting for all superseding updates, which escalation queue must receive ticket {ticket_id}?"
    cot = (
        f"1. Ticket {ticket_id} affects service {target_svc}.\n"
        f"2. Latest service->team mapping: {target_svc} -> {final_team} (note: {hop_note}).\n"
        f"3. Latest team->cluster mapping: {final_team} -> {final_cluster}.\n"
        f"4. Latest cluster->queue mapping: {final_cluster} -> {final_queue}."
    )
    ex_id = f"v5_py_mh_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_multi_hop",
        text=state,
        question=question,
        options=queues,
        answer_idx=ans_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_multi_hop",
        context=state,
        question=question,
        options=queues,
        answer_label=final_queue,
        cot_steps=cot,
    )
    anchors = [ticket_id, target_svc, final_team, final_cluster, final_queue]
    return dec, s2, anchors


# ---------------------------------------------------------------------------
# 4. MULTI-CRITERIA TRADEOFF WITH HARD DISQUALIFIERS
# ---------------------------------------------------------------------------


def gen_tradeoff(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    options = ["Plan_Alpha", "Plan_Beta", "Plan_Gamma", "Plan_Delta"]
    max_cost = rng.choice([120, 150, 200, 250])
    max_lat = rng.choice([80, 120, 180, 250])
    w_thr = rng.choice([2, 3, 4])
    w_rel = rng.choice([3, 4, 5])
    w_cost_pen = rng.choice([1, 2])

    # Construct 4 plans:
    # - 1 plan is naive score leader BUT violates max_cost
    # - 1 plan violates max_lat
    # - 2 surviving plans have distinct scores with clear margin >= 5
    while True:
        plans = []
        # Naive leader (violates cost)
        plans.append(
            {
                "cost": max_cost + rng.randint(10, 45),
                "lat": rng.randint(int(max_lat * 0.4), int(max_lat * 0.85)),
                "thr": rng.randint(85, 99),
                "rel": rng.randint(92, 99),
            }
        )
        # Latency violator
        plans.append(
            {
                "cost": rng.randint(int(max_cost * 0.5), int(max_cost * 0.9)),
                "lat": max_lat + rng.randint(10, 60),
                "thr": rng.randint(80, 96),
                "rel": rng.randint(88, 98),
            }
        )
        # Survivor 1
        plans.append(
            {
                "cost": rng.randint(int(max_cost * 0.55), max_cost - 5),
                "lat": rng.randint(int(max_lat * 0.45), max_lat - 5),
                "thr": rng.randint(65, 92),
                "rel": rng.randint(78, 96),
            }
        )
        # Survivor 2
        plans.append(
            {
                "cost": rng.randint(int(max_cost * 0.55), max_cost - 5),
                "lat": rng.randint(int(max_lat * 0.45), max_lat - 5),
                "thr": rng.randint(65, 92),
                "rel": rng.randint(78, 96),
            }
        )
        rng.shuffle(plans)

        scores = []
        valid_idxs = []
        for k, p in enumerate(plans):
            sc = w_thr * p["thr"] + w_rel * p["rel"] - w_cost_pen * p["cost"]
            scores.append(sc)
            if p["cost"] <= max_cost and p["lat"] <= max_lat:
                valid_idxs.append(k)
        if len(valid_idxs) == 2:
            s0, s1 = scores[valid_idxs[0]], scores[valid_idxs[1]]
            if abs(s0 - s1) >= 8:
                best_idx = valid_idxs[0] if s0 > s1 else valid_idxs[1]
                break

    rows = [
        f"Architecture Selection Matrix — {company}",
        f"Hard Disqualifiers (MUST pass BOTH): monthly_cost_k <= {max_cost} AND p95_latency_ms <= {max_lat}.",
        f"Scoring Rubric among compliant plans: Score = {w_thr}*throughput_score + {w_rel}*reliability_score - {w_cost_pen}*monthly_cost_k (higher is better).",
        "",
        "| Plan | monthly_cost_k | p95_latency_ms | throughput_score | reliability_score |",
        "|------|---------------:|---------------:|-----------------:|------------------:|",
    ]
    cot_lines = [
        f"1. Check hard constraints (cost <= {max_cost}, latency <= {max_lat}):"
    ]
    for name, p, sc in zip(options, plans, scores):
        rows.append(f"| {name} | {p['cost']} | {p['lat']} | {p['thr']} | {p['rel']} |")
        ok_c = p["cost"] <= max_cost
        ok_l = p["lat"] <= max_lat
        if ok_c and ok_l:
            cot_lines.append(
                f"   - {name}: PASS (cost={p['cost']}, lat={p['lat']}) -> score = {w_thr}*{p['thr']} + {w_rel}*{p['rel']} - {w_cost_pen}*{p['cost']} = {sc}"
            )
        else:
            why = []
            if not ok_c:
                why.append(f"cost {p['cost']} > {max_cost}")
            if not ok_l:
                why.append(f"lat {p['lat']} > {max_lat}")
            cot_lines.append(f"   - {name}: DISQUALIFIED ({', '.join(why)})")
    cot_lines.append(
        f"2. Highest-scoring compliant plan is {options[best_idx]} (score = {scores[best_idx]})."
    )

    state = "\n".join(rows)
    question = (
        "Which plan passes all hard constraints and achieves the highest rubric score?"
    )
    ex_id = f"v5_py_tr_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_tradeoff",
        text=state,
        question=question,
        options=options,
        answer_idx=best_idx,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_tradeoff",
        context=state,
        question=question,
        options=options,
        answer_label=options[best_idx],
        cot_steps="\n".join(cot_lines),
    )
    return dec, s2, []


# ---------------------------------------------------------------------------
# 5. EXACT BAYESIAN / CALIBRATED PROBABILITY (Soft Targets + Exact CoT)
# ---------------------------------------------------------------------------


def gen_probability(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    # 3-hypothesis exact Bayesian update
    hyp_sets = [
        (
            ["hardware_fault", "config_regression", "upstream_isp_drop"],
            "root cause of packet loss",
        ),
        (
            ["fraudulent_actor", "card_expiry_error", "bank_timeout"],
            "cause of declined wire batch",
        ),
        (
            ["sensor_drift", "coolant_leak", "power_sag"],
            "cause of cleanroom temperature spike",
        ),
        (
            ["genuine_positive", "cross_reactivity", "lab_contamination"],
            "explanation for elevated assay reading",
        ),
    ]
    hyps, topic = rng.choice(hyp_sets)
    # Generate clean priors summing to 100%
    p1 = rng.choice([10, 15, 20, 25, 30, 40])
    p2 = rng.choice([20, 25, 30, 35, 40])
    p3 = 100 - p1 - p2
    priors = [p1 / 100.0, p2 / 100.0, p3 / 100.0]
    liks = [
        rng.choice([0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.85, 0.90]) for _ in range(3)
    ]
    # Ensure a clear argmax (margin >= 0.06)
    joints = [pr * lk for pr, lk in zip(priors, liks)]
    Z = sum(joints)
    post = [j / Z for j in joints]
    sorted_p = sorted(post, reverse=True)
    if sorted_p[0] - sorted_p[1] < 0.05:
        liks[0] = min(0.95, liks[0] + 0.25)
        joints = [pr * lk for pr, lk in zip(priors, liks)]
        Z = sum(joints)
        post = [j / Z for j in joints]

    ans_idx = max(range(3), key=lambda k: post[k])
    state = (
        f"Bayesian Diagnostic Brief — {company}\n"
        f"Observed signal: automated alert triggered for {topic}.\n"
        f"Historical prior probabilities (mutually exclusive, sum to 100%):\n"
        f"  - {hyps[0]}: {int(priors[0]*100)}%\n"
        f"  - {hyps[1]}: {int(priors[1]*100)}%\n"
        f"  - {hyps[2]}: {int(priors[2]*100)}%\n"
        f"Likelihood of observing this alert given each hypothesis:\n"
        f"  - P(alert | {hyps[0]}) = {liks[0]:.2f}\n"
        f"  - P(alert | {hyps[1]}) = {liks[1]:.2f}\n"
        f"  - P(alert | {hyps[2]}) = {liks[2]:.2f}"
    )
    question = f"Given the observed alert, what is the posterior probability distribution and most likely {topic}?"
    cot = (
        f"1. Compute unnormalized posteriors P(H)*P(alert|H):\n"
        f"   - {hyps[0]}: {priors[0]:.2f} * {liks[0]:.2f} = {joints[0]:.4f}\n"
        f"   - {hyps[1]}: {priors[1]:.2f} * {liks[1]:.2f} = {joints[1]:.4f}\n"
        f"   - {hyps[2]}: {priors[2]:.2f} * {liks[2]:.2f} = {joints[2]:.4f}\n"
        f"2. Sum Z = {Z:.4f}. Normalized posteriors: {hyps[0]}={post[0]:.3f}, {hyps[1]}={post[1]:.3f}, {hyps[2]}={post[2]:.3f}.\n"
        f"3. Highest posterior hypothesis is {hyps[ans_idx]} ({post[ans_idx]*100:.1f}%)."
    )
    ex_id = f"v5_py_prob_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_probability",
        text=state,
        question=question,
        options=hyps,
        answer_idx=ans_idx,
        soft_probs=post,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_probability",
        context=state,
        question=question,
        options=hyps,
        answer_label=hyps[ans_idx],
        cot_steps=cot,
    )
    return dec, s2, []


# ---------------------------------------------------------------------------
# 6. AMBIGUOUS / MISSING-DECISIVE-FACT vs RESOLVABLE-WITH-NOISE
# ---------------------------------------------------------------------------


def gen_ambiguous(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    company = rng.choice(COMPANIES)
    case_id = f"REV-{rng.randint(1000, 9999)}"
    options = [
        "approve_release",
        "require_remediation",
        "reject_permanently",
        "insufficient_information",
    ]
    thresh_score = rng.choice([75, 80, 85])

    is_genuinely_ambiguous = idx % 2 == 0
    if is_genuinely_ambiguous:
        mode = rng.choice(["missing_key", "conflict_key"])
        if mode == "missing_key":
            state = (
                f"Release Gate Review — {company} ({case_id})\n"
                f"Rules:\n"
                f"  R1: If `critical_cves` > 0 -> `reject_permanently`.\n"
                f"  R2: Else if `audit_score` >= {thresh_score} AND `pen_test_signed` == TRUE -> `approve_release`.\n"
                f"  R3: Else -> `require_remediation`.\n"
                f"  R4: If any deciding field required to resolve R1-R3 is missing or contradictory -> `insufficient_information`.\n"
                f"Evidence:\n"
                f"  - `critical_cves`: 0\n"
                f"  - `audit_score`: {thresh_score + rng.randint(2, 10)}\n"
                f"  - `pen_test_signed`: UNKNOWN (vendor upload pending)\n"
                f"  - `documentation_link`: https://internal.example/{case_id}"
            )
            soft = [0.22, 0.22, 0.04, 0.52]
            cot = (
                f"1. R1: critical_cves=0, so not rejected.\n"
                f"2. R2 checks audit_score >= {thresh_score} (TRUE) AND pen_test_signed == TRUE, but `pen_test_signed` is UNKNOWN.\n"
                f"3. Without `pen_test_signed`, we cannot distinguish `approve_release` from `require_remediation` -> `insufficient_information`."
            )
        else:
            state = (
                f"Release Gate Review — {company} ({case_id})\n"
                f"Rules:\n"
                f"  R1: If `critical_cves` > 0 -> `reject_permanently`.\n"
                f"  R2: Else if `audit_score` >= {thresh_score} AND `pen_test_signed` == TRUE -> `approve_release`.\n"
                f"  R3: Else -> `require_remediation`.\n"
                f"  R4: If two authoritative scanners report conflicting values on a deciding field -> `insufficient_information`.\n"
                f"Evidence:\n"
                f"  - Scanner-A `critical_cves`: 0 | Scanner-B `critical_cves`: 2 (both marked authoritative, unresolved)\n"
                f"  - `audit_score`: {thresh_score + 6}\n"
                f"  - `pen_test_signed`: TRUE"
            )
            soft = [0.20, 0.08, 0.22, 0.50]
            cot = (
                f"1. R1 depends on `critical_cves`, which is contradicted by two authoritative scanners (0 vs 2).\n"
                f"2. If 0 -> `approve_release`; if 2 -> `reject_permanently`. Under R4, unresolved conflict -> `insufficient_information`."
            )
        ans_idx = 3
    else:
        # Resolvable EVEN THOUGH a non-decisive field is missing!
        if rng.random() < 0.5:
            # critical_cves > 0 forces reject_permanently regardless of missing pen_test_signed!
            cves = rng.randint(1, 4)
            state = (
                f"Release Gate Review — {company} ({case_id})\n"
                f"Rules:\n"
                f"  R1: If `critical_cves` > 0 -> `reject_permanently`.\n"
                f"  R2: Else if `audit_score` >= {thresh_score} AND `pen_test_signed` == TRUE -> `approve_release`.\n"
                f"  R3: Else -> `require_remediation`.\n"
                f"  R4: Only return `insufficient_information` if a missing field prevents determining the rule outcome.\n"
                f"Evidence:\n"
                f"  - `critical_cves`: {cves} (confirmed by both scanners)\n"
                f"  - `audit_score`: UNKNOWN\n"
                f"  - `pen_test_signed`: UNKNOWN"
            )
            ans_idx = 2
            soft = [0.02, 0.03, 0.90, 0.05]
            cot = (
                f"1. Check R1 first: `critical_cves` = {cves} > 0 (confirmed).\n"
                f"2. R1 immediately determines `reject_permanently` regardless of missing `audit_score` or `pen_test_signed`."
            )
        else:
            low_sc = thresh_score - rng.randint(8, 20)
            state = (
                f"Release Gate Review — {company} ({case_id})\n"
                f"Rules:\n"
                f"  R1: If `critical_cves` > 0 -> `reject_permanently`.\n"
                f"  R2: Else if `audit_score` >= {thresh_score} AND `pen_test_signed` == TRUE -> `approve_release`.\n"
                f"  R3: Else -> `require_remediation`.\n"
                f"  R4: Only return `insufficient_information` if a missing field prevents determining the rule outcome.\n"
                f"Evidence:\n"
                f"  - `critical_cves`: 0\n"
                f"  - `audit_score`: {low_sc}\n"
                f"  - `pen_test_signed`: UNKNOWN (pending upload)"
            )
            ans_idx = 1
            soft = [0.03, 0.88, 0.02, 0.07]
            cot = (
                f"1. R1: `critical_cves` = 0 -> proceed to R2.\n"
                f"2. R2 requires BOTH `audit_score` >= {thresh_score} AND `pen_test_signed` == TRUE. Since `audit_score` = {low_sc} < {thresh_score}, R2 is FALSE regardless of `pen_test_signed`.\n"
                f"3. Therefore R3 uniquely determines `require_remediation`."
            )

    question = f"What is the exact release gate decision for {case_id}?"
    ex_id = f"v5_py_amb_{idx:05d}"
    dec = make_decision_example(
        ex_id=ex_id,
        source="v5_py_ambiguous",
        text=state,
        question=question,
        options=options,
        answer_idx=ans_idx,
        soft_probs=soft,
    )
    s2 = make_s2_cot_record(
        ex_id=ex_id,
        source="v5_py_ambiguous",
        context=state,
        question=question,
        options=options,
        answer_label=options[ans_idx],
        cot_steps=cot,
    )
    return dec, s2, []


# ---------------------------------------------------------------------------
# Optional LAN LLM Natural-Prose Verbalizer (Preserves 100% Python Answers!)
# ---------------------------------------------------------------------------


def verbalize_item_lan(
    state: str,
    anchors: list[str],
    api_base: str,
    api_key: str,
    model: str,
) -> str | None:
    prompt = (
        "Rewrite the following structured business/operations problem into crisp, realistic, natural prose "
        "(such as an internal operations memo, email thread, or compliance case brief). "
        "CRITICAL RULES:\n"
        "1. Preserve EVERY number, date, timestamp, timezone, threshold, boolean flag, ID, and clause EXACTLY without changing any value or logic.\n"
        "2. Do NOT add or remove any exception, condition, or rule.\n"
        "3. Do NOT reveal the final answer.\n"
        "4. Output ONLY the rewritten text.\n\n"
        f"ORIGINAL:\n{state}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 900,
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
        out = (resp["choices"][0]["message"].get("content") or "").strip()
        if not out or len(out) < 120:
            return None
        # Verify EVERY critical numeric/ID anchor survived verbatim!
        for anc in anchors:
            if anc and anc not in out:
                return None
        return out
    except Exception:
        return None


def generate_verified_hard_text(
    *,
    n_temporal: int = 1100,
    n_policy: int = 900,
    n_multihop: int = 900,
    n_tradeoff: int = 500,
    n_probability: int = 450,
    n_ambiguous: int = 350,
    n_verbalize: int = 350,
    seed: int = 202605,
    filt: JevBenchContaminationFilter | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    if filt is None:
        filt = JevBenchContaminationFilter()

    dec_records: list[dict[str, Any]] = []
    s2_records: list[dict[str, Any]] = []
    verb_candidates: list[tuple[int, list[str]]] = []

    def add_pair(
        dec: dict[str, Any],
        s2: dict[str, Any],
        anchors: list[str],
        allow_verb: bool = False,
    ) -> None:
        if not filt.is_text_clean(extract_example_text(dec)) or not filt.is_text_clean(
            extract_example_text(s2)
        ):
            return
        idx_pos = len(dec_records)
        dec_records.append(dec)
        s2_records.append(s2)
        if allow_verb and anchors:
            verb_candidates.append((idx_pos, anchors))

    for i in range(n_temporal):
        r = i % 3
        if r == 0:
            dec, s2, anc = gen_temporal_sla(rng, i)
        elif r == 1:
            dec, s2, anc = gen_temporal_proration(rng, i)
        else:
            dec, s2, anc = gen_temporal_window_audit(rng, i)
        add_pair(dec, s2, anc, allow_verb=(r in (0, 1)))

    for i in range(n_policy):
        dec, s2, anc = gen_long_policy(rng, i)
        add_pair(dec, s2, anc, allow_verb=True)

    for i in range(n_multihop):
        dec, s2, anc = gen_multi_hop(rng, i)
        add_pair(dec, s2, anc, allow_verb=False)

    for i in range(n_tradeoff):
        dec, s2, anc = gen_tradeoff(rng, i)
        add_pair(dec, s2, anc, allow_verb=False)

    for i in range(n_probability):
        dec, s2, anc = gen_probability(rng, i)
        add_pair(dec, s2, anc, allow_verb=False)

    for i in range(n_ambiguous):
        dec, s2, anc = gen_ambiguous(rng, i)
        add_pair(dec, s2, anc, allow_verb=False)

    # Optional natural-prose verbalization via LAN endpoint
    api_base = os.environ.get("OPENAI_API_BASE", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if n_verbalize > 0 and api_base and api_key and verb_candidates:
        rng.shuffle(verb_candidates)
        chosen = verb_candidates[:n_verbalize]
        models = ["qwen3.8", "inkling-2-mini"]
        n_ok = 0

        def _work(
            job_idx: int, rec_idx: int, anchors: list[str]
        ) -> tuple[int, str | None]:
            orig_state = dec_records[rec_idx]["text"]
            rewritten = verbalize_item_lan(
                orig_state, anchors, api_base, api_key, models[job_idx % len(models)]
            )
            if rewritten and filt.is_text_clean(rewritten):
                return rec_idx, rewritten
            return rec_idx, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [
                ex.submit(_work, j, r_i, anc) for j, (r_i, anc) in enumerate(chosen)
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec_idx, rewritten = fut.result()
                if rewritten is not None:
                    n_ok += 1
                    dec_records[rec_idx]["text"] = rewritten
                    dec_records[rec_idx]["source"] = (
                        dec_records[rec_idx]["source"] + "_verb"
                    )
                    # Update matching S2 CoT prompt context while keeping exact verified Python CoT!
                    old_u = s2_records[rec_idx]["messages"][0]["content"]
                    q_pos = old_u.find("\n\nQuestion:")
                    if q_pos != -1:
                        s2_records[rec_idx]["messages"][0]["content"] = (
                            f"Context:\n{rewritten}" + old_u[q_pos:]
                        )
                        s2_records[rec_idx]["source"] = dec_records[rec_idx]["source"]
        print(
            f"[verbalize] Successfully verbalized {n_ok}/{len(chosen)} Python-verified items with 100% anchor integrity."
        )

    return dec_records, s2_records


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Python-verified hard text + System-2 CoT dataset."
    )
    ap.add_argument("--out-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v5")
    ap.add_argument("--verbalize", type=int, default=350)
    ap.add_argument("--seed", type=int, default=202605)
    args = ap.parse_args()

    decs, s2s = generate_verified_hard_text(n_verbalize=args.verbalize, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_dec = args.out_dir / "py_verified_hard_text.jsonl"
    p_s2 = args.out_dir / "py_verified_s2_cot.jsonl"
    with p_dec.open("w", encoding="utf-8") as f:
        for r in decs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_s2.open("w", encoding="utf-8") as f:
        for r in s2s:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["source"] for r in decs)
    print(f"Wrote {len(decs)} DecisionExamples -> {p_dec}")
    print(f"Wrote {len(s2s)} S2 CoT traces -> {p_s2}")
    print("By source:", dict(sorted(c.items())))


if __name__ == "__main__":
    main()
