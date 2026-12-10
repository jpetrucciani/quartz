#!/usr/bin/env python3
"""Quartz v6 Zero-Contamination Multi-Step Temporal/Numeric, Exact Bayesian, Policy, & Verified CoT Builder.

Builds `data/quartz_v6/`:
  - `train_v6_text.jsonl` (~13,500 examples: all v5 train_v5_text + ~5,000 new v6 Python-verified items)
  - `val_v6_text.jsonl`   (~1,150 examples: v5 val_v5_text + stratified held-out v6 verified items)
  - `train_v6_s2_cot.jsonl` (~6,200 verified concise 2-5 line System-2 CoT traces ending in `FINAL: <label>`)

Strictly filtered through `JevBenchContaminationFilter` (0 12-gram overlaps against all 231 JevBench
public items and all 300 ImageJevBench items).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
    ("Australia/Sydney", "AEST"),
    ("UTC", "UTC"),
]

ORGS = [
    "Atlas Grid",
    "Boreal Cloud",
    "Cobalt Logistics",
    "Delta BioLabs",
    "Equinox Payments",
    "Falcon Rail",
    "Granite Health",
    "Harbor Telecom",
    "Ironwood Energy",
    "Juniper Robotics",
    "Kestrel Security",
    "Lumen Retail",
    "Meridian Freight",
    "Nimbus Semis",
    "Onyx Treasury",
    "Polaris Aviation",
]

PEOPLE = [
    "Amina Yusuf",
    "Benito Cruz",
    "Chloe Park",
    "Darius Novak",
    "Elin Lindqvist",
    "Farid Haddad",
    "Grace Osei",
    "Henrik Olsen",
    "Ines Ferreira",
    "Joon Kim",
    "Kavita Rao",
    "Leo Rossi",
    "Mina Tanaka",
    "Noah Brooks",
    "Olga Sokolova",
    "Pedro Alvarez",
    "Quinn Harper",
    "Rosa Delgado",
    "Samir Patel",
    "Tessa Vance",
]

CAND_DATES = [
    date(2024, 2, 26),
    date(2024, 3, 8),
    date(2024, 11, 1),
    date(2025, 1, 15),
    date(2025, 2, 25),
    date(2025, 3, 7),
    date(2025, 3, 10),
    date(2025, 5, 23),
    date(2025, 6, 30),
    date(2025, 8, 29),
    date(2025, 10, 31),
    date(2025, 11, 3),
    date(2025, 12, 19),
    date(2026, 1, 29),
    date(2026, 2, 26),
    date(2026, 3, 6),
    date(2026, 3, 9),
    date(2026, 4, 28),
    date(2026, 7, 2),
    date(2026, 9, 25),
    date(2026, 10, 30),
    date(2026, 11, 2),
    date(2026, 12, 18),
]


def make_pair(
    *,
    ex_id: str,
    source: str,
    text: str,
    question: str,
    options: list[str],
    answer: str,
    cot_lines: list[str],
    soft_targets: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert answer in options, f"{answer} not in {options}"
    ans_idx = options.index(answer)
    soft_dict: dict[str, list[float]] = {}
    if soft_targets is not None:
        s = sum(soft_targets)
        soft_dict["decision"] = [round(x / s, 6) for x in soft_targets]
    dec: dict[str, Any] = {
        "id": ex_id,
        "source": source,
        "text": text,
        "schema_fields": [
            {
                "id": "decision",
                "type": "choice",
                "question": question,
                "options": options,
                "modality": "text",
            }
        ],
        "hard_targets": {"decision": ans_idx},
        "soft_targets": soft_dict,
        "is_hard": True,
    }

    opts_fmt = "\n".join(f"- {o}" for o in options)
    prompt = (
        f"Context:\n{text}\n\n"
        f"Question: {question}\n\n"
        f"Valid choices:\n{opts_fmt}\n\n"
        f"Think step-by-step concisely (verify any dates, arithmetic, exceptions, or overrides), "
        f"then end your response with a single line: FINAL: <exact choice label>"
    )
    resp = "\n".join(cot_lines) + f"\nFINAL: {answer}"
    s2 = {
        "id": f"s2_{ex_id}",
        "source": source,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": resp},
        ],
    }
    return dec, s2


# 1. Timezone + DST + Deadline Margin Comparison
def gen_tz_deadline(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    tz1_id, tz1_lbl = rng.choice(TIMEZONES)
    tz2_id, tz2_lbl = rng.choice([t for t in TIMEZONES if t[0] != tz1_id])
    d = rng.choice(CAND_DATES)
    dl_h = rng.randint(8, 22)
    dl_m = rng.choice([0, 15, 30, 45])
    dl_dt = datetime(d.year, d.month, d.day, dl_h, dl_m, tzinfo=ZoneInfo(tz1_id))
    # Submission offset in minutes relative to deadline
    bucket = rng.choice(
        ["early_gt_2h", "on_time_within_2h", "late_within_1h", "late_gt_1h"]
    )
    if bucket == "early_gt_2h":
        delta_min = -rng.randint(135, 420)
    elif bucket == "on_time_within_2h":
        delta_min = -rng.randint(0, 115)
    elif bucket == "late_within_1h":
        delta_min = rng.randint(5, 60)
    else:
        delta_min = rng.randint(65, 360)

    sub_utc = dl_dt.astimezone(ZoneInfo("UTC")) + timedelta(minutes=delta_min)
    sub_local = sub_utc.astimezone(ZoneInfo(tz2_id))
    dl_utc = dl_dt.astimezone(ZoneInfo("UTC"))

    org = rng.choice(ORGS)
    person = rng.choice(PEOPLE)
    # Include explicit UTC offset hint half the time, pure IANA zone half the time
    show_off = rng.random() < 0.45
    dl_s = (
        dl_dt.strftime("%Y-%m-%d %H:%M %Z (UTC%z)")
        if show_off
        else f"{dl_dt.strftime('%Y-%m-%d %H:%M')} ({tz1_id})"
    )
    sub_s = (
        sub_local.strftime("%Y-%m-%d %H:%M %Z (UTC%z)")
        if show_off
        else f"{sub_local.strftime('%Y-%m-%d %H:%M')} ({tz2_id})"
    )

    text = (
        f"Organization: {org}\n"
        f"Filing Officer: {person}\n"
        f"Regulatory Filing Deadline: {dl_s}\n"
        f"Timestamp Received: {sub_s}\n"
        f"Classification Rules:\n"
        f"- early_gt_2h: received more than 2 hours before the deadline.\n"
        f"- on_time_within_2h: received on or before the deadline, within 2 hours of it.\n"
        f"- late_within_1h: received after the deadline, by 60 minutes or less.\n"
        f"- late_gt_1h: received more than 60 minutes after the deadline."
    )
    q = "Convert both timestamps to UTC and classify the filing timeliness."
    opts = ["early_gt_2h", "on_time_within_2h", "late_within_1h", "late_gt_1h"]
    sign = "after" if delta_min > 0 else "before"
    cot = [
        f"1. Deadline in UTC: {dl_s} -> {dl_utc.strftime('%Y-%m-%d %H:%M UTC')}.",
        f"2. Received in UTC: {sub_s} -> {sub_utc.strftime('%Y-%m-%d %H:%M UTC')}.",
        f"3. Difference: {abs(delta_min)} minutes {sign} deadline -> {bucket}.",
    ]
    return make_pair(
        ex_id=f"v6_tz_{idx}",
        source="v6_py_temp_tz_overlap",
        text=text,
        question=q,
        options=opts,
        answer=bucket,
        cot_lines=cot,
    )


# 2. Tiered Pricing + Discount + FX + VAT/Fee Order-of-Operations
def gen_fx_tax_tier(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    qty = rng.randint(40, 260)
    t1_cap = rng.choice([50, 75, 100])
    r1 = rng.choice([18, 22, 25, 30])
    r2 = r1 - rng.choice([4, 5, 6, 8])
    disc_pct = rng.choice([0, 5, 10, 15, 20])
    tax_pct = rng.choice([7, 8, 10, 12, 15])
    fx_rate = rng.choice([1.08, 1.10, 1.15, 1.25, 0.92, 0.85])
    fx_spread_pct = rng.choice([0.0, 1.5, 2.0])
    wire_fee_usd = rng.choice([0, 35, 50, 75])
    tax_after_disc = rng.choice([True, False])

    tier1_units = min(qty, t1_cap)
    tier2_units = max(0, qty - t1_cap)
    gross_eur = tier1_units * r1 + tier2_units * r2
    disc_eur = gross_eur * (disc_pct / 100.0)
    if tax_after_disc:
        taxable_eur = gross_eur - disc_eur
        tax_eur = taxable_eur * (tax_pct / 100.0)
        net_eur = taxable_eur + tax_eur
        rule_str = "Tax is applied AFTER the volume discount."
    else:
        tax_eur = gross_eur * (tax_pct / 100.0)
        net_eur = gross_eur - disc_eur + tax_eur
        rule_str = "Tax is computed on the PRE-discount gross amount, then the discount is subtracted."

    eff_fx = fx_rate * (1.0 + fx_spread_pct / 100.0)
    total_usd = net_eur * eff_fx + wire_fee_usd

    # Set approval thresholds tightly around the true total so arithmetic precision matters!
    # Pick which bucket true total falls into cleanly with >= $25 margin
    bucket = rng.choice(
        ["auto_approve", "manager_review", "vp_review", "board_cap_exceeded"]
    )
    if bucket == "auto_approve":
        t_auto = int(math.ceil(total_usd / 50.0) * 50 + rng.choice([50, 100, 150]))
        t_mgr = t_auto + rng.choice([500, 1000])
        t_vp = t_mgr + rng.choice([1000, 1500])
    elif bucket == "manager_review":
        t_auto = int(math.floor(total_usd / 50.0) * 50 - rng.choice([50, 100, 150]))
        t_mgr = int(math.ceil(total_usd / 50.0) * 50 + rng.choice([50, 100, 150]))
        t_vp = t_mgr + rng.choice([800, 1200])
    elif bucket == "vp_review":
        t_mgr = int(math.floor(total_usd / 50.0) * 50 - rng.choice([50, 100, 150]))
        t_auto = max(500, t_mgr - rng.choice([800, 1200]))
        t_vp = int(math.ceil(total_usd / 50.0) * 50 + rng.choice([50, 100, 150]))
    else:
        t_vp = int(math.floor(total_usd / 50.0) * 50 - rng.choice([50, 100, 150]))
        t_mgr = max(600, t_vp - rng.choice([800, 1200]))
        t_auto = max(200, t_mgr - rng.choice([600, 1000]))

    # Re-verify exact bucket from final thresholds
    if total_usd <= t_auto:
        bucket = "auto_approve"
    elif total_usd <= t_mgr:
        bucket = "manager_review"
    elif total_usd <= t_vp:
        bucket = "vp_review"
    else:
        bucket = "board_cap_exceeded"

    text = (
        f"Procurement Quote — {org}\n"
        f"Quantity: {qty} licenses\n"
        f"Marginal Pricing (EUR): first {t1_cap} licenses at EUR {r1}/unit; remaining licenses at EUR {r2}/unit.\n"
        f"Volume Discount: {disc_pct}% off gross license subtotal.\n"
        f"VAT/Tax: {tax_pct}%. {rule_str}\n"
        f"Settlement Currency: USD at base FX {fx_rate:.2f} USD/EUR plus {fx_spread_pct:.1f}% bank FX spread "
        f"(effective rate = base * (1 + spread)), plus a fixed USD {wire_fee_usd} wire fee.\n"
        f"USD Approval Thresholds:\n"
        f"- auto_approve: total <= USD {t_auto}\n"
        f"- manager_review: USD {t_auto} < total <= USD {t_mgr}\n"
        f"- vp_review: USD {t_mgr} < total <= USD {t_vp}\n"
        f"- board_cap_exceeded: total > USD {t_vp}"
    )
    q = "Calculate the final USD settlement amount and select the required approval tier."
    opts = ["auto_approve", "manager_review", "vp_review", "board_cap_exceeded"]
    cot = [
        f"1. Gross EUR = {tier1_units}*{r1} + {tier2_units}*{r2} = EUR {gross_eur:.2f}; discount ({disc_pct}%) = EUR {disc_eur:.2f}.",
        f"2. Tax ({tax_pct}%) = EUR {tax_eur:.2f} -> Net EUR = {net_eur:.2f}.",
        f"3. Effective FX = {fx_rate:.2f}*(1+{fx_spread_pct/100:.3f}) = {eff_fx:.4f}; Total USD = {net_eur:.2f}*{eff_fx:.4f} + {wire_fee_usd} = USD {total_usd:.2f}.",
        f"4. Comparing USD {total_usd:.2f} to thresholds ({t_auto} / {t_mgr} / {t_vp}) -> {bucket}.",
    ]
    return make_pair(
        ex_id=f"v6_fx_{idx}",
        source="v6_py_temp_fx_tax_tier",
        text=text,
        question=q,
        options=opts,
        answer=bucket,
        cot_lines=cot,
    )


# 3. Uptime SLA & Overlapping Outage Interval Merging
def gen_uptime_sla(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    month_name, days = rng.choice(
        [
            ("February 2024 (leap)", 29),
            ("February 2025", 28),
            ("April 2026", 30),
            ("July 2026", 31),
            ("October 2026", 31),
        ]
    )
    total_min = days * 1440
    sla_pct = rng.choice([99.9, 99.95])
    budget_min = total_min * (1.0 - sla_pct / 100.0)

    # Generate 3-4 outage intervals (some overlapping, 1 scheduled maintenance excluded!)
    n_inc = rng.randint(3, 4)
    base_day = rng.randint(2, 20)
    unsched: list[tuple[int, int, str]] = []
    sched_str = ""
    start_m = rng.randint(60, 400)
    for k in range(n_inc):
        dur = rng.randint(8, 30)
        if k == 1 and rng.random() < 0.7:
            # Overlapping incident with incident 0!
            s = unsched[0][0] + rng.randint(
                3, max(4, (unsched[0][1] - unsched[0][0]) - 2)
            )
            e = s + dur
        else:
            s = start_m + k * rng.randint(45, 90)
            e = s + dur
        if k == n_inc - 1 and rng.random() < 0.65:
            sched_str = f"- INC-{k+1} (Scheduled Maintenance, EXCLUDED from SLA): Day {base_day}, {s//60:02d}:{s%60:02d}–{e//60:02d}:{e%60:02d} ({dur} min)"
        else:
            unsched.append(
                (
                    s,
                    e,
                    f"- INC-{k+1} (Unscheduled Outage): Day {base_day}, {s//60:02d}:{s%60:02d}–{e//60:02d}:{e%60:02d} ({dur} min)",
                )
            )

    # Merge overlapping unscheduled intervals!
    intervals = sorted((s, e) for s, e, _ in unsched)
    merged: list[list[int]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    merged_min = sum(e - s for s, e in merged)
    naive_min = sum(e - s for s, e, _ in unsched)
    uptime_pct = 100.0 * (1.0 - merged_min / total_min)

    if merged_min <= budget_min:
        ans = "no_credit"
    elif merged_min <= budget_min * 1.5:
        ans = "credit_10pct"
    elif merged_min <= budget_min * 2.5:
        ans = "credit_25pct"
    else:
        ans = "termination_right"

    inc_lines = [line for _, _, line in unsched]
    if sched_str:
        inc_lines.append(sched_str)
    rng.shuffle(inc_lines)

    text = (
        f"SLA Audit — {org} ({month_name}, {days} days = {total_min} total minutes)\n"
        f"Contracted Uptime: {sla_pct:.2f}% (allowed unscheduled downtime budget = {budget_min:.2f} min).\n"
        f"Rules: Scheduled maintenance is excluded. Overlapping unscheduled outages count only once (union of minutes).\n"
        f"Incident Log:\n" + "\n".join(inc_lines) + "\n"
        f"Credit Tiers (based on merged unscheduled downtime D vs budget B={budget_min:.2f} min):\n"
        f"- no_credit: D <= B\n"
        f"- credit_10pct: B < D <= 1.5*B ({1.5*budget_min:.2f} min)\n"
        f"- credit_25pct: 1.5*B < D <= 2.5*B ({2.5*budget_min:.2f} min)\n"
        f"- termination_right: D > 2.5*B"
    )
    q = "Compute the true merged unscheduled downtime (excluding maintenance) and determine the SLA remedy."
    opts = ["no_credit", "credit_10pct", "credit_25pct", "termination_right"]
    m_desc = ", ".join(
        f"[{s//60:02d}:{s%60:02d}–{e//60:02d}:{e%60:02d}]={e-s}m" for s, e in merged
    )
    cot = [
        f"1. Exclude scheduled maintenance; merge overlapping unscheduled intervals (naive sum={naive_min}m): {m_desc}.",
        f"2. Merged unscheduled downtime D = {merged_min} min (uptime {uptime_pct:.4f}%) vs budget B = {budget_min:.2f} min.",
        f"3. Comparing D={merged_min} against B={budget_min:.2f}, 1.5B={1.5*budget_min:.2f}, 2.5B={2.5*budget_min:.2f} -> {ans}.",
    ]
    return make_pair(
        ex_id=f"v6_sla_{idx}",
        source="v6_py_temp_uptime_sla",
        text=text,
        question=q,
        options=opts,
        answer=ans,
        cot_lines=cot,
    )


# 4. Calendar Notice Window + Business Days + Named Holidays
def gen_calendar_notice(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    renew = rng.choice([d for d in CAND_DATES if d.month >= 3])
    req_bdays = rng.choice([5, 7, 10, 12, 15])
    # Pick 1-2 company holidays in the 20 days prior to renewal
    holidays: set[date] = set()
    for _ in range(rng.randint(1, 2)):
        hd = renew - timedelta(days=rng.randint(2, 18))
        if hd.weekday() < 5:
            holidays.add(hd)

    # Compute exact cutoff business day: count req_bdays backwards from renew (exclusive of renew)
    cur = renew
    left = req_bdays
    while left > 0:
        cur -= timedelta(days=1)
        if cur.weekday() < 5 and cur not in holidays:
            left -= 1
    cutoff_date = cur

    # Choose notice receipt date & hour (cutoff is 17:00 local; after 17:00 rolls to next business day!)
    outcome = rng.choice(["valid_cancellation", "auto_renewed", "grace_fee_eligible"])
    if outcome == "valid_cancellation":
        rec_date = cutoff_date - timedelta(days=rng.randint(0, 3))
        rec_h = rng.randint(9, 16)
    elif outcome == "grace_fee_eligible":
        # 1 to 3 calendar days after cutoff (or after 17:00 on cutoff date!)
        if rng.random() < 0.45:
            rec_date = cutoff_date
            rec_h = rng.randint(18, 22)  # rolls to next business day -> late!
        else:
            rec_date = cutoff_date + timedelta(days=rng.randint(1, 2))
            rec_h = rng.randint(9, 16)
    else:
        rec_date = cutoff_date + timedelta(days=rng.randint(5, 9))
        rec_h = rng.randint(9, 16)

    # Effective notice date (if weekend/holiday or > 17:00, rolls to next business day)
    eff_date = rec_date
    if rec_h >= 17 or eff_date.weekday() >= 5 or eff_date in holidays:
        eff_date += timedelta(days=1)
        while eff_date.weekday() >= 5 or eff_date in holidays:
            eff_date += timedelta(days=1)

    # Count full business days between eff_date (inclusive) and renew (exclusive)
    b_avail = 0
    walk = eff_date
    while walk < renew:
        if walk.weekday() < 5 and walk not in holidays:
            b_avail += 1
        walk += timedelta(days=1)

    if b_avail >= req_bdays:
        ans = "valid_cancellation"
    elif b_avail >= max(1, req_bdays - 2):
        ans = "grace_fee_eligible"
    else:
        ans = "auto_renewed"

    hol_str = (
        ", ".join(sorted(h.strftime("%Y-%m-%d (%a)") for h in holidays))
        if holidays
        else "None"
    )
    text = (
        f"Contract Renewal Notice — {org}\n"
        f"Renewal Date: {renew.strftime('%Y-%m-%d (%A)')}\n"
        f"Required Notice: at least {req_bdays} full business days before the renewal date (Mon–Fri, excluding holidays).\n"
        f"Observed Holidays: {hol_str}\n"
        f"Cutoff Rule: Notices received at or after 17:00, or on a weekend/holiday, take effect on the next business day.\n"
        f"Notice Received: {rec_date.strftime('%Y-%m-%d (%A)')} at {rec_h:02d}:15.\n"
        f"Outcomes (let B = business days from effective date inclusive up to renewal date exclusive):\n"
        f"- valid_cancellation: B >= {req_bdays}\n"
        f"- grace_fee_eligible: {max(1, req_bdays - 2)} <= B < {req_bdays}\n"
        f"- auto_renewed: B < {max(1, req_bdays - 2)}"
    )
    q = "Determine the effective notice date, count business days before renewal, and classify the contract status."
    opts = ["valid_cancellation", "grace_fee_eligible", "auto_renewed"]
    cot = [
        f"1. Received {rec_date.strftime('%Y-%m-%d %a')} {rec_h:02d}:15 -> effective business day = {eff_date.strftime('%Y-%m-%d %a')}.",
        f"2. Counting Mon–Fri business days from {eff_date.strftime('%Y-%m-%d')} up to {renew.strftime('%Y-%m-%d')} excluding [{hol_str}]: B = {b_avail}.",
        f"3. Since required={req_bdays} and grace>={max(1, req_bdays - 2)}, B={b_avail} -> {ans}.",
    ]
    return make_pair(
        ex_id=f"v6_cal_{idx}",
        source="v6_py_temp_calendar_notice",
        text=text,
        question=q,
        options=opts,
        answer=ans,
        cot_lines=cot,
    )


# 5. Multi-Segment Shift / Itinerary Duration with Breaks, Lunch & Overtime
def gen_shift_duration(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    person = rng.choice(PEOPLE)
    org = rng.choice(ORGS)
    n_days = rng.randint(4, 5)
    base_rate = rng.choice([25, 30, 36, 40])
    ot_thresh = 40.0
    lunch_min = rng.choice([30, 45, 60])
    lunch_rule_h = 6.0

    day_lines = []
    tot_h = 0.0
    tot_lunch_ded = 0.0
    for d_i in range(n_days):
        sh = rng.randint(7, 9)
        sm = rng.choice([0, 30])
        dur_h = rng.choice([5.5, 7.0, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5])
        end_tot = sh * 60 + sm + int(dur_h * 60)
        eh, em = end_tot // 60, end_tot % 60
        ded = (lunch_min / 60.0) if dur_h > lunch_rule_h else 0.0
        net = dur_h - ded
        tot_h += net
        tot_lunch_ded += ded
        day_lines.append(
            f"- Day {d_i+1}: {sh:02d}:{sm:02d} to {eh:02d}:{em:02d} (raw {dur_h:.1f}h)"
        )

    reg_h = min(tot_h, ot_thresh)
    ot_h = max(0.0, tot_h - ot_thresh)
    pay = reg_h * base_rate + ot_h * base_rate * 1.5

    if ot_h == 0.0:
        ans = "no_overtime"
    elif ot_h <= 2.5:
        ans = "minor_overtime"
    elif ot_h <= 6.0:
        ans = "moderate_overtime"
    else:
        ans = "excessive_overtime"

    text = (
        f"Timesheet Audit — {person} ({org})\n"
        f"Pay Rule: Unpaid {lunch_min}-minute lunch is automatically deducted on any shift strictly longer than {lunch_rule_h:.0f} hours.\n"
        f"Weekly Overtime: Net hours above {ot_thresh:.0f}h are paid at 1.5x base rate (${base_rate}/h).\n"
        f"Logged Shifts:\n" + "\n".join(day_lines) + "\n"
        f"Overtime Bands (based on net weekly overtime hours OT = max(0, net_hours - 40)):\n"
        f"- no_overtime: OT == 0\n"
        f"- minor_overtime: 0 < OT <= 2.5h\n"
        f"- moderate_overtime: 2.5h < OT <= 6.0h\n"
        f"- excessive_overtime: OT > 6.0h"
    )
    q = "Subtract applicable unpaid lunch breaks, sum net weekly hours, and classify the overtime band."
    opts = ["no_overtime", "minor_overtime", "moderate_overtime", "excessive_overtime"]
    cot = [
        f"1. Deduct {lunch_min}m ({lunch_min/60:.2f}h) for each shift > {lunch_rule_h:.0f}h: total lunch deducted = {tot_lunch_ded:.2f}h.",
        f"2. Net weekly hours = {tot_h:.2f}h -> overtime OT = max(0, {tot_h:.2f} - 40) = {ot_h:.2f}h (pay=${pay:.2f}).",
        f"3. Mapping OT={ot_h:.2f}h to bands -> {ans}.",
    ]
    return make_pair(
        ex_id=f"v6_shift_{idx}",
        source="v6_py_temp_shift_duration",
        text=text,
        question=q,
        options=opts,
        answer=ans,
        cot_lines=cot,
    )


# 6. Exact Multi-Hypothesis Bayes + 2-Test Sequential Bayes + Soft Targets
def gen_exact_bayes(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    mode = idx % 3
    if mode == 0:
        # 3-hypothesis Bayesian diagnosis / fault localization with exact soft_targets!
        hyps = rng.choice(
            [
                ["hardware_fault", "network_congestion", "software_bug"],
                ["fraud_ring", "account_takeover", "legitimate_spike"],
                ["supplier_A", "supplier_B", "supplier_C"],
                ["sensor_drift", "coolant_leak", "power_sag"],
            ]
        )
        raw_p = [rng.randint(10, 55) for _ in range(3)]
        sp = sum(raw_p)
        priors = [x / sp for x in raw_p]
        liks = [round(rng.uniform(0.08, 0.90), 2) for _ in range(3)]
        unnorm = [priors[i] * liks[i] for i in range(3)]
        z = sum(unnorm)
        post = [u / z for u in unnorm]
        best_i = max(range(3), key=lambda i: post[i])
        text = (
            f"Diagnostic Bayesian Update ({rng.choice(ORGS)}):\n"
            f"Three mutually exclusive root causes with prior probabilities and likelihood of observing Alarm X:\n"
            + "\n".join(
                f"- {hyps[i]}: prior P({hyps[i]}) = {priors[i]:.3f}, likelihood P(Alarm X | {hyps[i]}) = {liks[i]:.2f}"
                for i in range(3)
            )
            + "\nAlarm X has been observed."
        )
        q = "Using Bayes' theorem, estimate the posterior distribution and identify the most likely root cause."
        cot = [
            "1. Compute unnormalized posteriors prior * likelihood: "
            + ", ".join(
                f"{hyps[i]}={priors[i]:.3f}*{liks[i]:.2f}={unnorm[i]:.4f}"
                for i in range(3)
            )
            + ".",
            f"2. Normalize by sum Z={z:.4f}: "
            + ", ".join(f"P({hyps[i]}|X)={post[i]:.3f}" for i in range(3))
            + ".",
            f"3. Highest posterior is {hyps[best_i]} ({post[best_i]:.1%}).",
        ]
        return make_pair(
            ex_id=f"v6_bayes3_{idx}",
            source="v6_py_prob_bayes_exact",
            text=text,
            question=q,
            options=hyps,
            answer=hyps[best_i],
            cot_lines=cot,
            soft_targets=post,
        )
    elif mode == 1:
        # 2-independent-test sequential Bayes (classic base-rate fallacy!)
        prev = rng.choice([0.01, 0.02, 0.05, 0.10, 0.15, 0.25])
        sens = rng.choice([0.80, 0.85, 0.90, 0.95])
        fpr = rng.choice([0.05, 0.10, 0.15, 0.20])
        res1 = rng.choice(["positive", "positive", "negative"])
        res2 = rng.choice(["positive", "negative"])
        l1_d = sens if res1 == "positive" else (1.0 - sens)
        l1_n = fpr if res1 == "positive" else (1.0 - fpr)
        l2_d = sens if res2 == "positive" else (1.0 - sens)
        l2_n = fpr if res2 == "positive" else (1.0 - fpr)
        num = prev * l1_d * l2_d
        den = num + (1.0 - prev) * l1_n * l2_n
        p_d = num / den
        # 4 probability bands OR binary calibrated
        if rng.random() < 0.5:
            opts = ["condition_present", "condition_absent"]
            ans = opts[0] if p_d >= 0.5 else opts[1]
            soft = [p_d, 1.0 - p_d]
            q = "After observing both independent test results, what is the posterior probability of the condition?"
        else:
            opts = ["under_20pct", "20_to_50pct", "50_to_80pct", "over_80pct"]
            if p_d < 0.20:
                ans = opts[0]
            elif p_d < 0.50:
                ans = opts[1]
            elif p_d < 0.80:
                ans = opts[2]
            else:
                ans = opts[3]
            soft = None
            q = "Using sequential Bayes' theorem across both independent tests, which posterior probability band is correct?"
        text = (
            f"Sequential Screening ({rng.choice(ORGS)}):\n"
            f"- Base prevalence P(D) = {prev*100:.1f}%\n"
            f"- Test sensitivity P(+ | D) = {sens*100:.0f}%\n"
            f"- False positive rate P(+ | not D) = {fpr*100:.0f}%\n"
            f"Two conditionally independent tests are run: Test 1 is {res1}, Test 2 is {res2}."
        )
        cot = [
            f"1. Likelihoods given D: {l1_d:.2f}*{l2_d:.2f}={l1_d*l2_d:.4f}; given not D: {l1_n:.2f}*{l2_n:.2f}={l1_n*l2_n:.4f}.",
            f"2. Numerator = {prev:.3f}*{l1_d*l2_d:.4f} = {num:.5f}; Denominator = {den:.5f}.",
            f"3. Posterior P(D | tests) = {p_d:.4f} ({p_d*100:.1f}%) -> {ans}.",
        ]
        return make_pair(
            ex_id=f"v6_bayes2_{idx}",
            source="v6_py_prob_bayes_exact",
            text=text,
            question=q,
            options=opts,
            answer=ans,
            cot_lines=cot,
            soft_targets=soft,
        )
    else:
        # Exact Expected-Value / Series-Parallel System Reliability with soft probabilities!
        p_a = round(rng.uniform(0.75, 0.96), 2)
        p_b = round(rng.uniform(0.70, 0.95), 2)
        p_c = round(rng.uniform(0.65, 0.95), 2)
        # Parallel (B || C) in series with A
        p_bc = 1.0 - (1.0 - p_b) * (1.0 - p_c)
        p_sys = p_a * p_bc
        opts = ["system_up", "system_down"]
        ans = "system_up" if p_sys >= 0.5 else "system_down"
        text = (
            f"Reliability Model ({rng.choice(ORGS)}):\n"
            f"Component A (single point of failure) operates with probability {p_a:.2f}.\n"
            f"Components B (prob {p_b:.2f}) and C (prob {p_c:.2f}) form a redundant parallel pair (pair works if at least one of B or C works).\n"
            f"All components fail independently. The overall system is UP iff A works AND the (B||C) pair works."
        )
        q = "Compute the exact system uptime probability and predict whether the system is up or down."
        cot = [
            f"1. Parallel pair P(B or C) = 1 - (1-{p_b:.2f})*(1-{p_c:.2f}) = {p_bc:.4f}.",
            f"2. Series with A: P(system_up) = {p_a:.2f} * {p_bc:.4f} = {p_sys:.4f} ({p_sys*100:.1f}%).",
            f"3. Most likely state -> {ans}.",
        ]
        return make_pair(
            ex_id=f"v6_rel_{idx}",
            source="v6_py_prob_bayes_exact",
            text=text,
            question=q,
            options=opts,
            answer=ans,
            cot_lines=cot,
            soft_targets=[p_sys, 1.0 - p_sys],
        )


# 7. Policy Precedence with Effective-Date Filtering (including FUTURE not-yet-effective amendments!)
def gen_policy_precedence(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    eval_date = date(2026, rng.randint(3, 10), rng.randint(5, 25))
    amount = rng.choice([2500, 6000, 12000, 22000, 35000])
    region = rng.choice(["EU", "US", "APAC"])
    is_urgent = rng.choice([True, False])
    vendor_verified = rng.choice([True, False])

    base_cap = rng.choice([5000, 10000, 15000])
    # Amendment 1: active before eval_date
    am1_date = eval_date - timedelta(days=rng.randint(15, 90))
    am1_cap = base_cap + rng.choice([5000, 10000])
    # Amendment 2: sometimes FUTURE (not yet effective!), sometimes active
    am2_future = rng.random() < 0.55
    am2_date = (
        eval_date + timedelta(days=rng.randint(10, 60))
        if am2_future
        else eval_date - timedelta(days=rng.randint(1, 10))
    )
    am2_cap = am1_cap + 15000

    # Regional addendum for EU lowers cap unless vendor_verified
    eu_unverified_block = (region == "EU") and (not vendor_verified)
    # Emergency directive waives cap up to 30000 if urgent & vendor_verified
    eff_cap = am1_cap if am2_future else am2_cap

    if eu_unverified_block:
        ans = "reject_compliance"
        reason = "EU Regional Addendum mandates verified vendor status regardless of amount or urgency."
    elif is_urgent and vendor_verified and amount <= 30000:
        ans = "expedite_approve"
        reason = f"Emergency Directive allows urgent verified requests <= $30,000 (amount=${amount})."
    elif amount <= eff_cap:
        ans = "standard_approve"
        reason = f"Amount ${amount} <= active cap ${eff_cap} (Amendment 2 {'not yet effective' if am2_future else 'active'})."
    else:
        ans = "escalate_cfo"
        reason = f"Amount ${amount} > active cap ${eff_cap} (Amendment 2 {'not yet effective' if am2_future else 'active'})."

    text = (
        f"Governance Policy Manual — {org} (Evaluation Date: {eval_date.isoformat()})\n"
        f"Precedence Order (highest to lowest): Section 4 (Compliance Block) > Section 3 (Emergency Directive) > Active Amendments > Section 1 (Base Policy).\n"
        f"Section 1 (Base Policy): Requests <= ${base_cap} are standard_approve; above that require escalate_cfo.\n"
        f"Section 2A (Amendment 1, effective {am1_date.isoformat()}): Raises standard_approve cap to ${am1_cap}.\n"
        f"Section 2B (Amendment 2, effective {am2_date.isoformat()}): Raises standard_approve cap to ${am2_cap}. (Applies ONLY on or after its effective date.)\n"
        f"Section 3 (Emergency Directive): Urgent requests from verified vendors <= $30,000 receive expedite_approve.\n"
        f"Section 4 (EU Regional Addendum): Any EU request with an unverified vendor MUST be reject_compliance (overrides all approvals and emergency rules).\n\n"
        f"Request Case:\n"
        f"- Date: {eval_date.isoformat()} | Region: {region} | Amount: ${amount}\n"
        f"- Urgent: {'Yes' if is_urgent else 'No'} | Vendor Verified: {'Yes' if vendor_verified else 'No'}"
    )
    q = "Apply the policy precedence and effective dates to select the required action."
    opts = ["standard_approve", "expedite_approve", "escalate_cfo", "reject_compliance"]
    cot = [
        f"1. Check Section 4 (EU Compliance): region={region}, verified={vendor_verified} -> {'BLOCKED' if eu_unverified_block else 'passes'}.",
        f"2. Check active amendments on {eval_date.isoformat()}: Am1 ({am1_date.isoformat()}) active; Am2 ({am2_date.isoformat()}) {'FUTURE/inactive' if am2_future else 'active'} -> active cap=${eff_cap}.",
        f"3. {reason}",
    ]
    return make_pair(
        ex_id=f"v6_pol_{idx}",
        source="v6_py_policy_precedence_v2",
        text=text,
        question=q,
        options=opts,
        answer=ans,
        cot_lines=cot,
    )


# 8. Multi-Hop Chronological Audit Ledger (State transitions + voids + delegations)
def gen_multihop_ledger(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    teams = ["CoreInfra", "PaymentsOps", "SecResponse", "DataPlatform"]
    owners = rng.sample(PEOPLE, 4)
    team_owner = dict(zip(teams, owners))
    ticket_team = rng.choice(teams)
    severity = rng.choice(["sev1", "sev2", "sev3"])
    events = [
        f"09:00 — Ticket opened for service handled by {ticket_team} (initial severity={severity})."
    ]
    cur_team = ticket_team
    cur_sev = severity
    frozen = False

    # 5-7 chronological events including transfers, voids, severity escalations, and owner delegations
    for step in range(rng.randint(5, 7)):
        h = 9 + step
        ev_type = rng.choice(
            ["transfer", "sev_change", "delegate", "void_prev", "distractor"]
        )
        if ev_type == "transfer":
            new_t = rng.choice([t for t in teams if t != cur_team])
            prev_t = cur_team
            cur_team = new_t
            events.append(
                f"{h:02d}:15 — Ticket reassigned from {prev_t} to {cur_team}."
            )
            if rng.random() < 0.35:
                # Reverted!
                cur_team = prev_t
                events.append(
                    f"{h:02d}:22 — Previous reassignment VOIDED due to wrong queue; ownership reverts to {cur_team}."
                )
        elif ev_type == "sev_change":
            new_s = rng.choice(["sev1", "sev2", "sev3"])
            cur_sev = new_s
            events.append(f"{h:02d}:30 — Severity updated to {cur_sev}.")
        elif ev_type == "delegate":
            t_del = rng.choice(teams)
            new_p = rng.choice([p for p in PEOPLE if p not in team_owner.values()])
            events.append(
                f"{h:02d}:40 — {team_owner[t_del]} goes OOO; on-call lead for {t_del} delegated to {new_p}."
            )
            team_owner[t_del] = new_p
        elif ev_type == "void_prev":
            frozen = not frozen
            events.append(
                f"{h:02d}:45 — Incident change-freeze {'ENABLED' if frozen else 'LIFTED'}."
            )
        else:
            other_t = rng.choice([t for t in teams if t != cur_team])
            events.append(
                f"{h:02d}:50 — Unrelated maintenance alert logged for {other_t} (no impact on this ticket)."
            )

    final_team = cur_team
    final_owner = team_owner[final_team]
    text = (
        f"Incident Audit Log — {org}\n"
        f"Initial Team On-Call Leads: "
        + ", ".join(f"{t}={owners[i]}" for i, t in enumerate(teams))
        + "\n"
        f"Chronological Events:\n" + "\n".join(events)
    )
    q = "After replaying all non-voided events in chronological order, which team currently owns the ticket?"
    cot = [
        f"1. Replay reassignments and voids in chronological order (ignoring unrelated alerts).",
        f"2. Final owning team after all updates is {final_team} (current on-call lead: {final_owner}, severity={cur_sev}).",
    ]
    return make_pair(
        ex_id=f"v6_mh_{idx}",
        source="v6_py_multihop_ledger",
        text=text,
        question=q,
        options=teams,
        answer=final_team,
        cot_lines=cot,
    )


# 9. Hard-Constraint Elimination + Weighted Tradeoff Table
def gen_tradeoff_v2(
    rng: random.Random, idx: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    org = rng.choice(ORGS)
    vendors = ["Vendor_Alpha", "Vendor_Beta", "Vendor_Gamma", "Vendor_Delta"]
    max_lat = rng.choice([120, 150, 200])
    max_cost = rng.choice([40, 50, 60])
    w_acc, w_spd, w_cost = rng.choice(
        [(0.5, 0.3, 0.2), (0.4, 0.4, 0.2), (0.6, 0.2, 0.2)]
    )

    rows = []
    # Guarantee at least 2 valid candidates and 1 tempting disqualified candidate!
    disq_idx = rng.randint(0, 3)
    for i, v in enumerate(vendors):
        if i == disq_idx:
            acc = rng.randint(94, 99)
            spd = rng.randint(85, 98)
            cscore = rng.randint(80, 95)
            lat = max_lat + rng.randint(15, 60)  # violates hard latency!
            cost = max_cost - 5
            soc2 = True
        else:
            acc = rng.randint(70, 92)
            spd = rng.randint(65, 92)
            cscore = rng.randint(60, 92)
            lat = max_lat - rng.randint(10, 50)
            cost = max_cost - rng.randint(2, 18)
            soc2 = True if i != (disq_idx + 1) % 4 else rng.choice([True, False])
        ok = (lat <= max_lat) and (cost <= max_cost) and soc2
        wsum = w_acc * acc + w_spd * spd + w_cost * cscore
        rows.append((v, acc, spd, cscore, lat, cost, soc2, ok, wsum))

    valid = [r for r in rows if r[7]]
    best = max(valid, key=lambda r: r[8])
    ans = best[0]

    table = "\n".join(
        f"- {v}: quality={acc}, speed_score={spd}, cost_score={cscore} | latency={lat}ms, price=${cost}k/yr, SOC2={'Yes' if soc2 else 'No'}"
        for v, acc, spd, cscore, lat, cost, soc2, _, _ in rows
    )
    text = (
        f"Vendor Selection — {org}\n"
        f"Hard Constraints (ANY violation disqualifies): latency <= {max_lat}ms, price <= ${max_cost}k/yr, SOC2 == Yes.\n"
        f"Weighted Rubric (among surviving candidates): {w_acc:.1f}*quality + {w_spd:.1f}*speed_score + {w_cost:.1f}*cost_score.\n"
        f"Candidates:\n{table}"
    )
    q = "Eliminate disqualified vendors first, then pick the surviving vendor with the highest weighted rubric score."
    disq_names = [r[0] for r in rows if not r[7]]
    surv_scores = ", ".join(f"{r[0]}={r[8]:.2f}" for r in valid)
    cot = [
        f"1. Check hard constraints (lat<={max_lat}ms, price<=${max_cost}k, SOC2=Yes): disqualified = {disq_names}.",
        f"2. Compute weighted scores for survivors: {surv_scores}.",
        f"3. Highest surviving score is {ans} ({best[8]:.2f}).",
    ]
    return make_pair(
        ex_id=f"v6_tr_{idx}",
        source="v6_py_tradeoff_v2",
        text=text,
        question=q,
        options=vendors,
        answer=ans,
        cot_lines=cot,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Quartz v6 Zero-Contamination Verified Hard Text + CoT Dataset"
    )
    ap.add_argument("--v5-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v5")
    ap.add_argument("--out-dir", type=Path, default=QUARTZ_ROOT / "data" / "quartz_v6")
    ap.add_argument("--seed", type=int, default=202606)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    filt = JevBenchContaminationFilter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Generate ~5,200 brand-new, ultra-diverse Python-verified v6 items + exact CoT traces!
    specs = [
        ("tz_deadline", gen_tz_deadline, 650),
        ("fx_tax_tier", gen_fx_tax_tier, 650),
        ("uptime_sla", gen_uptime_sla, 600),
        ("calendar_notice", gen_calendar_notice, 600),
        ("shift_duration", gen_shift_duration, 500),
        ("exact_bayes", gen_exact_bayes, 1100),
        ("policy_prec", gen_policy_precedence, 500),
        ("multihop_ledger", gen_multihop_ledger, 400),
        ("tradeoff_v2", gen_tradeoff_v2, 300),
    ]

    v6_train_dec: list[dict[str, Any]] = []
    v6_val_dec: list[dict[str, Any]] = []
    v6_train_cot: list[dict[str, Any]] = []
    n_filtered = 0

    for name, fn, count in specs:
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(count):
            dec, s2 = fn(rng, i)
            if not filt.is_text_clean(
                extract_example_text(dec)
            ) or not filt.is_text_clean(extract_example_text(s2)):
                n_filtered += 1
                continue
            pairs.append((dec, s2))
        rng.shuffle(pairs)
        n_val = max(25, int(0.08 * len(pairs)))
        for dec, _ in pairs[:n_val]:
            v6_val_dec.append(dec)
        for dec, s2 in pairs[n_val:]:
            v6_train_dec.append(dec)
            v6_train_cot.append(s2)

    # Merge with v5 clean text + v5 clean CoT!
    def read_jsonl(p: Path) -> list[dict[str, Any]]:
        if not p.exists():
            return []
        return [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    v5_train_text = read_jsonl(args.v5_dir / "train_v5_text.jsonl")
    v5_val_text = read_jsonl(args.v5_dir / "val_v5_text.jsonl")
    v5_train_cot = read_jsonl(args.v5_dir / "train_v5_s2_cot.jsonl")

    all_train_text = v5_train_text + v6_train_dec
    all_val_text = v5_val_text + v6_val_dec
    all_train_cot = v5_train_cot + v6_train_cot

    rng.shuffle(all_train_text)
    rng.shuffle(all_train_cot)

    def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "train_v6_text.jsonl", all_train_text)
    write_jsonl(args.out_dir / "val_v6_text.jsonl", all_val_text)
    write_jsonl(args.out_dir / "train_v6_s2_cot.jsonl", all_train_cot)
    # Also write a v6-only CoT file for concentrated high-yield CoT sampling
    write_jsonl(args.out_dir / "train_v6_new_cot_only.jsonl", v6_train_cot)

    c_tr = Counter(r.get("source", "?") for r in v6_train_dec)
    print(f"=== Quartz v6 Verified Hard Text + CoT Dataset Built ===")
    print(
        f"  New v6 train text: {len(v6_train_dec)} | New v6 val text: {len(v6_val_dec)} | New v6 CoT: {len(v6_train_cot)} (filtered={n_filtered})"
    )
    print(f"  Total train_v6_text.jsonl: {len(all_train_text)}")
    print(f"  Total val_v6_text.jsonl:   {len(all_val_text)}")
    print(f"  Total train_v6_s2_cot.jsonl: {len(all_train_cot)}")
    print("  New v6 breakdown:", dict(sorted(c_tr.items())))


if __name__ == "__main__":
    main()
