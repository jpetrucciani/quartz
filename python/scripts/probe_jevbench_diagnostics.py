#!/usr/bin/env python3
"""5-Minute JevBench Hard Diagnostic Probe on `quartz-4b-v1-int8`:

Tests TWO zero-retraining hypotheses on JevBench `hard_public` (111 items):
  1. Pure System-1 `max_loops = 1` vs `max_loops = 2` (Looped Core)
  2. Adaptive Dual-Head Cascade: when System-1 confidence < threshold (or epistemic_uncertainty
     > tau), escalate to our own System-2 CoT (160 tokens at ~333 tok/s) and re-score with System-1!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

JEVBENCH_DIR = Path("/tmp/jevbench")
QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(JEVBENCH_DIR))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from bench_jevbench import (
    build_text_request,
    http_json,
    start_quartz_server,
    stop_server,
)  # noqa: E402
from jevbench import composite_v13, metrics, scoring  # noqa: E402


def main() -> None:
    model_path = QUARTZ_ROOT / "artifacts" / "quartz-4b-v1-int8.safetensors"
    port = 8821
    items = [
        json.loads(l)
        for l in (JEVBENCH_DIR / "datasets" / "public" / "hard.jsonl")
        .read_text()
        .splitlines()
        if l.strip()
    ]

    proc = start_quartz_server(model_path, "cuda", port)
    try:
        decide_url = f"http://127.0.0.1:{port}/v1/decide"
        chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"

        # Warmup
        w_req, _ = build_text_request(items[0])
        http_json(decide_url, w_req)

        # 1. Run pure System-1 (T=1) and record confidence/uncertainty + predictions
        s1_t1 = []
        s1_t2_correct = 0
        cascade_correct = 0
        cascade_escalated = 0
        cascade_lats = []
        fam_s1 = defaultdict(lambda: [0, 0])
        fam_cas = defaultdict(lambda: [0, 0])

        for idx, item in enumerate(items):
            req, opt_to_label = build_text_request(item)
            labels = [str(x) for x in item["labels"]]
            task_obj = SimpleNamespace(
                id=item["id"],
                labels=labels,
                expected=str(item["expected"]),
                question=item["question"],
                group=item.get("group"),
                family=item.get("family", "unknown"),
            )

            resp1, lat1 = http_json(decide_url, req)
            dec1 = resp1["decisions"]["decision"]
            probs1 = {
                lab: float(dec1["probs"].get(opt_s, dec1["probs"].get(lab, 0.0)))
                for opt_s, lab in opt_to_label.items()
            }
            sc1 = scoring.score_task(probs1, task_obj)
            conf1 = float(dec1["confidence"])
            unc1 = float(dec1["epistemic_uncertainty"])
            s1_t1.append((sc1["correct"], conf1, unc1))
            fam_s1[task_obj.family][1] += 1
            if sc1["correct"]:
                fam_s1[task_obj.family][0] += 1

            # Also check T=2 Looped Core on first 40 items (quick check)
            if idx < 40:
                req2 = dict(req)
                req2["max_loops"] = 2
                resp2, _ = http_json(decide_url, req2)
                dec2 = resp2["decisions"]["decision"]
                probs2 = {
                    lab: float(dec2["probs"].get(opt_s, dec2["probs"].get(lab, 0.0)))
                    for opt_s, lab in opt_to_label.items()
                }
                if scoring.score_task(probs2, task_obj)["correct"]:
                    s1_t2_correct += 1

            # Adaptive escalation: if System-1 is uncertain (conf < 0.85 or unc > 0.20), run brief CoT + re-decide!
            fam_cas[task_obj.family][1] += 1
            if conf1 < 0.85 or unc1 > 0.20:
                cascade_escalated += 1
                state_str = (
                    item["state"]
                    if isinstance(item["state"], str)
                    else json.dumps(item["state"], indent=2)
                )
                opts_str = "\n".join(f"- {o}" for o in req["schema"][0]["options"])
                prompt = (
                    f"{state_str}\n\nQuestion: {req['schema'][0]['question']}\nOptions:\n{opts_str}\n\n"
                    "Think step by step concisely, check any dates/numbers/exceptions carefully, and conclude with the exact winning option."
                )
                chat_resp, lat_c = http_json(
                    chat_url,
                    {
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 160,
                        "use_mtp": True,
                    },
                    timeout=120.0,
                )
                cot = chat_resp["choices"][0]["message"]["content"]
                # Re-score with System-1 conditioned on state + CoT!
                req_re = dict(req)
                req_re["media"] = {
                    "text": f"{state_str}\n\n[Reasoning Analysis]\n{cot}"
                }
                resp_re, lat_re = http_json(decide_url, req_re)
                dec_re = resp_re["decisions"]["decision"]
                probs_re = {
                    lab: float(
                        dec_re["probs"].get(opt_s, dec_re["probs"].get(lab, 0.0))
                    )
                    for opt_s, lab in opt_to_label.items()
                }
                sc_re = scoring.score_task(probs_re, task_obj)
                ok_final = bool(sc_re["correct"])
                cascade_lats.append(lat1 + lat_c + lat_re)
            else:
                ok_final = bool(sc1["correct"])
                cascade_lats.append(lat1)

            if ok_final:
                cascade_correct += 1
                fam_cas[task_obj.family][0] += 1

            if (idx + 1) % 25 == 0:
                print(
                    f"  [{idx+1}/111] s1={sum(x[0] for x in s1_t1)}/{idx+1} cascade={cascade_correct}/{idx+1} (esc={cascade_escalated})",
                    flush=True,
                )

        s1_tot = sum(x[0] for x in s1_t1)
        s1_40 = sum(x[0] for x in s1_t1[:40])
        out = {
            "n": len(items),
            "sys1_t1_acc": round(s1_tot / len(items), 4),
            "sys1_first40_t1_acc": round(s1_40 / 40.0, 4),
            "sys1_first40_t2_acc": round(s1_t2_correct / 40.0, 4),
            "adaptive_cascade_acc": round(cascade_correct / len(items), 4),
            "adaptive_escalated_count": cascade_escalated,
            "adaptive_p50_ms": round(metrics.percentile(cascade_lats, 0.5) * 1000.0, 1),
            "adaptive_p95_ms": round(
                metrics.percentile(cascade_lats, 0.95) * 1000.0, 1
            ),
            "by_family": {
                f: {
                    "n": fam_s1[f][1],
                    "sys1_acc": round(fam_s1[f][0] / fam_s1[f][1], 4),
                    "cascade_acc": round(fam_cas[f][0] / fam_cas[f][1], 4),
                }
                for f in sorted(fam_s1)
            },
        }
        Path(QUARTZ_ROOT / "research" / "jevbench_hard_diagnostic.json").write_text(
            json.dumps(out, indent=2)
        )
        print("\n=== JEVBENCH HARD DIAGNOSTIC ===", flush=True)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
