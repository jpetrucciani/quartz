#!/usr/bin/env python3
"""Fast ablation benchmark harness for the Quartz Pure-Rust CUDA & CPU Hyper-Optimization Sprint."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
QUARTZ_BIN = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"
LD_LIB = os.environ.get("LD_LIBRARY_PATH", "")
PROMPT = "Summarize the benefits of sparse p-RoPE block attention and looped reasoning in a pure-Rust server."


def run_q(args: list[str], timeout: int = 180) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LD_LIB
    res = subprocess.run(
        [str(QUARTZ_BIN)] + args,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"quartz {' '.join(args)} failed:\n{res.stderr}\n{res.stdout}"
        )
    txt = res.stdout.strip()
    return json.loads(txt[txt.find("{") :])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["cuda"])
    ap.add_argument(
        "--models", nargs="+", default=["2b-q4_0", "2b-int8", "4b-q4_0", "4b-int8"]
    )
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--cpu-tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--with-sys1", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rows = {}
    print(
        f"{'Model':16s} {'Backend':18s} {'Base tok/s':>11s} {'MTP tok/s':>11s} {'Spd':>6s} {'TTFT ms':>8s} {'Exact':>6s} {'Sys1 p50':>9s}"
    )
    print("-" * 92)
    for m in args.models:
        mpath = (
            QUARTZ_ROOT / "artifacts" / f"quartz-{m.replace('-', '-v1-')}.safetensors"
        )
        for be in args.backends:
            toks = args.max_tokens if be == "cuda" else args.cpu_tokens
            cmd = [
                "chat",
                "--model",
                str(mpath),
                "--prompt",
                PROMPT,
                "--max-tokens",
                str(toks),
                "--backend",
                be,
                "--compare-lossless",
            ]
            if args.threads is not None:
                cmd = ["--threads", str(args.threads)] + cmd
            c = run_q(cmd)
            s1_ms = None
            if args.with_sys1:
                bcmd = [
                    "bench",
                    "--model",
                    str(mpath),
                    "--request",
                    str(QUARTZ_ROOT / "fixtures" / "sample_text_only.json"),
                    "--backend",
                    be,
                    "--iters",
                    "3",
                ]
                if args.threads is not None:
                    bcmd = ["--threads", str(args.threads)] + bcmd
                b = run_q(bcmd)
                s1_ms = b["inline_decide_p50_ms"]
            key = f"{m}:{be}"
            rows[key] = {
                "backend": c["backend"],
                "base_tok_s": round(c["baseline"]["decode_tok_s"], 2),
                "mtp_tok_s": round(c["mtp"]["decode_tok_s"], 2),
                "speedup_x": c["speedup_x"],
                "ttft_ms": round(c["mtp"]["ttft_ms"], 2),
                "lossless_exact": c["lossless_exact_match"],
                "verify_steps": c["mtp"]["verify_steps"],
                "accepted": c["mtp"]["mtp_draft_accepted"],
                "first_8_ids": c["baseline"]["token_ids"][:8],
                "sys1_p50_ms": round(s1_ms, 2) if s1_ms is not None else None,
            }
            s1_s = f"{s1_ms:7.2f}ms" if s1_ms is not None else "    —    "
            print(
                f"{m:16s} {c['backend']:18s} {c['baseline']['decode_tok_s']:11.2f} {c['mtp']['decode_tok_s']:11.2f} "
                f"{c['speedup_x']:5.2f}x {c['mtp']['ttft_ms']:8.2f} {str(c['lossless_exact_match']):>6s} {s1_s:>9s}"
            )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
