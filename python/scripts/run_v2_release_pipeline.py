#!/usr/bin/env python3
"""End-to-End Export & Verification Pipeline for `quartz-4b-v2` and `quartz-2b-v2`.

Given trained merged checkpoints in `checkpoints/quartz_{4b,2b}_v2/merged/`, this script:
  1. Exports `INT8`, `Q4_0`, and `Q3_0_mix` `.safetensors` + lazy-mmap `.lm_head.qshard` into `artifacts/`
  2. Runs full JevBench Public Text Track (231 decisions) + ImageJevBench Box Track (300 images @ 560 tok!)
  3. Runs Pure-Rust Sparse NIAH (`4K -> 1M` tokens) on `INT8`
  4. Runs Speed & Lossless Parity verification (`CUDA`) to confirm 0 speed regression & 100% `lossless_exact`!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

QUARTZ_ROOT = Path(__file__).resolve().parents[2]


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n==================== {title} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["4b", "2b"], required=True)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-niah", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    v = args.variant
    merged = QUARTZ_ROOT / "checkpoints" / f"quartz_{v}_v2" / "merged"

    if not args.skip_export:
        run_step(
            [
                py,
                str(
                    QUARTZ_ROOT / "python" / "scripts" / "export_quartz_safetensors.py"
                ),
                "--merged-dir",
                str(merged),
                "--out-dir",
                str(QUARTZ_ROOT / "artifacts"),
                "--prefix",
                f"quartz-{v}-v2",
                "--quants",
                "int8",
                "q4_0",
                "q3_0_mix",
            ],
            f"Export quartz-{v}-v2 (int8, q4_0, q3_0_mix)",
        )

    # Full JevBench Text (231) + ImageJevBench Box (300 @ 560 tokens!)
    run_step(
        [
            py,
            str(QUARTZ_ROOT / "python" / "scripts" / "bench_jevbench.py"),
            "--models",
            f"quartz-{v}-v2-int8",
            f"quartz-{v}-v2-q4_0",
            f"quartz-{v}-v2-q3_0_mix",
            "--box-models",
            f"quartz-{v}-v2-int8",
            "--backend",
            "cuda",
            "--vision-budget",
            "560",
            "--out",
            str(QUARTZ_ROOT / "research" / f"jevbench_v2_{v}.json"),
        ],
        f"JevBench Text + ImageJevBench Box (quartz-{v}-v2)",
    )

    if not args.skip_niah:
        run_step(
            [
                py,
                str(QUARTZ_ROOT / "python" / "scripts" / "bench_sparse_niah.py"),
                "--models",
                f"quartz-{v}-v2-int8",
                "--grid-lengths",
                "4096",
                "16384",
                "32768",
                "65536",
                "--grow-milestones",
                "65536",
                "131072",
                "262144",
                "524288",
                "1000000",
                "--out",
                str(QUARTZ_ROOT / "research" / f"sparse_niah_{v}_v2.json"),
            ],
            f"Pure-Rust Sparse NIAH 4K -> 1M (quartz-{v}-v2-int8)",
        )

    # Standard zero-regression suite (BoolQ, DBPedia-14, ARC-C, ContractNLI, QuALITY, GSM8K, Strict JSON)
    base_hf = "google/gemma-4-E4B-it" if v == "4b" else "google/gemma-4-E2B-it"
    run_step(
        [
            py,
            str(QUARTZ_ROOT / "python" / "scripts" / "bench_standard_suites.py"),
            "--kind",
            "quartz",
            "--name",
            f"quartz-{v}-v2",
            "--merged-dir",
            str(merged),
            "--base-hf",
            base_hf,
            "--skip-niah",
            "--out-json",
            str(QUARTZ_ROOT / "research" / f"std_suites_v2_{v}.json"),
        ],
        f"Standard Suites + GSM8K/JSON Zero-Regression (quartz-{v}-v2)",
    )

    # Pure-Rust CUDA Speed + Lossless Parity Check across INT8, Q4_0, Q3_0_mix
    for qm in ("int8", "q4_0", "q3_0_mix"):
        run_step(
            [
                str(QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"),
                "chat",
                "--model",
                str(QUARTZ_ROOT / "artifacts" / f"quartz-{v}-v2-{qm}.safetensors"),
                "--prompt",
                "Summarize the benefits of sparse p-RoPE block attention and looped reasoning.",
                "--max-tokens",
                "64",
                "--backend",
                "cuda",
                "--compare-lossless",
            ],
            f"Speed & Lossless Verification (quartz-{v}-v2-{qm})",
        )


if __name__ == "__main__":
    main()
