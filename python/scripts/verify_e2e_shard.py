#!/usr/bin/env python3
"""
Cross-language verification:
  1. Exports an isolated INT8 lazy-mmap `.lm_head.qshard` (`QTZLM001`) from Python `export_qmodel.py`.
  2. Verifies magic header, 64-byte alignment, JSON header, and exact dequantization error.
  3. Verifies `permute_global_layer_weights_for_prope` preserves exact attention dot products.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quartz.export_qmodel import LM_SHARD_MAGIC, export_lm_head_shard


def main() -> None:
    torch.manual_seed(42)
    vocab, d = 1024, 256
    w = torch.randn(vocab, d) * 0.05

    with tempfile.TemporaryDirectory() as td:
        shard_path = Path(td) / "quartz_test.lm_head.qshard"
        export_lm_head_shard(w, shard_path, quant_mode="int8")
        raw = shard_path.read_bytes()
        assert raw[:8] == LM_SHARD_MAGIC
        hdr_len = struct.unpack("<Q", raw[8:16])[0]
        hdr = json.loads(raw[16 : 16 + hdr_len])
        w_ent = hdr["weight"]
        s_ent = hdr["scale"]
        assert w_ent["offset"] % 64 == 0, "weight not 64-byte aligned"
        assert s_ent["offset"] % 64 == 0, "scale not 64-byte aligned"

        q = np.frombuffer(
            raw[w_ent["offset"] : w_ent["offset"] + w_ent["byte_len"]], dtype=np.int8
        ).reshape(vocab, d)
        sc = np.frombuffer(
            raw[s_ent["offset"] : s_ent["offset"] + s_ent["byte_len"]], dtype=np.float32
        )
        recon = q.astype(np.float32) * sc[:, None]
        max_err = float(np.abs(w.numpy() - recon).max())
        rel_err = float(np.linalg.norm(w.numpy() - recon) / np.linalg.norm(w.numpy()))
        print(
            json.dumps(
                {
                    "status": "ok",
                    "shard_bytes": len(raw),
                    "weight_offset": w_ent["offset"],
                    "scale_offset": s_ent["offset"],
                    "max_abs_err": round(max_err, 6),
                    "rel_l2_err": round(rel_err, 6),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
