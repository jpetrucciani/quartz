from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quartz.attention import prope_contiguous_perm_indices

QUARTZ_MAGIC = b"QTZMD001"
LM_SHARD_MAGIC = b"QTZLM001"
ALIGN = 64


def _pad64(buf: bytearray) -> None:
    rem = len(buf) % ALIGN
    if rem:
        buf.extend(b"\x00" * (ALIGN - rem))


def quantize_int8_per_row(w: torch.Tensor) -> tuple[bytes, bytes]:
    wf = w.detach().float().cpu().contiguous()
    if wf.ndim == 1:
        wf = wf.unsqueeze(0)
    scales = wf.abs().amax(dim=-1) / 127.0
    scales = scales.clamp(min=1e-8)
    q = torch.round(wf / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.numpy().tobytes(), scales.to(torch.float32).numpy().tobytes()


def permute_global_layer_weights_for_prope(
    state_dict: dict[str, torch.Tensor],
    global_layer_indices: list[int],
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
) -> dict[str, torch.Tensor]:
    """
    Permute global `q_proj`, `k_proj`, `q_norm`, `k_norm` rows once at export time so every
    head vector is laid out contiguously as `[rot_lo(64), rot_hi(64), unrot(384)]`.
    Preserves exact dot products while letting Rust/CUDA/Metal/AVX-512 slice the 75% content
    channel as a single contiguous 384-element span with zero gather overhead!
    """
    perm = prope_contiguous_perm_indices(head_dim, partial_rotary_factor)
    out = dict(state_dict)
    for li in global_layer_indices:
        pfx = f"backbone.language_model.layers.{li}.self_attn"
        for proj_name in (f"{pfx}.q_proj.weight", f"{pfx}.k_proj.weight"):
            if proj_name in out:
                w = out[proj_name]
                n_heads = w.shape[0] // head_dim
                w_perm = (
                    w.view(n_heads, head_dim, w.shape[1])[:, perm, :]
                    .reshape_as(w)
                    .contiguous()
                )
                out[proj_name] = w_perm
        for norm_name in (f"{pfx}.q_norm.weight", f"{pfx}.k_norm.weight"):
            if norm_name in out:
                out[norm_name] = out[norm_name][perm].contiguous()
    return out


def export_lm_head_shard(
    lm_head_weight: torch.Tensor,
    shard_path: Path,
    quant_mode: str = "int8",
) -> Path:
    """
    Export the 262,144 x 2,560 System-2 `lm_head` into an isolated lazy-`mmap` `.qshard`
    file (`QTZLM001`), ensuring System-1 `/v1/decide` faults ZERO memory pages of `lm_head`.
    """
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    shape = list(lm_head_weight.shape)

    data_buf = bytearray()
    scale_entry = None
    if quant_mode == "int8":
        w_bytes, s_bytes = quantize_int8_per_row(lm_head_weight)
        w_off = 0
        data_buf.extend(w_bytes)
        _pad64(data_buf)
        s_off = len(data_buf)
        data_buf.extend(s_bytes)
        dtype = "int8"
        scale_entry = {
            "name": "lm_head.weight.__scale",
            "dtype": "fp32",
            "shape": [shape[0]],
            "offset": s_off,
            "byte_len": len(s_bytes),
        }
    else:
        wf16 = (
            lm_head_weight.detach()
            .to(torch.float16)
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )
        w_off = 0
        data_buf.extend(wf16)
        dtype = "fp16"

    hdr_placeholder = {
        "weight": {
            "name": "lm_head.weight",
            "dtype": dtype,
            "shape": shape,
            "offset": 0,
            "byte_len": len(w_bytes) if quant_mode == "int8" else len(data_buf),
        },
        "scale": scale_entry,
    }
    # Compute exact aligned data base offset
    hdr_json = json.dumps(hdr_placeholder).encode("utf-8")
    base_off = 16 + len(hdr_json)
    if base_off % ALIGN:
        base_off += ALIGN - (base_off % ALIGN)
    # Recompute with actual offsets
    hdr_placeholder["weight"]["offset"] = base_off + w_off
    if scale_entry is not None:
        hdr_placeholder["scale"]["offset"] = base_off + s_off
    hdr_json = json.dumps(hdr_placeholder).encode("utf-8")
    pad_hdr = base_off - (16 + len(hdr_json))
    if pad_hdr < 0:
        # Grow base_off by one alignment block if digits expanded
        base_off += ALIGN
        hdr_placeholder["weight"]["offset"] = base_off + w_off
        if scale_entry is not None:
            hdr_placeholder["scale"]["offset"] = base_off + s_off
        hdr_json = json.dumps(hdr_placeholder).encode("utf-8")
        pad_hdr = base_off - (16 + len(hdr_json))

    with shard_path.open("wb") as f:
        f.write(LM_SHARD_MAGIC)
        f.write(struct.pack("<Q", len(hdr_json)))
        f.write(hdr_json)
        f.write(b"\x00" * pad_hdr)
        f.write(data_buf)
    return shard_path
