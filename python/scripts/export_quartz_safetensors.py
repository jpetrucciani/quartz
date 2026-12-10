#!/usr/bin/env python3
"""
Export a trained `quartz-4b-v1` merged checkpoint (`checkpoints/quartz_4b_v1/merged/`) into:
  - 100% spec-compliant `.safetensors` (`INT8` and/or `Q4_0`) with embedded `tokenizer.json`,
    FP16 `TwoStageJointSchemaHead` (Invariant #4), Stage 1 `BlockCompressor` + `query_gate`,
    Stage 2 `looped_core` (`beta`, `loop_gate`), and Stage 3 `mtp.heads.{0..2}`!
  - Isolated lazy-`mmap` `QTZLM001` `.lm_head.qshard` (`INT8` or `Q4_0`), guaranteeing
    0 `lm_head` page faults on System-1 `/v1/decide` traffic!
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import Gemma4Model

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
from quartz.export_qmodel import LM_SHARD_MAGIC, permute_global_layer_weights_for_prope

ALIGN = 64
Q4_0_GROUP = 32
Q3_0_GROUP = 32


def quantize_q3_0(
    tensor: torch.Tensor, group_size: int = Q3_0_GROUP
) -> tuple[bytes, list[int]]:
    """
    Sub-4-bit Q3_0 (3.5 bpw = 14 B per 32 weights, 22.2% smaller than Q4_0!):
      [2 B f16 scale | 8 B low-2-bit (4 weights/byte) | 4 B high-1-bit u32 mask]
    Signed value = ((lo2_j | (hi1_j << 2)) - 4) * scale, q in [-4, 3].
    """
    t = tensor.detach().float().cpu().contiguous()
    shape = list(t.shape)
    k = shape[-1]
    pad = (group_size - (k % group_size)) % group_size
    if pad > 0:
        t = torch.nn.functional.pad(t, (0, pad))
    blocks = t.view(-1, group_size).numpy()
    max_abs = np.maximum(np.abs(blocks).max(axis=-1), 1e-8)
    # Asymmetric 3-bit signed [-4, 3]: scale by max_abs / 3.5 so [-4..+3] covers full range cleanly
    scales = (max_abs / 3.5).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.round(blocks / scales_f32[:, None]), -4, 3).astype(np.int8)
    u = (q + 4).astype(np.uint8)  # [n_blocks, 32] in [0..7]
    lo2 = u & 3
    hi1 = (u >> 2) & 1

    # Pack 32 x 2-bit -> 8 bytes (4 weights/byte)
    lo_packed = (
        lo2[:, 0::4] | (lo2[:, 1::4] << 2) | (lo2[:, 2::4] << 4) | (lo2[:, 3::4] << 6)
    ).astype(
        np.uint8
    )  # [n_blocks, 8]

    # Pack 32 x 1-bit -> 4 bytes (little-endian u32 mask -> directly usable as AVX-512 __mmask32!)
    shifts = np.arange(32, dtype=np.uint32)
    hi_u32 = np.bitwise_or.reduce(
        hi1.astype(np.uint32) << shifts[None, :], axis=-1
    )  # [n_blocks]

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 14), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:10] = lo_packed
    out[:, 10:14] = hi_u32.view(np.uint8).reshape(n_blocks, 4)
    return out.tobytes(), shape


def _f32_to_ue4m3_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact match to `qtz_f32_to_ue4m3` / `qtz_ue4m3_to_f32` in `cuda_v3.rs`."""
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.uint8)
    pos = x > 0.0
    hi = x >= 448.0
    out[hi] = 0x7E
    mid = pos & (~hi)
    if np.any(mid):
        xm = x[mid]
        bits = xm.view(np.uint32)
        exp = ((bits >> 23) & 0xFF).astype(np.int32) - 127 + 7
        mant = ((bits >> 20) & 0x7).astype(np.uint32)
        rb = ((bits >> 19) & 0x1).astype(np.uint32)
        sub_m = exp <= 0
        res = np.zeros(xm.shape, dtype=np.uint8)
        if np.any(sub_m):
            sub_v = np.clip(np.rint(xm[sub_m] * 512.0), 0, 7).astype(np.uint8)
            res[sub_m] = sub_v
        nrm_m = ~sub_m
        if np.any(nrm_m):
            en = exp[nrm_m].copy()
            mn = mant[nrm_m] + rb[nrm_m]
            carry = mn >= 8
            mn = np.where(carry, 0, mn)
            en = np.where(carry, en + 1, en)
            ov = en >= 15
            res_n = np.where(
                ov, 0x7E, ((en.astype(np.uint32) << 3) | (mn & 7)).astype(np.uint8)
            )
            res[nrm_m] = res_n
        out[mid] = res
    # Exact dequantized UE4M3 float values
    e = ((out >> 3) & 0xF).astype(np.int32)
    m = (out & 0x7).astype(np.float32)
    sc_f32 = np.where(
        e == 0, m / 512.0, (1.0 + m * 0.125) * np.ldexp(1.0, e - 7)
    ).astype(np.float32)
    return out, sc_f32


def quantize_nvfp4(tensor: torch.Tensor) -> tuple[bytes, list[int]]:
    """
    Two-level Blackwell NVFP4 (`E2M1` + block-16 `UE4M3` + `f32` global scale = 4.50 bpw):
      [N*K/2 packed E2M1 nibbles | N*K/16 UE4M3 block-16 scales | 4B LE f32 global alpha]
    Matches `quartz_gemm_nvfp4_tc_{m1to8,splitk_m1to8}_kernel` bit-for-bit!
    """
    t = tensor.detach().float().cpu().contiguous()
    shape = list(t.shape)
    assert (
        len(shape) == 2 and shape[0] % 16 == 0 and shape[1] % 64 == 0
    ), f"NVFP4 requires N%16==0, K%64==0; got {shape}"
    n, k = shape
    w = t.numpy()  # [N, K]
    w_max = float(np.max(np.abs(w)))
    # Global tensor scale places block-16 scales squarely in full-precision normal UE4M3 [0.125 .. 16.0]
    alpha = np.float32(max(w_max / (6.0 * 16.0), 1e-12))
    w_scaled = w / alpha  # [N, K]

    blks = w_scaled.reshape(n, k // 16, 16)
    blk_max = np.max(np.abs(blks), axis=-1)  # [N, K/16]
    sc_u8, sc_f32 = _f32_to_ue4m3_np(blk_max / 6.0)
    inv_sc = np.where(sc_f32 > 1e-12, 1.0 / sc_f32, 0.0).astype(np.float32)
    q_val = blks * inv_sc[:, :, None]  # in [-6, 6]

    # Exact E2M1 round-to-nearest-even onto {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    sign = (q_val < 0.0).astype(np.uint8) << 3
    aq = np.abs(q_val)
    # Midpoints (ties to even): 0.25(0->0), 0.75(1->0.5), 1.25(2->1.0), 1.75(3->1.5), 2.5(4->2.0), 3.5(5->3.0), 5.0(6->4.0)
    mag = np.zeros_like(aq, dtype=np.uint8)
    mag = np.where(aq > 0.25, 1, mag)
    mag = np.where(aq >= 0.75, 2, mag)
    mag = np.where(aq > 1.25, 3, mag)
    mag = np.where(aq >= 1.75, 4, mag)
    mag = np.where(aq > 2.50, 5, mag)
    mag = np.where(aq >= 3.50, 6, mag)
    mag = np.where(aq > 5.00, 7, mag)
    nib = (sign | mag).reshape(n, k)  # [N, K] u8 in 0..15
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)  # [N, K/2]
    raw = (
        packed.tobytes()
        + sc_u8.astype(np.uint8).tobytes()
        + struct.pack("<f", float(alpha))
    )
    return raw, shape


def quantize_int8_per_row(tensor: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    t = tensor.detach().float().cpu().contiguous()
    shape = list(t.shape)
    rows = t.view(-1, shape[-1])
    max_abs = rows.abs().amax(dim=-1).clamp(min=1e-8)
    scales = (max_abs / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(rows / scales.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q.numpy().tobytes(), scales.numpy().astype("<f4").tobytes(), shape


def quantize_q4_0(
    tensor: torch.Tensor, group_size: int = Q4_0_GROUP
) -> tuple[bytes, list[int]]:
    t = tensor.detach().float().cpu().contiguous()
    shape = list(t.shape)
    k = shape[-1]
    pad = (group_size - (k % group_size)) % group_size
    if pad > 0:
        t = torch.nn.functional.pad(t, (0, pad))
    blocks = t.view(-1, group_size).numpy()
    max_abs = np.maximum(np.abs(blocks).max(axis=-1), 1e-8)
    scales = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.round(blocks / scales_f32[:, None]), -8, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes(), shape


def export_lm_head_qshard(
    lm_head_weight: torch.Tensor, shard_path: Path, quant_mode: str
) -> Path:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    shape = list(lm_head_weight.shape)
    data_buf = bytearray()
    scale_entry = None

    if quant_mode == "int8":
        w_bytes, s_bytes, _ = quantize_int8_per_row(lm_head_weight)
        data_buf.extend(w_bytes)
        if len(data_buf) % ALIGN:
            data_buf.extend(b"\x00" * (ALIGN - (len(data_buf) % ALIGN)))
        s_off = len(data_buf)
        data_buf.extend(s_bytes)
        dtype = "int8"
        w_len = len(w_bytes)
        scale_entry = {
            "name": "lm_head.weight.__scale",
            "dtype": "fp32",
            "shape": [shape[0]],
            "offset": s_off,
            "byte_len": len(s_bytes),
        }
    elif quant_mode == "q4_0":
        w_bytes, _ = quantize_q4_0(lm_head_weight)
        data_buf.extend(w_bytes)
        dtype = "q4_0"
        w_len = len(w_bytes)
    else:
        w_bytes = (
            lm_head_weight.detach()
            .to(torch.float16)
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )
        data_buf.extend(w_bytes)
        dtype = "fp16"
        w_len = len(w_bytes)

    hdr = {
        "weight": {
            "name": "lm_head.weight",
            "dtype": dtype,
            "shape": shape,
            "offset": 0,
            "byte_len": w_len,
        },
        "scale": scale_entry,
    }
    hdr_json = json.dumps(hdr).encode("utf-8")
    base_off = 16 + len(hdr_json)
    if base_off % ALIGN:
        base_off += ALIGN - (base_off % ALIGN)
    hdr["weight"]["offset"] = base_off
    if scale_entry is not None:
        hdr["scale"]["offset"] = base_off + scale_entry["offset"]
    hdr_json = json.dumps(hdr).encode("utf-8")
    pad_hdr = base_off - (16 + len(hdr_json))
    if pad_hdr < 0:
        base_off += ALIGN
        hdr["weight"]["offset"] = base_off
        if scale_entry is not None:
            hdr["scale"]["offset"] = base_off + s_off
        hdr_json = json.dumps(hdr).encode("utf-8")
        pad_hdr = base_off - (16 + len(hdr_json))

    with shard_path.open("wb") as f:
        f.write(LM_SHARD_MAGIC)
        f.write(struct.pack("<Q", len(hdr_json)))
        f.write(hdr_json)
        f.write(b"\x00" * pad_hdr)
        f.write(data_buf)
    size_mb = shard_path.stat().st_size / (1024 * 1024)
    print(f"Exported {shard_path} [QTZLM001 {dtype}] ({size_mb:.1f} MiB)")
    return shard_path


def build_manifest(
    cfg,
    qmods: dict[str, Any],
    quant_mode: str,
    head_dtype: str,
    lm_shard_filename: str,
    is_prope_permuted: bool,
) -> dict[str, Any]:
    tc = cfg.text_config
    vc = cfg.vision_config
    ac = cfg.audio_config
    num_layers = int(tc.num_hidden_layers)
    num_kv_shared = int(tc.num_kv_shared_layers)
    layer_head_dims = [int(tc.per_layer_config[i].head_dim) for i in range(num_layers)]
    layer_kv_heads = [
        int(tc.per_layer_config[i].num_key_value_heads) for i in range(num_layers)
    ]
    kv_sharing_modes = list(tc.kv_sharing_modes)

    # Auto-detect E4B (42 layers -> core [12, 24], 16 heads, 2560 mtp) vs E2B (35 layers -> core [5, 15], 8 heads, 1536 mtp)
    core_end = num_layers - num_kv_shared
    core_span = 10 if num_layers == 35 else 12
    core_start = max(0, core_end - core_span)
    head_num_heads = 8 if int(tc.hidden_size) <= 1536 else 16
    mtp_sd = qmods.get("mtp_drafter", {})
    if "heads.0.gate_proj.weight" in mtp_sd:
        mtp_inter = int(mtp_sd["heads.0.gate_proj.weight"].shape[0])
    else:
        mtp_inter = int(tc.hidden_size)
    mtp_steps = sum(1 for k in mtp_sd if k.endswith(".fusion_proj.weight")) or 3
    num_ponder = int(qmods["ponder_embeds"].shape[0]) if "ponder_embeds" in qmods else 4

    return {
        "format_version": 2,
        "quant_mode": quant_mode,
        "hidden_size": int(tc.hidden_size),
        "intermediate_size": int(tc.intermediate_size),
        "vocab_size": int(tc.vocab_size),
        "ple_hidden_size": int(tc.hidden_size_per_layer_input),
        "ple_vocab_size": int(tc.vocab_size_per_layer_input),
        "num_layers": num_layers,
        "sliding_window": int(tc.sliding_window),
        "num_attention_heads": int(tc.num_attention_heads),
        "num_key_value_heads": int(tc.num_key_value_heads),
        "num_kv_shared_layers": num_kv_shared,
        "use_double_wide_mlp": bool(tc.use_double_wide_mlp),
        "rms_norm_eps": float(tc.rms_norm_eps),
        "layer_types": list(tc.layer_types),
        "layer_head_dims": layer_head_dims,
        "layer_kv_heads": layer_kv_heads,
        "kv_sharing_modes": kv_sharing_modes,
        "rope_sliding_theta": float(
            tc.rope_parameters["sliding_attention"]["rope_theta"]
        ),
        "rope_full_theta": float(tc.rope_parameters["full_attention"]["rope_theta"]),
        "rope_full_partial_rotary_factor": float(
            tc.rope_parameters["full_attention"]["partial_rotary_factor"]
        ),
        "special_tokens": {
            "bos_token_id": int(tc.bos_token_id),
            "pad_token_id": int(tc.pad_token_id),
            "eos_token_id": int(tc.eos_token_id),
            "boi_token_id": int(cfg.boi_token_id),
            "eoi_token_id": int(cfg.eoi_token_id),
            "image_token_id": int(cfg.image_token_id),
            "video_token_id": int(getattr(cfg, "video_token_id", 258884)),
            "boa_token_id": int(cfg.boa_token_id),
            "eoa_token_id": int(cfg.eoa_token_id),
            "audio_token_id": int(cfg.audio_token_id),
        },
        "vision_config": (
            {
                "hidden_size": int(vc.hidden_size),
                "intermediate_size": int(vc.intermediate_size),
                "num_layers": int(vc.num_hidden_layers),
                "num_attention_heads": int(vc.num_attention_heads),
                "head_dim": int(vc.head_dim),
                "patch_size": int(vc.patch_size),
                "pooling_kernel_size": int(vc.pooling_kernel_size),
                "position_embedding_size": int(vc.position_embedding_size),
                "rope_theta": float(vc.rope_parameters["rope_theta"]),
                "rms_norm_eps": float(vc.rms_norm_eps),
                "use_clipped_linears": bool(vc.use_clipped_linears),
                "standardize": bool(vc.standardize),
            }
            if vc is not None
            else None
        ),
        "audio_config": (
            {
                "hidden_size": int(ac.hidden_size),
                "num_layers": int(ac.num_hidden_layers),
                "num_attention_heads": int(ac.num_attention_heads),
                "subsampling_conv_channels": list(ac.subsampling_conv_channels),
                "conv_kernel_size": int(ac.conv_kernel_size),
                "residual_weight": float(ac.residual_weight),
                "attention_chunk_size": int(ac.attention_chunk_size),
                "attention_context_left": int(ac.attention_context_left),
                "attention_context_right": int(ac.attention_context_right),
                "attention_logit_cap": float(ac.attention_logit_cap),
                "rms_norm_eps": float(ac.rms_norm_eps),
                "output_proj_dims": int(ac.output_proj_dims),
                "use_clipped_linears": bool(ac.use_clipped_linears),
            }
            if ac is not None
            else None
        ),
        "num_ponder_tokens": num_ponder,
        "head_layers_evidence": 2,
        "head_layers_cross_field": 2,
        "head_num_heads": head_num_heads,
        "head_dtype": head_dtype,
        "tokenizer_offset": 0,
        "tokenizer_byte_len": 0,
        "quartz": {
            "is_prope_permuted": is_prope_permuted,
            "block_size": 64,
            "default_top_k_blocks": 16,
            "loop_core_range": [core_start, core_end],
            "max_loops": 3,
            "mtp_num_steps": mtp_steps,
            "mtp_intermediate_size": mtp_inter,
            "lm_head_shard_filename": lm_shard_filename,
            "tie_word_embeddings": True,
            "eagle3": qmods.get("eagle3_config"),
            "decision_temperature": float(qmods.get("decision_temperature", 1.0)),
        },
        "tensors": [],
    }


def export_one(
    merged_dir: Path,
    out_path: Path,
    quant_mode: str,
    head_dtype: str = "fp16",
    permute_prope: bool = False,
) -> tuple[Path, Path]:
    bb = Gemma4Model.from_pretrained(
        str(merged_dir / "backbone"), dtype=torch.bfloat16, local_files_only=True
    )
    bb.eval()
    qmods = torch.load(
        merged_dir / "quartz_modules.pt", map_location="cpu", weights_only=False
    )
    lm_sd = torch.load(
        merged_dir / "lm_head.pt", map_location="cpu", weights_only=False
    )

    shard_name = out_path.name.replace(".safetensors", ".lm_head.qshard")
    shard_path = out_path.parent / shard_name
    base_qm = "q4_0" if quant_mode in ("q3_0_mix", "nvfp4") else quant_mode
    export_lm_head_qshard(lm_sd["lm_head.weight"], shard_path, quant_mode=base_qm)

    entries_data: list[tuple[str, str, list[int], bytes]] = []

    def add_tensor(name: str, tensor: torch.Tensor, target_dtype: str) -> None:
        t_cpu = tensor.detach().cpu().contiguous()
        shape = list(t_cpu.shape)
        if target_dtype == "fp32":
            raw = t_cpu.float().numpy().astype("<f4").tobytes()
            entries_data.append((name, "fp32", shape, raw))
        elif target_dtype == "fp16":
            raw = t_cpu.half().numpy().astype("<f2").tobytes()
            entries_data.append((name, "fp16", shape, raw))
        elif target_dtype == "int8":
            q_b, s_b, sh = quantize_int8_per_row(t_cpu)
            entries_data.append((name, "int8", sh, q_b))
            scale_shape = sh[:-1] if len(sh) > 1 else [1]
            entries_data.append((f"{name}.__scale", "fp32", scale_shape, s_b))
        elif target_dtype == "q4_0":
            q_b, sh = quantize_q4_0(t_cpu)
            entries_data.append((name, "q4_0", sh, q_b))
        elif target_dtype == "q3_0":
            q_b, sh = quantize_q3_0(t_cpu)
            entries_data.append((name, "q3_0", sh, q_b))
        elif target_dtype == "nvfp4":
            q_b, sh = quantize_nvfp4(t_cpu)
            entries_data.append((name, "nvfp4", sh, q_b))
        else:
            raise ValueError(f"Unsupported dtype: {target_dtype}")

    bb_sd = {
        f"backbone.{k}": v
        for k, v in bb.state_dict().items()
        if "lm_head" not in k and "inv_freq" not in k
    }
    if permute_prope:
        globals_idx = [
            i
            for i, lt in enumerate(bb.config.text_config.layer_types)
            if lt == "full_attention"
        ]
        bb_sd = permute_global_layer_weights_for_prope(
            bb_sd, globals_idx, head_dim=512, partial_rotary_factor=0.25
        )

    for full_name, tensor in bb_sd.items():
        short = full_name[len("backbone.") :]
        is_enc = short.startswith(
            ("vision_tower.", "audio_tower.", "embed_vision.", "embed_audio.")
        )
        if short == "language_model.embed_tokens_per_layer.weight":
            add_tensor(full_name, tensor, "int8")
        elif short == "language_model.embed_tokens.weight":
            add_tensor(full_name, tensor, "int8")
        elif tensor.ndim == 2 and short.endswith(".weight") and ("norm" not in short):
            if short.startswith("language_model.layers."):
                if quant_mode == "q3_0_mix" and ".mlp." in short:
                    add_tensor(full_name, tensor, "q3_0")
                elif (
                    quant_mode == "nvfp4"
                    and tensor.shape[0] % 16 == 0
                    and tensor.shape[1] % 64 == 0
                ):
                    add_tensor(full_name, tensor, "nvfp4")
                else:
                    add_tensor(full_name, tensor, base_qm)
            elif is_enc:
                add_tensor(full_name, tensor, "int8")
            else:
                add_tensor(full_name, tensor, "fp16")
        else:
            add_tensor(full_name, tensor, "fp32")

    # System-1 Head + Poolers + [PONDER] (Invariant #4: STRICTLY FP16/FP32!)
    add_tensor("ponder_embeds", qmods["ponder_embeds"], head_dtype)
    for pfx in ("question_pooler", "option_pooler", "schema_head"):
        for k, v in qmods[pfx].items():
            dt = "fp32" if (v.ndim == 1 or head_dtype == "fp32") else "fp16"
            add_tensor(f"{pfx}.{k}", v, dt)

    # Stage 1 Global BlockCompressors & query_gates
    for li_str, gsd in qmods["quartz_global_attns"].items():
        if gsd.get("compressor") is not None:
            for k, v in gsd["compressor"].items():
                add_tensor(f"quartz.global.{li_str}.compressor.{k}", v, "fp32")
        for k, v in gsd["query_gate"].items():
            add_tensor(f"quartz.global.{li_str}.query_gate.{k}", v, "fp32")
        add_tensor(f"quartz.global.{li_str}.gate_scale", gsd["gate_scale"], "fp32")

    # Stage 2 Looped Core (`looped_core.beta`, `looped_core.loop_gate.weight/bias`)
    for k, v in qmods["looped_core"].items():
        add_tensor(f"looped_core.{k}", v, "fp32")

    # Stage 3 System-2 MTP Drafter (`mtp.heads.{0..2}.*`)
    for k, v in qmods["mtp_drafter"].items():
        if v.ndim == 2 and k.endswith(".weight"):
            add_tensor(f"mtp.{k}", v, base_qm)
        else:
            add_tensor(f"mtp.{k}", v, "fp32")

    # V3 EAGLE-3 Recurrent Attention + 3-Layer Feature Fusion Drafter (`eagle3.*`)
    if "eagle3_drafter" in qmods and qmods["eagle3_drafter"]:
        for k, v in qmods["eagle3_drafter"].items():
            if v.ndim == 2 and k.endswith(".weight"):
                add_tensor(f"eagle3.{k}", v, base_qm)
            else:
                add_tensor(f"eagle3.{k}", v, "fp32")

    tok_path = merged_dir / "processor" / "tokenizer.json"
    tok_bytes = tok_path.read_bytes() if tok_path.exists() else b""
    manifest = build_manifest(
        bb.config, qmods, quant_mode, head_dtype, shard_name, permute_prope
    )

    tier_order = {"fp32": 0, "fp16": 1, "int8": 2, "q4_0": 3, "q3_0": 4, "nvfp4": 5}
    ordered = sorted(
        entries_data, key=lambda x: (tier_order[x[1]], 0 if len(x[2]) >= 2 else 1, x[0])
    )
    st_dtype_map = {
        "fp32": "F32",
        "fp16": "F16",
        "int8": "I8",
        "q4_0": "U8",
        "q3_0": "U8",
        "nvfp4": "U8",
    }
    q4_shapes: dict[str, list[int]] = {}
    q3_shapes: dict[str, list[int]] = {}
    nvfp4_shapes: dict[str, list[int]] = {}
    header: dict[str, Any] = {}
    cursor = 0
    raw_chunks: list[bytes] = []

    for name, dt, shape, raw in ordered:
        st_dt = st_dtype_map[dt]
        if dt in ("q4_0", "q3_0"):
            if dt == "q4_0":
                q4_shapes[name] = shape
            else:
                q3_shapes[name] = shape
            rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            row_bytes = len(raw) // max(rows, 1)
            st_shape = [rows, row_bytes] if len(shape) > 1 else [len(raw)]
        elif dt == "nvfp4":
            nvfp4_shapes[name] = shape
            st_shape = [len(raw)]
        else:
            st_shape = shape
        start = cursor
        end = cursor + len(raw)
        header[name] = {"dtype": st_dt, "shape": st_shape, "data_offsets": [start, end]}
        raw_chunks.append(raw)
        cursor = end

    if tok_bytes:
        start = cursor
        end = cursor + len(tok_bytes)
        header["__quartz.tokenizer_json"] = {
            "dtype": "U8",
            "shape": [len(tok_bytes)],
            "data_offsets": [start, end],
        }
        raw_chunks.append(tok_bytes)

    header["__metadata__"] = {
        "format": "pt",
        "quartz_format": "2",
        "quartz_manifest": json.dumps(manifest, separators=(",", ":")),
        "quartz_q4_shapes": json.dumps(q4_shapes, separators=(",", ":")),
        "quartz_q3_shapes": json.dumps(q3_shapes, separators=(",", ":")),
        "quartz_nvfp4_shapes": json.dumps(nvfp4_shapes, separators=(",", ":")),
    }

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(header_bytes)) % ALIGN
    if rem != 0:
        header_bytes += b" " * (ALIGN - rem)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in raw_chunks:
            f.write(chunk)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Exported {out_path} [safetensors {quant_mode}] ({size_mb:.1f} MiB, {len(ordered)} tensors, prope_perm={permute_prope})"
    )
    return out_path, shard_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export quartz-4b-v1 or quartz-2b-v1 to .safetensors + .lm_head.qshard"
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=QUARTZ_ROOT / "checkpoints" / "quartz_4b_v1" / "merged",
    )
    parser.add_argument("--out-dir", type=Path, default=QUARTZ_ROOT / "artifacts")
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Output filename prefix (auto-detected if omitted)",
    )
    parser.add_argument("--quants", nargs="+", default=["int8", "q4_0"])
    parser.add_argument("--permute-prope", action="store_true")
    args = parser.parse_args()

    prefix = args.prefix
    if prefix is None:
        s = str(args.merged_dir)
        prefix = "quartz-2b-v1" if "2b" in s.lower() else "quartz-4b-v1"

    for qm in args.quants:
        out_st = args.out_dir / f"{prefix}-{qm}.safetensors"
        export_one(
            args.merged_dir,
            out_st,
            quant_mode=qm,
            head_dtype="fp16",
            permute_prope=args.permute_prope,
        )


if __name__ == "__main__":
    main()
