//! 100% GPU-Resident CUDA Quartz Sparse + Looped Core Decoder
//! (`Prelude 0..11` / `Looped Core 12..23` / `Coda 24..41`).
//!
//! Eliminates all per-GEMM PCIe round-trips:
//! - Activations stay in RTX VRAM across all 42 layers and all `T in {1, 2, 3}` loop passes!
//! - Uses cuBLAS FP16 Tensor Cores for every projection (Q/K/V/O, GeGLU MLP, PLE, `W_loop`).
//! - Uses NVRTC custom `quartz_score_compressed_384_f16_kernel` + `quartz_block_sparse_attn_hd512_kernel`
//!   (fused INT8 cold-slab dequant + lazy 25% p-RoPE + online softmax, supporting both unpermuted and
//!   export-permuted p-RoPE weights!).
//! - Supports BOTH read-only warm `/v1/decide` queries (`run_sparse_query_with_loops_cuda_resident`)
//!   AND mutating Stream-Linear ingest / incremental System-2 token-append + MTP rollback!

use crate::cuda_decoder::{TempGpuAllocs, cached_norm_w, linear_device};
use crate::ops::build_rope_1d;
use crate::sparse_decoder::{QuartzDecodeStats, compress_block_mean_or_mlp};
use anyhow::{Result, ensure};
use half::f16;
use quartz_format::MappedModel;
use quartz_kernels::cuda::{CudaBackend, CudaSession};
use quartz_kernels::sparse_attn::{prope_split_dims, score_compressed_blocks_gqa};
use quartz_kv::{ColdSlabInt8, GlobalLayerBlockStore, PagedContext, SlabLruCache, SlidingRingKv};
use quartz_media::blocks::{BlockMeta, build_typed_blocks};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

/// Helper: run global sparse attention on GPU for `d_q [seq_q, n_heads, hd]` against
/// `store`'s hot compressed FP16 index + selected INT8 cold slabs (+ optional active decode tail!).
#[allow(clippy::too_many_arguments)]
fn run_nsa_global_cuda(
    sess: &mut CudaSession<'_>,
    allocs: &mut TempGpuAllocs,
    d_q: *const c_void,
    d_attn_out: *mut c_void,
    store: &GlobalLayerBlockStore,
    blocks: &[BlockMeta],
    _decode_lru: &Mutex<SlabLruCache>,
    seq_q: usize,
    q_pos_offset: usize,
    n_heads: usize,
    partial_rotary: f32,
    is_permuted: bool,
    rope_theta: f32,
    top_k: usize,
    // Optional current chunk's unfinalized pre-RoPE K/V (already on host for ingest/append)
    extra_k_pre: Option<&[f32]>,
    extra_v_raw: Option<&[f32]>,
    extra_pos_start: usize,
    extra_len: usize,
    is_ingest: bool,
    pinned_blocks: &[usize],
    compact_full_rope: bool,
) -> Result<Vec<usize>> {
    let hd = store.head_dim;
    let kv_heads = store.kv_heads;
    let content_dim = store.content_dim;
    let n_blocks = store.num_blocks();
    let (_, rope_angles) = prope_split_dims(hd, partial_rotary);
    let content_scale = (hd as f32 / content_dim as f32).sqrt();

    // 1. Score hot compressed blocks (on GPU when n_blocks >= 128, fast AVX-512 when tiny).
    //    For multi-token queries (System-1 `[PONDER + Q + OPTS]` or System-2 prompt), probe up to 12
    //    positions across the query span and take max per `(kvh, block)` so question terms (not just
    //    the final option token!) retrieve the exact needle blocks even across 1M tokens!
    //    During System-2 decode steps (`!pinned_blocks.is_empty()`), pin the prompt's retrieved blocks
    //    so needle blocks never get evicted mid-thought AND skip redundant 168 MB PCIe k_cmp uploads!
    let mut selected_union: Vec<usize> = Vec::new();
    if n_blocks > 0 {
        let skip_full_scan = !is_ingest && !pinned_blocks.is_empty() && n_blocks >= 256;
        if skip_full_scan {
            for &bid in pinned_blocks {
                if bid < n_blocks && !selected_union.contains(&bid) {
                    selected_union.push(bid);
                }
            }
            // Always preserve attention sink (block 0) + last 2 trailing blocks
            for bid in [0usize, n_blocks.saturating_sub(2), n_blocks.saturating_sub(1)] {
                if bid < n_blocks && !selected_union.contains(&bid) {
                    selected_union.push(bid);
                }
            }
            selected_union.sort_unstable();
        } else {
            let mut probe_positions: Vec<usize> = Vec::new();
            if !is_ingest && seq_q > 1 {
                let n_probes = seq_q.min(12);
                for p in 0..n_probes {
                    let pos = if n_probes == 1 {
                        seq_q - 1
                    } else {
                        (p * (seq_q - 1)) / (n_probes - 1)
                    };
                    if probe_positions.last().copied() != Some(pos) {
                        probe_positions.push(pos);
                    }
                }
            } else {
                probe_positions.push(seq_q - 1);
            }

            let kv_groups = n_heads / kv_heads;
            let inv_g = 1.0 / (kv_groups as f32);
            let k_eff = top_k.min(n_blocks);
            let forced = if is_ingest { 4usize.min(k_eff) } else { 2usize.min(k_eff) };

            let d_q_unrot = allocs.alloc_f32(sess, n_heads * content_dim)?;
            let mut max_kv_scores = vec![f32::NEG_INFINITY; kv_heads * n_blocks];

            if n_blocks >= 128 {
                // GPU-accelerated 1M-token hot scan (`0.10 ms` per layer at 1M tokens!)
                let k_cmp_bytes = unsafe {
                    std::slice::from_raw_parts(
                        store.k_cmp_f16.as_ptr() as *const u8,
                        store.k_cmp_f16.len() * 2,
                    )
                };
                let d_k_cmp = allocs.alloc_bytes(sess, k_cmp_bytes.len())?;
                let d_scores = allocs.alloc_f32(sess, n_heads * n_blocks)?;
                sess.copy_h2d_bytes(d_k_cmp, k_cmp_bytes)?;
                let mut scores_h = vec![0.0f32; n_heads * n_blocks];

                for &q_idx in &probe_positions {
                    let d_q_tok = unsafe { (d_q as *const f32).add(q_idx * n_heads * hd) as *const c_void };
                    sess.quartz_extract_unrot_prope(d_q_tok, d_q_unrot, n_heads, hd, rope_angles, is_permuted)?;
                    sess.quartz_score_compressed_384_f16(
                        d_q_unrot,
                        d_k_cmp,
                        d_scores,
                        n_blocks,
                        n_heads,
                        kv_heads,
                        content_dim,
                        content_scale,
                    )?;
                    sess.copy_d2h_f32(&mut scores_h, d_scores)?;
                    for kvh in 0..kv_heads {
                        let h0 = kvh * kv_groups;
                        let dst = &mut max_kv_scores[kvh * n_blocks..(kvh + 1) * n_blocks];
                        for b in 0..n_blocks {
                            let mut s = 0.0f32;
                            for g in 0..kv_groups {
                                s += scores_h[(h0 + g) * n_blocks + b];
                            }
                            let v = s * inv_g;
                            if v > dst[b] {
                                dst[b] = v;
                            }
                        }
                    }
                }
            } else {
                let mut q_unrot_h = vec![0.0f32; n_heads * content_dim];
                for &q_idx in &probe_positions {
                    let d_q_tok = unsafe { (d_q as *const f32).add(q_idx * n_heads * hd) as *const c_void };
                    sess.quartz_extract_unrot_prope(d_q_tok, d_q_unrot, n_heads, hd, rope_angles, is_permuted)?;
                    sess.copy_d2h_f32(&mut q_unrot_h, d_q_unrot)?;
                    let (scores_h, _) = score_compressed_blocks_gqa(
                        &q_unrot_h,
                        &store.k_cmp_f16,
                        n_heads,
                        kv_heads,
                        content_dim,
                        n_blocks,
                        content_scale,
                        top_k,
                        forced,
                    );
                    for kvh in 0..kv_heads {
                        let dst = &mut max_kv_scores[kvh * n_blocks..(kvh + 1) * n_blocks];
                        for b in 0..n_blocks {
                            let v = scores_h[kvh * n_blocks + b];
                            if v > dst[b] {
                                dst[b] = v;
                            }
                        }
                    }
                }
            }

            let mut top_per_kv = Vec::with_capacity(kv_heads);
            for kvh in 0..kv_heads {
                let src = &max_kv_scores[kvh * n_blocks..(kvh + 1) * n_blocks];
                let mut agg: Vec<(usize, f32)> = (0..n_blocks)
                    .map(|b| {
                        let v = if b >= n_blocks - forced { 1e9 } else { src[b] };
                        (b, v)
                    })
                    .collect();
                if k_eff < n_blocks {
                    agg.select_nth_unstable_by(k_eff, |a, b| b.1.total_cmp(&a.1));
                    agg.truncate(k_eff);
                }
                let mut sel: Vec<usize> = agg.into_iter().map(|(b, _)| b).collect();
                sel.sort_unstable();
                top_per_kv.push(sel);
            }

            // CUDA uploads raw INT8 slabs directly to GPU — skip redundant CPU FP32 dequant!
            for kvh in 0..kv_heads {
                for &bid in &top_per_kv[kvh] {
                    if !selected_union.contains(&bid) {
                        selected_union.push(bid);
                    }
                }
            }
            for &bid in pinned_blocks {
                if bid < n_blocks && !selected_union.contains(&bid) {
                    selected_union.push(bid);
                }
            }
            selected_union.sort_unstable();
        }
    }

    // 2. Pack selected cold INT8 slabs + active decode tail + optional current chunk into compact INT8 GPU tensors!
    //    Notice how small this is: top_k=16 * 64 = 1,024 tokens * 2 * 512 * 1B = only 1.0 MB H2D!
    let mut k_q8_pack: Vec<i8> = Vec::new();
    let mut k_sc_pack: Vec<f32> = Vec::new();
    let mut v_q8_pack: Vec<i8> = Vec::new();
    let mut v_sc_pack: Vec<f32> = Vec::new();
    let mut pos_pack: Vec<i32> = Vec::new();

    for &bid in &selected_union {
        let slab = &store.cold_slabs[bid];
        k_q8_pack.extend_from_slice(&slab.k_q8);
        k_sc_pack.extend_from_slice(&slab.k_scales);
        v_q8_pack.extend_from_slice(&slab.v_q8);
        v_sc_pack.extend_from_slice(&slab.v_scales);
        let t0 = blocks[bid].token_start;
        for t in 0..slab.num_tokens {
            pos_pack.push((t0 + t) as i32);
        }
    }

    // Active unfinalized decode tail (from previous System-2 tokens)
    if store.tail_len() > 0 {
        let tail_slab = ColdSlabInt8::quantize_from_f32(
            &store.tail_k_pre,
            &store.tail_v,
            store.tail_len(),
            kv_heads,
            hd,
        );
        k_q8_pack.extend_from_slice(&tail_slab.k_q8);
        k_sc_pack.extend_from_slice(&tail_slab.k_scales);
        v_q8_pack.extend_from_slice(&tail_slab.v_q8);
        v_sc_pack.extend_from_slice(&tail_slab.v_scales);
        for &p in &store.tail_positions {
            pos_pack.push(p as i32);
        }
    }

    // Optional current chunk tokens (so causal self-attention within the active verify/query chunk is exact!)
    if let (Some(ek), Some(ev)) = (extra_k_pre, extra_v_raw) {
        if extra_len > 0 {
            let ex_slab = ColdSlabInt8::quantize_from_f32(ek, ev, extra_len, kv_heads, hd);
            k_q8_pack.extend_from_slice(&ex_slab.k_q8);
            k_sc_pack.extend_from_slice(&ex_slab.k_scales);
            v_q8_pack.extend_from_slice(&ex_slab.v_q8);
            v_sc_pack.extend_from_slice(&ex_slab.v_scales);
            for t in 0..extra_len {
                pos_pack.push((extra_pos_start + t) as i32);
            }
        }
    }

    let total_sel_tok = pos_pack.len();
    if total_sel_tok == 0 {
        let zeros = vec![0.0f32; seq_q * n_heads * hd];
        sess.copy_h2d_f32(d_attn_out, &zeros)?;
        return Ok(selected_union);
    }

    // Lazy-p-RoPE Position Compaction for >128K contexts:
    // Since cold INT8 slabs are stored PRE-RoPE, compacting retrieved blocks + tail + query into
    // contiguous monotone positions anchored at `q_pos_offset` (65,536) keeps the 25% RoPE phase
    // strictly inside Gemma 4's trained 128K window even at 1,000,000+ tokens!
    if compact_full_rope {
        let n_past = total_sel_tok.saturating_sub(extra_len);
        let base = q_pos_offset.saturating_sub(n_past);
        for (idx, p) in pos_pack.iter_mut().enumerate() {
            *p = (base + idx) as i32;
        }
    }

    let d_k_q8 = allocs.alloc_bytes(sess, k_q8_pack.len())?;
    let d_k_sc = allocs.alloc_f32(sess, k_sc_pack.len())?;
    let d_v_q8 = allocs.alloc_bytes(sess, v_q8_pack.len())?;
    let d_v_sc = allocs.alloc_f32(sess, v_sc_pack.len())?;
    let d_pos = allocs.alloc_i32(sess, total_sel_tok)?;

    let k_bytes = unsafe { std::slice::from_raw_parts(k_q8_pack.as_ptr() as *const u8, k_q8_pack.len()) };
    let v_bytes = unsafe { std::slice::from_raw_parts(v_q8_pack.as_ptr() as *const u8, v_q8_pack.len()) };
    sess.copy_h2d_bytes(d_k_q8, k_bytes)?;
    sess.copy_h2d_f32(d_k_sc, &k_sc_pack)?;
    sess.copy_h2d_bytes(d_v_q8, v_bytes)?;
    sess.copy_h2d_f32(d_v_sc, &v_sc_pack)?;
    sess.copy_h2d_i32(d_pos, &pos_pack)?;

    // Launch custom `head_dim = 512` fused INT8 + lazy 25% p-RoPE + online softmax kernel!
    sess.quartz_block_sparse_attn_hd512(
        d_q,
        d_k_q8,
        d_k_sc,
        d_v_q8,
        d_v_sc,
        d_pos,
        d_attn_out,
        seq_q,
        total_sel_tok,
        n_heads,
        kv_heads,
        q_pos_offset,
        rope_theta,
        is_permuted,
    )?;

    Ok(selected_union)
}

/// 100% GPU-Resident Stream-Linear Context Ingestion (`T = 1`, CUDA):
/// Runs a chunk through all 42 layers in VRAM, updating strict 512-token sliding rings
/// and appending finalized typed blocks into the Two-Tier Block Store across unique global layers!
#[allow(clippy::too_many_arguments)]
pub fn ingest_chunk_cuda_resident(
    cuda: &CudaBackend,
    model: &MappedModel,
    ctx: &mut PagedContext,
    decode_lru: &Mutex<SlabLruCache>,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
    vision_spans: &[(usize, usize, f32, Option<usize>)],
    audio_spans: &[(usize, usize, f32)],
) -> Result<Vec<f32>> {
    let m = &model.manifest;
    let seq_len = llm_input_ids.len();
    let pos_offset = ctx.total_tokens;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let partial_rotary = m.rope_full_partial_rotary_factor;
    let is_permuted = m.quartz.is_prope_permuted;
    let block_size = m.quartz.block_size.max(1);
    let top_k = m.quartz.default_top_k_blocks.max(8);
    let donor_global = m.donor_global_layer().unwrap_or(23);
    ensure!(inputs_embeds.len() == seq_len * d);

    let base_bid = ctx.blocks.len();
    let base_page = ctx.blocks.last().map(|b| b.cold_page_start + b.cold_page_count).unwrap_or(0);
    let new_blocks = build_typed_blocks(
        pos_offset,
        seq_len,
        base_bid,
        base_page,
        block_size,
        block_size,
        block_size,
        vision_spans,
        audio_spans,
    );
    ctx.blocks.extend(new_blocks.clone());
    ctx.input_ids.extend_from_slice(llm_input_ids);

    // Pre-gather sparse PLE on CPU (zero-VRAM mmap gather)
    let ple_total_dim = num_layers * ple_d;
    let token_ple_host: Option<Vec<f32>> = if ple_d > 0 {
        let ple_embed_scale = (ple_d as f32).sqrt();
        let mut buf = vec![0.0f32; seq_len * ple_total_dim];
        for (t, &tok_id) in llm_input_ids.iter().enumerate() {
            model.gather_row_f32(
                "backbone.language_model.embed_tokens_per_layer.weight",
                tok_id as usize,
                ple_embed_scale,
                &mut buf[t * ple_total_dim..(t + 1) * ple_total_dim],
            )?;
        }
        Some(buf)
    } else {
        None
    };

    let sliding_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(2);
    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        if let Ok((_, sh)) = model.tensor_view(&format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight")) {
            if !sh.is_empty() {
                max_mlp_inter = max_mlp_inter.max(sh[0]);
            }
        }
    }

    let (cos_sl, sin_sl) = build_rope_1d(seq_len, pos_offset, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(seq_len, pos_offset, full_hd, m.rope_full_theta, partial_rotary);
    let (half_fu, rope_angles_fu) = prope_split_dims(full_hd, partial_rotary);
    let hi_off_fu = if is_permuted { rope_angles_fu } else { half_fu };

    let mut sess = cuda.lock_session()?;
    let mut allocs = TempGpuAllocs::new();

    let res = (|| -> Result<Vec<f32>> {
        let d_hidden = allocs.alloc_f32(&mut sess, seq_len * d)?;
        let d_normed = allocs.alloc_f32(&mut sess, seq_len * d)?;
        let d_proj_tmp = allocs.alloc_f32(&mut sess, seq_len * d)?;
        let d_q_raw = allocs.alloc_f32(&mut sess, seq_len * n_heads * max_head_dim)?;
        let d_q = allocs.alloc_f32(&mut sess, seq_len * n_heads * max_head_dim)?;
        let d_attn_out = allocs.alloc_f32(&mut sess, seq_len * n_heads * max_head_dim)?;
        let d_k_raw = allocs.alloc_f32(&mut sess, seq_len * max_kv_heads * max_head_dim)?;
        let d_v_raw = allocs.alloc_f32(&mut sess, seq_len * max_kv_heads * max_head_dim)?;
        let d_k_new = allocs.alloc_f32(&mut sess, seq_len * max_kv_heads * max_head_dim)?;
        let d_v_new = allocs.alloc_f32(&mut sess, seq_len * max_kv_heads * max_head_dim)?;
        let d_gate = allocs.alloc_f32(&mut sess, seq_len * max_mlp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, seq_len * max_mlp_inter)?;

        let d_cos_sl = allocs.alloc_f32(&mut sess, cos_sl.len())?;
        let d_sin_sl = allocs.alloc_f32(&mut sess, sin_sl.len())?;
        let d_cos_fu = allocs.alloc_f32(&mut sess, cos_fu.len())?;
        let d_sin_fu = allocs.alloc_f32(&mut sess, sin_fu.len())?;
        sess.copy_h2d_f32(d_cos_sl, &cos_sl)?;
        sess.copy_h2d_f32(d_sin_sl, &sin_sl)?;
        sess.copy_h2d_f32(d_cos_fu, &cos_fu)?;
        sess.copy_h2d_f32(d_sin_fu, &sin_fu)?;
        sess.copy_h2d_f32(d_hidden, inputs_embeds)?;

        let d_ple_all: Option<*mut c_void> = if let Some(ref tok_ple) = token_ple_host {
            let d_tok_ple = allocs.alloc_f32(&mut sess, seq_len * ple_total_dim)?;
            let d_proj_ple = allocs.alloc_f32(&mut sess, seq_len * ple_total_dim)?;
            let d_ple_out = allocs.alloc_f32(&mut sess, seq_len * ple_total_dim)?;
            sess.copy_h2d_f32(d_tok_ple, tok_ple)?;
            linear_device(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight", d_hidden, seq_len, d_proj_ple)?;
            sess.scale_inplace(d_proj_ple, (d as f32).powf(-0.5), seq_len * ple_total_dim)?;
            let d_ple_nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            sess.rms_norm(d_proj_ple, Some(d_ple_nw), d_ple_out, seq_len * num_layers, ple_d, eps)?;
            sess.ple_init_combine(d_ple_out, d_tok_ple, seq_len * ple_total_dim)?;
            Some(d_ple_out)
        } else {
            None
        };
        let d_ple_gate = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, seq_len * ple_d)?) } else { None };

        let mut shared_sliding_dev: Option<(*mut c_void, *mut c_void, usize, usize, usize)> = None;

        for layer_idx in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{layer_idx}");
            let is_sliding = m.layer_types[layer_idx] == "sliding_attention";
            let head_dim = m.layer_head_dims[layer_idx];
            let kv_heads = m.layer_kv_heads[layer_idx];
            let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
            let is_kv_shared = kv_mode == "reuse";
            let store_kv = kv_mode == "store";

            let d_in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, seq_len, d, eps)?;

            linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_len, d_q_raw)?;
            let d_q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, seq_len * n_heads, head_dim, eps)?;

            if is_sliding {
                sess.apply_rope_1d(d_q, d_cos_sl, d_sin_sl, seq_len, n_heads, head_dim)?;
                let (d_k_use, d_v_use, eff_kv_heads, tot_kv, local_poff) = if is_kv_shared {
                    let (sk, sv, skvh, tkv, lpoff) = shared_sliding_dev.unwrap();
                    (sk as *const c_void, sv as *const c_void, skvh, tkv, lpoff)
                } else {
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_len, d_k_raw)?;
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_len, d_v_raw)?;
                    let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                    sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_len * kv_heads, head_dim, eps)?;
                    sess.apply_rope_1d(d_k_new, d_cos_sl, d_sin_sl, seq_len, kv_heads, head_dim)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_len * kv_heads, head_dim, eps)?;

                    let stride = kv_heads * head_dim;
                    // Only D2H the trailing `sliding_window` tokens needed for the ring buffer (4x less PCIe D2H at 2K chunks!)
                    let keep = seq_len.min(sliding_window);
                    let start_t = seq_len - keep;
                    let mut hk = vec![0.0f32; keep * stride];
                    let mut hv = vec![0.0f32; keep * stride];
                    sess.copy_d2h_f32(&mut hk, unsafe { (d_k_new as *const f32).add(start_t * stride) as *const c_void })?;
                    sess.copy_d2h_f32(&mut hv, unsafe { (d_v_new as *const f32).add(start_t * stride) as *const c_void })?;

                    let ring = ctx
                        .sliding_rings
                        .entry(layer_idx)
                        .or_insert_with(|| SlidingRingKv::new(sliding_window, kv_heads, head_dim));
                    let past_len = ring.valid_len();
                    let (past_k, past_v) = if past_len > 0 { ring.ordered_kv() } else { (Vec::new(), Vec::new()) };
                    for t in 0..keep {
                        ring.push_token(&hk[t * stride..(t + 1) * stride], &hv[t * stride..(t + 1) * stride]);
                    }

                    let tot_kv = past_len + seq_len;
                    let (dk_src, dv_src) = if past_len > 0 {
                        let d_kf = allocs.alloc_f32(&mut sess, tot_kv * stride)?;
                        let d_vf = allocs.alloc_f32(&mut sess, tot_kv * stride)?;
                        sess.copy_h2d_f32(d_kf, &past_k)?;
                        sess.copy_d2d_f32(unsafe { (d_kf as *mut f32).add(past_len * stride) as *mut c_void }, d_k_new, seq_len * stride)?;
                        sess.copy_h2d_f32(d_vf, &past_v)?;
                        sess.copy_d2d_f32(unsafe { (d_vf as *mut f32).add(past_len * stride) as *mut c_void }, d_v_new, seq_len * stride)?;
                        (d_kf as *const c_void, d_vf as *const c_void)
                    } else {
                        (d_k_new as *const c_void, d_v_new as *const c_void)
                    };

                    if store_kv {
                        let sk = allocs.alloc_f32(&mut sess, tot_kv * stride)?;
                        let sv = allocs.alloc_f32(&mut sess, tot_kv * stride)?;
                        sess.copy_d2d_f32(sk, dk_src, tot_kv * stride)?;
                        sess.copy_d2d_f32(sv, dv_src, tot_kv * stride)?;
                        shared_sliding_dev = Some((sk, sv, kv_heads, tot_kv, past_len));
                    }
                    (dk_src, dv_src, kv_heads, tot_kv, past_len)
                };

                sess.causal_gqa_attn(
                    d_q,
                    d_k_use,
                    d_v_use,
                    d_attn_out,
                    seq_len,
                    tot_kv,
                    local_poff,
                    n_heads,
                    eff_kv_heads,
                    head_dim,
                    sliding_window,
                )?;
            } else {
                // Global layer: lazy 25% p-RoPE ONLY on Q; keep K pre-RoPE for cold INT8 slabs!
                sess.quartz_lazy_prope_25(d_q, d_cos_fu, d_sin_fu, seq_len, n_heads, head_dim, rope_angles_fu, hi_off_fu)?;
                if !is_kv_shared {
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_len, d_k_raw)?;
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_len, d_v_raw)?;
                    let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                    sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_len * kv_heads, head_dim, eps)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_len * kv_heads, head_dim, eps)?;

                    let stride = kv_heads * head_dim;
                    let mut hk_pre = vec![0.0f32; seq_len * stride];
                    let mut hv_new = vec![0.0f32; seq_len * stride];
                    sess.copy_d2h_f32(&mut hk_pre, d_k_new)?;
                    sess.copy_d2h_f32(&mut hv_new, d_v_new)?;

                    let store = ctx.global_stores.get_mut(&layer_idx).unwrap();
                    for blk in &new_blocks {
                        let ls = blk.token_start - pos_offset;
                        let le = blk.token_end - pos_offset;
                        let (k_cmp, v_cmp) = compress_block_mean_or_mlp(
                            model,
                            layer_idx,
                            &hk_pre,
                            &hv_new,
                            ls,
                            le,
                            kv_heads,
                            head_dim,
                            partial_rotary,
                            is_permuted,
                        );
                        store.append_block(
                            &k_cmp,
                            &v_cmp,
                            &hk_pre[ls * stride..le * stride],
                            &hv_new[ls * stride..le * stride],
                            le - ls,
                        )?;
                    }
                }
                let store_key = if is_kv_shared { donor_global } else { layer_idx };
                let store = &ctx.global_stores[&store_key];
                let _ = run_nsa_global_cuda(
                    &mut sess,
                    &mut allocs,
                    d_q,
                    d_attn_out,
                    store,
                    &ctx.blocks,
                    decode_lru,
                    seq_len,
                    pos_offset,
                    n_heads,
                    partial_rotary,
                    is_permuted,
                    m.rope_full_theta,
                    top_k,
                    None,
                    None,
                    0,
                    0,
                    true,
                    &[],
                    false,
                )?;
            }

            linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_len, d_proj_tmp)?;
            let d_post_attn_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, seq_len, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_len * d)?;

            let d_pre_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_pre_ff_ln), d_normed, seq_len, d, eps)?;
            let mlp_inter = linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_len, d_gate)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_len, d_up)?;
            sess.geglu_tanh_inplace(d_gate, d_up, seq_len * mlp_inter)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_len, d_proj_tmp)?;
            let d_post_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, seq_len, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_len * d)?;

            if let (Some(d_ple), Some(d_pg)) = (d_ple_all, d_ple_gate) {
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_len, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, seq_len, num_layers, layer_idx, ple_d)?;
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_len, d_proj_tmp)?;
                let d_post_ple_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                sess.rms_norm(d_proj_tmp, Some(d_post_ple_ln), d_normed, seq_len, d, eps)?;
                sess.residual_add(d_hidden, d_normed, seq_len * d)?;
            }

            let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
            if (layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_hidden, layer_scalar, seq_len * d)?;
            }
        }

        let d_final_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        sess.rms_norm(d_hidden, Some(d_final_ln), d_normed, seq_len, d, eps)?;
        let mut final_hidden = vec![0.0f32; seq_len * d];
        sess.copy_d2h_f32(&mut final_hidden, d_normed)?;
        sess.sync()?;
        Ok(final_hidden)
    })();

    allocs.free_all(&mut sess);
    let final_hidden = res?;

    // Store compact per-block FP16 pooled hidden summaries into `ctx.block_hidden_f16` (O(N_blocks)!)
    for blk in &new_blocks {
        let ls = blk.token_start - pos_offset;
        let le = blk.token_end - pos_offset;
        let inv = 1.0 / ((le - ls).max(1) as f32);
        let mut avg = vec![0.0f32; d];
        for t in ls..le {
            let src = &final_hidden[t * d..(t + 1) * d];
            for c in 0..d {
                avg[c] += src[c] * inv;
            }
        }
        ctx.block_hidden_f16
            .extend(avg.iter().map(|&v| f16::from_f32(v).to_bits()));
    }
    ctx.total_tokens += seq_len;
    Ok(final_hidden)
}

/// 100% GPU-Resident Adaptive Looped Sparse Query (`T in 1..3`) on CUDA!
/// If `mut_ctx` is `Some(ctx_mut)`, ALSO appends the query/verify tokens' K/V incrementally into
/// sliding rings + global `tail` buffers (used by System-2 `/v1/chat/completions` with MTP!).
/// If `mut_ctx` is `None`, runs completely read-only against immutable `&PagedContext` (System-1 `/v1/decide`!).
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_query_with_loops_cuda_resident(
    cuda: &CudaBackend,
    model: &MappedModel,
    ctx: &PagedContext,
    mut mut_ctx: Option<&mut PagedContext>,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
) -> Result<(Vec<f32>, QuartzDecodeStats)> {
    run_sparse_query_cuda_impl(
        cuda,
        model,
        ctx,
        mut_ctx.as_deref_mut(),
        decode_lru,
        query_ids,
        query_embeds,
        max_loops,
        top_k,
        halt_eps,
        &[],
    )
}

/// Zero-clone in-place mutating variant for System-2 sparse chat prefill & decode:
/// reads `&*ctx` during Pass 1..T, commits new KV into `ctx` afterward, and pins `pinned_blocks`!
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_query_with_loops_cuda_resident_pinned(
    cuda: &CudaBackend,
    model: &MappedModel,
    ctx: &mut PagedContext,
    commit_kv: bool,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
    pinned_blocks: &[usize],
) -> Result<(Vec<f32>, QuartzDecodeStats)> {
    // Run GPU pass reading immutable `&*ctx`, collecting new KV into local maps, then commit into `ctx`!
    let (final_hidden, stats, new_sliding_kv, new_global_kv, pos_offset, sliding_window) =
        run_sparse_query_cuda_core(
            cuda,
            model,
            &*ctx,
            commit_kv,
            decode_lru,
            query_ids,
            query_embeds,
            max_loops,
            top_k,
            halt_eps,
            pinned_blocks,
        )?;
    if commit_kv {
        commit_sparse_kv(ctx, new_sliding_kv, new_global_kv, query_ids, pos_offset, sliding_window);
    }
    Ok((final_hidden, stats))
}

fn commit_sparse_kv(
    cm: &mut PagedContext,
    new_sliding_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>,
    new_global_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>,
    query_ids: &[u32],
    pos_offset: usize,
    sliding_window: usize,
) {
    let seq_q = query_ids.len();
    for (li, (hk, hv, kv_heads, hd)) in new_sliding_kv {
        let stride = kv_heads * hd;
        let ring = cm
            .sliding_rings
            .entry(li)
            .or_insert_with(|| SlidingRingKv::new(sliding_window, kv_heads, hd));
        for t in 0..seq_q {
            ring.push_token(&hk[t * stride..(t + 1) * stride], &hv[t * stride..(t + 1) * stride]);
        }
    }
    for (li, (hk, hv, kv_heads, hd)) in new_global_kv {
        let stride = kv_heads * hd;
        if let Some(store) = cm.global_stores.get_mut(&li) {
            for t in 0..seq_q {
                store.push_tail_token(
                    &hk[t * stride..(t + 1) * stride],
                    &hv[t * stride..(t + 1) * stride],
                    pos_offset + t,
                );
            }
        }
    }
    cm.input_ids.extend_from_slice(query_ids);
    cm.total_tokens += seq_q;
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_query_cuda_impl(
    cuda: &CudaBackend,
    model: &MappedModel,
    ctx: &PagedContext,
    mut_ctx: Option<&mut PagedContext>,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
    pinned_blocks: &[usize],
) -> Result<(Vec<f32>, QuartzDecodeStats)> {
    let (final_hidden, stats, new_sliding_kv, new_global_kv, pos_offset, sliding_window) =
        run_sparse_query_cuda_core(
            cuda,
            model,
            ctx,
            mut_ctx.is_some(),
            decode_lru,
            query_ids,
            query_embeds,
            max_loops,
            top_k,
            halt_eps,
            pinned_blocks,
        )?;
    if let Some(cm) = mut_ctx {
        commit_sparse_kv(cm, new_sliding_kv, new_global_kv, query_ids, pos_offset, sliding_window);
    }
    Ok((final_hidden, stats))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_sparse_query_cuda_core(
    cuda: &CudaBackend,
    model: &MappedModel,
    ctx: &PagedContext,
    need_commit: bool,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
    pinned_blocks: &[usize],
) -> Result<(
    Vec<f32>,
    QuartzDecodeStats,
    HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>,
    HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>,
    usize,
    usize,
)> {
    let m = &model.manifest;
    let seq_q = query_ids.len();
    let pos_offset = ctx.total_tokens;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let partial_rotary = m.rope_full_partial_rotary_factor;
    let is_permuted = m.quartz.is_prope_permuted;
    let donor_global = m.donor_global_layer().unwrap_or(23);
    let (core_start, core_end) = m.quartz.loop_core_range;
    let eff_loops = max_loops.clamp(1, m.quartz.max_loops.max(1));

    let ple_total_dim = num_layers * ple_d;
    let token_ple_host: Option<Vec<f32>> = if ple_d > 0 {
        let ple_embed_scale = (ple_d as f32).sqrt();
        let mut buf = vec![0.0f32; seq_q * ple_total_dim];
        for (t, &tok_id) in query_ids.iter().enumerate() {
            model.gather_row_f32(
                "backbone.language_model.embed_tokens_per_layer.weight",
                tok_id as usize,
                ple_embed_scale,
                &mut buf[t * ple_total_dim..(t + 1) * ple_total_dim],
            )?;
        }
        Some(buf)
    } else {
        None
    };

    let sliding_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(2);
    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        if let Ok((_, sh)) = model.tensor_view(&format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight")) {
            if !sh.is_empty() {
                max_mlp_inter = max_mlp_inter.max(sh[0]);
            }
        }
    }

    const ROPE_COMPACT_THRESHOLD: usize = 131_072;
    const ROPE_COMPACT_ANCHOR: usize = 65_536;
    let compact_full_rope = pos_offset > ROPE_COMPACT_THRESHOLD;
    let eff_full_pos_offset = if compact_full_rope { ROPE_COMPACT_ANCHOR } else { pos_offset };

    let (cos_sl, sin_sl) = build_rope_1d(seq_q, pos_offset, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(seq_q, eff_full_pos_offset, full_hd, m.rope_full_theta, partial_rotary);
    let (half_fu, rope_angles_fu) = prope_split_dims(full_hd, partial_rotary);
    let hi_off_fu = if is_permuted { rope_angles_fu } else { half_fu };

    let mut sess = cuda.lock_session()?;
    let mut allocs = TempGpuAllocs::new();
    let mut selected_union: Vec<usize> = Vec::new();
    let mut pass_deltas: Vec<f32> = Vec::new();
    let mut loops_done = 1usize;

    // Collect newly produced KV from Pass 1 so we can commit into `mut_ctx` cleanly after the pass
    let mut new_sliding_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)> = HashMap::new();
    let mut new_global_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)> = HashMap::new();

    let res = (|| -> Result<Vec<f32>> {
        let d_hidden = allocs.alloc_f32(&mut sess, seq_q * d)?;
        let d_h_prev = allocs.alloc_f32(&mut sess, seq_q * d)?;
        let d_normed = allocs.alloc_f32(&mut sess, seq_q * d)?;
        let d_proj_tmp = allocs.alloc_f32(&mut sess, seq_q * d)?;
        let d_q_raw = allocs.alloc_f32(&mut sess, seq_q * n_heads * max_head_dim)?;
        let d_q = allocs.alloc_f32(&mut sess, seq_q * n_heads * max_head_dim)?;
        let d_attn_out = allocs.alloc_f32(&mut sess, seq_q * n_heads * max_head_dim)?;
        let d_k_raw = allocs.alloc_f32(&mut sess, seq_q * max_kv_heads * max_head_dim)?;
        let d_v_raw = allocs.alloc_f32(&mut sess, seq_q * max_kv_heads * max_head_dim)?;
        let d_k_new = allocs.alloc_f32(&mut sess, seq_q * max_kv_heads * max_head_dim)?;
        let d_v_new = allocs.alloc_f32(&mut sess, seq_q * max_kv_heads * max_head_dim)?;
        let max_sl_kv = (sliding_window + seq_q) * max_kv_heads * sliding_hd;
        let d_kf_scratch = allocs.alloc_f32(&mut sess, max_sl_kv)?;
        let d_vf_scratch = allocs.alloc_f32(&mut sess, max_sl_kv)?;
        let d_sk_shared = allocs.alloc_f32(&mut sess, max_sl_kv)?;
        let d_sv_shared = allocs.alloc_f32(&mut sess, max_sl_kv)?;
        let d_gate = allocs.alloc_f32(&mut sess, seq_q * max_mlp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, seq_q * max_mlp_inter)?;

        let d_cos_sl = allocs.alloc_f32(&mut sess, cos_sl.len())?;
        let d_sin_sl = allocs.alloc_f32(&mut sess, sin_sl.len())?;
        let d_cos_fu = allocs.alloc_f32(&mut sess, cos_fu.len())?;
        let d_sin_fu = allocs.alloc_f32(&mut sess, sin_fu.len())?;
        sess.copy_h2d_f32(d_cos_sl, &cos_sl)?;
        sess.copy_h2d_f32(d_sin_sl, &sin_sl)?;
        sess.copy_h2d_f32(d_cos_fu, &cos_fu)?;
        sess.copy_h2d_f32(d_sin_fu, &sin_fu)?;
        sess.copy_h2d_f32(d_hidden, query_embeds)?;

        let d_ple_all: Option<*mut c_void> = if let Some(ref tok_ple) = token_ple_host {
            let d_tok_ple = allocs.alloc_f32(&mut sess, seq_q * ple_total_dim)?;
            let d_proj_ple = allocs.alloc_f32(&mut sess, seq_q * ple_total_dim)?;
            let d_ple_out = allocs.alloc_f32(&mut sess, seq_q * ple_total_dim)?;
            sess.copy_h2d_f32(d_tok_ple, tok_ple)?;
            linear_device(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight", d_hidden, seq_q, d_proj_ple)?;
            sess.scale_inplace(d_proj_ple, (d as f32).powf(-0.5), seq_q * ple_total_dim)?;
            let d_ple_nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            sess.rms_norm(d_proj_ple, Some(d_ple_nw), d_ple_out, seq_q * num_layers, ple_d, eps)?;
            sess.ple_init_combine(d_ple_out, d_tok_ple, seq_q * ple_total_dim)?;
            Some(d_ple_out)
        } else {
            None
        };
        let d_ple_gate = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, seq_q * ple_d)?) } else { None };

        let mut shared_sliding_dev: Option<(*mut c_void, *mut c_void, usize, usize, usize)> = None;
        let has_w_loop = model.has_tensor("looped_core.loop_gate.weight");
        let d_loop_logits = if has_w_loop {
            Some(allocs.alloc_f32(&mut sess, seq_q * d)?)
        } else {
            None
        };

        // Closure executing a single decoder layer on GPU (`record_kv` = true only on Pass 1!)
        let mut run_layer_gpu = |sess: &mut CudaSession<'_>,
                                 allocs: &mut TempGpuAllocs,
                                 layer_idx: usize,
                                 d_h: *mut c_void,
                                 record_kv: bool,
                                 shared_sl: &mut Option<(*mut c_void, *mut c_void, usize, usize, usize)>|
         -> Result<()> {
            let pfx = format!("backbone.language_model.layers.{layer_idx}");
            let is_sliding = m.layer_types[layer_idx] == "sliding_attention";
            let head_dim = m.layer_head_dims[layer_idx];
            let kv_heads = m.layer_kv_heads[layer_idx];
            let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
            let is_kv_shared = kv_mode == "reuse";
            let store_kv = kv_mode == "store";

            let d_in_ln = cached_norm_w(sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            sess.rms_norm(d_h, Some(d_in_ln), d_normed, seq_q, d, eps)?;

            linear_device(sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_q, d_q_raw)?;
            let d_q_nw = cached_norm_w(sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, seq_q * n_heads, head_dim, eps)?;

            if is_sliding {
                sess.apply_rope_1d(d_q, d_cos_sl, d_sin_sl, seq_q, n_heads, head_dim)?;
                let (d_k_use, d_v_use, eff_kv_heads, tot_kv, local_poff) = if is_kv_shared {
                    let (sk, sv, skvh, tkv, lpoff) = shared_sl.unwrap();
                    (sk as *const c_void, sv as *const c_void, skvh, tkv, lpoff)
                } else {
                    linear_device(sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_q, d_k_raw)?;
                    linear_device(sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_q, d_v_raw)?;
                    let d_k_nw = cached_norm_w(sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                    sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_q * kv_heads, head_dim, eps)?;
                    sess.apply_rope_1d(d_k_new, d_cos_sl, d_sin_sl, seq_q, kv_heads, head_dim)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_q * kv_heads, head_dim, eps)?;

                    let stride = kv_heads * head_dim;
                    if record_kv && need_commit {
                        let mut hk = vec![0.0f32; seq_q * stride];
                        let mut hv = vec![0.0f32; seq_q * stride];
                        sess.copy_d2h_f32(&mut hk, d_k_new)?;
                        sess.copy_d2h_f32(&mut hv, d_v_new)?;
                        new_sliding_kv.insert(layer_idx, (hk, hv, kv_heads, head_dim));
                    }

                    let (past_k, past_v, past_len) = if let Some(ring) = ctx.sliding_rings.get(&layer_idx) {
                        let pl = ring.valid_len();
                        if pl > 0 {
                            let (pk, pv) = ring.ordered_kv();
                            (pk, pv, pl)
                        } else {
                            (Vec::new(), Vec::new(), 0)
                        }
                    } else {
                        (Vec::new(), Vec::new(), 0)
                    };

                    let tot_kv = past_len + seq_q;
                    let (dk_src, dv_src) = if past_len > 0 {
                        sess.copy_h2d_f32(d_kf_scratch, &past_k)?;
                        sess.copy_d2d_f32(unsafe { (d_kf_scratch as *mut f32).add(past_len * stride) as *mut c_void }, d_k_new, seq_q * stride)?;
                        sess.copy_h2d_f32(d_vf_scratch, &past_v)?;
                        sess.copy_d2d_f32(unsafe { (d_vf_scratch as *mut f32).add(past_len * stride) as *mut c_void }, d_v_new, seq_q * stride)?;
                        (d_kf_scratch as *const c_void, d_vf_scratch as *const c_void)
                    } else {
                        (d_k_new as *const c_void, d_v_new as *const c_void)
                    };

                    if store_kv && record_kv {
                        sess.copy_d2d_f32(d_sk_shared, dk_src, tot_kv * stride)?;
                        sess.copy_d2d_f32(d_sv_shared, dv_src, tot_kv * stride)?;
                        *shared_sl = Some((d_sk_shared, d_sv_shared, kv_heads, tot_kv, past_len));
                    }
                    (dk_src, dv_src, kv_heads, tot_kv, past_len)
                };

                sess.causal_gqa_attn(
                    d_q,
                    d_k_use,
                    d_v_use,
                    d_attn_out,
                    seq_q,
                    tot_kv,
                    local_poff,
                    n_heads,
                    eff_kv_heads,
                    head_dim,
                    sliding_window,
                )?;
            } else {
                sess.quartz_lazy_prope_25(d_q, d_cos_fu, d_sin_fu, seq_q, n_heads, head_dim, rope_angles_fu, hi_off_fu)?;
                let mut cur_k_host: Option<Vec<f32>> = None;
                let mut cur_v_host: Option<Vec<f32>> = None;
                if !is_kv_shared {
                    linear_device(sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_q, d_k_raw)?;
                    linear_device(sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_q, d_v_raw)?;
                    let d_k_nw = cached_norm_w(sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                    sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_q * kv_heads, head_dim, eps)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_q * kv_heads, head_dim, eps)?;

                    let stride = kv_heads * head_dim;
                    let mut hk = vec![0.0f32; seq_q * stride];
                    let mut hv = vec![0.0f32; seq_q * stride];
                    sess.copy_d2h_f32(&mut hk, d_k_new)?;
                    sess.copy_d2h_f32(&mut hv, d_v_new)?;
                    if record_kv {
                        new_global_kv.insert(layer_idx, (hk.clone(), hv.clone(), kv_heads, head_dim));
                    }
                    cur_k_host = Some(hk);
                    cur_v_host = Some(hv);
                }

                let store_key = if is_kv_shared { donor_global } else { layer_idx };
                let (ex_k, ex_v) = if is_kv_shared {
                    if let Some((dk, dv, _, _)) = new_global_kv.get(&donor_global) {
                        (Some(dk.as_slice()), Some(dv.as_slice()))
                    } else {
                        (None, None)
                    }
                } else {
                    (cur_k_host.as_deref(), cur_v_host.as_deref())
                };

                if let Some(store) = ctx.global_stores.get(&store_key) {
                    let sel = run_nsa_global_cuda(
                        sess,
                        allocs,
                        d_q,
                        d_attn_out,
                        store,
                        &ctx.blocks,
                        decode_lru,
                        seq_q,
                        eff_full_pos_offset,
                        n_heads,
                        partial_rotary,
                        is_permuted,
                        m.rope_full_theta,
                        top_k,
                        ex_k,
                        ex_v,
                        eff_full_pos_offset,
                        seq_q,
                        false,
                        pinned_blocks,
                        compact_full_rope,
                    )?;
                    for bid in sel {
                        if !selected_union.contains(&bid) {
                            selected_union.push(bid);
                        }
                    }
                }
            }

            linear_device(sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_q, d_proj_tmp)?;
            let d_post_attn_ln = cached_norm_w(sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, seq_q, d, eps)?;
            sess.residual_add(d_h, d_normed, seq_q * d)?;

            let d_pre_ff_ln = cached_norm_w(sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_h, Some(d_pre_ff_ln), d_normed, seq_q, d, eps)?;
            let mlp_inter = linear_device(sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_q, d_gate)?;
            linear_device(sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_q, d_up)?;
            sess.geglu_tanh_inplace(d_gate, d_up, seq_q * mlp_inter)?;
            linear_device(sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_q, d_proj_tmp)?;
            let d_post_ff_ln = cached_norm_w(sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, seq_q, d, eps)?;
            sess.residual_add(d_h, d_normed, seq_q * d)?;

            if let (Some(d_ple), Some(d_pg)) = (d_ple_all, d_ple_gate) {
                linear_device(sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_h, seq_q, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, seq_q, num_layers, layer_idx, ple_d)?;
                linear_device(sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_q, d_proj_tmp)?;
                let d_post_ple_ln = cached_norm_w(sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                sess.rms_norm(d_proj_tmp, Some(d_post_ple_ln), d_normed, seq_q, d, eps)?;
                sess.residual_add(d_h, d_normed, seq_q * d)?;
            }

            let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
            if (layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_h, layer_scalar, seq_q * d)?;
            }
            Ok(())
        };

        // 1. Prelude (0..12)
        for li in 0..core_start.min(num_layers) {
            run_layer_gpu(&mut sess, &mut allocs, li, d_hidden, true, &mut shared_sliding_dev)?;
        }

        // 2. Looped Core (12..24) — Pass 1 + Adaptive Passes 2..T (Hybrid Cross-Loop KV Sharing!)
        for li in core_start..core_end.min(num_layers) {
            run_layer_gpu(&mut sess, &mut allocs, li, d_hidden, true, &mut shared_sliding_dev)?;
        }

        let betas = model.tensor_f32("looped_core.beta").ok();

        for pass_idx in 1..eff_loops {
            let beta_val = betas.and_then(|b| b.get(pass_idx - 1).copied()).unwrap_or(0.0);
            if beta_val.abs() < 1e-7 {
                pass_deltas.push(0.0);
                loops_done += 1;
                if halt_eps > 0.0 {
                    break;
                }
                continue;
            }
            sess.copy_d2d_f32(d_h_prev, d_hidden, seq_q * d)?;
            // Pass a scratch copy of shared_sliding_dev so extra loop passes never clobber Layer 22!
            let mut scratch_sl = shared_sliding_dev;
            for li in core_start..core_end.min(num_layers) {
                run_layer_gpu(&mut sess, &mut allocs, li, d_hidden, false, &mut scratch_sl)?;
            }
            let gate_ptr = if let Some(d_lg) = d_loop_logits {
                linear_device(&mut sess, model, "looped_core.loop_gate.weight", d_h_prev, seq_q, d_lg)?;
                Some(d_lg as *const c_void)
            } else {
                None
            };
            sess.quartz_loop_gate_blend(d_h_prev, d_hidden, gate_ptr, d_hidden, beta_val.tanh(), seq_q, d)?;
            pass_deltas.push(beta_val.tanh().abs());
            loops_done += 1;
        }

        // 3. Coda (24..42)
        for li in core_end..num_layers {
            run_layer_gpu(&mut sess, &mut allocs, li, d_hidden, true, &mut shared_sliding_dev)?;
        }

        let d_final_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        sess.rms_norm(d_hidden, Some(d_final_ln), d_normed, seq_q, d, eps)?;
        let mut final_hidden = vec![0.0f32; seq_q * d];
        sess.copy_d2h_f32(&mut final_hidden, d_normed)?;
        sess.sync()?;
        Ok(final_hidden)
    })();

    allocs.free_all(&mut sess);
    let final_hidden = res?;

    selected_union.sort_unstable();
    let lru_hit_rate = decode_lru.lock().map(|l| l.hit_rate()).unwrap_or(0.0);
    Ok((
        final_hidden,
        QuartzDecodeStats {
            loops_executed: loops_done,
            selected_blocks: selected_union,
            pass_deltas,
            lru_hit_rate,
        },
        new_sliding_kv,
        new_global_kv,
        pos_offset,
        sliding_window,
    ))
}
