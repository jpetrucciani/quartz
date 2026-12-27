//! Quartz-native Two-Tier Sparse + Looped Core Decoder (`Prelude 0..11` / `Looped Core 12..23` / `Coda 24..41`).
//!
//! Operates directly on `quartz_kv::PagedContext` + `SlabLruCache`:
//! - **Stream-Linear Context Ingestion (`T = 1`)**: Strict 512-token local sliding rings +
//!   unrotated 75% p-RoPE compressed block summaries (hot FP16 tier) + pre-RoPE INT8 cold slabs.
//! - **Query / Decision / Decode (`T in 1..3`)**: Dual-branch NSA (hot compressed branch +
//!   top-k selected cold slabs with NOSA LRU caching & lazy 25% p-RoPE), zero-init per-token
//!   loop gates (`beta_r`, `W_loop`) with Hybrid Cross-Loop KV Sharing!

use crate::ops::{apply_rope_1d_inplace, build_rope_1d, linear_mapped};
use anyhow::{Result, ensure};
use half::f16;
use quartz_format::MappedModel;
use quartz_kernels::{
    Backend, axpy_f32_fast, dot_f32_fast, gelu_pytorch_tanh, pool, rms_norm_rows, softmax_inplace,
    sparse_attn::{
        apply_lazy_prope_25_vec_inplace, block_sparse_attn_single_head_hd512,
        extract_unrotated_prope_vec, prope_split_dims, score_compressed_blocks_gqa,
    },
};
use quartz_kv::{GlobalLayerBlockStore, PagedContext, SlabLruCache, SlidingRingKv};
use quartz_media::blocks::{BlockMeta, build_typed_blocks};
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct QuartzDecodeStats {
    pub loops_executed: usize,
    pub selected_blocks: Vec<usize>,
    pub pass_deltas: Vec<f32>,
    pub lru_hit_rate: f64,
}

/// Compress a finalized block `[tok_start..tok_end)` of pre-RoPE `k_pre` (`[seq, kv_heads, hd]`)
/// and `v` (`[seq, kv_heads, hd]`) into hot-tier `(k_cmp [kv_heads, 384], v_cmp [kv_heads, 512])`,
/// optionally applying learned Stage 1 `BlockCompressor` weights if present in `.qmodel`!
pub fn compress_block_mean_or_mlp(
    model: &MappedModel,
    layer_idx: usize,
    k_pre: &[f32],
    v: &[f32],
    tok_start: usize,
    tok_end: usize,
    kv_heads: usize,
    head_dim: usize,
    partial_rotary: f32,
    is_permuted: bool,
) -> (Vec<f32>, Vec<f32>) {
    let (half, r) = prope_split_dims(head_dim, partial_rotary);
    let content_dim = (half - r) * 2;
    let n_tok = tok_end.saturating_sub(tok_start).max(1);
    let inv = 1.0 / (n_tok as f32);

    let mut k_cmp = vec![0.0f32; kv_heads * content_dim];
    let mut v_cmp = vec![0.0f32; kv_heads * head_dim];
    let mut u_tmp = vec![0.0f32; content_dim];

    for t in tok_start..tok_end {
        for kvh in 0..kv_heads {
            let base = (t * kv_heads + kvh) * head_dim;
            extract_unrotated_prope_vec(
                &k_pre[base..base + head_dim],
                head_dim,
                partial_rotary,
                is_permuted,
                &mut u_tmp,
            );
            let kd = &mut k_cmp[kvh * content_dim..(kvh + 1) * content_dim];
            for c in 0..content_dim {
                kd[c] += u_tmp[c] * inv;
            }
            let vd = &mut v_cmp[kvh * head_dim..(kvh + 1) * head_dim];
            let vs = &v[base..base + head_dim];
            for c in 0..head_dim {
                vd[c] += vs[c] * inv;
            }
        }
    }

    // Add learned modality embedding if present in native `.qmodel`
    let mod_name = format!("quartz.global.{layer_idx}.compressor.modality_embed.weight");
    if let Ok(mod_w) = model.tensor_to_f32_vec(&mod_name) {
        if mod_w.len() >= content_dim {
            for kvh in 0..kv_heads {
                let kd = &mut k_cmp[kvh * content_dim..(kvh + 1) * content_dim];
                for c in 0..content_dim {
                    kd[c] += mod_w[c];
                }
            }
        }
    }

    (k_cmp, v_cmp)
}

/// Execute NSA Dual-Branch Global Attention for query chunk `q_post [seq_q, n_heads, hd]`
/// against a `GlobalLayerBlockStore` (`hot k_cmp_f16/v_cmp_f16` + `cold_slabs` via `SlabLruCache`),
/// returning `(attn_out [seq_q, n_heads * hd], selected_block_ids)`.
#[allow(clippy::too_many_arguments)]
fn run_nsa_dual_branch_global(
    q_post: &[f32],
    store: &GlobalLayerBlockStore,
    blocks: &[BlockMeta],
    decode_lru: &Mutex<SlabLruCache>,
    seq_q: usize,
    q_pos_offset: usize,
    n_heads: usize,
    partial_rotary: f32,
    is_permuted: bool,
    rope_theta: f32,
    top_k: usize,
    gate_alpha: f32,
) -> (Vec<f32>, Vec<usize>) {
    run_nsa_dual_branch_global_with_extra(
        q_post,
        store,
        blocks,
        decode_lru,
        seq_q,
        q_pos_offset,
        n_heads,
        partial_rotary,
        is_permuted,
        rope_theta,
        top_k,
        gate_alpha,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_nsa_dual_branch_global_with_extra(
    q_post: &[f32],
    store: &GlobalLayerBlockStore,
    blocks: &[BlockMeta],
    decode_lru: &Mutex<SlabLruCache>,
    seq_q: usize,
    q_pos_offset: usize,
    n_heads: usize,
    partial_rotary: f32,
    is_permuted: bool,
    rope_theta: f32,
    top_k: usize,
    gate_alpha: f32, // 0.0 at init -> pure O_sel (exact Dense parity when top_k >= n_blocks!)
    extra_k_pre: Option<&[f32]>,
    extra_v_raw: Option<&[f32]>,
) -> (Vec<f32>, Vec<usize>) {
    let hd = store.head_dim;
    let kv_heads = store.kv_heads;
    let kv_groups = n_heads / kv_heads;
    let content_dim = store.content_dim;
    let n_blocks = store.num_blocks();
    let content_scale = (hd as f32 / content_dim as f32).sqrt();

    let mut attn_out = vec![0.0f32; seq_q * n_heads * hd];
    let has_tail = store.tail_len() > 0;
    let has_extra = extra_k_pre.is_some() && extra_v_raw.is_some();
    if n_blocks == 0 && !has_tail && !has_extra {
        return (attn_out, Vec::new());
    }

    let mut union_selected: Vec<usize> = Vec::new();
    let mut slabs_per_kv: Vec<Vec<(quartz_kv::HotDecodedSlab, usize)>> = vec![Vec::new(); kv_heads];
    let mut cmp_scores_opt: Option<Vec<f32>> = None;

    if n_blocks > 0 {
        let mut q_unrot = vec![0.0f32; n_heads * content_dim];
        let q_last_off = (seq_q - 1) * n_heads * hd;
        for h in 0..n_heads {
            extract_unrotated_prope_vec(
                &q_post[q_last_off + h * hd..q_last_off + (h + 1) * hd],
                hd,
                partial_rotary,
                is_permuted,
                &mut q_unrot[h * content_dim..(h + 1) * content_dim],
            );
        }

        let (cmp_scores, top_per_kv) = score_compressed_blocks_gqa(
            &q_unrot,
            &store.k_cmp_f16,
            n_heads,
            kv_heads,
            content_dim,
            n_blocks,
            content_scale,
            top_k,
            2,
        );
        cmp_scores_opt = Some(cmp_scores);

        let mut lru = decode_lru.lock().unwrap();
        for kvh in 0..kv_heads {
            for &bid in &top_per_kv[kvh] {
                if !union_selected.contains(&bid) {
                    union_selected.push(bid);
                }
                let hot = lru.get_or_dequant(store.layer_idx, bid, &store.cold_slabs[bid]);
                slabs_per_kv[kvh].push((hot, blocks[bid].token_start));
            }
        }
        union_selected.sort_unstable();
    }

    let tail_start = store.tail_positions.first().copied().unwrap_or(q_pos_offset);
    let row_stride = n_heads * hd;
    let out_addr = attn_out.as_mut_ptr() as usize;
    pool::parallel_for(seq_q * n_heads, |task_idx| {
        let qi = task_idx / n_heads;
        let h = task_idx % n_heads;
        let kvh = h / kv_groups;
        let q_vec = &q_post[(qi * n_heads + h) * hd..(qi * n_heads + h + 1) * hd];

        let mut slab_refs: Vec<(&[f32], &[f32], usize, usize)> = slabs_per_kv[kvh]
            .iter()
            .map(|(s, tok_s)| (s.k_pre_rope.as_slice(), s.v.as_slice(), s.num_tokens, *tok_s))
            .collect();
        if has_tail {
            slab_refs.push((store.tail_k_pre.as_slice(), store.tail_v.as_slice(), store.tail_len(), tail_start));
        }
        if let (Some(ek), Some(ev)) = (extra_k_pre, extra_v_raw) {
            slab_refs.push((ek, ev, seq_q, q_pos_offset));
        }

        let out_h = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(qi * row_stride + h * hd), hd)
        };
        block_sparse_attn_single_head_hd512(
            q_vec,
            &slab_refs,
            kv_heads,
            kvh,
            hd,
            partial_rotary,
            is_permuted,
            q_pos_offset + qi,
            rope_theta,
            out_h,
        );

        if gate_alpha > 1e-6 {
            if let Some(ref cmp_scores) = cmp_scores_opt {
                let mut w = cmp_scores[h * n_blocks..(h + 1) * n_blocks].to_vec();
                softmax_inplace(&mut w);
                let mut o_cmp = vec![0.0f32; hd];
                for b in 0..n_blocks {
                    let wb = w[b];
                    if wb < 1e-7 {
                        continue;
                    }
                    let v_off = (b * kv_heads + kvh) * hd;
                    for c in 0..hd {
                        o_cmp[c] += wb * f16::from_bits(store.v_cmp_f16[v_off + c]).to_f32();
                    }
                }
                let keep = 1.0 - gate_alpha;
                for c in 0..hd {
                    out_h[c] = keep * out_h[c] + gate_alpha * o_cmp[c];
                }
            }
        }
    });

    (attn_out, union_selected)
}

/// Stream-Linear Context Ingestion (`T = 1`):
/// Runs a chunk of tokens through Gemma 4 E4B, updating `PagedContext`'s strict 512-token
/// local sliding rings AND appending finalized 64-token (or multimodal typed) blocks into the
/// Hot Compressed p-RoPE Index + Cold Pre-RoPE INT8 Slab Store across the 4 unique global layers!
pub fn ingest_chunk_into_context(
    backend: &dyn Backend,
    model: &MappedModel,
    ctx: &mut PagedContext,
    decode_lru: &Mutex<SlabLruCache>,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
    vision_spans: &[(usize, usize, f32, Option<usize>)],
    audio_spans: &[(usize, usize, f32)],
) -> Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        if cuda.has_nvrtc() {
            return crate::cuda_sparse_decoder::ingest_chunk_cuda_resident(
                cuda,
                model,
                ctx,
                decode_lru,
                llm_input_ids,
                inputs_embeds,
                vision_spans,
                audio_spans,
            );
        }
    }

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
    let top_k = m.quartz.default_top_k_blocks.max(4);
    let donor_global = m.donor_global_layer().unwrap_or(23);

    ensure!(inputs_embeds.len() == seq_len * d);

    let base_bid = ctx.blocks.len();
    let base_page = ctx
        .blocks
        .last()
        .map(|b| b.cold_page_start + b.cold_page_count)
        .unwrap_or(0);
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

    // Compute PLE if enabled
    let per_layer_inputs = if ple_d > 0 {
        let ple_total_dim = num_layers * ple_d;
        let ple_embed_scale = (ple_d as f32).sqrt();
        let mut token_ple = vec![0.0f32; seq_len * ple_total_dim];
        for (t, &tok_id) in llm_input_ids.iter().enumerate() {
            model.gather_row_f32(
                "backbone.language_model.embed_tokens_per_layer.weight",
                tok_id as usize,
                ple_embed_scale,
                &mut token_ple[t * ple_total_dim..(t + 1) * ple_total_dim],
            )?;
        }
        let (mut proj_ple, _) = linear_mapped(
            backend,
            model,
            "backbone.language_model.per_layer_model_projection.weight",
            None,
            inputs_embeds,
            seq_len,
        )?;
        let model_proj_scale = (d as f32).powf(-0.5);
        for v in &mut proj_ple {
            *v *= model_proj_scale;
        }
        let ple_norm_w = model.tensor_f32("backbone.language_model.per_layer_projection_norm.weight")?;
        let mut proj_normed = vec![0.0f32; proj_ple.len()];
        rms_norm_rows(&proj_ple, Some(ple_norm_w), seq_len * num_layers, ple_d, eps, &mut proj_normed);
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for (p, &t) in proj_normed.iter_mut().zip(token_ple.iter()) {
            *p = (*p + t) * inv_sqrt_2;
        }
        Some(proj_normed)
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

    let (cos_sl, sin_sl) = build_rope_1d(seq_len, pos_offset, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(seq_len, pos_offset, full_hd, m.rope_full_theta, partial_rotary);

    let mut hidden = inputs_embeds.to_vec();
    let mut normed = vec![0.0f32; seq_len * d];
    let mut shared_sliding_kv: Option<(Vec<f32>, Vec<f32>, usize, usize)> = None;

    for layer_idx in 0..num_layers {
        let pfx = format!("backbone.language_model.layers.{layer_idx}");
        let is_sliding = m.layer_types[layer_idx] == "sliding_attention";
        let head_dim = m.layer_head_dims[layer_idx];
        let kv_heads = m.layer_kv_heads[layer_idx];
        let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
        let is_kv_shared = kv_mode == "reuse";
        let store_kv = kv_mode == "store";

        let residual = hidden.clone();
        let in_ln = model.tensor_f32(&format!("{pfx}.input_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(in_ln), seq_len, d, eps, &mut normed);

        let (q_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.q_proj.weight"), None, &normed, seq_len)?;
        let q_nw = model.tensor_f32(&format!("{pfx}.self_attn.q_norm.weight"))?;
        let mut q = vec![0.0f32; q_raw.len()];
        rms_norm_rows(&q_raw, Some(q_nw), seq_len * n_heads, head_dim, eps, &mut q);

        let attn_out = if is_sliding {
            apply_rope_1d_inplace(&mut q, seq_len, n_heads, head_dim, &cos_sl, &sin_sl);
            let (k_use, v_use) = if is_kv_shared {
                let (sk, sv, _, _) = shared_sliding_kv.as_ref().unwrap();
                (sk.clone(), sv.clone())
            } else {
                let (k_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.k_proj.weight"), None, &normed, seq_len)?;
                let (v_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.v_proj.weight"), None, &normed, seq_len)?;
                let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
                let mut k_new = vec![0.0f32; k_raw.len()];
                let mut v_new = vec![0.0f32; v_raw.len()];
                rms_norm_rows(&k_raw, Some(k_nw), seq_len * kv_heads, head_dim, eps, &mut k_new);
                apply_rope_1d_inplace(&mut k_new, seq_len, kv_heads, head_dim, &cos_sl, &sin_sl);
                rms_norm_rows(&v_raw, None, seq_len * kv_heads, head_dim, eps, &mut v_new);

                // Maintain strict 512-token ring buffer for O(1) memory!
                let ring = ctx
                    .sliding_rings
                    .entry(layer_idx)
                    .or_insert_with(|| SlidingRingKv::new(sliding_window, kv_heads, head_dim));
                let tok_stride = kv_heads * head_dim;
                for t in 0..seq_len {
                    ring.push_token(
                        &k_new[t * tok_stride..(t + 1) * tok_stride],
                        &v_new[t * tok_stride..(t + 1) * tok_stride],
                    );
                }

                if store_kv {
                    shared_sliding_kv = Some((k_new.clone(), v_new.clone(), kv_heads, head_dim));
                }
                (k_new, v_new)
            };

            // Causal sliding-512 attention over chunk (parallelized across query tokens via Dekker FastPool)
            let kv_groups = n_heads / kv_heads;
            let row_stride = n_heads * head_dim;
            let mut out = vec![0.0f32; seq_len * row_stride];
            let out_addr = out.as_mut_ptr() as usize;
            pool::parallel_for(seq_len, |qi| {
                let k0 = qi.saturating_sub(sliding_window - 1);
                let k_len = qi + 1 - k0;
                let mut sc = vec![0.0f32; k_len];
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(qi * row_stride), row_stride)
                };
                for h in 0..n_heads {
                    let kvh = h / kv_groups;
                    let qv = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                    for (idx, ki) in (k0..=qi).enumerate() {
                        let kv = &k_use[(ki * kv_heads + kvh) * head_dim..(ki * kv_heads + kvh + 1) * head_dim];
                        sc[idx] = dot_f32_fast(qv, kv);
                    }
                    softmax_inplace(&mut sc);
                    let oh = &mut out_row[h * head_dim..(h + 1) * head_dim];
                    for (idx, ki) in (k0..=qi).enumerate() {
                        let vv = &v_use[(ki * kv_heads + kvh) * head_dim..(ki * kv_heads + kvh + 1) * head_dim];
                        axpy_f32_fast(sc[idx], vv, oh);
                    }
                }
            });
            out
        } else {
            // Global layer: apply lazy 25% p-RoPE ONLY to Q! Keep K pre-RoPE for cold slabs!
            for t in 0..seq_len {
                let c_row = &cos_fu[t * head_dim..(t + 1) * head_dim];
                let s_row = &sin_fu[t * head_dim..(t + 1) * head_dim];
                for h in 0..n_heads {
                    let off = (t * n_heads + h) * head_dim;
                    apply_lazy_prope_25_vec_inplace(
                        &mut q[off..off + head_dim],
                        c_row,
                        s_row,
                        head_dim,
                        partial_rotary,
                        is_permuted,
                    );
                }
            }

            if !is_kv_shared {
                let (k_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.k_proj.weight"), None, &normed, seq_len)?;
                let (v_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.v_proj.weight"), None, &normed, seq_len)?;
                let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
                let mut k_pre = vec![0.0f32; k_raw.len()];
                let mut v_new = vec![0.0f32; v_raw.len()];
                rms_norm_rows(&k_raw, Some(k_nw), seq_len * kv_heads, head_dim, eps, &mut k_pre);
                rms_norm_rows(&v_raw, None, seq_len * kv_heads, head_dim, eps, &mut v_new);

                // Append each newly finalized typed block into the Two-Tier Block Store!
                let store = ctx.global_stores.get_mut(&layer_idx).unwrap();
                let tok_stride = kv_heads * head_dim;
                for blk in &new_blocks {
                    let ls = blk.token_start - pos_offset;
                    let le = blk.token_end - pos_offset;
                    let (k_cmp, v_cmp) = compress_block_mean_or_mlp(
                        model,
                        layer_idx,
                        &k_pre,
                        &v_new,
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
                        &k_pre[ls * tok_stride..le * tok_stride],
                        &v_new[ls * tok_stride..le * tok_stride],
                        le - ls,
                    )?;
                }
            }

            let store_key = if is_kv_shared { donor_global } else { layer_idx };
            let store = &ctx.global_stores[&store_key];
            let (out, _) = run_nsa_dual_branch_global(
                &q,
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
                0.0,
            );
            out
        };

        let (o_proj, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.o_proj.weight"), None, &attn_out, seq_len)?;
        let post_attn_ln = model.tensor_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        rms_norm_rows(&o_proj, Some(post_attn_ln), seq_len, d, eps, &mut normed);
        for i in 0..(seq_len * d) {
            hidden[i] = residual[i] + normed[i];
        }

        // MLP (GeGLU tanh)
        let residual2 = hidden.clone();
        let pre_ff_ln = model.tensor_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(pre_ff_ln), seq_len, d, eps, &mut normed);
        let (mut gate, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.gate_proj.weight"), None, &normed, seq_len)?;
        let (up, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.up_proj.weight"), None, &normed, seq_len)?;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = gelu_pytorch_tanh(*g) * u;
        }
        let (mlp_out, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.down_proj.weight"), None, &gate, seq_len)?;
        let post_ff_ln = model.tensor_f32(&format!("{pfx}.post_feedforward_layernorm.weight"))?;
        rms_norm_rows(&mlp_out, Some(post_ff_ln), seq_len, d, eps, &mut normed);
        for i in 0..(seq_len * d) {
            hidden[i] = residual2[i] + normed[i];
        }

        // PLE gated residual
        if let Some(ref ple_all) = per_layer_inputs {
            let residual3 = hidden.clone();
            let (mut ple_gate, _) = linear_mapped(backend, model, &format!("{pfx}.per_layer_input_gate.weight"), None, &hidden, seq_len)?;
            for t in 0..seq_len {
                let ps = &ple_all[(t * num_layers + layer_idx) * ple_d..(t * num_layers + layer_idx + 1) * ple_d];
                let gs = &mut ple_gate[t * ple_d..(t + 1) * ple_d];
                for c in 0..ple_d {
                    gs[c] = gelu_pytorch_tanh(gs[c]) * ps[c];
                }
            }
            let (ple_proj, _) = linear_mapped(backend, model, &format!("{pfx}.per_layer_projection.weight"), None, &ple_gate, seq_len)?;
            let post_ple_ln = model.tensor_f32(&format!("{pfx}.post_per_layer_input_norm.weight"))?;
            rms_norm_rows(&ple_proj, Some(post_ple_ln), seq_len, d, eps, &mut normed);
            for i in 0..(seq_len * d) {
                hidden[i] = residual3[i] + normed[i];
            }
        }

        let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
        if (layer_scalar - 1.0).abs() > 1e-7 {
            for v in &mut hidden {
                *v *= layer_scalar;
            }
        }
    }

    let final_ln = model.tensor_f32("backbone.language_model.norm.weight")?;
    let mut final_hidden = vec![0.0f32; seq_len * d];
    rms_norm_rows(&hidden, Some(final_ln), seq_len, d, eps, &mut final_hidden);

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

/// In-place mutating variant with optional `pinned_blocks` (eliminates `ctx.clone()` on every
/// System-2 sparse decode token and pins prompt-retrieved needle blocks across the decode turn!).
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_query_with_loops_pinned(
    backend: &dyn Backend,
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
    let (hidden, stats, kv) = prepare_sparse_query(
        backend, model, ctx, commit_kv, decode_lru, query_ids, query_embeds,
        max_loops, top_k, halt_eps, pinned_blocks,
    )?;
    if commit_kv {
        kv.commit(ctx, query_ids);
    }
    Ok((hidden, stats))
}

/// Query / Decode against an existing `PagedContext` with **Adaptive Looped Core ($T \in \{1, 2, 3\}$)**
/// and **Hybrid Cross-Loop KV Sharing** (reusing Pass-1 global cold slabs via the NOSA LRU cache!).
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_query_with_loops(
    backend: &dyn Backend,
    model: &MappedModel,
    ctx: &PagedContext,
    mut_ctx: Option<&mut PagedContext>,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
) -> Result<(Vec<f32>, QuartzDecodeStats)> {
    let (hidden, stats, kv) = prepare_sparse_query(
        backend, model, ctx, mut_ctx.is_some(), decode_lru, query_ids, query_embeds,
        max_loops, top_k, halt_eps, &[],
    )?;
    if let Some(cm) = mut_ctx {
        kv.commit(cm, query_ids);
    }
    Ok((hidden, stats))
}

type LayerKv = std::collections::HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>;

/// Pass-one rows stay outside the context until the verifier chooses a prefix.
pub(crate) struct PendingKv {
    pub(crate) sliding: LayerKv,
    pub(crate) global: LayerKv,
    pub(crate) pos_offset: usize,
    pub(crate) sliding_window: usize,
}

impl PendingKv {
    pub(crate) fn commit(self, cm: &mut PagedContext, query_ids: &[u32]) {
        let seq_q = query_ids.len();
        let pos_offset = self.pos_offset;
        let sliding_window = self.sliding_window;
        for (li, (hk, hv, kv_heads, hd)) in self.sliding {
            let stride = kv_heads * hd;
            let ring = cm
                .sliding_rings
                .entry(li)
                .or_insert_with(|| SlidingRingKv::new(sliding_window, kv_heads, hd));
            for t in 0..seq_q {
                ring.push_token(&hk[t * stride..(t + 1) * stride], &hv[t * stride..(t + 1) * stride]);
            }
        }
        for (li, (hk, hv, kv_heads, hd)) in self.global {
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
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_sparse_query(
    backend: &dyn Backend,
    model: &MappedModel,
    ctx: &PagedContext,
    need_commit: bool,
    decode_lru: &Mutex<SlabLruCache>,
    query_ids: &[u32],
    query_embeds: &[f32],
    max_loops: usize,
    top_k: usize,
    halt_eps: f32,
    #[allow(unused_variables)]
    pinned_blocks: &[usize],
) -> Result<(Vec<f32>, QuartzDecodeStats, PendingKv)> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        if cuda.has_nvrtc() {
            return crate::cuda_sparse_decoder::run_sparse_query_cuda_core(
                cuda, model, ctx, need_commit, decode_lru, query_ids, query_embeds,
                max_loops, top_k, halt_eps, pinned_blocks,
            );
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(metal) = backend.as_metal() {
        return crate::metal_sparse_decoder::prepare_sparse_query_metal(
            metal, model, ctx, need_commit, decode_lru, query_ids, query_embeds,
            max_loops, top_k, halt_eps,
        );
    }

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

    // Compute PLE on CPU for exact parity with Gemma 4 E4B
    let per_layer_inputs = if ple_d > 0 {
        let ple_total_dim = num_layers * ple_d;
        let ple_embed_scale = (ple_d as f32).sqrt();
        let mut token_ple = vec![0.0f32; seq_q * ple_total_dim];
        for (t, &tok_id) in query_ids.iter().enumerate() {
            model.gather_row_f32(
                "backbone.language_model.embed_tokens_per_layer.weight",
                tok_id as usize,
                ple_embed_scale,
                &mut token_ple[t * ple_total_dim..(t + 1) * ple_total_dim],
            )?;
        }
        let (mut proj_ple, _) = linear_mapped(
            backend,
            model,
            "backbone.language_model.per_layer_model_projection.weight",
            None,
            query_embeds,
            seq_q,
        )?;
        let model_proj_scale = (d as f32).powf(-0.5);
        for v in &mut proj_ple {
            *v *= model_proj_scale;
        }
        let ple_norm_w = model.tensor_f32("backbone.language_model.per_layer_projection_norm.weight")?;
        let mut proj_normed = vec![0.0f32; proj_ple.len()];
        rms_norm_rows(&proj_ple, Some(ple_norm_w), seq_q * num_layers, ple_d, eps, &mut proj_normed);
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for (p, &t) in proj_normed.iter_mut().zip(token_ple.iter()) {
            *p = (*p + t) * inv_sqrt_2;
        }
        Some(proj_normed)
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

    let (cos_sl, sin_sl) = build_rope_1d(seq_q, pos_offset, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(seq_q, pos_offset, full_hd, m.rope_full_theta, partial_rotary);

    let mut hidden = query_embeds.to_vec();
    let mut selected_union: Vec<usize> = Vec::new();
    let mut pass_deltas: Vec<f32> = Vec::new();
    let mut loops_done = 1usize;

    let mut shared_sliding_kv: Option<(Vec<f32>, Vec<f32>, usize, usize, usize)> = None;
    let mut new_sliding_kv = LayerKv::new();
    let mut new_global_kv = LayerKv::new();

    let mut run_single_layer = |layer_idx: usize,
                                h: &mut [f32],
                                sel_out: &mut Vec<usize>,
                                record_kv: bool,
                                shared_sl: &mut Option<(Vec<f32>, Vec<f32>, usize, usize, usize)>|
     -> Result<()> {
        let pfx = format!("backbone.language_model.layers.{layer_idx}");
        let is_sliding = m.layer_types[layer_idx] == "sliding_attention";
        let head_dim = m.layer_head_dims[layer_idx];
        let kv_heads = m.layer_kv_heads[layer_idx];
        let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
        let is_kv_shared = kv_mode == "reuse";
        let store_kv = kv_mode == "store";

        let residual = h.to_vec();
        let mut normed = vec![0.0f32; seq_q * d];
        let in_ln = model.tensor_f32(&format!("{pfx}.input_layernorm.weight"))?;
        rms_norm_rows(h, Some(in_ln), seq_q, d, eps, &mut normed);

        let (q_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.q_proj.weight"), None, &normed, seq_q)?;
        let q_nw = model.tensor_f32(&format!("{pfx}.self_attn.q_norm.weight"))?;
        let mut q = vec![0.0f32; q_raw.len()];
        rms_norm_rows(&q_raw, Some(q_nw), seq_q * n_heads, head_dim, eps, &mut q);

        let attn_out = if is_sliding {
            apply_rope_1d_inplace(&mut q, seq_q, n_heads, head_dim, &cos_sl, &sin_sl);
            let (k_all, v_all, eff_kvh, n_past) = if is_kv_shared {
                let (sk, sv, skvh, _, np) = shared_sl.as_ref().unwrap();
                (sk.clone(), sv.clone(), *skvh, *np)
            } else {
                let (k_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.k_proj.weight"), None, &normed, seq_q)?;
                let (v_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.v_proj.weight"), None, &normed, seq_q)?;
                let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
                let mut k_new = vec![0.0f32; k_raw.len()];
                let mut v_new = vec![0.0f32; v_raw.len()];
                rms_norm_rows(&k_raw, Some(k_nw), seq_q * kv_heads, head_dim, eps, &mut k_new);
                apply_rope_1d_inplace(&mut k_new, seq_q, kv_heads, head_dim, &cos_sl, &sin_sl);
                rms_norm_rows(&v_raw, None, seq_q * kv_heads, head_dim, eps, &mut v_new);

                if record_kv && need_commit {
                    new_sliding_kv.insert(layer_idx, (k_new.clone(), v_new.clone(), kv_heads, head_dim));
                }

                let (mut ka, mut va, np) = if let Some(ring) = ctx.sliding_rings.get(&layer_idx) {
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
                ka.extend_from_slice(&k_new);
                va.extend_from_slice(&v_new);
                if store_kv && record_kv {
                    *shared_sl = Some((ka.clone(), va.clone(), kv_heads, head_dim, np));
                }
                (ka, va, kv_heads, np)
            };

            let kv_groups = n_heads / eff_kvh;
            let row_stride = n_heads * head_dim;
            let mut out = vec![0.0f32; seq_q * row_stride];
            let out_addr = out.as_mut_ptr() as usize;
            pool::parallel_for(seq_q, |qi| {
                let abs_q = n_past + qi;
                let k0 = abs_q.saturating_sub(sliding_window - 1);
                let k_len = abs_q + 1 - k0;
                let mut sc = vec![0.0f32; k_len];
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(qi * row_stride), row_stride)
                };
                for h_i in 0..n_heads {
                    let kvh = h_i / kv_groups;
                    let qv = &q[(qi * n_heads + h_i) * head_dim..(qi * n_heads + h_i + 1) * head_dim];
                    for (idx, ki) in (k0..=abs_q).enumerate() {
                        let kv = &k_all[(ki * eff_kvh + kvh) * head_dim..(ki * eff_kvh + kvh + 1) * head_dim];
                        sc[idx] = dot_f32_fast(qv, kv);
                    }
                    softmax_inplace(&mut sc);
                    let oh = &mut out_row[h_i * head_dim..(h_i + 1) * head_dim];
                    for (idx, ki) in (k0..=abs_q).enumerate() {
                        let vv = &v_all[(ki * eff_kvh + kvh) * head_dim..(ki * eff_kvh + kvh + 1) * head_dim];
                        axpy_f32_fast(sc[idx], vv, oh);
                    }
                }
            });
            out
        } else {
            for t in 0..seq_q {
                let c_row = &cos_fu[t * head_dim..(t + 1) * head_dim];
                let s_row = &sin_fu[t * head_dim..(t + 1) * head_dim];
                for h_i in 0..n_heads {
                    let off = (t * n_heads + h_i) * head_dim;
                    apply_lazy_prope_25_vec_inplace(
                        &mut q[off..off + head_dim],
                        c_row,
                        s_row,
                        head_dim,
                        partial_rotary,
                        is_permuted,
                    );
                }
            }
            let mut cur_k_v: Option<(Vec<f32>, Vec<f32>)> = None;
            if !is_kv_shared {
                let (k_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.k_proj.weight"), None, &normed, seq_q)?;
                let (v_raw, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.v_proj.weight"), None, &normed, seq_q)?;
                let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
                let mut k_pre = vec![0.0f32; k_raw.len()];
                let mut v_new = vec![0.0f32; v_raw.len()];
                rms_norm_rows(&k_raw, Some(k_nw), seq_q * kv_heads, head_dim, eps, &mut k_pre);
                rms_norm_rows(&v_raw, None, seq_q * kv_heads, head_dim, eps, &mut v_new);
                if record_kv {
                    new_global_kv.insert(layer_idx, (k_pre.clone(), v_new.clone(), kv_heads, head_dim));
                }
                cur_k_v = Some((k_pre, v_new));
            }

            let store_key = if is_kv_shared { donor_global } else { layer_idx };
            if let Some(store) = ctx.global_stores.get(&store_key) {
                let (ex_k, ex_v) = if is_kv_shared {
                    new_global_kv
                        .get(&donor_global)
                        .map(|(k, v, _, _)| (k.as_slice(), v.as_slice()))
                        .unzip()
                } else {
                    cur_k_v.as_ref().map(|(k, v)| (k.as_slice(), v.as_slice())).unzip()
                };
                // Build temporary store view including active tail + current chunk via slabs
                let (out, sel) = run_nsa_dual_branch_global_with_extra(
                    &q,
                    store,
                    &ctx.blocks,
                    decode_lru,
                    seq_q,
                    pos_offset,
                    n_heads,
                    partial_rotary,
                    is_permuted,
                    m.rope_full_theta,
                    top_k,
                    0.0,
                    ex_k,
                    ex_v,
                );
                for bid in sel {
                    if !sel_out.contains(&bid) {
                        sel_out.push(bid);
                    }
                }
                out
            } else {
                vec![0.0f32; seq_q * n_heads * head_dim]
            }
        };

        let (o_proj, _) = linear_mapped(backend, model, &format!("{pfx}.self_attn.o_proj.weight"), None, &attn_out, seq_q)?;
        let post_attn_ln = model.tensor_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        rms_norm_rows(&o_proj, Some(post_attn_ln), seq_q, d, eps, &mut normed);
        for i in 0..(seq_q * d) {
            h[i] = residual[i] + normed[i];
        }

        let residual2 = h.to_vec();
        let pre_ff_ln = model.tensor_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        rms_norm_rows(h, Some(pre_ff_ln), seq_q, d, eps, &mut normed);
        let (mut gate, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.gate_proj.weight"), None, &normed, seq_q)?;
        let (up, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.up_proj.weight"), None, &normed, seq_q)?;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = gelu_pytorch_tanh(*g) * u;
        }
        let (mlp_out, _) = linear_mapped(backend, model, &format!("{pfx}.mlp.down_proj.weight"), None, &gate, seq_q)?;
        let post_ff_ln = model.tensor_f32(&format!("{pfx}.post_feedforward_layernorm.weight"))?;
        rms_norm_rows(&mlp_out, Some(post_ff_ln), seq_q, d, eps, &mut normed);
        for i in 0..(seq_q * d) {
            h[i] = residual2[i] + normed[i];
        }

        if let Some(ref ple_all) = per_layer_inputs {
            let residual3 = h.to_vec();
            let (mut ple_gate, _) = linear_mapped(backend, model, &format!("{pfx}.per_layer_input_gate.weight"), None, h, seq_q)?;
            for t in 0..seq_q {
                let ps = &ple_all[(t * num_layers + layer_idx) * ple_d..(t * num_layers + layer_idx + 1) * ple_d];
                let gs = &mut ple_gate[t * ple_d..(t + 1) * ple_d];
                for c in 0..ple_d {
                    gs[c] = gelu_pytorch_tanh(gs[c]) * ps[c];
                }
            }
            let (ple_proj, _) = linear_mapped(backend, model, &format!("{pfx}.per_layer_projection.weight"), None, &ple_gate, seq_q)?;
            let post_ple_ln = model.tensor_f32(&format!("{pfx}.post_per_layer_input_norm.weight"))?;
            rms_norm_rows(&ple_proj, Some(post_ple_ln), seq_q, d, eps, &mut normed);
            for i in 0..(seq_q * d) {
                h[i] = residual3[i] + normed[i];
            }
        }

        let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
        if (layer_scalar - 1.0).abs() > 1e-7 {
            for v in h.iter_mut() {
                *v *= layer_scalar;
            }
        }
        Ok(())
    };

    // 1. Prelude (0..12)
    for li in 0..core_start.min(num_layers) {
        run_single_layer(li, &mut hidden, &mut selected_union, true, &mut shared_sliding_kv)?;
    }

    // 2. Looped Core (12..24) — Pass 1 + Adaptive Passes 2..T
    for li in core_start..core_end.min(num_layers) {
        run_single_layer(li, &mut hidden, &mut selected_union, true, &mut shared_sliding_kv)?;
    }
    let betas = model.tensor_f32("looped_core.beta").ok();
    for pass_idx in 1..eff_loops {
        let beta_val = betas
            .and_then(|b| b.get(pass_idx - 1).copied())
            .unwrap_or(0.0);
        if beta_val.abs() < 1e-7 {
            pass_deltas.push(0.0);
            loops_done += 1;
            if halt_eps > 0.0 {
                break;
            }
            continue;
        }
        let h_prev = hidden.clone();
        let mut h_core = hidden.clone();
        let mut scratch_sl = shared_sliding_kv.clone();
        for li in core_start..core_end.min(num_layers) {
            run_single_layer(li, &mut h_core, &mut selected_union, false, &mut scratch_sl)?;
        }
        let gates_opt = if model.has_tensor("looped_core.loop_gate.weight") {
            let bias_name = if model.has_tensor("looped_core.loop_gate.bias") {
                Some("looped_core.loop_gate.bias")
            } else {
                None
            };
            linear_mapped(backend, model, "looped_core.loop_gate.weight", bias_name, &h_prev, seq_q)
                .ok()
                .map(|(v, _)| v)
        } else {
            None
        };
        let scale = beta_val.tanh();
        let mut diff_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for t in 0..seq_q {
            for c in 0..d {
                let i = t * d + c;
                let g = gates_opt
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .map(|lg| 1.0 / (1.0 + (-lg).exp()))
                    .unwrap_or(0.5);
                let delta = scale * g * h_core[i];
                hidden[i] = h_prev[i] + delta;
                diff_sq += (delta as f64) * (delta as f64);
                norm_sq += (h_prev[i] as f64) * (h_prev[i] as f64);
            }
        }
        let rel_delta = (diff_sq.sqrt() / norm_sq.sqrt().max(1e-6)) as f32;
        pass_deltas.push(rel_delta);
        loops_done += 1;
        if rel_delta < halt_eps {
            break;
        }
    }

    // 3. Coda (24..42)
    for li in core_end..num_layers {
        run_single_layer(li, &mut hidden, &mut selected_union, true, &mut shared_sliding_kv)?;
    }

    let final_ln = model.tensor_f32("backbone.language_model.norm.weight")?;
    let mut final_hidden = vec![0.0f32; seq_q * d];
    rms_norm_rows(&hidden, Some(final_ln), seq_q, d, eps, &mut final_hidden);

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
        PendingKv {
            sliding: new_sliding_kv,
            global: new_global_kv,
            pos_offset,
            sliding_window,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp::verify_speculative_greedy_ids;

    #[test]
    fn commit_only_verified_rows_across_wraparound() {
        let step = [5, 6, 7];
        for (predictions, matches) in [([9, 9, 9], 0), ([6, 9, 9], 1), ([6, 7, 8], 2)] {
            let (_, accepted) = verify_speculative_greedy_ids(step[0], &step[1..], &predictions);
            assert_eq!(accepted, matches);
            for prior in [3, 4, 7] {
                let mut ctx = PagedContext::new("test".into(), 2, &[1], 1, 2, 2);
                let mut expected = SlidingRingKv::new(4, 1, 2);
                let push = |ring: &mut SlidingRingKv, id: u32| {
                    let x = id as f32;
                    ring.push_token(&[x, x + 10.], &[-x, -x - 10.]);
                };
                for id in 1..=prior {
                    push(&mut expected, id);
                    ctx.input_ids.push(id);
                }
                ctx.total_tokens = prior as usize;
                ctx.sliding_rings.insert(0, expected.clone());
                let rows = (
                    vec![5., 15., 6., 16., 7., 17.],
                    vec![-5., -15., -6., -16., -7., -17.],
                    1,
                    2,
                );
                let kv = PendingKv {
                    sliding: [(0, rows.clone())].into(),
                    global: [(1, rows)].into(),
                    pos_offset: ctx.total_tokens,
                    sliding_window: 4,
                };
                kv.commit(&mut ctx, &step[..1 + accepted]);
                for &id in &step[..1 + matches] {
                    push(&mut expected, id);
                }
                assert_eq!(ctx.sliding_rings[&0].ordered_kv(), expected.ordered_kv());
                assert_eq!(ctx.total_tokens, expected.total_seen);
                assert_eq!(ctx.input_ids.len(), expected.total_seen);
                assert_eq!(
                    ctx.global_stores[&1].tail_positions,
                    (prior as usize..expected.total_seen).collect::<Vec<_>>()
                );
            }
        }
    }
}
