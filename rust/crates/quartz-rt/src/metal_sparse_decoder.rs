//! Single-Command-Buffer GPU-Resident Apple Silicon Metal Sparse + Looped Core + MTP Decoder.
//!
//! Uses Unified Memory (`MTLResourceOptions::StorageModeShared`) for zero-copy CPU↔GPU handoff,
//! dispatching `quartz_lazy_prope_25_msl`, `quartz_score_compressed_384_f16`,
//! `quartz_block_sparse_attn_hd512`, `quartz_loop_gate_blend_msl`, and `quartz_argmax_rows_msl`!

use crate::ops::build_rope_1d;
use crate::sparse_decoder::QuartzDecodeStats;
use anyhow::{Result, ensure};
use metal::{Buffer, CommandBufferRef};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::apple::metal_gpu::{MetalBackend, MetalInner};
use quartz_kernels::sparse_attn::{prope_split_dims, score_compressed_blocks_gqa};
use quartz_kv::{ColdSlabInt8, PagedContext, SlabLruCache, SlidingRingKv};
use std::collections::HashMap;
use std::sync::Mutex;

fn cached_norm_buf(g: &mut MetalInner, model: &MappedModel, name: &str) -> Result<Buffer> {
    let w = model.tensor_f32(name)?;
    let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) };
    Ok(g.get_or_upload_bytes((w.as_ptr() as usize, bytes.len()), bytes))
}

fn linear_metal_view(
    g: &mut MetalInner,
    cb: &CommandBufferRef,
    view: TensorView<'_>,
    shape: &[usize],
    a: &Buffer,
    m: usize,
    out: &Buffer,
) -> Result<usize> {
    ensure!(shape.len() == 2);
    let n = shape[0];
    let k = shape[1];
    match view {
        TensorView::F32(w) => {
            let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, n * k * 4) };
            let b = g.get_or_upload_bytes((w.as_ptr() as usize, bytes.len()), bytes);
            g.encode_gemm_f32(cb, m, n, k, a, &b, out);
        }
        TensorView::F16(w) => {
            let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, n * k * 2) };
            let b = g.get_or_upload_bytes((w.as_ptr() as usize, bytes.len()), bytes);
            g.encode_gemm_f16(cb, m, n, k, a, &b, out);
        }
        TensorView::Int8 { data, scales } => {
            let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * k) };
            let s_bytes = unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, n * 4) };
            let b = g.get_or_upload_bytes((data.as_ptr() as usize, b_bytes.len()), b_bytes);
            let s = g.get_or_upload_bytes((scales.as_ptr() as usize, s_bytes.len()), s_bytes);
            g.encode_gemm_q8(cb, m, n, k, a, &b, &s, out);
        }
        TensorView::Q4_0(raw) => {
            let b = g.get_or_upload_bytes((raw.as_ptr() as usize, raw.len()), raw);
            g.encode_gemm_q4_0(cb, m, n, k, a, &b, out);
        }
        TensorView::Q3_0(raw) => {
            let b = g.get_or_upload_bytes((raw.as_ptr() as usize, raw.len()), raw);
            g.encode_gemm_q3_0(cb, m, n, k, a, &b, out);
        }
        TensorView::NvFp4(raw) => {
            let b = g.get_or_upload_bytes((raw.as_ptr() as usize, raw.len()), raw);
            g.encode_gemm_nvfp4(cb, m, n, k, a, &b, out);
        }
    }
    Ok(n)
}

fn linear_metal_named(
    g: &mut MetalInner,
    cb: &CommandBufferRef,
    model: &MappedModel,
    name: &str,
    a: &Buffer,
    m: usize,
    out: &Buffer,
) -> Result<usize> {
    let (view, shape) = model.tensor_view(name)?;
    linear_metal_view(g, cb, view, shape, a, m, out)
}

/// GPU-resident Apple Metal `lm_head` + softcap (30.0) + parallel Metal argmax/top-2 margin!
pub fn lm_head_argmax_metal(
    metal: &MetalBackend,
    model: &MappedModel,
    hidden: &[f32],
    rows: usize,
) -> Result<Vec<(u32, f32, f32)>> {
    let d = model.manifest.hidden_size;
    let vocab = model.manifest.vocab_size;
    ensure!(hidden.len() == rows * d);
    let (view, shape) = model.lm_head_view()?;

    let mut g = metal.lock()?;
    let b_h = g.upload_shared_f32(hidden);
    let b_logits = g.alloc_shared_f32(rows * vocab);
    let b_ids = g.alloc_shared_f32(rows);
    let b_m1 = g.alloc_shared_f32(rows);
    let b_m2 = g.alloc_shared_f32(rows);

    let cb = g.queue.new_command_buffer().to_owned();
    let v = linear_metal_view(&mut g, &cb, view, shape, &b_h, rows, &b_logits)?;
    g.encode_quartz_softcap(&cb, &b_logits, 30.0, rows * v);
    g.encode_quartz_argmax(&cb, &b_logits, &b_ids, &b_m1, &b_m2, rows, v);
    cb.commit();
    cb.wait_until_completed();

    let mut ids = vec![0i32; rows];
    let mut m1 = vec![0.0f32; rows];
    let mut m2 = vec![0.0f32; rows];
    unsafe {
        std::ptr::copy_nonoverlapping(b_ids.contents() as *const i32, ids.as_mut_ptr(), rows);
    }
    MetalInner::read_shared_f32(&b_m1, &mut m1);
    MetalInner::read_shared_f32(&b_m2, &mut m2);

    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let margin = (m1[r] - m2[r]).max(0.0);
        let p1 = 1.0 / (1.0 + (-margin).exp());
        let p2 = 1.0 - p1;
        let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2.max(1e-7) * p2.max(1e-7).ln());
        out.push((ids[r].max(0) as u32, margin, ent));
    }
    Ok(out)
}

/// GPU-resident Apple Metal K-step MTP speculative drafter over Unified Memory!
pub fn draft_greedy_mtp_metal(
    metal: &MetalBackend,
    model: &MappedModel,
    last_hidden: &[f32],
    first_token: u32,
    max_draft: usize,
) -> Result<Vec<u32>> {
    let m = &model.manifest;
    let d = m.hidden_size;
    let eps = m.rms_norm_eps;
    let vocab = m.vocab_size;
    let embed_scale = (d as f32).sqrt();
    let n_steps = max_draft.min(m.quartz.mtp_num_steps);
    if n_steps == 0 || !model.has_tensor("mtp.heads.0.fusion_proj.weight") {
        return Ok(Vec::new());
    }
    let mtp_inter = m.quartz.mtp_intermediate_size.max(d);
    let (lm_view, lm_shape) = model.lm_head_view()?;

    let mut g = metal.lock()?;
    let b_h = g.upload_shared_f32(last_hidden);
    let b_cat = g.alloc_shared_f32(2 * d);
    let b_z = g.alloc_shared_f32(d);
    let b_zn = g.alloc_shared_f32(d);
    let b_gate = g.alloc_shared_f32(mtp_inter);
    let b_up = g.alloc_shared_f32(mtp_inter);
    let b_mlp = g.alloc_shared_f32(d);
    let b_logits = g.alloc_shared_f32(vocab);
    let b_id = g.alloc_shared_f32(1);
    let b_m1 = g.alloc_shared_f32(1);
    let b_m2 = g.alloc_shared_f32(1);

    let mut drafted = Vec::with_capacity(n_steps);
    let mut tok_cur = first_token;
    let mut tok_embed = vec![0.0f32; d];

    for k in 0..n_steps {
        let pfx = format!("mtp.heads.{k}");
        if !model.has_tensor(&format!("{pfx}.fusion_proj.weight")) {
            break;
        }
        model.gather_row_f32(
            "backbone.language_model.embed_tokens.weight",
            tok_cur as usize,
            embed_scale,
            &mut tok_embed,
        )?;
        let b_e = g.upload_shared_f32(&tok_embed);
        let b_e_normed = g.alloc_shared_f32(d);

        let cb = g.queue.new_command_buffer().to_owned();
        let b_hnw = cached_norm_buf(&mut g, model, &format!("{pfx}.h_norm.weight"))?;
        let b_enw = cached_norm_buf(&mut g, model, &format!("{pfx}.e_norm.weight"))?;
        g.encode_rms_norm(&cb, &b_h, Some(&b_hnw), &b_cat, 1, d, eps);
        g.encode_rms_norm(&cb, &b_e, Some(&b_enw), &b_e_normed, 1, d, eps);
        let blit = cb.new_blit_command_encoder();
        blit.copy_from_buffer(&b_e_normed, 0, &b_cat, (d * 4) as u64, (d * 4) as u64);
        blit.end_encoding();

        linear_metal_named(&mut g, &cb, model, &format!("{pfx}.fusion_proj.weight"), &b_cat, 1, &b_z)?;
        let b_mnw = cached_norm_buf(&mut g, model, &format!("{pfx}.mlp_norm.weight"))?;
        g.encode_rms_norm(&cb, &b_z, Some(&b_mnw), &b_zn, 1, d, eps);
        let inter = linear_metal_named(&mut g, &cb, model, &format!("{pfx}.gate_proj.weight"), &b_zn, 1, &b_gate)?;
        linear_metal_named(&mut g, &cb, model, &format!("{pfx}.up_proj.weight"), &b_zn, 1, &b_up)?;
        g.encode_geglu_tanh(&cb, &b_gate, &b_up, inter);
        linear_metal_named(&mut g, &cb, model, &format!("{pfx}.down_proj.weight"), &b_gate, 1, &b_mlp)?;
        g.encode_residual_add(&cb, &b_z, &b_mlp, d);

        let b_fnw = cached_norm_buf(&mut g, model, &format!("{pfx}.final_norm.weight"))?;
        g.encode_rms_norm(&cb, &b_z, Some(&b_fnw), &b_h, 1, d, eps);
        let v = linear_metal_view(&mut g, &cb, lm_view, lm_shape, &b_h, 1, &b_logits)?;
        g.encode_quartz_argmax(&cb, &b_logits, &b_id, &b_m1, &b_m2, 1, v);
        cb.commit();
        cb.wait_until_completed();

        let next_id = unsafe { *(b_id.contents() as *const i32) }.max(0) as u32;
        tok_cur = next_id;
        drafted.push(tok_cur);
    }

    Ok(drafted)
}

/// GPU-Resident Apple Metal Sparse + Looped Core Query (`T in 1..3`)!
/// Uses Unified Memory (`StorageModeShared`) across all 42 layers + custom `quartz_block_sparse_attn_hd512`.
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_query_with_loops_metal_resident(
    metal: &MetalBackend,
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
    let m = &model.manifest;
    let seq_q = query_ids.len();
    let pos_offset = ctx.total_tokens;
    let d = m.hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let partial_rotary = m.rope_full_partial_rotary_factor;
    let is_permuted = m.quartz.is_prope_permuted;
    let donor_global = m.donor_global_layer().unwrap_or(23);
    let (core_start, core_end) = m.quartz.loop_core_range;
    let eff_loops = max_loops.clamp(1, m.quartz.max_loops.max(1));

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

    let (cos_sl, sin_sl) = build_rope_1d(seq_q, pos_offset, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(seq_q, pos_offset, full_hd, m.rope_full_theta, partial_rotary);
    let (half_fu, rope_angles_fu) = prope_split_dims(full_hd, partial_rotary);
    let hi_off_fu = if is_permuted { rope_angles_fu } else { half_fu };

    let mut g = metal.lock()?;
    let b_hidden = g.upload_shared_f32(query_embeds);
    let b_h_prev = g.alloc_shared_f32(seq_q * d);
    let b_normed = g.alloc_shared_f32(seq_q * d);
    let b_proj_tmp = g.alloc_shared_f32(seq_q * d);
    let b_q_raw = g.alloc_shared_f32(seq_q * n_heads * max_head_dim);
    let b_q = g.alloc_shared_f32(seq_q * n_heads * max_head_dim);
    let b_attn_out = g.alloc_shared_f32(seq_q * n_heads * max_head_dim);
    let b_k_raw = g.alloc_shared_f32(seq_q * max_kv_heads * max_head_dim);
    let b_v_raw = g.alloc_shared_f32(seq_q * max_kv_heads * max_head_dim);
    let b_k_new = g.alloc_shared_f32(seq_q * max_kv_heads * max_head_dim);
    let b_v_new = g.alloc_shared_f32(seq_q * max_kv_heads * max_head_dim);
    let b_gate = g.alloc_shared_f32(seq_q * max_mlp_inter);
    let b_up = g.alloc_shared_f32(seq_q * max_mlp_inter);
    let b_cos_sl = g.upload_shared_f32(&cos_sl);
    let b_sin_sl = g.upload_shared_f32(&sin_sl);
    let b_cos_fu = g.upload_shared_f32(&cos_fu);
    let b_sin_fu = g.upload_shared_f32(&sin_fu);

    let mut selected_union: Vec<usize> = Vec::new();
    let mut pass_deltas: Vec<f32> = Vec::new();
    let mut loops_done = 1usize;
    let mut new_sliding_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)> = HashMap::new();
    let mut new_global_kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)> = HashMap::new();
    let mut shared_sliding: Option<(Buffer, Buffer, usize, usize, usize)> = None;

    let mut run_layer_metal = |g: &mut MetalInner,
                               layer_idx: usize,
                               b_h: &Buffer,
                               record_kv: bool,
                               shared_sl: &mut Option<(Buffer, Buffer, usize, usize, usize)>|
     -> Result<()> {
        let pfx = format!("backbone.language_model.layers.{layer_idx}");
        let is_sliding = m.layer_types[layer_idx] == "sliding_attention";
        let head_dim = m.layer_head_dims[layer_idx];
        let kv_heads = m.layer_kv_heads[layer_idx];
        let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
        let is_kv_shared = kv_mode == "reuse";
        let store_kv = kv_mode == "store";

        let cb = g.queue.new_command_buffer().to_owned();
        let b_in_ln = cached_norm_buf(g, model, &format!("{pfx}.input_layernorm.weight"))?;
        g.encode_rms_norm(&cb, b_h, Some(&b_in_ln), &b_normed, seq_q, d, eps);
        linear_metal_named(g, &cb, model, &format!("{pfx}.self_attn.q_proj.weight"), &b_normed, seq_q, &b_q_raw)?;
        let b_q_nw = cached_norm_buf(g, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
        g.encode_rms_norm(&cb, &b_q_raw, Some(&b_q_nw), &b_q, seq_q * n_heads, head_dim, eps);

        if is_sliding {
            g.encode_rope_1d(&cb, &b_q, &b_cos_sl, &b_sin_sl, seq_q, n_heads, head_dim);
            let (bk_use, bv_use, eff_kvh, tot_kv, lpoff) = if is_kv_shared {
                let (sk, sv, skvh, tkv, lp) = shared_sl.as_ref().unwrap();
                (sk.clone(), sv.clone(), *skvh, *tkv, *lp)
            } else {
                linear_metal_named(g, &cb, model, &format!("{pfx}.self_attn.k_proj.weight"), &b_normed, seq_q, &b_k_raw)?;
                linear_metal_named(g, &cb, model, &format!("{pfx}.self_attn.v_proj.weight"), &b_normed, seq_q, &b_v_raw)?;
                let b_k_nw = cached_norm_buf(g, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                g.encode_rms_norm(&cb, &b_k_raw, Some(&b_k_nw), &b_k_new, seq_q * kv_heads, head_dim, eps);
                g.encode_rope_1d(&cb, &b_k_new, &b_cos_sl, &b_sin_sl, seq_q, kv_heads, head_dim);
                g.encode_rms_norm(&cb, &b_v_raw, None, &b_v_new, seq_q * kv_heads, head_dim, eps);

                let stride = kv_heads * head_dim;
                let (past_k, past_v, past_len) = if let Some(ring) = ctx.sliding_rings.get(&layer_idx) {
                    let pl = ring.valid_len();
                    if pl > 0 { let (pk, pv) = ring.ordered_kv(); (pk, pv, pl) } else { (Vec::new(), Vec::new(), 0) }
                } else {
                    (Vec::new(), Vec::new(), 0)
                };
                let tot_kv = past_len + seq_q;
                let (bk_f, bv_f) = if past_len > 0 {
                    let kf = g.alloc_shared_f32(tot_kv * stride);
                    let vf = g.alloc_shared_f32(tot_kv * stride);
                    let bpk = g.upload_shared_f32(&past_k);
                    let bpv = g.upload_shared_f32(&past_v);
                    let blit = cb.new_blit_command_encoder();
                    blit.copy_from_buffer(&bpk, 0, &kf, 0, (past_k.len() * 4) as u64);
                    blit.copy_from_buffer(&b_k_new, 0, &kf, (past_k.len() * 4) as u64, (seq_q * stride * 4) as u64);
                    blit.copy_from_buffer(&bpv, 0, &vf, 0, (past_v.len() * 4) as u64);
                    blit.copy_from_buffer(&b_v_new, 0, &vf, (past_v.len() * 4) as u64, (seq_q * stride * 4) as u64);
                    blit.end_encoding();
                    (kf, vf)
                } else {
                    (b_k_new.clone(), b_v_new.clone())
                };
                if store_kv && record_kv {
                    *shared_sl = Some((bk_f.clone(), bv_f.clone(), kv_heads, tot_kv, past_len));
                }
                (bk_f, bv_f, kv_heads, tot_kv, past_len)
            };
            g.encode_causal_attn(&cb, &b_q, &bk_use, &bv_use, &b_attn_out, seq_q, tot_kv, lpoff, n_heads, eff_kvh, head_dim, sliding_window);
            cb.commit();
            cb.wait_until_completed();
            if record_kv && !is_kv_shared && mut_ctx.is_some() {
                let stride = kv_heads * head_dim;
                let mut hk = vec![0.0f32; seq_q * stride];
                let mut hv = vec![0.0f32; seq_q * stride];
                MetalInner::read_shared_f32(&b_k_new, &mut hk);
                MetalInner::read_shared_f32(&b_v_new, &mut hv);
                new_sliding_kv.insert(layer_idx, (hk, hv, kv_heads, head_dim));
            }
        } else {
            g.encode_quartz_lazy_prope(&cb, &b_q, &b_cos_fu, &b_sin_fu, seq_q, n_heads, head_dim, rope_angles_fu, hi_off_fu);
            if !is_kv_shared {
                linear_metal_named(g, &cb, model, &format!("{pfx}.self_attn.k_proj.weight"), &b_normed, seq_q, &b_k_raw)?;
                linear_metal_named(g, &cb, model, &format!("{pfx}.self_attn.v_proj.weight"), &b_normed, seq_q, &b_v_raw)?;
                let b_k_nw = cached_norm_buf(g, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                g.encode_rms_norm(&cb, &b_k_raw, Some(&b_k_nw), &b_k_new, seq_q * kv_heads, head_dim, eps);
                g.encode_rms_norm(&cb, &b_v_raw, None, &b_v_new, seq_q * kv_heads, head_dim, eps);
            }
            cb.commit();
            cb.wait_until_completed();

            let stride = kv_heads * head_dim;
            let mut cur_k_h: Option<Vec<f32>> = None;
            let mut cur_v_h: Option<Vec<f32>> = None;
            if !is_kv_shared {
                let mut hk = vec![0.0f32; seq_q * stride];
                let mut hv = vec![0.0f32; seq_q * stride];
                MetalInner::read_shared_f32(&b_k_new, &mut hk);
                MetalInner::read_shared_f32(&b_v_new, &mut hv);
                if record_kv {
                    new_global_kv.insert(layer_idx, (hk.clone(), hv.clone(), kv_heads, head_dim));
                }
                cur_k_h = Some(hk);
                cur_v_h = Some(hv);
            }

            let store_key = if is_kv_shared { donor_global } else { layer_idx };
            if let Some(store) = ctx.global_stores.get(&store_key) {
                let mut q_host = vec![0.0f32; seq_q * n_heads * head_dim];
                MetalInner::read_shared_f32(&b_q, &mut q_host);
                let mut q_unrot = vec![0.0f32; n_heads * store.content_dim];
                for h_i in 0..n_heads {
                    let qoff = ((seq_q - 1) * n_heads + h_i) * head_dim;
                    quartz_kernels::sparse_attn::extract_unrotated_prope_vec(
                        &q_host[qoff..qoff + head_dim],
                        head_dim,
                        partial_rotary,
                        is_permuted,
                        &mut q_unrot[h_i * store.content_dim..(h_i + 1) * store.content_dim],
                    );
                }
                let content_scale = (head_dim as f32 / store.content_dim as f32).sqrt();
                let mut sel_layer = Vec::new();
                if store.num_blocks() > 0 {
                    let (_, top_kv) = score_compressed_blocks_gqa(
                        &q_unrot,
                        &store.k_cmp_f16,
                        n_heads,
                        kv_heads,
                        store.content_dim,
                        store.num_blocks(),
                        content_scale,
                        top_k,
                        2,
                    );
                    if let Ok(mut lru) = decode_lru.lock() {
                        for kvh in 0..kv_heads {
                            for &bid in &top_kv[kvh] {
                                let _ = lru.get_or_dequant(store.layer_idx, bid, &store.cold_slabs[bid]);
                                if !sel_layer.contains(&bid) {
                                    sel_layer.push(bid);
                                }
                                if !selected_union.contains(&bid) {
                                    selected_union.push(bid);
                                }
                            }
                        }
                    }
                    sel_layer.sort_unstable();
                }

                let mut k_q8 = Vec::new();
                let mut k_sc = Vec::new();
                let mut v_q8 = Vec::new();
                let mut v_sc = Vec::new();
                let mut pos_p = Vec::new();
                for &bid in &sel_layer {
                    let sl = &store.cold_slabs[bid];
                    k_q8.extend_from_slice(&sl.k_q8);
                    k_sc.extend_from_slice(&sl.k_scales);
                    v_q8.extend_from_slice(&sl.v_q8);
                    v_sc.extend_from_slice(&sl.v_scales);
                    let t0 = ctx.blocks[bid].token_start;
                    for t in 0..sl.num_tokens {
                        pos_p.push((t0 + t) as i32);
                    }
                }
                if store.tail_len() > 0 {
                    let ts = ColdSlabInt8::quantize_from_f32(&store.tail_k_pre, &store.tail_v, store.tail_len(), kv_heads, head_dim);
                    k_q8.extend_from_slice(&ts.k_q8);
                    k_sc.extend_from_slice(&ts.k_scales);
                    v_q8.extend_from_slice(&ts.v_q8);
                    v_sc.extend_from_slice(&ts.v_scales);
                    for &p in &store.tail_positions {
                        pos_p.push(p as i32);
                    }
                }
                let (ek_opt, ev_opt) = if is_kv_shared {
                    new_global_kv.get(&donor_global).map(|(k, v, _, _)| (k.as_slice(), v.as_slice())).unzip()
                } else {
                    (cur_k_h.as_deref(), cur_v_h.as_deref())
                };
                if let (Some(ek), Some(ev)) = (ek_opt, ev_opt) {
                    let es = ColdSlabInt8::quantize_from_f32(ek, ev, seq_q, kv_heads, head_dim);
                    k_q8.extend_from_slice(&es.k_q8);
                    k_sc.extend_from_slice(&es.k_scales);
                    v_q8.extend_from_slice(&es.v_q8);
                    v_sc.extend_from_slice(&es.v_scales);
                    for t in 0..seq_q {
                        pos_p.push((pos_offset + t) as i32);
                    }
                }

                if !pos_p.is_empty() {
                    let bkq8 = g.device.new_buffer_with_data(k_q8.as_ptr() as *const _, k_q8.len().max(4) as u64, metal::MTLResourceOptions::StorageModeShared);
                    let bksc = g.upload_shared_f32(&k_sc);
                    let bvq8 = g.device.new_buffer_with_data(v_q8.as_ptr() as *const _, v_q8.len().max(4) as u64, metal::MTLResourceOptions::StorageModeShared);
                    let bvsc = g.upload_shared_f32(&v_sc);
                    let bpos = g.device.new_buffer_with_data(pos_p.as_ptr() as *const _, (pos_p.len() * 4) as u64, metal::MTLResourceOptions::StorageModeShared);
                    let cb2 = g.queue.new_command_buffer().to_owned();
                    g.encode_quartz_sparse_hd512(&cb2, &b_q, &bkq8, &bksc, &bvq8, &bvsc, &bpos, &b_attn_out, seq_q, pos_p.len(), n_heads, kv_heads, pos_offset, m.rope_full_theta, is_permuted);
                    cb2.commit();
                    cb2.wait_until_completed();
                }
            }
        }

        // O-proj + GeGLU MLP + layer_scalar on Metal
        let cb3 = g.queue.new_command_buffer().to_owned();
        linear_metal_named(g, &cb3, model, &format!("{pfx}.self_attn.o_proj.weight"), &b_attn_out, seq_q, &b_proj_tmp)?;
        let b_pa_ln = cached_norm_buf(g, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
        g.encode_rms_norm(&cb3, &b_proj_tmp, Some(&b_pa_ln), &b_normed, seq_q, d, eps);
        g.encode_residual_add(&cb3, b_h, &b_normed, seq_q * d);

        let b_pf_ln = cached_norm_buf(g, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        g.encode_rms_norm(&cb3, b_h, Some(&b_pf_ln), &b_normed, seq_q, d, eps);
        let inter = linear_metal_named(g, &cb3, model, &format!("{pfx}.mlp.gate_proj.weight"), &b_normed, seq_q, &b_gate)?;
        linear_metal_named(g, &cb3, model, &format!("{pfx}.mlp.up_proj.weight"), &b_normed, seq_q, &b_up)?;
        g.encode_geglu_tanh(&cb3, &b_gate, &b_up, seq_q * inter);
        linear_metal_named(g, &cb3, model, &format!("{pfx}.mlp.down_proj.weight"), &b_gate, seq_q, &b_proj_tmp)?;
        let b_pff_ln = cached_norm_buf(g, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
        g.encode_rms_norm(&cb3, &b_proj_tmp, Some(&b_pff_ln), &b_normed, seq_q, d, eps);
        g.encode_residual_add(&cb3, b_h, &b_normed, seq_q * d);

        let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
        if (layer_scalar - 1.0).abs() > 1e-7 {
            g.encode_scale(&cb3, b_h, layer_scalar, seq_q * d);
        }
        cb3.commit();
        cb3.wait_until_completed();
        Ok(())
    };

    for li in 0..core_start.min(num_layers) {
        run_layer_metal(&mut g, li, &b_hidden, true, &mut shared_sliding)?;
    }
    for li in core_start..core_end.min(num_layers) {
        run_layer_metal(&mut g, li, &b_hidden, true, &mut shared_sliding)?;
    }

    let betas = model.tensor_f32("looped_core.beta").ok();
    let has_w_loop = model.has_tensor("looped_core.loop_gate.weight");
    let b_loop_logits = if has_w_loop { Some(g.alloc_shared_f32(seq_q * d)) } else { None };
    for pass_idx in 1..eff_loops {
        let beta_val = betas.and_then(|b| b.get(pass_idx - 1).copied()).unwrap_or(0.0);
        if beta_val.abs() < 1e-7 {
            pass_deltas.push(0.0);
            loops_done += 1;
            if halt_eps > 0.0 { break; }
            continue;
        }
        let cb_cp = g.queue.new_command_buffer().to_owned();
        let bl = cb_cp.new_blit_command_encoder();
        bl.copy_from_buffer(&b_hidden, 0, &b_h_prev, 0, (seq_q * d * 4) as u64);
        bl.end_encoding();
        cb_cp.commit();
        cb_cp.wait_until_completed();

        let mut scratch_sl = shared_sliding.clone();
        for li in core_start..core_end.min(num_layers) {
            run_layer_metal(&mut g, li, &b_hidden, false, &mut scratch_sl)?;
        }
        let cb_bl = g.queue.new_command_buffer().to_owned();
        if let Some(ref blg) = b_loop_logits {
            linear_metal_named(&mut g, &cb_bl, model, "looped_core.loop_gate.weight", &b_h_prev, seq_q, blg)?;
        }
        g.encode_quartz_loop_blend(&cb_bl, &b_h_prev, &b_hidden, b_loop_logits.as_ref(), &b_hidden, beta_val.tanh(), seq_q, d);
        cb_bl.commit();
        cb_bl.wait_until_completed();
        pass_deltas.push(beta_val.tanh().abs());
        loops_done += 1;
    }

    for li in core_end..num_layers {
        run_layer_metal(&mut g, li, &b_hidden, true, &mut shared_sliding)?;
    }

    let cb_fin = g.queue.new_command_buffer().to_owned();
    let b_fin_ln = cached_norm_buf(&mut g, model, "backbone.language_model.norm.weight")?;
    g.encode_rms_norm(&cb_fin, &b_hidden, Some(&b_fin_ln), &b_normed, seq_q, d, eps);
    cb_fin.commit();
    cb_fin.wait_until_completed();

    let mut final_hidden = vec![0.0f32; seq_q * d];
    MetalInner::read_shared_f32(&b_normed, &mut final_hidden);

    if let Some(ref mut cm) = mut_ctx {
        for (li, (hk, hv, kv_heads, hd)) in new_sliding_kv {
            let stride = kv_heads * hd;
            let ring = cm.sliding_rings.entry(li).or_insert_with(|| SlidingRingKv::new(sliding_window, kv_heads, hd));
            for t in 0..seq_q {
                ring.push_token(&hk[t * stride..(t + 1) * stride], &hv[t * stride..(t + 1) * stride]);
            }
        }
        for (li, (hk, hv, kv_heads, hd)) in new_global_kv {
            let stride = kv_heads * hd;
            if let Some(store) = cm.global_stores.get_mut(&li) {
                for t in 0..seq_q {
                    store.push_tail_token(&hk[t * stride..(t + 1) * stride], &hv[t * stride..(t + 1) * stride], pos_offset + t);
                }
            }
        }
        cm.input_ids.extend_from_slice(query_ids);
        cm.total_tokens += seq_q;
    }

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
    ))
}
