//! 100% GPU-resident CUDA System-2 `lm_head` projection, fused GPU argmax/top-2 margin,
//! and K-step Multi-Token Prediction (MTP) speculative drafter.
//!
//! Lazily uploads `lm_head` FP16 weights to VRAM ONLY on the first System-2 call —
//! preserving 0 `lm_head` page faults & 0 VRAM overhead on System-1 `/v1/decide` servers!

use crate::cuda_decoder::{TempGpuAllocs, cached_norm_w, linear_device};
use anyhow::{Result, ensure};
use half::f16;
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::cuda::{CudaBackend, CudaSession, dequant_q4_0_to_f16_bits, dequant_q8_to_f16_bits};
use std::ffi::c_void;

/// Project `d_hidden [rows, D]` -> `d_logits [rows, V]` on GPU using cuBLAS FP16 Tensor Cores,
/// lazily caching the isolated `lm_head` shard weight in VRAM on first System-2 call!
pub fn project_lm_head_device(
    sess: &mut CudaSession<'_>,
    model: &MappedModel,
    d_hidden: *const c_void,
    rows: usize,
    d_logits_out: *mut c_void,
) -> Result<usize> {
    let (view, shape) = model.lm_head_view()?;
    ensure!(shape.len() == 2, "lm_head must be 2D, got {:?}", shape);
    let vocab = shape[0];
    let d = shape[1];

    // Direct-Quant Warp-GEMV for lm_head (rows in 1..=4):
    // Saves 3.55x GDDR7 traffic on Q4_0 (360 MiB vs 1.34 GiB FP16!) and 2.0x on INT8!
    if rows >= 1 && rows <= 4 && d % 32 == 0 {
        match view {
            TensorView::Int8 { data, scales } => {
                let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
                let d_w = sess.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
                let d_s = sess.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
                sess.quartz_gemv_q8_m1to4(d_hidden, d_w, d_s, d_logits_out, rows, vocab, d)?;
                return Ok(vocab);
            }
            TensorView::Q4_0(raw) => {
                let (d_pk, d_sc) = sess.cached_q4_0_split(raw, vocab, d)?;
                sess.quartz_gemv_q4_0_m1to4(d_hidden, d_pk, d_sc, d_logits_out, rows, vocab, d)?;
                return Ok(vocab);
            }
            _ => {}
        }
    }

    let d_b = match view {
        TensorView::F16(w) => {
            let key = (w.as_ptr() as usize, vocab * d * 2);
            sess.cached_weight_f16(key, vocab, d, Vec::new, Some(w))?
        }
        TensorView::F32(w) => {
            let key = (w.as_ptr() as usize, vocab * d * 4);
            sess.cached_weight_f16(
                key,
                vocab,
                d,
                || w.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
                None,
            )?
        }
        TensorView::Int8 { data, scales } => {
            let key = (data.as_ptr() as usize, vocab * d);
            sess.cached_weight_f16(key, vocab, d, || dequant_q8_to_f16_bits(vocab, d, data, scales), None)?
        }
        TensorView::Q4_0(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, vocab, d, || dequant_q4_0_to_f16_bits(vocab, d, raw), None)?
        }
        TensorView::Q3_0(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, vocab, d, || quartz_kernels::cuda::dequant_q3_0_to_f16_bits(vocab, d, raw), None)?
        }
        TensorView::NvFp4(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, vocab, d, || quartz_kernels::cuda::dequant_nvfp4_to_f16_bits(vocab, d, raw), None)?
        }
    };
    sess.linear_device_f16tc(rows, vocab, d, d_hidden, d_b, d_logits_out)?;
    Ok(vocab)
}

/// GPU-resident `lm_head` + softcap (30.0) + parallel GPU argmax + top-2 margin/entropy!
/// Transfers only `rows * 12` bytes back to CPU instead of `rows * 1.05 MB`!
pub fn lm_head_argmax_cuda(
    cuda: &CudaBackend,
    model: &MappedModel,
    hidden: &[f32], // [rows, D]
    rows: usize,
) -> Result<Vec<(u32, f32, f32)>> {
    let d = model.manifest.hidden_size;
    let vocab = model.manifest.vocab_size;
    ensure!(hidden.len() == rows * d);

    let mut sess = cuda.lock_session()?;
    let mut allocs = TempGpuAllocs::new();
    let res = (|| -> Result<Vec<(u32, f32, f32)>> {
        let d_h = allocs.alloc_f32(&mut sess, rows * d)?;
        let d_logits = allocs.alloc_f32(&mut sess, rows * vocab)?;
        let d_ids = allocs.alloc_i32(&mut sess, rows)?;
        let d_m1 = allocs.alloc_f32(&mut sess, rows)?;
        let d_m2 = allocs.alloc_f32(&mut sess, rows)?;

        sess.copy_h2d_f32(d_h, hidden)?;
        let v = project_lm_head_device(&mut sess, model, d_h, rows, d_logits)?;
        sess.quartz_softcap_tanh(d_logits, 30.0, rows * v)?;
        sess.quartz_argmax_rows(d_logits, d_ids, d_m1, d_m2, rows, v)?;

        let mut ids = vec![0i32; rows];
        let mut m1 = vec![0.0f32; rows];
        let mut m2 = vec![0.0f32; rows];
        sess.copy_d2h_i32(&mut ids, d_ids)?;
        sess.copy_d2h_f32(&mut m1, d_m1)?;
        sess.copy_d2h_f32(&mut m2, d_m2)?;

        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let margin = (m1[r] - m2[r]).max(0.0);
            let p1 = 1.0 / (1.0 + (-margin).exp());
            let p2 = 1.0 - p1;
            let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2.max(1e-7) * p2.max(1e-7).ln());
            out.push((ids[r].max(0) as u32, margin, ent));
        }
        Ok(out)
    })();
    allocs.free_all(&mut sess);
    res
}

/// 100% GPU-resident K-step Multi-Token Prediction (MTP) speculative drafter!
/// Keeps `h_cur`, `concat`, `z`, `gate`, `up`, and `logits` in VRAM across all `K` draft steps,
/// transferring only `4 bytes` (the drafted `u32` token ID) back per step!
pub fn draft_greedy_mtp_cuda(
    cuda: &CudaBackend,
    model: &MappedModel,
    last_hidden: &[f32], // [D]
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

    let mut sess = cuda.lock_session()?;
    let mut allocs = TempGpuAllocs::new();
    let res = (|| -> Result<Vec<u32>> {
        let d_h = allocs.alloc_f32(&mut sess, d)?;
        let d_e = allocs.alloc_f32(&mut sess, d)?;
        let d_cat = allocs.alloc_f32(&mut sess, 2 * d)?;
        let d_z = allocs.alloc_f32(&mut sess, d)?;
        let d_zn = allocs.alloc_f32(&mut sess, d)?;
        let d_gate = allocs.alloc_f32(&mut sess, mtp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, mtp_inter)?;
        let d_mlp = allocs.alloc_f32(&mut sess, d)?;
        let d_logits = allocs.alloc_f32(&mut sess, vocab)?;
        let d_id = allocs.alloc_i32(&mut sess, 1)?;
        let d_m1 = allocs.alloc_f32(&mut sess, 1)?;
        let d_m2 = allocs.alloc_f32(&mut sess, 1)?;

        sess.copy_h2d_f32(d_h, last_hidden)?;

        let mut drafted = Vec::with_capacity(n_steps);
        let mut tok_cur = first_token;
        let mut tok_embed = vec![0.0f32; d];
        let mut id_host = [0i32; 1];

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
            sess.copy_h2d_f32(d_e, &tok_embed)?;

            let d_hnw = cached_norm_w(&mut sess, model, &format!("{pfx}.h_norm.weight"))?;
            let d_enw = cached_norm_w(&mut sess, model, &format!("{pfx}.e_norm.weight"))?;
            sess.rms_norm(d_h, Some(d_hnw), d_cat, 1, d, eps)?;
            let d_cat_hi = unsafe { (d_cat as *mut f32).add(d) as *mut c_void };
            sess.rms_norm(d_e, Some(d_enw), d_cat_hi, 1, d, eps)?;

            linear_device(&mut sess, model, &format!("{pfx}.fusion_proj.weight"), d_cat, 1, d_z)?;

            let d_mnw = cached_norm_w(&mut sess, model, &format!("{pfx}.mlp_norm.weight"))?;
            sess.rms_norm(d_z, Some(d_mnw), d_zn, 1, d, eps)?;
            let inter = linear_device(&mut sess, model, &format!("{pfx}.gate_proj.weight"), d_zn, 1, d_gate)?;
            linear_device(&mut sess, model, &format!("{pfx}.up_proj.weight"), d_zn, 1, d_up)?;
            sess.geglu_tanh_inplace(d_gate, d_up, inter)?;
            linear_device(&mut sess, model, &format!("{pfx}.down_proj.weight"), d_gate, 1, d_mlp)?;
            sess.residual_add(d_z, d_mlp, d)?;

            let d_fnw = cached_norm_w(&mut sess, model, &format!("{pfx}.final_norm.weight"))?;
            sess.rms_norm(d_z, Some(d_fnw), d_h, 1, d, eps)?;

            let v = project_lm_head_device(&mut sess, model, d_h, 1, d_logits)?;
            sess.quartz_argmax_rows(d_logits, d_id, d_m1, d_m2, 1, v)?;
            sess.copy_d2h_i32(&mut id_host, d_id)?;
            tok_cur = id_host[0].max(0) as u32;
            drafted.push(tok_cur);
        }
        Ok(drafted)
    })();
    allocs.free_all(&mut sess);
    res
}
