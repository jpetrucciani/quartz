use crate::decoder::{CachedLayerKv, DecoderDebugTrace};
use crate::ops::build_rope_1d;
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::cuda::{CudaBackend, CudaSession, dequant_q4_0_to_f16_bits};
use half::f16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// Zero-`cudaMalloc` / Zero-`cudaFree` bump-pointer arena backed by `CudaSession::ensure_scratch_arena`.
/// Eliminates ~23 WDDM `cudaMalloc`+`cudaFree` calls (~15 ms!) on every System-1 `/v1/decide` request!
pub(crate) struct ScratchArena {
    base: *mut u8,
    offset: usize,
    cap: usize,
}

impl ScratchArena {
    pub(crate) fn new(sess: &mut CudaSession<'_>, total_bytes: usize) -> Result<Self> {
        let base = sess.ensure_scratch_arena(total_bytes)? as *mut u8;
        Ok(Self {
            base,
            offset: 0,
            cap: total_bytes,
        })
    }

    pub(crate) fn alloc_f32(&mut self, len: usize) -> Result<*mut c_void> {
        let bytes = len.max(1) * 4;
        let aligned = bytes.next_multiple_of(256);
        ensure!(self.offset + aligned <= self.cap, "ScratchArena overflow ({} + {} > {})", self.offset, aligned, self.cap);
        let ptr = unsafe { self.base.add(self.offset) as *mut c_void };
        self.offset += aligned;
        Ok(ptr)
    }

    pub(crate) fn alloc_i32(&mut self, len: usize) -> Result<*mut c_void> {
        self.alloc_f32(len)
    }
}

/// Tracks temporary device allocations and frees them cleanly even on early error return.
pub(crate) struct TempGpuAllocs {
    ptrs: Vec<*mut c_void>,
}

impl TempGpuAllocs {
    pub(crate) fn new() -> Self {
        Self { ptrs: Vec::new() }
    }

    pub(crate) fn alloc_f32(&mut self, sess: &mut CudaSession<'_>, len: usize) -> Result<*mut c_void> {
        let p = sess.alloc_f32(len)?;
        self.ptrs.push(p);
        Ok(p)
    }

    pub(crate) fn alloc_i32(&mut self, sess: &mut CudaSession<'_>, len: usize) -> Result<*mut c_void> {
        let p = sess.alloc_i32(len)?;
        self.ptrs.push(p);
        Ok(p)
    }

    pub(crate) fn alloc_bytes(&mut self, sess: &mut CudaSession<'_>, bytes: usize) -> Result<*mut c_void> {
        let p = sess.alloc_bytes(bytes)?;
        self.ptrs.push(p);
        Ok(p)
    }

    pub(crate) fn free_all(mut self, sess: &mut CudaSession<'_>) {
        for p in self.ptrs.drain(..) {
            sess.free(p);
        }
    }
}

pub(crate) fn cached_norm_w(sess: &mut CudaSession<'_>, model: &MappedModel, name: &str) -> Result<*const c_void> {
    let w = model.tensor_f32(name)?;
    Ok(sess.cached_f32((w.as_ptr() as usize, w.len() * 4), w)? as *const c_void)
}

pub(crate) fn try_cached_embed_i8(
    sess: &mut CudaSession<'_>,
    model: &MappedModel,
    name: &str,
) -> Result<Option<(*const c_void, *const c_void)>> {
    let Ok((view, shape)) = model.tensor_view(name) else {
        return Ok(None);
    };
    if shape.len() != 2 {
        return Ok(None);
    }
    match view {
        TensorView::Int8 { data, scales } => {
            let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
            let d_i8 = sess.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
            let d_sc = sess.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
            Ok(Some((d_i8 as *const c_void, d_sc as *const c_void)))
        }
        _ => Ok(None),
    }
}

pub(crate) fn linear_device(
    sess: &mut CudaSession<'_>,
    model: &MappedModel,
    weight_name: &str,
    d_x: *const c_void,
    m: usize,
    d_out: *mut c_void,
) -> Result<usize> {
    let (view, shape) = model.tensor_view(weight_name)?;
    ensure!(shape.len() == 2, "Expected 2D weight for {weight_name}");
    let n = shape[0];
    let k = shape[1];

    // Fast-path for memory-bandwidth-bound decode & short prefix-cached suffixes (M in 1..=16):
    // Read raw INT8 (2x less BW) or Q4_0 (3.55x less BW) weights directly from GDDR7 with exact F32 activations!
    if m >= 1 && m <= 16 && k % 32 == 0 {
        match view {
            TensorView::Int8 { data, scales } => {
                let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
                let d_w = sess.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
                let d_s = sess.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
                let mut off = 0usize;
                while off < m {
                    let chunk = (m - off).min(4);
                    let dx_c = unsafe { (d_x as *const f32).add(off * k) as *const c_void };
                    let do_c = unsafe { (d_out as *mut f32).add(off * n) as *mut c_void };
                    sess.quartz_gemv_q8_m1to4(dx_c, d_w, d_s, do_c, chunk, n, k)?;
                    off += chunk;
                }
                return Ok(n);
            }
            TensorView::Q4_0(raw) => {
                let (d_pk, d_sc) = sess.cached_q4_0_split(raw, n, k)?;
                let mut off = 0usize;
                while off < m {
                    let chunk = (m - off).min(4);
                    let dx_c = unsafe { (d_x as *const f32).add(off * k) as *const c_void };
                    let do_c = unsafe { (d_out as *mut f32).add(off * n) as *mut c_void };
                    sess.quartz_gemv_q4_0_m1to4(dx_c, d_pk, d_sc, do_c, chunk, n, k)?;
                    off += chunk;
                }
                return Ok(n);
            }
            _ => {}
        }
    }

    let d_b = match view {
        TensorView::F16(w) => {
            let key = (w.as_ptr() as usize, n * k * 2);
            sess.cached_weight_f16(key, n, k, Vec::new, Some(w))?
        }
        TensorView::F32(w) => {
            let key = (w.as_ptr() as usize, n * k * 4);
            sess.cached_weight_f16(
                key,
                n,
                k,
                || w.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
                None,
            )?
        }
        TensorView::Int8 { data, scales } => {
            sess.linear_device_q8_f16tc_scratch(m, n, k, d_x, data, scales, d_out)?;
            return Ok(n);
        }
        TensorView::Q4_0(raw) if k % 32 == 0 => {
            sess.linear_device_q4_0_f16tc_scratch(m, n, k, d_x, raw, d_out)?;
            return Ok(n);
        }
        TensorView::Q4_0(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, n, k, || dequant_q4_0_to_f16_bits(n, k, raw), None)?
        }
        TensorView::Q3_0(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, n, k, || quartz_kernels::cuda::dequant_q3_0_to_f16_bits(n, k, raw), None)?
        }
        TensorView::NvFp4(raw) if k % 16 == 0 => {
            sess.linear_device_nvfp4_f16tc_scratch(m, n, k, d_x, raw, d_out)?;
            return Ok(n);
        }
        TensorView::NvFp4(raw) => {
            let key = (raw.as_ptr() as usize, raw.len());
            sess.cached_weight_f16(key, n, k, || quartz_kernels::cuda::dequant_nvfp4_to_f16_bits(n, k, raw), None)?
        }
    };
    sess.linear_device_f16tc(m, n, k, d_x, d_b, d_out)?;
    Ok(n)
}

/// 100% GPU-resident Gemma 4 decoder (works identically for E2B 35L and E4B 42L!).
/// Activations stay in GPU VRAM across all layers — only 1 H2D at layer 0 and 1 D2H at the end.
#[allow(clippy::too_many_arguments)]
pub fn run_gemma4_decoder_cuda_resident(
    cuda: &CudaBackend,
    model: &MappedModel,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
    pos_offset: usize,
    past_kvs: Option<&[Option<CachedLayerKv>]>,
    capture_kvs: bool,
    record_layers: &[usize],
) -> Result<(Vec<f32>, Option<Vec<Option<CachedLayerKv>>>, DecoderDebugTrace)> {
    let m = &model.manifest;
    let seq_len = llm_input_ids.len();
    let total_kv_len = pos_offset + seq_len;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    ensure!(inputs_embeds.len() == seq_len * d, "inputs_embeds shape mismatch");

    let ple_total_dim = num_layers * ple_d;
    let ple_embed_scale = (ple_d as f32).sqrt();
    let ple_is_i8 = ple_d > 0
        && matches!(
            model.tensor_view("backbone.language_model.embed_tokens_per_layer.weight"),
            Ok((TensorView::Int8 { .. }, _))
        );
    // Only pre-gather PLE on CPU when embed_tokens_per_layer is not INT8 GPU-gatherable!
    let token_ple_host: Option<Vec<f32>> = if ple_d > 0 && !ple_is_i8 {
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

    let sliding_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(1);

    // Find max MLP intermediate size (accounts for double-wide KV-shared layers in E2B/E4B)
    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        let name = format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight");
        if let Ok((_, shape)) = model.tensor_view(&name) {
            if !shape.is_empty() {
                max_mlp_inter = max_mlp_inter.max(shape[0]);
            }
        }
    }

    let (cos_sl, sin_sl) = build_rope_1d(seq_len, pos_offset, sliding_head_dim, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(
        seq_len,
        pos_offset,
        full_head_dim,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    let mut sess = cuda.lock_session()?;

    let res = (|| -> Result<(Vec<f32>, Option<Vec<Option<CachedLayerKv>>>, DecoderDebugTrace)> {
        // Compute exact total scratch bytes ONCE -> 0 `cudaMalloc` / 0 `cudaFree` on warm `/v1/decide`!
        let f32_sz = |n: usize| (n.max(1) * 4).next_multiple_of(256);
        let max_kv_elems = total_kv_len * max_kv_heads * max_head_dim;
        let mut total_arena_bytes = 0usize;
        total_arena_bytes += f32_sz(seq_len * d) * 3; // hidden, normed, proj_tmp
        total_arena_bytes += f32_sz(seq_len * n_heads * max_head_dim) * 3; // q_raw, q, attn_out
        total_arena_bytes += f32_sz(seq_len * max_kv_heads * max_head_dim) * 4; // k_raw, v_raw, k_new, v_new
        total_arena_bytes += f32_sz(max_kv_elems) * 6; // k_full, v_full + up to 2 shared KV pairs (sliding + full)
        total_arena_bytes += f32_sz(seq_len * max_mlp_inter) * 2; // gate, up
        total_arena_bytes += f32_sz(cos_sl.len()) * 2 + f32_sz(cos_fu.len()) * 2;
        if ple_d > 0 {
            total_arena_bytes += f32_sz(seq_len * ple_total_dim) * 3 + f32_sz(seq_len * ple_d);
        }
        let mut arena = ScratchArena::new(&mut sess, total_arena_bytes)?;

        // Allocate reusable device buffers directly from the persistent VRAM arena (0 cudaMalloc!)
        let d_hidden = arena.alloc_f32(seq_len * d)?;
        let d_normed = arena.alloc_f32(seq_len * d)?;
        let d_proj_tmp = arena.alloc_f32(seq_len * d)?;

        let d_q_raw = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;
        let d_q = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;
        let d_attn_out = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;

        let d_k_raw = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_v_raw = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_k_new = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_v_new = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_k_full = arena.alloc_f32(max_kv_elems)?;
        let d_v_full = arena.alloc_f32(max_kv_elems)?;

        let d_gate = arena.alloc_f32(seq_len * max_mlp_inter)?;
        let d_up = arena.alloc_f32(seq_len * max_mlp_inter)?;

        let d_cos_sl = arena.alloc_f32(cos_sl.len())?;
        let d_sin_sl = arena.alloc_f32(sin_sl.len())?;
        let d_cos_fu = arena.alloc_f32(cos_fu.len())?;
        let d_sin_fu = arena.alloc_f32(sin_fu.len())?;
        sess.copy_h2d_f32(d_cos_sl, &cos_sl)?;
        sess.copy_h2d_f32(d_sin_sl, &sin_sl)?;
        sess.copy_h2d_f32(d_cos_fu, &cos_fu)?;
        sess.copy_h2d_f32(d_sin_fu, &sin_fu)?;

        // Upload initial inputs_embeds ONCE!
        sess.copy_h2d_f32(d_hidden, inputs_embeds)?;

        // Compute Per-Layer Embeddings (PLE) entirely on GPU (GPU INT8 gather + fused scale+norm+combine!)
        let d_ple_all: Option<*mut c_void> = if ple_d > 0 {
            let d_tok_ple = arena.alloc_f32(seq_len * ple_total_dim)?;
            let d_proj_ple = arena.alloc_f32(seq_len * ple_total_dim)?;
            let d_ple_out = arena.alloc_f32(seq_len * ple_total_dim)?;
            if let Some((d_pe_i8, d_pe_sc)) = try_cached_embed_i8(
                &mut sess,
                model,
                "backbone.language_model.embed_tokens_per_layer.weight",
            )? {
                let ids_i32: Vec<i32> = llm_input_ids.iter().map(|&t| t as i32).collect();
                sess.copy_h2d_i32(d_q_raw, &ids_i32)?;
                sess.gather_i8_rows_f32(d_q_raw, d_pe_i8, d_pe_sc, d_tok_ple, ple_embed_scale, seq_len, ple_total_dim)?;
            } else if let Some(ref tok_ple) = token_ple_host {
                sess.copy_h2d_f32(d_tok_ple, tok_ple)?;
            }
            let out_dim = linear_device(
                &mut sess,
                model,
                "backbone.language_model.per_layer_model_projection.weight",
                d_hidden,
                seq_len,
                d_proj_ple,
            )?;
            ensure!(out_dim == ple_total_dim);
            let d_ple_nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            sess.ple_init_scale_norm_combine(
                d_proj_ple,
                d_ple_nw,
                d_tok_ple,
                d_ple_out,
                (d as f32).powf(-0.5),
                seq_len * num_layers,
                ple_d,
                eps,
            )?;
            Some(d_ple_out)
        } else {
            None
        };
        let d_ple_gate = if ple_d > 0 {
            Some(arena.alloc_f32(seq_len * ple_d)?)
        } else {
            None
        };

        // Shared KV device buffers (at most 2: sliding + full)
        let mut shared_kv_dev: HashMap<&str, (*mut c_void, *mut c_void, usize, usize)> = HashMap::new();
        let mut captured_kvs: Option<Vec<Option<CachedLayerKv>>> = if capture_kvs {
            Some(vec![None; num_layers])
        } else {
            None
        };
        let mut trace = DecoderDebugTrace {
            layer_outputs: HashMap::new(),
        };

        for layer_idx in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{layer_idx}");
            let layer_type = m.layer_types[layer_idx].as_str();
            let is_sliding = layer_type == "sliding_attention";
            let head_dim = m.layer_head_dims[layer_idx];
            let kv_heads = m.layer_kv_heads[layer_idx];
            let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
            let is_kv_shared = kv_mode == "reuse";
            let store_kv = kv_mode == "store";

            let (d_cos, d_sin) = if is_sliding {
                (d_cos_sl as *const c_void, d_sin_sl as *const c_void)
            } else {
                (d_cos_fu as *const c_void, d_sin_fu as *const c_void)
            };

            // 1. Self-Attention
            let d_in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, seq_len, d, eps)?;

            let q_dim = linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_len, d_q_raw)?;
            ensure!(q_dim == n_heads * head_dim);
            let d_q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, seq_len * n_heads, head_dim, eps)?;
            sess.apply_rope_1d(d_q, d_cos, d_sin, seq_len, n_heads, head_dim)?;

            let (d_k_use, d_v_use, eff_kv_heads): (*const c_void, *const c_void, usize) = if is_kv_shared {
                let &(sk, sv, skvh, shd) = shared_kv_dev
                    .get(layer_type)
                    .ok_or_else(|| anyhow::anyhow!("Layer {layer_idx} missing shared KV for {layer_type}"))?;
                ensure!(shd == head_dim);
                (sk as *const c_void, sv as *const c_void, skvh)
            } else {
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_len, d_k_raw)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_len, d_v_raw)?;
                let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_len * kv_heads, head_dim, eps)?;
                sess.apply_rope_1d(d_k_new, d_cos, d_sin, seq_len, kv_heads, head_dim)?;
                sess.rms_norm(d_v_raw, None, d_v_new, seq_len * kv_heads, head_dim, eps)?;

                let kv_stride = kv_heads * head_dim;
                let (d_k_src, d_v_src): (*const c_void, *const c_void) = if let Some(past_slice) = past_kvs {
                    if let Some(ref pkv) = past_slice[layer_idx] {
                        let past_elems = pkv.k.len();
                        let cur_elems = seq_len * kv_stride;
                        sess.copy_h2d_f32(d_k_full, &pkv.k)?;
                        sess.copy_d2d_f32(unsafe { (d_k_full as *mut f32).add(past_elems) as *mut c_void }, d_k_new, cur_elems)?;
                        sess.copy_h2d_f32(d_v_full, &pkv.v)?;
                        sess.copy_d2d_f32(unsafe { (d_v_full as *mut f32).add(past_elems) as *mut c_void }, d_v_new, cur_elems)?;
                        (d_k_full as *const c_void, d_v_full as *const c_void)
                    } else {
                        (d_k_new as *const c_void, d_v_new as *const c_void)
                    }
                } else {
                    (d_k_new as *const c_void, d_v_new as *const c_void)
                };

                let tot_elems = total_kv_len * kv_stride;
                if let Some(ref mut cap) = captured_kvs {
                    let mut hk = vec![0.0f32; tot_elems];
                    let mut hv = vec![0.0f32; tot_elems];
                    sess.copy_d2h_f32(&mut hk, d_k_src)?;
                    sess.copy_d2h_f32(&mut hv, d_v_src)?;
                    cap[layer_idx] = Some(CachedLayerKv {
                        k: hk,
                        v: hv,
                        kv_heads,
                        head_dim,
                    });
                }

                if store_kv {
                    let sk = arena.alloc_f32(tot_elems)?;
                    let sv = arena.alloc_f32(tot_elems)?;
                    sess.copy_d2d_f32(sk, d_k_src, tot_elems)?;
                    sess.copy_d2d_f32(sv, d_v_src, tot_elems)?;
                    shared_kv_dev.insert(layer_type, (sk, sv, kv_heads, head_dim));
                    (sk as *const c_void, sv as *const c_void, kv_heads)
                } else {
                    (d_k_src, d_v_src, kv_heads)
                }
            };

            let sw = if is_sliding { sliding_window } else { 0 };
            sess.causal_gqa_attn(
                d_q,
                d_k_use,
                d_v_use,
                d_attn_out,
                seq_len,
                total_kv_len,
                pos_offset,
                n_heads,
                eff_kv_heads,
                head_dim,
                sw,
            )?;

            linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_len, d_proj_tmp)?;
            let d_post_attn_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, seq_len, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_len * d)?;

            // 2. MLP (GeGLU tanh)
            let d_pre_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_pre_ff_ln), d_normed, seq_len, d, eps)?;
            let mlp_inter = linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_len, d_gate)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_len, d_up)?;
            sess.geglu_tanh_inplace(d_gate, d_up, seq_len * mlp_inter)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_len, d_proj_tmp)?;
            let d_post_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, seq_len, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_len * d)?;

            // 3. Per-Layer Embedding (PLE) Gated Residual Injection + Fused Layer Scalar!
            let layer_scalar = model
                .tensor_f32(&format!("{pfx}.layer_scalar"))
                .map(|s| s[0])
                .unwrap_or(1.0);
            if let (Some(d_ple), Some(d_pg)) = (d_ple_all, d_ple_gate) {
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_len, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, seq_len, num_layers, layer_idx, ple_d)?;
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_len, d_proj_tmp)?;
                let d_post_ple_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, d_post_ple_ln, layer_scalar, seq_len, d, eps)?;
            } else if (layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_hidden, layer_scalar, seq_len * d)?;
            }

            if record_layers.contains(&layer_idx) {
                let mut h_dbg = vec![0.0f32; seq_len * d];
                sess.copy_d2h_f32(&mut h_dbg, d_hidden)?;
                trace.layer_outputs.insert(layer_idx, h_dbg);
            }
        }

        // Final RMSNorm + single D2H transfer!
        let d_final_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        sess.rms_norm(d_hidden, Some(d_final_ln), d_normed, seq_len, d, eps)?;
        let mut final_hidden = vec![0.0f32; seq_len * d];
        sess.copy_d2h_f32(&mut final_hidden, d_normed)?;
        sess.sync()?;

        Ok((final_hidden, captured_kvs, trace))
    })();

    res
}

/// True packed multi-request GPU-resident CUDA Gemma 4 decoder!
/// Packs `B` independent requests (with lengths `seq_lens[0..B]`, `total_tokens = sum(seq_lens)`)
/// into ONE contiguous `[total_tokens, d]` device pass so ALL 35/42 decoder layers read the
/// 5–8 GiB weights ONCE across all `B` requests simultaneously, using block-diagonal packed
/// causal GQA/MQA attention (`causal_gqa_attn_packed`) and per-request local 1D RoPE.
pub fn run_gemma4_decoder_cuda_packed(
    cuda: &CudaBackend,
    model: &MappedModel,
    req_llm_ids: &[&[u32]],
    req_embeds: &[&[f32]],
) -> Result<Vec<Vec<f32>>> {
    ensure!(req_llm_ids.len() == req_embeds.len() && !req_llm_ids.is_empty());
    let m = &model.manifest;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;

    let seq_lens: Vec<usize> = req_llm_ids.iter().map(|ids| ids.len()).collect();
    let total_tokens: usize = seq_lens.iter().sum();
    ensure!(total_tokens > 0, "Empty packed batch");

    let mut packed_embeds = Vec::with_capacity(total_tokens * d);
    let mut packed_ids_i32 = Vec::with_capacity(total_tokens);
    for (ids, emb) in req_llm_ids.iter().zip(req_embeds.iter()) {
        ensure!(emb.len() == ids.len() * d, "Packed inputs_embeds shape mismatch");
        packed_embeds.extend_from_slice(emb);
        for &tok_id in *ids {
            packed_ids_i32.push(tok_id as i32);
        }
    }

    let ple_total_dim = num_layers * ple_d;
    let ple_embed_scale = (ple_d as f32).sqrt();
    let ple_is_i8 = ple_d > 0
        && matches!(
            model.tensor_view("backbone.language_model.embed_tokens_per_layer.weight"),
            Ok((TensorView::Int8 { .. }, _))
        );
    let token_ple_host: Option<Vec<f32>> = if ple_d > 0 && !ple_is_i8 {
        let mut buf = vec![0.0f32; total_tokens * ple_total_dim];
        let mut t = 0usize;
        for ids in req_llm_ids {
            for &tok_id in *ids {
                model.gather_row_f32(
                    "backbone.language_model.embed_tokens_per_layer.weight",
                    tok_id as usize,
                    ple_embed_scale,
                    &mut buf[t * ple_total_dim..(t + 1) * ple_total_dim],
                )?;
                t += 1;
            }
        }
        Some(buf)
    } else {
        None
    };

    let sliding_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(1);

    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        let name = format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight");
        if let Ok((_, shape)) = model.tensor_view(&name) {
            if !shape.is_empty() {
                max_mlp_inter = max_mlp_inter.max(shape[0]);
            }
        }
    }

    // Build concatenated per-request local 1D RoPE tables (each request starts at pos 0)
    let mut cos_sl = Vec::with_capacity(total_tokens * sliding_head_dim);
    let mut sin_sl = Vec::with_capacity(total_tokens * sliding_head_dim);
    let mut cos_fu = Vec::with_capacity(total_tokens * full_head_dim);
    let mut sin_fu = Vec::with_capacity(total_tokens * full_head_dim);
    for &sl in &seq_lens {
        let (cs, ss) = build_rope_1d(sl, 0, sliding_head_dim, m.rope_sliding_theta, 1.0);
        cos_sl.extend_from_slice(&cs);
        sin_sl.extend_from_slice(&ss);
        let (cf, sf) = build_rope_1d(sl, 0, full_head_dim, m.rope_full_theta, m.rope_full_partial_rotary_factor);
        cos_fu.extend_from_slice(&cf);
        sin_fu.extend_from_slice(&sf);
    }

    let mut sess = cuda.lock_session()?;

    let packed_out: Result<Vec<f32>> = (|| {
        // Zero-cudaMalloc / Zero-cudaFree bump-pointer arena (saves ~15ms per packed S1 batch!)
        let f32_sz = |n: usize| (n.max(1) * 4).next_multiple_of(256);
        let max_kv_elems = total_tokens * max_kv_heads * max_head_dim;
        let mut total_arena_bytes = 0usize;
        total_arena_bytes += f32_sz(total_tokens * d) * 3; // hidden, normed, proj_tmp
        total_arena_bytes += f32_sz(total_tokens); // seg_starts
        total_arena_bytes += f32_sz(total_tokens * n_heads * max_head_dim) * 3; // q_raw, q, attn_out
        total_arena_bytes += f32_sz(max_kv_elems) * 8; // k_raw, v_raw, k_new, v_new + up to 2 shared KV pairs (sliding + full)
        total_arena_bytes += f32_sz(total_tokens * max_mlp_inter) * 2; // gate, up
        total_arena_bytes += f32_sz(cos_sl.len()) * 2 + f32_sz(cos_fu.len()) * 2;
        if ple_d > 0 {
            total_arena_bytes += f32_sz(total_tokens * ple_total_dim) * 3 + f32_sz(total_tokens * ple_d);
        }
        let mut arena = ScratchArena::new(&mut sess, total_arena_bytes)?;

        let d_hidden = arena.alloc_f32(total_tokens * d)?;
        let d_normed = arena.alloc_f32(total_tokens * d)?;
        let d_proj_tmp = arena.alloc_f32(total_tokens * d)?;

        let d_q_raw = arena.alloc_f32(total_tokens * n_heads * max_head_dim)?;
        let d_q = arena.alloc_f32(total_tokens * n_heads * max_head_dim)?;
        let d_attn_out = arena.alloc_f32(total_tokens * n_heads * max_head_dim)?;

        let d_k_raw = arena.alloc_f32(total_tokens * max_kv_heads * max_head_dim)?;
        let d_v_raw = arena.alloc_f32(total_tokens * max_kv_heads * max_head_dim)?;
        let d_k_new = arena.alloc_f32(total_tokens * max_kv_heads * max_head_dim)?;
        let d_v_new = arena.alloc_f32(total_tokens * max_kv_heads * max_head_dim)?;

        let d_gate = arena.alloc_f32(total_tokens * max_mlp_inter)?;
        let d_up = arena.alloc_f32(total_tokens * max_mlp_inter)?;

        let d_cos_sl = arena.alloc_f32(cos_sl.len())?;
        let d_sin_sl = arena.alloc_f32(sin_sl.len())?;
        let d_cos_fu = arena.alloc_f32(cos_fu.len())?;
        let d_sin_fu = arena.alloc_f32(sin_fu.len())?;
        sess.copy_h2d_f32(d_cos_sl, &cos_sl)?;
        sess.copy_h2d_f32(d_sin_sl, &sin_sl)?;
        sess.copy_h2d_f32(d_cos_fu, &cos_fu)?;
        sess.copy_h2d_f32(d_sin_fu, &sin_fu)?;
        sess.copy_h2d_f32(d_hidden, &packed_embeds)?;

        let d_ple_all: Option<*mut c_void> = if ple_d > 0 {
            let d_tok_ple = arena.alloc_f32(total_tokens * ple_total_dim)?;
            let d_proj_ple = arena.alloc_f32(total_tokens * ple_total_dim)?;
            let d_ple_out = arena.alloc_f32(total_tokens * ple_total_dim)?;
            if let Some((d_pe_i8, d_pe_sc)) = try_cached_embed_i8(
                &mut sess,
                model,
                "backbone.language_model.embed_tokens_per_layer.weight",
            )? {
                sess.copy_h2d_i32(d_q_raw, &packed_ids_i32)?;
                sess.gather_i8_rows_f32(d_q_raw, d_pe_i8, d_pe_sc, d_tok_ple, ple_embed_scale, total_tokens, ple_total_dim)?;
            } else if let Some(ref tok_ple) = token_ple_host {
                sess.copy_h2d_f32(d_tok_ple, tok_ple)?;
            }
            let out_dim = linear_device(
                &mut sess,
                model,
                "backbone.language_model.per_layer_model_projection.weight",
                d_hidden,
                total_tokens,
                d_proj_ple,
            )?;
            ensure!(out_dim == ple_total_dim);
            let d_ple_nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            sess.ple_init_scale_norm_combine(
                d_proj_ple,
                d_ple_nw,
                d_tok_ple,
                d_ple_out,
                (d as f32).powf(-0.5),
                total_tokens * num_layers,
                ple_d,
                eps,
            )?;
            Some(d_ple_out)
        } else {
            None
        };
        let d_ple_gate = if ple_d > 0 {
            Some(arena.alloc_f32(total_tokens * ple_d)?)
        } else {
            None
        };

        let mut shared_kv_dev: HashMap<&str, (*mut c_void, *mut c_void, usize, usize)> = HashMap::new();

        for layer_idx in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{layer_idx}");
            let layer_type = m.layer_types[layer_idx].as_str();
            let is_sliding = layer_type == "sliding_attention";
            let head_dim = m.layer_head_dims[layer_idx];
            let kv_heads = m.layer_kv_heads[layer_idx];
            let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
            let is_kv_shared = kv_mode == "reuse";
            let store_kv = kv_mode == "store";

            let (d_cos, d_sin) = if is_sliding {
                (d_cos_sl as *const c_void, d_sin_sl as *const c_void)
            } else {
                (d_cos_fu as *const c_void, d_sin_fu as *const c_void)
            };

            let d_in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, total_tokens, d, eps)?;

            let q_dim = linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, total_tokens, d_q_raw)?;
            ensure!(q_dim == n_heads * head_dim);
            let d_q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, total_tokens * n_heads, head_dim, eps)?;
            sess.apply_rope_1d(d_q, d_cos, d_sin, total_tokens, n_heads, head_dim)?;

            let (d_k_use, d_v_use, eff_kv_heads): (*const c_void, *const c_void, usize) = if is_kv_shared {
                let &(sk, sv, skvh, shd) = shared_kv_dev
                    .get(layer_type)
                    .ok_or_else(|| anyhow::anyhow!("Layer {layer_idx} missing shared KV for {layer_type}"))?;
                ensure!(shd == head_dim);
                (sk as *const c_void, sv as *const c_void, skvh)
            } else {
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, total_tokens, d_k_raw)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, total_tokens, d_v_raw)?;
                let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, total_tokens * kv_heads, head_dim, eps)?;
                sess.apply_rope_1d(d_k_new, d_cos, d_sin, total_tokens, kv_heads, head_dim)?;
                sess.rms_norm(d_v_raw, None, d_v_new, total_tokens * kv_heads, head_dim, eps)?;

                if store_kv {
                    let tot_elems = total_tokens * kv_heads * head_dim;
                    let sk = arena.alloc_f32(tot_elems)?;
                    let sv = arena.alloc_f32(tot_elems)?;
                    sess.copy_d2d_f32(sk, d_k_new, tot_elems)?;
                    sess.copy_d2d_f32(sv, d_v_new, tot_elems)?;
                    shared_kv_dev.insert(layer_type, (sk, sv, kv_heads, head_dim));
                    (sk as *const c_void, sv as *const c_void, kv_heads)
                } else {
                    (d_k_new as *const c_void, d_v_new as *const c_void, kv_heads)
                }
            };

            let sw = if is_sliding { sliding_window } else { 0 };
            // Dispatch per-request contiguous slices into the exact same FP16 TC Flash Attention kernel as C=1
            // -> 10x faster than packed F32 attention AND near-0.0000 parity vs C=1!
            let mut seg_off = 0usize;
            for &sl in &seq_lens {
                let dq_seg = unsafe { (d_q as *const f32).add(seg_off * n_heads * head_dim) as *const c_void };
                let dk_seg = unsafe { (d_k_use as *const f32).add(seg_off * eff_kv_heads * head_dim) as *const c_void };
                let dv_seg = unsafe { (d_v_use as *const f32).add(seg_off * eff_kv_heads * head_dim) as *const c_void };
                let do_seg = unsafe { (d_attn_out as *mut f32).add(seg_off * n_heads * head_dim) as *mut c_void };
                sess.causal_gqa_attn(
                    dq_seg,
                    dk_seg,
                    dv_seg,
                    do_seg,
                    sl,
                    sl,
                    0,
                    n_heads,
                    eff_kv_heads,
                    head_dim,
                    sw,
                )?;
                seg_off += sl;
            }

            linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, total_tokens, d_proj_tmp)?;
            let d_post_attn_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, total_tokens, d, eps)?;
            sess.residual_add(d_hidden, d_normed, total_tokens * d)?;

            let d_pre_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_pre_ff_ln), d_normed, total_tokens, d, eps)?;
            let mlp_inter = linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, total_tokens, d_gate)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, total_tokens, d_up)?;
            sess.geglu_tanh_inplace(d_gate, d_up, total_tokens * mlp_inter)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, total_tokens, d_proj_tmp)?;
            let d_post_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
            sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, total_tokens, d, eps)?;
            sess.residual_add(d_hidden, d_normed, total_tokens * d)?;

            let layer_scalar = model
                .tensor_f32(&format!("{pfx}.layer_scalar"))
                .map(|s| s[0])
                .unwrap_or(1.0);
            if let (Some(d_ple), Some(d_pg)) = (d_ple_all, d_ple_gate) {
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, total_tokens, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, total_tokens, num_layers, layer_idx, ple_d)?;
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, total_tokens, d_proj_tmp)?;
                let d_post_ple_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, d_post_ple_ln, layer_scalar, total_tokens, d, eps)?;
            } else if (layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_hidden, layer_scalar, total_tokens * d)?;
            }
        }

        let d_final_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        sess.rms_norm(d_hidden, Some(d_final_ln), d_normed, total_tokens, d, eps)?;
        let mut final_hidden = vec![0.0f32; total_tokens * d];
        sess.copy_d2h_f32(&mut final_hidden, d_normed)?;
        sess.sync()?;
        Ok(final_hidden)
    })();

    let flat = packed_out?;
    let mut split = Vec::with_capacity(seq_lens.len());
    let mut pos = 0usize;
    for &sl in &seq_lens {
        split.push(flat[pos * d..(pos + sl) * d].to_vec());
        pos += sl;
    }
    Ok(split)
}

// ============================================================================
// GPU-VRAM Resident Prefix KV Cache (Zero-PCIe S1 Prefix Reuse + S1->S2 Handoff)
// ============================================================================

const GPU_PREFIX_CACHE_MAX_ENTRIES: usize = 8;
const GPU_PREFIX_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB VRAM cap

struct GpuPrefixEntry {
    cuda_ptr: usize,
    model_key: (usize, usize),
    input_ids: Vec<u32>,
    layer_kvs: Vec<Option<(*mut c_void, *mut c_void, usize, usize)>>,
    d_final_hidden: *mut c_void,
    total_bytes: usize,
    last_used: u64,
}

unsafe impl Send for GpuPrefixEntry {}

struct GpuPrefixCacheState {
    entries: Vec<GpuPrefixEntry>,
    clock: u64,
}

static GPU_PREFIX_CACHE: OnceLock<Mutex<GpuPrefixCacheState>> = OnceLock::new();

fn gpu_prefix_cache() -> &'static Mutex<GpuPrefixCacheState> {
    GPU_PREFIX_CACHE.get_or_init(|| {
        Mutex::new(GpuPrefixCacheState {
            entries: Vec::new(),
            clock: 0,
        })
    })
}

pub(crate) fn model_cache_key(model: &MappedModel) -> (usize, usize) {
    let ptr = model
        .tensor_view("backbone.language_model.embed_tokens.weight")
        .map(|(v, _)| match v {
            TensorView::F32(s) => s.as_ptr() as usize,
            TensorView::F16(s) => s.as_ptr() as usize,
            TensorView::Int8 { data, .. } => data.as_ptr() as usize,
            TensorView::Q4_0(b) => b.as_ptr() as usize,
            TensorView::Q3_0(b) => b.as_ptr() as usize,
            TensorView::NvFp4(b) => b.as_ptr() as usize,
        })
        .unwrap_or(0);
    (ptr, model.manifest.hidden_size)
}

fn free_gpu_prefix_entry(sess: &mut CudaSession<'_>, entry: GpuPrefixEntry) {
    for kv in entry.layer_kvs {
        if let Some((dk, dv, _, _)) = kv {
            if !dk.is_null() {
                sess.free(dk);
            }
            if !dv.is_null() {
                sess.free(dv);
            }
        }
    }
    if !entry.d_final_hidden.is_null() {
        sess.free(entry.d_final_hidden);
    }
}

fn find_gpu_prefix_match(
    cuda_ptr: usize,
    model_key: (usize, usize),
    query_ids: &[u32],
    max_lcp: usize,
    min_lcp: usize,
    need_final_hidden: bool,
) -> Option<(usize, Vec<Option<(*mut c_void, *mut c_void, usize, usize)>>, *mut c_void)> {
    let mut guard = gpu_prefix_cache().lock().ok()?;
    guard.clock = guard.clock.wrapping_add(1);
    let now = guard.clock;
    let mut best_idx: Option<usize> = None;
    let mut best_lcp: usize = 0;
    for (i, e) in guard.entries.iter().enumerate() {
        if e.cuda_ptr != cuda_ptr || e.model_key != model_key {
            continue;
        }
        if need_final_hidden && e.d_final_hidden.is_null() {
            continue;
        }
        let lcp = e
            .input_ids
            .iter()
            .zip(query_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_lcp);
        if lcp >= min_lcp && lcp > best_lcp {
            best_lcp = lcp;
            best_idx = Some(i);
        }
    }
    let idx = best_idx?;
    let e = &mut guard.entries[idx];
    e.last_used = now;
    Some((best_lcp, e.layer_kvs.clone(), e.d_final_hidden))
}

fn insert_gpu_prefix_entry(sess: &mut CudaSession<'_>, mut entry: GpuPrefixEntry) {
    let Ok(mut guard) = gpu_prefix_cache().lock() else {
        free_gpu_prefix_entry(sess, entry);
        return;
    };
    guard.clock = guard.clock.wrapping_add(1);
    entry.last_used = guard.clock;
    let cuda_ptr = entry.cuda_ptr;
    let model_key = entry.model_key;

    // Remove exact duplicate (same cuda_ptr, model_key, input_ids)
    let mut i = 0;
    while i < guard.entries.len() {
        let same = guard.entries[i].cuda_ptr == cuda_ptr
            && guard.entries[i].model_key == model_key
            && guard.entries[i].input_ids == entry.input_ids;
        if same {
            let old = guard.entries.remove(i);
            free_gpu_prefix_entry(sess, old);
        } else {
            i += 1;
        }
    }

    // Evict LRU entries on the same CUDA backend until within entry and VRAM byte limits
    loop {
        let same_count = guard.entries.iter().filter(|e| e.cuda_ptr == cuda_ptr).count();
        let same_bytes: usize = guard
            .entries
            .iter()
            .filter(|e| e.cuda_ptr == cuda_ptr)
            .map(|e| e.total_bytes)
            .sum();
        if same_count < GPU_PREFIX_CACHE_MAX_ENTRIES
            && same_bytes + entry.total_bytes <= GPU_PREFIX_CACHE_MAX_BYTES
        {
            break;
        }
        let victim = guard
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.cuda_ptr == cuda_ptr)
            .min_by_key(|(_, e)| e.last_used)
            .map(|(idx, _)| idx);
        if let Some(v_idx) = victim {
            let old = guard.entries.remove(v_idx);
            free_gpu_prefix_entry(sess, old);
        } else {
            break;
        }
    }

    guard.entries.push(entry);
}

/// Zero-PCIe D2D copy of a matching prefix KV from `GPU_PREFIX_CACHE` directly into an S2
/// persistent decode plan's VRAM KV caches (`d_k_cache`, `d_v_cache`).
/// Must be called while holding `sess` for `cuda_ptr`.
pub(crate) fn try_copy_gpu_prefix_kv_into_decode_plan(
    sess: &mut CudaSession<'_>,
    cuda_ptr: usize,
    model: &MappedModel,
    prompt_ids: &[u32],
    d_k_cache: &[Option<*mut c_void>],
    d_v_cache: &[Option<*mut c_void>],
    min_lcp: usize,
) -> Result<usize> {
    if prompt_ids.len() < 2 {
        return Ok(0);
    }
    let max_lcp = prompt_ids.len() - 1;
    let model_key = model_cache_key(model);
    let Some((lcp, cached_kvs, _)) =
        find_gpu_prefix_match(cuda_ptr, model_key, prompt_ids, max_lcp, min_lcp, false)
    else {
        return Ok(0);
    };
    let num_layers = d_k_cache.len();
    if cached_kvs.len() != num_layers {
        return Ok(0);
    }
    for li in 0..num_layers {
        if let (Some(dk_dst), Some(dv_dst)) = (d_k_cache[li], d_v_cache[li]) {
            if let Some((dk_src, dv_src, kvh, hd)) = cached_kvs[li] {
                let elems = lcp * kvh * hd;
                sess.copy_d2d_f32(dk_dst, dk_src as *const c_void, elems)?;
                sess.copy_d2d_f32(dv_dst, dv_src as *const c_void, elems)?;
            } else {
                return Ok(0);
            }
        }
    }
    Ok(lcp)
}

/// 100% GPU-resident Gemma 4 decoder with **GPU-VRAM Prefix KV Cache** (`GPU_PREFIX_CACHE`)!
/// On prefix hit: D2D VRAM copy of `[0..lcp]` KV (<0.15 ms, zero PCIe, zero CPU clone!),
/// prefill ONLY `llm_input_ids[lcp..]`, and stitch `[0..lcp]` cached hidden states if `need_full_hidden`.
/// On miss (or longer cacheable prefix): D2D VRAM capture of `[0..cacheable_prefix_end]` KV + hidden states!
#[allow(clippy::too_many_arguments)]
pub fn run_gemma4_decoder_cuda_with_gpu_prefix_cache(
    cuda: &CudaBackend,
    model: &MappedModel,
    llm_input_ids: &[u32],
    inputs_embeds: Option<&[f32]>,
    ponder_override: Option<(usize, &[f32])>,
    cacheable_prefix_end: usize,
    need_full_hidden: bool,
    no_prefix_cache: bool,
) -> Result<(Vec<f32>, bool)> {
    let m = &model.manifest;
    let full_len = llm_input_ids.len();
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    if let Some(emb) = inputs_embeds {
        ensure!(emb.len() == full_len * d, "inputs_embeds shape mismatch");
    }
    ensure!(full_len >= 1, "Empty llm_input_ids");

    let cuda_ptr = cuda as *const CudaBackend as usize;
    let model_key = model_cache_key(model);
    let max_lcp = cacheable_prefix_end.min(full_len.saturating_sub(1));

    let ple_total_dim = num_layers * ple_d;
    let ple_embed_scale = (ple_d as f32).sqrt();
    let ple_is_i8 = ple_d > 0
        && matches!(
            model.tensor_view("backbone.language_model.embed_tokens_per_layer.weight"),
            Ok((TensorView::Int8 { .. }, _))
        );

    let sliding_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_head_dim = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(1);

    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        let name = format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight");
        if let Ok((_, shape)) = model.tensor_view(&name) {
            if !shape.is_empty() {
                max_mlp_inter = max_mlp_inter.max(shape[0]);
            }
        }
    }

    // Hold CUDA session lock across lookup + D2D reads + optional capture/insert for 100% VRAM safety!
    let mut sess = cuda.lock_session()?;

    let hit_opt = if !no_prefix_cache && max_lcp >= 16 {
        find_gpu_prefix_match(cuda_ptr, model_key, llm_input_ids, max_lcp, 16, need_full_hidden)
    } else {
        None
    };

    let (pos_offset, cached_kvs_opt, d_cached_hidden, prefix_cache_hit) =
        if let Some((lcp, kvs, d_ch)) = hit_opt {
            (lcp, Some(kvs), d_ch, true)
        } else {
            (0usize, None, std::ptr::null_mut(), false)
        };

    let suffix_ids = &llm_input_ids[pos_offset..];
    let suffix_embeds_opt = inputs_embeds.map(|emb| &emb[pos_offset * d..]);
    let seq_len = suffix_ids.len();
    let total_kv_len = full_len;
    let embed_scale = (d as f32).sqrt();

    let should_capture = !no_prefix_cache
        && cacheable_prefix_end >= 16
        && cacheable_prefix_end <= 4096
        && cacheable_prefix_end <= full_len
        && (pos_offset == 0 || cacheable_prefix_end >= pos_offset + 32);

    let token_ple_host: Option<Vec<f32>> = if ple_d > 0 && !ple_is_i8 {
        let mut buf = vec![0.0f32; seq_len * ple_total_dim];
        for (t, &tok_id) in suffix_ids.iter().enumerate() {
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

    let (cos_sl, sin_sl) = build_rope_1d(seq_len, pos_offset, sliding_head_dim, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(
        seq_len,
        pos_offset,
        full_head_dim,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    let mut new_cap_kvs: Vec<Option<(*mut c_void, *mut c_void, usize, usize)>> = if should_capture {
        vec![None; num_layers]
    } else {
        Vec::new()
    };
    let mut new_cap_hidden: *mut c_void = std::ptr::null_mut();
    let mut new_cap_bytes: usize = 0;

    let res = (|| -> Result<Vec<f32>> {
        let f32_sz = |n: usize| (n.max(1) * 4).next_multiple_of(256);
        let max_kv_elems = total_kv_len * max_kv_heads * max_head_dim;
        let mut total_arena_bytes = 0usize;
        total_arena_bytes += f32_sz(seq_len * d) * 3;
        total_arena_bytes += f32_sz(seq_len * n_heads * max_head_dim) * 3;
        total_arena_bytes += f32_sz(seq_len * max_kv_heads * max_head_dim) * 4;
        total_arena_bytes += f32_sz(max_kv_elems) * 6;
        total_arena_bytes += f32_sz(seq_len * max_mlp_inter) * 2;
        total_arena_bytes += f32_sz(cos_sl.len()) * 2 + f32_sz(cos_fu.len()) * 2;
        if ple_d > 0 {
            total_arena_bytes += f32_sz(seq_len * ple_total_dim) * 3 + f32_sz(seq_len * ple_d);
        }
        let mut arena = ScratchArena::new(&mut sess, total_arena_bytes)?;

        let d_hidden = arena.alloc_f32(seq_len * d)?;
        let d_normed = arena.alloc_f32(seq_len * d)?;
        let d_proj_tmp = arena.alloc_f32(seq_len * d)?;

        let d_q_raw = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;
        let d_q = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;
        let d_attn_out = arena.alloc_f32(seq_len * n_heads * max_head_dim)?;

        let d_k_raw = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_v_raw = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_k_new = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_v_new = arena.alloc_f32(seq_len * max_kv_heads * max_head_dim)?;
        let d_k_full = arena.alloc_f32(max_kv_elems)?;
        let d_v_full = arena.alloc_f32(max_kv_elems)?;

        let d_gate = arena.alloc_f32(seq_len * max_mlp_inter)?;
        let d_up = arena.alloc_f32(seq_len * max_mlp_inter)?;

        let d_cos_sl = arena.alloc_f32(cos_sl.len())?;
        let d_sin_sl = arena.alloc_f32(sin_sl.len())?;
        let d_cos_fu = arena.alloc_f32(cos_fu.len())?;
        let d_sin_fu = arena.alloc_f32(sin_fu.len())?;
        sess.copy_h2d_f32(d_cos_sl, &cos_sl)?;
        sess.copy_h2d_f32(d_sin_sl, &sin_sl)?;
        sess.copy_h2d_f32(d_cos_fu, &cos_fu)?;
        sess.copy_h2d_f32(d_sin_fu, &sin_fu)?;
        let suffix_ids_i32: Vec<i32> = suffix_ids.iter().map(|&t| t as i32).collect();
        let mut ids_uploaded = false;
        if let Some(suf_emb) = suffix_embeds_opt {
            sess.copy_h2d_f32(d_hidden, suf_emb)?;
        } else if let Some((d_emb_i8, d_emb_sc)) = try_cached_embed_i8(
            &mut sess,
            model,
            "backbone.language_model.embed_tokens.weight",
        )? {
            sess.copy_h2d_i32(d_q_raw, &suffix_ids_i32)?;
            ids_uploaded = true;
            sess.gather_i8_rows_f32(d_q_raw, d_emb_i8, d_emb_sc, d_hidden, embed_scale, seq_len, d)?;
            if let Some((ponder_start_abs, ponder_data)) = ponder_override {
                if ponder_start_abs >= pos_offset {
                    let rel = ponder_start_abs - pos_offset;
                    let n_p = ponder_data.len() / d;
                    if rel + n_p <= seq_len && !ponder_data.is_empty() {
                        let dst = unsafe { (d_hidden as *mut f32).add(rel * d) as *mut c_void };
                        sess.copy_h2d_f32(dst, ponder_data)?;
                    }
                }
            }
        } else {
            let mut suf_host = vec![0.0f32; seq_len * d];
            for (t, &tok_id) in suffix_ids.iter().enumerate() {
                model.gather_row_f32(
                    "backbone.language_model.embed_tokens.weight",
                    tok_id as usize,
                    embed_scale,
                    &mut suf_host[t * d..(t + 1) * d],
                )?;
            }
            if let Some((ponder_start_abs, ponder_data)) = ponder_override {
                if ponder_start_abs >= pos_offset {
                    let rel = ponder_start_abs - pos_offset;
                    let n_p = ponder_data.len() / d;
                    if rel + n_p <= seq_len && !ponder_data.is_empty() {
                        suf_host[rel * d..(rel + n_p) * d].copy_from_slice(ponder_data);
                    }
                }
            }
            sess.copy_h2d_f32(d_hidden, &suf_host)?;
        }

        let d_ple_all: Option<*mut c_void> = if ple_d > 0 {
            let d_tok_ple = arena.alloc_f32(seq_len * ple_total_dim)?;
            let d_proj_ple = arena.alloc_f32(seq_len * ple_total_dim)?;
            let d_ple_out = arena.alloc_f32(seq_len * ple_total_dim)?;
            if let Some((d_pe_i8, d_pe_sc)) = try_cached_embed_i8(
                &mut sess,
                model,
                "backbone.language_model.embed_tokens_per_layer.weight",
            )? {
                if !ids_uploaded {
                    sess.copy_h2d_i32(d_q_raw, &suffix_ids_i32)?;
                }
                sess.gather_i8_rows_f32(d_q_raw, d_pe_i8, d_pe_sc, d_tok_ple, ple_embed_scale, seq_len, ple_total_dim)?;
            } else if let Some(ref tok_ple) = token_ple_host {
                sess.copy_h2d_f32(d_tok_ple, tok_ple)?;
            }
            let out_dim = linear_device(
                &mut sess,
                model,
                "backbone.language_model.per_layer_model_projection.weight",
                d_hidden,
                seq_len,
                d_proj_ple,
            )?;
            ensure!(out_dim == ple_total_dim);
            let d_ple_nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            sess.ple_init_scale_norm_combine(
                d_proj_ple,
                d_ple_nw,
                d_tok_ple,
                d_ple_out,
                (d as f32).powf(-0.5),
                seq_len * num_layers,
                ple_d,
                eps,
            )?;
            Some(d_ple_out)
        } else {
            None
        };
        let d_ple_gate = if ple_d > 0 {
            Some(arena.alloc_f32(seq_len * ple_d)?)
        } else {
            None
        };

        let mut shared_kv_dev: HashMap<&str, (*mut c_void, *mut c_void, usize, usize)> = HashMap::new();

        for layer_idx in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{layer_idx}");
            let layer_type = m.layer_types[layer_idx].as_str();
            let is_sliding = layer_type == "sliding_attention";
            let head_dim = m.layer_head_dims[layer_idx];
            let kv_heads = m.layer_kv_heads[layer_idx];
            let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
            let is_kv_shared = kv_mode == "reuse";
            let store_kv = kv_mode == "store";

            let (d_cos, d_sin) = if is_sliding {
                (d_cos_sl as *const c_void, d_sin_sl as *const c_void)
            } else {
                (d_cos_fu as *const c_void, d_sin_fu as *const c_void)
            };

            let d_in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, seq_len, d, eps)?;

            let q_dim = linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_len, d_q_raw)?;
            ensure!(q_dim == n_heads * head_dim);
            let d_q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, seq_len * n_heads, head_dim, eps)?;
            sess.apply_rope_1d(d_q, d_cos, d_sin, seq_len, n_heads, head_dim)?;

            let (d_k_use, d_v_use, eff_kv_heads): (*const c_void, *const c_void, usize) = if is_kv_shared {
                let &(sk, sv, skvh, shd) = shared_kv_dev
                    .get(layer_type)
                    .ok_or_else(|| anyhow::anyhow!("Layer {layer_idx} missing shared KV for {layer_type}"))?;
                ensure!(shd == head_dim);
                (sk as *const c_void, sv as *const c_void, skvh)
            } else {
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_len, d_k_raw)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_len, d_v_raw)?;
                let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                sess.rms_norm(d_k_raw, Some(d_k_nw), d_k_new, seq_len * kv_heads, head_dim, eps)?;
                sess.apply_rope_1d(d_k_new, d_cos, d_sin, seq_len, kv_heads, head_dim)?;
                sess.rms_norm(d_v_raw, None, d_v_new, seq_len * kv_heads, head_dim, eps)?;

                let kv_stride = kv_heads * head_dim;
                let (d_k_src, d_v_src): (*const c_void, *const c_void) = if let Some(ref ckvs) = cached_kvs_opt {
                    if let Some((d_ck, d_cv, ckvh, chd)) = ckvs[layer_idx] {
                        ensure!(ckvh == kv_heads && chd == head_dim);
                        let past_elems = pos_offset * kv_stride;
                        let cur_elems = seq_len * kv_stride;
                        sess.copy_d2d_f32(d_k_full, d_ck as *const c_void, past_elems)?;
                        sess.copy_d2d_f32(unsafe { (d_k_full as *mut f32).add(past_elems) as *mut c_void }, d_k_new, cur_elems)?;
                        sess.copy_d2d_f32(d_v_full, d_cv as *const c_void, past_elems)?;
                        sess.copy_d2d_f32(unsafe { (d_v_full as *mut f32).add(past_elems) as *mut c_void }, d_v_new, cur_elems)?;
                        (d_k_full as *const c_void, d_v_full as *const c_void)
                    } else {
                        (d_k_new as *const c_void, d_v_new as *const c_void)
                    }
                } else {
                    (d_k_new as *const c_void, d_v_new as *const c_void)
                };

                if should_capture {
                    let cap_elems = cacheable_prefix_end * kv_stride;
                    let dk_s = sess.alloc_f32(cap_elems)?;
                    let dv_s = match sess.alloc_f32(cap_elems) {
                        Ok(p) => p,
                        Err(e) => {
                            sess.free(dk_s);
                            return Err(e);
                        }
                    };
                    sess.copy_d2d_f32(dk_s, d_k_src, cap_elems)?;
                    sess.copy_d2d_f32(dv_s, d_v_src, cap_elems)?;
                    new_cap_kvs[layer_idx] = Some((dk_s, dv_s, kv_heads, head_dim));
                    new_cap_bytes += cap_elems * 4 * 2;
                }

                let tot_elems = total_kv_len * kv_stride;
                if store_kv {
                    let sk = arena.alloc_f32(tot_elems)?;
                    let sv = arena.alloc_f32(tot_elems)?;
                    sess.copy_d2d_f32(sk, d_k_src, tot_elems)?;
                    sess.copy_d2d_f32(sv, d_v_src, tot_elems)?;
                    shared_kv_dev.insert(layer_type, (sk, sv, kv_heads, head_dim));
                    (sk as *const c_void, sv as *const c_void, kv_heads)
                } else {
                    (d_k_src, d_v_src, kv_heads)
                }
            };

            let sw = if is_sliding { sliding_window } else { 0 };
            sess.causal_gqa_attn(
                d_q,
                d_k_use,
                d_v_use,
                d_attn_out,
                seq_len,
                total_kv_len,
                pos_offset,
                n_heads,
                eff_kv_heads,
                head_dim,
                sw,
            )?;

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

            let layer_scalar = model
                .tensor_f32(&format!("{pfx}.layer_scalar"))
                .map(|s| s[0])
                .unwrap_or(1.0);
            if let (Some(d_ple), Some(d_pg)) = (d_ple_all, d_ple_gate) {
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_len, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, seq_len, num_layers, layer_idx, ple_d)?;
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_len, d_proj_tmp)?;
                let d_post_ple_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, d_post_ple_ln, layer_scalar, seq_len, d, eps)?;
            } else if (layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_hidden, layer_scalar, seq_len * d)?;
            }
        }

        let d_final_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        sess.rms_norm(d_hidden, Some(d_final_ln), d_normed, seq_len, d, eps)?;

        if should_capture && (pos_offset == 0 || !d_cached_hidden.is_null()) {
            let cap_h_elems = cacheable_prefix_end * d;
            let dh_s = sess.alloc_f32(cap_h_elems)?;
            if pos_offset > 0 {
                sess.copy_d2d_f32(dh_s, d_cached_hidden as *const c_void, pos_offset * d)?;
                let rem = cacheable_prefix_end - pos_offset;
                if rem > 0 {
                    sess.copy_d2d_f32(
                        unsafe { (dh_s as *mut f32).add(pos_offset * d) as *mut c_void },
                        d_normed,
                        rem * d,
                    )?;
                }
            } else {
                sess.copy_d2d_f32(dh_s, d_normed, cap_h_elems)?;
            }
            new_cap_hidden = dh_s;
            new_cap_bytes += cap_h_elems * 4;
        }

        let final_hidden = if need_full_hidden && pos_offset > 0 {
            let mut full_h = vec![0.0f32; full_len * d];
            sess.copy_d2h_f32(&mut full_h[..pos_offset * d], d_cached_hidden as *const c_void)?;
            sess.copy_d2h_f32(&mut full_h[pos_offset * d..], d_normed)?;
            full_h
        } else {
            let mut h = vec![0.0f32; seq_len * d];
            sess.copy_d2h_f32(&mut h, d_normed)?;
            h
        };
        sess.sync()?;
        Ok(final_hidden)
    })();

    match res {
        Ok(hidden) => {
            if should_capture {
                insert_gpu_prefix_entry(
                    &mut sess,
                    GpuPrefixEntry {
                        cuda_ptr,
                        model_key,
                        input_ids: llm_input_ids[..cacheable_prefix_end].to_vec(),
                        layer_kvs: new_cap_kvs,
                        d_final_hidden: new_cap_hidden,
                        total_bytes: new_cap_bytes,
                        last_used: 0,
                    },
                );
            }
            Ok((hidden, prefix_cache_hit))
        }
        Err(e) => {
            if should_capture {
                free_gpu_prefix_entry(
                    &mut sess,
                    GpuPrefixEntry {
                        cuda_ptr,
                        model_key,
                        input_ids: Vec::new(),
                        layer_kvs: new_cap_kvs,
                        d_final_hidden: new_cap_hidden,
                        total_bytes: new_cap_bytes,
                        last_used: 0,
                    },
                );
            }
            Err(e)
        }
    }
}
