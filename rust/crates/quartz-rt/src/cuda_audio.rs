//! 100% GPU-Resident + CUDA-Graphed Gemma 4 Audio USM-Conformer + `embed_audio` Projector.
//!
//! Eliminates all 24 per-layer Host↔GPU sync stalls (moving Chunked Relative-Position Self-Attention
//! and Fused GLU + Causal Depthwise Conv1d to CUDA kernels) and captures all 12 Conformer layers +
//! `output_proj` into static bucketed (`seq_len.next_multiple_of(32)`) CUDA Graphs (`QUARTZ_NO_AUDIO_GRAPH=1` kill-switch).

use crate::audio::{build_audio_rel_pos_enc, conv2d_stride2_ln_relu};
use crate::cuda_decoder::{ScratchArena, cached_norm_w, linear_device, model_cache_key};
use crate::cuda_vision::clippable_linear_device;
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::cuda::{CudaBackend, CudaSession};
use quartz_media::{AUDIO_NUM_MEL_BINS, AudioMelOutput};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const AUDIO_GRAPH_MAX_PLANS: usize = 6;

struct AudioGraphPlan {
    cuda_ptr: usize,
    model_key: (usize, usize),
    seq_pad: usize,
    scratch_ptrs: (usize, usize),
    d_arena: *mut c_void,
    d_sub: *mut c_void,
    d_mask: *mut c_void,
    d_proj_1536: *mut c_void,
    stream: *mut c_void,
    graph_exec: *mut c_void,
    last_used: u64,
}

unsafe impl Send for AudioGraphPlan {}

struct AudioGraphCache {
    plans: Vec<AudioGraphPlan>,
    clock: u64,
}

static AUDIO_GRAPH_CACHE: OnceLock<Mutex<AudioGraphCache>> = OnceLock::new();

fn audio_graph_cache() -> &'static Mutex<AudioGraphCache> {
    AUDIO_GRAPH_CACHE.get_or_init(|| {
        Mutex::new(AudioGraphCache {
            plans: Vec::new(),
            clock: 0,
        })
    })
}

fn free_audio_plan(sess: &mut CudaSession<'_>, p: AudioGraphPlan) {
    if !p.graph_exec.is_null() {
        sess.destroy_graph_exec(p.graph_exec);
    }
    if !p.stream.is_null() {
        sess.destroy_stream(p.stream);
    }
    if !p.d_arena.is_null() {
        sess.free(p.d_arena);
    }
}

fn cached_tensor_f32_dev(sess: &mut CudaSession<'_>, model: &MappedModel, name: &str) -> Result<*const c_void> {
    let (view, _) = model.tensor_view(name)?;
    let key = match view {
        TensorView::F32(s) => (s.as_ptr() as usize, s.len() * 4),
        TensorView::F16(s) => (s.as_ptr() as usize, s.len() * 2),
        TensorView::Int8 { data, .. } => (data.as_ptr() as usize, data.len()),
        TensorView::Q4_0(b) => (b.as_ptr() as usize, b.len()),
        TensorView::Q3_0(b) => (b.as_ptr() as usize, b.len()),
        TensorView::NvFp4(b) => (b.as_ptr() as usize, b.len()),
    };
    Ok(sess.cached_f32_or_init(key, || model.tensor_to_f32_vec(name))? as *const c_void)
}

struct AudioDedicatedArena {
    base: *mut u8,
    offset: usize,
    cap: usize,
}

impl AudioDedicatedArena {
    fn new(base: *mut c_void, cap: usize) -> Self {
        Self {
            base: base as *mut u8,
            offset: 0,
            cap,
        }
    }

    fn alloc_f32(&mut self, len: usize) -> Result<*mut c_void> {
        let bytes = len.max(1) * 4;
        let aligned = bytes.next_multiple_of(256);
        ensure!(
            self.offset + aligned <= self.cap,
            "AudioDedicatedArena overflow ({} + {} > {})",
            self.offset,
            aligned,
            self.cap
        );
        let ptr = unsafe { self.base.add(self.offset) as *mut c_void };
        self.offset += aligned;
        Ok(ptr)
    }

    fn alloc_i32(&mut self, len: usize) -> Result<*mut c_void> {
        self.alloc_f32(len)
    }
}

#[allow(clippy::too_many_arguments)]
fn audio_ffw_device(
    sess: &mut CudaSession<'_>,
    model: &MappedModel,
    prefix: &str,
    d_hidden: *mut c_void,
    d_normed: *mut c_void,
    d_ff1: *mut c_void,
    d_ff2: *mut c_void,
    d_clip_scratch: *mut c_void,
    seq_len: usize,
    d: usize,
    ffw_inter: usize,
    eps: f32,
    res_weight: f32,
    use_clipped: bool,
) -> Result<()> {
    let pre_w = cached_norm_w(sess, model, &format!("{prefix}.pre_layer_norm.weight"))?;
    sess.rms_norm(d_hidden, Some(pre_w), d_normed, seq_len, d, eps)?;
    let n1 = clippable_linear_device(
        sess,
        model,
        &format!("{prefix}.ffw_layer_1"),
        d_normed,
        d_clip_scratch,
        seq_len,
        d,
        d_ff1,
        use_clipped,
    )?;
    ensure!(n1 <= ffw_inter, "audio ffw_layer_1 out_dim {n1} > {ffw_inter}");
    sess.silu_inplace(d_ff1, seq_len * n1)?;
    let n2 = clippable_linear_device(
        sess,
        model,
        &format!("{prefix}.ffw_layer_2"),
        d_ff1,
        d_clip_scratch,
        seq_len,
        n1,
        d_ff2,
        use_clipped,
    )?;
    ensure!(n2 == d);
    let post_w = cached_norm_w(sess, model, &format!("{prefix}.post_layer_norm.weight"))?;
    sess.rms_norm(d_ff2, Some(post_w), d_normed, seq_len, d, eps)?;
    sess.residual_add_scaled(d_hidden, d_normed, res_weight, seq_len * d)?;
    Ok(())
}

/// GPU-resident CUDA Gemma 4 Audio USM-Conformer + `embed_audio` projector.
/// Returns `[num_soft_tokens, text_hidden_size]` ready to scatter into `inputs_embeds`.
pub fn encode_audio_cuda_resident(
    cuda: &CudaBackend,
    model: &MappedModel,
    mel: &AudioMelOutput,
) -> Result<Vec<f32>> {
    let ac = model
        .manifest
        .audio_config
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("ModelManifest has no audio_config"))?;

    let d = ac.hidden_size; // 1024
    let n_heads = ac.num_attention_heads; // 8
    let head_dim = d / n_heads; // 128
    let eps = ac.rms_norm_eps;
    let t_in = mel.num_frames;
    ensure!(t_in > 0, "Audio Mel spectrogram has 0 frames");

    // 1. Subsampling Conv2d (2 small stride-2 layers on CPU; ~5-10 ms for 5s audio)
    let mut x0 = mel.features.clone();
    for t in 0..t_in {
        if !mel.mask[t] {
            for f in 0..AUDIO_NUM_MEL_BINS {
                x0[t * AUDIO_NUM_MEL_BINS + f] = 0.0;
            }
        }
    }
    let c0 = ac.subsampling_conv_channels[0];
    let c1 = ac.subsampling_conv_channels[1];
    let w0 = model.tensor_to_f32_vec("backbone.audio_tower.subsample_conv_projection.layer0.conv.weight")?;
    let ln0 = model.tensor_f32("backbone.audio_tower.subsample_conv_projection.layer0.norm.weight")?;
    let (mut h0, t1, f1) = conv2d_stride2_ln_relu(&x0, 1, t_in, AUDIO_NUM_MEL_BINS, &w0, c0, ln0, eps);

    let mut mask1: Vec<bool> = (0..t1).map(|i| mel.mask.get(i * 2).copied().unwrap_or(false)).collect();
    for oc in 0..c0 {
        for t in 0..t1 {
            if !mask1[t] {
                let off = (oc * t1 + t) * f1;
                for f in 0..f1 {
                    h0[off + f] = 0.0;
                }
            }
        }
    }

    let w1 = model.tensor_to_f32_vec("backbone.audio_tower.subsample_conv_projection.layer1.conv.weight")?;
    let ln1 = model.tensor_f32("backbone.audio_tower.subsample_conv_projection.layer1.norm.weight")?;
    let (h1, t2, f2) = conv2d_stride2_ln_relu(&h0, c0, t1, f1, &w1, c1, ln1, eps);
    mask1 = (0..t2).map(|i| mask1.get(i * 2).copied().unwrap_or(false)).collect();

    let flat_dim = f2 * c1;
    let mut sub_flat = vec![0.0f32; t2 * flat_dim];
    for t in 0..t2 {
        for f in 0..f2 {
            for c in 0..c1 {
                sub_flat[t * flat_dim + f * c1 + c] = h1[(c * t2 + t) * f2 + f];
            }
        }
    }

    let seq_len = t2;
    let chunk_size = ac.attention_chunk_size; // 12
    let max_past = ac.attention_context_left - 1; // 12
    let max_future = ac.attention_context_right; // 0
    let context_size = chunk_size + max_past + max_future; // 24
    let pos_len = context_size / 2 + 1; // 13
    let rel_pos = build_audio_rel_pos_enc(context_size, d);

    let q_scale = (head_dim as f32).powf(-0.5) / 2.0f32.ln();
    let k_scale = (1.0 + std::f32::consts::E).ln() / 2.0f32.ln();
    let softcap = ac.attention_logit_cap;
    let conv_k = ac.conv_kernel_size; // 5

    let ffw_inter = model
        .tensor_view("backbone.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight")
        .map(|(_, s)| s[0])
        .unwrap_or(d * 4);
    let out_proj_dim = ac.output_proj_dims;
    let text_d = model.manifest.hidden_size;

    // 2. 100% GPU-Resident Conformer (+ CUDA Graph capture per bucketed `seq_pad = ceil32(seq_len)`!)
    let use_audio_graph = std::env::var("QUARTZ_NO_AUDIO_GRAPH").ok().as_deref() != Some("1");
    let seq_pad = if use_audio_graph {
        seq_len.next_multiple_of(32).max(32)
    } else {
        seq_len
    };
    let mut sub_flat_pad = vec![0.0f32; seq_pad * flat_dim];
    sub_flat_pad[..seq_len * flat_dim].copy_from_slice(&sub_flat);
    let mut mask_i32 = vec![0i32; seq_pad];
    for t in 0..seq_len {
        mask_i32[t] = if mask1[t] { 1 } else { 0 };
    }

    let arena_elems = seq_pad * flat_dim
        + seq_pad * d * 12
        + seq_pad * ffw_inter.max(2 * d) * 3
        + pos_len * d * 2
        + seq_pad * out_proj_dim * 2
        + seq_pad
        + 8192;
    let arena_bytes = arena_elems * 4 + 262144;

    let mut sess = cuda.lock_session()?;
    let cuda_ptr = cuda as *const CudaBackend as usize;
    let model_key = model_cache_key(model);

    let mut proj_1536 = vec![0.0f32; seq_len * out_proj_dim];

    if use_audio_graph {
        let cur_scratch = sess.scratch_ptrs();
        let hit_ptrs = {
            let mut guard = audio_graph_cache().lock().unwrap();
            guard.clock = guard.clock.wrapping_add(1);
            let now = guard.clock;
            let mut found = None;
            for p in &mut guard.plans {
                if p.cuda_ptr == cuda_ptr
                    && p.model_key == model_key
                    && p.seq_pad == seq_pad
                    && p.scratch_ptrs == cur_scratch
                {
                    p.last_used = now;
                    found = Some((p.d_sub, p.d_mask, p.d_proj_1536, p.stream, p.graph_exec));
                    break;
                }
            }
            found
        };

        if let Some((d_sub, d_mask, d_proj_1536, stream, graph_exec)) = hit_ptrs {
            sess.copy_h2d_f32(d_sub, &sub_flat_pad)?;
            sess.copy_h2d_i32(d_mask, &mask_i32)?;
            sess.launch_graph(graph_exec, stream)?;
            sess.stream_sync(stream)?;
            sess.copy_d2h_f32(&mut proj_1536, d_proj_1536)?;
        } else {
            let d_arena = sess.alloc_bytes(arena_bytes)?;
            let mut da = AudioDedicatedArena::new(d_arena, arena_bytes);
            let d_sub = da.alloc_f32(seq_pad * flat_dim)?;
            let d_mask = da.alloc_i32(seq_pad)?;
            let d_hidden_0 = da.alloc_f32(seq_pad * d)?;
            let d_normed_0 = da.alloc_f32(seq_pad * d)?;
            let d_ff1 = da.alloc_f32(seq_pad * ffw_inter)?;
            let d_ff2 = da.alloc_f32(seq_pad * d)?;
            let d_clip_scratch = da.alloc_f32(seq_pad * ffw_inter.max(2 * d))?;
            let d_q = da.alloc_f32(seq_pad * d)?;
            let d_k = da.alloc_f32(seq_pad * d)?;
            let d_v = da.alloc_f32(seq_pad * d)?;
            let d_attn_out = da.alloc_f32(seq_pad * d)?;
            let d_rel_pos = da.alloc_f32(pos_len * d)?;
            let d_rel_k = da.alloc_f32(pos_len * d)?;
            let d_lin_start = da.alloc_f32(seq_pad * 2 * d)?;
            let d_proj_1536 = da.alloc_f32(seq_pad * out_proj_dim)?;

            let emit_conformer = |sess: &mut CudaSession<'_>| -> Result<()> {
                let mut d_hidden = d_hidden_0;
                let mut d_normed = d_normed_0;
                let out_d = linear_device(
                    sess,
                    model,
                    "backbone.audio_tower.subsample_conv_projection.input_proj_linear.weight",
                    d_sub,
                    seq_pad,
                    d_hidden,
                )?;
                ensure!(out_d == d);

                for layer_idx in 0..ac.num_layers {
                    let pfx = format!("backbone.audio_tower.layers.{layer_idx}");
                    audio_ffw_device(
                        sess, model, &format!("{pfx}.feed_forward1"),
                        d_hidden, d_normed, d_ff1, d_ff2, d_clip_scratch,
                        seq_pad, d, ffw_inter, eps, ac.residual_weight, ac.use_clipped_linears,
                    )?;

                    let norm_pre = cached_norm_w(sess, model, &format!("{pfx}.norm_pre_attn.weight"))?;
                    sess.rms_norm(d_hidden, Some(norm_pre), d_normed, seq_pad, d, eps)?;
                    clippable_linear_device(sess, model, &format!("{pfx}.self_attn.q_proj"), d_normed, d_clip_scratch, seq_pad, d, d_q, ac.use_clipped_linears)?;
                    clippable_linear_device(sess, model, &format!("{pfx}.self_attn.k_proj"), d_normed, d_clip_scratch, seq_pad, d, d_k, ac.use_clipped_linears)?;
                    clippable_linear_device(sess, model, &format!("{pfx}.self_attn.v_proj"), d_normed, d_clip_scratch, seq_pad, d, d_v, ac.use_clipped_linears)?;
                    linear_device(sess, model, &format!("{pfx}.self_attn.relative_k_proj.weight"), d_rel_pos, pos_len, d_rel_k)?;
                    let d_pds = cached_norm_w(sess, model, &format!("{pfx}.self_attn.per_dim_scale"))?;
                    sess.audio_chunked_rel_attn(
                        d_q, d_k, d_v, d_rel_k, d_pds, d_mask, d_attn_out,
                        seq_pad, chunk_size, max_past, context_size, pos_len,
                        n_heads, head_dim, q_scale, k_scale, softcap,
                    )?;
                    clippable_linear_device(sess, model, &format!("{pfx}.self_attn.post"), d_attn_out, d_clip_scratch, seq_pad, d, d_ff2, ac.use_clipped_linears)?;
                    let norm_post = cached_norm_w(sess, model, &format!("{pfx}.norm_post_attn.weight"))?;
                    sess.rms_norm(d_ff2, Some(norm_post), d_normed, seq_pad, d, eps)?;
                    sess.residual_add(d_hidden, d_normed, seq_pad * d)?;

                    let lconv_pre = cached_norm_w(sess, model, &format!("{pfx}.lconv1d.pre_layer_norm.weight"))?;
                    sess.rms_norm(d_hidden, Some(lconv_pre), d_normed, seq_pad, d, eps)?;
                    clippable_linear_device(sess, model, &format!("{pfx}.lconv1d.linear_start"), d_normed, d_clip_scratch, seq_pad, d, d_lin_start, ac.use_clipped_linears)?;
                    let d_dw_w = cached_tensor_f32_dev(sess, model, &format!("{pfx}.lconv1d.depthwise_conv1d.weight"))?;
                    sess.audio_glu_dwconv1d(d_lin_start, d_dw_w, d_ff2, seq_pad, d, conv_k)?;
                    let conv_norm_w = cached_norm_w(sess, model, &format!("{pfx}.lconv1d.conv_norm.weight"))?;
                    sess.rms_norm(d_ff2, Some(conv_norm_w), d_normed, seq_pad, d, eps)?;
                    sess.silu_inplace(d_normed, seq_pad * d)?;
                    clippable_linear_device(sess, model, &format!("{pfx}.lconv1d.linear_end"), d_normed, d_clip_scratch, seq_pad, d, d_ff2, ac.use_clipped_linears)?;
                    sess.residual_add(d_hidden, d_ff2, seq_pad * d)?;

                    audio_ffw_device(
                        sess, model, &format!("{pfx}.feed_forward2"),
                        d_hidden, d_normed, d_ff1, d_ff2, d_clip_scratch,
                        seq_pad, d, ffw_inter, eps, ac.residual_weight, ac.use_clipped_linears,
                    )?;
                    let norm_out_w = cached_norm_w(sess, model, &format!("{pfx}.norm_out.weight"))?;
                    sess.rms_norm(d_hidden, Some(norm_out_w), d_normed, seq_pad, d, eps)?;
                    std::mem::swap(&mut d_hidden, &mut d_normed);
                }

                let out_d2 = linear_device(
                    sess,
                    model,
                    "backbone.audio_tower.output_proj.weight",
                    d_hidden,
                    seq_pad,
                    d_proj_1536,
                )?;
                ensure!(out_d2 == out_proj_dim);
                Ok(())
            };

            sess.copy_h2d_f32(d_sub, &sub_flat_pad)?;
            sess.copy_h2d_i32(d_mask, &mask_i32)?;
            sess.copy_h2d_f32(d_rel_pos, &rel_pos)?;
            if let Err(e) = emit_conformer(&mut sess) {
                sess.free(d_arena);
                return Err(e);
            }
            sess.copy_d2h_f32(&mut proj_1536, d_proj_1536)?;
            let cap_scratch = sess.scratch_ptrs();

            if let Ok(stream) = sess.create_stream() {
                let cap_res = (|| -> Result<*mut c_void> {
                    sess.set_stream(stream)?;
                    sess.begin_capture(stream)?;
                    match emit_conformer(&mut sess) {
                        Ok(()) => {
                            let exec = sess.end_capture_and_instantiate(stream)?;
                            let _ = sess.set_stream(std::ptr::null_mut());
                            Ok(exec)
                        }
                        Err(e) => {
                            let _ = sess.end_capture_and_instantiate(stream);
                            let _ = sess.set_stream(std::ptr::null_mut());
                            Err(e)
                        }
                    }
                })();
                match cap_res {
                    Ok(graph_exec) => {
                        let mut guard = audio_graph_cache().lock().unwrap();
                        guard.clock = guard.clock.wrapping_add(1);
                        let now = guard.clock;
                        let mut i = 0;
                        while i < guard.plans.len() {
                            if guard.plans[i].cuda_ptr == cuda_ptr
                                && guard.plans[i].model_key == model_key
                                && guard.plans[i].seq_pad == seq_pad
                            {
                                let old = guard.plans.remove(i);
                                free_audio_plan(&mut sess, old);
                            } else {
                                i += 1;
                            }
                        }
                        while guard.plans.iter().filter(|p| p.cuda_ptr == cuda_ptr).count() >= AUDIO_GRAPH_MAX_PLANS {
                            if let Some((v_idx, _)) = guard
                                .plans
                                .iter()
                                .enumerate()
                                .filter(|(_, p)| p.cuda_ptr == cuda_ptr)
                                .min_by_key(|(_, p)| p.last_used)
                            {
                                let old = guard.plans.remove(v_idx);
                                free_audio_plan(&mut sess, old);
                            } else {
                                break;
                            }
                        }
                        guard.plans.push(AudioGraphPlan {
                            cuda_ptr,
                            model_key,
                            seq_pad,
                            scratch_ptrs: cap_scratch,
                            d_arena,
                            d_sub,
                            d_mask,
                            d_proj_1536,
                            stream,
                            graph_exec,
                            last_used: now,
                        });
                    }
                    Err(_) => {
                        sess.destroy_stream(stream);
                        sess.free(d_arena);
                    }
                }
            } else {
                sess.free(d_arena);
            }
        }
    } else {
        // Eager 100% GPU-resident fallback (`QUARTZ_NO_AUDIO_GRAPH=1`)
        let mut arena = ScratchArena::new(&mut sess, arena_bytes)?;
        let d_sub = arena.alloc_f32(seq_len * flat_dim)?;
        let d_mask = arena.alloc_i32(seq_len)?;
        let mut d_hidden = arena.alloc_f32(seq_len * d)?;
        let mut d_normed = arena.alloc_f32(seq_len * d)?;
        let d_ff1 = arena.alloc_f32(seq_len * ffw_inter)?;
        let d_ff2 = arena.alloc_f32(seq_len * d)?;
        let d_clip_scratch = arena.alloc_f32(seq_len * ffw_inter.max(2 * d))?;
        let d_q = arena.alloc_f32(seq_len * d)?;
        let d_k = arena.alloc_f32(seq_len * d)?;
        let d_v = arena.alloc_f32(seq_len * d)?;
        let d_attn_out = arena.alloc_f32(seq_len * d)?;
        let d_rel_pos = arena.alloc_f32(pos_len * d)?;
        let d_rel_k = arena.alloc_f32(pos_len * d)?;
        let d_lin_start = arena.alloc_f32(seq_len * 2 * d)?;
        let d_proj_1536 = arena.alloc_f32(seq_len * out_proj_dim)?;

        sess.copy_h2d_f32(d_sub, &sub_flat)?;
        sess.copy_h2d_i32(d_mask, &mask_i32[..seq_len])?;
        sess.copy_h2d_f32(d_rel_pos, &rel_pos)?;
        let out_d = linear_device(
            &mut sess, model, "backbone.audio_tower.subsample_conv_projection.input_proj_linear.weight",
            d_sub, seq_len, d_hidden,
        )?;
        ensure!(out_d == d);

        for layer_idx in 0..ac.num_layers {
            let pfx = format!("backbone.audio_tower.layers.{layer_idx}");
            audio_ffw_device(
                &mut sess, model, &format!("{pfx}.feed_forward1"),
                d_hidden, d_normed, d_ff1, d_ff2, d_clip_scratch,
                seq_len, d, ffw_inter, eps, ac.residual_weight, ac.use_clipped_linears,
            )?;
            let norm_pre = cached_norm_w(&mut sess, model, &format!("{pfx}.norm_pre_attn.weight"))?;
            sess.rms_norm(d_hidden, Some(norm_pre), d_normed, seq_len, d, eps)?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj"), d_normed, d_clip_scratch, seq_len, d, d_q, ac.use_clipped_linears)?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj"), d_normed, d_clip_scratch, seq_len, d, d_k, ac.use_clipped_linears)?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj"), d_normed, d_clip_scratch, seq_len, d, d_v, ac.use_clipped_linears)?;
            linear_device(&mut sess, model, &format!("{pfx}.self_attn.relative_k_proj.weight"), d_rel_pos, pos_len, d_rel_k)?;
            let d_pds = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.per_dim_scale"))?;
            sess.audio_chunked_rel_attn(
                d_q, d_k, d_v, d_rel_k, d_pds, d_mask, d_attn_out,
                seq_len, chunk_size, max_past, context_size, pos_len,
                n_heads, head_dim, q_scale, k_scale, softcap,
            )?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.post"), d_attn_out, d_clip_scratch, seq_len, d, d_ff2, ac.use_clipped_linears)?;
            let norm_post = cached_norm_w(&mut sess, model, &format!("{pfx}.norm_post_attn.weight"))?;
            sess.rms_norm(d_ff2, Some(norm_post), d_normed, seq_len, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_len * d)?;

            let lconv_pre = cached_norm_w(&mut sess, model, &format!("{pfx}.lconv1d.pre_layer_norm.weight"))?;
            sess.rms_norm(d_hidden, Some(lconv_pre), d_normed, seq_len, d, eps)?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.lconv1d.linear_start"), d_normed, d_clip_scratch, seq_len, d, d_lin_start, ac.use_clipped_linears)?;
            let d_dw_w = cached_tensor_f32_dev(&mut sess, model, &format!("{pfx}.lconv1d.depthwise_conv1d.weight"))?;
            sess.audio_glu_dwconv1d(d_lin_start, d_dw_w, d_ff2, seq_len, d, conv_k)?;
            let conv_norm_w = cached_norm_w(&mut sess, model, &format!("{pfx}.lconv1d.conv_norm.weight"))?;
            sess.rms_norm(d_ff2, Some(conv_norm_w), d_normed, seq_len, d, eps)?;
            sess.silu_inplace(d_normed, seq_len * d)?;
            clippable_linear_device(&mut sess, model, &format!("{pfx}.lconv1d.linear_end"), d_normed, d_clip_scratch, seq_len, d, d_ff2, ac.use_clipped_linears)?;
            sess.residual_add(d_hidden, d_ff2, seq_len * d)?;

            audio_ffw_device(
                &mut sess, model, &format!("{pfx}.feed_forward2"),
                d_hidden, d_normed, d_ff1, d_ff2, d_clip_scratch,
                seq_len, d, ffw_inter, eps, ac.residual_weight, ac.use_clipped_linears,
            )?;
            let norm_out_w = cached_norm_w(&mut sess, model, &format!("{pfx}.norm_out.weight"))?;
            sess.rms_norm(d_hidden, Some(norm_out_w), d_normed, seq_len, d, eps)?;
            std::mem::swap(&mut d_hidden, &mut d_normed);
        }

        let out_d2 = linear_device(&mut sess, model, "backbone.audio_tower.output_proj.weight", d_hidden, seq_len, d_proj_1536)?;
        ensure!(out_d2 == out_proj_dim);
        sess.copy_d2h_f32(&mut proj_1536, d_proj_1536)?;
    }

    // 3. Add output_proj bias, strip padded frames, run `embed_audio` on GPU!
    let out_bias = model.tensor_to_f32_vec("backbone.audio_tower.output_proj.bias")?;
    let mut valid_feats = Vec::with_capacity(mel.num_soft_tokens * out_proj_dim);
    for t in 0..seq_len {
        if mask1[t] {
            let row = &proj_1536[t * out_proj_dim..(t + 1) * out_proj_dim];
            for c in 0..out_proj_dim {
                valid_feats.push(row[c] + out_bias[c]);
            }
        }
    }
    let n_soft = valid_feats.len() / out_proj_dim;
    ensure!(n_soft > 0);
    let proj_arena_bytes = (n_soft * out_proj_dim * 2 + n_soft * text_d + 4096) * 4 + 65536;
    let mut proj_arena = ScratchArena::new(&mut sess, proj_arena_bytes)?;
    let d_valid_in = proj_arena.alloc_f32(n_soft * out_proj_dim)?;
    let d_valid_norm = proj_arena.alloc_f32(n_soft * out_proj_dim)?;
    let d_embedded = proj_arena.alloc_f32(n_soft * text_d)?;
    sess.copy_h2d_f32(d_valid_in, &valid_feats)?;
    sess.rms_norm(d_valid_in, None, d_valid_norm, n_soft, out_proj_dim, eps)?;
    let got_d = linear_device(
        &mut sess,
        model,
        "backbone.embed_audio.embedding_projection.weight",
        d_valid_norm,
        n_soft,
        d_embedded,
    )?;
    ensure!(got_d == text_d);
    let mut embedded = vec![0.0f32; n_soft * text_d];
    sess.copy_d2h_f32(&mut embedded, d_embedded)?;
    Ok(embedded)
}
