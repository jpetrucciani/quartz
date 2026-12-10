use crate::cuda_decoder::{ScratchArena, cached_norm_w, linear_device, model_cache_key};
use crate::vision::{PrepoolVisionPatches, compute_prepool_coords};
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::cuda::{CudaBackend, CudaSession};
use quartz_media::ImagePatchOutput;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const VISION_GRAPH_MAX_PLANS: usize = 6;

struct VisionGraphPlan {
    cuda_ptr: usize,
    model_key: (usize, usize),
    n_valid: usize,
    n_soft: usize,
    scratch_ptrs: (usize, usize),
    d_arena: *mut c_void,
    d_px: *mut c_void,
    d_hidden: *mut c_void,
    d_pos_xy: *mut c_void,
    d_soft_to_patch: *mut c_void,
    d_projected: *mut c_void,
    stream: *mut c_void,
    graph_exec: *mut c_void,
    last_used: u64,
}

unsafe impl Send for VisionGraphPlan {}

struct VisionGraphCache {
    plans: Vec<VisionGraphPlan>,
    clock: u64,
}

static VISION_GRAPH_CACHE: OnceLock<Mutex<VisionGraphCache>> = OnceLock::new();

fn vision_graph_cache() -> &'static Mutex<VisionGraphCache> {
    VISION_GRAPH_CACHE.get_or_init(|| {
        Mutex::new(VisionGraphCache {
            plans: Vec::new(),
            clock: 0,
        })
    })
}

fn free_vision_plan(sess: &mut CudaSession<'_>, p: VisionGraphPlan) {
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

struct DedicatedArena {
    base: *mut u8,
    offset: usize,
    cap: usize,
}

impl DedicatedArena {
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
            "DedicatedArena overflow ({} + {} > {})",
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

/// GPU-resident Gemma4ClippableLinear: optional input clamp -> cuBLAS FP16 TC GEMM -> optional output clamp.
#[allow(clippy::too_many_arguments)]
pub(crate) fn clippable_linear_device(
    sess: &mut CudaSession<'_>,
    model: &MappedModel,
    prefix: &str,
    d_x: *const c_void,
    d_clip_scratch: *mut c_void,
    m: usize,
    k_dim: usize,
    d_out: *mut c_void,
    use_clipped: bool,
) -> Result<usize> {
    let weight_name = format!("{prefix}.linear.weight");
    let x_use: *const c_void = if use_clipped {
        let imin = model.tensor_f32(&format!("{prefix}.input_min")).map(|s| s[0]).unwrap_or(f32::NEG_INFINITY);
        let imax = model.tensor_f32(&format!("{prefix}.input_max")).map(|s| s[0]).unwrap_or(f32::INFINITY);
        if imin.is_finite() || imax.is_finite() {
            sess.clip_copy(d_x, d_clip_scratch, imin, imax, m * k_dim)?;
            d_clip_scratch as *const c_void
        } else {
            d_x
        }
    } else {
        d_x
    };

    let n = linear_device(sess, model, &weight_name, x_use, m, d_out)?;

    if use_clipped {
        let omin = model.tensor_f32(&format!("{prefix}.output_min")).map(|s| s[0]).unwrap_or(f32::NEG_INFINITY);
        let omax = model.tensor_f32(&format!("{prefix}.output_max")).map(|s| s[0]).unwrap_or(f32::INFINITY);
        if omin.is_finite() || omax.is_finite() {
            sess.clip_inplace(d_out, omin, omax, m * n)?;
        }
    }
    Ok(n)
}

/// 100% GPU-resident Gemma 4 Vision ViT encoder + 3x3 spatial pooler + `embed_vision` projector.
/// Uses FlashAttention-2 (`head_dim=64`), persistent `ScratchArena` (zero `cudaMalloc`/`cudaFree`),
/// cached VRAM position/norm/standardize tables, and zero Host↔Device intermediate copies.
pub fn encode_image_cuda_resident(
    cuda: &CudaBackend,
    model: &MappedModel,
    patches: &ImagePatchOutput,
) -> Result<Vec<f32>> {
    let (proj, _) = encode_image_cuda_resident_with_prepool(cuda, model, patches, false)?;
    Ok(proj)
}

pub fn encode_image_cuda_resident_with_prepool(
    cuda: &CudaBackend,
    model: &MappedModel,
    patches: &ImagePatchOutput,
    need_prepool: bool,
) -> Result<(Vec<f32>, Option<PrepoolVisionPatches>)> {
    let vc = model
        .manifest
        .vision_config
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("ModelManifest has no vision_config"))?;

    let d = vc.hidden_size; // 768
    let n_heads = vc.num_attention_heads; // 12
    let head_dim = vc.head_dim; // 64
    let eps = vc.rms_norm_eps;
    let patch_dim = vc.patch_size * vc.patch_size * 3;
    let n_valid = patches.num_valid_patches;
    ensure!(n_valid > 0, "Image has 0 valid patches");

    let valid_pos = &patches.position_ids[..n_valid];
    let k = vc.pooling_kernel_size;
    let k_sq = k * k;
    let n_soft = patches.num_soft_tokens;
    let max_x = valid_pos.iter().map(|p| p[0]).max().unwrap_or(0) as usize + 1;
    let grid_w = (max_x / k).max(1);

    // Prepare tiny index arrays on CPU (< 0.05 ms)
    let mut pos_xy_i32 = vec![0i32; n_valid * 2];
    let mut soft_to_patch = vec![-1i32; n_soft * k_sq];
    let mut soft_counts = vec![0usize; n_soft];
    for p in 0..n_valid {
        let px = valid_pos[p][0];
        let py = valid_pos[p][1];
        pos_xy_i32[2 * p] = px;
        pos_xy_i32[2 * p + 1] = py;
        let gx = (px.max(0) as usize) / k;
        let gy = (py.max(0) as usize) / k;
        let out_idx = gx + grid_w * gy;
        if out_idx < n_soft {
            let slot = soft_counts[out_idx];
            if slot < k_sq {
                soft_to_patch[out_idx * k_sq + slot] = p as i32;
                soft_counts[out_idx] = slot + 1;
            }
        }
    }

    // Discover max ViT MLP intermediate size & text hidden size
    let mlp_inter = model
        .tensor_view("backbone.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight")
        .map(|(_, s)| s[0])
        .unwrap_or(d * 4);
    let text_d = model.manifest.hidden_size;

    // Key for cached `position_embedding_table` in VRAM
    let pos_table_name = "backbone.vision_tower.patch_embedder.position_embedding_table";
    let (pos_view, pos_shape) = model.tensor_view(pos_table_name)?;
    let pos_key = match pos_view {
        TensorView::F32(s) => (s.as_ptr() as usize, s.len() * 4),
        TensorView::F16(s) => (s.as_ptr() as usize, s.len() * 2),
        TensorView::Int8 { data, .. } => (data.as_ptr() as usize, data.len()),
        TensorView::Q4_0(b) => (b.as_ptr() as usize, b.len()),
        TensorView::Q3_0(b) => (b.as_ptr() as usize, b.len()),
        TensorView::NvFp4(b) => (b.as_ptr() as usize, b.len()),
    };
    let _ = pos_shape;

    // Compute exact ScratchArena size (with generous alignment slack)
    let arena_elems = n_valid * patch_dim
        + n_valid * d * 10
        + n_valid * mlp_inter * 3
        + n_valid * 2
        + n_soft * k_sq
        + n_soft * d * 2
        + n_soft * text_d
        + 4096;
    let arena_bytes = arena_elems * 4 + 65536;

    let mut sess = cuda.lock_session()?;
    let d_pos_table = sess.cached_f32_or_init(pos_key, || model.tensor_to_f32_vec(pos_table_name))?;
    let (d_std_bias, d_std_scale) = if vc.standardize {
        (
            cached_norm_w(&mut sess, model, "backbone.vision_tower.std_bias")?,
            cached_norm_w(&mut sess, model, "backbone.vision_tower.std_scale")?,
        )
    } else {
        (std::ptr::null(), std::ptr::null())
    };

    let use_vision_graph = std::env::var("QUARTZ_NO_VISION_GRAPH").ok().as_deref() != Some("1");
    let cuda_ptr = cuda as *const CudaBackend as usize;
    let model_key = model_cache_key(model);

    if use_vision_graph {
        // Fast path: replay already-captured CUDA Graph for exact `(cuda_ptr, model_key, n_valid, n_soft)`!
        let cur_scratch = sess.scratch_ptrs();
        let hit_ptrs = {
            let mut guard = vision_graph_cache().lock().unwrap();
            guard.clock = guard.clock.wrapping_add(1);
            let now = guard.clock;
            let mut found = None;
            for p in &mut guard.plans {
                if p.cuda_ptr == cuda_ptr
                    && p.model_key == model_key
                    && p.n_valid == n_valid
                    && p.n_soft == n_soft
                    && p.scratch_ptrs == cur_scratch
                {
                    p.last_used = now;
                    found = Some((p.d_px, p.d_hidden, p.d_pos_xy, p.d_soft_to_patch, p.d_projected, p.stream, p.graph_exec));
                    break;
                }
            }
            found
        };

        if let Some((d_px, d_hidden, d_pos_xy, d_soft_to_patch, d_projected, stream, graph_exec)) = hit_ptrs {
            sess.copy_h2d_f32(d_px, &patches.pixel_values[..n_valid * patch_dim])?;
            sess.copy_h2d_i32(d_pos_xy, &pos_xy_i32)?;
            sess.copy_h2d_i32(d_soft_to_patch, &soft_to_patch)?;
            sess.launch_graph(graph_exec, stream)?;
            sess.stream_sync(stream)?;
            let prepool = if need_prepool {
                let mut h_pre = vec![0.0f32; n_valid * d];
                sess.copy_d2h_f32(&mut h_pre, d_hidden)?;
                let (coords, grid_w, grid_h) = compute_prepool_coords(valid_pos);
                Some(PrepoolVisionPatches {
                    hidden: h_pre,
                    coords,
                    num_patches: n_valid,
                    hidden_dim: d,
                    grid_w,
                    grid_h,
                })
            } else {
                None
            };
            let mut projected = vec![0.0f32; n_soft * text_d];
            sess.copy_d2h_f32(&mut projected, d_projected)?;
            return Ok((projected, prepool));
        }

        // Cold miss (or scratch pointer grew): allocate dedicated arena, run eagerly once to warm caches
        // & produce this call's output, then capture static CUDA Graph for all future calls!
        let d_arena = sess.alloc_bytes(arena_bytes)?;
        let mut da = DedicatedArena::new(d_arena, arena_bytes);
        let d_px = da.alloc_f32(n_valid * patch_dim)?;
        let d_hidden = da.alloc_f32(n_valid * d)?;
        let d_pos_xy = da.alloc_i32(n_valid * 2)?;
        let d_soft_to_patch = da.alloc_i32(n_soft * k_sq)?;
        let d_normed = da.alloc_f32(n_valid * d)?;
        let d_proj_tmp = da.alloc_f32(n_valid * d)?;
        let d_q_raw = da.alloc_f32(n_valid * d)?;
        let d_k_raw = da.alloc_f32(n_valid * d)?;
        let d_v_raw = da.alloc_f32(n_valid * d)?;
        let d_q = da.alloc_f32(n_valid * d)?;
        let d_k = da.alloc_f32(n_valid * d)?;
        let d_v = da.alloc_f32(n_valid * d)?;
        let d_attn_out = da.alloc_f32(n_valid * d)?;
        let d_gate = da.alloc_f32(n_valid * mlp_inter)?;
        let d_up = da.alloc_f32(n_valid * mlp_inter)?;
        let d_clip_scratch = da.alloc_f32(n_valid * mlp_inter.max(d))?;
        let d_pooled = da.alloc_f32(n_soft * d)?;
        let d_pre_proj = da.alloc_f32(n_soft * d)?;
        let d_projected = da.alloc_f32(n_soft * text_d)?;

        let emit_vision = |sess: &mut CudaSession<'_>| -> Result<()> {
            sess.vision_scale_pixels(d_px, n_valid * patch_dim)?;
            let out_d = linear_device(
                sess,
                model,
                "backbone.vision_tower.patch_embedder.input_proj.weight",
                d_px,
                n_valid,
                d_hidden,
            )?;
            ensure!(out_d == d);
            sess.vision_add_pos_embed(d_hidden, d_pos_table, d_pos_xy, n_valid, d, vc.position_embedding_size)?;
            for layer_idx in 0..vc.num_layers {
                let pfx = format!("backbone.vision_tower.encoder.layers.{layer_idx}");
                let d_in_ln = cached_norm_w(sess, model, &format!("{pfx}.input_layernorm.weight"))?;
                sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, n_valid, d, eps)?;
                clippable_linear_device(sess, model, &format!("{pfx}.self_attn.q_proj"), d_normed, d_clip_scratch, n_valid, d, d_q_raw, vc.use_clipped_linears)?;
                clippable_linear_device(sess, model, &format!("{pfx}.self_attn.k_proj"), d_normed, d_clip_scratch, n_valid, d, d_k_raw, vc.use_clipped_linears)?;
                clippable_linear_device(sess, model, &format!("{pfx}.self_attn.v_proj"), d_normed, d_clip_scratch, n_valid, d, d_v_raw, vc.use_clipped_linears)?;
                let d_q_nw = cached_norm_w(sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
                let d_k_nw = cached_norm_w(sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, n_valid * n_heads, head_dim, eps)?;
                sess.rms_norm(d_k_raw, Some(d_k_nw), d_k, n_valid * n_heads, head_dim, eps)?;
                sess.rms_norm(d_v_raw, None, d_v, n_valid * n_heads, head_dim, eps)?;
                sess.vision_2d_rope(d_q, d_pos_xy, n_valid, n_heads, head_dim, vc.rope_theta)?;
                sess.vision_2d_rope(d_k, d_pos_xy, n_valid, n_heads, head_dim, vc.rope_theta)?;
                sess.bidir_mha(d_q, d_k, d_v, d_attn_out, n_valid, n_heads, head_dim)?;
                clippable_linear_device(sess, model, &format!("{pfx}.self_attn.o_proj"), d_attn_out, d_clip_scratch, n_valid, d, d_proj_tmp, vc.use_clipped_linears)?;
                let d_post_attn_ln = cached_norm_w(sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
                sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, n_valid, d, eps)?;
                sess.residual_add(d_hidden, d_normed, n_valid * d)?;

                let d_pre_ff_ln = cached_norm_w(sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
                sess.rms_norm(d_hidden, Some(d_pre_ff_ln), d_normed, n_valid, d, eps)?;
                let inter = clippable_linear_device(sess, model, &format!("{pfx}.mlp.gate_proj"), d_normed, d_clip_scratch, n_valid, d, d_gate, vc.use_clipped_linears)?;
                clippable_linear_device(sess, model, &format!("{pfx}.mlp.up_proj"), d_normed, d_clip_scratch, n_valid, d, d_up, vc.use_clipped_linears)?;
                sess.geglu_tanh_inplace(d_gate, d_up, n_valid * inter)?;
                clippable_linear_device(sess, model, &format!("{pfx}.mlp.down_proj"), d_gate, d_clip_scratch, n_valid, inter, d_proj_tmp, vc.use_clipped_linears)?;
                let d_post_ff_ln = cached_norm_w(sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
                sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, n_valid, d, eps)?;
                sess.residual_add(d_hidden, d_normed, n_valid * d)?;
            }
            let scale_factor = (d as f32).sqrt() / (k_sq as f32);
            sess.vision_pool_standardize(
                d_hidden, d_soft_to_patch, d_std_bias, d_std_scale, d_pooled,
                n_soft, d, k_sq, scale_factor, vc.standardize,
            )?;
            sess.rms_norm(d_pooled, None, d_pre_proj, n_soft, d, eps)?;
            let out_text_d = linear_device(
                sess, model, "backbone.embed_vision.embedding_projection.weight",
                d_pre_proj, n_soft, d_projected,
            )?;
            ensure!(out_text_d == text_d);
            Ok(())
        };

        sess.copy_h2d_f32(d_px, &patches.pixel_values[..n_valid * patch_dim])?;
        sess.copy_h2d_i32(d_pos_xy, &pos_xy_i32)?;
        sess.copy_h2d_i32(d_soft_to_patch, &soft_to_patch)?;
        if let Err(e) = emit_vision(&mut sess) {
            sess.free(d_arena);
            return Err(e);
        }
        let prepool = if need_prepool {
            let mut h_pre = vec![0.0f32; n_valid * d];
            sess.copy_d2h_f32(&mut h_pre, d_hidden)?;
            let (coords, grid_w, grid_h) = compute_prepool_coords(valid_pos);
            Some(PrepoolVisionPatches {
                hidden: h_pre,
                coords,
                num_patches: n_valid,
                hidden_dim: d,
                grid_w,
                grid_h,
            })
        } else {
            None
        };
        let mut projected = vec![0.0f32; n_soft * text_d];
        sess.copy_d2h_f32(&mut projected, d_projected)?;
        let cap_scratch = sess.scratch_ptrs();

        // Capture CUDA Graph on dedicated non-blocking stream (all caches & scratch buffers now warmed!)
        if let Ok(stream) = sess.create_stream() {
            let cap_res = (|| -> Result<*mut c_void> {
                sess.set_stream(stream)?;
                sess.begin_capture(stream)?;
                match emit_vision(&mut sess) {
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
                    let mut guard = vision_graph_cache().lock().unwrap();
                    guard.clock = guard.clock.wrapping_add(1);
                    let now = guard.clock;
                    // Remove stale plan for the exact same shape if scratch pointers changed
                    let mut i = 0;
                    while i < guard.plans.len() {
                        if guard.plans[i].cuda_ptr == cuda_ptr
                            && guard.plans[i].model_key == model_key
                            && guard.plans[i].n_valid == n_valid
                            && guard.plans[i].n_soft == n_soft
                        {
                            let old = guard.plans.remove(i);
                            free_vision_plan(&mut sess, old);
                        } else {
                            i += 1;
                        }
                    }
                    while guard.plans.iter().filter(|p| p.cuda_ptr == cuda_ptr).count() >= VISION_GRAPH_MAX_PLANS {
                        if let Some((v_idx, _)) = guard
                            .plans
                            .iter()
                            .enumerate()
                            .filter(|(_, p)| p.cuda_ptr == cuda_ptr)
                            .min_by_key(|(_, p)| p.last_used)
                        {
                            let old = guard.plans.remove(v_idx);
                            free_vision_plan(&mut sess, old);
                        } else {
                            break;
                        }
                    }
                    guard.plans.push(VisionGraphPlan {
                        cuda_ptr,
                        model_key,
                        n_valid,
                        n_soft,
                        scratch_ptrs: cap_scratch,
                        d_arena,
                        d_px,
                        d_hidden,
                        d_pos_xy,
                        d_soft_to_patch,
                        d_projected,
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
        return Ok((projected, prepool));
    }

    let mut arena = ScratchArena::new(&mut sess, arena_bytes)?;
    let d_px = arena.alloc_f32(n_valid * patch_dim)?;
    let d_hidden = arena.alloc_f32(n_valid * d)?;
    let d_pos_xy = arena.alloc_i32(n_valid * 2)?;
    let d_soft_to_patch = arena.alloc_i32(n_soft * k_sq)?;
    let d_normed = arena.alloc_f32(n_valid * d)?;
    let d_proj_tmp = arena.alloc_f32(n_valid * d)?;
    let d_q_raw = arena.alloc_f32(n_valid * d)?;
    let d_k_raw = arena.alloc_f32(n_valid * d)?;
    let d_v_raw = arena.alloc_f32(n_valid * d)?;
    let d_q = arena.alloc_f32(n_valid * d)?;
    let d_k = arena.alloc_f32(n_valid * d)?;
    let d_v = arena.alloc_f32(n_valid * d)?;
    let d_attn_out = arena.alloc_f32(n_valid * d)?;
    let d_gate = arena.alloc_f32(n_valid * mlp_inter)?;
    let d_up = arena.alloc_f32(n_valid * mlp_inter)?;
    let d_clip_scratch = arena.alloc_f32(n_valid * mlp_inter.max(d))?;
    let d_pooled = arena.alloc_f32(n_soft * d)?;
    let d_pre_proj = arena.alloc_f32(n_soft * d)?;
    let d_projected = arena.alloc_f32(n_soft * text_d)?;

    // 1. Upload raw patches + scale on GPU -> patch_embedder -> add 2D pos embed on GPU
    sess.copy_h2d_f32(d_px, &patches.pixel_values[..n_valid * patch_dim])?;
    sess.copy_h2d_i32(d_pos_xy, &pos_xy_i32)?;
    sess.copy_h2d_i32(d_soft_to_patch, &soft_to_patch)?;
    sess.vision_scale_pixels(d_px, n_valid * patch_dim)?;

    let out_d = linear_device(
        &mut sess,
        model,
        "backbone.vision_tower.patch_embedder.input_proj.weight",
        d_px,
        n_valid,
        d_hidden,
    )?;
    ensure!(out_d == d);
    sess.vision_add_pos_embed(d_hidden, d_pos_table, d_pos_xy, n_valid, d, vc.position_embedding_size)?;

    // 2. All 16 Vision ViT Layers (FlashAttention-2 for head_dim=64!)
    for layer_idx in 0..vc.num_layers {
        let pfx = format!("backbone.vision_tower.encoder.layers.{layer_idx}");

        let d_in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
        sess.rms_norm(d_hidden, Some(d_in_ln), d_normed, n_valid, d, eps)?;

        clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj"), d_normed, d_clip_scratch, n_valid, d, d_q_raw, vc.use_clipped_linears)?;
        clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj"), d_normed, d_clip_scratch, n_valid, d, d_k_raw, vc.use_clipped_linears)?;
        clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj"), d_normed, d_clip_scratch, n_valid, d, d_v_raw, vc.use_clipped_linears)?;

        let d_q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
        let d_k_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
        sess.rms_norm(d_q_raw, Some(d_q_nw), d_q, n_valid * n_heads, head_dim, eps)?;
        sess.rms_norm(d_k_raw, Some(d_k_nw), d_k, n_valid * n_heads, head_dim, eps)?;
        sess.rms_norm(d_v_raw, None, d_v, n_valid * n_heads, head_dim, eps)?;

        sess.vision_2d_rope(d_q, d_pos_xy, n_valid, n_heads, head_dim, vc.rope_theta)?;
        sess.vision_2d_rope(d_k, d_pos_xy, n_valid, n_heads, head_dim, vc.rope_theta)?;

        sess.bidir_mha(d_q, d_k, d_v, d_attn_out, n_valid, n_heads, head_dim)?;

        clippable_linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj"), d_attn_out, d_clip_scratch, n_valid, d, d_proj_tmp, vc.use_clipped_linears)?;
        let d_post_attn_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
        sess.rms_norm(d_proj_tmp, Some(d_post_attn_ln), d_normed, n_valid, d, eps)?;
        sess.residual_add(d_hidden, d_normed, n_valid * d)?;

        let d_pre_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        sess.rms_norm(d_hidden, Some(d_pre_ff_ln), d_normed, n_valid, d, eps)?;
        let inter = clippable_linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj"), d_normed, d_clip_scratch, n_valid, d, d_gate, vc.use_clipped_linears)?;
        clippable_linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj"), d_normed, d_clip_scratch, n_valid, d, d_up, vc.use_clipped_linears)?;
        sess.geglu_tanh_inplace(d_gate, d_up, n_valid * inter)?;
        clippable_linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj"), d_gate, d_clip_scratch, n_valid, inter, d_proj_tmp, vc.use_clipped_linears)?;
        let d_post_ff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
        sess.rms_norm(d_proj_tmp, Some(d_post_ff_ln), d_normed, n_valid, d, eps)?;
        sess.residual_add(d_hidden, d_normed, n_valid * d)?;
    }

    let prepool = if need_prepool {
        let mut h_pre = vec![0.0f32; n_valid * d];
        sess.copy_d2h_f32(&mut h_pre, d_hidden)?;
        let (coords, grid_w, grid_h) = compute_prepool_coords(valid_pos);
        Some(PrepoolVisionPatches {
            hidden: h_pre,
            coords,
            num_patches: n_valid,
            hidden_dim: d,
            grid_w,
            grid_h,
        })
    } else {
        None
    };

    // 3. GPU-resident Gemma4VisionPooler + standardize + Gemma4MultimodalEmbedder (`embed_vision`)!
    let scale_factor = (d as f32).sqrt() / (k_sq as f32);
    sess.vision_pool_standardize(
        d_hidden,
        d_soft_to_patch,
        d_std_bias,
        d_std_scale,
        d_pooled,
        n_soft,
        d,
        k_sq,
        scale_factor,
        vc.standardize,
    )?;
    sess.rms_norm(d_pooled, None, d_pre_proj, n_soft, d, eps)?;
    let out_text_d = linear_device(
        &mut sess,
        model,
        "backbone.embed_vision.embedding_projection.weight",
        d_pre_proj,
        n_soft,
        d_projected,
    )?;
    ensure!(out_text_d == text_d);

    let mut projected = vec![0.0f32; n_soft * text_d];
    sess.copy_d2h_f32(&mut projected, d_projected)?;
    Ok((projected, prepool))
}
