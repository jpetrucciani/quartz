use crate::ops::{clippable_linear, linear_mapped};
use anyhow::{Result, ensure};
use quartz_format::MappedModel;
use quartz_kernels::{Backend, axpy_f32_fast, dot_f32_fast, gelu_pytorch_tanh, pool, rms_norm_rows, softmax_inplace};
use quartz_media::ImagePatchOutput;

/// Apply 2D axial multidimensional RoPE (`H-H-W-W` split across first/second half of `head_dim`)
/// to `[seq, n_heads, head_dim]` in-place, matching `Gemma4VisionRotaryEmbedding` + `apply_multidimensional_rope`.
fn apply_vision_2d_rope_inplace(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    position_ids: &[[i32; 2]],
    theta: f32,
) {
    let spatial_dim = head_dim / 2; // 32 for head_dim=64
    let quarter = spatial_dim / 2; // 16
    let mut inv_freq = vec![0.0f32; quarter];
    for i in 0..quarter {
        inv_freq[i] = (1.0 / (theta as f64).powf((2 * i) as f64 / spatial_dim as f64)) as f32;
    }

    for t in 0..seq_len {
        let px = position_ids[t][0] as f32;
        let py = position_ids[t][1] as f32;
        if position_ids[t][0] < 0 {
            continue;
        }
        let mut cos_x = [0.0f32; 64];
        let mut sin_x = [0.0f32; 64];
        let mut cos_y = [0.0f32; 64];
        let mut sin_y = [0.0f32; 64];
        for i in 0..quarter {
            let ax = px * inv_freq[i];
            cos_x[i] = ax.cos();
            sin_x[i] = ax.sin();
            let ay = py * inv_freq[i];
            cos_y[i] = ay.cos();
            sin_y[i] = ay.sin();
        }
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            // Dim 0 (x): channels [0..spatial_dim]
            for i in 0..quarter {
                let x1 = x[base + i];
                let x2 = x[base + quarter + i];
                x[base + i] = x1 * cos_x[i] - x2 * sin_x[i];
                x[base + quarter + i] = x2 * cos_x[i] + x1 * sin_x[i];
            }
            // Dim 1 (y): channels [spatial_dim..head_dim]
            let y_base = base + spatial_dim;
            for i in 0..quarter {
                let y1 = x[y_base + i];
                let y2 = x[y_base + quarter + i];
                x[y_base + i] = y1 * cos_y[i] - y2 * sin_y[i];
                x[y_base + quarter + i] = y2 * cos_y[i] + y1 * sin_y[i];
            }
        }
    }
}

/// Optional native pre-pool SigLIP patch embeddings (`~71x71` grid, `D_vis = 768`) used by
/// Quartz v4's `box_refine_*` local refinement head. Only populated when a v4 refine head is loaded
/// and the request contains a `box` field (zero overhead for v1/v2/v3 or non-box requests!).
#[derive(Debug, Clone)]
pub struct PrepoolVisionPatches {
    pub hidden: Vec<f32>,      // [num_patches * hidden_dim]
    pub coords: Vec<[f32; 2]>, // [num_patches] normalized (x, y) in [0, 1]
    pub num_patches: usize,
    pub hidden_dim: usize,
    pub grid_w: usize,
    pub grid_h: usize,
}

/// Compute normalized `(x, y)` center coordinates and `(grid_w, grid_h)` for valid pre-pool patches.
pub(crate) fn compute_prepool_coords(valid_pos: &[[i32; 2]]) -> (Vec<[f32; 2]>, usize, usize) {
    let gw = valid_pos.iter().map(|p| p[0].max(0) as usize).max().unwrap_or(0) + 1;
    let gh = valid_pos.iter().map(|p| p[1].max(0) as usize).max().unwrap_or(0) + 1;
    let gw_f = gw as f32;
    let gh_f = gh as f32;
    let coords = valid_pos
        .iter()
        .map(|p| [(p[0].max(0) as f32 + 0.5) / gw_f, (p[1].max(0) as f32 + 0.5) / gh_f])
        .collect();
    (coords, gw, gh)
}

/// Run the frozen Gemma 4 Vision ViT encoder + 3x3 spatial pooler + `embed_vision` projector.
/// Returns `[num_soft_tokens, text_hidden_size]` ready to scatter into `inputs_embeds`.
pub fn encode_image(
    backend: &dyn Backend,
    model: &MappedModel,
    patches: &ImagePatchOutput,
) -> Result<Vec<f32>> {
    let (proj, _) = encode_image_with_prepool(backend, model, patches, false)?;
    Ok(proj)
}

/// Same as `encode_image`, optionally returning the pre-pool `71x71` SigLIP patch embeddings.
pub fn encode_image_with_prepool(
    backend: &dyn Backend,
    model: &MappedModel,
    patches: &ImagePatchOutput,
    need_prepool: bool,
) -> Result<(Vec<f32>, Option<PrepoolVisionPatches>)> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        return crate::cuda_vision::encode_image_cuda_resident_with_prepool(cuda, model, patches, need_prepool);
    }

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

    // Only process valid (non-padding) patches — mathematically identical to masked padding
    // since padding positions are masked in attention and zeroed before pooling!
    let mut scaled_px = vec![0.0f32; n_valid * patch_dim];
    for i in 0..(n_valid * patch_dim) {
        scaled_px[i] = 2.0 * (patches.pixel_values[i] - 0.5);
    }

    let (mut hidden, out_d) = linear_mapped(
        backend,
        model,
        "backbone.vision_tower.patch_embedder.input_proj.weight",
        None,
        &scaled_px,
        n_valid,
    )?;
    ensure!(out_d == d);

    // Add learned 2D position embeddings from `position_embedding_table` [2, pos_size, d]
    let pos_table = model.tensor_to_f32_vec("backbone.vision_tower.patch_embedder.position_embedding_table")?;
    let pos_stride = vc.position_embedding_size * d;
    for p in 0..n_valid {
        let px = patches.position_ids[p][0].max(0) as usize;
        let py = patches.position_ids[p][1].max(0) as usize;
        let x_off = px * d;
        let y_off = pos_stride + py * d;
        let dst = &mut hidden[p * d..(p + 1) * d];
        for i in 0..d {
            dst[i] += pos_table[x_off + i] + pos_table[y_off + i];
        }
    }

    let valid_pos = &patches.position_ids[..n_valid];

    // 16 Vision Encoder Layers
    let mut normed = vec![0.0f32; n_valid * d];
    for layer_idx in 0..vc.num_layers {
        let pfx = format!("backbone.vision_tower.encoder.layers.{layer_idx}");
        let residual = hidden.clone();

        // 1. Pre-attention RMSNorm
        let in_ln = model.tensor_f32(&format!("{pfx}.input_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(in_ln), n_valid, d, eps, &mut normed);

        // 2. Q, K, V projections (clippable)
        let (mut q, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.q_proj"),
            &normed,
            n_valid,
            vc.use_clipped_linears,
        )?;
        let (mut k, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.k_proj"),
            &normed,
            n_valid,
            vc.use_clipped_linears,
        )?;
        let (mut v, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.v_proj"),
            &normed,
            n_valid,
            vc.use_clipped_linears,
        )?;

        // Q/K/V RMSNorms (v_norm has with_scale=False)
        let q_nw = model.tensor_f32(&format!("{pfx}.self_attn.q_norm.weight"))?;
        let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
        let mut q_tmp = vec![0.0f32; q.len()];
        let mut k_tmp = vec![0.0f32; k.len()];
        let mut v_tmp = vec![0.0f32; v.len()];
        rms_norm_rows(&q, Some(q_nw), n_valid * n_heads, head_dim, eps, &mut q_tmp);
        rms_norm_rows(&k, Some(k_nw), n_valid * n_heads, head_dim, eps, &mut k_tmp);
        rms_norm_rows(&v, None, n_valid * n_heads, head_dim, eps, &mut v_tmp);
        q = q_tmp;
        k = k_tmp;
        v = v_tmp;

        // 2D axial RoPE on Q and K
        apply_vision_2d_rope_inplace(&mut q, n_valid, n_heads, head_dim, valid_pos, vc.rope_theta);
        apply_vision_2d_rope_inplace(&mut k, n_valid, n_heads, head_dim, valid_pos, vc.rope_theta);

        // Bidirectional multi-head self-attention (scaling = 1.0)
        let mut attn_out = vec![0.0f32; n_valid * d];
        let attn_addr = attn_out.as_mut_ptr() as usize;
        let chunk_v = if n_valid >= 64 { 8 } else { 1 };
        let n_v_chunks = (n_valid + chunk_v - 1) / chunk_v;
        pool::parallel_for(n_v_chunks, |ci| {
            let q0 = ci * chunk_v;
            let q1 = (q0 + chunk_v).min(n_valid);
            let mut scores = vec![0.0f32; n_valid];
            for qi in q0..q1 {
                let out_row = unsafe { std::slice::from_raw_parts_mut((attn_addr as *mut f32).add(qi * d), d) };
                for h in 0..n_heads {
                    let q_vec = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                    for ki in 0..n_valid {
                        let k_vec = &k[(ki * n_heads + h) * head_dim..(ki * n_heads + h + 1) * head_dim];
                        scores[ki] = dot_f32_fast(q_vec, k_vec);
                    }
                    softmax_inplace(&mut scores);
                    let out_h = &mut out_row[h * head_dim..(h + 1) * head_dim];
                    for ki in 0..n_valid {
                        let w = scores[ki];
                        let v_vec = &v[(ki * n_heads + h) * head_dim..(ki * n_heads + h + 1) * head_dim];
                        axpy_f32_fast(w, v_vec, out_h);
                    }
                }
            }
        });

        let (proj_out, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.o_proj"),
            &attn_out,
            n_valid,
            vc.use_clipped_linears,
        )?;

        let post_attn_ln = model.tensor_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        rms_norm_rows(&proj_out, Some(post_attn_ln), n_valid, d, eps, &mut normed);
        for i in 0..(n_valid * d) {
            hidden[i] = residual[i] + normed[i];
        }

        // 3. MLP block (GeGLU tanh)
        let residual2 = hidden.clone();
        let pre_ff_ln = model.tensor_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(pre_ff_ln), n_valid, d, eps, &mut normed);

        let (mut gate, inter) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.mlp.gate_proj"),
            &normed,
            n_valid,
            vc.use_clipped_linears,
        )?;
        let (up, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.mlp.up_proj"),
            &normed,
            n_valid,
            vc.use_clipped_linears,
        )?;
        let total_v = gate.len();
        let g_addr = gate.as_mut_ptr() as usize;
        let chunk_g = 32768usize;
        let n_g = (total_v + chunk_g - 1) / chunk_g;
        pool::parallel_for(n_g, |ci| {
            let s = ci * chunk_g;
            let e = (s + chunk_g).min(total_v);
            let gp = g_addr as *mut f32;
            for idx in s..e {
                unsafe {
                    let p = gp.add(idx);
                    *p = gelu_pytorch_tanh(*p) * up[idx];
                }
            }
        });
        let _ = inter;

        let (mlp_out, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.mlp.down_proj"),
            &gate,
            n_valid,
            vc.use_clipped_linears,
        )?;
        let post_ff_ln = model.tensor_f32(&format!("{pfx}.post_feedforward_layernorm.weight"))?;
        rms_norm_rows(&mlp_out, Some(post_ff_ln), n_valid, d, eps, &mut normed);
        for i in 0..(n_valid * d) {
            hidden[i] = residual2[i] + normed[i];
        }
    }

    // 4. Gemma4VisionPooler: k x k average pool by patch coordinates * sqrt(d)
    let k = vc.pooling_kernel_size;
    let k_sq = (k * k) as f32;
    let max_x = valid_pos.iter().map(|p| p[0]).max().unwrap_or(0) as usize + 1;
    let grid_w = max_x / k;
    let n_soft = patches.num_soft_tokens;
    let mut pooled = vec![0.0f32; n_soft * d];
    for p in 0..n_valid {
        let gx = (valid_pos[p][0] as usize) / k;
        let gy = (valid_pos[p][1] as usize) / k;
        let out_idx = gx + grid_w * gy;
        if out_idx < n_soft {
            let src = &hidden[p * d..(p + 1) * d];
            let dst = &mut pooled[out_idx * d..(out_idx + 1) * d];
            for i in 0..d {
                dst[i] += src[i] / k_sq;
            }
        }
    }

    let root_d = (d as f32).sqrt();
    for v in &mut pooled {
        *v *= root_d;
    }

    if vc.standardize {
        let bias = model.tensor_f32("backbone.vision_tower.std_bias")?;
        let scale = model.tensor_f32("backbone.vision_tower.std_scale")?;
        for s in 0..n_soft {
            let row = &mut pooled[s * d..(s + 1) * d];
            for i in 0..d {
                row[i] = (row[i] - bias[i]) * scale[i];
            }
        }
    }

    // 5. Gemma4MultimodalEmbedder (`embed_vision`): RMSNorm(no scale) -> embedding_projection
    let mut pre_proj = vec![0.0f32; n_soft * d];
    rms_norm_rows(&pooled, None, n_soft, d, eps, &mut pre_proj);
    let (projected, out_text_d) = linear_mapped(
        backend,
        model,
        "backbone.embed_vision.embedding_projection.weight",
        None,
        &pre_proj,
        n_soft,
    )?;
    ensure!(out_text_d == model.manifest.hidden_size);
    let prepool = if need_prepool {
        let (coords, grid_w, grid_h) = compute_prepool_coords(valid_pos);
        Some(PrepoolVisionPatches {
            coords,
            hidden,
            num_patches: n_valid,
            hidden_dim: d,
            grid_w,
            grid_h,
        })
    } else {
        None
    };
    Ok((projected, prepool))
}
