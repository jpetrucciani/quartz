use crate::ops::{clippable_linear, linear_mapped};
use anyhow::{Result, ensure};
use quartz_format::MappedModel;
use quartz_kernels::{Backend, axpy_f32_fast, dot_f32_fast, pool, rms_norm_rows, silu, softmax_inplace, softplus};
use quartz_media::{AUDIO_NUM_MEL_BINS, AudioMelOutput};

/// 2D convolution (`kernel=3x3, stride=2, pad=1, bias=False`) + LayerNorm(no bias) + ReLU.
/// Input layout: `[in_c, h, w]`, Output layout: `[out_c, h_out, w_out]`.
pub(crate) fn conv2d_stride2_ln_relu(
    x: &[f32],
    in_c: usize,
    h: usize,
    w: usize,
    weight: &[f32], // [out_c, in_c, 3, 3]
    out_c: usize,
    ln_weight: &[f32], // [out_c]
    eps: f32,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h + 2 - 3) / 2 + 1;
    let w_out = (w + 2 - 3) / 2 + 1;
    let mut y = vec![0.0f32; out_c * h_out * w_out];

    // Compute per spatial position (oh, ow) so LayerNorm over `out_c` is local & fast
    let mut spatial_buf = vec![0.0f32; h_out * w_out * out_c];
    let sb_addr = spatial_buf.as_mut_ptr() as usize;
    let total_pos = h_out * w_out;
    let chunk_pos = 64usize;
    let n_p_chunks = (total_pos + chunk_pos - 1) / chunk_pos;
    pool::parallel_for(n_p_chunks, |ci| {
        let p0 = ci * chunk_pos;
        let p1 = (p0 + chunk_pos).min(total_pos);
        for pos in p0..p1 {
            let dst = unsafe { std::slice::from_raw_parts_mut((sb_addr as *mut f32).add(pos * out_c), out_c) };
            let oh = pos / w_out;
            let ow = pos % w_out;
            for oc in 0..out_c {
                let mut acc = 0.0f32;
                let w_oc = oc * in_c * 9;
                for ic in 0..in_c {
                    let x_ic = ic * h * w;
                    let w_ic = w_oc + ic * 9;
                    for kh in 0..3usize {
                        let ih = (oh * 2 + kh) as isize - 1;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let ih_u = ih as usize;
                        for kw in 0..3usize {
                            let iw = (ow * 2 + kw) as isize - 1;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            acc += x[x_ic + ih_u * w + iw as usize] * weight[w_ic + kh * 3 + kw];
                        }
                    }
                }
                dst[oc] = acc;
            }
            // LayerNorm(out_c, bias=False) + ReLU
            let mut mean = 0.0f64;
            for &v in dst.iter() {
                mean += v as f64;
            }
            mean /= out_c as f64;
            let mut var = 0.0f64;
            for &v in dst.iter() {
                let d = v as f64 - mean;
                var += d * d;
            }
            var /= out_c as f64;
            let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
            let mean_f = mean as f32;
            for oc in 0..out_c {
                let v = (dst[oc] - mean_f) * inv_std * ln_weight[oc];
                dst[oc] = v.max(0.0);
            }
        }
    });

    for oh in 0..h_out {
        for ow in 0..w_out {
            let src = &spatial_buf[(oh * w_out + ow) * out_c..(oh * w_out + ow + 1) * out_c];
            for oc in 0..out_c {
                y[(oc * h_out + oh) * w_out + ow] = src[oc];
            }
        }
    }
    (y, h_out, w_out)
}

/// Sinusoidal relative positional encoding matching `Gemma4AudioRelPositionalEncoding`.
pub(crate) fn build_audio_rel_pos_enc(context_size: usize, d: usize) -> Vec<f32> {
    let pos_len = context_size / 2 + 1;
    let half = d / 2;
    let log_inc = (10000.0f64).ln() / ((half.saturating_sub(1)).max(1) as f64);
    let mut inv_ts = vec![0.0f64; half];
    for i in 0..half {
        inv_ts[i] = (-(i as f64) * log_inc).exp();
    }
    let mut out = vec![0.0f32; pos_len * d];
    for idx in 0..pos_len {
        let p = ((context_size / 2) as isize - idx as isize) as f64;
        let row = &mut out[idx * d..(idx + 1) * d];
        for i in 0..half {
            let ang = p * inv_ts[i];
            row[i] = ang.sin() as f32;
            row[half + i] = ang.cos() as f32;
        }
    }
    out
}

fn audio_feed_forward(
    backend: &dyn Backend,
    model: &MappedModel,
    prefix: &str,
    hidden: &mut [f32],
    seq_len: usize,
    d: usize,
    eps: f32,
    res_weight: f32,
    use_clipped: bool,
) -> Result<()> {
    let residual = hidden.to_vec();
    let pre_w = model.tensor_f32(&format!("{prefix}.pre_layer_norm.weight"))?;
    let mut normed = vec![0.0f32; seq_len * d];
    rms_norm_rows(hidden, Some(pre_w), seq_len, d, eps, &mut normed);

    let (mut h1, _) = clippable_linear(
        backend,
        model,
        &format!("{prefix}.ffw_layer_1"),
        &normed,
        seq_len,
        use_clipped,
    )?;
    for v in &mut h1 {
        *v = silu(*v);
    }

    let (h2, _) = clippable_linear(
        backend,
        model,
        &format!("{prefix}.ffw_layer_2"),
        &h1,
        seq_len,
        use_clipped,
    )?;
    let post_w = model.tensor_f32(&format!("{prefix}.post_layer_norm.weight"))?;
    rms_norm_rows(&h2, Some(post_w), seq_len, d, eps, &mut normed);

    for i in 0..(seq_len * d) {
        hidden[i] = residual[i] + normed[i] * res_weight;
    }
    Ok(())
}

/// Run the frozen Gemma 4 Audio USM-Conformer + `embed_audio` projector.
/// Returns `[num_soft_tokens, text_hidden_size]` ready to scatter into `inputs_embeds`.
pub fn encode_audio(
    backend: &dyn Backend,
    model: &MappedModel,
    mel: &AudioMelOutput,
) -> Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        return crate::cuda_audio::encode_audio_cuda_resident(cuda, model, mel);
    }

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

    // Apply input mask (all valid frames from single unbatched audio)
    let mut x0 = mel.features.clone();
    for t in 0..t_in {
        if !mel.mask[t] {
            for f in 0..AUDIO_NUM_MEL_BINS {
                x0[t * AUDIO_NUM_MEL_BINS + f] = 0.0;
            }
        }
    }

    // 1. Subsampling Conv Projection (layer0: 1 -> 128, layer1: 128 -> 32)
    let c0 = ac.subsampling_conv_channels[0];
    let c1 = ac.subsampling_conv_channels[1];
    let w0 = model.tensor_to_f32_vec("backbone.audio_tower.subsample_conv_projection.layer0.conv.weight")?;
    let ln0 = model.tensor_f32("backbone.audio_tower.subsample_conv_projection.layer0.norm.weight")?;
    let (h0, t1, f1) = conv2d_stride2_ln_relu(&x0, 1, t_in, AUDIO_NUM_MEL_BINS, &w0, c0, ln0, eps);

    // Mask step 1
    let mut mask1: Vec<bool> = (0..t1).map(|i| mel.mask.get(i * 2).copied().unwrap_or(false)).collect();
    let mut h0_masked = h0;
    for oc in 0..c0 {
        for t in 0..t1 {
            if !mask1[t] {
                let off = (oc * t1 + t) * f1;
                for f in 0..f1 {
                    h0_masked[off + f] = 0.0;
                }
            }
        }
    }

    let w1 = model.tensor_to_f32_vec("backbone.audio_tower.subsample_conv_projection.layer1.conv.weight")?;
    let ln1 = model.tensor_f32("backbone.audio_tower.subsample_conv_projection.layer1.norm.weight")?;
    let (h1, t2, f2) = conv2d_stride2_ln_relu(&h0_masked, c0, t1, f1, &w1, c1, ln1, eps);
    mask1 = (0..t2).map(|i| mask1.get(i * 2).copied().unwrap_or(false)).collect();

    // Permute [c1, t2, f2] -> [t2, f2 * c1] matching permute(0, 2, 3, 1).reshape(B, T, -1)
    let flat_dim = f2 * c1;
    let mut sub_flat = vec![0.0f32; t2 * flat_dim];
    for t in 0..t2 {
        for f in 0..f2 {
            for c in 0..c1 {
                sub_flat[t * flat_dim + f * c1 + c] = h1[(c * t2 + t) * f2 + f];
            }
        }
    }

    let (mut hidden, out_d) = linear_mapped(
        backend,
        model,
        "backbone.audio_tower.subsample_conv_projection.input_proj_linear.weight",
        None,
        &sub_flat,
        t2,
    )?;
    ensure!(out_d == d);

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
    let left_pad = conv_k - 1;

    // 2. 12 Conformer Layers
    let mut normed = vec![0.0f32; seq_len * d];
    for layer_idx in 0..ac.num_layers {
        let pfx = format!("backbone.audio_tower.layers.{layer_idx}");

        // 2a. Feed-forward 1 (half-step residual)
        audio_feed_forward(
            backend,
            model,
            &format!("{pfx}.feed_forward1"),
            &mut hidden,
            seq_len,
            d,
            eps,
            ac.residual_weight,
            ac.use_clipped_linears,
        )?;

        // 2b. Chunked Local Relative-Position Self-Attention
        let res_attn = hidden.clone();
        let norm_pre = model.tensor_f32(&format!("{pfx}.norm_pre_attn.weight"))?;
        rms_norm_rows(&hidden, Some(norm_pre), seq_len, d, eps, &mut normed);

        let (mut q, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.q_proj"),
            &normed,
            seq_len,
            ac.use_clipped_linears,
        )?;
        let (mut k, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.k_proj"),
            &normed,
            seq_len,
            ac.use_clipped_linears,
        )?;
        let (v, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.v_proj"),
            &normed,
            seq_len,
            ac.use_clipped_linears,
        )?;
        let per_dim_scale = model.tensor_f32(&format!("{pfx}.self_attn.per_dim_scale"))?;
        let scaled_dim: Vec<f32> = per_dim_scale.iter().map(|&x| q_scale * softplus(x)).collect();

        for t in 0..seq_len {
            for h in 0..n_heads {
                let off = (t * n_heads + h) * head_dim;
                for c in 0..head_dim {
                    q[off + c] *= scaled_dim[c];
                    k[off + c] *= k_scale;
                }
            }
        }

        let (rel_k, _) = linear_mapped(
            backend,
            model,
            &format!("{pfx}.self_attn.relative_k_proj.weight"),
            None,
            &rel_pos,
            pos_len,
        )?;

        // Exact chunked local attention matching Gemma4AudioAttention._convert_to_block / _extract_block_context / _rel_shift
        let num_blocks = (seq_len + chunk_size - 1) / chunk_size;
        let mut attn_out = vec![0.0f32; seq_len * d];

        // Parallelize per block via FastPool so `_rel_shift` can read exact `src_row` within each chunk
        let attn_addr = attn_out.as_mut_ptr() as usize;
        pool::parallel_for(num_blocks, |blk| {
            let blk_start = blk * chunk_size;
            let blk_len = (seq_len - blk_start).min(chunk_size);
            let blk_out = unsafe {
                std::slice::from_raw_parts_mut((attn_addr as *mut f32).add(blk_start * d), blk_len * d)
            };
            let mut logits = vec![-1e9f32; context_size];
            let mut bd_raw = vec![0.0f32; chunk_size * pos_len];

            for h in 0..n_heads {
                bd_raw.fill(0.0);
                for li in 0..blk_len {
                    let qi = blk_start + li;
                    let q_vec = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                    for p in 0..pos_len {
                        let rk = &rel_k[(p * n_heads + h) * head_dim..(p * n_heads + h + 1) * head_dim];
                        bd_raw[li * pos_len + p] = dot_f32_fast(q_vec, rk);
                    }
                }

                for li in 0..blk_len {
                    let qi = blk_start + li;
                    let q_vec = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];

                    for ctx_j in 0..context_size {
                        let kj_signed = (blk_start as isize) - (max_past as isize) + (ctx_j as isize);
                        let dist = (qi as isize) - kj_signed;
                        if kj_signed < 0
                            || kj_signed >= seq_len as isize
                            || !mask1[kj_signed as usize]
                            || dist < 0
                            || dist >= max_past as isize
                        {
                            logits[ctx_j] = -1e9;
                            continue;
                        }
                        let kj = kj_signed as usize;
                        let k_vec = &k[(kj * n_heads + h) * head_dim..(kj * n_heads + h + 1) * head_dim];
                        let ac_dot = dot_f32_fast(q_vec, k_vec);
                        let flat_pos = li * context_size + ctx_j;
                        let src_row = flat_pos / (context_size + 1);
                        let src_col = flat_pos % (context_size + 1);
                        let bd_val = if src_col < pos_len {
                            bd_raw[src_row * pos_len + src_col]
                        } else {
                            0.0
                        };

                        let mut w = ac_dot + bd_val;
                        w = (w / softcap).tanh() * softcap;
                        logits[ctx_j] = w;
                    }

                    softmax_inplace(&mut logits);
                    let out_h = &mut blk_out[li * d + h * head_dim..li * d + (h + 1) * head_dim];
                    for ctx_j in 0..context_size {
                        let kj_signed = (blk_start as isize) - (max_past as isize) + (ctx_j as isize);
                        if kj_signed < 0 || kj_signed >= seq_len as isize {
                            continue;
                        }
                        let w = logits[ctx_j];
                        if w == 0.0 {
                            continue;
                        }
                        let kj = kj_signed as usize;
                        let v_vec = &v[(kj * n_heads + h) * head_dim..(kj * n_heads + h + 1) * head_dim];
                        axpy_f32_fast(w, v_vec, out_h);
                    }
                }
            }
        });

        let (post_attn, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.self_attn.post"),
            &attn_out,
            seq_len,
            ac.use_clipped_linears,
        )?;
        let norm_post = model.tensor_f32(&format!("{pfx}.norm_post_attn.weight"))?;
        rms_norm_rows(&post_attn, Some(norm_post), seq_len, d, eps, &mut normed);
        for i in 0..(seq_len * d) {
            hidden[i] = res_attn[i] + normed[i];
        }

        // 2c. LightConv1d block
        let res_conv = hidden.clone();
        let lconv_pre = model.tensor_f32(&format!("{pfx}.lconv1d.pre_layer_norm.weight"))?;
        rms_norm_rows(&hidden, Some(lconv_pre), seq_len, d, eps, &mut normed);
        let (lin_start, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.lconv1d.linear_start"),
            &normed,
            seq_len,
            ac.use_clipped_linears,
        )?;
        // GLU along last dim [seq_len, 2*d] -> [seq_len, d]
        let mut glu_out = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let src = &lin_start[t * 2 * d..(t + 1) * 2 * d];
            let dst = &mut glu_out[t * d..(t + 1) * d];
            for c in 0..d {
                let sig = 1.0 / (1.0 + (-src[d + c]).exp());
                dst[c] = src[c] * sig;
            }
        }
        // Causal depthwise Conv1d (kernel_size=5, left_pad=4, groups=d)
        let dw_w = model.tensor_to_f32_vec(&format!("{pfx}.lconv1d.depthwise_conv1d.weight"))?; // [d, 1, k]
        let mut dw_out = vec![0.0f32; seq_len * d];
        let dw_addr = dw_out.as_mut_ptr() as usize;
        let chunk_dw = 16usize;
        let n_dw = (seq_len + chunk_dw - 1) / chunk_dw;
        pool::parallel_for(n_dw, |ci| {
            let t0 = ci * chunk_dw;
            let t1 = (t0 + chunk_dw).min(seq_len);
            for t in t0..t1 {
                let dst = unsafe { std::slice::from_raw_parts_mut((dw_addr as *mut f32).add(t * d), d) };
                for c in 0..d {
                    let mut acc = 0.0f32;
                    let w_c = &dw_w[c * conv_k..(c + 1) * conv_k];
                    for j in 0..conv_k {
                        let src_t = t as isize + j as isize - left_pad as isize;
                        if src_t >= 0 && (src_t as usize) < seq_len {
                            acc += glu_out[src_t as usize * d + c] * w_c[j];
                        }
                    }
                    dst[c] = acc;
                }
            }
        });
        let conv_norm_w = model.tensor_f32(&format!("{pfx}.lconv1d.conv_norm.weight"))?;
        rms_norm_rows(&dw_out, Some(conv_norm_w), seq_len, d, eps, &mut normed);
        for v in &mut normed {
            *v = silu(*v);
        }
        let (lin_end, _) = clippable_linear(
            backend,
            model,
            &format!("{pfx}.lconv1d.linear_end"),
            &normed,
            seq_len,
            ac.use_clipped_linears,
        )?;
        for i in 0..(seq_len * d) {
            hidden[i] = res_conv[i] + lin_end[i];
        }

        // 2d. Feed-forward 2 + norm_out
        audio_feed_forward(
            backend,
            model,
            &format!("{pfx}.feed_forward2"),
            &mut hidden,
            seq_len,
            d,
            eps,
            ac.residual_weight,
            ac.use_clipped_linears,
        )?;
        let norm_out_w = model.tensor_f32(&format!("{pfx}.norm_out.weight"))?;
        rms_norm_rows(&hidden, Some(norm_out_w), seq_len, d, eps, &mut normed);
        hidden.copy_from_slice(&normed);
    }

    // 3. Audio output_proj (with bias) -> strip padded frames -> embed_audio (RMSNorm(no scale) -> Linear)
    let (proj_1536, out_dim) = linear_mapped(
        backend,
        model,
        "backbone.audio_tower.output_proj.weight",
        Some("backbone.audio_tower.output_proj.bias"),
        &hidden,
        seq_len,
    )?;
    ensure!(out_dim == ac.output_proj_dims);

    // Strip invalid frames (mirrors `audio_features[audio_mask_from_encoder]`)
    let mut valid_feats = Vec::with_capacity(mel.num_soft_tokens * out_dim);
    for t in 0..seq_len {
        if mask1[t] {
            valid_feats.extend_from_slice(&proj_1536[t * out_dim..(t + 1) * out_dim]);
        }
    }
    let n_soft = valid_feats.len() / out_dim;

    let mut pre_emb = vec![0.0f32; valid_feats.len()];
    rms_norm_rows(&valid_feats, None, n_soft, out_dim, eps, &mut pre_emb);
    let (embedded, text_d) = linear_mapped(
        backend,
        model,
        "backbone.embed_audio.embedding_projection.weight",
        None,
        &pre_emb,
        n_soft,
    )?;
    ensure!(text_d == model.manifest.hidden_size);
    Ok(embedded)
}
