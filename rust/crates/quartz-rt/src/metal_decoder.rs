use crate::decoder::{CachedLayerKv, DecoderDebugTrace};
use crate::ops::build_rope_1d;
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::apple::metal_gpu::{MetalBackend, MetalInner};
use metal::{Buffer, CommandBufferRef};
use std::collections::HashMap;

fn cached_norm_buf(g: &mut MetalInner, model: &MappedModel, name: &str) -> Result<Buffer> {
    let w = model.tensor_f32(name)?;
    let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) };
    Ok(g.get_or_upload_bytes((w.as_ptr() as usize, bytes.len()), bytes))
}

fn linear_metal(
    g: &mut MetalInner,
    cb: &CommandBufferRef,
    model: &MappedModel,
    weight_name: &str,
    a: &Buffer,
    m: usize,
    out: &Buffer,
) -> Result<usize> {
    let (view, shape) = model.tensor_view(weight_name)?;
    ensure!(shape.len() == 2, "Expected 2D weight for {weight_name}");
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

/// Single-command-buffer GPU-resident Apple Metal Gemma 4 decoder (works for E2B 35L & E4B 42L!).
/// Zero CPU↔GPU copies on Apple Silicon Unified Memory (`StorageModeShared`).
#[allow(clippy::too_many_arguments)]
pub fn run_gemma4_decoder_metal_resident(
    metal: &MetalBackend,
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

    let (cos_sl, sin_sl) = build_rope_1d(seq_len, pos_offset, sliding_head_dim, m.rope_sliding_theta, 1.0);
    let (cos_fu, sin_fu) = build_rope_1d(
        seq_len,
        pos_offset,
        full_head_dim,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    let mut g = metal.lock()?;
    let b_hidden = g.upload_shared_f32(inputs_embeds);
    let b_normed = g.alloc_shared_f32(seq_len * d);
    let b_proj_tmp = g.alloc_shared_f32(seq_len * d);

    let b_q_raw = g.alloc_shared_f32(seq_len * n_heads * max_head_dim);
    let b_q = g.alloc_shared_f32(seq_len * n_heads * max_head_dim);
    let b_attn_out = g.alloc_shared_f32(seq_len * n_heads * max_head_dim);

    let b_k_raw = g.alloc_shared_f32(seq_len * max_kv_heads * max_head_dim);
    let b_v_raw = g.alloc_shared_f32(seq_len * max_kv_heads * max_head_dim);
    let b_k_new = g.alloc_shared_f32(seq_len * max_kv_heads * max_head_dim);
    let b_v_new = g.alloc_shared_f32(seq_len * max_kv_heads * max_head_dim);

    let b_gate = g.alloc_shared_f32(seq_len * max_mlp_inter);
    let b_up = g.alloc_shared_f32(seq_len * max_mlp_inter);

    let b_cos_sl = g.upload_shared_f32(&cos_sl);
    let b_sin_sl = g.upload_shared_f32(&sin_sl);
    let b_cos_fu = g.upload_shared_f32(&cos_fu);
    let b_sin_fu = g.upload_shared_f32(&sin_fu);

    let cb = g.queue.new_command_buffer().to_owned();

    let b_ple_all: Option<Buffer> = if let Some(ref tok_ple) = token_ple_host {
        let b_tok_ple = g.upload_shared_f32(tok_ple);
        let b_proj_ple = g.alloc_shared_f32(seq_len * ple_total_dim);
        let b_ple_out = g.alloc_shared_f32(seq_len * ple_total_dim);
        let out_dim = linear_metal(
            &mut g,
            &cb,
            model,
            "backbone.language_model.per_layer_model_projection.weight",
            &b_hidden,
            seq_len,
            &b_proj_ple,
        )?;
        ensure!(out_dim == ple_total_dim);
        g.encode_scale(&cb, &b_proj_ple, (d as f32).powf(-0.5), seq_len * ple_total_dim);
        let b_ple_nw = cached_norm_buf(&mut g, model, "backbone.language_model.per_layer_projection_norm.weight")?;
        g.encode_rms_norm(&cb, &b_proj_ple, Some(&b_ple_nw), &b_ple_out, seq_len * num_layers, ple_d, eps);
        g.encode_ple_init(&cb, &b_ple_out, &b_tok_ple, seq_len * ple_total_dim);
        Some(b_ple_out)
    } else {
        None
    };
    let b_ple_gate = if ple_d > 0 { Some(g.alloc_shared_f32(seq_len * ple_d)) } else { None };

    let mut shared_kv_bufs: HashMap<&str, (Buffer, Buffer, usize, usize)> = HashMap::new();
    let mut cap_bufs: Vec<Option<(Buffer, Buffer, usize, usize)>> = if capture_kvs {
        vec![None; num_layers]
    } else {
        Vec::new()
    };
    let mut trace_bufs: Vec<(usize, Buffer)> = Vec::new();
    let mut keep_alive_bufs: Vec<Buffer> = Vec::new();

    for layer_idx in 0..num_layers {
        let pfx = format!("backbone.language_model.layers.{layer_idx}");
        let layer_type = m.layer_types[layer_idx].as_str();
        let is_sliding = layer_type == "sliding_attention";
        let head_dim = m.layer_head_dims[layer_idx];
        let kv_heads = m.layer_kv_heads[layer_idx];
        let kv_mode = m.kv_sharing_modes[layer_idx].as_deref().unwrap_or("");
        let is_kv_shared = kv_mode == "reuse";
        let store_kv = kv_mode == "store";

        let (b_cos, b_sin) = if is_sliding { (&b_cos_sl, &b_sin_sl) } else { (&b_cos_fu, &b_sin_fu) };

        let b_in_ln = cached_norm_buf(&mut g, model, &format!("{pfx}.input_layernorm.weight"))?;
        g.encode_rms_norm(&cb, &b_hidden, Some(&b_in_ln), &b_normed, seq_len, d, eps);

        let q_dim = linear_metal(&mut g, &cb, model, &format!("{pfx}.self_attn.q_proj.weight"), &b_normed, seq_len, &b_q_raw)?;
        ensure!(q_dim == n_heads * head_dim);
        let b_q_nw = cached_norm_buf(&mut g, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
        g.encode_rms_norm(&cb, &b_q_raw, Some(&b_q_nw), &b_q, seq_len * n_heads, head_dim, eps);
        g.encode_rope_1d(&cb, &b_q, b_cos, b_sin, seq_len, n_heads, head_dim);

        let (k_use, v_use, eff_kv_heads): (Buffer, Buffer, usize) = if is_kv_shared {
            let (sk, sv, skvh, shd) = shared_kv_bufs
                .get(layer_type)
                .ok_or_else(|| anyhow::anyhow!("Layer {layer_idx} missing shared KV for {layer_type}"))?;
            ensure!(*shd == head_dim);
            (sk.clone(), sv.clone(), *skvh)
        } else {
            linear_metal(&mut g, &cb, model, &format!("{pfx}.self_attn.k_proj.weight"), &b_normed, seq_len, &b_k_raw)?;
            linear_metal(&mut g, &cb, model, &format!("{pfx}.self_attn.v_proj.weight"), &b_normed, seq_len, &b_v_raw)?;
            let b_k_nw = cached_norm_buf(&mut g, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
            g.encode_rms_norm(&cb, &b_k_raw, Some(&b_k_nw), &b_k_new, seq_len * kv_heads, head_dim, eps);
            g.encode_rope_1d(&cb, &b_k_new, b_cos, b_sin, seq_len, kv_heads, head_dim);
            g.encode_rms_norm(&cb, &b_v_raw, None, &b_v_new, seq_len * kv_heads, head_dim, eps);

            let kv_stride = kv_heads * head_dim;
            let tot_elems = total_kv_len * kv_stride;
            let (k_src, v_src) = if let Some(past_slice) = past_kvs {
                if let Some(ref pkv) = past_slice[layer_idx] {
                    let kf = g.alloc_shared_f32(tot_elems);
                    let vf = g.alloc_shared_f32(tot_elems);
                    let past_k_buf = g.upload_shared_f32(&pkv.k);
                    let past_v_buf = g.upload_shared_f32(&pkv.v);
                    let blit = cb.new_blit_command_encoder();
                    let past_bytes = (pkv.k.len() * 4) as u64;
                    let cur_bytes = (seq_len * kv_stride * 4) as u64;
                    blit.copy_from_buffer(&past_k_buf, 0, &kf, 0, past_bytes);
                    blit.copy_from_buffer(&b_k_new, 0, &kf, past_bytes, cur_bytes);
                    blit.copy_from_buffer(&past_v_buf, 0, &vf, 0, past_bytes);
                    blit.copy_from_buffer(&b_v_new, 0, &vf, past_bytes, cur_bytes);
                    blit.end_encoding();
                    keep_alive_bufs.push(past_k_buf);
                    keep_alive_bufs.push(past_v_buf);
                    (kf, vf)
                } else {
                    (b_k_new.clone(), b_v_new.clone())
                }
            } else {
                (b_k_new.clone(), b_v_new.clone())
            };

            if capture_kvs {
                let ck = g.alloc_shared_f32(tot_elems);
                let cv = g.alloc_shared_f32(tot_elems);
                let blit = cb.new_blit_command_encoder();
                let nb = (tot_elems * 4) as u64;
                blit.copy_from_buffer(&k_src, 0, &ck, 0, nb);
                blit.copy_from_buffer(&v_src, 0, &cv, 0, nb);
                blit.end_encoding();
                cap_bufs[layer_idx] = Some((ck, cv, kv_heads, head_dim));
            }

            if store_kv {
                let sk = g.alloc_shared_f32(tot_elems);
                let sv = g.alloc_shared_f32(tot_elems);
                let blit = cb.new_blit_command_encoder();
                let nb = (tot_elems * 4) as u64;
                blit.copy_from_buffer(&k_src, 0, &sk, 0, nb);
                blit.copy_from_buffer(&v_src, 0, &sv, 0, nb);
                blit.end_encoding();
                shared_kv_bufs.insert(layer_type, (sk.clone(), sv.clone(), kv_heads, head_dim));
                (sk, sv, kv_heads)
            } else {
                keep_alive_bufs.push(k_src.clone());
                keep_alive_bufs.push(v_src.clone());
                (k_src, v_src, kv_heads)
            }
        };

        let sw = if is_sliding { sliding_window } else { 0 };
        g.encode_causal_attn(
            &cb,
            &b_q,
            &k_use,
            &v_use,
            &b_attn_out,
            seq_len,
            total_kv_len,
            pos_offset,
            n_heads,
            eff_kv_heads,
            head_dim,
            sw,
        );

        linear_metal(&mut g, &cb, model, &format!("{pfx}.self_attn.o_proj.weight"), &b_attn_out, seq_len, &b_proj_tmp)?;
        let b_post_attn_ln = cached_norm_buf(&mut g, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
        g.encode_rms_norm(&cb, &b_proj_tmp, Some(&b_post_attn_ln), &b_normed, seq_len, d, eps);
        g.encode_residual_add(&cb, &b_hidden, &b_normed, seq_len * d);

        // MLP (GeGLU tanh)
        let b_pre_ff_ln = cached_norm_buf(&mut g, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        g.encode_rms_norm(&cb, &b_hidden, Some(&b_pre_ff_ln), &b_normed, seq_len, d, eps);
        let mlp_inter = linear_metal(&mut g, &cb, model, &format!("{pfx}.mlp.gate_proj.weight"), &b_normed, seq_len, &b_gate)?;
        linear_metal(&mut g, &cb, model, &format!("{pfx}.mlp.up_proj.weight"), &b_normed, seq_len, &b_up)?;
        g.encode_geglu_tanh(&cb, &b_gate, &b_up, seq_len * mlp_inter);
        linear_metal(&mut g, &cb, model, &format!("{pfx}.mlp.down_proj.weight"), &b_gate, seq_len, &b_proj_tmp)?;
        let b_post_ff_ln = cached_norm_buf(&mut g, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;
        g.encode_rms_norm(&cb, &b_proj_tmp, Some(&b_post_ff_ln), &b_normed, seq_len, d, eps);
        g.encode_residual_add(&cb, &b_hidden, &b_normed, seq_len * d);

        // PLE
        if let (Some(b_ple), Some(b_pg)) = (&b_ple_all, &b_ple_gate) {
            linear_metal(&mut g, &cb, model, &format!("{pfx}.per_layer_input_gate.weight"), &b_hidden, seq_len, b_pg)?;
            g.encode_ple_gate(&cb, b_pg, b_ple, seq_len, num_layers, layer_idx, ple_d);
            linear_metal(&mut g, &cb, model, &format!("{pfx}.per_layer_projection.weight"), b_pg, seq_len, &b_proj_tmp)?;
            let b_post_ple_ln = cached_norm_buf(&mut g, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
            g.encode_rms_norm(&cb, &b_proj_tmp, Some(&b_post_ple_ln), &b_normed, seq_len, d, eps);
            g.encode_residual_add(&cb, &b_hidden, &b_normed, seq_len * d);
        }

        let layer_scalar = model
            .tensor_f32(&format!("{pfx}.layer_scalar"))
            .map(|s| s[0])
            .unwrap_or(1.0);
        if (layer_scalar - 1.0).abs() > 1e-7 {
            g.encode_scale(&cb, &b_hidden, layer_scalar, seq_len * d);
        }

        if record_layers.contains(&layer_idx) {
            let tb = g.alloc_shared_f32(seq_len * d);
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&b_hidden, 0, &tb, 0, (seq_len * d * 4) as u64);
            blit.end_encoding();
            trace_bufs.push((layer_idx, tb));
        }
    }

    let b_final_ln = cached_norm_buf(&mut g, model, "backbone.language_model.norm.weight")?;
    g.encode_rms_norm(&cb, &b_hidden, Some(&b_final_ln), &b_normed, seq_len, d, eps);

    // Commit ONE command buffer for ALL 35/42 layers and wait once!
    cb.commit();
    cb.wait_until_completed();

    let mut final_hidden = vec![0.0f32; seq_len * d];
    MetalInner::read_shared_f32(&b_normed, &mut final_hidden);

    let captured_kvs = if capture_kvs {
        let mut out_kvs = vec![None; num_layers];
        for (li, entry) in cap_bufs.into_iter().enumerate() {
            if let Some((ck, cv, kvh, hd)) = entry {
                let tot = total_kv_len * kvh * hd;
                let mut hk = vec![0.0f32; tot];
                let mut hv = vec![0.0f32; tot];
                MetalInner::read_shared_f32(&ck, &mut hk);
                MetalInner::read_shared_f32(&cv, &mut hv);
                out_kvs[li] = Some(CachedLayerKv {
                    k: hk,
                    v: hv,
                    kv_heads: kvh,
                    head_dim: hd,
                });
            }
        }
        Some(out_kvs)
    } else {
        None
    };

    let mut trace = DecoderDebugTrace {
        layer_outputs: HashMap::new(),
    };
    for (li, tb) in trace_bufs {
        let mut h_dbg = vec![0.0f32; seq_len * d];
        MetalInner::read_shared_f32(&tb, &mut h_dbg);
        trace.layer_outputs.insert(li, h_dbg);
    }

    Ok((final_hidden, captured_kvs, trace))
}
