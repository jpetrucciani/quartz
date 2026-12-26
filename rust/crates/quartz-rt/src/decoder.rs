use crate::ops::{apply_rope_1d_inplace, build_rope_1d, linear_mapped};
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::{
    Backend, axpy_f32_fast, dot_f32_fast, gelu_pytorch_tanh, pool, rms_norm_rows, softmax_inplace,
};
use std::collections::HashMap;
use std::sync::Mutex;

#[inline]
fn linear_into(
    backend: &dyn Backend,
    model: &MappedModel,
    weight_name: &str,
    input: &[f32],
    m: usize,
    out: &mut Vec<f32>,
) -> Result<usize> {
    let (view, shape) = model.tensor_view(weight_name)?;
    ensure!(shape.len() == 2, "Expected 2D weight for {weight_name}, got {:?}", shape);
    let n = shape[0];
    let k = shape[1];
    let need = m * n;
    if out.len() < need {
        out.resize(need, 0.0);
    }
    let a_s = &input[..m * k];
    let c_s = &mut out[..need];
    match view {
        TensorView::F32(w) => backend.gemm_f32(m, n, k, a_s, w, c_s)?,
        TensorView::F16(w) => backend.gemm_f16(m, n, k, a_s, w, c_s)?,
        TensorView::Int8 { data, scales } => backend.gemm_q8(m, n, k, a_s, data, scales, c_s)?,
        TensorView::Q4_0(raw) => backend.gemm_q4_0(m, n, k, a_s, raw, c_s)?,
        TensorView::Q3_0(raw) => backend.gemm_q3_0(m, n, k, a_s, raw, c_s)?,
        TensorView::NvFp4(raw) => backend.gemm_nvfp4(m, n, k, a_s, raw, c_s)?,
    }
    Ok(n)
}

#[derive(Clone)]
pub struct CachedLayerKv {
    pub k: Vec<f32>, // [prefix_len, n_kv_heads, head_dim]
    pub v: Vec<f32>, // [prefix_len, n_kv_heads, head_dim]
    pub kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Clone)]
pub struct CachedPrefix {
    pub prefix_len: usize,
    pub input_ids: Vec<u32>,
    pub state_span: (usize, usize),
    pub ponder_positions: Vec<usize>,
    pub media_frame_span: Option<(usize, usize)>,
    pub video_frame_spans: Vec<(usize, usize)>,
    pub image_token_span: Option<(usize, usize)>,
    pub image_grid_hw: Option<(usize, usize)>,
    pub text_token_span: Option<(usize, usize)>,
    pub text_char_offsets: Vec<(usize, usize)>,
    /// Stored for all non-shared layers (layers 0..14); None for `reuse` layers.
    pub layer_kvs: Vec<Option<CachedLayerKv>>,
    /// Final RMSNormed hidden states for `[0..prefix_len]`, shape `[prefix_len, hidden_size]`.
    pub final_hidden: Vec<f32>,
}

/// Thread-safe LRU static & longest-common-prefix KV cache (shared across `/v1/decide` & S1->S2!).
pub struct PrefixKvCache {
    max_entries: usize,
    entries: Mutex<HashMap<u64, CachedPrefix>>,
    lru: Mutex<(u64, Vec<(u64, CachedPrefix)>)>,
}

impl PrefixKvCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new(HashMap::new()),
            lru: Mutex::new((0, Vec::new())),
        }
    }

    pub fn get(&self, key: u64) -> Option<CachedPrefix> {
        self.entries.lock().ok()?.get(&key).cloned()
    }

    pub fn insert(&self, key: u64, val: CachedPrefix) {
        if let Ok(mut map) = self.entries.lock() {
            if map.len() >= self.max_entries {
                if let Some(&first_k) = map.keys().next() {
                    map.remove(&first_k);
                }
            }
            map.insert(key, val);
        }
    }

    /// Find the cached prefix with the longest common token prefix `lcp >= min_lcp`
    /// (strictly `< tokens.len()` so at least 1 suffix token executes) that also carries
    /// `final_hidden` states (for System-1 `/v1/decide` suffix reuse).
    /// Returns `(lcp_len, sliced_layer_kvs, sliced_final_hidden)`.
    pub fn find_longest_prefix(
        &self,
        tokens: &[u32],
        min_lcp: usize,
        hidden_size: usize,
    ) -> Option<(usize, Vec<Option<CachedLayerKv>>, Vec<f32>)> {
        if tokens.len() <= min_lcp {
            return None;
        }
        let max_lcp = tokens.len() - 1;
        let mut guard = self.lru.lock().ok()?;
        let mut best_idx: Option<usize> = None;
        let mut best_lcp: usize = 0;
        for (i, (_, entry)) in guard.1.iter().enumerate() {
            if entry.final_hidden.is_empty() {
                continue;
            }
            let max_hidden_lcp = entry.final_hidden.len() / hidden_size.max(1);
            let lcp = tokens
                .iter()
                .zip(entry.input_ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_lcp)
                .min(max_hidden_lcp);
            if lcp >= min_lcp && lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        guard.0 = guard.0.wrapping_add(1);
        let tick = guard.0;
        guard.1[idx].0 = tick;
        let entry = &guard.1[idx].1;
        let sliced_kvs: Vec<Option<CachedLayerKv>> = entry
            .layer_kvs
            .iter()
            .map(|opt| {
                opt.as_ref().map(|kv| {
                    let stride = kv.kv_heads * kv.head_dim;
                    let keep = best_lcp * stride;
                    CachedLayerKv {
                        k: kv.k[..keep.min(kv.k.len())].to_vec(),
                        v: kv.v[..keep.min(kv.v.len())].to_vec(),
                        kv_heads: kv.kv_heads,
                        head_dim: kv.head_dim,
                    }
                })
            })
            .collect();
        let h_keep = best_lcp * hidden_size;
        let sliced_hidden = entry.final_hidden[..h_keep].to_vec();
        Some((best_lcp, sliced_kvs, sliced_hidden))
    }

    /// Find the cached prefix with the longest common token prefix `lcp >= min_lcp`
    /// returning KV tensors only (no `final_hidden` copy), ideal for System-2 chat / escalate prefill reuse.
    pub fn find_longest_prefix_kv(
        &self,
        tokens: &[u32],
        min_lcp: usize,
    ) -> Option<(usize, Vec<Option<CachedLayerKv>>)> {
        if tokens.len() <= min_lcp {
            return None;
        }
        let max_lcp = tokens.len() - 1;
        let mut guard = self.lru.lock().ok()?;
        let mut best_idx: Option<usize> = None;
        let mut best_lcp: usize = 0;
        for (i, (_, entry)) in guard.1.iter().enumerate() {
            let lcp = tokens
                .iter()
                .zip(entry.input_ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_lcp);
            if lcp >= min_lcp && lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        guard.0 = guard.0.wrapping_add(1);
        let tick = guard.0;
        guard.1[idx].0 = tick;
        let entry = &guard.1[idx].1;
        let sliced_kvs: Vec<Option<CachedLayerKv>> = entry
            .layer_kvs
            .iter()
            .map(|opt| {
                opt.as_ref().map(|kv| {
                    let stride = kv.kv_heads * kv.head_dim;
                    let keep = best_lcp * stride;
                    CachedLayerKv {
                        k: kv.k[..keep.min(kv.k.len())].to_vec(),
                        v: kv.v[..keep.min(kv.v.len())].to_vec(),
                        kv_heads: kv.kv_heads,
                        head_dim: kv.head_dim,
                    }
                })
            })
            .collect();
        Some((best_lcp, sliced_kvs))
    }

    /// Insert or refresh a prefix KV entry in the LRU cache.
    pub fn insert_lru(&self, val: CachedPrefix) {
        if val.prefix_len == 0 || val.input_ids.is_empty() {
            return;
        }
        let Ok(mut guard) = self.lru.lock() else {
            return;
        };
        guard.0 = guard.0.wrapping_add(1);
        let tick = guard.0;
        // Replace existing entry with identical token prefix
        if let Some(slot) = guard.1.iter_mut().find(|(_, e)| e.input_ids == val.input_ids) {
            slot.0 = tick;
            slot.1 = val;
            return;
        }
        let cap = self.max_entries.min(16);
        if guard.1.len() >= cap {
            if let Some((evict_i, _)) = guard.1.iter().enumerate().min_by_key(|(_, (t, _))| *t) {
                guard.1.swap_remove(evict_i);
            }
        }
        guard.1.push((tick, val));
    }
}

pub struct DecoderDebugTrace {
    pub layer_outputs: HashMap<usize, Vec<f32>>,
}

/// Compute Per-Layer Embeddings (PLE) for a contiguous token slice `[0..seq_len]` using
/// on-demand mmap gather from `embed_tokens_per_layer` + `per_layer_model_projection`.
fn compute_ple(
    backend: &dyn Backend,
    model: &MappedModel,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
) -> Result<Option<Vec<f32>>> {
    let m = &model.manifest;
    let seq_len = llm_input_ids.len();
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let eps = m.rms_norm_eps;
    if ple_d == 0 {
        return Ok(None);
    }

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

    let (mut proj_ple, out_dim) = linear_mapped(
        backend,
        model,
        "backbone.language_model.per_layer_model_projection.weight",
        None,
        inputs_embeds,
        seq_len,
    )?;
    ensure!(out_dim == ple_total_dim);

    let model_proj_scale = (d as f32).powf(-0.5);
    for v in &mut proj_ple {
        *v *= model_proj_scale;
    }
    let ple_norm_w = model.tensor_f32("backbone.language_model.per_layer_projection_norm.weight")?;
    let mut proj_normed = vec![0.0f32; proj_ple.len()];
    rms_norm_rows(&proj_ple, Some(ple_norm_w), seq_len * num_layers, ple_d, eps, &mut proj_normed);

    let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
    let total_ple = proj_normed.len();
    let p_addr = proj_normed.as_mut_ptr() as usize;
    let chunk = 16384usize;
    let n_chunks = (total_ple + chunk - 1) / chunk;
    pool::parallel_for(n_chunks, |ci| {
        let s = ci * chunk;
        let e = (s + chunk).min(total_ple);
        let p_ptr = p_addr as *mut f32;
        for idx in s..e {
            unsafe {
                let p = p_ptr.add(idx);
                *p = (*p + token_ple[idx]) * inv_sqrt_2;
            }
        }
    });

    Ok(Some(proj_normed))
}

/// Core 35-layer Gemma 4 E2B decoder supporting BOTH:
/// - Fresh prefix/full prefill (`past_kvs = None`, `pos_offset = 0`, optionally capturing `out_layer_kvs`)
/// - Incremental suffix prefill (`past_kvs = Some(cached_prefix_kvs)`, `pos_offset = prefix_len`)!
pub fn run_gemma4_decoder_with_cache(
    backend: &dyn Backend,
    model: &MappedModel,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
    pos_offset: usize,
    past_kvs: Option<&[Option<CachedLayerKv>]>,
    capture_kvs: bool,
    record_layers: &[usize],
) -> Result<(Vec<f32>, Option<Vec<Option<CachedLayerKv>>>, DecoderDebugTrace)> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        if cuda.has_nvrtc() {
            return crate::cuda_decoder::run_gemma4_decoder_cuda_resident(
                cuda,
                model,
                llm_input_ids,
                inputs_embeds,
                pos_offset,
                past_kvs,
                capture_kvs,
                record_layers,
            );
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(metal) = backend.as_metal() {
        return crate::metal_decoder::run_gemma4_decoder_metal_resident(
            metal,
            model,
            llm_input_ids,
            inputs_embeds,
            pos_offset,
            past_kvs,
            capture_kvs,
            record_layers,
        );
    }

    let m = &model.manifest;
    let seq_len = llm_input_ids.len();
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;

    ensure!(inputs_embeds.len() == seq_len * d, "inputs_embeds shape mismatch");

    let prof = std::env::var("SIFT_PROFILE").is_ok();
    let t_ple0 = std::time::Instant::now();
    let per_layer_inputs = compute_ple(backend, model, llm_input_ids, inputs_embeds)?;
    let ple_init_ms = t_ple0.elapsed().as_secs_f64() * 1000.0;
    let mut t_qkv_ms = 0.0f64;
    let mut t_attn_ms = 0.0f64;
    let mut t_mlp_ms = 0.0f64;
    let mut t_ple_layer_ms = 0.0f64;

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

    let (cos_sliding, sin_sliding) = build_rope_1d(seq_len, pos_offset, sliding_head_dim, m.rope_sliding_theta, 1.0);
    let (cos_full, sin_full) = build_rope_1d(
        seq_len,
        pos_offset,
        full_head_dim,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    let mut hidden = inputs_embeds.to_vec();
    let mut normed = vec![0.0f32; seq_len * d];
    let max_hd = sliding_head_dim.max(full_head_dim);
    let mut q_raw = vec![0.0f32; seq_len * n_heads * max_hd];
    let mut q = vec![0.0f32; seq_len * n_heads * max_hd];
    let mut k_raw = Vec::new();
    let mut v_raw = Vec::new();
    let mut attn_out = vec![0.0f32; seq_len * n_heads * max_hd];
    let mut proj_d = vec![0.0f32; seq_len * d];
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut ple_gate = vec![0.0f32; seq_len * ple_d.max(1)];
    let mut shared_kv: HashMap<&str, (Vec<f32>, Vec<f32>, usize, usize, usize)> = HashMap::new();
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

        let (cos, sin) = if is_sliding {
            (&cos_sliding, &sin_sliding)
        } else {
            (&cos_full, &sin_full)
        };

        // --- Self-Attention Block ---
        let t_a0 = std::time::Instant::now();
        let in_ln = model.tensor_f32(&format!("{pfx}.input_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(in_ln), seq_len, d, eps, &mut normed);

        let q_dim = linear_into(
            backend,
            model,
            &format!("{pfx}.self_attn.q_proj.weight"),
            &normed,
            seq_len,
            &mut q_raw,
        )?;
        ensure!(q_dim == n_heads * head_dim);
        let q_len = seq_len * q_dim;
        let q_nw = model.tensor_f32(&format!("{pfx}.self_attn.q_norm.weight"))?;
        rms_norm_rows(&q_raw[..q_len], Some(q_nw), seq_len * n_heads, head_dim, eps, &mut q[..q_len]);
        apply_rope_1d_inplace(&mut q[..q_len], seq_len, n_heads, head_dim, cos, sin);

        // K & V: either reuse from Shared KV Cache, or compute (and concat past prefix KV if incremental!)
        let owned_kv: Option<(Vec<f32>, Vec<f32>)>;
        let (k_ref, v_ref, total_kv_len, eff_kv_heads, eff_head_dim): (&[f32], &[f32], usize, usize, usize) =
            if is_kv_shared {
                let (sk, sv, skv_len, skvh, shd) = shared_kv
                    .get(layer_type)
                    .ok_or_else(|| anyhow::anyhow!("Layer {layer_idx} expected shared KV for {layer_type}"))?;
                (sk.as_slice(), sv.as_slice(), *skv_len, *skvh, *shd)
            } else {
                let k_dim = linear_into(
                    backend,
                    model,
                    &format!("{pfx}.self_attn.k_proj.weight"),
                    &normed,
                    seq_len,
                    &mut k_raw,
                )?;
                let v_dim = linear_into(
                    backend,
                    model,
                    &format!("{pfx}.self_attn.v_proj.weight"),
                    &normed,
                    seq_len,
                    &mut v_raw,
                )?;
                let kv_len = seq_len * k_dim;
                let k_nw = model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?;
                let mut k_new = vec![0.0f32; kv_len];
                let mut v_new = vec![0.0f32; seq_len * v_dim];
                rms_norm_rows(&k_raw[..kv_len], Some(k_nw), seq_len * kv_heads, head_dim, eps, &mut k_new);
                apply_rope_1d_inplace(&mut k_new, seq_len, kv_heads, head_dim, cos, sin);
                rms_norm_rows(&v_raw[..seq_len * v_dim], None, seq_len * kv_heads, head_dim, eps, &mut v_new);

                let (k_full, v_full, tot_len) = if let Some(past_slice) = past_kvs {
                    if let Some(ref pkv) = past_slice[layer_idx] {
                        let mut kf = Vec::with_capacity(pkv.k.len() + k_new.len());
                        kf.extend_from_slice(&pkv.k);
                        kf.extend_from_slice(&k_new);
                        let mut vf = Vec::with_capacity(pkv.v.len() + v_new.len());
                        vf.extend_from_slice(&pkv.v);
                        vf.extend_from_slice(&v_new);
                        (kf, vf, pos_offset + seq_len)
                    } else {
                        (k_new, v_new, seq_len)
                    }
                } else {
                    (k_new, v_new, seq_len)
                };

                if let Some(ref mut cap) = captured_kvs {
                    cap[layer_idx] = Some(CachedLayerKv {
                        k: k_full.clone(),
                        v: v_full.clone(),
                        kv_heads,
                        head_dim,
                    });
                }

                if store_kv {
                    shared_kv.insert(layer_type, (k_full, v_full, tot_len, kv_heads, head_dim));
                    let (sk, sv, slen, skvh, shd) = shared_kv.get(layer_type).unwrap();
                    (sk.as_slice(), sv.as_slice(), *slen, *skvh, *shd)
                } else {
                    owned_kv = Some((k_full, v_full));
                    let (ok, ov) = owned_kv.as_ref().unwrap();
                    (ok.as_slice(), ov.as_slice(), tot_len, kv_heads, head_dim)
                }
            };
        ensure!(eff_head_dim == head_dim);
        ensure!(total_kv_len == pos_offset + seq_len);
        let kv_groups = n_heads / eff_kv_heads;
        t_qkv_ms += t_a0.elapsed().as_secs_f64() * 1000.0;

        // Causal (or sliding-512 causal) multi-query attention, parallel over (seq_len * n_heads) with stack scores!
        let t_a1 = std::time::Instant::now();
        let row_stride = n_heads * head_dim;
        let attn_len = seq_len * row_stride;
        let attn_addr = attn_out.as_mut_ptr() as usize;
        let q_ro: &[f32] = &q[..attn_len];
        let total_qh = seq_len * n_heads;
        pool::parallel_for(total_qh, |qh| {
            let local_qi = qh / n_heads;
            let h = qh % n_heads;
            let kvh = h / kv_groups;
            let global_qi = pos_offset + local_qi;
            let k_start = if is_sliding && global_qi >= sliding_window {
                global_qi + 1 - sliding_window
            } else {
                0
            };
            let k_len = global_qi + 1 - k_start;
            let q_vec = &q_ro[(local_qi * n_heads + h) * head_dim..(local_qi * n_heads + h + 1) * head_dim];
            let out_h = unsafe {
                std::slice::from_raw_parts_mut(
                    (attn_addr as *mut f32).add((local_qi * n_heads + h) * head_dim),
                    head_dim,
                )
            };
            out_h.fill(0.0);
            if k_len <= 1024 {
                let mut sc_stack = [0.0f32; 1024];
                let sc = &mut sc_stack[..k_len];
                for (idx, ki) in (k_start..=global_qi).enumerate() {
                    let k_off = (ki * eff_kv_heads + kvh) * head_dim;
                    sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + head_dim]);
                }
                softmax_inplace(sc);
                for (idx, ki) in (k_start..=global_qi).enumerate() {
                    let v_off = (ki * eff_kv_heads + kvh) * head_dim;
                    axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + head_dim], out_h);
                }
            } else {
                let mut sc = vec![0.0f32; k_len];
                for (idx, ki) in (k_start..=global_qi).enumerate() {
                    let k_off = (ki * eff_kv_heads + kvh) * head_dim;
                    sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + head_dim]);
                }
                softmax_inplace(&mut sc);
                for (idx, ki) in (k_start..=global_qi).enumerate() {
                    let v_off = (ki * eff_kv_heads + kvh) * head_dim;
                    axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + head_dim], out_h);
                }
            }
        });
        t_attn_ms += t_a1.elapsed().as_secs_f64() * 1000.0;

        let t_a2 = std::time::Instant::now();
        linear_into(
            backend,
            model,
            &format!("{pfx}.self_attn.o_proj.weight"),
            &attn_out[..attn_len],
            seq_len,
            &mut proj_d,
        )?;
        let post_attn_ln = model.tensor_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        rms_norm_rows(&proj_d[..seq_len * d], Some(post_attn_ln), seq_len, d, eps, &mut normed);
        for i in 0..(seq_len * d) {
            hidden[i] += normed[i];
        }
        t_qkv_ms += t_a2.elapsed().as_secs_f64() * 1000.0;

        // --- MLP Block (Fused 1-Barrier Gate + Up + GeGLU tanh!) ---
        let t_m0 = std::time::Instant::now();
        let pre_ff_ln = model.tensor_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        rms_norm_rows(&hidden, Some(pre_ff_ln), seq_len, d, eps, &mut normed);

        let (g_view, g_shape) = model.tensor_view(&format!("{pfx}.mlp.gate_proj.weight"))?;
        let (u_view, _) = model.tensor_view(&format!("{pfx}.mlp.up_proj.weight"))?;
        let mlp_inter = g_shape[0];
        let total_mlp = seq_len * mlp_inter;
        if gate.len() < total_mlp {
            gate.resize(total_mlp, 0.0);
        }
        match (g_view, u_view) {
            (TensorView::Q4_0(bg), TensorView::Q4_0(bu)) => {
                backend.gemm_q4_0_dual_geglu(seq_len, mlp_inter, d, &normed, bg, bu, &mut gate[..total_mlp])?;
            }
            (TensorView::Int8 { data: bg, scales: sg }, TensorView::Int8 { data: bu, scales: su }) => {
                backend.gemm_q8_dual_geglu(seq_len, mlp_inter, d, &normed, bg, sg, bu, su, &mut gate[..total_mlp])?;
            }
            _ => {
                linear_into(backend, model, &format!("{pfx}.mlp.gate_proj.weight"), &normed, seq_len, &mut gate)?;
                linear_into(backend, model, &format!("{pfx}.mlp.up_proj.weight"), &normed, seq_len, &mut up)?;
                for idx in 0..total_mlp {
                    gate[idx] = gelu_pytorch_tanh(gate[idx]) * up[idx];
                }
            }
        }

        linear_into(
            backend,
            model,
            &format!("{pfx}.mlp.down_proj.weight"),
            &gate[..total_mlp],
            seq_len,
            &mut proj_d,
        )?;
        let post_ff_ln = model.tensor_f32(&format!("{pfx}.post_feedforward_layernorm.weight"))?;
        rms_norm_rows(&proj_d[..seq_len * d], Some(post_ff_ln), seq_len, d, eps, &mut normed);
        for i in 0..(seq_len * d) {
            hidden[i] += normed[i];
        }
        t_mlp_ms += t_m0.elapsed().as_secs_f64() * 1000.0;

        // --- Per-Layer Embedding (PLE) Gated Residual Injection ---
        let t_p0 = std::time::Instant::now();
        if let Some(ref ple_all) = per_layer_inputs {
            linear_into(
                backend,
                model,
                &format!("{pfx}.per_layer_input_gate.weight"),
                &hidden,
                seq_len,
                &mut ple_gate,
            )?;
            for t in 0..seq_len {
                let ple_slice = &ple_all[(t * num_layers + layer_idx) * ple_d..(t * num_layers + layer_idx + 1) * ple_d];
                let g_slice = &mut ple_gate[t * ple_d..(t + 1) * ple_d];
                for c in 0..ple_d {
                    g_slice[c] = gelu_pytorch_tanh(g_slice[c]) * ple_slice[c];
                }
            }
            linear_into(
                backend,
                model,
                &format!("{pfx}.per_layer_projection.weight"),
                &ple_gate[..seq_len * ple_d],
                seq_len,
                &mut proj_d,
            )?;
            let post_ple_ln = model.tensor_f32(&format!("{pfx}.post_per_layer_input_norm.weight"))?;
            rms_norm_rows(&proj_d[..seq_len * d], Some(post_ple_ln), seq_len, d, eps, &mut normed);
            for i in 0..(seq_len * d) {
                hidden[i] += normed[i];
            }
        }
        t_ple_layer_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        // --- Layer Scalar ---
        let layer_scalar = model
            .tensor_f32(&format!("{pfx}.layer_scalar"))
            .map(|s| s[0])
            .unwrap_or(1.0);
        if (layer_scalar - 1.0).abs() > 1e-7 {
            for v in &mut hidden {
                *v *= layer_scalar;
            }
        }

        if record_layers.contains(&layer_idx) {
            trace.layer_outputs.insert(layer_idx, hidden.clone());
        }
    }

    let final_ln = model.tensor_f32("backbone.language_model.norm.weight")?;
    let mut final_hidden = vec![0.0f32; seq_len * d];
    rms_norm_rows(&hidden, Some(final_ln), seq_len, d, eps, &mut final_hidden);

    if prof {
        eprintln!(
            "[SIFT_PROFILE decoder seq={seq_len} off={pos_offset}] ple_init={ple_init_ms:.1}ms qkv_o={t_qkv_ms:.1}ms attn={t_attn_ms:.1}ms mlp={t_mlp_ms:.1}ms ple_layers={t_ple_layer_ms:.1}ms"
        );
    }

    Ok((final_hidden, captured_kvs, trace))
}

pub fn run_gemma4_decoder(
    backend: &dyn Backend,
    model: &MappedModel,
    llm_input_ids: &[u32],
    inputs_embeds: &[f32],
    record_layers: &[usize],
) -> Result<(Vec<f32>, DecoderDebugTrace)> {
    let (h, _, trace) =
        run_gemma4_decoder_with_cache(backend, model, llm_input_ids, inputs_embeds, 0, None, false, record_layers)?;
    Ok((h, trace))
}
