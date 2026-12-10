//! Pure-Rust Multi-Token Prediction (MTP) Speculative Drafter & Lossless Greedy Verifier.
//! Matches `python/src/quartz/mtp.py` 1-to-1 and runs on any `quartz_kernels::Backend`
//! (AVX-512 VNNI, AVX2+FMA, NVIDIA CUDA Tensor Cores, Apple Silicon Metal/AMX).

use crate::ops::linear_mapped;
use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::{
    Backend, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, gelu_pytorch_tanh,
    packed_cpu::{PackedMatrix, PackedQ4_0, PackedQ8, has_packed_simd, packed_gemm},
    pool, rms_norm_rows,
};
use tokenizers::Tokenizer;

/// Build a compact frequency-ranked ASCII+special token shortlist (`V_short << 262,144`) for ultra-fast
/// 100% lossless MTP drafting (FR-Spec style). The verifier ALWAYS scores the full `262K` vocab!
pub fn build_shortlist_ids(tokenizer: &Tokenizer, vocab_size: usize, target_v: usize) -> Vec<u32> {
    if target_v == 0 || target_v >= vocab_size {
        return Vec::new();
    }
    let mut selected = vec![false; vocab_size];
    let mut ids = Vec::with_capacity(target_v);

    // 1. Always include special tokens [0..256) and Gemma 4 single-char ASCII/digits/punctuation [236736..236992)
    for id in 0..256.min(vocab_size) {
        selected[id] = true;
        ids.push(id as u32);
    }
    if vocab_size > 236_736 {
        for id in 236_736..236_992.min(vocab_size) {
            if !selected[id] && ids.len() < target_v {
                selected[id] = true;
                ids.push(id as u32);
            }
        }
    }

    // 2. Gather printable ASCII/Latin tokens in ascending SentencePiece ID (frequency) order!
    let vocab = tokenizer.get_vocab(true);
    let mut ascii_candidates: Vec<u32> = Vec::with_capacity(target_v * 2);
    for (tok_str, id) in vocab {
        let uid = id as usize;
        if uid >= vocab_size || selected[uid] {
            continue;
        }
        let is_ascii_like = !tok_str.is_empty()
            && tok_str.chars().all(|c| {
                c == '\u{2581}' || (c as u32 >= 32 && (c as u32) < 127) || c == '\n' || c == '\r' || c == '\t'
            });
        if is_ascii_like {
            ascii_candidates.push(id);
        }
    }
    ascii_candidates.sort_unstable();
    for id in ascii_candidates {
        if ids.len() >= target_v {
            break;
        }
        selected[id as usize] = true;
        ids.push(id);
    }

    // 3. Pad up to exact `target_v` (multiple of 256) with lowest-ID tokens if needed
    for id in 0..vocab_size {
        if ids.len() >= target_v {
            break;
        }
        if !selected[id] {
            selected[id] = true;
            ids.push(id as u32);
        }
    }
    ids.sort_unstable();
    ids
}

/// Zero-compute prompt/suffix N-gram lookup drafter (100% lossless when verified by greedy main model!).
/// Searches backwards for the most recent exact match of the trailing 3-gram or 2-gram in `history`.
#[inline]
pub fn lookup_ngram_draft(history: &[u32], max_draft: usize, out: &mut Vec<u32>) -> usize {
    out.clear();
    let len = history.len();
    if max_draft == 0 || len < 4 {
        return 0;
    }
    // Bound scan window to last 2048 tokens so lookup always stays < 1 microsecond in L1 cache
    let scan_start = len.saturating_sub(2048);
    for n in [4usize, 3, 2] {
        if len < n + 2 {
            continue;
        }
        let needle = &history[len - n..len];
        let mut pos = len - n;
        while pos > scan_start {
            pos -= 1;
            if &history[pos..pos + n] == needle {
                let avail = (len - (pos + n)).min(max_draft);
                if avail > 0 {
                    out.extend_from_slice(&history[pos + n..pos + n + avail]);
                    return avail;
                }
            }
        }
    }
    0
}

pub enum CpuShortlistWeights {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Int8 { data: Vec<i8>, scales: Vec<f32> },
    Q4_0(Vec<u8>),
    Packed(PackedMatrix),
}

/// Compact L3-resident shortlist `lm_head` (`V_short << 262,144`) for ultra-fast CPU MTP drafting.
/// Built lazily on first System-2 `/v1/chat/completions` call (NEVER touched on System-1 `/v1/decide`!).
pub struct CpuShortlistLmHead {
    pub ids: Vec<u32>,
    pub d: usize,
    pub weights: CpuShortlistWeights,
}

impl CpuShortlistLmHead {
    pub fn build(model: &MappedModel, ids: &[u32]) -> Result<Self> {
        let (view, shape) = model.lm_head_view()?;
        ensure!(shape.len() == 2, "lm_head must be 2D");
        let vocab_full = shape[0];
        let d = shape[1];
        let v_short = ids.len();
        let weights = match view {
            TensorView::F32(src) => {
                let mut dst = vec![0.0f32; v_short * d];
                for (si, &vid) in ids.iter().enumerate() {
                    let r = (vid as usize).min(vocab_full - 1);
                    dst[si * d..(si + 1) * d].copy_from_slice(&src[r * d..(r + 1) * d]);
                }
                CpuShortlistWeights::F32(dst)
            }
            TensorView::F16(src) => {
                let mut dst = vec![0u16; v_short * d];
                for (si, &vid) in ids.iter().enumerate() {
                    let r = (vid as usize).min(vocab_full - 1);
                    dst[si * d..(si + 1) * d].copy_from_slice(&src[r * d..(r + 1) * d]);
                }
                CpuShortlistWeights::F16(dst)
            }
            TensorView::Int8 { data, scales } => {
                let use_packed = has_packed_simd(false)
                    && std::env::var("QUARTZ_NO_PACKED_CPU").map(|v| v != "1").unwrap_or(true);
                if use_packed {
                    if let Some(pq) = PackedQ8::from_raw_q8_subset(data, scales, vocab_full, d, ids) {
                        CpuShortlistWeights::Packed(PackedMatrix::Q8(pq))
                    } else {
                        let mut dst = vec![0i8; v_short * d];
                        let mut sc = vec![0.0f32; v_short];
                        for (si, &vid) in ids.iter().enumerate() {
                            let r = (vid as usize).min(vocab_full - 1);
                            dst[si * d..(si + 1) * d].copy_from_slice(&data[r * d..(r + 1) * d]);
                            sc[si] = scales[r];
                        }
                        CpuShortlistWeights::Int8 { data: dst, scales: sc }
                    }
                } else {
                    let mut dst = vec![0i8; v_short * d];
                    let mut sc = vec![0.0f32; v_short];
                    let d_addr = dst.as_mut_ptr() as usize;
                    let s_addr = sc.as_mut_ptr() as usize;
                    let chunk = 512usize;
                    let n_ch = (v_short + chunk - 1) / chunk;
                    pool::parallel_for(n_ch, |ci| {
                        let s0 = ci * chunk;
                        let s1 = (s0 + chunk).min(v_short);
                        for si in s0..s1 {
                            let r = (ids[si] as usize).min(vocab_full - 1);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    data.as_ptr().add(r * d),
                                    (d_addr as *mut i8).add(si * d),
                                    d,
                                );
                                *(s_addr as *mut f32).add(si) = scales[r];
                            }
                        }
                    });
                    CpuShortlistWeights::Int8 { data: dst, scales: sc }
                }
            }
            TensorView::Q4_0(raw) => {
                let use_packed = has_packed_simd(false)
                    && std::env::var("QUARTZ_NO_PACKED_CPU").map(|v| v != "1").unwrap_or(true);
                if use_packed {
                    if let Some(pq) = PackedQ4_0::from_raw_q4_0_subset(raw, vocab_full, d, ids) {
                        CpuShortlistWeights::Packed(PackedMatrix::Q4(pq))
                    } else {
                        let row_bytes = ((d + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
                        let mut dst = vec![0u8; v_short * row_bytes];
                        for (si, &vid) in ids.iter().enumerate() {
                            let r = (vid as usize).min(vocab_full - 1);
                            dst[si * row_bytes..(si + 1) * row_bytes]
                                .copy_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
                        }
                        CpuShortlistWeights::Q4_0(dst)
                    }
                } else {
                    let row_bytes = ((d + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
                    let mut dst = vec![0u8; v_short * row_bytes];
                    let d_addr = dst.as_mut_ptr() as usize;
                    let chunk = 512usize;
                    let n_ch = (v_short + chunk - 1) / chunk;
                    pool::parallel_for(n_ch, |ci| {
                        let s0 = ci * chunk;
                        let s1 = (s0 + chunk).min(v_short);
                        for si in s0..s1 {
                            let r = (ids[si] as usize).min(vocab_full - 1);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    raw.as_ptr().add(r * row_bytes),
                                    (d_addr as *mut u8).add(si * row_bytes),
                                    row_bytes,
                                );
                            }
                        }
                    });
                    CpuShortlistWeights::Q4_0(dst)
                }
            }
            TensorView::Q3_0(_) | TensorView::NvFp4(_) => anyhow::bail!("Q3_0/NVFP4 shortlist not supported (use Q4_0 lm_head)"),
        };
        Ok(Self {
            ids: ids.to_vec(),
            d,
            weights,
        })
    }

    #[inline]
    pub fn vocab(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn gemm(&self, backend: &dyn Backend, m: usize, a: &[f32], c: &mut [f32]) -> Result<()> {
        let v = self.ids.len();
        let a_s = &a[..m * self.d];
        let c_s = &mut c[..m * v];
        match &self.weights {
            CpuShortlistWeights::F32(w) => backend.gemm_f32(m, v, self.d, a_s, w, c_s),
            CpuShortlistWeights::F16(w) => backend.gemm_f16(m, v, self.d, a_s, w, c_s),
            CpuShortlistWeights::Int8 { data, scales } => backend.gemm_q8(m, v, self.d, a_s, data, scales, c_s),
            CpuShortlistWeights::Q4_0(raw) => backend.gemm_q4_0(m, v, self.d, a_s, raw, c_s),
            CpuShortlistWeights::Packed(pm) => {
                let force_avx2 = backend.name().contains("avx2");
                packed_gemm(m, a_s, pm, c_s, force_avx2)
            }
        }
    }

    /// Fast top-2 token IDs over the L3-resident shortlist (for EAGLE-3 linear + Deep Tree-8 drafting!).
    #[inline]
    pub fn top2_ids(&self, backend: &dyn Backend, a: &[f32], logits_buf: &mut [f32]) -> Result<(u32, u32)> {
        let v = self.ids.len();
        self.gemm(backend, 1, a, &mut logits_buf[..v])?;
        let mut i1 = 0usize;
        let mut i2 = 1usize.min(v.saturating_sub(1));
        let mut m1 = f32::NEG_INFINITY;
        let mut m2 = f32::NEG_INFINITY;
        for (i, &val) in logits_buf[..v].iter().enumerate() {
            if val > m1 {
                m2 = m1;
                i2 = i1;
                m1 = val;
                i1 = i;
            } else if val > m2 {
                m2 = val;
                i2 = i;
            }
        }
        Ok((self.ids[i1], self.ids[i2]))
    }
}

/// Run `logits = h [M, D] @ lm_head.weight^T [V, D]` via the isolated lazy-`mmap` `lm_head` shard!
/// NOTE: Only invoked by System-2 `/v1/chat/completions` and `/v1/escalate` — NEVER on `/v1/decide`!
pub fn project_lm_head(
    backend: &dyn Backend,
    model: &MappedModel,
    hidden: &[f32], // [m, D]
    m: usize,
) -> Result<(Vec<f32>, usize)> {
    let (view, shape) = model.lm_head_view()?;
    ensure!(shape.len() == 2, "lm_head must be 2D, got {:?}", shape);
    let vocab = shape[0];
    let d = shape[1];
    ensure!(hidden.len() == m * d, "lm_head hidden shape mismatch");

    let mut logits = vec![0.0f32; m * vocab];
    match view {
        TensorView::F32(w) => backend.gemm_f32(m, vocab, d, hidden, w, &mut logits)?,
        TensorView::F16(w) => backend.gemm_f16(m, vocab, d, hidden, w, &mut logits)?,
        TensorView::Int8 { data, scales } => backend.gemm_q8(m, vocab, d, hidden, data, scales, &mut logits)?,
        TensorView::Q4_0(raw) => backend.gemm_q4_0(m, vocab, d, hidden, raw, &mut logits)?,
        TensorView::Q3_0(raw) => backend.gemm_q3_0(m, vocab, d, hidden, raw, &mut logits)?,
        TensorView::NvFp4(raw) => backend.gemm_nvfp4(m, vocab, d, hidden, raw, &mut logits)?,
    }
    // Apply Gemma 4 final_logit_softcapping = 30.0
    for v in &mut logits {
        *v = 30.0 * (*v / 30.0).tanh();
    }
    Ok((logits, vocab))
}

/// Fast multi-backend `lm_head` + softcap (30.0) + argmax + `(margin, entropy)` per row.
/// On CUDA / Metal, runs 100% in GPU VRAM and transfers only `rows * 12` bytes back to CPU!
pub fn lm_head_argmax(
    backend: &dyn Backend,
    model: &MappedModel,
    hidden: &[f32],
    rows: usize,
) -> Result<Vec<(u32, f32, f32)>> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        if cuda.has_nvrtc() {
            return crate::cuda_mtp::lm_head_argmax_cuda(cuda, model, hidden, rows);
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(metal) = backend.as_metal() {
        return crate::metal_sparse_decoder::lm_head_argmax_metal(metal, model, hidden, rows);
    }

    let (logits, vocab) = project_lm_head(backend, model, hidden, rows)?;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let id = argmax_f32(row);
        let (margin, ent) = top2_margin_and_entropy(row);
        out.push((id, margin, ent));
    }
    Ok(out)
}

/// Lossless greedy speculative verifier operating directly on GPU-computed argmax token IDs
/// (`verify_next_ids.len() == 1 + draft_tokens.len()`), avoiding 1MB/token logit D2H copies!
pub fn verify_speculative_greedy_ids(
    main_first_token: u32,
    draft_tokens: &[u32],
    verify_next_ids: &[u32],
) -> (Vec<u32>, usize) {
    let mut accepted = Vec::with_capacity(draft_tokens.len() + 2);
    accepted.push(main_first_token);
    let mut n_acc = 0usize;
    for (i, &d_tok) in draft_tokens.iter().enumerate() {
        let pred = verify_next_ids[i];
        if pred == d_tok {
            accepted.push(d_tok);
            n_acc += 1;
        } else {
            accepted.push(pred);
            return (accepted, n_acc);
        }
    }
    accepted.push(verify_next_ids[draft_tokens.len()]);
    (accepted, n_acc)
}

/// Fast argmax over a single vocab logit slice `[vocab]`.
#[inline]
pub fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Compute top-2 logit entropy / margin signal for adaptive System-2 loop triggering (SPEC.md §4.2).
pub fn top2_margin_and_entropy(logits: &[f32]) -> (f32, f32) {
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    for &v in logits {
        if v > max1 {
            max2 = max1;
            max1 = v;
        } else if v > max2 {
            max2 = v;
        }
    }
    let margin = (max1 - max2).max(0.0);
    // Approximate binary entropy between top-1 and top-2 candidates
    let p1 = 1.0 / (1.0 + (-margin).exp());
    let p2 = 1.0 - p1;
    let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2.max(1e-7) * p2.max(1e-7).ln());
    (margin, ent)
}

/// Execute one pure-Rust `MTPDraftHead` step (`k = 0..K-1`), mirroring `python/src/quartz/mtp.py`:
///   1. `hn = RMSNorm(h_prev)`, `en = RMSNorm(embed_next)`
///   2. `z = fusion_proj([hn ; en])`
///   3. `h_out = final_norm(z + down_proj(gelu_tanh(gate_proj(mlp_norm(z))) * up_proj(mlp_norm(z))))`
pub fn run_mtp_draft_step(
    backend: &dyn Backend,
    model: &MappedModel,
    head_idx: usize,
    h_prev: &[f32],     // [D]
    tok_embed: &[f32],  // [D]
) -> Result<Vec<f32>> {
    let d = model.manifest.hidden_size;
    let eps = model.manifest.rms_norm_eps;
    let pfx = format!("mtp.heads.{head_idx}");

    let h_nw = model.tensor_f32(&format!("{pfx}.h_norm.weight"))?;
    let e_nw = model.tensor_f32(&format!("{pfx}.e_norm.weight"))?;
    let mut concat = vec![0.0f32; 2 * d];
    rms_norm_rows(h_prev, Some(h_nw), 1, d, eps, &mut concat[..d]);
    rms_norm_rows(tok_embed, Some(e_nw), 1, d, eps, &mut concat[d..]);

    let (z, z_dim) = linear_mapped(
        backend,
        model,
        &format!("{pfx}.fusion_proj.weight"),
        None,
        &concat,
        1,
    )?;
    ensure!(z_dim == d);

    let mlp_nw = model.tensor_f32(&format!("{pfx}.mlp_norm.weight"))?;
    let mut zn = vec![0.0f32; d];
    rms_norm_rows(&z, Some(mlp_nw), 1, d, eps, &mut zn);

    let (mut gate, _) = linear_mapped(backend, model, &format!("{pfx}.gate_proj.weight"), None, &zn, 1)?;
    let (up, _) = linear_mapped(backend, model, &format!("{pfx}.up_proj.weight"), None, &zn, 1)?;
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = gelu_pytorch_tanh(*g) * u;
    }
    let (mlp_out, _) = linear_mapped(backend, model, &format!("{pfx}.down_proj.weight"), None, &gate, 1)?;

    let mut res = vec![0.0f32; d];
    for i in 0..d {
        res[i] = z[i] + mlp_out[i];
    }
    let fin_nw = model.tensor_f32(&format!("{pfx}.final_norm.weight"))?;
    let mut h_out = vec![0.0f32; d];
    rms_norm_rows(&res, Some(fin_nw), 1, d, eps, &mut h_out);
    Ok(h_out)
}

/// Draft `K` speculative tokens autoregressively using `mtp.heads.{0..K-1}` + shared lazy `lm_head`.
pub fn draft_greedy_mtp(
    backend: &dyn Backend,
    model: &MappedModel,
    last_hidden: &[f32],
    first_token: u32,
    max_draft: usize,
) -> Result<Vec<u32>> {
    #[cfg(feature = "cuda")]
    if let Some(cuda) = backend.as_cuda() {
        if cuda.has_nvrtc() {
            return crate::cuda_mtp::draft_greedy_mtp_cuda(cuda, model, last_hidden, first_token, max_draft);
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(metal) = backend.as_metal() {
        return crate::metal_sparse_decoder::draft_greedy_mtp_metal(metal, model, last_hidden, first_token, max_draft);
    }

    let d = model.manifest.hidden_size;
    let embed_scale = (d as f32).sqrt();
    let n_steps = max_draft.min(model.manifest.quartz.mtp_num_steps);
    let mut drafted = Vec::with_capacity(n_steps);
    let mut h_cur = last_hidden.to_vec();
    let mut tok_cur = first_token;
    let mut tok_embed = vec![0.0f32; d];

    for k in 0..n_steps {
        if !model.has_tensor(&format!("mtp.heads.{k}.fusion_proj.weight")) {
            break;
        }
        model.gather_row_f32(
            "backbone.language_model.embed_tokens.weight",
            tok_cur as usize,
            embed_scale,
            &mut tok_embed,
        )?;
        h_cur = run_mtp_draft_step(backend, model, k, &h_cur, &tok_embed)?;
        let (logits, _) = project_lm_head(backend, model, &h_cur, 1)?;
        tok_cur = argmax_f32(&logits);
        drafted.push(tok_cur);
    }
    Ok(drafted)
}

/// Lossless greedy speculative verification matching `python/src/quartz/mtp.py::verify_speculative_greedy`.
/// `verify_logits` has shape `[1 + draft_tokens.len(), vocab_size]`.
/// Returns `(accepted_tokens, num_draft_accepted)`.
pub fn verify_speculative_greedy(
    main_first_token: u32,
    draft_tokens: &[u32],
    verify_logits: &[f32],
    vocab_size: usize,
) -> (Vec<u32>, usize) {
    let mut accepted = Vec::with_capacity(draft_tokens.len() + 2);
    accepted.push(main_first_token);
    let mut n_acc = 0usize;

    for (i, &d_tok) in draft_tokens.iter().enumerate() {
        let row = &verify_logits[i * vocab_size..(i + 1) * vocab_size];
        let pred = argmax_f32(row);
        if pred == d_tok {
            accepted.push(d_tok);
            n_acc += 1;
        } else {
            accepted.push(pred);
            return (accepted, n_acc);
        }
    }

    // All draft tokens accepted -> emit bonus token from final position!
    let last_idx = draft_tokens.len();
    let bonus_row = &verify_logits[last_idx * vocab_size..(last_idx + 1) * vocab_size];
    accepted.push(argmax_f32(bonus_row));
    (accepted, n_acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lossless_greedy_verifier() {
        let vocab = 16;
        let drafts = [3u32, 7, 11];
        let mut logits = vec![-5.0f32; 4 * vocab];
        logits[0 * vocab + 3] = 4.0; // accept 3
        logits[1 * vocab + 7] = 4.0; // accept 7
        logits[2 * vocab + 9] = 4.0; // reject 11 -> emit 9
        let (acc, n_acc) = verify_speculative_greedy(1, &drafts, &logits, vocab);
        assert_eq!(acc, vec![1, 3, 7, 9]);
        assert_eq!(n_acc, 2);

        // All accepted -> bonus token!
        logits[2 * vocab + 11] = 8.0;
        logits[3 * vocab + 14] = 8.0;
        let (acc2, n_acc2) = verify_speculative_greedy(1, &drafts, &logits, vocab);
        assert_eq!(acc2, vec![1, 3, 7, 11, 14]);
        assert_eq!(n_acc2, 3);
    }
}
