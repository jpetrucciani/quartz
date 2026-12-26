//! Persistent Zero-Alloc CPU Decode Session for System-2 `/v1/chat/completions` & `/v1/escalate`.
//!
//! Eliminates all per-token CPU overhead from `chat_complete`:
//! - **0 `PagedContext::clone()`** per step (persistent flat `Vec<f32>` KV cache for unique layers only)
//! - **0 `format!` / `HashMap` lookups** per token (all 35/42 layer weights, norms, PLE, MTP, `lm_head` pre-resolved ONCE)
//! - **0 per-layer / per-token `Vec` allocations** (all activation, MLP, PLE, attention & 262K `logits` buffers pre-allocated ONCE)
//! - **Parallel head GQA attention** (`seq_q * n_heads` across cores instead of single-threaded `seq_q=1`)
//! - **Zero-`tanh` parallel `lm_head` argmax**: finds `(argmax, raw_max1, raw_max2)` in parallel over 262K vocab
//!   and applies monotonic `30.0 * tanh(x / 30.0)` ONLY to the top-2 scalars!
//! - **O(1) KV rollback** for 100% lossless greedy MTP speculative decoding (`cur_kv_len += 1 + n_acc`).

use crate::mtp::{CpuShortlistLmHead, lookup_ngram_draft, verify_speculative_greedy_ids};
use crate::ops::{apply_rope_1d_inplace, build_rope_1d};
use anyhow::{Result, ensure};
use half::f16;
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::{
    Backend, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, axpy_f32_fast, dot_f32_fast,
    packed_cpu::{
        PackedMatrix, PackedQ4_0, PackedQ8, gelu_mul_slice_fast, has_packed_simd, packed_dual_geglu,
        packed_gemm, packed_qkv,
    },
    pool, rms_norm_rows, softmax_inplace, sparse_attn::apply_lazy_prope_25_vec_inplace,
};
use quartz_kv::PagedContext;
use std::collections::HashMap;
use std::time::Instant;

/// Lazy 64B-aligned pre-packed CPU weight cache (all decoder layers + MTP heads + `lm_head`).
/// Built ONCE in parallel across all physical cores on the first CPU System-2 `chat_complete()` call —
/// NEVER built during `QuartzEngine::new()` or System-1 `/v1/decide` (`lm_head_faulted` stays `false`!).
pub struct CpuPackedWeightCache {
    pub weights: HashMap<String, PackedMatrix>,
    pub lm_head: Option<PackedMatrix>,
}

impl CpuPackedWeightCache {
    pub fn build(model: &MappedModel) -> Option<Self> {
        if !has_packed_simd(false)
            || std::env::var("QUARTZ_PACKED_CPU").map(|v| v != "1").unwrap_or(true)
        {
            return None;
        }
        let m = &model.manifest;
        let num_layers = m.num_layers;
        let ple_d = m.ple_hidden_size;
        let mut names: Vec<String> = Vec::with_capacity(num_layers * 10 + 16);
        if ple_d > 0 {
            names.push("backbone.language_model.per_layer_model_projection.weight".to_string());
        }
        for li in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{li}");
            names.push(format!("{pfx}.self_attn.q_proj.weight"));
            if m.kv_sharing_modes[li].as_deref() != Some("reuse") {
                names.push(format!("{pfx}.self_attn.k_proj.weight"));
                names.push(format!("{pfx}.self_attn.v_proj.weight"));
            }
            names.push(format!("{pfx}.self_attn.o_proj.weight"));
            names.push(format!("{pfx}.mlp.gate_proj.weight"));
            names.push(format!("{pfx}.mlp.up_proj.weight"));
            names.push(format!("{pfx}.mlp.down_proj.weight"));
            if ple_d > 0 {
                names.push(format!("{pfx}.per_layer_input_gate.weight"));
                names.push(format!("{pfx}.per_layer_projection.weight"));
            }
        }
        for k in 0..m.quartz.mtp_num_steps {
            let pfx = format!("mtp.heads.{k}");
            if model.has_tensor(&format!("{pfx}.fusion_proj.weight")) {
                names.push(format!("{pfx}.fusion_proj.weight"));
                names.push(format!("{pfx}.gate_proj.weight"));
                names.push(format!("{pfx}.up_proj.weight"));
                names.push(format!("{pfx}.down_proj.weight"));
            }
        }
        if model.has_tensor("eagle3.fc_fuse.weight") {
            for suf in [
                "fc_fuse", "fusion_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ] {
                names.push(format!("eagle3.{suf}.weight"));
            }
        }

        let pack_view = |view: TensorView<'_>, shape: &[usize]| -> Option<PackedMatrix> {
            if shape.len() != 2 {
                return None;
            }
            match view {
                TensorView::Q4_0(raw) => PackedQ4_0::from_raw_q4_0(raw, shape[0], shape[1]).map(PackedMatrix::Q4),
                TensorView::Int8 { data, scales } => {
                    PackedQ8::from_raw_q8(data, scales, shape[0], shape[1]).map(PackedMatrix::Q8)
                }
                _ => None,
            }
        };

        let mut weights = HashMap::with_capacity(names.len());
        for name in names {
            if let Ok((view, shape)) = model.tensor_view(&name) {
                if let Some(pm) = pack_view(view, shape) {
                    weights.insert(name, pm);
                }
            }
        }
        let lm_head = model
            .lm_head_view()
            .ok()
            .and_then(|(v, sh)| pack_view(v, sh));

        Some(Self { weights, lm_head })
    }
}

pub struct CpuChatBenchOut {
    pub token_ids: Vec<u32>,
    pub verify_steps: usize,
    pub mtp_draft_accepted: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub captured_prefix_kv: Option<Vec<Option<crate::decoder::CachedLayerKv>>>,
}

#[derive(Clone, Copy)]
struct CpuWeight<'a> {
    view: TensorView<'a>,
    packed: Option<&'a PackedMatrix>,
    n: usize,
    k: usize,
}

impl<'a> CpuWeight<'a> {
    #[inline]
    fn resolve(model: &'a MappedModel, cache: Option<&'a CpuPackedWeightCache>, name: &str) -> Result<Self> {
        let (view, shape) = model.tensor_view(name)?;
        ensure!(shape.len() == 2, "Expected 2D weight for {name}, got {:?}", shape);
        let packed = cache.and_then(|c| c.weights.get(name));
        Ok(Self {
            view,
            packed,
            n: shape[0],
            k: shape[1],
        })
    }

    #[inline]
    fn from_view(view: TensorView<'a>, shape: &[usize], packed: Option<&'a PackedMatrix>) -> Result<Self> {
        ensure!(shape.len() == 2, "Expected 2D weight, got {:?}", shape);
        Ok(Self {
            view,
            packed,
            n: shape[0],
            k: shape[1],
        })
    }

    #[inline]
    fn gemm(&self, backend: &dyn Backend, m: usize, a: &[f32], c: &mut [f32]) -> Result<()> {
        let a_s = &a[..m * self.k];
        let c_s = &mut c[..m * self.n];
        if let Some(pm) = self.packed {
            let force_avx2 = backend.name().contains("avx2");
            return packed_gemm(m, a_s, pm, c_s, force_avx2);
        }
        match self.view {
            TensorView::F32(w) => backend.gemm_f32(m, self.n, self.k, a_s, w, c_s),
            TensorView::F16(w) => backend.gemm_f16(m, self.n, self.k, a_s, w, c_s),
            TensorView::Int8 { data, scales } => backend.gemm_q8(m, self.n, self.k, a_s, data, scales, c_s),
            TensorView::Q4_0(raw) => backend.gemm_q4_0(m, self.n, self.k, a_s, raw, c_s),
            TensorView::Q3_0(raw) => backend.gemm_q3_0(m, self.n, self.k, a_s, raw, c_s),
            TensorView::NvFp4(raw) => backend.gemm_nvfp4(m, self.n, self.k, a_s, raw, c_s),
        }
    }

    /// Zero-logits-write `lm_head + top-2 argmax` -> returns `(argmax_id, ent)` per row!
    #[inline]
    fn gemm_top2_ent(&self, backend: &dyn Backend, m: usize, a: &[f32], logits_fb: &mut [f32]) -> Result<Vec<(u32, f32)>> {
        if self.packed.is_none() && m <= 12 {
            let a_s = &a[..m * self.k];
            let top2_opt = match self.view {
                TensorView::Q4_0(raw) => Some(backend.gemm_q4_0_top2(m, self.n, self.k, a_s, raw)?),
                TensorView::Int8 { data, scales } => Some(backend.gemm_q8_top2(m, self.n, self.k, a_s, data, scales)?),
                _ => None,
            };
            if let Some(top2) = top2_opt {
                return Ok(top2
                    .into_iter()
                    .map(|(id, max1, max2)| {
                        let s1 = 30.0 * (max1 / 30.0).tanh();
                        let s2 = 30.0 * (max2 / 30.0).tanh();
                        let margin = (s1 - s2).max(0.0);
                        let p1 = 1.0 / (1.0 + (-margin).exp());
                        let p2 = (1.0 - p1).max(1e-7);
                        let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2 * p2.ln()) / std::f32::consts::LN_2;
                        (id, ent)
                    })
                    .collect());
            }
        }
        self.gemm(backend, m, a, logits_fb)?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let (id, _, ent) = parallel_argmax_softcap_row(&logits_fb[r * self.n..(r + 1) * self.n]);
            out.push((id, ent));
        }
        Ok(out)
    }
}

#[inline]
fn gemm_dual_geglu_views(
    backend: &dyn Backend,
    gate_w: &CpuWeight<'_>,
    up_w: &CpuWeight<'_>,
    m: usize,
    a: &[f32],
    c: &mut [f32],
    up_scratch: &mut [f32],
) -> Result<()> {
    let n = gate_w.n;
    let k = gate_w.k;
    let a_s = &a[..m * k];
    let c_s = &mut c[..m * n];
    if let (Some(pg), Some(pu)) = (gate_w.packed, up_w.packed) {
        let force_avx2 = backend.name().contains("avx2");
        return packed_dual_geglu(m, a_s, pg, pu, c_s, force_avx2);
    }
    match (gate_w.view, up_w.view) {
        (TensorView::Q4_0(bg), TensorView::Q4_0(bu)) => {
            backend.gemm_q4_0_dual_geglu(m, n, k, a_s, bg, bu, c_s)
        }
        (TensorView::Q3_0(bg), TensorView::Q3_0(bu)) => {
            backend.gemm_q3_0_dual_geglu(m, n, k, a_s, bg, bu, c_s)
        }
        (
            TensorView::Int8 { data: bg, scales: sg },
            TensorView::Int8 { data: bu, scales: su },
        ) => backend.gemm_q8_dual_geglu(m, n, k, a_s, bg, sg, bu, su, c_s),
        _ => {
            gate_w.gemm(backend, m, a, c)?;
            up_w.gemm(backend, m, a, up_scratch)?;
            gelu_mul_slice_fast(&mut c[..m * n], &up_scratch[..m * n]);
            Ok(())
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn gemm_qkv_views(
    backend: &dyn Backend,
    q_w: &CpuWeight<'_>,
    k_w: &CpuWeight<'_>,
    v_w: &CpuWeight<'_>,
    m: usize,
    a: &[f32],
    cq: &mut [f32],
    ck: &mut [f32],
    cv: &mut [f32],
) -> Result<()> {
    let k = q_w.k;
    let a_s = &a[..m * k];
    let cq_s = &mut cq[..m * q_w.n];
    let ck_s = &mut ck[..m * k_w.n];
    let cv_s = &mut cv[..m * v_w.n];
    if let (Some(pq), Some(pk), Some(pv)) = (q_w.packed, k_w.packed, v_w.packed) {
        let force_avx2 = backend.name().contains("avx2");
        return packed_qkv(m, a_s, pq, pk, pv, cq_s, ck_s, cv_s, force_avx2);
    }
    match (q_w.view, k_w.view, v_w.view) {
        (TensorView::Q4_0(wq), TensorView::Q4_0(wk), TensorView::Q4_0(wv)) => {
            backend.gemm_q4_0_qkv(m, q_w.n, k_w.n, v_w.n, k, a_s, wq, wk, wv, cq_s, ck_s, cv_s)
        }
        (
            TensorView::Int8 { data: wq, scales: sq },
            TensorView::Int8 { data: wk, scales: sk },
            TensorView::Int8 { data: wv, scales: sv },
        ) => backend.gemm_q8_qkv(m, q_w.n, k_w.n, v_w.n, k, a_s, wq, sq, wk, sk, wv, sv, cq_s, ck_s, cv_s),
        _ => {
            q_w.gemm(backend, m, a, cq)?;
            k_w.gemm(backend, m, a, ck)?;
            v_w.gemm(backend, m, a, cv)?;
            Ok(())
        }
    }
}

struct ResolvedCpuLayer<'a> {
    is_sliding: bool,
    head_dim: usize,
    kv_heads: usize,
    eff_kvh: usize,
    is_reused: bool,
    cache_idx: usize,
    in_ln: &'a [f32],
    q_proj: CpuWeight<'a>,
    q_nw: &'a [f32],
    k_proj: Option<CpuWeight<'a>>,
    v_proj: Option<CpuWeight<'a>>,
    k_nw: Option<&'a [f32]>,
    o_proj: CpuWeight<'a>,
    pa_ln: &'a [f32],
    pf_ln: &'a [f32],
    gate_proj: CpuWeight<'a>,
    up_proj: CpuWeight<'a>,
    down_proj: CpuWeight<'a>,
    pff_ln: &'a [f32],
    ple_gate: Option<CpuWeight<'a>>,
    ple_proj: Option<CpuWeight<'a>>,
    pple_ln: Option<&'a [f32]>,
    layer_scalar: f32,
}

struct ResolvedCpuMtpHead<'a> {
    h_nw: &'a [f32],
    e_nw: &'a [f32],
    fusion_proj: CpuWeight<'a>,
    mlp_nw: &'a [f32],
    gate_proj: CpuWeight<'a>,
    up_proj: CpuWeight<'a>,
    down_proj: CpuWeight<'a>,
    fin_nw: &'a [f32],
}

struct ResolvedCpuEagle3<'a> {
    tap_layers: [usize; 3],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    tap_norms: [&'a [f32]; 3],
    fc_fuse: CpuWeight<'a>,
    h_nw: &'a [f32],
    e_nw: &'a [f32],
    fusion_proj: CpuWeight<'a>,
    attn_nw: &'a [f32],
    q_proj: CpuWeight<'a>,
    k_proj: CpuWeight<'a>,
    v_proj: CpuWeight<'a>,
    o_proj: CpuWeight<'a>,
    q_nw: &'a [f32],
    k_nw: &'a [f32],
    mlp_nw: &'a [f32],
    gate_proj: CpuWeight<'a>,
    up_proj: CpuWeight<'a>,
    down_proj: CpuWeight<'a>,
    fin_nw: &'a [f32],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CpuSpecMode {
    None,
    Mtp(usize),
    Eagle3Linear(usize),
    Eagle3Tree8,
}

const T8_DEPTH: [usize; 8] = [0, 1, 1, 2, 2, 2, 3, 4];
const T8_MASK: [u8; 8] = [0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0xCB];
const T8_CH0: [i8; 8] = [1, 3, 5, 6, -1, -1, 7, -1];
const T8_CH1: [i8; 8] = [2, 4, -1, -1, -1, -1, -1, -1];

#[inline]
fn gather_row_from_view(view: TensorView<'_>, row_idx: usize, cols: usize, scale: f32, out: &mut [f32]) -> Result<()> {
    ensure!(out.len() >= cols, "gather_row_from_view output too small");
    match view {
        TensorView::F32(s) => {
            let src = &s[row_idx * cols..(row_idx + 1) * cols];
            for i in 0..cols {
                out[i] = src[i] * scale;
            }
        }
        TensorView::F16(s) => {
            let src = &s[row_idx * cols..(row_idx + 1) * cols];
            for i in 0..cols {
                out[i] = f16::from_bits(src[i]).to_f32() * scale;
            }
        }
        TensorView::Int8 { data, scales } => {
            let row_sc = scales[row_idx] * scale;
            let src = &data[row_idx * cols..(row_idx + 1) * cols];
            for i in 0..cols {
                out[i] = (src[i] as f32) * row_sc;
            }
        }
        TensorView::Q4_0(raw) => {
            let n_blocks = (cols + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
            let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
            let row = &raw[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            for blk in 0..n_blocks {
                let off = blk * Q4_0_BLOCK_BYTES;
                let sc = f16::from_le_bytes([row[off], row[off + 1]]).to_f32() * scale;
                let base_c = blk * Q4_0_GROUP_SIZE;
                for p in 0..16 {
                    let b = row[off + 2 + p];
                    let c0 = base_c + 2 * p;
                    if c0 < cols {
                        out[c0] = ((b & 0x0F) as i32 - 8) as f32 * sc;
                    }
                    if c0 + 1 < cols {
                        out[c0 + 1] = (((b >> 4) & 0x0F) as i32 - 8) as f32 * sc;
                    }
                }
            }
        }
        TensorView::Q3_0(raw) => {
            let n_blocks = (cols + quartz_kernels::Q3_0_GROUP_SIZE - 1) / quartz_kernels::Q3_0_GROUP_SIZE;
            let row_bytes = n_blocks * quartz_kernels::Q3_0_BLOCK_BYTES;
            let row = &raw[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            for blk in 0..n_blocks {
                let off = blk * quartz_kernels::Q3_0_BLOCK_BYTES;
                let sc = f16::from_le_bytes([row[off], row[off + 1]]).to_f32() * scale;
                let lo = &row[off + 2..off + 10];
                let hi = u32::from_le_bytes([row[off + 10], row[off + 11], row[off + 12], row[off + 13]]);
                let base_c = blk * quartz_kernels::Q3_0_GROUP_SIZE;
                for j in 0..32 {
                    let c = base_c + j;
                    if c < cols {
                        let lo2 = (lo[j >> 2] >> ((j & 3) * 2)) & 3;
                        let hi1 = ((hi >> j) & 1) as u8;
                        out[c] = ((lo2 | (hi1 << 2)) as i32 - 4) as f32 * sc;
                    }
                }
            }
        }
        TensorView::NvFp4(_) => anyhow::bail!("NVFP4 embedding gather not supported (use INT8/Q4_0 embeddings)"),
    }
    Ok(())
}

/// Parallel top-2 argmax over `vocab` raw logits WITHOUT applying `tanh` to all 262,144 elements!
/// Because `30.0 * tanh(x / 30.0)` is strictly monotonically increasing, `argmax` is 100% identical,
/// and exact softcapped `(margin, ent)` is computed from only the top-2 raw scalars!
fn parallel_argmax_softcap_row(row: &[f32]) -> (u32, f32, f32) {
    let vocab = row.len();
    let chunk = 16_384usize;
    let n_chunks = (vocab + chunk - 1) / chunk;
    if n_chunks <= 1 {
        let mut idx1 = 0usize;
        let mut max1 = f32::NEG_INFINITY;
        let mut max2 = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > max1 {
                max2 = max1;
                max1 = v;
                idx1 = i;
            } else if v > max2 {
                max2 = v;
            }
        }
        let s1 = 30.0 * (max1 / 30.0).tanh();
        let s2 = 30.0 * (max2 / 30.0).tanh();
        let margin = (s1 - s2).max(0.0);
        let p1 = 1.0 / (1.0 + (-margin).exp());
        let p2 = 1.0 - p1;
        let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2.max(1e-7) * p2.max(1e-7).ln());
        return (idx1 as u32, margin, ent);
    }

    let mut partials_stack = [(0usize, f32::NEG_INFINITY, f32::NEG_INFINITY); 64];
    let mut partials_heap: Vec<(usize, f32, f32)>;
    let partials: &mut [(usize, f32, f32)] = if n_chunks <= 64 {
        &mut partials_stack[..n_chunks]
    } else {
        partials_heap = vec![(0usize, f32::NEG_INFINITY, f32::NEG_INFINITY); n_chunks];
        &mut partials_heap
    };
    let p_addr = partials.as_mut_ptr() as usize;
    pool::parallel_for_threads(n_chunks, |tid, n_active| {
        let c0 = (n_chunks * tid) / n_active;
        let c1 = (n_chunks * (tid + 1)) / n_active;
        for ci in c0..c1 {
            let s = ci * chunk;
            let e = (s + chunk).min(vocab);
            let mut idx1 = s;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            let slice = &row[s..e];
            for (off, &v) in slice.iter().enumerate() {
                if v > max1 {
                    max2 = max1;
                    max1 = v;
                    idx1 = s + off;
                } else if v > max2 {
                    max2 = v;
                }
            }
            unsafe {
                *(p_addr as *mut (usize, f32, f32)).add(ci) = (idx1, max1, max2);
            }
        }
    });

    let mut best_idx = 0usize;
    let mut best1 = f32::NEG_INFINITY;
    let mut best2 = f32::NEG_INFINITY;
    for &(idx, m1, m2) in partials.iter() {
        if m1 > best1 || (m1 == best1 && idx < best_idx) {
            best2 = best1.max(m2);
            best1 = m1;
            best_idx = idx;
        } else if m1 > best2 {
            best2 = m1;
        }
    }
    let s1 = 30.0 * (best1 / 30.0).tanh();
    let s2 = 30.0 * (best2 / 30.0).tanh();
    let margin = (s1 - s2).max(0.0);
    let p1 = 1.0 / (1.0 + (-margin).exp());
    let p2 = 1.0 - p1;
    let ent = -(p1.max(1e-7) * p1.max(1e-7).ln() + p2.max(1e-7) * p2.max(1e-7).ln());
    (best_idx as u32, margin, ent)
}

/// Persistent zero-alloc CPU chat decode loop (AVX-512 VNNI / AVX2 / Scalar).
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cpu_persistent(
    backend: &dyn Backend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_lm: Option<&CpuShortlistLmHead>,
    packed_cache: Option<&CpuPackedWeightCache>,
) -> Result<CpuChatBenchOut> {
    run_chat_cpu_persistent_with_prefix(
        backend,
        model,
        base_ctx,
        prompt_ids,
        None,
        false,
        max_tokens,
        eos_id,
        eot_id,
        use_mtp,
        high_effort,
        shortlist_lm,
        packed_cache,
    )
}

/// Persistent zero-alloc CPU chat decode loop with optional `PrefixKvCache` reuse & capture!
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cpu_persistent_with_prefix(
    backend: &dyn Backend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    external_prefix_kv: Option<(usize, &[Option<crate::decoder::CachedLayerKv>])>,
    capture_prefix_kv: bool,
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_lm: Option<&CpuShortlistLmHead>,
    packed_cache: Option<&CpuPackedWeightCache>,
) -> Result<CpuChatBenchOut> {
    let t0 = Instant::now();
    let m = &model.manifest;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let embed_scale = (d as f32).sqrt();
    let vocab = m.vocab_size;

    let ctx_tokens = base_ctx.map(|c| c.total_tokens).unwrap_or(0);
    let has_eagle3 = m.quartz.eagle3.is_some() && model.has_tensor("eagle3.fc_fuse.weight");
    let max_mtp_avail = if use_mtp { m.quartz.mtp_num_steps } else { 0 };
    // With 32K shortlist lm_head (8x smaller, L3-resident!), K=3 drafting is nearly free; without shortlist default K=1.
    let default_k = if shortlist_lm.is_some() { 3 } else { 1 };
    let mtp_k_limit: usize = std::env::var("QUARTZ_MTP_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_k);
    let max_mtp_k = max_mtp_avail.min(mtp_k_limit);

    let spec_mode = if !use_mtp {
        CpuSpecMode::None
    } else {
        let env_mode = std::env::var("QUARTZ_SPEC_MODE").ok().map(|s| s.to_ascii_lowercase());
        match env_mode.as_deref() {
            Some("mtp") => if max_mtp_k > 0 { CpuSpecMode::Mtp(max_mtp_k) } else { CpuSpecMode::None },
            Some("eagle3_k3") if has_eagle3 => CpuSpecMode::Eagle3Linear(3),
            Some("eagle3_k4") if has_eagle3 => CpuSpecMode::Eagle3Linear(4),
            Some("eagle3_k5") if has_eagle3 => CpuSpecMode::Eagle3Linear(5),
            Some("tree8") if has_eagle3 => CpuSpecMode::Eagle3Tree8,
            _ => {
                // Empirical Threadripper 9960X AVX-512 optimum: K=3 (M=4) fits single 4x4 VNNI tile!
                // On 4B Q3_0_mix (or when MTP heads are absent), EAGLE-3 K=3 wins; otherwise MTP K=3!
                let prefer_eagle3 = has_eagle3
                    && (max_mtp_k == 0 || (d >= 2560 && m.quant_mode == "q3_0_mix"));
                if prefer_eagle3 && shortlist_lm.is_some() {
                    CpuSpecMode::Eagle3Linear(3)
                } else if max_mtp_k > 0 {
                    CpuSpecMode::Mtp(max_mtp_k)
                } else if has_eagle3 {
                    CpuSpecMode::Eagle3Linear(3)
                } else {
                    CpuSpecMode::None
                }
            }
        }
    };
    let max_step_m = match spec_mode {
        CpuSpecMode::None => 1,
        CpuSpecMode::Mtp(k) => 1 + k,
        CpuSpecMode::Eagle3Linear(k) => 1 + k,
        CpuSpecMode::Eagle3Tree8 => 8,
    };
    let is_eagle3_mode = matches!(spec_mode, CpuSpecMode::Eagle3Linear(_) | CpuSpecMode::Eagle3Tree8);
    let max_lcp = prompt_ids.len().saturating_sub(1);
    let mut reused_prefix_len = if base_ctx.is_none() && !is_eagle3_mode {
        external_prefix_kv
            .map(|(l, _)| l.min(max_lcp))
            .filter(|&l| l >= 8)
            .unwrap_or(0)
    } else {
        0
    };
    if reused_prefix_len > 0 {
        if let Some((_, ext_kvs)) = external_prefix_kv {
            for li in 0..num_layers {
                if m.kv_sharing_modes[li].as_deref() == Some("reuse") {
                    continue;
                }
                let need = reused_prefix_len * m.layer_kv_heads[li] * m.layer_head_dims[li];
                let ok = ext_kvs
                    .get(li)
                    .and_then(|o| o.as_ref())
                    .map(|kv| kv.k.len() >= need && kv.v.len() >= need)
                    .unwrap_or(false);
                if !ok {
                    reused_prefix_len = 0;
                    break;
                }
            }
        } else {
            reused_prefix_len = 0;
        }
    }
    let prefill_len = prompt_ids.len() - reused_prefix_len;
    let max_batch = prefill_len.max(max_step_m);
    let max_total_kv = ctx_tokens + prompt_ids.len() + max_tokens + max_step_m + 16;

    let sl_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let fu_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_hd = sl_hd.max(fu_hd);
    let max_kvh = m.layer_kv_heads.iter().copied().max().unwrap_or(m.num_key_value_heads);

    // 1. Pre-compute RoPE tables ONCE for the entire generation!
    let (cos_sl_all, sin_sl_all) = build_rope_1d(max_total_kv, 0, sl_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu_all, sin_fu_all) = build_rope_1d(
        max_total_kv,
        0,
        fu_hd,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    // 2. Allocate persistent flat KV caches ONLY for unique (non-reused) layers, seeding from `base_ctx` if present!
    let mut k_cache: Vec<Option<Vec<f32>>> = vec![None; num_layers];
    let mut v_cache: Vec<Option<Vec<f32>>> = vec![None; num_layers];
    for li in 0..num_layers {
        let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
        if is_reused {
            continue;
        }
        let hd = m.layer_head_dims[li];
        let kvh = m.layer_kv_heads[li];
        let stride = kvh * hd;
        let mut kc = vec![0.0f32; max_total_kv * stride];
        let mut vc = vec![0.0f32; max_total_kv * stride];

        if reused_prefix_len > 0 {
            if let Some((_, ext_kvs)) = external_prefix_kv {
                if let Some(Some(pkv)) = ext_kvs.get(li) {
                    let copy_elems = reused_prefix_len * stride;
                    kc[..copy_elems].copy_from_slice(&pkv.k[..copy_elems]);
                    vc[..copy_elems].copy_from_slice(&pkv.v[..copy_elems]);
                }
            }
        } else if let Some(ctx) = base_ctx {
            if m.layer_types[li] == "sliding_attention" {
                if let Some(ring) = ctx.sliding_rings.get(&li) {
                    let vl = ring.valid_len();
                    if vl > 0 {
                        let (pk, pv) = ring.ordered_kv();
                        let start_slot = ctx_tokens.saturating_sub(vl);
                        kc[start_slot * stride..(start_slot + vl) * stride].copy_from_slice(&pk);
                        vc[start_slot * stride..(start_slot + vl) * stride].copy_from_slice(&pv);
                    }
                }
            } else if let Some(store) = ctx.global_stores.get(&li) {
                let is_perm = m.quartz.is_prope_permuted;
                for (bid, slab) in store.cold_slabs.iter().enumerate() {
                    let t0_b = ctx.blocks[bid].token_start;
                    let (mut kd, vd) = slab.dequantize_to_f32();
                    for t in 0..slab.num_tokens {
                        let abs_p = t0_b + t;
                        if abs_p >= ctx_tokens {
                            break;
                        }
                        let c_row = &cos_fu_all[abs_p * hd..(abs_p + 1) * hd];
                        let s_row = &sin_fu_all[abs_p * hd..(abs_p + 1) * hd];
                        for h_i in 0..kvh {
                            let off = (t * kvh + h_i) * hd;
                            apply_lazy_prope_25_vec_inplace(
                                &mut kd[off..off + hd],
                                c_row,
                                s_row,
                                hd,
                                m.rope_full_partial_rotary_factor,
                                is_perm,
                            );
                        }
                        kc[abs_p * stride..(abs_p + 1) * stride]
                            .copy_from_slice(&kd[t * stride..(t + 1) * stride]);
                        vc[abs_p * stride..(abs_p + 1) * stride]
                            .copy_from_slice(&vd[t * stride..(t + 1) * stride]);
                    }
                }
            }
        }
        k_cache[li] = Some(kc);
        v_cache[li] = Some(vc);
    }

    let donor_sliding_idx = (0..num_layers)
        .rfind(|&l| m.layer_types[l] == "sliding_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));
    let donor_full_idx = (0..num_layers)
        .rfind(|&l| m.layer_types[l] == "full_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));

    // 3. Pre-resolve ALL weights & norm slices ONCE (zero format! / HashMap lookups during decode!)
    let (emb_view, _) = model.tensor_view("backbone.language_model.embed_tokens.weight")?;
    let emb_ple_view = if ple_d > 0 {
        Some(model.tensor_view("backbone.language_model.embed_tokens_per_layer.weight")?.0)
    } else {
        None
    };
    let (ple_model_proj, ple_nw) = if ple_d > 0 {
        (
            Some(CpuWeight::resolve(model, packed_cache, "backbone.language_model.per_layer_model_projection.weight")?),
            Some(model.tensor_f32("backbone.language_model.per_layer_projection_norm.weight")?),
        )
    } else {
        (None, None)
    };

    let mut layers: Vec<ResolvedCpuLayer<'_>> = Vec::with_capacity(num_layers);
    let mut max_mlp_inter = 0usize;
    for li in 0..num_layers {
        let pfx = format!("backbone.language_model.layers.{li}");
        let is_sliding = m.layer_types[li] == "sliding_attention";
        let head_dim = m.layer_head_dims[li];
        let kv_heads = m.layer_kv_heads[li];
        let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
        let cache_idx = if is_reused {
            if is_sliding {
                donor_sliding_idx.unwrap()
            } else {
                donor_full_idx.unwrap()
            }
        } else {
            li
        };
        let eff_kvh = m.layer_kv_heads[cache_idx];

        let in_ln = model.tensor_f32(&format!("{pfx}.input_layernorm.weight"))?;
        let q_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.self_attn.q_proj.weight"))?;
        let q_nw = model.tensor_f32(&format!("{pfx}.self_attn.q_norm.weight"))?;
        let (k_proj, v_proj, k_nw) = if !is_reused {
            (
                Some(CpuWeight::resolve(model, packed_cache, &format!("{pfx}.self_attn.k_proj.weight"))?),
                Some(CpuWeight::resolve(model, packed_cache, &format!("{pfx}.self_attn.v_proj.weight"))?),
                Some(model.tensor_f32(&format!("{pfx}.self_attn.k_norm.weight"))?),
            )
        } else {
            (None, None, None)
        };
        let o_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.self_attn.o_proj.weight"))?;
        let pa_ln = model.tensor_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        let pf_ln = model.tensor_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"))?;
        let gate_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.mlp.gate_proj.weight"))?;
        let up_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.mlp.up_proj.weight"))?;
        let down_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.mlp.down_proj.weight"))?;
        let mlp_inter = gate_proj.n;
        max_mlp_inter = max_mlp_inter.max(mlp_inter);
        let pff_ln = model.tensor_f32(&format!("{pfx}.post_feedforward_layernorm.weight"))?;
        let (ple_gate, ple_proj, pple_ln) = if ple_d > 0 {
            (
                Some(CpuWeight::resolve(model, packed_cache, &format!("{pfx}.per_layer_input_gate.weight"))?),
                Some(CpuWeight::resolve(model, packed_cache, &format!("{pfx}.per_layer_projection.weight"))?),
                Some(model.tensor_f32(&format!("{pfx}.post_per_layer_input_norm.weight"))?),
            )
        } else {
            (None, None, None)
        };
        let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);

        layers.push(ResolvedCpuLayer {
            is_sliding,
            head_dim,
            kv_heads,
            eff_kvh,
            is_reused,
            cache_idx,
            in_ln,
            q_proj,
            q_nw,
            k_proj,
            v_proj,
            k_nw,
            o_proj,
            pa_ln,
            pf_ln,
            gate_proj,
            up_proj,
            down_proj,
            pff_ln,
            ple_gate,
            ple_proj,
            pple_ln,
            layer_scalar,
        });
    }

    let fin_ln = model.tensor_f32("backbone.language_model.norm.weight")?;
    let (lm_view, lm_shape) = model.lm_head_view()?;
    let lm_head_w = CpuWeight::from_view(lm_view, lm_shape, packed_cache.and_then(|c| c.lm_head.as_ref()))?;

    let betas: &[f32] = model.tensor_f32("looped_core.beta").unwrap_or(&[]);
    let loop_gate_w = if model.has_tensor("looped_core.loop_gate.weight") {
        Some(CpuWeight::resolve(model, packed_cache, "looped_core.loop_gate.weight")?)
    } else {
        None
    };
    let loop_gate_b = model.tensor_f32("looped_core.loop_gate.bias").ok();

    let mut mtp_heads: Vec<ResolvedCpuMtpHead<'_>> = Vec::with_capacity(max_mtp_k);
    let mut max_mtp_inter = 0usize;
    if matches!(spec_mode, CpuSpecMode::Mtp(_)) {
        for k in 0..max_mtp_k {
            let pfx = format!("mtp.heads.{k}");
            if !model.has_tensor(&format!("{pfx}.fusion_proj.weight")) {
                break;
            }
            let gate_proj = CpuWeight::resolve(model, packed_cache, &format!("{pfx}.gate_proj.weight"))?;
            max_mtp_inter = max_mtp_inter.max(gate_proj.n);
            mtp_heads.push(ResolvedCpuMtpHead {
                h_nw: model.tensor_f32(&format!("{pfx}.h_norm.weight"))?,
                e_nw: model.tensor_f32(&format!("{pfx}.e_norm.weight"))?,
                fusion_proj: CpuWeight::resolve(model, packed_cache, &format!("{pfx}.fusion_proj.weight"))?,
                mlp_nw: model.tensor_f32(&format!("{pfx}.mlp_norm.weight"))?,
                gate_proj,
                up_proj: CpuWeight::resolve(model, packed_cache, &format!("{pfx}.up_proj.weight"))?,
                down_proj: CpuWeight::resolve(model, packed_cache, &format!("{pfx}.down_proj.weight"))?,
                fin_nw: model.tensor_f32(&format!("{pfx}.final_norm.weight"))?,
            });
        }
    }
    let mtp_k = mtp_heads.len();

    let eagle3: Option<ResolvedCpuEagle3<'_>> = if matches!(spec_mode, CpuSpecMode::Eagle3Linear(_) | CpuSpecMode::Eagle3Tree8) {
        if let Some(ref ec) = m.quartz.eagle3 {
            if ec.tap_layers.len() == 3 && model.has_tensor("eagle3.fc_fuse.weight") {
                let gate_proj = CpuWeight::resolve(model, packed_cache, "eagle3.gate_proj.weight")?;
                max_mtp_inter = max_mtp_inter.max(gate_proj.n);
                Some(ResolvedCpuEagle3 {
                    tap_layers: [ec.tap_layers[0], ec.tap_layers[1], ec.tap_layers[2]],
                    num_heads: ec.num_heads,
                    num_kv_heads: ec.num_kv_heads,
                    head_dim: ec.head_dim,
                    rope_theta: ec.rope_theta,
                    tap_norms: [
                        model.tensor_f32("eagle3.tap_norms.0.weight")?,
                        model.tensor_f32("eagle3.tap_norms.1.weight")?,
                        model.tensor_f32("eagle3.tap_norms.2.weight")?,
                    ],
                    fc_fuse: CpuWeight::resolve(model, packed_cache, "eagle3.fc_fuse.weight")?,
                    h_nw: model.tensor_f32("eagle3.h_norm.weight")?,
                    e_nw: model.tensor_f32("eagle3.e_norm.weight")?,
                    fusion_proj: CpuWeight::resolve(model, packed_cache, "eagle3.fusion_proj.weight")?,
                    attn_nw: model.tensor_f32("eagle3.attn_norm.weight")?,
                    q_proj: CpuWeight::resolve(model, packed_cache, "eagle3.q_proj.weight")?,
                    k_proj: CpuWeight::resolve(model, packed_cache, "eagle3.k_proj.weight")?,
                    v_proj: CpuWeight::resolve(model, packed_cache, "eagle3.v_proj.weight")?,
                    o_proj: CpuWeight::resolve(model, packed_cache, "eagle3.o_proj.weight")?,
                    q_nw: model.tensor_f32("eagle3.q_norm.weight")?,
                    k_nw: model.tensor_f32("eagle3.k_norm.weight")?,
                    mlp_nw: model.tensor_f32("eagle3.mlp_norm.weight")?,
                    gate_proj,
                    up_proj: CpuWeight::resolve(model, packed_cache, "eagle3.up_proj.weight")?,
                    down_proj: CpuWeight::resolve(model, packed_cache, "eagle3.down_proj.weight")?,
                    fin_nw: model.tensor_f32("eagle3.final_norm.weight")?,
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // 4. Pre-allocate ALL scratch buffers ONCE (zero heap allocs inside the decode loop!)
    let ple_total = num_layers * ple_d;
    let mut hidden = vec![0.0f32; max_batch * d];
    let mut final_hidden = vec![0.0f32; max_batch * d];
    let mut normed = vec![0.0f32; max_batch * d];
    let mut proj_d = vec![0.0f32; max_batch * d];
    let mut q_raw = vec![0.0f32; max_batch * n_heads * max_hd];
    let mut q_buf = vec![0.0f32; max_batch * n_heads * max_hd];
    let mut k_raw = vec![0.0f32; max_batch * max_kvh * max_hd];
    let mut v_raw = vec![0.0f32; max_batch * max_kvh * max_hd];
    let mut attn_out = vec![0.0f32; max_batch * n_heads * max_hd];
    let mut gate_buf = vec![0.0f32; max_batch * max_mlp_inter];
    let mut up_buf = vec![0.0f32; max_batch * max_mlp_inter];
    let mut tok_ple = vec![0.0f32; max_batch * ple_total];
    let mut proj_ple = vec![0.0f32; max_batch * ple_total];
    let mut ple_all = vec![0.0f32; max_batch * ple_total];
    let mut ple_gate_buf = vec![0.0f32; max_batch * ple_d.max(1)];
    let mut logits_buf = vec![0.0f32; max_step_m * vocab];

    // Looped core scratch (only touched if beta != 0 and loops > 1)
    let mut h_prev_loop = vec![0.0f32; max_step_m * d];
    let mut loop_gates = vec![0.0f32; max_step_m * d];

    // MTP + EAGLE-3 scratch
    let mut mtp_h_cur = vec![0.0f32; d];
    let mut mtp_emb = vec![0.0f32; d];
    let mut mtp_cat = vec![0.0f32; 2 * d];
    let mut mtp_z = vec![0.0f32; d];
    let mut mtp_zn = vec![0.0f32; d];
    let mut mtp_gate = vec![0.0f32; max_mtp_inter.max(1)];
    let mut mtp_up = vec![0.0f32; max_mtp_inter.max(1)];
    let mut mtp_mlp_out = vec![0.0f32; d];

    let (e3_cos, e3_sin, mut e3_k_cache, mut e3_v_cache, mut e3_taps, mut e3_cat3, mut e3_fused, mut e3_root_h) =
        if let Some(ref e3) = eagle3 {
            let (c, s) = build_rope_1d(max_total_kv, 0, e3.head_dim, e3.rope_theta, 1.0);
            let kvs = e3.num_kv_heads * e3.head_dim;
            (
                c,
                s,
                vec![0.0f32; max_total_kv * kvs],
                vec![0.0f32; max_total_kv * kvs],
                [
                    vec![0.0f32; max_batch * d],
                    vec![0.0f32; max_batch * d],
                    vec![0.0f32; max_batch * d],
                ],
                vec![0.0f32; max_batch * 3 * d],
                vec![0.0f32; max_batch * d],
                vec![0.0f32; d],
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                [Vec::new(), Vec::new(), Vec::new()],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
    let e3_nh = eagle3.as_ref().map(|e| e.num_heads).unwrap_or(8);
    let e3_kvh = eagle3.as_ref().map(|e| e.num_kv_heads).unwrap_or(2);
    let e3_hd = eagle3.as_ref().map(|e| e.head_dim).unwrap_or(128);
    let mut e3_q_raw = vec![0.0f32; e3_nh * e3_hd];
    let mut e3_q = vec![0.0f32; e3_nh * e3_hd];
    let mut e3_k_raw = vec![0.0f32; e3_kvh * e3_hd];
    let mut e3_v_raw = vec![0.0f32; e3_kvh * e3_hd];
    let mut e3_ao = vec![0.0f32; e3_nh * e3_hd];
    let mut e3_h_n0 = vec![0.0f32; d];
    let mut e3_h_n1 = vec![0.0f32; d];
    let mut e3_h_n3 = vec![0.0f32; d];
    let mut e3_h_tmp = vec![0.0f32; d];
    let e3_tap_layers = eagle3.as_ref().map(|e| e.tap_layers).unwrap_or([usize::MAX; 3]);
    let e3_kv_start_valid = ctx_tokens;

    let core_start = m.quartz.loop_core_range.0;
    let core_end = m.quartz.loop_core_range.1.min(num_layers);
    let ple_embed_scale = (ple_d as f32).sqrt();
    let model_proj_scale = (d as f32).powf(-0.5);
    let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;

    // Helper closure to run ONE full forward pass of `seq_q` tokens at `pos_offset` in-place!
    let mut forward_step = |tok_ids: &[u32],
                            pos_offset: usize,
                            step_loops: usize,
                            is_tree8: bool,
                            k_cache: &mut [Option<Vec<f32>>],
                            v_cache: &mut [Option<Vec<f32>>],
                            out_final_hidden: &mut [f32],
                            mut tap_out: Option<&mut [Vec<f32>; 3]>|
     -> Result<()> {
        let seq_q = tok_ids.len();
        // 1. Gather token embeddings -> hidden[..seq_q * d]
        for (t, &tid) in tok_ids.iter().enumerate() {
            gather_row_from_view(emb_view, tid as usize, d, embed_scale, &mut hidden[t * d..(t + 1) * d])?;
        }

        // 2. Compute Per-Layer Embeddings (PLE) in-place into `ple_all[..seq_q * ple_total]`
        if ple_d > 0 {
            if let (Some(ep_view), Some(pm_proj), Some(p_nw)) = (emb_ple_view, ple_model_proj, ple_nw) {
                for (t, &tid) in tok_ids.iter().enumerate() {
                    gather_row_from_view(
                        ep_view,
                        tid as usize,
                        ple_total,
                        ple_embed_scale,
                        &mut tok_ple[t * ple_total..(t + 1) * ple_total],
                    )?;
                }
                pm_proj.gemm(backend, seq_q, &hidden, &mut proj_ple)?;
                let n_ple_elems = seq_q * ple_total;
                for v in &mut proj_ple[..n_ple_elems] {
                    *v *= model_proj_scale;
                }
                rms_norm_rows(
                    &proj_ple[..n_ple_elems],
                    Some(p_nw),
                    seq_q * num_layers,
                    ple_d,
                    eps,
                    &mut ple_all[..n_ple_elems],
                );
                for idx in 0..n_ple_elems {
                    ple_all[idx] = (ple_all[idx] + tok_ple[idx]) * inv_sqrt_2;
                }
            }
        }

        // Helper to run a single transformer layer `li` on `hidden[..seq_q * d]`
        let run_layer = |li: usize,
                         write_kv: bool,
                         hidden: &mut [f32],
                         normed: &mut [f32],
                         proj_d: &mut [f32],
                         q_raw: &mut [f32],
                         q_buf: &mut [f32],
                         k_raw: &mut [f32],
                         v_raw: &mut [f32],
                         attn_out: &mut [f32],
                         gate_buf: &mut [f32],
                         up_buf: &mut [f32],
                         ple_gate_buf: &mut [f32],
                         k_cache: &mut [Option<Vec<f32>>],
                         v_cache: &mut [Option<Vec<f32>>]|
         -> Result<()> {
            let l = &layers[li];
            let hd = l.head_dim;
            let q_stride = n_heads * hd;
            let kvh = l.eff_kvh;
            let kv_groups = n_heads / kvh;
            let (cos_all, sin_all) = if l.is_sliding {
                (&cos_sl_all, &sin_sl_all)
            } else {
                (&cos_fu_all, &sin_fu_all)
            };
            let cos_sl = &cos_all[pos_offset * hd..(pos_offset + seq_q) * hd];
            let sin_sl = &sin_all[pos_offset * hd..(pos_offset + seq_q) * hd];

            let apply_step_rope = |buf: &mut [f32], n_h: usize| {
                if is_tree8 && seq_q == 8 {
                    let row_stride = n_h * hd;
                    for node in 0..8 {
                        let rp = pos_offset + T8_DEPTH[node];
                        apply_rope_1d_inplace(
                            &mut buf[node * row_stride..(node + 1) * row_stride],
                            1,
                            n_h,
                            hd,
                            &cos_all[rp * hd..(rp + 1) * hd],
                            &sin_all[rp * hd..(rp + 1) * hd],
                        );
                    }
                } else {
                    apply_rope_1d_inplace(buf, seq_q, n_h, hd, cos_sl, sin_sl);
                }
            };

            // --- Self-Attention (Fused 1-Barrier Q+K+V on unique layers!) ---
            rms_norm_rows(&hidden[..seq_q * d], Some(l.in_ln), seq_q, d, eps, &mut normed[..seq_q * d]);
            if !l.is_reused && write_kv {
                let kv_stride = l.kv_heads * hd;
                gemm_qkv_views(
                    backend,
                    &l.q_proj,
                    &l.k_proj.unwrap(),
                    &l.v_proj.unwrap(),
                    seq_q,
                    normed,
                    q_raw,
                    k_raw,
                    v_raw,
                )?;
                rms_norm_rows(
                    &q_raw[..seq_q * q_stride],
                    Some(l.q_nw),
                    seq_q * n_heads,
                    hd,
                    eps,
                    &mut q_buf[..seq_q * q_stride],
                );
                apply_step_rope(&mut q_buf[..seq_q * q_stride], n_heads);
                let kc = k_cache[l.cache_idx].as_mut().unwrap();
                let vc = v_cache[l.cache_idx].as_mut().unwrap();
                let k_dst = &mut kc[pos_offset * kv_stride..(pos_offset + seq_q) * kv_stride];
                let v_dst = &mut vc[pos_offset * kv_stride..(pos_offset + seq_q) * kv_stride];
                rms_norm_rows(&k_raw[..seq_q * kv_stride], l.k_nw, seq_q * l.kv_heads, hd, eps, k_dst);
                apply_step_rope(k_dst, l.kv_heads);
                rms_norm_rows(&v_raw[..seq_q * kv_stride], None, seq_q * l.kv_heads, hd, eps, v_dst);
            } else {
                l.q_proj.gemm(backend, seq_q, normed, q_raw)?;
                rms_norm_rows(
                    &q_raw[..seq_q * q_stride],
                    Some(l.q_nw),
                    seq_q * n_heads,
                    hd,
                    eps,
                    &mut q_buf[..seq_q * q_stride],
                );
                apply_step_rope(&mut q_buf[..seq_q * q_stride], n_heads);
            }

            // Static zero-atomic parallel causal / Tree-8 GQA attention across `(local_qi, head)`!
            let k_ref: &[f32] = k_cache[l.cache_idx].as_deref().unwrap();
            let v_ref: &[f32] = v_cache[l.cache_idx].as_deref().unwrap();
            let q_ro: &[f32] = &q_buf[..seq_q * q_stride];
            let attn_addr = attn_out.as_mut_ptr() as usize;
            let total_qh = seq_q * n_heads;
            let is_sliding = l.is_sliding;

            pool::parallel_for_threads(total_qh, |tid, n_active| {
                let qh0 = (total_qh * tid) / n_active;
                let qh1 = (total_qh * (tid + 1)) / n_active;
                let mut sc_stack = [0.0f32; 1024];
                for qh in qh0..qh1 {
                    let local_qi = qh / n_heads;
                    let h = qh % n_heads;
                    let kvh_i = h / kv_groups;
                    let q_vec = &q_ro[(local_qi * n_heads + h) * hd..(local_qi * n_heads + h + 1) * hd];
                    let out_h = unsafe {
                        std::slice::from_raw_parts_mut((attn_addr as *mut f32).add((local_qi * n_heads + h) * hd), hd)
                    };
                    out_h.fill(0.0);

                    if is_tree8 && seq_q == 8 {
                        let rope_pos = pos_offset + T8_DEPTH[local_qi];
                        let k_start = if is_sliding && rope_pos >= sliding_window {
                            rope_pos + 1 - sliding_window
                        } else {
                            0
                        };
                        let mask = T8_MASK[local_qi];
                        let prefix_len = pos_offset.saturating_sub(k_start);
                        let mut tree_slots = [0usize; 8];
                        let mut n_tree = 0usize;
                        for j in 0..8 {
                            if (mask >> j) & 1 != 0 {
                                tree_slots[n_tree] = pos_offset + j;
                                n_tree += 1;
                            }
                        }
                        let k_len = prefix_len + n_tree;
                        if k_len <= 1024 {
                            let sc = &mut sc_stack[..k_len];
                            for (idx, ki) in (k_start..pos_offset).enumerate() {
                                let k_off = (ki * kvh + kvh_i) * hd;
                                sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                            }
                            for t in 0..n_tree {
                                let k_off = (tree_slots[t] * kvh + kvh_i) * hd;
                                sc[prefix_len + t] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                            }
                            softmax_inplace(sc);
                            for (idx, ki) in (k_start..pos_offset).enumerate() {
                                let v_off = (ki * kvh + kvh_i) * hd;
                                axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + hd], out_h);
                            }
                            for t in 0..n_tree {
                                let v_off = (tree_slots[t] * kvh + kvh_i) * hd;
                                axpy_f32_fast(sc[prefix_len + t], &v_ref[v_off..v_off + hd], out_h);
                            }
                        } else {
                            let mut sc = vec![0.0f32; k_len];
                            for (idx, ki) in (k_start..pos_offset).enumerate() {
                                let k_off = (ki * kvh + kvh_i) * hd;
                                sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                            }
                            for t in 0..n_tree {
                                let k_off = (tree_slots[t] * kvh + kvh_i) * hd;
                                sc[prefix_len + t] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                            }
                            softmax_inplace(&mut sc);
                            for (idx, ki) in (k_start..pos_offset).enumerate() {
                                let v_off = (ki * kvh + kvh_i) * hd;
                                axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + hd], out_h);
                            }
                            for t in 0..n_tree {
                                let v_off = (tree_slots[t] * kvh + kvh_i) * hd;
                                axpy_f32_fast(sc[prefix_len + t], &v_ref[v_off..v_off + hd], out_h);
                            }
                        }
                        continue;
                    }

                    let global_qi = pos_offset + local_qi;
                    let k_start = if is_sliding && global_qi >= sliding_window {
                        global_qi + 1 - sliding_window
                    } else {
                        0
                    };
                    let k_len = global_qi + 1 - k_start;

                    if k_len <= 1024 {
                        let sc = &mut sc_stack[..k_len];
                        for (idx, ki) in (k_start..=global_qi).enumerate() {
                            let k_off = (ki * kvh + kvh_i) * hd;
                            sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                        }
                        softmax_inplace(sc);
                        for (idx, ki) in (k_start..=global_qi).enumerate() {
                            let v_off = (ki * kvh + kvh_i) * hd;
                            axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + hd], out_h);
                        }
                    } else {
                        let mut sc = vec![0.0f32; k_len];
                        for (idx, ki) in (k_start..=global_qi).enumerate() {
                            let k_off = (ki * kvh + kvh_i) * hd;
                            sc[idx] = dot_f32_fast(q_vec, &k_ref[k_off..k_off + hd]);
                        }
                        softmax_inplace(&mut sc);
                        for (idx, ki) in (k_start..=global_qi).enumerate() {
                            let v_off = (ki * kvh + kvh_i) * hd;
                            axpy_f32_fast(sc[idx], &v_ref[v_off..v_off + hd], out_h);
                        }
                    }
                }
            });

            l.o_proj.gemm(backend, seq_q, attn_out, proj_d)?;
            rms_norm_rows(&proj_d[..seq_q * d], Some(l.pa_ln), seq_q, d, eps, &mut normed[..seq_q * d]);
            for i in 0..(seq_q * d) {
                hidden[i] += normed[i];
            }

            // --- MLP (Fused 1-Barrier Gate + Up + GeGLU tanh!) ---
            rms_norm_rows(&hidden[..seq_q * d], Some(l.pf_ln), seq_q, d, eps, &mut normed[..seq_q * d]);
            gemm_dual_geglu_views(backend, &l.gate_proj, &l.up_proj, seq_q, normed, gate_buf, up_buf)?;
            l.down_proj.gemm(backend, seq_q, gate_buf, proj_d)?;
            rms_norm_rows(&proj_d[..seq_q * d], Some(l.pff_ln), seq_q, d, eps, &mut normed[..seq_q * d]);
            for i in 0..(seq_q * d) {
                hidden[i] += normed[i];
            }

            // --- PLE Gated Residual ---
            if ple_d > 0 {
                if let (Some(pg), Some(pp), Some(p_ln)) = (l.ple_gate, l.ple_proj, l.pple_ln) {
                    pg.gemm(backend, seq_q, hidden, ple_gate_buf)?;
                    for t in 0..seq_q {
                        let ps = &ple_all[(t * num_layers + li) * ple_d..(t * num_layers + li + 1) * ple_d];
                        let gs = &mut ple_gate_buf[t * ple_d..(t + 1) * ple_d];
                        gelu_mul_slice_fast(gs, ps);
                    }
                    pp.gemm(backend, seq_q, ple_gate_buf, proj_d)?;
                    rms_norm_rows(&proj_d[..seq_q * d], Some(p_ln), seq_q, d, eps, &mut normed[..seq_q * d]);
                    for i in 0..(seq_q * d) {
                        hidden[i] += normed[i];
                    }
                }
            }

            // --- Layer Scalar ---
            if (l.layer_scalar - 1.0).abs() > 1e-7 {
                let sc = l.layer_scalar;
                for v in &mut hidden[..seq_q * d] {
                    *v *= sc;
                }
            }
            Ok(())
        };

        // Pass 1: Prologue + Core
        for li in 0..core_end {
            run_layer(
                li,
                true,
                &mut hidden,
                &mut normed,
                &mut proj_d,
                &mut q_raw,
                &mut q_buf,
                &mut k_raw,
                &mut v_raw,
                &mut attn_out,
                &mut gate_buf,
                &mut up_buf,
                &mut ple_gate_buf,
                k_cache,
                v_cache,
            )?;
            if let Some(taps) = tap_out.as_deref_mut() {
                for ti in 0..3 {
                    if li == e3_tap_layers[ti] {
                        taps[ti][..seq_q * d].copy_from_slice(&hidden[..seq_q * d]);
                    }
                }
            }
        }

        // Optional Adaptive Looped Core (Pass 2..step_loops) — zero-cost skip when beta == 0!
        for pass_idx in 1..step_loops {
            let beta_val = betas.get(pass_idx - 1).copied().unwrap_or(0.0);
            if beta_val.abs() < 1e-7 {
                break;
            }
            h_prev_loop[..seq_q * d].copy_from_slice(&hidden[..seq_q * d]);
            for li in core_start..core_end {
                run_layer(
                    li,
                    false,
                    &mut hidden,
                    &mut normed,
                    &mut proj_d,
                    &mut q_raw,
                    &mut q_buf,
                    &mut k_raw,
                    &mut v_raw,
                    &mut attn_out,
                    &mut gate_buf,
                    &mut up_buf,
                    &mut ple_gate_buf,
                    k_cache,
                    v_cache,
                )?;
            }
            let has_gates = if let Some(lg_w) = loop_gate_w {
                lg_w.gemm(backend, seq_q, &h_prev_loop, &mut loop_gates)?;
                if let Some(bias) = loop_gate_b {
                    for t in 0..seq_q {
                        for c in 0..d {
                            loop_gates[t * d + c] += bias[c];
                        }
                    }
                }
                true
            } else {
                false
            };
            let scale = beta_val.tanh();
            let mut diff_sq = 0.0f64;
            let mut norm_sq = 0.0f64;
            for i in 0..(seq_q * d) {
                let g = if has_gates {
                    1.0 / (1.0 + (-loop_gates[i]).exp())
                } else {
                    0.5
                };
                let delta = scale * g * hidden[i];
                hidden[i] = h_prev_loop[i] + delta;
                diff_sq += (delta as f64) * (delta as f64);
                norm_sq += (h_prev_loop[i] as f64) * (h_prev_loop[i] as f64);
            }
            let rel_delta = (diff_sq.sqrt() / norm_sq.sqrt().max(1e-6)) as f32;
            if rel_delta < 0.02 {
                break;
            }
        }

        // Coda
        for li in core_end..num_layers {
            run_layer(
                li,
                true,
                &mut hidden,
                &mut normed,
                &mut proj_d,
                &mut q_raw,
                &mut q_buf,
                &mut k_raw,
                &mut v_raw,
                &mut attn_out,
                &mut gate_buf,
                &mut up_buf,
                &mut ple_gate_buf,
                k_cache,
                v_cache,
            )?;
            if let Some(taps) = tap_out.as_deref_mut() {
                for ti in 0..3 {
                    if li == e3_tap_layers[ti] {
                        taps[ti][..seq_q * d].copy_from_slice(&hidden[..seq_q * d]);
                    }
                }
            }
        }

        rms_norm_rows(
            &hidden[..seq_q * d],
            Some(fin_ln),
            seq_q,
            d,
            eps,
            &mut out_final_hidden[..seq_q * d],
        );
        Ok(())
    };

    // 5. Prefill prompt suffix -> first token (skipping cached KV prefix when hit!)
    let prefill_ids = &prompt_ids[reused_prefix_len..];
    forward_step(
        prefill_ids,
        ctx_tokens + reused_prefix_len,
        1,
        false,
        &mut k_cache,
        &mut v_cache,
        &mut final_hidden,
        if eagle3.is_some() { Some(&mut e3_taps) } else { None },
    )?;
    let mut cur_kv_len = ctx_tokens + prompt_ids.len();

    let captured_prefix_kv = if capture_prefix_kv
        && base_ctx.is_none()
        && prompt_ids.len() >= 16
        && prompt_ids.len() <= 4096
    {
        let mut cap = vec![None; num_layers];
        for li in 0..num_layers {
            if let (Some(kc), Some(vc)) = (k_cache[li].as_deref(), v_cache[li].as_deref()) {
                let kvh = m.layer_kv_heads[li];
                let hd = m.layer_head_dims[li];
                let keep = prompt_ids.len() * kvh * hd;
                if kc.len() >= keep && vc.len() >= keep {
                    cap[li] = Some(crate::decoder::CachedLayerKv {
                        k: kc[..keep].to_vec(),
                        v: vc[..keep].to_vec(),
                        kv_heads: kvh,
                        head_dim: hd,
                    });
                }
            }
        }
        Some(cap)
    } else {
        None
    };

    // Helper: fuse 3 backbone tap buffers `[n_rows, D]` -> `e3_fused[..n_rows * D]`
    let fuse_e3_taps = |e3: &ResolvedCpuEagle3<'_>,
                        taps: &[Vec<f32>; 3],
                        n_rows: usize,
                        cat3: &mut [f32],
                        fused: &mut [f32]|
     -> Result<()> {
        for r in 0..n_rows {
            for ti in 0..3 {
                rms_norm_rows(
                    &taps[ti][r * d..(r + 1) * d],
                    Some(e3.tap_norms[ti]),
                    1,
                    d,
                    eps,
                    &mut cat3[r * 3 * d + ti * d..r * 3 * d + (ti + 1) * d],
                );
            }
        }
        e3.fc_fuse.gemm(backend, n_rows, &cat3[..n_rows * 3 * d], &mut fused[..n_rows * d])
    };

    // Helper: write teacher-forced EAGLE-3 K/V for one `(h_in, tok_id)` pair at `pos` (zero KV drift!)
    let e3_write_kv_only = |e3: &ResolvedCpuEagle3<'_>,
                            h_in: &[f32],
                            tok_id: u32,
                            pos: usize,
                            e3_k_cache: &mut [f32],
                            e3_v_cache: &mut [f32],
                            mtp_emb: &mut [f32],
                            mtp_cat: &mut [f32],
                            mtp_z: &mut [f32],
                            mtp_zn: &mut [f32],
                            e3_k_raw: &mut [f32],
                            e3_v_raw: &mut [f32]|
     -> Result<()> {
        gather_row_from_view(emb_view, tok_id as usize, d, embed_scale, mtp_emb)?;
        rms_norm_rows(h_in, Some(e3.h_nw), 1, d, eps, &mut mtp_cat[..d]);
        rms_norm_rows(mtp_emb, Some(e3.e_nw), 1, d, eps, &mut mtp_cat[d..]);
        e3.fusion_proj.gemm(backend, 1, mtp_cat, mtp_z)?;
        rms_norm_rows(mtp_z, Some(e3.attn_nw), 1, d, eps, mtp_zn);
        e3.k_proj.gemm(backend, 1, mtp_zn, e3_k_raw)?;
        e3.v_proj.gemm(backend, 1, mtp_zn, e3_v_raw)?;
        let kvs = e3.num_kv_heads * e3.head_dim;
        let kd = &mut e3_k_cache[pos * kvs..(pos + 1) * kvs];
        let vd = &mut e3_v_cache[pos * kvs..(pos + 1) * kvs];
        rms_norm_rows(&e3_k_raw[..kvs], Some(e3.k_nw), e3.num_kv_heads, e3.head_dim, eps, kd);
        apply_rope_1d_inplace(
            kd,
            1,
            e3.num_kv_heads,
            e3.head_dim,
            &e3_cos[pos * e3.head_dim..(pos + 1) * e3.head_dim],
            &e3_sin[pos * e3.head_dim..(pos + 1) * e3.head_dim],
        );
        rms_norm_rows(&e3_v_raw[..kvs], None, e3.num_kv_heads, e3.head_dim, eps, vd);
        Ok(())
    };

    // Helper: 1-step incremental EAGLE-3 draft -> writes `e3_kv[pos]`, attends `e3_kv_start_valid..=pos`, writes `h_out`!
    #[allow(clippy::too_many_arguments)]
    let e3_step_single = |e3: &ResolvedCpuEagle3<'_>,
                          h_in: &[f32],
                          tok_id: u32,
                          pos: usize,
                          e3_k_cache: &mut [f32],
                          e3_v_cache: &mut [f32],
                          h_out: &mut [f32],
                          mtp_emb: &mut [f32],
                          mtp_cat: &mut [f32],
                          mtp_z: &mut [f32],
                          mtp_zn: &mut [f32],
                          mtp_gate: &mut [f32],
                          mtp_up: &mut [f32],
                          mtp_mlp_out: &mut [f32],
                          e3_q_raw: &mut [f32],
                          e3_q: &mut [f32],
                          e3_k_raw: &mut [f32],
                          e3_v_raw: &mut [f32],
                          e3_ao: &mut [f32]|
     -> Result<()> {
        gather_row_from_view(emb_view, tok_id as usize, d, embed_scale, mtp_emb)?;
        rms_norm_rows(h_in, Some(e3.h_nw), 1, d, eps, &mut mtp_cat[..d]);
        rms_norm_rows(mtp_emb, Some(e3.e_nw), 1, d, eps, &mut mtp_cat[d..]);
        e3.fusion_proj.gemm(backend, 1, mtp_cat, mtp_z)?;
        rms_norm_rows(mtp_z, Some(e3.attn_nw), 1, d, eps, mtp_zn);
        gemm_qkv_views(
            backend,
            &e3.q_proj,
            &e3.k_proj,
            &e3.v_proj,
            1,
            mtp_zn,
            e3_q_raw,
            e3_k_raw,
            e3_v_raw,
        )?;
        let hd = e3.head_dim;
        let nh = e3.num_heads;
        let kvh = e3.num_kv_heads;
        let kvs = kvh * hd;
        let c_row = &e3_cos[pos * hd..(pos + 1) * hd];
        let s_row = &e3_sin[pos * hd..(pos + 1) * hd];
        rms_norm_rows(&e3_q_raw[..nh * hd], Some(e3.q_nw), nh, hd, eps, &mut e3_q[..nh * hd]);
        apply_rope_1d_inplace(&mut e3_q[..nh * hd], 1, nh, hd, c_row, s_row);
        let kd = &mut e3_k_cache[pos * kvs..(pos + 1) * kvs];
        let vd = &mut e3_v_cache[pos * kvs..(pos + 1) * kvs];
        rms_norm_rows(&e3_k_raw[..kvs], Some(e3.k_nw), kvh, hd, eps, kd);
        apply_rope_1d_inplace(kd, 1, kvh, hd, c_row, s_row);
        rms_norm_rows(&e3_v_raw[..kvs], None, kvh, hd, eps, vd);

        // Causal GQA attention over `e3_kv_start_valid..=pos` (scale = 1.0, hd = 128 -> ultra fast!)
        let kv_g = nh / kvh;
        let k_len = pos + 1 - e3_kv_start_valid;
        let mut sc_stack = [0.0f32; 1024];
        for h in 0..nh {
            let kh = h / kv_g;
            let qv = &e3_q[h * hd..(h + 1) * hd];
            let oh = &mut e3_ao[h * hd..(h + 1) * hd];
            oh.fill(0.0);
            if k_len <= 1024 {
                let sc = &mut sc_stack[..k_len];
                for (idx, ki) in (e3_kv_start_valid..=pos).enumerate() {
                    let ko = (ki * kvh + kh) * hd;
                    sc[idx] = dot_f32_fast(qv, &e3_k_cache[ko..ko + hd]);
                }
                softmax_inplace(sc);
                for (idx, ki) in (e3_kv_start_valid..=pos).enumerate() {
                    let vo = (ki * kvh + kh) * hd;
                    axpy_f32_fast(sc[idx], &e3_v_cache[vo..vo + hd], oh);
                }
            } else {
                let mut sc = vec![0.0f32; k_len];
                for (idx, ki) in (e3_kv_start_valid..=pos).enumerate() {
                    let ko = (ki * kvh + kh) * hd;
                    sc[idx] = dot_f32_fast(qv, &e3_k_cache[ko..ko + hd]);
                }
                softmax_inplace(&mut sc);
                for (idx, ki) in (e3_kv_start_valid..=pos).enumerate() {
                    let vo = (ki * kvh + kh) * hd;
                    axpy_f32_fast(sc[idx], &e3_v_cache[vo..vo + hd], oh);
                }
            }
        }
        e3.o_proj.gemm(backend, 1, e3_ao, mtp_mlp_out)?;
        for i in 0..d {
            mtp_z[i] += mtp_mlp_out[i];
        }
        rms_norm_rows(mtp_z, Some(e3.mlp_nw), 1, d, eps, mtp_zn);
        gemm_dual_geglu_views(backend, &e3.gate_proj, &e3.up_proj, 1, mtp_zn, mtp_gate, mtp_up)?;
        e3.down_proj.gemm(backend, 1, mtp_gate, mtp_mlp_out)?;
        for i in 0..d {
            mtp_z[i] += mtp_mlp_out[i];
        }
        rms_norm_rows(mtp_z, Some(e3.fin_nw), 1, d, eps, h_out);
        Ok(())
    };

    // Prefill EAGLE-3 KV cache from prompt taps (0..P-2) & initialize `e3_root_h`!
    if let Some(ref e3) = eagle3 {
        let p_len = prompt_ids.len();
        fuse_e3_taps(e3, &e3_taps, p_len, &mut e3_cat3, &mut e3_fused)?;
        for p in 0..p_len.saturating_sub(1) {
            e3_write_kv_only(
                e3,
                &e3_fused[p * d..(p + 1) * d],
                prompt_ids[p + 1],
                ctx_tokens + p,
                &mut e3_k_cache,
                &mut e3_v_cache,
                &mut mtp_emb,
                &mut mtp_cat,
                &mut mtp_z,
                &mut mtp_zn,
                &mut e3_k_raw,
                &mut e3_v_raw,
            )?;
        }
        e3_root_h.copy_from_slice(&e3_fused[(p_len - 1) * d..p_len * d]);
    }

    let mut last_h = vec![0.0f32; d];
    last_h.copy_from_slice(&final_hidden[(prefill_ids.len() - 1) * d..prefill_ids.len() * d]);
    let init_top = lm_head_w.gemm_top2_ent(backend, 1, &last_h, &mut logits_buf)?;
    let (mut cur_tok, _cur_ent) = init_top[0];
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_decode = Instant::now();

    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens + 4);
    history.extend_from_slice(prompt_ids);
    let mut verify_steps = 0usize;
    let mut mtp_draft_accepted = 0usize;
    let is_stop = |t: u32| t == eos_id || t == eot_id;

    let mut step_toks = Vec::with_capacity(max_step_m);
    let mut drafts = Vec::with_capacity(max_step_m);
    let mut verify_ids = Vec::with_capacity(max_step_m);
    let mut verify_ents = Vec::with_capacity(max_step_m);
    let use_ngram = std::env::var("QUARTZ_NO_NGRAM").is_err();

    // 6. Ultra-fast zero-alloc decode loop (Baseline / V2 MTP / V3 EAGLE-3 Linear / V3 EAGLE-3 Deep Tree-8)!
    while generated.len() < max_tokens && !is_stop(cur_tok) {
        let step_loops = if high_effort { 2 } else { 1 };

        match (spec_mode, eagle3.as_ref()) {
            (CpuSpecMode::Eagle3Tree8, Some(e3)) => {
                // 6-Tree8: 5-call DFS EAGLE-3 drafting -> 8-node tree (Depth 0..4), 0 extra masks!
                let pos0 = cur_kv_len - 1;
                let draft_top2 = |h_vec: &[f32], logits_buf: &mut [f32]| -> Result<(u32, u32)> {
                    if let Some(sl) = shortlist_lm {
                        sl.top2_ids(backend, h_vec, logits_buf)
                    } else {
                        lm_head_w.gemm(backend, 1, h_vec, logits_buf)?;
                        let mut i1 = 0usize;
                        let mut i2 = 1usize;
                        let mut m1 = f32::NEG_INFINITY;
                        let mut m2 = f32::NEG_INFINITY;
                        for (i, &v) in logits_buf[..vocab].iter().enumerate() {
                            if v > m1 { m2 = m1; i2 = i1; m1 = v; i1 = i; }
                            else if v > m2 { m2 = v; i2 = i; }
                        }
                        Ok((i1 as u32, i2 as u32))
                    }
                };
                // Call 1: node 0 -> (n1, n2)
                e3_step_single(
                    e3, &e3_root_h, cur_tok, pos0, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_n0,
                    &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                    &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                )?;
                let (n1, n2) = draft_top2(&e3_h_n0, &mut logits_buf)?;
                // Call 2: node 2 (right branch first!) -> n5
                e3_step_single(
                    e3, &e3_h_n0, n2, pos0 + 1, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_tmp,
                    &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                    &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                )?;
                let (n5, _) = draft_top2(&e3_h_tmp, &mut logits_buf)?;
                // Call 3: node 1 (left branch overwrites slot pos0+1!) -> (n3, n4)
                e3_step_single(
                    e3, &e3_h_n0, n1, pos0 + 1, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_n1,
                    &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                    &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                )?;
                let (n3, n4) = draft_top2(&e3_h_n1, &mut logits_buf)?;
                // Call 4: node 3 -> n6
                e3_step_single(
                    e3, &e3_h_n1, n3, pos0 + 2, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_n3,
                    &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                    &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                )?;
                let (n6, _) = draft_top2(&e3_h_n3, &mut logits_buf)?;
                // Call 5: node 6 -> n7
                e3_step_single(
                    e3, &e3_h_n3, n6, pos0 + 3, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_tmp,
                    &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                    &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                )?;
                let (n7, _) = draft_top2(&e3_h_tmp, &mut logits_buf)?;

                let tree_toks = [cur_tok, n1, n2, n3, n4, n5, n6, n7];
                forward_step(
                    &tree_toks,
                    cur_kv_len,
                    step_loops,
                    true,
                    &mut k_cache,
                    &mut v_cache,
                    &mut final_hidden,
                    Some(&mut e3_taps),
                )?;
                verify_steps += 1;

                let step_tops = lm_head_w.gemm_top2_ent(backend, 8, &final_hidden, &mut logits_buf)?;
                fuse_e3_taps(e3, &e3_taps, 8, &mut e3_cat3, &mut e3_fused)?;

                // Greedy Deep Tree-8 walk
                let mut cur_node = 0usize;
                let mut n_acc = 0usize;
                let mut comp_nodes = [0usize; 4];
                let mut path_parents = [0usize; 4];
                let mut path_toks = [0u32; 5];
                path_toks[0] = cur_tok;
                let mut next_tok = step_tops[0].0;
                for _depth in 0..4 {
                    let pred = step_tops[cur_node].0;
                    let c0 = T8_CH0[cur_node];
                    let c1 = T8_CH1[cur_node];
                    if c0 >= 0 && tree_toks[c0 as usize] == pred {
                        path_parents[n_acc] = cur_node;
                        cur_node = c0 as usize;
                        comp_nodes[n_acc] = cur_node;
                        path_toks[1 + n_acc] = pred;
                        n_acc += 1;
                        next_tok = step_tops[cur_node].0;
                    } else if c1 >= 0 && tree_toks[c1 as usize] == pred {
                        path_parents[n_acc] = cur_node;
                        cur_node = c1 as usize;
                        comp_nodes[n_acc] = cur_node;
                        path_toks[1 + n_acc] = pred;
                        n_acc += 1;
                        next_tok = step_tops[cur_node].0;
                    } else {
                        next_tok = pred;
                        break;
                    }
                }
                mtp_draft_accepted += n_acc;

                // Compact unique backbone KV caches in-place: `cur_kv_len + src_node -> cur_kv_len + d + 1`
                if n_acc > 0 {
                    for li in 0..num_layers {
                        if let (Some(kc), Some(vc)) = (k_cache[li].as_mut(), v_cache[li].as_mut()) {
                            let stride = layers[li].kv_heads * layers[li].head_dim;
                            for j in 0..n_acc {
                                let src = comp_nodes[j];
                                let dst = j + 1;
                                if src != dst {
                                    let s0 = (cur_kv_len + src) * stride;
                                    let d0 = (cur_kv_len + dst) * stride;
                                    kc.copy_within(s0..s0 + stride, d0);
                                    vc.copy_within(s0..s0 + stride, d0);
                                }
                            }
                        }
                    }
                    // Refresh exact teacher-forced EAGLE-3 KV for accepted edges (zero drift!)
                    for j in 0..n_acc {
                        let par = path_parents[j];
                        e3_write_kv_only(
                            e3,
                            &e3_fused[par * d..(par + 1) * d],
                            path_toks[1 + j],
                            cur_kv_len + j,
                            &mut e3_k_cache,
                            &mut e3_v_cache,
                            &mut mtp_emb,
                            &mut mtp_cat,
                            &mut mtp_z,
                            &mut mtp_zn,
                            &mut e3_k_raw,
                            &mut e3_v_raw,
                        )?;
                    }
                }
                cur_kv_len += 1 + n_acc;
                for j in 0..=n_acc {
                    let tok = path_toks[j];
                    if is_stop(tok) || generated.len() >= max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                    history.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = next_tok;
                    e3_root_h.copy_from_slice(&e3_fused[cur_node * d..(cur_node + 1) * d]);
                    last_h.copy_from_slice(&final_hidden[cur_node * d..(cur_node + 1) * d]);
                }
            }
            (CpuSpecMode::Eagle3Linear(e3_k), Some(e3)) => {
                // 6-E3Linear: N-gram lookup or K-step recurrent EAGLE-3 linear chain!
                drafts.clear();
                history.push(cur_tok);
                let n_ng = if use_ngram {
                    lookup_ngram_draft(&history, e3_k, &mut drafts)
                } else {
                    0
                };
                history.pop();

                let pos0 = cur_kv_len - 1;
                if n_ng > 0 {
                    // Still write exact root KV at `pos0` so EAGLE-3 KV stays 100% teacher-forced!
                    e3_write_kv_only(
                        e3, &e3_root_h, cur_tok, pos0, &mut e3_k_cache, &mut e3_v_cache,
                        &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut e3_k_raw, &mut e3_v_raw,
                    )?;
                } else {
                    mtp_h_cur.copy_from_slice(&e3_root_h);
                    let mut tok_cur = cur_tok;
                    for s in 0..e3_k {
                        e3_step_single(
                            e3, &mtp_h_cur, tok_cur, pos0 + s, &mut e3_k_cache, &mut e3_v_cache, &mut e3_h_tmp,
                            &mut mtp_emb, &mut mtp_cat, &mut mtp_z, &mut mtp_zn, &mut mtp_gate, &mut mtp_up,
                            &mut mtp_mlp_out, &mut e3_q_raw, &mut e3_q, &mut e3_k_raw, &mut e3_v_raw, &mut e3_ao,
                        )?;
                        mtp_h_cur.copy_from_slice(&e3_h_tmp);
                        if let Some(sl) = shortlist_lm {
                            let (t1, _) = sl.top2_ids(backend, &mtp_h_cur, &mut logits_buf)?;
                            tok_cur = t1;
                        } else {
                            lm_head_w.gemm(backend, 1, &mtp_h_cur, &mut logits_buf)?;
                            let (d_tok, _, _) = parallel_argmax_softcap_row(&logits_buf[..vocab]);
                            tok_cur = d_tok;
                        }
                        drafts.push(tok_cur);
                    }
                }

                step_toks.clear();
                step_toks.push(cur_tok);
                step_toks.extend_from_slice(&drafts);
                let n_step = step_toks.len();

                forward_step(
                    &step_toks,
                    cur_kv_len,
                    step_loops,
                    false,
                    &mut k_cache,
                    &mut v_cache,
                    &mut final_hidden,
                    Some(&mut e3_taps),
                )?;
                verify_steps += 1;

                let step_tops = lm_head_w.gemm_top2_ent(backend, n_step, &final_hidden, &mut logits_buf)?;
                verify_ids.clear();
                for &(vid, _) in &step_tops {
                    verify_ids.push(vid);
                }
                let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids);
                mtp_draft_accepted += n_acc;

                fuse_e3_taps(e3, &e3_taps, (n_acc + 1).min(n_step), &mut e3_cat3, &mut e3_fused)?;
                for j in 0..n_acc {
                    e3_write_kv_only(
                        e3,
                        &e3_fused[j * d..(j + 1) * d],
                        accepted[1 + j],
                        cur_kv_len + j,
                        &mut e3_k_cache,
                        &mut e3_v_cache,
                        &mut mtp_emb,
                        &mut mtp_cat,
                        &mut mtp_z,
                        &mut mtp_zn,
                        &mut e3_k_raw,
                        &mut e3_v_raw,
                    )?;
                }
                cur_kv_len += 1 + n_acc;

                for &tok in &accepted[..accepted.len() - 1] {
                    if is_stop(tok) || generated.len() >= max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                    history.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = *accepted.last().unwrap();
                    let h_idx = n_acc.min(n_step - 1);
                    e3_root_h.copy_from_slice(&e3_fused[h_idx * d..(h_idx + 1) * d]);
                    last_h.copy_from_slice(&final_hidden[h_idx * d..(h_idx + 1) * d]);
                }
            }
            _ => {
                // Baseline or V2 MTP K-head path
                drafts.clear();
                if mtp_k > 0 {
                    history.push(cur_tok);
                    let n_ng = if use_ngram {
                        lookup_ngram_draft(&history, mtp_k, &mut drafts)
                    } else {
                        0
                    };
                    history.pop();

                    if n_ng == 0 {
                        mtp_h_cur.copy_from_slice(&last_h);
                        let mut tok_cur = cur_tok;
                        for head in &mtp_heads {
                            gather_row_from_view(emb_view, tok_cur as usize, d, embed_scale, &mut mtp_emb)?;
                            rms_norm_rows(&mtp_h_cur, Some(head.h_nw), 1, d, eps, &mut mtp_cat[..d]);
                            rms_norm_rows(&mtp_emb, Some(head.e_nw), 1, d, eps, &mut mtp_cat[d..]);
                            head.fusion_proj.gemm(backend, 1, &mtp_cat, &mut mtp_z)?;
                            rms_norm_rows(&mtp_z, Some(head.mlp_nw), 1, d, eps, &mut mtp_zn);
                            gemm_dual_geglu_views(backend, &head.gate_proj, &head.up_proj, 1, &mtp_zn, &mut mtp_gate, &mut mtp_up)?;
                            head.down_proj.gemm(backend, 1, &mtp_gate, &mut mtp_mlp_out)?;
                            for i in 0..d {
                                mtp_z[i] += mtp_mlp_out[i];
                            }
                            rms_norm_rows(&mtp_z, Some(head.fin_nw), 1, d, eps, &mut mtp_h_cur);
                            if let Some(sl) = shortlist_lm {
                                let vs = sl.vocab();
                                sl.gemm(backend, 1, &mtp_h_cur, &mut logits_buf[..vs])?;
                                let (short_idx, _, _) = parallel_argmax_softcap_row(&logits_buf[..vs]);
                                tok_cur = sl.ids[short_idx as usize];
                            } else {
                                lm_head_w.gemm(backend, 1, &mtp_h_cur, &mut logits_buf)?;
                                let (d_tok, _, _) = parallel_argmax_softcap_row(&logits_buf[..vocab]);
                                tok_cur = d_tok;
                            }
                            drafts.push(tok_cur);
                        }
                    }
                }

                step_toks.clear();
                step_toks.push(cur_tok);
                step_toks.extend_from_slice(&drafts);
                let n_step = step_toks.len();

                forward_step(
                    &step_toks,
                    cur_kv_len,
                    step_loops,
                    false,
                    &mut k_cache,
                    &mut v_cache,
                    &mut final_hidden,
                    None,
                )?;
                verify_steps += 1;

                let step_tops = lm_head_w.gemm_top2_ent(backend, n_step, &final_hidden, &mut logits_buf)?;

                if drafts.is_empty() {
                    cur_kv_len += 1;
                    generated.push(cur_tok);
                    history.push(cur_tok);
                    let (nxt_id, _nxt_ent) = step_tops[0];
                    cur_tok = nxt_id;
                    last_h.copy_from_slice(&final_hidden[..d]);
                } else {
                    verify_ids.clear();
                    verify_ents.clear();
                    for &(vid, vent) in &step_tops {
                        verify_ids.push(vid);
                        verify_ents.push(vent);
                    }
                    let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids);
                    mtp_draft_accepted += n_acc;
                    cur_kv_len += 1 + n_acc;

                    for &tok in &accepted[..accepted.len() - 1] {
                        if is_stop(tok) || generated.len() >= max_tokens {
                            cur_tok = eos_id;
                            break;
                        }
                        generated.push(tok);
                        history.push(tok);
                    }
                    if !is_stop(cur_tok) {
                        cur_tok = *accepted.last().unwrap();
                        let h_idx = n_acc.min(n_step - 1);
                        last_h.copy_from_slice(&final_hidden[h_idx * d..(h_idx + 1) * d]);
                    }
                }
            }
        }
    }

    let decode_sec = t_decode.elapsed().as_secs_f64().max(1e-6);
    let decode_tok_s = (generated.len().saturating_sub(1) as f64) / decode_sec;

    Ok(CpuChatBenchOut {
        token_ids: generated,
        verify_steps,
        mtp_draft_accepted,
        ttft_ms,
        decode_tok_s,
        captured_prefix_kv,
    })
}
