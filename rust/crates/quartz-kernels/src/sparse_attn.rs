//! Hyper-optimized Quartz-native sparse attention, lazy 25% p-RoPE, compressed block scoring,
//! and MTP kernels across AVX-512F/F16C, AVX2+FMA+F16C, NVIDIA CUDA NVRTC, and Apple Metal MSL.
//!
//! Specifically engineered for Gemma 4 E4B global layers (`head_dim = 512`, `p = 0.25`, 4:1 GQA),
//! where FlashAttention-2 fails on pre-Blackwell GPUs and `rotate_half` splits the 75% unrotated
//! content slice across `[64..256] U [320..512]` (or contiguous `[128..512]` when permuted at export).

use crate::{axpy_f32_fast, dot_f32_fast, pool};
use half::f16;

/// Compute `(half_dim, rope_angles)` for Gemma 4 proportional RoPE (`head_dim=512, p=0.25 -> (256, 64)`).
#[inline]
pub fn prope_split_dims(head_dim: usize, partial_rotary_factor: f32) -> (usize, usize) {
    let half = head_dim / 2;
    let rope_angles = ((partial_rotary_factor * head_dim as f32) / 2.0).floor() as usize;
    (half, rope_angles.min(half))
}

/// Extract the exact 75% unrotated semantic channels (`384` dims for `head_dim=512, p=0.25`)
/// from a single head vector `src` (`[head_dim]`) into `dst` (`[content_dim]`).
#[inline]
pub fn extract_unrotated_prope_vec(
    src: &[f32],
    head_dim: usize,
    partial_rotary_factor: f32,
    is_permuted: bool,
    dst: &mut [f32],
) {
    let (half, r) = prope_split_dims(head_dim, partial_rotary_factor);
    let content_dim = (half - r) * 2;
    debug_assert_eq!(dst.len(), content_dim);
    if is_permuted {
        let rot_dim = r * 2;
        dst.copy_from_slice(&src[rot_dim..rot_dim + content_dim]);
    } else {
        let seg = half - r;
        dst[..seg].copy_from_slice(&src[r..half]);
        dst[seg..].copy_from_slice(&src[half + r..head_dim]);
    }
}

/// Apply lazy 25% proportional RoPE IN-PLACE to a single head vector `v` (`[head_dim]`)
/// using precomputed `(cos, sin)` (`[head_dim]`), touching ONLY the 64 rotary pairs!
/// 4x fewer trig/multiply ops than full RoPE.
#[inline]
pub fn apply_lazy_prope_25_vec_inplace(
    v: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    head_dim: usize,
    partial_rotary_factor: f32,
    is_permuted: bool,
) {
    let (half, r) = prope_split_dims(head_dim, partial_rotary_factor);
    let hi_off = if is_permuted { r } else { half };

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && r >= 16 {
            unsafe {
                apply_lazy_prope_avx512(v.as_mut_ptr(), cos.as_ptr(), sin.as_ptr(), r, hi_off);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && r >= 8 {
            unsafe {
                apply_lazy_prope_avx2(v.as_mut_ptr(), cos.as_ptr(), sin.as_ptr(), r, hi_off);
            }
            return;
        }
    }

    for i in 0..r {
        let x1 = v[i];
        let x2 = v[hi_off + i];
        let c = cos[i];
        let s = sin[i];
        v[i] = x1 * c - x2 * s;
        v[hi_off + i] = x2 * c + x1 * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn apply_lazy_prope_avx512(v: *mut f32, cos: *const f32, sin: *const f32, r: usize, hi_off: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= r {
        unsafe {
            let x1 = _mm512_loadu_ps(v.add(i));
            let x2 = _mm512_loadu_ps(v.add(hi_off + i));
            let c = _mm512_loadu_ps(cos.add(i));
            let s = _mm512_loadu_ps(sin.add(i));
            let y1 = _mm512_fnmadd_ps(x2, s, _mm512_mul_ps(x1, c));
            let y2 = _mm512_fmadd_ps(x1, s, _mm512_mul_ps(x2, c));
            _mm512_storeu_ps(v.add(i), y1);
            _mm512_storeu_ps(v.add(hi_off + i), y2);
        }
        i += 16;
    }
    while i < r {
        unsafe {
            let x1 = *v.add(i);
            let x2 = *v.add(hi_off + i);
            let c = *cos.add(i);
            let s = *sin.add(i);
            *v.add(i) = x1 * c - x2 * s;
            *v.add(hi_off + i) = x2 * c + x1 * s;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_lazy_prope_avx2(v: *mut f32, cos: *const f32, sin: *const f32, r: usize, hi_off: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= r {
        unsafe {
            let x1 = _mm256_loadu_ps(v.add(i));
            let x2 = _mm256_loadu_ps(v.add(hi_off + i));
            let c = _mm256_loadu_ps(cos.add(i));
            let s = _mm256_loadu_ps(sin.add(i));
            let y1 = _mm256_fnmadd_ps(x2, s, _mm256_mul_ps(x1, c));
            let y2 = _mm256_fmadd_ps(x1, s, _mm256_mul_ps(x2, c));
            _mm256_storeu_ps(v.add(i), y1);
            _mm256_storeu_ps(v.add(hi_off + i), y2);
        }
        i += 8;
    }
    while i < r {
        unsafe {
            let x1 = *v.add(i);
            let x2 = *v.add(hi_off + i);
            let c = *cos.add(i);
            let s = *sin.add(i);
            *v.add(i) = x1 * c - x2 * s;
            *v.add(hi_off + i) = x2 * c + x1 * s;
        }
        i += 1;
    }
}

/// Fast SIMD FP32 x FP16 dot product (`sum(a[i] * f16(b[i]))`) for Hot-Tier compressed block scanning.
#[inline]
pub fn dot_f32_f16_fast(a: &[f32], b_f16: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_f16_avx512(a, b_f16) };
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f32_f16_avx2(a, b_f16) };
        }
    }
    let mut sum = 0.0f32;
    for (&av, &bv) in a.iter().zip(b_f16.iter()) {
        sum += av * f16::from_bits(bv).to_f32();
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_f16_avx512(a: &[f32], b_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b_f16.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        unsafe {
            let a0 = _mm512_loadu_ps(ap.add(i));
            let b0 = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i) as *const __m256i));
            acc0 = _mm512_fmadd_ps(a0, b0, acc0);

            let a1 = _mm512_loadu_ps(ap.add(i + 16));
            let b1 = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i + 16) as *const __m256i));
            acc1 = _mm512_fmadd_ps(a1, b1, acc1);
        }
        i += 32;
    }
    while i + 16 <= n {
        unsafe {
            let a0 = _mm512_loadu_ps(ap.add(i));
            let b0 = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i) as *const __m256i));
            acc0 = _mm512_fmadd_ps(a0, b0, acc0);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        sum += a[i] * f16::from_bits(b_f16[i]).to_f32();
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(a: &[f32], b_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b_f16.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);

            let a1 = _mm256_loadu_ps(ap.add(i + 8));
            let b1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i + 8) as *const __m128i));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        }
        i += 16;
    }
    let comb = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), comb) };
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        sum += a[i] * f16::from_bits(b_f16[i]).to_f32();
        i += 1;
    }
    sum
}

/// Hot-Tier Compressed p-RoPE Block Scorer (parallelized across blocks with AVX-512/AVX2 F16C):
/// Scores `q_content [n_heads, content_dim]` against `k_cmp_f16 [n_blocks, kv_heads, content_dim]`,
/// returning:
/// - `per_head_scores`: `[n_heads * n_blocks]`
/// - `top_k_blocks_per_kv`: `[kv_heads][top_k]` sorted block indices (always including `forced_recent` tail blocks)
pub fn score_compressed_blocks_gqa(
    q_content: &[f32],    // [n_heads, content_dim]
    k_cmp_f16: &[u16],    // [n_blocks, kv_heads, content_dim]
    n_heads: usize,
    kv_heads: usize,
    content_dim: usize,
    n_blocks: usize,
    content_scale: f32,
    top_k: usize,
    forced_recent: usize,
) -> (Vec<f32>, Vec<Vec<usize>>) {
    let kv_groups = n_heads / kv_heads;
    let mut scores = vec![0.0f32; n_heads * n_blocks];
    let scores_addr = scores.as_mut_ptr() as usize;

    let chunk = 64usize;
    let n_chunks = (n_blocks + chunk - 1) / chunk;
    if n_chunks > 1 {
        pool::parallel_for(n_chunks, |ci| {
            let b0 = ci * chunk;
            let b1 = (b0 + chunk).min(n_blocks);
            for b in b0..b1 {
                for h in 0..n_heads {
                    let kvh = h / kv_groups;
                    let qv = &q_content[h * content_dim..(h + 1) * content_dim];
                    let kb_off = (b * kv_heads + kvh) * content_dim;
                    let kv = &k_cmp_f16[kb_off..kb_off + content_dim];
                    let s = dot_f32_f16_fast(qv, kv) * content_scale;
                    unsafe {
                        *(scores_addr as *mut f32).add(h * n_blocks + b) = s;
                    }
                }
            }
        });
    } else {
        for b in 0..n_blocks {
            for h in 0..n_heads {
                let kvh = h / kv_groups;
                let qv = &q_content[h * content_dim..(h + 1) * content_dim];
                let kb_off = (b * kv_heads + kvh) * content_dim;
                let kv = &k_cmp_f16[kb_off..kb_off + content_dim];
                scores[h * n_blocks + b] = dot_f32_f16_fast(qv, kv) * content_scale;
            }
        }
    }

    let k_eff = top_k.min(n_blocks);
    let forced = forced_recent.min(k_eff);
    let mut top_per_kv = Vec::with_capacity(kv_heads);

    for kvh in 0..kv_heads {
        let mut agg: Vec<(usize, f32)> = Vec::with_capacity(n_blocks);
        let h0 = kvh * kv_groups;
        let inv_g = 1.0 / (kv_groups as f32);
        for b in 0..n_blocks {
            let mut s = 0.0f32;
            for g in 0..kv_groups {
                s += scores[(h0 + g) * n_blocks + b];
            }
            let val = if b >= n_blocks - forced { 1e9 } else { s * inv_g };
            agg.push((b, val));
        }
        if k_eff < n_blocks {
            agg.select_nth_unstable_by(k_eff, |a, b| b.1.total_cmp(&a.1));
            agg.truncate(k_eff);
        }
        let mut selected: Vec<usize> = agg.into_iter().map(|(bid, _)| bid).collect();
        selected.sort_unstable();
        top_per_kv.push(selected);
    }

    (scores, top_per_kv)
}

/// Online-softmax `head_dim = 512` block-sparse selected-branch attention for one query token `q_vec [head_dim]`
/// attending over gathered cold slabs `selected_slabs` (`&[(token_start, k_pre_rope_slice, v_slice, n_tok)]`),
/// applying **lazy 25% p-RoPE on-the-fly** to each key before dotting with `q_vec`!
///
/// Exact numerical stability via FlashAttention-style online max/sum rescaling, zero score buffer allocation.
pub fn block_sparse_attn_single_head_hd512(
    q_vec: &[f32],               // [head_dim] (post-norm, post-p-RoPE)
    selected_slabs: &[(&[f32], &[f32], usize, usize)], // (k_pre_rope, v, n_tok, tok_start_pos)
    kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    partial_rotary_factor: f32,
    is_permuted: bool,
    query_pos: usize,
    theta: f32,
    out: &mut [f32],             // [head_dim]
) {
    out.fill(0.0);
    let (half, r) = prope_split_dims(head_dim, partial_rotary_factor);
    let hi_off = if is_permuted { r } else { half };

    // Precompute 64 inverse frequencies once on stack (512 bytes!)
    let mut inv_freq = [0.0f32; 128];
    for i in 0..r.min(128) {
        let exp = (2 * i) as f64 / (head_dim as f64);
        inv_freq[i] = (1.0 / (theta as f64).powf(exp)) as f32;
    }

    let mut m_max = f32::NEG_INFINITY;
    let mut l_sum = 0.0f32;
    let mut k_rot_buf = vec![0.0f32; head_dim];

    for &(k_slab, v_slab, n_tok, tok_start) in selected_slabs {
        for t in 0..n_tok {
            let pos = tok_start + t;
            if pos > query_pos {
                continue;
            }
            let base = (t * kv_heads + kvh) * head_dim;
            k_rot_buf.copy_from_slice(&k_slab[base..base + head_dim]);

            // Fused lazy 25% p-RoPE on-the-fly (only 64 sin/cos pairs!)
            let pf = pos as f32;
            for i in 0..r {
                let ang = pf * inv_freq[i];
                let (s, c) = ang.sin_cos();
                let x1 = k_rot_buf[i];
                let x2 = k_rot_buf[hi_off + i];
                k_rot_buf[i] = x1 * c - x2 * s;
                k_rot_buf[hi_off + i] = x2 * c + x1 * s;
            }

            let score = dot_f32_fast(q_vec, &k_rot_buf);
            let m_new = m_max.max(score);
            let alpha = if m_max.is_finite() { (m_max - m_new).exp() } else { 0.0 };
            let beta = (score - m_new).exp();
            if alpha != 1.0 {
                for o in out.iter_mut() {
                    *o *= alpha;
                }
            }
            let v_vec = &v_slab[base..base + head_dim];
            axpy_f32_fast(beta, v_vec, out);
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
    }

    if l_sum > 0.0 {
        let inv_l = 1.0 / l_sum;
        for o in out.iter_mut() {
            *o *= inv_l;
        }
    }
}

/// Inline header-free NVIDIA CUDA C kernels for Quartz (`head_dim=512` block-sparse attention,
/// fused lazy 25% p-RoPE, FP16 compressed-block scoring, and MTP GeGLU fusion), JIT-compiled via NVRTC!
pub const QUARTZ_SPARSE_CUDA_NVRTC_SRC: &str = r#"
extern "C" {

// 1. Lazy 25% p-RoPE kernel: rotates ONLY `[0..r]` paired with `[hi_off..hi_off+r]` (64 pairs for E4B).
__global__ void quartz_lazy_prope_25_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int seq_len,
    int n_heads,
    int head_dim,
    int rope_angles,
    int hi_off
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * n_heads * rope_angles;
    if (idx >= total) return;
    int i = idx % rope_angles;
    int rem = idx / rope_angles;
    int h = rem % n_heads;
    int t = rem / n_heads;
    int base = (t * n_heads + h) * head_dim;
    float c = cos_t[t * head_dim + i];
    float s = sin_t[t * head_dim + i];
    float x1 = x[base + i];
    float x2 = x[base + hi_off + i];
    x[base + i]          = fmaf(-x2, s, x1 * c);
    x[base + hi_off + i] = fmaf( x1, s, x2 * c);
}

// 2. Hot-Tier Compressed p-RoPE Block Scorer:
// Grid: (n_blocks, n_heads), Block: 128 threads -> computes `dot(q_unrot[h], f16(k_cmp[b, kvh])) * scale`.
__global__ void quartz_score_compressed_384_f16_kernel(
    const float* __restrict__ q_unrot,          // [n_heads, content_dim]
    const unsigned short* __restrict__ k_cmp,   // [n_blocks, kv_heads, content_dim]
    float* __restrict__ scores_out,             // [n_heads, n_blocks]
    int n_blocks,
    int n_heads,
    int kv_heads,
    int content_dim,
    float scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= n_blocks || h >= n_heads) return;
    int kvh = h / (n_heads / kv_heads);
    const float* qv = q_unrot + h * content_dim;
    const unsigned short* kv = k_cmp + (b * kv_heads + kvh) * content_dim;

    float partial = 0.0f;
    for (int i = tid; i < content_dim; i += blockDim.x) {
        float kf;
        unsigned short hb = kv[i];
        asm("cvt.f32.f16 %0, %1;" : "=f"(kf) : "h"(hb));
        partial = fmaf(qv[i], kf, partial);
    }
    __shared__ float smem[128];
    smem[tid] = partial;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        scores_out[h * n_blocks + b] = smem[0] * scale;
    }
}

// 3. Custom `head_dim = 512` Block-Sparse Top-K Attention with Fused INT8 Cold-Slab Dequant + Lazy 25% p-RoPE!
// Works on EVERY NVIDIA GPU (including Ampere/Ada where FlashAttention-2 fails on head_dim=512, and Blackwell RTX 5090).
// Grid: (n_heads, seq_q), Block: 256 threads (each thread owns 2 register elements of head_dim=512).
__global__ void quartz_block_sparse_attn_hd512_kernel(
    const float* __restrict__ Q,            // [seq_q, n_heads, 512] (post-p-RoPE)
    const signed char* __restrict__ K_q8,   // [total_sel_tok, kv_heads, 512] (pre-RoPE INT8)
    const float* __restrict__ K_scales,     // [total_sel_tok, kv_heads]
    const signed char* __restrict__ V_q8,   // [total_sel_tok, kv_heads, 512] (INT8)
    const float* __restrict__ V_scales,     // [total_sel_tok, kv_heads]
    const int* __restrict__ tok_positions,  // [total_sel_tok] original stream positions
    float* __restrict__ O,                  // [seq_q, n_heads, 512]
    int seq_q,
    int total_sel_tok,
    int n_heads,
    int kv_heads,
    int q_pos_offset,
    float rope_theta,
    int is_permuted
) {
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> bijective pair (d0, d1) covering all 512 dims!
    if (h >= n_heads || qi >= seq_q) return;

    int d0 = (is_permuted && tid >= 64) ? (tid + 64) : tid;
    int d1 = (is_permuted && tid < 64) ? (tid + 64) : (tid + 256);

    int kvh = h / (n_heads / kv_heads);
    int q_pos = q_pos_offset + qi;
    const float* qv = Q + (qi * n_heads + h) * 512;
    float q0 = qv[d0];
    float q1 = qv[d1];

    float inv_f = (tid < 64) ? powf(rope_theta, -2.0f * (float)tid / 512.0f) : 0.0f;

    float o0 = 0.0f, o1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ float red[256];

    for (int t = 0; t < total_sel_tok; ++t) {
        int k_pos = tok_positions[t];
        if (k_pos > q_pos) continue;

        int kv_row = t * kv_heads + kvh;
        float ks = K_scales[kv_row];
        const signed char* k_ptr = K_q8 + kv_row * 512;
        float k0 = (float)k_ptr[d0] * ks;
        float k1 = (float)k_ptr[d1] * ks;

        // Fused lazy 25% p-RoPE on the 64 rotary pairs (`tid < 64`)!
        if (tid < 64) {
            float ang = (float)k_pos * inv_f;
            float s, c;
            __sincosf(ang, &s, &c);
            float rk0 = fmaf(-k1, s, k0 * c);
            float rk1 = fmaf( k0, s, k1 * c);
            k0 = rk0;
            k1 = rk1;
        }

        red[tid] = fmaf(q0, k0, q1 * k1);
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) red[tid] += red[tid + stride];
            __syncthreads();
        }
        float score = red[0];

        float m_new = fmaxf(m_max, score);
        float alpha = (m_max > -1e29f) ? __expf(m_max - m_new) : 0.0f;
        float beta  = __expf(score - m_new);

        float vs = V_scales[kv_row];
        const signed char* v_ptr = V_q8 + kv_row * 512;
        float v0 = (float)v_ptr[d0] * vs;
        float v1 = (float)v_ptr[d1] * vs;

        o0 = fmaf(beta, v0, o0 * alpha);
        o1 = fmaf(beta, v1, o1 * alpha);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* ov = O + (qi * n_heads + h) * 512;
    ov[d0] = o0 * inv_l;
    ov[d1] = o1 * inv_l;
}

// 4. Gemma 4 final logit softcapping (`x = cap * tanh(x / cap)`)
__global__ void quartz_softcap_tanh_f32_kernel(float* __restrict__ x, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

// 5. GPU-resident Argmax + Top-2 Margin over [rows, vocab] (returns 12 bytes/row instead of 1MB D2H!)
// Grid: (rows, 1, 1), Block: 256 threads.
__global__ void quartz_argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    float* __restrict__ out_max1,
    float* __restrict__ out_max2,
    int rows,
    int vocab
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    const float* row = logits + (size_t)r * vocab;
    float m1 = -1e30f;
    float m2 = -1e30f;
    int id1 = 0;

    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (v > m1) {
            m2 = m1;
            m1 = v;
            id1 = i;
        } else if (v > m2) {
            m2 = v;
        }
    }

    __shared__ float sm1[256];
    __shared__ float sm2[256];
    __shared__ int sid[256];
    sm1[tid] = m1;
    sm2[tid] = m2;
    sid[tid] = id1;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float a1 = sm1[tid], a2 = sm2[tid];
            int ia = sid[tid];
            float b1 = sm1[tid + stride], b2 = sm2[tid + stride];
            int ib = sid[tid + stride];
            if (b1 > a1) {
                sm1[tid] = b1;
                sid[tid] = ib;
                sm2[tid] = fmaxf(a1, b2);
            } else {
                sm2[tid] = fmaxf(a2, b1);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_ids[r] = sid[0];
        out_max1[r] = sm1[0];
        out_max2[r] = sm2[0];
    }
}

// 6. Fused Looped-Core per-channel per-token gate blend:
//    h_out[t, c] = h_prev[t, c] + beta_tanh * (has_gate ? sigmoid(gate_logits[t, c]) : 0.5f) * h_core[t, c]
__global__ void quartz_loop_gate_blend_f32_kernel(
    const float* __restrict__ h_prev,
    const float* __restrict__ h_core,
    const float* __restrict__ gate_logits,
    float* __restrict__ h_out,
    float beta_tanh,
    int has_gate,
    int seq_len,
    int d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * d;
    if (idx >= total) return;
    float g = has_gate ? (1.0f / (1.0f + expf(-gate_logits[idx]))) : 0.5f;
    h_out[idx] = fmaf(beta_tanh * g, h_core[idx], h_prev[idx]);
}

// 7. Extract 75% unrotated p-RoPE content slice from last query token [n_heads, head_dim] -> [n_heads, 384]
__global__ void quartz_extract_unrot_prope_f32_kernel(
    const float* __restrict__ q_last, // [n_heads, head_dim]
    float* __restrict__ q_unrot,      // [n_heads, content_dim]
    int n_heads,
    int head_dim,
    int rope_angles,
    int is_permuted
) {
    int half = head_dim >> 1;
    int half_u = half - rope_angles;
    int content_dim = half_u * 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads * content_dim;
    if (idx >= total) return;
    int c = idx % content_dim;
    int h = idx / content_dim;
    int src_c;
    if (is_permuted) {
        src_c = 2 * rope_angles + c;
    } else if (c < half_u) {
        src_c = rope_angles + c;
    } else {
        src_c = half + rope_angles + (c - half_u);
    }
    q_unrot[h * content_dim + c] = q_last[h * head_dim + src_c];
}

__device__ __forceinline__ float qtz_f16_bits_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ int qtz_dp4a(int a, int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ uint4 qtz_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ int4 qtz_ld_cs_i4(const int4* ptr) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float qtz_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

// Warp-level Q8_1 block quantization (32 threads -> 1 contiguous block of 32 int8s + float2(d, d*sum_q))
__device__ __forceinline__ void qtz_warp_quant_block32(
    float v,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int block_idx,
    int lane
) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out_q[(size_t)block_idx * 32 + lane] = (signed char)q;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    if (lane == 0) {
        out_ds[block_idx] = make_float2(d, d * (float)sum_q);
    }
}

// 8. Direct-Quant INT8 Warp-GEMV for M in 1..=4 (FP32 activation fallback)
__global__ void quartz_gemv_q8_m1to4_f32_kernel(
    const float* __restrict__ X,           // [M, K]
    const signed char* __restrict__ W_q8,  // [N, K]
    const float* __restrict__ scales,      // [N]
    float* __restrict__ Y,                 // [M, N]
    int M,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const signed char* wrow = W_q8 + (size_t)row * K;
    int n_vec = K >> 4;
    const int4* wv = (const int4*)wrow;

    for (int v = lane; v < n_vec; v += 32) {
        int4 packed = wv[v];
        int k0 = v << 4;
        const signed char* wb = (const signed char*)&packed;

        float4 x00 = *(const float4*)(X + k0);
        float4 x01 = *(const float4*)(X + k0 + 4);
        float4 x02 = *(const float4*)(X + k0 + 8);
        float4 x03 = *(const float4*)(X + k0 + 12);
        acc0 = fmaf((float)wb[0],  x00.x, acc0); acc0 = fmaf((float)wb[1],  x00.y, acc0);
        acc0 = fmaf((float)wb[2],  x00.z, acc0); acc0 = fmaf((float)wb[3],  x00.w, acc0);
        acc0 = fmaf((float)wb[4],  x01.x, acc0); acc0 = fmaf((float)wb[5],  x01.y, acc0);
        acc0 = fmaf((float)wb[6],  x01.z, acc0); acc0 = fmaf((float)wb[7],  x01.w, acc0);
        acc0 = fmaf((float)wb[8],  x02.x, acc0); acc0 = fmaf((float)wb[9],  x02.y, acc0);
        acc0 = fmaf((float)wb[10], x02.z, acc0); acc0 = fmaf((float)wb[11], x02.w, acc0);
        acc0 = fmaf((float)wb[12], x03.x, acc0); acc0 = fmaf((float)wb[13], x03.y, acc0);
        acc0 = fmaf((float)wb[14], x03.z, acc0); acc0 = fmaf((float)wb[15], x03.w, acc0);

        if (M > 1) {
            const float* X1 = X + K + k0;
            float4 a0 = *(const float4*)(X1);      float4 a1 = *(const float4*)(X1 + 4);
            float4 a2 = *(const float4*)(X1 + 8);  float4 a3 = *(const float4*)(X1 + 12);
            acc1 = fmaf((float)wb[0],  a0.x, acc1); acc1 = fmaf((float)wb[1],  a0.y, acc1);
            acc1 = fmaf((float)wb[2],  a0.z, acc1); acc1 = fmaf((float)wb[3],  a0.w, acc1);
            acc1 = fmaf((float)wb[4],  a1.x, acc1); acc1 = fmaf((float)wb[5],  a1.y, acc1);
            acc1 = fmaf((float)wb[6],  a1.z, acc1); acc1 = fmaf((float)wb[7],  a1.w, acc1);
            acc1 = fmaf((float)wb[8],  a2.x, acc1); acc1 = fmaf((float)wb[9],  a2.y, acc1);
            acc1 = fmaf((float)wb[10], a2.z, acc1); acc1 = fmaf((float)wb[11], a2.w, acc1);
            acc1 = fmaf((float)wb[12], a3.x, acc1); acc1 = fmaf((float)wb[13], a3.y, acc1);
            acc1 = fmaf((float)wb[14], a3.z, acc1); acc1 = fmaf((float)wb[15], a3.w, acc1);
        }
        if (M > 2) {
            const float* X2 = X + 2 * K + k0;
            float4 a0 = *(const float4*)(X2);      float4 a1 = *(const float4*)(X2 + 4);
            float4 a2 = *(const float4*)(X2 + 8);  float4 a3 = *(const float4*)(X2 + 12);
            acc2 = fmaf((float)wb[0],  a0.x, acc2); acc2 = fmaf((float)wb[1],  a0.y, acc2);
            acc2 = fmaf((float)wb[2],  a0.z, acc2); acc2 = fmaf((float)wb[3],  a0.w, acc2);
            acc2 = fmaf((float)wb[4],  a1.x, acc2); acc2 = fmaf((float)wb[5],  a1.y, acc2);
            acc2 = fmaf((float)wb[6],  a1.z, acc2); acc2 = fmaf((float)wb[7],  a1.w, acc2);
            acc2 = fmaf((float)wb[8],  a2.x, acc2); acc2 = fmaf((float)wb[9],  a2.y, acc2);
            acc2 = fmaf((float)wb[10], a2.z, acc2); acc2 = fmaf((float)wb[11], a2.w, acc2);
            acc2 = fmaf((float)wb[12], a3.x, acc2); acc2 = fmaf((float)wb[13], a3.y, acc2);
            acc2 = fmaf((float)wb[14], a3.z, acc2); acc2 = fmaf((float)wb[15], a3.w, acc2);
        }
        if (M > 3) {
            const float* X3 = X + 3 * K + k0;
            float4 a0 = *(const float4*)(X3);      float4 a1 = *(const float4*)(X3 + 4);
            float4 a2 = *(const float4*)(X3 + 8);  float4 a3 = *(const float4*)(X3 + 12);
            acc3 = fmaf((float)wb[0],  a0.x, acc3); acc3 = fmaf((float)wb[1],  a0.y, acc3);
            acc3 = fmaf((float)wb[2],  a0.z, acc3); acc3 = fmaf((float)wb[3],  a0.w, acc3);
            acc3 = fmaf((float)wb[4],  a1.x, acc3); acc3 = fmaf((float)wb[5],  a1.y, acc3);
            acc3 = fmaf((float)wb[6],  a1.z, acc3); acc3 = fmaf((float)wb[7],  a1.w, acc3);
            acc3 = fmaf((float)wb[8],  a2.x, acc3); acc3 = fmaf((float)wb[9],  a2.y, acc3);
            acc3 = fmaf((float)wb[10], a2.z, acc3); acc3 = fmaf((float)wb[11], a2.w, acc3);
            acc3 = fmaf((float)wb[12], a3.x, acc3); acc3 = fmaf((float)wb[13], a3.y, acc3);
            acc3 = fmaf((float)wb[14], a3.z, acc3); acc3 = fmaf((float)wb[15], a3.w, acc3);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
    }

    if (lane == 0) {
        float sc = scales[row];
        Y[row] = acc0 * sc;
        if (M > 1) Y[N + row] = acc1 * sc;
        if (M > 2) Y[2 * N + row] = acc2 * sc;
        if (M > 3) Y[3 * N + row] = acc3 * sc;
    }
}

// 9. Direct-Quant Coalesced Q4_0 Warp-GEMV (FP32 activation fallback, split-nibble layout: lo=0..15, hi=16..31)
__global__ void quartz_gemv_q4_0_m1to4_f32_kernel(
    const float* __restrict__ X,                // [M, K]
    const unsigned char* __restrict__ W_packed, // [N, K/2] split-nibble: lo=0..15, hi=16..31
    const unsigned short* __restrict__ W_scales,// [N, K/32] FP16 scales
    float* __restrict__ Y,                      // [M, N]
    int M,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    int nb = K >> 5;
    const uint4* wv = (const uint4*)(W_packed + (size_t)row * (K >> 1));
    const unsigned short* srow = W_scales + (size_t)row * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        uint4 pk = wv[b];
        float sc = qtz_f16_bits_to_f32(srow[b]);
        int k0 = b << 5;
        const unsigned int words[4] = {pk.x, pk.y, pk.z, pk.w};

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float4* x0v = (const float4*)(X + k0);
        const float4* x1v = (const float4*)(X + K + k0);
        const float4* x2v = (const float4*)(X + 2 * K + k0);
        const float4* x3v = (const float4*)(X + 3 * K + k0);

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            unsigned int w = words[wi];
            float lo0 = (float)((int)((w      ) & 0xFu) - 8);
            float lo1 = (float)((int)((w >>  8) & 0xFu) - 8);
            float lo2 = (float)((int)((w >> 16) & 0xFu) - 8);
            float lo3 = (float)((int)((w >> 24) & 0xFu) - 8);
            float hi0 = (float)((int)((w >>  4) & 0xFu) - 8);
            float hi1 = (float)((int)((w >> 12) & 0xFu) - 8);
            float hi2 = (float)((int)((w >> 20) & 0xFu) - 8);
            float hi3 = (float)((int)((w >> 28) & 0xFu) - 8);

            float4 a0 = x0v[wi];
            float4 a1 = x0v[wi + 4];
            s0 = fmaf(lo0, a0.x, fmaf(lo1, a0.y, fmaf(lo2, a0.z, fmaf(lo3, a0.w, s0))));
            s0 = fmaf(hi0, a1.x, fmaf(hi1, a1.y, fmaf(hi2, a1.z, fmaf(hi3, a1.w, s0))));

            if (M > 1) {
                float4 b0 = x1v[wi];
                float4 b1 = x1v[wi + 4];
                s1 = fmaf(lo0, b0.x, fmaf(lo1, b0.y, fmaf(lo2, b0.z, fmaf(lo3, b0.w, s1))));
                s1 = fmaf(hi0, b1.x, fmaf(hi1, b1.y, fmaf(hi2, b1.z, fmaf(hi3, b1.w, s1))));
            }
            if (M > 2) {
                float4 c0 = x2v[wi];
                float4 c1 = x2v[wi + 4];
                s2 = fmaf(lo0, c0.x, fmaf(lo1, c0.y, fmaf(lo2, c0.z, fmaf(lo3, c0.w, s2))));
                s2 = fmaf(hi0, c1.x, fmaf(hi1, c1.y, fmaf(hi2, c1.z, fmaf(hi3, c1.w, s2))));
            }
            if (M > 3) {
                float4 d0 = x3v[wi];
                float4 d1 = x3v[wi + 4];
                s3 = fmaf(lo0, d0.x, fmaf(lo1, d0.y, fmaf(lo2, d0.z, fmaf(lo3, d0.w, s3))));
                s3 = fmaf(hi0, d1.x, fmaf(hi1, d1.y, fmaf(hi2, d1.z, fmaf(hi3, d1.w, s3))));
            }
        }
        acc0 = fmaf(sc, s0, acc0);
        if (M > 1) acc1 = fmaf(sc, s1, acc1);
        if (M > 2) acc2 = fmaf(sc, s2, acc2);
        if (M > 3) acc3 = fmaf(sc, s3, acc3);
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
    }

    if (lane == 0) {
        Y[row] = acc0;
        if (M > 1) Y[N + row] = acc1;
        if (M > 2) Y[2 * N + row] = acc2;
        if (M > 3) Y[3 * N + row] = acc3;
    }
}

// =================================================================================================
// HYPER-OPTIMIZED RTX 5090 / BLACKWELL `__dp4a` + FUSED + CUDA-GRAPH KERNELS
// =================================================================================================

// 10. Standalone FP32 -> Q8_1 quantization (`Grid: ((total_blocks + 7) / 8), Block: 256`)
__global__ void quartz_quant_f32_to_q8_1_kernel(
    const float* __restrict__ X,
    signed char* __restrict__ X_q,
    float2* __restrict__ X_ds,
    int total_blocks
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 8 + warp_id;
    if (b >= total_blocks) return;
    float v = X[(size_t)b * 32 + lane];
    qtz_warp_quant_block32(v, X_q, X_ds, b, lane);
}

// 11. Fused RMSNorm + Q8_1 Quantization (`Grid: (rows), Block: 256`)
__global__ void quartz_rms_norm_quant_q8_1_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int rows,
    int dim,
    float eps,
    int has_w,
    int write_f32
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nb = dim >> 5;
    const float* xr = x + (size_t)row * dim;
    float* ofr = write_f32 ? (out_f32 + (size_t)row * dim) : (float*)0;
    signed char* oqr = out_q + (size_t)row * dim;
    float2* odsr = out_ds + (size_t)row * nb;

    float reg[16];
    float sq = 0.0f;
    int cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        float v = xr[b * 32 + lane];
        if (cnt < 16) reg[cnt] = v;
        sq = fmaf(v, v, sq);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = wred[0];

    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float v = (cnt < 16) ? reg[cnt] : xr[idx];
        float y = has_w ? (v * inv_rms * w[idx]) : (v * inv_rms);
        if (write_f32) ofr[idx] = y;
        qtz_warp_quant_block32(y, oqr, odsr, b, lane);
        cnt++;
    }
}

// 12. Fused Post-Norm + Residual Add + (Optional Pre-Norm) + Q8_1 Quantization (`Grid: (rows), Block: 256`)
//     Replaces 4 separate kernels (post_norm + res_add + pre_norm + quant) with ONE single launch!
__global__ void quartz_post_norm_res_pre_norm_quant_q8_1_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ proj,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int rows,
    int dim,
    float eps,
    int has_pre
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nb = dim >> 5;

    float* hr = hidden + (size_t)row * dim;
    const float* pr = proj + (size_t)row * dim;
    signed char* oqr = out_q + (size_t)row * dim;
    float2* odsr = out_ds + (size_t)row * nb;

    float p_reg[16];
    float h_reg[16];
    float sq1 = 0.0f;
    int cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        float pv = pr[b * 32 + lane];
        if (cnt < 16) p_reg[cnt] = pv;
        sq1 = fmaf(pv, pv, sq1);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_down_sync(0xFFFFFFFFu, sq1, off);
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq1;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms1 = wred[0];

    float sq2 = 0.0f;
    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float pv = (cnt < 16) ? p_reg[cnt] : pr[idx];
        float hv = fmaf(pv * inv_rms1, w_post[idx], hr[idx]);
        hr[idx] = hv;
        if (cnt < 16) h_reg[cnt] = hv;
        if (has_pre) {
            sq2 = fmaf(hv, hv, sq2);
        } else {
            qtz_warp_quant_block32(hv, oqr, odsr, b, lane);
        }
        cnt++;
    }

    if (has_pre) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq2 += __shfl_down_sync(0xFFFFFFFFu, sq2, off);
        if (lane == 0) wred[warp_id] = sq2;
        __syncthreads();
        if (warp_id == 0) {
            float s = (lane < 8) ? wred[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
        }
        __syncthreads();
        float inv_rms2 = wred[0];

        cnt = 0;
        for (int b = warp_id; b < nb; b += 8) {
            int idx = b * 32 + lane;
            float hv = (cnt < 16) ? h_reg[cnt] : hr[idx];
            float y = hv * inv_rms2 * w_pre[idx];
            qtz_warp_quant_block32(y, oqr, odsr, b, lane);
            cnt++;
        }
    }
}

// 13. Fused Post-PLE Norm + Residual Add + Layer Scalar (`Grid: (rows), Block: 256`)
__global__ void quartz_post_ple_norm_res_scale_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ proj,
    const float* __restrict__ w_post,
    float layer_scalar,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nb = dim >> 5;

    float* hr = hidden + (size_t)row * dim;
    const float* pr = proj + (size_t)row * dim;

    float p_reg[16];
    float sq = 0.0f;
    int cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        float pv = pr[b * 32 + lane];
        if (cnt < 16) p_reg[cnt] = pv;
        sq = fmaf(pv, pv, sq);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = wred[0];

    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float pv = (cnt < 16) ? p_reg[cnt] : pr[idx];
        float hv = fmaf(pv * inv_rms, w_post[idx], hr[idx]);
        hr[idx] = hv * layer_scalar;
        cnt++;
    }
}

// 14. Fused PLE Gate GeLU * ple_all + Q8_1 Quantize (`Grid: (seq_q), Block: 256`, ple_d == 256 or multiple of 32)
__global__ void quartz_ple_gate_mul_quant_q8_1_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ ple_all,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int seq_q,
    int num_layers,
    int layer_idx,
    int ple_d
) {
    int t = blockIdx.x;
    if (t >= seq_q) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = ple_d >> 5;
    const float* gr = gate + (size_t)t * ple_d;
    const float* pr = ple_all + ((size_t)t * num_layers + layer_idx) * ple_d;
    signed char* oqr = out_q + (size_t)t * ple_d;
    float2* odsr = out_ds + (size_t)t * nb;

    for (int b = warp_id; b < nb; b += 8) {
        int c = b * 32 + lane;
        float v = qtz_gelu_tanh(gr[c]) * pr[c];
        qtz_warp_quant_block32(v, oqr, odsr, b, lane);
    }
}

// 15. Fused PLE Init: scale(d^-0.5) + RMSNorm(ple_nw) + combine((x + tok_ple) * sqrt(0.5))
//     Grid: (seq_q * num_layers), Block: 256 (for ple_d <= 256; loops if >256)
__global__ void quartz_ple_init_scale_norm_combine_kernel(
    const float* __restrict__ proj_ple,
    const float* __restrict__ ple_nw,
    const float* __restrict__ tok_ple,
    float* __restrict__ ple_out,
    float inv_sqrt_d,
    int total_rows,
    int ple_d,
    float eps
) {
    int row = blockIdx.x;
    if (row >= total_rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    const float* pr = proj_ple + (size_t)row * ple_d;
    const float* tr = tok_ple + (size_t)row * ple_d;
    float* orow = ple_out + (size_t)row * ple_d;

    float sq = 0.0f;
    for (int c = tid; c < ple_d; c += 256) {
        float v = pr[c] * inv_sqrt_d;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)ple_d + eps);
    }
    __syncthreads();
    float inv_rms = wred[0];

    for (int c = tid; c < ple_d; c += 256) {
        float normed = (pr[c] * inv_sqrt_d) * inv_rms * ple_nw[c];
        orow[c] = (normed + tr[c]) * 0.7071067811865475f;
    }
}

// 16. GPU-Resident INT8 Embedding / PLE Row Gather (reads token_ids directly from VRAM for CUDA Graphs!)
__global__ void quartz_gather_i8_rows_f32_kernel(
    const int* __restrict__ token_ids,
    const signed char* __restrict__ W_i8,
    const float* __restrict__ scales,
    float* __restrict__ out_f32,
    float scale_mult,
    int seq_q,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_q * cols;
    if (idx >= total) return;
    int t = idx / cols;
    int c = idx - t * cols;
    int tok = token_ids[t];
    float sc = scales[tok] * scale_mult;
    out_f32[idx] = (float)W_i8[(size_t)tok * cols + c] * sc;
}

// 17. Dynamic Row Copy (copies `src[meta[meta_idx] * dim .. +dim]` -> `dst[0..dim]`)
__global__ void quartz_copy_row_dyn_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int* __restrict__ meta,
    int meta_idx,
    int dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int r = meta[meta_idx];
        dst[i] = src[(size_t)r * dim + i];
    }
}

// 18. Fused Q/K/V RMSNorm + RoPE + Direct KV-Cache Write (reads pos_offset from d_step_meta[0]!)
//     Replaces 7 operations (q_norm, q_rope, k_norm, k_rope, v_norm, d2d_k, d2d_v) with ONE launch!
//     Grid: (seq_q * (n_heads + (write_kv ? 2*kv_heads : 0))), Block: 256
__global__ void quartz_qk_norm_rope_kv_write_dyn_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    const float* __restrict__ cos_all,
    const float* __restrict__ sin_all,
    float* __restrict__ q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int* __restrict__ step_meta, // [0]=pos_offset, [1]=tot_kv
    int seq_q,
    int n_heads,
    int kv_heads,
    int head_dim,
    float eps,
    int write_kv
) {
    int bid = blockIdx.x;
    int q_blocks = seq_q * n_heads;
    int kv_blocks = write_kv ? (seq_q * kv_heads) : 0;
    if (bid >= q_blocks + 2 * kv_blocks) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int pos_offset = step_meta[0];

    const float* src_row;
    const float* nw;
    float* dst_row;
    int do_rope = 1;
    int t_idx;

    if (bid < q_blocks) {
        t_idx = bid / n_heads;
        src_row = q_raw + (size_t)bid * head_dim;
        nw = q_nw;
        dst_row = q_out + (size_t)bid * head_dim;
    } else if (bid < q_blocks + kv_blocks) {
        int kb = bid - q_blocks;
        t_idx = kb / kv_heads;
        int kvh = kb - t_idx * kv_heads;
        src_row = k_raw + (size_t)kb * head_dim;
        nw = k_nw;
        dst_row = k_cache + ((size_t)(pos_offset + t_idx) * kv_heads + kvh) * head_dim;
    } else {
        int vb = bid - q_blocks - kv_blocks;
        t_idx = vb / kv_heads;
        int kvh = vb - t_idx * kv_heads;
        src_row = v_raw + (size_t)vb * head_dim;
        nw = (const float*)0;
        dst_row = v_cache + ((size_t)(pos_offset + t_idx) * kv_heads + kvh) * head_dim;
        do_rope = 0;
    }

    __shared__ float smem[512];
    __shared__ float wred[8];

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        float v = src_row[d];
        smem[d] = v;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    float inv_rms = wred[0];

    if (do_rope) {
        int half = head_dim >> 1;
        size_t rope_off = (size_t)(pos_offset + t_idx) * head_dim;
        const float* c_row = cos_all + rope_off;
        const float* s_row = sin_all + rope_off;
        for (int i = tid; i < half; i += 256) {
            float x0 = smem[i] * inv_rms * nw[i];
            float x1 = smem[i + half] * inv_rms * nw[i + half];
            float c = c_row[i];
            float s = s_row[i];
            dst_row[i]        = fmaf(-x1, s, x0 * c);
            dst_row[i + half] = fmaf( x0, s, x1 * c);
        }
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            dst_row[d] = smem[d] * inv_rms;
        }
    }
}

// 19. Dynamic-Meta 8-Warp Flash-Decoding Causal GQA Attention + Fused Q8_1 Epilogue!
//     ZERO `__syncthreads()` inside the KV loop! Each of the 8 warps processes strided KV tokens
//     using 128-bit `float4` vectorized loads + warp-only shuffles, then merges ONCE in shared memory!
//     Grid: (seq_q, n_heads, 1), Block: 256
__global__ void quartz_causal_gqa_attn_dyn_quant_q8_1_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out_f32,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    const int* __restrict__ step_meta, // [0]=pos_offset, [1]=tot_kv
    int seq_q,
    int n_heads,
    int kv_heads,
    int head_dim,
    int sliding_window,
    int write_f32,
    int write_q8
) {
    int local_qi = blockIdx.x;
    int h = blockIdx.y;
    if (local_qi >= seq_q || h >= n_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_groups = n_heads / kv_heads;
    int kvh = h / kv_groups;

    int pos_offset = step_meta[0];
    int total_kv_len = step_meta[1];
    int global_qi = pos_offset + local_qi;
    int k_start = (sliding_window > 0 && global_qi >= sliding_window) ? (global_qi + 1 - sliding_window) : 0;
    int k_end = (global_qi < total_kv_len) ? global_qi : (total_kv_len - 1);

    const float4* q_v4 = (const float4*)(q + ((size_t)local_qi * n_heads + h) * head_dim);
    int n_v4 = head_dim >> 7; // 2 for hd=256, 4 for hd=512

    float4 q_reg[4];
    float4 acc[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        q_reg[u] = (u < n_v4) ? q_v4[u * 32 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    // ZERO `__syncthreads()` in the entire KV loop!
    for (int ki = k_start + warp_id; ki <= k_end; ki += 8) {
        size_t kv_off = ((size_t)ki * kv_heads + kvh) * head_dim;
        const float4* k_v4 = (const float4*)(k + kv_off);
        const float4* v_v4 = (const float4*)(v + kv_off);

        float pdot = 0.0f;
        for (int u = 0; u < n_v4; ++u) {
            float4 kv = k_v4[u * 32 + lane];
            pdot = fmaf(q_reg[u].x, kv.x, pdot);
            pdot = fmaf(q_reg[u].y, kv.y, pdot);
            pdot = fmaf(q_reg[u].z, kv.z, pdot);
            pdot = fmaf(q_reg[u].w, kv.w, pdot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            pdot += __shfl_xor_sync(0xFFFFFFFFu, pdot, off);
        }

        float m_new = fmaxf(m_w, pdot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float beta = __expf(pdot - m_new);
        l_w = fmaf(l_w, alpha, beta);

        for (int u = 0; u < n_v4; ++u) {
            float4 vv = v_v4[u * 32 + lane];
            acc[u].x = fmaf(beta, vv.x, acc[u].x * alpha);
            acc[u].y = fmaf(beta, vv.y, acc[u].y * alpha);
            acc[u].z = fmaf(beta, vv.z, acc[u].z * alpha);
            acc[u].w = fmaf(beta, vv.w, acc[u].w * alpha);
        }
        m_w = m_new;
    }

    __shared__ float smem_out[8][512];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];

    float4* s_w4 = (float4*)smem_out[warp_id];
    for (int u = 0; u < n_v4; ++u) {
        s_w4[u * 32 + lane] = acc[u];
    }
    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (smem_l[w] > 0.0f) m_max = fmaxf(m_max, smem_m[w]);
    }
    float w_sc[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float sc = (smem_l[w] > 0.0f) ? __expf(smem_m[w] - m_max) : 0.0f;
        w_sc[w] = sc;
        l_tot = fmaf(smem_l[w], sc, l_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    int n_u = (head_dim + 255) >> 8;
    size_t head_base_elem = ((size_t)local_qi * n_heads + h) * head_dim;
    int head_base_blk = (int)(head_base_elem >> 5);
    for (int u = 0; u < n_u; ++u) {
        int b_local = warp_id * n_u + u;
        int d = b_local * 32 + lane;
        float val = 0.0f;
        if (d < head_dim) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                val = fmaf(smem_out[w][d], w_sc[w], val);
            }
            val *= inv_l;
            if (write_f32) out_f32[head_base_elem + d] = val;
        }
        if (write_q8 && (b_local * 32 < head_dim)) {
            qtz_warp_quant_block32(val, out_q, out_ds, head_base_blk + b_local, lane);
        }
    }
}

// 20. Ultra-Fast Half-Warp `__dp4a` Q4_0 GEMV for M=1 (`Grid: (N+3)/4, Block: 64`)
//     16 threads/row -> ZERO idle lanes for K=1536, 2048, 2560, 4096, 6144, 10240, 12288, 20480!
__global__ void quartz_gemv_q4_0_dp4a_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float acc = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        const int4* xqv = (const int4*)X_q;

        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int4 xlo = xqv[b * 2];
            int4 xhi = xqv[b * 2 + 1];
            float2 ds = X_ds[b];

            int d = 0;
            d = qtz_dp4a((int)(pk.x & 0x0F0F0F0Fu), xlo.x, d);
            d = qtz_dp4a((int)(pk.y & 0x0F0F0F0Fu), xlo.y, d);
            d = qtz_dp4a((int)(pk.z & 0x0F0F0F0Fu), xlo.z, d);
            d = qtz_dp4a((int)(pk.w & 0x0F0F0F0Fu), xlo.w, d);
            d = qtz_dp4a((int)((pk.x >> 4) & 0x0F0F0F0Fu), xhi.x, d);
            d = qtz_dp4a((int)((pk.y >> 4) & 0x0F0F0F0Fu), xhi.y, d);
            d = qtz_dp4a((int)((pk.z >> 4) & 0x0F0F0F0Fu), xhi.z, d);
            d = qtz_dp4a((int)((pk.w >> 4) & 0x0F0F0F0Fu), xhi.w, d);

            acc = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc);
        }
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 16);

    if (lane == 0 && row < N) {
        Y[row] = acc;
    }
}

// 21. Half-Warp `__dp4a` Q4_0 GEMV for M in 1..=4 (`Grid: (N+3)/4, Block: 64`)
__global__ void quartz_gemv_q4_0_dp4a_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu);
            int w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu);
            int w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu);
            int w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu);
            int w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc0 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc1 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc2 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc3 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
    }

    if (lane == 0 && row < N) {
        Y[row] = acc0;
        if (M > 1) Y[(size_t)N + row] = acc1;
        if (M > 2) Y[(size_t)2 * N + row] = acc2;
        if (M > 3) Y[(size_t)3 * N + row] = acc3;
    }
}

// 22. Fused Gate + Up + GeGLU Q4_0 `__dp4a` GEMV (`Grid: (N+3)/4, Block: 64`)
//     Reads X_q/X_ds ONCE for both gate_proj & up_proj and fuses gelu_tanh(gate)*up!
__global__ void quartz_gemv_q4_0_dp4a_dual_geglu_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wg_pk,
    const unsigned short* __restrict__ Wg_sc,
    const unsigned char* __restrict__ Wu_pk,
    const unsigned short* __restrict__ Wu_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const uint4* wgv = (const uint4*)(Wg_pk + (size_t)row * (K >> 1));
        const unsigned short* sg = Wg_sc + (size_t)row * nb;
        const uint4* wuv = (const uint4*)(Wu_pk + (size_t)row * (K >> 1));
        const unsigned short* su = Wu_sc + (size_t)row * nb;
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            uint4 pkg = wgv[b];
            uint4 pku = wuv[b];
            float scg = qtz_f16_bits_to_f32(sg[b]);
            float scu = qtz_f16_bits_to_f32(su[b]);

            int wg0 = (int)(pkg.x & 0x0F0F0F0Fu), wg1 = (int)(pkg.y & 0x0F0F0F0Fu);
            int wg2 = (int)(pkg.z & 0x0F0F0F0Fu), wg3 = (int)(pkg.w & 0x0F0F0F0Fu);
            int wg4 = (int)((pkg.x >> 4) & 0x0F0F0F0Fu), wg5 = (int)((pkg.y >> 4) & 0x0F0F0F0Fu);
            int wg6 = (int)((pkg.z >> 4) & 0x0F0F0F0Fu), wg7 = (int)((pkg.w >> 4) & 0x0F0F0F0Fu);

            int wu0 = (int)(pku.x & 0x0F0F0F0Fu), wu1 = (int)(pku.y & 0x0F0F0F0Fu);
            int wu2 = (int)(pku.z & 0x0F0F0F0Fu), wu3 = (int)(pku.w & 0x0F0F0F0Fu);
            int wu4 = (int)((pku.x >> 4) & 0x0F0F0F0Fu), wu5 = (int)((pku.y >> 4) & 0x0F0F0F0Fu);
            int wu6 = (int)((pku.z >> 4) & 0x0F0F0F0Fu), wu7 = (int)((pku.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g0 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g0);
                u0 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g1 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g1);
                u1 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g2 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g2);
                u2 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g3 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g3);
                u3 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off, 16);
        u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off, 16);
        if (M > 1) {
            g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off, 16);
            u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off, 16);
        }
        if (M > 2) {
            g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off, 16);
            u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off, 16);
        }
        if (M > 3) {
            g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off, 16);
            u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off, 16);
        }
    }

    if (lane == 0 && row < N) {
        Y[row] = qtz_gelu_tanh(g0) * u0;
        if (M > 1) Y[(size_t)N + row] = qtz_gelu_tanh(g1) * u1;
        if (M > 2) Y[(size_t)2 * N + row] = qtz_gelu_tanh(g2) * u2;
        if (M > 3) Y[(size_t)3 * N + row] = qtz_gelu_tanh(g3) * u3;
    }
}

// 23. Fused Q+K+V Q4_0 `__dp4a` GEMV (`Grid: ((n_q+n_k+n_v)+3)/4, Block: 64`)
__global__ void quartz_gemv_q4_0_dp4a_qkv_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wq_pk, const unsigned short* __restrict__ Wq_sc,
    const unsigned char* __restrict__ Wk_pk, const unsigned short* __restrict__ Wk_sc,
    const unsigned char* __restrict__ Wv_pk, const unsigned short* __restrict__ Wv_sc,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M, int n_q, int n_k, int n_v, int K
) {
    int g_row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = n_q + n_k + n_v;

    const unsigned char* W_pk = (const unsigned char*)0;
    const unsigned short* W_sc = (const unsigned short*)0;
    float* Y = (float*)0;
    int row = 0, N = 0;
    if (g_row < n_q) {
        W_pk = Wq_pk; W_sc = Wq_sc; Y = Yq; row = g_row; N = n_q;
    } else if (g_row < n_q + n_k) {
        W_pk = Wk_pk; W_sc = Wk_sc; Y = Yk; row = g_row - n_q; N = n_k;
    } else if (g_row < total_n) {
        W_pk = Wv_pk; W_sc = Wv_sc; Y = Yv; row = g_row - n_q - n_k; N = n_v;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (g_row < total_n) {
        int nb = K >> 5;
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc0 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc1 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc2 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc3 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
    }

    if (lane == 0 && g_row < total_n) {
        Y[row] = acc0;
        if (M > 1) Y[(size_t)N + row] = acc1;
        if (M > 2) Y[(size_t)2 * N + row] = acc2;
        if (M > 3) Y[(size_t)3 * N + row] = acc3;
    }
}

// 24. Ultra-Fast Half-Warp `__dp4a` INT8 GEMV for M=1 (`Grid: (N+3)/4, Block: 64`)
__global__ void quartz_gemv_q8_dp4a_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float acc = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        const int4* xqv = (const int4*)X_q;

        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2];
            int4 whi = wv[b * 2 + 1];
            int4 xlo = xqv[b * 2];
            int4 xhi = xqv[b * 2 + 1];
            float dx = X_ds[b].x;

            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d);
            d = qtz_dp4a(wlo.y, xlo.y, d);
            d = qtz_dp4a(wlo.z, xlo.z, d);
            d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d);
            d = qtz_dp4a(whi.y, xhi.y, d);
            d = qtz_dp4a(whi.z, xhi.z, d);
            d = qtz_dp4a(whi.w, xhi.w, d);

            acc = fmaf(dx, (float)d, acc);
        }
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 16);

    if (lane == 0 && row < N) {
        Y[row] = acc * W_sc[row];
    }
}

// 25. Half-Warp `__dp4a` INT8 GEMV for M in 1..=4 (`Grid: (N+3)/4, Block: 64`)
__global__ void quartz_gemv_q8_dp4a_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2];
            int4 whi = wv[b * 2 + 1];

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc0 = fmaf(dx, (float)d, acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc1 = fmaf(dx, (float)d, acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc2 = fmaf(dx, (float)d, acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc3 = fmaf(dx, (float)d, acc3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
    }

    if (lane == 0 && row < N) {
        float sc = W_sc[row];
        Y[row] = acc0 * sc;
        if (M > 1) Y[(size_t)N + row] = acc1 * sc;
        if (M > 2) Y[(size_t)2 * N + row] = acc2 * sc;
        if (M > 3) Y[(size_t)3 * N + row] = acc3 * sc;
    }
}

// 26. Fused Gate + Up + GeGLU INT8 `__dp4a` GEMV (`Grid: (N+3)/4, Block: 64`)
__global__ void quartz_gemv_q8_dp4a_dual_geglu_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wg_q8, const float* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_q8, const float* __restrict__ Wu_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const int4* wgv = (const int4*)(Wg_q8 + (size_t)row * K);
        const int4* wuv = (const int4*)(Wu_q8 + (size_t)row * K);
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            int4 wglo = wgv[b * 2], wghi = wgv[b * 2 + 1];
            int4 wulo = wuv[b * 2], wuhi = wuv[b * 2 + 1];

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g0 = fmaf(dx, (float)dg, g0);
                u0 = fmaf(dx, (float)du, u0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g1 = fmaf(dx, (float)dg, g1);
                u1 = fmaf(dx, (float)du, u1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g2 = fmaf(dx, (float)dg, g2);
                u2 = fmaf(dx, (float)du, u2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g3 = fmaf(dx, (float)dg, g3);
                u3 = fmaf(dx, (float)du, u3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off, 16);
        u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off, 16);
        if (M > 1) {
            g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off, 16);
            u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off, 16);
        }
        if (M > 2) {
            g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off, 16);
            u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off, 16);
        }
        if (M > 3) {
            g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off, 16);
            u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off, 16);
        }
    }

    if (lane == 0 && row < N) {
        float scg = Wg_sc[row];
        float scu = Wu_sc[row];
        Y[row] = qtz_gelu_tanh(g0 * scg) * (u0 * scu);
        if (M > 1) Y[(size_t)N + row] = qtz_gelu_tanh(g1 * scg) * (u1 * scu);
        if (M > 2) Y[(size_t)2 * N + row] = qtz_gelu_tanh(g2 * scg) * (u2 * scu);
        if (M > 3) Y[(size_t)3 * N + row] = qtz_gelu_tanh(g3 * scg) * (u3 * scu);
    }
}

// 27. Fused Q+K+V INT8 `__dp4a` GEMV (`Grid: ((n_q+n_k+n_v)+3)/4, Block: 64`)
__global__ void quartz_gemv_q8_dp4a_qkv_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wq_q8, const float* __restrict__ Wq_sc,
    const signed char* __restrict__ Wk_q8, const float* __restrict__ Wk_sc,
    const signed char* __restrict__ Wv_q8, const float* __restrict__ Wv_sc,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M, int n_q, int n_k, int n_v, int K
) {
    int g_row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = n_q + n_k + n_v;

    const signed char* W_q8 = (const signed char*)0;
    const float* W_sc = (const float*)0;
    float* Y = (float*)0;
    int row = 0, N = 0;
    if (g_row < n_q) {
        W_q8 = Wq_q8; W_sc = Wq_sc; Y = Yq; row = g_row; N = n_q;
    } else if (g_row < n_q + n_k) {
        W_q8 = Wk_q8; W_sc = Wk_sc; Y = Yk; row = g_row - n_q; N = n_k;
    } else if (g_row < total_n) {
        W_q8 = Wv_q8; W_sc = Wv_sc; Y = Yv; row = g_row - n_q - n_k; N = n_v;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (g_row < total_n) {
        int nb = K >> 5;
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2];
            int4 whi = wv[b * 2 + 1];
            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc0 = fmaf(dx, (float)d, acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc1 = fmaf(dx, (float)d, acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc2 = fmaf(dx, (float)d, acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc3 = fmaf(dx, (float)d, acc3);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
    }

    if (lane == 0 && g_row < total_n) {
        float sc = W_sc[row];
        Y[row] = acc0 * sc;
        if (M > 1) Y[(size_t)N + row] = acc1 * sc;
        if (M > 2) Y[(size_t)2 * N + row] = acc2 * sc;
        if (M > 3) Y[(size_t)3 * N + row] = acc3 * sc;
    }
}

// 28. Two-Stage 256-CTA Parallel Argmax over [rows, vocab] (< 5 us on RTX 5090 vs 200 us for 1-CTA!)
//     Stage 1: Grid (256, rows, 1), Block 256 -> writes partial (val, idx) to [rows, 256]
__global__ void quartz_argmax_stage1_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int rows,
    int vocab
) {
    int c = blockIdx.x; // 0..255
    int r = blockIdx.y; // 0..rows-1
    int tid = threadIdx.x;
    if (r >= rows) return;

    const float* row = logits + (size_t)r * vocab;
    int chunk = (vocab + 255) >> 8;
    int start = c * chunk;
    int end = start + chunk;
    if (end > vocab) end = vocab;

    float best_v = -1e30f;
    int best_i = start;
    for (int i = start + tid; i < end; i += 256) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            part_vals[r * 256 + c] = v;
            part_ids[r * 256 + c] = idx;
        }
    }
}

//     Stage 2: Grid (rows, 1, 1), Block 256 -> writes final argmax to out_ids[out_offset + r]
__global__ void quartz_argmax_stage2_f32_kernel(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    int* __restrict__ out_ids,
    int out_offset,
    int rows
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    float best_v = part_vals[r * 256 + tid];
    int best_i = part_ids[r * 256 + tid];

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_ids[out_offset + r] = idx;
        }
    }
}

// 29. Fused MTP Concat RMSNorm + Q8_1 Quantization (`Grid: (2), Block: 256`)
//     CTA 0 norms `d_h` with `h_nw` -> writes Q8_1 to `[0..d]`;
//     CTA 1 gathers token `tok_ids[tok_slot]` from `embed_i8` & norms with `e_nw` -> writes Q8_1 to `[d..2*d]`!
__global__ void quartz_mtp_cat_norm_quant_q8_1_kernel(
    const float* __restrict__ d_h,
    const int* __restrict__ tok_ids,
    int tok_slot,
    const signed char* __restrict__ emb_i8,
    const float* __restrict__ emb_scales,
    float embed_scale,
    const float* __restrict__ h_nw,
    const float* __restrict__ e_nw,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int dim,
    float eps
) {
    int half_id = blockIdx.x; // 0 = h, 1 = e
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nb = dim >> 5;

    float reg[16];
    float sq = 0.0f;
    int tok = (half_id == 1) ? tok_ids[tok_slot] : 0;
    float e_sc = (half_id == 1) ? (emb_scales[tok] * embed_scale) : 0.0f;
    const signed char* erow = (half_id == 1) ? (emb_i8 + (size_t)tok * dim) : (const signed char*)0;
    const float* nw = (half_id == 0) ? h_nw : e_nw;

    int cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float v = (half_id == 0) ? d_h[idx] : ((float)erow[idx] * e_sc);
        if (cnt < 16) reg[cnt] = v;
        sq = fmaf(v, v, sq);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = wred[0];

    signed char* oq = out_q + (size_t)half_id * dim;
    float2* ods = out_ds + (size_t)half_id * nb;
    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float v = (cnt < 16) ? reg[cnt] : ((half_id == 0) ? d_h[idx] : ((float)erow[idx] * e_sc));
        float y = v * inv_rms * nw[idx];
        qtz_warp_quant_block32(y, oq, ods, b, lane);
        cnt++;
    }
}

// 30. Pure-NVRTC Half-Warp FP16 GEMV for M in 1..=4 (100% deterministic & CUDA-Graph-capturable!)
//     Used for FP16 weights like `per_layer_model_projection.weight` and `loop_gate.weight`
//     so ZERO cuBLAS calls happen during CUDA Graph capture or decode!
//     Grid: ((N + 3) / 4, 1, 1), Block: 64 (4 rows/CTA, 16 threads/row)
__global__ void quartz_gemv_f16_m1to4_kernel(
    const float* __restrict__ X,
    const unsigned short* __restrict__ W_f16,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (row < N) {
        int n_vec = K >> 3; // 8 fp16s per 128-bit uint4 load
        const uint4* wv = (const uint4*)(W_f16 + (size_t)row * K);
        for (int v = lane; v < n_vec; v += 16) {
            uint4 pk = wv[v];
            float w0 = qtz_f16_bits_to_f32((unsigned short)(pk.x & 0xFFFFu));
            float w1 = qtz_f16_bits_to_f32((unsigned short)(pk.x >> 16));
            float w2 = qtz_f16_bits_to_f32((unsigned short)(pk.y & 0xFFFFu));
            float w3 = qtz_f16_bits_to_f32((unsigned short)(pk.y >> 16));
            float w4 = qtz_f16_bits_to_f32((unsigned short)(pk.z & 0xFFFFu));
            float w5 = qtz_f16_bits_to_f32((unsigned short)(pk.z >> 16));
            float w6 = qtz_f16_bits_to_f32((unsigned short)(pk.w & 0xFFFFu));
            float w7 = qtz_f16_bits_to_f32((unsigned short)(pk.w >> 16));

            int k0 = v << 3;
            {
                float4 a0 = *(const float4*)(X + k0);
                float4 a1 = *(const float4*)(X + k0 + 4);
                acc0 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w, acc0))));
                acc0 = fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc0))));
            }
            if (M > 1) {
                const float* X1 = X + K + k0;
                float4 a0 = *(const float4*)(X1);
                float4 a1 = *(const float4*)(X1 + 4);
                acc1 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w, acc1))));
                acc1 = fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc1))));
            }
            if (M > 2) {
                const float* X2 = X + 2 * K + k0;
                float4 a0 = *(const float4*)(X2);
                float4 a1 = *(const float4*)(X2 + 4);
                acc2 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w, acc2))));
                acc2 = fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc2))));
            }
            if (M > 3) {
                const float* X3 = X + 3 * K + k0;
                float4 a0 = *(const float4*)(X3);
                float4 a1 = *(const float4*)(X3 + 4);
                acc3 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w, acc3))));
                acc3 = fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc3))));
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
    }

    if (lane == 0 && row < N) {
        Y[row] = acc0;
        if (M > 1) Y[(size_t)N + row] = acc1;
        if (M > 2) Y[(size_t)2 * N + row] = acc2;
        if (M > 3) Y[(size_t)3 * N + row] = acc3;
    }
}

// 31. Mega-Fused Gate + Up + GeGLU + Q8_1 Quantize for Q4_0 (`32 rows/CTA`, `8 threads/row`, `Block: 256`)
//     Eliminates `quant_f32_to_q8_1` AND `d_gate` global memory traffic completely!
__global__ void quartz_gemv_q4_0_dp4a_dual_geglu_quant_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wg_pk,
    const unsigned short* __restrict__ Wg_sc,
    const unsigned char* __restrict__ Wu_pk,
    const unsigned short* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int N,
    int K
) {
    int local_r = threadIdx.x >> 3; // 0..31 (32 rows per CTA = 1 exact Q8_1 block!)
    int lane8 = threadIdx.x & 7;    // 0..7
    int row = blockIdx.x * 32 + local_r;
    float g = 0.0f, u = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const uint4* wgv = (const uint4*)(Wg_pk + (size_t)row * (K >> 1));
        const unsigned short* sg = Wg_sc + (size_t)row * nb;
        const uint4* wuv = (const uint4*)(Wu_pk + (size_t)row * (K >> 1));
        const unsigned short* su = Wu_sc + (size_t)row * nb;
        const int4* xqv = (const int4*)X_q;

        for (int b = lane8; b < nb; b += 8) {
            uint4 pkg = qtz_ld_cs_u4(&wgv[b]);
            uint4 pku = qtz_ld_cs_u4(&wuv[b]);
            float scg = qtz_f16_bits_to_f32(sg[b]);
            float scu = qtz_f16_bits_to_f32(su[b]);
            int4 xlo = xqv[b * 2];
            int4 xhi = xqv[b * 2 + 1];
            float2 ds = X_ds[b];

            int dg = 0, du = 0;
            dg = qtz_dp4a((int)(pkg.x & 0x0F0F0F0Fu), xlo.x, dg);
            dg = qtz_dp4a((int)(pkg.y & 0x0F0F0F0Fu), xlo.y, dg);
            dg = qtz_dp4a((int)(pkg.z & 0x0F0F0F0Fu), xlo.z, dg);
            dg = qtz_dp4a((int)(pkg.w & 0x0F0F0F0Fu), xlo.w, dg);
            dg = qtz_dp4a((int)((pkg.x >> 4) & 0x0F0F0F0Fu), xhi.x, dg);
            dg = qtz_dp4a((int)((pkg.y >> 4) & 0x0F0F0F0Fu), xhi.y, dg);
            dg = qtz_dp4a((int)((pkg.z >> 4) & 0x0F0F0F0Fu), xhi.z, dg);
            dg = qtz_dp4a((int)((pkg.w >> 4) & 0x0F0F0F0Fu), xhi.w, dg);

            du = qtz_dp4a((int)(pku.x & 0x0F0F0F0Fu), xlo.x, du);
            du = qtz_dp4a((int)(pku.y & 0x0F0F0F0Fu), xlo.y, du);
            du = qtz_dp4a((int)(pku.z & 0x0F0F0F0Fu), xlo.z, du);
            du = qtz_dp4a((int)(pku.w & 0x0F0F0F0Fu), xlo.w, du);
            du = qtz_dp4a((int)((pku.x >> 4) & 0x0F0F0F0Fu), xhi.x, du);
            du = qtz_dp4a((int)((pku.y >> 4) & 0x0F0F0F0Fu), xhi.y, du);
            du = qtz_dp4a((int)((pku.z >> 4) & 0x0F0F0F0Fu), xhi.z, du);
            du = qtz_dp4a((int)((pku.w >> 4) & 0x0F0F0F0Fu), xhi.w, du);

            g = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g);
            u = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u);
        }
    }

    g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8);
    u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8);
    g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
    u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8);
    g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
    u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8);

    __shared__ float s_out[32];
    if (lane8 == 0) {
        s_out[local_r] = (row < N) ? (qtz_gelu_tanh(g) * u) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        qtz_warp_quant_block32(s_out[threadIdx.x], out_q, out_ds, blockIdx.x, threadIdx.x);
    }
}

__global__ void quartz_gemv_q4_0_dp4a_dual_geglu_quant_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wg_pk,
    const unsigned short* __restrict__ Wg_sc,
    const unsigned char* __restrict__ Wu_pk,
    const unsigned short* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M,
    int N,
    int K
) {
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 32 + local_r;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const uint4* wgv = (const uint4*)(Wg_pk + (size_t)row * (K >> 1));
        const unsigned short* sg = Wg_sc + (size_t)row * nb;
        const uint4* wuv = (const uint4*)(Wu_pk + (size_t)row * (K >> 1));
        const unsigned short* su = Wu_sc + (size_t)row * nb;
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane8; b < nb; b += 8) {
            uint4 pkg = qtz_ld_cs_u4(&wgv[b]);
            uint4 pku = qtz_ld_cs_u4(&wuv[b]);
            float scg = qtz_f16_bits_to_f32(sg[b]);
            float scu = qtz_f16_bits_to_f32(su[b]);
            int wg0 = (int)(pkg.x & 0x0F0F0F0Fu), wg1 = (int)(pkg.y & 0x0F0F0F0Fu);
            int wg2 = (int)(pkg.z & 0x0F0F0F0Fu), wg3 = (int)(pkg.w & 0x0F0F0F0Fu);
            int wg4 = (int)((pkg.x >> 4) & 0x0F0F0F0Fu), wg5 = (int)((pkg.y >> 4) & 0x0F0F0F0Fu);
            int wg6 = (int)((pkg.z >> 4) & 0x0F0F0F0Fu), wg7 = (int)((pkg.w >> 4) & 0x0F0F0F0Fu);
            int wu0 = (int)(pku.x & 0x0F0F0F0Fu), wu1 = (int)(pku.y & 0x0F0F0F0Fu);
            int wu2 = (int)(pku.z & 0x0F0F0F0Fu), wu3 = (int)(pku.w & 0x0F0F0F0Fu);
            int wu4 = (int)((pku.x >> 4) & 0x0F0F0F0Fu), wu5 = (int)((pku.y >> 4) & 0x0F0F0F0Fu);
            int wu6 = (int)((pku.z >> 4) & 0x0F0F0F0Fu), wu7 = (int)((pku.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g0 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g0);
                u0 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g1 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g1);
                u1 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g2 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g2);
                u2 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int dg = 0, du = 0;
                dg = qtz_dp4a(wg0, xlo.x, dg); dg = qtz_dp4a(wg1, xlo.y, dg);
                dg = qtz_dp4a(wg2, xlo.z, dg); dg = qtz_dp4a(wg3, xlo.w, dg);
                dg = qtz_dp4a(wg4, xhi.x, dg); dg = qtz_dp4a(wg5, xhi.y, dg);
                dg = qtz_dp4a(wg6, xhi.z, dg); dg = qtz_dp4a(wg7, xhi.w, dg);
                du = qtz_dp4a(wu0, xlo.x, du); du = qtz_dp4a(wu1, xlo.y, du);
                du = qtz_dp4a(wu2, xlo.z, du); du = qtz_dp4a(wu3, xlo.w, du);
                du = qtz_dp4a(wu4, xhi.x, du); du = qtz_dp4a(wu5, xhi.y, du);
                du = qtz_dp4a(wu6, xhi.z, du); du = qtz_dp4a(wu7, xhi.w, du);
                g3 = fmaf(scg, fmaf((float)dg, ds.x, -8.0f * ds.y), g3);
                u3 = fmaf(scu, fmaf((float)du, ds.x, -8.0f * ds.y), u3);
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off, 8); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off, 8);
        if (M > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off, 8); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off, 8); }
        if (M > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off, 8); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off, 8); }
        if (M > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off, 8); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off, 8); }
    }

    __shared__ float s_out[4][32];
    if (lane8 == 0) {
        s_out[0][local_r] = (row < N) ? (qtz_gelu_tanh(g0) * u0) : 0.0f;
        if (M > 1) s_out[1][local_r] = (row < N) ? (qtz_gelu_tanh(g1) * u1) : 0.0f;
        if (M > 2) s_out[2][local_r] = (row < N) ? (qtz_gelu_tanh(g2) * u2) : 0.0f;
        if (M > 3) s_out[3][local_r] = (row < N) ? (qtz_gelu_tanh(g3) * u3) : 0.0f;
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    if (warp_id < M) {
        int nb_n = N >> 5;
        qtz_warp_quant_block32(s_out[warp_id][lane32], out_q, out_ds, warp_id * nb_n + blockIdx.x, lane32);
    }
}

// 32. Mega-Fused Gate + Up + GeGLU + Q8_1 Quantize for INT8 (`32 rows/CTA`, `8 threads/row`, `Block: 256`)
__global__ void quartz_gemv_q8_dp4a_dual_geglu_quant_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wg_q8, const float* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_q8, const float* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int N,
    int K
) {
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 32 + local_r;
    float g = 0.0f, u = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const int4* wgv = (const int4*)(Wg_q8 + (size_t)row * K);
        const int4* wuv = (const int4*)(Wu_q8 + (size_t)row * K);
        const int4* xqv = (const int4*)X_q;

        for (int b = lane8; b < nb; b += 8) {
            int4 wglo = qtz_ld_cs_i4(&wgv[b * 2]), wghi = qtz_ld_cs_i4(&wgv[b * 2 + 1]);
            int4 wulo = qtz_ld_cs_i4(&wuv[b * 2]), wuhi = qtz_ld_cs_i4(&wuv[b * 2 + 1]);
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
            float dx = X_ds[b].x;
            int dg = 0, du = 0;
            dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
            dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
            dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
            dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
            du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
            du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
            du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
            du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
            g = fmaf(dx, (float)dg, g);
            u = fmaf(dx, (float)du, u);
        }
    }

    g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8); u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8);
    g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8); u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8);
    g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8); u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8);

    __shared__ float s_out[32];
    if (lane8 == 0) {
        s_out[local_r] = (row < N) ? (qtz_gelu_tanh(g * Wg_sc[row]) * (u * Wu_sc[row])) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        qtz_warp_quant_block32(s_out[threadIdx.x], out_q, out_ds, blockIdx.x, threadIdx.x);
    }
}

__global__ void quartz_gemv_q8_dp4a_dual_geglu_quant_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wg_q8, const float* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_q8, const float* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int N, int K
) {
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 32 + local_r;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (row < N) {
        int nb = K >> 5;
        const int4* wgv = (const int4*)(Wg_q8 + (size_t)row * K);
        const int4* wuv = (const int4*)(Wu_q8 + (size_t)row * K);
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane8; b < nb; b += 8) {
            int4 wglo = qtz_ld_cs_i4(&wgv[b * 2]), wghi = qtz_ld_cs_i4(&wgv[b * 2 + 1]);
            int4 wulo = qtz_ld_cs_i4(&wuv[b * 2]), wuhi = qtz_ld_cs_i4(&wuv[b * 2 + 1]);
            {
                int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g0 = fmaf(dx, (float)dg, g0); u0 = fmaf(dx, (float)du, u0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g1 = fmaf(dx, (float)dg, g1); u1 = fmaf(dx, (float)du, u1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g2 = fmaf(dx, (float)dg, g2); u2 = fmaf(dx, (float)du, u2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
                int dg = 0, du = 0;
                dg = qtz_dp4a(wglo.x, xlo.x, dg); dg = qtz_dp4a(wglo.y, xlo.y, dg);
                dg = qtz_dp4a(wglo.z, xlo.z, dg); dg = qtz_dp4a(wglo.w, xlo.w, dg);
                dg = qtz_dp4a(wghi.x, xhi.x, dg); dg = qtz_dp4a(wghi.y, xhi.y, dg);
                dg = qtz_dp4a(wghi.z, xhi.z, dg); dg = qtz_dp4a(wghi.w, xhi.w, dg);
                du = qtz_dp4a(wulo.x, xlo.x, du); du = qtz_dp4a(wulo.y, xlo.y, du);
                du = qtz_dp4a(wulo.z, xlo.z, du); du = qtz_dp4a(wulo.w, xlo.w, du);
                du = qtz_dp4a(wuhi.x, xhi.x, du); du = qtz_dp4a(wuhi.y, xhi.y, du);
                du = qtz_dp4a(wuhi.z, xhi.z, du); du = qtz_dp4a(wuhi.w, xhi.w, du);
                g3 = fmaf(dx, (float)dg, g3); u3 = fmaf(dx, (float)du, u3);
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off, 8); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off, 8);
        if (M > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off, 8); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off, 8); }
        if (M > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off, 8); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off, 8); }
        if (M > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off, 8); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off, 8); }
    }

    __shared__ float s_out[4][32];
    if (lane8 == 0) {
        float scg = (row < N) ? Wg_sc[row] : 0.0f;
        float scu = (row < N) ? Wu_sc[row] : 0.0f;
        s_out[0][local_r] = (row < N) ? (qtz_gelu_tanh(g0 * scg) * (u0 * scu)) : 0.0f;
        if (M > 1) s_out[1][local_r] = (row < N) ? (qtz_gelu_tanh(g1 * scg) * (u1 * scu)) : 0.0f;
        if (M > 2) s_out[2][local_r] = (row < N) ? (qtz_gelu_tanh(g2 * scg) * (u2 * scu)) : 0.0f;
        if (M > 3) s_out[3][local_r] = (row < N) ? (qtz_gelu_tanh(g3 * scg) * (u3 * scu)) : 0.0f;
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    if (warp_id < M) {
        int nb_n = N >> 5;
        qtz_warp_quant_block32(s_out[warp_id][lane32], out_q, out_ds, warp_id * nb_n + blockIdx.x, lane32);
    }
}

// 33. Mega-Fused PLE Gate GEMV + GeLU*ple_all + Q8_1 Quantize (Q4_0 & INT8, `32 rows/CTA`, `Block: 256`)
//     Eliminates `ple_gate_mul_quant_q8_1` AND `d_ple_gate` completely (35-42 fewer launches)!
__global__ void quartz_ple_gate_dp4a_mul_quant_q4_0_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ ple_all,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int ple_d, int K, int num_layers, int layer_idx
) {
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 32 + local_r;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (row < ple_d) {
        int nb = K >> 5;
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane8; b < nb; b += 8) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                a0 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), a0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                a1 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), a1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                a2 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), a2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                a3 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), a3);
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off, 8);
        if (M > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off, 8);
        if (M > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off, 8);
        if (M > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off, 8);
    }

    __shared__ float s_out[4][32];
    if (lane8 == 0) {
        size_t p_stride = (size_t)num_layers * ple_d;
        size_t l_off = (size_t)layer_idx * ple_d + row;
        s_out[0][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a0) * ple_all[l_off]) : 0.0f;
        if (M > 1) s_out[1][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a1) * ple_all[p_stride + l_off]) : 0.0f;
        if (M > 2) s_out[2][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a2) * ple_all[2 * p_stride + l_off]) : 0.0f;
        if (M > 3) s_out[3][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a3) * ple_all[3 * p_stride + l_off]) : 0.0f;
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    if (warp_id < M) {
        int nb_p = ple_d >> 5;
        qtz_warp_quant_block32(s_out[warp_id][lane32], out_q, out_ds, warp_id * nb_p + blockIdx.x, lane32);
    }
}

__global__ void quartz_ple_gate_dp4a_mul_quant_q8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    const float* __restrict__ ple_all,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int ple_d, int K, int num_layers, int layer_idx
) {
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 32 + local_r;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (row < ple_d) {
        int nb = K >> 5;
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        const int4* xqv0 = (const int4*)X_q;
        const int4* xqv1 = (const int4*)(X_q + K);
        const int4* xqv2 = (const int4*)(X_q + 2 * K);
        const int4* xqv3 = (const int4*)(X_q + 3 * K);

        for (int b = lane8; b < nb; b += 8) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            {
                int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                a0 = fmaf(dx, (float)d, a0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                a1 = fmaf(dx, (float)d, a1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                a2 = fmaf(dx, (float)d, a2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                a3 = fmaf(dx, (float)d, a3);
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off, 8);
        if (M > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off, 8);
        if (M > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off, 8);
        if (M > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off, 8);
    }

    __shared__ float s_out[4][32];
    if (lane8 == 0) {
        float sc = (row < ple_d) ? W_sc[row] : 0.0f;
        size_t p_stride = (size_t)num_layers * ple_d;
        size_t l_off = (size_t)layer_idx * ple_d + row;
        s_out[0][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a0 * sc) * ple_all[l_off]) : 0.0f;
        if (M > 1) s_out[1][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a1 * sc) * ple_all[p_stride + l_off]) : 0.0f;
        if (M > 2) s_out[2][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a2 * sc) * ple_all[2 * p_stride + l_off]) : 0.0f;
        if (M > 3) s_out[3][local_r] = (row < ple_d) ? (qtz_gelu_tanh(a3 * sc) * ple_all[3 * p_stride + l_off]) : 0.0f;
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    if (warp_id < M) {
        int nb_p = ple_d >> 5;
        qtz_warp_quant_block32(s_out[warp_id][lane32], out_q, out_ds, warp_id * nb_p + blockIdx.x, lane32);
    }
}

// 34. Mega-Fused Post-PLE Norm + Residual + Layer Scalar + NEXT Layer Input-Norm (or Final Norm) + Q8_1 Quant!
//     Eliminates 35/42 `rms_norm_quant_q8_1` launches per token!
__global__ void quartz_post_ple_res_scale_next_norm_quant_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ proj,
    const float* __restrict__ w_post,
    float layer_scalar,
    const float* __restrict__ w_next_in,
    float* __restrict__ out_f32,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int rows,
    int dim,
    float eps,
    int write_f32
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nb = dim >> 5;

    float* hr = hidden + (size_t)row * dim;
    const float* pr = proj + (size_t)row * dim;
    float* ofr = write_f32 ? (out_f32 + (size_t)row * dim) : (float*)0;
    signed char* oqr = out_q + (size_t)row * dim;
    float2* odsr = out_ds + (size_t)row * nb;

    float p_reg[16];
    float h_reg[16];
    float sq1 = 0.0f;
    int cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        float pv = pr[b * 32 + lane];
        if (cnt < 16) p_reg[cnt] = pv;
        sq1 = fmaf(pv, pv, sq1);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_down_sync(0xFFFFFFFFu, sq1, off);
    __shared__ float wred[8];
    if (lane == 0) wred[warp_id] = sq1;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms1 = wred[0];

    float sq2 = 0.0f;
    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float pv = (cnt < 16) ? p_reg[cnt] : pr[idx];
        float hv = fmaf(pv * inv_rms1, w_post[idx], hr[idx]) * layer_scalar;
        hr[idx] = hv;
        if (cnt < 16) h_reg[cnt] = hv;
        sq2 = fmaf(hv, hv, sq2);
        cnt++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq2 += __shfl_down_sync(0xFFFFFFFFu, sq2, off);
    if (lane == 0) wred[warp_id] = sq2;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms2 = wred[0];

    cnt = 0;
    for (int b = warp_id; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float hv = (cnt < 16) ? h_reg[cnt] : hr[idx];
        float y = hv * inv_rms2 * w_next_in[idx];
        if (write_f32) ofr[idx] = y;
        qtz_warp_quant_block32(y, oqr, odsr, b, lane);
        cnt++;
    }
}

// 35. Mega-Fused Q/K/V Norm + RoPE + KV-Write + 8-Warp Flash-Decoding GQA + Q8_1 Epilogue!
//     ZERO `__syncthreads()` inside the KV loop! 100% bit-identical to `qk_norm_rope_kv_write` +
//     `causal_gqa_attn_dyn_quant_q8_1` (even matching the exact warp assignment of `pos_offset`!).
__global__ void quartz_causal_gqa_fused_qkv_norm_rope_quant_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    const float* __restrict__ cos_all,
    const float* __restrict__ sin_all,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    const int* __restrict__ step_meta, // [0]=pos_offset, [1]=tot_kv
    int seq_q,
    int n_heads,
    int kv_heads,
    int head_dim,
    int sliding_window,
    float eps,
    int fuse_kv_m1
) {
    int local_qi = blockIdx.x;
    int h = blockIdx.y;
    if (local_qi >= seq_q || h >= n_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_groups = n_heads / kv_heads;
    int kvh = h / kv_groups;

    int pos_offset = step_meta[0];
    int total_kv_len = step_meta[1];
    int global_qi = pos_offset + local_qi;
    int k_start = (sliding_window > 0 && global_qi >= sliding_window) ? (global_qi + 1 - sliding_window) : 0;
    int k_end = (global_qi < total_kv_len) ? global_qi : (total_kv_len - 1);
    int half = head_dim >> 1;
    int n_v4 = head_dim >> 7; // 2 for hd=256, 4 for hd=512

    __shared__ float smem_out[8][512];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float wred[8];

    // 1. Q RMSNorm + RoPE in smem_out[0]
    const float* qr_vec = q_raw + ((size_t)local_qi * n_heads + h) * head_dim;
    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        float v = qr_vec[d];
        smem_out[0][d] = v;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) wred[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    float inv_rms_q = wred[0];

    size_t rope_off = (size_t)global_qi * head_dim;
    const float* c_row = cos_all + rope_off;
    const float* s_row = sin_all + rope_off;
    for (int i = tid; i < half; i += 256) {
        float x0 = smem_out[0][i] * inv_rms_q * q_nw[i];
        float x1 = smem_out[0][i + half] * inv_rms_q * q_nw[i + half];
        float c = c_row[i];
        float s = s_row[i];
        smem_out[0][i]        = fmaf(-x1, s, x0 * c);
        smem_out[0][i + half] = fmaf( x0, s, x1 * c);
    }
    __syncthreads();

    const float4* sq4 = (const float4*)smem_out[0];
    float4 q_reg[4];
    float4 acc[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        q_reg[u] = (u < n_v4) ? sq4[u * 32 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 2. If fuse_kv_m1 (seq_q == 1 on non-reused layer): compute K_norm+RoPE & V_norm with FUSED reduction!
    //    (Only 2 `__syncthreads()` instead of 5!)
    float4 k_self[4];
    float4 v_self[4];
    int self_warp = (pos_offset - k_start) & 7;
    if (fuse_kv_m1) {
        int is_writer = (h % kv_groups == 0);
        const float* kr_vec = k_raw + (size_t)kvh * head_dim;
        const float* vr_vec = v_raw + (size_t)kvh * head_dim;
        float sqk = 0.0f;
        float sqv = 0.0f;
        for (int d = tid; d < head_dim; d += 256) {
            float vk = kr_vec[d];
            float vv = vr_vec[d];
            smem_out[1][d] = vk;
            smem_out[2][d] = vv;
            sqk = fmaf(vk, vk, sqk);
            sqv = fmaf(vv, vv, sqv);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sqk += __shfl_down_sync(0xFFFFFFFFu, sqk, off);
            sqv += __shfl_down_sync(0xFFFFFFFFu, sqv, off);
        }
        __shared__ float wred_v[8];
        if (lane == 0) {
            wred[warp_id] = sqk;
            wred_v[warp_id] = sqv;
        }
        __syncthreads();
        if (warp_id == 0) {
            float sk = (lane < 8) ? wred[lane] : 0.0f;
            float sv = (lane < 8) ? wred_v[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sk += __shfl_down_sync(0xFFFFFFFFu, sk, off);
                sv += __shfl_down_sync(0xFFFFFFFFu, sv, off);
            }
            if (lane == 0) {
                wred[0] = rsqrtf(sk / (float)head_dim + eps);
                wred_v[0] = rsqrtf(sv / (float)head_dim + eps);
            }
        }
        __syncthreads();
        float inv_rms_k = wred[0];
        float inv_rms_v = wred_v[0];
        float* kc_dst = k_cache + ((size_t)pos_offset * kv_heads + kvh) * head_dim;
        float* vc_dst = v_cache + ((size_t)pos_offset * kv_heads + kvh) * head_dim;
        for (int i = tid; i < half; i += 256) {
            float x0 = smem_out[1][i] * inv_rms_k * k_nw[i];
            float x1 = smem_out[1][i + half] * inv_rms_k * k_nw[i + half];
            float c = c_row[i];
            float s = s_row[i];
            float r0 = fmaf(-x1, s, x0 * c);
            float r1 = fmaf( x0, s, x1 * c);
            smem_out[1][i] = r0;
            smem_out[1][i + half] = r1;
            if (is_writer) {
                kc_dst[i] = r0;
                kc_dst[i + half] = r1;
            }
        }
        for (int d = tid; d < head_dim; d += 256) {
            float vn = smem_out[2][d] * inv_rms_v;
            smem_out[2][d] = vn;
            if (is_writer) vc_dst[d] = vn;
        }
        __syncthreads();
        if (warp_id == self_warp) {
            const float4* sk4 = (const float4*)smem_out[1];
            const float4* sv4 = (const float4*)smem_out[2];
            for (int u = 0; u < n_v4; ++u) {
                k_self[u] = sk4[u * 32 + lane];
                v_self[u] = sv4[u * 32 + lane];
            }
        }
        __syncthreads();
    }

    // 3. 8-Warp Parallel Flash-Decoding Loop — ZERO `__syncthreads()`!
    float m_w = -1e30f;
    float l_w = 0.0f;
    int cache_end = fuse_kv_m1 ? (pos_offset - 1) : k_end;

    for (int ki = k_start + warp_id; ki <= cache_end; ki += 8) {
        size_t kv_off = ((size_t)ki * kv_heads + kvh) * head_dim;
        const float4* k_v4 = (const float4*)(k_cache + kv_off);
        const float4* v_v4 = (const float4*)(v_cache + kv_off);

        float pdot = 0.0f;
        for (int u = 0; u < n_v4; ++u) {
            float4 kv = k_v4[u * 32 + lane];
            pdot = fmaf(q_reg[u].x, kv.x, pdot);
            pdot = fmaf(q_reg[u].y, kv.y, pdot);
            pdot = fmaf(q_reg[u].z, kv.z, pdot);
            pdot = fmaf(q_reg[u].w, kv.w, pdot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            pdot += __shfl_xor_sync(0xFFFFFFFFu, pdot, off);
        }

        float m_new = fmaxf(m_w, pdot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float beta = __expf(pdot - m_new);
        l_w = fmaf(l_w, alpha, beta);

        for (int u = 0; u < n_v4; ++u) {
            float4 vv = v_v4[u * 32 + lane];
            acc[u].x = fmaf(beta, vv.x, acc[u].x * alpha);
            acc[u].y = fmaf(beta, vv.y, acc[u].y * alpha);
            acc[u].z = fmaf(beta, vv.z, acc[u].z * alpha);
            acc[u].w = fmaf(beta, vv.w, acc[u].w * alpha);
        }
        m_w = m_new;
    }

    if (fuse_kv_m1 && warp_id == self_warp) {
        float pdot = 0.0f;
        for (int u = 0; u < n_v4; ++u) {
            pdot = fmaf(q_reg[u].x, k_self[u].x, pdot);
            pdot = fmaf(q_reg[u].y, k_self[u].y, pdot);
            pdot = fmaf(q_reg[u].z, k_self[u].z, pdot);
            pdot = fmaf(q_reg[u].w, k_self[u].w, pdot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            pdot += __shfl_xor_sync(0xFFFFFFFFu, pdot, off);
        }
        float m_new = fmaxf(m_w, pdot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float beta = __expf(pdot - m_new);
        l_w = fmaf(l_w, alpha, beta);
        for (int u = 0; u < n_v4; ++u) {
            acc[u].x = fmaf(beta, v_self[u].x, acc[u].x * alpha);
            acc[u].y = fmaf(beta, v_self[u].y, acc[u].y * alpha);
            acc[u].z = fmaf(beta, v_self[u].z, acc[u].z * alpha);
            acc[u].w = fmaf(beta, v_self[u].w, acc[u].w * alpha);
        }
        m_w = m_new;
    }

    // 4. Single-barrier 8-warp Flash-Decoding combine + Q8_1 epilogue!
    float4* s_w4 = (float4*)smem_out[warp_id];
    for (int u = 0; u < n_v4; ++u) {
        s_w4[u * 32 + lane] = acc[u];
    }
    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (smem_l[w] > 0.0f) m_max = fmaxf(m_max, smem_m[w]);
    }
    float w_sc[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float sc = (smem_l[w] > 0.0f) ? __expf(smem_m[w] - m_max) : 0.0f;
        w_sc[w] = sc;
        l_tot = fmaf(smem_l[w], sc, l_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    int n_u = (head_dim + 255) >> 8;
    size_t head_base_elem = ((size_t)local_qi * n_heads + h) * head_dim;
    int head_base_blk = (int)(head_base_elem >> 5);
    for (int u = 0; u < n_u; ++u) {
        int b_local = warp_id * n_u + u;
        int d = b_local * 32 + lane;
        float val = 0.0f;
        if (d < head_dim) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                val = fmaf(smem_out[w][d], w_sc[w], val);
            }
            val *= inv_l;
        }
        if (b_local * 32 < head_dim) {
            qtz_warp_quant_block32(val, out_q, out_ds, head_base_blk + b_local, lane);
        }
    }
}

// 36. Stage-2 Argmax with Optional Auto-Increment of `step_meta` on GPU (ZERO H2D per baseline token!)
__global__ void quartz_argmax_stage2_auto_inc_kernel(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    int* __restrict__ out_ids,
    int* __restrict__ step_meta, // if non-null: increments [0]+=1 and [1]+=1 on row 0!
    int out_offset,
    int rows
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    float best_v = part_vals[r * 256 + tid];
    int best_i = part_ids[r * 256 + tid];

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_ids[out_offset + r] = idx;
            if (r == 0 && step_meta != (int*)0) {
                step_meta[0] += 1;
                step_meta[1] += 1;
            }
        }
    }
}

// 36b. Stage-2 Argmax with Shortlist Vocab Remapping (`short_idx -> shortlist_ids[short_idx]`) on GPU!
__global__ void quartz_argmax_stage2_shortlist_kernel(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    const unsigned int* __restrict__ shortlist_ids,
    int* __restrict__ out_ids,
    int out_offset,
    int rows
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    float best_v = part_vals[r * 256 + tid];
    int best_i = part_ids[r * 256 + tid];

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_ids[out_offset + r] = (shortlist_ids != (const unsigned int*)0) ? (int)shortlist_ids[idx] : idx;
        }
    }
}

// 36c. Fused `lm_head + Local Argmax` (Q4_0 `__dp4a`, ZERO GDDR7 logits write/read, 100% deterministic M=1..4!)
//      Grid: 256 CTAs, Block: 512 threads (32 half-warps/CTA -> 24 warps/SM on RTX 5090!).
//      Outputs `part_vals[M, 256]` and `part_ids[M, 256]` directly for 1-CTA Stage-2 reduction!
__global__ void quartz_lm_head_argmax_q4_0_dp4a_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int M,
    int N,
    int K,
    int use_cs
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;     // 0..31
    int lane = tid & 15;   // 0..15
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    int bi0 = 0x7fffffff, bi1 = 0x7fffffff, bi2 = 0x7fffffff, bi3 = 0x7fffffff;

    const int4* xqv0 = (const int4*)X_q;
    const int4* xqv1 = xqv0 + nb * 2;
    const int4* xqv2 = xqv0 + nb * 4;
    const int4* xqv3 = xqv0 + nb * 6;

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* wsc = W_sc + (size_t)row * nb;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int b = lane; b < nb; b += 16) {
            uint4 pk = use_cs ? qtz_ld_cs_u4(&wv[b]) : wv[b];
            float sc = qtz_f16_bits_to_f32(wsc[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);

            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc0 = fmaf(sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc1 = fmaf(sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc2 = fmaf(sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc3 = fmaf(sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc3);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
            if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
            if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
            if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
        }
        if (lane == 0) {
            if (acc0 > bv0 || (acc0 == bv0 && row < bi0)) { bv0 = acc0; bi0 = row; }
            if (M > 1 && (acc1 > bv1 || (acc1 == bv1 && row < bi1))) { bv1 = acc1; bi1 = row; }
            if (M > 2 && (acc2 > bv2 || (acc2 == bv2 && row < bi2))) { bv2 = acc2; bi2 = row; }
            if (M > 3 && (acc3 > bv3 || (acc3 == bv3 && row < bi3))) { bv3 = acc3; bi3 = row; }
        }
    }

    __shared__ float sv[4][32];
    __shared__ int si[4][32];
    if (lane == 0) {
        sv[0][hw] = bv0; si[0][hw] = bi0;
        if (M > 1) { sv[1][hw] = bv1; si[1][hw] = bi1; }
        if (M > 2) { sv[2][hw] = bv2; si[2][hw] = bi2; }
        if (M > 3) { sv[3][hw] = bv3; si[3][hw] = bi3; }
    }
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < M; ++r) {
            float v = sv[r][tid];
            int idx = si[r][tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                part_vals[r * 256 + bid] = v;
                part_ids[r * 256 + bid] = idx;
            }
        }
    }
}

// 36d. Fused `lm_head + Local Argmax` (INT8 `__dp4a`, ZERO GDDR7 logits write/read, 100% deterministic M=1..4!)
__global__ void quartz_lm_head_argmax_q8_dp4a_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int M,
    int N,
    int K,
    int use_cs
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    int bi0 = 0x7fffffff, bi1 = 0x7fffffff, bi2 = 0x7fffffff, bi3 = 0x7fffffff;

    const int4* xqv0 = (const int4*)X_q;
    const int4* xqv1 = xqv0 + nb * 2;
    const int4* xqv2 = xqv0 + nb * 4;
    const int4* xqv3 = xqv0 + nb * 6;

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        float wsc = W_sc[row];
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int b = lane; b < nb; b += 16) {
            int4 wlo = use_cs ? qtz_ld_cs_i4(&wv[b * 2]) : wv[b * 2];
            int4 whi = use_cs ? qtz_ld_cs_i4(&wv[b * 2 + 1]) : wv[b * 2 + 1];
            {
                int4 xlo = xqv0[b * 2]; int4 xhi = xqv0[b * 2 + 1];
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc0 = fmaf((float)d, X_ds[b].x, acc0);
            }
            if (M > 1) {
                int4 xlo = xqv1[b * 2]; int4 xhi = xqv1[b * 2 + 1];
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc1 = fmaf((float)d, X_ds[nb + b].x, acc1);
            }
            if (M > 2) {
                int4 xlo = xqv2[b * 2]; int4 xhi = xqv2[b * 2 + 1];
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc2 = fmaf((float)d, X_ds[2 * nb + b].x, acc2);
            }
            if (M > 3) {
                int4 xlo = xqv3[b * 2]; int4 xhi = xqv3[b * 2 + 1];
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc3 = fmaf((float)d, X_ds[3 * nb + b].x, acc3);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
            if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
            if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off, 16);
            if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off, 16);
        }
        if (lane == 0) {
            acc0 *= wsc;
            if (acc0 > bv0 || (acc0 == bv0 && row < bi0)) { bv0 = acc0; bi0 = row; }
            if (M > 1) { acc1 *= wsc; if (acc1 > bv1 || (acc1 == bv1 && row < bi1)) { bv1 = acc1; bi1 = row; } }
            if (M > 2) { acc2 *= wsc; if (acc2 > bv2 || (acc2 == bv2 && row < bi2)) { bv2 = acc2; bi2 = row; } }
            if (M > 3) { acc3 *= wsc; if (acc3 > bv3 || (acc3 == bv3 && row < bi3)) { bv3 = acc3; bi3 = row; } }
        }
    }

    __shared__ float sv[4][32];
    __shared__ int si[4][32];
    if (lane == 0) {
        sv[0][hw] = bv0; si[0][hw] = bi0;
        if (M > 1) { sv[1][hw] = bv1; si[1][hw] = bi1; }
        if (M > 2) { sv[2][hw] = bv2; si[2][hw] = bi2; }
        if (M > 3) { sv[3][hw] = bv3; si[3][hw] = bi3; }
    }
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < M; ++r) {
            float v = sv[r][tid];
            int idx = si[r][tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                part_vals[r * 256 + bid] = v;
                part_ids[r * 256 + bid] = idx;
            }
        }
    }
}

// 37. High-Occupancy Multi-Warp-Per-Row `__dp4a` GEMV for Large-K / Small-N (`down_proj`, `o_proj`)!
//     1 row per CTA, `blockDim.x = 64` or `128` (2 or 4 warps cooperating on 1 row -> 36-48 warps/SM on RTX 5090!)
//     100% deterministic across M=1..4 (exact same thread-to-block mapping `b = tid; b < nb; b += blockDim.x`!).
__global__ void quartz_gemv_q4_0_dp4a_rowcta_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
    const unsigned short* srow = W_sc + (size_t)row * nb;
    const int4* xqv0 = (const int4*)X_q;
    const int4* xqv1 = (const int4*)(X_q + K);
    const int4* xqv2 = (const int4*)(X_q + 2 * K);
    const int4* xqv3 = (const int4*)(X_q + 3 * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        uint4 pk = qtz_ld_cs_u4(&wv[b]);
        float w_sc = qtz_f16_bits_to_f32(srow[b]);
        int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
        int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
        int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
        int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
        {
            int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc0 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc0);
        }
        if (M > 1) {
            int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc1 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc1);
        }
        if (M > 2) {
            int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc2 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc2);
        }
        if (M > 3) {
            int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc3 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc3);
        }
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
    }
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    if (lane == 0) {
        s0[warp_id] = acc0;
        if (M > 1) s1[warp_id] = acc1;
        if (M > 2) s2[warp_id] = acc2;
        if (M > 3) s3[warp_id] = acc3;
    }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            t0 += s0[w];
            if (M > 1) t1 += s1[w];
            if (M > 2) t2 += s2[w];
            if (M > 3) t3 += s3[w];
        }
        Y[row] = t0;
        if (M > 1) Y[(size_t)N + row] = t1;
        if (M > 2) Y[(size_t)2 * N + row] = t2;
        if (M > 3) Y[(size_t)3 * N + row] = t3;
    }
}

__global__ void quartz_gemv_q8_dp4a_rowcta_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
    const int4* xqv0 = (const int4*)X_q;
    const int4* xqv1 = (const int4*)(X_q + K);
    const int4* xqv2 = (const int4*)(X_q + 2 * K);
    const int4* xqv3 = (const int4*)(X_q + 3 * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        int4 wlo = qtz_ld_cs_i4(&wv[b * 2]), whi = qtz_ld_cs_i4(&wv[b * 2 + 1]);
        {
            int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float dx = X_ds[b].x;
            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
            acc0 = fmaf(dx, (float)d, acc0);
        }
        if (M > 1) {
            int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float dx = X_ds[nb + b].x;
            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
            acc1 = fmaf(dx, (float)d, acc1);
        }
        if (M > 2) {
            int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float dx = X_ds[2 * nb + b].x;
            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
            acc2 = fmaf(dx, (float)d, acc2);
        }
        if (M > 3) {
            int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float dx = X_ds[3 * nb + b].x;
            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
            acc3 = fmaf(dx, (float)d, acc3);
        }
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
        if (M > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
    }
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    if (lane == 0) {
        s0[warp_id] = acc0;
        if (M > 1) s1[warp_id] = acc1;
        if (M > 2) s2[warp_id] = acc2;
        if (M > 3) s3[warp_id] = acc3;
    }
    __syncthreads();
    if (tid == 0) {
        float sc = W_sc[row];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            t0 += s0[w];
            if (M > 1) t1 += s1[w];
            if (M > 2) t2 += s2[w];
            if (M > 3) t3 += s3[w];
        }
        Y[row] = t0 * sc;
        if (M > 1) Y[(size_t)N + row] = t1 * sc;
        if (M > 2) Y[(size_t)2 * N + row] = t2 * sc;
        if (M > 3) Y[(size_t)3 * N + row] = t3 * sc;
    }
}

// 38. Register-Lean M=1 & M=2 Specialized `rowcta` `__dp4a` GEMV (halves register pressure on Blackwell!)
__global__ void quartz_gemv_q4_0_dp4a_rowcta_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
    const unsigned short* srow = W_sc + (size_t)row * nb;
    const int4* xqv = (const int4*)X_q;

    float acc = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        uint4 pk = qtz_ld_cs_u4(&wv[b]);
        float w_sc = qtz_f16_bits_to_f32(srow[b]);
        int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
        float2 ds = X_ds[b];
        int d = 0;
        d = qtz_dp4a((int)(pk.x & 0x0F0F0F0Fu), xlo.x, d);
        d = qtz_dp4a((int)(pk.y & 0x0F0F0F0Fu), xlo.y, d);
        d = qtz_dp4a((int)(pk.z & 0x0F0F0F0Fu), xlo.z, d);
        d = qtz_dp4a((int)(pk.w & 0x0F0F0F0Fu), xlo.w, d);
        d = qtz_dp4a((int)((pk.x >> 4) & 0x0F0F0F0Fu), xhi.x, d);
        d = qtz_dp4a((int)((pk.y >> 4) & 0x0F0F0F0Fu), xhi.y, d);
        d = qtz_dp4a((int)((pk.z >> 4) & 0x0F0F0F0Fu), xhi.z, d);
        d = qtz_dp4a((int)((pk.w >> 4) & 0x0F0F0F0Fu), xhi.w, d);
        acc = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc);
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s0[8];
    if (lane == 0) s0[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += s0[w];
        Y[row] = t;
    }
}

__global__ void quartz_gemv_q8_dp4a_rowcta_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
    const int4* xqv = (const int4*)X_q;

    float acc = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        int4 wlo = qtz_ld_cs_i4(&wv[b * 2]), whi = qtz_ld_cs_i4(&wv[b * 2 + 1]);
        int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
        float dx = X_ds[b].x;
        int d = 0;
        d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
        d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
        d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
        d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
        acc = fmaf(dx, (float)d, acc);
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s0[8];
    if (lane == 0) s0[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += s0[w];
        Y[row] = t * W_sc[row];
    }
}

__global__ void quartz_gemv_q4_0_dp4a_qkv_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wq_pk, const unsigned short* __restrict__ Wq_sc,
    const unsigned char* __restrict__ Wk_pk, const unsigned short* __restrict__ Wk_sc,
    const unsigned char* __restrict__ Wv_pk, const unsigned short* __restrict__ Wv_sc,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int n_q, int n_k, int n_v, int K
) {
    int g_row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = n_q + n_k + n_v;
    const unsigned char* W_pk = (const unsigned char*)0;
    const unsigned short* W_sc = (const unsigned short*)0;
    float* Y = (float*)0;
    int row = 0;
    if (g_row < n_q) {
        W_pk = Wq_pk; W_sc = Wq_sc; Y = Yq; row = g_row;
    } else if (g_row < n_q + n_k) {
        W_pk = Wk_pk; W_sc = Wk_sc; Y = Yk; row = g_row - n_q;
    } else if (g_row < total_n) {
        W_pk = Wv_pk; W_sc = Wv_sc; Y = Yv; row = g_row - n_q - n_k;
    }
    float acc = 0.0f;
    if (g_row < total_n) {
        int nb = K >> 5;
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        const int4* xqv = (const int4*)X_q;
        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
            float2 ds = X_ds[b];
            int d = 0;
            d = qtz_dp4a((int)(pk.x & 0x0F0F0F0Fu), xlo.x, d);
            d = qtz_dp4a((int)(pk.y & 0x0F0F0F0Fu), xlo.y, d);
            d = qtz_dp4a((int)(pk.z & 0x0F0F0F0Fu), xlo.z, d);
            d = qtz_dp4a((int)(pk.w & 0x0F0F0F0Fu), xlo.w, d);
            d = qtz_dp4a((int)((pk.x >> 4) & 0x0F0F0F0Fu), xhi.x, d);
            d = qtz_dp4a((int)((pk.y >> 4) & 0x0F0F0F0Fu), xhi.y, d);
            d = qtz_dp4a((int)((pk.z >> 4) & 0x0F0F0F0Fu), xhi.z, d);
            d = qtz_dp4a((int)((pk.w >> 4) & 0x0F0F0F0Fu), xhi.w, d);
            acc = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc);
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 16);
    if (lane == 0 && g_row < total_n) {
        Y[row] = acc;
    }
}

__global__ void quartz_gemv_q8_dp4a_qkv_m1_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wq_q8, const float* __restrict__ Wq_sc,
    const signed char* __restrict__ Wk_q8, const float* __restrict__ Wk_sc,
    const signed char* __restrict__ Wv_q8, const float* __restrict__ Wv_sc,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int n_q, int n_k, int n_v, int K
) {
    int g_row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = n_q + n_k + n_v;
    const signed char* W_q8 = (const signed char*)0;
    const float* W_sc = (const float*)0;
    float* Y = (float*)0;
    int row = 0;
    if (g_row < n_q) {
        W_q8 = Wq_q8; W_sc = Wq_sc; Y = Yq; row = g_row;
    } else if (g_row < n_q + n_k) {
        W_q8 = Wk_q8; W_sc = Wk_sc; Y = Yk; row = g_row - n_q;
    } else if (g_row < total_n) {
        W_q8 = Wv_q8; W_sc = Wv_sc; Y = Yv; row = g_row - n_q - n_k;
    }
    float acc = 0.0f;
    if (g_row < total_n) {
        int nb = K >> 5;
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        const int4* xqv = (const int4*)X_q;
        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
            float dx = X_ds[b].x;
            int d = 0;
            d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
            d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
            d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
            d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
            acc = fmaf(dx, (float)d, acc);
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 16);
    if (lane == 0 && g_row < total_n) {
        Y[row] = acc * W_sc[row];
    }
}

// 39. Dark Magic V3 Stage 1A: Zero-CPU-Sync GPU-Side Speculative Verify + In-Place Meta Update!
//     Eliminates ALL H2D copies and mid-decode `cuStreamSynchronize` stalls across MTP steps,
//     enabling 2-deep `cuEvent` async CUDA Graph pipelining identical to M=1!
__global__ void quartz_mtp_gpu_verify_kernel(
    int* __restrict__ step_tok_ids,
    const int* __restrict__ verify_ids,
    int* __restrict__ step_meta,
    int* __restrict__ out_pkt,
    int n_step,
    int max_total_kv,
    int eos_id,
    int eot_id
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int root = step_tok_ids[0];
    int n_acc = 0;
    int n_emit = 0;
    out_pkt[2 + n_emit++] = root;
    int next_tok = verify_ids[0];
    int k = n_step - 1;
    for (int i = 0; i < k; ++i) {
        int d_tok = step_tok_ids[1 + i];
        int pred = verify_ids[i];
        if (pred == d_tok) {
            out_pkt[2 + n_emit++] = d_tok;
            n_acc += 1;
            next_tok = verify_ids[i + 1];
        } else {
            next_tok = pred;
            break;
        }
    }
    int kv0 = step_meta[0];
    int new_kv = kv0 + 1 + n_acc;
    int safe_kv = (new_kv + n_step <= max_total_kv) ? new_kv : (max_total_kv - n_step);
    step_meta[0] = safe_kv;
    step_meta[1] = safe_kv + n_step;
    step_meta[2] = n_acc;
    int stop = (root == eos_id || root == eot_id || next_tok == eos_id || next_tok == eot_id) ? 1 : 0;
    for (int j = 0; j < n_emit; ++j) {
        int t = out_pkt[2 + j];
        if (t == eos_id || t == eot_id) stop = 1;
    }
    step_meta[3] = stop;
    step_tok_ids[0] = next_tok;
    out_pkt[0] = n_emit;
    out_pkt[1] = n_acc;
    out_pkt[10] = next_tok;
    out_pkt[11] = stop;
}

} // extern "C"
"#;

/// Native Apple Silicon Metal Shading Language (MSL) compute shaders for Quartz
/// (`head_dim = 512` block-sparse top-k attention with fused INT8 dequant + lazy 25% p-RoPE +
/// FP16 compressed-block scoring for M1/M2/M3/M4/M5 Max Unified Memory!).
pub const QUARTZ_SPARSE_METAL_MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct QuartzSparseDims {
    uint seq_q;
    uint total_sel_tok;
    uint n_heads;
    uint kv_heads;
    uint q_pos_offset;
    float rope_theta;
    uint is_permuted;
};

kernel void quartz_score_compressed_384_f16(
    device const float* q_unrot      [[buffer(0)]], // [n_heads, 384]
    device const half*  k_cmp        [[buffer(1)]], // [n_blocks, kv_heads, 384]
    device float*       scores_out   [[buffer(2)]], // [n_heads, n_blocks]
    constant uint4&     dims         [[buffer(3)]], // (n_blocks, n_heads, kv_heads, content_dim)
    constant float&     scale        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.x;
    uint h = tgid.y;
    uint n_blocks = dims.x;
    uint n_heads = dims.y;
    uint kv_heads = dims.z;
    uint content_dim = dims.w;
    if (b >= n_blocks || h >= n_heads) return;

    uint kvh = h / (n_heads / kv_heads);
    device const float* qv = q_unrot + h * content_dim;
    device const half*  kv = k_cmp + (b * kv_heads + kvh) * content_dim;

    float partial = 0.0f;
    for (uint i = tid; i < content_dim; i += 128) {
        partial = fma(qv[i], float(kv[i]), partial);
    }
    threadgroup float smem[128];
    smem[tid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        scores_out[h * n_blocks + b] = smem[0] * scale;
    }
}

kernel void quartz_block_sparse_attn_hd512(
    device const float* Q             [[buffer(0)]],
    device const char*  K_q8          [[buffer(1)]],
    device const float* K_scales      [[buffer(2)]],
    device const char*  V_q8          [[buffer(3)]],
    device const float* V_scales      [[buffer(4)]],
    device const int*   tok_positions [[buffer(5)]],
    device float*       O             [[buffer(6)]],
    constant QuartzSparseDims& d      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= d.n_heads || qi >= d.seq_q) return;

    uint kvh = h / (d.n_heads / d.kv_heads);
    uint d0 = (d.is_permuted != 0 && tid >= 64) ? (tid + 64) : tid;
    uint d1 = (d.is_permuted != 0 && tid < 64) ? (tid + 64) : (tid + 256);
    int q_pos = int(d.q_pos_offset + qi);
    device const float* qv = Q + (qi * d.n_heads + h) * 512;
    float q0 = qv[d0];
    float q1 = qv[d1];

    float inv_f = (tid < 64) ? pow(d.rope_theta, -2.0f * float(tid) / 512.0f) : 0.0f;

    float o0 = 0.0f, o1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    threadgroup float red[256];

    for (uint t = 0; t < d.total_sel_tok; ++t) {
        int k_pos = tok_positions[t];
        if (k_pos > q_pos) continue;

        uint kv_row = t * d.kv_heads + kvh;
        float ks = K_scales[kv_row];
        device const char* kp = K_q8 + kv_row * 512;
        float k0 = float(kp[d0]) * ks;
        float k1 = float(kp[d1]) * ks;

        if (tid < 64) {
            float ang = float(k_pos) * inv_f;
            float s = sin(ang);
            float c = cos(ang);
            float rk0 = fma(-k1, s, k0 * c);
            float rk1 = fma( k0, s, k1 * c);
            k0 = rk0;
            k1 = rk1;
        }

        red[tid] = fma(q0, k0, q1 * k1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) red[tid] += red[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = red[0];

        float m_new = max(m_max, score);
        float alpha = (m_max > -1e29f) ? exp(m_max - m_new) : 0.0f;
        float beta  = exp(score - m_new);

        float vs = V_scales[kv_row];
        device const char* vp = V_q8 + kv_row * 512;
        float v0 = float(vp[d0]) * vs;
        float v1 = float(vp[d1]) * vs;

        o0 = fma(beta, v0, o0 * alpha);
        o1 = fma(beta, v1, o1 * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* ov = O + (qi * d.n_heads + h) * 512;
    ov[d0] = o0 * inv_l;
    ov[d1] = o1 * inv_l;
}

struct QuartzPropeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rope_angles;
    uint hi_off;
};

kernel void quartz_lazy_prope_25_msl(
    device float*       x     [[buffer(0)]],
    device const float* cos_t [[buffer(1)]],
    device const float* sin_t [[buffer(2)]],
    constant QuartzPropeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.n_heads * p.rope_angles;
    if (idx >= total) return;
    uint i = idx % p.rope_angles;
    uint rem = idx / p.rope_angles;
    uint h = rem % p.n_heads;
    uint t = rem / p.n_heads;
    uint base = (t * p.n_heads + h) * p.head_dim;
    float c = cos_t[t * p.head_dim + i];
    float s = sin_t[t * p.head_dim + i];
    float x1 = x[base + i];
    float x2 = x[base + p.hi_off + i];
    x[base + i]            = fma(-x2, s, x1 * c);
    x[base + p.hi_off + i] = fma( x1, s, x2 * c);
}

struct QuartzSoftcapParams {
    float cap;
    uint n;
};

kernel void quartz_softcap_tanh_msl(
    device float* x [[buffer(0)]],
    constant QuartzSoftcapParams& p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) {
        x[i] = p.cap * tanh(x[i] / p.cap);
    }
}

struct QuartzLoopBlendParams {
    float beta_tanh;
    uint has_gate;
    uint seq_len;
    uint d;
};

kernel void quartz_loop_gate_blend_msl(
    device const float* h_prev      [[buffer(0)]],
    device const float* h_core      [[buffer(1)]],
    device const float* gate_logits [[buffer(2)]],
    device float*       h_out       [[buffer(3)]],
    constant QuartzLoopBlendParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.d;
    if (idx >= total) return;
    float g = (p.has_gate != 0) ? (1.0f / (1.0f + exp(-gate_logits[idx]))) : 0.5f;
    h_out[idx] = fma(p.beta_tanh * g, h_core[idx], h_prev[idx]);
}

struct QuartzArgmaxParams {
    uint rows;
    uint vocab;
};

kernel void quartz_argmax_rows_msl(
    device const float* logits   [[buffer(0)]],
    device int*         out_ids  [[buffer(1)]],
    device float*       out_max1 [[buffer(2)]],
    device float*       out_max2 [[buffer(3)]],
    constant QuartzArgmaxParams& p [[buffer(4)]],
    uint r   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (r >= p.rows) return;
    device const float* row = logits + size_t(r) * p.vocab;
    float m1 = -1e30f;
    float m2 = -1e30f;
    int id1 = 0;
    for (uint i = tid; i < p.vocab; i += 256) {
        float v = row[i];
        if (v > m1) { m2 = m1; m1 = v; id1 = int(i); }
        else if (v > m2) { m2 = v; }
    }
    threadgroup float sm1[256];
    threadgroup float sm2[256];
    threadgroup int   sid[256];
    sm1[tid] = m1; sm2[tid] = m2; sid[tid] = id1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float a1 = sm1[tid], a2 = sm2[tid];
            float b1 = sm1[tid + stride], b2 = sm2[tid + stride];
            if (b1 > a1) { sm1[tid] = b1; sid[tid] = sid[tid + stride]; sm2[tid] = max(a1, b2); }
            else { sm2[tid] = max(a2, b1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { out_ids[r] = sid[0]; out_max1[r] = sm1[0]; out_max2[r] = sm2[0]; }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lazy_prope_25_exact_and_fast_block_score() {
        let head_dim = 512usize;
        let p = 0.25f32;
        let (half, r) = prope_split_dims(head_dim, p);
        assert_eq!((half, r), (256, 64));

        // Verify unrotated channels are untouched by lazy p-RoPE!
        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32) * 0.01 - 2.5).collect();
        let mut rot = orig.clone();
        let mut cos = vec![1.0f32; head_dim];
        let mut sin = vec![0.0f32; head_dim];
        for i in 0..r {
            let ang = 17.0f32 / (1_000_000.0f32).powf((2 * i) as f32 / 512.0);
            cos[i] = ang.cos();
            sin[i] = ang.sin();
            cos[half + i] = cos[i];
            sin[half + i] = sin[i];
        }
        apply_lazy_prope_25_vec_inplace(&mut rot, &cos, &sin, head_dim, p, false);

        let mut u_orig = vec![0.0f32; 384];
        let mut u_rot = vec![0.0f32; 384];
        extract_unrotated_prope_vec(&orig, head_dim, p, false, &mut u_orig);
        extract_unrotated_prope_vec(&rot, head_dim, p, false, &mut u_rot);
        assert_eq!(u_orig, u_rot);

        // Verify hot compressed block scoring finds injected needle block #777 out of 1024 blocks!
        let n_blocks = 1024usize;
        let kv_heads = 2usize;
        let n_heads = 8usize;
        let content_dim = 384usize;
        let mut q_unrot = vec![0.0f32; n_heads * content_dim];
        for h in 0..n_heads {
            for c in 0..content_dim {
                q_unrot[h * content_dim + c] = if c % 3 == 0 { 0.25 } else { -0.1 };
            }
        }
        let mut k_cmp_f16 = vec![f16::from_f32(0.0).to_bits(); n_blocks * kv_heads * content_dim];
        for kvh in 0..kv_heads {
            let off = (777 * kv_heads + kvh) * content_dim;
            for c in 0..content_dim {
                k_cmp_f16[off + c] = f16::from_f32(q_unrot[c]).to_bits();
            }
        }
        let (_scores, top_kv) =
            score_compressed_blocks_gqa(&q_unrot, &k_cmp_f16, n_heads, kv_heads, content_dim, n_blocks, 1.0, 16, 2);
        assert!(top_kv[0].contains(&777));
        assert!(top_kv[1].contains(&777));
    }
}
