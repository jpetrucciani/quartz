use crate::{
    Backend, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, ReferenceCpuBackend, avx2,
};
use anyhow::{Result, ensure};
use half::f16;

pub struct CpuAvx512Backend {
    has_avx512f: bool,
    has_avx512_vnni: bool,
    has_avx2_fma: bool,
    has_f16c: bool,
}

impl CpuAvx512Backend {
    pub fn new() -> Self {
        Self {
            has_avx512f: std::is_x86_feature_detected!("avx512f"),
            has_avx512_vnni: std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni"),
            has_avx2_fma: std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
            has_f16c: std::is_x86_feature_detected!("f16c"),
        }
    }

    /// Explicitly force the AVX2 + FMA (+ F16C) path even on AVX-512 CPUs (for testing & benchmarking).
    pub fn new_avx2_only() -> Self {
        Self {
            has_avx512f: false,
            has_avx512_vnni: false,
            has_avx2_fma: std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
            has_f16c: std::is_x86_feature_detected!("f16c"),
        }
    }
}

/// 4x4 Register-Blocked AVX-512F FP32 microkernel:
/// Loads 4 rows of A and 4 rows of B per 16-float step, keeping 16 ZMM accumulators hot!
#[target_feature(enable = "avx512f")]
unsafe fn tile4x4_f32_avx512(
    a_ptrs: [*const f32; 4],
    b_ptrs: [*const f32; 4],
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= k {
        unsafe {
            let a0 = _mm512_loadu_ps(a_ptrs[0].add(i));
            let a1 = _mm512_loadu_ps(a_ptrs[1].add(i));
            let a2 = _mm512_loadu_ps(a_ptrs[2].add(i));
            let a3 = _mm512_loadu_ps(a_ptrs[3].add(i));

            let b0 = _mm512_loadu_ps(b_ptrs[0].add(i));
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c30 = _mm512_fmadd_ps(a3, b0, c30);

            let b1 = _mm512_loadu_ps(b_ptrs[1].add(i));
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            c31 = _mm512_fmadd_ps(a3, b1, c31);

            let b2 = _mm512_loadu_ps(b_ptrs[2].add(i));
            c02 = _mm512_fmadd_ps(a0, b2, c02);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c22 = _mm512_fmadd_ps(a2, b2, c22);
            c32 = _mm512_fmadd_ps(a3, b2, c32);

            let b3 = _mm512_loadu_ps(b_ptrs[3].add(i));
            c03 = _mm512_fmadd_ps(a0, b3, c03);
            c13 = _mm512_fmadd_ps(a1, b3, c13);
            c23 = _mm512_fmadd_ps(a2, b3, c23);
            c33 = _mm512_fmadd_ps(a3, b3, c33);
        }
        i += 16;
    }

    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
    out[3] = [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)];

    while i < k {
        for r in 0..4 {
            let av = unsafe { *a_ptrs[r].add(i) };
            for c in 0..4 {
                out[r][c] += av * unsafe { *b_ptrs[c].add(i) };
            }
        }
        i += 1;
    }
}

/// 4x4 Register-Blocked AVX-512F FP16-weight microkernel (16 ZMM accumulators).
#[target_feature(enable = "avx512f")]
unsafe fn tile4x4_f16_avx512(
    a_ptrs: [*const f32; 4],
    b_ptrs: [*const u16; 4],
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= k {
        unsafe {
            let a0 = _mm512_loadu_ps(a_ptrs[0].add(i));
            let a1 = _mm512_loadu_ps(a_ptrs[1].add(i));
            let a2 = _mm512_loadu_ps(a_ptrs[2].add(i));
            let a3 = _mm512_loadu_ps(a_ptrs[3].add(i));

            let b0 = _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[0].add(i) as *const __m256i));
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c30 = _mm512_fmadd_ps(a3, b0, c30);

            let b1 = _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[1].add(i) as *const __m256i));
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            c31 = _mm512_fmadd_ps(a3, b1, c31);

            let b2 = _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[2].add(i) as *const __m256i));
            c02 = _mm512_fmadd_ps(a0, b2, c02);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c22 = _mm512_fmadd_ps(a2, b2, c22);
            c32 = _mm512_fmadd_ps(a3, b2, c32);

            let b3 = _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[3].add(i) as *const __m256i));
            c03 = _mm512_fmadd_ps(a0, b3, c03);
            c13 = _mm512_fmadd_ps(a1, b3, c13);
            c23 = _mm512_fmadd_ps(a2, b3, c23);
            c33 = _mm512_fmadd_ps(a3, b3, c33);
        }
        i += 16;
    }

    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
    out[3] = [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)];

    while i < k {
        for r in 0..4 {
            let av = unsafe { *a_ptrs[r].add(i) };
            for c in 0..4 {
                out[r][c] += av * f16::from_bits(unsafe { *b_ptrs[c].add(i) }).to_f32();
            }
        }
        i += 1;
    }
}

/// Single-pass 1x4 AVX-512F FP16 GEMV (for `per_layer_model_projection` at M=1..3!).
#[target_feature(enable = "avx512f")]
unsafe fn tile1x4_f16_avx512(a_ptr: *const f32, b_ptrs: [*const u16; 4], k: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    let mut c0 = _mm512_setzero_ps();
    let mut c1 = _mm512_setzero_ps();
    let mut c2 = _mm512_setzero_ps();
    let mut c3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= k {
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[0].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[1].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[2].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[3].add(i + 64) as *const i8);
            let a0 = _mm512_loadu_ps(a_ptr.add(i));
            c0 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[0].add(i) as *const __m256i)), c0);
            c1 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[1].add(i) as *const __m256i)), c1);
            c2 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[2].add(i) as *const __m256i)), c2);
            c3 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(b_ptrs[3].add(i) as *const __m256i)), c3);
        }
        i += 16;
    }
    *out = [
        _mm512_reduce_add_ps(c0),
        _mm512_reduce_add_ps(c1),
        _mm512_reduce_add_ps(c2),
        _mm512_reduce_add_ps(c3),
    ];
    while i < k {
        let av = unsafe { *a_ptr.add(i) };
        for col in 0..4 {
            out[col] += av * f16::from_bits(unsafe { *b_ptrs[col].add(i) }).to_f32();
        }
        i += 1;
    }
}

const A8_GROUP_SIZE: usize = 128;

/// Vectorized AVX-512 VNNI dynamic group-128 quantization:
/// `A_f32 -> signed A_i8 [-127..127]` + `a_scales` + precomputed 16-lane `a_neg_bias = -128 * sum_lane(a_i8)`.
/// Eliminates ALL `b_sum` computation from the inner `N x K` weight loop (`b_u8 = b_i8 ^ 0x80`)!
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quant_row_q8_avx512(
    src: *const f32,
    dst: *mut i8,
    sc_dst: *mut f32,
    neg_dst: *mut i32,
    n_groups: usize,
) {
    use std::arch::x86_64::*;
    let v_min = _mm512_set1_ps(-127.0);
    let v_max = _mm512_set1_ps(127.0);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let ones = _mm512_set1_epi8(1);
    let zero = _mm512_setzero_si512();
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let mut vmax = _mm512_setzero_ps();
            for s in 0..8 {
                let v = _mm512_loadu_ps(src.add(base + s * 16));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
                vmax = _mm512_max_ps(vmax, av);
            }
            let max_abs = _mm512_reduce_max_ps(vmax);
            let sc = (max_abs / 127.0).max(1e-8);
            let vinv = _mm512_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            for s in 0..8 {
                let v = _mm512_loadu_ps(src.add(base + s * 16));
                let scaled = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv), v_min), v_max);
                let qi = _mm512_cvtps_epi32(scaled);
                let q16 = _mm512_cvtepi32_epi8(qi);
                _mm_storeu_si128(dst.add(base + s * 16) as *mut __m128i, q16);
            }
            let a0 = _mm512_loadu_si512(dst.add(base) as *const __m512i);
            let a1 = _mm512_loadu_si512(dst.add(base + 64) as *const __m512i);
            let asum = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, ones, a0), ones, a1);
            let neg_b = _mm512_sub_epi32(zero, _mm512_slli_epi32(asum, 7));
            _mm512_storeu_si512(neg_dst.add(g * 16) as *mut __m512i, neg_b);
        }
    }
}

/// Vectorized AVX-512F dynamic quantization for Q4_0 VNNI: group-128 `a_scales`, signed `a_i8`, and block-32 `-sum(q)`.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quant_row_q4_avx512(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups128: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm512_set1_ps(-127.0);
    let v_max = _mm512_set1_ps(127.0);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    for g in 0..n_groups128 {
        let g_base = g * A8_GROUP_SIZE;
        unsafe {
            let mut vmax = _mm512_setzero_ps();
            for s in 0..8 {
                let v = _mm512_loadu_ps(src.add(g_base + s * 16));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
                vmax = _mm512_max_ps(vmax, av);
            }
            let max_abs = _mm512_reduce_max_ps(vmax);
            let sc = (max_abs / 127.0).max(1e-8);
            let vinv = _mm512_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let base = blk * Q4_0_GROUP_SIZE;
                let v0 = _mm512_loadu_ps(src.add(base));
                let v1 = _mm512_loadu_ps(src.add(base + 16));
                let q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), v_min), v_max));
                let q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), v_min), v_max));
                _mm_storeu_si128(dst.add(base) as *mut __m128i, _mm512_cvtepi32_epi8(q0));
                _mm_storeu_si128(dst.add(base + 16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
                let sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
                *neg_dst.add(blk) = -sum_q;
            }
        }
    }
}

/// Single-Pass Pre-Biased AVX-512 VNNI INT8 microkernels (`1x4`, `2x4`, `3x4`, `4x4`, `dot1`)!
/// Uses `b_u8 = b_i8 ^ 0x80` + pre-computed `a_neg_bias` -> HALF the `vpdpbusd` uops, ZERO `b_sums`,
/// ZERO heap allocs, and 100% 0.0-ULP BIT-IDENTICAL rounding across M=1, 2, 3, 4!
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile1x4_q8_singlepass_avx512_vnni(
    a_ptr: *const i8,
    a_sc_ptr: *const f32,
    a_neg_ptr: *const i32,
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let v_0x80 = _mm512_set1_epi8(-128i8);
    let mut f0 = _mm512_setzero_ps();
    let mut f1 = _mm512_setzero_ps();
    let mut f2 = _mm512_setzero_ps();
    let mut f3 = _mm512_setzero_ps();

    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs = _mm512_set1_ps(*a_sc_ptr.add(g));
            let neg = _mm512_loadu_si512(a_neg_ptr.add(g * 16) as *const __m512i);
            let a_0 = _mm512_loadu_si512(a_ptr.add(base) as *const __m512i);
            let a_1 = _mm512_loadu_si512(a_ptr.add(base + 64) as *const __m512i);

            macro_rules! col_step {
                ($col:expr, $acc:ident) => {{
                    let bp = b_ptrs[$col].add(base);
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(256));
                    let b_0 = _mm512_xor_si512(_mm512_loadu_si512(bp as *const __m512i), v_0x80);
                    let b_1 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(64) as *const __m512i), v_0x80);
                    let dp = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg, b_0, a_0), b_1, a_1);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vs, $acc);
                }};
            }
            col_step!(0, f0);
            col_step!(1, f1);
            col_step!(2, f2);
            col_step!(3, f3);
        }
    }
    out[0] = _mm512_reduce_add_ps(f0) * b_scales[0];
    out[1] = _mm512_reduce_add_ps(f1) * b_scales[1];
    out[2] = _mm512_reduce_add_ps(f2) * b_scales[2];
    out[3] = _mm512_reduce_add_ps(f3) * b_scales[3];
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile2x4_q8_singlepass_avx512_vnni(
    a_ptrs: [*const i8; 2],
    a_sc_ptrs: [*const f32; 2],
    a_neg_ptrs: [*const i32; 2],
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let v_0x80 = _mm512_set1_epi8(-128i8);
    let mut f00 = _mm512_setzero_ps();
    let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps();
    let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps();
    let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps();
    let mut f13 = _mm512_setzero_ps();

    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs0 = _mm512_set1_ps(*a_sc_ptrs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_sc_ptrs[1].add(g));
            let neg0 = _mm512_loadu_si512(a_neg_ptrs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_neg_ptrs[1].add(g * 16) as *const __m512i);
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(base) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(base) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(base + 64) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(base + 64) as *const __m512i);

            macro_rules! col_step {
                ($col:expr, $acc0:ident, $acc1:ident) => {{
                    let bp = b_ptrs[$col].add(base);
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(256));
                    let b_0 = _mm512_xor_si512(_mm512_loadu_si512(bp as *const __m512i), v_0x80);
                    let b_1 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(64) as *const __m512i), v_0x80);
                    let dp0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b_0, a0_0), b_1, a0_1);
                    let dp1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b_0, a1_0), b_1, a1_1);
                    $acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), vs0, $acc0);
                    $acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), vs1, $acc1);
                }};
            }
            col_step!(0, f00, f10);
            col_step!(1, f01, f11);
            col_step!(2, f02, f12);
            col_step!(3, f03, f13);
        }
    }
    out[0] = [
        _mm512_reduce_add_ps(f00) * b_scales[0],
        _mm512_reduce_add_ps(f01) * b_scales[1],
        _mm512_reduce_add_ps(f02) * b_scales[2],
        _mm512_reduce_add_ps(f03) * b_scales[3],
    ];
    out[1] = [
        _mm512_reduce_add_ps(f10) * b_scales[0],
        _mm512_reduce_add_ps(f11) * b_scales[1],
        _mm512_reduce_add_ps(f12) * b_scales[2],
        _mm512_reduce_add_ps(f13) * b_scales[3],
    ];
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile3x4_q8_singlepass_avx512_vnni(
    a_ptrs: [*const i8; 3],
    a_sc_ptrs: [*const f32; 3],
    a_neg_ptrs: [*const i32; 3],
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let v_0x80 = _mm512_set1_epi8(-128i8);
    let mut f00 = _mm512_setzero_ps();
    let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps();
    let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps();
    let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps();
    let mut f13 = _mm512_setzero_ps();
    let mut f20 = _mm512_setzero_ps();
    let mut f21 = _mm512_setzero_ps();
    let mut f22 = _mm512_setzero_ps();
    let mut f23 = _mm512_setzero_ps();

    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs0 = _mm512_set1_ps(*a_sc_ptrs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_sc_ptrs[1].add(g));
            let vs2 = _mm512_set1_ps(*a_sc_ptrs[2].add(g));
            let neg0 = _mm512_loadu_si512(a_neg_ptrs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_neg_ptrs[1].add(g * 16) as *const __m512i);
            let neg2 = _mm512_loadu_si512(a_neg_ptrs[2].add(g * 16) as *const __m512i);
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(base) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(base) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(base) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(base + 64) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(base + 64) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(base + 64) as *const __m512i);

            macro_rules! col_step {
                ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident) => {{
                    let bp = b_ptrs[$col].add(base);
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(256));
                    let b_0 = _mm512_xor_si512(_mm512_loadu_si512(bp as *const __m512i), v_0x80);
                    let b_1 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(64) as *const __m512i), v_0x80);
                    let dp0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b_0, a0_0), b_1, a0_1);
                    let dp1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b_0, a1_0), b_1, a1_1);
                    let dp2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg2, b_0, a2_0), b_1, a2_1);
                    $acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), vs0, $acc0);
                    $acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), vs1, $acc1);
                    $acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), vs2, $acc2);
                }};
            }
            col_step!(0, f00, f10, f20);
            col_step!(1, f01, f11, f21);
            col_step!(2, f02, f12, f22);
            col_step!(3, f03, f13, f23);
        }
    }
    out[0] = [
        _mm512_reduce_add_ps(f00) * b_scales[0],
        _mm512_reduce_add_ps(f01) * b_scales[1],
        _mm512_reduce_add_ps(f02) * b_scales[2],
        _mm512_reduce_add_ps(f03) * b_scales[3],
    ];
    out[1] = [
        _mm512_reduce_add_ps(f10) * b_scales[0],
        _mm512_reduce_add_ps(f11) * b_scales[1],
        _mm512_reduce_add_ps(f12) * b_scales[2],
        _mm512_reduce_add_ps(f13) * b_scales[3],
    ];
    out[2] = [
        _mm512_reduce_add_ps(f20) * b_scales[0],
        _mm512_reduce_add_ps(f21) * b_scales[1],
        _mm512_reduce_add_ps(f22) * b_scales[2],
        _mm512_reduce_add_ps(f23) * b_scales[3],
    ];
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile4x4_q8_grouped_avx512_vnni(
    a_ptrs: [*const i8; 4],
    a_scale_ptrs: [*const f32; 4],
    a_neg_ptrs: [*const i32; 4],
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let v_0x80 = _mm512_set1_epi8(-128i8);
    let mut f00 = _mm512_setzero_ps();
    let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps();
    let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps();
    let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps();
    let mut f13 = _mm512_setzero_ps();
    let mut f20 = _mm512_setzero_ps();
    let mut f21 = _mm512_setzero_ps();
    let mut f22 = _mm512_setzero_ps();
    let mut f23 = _mm512_setzero_ps();
    let mut f30 = _mm512_setzero_ps();
    let mut f31 = _mm512_setzero_ps();
    let mut f32 = _mm512_setzero_ps();
    let mut f33 = _mm512_setzero_ps();

    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs0 = _mm512_set1_ps(*a_scale_ptrs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_scale_ptrs[1].add(g));
            let vs2 = _mm512_set1_ps(*a_scale_ptrs[2].add(g));
            let vs3 = _mm512_set1_ps(*a_scale_ptrs[3].add(g));
            let neg0 = _mm512_loadu_si512(a_neg_ptrs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_neg_ptrs[1].add(g * 16) as *const __m512i);
            let neg2 = _mm512_loadu_si512(a_neg_ptrs[2].add(g * 16) as *const __m512i);
            let neg3 = _mm512_loadu_si512(a_neg_ptrs[3].add(g * 16) as *const __m512i);

            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(base) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(base) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(base) as *const __m512i);
            let a3_0 = _mm512_loadu_si512(a_ptrs[3].add(base) as *const __m512i);

            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(base + 64) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(base + 64) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(base + 64) as *const __m512i);
            let a3_1 = _mm512_loadu_si512(a_ptrs[3].add(base + 64) as *const __m512i);

            macro_rules! accum_col {
                ($col:expr, $f0:ident, $f1:ident, $f2:ident, $f3:ident) => {{
                    let bp = b_ptrs[$col].add(base);
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(256));
                    let b_0 = _mm512_xor_si512(_mm512_loadu_si512(bp as *const __m512i), v_0x80);
                    let b_1 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(64) as *const __m512i), v_0x80);
                    let c0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b_0, a0_0), b_1, a0_1);
                    let c1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b_0, a1_0), b_1, a1_1);
                    let c2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg2, b_0, a2_0), b_1, a2_1);
                    let c3 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg3, b_0, a3_0), b_1, a3_1);
                    $f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), vs0, $f0);
                    $f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), vs1, $f1);
                    $f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c2), vs2, $f2);
                    $f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c3), vs3, $f3);
                }};
            }

            accum_col!(0, f00, f10, f20, f30);
            accum_col!(1, f01, f11, f21, f31);
            accum_col!(2, f02, f12, f22, f32);
            accum_col!(3, f03, f13, f23, f33);
        }
    }

    let sums = [
        [_mm512_reduce_add_ps(f00), _mm512_reduce_add_ps(f01), _mm512_reduce_add_ps(f02), _mm512_reduce_add_ps(f03)],
        [_mm512_reduce_add_ps(f10), _mm512_reduce_add_ps(f11), _mm512_reduce_add_ps(f12), _mm512_reduce_add_ps(f13)],
        [_mm512_reduce_add_ps(f20), _mm512_reduce_add_ps(f21), _mm512_reduce_add_ps(f22), _mm512_reduce_add_ps(f23)],
        [_mm512_reduce_add_ps(f30), _mm512_reduce_add_ps(f31), _mm512_reduce_add_ps(f32), _mm512_reduce_add_ps(f33)],
    ];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = sums[r][c] * b_scales[c];
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot1_q8_grouped_vnni(
    a_i8: &[i8],
    a_scales_row: &[f32],
    a_neg_row: &[i32],
    b_q8: &[i8],
    b_scale: f32,
    n_groups: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let v_0x80 = _mm512_set1_epi8(-128i8);
    let ap = a_i8.as_ptr();
    let bp = b_q8.as_ptr();
    let np = a_neg_row.as_ptr();
    let mut acc = _mm512_setzero_ps();
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs = _mm512_set1_ps(*a_scales_row.as_ptr().add(g));
            let neg = _mm512_loadu_si512(np.add(g * 16) as *const __m512i);
            let a0 = _mm512_loadu_si512(ap.add(base) as *const __m512i);
            let b0 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(base) as *const __m512i), v_0x80);
            let a1 = _mm512_loadu_si512(ap.add(base + 64) as *const __m512i);
            let b1 = _mm512_xor_si512(_mm512_loadu_si512(bp.add(base + 64) as *const __m512i), v_0x80);
            let dp = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg, b0, a0), b1, a1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vs, acc);
        }
    }
    _mm512_reduce_add_ps(acc) * b_scale
}

#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= len {
        unsafe {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)), acc1);
        }
        i += 32;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f")]
unsafe fn dot_f16_avx512(a: &[f32], b_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_f16.as_ptr();
    while i + 16 <= len {
        unsafe {
            let bv = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i) as *const __m256i));
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), bv, acc);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        sum += a[i] * f16::from_bits(b_f16[i]).to_f32();
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_0_avx512(a: &[f32], b_row: &[u8], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let full_blocks = k / Q4_0_GROUP_SIZE;
    let mut total = _mm512_setzero_ps();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi32(8);
    let ap = a.as_ptr();
    for blk in 0..full_blocks {
        let off = blk * Q4_0_BLOCK_BYTES;
        let scale = f16::from_le_bytes([b_row[off], b_row[off + 1]]).to_f32();
        let vs = _mm512_set1_ps(scale);
        let base_k = blk * Q4_0_GROUP_SIZE;
        unsafe {
            let raw16 = _mm_loadu_si128(b_row.as_ptr().add(off + 2) as *const __m128i);
            let lo = _mm_and_si128(raw16, mask_lo);
            let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
            let q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), bias8));
            let q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), bias8));
            let prod = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(base_k)), q0, _mm512_mul_ps(_mm512_loadu_ps(ap.add(base_k + 16)), q1));
            total = _mm512_fmadd_ps(prod, vs, total);
        }
    }
    let mut sum = _mm512_reduce_add_ps(total);
    if full_blocks * Q4_0_GROUP_SIZE < k {
        let rem_off = full_blocks * Q4_0_BLOCK_BYTES;
        let base_k = full_blocks * Q4_0_GROUP_SIZE;
        let scale = f16::from_le_bytes([b_row[rem_off], b_row[rem_off + 1]]).to_f32();
        let mut acc = 0.0f32;
        for p in 0..16 {
            let byte = b_row[rem_off + 2 + p];
            let c0 = base_k + 2 * p;
            if c0 < k {
                acc += a[c0] * (((byte & 0x0F) as i32 - 8) as f32);
            }
            if c0 + 1 < k {
                acc += a[c0 + 1] * ((((byte >> 4) & 0x0F) as i32 - 8) as f32);
            }
        }
        sum += acc * scale;
    }
    sum
}

#[target_feature(enable = "avx512f")]
unsafe fn tile4x4_q4_0_avx512(
    a_ptrs: [*const f32; 4],
    b_ptrs: [*const u8; 4],
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let full_blocks = k / Q4_0_GROUP_SIZE;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi32(8);

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    for blk in 0..full_blocks {
        let off = blk * Q4_0_BLOCK_BYTES;
        let base_k = blk * Q4_0_GROUP_SIZE;
        unsafe {
            let a0_lo = _mm512_loadu_ps(a_ptrs[0].add(base_k));
            let a0_hi = _mm512_loadu_ps(a_ptrs[0].add(base_k + 16));
            let a1_lo = _mm512_loadu_ps(a_ptrs[1].add(base_k));
            let a1_hi = _mm512_loadu_ps(a_ptrs[1].add(base_k + 16));
            let a2_lo = _mm512_loadu_ps(a_ptrs[2].add(base_k));
            let a2_hi = _mm512_loadu_ps(a_ptrs[2].add(base_k + 16));
            let a3_lo = _mm512_loadu_ps(a_ptrs[3].add(base_k));
            let a3_hi = _mm512_loadu_ps(a_ptrs[3].add(base_k + 16));

            macro_rules! accum_col {
                ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident, $acc3:ident) => {{
                    let bp = b_ptrs[$col].add(off);
                    let sc = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                    let vs = _mm512_set1_ps(sc);
                    let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                    let lo = _mm_and_si128(raw16, mask_lo);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                    let w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), bias8)), vs);
                    let w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), bias8)), vs);
                    $acc0 = _mm512_fmadd_ps(a0_lo, w0, _mm512_fmadd_ps(a0_hi, w1, $acc0));
                    $acc1 = _mm512_fmadd_ps(a1_lo, w0, _mm512_fmadd_ps(a1_hi, w1, $acc1));
                    $acc2 = _mm512_fmadd_ps(a2_lo, w0, _mm512_fmadd_ps(a2_hi, w1, $acc2));
                    $acc3 = _mm512_fmadd_ps(a3_lo, w0, _mm512_fmadd_ps(a3_hi, w1, $acc3));
                }};
            }

            accum_col!(0, c00, c10, c20, c30);
            accum_col!(1, c01, c11, c21, c31);
            accum_col!(2, c02, c12, c22, c32);
            accum_col!(3, c03, c13, c23, c33);
        }
    }

    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
    out[3] = [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)];
}

/// Unpack 4 rows of Q4_0 blocks ONCE per `dj` outer step into a tiny L1-resident interleaved buffer:
/// - `b_u8_interleaved`: `[n_pairs][4][64]` raw unsigned nibbles in `[0..15]`
/// - `b_sc_interleaved`: `[n_pairs][4][2]` f32 scales `[bs0, bs1]`
/// Amortizes Q4_0 nibble unpacking + f16->f32 conversion across ALL `M/4` activation tiles!
#[target_feature(enable = "avx512f,avx512bw,avx2")]
unsafe fn unpack_q4_0_4rows_avx512(
    b_ptrs: [*const u8; 4],
    n_pairs: usize,
    b_u8_interleaved: &mut [u8],
    b_sc_interleaved: &mut [[f32; 2]],
) {
    use std::arch::x86_64::*;
    let mask_lo256 = _mm256_set1_epi8(0x0F);
    let dst_u8 = b_u8_interleaved.as_mut_ptr();
    for p in 0..n_pairs {
        let off0 = (2 * p) * Q4_0_BLOCK_BYTES;
        let off1 = (2 * p + 1) * Q4_0_BLOCK_BYTES;
        for col in 0..4 {
            unsafe {
                let bp0 = b_ptrs[col].add(off0);
                let bp1 = b_ptrs[col].add(off1);
                _mm_prefetch::<_MM_HINT_T0>(bp0.add(144) as *const i8);
                let h0 = std::ptr::read_unaligned(bp0 as *const u16) as u32;
                let h1 = std::ptr::read_unaligned(bp1 as *const u16) as u32;
                let vf = _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_cvtsi32_si128((h0 | (h1 << 16)) as i32)));
                let mut sc_tmp = [0.0f32; 4];
                _mm_storeu_ps(sc_tmp.as_mut_ptr(), _mm512_castps512_ps128(vf));
                b_sc_interleaved[p * 4 + col] = [sc_tmp[0], sc_tmp[1]];
                let raw0 = _mm_loadu_si128(bp0.add(2) as *const __m128i);
                let raw1 = _mm_loadu_si128(bp1.add(2) as *const __m128i);
                let raw32 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
                let lo = _mm256_and_si256(raw32, mask_lo256);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo256);
                let u_lo = _mm256_unpacklo_epi8(lo, hi);
                let u_hi = _mm256_unpackhi_epi8(lo, hi);
                let blk0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                let blk1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(blk0), blk1, 1);
                _mm512_storeu_si512(dst_u8.add((p * 4 + col) * 64) as *mut __m512i, w_u8);
            }
        }
    }
}

/// Single-pass zero-scratch 1x4 Q4_0 AVX-512 VNNI GEMV (for baseline M=1 decode!).
/// Reads each Q4_0 row ONCE from DDR5 with software prefetch + hardware F16C scale convert,
/// bit-identical to `tile4x4_q4_0_avx512_vnni` & `dot1_q4_0_avx512_vnni`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn tile1x4_q4_0_avx512_vnni(
    a_ptr: *const i8,
    a_sc_ptr: *const f32,
    a_neg_ptr: *const i32,
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let mask_lo256 = _mm256_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut c0 = _mm512_setzero_ps();
    let mut c1 = _mm512_setzero_ps();
    let mut c2 = _mm512_setzero_ps();
    let mut c3 = _mm512_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc = _mm512_set1_ps(*a_sc_ptr.add(g));
            for half in 0..2 {
                let p = g * 2 + half;
                let b0 = p * 2;
                let off0 = b0 * Q4_0_BLOCK_BYTES;
                let off1 = (b0 + 1) * Q4_0_BLOCK_BYTES;
                let a0 = _mm512_loadu_si512(a_ptr.add(p * 64) as *const __m512i);
                let neg0 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptr.add(b0) as *const __m128i)),
                );

                macro_rules! col_q4 {
                    ($col:expr, $acc:ident) => {{
                        let bp0 = b_ptrs[$col].add(off0);
                        let bp1 = b_ptrs[$col].add(off1);
                        _mm_prefetch::<_MM_HINT_T0>(bp0.add(144) as *const i8);
                        let h0 = std::ptr::read_unaligned(bp0 as *const u16) as u32;
                        let h1 = std::ptr::read_unaligned(bp1 as *const u16) as u32;
                        let vb_sc = _mm512_permutexvar_ps(
                            perm01,
                            _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_cvtsi32_si128((h0 | (h1 << 16)) as i32))),
                        );
                        let raw0 = _mm_loadu_si128(bp0.add(2) as *const __m128i);
                        let raw1 = _mm_loadu_si128(bp1.add(2) as *const __m128i);
                        let raw32 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
                        let lo = _mm256_and_si256(raw32, mask_lo256);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo256);
                        let u_lo = _mm256_unpacklo_epi8(lo, hi);
                        let u_hi = _mm256_unpackhi_epi8(lo, hi);
                        let blk0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                        let blk1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                        let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(blk0), blk1, 1);
                        let dp = _mm512_dpbusd_epi32(neg0, w_u8, a0);
                        $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(asc, vb_sc), $acc);
                    }};
                }
                col_q4!(0, c0);
                col_q4!(1, c1);
                col_q4!(2, c2);
                col_q4!(3, c3);
            }
        }
    }
    *out = [
        _mm512_reduce_add_ps(c0),
        _mm512_reduce_add_ps(c1),
        _mm512_reduce_add_ps(c2),
        _mm512_reduce_add_ps(c3),
    ];
}

/// Single-pass zero-scratch 2x4 Q4_0 AVX-512 VNNI GEMM (for MTP K=1 verify!).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn tile2x4_q4_0_avx512_vnni(
    a_ptrs: [*const i8; 2],
    a_sc_ptrs: [*const f32; 2],
    a_neg_ptrs: [*const i32; 2],
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let mask_lo256 = _mm256_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc0 = _mm512_set1_ps(*a_sc_ptrs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_sc_ptrs[1].add(g));
            for half in 0..2 {
                let p = g * 2 + half;
                let b0 = p * 2;
                let off0 = b0 * Q4_0_BLOCK_BYTES;
                let off1 = (b0 + 1) * Q4_0_BLOCK_BYTES;
                let a0 = _mm512_loadu_si512(a_ptrs[0].add(p * 64) as *const __m512i);
                let a1 = _mm512_loadu_si512(a_ptrs[1].add(p * 64) as *const __m512i);
                let neg0 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[0].add(b0) as *const __m128i)),
                );
                let neg1 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[1].add(b0) as *const __m128i)),
                );

                macro_rules! col_q4 {
                    ($col:expr, $acc0:ident, $acc1:ident) => {{
                        let bp0 = b_ptrs[$col].add(off0);
                        let bp1 = b_ptrs[$col].add(off1);
                        _mm_prefetch::<_MM_HINT_T0>(bp0.add(144) as *const i8);
                        let h0 = std::ptr::read_unaligned(bp0 as *const u16) as u32;
                        let h1 = std::ptr::read_unaligned(bp1 as *const u16) as u32;
                        let vb_sc = _mm512_permutexvar_ps(
                            perm01,
                            _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_cvtsi32_si128((h0 | (h1 << 16)) as i32))),
                        );
                        let raw0 = _mm_loadu_si128(bp0.add(2) as *const __m128i);
                        let raw1 = _mm_loadu_si128(bp1.add(2) as *const __m128i);
                        let raw32 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
                        let lo = _mm256_and_si256(raw32, mask_lo256);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo256);
                        let u_lo = _mm256_unpacklo_epi8(lo, hi);
                        let u_hi = _mm256_unpackhi_epi8(lo, hi);
                        let blk0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                        let blk1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                        let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(blk0), blk1, 1);
                        let dp0 = _mm512_dpbusd_epi32(neg0, w_u8, a0);
                        $acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_mul_ps(asc0, vb_sc), $acc0);
                        let dp1 = _mm512_dpbusd_epi32(neg1, w_u8, a1);
                        $acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(asc1, vb_sc), $acc1);
                    }};
                }
                col_q4!(0, c00, c10);
                col_q4!(1, c01, c11);
                col_q4!(2, c02, c12);
                col_q4!(3, c03, c13);
            }
        }
    }
    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
}

/// Single-pass zero-scratch 3x4 Q4_0 AVX-512 VNNI GEMM (for MTP K=2 verify!).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn tile3x4_q4_0_avx512_vnni(
    a_ptrs: [*const i8; 3],
    a_sc_ptrs: [*const f32; 3],
    a_neg_ptrs: [*const i32; 3],
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mask_lo256 = _mm256_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc0 = _mm512_set1_ps(*a_sc_ptrs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_sc_ptrs[1].add(g));
            let asc2 = _mm512_set1_ps(*a_sc_ptrs[2].add(g));
            for half in 0..2 {
                let p = g * 2 + half;
                let b0 = p * 2;
                let off0 = b0 * Q4_0_BLOCK_BYTES;
                let off1 = (b0 + 1) * Q4_0_BLOCK_BYTES;
                let a0 = _mm512_loadu_si512(a_ptrs[0].add(p * 64) as *const __m512i);
                let a1 = _mm512_loadu_si512(a_ptrs[1].add(p * 64) as *const __m512i);
                let a2 = _mm512_loadu_si512(a_ptrs[2].add(p * 64) as *const __m512i);
                let neg0 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[0].add(b0) as *const __m128i)),
                );
                let neg1 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[1].add(b0) as *const __m128i)),
                );
                let neg2 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[2].add(b0) as *const __m128i)),
                );

                macro_rules! col_q4 {
                    ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident) => {{
                        let bp0 = b_ptrs[$col].add(off0);
                        let bp1 = b_ptrs[$col].add(off1);
                        _mm_prefetch::<_MM_HINT_T0>(bp0.add(144) as *const i8);
                        let h0 = std::ptr::read_unaligned(bp0 as *const u16) as u32;
                        let h1 = std::ptr::read_unaligned(bp1 as *const u16) as u32;
                        let vb_sc = _mm512_permutexvar_ps(
                            perm01,
                            _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_cvtsi32_si128((h0 | (h1 << 16)) as i32))),
                        );
                        let raw0 = _mm_loadu_si128(bp0.add(2) as *const __m128i);
                        let raw1 = _mm_loadu_si128(bp1.add(2) as *const __m128i);
                        let raw32 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
                        let lo = _mm256_and_si256(raw32, mask_lo256);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo256);
                        let u_lo = _mm256_unpacklo_epi8(lo, hi);
                        let u_hi = _mm256_unpackhi_epi8(lo, hi);
                        let blk0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                        let blk1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                        let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(blk0), blk1, 1);
                        let dp0 = _mm512_dpbusd_epi32(neg0, w_u8, a0);
                        $acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_mul_ps(asc0, vb_sc), $acc0);
                        let dp1 = _mm512_dpbusd_epi32(neg1, w_u8, a1);
                        $acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(asc1, vb_sc), $acc1);
                        let dp2 = _mm512_dpbusd_epi32(neg2, w_u8, a2);
                        $acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), _mm512_mul_ps(asc2, vb_sc), $acc2);
                    }};
                }
                col_q4!(0, c00, c10, c20);
                col_q4!(1, c01, c11, c21);
                col_q4!(2, c02, c12, c22);
                col_q4!(3, c03, c13, c23);
            }
        }
    }
    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
}

/// 4x4 Register-Blocked Q4_0 AVX-512 VNNI integer microkernel (64 MACs per `_mm512_dpbusd_epi32`!).
/// Uses group-128 `A_i8` scales (matching INT8 `gemm_q8`), `vpermps`/`vpermd` single-instruction
/// block-pair broadcasts, and pre-unpacked L1-resident `B` with ZERO heap allocs and ZERO spills!
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn tile4x4_q4_0_avx512_vnni(
    a_ptrs: [*const i8; 4],
    a_sc_ptrs: [*const f32; 4],
    a_neg_ptrs: [*const i32; 4],
    b_u8_interleaved: *const u8,
    b_sc_interleaved: *const [f32; 2],
    n_groups128: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;

    // Broadcast lane 0 to lanes [0..7] and lane 1 to lanes [8..15] in a SINGLE `vpermps`/`vpermd`!
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc0 = _mm512_set1_ps(*a_sc_ptrs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_sc_ptrs[1].add(g));
            let asc2 = _mm512_set1_ps(*a_sc_ptrs[2].add(g));
            let asc3 = _mm512_set1_ps(*a_sc_ptrs[3].add(g));

            for half in 0..2 {
                let p = g * 2 + half;
                let b0 = p * 2;
                let k_off = p * 64;

                let a0 = _mm512_loadu_si512(a_ptrs[0].add(k_off) as *const __m512i);
                let a1 = _mm512_loadu_si512(a_ptrs[1].add(k_off) as *const __m512i);
                let a2 = _mm512_loadu_si512(a_ptrs[2].add(k_off) as *const __m512i);
                let a3 = _mm512_loadu_si512(a_ptrs[3].add(k_off) as *const __m512i);

                let neg0 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[0].add(b0) as *const __m128i)),
                );
                let neg1 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[1].add(b0) as *const __m128i)),
                );
                let neg2 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[2].add(b0) as *const __m128i)),
                );
                let neg3 = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg_ptrs[3].add(b0) as *const __m128i)),
                );

                macro_rules! accum_col_vnni {
                    ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident, $acc3:ident) => {{
                        let idx = p * 4 + $col;
                        let w_u8 = _mm512_loadu_si512(b_u8_interleaved.add(idx * 64) as *const __m512i);
                        let bs_ptr = b_sc_interleaved.add(idx) as *const f32;
                        let vb_sc = _mm512_permutexvar_ps(
                            perm01,
                            _mm512_castps128_ps512(_mm_castsi128_ps(_mm_loadl_epi64(bs_ptr as *const __m128i))),
                        );

                        let dp0 = _mm512_dpbusd_epi32(neg0, w_u8, a0);
                        $acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_mul_ps(asc0, vb_sc), $acc0);

                        let dp1 = _mm512_dpbusd_epi32(neg1, w_u8, a1);
                        $acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(asc1, vb_sc), $acc1);

                        let dp2 = _mm512_dpbusd_epi32(neg2, w_u8, a2);
                        $acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), _mm512_mul_ps(asc2, vb_sc), $acc2);

                        let dp3 = _mm512_dpbusd_epi32(neg3, w_u8, a3);
                        $acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3), _mm512_mul_ps(asc3, vb_sc), $acc3);
                    }};
                }

                accum_col_vnni!(0, c00, c10, c20, c30);
                accum_col_vnni!(1, c01, c11, c21, c31);
                accum_col_vnni!(2, c02, c12, c22, c32);
                accum_col_vnni!(3, c03, c13, c23, c33);
            }
        }
    }

    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
    out[3] = [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)];
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn dot1_q4_0_avx512_vnni(
    a_i8: &[i8],
    a_sc: &[f32],
    a_neg: &[i32],
    b_row: &[u8],
    n_groups128: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo256 = _mm256_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut acc = _mm512_setzero_ps();
    let ap = a_i8.as_ptr();
    let bp_base = b_row.as_ptr();
    for g in 0..n_groups128 {
        let asc = _mm512_set1_ps(a_sc[g]);
        for half in 0..2 {
            let p = g * 2 + half;
            let b0 = 2 * p;
            let b1 = b0 + 1;
            let off0 = b0 * Q4_0_BLOCK_BYTES;
            let off1 = b1 * Q4_0_BLOCK_BYTES;
            unsafe {
                let av = _mm512_loadu_si512(ap.add(p * 64) as *const __m512i);
                let neg = _mm512_permutexvar_epi32(
                    perm01,
                    _mm512_castsi128_si512(_mm_loadl_epi64(a_neg.as_ptr().add(b0) as *const __m128i)),
                );
                let bp0 = bp_base.add(off0);
                let bp1 = bp_base.add(off1);
                let bs = [
                    f16::from_le_bytes([*bp0, *bp0.add(1)]).to_f32(),
                    f16::from_le_bytes([*bp1, *bp1.add(1)]).to_f32(),
                ];
                let vb_sc = _mm512_permutexvar_ps(
                    perm01,
                    _mm512_castps128_ps512(_mm_castsi128_ps(_mm_loadl_epi64(bs.as_ptr() as *const __m128i))),
                );
                let raw0 = _mm_loadu_si128(bp0.add(2) as *const __m128i);
                let raw1 = _mm_loadu_si128(bp1.add(2) as *const __m128i);
                let raw32 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
                let lo = _mm256_and_si256(raw32, mask_lo256);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo256);
                let u_lo = _mm256_unpacklo_epi8(lo, hi);
                let u_hi = _mm256_unpackhi_epi8(lo, hi);
                let blk0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                let blk1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(blk0), blk1, 1);
                let dp = _mm512_dpbusd_epi32(neg, w_u8, av);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(asc, vb_sc), acc);
            }
        }
    }
    _mm512_reduce_add_ps(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= len {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        }
        i += 16;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
    let mut sum: f32 = tmp.iter().sum();
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn dot_f32_avx512_pub(a: &[f32], b: &[f32]) -> f32 {
    unsafe { dot_f32_avx512(a, b) }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32_avx2_pub(a: &[f32], b: &[f32]) -> f32 {
    unsafe { dot_f32_avx2(a, b) }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn axpy_f32_avx512_pub(w: f32, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let vw = _mm512_set1_ps(w);
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let o0 = _mm512_loadu_ps(op.add(i));
            let o1 = _mm512_loadu_ps(op.add(i + 16));
            let x0 = _mm512_loadu_ps(xp.add(i));
            let x1 = _mm512_loadu_ps(xp.add(i + 16));
            _mm512_storeu_ps(op.add(i), _mm512_fmadd_ps(vw, x0, o0));
            _mm512_storeu_ps(op.add(i + 16), _mm512_fmadd_ps(vw, x1, o1));
        }
        i += 32;
    }
    while i + 16 <= len {
        unsafe {
            let o0 = _mm512_loadu_ps(op.add(i));
            let x0 = _mm512_loadu_ps(xp.add(i));
            _mm512_storeu_ps(op.add(i), _mm512_fmadd_ps(vw, x0, o0));
        }
        i += 16;
    }
    while i < len {
        out[i] += w * x[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy_f32_avx2_pub(w: f32, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let vw = _mm256_set1_ps(w);
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let o0 = _mm256_loadu_ps(op.add(i));
            let o1 = _mm256_loadu_ps(op.add(i + 8));
            let x0 = _mm256_loadu_ps(xp.add(i));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(vw, x0, o0));
            _mm256_storeu_ps(op.add(i + 8), _mm256_fmadd_ps(vw, x1, o1));
        }
        i += 16;
    }
    while i < len {
        out[i] += w * x[i];
        i += 1;
    }
}

/// Dynamic work-stealing N-block partitioning across `FastPool` (multiples of 16 floats = 64-byte cache line!).
/// Avoids WSL2/heterogeneous-boost straggler stalls while keeping atomic queue contention tiny (`<= 512` blocks).
fn run_blocked_n64(_m: usize, n: usize, c: &mut [f32], block_fn: impl Fn(usize, usize, *mut f32, usize) + Sync) {
    let nc: usize = if n <= 512 {
        16
    } else if n <= 2048 {
        32
    } else if n >= 32_768 {
        512
    } else {
        64
    };
    let n_blocks = (n + nc - 1) / nc;
    let c_addr = c.as_mut_ptr() as usize;

    crate::pool::parallel_for(n_blocks, |nb| {
        let n0 = nb * nc;
        let nr = (n - n0).min(nc);
        block_fn(n0, nr, c_addr as *mut f32, n);
    });
}

#[inline]
unsafe fn eval_q8_range_avx512(
    m: usize,
    k: usize,
    n_groups: usize,
    a_i8_ro: &[i8],
    a_sc_ro: &[f32],
    a_neg_ro: &[i32],
    b_q8: &[i8],
    scales: &[f32],
    n0: usize,
    nr: usize,
    c_dst: *mut f32, // points to col 0 of this chunk (i.e. `c_base.add(n0)` or local stack buf)
    ldc: usize,
) {
    let mut out4 = [[0.0f32; 4]; 4];
    let mut out3 = [[0.0f32; 4]; 3];
    let mut out2 = [[0.0f32; 4]; 2];
    let mut out1 = [0.0f32; 4];
    let neg_stride = n_groups * 16;
    let mut dj = 0usize;
    while dj + 4 <= nr {
        let b_ptrs = std::array::from_fn(|ci| unsafe { b_q8.as_ptr().add((n0 + dj + ci) * k) });
        let b_sc = std::array::from_fn(|ci| scales[n0 + dj + ci]);
        let mut m0 = 0usize;
        while m0 + 4 <= m {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
            let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * neg_stride) });
            unsafe {
                tile4x4_q8_grouped_avx512_vnni(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, b_sc, n_groups, &mut out4);
                for r in 0..4 {
                    std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
            m0 += 4;
        }
        let rem = m - m0;
        if rem == 3 {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
            let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * neg_stride) });
            unsafe {
                tile3x4_q8_singlepass_avx512_vnni(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, b_sc, n_groups, &mut out3);
                for r in 0..3 {
                    std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
        } else if rem == 2 {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
            let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * neg_stride) });
            unsafe {
                tile2x4_q8_singlepass_avx512_vnni(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, b_sc, n_groups, &mut out2);
                for r in 0..2 {
                    std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
        } else if rem == 1 {
            unsafe {
                tile1x4_q8_singlepass_avx512_vnni(
                    a_i8_ro.as_ptr().add(m0 * k),
                    a_sc_ro.as_ptr().add(m0 * n_groups),
                    a_neg_ro.as_ptr().add(m0 * neg_stride),
                    b_ptrs,
                    b_sc,
                    n_groups,
                    &mut out1,
                );
                std::ptr::copy_nonoverlapping(out1.as_ptr(), c_dst.add(m0 * ldc + dj), 4);
            }
        }
        dj += 4;
    }
    while dj < nr {
        let b_row = &b_q8[(n0 + dj) * k..(n0 + dj + 1) * k];
        let bsc = scales[n0 + dj];
        for m0 in 0..m {
            let val = unsafe {
                dot1_q8_grouped_vnni(
                    &a_i8_ro[m0 * k..(m0 + 1) * k],
                    &a_sc_ro[m0 * n_groups..(m0 + 1) * n_groups],
                    &a_neg_ro[m0 * neg_stride..(m0 + 1) * neg_stride],
                    b_row,
                    bsc,
                    n_groups,
                )
            };
            unsafe { *c_dst.add(m0 * ldc + dj) = val };
        }
        dj += 1;
    }
}

#[inline]
unsafe fn eval_q4_0_range_avx512(
    m: usize,
    k: usize,
    n_groups128: usize,
    n_blocks: usize,
    n_pairs: usize,
    row_bytes: usize,
    a_i8_ro: &[i8],
    a_sc_ro: &[f32],
    a_neg_ro: &[i32],
    b_q4: &[u8],
    n0: usize,
    nr: usize,
    c_dst: *mut f32,
    ldc: usize,
) {
    if m < 4 {
        let mut out3 = [[0.0f32; 4]; 3];
        let mut out2 = [[0.0f32; 4]; 2];
        let mut out1 = [0.0f32; 4];
        let mut dj = 0usize;
        while dj + 4 <= nr {
            let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
            if m == 1 {
                unsafe {
                    tile1x4_q4_0_avx512_vnni(
                        a_i8_ro.as_ptr(),
                        a_sc_ro.as_ptr(),
                        a_neg_ro.as_ptr(),
                        b_ptrs,
                        n_groups128,
                        &mut out1,
                    );
                    std::ptr::copy_nonoverlapping(out1.as_ptr(), c_dst.add(dj), 4);
                }
            } else if m == 2 {
                let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add(r * k) });
                let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add(r * n_groups128) });
                let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add(r * n_blocks) });
                unsafe {
                    tile2x4_q4_0_avx512_vnni(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out2);
                    for r in 0..2 {
                        std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_dst.add(r * ldc + dj), 4);
                    }
                }
            } else {
                let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add(r * k) });
                let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add(r * n_groups128) });
                let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add(r * n_blocks) });
                unsafe {
                    tile3x4_q4_0_avx512_vnni(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out3);
                    for r in 0..3 {
                        std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_dst.add(r * ldc + dj), 4);
                    }
                }
            }
            dj += 4;
        }
        while dj < nr {
            let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
            for m0 in 0..m {
                let val = unsafe {
                    dot1_q4_0_avx512_vnni(
                        &a_i8_ro[m0 * k..(m0 + 1) * k],
                        &a_sc_ro[m0 * n_groups128..(m0 + 1) * n_groups128],
                        &a_neg_ro[m0 * n_blocks..(m0 + 1) * n_blocks],
                        b_row,
                        n_groups128,
                    )
                };
                unsafe { *c_dst.add(m0 * ldc + dj) = val };
            }
            dj += 1;
        }
    } else {
        std::thread_local! {
            static Q4_UNPACK_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<[f32; 2]>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        Q4_UNPACK_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let (ref mut b_u8_buf, ref mut b_sc_buf) = *scratch;
            if b_u8_buf.len() < n_pairs * 4 * 64 {
                b_u8_buf.resize(n_pairs * 4 * 64, 0);
            }
            if b_sc_buf.len() < n_pairs * 4 {
                b_sc_buf.resize(n_pairs * 4, [0.0; 2]);
            }
            let mut out4 = [[0.0f32; 4]; 4];
            let mut dj = 0usize;
            while dj + 4 <= nr {
                let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
                unsafe { unpack_q4_0_4rows_avx512(b_ptrs, n_pairs, b_u8_buf, b_sc_buf) };
                let mut m0 = 0usize;
                while m0 + 4 <= m {
                    let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
                    let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups128) });
                    let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * n_blocks) });
                    unsafe {
                        tile4x4_q4_0_avx512_vnni(
                            a_ptrs,
                            a_sc_ptrs,
                            a_neg_ptrs,
                            b_u8_buf.as_ptr(),
                            b_sc_buf.as_ptr(),
                            n_groups128,
                            &mut out4,
                        );
                        for r in 0..4 {
                            std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                        }
                    }
                    m0 += 4;
                }
                let rem = m - m0;
                if rem > 0 {
                    // Reuse L1-resident `b_u8_buf` / `b_sc_buf` (ZERO re-unpacking for M = 5, 6, 7!)
                    let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r.min(rem - 1)) * k) });
                    let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r.min(rem - 1)) * n_groups128) });
                    let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r.min(rem - 1)) * n_blocks) });
                    unsafe {
                        tile4x4_q4_0_avx512_vnni(
                            a_ptrs,
                            a_sc_ptrs,
                            a_neg_ptrs,
                            b_u8_buf.as_ptr(),
                            b_sc_buf.as_ptr(),
                            n_groups128,
                            &mut out4,
                        );
                        for r in 0..rem {
                            std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                        }
                    }
                }
                dj += 4;
            }
            while dj < nr {
                let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
                for m0 in 0..m {
                    let val = unsafe {
                        dot1_q4_0_avx512_vnni(
                            &a_i8_ro[m0 * k..(m0 + 1) * k],
                            &a_sc_ro[m0 * n_groups128..(m0 + 1) * n_groups128],
                            &a_neg_ro[m0 * n_blocks..(m0 + 1) * n_blocks],
                            b_row,
                            n_groups128,
                        )
                    };
                    unsafe { *c_dst.add(m0 * ldc + dj) = val };
                }
                dj += 1;
            }
        });
    }
}

impl Backend for CpuAvx512Backend {
    fn name(&self) -> &'static str {
        if self.has_avx512_vnni {
            "cpu-avx512-vnni"
        } else if self.has_avx512f {
            "cpu-avx512"
        } else if self.has_avx2_fma {
            "cpu-avx2"
        } else {
            "cpu-scalar"
        }
    }

    fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
        if self.has_avx512f {
            run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                let mut m0 = 0usize;
                let mut out4 = [[0.0f32; 4]; 4];
                while m0 + 4 <= m {
                    let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                    let mut dj = 0usize;
                    while dj + 4 <= nr {
                        let b_ptrs = std::array::from_fn(|c_i| unsafe { b.as_ptr().add((n0 + dj + c_i) * k) });
                        unsafe {
                            tile4x4_f32_avx512(a_ptrs, b_ptrs, k, &mut out4);
                            for r in 0..4 {
                                std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                            }
                        }
                        dj += 4;
                    }
                    while dj < nr {
                        let b_row = &b[(n0 + dj) * k..(n0 + dj + 1) * k];
                        for r in 0..4 {
                            let val = unsafe { dot_f32_avx512(&a[(m0 + r) * k..(m0 + r + 1) * k], b_row) };
                            unsafe { *c_ptr.add((m0 + r) * ldc + n0 + dj) = val };
                        }
                        dj += 1;
                    }
                    m0 += 4;
                }
                while m0 < m {
                    let a_row = &a[m0 * k..(m0 + 1) * k];
                    for dj in 0..nr {
                        let val = unsafe { dot_f32_avx512(a_row, &b[(n0 + dj) * k..(n0 + dj + 1) * k]) };
                        unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
                    }
                    m0 += 1;
                }
            });
        } else if self.has_avx2_fma {
            avx2::gemm_f32_avx2(m, n, k, a, b, c);
        } else {
            ReferenceCpuBackend.gemm_f32(m, n, k, a, b, c)?;
        }
        Ok(())
    }

    fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b_f16.len() >= n * k && c.len() >= m * n);
        if self.has_avx512f {
            run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                let mut m0 = 0usize;
                let mut out4 = [[0.0f32; 4]; 4];
                while m0 + 4 <= m {
                    let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                    let mut dj = 0usize;
                    while dj + 4 <= nr {
                        let b_ptrs = std::array::from_fn(|c_i| unsafe { b_f16.as_ptr().add((n0 + dj + c_i) * k) });
                        unsafe {
                            tile4x4_f16_avx512(a_ptrs, b_ptrs, k, &mut out4);
                            for r in 0..4 {
                                std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                            }
                        }
                        dj += 4;
                    }
                    while dj < nr {
                        let b_row = &b_f16[(n0 + dj) * k..(n0 + dj + 1) * k];
                        for r in 0..4 {
                            let val = unsafe { dot_f16_avx512(&a[(m0 + r) * k..(m0 + r + 1) * k], b_row) };
                            unsafe { *c_ptr.add((m0 + r) * ldc + n0 + dj) = val };
                        }
                        dj += 1;
                    }
                    m0 += 4;
                }
                while m0 < m {
                    let a_ptr = unsafe { a.as_ptr().add(m0 * k) };
                    let a_row = &a[m0 * k..(m0 + 1) * k];
                    let mut dj = 0usize;
                    let mut out1 = [0.0f32; 4];
                    while dj + 4 <= nr {
                        let b_ptrs = std::array::from_fn(|c_i| unsafe { b_f16.as_ptr().add((n0 + dj + c_i) * k) });
                        unsafe {
                            tile1x4_f16_avx512(a_ptr, b_ptrs, k, &mut out1);
                            std::ptr::copy_nonoverlapping(out1.as_ptr(), c_ptr.add(m0 * ldc + n0 + dj), 4);
                        }
                        dj += 4;
                    }
                    while dj < nr {
                        let val = unsafe { dot_f16_avx512(a_row, &b_f16[(n0 + dj) * k..(n0 + dj + 1) * k]) };
                        unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
                        dj += 1;
                    }
                    m0 += 1;
                }
            });
        } else if self.has_avx2_fma && self.has_f16c {
            avx2::gemm_f16_avx2(m, n, k, a, b_f16, c);
        } else {
            ReferenceCpuBackend.gemm_f16(m, n, k, a, b_f16, c)?;
        }
        Ok(())
    }

    fn gemm_q8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_q8: &[i8],
        scales: &[f32],
        c: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() >= m * k && b_q8.len() >= n * k && scales.len() >= n && c.len() >= m * n);
        if self.has_avx512_vnni && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups = k / A8_GROUP_SIZE;
            let neg_stride = n_groups * 16;
            std::thread_local! {
                static Q8_QUANT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            Q8_QUANT_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let (ref mut a_i8, ref mut a_scales, ref mut a_neg) = *scratch;
                if a_i8.len() < m * k {
                    a_i8.resize(m * k, 0i8);
                }
                if a_scales.len() < m * n_groups {
                    a_scales.resize(m * n_groups, 0.0f32);
                }
                if a_neg.len() < m * neg_stride {
                    a_neg.resize(m * neg_stride, 0i32);
                }
                let a_i8_slice = &mut a_i8[..m * k];
                let a_sc_slice = &mut a_scales[..m * n_groups];
                let a_neg_slice = &mut a_neg[..m * neg_stride];

                if m * k < 131_072 || m < 16 {
                    for i in 0..m {
                        unsafe {
                            quant_row_q8_avx512(
                                a.as_ptr().add(i * k),
                                a_i8_slice.as_mut_ptr().add(i * k),
                                a_sc_slice.as_mut_ptr().add(i * n_groups),
                                a_neg_slice.as_mut_ptr().add(i * neg_stride),
                                n_groups,
                            );
                        }
                    }
                } else {
                    let a_i8_addr = a_i8_slice.as_mut_ptr() as usize;
                    let a_sc_addr = a_sc_slice.as_mut_ptr() as usize;
                    let a_neg_addr = a_neg_slice.as_mut_ptr() as usize;
                    let chunk_m = 8usize;
                    let n_chunks = (m + chunk_m - 1) / chunk_m;
                    crate::pool::parallel_for(n_chunks, |ci| {
                        let i0 = ci * chunk_m;
                        let i1 = (i0 + chunk_m).min(m);
                        for i in i0..i1 {
                            unsafe {
                                quant_row_q8_avx512(
                                    a.as_ptr().add(i * k),
                                    (a_i8_addr as *mut i8).add(i * k),
                                    (a_sc_addr as *mut f32).add(i * n_groups),
                                    (a_neg_addr as *mut i32).add(i * neg_stride),
                                    n_groups,
                                );
                            }
                        }
                    });
                }

                let a_i8_ro: &[i8] = &a_i8_slice[..];
                let a_sc_ro: &[f32] = &a_sc_slice[..];
                let a_neg_ro: &[i32] = &a_neg_slice[..];
                run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                    unsafe {
                        eval_q8_range_avx512(
                            m,
                            k,
                            n_groups,
                            a_i8_ro,
                            a_sc_ro,
                            a_neg_ro,
                            b_q8,
                            scales,
                            n0,
                            nr,
                            c_ptr.add(n0),
                            ldc,
                        );
                    }
                });
            });
        } else if self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            avx2::gemm_q8_avx2(m, n, k, a, b_q8, scales, c);
        } else {
            ReferenceCpuBackend.gemm_q8(m, n, k, a, b_q8, scales, c)?;
        }
        Ok(())
    }

    fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()> {
        let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_q4.len() >= n * row_bytes && c.len() >= m * n);
        if self.has_avx512_vnni && self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups128 = k / A8_GROUP_SIZE;
            let n_blocks = k / Q4_0_GROUP_SIZE;
            let n_pairs = k / 64;

            std::thread_local! {
                static Q4_QUANT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }

            Q4_QUANT_SCRATCH.with(|qcell| {
                let mut qscratch = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_scales, ref mut a_neg_sums) = *qscratch;
                if a_i8.len() < m * k {
                    a_i8.resize(m * k, 0i8);
                }
                if a_scales.len() < m * n_groups128 {
                    a_scales.resize(m * n_groups128, 0.0f32);
                }
                if a_neg_sums.len() < m * n_blocks {
                    a_neg_sums.resize(m * n_blocks, 0i32);
                }
                let a_i8_slice = &mut a_i8[..m * k];
                let a_sc_slice = &mut a_scales[..m * n_groups128];
                let a_neg_slice = &mut a_neg_sums[..m * n_blocks];

                if m * k < 65_536 || m < 16 {
                    for i in 0..m {
                        unsafe {
                            quant_row_q4_avx512(
                                a.as_ptr().add(i * k),
                                a_i8_slice.as_mut_ptr().add(i * k),
                                a_sc_slice.as_mut_ptr().add(i * n_groups128),
                                a_neg_slice.as_mut_ptr().add(i * n_blocks),
                                n_groups128,
                            );
                        }
                    }
                } else {
                    let a_i8_addr = a_i8_slice.as_mut_ptr() as usize;
                    let a_sc_addr = a_sc_slice.as_mut_ptr() as usize;
                    let a_neg_addr = a_neg_slice.as_mut_ptr() as usize;
                    let chunk_m = 8usize;
                    let n_chunks = (m + chunk_m - 1) / chunk_m;
                    crate::pool::parallel_for(n_chunks, |ci| {
                        let i0 = ci * chunk_m;
                        let i1 = (i0 + chunk_m).min(m);
                        for i in i0..i1 {
                            unsafe {
                                quant_row_q4_avx512(
                                    a.as_ptr().add(i * k),
                                    (a_i8_addr as *mut i8).add(i * k),
                                    (a_sc_addr as *mut f32).add(i * n_groups128),
                                    (a_neg_addr as *mut i32).add(i * n_blocks),
                                    n_groups128,
                                );
                            }
                        }
                    });
                }

                let a_i8_ro: &[i8] = &a_i8_slice[..];
                let a_sc_ro: &[f32] = &a_sc_slice[..];
                let a_neg_ro: &[i32] = &a_neg_slice[..];

                run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                    unsafe {
                        eval_q4_0_range_avx512(
                            m,
                            k,
                            n_groups128,
                            n_blocks,
                            n_pairs,
                            row_bytes,
                            a_i8_ro,
                            a_sc_ro,
                            a_neg_ro,
                            b_q4,
                            n0,
                            nr,
                            c_ptr.add(n0),
                            ldc,
                        );
                    }
                });
            });
        } else if self.has_avx512f && (k % Q4_0_GROUP_SIZE == 0) {
            run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                let mut out4 = [[0.0f32; 4]; 4];
                let mut dj = 0usize;
                while dj + 4 <= nr {
                    let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
                    let mut m0 = 0usize;
                    while m0 + 4 <= m {
                        let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                        unsafe {
                            tile4x4_q4_0_avx512(a_ptrs, b_ptrs, k, &mut out4);
                            for r in 0..4 {
                                std::ptr::copy_nonoverlapping(out4[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                            }
                        }
                        m0 += 4;
                    }
                    while m0 < m {
                        let a_row = &a[m0 * k..(m0 + 1) * k];
                        for ci in 0..4 {
                            let val = unsafe {
                                dot_q4_0_avx512(a_row, &b_q4[(n0 + dj + ci) * row_bytes..(n0 + dj + ci + 1) * row_bytes], k)
                            };
                            unsafe { *c_ptr.add(m0 * ldc + n0 + dj + ci) = val };
                        }
                        m0 += 1;
                    }
                    dj += 4;
                }
                while dj < nr {
                    let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
                    for m0 in 0..m {
                        let val = unsafe { dot_q4_0_avx512(&a[m0 * k..(m0 + 1) * k], b_row, k) };
                        unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
                    }
                    dj += 1;
                }
            });
        } else if self.has_avx2_fma && (k % Q4_0_GROUP_SIZE == 0) {
            avx2::gemm_q4_0_avx2(m, n, k, a, b_q4, c);
        } else {
            ReferenceCpuBackend.gemm_q4_0(m, n, k, a, b_q4, c)?;
        }
        Ok(())
    }

    /// 1-Barrier Fused Q4_0 `gate_proj + up_proj + GeGLU` (quantizes `A` ONCE, fuses GeGLU in L1 stack!)
    fn gemm_q4_0_dual_geglu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_gate: &[u8],
        b_up: &[u8],
        c: &mut [f32],
    ) -> Result<()> {
        let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_gate.len() >= n * row_bytes && b_up.len() >= n * row_bytes && c.len() >= m * n);
        if self.has_avx512_vnni && self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups128 = k / A8_GROUP_SIZE;
            let n_blocks = k / Q4_0_GROUP_SIZE;
            let n_pairs = k / 64;
            std::thread_local! {
                static Q4_DUAL_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            Q4_DUAL_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
                if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups128];
                let a_neg_s = &mut a_neg[..m * n_blocks];
                for i in 0..m {
                    unsafe {
                        quant_row_q4_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups128),
                            a_neg_s.as_mut_ptr().add(i * n_blocks),
                            n_groups128,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                    let mut g_stack = [0.0f32; 4 * 64];
                    let mut u_stack = [0.0f32; 4 * 64];
                    let mut g_heap = Vec::new();
                    let mut u_heap = Vec::new();
                    let mut off = 0usize;
                    while off < nr {
                        let ch = (nr - off).min(64);
                        let (g_buf, u_buf): (&mut [f32], &mut [f32]) = if m <= 4 {
                            (&mut g_stack[..m * ch], &mut u_stack[..m * ch])
                        } else {
                            if g_heap.len() < m * ch { g_heap.resize(m * ch, 0.0); }
                            if u_heap.len() < m * ch { u_heap.resize(m * ch, 0.0); }
                            (&mut g_heap[..m * ch], &mut u_heap[..m * ch])
                        };
                        unsafe {
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_gate, n0 + off, ch, g_buf.as_mut_ptr(), ch);
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_up, n0 + off, ch, u_buf.as_mut_ptr(), ch);
                            for r in 0..m {
                                let dst = c_ptr.add(r * ldc + n0 + off);
                                let gs = &g_buf[r * ch..(r + 1) * ch];
                                let us = &u_buf[r * ch..(r + 1) * ch];
                                for j in 0..ch {
                                    *dst.add(j) = crate::packed_cpu::fast_gelu_tanh_scalar(gs[j]) * us[j];
                                }
                            }
                        }
                        off += ch;
                    }
                });
            });
            return Ok(());
        } else if self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            avx2::gemm_q4_0_dual_geglu_avx2(m, n, k, a, b_gate, b_up, c);
            return Ok(());
        }
        let mut up = vec![0.0f32; m * n];
        self.gemm_q4_0(m, n, k, a, b_gate, c)?;
        self.gemm_q4_0(m, n, k, a, b_up, &mut up)?;
        for i in 0..(m * n) {
            c[i] = crate::packed_cpu::fast_gelu_tanh_scalar(c[i]) * up[i];
        }
        Ok(())
    }

    /// 1-Barrier Fused INT8 `gate_proj + up_proj + GeGLU`
    fn gemm_q8_dual_geglu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_gate: &[i8],
        sc_gate: &[f32],
        b_up: &[i8],
        sc_up: &[f32],
        c: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() >= m * k && b_gate.len() >= n * k && b_up.len() >= n * k && sc_gate.len() >= n && sc_up.len() >= n && c.len() >= m * n);
        if self.has_avx512_vnni && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups = k / A8_GROUP_SIZE;
            let neg_stride = n_groups * 16;
            std::thread_local! {
                static Q8_DUAL_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            Q8_DUAL_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
                if a_neg.len() < m * neg_stride { a_neg.resize(m * neg_stride, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups];
                let a_neg_s = &mut a_neg[..m * neg_stride];
                for i in 0..m {
                    unsafe {
                        quant_row_q8_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups),
                            a_neg_s.as_mut_ptr().add(i * neg_stride),
                            n_groups,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                run_blocked_n64(m, n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                    let mut g_stack = [0.0f32; 4 * 64];
                    let mut u_stack = [0.0f32; 4 * 64];
                    let mut g_heap = Vec::new();
                    let mut u_heap = Vec::new();
                    let mut off = 0usize;
                    while off < nr {
                        let ch = (nr - off).min(64);
                        let (g_buf, u_buf): (&mut [f32], &mut [f32]) = if m <= 4 {
                            (&mut g_stack[..m * ch], &mut u_stack[..m * ch])
                        } else {
                            if g_heap.len() < m * ch { g_heap.resize(m * ch, 0.0); }
                            if u_heap.len() < m * ch { u_heap.resize(m * ch, 0.0); }
                            (&mut g_heap[..m * ch], &mut u_heap[..m * ch])
                        };
                        unsafe {
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, b_gate, sc_gate, n0 + off, ch, g_buf.as_mut_ptr(), ch);
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, b_up, sc_up, n0 + off, ch, u_buf.as_mut_ptr(), ch);
                            for r in 0..m {
                                let dst = c_ptr.add(r * ldc + n0 + off);
                                let gs = &g_buf[r * ch..(r + 1) * ch];
                                let us = &u_buf[r * ch..(r + 1) * ch];
                                for j in 0..ch {
                                    *dst.add(j) = crate::packed_cpu::fast_gelu_tanh_scalar(gs[j]) * us[j];
                                }
                            }
                        }
                        off += ch;
                    }
                });
            });
            return Ok(());
        } else if self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            avx2::gemm_q8_dual_geglu_avx2(m, n, k, a, b_gate, sc_gate, b_up, sc_up, c);
            return Ok(());
        }
        let mut up = vec![0.0f32; m * n];
        self.gemm_q8(m, n, k, a, b_gate, sc_gate, c)?;
        self.gemm_q8(m, n, k, a, b_up, sc_up, &mut up)?;
        for i in 0..(m * n) {
            c[i] = crate::packed_cpu::fast_gelu_tanh_scalar(c[i]) * up[i];
        }
        Ok(())
    }

    /// 1-Barrier Fused Q4_0 `Q + K + V` projection (quantizes `normed` ONCE, 1 static parallel barrier!)
    fn gemm_q4_0_qkv(
        &self,
        m: usize,
        nq: usize,
        nk: usize,
        nv: usize,
        k: usize,
        a: &[f32],
        wq: &[u8],
        wk: &[u8],
        wv: &[u8],
        cq: &mut [f32],
        ck: &mut [f32],
        cv: &mut [f32],
    ) -> Result<()> {
        let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && cq.len() >= m * nq && ck.len() >= m * nk && cv.len() >= m * nv);
        if self.has_avx512_vnni && self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups128 = k / A8_GROUP_SIZE;
            let n_blocks = k / Q4_0_GROUP_SIZE;
            let n_pairs = k / 64;
            let n_tot = nq + nk + nv;
            std::thread_local! {
                static Q4_QKV_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            Q4_QKV_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
                if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups128];
                let a_neg_s = &mut a_neg[..m * n_blocks];
                for i in 0..m {
                    unsafe {
                        quant_row_q4_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups128),
                            a_neg_s.as_mut_ptr().add(i * n_blocks),
                            n_groups128,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                let cq_addr = cq.as_mut_ptr() as usize;
                let ck_addr = ck.as_mut_ptr() as usize;
                let cv_addr = cv.as_mut_ptr() as usize;
                let nc = 64usize;
                let n_blks = (n_tot + nc - 1) / nc;
                crate::pool::parallel_for(n_blks, |nb| {
                    let s0 = nb * nc;
                    let s1 = (s0 + nc).min(n_tot);
                    if s0 < nq && s1 > 0 {
                        let a0 = s0;
                        let a1 = s1.min(nq);
                        unsafe {
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wq, a0, a1 - a0, (cq_addr as *mut f32).add(a0), nq);
                        }
                    }
                    let qk = nq + nk;
                    if s0 < qk && s1 > nq {
                        let a0 = s0.max(nq) - nq;
                        let a1 = s1.min(qk) - nq;
                        unsafe {
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wk, a0, a1 - a0, (ck_addr as *mut f32).add(a0), nk);
                        }
                    }
                    if s1 > qk {
                        let a0 = s0.max(qk) - qk;
                        let a1 = s1 - qk;
                        unsafe {
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wv, a0, a1 - a0, (cv_addr as *mut f32).add(a0), nv);
                        }
                    }
                });
            });
            return Ok(());
        } else if self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            avx2::gemm_q4_0_qkv_avx2(m, nq, nk, nv, k, a, wq, wk, wv, cq, ck, cv);
            return Ok(());
        }
        self.gemm_q4_0(m, nq, k, a, wq, cq)?;
        self.gemm_q4_0(m, nk, k, a, wk, ck)?;
        self.gemm_q4_0(m, nv, k, a, wv, cv)?;
        Ok(())
    }

    /// 1-Barrier Fused INT8 `Q + K + V` projection
    fn gemm_q8_qkv(
        &self,
        m: usize,
        nq: usize,
        nk: usize,
        nv: usize,
        k: usize,
        a: &[f32],
        wq: &[i8],
        sq: &[f32],
        wk: &[i8],
        sk: &[f32],
        wv: &[i8],
        sv: &[f32],
        cq: &mut [f32],
        ck: &mut [f32],
        cv: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() >= m * k && cq.len() >= m * nq && ck.len() >= m * nk && cv.len() >= m * nv);
        if self.has_avx512_vnni && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups = k / A8_GROUP_SIZE;
            let neg_stride = n_groups * 16;
            let n_tot = nq + nk + nv;
            std::thread_local! {
                static Q8_QKV_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            Q8_QKV_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
                if a_neg.len() < m * neg_stride { a_neg.resize(m * neg_stride, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups];
                let a_neg_s = &mut a_neg[..m * neg_stride];
                for i in 0..m {
                    unsafe {
                        quant_row_q8_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups),
                            a_neg_s.as_mut_ptr().add(i * neg_stride),
                            n_groups,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                let cq_addr = cq.as_mut_ptr() as usize;
                let ck_addr = ck.as_mut_ptr() as usize;
                let cv_addr = cv.as_mut_ptr() as usize;
                let nc = 64usize;
                let n_blks = (n_tot + nc - 1) / nc;
                crate::pool::parallel_for(n_blks, |nb| {
                    let s0 = nb * nc;
                    let s1 = (s0 + nc).min(n_tot);
                    if s0 < nq && s1 > 0 {
                        let a0 = s0;
                        let a1 = s1.min(nq);
                        unsafe {
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, wq, sq, a0, a1 - a0, (cq_addr as *mut f32).add(a0), nq);
                        }
                    }
                    let qk = nq + nk;
                    if s0 < qk && s1 > nq {
                        let a0 = s0.max(nq) - nq;
                        let a1 = s1.min(qk) - nq;
                        unsafe {
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, wk, sk, a0, a1 - a0, (ck_addr as *mut f32).add(a0), nk);
                        }
                    }
                    if s1 > qk {
                        let a0 = s0.max(qk) - qk;
                        let a1 = s1 - qk;
                        unsafe {
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, wv, sv, a0, a1 - a0, (cv_addr as *mut f32).add(a0), nv);
                        }
                    }
                });
            });
            return Ok(());
        } else if self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            avx2::gemm_q8_qkv_avx2(m, nq, nk, nv, k, a, wq, sq, wk, sk, wv, sv, cq, ck, cv);
            return Ok(());
        }
        self.gemm_q8(m, nq, k, a, wq, sq, cq)?;
        self.gemm_q8(m, nk, k, a, wk, sk, ck)?;
        self.gemm_q8(m, nv, k, a, wv, sv, cv)?;
        Ok(())
    }

    fn gemm_q4_0_top2(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8]) -> Result<Vec<(u32, f32, f32)>> {
        let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_q4.len() >= n * row_bytes);
        if m >= 1 && m <= 12 && self.has_avx512_vnni && self.has_avx2_fma && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups128 = k / A8_GROUP_SIZE;
            let n_blocks = k / Q4_0_GROUP_SIZE;
            let n_pairs = k / 64;
            std::thread_local! {
                static Q4_TOP2_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            let out = Q4_TOP2_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
                if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups128];
                let a_neg_s = &mut a_neg[..m * n_blocks];
                for i in 0..m {
                    unsafe {
                        quant_row_q4_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups128),
                            a_neg_s.as_mut_ptr().add(i * n_blocks),
                            n_groups128,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                let max_t = crate::pool::global_pool().num_threads().max(1);
                let mut partials = vec![[(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12]; max_t];
                let p_addr = partials.as_mut_ptr() as usize;
                let n_blks = (n + 63) / 64;
                crate::pool::parallel_for_threads(n_blks, |tid, n_active| {
                    let b0 = (tid * n_blks) / n_active;
                    let b1 = ((tid + 1) * n_blks) / n_active;
                    let mut local = [(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12];
                    let mut tmp = [0.0f32; 12 * 64];
                    for nb in b0..b1 {
                        let s0 = nb * 64;
                        let ch = (n - s0).min(64);
                        unsafe {
                            eval_q4_0_range_avx512(m, k, n_groups128, n_blocks, n_pairs, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_q4, s0, ch, tmp.as_mut_ptr(), ch);
                        }
                        for r in 0..m {
                            let row = &tmp[r * ch..(r + 1) * ch];
                            let (mut bi, mut m1, mut m2) = local[r];
                            for (j, &v) in row.iter().enumerate() {
                                let idx = (s0 + j) as u32;
                                if v > m1 || (v == m1 && idx < bi) {
                                    m2 = m1;
                                    m1 = v;
                                    bi = idx;
                                } else if v > m2 {
                                    m2 = v;
                                }
                            }
                            local[r] = (bi, m1, m2);
                        }
                    }
                    unsafe { *(p_addr as *mut [(u32, f32, f32); 12]).add(tid) = local };
                });
                let mut res = vec![(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); m];
                for slot in &partials {
                    for r in 0..m {
                        let b = slot[r];
                        let a = res[r];
                        res[r] = if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                            (b.0, b.1, b.2.max(a.1))
                        } else {
                            (a.0, a.1, a.2.max(b.1))
                        };
                    }
                }
                res
            });
            return Ok(out);
        } else if self.has_avx2_fma {
            if let Some(res) = avx2::gemm_q4_0_top2_avx2(m, n, k, a, b_q4) {
                return Ok(res);
            }
        }
        let mut c = vec![0.0f32; m * n];
        self.gemm_q4_0(m, n, k, a, b_q4, &mut c)?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut idx1 = 0u32;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            for (i, &v) in c[r * n..(r + 1) * n].iter().enumerate() {
                if v > max1 { max2 = max1; max1 = v; idx1 = i as u32; } else if v > max2 { max2 = v; }
            }
            out.push((idx1, max1, max2));
        }
        Ok(out)
    }

    fn gemm_q8_top2(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_q8: &[i8],
        scales: &[f32],
    ) -> Result<Vec<(u32, f32, f32)>> {
        ensure!(a.len() >= m * k && b_q8.len() >= n * k && scales.len() >= n);
        if m >= 1 && m <= 12 && self.has_avx512_vnni && k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) {
            let n_groups = k / A8_GROUP_SIZE;
            let neg_stride = n_groups * 16;
            std::thread_local! {
                static Q8_TOP2_QUANT: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            let out = Q8_TOP2_QUANT.with(|qcell| {
                let mut qs = qcell.borrow_mut();
                let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *qs;
                if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
                if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
                if a_neg.len() < m * neg_stride { a_neg.resize(m * neg_stride, 0); }
                let a_i8_s = &mut a_i8[..m * k];
                let a_sc_s = &mut a_sc[..m * n_groups];
                let a_neg_s = &mut a_neg[..m * neg_stride];
                for i in 0..m {
                    unsafe {
                        quant_row_q8_avx512(
                            a.as_ptr().add(i * k),
                            a_i8_s.as_mut_ptr().add(i * k),
                            a_sc_s.as_mut_ptr().add(i * n_groups),
                            a_neg_s.as_mut_ptr().add(i * neg_stride),
                            n_groups,
                        );
                    }
                }
                let a_i8_ro: &[i8] = &a_i8_s[..];
                let a_sc_ro: &[f32] = &a_sc_s[..];
                let a_neg_ro: &[i32] = &a_neg_s[..];
                let max_t = crate::pool::global_pool().num_threads().max(1);
                let mut partials = vec![[(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12]; max_t];
                let p_addr = partials.as_mut_ptr() as usize;
                let n_blks = (n + 63) / 64;
                crate::pool::parallel_for_threads(n_blks, |tid, n_active| {
                    let b0 = (tid * n_blks) / n_active;
                    let b1 = ((tid + 1) * n_blks) / n_active;
                    let mut local = [(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12];
                    let mut tmp = [0.0f32; 12 * 64];
                    for nb in b0..b1 {
                        let s0 = nb * 64;
                        let ch = (n - s0).min(64);
                        unsafe {
                            eval_q8_range_avx512(m, k, n_groups, a_i8_ro, a_sc_ro, a_neg_ro, b_q8, scales, s0, ch, tmp.as_mut_ptr(), ch);
                        }
                        for r in 0..m {
                            let row = &tmp[r * ch..(r + 1) * ch];
                            let (mut bi, mut m1, mut m2) = local[r];
                            for (j, &v) in row.iter().enumerate() {
                                let idx = (s0 + j) as u32;
                                if v > m1 || (v == m1 && idx < bi) {
                                    m2 = m1;
                                    m1 = v;
                                    bi = idx;
                                } else if v > m2 {
                                    m2 = v;
                                }
                            }
                            local[r] = (bi, m1, m2);
                        }
                    }
                    unsafe { *(p_addr as *mut [(u32, f32, f32); 12]).add(tid) = local };
                });
                let mut res = vec![(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); m];
                for slot in &partials {
                    for r in 0..m {
                        let b = slot[r];
                        let a = res[r];
                        res[r] = if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                            (b.0, b.1, b.2.max(a.1))
                        } else {
                            (a.0, a.1, a.2.max(b.1))
                        };
                    }
                }
                res
            });
            return Ok(out);
        } else if self.has_avx2_fma {
            if let Some(res) = avx2::gemm_q8_top2_avx2(m, n, k, a, b_q8, scales) {
                return Ok(res);
            }
        }
        let mut c = vec![0.0f32; m * n];
        self.gemm_q8(m, n, k, a, b_q8, scales, &mut c)?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut idx1 = 0u32;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            for (i, &v) in c[r * n..(r + 1) * n].iter().enumerate() {
                if v > max1 { max2 = max1; max1 = v; idx1 = i as u32; } else if v > max2 { max2 = v; }
            }
            out.push((idx1, max1, max2));
        }
        Ok(out)
    }

    fn gemm_q3_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q3: &[u8], c: &mut [f32]) -> Result<()> {
        crate::q3_cpu::gemm_q3_0_cpu(m, n, k, a, b_q3, c, self.has_avx512_vnni)
    }

    fn gemm_q3_0_dual_geglu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_gate: &[u8],
        b_up: &[u8],
        c: &mut [f32],
    ) -> Result<()> {
        crate::q3_cpu::gemm_q3_0_dual_geglu_cpu(m, n, k, a, b_gate, b_up, c, self.has_avx512_vnni)
    }
}
