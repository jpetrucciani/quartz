//! 3x4 Register-Blocked AVX2 + FMA (+ F16C) microkernels for non-AVX-512 x86_64 CPUs
//! (AMD Zen 1/2/3, Intel Haswell through Alder/Raptor Lake, laptops & standard cloud VMs).
//!
//! Register budget (16 YMM registers on x86_64 AVX2):
//! - 12 YMM accumulators (`c00..c23`) + 3 A loads (`a0..a2`) + 1 B load = 16 YMMs exact (zero spills!).
//! - Group-128 signed INT8xINT8 uses `_mm256_abs_epi8(b)` + `_mm256_sign_epi8(a, b)` +
//!   `_mm256_maddubs_epi16` + `_mm256_madd_epi16`: 100% overflow-proof (`128*127*2 = 32512 < 32767`),
//!   zero `b_sums` overhead, and requires NO AVX-512 or AVX-VNNI!

use crate::{Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, pool};
use half::f16;

pub const A8_GROUP_SIZE: usize = 128;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        }
        i += 16;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile3x4_f32_avx2(
    a_ptrs: [*const f32; 3],
    b_ptrs: [*const f32; 4],
    k: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= k {
        unsafe {
            let a0 = _mm256_loadu_ps(a_ptrs[0].add(i));
            let a1 = _mm256_loadu_ps(a_ptrs[1].add(i));
            let a2 = _mm256_loadu_ps(a_ptrs[2].add(i));

            let b0 = _mm256_loadu_ps(b_ptrs[0].add(i));
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c20 = _mm256_fmadd_ps(a2, b0, c20);

            let b1 = _mm256_loadu_ps(b_ptrs[1].add(i));
            c01 = _mm256_fmadd_ps(a0, b1, c01);
            c11 = _mm256_fmadd_ps(a1, b1, c11);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let b2 = _mm256_loadu_ps(b_ptrs[2].add(i));
            c02 = _mm256_fmadd_ps(a0, b2, c02);
            c12 = _mm256_fmadd_ps(a1, b2, c12);
            c22 = _mm256_fmadd_ps(a2, b2, c22);

            let b3 = _mm256_loadu_ps(b_ptrs[3].add(i));
            c03 = _mm256_fmadd_ps(a0, b3, c03);
            c13 = _mm256_fmadd_ps(a1, b3, c13);
            c23 = _mm256_fmadd_ps(a2, b3, c23);
        }
        i += 8;
    }

    unsafe {
        out[0] = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
        out[1] = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
        out[2] = [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)];
    }
    while i < k {
        for r in 0..3 {
            let av = unsafe { *a_ptrs[r].add(i) };
            for c in 0..4 {
                out[r][c] += av * unsafe { *b_ptrs[c].add(i) };
            }
        }
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(a: &[f32], b_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let ap = a.as_ptr();
    let bp = b_f16.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
            let b1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i + 8) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), b0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), b1, acc1);
        }
        i += 16;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < len {
        sum += a[i] * f16::from_bits(b_f16[i]).to_f32();
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile3x4_f16_avx2(
    a_ptrs: [*const f32; 3],
    b_ptrs: [*const u16; 4],
    k: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= k {
        unsafe {
            let a0 = _mm256_loadu_ps(a_ptrs[0].add(i));
            let a1 = _mm256_loadu_ps(a_ptrs[1].add(i));
            let a2 = _mm256_loadu_ps(a_ptrs[2].add(i));

            let b0 = _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[0].add(i) as *const __m128i));
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c20 = _mm256_fmadd_ps(a2, b0, c20);

            let b1 = _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[1].add(i) as *const __m128i));
            c01 = _mm256_fmadd_ps(a0, b1, c01);
            c11 = _mm256_fmadd_ps(a1, b1, c11);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let b2 = _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[2].add(i) as *const __m128i));
            c02 = _mm256_fmadd_ps(a0, b2, c02);
            c12 = _mm256_fmadd_ps(a1, b2, c12);
            c22 = _mm256_fmadd_ps(a2, b2, c22);

            let b3 = _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[3].add(i) as *const __m128i));
            c03 = _mm256_fmadd_ps(a0, b3, c03);
            c13 = _mm256_fmadd_ps(a1, b3, c13);
            c23 = _mm256_fmadd_ps(a2, b3, c23);
        }
        i += 8;
    }

    unsafe {
        out[0] = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
        out[1] = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
        out[2] = [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)];
    }
    while i < k {
        for r in 0..3 {
            let av = unsafe { *a_ptrs[r].add(i) };
            for c in 0..4 {
                out[r][c] += av * f16::from_bits(unsafe { *b_ptrs[c].add(i) }).to_f32();
            }
        }
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile1x4_f16_avx2(a_ptr: *const f32, b_ptrs: [*const u16; 4], k: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    let mut c3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= k {
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[0].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[1].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[2].add(i + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(b_ptrs[3].add(i + 64) as *const i8);
            let a0 = _mm256_loadu_ps(a_ptr.add(i));
            c0 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[0].add(i) as *const __m128i)), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[1].add(i) as *const __m128i)), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[2].add(i) as *const __m128i)), c2);
            c3 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(b_ptrs[3].add(i) as *const __m128i)), c3);
        }
        i += 8;
    }
    unsafe {
        *out = [hsum256_ps(c0), hsum256_ps(c1), hsum256_ps(c2), hsum256_ps(c3)];
    }
    while i < k {
        let av = unsafe { *a_ptr.add(i) };
        for c in 0..4 {
            out[c] += av * f16::from_bits(unsafe { *b_ptrs[c].add(i) }).to_f32();
        }
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn quant_row_q8_avx2(src: *const f32, dst: *mut i8, sc_dst: *mut f32, n_groups: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let sign_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let mut vmax = _mm256_setzero_ps();
            for s in 0..16 {
                let v = _mm256_loadu_ps(src.add(base + s * 8));
                let av = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), sign_mask));
                vmax = _mm256_max_ps(vmax, av);
            }
            let hi = _mm256_extractf128_ps::<1>(vmax);
            let lo = _mm256_castps256_ps128(vmax);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
            let max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
            let sc = (max_abs / 127.0).max(1e-8);
            let vinv = _mm256_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            for blk in 0..4 {
                let off = base + blk * 32;
                let q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off)), vinv), v_min), v_max));
                let q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 8)), vinv), v_min), v_max));
                let q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 16)), vinv), v_min), v_max));
                let q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 24)), vinv), v_min), v_max));
                // Pack 4x i32x8 -> i8x32 in exact lane order!
                let p01 = _mm256_packs_epi32(q0, q1);
                let p23 = _mm256_packs_epi32(q2, q3);
                let p01 = _mm256_permute4x64_epi64::<0xD8>(p01);
                let p23 = _mm256_permute4x64_epi64::<0xD8>(p23);
                let p8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
                _mm256_storeu_si256(dst.add(off) as *mut __m256i, p8);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn quant_row_q4_avx2(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups128: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let sign_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    for g in 0..n_groups128 {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let mut vmax = _mm256_setzero_ps();
            for s in 0..16 {
                let v = _mm256_loadu_ps(src.add(base + s * 8));
                let av = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), sign_mask));
                vmax = _mm256_max_ps(vmax, av);
            }
            let hi = _mm256_extractf128_ps::<1>(vmax);
            let lo = _mm256_castps256_ps128(vmax);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
            let max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
            let sc = (max_abs / 127.0).max(1e-8);
            let vinv = _mm256_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let off = blk * Q4_0_GROUP_SIZE;
                let q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off)), vinv), v_min), v_max));
                let q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 8)), vinv), v_min), v_max));
                let q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 16)), vinv), v_min), v_max));
                let q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 24)), vinv), v_min), v_max));
                let s0123 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256::<1>(s0123));
                let s2 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
                *neg_dst.add(blk) = -_mm_cvtsi128_si32(s1);
                let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
                let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
                let p8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
                _mm256_storeu_si256(dst.add(off) as *mut __m256i, p8);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile1x4_q8_grouped_avx2(
    a_ptr: *const i8,
    a_sc_ptr: *const f32,
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut f0 = _mm256_setzero_ps();
    let mut f1 = _mm256_setzero_ps();
    let mut f2 = _mm256_setzero_ps();
    let mut f3 = _mm256_setzero_ps();
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs = _mm256_set1_ps(*a_sc_ptr.add(g));
            let a_0 = _mm256_loadu_si256(a_ptr.add(base) as *const __m256i);
            let a_1 = _mm256_loadu_si256(a_ptr.add(base + 32) as *const __m256i);
            let a_2 = _mm256_loadu_si256(a_ptr.add(base + 64) as *const __m256i);
            let a_3 = _mm256_loadu_si256(a_ptr.add(base + 96) as *const __m256i);

            macro_rules! col_q8 {
                ($col:expr, $acc:ident) => {{
                    let bp = b_ptrs[$col].add(base);
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(256));
                    let b0 = _mm256_loadu_si256(bp as *const __m256i);
                    let mut c = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(b0), _mm256_sign_epi8(a_0, b0)), ones16);
                    let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
                    c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(b1), _mm256_sign_epi8(a_1, b1)), ones16));
                    let b2 = _mm256_loadu_si256(bp.add(64) as *const __m256i);
                    c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(b2), _mm256_sign_epi8(a_2, b2)), ones16));
                    let b3 = _mm256_loadu_si256(bp.add(96) as *const __m256i);
                    c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(b3), _mm256_sign_epi8(a_3, b3)), ones16));
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c), vs, $acc);
                }};
            }
            col_q8!(0, f0);
            col_q8!(1, f1);
            col_q8!(2, f2);
            col_q8!(3, f3);
        }
    }
    unsafe {
        *out = [
            hsum256_ps(f0) * b_scales[0],
            hsum256_ps(f1) * b_scales[1],
            hsum256_ps(f2) * b_scales[2],
            hsum256_ps(f3) * b_scales[3],
        ];
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile2x4_q8_grouped_avx2(
    a_ptrs: [*const i8; 2],
    a_sc_ptrs: [*const f32; 2],
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut f00 = _mm256_setzero_ps();
    let mut f01 = _mm256_setzero_ps();
    let mut f02 = _mm256_setzero_ps();
    let mut f03 = _mm256_setzero_ps();
    let mut f10 = _mm256_setzero_ps();
    let mut f11 = _mm256_setzero_ps();
    let mut f12 = _mm256_setzero_ps();
    let mut f13 = _mm256_setzero_ps();
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        unsafe {
            let vs0 = _mm256_set1_ps(*a_sc_ptrs[0].add(g));
            let vs1 = _mm256_set1_ps(*a_sc_ptrs[1].add(g));
            macro_rules! col_q8 {
                ($col:expr, $acc0:ident, $acc1:ident) => {{
                    let mut c0 = _mm256_setzero_si256();
                    let mut c1 = _mm256_setzero_si256();
                    let bp = b_ptrs[$col];
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(base + 256));
                    for step in 0..4 {
                        let off = base + step * 32;
                        let b = _mm256_loadu_si256(bp.add(off) as *const __m256i);
                        let ba = _mm256_abs_epi8(b);
                        let a0 = _mm256_sign_epi8(_mm256_loadu_si256(a_ptrs[0].add(off) as *const __m256i), b);
                        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a0), ones16));
                        let a1 = _mm256_sign_epi8(_mm256_loadu_si256(a_ptrs[1].add(off) as *const __m256i), b);
                        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a1), ones16));
                    }
                    $acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c0), vs0, $acc0);
                    $acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c1), vs1, $acc1);
                }};
            }
            col_q8!(0, f00, f10);
            col_q8!(1, f01, f11);
            col_q8!(2, f02, f12);
            col_q8!(3, f03, f13);
        }
    }
    unsafe {
        out[0] = [
            hsum256_ps(f00) * b_scales[0],
            hsum256_ps(f01) * b_scales[1],
            hsum256_ps(f02) * b_scales[2],
            hsum256_ps(f03) * b_scales[3],
        ];
        out[1] = [
            hsum256_ps(f10) * b_scales[0],
            hsum256_ps(f11) * b_scales[1],
            hsum256_ps(f12) * b_scales[2],
            hsum256_ps(f13) * b_scales[3],
        ];
    }
}

/// Group-128 signed INT8xINT8 3x4 AVX2 microkernel (zero overflow, zero b_sums, zero in-loop hsum).
#[target_feature(enable = "avx2,fma")]
unsafe fn tile3x4_q8_grouped_avx2(
    a_ptrs: [*const i8; 3],
    a_scale_ptrs: [*const f32; 3],
    b_ptrs: [*const i8; 4],
    b_scales: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut f00 = _mm256_setzero_ps();
    let mut f01 = _mm256_setzero_ps();
    let mut f02 = _mm256_setzero_ps();
    let mut f03 = _mm256_setzero_ps();
    let mut f10 = _mm256_setzero_ps();
    let mut f11 = _mm256_setzero_ps();
    let mut f12 = _mm256_setzero_ps();
    let mut f13 = _mm256_setzero_ps();
    let mut f20 = _mm256_setzero_ps();
    let mut f21 = _mm256_setzero_ps();
    let mut f22 = _mm256_setzero_ps();
    let mut f23 = _mm256_setzero_ps();

    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        let vs0 = _mm256_set1_ps(unsafe { *a_scale_ptrs[0].add(g) });
        let vs1 = _mm256_set1_ps(unsafe { *a_scale_ptrs[1].add(g) });
        let vs2 = _mm256_set1_ps(unsafe { *a_scale_ptrs[2].add(g) });

        macro_rules! accum_col {
            ($col:expr, $f0:ident, $f1:ident, $f2:ident) => {{
                let mut c0 = _mm256_setzero_si256();
                let mut c1 = _mm256_setzero_si256();
                let mut c2 = _mm256_setzero_si256();
                let bp = b_ptrs[$col];
                // 4 steps x 32 bytes = 128 elements per group
                for step in 0..4 {
                    let off = base + step * 32;
                    let b = _mm256_loadu_si256(bp.add(off) as *const __m256i);
                    let ba = _mm256_abs_epi8(b);

                    let a0 = _mm256_sign_epi8(_mm256_loadu_si256(a_ptrs[0].add(off) as *const __m256i), b);
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a0), ones16));

                    let a1 = _mm256_sign_epi8(_mm256_loadu_si256(a_ptrs[1].add(off) as *const __m256i), b);
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a1), ones16));

                    let a2 = _mm256_sign_epi8(_mm256_loadu_si256(a_ptrs[2].add(off) as *const __m256i), b);
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a2), ones16));
                }
                $f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c0), vs0, $f0);
                $f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c1), vs1, $f1);
                $f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c2), vs2, $f2);
            }};
        }

        unsafe {
            accum_col!(0, f00, f10, f20);
            accum_col!(1, f01, f11, f21);
            accum_col!(2, f02, f12, f22);
            accum_col!(3, f03, f13, f23);
        }
    }

    let raw = unsafe {
        [
            [hsum256_ps(f00), hsum256_ps(f01), hsum256_ps(f02), hsum256_ps(f03)],
            [hsum256_ps(f10), hsum256_ps(f11), hsum256_ps(f12), hsum256_ps(f13)],
            [hsum256_ps(f20), hsum256_ps(f21), hsum256_ps(f22), hsum256_ps(f23)],
        ]
    };
    for r in 0..3 {
        for c in 0..4 {
            out[r][c] = raw[r][c] * b_scales[c];
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot1_q8_grouped_avx2(
    a_i8: &[i8],
    a_scales_row: &[f32],
    b_q8: &[i8],
    b_scale: f32,
    n_groups: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let ap = a_i8.as_ptr();
    let bp = b_q8.as_ptr();
    let mut f = _mm256_setzero_ps();
    for g in 0..n_groups {
        let base = g * A8_GROUP_SIZE;
        let mut c = _mm256_setzero_si256();
        for step in 0..4 {
            let off = base + step * 32;
            unsafe {
                let b = _mm256_loadu_si256(bp.add(off) as *const __m256i);
                let ba = _mm256_abs_epi8(b);
                let a = _mm256_sign_epi8(_mm256_loadu_si256(ap.add(off) as *const __m256i), b);
                c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_maddubs_epi16(ba, a), ones16));
            }
        }
        f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c), _mm256_set1_ps(a_scales_row[g]), f);
    }
    unsafe { hsum256_ps(f) * b_scale }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_avx2(a: &[f32], b_row: &[u8], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let full_blocks = k / Q4_0_GROUP_SIZE;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi32(8);
    let ap = a.as_ptr();
    let mut total = _mm256_setzero_ps();

    for blk in 0..full_blocks {
        let off = blk * Q4_0_BLOCK_BYTES;
        let base_k = blk * Q4_0_GROUP_SIZE;
        let sc = f16::from_le_bytes([b_row[off], b_row[off + 1]]).to_f32();
        let vs = _mm256_set1_ps(sc);
        unsafe {
            let raw16 = _mm_loadu_si128(b_row.as_ptr().add(off + 2) as *const __m128i);
            let lo = _mm_and_si128(raw16, mask_lo);
            let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
            let u0 = _mm_unpacklo_epi8(lo, hi); // bytes 0..15
            let u1 = _mm_unpackhi_epi8(lo, hi); // bytes 16..31

            let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u0), bias8));
            let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(u0)), bias8));
            let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u1), bias8));
            let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(u1)), bias8));

            let mut p = _mm256_mul_ps(_mm256_loadu_ps(ap.add(base_k)), q0);
            p = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(base_k + 8)), q1, p);
            p = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(base_k + 16)), q2, p);
            p = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(base_k + 24)), q3, p);
            total = _mm256_fmadd_ps(p, vs, total);
        }
    }
    unsafe { hsum256_ps(total) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile3x4_q4_0_avx2(
    a_ptrs: [*const f32; 3],
    b_ptrs: [*const u8; 4],
    k: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let full_blocks = k / Q4_0_GROUP_SIZE;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi32(8);

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    for blk in 0..full_blocks {
        let off = blk * Q4_0_BLOCK_BYTES;
        let base_k = blk * Q4_0_GROUP_SIZE;

        macro_rules! accum_col {
            ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident) => {{
                let bp = b_ptrs[$col].add(off);
                let sc = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                let vs = _mm256_set1_ps(sc);
                let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                let lo = _mm_and_si128(raw16, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                let u0 = _mm_unpacklo_epi8(lo, hi);
                let u1 = _mm_unpackhi_epi8(lo, hi);

                let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u0), bias8)), vs);
                $acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[0].add(base_k)), w0, $acc0);
                $acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[1].add(base_k)), w0, $acc1);
                $acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[2].add(base_k)), w0, $acc2);

                let w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(u0)), bias8)), vs);
                $acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[0].add(base_k + 8)), w1, $acc0);
                $acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[1].add(base_k + 8)), w1, $acc1);
                $acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[2].add(base_k + 8)), w1, $acc2);

                let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u1), bias8)), vs);
                $acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[0].add(base_k + 16)), w2, $acc0);
                $acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[1].add(base_k + 16)), w2, $acc1);
                $acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[2].add(base_k + 16)), w2, $acc2);

                let w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(u1)), bias8)), vs);
                $acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[0].add(base_k + 24)), w3, $acc0);
                $acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[1].add(base_k + 24)), w3, $acc1);
                $acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[2].add(base_k + 24)), w3, $acc2);
            }};
        }

        unsafe {
            accum_col!(0, c00, c10, c20);
            accum_col!(1, c01, c11, c21);
            accum_col!(2, c02, c12, c22);
            accum_col!(3, c03, c13, c23);
        }
    }

    unsafe {
        out[0] = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
        out[1] = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
        out[2] = [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)];
    }
}

/// Integer `_mm256_maddubs_epi16` Q4_0 x Q8_0 AVX2 kernels (1x4, 2x4, 3x4, dot1)!
/// 32 MACs in 2 integer instructions, zero overflow (`15*127*2 = 3810 << 32767`),
/// 100% bit-identical across M=1, 2, 3, 4!
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile1x4_q4_0_i8_avx2(
    a_ptr: *const i8,
    a_sc_ptr: *const f32,
    a_neg_ptr: *const i32,
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    let mut c3 = _mm256_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc = *a_sc_ptr.add(g);
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let off = blk * Q4_0_BLOCK_BYTES;
                let a0 = _mm256_loadu_si256(a_ptr.add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let neg0 = _mm256_set1_epi32(*a_neg_ptr.add(blk));

                macro_rules! col_q4 {
                    ($col:expr, $acc:ident) => {{
                        let bp = b_ptrs[$col].add(off);
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(144) as *const i8);
                        let h = std::ptr::read_unaligned(bp as *const u16) as i32;
                        let bsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
                        let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                        let lo = _mm_and_si128(raw16, mask_lo);
                        let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                        let u0 = _mm_unpacklo_epi8(lo, hi);
                        let u1 = _mm_unpackhi_epi8(lo, hi);
                        let w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
                        let dp = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a0), ones16), neg0);
                        $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(asc * bsc), $acc);
                    }};
                }
                col_q4!(0, c0);
                col_q4!(1, c1);
                col_q4!(2, c2);
                col_q4!(3, c3);
            }
        }
    }
    unsafe {
        *out = [hsum256_ps(c0), hsum256_ps(c1), hsum256_ps(c2), hsum256_ps(c3)];
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile2x4_q4_0_i8_avx2(
    a_ptrs: [*const i8; 2],
    a_sc_ptrs: [*const f32; 2],
    a_neg_ptrs: [*const i32; 2],
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc0 = *a_sc_ptrs[0].add(g);
            let asc1 = *a_sc_ptrs[1].add(g);
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let off = blk * Q4_0_BLOCK_BYTES;
                let a0 = _mm256_loadu_si256(a_ptrs[0].add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let a1 = _mm256_loadu_si256(a_ptrs[1].add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let neg0 = _mm256_set1_epi32(*a_neg_ptrs[0].add(blk));
                let neg1 = _mm256_set1_epi32(*a_neg_ptrs[1].add(blk));

                macro_rules! col_q4 {
                    ($col:expr, $acc0:ident, $acc1:ident) => {{
                        let bp = b_ptrs[$col].add(off);
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(144) as *const i8);
                        let h = std::ptr::read_unaligned(bp as *const u16) as i32;
                        let bsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
                        let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                        let lo = _mm_and_si128(raw16, mask_lo);
                        let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                        let u0 = _mm_unpacklo_epi8(lo, hi);
                        let u1 = _mm_unpackhi_epi8(lo, hi);
                        let w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
                        let dp0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a0), ones16), neg0);
                        $acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0), _mm256_set1_ps(asc0 * bsc), $acc0);
                        let dp1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a1), ones16), neg1);
                        $acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1), _mm256_set1_ps(asc1 * bsc), $acc1);
                    }};
                }
                col_q4!(0, c00, c10);
                col_q4!(1, c01, c11);
                col_q4!(2, c02, c12);
                col_q4!(3, c03, c13);
            }
        }
    }
    unsafe {
        out[0] = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
        out[1] = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile3x4_q4_0_i8_avx2(
    a_ptrs: [*const i8; 3],
    a_sc_ptrs: [*const f32; 3],
    a_neg_ptrs: [*const i32; 3],
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    for g in 0..n_groups128 {
        unsafe {
            let asc0 = *a_sc_ptrs[0].add(g);
            let asc1 = *a_sc_ptrs[1].add(g);
            let asc2 = *a_sc_ptrs[2].add(g);
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let off = blk * Q4_0_BLOCK_BYTES;
                let a0 = _mm256_loadu_si256(a_ptrs[0].add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let a1 = _mm256_loadu_si256(a_ptrs[1].add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let a2 = _mm256_loadu_si256(a_ptrs[2].add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let neg0 = _mm256_set1_epi32(*a_neg_ptrs[0].add(blk));
                let neg1 = _mm256_set1_epi32(*a_neg_ptrs[1].add(blk));
                let neg2 = _mm256_set1_epi32(*a_neg_ptrs[2].add(blk));

                macro_rules! col_q4 {
                    ($col:expr, $acc0:ident, $acc1:ident, $acc2:ident) => {{
                        let bp = b_ptrs[$col].add(off);
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(144) as *const i8);
                        let h = std::ptr::read_unaligned(bp as *const u16) as i32;
                        let bsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
                        let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                        let lo = _mm_and_si128(raw16, mask_lo);
                        let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                        let u0 = _mm_unpacklo_epi8(lo, hi);
                        let u1 = _mm_unpackhi_epi8(lo, hi);
                        let w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
                        let dp0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a0), ones16), neg0);
                        $acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0), _mm256_set1_ps(asc0 * bsc), $acc0);
                        let dp1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a1), ones16), neg1);
                        $acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1), _mm256_set1_ps(asc1 * bsc), $acc1);
                        let dp2 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a2), ones16), neg2);
                        $acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp2), _mm256_set1_ps(asc2 * bsc), $acc2);
                    }};
                }
                col_q4!(0, c00, c10, c20);
                col_q4!(1, c01, c11, c21);
                col_q4!(2, c02, c12, c22);
                col_q4!(3, c03, c13, c23);
            }
        }
    }
    unsafe {
        out[0] = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
        out[1] = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
        out[2] = [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)];
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_q4_0_i8_avx2(
    a_i8: &[i8],
    a_sc: &[f32],
    a_neg: &[i32],
    b_row: &[u8],
    n_groups128: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let ap = a_i8.as_ptr();
    let bp_base = b_row.as_ptr();
    for g in 0..n_groups128 {
        let asc = a_sc[g];
        for sub in 0..4 {
            let blk = g * 4 + sub;
            let off = blk * Q4_0_BLOCK_BYTES;
            unsafe {
                let a0 = _mm256_loadu_si256(ap.add(blk * Q4_0_GROUP_SIZE) as *const __m256i);
                let neg0 = _mm256_set1_epi32(a_neg[blk]);
                let bp = bp_base.add(off);
                let h = std::ptr::read_unaligned(bp as *const u16) as i32;
                let bsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
                let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
                let lo = _mm_and_si128(raw16, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                let u0 = _mm_unpacklo_epi8(lo, hi);
                let u1 = _mm_unpackhi_epi8(lo, hi);
                let w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
                let dp = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a0), ones16), neg0);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(asc * bsc), acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

fn run_blocked_avx2(n: usize, c: &mut [f32], block_fn: impl Fn(usize, usize, *mut f32, usize) + Sync) {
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
    pool::parallel_for(n_blocks, |nb| {
        let n0 = nb * nc;
        let nr = (n - n0).min(nc);
        block_fn(n0, nr, c_addr as *mut f32, n);
    });
}

#[inline]
unsafe fn eval_q8_range_avx2(
    m: usize,
    k: usize,
    n_groups: usize,
    a_i8_ro: &[i8],
    a_sc_ro: &[f32],
    b_q8: &[i8],
    scales: &[f32],
    n0: usize,
    nr: usize,
    c_dst: *mut f32,
    ldc: usize,
) {
    let mut out3 = [[0.0f32; 4]; 3];
    let mut out2 = [[0.0f32; 4]; 2];
    let mut out1 = [0.0f32; 4];
    let mut dj = 0usize;
    while dj + 4 <= nr {
        let b_ptrs = std::array::from_fn(|ci| unsafe { b_q8.as_ptr().add((n0 + dj + ci) * k) });
        let b_sc = std::array::from_fn(|ci| scales[n0 + dj + ci]);
        let mut m0 = 0usize;
        while m0 + 3 <= m {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
            unsafe {
                tile3x4_q8_grouped_avx2(a_ptrs, a_sc_ptrs, b_ptrs, b_sc, n_groups, &mut out3);
                for r in 0..3 {
                    std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
            m0 += 3;
        }
        let rem = m - m0;
        if rem == 2 {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
            unsafe {
                tile2x4_q8_grouped_avx2(a_ptrs, a_sc_ptrs, b_ptrs, b_sc, n_groups, &mut out2);
                for r in 0..2 {
                    std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
        } else if rem == 1 {
            unsafe {
                tile1x4_q8_grouped_avx2(
                    a_i8_ro.as_ptr().add(m0 * k),
                    a_sc_ro.as_ptr().add(m0 * n_groups),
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
                dot1_q8_grouped_avx2(
                    &a_i8_ro[m0 * k..(m0 + 1) * k],
                    &a_sc_ro[m0 * n_groups..(m0 + 1) * n_groups],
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
unsafe fn eval_q4_0_range_avx2(
    m: usize,
    k: usize,
    n_groups128: usize,
    n_blocks: usize,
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
    let mut out3 = [[0.0f32; 4]; 3];
    let mut out2 = [[0.0f32; 4]; 2];
    let mut out1 = [0.0f32; 4];
    let mut dj = 0usize;
    while dj + 4 <= nr {
        let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
        let mut m0 = 0usize;
        while m0 + 3 <= m {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups128) });
            let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * n_blocks) });
            unsafe {
                tile3x4_q4_0_i8_avx2(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out3);
                for r in 0..3 {
                    std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
            m0 += 3;
        }
        let rem = m - m0;
        if rem == 2 {
            let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
            let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups128) });
            let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * n_blocks) });
            unsafe {
                tile2x4_q4_0_i8_avx2(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out2);
                for r in 0..2 {
                    std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_dst.add((m0 + r) * ldc + dj), 4);
                }
            }
        } else if rem == 1 {
            unsafe {
                tile1x4_q4_0_i8_avx2(
                    a_i8_ro.as_ptr().add(m0 * k),
                    a_sc_ro.as_ptr().add(m0 * n_groups128),
                    a_neg_ro.as_ptr().add(m0 * n_blocks),
                    b_ptrs,
                    n_groups128,
                    &mut out1,
                );
                std::ptr::copy_nonoverlapping(out1.as_ptr(), c_dst.add(m0 * ldc + dj), 4);
            }
        }
        dj += 4;
    }
    while dj < nr {
        let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
        for m0 in 0..m {
            let val = unsafe {
                dot1_q4_0_i8_avx2(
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
}

pub fn gemm_f32_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
        let mut out3 = [[0.0f32; 4]; 3];
        let mut dj = 0usize;
        while dj + 4 <= nr {
            let b_ptrs = std::array::from_fn(|ci| unsafe { b.as_ptr().add((n0 + dj + ci) * k) });
            let mut m0 = 0usize;
            while m0 + 3 <= m {
                let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                unsafe {
                    tile3x4_f32_avx2(a_ptrs, b_ptrs, k, &mut out3);
                    for r in 0..3 {
                        std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                    }
                }
                m0 += 3;
            }
            while m0 < m {
                let a_row = &a[m0 * k..(m0 + 1) * k];
                for ci in 0..4 {
                    let val = unsafe { dot_f32_avx2(a_row, &b[(n0 + dj + ci) * k..(n0 + dj + ci + 1) * k]) };
                    unsafe { *c_ptr.add(m0 * ldc + n0 + dj + ci) = val };
                }
                m0 += 1;
            }
            dj += 4;
        }
        while dj < nr {
            let b_row = &b[(n0 + dj) * k..(n0 + dj + 1) * k];
            for m0 in 0..m {
                let val = unsafe { dot_f32_avx2(&a[m0 * k..(m0 + 1) * k], b_row) };
                unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
            }
            dj += 1;
        }
    });
}

pub fn gemm_f16_avx2(m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) {
    run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
        let mut out3 = [[0.0f32; 4]; 3];
        let mut out1 = [0.0f32; 4];
        let mut dj = 0usize;
        while dj + 4 <= nr {
            let b_ptrs = std::array::from_fn(|ci| unsafe { b_f16.as_ptr().add((n0 + dj + ci) * k) });
            let mut m0 = 0usize;
            while m0 + 3 <= m {
                let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                unsafe {
                    tile3x4_f16_avx2(a_ptrs, b_ptrs, k, &mut out3);
                    for r in 0..3 {
                        std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                    }
                }
                m0 += 3;
            }
            while m0 < m {
                unsafe {
                    tile1x4_f16_avx2(a.as_ptr().add(m0 * k), b_ptrs, k, &mut out1);
                    std::ptr::copy_nonoverlapping(out1.as_ptr(), c_ptr.add(m0 * ldc + n0 + dj), 4);
                }
                m0 += 1;
            }
            dj += 4;
        }
        while dj < nr {
            let b_row = &b_f16[(n0 + dj) * k..(n0 + dj + 1) * k];
            for m0 in 0..m {
                let val = unsafe { dot_f16_avx2(&a[m0 * k..(m0 + 1) * k], b_row) };
                unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
            }
            dj += 1;
        }
    });
}

pub fn gemm_q8_avx2(m: usize, n: usize, k: usize, a: &[f32], b_q8: &[i8], scales: &[f32], c: &mut [f32]) {
    let n_groups = k / A8_GROUP_SIZE;
    std::thread_local! {
        static AVX2_Q8_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    AVX2_Q8_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_scales) = *scratch;
        if a_i8.len() < m * k {
            a_i8.resize(m * k, 0i8);
        }
        if a_scales.len() < m * n_groups {
            a_scales.resize(m * n_groups, 0.0f32);
        }
        let a_i8_slice = &mut a_i8[..m * k];
        let a_sc_slice = &mut a_scales[..m * n_groups];

        if m * k < 131_072 || m < 16 {
            for i in 0..m {
                unsafe {
                    quant_row_q8_avx2(
                        a.as_ptr().add(i * k),
                        a_i8_slice.as_mut_ptr().add(i * k),
                        a_sc_slice.as_mut_ptr().add(i * n_groups),
                        n_groups,
                    );
                }
            }
        } else {
            let a_addr = a_i8_slice.as_mut_ptr() as usize;
            let sc_addr = a_sc_slice.as_mut_ptr() as usize;
            let chunk_m = 8usize;
            let n_chunks = (m + chunk_m - 1) / chunk_m;
            pool::parallel_for(n_chunks, |ci| {
                let i0 = ci * chunk_m;
                let i1 = (i0 + chunk_m).min(m);
                for i in i0..i1 {
                    unsafe {
                        quant_row_q8_avx2(
                            a.as_ptr().add(i * k),
                            (a_addr as *mut i8).add(i * k),
                            (sc_addr as *mut f32).add(i * n_groups),
                            n_groups,
                        );
                    }
                }
            });
        }

        let a_i8_ro: &[i8] = &a_i8_slice[..];
        let a_sc_ro: &[f32] = &a_sc_slice[..];
        run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
            let mut out3 = [[0.0f32; 4]; 3];
            let mut out2 = [[0.0f32; 4]; 2];
            let mut out1 = [0.0f32; 4];
            let mut dj = 0usize;
            while dj + 4 <= nr {
                let b_ptrs = std::array::from_fn(|ci| unsafe { b_q8.as_ptr().add((n0 + dj + ci) * k) });
                let b_sc = std::array::from_fn(|ci| scales[n0 + dj + ci]);
                let mut m0 = 0usize;
                while m0 + 3 <= m {
                    let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
                    let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
                    unsafe {
                        tile3x4_q8_grouped_avx2(a_ptrs, a_sc_ptrs, b_ptrs, b_sc, n_groups, &mut out3);
                        for r in 0..3 {
                            std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                        }
                    }
                    m0 += 3;
                }
                let rem = m - m0;
                if rem == 2 {
                    let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
                    let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups) });
                    unsafe {
                        tile2x4_q8_grouped_avx2(a_ptrs, a_sc_ptrs, b_ptrs, b_sc, n_groups, &mut out2);
                        for r in 0..2 {
                            std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                        }
                    }
                } else if rem == 1 {
                    unsafe {
                        tile1x4_q8_grouped_avx2(
                            a_i8_ro.as_ptr().add(m0 * k),
                            a_sc_ro.as_ptr().add(m0 * n_groups),
                            b_ptrs,
                            b_sc,
                            n_groups,
                            &mut out1,
                        );
                        std::ptr::copy_nonoverlapping(out1.as_ptr(), c_ptr.add(m0 * ldc + n0 + dj), 4);
                    }
                }
                dj += 4;
            }
            while dj < nr {
                let b_row = &b_q8[(n0 + dj) * k..(n0 + dj + 1) * k];
                let bsc = scales[n0 + dj];
                for m0 in 0..m {
                    let val = unsafe {
                        dot1_q8_grouped_avx2(
                            &a_i8_ro[m0 * k..(m0 + 1) * k],
                            &a_sc_ro[m0 * n_groups..(m0 + 1) * n_groups],
                            b_row,
                            bsc,
                            n_groups,
                        )
                    };
                    unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
                }
                dj += 1;
            }
        });
    });
}

pub fn gemm_q4_0_avx2(m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) {
    let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
    if k >= A8_GROUP_SIZE && (k % A8_GROUP_SIZE == 0) && std::is_x86_feature_detected!("f16c") {
        let n_groups128 = k / A8_GROUP_SIZE;
        let n_blocks = k / Q4_0_GROUP_SIZE;
        std::thread_local! {
            static AVX2_Q4_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        AVX2_Q4_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let (ref mut a_i8, ref mut a_scales, ref mut a_neg_sums) = *scratch;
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
                        quant_row_q4_avx2(
                            a.as_ptr().add(i * k),
                            a_i8_slice.as_mut_ptr().add(i * k),
                            a_sc_slice.as_mut_ptr().add(i * n_groups128),
                            a_neg_slice.as_mut_ptr().add(i * n_blocks),
                            n_groups128,
                        );
                    }
                }
            } else {
                let a_addr = a_i8_slice.as_mut_ptr() as usize;
                let sc_addr = a_sc_slice.as_mut_ptr() as usize;
                let neg_addr = a_neg_slice.as_mut_ptr() as usize;
                let chunk_m = 8usize;
                let n_chunks = (m + chunk_m - 1) / chunk_m;
                pool::parallel_for(n_chunks, |ci| {
                    let i0 = ci * chunk_m;
                    let i1 = (i0 + chunk_m).min(m);
                    for i in i0..i1 {
                        unsafe {
                            quant_row_q4_avx2(
                                a.as_ptr().add(i * k),
                                (a_addr as *mut i8).add(i * k),
                                (sc_addr as *mut f32).add(i * n_groups128),
                                (neg_addr as *mut i32).add(i * n_blocks),
                                n_groups128,
                            );
                        }
                    }
                });
            }

            let a_i8_ro: &[i8] = &a_i8_slice[..];
            let a_sc_ro: &[f32] = &a_sc_slice[..];
            let a_neg_ro: &[i32] = &a_neg_slice[..];
            run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
                let mut out3 = [[0.0f32; 4]; 3];
                let mut out2 = [[0.0f32; 4]; 2];
                let mut out1 = [0.0f32; 4];
                let mut dj = 0usize;
                while dj + 4 <= nr {
                    let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
                    let mut m0 = 0usize;
                    while m0 + 3 <= m {
                        let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
                        let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups128) });
                        let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * n_blocks) });
                        unsafe {
                            tile3x4_q4_0_i8_avx2(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out3);
                            for r in 0..3 {
                                std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                            }
                        }
                        m0 += 3;
                    }
                    let rem = m - m0;
                    if rem == 2 {
                        let a_ptrs = std::array::from_fn(|r| unsafe { a_i8_ro.as_ptr().add((m0 + r) * k) });
                        let a_sc_ptrs = std::array::from_fn(|r| unsafe { a_sc_ro.as_ptr().add((m0 + r) * n_groups128) });
                        let a_neg_ptrs = std::array::from_fn(|r| unsafe { a_neg_ro.as_ptr().add((m0 + r) * n_blocks) });
                        unsafe {
                            tile2x4_q4_0_i8_avx2(a_ptrs, a_sc_ptrs, a_neg_ptrs, b_ptrs, n_groups128, &mut out2);
                            for r in 0..2 {
                                std::ptr::copy_nonoverlapping(out2[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                            }
                        }
                    } else if rem == 1 {
                        unsafe {
                            tile1x4_q4_0_i8_avx2(
                                a_i8_ro.as_ptr().add(m0 * k),
                                a_sc_ro.as_ptr().add(m0 * n_groups128),
                                a_neg_ro.as_ptr().add(m0 * n_blocks),
                                b_ptrs,
                                n_groups128,
                                &mut out1,
                            );
                            std::ptr::copy_nonoverlapping(out1.as_ptr(), c_ptr.add(m0 * ldc + n0 + dj), 4);
                        }
                    }
                    dj += 4;
                }
                while dj < nr {
                    let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
                    for m0 in 0..m {
                        let val = unsafe {
                            dot1_q4_0_i8_avx2(
                                &a_i8_ro[m0 * k..(m0 + 1) * k],
                                &a_sc_ro[m0 * n_groups128..(m0 + 1) * n_groups128],
                                &a_neg_ro[m0 * n_blocks..(m0 + 1) * n_blocks],
                                b_row,
                                n_groups128,
                            )
                        };
                        unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
                    }
                    dj += 1;
                }
            });
        });
        return;
    }

    run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
        let mut out3 = [[0.0f32; 4]; 3];
        let mut dj = 0usize;
        while dj + 4 <= nr {
            let b_ptrs = std::array::from_fn(|ci| unsafe { b_q4.as_ptr().add((n0 + dj + ci) * row_bytes) });
            let mut m0 = 0usize;
            while m0 + 3 <= m {
                let a_ptrs = std::array::from_fn(|r| unsafe { a.as_ptr().add((m0 + r) * k) });
                unsafe {
                    tile3x4_q4_0_avx2(a_ptrs, b_ptrs, k, &mut out3);
                    for r in 0..3 {
                        std::ptr::copy_nonoverlapping(out3[r].as_ptr(), c_ptr.add((m0 + r) * ldc + n0 + dj), 4);
                    }
                }
                m0 += 3;
            }
            while m0 < m {
                let a_row = &a[m0 * k..(m0 + 1) * k];
                for ci in 0..4 {
                    let b_row = &b_q4[(n0 + dj + ci) * row_bytes..(n0 + dj + ci + 1) * row_bytes];
                    let val = unsafe { dot_q4_0_avx2(a_row, b_row, k) };
                    unsafe { *c_ptr.add(m0 * ldc + n0 + dj + ci) = val };
                }
                m0 += 1;
            }
            dj += 4;
        }
        while dj < nr {
            let b_row = &b_q4[(n0 + dj) * row_bytes..(n0 + dj + 1) * row_bytes];
            for m0 in 0..m {
                let val = unsafe { dot_q4_0_avx2(&a[m0 * k..(m0 + 1) * k], b_row, k) };
                unsafe { *c_ptr.add(m0 * ldc + n0 + dj) = val };
            }
            dj += 1;
        }
    });
}

pub fn gemm_q4_0_dual_geglu_avx2(m: usize, n: usize, k: usize, a: &[f32], b_gate: &[u8], b_up: &[u8], c: &mut [f32]) {
    let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
    if !std::is_x86_feature_detected!("f16c") {
        let mut up = vec![0.0f32; m * n];
        gemm_q4_0_avx2(m, n, k, a, b_gate, c);
        gemm_q4_0_avx2(m, n, k, a, b_up, &mut up);
        for i in 0..(m * n) {
            c[i] = crate::packed_cpu::fast_gelu_tanh_scalar(c[i]) * up[i];
        }
        return;
    }
    let n_groups128 = k / A8_GROUP_SIZE;
    let n_blocks = k / Q4_0_GROUP_SIZE;
    std::thread_local! {
        static AVX2_Q4_DUAL: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    AVX2_Q4_DUAL.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
        if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups128];
        let a_neg_s = &mut a_neg[..m * n_blocks];
        for i in 0..m {
            unsafe {
                quant_row_q4_avx2(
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
        run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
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
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_gate, n0 + off, ch, g_buf.as_mut_ptr(), ch);
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_up, n0 + off, ch, u_buf.as_mut_ptr(), ch);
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
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_dual_geglu_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_gate: &[i8],
    sc_gate: &[f32],
    b_up: &[i8],
    sc_up: &[f32],
    c: &mut [f32],
) {
    let n_groups = k / A8_GROUP_SIZE;
    std::thread_local! {
        static AVX2_Q8_DUAL: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    AVX2_Q8_DUAL.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups];
        for i in 0..m {
            unsafe {
                quant_row_q8_avx2(
                    a.as_ptr().add(i * k),
                    a_i8_s.as_mut_ptr().add(i * k),
                    a_sc_s.as_mut_ptr().add(i * n_groups),
                    n_groups,
                );
            }
        }
        let a_i8_ro: &[i8] = &a_i8_s[..];
        let a_sc_ro: &[f32] = &a_sc_s[..];
        run_blocked_avx2(n, &mut c[..m * n], |n0, nr, c_ptr, ldc| {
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
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, b_gate, sc_gate, n0 + off, ch, g_buf.as_mut_ptr(), ch);
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, b_up, sc_up, n0 + off, ch, u_buf.as_mut_ptr(), ch);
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
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_0_qkv_avx2(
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
) {
    let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
    if !std::is_x86_feature_detected!("f16c") {
        gemm_q4_0_avx2(m, nq, k, a, wq, cq);
        gemm_q4_0_avx2(m, nk, k, a, wk, ck);
        gemm_q4_0_avx2(m, nv, k, a, wv, cv);
        return;
    }
    let n_groups128 = k / A8_GROUP_SIZE;
    let n_blocks = k / Q4_0_GROUP_SIZE;
    let n_tot = nq + nk + nv;
    std::thread_local! {
        static AVX2_Q4_QKV: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    AVX2_Q4_QKV.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
        if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups128];
        let a_neg_s = &mut a_neg[..m * n_blocks];
        for i in 0..m {
            unsafe {
                quant_row_q4_avx2(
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
        pool::parallel_for(n_blks, |nb| {
            let s0 = nb * nc;
            let s1 = (s0 + nc).min(n_tot);
            if s0 < nq && s1 > 0 {
                let a0 = s0;
                let a1 = s1.min(nq);
                unsafe {
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wq, a0, a1 - a0, (cq_addr as *mut f32).add(a0), nq);
                }
            }
            let qk = nq + nk;
            if s0 < qk && s1 > nq {
                let a0 = s0.max(nq) - nq;
                let a1 = s1.min(qk) - nq;
                unsafe {
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wk, a0, a1 - a0, (ck_addr as *mut f32).add(a0), nk);
                }
            }
            if s1 > qk {
                let a0 = s0.max(qk) - qk;
                let a1 = s1 - qk;
                unsafe {
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, wv, a0, a1 - a0, (cv_addr as *mut f32).add(a0), nv);
                }
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_qkv_avx2(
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
) {
    let n_groups = k / A8_GROUP_SIZE;
    let n_tot = nq + nk + nv;
    std::thread_local! {
        static AVX2_Q8_QKV: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    AVX2_Q8_QKV.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups];
        for i in 0..m {
            unsafe {
                quant_row_q8_avx2(
                    a.as_ptr().add(i * k),
                    a_i8_s.as_mut_ptr().add(i * k),
                    a_sc_s.as_mut_ptr().add(i * n_groups),
                    n_groups,
                );
            }
        }
        let a_i8_ro: &[i8] = &a_i8_s[..];
        let a_sc_ro: &[f32] = &a_sc_s[..];
        let cq_addr = cq.as_mut_ptr() as usize;
        let ck_addr = ck.as_mut_ptr() as usize;
        let cv_addr = cv.as_mut_ptr() as usize;
        let nc = 64usize;
        let n_blks = (n_tot + nc - 1) / nc;
        pool::parallel_for(n_blks, |nb| {
            let s0 = nb * nc;
            let s1 = (s0 + nc).min(n_tot);
            if s0 < nq && s1 > 0 {
                let a0 = s0;
                let a1 = s1.min(nq);
                unsafe {
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, wq, sq, a0, a1 - a0, (cq_addr as *mut f32).add(a0), nq);
                }
            }
            let qk = nq + nk;
            if s0 < qk && s1 > nq {
                let a0 = s0.max(nq) - nq;
                let a1 = s1.min(qk) - nq;
                unsafe {
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, wk, sk, a0, a1 - a0, (ck_addr as *mut f32).add(a0), nk);
                }
            }
            if s1 > qk {
                let a0 = s0.max(qk) - qk;
                let a1 = s1 - qk;
                unsafe {
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, wv, sv, a0, a1 - a0, (cv_addr as *mut f32).add(a0), nv);
                }
            }
        });
    });
}

#[inline]
fn merge_top2(a: (u32, f32, f32), b: (u32, f32, f32)) -> (u32, f32, f32) {
    if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
        (b.0, b.1, b.2.max(a.1))
    } else {
        (a.0, a.1, a.2.max(b.1))
    }
}

pub fn gemm_q4_0_top2_avx2(m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8]) -> Option<Vec<(u32, f32, f32)>> {
    if m == 0 || m > 12 || !std::is_x86_feature_detected!("f16c") || k < A8_GROUP_SIZE || (k % A8_GROUP_SIZE != 0) {
        return None;
    }
    let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
    let n_groups128 = k / A8_GROUP_SIZE;
    let n_blocks = k / Q4_0_GROUP_SIZE;
    std::thread_local! {
        static AVX2_Q4_TOP2: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    let out = AVX2_Q4_TOP2.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc, ref mut a_neg) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
        if a_neg.len() < m * n_blocks { a_neg.resize(m * n_blocks, 0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups128];
        let a_neg_s = &mut a_neg[..m * n_blocks];
        for i in 0..m {
            unsafe {
                quant_row_q4_avx2(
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
        let max_t = pool::global_pool().num_threads().max(1);
        let mut partials = vec![[(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12]; max_t];
        let p_addr = partials.as_mut_ptr() as usize;
        let n_blks = (n + 63) / 64;
        pool::parallel_for_threads(n_blks, |tid, n_active| {
            let b0 = (tid * n_blks) / n_active;
            let b1 = ((tid + 1) * n_blks) / n_active;
            let mut local = [(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12];
            let mut tmp = [0.0f32; 12 * 64];
            for nb in b0..b1 {
                let s0 = nb * 64;
                let ch = (n - s0).min(64);
                unsafe {
                    eval_q4_0_range_avx2(m, k, n_groups128, n_blocks, row_bytes, a_i8_ro, a_sc_ro, a_neg_ro, b_q4, s0, ch, tmp.as_mut_ptr(), ch);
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
                res[r] = merge_top2(res[r], slot[r]);
            }
        }
        res
    });
    Some(out)
}

pub fn gemm_q8_top2_avx2(m: usize, n: usize, k: usize, a: &[f32], b_q8: &[i8], scales: &[f32]) -> Option<Vec<(u32, f32, f32)>> {
    if m == 0 || m > 12 || k < A8_GROUP_SIZE || (k % A8_GROUP_SIZE != 0) {
        return None;
    }
    let n_groups = k / A8_GROUP_SIZE;
    std::thread_local! {
        static AVX2_Q8_TOP2: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    let out = AVX2_Q8_TOP2.with(|cell| {
        let mut sc = cell.borrow_mut();
        let (ref mut a_i8, ref mut a_sc) = *sc;
        if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
        if a_sc.len() < m * n_groups { a_sc.resize(m * n_groups, 0.0); }
        let a_i8_s = &mut a_i8[..m * k];
        let a_sc_s = &mut a_sc[..m * n_groups];
        for i in 0..m {
            unsafe {
                quant_row_q8_avx2(
                    a.as_ptr().add(i * k),
                    a_i8_s.as_mut_ptr().add(i * k),
                    a_sc_s.as_mut_ptr().add(i * n_groups),
                    n_groups,
                );
            }
        }
        let a_i8_ro: &[i8] = &a_i8_s[..];
        let a_sc_ro: &[f32] = &a_sc_s[..];
        let max_t = pool::global_pool().num_threads().max(1);
        let mut partials = vec![[(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12]; max_t];
        let p_addr = partials.as_mut_ptr() as usize;
        let n_blks = (n + 63) / 64;
        pool::parallel_for_threads(n_blks, |tid, n_active| {
            let b0 = (tid * n_blks) / n_active;
            let b1 = ((tid + 1) * n_blks) / n_active;
            let mut local = [(u32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY); 12];
            let mut tmp = [0.0f32; 12 * 64];
            for nb in b0..b1 {
                let s0 = nb * 64;
                let ch = (n - s0).min(64);
                unsafe {
                    eval_q8_range_avx2(m, k, n_groups, a_i8_ro, a_sc_ro, b_q8, scales, s0, ch, tmp.as_mut_ptr(), ch);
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
                res[r] = merge_top2(res[r], slot[r]);
            }
        }
        res
    });
    Some(out)
}
