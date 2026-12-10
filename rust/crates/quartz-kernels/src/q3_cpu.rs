//! Sub-4-bit `Q3_0` (`3.5 bpw`, 14 bytes per 32-element block) Hyper-Optimized CPU Kernels.
//!
//! Block layout (`14 bytes` = 22.2% smaller than `Q4_0`'s 18 bytes!):
//!   - `[0..2]`:   `f16` scale
//!   - `[2..10]`:  8 bytes of low 2-bit values (4 weights/byte, little-endian bit order)
//!   - `[10..14]`: `u32` 32-bit MSB mask (bit `j` = bit 2 of weight `j`)
//!   Signed value: `q_j = (lo2_j | (hi1_j << 2)) - 4` in `[-4, 3]`, dequantized = `q_j * scale`.
//!
//! On x86_64 AVX-512 VNNI (`avx512bw + avx512vnni`), unpacks 64 weights in exact lane order using
//! zero shuffles + ONE `_mm512_mask_add_epi8(w_lo2, hi_mask64, w_lo2, 4)` + ONE `_mm512_dpbusd_epi32`!

use crate::{Q3_0_BLOCK_BYTES, Q3_0_GROUP_SIZE, packed_cpu::fast_gelu_tanh_scalar, pool};
use anyhow::{Result, ensure};
use half::f16;

const A8_GROUP_SIZE: usize = 128;

#[inline]
pub fn dot_q3_0_scalar(a: &[f32], b_row: &[u8], k: usize) -> f32 {
    let blocks = (k + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
    let mut sum = 0.0f32;
    for blk in 0..blocks {
        let off = blk * Q3_0_BLOCK_BYTES;
        let sc = f16::from_le_bytes([b_row[off], b_row[off + 1]]).to_f32();
        let lo = &b_row[off + 2..off + 10];
        let hi = u32::from_le_bytes([b_row[off + 10], b_row[off + 11], b_row[off + 12], b_row[off + 13]]);
        let base = blk * Q3_0_GROUP_SIZE;
        let mut acc = 0.0f32;
        for j in 0..32 {
            let c = base + j;
            if c < k {
                let lo2 = (lo[j >> 2] >> ((j & 3) * 2)) & 3;
                let hi1 = ((hi >> j) & 1) as u8;
                let q = (lo2 | (hi1 << 2)) as i32 - 4;
                acc += a[c] * (q as f32);
            }
        }
        sum += acc * sc;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quant_row_q3_avx512(
    src: *const f32,
    dst: *mut i8,
    sc_dst: *mut f32,
    neg4_dst: *mut i32,
    n_groups128: usize,
) {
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
                let base = blk * Q3_0_GROUP_SIZE;
                let v0 = _mm512_loadu_ps(src.add(base));
                let v1 = _mm512_loadu_ps(src.add(base + 16));
                let q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), v_min), v_max));
                let q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), v_min), v_max));
                _mm_storeu_si128(dst.add(base) as *mut __m128i, _mm512_cvtepi32_epi8(q0));
                _mm_storeu_si128(dst.add(base + 16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
                let sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
                // 8 lanes per 32-element block: -4 * sum_q distributed by putting -sum_q / 2?
                // Exact bias: each of the 8 i32 lanes of dpbusd gets `sum_q` -> no, put `-4 * sum_q` in lane 0 of each half!
                // Even cleaner: store `-4 * sum_q` scalar and add after reducing half, OR store `-sum_q` and multiply by 4!
                // Here we match Q4_0 exact lane trick: `sum_of_8_lanes(-4 * sum_q_lane)` -> since we reduce all 8 lanes
                // per 32-element block with `sc_blk`, adding `-4 * sum_q` ONCE to the 8-lane sum equals `-4 * sum_q`!
                // Wait: in AVX-512 `dpbusd`, lane 0..7 are the first 32 elements and lane 8..15 are the next 32 elements,
                // so `neg_vec = [ -4*sum_q0, 0,0,0,0,0,0,0, -4*sum_q1, 0,0,0,0,0,0,0 ]` -> ZERO extra ops in inner loop!
                *neg4_dst.add(blk) = -4 * sum_q;
            }
        }
    }
}

/// Unpack 2 consecutive Q3_0 blocks (64 weights = 28 bytes) into 64 `u8` values in `[0..7]` using
/// zero shuffles + ONE `_mm512_mask_add_epi8` with the 64-bit MSB mask!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn unpack_q3_pair_avx512(
    b_ptr: *const u8,
    m0: std::arch::x86_64::__m512i,
    m1: std::arch::x86_64::__m512i,
    m2: std::arch::x86_64::__m512i,
    m3: std::arch::x86_64::__m512i,
    v4: std::arch::x86_64::__m512i,
) -> (std::arch::x86_64::__m512i, f32, f32) {
    use std::arch::x86_64::*;
    unsafe {
        let sc0 = f16::from_le_bytes([*b_ptr, *b_ptr.add(1)]).to_f32();
        let sc1 = f16::from_le_bytes([*b_ptr.add(14), *b_ptr.add(15)]).to_f32();
        let lo0 = std::ptr::read_unaligned(b_ptr.add(2) as *const i64);
        let lo1 = std::ptr::read_unaligned(b_ptr.add(16) as *const i64);
        let hi0 = std::ptr::read_unaligned(b_ptr.add(10) as *const u32) as u64;
        let hi1 = std::ptr::read_unaligned(b_ptr.add(24) as *const u32) as u64;
        let hi_mask: __mmask64 = hi0 | (hi1 << 32);

        let lo128 = _mm_set_epi64x(lo1, lo0);
        let v = _mm512_cvtepu8_epi32(lo128);
        let w_lo2 = _mm512_or_si512(
            _mm512_or_si512(
                _mm512_and_si512(v, m0),
                _mm512_and_si512(_mm512_slli_epi32(v, 6), m1),
            ),
            _mm512_or_si512(
                _mm512_and_si512(_mm512_slli_epi32(v, 12), m2),
                _mm512_and_si512(_mm512_slli_epi32(v, 18), m3),
            ),
        );
        let w_u8 = _mm512_mask_add_epi8(w_lo2, hi_mask, w_lo2, v4);
        (w_u8, sc0, sc1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile_mx4_q3_0_avx512(
    m: usize,
    a_ptrs: &[*const i8],
    a_sc_ptrs: &[*const f32],
    a_neg4_ptrs: &[*const i32],
    b_ptrs: [*const u8; 4],
    n_groups128: usize,
    out: &mut [[f32; 4]],
) {
    use std::arch::x86_64::*;
    let m0 = _mm512_set1_epi32(0x0000_0003u32 as i32);
    let m1 = _mm512_set1_epi32(0x0000_0300u32 as i32);
    let m2 = _mm512_set1_epi32(0x0003_0000u32 as i32);
    let m3 = _mm512_set1_epi32(0x0300_0000u32 as i32);
    let v4 = _mm512_set1_epi8(4);
    let zero = _mm512_setzero_si512();
    let lane_mask_lo: __mmask16 = 0x0001;
    let lane_mask_hi: __mmask16 = 0x0100;

    let mut acc = [[_mm512_setzero_ps(); 4]; 4];
    for g in 0..n_groups128 {
        let base_k = g * A8_GROUP_SIZE;
        let base_blk = g * 4;
        let b_off0 = base_blk * Q3_0_BLOCK_BYTES;
        let b_off1 = (base_blk + 2) * Q3_0_BLOCK_BYTES;
        unsafe {
            // Prefetch next group for all 4 weight rows
            for c in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(b_ptrs[c].add(b_off0 + 112) as *const i8);
            }
            let mut a0 = [zero; 4];
            let mut a1 = [zero; 4];
            let mut asc = [_mm512_setzero_ps(); 4];
            let mut neg_p0 = [zero; 4];
            let mut neg_p1 = [zero; 4];
            for r in 0..m {
                a0[r] = _mm512_loadu_si512(a_ptrs[r].add(base_k) as *const __m512i);
                a1[r] = _mm512_loadu_si512(a_ptrs[r].add(base_k + 64) as *const __m512i);
                asc[r] = _mm512_set1_ps(*a_sc_ptrs[r].add(g));
                let n0 = *a_neg4_ptrs[r].add(base_blk);
                let n1 = *a_neg4_ptrs[r].add(base_blk + 1);
                let n2 = *a_neg4_ptrs[r].add(base_blk + 2);
                let n3 = *a_neg4_ptrs[r].add(base_blk + 3);
                neg_p0[r] = _mm512_mask_blend_epi32(
                    lane_mask_hi,
                    _mm512_maskz_set1_epi32(lane_mask_lo, n0),
                    _mm512_set1_epi32(n1),
                );
                neg_p1[r] = _mm512_mask_blend_epi32(
                    lane_mask_hi,
                    _mm512_maskz_set1_epi32(lane_mask_lo, n2),
                    _mm512_set1_epi32(n3),
                );
            }

            for c in 0..4 {
                let (w0, s0, s1) = unpack_q3_pair_avx512(b_ptrs[c].add(b_off0), m0, m1, m2, m3, v4);
                let (w1, s2, s3) = unpack_q3_pair_avx512(b_ptrs[c].add(b_off1), m0, m1, m2, m3, v4);
                let sv0 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
                let sv1 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(s2), _mm512_set1_ps(s3));
                for r in 0..m {
                    let dp0 = _mm512_dpbusd_epi32(neg_p0[r], w0, a0[r]);
                    let dp1 = _mm512_dpbusd_epi32(neg_p1[r], w1, a1[r]);
                    let f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(dp0), sv0);
                    let f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(dp1), sv1);
                    acc[r][c] = _mm512_fmadd_ps(_mm512_add_ps(f0, f1), asc[r], acc[r][c]);
                }
            }
        }
    }
    for r in 0..m {
        out[r] = [
            _mm512_reduce_add_ps(acc[r][0]),
            _mm512_reduce_add_ps(acc[r][1]),
            _mm512_reduce_add_ps(acc[r][2]),
            _mm512_reduce_add_ps(acc[r][3]),
        ];
    }
}

pub fn gemm_q3_0_cpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_q3: &[u8],
    c: &mut [f32],
    use_avx512: bool,
) -> Result<()> {
    let blocks = (k + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
    let row_bytes = blocks * Q3_0_BLOCK_BYTES;
    ensure!(a.len() >= m * k && b_q3.len() >= n * row_bytes && c.len() >= m * n);

    #[cfg(target_arch = "x86_64")]
    if use_avx512
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vnni")
        && k >= A8_GROUP_SIZE
        && (k % A8_GROUP_SIZE == 0)
    {
        let n_groups128 = k / A8_GROUP_SIZE;
        let n_blocks = k / Q3_0_GROUP_SIZE;
        std::thread_local! {
            static Q3_QUANT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        Q3_QUANT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (ref mut a_i8, ref mut a_sc, ref mut a_neg4) = *sc;
            if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
            if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
            if a_neg4.len() < m * n_blocks { a_neg4.resize(m * n_blocks, 0); }
            let a_i8_s = &mut a_i8[..m * k];
            let a_sc_s = &mut a_sc[..m * n_groups128];
            let a_neg4_s = &mut a_neg4[..m * n_blocks];
            for i in 0..m {
                unsafe {
                    quant_row_q3_avx512(
                        a.as_ptr().add(i * k),
                        a_i8_s.as_mut_ptr().add(i * k),
                        a_sc_s.as_mut_ptr().add(i * n_groups128),
                        a_neg4_s.as_mut_ptr().add(i * n_blocks),
                        n_groups128,
                    );
                }
            }
            let a_i8_ro: &[i8] = &a_i8_s[..];
            let a_sc_ro: &[f32] = &a_sc_s[..];
            let a_neg4_ro: &[i32] = &a_neg4_s[..];
            let c_addr = c.as_mut_ptr() as usize;
            let n_blks = (n + 63) / 64;
            pool::parallel_for_threads(n_blks, |tid, n_active| {
                let b0 = (tid * n_blks) / n_active;
                let b1 = ((tid + 1) * n_blks) / n_active;
                let mut out4 = [[0.0f32; 4]; 4];
                for nb in b0..b1 {
                    let s0 = nb * 64;
                    let nr = (n - s0).min(64);
                    let mut dj = 0usize;
                    while dj + 4 <= nr {
                        let b_ptrs = std::array::from_fn(|ci| unsafe { b_q3.as_ptr().add((s0 + dj + ci) * row_bytes) });
                        let mut m0 = 0usize;
                        while m0 < m {
                            let mc = (m - m0).min(4);
                            let mut ap = [std::ptr::null(); 4];
                            let mut sp = [std::ptr::null(); 4];
                            let mut np = [std::ptr::null(); 4];
                            for r in 0..mc {
                                unsafe {
                                    ap[r] = a_i8_ro.as_ptr().add((m0 + r) * k);
                                    sp[r] = a_sc_ro.as_ptr().add((m0 + r) * n_groups128);
                                    np[r] = a_neg4_ro.as_ptr().add((m0 + r) * n_blocks);
                                }
                            }
                            unsafe {
                                tile_mx4_q3_0_avx512(mc, &ap[..mc], &sp[..mc], &np[..mc], b_ptrs, n_groups128, &mut out4[..mc]);
                                for r in 0..mc {
                                    std::ptr::copy_nonoverlapping(
                                        out4[r].as_ptr(),
                                        (c_addr as *mut f32).add((m0 + r) * n + s0 + dj),
                                        4,
                                    );
                                }
                            }
                            m0 += mc;
                        }
                        dj += 4;
                    }
                    while dj < nr {
                        let b_row = &b_q3[(s0 + dj) * row_bytes..(s0 + dj + 1) * row_bytes];
                        for r in 0..m {
                            let v = dot_q3_0_scalar(&a[r * k..(r + 1) * k], b_row, k);
                            unsafe { *(c_addr as *mut f32).add(r * n + s0 + dj) = v };
                        }
                        dj += 1;
                    }
                }
            });
        });
        return Ok(());
    }

    // Portable parallel scalar fallback (AVX2/non-AVX512)
    let _ = use_avx512;
    let c_addr = c.as_mut_ptr() as usize;
    let n_blks = (n + 63) / 64;
    pool::parallel_for_threads(n_blks, |tid, n_active| {
        let b0 = (tid * n_blks) / n_active;
        let b1 = ((tid + 1) * n_blks) / n_active;
        for nb in b0..b1 {
            let s0 = nb * 64;
            let s1 = (s0 + 64).min(n);
            for j in s0..s1 {
                let b_row = &b_q3[j * row_bytes..(j + 1) * row_bytes];
                for r in 0..m {
                    let v = dot_q3_0_scalar(&a[r * k..(r + 1) * k], b_row, k);
                    unsafe { *(c_addr as *mut f32).add(r * n + j) = v };
                }
            }
        }
    });
    Ok(())
}

pub fn gemm_q3_0_dual_geglu_cpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_gate: &[u8],
    b_up: &[u8],
    c: &mut [f32],
    use_avx512: bool,
) -> Result<()> {
    let blocks = (k + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
    let row_bytes = blocks * Q3_0_BLOCK_BYTES;
    ensure!(a.len() >= m * k && b_gate.len() >= n * row_bytes && b_up.len() >= n * row_bytes && c.len() >= m * n);

    #[cfg(target_arch = "x86_64")]
    if use_avx512
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vnni")
        && k >= A8_GROUP_SIZE
        && (k % A8_GROUP_SIZE == 0)
    {
        let n_groups128 = k / A8_GROUP_SIZE;
        let n_blocks = k / Q3_0_GROUP_SIZE;
        std::thread_local! {
            static Q3_GEGLU_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        Q3_GEGLU_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (ref mut a_i8, ref mut a_sc, ref mut a_neg4) = *sc;
            if a_i8.len() < m * k { a_i8.resize(m * k, 0); }
            if a_sc.len() < m * n_groups128 { a_sc.resize(m * n_groups128, 0.0); }
            if a_neg4.len() < m * n_blocks { a_neg4.resize(m * n_blocks, 0); }
            let a_i8_s = &mut a_i8[..m * k];
            let a_sc_s = &mut a_sc[..m * n_groups128];
            let a_neg4_s = &mut a_neg4[..m * n_blocks];
            for i in 0..m {
                unsafe {
                    quant_row_q3_avx512(
                        a.as_ptr().add(i * k),
                        a_i8_s.as_mut_ptr().add(i * k),
                        a_sc_s.as_mut_ptr().add(i * n_groups128),
                        a_neg4_s.as_mut_ptr().add(i * n_blocks),
                        n_groups128,
                    );
                }
            }
            let a_i8_ro: &[i8] = &a_i8_s[..];
            let a_sc_ro: &[f32] = &a_sc_s[..];
            let a_neg4_ro: &[i32] = &a_neg4_s[..];
            let c_addr = c.as_mut_ptr() as usize;
            let n_blks = (n + 63) / 64;
            pool::parallel_for_threads(n_blks, |tid, n_active| {
                let b0 = (tid * n_blks) / n_active;
                let b1 = ((tid + 1) * n_blks) / n_active;
                let mut g4 = [[0.0f32; 4]; 4];
                let mut u4 = [[0.0f32; 4]; 4];
                for nb in b0..b1 {
                    let s0 = nb * 64;
                    let nr = (n - s0).min(64);
                    let mut dj = 0usize;
                    while dj + 4 <= nr {
                        let bg_ptrs = std::array::from_fn(|ci| unsafe { b_gate.as_ptr().add((s0 + dj + ci) * row_bytes) });
                        let bu_ptrs = std::array::from_fn(|ci| unsafe { b_up.as_ptr().add((s0 + dj + ci) * row_bytes) });
                        let mut m0 = 0usize;
                        while m0 < m {
                            let mc = (m - m0).min(4);
                            let mut ap = [std::ptr::null(); 4];
                            let mut sp = [std::ptr::null(); 4];
                            let mut np = [std::ptr::null(); 4];
                            for r in 0..mc {
                                unsafe {
                                    ap[r] = a_i8_ro.as_ptr().add((m0 + r) * k);
                                    sp[r] = a_sc_ro.as_ptr().add((m0 + r) * n_groups128);
                                    np[r] = a_neg4_ro.as_ptr().add((m0 + r) * n_blocks);
                                }
                            }
                            unsafe {
                                tile_mx4_q3_0_avx512(mc, &ap[..mc], &sp[..mc], &np[..mc], bg_ptrs, n_groups128, &mut g4[..mc]);
                                tile_mx4_q3_0_avx512(mc, &ap[..mc], &sp[..mc], &np[..mc], bu_ptrs, n_groups128, &mut u4[..mc]);
                                for r in 0..mc {
                                    let dst = (c_addr as *mut f32).add((m0 + r) * n + s0 + dj);
                                    for ci in 0..4 {
                                        *dst.add(ci) = fast_gelu_tanh_scalar(g4[r][ci]) * u4[r][ci];
                                    }
                                }
                            }
                            m0 += mc;
                        }
                        dj += 4;
                    }
                    while dj < nr {
                        let bg_r = &b_gate[(s0 + dj) * row_bytes..(s0 + dj + 1) * row_bytes];
                        let bu_r = &b_up[(s0 + dj) * row_bytes..(s0 + dj + 1) * row_bytes];
                        for r in 0..m {
                            let gv = dot_q3_0_scalar(&a[r * k..(r + 1) * k], bg_r, k);
                            let uv = dot_q3_0_scalar(&a[r * k..(r + 1) * k], bu_r, k);
                            unsafe { *(c_addr as *mut f32).add(r * n + s0 + dj) = fast_gelu_tanh_scalar(gv) * uv };
                        }
                        dj += 1;
                    }
                }
            });
        });
        return Ok(());
    }

    let mut up = vec![0.0f32; m * n];
    gemm_q3_0_cpu(m, n, k, a, b_gate, c, use_avx512)?;
    gemm_q3_0_cpu(m, n, k, a, b_up, &mut up, use_avx512)?;
    for i in 0..(m * n) {
        c[i] = fast_gelu_tanh_scalar(c[i]) * up[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize_q3_0_ref(w: &[f32], n: usize, k: usize) -> Vec<u8> {
        let nb = k / 32;
        let mut out = vec![0u8; n * nb * Q3_0_BLOCK_BYTES];
        for r in 0..n {
            for b in 0..nb {
                let sl = &w[r * k + b * 32..r * k + (b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let sc = if amax > 1e-12 { amax / 3.5 } else { 0.0 };
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let off = (r * nb + b) * Q3_0_BLOCK_BYTES;
                let sb = f16::from_f32(sc).to_le_bytes();
                out[off] = sb[0];
                out[off + 1] = sb[1];
                let mut hi = 0u32;
                for j in 0..32 {
                    let q = (sl[j] * inv).round().clamp(-4.0, 3.0) as i32 + 4; // 0..7
                    let q = q as u8;
                    out[off + 2 + (j >> 2)] |= (q & 3) << ((j & 3) * 2);
                    if (q & 4) != 0 {
                        hi |= 1u32 << j;
                    }
                }
                let hb = hi.to_le_bytes();
                out[off + 10..off + 14].copy_from_slice(&hb);
            }
        }
        out
    }

    #[test]
    fn test_q3_0_avx512_matches_scalar_and_m1_m8_bit_exact() {
        let (n, k) = (128usize, 256usize);
        let w: Vec<f32> = (0..n * k).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02).collect();
        let wu: Vec<f32> = (0..n * k).map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02).collect();
        let b_q3 = quantize_q3_0_ref(&w, n, k);
        let bu_q3 = quantize_q3_0_ref(&wu, n, k);
        let a8: Vec<f32> = (0..8 * k).map(|i| (((i * 29 + 3) % 83) as f32 - 41.0) * 0.05).collect();

        let mut c_scalar = vec![0.0f32; 8 * n];
        let mut c_simd = vec![0.0f32; 8 * n];
        gemm_q3_0_cpu(8, n, k, &a8, &b_q3, &mut c_scalar, false).unwrap();
        gemm_q3_0_cpu(8, n, k, &a8, &b_q3, &mut c_simd, true).unwrap();
        let max_err = c_scalar
            .iter()
            .zip(c_simd.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(max_err < 0.10, "Q3_0 AVX-512 vs scalar err too high: {max_err}");

        // Exact integer activations (max=127 per 128-group -> scale=1.0 exact!) proves ZERO lane-order unpack bugs!
        let a_exact: Vec<f32> = (0..k)
            .map(|i| if i % 128 == 0 { 127.0 } else { ((i as i32 * 13) % 19 - 9) as f32 })
            .collect();
        let mut ce_scalar = vec![0.0f32; n];
        let mut ce_simd = vec![0.0f32; n];
        gemm_q3_0_cpu(1, n, k, &a_exact, &b_q3, &mut ce_scalar, false).unwrap();
        gemm_q3_0_cpu(1, n, k, &a_exact, &b_q3, &mut ce_simd, true).unwrap();
        let exact_err = ce_scalar
            .iter()
            .zip(ce_simd.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(exact_err < 1e-3, "Q3_0 exact-int unpack lane mismatch: {exact_err}");

        // Verify M=1 row 0 is 0.0-ULP bit-identical to M=8 row 0!
        let mut c1 = vec![0.0f32; n];
        gemm_q3_0_cpu(1, n, k, &a8[..k], &b_q3, &mut c1, true).unwrap();
        assert_eq!(c1, c_simd[..n], "Q3_0 M=1 vs M=8 row 0 must be bit-identical for lossless speculation");

        // Verify fused Dual-GeGLU matches scalar (exact integer activations -> < 1e-2 on ~200 magnitude!)
        let mut cg_scalar = vec![0.0f32; n];
        let mut cg_simd = vec![0.0f32; n];
        gemm_q3_0_dual_geglu_cpu(1, n, k, &a_exact, &b_q3, &bu_q3, &mut cg_scalar, false).unwrap();
        gemm_q3_0_dual_geglu_cpu(1, n, k, &a_exact, &b_q3, &bu_q3, &mut cg_simd, true).unwrap();
        let max_gerr = cg_scalar
            .iter()
            .zip(cg_simd.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(max_gerr < 1e-2, "Q3_0 Dual-GeGLU exact-int mismatch: {max_gerr}");

        // Verify Dual-GeGLU M=1 vs M=8 row 0 is 0.0-ULP bit-identical!
        let mut cg8 = vec![0.0f32; 8 * n];
        let mut cg1 = vec![0.0f32; n];
        gemm_q3_0_dual_geglu_cpu(8, n, k, &a8, &b_q3, &bu_q3, &mut cg8, true).unwrap();
        gemm_q3_0_dual_geglu_cpu(1, n, k, &a8[..k], &b_q3, &bu_q3, &mut cg1, true).unwrap();
        assert_eq!(cg1, cg8[..n], "Q3_0 Dual-GeGLU M=1 vs M=8 row 0 must be bit-identical");
    }
}
