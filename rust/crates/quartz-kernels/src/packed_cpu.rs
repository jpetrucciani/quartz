//! 64-Byte Cache-Line-Aligned Pre-Packed CPU Weight Matrices (`PackedQ4_0` & `PackedQ8`)
//! with Hugepage Backing (`MADV_HUGEPAGE`), Split-Nibble 4-Row Interleaving, Pre-Converted FP32 Scales,
//! and Pre-Flipped `b ^ 0x80` INT8 Weights for AVX-512 VNNI & AVX2!
//!
//! Eliminates:
//!   - 4 scattered DDR5 row streams per thread -> **1 single 64B-aligned sequential stream**
//!   - Unaligned 18-byte `Q4_0` loads + `f16 -> f32` scale conversions
//!   - 11 AVX2/AVX-512 nibble unpack/permute uops per 64 weights -> **2 bit-mask/shift uops per 128 weights**
//!   - Per-vector `vpxord` (`b ^ 0x80`) in `INT8` VNNI loops
//!   - Scalar `libm::tanhf` in `GeGLU` (replaced by 16-wide AVX-512 Padé rational `gelu_pytorch_tanh`!)

use crate::{Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, gelu_pytorch_tanh, pool};
use anyhow::{Result, ensure};
use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::ptr::NonNull;

#[cfg(target_arch = "x86_64")]
struct PackedScratch {
    aq: Vec<i8>,
    asc: Vec<f32>,
    aneg: Vec<i32>,
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static PACKED_SCRATCH: RefCell<PackedScratch> = const {
        RefCell::new(PackedScratch {
            aq: Vec::new(),
            asc: Vec::new(),
            aneg: Vec::new(),
        })
    };
}

pub const PACK_GROUP_K: usize = 128; // 4 Q4_0 blocks of 32 = 128 weights
pub const PACK_STRIP_N: usize = 4;   // 4 interleaved output rows per tile

/// 64-byte cache-line-aligned owned buffer backed by Linux Transparent Hugepages (`MADV_HUGEPAGE`).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new_uninit(len: usize) -> Self {
        let cap = len.max(64).div_ceil(64) * 64;
        let layout = Layout::from_size_align(cap, 64).expect("valid 64B aligned layout");
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).expect("OOM allocating 64B-aligned packed weight buffer");
        #[cfg(target_os = "linux")]
        {
            unsafe extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            const MADV_HUGEPAGE: i32 = 14;
            if cap >= 2 * 1024 * 1024
                && std::env::var("QUARTZ_NO_HUGEPAGE").map(|v| v != "1").unwrap_or(true)
            {
                unsafe {
                    let _ = madvise(ptr.as_ptr() as *mut std::ffi::c_void, cap, MADV_HUGEPAGE);
                }
            }
        }
        Self { ptr, len, cap }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, 64).expect("valid 64B aligned layout");
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

/// 64B-aligned 4-row-interleaved split-nibble `Q4_0` matrix (`N % 4 == 0`, `K % 128 == 0`).
///
/// Layout per `(strip = row/4, group = col/128)` tile (`288` bytes = **0.0% DDR5 overhead vs raw Q4_0!**):
///   - `bytes[0..256]`:   4 rows × 64 bytes of split nibbles (`lo = elem 0..63`, `hi = elem 64..127`)
///   - `bytes[256..288]`: 4 rows × 4 `f16` scales (`16` u16s = 32 bytes -> 1 single `_mm512_cvtph_ps`!)
pub struct PackedQ4_0 {
    pub n: usize,
    pub k: usize,
    pub n_strips: usize,
    pub n_groups: usize,
    pub tiles: AlignedBuf,
}

pub const Q4_TILE_BYTES: usize = 288; // 256B nibbles + 32B f16 scales (exact same byte count as raw Q4_0!)

impl PackedQ4_0 {
    pub fn from_raw_q4_0(raw: &[u8], n: usize, k: usize) -> Option<Self> {
        if n == 0 || k == 0 || n % PACK_STRIP_N != 0 || k % PACK_GROUP_K != 0 {
            return None;
        }
        let n_blocks = k / Q4_0_GROUP_SIZE;
        let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
        if raw.len() < n * row_bytes {
            return None;
        }
        let n_strips = n / PACK_STRIP_N;
        let n_groups = k / PACK_GROUP_K;
        let total_bytes = n_strips * n_groups * Q4_TILE_BYTES;
        let mut tiles = AlignedBuf::new_uninit(total_bytes);
        let dst_base = tiles.as_mut_ptr() as usize;
        let src_base = raw.as_ptr() as usize;

        pool::parallel_for_threads(n_strips, |tid, n_threads| {
            let s0 = (tid * n_strips) / n_threads;
            let s1 = ((tid + 1) * n_strips) / n_threads;
            for s in s0..s1 {
                for g in 0..n_groups {
                    let tile_off = (s * n_groups + g) * Q4_TILE_BYTES;
                    let tile_pk = unsafe { (dst_base as *mut u8).add(tile_off) };
                    let tile_sc = unsafe { (dst_base as *mut u8).add(tile_off + 256) as *mut u16 };
                    for r in 0..4 {
                        let row_idx = s * 4 + r;
                        let row_ptr = unsafe { (src_base as *const u8).add(row_idx * row_bytes) };
                        let dst_r = unsafe { tile_pk.add(r * 64) };
                        let sc_r = unsafe { tile_sc.add(r * 4) };
                        let mut nib_lo = [0u8; 64];
                        let mut nib_hi = [0u8; 64];
                        for sub in 0..4 {
                            let blk = g * 4 + sub;
                            let bp = unsafe { row_ptr.add(blk * Q4_0_BLOCK_BYTES) };
                            let sc_bits = unsafe { u16::from_le_bytes([*bp, *bp.add(1)]) };
                            unsafe { *sc_r.add(sub) = sc_bits };
                            let dst_nib = if sub < 2 {
                                &mut nib_lo[sub * 32..(sub + 1) * 32]
                            } else {
                                &mut nib_hi[(sub - 2) * 32..(sub - 1) * 32]
                            };
                            for p in 0..16 {
                                let byte = unsafe { *bp.add(2 + p) };
                                dst_nib[2 * p] = byte & 0x0F;
                                dst_nib[2 * p + 1] = (byte >> 4) & 0x0F;
                            }
                        }
                        for i in 0..64 {
                            unsafe { *dst_r.add(i) = nib_lo[i] | (nib_hi[i] << 4) };
                        }
                    }
                }
            }
        });

        Some(Self {
            n,
            k,
            n_strips,
            n_groups,
            tiles,
        })
    }

    /// Pack a subset of rows `ids` from a full `Q4_0` matrix (for L3-resident Shortlist `lm_head`!).
    pub fn from_raw_q4_0_subset(raw: &[u8], full_n: usize, k: usize, ids: &[u32]) -> Option<Self> {
        let n = ids.len();
        if n == 0 || k == 0 || n % PACK_STRIP_N != 0 || k % PACK_GROUP_K != 0 {
            return None;
        }
        let n_blocks = k / Q4_0_GROUP_SIZE;
        let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
        if raw.len() < full_n * row_bytes {
            return None;
        }
        let n_strips = n / PACK_STRIP_N;
        let n_groups = k / PACK_GROUP_K;
        let total_bytes = n_strips * n_groups * Q4_TILE_BYTES;
        let mut tiles = AlignedBuf::new_uninit(total_bytes);
        let dst_base = tiles.as_mut_ptr() as usize;
        let src_base = raw.as_ptr() as usize;

        pool::parallel_for_threads(n_strips, |tid, n_threads| {
            let s0 = (tid * n_strips) / n_threads;
            let s1 = ((tid + 1) * n_strips) / n_threads;
            for s in s0..s1 {
                for g in 0..n_groups {
                    let tile_off = (s * n_groups + g) * Q4_TILE_BYTES;
                    let tile_pk = unsafe { (dst_base as *mut u8).add(tile_off) };
                    let tile_sc = unsafe { (dst_base as *mut u8).add(tile_off + 256) as *mut u16 };
                    for r in 0..4 {
                        let row_idx = (ids[s * 4 + r] as usize).min(full_n - 1);
                        let row_ptr = unsafe { (src_base as *const u8).add(row_idx * row_bytes) };
                        let dst_r = unsafe { tile_pk.add(r * 64) };
                        let sc_r = unsafe { tile_sc.add(r * 4) };
                        let mut nib_lo = [0u8; 64];
                        let mut nib_hi = [0u8; 64];
                        for sub in 0..4 {
                            let blk = g * 4 + sub;
                            let bp = unsafe { row_ptr.add(blk * Q4_0_BLOCK_BYTES) };
                            let sc_bits = unsafe { u16::from_le_bytes([*bp, *bp.add(1)]) };
                            unsafe { *sc_r.add(sub) = sc_bits };
                            let dst_nib = if sub < 2 {
                                &mut nib_lo[sub * 32..(sub + 1) * 32]
                            } else {
                                &mut nib_hi[(sub - 2) * 32..(sub - 1) * 32]
                            };
                            for p in 0..16 {
                                let byte = unsafe { *bp.add(2 + p) };
                                dst_nib[2 * p] = byte & 0x0F;
                                dst_nib[2 * p + 1] = (byte >> 4) & 0x0F;
                            }
                        }
                        for i in 0..64 {
                            unsafe { *dst_r.add(i) = nib_lo[i] | (nib_hi[i] << 4) };
                        }
                    }
                }
            }
        });

        Some(Self {
            n,
            k,
            n_strips,
            n_groups,
            tiles,
        })
    }
}

/// 64B-aligned 4-row-interleaved pre-flipped (`b ^ 0x80`) `INT8` matrix (`N % 4 == 0`, `K % 128 == 0`).
///
/// Layout per `(strip = row/4, group = col/128)` tile (`512` bytes = `8` cache lines):
///   - `bytes[0..512]`: 4 rows × 128 unsigned bytes (`(b_i8 as u8) ^ 0x80`)!
pub struct PackedQ8 {
    pub n: usize,
    pub k: usize,
    pub n_strips: usize,
    pub n_groups: usize,
    pub tiles: AlignedBuf,
    pub scales: Vec<f32>,
}

pub const Q8_TILE_BYTES: usize = 512; // 4 rows * 128 bytes

impl PackedQ8 {
    pub fn from_raw_q8(data: &[i8], scales: &[f32], n: usize, k: usize) -> Option<Self> {
        if n == 0 || k == 0 || n % PACK_STRIP_N != 0 || k % PACK_GROUP_K != 0 {
            return None;
        }
        if data.len() < n * k || scales.len() < n {
            return None;
        }
        let n_strips = n / PACK_STRIP_N;
        let n_groups = k / PACK_GROUP_K;
        let mut tiles = AlignedBuf::new_uninit(n_strips * n_groups * Q8_TILE_BYTES);
        let dst_base = tiles.as_mut_ptr() as usize;
        let src_base = data.as_ptr() as usize;

        pool::parallel_for_threads(n_strips, |tid, n_threads| {
            let s0 = (tid * n_strips) / n_threads;
            let s1 = ((tid + 1) * n_strips) / n_threads;
            for s in s0..s1 {
                for g in 0..n_groups {
                    let tile_off = (s * n_groups + g) * Q8_TILE_BYTES;
                    let tile_ptr = unsafe { (dst_base as *mut u8).add(tile_off) };
                    let g_off = g * PACK_GROUP_K;
                    for r in 0..4 {
                        let row_idx = s * 4 + r;
                        let src_p = unsafe { (src_base as *const u8).add(row_idx * k + g_off) };
                        let dst_p = unsafe { tile_ptr.add(r * 128) };
                        for i in 0..128 {
                            unsafe { *dst_p.add(i) = *src_p.add(i) ^ 0x80 };
                        }
                    }
                }
            }
        });

        Some(Self {
            n,
            k,
            n_strips,
            n_groups,
            tiles,
            scales: scales[..n].to_vec(),
        })
    }

    pub fn from_raw_q8_subset(data: &[i8], scales: &[f32], full_n: usize, k: usize, ids: &[u32]) -> Option<Self> {
        let n = ids.len();
        if n == 0 || k == 0 || n % PACK_STRIP_N != 0 || k % PACK_GROUP_K != 0 {
            return None;
        }
        if data.len() < full_n * k || scales.len() < full_n {
            return None;
        }
        let n_strips = n / PACK_STRIP_N;
        let n_groups = k / PACK_GROUP_K;
        let mut tiles = AlignedBuf::new_uninit(n_strips * n_groups * Q8_TILE_BYTES);
        let dst_base = tiles.as_mut_ptr() as usize;
        let src_base = data.as_ptr() as usize;
        let mut sub_scales = vec![0.0f32; n];
        for (i, &id) in ids.iter().enumerate() {
            sub_scales[i] = scales[(id as usize).min(full_n - 1)];
        }

        pool::parallel_for_threads(n_strips, |tid, n_threads| {
            let s0 = (tid * n_strips) / n_threads;
            let s1 = ((tid + 1) * n_strips) / n_threads;
            for s in s0..s1 {
                for g in 0..n_groups {
                    let tile_off = (s * n_groups + g) * Q8_TILE_BYTES;
                    let tile_ptr = unsafe { (dst_base as *mut u8).add(tile_off) };
                    let g_off = g * PACK_GROUP_K;
                    for r in 0..4 {
                        let row_idx = (ids[s * 4 + r] as usize).min(full_n - 1);
                        let src_p = unsafe { (src_base as *const u8).add(row_idx * k + g_off) };
                        let dst_p = unsafe { tile_ptr.add(r * 128) };
                        for i in 0..128 {
                            unsafe { *dst_p.add(i) = *src_p.add(i) ^ 0x80 };
                        }
                    }
                }
            }
        });

        Some(Self {
            n,
            k,
            n_strips,
            n_groups,
            tiles,
            scales: sub_scales,
        })
    }
}

pub enum PackedMatrix {
    Q4(PackedQ4_0),
    Q8(PackedQ8),
}

impl PackedMatrix {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            PackedMatrix::Q4(p) => p.n,
            PackedMatrix::Q8(p) => p.n,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        match self {
            PackedMatrix::Q4(p) => p.k,
            PackedMatrix::Q8(p) => p.k,
        }
    }
}

// =============================================================================
// Vectorized Fast GeLU (Padé [7/6] Rational `tanh`, max err < 2e-6 on [-4.5, 4.5])
// =============================================================================

#[inline(always)]
pub fn fast_gelu_tanh_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const COEFF: f32 = 0.044715;
    let z = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    let az = z.abs();
    let t = if az >= 4.97 {
        z.signum()
    } else {
        let z2 = z * z;
        // Padé [7/6] rational approximant to tanh(z), max err < 1e-6 on |z| < 4.97!
        let num = z * (135135.0 + z2 * (17325.0 + z2 * (378.0 + z2)));
        let den = 135135.0 + z2 * (62370.0 + z2 * (3150.0 + z2 * 28.0));
        num / den
    };
    0.5 * x * (1.0 + t)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn gelu_mul_slice_avx512(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let len = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let v_k0 = _mm512_set1_ps(0.7978845608028654);
    let v_k1 = _mm512_set1_ps(0.044715);
    let v_half = _mm512_set1_ps(0.5);
    let v_one = _mm512_set1_ps(1.0);
    let v_neg_one = _mm512_set1_ps(-1.0);
    let v_c0 = _mm512_set1_ps(135135.0);
    let v_n1 = _mm512_set1_ps(17325.0);
    let v_n2 = _mm512_set1_ps(378.0);
    let v_d1 = _mm512_set1_ps(62370.0);
    let v_d2 = _mm512_set1_ps(3150.0);
    let v_d3 = _mm512_set1_ps(28.0);
    let v_clamp = _mm512_set1_ps(4.97);
    let v_nclamp = _mm512_set1_ps(-4.97);

    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let x = _mm512_loadu_ps(gp.add(i));
            let u = _mm512_loadu_ps(up_p.add(i));
            let x2 = _mm512_mul_ps(x, x);
            let x3 = _mm512_mul_ps(x2, x);
            let z_raw = _mm512_mul_ps(v_k0, _mm512_fmadd_ps(v_k1, x3, x));
            let z = _mm512_min_ps(_mm512_max_ps(z_raw, v_nclamp), v_clamp);
            let z2 = _mm512_mul_ps(z, z);
            let num = _mm512_mul_ps(
                z,
                _mm512_fmadd_ps(z2, _mm512_fmadd_ps(z2, _mm512_add_ps(v_n2, z2), v_n1), v_c0),
            );
            let den = _mm512_fmadd_ps(
                z2,
                _mm512_fmadd_ps(z2, _mm512_fmadd_ps(z2, v_d3, v_d2), v_d1),
                v_c0,
            );
            let t = _mm512_min_ps(_mm512_max_ps(_mm512_div_ps(num, den), v_neg_one), v_one);
            let g = _mm512_mul_ps(_mm512_mul_ps(v_half, x), _mm512_add_ps(v_one, t));
            _mm512_storeu_ps(gp.add(i), _mm512_mul_ps(g, u));
        }
        i += 16;
    }
    while i < len {
        gate[i] = fast_gelu_tanh_scalar(gate[i]) * up[i];
        i += 1;
    }
}

#[inline]
pub fn gelu_mul_slice_fast(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { gelu_mul_slice_avx512(gate, up) };
        return;
    }
    let len = gate.len().min(up.len());
    for i in 0..len {
        gate[i] = gelu_pytorch_tanh(gate[i]) * up[i];
    }
}

// =============================================================================
// AVX-512 VNNI Activation Quantization Helpers (matches avx512.rs bit-for-bit!)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quant_a_q4_avx512(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm512_set1_ps(-127.0);
    let v_max = _mm512_set1_ps(127.0);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    for g in 0..n_groups {
        let g_base = g * PACK_GROUP_K;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quant_a_q8_avx512(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm512_set1_ps(-127.0);
    let v_max = _mm512_set1_ps(127.0);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let ones = _mm512_set1_epi8(1);
    let zero = _mm512_setzero_si512();
    for g in 0..n_groups {
        let base = g * PACK_GROUP_K;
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
                _mm_storeu_si128(dst.add(base + s * 16) as *mut __m128i, _mm512_cvtepi32_epi8(qi));
            }
            let a0 = _mm512_loadu_si512(dst.add(base) as *const __m512i);
            let a1 = _mm512_loadu_si512(dst.add(base + 64) as *const __m512i);
            let asum = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, ones, a0), ones, a1);
            let neg_b = _mm512_sub_epi32(zero, _mm512_slli_epi32(asum, 7));
            _mm512_storeu_si512(neg_dst.add(g * 16) as *mut __m512i, neg_b);
        }
    }
}

// =============================================================================
// AVX-512 VNNI Packed Q4_0 Microkernels (M = 1, 2, 3, 4 — 100% Bit-Identical!)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q4_m1_avx512(
    a_ptr: *const i8,
    a_sc: *const f32,
    a_neg: *const i32,
    strip_ptr: *const u8,
    n_groups: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let perm23 = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    let p_r0_01 = perm01;
    let p_r0_23 = perm23;
    let p_r1_01 = _mm512_set_epi32(5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);
    let p_r1_23 = _mm512_set_epi32(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6);
    let p_r2_01 = _mm512_set_epi32(9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8);
    let p_r2_23 = _mm512_set_epi32(11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10);
    let p_r3_01 = _mm512_set_epi32(13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12);
    let p_r3_23 = _mm512_set_epi32(15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14);
    let mut c0 = _mm512_setzero_ps();
    let mut c1 = _mm512_setzero_ps();
    let mut c2 = _mm512_setzero_ps();
    let mut c3 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q4_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q4_TILE_BYTES * 2) as *const i8);

            let asc = _mm512_set1_ps(*a_sc.add(g));
            let a0 = _mm512_loadu_si512(a_ptr.add(g * 128) as *const __m512i);
            let a1 = _mm512_loadu_si512(a_ptr.add(g * 128 + 64) as *const __m512i);
            let n4 = _mm512_castsi128_si512(_mm_loadu_si128(a_neg.add(g * 4) as *const __m128i));
            let neg0 = _mm512_permutexvar_epi32(perm01, n4);
            let neg1 = _mm512_permutexvar_epi32(perm23, n4);
            // Convert ALL 16 f16 scales (4 rows x 4 blocks) in ONE instruction and pre-multiply by asc!
            let sc16 = _mm512_mul_ps(asc, _mm512_cvtph_ps(_mm256_loadu_si256(tp.add(256) as *const __m256i)));

            macro_rules! row_step {
                ($r:expr, $p01:ident, $p23:ident, $acc:ident) => {{
                    let pk = _mm512_loadu_si512(tp.add($r * 64) as *const __m512i);
                    let w_lo = _mm512_and_si512(pk, mask_0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                    let dp0 = _mm512_dpbusd_epi32(neg0, w_lo, a0);
                    let dp1 = _mm512_dpbusd_epi32(neg1, w_hi, a1);
                    let s01 = _mm512_permutexvar_ps($p01, sc16);
                    let s23 = _mm512_permutexvar_ps($p23, sc16);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), s01, $acc);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), s23, $acc);
                }};
            }
            row_step!(0, p_r0_01, p_r0_23, c0);
            row_step!(1, p_r1_01, p_r1_23, c1);
            row_step!(2, p_r2_01, p_r2_23, c2);
            row_step!(3, p_r3_01, p_r3_23, c3);
        }
    }
    *out = [
        _mm512_reduce_add_ps(c0),
        _mm512_reduce_add_ps(c1),
        _mm512_reduce_add_ps(c2),
        _mm512_reduce_add_ps(c3),
    ];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q4_m2_avx512(
    a_ptrs: [*const i8; 2],
    a_scs: [*const f32; 2],
    a_negs: [*const i32; 2],
    strip_ptr: *const u8,
    n_groups: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let perm23 = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    let p_r0_01 = perm01; let p_r0_23 = perm23;
    let p_r1_01 = _mm512_set_epi32(5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);
    let p_r1_23 = _mm512_set_epi32(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6);
    let p_r2_01 = _mm512_set_epi32(9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8);
    let p_r2_23 = _mm512_set_epi32(11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10);
    let p_r3_01 = _mm512_set_epi32(13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12);
    let p_r3_23 = _mm512_set_epi32(15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14);
    let mut c00 = _mm512_setzero_ps(); let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps(); let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps(); let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps(); let mut c13 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q4_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q4_TILE_BYTES * 2) as *const i8);

            let asc0 = _mm512_set1_ps(*a_scs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_scs[1].add(g));
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);
            let n4_0 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[0].add(g * 4) as *const __m128i));
            let n4_1 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[1].add(g * 4) as *const __m128i));
            let neg0_0 = _mm512_permutexvar_epi32(perm01, n4_0);
            let neg0_1 = _mm512_permutexvar_epi32(perm23, n4_0);
            let neg1_0 = _mm512_permutexvar_epi32(perm01, n4_1);
            let neg1_1 = _mm512_permutexvar_epi32(perm23, n4_1);
            let sc16 = _mm512_cvtph_ps(_mm256_loadu_si256(tp.add(256) as *const __m256i));

            macro_rules! row_step {
                ($r:expr, $p01:ident, $p23:ident, $x0:ident, $x1:ident) => {{
                    let pk = _mm512_loadu_si512(tp.add($r * 64) as *const __m512i);
                    let w_lo = _mm512_and_si512(pk, mask_0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                    let b01 = _mm512_permutexvar_ps($p01, sc16);
                    let b23 = _mm512_permutexvar_ps($p23, sc16);
                    let dp0_0 = _mm512_dpbusd_epi32(neg0_0, w_lo, a0_0);
                    let dp0_1 = _mm512_dpbusd_epi32(neg0_1, w_hi, a0_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_0), _mm512_mul_ps(asc0, b01), $x0);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_1), _mm512_mul_ps(asc0, b23), $x0);
                    let dp1_0 = _mm512_dpbusd_epi32(neg1_0, w_lo, a1_0);
                    let dp1_1 = _mm512_dpbusd_epi32(neg1_1, w_hi, a1_1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_0), _mm512_mul_ps(asc1, b01), $x1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_1), _mm512_mul_ps(asc1, b23), $x1);
                }};
            }
            row_step!(0, p_r0_01, p_r0_23, c00, c10);
            row_step!(1, p_r1_01, p_r1_23, c01, c11);
            row_step!(2, p_r2_01, p_r2_23, c02, c12);
            row_step!(3, p_r3_01, p_r3_23, c03, c13);
        }
    }
    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q4_m3_avx512(
    a_ptrs: [*const i8; 3],
    a_scs: [*const f32; 3],
    a_negs: [*const i32; 3],
    strip_ptr: *const u8,
    n_groups: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let perm23 = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    let p_r0_01 = perm01; let p_r0_23 = perm23;
    let p_r1_01 = _mm512_set_epi32(5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);
    let p_r1_23 = _mm512_set_epi32(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6);
    let p_r2_01 = _mm512_set_epi32(9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8);
    let p_r2_23 = _mm512_set_epi32(11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10);
    let p_r3_01 = _mm512_set_epi32(13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12);
    let p_r3_23 = _mm512_set_epi32(15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14);
    let mut c00 = _mm512_setzero_ps(); let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps(); let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps(); let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps(); let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps(); let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps(); let mut c23 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q4_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q4_TILE_BYTES * 2) as *const i8);

            let asc0 = _mm512_set1_ps(*a_scs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_scs[1].add(g));
            let asc2 = _mm512_set1_ps(*a_scs[2].add(g));
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(g * 128) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(g * 128 + 64) as *const __m512i);
            let n4_0 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[0].add(g * 4) as *const __m128i));
            let n4_1 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[1].add(g * 4) as *const __m128i));
            let n4_2 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[2].add(g * 4) as *const __m128i));
            let neg0_0 = _mm512_permutexvar_epi32(perm01, n4_0); let neg0_1 = _mm512_permutexvar_epi32(perm23, n4_0);
            let neg1_0 = _mm512_permutexvar_epi32(perm01, n4_1); let neg1_1 = _mm512_permutexvar_epi32(perm23, n4_1);
            let neg2_0 = _mm512_permutexvar_epi32(perm01, n4_2); let neg2_1 = _mm512_permutexvar_epi32(perm23, n4_2);
            let sc16 = _mm512_cvtph_ps(_mm256_loadu_si256(tp.add(256) as *const __m256i));

            macro_rules! row_step {
                ($r:expr, $p01:ident, $p23:ident, $x0:ident, $x1:ident, $x2:ident) => {{
                    let pk = _mm512_loadu_si512(tp.add($r * 64) as *const __m512i);
                    let w_lo = _mm512_and_si512(pk, mask_0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                    let b01 = _mm512_permutexvar_ps($p01, sc16);
                    let b23 = _mm512_permutexvar_ps($p23, sc16);
                    let dp0_0 = _mm512_dpbusd_epi32(neg0_0, w_lo, a0_0);
                    let dp0_1 = _mm512_dpbusd_epi32(neg0_1, w_hi, a0_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_0), _mm512_mul_ps(asc0, b01), $x0);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_1), _mm512_mul_ps(asc0, b23), $x0);
                    let dp1_0 = _mm512_dpbusd_epi32(neg1_0, w_lo, a1_0);
                    let dp1_1 = _mm512_dpbusd_epi32(neg1_1, w_hi, a1_1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_0), _mm512_mul_ps(asc1, b01), $x1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_1), _mm512_mul_ps(asc1, b23), $x1);
                    let dp2_0 = _mm512_dpbusd_epi32(neg2_0, w_lo, a2_0);
                    let dp2_1 = _mm512_dpbusd_epi32(neg2_1, w_hi, a2_1);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2_0), _mm512_mul_ps(asc2, b01), $x2);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2_1), _mm512_mul_ps(asc2, b23), $x2);
                }};
            }
            row_step!(0, p_r0_01, p_r0_23, c00, c10, c20);
            row_step!(1, p_r1_01, p_r1_23, c01, c11, c21);
            row_step!(2, p_r2_01, p_r2_23, c02, c12, c22);
            row_step!(3, p_r3_01, p_r3_23, c03, c13, c23);
        }
    }
    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q4_m4_avx512(
    a_ptrs: [*const i8; 4],
    a_scs: [*const f32; 4],
    a_negs: [*const i32; 4],
    strip_ptr: *const u8,
    n_groups: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let perm01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let perm23 = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    let p_r0_01 = perm01; let p_r0_23 = perm23;
    let p_r1_01 = _mm512_set_epi32(5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);
    let p_r1_23 = _mm512_set_epi32(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6);
    let p_r2_01 = _mm512_set_epi32(9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8);
    let p_r2_23 = _mm512_set_epi32(11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10);
    let p_r3_01 = _mm512_set_epi32(13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12);
    let p_r3_23 = _mm512_set_epi32(15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14);
    let mut c00 = _mm512_setzero_ps(); let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps(); let mut c03 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps(); let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps(); let mut c13 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps(); let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps(); let mut c23 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps(); let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps(); let mut c33 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q4_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q4_TILE_BYTES * 2) as *const i8);

            let asc0 = _mm512_set1_ps(*a_scs[0].add(g));
            let asc1 = _mm512_set1_ps(*a_scs[1].add(g));
            let asc2 = _mm512_set1_ps(*a_scs[2].add(g));
            let asc3 = _mm512_set1_ps(*a_scs[3].add(g));
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(g * 128) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(g * 128 + 64) as *const __m512i);
            let a3_0 = _mm512_loadu_si512(a_ptrs[3].add(g * 128) as *const __m512i);
            let a3_1 = _mm512_loadu_si512(a_ptrs[3].add(g * 128 + 64) as *const __m512i);
            let n4_0 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[0].add(g * 4) as *const __m128i));
            let n4_1 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[1].add(g * 4) as *const __m128i));
            let n4_2 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[2].add(g * 4) as *const __m128i));
            let n4_3 = _mm512_castsi128_si512(_mm_loadu_si128(a_negs[3].add(g * 4) as *const __m128i));
            let neg0_0 = _mm512_permutexvar_epi32(perm01, n4_0); let neg0_1 = _mm512_permutexvar_epi32(perm23, n4_0);
            let neg1_0 = _mm512_permutexvar_epi32(perm01, n4_1); let neg1_1 = _mm512_permutexvar_epi32(perm23, n4_1);
            let neg2_0 = _mm512_permutexvar_epi32(perm01, n4_2); let neg2_1 = _mm512_permutexvar_epi32(perm23, n4_2);
            let neg3_0 = _mm512_permutexvar_epi32(perm01, n4_3); let neg3_1 = _mm512_permutexvar_epi32(perm23, n4_3);
            let sc16 = _mm512_cvtph_ps(_mm256_loadu_si256(tp.add(256) as *const __m256i));

            macro_rules! row_step {
                ($r:expr, $p01:ident, $p23:ident, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {{
                    let pk = _mm512_loadu_si512(tp.add($r * 64) as *const __m512i);
                    let w_lo = _mm512_and_si512(pk, mask_0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                    let b01 = _mm512_permutexvar_ps($p01, sc16);
                    let b23 = _mm512_permutexvar_ps($p23, sc16);
                    let dp0_0 = _mm512_dpbusd_epi32(neg0_0, w_lo, a0_0);
                    let dp0_1 = _mm512_dpbusd_epi32(neg0_1, w_hi, a0_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_0), _mm512_mul_ps(asc0, b01), $x0);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0_1), _mm512_mul_ps(asc0, b23), $x0);
                    let dp1_0 = _mm512_dpbusd_epi32(neg1_0, w_lo, a1_0);
                    let dp1_1 = _mm512_dpbusd_epi32(neg1_1, w_hi, a1_1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_0), _mm512_mul_ps(asc1, b01), $x1);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1_1), _mm512_mul_ps(asc1, b23), $x1);
                    let dp2_0 = _mm512_dpbusd_epi32(neg2_0, w_lo, a2_0);
                    let dp2_1 = _mm512_dpbusd_epi32(neg2_1, w_hi, a2_1);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2_0), _mm512_mul_ps(asc2, b01), $x2);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2_1), _mm512_mul_ps(asc2, b23), $x2);
                    let dp3_0 = _mm512_dpbusd_epi32(neg3_0, w_lo, a3_0);
                    let dp3_1 = _mm512_dpbusd_epi32(neg3_1, w_hi, a3_1);
                    $x3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3_0), _mm512_mul_ps(asc3, b01), $x3);
                    $x3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3_1), _mm512_mul_ps(asc3, b23), $x3);
                }};
            }
            row_step!(0, p_r0_01, p_r0_23, c00, c10, c20, c30);
            row_step!(1, p_r1_01, p_r1_23, c01, c11, c21, c31);
            row_step!(2, p_r2_01, p_r2_23, c02, c12, c22, c32);
            row_step!(3, p_r3_01, p_r3_23, c03, c13, c23, c33);
        }
    }
    out[0] = [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)];
    out[1] = [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)];
    out[2] = [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)];
    out[3] = [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)];
}

// =============================================================================
// AVX-512 VNNI Packed Q8 Microkernels (Pre-Flipped `b ^ 0x80` -> ZERO XOR!)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q8_m1_avx512(
    a_ptr: *const i8,
    a_sc: *const f32,
    a_neg: *const i32,
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    n_groups: usize,
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let mut f0 = _mm512_setzero_ps();
    let mut f1 = _mm512_setzero_ps();
    let mut f2 = _mm512_setzero_ps();
    let mut f3 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q8_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 128) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 256) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 384) as *const i8);

            let vs = _mm512_set1_ps(*a_sc.add(g));
            let neg = _mm512_loadu_si512(a_neg.add(g * 16) as *const __m512i);
            let a0 = _mm512_loadu_si512(a_ptr.add(g * 128) as *const __m512i);
            let a1 = _mm512_loadu_si512(a_ptr.add(g * 128 + 64) as *const __m512i);

            macro_rules! row_step {
                ($r:expr, $acc:ident) => {{
                    let b0 = _mm512_load_si512(tp.add($r * 128) as *const __m512i);
                    let b1 = _mm512_load_si512(tp.add($r * 128 + 64) as *const __m512i);
                    let dp = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg, b0, a0), b1, a1);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vs, $acc);
                }};
            }
            row_step!(0, f0);
            row_step!(1, f1);
            row_step!(2, f2);
            row_step!(3, f3);
        }
    }
    *out = [
        _mm512_reduce_add_ps(f0) * b_sc[0],
        _mm512_reduce_add_ps(f1) * b_sc[1],
        _mm512_reduce_add_ps(f2) * b_sc[2],
        _mm512_reduce_add_ps(f3) * b_sc[3],
    ];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q8_m2_avx512(
    a_ptrs: [*const i8; 2],
    a_scs: [*const f32; 2],
    a_negs: [*const i32; 2],
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 2],
) {
    use std::arch::x86_64::*;
    let mut f00 = _mm512_setzero_ps(); let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps(); let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps(); let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps(); let mut f13 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q8_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 256) as *const i8);
            let vs0 = _mm512_set1_ps(*a_scs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_scs[1].add(g));
            let neg0 = _mm512_loadu_si512(a_negs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_negs[1].add(g * 16) as *const __m512i);
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);

            macro_rules! row_step {
                ($r:expr, $x0:ident, $x1:ident) => {{
                    let b0 = _mm512_load_si512(tp.add($r * 128) as *const __m512i);
                    let b1 = _mm512_load_si512(tp.add($r * 128 + 64) as *const __m512i);
                    let dp0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b0, a0_0), b1, a0_1);
                    let dp1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b0, a1_0), b1, a1_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), vs0, $x0);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), vs1, $x1);
                }};
            }
            row_step!(0, f00, f10);
            row_step!(1, f01, f11);
            row_step!(2, f02, f12);
            row_step!(3, f03, f13);
        }
    }
    out[0] = [
        _mm512_reduce_add_ps(f00) * b_sc[0], _mm512_reduce_add_ps(f01) * b_sc[1],
        _mm512_reduce_add_ps(f02) * b_sc[2], _mm512_reduce_add_ps(f03) * b_sc[3],
    ];
    out[1] = [
        _mm512_reduce_add_ps(f10) * b_sc[0], _mm512_reduce_add_ps(f11) * b_sc[1],
        _mm512_reduce_add_ps(f12) * b_sc[2], _mm512_reduce_add_ps(f13) * b_sc[3],
    ];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q8_m3_avx512(
    a_ptrs: [*const i8; 3],
    a_scs: [*const f32; 3],
    a_negs: [*const i32; 3],
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 3],
) {
    use std::arch::x86_64::*;
    let mut f00 = _mm512_setzero_ps(); let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps(); let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps(); let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps(); let mut f13 = _mm512_setzero_ps();
    let mut f20 = _mm512_setzero_ps(); let mut f21 = _mm512_setzero_ps();
    let mut f22 = _mm512_setzero_ps(); let mut f23 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q8_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 256) as *const i8);
            let vs0 = _mm512_set1_ps(*a_scs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_scs[1].add(g));
            let vs2 = _mm512_set1_ps(*a_scs[2].add(g));
            let neg0 = _mm512_loadu_si512(a_negs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_negs[1].add(g * 16) as *const __m512i);
            let neg2 = _mm512_loadu_si512(a_negs[2].add(g * 16) as *const __m512i);
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(g * 128) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(g * 128 + 64) as *const __m512i);

            macro_rules! row_step {
                ($r:expr, $x0:ident, $x1:ident, $x2:ident) => {{
                    let b0 = _mm512_load_si512(tp.add($r * 128) as *const __m512i);
                    let b1 = _mm512_load_si512(tp.add($r * 128 + 64) as *const __m512i);
                    let dp0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b0, a0_0), b1, a0_1);
                    let dp1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b0, a1_0), b1, a1_1);
                    let dp2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg2, b0, a2_0), b1, a2_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), vs0, $x0);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), vs1, $x1);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), vs2, $x2);
                }};
            }
            row_step!(0, f00, f10, f20);
            row_step!(1, f01, f11, f21);
            row_step!(2, f02, f12, f22);
            row_step!(3, f03, f13, f23);
        }
    }
    out[0] = [
        _mm512_reduce_add_ps(f00) * b_sc[0], _mm512_reduce_add_ps(f01) * b_sc[1],
        _mm512_reduce_add_ps(f02) * b_sc[2], _mm512_reduce_add_ps(f03) * b_sc[3],
    ];
    out[1] = [
        _mm512_reduce_add_ps(f10) * b_sc[0], _mm512_reduce_add_ps(f11) * b_sc[1],
        _mm512_reduce_add_ps(f12) * b_sc[2], _mm512_reduce_add_ps(f13) * b_sc[3],
    ];
    out[2] = [
        _mm512_reduce_add_ps(f20) * b_sc[0], _mm512_reduce_add_ps(f21) * b_sc[1],
        _mm512_reduce_add_ps(f22) * b_sc[2], _mm512_reduce_add_ps(f23) * b_sc[3],
    ];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn strip_q8_m4_avx512(
    a_ptrs: [*const i8; 4],
    a_scs: [*const f32; 4],
    a_negs: [*const i32; 4],
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mut f00 = _mm512_setzero_ps(); let mut f01 = _mm512_setzero_ps();
    let mut f02 = _mm512_setzero_ps(); let mut f03 = _mm512_setzero_ps();
    let mut f10 = _mm512_setzero_ps(); let mut f11 = _mm512_setzero_ps();
    let mut f12 = _mm512_setzero_ps(); let mut f13 = _mm512_setzero_ps();
    let mut f20 = _mm512_setzero_ps(); let mut f21 = _mm512_setzero_ps();
    let mut f22 = _mm512_setzero_ps(); let mut f23 = _mm512_setzero_ps();
    let mut f30 = _mm512_setzero_ps(); let mut f31 = _mm512_setzero_ps();
    let mut f32 = _mm512_setzero_ps(); let mut f33 = _mm512_setzero_ps();

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q8_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 256) as *const i8);
            let vs0 = _mm512_set1_ps(*a_scs[0].add(g));
            let vs1 = _mm512_set1_ps(*a_scs[1].add(g));
            let vs2 = _mm512_set1_ps(*a_scs[2].add(g));
            let vs3 = _mm512_set1_ps(*a_scs[3].add(g));
            let neg0 = _mm512_loadu_si512(a_negs[0].add(g * 16) as *const __m512i);
            let neg1 = _mm512_loadu_si512(a_negs[1].add(g * 16) as *const __m512i);
            let neg2 = _mm512_loadu_si512(a_negs[2].add(g * 16) as *const __m512i);
            let neg3 = _mm512_loadu_si512(a_negs[3].add(g * 16) as *const __m512i);
            let a0_0 = _mm512_loadu_si512(a_ptrs[0].add(g * 128) as *const __m512i);
            let a0_1 = _mm512_loadu_si512(a_ptrs[0].add(g * 128 + 64) as *const __m512i);
            let a1_0 = _mm512_loadu_si512(a_ptrs[1].add(g * 128) as *const __m512i);
            let a1_1 = _mm512_loadu_si512(a_ptrs[1].add(g * 128 + 64) as *const __m512i);
            let a2_0 = _mm512_loadu_si512(a_ptrs[2].add(g * 128) as *const __m512i);
            let a2_1 = _mm512_loadu_si512(a_ptrs[2].add(g * 128 + 64) as *const __m512i);
            let a3_0 = _mm512_loadu_si512(a_ptrs[3].add(g * 128) as *const __m512i);
            let a3_1 = _mm512_loadu_si512(a_ptrs[3].add(g * 128 + 64) as *const __m512i);

            macro_rules! row_step {
                ($r:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {{
                    let b0 = _mm512_load_si512(tp.add($r * 128) as *const __m512i);
                    let b1 = _mm512_load_si512(tp.add($r * 128 + 64) as *const __m512i);
                    let dp0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg0, b0, a0_0), b1, a0_1);
                    let dp1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg1, b0, a1_0), b1, a1_1);
                    let dp2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg2, b0, a2_0), b1, a2_1);
                    let dp3 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg3, b0, a3_0), b1, a3_1);
                    $x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), vs0, $x0);
                    $x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), vs1, $x1);
                    $x2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), vs2, $x2);
                    $x3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3), vs3, $x3);
                }};
            }
            row_step!(0, f00, f10, f20, f30);
            row_step!(1, f01, f11, f21, f31);
            row_step!(2, f02, f12, f22, f32);
            row_step!(3, f03, f13, f23, f33);
        }
    }
    out[0] = [
        _mm512_reduce_add_ps(f00) * b_sc[0], _mm512_reduce_add_ps(f01) * b_sc[1],
        _mm512_reduce_add_ps(f02) * b_sc[2], _mm512_reduce_add_ps(f03) * b_sc[3],
    ];
    out[1] = [
        _mm512_reduce_add_ps(f10) * b_sc[0], _mm512_reduce_add_ps(f11) * b_sc[1],
        _mm512_reduce_add_ps(f12) * b_sc[2], _mm512_reduce_add_ps(f13) * b_sc[3],
    ];
    out[2] = [
        _mm512_reduce_add_ps(f20) * b_sc[0], _mm512_reduce_add_ps(f21) * b_sc[1],
        _mm512_reduce_add_ps(f22) * b_sc[2], _mm512_reduce_add_ps(f23) * b_sc[3],
    ];
    out[3] = [
        _mm512_reduce_add_ps(f30) * b_sc[0], _mm512_reduce_add_ps(f31) * b_sc[1],
        _mm512_reduce_add_ps(f32) * b_sc[2], _mm512_reduce_add_ps(f33) * b_sc[3],
    ];
}

// =============================================================================
// AVX2 + FMA Packed Q4_0 & Q8 Microkernels (Exact Same 64B-Aligned Layout!)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(s64, s64);
    _mm_cvtss_f32(_mm_add_ss(s64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quant_a_q4_avx2(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let sign_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    for g in 0..n_groups {
        let g_base = g * PACK_GROUP_K;
        unsafe {
            let mut vmax = _mm256_setzero_ps();
            for s in 0..16 {
                let v = _mm256_loadu_ps(src.add(g_base + s * 8));
                let av = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), sign_mask));
                vmax = _mm256_max_ps(vmax, av);
            }
            let hi = _mm256_extractf128_ps::<1>(vmax);
            let lo = _mm256_castps256_ps128(vmax);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            let sc = (_mm_cvtss_f32(m1) / 127.0).max(1e-8);
            let vinv = _mm256_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            for sub in 0..4 {
                let blk = g * 4 + sub;
                let base = blk * Q4_0_GROUP_SIZE;
                let mut sum_q = 0i32;
                let mut tmp = [0i32; 8];
                for chunk in 0..4 {
                    let v = _mm256_loadu_ps(src.add(base + chunk * 8));
                    let q = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vinv), v_min), v_max));
                    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, q);
                    for j in 0..8 {
                        let qv = tmp[j];
                        *dst.add(base + chunk * 8 + j) = qv as i8;
                        sum_q += qv;
                    }
                }
                *neg_dst.add(blk) = -sum_q;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn strip_q4_m_avx2(
    m: usize,
    a_ptrs: [*const i8; 4],
    a_scs: [*const f32; 4],
    a_negs: [*const i32; 4],
    strip_ptr: *const u8,
    n_groups: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q4_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q4_TILE_BYTES * 2) as *const i8);

            let mut sc_f32 = [0.0f32; 16];
            _mm256_storeu_ps(sc_f32.as_mut_ptr(), _mm256_cvtph_ps(_mm_loadu_si128(tp.add(256) as *const __m128i)));
            _mm256_storeu_ps(sc_f32.as_mut_ptr().add(8), _mm256_cvtph_ps(_mm_loadu_si128(tp.add(272) as *const __m128i)));
            let mut a0 = [_mm256_setzero_si256(); 4];
            let mut a1 = [_mm256_setzero_si256(); 4];
            let mut a2 = [_mm256_setzero_si256(); 4];
            let mut a3 = [_mm256_setzero_si256(); 4];
            let mut asc = [_mm256_setzero_ps(); 4];
            let mut n0 = [_mm256_setzero_si256(); 4];
            let mut n1 = [_mm256_setzero_si256(); 4];
            let mut n2 = [_mm256_setzero_si256(); 4];
            let mut n3 = [_mm256_setzero_si256(); 4];
            for mi in 0..m {
                a0[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128) as *const __m256i);
                a1[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 32) as *const __m256i);
                a2[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 64) as *const __m256i);
                a3[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 96) as *const __m256i);
                asc[mi] = _mm256_set1_ps(*a_scs[mi].add(g));
                n0[mi] = _mm256_set1_epi32(*a_negs[mi].add(g * 4));
                n1[mi] = _mm256_set1_epi32(*a_negs[mi].add(g * 4 + 1));
                n2[mi] = _mm256_set1_epi32(*a_negs[mi].add(g * 4 + 2));
                n3[mi] = _mm256_set1_epi32(*a_negs[mi].add(g * 4 + 3));
            }

            for r in 0..4 {
                let pk0 = _mm256_loadu_si256(tp.add(r * 64) as *const __m256i);
                let pk1 = _mm256_loadu_si256(tp.add(r * 64 + 32) as *const __m256i);
                let w0 = _mm256_and_si256(pk0, mask_0f);
                let w1 = _mm256_and_si256(pk1, mask_0f);
                let w2 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask_0f);
                let w3 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask_0f);
                let s0 = _mm256_set1_ps(sc_f32[r * 4]);
                let s1 = _mm256_set1_ps(sc_f32[r * 4 + 1]);
                let s2 = _mm256_set1_ps(sc_f32[r * 4 + 2]);
                let s3 = _mm256_set1_ps(sc_f32[r * 4 + 3]);
                for mi in 0..m {
                    let d0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, a0[mi]), ones16), n0[mi]);
                    let d1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, a1[mi]), ones16), n1[mi]);
                    let d2 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w2, a2[mi]), ones16), n2[mi]);
                    let d3 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w3, a3[mi]), ones16), n3[mi]);
                    let mut v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(asc[mi], s0), acc[mi][r]);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(asc[mi], s1), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_mul_ps(asc[mi], s2), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_mul_ps(asc[mi], s3), v);
                    acc[mi][r] = v;
                }
            }
        }
    }
    for mi in 0..m {
        for r in 0..4 {
            out[mi][r] = unsafe { hsum256_ps(acc[mi][r]) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quant_a_q8_avx2(src: *const f32, dst: *mut i8, sc_dst: *mut f32, neg_dst: *mut i32, n_groups: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let sign_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    for g in 0..n_groups {
        let base = g * PACK_GROUP_K;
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
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            let sc = (_mm_cvtss_f32(m1) / 127.0).max(1e-8);
            let vinv = _mm256_set1_ps(1.0 / sc);
            *sc_dst.add(g) = sc;
            let mut tmp = [0i32; 8];
            for s in 0..16 {
                let v = _mm256_loadu_ps(src.add(base + s * 8));
                let q = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vinv), v_min), v_max));
                _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, q);
                for j in 0..8 {
                    *dst.add(base + s * 8 + j) = tmp[j] as i8;
                }
            }
            let mut asum = zero;
            for c in 0..4 {
                let av = _mm256_loadu_si256(dst.add(base + c * 32) as *const __m256i);
                asum = _mm256_add_epi32(asum, _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, av), ones16));
            }
            let neg_b = _mm256_sub_epi32(zero, _mm256_slli_epi32(asum, 7));
            _mm256_storeu_si256(neg_dst.add(g * 8) as *mut __m256i, neg_b);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn strip_q8_m_avx2(
    m: usize,
    a_ptrs: [*const i8; 4],
    a_scs: [*const f32; 4],
    a_negs: [*const i32; 4],
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    n_groups: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];

    for g in 0..n_groups {
        unsafe {
            let tp = strip_ptr.add(g * Q8_TILE_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(tp.add(Q8_TILE_BYTES * 2 + 256) as *const i8);
            let mut a0 = [_mm256_setzero_si256(); 4];
            let mut a1 = [_mm256_setzero_si256(); 4];
            let mut a2 = [_mm256_setzero_si256(); 4];
            let mut a3 = [_mm256_setzero_si256(); 4];
            let mut asc = [_mm256_setzero_ps(); 4];
            let mut neg = [_mm256_setzero_si256(); 4];
            for mi in 0..m {
                a0[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128) as *const __m256i);
                a1[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 32) as *const __m256i);
                a2[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 64) as *const __m256i);
                a3[mi] = _mm256_loadu_si256(a_ptrs[mi].add(g * 128 + 96) as *const __m256i);
                asc[mi] = _mm256_set1_ps(*a_scs[mi].add(g));
                neg[mi] = _mm256_loadu_si256(a_negs[mi].add(g * 8) as *const __m256i);
            }
            for r in 0..4 {
                let b0 = _mm256_load_si256(tp.add(r * 128) as *const __m256i);
                let b1 = _mm256_load_si256(tp.add(r * 128 + 32) as *const __m256i);
                let b2 = _mm256_load_si256(tp.add(r * 128 + 64) as *const __m256i);
                let b3 = _mm256_load_si256(tp.add(r * 128 + 96) as *const __m256i);
                for mi in 0..m {
                    let dp = _mm256_add_epi32(
                        neg[mi],
                        _mm256_add_epi32(
                            _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a0[mi]), ones16),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a1[mi]), ones16),
                            ),
                            _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(b2, a2[mi]), ones16),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(b3, a3[mi]), ones16),
                            ),
                        ),
                    );
                    acc[mi][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), asc[mi], acc[mi][r]);
                }
            }
        }
    }
    for mi in 0..m {
        for r in 0..4 {
            out[mi][r] = unsafe { hsum256_ps(acc[mi][r]) } * b_sc[r];
        }
    }
}

// =============================================================================
// Public High-Level Packed Dispatch (`gemm`, `dual_geglu`, `qkv`)
// =============================================================================

#[inline]
pub fn use_avx512_vnni(force_avx2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !force_avx2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = force_avx2;
        false
    }
}

#[inline]
pub fn has_packed_simd(force_avx2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use_avx512_vnni(force_avx2)
            || (std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = force_avx2;
        false
    }
}

#[cfg(target_arch = "x86_64")]
fn with_quant_q4<R>(m: usize, k: usize, a: &[f32], avx512: bool, f: impl FnOnce(usize, usize, usize) -> R) -> R {
    let n_groups = k / PACK_GROUP_K;
    let n_blocks = k / Q4_0_GROUP_SIZE;
    PACKED_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.aq.len() < m * k { sc.aq.resize(m * k, 0); }
        if sc.asc.len() < m * n_groups { sc.asc.resize(m * n_groups, 0.0); }
        if sc.aneg.len() < m * n_blocks { sc.aneg.resize(m * n_blocks, 0); }
        for i in 0..m {
            unsafe {
                if avx512 {
                    quant_a_q4_avx512(
                        a.as_ptr().add(i * k),
                        sc.aq.as_mut_ptr().add(i * k),
                        sc.asc.as_mut_ptr().add(i * n_groups),
                        sc.aneg.as_mut_ptr().add(i * n_blocks),
                        n_groups,
                    );
                } else {
                    quant_a_q4_avx2(
                        a.as_ptr().add(i * k),
                        sc.aq.as_mut_ptr().add(i * k),
                        sc.asc.as_mut_ptr().add(i * n_groups),
                        sc.aneg.as_mut_ptr().add(i * n_blocks),
                        n_groups,
                    );
                }
            }
        }
        f(sc.aq.as_ptr() as usize, sc.asc.as_ptr() as usize, sc.aneg.as_ptr() as usize)
    })
}

#[cfg(target_arch = "x86_64")]
fn with_quant_q8<R>(m: usize, k: usize, a: &[f32], avx512: bool, f: impl FnOnce(usize, usize, usize) -> R) -> R {
    let n_groups = k / PACK_GROUP_K;
    let neg_stride = if avx512 { 16 } else { 8 };
    PACKED_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.aq.len() < m * k { sc.aq.resize(m * k, 0); }
        if sc.asc.len() < m * n_groups { sc.asc.resize(m * n_groups, 0.0); }
        if sc.aneg.len() < m * n_groups * neg_stride { sc.aneg.resize(m * n_groups * neg_stride, 0); }
        for i in 0..m {
            unsafe {
                if avx512 {
                    quant_a_q8_avx512(
                        a.as_ptr().add(i * k),
                        sc.aq.as_mut_ptr().add(i * k),
                        sc.asc.as_mut_ptr().add(i * n_groups),
                        sc.aneg.as_mut_ptr().add(i * n_groups * 16),
                        n_groups,
                    );
                } else {
                    quant_a_q8_avx2(
                        a.as_ptr().add(i * k),
                        sc.aq.as_mut_ptr().add(i * k),
                        sc.asc.as_mut_ptr().add(i * n_groups),
                        sc.aneg.as_mut_ptr().add(i * n_groups * 8),
                        n_groups,
                    );
                }
            }
        }
        f(sc.aq.as_ptr() as usize, sc.asc.as_ptr() as usize, sc.aneg.as_ptr() as usize)
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn eval_q4_strip_chunk(
    m_cnt: usize,
    i0: usize,
    k: usize,
    n_groups: usize,
    n_blocks: usize,
    aq_ptr: *const i8,
    asc_ptr: *const f32,
    aneg_ptr: *const i32,
    strip_ptr: *const u8,
    avx512: bool,
    out: &mut [[f32; 4]; 4],
) {
    if avx512 {
        match m_cnt {
            1 => unsafe {
                strip_q4_m1_avx512(
                    aq_ptr.add(i0 * k),
                    asc_ptr.add(i0 * n_groups),
                    aneg_ptr.add(i0 * n_blocks),
                    strip_ptr,
                    n_groups,
                    &mut out[0],
                );
            },
            2 => unsafe {
                let mut o2 = [[0.0f32; 4]; 2];
                strip_q4_m2_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups)],
                    [aneg_ptr.add(i0 * n_blocks), aneg_ptr.add((i0 + 1) * n_blocks)],
                    strip_ptr,
                    n_groups,
                    &mut o2,
                );
                out[0] = o2[0];
                out[1] = o2[1];
            },
            3 => unsafe {
                let mut o3 = [[0.0f32; 4]; 3];
                strip_q4_m3_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k), aq_ptr.add((i0 + 2) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups), asc_ptr.add((i0 + 2) * n_groups)],
                    [aneg_ptr.add(i0 * n_blocks), aneg_ptr.add((i0 + 1) * n_blocks), aneg_ptr.add((i0 + 2) * n_blocks)],
                    strip_ptr,
                    n_groups,
                    &mut o3,
                );
                out[0] = o3[0];
                out[1] = o3[1];
                out[2] = o3[2];
            },
            _ => unsafe {
                strip_q4_m4_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k), aq_ptr.add((i0 + 2) * k), aq_ptr.add((i0 + 3) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups), asc_ptr.add((i0 + 2) * n_groups), asc_ptr.add((i0 + 3) * n_groups)],
                    [aneg_ptr.add(i0 * n_blocks), aneg_ptr.add((i0 + 1) * n_blocks), aneg_ptr.add((i0 + 2) * n_blocks), aneg_ptr.add((i0 + 3) * n_blocks)],
                    strip_ptr,
                    n_groups,
                    out,
                );
            },
        }
    } else {
        let mut ap = [std::ptr::null(); 4];
        let mut sp = [std::ptr::null(); 4];
        let mut np = [std::ptr::null(); 4];
        for r in 0..m_cnt {
            unsafe {
                ap[r] = aq_ptr.add((i0 + r) * k);
                sp[r] = asc_ptr.add((i0 + r) * n_groups);
                np[r] = aneg_ptr.add((i0 + r) * n_blocks);
            }
        }
        unsafe { strip_q4_m_avx2(m_cnt, ap, sp, np, strip_ptr, n_groups, out) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn eval_q8_strip_chunk(
    m_cnt: usize,
    i0: usize,
    k: usize,
    n_groups: usize,
    aq_ptr: *const i8,
    asc_ptr: *const f32,
    aneg_ptr: *const i32,
    strip_ptr: *const u8,
    b_sc: [f32; 4],
    avx512: bool,
    out: &mut [[f32; 4]; 4],
) {
    if avx512 {
        let ns = n_groups * 16;
        match m_cnt {
            1 => unsafe {
                strip_q8_m1_avx512(
                    aq_ptr.add(i0 * k),
                    asc_ptr.add(i0 * n_groups),
                    aneg_ptr.add(i0 * ns),
                    strip_ptr,
                    b_sc,
                    n_groups,
                    &mut out[0],
                );
            },
            2 => unsafe {
                let mut o2 = [[0.0f32; 4]; 2];
                strip_q8_m2_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups)],
                    [aneg_ptr.add(i0 * ns), aneg_ptr.add((i0 + 1) * ns)],
                    strip_ptr,
                    b_sc,
                    n_groups,
                    &mut o2,
                );
                out[0] = o2[0];
                out[1] = o2[1];
            },
            3 => unsafe {
                let mut o3 = [[0.0f32; 4]; 3];
                strip_q8_m3_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k), aq_ptr.add((i0 + 2) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups), asc_ptr.add((i0 + 2) * n_groups)],
                    [aneg_ptr.add(i0 * ns), aneg_ptr.add((i0 + 1) * ns), aneg_ptr.add((i0 + 2) * ns)],
                    strip_ptr,
                    b_sc,
                    n_groups,
                    &mut o3,
                );
                out[0] = o3[0];
                out[1] = o3[1];
                out[2] = o3[2];
            },
            _ => unsafe {
                strip_q8_m4_avx512(
                    [aq_ptr.add(i0 * k), aq_ptr.add((i0 + 1) * k), aq_ptr.add((i0 + 2) * k), aq_ptr.add((i0 + 3) * k)],
                    [asc_ptr.add(i0 * n_groups), asc_ptr.add((i0 + 1) * n_groups), asc_ptr.add((i0 + 2) * n_groups), asc_ptr.add((i0 + 3) * n_groups)],
                    [aneg_ptr.add(i0 * ns), aneg_ptr.add((i0 + 1) * ns), aneg_ptr.add((i0 + 2) * ns), aneg_ptr.add((i0 + 3) * ns)],
                    strip_ptr,
                    b_sc,
                    n_groups,
                    out,
                );
            },
        }
    } else {
        let ns = n_groups * 8;
        let mut ap = [std::ptr::null(); 4];
        let mut sp = [std::ptr::null(); 4];
        let mut np = [std::ptr::null(); 4];
        for r in 0..m_cnt {
            unsafe {
                ap[r] = aq_ptr.add((i0 + r) * k);
                sp[r] = asc_ptr.add((i0 + r) * n_groups);
                np[r] = aneg_ptr.add((i0 + r) * ns);
            }
        }
        unsafe { strip_q8_m_avx2(m_cnt, ap, sp, np, strip_ptr, b_sc, n_groups, out) };
    }
}

pub fn packed_gemm(m: usize, a: &[f32], w: &PackedMatrix, c: &mut [f32], force_avx2: bool) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let avx512 = use_avx512_vnni(force_avx2);
        let n = w.n();
        let k = w.k();
        ensure!(a.len() >= m * k && c.len() >= m * n);
        let c_addr = c.as_mut_ptr() as usize;
        match w {
            PackedMatrix::Q4(pq) => {
                let t_addr = pq.tiles.as_ptr() as usize;
                let n_strips = pq.n_strips;
                let n_groups = pq.n_groups;
                let n_blocks = k / Q4_0_GROUP_SIZE;
                let strip_bytes = n_groups * Q4_TILE_BYTES;

                with_quant_q4(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(n_strips, |tid, n_threads| {
                        let s0 = (tid * n_strips) / n_threads;
                        let s1 = ((tid + 1) * n_strips) / n_threads;
                        let mut out = [[0.0f32; 4]; 4];
                        for s in s0..s1 {
                            let sp = unsafe { (t_addr as *const u8).add(s * strip_bytes) };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q4_strip_chunk(
                                        mc, i0, k, n_groups, n_blocks,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        sp, avx512, &mut out,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_addr as *mut f32).add((i0 + r) * n + s * 4);
                                        std::ptr::copy_nonoverlapping(out[r].as_ptr(), dst, 4);
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
            }
            PackedMatrix::Q8(pq) => {
                let t_addr = pq.tiles.as_ptr() as usize;
                let sc_addr = pq.scales.as_ptr() as usize;
                let n_strips = pq.n_strips;
                let n_groups = pq.n_groups;
                let strip_bytes = n_groups * Q8_TILE_BYTES;

                with_quant_q8(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(n_strips, |tid, n_threads| {
                        let s0 = (tid * n_strips) / n_threads;
                        let s1 = ((tid + 1) * n_strips) / n_threads;
                        let mut out = [[0.0f32; 4]; 4];
                        for s in s0..s1 {
                            let sp = unsafe { (t_addr as *const u8).add(s * strip_bytes) };
                            let b_sc = unsafe {
                                let p = (sc_addr as *const f32).add(s * 4);
                                [*p, *p.add(1), *p.add(2), *p.add(3)]
                            };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q8_strip_chunk(
                                        mc, i0, k, n_groups,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        sp, b_sc, avx512, &mut out,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_addr as *mut f32).add((i0 + r) * n + s * 4);
                                        std::ptr::copy_nonoverlapping(out[r].as_ptr(), dst, 4);
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
            }
        }
        Ok(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (m, a, w, c, force_avx2);
        anyhow::bail!("packed_gemm requires x86_64")
    }
}

/// Fused Dual-GeGLU (`C = GeLU_tanh(A @ W_gate^T) * (A @ W_up^T)`) in 1 quant + 1 parallel barrier!
pub fn packed_dual_geglu(
    m: usize,
    a: &[f32],
    wg: &PackedMatrix,
    wu: &PackedMatrix,
    c: &mut [f32],
    force_avx2: bool,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let avx512 = use_avx512_vnni(force_avx2);
        let n = wg.n();
        let k = wg.k();
        ensure!(wu.n() == n && wu.k() == k && a.len() >= m * k && c.len() >= m * n);
        let c_addr = c.as_mut_ptr() as usize;
        match (wg, wu) {
            (PackedMatrix::Q4(pg), PackedMatrix::Q4(pu)) => {
                let tg_addr = pg.tiles.as_ptr() as usize;
                let tu_addr = pu.tiles.as_ptr() as usize;
                let n_strips = pg.n_strips;
                let n_groups = pg.n_groups;
                let n_blocks = k / Q4_0_GROUP_SIZE;
                let strip_bytes = n_groups * Q4_TILE_BYTES;

                with_quant_q4(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(n_strips, |tid, n_threads| {
                        let s0 = (tid * n_strips) / n_threads;
                        let s1 = ((tid + 1) * n_strips) / n_threads;
                        let mut og = [[0.0f32; 4]; 4];
                        let mut ou = [[0.0f32; 4]; 4];
                        for s in s0..s1 {
                            let spg = unsafe { (tg_addr as *const u8).add(s * strip_bytes) };
                            let spu = unsafe { (tu_addr as *const u8).add(s * strip_bytes) };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q4_strip_chunk(
                                        mc, i0, k, n_groups, n_blocks,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        spg, avx512, &mut og,
                                    );
                                    eval_q4_strip_chunk(
                                        mc, i0, k, n_groups, n_blocks,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        spu, avx512, &mut ou,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_addr as *mut f32).add((i0 + r) * n + s * 4);
                                        for j in 0..4 {
                                            *dst.add(j) = fast_gelu_tanh_scalar(og[r][j]) * ou[r][j];
                                        }
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
                Ok(())
            }
            (PackedMatrix::Q8(pg), PackedMatrix::Q8(pu)) => {
                let tg_addr = pg.tiles.as_ptr() as usize;
                let tu_addr = pu.tiles.as_ptr() as usize;
                let sg_addr = pg.scales.as_ptr() as usize;
                let su_addr = pu.scales.as_ptr() as usize;
                let n_strips = pg.n_strips;
                let n_groups = pg.n_groups;
                let strip_bytes = n_groups * Q8_TILE_BYTES;

                with_quant_q8(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(n_strips, |tid, n_threads| {
                        let s0 = (tid * n_strips) / n_threads;
                        let s1 = ((tid + 1) * n_strips) / n_threads;
                        let mut og = [[0.0f32; 4]; 4];
                        let mut ou = [[0.0f32; 4]; 4];
                        for s in s0..s1 {
                            let spg = unsafe { (tg_addr as *const u8).add(s * strip_bytes) };
                            let spu = unsafe { (tu_addr as *const u8).add(s * strip_bytes) };
                            let scg = unsafe {
                                let p = (sg_addr as *const f32).add(s * 4);
                                [*p, *p.add(1), *p.add(2), *p.add(3)]
                            };
                            let scu = unsafe {
                                let p = (su_addr as *const f32).add(s * 4);
                                [*p, *p.add(1), *p.add(2), *p.add(3)]
                            };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q8_strip_chunk(
                                        mc, i0, k, n_groups,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        spg, scg, avx512, &mut og,
                                    );
                                    eval_q8_strip_chunk(
                                        mc, i0, k, n_groups,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        spu, scu, avx512, &mut ou,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_addr as *mut f32).add((i0 + r) * n + s * 4);
                                        for j in 0..4 {
                                            *dst.add(j) = fast_gelu_tanh_scalar(og[r][j]) * ou[r][j];
                                        }
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
                Ok(())
            }
            _ => anyhow::bail!("Mismatched packed weight types in dual_geglu"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (m, a, wg, wu, c, force_avx2);
        anyhow::bail!("packed_dual_geglu requires x86_64")
    }
}

/// Fused Q + K + V projection in 1 quant + 1 parallel barrier!
#[allow(clippy::too_many_arguments)]
pub fn packed_qkv(
    m: usize,
    a: &[f32],
    wq: &PackedMatrix,
    wk: &PackedMatrix,
    wv: &PackedMatrix,
    cq: &mut [f32],
    ck: &mut [f32],
    cv: &mut [f32],
    force_avx2: bool,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let avx512 = use_avx512_vnni(force_avx2);
        let k = wq.k();
        let nq = wq.n();
        let nk = wk.n();
        let nv = wv.n();
        ensure!(wk.k() == k && wv.k() == k);
        let cq_addr = cq.as_mut_ptr() as usize;
        let ck_addr = ck.as_mut_ptr() as usize;
        let cv_addr = cv.as_mut_ptr() as usize;
        match (wq, wk, wv) {
            (PackedMatrix::Q4(pq), PackedMatrix::Q4(pk), PackedMatrix::Q4(pv)) => {
                let sq = pq.n_strips;
                let sk = pk.n_strips;
                let sv = pv.n_strips;
                let tot_s = sq + sk + sv;
                let n_groups = pq.n_groups;
                let n_blocks = k / Q4_0_GROUP_SIZE;
                let strip_bytes = n_groups * Q4_TILE_BYTES;
                let tq = pq.tiles.as_ptr() as usize;
                let tk = pk.tiles.as_ptr() as usize;
                let tv = pv.tiles.as_ptr() as usize;

                with_quant_q4(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(tot_s, |tid, n_threads| {
                        let s0 = (tid * tot_s) / n_threads;
                        let s1 = ((tid + 1) * tot_s) / n_threads;
                        let mut out = [[0.0f32; 4]; 4];
                        for gs in s0..s1 {
                            let (t_base, loc_s, c_base, n_out) = if gs < sq {
                                (tq, gs, cq_addr, nq)
                            } else if gs < sq + sk {
                                (tk, gs - sq, ck_addr, nk)
                            } else {
                                (tv, gs - sq - sk, cv_addr, nv)
                            };
                            let sp = unsafe { (t_base as *const u8).add(loc_s * strip_bytes) };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q4_strip_chunk(
                                        mc, i0, k, n_groups, n_blocks,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        sp, avx512, &mut out,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_base as *mut f32).add((i0 + r) * n_out + loc_s * 4);
                                        std::ptr::copy_nonoverlapping(out[r].as_ptr(), dst, 4);
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
                Ok(())
            }
            (PackedMatrix::Q8(pq), PackedMatrix::Q8(pk), PackedMatrix::Q8(pv)) => {
                let sq = pq.n_strips;
                let sk = pk.n_strips;
                let sv = pv.n_strips;
                let tot_s = sq + sk + sv;
                let n_groups = pq.n_groups;
                let strip_bytes = n_groups * Q8_TILE_BYTES;
                let tq = pq.tiles.as_ptr() as usize;
                let tk = pk.tiles.as_ptr() as usize;
                let tv = pv.tiles.as_ptr() as usize;
                let scq = pq.scales.as_ptr() as usize;
                let sck = pk.scales.as_ptr() as usize;
                let scv = pv.scales.as_ptr() as usize;

                with_quant_q8(m, k, a, avx512, |aq_addr, asc_addr, aneg_addr| {
                    pool::parallel_for_threads(tot_s, |tid, n_threads| {
                        let s0 = (tid * tot_s) / n_threads;
                        let s1 = ((tid + 1) * tot_s) / n_threads;
                        let mut out = [[0.0f32; 4]; 4];
                        for gs in s0..s1 {
                            let (t_base, sc_base, loc_s, c_base, n_out) = if gs < sq {
                                (tq, scq, gs, cq_addr, nq)
                            } else if gs < sq + sk {
                                (tk, sck, gs - sq, ck_addr, nk)
                            } else {
                                (tv, scv, gs - sq - sk, cv_addr, nv)
                            };
                            let sp = unsafe { (t_base as *const u8).add(loc_s * strip_bytes) };
                            let b_sc = unsafe {
                                let p = (sc_base as *const f32).add(loc_s * 4);
                                [*p, *p.add(1), *p.add(2), *p.add(3)]
                            };
                            let mut i0 = 0usize;
                            while i0 < m {
                                let mc = (m - i0).min(4);
                                unsafe {
                                    eval_q8_strip_chunk(
                                        mc, i0, k, n_groups,
                                        aq_addr as *const i8, asc_addr as *const f32, aneg_addr as *const i32,
                                        sp, b_sc, avx512, &mut out,
                                    );
                                    for r in 0..mc {
                                        let dst = (c_base as *mut f32).add((i0 + r) * n_out + loc_s * 4);
                                        std::ptr::copy_nonoverlapping(out[r].as_ptr(), dst, 4);
                                    }
                                }
                                i0 += mc;
                            }
                        }
                    });
                });
                Ok(())
            }
            _ => anyhow::bail!("Mismatched packed weight types in packed_qkv"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (m, a, wq, wk, wv, cq, ck, cv, force_avx2);
        anyhow::bail!("packed_qkv requires x86_64")
    }
}
