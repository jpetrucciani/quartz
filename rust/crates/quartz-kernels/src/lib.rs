pub mod apple;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod cuda_megakernel;
#[cfg(feature = "cuda")]
pub mod cuda_v3;
pub mod packed_cpu;
pub mod pool;
pub mod q3_cpu;
pub mod sparse_attn;

use anyhow::{Result, anyhow, ensure};
use half::f16;
use rayon::prelude::*;
use std::sync::Arc;

pub const Q4_0_GROUP_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q3_0_GROUP_SIZE: usize = 32;
pub const Q3_0_BLOCK_BYTES: usize = 14;

/// Hardware-agnostic compute backend for prefill-only GEMM across FP32, FP16, INT8, and Q4_0.
/// All GEMMs compute `C[M, N] = A[M, K] * B[N, K]^T` (row-major).
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;

    fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()>;

    fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()>;

    fn gemm_q8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_q8: &[i8],
        scales: &[f32],
        c: &mut [f32],
    ) -> Result<()>;

    fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()>;

    fn gemm_q3_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q3: &[u8], c: &mut [f32]) -> Result<()> {
        q3_cpu::gemm_q3_0_cpu(m, n, k, a, b_q3, c, false)
    }

    fn gemm_nvfp4(&self, m: usize, n: usize, k: usize, a: &[f32], b_nvfp4: &[u8], c: &mut [f32]) -> Result<()> {
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let fp4_bytes = n * (k / 2);
        let sc_bytes = n * (k / 16);
        let g_off = fp4_bytes + sc_bytes;
        anyhow::ensure!(a.len() >= m * k && b_nvfp4.len() >= g_off + 4 && c.len() >= m * n);
        let alpha = f32::from_le_bytes([b_nvfp4[g_off], b_nvfp4[g_off + 1], b_nvfp4[g_off + 2], b_nvfp4[g_off + 3]]);
        let fp4 = &b_nvfp4[..fp4_bytes];
        let scs = &b_nvfp4[fp4_bytes..g_off];
        let nb16 = k / 16;
        for i in 0..m {
            let arow = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let r_fp4 = &fp4[j * (k / 2)..(j + 1) * (k / 2)];
                let r_sc = &scs[j * nb16..(j + 1) * nb16];
                let mut acc = 0.0f32;
                for b in 0..nb16 {
                    let s_u8 = r_sc[b];
                    let exp = ((s_u8 >> 3) & 0xF) as i32;
                    let mant = (s_u8 & 0x7) as f32;
                    let sf = if exp == 0 { mant * (1.0 / 512.0) } else { (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7) };
                    let base_c = b * 16;
                    let mut b_acc = 0.0f32;
                    for p in 0..8 {
                        let byte = r_fp4[b * 8 + p];
                        b_acc += arow[base_c + p * 2] * LUT[(byte & 0xF) as usize]
                            + arow[base_c + p * 2 + 1] * LUT[((byte >> 4) & 0xF) as usize];
                    }
                    acc += b_acc * sf * alpha;
                }
                c[i * n + j] = acc;
            }
        }
        Ok(())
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
        q3_cpu::gemm_q3_0_dual_geglu_cpu(m, n, k, a, b_gate, b_up, c, false)
    }

    #[cfg(feature = "cuda")]
    fn as_cuda(&self) -> Option<&crate::cuda::CudaBackend> {
        None
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn as_metal(&self) -> Option<&crate::apple::metal_gpu::MetalBackend> {
        None
    }

    /// Fused `C = GeGLU(A @ B_gate^T, A @ B_up^T)` in a single activation quant + single parallel barrier!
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
        let mut up = vec![0.0f32; m * n];
        self.gemm_q4_0(m, n, k, a, b_gate, c)?;
        self.gemm_q4_0(m, n, k, a, b_up, &mut up)?;
        for i in 0..(m * n) {
            c[i] = gelu_pytorch_tanh(c[i]) * up[i];
        }
        Ok(())
    }

    /// Fused `C = GeGLU(A @ B_gate^T, A @ B_up^T)` for INT8 weights in a single activation quant + single barrier!
    #[allow(clippy::too_many_arguments)]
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
        let mut up = vec![0.0f32; m * n];
        self.gemm_q8(m, n, k, a, b_gate, sc_gate, c)?;
        self.gemm_q8(m, n, k, a, b_up, sc_up, &mut up)?;
        for i in 0..(m * n) {
            c[i] = gelu_pytorch_tanh(c[i]) * up[i];
        }
        Ok(())
    }

    /// Fused `Q, K, V = A @ [W_q; W_k; W_v]^T` for Q4_0 weights in a single activation quant + single barrier!
    #[allow(clippy::too_many_arguments)]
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
        self.gemm_q4_0(m, nq, k, a, wq, cq)?;
        self.gemm_q4_0(m, nk, k, a, wk, ck)?;
        self.gemm_q4_0(m, nv, k, a, wv, cv)?;
        Ok(())
    }

    /// Fused `Q, K, V = A @ [W_q; W_k; W_v]^T` for INT8 weights in a single activation quant + single barrier!
    #[allow(clippy::too_many_arguments)]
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
        self.gemm_q8(m, nq, k, a, wq, sq, cq)?;
        self.gemm_q8(m, nk, k, a, wk, sk, ck)?;
        self.gemm_q8(m, nv, k, a, wv, sv, cv)?;
        Ok(())
    }

    /// Fused zero-logits-write `lm_head + top-2 argmax` for Q4_0 weights:
    /// returns `(argmax_id, max1, max2)` per row without writing `M x 262,144` logits to DRAM!
    fn gemm_q4_0_top2(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8]) -> Result<Vec<(u32, f32, f32)>> {
        let mut c = vec![0.0f32; m * n];
        self.gemm_q4_0(m, n, k, a, b_q4, &mut c)?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut idx1 = 0u32;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            for (i, &v) in c[r * n..(r + 1) * n].iter().enumerate() {
                if v > max1 {
                    max2 = max1;
                    max1 = v;
                    idx1 = i as u32;
                } else if v > max2 {
                    max2 = v;
                }
            }
            out.push((idx1, max1, max2));
        }
        Ok(out)
    }

    /// Fused zero-logits-write `lm_head + top-2 argmax` for INT8 weights:
    /// returns `(argmax_id, max1, max2)` per row without writing `M x 262,144` logits to DRAM!
    fn gemm_q8_top2(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_q8: &[i8],
        scales: &[f32],
    ) -> Result<Vec<(u32, f32, f32)>> {
        let mut c = vec![0.0f32; m * n];
        self.gemm_q8(m, n, k, a, b_q8, scales, &mut c)?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut idx1 = 0u32;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            for (i, &v) in c[r * n..(r + 1) * n].iter().enumerate() {
                if v > max1 {
                    max2 = max1;
                    max1 = v;
                    idx1 = i as u32;
                } else if v > max2 {
                    max2 = v;
                }
            }
            out.push((idx1, max1, max2));
        }
        Ok(out)
    }
}

// ============================================================================
// Common Numerically-Exact Elementwise Ops (FP32)
// ============================================================================

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const COEFF: f32 = 0.044715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erff(x * INV_SQRT_2))
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn erff(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-ax * ax).exp();
    (sign * y) as f32
}

/// Fast SIMD-accelerated FP32 dot product (`sum(a[i] * b[i])`).
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { avx512::dot_f32_avx512_pub(a, b) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { avx512::dot_f32_avx2_pub(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Fast SIMD-accelerated AXPY: `out[i] += w * x[i]`.
#[inline]
pub fn axpy_f32_fast(w: f32, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { avx512::axpy_f32_avx512_pub(w, x, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { avx512::axpy_f32_avx2_pub(w, x, out) };
            return;
        }
    }
    for (o, &xv) in out.iter_mut().zip(x.iter()) {
        *o += w * xv;
    }
}

/// Gemma4RMSNorm: `x * (mean(x^2) + eps)^(-0.5) * weight` (weight is optional).
pub fn rms_norm_rows(x: &[f32], weight: Option<&[f32]>, rows: usize, dim: usize, eps: f32, out: &mut [f32]) {
    let run_row = |r: usize, dst: &mut [f32]| {
        let src = &x[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in src {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        let inv_rms = ((sum_sq / dim as f64) + eps as f64).powf(-0.5) as f32;
        if let Some(w) = weight {
            for i in 0..dim {
                dst[i] = src[i] * inv_rms * w[i];
            }
        } else {
            for i in 0..dim {
                dst[i] = src[i] * inv_rms;
            }
        }
    };

    if rows * dim < 262_144 || rows < 8 {
        for r in 0..rows {
            run_row(r, &mut out[r * dim..(r + 1) * dim]);
        }
    } else {
        let out_addr = out.as_mut_ptr() as usize;
        let chunk_rows = 8usize;
        let n_chunks = (rows + chunk_rows - 1) / chunk_rows;
        pool::parallel_for(n_chunks, |ci| {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            for r in r0..r1 {
                let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut f32).add(r * dim), dim) };
                run_row(r, dst);
            }
        });
    }
}

/// Standard PyTorch LayerNorm (`eps = 1e-5`): `(x - mean) / sqrt(var + eps) * w + b`.
pub fn layer_norm_rows(x: &[f32], weight: &[f32], bias: &[f32], rows: usize, dim: usize, eps: f32, out: &mut [f32]) {
    let run_row = |r: usize, dst: &mut [f32]| {
        let src = &x[r * dim..(r + 1) * dim];
        let mut mean = 0.0f64;
        for &v in src {
            mean += v as f64;
        }
        mean /= dim as f64;
        let mut var = 0.0f64;
        for &v in src {
            let d = v as f64 - mean;
            var += d * d;
        }
        var /= dim as f64;
        let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
        let mean_f = mean as f32;
        for i in 0..dim {
            dst[i] = (src[i] - mean_f) * inv_std * weight[i] + bias[i];
        }
    };

    if rows * dim < 262_144 || rows < 8 {
        for r in 0..rows {
            run_row(r, &mut out[r * dim..(r + 1) * dim]);
        }
    } else {
        let out_addr = out.as_mut_ptr() as usize;
        let chunk_rows = 8usize;
        let n_chunks = (rows + chunk_rows - 1) / chunk_rows;
        pool::parallel_for(n_chunks, |ci| {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            for r in r0..r1 {
                let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut f32).add(r * dim), dim) };
                run_row(r, dst);
            }
        });
    }
}

pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

// ============================================================================
// Reference CPU Backend (Pure Rust + Rayon)
// ============================================================================

pub struct ReferenceCpuBackend;

#[inline]
pub(crate) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let len = a.len();
    let chunks = len / 4;
    for i in 0..chunks {
        let idx = i * 4;
        acc0 += a[idx] * b[idx];
        acc1 += a[idx + 1] * b[idx + 1];
        acc2 += a[idx + 2] * b[idx + 2];
        acc3 += a[idx + 3] * b[idx + 3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for i in (chunks * 4)..len {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn dot_f16_scalar(a: &[f32], b_f16: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&av, &bv) in a.iter().zip(b_f16.iter()) {
        acc += av * f16::from_bits(bv).to_f32();
    }
    acc
}

#[inline]
fn dot_q8_scalar(a: &[f32], b_q8: &[i8], scale: f32) -> f32 {
    let mut acc = 0.0f32;
    for (&av, &bv) in a.iter().zip(b_q8.iter()) {
        acc += av * (bv as f32);
    }
    acc * scale
}

#[inline]
fn dot_q4_0_scalar(a: &[f32], b_row_bytes: &[u8], k: usize) -> f32 {
    let blocks = (k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
    let mut total = 0.0f32;
    for blk in 0..blocks {
        let off = blk * Q4_0_BLOCK_BYTES;
        let scale = f16::from_le_bytes([b_row_bytes[off], b_row_bytes[off + 1]]).to_f32();
        let base_k = blk * Q4_0_GROUP_SIZE;
        let mut acc = 0.0f32;
        for p in 0..16 {
            let byte = b_row_bytes[off + 2 + p];
            let c0 = base_k + 2 * p;
            if c0 < k {
                acc += a[c0] * (((byte & 0x0F) as i32 - 8) as f32);
            }
            if c0 + 1 < k {
                acc += a[c0 + 1] * ((((byte >> 4) & 0x0F) as i32 - 8) as f32);
            }
        }
        total += acc * scale;
    }
    total
}

impl Backend for ReferenceCpuBackend {
    fn name(&self) -> &'static str {
        "reference-cpu"
    }

    fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
        c[..m * n].par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                c_row[j] = dot_f32_scalar(a_row, &b[j * k..(j + 1) * k]);
            }
        });
        Ok(())
    }

    fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b_f16.len() >= n * k && c.len() >= m * n);
        c[..m * n].par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                c_row[j] = dot_f16_scalar(a_row, &b_f16[j * k..(j + 1) * k]);
            }
        });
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
        c[..m * n].par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                c_row[j] = dot_q8_scalar(a_row, &b_q8[j * k..(j + 1) * k], scales[j]);
            }
        });
        Ok(())
    }

    fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()> {
        let row_bytes = ((k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE) * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_q4.len() >= n * row_bytes && c.len() >= m * n);
        c[..m * n].par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                c_row[j] = dot_q4_0_scalar(a_row, &b_q4[j * row_bytes..(j + 1) * row_bytes], k);
            }
        });
        Ok(())
    }
}

/// Select the best available compute backend (`auto`, `cpu`, `avx512`, `accelerate`, `cuda`).
pub fn select_backend(preference: &str) -> Result<Arc<dyn Backend>> {
    match preference {
        "cpu" | "reference" => Ok(Arc::new(ReferenceCpuBackend)),
        #[cfg(target_arch = "x86_64")]
        "avx512" => Ok(Arc::new(avx512::CpuAvx512Backend::new())),
        #[cfg(target_arch = "x86_64")]
        "avx2" => Ok(Arc::new(avx512::CpuAvx512Backend::new_avx2_only())),
        #[cfg(target_os = "macos")]
        "accelerate" => Ok(Arc::new(apple::AccelerateBackend)),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        "metal" => Ok(Arc::new(apple::metal_gpu::MetalBackend::try_new()?)),
        #[cfg(feature = "cuda")]
        "cuda" => Ok(Arc::new(cuda::CudaBackend::try_new()?)),
        "auto" => {
            #[cfg(feature = "cuda")]
            if let Ok(b) = cuda::CudaBackend::try_new() {
                return Ok(Arc::new(b));
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if let Ok(b) = apple::metal_gpu::MetalBackend::try_new() {
                return Ok(Arc::new(b));
            }
            #[cfg(target_os = "macos")]
            {
                return Ok(Arc::new(apple::AccelerateBackend));
            }
            #[cfg(target_arch = "x86_64")]
            {
                return Ok(Arc::new(avx512::CpuAvx512Backend::new()));
            }
            #[allow(unreachable_code)]
            Ok(Arc::new(ReferenceCpuBackend))
        }
        other => Err(anyhow!("Backend '{other}' is not available in this build")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reference_vs_avx512_tile4x4_parity() {
        let m = 9usize;
        let n = 71usize;
        let k = 128usize;
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();
        let b_f16: Vec<u16> = b.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let b_q8: Vec<i8> = b.iter().map(|&v| (v * 100.0).round().clamp(-127.0, 127.0) as i8).collect();
        let scales = vec![0.01f32; n];

        let mut b_q4 = Vec::new();
        for j in 0..n {
            for blk in 0..(k / Q4_0_GROUP_SIZE) {
                let s = f16::from_f32(0.05);
                b_q4.extend_from_slice(&s.to_le_bytes());
                for p in 0..16 {
                    let q0 = ((j + blk + 2 * p) % 15) as u8;
                    let q1 = ((j + blk + 2 * p + 1) % 15) as u8;
                    b_q4.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }

        let ref_b = ReferenceCpuBackend;
        #[cfg(target_arch = "x86_64")]
        let fast_b = avx512::CpuAvx512Backend::new();
        #[cfg(not(target_arch = "x86_64"))]
        let fast_b = ReferenceCpuBackend;

        let mut c1 = vec![0.0f32; m * n];
        let mut c2 = vec![0.0f32; m * n];

        ref_b.gemm_f32(m, n, k, &a, &b, &mut c1).unwrap();
        fast_b.gemm_f32(m, n, k, &a, &b, &mut c2).unwrap();
        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x - y).abs() < 1e-4, "f32 diff: {x} vs {y}");
        }

        ref_b.gemm_f16(m, n, k, &a, &b_f16, &mut c1).unwrap();
        fast_b.gemm_f16(m, n, k, &a, &b_f16, &mut c2).unwrap();
        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x - y).abs() < 1e-4, "f16 diff: {x} vs {y}");
        }

        ref_b.gemm_q8(m, n, k, &a, &b_q8, &scales, &mut c1).unwrap();
        fast_b.gemm_q8(m, n, k, &a, &b_q8, &scales, &mut c2).unwrap();
        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x - y).abs() < 5e-2, "q8 diff: {x} vs {y}");
        }

        ref_b.gemm_q4_0(m, n, k, &a, &b_q4, &mut c1).unwrap();
        fast_b.gemm_q4_0(m, n, k, &a, &b_q4, &mut c2).unwrap();
        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x - y).abs() < 2e-2, "q4_0 diff: {x} vs {y}");
        }

        // Also verify AVX2+FMA+F16C 3x4 microkernels across all 4 formats!
        #[cfg(target_arch = "x86_64")]
        {
            let avx2_b = avx512::CpuAvx512Backend::new_avx2_only();
            ref_b.gemm_f32(m, n, k, &a, &b, &mut c1).unwrap();
            avx2_b.gemm_f32(m, n, k, &a, &b, &mut c2).unwrap();
            for (x, y) in c1.iter().zip(c2.iter()) {
                assert!((x - y).abs() < 1e-4, "avx2 f32 diff: {x} vs {y}");
            }

            ref_b.gemm_f16(m, n, k, &a, &b_f16, &mut c1).unwrap();
            avx2_b.gemm_f16(m, n, k, &a, &b_f16, &mut c2).unwrap();
            for (x, y) in c1.iter().zip(c2.iter()) {
                assert!((x - y).abs() < 1e-4, "avx2 f16 diff: {x} vs {y}");
            }

            ref_b.gemm_q8(m, n, k, &a, &b_q8, &scales, &mut c1).unwrap();
            avx2_b.gemm_q8(m, n, k, &a, &b_q8, &scales, &mut c2).unwrap();
            for (x, y) in c1.iter().zip(c2.iter()) {
                assert!((x - y).abs() < 5e-2, "avx2 q8 diff: {x} vs {y}");
            }

            ref_b.gemm_q4_0(m, n, k, &a, &b_q4, &mut c1).unwrap();
            avx2_b.gemm_q4_0(m, n, k, &a, &b_q4, &mut c2).unwrap();
            for (x, y) in c1.iter().zip(c2.iter()) {
                assert!((x - y).abs() < 2e-2, "avx2 q4_0 diff: {x} vs {y}");
            }

            // Prove 100% bit-exactness across m=1, 2, 3, 4 (critical for lossless MTP!)
            for (label, b_impl) in [("avx512", &fast_b), ("avx2", &avx2_b)] {
                let mut q8_m1 = vec![0.0f32; n];
                let mut q4_m1 = vec![0.0f32; n];
                b_impl.gemm_q8(1, n, k, &a[..k], &b_q8, &scales, &mut q8_m1).unwrap();
                b_impl.gemm_q4_0(1, n, k, &a[..k], &b_q4, &mut q4_m1).unwrap();
                for mb in [2usize, 3, 4] {
                    let mut q8_mb = vec![0.0f32; mb * n];
                    let mut q4_mb = vec![0.0f32; mb * n];
                    b_impl.gemm_q8(mb, n, k, &a[..mb * k], &b_q8, &scales, &mut q8_mb).unwrap();
                    b_impl.gemm_q4_0(mb, n, k, &a[..mb * k], &b_q4, &mut q4_mb).unwrap();
                    for j in 0..n {
                        assert_eq!(q8_m1[j].to_bits(), q8_mb[j].to_bits(), "{label} q8 m=1 vs m={mb} col={j}");
                        assert_eq!(q4_m1[j].to_bits(), q4_mb[j].to_bits(), "{label} q4 m=1 vs m={mb} col={j}");
                    }
                }
            }
        }
    }
}
