use crate::{Backend, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, pool};
use anyhow::{Result, anyhow, ensure};
use half::f16;
use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, MutexGuard};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f32_to_f16_avx512(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let v = _mm512_loadu_ps(sp.add(i));
            let h = _mm512_cvtps_ph::<0>(v);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, h);
        }
        i += 16;
    }
    while i < len {
        dst[i] = f16::from_f32(src[i]).to_bits();
        i += 1;
    }
}

#[inline]
fn f32_slice_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { f32_to_f16_avx512(src, dst) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16::from_f32(s).to_bits();
    }
}

const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

// cuBLAS DataType / ComputeType constants
const CUDA_R_32F: i32 = 0;
const CUDA_R_16F: i32 = 2;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_COMPUTE_32F_FAST_16F: i32 = 74;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: i32 = 99;

// Runtime + cuBLAS FFI types
type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type CudaSetDeviceFn = unsafe extern "C" fn(i32) -> i32;
type CudaDeviceSyncFn = unsafe extern "C" fn() -> i32;
type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasSgemmFn = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
    *const f32,
    i32,
    *const f32,
    *mut f32,
    i32,
) -> i32;
type CublasGemmExFn = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

type CublasSetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

// CUDA Driver + NVRTC + Stream/Graph FFI types
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type CuStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CuStreamDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuStreamSyncFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuMemcpyHtoDAsyncFn = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> i32;
type CuMemcpyDtoHAsyncFn = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> i32;
type CuMemcpyDtoDAsyncFn = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32;
type CuStreamBeginCaptureFn = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type CuStreamEndCaptureFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type CuGraphInstantiateFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32;
type CuGraphLaunchFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuGraphExecDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuGraphUploadFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuMemHostAllocFn = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
type CuMemFreeHostFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CuEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuEventSyncFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuOccupancyMaxActiveBlocksFn = unsafe extern "C" fn(*mut i32, *mut c_void, i32, usize) -> i32;
type CuLaunchCooperativeKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
) -> i32;

type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    i32,
    *const *const c_char,
    *const *const c_char,
) -> i32;
type NvrtcCompileProgramFn = unsafe extern "C" fn(*mut c_void, i32, *const *const c_char) -> i32;
type NvrtcGetPTXSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetPTXFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;

/// Inline header-free CUDA C kernels compiled once via NVRTC at engine startup.
/// Enables 100% GPU-resident Gemma 4 decoder execution (0 intermediate H2D/D2H transfers across all 35/42 layers!).
const GEMMA4_CUDA_KERNELS_SRC: &str = r#"
extern "C" {

__global__ void f32_to_f16_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned short h;
        float v = src[i];
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
        dst[i] = h;
    }
}

__global__ void rms_norm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps,
    int has_w
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* orow = out + (size_t)row * dim;

    __shared__ float s_red[256];
    float acc = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float v = xr[d];
        acc += v * v;
    }
    s_red[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_red[0] / (float)dim + eps);
    if (has_w) {
        for (int d = tid; d < dim; d += 256) {
            orow[d] = xr[d] * inv_rms * w[d];
        }
    } else {
        for (int d = tid; d < dim; d += 256) {
            orow[d] = xr[d] * inv_rms;
        }
    }
}

__global__ void apply_rope_1d_kernel(
    float* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int seq_len,
    int n_heads,
    int head_dim
) {
    int half = head_dim >> 1;
    int total = seq_len * n_heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % n_heads;
    int t = tmp / n_heads;

    float c = cos_tbl[(size_t)t * head_dim + i];
    float s = sin_tbl[(size_t)t * head_dim + i];
    size_t base = ((size_t)t * n_heads + h) * head_dim;
    float x0 = x[base + i];
    float x1 = x[base + half + i];
    x[base + i] = x0 * c - x1 * s;
    x[base + half + i] = x1 * c + x0 * s;
}

// 8-Warp Flash-Decoding causal GQA/MQA kernel (Gemma 4 scaling = 1.0, arbitrary KV len, head_dim <= 512)
// ZERO `__syncthreads()` inside the KV loop! Uses 128-bit `float4` loads + single final warp combine.
__global__ void causal_gqa_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    int total_kv_len,
    int pos_offset,
    int n_heads,
    int kv_heads,
    int head_dim,
    int sliding_window
) {
    int local_qi = blockIdx.x;
    int h = blockIdx.y;
    if (local_qi >= seq_len || h >= n_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_groups = n_heads / kv_heads;
    int kvh = h / kv_groups;
    int global_qi = pos_offset + local_qi;
    int k_start = (sliding_window > 0 && global_qi >= sliding_window) ? (global_qi + 1 - sliding_window) : 0;
    int k_end = (global_qi < total_kv_len) ? global_qi : (total_kv_len - 1);

    const float4* q_v4 = (const float4*)(q + ((size_t)local_qi * n_heads + h) * head_dim);
    float* out_vec = out + ((size_t)local_qi * n_heads + h) * head_dim;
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

    for (int d = tid; d < head_dim; d += 256) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            val = fmaf(smem_out[w][d], w_sc[w], val);
        }
        out_vec[d] = val * inv_l;
    }
}

__global__ void residual_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__device__ __forceinline__ float gelu_tanh_dev(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__global__ void geglu_tanh_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = gelu_tanh_dev(gate[i]) * up[i];
    }
}

__global__ void ple_init_combine_kernel(float* __restrict__ proj_normed, const float* __restrict__ token_ple, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        proj_normed[i] = (proj_normed[i] + token_ple[i]) * 0.7071067811865475f;
    }
}

__global__ void ple_gate_mul_inplace_kernel(
    float* __restrict__ gate,
    const float* __restrict__ ple_all,
    int seq_len,
    int num_layers,
    int layer_idx,
    int ple_d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * ple_d;
    if (idx < total) {
        int t = idx / ple_d;
        int c = idx % ple_d;
        float pv = ple_all[((size_t)t * num_layers + layer_idx) * ple_d + c];
        gate[idx] = gelu_tanh_dev(gate[idx]) * pv;
    }
}

__global__ void scale_inplace_f32_kernel(float* __restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

__global__ void clip_inplace_f32_kernel(float* __restrict__ x, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        x[i] = v;
    }
}

__global__ void clip_copy_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}

__global__ void silu_inplace_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__global__ void residual_add_scaled_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i] * scale;
}

__global__ void vision_2d_rope_f32_kernel(
    float* __restrict__ x,
    const int* __restrict__ pos_xy,
    int seq_len,
    int n_heads,
    int head_dim,
    float theta
) {
    int spatial_dim = head_dim >> 1;
    int quarter = spatial_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * n_heads * quarter;
    if (idx >= total) return;
    int i = idx % quarter;
    int tmp = idx / quarter;
    int h = tmp % n_heads;
    int t = tmp / n_heads;
    int px_i = pos_xy[2 * t];
    int py_i = pos_xy[2 * t + 1];
    if (px_i < 0) return;

    float inv_f = powf(theta, -((float)(2 * i) / (float)spatial_dim));
    float ax = (float)px_i * inv_f;
    float ay = (float)py_i * inv_f;
    float cx = cosf(ax), sx = sinf(ax);
    float cy = cosf(ay), sy = sinf(ay);

    size_t base = ((size_t)t * n_heads + h) * head_dim;
    float x1 = x[base + i];
    float x2 = x[base + quarter + i];
    x[base + i] = x1 * cx - x2 * sx;
    x[base + quarter + i] = x2 * cx + x1 * sx;

    size_t y_base = base + spatial_dim;
    float y1 = x[y_base + i];
    float y2 = x[y_base + quarter + i];
    x[y_base + i] = y1 * cy - y2 * sy;
    x[y_base + quarter + i] = y2 * cy + y1 * sy;
}

// Bidirectional Multi-Head Self-Attention (scaling = 1.0) for Gemma 4 Vision ViT.
// Grid: (seq_len, n_heads, 1), Block: 256 threads.
__global__ void bidir_mha_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    int n_heads,
    int head_dim
) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (qi >= seq_len || h >= n_heads) return;

    const float* q_vec = q + ((size_t)qi * n_heads + h) * head_dim;
    float* out_vec = out + ((size_t)qi * n_heads + h) * head_dim;

    float q_reg = (tid < head_dim) ? q_vec[tid] : 0.0f;
    float acc = 0.0f;
    __shared__ float s_red[256];

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int ki = 0; ki < seq_len; ++ki) {
        const float* k_vec = k + ((size_t)ki * n_heads + h) * head_dim;
        float pdot = (tid < head_dim) ? (q_reg * k_vec[tid]) : 0.0f;
        s_red[tid] = pdot;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float score = s_red[0];
        __syncthreads();

        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        const float* v_vec = v + ((size_t)ki * n_heads + h) * head_dim;
        if (tid < head_dim) {
            acc = acc * alpha + beta * v_vec[tid];
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (tid < head_dim) {
        out_vec[tid] = acc * inv_l;
    }
}

// FlashAttention-2 Tiled Bidirectional MHA specialized for head_dim == 64 (Gemma 4 SigLIP ViT).
// Grid: ((seq_len + 63) / 64, n_heads, 1), Block: 256 threads (64 queries x 4 threads/query).
// Zero global N*N allocation, 17.4 KB SMEM (bank-conflict padded), 4-key batched online softmax!
__global__ void bidir_mha_flash_hd64_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    int n_heads
) {
    const int tid = threadIdx.x;
    const int q_local = tid >> 2;        // 0..63
    const int lane4 = tid & 3;           // 0..3
    const int d_off = lane4 << 4;        // 0, 16, 32, 48
    const int qi = blockIdx.x * 64 + q_local;
    const int h = blockIdx.y;
    if (h >= n_heads) return;

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qi < seq_len) {
        const float* q_ptr = q + ((size_t)qi * n_heads + h) * 64 + d_off;
        q0 = *(const float4*)(q_ptr + 0);
        q1 = *(const float4*)(q_ptr + 4);
        q2 = *(const float4*)(q_ptr + 8);
        q3 = *(const float4*)(q_ptr + 12);
    }

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float s_K[32][68];
    __shared__ float s_V[32][68];

    const int load_r0 = tid >> 4;        // 0..15
    const int load_c4 = (tid & 15) << 2; // 0, 4, ..., 60

    for (int k0 = 0; k0 < seq_len; k0 += 32) {
        int tile_len = seq_len - k0;
        if (tile_len > 32) tile_len = 32;

        // Cooperative float4 load of 32x64 K and V tiles into padded SMEM
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int kr = load_r0 + (p << 4);
            if (kr < tile_len) {
                size_t g_idx = ((size_t)(k0 + kr) * n_heads + h) * 64 + load_c4;
                *(float4*)(&s_K[kr][load_c4]) = *(const float4*)(k + g_idx);
                *(float4*)(&s_V[kr][load_c4]) = *(const float4*)(v + g_idx);
            }
        }
        __syncthreads();

        int ki = 0;
        // 4-key batched online softmax (cuts o_reg rescaling by 4x!)
        for (; ki + 3 < tile_len; ki += 4) {
            float sc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* kp = &s_K[ki + u][d_off];
                float4 k0v = *(const float4*)(kp + 0);
                float4 k1v = *(const float4*)(kp + 4);
                float4 k2v = *(const float4*)(kp + 8);
                float4 k3v = *(const float4*)(kp + 12);
                float dot = fmaf(q0.x, k0v.x, fmaf(q0.y, k0v.y, fmaf(q0.z, k0v.z, q0.w * k0v.w)));
                dot = fmaf(q1.x, k1v.x, fmaf(q1.y, k1v.y, fmaf(q1.z, k1v.z, fmaf(q1.w, k1v.w, dot))));
                dot = fmaf(q2.x, k2v.x, fmaf(q2.y, k2v.y, fmaf(q2.z, k2v.z, fmaf(q2.w, k2v.w, dot))));
                dot = fmaf(q3.x, k3v.x, fmaf(q3.y, k3v.y, fmaf(q3.z, k3v.z, fmaf(q3.w, k3v.w, dot))));
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                sc[u] = dot;
            }
            float m_tile = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_i, m_tile);
            float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            float w0 = __expf(sc[0] - m_new);
            float w1 = __expf(sc[1] - m_new);
            float w2 = __expf(sc[2] - m_new);
            float w3 = __expf(sc[3] - m_new);
            l_i = l_i * alpha + (w0 + w1 + w2 + w3);
            m_i = m_new;

            o0.x *= alpha; o0.y *= alpha; o0.z *= alpha; o0.w *= alpha;
            o1.x *= alpha; o1.y *= alpha; o1.z *= alpha; o1.w *= alpha;
            o2.x *= alpha; o2.y *= alpha; o2.z *= alpha; o2.w *= alpha;
            o3.x *= alpha; o3.y *= alpha; o3.z *= alpha; o3.w *= alpha;

            const float w_arr[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float w = w_arr[u];
                const float* vp = &s_V[ki + u][d_off];
                float4 v0 = *(const float4*)(vp + 0);
                float4 v1 = *(const float4*)(vp + 4);
                float4 v2 = *(const float4*)(vp + 8);
                float4 v3 = *(const float4*)(vp + 12);
                o0.x = fmaf(w, v0.x, o0.x); o0.y = fmaf(w, v0.y, o0.y); o0.z = fmaf(w, v0.z, o0.z); o0.w = fmaf(w, v0.w, o0.w);
                o1.x = fmaf(w, v1.x, o1.x); o1.y = fmaf(w, v1.y, o1.y); o1.z = fmaf(w, v1.z, o1.z); o1.w = fmaf(w, v1.w, o1.w);
                o2.x = fmaf(w, v2.x, o2.x); o2.y = fmaf(w, v2.y, o2.y); o2.z = fmaf(w, v2.z, o2.z); o2.w = fmaf(w, v2.w, o2.w);
                o3.x = fmaf(w, v3.x, o3.x); o3.y = fmaf(w, v3.y, o3.y); o3.z = fmaf(w, v3.z, o3.z); o3.w = fmaf(w, v3.w, o3.w);
            }
        }
        // Tail keys (0..3)
        for (; ki < tile_len; ++ki) {
            const float* kp = &s_K[ki][d_off];
            float4 k0v = *(const float4*)(kp + 0);
            float4 k1v = *(const float4*)(kp + 4);
            float4 k2v = *(const float4*)(kp + 8);
            float4 k3v = *(const float4*)(kp + 12);
            float dot = fmaf(q0.x, k0v.x, fmaf(q0.y, k0v.y, fmaf(q0.z, k0v.z, q0.w * k0v.w)));
            dot = fmaf(q1.x, k1v.x, fmaf(q1.y, k1v.y, fmaf(q1.z, k1v.z, fmaf(q1.w, k1v.w, dot))));
            dot = fmaf(q2.x, k2v.x, fmaf(q2.y, k2v.y, fmaf(q2.z, k2v.z, fmaf(q2.w, k2v.w, dot))));
            dot = fmaf(q3.x, k3v.x, fmaf(q3.y, k3v.y, fmaf(q3.z, k3v.z, fmaf(q3.w, k3v.w, dot))));
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);

            float m_new = fmaxf(m_i, dot);
            float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            float w = __expf(dot - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;

            const float* vp = &s_V[ki][d_off];
            float4 v0 = *(const float4*)(vp + 0);
            float4 v1 = *(const float4*)(vp + 4);
            float4 v2 = *(const float4*)(vp + 8);
            float4 v3 = *(const float4*)(vp + 12);
            o0.x = fmaf(o0.x, alpha, w * v0.x); o0.y = fmaf(o0.y, alpha, w * v0.y); o0.z = fmaf(o0.z, alpha, w * v0.z); o0.w = fmaf(o0.w, alpha, w * v0.w);
            o1.x = fmaf(o1.x, alpha, w * v1.x); o1.y = fmaf(o1.y, alpha, w * v1.y); o1.z = fmaf(o1.z, alpha, w * v1.z); o1.w = fmaf(o1.w, alpha, w * v1.w);
            o2.x = fmaf(o2.x, alpha, w * v2.x); o2.y = fmaf(o2.y, alpha, w * v2.y); o2.z = fmaf(o2.z, alpha, w * v2.z); o2.w = fmaf(o2.w, alpha, w * v2.w);
            o3.x = fmaf(o3.x, alpha, w * v3.x); o3.y = fmaf(o3.y, alpha, w * v3.y); o3.z = fmaf(o3.z, alpha, w * v3.z); o3.w = fmaf(o3.w, alpha, w * v3.w);
        }
        __syncthreads();
    }

    if (qi < seq_len) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        o0.x *= inv_l; o0.y *= inv_l; o0.z *= inv_l; o0.w *= inv_l;
        o1.x *= inv_l; o1.y *= inv_l; o1.z *= inv_l; o1.w *= inv_l;
        o2.x *= inv_l; o2.y *= inv_l; o2.z *= inv_l; o2.w *= inv_l;
        o3.x *= inv_l; o3.y *= inv_l; o3.z *= inv_l; o3.w *= inv_l;
        float* o_ptr = out + ((size_t)qi * n_heads + h) * 64 + d_off;
        *(float4*)(o_ptr + 0) = o0;
        *(float4*)(o_ptr + 4) = o1;
        *(float4*)(o_ptr + 8) = o2;
        *(float4*)(o_ptr + 12) = o3;
    }
}

__device__ __forceinline__ unsigned int qtz_f32x2_to_f16x2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Hardware FP16 Tensor Core FlashAttention-2 for head_dim == 64 (Gemma 4 SigLIP ViT).
// Grid: ((seq_len + 63) / 64, n_heads, 1), Block: 128 threads (4 warps x 16 queries = 64 queries/CTA).
// Zero SMEM round-trip for S/P: `mma.m16n8k16` C-fragment output of Q@K^T matches A-fragment of P@V!
__global__ void bidir_mha_flash_hd64_fp16tc_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    int n_heads
) {
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int h = blockIdx.y;
    if (h >= n_heads) return;

    const int q_base = blockIdx.x * 64 + warp_id * 16;
    const int qr0 = q_base + g;
    const int qr1 = q_base + g + 8;

    // Preload Q[16 x 64] directly into FP16x2 MMA A-operand registers (4 K-chunks of 16)!
    unsigned int q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int c0 = kk * 16 + t * 2;
        int c1 = c0 + 8;
        if (qr0 < seq_len) {
            const float* qp0 = q + ((size_t)qr0 * n_heads + h) * 64;
            q_reg[kk][0] = qtz_f32x2_to_f16x2(qp0[c0], qp0[c0 + 1]);
            q_reg[kk][2] = qtz_f32x2_to_f16x2(qp0[c1], qp0[c1 + 1]);
        } else {
            q_reg[kk][0] = 0u;
            q_reg[kk][2] = 0u;
        }
        if (qr1 < seq_len) {
            const float* qp1 = q + ((size_t)qr1 * n_heads + h) * 64;
            q_reg[kk][1] = qtz_f32x2_to_f16x2(qp1[c0], qp1[c0 + 1]);
            q_reg[kk][3] = qtz_f32x2_to_f16x2(qp1[c1], qp1[c1 + 1]);
        } else {
            q_reg[kk][1] = 0u;
            q_reg[kk][3] = 0u;
        }
    }

    float o_reg[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_reg[dt][0] = 0.0f; o_reg[dt][1] = 0.0f; o_reg[dt][2] = 0.0f; o_reg[dt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // 8.7 KB padded FP16 shared memory for 32x64 K and V tiles
    __shared__ unsigned short s_K[32][68];
    __shared__ unsigned short s_V[32][68];

    // 128 threads load 32x64 = 2048 elements = 1024 pairs = 8 pairs/thread!
    const int ld_col = (tid & 31) << 1; // 0, 2, ..., 62
    const int ld_r0 = tid >> 5;         // 0..3

    for (int k0 = 0; k0 < seq_len; k0 += 32) {
        int tile_len = seq_len - k0;
        if (tile_len > 32) tile_len = 32;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int kr = ld_r0 + (p << 2);
            if (kr < tile_len) {
                size_t g_idx = ((size_t)(k0 + kr) * n_heads + h) * 64 + ld_col;
                float2 kv = *(const float2*)(k + g_idx);
                float2 vv = *(const float2*)(v + g_idx);
                *(unsigned int*)(&s_K[kr][ld_col]) = qtz_f32x2_to_f16x2(kv.x, kv.y);
                *(unsigned int*)(&s_V[kr][ld_col]) = qtz_f32x2_to_f16x2(vv.x, vv.y);
            } else {
                *(unsigned int*)(&s_K[kr][ld_col]) = 0u;
                *(unsigned int*)(&s_V[kr][ld_col]) = 0u;
            }
        }
        __syncthreads();

        // 1. Score GEMM: S[16 x 32] = Q[16 x 64] @ K^T[64 x 32] via 16 Tensor Core MMAs!
        float s0[8], s1[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int k_row = j * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int c0 = kk * 16 + t * 2;
                unsigned int b0 = *(const unsigned int*)(&s_K[k_row][c0]);
                unsigned int b1 = *(const unsigned int*)(&s_K[k_row][c0 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(q_reg[kk][0]), "r"(q_reg[kk][1]), "r"(q_reg[kk][2]), "r"(q_reg[kk][3]),
                      "r"(b0), "r"(b1)
                );
            }
            int col0 = j * 8 + t * 2;
            int col1 = col0 + 1;
            s0[2 * j]     = (col0 < tile_len) ? d0 : -1e30f;
            s0[2 * j + 1] = (col1 < tile_len) ? d1 : -1e30f;
            s1[2 * j]     = (col0 < tile_len) ? d2 : -1e30f;
            s1[2 * j + 1] = (col1 < tile_len) ? d3 : -1e30f;
        }

        // 2. Exact warp-group (width-4) online softmax for rows r0 & r1!
        float mt0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                          fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1, 4));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2, 4));
        float mn0 = fmaxf(m0, mt0);
        float a0 = (l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f;

        float mt1 = fmaxf(fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3])),
                          fmaxf(fmaxf(s1[4], s1[5]), fmaxf(s1[6], s1[7])));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1, 4));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2, 4));
        float mn1 = fmaxf(m1, mt1);
        float a1 = (l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f;

        float p0[8], p1[8];
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            p0[u] = (s0[u] > -1e20f) ? __expf(s0[u] - mn0) : 0.0f;
            p1[u] = (s1[u] > -1e20f) ? __expf(s1[u] - mn1) : 0.0f;
            sum0 += p0[u];
            sum1 += p1[u];
        }
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1, 4);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2, 4);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1, 4);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2, 4);
        l0 = l0 * a0 + sum0;
        m0 = mn0;
        l1 = l1 * a1 + sum1;
        m1 = mn1;

        // Rescale previous O accumulators
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_reg[dt][0] *= a0; o_reg[dt][1] *= a0;
            o_reg[dt][2] *= a1; o_reg[dt][3] *= a1;
        }

        // 3. Value GEMM: O[16 x 64] += P[16 x 32] @ V[32 x 64] via 16 Tensor Core MMAs (ZERO SMEM for P!)
        unsigned int p_a[2][4];
        p_a[0][0] = qtz_f32x2_to_f16x2(p0[0], p0[1]);
        p_a[0][1] = qtz_f32x2_to_f16x2(p1[0], p1[1]);
        p_a[0][2] = qtz_f32x2_to_f16x2(p0[2], p0[3]);
        p_a[0][3] = qtz_f32x2_to_f16x2(p1[2], p1[3]);
        p_a[1][0] = qtz_f32x2_to_f16x2(p0[4], p0[5]);
        p_a[1][1] = qtz_f32x2_to_f16x2(p1[4], p1[5]);
        p_a[1][2] = qtz_f32x2_to_f16x2(p0[6], p0[7]);
        p_a[1][3] = qtz_f32x2_to_f16x2(p1[6], p1[7]);

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int vc = dt * 8 + g;
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int vr0 = kp * 16 + t * 2;
                int vr1 = vr0 + 8;
                unsigned int vb0 = (unsigned int)s_V[vr0][vc] | ((unsigned int)s_V[vr0 + 1][vc] << 16);
                unsigned int vb1 = (unsigned int)s_V[vr1][vc] | ((unsigned int)s_V[vr1 + 1][vc] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o_reg[dt][0]), "+f"(o_reg[dt][1]), "+f"(o_reg[dt][2]), "+f"(o_reg[dt][3])
                    : "r"(p_a[kp][0]), "r"(p_a[kp][1]), "r"(p_a[kp][2]), "r"(p_a[kp][3]),
                      "r"(vb0), "r"(vb1)
                );
            }
        }
        __syncthreads();
    }

    if (qr0 < seq_len) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* op0 = out + ((size_t)qr0 * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            op0[dt * 8 + t * 2]     = o_reg[dt][0] * inv0;
            op0[dt * 8 + t * 2 + 1] = o_reg[dt][1] * inv0;
        }
    }
    if (qr1 < seq_len) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* op1 = out + ((size_t)qr1 * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            op1[dt * 8 + t * 2]     = o_reg[dt][2] * inv1;
            op1[dt * 8 + t * 2 + 1] = o_reg[dt][3] * inv1;
        }
    }
}

// Tiled FP16 Tensor Core (`mma.m16n8k16`) FlashAttention-2 Causal GQA Prefill (`head_dim in {256, 512}`)!
// 1 CTA = 128 threads (4 warps split D/4 = 64 or 128 cols/warp), Br=16 queries, Bc=32 keys/values.
// 100% of Q and O stay in registers; static SMEM = 40.25 KB (`s_KV[32][516]` + `s_S[4][16][32]`).
// Cuts K/V HBM traffic 32x vs un-tiled f32 and runs Q@K^T & P@V on Blackwell FP16 Tensor Cores!
__global__ void causal_gqa_flash_prefill_fp16tc_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    int total_kv_len,
    int pos_offset,
    int n_heads,
    int kv_heads,
    int head_dim,
    int sliding_window
) {
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int h = blockIdx.y;
    if (h >= n_heads) return;

    const int q_base = blockIdx.x * 16;
    if (q_base >= seq_len) return;
    const int qr0 = q_base + g;
    const int qr1 = q_base + g + 8;

    const int kv_groups = n_heads / kv_heads;
    const int kvh = h / kv_groups;
    const int d_quarter = head_dim >> 2;   // 64 (hd=256) or 128 (hd=512)
    const int d_off = warp_id * d_quarter;
    const int n_kk = d_quarter >> 4;       // 4 or 8
    const int n_dt = d_quarter >> 3;       // 8 or 16

    // Preload this warp's Q[16 x D/4] into FP16x2 MMA A-operand registers (0 Q SMEM, 0 Q re-reads!)
    unsigned int q_reg[8][4];
    for (int kk = 0; kk < n_kk; ++kk) {
        int c0 = d_off + kk * 16 + t * 2;
        int c1 = c0 + 8;
        if (qr0 < seq_len) {
            const float* qp0 = q + ((size_t)qr0 * n_heads + h) * head_dim;
            q_reg[kk][0] = qtz_f32x2_to_f16x2(qp0[c0], qp0[c0 + 1]);
            q_reg[kk][2] = qtz_f32x2_to_f16x2(qp0[c1], qp0[c1 + 1]);
        } else {
            q_reg[kk][0] = 0u;
            q_reg[kk][2] = 0u;
        }
        if (qr1 < seq_len) {
            const float* qp1 = q + ((size_t)qr1 * n_heads + h) * head_dim;
            q_reg[kk][1] = qtz_f32x2_to_f16x2(qp1[c0], qp1[c0 + 1]);
            q_reg[kk][3] = qtz_f32x2_to_f16x2(qp1[c1], qp1[c1 + 1]);
        } else {
            q_reg[kk][1] = 0u;
            q_reg[kk][3] = 0u;
        }
    }

    float o_reg[16][4];
    for (int dt = 0; dt < n_dt; ++dt) {
        o_reg[dt][0] = 0.0f; o_reg[dt][1] = 0.0f; o_reg[dt][2] = 0.0f; o_reg[dt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // 40.25 KB static SMEM: shared K/V tile + 4-warp partial score reduction buffer
    __shared__ unsigned short s_KV[32][516];
    __shared__ float s_S[4][16][32];

    const int gq0 = pos_offset + qr0;
    const int gq1 = pos_offset + qr1;
    const int min_k0 = (sliding_window > 0 && gq0 >= sliding_window) ? (gq0 + 1 - sliding_window) : 0;
    const int min_k1 = (sliding_window > 0 && gq1 >= sliding_window) ? (gq1 + 1 - sliding_window) : 0;

    int k_min = (sliding_window > 0 && (pos_offset + q_base) >= sliding_window)
                    ? (pos_offset + q_base + 1 - sliding_window)
                    : 0;
    int q_last = q_base + 15;
    if (q_last >= seq_len) q_last = seq_len - 1;
    int k_max = pos_offset + q_last;
    if (k_max >= total_kv_len) k_max = total_kv_len - 1;

    const int pairs_per_row = head_dim >> 1; // 128 or 256
    const int total_pairs = 32 * pairs_per_row;

    for (int k0 = k_min; k0 <= k_max; k0 += 32) {
        int tile_len = k_max + 1 - k0;
        if (tile_len > 32) tile_len = 32;

        // 1. Cooperatively load K[k0..k0+tile_len, 0..head_dim] into s_KV as FP16
        for (int idx = tid; idx < total_pairs; idx += 128) {
            int kr = idx / pairs_per_row;
            int col = (idx - kr * pairs_per_row) << 1;
            if (kr < tile_len) {
                size_t g_idx = ((size_t)(k0 + kr) * kv_heads + kvh) * head_dim + col;
                float2 kv = *(const float2*)(k + g_idx);
                *(unsigned int*)(&s_KV[kr][col]) = qtz_f32x2_to_f16x2(kv.x, kv.y);
            } else {
                *(unsigned int*)(&s_KV[kr][col]) = 0u;
            }
        }
        __syncthreads();

        // 2. Partial Score GEMM: S_w[16 x 32] = Q_w[16 x D/4] @ K_w^T[D/4 x 32] via FP16 TC
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int k_row = j * 8 + g;
            for (int kk = 0; kk < n_kk; ++kk) {
                int c0 = d_off + kk * 16 + t * 2;
                unsigned int b0 = *(const unsigned int*)(&s_KV[k_row][c0]);
                unsigned int b1 = *(const unsigned int*)(&s_KV[k_row][c0 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(q_reg[kk][0]), "r"(q_reg[kk][1]), "r"(q_reg[kk][2]), "r"(q_reg[kk][3]),
                      "r"(b0), "r"(b1)
                );
            }
            int col0 = j * 8 + t * 2;
            s_S[warp_id][g][col0]         = d0;
            s_S[warp_id][g][col0 + 1]     = d1;
            s_S[warp_id][g + 8][col0]     = d2;
            s_S[warp_id][g + 8][col0 + 1] = d3;
        }
        __syncthreads();

        // 3. Cooperatively load V[k0..k0+tile_len, 0..head_dim] into s_KV (overwriting K)
        for (int idx = tid; idx < total_pairs; idx += 128) {
            int kr = idx / pairs_per_row;
            int col = (idx - kr * pairs_per_row) << 1;
            if (kr < tile_len) {
                size_t g_idx = ((size_t)(k0 + kr) * kv_heads + kvh) * head_dim + col;
                float2 vv = *(const float2*)(v + g_idx);
                *(unsigned int*)(&s_KV[kr][col]) = qtz_f32x2_to_f16x2(vv.x, vv.y);
            } else {
                *(unsigned int*)(&s_KV[kr][col]) = 0u;
            }
        }
        __syncthreads();

        // 4. Reduce 4-warp partial scores + exact causal & sliding-window mask + online softmax
        float s0[8], s1[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col0 = j * 8 + t * 2;
            int col1 = col0 + 1;
            int gk0 = k0 + col0;
            int gk1 = k0 + col1;
            float v00 = s_S[0][g][col0] + s_S[1][g][col0] + s_S[2][g][col0] + s_S[3][g][col0];
            float v01 = s_S[0][g][col1] + s_S[1][g][col1] + s_S[2][g][col1] + s_S[3][g][col1];
            float v10 = s_S[0][g + 8][col0] + s_S[1][g + 8][col0] + s_S[2][g + 8][col0] + s_S[3][g + 8][col0];
            float v11 = s_S[0][g + 8][col1] + s_S[1][g + 8][col1] + s_S[2][g + 8][col1] + s_S[3][g + 8][col1];
            s0[2 * j]     = (col0 < tile_len && gk0 >= min_k0 && gk0 <= gq0) ? v00 : -1e30f;
            s0[2 * j + 1] = (col1 < tile_len && gk1 >= min_k0 && gk1 <= gq0) ? v01 : -1e30f;
            s1[2 * j]     = (col0 < tile_len && gk0 >= min_k1 && gk0 <= gq1) ? v10 : -1e30f;
            s1[2 * j + 1] = (col1 < tile_len && gk1 >= min_k1 && gk1 <= gq1) ? v11 : -1e30f;
        }

        float mt0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                          fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1, 4));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2, 4));
        float mn0 = (mt0 > -1e20f) ? fmaxf(m0, mt0) : m0;
        float a0 = (l0 > 0.0f && mt0 > -1e20f) ? __expf(m0 - mn0) : 1.0f;

        float mt1 = fmaxf(fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3])),
                          fmaxf(fmaxf(s1[4], s1[5]), fmaxf(s1[6], s1[7])));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1, 4));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2, 4));
        float mn1 = (mt1 > -1e20f) ? fmaxf(m1, mt1) : m1;
        float a1 = (l1 > 0.0f && mt1 > -1e20f) ? __expf(m1 - mn1) : 1.0f;

        float p0[8], p1[8];
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            p0[u] = (s0[u] > -1e20f) ? __expf(s0[u] - mn0) : 0.0f;
            p1[u] = (s1[u] > -1e20f) ? __expf(s1[u] - mn1) : 0.0f;
            sum0 += p0[u];
            sum1 += p1[u];
        }
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1, 4);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2, 4);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1, 4);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2, 4);
        l0 = l0 * a0 + sum0;
        m0 = mn0;
        l1 = l1 * a1 + sum1;
        m1 = mn1;

        for (int dt = 0; dt < n_dt; ++dt) {
            o_reg[dt][0] *= a0; o_reg[dt][1] *= a0;
            o_reg[dt][2] *= a1; o_reg[dt][3] *= a1;
        }

        // 5. Value GEMM: O_w[16 x D/4] += P[16 x 32] @ V_w[32 x D/4] via FP16 TC
        unsigned int p_a[2][4];
        p_a[0][0] = qtz_f32x2_to_f16x2(p0[0], p0[1]);
        p_a[0][1] = qtz_f32x2_to_f16x2(p1[0], p1[1]);
        p_a[0][2] = qtz_f32x2_to_f16x2(p0[2], p0[3]);
        p_a[0][3] = qtz_f32x2_to_f16x2(p1[2], p1[3]);
        p_a[1][0] = qtz_f32x2_to_f16x2(p0[4], p0[5]);
        p_a[1][1] = qtz_f32x2_to_f16x2(p1[4], p1[5]);
        p_a[1][2] = qtz_f32x2_to_f16x2(p0[6], p0[7]);
        p_a[1][3] = qtz_f32x2_to_f16x2(p1[6], p1[7]);

        for (int dt = 0; dt < n_dt; ++dt) {
            int vc = d_off + dt * 8 + g;
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int vr0 = kp * 16 + t * 2;
                int vr1 = vr0 + 8;
                unsigned int vb0 = (unsigned int)s_KV[vr0][vc] | ((unsigned int)s_KV[vr0 + 1][vc] << 16);
                unsigned int vb1 = (unsigned int)s_KV[vr1][vc] | ((unsigned int)s_KV[vr1 + 1][vc] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o_reg[dt][0]), "+f"(o_reg[dt][1]), "+f"(o_reg[dt][2]), "+f"(o_reg[dt][3])
                    : "r"(p_a[kp][0]), "r"(p_a[kp][1]), "r"(p_a[kp][2]), "r"(p_a[kp][3]),
                      "r"(vb0), "r"(vb1)
                );
            }
        }
        __syncthreads();
    }

    if (qr0 < seq_len) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* op0 = out + ((size_t)qr0 * n_heads + h) * head_dim + d_off;
        for (int dt = 0; dt < n_dt; ++dt) {
            op0[dt * 8 + t * 2]     = o_reg[dt][0] * inv0;
            op0[dt * 8 + t * 2 + 1] = o_reg[dt][1] * inv0;
        }
    }
    if (qr1 < seq_len) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* op1 = out + ((size_t)qr1 * n_heads + h) * head_dim + d_off;
        for (int dt = 0; dt < n_dt; ++dt) {
            op1[dt * 8 + t * 2]     = o_reg[dt][2] * inv1;
            op1[dt * 8 + t * 2 + 1] = o_reg[dt][3] * inv1;
        }
    }
}

// On-the-fly GPU INT8 -> FP16 weight dequantization (zero headers, pure inline PTX `cvt.rn.f16.f32`!)
// Dequantizes 52 MB (10240 x 2560) in ~0.04 ms on RTX 5090 — saves 8.4 GB VRAM & 7.7s CPU cold-start!
__global__ void dequant_q8_to_f16_kernel(
    const signed char* __restrict__ q8,
    const float* __restrict__ scales,
    unsigned short* __restrict__ dst_f16,
    int n,
    int k
) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 1;
    size_t total = (size_t)n * (size_t)k;
    if (idx + 1 < total) {
        int row = (int)(idx / (size_t)k);
        float sc = scales[row];
        float v0 = (float)q8[idx] * sc;
        float v1 = (float)q8[idx + 1] * sc;
        *(unsigned int*)(dst_f16 + idx) = qtz_f32x2_to_f16x2(v0, v1);
    } else if (idx < total) {
        int row = (int)(idx / (size_t)k);
        float v0 = (float)q8[idx] * scales[row];
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v0));
        dst_f16[idx] = h;
    }
}

// On-the-fly GPU split-nibble Q4_0 -> FP16 weight dequantization (1 thread per 2 elements -> 16 threads/block32)
__global__ void dequant_q4_0_split_to_f16_kernel(
    const unsigned char* __restrict__ d_pk,
    const unsigned short* __restrict__ d_sc_f16,
    unsigned short* __restrict__ dst_f16,
    int n,
    int k
) {
    size_t blk = (size_t)blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    size_t n_blocks = ((size_t)n * (size_t)k) >> 5;
    if (blk >= n_blocks) return;
    int sub = threadIdx.x & 15; // 0..15 -> produces elem `sub` (lo) and `sub + 16` (hi)
    unsigned short sc_h = d_sc_f16[blk];
    float sc;
    asm("cvt.f32.f16 %0, %1;" : "=f"(sc) : "h"(sc_h));
    unsigned char b = d_pk[(blk << 4) + sub];
    float v_lo = (float)((int)(b & 0x0Fu) - 8) * sc;
    float v_hi = (float)((int)(b >> 4) - 8) * sc;
    unsigned short h_lo, h_hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h_lo) : "f"(v_lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h_hi) : "f"(v_hi));
    size_t base = blk << 5;
    dst_f16[base + sub] = h_lo;
    dst_f16[base + sub + 16] = h_hi;
}

// On-the-fly GPU Blackwell NVFP4 (`E2M1 x UE4M3 x alpha`) -> FP16 scratch weight dequantization!
__global__ void dequant_nvfp4_split_to_f16_kernel(
    const unsigned char* __restrict__ d_fp4,
    const unsigned char* __restrict__ d_sc,
    unsigned short* __restrict__ dst_f16,
    int n,
    int k,
    float alpha
) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    size_t pair = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n_pairs = ((size_t)n * (size_t)k) >> 1;
    if (pair >= n_pairs) return;
    unsigned char byte = d_fp4[pair];
    unsigned char s_u8 = d_sc[pair >> 3]; // 8 bytes (16 elems) per UE4M3 block scale
    int exp = (int)((s_u8 >> 3) & 0xFu);
    float mant = (float)(s_u8 & 0x7u);
    float sf = (exp == 0) ? (mant * (1.0f / 512.0f)) : ldexpf(1.0f + mant * 0.125f, exp - 7);
    float s = sf * alpha;
    float v0 = lut[byte & 0xFu] * s;
    float v1 = lut[(byte >> 4) & 0xFu] * s;
    *(unsigned int*)(dst_f16 + (pair << 1)) = qtz_f32x2_to_f16x2(v0, v1);
}

// Runtime Hot-Swappable LoRA Sidecar Stage-1 (Decode M=1..8, CUDA-Graph safe):
// Reads Q8_1 `(X_q, X_ds)` [M, K] and FP16 `A` [R, K] -> writes FP32 `Z` [M, R].
__global__ void lora_q8_down_f16_kernel(
    const signed char* __restrict__ x_q,
    const float2* __restrict__ x_ds,
    const unsigned short* __restrict__ a_f16,
    float* __restrict__ z_out,
    int m,
    int r,
    int k
) {
    int ri = blockIdx.x;
    int mi = blockIdx.y;
    if (ri >= r || mi >= m) return;
    int tid = threadIdx.x; // 0..255
    int nb = k >> 5;
    const signed char* xq_row = x_q + (size_t)mi * k;
    const float2* xds_row = x_ds + (size_t)mi * nb;
    const unsigned short* a_row = a_f16 + (size_t)ri * k;
    float acc = 0.0f;
    for (int i = tid; i < k; i += 256) {
        float sc = xds_row[i >> 5].x;
        float xv = (float)xq_row[i] * sc;
        float av;
        asm("cvt.f32.f16 %0, %1;" : "=f"(av) : "h"(a_row[i]));
        acc = fmaf(xv, av, acc);
    }
    // Warp + block reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        z_out[(size_t)mi * r + ri] = tot;
    }
}

// Runtime Hot-Swappable LoRA Sidecar Stage-2 (Decode M=1..8, CUDA-Graph safe):
// Reads FP32 `Z` [M, R] and FP16 `B` [N, R] -> accumulates `Y[m, n] += scale * sum_r Z[m, r] * B[n, r]`.
__global__ void lora_up_add_f16_kernel(
    const float* __restrict__ z,
    const unsigned short* __restrict__ b_f16,
    float* __restrict__ y_out,
    int m,
    int n,
    int r,
    float scale
) {
    int ni = blockIdx.x * blockDim.x + threadIdx.x;
    int mi = blockIdx.y;
    if (ni >= n || mi >= m) return;
    const float* z_row = z + (size_t)mi * r;
    const unsigned short* b_row = b_f16 + (size_t)ni * r;
    float acc = 0.0f;
    for (int ri = 0; ri < r; ++ri) {
        float bv;
        asm("cvt.f32.f16 %0, %1;" : "=f"(bv) : "h"(b_row[ri]));
        acc = fmaf(z_row[ri], bv, acc);
    }
    y_out[(size_t)mi * n + ni] += scale * acc;
}

// DeepConf / Batched Top-32 Sampling + Exact Full-Vocab LogSumExp Kernel (CUDA-Graph safe!).
// Grid: (bsz, 1, 1), Block: (256, 1, 1). Reads logits [B, V], applies optional softcap,
// writes top32_vals [B, 32], top32_ids [B, 32], and exact row_lse [B].
__global__ void logits_top32_stats_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ top32_vals,
    int* __restrict__ top32_ids,
    float* __restrict__ row_lse,
    int bsz,
    int vocab,
    float softcap
) {
    int b = blockIdx.x;
    if (b >= bsz) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * vocab;

    float v1 = -1e30f, v2 = -1e30f;
    int i1 = 0, i2 = 0;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (softcap > 0.0f) {
            v = tanhf(v / softcap) * softcap;
        }
        if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v; i1 = i;
        } else if (v > v2) {
            v2 = v; i2 = i;
        }
    }
    __shared__ float s_v[512];
    __shared__ int s_i[512];
    __shared__ float s_red[256];
    s_v[tid] = v1;
    s_i[tid] = i1;
    s_v[tid + 256] = v2;
    s_i[tid + 256] = i2;
    s_red[tid] = v1;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
        }
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (softcap > 0.0f) {
            v = tanhf(v / softcap) * softcap;
        }
        sum_e += __expf(v - row_max);
    }
    s_red[tid] = sum_e;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_lse[b] = row_max + logf(fmaxf(s_red[0], 1e-30f));
        float* ov = top32_vals + (size_t)b * 32;
        int* oi = top32_ids + (size_t)b * 32;
        for (int k = 0; k < 32; ++k) {
            float bv = -1e30f;
            int bi = 0;
            int bpos = 0;
            for (int j = 0; j < 512; ++j) {
                if (s_v[j] > bv) {
                    bv = s_v[j];
                    bi = s_i[j];
                    bpos = j;
                }
            }
            ov[k] = bv;
            oi[k] = bi;
            s_v[bpos] = -1e30f;
        }
    }
}

// GPU Vision patch pixel scaling: x[i] = 2.0f * (x[i] - 0.5f)
__global__ void vision_scale_pixels_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = 2.0f * (x[i] - 0.5f);
    }
}

// GPU Vision 2D learned position embedding add:
// hidden[p, j] += pos_table[px * d + j] + pos_table[(pos_size + py) * d + j]
__global__ void vision_add_pos_embed_f32_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ pos_table,
    const int* __restrict__ pos_xy,
    int n_valid,
    int d,
    int pos_size
) {
    int p = blockIdx.x;
    if (p >= n_valid) return;
    int px = pos_xy[2 * p];
    int py = pos_xy[2 * p + 1];
    if (px < 0) px = 0;
    if (py < 0) py = 0;
    size_t x_off = (size_t)px * d;
    size_t y_off = (size_t)(pos_size + py) * d;
    size_t h_off = (size_t)p * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        hidden[h_off + j] += pos_table[x_off + j] + pos_table[y_off + j];
    }
}

// GPU Vision k*k spatial pooler + *sqrt(d) + optional standardization:
// soft_to_patch[s * k_sq + slot] gives patch index (or -1 if empty).
__global__ void vision_pool_standardize_f32_kernel(
    const float* __restrict__ hidden,
    const int* __restrict__ soft_to_patch,
    const float* __restrict__ std_bias,
    const float* __restrict__ std_scale,
    float* __restrict__ pooled,
    int n_soft,
    int d,
    int k_sq,
    float scale_factor,
    int do_standardize
) {
    int s = blockIdx.x;
    if (s >= n_soft) return;
    const int* slots = soft_to_patch + (size_t)s * k_sq;
    size_t out_off = (size_t)s * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float acc = 0.0f;
        for (int u = 0; u < k_sq; ++u) {
            int p = slots[u];
            if (p >= 0) {
                acc += hidden[(size_t)p * d + j];
            }
        }
        acc *= scale_factor;
        if (do_standardize) {
            acc = (acc - std_bias[j]) * std_scale[j];
        }
        pooled[out_off + j] = acc;
    }
}

// 100% GPU-resident Gemma 4 USM-Conformer Chunked Local Relative-Position Self-Attention.
// Grid: (num_blocks, n_heads), Block: 128 threads (1 thread per head_dim lane).
__global__ void audio_chunked_rel_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ rel_k,
    const float* __restrict__ per_dim_scale,
    const int* __restrict__ mask,
    float* __restrict__ out,
    int seq_len,
    int chunk_size,
    int max_past,
    int context_size,
    int pos_len,
    int n_heads,
    int head_dim,
    float q_scale,
    float k_scale,
    float softcap
) {
    int blk = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int blk_start = blk * chunk_size;
    if (blk_start >= seq_len || h >= n_heads) return;
    int blk_len = seq_len - blk_start;
    if (blk_len > chunk_size) blk_len = chunk_size;

    __shared__ float s_qscale[256];
    __shared__ float s_bd[384];
    __shared__ float s_logits[64];
    __shared__ float s_red[4];

    for (int c = tid; c < head_dim; c += blockDim.x) {
        float x = per_dim_scale[c];
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        s_qscale[c] = q_scale * sp;
    }
    __syncthreads();

    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;

    // 1. Precompute bd_raw[li, p] = dot(Q_scaled[blk_start + li, h], rel_k[p, h])
    for (int li = 0; li < blk_len; ++li) {
        int qi = blk_start + li;
        const float* q_ptr = q + ((size_t)qi * n_heads + h) * head_dim;
        for (int p = 0; p < pos_len; ++p) {
            const float* rk_ptr = rel_k + ((size_t)p * n_heads + h) * head_dim;
            float sum = 0.0f;
            for (int c = tid; c < head_dim; c += blockDim.x) {
                sum += (q_ptr[c] * s_qscale[c]) * rk_ptr[c];
            }
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_red[warp] = sum;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < n_warps; ++w) tot += s_red[w];
                s_bd[li * pos_len + p] = tot;
            }
            __syncthreads();
        }
    }

    // 2. Chunked relative-position attention with softcap & causal/past mask
    for (int li = 0; li < blk_len; ++li) {
        int qi = blk_start + li;
        const float* q_ptr = q + ((size_t)qi * n_heads + h) * head_dim;
        for (int ctx_j = 0; ctx_j < context_size; ++ctx_j) {
            int kj_signed = blk_start - max_past + ctx_j;
            int dist = qi - kj_signed;
            bool valid = (kj_signed >= 0 && kj_signed < seq_len && mask[kj_signed] != 0 && dist >= 0 && dist < max_past);
            if (!valid) {
                if (tid == 0) s_logits[ctx_j] = -1e9f;
                __syncthreads();
                continue;
            }
            const float* k_ptr = k + ((size_t)kj_signed * n_heads + h) * head_dim;
            float sum = 0.0f;
            for (int c = tid; c < head_dim; c += blockDim.x) {
                sum += (q_ptr[c] * s_qscale[c]) * (k_ptr[c] * k_scale);
            }
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_red[warp] = sum;
            __syncthreads();
            if (tid == 0) {
                float ac = 0.0f;
                for (int w = 0; w < n_warps; ++w) ac += s_red[w];
                int flat_pos = li * context_size + ctx_j;
                int src_row = flat_pos / (context_size + 1);
                int src_col = flat_pos % (context_size + 1);
                float bd_val = (src_col < pos_len) ? s_bd[src_row * pos_len + src_col] : 0.0f;
                float w = ac + bd_val;
                s_logits[ctx_j] = tanhf(w / softcap) * softcap;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float m = -1e30f;
            for (int j = 0; j < context_size; ++j) m = fmaxf(m, s_logits[j]);
            float s = 0.0f;
            for (int j = 0; j < context_size; ++j) {
                float e = expf(s_logits[j] - m);
                s_logits[j] = e;
                s += e;
            }
            float inv = (s > 1e-12f) ? (1.0f / s) : 0.0f;
            for (int j = 0; j < context_size; ++j) s_logits[j] *= inv;
        }
        __syncthreads();

        float* out_ptr = out + ((size_t)qi * n_heads + h) * head_dim;
        for (int c = tid; c < head_dim; c += blockDim.x) {
            float acc = 0.0f;
            for (int ctx_j = 0; ctx_j < context_size; ++ctx_j) {
                int kj_signed = blk_start - max_past + ctx_j;
                if (kj_signed >= 0 && kj_signed < seq_len) {
                    float w = s_logits[ctx_j];
                    if (w != 0.0f) {
                        acc += w * v[((size_t)kj_signed * n_heads + h) * head_dim + c];
                    }
                }
            }
            out_ptr[c] = acc;
        }
        __syncthreads();
    }
}

// 100% GPU-resident Fused GLU + Causal Depthwise Conv1d for Gemma 4 USM-Conformer.
__global__ void audio_glu_dwconv1d_f32_kernel(
    const float* __restrict__ lin_start,
    const float* __restrict__ dw_w,
    float* __restrict__ out,
    int seq_len,
    int d,
    int conv_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * d) return;
    int t = idx / d;
    int c = idx - t * d;
    int left_pad = conv_k - 1;
    float acc = 0.0f;
    const float* w_c = dw_w + (size_t)c * conv_k;
    for (int j = 0; j < conv_k; ++j) {
        int src_t = t + j - left_pad;
        if (src_t >= 0 && src_t < seq_len) {
            const float* src = lin_start + (size_t)src_t * (2 * d);
            float sig = 1.0f / (1.0f + expf(-src[d + c]));
            acc += (src[c] * sig) * w_c[j];
        }
    }
    out[idx] = acc;
}

// Block-diagonal packed causal GQA/MQA attention across B packed requests (total_tokens = sum L_b).
// seg_starts[qi] gives the first token index of qi's request in the packed buffer.
__global__ void causal_gqa_attn_packed_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ seg_starts,
    float* __restrict__ out,
    int total_tokens,
    int n_heads,
    int kv_heads,
    int head_dim,
    int sliding_window
) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (qi >= total_tokens || h >= n_heads) return;

    int kv_groups = n_heads / kv_heads;
    int kvh = h / kv_groups;
    int seg0 = seg_starts[qi];
    int local_pos = qi - seg0;
    int k_start = (sliding_window > 0 && local_pos >= sliding_window)
        ? (seg0 + local_pos + 1 - sliding_window)
        : seg0;
    int k_end = qi;

    const float* q_vec = q + ((size_t)qi * n_heads + h) * head_dim;
    float* out_vec = out + ((size_t)qi * n_heads + h) * head_dim;

    float q_reg[4];
    float acc[4];
    int n_u = (head_dim + 255) >> 8;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int d = tid + u * 256;
        q_reg[u] = (d < head_dim) ? q_vec[d] : 0.0f;
        acc[u] = 0.0f;
    }

    __shared__ float s_red[256];
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int ki = k_start; ki <= k_end; ++ki) {
        const float* k_vec = k + ((size_t)ki * kv_heads + kvh) * head_dim;
        float pdot = 0.0f;
        for (int u = 0; u < n_u; ++u) {
            int d = tid + u * 256;
            if (d < head_dim) pdot += q_reg[u] * k_vec[d];
        }
        s_red[tid] = pdot;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float score = s_red[0];
        __syncthreads();

        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        const float* v_vec = v + ((size_t)ki * kv_heads + kvh) * head_dim;
        for (int u = 0; u < n_u; ++u) {
            int d = tid + u * 256;
            if (d < head_dim) {
                acc[u] = acc[u] * alpha + beta * v_vec[d];
            }
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int u = 0; u < n_u; ++u) {
        int d = tid + u * 256;
        if (d < head_dim) {
            out_vec[d] = acc[u] * inv_l;
        }
    }
}

}
"#;

struct NvrtcKernels {
    _cuda_driver: Library,
    module: *mut c_void,
    nvfp4_module: *mut c_void,
    cu_module_unload: CuModuleUnloadFn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_stream_create: CuStreamCreateFn,
    cu_stream_destroy: CuStreamDestroyFn,
    cu_stream_sync: CuStreamSyncFn,
    cu_memcpy_htod_async: CuMemcpyHtoDAsyncFn,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsyncFn,
    cu_memcpy_dtod_async: CuMemcpyDtoDAsyncFn,
    cu_stream_begin_capture: Option<CuStreamBeginCaptureFn>,
    cu_stream_end_capture: Option<CuStreamEndCaptureFn>,
    cu_graph_instantiate: Option<CuGraphInstantiateFn>,
    cu_graph_launch: Option<CuGraphLaunchFn>,
    cu_graph_destroy: Option<CuGraphDestroyFn>,
    cu_graph_exec_destroy: Option<CuGraphExecDestroyFn>,
    cu_graph_upload: Option<CuGraphUploadFn>,
    cu_mem_host_alloc: Option<CuMemHostAllocFn>,
    cu_mem_free_host: Option<CuMemFreeHostFn>,
    cu_event_create: Option<CuEventCreateFn>,
    cu_event_destroy: Option<CuEventDestroyFn>,
    cu_event_record: Option<CuEventRecordFn>,
    cu_event_sync: Option<CuEventSyncFn>,
    cu_launch_coop_kernel: Option<CuLaunchCooperativeKernelFn>,
    fn_f32_to_f16: *mut c_void,
    fn_rms_norm: *mut c_void,
    fn_apply_rope: *mut c_void,
    fn_causal_attn: *mut c_void,
    fn_residual_add: *mut c_void,
    fn_geglu_tanh: *mut c_void,
    fn_ple_init_combine: *mut c_void,
    fn_ple_gate_mul: *mut c_void,
    fn_scale_inplace: *mut c_void,
    fn_clip_inplace: *mut c_void,
    fn_clip_copy: *mut c_void,
    fn_silu_inplace: *mut c_void,
    fn_residual_add_scaled: *mut c_void,
    fn_vision_2d_rope: *mut c_void,
    fn_bidir_mha: *mut c_void,
    fn_bidir_mha_flash_hd64: *mut c_void,
    fn_bidir_mha_flash_hd64_fp16tc: *mut c_void,
    fn_causal_attn_flash_fp16tc: *mut c_void,
    fn_dequant_q8_to_f16: *mut c_void,
    fn_dequant_q4_0_to_f16: *mut c_void,
    fn_dequant_nvfp4_to_f16: *mut c_void,
    fn_lora_q8_down_f16: *mut c_void,
    fn_lora_up_add_f16: *mut c_void,
    fn_logits_top32_stats: *mut c_void,
    fn_vision_scale_pixels: *mut c_void,
    fn_vision_add_pos_embed: *mut c_void,
    fn_vision_pool_standardize: *mut c_void,
    fn_audio_chunked_rel_attn: *mut c_void,
    fn_audio_glu_dwconv1d: *mut c_void,
    fn_causal_attn_packed: *mut c_void,
    fn_quartz_lazy_prope_25: *mut c_void,
    fn_quartz_score_compressed_384: *mut c_void,
    fn_quartz_block_sparse_hd512: *mut c_void,
    fn_quartz_softcap_tanh: *mut c_void,
    fn_quartz_argmax_rows: *mut c_void,
    fn_quartz_loop_gate_blend: *mut c_void,
    fn_quartz_extract_unrot: *mut c_void,
    fn_quartz_gemv_q8_m1to4: *mut c_void,
    fn_quartz_gemv_q4_0_m1to4: *mut c_void,
    // Hyper-optimized __dp4a + fused + dynamic-meta kernels
    fn_quant_f32_to_q8_1: *mut c_void,
    fn_rms_norm_quant_q8_1: *mut c_void,
    fn_post_norm_res_pre_norm_quant_q8_1: *mut c_void,
    fn_post_ple_norm_res_scale: *mut c_void,
    fn_ple_gate_mul_quant_q8_1: *mut c_void,
    fn_ple_init_scale_norm_combine: *mut c_void,
    fn_gather_i8_rows_f32: *mut c_void,
    fn_copy_row_dyn_f32: *mut c_void,
    fn_qk_norm_rope_kv_write_dyn: *mut c_void,
    fn_causal_gqa_attn_dyn_quant_q8_1: *mut c_void,
    fn_gemv_q4_0_dp4a_m1: *mut c_void,
    fn_gemv_q4_0_dp4a_m1to4: *mut c_void,
    fn_gemv_q4_0_dp4a_dual_geglu: *mut c_void,
    fn_gemv_q4_0_dp4a_qkv: *mut c_void,
    fn_gemv_q8_dp4a_m1: *mut c_void,
    fn_gemv_q8_dp4a_m1to4: *mut c_void,
    fn_gemv_q8_dp4a_dual_geglu: *mut c_void,
    fn_gemv_q8_dp4a_qkv: *mut c_void,
    fn_argmax_stage1: *mut c_void,
    fn_argmax_stage2: *mut c_void,
    fn_mtp_cat_norm_quant_q8_1: *mut c_void,
    fn_gemv_f16_m1to4: *mut c_void,
    // Stage 3 Mega-Fused kernels
    fn_gemv_q4_0_dp4a_dual_geglu_quant_m1: *mut c_void,
    fn_gemv_q4_0_dp4a_dual_geglu_quant_m1to4: *mut c_void,
    fn_gemv_q8_dp4a_dual_geglu_quant_m1: *mut c_void,
    fn_gemv_q8_dp4a_dual_geglu_quant_m1to4: *mut c_void,
    fn_ple_gate_dp4a_mul_quant_q4_0: *mut c_void,
    fn_ple_gate_dp4a_mul_quant_q8: *mut c_void,
    fn_post_ple_res_scale_next_norm_quant: *mut c_void,
    fn_causal_gqa_fused_qkv_norm_rope_quant: *mut c_void,
    fn_argmax_stage2_auto_inc: *mut c_void,
    fn_gemv_q4_0_dp4a_rowcta: *mut c_void,
    fn_gemv_q8_dp4a_rowcta: *mut c_void,
    fn_gemv_q4_0_dp4a_rowcta_m1: *mut c_void,
    fn_gemv_q8_dp4a_rowcta_m1: *mut c_void,
    fn_gemv_q4_0_dp4a_qkv_m1: *mut c_void,
    fn_gemv_q8_dp4a_qkv_m1: *mut c_void,
    // Dark Magic V2: Shortlist argmax + fused zero-logits-write lm_head+argmax
    fn_argmax_stage2_shortlist: *mut c_void,
    fn_lm_head_argmax_q4_0_dp4a: *mut c_void,
    fn_lm_head_argmax_q8_dp4a: *mut c_void,
    // Dark Magic V3 Stage 1A: Zero-CPU-Sync GPU-side speculative verify
    fn_mtp_gpu_verify: *mut c_void,
    // Dark Magic V3 Stage 1B + Stage 2 + Stage 3: m5to8, EAGLE-3, Deep Tree-8, Q3_0, Blackwell NVFP4
    fn_gemv_q4_0_dp4a_m5to8: *mut c_void,
    fn_gemv_q8_dp4a_m5to8: *mut c_void,
    fn_gemv_q4_0_dp4a_rowcta_m5to8: *mut c_void,
    fn_gemv_q8_dp4a_rowcta_m5to8: *mut c_void,
    fn_dual_geglu_q4_0_dp4a_quant_m5to8: *mut c_void,
    fn_dual_geglu_q8_dp4a_quant_m5to8: *mut c_void,
    fn_gemv_q4_0_dp4a_qkv_m5to8: *mut c_void,
    fn_gemv_q8_dp4a_qkv_m5to8: *mut c_void,
    fn_ple_gate_dp4a_mul_quant_q4_0_m5to8: *mut c_void,
    fn_ple_gate_dp4a_mul_quant_q8_m5to8: *mut c_void,
    fn_lm_head_argmax_q4_0_dp4a_m5to8: *mut c_void,
    fn_lm_head_argmax_q8_dp4a_m5to8: *mut c_void,
    fn_eagle3_fuse_taps_quant: *mut c_void,
    fn_eagle3_kv_write_dyn: *mut c_void,
    fn_eagle3_attn_quant_dyn: *mut c_void,
    fn_eagle3_cat_norm_quant_edges: *mut c_void,
    fn_lm_head_top2_q4_0_dp4a: *mut c_void,
    fn_lm_head_top2_q8_dp4a: *mut c_void,
    fn_top2_stage2_shortlist: *mut c_void,
    fn_tree8_qk_norm_rope_kv_write: *mut c_void,
    fn_tree8_gqa_attn_dyn_quant: *mut c_void,
    fn_tree8_gpu_verify: *mut c_void,
    fn_tree8_kv_compact: *mut c_void,
    fn_gemv_q3_0_dp4a_rowcta_m1to4: *mut c_void,
    fn_gemv_q3_0_dp4a_rowcta_m5to8: *mut c_void,
    fn_dual_geglu_q3_0_dp4a_quant_m1to4: *mut c_void,
    fn_dual_geglu_q3_0_dp4a_quant_m5to8: *mut c_void,
    fn_quant_f32_to_nvfp4: *mut c_void,
    fn_quant_q8_to_nvfp4: *mut c_void,
    fn_gemm_nvfp4_tc_m1to8: *mut c_void,
    fn_gemm_nvfp4_tc_splitk_m1to8: *mut c_void,
    fn_zero_f32_nvfp4: *mut c_void,
    fn_gemm_nvfp4_tc_qkv: *mut c_void,
    fn_gemm_nvfp4_tc_dual_geglu_nvfp4: *mut c_void,
    fn_gemv_nvfp4_w16_m1to3: *mut c_void,
    fn_gemv_nvfp4_w16_m4to8: *mut c_void,
    fn_gemv_nvfp4_w32_m1to3: *mut c_void,
    fn_gemv_nvfp4_w32_m4to8: *mut c_void,
    fn_gemv_nvfp4_qkv_m1to3: *mut c_void,
    fn_gemv_nvfp4_qkv_m4to8: *mut c_void,
    fn_dual_geglu_nvfp4_m1to3: *mut c_void,
    fn_dual_geglu_nvfp4_m4to8: *mut c_void,
    // Dark Magic V2 Stage C: 1-Launch Persistent Cooperative Decode Megakernels
    fn_mega_q4_0_m1: *mut c_void,
    fn_mega_q4_0_m1to4: *mut c_void,
    fn_mega_q8_m1: *mut c_void,
    fn_mega_q8_m1to4: *mut c_void,
    mega_ctas_q4_0_m1: u32,
    mega_ctas_q4_0_m1to4: u32,
    mega_ctas_q8_m1: u32,
    mega_ctas_q8_m1to4: u32,
}

impl Drop for NvrtcKernels {
    fn drop(&mut self) {
        unsafe {
            if !self.nvfp4_module.is_null() {
                (self.cu_module_unload)(self.nvfp4_module);
            }
            if !self.module.is_null() {
                (self.cu_module_unload)(self.module);
            }
        }
    }
}

impl NvrtcKernels {
    unsafe fn try_compile() -> Result<Self> {
        unsafe {
            let cuda_driver = Library::new("libcuda.so.1")
                .or_else(|_| Library::new("libcuda.so"))
                .map_err(|e| anyhow!("Failed to load libcuda: {e}"))?;
            let nvrtc = Library::new("libnvrtc.so.13")
                .or_else(|_| Library::new("libnvrtc.so.12"))
                .or_else(|_| Library::new("libnvrtc.so"))
                .map_err(|e| anyhow!("Failed to load libnvrtc: {e}"))?;

            let cu_module_load_data: CuModuleLoadDataFn = *cuda_driver.get(b"cuModuleLoadData\0")?;
            let cu_module_unload: CuModuleUnloadFn = *cuda_driver.get(b"cuModuleUnload\0")?;
            let cu_module_get_fn: CuModuleGetFunctionFn = *cuda_driver.get(b"cuModuleGetFunction\0")?;
            let cu_launch_kernel: CuLaunchKernelFn = *cuda_driver.get(b"cuLaunchKernel\0")?;
            let cu_stream_create: CuStreamCreateFn = *cuda_driver.get(b"cuStreamCreate\0")?;
            let cu_stream_destroy: CuStreamDestroyFn = *cuda_driver
                .get(b"cuStreamDestroy_v2\0")
                .or_else(|_| cuda_driver.get(b"cuStreamDestroy\0"))?;
            let cu_stream_sync: CuStreamSyncFn = *cuda_driver.get(b"cuStreamSynchronize\0")?;
            let cu_memcpy_htod_async: CuMemcpyHtoDAsyncFn = *cuda_driver
                .get(b"cuMemcpyHtoDAsync_v2\0")
                .or_else(|_| cuda_driver.get(b"cuMemcpyHtoDAsync\0"))?;
            let cu_memcpy_dtoh_async: CuMemcpyDtoHAsyncFn = *cuda_driver
                .get(b"cuMemcpyDtoHAsync_v2\0")
                .or_else(|_| cuda_driver.get(b"cuMemcpyDtoHAsync\0"))?;
            let cu_memcpy_dtod_async: CuMemcpyDtoDAsyncFn = *cuda_driver
                .get(b"cuMemcpyDtoDAsync_v2\0")
                .or_else(|_| cuda_driver.get(b"cuMemcpyDtoDAsync\0"))?;

            let cu_stream_begin_capture: Option<CuStreamBeginCaptureFn> = cuda_driver
                .get::<CuStreamBeginCaptureFn>(b"cuStreamBeginCapture_v2\0")
                .ok()
                .map(|s| *s);
            let cu_stream_end_capture: Option<CuStreamEndCaptureFn> = cuda_driver
                .get::<CuStreamEndCaptureFn>(b"cuStreamEndCapture\0")
                .ok()
                .map(|s| *s);
            let cu_graph_instantiate: Option<CuGraphInstantiateFn> = cuda_driver
                .get::<CuGraphInstantiateFn>(b"cuGraphInstantiateWithFlags\0")
                .ok()
                .map(|s| *s);
            let cu_graph_launch: Option<CuGraphLaunchFn> = cuda_driver
                .get::<CuGraphLaunchFn>(b"cuGraphLaunch\0")
                .ok()
                .map(|s| *s);
            let cu_graph_destroy: Option<CuGraphDestroyFn> = cuda_driver
                .get::<CuGraphDestroyFn>(b"cuGraphDestroy\0")
                .ok()
                .map(|s| *s);
            let cu_graph_exec_destroy: Option<CuGraphExecDestroyFn> = cuda_driver
                .get::<CuGraphExecDestroyFn>(b"cuGraphExecDestroy\0")
                .ok()
                .map(|s| *s);
            let cu_graph_upload: Option<CuGraphUploadFn> = cuda_driver
                .get::<CuGraphUploadFn>(b"cuGraphUpload\0")
                .ok()
                .map(|s| *s);
            let cu_mem_host_alloc: Option<CuMemHostAllocFn> = cuda_driver
                .get::<CuMemHostAllocFn>(b"cuMemHostAlloc\0")
                .ok()
                .map(|s| *s);
            let cu_mem_free_host: Option<CuMemFreeHostFn> = cuda_driver
                .get::<CuMemFreeHostFn>(b"cuMemFreeHost\0")
                .ok()
                .map(|s| *s);
            let cu_event_create: Option<CuEventCreateFn> = cuda_driver
                .get::<CuEventCreateFn>(b"cuEventCreate\0")
                .ok()
                .map(|s| *s);
            let cu_event_destroy: Option<CuEventDestroyFn> = cuda_driver
                .get::<CuEventDestroyFn>(b"cuEventDestroy_v2\0")
                .or_else(|_| cuda_driver.get::<CuEventDestroyFn>(b"cuEventDestroy\0"))
                .ok()
                .map(|s| *s);
            let cu_event_record: Option<CuEventRecordFn> = cuda_driver
                .get::<CuEventRecordFn>(b"cuEventRecord\0")
                .ok()
                .map(|s| *s);
            let cu_event_sync: Option<CuEventSyncFn> = cuda_driver
                .get::<CuEventSyncFn>(b"cuEventSynchronize\0")
                .ok()
                .map(|s| *s);
            let cu_device_get: Option<CuDeviceGetFn> = cuda_driver
                .get::<CuDeviceGetFn>(b"cuDeviceGet\0")
                .ok()
                .map(|s| *s);
            let cu_device_get_attr: Option<CuDeviceGetAttributeFn> = cuda_driver
                .get::<CuDeviceGetAttributeFn>(b"cuDeviceGetAttribute\0")
                .ok()
                .map(|s| *s);
            let cu_occ_max_blocks: Option<CuOccupancyMaxActiveBlocksFn> = cuda_driver
                .get::<CuOccupancyMaxActiveBlocksFn>(b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0")
                .ok()
                .map(|s| *s);
            let cu_launch_coop_kernel: Option<CuLaunchCooperativeKernelFn> = cuda_driver
                .get::<CuLaunchCooperativeKernelFn>(b"cuLaunchCooperativeKernel\0")
                .ok()
                .map(|s| *s);

            let mut cu_dev = 0i32;
            let mut sm_major = 8i32;
            let mut sm_minor = 0i32;
            let mut num_sms = 0i32;
            if let (Some(dget), Some(dattr)) = (cu_device_get, cu_device_get_attr) {
                if dget(&mut cu_dev, 0) == 0 {
                    let _ = dattr(&mut sm_major, 75, cu_dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
                    let _ = dattr(&mut sm_minor, 76, cu_dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
                    let _ = dattr(&mut num_sms, 16, cu_dev);  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
                }
            }

            let nvrtc_create: Symbol<NvrtcCreateProgramFn> = nvrtc.get(b"nvrtcCreateProgram\0")?;
            let nvrtc_compile: Symbol<NvrtcCompileProgramFn> = nvrtc.get(b"nvrtcCompileProgram\0")?;
            let nvrtc_ptx_size: Symbol<NvrtcGetPTXSizeFn> = nvrtc.get(b"nvrtcGetPTXSize\0")?;
            let nvrtc_get_ptx: Symbol<NvrtcGetPTXFn> = nvrtc.get(b"nvrtcGetPTX\0")?;
            let nvrtc_destroy: Symbol<NvrtcDestroyProgramFn> = nvrtc.get(b"nvrtcDestroyProgram\0")?;
            let nvrtc_log_size: Symbol<NvrtcGetProgramLogSizeFn> = nvrtc.get(b"nvrtcGetProgramLogSize\0")?;
            let nvrtc_get_log: Symbol<NvrtcGetProgramLogFn> = nvrtc.get(b"nvrtcGetProgramLog\0")?;

            let enable_mega = std::env::var("QUARTZ_MEGAKERNEL").map(|v| v == "1").unwrap_or(false);
            let mut combined_src = format!(
                "{}\n{}\n{}\n",
                GEMMA4_CUDA_KERNELS_SRC,
                crate::sparse_attn::QUARTZ_SPARSE_CUDA_NVRTC_SRC,
                crate::cuda_v3::CUDA_V3_KERNELS_SRC
            );
            if enable_mega {
                combined_src.push_str(crate::cuda_megakernel::QUARTZ_MEGAKERNEL_CUDA_SRC);
                combined_src.push('\n');
            }
            let src_c = CString::new(combined_src)?;
            let name_c = CString::new("quartz_kernels.cu")?;

            let mut arch_candidates: Vec<String> = Vec::with_capacity(5);
            arch_candidates.push(format!("--gpu-architecture=compute_{}{}", sm_major, sm_minor));
            arch_candidates.push("--gpu-architecture=compute_90".to_string());
            arch_candidates.push("--gpu-architecture=compute_89".to_string());
            arch_candidates.push("--gpu-architecture=compute_80".to_string());
            let mut prog: *mut c_void = std::ptr::null_mut();
            let mut cst = -1i32;
            let mut last_log = String::new();
            for arch in &arch_candidates {
                let mut p: *mut c_void = std::ptr::null_mut();
                let st = nvrtc_create(
                    &mut p,
                    src_c.as_ptr(),
                    name_c.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                );
                ensure!(st == 0 && !p.is_null(), "nvrtcCreateProgram failed: {st}");
                let opt_arch = CString::new(arch.as_str())?;
                let opts = [opt_arch.as_ptr()];
                cst = nvrtc_compile(p, opts.len() as i32, opts.as_ptr());
                if cst == 0 {
                    prog = p;
                    break;
                }
                let mut lsz = 0usize;
                nvrtc_log_size(p, &mut lsz);
                let mut lbuf = vec![0u8; lsz.max(1)];
                nvrtc_get_log(p, lbuf.as_mut_ptr() as *mut c_char);
                last_log = CStr::from_bytes_until_nul(&lbuf)
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default();
                nvrtc_destroy(&mut p);
            }
            if cst != 0 || prog.is_null() {
                return Err(anyhow!("nvrtcCompileProgram failed ({cst}): {last_log}"));
            }

            let mut ptx_size = 0usize;
            ensure!(nvrtc_ptx_size(prog, &mut ptx_size) == 0, "nvrtcGetPTXSize failed");
            let mut ptx = vec![0u8; ptx_size + 1];
            ensure!(
                nvrtc_get_ptx(prog, ptx.as_mut_ptr() as *mut c_char) == 0,
                "nvrtcGetPTX failed"
            );
            nvrtc_destroy(&mut prog);

            let mut module: *mut c_void = std::ptr::null_mut();
            let mst = cu_module_load_data(&mut module, ptx.as_ptr() as *const c_void);
            ensure!(mst == 0 && !module.is_null(), "cuModuleLoadData failed: {mst}");

            // Optional isolated Blackwell (`sm_120a`) Native NVFP4 Tensor Core module (never blocks main NVRTC!)
            let mut nvfp4_module: *mut c_void = std::ptr::null_mut();
            let mut fn_quant_f32_to_nvfp4: *mut c_void = std::ptr::null_mut();
            let mut fn_quant_q8_to_nvfp4: *mut c_void = std::ptr::null_mut();
            let mut fn_gemm_nvfp4_tc_m1to8: *mut c_void = std::ptr::null_mut();
            let mut fn_gemm_nvfp4_tc_splitk_m1to8: *mut c_void = std::ptr::null_mut();
            let mut fn_zero_f32_nvfp4: *mut c_void = std::ptr::null_mut();
            let mut fn_gemm_nvfp4_tc_qkv: *mut c_void = std::ptr::null_mut();
            let mut fn_gemm_nvfp4_tc_dual_geglu_nvfp4: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_w16_m1to3: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_w16_m4to8: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_w32_m1to3: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_w32_m4to8: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_qkv_m1to3: *mut c_void = std::ptr::null_mut();
            let mut fn_gemv_nvfp4_qkv_m4to8: *mut c_void = std::ptr::null_mut();
            let mut fn_dual_geglu_nvfp4_m1to3: *mut c_void = std::ptr::null_mut();
            let mut fn_dual_geglu_nvfp4_m4to8: *mut c_void = std::ptr::null_mut();
            if sm_major >= 12 {
                if let (Ok(nsrc), Ok(nname), Ok(narch)) = (
                    CString::new(crate::cuda_v3::CUDA_BLACKWELL_NVFP4_SRC),
                    CString::new("quartz_nvfp4.cu"),
                    CString::new(format!("--gpu-architecture=compute_{}{}a", sm_major, sm_minor)),
                ) {
                    let mut np: *mut c_void = std::ptr::null_mut();
                    if nvrtc_create(&mut np, nsrc.as_ptr(), nname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) == 0
                        && !np.is_null()
                    {
                        let nopts = [narch.as_ptr()];
                        if nvrtc_compile(np, 1, nopts.as_ptr()) == 0 {
                            let mut npsz = 0usize;
                            if nvrtc_ptx_size(np, &mut npsz) == 0 {
                                let mut nptx = vec![0u8; npsz + 1];
                                if nvrtc_get_ptx(np, nptx.as_mut_ptr() as *mut c_char) == 0 {
                                    let mut nm: *mut c_void = std::ptr::null_mut();
                                    if cu_module_load_data(&mut nm, nptx.as_ptr() as *const c_void) == 0 && !nm.is_null() {
                                        let mut f1: *mut c_void = std::ptr::null_mut();
                                        let mut f1q: *mut c_void = std::ptr::null_mut();
                                        let mut f2: *mut c_void = std::ptr::null_mut();
                                        let mut f3: *mut c_void = std::ptr::null_mut();
                                        let mut fz: *mut c_void = std::ptr::null_mut();
                                        let mut fqkv: *mut c_void = std::ptr::null_mut();
                                        let mut fdg: *mut c_void = std::ptr::null_mut();
                                        let mut fg16: *mut c_void = std::ptr::null_mut();
                                        let mut fg16_4: *mut c_void = std::ptr::null_mut();
                                        let mut fg32: *mut c_void = std::ptr::null_mut();
                                        let mut fg32_4: *mut c_void = std::ptr::null_mut();
                                        let mut fgqkv: *mut c_void = std::ptr::null_mut();
                                        let mut fgqkv_4: *mut c_void = std::ptr::null_mut();
                                        let mut fgdu: *mut c_void = std::ptr::null_mut();
                                        let mut fgdu_4: *mut c_void = std::ptr::null_mut();
                                        if cu_module_get_fn(&mut f1, nm, b"quartz_quant_f32_to_nvfp4_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut f1q, nm, b"quartz_quant_q8_to_nvfp4_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut f2, nm, b"quartz_gemm_nvfp4_tc_m1to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut f3, nm, b"quartz_gemm_nvfp4_tc_splitk_m1to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fz, nm, b"quartz_zero_f32_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fqkv, nm, b"quartz_gemm_nvfp4_tc_qkv_m1to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fdg, nm, b"quartz_gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fg16, nm, b"quartz_gemv_nvfp4_w16_m1to3_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fg16_4, nm, b"quartz_gemv_nvfp4_w16_m4to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fg32, nm, b"quartz_gemv_nvfp4_w32_m1to3_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fg32_4, nm, b"quartz_gemv_nvfp4_w32_m4to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fgqkv, nm, b"quartz_gemv_nvfp4_qkv_m1to3_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fgqkv_4, nm, b"quartz_gemv_nvfp4_qkv_m4to8_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fgdu, nm, b"quartz_dual_geglu_nvfp4_m1to3_kernel\0".as_ptr() as *const c_char) == 0
                                            && cu_module_get_fn(&mut fgdu_4, nm, b"quartz_dual_geglu_nvfp4_m4to8_kernel\0".as_ptr() as *const c_char) == 0
                                        {
                                            nvfp4_module = nm;
                                            fn_quant_f32_to_nvfp4 = f1;
                                            fn_quant_q8_to_nvfp4 = f1q;
                                            fn_gemm_nvfp4_tc_m1to8 = f2;
                                            fn_gemm_nvfp4_tc_splitk_m1to8 = f3;
                                            fn_zero_f32_nvfp4 = fz;
                                            fn_gemm_nvfp4_tc_qkv = fqkv;
                                            fn_gemm_nvfp4_tc_dual_geglu_nvfp4 = fdg;
                                            fn_gemv_nvfp4_w16_m1to3 = fg16;
                                            fn_gemv_nvfp4_w16_m4to8 = fg16_4;
                                            fn_gemv_nvfp4_w32_m1to3 = fg32;
                                            fn_gemv_nvfp4_w32_m4to8 = fg32_4;
                                            fn_gemv_nvfp4_qkv_m1to3 = fgqkv;
                                            fn_gemv_nvfp4_qkv_m4to8 = fgqkv_4;
                                            fn_dual_geglu_nvfp4_m1to3 = fgdu;
                                            fn_dual_geglu_nvfp4_m4to8 = fgdu_4;
                                        } else {
                                            cu_module_unload(nm);
                                        }
                                    }
                                }
                            }
                        }
                        nvrtc_destroy(&mut np);
                    }
                }
            }

            let load_fn = |name: &[u8]| -> Result<*mut c_void> {
                let mut f: *mut c_void = std::ptr::null_mut();
                let fst = cu_module_get_fn(&mut f, module, name.as_ptr() as *const c_char);
                ensure!(fst == 0 && !f.is_null(), "cuModuleGetFunction failed ({fst}) for {:?}", CStr::from_bytes_with_nul(name));
                Ok(f)
            };

            let (
                fn_mega_q4_0_m1,
                fn_mega_q4_0_m1to4,
                fn_mega_q8_m1,
                fn_mega_q8_m1to4,
                mega_ctas_q4_0_m1,
                mega_ctas_q4_0_m1to4,
                mega_ctas_q8_m1,
                mega_ctas_q8_m1to4,
            ) = if enable_mega {
                let f1 = load_fn(b"quartz_decode_megakernel_q4_0_m1\0")?;
                let f2 = load_fn(b"quartz_decode_megakernel_q4_0_m1to4\0")?;
                let f3 = load_fn(b"quartz_decode_megakernel_q8_m1\0")?;
                let f4 = load_fn(b"quartz_decode_megakernel_q8_m1to4\0")?;
                let max_bpsm: i32 = std::env::var("QUARTZ_MEGA_BPSM")
                    .ok()
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(2)
                    .clamp(1, 4);
                let calc_ctas = |f: *mut c_void| -> u32 {
                    let mut mb = 0i32;
                    if num_sms > 0 {
                        if let Some(occ) = cu_occ_max_blocks {
                            let _ = occ(&mut mb, f, 256, 0);
                        }
                    }
                    if mb > 0 && num_sms > 0 {
                        (num_sms * mb.min(max_bpsm)) as u32
                    } else {
                        0
                    }
                };
                let c1 = calc_ctas(f1);
                let c2 = calc_ctas(f2);
                let c3 = calc_ctas(f3);
                let c4 = calc_ctas(f4);
                if std::env::var("QUARTZ_DEBUG_MEGA").map(|v| v == "1").unwrap_or(false) {
                    eprintln!(
                        "[quartz-mega] sm={sm_major}.{sm_minor} sms={num_sms} coop={} ctas=(q4_m1={c1}, q4_m1to4={c2}, q8_m1={c3}, q8_m1to4={c4})",
                        cu_launch_coop_kernel.is_some()
                    );
                }
                (f1, f2, f3, f4, c1, c2, c3, c4)
            } else {
                (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                )
            };

            Ok(Self {
                _cuda_driver: cuda_driver,
                module,
                nvfp4_module,
                cu_module_unload,
                cu_launch_kernel,
                cu_stream_create,
                cu_stream_destroy,
                cu_stream_sync,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_memcpy_dtod_async,
                cu_stream_begin_capture,
                cu_stream_end_capture,
                cu_graph_instantiate,
                cu_graph_launch,
                cu_graph_destroy,
                cu_graph_exec_destroy,
                cu_graph_upload,
                cu_mem_host_alloc,
                cu_mem_free_host,
                cu_event_create,
                cu_event_destroy,
                cu_event_record,
                cu_event_sync,
                cu_launch_coop_kernel,
                fn_f32_to_f16: load_fn(b"f32_to_f16_kernel\0")?,
                fn_rms_norm: load_fn(b"rms_norm_f32_kernel\0")?,
                fn_apply_rope: load_fn(b"apply_rope_1d_kernel\0")?,
                fn_causal_attn: load_fn(b"causal_gqa_attn_f32_kernel\0")?,
                fn_residual_add: load_fn(b"residual_add_f32_kernel\0")?,
                fn_geglu_tanh: load_fn(b"geglu_tanh_inplace_kernel\0")?,
                fn_ple_init_combine: load_fn(b"ple_init_combine_kernel\0")?,
                fn_ple_gate_mul: load_fn(b"ple_gate_mul_inplace_kernel\0")?,
                fn_scale_inplace: load_fn(b"scale_inplace_f32_kernel\0")?,
                fn_clip_inplace: load_fn(b"clip_inplace_f32_kernel\0")?,
                fn_clip_copy: load_fn(b"clip_copy_f32_kernel\0")?,
                fn_silu_inplace: load_fn(b"silu_inplace_f32_kernel\0")?,
                fn_residual_add_scaled: load_fn(b"residual_add_scaled_f32_kernel\0")?,
                fn_vision_2d_rope: load_fn(b"vision_2d_rope_f32_kernel\0")?,
                fn_bidir_mha: load_fn(b"bidir_mha_f32_kernel\0")?,
                fn_bidir_mha_flash_hd64: load_fn(b"bidir_mha_flash_hd64_f32_kernel\0")?,
                fn_bidir_mha_flash_hd64_fp16tc: load_fn(b"bidir_mha_flash_hd64_fp16tc_kernel\0")?,
                fn_causal_attn_flash_fp16tc: load_fn(b"causal_gqa_flash_prefill_fp16tc_kernel\0")?,
                fn_dequant_q8_to_f16: load_fn(b"dequant_q8_to_f16_kernel\0")?,
                fn_dequant_q4_0_to_f16: load_fn(b"dequant_q4_0_split_to_f16_kernel\0")?,
                fn_dequant_nvfp4_to_f16: load_fn(b"dequant_nvfp4_split_to_f16_kernel\0")?,
                fn_lora_q8_down_f16: load_fn(b"lora_q8_down_f16_kernel\0")?,
                fn_lora_up_add_f16: load_fn(b"lora_up_add_f16_kernel\0")?,
                fn_logits_top32_stats: load_fn(b"logits_top32_stats_f32_kernel\0")?,
                fn_vision_scale_pixels: load_fn(b"vision_scale_pixels_f32_kernel\0")?,
                fn_vision_add_pos_embed: load_fn(b"vision_add_pos_embed_f32_kernel\0")?,
                fn_vision_pool_standardize: load_fn(b"vision_pool_standardize_f32_kernel\0")?,
                fn_audio_chunked_rel_attn: load_fn(b"audio_chunked_rel_attn_f32_kernel\0")?,
                fn_audio_glu_dwconv1d: load_fn(b"audio_glu_dwconv1d_f32_kernel\0")?,
                fn_causal_attn_packed: load_fn(b"causal_gqa_attn_packed_f32_kernel\0")?,
                fn_quartz_lazy_prope_25: load_fn(b"quartz_lazy_prope_25_f32_kernel\0")?,
                fn_quartz_score_compressed_384: load_fn(b"quartz_score_compressed_384_f16_kernel\0")?,
                fn_quartz_block_sparse_hd512: load_fn(b"quartz_block_sparse_attn_hd512_kernel\0")?,
                fn_quartz_softcap_tanh: load_fn(b"quartz_softcap_tanh_f32_kernel\0")?,
                fn_quartz_argmax_rows: load_fn(b"quartz_argmax_rows_f32_kernel\0")?,
                fn_quartz_loop_gate_blend: load_fn(b"quartz_loop_gate_blend_f32_kernel\0")?,
                fn_quartz_extract_unrot: load_fn(b"quartz_extract_unrot_prope_f32_kernel\0")?,
                fn_quartz_gemv_q8_m1to4: load_fn(b"quartz_gemv_q8_m1to4_f32_kernel\0")?,
                fn_quartz_gemv_q4_0_m1to4: load_fn(b"quartz_gemv_q4_0_m1to4_f32_kernel\0")?,
                fn_quant_f32_to_q8_1: load_fn(b"quartz_quant_f32_to_q8_1_kernel\0")?,
                fn_rms_norm_quant_q8_1: load_fn(b"quartz_rms_norm_quant_q8_1_kernel\0")?,
                fn_post_norm_res_pre_norm_quant_q8_1: load_fn(b"quartz_post_norm_res_pre_norm_quant_q8_1_kernel\0")?,
                fn_post_ple_norm_res_scale: load_fn(b"quartz_post_ple_norm_res_scale_kernel\0")?,
                fn_ple_gate_mul_quant_q8_1: load_fn(b"quartz_ple_gate_mul_quant_q8_1_kernel\0")?,
                fn_ple_init_scale_norm_combine: load_fn(b"quartz_ple_init_scale_norm_combine_kernel\0")?,
                fn_gather_i8_rows_f32: load_fn(b"quartz_gather_i8_rows_f32_kernel\0")?,
                fn_copy_row_dyn_f32: load_fn(b"quartz_copy_row_dyn_f32_kernel\0")?,
                fn_qk_norm_rope_kv_write_dyn: load_fn(b"quartz_qk_norm_rope_kv_write_dyn_kernel\0")?,
                fn_causal_gqa_attn_dyn_quant_q8_1: load_fn(b"quartz_causal_gqa_attn_dyn_quant_q8_1_kernel\0")?,
                fn_gemv_q4_0_dp4a_m1: load_fn(b"quartz_gemv_q4_0_dp4a_m1_kernel\0")?,
                fn_gemv_q4_0_dp4a_m1to4: load_fn(b"quartz_gemv_q4_0_dp4a_m1to4_kernel\0")?,
                fn_gemv_q4_0_dp4a_dual_geglu: load_fn(b"quartz_gemv_q4_0_dp4a_dual_geglu_m1to4_kernel\0")?,
                fn_gemv_q4_0_dp4a_qkv: load_fn(b"quartz_gemv_q4_0_dp4a_qkv_m1to4_kernel\0")?,
                fn_gemv_q8_dp4a_m1: load_fn(b"quartz_gemv_q8_dp4a_m1_kernel\0")?,
                fn_gemv_q8_dp4a_m1to4: load_fn(b"quartz_gemv_q8_dp4a_m1to4_kernel\0")?,
                fn_gemv_q8_dp4a_dual_geglu: load_fn(b"quartz_gemv_q8_dp4a_dual_geglu_m1to4_kernel\0")?,
                fn_gemv_q8_dp4a_qkv: load_fn(b"quartz_gemv_q8_dp4a_qkv_m1to4_kernel\0")?,
                fn_argmax_stage1: load_fn(b"quartz_argmax_stage1_f32_kernel\0")?,
                fn_argmax_stage2: load_fn(b"quartz_argmax_stage2_f32_kernel\0")?,
                fn_mtp_cat_norm_quant_q8_1: load_fn(b"quartz_mtp_cat_norm_quant_q8_1_kernel\0")?,
                fn_gemv_f16_m1to4: load_fn(b"quartz_gemv_f16_m1to4_kernel\0")?,
                fn_gemv_q4_0_dp4a_dual_geglu_quant_m1: load_fn(b"quartz_gemv_q4_0_dp4a_dual_geglu_quant_m1_kernel\0")?,
                fn_gemv_q4_0_dp4a_dual_geglu_quant_m1to4: load_fn(b"quartz_gemv_q4_0_dp4a_dual_geglu_quant_m1to4_kernel\0")?,
                fn_gemv_q8_dp4a_dual_geglu_quant_m1: load_fn(b"quartz_gemv_q8_dp4a_dual_geglu_quant_m1_kernel\0")?,
                fn_gemv_q8_dp4a_dual_geglu_quant_m1to4: load_fn(b"quartz_gemv_q8_dp4a_dual_geglu_quant_m1to4_kernel\0")?,
                fn_ple_gate_dp4a_mul_quant_q4_0: load_fn(b"quartz_ple_gate_dp4a_mul_quant_q4_0_kernel\0")?,
                fn_ple_gate_dp4a_mul_quant_q8: load_fn(b"quartz_ple_gate_dp4a_mul_quant_q8_kernel\0")?,
                fn_post_ple_res_scale_next_norm_quant: load_fn(b"quartz_post_ple_res_scale_next_norm_quant_kernel\0")?,
                fn_causal_gqa_fused_qkv_norm_rope_quant: load_fn(b"quartz_causal_gqa_fused_qkv_norm_rope_quant_kernel\0")?,
                fn_argmax_stage2_auto_inc: load_fn(b"quartz_argmax_stage2_auto_inc_kernel\0")?,
                fn_gemv_q4_0_dp4a_rowcta: load_fn(b"quartz_gemv_q4_0_dp4a_rowcta_m1to4_kernel\0")?,
                fn_gemv_q8_dp4a_rowcta: load_fn(b"quartz_gemv_q8_dp4a_rowcta_m1to4_kernel\0")?,
                fn_gemv_q4_0_dp4a_rowcta_m1: load_fn(b"quartz_gemv_q4_0_dp4a_rowcta_m1_kernel\0")?,
                fn_gemv_q8_dp4a_rowcta_m1: load_fn(b"quartz_gemv_q8_dp4a_rowcta_m1_kernel\0")?,
                fn_gemv_q4_0_dp4a_qkv_m1: load_fn(b"quartz_gemv_q4_0_dp4a_qkv_m1_kernel\0")?,
                fn_gemv_q8_dp4a_qkv_m1: load_fn(b"quartz_gemv_q8_dp4a_qkv_m1_kernel\0")?,
                fn_argmax_stage2_shortlist: load_fn(b"quartz_argmax_stage2_shortlist_kernel\0")?,
                fn_lm_head_argmax_q4_0_dp4a: load_fn(b"quartz_lm_head_argmax_q4_0_dp4a_kernel\0")?,
                fn_lm_head_argmax_q8_dp4a: load_fn(b"quartz_lm_head_argmax_q8_dp4a_kernel\0")?,
                fn_mtp_gpu_verify: load_fn(b"quartz_mtp_gpu_verify_kernel\0")?,
                fn_gemv_q4_0_dp4a_m5to8: load_fn(b"quartz_gemv_q4_0_dp4a_m5to8_kernel\0")?,
                fn_gemv_q8_dp4a_m5to8: load_fn(b"quartz_gemv_q8_dp4a_m5to8_kernel\0")?,
                fn_gemv_q4_0_dp4a_rowcta_m5to8: load_fn(b"quartz_gemv_q4_0_dp4a_rowcta_m5to8_kernel\0")?,
                fn_gemv_q8_dp4a_rowcta_m5to8: load_fn(b"quartz_gemv_q8_dp4a_rowcta_m5to8_kernel\0")?,
                fn_dual_geglu_q4_0_dp4a_quant_m5to8: load_fn(b"quartz_dual_geglu_q4_0_dp4a_quant_m5to8_kernel\0")?,
                fn_dual_geglu_q8_dp4a_quant_m5to8: load_fn(b"quartz_dual_geglu_q8_dp4a_quant_m5to8_kernel\0")?,
                fn_gemv_q4_0_dp4a_qkv_m5to8: load_fn(b"quartz_gemv_q4_0_dp4a_qkv_m5to8_kernel\0")?,
                fn_gemv_q8_dp4a_qkv_m5to8: load_fn(b"quartz_gemv_q8_dp4a_qkv_m5to8_kernel\0")?,
                fn_ple_gate_dp4a_mul_quant_q4_0_m5to8: load_fn(b"quartz_ple_gate_dp4a_mul_quant_q4_0_m5to8_kernel\0")?,
                fn_ple_gate_dp4a_mul_quant_q8_m5to8: load_fn(b"quartz_ple_gate_dp4a_mul_quant_q8_m5to8_kernel\0")?,
                fn_lm_head_argmax_q4_0_dp4a_m5to8: load_fn(b"quartz_lm_head_argmax_q4_0_dp4a_m5to8_kernel\0")?,
                fn_lm_head_argmax_q8_dp4a_m5to8: load_fn(b"quartz_lm_head_argmax_q8_dp4a_m5to8_kernel\0")?,
                fn_eagle3_fuse_taps_quant: load_fn(b"quartz_eagle3_fuse_taps_quant_kernel\0")?,
                fn_eagle3_kv_write_dyn: load_fn(b"quartz_eagle3_kv_write_dyn_kernel\0")?,
                fn_eagle3_attn_quant_dyn: load_fn(b"quartz_eagle3_attn_quant_dyn_kernel\0")?,
                fn_eagle3_cat_norm_quant_edges: load_fn(b"quartz_eagle3_cat_norm_quant_edges_kernel\0")?,
                fn_lm_head_top2_q4_0_dp4a: load_fn(b"quartz_lm_head_top2_q4_0_dp4a_kernel\0")?,
                fn_lm_head_top2_q8_dp4a: load_fn(b"quartz_lm_head_top2_q8_dp4a_kernel\0")?,
                fn_top2_stage2_shortlist: load_fn(b"quartz_top2_stage2_shortlist_kernel\0")?,
                fn_tree8_qk_norm_rope_kv_write: load_fn(b"quartz_tree8_qk_norm_rope_kv_write_kernel\0")?,
                fn_tree8_gqa_attn_dyn_quant: load_fn(b"quartz_tree8_gqa_attn_dyn_quant_kernel\0")?,
                fn_tree8_gpu_verify: load_fn(b"quartz_tree8_gpu_verify_kernel\0")?,
                fn_tree8_kv_compact: load_fn(b"quartz_tree8_kv_compact_kernel\0")?,
                fn_gemv_q3_0_dp4a_rowcta_m1to4: load_fn(b"quartz_gemv_q3_0_dp4a_rowcta_m1to4_kernel\0")?,
                fn_gemv_q3_0_dp4a_rowcta_m5to8: load_fn(b"quartz_gemv_q3_0_dp4a_rowcta_m5to8_kernel\0")?,
                fn_dual_geglu_q3_0_dp4a_quant_m1to4: load_fn(b"quartz_dual_geglu_q3_0_dp4a_quant_m1to4_kernel\0")?,
                fn_dual_geglu_q3_0_dp4a_quant_m5to8: load_fn(b"quartz_dual_geglu_q3_0_dp4a_quant_m5to8_kernel\0")?,
                fn_quant_f32_to_nvfp4,
                fn_quant_q8_to_nvfp4,
                fn_gemm_nvfp4_tc_m1to8,
                fn_gemm_nvfp4_tc_splitk_m1to8,
                fn_zero_f32_nvfp4,
                fn_gemm_nvfp4_tc_qkv,
                fn_gemm_nvfp4_tc_dual_geglu_nvfp4,
                fn_gemv_nvfp4_w16_m1to3,
                fn_gemv_nvfp4_w16_m4to8,
                fn_gemv_nvfp4_w32_m1to3,
                fn_gemv_nvfp4_w32_m4to8,
                fn_gemv_nvfp4_qkv_m1to3,
                fn_gemv_nvfp4_qkv_m4to8,
                fn_dual_geglu_nvfp4_m1to3,
                fn_dual_geglu_nvfp4_m4to8,
                fn_mega_q4_0_m1,
                fn_mega_q4_0_m1to4,
                fn_mega_q8_m1,
                fn_mega_q8_m1to4,
                mega_ctas_q4_0_m1,
                mega_ctas_q4_0_m1to4,
                mega_ctas_q8_m1,
                mega_ctas_q8_m1to4,
            })
        }
    }
}

struct CudaInner {
    _cudart: Library,
    _cublas: Library,
    handle: *mut c_void,
    cuda_malloc: CudaMallocFn,
    cuda_free: CudaFreeFn,
    cuda_memcpy: CudaMemcpyFn,
    cuda_set_device: CudaSetDeviceFn,
    cuda_device_sync: CudaDeviceSyncFn,
    cublas_destroy: CublasDestroyFn,
    cublas_sgemm: CublasSgemmFn,
    cublas_gemm_ex: Option<CublasGemmExFn>,
    cublas_set_stream: Option<CublasSetStreamFn>,
    nvrtc: Option<NvrtcKernels>,
    /// Resident VRAM cache for FP16 weights (half VRAM + unlocks RTX Tensor Cores!)
    weight_cache_f16: HashMap<(usize, usize), *mut c_void>,
    /// Resident VRAM cache for FP32 weights/norms
    weight_cache_f32: HashMap<(usize, usize), *mut c_void>,
    /// Resident VRAM cache for raw quantized bytes (INT8 / Q4_0 direct Warp-GEMV!)
    weight_cache_raw: HashMap<(usize, usize), *mut c_void>,
    d_a: *mut c_void,
    cap_a: usize,
    d_b_scratch: *mut c_void,
    cap_b_scratch: usize,
    d_c: *mut c_void,
    cap_c: usize,
    d_arena: *mut c_void,
    cap_arena: usize,
    host_a_f16: Vec<u16>,
    use_fast_16f: bool,
}

unsafe impl Send for CudaInner {}

impl Drop for CudaInner {
    fn drop(&mut self) {
        unsafe {
            for (_, ptr) in self.weight_cache_f16.drain() {
                (self.cuda_free)(ptr);
            }
            for (_, ptr) in self.weight_cache_f32.drain() {
                (self.cuda_free)(ptr);
            }
            for (_, ptr) in self.weight_cache_raw.drain() {
                (self.cuda_free)(ptr);
            }
            if !self.d_a.is_null() {
                (self.cuda_free)(self.d_a);
            }
            if !self.d_b_scratch.is_null() {
                (self.cuda_free)(self.d_b_scratch);
            }
            if !self.d_c.is_null() {
                (self.cuda_free)(self.d_c);
            }
            if !self.d_arena.is_null() {
                (self.cuda_free)(self.d_arena);
            }
            self.nvrtc = None;
            (self.cublas_destroy)(self.handle);
        }
    }
}

impl CudaInner {
    unsafe fn ensure_a(&mut self, sz_a: usize) -> Result<()> {
        if sz_a > self.cap_a {
            if !self.d_a.is_null() {
                unsafe { (self.cuda_free)(self.d_a) };
            }
            let mut p = std::ptr::null_mut();
            ensure!(unsafe { (self.cuda_malloc)(&mut p, sz_a) } == 0, "cudaMalloc d_a failed");
            self.d_a = p;
            self.cap_a = sz_a;
        }
        Ok(())
    }

    unsafe fn ensure_b_scratch(&mut self, sz_b: usize) -> Result<*mut c_void> {
        if sz_b > self.cap_b_scratch {
            if !self.d_b_scratch.is_null() {
                unsafe { (self.cuda_free)(self.d_b_scratch) };
            }
            let mut p = std::ptr::null_mut();
            ensure!(unsafe { (self.cuda_malloc)(&mut p, sz_b) } == 0, "cudaMalloc d_b_scratch failed");
            self.d_b_scratch = p;
            self.cap_b_scratch = sz_b;
        }
        Ok(self.d_b_scratch)
    }

    unsafe fn ensure_scratch(&mut self, sz_a: usize, sz_c: usize) -> Result<()> {
        unsafe { self.ensure_a(sz_a)? };
        if sz_c > self.cap_c {
            if !self.d_c.is_null() {
                unsafe { (self.cuda_free)(self.d_c) };
            }
            let mut p = std::ptr::null_mut();
            ensure!(unsafe { (self.cuda_malloc)(&mut p, sz_c) } == 0, "cudaMalloc d_c failed");
            self.d_c = p;
            self.cap_c = sz_c;
        }
        Ok(())
    }

    unsafe fn get_or_upload_weight_f16(
        &mut self,
        key: (usize, usize),
        sz_b: usize,
        make_b_f16: impl FnOnce() -> Vec<u16>,
        b_f16_direct: Option<&[u16]>,
    ) -> Result<*mut c_void> {
        if let Some(&ptr) = self.weight_cache_f16.get(&key) {
            return Ok(ptr);
        }
        let mut p = std::ptr::null_mut();
        ensure!(unsafe { (self.cuda_malloc)(&mut p, sz_b) } == 0, "cudaMalloc cached FP16 B failed");
        if let Some(direct) = b_f16_direct {
            unsafe {
                (self.cuda_memcpy)(p, direct.as_ptr() as *const c_void, sz_b, CUDA_MEMCPY_HOST_TO_DEVICE);
            }
        } else {
            let host_b = make_b_f16();
            unsafe {
                (self.cuda_memcpy)(p, host_b.as_ptr() as *const c_void, sz_b, CUDA_MEMCPY_HOST_TO_DEVICE);
            }
        }
        self.weight_cache_f16.insert(key, p);
        Ok(p)
    }

    unsafe fn call_cublas_gemm_f16_to_f32(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a_f16: *const c_void,
        d_b_f16: *const c_void,
        d_c_f32: *mut c_void,
    ) -> Result<()> {
        unsafe { self.call_cublas_gemm_f16_to_f32_axpby(m, n, k, d_a_f16, d_b_f16, d_c_f32, 1.0, 0.0) }
    }

    unsafe fn call_cublas_gemm_f16_to_f32_axpby(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a_f16: *const c_void,
        d_b_f16: *const c_void,
        d_c_f32: *mut c_void,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let gemm_ex = self
            .cublas_gemm_ex
            .ok_or_else(|| anyhow!("cublasGemmEx unavailable"))?;
        let compute = if self.use_fast_16f {
            CUBLAS_COMPUTE_32F_FAST_16F
        } else {
            CUBLAS_COMPUTE_32F
        };
        unsafe {
            let mut st = gemm_ex(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                d_b_f16,
                CUDA_R_16F,
                k as i32,
                d_a_f16,
                CUDA_R_16F,
                k as i32,
                &beta as *const f32 as *const c_void,
                d_c_f32,
                CUDA_R_32F,
                n as i32,
                compute,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            );
            if st != 0 && self.use_fast_16f {
                self.use_fast_16f = false;
                st = gemm_ex(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    d_b_f16,
                    CUDA_R_16F,
                    k as i32,
                    d_a_f16,
                    CUDA_R_16F,
                    k as i32,
                    &beta as *const f32 as *const c_void,
                    d_c_f32,
                    CUDA_R_32F,
                    n as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
            }
            ensure!(st == 0, "cublasGemmEx failed with status {st}");
        }
        Ok(())
    }

    unsafe fn run_cached_f16_tensor_gemm(
        &mut self,
        key: (usize, usize),
        m: usize,
        n: usize,
        k: usize,
        a_f32: &[f32],
        make_b_f16: impl FnOnce() -> Vec<u16>,
        b_f16_direct: Option<&[u16]>,
        c: &mut [f32],
    ) -> Result<()> {
        let sz_a = m * k * 2;
        let sz_b = n * k * 2;
        let sz_c = m * n * 4;
        unsafe { self.ensure_scratch(sz_a, sz_c)? };
        let d_b = unsafe { self.get_or_upload_weight_f16(key, sz_b, make_b_f16, b_f16_direct)? };

        if self.host_a_f16.len() < m * k {
            self.host_a_f16.resize(m * k, 0);
        }
        f32_slice_to_f16_bits(&a_f32[..m * k], &mut self.host_a_f16[..m * k]);

        unsafe {
            (self.cuda_memcpy)(
                self.d_a,
                self.host_a_f16.as_ptr() as *const c_void,
                sz_a,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            );
            self.call_cublas_gemm_f16_to_f32(m, n, k, self.d_a, d_b, self.d_c)?;
            (self.cuda_memcpy)(c.as_mut_ptr() as *mut c_void, self.d_c, sz_c, CUDA_MEMCPY_DEVICE_TO_HOST);
        }
        Ok(())
    }

    unsafe fn run_cached_sgemm(
        &mut self,
        cache_key: Option<(usize, usize)>,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> Result<()> {
        let sz_a = m * k * 4;
        let sz_b = n * k * 4;
        let sz_c = m * n * 4;
        unsafe { self.ensure_scratch(sz_a, sz_c)? };

        let mut temp_b: *mut c_void = std::ptr::null_mut();
        let d_b = if let Some(key) = cache_key {
            if let Some(&ptr) = self.weight_cache_f32.get(&key) {
                ptr
            } else {
                let mut p = std::ptr::null_mut();
                ensure!(unsafe { (self.cuda_malloc)(&mut p, sz_b) } == 0, "cudaMalloc cached FP32 B failed");
                unsafe {
                    (self.cuda_memcpy)(p, b.as_ptr() as *const c_void, sz_b, CUDA_MEMCPY_HOST_TO_DEVICE);
                }
                self.weight_cache_f32.insert(key, p);
                p
            }
        } else {
            ensure!(unsafe { (self.cuda_malloc)(&mut temp_b, sz_b) } == 0, "cudaMalloc temp B failed");
            unsafe {
                (self.cuda_memcpy)(temp_b, b.as_ptr() as *const c_void, sz_b, CUDA_MEMCPY_HOST_TO_DEVICE);
            }
            temp_b
        };

        unsafe {
            (self.cuda_memcpy)(self.d_a, a.as_ptr() as *const c_void, sz_a, CUDA_MEMCPY_HOST_TO_DEVICE);
            let alpha = 1.0f32;
            let beta = 0.0f32;
            let st = (self.cublas_sgemm)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b as *const f32,
                k as i32,
                self.d_a as *const f32,
                k as i32,
                &beta,
                self.d_c as *mut f32,
                n as i32,
            );
            (self.cuda_memcpy)(c.as_mut_ptr() as *mut c_void, self.d_c, sz_c, CUDA_MEMCPY_DEVICE_TO_HOST);
            if !temp_b.is_null() {
                (self.cuda_free)(temp_b);
            }
            ensure!(st == 0, "cublasSgemm_v2 failed with status {st}");
        }
        Ok(())
    }
}

/// Exclusive GPU-resident session holding the CUDA device lock for zero-roundtrip multi-layer execution.
pub struct CudaSession<'a> {
    guard: MutexGuard<'a, CudaInner>,
    stream: *mut c_void,
}

impl<'a> Drop for CudaSession<'a> {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            if let Some(set_st) = self.guard.cublas_set_stream {
                unsafe {
                    set_st(self.guard.handle, std::ptr::null_mut());
                }
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

impl<'a> CudaSession<'a> {
    /// Returns true if the CUDA Driver supports CUDA Graphs (`cuStreamBeginCapture_v2` / `cuGraphLaunch`).
    pub fn supports_graphs(&self) -> bool {
        if let Some(nv) = self.guard.nvrtc.as_ref() {
            nv.cu_stream_begin_capture.is_some()
                && nv.cu_stream_end_capture.is_some()
                && nv.cu_graph_instantiate.is_some()
                && nv.cu_graph_launch.is_some()
                && nv.cu_graph_destroy.is_some()
                && nv.cu_graph_exec_destroy.is_some()
        } else {
            false
        }
    }

    pub fn create_stream(&mut self) -> Result<*mut c_void> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut st_ptr: *mut c_void = std::ptr::null_mut();
        // CU_STREAM_NON_BLOCKING = 1
        let st = unsafe { (nv.cu_stream_create)(&mut st_ptr, 1) };
        ensure!(st == 0 && !st_ptr.is_null(), "cuStreamCreate failed: {st}");
        Ok(st_ptr)
    }

    pub fn destroy_stream(&mut self, stream: *mut c_void) {
        if !stream.is_null() {
            if self.stream == stream {
                let _ = self.set_stream(std::ptr::null_mut());
            }
            if let Some(nv) = self.guard.nvrtc.as_ref() {
                unsafe {
                    (nv.cu_stream_destroy)(stream);
                }
            }
        }
    }

    pub fn set_stream(&mut self, stream: *mut c_void) -> Result<()> {
        self.stream = stream;
        if let Some(set_st) = self.guard.cublas_set_stream {
            let st = unsafe { set_st(self.guard.handle, stream) };
            ensure!(st == 0, "cublasSetStream_v2 failed: {st}");
        }
        Ok(())
    }

    /// Snapshot current reusable FP16 activation/weight scratch pointers so CUDA Graphs can
    /// auto-invalidate and re-capture if a later larger call reallocates either scratch buffer.
    pub fn scratch_ptrs(&self) -> (usize, usize) {
        (self.guard.d_a as usize, self.guard.d_b_scratch as usize)
    }

    pub fn stream_sync(&mut self, stream: *mut c_void) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let st = unsafe { (nv.cu_stream_sync)(stream) };
        ensure!(st == 0, "cuStreamSynchronize failed: {st}");
        Ok(())
    }

    pub fn copy_h2d_async_i32(&mut self, dst: *mut c_void, src: &[i32], stream: *mut c_void) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let st = unsafe {
            (nv.cu_memcpy_htod_async)(dst as u64, src.as_ptr() as *const c_void, src.len() * 4, stream)
        };
        ensure!(st == 0, "cuMemcpyHtoDAsync_v2 failed: {st}");
        Ok(())
    }

    pub fn copy_d2h_async_i32(&mut self, dst: &mut [i32], src: *const c_void, stream: *mut c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let st = unsafe {
            (nv.cu_memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src as u64, dst.len() * 4, stream)
        };
        ensure!(st == 0, "cuMemcpyDtoHAsync_v2 failed: {st}");
        Ok(())
    }

    pub fn copy_d2h_async_f32(&mut self, dst: &mut [f32], src: *const c_void, stream: *mut c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let st = unsafe {
            (nv.cu_memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src as u64, dst.len() * 4, stream)
        };
        ensure!(st == 0, "cuMemcpyDtoHAsync_v2 failed: {st}");
        Ok(())
    }

    pub fn copy_d2d_async_f32(
        &mut self,
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let st = unsafe { (nv.cu_memcpy_dtod_async)(dst as u64, src as u64, len * 4, stream) };
        ensure!(st == 0, "cuMemcpyDtoDAsync_v2 failed: {st}");
        Ok(())
    }

    pub fn begin_capture(&mut self, stream: *mut c_void) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = nv
            .cu_stream_begin_capture
            .ok_or_else(|| anyhow!("cuStreamBeginCapture_v2 unavailable"))?;
        // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
        let st = unsafe { f(stream, 1) };
        ensure!(st == 0, "cuStreamBeginCapture_v2 failed: {st}");
        Ok(())
    }

    pub fn end_capture_and_instantiate(&mut self, stream: *mut c_void) -> Result<*mut c_void> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f_end = nv
            .cu_stream_end_capture
            .ok_or_else(|| anyhow!("cuStreamEndCapture unavailable"))?;
        let f_inst = nv
            .cu_graph_instantiate
            .ok_or_else(|| anyhow!("cuGraphInstantiateWithFlags unavailable"))?;
        let f_dest = nv
            .cu_graph_destroy
            .ok_or_else(|| anyhow!("cuGraphDestroy unavailable"))?;
        let mut graph: *mut c_void = std::ptr::null_mut();
        let st = unsafe { f_end(stream, &mut graph) };
        ensure!(st == 0 && !graph.is_null(), "cuStreamEndCapture failed: {st}");
        let mut exec: *mut c_void = std::ptr::null_mut();
        let ist = unsafe { f_inst(&mut exec, graph, 0) };
        unsafe { f_dest(graph) };
        ensure!(ist == 0 && !exec.is_null(), "cuGraphInstantiateWithFlags failed: {ist}");
        if let Some(f_up) = nv.cu_graph_upload {
            let _ = unsafe { f_up(exec, stream) };
        }
        Ok(exec)
    }

    pub fn alloc_pinned_i32(&mut self, len: usize) -> Result<*mut i32> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        if let Some(f) = nv.cu_mem_host_alloc {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let st = unsafe { f(&mut ptr, len.max(1) * 4, 0) };
            if st == 0 && !ptr.is_null() {
                return Ok(ptr as *mut i32);
            }
        }
        Ok(std::ptr::null_mut())
    }

    pub fn free_pinned_i32(&mut self, ptr: *mut i32) {
        if !ptr.is_null() {
            if let Some(nv) = self.guard.nvrtc.as_ref() {
                if let Some(f) = nv.cu_mem_free_host {
                    unsafe {
                        f(ptr as *mut c_void);
                    }
                }
            }
        }
    }

    pub fn create_event(&mut self) -> Result<*mut c_void> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = nv.cu_event_create.ok_or_else(|| anyhow!("cuEventCreate unavailable"))?;
        let mut ev: *mut c_void = std::ptr::null_mut();
        // CU_EVENT_DISABLE_TIMING = 2
        let st = unsafe { f(&mut ev, 2) };
        ensure!(st == 0 && !ev.is_null(), "cuEventCreate failed: {st}");
        Ok(ev)
    }

    pub fn destroy_event(&mut self, ev: *mut c_void) {
        if !ev.is_null() {
            if let Some(nv) = self.guard.nvrtc.as_ref() {
                if let Some(f) = nv.cu_event_destroy {
                    unsafe {
                        f(ev);
                    }
                }
            }
        }
    }

    pub fn record_event(&mut self, ev: *mut c_void, stream: *mut c_void) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = nv.cu_event_record.ok_or_else(|| anyhow!("cuEventRecord unavailable"))?;
        let st = unsafe { f(ev, stream) };
        ensure!(st == 0, "cuEventRecord failed: {st}");
        Ok(())
    }

    pub fn sync_event(&mut self, ev: *mut c_void) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = nv.cu_event_sync.ok_or_else(|| anyhow!("cuEventSynchronize unavailable"))?;
        let st = unsafe { f(ev) };
        ensure!(st == 0, "cuEventSynchronize failed: {st}");
        Ok(())
    }

    pub fn launch_graph(&mut self, graph_exec: *mut c_void, stream: *mut c_void) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = nv
            .cu_graph_launch
            .ok_or_else(|| anyhow!("cuGraphLaunch unavailable"))?;
        let st = unsafe { f(graph_exec, stream) };
        ensure!(st == 0, "cuGraphLaunch failed: {st}");
        Ok(())
    }

    pub fn destroy_graph_exec(&mut self, graph_exec: *mut c_void) {
        if !graph_exec.is_null() {
            if let Some(nv) = self.guard.nvrtc.as_ref() {
                if let Some(f) = nv.cu_graph_exec_destroy {
                    unsafe {
                        f(graph_exec);
                    }
                }
            }
        }
    }

    pub fn alloc_f32(&mut self, len: usize) -> Result<*mut c_void> {
        let mut p = std::ptr::null_mut();
        let bytes = len.max(1) * 4;
        ensure!(unsafe { (self.guard.cuda_malloc)(&mut p, bytes) } == 0, "cudaMalloc({bytes}) failed");
        Ok(p)
    }

    /// Ensure the persistent VRAM scratch arena has at least `bytes` capacity (0 `cudaMalloc`/`cudaFree` per `/v1/decide`!).
    pub fn ensure_scratch_arena(&mut self, bytes: usize) -> Result<*mut c_void> {
        let need = bytes.max(256);
        if need > self.guard.cap_arena {
            if !self.guard.d_arena.is_null() {
                unsafe { (self.guard.cuda_free)(self.guard.d_arena) };
                self.guard.d_arena = std::ptr::null_mut();
                self.guard.cap_arena = 0;
            }
            let alloc_sz = (need + need / 4).next_multiple_of(4096);
            let mut p = std::ptr::null_mut();
            ensure!(
                unsafe { (self.guard.cuda_malloc)(&mut p, alloc_sz) } == 0 && !p.is_null(),
                "cudaMalloc scratch arena ({alloc_sz}) failed"
            );
            self.guard.d_arena = p;
            self.guard.cap_arena = alloc_sz;
        }
        Ok(self.guard.d_arena)
    }

    pub fn free(&mut self, ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe { (self.guard.cuda_free)(ptr) };
        }
    }

    pub fn copy_h2d_f32(&mut self, dst: *mut c_void, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.guard.cuda_memcpy)(dst, src.as_ptr() as *const c_void, src.len() * 4, CUDA_MEMCPY_HOST_TO_DEVICE)
        };
        ensure!(st == 0, "cudaMemcpy H2D failed: {st}");
        Ok(())
    }

    pub fn copy_d2h_f32(&mut self, dst: &mut [f32], src: *const c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.guard.cuda_memcpy)(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4, CUDA_MEMCPY_DEVICE_TO_HOST)
        };
        ensure!(st == 0, "cudaMemcpy D2H failed: {st}");
        Ok(())
    }

    pub fn copy_d2d_f32(&mut self, dst: *mut c_void, src: *const c_void, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let st = unsafe { (self.guard.cuda_memcpy)(dst, src, len * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE) };
        ensure!(st == 0, "cudaMemcpy D2D failed: {st}");
        Ok(())
    }

    pub fn cached_f32(&mut self, key: (usize, usize), host: &[f32]) -> Result<*mut c_void> {
        if let Some(&ptr) = self.guard.weight_cache_f32.get(&key) {
            return Ok(ptr);
        }
        let p = self.alloc_f32(host.len())?;
        self.copy_h2d_f32(p, host)?;
        self.guard.weight_cache_f32.insert(key, p);
        Ok(p)
    }

    pub fn cached_f32_or_init<F>(&mut self, key: (usize, usize), init: F) -> Result<*mut c_void>
    where
        F: FnOnce() -> Result<Vec<f32>>,
    {
        if let Some(&ptr) = self.guard.weight_cache_f32.get(&key) {
            return Ok(ptr);
        }
        let host = init()?;
        let p = self.alloc_f32(host.len())?;
        self.copy_h2d_f32(p, &host)?;
        self.guard.weight_cache_f32.insert(key, p);
        Ok(p)
    }

    pub fn cached_raw_bytes(&mut self, key: (usize, usize), bytes: &[u8]) -> Result<*mut c_void> {
        if let Some(&ptr) = self.guard.weight_cache_raw.get(&key) {
            return Ok(ptr);
        }
        let p = self.alloc_bytes(bytes.len())?;
        self.copy_h2d_bytes(p, bytes)?;
        self.guard.weight_cache_raw.insert(key, p);
        Ok(p)
    }

    /// Split packed 18-byte Q4_0 blocks into 100% 16-byte-aligned `[N, K/2]` split-nibble bytes
    /// (lo = elem 0..15, hi = elem 16..31 for zero-shuffle `__dp4a`!) + `[N, K/32]` FP16 scales in VRAM!
    pub fn cached_q4_0_split(&mut self, raw: &[u8], n: usize, k: usize) -> Result<(*mut c_void, *mut c_void)> {
        let k_pk = (raw.as_ptr() as usize, 1usize);
        let k_sc = (raw.as_ptr() as usize, 2usize);
        if let (Some(&p_pk), Some(&p_sc)) = (
            self.guard.weight_cache_raw.get(&k_pk),
            self.guard.weight_cache_raw.get(&k_sc),
        ) {
            return Ok((p_pk, p_sc));
        }
        let total_blocks = n * (k / 32);
        let mut packed = vec![0u8; total_blocks * 16];
        let mut scales = vec![0u8; total_blocks * 2];
        let pk_addr = packed.as_mut_ptr() as usize;
        let sc_addr = scales.as_mut_ptr() as usize;
        let chunk = 4096usize;
        let n_chunks = (total_blocks + chunk - 1) / chunk;
        pool::parallel_for(n_chunks, |ci| {
            let b0 = ci * chunk;
            let b1 = (b0 + chunk).min(total_blocks);
            for b in b0..b1 {
                let src = b * 18;
                unsafe {
                    let sc_p = (sc_addr as *mut u8).add(b * 2);
                    *sc_p = raw[src];
                    *sc_p.add(1) = raw[src + 1];
                    let dst_p = (pk_addr as *mut u8).add(b * 16);
                    for j in 0..8 {
                        let b_lo = raw[src + 2 + j];
                        let b_hi = raw[src + 2 + 8 + j];
                        *dst_p.add(2 * j) = (b_lo & 0x0F) | ((b_hi & 0x0F) << 4);
                        *dst_p.add(2 * j + 1) = (b_lo >> 4) | (b_hi & 0xF0);
                    }
                }
            }
        });
        let p_pk = self.alloc_bytes(packed.len())?;
        self.copy_h2d_bytes(p_pk, &packed)?;
        let p_sc = self.alloc_bytes(scales.len())?;
        self.copy_h2d_bytes(p_sc, &scales)?;
        self.guard.weight_cache_raw.insert(k_pk, p_pk);
        self.guard.weight_cache_raw.insert(k_sc, p_sc);
        Ok((p_pk, p_sc))
    }

    /// Split packed 14-byte `Q3_0` blocks (`[2B f16 scale | 8B lo2 | 4B hi1]`) into coalesced planar VRAM buffers:
    ///   `d_lo2`: `[N, K/4]` bytes (`uint2`/blk), `d_hi1`: `[N, K/8]` bytes (`u32`/blk), `d_sc`: `[N, K/32]` f16 scales.
    pub fn cached_q3_0_split(&mut self, raw: &[u8], n: usize, k: usize) -> Result<(*mut c_void, *mut c_void, *mut c_void)> {
        let k_lo = (raw.as_ptr() as usize, 3usize);
        let k_hi = (raw.as_ptr() as usize, 4usize);
        let k_sc = (raw.as_ptr() as usize, 5usize);
        if let (Some(&p_lo), Some(&p_hi), Some(&p_sc)) = (
            self.guard.weight_cache_raw.get(&k_lo),
            self.guard.weight_cache_raw.get(&k_hi),
            self.guard.weight_cache_raw.get(&k_sc),
        ) {
            return Ok((p_lo, p_hi, p_sc));
        }
        let total_blocks = n * (k / 32);
        let mut lo2 = vec![0u8; total_blocks * 8];
        let mut hi1 = vec![0u8; total_blocks * 4];
        let mut scales = vec![0u8; total_blocks * 2];
        let lo_addr = lo2.as_mut_ptr() as usize;
        let hi_addr = hi1.as_mut_ptr() as usize;
        let sc_addr = scales.as_mut_ptr() as usize;
        let chunk = 4096usize;
        let n_chunks = (total_blocks + chunk - 1) / chunk;
        pool::parallel_for(n_chunks, |ci| {
            let b0 = ci * chunk;
            let b1 = (b0 + chunk).min(total_blocks);
            for b in b0..b1 {
                let src = b * 14;
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr().add(src), (sc_addr as *mut u8).add(b * 2), 2);
                    std::ptr::copy_nonoverlapping(raw.as_ptr().add(src + 2), (lo_addr as *mut u8).add(b * 8), 8);
                    std::ptr::copy_nonoverlapping(raw.as_ptr().add(src + 10), (hi_addr as *mut u8).add(b * 4), 4);
                }
            }
        });
        let p_lo = self.alloc_bytes(lo2.len())?;
        self.copy_h2d_bytes(p_lo, &lo2)?;
        let p_hi = self.alloc_bytes(hi1.len())?;
        self.copy_h2d_bytes(p_hi, &hi1)?;
        let p_sc = self.alloc_bytes(scales.len())?;
        self.copy_h2d_bytes(p_sc, &scales)?;
        self.guard.weight_cache_raw.insert(k_lo, p_lo);
        self.guard.weight_cache_raw.insert(k_hi, p_hi);
        self.guard.weight_cache_raw.insert(k_sc, p_sc);
        Ok((p_lo, p_hi, p_sc))
    }

    /// Cache two-level Blackwell NVFP4 (`[N*K/2 E2M1 | N*K/16 UE4M3 | 4B LE f32 alpha]`) directly into planar VRAM.
    pub fn cached_nvfp4_split(&mut self, raw: &[u8], n: usize, k: usize) -> Result<(*mut c_void, *mut c_void, f32)> {
        let fp4_bytes = n * (k / 2);
        let sc_bytes = n * (k / 16);
        ensure!(raw.len() >= fp4_bytes + sc_bytes + 4, "truncated nvfp4 weight buffer");
        let g_off = fp4_bytes + sc_bytes;
        let alpha = f32::from_le_bytes([raw[g_off], raw[g_off + 1], raw[g_off + 2], raw[g_off + 3]]);
        let k_fp4 = (raw.as_ptr() as usize, 6usize);
        let k_sc = (raw.as_ptr() as usize, 7usize);
        // Pre-warm NVFP4 activation scratch slots (slot 0 input, slot 1 fused MLP intermediate, slot 2 deterministic Split-K partials) outside graph capture!
        let _ = self.nvfp4_act_scratch_slot(0, 8, 32768)?;
        let _ = self.nvfp4_act_scratch_slot(1, 8, 32768)?;
        let _ = self.nvfp4_act_f16_scratch_slot(0, 8, 32768)?;
        let _ = self.nvfp4_act_f16_scratch_slot(1, 8, 32768)?;
        let _ = self.nvfp4_splitk_scratch(8, 4096, 4)?;
        if let (Some(&p_fp4), Some(&p_sc)) = (
            self.guard.weight_cache_raw.get(&k_fp4),
            self.guard.weight_cache_raw.get(&k_sc),
        ) {
            return Ok((p_fp4, p_sc, alpha));
        }
        let p_fp4 = self.alloc_bytes(fp4_bytes)?;
        self.copy_h2d_bytes(p_fp4, &raw[..fp4_bytes])?;
        let p_sc = self.alloc_bytes(sc_bytes)?;
        self.copy_h2d_bytes(p_sc, &raw[fp4_bytes..fp4_bytes + sc_bytes])?;
        self.guard.weight_cache_raw.insert(k_fp4, p_fp4);
        self.guard.weight_cache_raw.insert(k_sc, p_sc);
        Ok((p_fp4, p_sc, alpha))
    }

    pub fn cached_weight_f16(
        &mut self,
        key: (usize, usize),
        n: usize,
        k: usize,
        make_b: impl FnOnce() -> Vec<u16>,
        direct: Option<&[u16]>,
    ) -> Result<*mut c_void> {
        unsafe { self.guard.get_or_upload_weight_f16(key, n * k * 2, make_b, direct) }
    }

    /// On-the-fly GPU INT8 -> reusable 55 MB FP16 scratch buffer + cuBLAS FP16 Tensor Core GEMM!
    /// Saves ~8.4 GB of duplicate FP16 weight VRAM AND eliminates ~7.7s CPU cold-start dequant!
    pub fn linear_device_q8_f16tc_scratch(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_x_f32: *const c_void,
        data: &[i8],
        scales: &[f32],
        d_out_f32: *mut c_void,
    ) -> Result<()> {
        let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
        let d_q8 = self.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
        let d_sc = self.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
        let d_b_f16 = unsafe { self.guard.ensure_b_scratch(n * k * 2)? };
        {
            let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
            let mut p_q8 = d_q8 as *const c_void;
            let mut p_sc = d_sc as *const c_void;
            let mut p_dst = d_b_f16;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut params: [*mut c_void; 5] = [
                &mut p_q8 as *mut _ as *mut c_void,
                &mut p_sc as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
            ];
            let pairs = (n * k + 1) / 2;
            let grid = ((pairs + 255) / 256) as u32;
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_dequant_q8_to_f16,
                    grid, 1, 1, 256, 1, 1, 0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "dequant_q8_to_f16_kernel failed: {st}");
        }
        self.linear_device_f16tc(m, n, k, d_x_f32, d_b_f16 as *const c_void, d_out_f32)
    }

    /// On-the-fly GPU split-nibble Q4_0 -> reusable 55 MB FP16 scratch buffer + cuBLAS FP16 Tensor Core GEMM!
    pub fn linear_device_q4_0_f16tc_scratch(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_x_f32: *const c_void,
        raw: &[u8],
        d_out_f32: *mut c_void,
    ) -> Result<()> {
        let (d_pk, d_sc) = self.cached_q4_0_split(raw, n, k)?;
        let d_b_f16 = unsafe { self.guard.ensure_b_scratch(n * k * 2)? };
        {
            let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
            let mut p_pk = d_pk as *const c_void;
            let mut p_sc = d_sc as *const c_void;
            let mut p_dst = d_b_f16;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut params: [*mut c_void; 5] = [
                &mut p_pk as *mut _ as *mut c_void,
                &mut p_sc as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
            ];
            let n_blocks = (n * k) / 32;
            let grid = ((n_blocks + 15) / 16) as u32; // 256 threads / 16 threads-per-block32 = 16 blocks/CTA
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_dequant_q4_0_to_f16,
                    grid, 1, 1, 256, 1, 1, 0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "dequant_q4_0_split_to_f16_kernel failed: {st}");
        }
        self.linear_device_f16tc(m, n, k, d_x_f32, d_b_f16 as *const c_void, d_out_f32)
    }

    /// On-the-fly GPU NVFP4 -> reusable 55 MB FP16 scratch buffer + cuBLAS FP16 Tensor Core GEMM!
    pub fn linear_device_nvfp4_f16tc_scratch(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_x_f32: *const c_void,
        raw: &[u8],
        d_out_f32: *mut c_void,
    ) -> Result<()> {
        let (d_fp4, d_sc, alpha) = self.cached_nvfp4_split(raw, n, k)?;
        let d_b_f16 = unsafe { self.guard.ensure_b_scratch(n * k * 2)? };
        {
            let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
            let mut p_fp4 = d_fp4 as *const c_void;
            let mut p_sc = d_sc as *const c_void;
            let mut p_dst = d_b_f16;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut al = alpha;
            let mut params: [*mut c_void; 6] = [
                &mut p_fp4 as *mut _ as *mut c_void,
                &mut p_sc as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
                &mut al as *mut _ as *mut c_void,
            ];
            let n_pairs = (n * k) / 2;
            let grid = ((n_pairs + 255) / 256) as u32;
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_dequant_nvfp4_to_f16,
                    grid, 1, 1, 256, 1, 1, 0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "dequant_nvfp4_split_to_f16_kernel failed: {st}");
        }
        self.linear_device_f16tc(m, n, k, d_x_f32, d_b_f16 as *const c_void, d_out_f32)
    }

    pub fn linear_device_f16tc(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a_f32: *const c_void,
        d_b_f16: *const c_void,
        d_c_f32: *mut c_void,
    ) -> Result<()> {
        let total = m * k;
        unsafe { self.guard.ensure_a(total * 2)? };
        let d_a_f16 = self.guard.d_a;
        {
            let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
            let mut n_i32 = total as i32;
            let mut src_p = d_a_f32;
            let mut dst_p = d_a_f16;
            let mut params: [*mut c_void; 3] = [
                &mut src_p as *mut *const c_void as *mut c_void,
                &mut dst_p as *mut *mut c_void as *mut c_void,
                &mut n_i32 as *mut i32 as *mut c_void,
            ];
            let blocks = ((total + 255) / 256) as u32;
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_f32_to_f16,
                    blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "f32_to_f16_kernel launch failed: {st}");
        }
        unsafe { self.guard.call_cublas_gemm_f16_to_f32(m, n, k, d_a_f16, d_b_f16, d_c_f32) }
    }

    /// Accumulating FP16 TC GEMM: `C[m, n] += alpha * (A_f32[m, k] @ B_f16[n, k]^T)` (used for prefill LoRA sidecars!).
    pub fn linear_device_f16tc_add(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a_f32: *const c_void,
        d_b_f16: *const c_void,
        d_c_f32: *mut c_void,
        alpha: f32,
    ) -> Result<()> {
        let total = m * k;
        unsafe { self.guard.ensure_a(total * 2)? };
        let d_a_f16 = self.guard.d_a;
        {
            let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
            let mut n_i32 = total as i32;
            let mut src_p = d_a_f32;
            let mut dst_p = d_a_f16;
            let mut params: [*mut c_void; 3] = [
                &mut src_p as *mut *const c_void as *mut c_void,
                &mut dst_p as *mut *mut c_void as *mut c_void,
                &mut n_i32 as *mut i32 as *mut c_void,
            ];
            let blocks = ((total + 255) / 256) as u32;
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_f32_to_f16,
                    blocks, 1, 1, 256, 1, 1, 0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "f32_to_f16_kernel launch failed: {st}");
        }
        unsafe { self.guard.call_cublas_gemm_f16_to_f32_axpby(m, n, k, d_a_f16, d_b_f16, d_c_f32, alpha, 1.0) }
    }

    /// Hot-swappable LoRA sidecar addition for prefill (`d_x_f32 [M, K]`): `d_out += scale * (X @ A^T) @ B^T`.
    pub fn lora_add_from_f32_f16(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        r: usize,
        scale: f32,
        d_x_f32: *const c_void,
        d_a_f16: *const c_void,
        d_b_f16: *const c_void,
        d_z_tmp: *mut c_void,
        d_out_f32: *mut c_void,
    ) -> Result<()> {
        self.linear_device_f16tc(m, r, k, d_x_f32, d_a_f16, d_z_tmp)?;
        self.linear_device_f16tc_add(m, n, r, d_z_tmp as *const c_void, d_b_f16, d_out_f32, scale)
    }

    /// Hot-swappable LoRA sidecar addition for decode (`M = 1..8`, Q8_1 input, CUDA-Graph safe!):
    /// `d_out[m, n] += scale * (dequant(x_q, x_ds) @ A_f16^T) @ B_f16^T`.
    pub fn lora_add_from_q8_f16(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        r: usize,
        scale: f32,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_a_f16: *const c_void,
        d_b_f16: *const c_void,
        d_z_tmp: *mut c_void,
        d_out_f32: *mut c_void,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut p_xq = d_x_q;
        let mut p_xds = d_x_ds;
        let mut p_a = d_a_f16;
        let mut p_z = d_z_tmp;
        let mut mi = m as i32;
        let mut ri = r as i32;
        let mut ki = k as i32;
        let mut params1: [*mut c_void; 7] = [
            &mut p_xq as *mut _ as *mut c_void,
            &mut p_xds as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void,
            &mut p_z as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let st1 = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_lora_q8_down_f16,
                r as u32, m as u32, 1, 256, 1, 1, 0,
                self.stream,
                params1.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st1 == 0, "lora_q8_down_f16_kernel failed: {st1}");

        let mut p_zc = d_z_tmp as *const c_void;
        let mut p_b = d_b_f16;
        let mut p_y = d_out_f32;
        let mut ni = n as i32;
        let mut sc = scale;
        let mut params2: [*mut c_void; 7] = [
            &mut p_zc as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let grid_x = ((n + 255) / 256) as u32;
        let st2 = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_lora_up_add_f16,
                grid_x, m as u32, 1, 256, 1, 1, 0,
                self.stream,
                params2.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st2 == 0, "lora_up_add_f16_kernel failed: {st2}");
        Ok(())
    }

    pub fn logits_top32_stats(
        &mut self,
        d_logits: *const c_void,
        d_top32_vals: *mut c_void,
        d_top32_ids: *mut c_void,
        d_row_lse: *mut c_void,
        bsz: usize,
        vocab: usize,
        softcap: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut p_l = d_logits;
        let mut p_tv = d_top32_vals;
        let mut p_ti = d_top32_ids;
        let mut p_lse = d_row_lse;
        let mut bi = bsz as i32;
        let mut vi = vocab as i32;
        let mut sc = softcap;
        let mut params: [*mut c_void; 7] = [
            &mut p_l as *mut _ as *mut c_void,
            &mut p_tv as *mut _ as *mut c_void,
            &mut p_ti as *mut _ as *mut c_void,
            &mut p_lse as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_logits_top32_stats,
                bsz as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "logits_top32_stats_f32_kernel failed: {st}");
        Ok(())
    }

    pub fn rms_norm(
        &mut self,
        d_x: *const c_void,
        d_w: Option<*const c_void>,
        d_out: *mut c_void,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut w_p = d_w.unwrap_or(std::ptr::null());
        let mut out_p = d_out;
        let mut rows_i = rows as i32;
        let mut dim_i = dim as i32;
        let mut eps_f = eps;
        let mut has_w: i32 = if d_w.is_some() { 1 } else { 0 };
        let mut params: [*mut c_void; 7] = [
            &mut x_p as *mut *const c_void as *mut c_void,
            &mut w_p as *mut *const c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_i as *mut i32 as *mut c_void,
            &mut dim_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut has_w as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_rms_norm,
                rows as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "rms_norm_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn apply_rope_1d(
        &mut self,
        d_x: *mut c_void,
        d_cos: *const c_void,
        d_sin: *const c_void,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut c_p = d_cos;
        let mut s_p = d_sin;
        let mut sl = seq_len as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *const c_void as *mut c_void,
            &mut s_p as *mut *const c_void as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
        ];
        let total = seq_len * n_heads * (head_dim / 2);
        let blocks = ((total + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_apply_rope,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "apply_rope_1d_kernel launch failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attn(
        &mut self,
        d_q: *const c_void,
        d_k: *const c_void,
        d_v: *const c_void,
        d_out: *mut c_void,
        seq_len: usize,
        total_kv_len: usize,
        pos_offset: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<()> {
        ensure!(head_dim <= 1024, "GPU attention kernel supports head_dim <= 1024");
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut q_p = d_q;
        let mut k_p = d_k;
        let mut v_p = d_v;
        let mut o_p = d_out;
        let mut sl = seq_len as i32;
        let mut tkv = total_kv_len as i32;
        let mut poff = pos_offset as i32;
        let mut nh = n_heads as i32;
        let mut kvh = kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sw = sliding_window as i32;
        let mut params: [*mut c_void; 11] = [
            &mut q_p as *mut *const c_void as *mut c_void,
            &mut k_p as *mut *const c_void as *mut c_void,
            &mut v_p as *mut *const c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut tkv as *mut i32 as *mut c_void,
            &mut poff as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut sw as *mut i32 as *mut c_void,
        ];
        let force_f32 = std::env::var("QUARTZ_CAUSAL_ATTN_F32").map(|v| v == "1").unwrap_or(false);
        if !force_f32 && seq_len >= 16 && (head_dim == 256 || head_dim == 512) && !nv.fn_causal_attn_flash_fp16tc.is_null() {
            let grid_x = ((seq_len + 15) / 16) as u32;
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_causal_attn_flash_fp16tc,
                    grid_x,
                    n_heads as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "causal_gqa_flash_prefill_fp16tc_kernel launch failed: {st}");
            return Ok(());
        }
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_causal_attn,
                seq_len as u32,
                n_heads as u32,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "causal_gqa_attn_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn residual_add(&mut self, d_dst: *mut c_void, d_src: *const c_void, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut dst_p = d_dst;
        let mut src_p = d_src;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut src_p as *mut *const c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_residual_add,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "residual_add_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn geglu_tanh_inplace(&mut self, d_gate: *mut c_void, d_up: *const c_void, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut g_p = d_gate;
        let mut u_p = d_up;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut u_p as *mut *const c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_geglu_tanh,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "geglu_tanh_inplace_kernel launch failed: {st}");
        Ok(())
    }

    pub fn ple_init_combine(&mut self, d_proj_normed: *mut c_void, d_token_ple: *const c_void, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut p_p = d_proj_normed;
        let mut t_p = d_token_ple;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut p_p as *mut *mut c_void as *mut c_void,
            &mut t_p as *mut *const c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_ple_init_combine,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "ple_init_combine_kernel launch failed: {st}");
        Ok(())
    }

    pub fn ple_gate_mul_inplace(
        &mut self,
        d_gate: *mut c_void,
        d_ple_all: *const c_void,
        seq_len: usize,
        num_layers: usize,
        layer_idx: usize,
        ple_d: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut g_p = d_gate;
        let mut pa_p = d_ple_all;
        let mut sl = seq_len as i32;
        let mut nl = num_layers as i32;
        let mut li = layer_idx as i32;
        let mut pd = ple_d as i32;
        let mut params: [*mut c_void; 6] = [
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut pa_p as *mut *const c_void as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut nl as *mut i32 as *mut c_void,
            &mut li as *mut i32 as *mut c_void,
            &mut pd as *mut i32 as *mut c_void,
        ];
        let blocks = ((seq_len * ple_d + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_ple_gate_mul,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "ple_gate_mul_inplace_kernel launch failed: {st}");
        Ok(())
    }

    pub fn scale_inplace(&mut self, d_x: *mut c_void, scale: f32, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut sc = scale;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_scale_inplace,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "scale_inplace_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn clip_inplace(&mut self, d_x: *mut c_void, lo: f32, hi: f32, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut lo_f = lo;
        let mut hi_f = hi;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut lo_f as *mut f32 as *mut c_void,
            &mut hi_f as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_clip_inplace,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "clip_inplace_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn silu_inplace(&mut self, d_x: *mut c_void, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 2] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_silu_inplace,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "silu_inplace_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn residual_add_scaled(&mut self, d_dst: *mut c_void, d_src: *const c_void, scale: f32, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut dst_p = d_dst;
        let mut src_p = d_src;
        let mut sc = scale;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut src_p as *mut *const c_void as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_residual_add_scaled,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "residual_add_scaled_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn vision_2d_rope(
        &mut self,
        d_x: *mut c_void,
        d_pos_xy: *const c_void,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut pos_p = d_pos_xy;
        let mut s_i = seq_len as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut th_f = theta;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut pos_p as *mut *const c_void as *mut c_void,
            &mut s_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut th_f as *mut f32 as *mut c_void,
        ];
        let total = seq_len * n_heads * (head_dim / 4);
        let blocks = ((total + 255) / 256) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_vision_2d_rope,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "vision_2d_rope_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn clip_copy(&mut self, d_src: *const c_void, d_dst: *mut c_void, lo: f32, hi: f32, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut s_p = d_src;
        let mut d_p = d_dst;
        let mut lo_v = lo;
        let mut hi_v = hi;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 5] = [
            &mut s_p as *mut *const c_void as *mut c_void,
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut lo_v as *mut f32 as *mut c_void,
            &mut hi_v as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_clip_copy,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "clip_copy_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn bidir_mha(
        &mut self,
        d_q: *const c_void,
        d_k: *const c_void,
        d_v: *const c_void,
        d_out: *mut c_void,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        if head_dim == 64 {
            let mut q_p = d_q;
            let mut k_p = d_k;
            let mut v_p = d_v;
            let mut out_p = d_out;
            let mut s_i = seq_len as i32;
            let mut nh_i = n_heads as i32;
            let mut params: [*mut c_void; 6] = [
                &mut q_p as *mut *const c_void as *mut c_void,
                &mut k_p as *mut *const c_void as *mut c_void,
                &mut v_p as *mut *const c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut s_i as *mut i32 as *mut c_void,
                &mut nh_i as *mut i32 as *mut c_void,
            ];
            let grid_x = ((seq_len + 63) / 64).max(1) as u32;
            let force_f32 = std::env::var_os("QUARTZ_VISION_F32_ATTN").is_some();
            if !force_f32 && !nv.fn_bidir_mha_flash_hd64_fp16tc.is_null() {
                let st = unsafe {
                    (nv.cu_launch_kernel)(
                        nv.fn_bidir_mha_flash_hd64_fp16tc,
                        grid_x, n_heads as u32, 1, 128, 1, 1, 0,
                        self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                };
                ensure!(st == 0, "bidir_mha_flash_hd64_fp16tc_kernel launch failed: {st}");
                return Ok(());
            }
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_bidir_mha_flash_hd64,
                    grid_x, n_heads as u32, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "bidir_mha_flash_hd64_f32_kernel launch failed: {st}");
            return Ok(());
        }
        let mut q_p = d_q;
        let mut k_p = d_k;
        let mut v_p = d_v;
        let mut out_p = d_out;
        let mut s_i = seq_len as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut params: [*mut c_void; 7] = [
            &mut q_p as *mut *const c_void as *mut c_void,
            &mut k_p as *mut *const c_void as *mut c_void,
            &mut v_p as *mut *const c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut s_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_bidir_mha,
                seq_len as u32, n_heads as u32, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "bidir_mha_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn vision_scale_pixels(&mut self, d_x: *mut c_void, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut x_p = d_x;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 2] = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let grid_x = ((n + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_vision_scale_pixels,
                grid_x, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "vision_scale_pixels_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn vision_add_pos_embed(
        &mut self,
        d_hidden: *mut c_void,
        d_pos_table: *const c_void,
        d_pos_xy: *const c_void,
        n_valid: usize,
        d: usize,
        pos_size: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut h_p = d_hidden;
        let mut pt_p = d_pos_table;
        let mut xy_p = d_pos_xy;
        let mut nv_i = n_valid as i32;
        let mut d_i = d as i32;
        let mut ps_i = pos_size as i32;
        let mut params: [*mut c_void; 6] = [
            &mut h_p as *mut *mut c_void as *mut c_void,
            &mut pt_p as *mut *const c_void as *mut c_void,
            &mut xy_p as *mut *const c_void as *mut c_void,
            &mut nv_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ps_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_vision_add_pos_embed,
                n_valid as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "vision_add_pos_embed_f32_kernel launch failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_pool_standardize(
        &mut self,
        d_hidden: *const c_void,
        d_soft_to_patch: *const c_void,
        d_std_bias: *const c_void,
        d_std_scale: *const c_void,
        d_pooled: *mut c_void,
        n_soft: usize,
        d: usize,
        k_sq: usize,
        scale_factor: f32,
        do_standardize: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut h_p = d_hidden;
        let mut sp_p = d_soft_to_patch;
        let mut sb_p = d_std_bias;
        let mut ss_p = d_std_scale;
        let mut out_p = d_pooled;
        let mut ns_i = n_soft as i32;
        let mut d_i = d as i32;
        let mut ksq_i = k_sq as i32;
        let mut sf_f = scale_factor;
        let mut std_i: i32 = if do_standardize { 1 } else { 0 };
        let mut params: [*mut c_void; 10] = [
            &mut h_p as *mut *const c_void as *mut c_void,
            &mut sp_p as *mut *const c_void as *mut c_void,
            &mut sb_p as *mut *const c_void as *mut c_void,
            &mut ss_p as *mut *const c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ksq_i as *mut i32 as *mut c_void,
            &mut sf_f as *mut f32 as *mut c_void,
            &mut std_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_vision_pool_standardize,
                n_soft as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "vision_pool_standardize_f32_kernel launch failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn audio_chunked_rel_attn(
        &mut self,
        d_q: *const c_void,
        d_k: *const c_void,
        d_v: *const c_void,
        d_rel_k: *const c_void,
        d_per_dim_scale: *const c_void,
        d_mask: *const c_void,
        d_out: *mut c_void,
        seq_len: usize,
        chunk_size: usize,
        max_past: usize,
        context_size: usize,
        pos_len: usize,
        n_heads: usize,
        head_dim: usize,
        q_scale: f32,
        k_scale: f32,
        softcap: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let num_blocks = ((seq_len + chunk_size - 1) / chunk_size) as u32;
        let mut p_q = d_q;
        let mut p_k = d_k;
        let mut p_v = d_v;
        let mut p_rk = d_rel_k;
        let mut p_pds = d_per_dim_scale;
        let mut p_m = d_mask;
        let mut p_o = d_out;
        let mut sl_i = seq_len as i32;
        let mut cs_i = chunk_size as i32;
        let mut mp_i = max_past as i32;
        let mut ctx_i = context_size as i32;
        let mut pl_i = pos_len as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut qs = q_scale;
        let mut ks = k_scale;
        let mut sc = softcap;
        let mut params: [*mut c_void; 17] = [
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_rk as *mut _ as *mut c_void,
            &mut p_pds as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut sl_i as *mut _ as *mut c_void,
            &mut cs_i as *mut _ as *mut c_void,
            &mut mp_i as *mut _ as *mut c_void,
            &mut ctx_i as *mut _ as *mut c_void,
            &mut pl_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_audio_chunked_rel_attn,
                num_blocks, n_heads as u32, 1,
                128, 1, 1, 0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "audio_chunked_rel_attn_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn audio_glu_dwconv1d(
        &mut self,
        d_lin_start: *const c_void,
        d_dw_w: *const c_void,
        d_out: *mut c_void,
        seq_len: usize,
        d: usize,
        conv_k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let total = seq_len * d;
        let grid = ((total + 255) / 256) as u32;
        let mut p_in = d_lin_start;
        let mut p_w = d_dw_w;
        let mut p_o = d_out;
        let mut sl_i = seq_len as i32;
        let mut d_i = d as i32;
        let mut ck_i = conv_k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut sl_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ck_i as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_audio_glu_dwconv1d,
                grid, 1, 1, 256, 1, 1, 0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "audio_glu_dwconv1d_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn alloc_i32(&mut self, len: usize) -> Result<*mut c_void> {
        self.alloc_f32(len)
    }

    pub fn alloc_bytes(&mut self, bytes: usize) -> Result<*mut c_void> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let st = unsafe { (self.guard.cuda_malloc)(&mut ptr, bytes.max(4)) };
        ensure!(st == 0 && !ptr.is_null(), "cudaMalloc({bytes}) failed: {st}");
        Ok(ptr)
    }

    pub fn copy_h2d_bytes(&mut self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.guard.cuda_memcpy)(
                dst,
                src.as_ptr() as *const c_void,
                src.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        ensure!(st == 0, "cudaMemcpy H2D bytes failed: {st}");
        Ok(())
    }

    pub fn device_sync(&mut self) -> Result<()> {
        let st = unsafe { (self.guard.cuda_device_sync)() };
        ensure!(st == 0, "cudaDeviceSynchronize failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_lazy_prope_25(
        &mut self,
        d_x: *mut c_void,
        d_cos: *const c_void,
        d_sin: *const c_void,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rope_angles: usize,
        hi_off: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut cp = d_cos;
        let mut sp = d_sin;
        let mut sl = seq_len as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut ra = rope_angles as i32;
        let mut ho = hi_off as i32;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut *mut c_void as *mut c_void,
            &mut cp as *mut *const c_void as *mut c_void,
            &mut sp as *mut *const c_void as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut ra as *mut i32 as *mut c_void,
            &mut ho as *mut i32 as *mut c_void,
        ];
        let total = (seq_len * n_heads * rope_angles) as u32;
        let blocks = (total + 255) / 256;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_lazy_prope_25,
                blocks.max(1),
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_lazy_prope_25_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_score_compressed_384_f16(
        &mut self,
        d_q_unrot: *const c_void,
        d_k_cmp_f16: *const c_void,
        d_scores_out: *mut c_void,
        n_blocks: usize,
        n_heads: usize,
        kv_heads: usize,
        content_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q_unrot;
        let mut kp = d_k_cmp_f16;
        let mut sp = d_scores_out;
        let mut nb = n_blocks as i32;
        let mut nh = n_heads as i32;
        let mut nk = kv_heads as i32;
        let mut cd = content_dim as i32;
        let mut sc = scale;
        let mut params: [*mut c_void; 8] = [
            &mut qp as *mut *const c_void as *mut c_void,
            &mut kp as *mut *const c_void as *mut c_void,
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut nb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nk as *mut i32 as *mut c_void,
            &mut cd as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_score_compressed_384,
                n_blocks as u32,
                n_heads as u32,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_score_compressed_384_f16_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_block_sparse_attn_hd512(
        &mut self,
        d_q: *const c_void,
        d_k_q8: *const c_void,
        d_k_scales: *const c_void,
        d_v_q8: *const c_void,
        d_v_scales: *const c_void,
        d_tok_positions: *const c_void,
        d_out: *mut c_void,
        seq_q: usize,
        total_sel_tok: usize,
        n_heads: usize,
        kv_heads: usize,
        q_pos_offset: usize,
        rope_theta: f32,
        is_permuted: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q;
        let mut kp = d_k_q8;
        let mut ksp = d_k_scales;
        let mut vp = d_v_q8;
        let mut vsp = d_v_scales;
        let mut posp = d_tok_positions;
        let mut op = d_out;
        let mut sq = seq_q as i32;
        let mut st_n = total_sel_tok as i32;
        let mut nh = n_heads as i32;
        let mut nk = kv_heads as i32;
        let mut qoff = q_pos_offset as i32;
        let mut th = rope_theta;
        let mut perm_i: i32 = if is_permuted { 1 } else { 0 };
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut *const c_void as *mut c_void,
            &mut kp as *mut *const c_void as *mut c_void,
            &mut ksp as *mut *const c_void as *mut c_void,
            &mut vp as *mut *const c_void as *mut c_void,
            &mut vsp as *mut *const c_void as *mut c_void,
            &mut posp as *mut *const c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut st_n as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nk as *mut i32 as *mut c_void,
            &mut qoff as *mut i32 as *mut c_void,
            &mut th as *mut f32 as *mut c_void,
            &mut perm_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_block_sparse_hd512,
                n_heads as u32,
                seq_q as u32,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_block_sparse_attn_hd512_kernel failed: {st}");
        Ok(())
    }

    pub fn quartz_softcap_tanh(&mut self, d_x: *mut c_void, cap: f32, n: usize) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut c_f = cap;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut *mut c_void as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_softcap_tanh,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_softcap_tanh_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_argmax_rows(
        &mut self,
        d_logits: *const c_void,
        d_out_ids: *mut c_void,
        d_out_max1: *mut c_void,
        d_out_max2: *mut c_void,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut lp = d_logits;
        let mut ip = d_out_ids;
        let mut m1p = d_out_max1;
        let mut m2p = d_out_max2;
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut params: [*mut c_void; 6] = [
            &mut lp as *mut *const c_void as *mut c_void,
            &mut ip as *mut *mut c_void as *mut c_void,
            &mut m1p as *mut *mut c_void as *mut c_void,
            &mut m2p as *mut *mut c_void as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_argmax_rows,
                rows as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_argmax_rows_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_loop_gate_blend(
        &mut self,
        d_h_prev: *const c_void,
        d_h_core: *const c_void,
        d_gate_logits: Option<*const c_void>,
        d_h_out: *mut c_void,
        beta_tanh: f32,
        seq_len: usize,
        d: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut pp = d_h_prev;
        let mut cp = d_h_core;
        let mut gp = d_gate_logits.unwrap_or(d_h_prev);
        let mut op = d_h_out;
        let mut bt = beta_tanh;
        let mut hg: i32 = if d_gate_logits.is_some() { 1 } else { 0 };
        let mut sl = seq_len as i32;
        let mut di = d as i32;
        let mut params: [*mut c_void; 8] = [
            &mut pp as *mut *const c_void as *mut c_void,
            &mut cp as *mut *const c_void as *mut c_void,
            &mut gp as *mut *const c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut bt as *mut f32 as *mut c_void,
            &mut hg as *mut i32 as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
        ];
        let blocks = ((seq_len * d + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_loop_gate_blend,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_loop_gate_blend_f32_kernel failed: {st}");
        Ok(())
    }

    pub fn quartz_extract_unrot_prope(
        &mut self,
        d_q_last: *const c_void,
        d_q_unrot: *mut c_void,
        n_heads: usize,
        head_dim: usize,
        rope_angles: usize,
        is_permuted: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let content_dim = (head_dim / 2 - rope_angles) * 2;
        let mut qp = d_q_last;
        let mut up = d_q_unrot;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut ra = rope_angles as i32;
        let mut ip: i32 = if is_permuted { 1 } else { 0 };
        let mut params: [*mut c_void; 6] = [
            &mut qp as *mut *const c_void as *mut c_void,
            &mut up as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut ra as *mut i32 as *mut c_void,
            &mut ip as *mut i32 as *mut c_void,
        ];
        let blocks = ((n_heads * content_dim + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_extract_unrot,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_extract_unrot_prope_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_gemv_q8_m1to4(
        &mut self,
        d_x: *const c_void,
        d_w_q8: *const c_void,
        d_scales: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 4 && k % 16 == 0, "Invalid dims for quartz_gemv_q8_m1to4: m={m}, k={k}");
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut wp = d_w_q8;
        let mut sp = d_scales;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut sp as *mut *const c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_gemv_q8_m1to4,
                blocks,
                1,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q8_m1to4_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quartz_gemv_q4_0_m1to4(
        &mut self,
        d_x: *const c_void,
        d_w_packed: *const c_void,
        d_w_scales: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 4 && k % 32 == 0, "Invalid dims for quartz_gemv_q4_0_m1to4: m={m}, k={k}");
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut wp = d_w_packed;
        let mut sp = d_w_scales;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut sp as *mut *const c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quartz_gemv_q4_0_m1to4,
                blocks,
                1,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q4_0_m1to4_f32_kernel failed: {st}");
        Ok(())
    }

    pub fn copy_d2h_i32(&mut self, dst: &mut [i32], src: *const c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.guard.cuda_memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len() * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        ensure!(st == 0, "cudaMemcpy D2H i32 failed: {st}");
        Ok(())
    }

    pub fn copy_h2d_i32(&mut self, dst: *mut c_void, src: &[i32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = unsafe { (self.guard.cuda_memcpy)(dst, src.as_ptr() as *const c_void, src.len() * 4, CUDA_MEMCPY_HOST_TO_DEVICE) };
        ensure!(st == 0, "cudaMemcpy H2D i32 failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attn_packed(
        &mut self,
        d_q: *const c_void,
        d_k: *const c_void,
        d_v: *const c_void,
        d_seg_starts: *const c_void,
        d_out: *mut c_void,
        total_tokens: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut q_p = d_q;
        let mut k_p = d_k;
        let mut v_p = d_v;
        let mut seg_p = d_seg_starts;
        let mut out_p = d_out;
        let mut tot_i = total_tokens as i32;
        let mut nh_i = n_heads as i32;
        let mut kvh_i = kv_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut sw_i = sliding_window as i32;
        let mut params: [*mut c_void; 10] = [
            &mut q_p as *mut *const c_void as *mut c_void,
            &mut k_p as *mut *const c_void as *mut c_void,
            &mut v_p as *mut *const c_void as *mut c_void,
            &mut seg_p as *mut *const c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut tot_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut kvh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut sw_i as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_causal_attn_packed,
                total_tokens as u32, n_heads as u32, 1, 256, 1, 1, 0,
                std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "causal_gqa_attn_packed_f32_kernel launch failed: {st}");
        Ok(())
    }

    pub fn sync(&mut self) -> Result<()> {
        let st = unsafe { (self.guard.cuda_device_sync)() };
        ensure!(st == 0, "cudaDeviceSynchronize failed: {st}");
        Ok(())
    }

    // =========================================================================
    // Hyper-Optimized `__dp4a` + Fused + Dynamic-Meta Stream-Aware Launchers
    // =========================================================================

    pub fn quant_f32_to_q8_1(
        &mut self,
        d_x: *const c_void,
        d_x_q: *mut c_void,
        d_x_ds: *mut c_void,
        total_elems: usize,
    ) -> Result<()> {
        ensure!(total_elems % 32 == 0, "quant_f32_to_q8_1 requires multiple of 32, got {total_elems}");
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let total_blocks = (total_elems / 32) as i32;
        let mut xp = d_x;
        let mut qp = d_x_q;
        let mut dsp = d_x_ds;
        let mut tb = total_blocks;
        let mut params: [*mut c_void; 4] = [
            &mut xp as *mut *const c_void as *mut c_void,
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut dsp as *mut *mut c_void as *mut c_void,
            &mut tb as *mut i32 as *mut c_void,
        ];
        let grid = ((total_blocks as u32) + 7) / 8;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_quant_f32_to_q8_1,
                grid.max(1), 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_quant_f32_to_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_quant_q8_1(
        &mut self,
        d_x: *const c_void,
        d_w: Option<*const c_void>,
        d_out_f32: Option<*mut c_void>,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut wp = d_w.unwrap_or(std::ptr::null());
        let mut ofp = d_out_f32.unwrap_or(std::ptr::null_mut());
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut hw: i32 = if d_w.is_some() { 1 } else { 0 };
        let mut wf: i32 = if d_out_f32.is_some() { 1 } else { 0 };
        let mut params: [*mut c_void; 10] = [
            &mut xp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut ofp as *mut *mut c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
            &mut hw as *mut i32 as *mut c_void,
            &mut wf as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_rms_norm_quant_q8_1,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_rms_norm_quant_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_norm_res_pre_norm_quant_q8_1(
        &mut self,
        d_hidden: *mut c_void,
        d_proj: *const c_void,
        d_w_post: *const c_void,
        d_w_pre: Option<*const c_void>,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut hp = d_hidden;
        let mut pp = d_proj;
        let mut wpost = d_w_post;
        let mut wpre = d_w_pre.unwrap_or(std::ptr::null());
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut hpre: i32 = if d_w_pre.is_some() { 1 } else { 0 };
        let mut params: [*mut c_void; 10] = [
            &mut hp as *mut *mut c_void as *mut c_void,
            &mut pp as *mut *const c_void as *mut c_void,
            &mut wpost as *mut *const c_void as *mut c_void,
            &mut wpre as *mut *const c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
            &mut hpre as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_post_norm_res_pre_norm_quant_q8_1,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_post_norm_res_pre_norm_quant_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_ple_norm_res_scale(
        &mut self,
        d_hidden: *mut c_void,
        d_proj: *const c_void,
        d_w_post: *const c_void,
        layer_scalar: f32,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut hp = d_hidden;
        let mut pp = d_proj;
        let mut wp = d_w_post;
        let mut ls = layer_scalar;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut params: [*mut c_void; 7] = [
            &mut hp as *mut *mut c_void as *mut c_void,
            &mut pp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut ls as *mut f32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_post_ple_norm_res_scale,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_post_ple_norm_res_scale_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_mul_quant_q8_1(
        &mut self,
        d_gate: *const c_void,
        d_ple_all: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        seq_q: usize,
        num_layers: usize,
        layer_idx: usize,
        ple_d: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut gp = d_gate;
        let mut pap = d_ple_all;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut sq = seq_q as i32;
        let mut nl = num_layers as i32;
        let mut li = layer_idx as i32;
        let mut pd = ple_d as i32;
        let mut params: [*mut c_void; 8] = [
            &mut gp as *mut *const c_void as *mut c_void,
            &mut pap as *mut *const c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut nl as *mut i32 as *mut c_void,
            &mut li as *mut i32 as *mut c_void,
            &mut pd as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_ple_gate_mul_quant_q8_1,
                seq_q as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_ple_gate_mul_quant_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_init_scale_norm_combine(
        &mut self,
        d_proj_ple: *const c_void,
        d_ple_nw: *const c_void,
        d_tok_ple: *const c_void,
        d_ple_out: *mut c_void,
        inv_sqrt_d: f32,
        total_rows: usize,
        ple_d: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut pp = d_proj_ple;
        let mut nwp = d_ple_nw;
        let mut tp = d_tok_ple;
        let mut op = d_ple_out;
        let mut isd = inv_sqrt_d;
        let mut tr = total_rows as i32;
        let mut pd = ple_d as i32;
        let mut e_f = eps;
        let mut params: [*mut c_void; 8] = [
            &mut pp as *mut *const c_void as *mut c_void,
            &mut nwp as *mut *const c_void as *mut c_void,
            &mut tp as *mut *const c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut isd as *mut f32 as *mut c_void,
            &mut tr as *mut i32 as *mut c_void,
            &mut pd as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_ple_init_scale_norm_combine,
                total_rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_ple_init_scale_norm_combine_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_i8_rows_f32(
        &mut self,
        d_token_ids: *const c_void,
        d_w_i8: *const c_void,
        d_scales: *const c_void,
        d_out_f32: *mut c_void,
        scale_mult: f32,
        seq_q: usize,
        cols: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut tp = d_token_ids;
        let mut wp = d_w_i8;
        let mut sp = d_scales;
        let mut op = d_out_f32;
        let mut sm = scale_mult;
        let mut sq = seq_q as i32;
        let mut ci = cols as i32;
        let mut params: [*mut c_void; 7] = [
            &mut tp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut sp as *mut *const c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut sm as *mut f32 as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
        ];
        let blocks = ((seq_q * cols + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gather_i8_rows_f32,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gather_i8_rows_f32_kernel failed: {st}");
        Ok(())
    }

    pub fn copy_row_dyn_f32(
        &mut self,
        d_src: *const c_void,
        d_dst: *mut c_void,
        d_meta: *const c_void,
        meta_idx: usize,
        dim: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut sp = d_src;
        let mut dp = d_dst;
        let mut mp = d_meta;
        let mut mi = meta_idx as i32;
        let mut di = dim as i32;
        let mut params: [*mut c_void; 5] = [
            &mut sp as *mut *const c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut mp as *mut *const c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
        ];
        let blocks = ((dim + 255) / 256).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_copy_row_dyn_f32,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_copy_row_dyn_f32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv_write_dyn(
        &mut self,
        d_q_raw: *const c_void,
        d_k_raw: *const c_void,
        d_v_raw: *const c_void,
        d_q_nw: *const c_void,
        d_k_nw: *const c_void,
        d_cos_all: *const c_void,
        d_sin_all: *const c_void,
        d_q_out: *mut c_void,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        d_step_meta: *const c_void,
        seq_q: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f32,
        write_kv: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qr = d_q_raw;
        let mut kr = d_k_raw;
        let mut vr = d_v_raw;
        let mut qnw = d_q_nw;
        let mut knw = d_k_nw;
        let mut ca = d_cos_all;
        let mut sa = d_sin_all;
        let mut qo = d_q_out;
        let mut kc = d_k_cache;
        let mut vc = d_v_cache;
        let mut mp = d_step_meta;
        let mut sq = seq_q as i32;
        let mut nh = n_heads as i32;
        let mut kvh = kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut e_f = eps;
        let mut wkv: i32 = if write_kv { 1 } else { 0 };
        let mut params: [*mut c_void; 17] = [
            &mut qr as *mut *const c_void as *mut c_void,
            &mut kr as *mut *const c_void as *mut c_void,
            &mut vr as *mut *const c_void as *mut c_void,
            &mut qnw as *mut *const c_void as *mut c_void,
            &mut knw as *mut *const c_void as *mut c_void,
            &mut ca as *mut *const c_void as *mut c_void,
            &mut sa as *mut *const c_void as *mut c_void,
            &mut qo as *mut *mut c_void as *mut c_void,
            &mut kc as *mut *mut c_void as *mut c_void,
            &mut vc as *mut *mut c_void as *mut c_void,
            &mut mp as *mut *const c_void as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
            &mut wkv as *mut i32 as *mut c_void,
        ];
        let grid = (seq_q * (n_heads + if write_kv { 2 * kv_heads } else { 0 })) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_qk_norm_rope_kv_write_dyn,
                grid, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_qk_norm_rope_kv_write_dyn_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attn_dyn_quant_q8_1(
        &mut self,
        d_q: *const c_void,
        d_k_cache: *const c_void,
        d_v_cache: *const c_void,
        d_out_f32: Option<*mut c_void>,
        d_out_q: Option<*mut c_void>,
        d_out_ds: Option<*mut c_void>,
        d_step_meta: *const c_void,
        seq_q: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q;
        let mut kp = d_k_cache;
        let mut vp = d_v_cache;
        let mut ofp = d_out_f32.unwrap_or(std::ptr::null_mut());
        let mut oqp = d_out_q.unwrap_or(std::ptr::null_mut());
        let mut odsp = d_out_ds.unwrap_or(std::ptr::null_mut());
        let mut mp = d_step_meta;
        let mut sq = seq_q as i32;
        let mut nh = n_heads as i32;
        let mut kvh = kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sw = sliding_window as i32;
        let mut wf: i32 = if d_out_f32.is_some() { 1 } else { 0 };
        let mut wq: i32 = if d_out_q.is_some() && d_out_ds.is_some() { 1 } else { 0 };
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut *const c_void as *mut c_void,
            &mut kp as *mut *const c_void as *mut c_void,
            &mut vp as *mut *const c_void as *mut c_void,
            &mut ofp as *mut *mut c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut mp as *mut *const c_void as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut sw as *mut i32 as *mut c_void,
            &mut wf as *mut i32 as *mut c_void,
            &mut wq as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_causal_gqa_attn_dyn_quant_q8_1,
                seq_q as u32, n_heads as u32, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_causal_gqa_attn_dyn_quant_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_dp4a(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_pk: *const c_void,
        d_w_sc: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wpk = d_w_pk;
        let mut wsc = d_w_sc;
        let mut yp = d_y;
        let mut ni = n as i32;
        let mut ki = k as i32;
        // High-occupancy 1-row/CTA multi-warp path for small-N / large-K (down_proj, o_proj, fusion_proj!)
        if n <= 4096 && k >= 2048 {
            let bdim: u32 = if k >= 4096 { 128 } else { 64 };
            if m == 1 {
                let mut params: [*mut c_void; 7] = [
                    &mut xqp as *mut *const c_void as *mut c_void,
                    &mut xdsv as *mut *const c_void as *mut c_void,
                    &mut wpk as *mut *const c_void as *mut c_void,
                    &mut wsc as *mut *const c_void as *mut c_void,
                    &mut yp as *mut *mut c_void as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                let st = unsafe {
                    (nv.cu_launch_kernel)(
                        nv.fn_gemv_q4_0_dp4a_rowcta_m1,
                        n as u32, 1, 1, bdim, 1, 1, 0,
                        self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                };
                ensure!(st == 0, "quartz_gemv_q4_0_dp4a_rowcta_m1_kernel failed: {st}");
                return Ok(());
            }
            let mut mi = m as i32;
            let mut params: [*mut c_void; 8] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wpk as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let fn_row = if m > 4 { nv.fn_gemv_q4_0_dp4a_rowcta_m5to8 } else { nv.fn_gemv_q4_0_dp4a_rowcta };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_row,
                    n as u32, 1, 1, bdim, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_rowcta_kernel failed: {st}");
            return Ok(());
        }
        let blocks = ((n + 3) / 4).max(1) as u32;
        if m == 1 {
            let mut params: [*mut c_void; 7] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wpk as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q4_0_dp4a_m1,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_m1_kernel failed: {st}");
        } else {
            let mut mi = m as i32;
            let mut params: [*mut c_void; 8] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wpk as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let fn_gemv = if m > 4 { nv.fn_gemv_q4_0_dp4a_m5to8 } else { nv.fn_gemv_q4_0_dp4a_m1to4 };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_gemv,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_kernel failed: {st}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_dp4a_dual_geglu(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wg_pk: *const c_void,
        d_wg_sc: *const c_void,
        d_wu_pk: *const c_void,
        d_wu_sc: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wgpk = d_wg_pk;
        let mut wgsc = d_wg_sc;
        let mut wupk = d_wu_pk;
        let mut wusc = d_wu_sc;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 10] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wgpk as *mut *const c_void as *mut c_void,
            &mut wgsc as *mut *const c_void as *mut c_void,
            &mut wupk as *mut *const c_void as *mut c_void,
            &mut wusc as *mut *const c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemv_q4_0_dp4a_dual_geglu,
                blocks, 1, 1, 64, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q4_0_dp4a_dual_geglu_m1to4_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_dp4a_qkv(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wq_pk: *const c_void,
        d_wq_sc: *const c_void,
        d_wk_pk: *const c_void,
        d_wk_sc: *const c_void,
        d_wv_pk: *const c_void,
        d_wv_sc: *const c_void,
        d_yq: *mut c_void,
        d_yk: *mut c_void,
        d_yv: *mut c_void,
        m: usize,
        n_q: usize,
        n_k: usize,
        n_v: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wqpk = d_wq_pk;
        let mut wqsc = d_wq_sc;
        let mut wkpk = d_wk_pk;
        let mut wksc = d_wk_sc;
        let mut wvpk = d_wv_pk;
        let mut wvsc = d_wv_sc;
        let mut yqp = d_yq;
        let mut ykp = d_yk;
        let mut yvp = d_yv;
        let mut mi = m as i32;
        let mut nqi = n_q as i32;
        let mut nki = n_k as i32;
        let mut nvi = n_v as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 16] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wqpk as *mut *const c_void as *mut c_void,
            &mut wqsc as *mut *const c_void as *mut c_void,
            &mut wkpk as *mut *const c_void as *mut c_void,
            &mut wksc as *mut *const c_void as *mut c_void,
            &mut wvpk as *mut *const c_void as *mut c_void,
            &mut wvsc as *mut *const c_void as *mut c_void,
            &mut yqp as *mut *mut c_void as *mut c_void,
            &mut ykp as *mut *mut c_void as *mut c_void,
            &mut yvp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut nqi as *mut i32 as *mut c_void,
            &mut nki as *mut i32 as *mut c_void,
            &mut nvi as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n_q + n_k + n_v + 3) / 4).max(1) as u32;
        if m == 1 {
            let mut params_m1: [*mut c_void; 15] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wqpk as *mut *const c_void as *mut c_void,
                &mut wqsc as *mut *const c_void as *mut c_void,
                &mut wkpk as *mut *const c_void as *mut c_void,
                &mut wksc as *mut *const c_void as *mut c_void,
                &mut wvpk as *mut *const c_void as *mut c_void,
                &mut wvsc as *mut *const c_void as *mut c_void,
                &mut yqp as *mut *mut c_void as *mut c_void,
                &mut ykp as *mut *mut c_void as *mut c_void,
                &mut yvp as *mut *mut c_void as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nki as *mut i32 as *mut c_void,
                &mut nvi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q4_0_dp4a_qkv_m1,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params_m1.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_qkv_m1_kernel failed: {st}");
            return Ok(());
        }
        let (fn_qkv, g_blks, b_thr) = if m > 4 {
            (nv.fn_gemv_q4_0_dp4a_qkv_m5to8, ((n_q + n_k + n_v + 15) / 16).max(1) as u32, 256u32)
        } else {
            (nv.fn_gemv_q4_0_dp4a_qkv, blocks, 64u32)
        };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_qkv,
                g_blks, 1, 1, b_thr, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q4_0_dp4a_qkv_m1to4_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_dp4a(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_q8: *const c_void,
        d_w_sc: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wq8 = d_w_q8;
        let mut wsc = d_w_sc;
        let mut yp = d_y;
        let mut ni = n as i32;
        let mut ki = k as i32;
        if n <= 4096 && k >= 2048 {
            let bdim: u32 = if k >= 4096 { 128 } else { 64 };
            if m == 1 {
                let mut params: [*mut c_void; 7] = [
                    &mut xqp as *mut *const c_void as *mut c_void,
                    &mut xdsv as *mut *const c_void as *mut c_void,
                    &mut wq8 as *mut *const c_void as *mut c_void,
                    &mut wsc as *mut *const c_void as *mut c_void,
                    &mut yp as *mut *mut c_void as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                let st = unsafe {
                    (nv.cu_launch_kernel)(
                        nv.fn_gemv_q8_dp4a_rowcta_m1,
                        n as u32, 1, 1, bdim, 1, 1, 0,
                        self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                };
                ensure!(st == 0, "quartz_gemv_q8_dp4a_rowcta_m1_kernel failed: {st}");
                return Ok(());
            }
            let mut mi = m as i32;
            let mut params: [*mut c_void; 8] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wq8 as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let fn_row = if m > 4 { nv.fn_gemv_q8_dp4a_rowcta_m5to8 } else { nv.fn_gemv_q8_dp4a_rowcta };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_row,
                    n as u32, 1, 1, bdim, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_rowcta_kernel failed: {st}");
            return Ok(());
        }
        let blocks = ((n + 3) / 4).max(1) as u32;
        if m == 1 {
            let mut params: [*mut c_void; 7] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wq8 as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q8_dp4a_m1,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_m1_kernel failed: {st}");
        } else {
            let mut mi = m as i32;
            let mut params: [*mut c_void; 8] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wq8 as *mut *const c_void as *mut c_void,
                &mut wsc as *mut *const c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let fn_gemv = if m > 4 { nv.fn_gemv_q8_dp4a_m5to8 } else { nv.fn_gemv_q8_dp4a_m1to4 };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_gemv,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_kernel failed: {st}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_dp4a_dual_geglu(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wg_q8: *const c_void,
        d_wg_sc: *const c_void,
        d_wu_q8: *const c_void,
        d_wu_sc: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wgq = d_wg_q8;
        let mut wgs = d_wg_sc;
        let mut wuq = d_wu_q8;
        let mut wus = d_wu_sc;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 10] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wgq as *mut *const c_void as *mut c_void,
            &mut wgs as *mut *const c_void as *mut c_void,
            &mut wuq as *mut *const c_void as *mut c_void,
            &mut wus as *mut *const c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemv_q8_dp4a_dual_geglu,
                blocks, 1, 1, 64, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q8_dp4a_dual_geglu_m1to4_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_dp4a_qkv(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wq_q8: *const c_void,
        d_wq_sc: *const c_void,
        d_wk_q8: *const c_void,
        d_wk_sc: *const c_void,
        d_wv_q8: *const c_void,
        d_wv_sc: *const c_void,
        d_yq: *mut c_void,
        d_yk: *mut c_void,
        d_yv: *mut c_void,
        m: usize,
        n_q: usize,
        n_k: usize,
        n_v: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wqq = d_wq_q8;
        let mut wqs = d_wq_sc;
        let mut wkq = d_wk_q8;
        let mut wks = d_wk_sc;
        let mut wvq = d_wv_q8;
        let mut wvs = d_wv_sc;
        let mut yqp = d_yq;
        let mut ykp = d_yk;
        let mut yvp = d_yv;
        let mut mi = m as i32;
        let mut nqi = n_q as i32;
        let mut nki = n_k as i32;
        let mut nvi = n_v as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 16] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wqq as *mut *const c_void as *mut c_void,
            &mut wqs as *mut *const c_void as *mut c_void,
            &mut wkq as *mut *const c_void as *mut c_void,
            &mut wks as *mut *const c_void as *mut c_void,
            &mut wvq as *mut *const c_void as *mut c_void,
            &mut wvs as *mut *const c_void as *mut c_void,
            &mut yqp as *mut *mut c_void as *mut c_void,
            &mut ykp as *mut *mut c_void as *mut c_void,
            &mut yvp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut nqi as *mut i32 as *mut c_void,
            &mut nki as *mut i32 as *mut c_void,
            &mut nvi as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n_q + n_k + n_v + 3) / 4).max(1) as u32;
        if m == 1 {
            let mut params_m1: [*mut c_void; 15] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wqq as *mut *const c_void as *mut c_void,
                &mut wqs as *mut *const c_void as *mut c_void,
                &mut wkq as *mut *const c_void as *mut c_void,
                &mut wks as *mut *const c_void as *mut c_void,
                &mut wvq as *mut *const c_void as *mut c_void,
                &mut wvs as *mut *const c_void as *mut c_void,
                &mut yqp as *mut *mut c_void as *mut c_void,
                &mut ykp as *mut *mut c_void as *mut c_void,
                &mut yvp as *mut *mut c_void as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nki as *mut i32 as *mut c_void,
                &mut nvi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q8_dp4a_qkv_m1,
                    blocks, 1, 1, 64, 1, 1, 0,
                    self.stream, params_m1.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_qkv_m1_kernel failed: {st}");
            return Ok(());
        }
        let (fn_qkv, g_blks, b_thr) = if m > 4 {
            (nv.fn_gemv_q8_dp4a_qkv_m5to8, ((n_q + n_k + n_v + 15) / 16).max(1) as u32, 256u32)
        } else {
            (nv.fn_gemv_q8_dp4a_qkv, blocks, 64u32)
        };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_qkv,
                g_blks, 1, 1, b_thr, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q8_dp4a_qkv_m1to4_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_2stage(
        &mut self,
        d_logits: *const c_void,
        d_part_vals: *mut c_void,
        d_part_ids: *mut c_void,
        d_out_ids: *mut c_void,
        out_offset: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        {
            let mut lp = d_logits;
            let mut pvp = d_part_vals;
            let mut pip = d_part_ids;
            let mut r_i = rows as i32;
            let mut v_i = vocab as i32;
            let mut params: [*mut c_void; 5] = [
                &mut lp as *mut *const c_void as *mut c_void,
                &mut pvp as *mut *mut c_void as *mut c_void,
                &mut pip as *mut *mut c_void as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
                &mut v_i as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_argmax_stage1,
                    256, rows as u32, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_argmax_stage1_f32_kernel failed: {st}");
        }
        {
            let mut pvp = d_part_vals as *const c_void;
            let mut pip = d_part_ids as *const c_void;
            let mut oip = d_out_ids;
            let mut off_i = out_offset as i32;
            let mut r_i = rows as i32;
            let mut params: [*mut c_void; 5] = [
                &mut pvp as *mut *const c_void as *mut c_void,
                &mut pip as *mut *const c_void as *mut c_void,
                &mut oip as *mut *mut c_void as *mut c_void,
                &mut off_i as *mut i32 as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_argmax_stage2,
                    rows as u32, 1, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_argmax_stage2_f32_kernel failed: {st}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_cat_norm_quant_q8_1(
        &mut self,
        d_h: *const c_void,
        d_tok_ids: *const c_void,
        tok_slot: usize,
        d_emb_i8: *const c_void,
        d_emb_scales: *const c_void,
        embed_scale: f32,
        d_h_nw: *const c_void,
        d_e_nw: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut hp = d_h;
        let mut tp = d_tok_ids;
        let mut ts = tok_slot as i32;
        let mut ep = d_emb_i8;
        let mut esp = d_emb_scales;
        let mut esc = embed_scale;
        let mut hnwp = d_h_nw;
        let mut enwp = d_e_nw;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut di = dim as i32;
        let mut e_f = eps;
        let mut params: [*mut c_void; 12] = [
            &mut hp as *mut *const c_void as *mut c_void,
            &mut tp as *mut *const c_void as *mut c_void,
            &mut ts as *mut i32 as *mut c_void,
            &mut ep as *mut *const c_void as *mut c_void,
            &mut esp as *mut *const c_void as *mut c_void,
            &mut esc as *mut f32 as *mut c_void,
            &mut hnwp as *mut *const c_void as *mut c_void,
            &mut enwp as *mut *const c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_mtp_cat_norm_quant_q8_1,
                2, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_mtp_cat_norm_quant_q8_1_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f16_m1to4(
        &mut self,
        d_x: *const c_void,
        d_w_f16: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 4 && k % 8 == 0, "Invalid dims for gemv_f16_m1to4: m={m}, k={k}");
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xp = d_x;
        let mut wp = d_w_f16;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let blocks = ((n + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemv_f16_m1to4,
                blocks, 1, 1, 64, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_f16_m1to4_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_dp4a_dual_geglu_quant(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wg_pk: *const c_void,
        d_wg_sc: *const c_void,
        d_wu_pk: *const c_void,
        d_wu_sc: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let blocks = ((n + 31) / 32).max(1) as u32;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wgpk = d_wg_pk;
        let mut wgsc = d_wg_sc;
        let mut wupk = d_wu_pk;
        let mut wusc = d_wu_sc;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut ni = n as i32;
        let mut ki = k as i32;
        if m == 1 {
            let mut params: [*mut c_void; 10] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wgpk as *mut *const c_void as *mut c_void,
                &mut wgsc as *mut *const c_void as *mut c_void,
                &mut wupk as *mut *const c_void as *mut c_void,
                &mut wusc as *mut *const c_void as *mut c_void,
                &mut oqp as *mut *mut c_void as *mut c_void,
                &mut odsp as *mut *mut c_void as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q4_0_dp4a_dual_geglu_quant_m1,
                    blocks, 1, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_dual_geglu_quant_m1_kernel failed: {st}");
        } else {
            let mut mi = m as i32;
            let mut params: [*mut c_void; 11] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wgpk as *mut *const c_void as *mut c_void,
                &mut wgsc as *mut *const c_void as *mut c_void,
                &mut wupk as *mut *const c_void as *mut c_void,
                &mut wusc as *mut *const c_void as *mut c_void,
                &mut oqp as *mut *mut c_void as *mut c_void,
                &mut odsp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let (fn_g, bdim_g) = if m > 4 {
                (nv.fn_dual_geglu_q4_0_dp4a_quant_m5to8, 256u32)
            } else {
                (nv.fn_gemv_q4_0_dp4a_dual_geglu_quant_m1to4, 256u32)
            };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_g,
                    blocks, 1, 1, bdim_g, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q4_0_dp4a_dual_geglu_quant_kernel failed: {st}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_dp4a_dual_geglu_quant(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wg_q8: *const c_void,
        d_wg_sc: *const c_void,
        d_wu_q8: *const c_void,
        d_wu_sc: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let blocks = ((n + 31) / 32).max(1) as u32;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wgq = d_wg_q8;
        let mut wgs = d_wg_sc;
        let mut wuq = d_wu_q8;
        let mut wus = d_wu_sc;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut ni = n as i32;
        let mut ki = k as i32;
        if m == 1 {
            let mut params: [*mut c_void; 10] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wgq as *mut *const c_void as *mut c_void,
                &mut wgs as *mut *const c_void as *mut c_void,
                &mut wuq as *mut *const c_void as *mut c_void,
                &mut wus as *mut *const c_void as *mut c_void,
                &mut oqp as *mut *mut c_void as *mut c_void,
                &mut odsp as *mut *mut c_void as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_gemv_q8_dp4a_dual_geglu_quant_m1,
                    blocks, 1, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_dual_geglu_quant_m1_kernel failed: {st}");
        } else {
            let mut mi = m as i32;
            let mut params: [*mut c_void; 11] = [
                &mut xqp as *mut *const c_void as *mut c_void,
                &mut xdsv as *mut *const c_void as *mut c_void,
                &mut wgq as *mut *const c_void as *mut c_void,
                &mut wgs as *mut *const c_void as *mut c_void,
                &mut wuq as *mut *const c_void as *mut c_void,
                &mut wus as *mut *const c_void as *mut c_void,
                &mut oqp as *mut *mut c_void as *mut c_void,
                &mut odsp as *mut *mut c_void as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let (fn_g, bdim_g) = if m > 4 {
                (nv.fn_dual_geglu_q8_dp4a_quant_m5to8, 256u32)
            } else {
                (nv.fn_gemv_q8_dp4a_dual_geglu_quant_m1to4, 256u32)
            };
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    fn_g,
                    blocks, 1, 1, bdim_g, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_gemv_q8_dp4a_dual_geglu_quant_kernel failed: {st}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_dp4a_mul_quant_q4_0(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_pk: *const c_void,
        d_w_sc: *const c_void,
        d_ple_all: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        ple_d: usize,
        k: usize,
        num_layers: usize,
        layer_idx: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wpk = d_w_pk;
        let mut wsc = d_w_sc;
        let mut pap = d_ple_all;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut mi = m as i32;
        let mut pd = ple_d as i32;
        let mut ki = k as i32;
        let mut nl = num_layers as i32;
        let mut li = layer_idx as i32;
        let mut params: [*mut c_void; 12] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wpk as *mut *const c_void as *mut c_void,
            &mut wsc as *mut *const c_void as *mut c_void,
            &mut pap as *mut *const c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut pd as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
            &mut nl as *mut i32 as *mut c_void,
            &mut li as *mut i32 as *mut c_void,
        ];
        let blocks = ((ple_d + 31) / 32).max(1) as u32;
        let fn_ple = if m > 4 { nv.fn_ple_gate_dp4a_mul_quant_q4_0_m5to8 } else { nv.fn_ple_gate_dp4a_mul_quant_q4_0 };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_ple,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_ple_gate_dp4a_mul_quant_q4_0_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_dp4a_mul_quant_q8(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_q8: *const c_void,
        d_w_sc: *const c_void,
        d_ple_all: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        ple_d: usize,
        k: usize,
        num_layers: usize,
        layer_idx: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wq8 = d_w_q8;
        let mut wsc = d_w_sc;
        let mut pap = d_ple_all;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut mi = m as i32;
        let mut pd = ple_d as i32;
        let mut ki = k as i32;
        let mut nl = num_layers as i32;
        let mut li = layer_idx as i32;
        let mut params: [*mut c_void; 12] = [
            &mut xqp as *mut *const c_void as *mut c_void,
            &mut xdsv as *mut *const c_void as *mut c_void,
            &mut wq8 as *mut *const c_void as *mut c_void,
            &mut wsc as *mut *const c_void as *mut c_void,
            &mut pap as *mut *const c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut pd as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
            &mut nl as *mut i32 as *mut c_void,
            &mut li as *mut i32 as *mut c_void,
        ];
        let blocks = ((ple_d + 31) / 32).max(1) as u32;
        let fn_ple = if m > 4 { nv.fn_ple_gate_dp4a_mul_quant_q8_m5to8 } else { nv.fn_ple_gate_dp4a_mul_quant_q8 };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_ple,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_ple_gate_dp4a_mul_quant_q8_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_ple_res_scale_next_norm_quant(
        &mut self,
        d_hidden: *mut c_void,
        d_proj: *const c_void,
        d_w_post: *const c_void,
        layer_scalar: f32,
        d_w_next_in: *const c_void,
        d_out_f32: Option<*mut c_void>,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut hp = d_hidden;
        let mut pp = d_proj;
        let mut wp = d_w_post;
        let mut ls = layer_scalar;
        let mut wn = d_w_next_in;
        let mut ofp = d_out_f32.unwrap_or(std::ptr::null_mut());
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut wf: i32 = if d_out_f32.is_some() { 1 } else { 0 };
        let mut params: [*mut c_void; 12] = [
            &mut hp as *mut *mut c_void as *mut c_void,
            &mut pp as *mut *const c_void as *mut c_void,
            &mut wp as *mut *const c_void as *mut c_void,
            &mut ls as *mut f32 as *mut c_void,
            &mut wn as *mut *const c_void as *mut c_void,
            &mut ofp as *mut *mut c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
            &mut wf as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_post_ple_res_scale_next_norm_quant,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_post_ple_res_scale_next_norm_quant_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_fused_qkv_norm_rope_quant(
        &mut self,
        d_q_raw: *const c_void,
        d_k_raw: *const c_void,
        d_v_raw: *const c_void,
        d_q_nw: *const c_void,
        d_k_nw: *const c_void,
        d_cos_all: *const c_void,
        d_sin_all: *const c_void,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        d_step_meta: *const c_void,
        seq_q: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        eps: f32,
        fuse_kv_m1: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qr = d_q_raw;
        let mut kr = d_k_raw;
        let mut vr = d_v_raw;
        let mut qnw = d_q_nw;
        let mut knw = d_k_nw;
        let mut ca = d_cos_all;
        let mut sa = d_sin_all;
        let mut kc = d_k_cache;
        let mut vc = d_v_cache;
        let mut oqp = d_out_q;
        let mut odsp = d_out_ds;
        let mut mp = d_step_meta;
        let mut sq = seq_q as i32;
        let mut nh = n_heads as i32;
        let mut kvh = kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sw = sliding_window as i32;
        let mut e_f = eps;
        let mut fkv: i32 = if fuse_kv_m1 { 1 } else { 0 };
        let mut params: [*mut c_void; 19] = [
            &mut qr as *mut *const c_void as *mut c_void,
            &mut kr as *mut *const c_void as *mut c_void,
            &mut vr as *mut *const c_void as *mut c_void,
            &mut qnw as *mut *const c_void as *mut c_void,
            &mut knw as *mut *const c_void as *mut c_void,
            &mut ca as *mut *const c_void as *mut c_void,
            &mut sa as *mut *const c_void as *mut c_void,
            &mut kc as *mut *mut c_void as *mut c_void,
            &mut vc as *mut *mut c_void as *mut c_void,
            &mut oqp as *mut *mut c_void as *mut c_void,
            &mut odsp as *mut *mut c_void as *mut c_void,
            &mut mp as *mut *const c_void as *mut c_void,
            &mut sq as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut sw as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
            &mut fkv as *mut i32 as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_causal_gqa_fused_qkv_norm_rope_quant,
                seq_q as u32, n_heads as u32, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_causal_gqa_fused_qkv_norm_rope_quant_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_2stage_auto_inc(
        &mut self,
        d_logits: *const c_void,
        d_part_vals: *mut c_void,
        d_part_ids: *mut c_void,
        d_out_ids: *mut c_void,
        d_step_meta_opt: Option<*mut c_void>,
        out_offset: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        {
            let mut lp = d_logits;
            let mut pvp = d_part_vals;
            let mut pip = d_part_ids;
            let mut r_i = rows as i32;
            let mut v_i = vocab as i32;
            let mut params: [*mut c_void; 5] = [
                &mut lp as *mut *const c_void as *mut c_void,
                &mut pvp as *mut *mut c_void as *mut c_void,
                &mut pip as *mut *mut c_void as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
                &mut v_i as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_argmax_stage1,
                    256, rows as u32, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_argmax_stage1_f32_kernel failed: {st}");
        }
        {
            let mut pvp = d_part_vals as *const c_void;
            let mut pip = d_part_ids as *const c_void;
            let mut oip = d_out_ids;
            let mut smp = d_step_meta_opt.unwrap_or(std::ptr::null_mut());
            let mut off_i = out_offset as i32;
            let mut r_i = rows as i32;
            let mut params: [*mut c_void; 6] = [
                &mut pvp as *mut *const c_void as *mut c_void,
                &mut pip as *mut *const c_void as *mut c_void,
                &mut oip as *mut *mut c_void as *mut c_void,
                &mut smp as *mut *mut c_void as *mut c_void,
                &mut off_i as *mut i32 as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_argmax_stage2_auto_inc,
                    rows as u32, 1, 1, 256, 1, 1, 0,
                    self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(st == 0, "quartz_argmax_stage2_auto_inc_kernel failed: {st}");
        }
        Ok(())
    }

    /// Stage-2 argmax with GPU-side shortlist ID remapping (`short_idx -> shortlist_ids[short_idx]`)!
    pub fn launch_argmax_stage2_shortlist(
        &mut self,
        d_part_vals: *const c_void,
        d_part_ids: *const c_void,
        d_shortlist_ids: *const c_void,
        d_out_ids: *mut c_void,
        out_offset: usize,
        rows: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC unavailable"))?;
        let mut p_pv = d_part_vals;
        let mut p_pi = d_part_ids;
        let mut p_sl = d_shortlist_ids;
        let mut p_out = d_out_ids;
        let mut off_i = out_offset as i32;
        let mut rows_i = rows as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_pv as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void,
            &mut p_sl as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut off_i as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_argmax_stage2_shortlist,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_argmax_stage2_shortlist_kernel failed: {st}");
        Ok(())
    }

    pub fn launch_mtp_gpu_verify(
        &mut self,
        d_step_tok_ids: *mut c_void,
        d_verify_ids: *const c_void,
        d_step_meta: *mut c_void,
        d_out_pkt: *mut c_void,
        n_step: usize,
        max_total_kv: usize,
        eos_id: u32,
        eot_id: u32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut st_p = d_step_tok_ids;
        let mut vi_p = d_verify_ids;
        let mut sm_p = d_step_meta;
        let mut op_p = d_out_pkt;
        let mut ns_i = n_step as i32;
        let mut mk_i = max_total_kv as i32;
        let mut eos_i = eos_id as i32;
        let mut eot_i = eot_id as i32;
        let mut params: [*mut c_void; 8] = [
            &mut st_p as *mut _ as *mut c_void,
            &mut vi_p as *mut _ as *mut c_void,
            &mut sm_p as *mut _ as *mut c_void,
            &mut op_p as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut mk_i as *mut _ as *mut c_void,
            &mut eos_i as *mut _ as *mut c_void,
            &mut eot_i as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_mtp_gpu_verify,
                1, 1, 1, 1, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_mtp_gpu_verify_kernel failed: {st}");
        Ok(())
    }

    /// Stage-2 argmax ONLY (pairs with fused `launch_lm_head_argmax_*`) + optional GPU `step_meta` auto-increment!
    pub fn launch_argmax_stage2_auto_inc(
        &mut self,
        d_part_vals: *const c_void,
        d_part_ids: *const c_void,
        d_out_ids: *mut c_void,
        d_step_meta_opt: Option<*mut c_void>,
        out_offset: usize,
        rows: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC unavailable"))?;
        let mut p_pv = d_part_vals;
        let mut p_pi = d_part_ids;
        let mut p_out = d_out_ids;
        let mut p_meta = d_step_meta_opt.unwrap_or(std::ptr::null_mut());
        let mut off_i = out_offset as i32;
        let mut rows_i = rows as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_pv as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_meta as *mut _ as *mut c_void,
            &mut off_i as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_argmax_stage2_auto_inc,
                rows as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_argmax_stage2_auto_inc_kernel failed: {st}");
        Ok(())
    }

    /// Fused Q4_0 `lm_head + in-register local argmax` (256 CTAs x 512 threads, ZERO GDDR7 logit write/read!)
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lm_head_argmax_q4_0_dp4a(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_pk: *const c_void,
        d_w_sc: *const c_void,
        d_part_vals: *mut c_void,
        d_part_ids: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        use_cs: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC unavailable"))?;
        let mut p_xq = d_x_q;
        let mut p_xds = d_x_ds;
        let mut p_wpk = d_w_pk;
        let mut p_wsc = d_w_sc;
        let mut p_pv = d_part_vals;
        let mut p_pi = d_part_ids;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut cs_i = if use_cs { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 10] = [
            &mut p_xq as *mut _ as *mut c_void,
            &mut p_xds as *mut _ as *mut c_void,
            &mut p_wpk as *mut _ as *mut c_void,
            &mut p_wsc as *mut _ as *mut c_void,
            &mut p_pv as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cs_i as *mut _ as *mut c_void,
        ];
        let fn_lm = if m > 4 { nv.fn_lm_head_argmax_q4_0_dp4a_m5to8 } else { nv.fn_lm_head_argmax_q4_0_dp4a };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_lm,
                256, 1, 1, 512, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_lm_head_argmax_q4_0_dp4a_kernel failed: {st}");
        Ok(())
    }

    /// Fused INT8 `lm_head + in-register local argmax` (256 CTAs x 512 threads, ZERO GDDR7 logit write/read!)
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lm_head_argmax_q8_dp4a(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_q8: *const c_void,
        d_w_sc: *const c_void,
        d_part_vals: *mut c_void,
        d_part_ids: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        use_cs: bool,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC unavailable"))?;
        let mut p_xq = d_x_q;
        let mut p_xds = d_x_ds;
        let mut p_wq8 = d_w_q8;
        let mut p_wsc = d_w_sc;
        let mut p_pv = d_part_vals;
        let mut p_pi = d_part_ids;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut cs_i = if use_cs { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 10] = [
            &mut p_xq as *mut _ as *mut c_void,
            &mut p_xds as *mut _ as *mut c_void,
            &mut p_wq8 as *mut _ as *mut c_void,
            &mut p_wsc as *mut _ as *mut c_void,
            &mut p_pv as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cs_i as *mut _ as *mut c_void,
        ];
        let fn_lm = if m > 4 { nv.fn_lm_head_argmax_q8_dp4a_m5to8 } else { nv.fn_lm_head_argmax_q8_dp4a };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_lm,
                256, 1, 1, 512, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_lm_head_argmax_q8_dp4a_kernel failed: {st}");
        Ok(())
    }

    // =========================================================================
    // Dark Magic V3 Launchers (Q3_0, EAGLE-3, Top-2 Shortlist, Deep Tree-8, NVFP4)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q3_0_dp4a(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_lo2: *const c_void,
        d_w_hi1: *const c_void,
        d_w_sc: *const c_void,
        d_y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut wlo = d_w_lo2;
        let mut whi = d_w_hi1;
        let mut wsc = d_w_sc;
        let mut yp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut xqp as *mut _ as *mut c_void,
            &mut xdsv as *mut _ as *mut c_void,
            &mut wlo as *mut _ as *mut c_void,
            &mut whi as *mut _ as *mut c_void,
            &mut wsc as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let bdim: u32 = if (k / 32) >= 256 { 128 } else { 64 };
        let fn_q3 = if m > 4 { nv.fn_gemv_q3_0_dp4a_rowcta_m5to8 } else { nv.fn_gemv_q3_0_dp4a_rowcta_m1to4 };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_q3,
                n as u32, 1, 1, bdim, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_q3_0_dp4a_rowcta failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q3_0_dp4a_dual_geglu_quant(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_wg_lo2: *const c_void,
        d_wg_hi1: *const c_void,
        d_wg_sc: *const c_void,
        d_wu_lo2: *const c_void,
        d_wu_hi1: *const c_void,
        d_wu_sc: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xqp = d_x_q;
        let mut xdsv = d_x_ds;
        let mut glo = d_wg_lo2;
        let mut ghi = d_wg_hi1;
        let mut gsc = d_wg_sc;
        let mut ulo = d_wu_lo2;
        let mut uhi = d_wu_hi1;
        let mut usc = d_wu_sc;
        let mut oq = d_out_q;
        let mut ods = d_out_ds;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 13] = [
            &mut xqp as *mut _ as *mut c_void,
            &mut xdsv as *mut _ as *mut c_void,
            &mut glo as *mut _ as *mut c_void,
            &mut ghi as *mut _ as *mut c_void,
            &mut gsc as *mut _ as *mut c_void,
            &mut ulo as *mut _ as *mut c_void,
            &mut uhi as *mut _ as *mut c_void,
            &mut usc as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void,
            &mut ods as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let blocks = ((n + 31) / 32).max(1) as u32;
        let fn_g = if m > 4 { nv.fn_dual_geglu_q3_0_dp4a_quant_m5to8 } else { nv.fn_dual_geglu_q3_0_dp4a_quant_m1to4 };
        let st = unsafe {
            (nv.cu_launch_kernel)(
                fn_g,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_dual_geglu_q3_0_dp4a_quant failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_fuse_taps_quant(
        &mut self,
        d_h0: *const c_void,
        d_h1: *const c_void,
        d_h2: *const c_void,
        d_w0: *const c_void,
        d_w1: *const c_void,
        d_w2: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut h0 = d_h0; let mut h1 = d_h1; let mut h2 = d_h2;
        let mut w0 = d_w0; let mut w1 = d_w1; let mut w2 = d_w2;
        let mut oq = d_out_q; let mut ods = d_out_ds;
        let mut mi = m as i32; let mut di = d as i32; let mut ef = eps;
        let mut params: [*mut c_void; 11] = [
            &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
            &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void, &mut ods as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void, &mut ef as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_eagle3_fuse_taps_quant,
                m as u32, 3, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_eagle3_fuse_taps_quant_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_kv_write_dyn(
        &mut self,
        d_q_raw: *const c_void,
        d_k_raw: *const c_void,
        d_v_raw: *const c_void,
        d_q_nw: *const c_void,
        d_k_nw: *const c_void,
        d_cos_all: *const c_void,
        d_sin_all: *const c_void,
        d_q_out: *mut c_void,
        d_k_cache: *mut c_void,
        d_v_cache: *mut c_void,
        d_step_meta: *const c_void,
        pos_off: i32,
        mode: i32,
        m: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qr = d_q_raw; let mut kr = d_k_raw; let mut vr = d_v_raw;
        let mut qn = d_q_nw; let mut kn = d_k_nw;
        let mut cp = d_cos_all; let mut sp = d_sin_all;
        let mut qo = d_q_out; let mut kc = d_k_cache; let mut vc = d_v_cache;
        let mut sm = d_step_meta;
        let mut po = pos_off; let mut md = mode;
        let mut mi = m as i32; let mut nh = n_heads as i32; let mut kvh = kv_heads as i32;
        let mut hd = head_dim as i32; let mut ef = eps;
        let mut params: [*mut c_void; 18] = [
            &mut qr as *mut _ as *mut c_void, &mut kr as *mut _ as *mut c_void, &mut vr as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut qo as *mut _ as *mut c_void, &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
            &mut sm as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut nh as *mut _ as *mut c_void, &mut kvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void, &mut ef as *mut _ as *mut c_void,
        ];
        let grid_y = (if d_q_out.is_null() { 0 } else { n_heads } + kv_heads) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_eagle3_kv_write_dyn,
                m as u32, grid_y, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_eagle3_kv_write_dyn_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_attn_quant_dyn(
        &mut self,
        d_q: *const c_void,
        d_k_cache: *const c_void,
        d_v_cache: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        d_step_meta: *const c_void,
        pos_off: i32,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q; let mut kc = d_k_cache; let mut vc = d_v_cache;
        let mut oq = d_out_q; let mut ods = d_out_ds; let mut sm = d_step_meta;
        let mut po = pos_off; let mut nh = n_heads as i32; let mut kvh = kv_heads as i32; let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 10] = [
            &mut qp as *mut _ as *mut c_void, &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void, &mut ods as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut nh as *mut _ as *mut c_void, &mut kvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_eagle3_attn_quant_dyn,
                n_heads as u32, 1, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_eagle3_attn_quant_dyn_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_cat_norm_quant_edges(
        &mut self,
        d_h_fused: *const c_void,
        d_step_tok_ids: *const c_void,
        d_emb_i8: *const c_void,
        d_emb_sc: *const c_void,
        embed_scale: f32,
        d_h_nw: *const c_void,
        d_e_nw: *const c_void,
        d_out_q: *mut c_void,
        d_out_ds: *mut c_void,
        mode: i32,
        n_edges: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut hf = d_h_fused; let mut tids = d_step_tok_ids;
        let mut ei8 = d_emb_i8; let mut esc = d_emb_sc; let mut es = embed_scale;
        let mut hn = d_h_nw; let mut en = d_e_nw;
        let mut oq = d_out_q; let mut ods = d_out_ds;
        let mut md = mode; let mut ne = n_edges as i32; let mut di = d as i32; let mut ef = eps;
        let mut params: [*mut c_void; 13] = [
            &mut hf as *mut _ as *mut c_void, &mut tids as *mut _ as *mut c_void,
            &mut ei8 as *mut _ as *mut c_void, &mut esc as *mut _ as *mut c_void,
            &mut es as *mut _ as *mut c_void, &mut hn as *mut _ as *mut c_void,
            &mut en as *mut _ as *mut c_void, &mut oq as *mut _ as *mut c_void,
            &mut ods as *mut _ as *mut c_void, &mut md as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
            &mut ef as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_eagle3_cat_norm_quant_edges,
                n_edges as u32, 2, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_eagle3_cat_norm_quant_edges_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_lm_head_top2_shortlist_q4_0(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_pk: *const c_void,
        d_w_sc: *const c_void,
        d_pv1: *mut c_void, d_pi1: *mut c_void,
        d_pv2: *mut c_void, d_pi2: *mut c_void,
        d_sl_ids: *const c_void,
        d_dst_tok_ids: *mut c_void,
        dst_off0: i32, dst_off1: i32, dst_off2: i32,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xq = d_x_q; let mut xds = d_x_ds; let mut wpk = d_w_pk; let mut wsc = d_w_sc;
        let mut pv1 = d_pv1; let mut pi1 = d_pi1; let mut pv2 = d_pv2; let mut pi2 = d_pi2;
        let mut mi = m as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut p1: [*mut c_void; 11] = [
            &mut xq as *mut _ as *mut c_void, &mut xds as *mut _ as *mut c_void,
            &mut wpk as *mut _ as *mut c_void, &mut wsc as *mut _ as *mut c_void,
            &mut pv1 as *mut _ as *mut c_void, &mut pi1 as *mut _ as *mut c_void,
            &mut pv2 as *mut _ as *mut c_void, &mut pi2 as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let st1 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_lm_head_top2_q4_0_dp4a, 256, 1, 1, 512, 1, 1, 0, self.stream, p1.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(st1 == 0, "quartz_lm_head_top2_q4_0_dp4a_kernel failed: {st1}");
        let mut sl = d_sl_ids; let mut dst = d_dst_tok_ids;
        let mut o0 = dst_off0; let mut o1 = dst_off1; let mut o2 = dst_off2; let mut wr = m as i32;
        let mut p2: [*mut c_void; 10] = [
            &mut pv1 as *mut _ as *mut c_void, &mut pi1 as *mut _ as *mut c_void,
            &mut pv2 as *mut _ as *mut c_void, &mut pi2 as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
            &mut o0 as *mut _ as *mut c_void, &mut o1 as *mut _ as *mut c_void,
            &mut o2 as *mut _ as *mut c_void, &mut wr as *mut _ as *mut c_void,
        ];
        let st2 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_top2_stage2_shortlist, m as u32, 1, 1, 256, 1, 1, 0, self.stream, p2.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(st2 == 0, "quartz_top2_stage2_shortlist_kernel failed: {st2}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_lm_head_top2_shortlist_q8(
        &mut self,
        d_x_q: *const c_void,
        d_x_ds: *const c_void,
        d_w_q8: *const c_void,
        d_w_sc: *const c_void,
        d_pv1: *mut c_void, d_pi1: *mut c_void,
        d_pv2: *mut c_void, d_pi2: *mut c_void,
        d_sl_ids: *const c_void,
        d_dst_tok_ids: *mut c_void,
        dst_off0: i32, dst_off1: i32, dst_off2: i32,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut xq = d_x_q; let mut xds = d_x_ds; let mut wq8 = d_w_q8; let mut wsc = d_w_sc;
        let mut pv1 = d_pv1; let mut pi1 = d_pi1; let mut pv2 = d_pv2; let mut pi2 = d_pi2;
        let mut mi = m as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut p1: [*mut c_void; 11] = [
            &mut xq as *mut _ as *mut c_void, &mut xds as *mut _ as *mut c_void,
            &mut wq8 as *mut _ as *mut c_void, &mut wsc as *mut _ as *mut c_void,
            &mut pv1 as *mut _ as *mut c_void, &mut pi1 as *mut _ as *mut c_void,
            &mut pv2 as *mut _ as *mut c_void, &mut pi2 as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let st1 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_lm_head_top2_q8_dp4a, 256, 1, 1, 512, 1, 1, 0, self.stream, p1.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(st1 == 0, "quartz_lm_head_top2_q8_dp4a_kernel failed: {st1}");
        let mut sl = d_sl_ids; let mut dst = d_dst_tok_ids;
        let mut o0 = dst_off0; let mut o1 = dst_off1; let mut o2 = dst_off2; let mut wr = m as i32;
        let mut p2: [*mut c_void; 10] = [
            &mut pv1 as *mut _ as *mut c_void, &mut pi1 as *mut _ as *mut c_void,
            &mut pv2 as *mut _ as *mut c_void, &mut pi2 as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
            &mut o0 as *mut _ as *mut c_void, &mut o1 as *mut _ as *mut c_void,
            &mut o2 as *mut _ as *mut c_void, &mut wr as *mut _ as *mut c_void,
        ];
        let st2 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_top2_stage2_shortlist, m as u32, 1, 1, 256, 1, 1, 0, self.stream, p2.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(st2 == 0, "quartz_top2_stage2_shortlist_kernel failed: {st2}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tree8_qk_norm_rope_kv_write(
        &mut self,
        d_q: *mut c_void, d_k: *mut c_void, d_v: *const c_void,
        d_q_nw: *const c_void, d_k_nw: *const c_void,
        d_cos_all: *const c_void, d_sin_all: *const c_void,
        d_k_cache: *mut c_void, d_v_cache: *mut c_void,
        d_step_meta: *const c_void,
        n_heads: usize, kv_heads: usize, head_dim: usize, eps: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q; let mut kp = d_k; let mut vp = d_v;
        let mut qn = d_q_nw; let mut kn = d_k_nw;
        let mut cp = d_cos_all; let mut sp = d_sin_all;
        let mut kc = d_k_cache; let mut vc = d_v_cache; let mut sm = d_step_meta;
        let mut nh = n_heads as i32; let mut kvh = kv_heads as i32; let mut hd = head_dim as i32; let mut ef = eps;
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void, &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void, &mut kvh as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut ef as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_tree8_qk_norm_rope_kv_write,
                8, (n_heads + kv_heads) as u32, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_tree8_qk_norm_rope_kv_write_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tree8_gqa_attn_dyn_quant(
        &mut self,
        d_q: *const c_void, d_k_cache: *const c_void, d_v_cache: *const c_void,
        d_out_q: *mut c_void, d_out_ds: *mut c_void,
        d_step_meta: *const c_void,
        n_heads: usize, kv_heads: usize, head_dim: usize, sliding_window: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut qp = d_q; let mut kc = d_k_cache; let mut vc = d_v_cache;
        let mut oq = d_out_q; let mut ods = d_out_ds; let mut sm = d_step_meta;
        let mut nh = n_heads as i32; let mut kvh = kv_heads as i32; let mut hd = head_dim as i32; let mut sw = sliding_window as i32;
        let mut params: [*mut c_void; 10] = [
            &mut qp as *mut _ as *mut c_void, &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void, &mut ods as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void, &mut kvh as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut sw as *mut _ as *mut c_void,
        ];
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_tree8_gqa_attn_dyn_quant,
                8, n_heads as u32, 1, 256, 1, 1, 0,
                self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_tree8_gqa_attn_dyn_quant_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_tree8_gpu_verify_and_compact(
        &mut self,
        d_step_tok_ids: *mut c_void,
        d_verify_ids: *const c_void,
        d_step_meta: *mut c_void,
        d_out_pkt: *mut c_void,
        d_comp_meta: *mut c_void,
        d_k_ptrs: *const c_void,
        d_v_ptrs: *const c_void,
        d_kv_strides: *const c_void,
        n_unique_layers: usize,
        max_total_kv: usize,
        eos_id: u32,
        eot_id: u32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let mut st_p = d_step_tok_ids; let mut vi_p = d_verify_ids; let mut sm_p = d_step_meta;
        let mut op_p = d_out_pkt; let mut cm_p = d_comp_meta;
        let mut mk_i = max_total_kv as i32; let mut eos_i = eos_id as i32; let mut eot_i = eot_id as i32;
        let mut p1: [*mut c_void; 8] = [
            &mut st_p as *mut _ as *mut c_void, &mut vi_p as *mut _ as *mut c_void,
            &mut sm_p as *mut _ as *mut c_void, &mut op_p as *mut _ as *mut c_void,
            &mut cm_p as *mut _ as *mut c_void, &mut mk_i as *mut _ as *mut c_void,
            &mut eos_i as *mut _ as *mut c_void, &mut eot_i as *mut _ as *mut c_void,
        ];
        let s1 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_tree8_gpu_verify, 1, 1, 1, 1, 1, 1, 0, self.stream, p1.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(s1 == 0, "quartz_tree8_gpu_verify_kernel failed: {s1}");
        let mut kp = d_k_ptrs; let mut vp = d_v_ptrs; let mut ks = d_kv_strides;
        let mut nl = n_unique_layers as i32;
        let mut p2: [*mut c_void; 5] = [
            &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void, &mut cm_p as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
        ];
        let s2 = unsafe {
            (nv.cu_launch_kernel)(nv.fn_tree8_kv_compact, n_unique_layers as u32, 1, 1, 256, 1, 1, 0, self.stream, p2.as_mut_ptr(), std::ptr::null_mut())
        };
        ensure!(s2 == 0, "quartz_tree8_kv_compact_kernel failed: {s2}");
        Ok(())
    }

    pub fn has_blackwell_nvfp4(&self) -> bool {
        self.guard.nvrtc.as_ref().map(|n| !n.fn_gemm_nvfp4_tc_m1to8.is_null()).unwrap_or(false)
    }

    pub fn quant_f32_to_nvfp4_ex(
        &mut self,
        d_x: *const c_void,
        d_fp4: *mut c_void,
        d_sc: *mut c_void,
        d_f16: *mut c_void,
        m: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_quant_f32_to_nvfp4.is_null(), "Blackwell NVFP4 unavailable");
        let mut xp = d_x; let mut fp = d_fp4; let mut sp = d_sc; let mut f16p = d_f16;
        let mut mi = m as i32; let mut ki = k as i32;
        let mut p: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut f16p as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let blocks = ((m * k + 255) / 256) as u32;
        let st = unsafe { (nv.cu_launch_kernel)(nv.fn_quant_f32_to_nvfp4, blocks, 1, 1, 256, 1, 1, 0, self.stream, p.as_mut_ptr(), std::ptr::null_mut()) };
        ensure!(st == 0, "quartz_quant_f32_to_nvfp4_kernel failed: {st}");
        Ok(())
    }

    pub fn quant_f32_to_nvfp4(&mut self, d_x: *const c_void, d_fp4: *mut c_void, d_sc: *mut c_void, m: usize, k: usize) -> Result<()> {
        self.quant_f32_to_nvfp4_ex(d_x, d_fp4, d_sc, std::ptr::null_mut(), m, k)
    }

    pub fn quant_q8_to_nvfp4_ex(
        &mut self,
        d_xq: *const c_void,
        d_xds: *const c_void,
        d_fp4: *mut c_void,
        d_sc: *mut c_void,
        d_f16: *mut c_void,
        m: usize,
        k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_quant_q8_to_nvfp4.is_null(), "Blackwell NVFP4 unavailable");
        let (mut xq, mut xds, mut fp, mut sp, mut f16p) = (d_xq, d_xds, d_fp4, d_sc, d_f16);
        let (mut mi, mut ki) = (m as i32, k as i32);
        let mut p: [*mut c_void; 7] = [
            &mut xq as *mut _ as *mut c_void, &mut xds as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut f16p as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let blocks = ((m * k + 255) / 256) as u32;
        let st = unsafe { (nv.cu_launch_kernel)(nv.fn_quant_q8_to_nvfp4, blocks, 1, 1, 256, 1, 1, 0, self.stream, p.as_mut_ptr(), std::ptr::null_mut()) };
        ensure!(st == 0, "quartz_quant_q8_to_nvfp4_kernel failed: {st}");
        Ok(())
    }

    pub fn quant_q8_to_nvfp4(&mut self, d_xq: *const c_void, d_xds: *const c_void, d_fp4: *mut c_void, d_sc: *mut c_void, m: usize, k: usize) -> Result<()> {
        self.quant_q8_to_nvfp4_ex(d_xq, d_xds, d_fp4, d_sc, std::ptr::null_mut(), m, k)
    }

    /// Reusable VRAM scratch slot for on-the-fly activation NVFP4 quantization (`M <= 8, K <= 32768` -> 144 KiB/slot).
    pub fn nvfp4_act_scratch_slot(&mut self, slot: usize, m: usize, k: usize) -> Result<(*mut c_void, *mut c_void)> {
        let fp4_need = (m * (k / 2)).max(131072);
        let sc_need = (m * (k / 16)).max(16384);
        let k_fp4 = (0x4E56_4650usize + slot * 2, fp4_need);
        let k_sc = (0x4E56_4651usize + slot * 2, sc_need);
        if let (Some(&p_fp4), Some(&p_sc)) = (
            self.guard.weight_cache_raw.get(&k_fp4),
            self.guard.weight_cache_raw.get(&k_sc),
        ) {
            return Ok((p_fp4, p_sc));
        }
        let p_fp4 = self.alloc_bytes(fp4_need)?;
        let p_sc = self.alloc_bytes(sc_need)?;
        self.guard.weight_cache_raw.insert(k_fp4, p_fp4);
        self.guard.weight_cache_raw.insert(k_sc, p_sc);
        Ok((p_fp4, p_sc))
    }

    /// Reusable L1/L2-resident scratch slot for pre-unpacked exact E2M1 f16x2 activations (`M <= 8, K <= 32768` -> 512 KiB/slot).
    pub fn nvfp4_act_f16_scratch_slot(&mut self, slot: usize, m: usize, k: usize) -> Result<*mut c_void> {
        let need = (m * k * 2).max(524288);
        let key = (0x4E56_4660usize + slot, need);
        if let Some(&p) = self.guard.weight_cache_raw.get(&key) {
            return Ok(p);
        }
        let p = self.alloc_bytes(need)?;
        self.guard.weight_cache_raw.insert(key, p);
        Ok(p)
    }

    pub fn nvfp4_act_scratch(&mut self, m: usize, k: usize) -> Result<(*mut c_void, *mut c_void)> {
        self.nvfp4_act_scratch_slot(0, m, k)
    }

    /// Reusable L2-resident scratch buffer for deterministic Split-K partial sums (`split_k * M * N * 4` bytes, <= 512 KiB).
    pub fn nvfp4_splitk_scratch(&mut self, m: usize, n: usize, split_k: usize) -> Result<*mut c_void> {
        let bytes = (split_k * m * n * 4).max(524288);
        let key = (0x4E56_4659usize, bytes);
        if let Some(&p) = self.guard.weight_cache_raw.get(&key) {
            return Ok(p);
        }
        let p = self.alloc_bytes(bytes)?;
        self.guard.weight_cache_raw.insert(key, p);
        Ok(p)
    }

    pub fn gemm_nvfp4_tc_m1to8(
        &mut self,
        d_x_fp4: *const c_void, d_x_sc: *const c_void,
        d_w_fp4: *const c_void, d_w_sc: *const c_void,
        d_y: *mut c_void, m: usize, n: usize, k: usize, alpha: f32,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_gemm_nvfp4_tc_m1to8.is_null(), "Blackwell NVFP4 unavailable");
        let mut xf = d_x_fp4; let mut xs = d_x_sc; let mut wf = d_w_fp4; let mut ws = d_w_sc; let mut yp = d_y;
        let mut mi = m as i32; let mut ni = n as i32; let mut ki = k as i32; let mut al = alpha;
        let mut p: [*mut c_void; 9] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
        ];
        let warps = (n + 15) / 16;
        let blocks = ((warps + 3) / 4).max(1) as u32;
        let st = unsafe { (nv.cu_launch_kernel)(nv.fn_gemm_nvfp4_tc_m1to8, blocks, 1, 1, 128, 1, 1, 0, self.stream, p.as_mut_ptr(), std::ptr::null_mut()) };
        ensure!(st == 0, "quartz_gemm_nvfp4_tc_m1to8_kernel failed: {st}");
        Ok(())
    }

    pub fn gemm_nvfp4_tc_splitk_m1to8(
        &mut self,
        d_xfp4: *const c_void, d_xsc: *const c_void,
        d_wfp4: *const c_void, d_wsc: *const c_void,
        d_y: *mut c_void,
        m: usize, n: usize, k: usize, split_k: usize, alpha: f32,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 8 && n % 16 == 0 && k % 64 == 0 && split_k >= 1);
        let d_part = self.nvfp4_splitk_scratch(m, n, split_k)?;
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_gemm_nvfp4_tc_splitk_m1to8.is_null(), "Blackwell NVFP4 Split-K unavailable");
        let (mut a0, mut a1, mut a2, mut a3, mut a4) = (d_xfp4, d_xsc, d_wfp4, d_wsc, d_part);
        let (mut mi, mut ni, mut ki, mut ski, mut al) = (m as i32, n as i32, k as i32, split_k as i32, alpha);
        let mut p: [*mut c_void; 10] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
            &mut ski as *mut _ as *mut c_void, &mut al as *mut _ as *mut c_void,
        ];
        let n_warps = n / 16;
        let blocks_x = ((n_warps + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemm_nvfp4_tc_splitk_m1to8,
                blocks_x, split_k as u32, 1, 128, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemm_nvfp4_tc_splitk_m1to8_kernel failed: {st}");
        let mut dp_c = d_part as *const c_void;
        let mut dy_p = d_y;
        let mut mn_i = (m * n) as i32;
        let mut rp: [*mut c_void; 4] = [
            &mut dp_c as *mut _ as *mut c_void,
            &mut dy_p as *mut _ as *mut c_void,
            &mut mn_i as *mut _ as *mut c_void,
            &mut ski as *mut _ as *mut c_void,
        ];
        let r_blocks = (((m * n) + 255) / 256).max(1) as u32;
        let st2 = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_zero_f32_nvfp4,
                r_blocks, 1, 1, 256, 1, 1, 0,
                self.stream, rp.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st2 == 0, "quartz_splitk_reduce_f32 failed: {st2}");
        Ok(())
    }

    fn use_nvfp4_gemv(&self, m: usize) -> bool {
        if m == 0 || m > 8 {
            return false;
        }
        static NO_GEMV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_GEMV.get_or_init(|| std::env::var("QUARTZ_NO_NVFP4_GEMV").ok().as_deref() == Some("1")) {
            return false;
        }
        static TC_M4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if m >= 4 && *TC_M4.get_or_init(|| std::env::var("QUARTZ_NVFP4_TC_M4").ok().as_deref() == Some("1")) {
            return false;
        }
        self.guard
            .nvrtc
            .as_ref()
            .is_some_and(|nv| !nv.fn_gemv_nvfp4_w16_m1to3.is_null())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_w16(
        &mut self,
        d_xf16: *const c_void, d_xsc: *const c_void,
        d_wfp4: *const c_void, d_wsc: *const c_void,
        d_y: *mut c_void, m: usize, n: usize, k: usize, alpha: f32,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 8 && k % 64 == 0);
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = if m <= 3 { nv.fn_gemv_nvfp4_w16_m1to3 } else { nv.fn_gemv_nvfp4_w16_m4to8 };
        ensure!(!f.is_null(), "Blackwell NVFP4 GEMV w16 unavailable");
        let (mut xf, mut xs, mut wf, mut ws, mut yp) = (d_xf16, d_xsc, d_wfp4, d_wsc, d_y);
        let (mut mi, mut ni, mut ki, mut al) = (m as i32, n as i32, k as i32, alpha);
        let mut p: [*mut c_void; 9] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
        ];
        let blocks = ((n + 7) / 8).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                f,
                blocks, 1, 1, 128, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_nvfp4_w16_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_w32(
        &mut self,
        d_xf16: *const c_void, d_xsc: *const c_void,
        d_wfp4: *const c_void, d_wsc: *const c_void,
        d_y: *mut c_void, m: usize, n: usize, k: usize, alpha: f32,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 8 && k % 64 == 0);
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = if m <= 3 { nv.fn_gemv_nvfp4_w32_m1to3 } else { nv.fn_gemv_nvfp4_w32_m4to8 };
        ensure!(!f.is_null(), "Blackwell NVFP4 GEMV w32 unavailable");
        let (mut xf, mut xs, mut wf, mut ws, mut yp) = (d_xf16, d_xsc, d_wfp4, d_wsc, d_y);
        let (mut mi, mut ni, mut ki, mut al) = (m as i32, n as i32, k as i32, alpha);
        let mut p: [*mut c_void; 9] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
        ];
        // Use 1 warp/CTA when N is small (e.g. PLE-gate N=256) so all 170 SMs stay busy!
        let (bdim, rows_per_cta) = if n <= 512 { (32u32, 1usize) } else { (128u32, 4usize) };
        let blocks = ((n + rows_per_cta - 1) / rows_per_cta).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                f,
                blocks, 1, 1, bdim, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_nvfp4_w32_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_qkv(
        &mut self,
        d_xf16: *const c_void, d_xsc: *const c_void,
        dq_fp4: *const c_void, dq_sc: *const c_void, alpha_q: f32, nq: usize,
        dk_fp4: *const c_void, dk_sc: *const c_void, alpha_k: f32, nk: usize,
        dv_fp4: *const c_void, dv_sc: *const c_void, alpha_v: f32, nv_dim: usize,
        d_yq: *mut c_void, d_yk: *mut c_void, d_yv: *mut c_void,
        m: usize, k: usize,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 8 && k % 64 == 0);
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = if m <= 3 { nv.fn_gemv_nvfp4_qkv_m1to3 } else { nv.fn_gemv_nvfp4_qkv_m4to8 };
        ensure!(!f.is_null(), "Blackwell NVFP4 GEMV QKV unavailable");
        let (mut xf, mut xs) = (d_xf16, d_xsc);
        let (mut qf, mut qs, mut aq, mut nqi) = (dq_fp4, dq_sc, alpha_q, nq as i32);
        let (mut kf, mut ks, mut ak, mut nki) = (dk_fp4, dk_sc, alpha_k, nk as i32);
        let (mut vf, mut vs, mut av, mut nvi) = (dv_fp4, dv_sc, alpha_v, nv_dim as i32);
        let (mut yq, mut yk, mut yv) = (d_yq, d_yk, d_yv);
        let (mut mi, mut ki) = (m as i32, k as i32);
        let mut p: [*mut c_void; 19] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut qf as *mut _ as *mut c_void, &mut qs as *mut _ as *mut c_void, &mut aq as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
            &mut kf as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void, &mut ak as *mut _ as *mut c_void, &mut nki as *mut _ as *mut c_void,
            &mut vf as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut av as *mut _ as *mut c_void, &mut nvi as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void, &mut yk as *mut _ as *mut c_void, &mut yv as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let total_n = nq + nk + nv_dim;
        let blocks = ((total_n + 7) / 8).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                f,
                blocks, 1, 1, 128, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemv_nvfp4_qkv_kernel failed: {st}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dual_geglu_nvfp4(
        &mut self,
        d_x_f16: *const c_void, d_x_sc: *const c_void,
        wg_fp4: *const c_void, wg_sc: *const c_void, alpha_g: f32,
        wu_fp4: *const c_void, wu_sc: *const c_void, alpha_u: f32,
        d_y_fp4: *mut c_void, d_y_sc: *mut c_void, d_y_f16: *mut c_void,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= 8 && n % 16 == 0 && k % 64 == 0);
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        let f = if m <= 3 { nv.fn_dual_geglu_nvfp4_m1to3 } else { nv.fn_dual_geglu_nvfp4_m4to8 };
        ensure!(!f.is_null(), "Blackwell NVFP4 GEMV Dual-GeGLU unavailable");
        let (mut xf, mut xs) = (d_x_f16, d_x_sc);
        let (mut gf, mut gs, mut ag) = (wg_fp4, wg_sc, alpha_g);
        let (mut uf, mut us, mut au) = (wu_fp4, wu_sc, alpha_u);
        let (mut yf, mut ys, mut yf16) = (d_y_fp4, d_y_sc, d_y_f16);
        let (mut mi, mut ni, mut ki) = (m as i32, n as i32, k as i32);
        let mut p: [*mut c_void; 14] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut gf as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void, &mut ag as *mut _ as *mut c_void,
            &mut uf as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void, &mut au as *mut _ as *mut c_void,
            &mut yf as *mut _ as *mut c_void, &mut ys as *mut _ as *mut c_void, &mut yf16 as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let blocks = ((n + 15) / 16).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                f,
                blocks, 1, 1, 256, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_dual_geglu_nvfp4_kernel failed: {st}");
        Ok(())
    }

    /// Dispatch pre-quantized NVFP4 activations `(d_xfp4, d_xsc)` (+ optional `d_xf16`) -> `d_y`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_from_fp4_ex(
        &mut self,
        d_xfp4: *const c_void, d_xsc: *const c_void, d_xf16: *const c_void,
        d_w_fp4: *const c_void, d_w_sc: *const c_void, alpha: f32,
        d_y: *mut c_void, m: usize, n: usize, k: usize,
    ) -> Result<()> {
        if !d_xf16.is_null() && self.use_nvfp4_gemv(m) {
            if k >= 4096 || (n <= 512 && k >= 1024) {
                return self.gemv_nvfp4_w32(d_xf16, d_xsc, d_w_fp4, d_w_sc, d_y, m, n, k, alpha);
            } else {
                return self.gemv_nvfp4_w16(d_xf16, d_xsc, d_w_fp4, d_w_sc, d_y, m, n, k, alpha);
            }
        }
        if n < 4096 && k >= 4096 {
            let sk = if k >= 8192 { 4 } else { 2 };
            self.gemm_nvfp4_tc_splitk_m1to8(d_xfp4, d_xsc, d_w_fp4, d_w_sc, d_y, m, n, k, sk, alpha)
        } else {
            self.gemm_nvfp4_tc_m1to8(d_xfp4, d_xsc, d_w_fp4, d_w_sc, d_y, m, n, k, alpha)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_from_fp4(
        &mut self,
        d_xfp4: *const c_void, d_xsc: *const c_void,
        d_w_fp4: *const c_void, d_w_sc: *const c_void, alpha: f32,
        d_y: *mut c_void, m: usize, n: usize, k: usize,
    ) -> Result<()> {
        self.gemv_nvfp4_from_fp4_ex(d_xfp4, d_xsc, std::ptr::null(), d_w_fp4, d_w_sc, alpha, d_y, m, n, k)
    }

    /// High-level Blackwell NVFP4 GEMV/TC from Q8_1 activations (`M <= 8`, auto-selects coalesced GEMV vs TC!).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_from_q8(
        &mut self,
        d_x_q: *const c_void, d_x_ds: *const c_void,
        d_w_fp4: *const c_void, d_w_sc: *const c_void, alpha: f32,
        d_y: *mut c_void, m: usize, n: usize, k: usize,
    ) -> Result<()> {
        let (d_xfp4, d_xsc) = self.nvfp4_act_scratch_slot(0, m, k)?;
        let use_gv = self.use_nvfp4_gemv(m);
        let d_xf16 = if use_gv { self.nvfp4_act_f16_scratch_slot(0, m, k)? } else { std::ptr::null_mut() };
        self.quant_q8_to_nvfp4_ex(d_x_q, d_x_ds, d_xfp4, d_xsc, d_xf16, m, k)?;
        self.gemv_nvfp4_from_fp4_ex(d_xfp4, d_xsc, d_xf16, d_w_fp4, d_w_sc, alpha, d_y, m, n, k)
    }

    /// Single-Launch Fused Q+K+V projection in Blackwell NVFP4 (`quant X ONCE` + 1 fused GEMV/TC launch covering Q+K+V!).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_qkv_from_q8(
        &mut self,
        d_x_q: *const c_void, d_x_ds: *const c_void,
        dq_fp4: *const c_void, dq_sc: *const c_void, alpha_q: f32, nq: usize,
        dk_fp4: *const c_void, dk_sc: *const c_void, alpha_k: f32, nk: usize,
        dv_fp4: *const c_void, dv_sc: *const c_void, alpha_v: f32, nv_dim: usize,
        d_yq: *mut c_void, d_yk: *mut c_void, d_yv: *mut c_void,
        m: usize, k: usize,
    ) -> Result<()> {
        let (d_xfp4, d_xsc) = self.nvfp4_act_scratch_slot(0, m, k)?;
        let use_gv = self.use_nvfp4_gemv(m);
        let d_xf16 = if use_gv { self.nvfp4_act_f16_scratch_slot(0, m, k)? } else { std::ptr::null_mut() };
        self.quant_q8_to_nvfp4_ex(d_x_q, d_x_ds, d_xfp4, d_xsc, d_xf16, m, k)?;
        if use_gv {
            return self.gemv_nvfp4_qkv(
                d_xf16, d_xsc,
                dq_fp4, dq_sc, alpha_q, nq,
                dk_fp4, dk_sc, alpha_k, nk,
                dv_fp4, dv_sc, alpha_v, nv_dim,
                d_yq, d_yk, d_yv, m, k,
            );
        }
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_gemm_nvfp4_tc_qkv.is_null(), "Blackwell NVFP4 Fused QKV unavailable");
        let (mut xf, mut xs) = (d_xfp4 as *const c_void, d_xsc as *const c_void);
        let (mut qf, mut qs, mut aq, mut nqi) = (dq_fp4, dq_sc, alpha_q, nq as i32);
        let (mut kf, mut ks, mut ak, mut nki) = (dk_fp4, dk_sc, alpha_k, nk as i32);
        let (mut vf, mut vs, mut av, mut nvi) = (dv_fp4, dv_sc, alpha_v, nv_dim as i32);
        let (mut yq, mut yk, mut yv) = (d_yq, d_yk, d_yv);
        let (mut mi, mut ki) = (m as i32, k as i32);
        let mut p: [*mut c_void; 19] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut qf as *mut _ as *mut c_void, &mut qs as *mut _ as *mut c_void, &mut aq as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
            &mut kf as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void, &mut ak as *mut _ as *mut c_void, &mut nki as *mut _ as *mut c_void,
            &mut vf as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut av as *mut _ as *mut c_void, &mut nvi as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void, &mut yk as *mut _ as *mut c_void, &mut yv as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let total_warps = (nq + nk + nv_dim + 15) / 16;
        let blocks = ((total_warps + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemm_nvfp4_tc_qkv,
                blocks, 1, 1, 128, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemm_nvfp4_tc_qkv_m1to8_kernel failed: {st}");
        Ok(())
    }

    /// 1-launch Blackwell FP4 Tensor Core Dual Gate+Up -> GeGLU -> direct NVFP4 activation output.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8(
        &mut self,
        d_x_fp4: *const c_void, d_x_sc: *const c_void,
        wg_fp4: *const c_void, wg_sc: *const c_void, alpha_g: f32,
        wu_fp4: *const c_void, wu_sc: *const c_void, alpha_u: f32,
        d_y_fp4: *mut c_void, d_y_sc: *mut c_void,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC not loaded"))?;
        ensure!(!nv.fn_gemm_nvfp4_tc_dual_geglu_nvfp4.is_null(), "Blackwell NVFP4 Dual-GeGLU unavailable");
        let (mut xf, mut xs) = (d_x_fp4, d_x_sc);
        let (mut gf, mut gs, mut ag) = (wg_fp4, wg_sc, alpha_g);
        let (mut uf, mut us, mut au) = (wu_fp4, wu_sc, alpha_u);
        let (mut yf, mut ys) = (d_y_fp4, d_y_sc);
        let (mut mi, mut ni, mut ki) = (m as i32, n as i32, k as i32);
        let mut p: [*mut c_void; 13] = [
            &mut xf as *mut _ as *mut c_void, &mut xs as *mut _ as *mut c_void,
            &mut gf as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void, &mut ag as *mut _ as *mut c_void,
            &mut uf as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void, &mut au as *mut _ as *mut c_void,
            &mut yf as *mut _ as *mut c_void, &mut ys as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let warps = (n + 15) / 16;
        let blocks = ((warps + 3) / 4).max(1) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_gemm_nvfp4_tc_dual_geglu_nvfp4,
                blocks, 1, 1, 128, 1, 1, 0,
                self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        ensure!(st == 0, "quartz_gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8_kernel failed: {st}");
        Ok(())
    }

    /// Mega-Fused Blackwell NVFP4 MLP (`quant X -> fused Dual-GeGLU directly to NVFP4 -> down_proj`):
    /// 3 launches total (down from 8!) with ZERO `d_gate`/`d_up`/`Q8_1` intermediate DRAM traffic!
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nvfp4_mlp_fused_from_q8(
        &mut self,
        d_x_q: *const c_void, d_x_ds: *const c_void,
        wg_fp4: *const c_void, wg_sc: *const c_void, alpha_g: f32,
        wu_fp4: *const c_void, wu_sc: *const c_void, alpha_u: f32,
        wd_fp4: *const c_void, wd_sc: *const c_void, alpha_d: f32,
        d_y: *mut c_void, m: usize, d_model: usize, mlp_inter: usize,
    ) -> Result<()> {
        let (d_xfp4, d_xsc) = self.nvfp4_act_scratch_slot(0, m, d_model)?;
        let (d_mid_fp4, d_mid_sc) = self.nvfp4_act_scratch_slot(1, m, mlp_inter)?;
        let use_gv = self.use_nvfp4_gemv(m);
        if use_gv {
            let d_xf16 = self.nvfp4_act_f16_scratch_slot(0, m, d_model)?;
            let d_mid_f16 = self.nvfp4_act_f16_scratch_slot(1, m, mlp_inter)?;
            self.quant_q8_to_nvfp4_ex(d_x_q, d_x_ds, d_xfp4, d_xsc, d_xf16, m, d_model)?;
            self.dual_geglu_nvfp4(
                d_xf16, d_xsc, wg_fp4, wg_sc, alpha_g, wu_fp4, wu_sc, alpha_u,
                d_mid_fp4, d_mid_sc, d_mid_f16, m, mlp_inter, d_model,
            )?;
            return self.gemv_nvfp4_from_fp4_ex(d_mid_fp4, d_mid_sc, d_mid_f16, wd_fp4, wd_sc, alpha_d, d_y, m, d_model, mlp_inter);
        }
        self.quant_q8_to_nvfp4(d_x_q, d_x_ds, d_xfp4, d_xsc, m, d_model)?;
        self.gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8(
            d_xfp4, d_xsc, wg_fp4, wg_sc, alpha_g, wu_fp4, wu_sc, alpha_u,
            d_mid_fp4, d_mid_sc, m, mlp_inter, d_model,
        )?;
        self.gemv_nvfp4_from_fp4(d_mid_fp4, d_mid_sc, wd_fp4, wd_sc, alpha_d, d_y, m, d_model, mlp_inter)
    }

    /// Cache a compact `V_short` split-nibble Q4_0 shortlist slice of `lm_head` in VRAM (fits in L2 cache!).
    pub fn cached_shortlist_q4_0_split(
        &mut self,
        raw: &[u8],
        full_n: usize,
        k: usize,
        ids: &[u32],
    ) -> Result<(*mut c_void, *mut c_void)> {
        let v_short = ids.len();
        let pk_key = (raw.as_ptr() as usize ^ 0x5101_0001, v_short * k);
        let sc_key = (raw.as_ptr() as usize ^ 0x5101_0002, v_short * k);
        if let (Some(&d_pk), Some(&d_sc)) = (
            self.guard.weight_cache_raw.get(&pk_key),
            self.guard.weight_cache_raw.get(&sc_key),
        ) {
            return Ok((d_pk, d_sc));
        }
        let nb = k / Q4_0_GROUP_SIZE;
        let row_bytes = nb * Q4_0_BLOCK_BYTES;
        let pk_row_bytes = k / 2;
        let mut pk_buf = vec![0u8; v_short * pk_row_bytes];
        let mut sc_buf = vec![0u16; v_short * nb];
        let pk_addr = pk_buf.as_mut_ptr() as usize;
        let sc_addr = sc_buf.as_mut_ptr() as usize;
        let chunk = 512usize;
        let n_ch = (v_short + chunk - 1) / chunk;
        pool::parallel_for(n_ch, |ci| {
            let s0 = ci * chunk;
            let s1 = (s0 + chunk).min(v_short);
            for si in s0..s1 {
                let r = (ids[si] as usize).min(full_n - 1);
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let dst_pk = unsafe { std::slice::from_raw_parts_mut((pk_addr as *mut u8).add(si * pk_row_bytes), pk_row_bytes) };
                let dst_sc = unsafe { std::slice::from_raw_parts_mut((sc_addr as *mut u16).add(si * nb), nb) };
                for b in 0..nb {
                    let off = b * Q4_0_BLOCK_BYTES;
                    dst_sc[b] = u16::from_le_bytes([row[off], row[off + 1]]);
                    // Split-nibble layout matching `cached_q4_0_split`: lo = elem 0..15, hi = elem 16..31!
                    let q_src = &row[off + 2..off + 18];
                    let q_dst = &mut dst_pk[b * 16..(b + 1) * 16];
                    for p in 0..8 {
                        let a0 = q_src[p] & 0x0F;
                        let a1 = (q_src[p] >> 4) & 0x0F;
                        let b0 = q_src[8 + p] & 0x0F;
                        let b1 = (q_src[8 + p] >> 4) & 0x0F;
                        q_dst[2 * p] = a0 | (b0 << 4);
                        q_dst[2 * p + 1] = a1 | (b1 << 4);
                    }
                }
            }
        });
        let sc_bytes = unsafe { std::slice::from_raw_parts(sc_buf.as_ptr() as *const u8, sc_buf.len() * 2) };
        let d_pk = self.cached_raw_bytes(pk_key, &pk_buf)?;
        let d_sc = self.cached_raw_bytes(sc_key, sc_bytes)?;
        Ok((d_pk, d_sc))
    }

    /// Cache a compact `V_short` INT8 shortlist slice of `lm_head` in VRAM (fits in L2 cache!).
    pub fn cached_shortlist_q8(
        &mut self,
        data: &[i8],
        scales: &[f32],
        full_n: usize,
        k: usize,
        ids: &[u32],
    ) -> Result<(*mut c_void, *mut c_void)> {
        let v_short = ids.len();
        let d_key = (data.as_ptr() as usize ^ 0x5102_0001, v_short * k);
        let s_key = (scales.as_ptr() as usize ^ 0x5102_0002, v_short * 4);
        if let (Some(&d_q8), Some(&d_sc)) = (
            self.guard.weight_cache_raw.get(&d_key),
            self.guard.weight_cache_f32.get(&s_key),
        ) {
            return Ok((d_q8, d_sc));
        }
        let mut dst_q8 = vec![0i8; v_short * k];
        let mut dst_sc = vec![0.0f32; v_short];
        let d_addr = dst_q8.as_mut_ptr() as usize;
        let s_addr = dst_sc.as_mut_ptr() as usize;
        let chunk = 512usize;
        let n_ch = (v_short + chunk - 1) / chunk;
        pool::parallel_for(n_ch, |ci| {
            let s0 = ci * chunk;
            let s1 = (s0 + chunk).min(v_short);
            for si in s0..s1 {
                let r = (ids[si] as usize).min(full_n - 1);
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr().add(r * k), (d_addr as *mut i8).add(si * k), k);
                    *(s_addr as *mut f32).add(si) = scales[r];
                }
            }
        });
        let q8_bytes = unsafe { std::slice::from_raw_parts(dst_q8.as_ptr() as *const u8, dst_q8.len()) };
        let d_q8 = self.cached_raw_bytes(d_key, q8_bytes)?;
        let d_sc = self.cached_f32(s_key, &dst_sc)?;
        Ok((d_q8, d_sc))
    }

    pub fn cached_u32(&mut self, ids: &[u32]) -> Result<*mut c_void> {
        let key = (ids.as_ptr() as usize ^ 0x5103_0001, ids.len() * 4);
        let bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) };
        self.cached_raw_bytes(key, bytes)
    }

    pub fn mega_num_ctas(&self, is_q4: bool, is_m1: bool) -> usize {
        let Some(nv) = self.guard.nvrtc.as_ref() else {
            return 0;
        };
        match (is_q4, is_m1) {
            (true, true) => nv.mega_ctas_q4_0_m1 as usize,
            (true, false) => nv.mega_ctas_q4_0_m1to4 as usize,
            (false, true) => nv.mega_ctas_q8_m1 as usize,
            (false, false) => nv.mega_ctas_q8_m1to4 as usize,
        }
    }

    pub fn launch_decode_megakernel(
        &mut self,
        is_q4: bool,
        is_m1: bool,
        args: &crate::cuda_megakernel::MegaDecodeArgs,
    ) -> Result<()> {
        let nv = self.guard.nvrtc.as_ref().ok_or_else(|| anyhow!("NVRTC unavailable"))?;
        let (func, num_ctas) = match (is_q4, is_m1) {
            (true, true) => (nv.fn_mega_q4_0_m1, nv.mega_ctas_q4_0_m1),
            (true, false) => (nv.fn_mega_q4_0_m1to4, nv.mega_ctas_q4_0_m1to4),
            (false, true) => (nv.fn_mega_q8_m1, nv.mega_ctas_q8_m1),
            (false, false) => (nv.fn_mega_q8_m1to4, nv.mega_ctas_q8_m1to4),
        };
        ensure!(num_ctas > 0, "Persistent megakernel occupancy unavailable (num_ctas=0)");
        let mut args_copy = *args;
        let mut params: [*mut c_void; 1] = [&mut args_copy as *mut _ as *mut c_void];
        let st = if let Some(launch_coop) = nv.cu_launch_coop_kernel {
            unsafe {
                launch_coop(
                    func,
                    num_ctas,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                )
            }
        } else {
            unsafe {
                (nv.cu_launch_kernel)(
                    func,
                    num_ctas,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            }
        };
        ensure!(st == 0, "quartz_decode_megakernel launch failed: {st}");
        Ok(())
    }
}

pub struct CudaBackend {
    inner: Mutex<CudaInner>,
    nvrtc_ready: bool,
}

impl CudaBackend {
    pub fn try_new() -> Result<Self> {
        unsafe {
            let cudart = Library::new("libcudart.so.13")
                .or_else(|_| Library::new("libcudart.so.12"))
                .or_else(|_| Library::new("libcudart.so"))
                .map_err(|e| anyhow!("Failed to load libcudart: {e}"))?;
            let cublas = Library::new("libcublas.so.13")
                .or_else(|_| Library::new("libcublas.so.12"))
                .or_else(|_| Library::new("libcublas.so"))
                .map_err(|e| anyhow!("Failed to load libcublas: {e}"))?;

            let cuda_malloc: CudaMallocFn = *cudart.get::<CudaMallocFn>(b"cudaMalloc\0")?;
            let cuda_free: CudaFreeFn = *cudart.get::<CudaFreeFn>(b"cudaFree\0")?;
            let cuda_memcpy: CudaMemcpyFn = *cudart.get::<CudaMemcpyFn>(b"cudaMemcpy\0")?;
            let cuda_set_device: CudaSetDeviceFn = *cudart.get::<CudaSetDeviceFn>(b"cudaSetDevice\0")?;
            let cuda_device_sync: CudaDeviceSyncFn = *cudart.get::<CudaDeviceSyncFn>(b"cudaDeviceSynchronize\0")?;
            let cublas_create: Symbol<CublasCreateFn> = cublas.get(b"cublasCreate_v2\0")?;
            let cublas_destroy: CublasDestroyFn = *cublas.get::<CublasDestroyFn>(b"cublasDestroy_v2\0")?;
            let cublas_sgemm: CublasSgemmFn = *cublas.get::<CublasSgemmFn>(b"cublasSgemm_v2\0")?;
            let cublas_gemm_ex: Option<CublasGemmExFn> = cublas.get::<CublasGemmExFn>(b"cublasGemmEx\0").ok().map(|s| *s);
            let cublas_set_stream: Option<CublasSetStreamFn> = cublas.get::<CublasSetStreamFn>(b"cublasSetStream_v2\0").ok().map(|s| *s);

            // Bind primary CUDA context before cuBLAS / NVRTC module loading
            cuda_set_device(0);
            cuda_free(std::ptr::null_mut());

            let mut handle: *mut c_void = std::ptr::null_mut();
            let st = cublas_create(&mut handle);
            ensure!(st == 0 && !handle.is_null(), "cublasCreate_v2 failed with status {st}");

            let nvrtc = match NvrtcKernels::try_compile() {
                Ok(k) => Some(k),
                Err(e) => {
                    eprintln!("[sift-cuda] NVRTC unavailable (falling back to cuBLAS-only GEMM): {e}");
                    None
                }
            };
            let nvrtc_ready = nvrtc.is_some();

            Ok(Self {
                nvrtc_ready,
                inner: Mutex::new(CudaInner {
                    _cudart: cudart,
                    _cublas: cublas,
                    handle,
                    cuda_malloc,
                    cuda_free,
                    cuda_memcpy,
                    cuda_set_device,
                    cuda_device_sync,
                    cublas_destroy,
                    cublas_sgemm,
                    cublas_gemm_ex,
                    cublas_set_stream,
                    nvrtc,
                    weight_cache_f16: HashMap::new(),
                    weight_cache_f32: HashMap::new(),
                    weight_cache_raw: HashMap::new(),
                    d_a: std::ptr::null_mut(),
                    cap_a: 0,
                    d_b_scratch: std::ptr::null_mut(),
                    cap_b_scratch: 0,
                    d_c: std::ptr::null_mut(),
                    cap_c: 0,
                    d_arena: std::ptr::null_mut(),
                    cap_arena: 0,
                    host_a_f16: Vec::new(),
                    use_fast_16f: true,
                }),
            })
        }
    }

    pub fn has_nvrtc(&self) -> bool {
        self.nvrtc_ready
    }

    pub fn lock_session(&self) -> Result<CudaSession<'_>> {
        let guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        // Ensure active primary CUDA context on the calling worker thread (essential for Axum multi-threading)
        unsafe { (guard.cuda_set_device)(0) };
        Ok(CudaSession {
            guard,
            stream: std::ptr::null_mut(),
        })
    }
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        if self.nvrtc_ready {
            "cuda-nvrtc-resident"
        } else {
            "cuda-cublas-fp16tc"
        }
    }

    fn as_cuda(&self) -> Option<&CudaBackend> {
        Some(self)
    }

    fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = if n * k >= 65_536 {
            Some((b.as_ptr() as usize, n * k * 4))
        } else {
            None
        };
        unsafe { guard.run_cached_sgemm(key, m, n, k, a, b, c) }
    }

    fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b_f16.len() >= n * k && c.len() >= m * n);
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = (b_f16.as_ptr() as usize, n * k * 2);
        unsafe { guard.run_cached_f16_tensor_gemm(key, m, n, k, a, Vec::new, Some(b_f16), c) }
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
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = (b_q8.as_ptr() as usize, n * k);
        unsafe {
            guard.run_cached_f16_tensor_gemm(
                key,
                m,
                n,
                k,
                a,
                || dequant_q8_to_f16_bits(n, k, b_q8, scales),
                None,
                c,
            )
        }
    }

    fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()> {
        let blocks = (k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
        let row_bytes = blocks * Q4_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_q4.len() >= n * row_bytes && c.len() >= m * n);
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = (b_q4.as_ptr() as usize, n * row_bytes);
        unsafe {
            guard.run_cached_f16_tensor_gemm(
                key,
                m,
                n,
                k,
                a,
                || dequant_q4_0_to_f16_bits(n, k, b_q4),
                None,
                c,
            )
        }
    }

    fn gemm_q3_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q3: &[u8], c: &mut [f32]) -> Result<()> {
        let blocks = (k + crate::Q3_0_GROUP_SIZE - 1) / crate::Q3_0_GROUP_SIZE;
        let row_bytes = blocks * crate::Q3_0_BLOCK_BYTES;
        ensure!(a.len() >= m * k && b_q3.len() >= n * row_bytes && c.len() >= m * n);
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = (b_q3.as_ptr() as usize, n * row_bytes);
        unsafe {
            guard.run_cached_f16_tensor_gemm(
                key,
                m,
                n,
                k,
                a,
                || dequant_q3_0_to_f16_bits(n, k, b_q3),
                None,
                c,
            )
        }
    }

    fn gemm_nvfp4(&self, m: usize, n: usize, k: usize, a: &[f32], b_nvfp4: &[u8], c: &mut [f32]) -> Result<()> {
        let need = n * (k / 2) + n * (k / 16) + 4;
        ensure!(a.len() >= m * k && b_nvfp4.len() >= need && c.len() >= m * n);
        let mut guard = self.inner.lock().map_err(|_| anyhow!("CUDA mutex poisoned"))?;
        unsafe { (guard.cuda_set_device)(0) };
        let key = (b_nvfp4.as_ptr() as usize, need);
        unsafe {
            guard.run_cached_f16_tensor_gemm(
                key,
                m,
                n,
                k,
                a,
                || dequant_nvfp4_to_f16_bits(n, k, b_nvfp4),
                None,
                c,
            )
        }
    }
}

pub fn dequant_nvfp4_to_f16_bits(n: usize, k: usize, raw: &[u8]) -> Vec<u16> {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let fp4_bytes = n * (k / 2);
    let sc_bytes = n * (k / 16);
    let g_off = fp4_bytes + sc_bytes;
    let alpha = f32::from_le_bytes([raw[g_off], raw[g_off + 1], raw[g_off + 2], raw[g_off + 3]]);
    let fp4 = &raw[..fp4_bytes];
    let scs = &raw[fp4_bytes..g_off];
    let nb16 = k / 16;
    let mut b_f16 = vec![0u16; n * k];
    let b_addr = b_f16.as_mut_ptr() as usize;
    let chunk = 64usize;
    let n_chunks = (n + chunk - 1) / chunk;
    pool::parallel_for(n_chunks, |ci| {
        let j0 = ci * chunk;
        let j1 = (j0 + chunk).min(n);
        for j in j0..j1 {
            let r_fp4 = &fp4[j * (k / 2)..(j + 1) * (k / 2)];
            let r_sc = &scs[j * nb16..(j + 1) * nb16];
            let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut u16).add(j * k), k) };
            for b in 0..nb16 {
                let s_u8 = r_sc[b];
                let exp = ((s_u8 >> 3) & 0xF) as i32;
                let mant = (s_u8 & 0x7) as f32;
                let sf = if exp == 0 { mant * (1.0 / 512.0) } else { (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7) };
                let s = sf * alpha;
                let base_c = b * 16;
                for p in 0..8 {
                    let byte = r_fp4[b * 8 + p];
                    dst[base_c + p * 2] = f16::from_f32(LUT[(byte & 0xF) as usize] * s).to_bits();
                    dst[base_c + p * 2 + 1] = f16::from_f32(LUT[((byte >> 4) & 0xF) as usize] * s).to_bits();
                }
            }
        }
    });
    b_f16
}

pub fn dequant_q8_to_f16_bits(n: usize, k: usize, b_q8: &[i8], scales: &[f32]) -> Vec<u16> {
    let mut b_f16 = vec![0u16; n * k];
    let b_addr = b_f16.as_mut_ptr() as usize;
    let chunk = 64usize;
    let n_chunks = (n + chunk - 1) / chunk;
    pool::parallel_for(n_chunks, |ci| {
        let j0 = ci * chunk;
        let j1 = (j0 + chunk).min(n);
        for j in j0..j1 {
            let s = scales[j];
            let src = &b_q8[j * k..(j + 1) * k];
            let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut u16).add(j * k), k) };
            for p in 0..k {
                dst[p] = f16::from_f32((src[p] as f32) * s).to_bits();
            }
        }
    });
    b_f16
}

pub fn dequant_q4_0_to_f16_bits(n: usize, k: usize, b_q4: &[u8]) -> Vec<u16> {
    let blocks = (k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
    let row_bytes = blocks * Q4_0_BLOCK_BYTES;
    let mut b_f16 = vec![0u16; n * k];
    let b_addr = b_f16.as_mut_ptr() as usize;
    let chunk = 64usize;
    let n_chunks = (n + chunk - 1) / chunk;
    pool::parallel_for(n_chunks, |ci| {
        let j0 = ci * chunk;
        let j1 = (j0 + chunk).min(n);
        for j in j0..j1 {
            let src = &b_q4[j * row_bytes..(j + 1) * row_bytes];
            let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut u16).add(j * k), k) };
            for blk in 0..blocks {
                let off = blk * Q4_0_BLOCK_BYTES;
                let s = f16::from_le_bytes([src[off], src[off + 1]]).to_f32();
                let base = blk * Q4_0_GROUP_SIZE;
                for p in 0..16 {
                    let byte = src[off + 2 + p];
                    let c0 = base + 2 * p;
                    if c0 < k {
                        dst[c0] = f16::from_f32(((byte & 0x0F) as i32 - 8) as f32 * s).to_bits();
                    }
                    if c0 + 1 < k {
                        dst[c0 + 1] = f16::from_f32((((byte >> 4) & 0x0F) as i32 - 8) as f32 * s).to_bits();
                    }
                }
            }
        }
    });
    b_f16
}

pub fn dequant_q3_0_to_f16_bits(n: usize, k: usize, b_q3: &[u8]) -> Vec<u16> {
    let blocks = (k + crate::Q3_0_GROUP_SIZE - 1) / crate::Q3_0_GROUP_SIZE;
    let row_bytes = blocks * crate::Q3_0_BLOCK_BYTES;
    let mut b_f16 = vec![0u16; n * k];
    let b_addr = b_f16.as_mut_ptr() as usize;
    let chunk = 64usize;
    let n_chunks = (n + chunk - 1) / chunk;
    pool::parallel_for(n_chunks, |ci| {
        let j0 = ci * chunk;
        let j1 = (j0 + chunk).min(n);
        for j in j0..j1 {
            let src = &b_q3[j * row_bytes..(j + 1) * row_bytes];
            let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut u16).add(j * k), k) };
            for blk in 0..blocks {
                let off = blk * crate::Q3_0_BLOCK_BYTES;
                let s = f16::from_le_bytes([src[off], src[off + 1]]).to_f32();
                let lo = &src[off + 2..off + 10];
                let hi = u32::from_le_bytes([src[off + 10], src[off + 11], src[off + 12], src[off + 13]]);
                let base = blk * crate::Q3_0_GROUP_SIZE;
                for p in 0..32 {
                    let c = base + p;
                    if c < k {
                        let lo2 = (lo[p >> 2] >> ((p & 3) * 2)) & 3;
                        let hi1 = ((hi >> p) & 1) as u8;
                        let q = (lo2 | (hi1 << 2)) as i32 - 4;
                        dst[c] = f16::from_f32((q as f32) * s).to_bits();
                    }
                }
            }
        }
    });
    b_f16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blackwell_nvfp4_tc_bit_exact() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let mut sess = cuda.lock_session().unwrap();
        if !sess.has_blackwell_nvfp4() {
            return;
        }
        let (m, n, k) = (8usize, 64usize, 256usize);
        let lut: [f32; 15] = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut x = vec![0.0f32; m * k];
        let mut w = vec![0.0f32; n * k];
        for r in 0..m {
            let rsc = [1.0f32, 2.0, 0.5, 4.0, 1.0, 2.0, 0.5, 1.0][r];
            for c in 0..k {
                let v = if c % 16 == 0 { 6.0 } else { lut[(r * 31 + c * 17 + 5) % lut.len()] };
                x[r * k + c] = v * rsc;
            }
        }
        for r in 0..n {
            let rsc = if r % 2 == 0 { 1.0f32 } else { 2.0 };
            for c in 0..k {
                let v = if c % 16 == 0 { 6.0 } else { lut[(r * 19 + c * 23 + 3) % lut.len()] };
                w[r * k + c] = v * rsc;
            }
        }
        let d_x = sess.alloc_f32(m * k).unwrap();
        let d_w = sess.alloc_f32(n * k).unwrap();
        let d_xfp4 = sess.alloc_bytes(m * (k / 2)).unwrap();
        let d_xsc = sess.alloc_bytes(m * (k / 16)).unwrap();
        let d_wfp4 = sess.alloc_bytes(n * (k / 2)).unwrap();
        let d_wsc = sess.alloc_bytes(n * (k / 16)).unwrap();
        let d_y = sess.alloc_f32(m * n).unwrap();
        sess.copy_h2d_f32(d_x, &x).unwrap();
        sess.copy_h2d_f32(d_w, &w).unwrap();
        sess.quant_f32_to_nvfp4(d_x, d_xfp4, d_xsc, m, k).unwrap();
        sess.quant_f32_to_nvfp4(d_w, d_wfp4, d_wsc, n, k).unwrap();
        sess.gemm_nvfp4_tc_m1to8(d_xfp4, d_xsc, d_wfp4, d_wsc, d_y, m, n, k, 1.0).unwrap();
        let mut y = vec![0.0f32; m * n];
        sess.copy_d2h_f32(&mut y, d_y).unwrap();
        for p in [d_x, d_w, d_xfp4, d_xsc, d_wfp4, d_wsc, d_y] {
            sess.free(p);
        }
        let mut max_err = 0.0f32;
        for r in 0..m {
            for j in 0..n {
                let mut ref_v = 0.0f32;
                for c in 0..k {
                    ref_v += x[r * k + c] * w[j * k + c];
                }
                max_err = max_err.max((y[r * n + j] - ref_v).abs());
            }
        }
        assert!(max_err < 1e-4, "Blackwell NVFP4 TC mismatch: max_err={max_err}");

        // Also verify Split-K (split_k=4) bit-exact match + benchmark `MLP down` (2560 x 10240, M=8)!
        let d_x2 = sess.alloc_f32(m * k).unwrap();
        let d_w2 = sess.alloc_f32(n * k).unwrap();
        let d_xf2 = sess.alloc_bytes(m * (k / 2)).unwrap();
        let d_xs2 = sess.alloc_bytes(m * (k / 16)).unwrap();
        let d_wf2 = sess.alloc_bytes(n * (k / 2)).unwrap();
        let d_ws2 = sess.alloc_bytes(n * (k / 16)).unwrap();
        let d_y2 = sess.alloc_f32(m * n).unwrap();
        sess.copy_h2d_f32(d_x2, &x).unwrap();
        sess.copy_h2d_f32(d_w2, &w).unwrap();
        sess.quant_f32_to_nvfp4(d_x2, d_xf2, d_xs2, m, k).unwrap();
        sess.quant_f32_to_nvfp4(d_w2, d_wf2, d_ws2, n, k).unwrap();
        sess.gemm_nvfp4_tc_splitk_m1to8(d_xf2, d_xs2, d_wf2, d_ws2, d_y2, m, n, k, 4, 1.0).unwrap();
        let mut y_sk = vec![0.0f32; m * n];
        sess.copy_d2h_f32(&mut y_sk, d_y2).unwrap();
        for p in [d_x2, d_w2, d_xf2, d_xs2, d_wf2, d_ws2, d_y2] {
            sess.free(p);
        }
        let mut sk_err = 0.0f32;
        for i in 0..y.len() {
            sk_err = sk_err.max((y_sk[i] - y[i]).abs());
        }
        assert!(sk_err < 1e-4, "Blackwell NVFP4 Split-K mismatch: sk_err={sk_err}");

        // Verify Mega-Fused Dual Gate+Up -> GeGLU -> Direct NVFP4 Quantization kernel (M=1 and M=8)
        for &m_test in &[1usize, 8usize] {
            let (n_inter, k_hid, n_out) = (128usize, 256usize, 64usize);
            let mut x_h = vec![0.0f32; m_test * k_hid];
            let mut wg_h = vec![0.0f32; n_inter * k_hid];
            let mut wu_h = vec![0.0f32; n_inter * k_hid];
            let mut wd_h = vec![0.0f32; n_out * n_inter];
            for i in 0..x_h.len() {
                x_h[i] = (((i * 17 + 5) % 41) as f32 - 20.0) * 0.03;
            }
            for i in 0..wg_h.len() {
                wg_h[i] = (((i * 23 + 7) % 37) as f32 - 18.0) * 0.025;
            }
            for i in 0..wu_h.len() {
                wu_h[i] = (((i * 29 + 11) % 31) as f32 - 15.0) * 0.025;
            }
            for i in 0..wd_h.len() {
                wd_h[i] = (((i * 13 + 3) % 29) as f32 - 14.0) * 0.025;
            }
            let d_xh = sess.alloc_f32(x_h.len()).unwrap();
            let d_wgh = sess.alloc_f32(wg_h.len()).unwrap();
            let d_wuh = sess.alloc_f32(wu_h.len()).unwrap();
            let d_wdh = sess.alloc_f32(wd_h.len()).unwrap();
            let d_xf = sess.alloc_bytes(m_test * (k_hid / 2)).unwrap();
            let d_xs = sess.alloc_bytes(m_test * (k_hid / 16)).unwrap();
            let d_wgf = sess.alloc_bytes(n_inter * (k_hid / 2)).unwrap();
            let d_wgs = sess.alloc_bytes(n_inter * (k_hid / 16)).unwrap();
            let d_wuf = sess.alloc_bytes(n_inter * (k_hid / 2)).unwrap();
            let d_wus = sess.alloc_bytes(n_inter * (k_hid / 16)).unwrap();
            let d_wdf = sess.alloc_bytes(n_out * (n_inter / 2)).unwrap();
            let d_wds = sess.alloc_bytes(n_out * (n_inter / 16)).unwrap();
            let d_g = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_u = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_ref_af = sess.alloc_bytes(m_test * (n_inter / 2)).unwrap();
            let d_ref_as = sess.alloc_bytes(m_test * (n_inter / 16)).unwrap();
            let d_fus_af = sess.alloc_bytes(m_test * (n_inter / 2)).unwrap();
            let d_fus_as = sess.alloc_bytes(m_test * (n_inter / 16)).unwrap();
            let d_y_ref = sess.alloc_f32(m_test * n_out).unwrap();
            let d_y_fus = sess.alloc_f32(m_test * n_out).unwrap();

            sess.copy_h2d_f32(d_xh, &x_h).unwrap();
            sess.copy_h2d_f32(d_wgh, &wg_h).unwrap();
            sess.copy_h2d_f32(d_wuh, &wu_h).unwrap();
            sess.copy_h2d_f32(d_wdh, &wd_h).unwrap();
            sess.quant_f32_to_nvfp4(d_xh, d_xf, d_xs, m_test, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wgh, d_wgf, d_wgs, n_inter, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wuh, d_wuf, d_wus, n_inter, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wdh, d_wdf, d_wds, n_out, n_inter).unwrap();

            // Reference: separate gate + up + geglu_tanh_inplace + quant_f32_to_nvfp4 + down
            sess.gemm_nvfp4_tc_m1to8(d_xf, d_xs, d_wgf, d_wgs, d_g, m_test, n_inter, k_hid, 0.75).unwrap();
            sess.gemm_nvfp4_tc_m1to8(d_xf, d_xs, d_wuf, d_wus, d_u, m_test, n_inter, k_hid, 1.25).unwrap();
            sess.geglu_tanh_inplace(d_g, d_u, m_test * n_inter).unwrap();
            sess.quant_f32_to_nvfp4(d_g, d_ref_af, d_ref_as, m_test, n_inter).unwrap();
            sess.gemm_nvfp4_tc_m1to8(d_ref_af, d_ref_as, d_wdf, d_wds, d_y_ref, m_test, n_out, n_inter, 0.9).unwrap();

            // Mega-fused: 1 dual gate+up+GeGLU+NVFP4 quant launch + down
            sess.gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8(
                d_xf, d_xs, d_wgf, d_wgs, 0.75, d_wuf, d_wus, 1.25,
                d_fus_af, d_fus_as, m_test, n_inter, k_hid,
            ).unwrap();
            sess.gemm_nvfp4_tc_m1to8(d_fus_af, d_fus_as, d_wdf, d_wds, d_y_fus, m_test, n_out, n_inter, 0.9).unwrap();

            let mut y_ref = vec![0.0f32; m_test * n_out];
            let mut y_fus = vec![0.0f32; m_test * n_out];
            sess.copy_d2h_f32(&mut y_ref, d_y_ref).unwrap();
            sess.copy_d2h_f32(&mut y_fus, d_y_fus).unwrap();
            for p in [
                d_xh, d_wgh, d_wuh, d_wdh, d_xf, d_xs, d_wgf, d_wgs, d_wuf, d_wus, d_wdf, d_wds,
                d_g, d_u, d_ref_af, d_ref_as, d_fus_af, d_fus_as, d_y_ref, d_y_fus,
            ] {
                sess.free(p);
            }
            let mut fus_err = 0.0f32;
            for i in 0..y_ref.len() {
                fus_err = fus_err.max((y_fus[i] - y_ref[i]).abs());
            }
            assert!(fus_err < 1e-3, "Blackwell NVFP4 Dual-GeGLU fused mismatch (M={m_test}): fus_err={fus_err}");
        }

        // Verify Bandwidth-Bound M=1..8 NVFP4 GEMV kernels (w16, w32, QKV, Dual-GeGLU) vs TC reference!
        for &m_test in &[1usize, 2usize, 3usize, 4usize, 8usize] {
            let (n_inter, k_hid, n_out) = (128usize, 256usize, 64usize);
            let mut x_h = vec![0.0f32; m_test * k_hid];
            let mut wg_h = vec![0.0f32; n_inter * k_hid];
            let mut wu_h = vec![0.0f32; n_inter * k_hid];
            let mut wd_h = vec![0.0f32; n_out * n_inter];
            for i in 0..x_h.len() {
                x_h[i] = (((i * 17 + 5) % 41) as f32 - 20.0) * 0.03;
            }
            for i in 0..wg_h.len() {
                wg_h[i] = (((i * 23 + 7) % 37) as f32 - 18.0) * 0.025;
            }
            for i in 0..wu_h.len() {
                wu_h[i] = (((i * 29 + 11) % 31) as f32 - 15.0) * 0.025;
            }
            for i in 0..wd_h.len() {
                wd_h[i] = (((i * 13 + 3) % 29) as f32 - 14.0) * 0.025;
            }
            let d_xh = sess.alloc_f32(x_h.len()).unwrap();
            let d_wgh = sess.alloc_f32(wg_h.len()).unwrap();
            let d_wuh = sess.alloc_f32(wu_h.len()).unwrap();
            let d_wdh = sess.alloc_f32(wd_h.len()).unwrap();
            let d_xf = sess.alloc_bytes(m_test * (k_hid / 2)).unwrap();
            let d_xs = sess.alloc_bytes(m_test * (k_hid / 16)).unwrap();
            let d_xf16 = sess.alloc_bytes(m_test * k_hid * 2).unwrap();
            let d_wgf = sess.alloc_bytes(n_inter * (k_hid / 2)).unwrap();
            let d_wgs = sess.alloc_bytes(n_inter * (k_hid / 16)).unwrap();
            let d_wuf = sess.alloc_bytes(n_inter * (k_hid / 2)).unwrap();
            let d_wus = sess.alloc_bytes(n_inter * (k_hid / 16)).unwrap();
            let d_wdf = sess.alloc_bytes(n_out * (n_inter / 2)).unwrap();
            let d_wds = sess.alloc_bytes(n_out * (n_inter / 16)).unwrap();
            let d_tc = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_w16 = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_w32 = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_yq = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_yk = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_yv = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_tc_k = sess.alloc_f32(m_test * n_inter).unwrap();
            let d_mid_tc_f = sess.alloc_bytes(m_test * (n_inter / 2)).unwrap();
            let d_mid_tc_s = sess.alloc_bytes(m_test * (n_inter / 16)).unwrap();
            let d_mid_gv_f = sess.alloc_bytes(m_test * (n_inter / 2)).unwrap();
            let d_mid_gv_s = sess.alloc_bytes(m_test * (n_inter / 16)).unwrap();
            let d_mid_gv_f16 = sess.alloc_bytes(m_test * n_inter * 2).unwrap();
            let d_out_tc = sess.alloc_f32(m_test * n_out).unwrap();
            let d_out_gv = sess.alloc_f32(m_test * n_out).unwrap();

            sess.copy_h2d_f32(d_xh, &x_h).unwrap();
            sess.copy_h2d_f32(d_wgh, &wg_h).unwrap();
            sess.copy_h2d_f32(d_wuh, &wu_h).unwrap();
            sess.copy_h2d_f32(d_wdh, &wd_h).unwrap();
            sess.quant_f32_to_nvfp4_ex(d_xh, d_xf, d_xs, d_xf16, m_test, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wgh, d_wgf, d_wgs, n_inter, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wuh, d_wuf, d_wus, n_inter, k_hid).unwrap();
            sess.quant_f32_to_nvfp4(d_wdh, d_wdf, d_wds, n_out, n_inter).unwrap();

            // 1. w16 & w32 GEMV vs TC
            sess.gemm_nvfp4_tc_m1to8(d_xf, d_xs, d_wgf, d_wgs, d_tc, m_test, n_inter, k_hid, 0.75).unwrap();
            sess.gemv_nvfp4_w16(d_xf16, d_xs, d_wgf, d_wgs, d_w16, m_test, n_inter, k_hid, 0.75).unwrap();
            sess.gemv_nvfp4_w32(d_xf16, d_xs, d_wgf, d_wgs, d_w32, m_test, n_inter, k_hid, 0.75).unwrap();
            // 2. Fused QKV GEMV vs TC
            sess.gemm_nvfp4_tc_m1to8(d_xf, d_xs, d_wuf, d_wus, d_tc_k, m_test, n_inter, k_hid, 1.25).unwrap();
            sess.gemv_nvfp4_qkv(
                d_xf16, d_xs,
                d_wgf, d_wgs, 0.75, n_inter,
                d_wuf, d_wus, 1.25, n_inter,
                d_wgf, d_wgs, 0.75, n_inter,
                d_yq, d_yk, d_yv, m_test, k_hid,
            ).unwrap();
            // 3. Fused Dual-GeGLU + Down GEMV vs TC
            sess.gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8(
                d_xf, d_xs, d_wgf, d_wgs, 0.75, d_wuf, d_wus, 1.25,
                d_mid_tc_f, d_mid_tc_s, m_test, n_inter, k_hid,
            ).unwrap();
            sess.gemm_nvfp4_tc_m1to8(d_mid_tc_f, d_mid_tc_s, d_wdf, d_wds, d_out_tc, m_test, n_out, n_inter, 0.9).unwrap();
            sess.dual_geglu_nvfp4(
                d_xf16, d_xs, d_wgf, d_wgs, 0.75, d_wuf, d_wus, 1.25,
                d_mid_gv_f, d_mid_gv_s, d_mid_gv_f16, m_test, n_inter, k_hid,
            ).unwrap();
            sess.gemv_nvfp4_w32(d_mid_gv_f16, d_mid_gv_s, d_wdf, d_wds, d_out_gv, m_test, n_out, n_inter, 0.9).unwrap();

            let mut h_tc = vec![0.0f32; m_test * n_inter];
            let mut h_w16 = vec![0.0f32; m_test * n_inter];
            let mut h_w32 = vec![0.0f32; m_test * n_inter];
            let mut h_yq = vec![0.0f32; m_test * n_inter];
            let mut h_yk = vec![0.0f32; m_test * n_inter];
            let mut h_yv = vec![0.0f32; m_test * n_inter];
            let mut h_tck = vec![0.0f32; m_test * n_inter];
            let mut h_otc = vec![0.0f32; m_test * n_out];
            let mut h_ogv = vec![0.0f32; m_test * n_out];
            sess.copy_d2h_f32(&mut h_tc, d_tc).unwrap();
            sess.copy_d2h_f32(&mut h_w16, d_w16).unwrap();
            sess.copy_d2h_f32(&mut h_w32, d_w32).unwrap();
            sess.copy_d2h_f32(&mut h_yq, d_yq).unwrap();
            sess.copy_d2h_f32(&mut h_yk, d_yk).unwrap();
            sess.copy_d2h_f32(&mut h_yv, d_yv).unwrap();
            sess.copy_d2h_f32(&mut h_tck, d_tc_k).unwrap();
            sess.copy_d2h_f32(&mut h_otc, d_out_tc).unwrap();
            sess.copy_d2h_f32(&mut h_ogv, d_out_gv).unwrap();

            for p in [
                d_xh, d_wgh, d_wuh, d_wdh, d_xf, d_xs, d_xf16, d_wgf, d_wgs, d_wuf, d_wus, d_wdf, d_wds,
                d_tc, d_w16, d_w32, d_yq, d_yk, d_yv, d_tc_k,
                d_mid_tc_f, d_mid_tc_s, d_mid_gv_f, d_mid_gv_s, d_mid_gv_f16, d_out_tc, d_out_gv,
            ] {
                sess.free(p);
            }
            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let e_w16 = max_diff(&h_tc, &h_w16);
            let e_w32 = max_diff(&h_tc, &h_w32);
            let e_q = max_diff(&h_tc, &h_yq);
            let e_k = max_diff(&h_tck, &h_yk);
            let e_v = max_diff(&h_tc, &h_yv);
            let e_mlp = max_diff(&h_otc, &h_ogv);
            assert!(e_w16 < 1e-4, "NVFP4 GEMV w16 mismatch (M={m_test}): {e_w16}");
            assert!(e_w32 < 1e-4, "NVFP4 GEMV w32 mismatch (M={m_test}): {e_w32}");
            assert!(e_q < 1e-4 && e_k < 1e-4 && e_v < 1e-4, "NVFP4 GEMV QKV mismatch (M={m_test}): q={e_q}, k={e_k}, v={e_v}");
            assert!(e_mlp < 1e-4, "NVFP4 GEMV Dual-GeGLU+Down mismatch (M={m_test}): {e_mlp}");
        }
    }

    #[test]
    fn test_bidir_mha_flash_hd64_fp16tc_parity() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let mut sess = cuda.lock_session().unwrap();
        let seq_len = 373usize; // non-multiple of 32 and 64!
        let n_heads = 12usize;
        let hd = 64usize;
        let tot = seq_len * n_heads * hd;
        let mut q = vec![0.0f32; tot];
        let mut k = vec![0.0f32; tot];
        let mut v = vec![0.0f32; tot];
        for i in 0..tot {
            q[i] = (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02;
            k[i] = (((i * 31 + 7) % 89) as f32 - 44.0) * 0.02;
            v[i] = (((i * 13 + 11) % 83) as f32 - 41.0) * 0.03;
        }
        let d_q = sess.alloc_f32(tot).unwrap();
        let d_k = sess.alloc_f32(tot).unwrap();
        let d_v = sess.alloc_f32(tot).unwrap();
        let d_o_tc = sess.alloc_f32(tot).unwrap();
        let d_o_f32 = sess.alloc_f32(tot).unwrap();
        sess.copy_h2d_f32(d_q, &q).unwrap();
        sess.copy_h2d_f32(d_k, &k).unwrap();
        sess.copy_h2d_f32(d_v, &v).unwrap();

        // Run FP16 TC kernel (default)
        sess.bidir_mha(d_q, d_k, d_v, d_o_tc, seq_len, n_heads, hd).unwrap();
        let mut o_tc = vec![0.0f32; tot];
        sess.copy_d2h_f32(&mut o_tc, d_o_tc).unwrap();

        // Run F32 FlashAttention-2 reference directly
        let nv = sess.guard.nvrtc.as_ref().unwrap();
        let mut q_p = d_q as *const c_void;
        let mut k_p = d_k as *const c_void;
        let mut v_p = d_v as *const c_void;
        let mut out_p = d_o_f32;
        let mut s_i = seq_len as i32;
        let mut nh_i = n_heads as i32;
        let mut params: [*mut c_void; 6] = [
            &mut q_p as *mut _ as *mut c_void,
            &mut k_p as *mut _ as *mut c_void,
            &mut v_p as *mut _ as *mut c_void,
            &mut out_p as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
        ];
        let grid_x = ((seq_len + 63) / 64) as u32;
        let st = unsafe {
            (nv.cu_launch_kernel)(
                nv.fn_bidir_mha_flash_hd64,
                grid_x, n_heads as u32, 1, 256, 1, 1, 0,
                std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        assert_eq!(st, 0);
        let mut o_f32 = vec![0.0f32; tot];
        sess.copy_d2h_f32(&mut o_f32, d_o_f32).unwrap();

        for p in [d_q, d_k, d_v, d_o_tc, d_o_f32] {
            sess.free(p);
        }
        let mut max_err = 0.0f32;
        for i in 0..tot {
            max_err = max_err.max((o_tc[i] - o_f32[i]).abs());
        }
        assert!(max_err < 3e-3, "FP16 TC Vision FlashAttention-2 parity failed: max_err={max_err}");
    }

    #[test]
    fn test_causal_gqa_flash_prefill_fp16tc_parity() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let mut sess = cuda.lock_session().unwrap();
        for &(seq_len, pos_offset, n_heads, kv_heads, hd, sw) in &[
            (137usize, 37usize, 8usize, 2usize, 256usize, 128usize), // sliding GQA + pos_offset > 0
            (137usize, 0usize, 8usize, 2usize, 512usize, 0usize),    // full causal GQA hd=512
        ] {
            let total_kv = pos_offset + seq_len;
            let q_tot = seq_len * n_heads * hd;
            let kv_tot = total_kv * kv_heads * hd;
            let mut q = vec![0.0f32; q_tot];
            let mut k = vec![0.0f32; kv_tot];
            let mut v = vec![0.0f32; kv_tot];
            for i in 0..q_tot {
                q[i] = (((i * 17 + 3) % 97) as f32 - 48.0) * 0.012;
            }
            for i in 0..kv_tot {
                k[i] = (((i * 31 + 7) % 89) as f32 - 44.0) * 0.012;
                v[i] = (((i * 13 + 11) % 83) as f32 - 41.0) * 0.025;
            }
            let d_q = sess.alloc_f32(q_tot).unwrap();
            let d_k = sess.alloc_f32(kv_tot).unwrap();
            let d_v = sess.alloc_f32(kv_tot).unwrap();
            let d_o_tc = sess.alloc_f32(q_tot).unwrap();
            let d_o_f32 = sess.alloc_f32(q_tot).unwrap();
            sess.copy_h2d_f32(d_q, &q).unwrap();
            sess.copy_h2d_f32(d_k, &k).unwrap();
            sess.copy_h2d_f32(d_v, &v).unwrap();

            // 1. Run FP16 TC FlashAttention-2 causal prefill (default)
            sess.causal_gqa_attn(d_q, d_k, d_v, d_o_tc, seq_len, total_kv, pos_offset, n_heads, kv_heads, hd, sw).unwrap();
            let mut o_tc = vec![0.0f32; q_tot];
            sess.copy_d2h_f32(&mut o_tc, d_o_tc).unwrap();

            // 2. Run F32 reference directly
            let nv = sess.guard.nvrtc.as_ref().unwrap();
            let mut q_p = d_q as *const c_void;
            let mut k_p = d_k as *const c_void;
            let mut v_p = d_v as *const c_void;
            let mut o_p = d_o_f32;
            let mut sl = seq_len as i32;
            let mut tkv = total_kv as i32;
            let mut poff = pos_offset as i32;
            let mut nh = n_heads as i32;
            let mut kvh = kv_heads as i32;
            let mut hdi = hd as i32;
            let mut swi = sw as i32;
            let mut params: [*mut c_void; 11] = [
                &mut q_p as *mut _ as *mut c_void,
                &mut k_p as *mut _ as *mut c_void,
                &mut v_p as *mut _ as *mut c_void,
                &mut o_p as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut tkv as *mut _ as *mut c_void,
                &mut poff as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut kvh as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut swi as *mut _ as *mut c_void,
            ];
            let st = unsafe {
                (nv.cu_launch_kernel)(
                    nv.fn_causal_attn, seq_len as u32, n_heads as u32, 1, 256, 1, 1, 0,
                    std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            assert_eq!(st, 0);
            let mut o_f32 = vec![0.0f32; q_tot];
            sess.copy_d2h_f32(&mut o_f32, d_o_f32).unwrap();

            for p in [d_q, d_k, d_v, d_o_tc, d_o_f32] {
                sess.free(p);
            }
            let mut max_err = 0.0f32;
            for i in 0..q_tot {
                assert!(o_tc[i].is_finite(), "NaN/Inf in FlashAttention-2 causal prefill hd={hd} at {i}");
                max_err = max_err.max((o_tc[i] - o_f32[i]).abs());
            }
            assert!(max_err < 3e-3, "FP16 TC Causal GQA FlashAttention-2 parity failed (hd={hd}, sw={sw}): max_err={max_err}");
        }
    }

    #[test]
    fn test_cuda_lora_sidecar_parity() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let mut sess = cuda.lock_session().unwrap();
        let (m, n, k, r) = (4usize, 512usize, 256usize, 16usize);
        let scale = 2.0f32;
        let mut x = vec![0.0f32; m * k];
        let mut a_f32 = vec![0.0f32; r * k];
        let mut b_f32 = vec![0.0f32; n * r];
        let mut y_base = vec![0.0f32; m * n];
        for i in 0..x.len() { x[i] = (((i * 19 + 5) % 83) as f32 - 41.0) * 0.02; }
        for i in 0..a_f32.len() { a_f32[i] = (((i * 23 + 7) % 79) as f32 - 39.0) * 0.015; }
        for i in 0..b_f32.len() { b_f32[i] = (((i * 29 + 3) % 73) as f32 - 36.0) * 0.015; }
        for i in 0..y_base.len() { y_base[i] = (((i * 11 + 1) % 67) as f32 - 33.0) * 0.05; }
        let a_f16: Vec<u16> = a_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let b_f16: Vec<u16> = b_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        // Exact CPU reference: y_ref = y_base + scale * (x @ A^T) @ B^T
        let mut z_ref = vec![0.0f32; m * r];
        for mi in 0..m {
            for ri in 0..r {
                let mut s = 0.0f32;
                for ki in 0..k { s += x[mi * k + ki] * a_f32[ri * k + ki]; }
                z_ref[mi * r + ri] = s;
            }
        }
        let mut y_ref = y_base.clone();
        for mi in 0..m {
            for ni in 0..n {
                let mut s = 0.0f32;
                for ri in 0..r { s += z_ref[mi * r + ri] * b_f32[ni * r + ri]; }
                y_ref[mi * n + ni] += scale * s;
            }
        }

        let d_x = sess.alloc_f32(m * k).unwrap();
        let d_xq = sess.alloc_bytes(m * k).unwrap();
        let d_xds = sess.alloc_bytes(m * (k / 32) * 8).unwrap();
        let d_a = sess.alloc_bytes(r * k * 2).unwrap();
        let d_b = sess.alloc_bytes(n * r * 2).unwrap();
        let d_z = sess.alloc_f32(m * r).unwrap();
        let d_y1 = sess.alloc_f32(m * n).unwrap();
        let d_y2 = sess.alloc_f32(m * n).unwrap();
        sess.copy_h2d_f32(d_x, &x).unwrap();
        sess.copy_h2d_bytes(d_a, unsafe { std::slice::from_raw_parts(a_f16.as_ptr() as *const u8, a_f16.len() * 2) }).unwrap();
        sess.copy_h2d_bytes(d_b, unsafe { std::slice::from_raw_parts(b_f16.as_ptr() as *const u8, b_f16.len() * 2) }).unwrap();
        sess.copy_h2d_f32(d_y1, &y_base).unwrap();
        sess.copy_h2d_f32(d_y2, &y_base).unwrap();

        // 1. Prefill FP32 path
        sess.lora_add_from_f32_f16(m, n, k, r, scale, d_x, d_a, d_b, d_z, d_y1).unwrap();
        let mut y1 = vec![0.0f32; m * n];
        sess.copy_d2h_f32(&mut y1, d_y1).unwrap();

        // 2. Decode Q8_1 path
        sess.quant_f32_to_q8_1(d_x, d_xq, d_xds, m * k).unwrap();
        sess.lora_add_from_q8_f16(m, n, k, r, scale, d_xq, d_xds, d_a, d_b, d_z, d_y2).unwrap();
        let mut y2 = vec![0.0f32; m * n];
        sess.copy_d2h_f32(&mut y2, d_y2).unwrap();

        for p in [d_x, d_xq, d_xds, d_a, d_b, d_z, d_y1, d_y2] { sess.free(p); }
        let err1 = y1.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err2 = y2.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_y = y_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(err1 / max_y < 1e-3, "LoRA prefill f32 parity failed: max_err={err1} max_y={max_y}");
        assert!(err2 / max_y < 6e-3, "LoRA decode Q8_1 parity failed: max_err={err2} max_y={max_y}");
    }
}
