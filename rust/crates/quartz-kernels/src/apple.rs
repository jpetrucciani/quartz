//! Apple Silicon / Darwin ARM backends:
//! - `AccelerateBackend`: Zero-dependency Apple AMX `cblas_sgemm` via Accelerate.framework.
//! - `MetalBackend` (`--features metal`): Native Apple Silicon GPU compute backend with
//!   threadgroup-tiled MSL GEMM (FP32, FP16, INT8, Q4_0), cached `StorageModeShared` unified-memory
//!   weight buffers, and GPU-resident single-command-buffer Gemma 4 decoder kernels!

#[cfg(target_os = "macos")]
use crate::{Backend, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE, ReferenceCpuBackend, pool};
#[cfg(target_os = "macos")]
use anyhow::{Result, ensure};
#[cfg(target_os = "macos")]
use half::f16;

/// Embedded Metal Shading Language (MSL) compute shaders for Apple Silicon GPU (M1/M2/M3/M4):
/// - Threadgroup-tiled 16x16x32 GEMM kernels for FP32, FP16, per-row INT8, and block-32 Q4_0
/// - Full GPU-resident Gemma 4 decoder kernels (RMSNorm, 1D RoPE, online-softmax causal GQA/MQA,
///   GeGLU tanh, PLE combine/gate, residual add, scale) enabling single-command-buffer execution!
pub const METAL_GEMM_SHADERS_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmDims {
    uint M;
    uint N;
    uint K;
};

// Hardware Apple Silicon simdgroup_float8x8 32x32x32 tiled GEMMs:
// 128 threads/threadgroup (4 simdgroups of 32 lanes). Each simdgroup computes
// a 16x16 output subtile via 2x2 simdgroup_float8x8 matrix multiply-accumulate!

// Helper macro-style inline: 4-step simdgroup MMA over K=32 tile
inline void mma_tile_32x32x32(
    threadgroup const float (&As)[32][32],
    threadgroup const float (&Bs_t)[32][32],
    uint sg_y,
    uint sg_x,
    thread simdgroup_float8x8& c00,
    thread simdgroup_float8x8& c01,
    thread simdgroup_float8x8& c10,
    thread simdgroup_float8x8& c11
) {
    for (uint ks = 0; ks < 32; ks += 8) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, &As[sg_y * 16 + 0][ks], 32);
        simdgroup_load(a1, &As[sg_y * 16 + 8][ks], 32);
        simdgroup_load(b0, &Bs_t[ks][sg_x * 16 + 0], 32);
        simdgroup_load(b1, &Bs_t[ks][sg_x * 16 + 8], 32);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

// Threadgroup-tiled FP32 simdgroup GEMM: C[M, N] = A[M, K] * B[N, K]^T
kernel void gemm_f32_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 32x32 = 1024 floats -> 8 floats/thread (4 rows stride x 2 cols or 32 rows x 4 groups of 8)
    uint r_idx = tid >> 2;       // 0..31
    uint c_blk = (tid & 3u) * 8; // 0, 8, 16, 24

    for (uint k0 = 0; k0 < d.K; k0 += 32) {
        uint gr = row0 + r_idx;
        uint gn = col0 + r_idx;
        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
            Bs_t[c_blk + j][r_idx] = (gn < d.N && kk < d.K) ? B[size_t(gn) * d.K + kk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as staging tile for safe bounds-checked store
    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) {
                C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j];
            }
        }
    }
}

// Threadgroup-tiled FP16 simdgroup GEMM: C[M, N] = A[M, K] * half(B[N, K])^T
kernel void gemm_f16_tiled(
    device const float* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;
    uint c_blk = (tid & 3u) * 8;

    for (uint k0 = 0; k0 < d.K; k0 += 32) {
        uint gr = row0 + r_idx;
        uint gn = col0 + r_idx;
        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
            Bs_t[c_blk + j][r_idx] = (gn < d.N && kk < d.K) ? float(B[size_t(gn) * d.K + kk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) {
                C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j];
            }
        }
    }
}

// Threadgroup-tiled per-row INT8 simdgroup GEMM: C[M, N] = A[M, K] * (int8(B[N, K]) * scales[N])^T
kernel void gemm_q8_tiled(
    device const float* A [[buffer(0)]],
    device const char* B_q8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant GemmDims& d [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;
    uint c_blk = (tid & 3u) * 8;

    for (uint k0 = 0; k0 < d.K; k0 += 32) {
        uint gr = row0 + r_idx;
        uint gn = col0 + r_idx;
        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
            Bs_t[c_blk + j][r_idx] = (gn < d.N && kk < d.K) ? float(B_q8[size_t(gn) * d.K + kk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) {
                C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j] * scales[out_c];
            }
        }
    }
}

// Threadgroup-tiled fused Q4_0 (block-32, 18 bytes/block) simdgroup GEMM:
// Each K-step aligns 1-to-1 with ONE 32-element Q4_0 block!
kernel void gemm_q4_0_tiled(
    device const float* A [[buffer(0)]],
    device const uchar* B_q4 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;
    uint blocks = (d.K + 31) / 32;
    size_t row_bytes = size_t(blocks) * 18;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;        // 0..31
    uint grp = tid & 3u;          // 0..3
    uint c_blk = grp * 8;         // 0, 8, 16, 24
    uint byte_blk = grp * 4;      // 0, 4, 8, 12 (4 packed bytes -> 8 nibbles)

    for (uint blk = 0; blk < blocks; ++blk) {
        uint k0 = blk * 32;
        uint gr = row0 + r_idx;
        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
        }

        uint gn = col0 + r_idx;
        if (gn < d.N) {
            size_t off = size_t(gn) * row_bytes + size_t(blk) * 18;
            ushort hbits = ushort(B_q4[off]) | (ushort(B_q4[off + 1]) << 8);
            float sc = float(as_type<half>(hbits));
            for (uint b = 0; b < 4; ++b) {
                uchar packed = B_q4[off + 2 + byte_blk + b];
                uint k_loc = c_blk + b * 2;
                uint kg = k0 + k_loc;
                Bs_t[k_loc][r_idx]     = (kg < d.K)     ? float(int(packed & 0x0Fu) - 8) * sc : 0.0f;
                Bs_t[k_loc + 1][r_idx] = (kg + 1 < d.K) ? float(int((packed >> 4) & 0x0Fu) - 8) * sc : 0.0f;
            }
        } else {
            for (uint j = 0; j < 8; ++j) {
                Bs_t[c_blk + j][r_idx] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) {
                C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j];
            }
        }
    }
}

// ============================================================================
// GPU-Resident Gemma 4 Decoder Kernels (Metal)
// ============================================================================

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
    uint has_w;
};

kernel void rms_norm_f32_msl(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* xr = x + size_t(row) * p.dim;
    device float* orow = out + size_t(row) * p.dim;

    threadgroup float s_red[256];
    float acc = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        float v = xr[d];
        acc += v * v;
    }
    s_red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_red[0] / float(p.dim) + p.eps);
    if (p.has_w != 0) {
        for (uint d = tid; d < p.dim; d += 256) {
            orow[d] = xr[d] * inv_rms * w[d];
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256) {
            orow[d] = xr[d] * inv_rms;
        }
    }
}

struct RopeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
};

kernel void apply_rope_1d_msl(
    device float* x [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    constant RopeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint total = p.seq_len * p.n_heads * half_d;
    if (idx >= total) return;
    uint i = idx % half_d;
    uint tmp = idx / half_d;
    uint h = tmp % p.n_heads;
    uint t = tmp / p.n_heads;
    float c = cos_tbl[size_t(t) * p.head_dim + i];
    float s = sin_tbl[size_t(t) * p.head_dim + i];
    size_t base = (size_t(t) * p.n_heads + h) * p.head_dim;
    float x0 = x[base + i];
    float x1 = x[base + half_d + i];
    x[base + i] = x0 * c - x1 * s;
    x[base + half_d + i] = x1 * c + x0 * s;
}

struct AttnParams {
    uint seq_len;
    uint total_kv_len;
    uint pos_offset;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint sliding_window;
};

kernel void causal_gqa_attn_f32_msl(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint local_qi = tgid.x;
    uint h = tgid.y;
    if (local_qi >= p.seq_len || h >= p.n_heads) return;

    uint kv_groups = p.n_heads / p.kv_heads;
    uint kvh = h / kv_groups;
    uint global_qi = p.pos_offset + local_qi;
    uint k_start = (p.sliding_window > 0 && global_qi >= p.sliding_window) ? (global_qi + 1 - p.sliding_window) : 0;
    uint k_end = (global_qi < p.total_kv_len) ? global_qi : (p.total_kv_len - 1);

    device const float* q_vec = q + (size_t(local_qi) * p.n_heads + h) * p.head_dim;
    device float* out_vec = out + (size_t(local_qi) * p.n_heads + h) * p.head_dim;

    float q_reg[4];
    float acc[4];
    uint n_u = (p.head_dim + 255) >> 8;
    for (uint u = 0; u < 4; ++u) {
        uint d = tid + u * 256;
        q_reg[u] = (d < p.head_dim) ? q_vec[d] : 0.0f;
        acc[u] = 0.0f;
    }

    threadgroup float s_red[256];
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint ki = k_start; ki <= k_end; ++ki) {
        device const float* k_vec = k + (size_t(ki) * p.kv_heads + kvh) * p.head_dim;
        float pdot = 0.0f;
        for (uint u = 0; u < n_u; ++u) {
            uint d = tid + u * 256;
            if (d < p.head_dim) pdot += q_reg[u] * k_vec[d];
        }
        s_red[tid] = pdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_i, score);
        float alpha = (l_i > 0.0f) ? exp(max(m_i - m_new, -80.0f)) : 0.0f;
        float beta = exp(max(score - m_new, -80.0f));
        l_i = l_i * alpha + beta;

        device const float* v_vec = v + (size_t(ki) * p.kv_heads + kvh) * p.head_dim;
        for (uint u = 0; u < n_u; ++u) {
            uint d = tid + u * 256;
            if (d < p.head_dim) {
                acc[u] = acc[u] * alpha + beta * v_vec[d];
            }
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint u = 0; u < n_u; ++u) {
        uint d = tid + u * 256;
        if (d < p.head_dim) {
            out_vec[d] = acc[u] * inv_l;
        }
    }
}

inline float gelu_tanh_msl(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float z = clamp(SQRT_2_OVER_PI * (x + COEFF * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(z));
}

kernel void residual_add_f32_msl(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) dst[i] += src[i];
}

kernel void geglu_tanh_inplace_msl(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) gate[i] = gelu_tanh_msl(gate[i]) * up[i];
}

kernel void ple_init_combine_msl(
    device float* proj_normed [[buffer(0)]],
    device const float* token_ple [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) proj_normed[i] = (proj_normed[i] + token_ple[i]) * 0.7071067811865475f;
}

struct PleGateParams {
    uint seq_len;
    uint num_layers;
    uint layer_idx;
    uint ple_d;
};

kernel void ple_gate_mul_inplace_msl(
    device float* gate [[buffer(0)]],
    device const float* ple_all [[buffer(1)]],
    constant PleGateParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.ple_d;
    if (idx < total) {
        uint t = idx / p.ple_d;
        uint c = idx % p.ple_d;
        float pv = ple_all[(size_t(t) * p.num_layers + p.layer_idx) * p.ple_d + c];
        gate[idx] = gelu_tanh_msl(gate[idx]) * pv;
    }
}

struct ScaleParams {
    float scale;
    uint n;
};

kernel void scale_inplace_f32_msl(
    device float* x [[buffer(0)]],
    constant ScaleParams& p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) x[i] *= p.scale;
}

// ============================================================================
// Apple Silicon V2/V3 Hyper-Optimized Streaming GEMV (`M = 1..8`, `simd_sum`)
// + Native Q3_0 (3.5 bpw) + FlashAttention-2 Vision (`head_dim = 64`)
// ============================================================================

// Fast M=1..8 streaming Q4_0 GEMV: 4 simdgroups (128 threads) = 4 output rows/TG.
// Reads each 18-byte Q4_0 block ONCE from Apple Unified Memory across all M tokens!
kernel void gemv_q4_0_m1to8_msl(
    device const float* A [[buffer(0)]],
    device const uchar* B_q4 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg_id;
    if (row >= d.N) return;
    uint nb = d.K >> 5;
    size_t row_bytes = size_t(nb) * 18;
    device const uchar* brow = B_q4 + size_t(row) * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* bp = brow + size_t(b) * 18;
        ushort sc_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float sc = float(as_type<half>(sc_bits));
        float w_lo[16], w_hi[16];
        for (uint p = 0; p < 16; ++p) {
            uchar v = bp[2 + p];
            w_lo[p] = float(int(v & 0x0Fu) - 8) * sc;
            w_hi[p] = float(int((v >> 4) & 0x0Fu) - 8) * sc;
        }
        uint k_base = b << 5;
        for (uint r = 0; r < d.M; ++r) {
            device const float* ar = A + size_t(r) * d.K + k_base;
            float s = 0.0f;
            for (uint p = 0; p < 16; ++p) {
                s = fma(ar[2 * p], w_lo[p], fma(ar[2 * p + 1], w_hi[p], s));
            }
            acc[r] += s;
        }
    }
    for (uint r = 0; r < d.M; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0) C[size_t(r) * d.N + row] = tot;
    }
}

// Fast M=1..8 streaming INT8 GEMV (`char4` x `float4` FMA + `simd_sum`)
kernel void gemv_q8_m1to8_msl(
    device const float* A [[buffer(0)]],
    device const char* B_q8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant GemmDims& d [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg_id;
    if (row >= d.N) return;
    float sc = scales[row];
    uint k4 = d.K >> 2;
    device const char4* brow = (device const char4*)(B_q8 + size_t(row) * d.K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint idx = lane; idx < k4; idx += 32) {
        float4 wv = float4(brow[idx]);
        for (uint r = 0; r < d.M; ++r) {
            device const float4* ar = (device const float4*)(A + size_t(r) * d.K);
            acc[r] += dot(ar[idx], wv);
        }
    }
    for (uint r = 0; r < d.M; ++r) {
        float tot = simd_sum(acc[r]) * sc;
        if (lane == 0) C[size_t(r) * d.N + row] = tot;
    }
}

// Fast M=1..8 streaming FP16 GEMV (`half4` x `float4` + `simd_sum`)
kernel void gemv_f16_m1to8_msl(
    device const float* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg_id;
    if (row >= d.N) return;
    uint k4 = d.K >> 2;
    device const half4* brow = (device const half4*)(B + size_t(row) * d.K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint idx = lane; idx < k4; idx += 32) {
        float4 wv = float4(brow[idx]);
        for (uint r = 0; r < d.M; ++r) {
            device const float4* ar = (device const float4*)(A + size_t(r) * d.K);
            acc[r] += dot(ar[idx], wv);
        }
    }
    for (uint r = 0; r < d.M; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0) C[size_t(r) * d.N + row] = tot;
    }
}

// Fast M=1..8 streaming Q3_0 (3.5 bpw, 14B/32-el block) GEMV: 22.2% less unified-memory traffic!
kernel void gemv_q3_0_m1to8_msl(
    device const float* A [[buffer(0)]],
    device const uchar* B_q3 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg_id;
    if (row >= d.N) return;
    uint nb = d.K >> 5;
    size_t row_bytes = size_t(nb) * 14;
    device const uchar* brow = B_q3 + size_t(row) * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* bp = brow + size_t(b) * 14;
        ushort sc_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float sc = float(as_type<half>(sc_bits));
        uint hi = uint(bp[10]) | (uint(bp[11]) << 8) | (uint(bp[12]) << 16) | (uint(bp[13]) << 24);
        float w[32];
        for (uint j = 0; j < 32; ++j) {
            uint lo2 = (uint(bp[2 + (j >> 2)]) >> ((j & 3u) * 2u)) & 3u;
            uint hi1 = (hi >> j) & 1u;
            w[j] = float(int(lo2 | (hi1 << 2u)) - 4) * sc;
        }
        uint k_base = b << 5;
        for (uint r = 0; r < d.M; ++r) {
            device const float* ar = A + size_t(r) * d.K + k_base;
            float s = 0.0f;
            for (uint j = 0; j < 32; ++j) {
                s = fma(ar[j], w[j], s);
            }
            acc[r] += s;
        }
    }
    for (uint r = 0; r < d.M; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0) C[size_t(r) * d.N + row] = tot;
    }
}

// Threadgroup-tiled Q3_0 simdgroup_float8x8 GEMM for Apple Silicon prefill (M > 8)
kernel void gemm_q3_0_tiled(
    device const float* A [[buffer(0)]],
    device const uchar* B_q3 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;
    uint c_blk = (tid & 3u) * 8;
    uint nb = (d.K + 31u) / 32u;
    size_t row_bytes = size_t(nb) * 14;

    for (uint blk = 0; blk < nb; ++blk) {
        uint k0 = blk * 32;
        uint gr = row0 + r_idx;
        uint gn = col0 + r_idx;

        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
        }
        if (gn < d.N) {
            device const uchar* bp = B_q3 + size_t(gn) * row_bytes + size_t(blk) * 14;
            ushort sc_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
            float sc = float(as_type<half>(sc_bits));
            uint hi = uint(bp[10]) | (uint(bp[11]) << 8) | (uint(bp[12]) << 16) | (uint(bp[13]) << 24);
            for (uint j = 0; j < 8; ++j) {
                uint jj = c_blk + j;
                uint kk = k0 + jj;
                if (kk < d.K) {
                    uint lo2 = (uint(bp[2 + (jj >> 2)]) >> ((jj & 3u) * 2u)) & 3u;
                    uint hi1 = (hi >> jj) & 1u;
                    Bs_t[jj][r_idx] = float(int(lo2 | (hi1 << 2u)) - 4) * sc;
                } else {
                    Bs_t[jj][r_idx] = 0.0f;
                }
            }
        } else {
            for (uint j = 0; j < 8; ++j) Bs_t[c_blk + j][r_idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j];
        }
    }
}

// Native Apple Silicon Metal NVFP4 (E2M1 + UE4M3 block-16 + f32 global alpha = 4.50 bpw):
// ZERO F16 RAM expansion on Apple Silicon Unified Memory!
constant float NVFP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue4m3_decode_msl(uchar u) {
    int exp = int((u >> 3) & 0xFu);
    float mant = float(u & 0x7u);
    if (exp == 0) return mant * (1.0f / 512.0f);
    return (1.0f + mant * 0.125f) * ldexp(1.0f, exp - 7);
}

// Decode-optimized NVFP4 GEMV (`M in 1..=8`): 4 simdgroups/TG, 1 simdgroup = 1 output row.
kernel void gemv_nvfp4_m1to8_msl(
    device const float* A [[buffer(0)]],
    device const uchar* B_nvfp4 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg_id;
    if (row >= d.N) return;
    size_t fp4_bytes = size_t(d.N) * (d.K >> 1);
    size_t sc_bytes = size_t(d.N) * (d.K >> 4);
    float alpha = *(device const float*)(B_nvfp4 + fp4_bytes + sc_bytes);
    device const uchar* row_fp4 = B_nvfp4 + size_t(row) * (d.K >> 1);
    device const uchar* row_sc  = B_nvfp4 + fp4_bytes + size_t(row) * (d.K >> 4);
    uint nb16 = d.K >> 4;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = lane; b < nb16; b += 32) {
        float sf = ue4m3_decode_msl(row_sc[b]) * alpha;
        device const uchar* bp = row_fp4 + (b << 3);
        float w[16];
        for (uint p = 0; p < 8; ++p) {
            uchar byte_v = bp[p];
            w[p * 2]     = NVFP4_E2M1_LUT[byte_v & 0xFu] * sf;
            w[p * 2 + 1] = NVFP4_E2M1_LUT[(byte_v >> 4) & 0xFu] * sf;
        }
        uint k0 = b << 4;
        for (uint r = 0; r < d.M; ++r) {
            device const float* ar = A + size_t(r) * d.K + k0;
            float s = 0.0f;
            for (uint j = 0; j < 16; ++j) s = fma(ar[j], w[j], s);
            acc[r] += s;
        }
    }
    for (uint r = 0; r < d.M; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0) C[size_t(r) * d.N + row] = tot;
    }
}

// Prefill-optimized Threadgroup-tiled NVFP4 simdgroup_float8x8 GEMM (`M > 8`)
kernel void gemm_nvfp4_tiled(
    device const float* A [[buffer(0)]],
    device const uchar* B_nvfp4 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs_t[32][32];

    uint row0 = tgid.y * 32;
    uint col0 = tgid.x * 32;
    uint sg_y = sg_id >> 1;
    uint sg_x = sg_id & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;
    uint c_blk = (tid & 3u) * 8;
    size_t fp4_bytes = size_t(d.N) * (d.K >> 1);
    size_t sc_bytes  = size_t(d.N) * (d.K >> 4);
    float alpha = *(device const float*)(B_nvfp4 + fp4_bytes + sc_bytes);

    for (uint k0 = 0; k0 < d.K; k0 += 32) {
        uint gr = row0 + r_idx;
        uint gn = col0 + r_idx;
        for (uint j = 0; j < 8; ++j) {
            uint kk = k0 + c_blk + j;
            As[r_idx][c_blk + j] = (gr < d.M && kk < d.K) ? A[size_t(gr) * d.K + kk] : 0.0f;
        }
        if (gn < d.N) {
            uint b16 = (k0 + c_blk) >> 4;
            float sf = ue4m3_decode_msl(B_nvfp4[fp4_bytes + size_t(gn) * (d.K >> 4) + b16]) * alpha;
            device const uchar* bp = B_nvfp4 + size_t(gn) * (d.K >> 1) + ((k0 + c_blk) >> 1);
            for (uint p = 0; p < 4; ++p) {
                uchar byte_v = bp[p];
                Bs_t[c_blk + p * 2][r_idx]     = NVFP4_E2M1_LUT[byte_v & 0xFu] * sf;
                Bs_t[c_blk + p * 2 + 1][r_idx] = NVFP4_E2M1_LUT[(byte_v >> 4) & 0xFu] * sf;
            }
        } else {
            for (uint j = 0; j < 8; ++j) Bs_t[c_blk + j][r_idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile_32x32x32(As, Bs_t, sg_y, sg_x, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &As[sg_y * 16 + 0][sg_x * 16 + 0], 32);
    simdgroup_store(c01, &As[sg_y * 16 + 0][sg_x * 16 + 8], 32);
    simdgroup_store(c10, &As[sg_y * 16 + 8][sg_x * 16 + 0], 32);
    simdgroup_store(c11, &As[sg_y * 16 + 8][sg_x * 16 + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = row0 + r_idx;
    if (out_r < d.M) {
        for (uint j = 0; j < 8; ++j) {
            uint out_c = col0 + c_blk + j;
            if (out_c < d.N) C[size_t(out_r) * d.N + out_c] = As[r_idx][c_blk + j];
        }
    }
}

// FlashAttention-2 Tiled Bidirectional MHA for Apple Silicon Metal (head_dim == 64, SigLIP ViT).
// Grid: ((seq_len + 63)/64, n_heads, 1), TG: 256 threads (64 queries x 4 threads/query).
struct BidirFlashParams {
    uint seq_len;
    uint n_heads;
};

kernel void bidir_mha_flash_hd64_msl(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant BidirFlashParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint q_local = tid >> 2;
    uint lane4 = tid & 3u;
    uint d_off = lane4 << 4;
    uint qi = tgid.x * 64 + q_local;
    uint h = tgid.y;
    if (h >= p.n_heads) return;

    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);
    if (qi < p.seq_len) {
        device const float* qp = Q + (size_t(qi) * p.n_heads + h) * 64 + d_off;
        q0 = *(device const float4*)(qp + 0);
        q1 = *(device const float4*)(qp + 4);
        q2 = *(device const float4*)(qp + 8);
        q3 = *(device const float4*)(qp + 12);
    }

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    threadgroup float s_K[32][68];
    threadgroup float s_V[32][68];

    uint load_r0 = tid >> 4;
    uint load_c4 = (tid & 15u) << 2;

    for (uint k0 = 0; k0 < p.seq_len; k0 += 32) {
        uint tile_len = min(32u, p.seq_len - k0);
        for (uint pass = 0; pass < 2; ++pass) {
            uint kr = load_r0 + (pass << 4);
            if (kr < tile_len) {
                size_t g_idx = (size_t(k0 + kr) * p.n_heads + h) * 64 + load_c4;
                *(threadgroup float4*)(&s_K[kr][load_c4]) = *(device const float4*)(K + g_idx);
                *(threadgroup float4*)(&s_V[kr][load_c4]) = *(device const float4*)(V + g_idx);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0; ki < tile_len; ++ki) {
            threadgroup const float* kp = &s_K[ki][d_off];
            float d_sum = dot(q0, *(threadgroup const float4*)(kp + 0))
                        + dot(q1, *(threadgroup const float4*)(kp + 4))
                        + dot(q2, *(threadgroup const float4*)(kp + 8))
                        + dot(q3, *(threadgroup const float4*)(kp + 12));
            d_sum += simd_shuffle_xor(d_sum, 1);
            d_sum += simd_shuffle_xor(d_sum, 2);

            float m_new = max(m_i, d_sum);
            float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
            float w = exp(d_sum - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;

            threadgroup const float* vp = &s_V[ki][d_off];
            o0 = o0 * alpha + w * (*(threadgroup const float4*)(vp + 0));
            o1 = o1 * alpha + w * (*(threadgroup const float4*)(vp + 4));
            o2 = o2 * alpha + w * (*(threadgroup const float4*)(vp + 8));
            o3 = o3 * alpha + w * (*(threadgroup const float4*)(vp + 12));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < p.seq_len) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device float* op = Out + (size_t(qi) * p.n_heads + h) * 64 + d_off;
        *(device float4*)(op + 0) = o0 * inv_l;
        *(device float4*)(op + 4) = o1 * inv_l;
        *(device float4*)(op + 8) = o2 * inv_l;
        *(device float4*)(op + 12) = o3 * inv_l;
    }
}
"#;

// ============================================================================
// Native Apple Metal GPU Backend (macOS + `--features metal`)
// ============================================================================

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal_gpu {
    use super::METAL_GEMM_SHADERS_MSL;
    use crate::{Backend, Q3_0_BLOCK_BYTES, Q3_0_GROUP_SIZE, Q4_0_BLOCK_BYTES, Q4_0_GROUP_SIZE};
    use anyhow::{Result, anyhow, ensure};
    use metal::{
        Buffer, CommandBufferRef, CommandQueue, CompileOptions, ComputePipelineState, Device,
        MTLResourceOptions, MTLSize,
    };
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{Mutex, MutexGuard};

    #[repr(C)]
    struct GemmDims {
        m: u32,
        n: u32,
        k: u32,
    }

    #[repr(C)]
    struct RmsNormParams {
        rows: u32,
        dim: u32,
        eps: f32,
        has_w: u32,
    }

    #[repr(C)]
    struct RopeParams {
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
    }

    #[repr(C)]
    struct AttnParams {
        seq_len: u32,
        total_kv_len: u32,
        pos_offset: u32,
        n_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
    }

    #[repr(C)]
    struct PleGateParams {
        seq_len: u32,
        num_layers: u32,
        layer_idx: u32,
        ple_d: u32,
    }

    #[repr(C)]
    struct ScaleParams {
        scale: f32,
        n: u32,
    }

    #[repr(C)]
    struct QuartzSparseDims {
        seq_q: u32,
        total_sel_tok: u32,
        n_heads: u32,
        kv_heads: u32,
        q_pos_offset: u32,
        rope_theta: f32,
        is_permuted: u32,
    }

    #[repr(C)]
    struct QuartzPropeParams {
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        rope_angles: u32,
        hi_off: u32,
    }

    #[repr(C)]
    struct QuartzSoftcapParams {
        cap: f32,
        n: u32,
    }

    #[repr(C)]
    struct QuartzLoopBlendParams {
        beta_tanh: f32,
        has_gate: u32,
        seq_len: u32,
        d: u32,
    }

    #[repr(C)]
    struct QuartzArgmaxParams {
        rows: u32,
        vocab: u32,
    }

    #[repr(C)]
    struct BidirFlashParams {
        seq_len: u32,
        n_heads: u32,
    }

    pub struct MetalInner {
        pub device: Device,
        pub queue: CommandQueue,
        pub pso_gemm_f32: ComputePipelineState,
        pub pso_gemm_f16: ComputePipelineState,
        pub pso_gemm_q8: ComputePipelineState,
        pub pso_gemm_q4_0: ComputePipelineState,
        pub pso_gemm_q3_0: ComputePipelineState,
        pub pso_gemm_nvfp4: ComputePipelineState,
        pub pso_gemv_f16_m1to8: ComputePipelineState,
        pub pso_gemv_q8_m1to8: ComputePipelineState,
        pub pso_gemv_q4_0_m1to8: ComputePipelineState,
        pub pso_gemv_q3_0_m1to8: ComputePipelineState,
        pub pso_gemv_nvfp4_m1to8: ComputePipelineState,
        pub pso_bidir_flash_hd64: ComputePipelineState,
        pub pso_rms_norm: ComputePipelineState,
        pub pso_rope: ComputePipelineState,
        pub pso_attn: ComputePipelineState,
        pub pso_res_add: ComputePipelineState,
        pub pso_geglu: ComputePipelineState,
        pub pso_ple_init: ComputePipelineState,
        pub pso_ple_gate: ComputePipelineState,
        pub pso_scale: ComputePipelineState,
        pub pso_quartz_score_cmp: ComputePipelineState,
        pub pso_quartz_sparse_hd512: ComputePipelineState,
        pub pso_quartz_lazy_prope: ComputePipelineState,
        pub pso_quartz_softcap: ComputePipelineState,
        pub pso_quartz_loop_blend: ComputePipelineState,
        pub pso_quartz_argmax: ComputePipelineState,
        pub buf_cache: HashMap<(usize, usize), Buffer>,
    }

    unsafe impl Send for MetalInner {}

    impl MetalInner {
        pub fn get_or_upload_bytes(&mut self, key: (usize, usize), bytes: &[u8]) -> Buffer {
            if let Some(b) = self.buf_cache.get(&key) {
                return b.clone();
            }
            let buf = self.device.new_buffer_with_data(
                bytes.as_ptr() as *const c_void,
                bytes.len().max(4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            self.buf_cache.insert(key, buf.clone());
            buf
        }

        /// Zero-alloc cache hit for lazily converted weight tensors (e.g. `NVFP4 -> F16` on Apple Metal).
        pub fn get_or_upload_lazy<F: FnOnce() -> Vec<u8>>(&mut self, key: (usize, usize), build: F) -> Buffer {
            if let Some(b) = self.buf_cache.get(&key) {
                return b.clone();
            }
            let bytes = build();
            let buf = self.device.new_buffer_with_data(
                bytes.as_ptr() as *const c_void,
                bytes.len().max(4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            self.buf_cache.insert(key, buf.clone());
            buf
        }

        pub fn alloc_shared_f32(&self, len: usize) -> Buffer {
            self.device.new_buffer(
                (len.max(1) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn upload_shared_f32(&self, data: &[f32]) -> Buffer {
            self.device.new_buffer_with_data(
                data.as_ptr() as *const c_void,
                (data.len().max(1) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn read_shared_f32(buf: &Buffer, dst: &mut [f32]) {
            if dst.is_empty() {
                return;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(buf.contents() as *const f32, dst.as_mut_ptr(), dst.len());
            }
        }

        pub fn encode_gemm_f32(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_gemm_f32);
            enc.set_buffer(0, Some(a), 0);
            enc.set_buffer(1, Some(b), 0);
            enc.set_buffer(2, Some(c), 0);
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
            let tg = MTLSize::new(128, 1, 1);
            let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
        }

        pub fn encode_gemm_f16(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            if m >= 1 && m <= 8 && k % 4 == 0 {
                enc.set_compute_pipeline_state(&self.pso_gemv_f16_m1to8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(((n + 3) / 4).max(1) as u64, 1, 1), MTLSize::new(128, 1, 1));
            } else {
                enc.set_compute_pipeline_state(&self.pso_gemm_f16);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                let tg = MTLSize::new(128, 1, 1);
                let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
        }

        pub fn encode_gemm_q8(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b_q8: &Buffer,
            scales: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            if m >= 1 && m <= 8 && k % 4 == 0 {
                enc.set_compute_pipeline_state(&self.pso_gemv_q8_m1to8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q8), 0);
                enc.set_buffer(2, Some(scales), 0);
                enc.set_buffer(3, Some(c), 0);
                enc.set_bytes(4, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(((n + 3) / 4).max(1) as u64, 1, 1), MTLSize::new(128, 1, 1));
            } else {
                enc.set_compute_pipeline_state(&self.pso_gemm_q8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q8), 0);
                enc.set_buffer(2, Some(scales), 0);
                enc.set_buffer(3, Some(c), 0);
                enc.set_bytes(4, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                let tg = MTLSize::new(128, 1, 1);
                let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
        }

        pub fn encode_gemm_q4_0(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b_q4: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            if m >= 1 && m <= 8 && k % 32 == 0 {
                enc.set_compute_pipeline_state(&self.pso_gemv_q4_0_m1to8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q4), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(((n + 3) / 4).max(1) as u64, 1, 1), MTLSize::new(128, 1, 1));
            } else {
                enc.set_compute_pipeline_state(&self.pso_gemm_q4_0);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q4), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                let tg = MTLSize::new(128, 1, 1);
                let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
        }

        pub fn encode_gemm_q3_0(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b_q3: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            if m >= 1 && m <= 8 && k % 32 == 0 {
                enc.set_compute_pipeline_state(&self.pso_gemv_q3_0_m1to8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q3), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(((n + 3) / 4).max(1) as u64, 1, 1), MTLSize::new(128, 1, 1));
            } else {
                enc.set_compute_pipeline_state(&self.pso_gemm_q3_0);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_q3), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                let tg = MTLSize::new(128, 1, 1);
                let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
        }

        pub fn encode_gemm_nvfp4(
            &self,
            cb: &CommandBufferRef,
            m: usize,
            n: usize,
            k: usize,
            a: &Buffer,
            b_nvfp4: &Buffer,
            c: &Buffer,
        ) {
            let enc = cb.new_compute_command_encoder();
            let dims = GemmDims { m: m as u32, n: n as u32, k: k as u32 };
            if m >= 1 && m <= 8 && k % 16 == 0 {
                enc.set_compute_pipeline_state(&self.pso_gemv_nvfp4_m1to8);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_nvfp4), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(((n + 3) / 4).max(1) as u64, 1, 1), MTLSize::new(128, 1, 1));
            } else {
                enc.set_compute_pipeline_state(&self.pso_gemm_nvfp4);
                enc.set_buffer(0, Some(a), 0);
                enc.set_buffer(1, Some(b_nvfp4), 0);
                enc.set_buffer(2, Some(c), 0);
                enc.set_bytes(3, std::mem::size_of::<GemmDims>() as u64, &dims as *const _ as *const c_void);
                let tg = MTLSize::new(128, 1, 1);
                let grid = MTLSize::new(((n + 31) / 32) as u64, ((m + 31) / 32) as u64, 1);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
        }

        pub fn encode_bidir_mha_flash_hd64(
            &self,
            cb: &CommandBufferRef,
            q: &Buffer,
            k: &Buffer,
            v: &Buffer,
            out: &Buffer,
            seq_len: usize,
            n_heads: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_bidir_flash_hd64);
            enc.set_buffer(0, Some(q), 0);
            enc.set_buffer(1, Some(k), 0);
            enc.set_buffer(2, Some(v), 0);
            enc.set_buffer(3, Some(out), 0);
            let p = BidirFlashParams { seq_len: seq_len as u32, n_heads: n_heads as u32 };
            enc.set_bytes(4, std::mem::size_of::<BidirFlashParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(((seq_len + 63) / 64).max(1) as u64, n_heads as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
        }

        pub fn encode_rms_norm(
            &self,
            cb: &CommandBufferRef,
            x: &Buffer,
            w: Option<&Buffer>,
            out: &Buffer,
            rows: usize,
            dim: usize,
            eps: f32,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_rms_norm);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(w.unwrap_or(x)), 0);
            enc.set_buffer(2, Some(out), 0);
            let p = RmsNormParams {
                rows: rows as u32,
                dim: dim as u32,
                eps,
                has_w: if w.is_some() { 1 } else { 0 },
            };
            enc.set_bytes(3, std::mem::size_of::<RmsNormParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_rope_1d(
            &self,
            cb: &CommandBufferRef,
            x: &Buffer,
            cos: &Buffer,
            sin: &Buffer,
            seq_len: usize,
            n_heads: usize,
            head_dim: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_rope);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(cos), 0);
            enc.set_buffer(2, Some(sin), 0);
            let p = RopeParams {
                seq_len: seq_len as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
            };
            enc.set_bytes(3, std::mem::size_of::<RopeParams>() as u64, &p as *const _ as *const c_void);
            let total = seq_len * n_heads * (head_dim / 2);
            enc.dispatch_thread_groups(MTLSize::new(((total + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_causal_attn(
            &self,
            cb: &CommandBufferRef,
            q: &Buffer,
            k: &Buffer,
            v: &Buffer,
            out: &Buffer,
            seq_len: usize,
            total_kv_len: usize,
            pos_offset: usize,
            n_heads: usize,
            kv_heads: usize,
            head_dim: usize,
            sliding_window: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_attn);
            enc.set_buffer(0, Some(q), 0);
            enc.set_buffer(1, Some(k), 0);
            enc.set_buffer(2, Some(v), 0);
            enc.set_buffer(3, Some(out), 0);
            let p = AttnParams {
                seq_len: seq_len as u32,
                total_kv_len: total_kv_len as u32,
                pos_offset: pos_offset as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: head_dim as u32,
                sliding_window: sliding_window as u32,
            };
            enc.set_bytes(4, std::mem::size_of::<AttnParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(seq_len as u64, n_heads as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
        }

        pub fn encode_residual_add(&self, cb: &CommandBufferRef, dst: &Buffer, src: &Buffer, n: usize) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_res_add);
            enc.set_buffer(0, Some(dst), 0);
            enc.set_buffer(1, Some(src), 0);
            let nu = n as u32;
            enc.set_bytes(2, 4, &nu as *const u32 as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(((n + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_geglu_tanh(&self, cb: &CommandBufferRef, gate: &Buffer, up: &Buffer, n: usize) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_geglu);
            enc.set_buffer(0, Some(gate), 0);
            enc.set_buffer(1, Some(up), 0);
            let nu = n as u32;
            enc.set_bytes(2, 4, &nu as *const u32 as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(((n + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_ple_init(&self, cb: &CommandBufferRef, proj_normed: &Buffer, token_ple: &Buffer, n: usize) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_ple_init);
            enc.set_buffer(0, Some(proj_normed), 0);
            enc.set_buffer(1, Some(token_ple), 0);
            let nu = n as u32;
            enc.set_bytes(2, 4, &nu as *const u32 as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(((n + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_ple_gate(
            &self,
            cb: &CommandBufferRef,
            gate: &Buffer,
            ple_all: &Buffer,
            seq_len: usize,
            num_layers: usize,
            layer_idx: usize,
            ple_d: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_ple_gate);
            enc.set_buffer(0, Some(gate), 0);
            enc.set_buffer(1, Some(ple_all), 0);
            let p = PleGateParams {
                seq_len: seq_len as u32,
                num_layers: num_layers as u32,
                layer_idx: layer_idx as u32,
                ple_d: ple_d as u32,
            };
            enc.set_bytes(2, std::mem::size_of::<PleGateParams>() as u64, &p as *const _ as *const c_void);
            let total = seq_len * ple_d;
            enc.dispatch_thread_groups(MTLSize::new(((total + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_scale(&self, cb: &CommandBufferRef, x: &Buffer, scale: f32, n: usize) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_scale);
            enc.set_buffer(0, Some(x), 0);
            let p = ScaleParams { scale, n: n as u32 };
            enc.set_bytes(1, std::mem::size_of::<ScaleParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(((n + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_quartz_lazy_prope(
            &self,
            cb: &CommandBufferRef,
            x: &Buffer,
            cos: &Buffer,
            sin: &Buffer,
            seq_len: usize,
            n_heads: usize,
            head_dim: usize,
            rope_angles: usize,
            hi_off: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_lazy_prope);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(cos), 0);
            enc.set_buffer(2, Some(sin), 0);
            let p = QuartzPropeParams {
                seq_len: seq_len as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_angles: rope_angles as u32,
                hi_off: hi_off as u32,
            };
            enc.set_bytes(3, std::mem::size_of::<QuartzPropeParams>() as u64, &p as *const _ as *const c_void);
            let total = (seq_len * n_heads * rope_angles).max(1);
            enc.dispatch_thread_groups(MTLSize::new(((total + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_quartz_score_cmp(
            &self,
            cb: &CommandBufferRef,
            q_unrot: &Buffer,
            k_cmp_f16: &Buffer,
            scores_out: &Buffer,
            n_blocks: usize,
            n_heads: usize,
            kv_heads: usize,
            content_dim: usize,
            scale: f32,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_score_cmp);
            enc.set_buffer(0, Some(q_unrot), 0);
            enc.set_buffer(1, Some(k_cmp_f16), 0);
            enc.set_buffer(2, Some(scores_out), 0);
            let dims: [u32; 4] = [n_blocks as u32, n_heads as u32, kv_heads as u32, content_dim as u32];
            enc.set_bytes(3, 16, dims.as_ptr() as *const c_void);
            enc.set_bytes(4, 4, &scale as *const f32 as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(n_blocks as u64, n_heads as u64, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_quartz_sparse_hd512(
            &self,
            cb: &CommandBufferRef,
            q: &Buffer,
            k_q8: &Buffer,
            k_scales: &Buffer,
            v_q8: &Buffer,
            v_scales: &Buffer,
            tok_positions: &Buffer,
            out: &Buffer,
            seq_q: usize,
            total_sel_tok: usize,
            n_heads: usize,
            kv_heads: usize,
            q_pos_offset: usize,
            rope_theta: f32,
            is_permuted: bool,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_sparse_hd512);
            enc.set_buffer(0, Some(q), 0);
            enc.set_buffer(1, Some(k_q8), 0);
            enc.set_buffer(2, Some(k_scales), 0);
            enc.set_buffer(3, Some(v_q8), 0);
            enc.set_buffer(4, Some(v_scales), 0);
            enc.set_buffer(5, Some(tok_positions), 0);
            enc.set_buffer(6, Some(out), 0);
            let dims = QuartzSparseDims {
                seq_q: seq_q as u32,
                total_sel_tok: total_sel_tok as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                q_pos_offset: q_pos_offset as u32,
                rope_theta,
                is_permuted: if is_permuted { 1 } else { 0 },
            };
            enc.set_bytes(7, std::mem::size_of::<QuartzSparseDims>() as u64, &dims as *const _ as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(n_heads as u64, seq_q as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
        }

        pub fn encode_quartz_softcap(&self, cb: &CommandBufferRef, x: &Buffer, cap: f32, n: usize) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_softcap);
            enc.set_buffer(0, Some(x), 0);
            let p = QuartzSoftcapParams { cap, n: n as u32 };
            enc.set_bytes(1, std::mem::size_of::<QuartzSoftcapParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(((n + 255) / 256).max(1) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_quartz_loop_blend(
            &self,
            cb: &CommandBufferRef,
            h_prev: &Buffer,
            h_core: &Buffer,
            gate_logits: Option<&Buffer>,
            h_out: &Buffer,
            beta_tanh: f32,
            seq_len: usize,
            d: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_loop_blend);
            enc.set_buffer(0, Some(h_prev), 0);
            enc.set_buffer(1, Some(h_core), 0);
            enc.set_buffer(2, Some(gate_logits.unwrap_or(h_prev)), 0);
            enc.set_buffer(3, Some(h_out), 0);
            let p = QuartzLoopBlendParams {
                beta_tanh,
                has_gate: if gate_logits.is_some() { 1 } else { 0 },
                seq_len: seq_len as u32,
                d: d as u32,
            };
            enc.set_bytes(4, std::mem::size_of::<QuartzLoopBlendParams>() as u64, &p as *const _ as *const c_void);
            let total = (seq_len * d).max(1);
            enc.dispatch_thread_groups(MTLSize::new(((total + 255) / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        pub fn encode_quartz_argmax(
            &self,
            cb: &CommandBufferRef,
            logits: &Buffer,
            out_ids: &Buffer,
            out_max1: &Buffer,
            out_max2: &Buffer,
            rows: usize,
            vocab: usize,
        ) {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pso_quartz_argmax);
            enc.set_buffer(0, Some(logits), 0);
            enc.set_buffer(1, Some(out_ids), 0);
            enc.set_buffer(2, Some(out_max1), 0);
            enc.set_buffer(3, Some(out_max2), 0);
            let p = QuartzArgmaxParams { rows: rows as u32, vocab: vocab as u32 };
            enc.set_bytes(4, std::mem::size_of::<QuartzArgmaxParams>() as u64, &p as *const _ as *const c_void);
            enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }
    }

    pub struct MetalBackend {
        inner: Mutex<MetalInner>,
    }

    impl MetalBackend {
        pub fn try_new() -> Result<Self> {
            let device = Device::system_default().ok_or_else(|| anyhow!("No Apple Metal GPU device found"))?;
            let queue = device.new_command_queue();
            let opts = CompileOptions::new();
            let lib = device
                .new_library_with_source(METAL_GEMM_SHADERS_MSL, &opts)
                .map_err(|e| anyhow!("Metal MSL compilation failed: {e}"))?;
            let qlib = device
                .new_library_with_source(crate::sparse_attn::QUARTZ_SPARSE_METAL_MSL_SRC, &opts)
                .map_err(|e| anyhow!("Metal Quartz MSL compilation failed: {e}"))?;

            let make_pso = |l: &metal::Library, name: &str| -> Result<ComputePipelineState> {
                let func = l
                    .get_function(name, None)
                    .map_err(|e| anyhow!("Metal function {name} missing: {e}"))?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Metal PSO {name} failed: {e}"))
            };

            let pso_gemm_f32 = make_pso(&lib, "gemm_f32_tiled")?;
            let pso_gemm_f16 = make_pso(&lib, "gemm_f16_tiled")?;
            let pso_gemm_q8 = make_pso(&lib, "gemm_q8_tiled")?;
            let pso_gemm_q4_0 = make_pso(&lib, "gemm_q4_0_tiled")?;
            let pso_gemm_q3_0 = make_pso(&lib, "gemm_q3_0_tiled")?;
            let pso_gemm_nvfp4 = make_pso(&lib, "gemm_nvfp4_tiled")?;
            let pso_gemv_f16_m1to8 = make_pso(&lib, "gemv_f16_m1to8_msl")?;
            let pso_gemv_q8_m1to8 = make_pso(&lib, "gemv_q8_m1to8_msl")?;
            let pso_gemv_q4_0_m1to8 = make_pso(&lib, "gemv_q4_0_m1to8_msl")?;
            let pso_gemv_q3_0_m1to8 = make_pso(&lib, "gemv_q3_0_m1to8_msl")?;
            let pso_gemv_nvfp4_m1to8 = make_pso(&lib, "gemv_nvfp4_m1to8_msl")?;
            let pso_bidir_flash_hd64 = make_pso(&lib, "bidir_mha_flash_hd64_msl")?;
            let pso_rms_norm = make_pso(&lib, "rms_norm_f32_msl")?;
            let pso_rope = make_pso(&lib, "apply_rope_1d_msl")?;
            let pso_attn = make_pso(&lib, "causal_gqa_attn_f32_msl")?;
            let pso_res_add = make_pso(&lib, "residual_add_f32_msl")?;
            let pso_geglu = make_pso(&lib, "geglu_tanh_inplace_msl")?;
            let pso_ple_init = make_pso(&lib, "ple_init_combine_msl")?;
            let pso_ple_gate = make_pso(&lib, "ple_gate_mul_inplace_msl")?;
            let pso_scale = make_pso(&lib, "scale_inplace_f32_msl")?;
            let pso_quartz_score_cmp = make_pso(&qlib, "quartz_score_compressed_384_f16")?;
            let pso_quartz_sparse_hd512 = make_pso(&qlib, "quartz_block_sparse_attn_hd512")?;
            let pso_quartz_lazy_prope = make_pso(&qlib, "quartz_lazy_prope_25_msl")?;
            let pso_quartz_softcap = make_pso(&qlib, "quartz_softcap_tanh_msl")?;
            let pso_quartz_loop_blend = make_pso(&qlib, "quartz_loop_gate_blend_msl")?;
            let pso_quartz_argmax = make_pso(&qlib, "quartz_argmax_rows_msl")?;

            Ok(Self {
                inner: Mutex::new(MetalInner {
                    device,
                    queue,
                    pso_gemm_f32,
                    pso_gemm_f16,
                    pso_gemm_q8,
                    pso_gemm_q4_0,
                    pso_gemm_q3_0,
                    pso_gemm_nvfp4,
                    pso_gemv_f16_m1to8,
                    pso_gemv_q8_m1to8,
                    pso_gemv_q4_0_m1to8,
                    pso_gemv_q3_0_m1to8,
                    pso_gemv_nvfp4_m1to8,
                    pso_bidir_flash_hd64,
                    pso_rms_norm,
                    pso_rope,
                    pso_attn,
                    pso_res_add,
                    pso_geglu,
                    pso_ple_init,
                    pso_ple_gate,
                    pso_scale,
                    pso_quartz_score_cmp,
                    pso_quartz_sparse_hd512,
                    pso_quartz_lazy_prope,
                    pso_quartz_softcap,
                    pso_quartz_loop_blend,
                    pso_quartz_argmax,
                    buf_cache: HashMap::new(),
                }),
            })
        }

        pub fn lock(&self) -> Result<MutexGuard<'_, MetalInner>> {
            self.inner.lock().map_err(|_| anyhow!("Metal mutex poisoned"))
        }
    }

    impl Backend for MetalBackend {
        fn name(&self) -> &'static str {
            "apple-metal-gpu"
        }

        fn as_metal(&self) -> Option<&MetalBackend> {
            Some(self)
        }

        fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
            ensure!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_bytes = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, n * k * 4) };
            let b_buf = if n * k >= 65_536 {
                g.get_or_upload_bytes((b.as_ptr() as usize, n * k * 4), b_bytes)
            } else {
                g.upload_shared_f32(&b[..n * k])
            };
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_f32(cb, m, n, k, &a_buf, &b_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
            Ok(())
        }

        fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()> {
            ensure!(a.len() >= m * k && b_f16.len() >= n * k && c.len() >= m * n);
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_bytes = unsafe { std::slice::from_raw_parts(b_f16.as_ptr() as *const u8, n * k * 2) };
            let b_buf = g.get_or_upload_bytes((b_f16.as_ptr() as usize, n * k * 2), b_bytes);
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_f16(cb, m, n, k, &a_buf, &b_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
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
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_bytes = unsafe { std::slice::from_raw_parts(b_q8.as_ptr() as *const u8, n * k) };
            let b_buf = g.get_or_upload_bytes((b_q8.as_ptr() as usize, n * k), b_bytes);
            let s_bytes = unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, n * 4) };
            let s_buf = g.get_or_upload_bytes((scales.as_ptr() as usize, n * 4), s_bytes);
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_q8(cb, m, n, k, &a_buf, &b_buf, &s_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
            Ok(())
        }

        fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()> {
            let blocks = (k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
            let row_bytes = blocks * Q4_0_BLOCK_BYTES;
            ensure!(a.len() >= m * k && b_q4.len() >= n * row_bytes && c.len() >= m * n);
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_buf = g.get_or_upload_bytes((b_q4.as_ptr() as usize, n * row_bytes), &b_q4[..n * row_bytes]);
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_q4_0(cb, m, n, k, &a_buf, &b_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
            Ok(())
        }

        fn gemm_q3_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q3: &[u8], c: &mut [f32]) -> Result<()> {
            let blocks = (k + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
            let row_bytes = blocks * Q3_0_BLOCK_BYTES;
            ensure!(a.len() >= m * k && b_q3.len() >= n * row_bytes && c.len() >= m * n);
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_buf = g.get_or_upload_bytes((b_q3.as_ptr() as usize, n * row_bytes), &b_q3[..n * row_bytes]);
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_q3_0(cb, m, n, k, &a_buf, &b_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
            Ok(())
        }

        fn gemm_nvfp4(&self, m: usize, n: usize, k: usize, a: &[f32], b_nvfp4: &[u8], c: &mut [f32]) -> Result<()> {
            let need = n * (k / 2) + n * (k / 16) + 4;
            ensure!(a.len() >= m * k && b_nvfp4.len() >= need && c.len() >= m * n);
            let mut g = self.lock()?;
            let a_buf = g.upload_shared_f32(&a[..m * k]);
            let b_buf = g.get_or_upload_bytes((b_nvfp4.as_ptr() as usize, need), &b_nvfp4[..need]);
            let c_buf = g.alloc_shared_f32(m * n);
            let cb = g.queue.new_command_buffer();
            g.encode_gemm_nvfp4(cb, m, n, k, &a_buf, &b_buf, &c_buf);
            cb.commit();
            cb.wait_until_completed();
            MetalInner::read_shared_f32(&c_buf, &mut c[..m * n]);
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
pub struct AccelerateBackend;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
impl Backend for AccelerateBackend {
    fn name(&self) -> &'static str {
        "apple-accelerate-amx"
    }

    fn gemm_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        ensure!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
        const CBLAS_ROW_MAJOR: i32 = 101;
        const CBLAS_NO_TRANS: i32 = 111;
        const CBLAS_TRANS: i32 = 112;
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
        Ok(())
    }

    fn gemm_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b_f16: &[u16], c: &mut [f32]) -> Result<()> {
        if m >= 8 {
            let mut b_f32 = vec![0.0f32; n * k];
            let b_addr = b_f32.as_mut_ptr() as usize;
            let total = n * k;
            let chunk = 32768usize;
            let n_chunks = (total + chunk - 1) / chunk;
            pool::parallel_for(n_chunks, |ci| {
                let s = ci * chunk;
                let e = (s + chunk).min(total);
                let dp = b_addr as *mut f32;
                for i in s..e {
                    unsafe { *dp.add(i) = f16::from_bits(b_f16[i]).to_f32() };
                }
            });
            self.gemm_f32(m, n, k, a, &b_f32, c)
        } else {
            ReferenceCpuBackend.gemm_f16(m, n, k, a, b_f16, c)
        }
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
        if m >= 8 {
            let mut b_f32 = vec![0.0f32; n * k];
            let b_addr = b_f32.as_mut_ptr() as usize;
            let chunk = 64usize;
            let n_chunks = (n + chunk - 1) / chunk;
            pool::parallel_for(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(n);
                for j in j0..j1 {
                    let s = scales[j];
                    let src = &b_q8[j * k..(j + 1) * k];
                    let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut f32).add(j * k), k) };
                    for p in 0..k {
                        dst[p] = (src[p] as f32) * s;
                    }
                }
            });
            self.gemm_f32(m, n, k, a, &b_f32, c)
        } else {
            ReferenceCpuBackend.gemm_q8(m, n, k, a, b_q8, scales, c)
        }
    }

    fn gemm_q4_0(&self, m: usize, n: usize, k: usize, a: &[f32], b_q4: &[u8], c: &mut [f32]) -> Result<()> {
        if m >= 12 {
            let blocks = (k + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
            let row_bytes = blocks * Q4_0_BLOCK_BYTES;
            let mut b_f32 = vec![0.0f32; n * k];
            let b_addr = b_f32.as_mut_ptr() as usize;
            let chunk = 64usize;
            let n_chunks = (n + chunk - 1) / chunk;
            pool::parallel_for(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(n);
                for j in j0..j1 {
                    let src = &b_q4[j * row_bytes..(j + 1) * row_bytes];
                    let dst = unsafe { std::slice::from_raw_parts_mut((b_addr as *mut f32).add(j * k), k) };
                    for blk in 0..blocks {
                        let off = blk * Q4_0_BLOCK_BYTES;
                        let s = f16::from_le_bytes([src[off], src[off + 1]]).to_f32();
                        let base = blk * Q4_0_GROUP_SIZE;
                        for p in 0..16 {
                            let byte = src[off + 2 + p];
                            let c0 = base + 2 * p;
                            if c0 < k {
                                dst[c0] = ((byte & 0x0F) as i32 - 8) as f32 * s;
                            }
                            if c0 + 1 < k {
                                dst[c0 + 1] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * s;
                            }
                        }
                    }
                }
            });
            self.gemm_f32(m, n, k, a, &b_f32, c)
        } else {
            ReferenceCpuBackend.gemm_q4_0(m, n, k, a, b_q4, c)
        }
    }
}
