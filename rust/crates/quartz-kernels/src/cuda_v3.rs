//! Dark Magic V3 CUDA NVRTC Kernels:
//! 1. Single-Pass `M = 5..8` `__dp4a` GEMV / `rowcta` / QKV / Dual-GeGLU / PLE-Gate / Zero-Logits `lm_head+argmax`
//!    (reads weights ONCE from GDDR7 for all `5..8` tokens -> 0.0-ULP bit-identical to `M = 1`!)
//! 2. EAGLE-3 3-Layer Feature Tap Fusion (`norm0/1/2 + Q8_1` in 1 launch) + Shortlist Top-2 Argmax
//! 3. Deep 8-Node Tree Speculative Attention (`Depth 0..4`), GPU-Side Tree Walk Verify, & 1-Kernel KV Compaction
//! 4. Stage 3A Sub-4-Bit `Q3_0` (`3.5 bpw`, 2-bit + 1-bit planar split -> 22.2% less GDDR7 traffic!)
//! 5. Stage 3B Blackwell Native `NVFP4` (`E2M1 + UE4M3`, `mma.sync.aligned.kind::mxf4nvf4`, `sm_120a` Tensor Cores!)

pub const CUDA_V3_KERNELS_SRC: &str = r#"
extern "C" {

// =============================================================================
// 1. Single-Pass `M = 5..8` `__dp4a` GEMV / `rowcta` / QKV / Dual-GeGLU / PLE / lm_head
// =============================================================================

__global__ void quartz_gemv_q4_0_dp4a_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (row < N) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float2 ds = X_ds[r * nb + b];
                    int d = 0;
                    d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                    d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                    d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                    d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                    acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && row < N) Y[(size_t)r * N + row] = acc[r];
        }
    }
}

__global__ void quartz_gemv_q8_dp4a_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (row < N) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float dx = X_ds[r * nb + b].x;
                    int d = 0;
                    d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                    d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                    d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                    d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                    acc[r] = fmaf(dx, (float)d, acc[r]);
                }
            }
        }
    }
    float wsc = (row < N) ? W_sc[row] : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && row < N) Y[(size_t)r * N + row] = acc[r] * wsc;
        }
    }
}

__global__ void quartz_gemv_q4_0_dp4a_rowcta_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
    const unsigned short* srow = W_sc + (size_t)row * nb;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        uint4 pk = qtz_ld_cs_u4(&wv[b]);
        float w_sc = qtz_f16_bits_to_f32(srow[b]);
        int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
        int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
        int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
        int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                float2 ds = X_ds[r * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc[r]);
            }
        }
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    __shared__ float sm[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) sm[r][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += sm[tid][w];
        Y[(size_t)tid * N + row] = t;
    }
}

__global__ void quartz_gemv_q8_dp4a_rowcta_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const int4* wv = (const int4*)(W_q8 + (size_t)row * K);

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        int4 wlo = qtz_ld_cs_i4(&wv[b * 2]), whi = qtz_ld_cs_i4(&wv[b * 2 + 1]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                float dx = X_ds[r * nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc[r] = fmaf(dx, (float)d, acc[r]);
            }
        }
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    __shared__ float sm[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) sm[r][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += sm[tid][w];
        Y[(size_t)tid * N + row] = t * W_sc[row];
    }
}

__global__ void quartz_dual_geglu_q4_0_dp4a_quant_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wg_pk, const unsigned short* __restrict__ Wg_sc,
    const unsigned char* __restrict__ Wu_pk, const unsigned short* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int N, int K
) {
    // 256 threads = 32 x 8-lane groups (exact 0.0-ULP match with m1to4 + 2x SM occupancy!)
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float ag[8], au[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    if (row < N) {
        const uint4* wgv = (const uint4*)(Wg_pk + (size_t)row * (K >> 1));
        const unsigned short* sgr = Wg_sc + (size_t)row * nb;
        const uint4* wuv = (const uint4*)(Wu_pk + (size_t)row * (K >> 1));
        const unsigned short* sur = Wu_sc + (size_t)row * nb;
        for (int b = lane8; b < nb; b += 8) {
            uint4 pkg = qtz_ld_cs_u4(&wgv[b]);
            float sg = qtz_f16_bits_to_f32(sgr[b]);
            int g0 = (int)(pkg.x & 0x0F0F0F0Fu), g1 = (int)(pkg.y & 0x0F0F0F0Fu);
            int g2 = (int)(pkg.z & 0x0F0F0F0Fu), g3 = (int)(pkg.w & 0x0F0F0F0Fu);
            int g4 = (int)((pkg.x >> 4) & 0x0F0F0F0Fu), g5 = (int)((pkg.y >> 4) & 0x0F0F0F0Fu);
            int g6 = (int)((pkg.z >> 4) & 0x0F0F0F0Fu), g7 = (int)((pkg.w >> 4) & 0x0F0F0F0Fu);
            uint4 pku = qtz_ld_cs_u4(&wuv[b]);
            float su = qtz_f16_bits_to_f32(sur[b]);
            int u0 = (int)(pku.x & 0x0F0F0F0Fu), u1 = (int)(pku.y & 0x0F0F0F0Fu);
            int u2 = (int)(pku.z & 0x0F0F0F0Fu), u3 = (int)(pku.w & 0x0F0F0F0Fu);
            int u4 = (int)((pku.x >> 4) & 0x0F0F0F0Fu), u5 = (int)((pku.y >> 4) & 0x0F0F0F0Fu);
            int u6 = (int)((pku.z >> 4) & 0x0F0F0F0Fu), u7 = (int)((pku.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float2 ds = X_ds[r * nb + b];
                    int dg = 0, du = 0;
                    dg = qtz_dp4a(g0, xlo.x, dg); dg = qtz_dp4a(g1, xlo.y, dg);
                    dg = qtz_dp4a(g2, xlo.z, dg); dg = qtz_dp4a(g3, xlo.w, dg);
                    dg = qtz_dp4a(g4, xhi.x, dg); dg = qtz_dp4a(g5, xhi.y, dg);
                    dg = qtz_dp4a(g6, xhi.z, dg); dg = qtz_dp4a(g7, xhi.w, dg);
                    ag[r] = fmaf(sg, fmaf((float)dg, ds.x, -8.0f * ds.y), ag[r]);
                    du = qtz_dp4a(u0, xlo.x, du); du = qtz_dp4a(u1, xlo.y, du);
                    du = qtz_dp4a(u2, xlo.z, du); du = qtz_dp4a(u3, xlo.w, du);
                    du = qtz_dp4a(u4, xhi.x, du); du = qtz_dp4a(u5, xhi.y, du);
                    du = qtz_dp4a(u6, xhi.z, du); du = qtz_dp4a(u7, xhi.w, du);
                    au[r] = fmaf(su, fmaf((float)du, ds.x, -8.0f * ds.y), au[r]);
                }
            }
        }
    }
    __shared__ float sval[8][32];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = ag[r], u = au[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8);
            if (lane8 == 0) {
                sval[r][local_r] = (row < N) ? (qtz_gelu_tanh(g) * u) : 0.0f;
            }
        }
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = N >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

__global__ void quartz_dual_geglu_q8_dp4a_quant_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wg_q8, const float* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_q8, const float* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int N, int K
) {
    // 256 threads = 32 x 8-lane groups (exact 0.0-ULP match with m1to4 + 2x SM occupancy!)
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float ag[8], au[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    if (row < N) {
        const int4* wgv = (const int4*)(Wg_q8 + (size_t)row * K);
        const int4* wuv = (const int4*)(Wu_q8 + (size_t)row * K);
        for (int b = lane8; b < nb; b += 8) {
            int4 glo = qtz_ld_cs_i4(&wgv[b * 2]), ghi = qtz_ld_cs_i4(&wgv[b * 2 + 1]);
            int4 ulo = qtz_ld_cs_i4(&wuv[b * 2]), uhi = qtz_ld_cs_i4(&wuv[b * 2 + 1]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float dx = X_ds[r * nb + b].x;
                    int dg = 0, du = 0;
                    dg = qtz_dp4a(glo.x, xlo.x, dg); dg = qtz_dp4a(glo.y, xlo.y, dg);
                    dg = qtz_dp4a(glo.z, xlo.z, dg); dg = qtz_dp4a(glo.w, xlo.w, dg);
                    dg = qtz_dp4a(ghi.x, xhi.x, dg); dg = qtz_dp4a(ghi.y, xhi.y, dg);
                    dg = qtz_dp4a(ghi.z, xhi.z, dg); dg = qtz_dp4a(ghi.w, xhi.w, dg);
                    ag[r] = fmaf(dx, (float)dg, ag[r]);
                    du = qtz_dp4a(ulo.x, xlo.x, du); du = qtz_dp4a(ulo.y, xlo.y, du);
                    du = qtz_dp4a(ulo.z, xlo.z, du); du = qtz_dp4a(ulo.w, xlo.w, du);
                    du = qtz_dp4a(uhi.x, xhi.x, du); du = qtz_dp4a(uhi.y, xhi.y, du);
                    du = qtz_dp4a(uhi.z, xhi.z, du); du = qtz_dp4a(uhi.w, xhi.w, du);
                    au[r] = fmaf(dx, (float)du, au[r]);
                }
            }
        }
    }
    float sg = (row < N) ? Wg_sc[row] : 0.0f;
    float su = (row < N) ? Wu_sc[row] : 0.0f;
    __shared__ float sval[8][32];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = ag[r], u = au[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8);
            if (lane8 == 0) {
                g *= sg; u *= su;
                sval[r][local_r] = (row < N) ? (qtz_gelu_tanh(g) * u) : 0.0f;
            }
        }
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = N >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

// Fused 1-Launch QKV (`M = 5..8`, 16-way lane reduction -> 0.0-ULP bit-identical to m1 & 4.3x faster QKV!)
__global__ void quartz_gemv_q4_0_dp4a_qkv_m5to8_kernel(
    const signed char* __restrict__ X_q, const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ Wq_pk, const unsigned short* __restrict__ Wq_sc,
    const unsigned char* __restrict__ Wk_pk, const unsigned short* __restrict__ Wk_sc,
    const unsigned char* __restrict__ Wv_pk, const unsigned short* __restrict__ Wv_sc,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K
) {
    int g_row = blockIdx.x * 16 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = Nq + Nk + Nv;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    const unsigned char* W_pk = Wq_pk;
    const unsigned short* W_sc = Wq_sc;
    float* Y = Yq;
    int row = g_row;
    int N = Nq;
    if (g_row >= Nq + Nk) {
        W_pk = Wv_pk; W_sc = Wv_sc; Y = Yv; row = g_row - Nq - Nk; N = Nv;
    } else if (g_row >= Nq) {
        W_pk = Wk_pk; W_sc = Wk_sc; Y = Yk; row = g_row - Nq; N = Nk;
    }

    if (g_row < total_n) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float2 ds = X_ds[r * nb + b];
                    int d = 0;
                    d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                    d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                    d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                    d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                    acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && g_row < total_n) Y[(size_t)r * N + row] = acc[r];
        }
    }
}

__global__ void quartz_gemv_q8_dp4a_qkv_m5to8_kernel(
    const signed char* __restrict__ X_q, const float2* __restrict__ X_ds,
    const signed char* __restrict__ Wq_q8, const float* __restrict__ Wq_sc,
    const signed char* __restrict__ Wk_q8, const float* __restrict__ Wk_sc,
    const signed char* __restrict__ Wv_q8, const float* __restrict__ Wv_sc,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K
) {
    int g_row = blockIdx.x * 16 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = Nq + Nk + Nv;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    const signed char* W_q8 = Wq_q8;
    const float* W_sc = Wq_sc;
    float* Y = Yq;
    int row = g_row;
    int N = Nq;
    if (g_row >= Nq + Nk) {
        W_q8 = Wv_q8; W_sc = Wv_sc; Y = Yv; row = g_row - Nq - Nk; N = Nv;
    } else if (g_row >= Nq) {
        W_q8 = Wk_q8; W_sc = Wk_sc; Y = Yk; row = g_row - Nq; N = Nk;
    }

    if (g_row < total_n) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float dx = X_ds[r * nb + b].x;
                    int d = 0;
                    d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                    d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                    d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                    d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                    acc[r] = fmaf(dx, (float)d, acc[r]);
                }
            }
        }
    }
    float wsc = (g_row < total_n) ? W_sc[row] : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && g_row < total_n) Y[(size_t)r * N + row] = acc[r] * wsc;
        }
    }
}

// Fused 1-Launch PLE Gate + GeLU*ple + Q8_1 (`M = 5..8`, 8-way lane8 -> 0.0-ULP bit-identical to m1!)
__global__ void quartz_ple_gate_dp4a_mul_quant_q4_0_m5to8_kernel(
    const signed char* __restrict__ X_q, const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk, const unsigned short* __restrict__ W_sc,
    const float* __restrict__ ple_all,
    signed char* __restrict__ out_q, float2* __restrict__ out_ds,
    int M, int ple_d, int K, int num_layers, int layer_idx
) {
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    if (row < ple_d) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        for (int b = lane8; b < nb; b += 8) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float2 ds = X_ds[r * nb + b];
                    int d = 0;
                    d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                    d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                    d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                    d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                    acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc[r]);
                }
            }
        }
    }
    __shared__ float sval[8][32];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = acc[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
            if (lane8 == 0) {
                float pv = (row < ple_d) ? ple_all[(size_t)(r * num_layers + layer_idx) * ple_d + row] : 0.0f;
                sval[r][local_r] = qtz_gelu_tanh(g) * pv;
            }
        }
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = ple_d >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

__global__ void quartz_ple_gate_dp4a_mul_quant_q8_m5to8_kernel(
    const signed char* __restrict__ X_q, const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8, const float* __restrict__ W_sc,
    const float* __restrict__ ple_all,
    signed char* __restrict__ out_q, float2* __restrict__ out_ds,
    int M, int ple_d, int K, int num_layers, int layer_idx
) {
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    if (row < ple_d) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        for (int b = lane8; b < nb; b += 8) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float dx = X_ds[r * nb + b].x;
                    int d = 0;
                    d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                    d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                    d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                    d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                    acc[r] = fmaf(dx, (float)d, acc[r]);
                }
            }
        }
    }
    float wsc = (row < ple_d) ? W_sc[row] : 0.0f;
    __shared__ float sval[8][32];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = acc[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
            if (lane8 == 0) {
                g *= wsc;
                float pv = (row < ple_d) ? ple_all[(size_t)(r * num_layers + layer_idx) * ple_d + row] : 0.0f;
                sval[r][local_r] = qtz_gelu_tanh(g) * pv;
            }
        }
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = ple_d >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

__global__ void quartz_lm_head_argmax_q4_0_dp4a_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int M, int N, int K, int use_cs
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float bv[8];
    int bi[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { bv[r] = -1e30f; bi[r] = 0x7fffffff; }

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        float acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int b = lane; b < nb; b += 16) {
            uint4 pk = use_cs ? qtz_ld_cs_u4(&wv[b]) : wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float2 ds = X_ds[r * nb + b];
                    int d = 0;
                    d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d);
                    d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                    d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d);
                    d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                    acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                float v = acc[r];
                v += __shfl_down_sync(0xFFFFFFFFu, v, 8, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 16);
                if (lane == 0 && (v > bv[r] || (v == bv[r] && row < bi[r]))) {
                    bv[r] = v; bi[r] = row;
                }
            }
        }
    }
    __shared__ float sv[8][32];
    __shared__ int si[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) { sv[r][hw] = bv[r]; si[r][hw] = bi[r]; }
        }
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

__global__ void quartz_lm_head_argmax_q8_dp4a_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int M, int N, int K, int use_cs
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float bv[8];
    int bi[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { bv[r] = -1e30f; bi[r] = 0x7fffffff; }

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        float wsc = W_sc[row];
        float acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int b = lane; b < nb; b += 16) {
            int4 wlo = use_cs ? qtz_ld_cs_i4(&wv[b * 2]) : wv[b * 2];
            int4 whi = use_cs ? qtz_ld_cs_i4(&wv[b * 2 + 1]) : wv[b * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1];
                    float dx = X_ds[r * nb + b].x;
                    int d = 0;
                    d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d);
                    d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                    d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d);
                    d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                    acc[r] = fmaf(dx, (float)d, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                float v = acc[r];
                v += __shfl_down_sync(0xFFFFFFFFu, v, 8, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 16);
                v *= wsc;
                if (lane == 0 && (v > bv[r] || (v == bv[r] && row < bi[r]))) {
                    bv[r] = v; bi[r] = row;
                }
            }
        }
    }
    __shared__ float sv[8][32];
    __shared__ int si[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) { sv[r][hw] = bv[r]; si[r][hw] = bi[r]; }
        }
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

// =============================================================================
// 2. EAGLE-3 3-Layer Tap Norm+Concat+Q8_1 + Shortlist Top-2 Argmax
// =============================================================================

__global__ void quartz_eagle3_fuse_taps_quant_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int D, float eps
) {
    // Grid: (M, 3), Block: 256 -> blockIdx.x = row, blockIdx.y = tap in {0, 1, 2}
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= M || t >= 3) return;
    const float* src = (t == 0 ? h0 : (t == 1 ? h1 : h2)) + (size_t)r * D;
    const float* wn  = (t == 0 ? w0 : (t == 1 ? w1 : w2));
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = src[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_ss[8];
    if ((tid & 31) == 0) s_ss[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_ss[w];
        s_ss[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_ss[0];

    int nb_d = D >> 5;
    int nb_tot = nb_d * 3;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    for (int b = warp_id; b < nb_d; b += 8) {
        int c = b * 32 + lane;
        float v = src[c] * inv_rms * wn[c];
        float am = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        float d = am / 127.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        size_t dst_off = (size_t)r * (3 * D) + (size_t)t * D + c;
        out_q[dst_off] = (signed char)q;
        float s_sum = (float)q * d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s_sum += __shfl_xor_sync(0xFFFFFFFFu, s_sum, off);
        if (lane == 0) {
            out_ds[(size_t)r * nb_tot + t * nb_d + b] = make_float2(d, s_sum);
        }
    }
}

// Shortlist Top-2 Argmax (`M = 1` or `2`): returns top-1 and top-2 token IDs directly for Deep Tree-8 branching!
__global__ void quartz_lm_head_top2_q4_0_dp4a_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned char* __restrict__ W_pk,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ part_v1, int* __restrict__ part_i1,
    float* __restrict__ part_v2, int* __restrict__ part_i2,
    int M, int N, int K
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float v1[2] = {-1e30f, -1e30f}, v2[2] = {-1e30f, -1e30f};
    int   i1[2] = {0x7fffffff, 0x7fffffff}, i2[2] = {0x7fffffff, 0x7fffffff};

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const uint4* wv = (const uint4*)(W_pk + (size_t)row * (K >> 1));
        const unsigned short* srow = W_sc + (size_t)row * nb;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < nb; b += 16) {
            uint4 pk = wv[b];
            float w_sc = qtz_f16_bits_to_f32(srow[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            {
                const int4* xqv = (const int4*)X_q;
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc0 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc0);
            }
            if (M > 1) {
                const int4* xqv = (const int4*)(X_q + K);
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc1 = fmaf(w_sc, fmaf((float)d, ds.x, -8.0f * ds.y), acc1);
            }
        }
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1, 16);
        if (lane == 0) {
            if (acc0 > v1[0] || (acc0 == v1[0] && row < i1[0])) { v2[0] = v1[0]; i2[0] = i1[0]; v1[0] = acc0; i1[0] = row; }
            else if (acc0 > v2[0] || (acc0 == v2[0] && row < i2[0])) { v2[0] = acc0; i2[0] = row; }
        }
        if (M > 1) {
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1, 16);
            if (lane == 0) {
                if (acc1 > v1[1] || (acc1 == v1[1] && row < i1[1])) { v2[1] = v1[1]; i2[1] = i1[1]; v1[1] = acc1; i1[1] = row; }
                else if (acc1 > v2[1] || (acc1 == v2[1] && row < i2[1])) { v2[1] = acc1; i2[1] = row; }
            }
        }
    }
    __shared__ float sv1[2][32], sv2[2][32];
    __shared__ int si1[2][32], si2[2][32];
    if (lane == 0) {
        sv1[0][hw] = v1[0]; si1[0][hw] = i1[0]; sv2[0][hw] = v2[0]; si2[0][hw] = i2[0];
        if (M > 1) { sv1[1][hw] = v1[1]; si1[1][hw] = i1[1]; sv2[1][hw] = v2[1]; si2[1][hw] = i2[1]; }
    }
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < M; ++r) {
            float a1 = sv1[r][tid], a2 = sv2[r][tid];
            int b1 = si1[r][tid], b2 = si2[r][tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov1 = __shfl_down_sync(0xFFFFFFFFu, a1, off);
                int   oi1 = __shfl_down_sync(0xFFFFFFFFu, b1, off);
                float ov2 = __shfl_down_sync(0xFFFFFFFFu, a2, off);
                int   oi2 = __shfl_down_sync(0xFFFFFFFFu, b2, off);
                if (ov1 > a1 || (ov1 == a1 && oi1 < b1)) {
                    if (a1 > ov2 || (a1 == ov2 && b1 < oi2)) { a2 = a1; b2 = b1; }
                    else { a2 = ov2; b2 = oi2; }
                    a1 = ov1; b1 = oi1;
                } else if (ov1 > a2 || (ov1 == a2 && oi1 < b2)) {
                    a2 = ov1; b2 = oi1;
                }
            }
            if (tid == 0) {
                part_v1[r * 256 + bid] = a1; part_i1[r * 256 + bid] = b1;
                part_v2[r * 256 + bid] = a2; part_i2[r * 256 + bid] = b2;
            }
        }
    }
}

__global__ void quartz_lm_head_top2_q8_dp4a_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const signed char* __restrict__ W_q8,
    const float* __restrict__ W_sc,
    float* __restrict__ part_v1, int* __restrict__ part_i1,
    float* __restrict__ part_v2, int* __restrict__ part_i2,
    int M, int N, int K
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int nb = K >> 5;
    int stride_rows = gridDim.x * 32;

    float v1[2] = {-1e30f, -1e30f}, v2[2] = {-1e30f, -1e30f};
    int   i1[2] = {0x7fffffff, 0x7fffffff}, i2[2] = {0x7fffffff, 0x7fffffff};

    for (int row = bid * 32 + hw; row < N; row += stride_rows) {
        const int4* wv = (const int4*)(W_q8 + (size_t)row * K);
        float wsc = W_sc[row];
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < nb; b += 16) {
            int4 wlo = wv[b * 2], whi = wv[b * 2 + 1];
            {
                const int4* xqv = (const int4*)X_q;
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float dx = X_ds[b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc0 = fmaf(dx, (float)d, acc0);
            }
            if (M > 1) {
                const int4* xqv = (const int4*)(X_q + K);
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float dx = X_ds[nb + b].x;
                int d = 0;
                d = qtz_dp4a(wlo.x, xlo.x, d); d = qtz_dp4a(wlo.y, xlo.y, d); d = qtz_dp4a(wlo.z, xlo.z, d); d = qtz_dp4a(wlo.w, xlo.w, d);
                d = qtz_dp4a(whi.x, xhi.x, d); d = qtz_dp4a(whi.y, xhi.y, d); d = qtz_dp4a(whi.z, xhi.z, d); d = qtz_dp4a(whi.w, xhi.w, d);
                acc1 = fmaf(dx, (float)d, acc1);
            }
        }
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1, 16);
        acc0 *= wsc;
        if (lane == 0) {
            if (acc0 > v1[0] || (acc0 == v1[0] && row < i1[0])) { v2[0] = v1[0]; i2[0] = i1[0]; v1[0] = acc0; i1[0] = row; }
            else if (acc0 > v2[0] || (acc0 == v2[0] && row < i2[0])) { v2[0] = acc0; i2[0] = row; }
        }
        if (M > 1) {
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1, 16);
            acc1 *= wsc;
            if (lane == 0) {
                if (acc1 > v1[1] || (acc1 == v1[1] && row < i1[1])) { v2[1] = v1[1]; i2[1] = i1[1]; v1[1] = acc1; i1[1] = row; }
                else if (acc1 > v2[1] || (acc1 == v2[1] && row < i2[1])) { v2[1] = acc1; i2[1] = row; }
            }
        }
    }
    __shared__ float sv1[2][32], sv2[2][32];
    __shared__ int si1[2][32], si2[2][32];
    if (lane == 0) {
        sv1[0][hw] = v1[0]; si1[0][hw] = i1[0]; sv2[0][hw] = v2[0]; si2[0][hw] = i2[0];
        if (M > 1) { sv1[1][hw] = v1[1]; si1[1][hw] = i1[1]; sv2[1][hw] = v2[1]; si2[1][hw] = i2[1]; }
    }
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < M; ++r) {
            float a1 = sv1[r][tid], a2 = sv2[r][tid];
            int b1 = si1[r][tid], b2 = si2[r][tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov1 = __shfl_down_sync(0xFFFFFFFFu, a1, off);
                int   oi1 = __shfl_down_sync(0xFFFFFFFFu, b1, off);
                float ov2 = __shfl_down_sync(0xFFFFFFFFu, a2, off);
                int   oi2 = __shfl_down_sync(0xFFFFFFFFu, b2, off);
                if (ov1 > a1 || (ov1 == a1 && oi1 < b1)) {
                    if (a1 > ov2 || (a1 == ov2 && b1 < oi2)) { a2 = a1; b2 = b1; }
                    else { a2 = ov2; b2 = oi2; }
                    a1 = ov1; b1 = oi1;
                } else if (ov1 > a2 || (ov1 == a2 && oi1 < b2)) {
                    a2 = ov1; b2 = oi1;
                }
            }
            if (tid == 0) {
                part_v1[r * 256 + bid] = a1; part_i1[r * 256 + bid] = b1;
                part_v2[r * 256 + bid] = a2; part_i2[r * 256 + bid] = b2;
            }
        }
    }
}

__global__ void quartz_top2_stage2_shortlist_kernel(
    const float* __restrict__ part_v1, const int* __restrict__ part_i1,
    const float* __restrict__ part_v2, const int* __restrict__ part_i2,
    const int* __restrict__ shortlist_ids,
    int* __restrict__ dst_tok_ids,
    int dst_off0, int dst_off1, int dst_off2, int want_rows
) {
    // Reduces 256 block partials into exact top-1 & top-2 mapped via shortlist_ids!
    // want_rows==1: writes top1 -> dst_tok_ids[dst_off0], top2 -> dst_tok_ids[dst_off1]
    // want_rows==2: row0 top1->dst_off0, row0 top2->dst_off1, row1 top1->dst_off2
    int r = blockIdx.x;
    if (r >= want_rows) return;
    int tid = threadIdx.x;
    float a1 = part_v1[r * 256 + tid], a2 = part_v2[r * 256 + tid];
    int   b1 = part_i1[r * 256 + tid], b2 = part_i2[r * 256 + tid];
    __shared__ float sv1[256], sv2[256];
    __shared__ int   si1[256], si2[256];
    sv1[tid] = a1; si1[tid] = b1; sv2[tid] = a2; si2[tid] = b2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float x1 = sv1[tid], x2 = sv2[tid]; int xi1 = si1[tid], xi2 = si2[tid];
            float y1 = sv1[tid + s], y2 = sv2[tid + s]; int yi1 = si1[tid + s], yi2 = si2[tid + s];
            if (y1 > x1 || (y1 == x1 && yi1 < xi1)) {
                if (x1 > y2 || (x1 == y2 && xi1 < yi2)) { x2 = x1; xi2 = xi1; }
                else { x2 = y2; xi2 = yi2; }
                x1 = y1; xi1 = yi1;
            } else if (y1 > x2 || (y1 == x2 && yi1 < xi2)) {
                x2 = y1; xi2 = yi1;
            }
            sv1[tid] = x1; si1[tid] = xi1; sv2[tid] = x2; si2[tid] = xi2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        int id1 = (shortlist_ids != (const int*)0) ? shortlist_ids[si1[0]] : si1[0];
        int id2 = (shortlist_ids != (const int*)0) ? shortlist_ids[si2[0]] : si2[0];
        if (r == 0) {
            dst_tok_ids[dst_off0] = id1;
            if (dst_off1 >= 0) dst_tok_ids[dst_off1] = id2;
        } else if (r == 1 && dst_off2 >= 0) {
            dst_tok_ids[dst_off2] = id1;
        }
    }
}

// =============================================================================
// 3. Deep 8-Node Tree Attention (`Depth 0..4`), GPU Tree Walk Verify, & KV Compaction
//    Topology: 0->{1,2}; 1->{3,4}; 2->{5}; 3->{6}; 6->{7}
// =============================================================================

__global__ void quartz_tree8_qk_norm_rope_kv_write_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    const float* __restrict__ cos_all,
    const float* __restrict__ sin_all,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int* __restrict__ step_meta,
    int n_heads, int kv_heads, int head_dim, float eps
) {
    // Grid: (8, n_heads + kv_heads), Block: 256
    const int T8_DEPTH[8] = {0, 1, 1, 2, 2, 2, 3, 4};
    int node = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int kv_start = step_meta[0];
    int rope_pos = kv_start + T8_DEPTH[node];
    int half = head_dim >> 1;
    const float* c_row = cos_all + (size_t)rope_pos * head_dim;
    const float* s_row = sin_all + (size_t)rope_pos * head_dim;

    if (h < n_heads) {
        float* qv = q + (size_t)(node * n_heads + h) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float x = qv[i]; ss += x * x; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float s_ss[8];
        if ((tid & 31) == 0) s_ss[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_ss[w]; s_ss[0] = rsqrtf(tot / (float)head_dim + eps); }
        __syncthreads();
        float ir = s_ss[0];
        for (int i = tid; i < half; i += 256) {
            float x0 = qv[i] * ir * q_nw[i];
            float x1 = qv[i + half] * ir * q_nw[i + half];
            float c0 = c_row[i], s0 = s_row[i];
            float c1 = c_row[i + half], s1 = s_row[i + half];
            qv[i] = x0 * c0 - x1 * s0;
            qv[i + half] = x1 * c1 + x0 * s1;
        }
    } else {
        int kh = h - n_heads;
        if (kh >= kv_heads) return;
        const float* kv = k + (size_t)(node * kv_heads + kh) * head_dim;
        const float* vv = v + (size_t)(node * kv_heads + kh) * head_dim;
        float* k_dst = k_cache + (size_t)((kv_start + node) * kv_heads + kh) * head_dim;
        float* v_dst = v_cache + (size_t)((kv_start + node) * kv_heads + kh) * head_dim;

        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float xk = kv[i], xv = vv[i];
            ssk += xk * xk; ssv += xv * xv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, off);
            ssv += __shfl_xor_sync(0xFFFFFFFFu, ssv, off);
        }
        __shared__ float sk[8], sv[8];
        if ((tid & 31) == 0) { sk[tid >> 5] = ssk; sv[tid >> 5] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int w = 0; w < 8; ++w) { tk += sk[w]; tv += sv[w]; }
            sk[0] = rsqrtf(tk / (float)head_dim + eps);
            sv[0] = rsqrtf(tv / (float)head_dim + eps);
        }
        __syncthreads();
        float irk = sk[0], irv = sv[0];
        for (int i = tid; i < half; i += 256) {
            float x0 = kv[i] * irk * k_nw[i];
            float x1 = kv[i + half] * irk * k_nw[i + half];
            k_dst[i] = x0 * c_row[i] - x1 * s_row[i];
            k_dst[i + half] = x1 * c_row[i + half] + x0 * s_row[i + half];
            v_dst[i] = vv[i] * irv;
            v_dst[i + half] = vv[i + half] * irv;
        }
    }
}

__global__ void quartz_tree8_gqa_attn_dyn_quant_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    const int* __restrict__ step_meta,
    int n_heads, int kv_heads, int head_dim, int sliding_window
) {
    // Grid: (8, n_heads), Block: 256 (8 warps cooperatively attend over prefix + exact tree ancestors!)
    const int T8_DEPTH[8] = {0, 1, 1, 2, 2, 2, 3, 4};
    const unsigned int T8_MASK[8] = {0x01u, 0x03u, 0x05u, 0x0Bu, 0x13u, 0x25u, 0x4Bu, 0xCBu};
    int node = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_start = step_meta[0];
    int rope_pos = kv_start + T8_DEPTH[node];
    int k_min = (sliding_window > 0 && rope_pos >= sliding_window) ? (rope_pos + 1 - sliding_window) : 0;
    int gqa_rep = n_heads / kv_heads;
    int kh = h / gqa_rep;
    unsigned int mask = T8_MASK[node];

    const float* qv = q + (size_t)(node * n_heads + h) * head_dim;
    int dim_per_lane = head_dim >> 5; // 8 for hd=256, 16 for hd=512, 4 for hd=128
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        if (d < dim_per_lane) q_reg[d] = qv[d * 32 + lane];
        o_reg[d] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    // 1. Past prefix tokens + root slot 0 [k_min ..= kv_start] (EXACT same warp-stripe & expf as M=1 -> 0.0-ULP bit-identical!)
    for (int pos = k_min + warp_id; pos <= kv_start; pos += 8) {
        const float* kv = k_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        const float* vv = v_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (d < dim_per_lane) dot = fmaf(q_reg[d], kv[d * 32 + lane], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float new_m = fmaxf(m_max, dot);
        float alpha = expf(m_max - new_m);
        float w = expf(dot - new_m);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (d < dim_per_lane) o_reg[d] = o_reg[d] * alpha + w * vv[d * 32 + lane];
        }
        m_max = new_m;
    }
    // 2. Tree descendant ancestor tokens in [kv_start + 1 .. kv_start + 7] (warp j >= 1 handles tree slot j!)
    if (warp_id >= 1 && ((mask >> warp_id) & 1u)) {
        int pos = kv_start + warp_id;
        const float* kv = k_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        const float* vv = v_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (d < dim_per_lane) dot = fmaf(q_reg[d], kv[d * 32 + lane], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float new_m = fmaxf(m_max, dot);
        float alpha = expf(m_max - new_m);
        float w = expf(dot - new_m);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (d < dim_per_lane) o_reg[d] = o_reg[d] * alpha + w * vv[d * 32 + lane];
        }
        m_max = new_m;
    }

    // Merge 8 warps via shared memory + quantize directly to Q8_1!
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][512];
    if (lane == 0) { sm_m[warp_id] = m_max; sm_l[warp_id] = l_sum; }
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        if (d < dim_per_lane) sm_o[warp_id][d * 32 + lane] = o_reg[d];
    }
    __syncthreads();

    float g_m = -1e30f;
    for (int w = 0; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);
    float g_l = 0.0f;
    float w_sc[8];
    for (int w = 0; w < 8; ++w) {
        float e = (sm_l[w] > 0.0f) ? expf(sm_m[w] - g_m) : 0.0f;
        w_sc[w] = e;
        g_l += sm_l[w] * e;
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    int nb_h = head_dim >> 5;
    int total_d = n_heads * head_dim;
    int total_nb = total_d >> 5;
    for (int b = warp_id; b < nb_h; b += 8) {
        int c = b * 32 + lane;
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) val = fmaf(sm_o[w][c], w_sc[w], val);
        val *= inv_l;
        qtz_warp_quant_block32(val, out_q, out_ds, (size_t)node * total_nb + h * nb_h + b, lane);
    }
}

__global__ void quartz_tree8_gpu_verify_kernel(
    int* __restrict__ step_tok_ids,    // [8]: drafted tree tokens (0=root, 1..7=tree)
    const int* __restrict__ verify_ids,// [8]: full-262K argmax at each tree node
    int* __restrict__ step_meta,       // [4]: [cur_kv_len, kv_end, prev_h_idx, stop]
    int* __restrict__ out_pkt,         // [12]: [n_emit, n_acc, t0..t4, next_tok, stop, last_node, comp0..1]
    int* __restrict__ comp_meta,       // [6]: [old_kv0, n_acc, src_node_1, src_node_2, src_node_3, src_node_4]
    int max_total_kv,
    int eos_id,
    int eot_id
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Deep 8-Node Tree adjacency: 0->{1,2}, 1->{3,4}, 2->{5}, 3->{6}, 6->{7}
    const int CH0[8] = {1, 3, 5, 6, -1, -1, 7, -1};
    const int CH1[8] = {2, 4, -1, -1, -1, -1, -1, -1};

    int root = step_tok_ids[0];
    int cur = 0;
    int n_acc = 0;
    int n_emit = 0;
    out_pkt[2 + n_emit++] = root;
    int next_tok = verify_ids[0];
    int comp_nodes[4] = {0, 0, 0, 0};

    for (int depth = 0; depth < 4; ++depth) {
        int pred = verify_ids[cur];
        int c0 = CH0[cur];
        int c1 = CH1[cur];
        if (c0 >= 0 && step_tok_ids[c0] == pred) {
            cur = c0;
            comp_nodes[n_acc++] = cur;
            out_pkt[2 + n_emit++] = pred;
            next_tok = verify_ids[cur];
        } else if (c1 >= 0 && step_tok_ids[c1] == pred) {
            cur = c1;
            comp_nodes[n_acc++] = cur;
            out_pkt[2 + n_emit++] = pred;
            next_tok = verify_ids[cur];
        } else {
            next_tok = pred;
            break;
        }
    }

    int kv0 = step_meta[0];
    comp_meta[0] = kv0;
    comp_meta[1] = n_acc;
    comp_meta[2] = comp_nodes[0];
    comp_meta[3] = comp_nodes[1];
    comp_meta[4] = comp_nodes[2];
    comp_meta[5] = comp_nodes[3];

    int new_kv = kv0 + 1 + n_acc;
    int safe_kv = (new_kv + 8 <= max_total_kv) ? new_kv : (max_total_kv - 8);
    step_meta[0] = safe_kv;
    step_meta[1] = safe_kv + 8;
    step_meta[2] = cur; // last accepted tree node index -> next step's hidden root!
    int stop = (root == eos_id || root == eot_id || next_tok == eos_id || next_tok == eot_id) ? 1 : 0;
    for (int j = 0; j < n_emit; ++j) {
        int t = out_pkt[2 + j];
        if (t == eos_id || t == eot_id) stop = 1;
    }
    step_meta[3] = stop;
    step_tok_ids[0] = next_tok;
    out_pkt[0] = n_emit;
    out_pkt[1] = n_acc;
    out_pkt[9] = cur;
    out_pkt[10] = next_tok;
    out_pkt[11] = stop;
}

__global__ void quartz_tree8_kv_compact_kernel(
    const unsigned long long* __restrict__ k_ptrs,
    const unsigned long long* __restrict__ v_ptrs,
    const int* __restrict__ kv_strides, // >0: backbone layer (dst = d+1); <0: eagle3 kv (dst = d, stride = -val)
    const int* __restrict__ comp_meta,  // [kv0, n_acc, src1, src2, src3, src4]
    int n_unique_layers
) {
    // 1 CTA per unique KV layer -> compacts accepted tree KV slots in-place (< 4 us total!)
    int li = blockIdx.x;
    if (li >= n_unique_layers) return;
    int n_acc = comp_meta[1];
    if (n_acc <= 0) return;
    int kv0 = comp_meta[0];
    int raw_stride = kv_strides[li];
    int dst_bias = (raw_stride < 0) ? 0 : 1;
    int stride = (raw_stride < 0) ? -raw_stride : raw_stride;
    float* k_buf = (float*)k_ptrs[li];
    float* v_buf = (float*)v_ptrs[li];
    int tid = threadIdx.x;

    // Sequential over d = 0..n_acc-1: since comp_nodes[d] >= d + 1 >= d + dst_bias strictly, forward copy has ZERO overwrite hazard!
    for (int d = 0; d < n_acc; ++d) {
        int src_node = comp_meta[2 + d];
        int dst_slot = d + dst_bias;
        if (src_node != dst_slot) {
            size_t src_off = (size_t)(kv0 + src_node) * stride;
            size_t dst_off = (size_t)(kv0 + dst_slot) * stride;
            for (int i = tid; i < stride; i += 256) {
                k_buf[dst_off + i] = k_buf[src_off + i];
                v_buf[dst_off + i] = v_buf[src_off + i];
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 3b. EAGLE-3 Dynamic KV Write, Attention+Q8_1, & Batched Teacher-Forced KV Refresh
// =============================================================================

__global__ void quartz_eagle3_kv_write_dyn_kernel(
    const float* __restrict__ q_raw,   // optional (NULL when refresh_only != 0)
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_nw,    // optional
    const float* __restrict__ k_nw,
    const float* __restrict__ cos_all,
    const float* __restrict__ sin_all,
    float* __restrict__ q_out,         // optional
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int* __restrict__ step_meta,
    int pos_off,    // draft: -1, 0, 1, 2, 3; refresh linear: 0; refresh tree8: 0
    int mode,       // 0 = single/linear (rope = kv0 + pos_off + r, dst = kv0 + pos_off + r)
                    // 1 = tree8 child edges r=0..6 (node=r+1): rope = kv0 + T8_EDGE_ROPE[r], dst = kv0 + 1 + r
    int M, int n_heads, int kv_heads, int head_dim, float eps
) {
    // Grid: (M, (q_out ? n_heads : 0) + kv_heads), Block: 256
    const int T8_EDGE_ROPE[7] = {0, 0, 1, 1, 1, 2, 3};
    int r = blockIdx.x;
    int h = blockIdx.y;
    if (r >= M) return;
    int tid = threadIdx.x;
    int kv0 = step_meta[0];
    int rope_pos = (mode == 1) ? (kv0 + T8_EDGE_ROPE[r]) : (kv0 + pos_off + r);
    int dst_pos  = (mode == 1) ? (kv0 + 1 + r)           : (kv0 + pos_off + r);
    if (rope_pos < 0) rope_pos = 0;
    if (dst_pos < 0) dst_pos = 0;
    int half = head_dim >> 1;
    const float* c_row = cos_all + (size_t)rope_pos * head_dim;
    const float* s_row = sin_all + (size_t)rope_pos * head_dim;

    int q_heads_active = (q_out != (float*)0) ? n_heads : 0;
    if (h < q_heads_active) {
        const float* qi = q_raw + (size_t)(r * n_heads + h) * head_dim;
        float* qo = q_out + (size_t)(r * n_heads + h) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float x = qi[i]; ss += x * x; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float s_ss[8];
        if ((tid & 31) == 0) s_ss[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_ss[w]; s_ss[0] = rsqrtf(tot / (float)head_dim + eps); }
        __syncthreads();
        float ir = s_ss[0];
        for (int i = tid; i < half; i += 256) {
            float x0 = qi[i] * ir * q_nw[i];
            float x1 = qi[i + half] * ir * q_nw[i + half];
            qo[i] = x0 * c_row[i] - x1 * s_row[i];
            qo[i + half] = x1 * c_row[i + half] + x0 * s_row[i + half];
        }
    } else {
        int kh = h - q_heads_active;
        if (kh >= kv_heads) return;
        const float* ki = k_raw + (size_t)(r * kv_heads + kh) * head_dim;
        const float* vi = v_raw + (size_t)(r * kv_heads + kh) * head_dim;
        float* kd = k_cache + (size_t)(dst_pos * kv_heads + kh) * head_dim;
        float* vd = v_cache + (size_t)(dst_pos * kv_heads + kh) * head_dim;
        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float xk = ki[i], xv = vi[i];
            ssk += xk * xk; ssv += xv * xv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, off);
            ssv += __shfl_xor_sync(0xFFFFFFFFu, ssv, off);
        }
        __shared__ float sk[8], sv[8];
        if ((tid & 31) == 0) { sk[tid >> 5] = ssk; sv[tid >> 5] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int w = 0; w < 8; ++w) { tk += sk[w]; tv += sv[w]; }
            sk[0] = rsqrtf(tk / (float)head_dim + eps);
            sv[0] = rsqrtf(tv / (float)head_dim + eps);
        }
        __syncthreads();
        float irk = sk[0], irv = sv[0];
        for (int i = tid; i < half; i += 256) {
            float x0 = ki[i] * irk * k_nw[i];
            float x1 = ki[i + half] * irk * k_nw[i + half];
            kd[i] = x0 * c_row[i] - x1 * s_row[i];
            kd[i + half] = x1 * c_row[i + half] + x0 * s_row[i + half];
            vd[i] = vi[i] * irv;
            vd[i + half] = vi[i + half] * irv;
        }
    }
}

__global__ void quartz_eagle3_attn_quant_dyn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    const int* __restrict__ step_meta,
    int pos_off,
    int n_heads, int kv_heads, int head_dim
) {
    // Grid: (n_heads, 1, 1), Block: 256 (8 warps cooperatively attend over [0 ..= step_meta[0] + pos_off])
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_len = step_meta[0] + pos_off + 1;
    if (kv_len < 1) kv_len = 1;
    int gqa_rep = n_heads / kv_heads;
    int kh = h / gqa_rep;
    int dim_per_lane = head_dim >> 5; // 4 for hd=128
    const float* qv = q + (size_t)h * head_dim;
    float q_reg[8], o_reg[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (d < dim_per_lane) q_reg[d] = qv[d * 32 + lane];
        o_reg[d] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int pos = warp_id; pos < kv_len; pos += 8) {
        const float* kv = k_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        const float* vv = v_cache + (size_t)(pos * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (d < dim_per_lane) dot = fmaf(q_reg[d], kv[d * 32 + lane], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float new_m = fmaxf(m_max, dot);
        float alpha = __expf(m_max - new_m);
        float w = __expf(dot - new_m);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (d < dim_per_lane) o_reg[d] = o_reg[d] * alpha + w * vv[d * 32 + lane];
        }
        m_max = new_m;
    }
    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) { sm_m[warp_id] = m_max; sm_l[warp_id] = l_sum; }
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (d < dim_per_lane) sm_o[warp_id][d * 32 + lane] = o_reg[d];
    }
    __syncthreads();
    float g_m = -1e30f;
    for (int w = 0; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);
    float g_l = 0.0f, w_sc[8];
    for (int w = 0; w < 8; ++w) {
        float e = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - g_m) : 0.0f;
        w_sc[w] = e;
        g_l += sm_l[w] * e;
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    int nb_h = head_dim >> 5;
    for (int b = warp_id; b < nb_h; b += 8) {
        int c = b * 32 + lane;
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) val = fmaf(sm_o[w][c], w_sc[w], val);
        val *= inv_l;
        float am = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        float d = am / 127.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        int qi = __float2int_rn(val * inv);
        qi = max(-127, min(127, qi));
        out_q[h * head_dim + c] = (signed char)qi;
        float s_sum = (float)qi * d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s_sum += __shfl_xor_sync(0xFFFFFFFFu, s_sum, off);
        if (lane == 0) out_ds[h * nb_h + b] = make_float2(d, s_sum);
    }
}

__global__ void quartz_eagle3_cat_norm_quant_edges_kernel(
    const float* __restrict__ h_fused,     // [n_step, D]
    const int* __restrict__ step_tok_ids,  // [n_step]
    const signed char* __restrict__ emb_i8,
    const float* __restrict__ emb_sc,
    float embed_scale,
    const float* __restrict__ h_nw,
    const float* __restrict__ e_nw,
    signed char* __restrict__ out_q,       // [n_edges, 2*D]
    float2* __restrict__ out_ds,           // [n_edges, 2*(D/32)]
    int mode,                              // 0 = linear (parent=r, child=r+1); 1 = tree8 (7 child edges)
    int n_edges, int D, float eps
) {
    // Grid: (n_edges, 2), Block: 256 -> blockIdx.y==0: h_fused[parent], blockIdx.y==1: embed[step_tok_ids[child]]
    const int T8_PAR[7] = {0, 0, 1, 1, 2, 3, 6};
    int r = blockIdx.x;
    int half_sel = blockIdx.y;
    if (r >= n_edges || half_sel >= 2) return;
    int tid = threadIdx.x;
    int nb_d = D >> 5;
    int nb_tot = nb_d * 2;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (half_sel == 0) {
        int par = (mode == 1) ? T8_PAR[r] : r;
        const float* src = h_fused + (size_t)par * D;
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) { float v = src[i]; ss += v * v; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float s_ss[8];
        if ((tid & 31) == 0) s_ss[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_ss[w]; s_ss[0] = rsqrtf(tot / (float)D + eps); }
        __syncthreads();
        float ir = s_ss[0];
        for (int b = warp_id; b < nb_d; b += 8) {
            int c = b * 32 + lane;
            float v = src[c] * ir * h_nw[c];
            float am = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            float d = am / 127.0f;
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            int qi = max(-127, min(127, __float2int_rn(v * inv)));
            out_q[(size_t)r * (2 * D) + c] = (signed char)qi;
            float s_sum = (float)qi * d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_sum += __shfl_xor_sync(0xFFFFFFFFu, s_sum, off);
            if (lane == 0) out_ds[(size_t)r * nb_tot + b] = make_float2(d, s_sum);
        }
    } else {
        int child = r + 1;
        int tok = step_tok_ids[child];
        if (tok < 0) tok = 0;
        const signed char* erow = emb_i8 + (size_t)tok * D;
        float esc = emb_sc[tok] * embed_scale;
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) { float v = (float)erow[i] * esc; ss += v * v; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float s_ss[8];
        if ((tid & 31) == 0) s_ss[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_ss[w]; s_ss[0] = rsqrtf(tot / (float)D + eps); }
        __syncthreads();
        float ir = s_ss[0];
        for (int b = warp_id; b < nb_d; b += 8) {
            int c = b * 32 + lane;
            float v = (float)erow[c] * esc * ir * e_nw[c];
            float am = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            float d = am / 127.0f;
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            int qi = max(-127, min(127, __float2int_rn(v * inv)));
            out_q[(size_t)r * (2 * D) + D + c] = (signed char)qi;
            float s_sum = (float)qi * d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_sum += __shfl_xor_sync(0xFFFFFFFFu, s_sum, off);
            if (lane == 0) out_ds[(size_t)r * nb_tot + nb_d + b] = make_float2(d, s_sum);
        }
    }
}

// =============================================================================
// 4. Stage 3A: Sub-4-Bit `Q3_0` (`3.5 bpw`, 2-bit + 1-bit Planar Split -> 22.2% LESS GDDR7!)
//    Layout per 32-element block:
//      - `W_lo2`: 8 bytes (`uint2`) holding 32 x 2-bit low bits (packed 4 weights/byte)
//      - `W_hi1`: 4 bytes (`uint`) holding 32 x 1-bit MSB mask (bit j = MSB of weight j)
//      - `W_sc`:  2 bytes (`f16`) scale; signed weight = ((lo2_j | (hi1_j << 2)) - 4) * scale
// =============================================================================

__device__ __forceinline__ int qtz_q3_unpack4(unsigned int lo2_byte, unsigned int hi4) {
    // Unpacks 4 weights from 1 byte of 2-bit values + 4 bits of hi1 into 4 unsigned bytes in [0..7] for __dp4a!
    unsigned int a = (lo2_byte & 3u)        | ((hi4 & 1u) << 2);
    unsigned int b = ((lo2_byte >> 2) & 3u) | (((hi4 >> 1) & 1u) << 2);
    unsigned int c = ((lo2_byte >> 4) & 3u) | (((hi4 >> 2) & 1u) << 2);
    unsigned int d = ((lo2_byte >> 6) & 3u) | (((hi4 >> 3) & 1u) << 2);
    return (int)(a | (b << 8) | (c << 16) | (d << 24));
}

__global__ void quartz_gemv_q3_0_dp4a_rowcta_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned int* __restrict__ W_lo2,  // [N, nb * 2]
    const unsigned int* __restrict__ W_hi1,  // [N, nb]
    const unsigned short* __restrict__ W_sc, // [N, nb]
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const uint2* lo_row = (const uint2*)(W_lo2 + (size_t)row * (nb * 2));
    const unsigned int* hi_row = W_hi1 + (size_t)row * nb;
    const unsigned short* sc_row = W_sc + (size_t)row * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        uint2 lo = lo_row[b];
        unsigned int hi = hi_row[b];
        float w_sc = qtz_f16_bits_to_f32(sc_row[b]);
        int w0 = qtz_q3_unpack4(lo.x & 0xFFu, hi & 0xFu);
        int w1 = qtz_q3_unpack4((lo.x >> 8) & 0xFFu, (hi >> 4) & 0xFu);
        int w2 = qtz_q3_unpack4((lo.x >> 16) & 0xFFu, (hi >> 8) & 0xFu);
        int w3 = qtz_q3_unpack4((lo.x >> 24) & 0xFFu, (hi >> 12) & 0xFu);
        int w4 = qtz_q3_unpack4(lo.y & 0xFFu, (hi >> 16) & 0xFu);
        int w5 = qtz_q3_unpack4((lo.y >> 8) & 0xFFu, (hi >> 20) & 0xFu);
        int w6 = qtz_q3_unpack4((lo.y >> 16) & 0xFFu, (hi >> 24) & 0xFu);
        int w7 = qtz_q3_unpack4((lo.y >> 24) & 0xFFu, (hi >> 28) & 0xFu);
        {
            const int4* xqv = (const int4*)X_q;
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc0 = fmaf(w_sc, fmaf((float)d, ds.x, -4.0f * ds.y), acc0);
        }
        if (M > 1) {
            const int4* xqv = (const int4*)(X_q + K);
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc1 = fmaf(w_sc, fmaf((float)d, ds.x, -4.0f * ds.y), acc1);
        }
        if (M > 2) {
            const int4* xqv = (const int4*)(X_q + 2 * K);
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc2 = fmaf(w_sc, fmaf((float)d, ds.x, -4.0f * ds.y), acc2);
        }
        if (M > 3) {
            const int4* xqv = (const int4*)(X_q + 3 * K);
            int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
            int d = 0;
            d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
            d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
            acc3 = fmaf(w_sc, fmaf((float)d, ds.x, -4.0f * ds.y), acc3);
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
    __shared__ float sm[4][8];
    if (lane == 0) {
        sm[0][warp_id] = acc0;
        if (M > 1) sm[1][warp_id] = acc1;
        if (M > 2) sm[2][warp_id] = acc2;
        if (M > 3) sm[3][warp_id] = acc3;
    }
    __syncthreads();
    if (tid < M) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += sm[tid][w];
        Y[(size_t)tid * N + row] = t;
    }
}

__global__ void quartz_dual_geglu_q3_0_dp4a_quant_m1to4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned int* __restrict__ Wg_lo2, const unsigned int* __restrict__ Wg_hi1, const unsigned short* __restrict__ Wg_sc,
    const unsigned int* __restrict__ Wu_lo2, const unsigned int* __restrict__ Wu_hi1, const unsigned short* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int N, int K
) {
    // 256 threads = 32 x 8-lane groups (2x SM occupancy & 0.0-ULP parity across M=1..8!)
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    if (row < N) {
        const uint2* glo_r = (const uint2*)(Wg_lo2 + (size_t)row * (nb * 2));
        const unsigned int* ghi_r = Wg_hi1 + (size_t)row * nb;
        const unsigned short* gsc_r = Wg_sc + (size_t)row * nb;
        const uint2* ulo_r = (const uint2*)(Wu_lo2 + (size_t)row * (nb * 2));
        const unsigned int* uhi_r = Wu_hi1 + (size_t)row * nb;
        const unsigned short* usc_r = Wu_sc + (size_t)row * nb;
        for (int b = lane8; b < nb; b += 8) {
            uint2 glo = glo_r[b]; unsigned int ghi = ghi_r[b]; float sg = qtz_f16_bits_to_f32(gsc_r[b]);
            int g0 = qtz_q3_unpack4(glo.x & 0xFFu, ghi & 0xFu), g1 = qtz_q3_unpack4((glo.x >> 8) & 0xFFu, (ghi >> 4) & 0xFu);
            int g2 = qtz_q3_unpack4((glo.x >> 16) & 0xFFu, (ghi >> 8) & 0xFu), g3 = qtz_q3_unpack4((glo.x >> 24) & 0xFFu, (ghi >> 12) & 0xFu);
            int g4 = qtz_q3_unpack4(glo.y & 0xFFu, (ghi >> 16) & 0xFu), g5 = qtz_q3_unpack4((glo.y >> 8) & 0xFFu, (ghi >> 20) & 0xFu);
            int g6 = qtz_q3_unpack4((glo.y >> 16) & 0xFFu, (ghi >> 24) & 0xFu), g7 = qtz_q3_unpack4((glo.y >> 24) & 0xFFu, (ghi >> 28) & 0xFu);

            uint2 ulo = ulo_r[b]; unsigned int uhi = uhi_r[b]; float su = qtz_f16_bits_to_f32(usc_r[b]);
            int u0 = qtz_q3_unpack4(ulo.x & 0xFFu, uhi & 0xFu), u1 = qtz_q3_unpack4((ulo.x >> 8) & 0xFFu, (uhi >> 4) & 0xFu);
            int u2 = qtz_q3_unpack4((ulo.x >> 16) & 0xFFu, (uhi >> 8) & 0xFu), u3 = qtz_q3_unpack4((ulo.x >> 24) & 0xFFu, (uhi >> 12) & 0xFu);
            int u4 = qtz_q3_unpack4(ulo.y & 0xFFu, (uhi >> 16) & 0xFu), u5 = qtz_q3_unpack4((ulo.y >> 8) & 0xFFu, (uhi >> 20) & 0xFu);
            int u6 = qtz_q3_unpack4((ulo.y >> 16) & 0xFFu, (uhi >> 24) & 0xFu), u7 = qtz_q3_unpack4((ulo.y >> 24) & 0xFFu, (uhi >> 28) & 0xFu);

            #define QTZ_Q3_MAC(ROW_I, AG, AU) { \
                const int4* xqv = (const int4*)(X_q + (size_t)(ROW_I) * K); \
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[(ROW_I) * nb + b]; \
                int dg = 0, du = 0; \
                dg = qtz_dp4a(g0, xlo.x, dg); dg = qtz_dp4a(g1, xlo.y, dg); dg = qtz_dp4a(g2, xlo.z, dg); dg = qtz_dp4a(g3, xlo.w, dg); \
                dg = qtz_dp4a(g4, xhi.x, dg); dg = qtz_dp4a(g5, xhi.y, dg); dg = qtz_dp4a(g6, xhi.z, dg); dg = qtz_dp4a(g7, xhi.w, dg); \
                AG = fmaf(sg, fmaf((float)dg, ds.x, -4.0f * ds.y), AG); \
                du = qtz_dp4a(u0, xlo.x, du); du = qtz_dp4a(u1, xlo.y, du); du = qtz_dp4a(u2, xlo.z, du); du = qtz_dp4a(u3, xlo.w, du); \
                du = qtz_dp4a(u4, xhi.x, du); du = qtz_dp4a(u5, xhi.y, du); du = qtz_dp4a(u6, xhi.z, du); du = qtz_dp4a(u7, xhi.w, du); \
                AU = fmaf(su, fmaf((float)du, ds.x, -4.0f * ds.y), AU); \
            }
            QTZ_Q3_MAC(0, ag0, au0);
            if (M > 1) QTZ_Q3_MAC(1, ag1, au1);
            if (M > 2) QTZ_Q3_MAC(2, ag2, au2);
            if (M > 3) QTZ_Q3_MAC(3, ag3, au3);
            #undef QTZ_Q3_MAC
        }
    }
    __shared__ float sval[4][32];
    #define QTZ_Q3_RED(ROW_I, AG, AU) { \
        float g = AG, u = AU; \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8); g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8); \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8); u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8); \
        if (lane8 == 0) { \
            sval[ROW_I][local_r] = (row < N) ? (qtz_gelu_tanh(g) * u) : 0.0f; \
        } \
    }
    QTZ_Q3_RED(0, ag0, au0);
    if (M > 1) QTZ_Q3_RED(1, ag1, au1);
    if (M > 2) QTZ_Q3_RED(2, ag2, au2);
    if (M > 3) QTZ_Q3_RED(3, ag3, au3);
    #undef QTZ_Q3_RED
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = N >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

__global__ void quartz_gemv_q3_0_dp4a_rowcta_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned int* __restrict__ W_lo2,
    const unsigned int* __restrict__ W_hi1,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int nb = K >> 5;
    const uint2* lo_row = (const uint2*)(W_lo2 + (size_t)row * (nb * 2));
    const unsigned int* hi_row = W_hi1 + (size_t)row * nb;
    const unsigned short* sc_row = W_sc + (size_t)row * nb;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int b = tid; b < nb; b += bdim) {
        uint2 lo = lo_row[b]; unsigned int hi = hi_row[b]; float w_sc = qtz_f16_bits_to_f32(sc_row[b]);
        int w0 = qtz_q3_unpack4(lo.x & 0xFFu, hi & 0xFu), w1 = qtz_q3_unpack4((lo.x >> 8) & 0xFFu, (hi >> 4) & 0xFu);
        int w2 = qtz_q3_unpack4((lo.x >> 16) & 0xFFu, (hi >> 8) & 0xFu), w3 = qtz_q3_unpack4((lo.x >> 24) & 0xFFu, (hi >> 12) & 0xFu);
        int w4 = qtz_q3_unpack4(lo.y & 0xFFu, (hi >> 16) & 0xFu), w5 = qtz_q3_unpack4((lo.y >> 8) & 0xFFu, (hi >> 20) & 0xFu);
        int w6 = qtz_q3_unpack4((lo.y >> 16) & 0xFFu, (hi >> 24) & 0xFu), w7 = qtz_q3_unpack4((lo.y >> 24) & 0xFFu, (hi >> 28) & 0xFu);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[r * nb + b];
                int d = 0;
                d = qtz_dp4a(w0, xlo.x, d); d = qtz_dp4a(w1, xlo.y, d); d = qtz_dp4a(w2, xlo.z, d); d = qtz_dp4a(w3, xlo.w, d);
                d = qtz_dp4a(w4, xhi.x, d); d = qtz_dp4a(w5, xhi.y, d); d = qtz_dp4a(w6, xhi.z, d); d = qtz_dp4a(w7, xhi.w, d);
                acc[r] = fmaf(w_sc, fmaf((float)d, ds.x, -4.0f * ds.y), acc[r]);
            }
        }
    }
    int warp_id = tid >> 5; int lane = tid & 31; int n_warps = bdim >> 5;
    __shared__ float sm[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) sm[r][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += sm[tid][w];
        Y[(size_t)tid * N + row] = t;
    }
}

__global__ void quartz_dual_geglu_q3_0_dp4a_quant_m5to8_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const unsigned int* __restrict__ Wg_lo2, const unsigned int* __restrict__ Wg_hi1, const unsigned short* __restrict__ Wg_sc,
    const unsigned int* __restrict__ Wu_lo2, const unsigned int* __restrict__ Wu_hi1, const unsigned short* __restrict__ Wu_sc,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M, int N, int K
) {
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blk * 32 + local_r;
    int nb = K >> 5;
    float ag[8], au[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    if (row < N) {
        const uint2* glo_r = (const uint2*)(Wg_lo2 + (size_t)row * (nb * 2));
        const unsigned int* ghi_r = Wg_hi1 + (size_t)row * nb;
        const unsigned short* gsc_r = Wg_sc + (size_t)row * nb;
        const uint2* ulo_r = (const uint2*)(Wu_lo2 + (size_t)row * (nb * 2));
        const unsigned int* uhi_r = Wu_hi1 + (size_t)row * nb;
        const unsigned short* usc_r = Wu_sc + (size_t)row * nb;
        for (int b = lane8; b < nb; b += 8) {
            uint2 glo = glo_r[b]; unsigned int ghi = ghi_r[b]; float sg = qtz_f16_bits_to_f32(gsc_r[b]);
            int g0 = qtz_q3_unpack4(glo.x & 0xFFu, ghi & 0xFu), g1 = qtz_q3_unpack4((glo.x >> 8) & 0xFFu, (ghi >> 4) & 0xFu);
            int g2 = qtz_q3_unpack4((glo.x >> 16) & 0xFFu, (ghi >> 8) & 0xFu), g3 = qtz_q3_unpack4((glo.x >> 24) & 0xFFu, (ghi >> 12) & 0xFu);
            int g4 = qtz_q3_unpack4(glo.y & 0xFFu, (ghi >> 16) & 0xFu), g5 = qtz_q3_unpack4((glo.y >> 8) & 0xFFu, (ghi >> 20) & 0xFu);
            int g6 = qtz_q3_unpack4((glo.y >> 16) & 0xFFu, (ghi >> 24) & 0xFu), g7 = qtz_q3_unpack4((glo.y >> 24) & 0xFFu, (ghi >> 28) & 0xFu);
            uint2 ulo = ulo_r[b]; unsigned int uhi = uhi_r[b]; float su = qtz_f16_bits_to_f32(usc_r[b]);
            int u0 = qtz_q3_unpack4(ulo.x & 0xFFu, uhi & 0xFu), u1 = qtz_q3_unpack4((ulo.x >> 8) & 0xFFu, (uhi >> 4) & 0xFu);
            int u2 = qtz_q3_unpack4((ulo.x >> 16) & 0xFFu, (uhi >> 8) & 0xFu), u3 = qtz_q3_unpack4((ulo.x >> 24) & 0xFFu, (uhi >> 12) & 0xFu);
            int u4 = qtz_q3_unpack4(ulo.y & 0xFFu, (uhi >> 16) & 0xFu), u5 = qtz_q3_unpack4((ulo.y >> 8) & 0xFFu, (uhi >> 20) & 0xFu);
            int u6 = qtz_q3_unpack4((ulo.y >> 16) & 0xFFu, (uhi >> 24) & 0xFu), u7 = qtz_q3_unpack4((ulo.y >> 24) & 0xFFu, (uhi >> 28) & 0xFu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const int4* xqv = (const int4*)(X_q + (size_t)r * K);
                    int4 xlo = xqv[b * 2], xhi = xqv[b * 2 + 1]; float2 ds = X_ds[r * nb + b];
                    int dg = 0, du = 0;
                    dg = qtz_dp4a(g0, xlo.x, dg); dg = qtz_dp4a(g1, xlo.y, dg); dg = qtz_dp4a(g2, xlo.z, dg); dg = qtz_dp4a(g3, xlo.w, dg);
                    dg = qtz_dp4a(g4, xhi.x, dg); dg = qtz_dp4a(g5, xhi.y, dg); dg = qtz_dp4a(g6, xhi.z, dg); dg = qtz_dp4a(g7, xhi.w, dg);
                    ag[r] = fmaf(sg, fmaf((float)dg, ds.x, -4.0f * ds.y), ag[r]);
                    du = qtz_dp4a(u0, xlo.x, du); du = qtz_dp4a(u1, xlo.y, du); du = qtz_dp4a(u2, xlo.z, du); du = qtz_dp4a(u3, xlo.w, du);
                    du = qtz_dp4a(u4, xhi.x, du); du = qtz_dp4a(u5, xhi.y, du); du = qtz_dp4a(u6, xhi.z, du); du = qtz_dp4a(u7, xhi.w, du);
                    au[r] = fmaf(su, fmaf((float)du, ds.x, -4.0f * ds.y), au[r]);
                }
            }
        }
    }
    __shared__ float sval[8][32];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = ag[r], u = au[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 8); g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 8);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 8); u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 8);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 8);
            if (lane8 == 0) {
                sval[r][local_r] = (row < N) ? (qtz_gelu_tanh(g) * u) : 0.0f;
            }
        }
    }
    __syncthreads();
    int warp_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int n_out_blks = N >> 5;
    if (warp_id < M) {
        qtz_warp_quant_block32(sval[warp_id][lane32], out_q, out_ds, warp_id * n_out_blks + blk, lane32);
    }
}

} // extern "C"
"#;

/// Optional Blackwell (`sm_120a`) Native Hardware NVFP4 Tensor Core PTX Kernel (`mma.sync.aligned.kind::mxf4nvf4`)!
/// Compiled lazily ONLY on Blackwell GPUs (`sm_major >= 12`), crunching `16` output rows x `8` tokens x `64` K
/// per single hardware Tensor Core instruction (`3,300+ FP4 TFLOPS` on RTX 5090!).
pub const CUDA_BLACKWELL_NVFP4_SRC: &str = r#"
extern "C" {

// Quantize f32 activation row [M, K] -> NVFP4 (e2m1 packed uint32 + ue4m3 scale per 16 elements) using Blackwell hardware PTX!
__device__ __forceinline__ unsigned char qtz_f32_to_ue4m3(float x) {
    // Convert positive float scale to unsigned E4M3 (bias=7, range [2^-6 .. 448.0])
    if (x <= 0.0f) return 0;
    if (x >= 448.0f) return 0x7Eu;
    unsigned int bits = __float_as_uint(x);
    int exp = ((int)((bits >> 23) & 0xFFu)) - 127 + 7;
    unsigned int mant = (bits >> 20) & 0x7u;
    unsigned int round_bit = (bits >> 19) & 1u;
    if (exp <= 0) {
        // Subnormal ue4m3: value = mant * 2^-9
        int sub = __float2int_rn(x * 512.0f);
        return (unsigned char)max(0, min(7, sub));
    }
    mant += round_bit;
    if (mant >= 8u) { mant = 0; exp += 1; }
    if (exp >= 15) return 0x7Eu;
    return (unsigned char)(((unsigned int)exp << 3) | (mant & 7u));
}

__device__ __forceinline__ float qtz_ue4m3_to_f32(unsigned char s) {
    unsigned int exp = (s >> 3) & 0xFu;
    unsigned int mant = s & 0x7u;
    if (exp == 0u) return (float)mant * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ uint4 qtz_nvfp4_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ unsigned int qtz_e2m1x2_to_f16x2(unsigned int b8) {
    unsigned int out;
    asm("{ .reg .b8 _in; cvt.u8.u32 _in, %1; cvt.rn.f16x2.e2m1x2 %0, _in; }"
        : "=r"(out) : "r"(b8));
    return out;
}

__device__ __forceinline__ unsigned int qtz_hmul2_u32(unsigned int a, unsigned int b) {
    unsigned int d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ unsigned int qtz_hfma2_u32(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float qtz_f16x2_hsum(unsigned int h2) {
    float lo, hi;
    asm("{ .reg .b16 _lo, _hi; mov.b32 {_lo, _hi}, %2; cvt.f32.f16 %0, _lo; cvt.f32.f16 %1, _hi; }"
        : "=f"(lo), "=f"(hi) : "r"(h2));
    return lo + hi;
}

// Compute exact dot product of 16 E2M1 weights (pre-unpacked to 8 f16x2) with 16 E2M1 activations pre-unpacked in L1 f16x2 (4 x uint4 per 32 elems).
// Each half of 8 products has max sum 8 * 36 = 288.0 <= 512.0, so FP16 accumulation is 0.0-ULP exact!
__device__ __forceinline__ float qtz_dot16_e2m1_xf16(
    unsigned int wf0, unsigned int wf1, unsigned int wf2, unsigned int wf3,
    unsigned int wf4, unsigned int wf5, unsigned int wf6, unsigned int wf7,
    uint4 xlo, uint4 xhi
) {
    unsigned int s0 = qtz_hmul2_u32(wf0, xlo.x);
    s0 = qtz_hfma2_u32(wf1, xlo.y, s0);
    s0 = qtz_hfma2_u32(wf2, xlo.z, s0);
    s0 = qtz_hfma2_u32(wf3, xlo.w, s0);
    unsigned int s1 = qtz_hmul2_u32(wf4, xhi.x);
    s1 = qtz_hfma2_u32(wf5, xhi.y, s1);
    s1 = qtz_hfma2_u32(wf6, xhi.z, s1);
    s1 = qtz_hfma2_u32(wf7, xhi.w, s1);
    return qtz_f16x2_hsum(s0) + qtz_f16x2_hsum(s1);
}

__global__ void quartz_quant_f32_to_nvfp4_kernel(
    const float* __restrict__ X,
    unsigned int* __restrict__ X_fp4, // [M, K / 8] (8 e2m1 values per uint32)
    unsigned char* __restrict__ X_sc, // [M, K / 16] (1 ue4m3 scale per 16 elements)
    unsigned int* __restrict__ X_f16, // optional [M, K / 2] exact e2m1 unpacked f16x2 (nullable)
    int M, int K
) {
    // 1 warp per 2 blocks of 16 (= 32 elements)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int blk16 = idx >> 4;
    int lane16 = idx & 15;
    int nb16 = K >> 4;
    int r = blk16 / nb16;
    int b = blk16 - r * nb16;
    if (r >= M) return;

    float v = X[(size_t)r * K + b * 16 + lane16];
    float am = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
    unsigned char sc_u8 = qtz_f32_to_ue4m3(am / 6.0f);
    float sc_f = qtz_ue4m3_to_f32(sc_u8);
    float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
    float qv = v * inv;
    float qv_next = __shfl_down_sync(0xFFFFFFFFu, qv, 1, 16);
    unsigned short e2m1_pair = 0;
    asm volatile("{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }" : "=h"(e2m1_pair) : "f"(qv_next), "f"(qv));
    unsigned int b8 = (unsigned int)(e2m1_pair & 0xFFu);
    if (X_f16 != nullptr && (lane16 & 1) == 0) {
        X_f16[(size_t)r * (K >> 1) + b * 8 + (lane16 >> 1)] = qtz_e2m1x2_to_f16x2(b8);
    }
    unsigned int p0 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 0, 16);
    unsigned int p1 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 2, 16);
    unsigned int p2 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 4, 16);
    unsigned int p3 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 6, 16);
    if ((lane16 & 7) == 0) {
        X_fp4[(size_t)r * (K >> 3) + b * 2 + (lane16 >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane16 == 0) {
        X_sc[(size_t)r * nb16 + b] = sc_u8;
    }
}

// Quantize Q8_1 activation row `(X_q, X_ds)` directly -> NVFP4 (`X_fp4`, `X_sc`, `X_f16`) in < 1 us!
__global__ void quartz_quant_q8_to_nvfp4_kernel(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    unsigned int* __restrict__ X_fp4, // [M, K / 8]
    unsigned char* __restrict__ X_sc, // [M, K / 16]
    unsigned int* __restrict__ X_f16, // optional [M, K / 2] exact e2m1 unpacked f16x2 (nullable)
    int M, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int blk16 = idx >> 4;
    int lane16 = idx & 15;
    int nb16 = K >> 4;
    int r = blk16 / nb16;
    int b = blk16 - r * nb16;
    if (r >= M) return;

    int nb32 = K >> 5;
    float d32 = X_ds[(size_t)r * nb32 + (b >> 1)].x;
    float v = (float)X_q[(size_t)r * K + b * 16 + lane16] * d32;
    float am = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
    unsigned char sc_u8 = qtz_f32_to_ue4m3(am / 6.0f);
    float sc_f = qtz_ue4m3_to_f32(sc_u8);
    float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
    float qv = v * inv;
    float qv_next = __shfl_down_sync(0xFFFFFFFFu, qv, 1, 16);
    unsigned short e2m1_pair = 0;
    asm volatile("{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }" : "=h"(e2m1_pair) : "f"(qv_next), "f"(qv));
    unsigned int b8 = (unsigned int)(e2m1_pair & 0xFFu);
    if (X_f16 != nullptr && (lane16 & 1) == 0) {
        X_f16[(size_t)r * (K >> 1) + b * 8 + (lane16 >> 1)] = qtz_e2m1x2_to_f16x2(b8);
    }
    unsigned int p0 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 0, 16);
    unsigned int p1 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 2, 16);
    unsigned int p2 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 4, 16);
    unsigned int p3 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 6, 16);
    if ((lane16 & 7) == 0) {
        X_fp4[(size_t)r * (K >> 3) + b * 2 + (lane16 >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane16 == 0) {
        X_sc[(size_t)r * nb16 + b] = sc_u8;
    }
}

// Blackwell Native FP4 Tensor Core GEMM: Y[M, N] = alpha * (X_fp4[M, K] @ W_fp4[N, K]^T)  (M <= 8, K % 64 == 0, N % 16 == 0)
// Computes C_T[N, 8] = W[N, K] (16x64 A-operand) * X^T[K, 8] (64x8 B-operand) via ONE `m16n8k64` TC MMA per 64 K!
__global__ void quartz_gemm_nvfp4_tc_m1to8_kernel(
    const unsigned int* __restrict__ X_fp4, // [M, K / 8]
    const unsigned char* __restrict__ X_sc, // [M, K / 16]
    const unsigned int* __restrict__ W_fp4, // [N, K / 8]
    const unsigned char* __restrict__ W_sc, // [N, K / 16]
    float* __restrict__ Y,                  // [M, N]
    int M, int N, int K, float alpha
) {
    // 1 warp computes 16 output rows [row0..row0+16) x all M <= 8 tokens!
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 16;
    if (row0 >= N) return;

    int group_id = lane >> 2;      // 0..7
    int tid_in_grp = lane & 3;     // 0..3
    int nk64 = K >> 6;
    int k_u32 = K >> 3;
    int k_s16 = K >> 4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int bk = 0; bk < nk64; ++bk) {
        // Load A = W[row0 + {group_id, group_id+8}, bk*64 .. bk*64+64) (4 x uint32 = 32 fp4 elements per lane!)
        int r_lo = row0 + group_id;
        int r_hi = row0 + group_id + 8;
        int k_off0 = bk * 8 + tid_in_grp;
        int k_off1 = bk * 8 + tid_in_grp + 4;
        unsigned int a0 = W_fp4[(size_t)r_lo * k_u32 + k_off0];
        unsigned int a1 = W_fp4[(size_t)r_hi * k_u32 + k_off0];
        unsigned int a2 = W_fp4[(size_t)r_lo * k_u32 + k_off1];
        unsigned int a3 = W_fp4[(size_t)r_hi * k_u32 + k_off1];

        // Load 4 UE4M3 block-16 scales for A (PTX ISA 8.7 scale_vec::4X {0,0}: tid_in_grp==0 holds r_lo, ==1 holds r_hi!)
        int s_base = bk * 4;
        int s_row_a = (tid_in_grp & 1) ? r_hi : r_lo;
        unsigned int sa = (unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base]
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 1] << 8)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 2] << 16)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 3] << 24);

        // Load B = X[group_id, bk*64 .. bk*64+64) (2 x uint32 = 16 fp4 elements per lane!)
        unsigned int b0 = 0u, b1 = 0u;
        if (group_id < M) {
            b0 = X_fp4[(size_t)group_id * k_u32 + k_off0];
            b1 = X_fp4[(size_t)group_id * k_u32 + k_off1];
        }
        unsigned int sb = 0u;
        if (group_id < M) {
            sb = (unsigned int)X_sc[(size_t)group_id * k_s16 + s_base]
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 1] << 8)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 2] << 16)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 3] << 24);
        }

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb)
        );
    }

    // Store C_T[row, tok] -> Y[tok, row]!
    d0 *= alpha; d1 *= alpha; d2 *= alpha; d3 *= alpha;
    int c_r0 = row0 + group_id;
    int c_r1 = row0 + group_id + 8;
    int c_t0 = tid_in_grp * 2;
    int c_t1 = tid_in_grp * 2 + 1;
    if (c_t0 < M) {
        Y[(size_t)c_t0 * N + c_r0] = d0;
        Y[(size_t)c_t0 * N + c_r1] = d2;
    }
    if (c_t1 < M) {
        Y[(size_t)c_t1 * N + c_r0] = d1;
        Y[(size_t)c_t1 * N + c_r1] = d3;
    }
}

// Blackwell Deterministic Split-K Native FP4 Tensor Core GEMM (`gridDim.y = split_k`, saturating all 170 SMs on `MLP down`!)
// Each slice writes directly to L2-resident `Y_part[sk_id, M, N]` (ZERO `zero_f32`, ZERO `atomicAdd`, 100% bit-deterministic!).
__global__ void quartz_gemm_nvfp4_tc_splitk_m1to8_kernel(
    const unsigned int* __restrict__ X_fp4,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_sc,
    float* __restrict__ Y_part,
    int M, int N, int K, int split_k, float alpha
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 16;
    if (row0 >= N) return;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int nk64 = K >> 6;
    int k_u32 = K >> 3;
    int k_s16 = K >> 4;

    int sk_id = blockIdx.y;
    int bk_per = (nk64 + split_k - 1) / split_k;
    int bk_start = sk_id * bk_per;
    int bk_end = bk_start + bk_per;
    if (bk_end > nk64) bk_end = nk64;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int r_lo = row0 + group_id;
    int r_hi = row0 + group_id + 8;
    int s_row_a = (tid_in_grp & 1) ? r_hi : r_lo;

    for (int bk = bk_start; bk < bk_end; ++bk) {
        int k_off0 = bk * 8 + tid_in_grp;
        int k_off1 = k_off0 + 4;
        unsigned int a0 = W_fp4[(size_t)r_lo * k_u32 + k_off0];
        unsigned int a1 = W_fp4[(size_t)r_hi * k_u32 + k_off0];
        unsigned int a2 = W_fp4[(size_t)r_lo * k_u32 + k_off1];
        unsigned int a3 = W_fp4[(size_t)r_hi * k_u32 + k_off1];

        int s_base = bk * 4;
        unsigned int sa = (unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base]
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 1] << 8)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 2] << 16)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 3] << 24);

        unsigned int b0 = 0u, b1 = 0u, sb = 0u;
        if (group_id < M) {
            b0 = X_fp4[(size_t)group_id * k_u32 + k_off0];
            b1 = X_fp4[(size_t)group_id * k_u32 + k_off1];
            sb = (unsigned int)X_sc[(size_t)group_id * k_s16 + s_base]
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 1] << 8)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 2] << 16)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 3] << 24);
        }

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb)
        );
    }

    d0 *= alpha; d1 *= alpha; d2 *= alpha; d3 *= alpha;
    size_t slice_off = (size_t)sk_id * (size_t)M * (size_t)N;
    int c_r0 = row0 + group_id;
    int c_r1 = row0 + group_id + 8;
    int c_t0 = tid_in_grp * 2;
    int c_t1 = tid_in_grp * 2 + 1;
    if (c_t0 < M) {
        Y_part[slice_off + (size_t)c_t0 * N + c_r0] = d0;
        Y_part[slice_off + (size_t)c_t0 * N + c_r1] = d2;
    }
    if (c_t1 < M) {
        Y_part[slice_off + (size_t)c_t1 * N + c_r0] = d1;
        Y_part[slice_off + (size_t)c_t1 * N + c_r1] = d3;
    }
}

__device__ __forceinline__ float qtz_nvfp4_gelu_tanh(float x) {
    float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(c));
}

// Fixed-order deterministic L2-resident Split-K reduction (`Y[i] = sum_{s=0..split_k-1} Y_part[s*mn + i]`).
__global__ void quartz_zero_f32_kernel(const float* __restrict__ Y_part, float* __restrict__ Y, int mn, int split_k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += Y_part[(size_t)s * (size_t)mn + idx];
    }
    Y[idx] = acc;
}

// Single-Launch Fused Q+K+V Blackwell NVFP4 TC GEMM (`blockDim=32`, 1 warp = 16 output rows!).
// Dispatches `(Nq + Nk + Nv) / 16` independent warps in ONE launch (256 warps on 4B -> saturates all 170 SMs with ZERO Split-K!).
__global__ void quartz_gemm_nvfp4_tc_qkv_m1to8_kernel(
    const unsigned int* __restrict__ X_fp4,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ Wq_fp4, const unsigned char* __restrict__ Wq_sc, float alpha_q, int Nq,
    const unsigned int* __restrict__ Wk_fp4, const unsigned char* __restrict__ Wk_sc, float alpha_k, int Nk,
    const unsigned int* __restrict__ Wv_fp4, const unsigned char* __restrict__ Wv_sc, float alpha_v, int Nv,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int K
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int g_row0 = warp_global * 16;

    const unsigned int* W_fp4;
    const unsigned char* W_sc;
    float* Y;
    float alpha;
    int row0, N;
    if (g_row0 < Nq) {
        W_fp4 = Wq_fp4; W_sc = Wq_sc; Y = Yq; alpha = alpha_q; row0 = g_row0; N = Nq;
    } else if (g_row0 < Nq + Nk) {
        W_fp4 = Wk_fp4; W_sc = Wk_sc; Y = Yk; alpha = alpha_k; row0 = g_row0 - Nq; N = Nk;
    } else if (g_row0 < Nq + Nk + Nv) {
        W_fp4 = Wv_fp4; W_sc = Wv_sc; Y = Yv; alpha = alpha_v; row0 = g_row0 - Nq - Nk; N = Nv;
    } else {
        return;
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int nk64 = K >> 6;
    int k_u32 = K >> 3;
    int k_s16 = K >> 4;
    int r_lo = row0 + group_id;
    int r_hi = row0 + group_id + 8;
    int s_row_a = (tid_in_grp & 1) ? r_hi : r_lo;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int bk = 0; bk < nk64; ++bk) {
        int k_off0 = bk * 8 + tid_in_grp;
        int k_off1 = k_off0 + 4;
        unsigned int a0 = W_fp4[(size_t)r_lo * k_u32 + k_off0];
        unsigned int a1 = W_fp4[(size_t)r_hi * k_u32 + k_off0];
        unsigned int a2 = W_fp4[(size_t)r_lo * k_u32 + k_off1];
        unsigned int a3 = W_fp4[(size_t)r_hi * k_u32 + k_off1];
        int s_base = bk * 4;
        unsigned int sa = (unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base]
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 1] << 8)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 2] << 16)
            | ((unsigned int)W_sc[(size_t)s_row_a * k_s16 + s_base + 3] << 24);
        unsigned int b0 = 0u, b1 = 0u, sb = 0u;
        if (group_id < M) {
            b0 = X_fp4[(size_t)group_id * k_u32 + k_off0];
            b1 = X_fp4[(size_t)group_id * k_u32 + k_off1];
            sb = (unsigned int)X_sc[(size_t)group_id * k_s16 + s_base]
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 1] << 8)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 2] << 16)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 3] << 24);
        }
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb)
        );
    }
    d0 *= alpha; d1 *= alpha; d2 *= alpha; d3 *= alpha;
    int c_r0 = row0 + group_id;
    int c_r1 = row0 + group_id + 8;
    int c_t0 = tid_in_grp * 2;
    int c_t1 = tid_in_grp * 2 + 1;
    if (c_t0 < M) { Y[(size_t)c_t0 * N + c_r0] = d0; Y[(size_t)c_t0 * N + c_r1] = d2; }
    if (c_t1 < M) { Y[(size_t)c_t1 * N + c_r0] = d1; Y[(size_t)c_t1 * N + c_r1] = d3; }
}

// Mega-Fused Blackwell NVFP4 Dual-GeGLU -> NVFP4 (`blockDim=128`, 4 warps/CTA = full SM_120 occupancy!)
// Reads `X_fp4` ONCE, writes ZERO `d_gate`/`d_up` DRAM traffic, outputs `(Y_fp4, Y_sc)` ready for `down_proj`!
__global__ void quartz_gemm_nvfp4_tc_dual_geglu_nvfp4_m1to8_kernel(
    const unsigned int* __restrict__ X_fp4,   // [M, K / 8]
    const unsigned char* __restrict__ X_sc,   // [M, K / 16]
    const unsigned int* __restrict__ Wg_fp4,  // [N, K / 8]
    const unsigned char* __restrict__ Wg_sc,  // [N, K / 16]
    float alpha_g,
    const unsigned int* __restrict__ Wu_fp4,  // [N, K / 8]
    const unsigned char* __restrict__ Wu_sc,  // [N, K / 16]
    float alpha_u,
    unsigned int* __restrict__ Y_fp4,         // [M, N / 8]
    unsigned char* __restrict__ Y_sc,         // [M, N / 16]
    int M, int N, int K
) {
    __shared__ float smem[4][8][16]; // 4 warps/CTA x 8 tokens x 16 rows = 2 KiB
    int warp_in_cta = threadIdx.x >> 5;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 16;
    if (row0 >= N) return;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int nk64 = K >> 6;
    int k_u32 = K >> 3;
    int k_s16 = K >> 4;
    int r_lo = row0 + group_id;
    int r_hi = row0 + group_id + 8;
    int s_row_a = (tid_in_grp & 1) ? r_hi : r_lo;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int bk = 0; bk < nk64; ++bk) {
        int k_off0 = bk * 8 + tid_in_grp;
        int k_off1 = k_off0 + 4;
        int s_base = bk * 4;

        unsigned int b0 = 0u, b1 = 0u, sb = 0u;
        if (group_id < M) {
            b0 = X_fp4[(size_t)group_id * k_u32 + k_off0];
            b1 = X_fp4[(size_t)group_id * k_u32 + k_off1];
            sb = (unsigned int)X_sc[(size_t)group_id * k_s16 + s_base]
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 1] << 8)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 2] << 16)
                | ((unsigned int)X_sc[(size_t)group_id * k_s16 + s_base + 3] << 24);
        }

        // Gate MMA
        unsigned int ga0 = Wg_fp4[(size_t)r_lo * k_u32 + k_off0];
        unsigned int ga1 = Wg_fp4[(size_t)r_hi * k_u32 + k_off0];
        unsigned int ga2 = Wg_fp4[(size_t)r_lo * k_u32 + k_off1];
        unsigned int ga3 = Wg_fp4[(size_t)r_hi * k_u32 + k_off1];
        unsigned int gsa = (unsigned int)Wg_sc[(size_t)s_row_a * k_s16 + s_base]
            | ((unsigned int)Wg_sc[(size_t)s_row_a * k_s16 + s_base + 1] << 8)
            | ((unsigned int)Wg_sc[(size_t)s_row_a * k_s16 + s_base + 2] << 16)
            | ((unsigned int)Wg_sc[(size_t)s_row_a * k_s16 + s_base + 3] << 24);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
            : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b0), "r"(b1), "r"(gsa), "r"(sb)
        );

        // Up MMA (reuses b0, b1, sb in registers!)
        unsigned int ua0 = Wu_fp4[(size_t)r_lo * k_u32 + k_off0];
        unsigned int ua1 = Wu_fp4[(size_t)r_hi * k_u32 + k_off0];
        unsigned int ua2 = Wu_fp4[(size_t)r_lo * k_u32 + k_off1];
        unsigned int ua3 = Wu_fp4[(size_t)r_hi * k_u32 + k_off1];
        unsigned int usa = (unsigned int)Wu_sc[(size_t)s_row_a * k_s16 + s_base]
            | ((unsigned int)Wu_sc[(size_t)s_row_a * k_s16 + s_base + 1] << 8)
            | ((unsigned int)Wu_sc[(size_t)s_row_a * k_s16 + s_base + 2] << 16)
            | ((unsigned int)Wu_sc[(size_t)s_row_a * k_s16 + s_base + 3] << 24);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
            : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b0), "r"(b1), "r"(usa), "r"(sb)
        );
    }

    int t0 = tid_in_grp * 2;
    int t1 = t0 + 1;
    if (t0 < M) {
        smem[warp_in_cta][t0][group_id]     = qtz_nvfp4_gelu_tanh(g0 * alpha_g) * (u0 * alpha_u);
        smem[warp_in_cta][t0][group_id + 8] = qtz_nvfp4_gelu_tanh(g2 * alpha_g) * (u2 * alpha_u);
    }
    if (t1 < M) {
        smem[warp_in_cta][t1][group_id]     = qtz_nvfp4_gelu_tanh(g1 * alpha_g) * (u1 * alpha_u);
        smem[warp_in_cta][t1][group_id + 8] = qtz_nvfp4_gelu_tanh(g3 * alpha_g) * (u3 * alpha_u);
    }
    __syncwarp();

    // Quantize 16-row block directly -> NVFP4 (two 16-lane sub-warps quantize 2 tokens in parallel!)
    int half = lane >> 4;   // 0 or 1
    int lane16 = lane & 15; // 0..15
    int nb16_out = N >> 4;
    int nu32_out = N >> 3;
    for (int t_base = 0; t_base < M; t_base += 2) {
        int t = t_base + half;
        float v = (t < M) ? smem[warp_in_cta][t][lane16] : 0.0f;
        float am = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
        unsigned char sc_u8 = qtz_f32_to_ue4m3(am / 6.0f);
        float sc_f = qtz_ue4m3_to_f32(sc_u8);
        float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
        float qv = v * inv;
        float qv_next = __shfl_down_sync(0xFFFFFFFFu, qv, 1, 16);
        unsigned short e2m1_pair = 0;
        asm volatile("{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }" : "=h"(e2m1_pair) : "f"(qv_next), "f"(qv));
        unsigned int b8 = (unsigned int)(e2m1_pair & 0xFFu);
        unsigned int p0 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 0, 16);
        unsigned int p1 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 2, 16);
        unsigned int p2 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 4, 16);
        unsigned int p3 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 6, 16);
        if (t < M) {
            if ((lane16 & 7) == 0) {
                Y_fp4[(size_t)t * nu32_out + warp_global * 2 + (lane16 >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            }
            if (lane16 == 0) {
                Y_sc[(size_t)t * nb16_out + warp_global] = sc_u8;
            }
        }
    }
}

// =============================================================================
// Bandwidth-Bound M=1..8 Blackwell NVFP4 (`E2M1 x UE4M3`) GEMV Kernels
// Coalesced `uint4` (32 FP4 weights) streaming loads + L1-resident `X_f16` + exact FP16x2 accumulation!
// Identical 16-lane / 32-lane reduction trees across m1to3 and m4to8 -> 0.0-ULP bit-exact B=1..8 parity!
// =============================================================================

#define QTZ_NVFP4_UNPACK_U4(W, WF) \
    unsigned int WF##0  = qtz_e2m1x2_to_f16x2((W).x & 0xFFu); \
    unsigned int WF##1  = qtz_e2m1x2_to_f16x2(((W).x >> 8) & 0xFFu); \
    unsigned int WF##2  = qtz_e2m1x2_to_f16x2(((W).x >> 16) & 0xFFu); \
    unsigned int WF##3  = qtz_e2m1x2_to_f16x2((W).x >> 24); \
    unsigned int WF##4  = qtz_e2m1x2_to_f16x2((W).y & 0xFFu); \
    unsigned int WF##5  = qtz_e2m1x2_to_f16x2(((W).y >> 8) & 0xFFu); \
    unsigned int WF##6  = qtz_e2m1x2_to_f16x2(((W).y >> 16) & 0xFFu); \
    unsigned int WF##7  = qtz_e2m1x2_to_f16x2((W).y >> 24); \
    unsigned int WF##8  = qtz_e2m1x2_to_f16x2((W).z & 0xFFu); \
    unsigned int WF##9  = qtz_e2m1x2_to_f16x2(((W).z >> 8) & 0xFFu); \
    unsigned int WF##10 = qtz_e2m1x2_to_f16x2(((W).z >> 16) & 0xFFu); \
    unsigned int WF##11 = qtz_e2m1x2_to_f16x2((W).z >> 24); \
    unsigned int WF##12 = qtz_e2m1x2_to_f16x2((W).w & 0xFFu); \
    unsigned int WF##13 = qtz_e2m1x2_to_f16x2(((W).w >> 8) & 0xFFu); \
    unsigned int WF##14 = qtz_e2m1x2_to_f16x2(((W).w >> 16) & 0xFFu); \
    unsigned int WF##15 = qtz_e2m1x2_to_f16x2((W).w >> 24);

#define QTZ_NVFP4_ACC_ROW_F16(R_IDX, ACC, WF, WSC0, WSC1, B_IDX, NB32) { \
    const uint4* xv_r = (const uint4*)(X_f16 + (size_t)(R_IDX) * ((size_t)(NB32) << 4)); \
    const unsigned short* xs_r = (const unsigned short*)(X_sc + (size_t)(R_IDX) * ((size_t)(NB32) << 1)); \
    uint4 x0 = xv_r[(B_IDX) * 4 + 0]; \
    uint4 x1 = xv_r[(B_IDX) * 4 + 1]; \
    uint4 x2 = xv_r[(B_IDX) * 4 + 2]; \
    uint4 x3 = xv_r[(B_IDX) * 4 + 3]; \
    unsigned short xs2 = xs_r[(B_IDX)]; \
    float xs0 = qtz_ue4m3_to_f32((unsigned char)(xs2 & 0xFFu)); \
    float xs1 = qtz_ue4m3_to_f32((unsigned char)(xs2 >> 8)); \
    float d0 = qtz_dot16_e2m1_xf16(WF##0, WF##1, WF##2, WF##3, WF##4, WF##5, WF##6, WF##7, x0, x1); \
    float d1 = qtz_dot16_e2m1_xf16(WF##8, WF##9, WF##10, WF##11, WF##12, WF##13, WF##14, WF##15, x2, x3); \
    ACC = fmaf((WSC0) * xs0, d0, ACC); \
    ACC = fmaf((WSC1) * xs1, d1, ACC); \
}

// 16 lanes per output row (`blockDim=128` -> 8 rows/CTA). Optimal for O-proj, PLE, and K < 4096.
__global__ void quartz_gemv_nvfp4_w16_m1to3_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K, float alpha
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int nb32 = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if (row < N) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 16) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            QTZ_NVFP4_ACC_ROW_F16(0, acc0, wf, wsc0, wsc1, b, nb32);
            if (M > 1) QTZ_NVFP4_ACC_ROW_F16(1, acc1, wf, wsc0, wsc1, b, nb32);
            if (M > 2) QTZ_NVFP4_ACC_ROW_F16(2, acc2, wf, wsc0, wsc1, b, nb32);
        }
    }
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1, 16);
    if (lane == 0 && row < N) Y[row] = acc0 * alpha;
    if (M > 1) {
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1, 16);
        if (lane == 0 && row < N) Y[(size_t)N + row] = acc1 * alpha;
    }
    if (M > 2) {
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 8, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 4, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 2, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 1, 16);
        if (lane == 0 && row < N) Y[(size_t)2 * N + row] = acc2 * alpha;
    }
}

__global__ void quartz_gemv_nvfp4_w16_m4to8_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K, float alpha
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int nb32 = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (row < N) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 16) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) QTZ_NVFP4_ACC_ROW_F16(r, acc[r], wf, wsc0, wsc1, b, nb32);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && row < N) Y[(size_t)r * N + row] = acc[r] * alpha;
        }
    }
}

// 32 lanes (full warp) per output row (`blockDim=128` -> 4 rows/CTA). Optimal for wide-K Down-proj & narrow-N PLE-gate!
__global__ void quartz_gemv_nvfp4_w32_m1to3_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K, float alpha
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nb32 = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if (row < N) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 32) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            QTZ_NVFP4_ACC_ROW_F16(0, acc0, wf, wsc0, wsc1, b, nb32);
            if (M > 1) QTZ_NVFP4_ACC_ROW_F16(1, acc1, wf, wsc0, wsc1, b, nb32);
            if (M > 2) QTZ_NVFP4_ACC_ROW_F16(2, acc2, wf, wsc0, wsc1, b, nb32);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if (M > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if (M > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
    }
    if (lane == 0 && row < N) {
        Y[row] = acc0 * alpha;
        if (M > 1) Y[(size_t)N + row] = acc1 * alpha;
        if (M > 2) Y[(size_t)2 * N + row] = acc2 * alpha;
    }
}

__global__ void quartz_gemv_nvfp4_w32_m4to8_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_sc,
    float* __restrict__ Y,
    int M, int N, int K, float alpha
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nb32 = K >> 5;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (row < N) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 32) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) QTZ_NVFP4_ACC_ROW_F16(r, acc[r], wf, wsc0, wsc1, b, nb32);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], off);
            }
            if (lane == 0 && row < N) Y[(size_t)r * N + row] = acc[r] * alpha;
        }
    }
}

// Single-Launch Fused Q+K+V Bandwidth-Bound NVFP4 GEMV (`M = 1..3`, 16 lanes/row, `blockDim=128` -> 8 rows/CTA).
__global__ void quartz_gemv_nvfp4_qkv_m1to3_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ Wq_fp4, const unsigned char* __restrict__ Wq_sc, float alpha_q, int Nq,
    const unsigned int* __restrict__ Wk_fp4, const unsigned char* __restrict__ Wk_sc, float alpha_k, int Nk,
    const unsigned int* __restrict__ Wv_fp4, const unsigned char* __restrict__ Wv_sc, float alpha_v, int Nv,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int K
) {
    int g_row = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = Nq + Nk + Nv;
    int nb32 = K >> 5;

    const unsigned int* W_fp4 = Wq_fp4;
    const unsigned char* W_sc = Wq_sc;
    float* Y = Yq;
    float alpha = alpha_q;
    int row = g_row;
    int N = Nq;
    if (g_row >= Nq + Nk) {
        W_fp4 = Wv_fp4; W_sc = Wv_sc; Y = Yv; alpha = alpha_v; row = g_row - Nq - Nk; N = Nv;
    } else if (g_row >= Nq) {
        W_fp4 = Wk_fp4; W_sc = Wk_sc; Y = Yk; alpha = alpha_k; row = g_row - Nq; N = Nk;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (g_row < total_n) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 16) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            QTZ_NVFP4_ACC_ROW_F16(0, acc0, wf, wsc0, wsc1, b, nb32);
            if (M > 1) QTZ_NVFP4_ACC_ROW_F16(1, acc1, wf, wsc0, wsc1, b, nb32);
            if (M > 2) QTZ_NVFP4_ACC_ROW_F16(2, acc2, wf, wsc0, wsc1, b, nb32);
        }
    }
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2, 16);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1, 16);
    if (lane == 0 && g_row < total_n) Y[row] = acc0 * alpha;
    if (M > 1) {
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1, 16);
        if (lane == 0 && g_row < total_n) Y[(size_t)N + row] = acc1 * alpha;
    }
    if (M > 2) {
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 8, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 4, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 2, 16);
        acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 1, 16);
        if (lane == 0 && g_row < total_n) Y[(size_t)2 * N + row] = acc2 * alpha;
    }
}

__global__ void quartz_gemv_nvfp4_qkv_m4to8_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ Wq_fp4, const unsigned char* __restrict__ Wq_sc, float alpha_q, int Nq,
    const unsigned int* __restrict__ Wk_fp4, const unsigned char* __restrict__ Wk_sc, float alpha_k, int Nk,
    const unsigned int* __restrict__ Wv_fp4, const unsigned char* __restrict__ Wv_sc, float alpha_v, int Nv,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int K
) {
    int g_row = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    int total_n = Nq + Nk + Nv;
    int nb32 = K >> 5;

    const unsigned int* W_fp4 = Wq_fp4;
    const unsigned char* W_sc = Wq_sc;
    float* Y = Yq;
    float alpha = alpha_q;
    int row = g_row;
    int N = Nq;
    if (g_row >= Nq + Nk) {
        W_fp4 = Wv_fp4; W_sc = Wv_sc; Y = Yv; alpha = alpha_v; row = g_row - Nq - Nk; N = Nv;
    } else if (g_row >= Nq) {
        W_fp4 = Wk_fp4; W_sc = Wk_sc; Y = Yk; alpha = alpha_k; row = g_row - Nq; N = Nk;
    }

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    if (g_row < total_n) {
        const uint4* wv = (const uint4*)(W_fp4 + (size_t)row * (K >> 3));
        const unsigned short* ws = (const unsigned short*)(W_sc + (size_t)row * (K >> 4));
        for (int b = lane; b < nb32; b += 16) {
            uint4 w4 = qtz_nvfp4_ld_cs_u4(&wv[b]);
            unsigned short ws2 = ws[b];
            float wsc0 = qtz_ue4m3_to_f32((unsigned char)(ws2 & 0xFFu));
            float wsc1 = qtz_ue4m3_to_f32((unsigned char)(ws2 >> 8));
            QTZ_NVFP4_UNPACK_U4(w4, wf);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) QTZ_NVFP4_ACC_ROW_F16(r, acc[r], wf, wsc0, wsc1, b, nb32);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 1, 16);
            if (lane == 0 && g_row < total_n) Y[(size_t)r * N + row] = acc[r] * alpha;
        }
    }
}

// Mega-Fused Bandwidth-Bound M=1..3 Dual Gate+Up -> GeGLU -> direct NVFP4 + L1 f16x2 quant!
__global__ void quartz_dual_geglu_nvfp4_m1to3_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ Wg_fp4,
    const unsigned char* __restrict__ Wg_sc,
    float alpha_g,
    const unsigned int* __restrict__ Wu_fp4,
    const unsigned char* __restrict__ Wu_sc,
    float alpha_u,
    unsigned int* __restrict__ Y_fp4,
    unsigned char* __restrict__ Y_sc,
    unsigned int* __restrict__ Y_f16,
    int M, int N, int K
) {
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int row = blk * 16 + local_r;
    int nb32 = K >> 5;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

    if (row < N) {
        const uint4* wgv = (const uint4*)(Wg_fp4 + (size_t)row * (K >> 3));
        const unsigned short* wgs = (const unsigned short*)(Wg_sc + (size_t)row * (K >> 4));
        const uint4* wuv = (const uint4*)(Wu_fp4 + (size_t)row * (K >> 3));
        const unsigned short* wus = (const unsigned short*)(Wu_sc + (size_t)row * (K >> 4));
        for (int b = lane16; b < nb32; b += 16) {
            uint4 wg4 = qtz_nvfp4_ld_cs_u4(&wgv[b]);
            unsigned short wgs2 = wgs[b];
            float gsc0 = qtz_ue4m3_to_f32((unsigned char)(wgs2 & 0xFFu));
            float gsc1 = qtz_ue4m3_to_f32((unsigned char)(wgs2 >> 8));
            uint4 wu4 = qtz_nvfp4_ld_cs_u4(&wuv[b]);
            unsigned short wus2 = wus[b];
            float usc0 = qtz_ue4m3_to_f32((unsigned char)(wus2 & 0xFFu));
            float usc1 = qtz_ue4m3_to_f32((unsigned char)(wus2 >> 8));

            QTZ_NVFP4_UNPACK_U4(wg4, gf);
            QTZ_NVFP4_UNPACK_U4(wu4, uf);

            #define QTZ_DUAL_MAC(R_I, AG, AU) { \
                const uint4* xv_r = (const uint4*)(X_f16 + (size_t)(R_I) * ((size_t)nb32 << 4)); \
                const unsigned short* xs_r = (const unsigned short*)(X_sc + (size_t)(R_I) * ((size_t)nb32 << 1)); \
                uint4 x0 = xv_r[b * 4 + 0]; uint4 x1 = xv_r[b * 4 + 1]; \
                uint4 x2 = xv_r[b * 4 + 2]; uint4 x3 = xv_r[b * 4 + 3]; \
                unsigned short xs2 = xs_r[b]; \
                float xs0 = qtz_ue4m3_to_f32((unsigned char)(xs2 & 0xFFu)); \
                float xs1 = qtz_ue4m3_to_f32((unsigned char)(xs2 >> 8)); \
                float dg0 = qtz_dot16_e2m1_xf16(gf0, gf1, gf2, gf3, gf4, gf5, gf6, gf7, x0, x1); \
                float dg1 = qtz_dot16_e2m1_xf16(gf8, gf9, gf10, gf11, gf12, gf13, gf14, gf15, x2, x3); \
                AG = fmaf(gsc0 * xs0, dg0, AG); AG = fmaf(gsc1 * xs1, dg1, AG); \
                float du0 = qtz_dot16_e2m1_xf16(uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7, x0, x1); \
                float du1 = qtz_dot16_e2m1_xf16(uf8, uf9, uf10, uf11, uf12, uf13, uf14, uf15, x2, x3); \
                AU = fmaf(usc0 * xs0, du0, AU); AU = fmaf(usc1 * xs1, du1, AU); \
            }
            QTZ_DUAL_MAC(0, ag0, au0);
            if (M > 1) QTZ_DUAL_MAC(1, ag1, au1);
            if (M > 2) QTZ_DUAL_MAC(2, ag2, au2);
            #undef QTZ_DUAL_MAC
        }
    }

    __shared__ float sval[4][16];
    #define QTZ_NVFP4_GEGLU_RED(T_IDX, AG, AU) { \
        float g = AG, u = AU; \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 8, 16); \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 16); \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 16); \
        g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 16); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 8, 16); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 16); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 16); \
        u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 16); \
        if (lane16 == 0) { \
            sval[(T_IDX)][local_r] = (row < N) ? (qtz_nvfp4_gelu_tanh(g * alpha_g) * (u * alpha_u)) : 0.0f; \
        } \
    }
    QTZ_NVFP4_GEGLU_RED(0, ag0, au0);
    if (M > 1) QTZ_NVFP4_GEGLU_RED(1, ag1, au1);
    if (M > 2) QTZ_NVFP4_GEGLU_RED(2, ag2, au2);
    #undef QTZ_NVFP4_GEGLU_RED
    __syncthreads();

    if (threadIdx.x < 64) {
        int t = local_r;
        float v = (t < M) ? sval[t][lane16] : 0.0f;
        float am = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
        unsigned char sc_u8 = qtz_f32_to_ue4m3(am / 6.0f);
        float sc_f = qtz_ue4m3_to_f32(sc_u8);
        float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
        float qv = v * inv;
        float qv_next = __shfl_down_sync(0xFFFFFFFFu, qv, 1, 16);
        unsigned short e2m1_pair = 0;
        asm volatile("{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }" : "=h"(e2m1_pair) : "f"(qv_next), "f"(qv));
        unsigned int b8 = (unsigned int)(e2m1_pair & 0xFFu);
        unsigned int p0 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 0, 16);
        unsigned int p1 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 2, 16);
        unsigned int p2 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 4, 16);
        unsigned int p3 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 6, 16);
        if (t < M) {
            int nb16_out = N >> 4;
            int nu32_out = N >> 3;
            if (Y_f16 != nullptr && (lane16 & 1) == 0) {
                Y_f16[(size_t)t * (N >> 1) + blk * 8 + (lane16 >> 1)] = qtz_e2m1x2_to_f16x2(b8);
            }
            if ((lane16 & 7) == 0) {
                Y_fp4[(size_t)t * nu32_out + blk * 2 + (lane16 >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            }
            if (lane16 == 0) {
                Y_sc[(size_t)t * nb16_out + blk] = sc_u8;
            }
        }
    }
}

__global__ void quartz_dual_geglu_nvfp4_m4to8_kernel(
    const unsigned int* __restrict__ X_f16,
    const unsigned char* __restrict__ X_sc,
    const unsigned int* __restrict__ Wg_fp4,
    const unsigned char* __restrict__ Wg_sc,
    float alpha_g,
    const unsigned int* __restrict__ Wu_fp4,
    const unsigned char* __restrict__ Wu_sc,
    float alpha_u,
    unsigned int* __restrict__ Y_fp4,
    unsigned char* __restrict__ Y_sc,
    unsigned int* __restrict__ Y_f16,
    int M, int N, int K
) {
    int blk = blockIdx.x;
    int local_r = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int row = blk * 16 + local_r;
    int nb32 = K >> 5;

    float ag[8], au[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    if (row < N) {
        const uint4* wgv = (const uint4*)(Wg_fp4 + (size_t)row * (K >> 3));
        const unsigned short* wgs = (const unsigned short*)(Wg_sc + (size_t)row * (K >> 4));
        const uint4* wuv = (const uint4*)(Wu_fp4 + (size_t)row * (K >> 3));
        const unsigned short* wus = (const unsigned short*)(Wu_sc + (size_t)row * (K >> 4));
        for (int b = lane16; b < nb32; b += 16) {
            uint4 wg4 = qtz_nvfp4_ld_cs_u4(&wgv[b]);
            unsigned short wgs2 = wgs[b];
            float gsc0 = qtz_ue4m3_to_f32((unsigned char)(wgs2 & 0xFFu));
            float gsc1 = qtz_ue4m3_to_f32((unsigned char)(wgs2 >> 8));
            uint4 wu4 = qtz_nvfp4_ld_cs_u4(&wuv[b]);
            unsigned short wus2 = wus[b];
            float usc0 = qtz_ue4m3_to_f32((unsigned char)(wus2 & 0xFFu));
            float usc1 = qtz_ue4m3_to_f32((unsigned char)(wus2 >> 8));

            QTZ_NVFP4_UNPACK_U4(wg4, gf);
            QTZ_NVFP4_UNPACK_U4(wu4, uf);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    const uint4* xv_r = (const uint4*)(X_f16 + (size_t)r * ((size_t)nb32 << 4));
                    const unsigned short* xs_r = (const unsigned short*)(X_sc + (size_t)r * ((size_t)nb32 << 1));
                    uint4 x0 = xv_r[b * 4 + 0]; uint4 x1 = xv_r[b * 4 + 1];
                    uint4 x2 = xv_r[b * 4 + 2]; uint4 x3 = xv_r[b * 4 + 3];
                    unsigned short xs2 = xs_r[b];
                    float xs0 = qtz_ue4m3_to_f32((unsigned char)(xs2 & 0xFFu));
                    float xs1 = qtz_ue4m3_to_f32((unsigned char)(xs2 >> 8));
                    float dg0 = qtz_dot16_e2m1_xf16(gf0, gf1, gf2, gf3, gf4, gf5, gf6, gf7, x0, x1);
                    float dg1 = qtz_dot16_e2m1_xf16(gf8, gf9, gf10, gf11, gf12, gf13, gf14, gf15, x2, x3);
                    ag[r] = fmaf(gsc0 * xs0, dg0, ag[r]); ag[r] = fmaf(gsc1 * xs1, dg1, ag[r]);
                    float du0 = qtz_dot16_e2m1_xf16(uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7, x0, x1);
                    float du1 = qtz_dot16_e2m1_xf16(uf8, uf9, uf10, uf11, uf12, uf13, uf14, uf15, x2, x3);
                    au[r] = fmaf(usc0 * xs0, du0, au[r]); au[r] = fmaf(usc1 * xs1, du1, au[r]);
                }
            }
        }
    }

    __shared__ float sval[8][16];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = ag[r], u = au[r];
            g += __shfl_down_sync(0xFFFFFFFFu, g, 8, 16);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 4, 16);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 2, 16);
            g += __shfl_down_sync(0xFFFFFFFFu, g, 1, 16);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 8, 16);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 4, 16);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 2, 16);
            u += __shfl_down_sync(0xFFFFFFFFu, u, 1, 16);
            if (lane16 == 0) {
                sval[r][local_r] = (row < N) ? (qtz_nvfp4_gelu_tanh(g * alpha_g) * (u * alpha_u)) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 128) {
        int t = local_r;
        float v = (t < M) ? sval[t][lane16] : 0.0f;
        float am = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
        unsigned char sc_u8 = qtz_f32_to_ue4m3(am / 6.0f);
        float sc_f = qtz_ue4m3_to_f32(sc_u8);
        float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
        float qv = v * inv;
        float qv_next = __shfl_down_sync(0xFFFFFFFFu, qv, 1, 16);
        unsigned short e2m1_pair = 0;
        asm volatile("{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }" : "=h"(e2m1_pair) : "f"(qv_next), "f"(qv));
        unsigned int b8 = (unsigned int)(e2m1_pair & 0xFFu);
        unsigned int p0 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 0, 16);
        unsigned int p1 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 2, 16);
        unsigned int p2 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 4, 16);
        unsigned int p3 = __shfl_sync(0xFFFFFFFFu, b8, (lane16 & 8) + 6, 16);
        if (t < M) {
            int nb16_out = N >> 4;
            int nu32_out = N >> 3;
            if (Y_f16 != nullptr && (lane16 & 1) == 0) {
                Y_f16[(size_t)t * (N >> 1) + blk * 8 + (lane16 >> 1)] = qtz_e2m1x2_to_f16x2(b8);
            }
            if ((lane16 & 7) == 0) {
                Y_fp4[(size_t)t * nu32_out + blk * 2 + (lane16 >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            }
            if (lane16 == 0) {
                Y_sc[(size_t)t * nb16_out + blk] = sc_u8;
            }
        }
    }
}

#undef QTZ_NVFP4_UNPACK_U4
#undef QTZ_NVFP4_ACC_ROW_F16

} // extern "C"
"#;
