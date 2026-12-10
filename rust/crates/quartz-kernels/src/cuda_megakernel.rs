//! Single-Launch Persistent Cooperative Megakernel for Pure-Rust NVIDIA CUDA Decode (SM 8.0–12.0).
//!
//! Collapses an ENTIRE 35-layer (`quartz-2b`) or 42-layer (`quartz-4b`) transformer decode step —
//! including optional MTP `K`-step shortlist drafting, GPU embedding + PLE init, all QKV / Attention /
//! MLP / PLE layers, and fused zero-logits-write `lm_head + argmax` — into **1 SINGLE KERNEL LAUNCH**!
//!
//! Uses hardware occupancy (`cuOccupancyMaxActiveBlocksPerMultiprocessor`) to guarantee 100%
//! simultaneous SM residency with an L2-resident sense-reversing atomic grid barrier (`~0.35 us`
//! vs `~3-6 us` per CUDA Graph kernel boundary!), plus `ld.global.cs` cache-streaming loads on
//! large weights so activations, KV cache, and the `16K/32K` shortlist `lm_head` stay hot in L2!

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MegaLayerDesc {
    pub q_pk: u64,
    pub q_sc: u64,
    pub k_pk: u64,
    pub k_sc: u64,
    pub v_pk: u64,
    pub v_sc: u64,
    pub o_pk: u64,
    pub o_sc: u64,
    pub g_pk: u64,
    pub g_sc: u64,
    pub u_pk: u64,
    pub u_sc: u64,
    pub d_pk: u64,
    pub d_sc: u64,
    pub pg_pk: u64,
    pub pg_sc: u64,
    pub pp_pk: u64,
    pub pp_sc: u64,
    pub in_ln: u64,
    pub q_nw: u64,
    pub k_nw: u64,
    pub pa_ln: u64,
    pub pf_ln: u64,
    pub pff_ln: u64,
    pub pple_ln: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub layer_scalar: f32,
    pub is_sliding: i32,
    pub head_dim: i32,
    pub kv_heads: i32,
    pub eff_kvh: i32,
    pub is_reused: i32,
    pub mlp_inter: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MegaMtpHeadDesc {
    pub h_nw: u64,
    pub e_nw: u64,
    pub f_pk: u64,
    pub f_sc: u64,
    pub mlp_nw: u64,
    pub g_pk: u64,
    pub g_sc: u64,
    pub u_pk: u64,
    pub u_sc: u64,
    pub d_pk: u64,
    pub d_sc: u64,
    pub fin_nw: u64,
    pub mlp_inter: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MegaDecodeArgs {
    pub layers: u64,
    pub mtp_heads: u64,
    pub emb_i8: u64,
    pub emb_sc: u64,
    pub ple_i8: u64,
    pub ple_sc: u64,
    pub ple_proj_pk: u64,
    pub ple_proj_sc: u64,
    pub ple_nw: u64,
    pub fin_ln: u64,
    pub lm_pk: u64,
    pub lm_sc: u64,
    pub lm_short_pk: u64,
    pub lm_short_sc: u64,
    pub shortlist_ids: u64,
    pub cos_sl_all: u64,
    pub sin_sl_all: u64,
    pub cos_fu_all: u64,
    pub sin_fu_all: u64,
    pub d_hidden: u64,
    pub d_normed: u64,
    pub d_proj_tmp: u64,
    pub d_q_raw: u64,
    pub d_k_raw: u64,
    pub d_v_raw: u64,
    pub d_gate: u64,
    pub d_tok_ple: u64,
    pub d_proj_ple: u64,
    pub d_ple_out: u64,
    pub d_x_q: u64,
    pub d_x_ds: u64,
    pub d_x_q2: u64,
    pub d_x_ds2: u64,
    pub d_mtp_h: u64,
    pub d_mtp_z: u64,
    pub d_mtp_mlp: u64,
    pub d_step_tok_ids: u64,
    pub d_step_meta: u64,
    pub d_out_ids: u64,
    pub d_part_vals: u64,
    pub d_part_ids: u64,
    pub d_bar_cnt: u64,
    pub d_bar_sense: u64,
    pub num_layers: i32,
    pub n_heads: i32,
    pub d: i32,
    pub ple_d: i32,
    pub sliding_window: i32,
    pub vocab: i32,
    pub shortlist_v: i32,
    pub mtp_k: i32,
    pub n_step: i32,
    pub auto_inc: i32,
    pub embed_scale: f32,
    pub ple_embed_scale: f32,
    pub model_proj_scale: f32,
    pub eps: f32,
}

pub const QUARTZ_MEGAKERNEL_CUDA_SRC: &str = r#"
struct MegaLayerDesc {
    unsigned long long q_pk, q_sc;
    unsigned long long k_pk, k_sc;
    unsigned long long v_pk, v_sc;
    unsigned long long o_pk, o_sc;
    unsigned long long g_pk, g_sc;
    unsigned long long u_pk, u_sc;
    unsigned long long d_pk, d_sc;
    unsigned long long pg_pk, pg_sc;
    unsigned long long pp_pk, pp_sc;
    unsigned long long in_ln, q_nw, k_nw, pa_ln, pf_ln, pff_ln, pple_ln;
    unsigned long long k_cache, v_cache;
    float layer_scalar;
    int is_sliding, head_dim, kv_heads, eff_kvh, is_reused, mlp_inter, _pad;
};

struct MegaMtpHeadDesc {
    unsigned long long h_nw, e_nw, f_pk, f_sc, mlp_nw;
    unsigned long long g_pk, g_sc, u_pk, u_sc, d_pk, d_sc, fin_nw;
    int mlp_inter, _pad;
};

struct MegaDecodeArgs {
    unsigned long long layers, mtp_heads;
    unsigned long long emb_i8, emb_sc, ple_i8, ple_sc, ple_proj_pk, ple_proj_sc, ple_nw, fin_ln;
    unsigned long long lm_pk, lm_sc, lm_short_pk, lm_short_sc, shortlist_ids;
    unsigned long long cos_sl_all, sin_sl_all, cos_fu_all, sin_fu_all;
    unsigned long long d_hidden, d_normed, d_proj_tmp;
    unsigned long long d_q_raw, d_k_raw, d_v_raw, d_gate;
    unsigned long long d_tok_ple, d_proj_ple, d_ple_out;
    unsigned long long d_x_q, d_x_ds, d_x_q2, d_x_ds2;
    unsigned long long d_mtp_h, d_mtp_z, d_mtp_mlp;
    unsigned long long d_step_tok_ids, d_step_meta, d_out_ids;
    unsigned long long d_part_vals, d_part_ids;
    unsigned long long d_bar_cnt, d_bar_sense;
    int num_layers, n_heads, d, ple_d, sliding_window;
    int vocab, shortlist_v, mtp_k, n_step, auto_inc;
    float embed_scale, ple_embed_scale, model_proj_scale, eps;
};

__device__ __forceinline__ void mega_grid_sync(
    int* bar_cnt,
    int* bar_sense,
    int num_ctas,
    int& local_sense
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        int target = local_sense ^ 1;
        int arrived = atomicAdd(bar_cnt, 1);
        if (arrived == num_ctas - 1) {
            atomicExch(bar_cnt, 0);
            __threadfence();
            asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(bar_sense), "r"(target) : "memory");
        } else {
            int cur;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(bar_sense) : "memory");
            } while (cur != target);
        }
    }
    local_sense ^= 1;
    __syncthreads();
}

__device__ __forceinline__ float mega_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

// Warp-level Q8_1 block32 quantizer: `val` from 32 lanes -> `out_q[blk*32+lane]`, `out_ds[blk]`.
__device__ __forceinline__ void mega_warp_quant_b32(
    float val,
    signed char* out_q,
    float2* out_ds,
    int blk,
    int lane
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d_sc = amax * (1.0f / 127.0f);
    float inv = (d_sc > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out_q[(size_t)blk * 32 + lane] = (signed char)q;
    float s = (float)q * d_sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    }
    if (lane == 0) out_ds[blk] = make_float2(d_sc, s);
}

// Compute 1 row of Q4_0 or INT8 `__dp4a` dot product across `STRIDE_T` lanes (16, 32, or 64).
// For STRIDE_T=64 (2 warps/row), each warp returns its 32-lane partial sum for caller 2-warp combine.
template <bool IS_Q4, int FIXED_M, bool USE_CS, int STRIDE_T>
__device__ __forceinline__ void mega_row_dot_t(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ W_pk,
    const void* __restrict__ W_sc,
    int row,
    int M,
    int K,
    int lane_t,
    float& a0, float& a1, float& a2, float& a3
) {
    int nb = K >> 5;
    const int4* xqv0 = (const int4*)X_q;
    const int4* xqv1 = xqv0 + nb * 2;
    const int4* xqv2 = xqv0 + nb * 4;
    const int4* xqv3 = xqv0 + nb * 6;
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;

    if (IS_Q4) {
        const uint4* wv = (const uint4*)((const unsigned char*)W_pk + (size_t)row * (K >> 1));
        const unsigned short* wsc = (const unsigned short*)W_sc + (size_t)row * nb;
        for (int b = lane_t; b < nb; b += STRIDE_T) {
            uint4 pk = USE_CS ? qtz_ld_cs_u4(&wv[b]) : wv[b];
            float sc = qtz_f16_bits_to_f32(wsc[b]);
            int w0 = (int)(pk.x & 0x0F0F0F0Fu), w1 = (int)(pk.y & 0x0F0F0F0Fu);
            int w2 = (int)(pk.z & 0x0F0F0F0Fu), w3 = (int)(pk.w & 0x0F0F0F0Fu);
            int w4 = (int)((pk.x >> 4) & 0x0F0F0F0Fu), w5 = (int)((pk.y >> 4) & 0x0F0F0F0Fu);
            int w6 = (int)((pk.z >> 4) & 0x0F0F0F0Fu), w7 = (int)((pk.w >> 4) & 0x0F0F0F0Fu);
            {
                int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1]; float2 ds = X_ds[b];
                int dp = 0;
                dp = qtz_dp4a(w0, xlo.x, dp); dp = qtz_dp4a(w1, xlo.y, dp);
                dp = qtz_dp4a(w2, xlo.z, dp); dp = qtz_dp4a(w3, xlo.w, dp);
                dp = qtz_dp4a(w4, xhi.x, dp); dp = qtz_dp4a(w5, xhi.y, dp);
                dp = qtz_dp4a(w6, xhi.z, dp); dp = qtz_dp4a(w7, xhi.w, dp);
                a0 = fmaf(sc, fmaf((float)dp, ds.x, -8.0f * ds.y), a0);
            }
            if (FIXED_M != 1 && M > 1) {
                int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1]; float2 ds = X_ds[nb + b];
                int dp = 0;
                dp = qtz_dp4a(w0, xlo.x, dp); dp = qtz_dp4a(w1, xlo.y, dp);
                dp = qtz_dp4a(w2, xlo.z, dp); dp = qtz_dp4a(w3, xlo.w, dp);
                dp = qtz_dp4a(w4, xhi.x, dp); dp = qtz_dp4a(w5, xhi.y, dp);
                dp = qtz_dp4a(w6, xhi.z, dp); dp = qtz_dp4a(w7, xhi.w, dp);
                a1 = fmaf(sc, fmaf((float)dp, ds.x, -8.0f * ds.y), a1);
            }
            if (FIXED_M != 1 && M > 2) {
                int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1]; float2 ds = X_ds[2 * nb + b];
                int dp = 0;
                dp = qtz_dp4a(w0, xlo.x, dp); dp = qtz_dp4a(w1, xlo.y, dp);
                dp = qtz_dp4a(w2, xlo.z, dp); dp = qtz_dp4a(w3, xlo.w, dp);
                dp = qtz_dp4a(w4, xhi.x, dp); dp = qtz_dp4a(w5, xhi.y, dp);
                dp = qtz_dp4a(w6, xhi.z, dp); dp = qtz_dp4a(w7, xhi.w, dp);
                a2 = fmaf(sc, fmaf((float)dp, ds.x, -8.0f * ds.y), a2);
            }
            if (FIXED_M != 1 && M > 3) {
                int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1]; float2 ds = X_ds[3 * nb + b];
                int dp = 0;
                dp = qtz_dp4a(w0, xlo.x, dp); dp = qtz_dp4a(w1, xlo.y, dp);
                dp = qtz_dp4a(w2, xlo.z, dp); dp = qtz_dp4a(w3, xlo.w, dp);
                dp = qtz_dp4a(w4, xhi.x, dp); dp = qtz_dp4a(w5, xhi.y, dp);
                dp = qtz_dp4a(w6, xhi.z, dp); dp = qtz_dp4a(w7, xhi.w, dp);
                a3 = fmaf(sc, fmaf((float)dp, ds.x, -8.0f * ds.y), a3);
            }
        }
        if (STRIDE_T == 16) {
            unsigned hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(hw_mask, a0, off, 16);
                if (FIXED_M != 1 && M > 1) a1 += __shfl_down_sync(hw_mask, a1, off, 16);
                if (FIXED_M != 1 && M > 2) a2 += __shfl_down_sync(hw_mask, a2, off, 16);
                if (FIXED_M != 1 && M > 3) a3 += __shfl_down_sync(hw_mask, a3, off, 16);
            }
        } else {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (FIXED_M != 1 && M > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (FIXED_M != 1 && M > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (FIXED_M != 1 && M > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
        }
    } else {
        const int4* wv = (const int4*)((const signed char*)W_pk + (size_t)row * K);
        float wsc = ((const float*)W_sc)[row];
        for (int b = lane_t; b < nb; b += STRIDE_T) {
            int4 wlo = USE_CS ? qtz_ld_cs_i4(&wv[b * 2]) : wv[b * 2];
            int4 whi = USE_CS ? qtz_ld_cs_i4(&wv[b * 2 + 1]) : wv[b * 2 + 1];
            {
                int4 xlo = xqv0[b * 2], xhi = xqv0[b * 2 + 1];
                int dp = 0;
                dp = qtz_dp4a(wlo.x, xlo.x, dp); dp = qtz_dp4a(wlo.y, xlo.y, dp);
                dp = qtz_dp4a(wlo.z, xlo.z, dp); dp = qtz_dp4a(wlo.w, xlo.w, dp);
                dp = qtz_dp4a(whi.x, xhi.x, dp); dp = qtz_dp4a(whi.y, xhi.y, dp);
                dp = qtz_dp4a(whi.z, xhi.z, dp); dp = qtz_dp4a(whi.w, xhi.w, dp);
                a0 = fmaf((float)dp, X_ds[b].x, a0);
            }
            if (FIXED_M != 1 && M > 1) {
                int4 xlo = xqv1[b * 2], xhi = xqv1[b * 2 + 1];
                int dp = 0;
                dp = qtz_dp4a(wlo.x, xlo.x, dp); dp = qtz_dp4a(wlo.y, xlo.y, dp);
                dp = qtz_dp4a(wlo.z, xlo.z, dp); dp = qtz_dp4a(wlo.w, xlo.w, dp);
                dp = qtz_dp4a(whi.x, xhi.x, dp); dp = qtz_dp4a(whi.y, xhi.y, dp);
                dp = qtz_dp4a(whi.z, xhi.z, dp); dp = qtz_dp4a(whi.w, xhi.w, dp);
                a1 = fmaf((float)dp, X_ds[nb + b].x, a1);
            }
            if (FIXED_M != 1 && M > 2) {
                int4 xlo = xqv2[b * 2], xhi = xqv2[b * 2 + 1];
                int dp = 0;
                dp = qtz_dp4a(wlo.x, xlo.x, dp); dp = qtz_dp4a(wlo.y, xlo.y, dp);
                dp = qtz_dp4a(wlo.z, xlo.z, dp); dp = qtz_dp4a(wlo.w, xlo.w, dp);
                dp = qtz_dp4a(whi.x, xhi.x, dp); dp = qtz_dp4a(whi.y, xhi.y, dp);
                dp = qtz_dp4a(whi.z, xhi.z, dp); dp = qtz_dp4a(whi.w, xhi.w, dp);
                a2 = fmaf((float)dp, X_ds[2 * nb + b].x, a2);
            }
            if (FIXED_M != 1 && M > 3) {
                int4 xlo = xqv3[b * 2], xhi = xqv3[b * 2 + 1];
                int dp = 0;
                dp = qtz_dp4a(wlo.x, xlo.x, dp); dp = qtz_dp4a(wlo.y, xlo.y, dp);
                dp = qtz_dp4a(wlo.z, xlo.z, dp); dp = qtz_dp4a(wlo.w, xlo.w, dp);
                dp = qtz_dp4a(whi.x, xhi.x, dp); dp = qtz_dp4a(whi.y, xhi.y, dp);
                dp = qtz_dp4a(whi.z, xhi.z, dp); dp = qtz_dp4a(whi.w, xhi.w, dp);
                a3 = fmaf((float)dp, X_ds[3 * nb + b].x, a3);
            }
        }
        if (STRIDE_T == 16) {
            unsigned hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(hw_mask, a0, off, 16);
                if (FIXED_M != 1 && M > 1) a1 += __shfl_down_sync(hw_mask, a1, off, 16);
                if (FIXED_M != 1 && M > 2) a2 += __shfl_down_sync(hw_mask, a2, off, 16);
                if (FIXED_M != 1 && M > 3) a3 += __shfl_down_sync(hw_mask, a3, off, 16);
            }
        } else {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (FIXED_M != 1 && M > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (FIXED_M != 1 && M > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (FIXED_M != 1 && M > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
        }
        a0 *= wsc;
        if (FIXED_M != 1 && M > 1) a1 *= wsc;
        if (FIXED_M != 1 && M > 2) a2 *= wsc;
        if (FIXED_M != 1 && M > 3) a3 *= wsc;
    }
}

template <bool IS_Q4, int FIXED_M, bool USE_CS>
__device__ __forceinline__ void mega_row_dot16(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ W_pk,
    const void* __restrict__ W_sc,
    int row, int M, int K, int lane,
    float& a0, float& a1, float& a2, float& a3
) {
    mega_row_dot_t<IS_Q4, FIXED_M, USE_CS, 16>(X_q, X_ds, W_pk, W_sc, row, M, K, lane, a0, a1, a2, a3);
}

// Persistent Adaptive-Width Grid-Stride GEMV (100% SM saturation across ALL matrix sizes!):
//   - N <= 2048 && K >= 1024: 4 rows/CTA (64 threads = 2 warps/row) -> 384+ CTA passes on 340 CTAs!
//   - N <= 4608:              8 rows/CTA (32 threads = 1 warp/row)  -> 320-576 CTA passes!
//   - N >  4608:             16 rows/CTA (16 threads = 1 half-warp/row)
template <bool IS_Q4, int FIXED_M, bool USE_CS>
__device__ __forceinline__ void mega_gemv(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ W_pk,
    const void* __restrict__ W_sc,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    int bid,
    int num_ctas,
    float s_vals[4][32]
) {
    int tid = threadIdx.x;
    if (N <= 2048 && K >= 1024) {
        // 4 rows/CTA, 64 threads (2 warps) per row!
        int r_loc = tid >> 6;       // 0..3
        int w_sub = (tid >> 5) & 1; // 0 or 1
        int lane32 = tid & 31;
        int lane64 = tid & 63;
        int stride = num_ctas * 4;
        for (int base = bid * 4; base < N; base += stride) {
            int row = base + r_loc;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (row < N) {
                mega_row_dot_t<IS_Q4, FIXED_M, USE_CS, 64>(X_q, X_ds, W_pk, W_sc, row, M, K, lane64, a0, a1, a2, a3);
            }
            if (lane32 == 0) {
                s_vals[0][r_loc * 2 + w_sub] = a0;
                if (FIXED_M != 1 && M > 1) s_vals[1][r_loc * 2 + w_sub] = a1;
                if (FIXED_M != 1 && M > 2) s_vals[2][r_loc * 2 + w_sub] = a2;
                if (FIXED_M != 1 && M > 3) s_vals[3][r_loc * 2 + w_sub] = a3;
            }
            __syncthreads();
            if (lane64 == 0 && row < N) {
                Y[row] = s_vals[0][r_loc * 2] + s_vals[0][r_loc * 2 + 1];
                if (FIXED_M != 1 && M > 1) Y[N + row] = s_vals[1][r_loc * 2] + s_vals[1][r_loc * 2 + 1];
                if (FIXED_M != 1 && M > 2) Y[2 * N + row] = s_vals[2][r_loc * 2] + s_vals[2][r_loc * 2 + 1];
                if (FIXED_M != 1 && M > 3) Y[3 * N + row] = s_vals[3][r_loc * 2] + s_vals[3][r_loc * 2 + 1];
            }
            __syncthreads();
        }
    } else if (N <= 4608) {
        // 8 rows/CTA, 32 threads (1 warp) per row!
        int wid = tid >> 5;
        int lane32 = tid & 31;
        int stride = num_ctas * 8;
        for (int row = bid * 8 + wid; row < N; row += stride) {
            float a0, a1, a2, a3;
            mega_row_dot_t<IS_Q4, FIXED_M, USE_CS, 32>(X_q, X_ds, W_pk, W_sc, row, M, K, lane32, a0, a1, a2, a3);
            if (lane32 == 0) {
                Y[row] = a0;
                if (FIXED_M != 1 && M > 1) Y[N + row] = a1;
                if (FIXED_M != 1 && M > 2) Y[2 * N + row] = a2;
                if (FIXED_M != 1 && M > 3) Y[3 * N + row] = a3;
            }
        }
    } else {
        int hw = tid >> 4;
        int lane = tid & 15;
        int stride = num_ctas * 16;
        for (int row = bid * 16 + hw; row < N; row += stride) {
            float a0, a1, a2, a3;
            mega_row_dot16<IS_Q4, FIXED_M, USE_CS>(X_q, X_ds, W_pk, W_sc, row, M, K, lane, a0, a1, a2, a3);
            if (lane == 0) {
                Y[row] = a0;
                if (FIXED_M != 1 && M > 1) Y[N + row] = a1;
                if (FIXED_M != 1 && M > 2) Y[2 * N + row] = a2;
                if (FIXED_M != 1 && M > 3) Y[3 * N + row] = a3;
            }
        }
    }
}

// Persistent Grid-Stride Fused Q + K + V GEMV at 1 Warp/Row (8 rows/CTA -> 100% SM saturation!)
template <bool IS_Q4, int FIXED_M>
__device__ __forceinline__ void mega_qkv(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const MegaLayerDesc& ly,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M,
    int nq,
    int nk,
    int K,
    int bid,
    int num_ctas
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_tot = nq + 2 * nk;
    int stride = num_ctas * 8;
    for (int g = bid * 8 + wid; g < n_tot; g += stride) {
        const void* wpk;
        const void* wsc;
        float* ydst;
        int row, n_out;
        if (g < nq) {
            wpk = (const void*)ly.q_pk; wsc = (const void*)ly.q_sc; ydst = Yq; row = g; n_out = nq;
        } else if (g < nq + nk) {
            wpk = (const void*)ly.k_pk; wsc = (const void*)ly.k_sc; ydst = Yk; row = g - nq; n_out = nk;
        } else {
            wpk = (const void*)ly.v_pk; wsc = (const void*)ly.v_sc; ydst = Yv; row = g - nq - nk; n_out = nk;
        }
        float a0, a1, a2, a3;
        mega_row_dot_t<IS_Q4, FIXED_M, false, 32>(X_q, X_ds, wpk, wsc, row, M, K, lane, a0, a1, a2, a3);
        if (lane == 0) {
            ydst[row] = a0;
            if (FIXED_M != 1 && M > 1) ydst[n_out + row] = a1;
            if (FIXED_M != 1 && M > 2) ydst[2 * n_out + row] = a2;
            if (FIXED_M != 1 && M > 3) ydst[3 * n_out + row] = a3;
        }
    }
}

// Persistent High-Parallelism Dual GeGLU + Q8_1 Quantization:
//   - N <= 8192 (e.g. 2B 6144 & MTP 1536): 8 rows/CTA (32t/row) -> ALL 340 CTAs active!
//   - N >  8192 (e.g. 2B 12288 & 4B 10240/20480): 32 rows/CTA fused direct Q8_1 (0 extra barrier!)
template <bool IS_Q4, int FIXED_M>
__device__ __forceinline__ void mega_dual_geglu_quant(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ Wg_pk,
    const void* __restrict__ Wg_sc,
    const void* __restrict__ Wu_pk,
    const void* __restrict__ Wu_sc,
    float* __restrict__ d_gate_tmp,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M,
    int N,
    int K,
    int bid,
    int num_ctas,
    int* bar_cnt,
    int* bar_sense,
    int& local_sense,
    float s_vals[4][32]
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wlane = tid & 31;
    int n_blk32 = N >> 5;
    if (N <= 8192) {
        int stride = num_ctas * 8;
        for (int row = bid * 8 + wid; row < N; row += stride) {
            float g0, g1, g2, g3, u0, u1, u2, u3;
            mega_row_dot_t<IS_Q4, FIXED_M, true, 32>(X_q, X_ds, Wg_pk, Wg_sc, row, M, K, wlane, g0, g1, g2, g3);
            mega_row_dot_t<IS_Q4, FIXED_M, true, 32>(X_q, X_ds, Wu_pk, Wu_sc, row, M, K, wlane, u0, u1, u2, u3);
            if (wlane == 0) {
                d_gate_tmp[row] = mega_gelu_tanh(g0) * u0;
                if (FIXED_M != 1 && M > 1) d_gate_tmp[N + row] = mega_gelu_tanh(g1) * u1;
                if (FIXED_M != 1 && M > 2) d_gate_tmp[2 * N + row] = mega_gelu_tanh(g2) * u2;
                if (FIXED_M != 1 && M > 3) d_gate_tmp[3 * N + row] = mega_gelu_tanh(g3) * u3;
            }
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
        int tot_blks = M * n_blk32;
        int w_glob = bid * 8 + wid;
        int w_stride = num_ctas * 8;
        for (int b = w_glob; b < tot_blks; b += w_stride) {
            mega_warp_quant_b32(d_gate_tmp[(size_t)b * 32 + wlane], out_q, out_ds, b, wlane);
        }
    } else {
        int hw = tid >> 4;
        int lane = tid & 15;
        for (int blk = bid; blk < n_blk32; blk += num_ctas) {
            int base_row = blk * 32;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int r_loc = half * 16 + hw;
                int row = base_row + r_loc;
                float g0, g1, g2, g3, u0, u1, u2, u3;
                mega_row_dot16<IS_Q4, FIXED_M, true>(X_q, X_ds, Wg_pk, Wg_sc, row, M, K, lane, g0, g1, g2, g3);
                mega_row_dot16<IS_Q4, FIXED_M, true>(X_q, X_ds, Wu_pk, Wu_sc, row, M, K, lane, u0, u1, u2, u3);
                if (lane == 0) {
                    s_vals[0][r_loc] = mega_gelu_tanh(g0) * u0;
                    if (FIXED_M != 1 && M > 1) s_vals[1][r_loc] = mega_gelu_tanh(g1) * u1;
                    if (FIXED_M != 1 && M > 2) s_vals[2][r_loc] = mega_gelu_tanh(g2) * u2;
                    if (FIXED_M != 1 && M > 3) s_vals[3][r_loc] = mega_gelu_tanh(g3) * u3;
                }
            }
            __syncthreads();
            if (wid < M) {
                mega_warp_quant_b32(s_vals[wid][wlane], out_q, out_ds, wid * n_blk32 + blk, wlane);
            }
            __syncthreads();
        }
    }
}

// Persistent High-Parallelism PLE Gate (1 CTA PER ROW -> 256 CTAs active instead of 8!)
// Writes `M * ple_d` floats to `d_gate_tmp` (1-4 KB in L2!), followed by fast warp-quant!
template <bool IS_Q4, int FIXED_M>
__device__ __forceinline__ void mega_ple_gate_mul_quant(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ W_pk,
    const void* __restrict__ W_sc,
    const float* __restrict__ ple_all,
    float* __restrict__ d_gate_tmp,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int M,
    int ple_d,
    int K,
    int num_layers,
    int layer_idx,
    int bid,
    int num_ctas,
    int* bar_cnt,
    int* bar_sense,
    int& local_sense,
    float s_vals[4][32]
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    // 1 CTA per row (256 threads/row -> 8 warps split K!) -> 256 CTAs active simultaneously!
    for (int row = bid; row < ple_d; row += num_ctas) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        mega_row_dot_t<IS_Q4, FIXED_M, false, 256>(X_q, X_ds, W_pk, W_sc, row, M, K, tid, g0, g1, g2, g3);
        if (lane == 0) {
            s_vals[0][wid] = g0;
            if (FIXED_M != 1 && M > 1) s_vals[1][wid] = g1;
            if (FIXED_M != 1 && M > 2) s_vals[2][wid] = g2;
            if (FIXED_M != 1 && M > 3) s_vals[3][wid] = g3;
        }
        __syncthreads();
        if (tid == 0) {
            float v0 = s_vals[0][0] + s_vals[0][1] + s_vals[0][2] + s_vals[0][3] + s_vals[0][4] + s_vals[0][5] + s_vals[0][6] + s_vals[0][7];
            d_gate_tmp[row] = mega_gelu_tanh(v0) * ple_all[((size_t)0 * num_layers + layer_idx) * ple_d + row];
            if (FIXED_M != 1 && M > 1) {
                float v1 = s_vals[1][0] + s_vals[1][1] + s_vals[1][2] + s_vals[1][3] + s_vals[1][4] + s_vals[1][5] + s_vals[1][6] + s_vals[1][7];
                d_gate_tmp[ple_d + row] = mega_gelu_tanh(v1) * ple_all[((size_t)1 * num_layers + layer_idx) * ple_d + row];
            }
            if (FIXED_M != 1 && M > 2) {
                float v2 = s_vals[2][0] + s_vals[2][1] + s_vals[2][2] + s_vals[2][3] + s_vals[2][4] + s_vals[2][5] + s_vals[2][6] + s_vals[2][7];
                d_gate_tmp[2 * ple_d + row] = mega_gelu_tanh(v2) * ple_all[((size_t)2 * num_layers + layer_idx) * ple_d + row];
            }
            if (FIXED_M != 1 && M > 3) {
                float v3 = s_vals[3][0] + s_vals[3][1] + s_vals[3][2] + s_vals[3][3] + s_vals[3][4] + s_vals[3][5] + s_vals[3][6] + s_vals[3][7];
                d_gate_tmp[3 * ple_d + row] = mega_gelu_tanh(v3) * ple_all[((size_t)3 * num_layers + layer_idx) * ple_d + row];
            }
        }
        __syncthreads();
    }
    mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
    int n_blk32 = ple_d >> 5;
    int tot_blks = M * n_blk32;
    int w_glob = bid * 8 + wid;
    if (w_glob < tot_blks) {
        mega_warp_quant_b32(d_gate_tmp[(size_t)w_glob * 32 + lane], out_q, out_ds, w_glob, lane);
    }
}

// Persistent Single-CTA-Per-Row RMSNorm (+ optional F32 write) + Q8_1 Quant!
__device__ __forceinline__ void mega_rms_norm_quant(
    const float* __restrict__ src,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int r,
    int d,
    float eps,
    float* s_red
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = src + (size_t)r * d;
    float ss = 0.0f;
    for (int c = tid; c < d; c += 256) {
        float v = row[c];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];
    int nb = d >> 5;
    int base_blk = r * nb;
    for (int b = wid; b < nb; b += 8) {
        int c = b * 32 + lane;
        float val = row[c] * inv_rms * ((w != (const float*)0) ? w[c] : 1.0f);
        if (out_f32 != (float*)0) out_f32[(size_t)r * d + c] = val;
        mega_warp_quant_b32(val, out_q, out_ds, base_blk + b, lane);
    }
}

// Persistent Fused Post-Norm + Residual Add + Optional Scalar + Next Pre-Norm + Q8_1 Quant!
__device__ __forceinline__ void mega_post_norm_res_next_quant(
    float* __restrict__ hidden,
    const float* __restrict__ proj,
    const float* __restrict__ post_w,
    float layer_scalar,
    const float* __restrict__ next_w,
    float* __restrict__ out_f32,
    signed char* __restrict__ out_q,
    float2* __restrict__ out_ds,
    int r,
    int d,
    float eps,
    float* s_red
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float* hrow = hidden + (size_t)r * d;
    const float* prow = proj + (size_t)r * d;

    // 1. RMS of `proj`
    float ss = 0.0f;
    for (int c = tid; c < d; c += 256) {
        float v = prow[c];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    float inv1 = s_red[0];

    // 2. Update `hidden = (hidden + proj * inv1 * post_w) * layer_scalar` & accumulate next RMS!
    float ss2 = 0.0f;
    for (int c = tid; c < d; c += 256) {
        float hv = (hrow[c] + prow[c] * inv1 * post_w[c]) * layer_scalar;
        hrow[c] = hv;
        ss2 += hv * hv;
    }
    int nb = d >> 5;
    int base_blk = r * nb;
    if (next_w != (const float*)0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss2 += __shfl_down_sync(0xFFFFFFFFu, ss2, off);
        if (lane == 0) s_red[wid] = ss2;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)d + eps);
        }
        __syncthreads();
        float inv2 = s_red[0];
        for (int b = wid; b < nb; b += 8) {
            int c = b * 32 + lane;
            float val = hrow[c] * inv2 * next_w[c];
            if (out_f32 != (float*)0) out_f32[(size_t)r * d + c] = val;
            mega_warp_quant_b32(val, out_q, out_ds, base_blk + b, lane);
        }
    } else {
        // Quantize updated `hidden` directly (for PLE gate!)
        __syncthreads();
        for (int b = wid; b < nb; b += 8) {
            int c = b * 32 + lane;
            mega_warp_quant_b32(hrow[c], out_q, out_ds, base_blk + b, lane);
        }
    }
}

// Persistent `lm_head + in-register local argmax` across all CTAs!
template <bool IS_Q4, int FIXED_M, bool USE_CS>
__device__ __forceinline__ void mega_lm_head_argmax(
    const signed char* __restrict__ X_q,
    const float2* __restrict__ X_ds,
    const void* __restrict__ W_pk,
    const void* __restrict__ W_sc,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int M,
    int N,
    int K,
    int bid,
    int num_ctas,
    float s_v[4][16],
    int s_i[4][16]
) {
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane = tid & 15;
    int stride = num_ctas * 16;

    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    int bi0 = 0x7fffffff, bi1 = 0x7fffffff, bi2 = 0x7fffffff, bi3 = 0x7fffffff;

    for (int row = bid * 16 + hw; row < N; row += stride) {
        float a0, a1, a2, a3;
        mega_row_dot16<IS_Q4, FIXED_M, USE_CS>(X_q, X_ds, W_pk, W_sc, row, M, K, lane, a0, a1, a2, a3);
        if (lane == 0) {
            if (a0 > bv0 || (a0 == bv0 && row < bi0)) { bv0 = a0; bi0 = row; }
            if (FIXED_M != 1 && M > 1 && (a1 > bv1 || (a1 == bv1 && row < bi1))) { bv1 = a1; bi1 = row; }
            if (FIXED_M != 1 && M > 2 && (a2 > bv2 || (a2 == bv2 && row < bi2))) { bv2 = a2; bi2 = row; }
            if (FIXED_M != 1 && M > 3 && (a3 > bv3 || (a3 == bv3 && row < bi3))) { bv3 = a3; bi3 = row; }
        }
    }
    if (lane == 0) {
        s_v[0][hw] = bv0; s_i[0][hw] = bi0;
        if (FIXED_M != 1 && M > 1) { s_v[1][hw] = bv1; s_i[1][hw] = bi1; }
        if (FIXED_M != 1 && M > 2) { s_v[2][hw] = bv2; s_i[2][hw] = bi2; }
        if (FIXED_M != 1 && M > 3) { s_v[3][hw] = bv3; s_i[3][hw] = bi3; }
    }
    __syncthreads();
    if (tid < 16) {
        for (int r = 0; r < M; ++r) {
            float v = s_v[r][tid];
            int idx = s_i[r][tid];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0x0000FFFFu, v, off, 16);
                int oi = __shfl_down_sync(0x0000FFFFu, idx, off, 16);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                part_vals[r * num_ctas + bid] = v;
                part_ids[r * num_ctas + bid] = idx;
            }
        }
    }
}

// Persistent Stage-2 argmax reduction across `num_ctas` entries!
__device__ __forceinline__ void mega_argmax_reduce_final(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    const unsigned int* __restrict__ shortlist_ids,
    int* __restrict__ out_ids,
    int* __restrict__ step_meta,
    int out_offset,
    int r,
    int num_ctas,
    float* s_red,
    int* s_ired
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float bv = -1e30f;
    int bi = 0x7fffffff;
    for (int i = tid; i < num_ctas; i += 256) {
        float v = part_vals[r * num_ctas + i];
        int idx = part_ids[r * num_ctas + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_red[wid] = bv; s_ired[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -1e30f;
        int idx = (lane < 8) ? s_ired[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_ids[out_offset + r] = (shortlist_ids != (const unsigned int*)0) ? (int)shortlist_ids[idx] : idx;
            if (r == 0 && step_meta != (int*)0) {
                step_meta[0] += 1;
                step_meta[1] += 1;
            }
        }
    }
}

template <bool IS_Q4, int FIXED_M>
__device__ void quartz_decode_megakernel_impl(const MegaDecodeArgs args) {
    int bid = blockIdx.x;
    int num_ctas = gridDim.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int* bar_cnt = (int*)args.d_bar_cnt;
    int* bar_sense = (int*)args.d_bar_sense;
    int local_sense;
    {
        int cur;
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(bar_sense) : "memory");
        local_sense = cur;
    }

    __shared__ float s_red[16];
    __shared__ int s_ired[16];
    __shared__ float s_vals[4][32];
    __shared__ float s_v16[4][16];
    __shared__ int s_i16[4][16];
    __shared__ float s_q[512];
    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][64];

    const int M = (FIXED_M == 1) ? 1 : args.n_step;
    const int d = args.d;
    const int ple_d = args.ple_d;
    const int num_layers = args.num_layers;
    const int n_heads = args.n_heads;
    const float eps = args.eps;

    int* step_tok_ids = (int*)args.d_step_tok_ids;
    int* step_meta = (int*)args.d_step_meta;
    float* d_hidden = (float*)args.d_hidden;
    float* d_normed = (float*)args.d_normed;
    float* d_proj_tmp = (float*)args.d_proj_tmp;
    float* d_q_raw = (float*)args.d_q_raw;
    float* d_k_raw = (float*)args.d_k_raw;
    float* d_v_raw = (float*)args.d_v_raw;
    float* d_gate = (float*)args.d_gate;
    signed char* d_x_q = (signed char*)args.d_x_q;
    float2* d_x_ds = (float2*)args.d_x_ds;
    signed char* d_x_q2 = (signed char*)args.d_x_q2;
    float2* d_x_ds2 = (float2*)args.d_x_ds2;
    float* part_vals = (float*)args.d_part_vals;
    int* part_ids = (int*)args.d_part_ids;

    // =========================================================================
    // PHASE 0: Optional MTP K-Step Shortlist Draft Chain (100% Inside Megakernel!)
    // =========================================================================
    if (FIXED_M != 1 && args.mtp_k > 0) {
        const MegaMtpHeadDesc* mtp_heads = (const MegaMtpHeadDesc*)args.mtp_heads;
        float* d_mtp_h = (float*)args.d_mtp_h;
        float* d_mtp_z = (float*)args.d_mtp_z;
        float* d_mtp_mlp = (float*)args.d_mtp_mlp;
        const signed char* emb_i8 = (const signed char*)args.emb_i8;
        const float* emb_sc = (const float*)args.emb_sc;

        if (bid == 0) {
            int prev_h_idx = step_meta[2];
            const float* src_h = d_normed + (size_t)prev_h_idx * d;
            for (int c = tid; c < d; c += 256) d_mtp_h[c] = src_h[c];
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        for (int k = 0; k < args.mtp_k; ++k) {
            MegaMtpHeadDesc hd = mtp_heads[k];
            // 0a. Cat [RMSNorm(h_prev) ; RMSNorm(embed[tok_k])] -> Q8_1
            if (bid == 0) {
                int tok_id = step_tok_ids[k];
                const signed char* erow = emb_i8 + (size_t)tok_id * d;
                float esc = emb_sc[tok_id] * args.embed_scale;
                const float* h_nw = (const float*)hd.h_nw;
                const float* e_nw = (const float*)hd.e_nw;
                float ssh = 0.0f, sse = 0.0f;
                for (int c = tid; c < d; c += 256) {
                    float hv = d_mtp_h[c];
                    float ev = (float)erow[c] * esc;
                    ssh += hv * hv;
                    sse += ev * ev;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssh += __shfl_down_sync(0xFFFFFFFFu, ssh, off);
                    sse += __shfl_down_sync(0xFFFFFFFFu, sse, off);
                }
                if (lane == 0) { s_red[wid] = ssh; s_red[8 + wid] = sse; }
                __syncthreads();
                if (wid == 0) {
                    float th = (lane < 8) ? s_red[lane] : 0.0f;
                    float te = (lane < 8) ? s_red[8 + lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        th += __shfl_down_sync(0xFFFFFFFFu, th, off);
                        te += __shfl_down_sync(0xFFFFFFFFu, te, off);
                    }
                    if (lane == 0) {
                        s_red[0] = rsqrtf(th / (float)d + eps);
                        s_red[1] = rsqrtf(te / (float)d + eps);
                    }
                }
                __syncthreads();
                float inv_h = s_red[0], inv_e = s_red[1];
                int nb_d = d >> 5;
                for (int b = wid; b < nb_d; b += 8) {
                    int c = b * 32 + lane;
                    float vh = d_mtp_h[c] * inv_h * h_nw[c];
                    float ve = ((float)erow[c] * esc) * inv_e * e_nw[c];
                    mega_warp_quant_b32(vh, d_x_q, d_x_ds, b, lane);
                    mega_warp_quant_b32(ve, d_x_q, d_x_ds, nb_d + b, lane);
                }
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0b. fusion_proj [d, 2*d]
            mega_gemv<IS_Q4, 1, false>(d_x_q, d_x_ds, (const void*)hd.f_pk, (const void*)hd.f_sc, d_mtp_z, 1, d, 2 * d, bid, num_ctas, s_vals);
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0c. mlp_norm -> Q8_1
            if (bid == 0) {
                mega_rms_norm_quant(d_mtp_z, (const float*)hd.mlp_nw, (float*)0, d_x_q, d_x_ds, 0, d, eps, s_red);
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0d. dual_geglu_quant -> (d_x_q2, d_x_ds2)
            mega_dual_geglu_quant<IS_Q4, 1>(
                d_x_q, d_x_ds, (const void*)hd.g_pk, (const void*)hd.g_sc,
                (const void*)hd.u_pk, (const void*)hd.u_sc, d_gate,
                d_x_q2, d_x_ds2, 1, hd.mlp_inter, d, bid, num_ctas, bar_cnt, bar_sense, local_sense, s_vals
            );
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0e. down_proj -> d_mtp_mlp
            mega_gemv<IS_Q4, 1, false>(d_x_q2, d_x_ds2, (const void*)hd.d_pk, (const void*)hd.d_sc, d_mtp_mlp, 1, d, hd.mlp_inter, bid, num_ctas, s_vals);
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0f. z += mlp; final_norm -> (d_mtp_h, Q8_1)
            if (bid == 0) {
                for (int c = tid; c < d; c += 256) d_mtp_z[c] += d_mtp_mlp[c];
                __syncthreads();
                mega_rms_norm_quant(d_mtp_z, (const float*)hd.fin_nw, d_mtp_h, d_x_q, d_x_ds, 0, d, eps, s_red);
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 0g. L2-Resident Shortlist (or full) lm_head + argmax -> step_tok_ids[k + 1]
            if (args.shortlist_v > 0 && args.lm_short_pk != 0) {
                mega_lm_head_argmax<IS_Q4, 1, false>(
                    d_x_q, d_x_ds, (const void*)args.lm_short_pk, (const void*)args.lm_short_sc,
                    part_vals, part_ids, 1, args.shortlist_v, d, bid, num_ctas, s_v16, s_i16
                );
                mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
                if (bid == 0) {
                    mega_argmax_reduce_final(
                        part_vals, part_ids, (const unsigned int*)args.shortlist_ids,
                        step_tok_ids, (int*)0, k + 1, 0, num_ctas, s_red, s_ired
                    );
                }
            } else {
                mega_lm_head_argmax<IS_Q4, 1, true>(
                    d_x_q, d_x_ds, (const void*)args.lm_pk, (const void*)args.lm_sc,
                    part_vals, part_ids, 1, args.vocab, d, bid, num_ctas, s_v16, s_i16
                );
                mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
                if (bid == 0) {
                    mega_argmax_reduce_final(
                        part_vals, part_ids, (const unsigned int*)0,
                        step_tok_ids, (int*)0, k + 1, 0, num_ctas, s_red, s_ired
                    );
                }
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
        }
    }

    // =========================================================================
    // PHASE 1: Gather Embeddings + PLE Init + Layer-0 Input Norm (All CTAs!)
    // =========================================================================
    {
        const signed char* emb_i8 = (const signed char*)args.emb_i8;
        const float* emb_sc = (const float*)args.emb_sc;
        int total_emb = M * d;
        for (int idx = bid * 256 + tid; idx < total_emb; idx += num_ctas * 256) {
            int r = idx / d;
            int c = idx - r * d;
            int tok = step_tok_ids[r];
            d_hidden[idx] = (float)emb_i8[(size_t)tok * d + c] * (emb_sc[tok] * args.embed_scale);
        }
        if (ple_d > 0) {
            const signed char* ple_i8 = (const signed char*)args.ple_i8;
            const float* ple_sc = (const float*)args.ple_sc;
            float* d_tok_ple = (float*)args.d_tok_ple;
            int ple_tot = num_layers * ple_d;
            int total_ple = M * ple_tot;
            for (int idx = bid * 256 + tid; idx < total_ple; idx += num_ctas * 256) {
                int r = idx / ple_tot;
                int c = idx - r * ple_tot;
                int tok = step_tok_ids[r];
                d_tok_ple[idx] = (float)ple_i8[(size_t)tok * ple_tot + c] * (ple_sc[tok] * args.ple_embed_scale);
            }
        }
    }
    mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

    // 1b. per_layer_model_projection [ple_tot, d]: supports FP16 (ple_proj_sc == 0) OR Q4_0/INT8!
    if (ple_d > 0) {
        int ple_tot = num_layers * ple_d;
        float* d_proj_ple = (float*)args.d_proj_ple;
        if (args.ple_proj_sc == 0) {
            const unsigned short* wp = (const unsigned short*)args.ple_proj_pk;
            int hw = tid >> 4;
            int lane16 = tid & 15;
            int stride = num_ctas * 16;
            int n8 = d >> 3;
            for (int row = bid * 16 + hw; row < ple_tot; row += stride) {
                const uint4* wv = (const uint4*)(wp + (size_t)row * d);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = lane16; b < n8; b += 16) {
                    uint4 pk = qtz_ld_cs_u4(&wv[b]);
                    float w0 = qtz_f16_bits_to_f32((unsigned short)(pk.x & 0xFFFFu));
                    float w1 = qtz_f16_bits_to_f32((unsigned short)(pk.x >> 16));
                    float w2 = qtz_f16_bits_to_f32((unsigned short)(pk.y & 0xFFFFu));
                    float w3 = qtz_f16_bits_to_f32((unsigned short)(pk.y >> 16));
                    float w4 = qtz_f16_bits_to_f32((unsigned short)(pk.z & 0xFFFFu));
                    float w5 = qtz_f16_bits_to_f32((unsigned short)(pk.z >> 16));
                    float w6 = qtz_f16_bits_to_f32((unsigned short)(pk.w & 0xFFFFu));
                    float w7 = qtz_f16_bits_to_f32((unsigned short)(pk.w >> 16));
                    int off = b * 8;
                    {
                        float4 x0 = *((const float4*)(d_hidden + off));
                        float4 x1 = *((const float4*)(d_hidden + off + 4));
                        a0 = fmaf(x0.x, w0, a0); a0 = fmaf(x0.y, w1, a0); a0 = fmaf(x0.z, w2, a0); a0 = fmaf(x0.w, w3, a0);
                        a0 = fmaf(x1.x, w4, a0); a0 = fmaf(x1.y, w5, a0); a0 = fmaf(x1.z, w6, a0); a0 = fmaf(x1.w, w7, a0);
                    }
                    if (FIXED_M != 1 && M > 1) {
                        float4 x0 = *((const float4*)(d_hidden + d + off));
                        float4 x1 = *((const float4*)(d_hidden + d + off + 4));
                        a1 = fmaf(x0.x, w0, a1); a1 = fmaf(x0.y, w1, a1); a1 = fmaf(x0.z, w2, a1); a1 = fmaf(x0.w, w3, a1);
                        a1 = fmaf(x1.x, w4, a1); a1 = fmaf(x1.y, w5, a1); a1 = fmaf(x1.z, w6, a1); a1 = fmaf(x1.w, w7, a1);
                    }
                    if (FIXED_M != 1 && M > 2) {
                        float4 x0 = *((const float4*)(d_hidden + 2 * d + off));
                        float4 x1 = *((const float4*)(d_hidden + 2 * d + off + 4));
                        a2 = fmaf(x0.x, w0, a2); a2 = fmaf(x0.y, w1, a2); a2 = fmaf(x0.z, w2, a2); a2 = fmaf(x0.w, w3, a2);
                        a2 = fmaf(x1.x, w4, a2); a2 = fmaf(x1.y, w5, a2); a2 = fmaf(x1.z, w6, a2); a2 = fmaf(x1.w, w7, a2);
                    }
                    if (FIXED_M != 1 && M > 3) {
                        float4 x0 = *((const float4*)(d_hidden + 3 * d + off));
                        float4 x1 = *((const float4*)(d_hidden + 3 * d + off + 4));
                        a3 = fmaf(x0.x, w0, a3); a3 = fmaf(x0.y, w1, a3); a3 = fmaf(x0.z, w2, a3); a3 = fmaf(x0.w, w3, a3);
                        a3 = fmaf(x1.x, w4, a3); a3 = fmaf(x1.y, w5, a3); a3 = fmaf(x1.z, w6, a3); a3 = fmaf(x1.w, w7, a3);
                    }
                }
                unsigned hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    a0 += __shfl_down_sync(hw_mask, a0, off, 16);
                    if (FIXED_M != 1 && M > 1) a1 += __shfl_down_sync(hw_mask, a1, off, 16);
                    if (FIXED_M != 1 && M > 2) a2 += __shfl_down_sync(hw_mask, a2, off, 16);
                    if (FIXED_M != 1 && M > 3) a3 += __shfl_down_sync(hw_mask, a3, off, 16);
                }
                if (lane16 == 0) {
                    d_proj_ple[row] = a0;
                    if (FIXED_M != 1 && M > 1) d_proj_ple[ple_tot + row] = a1;
                    if (FIXED_M != 1 && M > 2) d_proj_ple[2 * ple_tot + row] = a2;
                    if (FIXED_M != 1 && M > 3) d_proj_ple[3 * ple_tot + row] = a3;
                }
            }
        } else {
            if (bid < M) {
                int nb = d >> 5;
                int base_blk = bid * nb;
                const float* row = d_hidden + (size_t)bid * d;
                for (int b = wid; b < nb; b += 8) {
                    mega_warp_quant_b32(row[b * 32 + lane], d_x_q, d_x_ds, base_blk + b, lane);
                }
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
            mega_gemv<IS_Q4, FIXED_M, true>(
                d_x_q, d_x_ds, (const void*)args.ple_proj_pk, (const void*)args.ple_proj_sc,
                d_proj_ple, M, ple_tot, d, bid, num_ctas, s_vals
            );
        }
    }
    mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

    // 1c. PLE init scale+norm+combine AND layer-0 input_layernorm + Q8_1 in ONE barrier!
    const MegaLayerDesc* layers = (const MegaLayerDesc*)args.layers;
    if (ple_d > 0) {
        int n_ple_rows = M * num_layers;
        const float* d_proj_ple = (const float*)args.d_proj_ple;
        const float* d_tok_ple = (const float*)args.d_tok_ple;
        const float* ple_nw = (const float*)args.ple_nw;
        float* d_ple_out = (float*)args.d_ple_out;
        const float inv_s2 = 0.7071067811865476f;
        for (int r = bid; r < n_ple_rows; r += num_ctas) {
            const float* src = d_proj_ple + (size_t)r * ple_d;
            const float* tok = d_tok_ple + (size_t)r * ple_d;
            float* dst = d_ple_out + (size_t)r * ple_d;
            float ss = 0.0f;
            for (int c = tid; c < ple_d; c += 256) {
                float v = src[c] * args.model_proj_scale;
                ss += v * v;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            if (lane == 0) s_red[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
                if (lane == 0) s_red[0] = rsqrtf(tot / (float)ple_d + eps);
            }
            __syncthreads();
            float inv = s_red[0];
            for (int c = tid; c < ple_d; c += 256) {
                float normed = (src[c] * args.model_proj_scale) * inv * ple_nw[c];
                dst[c] = (normed + tok[c]) * inv_s2;
            }
            __syncthreads();
        }
    }
    if (bid < M) {
        mega_rms_norm_quant(d_hidden, (const float*)layers[0].in_ln, (float*)0, d_x_q, d_x_ds, bid, d, eps, s_red);
    }
    mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

    // =========================================================================
    // PHASE 2: ALL 35 or 42 Transformer Layers Inside ONE Persistent Kernel!
    // =========================================================================
    const int pos_offset = step_meta[0];
    const float* ple_out_ro = (const float*)args.d_ple_out;

    for (int li = 0; li < num_layers; ++li) {
        MegaLayerDesc ly = layers[li];
        int hd = ly.head_dim;
        int nq = n_heads * hd;
        int nk = ly.kv_heads * hd;
        int eff_kvh = ly.eff_kvh;
        int kv_groups = n_heads / eff_kvh;
        const float* cos_all = ly.is_sliding ? (const float*)args.cos_sl_all : (const float*)args.cos_fu_all;
        const float* sin_all = ly.is_sliding ? (const float*)args.sin_sl_all : (const float*)args.sin_fu_all;
        float* k_cache = (float*)ly.k_cache;
        float* v_cache = (float*)ly.v_cache;

        // 2.1 QKV (or Q-only if KV-reused)
        if (!ly.is_reused) {
            mega_qkv<IS_Q4, FIXED_M>(d_x_q, d_x_ds, ly, d_q_raw, d_k_raw, d_v_raw, M, nq, nk, d, bid, num_ctas);
        } else {
            mega_gemv<IS_Q4, FIXED_M, false>(d_x_q, d_x_ds, (const void*)ly.q_pk, (const void*)ly.q_sc, d_q_raw, M, nq, d, bid, num_ctas, s_vals);
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.2a Unique layer K/V norm + K-RoPE + KV-cache write (exact same code path for M=1 and M=2..4!)
        if (!ly.is_reused) {
            int n_kv_jobs = M * ly.kv_heads;
            if (bid < n_kv_jobs) {
                int t = bid / ly.kv_heads;
                int h = bid - t * ly.kv_heads;
                int abs_pos = pos_offset + t;
                const float* kr = d_k_raw + ((size_t)t * ly.kv_heads + h) * hd;
                const float* vr = d_v_raw + ((size_t)t * ly.kv_heads + h) * hd;
                const float* knw = (const float*)ly.k_nw;
                const float* cr = cos_all + (size_t)abs_pos * hd;
                const float* sr = sin_all + (size_t)abs_pos * hd;
                float* kdst = k_cache + ((size_t)abs_pos * ly.kv_heads + h) * hd;
                float* vdst = v_cache + ((size_t)abs_pos * ly.kv_heads + h) * hd;
                int half_hd = hd >> 1;

                // K-norm + RoPE + V-norm
                float ssk = 0.0f, ssv = 0.0f;
                for (int c = tid; c < hd; c += 256) {
                    float kv = kr[c]; float vv = vr[c];
                    ssk += kv * kv; ssv += vv * vv;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssk += __shfl_down_sync(0xFFFFFFFFu, ssk, off);
                    ssv += __shfl_down_sync(0xFFFFFFFFu, ssv, off);
                }
                if (lane == 0) { s_red[wid] = ssk; s_red[8 + wid] = ssv; }
                __syncthreads();
                if (wid == 0) {
                    float tk = (lane < 8) ? s_red[lane] : 0.0f;
                    float tv = (lane < 8) ? s_red[8 + lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        tk += __shfl_down_sync(0xFFFFFFFFu, tk, off);
                        tv += __shfl_down_sync(0xFFFFFFFFu, tv, off);
                    }
                    if (lane == 0) {
                        s_red[0] = rsqrtf(tk / (float)hd + eps);
                        s_red[1] = rsqrtf(tv / (float)hd + eps);
                    }
                }
                __syncthreads();
                float inv_k = s_red[0], inv_v = s_red[1];
                for (int c = tid; c < half_hd; c += 256) {
                    float x1 = kr[c] * inv_k * knw[c];
                    float x2 = kr[c + half_hd] * inv_k * knw[c + half_hd];
                    float c1 = cr[c], s1 = sr[c], c2 = cr[c + half_hd], s2 = sr[c + half_hd];
                    kdst[c] = x1 * c1 - x2 * s1;
                    kdst[c + half_hd] = x2 * c2 + x1 * s2;
                }
                for (int c = tid; c < hd; c += 256) {
                    vdst[c] = vr[c] * inv_v;
                }
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
        }

        // 2.2b Q-norm + Q-RoPE + 8-Warp `float4` Flash-Decoding + Q8_1 Quant -> (d_x_q, d_x_ds)!
        int n_q_jobs = M * n_heads;
        if (bid < n_q_jobs) {
            int local_qi = bid / n_heads;
            int h = bid - local_qi * n_heads;
            int kvh = h / kv_groups;
            int global_qi = pos_offset + local_qi;
            int k_start = (ly.is_sliding && global_qi >= args.sliding_window) ? (global_qi + 1 - args.sliding_window) : 0;
            const float* qr = d_q_raw + ((size_t)local_qi * n_heads + h) * hd;
            const float* qnw = (const float*)ly.q_nw;
            const float* cr = cos_all + (size_t)global_qi * hd;
            const float* sr = sin_all + (size_t)global_qi * hd;
            int half_hd = hd >> 1;

            float ssq = 0.0f;
            for (int c = tid; c < hd; c += 256) { float v = qr[c]; ssq += v * v; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
            if (lane == 0) s_red[wid] = ssq;
            __syncthreads();
            if (wid == 0) {
                float tq = (lane < 8) ? s_red[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) tq += __shfl_down_sync(0xFFFFFFFFu, tq, off);
                if (lane == 0) s_red[0] = rsqrtf(tq / (float)hd + eps);
            }
            __syncthreads();
            float inv_q = s_red[0];
            for (int c = tid; c < half_hd; c += 256) {
                float x1 = qr[c] * inv_q * qnw[c];
                float x2 = qr[c + half_hd] * inv_q * qnw[c + half_hd];
                float c1 = cr[c], s1 = sr[c], c2 = cr[c + half_hd], s2 = sr[c + half_hd];
                s_q[c] = x1 * c1 - x2 * s1;
                s_q[c + half_hd] = x2 * c2 + x1 * s2;
            }
            __syncthreads();

            // 8-Warp Flash-Decoding (0 __syncthreads() in KV loop, exact float4 loads!)
            int hd4 = hd >> 2;
            float4 qv[4];
            float4 ov[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int idx4 = lane + u * 32;
                qv[u] = (idx4 < hd4) ? ((const float4*)s_q)[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ov[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            float m_w = -1e30f;
            float l_w = 0.0f;
            int n_u = (hd4 + 31) >> 5; // 2 for hd=256, 4 for hd=512
            for (int ki = k_start + wid; ki <= global_qi; ki += 8) {
                const float4* kv4 = (const float4*)(k_cache + ((size_t)ki * eff_kvh + kvh) * hd);
                const float4* vv4 = (const float4*)(v_cache + ((size_t)ki * eff_kvh + kvh) * hd);
                float dot = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < n_u) {
                        float4 k4 = kv4[lane + u * 32];
                        dot = fmaf(qv[u].x, k4.x, dot);
                        dot = fmaf(qv[u].y, k4.y, dot);
                        dot = fmaf(qv[u].z, k4.z, dot);
                        dot = fmaf(qv[u].w, k4.w, dot);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                float m_new = fmaxf(m_w, dot);
                float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
                float beta = __expf(dot - m_new);
                l_w = l_w * alpha + beta;
                m_w = m_new;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < n_u) {
                        float4 v4 = vv4[lane + u * 32];
                        ov[u].x = fmaf(beta, v4.x, ov[u].x * alpha);
                        ov[u].y = fmaf(beta, v4.y, ov[u].y * alpha);
                        ov[u].z = fmaf(beta, v4.z, ov[u].z * alpha);
                        ov[u].w = fmaf(beta, v4.w, ov[u].w * alpha);
                    }
                }
            }
            if (lane == 0) { s_wm[wid] = m_w; s_wl[wid] = l_w; }
            __syncthreads();
            float m_glob = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m_glob = fmaxf(m_glob, s_wm[w]);
            float l_glob = 0.0f;
            float w_scale[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float sc = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - m_glob) : 0.0f;
                w_scale[w] = sc;
                l_glob += s_wl[w] * sc;
            }
            float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            float my_sc = w_scale[wid] * inv_l;

            // Reduce 8 warps across `hd` channels and quantize directly into Q8_1 `(d_x_q, d_x_ds)`!
            int head_base_blk = (local_qi * n_heads + h) * (hd >> 5);
            for (int u = 0; u < n_u; ++u) {
                // Each u covers 128 floats = 4 block32s! Reduce in 2 chunks of 64 floats via s_wo[8][64]
                for (int sub = 0; sub < 2; ++sub) {
                    int base_c = u * 128 + sub * 64;
                    // Write 2 floats per lane into s_wo[wid][64]
                    if (sub == 0) {
                        if (lane < 16) {
                            s_wo[wid][lane * 4 + 0] = ov[u].x * my_sc;
                            s_wo[wid][lane * 4 + 1] = ov[u].y * my_sc;
                            s_wo[wid][lane * 4 + 2] = ov[u].z * my_sc;
                            s_wo[wid][lane * 4 + 3] = ov[u].w * my_sc;
                        }
                    } else {
                        if (lane >= 16) {
                            int j = lane - 16;
                            s_wo[wid][j * 4 + 0] = ov[u].x * my_sc;
                            s_wo[wid][j * 4 + 1] = ov[u].y * my_sc;
                            s_wo[wid][j * 4 + 2] = ov[u].z * my_sc;
                            s_wo[wid][j * 4 + 3] = ov[u].w * my_sc;
                        }
                    }
                    __syncthreads();
                    if (wid < 2) {
                        int c_loc = wid * 32 + lane;
                        float val = s_wo[0][c_loc] + s_wo[1][c_loc] + s_wo[2][c_loc] + s_wo[3][c_loc]
                                  + s_wo[4][c_loc] + s_wo[5][c_loc] + s_wo[6][c_loc] + s_wo[7][c_loc];
                        mega_warp_quant_b32(val, d_x_q, d_x_ds, head_base_blk + (base_c >> 5) + wid, lane);
                    }
                    __syncthreads();
                }
            }
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.3 o_proj [d, n_heads * hd]
        mega_gemv<IS_Q4, FIXED_M, false>(d_x_q, d_x_ds, (const void*)ly.o_pk, (const void*)ly.o_sc, d_proj_tmp, M, d, nq, bid, num_ctas, s_vals);
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.4 post_attn_norm + res + pre_ff_norm + Q8_1
        if (bid < M) {
            mega_post_norm_res_next_quant(
                d_hidden, d_proj_tmp, (const float*)ly.pa_ln, 1.0f,
                (const float*)ly.pf_ln, (float*)0, d_x_q, d_x_ds, bid, d, eps, s_red
            );
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.5 dual_geglu + Q8_1 -> (d_x_q2, d_x_ds2)
        mega_dual_geglu_quant<IS_Q4, FIXED_M>(
            d_x_q, d_x_ds, (const void*)ly.g_pk, (const void*)ly.g_sc,
            (const void*)ly.u_pk, (const void*)ly.u_sc, d_gate,
            d_x_q2, d_x_ds2, M, ly.mlp_inter, d, bid, num_ctas, bar_cnt, bar_sense, local_sense, s_vals
        );
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.6 down_proj [d, mlp_inter]
        mega_gemv<IS_Q4, FIXED_M, true>(d_x_q2, d_x_ds2, (const void*)ly.d_pk, (const void*)ly.d_sc, d_proj_tmp, M, d, ly.mlp_inter, bid, num_ctas, s_vals);
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

        // 2.7/2.8/2.9/2.10 PLE + Layer Scalar + Next Input Norm (or Final Norm)!
        const float* next_ln = (li + 1 < num_layers) ? (const float*)layers[li + 1].in_ln : (const float*)args.fin_ln;
        float* final_out_f32 = (li + 1 == num_layers && FIXED_M != 1 && args.mtp_k > 0) ? d_normed : (float*)0;

        if (ple_d > 0 && ly.pg_pk != 0) {
            // 2.7 post_ff_norm + res + Q8_1(hidden) for ple_gate
            if (bid < M) {
                mega_post_norm_res_next_quant(
                    d_hidden, d_proj_tmp, (const float*)ly.pff_ln, 1.0f,
                    (const float*)0, (float*)0, d_x_q, d_x_ds, bid, d, eps, s_red
                );
            }
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 2.8 ple_gate + gelu*ple + Q8_1 -> (d_x_q2, d_x_ds2)
            mega_ple_gate_mul_quant<IS_Q4, FIXED_M>(
                d_x_q, d_x_ds, (const void*)ly.pg_pk, (const void*)ly.pg_sc,
                ple_out_ro, d_gate, d_x_q2, d_x_ds2, M, ple_d, d, num_layers, li, bid, num_ctas, bar_cnt, bar_sense, local_sense, s_vals
            );
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 2.9 ple_proj [d, ple_d]
            mega_gemv<IS_Q4, FIXED_M, false>(d_x_q2, d_x_ds2, (const void*)ly.pp_pk, (const void*)ly.pp_sc, d_proj_tmp, M, d, ple_d, bid, num_ctas, s_vals);
            mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

            // 2.10 post_ple_norm + res + layer_scalar + next_in_ln (or fin_ln) + Q8_1!
            if (bid < M) {
                mega_post_norm_res_next_quant(
                    d_hidden, d_proj_tmp, (const float*)ly.pple_ln, ly.layer_scalar,
                    next_ln, final_out_f32, d_x_q, d_x_ds, bid, d, eps, s_red
                );
            }
        } else {
            if (bid < M) {
                mega_post_norm_res_next_quant(
                    d_hidden, d_proj_tmp, (const float*)ly.pff_ln, ly.layer_scalar,
                    next_ln, final_out_f32, d_x_q, d_x_ds, bid, d, eps, s_red
                );
            }
        }
        mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);
    }

    // =========================================================================
    // PHASE 3: Full 262K `lm_head + in-register local argmax` + Final Reduce!
    // =========================================================================
    mega_lm_head_argmax<IS_Q4, FIXED_M, true>(
        d_x_q, d_x_ds, (const void*)args.lm_pk, (const void*)args.lm_sc,
        part_vals, part_ids, M, args.vocab, d, bid, num_ctas, s_v16, s_i16
    );
    mega_grid_sync(bar_cnt, bar_sense, num_ctas, local_sense);

    if (bid < M) {
        mega_argmax_reduce_final(
            part_vals, part_ids, (const unsigned int*)0,
            (int*)args.d_out_ids,
            (args.auto_inc != 0) ? step_meta : (int*)0,
            0, bid, num_ctas, s_red, s_ired
        );
    }
}

extern "C" {
__global__ __launch_bounds__(256, 2) void quartz_decode_megakernel_q4_0_m1(const MegaDecodeArgs args) {
    quartz_decode_megakernel_impl<true, 1>(args);
}
__global__ __launch_bounds__(256, 2) void quartz_decode_megakernel_q4_0_m1to4(const MegaDecodeArgs args) {
    quartz_decode_megakernel_impl<true, 0>(args);
}
__global__ __launch_bounds__(256, 2) void quartz_decode_megakernel_q8_m1(const MegaDecodeArgs args) {
    quartz_decode_megakernel_impl<false, 1>(args);
}
__global__ __launch_bounds__(256, 2) void quartz_decode_megakernel_q8_m1to4(const MegaDecodeArgs args) {
    quartz_decode_megakernel_impl<false, 0>(args);
}
}
"#;
