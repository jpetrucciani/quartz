//! Hyper-Optimized VRAM-Resident CUDA Decode Session (`CudaDecodeSession`) for blazing-fast
//! System-2 `/v1/chat/completions` & `/v1/escalate` with Lossless MTP Speculative Decoding!
//!
//! Architecture (RTX 5090 / Blackwell GDDR7 Roofline-Tuned, 10 kernels/layer Mega-Fused):
//!   1. Zero-allocation pre-resolved GPU weight pointers (`Vec<ResolvedLayer>` + `Vec<ResolvedMtpHead>`)
//!   2. GPU-resident INT8 `embed_tokens` & `embed_tokens_per_layer` gather (0 CPU roundtrips!)
//!   3. Half-warp/quarter-warp `__dp4a` (`dp4a.s32.s32`) `Q4_0` (split-nibble) & `INT8` GEMV with `Q8_1`
//!   4. Mega-Fused kernels (10 launches/layer down from 28!):
//!        - `gemv_dp4a_qkv` (Q + K + V in 1 launch)
//!        - `causal_gqa_fused_qkv_norm_rope_quant` (Q/K/V norm + RoPE + KV write + GQA + Q8_1 in 1 launch!)
//!        - `post_norm_res_pre_norm_quant_q8_1` (post-norm + residual + pre-norm + Q8_1 in 1 launch!)
//!        - `gemv_dp4a_dual_geglu_quant` (gate + up + GeGLU + Q8_1 in 1 launch — 0 `d_gate` traffic!)
//!        - `ple_gate_dp4a_mul_quant` (PLE gate + GeLU*ple + Q8_1 in 1 launch — 0 `d_ple_gate` traffic!)
//!        - `post_ple_res_scale_next_norm_quant` (post-PLE + res + scalar + NEXT input-norm + Q8_1 in 1 launch!)
//!        - 2-stage 256-CTA parallel argmax with GPU auto-increment of `step_meta` (0 H2D per baseline token!)
//!   5. Full-step **CUDA Graph capture, `cuGraphUpload`, & replay** + **Pinned Host Memory** for
//!      BOTH `seq_q = 1` autoregressive decode AND full `MTP Draft (K) + Verify (1+K)`!

use crate::cuda_decoder::{TempGpuAllocs, cached_norm_w, linear_device};
use crate::lora::LoraAdapter;
use crate::mtp::verify_speculative_greedy_ids;
use crate::ops::build_rope_1d;
use anyhow::{Result, ensure};
use half::f16;
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::cuda::{CudaBackend, CudaSession, dequant_q4_0_to_f16_bits, dequant_q8_to_f16_bits};
use quartz_kernels::cuda_megakernel::{MegaDecodeArgs, MegaLayerDesc, MegaMtpHeadDesc};
use quartz_kv::PagedContext;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub struct CudaChatBenchOut {
    pub token_ids: Vec<u32>,
    pub verify_steps: usize,
    pub mtp_draft_accepted: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
}

#[derive(Clone, Copy)]
enum GpuWeight {
    Q4_0 {
        d_pk: *const c_void,
        d_sc: *const c_void,
        n: usize,
        k: usize,
    },
    Q3_0 {
        d_lo2: *const c_void,
        d_hi1: *const c_void,
        d_sc: *const c_void,
        n: usize,
        k: usize,
    },
    NvFp4 {
        d_fp4: *const c_void,
        d_sc: *const c_void,
        alpha: f32,
        n: usize,
        k: usize,
    },
    Int8 {
        d_q8: *const c_void,
        d_sc: *const c_void,
        n: usize,
        k: usize,
    },
    F16 {
        d_b: *const c_void,
        n: usize,
        k: usize,
    },
}

impl GpuWeight {
    #[inline]
    fn out_dim(&self) -> usize {
        match *self {
            GpuWeight::Q4_0 { n, .. }
            | GpuWeight::Q3_0 { n, .. }
            | GpuWeight::NvFp4 { n, .. }
            | GpuWeight::Int8 { n, .. }
            | GpuWeight::F16 { n, .. } => n,
        }
    }

    #[inline]
    fn is_graph_ready(&self) -> bool {
        match *self {
            GpuWeight::Q4_0 { k, .. } | GpuWeight::Q3_0 { k, .. } | GpuWeight::Int8 { k, .. } => k % 32 == 0,
            GpuWeight::NvFp4 { n, k, .. } => n % 16 == 0 && k % 64 == 0,
            GpuWeight::F16 { k, .. } => k % 8 == 0,
        }
    }
}

#[derive(Clone, Copy)]
struct GpuEmbedI8 {
    d_i8: *const c_void,
    d_sc: *const c_void,
}

fn resolve_gpu_weight_view(sess: &mut CudaSession<'_>, view: TensorView<'_>, shape: &[usize]) -> Result<GpuWeight> {
    ensure!(shape.len() == 2, "Expected 2D weight, got {:?}", shape);
    let n = shape[0];
    let k = shape[1];
    match view {
        TensorView::Q4_0(raw) if k % 32 == 0 => {
            let (d_pk, d_sc) = sess.cached_q4_0_split(raw, n, k)?;
            Ok(GpuWeight::Q4_0 {
                d_pk: d_pk as *const c_void,
                d_sc: d_sc as *const c_void,
                n,
                k,
            })
        }
        TensorView::Q3_0(raw) if k % 32 == 0 => {
            let (d_lo2, d_hi1, d_sc) = sess.cached_q3_0_split(raw, n, k)?;
            Ok(GpuWeight::Q3_0 {
                d_lo2: d_lo2 as *const c_void,
                d_hi1: d_hi1 as *const c_void,
                d_sc: d_sc as *const c_void,
                n,
                k,
            })
        }
        TensorView::NvFp4(raw) if sess.has_blackwell_nvfp4() && n % 16 == 0 && k % 64 == 0 => {
            let (d_fp4, d_sc, alpha) = sess.cached_nvfp4_split(raw, n, k)?;
            Ok(GpuWeight::NvFp4 {
                d_fp4: d_fp4 as *const c_void,
                d_sc: d_sc as *const c_void,
                alpha,
                n,
                k,
            })
        }
        TensorView::Int8 { data, scales } if k % 32 == 0 => {
            let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
            let d_q8 = sess.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
            let d_sc = sess.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
            Ok(GpuWeight::Int8 {
                d_q8: d_q8 as *const c_void,
                d_sc: d_sc as *const c_void,
                n,
                k,
            })
        }
        TensorView::F16(w) => {
            let d_b = sess.cached_weight_f16((w.as_ptr() as usize, n * k * 2), n, k, Vec::new, Some(w))?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
        TensorView::F32(w) => {
            let d_b = sess.cached_weight_f16(
                (w.as_ptr() as usize, n * k * 4),
                n,
                k,
                || w.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
                None,
            )?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
        TensorView::Int8 { data, scales } => {
            let d_b = sess.cached_weight_f16(
                (data.as_ptr() as usize, n * k),
                n,
                k,
                || dequant_q8_to_f16_bits(n, k, data, scales),
                None,
            )?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
        TensorView::Q4_0(raw) => {
            let d_b = sess.cached_weight_f16(
                (raw.as_ptr() as usize, raw.len()),
                n,
                k,
                || dequant_q4_0_to_f16_bits(n, k, raw),
                None,
            )?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
        TensorView::Q3_0(raw) => {
            let d_b = sess.cached_weight_f16(
                (raw.as_ptr() as usize, raw.len()),
                n,
                k,
                || quartz_kernels::cuda::dequant_q3_0_to_f16_bits(n, k, raw),
                None,
            )?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
        TensorView::NvFp4(raw) => {
            let d_b = sess.cached_weight_f16(
                (raw.as_ptr() as usize, raw.len()),
                n,
                k,
                || quartz_kernels::cuda::dequant_nvfp4_to_f16_bits(n, k, raw),
                None,
            )?;
            Ok(GpuWeight::F16 {
                d_b: d_b as *const c_void,
                n,
                k,
            })
        }
    }
}

fn resolve_gpu_weight(sess: &mut CudaSession<'_>, model: &MappedModel, name: &str) -> Result<GpuWeight> {
    let (view, shape) = model.tensor_view(name)?;
    resolve_gpu_weight_view(sess, view, shape)
}

fn try_resolve_embed_i8(sess: &mut CudaSession<'_>, model: &MappedModel, name: &str) -> Result<Option<GpuEmbedI8>> {
    let (view, shape) = model.tensor_view(name)?;
    if shape.len() != 2 {
        return Ok(None);
    }
    match view {
        TensorView::Int8 { data, scales } => {
            let b_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
            let d_i8 = sess.cached_raw_bytes((data.as_ptr() as usize, data.len()), b_bytes)?;
            let d_sc = sess.cached_f32((scales.as_ptr() as usize, scales.len() * 4), scales)?;
            Ok(Some(GpuEmbedI8 {
                d_i8: d_i8 as *const c_void,
                d_sc: d_sc as *const c_void,
            }))
        }
        _ => Ok(None),
    }
}

#[inline]
fn dispatch_dp4a_linear(
    sess: &mut CudaSession<'_>,
    w: GpuWeight,
    d_x_f32: Option<*const c_void>,
    d_x_q: *const c_void,
    d_x_ds: *const c_void,
    d_y: *mut c_void,
    m: usize,
) -> Result<()> {
    match w {
        GpuWeight::Q4_0 { d_pk, d_sc, n, k } => sess.gemv_q4_0_dp4a(d_x_q, d_x_ds, d_pk, d_sc, d_y, m, n, k),
        GpuWeight::Q3_0 { d_lo2, d_hi1, d_sc, n, k } => {
            sess.gemv_q3_0_dp4a(d_x_q, d_x_ds, d_lo2, d_hi1, d_sc, d_y, m, n, k)
        }
        GpuWeight::NvFp4 { d_fp4, d_sc, alpha, n, k } => {
            sess.gemv_nvfp4_from_q8(d_x_q, d_x_ds, d_fp4, d_sc, alpha, d_y, m, n, k)
        }
        GpuWeight::Int8 { d_q8, d_sc, n, k } => sess.gemv_q8_dp4a(d_x_q, d_x_ds, d_q8, d_sc, d_y, m, n, k),
        GpuWeight::F16 { d_b, n, k } => {
            let xf = d_x_f32.ok_or_else(|| anyhow::anyhow!("FP16 GEMV requires FP32 input buffer"))?;
            if m <= 4 && k % 8 == 0 {
                sess.gemv_f16_m1to4(xf, d_b, d_y, m, n, k)
            } else if m <= 8 && k % 8 == 0 {
                // Chunk M=5..8 as [0..4] + [4..M] so CUDA Graph never needs cuBLAS!
                sess.gemv_f16_m1to4(xf, d_b, d_y, 4, n, k)?;
                let xf2 = unsafe { (xf as *const f32).add(4 * k) as *const c_void };
                let dy2 = unsafe { (d_y as *mut f32).add(4 * n) as *mut c_void };
                sess.gemv_f16_m1to4(xf2, d_b, dy2, m - 4, n, k)
            } else {
                sess.linear_device_f16tc(m, n, k, xf, d_b, d_y)
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_dp4a_qkv(
    sess: &mut CudaSession<'_>,
    wq: GpuWeight,
    wk: GpuWeight,
    wv: GpuWeight,
    d_x_f32: Option<*const c_void>,
    d_x_q: *const c_void,
    d_x_ds: *const c_void,
    d_yq: *mut c_void,
    d_yk: *mut c_void,
    d_yv: *mut c_void,
    m: usize,
) -> Result<()> {
    if m <= 8 {
        match (wq, wk, wv) {
            (
                GpuWeight::Q4_0 { d_pk: qp, d_sc: qs, n: nq, k },
                GpuWeight::Q4_0 { d_pk: kp, d_sc: ks, n: nk, .. },
                GpuWeight::Q4_0 { d_pk: vp, d_sc: vs, n: nv, .. },
            ) => return sess.gemv_q4_0_dp4a_qkv(d_x_q, d_x_ds, qp, qs, kp, ks, vp, vs, d_yq, d_yk, d_yv, m, nq, nk, nv, k),
            (
                GpuWeight::Int8 { d_q8: qp, d_sc: qs, n: nq, k },
                GpuWeight::Int8 { d_q8: kp, d_sc: ks, n: nk, .. },
                GpuWeight::Int8 { d_q8: vp, d_sc: vs, n: nv, .. },
            ) => return sess.gemv_q8_dp4a_qkv(d_x_q, d_x_ds, qp, qs, kp, ks, vp, vs, d_yq, d_yk, d_yv, m, nq, nk, nv, k),
            (
                GpuWeight::NvFp4 { d_fp4: qp, d_sc: qs, alpha: aq, n: nq, k },
                GpuWeight::NvFp4 { d_fp4: kp, d_sc: ks, alpha: ak, n: nk, .. },
                GpuWeight::NvFp4 { d_fp4: vp, d_sc: vs, alpha: av, n: nv, .. },
            ) => {
                return sess.gemv_nvfp4_qkv_from_q8(
                    d_x_q, d_x_ds, qp, qs, aq, nq, kp, ks, ak, nk, vp, vs, av, nv, d_yq, d_yk, d_yv, m, k,
                );
            }
            _ => {}
        }
    }
    dispatch_dp4a_linear(sess, wq, d_x_f32, d_x_q, d_x_ds, d_yq, m)?;
    dispatch_dp4a_linear(sess, wk, d_x_f32, d_x_q, d_x_ds, d_yk, m)?;
    dispatch_dp4a_linear(sess, wv, d_x_f32, d_x_q, d_x_ds, d_yv, m)
}

/// Mega-Fused `gate_proj + up_proj + GeGLU + Q8_1 Quantize` directly into `(d_out_q, d_out_ds)`!
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_dp4a_dual_geglu_quant(
    sess: &mut CudaSession<'_>,
    wg: GpuWeight,
    wu: GpuWeight,
    d_x_f32: Option<*const c_void>,
    d_x_q: *const c_void,
    d_x_ds: *const c_void,
    d_out_q: *mut c_void,
    d_out_ds: *mut c_void,
    d_gate_fb: *mut c_void,
    d_up_fb: *mut c_void,
    m: usize,
) -> Result<()> {
    match (wg, wu) {
        (
            GpuWeight::Q4_0 { d_pk: gp, d_sc: gs, n, k },
            GpuWeight::Q4_0 { d_pk: up, d_sc: us, .. },
        ) if n % 32 == 0 => {
            sess.gemv_q4_0_dp4a_dual_geglu_quant(d_x_q, d_x_ds, gp, gs, up, us, d_out_q, d_out_ds, m, n, k)
        }
        (
            GpuWeight::Q3_0 { d_lo2: gl, d_hi1: gh, d_sc: gs, n, k },
            GpuWeight::Q3_0 { d_lo2: ul, d_hi1: uh, d_sc: us, .. },
        ) if n % 32 == 0 => {
            sess.gemv_q3_0_dp4a_dual_geglu_quant(d_x_q, d_x_ds, gl, gh, gs, ul, uh, us, d_out_q, d_out_ds, m, n, k)
        }
        (
            GpuWeight::Int8 { d_q8: gp, d_sc: gs, n, k },
            GpuWeight::Int8 { d_q8: up, d_sc: us, .. },
        ) if n % 32 == 0 => {
            sess.gemv_q8_dp4a_dual_geglu_quant(d_x_q, d_x_ds, gp, gs, up, us, d_out_q, d_out_ds, m, n, k)
        }
        _ => {
            let n = wg.out_dim();
            dispatch_dp4a_linear(sess, wg, d_x_f32, d_x_q, d_x_ds, d_gate_fb, m)?;
            dispatch_dp4a_linear(sess, wu, d_x_f32, d_x_q, d_x_ds, d_up_fb, m)?;
            sess.geglu_tanh_inplace(d_gate_fb, d_up_fb, m * n)?;
            sess.quant_f32_to_q8_1(d_gate_fb, d_out_q, d_out_ds, m * n)
        }
    }
}

/// Mega-Fused `per_layer_input_gate + GeLU*ple_all + Q8_1 Quantize` directly into `(d_out_q, d_out_ds)`!
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_ple_gate_mul_quant(
    sess: &mut CudaSession<'_>,
    w: GpuWeight,
    d_x_q: *const c_void,
    d_x_ds: *const c_void,
    d_ple_all: *const c_void,
    d_out_q: *mut c_void,
    d_out_ds: *mut c_void,
    d_pg_fb: *mut c_void,
    m: usize,
    ple_d: usize,
    num_layers: usize,
    layer_idx: usize,
) -> Result<()> {
    if m <= 8 {
        match w {
            GpuWeight::Q4_0 { d_pk, d_sc, n, k } if n == ple_d && ple_d % 32 == 0 => {
                return sess.ple_gate_dp4a_mul_quant_q4_0(d_x_q, d_x_ds, d_pk, d_sc, d_ple_all, d_out_q, d_out_ds, m, ple_d, k, num_layers, layer_idx);
            }
            GpuWeight::Int8 { d_q8, d_sc, n, k } if n == ple_d && ple_d % 32 == 0 => {
                return sess.ple_gate_dp4a_mul_quant_q8(d_x_q, d_x_ds, d_q8, d_sc, d_ple_all, d_out_q, d_out_ds, m, ple_d, k, num_layers, layer_idx);
            }
            _ => {}
        }
    }
    dispatch_dp4a_linear(sess, w, None, d_x_q, d_x_ds, d_pg_fb, m)?;
    sess.ple_gate_mul_quant_q8_1(d_pg_fb, d_ple_all, d_out_q, d_out_ds, m, num_layers, layer_idx, ple_d)
}

#[derive(Clone, Copy)]
struct ResolvedLoraProj {
    d_a: *const c_void,
    d_b: *const c_void,
    n: usize,
    k: usize,
    r: usize,
    scale: f32,
}

fn resolve_lora_proj(
    sess: &mut CudaSession<'_>,
    lora: Option<&LoraAdapter>,
    weight_name: &str,
) -> Result<Option<ResolvedLoraProj>> {
    let Some(ad) = lora else {
        return Ok(None);
    };
    let Some(lp) = ad.get(weight_name) else {
        return Ok(None);
    };
    let d_a = sess.cached_weight_f16(
        (lp.a_f16.as_ptr() as usize, lp.a_f16.len() * 2),
        lp.r,
        lp.k,
        Vec::new,
        Some(&lp.a_f16),
    )?;
    let d_b = sess.cached_weight_f16(
        (lp.b_f16.as_ptr() as usize, lp.b_f16.len() * 2),
        lp.n,
        lp.r,
        Vec::new,
        Some(&lp.b_f16),
    )?;
    Ok(Some(ResolvedLoraProj {
        d_a: d_a as *const c_void,
        d_b: d_b as *const c_void,
        n: lp.n,
        k: lp.k,
        r: lp.r,
        scale: lp.scale,
    }))
}

#[inline]
fn apply_lora_prefill(
    sess: &mut CudaSession<'_>,
    lp_opt: Option<ResolvedLoraProj>,
    d_x_f32: *const c_void,
    d_z_tmp: *mut c_void,
    d_out_f32: *mut c_void,
    seq_q: usize,
) -> Result<()> {
    if let Some(lp) = lp_opt {
        sess.lora_add_from_f32_f16(seq_q, lp.n, lp.k, lp.r, lp.scale, d_x_f32, lp.d_a, lp.d_b, d_z_tmp, d_out_f32)?;
    }
    Ok(())
}

#[inline]
fn apply_lora_decode(
    sess: &mut CudaSession<'_>,
    lp_opt: Option<ResolvedLoraProj>,
    d_x_q: *const c_void,
    d_x_ds: *const c_void,
    d_z_tmp: *mut c_void,
    d_out_f32: *mut c_void,
    n_step: usize,
) -> Result<()> {
    if let Some(lp) = lp_opt {
        sess.lora_add_from_q8_f16(n_step, lp.n, lp.k, lp.r, lp.scale, d_x_q, d_x_ds, lp.d_a, lp.d_b, d_z_tmp, d_out_f32)?;
    }
    Ok(())
}

struct ResolvedLayer {
    is_sliding: bool,
    head_dim: usize,
    kv_heads: usize,
    eff_kvh: usize,
    is_reused: bool,
    dk_buf: *mut c_void,
    dv_buf: *mut c_void,
    in_ln: *const c_void,
    q_proj: GpuWeight,
    q_nw: *const c_void,
    k_proj: Option<GpuWeight>,
    v_proj: Option<GpuWeight>,
    k_nw: *const c_void,
    o_proj: GpuWeight,
    pa_ln: *const c_void,
    pf_ln: *const c_void,
    gate_proj: GpuWeight,
    up_proj: GpuWeight,
    down_proj: GpuWeight,
    mlp_inter: usize,
    pff_ln: *const c_void,
    ple_gate: Option<GpuWeight>,
    ple_proj: Option<GpuWeight>,
    pple_ln: Option<*const c_void>,
    layer_scalar: f32,
    q_lora: Option<ResolvedLoraProj>,
    k_lora: Option<ResolvedLoraProj>,
    v_lora: Option<ResolvedLoraProj>,
    o_lora: Option<ResolvedLoraProj>,
    gate_lora: Option<ResolvedLoraProj>,
    up_lora: Option<ResolvedLoraProj>,
    down_lora: Option<ResolvedLoraProj>,
}

struct ResolvedMtpHead {
    h_nw: *const c_void,
    e_nw: *const c_void,
    fusion_proj: GpuWeight,
    mlp_nw: *const c_void,
    gate_proj: GpuWeight,
    up_proj: GpuWeight,
    down_proj: GpuWeight,
    final_nw: *const c_void,
}

struct ResolvedGpuEagle3 {
    tap_layers: [usize; 3],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    tap_norms: [*const c_void; 3],
    fc_fuse: GpuWeight,
    h_nw: *const c_void,
    e_nw: *const c_void,
    fusion_proj: GpuWeight,
    attn_nw: *const c_void,
    q_proj: GpuWeight,
    k_proj: GpuWeight,
    v_proj: GpuWeight,
    o_proj: GpuWeight,
    q_nw: *const c_void,
    k_nw: *const c_void,
    mlp_nw: *const c_void,
    gate_proj: GpuWeight,
    up_proj: GpuWeight,
    down_proj: GpuWeight,
    final_nw: *const c_void,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CudaSpecMode {
    None,
    Mtp(usize),
    Eagle3Linear(usize),
    Eagle3Tree8,
    /// Lossless Prompt-Lookup / N-Gram Self-Speculative Decoding (zero drafter weights, dual M=1/M=1+K graphs!).
    PromptLookup(usize),
}

/// O(1) Prompt-Lookup + Self-History N-Gram Drafter (< 1 us per step on CPU).
/// Matches 3-grams and 2-grams across `(prompt_ids + generated)` to propose `K` draft tokens
/// for 100% lossless bit-exact verification in a single CUDA Graph step!
struct PromptNgramDrafter {
    history: Vec<u32>,
    tri: HashMap<(u32, u32, u32), usize>,
    bi: HashMap<(u32, u32), usize>,
}

impl PromptNgramDrafter {
    fn from_prompt(prompt_ids: &[u32]) -> Self {
        let mut d = Self {
            history: Vec::with_capacity(prompt_ids.len() + 512),
            tri: HashMap::with_capacity(prompt_ids.len().max(64)),
            bi: HashMap::with_capacity(prompt_ids.len().max(64)),
        };
        for &tok in prompt_ids {
            d.push(tok);
        }
        d
    }

    #[inline]
    fn push(&mut self, tok: u32) {
        let pos = self.history.len();
        // Record continuation index `pos` for the n-gram that immediately preceded `pos`
        if pos >= 2 {
            self.bi.insert((self.history[pos - 2], self.history[pos - 1]), pos);
        }
        if pos >= 3 {
            self.tri
                .insert((self.history[pos - 3], self.history[pos - 2], self.history[pos - 1]), pos);
        }
        self.history.push(tok);
    }

    /// Look up up to `k` draft tokens following `(history tail, cur_tok)`.
    /// Returns `None` if no 3-gram or 2-gram match exists (allowing zero-overhead M=1 fallback!).
    #[inline]
    fn draft(&self, cur_tok: u32, k: usize, out: &mut Vec<u32>) -> bool {
        let n = self.history.len();
        let start_opt = if n >= 2 {
            self.tri
                .get(&(self.history[n - 2], self.history[n - 1], cur_tok))
                .copied()
                .or_else(|| self.bi.get(&(self.history[n - 1], cur_tok)).copied())
        } else if n >= 1 {
            self.bi.get(&(self.history[n - 1], cur_tok)).copied()
        } else {
            None
        };
        let Some(start) = start_opt else {
            return false;
        };
        if start >= n {
            return false;
        }
        out.clear();
        for j in 0..k {
            let idx = start + j;
            out.push(if idx < n { self.history[idx] } else { cur_tok });
        }
        true
    }
}

/// Run a complete System-2 generation (prefill + autoregressive/MTP decode) with a 100%
/// persistent VRAM-resident KV cache, Mega-Fused `__dp4a` kernels, pinned host I/O, and CUDA Graphs!
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cuda_persistent(
    cuda: &CudaBackend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_ids: &[u32],
) -> Result<CudaChatBenchOut> {
    run_chat_cuda_persistent_with_embeds(
        cuda,
        model,
        base_ctx,
        prompt_ids,
        None,
        max_tokens,
        eos_id,
        eot_id,
        use_mtp,
        high_effort,
        shortlist_ids,
    )
}

const PERSISTENT_PLAN_CAP_KV: usize = 4608;
const PERSISTENT_PLAN_CAP_PREFILL: usize = 4096;

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
struct DecodePlanKey {
    cuda_ptr: usize,
    embed_ptr: usize,
    lm_ptr: usize,
    lora_id: u64,
    spec_tag: u8,
    spec_k: u8,
    eos_id: u32,
    eot_id: u32,
    has_shortlist: bool,
    high_effort: bool,
    allow_mega: bool,
}

fn tensor_view_data_ptr(view: TensorView<'_>) -> usize {
    match view {
        TensorView::F32(s) => s.as_ptr() as usize,
        TensorView::F16(s) => s.as_ptr() as usize,
        TensorView::Int8 { data, .. } => data.as_ptr() as usize,
        TensorView::Q4_0(b) => b.as_ptr() as usize,
        TensorView::Q3_0(b) => b.as_ptr() as usize,
        TensorView::NvFp4(b) => b.as_ptr() as usize,
    }
}

struct CachedDecodePlan {
    allocs: TempGpuAllocs,
    d_k_cache: Vec<Option<*mut c_void>>,
    d_v_cache: Vec<Option<*mut c_void>>,
    layers: Vec<ResolvedLayer>,
    d_fin_ln: *const c_void,
    lm_head_w: GpuWeight,
    d_ple_nw: Option<*const c_void>,
    d_cos_sl_all: *mut c_void,
    d_sin_sl_all: *mut c_void,
    d_cos_fu_all: *mut c_void,
    d_sin_fu_all: *mut c_void,
    cos_fu_all: Vec<f32>,
    sin_fu_all: Vec<f32>,
    d_hidden: *mut c_void,
    d_normed: *mut c_void,
    d_proj_tmp: *mut c_void,
    d_q_raw: *mut c_void,
    d_q: *mut c_void,
    d_attn_out: *mut c_void,
    d_k_raw: *mut c_void,
    d_v_raw: *mut c_void,
    d_k_new: *mut c_void,
    d_v_new: *mut c_void,
    d_gate: *mut c_void,
    d_up: *mut c_void,
    d_lora_z: *mut c_void,
    d_x_q: *mut c_void,
    d_x_ds: *mut c_void,
    d_tok_ple: Option<*mut c_void>,
    d_proj_ple: Option<*mut c_void>,
    d_ple_out: Option<*mut c_void>,
    d_ple_gate: Option<*mut c_void>,
    d_logits: *mut c_void,
    d_arg_part_vals: *mut c_void,
    d_arg_part_ids: *mut c_void,
    d_step_meta: *mut c_void,
    d_step_tok_ids: *mut c_void,
    d_verify_ids: *mut c_void,
    d_out_pkt: *mut c_void,
    d_bar_cnt: *mut c_void,
    d_bar_sense: *mut c_void,
    eagle3: Option<ResolvedGpuEagle3>,
    gpu_embed: GpuEmbedI8,
    gpu_ple: Option<GpuEmbedI8>,
    d_e3_cos_all: *mut c_void,
    d_e3_sin_all: *mut c_void,
    d_e3_k_cache: *mut c_void,
    d_e3_v_cache: *mut c_void,
    d_e3_tap0: *mut c_void,
    d_e3_tap1: *mut c_void,
    d_e3_tap2: *mut c_void,
    d_e3_fused: *mut c_void,
    d_e3_k_raw: *mut c_void,
    d_e3_v_raw: *mut c_void,
    decode_stream: *mut c_void,
    graph_exec: *mut c_void,
    graph_exec_m1: *mut c_void,
    pinned_io: *mut i32,
    pipe_events: [*mut c_void; 2],
    use_gpu_verify: bool,
    is_prompt_lookup: bool,
    has_mega: bool,
    is_spec: bool,
    mtp_k: usize,
    n_step: usize,
    sliding_hd: usize,
    full_hd: usize,
    /// Prompt tokens currently resident in `d_k_cache`/`d_v_cache` (for zero-copy VRAM prefix KV reuse!).
    cached_prompt_ids: Vec<u32>,
    /// Saved EAGLE-3 fused tap hidden states `[0..cached_prompt_ids.len(), d]` for exact boundary-edge reuse.
    cached_e3_fused: Vec<f32>,
}

unsafe impl Send for CachedDecodePlan {}

impl CachedDecodePlan {
    fn destroy(self, sess: &mut CudaSession<'_>) {
        for ev in self.pipe_events {
            if !ev.is_null() {
                sess.destroy_event(ev);
            }
        }
        if !self.graph_exec.is_null() {
            sess.destroy_graph_exec(self.graph_exec);
        }
        if !self.graph_exec_m1.is_null() {
            sess.destroy_graph_exec(self.graph_exec_m1);
        }
        if !self.decode_stream.is_null() {
            sess.destroy_stream(self.decode_stream);
        }
        if !self.pinned_io.is_null() {
            sess.free_pinned_i32(self.pinned_io);
        }
        self.allocs.free_all(sess);
    }
}

static DECODE_PLAN_CACHE: OnceLock<Mutex<HashMap<DecodePlanKey, CachedDecodePlan>>> = OnceLock::new();

#[allow(clippy::too_many_arguments)]
fn execute_cached_decode_plan(
    plan: &mut CachedDecodePlan,
    sess: &mut CudaSession<'_>,
    cuda_ptr: usize,
    has_lora: bool,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    prompt_embeds_override: Option<&[f32]>,
    external_prefix_kv: Option<(usize, &[Option<crate::decoder::CachedLayerKv>])>,
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    t0: Instant,
) -> Result<CudaChatBenchOut> {
    let m = &model.manifest;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let vocab = m.vocab_size;
    let embed_scale = (d as f32).sqrt();
    let ple_embed_scale = (ple_d as f32).sqrt();
    let ple_total_dim = num_layers * ple_d;
    let ctx_tokens = base_ctx.map(|c| c.total_tokens).unwrap_or(0);
    let n_step = plan.n_step;
    let max_step_q = n_step.max(1);
    let no_pfx_cache = std::env::var("QUARTZ_NO_PREFIX_CACHE").ok().as_deref() == Some("1");

    // Ensure default stream 0 for prefill & reset megakernel barriers if used
    sess.set_stream(std::ptr::null_mut())?;
    if plan.has_mega {
        sess.copy_h2d_i32(plan.d_bar_cnt, &[0i32])?;
        sess.copy_h2d_i32(plan.d_bar_sense, &[0i32])?;
    }

    // 1. Optional base_ctx KV upload into resident KV buffers, OR zero-copy VRAM / S1->S2 GPU-VRAM prefix KV reuse!
    let mut reused_prefix_len = 0usize;
    let mut reused_from_vram = false;
    let mut reused_from_gpu_prefix = false;
    if let Some(ctx) = base_ctx {
        plan.cached_prompt_ids.clear();
        plan.cached_e3_fused.clear();
        for li in 0..num_layers {
            let (Some(dk), Some(dv)) = (plan.d_k_cache[li], plan.d_v_cache[li]) else {
                continue;
            };
            let hd = m.layer_head_dims[li];
            let kvh = m.layer_kv_heads[li];
            let stride = kvh * hd;
            if m.layer_types[li] == "sliding_attention" {
                if let Some(ring) = ctx.sliding_rings.get(&li) {
                    let vl = ring.valid_len();
                    if vl > 0 {
                        let (pk, pv) = ring.ordered_kv();
                        let start_slot = ctx_tokens.saturating_sub(vl);
                        let dk_dst = unsafe { (dk as *mut f32).add(start_slot * stride) as *mut c_void };
                        let dv_dst = unsafe { (dv as *mut f32).add(start_slot * stride) as *mut c_void };
                        sess.copy_h2d_f32(dk_dst, &pk)?;
                        sess.copy_h2d_f32(dv_dst, &pv)?;
                    }
                }
            } else if let Some(store) = ctx.global_stores.get(&li) {
                let is_perm = m.quartz.is_prope_permuted;
                let mut all_k = vec![0.0f32; ctx_tokens * stride];
                let mut all_v = vec![0.0f32; ctx_tokens * stride];
                for (bid, slab) in store.cold_slabs.iter().enumerate() {
                    let t0_b = ctx.blocks[bid].token_start;
                    let (mut kd, vd) = slab.dequantize_to_f32();
                    for t in 0..slab.num_tokens {
                        let abs_p = t0_b + t;
                        if abs_p >= ctx_tokens {
                            break;
                        }
                        let c_row = &plan.cos_fu_all[abs_p * hd..(abs_p + 1) * hd];
                        let s_row = &plan.sin_fu_all[abs_p * hd..(abs_p + 1) * hd];
                        for h_i in 0..kvh {
                            let off = (t * kvh + h_i) * hd;
                            quartz_kernels::sparse_attn::apply_lazy_prope_25_vec_inplace(
                                &mut kd[off..off + hd],
                                c_row,
                                s_row,
                                hd,
                                m.rope_full_partial_rotary_factor,
                                is_perm,
                            );
                        }
                        all_k[abs_p * stride..(abs_p + 1) * stride]
                            .copy_from_slice(&kd[t * stride..(t + 1) * stride]);
                        all_v[abs_p * stride..(abs_p + 1) * stride]
                            .copy_from_slice(&vd[t * stride..(t + 1) * stride]);
                    }
                }
                if ctx_tokens > 0 {
                    sess.copy_h2d_f32(dk, &all_k)?;
                    sess.copy_h2d_f32(dv, &all_v)?;
                }
            }
        }
    } else if !no_pfx_cache && prompt_embeds_override.is_none() && prompt_ids.len() >= 2 {
        let max_lcp = prompt_ids.len() - 1;
        let vram_lcp = plan
            .cached_prompt_ids
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_lcp);
        let e3_ok_vram = plan.eagle3.is_none() || (vram_lcp == 0 || plan.cached_e3_fused.len() >= vram_lcp * d);
        let eff_vram_lcp = if vram_lcp >= 4 && e3_ok_vram { vram_lcp } else { 0 };
        let gpu_pfx_min = (eff_vram_lcp + 1).max(16);
        let gpu_pfx_lcp = if !has_lora {
            crate::cuda_decoder::try_copy_gpu_prefix_kv_into_decode_plan(
                sess,
                cuda_ptr,
                model,
                prompt_ids,
                &plan.d_k_cache,
                &plan.d_v_cache,
                gpu_pfx_min,
            )?
        } else {
            0
        };
        let ext_lcp = if plan.eagle3.is_none() {
            external_prefix_kv.map(|(l, _)| l.min(max_lcp)).unwrap_or(0)
        } else {
            0
        };
        if gpu_pfx_lcp >= gpu_pfx_min {
            reused_prefix_len = gpu_pfx_lcp;
            reused_from_gpu_prefix = true;
            if let Some(ref e3) = plan.eagle3 {
                let z_elems = gpu_pfx_lcp * e3.num_kv_heads * e3.head_dim;
                if z_elems > 0 {
                    let zeros = vec![0.0f32; z_elems];
                    sess.copy_h2d_f32(plan.d_e3_k_cache, &zeros)?;
                    sess.copy_h2d_f32(plan.d_e3_v_cache, &zeros)?;
                }
            }
        } else if eff_vram_lcp >= 4 && eff_vram_lcp >= ext_lcp {
            reused_prefix_len = eff_vram_lcp;
            reused_from_vram = true;
        } else if ext_lcp >= 8 {
            if let Some((_, ext_kvs)) = external_prefix_kv {
                let mut ok = true;
                for li in 0..num_layers {
                    if let (Some(dk), Some(dv)) = (plan.d_k_cache[li], plan.d_v_cache[li]) {
                        if let Some(Some(pkv)) = ext_kvs.get(li) {
                            let need = ext_lcp * pkv.kv_heads * pkv.head_dim;
                            if pkv.k.len() >= need && pkv.v.len() >= need {
                                sess.copy_h2d_f32(dk, &pkv.k[..need])?;
                                sess.copy_h2d_f32(dv, &pkv.v[..need])?;
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    reused_prefix_len = ext_lcp;
                }
            }
        }
    } else {
        plan.cached_prompt_ids.clear();
        plan.cached_e3_fused.clear();
    }

    // 2. Prefill ONLY the uncached suffix tokens directly into resident KV caches!
    let suffix_ids = &prompt_ids[reused_prefix_len..];
    let seq_q = suffix_ids.len();
    let pos_offset = ctx_tokens + reused_prefix_len;
    let tot_kv = pos_offset + seq_q;
    let prompt_i32: Vec<i32> = suffix_ids.iter().map(|&t| t as i32).collect();
    // Temporarily stage suffix_ids in `plan.d_q_raw` (sized for seq_q * n_heads * max_hd * 4 >> seq_q * 4!)
    sess.copy_h2d_i32(plan.d_q_raw, &prompt_i32)?;
    if let Some(ov) = prompt_embeds_override {
        ensure!(ov.len() == seq_q * d, "prompt_embeds_override len mismatch");
        sess.copy_h2d_f32(plan.d_hidden, ov)?;
    } else {
        sess.gather_i8_rows_f32(plan.d_q_raw, plan.gpu_embed.d_i8, plan.gpu_embed.d_sc, plan.d_hidden, embed_scale, seq_q, d)?;
    }
    if ple_d > 0 {
        let dt = plan.d_tok_ple.unwrap();
        let dp = plan.d_proj_ple.unwrap();
        let do_ = plan.d_ple_out.unwrap();
        if let Some(pe) = plan.gpu_ple {
            sess.gather_i8_rows_f32(plan.d_q_raw, pe.d_i8, pe.d_sc, dt, ple_embed_scale, seq_q, ple_total_dim)?;
        } else {
            let mut host_ple = vec![0.0f32; seq_q * ple_total_dim];
            for (t, &tid) in suffix_ids.iter().enumerate() {
                model.gather_row_f32(
                    "backbone.language_model.embed_tokens_per_layer.weight",
                    tid as usize,
                    ple_embed_scale,
                    &mut host_ple[t * ple_total_dim..(t + 1) * ple_total_dim],
                )?;
            }
            sess.copy_h2d_f32(dt, &host_ple)?;
        }
        linear_device(sess, model, "backbone.language_model.per_layer_model_projection.weight", plan.d_hidden, seq_q, dp)?;
        sess.ple_init_scale_norm_combine(dp, plan.d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), seq_q * num_layers, ple_d, eps)?;
    }

    let d_cos_sl = unsafe { (plan.d_cos_sl_all as *const f32).add(pos_offset * plan.sliding_hd) as *const c_void };
    let d_sin_sl = unsafe { (plan.d_sin_sl_all as *const f32).add(pos_offset * plan.sliding_hd) as *const c_void };
    let d_cos_fu = unsafe { (plan.d_cos_fu_all as *const f32).add(pos_offset * plan.full_hd) as *const c_void };
    let d_sin_fu = unsafe { (plan.d_sin_fu_all as *const f32).add(pos_offset * plan.full_hd) as *const c_void };

    for li in 0..num_layers {
        let pfx = format!("backbone.language_model.layers.{li}");
        let ly = &plan.layers[li];
        let (d_cos, d_sin) = if ly.is_sliding { (d_cos_sl, d_sin_sl) } else { (d_cos_fu, d_sin_fu) };
        sess.rms_norm(plan.d_hidden, Some(ly.in_ln), plan.d_normed, seq_q, d, eps)?;
        linear_device(sess, model, &format!("{pfx}.self_attn.q_proj.weight"), plan.d_normed, seq_q, plan.d_q_raw)?;
        apply_lora_prefill(sess, ly.q_lora, plan.d_normed, plan.d_lora_z, plan.d_q_raw, seq_q)?;
        sess.rms_norm(plan.d_q_raw, Some(ly.q_nw), plan.d_q, seq_q * n_heads, ly.head_dim, eps)?;
        sess.apply_rope_1d(plan.d_q, d_cos, d_sin, seq_q, n_heads, ly.head_dim)?;

        if !ly.is_reused {
            linear_device(sess, model, &format!("{pfx}.self_attn.k_proj.weight"), plan.d_normed, seq_q, plan.d_k_raw)?;
            apply_lora_prefill(sess, ly.k_lora, plan.d_normed, plan.d_lora_z, plan.d_k_raw, seq_q)?;
            linear_device(sess, model, &format!("{pfx}.self_attn.v_proj.weight"), plan.d_normed, seq_q, plan.d_v_raw)?;
            apply_lora_prefill(sess, ly.v_lora, plan.d_normed, plan.d_lora_z, plan.d_v_raw, seq_q)?;
            sess.rms_norm(plan.d_k_raw, Some(ly.k_nw), plan.d_k_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
            sess.apply_rope_1d(plan.d_k_new, d_cos, d_sin, seq_q, ly.kv_heads, ly.head_dim)?;
            sess.rms_norm(plan.d_v_raw, None, plan.d_v_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
            let stride = ly.kv_heads * ly.head_dim;
            let dk_dst = unsafe { (ly.dk_buf as *mut f32).add(pos_offset * stride) as *mut c_void };
            let dv_dst = unsafe { (ly.dv_buf as *mut f32).add(pos_offset * stride) as *mut c_void };
            sess.copy_d2d_f32(dk_dst, plan.d_k_new, seq_q * stride)?;
            sess.copy_d2d_f32(dv_dst, plan.d_v_new, seq_q * stride)?;
        }

        let sw = if ly.is_sliding { sliding_window } else { 0 };
        sess.causal_gqa_attn(
            plan.d_q,
            ly.dk_buf as *const c_void,
            ly.dv_buf as *const c_void,
            plan.d_attn_out,
            seq_q,
            tot_kv,
            pos_offset,
            n_heads,
            ly.eff_kvh,
            ly.head_dim,
            sw,
        )?;

        linear_device(sess, model, &format!("{pfx}.self_attn.o_proj.weight"), plan.d_attn_out, seq_q, plan.d_proj_tmp)?;
        apply_lora_prefill(sess, ly.o_lora, plan.d_attn_out, plan.d_lora_z, plan.d_proj_tmp, seq_q)?;
        sess.rms_norm(plan.d_proj_tmp, Some(ly.pa_ln), plan.d_normed, seq_q, d, eps)?;
        sess.residual_add(plan.d_hidden, plan.d_normed, seq_q * d)?;

        sess.rms_norm(plan.d_hidden, Some(ly.pf_ln), plan.d_normed, seq_q, d, eps)?;
        linear_device(sess, model, &format!("{pfx}.mlp.gate_proj.weight"), plan.d_normed, seq_q, plan.d_gate)?;
        apply_lora_prefill(sess, ly.gate_lora, plan.d_normed, plan.d_lora_z, plan.d_gate, seq_q)?;
        linear_device(sess, model, &format!("{pfx}.mlp.up_proj.weight"), plan.d_normed, seq_q, plan.d_up)?;
        apply_lora_prefill(sess, ly.up_lora, plan.d_normed, plan.d_lora_z, plan.d_up, seq_q)?;
        sess.geglu_tanh_inplace(plan.d_gate, plan.d_up, seq_q * ly.mlp_inter)?;
        linear_device(sess, model, &format!("{pfx}.mlp.down_proj.weight"), plan.d_gate, seq_q, plan.d_proj_tmp)?;
        apply_lora_prefill(sess, ly.down_lora, plan.d_gate, plan.d_lora_z, plan.d_proj_tmp, seq_q)?;
        sess.rms_norm(plan.d_proj_tmp, Some(ly.pff_ln), plan.d_normed, seq_q, d, eps)?;
        sess.residual_add(plan.d_hidden, plan.d_normed, seq_q * d)?;

        if let (Some(d_ple), Some(d_pg), Some(pple_ln)) = (plan.d_ple_out, plan.d_ple_gate, ly.pple_ln) {
            linear_device(sess, model, &format!("{pfx}.per_layer_input_gate.weight"), plan.d_hidden, seq_q, d_pg)?;
            sess.ple_gate_mul_inplace(d_pg, d_ple, seq_q, num_layers, li, ple_d)?;
            linear_device(sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_q, plan.d_proj_tmp)?;
            sess.post_ple_norm_res_scale(plan.d_hidden, plan.d_proj_tmp, pple_ln, ly.layer_scalar, seq_q, d, eps)?;
        } else if (ly.layer_scalar - 1.0).abs() > 1e-7 {
            sess.scale_inplace(plan.d_hidden, ly.layer_scalar, seq_q * d)?;
        }
        if let Some(ref e3) = plan.eagle3 {
            if li == e3.tap_layers[0] {
                sess.copy_d2d_f32(plan.d_e3_tap0, plan.d_hidden, seq_q * d)?;
            }
            if li == e3.tap_layers[1] {
                sess.copy_d2d_f32(plan.d_e3_tap1, plan.d_hidden, seq_q * d)?;
            }
            if li == e3.tap_layers[2] {
                sess.copy_d2d_f32(plan.d_e3_tap2, plan.d_hidden, seq_q * d)?;
            }
        }
    }

    sess.rms_norm(plan.d_hidden, Some(plan.d_fin_ln), plan.d_normed, seq_q, d, eps)?;

    if let Some(ref e3) = plan.eagle3 {
        let emb = plan.gpu_embed;
        let mut offset = 0usize;
        while offset < seq_q {
            let chunk = (seq_q - offset).min(max_step_q);
            let t0p = unsafe { (plan.d_e3_tap0 as *const f32).add(offset * d) as *const c_void };
            let t1p = unsafe { (plan.d_e3_tap1 as *const f32).add(offset * d) as *const c_void };
            let t2p = unsafe { (plan.d_e3_tap2 as *const f32).add(offset * d) as *const c_void };
            let fp = unsafe { (plan.d_e3_fused as *mut f32).add(offset * d) as *mut c_void };
            sess.eagle3_fuse_taps_quant(
                t0p, t1p, t2p, e3.tap_norms[0], e3.tap_norms[1], e3.tap_norms[2],
                plan.d_x_q, plan.d_x_ds, chunk, d, eps,
            )?;
            dispatch_dp4a_linear(sess, e3.fc_fuse, None, plan.d_x_q, plan.d_x_ds, fp, chunk)?;
            offset += chunk;
        }
        // Save updated EAGLE-3 fused taps for future VRAM prefix KV reuse BEFORE decode overwrites d_e3_fused!
        if !no_pfx_cache && !reused_from_gpu_prefix && base_ctx.is_none() && prompt_embeds_override.is_none() {
            let mut suffix_fused = vec![0.0f32; seq_q * d];
            sess.copy_d2h_f32(&mut suffix_fused, plan.d_e3_fused)?;
            if reused_from_vram && reused_prefix_len > 0 {
                plan.cached_e3_fused.truncate(reused_prefix_len * d);
                plan.cached_e3_fused.extend_from_slice(&suffix_fused);
            } else {
                plan.cached_e3_fused = suffix_fused;
            }
        } else {
            plan.cached_e3_fused.clear();
        }
        // If reusing `[0..reused_prefix_len]` in VRAM, write the single boundary edge `reused_prefix_len - 1`
        // connecting `cached_e3_fused[reused_prefix_len - 1]` with `prompt_ids[reused_prefix_len]`.
        if reused_from_vram && reused_prefix_len > 0 {
            let b_edge = reused_prefix_len - 1;
            let row_slice = &plan.cached_e3_fused[b_edge * d..(b_edge + 1) * d];
            sess.copy_h2d_f32(plan.d_hidden, row_slice)?;
            let b_toks = [prompt_ids[b_edge] as i32, prompt_ids[reused_prefix_len] as i32];
            sess.copy_h2d_i32(plan.d_step_tok_ids, &b_toks)?;
            sess.copy_h2d_i32(plan.d_step_meta, &[b_edge as i32, (b_edge + 1) as i32, 0, 0])?;
            sess.eagle3_cat_norm_quant_edges(
                plan.d_hidden as *const c_void, plan.d_step_tok_ids, emb.d_i8, emb.d_sc, embed_scale,
                e3.h_nw, e3.e_nw, plan.d_x_q, plan.d_x_ds, 0, 1, d, eps,
            )?;
            dispatch_dp4a_linear(sess, e3.fusion_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_proj_tmp, 1)?;
            sess.rms_norm_quant_q8_1(plan.d_proj_tmp, Some(e3.attn_nw), None, plan.d_x_q, plan.d_x_ds, 1, d, eps)?;
            dispatch_dp4a_linear(sess, e3.k_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_e3_k_raw, 1)?;
            dispatch_dp4a_linear(sess, e3.v_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_e3_v_raw, 1)?;
            sess.eagle3_kv_write_dyn(
                std::ptr::null(), plan.d_e3_k_raw, plan.d_e3_v_raw, std::ptr::null(), e3.k_nw,
                plan.d_e3_cos_all, plan.d_e3_sin_all, std::ptr::null_mut(),
                plan.d_e3_k_cache, plan.d_e3_v_cache, plan.d_step_meta,
                0, 0, 1, e3.num_heads, e3.num_kv_heads, e3.head_dim, eps,
            )?;
        }
        let n_pref_edges = seq_q.saturating_sub(1);
        let mut eoff = 0usize;
        while eoff < n_pref_edges {
            let chunk = (n_pref_edges - eoff).min(max_step_q.saturating_sub(1).max(1));
            let abs_e = reused_prefix_len + eoff;
            let mut chunk_toks = [0i32; 8];
            for c in 0..=chunk {
                chunk_toks[c] = prompt_ids[abs_e + c] as i32;
            }
            sess.copy_h2d_i32(plan.d_step_tok_ids, &chunk_toks[..=chunk])?;
            sess.copy_h2d_i32(plan.d_step_meta, &[abs_e as i32, (abs_e + chunk) as i32, 0, 0])?;
            let hf_p = unsafe { (plan.d_e3_fused as *const f32).add(eoff * d) as *const c_void };
            sess.eagle3_cat_norm_quant_edges(
                hf_p, plan.d_step_tok_ids, emb.d_i8, emb.d_sc, embed_scale,
                e3.h_nw, e3.e_nw, plan.d_x_q, plan.d_x_ds, 0, chunk, d, eps,
            )?;
            dispatch_dp4a_linear(sess, e3.fusion_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_proj_tmp, chunk)?;
            sess.rms_norm_quant_q8_1(plan.d_proj_tmp, Some(e3.attn_nw), None, plan.d_x_q, plan.d_x_ds, chunk, d, eps)?;
            dispatch_dp4a_linear(sess, e3.k_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_e3_k_raw, chunk)?;
            dispatch_dp4a_linear(sess, e3.v_proj, None, plan.d_x_q, plan.d_x_ds, plan.d_e3_v_raw, chunk)?;
            sess.eagle3_kv_write_dyn(
                std::ptr::null(), plan.d_e3_k_raw, plan.d_e3_v_raw, std::ptr::null(), e3.k_nw,
                plan.d_e3_cos_all, plan.d_e3_sin_all, std::ptr::null_mut(),
                plan.d_e3_k_cache, plan.d_e3_v_cache, plan.d_step_meta,
                0, 0, chunk, e3.num_heads, e3.num_kv_heads, e3.head_dim, eps,
            )?;
            eoff += chunk;
        }
    }
    if !no_pfx_cache
        && base_ctx.is_none()
        && prompt_embeds_override.is_none()
        && !(reused_from_gpu_prefix && plan.eagle3.is_some())
    {
        plan.cached_prompt_ids = prompt_ids.to_vec();
    } else {
        plan.cached_prompt_ids.clear();
    }

    let mut cur_kv_len = tot_kv;
    let last_prompt_idx = seq_q - 1;
    let d_last_prompt_h = unsafe { (plan.d_normed as *const f32).add(last_prompt_idx * d) as *const c_void };
    sess.quant_f32_to_q8_1(d_last_prompt_h, plan.d_x_q, plan.d_x_ds, d)?;
    dispatch_dp4a_linear(sess, plan.lm_head_w, Some(d_last_prompt_h), plan.d_x_q, plan.d_x_ds, plan.d_logits, 1)?;
    sess.argmax_rows_2stage(plan.d_logits, plan.d_arg_part_vals, plan.d_arg_part_ids, plan.d_verify_ids, 0, 1, vocab)?;

    let mut host_ids = vec![0i32; max_step_q.max(8)];
    let mut host_drafts = vec![0i32; max_step_q.max(1)];
    sess.copy_d2h_i32(&mut host_ids[..1], plan.d_verify_ids)?;
    let mut cur_tok = host_ids[0].max(0) as u32;
    let mut prev_h_idx = last_prompt_idx;

    // Synchronize stream 0 before switching to persistent decode_stream
    sess.device_sync()?;
    sess.set_stream(plan.decode_stream)?;

    if !plan.is_spec || plan.use_gpu_verify {
        let init_meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, prev_h_idx as i32, 0i32];
        let init_tok = [cur_tok as i32];
        sess.copy_h2d_async_i32(plan.d_step_meta, &init_meta, plan.decode_stream)?;
        sess.copy_h2d_async_i32(plan.d_step_tok_ids, &init_tok, plan.decode_stream)?;
        sess.stream_sync(plan.decode_stream)?;
    }

    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_dec = Instant::now();
    let is_stop = |t: u32| t == eos_id || t == eot_id;
    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut verify_steps = 0usize;
    let mut mtp_draft_accepted = 0usize;

    if !plan.is_spec {
        if !plan.pipe_events[0].is_null() && !plan.pipe_events[1].is_null() && !plan.pinned_io.is_null() && max_tokens >= 2 && !is_stop(cur_tok) {
            generated.push(cur_tok);
            let remaining_needed = max_tokens - 1;
            let mut launched = 0usize;
            let mut consumed = 0usize;
            let mut in_flight = 0usize;

            let launch_into = |sess: &mut CudaSession<'_>, slot: usize, ev: *mut c_void| -> Result<()> {
                sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
                let sl = unsafe { std::slice::from_raw_parts_mut(plan.pinned_io.add(slot), 1) };
                sess.copy_d2h_async_i32(sl, plan.d_step_tok_ids, plan.decode_stream)?;
                sess.record_event(ev, plan.decode_stream)?;
                Ok(())
            };
            while launched < remaining_needed.min(2) {
                let slot = launched & 1;
                launch_into(sess, slot, plan.pipe_events[slot])?;
                launched += 1;
                in_flight += 1;
            }
            while in_flight > 0 {
                let slot = consumed & 1;
                sess.sync_event(plan.pipe_events[slot])?;
                let tok = unsafe { *plan.pinned_io.add(slot) }.max(0) as u32;
                consumed += 1;
                in_flight -= 1;
                verify_steps += 1;
                if is_stop(tok) {
                    break;
                }
                generated.push(tok);
                if generated.len() >= max_tokens {
                    break;
                }
                if launched < remaining_needed {
                    launch_into(sess, slot, plan.pipe_events[slot])?;
                    launched += 1;
                    in_flight += 1;
                }
            }
            if in_flight > 0 {
                sess.stream_sync(plan.decode_stream)?;
            }
        } else {
            while generated.len() < max_tokens && !is_stop(cur_tok) {
                generated.push(cur_tok);
                if generated.len() >= max_tokens {
                    break;
                }
                sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
                if !plan.pinned_io.is_null() {
                    let pin_slice = unsafe { std::slice::from_raw_parts_mut(plan.pinned_io, 1) };
                    sess.copy_d2h_async_i32(pin_slice, plan.d_step_tok_ids, plan.decode_stream)?;
                    sess.stream_sync(plan.decode_stream)?;
                    cur_tok = pin_slice[0].max(0) as u32;
                } else {
                    sess.copy_d2h_async_i32(&mut host_ids[..1], plan.d_step_tok_ids, plan.decode_stream)?;
                    sess.stream_sync(plan.decode_stream)?;
                    cur_tok = host_ids[0].max(0) as u32;
                }
                verify_steps += 1;
            }
        }
    } else if plan.use_gpu_verify {
        let max_acc_step = n_step.saturating_sub(1);
        if !plan.pipe_events[0].is_null() && !plan.pipe_events[1].is_null() && !plan.pinned_io.is_null() && !is_stop(cur_tok) && max_tokens > 0 {
            let mut launched = 0usize;
            let mut consumed = 0usize;
            let mut in_flight = 0usize;
            let mut hit_stop = false;

            let launch_into = |sess: &mut CudaSession<'_>, slot: usize, ev: *mut c_void| -> Result<()> {
                sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
                let sl = unsafe { std::slice::from_raw_parts_mut(plan.pinned_io.add(slot * 12), 12) };
                sess.copy_d2h_async_i32(sl, plan.d_out_pkt, plan.decode_stream)?;
                sess.record_event(ev, plan.decode_stream)?;
                Ok(())
            };
            let initial_depth = if max_tokens > n_step { 2 } else { 1 };
            while launched < initial_depth {
                let slot = launched & 1;
                launch_into(sess, slot, plan.pipe_events[slot])?;
                launched += 1;
                in_flight += 1;
            }
            while in_flight > 0 {
                let slot = consumed & 1;
                sess.sync_event(plan.pipe_events[slot])?;
                let pkt = unsafe { std::slice::from_raw_parts(plan.pinned_io.add(slot * 12), 12) };
                let n_emit = (pkt[0].max(0) as usize).min(n_step);
                let n_acc = (pkt[1].max(0) as usize).min(max_acc_step);
                let next_tok = pkt[10].max(0) as u32;
                let pkt_stop = pkt[11] != 0;
                consumed += 1;
                in_flight -= 1;
                verify_steps += 1;
                mtp_draft_accepted += n_acc;

                for j in 0..n_emit {
                    let tok = pkt[2 + j].max(0) as u32;
                    if is_stop(tok) || generated.len() >= max_tokens {
                        hit_stop = true;
                        break;
                    }
                    generated.push(tok);
                }
                if pkt_stop || is_stop(next_tok) || generated.len() >= max_tokens {
                    hit_stop = true;
                }
                if hit_stop {
                    break;
                }
                if generated.len() + in_flight < max_tokens {
                    launch_into(sess, slot, plan.pipe_events[slot])?;
                    in_flight += 1;
                }
            }
            if in_flight > 0 {
                sess.stream_sync(plan.decode_stream)?;
            }
        } else {
            let mut host_pkt = [0i32; 12];
            while generated.len() < max_tokens && !is_stop(cur_tok) {
                sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
                sess.copy_d2h_async_i32(&mut host_pkt, plan.d_out_pkt, plan.decode_stream)?;
                sess.stream_sync(plan.decode_stream)?;
                verify_steps += 1;
                let n_emit = (host_pkt[0].max(0) as usize).min(n_step);
                let n_acc = (host_pkt[1].max(0) as usize).min(max_acc_step);
                mtp_draft_accepted += n_acc;
                for j in 0..n_emit {
                    let tok = host_pkt[2 + j].max(0) as u32;
                    if is_stop(tok) || generated.len() >= max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = host_pkt[10].max(0) as u32;
                }
            }
        }
    } else if plan.is_prompt_lookup {
        let mut drafter = PromptNgramDrafter::from_prompt(prompt_ids);
        let k = n_step.saturating_sub(1);
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        let mut verify_ids_u32: Vec<u32> = Vec::with_capacity(n_step);
        let mut tok_buf = [0i32; 8];
        while generated.len() < max_tokens && !is_stop(cur_tok) {
            let can_spec = k > 0
                && generated.len() + 1 < max_tokens
                && cur_kv_len + n_step <= PERSISTENT_PLAN_CAP_KV
                && drafter.draft(cur_tok, k, &mut drafts);
            if can_spec {
                let meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, 0i32, 0i32];
                tok_buf[0] = cur_tok as i32;
                for j in 0..k {
                    tok_buf[1 + j] = drafts[j] as i32;
                }
                sess.copy_h2d_async_i32(plan.d_step_meta, &meta, plan.decode_stream)?;
                sess.copy_h2d_async_i32(plan.d_step_tok_ids, &tok_buf[..n_step], plan.decode_stream)?;
                sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
                sess.copy_d2h_async_i32(&mut host_ids[..n_step], plan.d_verify_ids, plan.decode_stream)?;
                sess.stream_sync(plan.decode_stream)?;
                verify_ids_u32.clear();
                for &x in &host_ids[..n_step] {
                    verify_ids_u32.push(x.max(0) as u32);
                }
                verify_steps += 1;
                let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids_u32);
                mtp_draft_accepted += n_acc;
                cur_kv_len += 1 + n_acc;
                for &tok in &accepted[..accepted.len() - 1] {
                    if is_stop(tok) || generated.len() >= max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                    drafter.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = *accepted.last().unwrap();
                }
            } else {
                let meta = [cur_kv_len as i32, (cur_kv_len + 1) as i32, 0i32, 0i32];
                let tok0 = [cur_tok as i32];
                sess.copy_h2d_async_i32(plan.d_step_meta, &meta, plan.decode_stream)?;
                sess.copy_h2d_async_i32(plan.d_step_tok_ids, &tok0, plan.decode_stream)?;
                sess.launch_graph(plan.graph_exec_m1, plan.decode_stream)?;
                sess.copy_d2h_async_i32(&mut host_ids[..1], plan.d_verify_ids, plan.decode_stream)?;
                sess.stream_sync(plan.decode_stream)?;
                verify_steps += 1;
                cur_kv_len += 1;
                generated.push(cur_tok);
                drafter.push(cur_tok);
                cur_tok = host_ids[0].max(0) as u32;
            }
        }
    } else {
        let mut drafts: Vec<u32> = Vec::with_capacity(n_step);
        let mut verify_ids_u32: Vec<u32> = Vec::with_capacity(n_step);
        while generated.len() < max_tokens && !is_stop(cur_tok) {
            let meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, prev_h_idx as i32, 0i32];
            let tok0 = [cur_tok as i32];
            sess.copy_h2d_async_i32(plan.d_step_meta, &meta, plan.decode_stream)?;
            sess.copy_h2d_async_i32(plan.d_step_tok_ids, &tok0, plan.decode_stream)?;
            sess.launch_graph(plan.graph_exec, plan.decode_stream)?;
            let d_drafts_ptr = unsafe { (plan.d_step_tok_ids as *const i32).add(1) as *const c_void };
            sess.copy_d2h_async_i32(&mut host_ids[..n_step], plan.d_verify_ids, plan.decode_stream)?;
            sess.copy_d2h_async_i32(&mut host_drafts[..plan.mtp_k], d_drafts_ptr, plan.decode_stream)?;
            sess.stream_sync(plan.decode_stream)?;
            drafts.clear();
            for &x in &host_drafts[..plan.mtp_k] {
                drafts.push(x.max(0) as u32);
            }
            verify_ids_u32.clear();
            for &x in &host_ids[..n_step] {
                verify_ids_u32.push(x.max(0) as u32);
            }
            verify_steps += 1;
            let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids_u32);
            mtp_draft_accepted += n_acc;
            cur_kv_len += 1 + n_acc;
            for &tok in &accepted[..accepted.len() - 1] {
                if is_stop(tok) || generated.len() >= max_tokens {
                    cur_tok = eos_id;
                    break;
                }
                generated.push(tok);
            }
            if !is_stop(cur_tok) {
                cur_tok = *accepted.last().unwrap();
                prev_h_idx = n_acc.min(n_step - 1);
            }
        }
    }

    let decode_sec = t_dec.elapsed().as_secs_f64().max(1e-6);
    let decode_tok_s = (generated.len().saturating_sub(1) as f64) / decode_sec;
    Ok(CudaChatBenchOut {
        token_ids: generated,
        verify_steps,
        mtp_draft_accepted,
        ttft_ms,
        decode_tok_s,
    })
}

/// Multimodal-capable persistent CUDA decode session: accepts optional pre-assembled
/// `[seq_q, hidden_size]` `prompt_embeds_override` (e.g. text + SigLIP vision embeddings)
/// so System-2 chat & vision grounding run on the exact same CUDA-Graph + MTP fast path!
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cuda_persistent_with_embeds(
    cuda: &CudaBackend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    prompt_embeds_override: Option<&[f32]>,
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_ids: &[u32],
) -> Result<CudaChatBenchOut> {
    run_chat_cuda_persistent_with_embeds_lora(
        cuda, model, base_ctx, prompt_ids, prompt_embeds_override,
        max_tokens, eos_id, eot_id, use_mtp, high_effort, shortlist_ids, None,
    )
}

/// Multimodal + Zero-Drift Hot-Swappable LoRA Sidecar persistent CUDA decode session.
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cuda_persistent_with_embeds_lora(
    cuda: &CudaBackend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    prompt_embeds_override: Option<&[f32]>,
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_ids: &[u32],
    lora: Option<&LoraAdapter>,
) -> Result<CudaChatBenchOut> {
    run_chat_cuda_persistent_with_embeds_lora_prefix(
        cuda, model, base_ctx, prompt_ids, prompt_embeds_override, None,
        max_tokens, eos_id, eot_id, use_mtp, high_effort, shortlist_ids, lora,
    )
}

/// Persistent CUDA decode session with optional S1->S2 prefix KV reuse (`external_prefix_kv`).
#[allow(clippy::too_many_arguments)]
pub fn run_chat_cuda_persistent_with_embeds_lora_prefix(
    cuda: &CudaBackend,
    model: &MappedModel,
    base_ctx: Option<&PagedContext>,
    prompt_ids: &[u32],
    prompt_embeds_override: Option<&[f32]>,
    external_prefix_kv: Option<(usize, &[Option<crate::decoder::CachedLayerKv>])>,
    max_tokens: usize,
    eos_id: u32,
    eot_id: u32,
    use_mtp: bool,
    high_effort: bool,
    shortlist_ids: &[u32],
    lora: Option<&LoraAdapter>,
) -> Result<CudaChatBenchOut> {
    let t0 = Instant::now();
    let m = &model.manifest;
    let d = m.hidden_size;
    let ple_d = m.ple_hidden_size;
    let num_layers = m.num_layers;
    let n_heads = m.num_attention_heads;
    let eps = m.rms_norm_eps;
    let sliding_window = m.sliding_window;
    let vocab = m.vocab_size;
    let embed_scale = (d as f32).sqrt();
    let ple_embed_scale = (ple_d as f32).sqrt();
    let ple_total_dim = num_layers * ple_d;
    let (core_start, core_end) = m.quartz.loop_core_range;

    let ctx_tokens = base_ctx.map(|c| c.total_tokens).unwrap_or(0);
    let has_eagle3 = ctx_tokens == 0
        && prompt_embeds_override.is_none()
        && m.quartz.eagle3.as_ref().map(|e| e.tap_layers.len() == 3).unwrap_or(false)
        && model.has_tensor("eagle3.fc_fuse.weight");

    // With L2-resident Shortlist lm_head (16K/32K = ~10-18 us vs 144 us!), K=3..5 drafting is nearly free!
    // Overrideable anytime via `QUARTZ_SPEC_MODE=mtp|eagle3_k3|eagle3_k4|eagle3_k5|tree8` or `QUARTZ_MTP_K=1|2|3`.
    let mtp_k_override = std::env::var("QUARTZ_MTP_K").ok().and_then(|s| s.parse::<usize>().ok());
    let default_k = if !shortlist_ids.is_empty() { 3 } else { 1 };
    let mut avail_mtp_k = if use_mtp && model.has_tensor("mtp.heads.0.fusion_proj.weight") {
        let base_k = m.quartz.mtp_num_steps;
        mtp_k_override.map(|ov| ov.min(base_k)).unwrap_or_else(|| base_k.min(default_k))
    } else {
        0
    };
    while avail_mtp_k > 0 && !model.has_tensor(&format!("mtp.heads.{}.fusion_proj.weight", avail_mtp_k - 1)) {
        avail_mtp_k -= 1;
    }

    let no_spec_decode = std::env::var("QUARTZ_NO_SPEC_DECODE").ok().as_deref() == Some("1");
    let force_ngram_env = std::env::var("QUARTZ_SPEC_DECODE").ok().as_deref() == Some("1");
    let ngram_k = std::env::var("QUARTZ_NGRAM_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3)
        .clamp(1, 5);

    let spec_mode = if no_spec_decode || max_tokens <= 1 {
        CudaSpecMode::None
    } else {
        let env_mode = std::env::var("QUARTZ_SPEC_MODE").ok().map(|s| s.to_ascii_lowercase());
        if env_mode.as_deref() == Some("ngram") {
            CudaSpecMode::PromptLookup(ngram_k)
        } else if !use_mtp {
            if force_ngram_env && max_tokens >= 4 {
                CudaSpecMode::PromptLookup(ngram_k)
            } else {
                CudaSpecMode::None
            }
        } else {
            match env_mode.as_deref() {
                Some("mtp") => if avail_mtp_k > 0 { CudaSpecMode::Mtp(avail_mtp_k) } else { CudaSpecMode::PromptLookup(ngram_k) },
                Some("eagle3_k3") if has_eagle3 => CudaSpecMode::Eagle3Linear(3),
                Some("eagle3_k4") if has_eagle3 => CudaSpecMode::Eagle3Linear(4),
                Some("eagle3_k5") if has_eagle3 => CudaSpecMode::Eagle3Linear(5),
                Some("tree8") if has_eagle3 => CudaSpecMode::Eagle3Tree8,
                _ => {
                    // Empirical RTX 5090 roofline optimum: K=3 (M=4) maximizes tok/s!
                    // On 4B INT8 & 4B Q3_0_mix (or when MTP heads are absent), EAGLE-3 K=3 wins cleanly;
                    // on 2B & 4B Q4_0, V2 MTP K=3 + V3 Zero-CPU-Sync 2-Deep Pipelined GPU Verify wins;
                    // when neither MTP nor EAGLE-3 is available (e.g. base_ctx, multimodal S2, or base models),
                    // auto-activate zero-overhead dual-graph lossless Prompt-Lookup N-Gram Speculative Decoding!
                    let prefer_eagle3 = has_eagle3
                        && (avail_mtp_k == 0
                            || (d >= 2560 && (m.quant_mode == "int8" || m.quant_mode == "q3_0_mix")));
                    if high_effort && max_tokens >= 8 {
                        // On high-effort Looped-Core `<|channel>thought` reasoning, dual-graph Prompt-Lookup
                        // beats both EAGLE-3 and MTP with 100% lossless bit-exact parity (0 drafter overhead!).
                        CudaSpecMode::PromptLookup(ngram_k)
                    } else if prefer_eagle3 && !shortlist_ids.is_empty() {
                        CudaSpecMode::Eagle3Linear(3)
                    } else if avail_mtp_k > 0 {
                        CudaSpecMode::Mtp(avail_mtp_k)
                    } else if has_eagle3 {
                        CudaSpecMode::Eagle3Linear(3)
                    } else if max_tokens >= 8 {
                        CudaSpecMode::PromptLookup(ngram_k)
                    } else {
                        CudaSpecMode::None
                    }
                }
            }
        }
    };
    let is_tree8 = spec_mode == CudaSpecMode::Eagle3Tree8;
    let is_prompt_lookup = matches!(spec_mode, CudaSpecMode::PromptLookup(_));
    let mtp_k = match spec_mode {
        CudaSpecMode::Mtp(k) => k,
        _ => 0,
    };
    let n_step = match spec_mode {
        CudaSpecMode::None => 1,
        CudaSpecMode::Mtp(k) => 1 + k,
        CudaSpecMode::Eagle3Linear(k) => 1 + k,
        CudaSpecMode::Eagle3Tree8 => 8,
        CudaSpecMode::PromptLookup(k) => 1 + k,
    };
    let max_step_q = n_step.max(1);
    let e3_inter_cfg = m.quartz.eagle3.as_ref().map(|e| e.intermediate_size).unwrap_or(0);
    let mtp_inter = m.quartz.mtp_intermediate_size.max(e3_inter_cfg).max(d);

    let sliding_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "sliding_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(256);
    let full_hd = m
        .layer_types
        .iter()
        .zip(m.layer_head_dims.iter())
        .find(|(lt, _)| lt.as_str() == "full_attention")
        .map(|(_, &hd)| hd)
        .unwrap_or(512);
    let max_head_dim = m.layer_head_dims.iter().copied().max().unwrap_or(512);
    let max_kv_heads = m.layer_kv_heads.iter().copied().max().unwrap_or(2);
    let mut max_mlp_inter = m.intermediate_size;
    for l in 0..num_layers {
        if let Ok((_, sh)) = model.tensor_view(&format!("backbone.language_model.layers.{l}.mlp.gate_proj.weight")) {
            if !sh.is_empty() {
                max_mlp_inter = max_mlp_inter.max(sh[0]);
            }
        }
    }

    let need_total_kv = ctx_tokens + prompt_ids.len() + max_tokens + max_step_q * 4 + 24;
    let need_prefill = prompt_ids.len().max(max_step_q);
    let allow_cache = std::env::var("QUARTZ_NO_DECODE_CACHE").map(|v| v != "1").unwrap_or(true)
        && std::env::var("QUARTZ_PROFILE_CUDA").map(|v| v != "1").unwrap_or(true)
        && need_total_kv <= PERSISTENT_PLAN_CAP_KV
        && need_prefill <= PERSISTENT_PLAN_CAP_PREFILL;

    let (spec_tag, spec_k) = match spec_mode {
        CudaSpecMode::None => (0u8, 0u8),
        CudaSpecMode::Mtp(k) => (1u8, k as u8),
        CudaSpecMode::Eagle3Linear(k) => (2u8, k as u8),
        CudaSpecMode::Eagle3Tree8 => (3u8, 8u8),
        CudaSpecMode::PromptLookup(k) => (4u8, k as u8),
    };
    let allow_mega_env = lora.is_none()
        && std::env::var("QUARTZ_MEGAKERNEL").map(|v| v == "1").unwrap_or(false);
    let lora_id = lora.map(|a| a.id).unwrap_or(0);
    let cache_key: Option<DecodePlanKey> = if allow_cache {
        let emb_ptr = model
            .tensor_view("backbone.language_model.embed_tokens.weight")
            .map(|(v, _)| tensor_view_data_ptr(v))
            .unwrap_or(0);
        let lm_ptr = model
            .lm_head_view()
            .map(|(v, _)| tensor_view_data_ptr(v))
            .unwrap_or(0);
        Some(DecodePlanKey {
            cuda_ptr: cuda as *const CudaBackend as usize,
            embed_ptr: emb_ptr,
            lm_ptr,
            lora_id,
            spec_tag,
            spec_k,
            eos_id,
            eot_id,
            has_shortlist: !shortlist_ids.is_empty(),
            high_effort,
            allow_mega: allow_mega_env,
        })
    } else {
        None
    };

    let mut sess = cuda.lock_session()?;

    // Fast path: reuse persistent VRAM workspace + already-captured CUDA Graph (0 cudaMalloc, 0 graph capture!)
    if let Some(key) = cache_key {
        let cache = DECODE_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().unwrap();
        if let Some(plan) = guard.get_mut(&key) {
            let out = execute_cached_decode_plan(
                plan,
                &mut sess,
                cuda as *const CudaBackend as usize,
                lora.is_some(),
                model,
                base_ctx,
                prompt_ids,
                prompt_embeds_override,
                external_prefix_kv,
                max_tokens,
                eos_id,
                eot_id,
                t0,
            );
            let _ = sess.set_stream(std::ptr::null_mut());
            return out;
        }
    }

    let max_total_kv = if cache_key.is_some() { PERSISTENT_PLAN_CAP_KV } else { need_total_kv };
    let max_prefill_or_step = if cache_key.is_some() { PERSISTENT_PLAN_CAP_PREFILL } else { need_prefill };

    let (cos_sl_all, sin_sl_all) = build_rope_1d(max_total_kv, 0, sliding_hd, m.rope_sliding_theta, 1.0);
    let (cos_fu_all, sin_fu_all) = build_rope_1d(
        max_total_kv,
        0,
        full_hd,
        m.rope_full_theta,
        m.rope_full_partial_rotary_factor,
    );

    sess.set_stream(std::ptr::null_mut())?;
    let mut allocs = TempGpuAllocs::new();
    let mut decode_stream: *mut c_void = std::ptr::null_mut();
    let mut graph_exec: *mut c_void = std::ptr::null_mut();
    let mut graph_exec_m1: *mut c_void = std::ptr::null_mut();
    let mut pinned_io: *mut i32 = std::ptr::null_mut();
    let mut pipe_events: [*mut c_void; 2] = [std::ptr::null_mut(); 2];
    let mut plan_to_cache: Option<CachedDecodePlan> = None;

    let res = (|| -> Result<CudaChatBenchOut> {
        // 1. Allocate persistent KV caches in VRAM ONLY for unique (non-reused) layers!
        let mut d_k_cache: Vec<Option<*mut c_void>> = vec![None; num_layers];
        let mut d_v_cache: Vec<Option<*mut c_void>> = vec![None; num_layers];
        for li in 0..num_layers {
            let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
            if is_reused {
                continue;
            }
            let hd = m.layer_head_dims[li];
            let kvh = m.layer_kv_heads[li];
            let elems = max_total_kv * kvh * hd;
            let dk = allocs.alloc_f32(&mut sess, elems)?;
            let dv = allocs.alloc_f32(&mut sess, elems)?;

            if let Some(ctx) = base_ctx {
                if m.layer_types[li] == "sliding_attention" {
                    if let Some(ring) = ctx.sliding_rings.get(&li) {
                        let vl = ring.valid_len();
                        if vl > 0 {
                            let (pk, pv) = ring.ordered_kv();
                            let start_slot = ctx_tokens.saturating_sub(vl);
                            let stride = kvh * hd;
                            let dk_dst = unsafe { (dk as *mut f32).add(start_slot * stride) as *mut c_void };
                            let dv_dst = unsafe { (dv as *mut f32).add(start_slot * stride) as *mut c_void };
                            sess.copy_h2d_f32(dk_dst, &pk)?;
                            sess.copy_h2d_f32(dv_dst, &pv)?;
                        }
                    }
                } else if let Some(store) = ctx.global_stores.get(&li) {
                    let stride = kvh * hd;
                    let is_perm = m.quartz.is_prope_permuted;
                    let mut all_k = vec![0.0f32; ctx_tokens * stride];
                    let mut all_v = vec![0.0f32; ctx_tokens * stride];
                    for (bid, slab) in store.cold_slabs.iter().enumerate() {
                        let t0_b = ctx.blocks[bid].token_start;
                        let (mut kd, vd) = slab.dequantize_to_f32();
                        for t in 0..slab.num_tokens {
                            let abs_p = t0_b + t;
                            if abs_p >= ctx_tokens {
                                break;
                            }
                            let c_row = &cos_fu_all[abs_p * hd..(abs_p + 1) * hd];
                            let s_row = &sin_fu_all[abs_p * hd..(abs_p + 1) * hd];
                            for h_i in 0..kvh {
                                let off = (t * kvh + h_i) * hd;
                                quartz_kernels::sparse_attn::apply_lazy_prope_25_vec_inplace(
                                    &mut kd[off..off + hd],
                                    c_row,
                                    s_row,
                                    hd,
                                    m.rope_full_partial_rotary_factor,
                                    is_perm,
                                );
                            }
                            all_k[abs_p * stride..(abs_p + 1) * stride]
                                .copy_from_slice(&kd[t * stride..(t + 1) * stride]);
                            all_v[abs_p * stride..(abs_p + 1) * stride]
                                .copy_from_slice(&vd[t * stride..(t + 1) * stride]);
                        }
                    }
                    if ctx_tokens > 0 {
                        sess.copy_h2d_f32(dk, &all_k)?;
                        sess.copy_h2d_f32(dv, &all_v)?;
                    }
                }
            }
            d_k_cache[li] = Some(dk);
            d_v_cache[li] = Some(dv);
        }

        let donor_sliding_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "sliding_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));
        let donor_full_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "full_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));
        let betas: Vec<f32> = model.tensor_f32("looped_core.beta").map(|s| s.to_vec()).unwrap_or_default();

        // 2. Pre-resolve ALL layer weights, norms, PLE, MTP heads, and `lm_head` ONCE!
        let mut layers: Vec<ResolvedLayer> = Vec::with_capacity(num_layers);
        let mut all_graph_ready = true;
        for li in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{li}");
            let is_sliding = m.layer_types[li] == "sliding_attention";
            let head_dim = m.layer_head_dims[li];
            let kv_heads = m.layer_kv_heads[li];
            let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
            let cache_idx = if is_reused {
                if is_sliding { donor_sliding_idx.unwrap() } else { donor_full_idx.unwrap() }
            } else {
                li
            };
            let dk_buf = d_k_cache[cache_idx].unwrap();
            let dv_buf = d_v_cache[cache_idx].unwrap();
            let eff_kvh = m.layer_kv_heads[cache_idx];

            let in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            let q_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"))?;
            let q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            let (k_proj, v_proj, k_nw) = if !is_reused {
                let kp = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"))?;
                let vp = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"))?;
                let knw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                all_graph_ready &= kp.is_graph_ready() && vp.is_graph_ready();
                (Some(kp), Some(vp), knw)
            } else {
                (None, None, std::ptr::null())
            };
            let o_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"))?;
            let pa_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            let pf_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            let gate_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"))?;
            let up_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"))?;
            let down_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"))?;
            let mlp_inter = gate_proj.out_dim();
            let pff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;

            let (ple_gate, ple_proj, pple_ln) = if ple_d > 0 {
                let pg = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"))?;
                let pp = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"))?;
                let pln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?;
                all_graph_ready &= pg.is_graph_ready() && pp.is_graph_ready();
                (Some(pg), Some(pp), Some(pln))
            } else {
                (None, None, None)
            };
            all_graph_ready &= q_proj.is_graph_ready()
                && o_proj.is_graph_ready()
                && gate_proj.is_graph_ready()
                && up_proj.is_graph_ready()
                && down_proj.is_graph_ready();

            let layer_scalar = model.tensor_f32(&format!("{pfx}.layer_scalar")).map(|s| s[0]).unwrap_or(1.0);
            layers.push(ResolvedLayer {
                is_sliding,
                head_dim,
                kv_heads,
                eff_kvh,
                is_reused,
                dk_buf,
                dv_buf,
                in_ln,
                q_proj,
                q_nw,
                k_proj,
                v_proj,
                k_nw,
                o_proj,
                pa_ln,
                pf_ln,
                gate_proj,
                up_proj,
                down_proj,
                mlp_inter,
                pff_ln,
                ple_gate,
                ple_proj,
                pple_ln,
                layer_scalar,
                q_lora: resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.q_proj.weight"))?,
                k_lora: if !is_reused { resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.k_proj.weight"))? } else { None },
                v_lora: if !is_reused { resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.v_proj.weight"))? } else { None },
                o_lora: resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.o_proj.weight"))?,
                gate_lora: resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.gate_proj.weight"))?,
                up_lora: resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.up_proj.weight"))?,
                down_lora: resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.down_proj.weight"))?,
            });
        }

        let d_fin_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        let (lm_view, lm_shape) = model.lm_head_view()?;
        let lm_head_w = resolve_gpu_weight_view(&mut sess, lm_view, lm_shape)?;
        all_graph_ready &= lm_head_w.is_graph_ready();

        // Optional L2-resident Shortlist lm_head for ultra-fast MTP / EAGLE-3 drafting (16K/32K vs 262K!)
        let lm_head_short: Option<(GpuWeight, *const c_void)> =
            if spec_mode != CudaSpecMode::None && !is_prompt_lookup && !shortlist_ids.is_empty() {
            let v_short = shortlist_ids.len();
            let d_ids = sess.cached_u32(shortlist_ids)? as *const c_void;
            match lm_view {
                TensorView::Q4_0(raw) if lm_shape[1] % 32 == 0 => {
                    let (d_pk, d_sc) = sess.cached_shortlist_q4_0_split(raw, lm_shape[0], lm_shape[1], shortlist_ids)?;
                    Some((
                        GpuWeight::Q4_0 {
                            d_pk: d_pk as *const c_void,
                            d_sc: d_sc as *const c_void,
                            n: v_short,
                            k: lm_shape[1],
                        },
                        d_ids,
                    ))
                }
                TensorView::Int8 { data, scales } if lm_shape[1] % 32 == 0 => {
                    let (d_q8, d_sc) =
                        sess.cached_shortlist_q8(data, scales, lm_shape[0], lm_shape[1], shortlist_ids)?;
                    Some((
                        GpuWeight::Int8 {
                            d_q8: d_q8 as *const c_void,
                            d_sc: d_sc as *const c_void,
                            n: v_short,
                            k: lm_shape[1],
                        },
                        d_ids,
                    ))
                }
                _ => None,
            }
        } else {
            None
        };

        let (ple_model_proj, d_ple_nw) = if ple_d > 0 {
            let pw = resolve_gpu_weight(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight")?;
            let nw = cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?;
            all_graph_ready &= pw.is_graph_ready();
            (Some(pw), Some(nw))
        } else {
            (None, None)
        };

        let eff_loops = if high_effort { 2 } else { 1 };
        let loop_gate_w = if eff_loops > 1 && model.has_tensor("looped_core.loop_gate.weight") {
            let w = resolve_gpu_weight(&mut sess, model, "looped_core.loop_gate.weight")?;
            all_graph_ready &= w.is_graph_ready();
            Some(w)
        } else {
            None
        };

        let mut mtp_heads: Vec<ResolvedMtpHead> = Vec::with_capacity(mtp_k);
        for k in 0..mtp_k {
            let pfx = format!("mtp.heads.{k}");
            let h_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.h_norm.weight"))?;
            let e_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.e_norm.weight"))?;
            let fusion_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.fusion_proj.weight"))?;
            let mlp_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.mlp_norm.weight"))?;
            let gate_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.gate_proj.weight"))?;
            let up_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.up_proj.weight"))?;
            let down_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.down_proj.weight"))?;
            let final_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.final_norm.weight"))?;
            all_graph_ready &= fusion_proj.is_graph_ready()
                && gate_proj.is_graph_ready()
                && up_proj.is_graph_ready()
                && down_proj.is_graph_ready();
            mtp_heads.push(ResolvedMtpHead {
                h_nw,
                e_nw,
                fusion_proj,
                mlp_nw,
                gate_proj,
                up_proj,
                down_proj,
                final_nw,
            });
        }

        let eagle3: Option<ResolvedGpuEagle3> =
            if matches!(spec_mode, CudaSpecMode::Eagle3Linear(_) | CudaSpecMode::Eagle3Tree8) {
                if let Some(ref ec) = m.quartz.eagle3 {
                    let fc_fuse = resolve_gpu_weight(&mut sess, model, "eagle3.fc_fuse.weight")?;
                    let fusion_proj = resolve_gpu_weight(&mut sess, model, "eagle3.fusion_proj.weight")?;
                    let q_proj = resolve_gpu_weight(&mut sess, model, "eagle3.q_proj.weight")?;
                    let k_proj = resolve_gpu_weight(&mut sess, model, "eagle3.k_proj.weight")?;
                    let v_proj = resolve_gpu_weight(&mut sess, model, "eagle3.v_proj.weight")?;
                    let o_proj = resolve_gpu_weight(&mut sess, model, "eagle3.o_proj.weight")?;
                    let gate_proj = resolve_gpu_weight(&mut sess, model, "eagle3.gate_proj.weight")?;
                    let up_proj = resolve_gpu_weight(&mut sess, model, "eagle3.up_proj.weight")?;
                    let down_proj = resolve_gpu_weight(&mut sess, model, "eagle3.down_proj.weight")?;
                    all_graph_ready &= fc_fuse.is_graph_ready()
                        && fusion_proj.is_graph_ready()
                        && q_proj.is_graph_ready()
                        && k_proj.is_graph_ready()
                        && v_proj.is_graph_ready()
                        && o_proj.is_graph_ready()
                        && gate_proj.is_graph_ready()
                        && up_proj.is_graph_ready()
                        && down_proj.is_graph_ready();
                    Some(ResolvedGpuEagle3 {
                        tap_layers: [ec.tap_layers[0], ec.tap_layers[1], ec.tap_layers[2]],
                        num_heads: ec.num_heads,
                        num_kv_heads: ec.num_kv_heads,
                        head_dim: ec.head_dim,
                        rope_theta: ec.rope_theta,
                        tap_norms: [
                            cached_norm_w(&mut sess, model, "eagle3.tap_norms.0.weight")?,
                            cached_norm_w(&mut sess, model, "eagle3.tap_norms.1.weight")?,
                            cached_norm_w(&mut sess, model, "eagle3.tap_norms.2.weight")?,
                        ],
                        fc_fuse,
                        h_nw: cached_norm_w(&mut sess, model, "eagle3.h_norm.weight")?,
                        e_nw: cached_norm_w(&mut sess, model, "eagle3.e_norm.weight")?,
                        fusion_proj,
                        attn_nw: cached_norm_w(&mut sess, model, "eagle3.attn_norm.weight")?,
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_nw: cached_norm_w(&mut sess, model, "eagle3.q_norm.weight")?,
                        k_nw: cached_norm_w(&mut sess, model, "eagle3.k_norm.weight")?,
                        mlp_nw: cached_norm_w(&mut sess, model, "eagle3.mlp_norm.weight")?,
                        gate_proj,
                        up_proj,
                        down_proj,
                        final_nw: cached_norm_w(&mut sess, model, "eagle3.final_norm.weight")?,
                    })
                } else {
                    None
                }
            } else {
                None
            };

        let gpu_embed = try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens.weight")?;
        let gpu_ple = if ple_d > 0 {
            try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens_per_layer.weight")?
        } else {
            None
        };
        let gpu_gather_ready = gpu_embed.is_some() && (ple_d == 0 || gpu_ple.is_some());
        ensure!(gpu_gather_ready, "GPU INT8 embed/PLE tables required for persistent CUDA decode session");

        // 3. Allocate persistent activation, ping-pong Q8_1, RoPE, metadata & argmax buffers ONCE!
        let d_cos_sl_all = allocs.alloc_f32(&mut sess, cos_sl_all.len())?;
        let d_sin_sl_all = allocs.alloc_f32(&mut sess, sin_sl_all.len())?;
        let d_cos_fu_all = allocs.alloc_f32(&mut sess, cos_fu_all.len())?;
        let d_sin_fu_all = allocs.alloc_f32(&mut sess, sin_fu_all.len())?;
        sess.copy_h2d_f32(d_cos_sl_all, &cos_sl_all)?;
        sess.copy_h2d_f32(d_sin_sl_all, &sin_sl_all)?;
        sess.copy_h2d_f32(d_cos_fu_all, &cos_fu_all)?;
        sess.copy_h2d_f32(d_sin_fu_all, &sin_fu_all)?;

        let d_hidden = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
        let d_h_prev = allocs.alloc_f32(&mut sess, max_step_q * d)?;
        let d_normed = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
        let d_proj_tmp = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
        let d_q_raw = allocs.alloc_f32(&mut sess, max_prefill_or_step * n_heads * max_head_dim)?;
        let d_q = allocs.alloc_f32(&mut sess, max_prefill_or_step * n_heads * max_head_dim)?;
        let d_attn_out = allocs.alloc_f32(&mut sess, max_prefill_or_step * n_heads * max_head_dim)?;
        let d_k_raw = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_kv_heads * max_head_dim)?;
        let d_v_raw = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_kv_heads * max_head_dim)?;
        let d_k_new = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_kv_heads * max_head_dim)?;
        let d_v_new = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_kv_heads * max_head_dim)?;
        let d_gate = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_mlp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_mlp_inter)?;
        let max_lora_r = lora.map(|a| a.max_rank()).unwrap_or(1).max(1);
        let d_lora_z = allocs.alloc_f32(&mut sess, max_prefill_or_step * max_lora_r)?;

        // Ping-pong Q8_1 buffers (zero aliasing in fused dual_geglu_quant, ple_gate_mul_quant, & 3-tap fc_fuse!)
        let max_q8_k = (3 * d).max(max_mlp_inter).max(n_heads * max_head_dim).max(mtp_inter);
        let d_x_q = allocs.alloc_bytes(&mut sess, max_step_q * max_q8_k)?;
        let d_x_ds = allocs.alloc_bytes(&mut sess, max_step_q * (max_q8_k / 32) * 8)?;
        let d_x_q2 = allocs.alloc_bytes(&mut sess, max_step_q * max_q8_k)?;
        let d_x_ds2 = allocs.alloc_bytes(&mut sess, max_step_q * (max_q8_k / 32) * 8)?;

        let d_tok_ple = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, max_prefill_or_step * ple_total_dim)?) } else { None };
        let d_proj_ple = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, max_prefill_or_step * ple_total_dim)?) } else { None };
        let d_ple_out = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, max_prefill_or_step * ple_total_dim)?) } else { None };
        let d_ple_gate = if ple_d > 0 { Some(allocs.alloc_f32(&mut sess, max_prefill_or_step * ple_d)?) } else { None };

        let d_logits = allocs.alloc_f32(&mut sess, max_step_q * vocab)?;
        let mega_max_ctas = sess
            .mega_num_ctas(true, true)
            .max(sess.mega_num_ctas(true, false))
            .max(sess.mega_num_ctas(false, true))
            .max(sess.mega_num_ctas(false, false))
            .max(256);
        let d_arg_part_vals = allocs.alloc_f32(&mut sess, max_step_q * mega_max_ctas)?;
        let d_arg_part_ids = allocs.alloc_i32(&mut sess, max_step_q * mega_max_ctas)?;
        let d_arg_part_vals2 = allocs.alloc_f32(&mut sess, 2 * 256)?;
        let d_arg_part_ids2 = allocs.alloc_i32(&mut sess, 2 * 256)?;
        let d_step_meta = allocs.alloc_i32(&mut sess, 4)?;
        let d_step_tok_ids = allocs.alloc_i32(&mut sess, max_step_q.max(8))?;
        let d_verify_ids = allocs.alloc_i32(&mut sess, max_step_q.max(8))?;
        let d_out_pkt = allocs.alloc_i32(&mut sess, 12)?;
        let d_comp_meta = allocs.alloc_i32(&mut sess, 6)?;
        let d_bar_cnt = allocs.alloc_i32(&mut sess, 1)?;
        let d_bar_sense = allocs.alloc_i32(&mut sess, 1)?;
        sess.copy_h2d_i32(d_bar_cnt, &[0i32])?;
        sess.copy_h2d_i32(d_bar_sense, &[0i32])?;

        // EAGLE-3 VRAM buffers (RoPE, tiny KV cache, 3-layer taps, fused h, DFS branch states, & Tree-8 KV compaction tables)
        let mut d_e3_cos_all: *mut c_void = std::ptr::null_mut();
        let mut d_e3_sin_all: *mut c_void = std::ptr::null_mut();
        let mut d_e3_k_cache: *mut c_void = std::ptr::null_mut();
        let mut d_e3_v_cache: *mut c_void = std::ptr::null_mut();
        let mut d_e3_tap0: *mut c_void = std::ptr::null_mut();
        let mut d_e3_tap1: *mut c_void = std::ptr::null_mut();
        let mut d_e3_tap2: *mut c_void = std::ptr::null_mut();
        let mut d_e3_fused: *mut c_void = std::ptr::null_mut();
        let mut d_e3_h_n0: *mut c_void = std::ptr::null_mut();
        let mut d_e3_h_n1: *mut c_void = std::ptr::null_mut();
        let mut d_e3_h_n3: *mut c_void = std::ptr::null_mut();
        let mut d_e3_q_raw: *mut c_void = std::ptr::null_mut();
        let mut d_e3_q: *mut c_void = std::ptr::null_mut();
        let mut d_e3_k_raw: *mut c_void = std::ptr::null_mut();
        let mut d_e3_v_raw: *mut c_void = std::ptr::null_mut();
        let mut d_compact_k_ptrs: *mut c_void = std::ptr::null_mut();
        let mut d_compact_v_ptrs: *mut c_void = std::ptr::null_mut();
        let mut d_compact_strides: *mut c_void = std::ptr::null_mut();
        let mut n_compact_layers: usize = 0;

        if let Some(ref e3) = eagle3 {
            let (e3_cos, e3_sin) = build_rope_1d(max_total_kv, 0, e3.head_dim, e3.rope_theta, 1.0);
            d_e3_cos_all = allocs.alloc_f32(&mut sess, e3_cos.len())?;
            d_e3_sin_all = allocs.alloc_f32(&mut sess, e3_sin.len())?;
            sess.copy_h2d_f32(d_e3_cos_all, &e3_cos)?;
            sess.copy_h2d_f32(d_e3_sin_all, &e3_sin)?;
            let e3_kvs = e3.num_kv_heads * e3.head_dim;
            d_e3_k_cache = allocs.alloc_f32(&mut sess, max_total_kv * e3_kvs)?;
            d_e3_v_cache = allocs.alloc_f32(&mut sess, max_total_kv * e3_kvs)?;
            d_e3_tap0 = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
            d_e3_tap1 = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
            d_e3_tap2 = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
            d_e3_fused = allocs.alloc_f32(&mut sess, max_prefill_or_step * d)?;
            d_e3_h_n0 = allocs.alloc_f32(&mut sess, d)?;
            d_e3_h_n1 = allocs.alloc_f32(&mut sess, d)?;
            d_e3_h_n3 = allocs.alloc_f32(&mut sess, d)?;
            d_e3_q_raw = allocs.alloc_f32(&mut sess, max_step_q * e3.num_heads * e3.head_dim)?;
            d_e3_q = allocs.alloc_f32(&mut sess, max_step_q * e3.num_heads * e3.head_dim)?;
            d_e3_k_raw = allocs.alloc_f32(&mut sess, max_step_q * e3_kvs)?;
            d_e3_v_raw = allocs.alloc_f32(&mut sess, max_step_q * e3_kvs)?;

            if is_tree8 {
                let mut kp: Vec<u64> = Vec::new();
                let mut vp: Vec<u64> = Vec::new();
                let mut st: Vec<i32> = Vec::new();
                for ly in &layers {
                    if !ly.is_reused {
                        kp.push(ly.dk_buf as u64);
                        vp.push(ly.dv_buf as u64);
                        st.push((ly.kv_heads * ly.head_dim) as i32);
                    }
                }
                // Negative stride signals `dst_bias = 0` so EAGLE-3's KV cache compacts in the EXACT same launch!
                kp.push(d_e3_k_cache as u64);
                vp.push(d_e3_v_cache as u64);
                st.push(-(e3_kvs as i32));
                n_compact_layers = kp.len();
                let kp_bytes = unsafe { std::slice::from_raw_parts(kp.as_ptr() as *const u8, kp.len() * 8) };
                let vp_bytes = unsafe { std::slice::from_raw_parts(vp.as_ptr() as *const u8, vp.len() * 8) };
                d_compact_k_ptrs = allocs.alloc_bytes(&mut sess, kp_bytes.len())?;
                d_compact_v_ptrs = allocs.alloc_bytes(&mut sess, vp_bytes.len())?;
                d_compact_strides = allocs.alloc_i32(&mut sess, st.len())?;
                sess.copy_h2d_bytes(d_compact_k_ptrs, kp_bytes)?;
                sess.copy_h2d_bytes(d_compact_v_ptrs, vp_bytes)?;
                sess.copy_h2d_i32(d_compact_strides, &st)?;
            }
        }

        let d_loop_logits = if loop_gate_w.is_some() {
            Some(allocs.alloc_f32(&mut sess, max_step_q * d)?)
        } else {
            None
        };

        let d_mtp_h = allocs.alloc_f32(&mut sess, d)?;
        let d_mtp_z = allocs.alloc_f32(&mut sess, d)?;
        let d_mtp_gate = allocs.alloc_f32(&mut sess, mtp_inter)?;
        let d_mtp_up = allocs.alloc_f32(&mut sess, mtp_inter)?;
        let d_mtp_mlp = allocs.alloc_f32(&mut sess, d)?;

        // Pinned host staging buffer for zero-bounce async H2D/D2H (2 pipeline slots x 12 ints = 24, plus scratch)
        pinned_io = sess.alloc_pinned_i32(48)?;

        // 4. Prefill prompt tokens into VRAM KV cache (with zero-PCIe S1->S2 GPU prefix reuse on cold plan too!)
        let mut init_cached_e3_fused: Vec<f32> = Vec::new();
        let no_pfx_cache_cold = std::env::var("QUARTZ_NO_PREFIX_CACHE").ok().as_deref() == Some("1");
        let cold_reused_pfx = if !no_pfx_cache_cold
            && base_ctx.is_none()
            && prompt_embeds_override.is_none()
            && lora.is_none()
            && prompt_ids.len() >= 2
        {
            let lcp = crate::cuda_decoder::try_copy_gpu_prefix_kv_into_decode_plan(
                &mut sess,
                cuda as *const CudaBackend as usize,
                model,
                prompt_ids,
                &d_k_cache,
                &d_v_cache,
                16,
            )?;
            if lcp > 0 {
                if let Some(ref e3) = eagle3 {
                    let z_elems = lcp * e3.num_kv_heads * e3.head_dim;
                    if z_elems > 0 {
                        let zeros = vec![0.0f32; z_elems];
                        sess.copy_h2d_f32(d_e3_k_cache, &zeros)?;
                        sess.copy_h2d_f32(d_e3_v_cache, &zeros)?;
                    }
                }
            }
            lcp
        } else {
            0
        };
        let suffix_ids_cold = &prompt_ids[cold_reused_pfx..];
        let seq_q_cold = suffix_ids_cold.len();
        {
            let seq_q = seq_q_cold;
            let pos_offset = ctx_tokens + cold_reused_pfx;
            let tot_kv = pos_offset + seq_q;
            let prompt_i32: Vec<i32> = suffix_ids_cold.iter().map(|&t| t as i32).collect();
            let staged_on_gpu = gpu_embed.is_some() || gpu_ple.is_some();
            if staged_on_gpu {
                sess.copy_h2d_i32(d_q_raw, &prompt_i32)?;
            }
            if let Some(ov) = prompt_embeds_override {
                ensure!(ov.len() == seq_q * d, "prompt_embeds_override len mismatch");
                sess.copy_h2d_f32(d_hidden, ov)?;
            } else if let Some(emb) = gpu_embed {
                sess.gather_i8_rows_f32(d_q_raw, emb.d_i8, emb.d_sc, d_hidden, embed_scale, seq_q, d)?;
            } else {
                let mut host_embeds = vec![0.0f32; seq_q * d];
                for (t, &tid) in suffix_ids_cold.iter().enumerate() {
                    model.gather_row_f32(
                        "backbone.language_model.embed_tokens.weight",
                        tid as usize,
                        embed_scale,
                        &mut host_embeds[t * d..(t + 1) * d],
                    )?;
                }
                sess.copy_h2d_f32(d_hidden, &host_embeds)?;
            }

            if ple_d > 0 {
                let dt = d_tok_ple.unwrap();
                let dp = d_proj_ple.unwrap();
                let do_ = d_ple_out.unwrap();
                if let Some(pe) = gpu_ple {
                    sess.gather_i8_rows_f32(d_q_raw, pe.d_i8, pe.d_sc, dt, ple_embed_scale, seq_q, ple_total_dim)?;
                } else {
                    let mut host_ple = vec![0.0f32; seq_q * ple_total_dim];
                    for (t, &tid) in suffix_ids_cold.iter().enumerate() {
                        model.gather_row_f32(
                            "backbone.language_model.embed_tokens_per_layer.weight",
                            tid as usize,
                            ple_embed_scale,
                            &mut host_ple[t * ple_total_dim..(t + 1) * ple_total_dim],
                        )?;
                    }
                    sess.copy_h2d_f32(dt, &host_ple)?;
                }
                linear_device(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight", d_hidden, seq_q, dp)?;
                sess.ple_init_scale_norm_combine(dp, d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), seq_q * num_layers, ple_d, eps)?;
            }

            let d_cos_sl = unsafe { (d_cos_sl_all as *const f32).add(pos_offset * sliding_hd) as *const c_void };
            let d_sin_sl = unsafe { (d_sin_sl_all as *const f32).add(pos_offset * sliding_hd) as *const c_void };
            let d_cos_fu = unsafe { (d_cos_fu_all as *const f32).add(pos_offset * full_hd) as *const c_void };
            let d_sin_fu = unsafe { (d_sin_fu_all as *const f32).add(pos_offset * full_hd) as *const c_void };

            for li in 0..num_layers {
                let pfx = format!("backbone.language_model.layers.{li}");
                let ly = &layers[li];
                let (d_cos, d_sin) = if ly.is_sliding { (d_cos_sl, d_sin_sl) } else { (d_cos_fu, d_sin_fu) };
                sess.rms_norm(d_hidden, Some(ly.in_ln), d_normed, seq_q, d, eps)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_q, d_q_raw)?;
                apply_lora_prefill(&mut sess, ly.q_lora, d_normed, d_lora_z, d_q_raw, seq_q)?;
                sess.rms_norm(d_q_raw, Some(ly.q_nw), d_q, seq_q * n_heads, ly.head_dim, eps)?;
                sess.apply_rope_1d(d_q, d_cos, d_sin, seq_q, n_heads, ly.head_dim)?;

                if !ly.is_reused {
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_q, d_k_raw)?;
                    apply_lora_prefill(&mut sess, ly.k_lora, d_normed, d_lora_z, d_k_raw, seq_q)?;
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.v_proj.weight"), d_normed, seq_q, d_v_raw)?;
                    apply_lora_prefill(&mut sess, ly.v_lora, d_normed, d_lora_z, d_v_raw, seq_q)?;
                    sess.rms_norm(d_k_raw, Some(ly.k_nw), d_k_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                    sess.apply_rope_1d(d_k_new, d_cos, d_sin, seq_q, ly.kv_heads, ly.head_dim)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                    let stride = ly.kv_heads * ly.head_dim;
                    let dk_dst = unsafe { (ly.dk_buf as *mut f32).add(pos_offset * stride) as *mut c_void };
                    let dv_dst = unsafe { (ly.dv_buf as *mut f32).add(pos_offset * stride) as *mut c_void };
                    sess.copy_d2d_f32(dk_dst, d_k_new, seq_q * stride)?;
                    sess.copy_d2d_f32(dv_dst, d_v_new, seq_q * stride)?;
                }

                let sw = if ly.is_sliding { sliding_window } else { 0 };
                sess.causal_gqa_attn(
                    d_q,
                    ly.dk_buf as *const c_void,
                    ly.dv_buf as *const c_void,
                    d_attn_out,
                    seq_q,
                    tot_kv,
                    pos_offset,
                    n_heads,
                    ly.eff_kvh,
                    ly.head_dim,
                    sw,
                )?;

                linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_q, d_proj_tmp)?;
                apply_lora_prefill(&mut sess, ly.o_lora, d_attn_out, d_lora_z, d_proj_tmp, seq_q)?;
                sess.rms_norm(d_proj_tmp, Some(ly.pa_ln), d_normed, seq_q, d, eps)?;
                sess.residual_add(d_hidden, d_normed, seq_q * d)?;

                sess.rms_norm(d_hidden, Some(ly.pf_ln), d_normed, seq_q, d, eps)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_q, d_gate)?;
                apply_lora_prefill(&mut sess, ly.gate_lora, d_normed, d_lora_z, d_gate, seq_q)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_q, d_up)?;
                apply_lora_prefill(&mut sess, ly.up_lora, d_normed, d_lora_z, d_up, seq_q)?;
                sess.geglu_tanh_inplace(d_gate, d_up, seq_q * ly.mlp_inter)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_q, d_proj_tmp)?;
                apply_lora_prefill(&mut sess, ly.down_lora, d_gate, d_lora_z, d_proj_tmp, seq_q)?;
                sess.rms_norm(d_proj_tmp, Some(ly.pff_ln), d_normed, seq_q, d, eps)?;
                sess.residual_add(d_hidden, d_normed, seq_q * d)?;

                if let (Some(d_ple), Some(d_pg), Some(pple_ln)) = (d_ple_out, d_ple_gate, ly.pple_ln) {
                    linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_q, d_pg)?;
                    sess.ple_gate_mul_inplace(d_pg, d_ple, seq_q, num_layers, li, ple_d)?;
                    linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_q, d_proj_tmp)?;
                    sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, seq_q, d, eps)?;
                } else if (ly.layer_scalar - 1.0).abs() > 1e-7 {
                    sess.scale_inplace(d_hidden, ly.layer_scalar, seq_q * d)?;
                }
                if let Some(ref e3) = eagle3 {
                    if li == e3.tap_layers[0] {
                        sess.copy_d2d_f32(d_e3_tap0, d_hidden, seq_q * d)?;
                    }
                    if li == e3.tap_layers[1] {
                        sess.copy_d2d_f32(d_e3_tap1, d_hidden, seq_q * d)?;
                    }
                    if li == e3.tap_layers[2] {
                        sess.copy_d2d_f32(d_e3_tap2, d_hidden, seq_q * d)?;
                    }
                }
            }

            sess.rms_norm(d_hidden, Some(d_fin_ln), d_normed, seq_q, d, eps)?;

            // Prefill EAGLE-3 fused hiddens [0..P] & exact teacher-forced KV cache [0..P-2]!
            if let Some(ref e3) = eagle3 {
                let emb = gpu_embed.unwrap();
                let mut offset = 0usize;
                while offset < seq_q {
                    let chunk = (seq_q - offset).min(max_step_q);
                    let t0p = unsafe { (d_e3_tap0 as *const f32).add(offset * d) as *const c_void };
                    let t1p = unsafe { (d_e3_tap1 as *const f32).add(offset * d) as *const c_void };
                    let t2p = unsafe { (d_e3_tap2 as *const f32).add(offset * d) as *const c_void };
                    let fp = unsafe { (d_e3_fused as *mut f32).add(offset * d) as *mut c_void };
                    sess.eagle3_fuse_taps_quant(
                        t0p, t1p, t2p, e3.tap_norms[0], e3.tap_norms[1], e3.tap_norms[2],
                        d_x_q, d_x_ds, chunk, d, eps,
                    )?;
                    dispatch_dp4a_linear(&mut sess, e3.fc_fuse, None, d_x_q, d_x_ds, fp, chunk)?;
                    offset += chunk;
                }
                if cache_key.is_some() && cold_reused_pfx == 0 && base_ctx.is_none() && prompt_embeds_override.is_none() {
                    let mut h_fused = vec![0.0f32; seq_q * d];
                    sess.copy_d2h_f32(&mut h_fused, d_e3_fused)?;
                    init_cached_e3_fused = h_fused;
                }
                // Populate exact teacher-forced `d_e3_k_cache / d_e3_v_cache` in chunks of `max_step_q`!
                let n_pref_edges = seq_q.saturating_sub(1);
                let mut eoff = 0usize;
                while eoff < n_pref_edges {
                    let chunk = (n_pref_edges - eoff).min(max_step_q.saturating_sub(1).max(1));
                    let abs_e = cold_reused_pfx + eoff;
                    let mut chunk_toks = [0i32; 8];
                    for c in 0..=chunk {
                        chunk_toks[c] = prompt_ids[abs_e + c] as i32;
                    }
                    sess.copy_h2d_i32(d_step_tok_ids, &chunk_toks[..=chunk])?;
                    sess.copy_h2d_i32(d_step_meta, &[abs_e as i32, (abs_e + chunk) as i32, 0, 0])?;
                    let hf_p = unsafe { (d_e3_fused as *const f32).add(eoff * d) as *const c_void };
                    sess.eagle3_cat_norm_quant_edges(
                        hf_p, d_step_tok_ids, emb.d_i8, emb.d_sc, embed_scale,
                        e3.h_nw, e3.e_nw, d_x_q, d_x_ds, 0, chunk, d, eps,
                    )?;
                    dispatch_dp4a_linear(&mut sess, e3.fusion_proj, None, d_x_q, d_x_ds, d_proj_tmp, chunk)?;
                    sess.rms_norm_quant_q8_1(d_proj_tmp, Some(e3.attn_nw), None, d_x_q, d_x_ds, chunk, d, eps)?;
                    dispatch_dp4a_linear(&mut sess, e3.k_proj, None, d_x_q, d_x_ds, d_e3_k_raw, chunk)?;
                    dispatch_dp4a_linear(&mut sess, e3.v_proj, None, d_x_q, d_x_ds, d_e3_v_raw, chunk)?;
                    sess.eagle3_kv_write_dyn(
                        std::ptr::null(), d_e3_k_raw, d_e3_v_raw, std::ptr::null(), e3.k_nw,
                        d_e3_cos_all, d_e3_sin_all, std::ptr::null_mut(),
                        d_e3_k_cache, d_e3_v_cache, d_step_meta,
                        0, 0, chunk, e3.num_heads, e3.num_kv_heads, e3.head_dim, eps,
                    )?;
                    eoff += chunk;
                }
            }
        }

        let mut cur_kv_len = ctx_tokens + prompt_ids.len();

        // Project ONLY the last prompt token hidden state using fast `__dp4a` `lm_head` + 2-stage argmax!
        let last_prompt_idx = seq_q_cold - 1;
        let d_last_prompt_h = unsafe { (d_normed as *const f32).add(last_prompt_idx * d) as *const c_void };
        sess.quant_f32_to_q8_1(d_last_prompt_h, d_x_q, d_x_ds, d)?;
        dispatch_dp4a_linear(&mut sess, lm_head_w, Some(d_last_prompt_h), d_x_q, d_x_ds, d_logits, 1)?;
        sess.argmax_rows_2stage(d_logits, d_arg_part_vals, d_arg_part_ids, d_verify_ids, 0, 1, vocab)?;

        let mut host_ids = vec![0i32; max_step_q.max(8)];
        let mut host_drafts = vec![0i32; max_step_q.max(1)];
        sess.copy_d2h_i32(&mut host_ids[..1], d_verify_ids)?;
        let mut cur_tok = host_ids[0].max(0) as u32;
        let mut prev_h_idx = last_prompt_idx;

        // 5. Build 1-Launch Persistent Cooperative Megakernel (or Mega-Fused fallback)
        let has_extra_loop_top = eff_loops > 1 && betas.first().copied().unwrap_or(0.0).abs() >= 1e-7;

        let mega_setup: Option<(bool, MegaDecodeArgs)> = {
            let allow_mega = std::env::var("QUARTZ_MEGAKERNEL").map(|v| v == "1").unwrap_or(false)
                && !has_extra_loop_top
                && eagle3.is_none()
                && n_step <= 4
                && d % 32 == 0
                && (ple_d == 0 || ple_d % 32 == 0);
            let want_q4 = match lm_head_w {
                GpuWeight::Q4_0 { .. } => Some(true),
                GpuWeight::Int8 { .. } => Some(false),
                _ => None,
            };
            let w_ptrs = |w: GpuWeight, is_q4: bool| -> Option<(u64, u64)> {
                match (w, is_q4) {
                    (GpuWeight::Q4_0 { d_pk, d_sc, k, .. }, true) if k % 32 == 0 => Some((d_pk as u64, d_sc as u64)),
                    (GpuWeight::Int8 { d_q8, d_sc, k, .. }, false) if k % 32 == 0 => Some((d_q8 as u64, d_sc as u64)),
                    _ => None,
                }
            };
            if let (true, Some(is_q4)) = (allow_mega, want_q4) {
                if sess.mega_num_ctas(is_q4, n_step == 1) > 0 {
                    let mut ok = true;
                    let mut layer_descs: Vec<MegaLayerDesc> = Vec::with_capacity(num_layers);
                    for ly in &layers {
                        let q = w_ptrs(ly.q_proj, is_q4);
                        let k = if !ly.is_reused { ly.k_proj.and_then(|w| w_ptrs(w, is_q4)) } else { Some((0, 0)) };
                        let v = if !ly.is_reused { ly.v_proj.and_then(|w| w_ptrs(w, is_q4)) } else { Some((0, 0)) };
                        let o = w_ptrs(ly.o_proj, is_q4);
                        let g = w_ptrs(ly.gate_proj, is_q4);
                        let u = w_ptrs(ly.up_proj, is_q4);
                        let dp = w_ptrs(ly.down_proj, is_q4);
                        let pg = if let Some(w) = ly.ple_gate { w_ptrs(w, is_q4) } else { Some((0, 0)) };
                        let pp = if let Some(w) = ly.ple_proj { w_ptrs(w, is_q4) } else { Some((0, 0)) };
                        if let (Some(q), Some(k), Some(v), Some(o), Some(g), Some(u), Some(dp), Some(pg), Some(pp)) =
                            (q, k, v, o, g, u, dp, pg, pp)
                        {
                            if ly.mlp_inter % 32 != 0 || ly.head_dim > 512 || ly.head_dim % 32 != 0 {
                                ok = false;
                                break;
                            }
                            layer_descs.push(MegaLayerDesc {
                                q_pk: q.0, q_sc: q.1,
                                k_pk: k.0, k_sc: k.1,
                                v_pk: v.0, v_sc: v.1,
                                o_pk: o.0, o_sc: o.1,
                                g_pk: g.0, g_sc: g.1,
                                u_pk: u.0, u_sc: u.1,
                                d_pk: dp.0, d_sc: dp.1,
                                pg_pk: pg.0, pg_sc: pg.1,
                                pp_pk: pp.0, pp_sc: pp.1,
                                in_ln: ly.in_ln as u64,
                                q_nw: ly.q_nw as u64,
                                k_nw: ly.k_nw as u64,
                                pa_ln: ly.pa_ln as u64,
                                pf_ln: ly.pf_ln as u64,
                                pff_ln: ly.pff_ln as u64,
                                pple_ln: ly.pple_ln.map(|p| p as u64).unwrap_or(0),
                                k_cache: ly.dk_buf as u64,
                                v_cache: ly.dv_buf as u64,
                                layer_scalar: ly.layer_scalar,
                                is_sliding: if ly.is_sliding { 1 } else { 0 },
                                head_dim: ly.head_dim as i32,
                                kv_heads: ly.kv_heads as i32,
                                eff_kvh: ly.eff_kvh as i32,
                                is_reused: if ly.is_reused { 1 } else { 0 },
                                mlp_inter: ly.mlp_inter as i32,
                                _pad: 0,
                            });
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    let mut mtp_descs: Vec<MegaMtpHeadDesc> = Vec::with_capacity(mtp_heads.len());
                    if ok {
                        for hd in &mtp_heads {
                            let f = w_ptrs(hd.fusion_proj, is_q4);
                            let g = w_ptrs(hd.gate_proj, is_q4);
                            let u = w_ptrs(hd.up_proj, is_q4);
                            let dp = w_ptrs(hd.down_proj, is_q4);
                            if let (Some(f), Some(g), Some(u), Some(dp)) = (f, g, u, dp) {
                                let mi = hd.gate_proj.out_dim();
                                if mi % 32 != 0 {
                                    ok = false;
                                    break;
                                }
                                mtp_descs.push(MegaMtpHeadDesc {
                                    h_nw: hd.h_nw as u64,
                                    e_nw: hd.e_nw as u64,
                                    f_pk: f.0, f_sc: f.1,
                                    mlp_nw: hd.mlp_nw as u64,
                                    g_pk: g.0, g_sc: g.1,
                                    u_pk: u.0, u_sc: u.1,
                                    d_pk: dp.0, d_sc: dp.1,
                                    fin_nw: hd.final_nw as u64,
                                    mlp_inter: mi as i32,
                                    _pad: 0,
                                });
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    let ple_proj_ptrs = if ple_d > 0 {
                        match ple_model_proj {
                            Some(GpuWeight::F16 { d_b, .. }) => Some((d_b as u64, 0u64)),
                            Some(w) => w_ptrs(w, is_q4),
                            None => None,
                        }
                    } else {
                        Some((0u64, 0u64))
                    };
                    let lm_ptrs = w_ptrs(lm_head_w, is_q4);
                    let sl_ptrs = match lm_head_short {
                        Some((w, d_ids)) => w_ptrs(w, is_q4).map(|(p, s)| (p, s, d_ids as u64, w.out_dim() as i32)),
                        None => Some((0, 0, 0, 0)),
                    };
                    if ok {
                        if let (Some((pp_pk, pp_sc)), Some((lm_pk, lm_sc)), Some((sl_pk, sl_sc, sl_ids, sl_v))) =
                            (ple_proj_ptrs, lm_ptrs, sl_ptrs)
                        {
                            let ly_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    layer_descs.as_ptr() as *const u8,
                                    layer_descs.len() * std::mem::size_of::<MegaLayerDesc>(),
                                )
                            };
                            let d_mega_layers = allocs.alloc_bytes(&mut sess, ly_bytes.len())?;
                            sess.copy_h2d_bytes(d_mega_layers, ly_bytes)?;
                            let d_mega_mtp = if !mtp_descs.is_empty() {
                                let mb = unsafe {
                                    std::slice::from_raw_parts(
                                        mtp_descs.as_ptr() as *const u8,
                                        mtp_descs.len() * std::mem::size_of::<MegaMtpHeadDesc>(),
                                    )
                                };
                                let p = allocs.alloc_bytes(&mut sess, mb.len())?;
                                sess.copy_h2d_bytes(p, mb)?;
                                p as u64
                            } else {
                                0u64
                            };
                            let emb = gpu_embed.unwrap();
                            let (ple_i8_p, ple_sc_p) = gpu_ple.map(|p| (p.d_i8 as u64, p.d_sc as u64)).unwrap_or((0, 0));
                            let (out_ids_p, auto_inc_i) = if mtp_k == 0 {
                                (d_step_tok_ids as u64, 1i32)
                            } else {
                                (d_verify_ids as u64, 0i32)
                            };
                            Some((
                                is_q4,
                                MegaDecodeArgs {
                                    layers: d_mega_layers as u64,
                                    mtp_heads: d_mega_mtp,
                                    emb_i8: emb.d_i8 as u64,
                                    emb_sc: emb.d_sc as u64,
                                    ple_i8: ple_i8_p,
                                    ple_sc: ple_sc_p,
                                    ple_proj_pk: pp_pk,
                                    ple_proj_sc: pp_sc,
                                    ple_nw: d_ple_nw.map(|p| p as u64).unwrap_or(0),
                                    fin_ln: d_fin_ln as u64,
                                    lm_pk,
                                    lm_sc,
                                    lm_short_pk: sl_pk,
                                    lm_short_sc: sl_sc,
                                    shortlist_ids: sl_ids,
                                    cos_sl_all: d_cos_sl_all as u64,
                                    sin_sl_all: d_sin_sl_all as u64,
                                    cos_fu_all: d_cos_fu_all as u64,
                                    sin_fu_all: d_sin_fu_all as u64,
                                    d_hidden: d_hidden as u64,
                                    d_normed: d_normed as u64,
                                    d_proj_tmp: d_proj_tmp as u64,
                                    d_q_raw: d_q_raw as u64,
                                    d_k_raw: d_k_raw as u64,
                                    d_v_raw: d_v_raw as u64,
                                    d_gate: d_gate as u64,
                                    d_tok_ple: d_tok_ple.map(|p| p as u64).unwrap_or(0),
                                    d_proj_ple: d_proj_ple.map(|p| p as u64).unwrap_or(0),
                                    d_ple_out: d_ple_out.map(|p| p as u64).unwrap_or(0),
                                    d_x_q: d_x_q as u64,
                                    d_x_ds: d_x_ds as u64,
                                    d_x_q2: d_x_q2 as u64,
                                    d_x_ds2: d_x_ds2 as u64,
                                    d_mtp_h: d_mtp_h as u64,
                                    d_mtp_z: d_mtp_z as u64,
                                    d_mtp_mlp: d_mtp_mlp as u64,
                                    d_step_tok_ids: d_step_tok_ids as u64,
                                    d_step_meta: d_step_meta as u64,
                                    d_out_ids: out_ids_p,
                                    d_part_vals: d_arg_part_vals as u64,
                                    d_part_ids: d_arg_part_ids as u64,
                                    d_bar_cnt: d_bar_cnt as u64,
                                    d_bar_sense: d_bar_sense as u64,
                                    num_layers: num_layers as i32,
                                    n_heads: n_heads as i32,
                                    d: d as i32,
                                    ple_d: ple_d as i32,
                                    sliding_window: sliding_window as i32,
                                    vocab: vocab as i32,
                                    shortlist_v: sl_v,
                                    mtp_k: mtp_k as i32,
                                    n_step: n_step as i32,
                                    auto_inc: auto_inc_i,
                                    embed_scale,
                                    ple_embed_scale,
                                    model_proj_scale: (d as f32).powf(-0.5),
                                    eps,
                                },
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        let use_graphs = all_graph_ready
            && sess.supports_graphs()
            && std::env::var("QUARTZ_NO_CUDA_GRAPHS").map(|v| v != "1").unwrap_or(true);

        let emit_decode_step = |sess: &mut CudaSession<'_>, stream_for_d2d: *mut c_void, n_step: usize| -> Result<()> {
            if let Some((is_q4, ref margs)) = mega_setup {
                if std::env::var("QUARTZ_DEBUG_MEGA").map(|v| v == "1").unwrap_or(false) {
                    eprintln!("[quartz-mega] launching is_q4={is_q4} n_step={n_step} ple_proj_sc={:#x} layers={} vocab={}", margs.ple_proj_sc, margs.num_layers, margs.vocab);
                }
                return sess.launch_decode_megakernel(is_q4, n_step == 1, margs);
            }
            let emb = gpu_embed.unwrap();

            // 5a. Optional EAGLE-3 (Linear K or Deep Tree-8) OR V2 MTP K-step draft chain entirely on GPU!
            let draft_top1_into = |sess: &mut CudaSession<'_>, d_h_f32: *const c_void, dst_slot: usize| -> Result<()> {
                if let Some((sl_w, d_sl_ids)) = lm_head_short {
                    match sl_w {
                        GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => {
                            sess.launch_lm_head_argmax_q4_0_dp4a(d_x_q, d_x_ds, d_pk, d_sc, d_arg_part_vals, d_arg_part_ids, 1, n, kw, false)?;
                            sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, d_sl_ids, d_step_tok_ids, dst_slot, 1)?;
                        }
                        GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => {
                            sess.launch_lm_head_argmax_q8_dp4a(d_x_q, d_x_ds, d_q8, d_sc, d_arg_part_vals, d_arg_part_ids, 1, n, kw, false)?;
                            sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, d_sl_ids, d_step_tok_ids, dst_slot, 1)?;
                        }
                        _ => {
                            dispatch_dp4a_linear(sess, lm_head_w, Some(d_h_f32), d_x_q, d_x_ds, d_logits, 1)?;
                            sess.argmax_rows_2stage(d_logits, d_arg_part_vals, d_arg_part_ids, d_step_tok_ids, dst_slot, 1, vocab)?;
                        }
                    }
                } else {
                    match lm_head_w {
                        GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => {
                            sess.launch_lm_head_argmax_q4_0_dp4a(d_x_q, d_x_ds, d_pk, d_sc, d_arg_part_vals, d_arg_part_ids, 1, n, kw, true)?;
                            sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, std::ptr::null(), d_step_tok_ids, dst_slot, 1)?;
                        }
                        GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => {
                            sess.launch_lm_head_argmax_q8_dp4a(d_x_q, d_x_ds, d_q8, d_sc, d_arg_part_vals, d_arg_part_ids, 1, n, kw, true)?;
                            sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, std::ptr::null(), d_step_tok_ids, dst_slot, 1)?;
                        }
                        _ => {
                            dispatch_dp4a_linear(sess, lm_head_w, Some(d_h_f32), d_x_q, d_x_ds, d_logits, 1)?;
                            sess.argmax_rows_2stage(d_logits, d_arg_part_vals, d_arg_part_ids, d_step_tok_ids, dst_slot, 1, vocab)?;
                        }
                    }
                }
                Ok(())
            };

            let draft_top2_into = |sess: &mut CudaSession<'_>, dst_slot0: i32, dst_slot1: i32| -> Result<()> {
                if let Some((sl_w, d_sl_ids)) = lm_head_short {
                    match sl_w {
                        GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => {
                            return sess.launch_lm_head_top2_shortlist_q4_0(
                                d_x_q, d_x_ds, d_pk, d_sc,
                                d_arg_part_vals, d_arg_part_ids, d_arg_part_vals2, d_arg_part_ids2,
                                d_sl_ids, d_step_tok_ids, dst_slot0, dst_slot1, -1, 1, n, kw,
                            );
                        }
                        GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => {
                            return sess.launch_lm_head_top2_shortlist_q8(
                                d_x_q, d_x_ds, d_q8, d_sc,
                                d_arg_part_vals, d_arg_part_ids, d_arg_part_vals2, d_arg_part_ids2,
                                d_sl_ids, d_step_tok_ids, dst_slot0, dst_slot1, -1, 1, n, kw,
                            );
                        }
                        _ => {}
                    }
                }
                match lm_head_w {
                    GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => sess.launch_lm_head_top2_shortlist_q4_0(
                        d_x_q, d_x_ds, d_pk, d_sc,
                        d_arg_part_vals, d_arg_part_ids, d_arg_part_vals2, d_arg_part_ids2,
                        std::ptr::null(), d_step_tok_ids, dst_slot0, dst_slot1, -1, 1, n, kw,
                    ),
                    GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => sess.launch_lm_head_top2_shortlist_q8(
                        d_x_q, d_x_ds, d_q8, d_sc,
                        d_arg_part_vals, d_arg_part_ids, d_arg_part_vals2, d_arg_part_ids2,
                        std::ptr::null(), d_step_tok_ids, dst_slot0, dst_slot1, -1, 1, n, kw,
                    ),
                    _ => anyhow::bail!("Tree-8 top2 requires Q4_0 or Int8 lm_head"),
                }
            };

            if let Some(ref e3) = eagle3 {
                let run_e3_step = |sess: &mut CudaSession<'_>,
                                   d_h_in: *const c_void,
                                   tok_slot: usize,
                                   pos_off: i32,
                                   d_h_out: *mut c_void|
                 -> Result<()> {
                    sess.mtp_cat_norm_quant_q8_1(
                        d_h_in, d_step_tok_ids, tok_slot, emb.d_i8, emb.d_sc, embed_scale,
                        e3.h_nw, e3.e_nw, d_x_q, d_x_ds, d, eps,
                    )?;
                    dispatch_dp4a_linear(sess, e3.fusion_proj, None, d_x_q, d_x_ds, d_mtp_z, 1)?;
                    sess.rms_norm_quant_q8_1(d_mtp_z, Some(e3.attn_nw), None, d_x_q, d_x_ds, 1, d, eps)?;
                    dispatch_dp4a_qkv(
                        sess, e3.q_proj, e3.k_proj, e3.v_proj, None, d_x_q, d_x_ds,
                        d_e3_q_raw, d_e3_k_raw, d_e3_v_raw, 1,
                    )?;
                    sess.eagle3_kv_write_dyn(
                        d_e3_q_raw, d_e3_k_raw, d_e3_v_raw, e3.q_nw, e3.k_nw,
                        d_e3_cos_all, d_e3_sin_all, d_e3_q, d_e3_k_cache, d_e3_v_cache,
                        d_step_meta, pos_off, 0, 1, e3.num_heads, e3.num_kv_heads, e3.head_dim, eps,
                    )?;
                    sess.eagle3_attn_quant_dyn(
                        d_e3_q, d_e3_k_cache, d_e3_v_cache, d_x_q, d_x_ds,
                        d_step_meta, pos_off, e3.num_heads, e3.num_kv_heads, e3.head_dim,
                    )?;
                    dispatch_dp4a_linear(sess, e3.o_proj, None, d_x_q, d_x_ds, d_mtp_mlp, 1)?;
                    sess.residual_add(d_mtp_z, d_mtp_mlp, d)?;
                    sess.rms_norm_quant_q8_1(d_mtp_z, Some(e3.mlp_nw), None, d_x_q, d_x_ds, 1, d, eps)?;
                    dispatch_dp4a_dual_geglu_quant(
                        sess, e3.gate_proj, e3.up_proj, None, d_x_q, d_x_ds,
                        d_x_q2, d_x_ds2, d_mtp_gate, d_mtp_up, 1,
                    )?;
                    dispatch_dp4a_linear(sess, e3.down_proj, None, d_x_q2, d_x_ds2, d_mtp_mlp, 1)?;
                    sess.residual_add(d_mtp_z, d_mtp_mlp, d)?;
                    sess.rms_norm_quant_q8_1(d_mtp_z, Some(e3.final_nw), Some(d_h_out), d_x_q, d_x_ds, 1, d, eps)?;
                    Ok(())
                };

                // Load root fused hidden `d_e3_fused[step_meta[2]]` -> `d_mtp_h`!
                sess.copy_row_dyn_f32(d_e3_fused, d_mtp_h, d_step_meta, 2, d)?;
                match spec_mode {
                    CudaSpecMode::Eagle3Linear(e3_k) => {
                        for s in 0..e3_k {
                            run_e3_step(sess, d_mtp_h, s, (s as i32) - 1, d_mtp_h)?;
                            draft_top1_into(sess, d_mtp_h, s + 1)?;
                        }
                    }
                    CudaSpecMode::Eagle3Tree8 => {
                        // 5-call DFS Deep 8-Node Tree (`0->{1,2}; 1->{3,4}; 2->{5}; 3->{6}; 6->{7}`)!
                        // Call 1: node 0 -> (n1, n2)
                        run_e3_step(sess, d_mtp_h, 0, -1, d_e3_h_n0)?;
                        draft_top2_into(sess, 1, 2)?;
                        // Call 2: node 2 (right branch FIRST!) -> n5
                        run_e3_step(sess, d_e3_h_n0, 2, 0, d_mtp_h)?;
                        draft_top1_into(sess, d_mtp_h, 5)?;
                        // Call 3: node 1 (left branch overwrites slot kv0!) -> (n3, n4)
                        run_e3_step(sess, d_e3_h_n0, 1, 0, d_e3_h_n1)?;
                        draft_top2_into(sess, 3, 4)?;
                        // Call 4: node 3 -> n6
                        run_e3_step(sess, d_e3_h_n1, 3, 1, d_e3_h_n3)?;
                        draft_top1_into(sess, d_e3_h_n3, 6)?;
                        // Call 5: node 6 -> n7
                        run_e3_step(sess, d_e3_h_n3, 6, 2, d_mtp_h)?;
                        draft_top1_into(sess, d_mtp_h, 7)?;
                    }
                    _ => {}
                }
            } else if mtp_k > 0 {
                sess.copy_row_dyn_f32(d_normed, d_mtp_h, d_step_meta, 2, d)?;
                for (k, hd) in mtp_heads.iter().enumerate() {
                    sess.mtp_cat_norm_quant_q8_1(
                        d_mtp_h, d_step_tok_ids, k, emb.d_i8, emb.d_sc, embed_scale,
                        hd.h_nw, hd.e_nw, d_x_q, d_x_ds, d, eps,
                    )?;
                    dispatch_dp4a_linear(sess, hd.fusion_proj, None, d_x_q, d_x_ds, d_mtp_z, 1)?;
                    sess.rms_norm_quant_q8_1(d_mtp_z, Some(hd.mlp_nw), None, d_x_q, d_x_ds, 1, d, eps)?;
                    dispatch_dp4a_dual_geglu_quant(
                        sess, hd.gate_proj, hd.up_proj, None, d_x_q, d_x_ds,
                        d_x_q2, d_x_ds2, d_mtp_gate, d_mtp_up, 1,
                    )?;
                    dispatch_dp4a_linear(sess, hd.down_proj, None, d_x_q2, d_x_ds2, d_mtp_mlp, 1)?;
                    sess.residual_add(d_mtp_z, d_mtp_mlp, d)?;
                    sess.rms_norm_quant_q8_1(d_mtp_z, Some(hd.final_nw), Some(d_mtp_h), d_x_q, d_x_ds, 1, d, eps)?;
                    draft_top1_into(sess, d_mtp_h, k + 1)?;
                }
            }

            // 5b. Gather embeddings + PLE for all `n_step` tokens directly on GPU!
            sess.gather_i8_rows_f32(d_step_tok_ids, emb.d_i8, emb.d_sc, d_hidden, embed_scale, n_step, d)?;
            if ple_d > 0 {
                let pe = gpu_ple.unwrap();
                let dt = d_tok_ple.unwrap();
                let dp = d_proj_ple.unwrap();
                let do_ = d_ple_out.unwrap();
                let pw = ple_model_proj.unwrap();
                sess.gather_i8_rows_f32(d_step_tok_ids, pe.d_i8, pe.d_sc, dt, ple_embed_scale, n_step, ple_total_dim)?;
                if !matches!(pw, GpuWeight::F16 { .. }) {
                    sess.quant_f32_to_q8_1(d_hidden, d_x_q, d_x_ds, n_step * d)?;
                }
                dispatch_dp4a_linear(sess, pw, Some(d_hidden), d_x_q, d_x_ds, dp, n_step)?;
                sess.ple_init_scale_norm_combine(
                    dp,
                    d_ple_nw.unwrap(),
                    dt,
                    do_,
                    (d as f32).powf(-0.5),
                    n_step * num_layers,
                    ple_d,
                    eps,
                )?;
            }

            // Initial layer-0 input_layernorm + Q8_1 quant (every subsequent layer fuses it at the end of the previous layer!)
            sess.rms_norm_quant_q8_1(d_hidden, Some(layers[0].in_ln), None, d_x_q, d_x_ds, n_step, d, eps)?;

            // 5c. Mega-Fused Layer Closure: ONLY 10 KERNELS PER LAYER for seq_q == 1!
            //     Assumes `(d_x_q, d_x_ds)` ALREADY contains `RMSNorm(d_hidden, layers[li].in_ln)`!
            //     If `next_norm_w` is Some((w_next, out_f32_opt)), fuses next layer's input_layernorm (or final norm)!
            let run_layer_mega = |sess: &mut CudaSession<'_>,
                                  li: usize,
                                  write_kv: bool,
                                  next_norm: Option<(*const c_void, Option<*mut c_void>)>|
             -> Result<()> {
                let ly = &layers[li];
                let (d_cos_all, d_sin_all) = if ly.is_sliding {
                    (d_cos_sl_all as *const c_void, d_sin_sl_all as *const c_void)
                } else {
                    (d_cos_fu_all as *const c_void, d_sin_fu_all as *const c_void)
                };

                // 1. QKV (or Q-only if KV-reused)
                let do_kv = !ly.is_reused && write_kv;
                if do_kv {
                    dispatch_dp4a_qkv(
                        sess,
                        ly.q_proj,
                        ly.k_proj.unwrap(),
                        ly.v_proj.unwrap(),
                        None,
                        d_x_q,
                        d_x_ds,
                        d_q_raw,
                        d_k_raw,
                        d_v_raw,
                        n_step,
                    )?;
                    apply_lora_decode(sess, ly.q_lora, d_x_q, d_x_ds, d_lora_z, d_q_raw, n_step)?;
                    apply_lora_decode(sess, ly.k_lora, d_x_q, d_x_ds, d_lora_z, d_k_raw, n_step)?;
                    apply_lora_decode(sess, ly.v_lora, d_x_q, d_x_ds, d_lora_z, d_v_raw, n_step)?;
                } else {
                    dispatch_dp4a_linear(sess, ly.q_proj, None, d_x_q, d_x_ds, d_q_raw, n_step)?;
                    apply_lora_decode(sess, ly.q_lora, d_x_q, d_x_ds, d_lora_z, d_q_raw, n_step)?;
                }

                // 2. Mega-Fused Attention:
                //    - If is_tree8: Deep 8-Node Tree RoPE + KV write + Tree-Masked GQA + Q8_1!
                //    - Else if !do_kv || n_step == 1: single fused kernel!
                //    - Else: qk_norm_rope_kv_write + causal_gqa_attn_dyn_quant
                let sw = if ly.is_sliding { sliding_window } else { 0 };
                if is_tree8 {
                    sess.tree8_qk_norm_rope_kv_write(
                        d_q_raw,
                        d_k_raw,
                        d_v_raw,
                        ly.q_nw,
                        ly.k_nw,
                        d_cos_all,
                        d_sin_all,
                        ly.dk_buf,
                        ly.dv_buf,
                        d_step_meta,
                        n_heads,
                        if do_kv { ly.kv_heads } else { 0 },
                        ly.head_dim,
                        eps,
                    )?;
                    sess.tree8_gqa_attn_dyn_quant(
                        d_q_raw,
                        ly.dk_buf as *const c_void,
                        ly.dv_buf as *const c_void,
                        d_x_q,
                        d_x_ds,
                        d_step_meta,
                        n_heads,
                        ly.eff_kvh,
                        ly.head_dim,
                        sw,
                    )?;
                } else if !do_kv || n_step == 1 {
                    sess.causal_gqa_fused_qkv_norm_rope_quant(
                        d_q_raw,
                        d_k_raw,
                        d_v_raw,
                        ly.q_nw,
                        ly.k_nw,
                        d_cos_all,
                        d_sin_all,
                        ly.dk_buf,
                        ly.dv_buf,
                        d_x_q,
                        d_x_ds,
                        d_step_meta,
                        n_step,
                        n_heads,
                        ly.eff_kvh,
                        ly.head_dim,
                        sw,
                        eps,
                        do_kv,
                    )?;
                } else {
                    sess.qk_norm_rope_kv_write_dyn(
                        d_q_raw,
                        d_k_raw,
                        d_v_raw,
                        ly.q_nw,
                        ly.k_nw,
                        d_cos_all,
                        d_sin_all,
                        d_q,
                        ly.dk_buf,
                        ly.dv_buf,
                        d_step_meta,
                        n_step,
                        n_heads,
                        ly.kv_heads,
                        ly.head_dim,
                        eps,
                        true,
                    )?;
                    sess.causal_gqa_attn_dyn_quant_q8_1(
                        d_q,
                        ly.dk_buf as *const c_void,
                        ly.dv_buf as *const c_void,
                        None,
                        Some(d_x_q),
                        Some(d_x_ds),
                        d_step_meta,
                        n_step,
                        n_heads,
                        ly.eff_kvh,
                        ly.head_dim,
                        sw,
                    )?;
                }

                // 3. O-proj
                dispatch_dp4a_linear(sess, ly.o_proj, None, d_x_q, d_x_ds, d_proj_tmp, n_step)?;
                apply_lora_decode(sess, ly.o_lora, d_x_q, d_x_ds, d_lora_z, d_proj_tmp, n_step)?;
                // 4. Post-attn norm + residual + pre-FF norm + Q8_1 -> (d_x_q, d_x_ds)
                sess.post_norm_res_pre_norm_quant_q8_1(
                    d_hidden,
                    d_proj_tmp,
                    ly.pa_ln,
                    Some(ly.pf_ln),
                    d_x_q,
                    d_x_ds,
                    n_step,
                    d,
                    eps,
                )?;

                // 5+6. Mega-Fused MLP (or LoRA-aware unfused path when gate/up/down LoRA sidecar is active!)
                if ly.gate_lora.is_some() || ly.up_lora.is_some() {
                    dispatch_dp4a_linear(sess, ly.gate_proj, None, d_x_q, d_x_ds, d_gate, n_step)?;
                    apply_lora_decode(sess, ly.gate_lora, d_x_q, d_x_ds, d_lora_z, d_gate, n_step)?;
                    dispatch_dp4a_linear(sess, ly.up_proj, None, d_x_q, d_x_ds, d_up, n_step)?;
                    apply_lora_decode(sess, ly.up_lora, d_x_q, d_x_ds, d_lora_z, d_up, n_step)?;
                    sess.geglu_tanh_inplace(d_gate, d_up, n_step * ly.mlp_inter)?;
                    sess.quant_f32_to_q8_1(d_gate, d_x_q2, d_x_ds2, n_step * ly.mlp_inter)?;
                    dispatch_dp4a_linear(sess, ly.down_proj, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)?;
                    apply_lora_decode(sess, ly.down_lora, d_x_q2, d_x_ds2, d_lora_z, d_proj_tmp, n_step)?;
                } else if ly.down_lora.is_none()
                    && matches!(
                        (ly.gate_proj, ly.up_proj, ly.down_proj),
                        (GpuWeight::NvFp4 { .. }, GpuWeight::NvFp4 { .. }, GpuWeight::NvFp4 { .. })
                    )
                {
                    if let (
                        GpuWeight::NvFp4 { d_fp4: gf, d_sc: gs, alpha: ag, n: ni, k: ki },
                        GpuWeight::NvFp4 { d_fp4: uf, d_sc: us, alpha: au, .. },
                        GpuWeight::NvFp4 { d_fp4: df, d_sc: ds, alpha: ad, n: nd, .. },
                    ) = (ly.gate_proj, ly.up_proj, ly.down_proj)
                    {
                        sess.gemm_nvfp4_mlp_fused_from_q8(
                            d_x_q, d_x_ds, gf, gs, ag, uf, us, au, df, ds, ad, d_proj_tmp, n_step, nd.min(ki), ni,
                        )?;
                    }
                } else {
                    dispatch_dp4a_dual_geglu_quant(
                        sess,
                        ly.gate_proj,
                        ly.up_proj,
                        None,
                        d_x_q,
                        d_x_ds,
                        d_x_q2,
                        d_x_ds2,
                        d_gate,
                        d_up,
                        n_step,
                    )?;
                    dispatch_dp4a_linear(sess, ly.down_proj, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)?;
                    apply_lora_decode(sess, ly.down_lora, d_x_q2, d_x_ds2, d_lora_z, d_proj_tmp, n_step)?;
                }

                if let (Some(d_ple), Some(d_pg), Some(pg_w), Some(pp_w), Some(pple_ln)) =
                    (d_ple_out, d_ple_gate, ly.ple_gate, ly.ple_proj, ly.pple_ln)
                {
                    // 7. Post-FF norm + residual + Q8_1(d_hidden) -> (d_x_q, d_x_ds)
                    sess.post_norm_res_pre_norm_quant_q8_1(
                        d_hidden,
                        d_proj_tmp,
                        ly.pff_ln,
                        None,
                        d_x_q,
                        d_x_ds,
                        n_step,
                        d,
                        eps,
                    )?;
                    // 8. Mega-Fused PLE gate + GeLU*ple + Q8_1 -> (d_x_q2, d_x_ds2) [0 d_ple_gate traffic!]
                    dispatch_ple_gate_mul_quant(
                        sess,
                        pg_w,
                        d_x_q,
                        d_x_ds,
                        d_ple,
                        d_x_q2,
                        d_x_ds2,
                        d_pg,
                        n_step,
                        ple_d,
                        num_layers,
                        li,
                    )?;
                    // 9. PLE proj reads (d_x_q2, d_x_ds2)
                    dispatch_dp4a_linear(sess, pp_w, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)?;
                    // 10. Mega-Fused Post-PLE norm + res + scalar + NEXT input-norm (or final norm) + Q8_1!
                    if let Some((w_next, out_f32_opt)) = next_norm {
                        sess.post_ple_res_scale_next_norm_quant(
                            d_hidden,
                            d_proj_tmp,
                            pple_ln,
                            ly.layer_scalar,
                            w_next,
                            out_f32_opt,
                            d_x_q,
                            d_x_ds,
                            n_step,
                            d,
                            eps,
                        )?;
                    } else {
                        sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, n_step, d, eps)?;
                    }
                } else if let Some((w_next, out_f32_opt)) = next_norm {
                    sess.post_ple_res_scale_next_norm_quant(
                        d_hidden,
                        d_proj_tmp,
                        ly.pff_ln,
                        ly.layer_scalar,
                        w_next,
                        out_f32_opt,
                        d_x_q,
                        d_x_ds,
                        n_step,
                        d,
                        eps,
                    )?;
                } else {
                    sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, ly.pff_ln, ly.layer_scalar, n_step, d, eps)?;
                }
                if write_kv {
                    if let Some(ref e3) = eagle3 {
                        if li == e3.tap_layers[0] {
                            sess.copy_d2d_async_f32(d_e3_tap0, d_hidden, n_step * d, stream_for_d2d)?;
                        }
                        if li == e3.tap_layers[1] {
                            sess.copy_d2d_async_f32(d_e3_tap1, d_hidden, n_step * d, stream_for_d2d)?;
                        }
                        if li == e3.tap_layers[2] {
                            sess.copy_d2d_async_f32(d_e3_tap2, d_hidden, n_step * d, stream_for_d2d)?;
                        }
                    }
                }
                Ok(())
            };

            let has_extra_loop = eff_loops > 1 && betas.first().copied().unwrap_or(0.0).abs() >= 1e-7;
            let last_layer = num_layers - 1;
            let final_out_f32 = if mtp_k > 0 { Some(d_normed) } else { None };

            if !has_extra_loop {
                // Fast unified 0..num_layers pass: EVERY layer fuses the next layer's input_layernorm,
                // and the last layer fuses the final RMSNorm!
                for li in 0..num_layers {
                    let next = if li < last_layer {
                        Some((layers[li + 1].in_ln, None))
                    } else {
                        Some((d_fin_ln, final_out_f32))
                    };
                    run_layer_mega(sess, li, true, next)?;
                }
            } else {
                // Looped Core multi-pass path
                let c0 = core_start.min(num_layers);
                let c1 = core_end.min(num_layers);
                for li in 0..c0 {
                    let next = if li + 1 < num_layers { Some((layers[li + 1].in_ln, None)) } else { Some((d_fin_ln, final_out_f32)) };
                    run_layer_mega(sess, li, true, next)?;
                }
                for li in c0..c1 {
                    let next = if li + 1 < c1 { Some((layers[li + 1].in_ln, None)) } else { None };
                    run_layer_mega(sess, li, true, next)?;
                }
                for pass_idx in 1..eff_loops.min(m.quartz.max_loops.max(1)) {
                    let beta_val = betas.get(pass_idx - 1).copied().unwrap_or(0.0);
                    if beta_val.abs() < 1e-7 {
                        continue;
                    }
                    sess.copy_d2d_async_f32(d_h_prev, d_hidden, n_step * d, stream_for_d2d)?;
                    if c0 < c1 {
                        sess.rms_norm_quant_q8_1(d_hidden, Some(layers[c0].in_ln), None, d_x_q, d_x_ds, n_step, d, eps)?;
                    }
                    for li in c0..c1 {
                        let next = if li + 1 < c1 { Some((layers[li + 1].in_ln, None)) } else { None };
                        run_layer_mega(sess, li, false, next)?;
                    }
                    let gate_ptr = if let (Some(lg_w), Some(d_lg)) = (loop_gate_w, d_loop_logits) {
                        if !matches!(lg_w, GpuWeight::F16 { .. }) {
                            sess.quant_f32_to_q8_1(d_h_prev, d_x_q, d_x_ds, n_step * d)?;
                        }
                        dispatch_dp4a_linear(sess, lg_w, Some(d_h_prev), d_x_q, d_x_ds, d_lg, n_step)?;
                        Some(d_lg as *const c_void)
                    } else {
                        None
                    };
                    sess.quartz_loop_gate_blend(d_h_prev, d_hidden, gate_ptr, d_hidden, beta_val.tanh(), n_step, d)?;
                }
                if c1 < num_layers {
                    sess.rms_norm_quant_q8_1(d_hidden, Some(layers[c1].in_ln), None, d_x_q, d_x_ds, n_step, d, eps)?;
                    for li in c1..num_layers {
                        let next = if li < last_layer { Some((layers[li + 1].in_ln, None)) } else { Some((d_fin_ln, final_out_f32)) };
                        run_layer_mega(sess, li, true, next)?;
                    }
                } else {
                    sess.rms_norm_quant_q8_1(d_hidden, Some(d_fin_ln), final_out_f32, d_x_q, d_x_ds, n_step, d, eps)?;
                }
            }

            // 5d. Fused Zero-Logits-Write `lm_head + Local Argmax` (`use_cs = true` -> zero L2 cache eviction!)
            //     For baseline (`spec_mode == None`): writes predicted next token DIRECTLY into `d_step_tok_ids[0]`
            //     AND auto-increments `d_step_meta[0..2]` on GPU -> ZERO H2D copies per token!
            let is_spec = spec_mode != CudaSpecMode::None;
            let (out_ids_dst, meta_opt) = if !is_spec {
                (d_step_tok_ids, Some(d_step_meta))
            } else {
                (d_verify_ids, None)
            };
            let use_gpu_verify = is_spec
                && !is_prompt_lookup
                && mega_setup.is_none()
                && (eagle3.is_some() || std::env::var("QUARTZ_NO_GPU_VERIFY").map(|v| v != "1").unwrap_or(true));
            match lm_head_w {
                GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => {
                    sess.launch_lm_head_argmax_q4_0_dp4a(d_x_q, d_x_ds, d_pk, d_sc, d_arg_part_vals, d_arg_part_ids, n_step, n, kw, true)?;
                    sess.launch_argmax_stage2_auto_inc(d_arg_part_vals, d_arg_part_ids, out_ids_dst, meta_opt, 0, n_step)?;
                }
                GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => {
                    sess.launch_lm_head_argmax_q8_dp4a(d_x_q, d_x_ds, d_q8, d_sc, d_arg_part_vals, d_arg_part_ids, n_step, n, kw, true)?;
                    sess.launch_argmax_stage2_auto_inc(d_arg_part_vals, d_arg_part_ids, out_ids_dst, meta_opt, 0, n_step)?;
                }
                _ => {
                    dispatch_dp4a_linear(sess, lm_head_w, final_out_f32.map(|p| p as *const c_void), d_x_q, d_x_ds, d_logits, n_step)?;
                    sess.argmax_rows_2stage_auto_inc(d_logits, d_arg_part_vals, d_arg_part_ids, out_ids_dst, meta_opt, 0, n_step, vocab)?;
                }
            }

            // 5e. EAGLE-3: Fuse 3 backbone taps -> `d_e3_fused[0..n_step]` + optional Teacher-Forced KV Refresh!
            if let Some(ref e3) = eagle3 {
                sess.eagle3_fuse_taps_quant(
                    d_e3_tap0, d_e3_tap1, d_e3_tap2,
                    e3.tap_norms[0], e3.tap_norms[1], e3.tap_norms[2],
                    d_x_q, d_x_ds, n_step, d, eps,
                )?;
                dispatch_dp4a_linear(sess, e3.fc_fuse, None, d_x_q, d_x_ds, d_e3_fused, n_step)?;
                let do_e3_refresh = std::env::var("QUARTZ_E3_REFRESH")
                    .map(|v| v != "0")
                    .unwrap_or(true);
                if do_e3_refresh {
                    let n_edges = n_step - 1;
                    let rf_mode = if is_tree8 { 1 } else { 0 };
                    sess.eagle3_cat_norm_quant_edges(
                        d_e3_fused, d_step_tok_ids, emb.d_i8, emb.d_sc, embed_scale,
                        e3.h_nw, e3.e_nw, d_x_q, d_x_ds, rf_mode, n_edges, d, eps,
                    )?;
                    dispatch_dp4a_linear(sess, e3.fusion_proj, None, d_x_q, d_x_ds, d_proj_tmp, n_edges)?;
                    sess.rms_norm_quant_q8_1(d_proj_tmp, Some(e3.attn_nw), None, d_x_q, d_x_ds, n_edges, d, eps)?;
                    dispatch_dp4a_linear(sess, e3.k_proj, None, d_x_q, d_x_ds, d_e3_k_raw, n_edges)?;
                    dispatch_dp4a_linear(sess, e3.v_proj, None, d_x_q, d_x_ds, d_e3_v_raw, n_edges)?;
                    sess.eagle3_kv_write_dyn(
                        std::ptr::null(), d_e3_k_raw, d_e3_v_raw, std::ptr::null(), e3.k_nw,
                        d_e3_cos_all, d_e3_sin_all, std::ptr::null_mut(),
                        d_e3_k_cache, d_e3_v_cache, d_step_meta,
                        0, rf_mode, n_edges, e3.num_heads, e3.num_kv_heads, e3.head_dim, eps,
                    )?;
                }
            }

            if use_gpu_verify {
                if is_tree8 {
                    sess.launch_tree8_gpu_verify_and_compact(
                        d_step_tok_ids,
                        d_verify_ids,
                        d_step_meta,
                        d_out_pkt,
                        d_comp_meta,
                        d_compact_k_ptrs,
                        d_compact_v_ptrs,
                        d_compact_strides,
                        n_compact_layers,
                        max_total_kv,
                        eos_id,
                        eot_id,
                    )?;
                } else {
                    sess.launch_mtp_gpu_verify(
                        d_step_tok_ids,
                        d_verify_ids,
                        d_step_meta,
                        d_out_pkt,
                        n_step,
                        max_total_kv,
                        eos_id,
                        eot_id,
                    )?;
                }
            }
            Ok(())
        };

        // Create dedicated non-blocking stream & capture CUDA Graph ONCE!
        decode_stream = sess.create_stream()?;
        sess.set_stream(decode_stream)?;

        if use_graphs {
            sess.begin_capture(decode_stream)?;
            match emit_decode_step(&mut sess, decode_stream, n_step) {
                Ok(()) => match sess.end_capture_and_instantiate(decode_stream) {
                    Ok(exec) => {
                        graph_exec = exec;
                    }
                    Err(e) => {
                        eprintln!("[quartz-cuda] Graph instantiate failed (falling back to eager fused stream): {e}");
                    }
                },
                Err(e) => {
                    let _ = sess.end_capture_and_instantiate(decode_stream);
                    return Err(e);
                }
            }
            if is_prompt_lookup && !graph_exec.is_null() {
                sess.begin_capture(decode_stream)?;
                match emit_decode_step(&mut sess, decode_stream, 1) {
                    Ok(()) => match sess.end_capture_and_instantiate(decode_stream) {
                        Ok(exec1) => {
                            graph_exec_m1 = exec1;
                        }
                        Err(e) => {
                            eprintln!("[quartz-cuda] M=1 fallback graph instantiate failed: {e}");
                        }
                    },
                    Err(e) => {
                        let _ = sess.end_capture_and_instantiate(decode_stream);
                        return Err(e);
                    }
                }
            }
        }

        // Optional inside-graph micro-profiler (`QUARTZ_PROFILE_CUDA=1`): measures TRUE inside-graph GPU us!
        if std::env::var("QUARTZ_PROFILE_CUDA").map(|v| v == "1").unwrap_or(false) {
            let meta0 = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, prev_h_idx as i32, 0i32];
            let tok0 = [cur_tok as i32];
            sess.copy_h2d_async_i32(d_step_meta, &meta0, decode_stream)?;
            sess.copy_h2d_async_i32(d_step_tok_ids, &tok0, decode_stream)?;
            sess.stream_sync(decode_stream)?;
            // Warmup P0 clocks
            for _ in 0..5 {
                if !graph_exec.is_null() {
                    sess.launch_graph(graph_exec, decode_stream)?;
                }
            }
            sess.stream_sync(decode_stream)?;
            let tg0 = Instant::now();
            for _ in 0..20 {
                if !graph_exec.is_null() {
                    sess.launch_graph(graph_exec, decode_stream)?;
                } else {
                    emit_decode_step(&mut sess, decode_stream, n_step)?;
                }
            }
            sess.stream_sync(decode_stream)?;
            let graph_ms = tg0.elapsed().as_secs_f64() * 1000.0 / 20.0;
            eprintln!(
                "[PROF] graph_exec={} n_step={} pure_graph_step={:.3} ms ({:.1} tok/s)",
                !graph_exec.is_null(),
                n_step,
                graph_ms,
                (n_step as f64) * 1000.0 / graph_ms
            );

            // Capture 100-repeat micro-graphs for each kernel to measure TRUE inside-graph GPU execution time!
            let mut time_in_graph = |label: &str, mut f: Box<dyn FnMut(&mut CudaSession<'_>) -> Result<()>>| -> Result<()> {
                sess.begin_capture(decode_stream)?;
                for _ in 0..100 {
                    f(&mut sess)?;
                }
                let mg = sess.end_capture_and_instantiate(decode_stream)?;
                sess.launch_graph(mg, decode_stream)?;
                sess.stream_sync(decode_stream)?;
                let t = Instant::now();
                for _ in 0..5 {
                    sess.launch_graph(mg, decode_stream)?;
                }
                sess.stream_sync(decode_stream)?;
                let us = t.elapsed().as_secs_f64() * 1e6 / 500.0;
                sess.destroy_graph_exec(mg);
                eprintln!("[PROF-IN-GRAPH] {label:32}: {us:7.2} us");
                Ok(())
            };
            let ly0 = &layers[0];
            let ly_last = &layers[num_layers - 1];
            let l0_k = ly0.k_proj.unwrap();
            let l0_v = ly0.v_proj.unwrap();
            let l0_q = ly0.q_proj;
            let l0_o = ly0.o_proj;
            let l0_g = ly0.gate_proj;
            let l0_u = ly0.up_proj;
            let l0_d = ly0.down_proj;
            let ll_g = ly_last.gate_proj;
            let ll_u = ly_last.up_proj;
            let ll_d = ly_last.down_proj;
            let l0_qnw = ly0.q_nw;
            let l0_knw = ly0.k_nw;
            let l0_dk = ly0.dk_buf;
            let l0_dv = ly0.dv_buf;
            let l0_kvh = ly0.eff_kvh;
            let l0_hd = ly0.head_dim;
            let l0_pa = ly0.pa_ln;
            let l0_pf = ly0.pf_ln;
            let l0_pff = ly0.pff_ln;
            let l0_ls = ly0.layer_scalar;
            let l1_in = layers[1].in_ln;
            time_in_graph("1. qkv_dp4a (L0)", Box::new(move |s| dispatch_dp4a_qkv(s, l0_q, l0_k, l0_v, None, d_x_q, d_x_ds, d_q_raw, d_k_raw, d_v_raw, n_step)))?;
            time_in_graph("2. attn_fused_qkv_norm (L0)", Box::new(move |s| s.causal_gqa_fused_qkv_norm_rope_quant(d_q_raw, d_k_raw, d_v_raw, l0_qnw, l0_knw, d_cos_sl_all, d_sin_sl_all, l0_dk, l0_dv, d_x_q, d_x_ds, d_step_meta, n_step, n_heads, l0_kvh, l0_hd, sliding_window, eps, true)))?;
            time_in_graph("3. o_proj_dp4a (L0)", Box::new(move |s| dispatch_dp4a_linear(s, l0_o, None, d_x_q, d_x_ds, d_proj_tmp, n_step)))?;
            time_in_graph("4. post_attn+pre_ff_q (L0)", Box::new(move |s| s.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, l0_pa, Some(l0_pf), d_x_q, d_x_ds, n_step, d, eps)))?;
            time_in_graph("5a. dual_geglu_q (L0 1x)", Box::new(move |s| dispatch_dp4a_dual_geglu_quant(s, l0_g, l0_u, None, d_x_q, d_x_ds, d_x_q2, d_x_ds2, d_gate, d_up, n_step)))?;
            time_in_graph("5b. dual_geglu_q (L_last 2x)", Box::new(move |s| dispatch_dp4a_dual_geglu_quant(s, ll_g, ll_u, None, d_x_q, d_x_ds, d_x_q2, d_x_ds2, d_gate, d_up, n_step)))?;
            time_in_graph("6a. down_proj_dp4a (L0 1x)", Box::new(move |s| dispatch_dp4a_linear(s, l0_d, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)))?;
            time_in_graph("6b. down_proj_dp4a (L_last 2x)", Box::new(move |s| dispatch_dp4a_linear(s, ll_d, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)))?;
            time_in_graph("7. post_ff_q (L0)", Box::new(move |s| s.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, l0_pff, None, d_x_q, d_x_ds, n_step, d, eps)))?;
            if let (Some(pg_w), Some(pp_w), Some(pple_ln), Some(d_pg), Some(d_ple)) = (ly0.ple_gate, ly0.ple_proj, ly0.pple_ln, d_ple_gate, d_ple_out) {
                time_in_graph("8. ple_gate_mul_q (L0)", Box::new(move |s| dispatch_ple_gate_mul_quant(s, pg_w, d_x_q, d_x_ds, d_ple, d_x_q2, d_x_ds2, d_pg, n_step, ple_d, num_layers, 0)))?;
                time_in_graph("9. ple_proj_dp4a (L0)", Box::new(move |s| dispatch_dp4a_linear(s, pp_w, None, d_x_q2, d_x_ds2, d_proj_tmp, n_step)))?;
                time_in_graph("10. post_ple+next_in (L0)", Box::new(move |s| s.post_ple_res_scale_next_norm_quant(d_hidden, d_proj_tmp, pple_ln, l0_ls, l1_in, None, d_x_q, d_x_ds, n_step, d, eps)))?;
            }
            time_in_graph("11. lm_head_dp4a", Box::new(move |s| dispatch_dp4a_linear(s, lm_head_w, None, d_x_q, d_x_ds, d_logits, n_step)))?;
            time_in_graph("12. argmax_2stage", Box::new(move |s| s.argmax_rows_2stage_auto_inc(d_logits, d_arg_part_vals, d_arg_part_ids, d_step_tok_ids, None, 0, n_step, vocab)))?;
            // Reset step_meta before real decode
            sess.copy_h2d_async_i32(d_step_meta, &meta0, decode_stream)?;
            sess.copy_h2d_async_i32(d_step_tok_ids, &tok0, decode_stream)?;
            sess.stream_sync(decode_stream)?;
        }

        let is_spec = spec_mode != CudaSpecMode::None;
        let use_gpu_verify = is_spec
            && !is_prompt_lookup
            && mega_setup.is_none()
            && (eagle3.is_some() || std::env::var("QUARTZ_NO_GPU_VERIFY").map(|v| v != "1").unwrap_or(true));

        // Seed initial `d_step_meta` & `d_step_tok_ids[0]` ONCE before decode loop!
        if !is_spec || use_gpu_verify {
            let init_meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, prev_h_idx as i32, 0i32];
            let init_tok = [cur_tok as i32];
            sess.copy_h2d_async_i32(d_step_meta, &init_meta, decode_stream)?;
            sess.copy_h2d_async_i32(d_step_tok_ids, &init_tok, decode_stream)?;
            sess.stream_sync(decode_stream)?;
        }

        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();

        let is_stop = |t: u32| t == eos_id || t == eot_id;
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut verify_steps = 0usize;
        let mut mtp_draft_accepted = 0usize;
        let mut drafts: Vec<u32> = Vec::with_capacity(n_step);
        let mut verify_ids_u32: Vec<u32> = Vec::with_capacity(n_step);

        // 6. Autoregressive / Lossless Speculative Decode Loop — ONE `cuGraphLaunch` per step!
        if !is_spec {
            if !graph_exec.is_null() && !pinned_io.is_null() && max_tokens >= 2 && !is_stop(cur_tok) {
                if let (Ok(e0), Ok(e1)) = (sess.create_event(), sess.create_event()) {
                    pipe_events = [e0, e1];
                }
            }
            if !pipe_events[0].is_null() && !pipe_events[1].is_null() {
                // Zero-H2D + 1-Token Lookahead Pipelined CUDA Graph Loop!
                // Keeps 2 steps in flight on `decode_stream` so the RTX 5090 NEVER stalls on WSL2 WDDM sync!
                generated.push(cur_tok);
                let remaining_needed = max_tokens - 1;
                let mut launched = 0usize;
                let mut consumed = 0usize;
                let mut in_flight = 0usize;

                let launch_into = |sess: &mut CudaSession<'_>, slot: usize, ev: *mut c_void| -> Result<()> {
                    sess.launch_graph(graph_exec, decode_stream)?;
                    let sl = unsafe { std::slice::from_raw_parts_mut(pinned_io.add(slot), 1) };
                    sess.copy_d2h_async_i32(sl, d_step_tok_ids, decode_stream)?;
                    sess.record_event(ev, decode_stream)?;
                    Ok(())
                };

                // Prime pipeline with up to 2 steps in flight
                while launched < remaining_needed.min(2) {
                    let slot = launched & 1;
                    launch_into(&mut sess, slot, pipe_events[slot])?;
                    launched += 1;
                    in_flight += 1;
                }

                while in_flight > 0 {
                    let slot = consumed & 1;
                    sess.sync_event(pipe_events[slot])?;
                    let tok = unsafe { *pinned_io.add(slot) }.max(0) as u32;
                    consumed += 1;
                    in_flight -= 1;
                    verify_steps += 1;

                    if is_stop(tok) {
                        break;
                    }
                    generated.push(tok);
                    if generated.len() >= max_tokens {
                        break;
                    }
                    if launched < remaining_needed {
                        launch_into(&mut sess, slot, pipe_events[slot])?;
                        launched += 1;
                        in_flight += 1;
                    }
                }
                if in_flight > 0 {
                    sess.stream_sync(decode_stream)?;
                }
            } else {
                // Zero-H2D non-pipelined fallback
                while generated.len() < max_tokens && !is_stop(cur_tok) {
                    generated.push(cur_tok);
                    if generated.len() >= max_tokens {
                        break;
                    }
                    if !graph_exec.is_null() {
                        sess.launch_graph(graph_exec, decode_stream)?;
                    } else {
                        emit_decode_step(&mut sess, decode_stream, n_step)?;
                    }
                    if std::env::var("QUARTZ_DEBUG_MEGA").map(|v| v == "1").unwrap_or(false) {
                        eprintln!("[quartz-mega] launch returned Ok, syncing...");
                    }
                    if !pinned_io.is_null() {
                        let pin_slice = unsafe { std::slice::from_raw_parts_mut(pinned_io, 1) };
                        sess.copy_d2h_async_i32(pin_slice, d_step_tok_ids, decode_stream)?;
                        sess.stream_sync(decode_stream)?;
                        cur_tok = pin_slice[0].max(0) as u32;
                    } else {
                        sess.copy_d2h_async_i32(&mut host_ids[..1], d_step_tok_ids, decode_stream)?;
                        sess.stream_sync(decode_stream)?;
                        cur_tok = host_ids[0].max(0) as u32;
                    }
                    verify_steps += 1;
                }
            }
        } else if use_gpu_verify {
            // Dark Magic V3 Stage 1+2: Zero-H2D, Zero-CPU-Sync 2-Deep Pipelined Speculative CUDA Graph Loop!
            // Unified 12-int wire format: `[n_emit, n_acc, t0..t7, next_tok, stop]` (works for MTP, EAGLE-3 Linear, & Tree-8!)
            let max_acc_step = n_step.saturating_sub(1);
            if !graph_exec.is_null() && !pinned_io.is_null() && !is_stop(cur_tok) && max_tokens > 0 {
                if let (Ok(e0), Ok(e1)) = (sess.create_event(), sess.create_event()) {
                    pipe_events = [e0, e1];
                }
            }
            if !pipe_events[0].is_null() && !pipe_events[1].is_null() {
                let mut launched = 0usize;
                let mut consumed = 0usize;
                let mut in_flight = 0usize;
                let mut hit_stop = false;

                let launch_into = |sess: &mut CudaSession<'_>, slot: usize, ev: *mut c_void| -> Result<()> {
                    sess.launch_graph(graph_exec, decode_stream)?;
                    let sl = unsafe { std::slice::from_raw_parts_mut(pinned_io.add(slot * 12), 12) };
                    sess.copy_d2h_async_i32(sl, d_out_pkt, decode_stream)?;
                    sess.record_event(ev, decode_stream)?;
                    Ok(())
                };

                // Prime 2 steps in flight (or 1 if max_tokens <= n_step)
                let initial_depth = if max_tokens > n_step { 2 } else { 1 };
                while launched < initial_depth {
                    let slot = launched & 1;
                    launch_into(&mut sess, slot, pipe_events[slot])?;
                    launched += 1;
                    in_flight += 1;
                }

                while in_flight > 0 {
                    let slot = consumed & 1;
                    sess.sync_event(pipe_events[slot])?;
                    let pkt = unsafe { std::slice::from_raw_parts(pinned_io.add(slot * 12), 12) };
                    let n_emit = (pkt[0].max(0) as usize).min(n_step);
                    let n_acc = (pkt[1].max(0) as usize).min(max_acc_step);
                    let next_tok = pkt[10].max(0) as u32;
                    let pkt_stop = pkt[11] != 0;
                    consumed += 1;
                    in_flight -= 1;
                    verify_steps += 1;
                    mtp_draft_accepted += n_acc;

                    for j in 0..n_emit {
                        let tok = pkt[2 + j].max(0) as u32;
                        if is_stop(tok) || generated.len() >= max_tokens {
                            hit_stop = true;
                            break;
                        }
                        generated.push(tok);
                    }
                    if pkt_stop || is_stop(next_tok) || generated.len() >= max_tokens {
                        hit_stop = true;
                    }

                    if hit_stop {
                        break;
                    }
                    // Each in-flight step emits >= 1 token; queue another only if still needed!
                    if generated.len() + in_flight < max_tokens {
                        launch_into(&mut sess, slot, pipe_events[slot])?;
                        in_flight += 1;
                    }
                }
                if in_flight > 0 {
                    sess.stream_sync(decode_stream)?;
                }
            } else {
                // Non-pipelined zero-H2D GPU-verify fallback
                let mut host_pkt = [0i32; 12];
                while generated.len() < max_tokens && !is_stop(cur_tok) {
                    if !graph_exec.is_null() {
                        sess.launch_graph(graph_exec, decode_stream)?;
                    } else {
                        emit_decode_step(&mut sess, decode_stream, n_step)?;
                    }
                    sess.copy_d2h_async_i32(&mut host_pkt, d_out_pkt, decode_stream)?;
                    sess.stream_sync(decode_stream)?;
                    verify_steps += 1;
                    let n_emit = (host_pkt[0].max(0) as usize).min(n_step);
                    let n_acc = (host_pkt[1].max(0) as usize).min(max_acc_step);
                    mtp_draft_accepted += n_acc;
                    for j in 0..n_emit {
                        let tok = host_pkt[2 + j].max(0) as u32;
                        if is_stop(tok) || generated.len() >= max_tokens {
                            cur_tok = eos_id;
                            break;
                        }
                        generated.push(tok);
                    }
                    if !is_stop(cur_tok) {
                        cur_tok = host_pkt[10].max(0) as u32;
                    }
                }
            }
        } else if is_prompt_lookup {
            let mut drafter = PromptNgramDrafter::from_prompt(prompt_ids);
            let k = n_step.saturating_sub(1);
            let mut tok_buf = [0i32; 8];
            while generated.len() < max_tokens && !is_stop(cur_tok) {
                let can_spec = k > 0
                    && generated.len() + 1 < max_tokens
                    && cur_kv_len + n_step <= max_total_kv
                    && drafter.draft(cur_tok, k, &mut drafts);
                if can_spec {
                    let meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, 0i32, 0i32];
                    tok_buf[0] = cur_tok as i32;
                    for j in 0..k {
                        tok_buf[1 + j] = drafts[j] as i32;
                    }
                    sess.copy_h2d_async_i32(d_step_meta, &meta, decode_stream)?;
                    sess.copy_h2d_async_i32(d_step_tok_ids, &tok_buf[..n_step], decode_stream)?;
                    if !graph_exec.is_null() {
                        sess.launch_graph(graph_exec, decode_stream)?;
                    } else {
                        emit_decode_step(&mut sess, decode_stream, n_step)?;
                    }
                    sess.copy_d2h_async_i32(&mut host_ids[..n_step], d_verify_ids, decode_stream)?;
                    sess.stream_sync(decode_stream)?;
                    verify_ids_u32.clear();
                    for &x in &host_ids[..n_step] {
                        verify_ids_u32.push(x.max(0) as u32);
                    }
                    verify_steps += 1;
                    let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids_u32);
                    mtp_draft_accepted += n_acc;
                    cur_kv_len += 1 + n_acc;
                    for &tok in &accepted[..accepted.len() - 1] {
                        if is_stop(tok) || generated.len() >= max_tokens {
                            cur_tok = eos_id;
                            break;
                        }
                        generated.push(tok);
                        drafter.push(tok);
                    }
                    if !is_stop(cur_tok) {
                        cur_tok = *accepted.last().unwrap();
                    }
                } else {
                    let meta = [cur_kv_len as i32, (cur_kv_len + 1) as i32, 0i32, 0i32];
                    let tok0 = [cur_tok as i32];
                    sess.copy_h2d_async_i32(d_step_meta, &meta, decode_stream)?;
                    sess.copy_h2d_async_i32(d_step_tok_ids, &tok0, decode_stream)?;
                    if !graph_exec_m1.is_null() {
                        sess.launch_graph(graph_exec_m1, decode_stream)?;
                    } else {
                        emit_decode_step(&mut sess, decode_stream, 1)?;
                    }
                    sess.copy_d2h_async_i32(&mut host_ids[..1], d_verify_ids, decode_stream)?;
                    sess.stream_sync(decode_stream)?;
                    verify_steps += 1;
                    cur_kv_len += 1;
                    generated.push(cur_tok);
                    drafter.push(cur_tok);
                    cur_tok = host_ids[0].max(0) as u32;
                }
            }
        } else {
            while generated.len() < max_tokens && !is_stop(cur_tok) {
                if !pinned_io.is_null() {
                    let pin_meta = unsafe { std::slice::from_raw_parts_mut(pinned_io, 5) };
                    pin_meta[0] = cur_kv_len as i32;
                    pin_meta[1] = (cur_kv_len + n_step) as i32;
                    pin_meta[2] = prev_h_idx as i32;
                    pin_meta[3] = 0;
                    pin_meta[4] = cur_tok as i32;
                    sess.copy_h2d_async_i32(d_step_meta, &pin_meta[0..4], decode_stream)?;
                    sess.copy_h2d_async_i32(d_step_tok_ids, &pin_meta[4..5], decode_stream)?;
                } else {
                    let meta = [cur_kv_len as i32, (cur_kv_len + n_step) as i32, prev_h_idx as i32, 0i32];
                    let tok0 = [cur_tok as i32];
                    sess.copy_h2d_async_i32(d_step_meta, &meta, decode_stream)?;
                    sess.copy_h2d_async_i32(d_step_tok_ids, &tok0, decode_stream)?;
                }

                if !graph_exec.is_null() {
                    sess.launch_graph(graph_exec, decode_stream)?;
                } else {
                    emit_decode_step(&mut sess, decode_stream, n_step)?;
                }

                let d_drafts_ptr = unsafe { (d_step_tok_ids as *const i32).add(1) as *const c_void };
                if !pinned_io.is_null() {
                    let pin_ver = unsafe { std::slice::from_raw_parts_mut(pinned_io.add(8), n_step) };
                    let pin_dr = unsafe { std::slice::from_raw_parts_mut(pinned_io.add(12), mtp_k) };
                    sess.copy_d2h_async_i32(pin_ver, d_verify_ids, decode_stream)?;
                    sess.copy_d2h_async_i32(pin_dr, d_drafts_ptr, decode_stream)?;
                    sess.stream_sync(decode_stream)?;
                    drafts.clear();
                    for &x in pin_dr.iter() {
                        drafts.push(x.max(0) as u32);
                    }
                    verify_ids_u32.clear();
                    for &x in pin_ver.iter() {
                        verify_ids_u32.push(x.max(0) as u32);
                    }
                } else {
                    sess.copy_d2h_async_i32(&mut host_ids[..n_step], d_verify_ids, decode_stream)?;
                    sess.copy_d2h_async_i32(&mut host_drafts[..mtp_k], d_drafts_ptr, decode_stream)?;
                    sess.stream_sync(decode_stream)?;
                    drafts.clear();
                    for &x in &host_drafts[..mtp_k] {
                        drafts.push(x.max(0) as u32);
                    }
                    verify_ids_u32.clear();
                    for &x in &host_ids[..n_step] {
                        verify_ids_u32.push(x.max(0) as u32);
                    }
                }
                verify_steps += 1;

                let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids_u32);
                mtp_draft_accepted += n_acc;
                cur_kv_len += 1 + n_acc;

                for &tok in &accepted[..accepted.len() - 1] {
                    if is_stop(tok) || generated.len() >= max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = *accepted.last().unwrap();
                    prev_h_idx = n_acc.min(n_step - 1);
                }
            }
        }

        let decode_sec = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tok_s = (generated.len().saturating_sub(1) as f64) / decode_sec;

        if cache_key.is_some()
            && !graph_exec.is_null()
            && (!is_prompt_lookup || !graph_exec_m1.is_null())
        {
            if pipe_events[0].is_null() && pipe_events[1].is_null() {
                if let (Ok(e0), Ok(e1)) = (sess.create_event(), sess.create_event()) {
                    pipe_events = [e0, e1];
                }
            }
            let taken_allocs = std::mem::replace(&mut allocs, TempGpuAllocs::new());
            plan_to_cache = Some(CachedDecodePlan {
                allocs: taken_allocs,
                d_k_cache,
                d_v_cache,
                layers,
                d_fin_ln,
                lm_head_w,
                d_ple_nw,
                d_cos_sl_all,
                d_sin_sl_all,
                d_cos_fu_all,
                d_sin_fu_all,
                cos_fu_all,
                sin_fu_all,
                d_hidden,
                d_normed,
                d_proj_tmp,
                d_q_raw,
                d_q,
                d_attn_out,
                d_k_raw,
                d_v_raw,
                d_k_new,
                d_v_new,
                d_gate,
                d_up,
                d_lora_z,
                d_x_q,
                d_x_ds,
                d_tok_ple,
                d_proj_ple,
                d_ple_out,
                d_ple_gate,
                d_logits,
                d_arg_part_vals,
                d_arg_part_ids,
                d_step_meta,
                d_step_tok_ids,
                d_verify_ids,
                d_out_pkt,
                d_bar_cnt,
                d_bar_sense,
                eagle3,
                gpu_embed: gpu_embed.unwrap(),
                gpu_ple,
                d_e3_cos_all,
                d_e3_sin_all,
                d_e3_k_cache,
                d_e3_v_cache,
                d_e3_tap0,
                d_e3_tap1,
                d_e3_tap2,
                d_e3_fused,
                d_e3_k_raw,
                d_e3_v_raw,
                decode_stream,
                graph_exec,
                graph_exec_m1,
                pinned_io,
                pipe_events,
                use_gpu_verify,
                is_prompt_lookup,
                has_mega: mega_setup.is_some(),
                is_spec,
                mtp_k,
                n_step,
                sliding_hd,
                full_hd,
                cached_prompt_ids: if !no_pfx_cache_cold
                    && base_ctx.is_none()
                    && prompt_embeds_override.is_none()
                    && !(cold_reused_pfx > 0 && init_cached_e3_fused.is_empty() && is_spec)
                {
                    prompt_ids.to_vec()
                } else {
                    Vec::new()
                },
                cached_e3_fused: init_cached_e3_fused,
            });
            decode_stream = std::ptr::null_mut();
            graph_exec = std::ptr::null_mut();
            graph_exec_m1 = std::ptr::null_mut();
            pinned_io = std::ptr::null_mut();
            pipe_events = [std::ptr::null_mut(); 2];
        }

        Ok(CudaChatBenchOut {
            token_ids: generated,
            verify_steps,
            mtp_draft_accepted,
            ttft_ms,
            decode_tok_s,
        })
    })();

    let _ = sess.set_stream(std::ptr::null_mut());
    if let Some(plan) = plan_to_cache {
        if let (Ok(_), Some(key)) = (&res, cache_key) {
            let cache = DECODE_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            let mut guard = cache.lock().unwrap();
            if guard.len() >= 2 {
                if let Some(evict_key) = guard.keys().next().copied() {
                    if let Some(old) = guard.remove(&evict_key) {
                        old.destroy(&mut sess);
                    }
                }
            }
            guard.insert(key, plan);
        } else {
            plan.destroy(&mut sess);
        }
    }

    for ev in pipe_events {
        if !ev.is_null() {
            sess.destroy_event(ev);
        }
    }
    if !graph_exec.is_null() {
        sess.destroy_graph_exec(graph_exec);
    }
    if !graph_exec_m1.is_null() {
        sess.destroy_graph_exec(graph_exec_m1);
    }
    if !decode_stream.is_null() {
        sess.destroy_stream(decode_stream);
    }
    if !pinned_io.is_null() {
        sess.free_pinned_i32(pinned_io);
    }
    allocs.free_all(&mut sess);
    res
}

/// Output of continuous-batch CUDA decode (`B = 1..=8` concurrent sequences sharing Blackwell FP4 / INT8 / Q4_0 weights).
pub struct CudaBatchedChatOut {
    pub sequences: Vec<Vec<u32>>,
    pub total_generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub aggregate_decode_tok_s: f64,
    pub per_seq_decode_tok_s: f64,
}

/// High-throughput Continuous Batching CUDA decode (`B = 1..=8`) leveraging Blackwell `NVFP4` `mma.m16n8k64`
/// flat `M=1..8` Tensor Core latency (`1.04x` step latency for `8x` aggregate throughput!) with CUDA Graph capture.
pub fn run_batched_chat_cuda(
    backend: &CudaBackend,
    model: &MappedModel,
    prompts: &[Vec<u32>],
    max_new_tokens: usize,
    eos_id: u32,
    eot_id: u32,
) -> Result<CudaBatchedChatOut> {
    let bsz = prompts.len();
    ensure!(bsz >= 1 && bsz <= 8, "run_batched_chat_cuda supports batch size 1..=8, got {bsz}");
    for (i, p) in prompts.iter().enumerate() {
        ensure!(!p.is_empty(), "prompt {i} cannot be empty");
    }
    if max_new_tokens == 0 {
        return Ok(CudaBatchedChatOut {
            sequences: vec![Vec::new(); bsz],
            total_generated_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            aggregate_decode_tok_s: 0.0,
            per_seq_decode_tok_s: 0.0,
        });
    }

    let m = &model.manifest;
    let d = m.hidden_size;
    let n_heads = m.num_attention_heads;
    let num_layers = m.num_layers;
    let eps = m.rms_norm_eps;
    let vocab = m.vocab_size;
    let sliding_window = m.sliding_window;
    let ple_d = m.ple_hidden_size;
    let ple_total_dim = num_layers * ple_d;
    let embed_scale = (d as f32).sqrt();
    let ple_embed_scale = (ple_d as f32).sqrt();

    let max_prompt = prompts.iter().map(|p| p.len()).max().unwrap_or(1);
    let max_seq_kv = max_prompt + max_new_tokens + 4;

    let mut sess = backend.lock_session()?;
    let mut allocs = TempGpuAllocs::new();
    let mut decode_stream: *mut c_void = std::ptr::null_mut();
    let mut graph_exec: *mut c_void = std::ptr::null_mut();

    let res = (|| -> Result<CudaBatchedChatOut> {
        let t_prefill0 = Instant::now();
        let gpu_embed = try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens.weight")?
            .ok_or_else(|| anyhow::anyhow!("batched CUDA decode requires INT8 embed_tokens"))?;
        let gpu_ple = if ple_d > 0 {
            try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens_per_layer.weight")?
        } else {
            None
        };

        let mut max_head_dim = 0usize;
        let mut max_kv_heads = 0usize;
        let mut max_mlp_inter = 0usize;
        let mut sliding_hd = 0usize;
        let mut full_hd = 0usize;
        let mut layers: Vec<ResolvedLayer> = Vec::with_capacity(num_layers);
        // Per-slot KV buffers: `slot_kv[li][b] = (dk_buf, dv_buf)`
        let mut slot_kv: Vec<Vec<(*mut c_void, *mut c_void)>> = Vec::with_capacity(num_layers);

        let donor_sliding_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "sliding_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));
        let donor_full_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "full_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));

        for li in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{li}");
            let is_sliding = m.layer_types.get(li).map(|s| s == "sliding_attention").unwrap_or(true);
            let head_dim = m.layer_head_dims[li];
            if is_sliding { sliding_hd = head_dim; } else { full_hd = head_dim; }
            let kv_heads = m.layer_kv_heads[li];
            let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
            let donor = if is_reused {
                if is_sliding { donor_sliding_idx.unwrap() } else { donor_full_idx.unwrap() }
            } else {
                li
            };
            let eff_kvh = m.layer_kv_heads[donor];
            max_head_dim = max_head_dim.max(head_dim);
            max_kv_heads = max_kv_heads.max(eff_kvh);

            let mut kv_for_layer: Vec<(*mut c_void, *mut c_void)> = Vec::with_capacity(bsz);
            if is_reused {
                for b in 0..bsz {
                    kv_for_layer.push(slot_kv[donor][b]);
                }
            } else {
                let kv_elems = max_seq_kv * kv_heads * head_dim;
                for _b in 0..bsz {
                    let dk = allocs.alloc_f32(&mut sess, kv_elems)?;
                    let dv = allocs.alloc_f32(&mut sess, kv_elems)?;
                    kv_for_layer.push((dk, dv));
                }
            }

            let in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            let q_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"))?;
            let q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            let (k_proj, v_proj, k_nw) = if !is_reused {
                let kp = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"))?;
                let vp_name = format!("{pfx}.self_attn.v_proj.weight");
                let vp = if model.has_tensor(&vp_name) {
                    resolve_gpu_weight(&mut sess, model, &vp_name)?
                } else {
                    kp
                };
                let kn = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                (Some(kp), Some(vp), kn)
            } else {
                (None, None, std::ptr::null())
            };
            let o_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"))?;
            let pa_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            let pf_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            let gate_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"))?;
            let up_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"))?;
            let down_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"))?;
            let mlp_inter = gate_proj.out_dim();
            max_mlp_inter = max_mlp_inter.max(mlp_inter);
            let pff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;

            let (ple_gate, ple_proj, pple_ln) = if ple_d > 0 && model.has_tensor(&format!("{pfx}.per_layer_input_gate.weight")) {
                (
                    Some(resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"))?),
                    Some(resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"))?),
                    Some(cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?),
                )
            } else {
                (None, None, None)
            };
            let layer_scalar = if model.has_tensor(&format!("{pfx}.layer_scalar")) {
                model.tensor_f32(&format!("{pfx}.layer_scalar"))?[0]
            } else {
                1.0
            };

            layers.push(ResolvedLayer {
                is_sliding,
                head_dim,
                kv_heads,
                eff_kvh,
                is_reused,
                mlp_inter,
                layer_scalar,
                in_ln,
                q_proj,
                k_proj,
                v_proj,
                q_nw,
                k_nw,
                o_proj,
                pa_ln,
                pf_ln,
                gate_proj,
                up_proj,
                down_proj,
                pff_ln,
                ple_gate,
                ple_proj,
                pple_ln,
                dk_buf: kv_for_layer[0].0,
                dv_buf: kv_for_layer[0].1,
                q_lora: None,
                k_lora: None,
                v_lora: None,
                o_lora: None,
                gate_lora: None,
                up_lora: None,
                down_lora: None,
            });
            slot_kv.push(kv_for_layer);
        }

        let d_fin_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        let (lm_view, lm_shape) = model.lm_head_view()?;
        let lm_head_w = resolve_gpu_weight_view(&mut sess, lm_view, lm_shape)?;
        let (ple_model_proj, d_ple_nw) = if ple_d > 0 {
            (
                Some(resolve_gpu_weight(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight")?),
                Some(cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?),
            )
        } else {
            (None, None)
        };

        // Precompute RoPE tables up to `max_seq_kv`
        let (cos_sl_all, sin_sl_all) = if sliding_hd > 0 {
            build_rope_1d(max_seq_kv, 0, sliding_hd, m.rope_sliding_theta, 1.0)
        } else {
            (Vec::new(), Vec::new())
        };
        let (cos_fu_all, sin_fu_all) = if full_hd > 0 {
            build_rope_1d(max_seq_kv, 0, full_hd, m.rope_full_theta, m.rope_full_partial_rotary_factor)
        } else {
            (Vec::new(), Vec::new())
        };
        let d_cos_sl_all = allocs.alloc_f32(&mut sess, cos_sl_all.len().max(1))?;
        let d_sin_sl_all = allocs.alloc_f32(&mut sess, sin_sl_all.len().max(1))?;
        if !cos_sl_all.is_empty() {
            sess.copy_h2d_f32(d_cos_sl_all, &cos_sl_all)?;
            sess.copy_h2d_f32(d_sin_sl_all, &sin_sl_all)?;
        }
        let d_cos_fu_all = allocs.alloc_f32(&mut sess, cos_fu_all.len().max(1))?;
        let d_sin_fu_all = allocs.alloc_f32(&mut sess, sin_fu_all.len().max(1))?;
        if !cos_fu_all.is_empty() {
            sess.copy_h2d_f32(d_cos_fu_all, &cos_fu_all)?;
            sess.copy_h2d_f32(d_sin_fu_all, &sin_fu_all)?;
        }

        // Scratch buffers sized for `max(max_prompt, bsz)`
        let max_q = max_prompt.max(bsz);
        let d_hidden = allocs.alloc_f32(&mut sess, max_q * d)?;
        let d_normed = allocs.alloc_f32(&mut sess, max_q * d)?;
        let d_q_raw = allocs.alloc_f32(&mut sess, max_q * n_heads * max_head_dim)?;
        let d_k_raw = allocs.alloc_f32(&mut sess, max_q * max_kv_heads * max_head_dim)?;
        let d_v_raw = allocs.alloc_f32(&mut sess, max_q * max_kv_heads * max_head_dim)?;
        let d_q = allocs.alloc_f32(&mut sess, max_q * n_heads * max_head_dim)?;
        let d_k_new = allocs.alloc_f32(&mut sess, max_q * max_kv_heads * max_head_dim)?;
        let d_v_new = allocs.alloc_f32(&mut sess, max_q * max_kv_heads * max_head_dim)?;
        let d_attn_out = allocs.alloc_f32(&mut sess, max_q * n_heads * max_head_dim)?;
        let d_proj_tmp = allocs.alloc_f32(&mut sess, max_q * d)?;
        let d_gate = allocs.alloc_f32(&mut sess, max_q * max_mlp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, max_q * max_mlp_inter)?;

        let max_q8_k = (3 * d).max(max_mlp_inter).max(n_heads * max_head_dim);
        let d_x_q = allocs.alloc_bytes(&mut sess, bsz * max_q8_k)?;
        let d_x_ds = allocs.alloc_bytes(&mut sess, bsz * (max_q8_k / 32) * 8)?;
        let d_x_q2 = allocs.alloc_bytes(&mut sess, bsz * max_q8_k)?;
        let d_x_ds2 = allocs.alloc_bytes(&mut sess, bsz * (max_q8_k / 32) * 8)?;

        let (d_tok_ple, d_proj_ple, d_ple_out, d_ple_gate) = if ple_d > 0 {
            (
                Some(allocs.alloc_f32(&mut sess, max_q * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, max_q * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, max_q * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, max_q * ple_d)?),
            )
        } else {
            (None, None, None, None)
        };

        let d_logits = allocs.alloc_f32(&mut sess, bsz * vocab)?;
        let d_arg_part_vals = allocs.alloc_f32(&mut sess, bsz * 256)?;
        let d_arg_part_ids = allocs.alloc_bytes(&mut sess, bsz * 256 * 4)?;
        let d_step_tok_ids = allocs.alloc_bytes(&mut sess, max_q * 4)?;
        let d_next_ids = allocs.alloc_bytes(&mut sess, bsz * 4)?;
        let d_slot_meta = allocs.alloc_bytes(&mut sess, bsz * 4 * 4)?; // [pos, tot_kv, 0, 0] per slot

        // 1. Prefill each sequence `b in 0..bsz` into `slot_kv[li][b]`
        let mut cur_toks = vec![0u32; bsz];
        let mut cur_kv_lens = vec![0usize; bsz];
        let mut sequences: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); bsz];
        let mut done = vec![false; bsz];

        for b in 0..bsz {
            let prompt_ids = &prompts[b];
            let seq_q = prompt_ids.len();
            let p_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
            sess.copy_h2d_i32(d_step_tok_ids, &p_i32)?;
            sess.gather_i8_rows_f32(d_step_tok_ids, gpu_embed.d_i8, gpu_embed.d_sc, d_hidden, embed_scale, seq_q, d)?;
            if ple_d > 0 {
                let pe = gpu_ple.unwrap();
                let dt = d_tok_ple.unwrap();
                let dp = d_proj_ple.unwrap();
                let do_ = d_ple_out.unwrap();
                sess.gather_i8_rows_f32(d_step_tok_ids, pe.d_i8, pe.d_sc, dt, ple_embed_scale, seq_q, ple_total_dim)?;
                linear_device(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight", d_hidden, seq_q, dp)?;
                sess.ple_init_scale_norm_combine(dp, d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), seq_q * num_layers, ple_d, eps)?;
            }

            for li in 0..num_layers {
                let ly = &layers[li];
                let pfx = format!("backbone.language_model.layers.{li}");
                let (dk_buf, dv_buf) = slot_kv[li][b];
                let (d_cos, d_sin) = if ly.is_sliding {
                    (d_cos_sl_all as *const c_void, d_sin_sl_all as *const c_void)
                } else {
                    (d_cos_fu_all as *const c_void, d_sin_fu_all as *const c_void)
                };
                sess.rms_norm(d_hidden, Some(ly.in_ln), d_normed, seq_q, d, eps)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_q, d_q_raw)?;
                sess.rms_norm(d_q_raw, Some(ly.q_nw), d_q, seq_q * n_heads, ly.head_dim, eps)?;
                sess.apply_rope_1d(d_q, d_cos, d_sin, seq_q, n_heads, ly.head_dim)?;

                if !ly.is_reused {
                    linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_q, d_k_raw)?;
                    let vp_name = format!("{pfx}.self_attn.v_proj.weight");
                    if model.has_tensor(&vp_name) {
                        linear_device(&mut sess, model, &vp_name, d_normed, seq_q, d_v_raw)?;
                    } else {
                        sess.copy_d2d_f32(d_v_raw, d_k_raw, seq_q * ly.kv_heads * ly.head_dim)?;
                    }
                    sess.rms_norm(d_k_raw, Some(ly.k_nw), d_k_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                    sess.apply_rope_1d(d_k_new, d_cos, d_sin, seq_q, ly.kv_heads, ly.head_dim)?;
                    sess.rms_norm(d_v_raw, None, d_v_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                    let stride = ly.kv_heads * ly.head_dim;
                    sess.copy_d2d_f32(dk_buf, d_k_new, seq_q * stride)?;
                    sess.copy_d2d_f32(dv_buf, d_v_new, seq_q * stride)?;
                }

                let sw = if ly.is_sliding { sliding_window } else { 0 };
                sess.causal_gqa_attn(d_q, dk_buf as *const c_void, dv_buf as *const c_void, d_attn_out, seq_q, seq_q, 0, n_heads, ly.eff_kvh, ly.head_dim, sw)?;
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_q, d_proj_tmp)?;
                sess.rms_norm(d_proj_tmp, Some(ly.pa_ln), d_normed, seq_q, d, eps)?;
                sess.residual_add(d_hidden, d_normed, seq_q * d)?;

                sess.rms_norm(d_hidden, Some(ly.pf_ln), d_normed, seq_q, d, eps)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_q, d_gate)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_q, d_up)?;
                sess.geglu_tanh_inplace(d_gate, d_up, seq_q * ly.mlp_inter)?;
                linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_q, d_proj_tmp)?;
                sess.rms_norm(d_proj_tmp, Some(ly.pff_ln), d_normed, seq_q, d, eps)?;
                sess.residual_add(d_hidden, d_normed, seq_q * d)?;

                if let (Some(d_ple), Some(d_pg), Some(pple_ln)) = (d_ple_out, d_ple_gate, ly.pple_ln) {
                    linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_q, d_pg)?;
                    sess.ple_gate_mul_inplace(d_pg, d_ple, seq_q, num_layers, li, ple_d)?;
                    linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_q, d_proj_tmp)?;
                    sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, seq_q, d, eps)?;
                } else if (ly.layer_scalar - 1.0).abs() > 1e-7 {
                    sess.scale_inplace(d_hidden, ly.layer_scalar, seq_q * d)?;
                }
            }

            sess.rms_norm(d_hidden, Some(d_fin_ln), d_normed, seq_q, d, eps)?;
            let d_last = unsafe { (d_normed as *const f32).add((seq_q - 1) * d) as *const c_void };
            sess.quant_f32_to_q8_1(d_last, d_x_q, d_x_ds, d)?;
            dispatch_dp4a_linear(&mut sess, lm_head_w, Some(d_last), d_x_q, d_x_ds, d_logits, 1)?;
            sess.argmax_rows_2stage(d_logits, d_arg_part_vals, d_arg_part_ids, d_next_ids, 0, 1, vocab)?;
            let mut h_id = [0i32; 1];
            sess.copy_d2h_i32(&mut h_id, d_next_ids)?;
            let t0 = h_id[0].max(0) as u32;
            cur_toks[b] = t0;
            cur_kv_lens[b] = seq_q;
            if t0 == eos_id || t0 == eot_id {
                done[b] = true;
            } else {
                sequences[b].push(t0);
            }
        }
        sess.device_sync()?;
        let prefill_ms = t_prefill0.elapsed().as_secs_f64() * 1000.0;

        // 2. Capture a SINGLE CUDA Graph for a full `B`-sequence batched decode step!
        decode_stream = sess.create_stream()?;
        sess.set_stream(decode_stream)?;

        let record_batched_step = |sess: &mut CudaSession<'_>| -> Result<()> {
            sess.gather_i8_rows_f32(d_step_tok_ids, gpu_embed.d_i8, gpu_embed.d_sc, d_hidden, embed_scale, bsz, d)?;
            if ple_d > 0 {
                let pe = gpu_ple.unwrap();
                let dt = d_tok_ple.unwrap();
                let dp = d_proj_ple.unwrap();
                let do_ = d_ple_out.unwrap();
                let pw = ple_model_proj.unwrap();
                sess.gather_i8_rows_f32(d_step_tok_ids, pe.d_i8, pe.d_sc, dt, ple_embed_scale, bsz, ple_total_dim)?;
                if !matches!(pw, GpuWeight::F16 { .. }) {
                    sess.quant_f32_to_q8_1(d_hidden, d_x_q, d_x_ds, bsz * d)?;
                }
                dispatch_dp4a_linear(sess, pw, Some(d_hidden), d_x_q, d_x_ds, dp, bsz)?;
                sess.ple_init_scale_norm_combine(dp, d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), bsz * num_layers, ple_d, eps)?;
            }
            sess.rms_norm_quant_q8_1(d_hidden, Some(layers[0].in_ln), None, d_x_q, d_x_ds, bsz, d, eps)?;

            let last_layer = num_layers - 1;
            for li in 0..num_layers {
                let ly = &layers[li];
                let (d_cos_all, d_sin_all) = if ly.is_sliding {
                    (d_cos_sl_all as *const c_void, d_sin_sl_all as *const c_void)
                } else {
                    (d_cos_fu_all as *const c_void, d_sin_fu_all as *const c_void)
                };
                let do_kv = !ly.is_reused;
                // A. Batched M=B QKV (1 Blackwell FP4 TC launch for all B sequences!)
                if do_kv {
                    dispatch_dp4a_qkv(sess, ly.q_proj, ly.k_proj.unwrap(), ly.v_proj.unwrap(), None, d_x_q, d_x_ds, d_q_raw, d_k_raw, d_v_raw, bsz)?;
                } else {
                    dispatch_dp4a_linear(sess, ly.q_proj, None, d_x_q, d_x_ds, d_q_raw, bsz)?;
                }
                // B. Per-slot 1-token Mega-Fused Attention + Q8_1 quant into row `b` of `(d_x_q, d_x_ds)`
                let sw = if ly.is_sliding { sliding_window } else { 0 };
                let q_dim = n_heads * ly.head_dim;
                let kv_dim = ly.kv_heads * ly.head_dim;
                let ds_row_bytes = (q_dim / 32) * 8;
                for b in 0..bsz {
                    let (dk_b, dv_b) = slot_kv[li][b];
                    let dq_b = unsafe { (d_q_raw as *mut f32).add(b * q_dim) as *mut c_void };
                    let dk_raw_b = unsafe { (d_k_raw as *mut f32).add(b * kv_dim) as *mut c_void };
                    let dv_raw_b = unsafe { (d_v_raw as *mut f32).add(b * kv_dim) as *mut c_void };
                    let dxq_b = unsafe { (d_x_q as *mut u8).add(b * q_dim) as *mut c_void };
                    let dxds_b = unsafe { (d_x_ds as *mut u8).add(b * ds_row_bytes) as *mut c_void };
                    let meta_b = unsafe { (d_slot_meta as *const i32).add(b * 4) as *const c_void };
                    sess.causal_gqa_fused_qkv_norm_rope_quant(
                        dq_b, dk_raw_b, dv_raw_b, ly.q_nw, ly.k_nw, d_cos_all, d_sin_all,
                        dk_b, dv_b, dxq_b, dxds_b, meta_b,
                        1, n_heads, ly.eff_kvh, ly.head_dim, sw, eps, do_kv,
                    )?;
                }
                // C. Batched M=B O-proj + Post-Attn Norm + Res + Pre-FF Norm
                dispatch_dp4a_linear(sess, ly.o_proj, None, d_x_q, d_x_ds, d_proj_tmp, bsz)?;
                sess.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, ly.pa_ln, Some(ly.pf_ln), d_x_q, d_x_ds, bsz, d, eps)?;
                // D. Batched M=B Mega-Fused MLP (Blackwell NVFP4 1-launch Dual-GeGLU -> down_proj!)
                if let (
                    GpuWeight::NvFp4 { d_fp4: gf, d_sc: gs, alpha: ag, n: ni, k: ki },
                    GpuWeight::NvFp4 { d_fp4: uf, d_sc: us, alpha: au, .. },
                    GpuWeight::NvFp4 { d_fp4: df, d_sc: ds, alpha: ad, n: nd, .. },
                ) = (ly.gate_proj, ly.up_proj, ly.down_proj) {
                    sess.gemm_nvfp4_mlp_fused_from_q8(d_x_q, d_x_ds, gf, gs, ag, uf, us, au, df, ds, ad, d_proj_tmp, bsz, nd.min(ki), ni)?;
                } else {
                    dispatch_dp4a_dual_geglu_quant(sess, ly.gate_proj, ly.up_proj, None, d_x_q, d_x_ds, d_x_q2, d_x_ds2, d_gate, d_up, bsz)?;
                    dispatch_dp4a_linear(sess, ly.down_proj, None, d_x_q2, d_x_ds2, d_proj_tmp, bsz)?;
                }
                // E. Batched M=B PLE + Next-Layer Input-Norm (or Final Norm)
                let w_next = if li < last_layer { layers[li + 1].in_ln } else { d_fin_ln };
                if let (Some(d_ple), Some(d_pg), Some(pg_w), Some(pp_w), Some(pple_ln)) =
                    (d_ple_out, d_ple_gate, ly.ple_gate, ly.ple_proj, ly.pple_ln)
                {
                    sess.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, ly.pff_ln, None, d_x_q, d_x_ds, bsz, d, eps)?;
                    dispatch_ple_gate_mul_quant(sess, pg_w, d_x_q, d_x_ds, d_ple, d_x_q2, d_x_ds2, d_pg, bsz, ple_d, num_layers, li)?;
                    dispatch_dp4a_linear(sess, pp_w, None, d_x_q2, d_x_ds2, d_proj_tmp, bsz)?;
                    sess.post_ple_res_scale_next_norm_quant(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, w_next, None, d_x_q, d_x_ds, bsz, d, eps)?;
                } else {
                    sess.post_ple_res_scale_next_norm_quant(d_hidden, d_proj_tmp, ly.pff_ln, ly.layer_scalar, w_next, None, d_x_q, d_x_ds, bsz, d, eps)?;
                }
            }

            // F. Batched M=B lm_head + parallel argmax across all B rows!
            match lm_head_w {
                GpuWeight::Q4_0 { d_pk, d_sc, n, k: kw } => {
                    sess.launch_lm_head_argmax_q4_0_dp4a(d_x_q, d_x_ds, d_pk, d_sc, d_arg_part_vals, d_arg_part_ids, bsz, n, kw, true)?;
                    sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, std::ptr::null(), d_next_ids, 0, bsz)?;
                }
                GpuWeight::Int8 { d_q8, d_sc, n, k: kw } => {
                    sess.launch_lm_head_argmax_q8_dp4a(d_x_q, d_x_ds, d_q8, d_sc, d_arg_part_vals, d_arg_part_ids, bsz, n, kw, true)?;
                    sess.launch_argmax_stage2_shortlist(d_arg_part_vals, d_arg_part_ids, std::ptr::null(), d_next_ids, 0, bsz)?;
                }
                _ => {
                    dispatch_dp4a_linear(sess, lm_head_w, None, d_x_q, d_x_ds, d_logits, bsz)?;
                    sess.argmax_rows_2stage(d_logits, d_arg_part_vals, d_arg_part_ids, d_next_ids, 0, bsz, vocab)?;
                }
            }
            Ok(())
        };

        // Capture CUDA Graph on decode_stream
        sess.begin_capture(decode_stream)?;
        match record_batched_step(&mut sess) {
            Ok(()) => {
                graph_exec = sess.end_capture_and_instantiate(decode_stream)?;
            }
            Err(e) => {
                let _ = sess.end_capture_and_instantiate(decode_stream);
                return Err(e);
            }
        }

        let t_dec0 = Instant::now();
        let mut h_tok_in = vec![0i32; bsz];
        let mut h_meta = vec![0i32; bsz * 4];
        let mut h_next = vec![0i32; bsz];
        let mut decode_gen_tokens = 0usize;

        for _step in 1..max_new_tokens {
            if done.iter().all(|&d_flag| d_flag) {
                break;
            }
            for b in 0..bsz {
                h_tok_in[b] = cur_toks[b] as i32;
                let pos = cur_kv_lens[b].min(max_seq_kv - 2) as i32;
                h_meta[b * 4] = pos;
                h_meta[b * 4 + 1] = pos + 1;
                h_meta[b * 4 + 2] = 0;
                h_meta[b * 4 + 3] = 0;
            }
            sess.copy_h2d_async_i32(d_step_tok_ids, &h_tok_in, decode_stream)?;
            sess.copy_h2d_async_i32(d_slot_meta, &h_meta, decode_stream)?;
            sess.launch_graph(graph_exec, decode_stream)?;
            sess.copy_d2h_async_i32(&mut h_next, d_next_ids, decode_stream)?;
            sess.stream_sync(decode_stream)?;

            for b in 0..bsz {
                if !done[b] {
                    cur_kv_lens[b] += 1;
                    let tok = h_next[b].max(0) as u32;
                    cur_toks[b] = tok;
                    if tok == eos_id || tok == eot_id {
                        done[b] = true;
                    } else {
                        sequences[b].push(tok);
                        decode_gen_tokens += 1;
                    }
                }
            }
        }
        let decode_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let decode_ms = decode_s * 1000.0;
        let agg_tok_s = (decode_gen_tokens as f64) / decode_s;
        let total_generated_tokens: usize = sequences.iter().map(|s| s.len()).sum();

        Ok(CudaBatchedChatOut {
            sequences,
            total_generated_tokens,
            prefill_ms,
            decode_ms,
            aggregate_decode_tok_s: agg_tok_s,
            per_seq_decode_tok_s: agg_tok_s / (bsz as f64),
        })
    })();

    let _ = sess.set_stream(std::ptr::null_mut());
    if !graph_exec.is_null() {
        sess.destroy_graph_exec(graph_exec);
    }
    if !decode_stream.is_null() {
        sess.destroy_stream(decode_stream);
    }
    allocs.free_all(&mut sess);
    res
}

/// One parallel trajectory produced by DeepConf (`run_batched_deepconf_cuda`).
#[derive(Debug, Clone)]
pub struct DeepConfBranch {
    pub token_ids: Vec<u32>,
    pub mean_logprob: f32,
    pub bottom10_win_logprob: f32,
    pub head_logprob: f32,
    pub tail_logprob: f32,
    pub pruned_early: bool,
}

/// Output of `run_batched_deepconf_cuda`: `B` parallel trajectories sharing 1× prefill & 1 CUDA Graph.
#[derive(Debug, Clone)]
pub struct CudaDeepConfOut {
    pub branches: Vec<DeepConfBranch>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[inline]
fn xorshift64_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Sample 1 token from top-32 `(vals, ids)` with exact full-vocab `row_lse`:
/// - `slot == 0`: exact greedy argmax (`T = 0.0`) anchor
/// - `slot >= 1`: exact `temperature` + `top_p` nucleus sample
/// Returns `(chosen_token_id, exact_log_prob_at_T1)`.
fn sample_top32_with_exact_logprob(
    vals: &[f32],
    ids: &[i32],
    row_lse: f32,
    greedy: bool,
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> (u32, f32) {
    if greedy || temperature <= 1e-4 {
        let tok = ids[0].max(0) as u32;
        let lp = (vals[0] - row_lse).min(0.0);
        return (tok, lp);
    }
    let inv_t = 1.0f32 / temperature.max(1e-3);
    let max_v = vals[0];
    let mut probs = [0.0f32; 32];
    let mut sum = 0.0f32;
    for k in 0..32 {
        let p = ((vals[k] - max_v) * inv_t).exp();
        probs[k] = p;
        sum += p;
    }
    let inv_s = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    let mut cum = 0.0f32;
    let mut cut = 32usize;
    for k in 0..32 {
        probs[k] *= inv_s;
        cum += probs[k];
        if cum >= top_p && k >= 1 {
            cut = k + 1;
            break;
        }
    }
    let mut r = xorshift64_f32(rng_state) * cum;
    let mut chosen = 0usize;
    for k in 0..cut {
        r -= probs[k];
        if r <= 0.0 {
            chosen = k;
            break;
        }
    }
    let tok = ids[chosen].max(0) as u32;
    let lp = (vals[chosen] - row_lse).min(0.0);
    (tok, lp)
}

/// DeepConf + Consilience Batched Parallel Thinking (`B = 2..=8`) inside a SINGLE CUDA Graph!
/// Shares 1× prefill (`0.3 ms` D2D KV fanout), supports zero-drift `lora: Option<&LoraAdapter>`,
/// computes exact full-262K-vocab token log-probs via `logits_top32_stats_f32_kernel`, and performs
/// DeepConf sliding-window (`W=32`) early-pruning of wandering branches mid-generation!
pub fn run_batched_deepconf_cuda(
    backend: &CudaBackend,
    model: &MappedModel,
    prompt_ids: &[u32],
    bsz: usize,
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    eos_id: u32,
    eot_id: u32,
    lora: Option<&LoraAdapter>,
) -> Result<CudaDeepConfOut> {
    ensure!(bsz >= 1 && bsz <= 8, "run_batched_deepconf_cuda supports B in 1..=8, got {bsz}");
    ensure!(!prompt_ids.is_empty(), "prompt_ids cannot be empty");
    if max_new_tokens == 0 {
        return Ok(CudaDeepConfOut {
            branches: vec![
                DeepConfBranch {
                    token_ids: Vec::new(),
                    mean_logprob: 0.0,
                    bottom10_win_logprob: 0.0,
                    head_logprob: 0.0,
                    tail_logprob: 0.0,
                    pruned_early: false,
                };
                bsz
            ],
            prefill_ms: 0.0,
            decode_ms: 0.0,
        });
    }

    let m = &model.manifest;
    let d = m.hidden_size;
    let n_heads = m.num_attention_heads;
    let num_layers = m.num_layers;
    let eps = m.rms_norm_eps;
    let vocab = m.vocab_size;
    let sliding_window = m.sliding_window;
    let ple_d = m.ple_hidden_size;
    let ple_total_dim = num_layers * ple_d;
    let embed_scale = (d as f32).sqrt();
    let ple_embed_scale = (ple_d as f32).sqrt();
    let softcap = 30.0f32;
    let seq_q = prompt_ids.len();
    let max_seq_kv = seq_q + max_new_tokens + 4;

    let mut sess = backend.lock_session()?;
    let mut allocs = TempGpuAllocs::new();
    let mut decode_stream: *mut c_void = std::ptr::null_mut();
    let mut graph_exec: *mut c_void = std::ptr::null_mut();

    let res = (|| -> Result<CudaDeepConfOut> {
        let t_prefill0 = Instant::now();
        let gpu_embed = try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens.weight")?
            .ok_or_else(|| anyhow::anyhow!("DeepConf CUDA decode requires INT8 embed_tokens"))?;
        let gpu_ple = if ple_d > 0 {
            try_resolve_embed_i8(&mut sess, model, "backbone.language_model.embed_tokens_per_layer.weight")?
        } else {
            None
        };

        let mut max_head_dim = 0usize;
        let mut max_kv_heads = 0usize;
        let mut max_mlp_inter = 0usize;
        let mut max_lora_r = 0usize;
        let mut sliding_hd = 0usize;
        let mut full_hd = 0usize;
        let mut layers: Vec<ResolvedLayer> = Vec::with_capacity(num_layers);
        let mut slot_kv: Vec<Vec<(*mut c_void, *mut c_void)>> = Vec::with_capacity(num_layers);

        let donor_sliding_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "sliding_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));
        let donor_full_idx = (0..num_layers)
            .rfind(|&l| m.layer_types[l] == "full_attention" && m.kv_sharing_modes[l].as_deref() == Some("store"));

        for li in 0..num_layers {
            let pfx = format!("backbone.language_model.layers.{li}");
            let is_sliding = m.layer_types.get(li).map(|s| s == "sliding_attention").unwrap_or(true);
            let head_dim = m.layer_head_dims[li];
            if is_sliding { sliding_hd = head_dim; } else { full_hd = head_dim; }
            let kv_heads = m.layer_kv_heads[li];
            let is_reused = m.kv_sharing_modes[li].as_deref() == Some("reuse");
            let donor = if is_reused {
                if is_sliding { donor_sliding_idx.unwrap() } else { donor_full_idx.unwrap() }
            } else {
                li
            };
            let eff_kvh = m.layer_kv_heads[donor];
            max_head_dim = max_head_dim.max(head_dim);
            max_kv_heads = max_kv_heads.max(eff_kvh);

            let mut kv_for_layer: Vec<(*mut c_void, *mut c_void)> = Vec::with_capacity(bsz);
            if is_reused {
                for b in 0..bsz {
                    kv_for_layer.push(slot_kv[donor][b]);
                }
            } else {
                let kv_elems = max_seq_kv * kv_heads * head_dim;
                for _b in 0..bsz {
                    let dk = allocs.alloc_f32(&mut sess, kv_elems)?;
                    let dv = allocs.alloc_f32(&mut sess, kv_elems)?;
                    kv_for_layer.push((dk, dv));
                }
            }

            let in_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.input_layernorm.weight"))?;
            let q_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"))?;
            let q_nw = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.q_norm.weight"))?;
            let (k_proj, v_proj, k_nw) = if !is_reused {
                let kp = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"))?;
                let vp_name = format!("{pfx}.self_attn.v_proj.weight");
                let vp = if model.has_tensor(&vp_name) {
                    resolve_gpu_weight(&mut sess, model, &vp_name)?
                } else {
                    kp
                };
                let kn = cached_norm_w(&mut sess, model, &format!("{pfx}.self_attn.k_norm.weight"))?;
                (Some(kp), Some(vp), kn)
            } else {
                (None, None, std::ptr::null())
            };
            let o_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"))?;
            let pa_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_attention_layernorm.weight"))?;
            let pf_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.pre_feedforward_layernorm.weight"))?;
            let gate_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"))?;
            let up_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"))?;
            let down_proj = resolve_gpu_weight(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"))?;
            let mlp_inter = gate_proj.out_dim();
            max_mlp_inter = max_mlp_inter.max(mlp_inter);
            let pff_ln = cached_norm_w(&mut sess, model, &format!("{pfx}.post_feedforward_layernorm.weight"))?;

            let q_lora = resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.q_proj.weight"))?;
            let o_lora = resolve_lora_proj(&mut sess, lora, &format!("{pfx}.self_attn.o_proj.weight"))?;
            let gate_lora = resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.gate_proj.weight"))?;
            let up_lora = resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.up_proj.weight"))?;
            let down_lora = resolve_lora_proj(&mut sess, lora, &format!("{pfx}.mlp.down_proj.weight"))?;
            for lp in [q_lora, o_lora, gate_lora, up_lora, down_lora].into_iter().flatten() {
                max_lora_r = max_lora_r.max(lp.r);
            }

            let (ple_gate, ple_proj, pple_ln) = if ple_d > 0 && model.has_tensor(&format!("{pfx}.per_layer_input_gate.weight")) {
                (
                    Some(resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"))?),
                    Some(resolve_gpu_weight(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"))?),
                    Some(cached_norm_w(&mut sess, model, &format!("{pfx}.post_per_layer_input_norm.weight"))?),
                )
            } else {
                (None, None, None)
            };
            let layer_scalar = if model.has_tensor(&format!("{pfx}.layer_scalar")) {
                model.tensor_f32(&format!("{pfx}.layer_scalar"))?[0]
            } else {
                1.0
            };

            layers.push(ResolvedLayer {
                is_sliding,
                head_dim,
                kv_heads,
                eff_kvh,
                is_reused,
                mlp_inter,
                layer_scalar,
                in_ln,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_nw,
                k_nw,
                pa_ln,
                pf_ln,
                gate_proj,
                up_proj,
                down_proj,
                pff_ln,
                ple_gate,
                ple_proj,
                pple_ln,
                dk_buf: std::ptr::null_mut(),
                dv_buf: std::ptr::null_mut(),
                q_lora,
                k_lora: None,
                v_lora: None,
                o_lora,
                gate_lora,
                up_lora,
                down_lora,
            });
            slot_kv.push(kv_for_layer);
        }

        let d_fin_ln = cached_norm_w(&mut sess, model, "backbone.language_model.norm.weight")?;
        let (d_ple_nw, ple_model_proj) = if ple_d > 0 {
            (
                Some(cached_norm_w(&mut sess, model, "backbone.language_model.per_layer_projection_norm.weight")?),
                Some(resolve_gpu_weight(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight")?),
            )
        } else {
            (None, None)
        };
        let (lm_view, lm_shape) = model.lm_head_view()?;
        let lm_head_w = resolve_gpu_weight_view(&mut sess, lm_view, lm_shape)?;

        let (cos_sl, sin_sl) = if sliding_hd > 0 {
            build_rope_1d(max_seq_kv, 0, sliding_hd, m.rope_sliding_theta, 1.0)
        } else {
            (Vec::new(), Vec::new())
        };
        let (cos_fu, sin_fu) = if full_hd > 0 {
            build_rope_1d(max_seq_kv, 0, full_hd, m.rope_full_theta, m.rope_full_partial_rotary_factor)
        } else {
            (Vec::new(), Vec::new())
        };
        let d_cos_sl_all = allocs.alloc_f32(&mut sess, cos_sl.len().max(1))?;
        let d_sin_sl_all = allocs.alloc_f32(&mut sess, sin_sl.len().max(1))?;
        let d_cos_fu_all = allocs.alloc_f32(&mut sess, cos_fu.len().max(1))?;
        let d_sin_fu_all = allocs.alloc_f32(&mut sess, sin_fu.len().max(1))?;
        if !cos_sl.is_empty() {
            sess.copy_h2d_f32(d_cos_sl_all, &cos_sl)?;
            sess.copy_h2d_f32(d_sin_sl_all, &sin_sl)?;
        }
        if !cos_fu.is_empty() {
            sess.copy_h2d_f32(d_cos_fu_all, &cos_fu)?;
            sess.copy_h2d_f32(d_sin_fu_all, &sin_fu)?;
        }

        let work_rows = seq_q.max(bsz);
        let d_hidden = allocs.alloc_f32(&mut sess, work_rows * d)?;
        let d_normed = allocs.alloc_f32(&mut sess, work_rows * d)?;
        let d_q_raw = allocs.alloc_f32(&mut sess, work_rows * n_heads * max_head_dim)?;
        let d_q = allocs.alloc_f32(&mut sess, work_rows * n_heads * max_head_dim)?;
        let d_k_raw = allocs.alloc_f32(&mut sess, work_rows * max_kv_heads * max_head_dim)?;
        let d_v_raw = allocs.alloc_f32(&mut sess, work_rows * max_kv_heads * max_head_dim)?;
        let d_k_new = allocs.alloc_f32(&mut sess, work_rows * max_kv_heads * max_head_dim)?;
        let d_v_new = allocs.alloc_f32(&mut sess, work_rows * max_kv_heads * max_head_dim)?;
        let d_attn_out = allocs.alloc_f32(&mut sess, work_rows * n_heads * max_head_dim)?;
        let d_proj_tmp = allocs.alloc_f32(&mut sess, work_rows * d)?;
        let d_gate = allocs.alloc_f32(&mut sess, work_rows * max_mlp_inter)?;
        let d_up = allocs.alloc_f32(&mut sess, work_rows * max_mlp_inter)?;
        let d_lora_z = allocs.alloc_f32(&mut sess, (work_rows * max_lora_r.max(1)).max(1))?;

        let max_q_dim = (n_heads * max_head_dim).max(d).max(max_mlp_inter);
        let d_x_q = allocs.alloc_bytes(&mut sess, bsz * max_q_dim)?;
        let d_x_ds = allocs.alloc_bytes(&mut sess, bsz * (max_q_dim / 32) * 8)?;
        let d_x_q2 = allocs.alloc_bytes(&mut sess, bsz * max_q_dim)?;
        let d_x_ds2 = allocs.alloc_bytes(&mut sess, bsz * (max_q_dim / 32) * 8)?;

        let (d_tok_ple, d_proj_ple, d_ple_out, d_ple_gate) = if ple_d > 0 {
            (
                Some(allocs.alloc_f32(&mut sess, work_rows * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, work_rows * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, work_rows * ple_total_dim)?),
                Some(allocs.alloc_f32(&mut sess, work_rows * ple_d)?),
            )
        } else {
            (None, None, None, None)
        };

        let d_logits = allocs.alloc_f32(&mut sess, bsz * vocab)?;
        let d_top32_vals = allocs.alloc_f32(&mut sess, bsz * 32)?;
        let d_top32_ids = allocs.alloc_bytes(&mut sess, bsz * 32 * 4)?;
        let d_row_lse = allocs.alloc_f32(&mut sess, bsz)?;
        let d_step_tok_ids = allocs.alloc_bytes(&mut sess, seq_q.max(bsz) * 4)?;
        let d_slot_meta = allocs.alloc_bytes(&mut sess, bsz * 16)?;

        // 1. SINGLE Shared Prefill into slot 0 + 0.3ms D2D KV fanout to slots 1..B!
        let p_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        sess.copy_h2d_i32(d_step_tok_ids, &p_i32)?;
        sess.gather_i8_rows_f32(d_step_tok_ids, gpu_embed.d_i8, gpu_embed.d_sc, d_hidden, embed_scale, seq_q, d)?;
        if ple_d > 0 {
            let pe = gpu_ple.unwrap();
            let dt = d_tok_ple.unwrap();
            let dp = d_proj_ple.unwrap();
            let do_ = d_ple_out.unwrap();
            sess.gather_i8_rows_f32(d_step_tok_ids, pe.d_i8, pe.d_sc, dt, ple_embed_scale, seq_q, ple_total_dim)?;
            linear_device(&mut sess, model, "backbone.language_model.per_layer_model_projection.weight", d_hidden, seq_q, dp)?;
            sess.ple_init_scale_norm_combine(dp, d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), seq_q * num_layers, ple_d, eps)?;
        }

        for li in 0..num_layers {
            let ly = &layers[li];
            let pfx = format!("backbone.language_model.layers.{li}");
            let (dk0, dv0) = slot_kv[li][0];
            let (d_cos, d_sin) = if ly.is_sliding {
                (d_cos_sl_all as *const c_void, d_sin_sl_all as *const c_void)
            } else {
                (d_cos_fu_all as *const c_void, d_sin_fu_all as *const c_void)
            };
            sess.rms_norm(d_hidden, Some(ly.in_ln), d_normed, seq_q, d, eps)?;
            linear_device(&mut sess, model, &format!("{pfx}.self_attn.q_proj.weight"), d_normed, seq_q, d_q_raw)?;
            apply_lora_prefill(&mut sess, ly.q_lora, d_normed, d_lora_z, d_q_raw, seq_q)?;
            sess.rms_norm(d_q_raw, Some(ly.q_nw), d_q, seq_q * n_heads, ly.head_dim, eps)?;
            sess.apply_rope_1d(d_q, d_cos, d_sin, seq_q, n_heads, ly.head_dim)?;

            if !ly.is_reused {
                linear_device(&mut sess, model, &format!("{pfx}.self_attn.k_proj.weight"), d_normed, seq_q, d_k_raw)?;
                let vp_name = format!("{pfx}.self_attn.v_proj.weight");
                if model.has_tensor(&vp_name) {
                    linear_device(&mut sess, model, &vp_name, d_normed, seq_q, d_v_raw)?;
                } else {
                    sess.copy_d2d_f32(d_v_raw, d_k_raw, seq_q * ly.kv_heads * ly.head_dim)?;
                }
                sess.rms_norm(d_k_raw, Some(ly.k_nw), d_k_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                sess.apply_rope_1d(d_k_new, d_cos, d_sin, seq_q, ly.kv_heads, ly.head_dim)?;
                sess.rms_norm(d_v_raw, None, d_v_new, seq_q * ly.kv_heads, ly.head_dim, eps)?;
                let n_kv = seq_q * ly.kv_heads * ly.head_dim;
                for b in 0..bsz {
                    let (dk_b, dv_b) = slot_kv[li][b];
                    sess.copy_d2d_f32(dk_b, d_k_new, n_kv)?;
                    sess.copy_d2d_f32(dv_b, d_v_new, n_kv)?;
                }
            }

            let sw = if ly.is_sliding { sliding_window } else { 0 };
            sess.causal_gqa_attn(d_q, dk0 as *const c_void, dv0 as *const c_void, d_attn_out, seq_q, seq_q, 0, n_heads, ly.eff_kvh, ly.head_dim, sw)?;
            linear_device(&mut sess, model, &format!("{pfx}.self_attn.o_proj.weight"), d_attn_out, seq_q, d_proj_tmp)?;
            apply_lora_prefill(&mut sess, ly.o_lora, d_attn_out, d_lora_z, d_proj_tmp, seq_q)?;
            sess.rms_norm(d_proj_tmp, Some(ly.pa_ln), d_normed, seq_q, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_q * d)?;

            sess.rms_norm(d_hidden, Some(ly.pf_ln), d_normed, seq_q, d, eps)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.gate_proj.weight"), d_normed, seq_q, d_gate)?;
            apply_lora_prefill(&mut sess, ly.gate_lora, d_normed, d_lora_z, d_gate, seq_q)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.up_proj.weight"), d_normed, seq_q, d_up)?;
            apply_lora_prefill(&mut sess, ly.up_lora, d_normed, d_lora_z, d_up, seq_q)?;
            sess.geglu_tanh_inplace(d_gate, d_up, seq_q * ly.mlp_inter)?;
            linear_device(&mut sess, model, &format!("{pfx}.mlp.down_proj.weight"), d_gate, seq_q, d_proj_tmp)?;
            apply_lora_prefill(&mut sess, ly.down_lora, d_gate, d_lora_z, d_proj_tmp, seq_q)?;
            sess.rms_norm(d_proj_tmp, Some(ly.pff_ln), d_normed, seq_q, d, eps)?;
            sess.residual_add(d_hidden, d_normed, seq_q * d)?;

            if let (Some(d_ple), Some(d_pg), Some(pple_ln)) = (d_ple_out, d_ple_gate, ly.pple_ln) {
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_input_gate.weight"), d_hidden, seq_q, d_pg)?;
                sess.ple_gate_mul_inplace(d_pg, d_ple, seq_q, num_layers, li, ple_d)?;
                linear_device(&mut sess, model, &format!("{pfx}.per_layer_projection.weight"), d_pg, seq_q, d_proj_tmp)?;
                sess.post_ple_norm_res_scale(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, seq_q, d, eps)?;
            } else if (ly.layer_scalar - 1.0).abs() > 1e-7 {
                sess.scale_inplace(d_hidden, ly.layer_scalar, seq_q * d)?;
            }
        }

        sess.rms_norm(d_hidden, Some(d_fin_ln), d_normed, seq_q, d, eps)?;
        let d_last = unsafe { (d_normed as *const f32).add((seq_q - 1) * d) as *const c_void };
        sess.quant_f32_to_q8_1(d_last, d_x_q, d_x_ds, d)?;
        dispatch_dp4a_linear(&mut sess, lm_head_w, Some(d_last), d_x_q, d_x_ds, d_logits, 1)?;
        sess.logits_top32_stats(d_logits, d_top32_vals, d_top32_ids, d_row_lse, 1, vocab, softcap)?;

        let mut h_t32_v0 = [0.0f32; 32];
        let mut h_t32_i0 = [0i32; 32];
        let mut h_lse0 = [0.0f32; 1];
        sess.copy_d2h_f32(&mut h_t32_v0, d_top32_vals)?;
        sess.copy_d2h_i32(&mut h_t32_i0, d_top32_ids)?;
        sess.copy_d2h_f32(&mut h_lse0, d_row_lse)?;
        sess.device_sync()?;
        let prefill_ms = t_prefill0.elapsed().as_secs_f64() * 1000.0;

        let mut sequences: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); bsz];
        let mut logprobs: Vec<Vec<f32>> = vec![Vec::with_capacity(max_new_tokens); bsz];
        let mut cur_toks = vec![0u32; bsz];
        let mut cur_kv_lens = vec![seq_q; bsz];
        let mut done = vec![false; bsz];
        let mut pruned_early = vec![false; bsz];
        let mut rng_states: Vec<u64> = (0..bsz)
            .map(|b| 0x9E37_79B9_7F4A_7C15u64 ^ ((b as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)) ^ (seq_q as u64))
            .collect();

        for b in 0..bsz {
            let (t0, lp0) = sample_top32_with_exact_logprob(
                &h_t32_v0,
                &h_t32_i0,
                h_lse0[0],
                b == 0,
                temperature,
                top_p,
                &mut rng_states[b],
            );
            cur_toks[b] = t0;
            if t0 == eos_id || t0 == eot_id {
                done[b] = true;
            } else {
                sequences[b].push(t0);
                logprobs[b].push(lp0);
            }
        }

        // 2. Capture SINGLE CUDA Graph for `M = B` decode + LoRA + full-vocab Top-32 logprobs!
        decode_stream = sess.create_stream()?;
        sess.set_stream(decode_stream)?;

        let record_deepconf_step = |sess: &mut CudaSession<'_>| -> Result<()> {
            sess.gather_i8_rows_f32(d_step_tok_ids, gpu_embed.d_i8, gpu_embed.d_sc, d_hidden, embed_scale, bsz, d)?;
            if ple_d > 0 {
                let pe = gpu_ple.unwrap();
                let dt = d_tok_ple.unwrap();
                let dp = d_proj_ple.unwrap();
                let do_ = d_ple_out.unwrap();
                let pw = ple_model_proj.unwrap();
                sess.gather_i8_rows_f32(d_step_tok_ids, pe.d_i8, pe.d_sc, dt, ple_embed_scale, bsz, ple_total_dim)?;
                if !matches!(pw, GpuWeight::F16 { .. }) {
                    sess.quant_f32_to_q8_1(d_hidden, d_x_q, d_x_ds, bsz * d)?;
                }
                dispatch_dp4a_linear(sess, pw, Some(d_hidden), d_x_q, d_x_ds, dp, bsz)?;
                sess.ple_init_scale_norm_combine(dp, d_ple_nw.unwrap(), dt, do_, (d as f32).powf(-0.5), bsz * num_layers, ple_d, eps)?;
            }
            sess.rms_norm_quant_q8_1(d_hidden, Some(layers[0].in_ln), None, d_x_q, d_x_ds, bsz, d, eps)?;

            let last_layer = num_layers - 1;
            for li in 0..num_layers {
                let ly = &layers[li];
                let (d_cos_all, d_sin_all) = if ly.is_sliding {
                    (d_cos_sl_all as *const c_void, d_sin_sl_all as *const c_void)
                } else {
                    (d_cos_fu_all as *const c_void, d_sin_fu_all as *const c_void)
                };
                let do_kv = !ly.is_reused;
                if do_kv {
                    dispatch_dp4a_qkv(sess, ly.q_proj, ly.k_proj.unwrap(), ly.v_proj.unwrap(), None, d_x_q, d_x_ds, d_q_raw, d_k_raw, d_v_raw, bsz)?;
                } else {
                    dispatch_dp4a_linear(sess, ly.q_proj, None, d_x_q, d_x_ds, d_q_raw, bsz)?;
                }
                apply_lora_decode(sess, ly.q_lora, d_x_q, d_x_ds, d_lora_z, d_q_raw, bsz)?;

                let sw = if ly.is_sliding { sliding_window } else { 0 };
                let q_dim = n_heads * ly.head_dim;
                let kv_dim = ly.kv_heads * ly.head_dim;
                let ds_row_bytes = (q_dim / 32) * 8;
                for b in 0..bsz {
                    let (dk_b, dv_b) = slot_kv[li][b];
                    let dq_b = unsafe { (d_q_raw as *mut f32).add(b * q_dim) as *mut c_void };
                    let dk_raw_b = unsafe { (d_k_raw as *mut f32).add(b * kv_dim) as *mut c_void };
                    let dv_raw_b = unsafe { (d_v_raw as *mut f32).add(b * kv_dim) as *mut c_void };
                    let dxq_b = unsafe { (d_x_q as *mut u8).add(b * q_dim) as *mut c_void };
                    let dxds_b = unsafe { (d_x_ds as *mut u8).add(b * ds_row_bytes) as *mut c_void };
                    let meta_b = unsafe { (d_slot_meta as *const i32).add(b * 4) as *const c_void };
                    sess.causal_gqa_fused_qkv_norm_rope_quant(
                        dq_b, dk_raw_b, dv_raw_b, ly.q_nw, ly.k_nw, d_cos_all, d_sin_all,
                        dk_b, dv_b, dxq_b, dxds_b, meta_b,
                        1, n_heads, ly.eff_kvh, ly.head_dim, sw, eps, do_kv,
                    )?;
                }
                dispatch_dp4a_linear(sess, ly.o_proj, None, d_x_q, d_x_ds, d_proj_tmp, bsz)?;
                apply_lora_decode(sess, ly.o_lora, d_x_q, d_x_ds, d_lora_z, d_proj_tmp, bsz)?;
                sess.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, ly.pa_ln, Some(ly.pf_ln), d_x_q, d_x_ds, bsz, d, eps)?;

                if ly.gate_lora.is_some() || ly.up_lora.is_some() {
                    dispatch_dp4a_linear(sess, ly.gate_proj, None, d_x_q, d_x_ds, d_gate, bsz)?;
                    apply_lora_decode(sess, ly.gate_lora, d_x_q, d_x_ds, d_lora_z, d_gate, bsz)?;
                    dispatch_dp4a_linear(sess, ly.up_proj, None, d_x_q, d_x_ds, d_up, bsz)?;
                    apply_lora_decode(sess, ly.up_lora, d_x_q, d_x_ds, d_lora_z, d_up, bsz)?;
                    sess.geglu_tanh_inplace(d_gate, d_up, bsz * ly.mlp_inter)?;
                    sess.quant_f32_to_q8_1(d_gate, d_x_q2, d_x_ds2, bsz * ly.mlp_inter)?;
                    dispatch_dp4a_linear(sess, ly.down_proj, None, d_x_q2, d_x_ds2, d_proj_tmp, bsz)?;
                    apply_lora_decode(sess, ly.down_lora, d_x_q2, d_x_ds2, d_lora_z, d_proj_tmp, bsz)?;
                } else if let (
                    GpuWeight::NvFp4 { d_fp4: gf, d_sc: gs, alpha: ag, n: ni, k: ki },
                    GpuWeight::NvFp4 { d_fp4: uf, d_sc: us, alpha: au, .. },
                    GpuWeight::NvFp4 { d_fp4: df, d_sc: ds, alpha: ad, n: nd, .. },
                ) = (ly.gate_proj, ly.up_proj, ly.down_proj) {
                    sess.gemm_nvfp4_mlp_fused_from_q8(d_x_q, d_x_ds, gf, gs, ag, uf, us, au, df, ds, ad, d_proj_tmp, bsz, nd.min(ki), ni)?;
                } else {
                    dispatch_dp4a_dual_geglu_quant(sess, ly.gate_proj, ly.up_proj, None, d_x_q, d_x_ds, d_x_q2, d_x_ds2, d_gate, d_up, bsz)?;
                    dispatch_dp4a_linear(sess, ly.down_proj, None, d_x_q2, d_x_ds2, d_proj_tmp, bsz)?;
                    apply_lora_decode(sess, ly.down_lora, d_x_q2, d_x_ds2, d_lora_z, d_proj_tmp, bsz)?;
                }

                let w_next = if li < last_layer { layers[li + 1].in_ln } else { d_fin_ln };
                if let (Some(d_ple), Some(d_pg), Some(pg_w), Some(pp_w), Some(pple_ln)) =
                    (d_ple_out, d_ple_gate, ly.ple_gate, ly.ple_proj, ly.pple_ln)
                {
                    sess.post_norm_res_pre_norm_quant_q8_1(d_hidden, d_proj_tmp, ly.pff_ln, None, d_x_q, d_x_ds, bsz, d, eps)?;
                    dispatch_ple_gate_mul_quant(sess, pg_w, d_x_q, d_x_ds, d_ple, d_x_q2, d_x_ds2, d_pg, bsz, ple_d, num_layers, li)?;
                    dispatch_dp4a_linear(sess, pp_w, None, d_x_q2, d_x_ds2, d_proj_tmp, bsz)?;
                    sess.post_ple_res_scale_next_norm_quant(d_hidden, d_proj_tmp, pple_ln, ly.layer_scalar, w_next, None, d_x_q, d_x_ds, bsz, d, eps)?;
                } else {
                    sess.post_ple_res_scale_next_norm_quant(d_hidden, d_proj_tmp, ly.pff_ln, ly.layer_scalar, w_next, None, d_x_q, d_x_ds, bsz, d, eps)?;
                }
            }

            dispatch_dp4a_linear(sess, lm_head_w, None, d_x_q, d_x_ds, d_logits, bsz)?;
            sess.logits_top32_stats(d_logits, d_top32_vals, d_top32_ids, d_row_lse, bsz, vocab, softcap)?;
            Ok(())
        };

        sess.begin_capture(decode_stream)?;
        match record_deepconf_step(&mut sess) {
            Ok(()) => {
                graph_exec = sess.end_capture_and_instantiate(decode_stream)?;
            }
            Err(e) => {
                let _ = sess.end_capture_and_instantiate(decode_stream);
                return Err(e);
            }
        }

        let t_dec0 = Instant::now();
        let mut h_tok_in = vec![0i32; bsz];
        let mut h_meta = vec![0i32; bsz * 4];
        let mut h_t32_v = vec![0.0f32; bsz * 32];
        let mut h_t32_i = vec![0i32; bsz * 32];
        let mut h_lse = vec![0.0f32; bsz];

        for step in 1..max_new_tokens {
            if done.iter().all(|&f| f) {
                break;
            }
            for b in 0..bsz {
                h_tok_in[b] = cur_toks[b] as i32;
                let pos = cur_kv_lens[b].min(max_seq_kv - 2) as i32;
                h_meta[b * 4] = pos;
                h_meta[b * 4 + 1] = pos + 1;
                h_meta[b * 4 + 2] = 0;
                h_meta[b * 4 + 3] = 0;
            }
            sess.copy_h2d_async_i32(d_step_tok_ids, &h_tok_in, decode_stream)?;
            sess.copy_h2d_async_i32(d_slot_meta, &h_meta, decode_stream)?;
            sess.launch_graph(graph_exec, decode_stream)?;
            sess.copy_d2h_async_f32(&mut h_t32_v, d_top32_vals, decode_stream)?;
            sess.copy_d2h_async_i32(&mut h_t32_i, d_top32_ids, decode_stream)?;
            sess.copy_d2h_async_f32(&mut h_lse, d_row_lse, decode_stream)?;
            sess.stream_sync(decode_stream)?;

            for b in 0..bsz {
                if !done[b] {
                    cur_kv_lens[b] += 1;
                    let (tok, lp) = sample_top32_with_exact_logprob(
                        &h_t32_v[b * 32..(b + 1) * 32],
                        &h_t32_i[b * 32..(b + 1) * 32],
                        h_lse[b],
                        b == 0,
                        temperature,
                        top_p,
                        &mut rng_states[b],
                    );
                    cur_toks[b] = tok;
                    if tok == eos_id || tok == eot_id {
                        done[b] = true;
                    } else {
                        sequences[b].push(tok);
                        logprobs[b].push(lp);
                    }
                }
            }

            // DeepConf Online Early-Pruning (W = 32 sliding window after step >= 128!)
            if bsz >= 3 && step >= 128 && step % 16 == 0 {
                let mut best_win = -1e9f32;
                let mut wins = vec![-1e9f32; bsz];
                for b in 0..bsz {
                    if !done[b] && logprobs[b].len() >= 32 {
                        let tail = &logprobs[b][logprobs[b].len() - 32..];
                        let w = tail.iter().sum::<f32>() / 32.0;
                        wins[b] = w;
                        if w > best_win {
                            best_win = w;
                        }
                    }
                }
                for b in 1..bsz {
                    if !done[b] && wins[b] > -1e8 && wins[b] < best_win - 0.55 {
                        done[b] = true;
                        pruned_early[b] = true;
                    }
                }
            }
        }
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

        let mut branches = Vec::with_capacity(bsz);
        for b in 0..bsz {
            let lps = &logprobs[b];
            let n = lps.len();
            let mean_lp = if n > 0 { lps.iter().sum::<f32>() / n as f32 } else { -10.0 };
            let q = (n / 4).max(1);
            let head_lp = if n > 0 { lps[..q.min(n)].iter().sum::<f32>() / q.min(n) as f32 } else { -10.0 };
            let tail_lp = if n > 0 { lps[n.saturating_sub(q)..].iter().sum::<f32>() / q.min(n) as f32 } else { -10.0 };
            // DeepConf Bottom-10% Sliding-Window Confidence (W = 24)
            let b10_lp = if n >= 24 {
                let mut win_means: Vec<f32> = (0..=(n - 24))
                    .map(|i| lps[i..i + 24].iter().sum::<f32>() / 24.0)
                    .collect();
                win_means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let k10 = (win_means.len() / 10).max(1);
                win_means[..k10].iter().sum::<f32>() / k10 as f32
            } else {
                mean_lp
            };
            branches.push(DeepConfBranch {
                token_ids: std::mem::take(&mut sequences[b]),
                mean_logprob: mean_lp,
                bottom10_win_logprob: b10_lp,
                head_logprob: head_lp,
                tail_logprob: tail_lp,
                pruned_early: pruned_early[b],
            });
        }

        Ok(CudaDeepConfOut {
            branches,
            prefill_ms,
            decode_ms,
        })
    })();

    let _ = sess.set_stream(std::ptr::null_mut());
    if !graph_exec.is_null() {
        sess.destroy_graph_exec(graph_exec);
    }
    if !decode_stream.is_null() {
        sess.destroy_stream(decode_stream);
    }
    allocs.free_all(&mut sess);
    res
}
