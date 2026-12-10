use anyhow::{Result, ensure};
use quartz_format::{MappedModel, TensorView};
use quartz_kernels::Backend;

/// Execute `Y[M, N] = X[M, K] * W[N, K]^T (+ bias[N])` dispatching to the backend
/// according to the zero-copy mmap `TensorView` dtype (`fp32`, `fp16`, `int8`, `q4_0`).
pub fn linear_mapped(
    backend: &dyn Backend,
    model: &MappedModel,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    m: usize,
) -> Result<(Vec<f32>, usize)> {
    let (view, shape) = model.tensor_view(weight_name)?;
    ensure!(shape.len() == 2, "Expected 2D weight for {weight_name}, got {:?}", shape);
    let n = shape[0];
    let k = shape[1];
    ensure!(x.len() == m * k, "Linear {weight_name}: x len {} != m({m})*k({k})", x.len());

    let mut y = vec![0.0f32; m * n];
    match view {
        TensorView::F32(w) => backend.gemm_f32(m, n, k, x, w, &mut y)?,
        TensorView::F16(w) => backend.gemm_f16(m, n, k, x, w, &mut y)?,
        TensorView::Int8 { data, scales } => backend.gemm_q8(m, n, k, x, data, scales, &mut y)?,
        TensorView::Q4_0(raw) => backend.gemm_q4_0(m, n, k, x, raw, &mut y)?,
        TensorView::Q3_0(raw) => backend.gemm_q3_0(m, n, k, x, raw, &mut y)?,
        TensorView::NvFp4(raw) => backend.gemm_nvfp4(m, n, k, x, raw, &mut y)?,
    }

    if let Some(b_name) = bias_name {
        if model.has_tensor(b_name) {
            let bias = model.tensor_to_f32_vec(b_name)?;
            ensure!(bias.len() == n, "Bias {b_name} len {} != n({n})", bias.len());
            for i in 0..m {
                let row = &mut y[i * n..(i + 1) * n];
                for j in 0..n {
                    row[j] += bias[j];
                }
            }
        }
    }
    Ok((y, n))
}

/// Exact `Gemma4ClippableLinear`: optional input clamp -> linear -> optional output clamp.
pub fn clippable_linear(
    backend: &dyn Backend,
    model: &MappedModel,
    prefix: &str,
    x: &[f32],
    m: usize,
    use_clipped: bool,
) -> Result<(Vec<f32>, usize)> {
    let weight_name = format!("{prefix}.linear.weight");
    let in_buf: Vec<f32>;
    let x_ref: &[f32] = if use_clipped {
        let imin = model.tensor_f32(&format!("{prefix}.input_min")).map(|s| s[0]).unwrap_or(f32::NEG_INFINITY);
        let imax = model.tensor_f32(&format!("{prefix}.input_max")).map(|s| s[0]).unwrap_or(f32::INFINITY);
        if imin.is_finite() || imax.is_finite() {
            in_buf = x.iter().map(|&v| v.clamp(imin, imax)).collect();
            &in_buf
        } else {
            x
        }
    } else {
        x
    };

    let (mut y, n) = linear_mapped(backend, model, &weight_name, None, x_ref, m)?;

    if use_clipped {
        let omin = model.tensor_f32(&format!("{prefix}.output_min")).map(|s| s[0]).unwrap_or(f32::NEG_INFINITY);
        let omax = model.tensor_f32(&format!("{prefix}.output_max")).map(|s| s[0]).unwrap_or(f32::INFINITY);
        if omin.is_finite() || omax.is_finite() {
            for v in &mut y {
                *v = v.clamp(omin, omax);
            }
        }
    }
    Ok((y, n))
}

/// Apply 1D RoPE (`rotate_half` convention) in-place to a `[seq_len, n_heads, head_dim]` tensor.
pub fn apply_rope_1d_inplace(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    cos: &[f32], // [seq_len, head_dim]
    sin: &[f32], // [seq_len, head_dim]
) {
    let half = head_dim / 2;
    for t in 0..seq_len {
        let c = &cos[t * head_dim..(t + 1) * head_dim];
        let s = &sin[t * head_dim..(t + 1) * head_dim];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                x[base + i] = x1 * c[i] - x2 * s[i];
                x[base + half + i] = x2 * c[half + i] + x1 * s[half + i];
            }
        }
    }
}

/// Precompute 1D RoPE cos/sin tables `[seq_len, head_dim]` for either default sliding RoPE
/// or Gemma 4 proportional RoPE (`partial_rotary_factor < 1.0`).
pub fn build_rope_1d(
    seq_len: usize,
    pos_offset: usize,
    head_dim: usize,
    theta: f32,
    partial_rotary_factor: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let rope_angles = ((partial_rotary_factor * (head_dim as f32)) / 2.0).floor() as usize;
    let mut inv_freq = vec![0.0f32; half];
    for i in 0..rope_angles.min(half) {
        let exp = (2 * i) as f64 / (head_dim as f64);
        inv_freq[i] = (1.0 / (theta as f64).powf(exp)) as f32;
    }

    let mut cos = vec![0.0f32; seq_len * head_dim];
    let mut sin = vec![0.0f32; seq_len * head_dim];
    for t in 0..seq_len {
        let pos = (pos_offset + t) as f32;
        let base = t * head_dim;
        for i in 0..half {
            let angle = pos * inv_freq[i];
            let cv = angle.cos();
            let sv = angle.sin();
            cos[base + i] = cv;
            cos[base + half + i] = cv;
            sin[base + i] = sv;
            sin[base + half + i] = sv;
        }
    }
    (cos, sin)
}
