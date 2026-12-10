use crate::ops::linear_mapped;
use crate::vision::PrepoolVisionPatches;
use anyhow::Result;
use quartz_format::MappedModel;
use quartz_kernels::{Backend, axpy_f32_fast, dot_f32_fast, gelu_exact, layer_norm_rows, pool, softmax_inplace, softplus};

const LN_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct HeadFieldOutput {
    pub field_id: String,
    pub field_type: String,
    pub probs: Vec<f32>,
    pub alpha: Vec<f32>,
    pub epistemic_uncertainty: f32,
    pub multi_probs: Vec<f32>,
    pub multi_alpha_pos: Vec<f32>,
    pub multi_beta_neg: Vec<f32>,
    pub multi_epistemic_uncertainty: Vec<f32>,
    pub time_present_prob: Option<f32>,
    pub time_start_logits: Option<Vec<f32>>,
    pub time_end_logits: Option<Vec<f32>>,
    pub box_present_prob: Option<f32>,
    pub box_iou_conf: Option<f32>,
    pub box_pred: Option<[f32; 4]>,
    pub text_present_prob: Option<f32>,
    pub text_start_logits: Option<Vec<f32>>,
    pub text_end_logits: Option<Vec<f32>>,
}

/// Lanczos approximation of `ln(Gamma(z))` (accurate to ~1e-12 for z > 0).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Lentz continued-fraction evaluation for regularized incomplete beta `I_x(a, b)`.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-30;
    const EPS: f64 = 3e-12;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b) = CDF of Beta(a, b) at x`.
pub fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Exact quantile of `Beta(a, b)` via monotonic bisection (~1e-7 accuracy, < 2us).
pub fn beta_quantile(p: f64, a: f64, b: f64) -> f32 {
    let a = a.max(1e-4);
    let b = b.max(1e-4);
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..36 {
        let mid = 0.5 * (lo + hi);
        if beta_cdf(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)) as f32
}

/// Exact 95% Bayesian credible interval `[q0.025, q0.975]` for `Beta(alpha, beta)`.
pub fn beta_ci95(alpha: f32, beta: f32) -> [f32; 2] {
    [
        beta_quantile(0.025, alpha as f64, beta as f64),
        beta_quantile(0.975, alpha as f64, beta as f64),
    ]
}

/// Learned SpanAttentionPooler matching `python/src/model.py::SpanAttentionPooler`.
pub fn pool_span(
    backend: &dyn Backend,
    model: &MappedModel,
    pooler_prefix: &str,
    hidden: &[f32], // [seq_len, D]
    d: usize,
    start: usize,
    end: usize,
) -> Result<Vec<f32>> {
    let span_len = end.saturating_sub(start);
    if span_len == 0 {
        return Ok(vec![0.0f32; d]);
    }
    if span_len == 1 {
        return Ok(hidden[start * d..(start + 1) * d].to_vec());
    }
    let slice = &hidden[start * d..end * d];
    let w_name = format!("{pooler_prefix}.scorer.weight");
    let b_name = format!("{pooler_prefix}.scorer.bias");
    let mut scores = if let Ok((quartz_format::TensorView::F32(w), shape)) = model.tensor_view(&w_name) {
        if shape.len() == 2 && shape[0] == 1 && shape[1] == d {
            let bias = model.tensor_f32(&b_name).ok().and_then(|b| b.first().copied()).unwrap_or(0.0);
            let mut sc = Vec::with_capacity(span_len);
            for t in 0..span_len {
                sc.push(dot_f32_fast(&slice[t * d..(t + 1) * d], w) + bias);
            }
            sc
        } else {
            linear_mapped(backend, model, &w_name, Some(&b_name), slice, span_len)?.0
        }
    } else {
        linear_mapped(backend, model, &w_name, Some(&b_name), slice, span_len)?.0
    };
    softmax_inplace(&mut scores);

    let mut out = vec![0.0f32; d];
    for t in 0..span_len {
        let w = scores[t];
        let src = &slice[t * d..(t + 1) * d];
        for c in 0..d {
            out[c] += w * src[c];
        }
    }
    Ok(out)
}

/// Multi-Head Attention matching `python/src/head.py::MultiHeadAttentionBlock`.
fn mha_block(
    backend: &dyn Backend,
    model: &MappedModel,
    prefix: &str,
    query: &[f32],     // [lq, D]
    key_value: &[f32], // [lk, D]
    lq: usize,
    lk: usize,
    d: usize,
    n_heads: usize,
    allowed_mask: Option<&[bool]>, // [lq * lk]
) -> Result<Vec<f32>> {
    let head_dim = d / n_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let (q, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.q_proj.weight"),
        Some(&format!("{prefix}.q_proj.bias")),
        query,
        lq,
    )?;
    let (k, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.k_proj.weight"),
        Some(&format!("{prefix}.k_proj.bias")),
        key_value,
        lk,
    )?;
    let (v, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.v_proj.weight"),
        Some(&format!("{prefix}.v_proj.bias")),
        key_value,
        lk,
    )?;

    let mut ctx = vec![0.0f32; lq * d];
    let ctx_addr = ctx.as_mut_ptr() as usize;
    pool::parallel_for(lq, |qi| {
        let out_row = unsafe { std::slice::from_raw_parts_mut((ctx_addr as *mut f32).add(qi * d), d) };
        let mut scores = vec![0.0f32; lk];
        for h in 0..n_heads {
            let q_vec = &q[qi * d + h * head_dim..qi * d + (h + 1) * head_dim];
            let mut any_valid = false;
            for ki in 0..lk {
                let ok = allowed_mask.map(|m| m[qi * lk + ki]).unwrap_or(true);
                if ok {
                    any_valid = true;
                    let k_vec = &k[ki * d + h * head_dim..ki * d + (h + 1) * head_dim];
                    scores[ki] = dot_f32_fast(q_vec, k_vec) * scale;
                } else {
                    scores[ki] = -1e4;
                }
            }
            if !any_valid {
                continue;
            }
            softmax_inplace(&mut scores);
            let out_h = &mut out_row[h * head_dim..(h + 1) * head_dim];
            for ki in 0..lk {
                let w = scores[ki];
                let v_vec = &v[ki * d + h * head_dim..ki * d + (h + 1) * head_dim];
                axpy_f32_fast(w, v_vec, out_h);
            }
        }
    });

    let (out, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.o_proj.weight"),
        Some(&format!("{prefix}.o_proj.bias")),
        &ctx,
        lq,
    )?;
    Ok(out)
}

fn ffn_block(
    backend: &dyn Backend,
    model: &MappedModel,
    prefix: &str,
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    let (mut h, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.fc1.weight"),
        Some(&format!("{prefix}.fc1.bias")),
        x,
        rows,
    )?;
    for v in &mut h {
        *v = gelu_exact(*v);
    }
    let (out, _) = linear_mapped(
        backend,
        model,
        &format!("{prefix}.fc2.weight"),
        Some(&format!("{prefix}.fc2.bias")),
        &h,
        rows,
    )?;
    Ok(out)
}

fn apply_ln(model: &MappedModel, prefix: &str, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>> {
    let w = model.tensor_to_f32_vec(&format!("{prefix}.weight"))?;
    let b = model.tensor_to_f32_vec(&format!("{prefix}.bias"))?;
    let mut out = vec![0.0f32; rows * d];
    layer_norm_rows(x, &w, &b, rows, d, LN_EPS, &mut out);
    Ok(out)
}

/// Direct uncached SIMD dot-product matmul `out[i, j] = scale * dot(a[i], b[j])` for transient
/// activation-to-activation scoring (`time_span`, `box`, `text_span`).
/// IMPORTANT: Never pass transient heap slices as the `B` weight argument to `backend.gemm_f32`,
/// because CUDA/Metal backends cache `B` permanently by `(ptr, len)` assuming mmap'd model weights!
#[inline]
fn dot_mat_f32_scaled(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], scale: f32, out: &mut [f32]) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            out_row[j] = dot_f32_fast(a_row, b_row) * scale;
        }
    }
}

/// Run the FP16/FP32 `JointSchemaHead` on pooled backbone hidden states (single request).
#[allow(clippy::too_many_arguments)]
pub fn run_joint_schema_head(
    backend: &dyn Backend,
    model: &MappedModel,
    backbone_hidden: &[f32], // [seq_len, D]
    state_span: (usize, usize),
    media_frame_span: Option<(usize, usize)>,
    video_frame_spans: &[(usize, usize)],
    image_token_span: Option<(usize, usize)>,
    image_grid_hw: Option<(usize, usize)>,
    text_token_span: Option<(usize, usize)>,
    question_spans: &[(usize, usize)],
    option_spans: &[Vec<(usize, usize)>],
    field_ids: &[String],
    field_types: &[String],
    decision_temp_override: Option<f32>,
    prepool_vision: Option<&PrepoolVisionPatches>,
) -> Result<Vec<HeadFieldOutput>> {
    let m = &model.manifest;
    let d = m.hidden_size;
    let n_heads = m.head_num_heads;
    let n_q = question_spans.len();

    let state_len = state_span.1 - state_span.0;
    let state_hidden = &backbone_hidden[state_span.0 * d..state_span.1 * d];

    // 1. Pool question and option spans
    let mut question_slots = vec![0.0f32; n_q * d];
    let mut flat_opts: Vec<f32> = Vec::new();
    let mut opt_q_ids: Vec<usize> = Vec::new();
    let mut opt_offsets: Vec<(usize, usize)> = Vec::with_capacity(n_q);

    for q in 0..n_q {
        let (qa, qb) = question_spans[q];
        let qv = pool_span(backend, model, "question_pooler", backbone_hidden, d, qa, qb)?;
        question_slots[q * d..(q + 1) * d].copy_from_slice(&qv);

        let o_start = opt_q_ids.len();
        for &(oa, ob) in &option_spans[q] {
            let ov = pool_span(backend, model, "option_pooler", backbone_hidden, d, oa, ob)?;
            flat_opts.extend_from_slice(&ov);
            opt_q_ids.push(q);
        }
        opt_offsets.push((o_start, opt_q_ids.len()));
    }

    let total_opts = opt_q_ids.len();

    // 2. Evidence Router Layers (intra-question option self-attn + cross-attn to [STATE ; PONDER])
    if total_opts > 0 {
        let mut same_q_mask = vec![false; total_opts * total_opts];
        for i in 0..total_opts {
            for j in 0..total_opts {
                same_q_mask[i * total_opts + j] = opt_q_ids[i] == opt_q_ids[j];
            }
        }

        for layer_idx in 0..m.head_layers_evidence {
            let pfx = format!("schema_head.evidence_layers.{layer_idx}");
            let n1 = apply_ln(model, &format!("{pfx}.norm1"), &flat_opts, total_opts, d)?;
            let sa = mha_block(
                backend,
                model,
                &format!("{pfx}.self_attn"),
                &n1,
                &n1,
                total_opts,
                total_opts,
                d,
                n_heads,
                Some(&same_q_mask),
            )?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += sa[i];
            }

            let n2 = apply_ln(model, &format!("{pfx}.norm2"), &flat_opts, total_opts, d)?;
            let ca = mha_block(
                backend,
                model,
                &format!("{pfx}.cross_attn"),
                &n2,
                state_hidden,
                total_opts,
                state_len,
                d,
                n_heads,
                None,
            )?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += ca[i];
            }

            let n3 = apply_ln(model, &format!("{pfx}.norm3"), &flat_opts, total_opts, d)?;
            let ff = ffn_block(backend, model, &format!("{pfx}.ffn"), &n3, total_opts)?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += ff[i];
            }
        }
        flat_opts = apply_ln(model, "schema_head.evidence_final_norm", &flat_opts, total_opts, d)?;
    }

    // 3. Masked mean pool routed options into question slots
    let mut q_hidden = question_slots;
    for q in 0..n_q {
        let (os, oe) = opt_offsets[q];
        let cnt = oe - os;
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            let q_dst = &mut q_hidden[q * d..(q + 1) * d];
            for idx in os..oe {
                let o_src = &flat_opts[idx * d..(idx + 1) * d];
                for c in 0..d {
                    q_dst[c] += o_src[c] * inv;
                }
            }
        }
    }

    // 4. Cross-Field Self-Attention across all schema questions
    for layer_idx in 0..m.head_layers_cross_field {
        let pfx = format!("schema_head.cross_field_layers.{layer_idx}");
        let n1 = apply_ln(model, &format!("{pfx}.norm1"), &q_hidden, n_q, d)?;
        let sa = mha_block(backend, model, &format!("{pfx}.self_attn"), &n1, &n1, n_q, n_q, d, n_heads, None)?;
        for i in 0..q_hidden.len() {
            q_hidden[i] += sa[i];
        }

        let n2 = apply_ln(model, &format!("{pfx}.norm2"), &q_hidden, n_q, d)?;
        let ff = ffn_block(backend, model, &format!("{pfx}.ffn"), &n2, n_q)?;
        for i in 0..q_hidden.len() {
            q_hidden[i] += ff[i];
        }
    }
    q_hidden = apply_ln(model, "schema_head.cross_field_final_norm", &q_hidden, n_q, d)?;

    // 5. Pairwise Option Scoring (Dirichlet + Interacting Beta)
    let mut all_dir_logits = Vec::new();
    let mut all_beta_logits = Vec::new();
    if total_opts > 0 {
        let mut pair_feat = vec![0.0f32; total_opts * 2 * d];
        for idx in 0..total_opts {
            let q = opt_q_ids[idx];
            let dst = &mut pair_feat[idx * 2 * d..(idx + 1) * 2 * d];
            dst[..d].copy_from_slice(&q_hidden[q * d..(q + 1) * d]);
            dst[d..].copy_from_slice(&flat_opts[idx * d..(idx + 1) * d]);
        }

        // option_scorer: LayerNorm(2D) -> Linear(2D, D/2) -> GELU -> Linear(D/2, 1)
        let ln_d = apply_ln(model, "schema_head.option_scorer.0", &pair_feat, total_opts, 2 * d)?;
        let (mut h1, _) = linear_mapped(
            backend,
            model,
            "schema_head.option_scorer.1.weight",
            Some("schema_head.option_scorer.1.bias"),
            &ln_d,
            total_opts,
        )?;
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let (mut dir_l, _) = linear_mapped(
            backend,
            model,
            "schema_head.option_scorer.3.weight",
            Some("schema_head.option_scorer.3.bias"),
            &h1,
            total_opts,
        )?;
        let dec_temp = decision_temp_override
            .unwrap_or(model.manifest.quartz.decision_temperature)
            .max(0.05);
        if (dec_temp - 1.0).abs() > 1e-6 {
            let inv_t = 1.0 / dec_temp;
            for v in &mut dir_l {
                *v *= inv_t;
            }
        }
        all_dir_logits = dir_l;

        // beta_option_scorer: LayerNorm(2D) -> Linear(2D, D/2) -> GELU -> Linear(D/2, 2)
        // Only needed when at least one `multi_choice` field is requested!
        let need_beta = field_types.iter().any(|ft| ft == "multi_choice");
        if need_beta {
            let ln_b = apply_ln(model, "schema_head.beta_option_scorer.0", &pair_feat, total_opts, 2 * d)?;
            let (mut hb, _) = linear_mapped(
                backend,
                model,
                "schema_head.beta_option_scorer.1.weight",
                Some("schema_head.beta_option_scorer.1.bias"),
                &ln_b,
                total_opts,
            )?;
            for v in &mut hb {
                *v = gelu_exact(*v);
            }
            let (beta_l, _) = linear_mapped(
                backend,
                model,
                "schema_head.beta_option_scorer.3.weight",
                Some("schema_head.beta_option_scorer.3.bias"),
                &hb,
                total_opts,
            )?;
            all_beta_logits = beta_l;
        } else {
            all_beta_logits = vec![0.0f32; total_opts * 2];
        }
    }

    // 6. Optional 1D Temporal Grounding (`time_span` — audio tokens OR pooled video frames)
    let pooled_video_frames: Vec<f32>;
    let frames_opt: Option<(&[f32], usize)> = if let Some((fa, fb)) = media_frame_span {
        let nf = fb.saturating_sub(fa);
        if nf > 0 {
            Some((&backbone_hidden[fa * d..fb * d], nf))
        } else {
            None
        }
    } else if !video_frame_spans.is_empty() {
        let nf = video_frame_spans.len();
        let mut pooled = vec![0.0f32; nf * d];
        for (fi, &(va, vb)) in video_frame_spans.iter().enumerate() {
            let cnt = vb.saturating_sub(va).max(1) as f32;
            let dst = &mut pooled[fi * d..(fi + 1) * d];
            for t in va..vb {
                let src = &backbone_hidden[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += src[c];
                }
            }
            let inv = 1.0 / cnt;
            for c in 0..d {
                dst[c] *= inv;
            }
        }
        pooled_video_frames = pooled;
        Some((&pooled_video_frames, nf))
    } else {
        None
    };

    let time_outputs = if let Some((frames, n_frames)) = frames_opt {
        let (q_s, _) = linear_mapped(
            backend,
            model,
            "schema_head.time_start_proj.weight",
            Some("schema_head.time_start_proj.bias"),
            &q_hidden,
            n_q,
        )?;
        let (q_e, _) = linear_mapped(
            backend,
            model,
            "schema_head.time_end_proj.weight",
            Some("schema_head.time_end_proj.bias"),
            &q_hidden,
            n_q,
        )?;
        let (t_pres, _) = linear_mapped(
            backend,
            model,
            "schema_head.time_present_proj.weight",
            Some("schema_head.time_present_proj.bias"),
            &q_hidden,
            n_q,
        )?;
        let scale = 1.0 / (d as f32).sqrt();
        let mut starts = vec![0.0f32; n_q * n_frames];
        let mut ends = vec![0.0f32; n_q * n_frames];
        dot_mat_f32_scaled(n_q, n_frames, d, &q_s, frames, scale, &mut starts);
        dot_mat_f32_scaled(n_q, n_frames, d, &q_e, frames, scale, &mut ends);
        Some((n_frames, starts, ends, t_pres))
    } else {
        None
    };

    // 6b. 2D Spatial Bounding-Box Grounding (`box`)
    let box_outputs: Option<Vec<(f32, Option<f32>, [f32; 4])>> = if let Some((ia, ib)) = image_token_span {
        if ib > ia && model.has_tensor("schema_head.box_q_proj.weight") {
            let n_img = ib - ia;
            let img_hidden = &backbone_hidden[ia * d..ib * d];
            let (q_b, _) = linear_mapped(
                backend,
                model,
                "schema_head.box_q_proj.weight",
                Some("schema_head.box_q_proj.bias"),
                &q_hidden,
                n_q,
            )?;
            let (k_b, _) = linear_mapped(
                backend,
                model,
                "schema_head.box_k_proj.weight",
                Some("schema_head.box_k_proj.bias"),
                img_hidden,
                n_img,
            )?;
            let scale = 1.0 / (d as f32).sqrt();
            let mut b_scores = vec![0.0f32; n_q * n_img];
            dot_mat_f32_scaled(n_q, n_img, d, &q_b, &k_b, scale, &mut b_scores);
            for q in 0..n_q {
                let row = &mut b_scores[q * n_img..(q + 1) * n_img];
                softmax_inplace(row);
            }
            let (gh, gw) = image_grid_hw.unwrap_or((1, n_img));
            let gw_f = gw.max(1) as f32;
            let gh_f = gh.max(1) as f32;
            let box_in_dim = 2 * d + 2;
            let mut box_in = vec![0.0f32; n_q * box_in_dim];
            for q in 0..n_q {
                let att = &b_scores[q * n_img..(q + 1) * n_img];
                let dst = &mut box_in[q * box_in_dim..(q + 1) * box_in_dim];
                dst[..d].copy_from_slice(&q_hidden[q * d..(q + 1) * d]);
                let mut cx_att = 0.0f32;
                let mut cy_att = 0.0f32;
                for i in 0..n_img {
                    let w = att[i];
                    let gy = (i / gw.max(1)).min(gh.saturating_sub(1));
                    let gx = i % gw.max(1);
                    cx_att += w * ((gx as f32 + 0.5) / gw_f);
                    cy_att += w * ((gy as f32 + 0.5) / gh_f);
                    axpy_f32_fast(w, &img_hidden[i * d..(i + 1) * d], &mut dst[d..2 * d]);
                }
                dst[2 * d] = cx_att;
                dst[2 * d + 1] = cy_att;
            }
            let b_ln = apply_ln(model, "schema_head.box_mlp.0", &box_in, n_q, box_in_dim)?;
            let (mut b_h, _) = linear_mapped(
                backend,
                model,
                "schema_head.box_mlp.1.weight",
                Some("schema_head.box_mlp.1.bias"),
                &b_ln,
                n_q,
            )?;
            for v in &mut b_h {
                *v = gelu_exact(*v);
            }
            let (b_raw, _) = linear_mapped(
                backend,
                model,
                "schema_head.box_mlp.3.weight",
                Some("schema_head.box_mlp.3.bias"),
                &b_h,
                n_q,
            )?;
            let iou_logits: Option<Vec<f32>> = if model.has_tensor("schema_head.box_iou_head.weight") {
                let (il, _) = linear_mapped(
                    backend,
                    model,
                    "schema_head.box_iou_head.weight",
                    Some("schema_head.box_iou_head.bias"),
                    &box_in,
                    n_q,
                )?;
                Some(il)
            } else {
                None
            };

            // Optional v4 Spatial-Spread Head (`box_spread_head`): uses 2nd-moment `w_att, h_att`
            // from `b_att` + scale-relative center & log-scale width/height residuals!
            let has_spread = model.has_tensor("schema_head.box_spread_head.1.weight");
            let mut coarse_geom: Vec<[f32; 4]> = Vec::with_capacity(n_q);
            if has_spread {
                let sp_dim = 2 * d + 4;
                let mut sp_in = vec![0.0f32; n_q * sp_dim];
                let mut wh_atts = vec![[0.1f32, 0.1f32]; n_q];
                for q in 0..n_q {
                    let att = &b_scores[q * n_img..(q + 1) * n_img];
                    let cx_att = box_in[q * box_in_dim + 2 * d];
                    let cy_att = box_in[q * box_in_dim + 2 * d + 1];
                    let mut vx = 0.0f32;
                    let mut vy = 0.0f32;
                    for i in 0..n_img {
                        let w = att[i];
                        let gy = (i / gw.max(1)).min(gh.saturating_sub(1));
                        let gx = i % gw.max(1);
                        let dx = ((gx as f32 + 0.5) / gw_f) - cx_att;
                        let dy = ((gy as f32 + 0.5) / gh_f) - cy_att;
                        vx += w * dx * dx;
                        vy += w * dy * dy;
                    }
                    let wa = (3.4641016 * (vx.max(1e-5)).sqrt()).clamp(0.015, 1.0);
                    let ha = (3.4641016 * (vy.max(1e-5)).sqrt()).clamp(0.015, 1.0);
                    wh_atts[q] = [wa, ha];
                    let dst = &mut sp_in[q * sp_dim..(q + 1) * sp_dim];
                    dst[..2 * d + 2].copy_from_slice(&box_in[q * box_in_dim..q * box_in_dim + 2 * d + 2]);
                    dst[2 * d + 2] = wa;
                    dst[2 * d + 3] = ha;
                }
                let sp_ln = apply_ln(model, "schema_head.box_spread_head.0", &sp_in, n_q, sp_dim)?;
                let (mut sp_h, _) = linear_mapped(
                    backend,
                    model,
                    "schema_head.box_spread_head.1.weight",
                    Some("schema_head.box_spread_head.1.bias"),
                    &sp_ln,
                    n_q,
                )?;
                for v in &mut sp_h {
                    *v = gelu_exact(*v);
                }
                let (sp_raw, _) = linear_mapped(
                    backend,
                    model,
                    "schema_head.box_spread_head.3.weight",
                    Some("schema_head.box_spread_head.3.bias"),
                    &sp_h,
                    n_q,
                )?;
                for q in 0..n_q {
                    let cx_att = box_in[q * box_in_dim + 2 * d];
                    let cy_att = box_in[q * box_in_dim + 2 * d + 1];
                    let [wa, ha] = wh_atts[q];
                    let sr = &sp_raw[q * 4..(q + 1) * 4];
                    let cx = (cx_att + 0.35 * wa * sr[0].tanh()).clamp(0.0, 1.0);
                    let cy = (cy_att + 0.35 * ha * sr[1].tanh()).clamp(0.0, 1.0);
                    let bw = (wa * sr[2].clamp(-2.0, 2.0).exp()).clamp(0.005, 1.0);
                    let bh = (ha * sr[3].clamp(-2.0, 2.0).exp()).clamp(0.005, 1.0);
                    coarse_geom.push([cx, cy, bw, bh]);
                }
            } else {
                let force_moment = std::env::var("QUARTZ_BOX_MOMENT").ok().as_deref() == Some("1");
                for q in 0..n_q {
                    let att = &b_scores[q * n_img..(q + 1) * n_img];
                    let cx_att = box_in[q * box_in_dim + 2 * d];
                    let cy_att = box_in[q * box_in_dim + 2 * d + 1];
                    let r = &b_raw[q * 5..(q + 1) * 5];
                    let cx_mlp = (cx_att + 0.5 * r[0].tanh()).clamp(0.0, 1.0);
                    let cy_mlp = (cy_att + 0.5 * r[1].tanh()).clamp(0.0, 1.0);
                    let bw_mlp = 1.0 / (1.0 + (-r[2]).exp());
                    let bh_mlp = 1.0 / (1.0 + (-r[3]).exp());

                    // If `box_mlp` saturated (`bw/bh >= 0.90` or drifted far from `center_att`) or moment mode requested,
                    // extract exact uniform-equivalent extent `sqrt(12 * Var_att)` from sharpened spatial attention!
                    let mlp_saturated = bw_mlp >= 0.90
                        || bh_mlp >= 0.90
                        || (cx_mlp - cx_att).abs() > 0.25
                        || (cy_mlp - cy_att).abs() > 0.25;
                    if force_moment || mlp_saturated {
                        // Sharpen attention (`att^1.6`) to suppress outer Gaussian supervision halo
                        let mut sum_w = 0.0f32;
                        let mut cx_s = 0.0f32;
                        let mut cy_s = 0.0f32;
                        for i in 0..n_img {
                            let ws = att[i].max(0.0).powf(1.6);
                            let gy = (i / gw.max(1)).min(gh.saturating_sub(1));
                            let gx = i % gw.max(1);
                            sum_w += ws;
                            cx_s += ws * ((gx as f32 + 0.5) / gw_f);
                            cy_s += ws * ((gy as f32 + 0.5) / gh_f);
                        }
                        let inv_w = if sum_w > 1e-12 { 1.0 / sum_w } else { 0.0 };
                        cx_s *= inv_w;
                        cy_s *= inv_w;
                        let mut vx = 0.0f32;
                        let mut vy = 0.0f32;
                        for i in 0..n_img {
                            let ws = att[i].max(0.0).powf(1.6) * inv_w;
                            let gy = (i / gw.max(1)).min(gh.saturating_sub(1));
                            let gx = i % gw.max(1);
                            let dx = ((gx as f32 + 0.5) / gw_f) - cx_s;
                            let dy = ((gy as f32 + 0.5) / gh_f) - cy_s;
                            vx += ws * dx * dx;
                            vy += ws * dy * dy;
                        }
                        let bw_m = (3.4641016 * (vx - 0.0004).max(1e-5).sqrt()).clamp(0.02, 1.0);
                        let bh_m = (3.4641016 * (vy - 0.0004).max(1e-5).sqrt()).clamp(0.02, 1.0);
                        coarse_geom.push([cx_s.clamp(0.0, 1.0), cy_s.clamp(0.0, 1.0), bw_m, bh_m]);
                    } else {
                        coarse_geom.push([cx_mlp, cy_mlp, bw_mlp, bh_mlp]);
                    }
                }
            }

            // Optional v4 Pre-Pool 71x71 SigLIP Local Refinement Head (`box_refine_*`)
            let mut final_geom = coarse_geom.clone();
            let mut final_iou: Vec<Option<f32>> = (0..n_q)
                .map(|q| iou_logits.as_ref().map(|il| 1.0 / (1.0 + (-il[q]).exp())))
                .collect();

            if model.has_tensor("schema_head.box_refine_q.weight") {
                if let Some(pp) = prepool_vision {
                    if pp.num_patches > 0 {
                        let (q_ref_all, r_dim) = linear_mapped(
                            backend,
                            model,
                            "schema_head.box_refine_q.weight",
                            Some("schema_head.box_refine_q.bias"),
                            &q_hidden,
                            n_q,
                        )?;
                        let r_scale = 1.0 / (r_dim as f32).sqrt();
                        const G_ROI: usize = 12;
                        let k_ref_cnt = G_ROI * G_ROI; // 144
                        let dv = pp.hidden_dim;
                        let gw_p = pp.grid_w.max(1);
                        let gh_p = pp.grid_h.max(1);
                        let gw_pf = gw_p as f32;
                        let gh_pf = gh_p as f32;
                        let ref_in_dim = 2 * r_dim + 8;
                        let mut ref_in_all = vec![0.0f32; n_q * ref_in_dim];

                        for q in 0..n_q {
                            let [cx_c, cy_c, bw_c, bh_c] = coarse_geom[q];
                            let rx = (0.75 * bw_c).max(0.08);
                            let ry = (0.75 * bh_c).max(0.08);
                            let wx1 = (cx_c - rx).clamp(0.0, 1.0);
                            let wx2 = (cx_c + rx).clamp(0.0, 1.0);
                            let wy1 = (cy_c - ry).clamp(0.0, 1.0);
                            let wy2 = (cy_c + ry).clamp(0.0, 1.0);

                            let mut loc_vis = vec![0.0f32; k_ref_cnt * dv];
                            let mut loc_xy = vec![[0.0f32; 2]; k_ref_cnt];
                            for iy in 0..G_ROI {
                                let gy_s = wy1 + ((iy as f32 + 0.5) / G_ROI as f32) * (wy2 - wy1);
                                let py_i = ((gy_s * gh_pf).floor().max(0.0) as usize).min(gh_p - 1);
                                for ix in 0..G_ROI {
                                    let gx_s = wx1 + ((ix as f32 + 0.5) / G_ROI as f32) * (wx2 - wx1);
                                    let px_i = ((gx_s * gw_pf).floor().max(0.0) as usize).min(gw_p - 1);
                                    let pi = (py_i * gw_p + px_i).min(pp.num_patches - 1);
                                    let slot = iy * G_ROI + ix;
                                    let src = &pp.hidden[pi * dv..(pi + 1) * dv];
                                    let mut ss = 0.0f32;
                                    for &v in src {
                                        ss += v * v;
                                    }
                                    let inv_rms = 1.0 / (ss / dv as f32 + 1e-6).sqrt();
                                    let dst_row = &mut loc_vis[slot * dv..(slot + 1) * dv];
                                    for c in 0..dv {
                                        dst_row[c] = src[c] * inv_rms;
                                    }
                                    loc_xy[slot] = pp.coords[pi];
                                }
                            }
                            let (k_ref, _) = linear_mapped(
                                backend,
                                model,
                                "schema_head.box_refine_k.weight",
                                Some("schema_head.box_refine_k.bias"),
                                &loc_vis,
                                k_ref_cnt,
                            )?;
                            let (v_ref, _) = linear_mapped(
                                backend,
                                model,
                                "schema_head.box_refine_v.weight",
                                Some("schema_head.box_refine_v.bias"),
                                &loc_vis,
                                k_ref_cnt,
                            )?;
                            let qv = &q_ref_all[q * r_dim..(q + 1) * r_dim];
                            let mut r_att = vec![0.0f32; k_ref_cnt];
                            for s in 0..k_ref_cnt {
                                r_att[s] = dot_f32_fast(qv, &k_ref[s * r_dim..(s + 1) * r_dim]) * r_scale;
                            }
                            softmax_inplace(&mut r_att);

                            let mut ctx_ref = vec![0.0f32; r_dim];
                            let mut cx_f = 0.0f32;
                            let mut cy_f = 0.0f32;
                            for s in 0..k_ref_cnt {
                                let w = r_att[s];
                                cx_f += w * loc_xy[s][0];
                                cy_f += w * loc_xy[s][1];
                                axpy_f32_fast(w, &v_ref[s * r_dim..(s + 1) * r_dim], &mut ctx_ref);
                            }
                            let mut vxf = 0.0f32;
                            let mut vyf = 0.0f32;
                            for s in 0..k_ref_cnt {
                                let w = r_att[s];
                                let dx = loc_xy[s][0] - cx_f;
                                let dy = loc_xy[s][1] - cy_f;
                                vxf += w * dx * dx;
                                vyf += w * dy * dy;
                            }
                            let wf = (3.4641016 * (vxf.max(1e-5)).sqrt()).clamp(0.01, 1.0);
                            let hf = (3.4641016 * (vyf.max(1e-5)).sqrt()).clamp(0.01, 1.0);
                            let dst = &mut ref_in_all[q * ref_in_dim..(q + 1) * ref_in_dim];
                            dst[..r_dim].copy_from_slice(qv);
                            dst[r_dim..2 * r_dim].copy_from_slice(&ctx_ref);
                            dst[2 * r_dim] = cx_f;
                            dst[2 * r_dim + 1] = cy_f;
                            dst[2 * r_dim + 2] = wf;
                            dst[2 * r_dim + 3] = hf;
                            dst[2 * r_dim + 4] = cx_c;
                            dst[2 * r_dim + 5] = cy_c;
                            dst[2 * r_dim + 6] = bw_c;
                            dst[2 * r_dim + 7] = bh_c;
                        }

                        let ref_ln = apply_ln(model, "schema_head.box_refine_mlp.0", &ref_in_all, n_q, ref_in_dim)?;
                        let (mut ref_h, _) = linear_mapped(
                            backend,
                            model,
                            "schema_head.box_refine_mlp.1.weight",
                            Some("schema_head.box_refine_mlp.1.bias"),
                            &ref_ln,
                            n_q,
                        )?;
                        for v in &mut ref_h {
                            *v = gelu_exact(*v);
                        }
                        let (ref_raw, _) = linear_mapped(
                            backend,
                            model,
                            "schema_head.box_refine_mlp.3.weight",
                            Some("schema_head.box_refine_mlp.3.bias"),
                            &ref_h,
                            n_q,
                        )?;
                        let ref_iou = if model.has_tensor("schema_head.box_refine_iou_head.weight") {
                            let (ril, _) = linear_mapped(
                                backend,
                                model,
                                "schema_head.box_refine_iou_head.weight",
                                Some("schema_head.box_refine_iou_head.bias"),
                                &ref_in_all,
                                n_q,
                            )?;
                            Some(ril)
                        } else {
                            None
                        };
                        for q in 0..n_q {
                            let [cx_c, cy_c, bw_c, bh_c] = coarse_geom[q];
                            let dr = &ref_raw[q * 4..(q + 1) * 4];
                            let cx = (cx_c + 0.35 * bw_c * dr[0].tanh()).clamp(0.0, 1.0);
                            let cy = (cy_c + 0.35 * bh_c * dr[1].tanh()).clamp(0.0, 1.0);
                            let bw = (bw_c * dr[2].clamp(-1.5, 1.5).exp()).clamp(0.005, 1.0);
                            let bh = (bh_c * dr[3].clamp(-1.5, 1.5).exp()).clamp(0.005, 1.0);
                            final_geom[q] = [cx, cy, bw, bh];
                            if let Some(ref ril) = ref_iou {
                                final_iou[q] = Some(1.0 / (1.0 + (-ril[q]).exp()));
                            }
                        }
                    }
                }
            }

            let mut out_b = Vec::with_capacity(n_q);
            for q in 0..n_q {
                let [cx, cy, bw, bh] = final_geom[q];
                let pres = 1.0 / (1.0 + (-b_raw[q * 5 + 4]).exp());
                let x1 = (cx - 0.5 * bw).clamp(0.0, 1.0);
                let y1 = (cy - 0.5 * bh).clamp(0.0, 1.0);
                let x2 = (cx + 0.5 * bw).clamp(0.0, 1.0);
                let y2 = (cy + 0.5 * bh).clamp(0.0, 1.0);
                out_b.push((pres, final_iou[q], [x1, y1, x2, y2]));
            }
            Some(out_b)
        } else {
            None
        }
    } else {
        None
    };

    // 6c. 1D Extractive Verbatim Text Citation Grounding (`text_span`)
    let text_span_outputs = if let Some((ta, tb)) = text_token_span {
        if tb > ta && model.has_tensor("schema_head.text_start_proj.weight") {
            let n_txt = tb - ta;
            let txt_hidden = &backbone_hidden[ta * d..tb * d];
            let (qt_s, _) = linear_mapped(
                backend,
                model,
                "schema_head.text_start_proj.weight",
                Some("schema_head.text_start_proj.bias"),
                &q_hidden,
                n_q,
            )?;
            let (qt_e, _) = linear_mapped(
                backend,
                model,
                "schema_head.text_end_proj.weight",
                Some("schema_head.text_end_proj.bias"),
                &q_hidden,
                n_q,
            )?;
            let (tx_pres, _) = linear_mapped(
                backend,
                model,
                "schema_head.text_present_proj.weight",
                Some("schema_head.text_present_proj.bias"),
                &q_hidden,
                n_q,
            )?;
            let scale = 1.0 / (d as f32).sqrt();
            let mut starts = vec![0.0f32; n_q * n_txt];
            let mut ends = vec![0.0f32; n_q * n_txt];
            dot_mat_f32_scaled(n_q, n_txt, d, &qt_s, txt_hidden, scale, &mut starts);
            dot_mat_f32_scaled(n_q, n_txt, d, &qt_e, txt_hidden, scale, &mut ends);
            Some((n_txt, starts, ends, tx_pres))
        } else {
            None
        }
    } else {
        None
    };

    // 7. Assemble per-field calibrated outputs
    let mut results = Vec::with_capacity(n_q);
    for q in 0..n_q {
        let (os, oe) = opt_offsets[q];
        let k_q = oe - os;
        let mut alpha = Vec::with_capacity(k_q);
        let mut probs = Vec::with_capacity(k_q);
        let mut multi_probs = Vec::with_capacity(k_q);
        let mut multi_alpha_pos = Vec::with_capacity(k_q);
        let mut multi_beta_neg = Vec::with_capacity(k_q);
        let mut multi_u = Vec::with_capacity(k_q);

        let mut strength = 0.0f32;
        for idx in os..oe {
            let a = softplus(all_dir_logits[idx]) + 1.0;
            alpha.push(a);
            strength += a;

            let a_pos = softplus(all_beta_logits[idx * 2]) + 1.0;
            let a_neg = softplus(all_beta_logits[idx * 2 + 1]) + 1.0;
            let sb = a_pos + a_neg;
            multi_alpha_pos.push(a_pos);
            multi_beta_neg.push(a_neg);
            multi_probs.push(a_pos / sb);
            multi_u.push(2.0 / sb);
        }
        let u_single = if k_q > 0 && strength > 0.0 {
            for &a in &alpha {
                probs.push(a / strength);
            }
            (k_q as f32) / strength
        } else {
            0.0
        };

        let (time_present_prob, time_start_logits, time_end_logits) = if let Some((nf, ref sl, ref el, ref tp)) = time_outputs {
            let p_pres = 1.0 / (1.0 + (-tp[q]).exp());
            (
                Some(p_pres),
                Some(sl[q * nf..(q + 1) * nf].to_vec()),
                Some(el[q * nf..(q + 1) * nf].to_vec()),
            )
        } else {
            (None, None, None)
        };

        let (box_present_prob, box_iou_conf, box_pred) = if let Some(ref bo) = box_outputs {
            (Some(bo[q].0), bo[q].1, Some(bo[q].2))
        } else {
            (None, None, None)
        };
        let (text_present_prob, text_start_logits, text_end_logits) =
            if let Some((nt, ref sl, ref el, ref tp)) = text_span_outputs {
                let p_pres = 1.0 / (1.0 + (-tp[q]).exp());
                (
                    Some(p_pres),
                    Some(sl[q * nt..(q + 1) * nt].to_vec()),
                    Some(el[q * nt..(q + 1) * nt].to_vec()),
                )
            } else {
                (None, None, None)
            };

        results.push(HeadFieldOutput {
            field_id: field_ids[q].clone(),
            field_type: field_types[q].clone(),
            probs,
            alpha,
            epistemic_uncertainty: u_single,
            multi_probs,
            multi_alpha_pos,
            multi_beta_neg,
            multi_epistemic_uncertainty: multi_u,
            time_present_prob,
            time_start_logits,
            time_end_logits,
            box_present_prob,
            box_pred,
            box_iou_conf,
            text_present_prob,
            text_start_logits,
            text_end_logits,
        });
    }

    Ok(results)
}

pub struct TextBatchHeadItem<'a> {
    pub hidden: &'a [f32],
    pub state_span: (usize, usize),
    pub question_spans: &'a [(usize, usize)],
    pub option_spans: &'a [Vec<(usize, usize)>],
    pub field_ids: &'a [String],
    pub field_types: &'a [String],
    pub decision_temp_override: Option<f32>,
}

/// Batched Joint Schema Head for `B = 2..=8` concurrent categorical/score/predicate text requests.
/// Packs all `B` items' options, states, and questions into ONE single GPU pass through
/// `evidence_layers`, `cross_field_layers`, and `option_scorer` with exact block-diagonal masks,
/// reading the ~200M schema-head weights ONCE across the entire batch (~6-8x faster head!).
pub fn run_joint_schema_head_text_batch(
    backend: &dyn Backend,
    model: &MappedModel,
    items: &[TextBatchHeadItem<'_>],
) -> Result<Vec<Vec<HeadFieldOutput>>> {
    let m = &model.manifest;
    let d = m.hidden_size;
    let n_heads = m.head_num_heads;
    let bsz = items.len();

    // 1. Pack state hidden states across all items + pool questions & options in parallel-friendly slices
    let total_state_len: usize = items
        .iter()
        .map(|it| it.state_span.1.saturating_sub(it.state_span.0))
        .sum();
    let mut packed_state = Vec::with_capacity(total_state_len * d);
    let mut state_item_ids: Vec<usize> = Vec::with_capacity(total_state_len);

    let total_q: usize = items.iter().map(|it| it.question_spans.len()).sum();
    let mut question_slots = vec![0.0f32; total_q * d];
    let mut q_item_ids: Vec<usize> = Vec::with_capacity(total_q);
    let mut item_q_ranges: Vec<(usize, usize)> = Vec::with_capacity(bsz);

    let mut flat_opts: Vec<f32> = Vec::new();
    let mut opt_global_q_ids: Vec<usize> = Vec::new();
    let mut opt_item_ids: Vec<usize> = Vec::new();
    let mut opt_offsets: Vec<(usize, usize)> = Vec::with_capacity(total_q);
    let mut global_q_idx = 0usize;

    for (bi, it) in items.iter().enumerate() {
        let sl = it.state_span.1.saturating_sub(it.state_span.0);
        packed_state.extend_from_slice(&it.hidden[it.state_span.0 * d..it.state_span.1 * d]);
        for _ in 0..sl {
            state_item_ids.push(bi);
        }

        let q0 = global_q_idx;
        for q in 0..it.question_spans.len() {
            let (qa, qb) = it.question_spans[q];
            let qv = pool_span(backend, model, "question_pooler", it.hidden, d, qa, qb)?;
            question_slots[global_q_idx * d..(global_q_idx + 1) * d].copy_from_slice(&qv);
            q_item_ids.push(bi);

            let o_start = opt_global_q_ids.len();
            for &(oa, ob) in &it.option_spans[q] {
                let ov = pool_span(backend, model, "option_pooler", it.hidden, d, oa, ob)?;
                flat_opts.extend_from_slice(&ov);
                opt_global_q_ids.push(global_q_idx);
                opt_item_ids.push(bi);
            }
            opt_offsets.push((o_start, opt_global_q_ids.len()));
            global_q_idx += 1;
        }
        item_q_ranges.push((q0, global_q_idx));
    }

    let total_opts = opt_global_q_ids.len();

    // 2. Evidence Router Layers (block-diagonal by global_q for self-attn, by item for cross-attn)
    if total_opts > 0 {
        let mut same_q_mask = vec![false; total_opts * total_opts];
        for i in 0..total_opts {
            for j in 0..total_opts {
                same_q_mask[i * total_opts + j] = opt_global_q_ids[i] == opt_global_q_ids[j];
            }
        }
        let mut same_item_state_mask = vec![false; total_opts * total_state_len];
        for i in 0..total_opts {
            let bi = opt_item_ids[i];
            for j in 0..total_state_len {
                same_item_state_mask[i * total_state_len + j] = state_item_ids[j] == bi;
            }
        }

        for layer_idx in 0..m.head_layers_evidence {
            let pfx = format!("schema_head.evidence_layers.{layer_idx}");
            let n1 = apply_ln(model, &format!("{pfx}.norm1"), &flat_opts, total_opts, d)?;
            let sa = mha_block(
                backend,
                model,
                &format!("{pfx}.self_attn"),
                &n1,
                &n1,
                total_opts,
                total_opts,
                d,
                n_heads,
                Some(&same_q_mask),
            )?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += sa[i];
            }

            let n2 = apply_ln(model, &format!("{pfx}.norm2"), &flat_opts, total_opts, d)?;
            let ca = mha_block(
                backend,
                model,
                &format!("{pfx}.cross_attn"),
                &n2,
                &packed_state,
                total_opts,
                total_state_len,
                d,
                n_heads,
                Some(&same_item_state_mask),
            )?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += ca[i];
            }

            let n3 = apply_ln(model, &format!("{pfx}.norm3"), &flat_opts, total_opts, d)?;
            let ff = ffn_block(backend, model, &format!("{pfx}.ffn"), &n3, total_opts)?;
            for i in 0..flat_opts.len() {
                flat_opts[i] += ff[i];
            }
        }
        flat_opts = apply_ln(model, "schema_head.evidence_final_norm", &flat_opts, total_opts, d)?;
    }

    // 3. Masked mean pool routed options into question slots
    let mut q_hidden = question_slots;
    for q in 0..total_q {
        let (os, oe) = opt_offsets[q];
        let cnt = oe - os;
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            let q_dst = &mut q_hidden[q * d..(q + 1) * d];
            for idx in os..oe {
                let o_src = &flat_opts[idx * d..(idx + 1) * d];
                for c in 0..d {
                    q_dst[c] += o_src[c] * inv;
                }
            }
        }
    }

    // 4. Cross-Field Self-Attention (block-diagonal per item!)
    if total_q > 0 {
        let mut same_item_q_mask = vec![false; total_q * total_q];
        for i in 0..total_q {
            for j in 0..total_q {
                same_item_q_mask[i * total_q + j] = q_item_ids[i] == q_item_ids[j];
            }
        }
        for layer_idx in 0..m.head_layers_cross_field {
            let pfx = format!("schema_head.cross_field_layers.{layer_idx}");
            let n1 = apply_ln(model, &format!("{pfx}.norm1"), &q_hidden, total_q, d)?;
            let sa = mha_block(
                backend,
                model,
                &format!("{pfx}.self_attn"),
                &n1,
                &n1,
                total_q,
                total_q,
                d,
                n_heads,
                Some(&same_item_q_mask),
            )?;
            for i in 0..q_hidden.len() {
                q_hidden[i] += sa[i];
            }
            let n2 = apply_ln(model, &format!("{pfx}.norm2"), &q_hidden, total_q, d)?;
            let ff = ffn_block(backend, model, &format!("{pfx}.ffn"), &n2, total_q)?;
            for i in 0..q_hidden.len() {
                q_hidden[i] += ff[i];
            }
        }
        q_hidden = apply_ln(model, "schema_head.cross_field_final_norm", &q_hidden, total_q, d)?;
    }

    // 5. Batched Pairwise Option Scoring (Dirichlet)
    let mut all_dir_logits = Vec::new();
    if total_opts > 0 {
        let mut pair_feat = vec![0.0f32; total_opts * 2 * d];
        for idx in 0..total_opts {
            let q = opt_global_q_ids[idx];
            let dst = &mut pair_feat[idx * 2 * d..(idx + 1) * 2 * d];
            dst[..d].copy_from_slice(&q_hidden[q * d..(q + 1) * d]);
            dst[d..].copy_from_slice(&flat_opts[idx * d..(idx + 1) * d]);
        }
        let ln_d = apply_ln(model, "schema_head.option_scorer.0", &pair_feat, total_opts, 2 * d)?;
        let (mut h1, _) = linear_mapped(
            backend,
            model,
            "schema_head.option_scorer.1.weight",
            Some("schema_head.option_scorer.1.bias"),
            &ln_d,
            total_opts,
        )?;
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let (mut dir_l, _) = linear_mapped(
            backend,
            model,
            "schema_head.option_scorer.3.weight",
            Some("schema_head.option_scorer.3.bias"),
            &h1,
            total_opts,
        )?;
        for idx in 0..total_opts {
            let bi = opt_item_ids[idx];
            let dec_temp = items[bi]
                .decision_temp_override
                .unwrap_or(model.manifest.quartz.decision_temperature)
                .max(0.05);
            if (dec_temp - 1.0).abs() > 1e-6 {
                dir_l[idx] /= dec_temp;
            }
        }
        all_dir_logits = dir_l;
    }

    // 6. Split per-item outputs
    let mut batch_out = Vec::with_capacity(bsz);
    for (bi, it) in items.iter().enumerate() {
        let (q0, q1) = item_q_ranges[bi];
        let mut results = Vec::with_capacity(q1 - q0);
        for (local_q, gq) in (q0..q1).enumerate() {
            let (os, oe) = opt_offsets[gq];
            let k_q = oe - os;
            let mut alpha = Vec::with_capacity(k_q);
            let mut probs = Vec::with_capacity(k_q);
            let mut strength = 0.0f32;
            for idx in os..oe {
                let a = softplus(all_dir_logits[idx]) + 1.0;
                alpha.push(a);
                strength += a;
            }
            let u_single = if k_q > 0 && strength > 0.0 {
                for &a in &alpha {
                    probs.push(a / strength);
                }
                (k_q as f32) / strength
            } else {
                0.0
            };
            results.push(HeadFieldOutput {
                field_id: it.field_ids[local_q].clone(),
                field_type: it.field_types[local_q].clone(),
                probs,
                alpha,
                epistemic_uncertainty: u_single,
                multi_probs: Vec::new(),
                multi_alpha_pos: Vec::new(),
                multi_beta_neg: Vec::new(),
                multi_epistemic_uncertainty: Vec::new(),
                time_present_prob: None,
                time_start_logits: None,
                time_end_logits: None,
                box_present_prob: None,
                box_pred: None,
                box_iou_conf: None,
                text_present_prob: None,
                text_start_logits: None,
                text_end_logits: None,
            });
        }
        batch_out.push(results);
    }
    Ok(batch_out)
}
