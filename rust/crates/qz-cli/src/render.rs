use serde_json::Value;
use std::io::IsTerminal;

#[derive(Clone, Copy)]
pub struct Style {
    pub enabled: bool,
}

impl Style {
    pub fn detect(no_color: bool) -> Self {
        let env_no = std::env::var_os("NO_COLOR").is_some();
        let enabled = !no_color && !env_no && std::io::stdout().is_terminal();
        Self { enabled }
    }

    fn wrap(&self, code: &str, s: &str) -> String {
        if !self.enabled {
            s.to_string()
        } else {
            format!("\x1b[{code}m{s}\x1b[0m")
        }
    }

    pub fn bold(&self, s: &str) -> String {
        self.wrap("1", s)
    }
    pub fn dim(&self, s: &str) -> String {
        self.wrap("2", s)
    }
    pub fn green(&self, s: &str) -> String {
        self.wrap("32", s)
    }
    pub fn bold_green(&self, s: &str) -> String {
        self.wrap("1;32", s)
    }
    pub fn yellow(&self, s: &str) -> String {
        self.wrap("33", s)
    }
    pub fn bold_yellow(&self, s: &str) -> String {
        self.wrap("1;33", s)
    }
    pub fn red(&self, s: &str) -> String {
        self.wrap("31", s)
    }
    pub fn bold_cyan(&self, s: &str) -> String {
        self.wrap("1;36", s)
    }
}

pub fn prob_bar(prob: f64, width: usize) -> String {
    let p = prob.clamp(0.0, 1.0);
    let filled = (p * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

pub fn fmt_ms(ms: Option<f64>) -> String {
    match ms {
        None => "-".to_string(),
        Some(v) if v >= 1000.0 => format!("{:.2}s", v / 1000.0),
        Some(v) => format!("{v:.1}ms"),
    }
}

pub fn fmt_timestamp(sec: f64) -> String {
    let s = sec.max(0.0);
    let mins = (s / 60.0).floor() as u64;
    let rem = s - (mins as f64) * 60.0;
    format!("{mins:02}:{rem:04.1}")
}

pub fn render_meta_footer(resp: &Value, st: Style) -> String {
    let mut parts = Vec::new();
    if let Some(ms) = resp.get("latency_ms").and_then(|v| v.as_f64()) {
        parts.push(format!("latency={}", fmt_ms(Some(ms))));
    }
    if let Some(loops) = resp.get("loops_used").and_then(|v| v.as_u64()) {
        parts.push(format!("loops={loops}"));
    }
    if let Some(cid) = resp.get("context_id").and_then(|v| v.as_str()) {
        parts.push(format!("ctx={cid}"));
    }
    if let Some(esc) = resp.get("cascade_escalated").and_then(|v| v.as_bool()) {
        if esc {
            parts.push("escalated=S2".to_string());
        }
    }
    st.dim(&parts.join("  "))
}

pub fn render_categorical_field(field: &Value, st: Style, header: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let choice = field
        .get("best_option")
        .or_else(|| field.get("decision"))
        .or_else(|| field.get("choice"))
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let abstain = field
        .get("needs_escalation")
        .or_else(|| field.get("abstain"))
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| field.get("decision").and_then(|v| v.as_str()) == Some("abstain"));
    let unc = field.get("epistemic_uncertainty").and_then(|v| v.as_f64());

    let badge = if abstain {
        st.bold_yellow(&format!("ABSTAIN (top={choice})"))
    } else {
        st.bold_green(choice)
    };
    let unc_str = unc.map(|u| format!("  {}", st.dim(&format!("unc={u:.3}")))).unwrap_or_default();
    lines.push(format!("{} → {badge}{unc_str}", st.bold(header)));

    if let Some(probs) = field.get("probs").and_then(|v| v.as_object()) {
        let mut items: Vec<(&String, f64)> = probs
            .iter()
            .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ci_map = field
            .get("credible_intervals_95")
            .or_else(|| field.get("ci_95"))
            .and_then(|v| v.as_object());
        let label_w = items
            .iter()
            .map(|(k, _)| k.chars().count())
            .max()
            .unwrap_or(4)
            .max(4);
        for (opt, p) in items {
            let ci = ci_map
                .and_then(|m| m.get(opt))
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .map(|a| {
                    format!(
                        " [{:.2}, {:.2}]",
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0)
                    )
                })
                .unwrap_or_default();
            let bar = prob_bar(p, 18);
            let padded = format!("{opt:<label_w$}");
            let (label, bar_str) = if opt == choice {
                (st.bold_cyan(&padded), st.green(&bar))
            } else {
                (padded, st.dim(&bar))
            };
            lines.push(format!("  {label}  {bar_str}  {:5.1}%{}", p * 100.0, st.dim(&ci)));
        }
    }
    lines
}

pub fn render_score_field(field: &Value, st: Style, header: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let expected = field.get("expected_score").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let choice = field
        .get("best_option")
        .or_else(|| field.get("decision"))
        .or_else(|| field.get("choice"))
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    lines.push(format!(
        "{} → {} {}",
        st.bold(header),
        st.bold_green(&format!("{expected:.2}")),
        st.dim(&format!("(mode={choice})"))
    ));
    if let Some(probs) = field.get("probs").and_then(|v| v.as_object()) {
        let label_w = probs
            .keys()
            .map(|k| k.chars().count())
            .max()
            .unwrap_or(4)
            .max(4);
        for (k, v) in probs {
            let p = v.as_f64().unwrap_or(0.0);
            let padded = format!("{k:<label_w$}");
            let bar = prob_bar(p, 18);
            let (label, bar_str) = if k == choice {
                (st.bold_cyan(&padded), st.green(&bar))
            } else {
                (padded, st.dim(&bar))
            };
            lines.push(format!("  {label}  {bar_str}  {:5.1}%", p * 100.0));
        }
    }
    lines
}

pub fn render_multi_choice_field(field: &Value, st: Style, threshold: f64, header: &str) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(st.bold(header));
    if let Some(probs) = field.get("probs").and_then(|v| v.as_object()) {
        let mut items: Vec<(&String, f64)> = probs
            .iter()
            .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        let label_w = items
            .iter()
            .map(|(k, _)| k.chars().count())
            .max()
            .unwrap_or(4)
            .max(4);
        for (lbl, p) in items {
            let mark = if p >= threshold { st.bold_green("✓") } else { st.dim("·") };
            let padded = format!("{lbl:<label_w$}");
            let bar = prob_bar(p, 18);
            let (name, bar_str) = if p >= threshold {
                (st.bold_green(&padded), st.green(&bar))
            } else {
                (padded, st.dim(&bar))
            };
            lines.push(format!("  {mark} {name}  {bar_str}  {:5.1}%", p * 100.0));
        }
    }
    lines
}

pub fn render_box_field(
    field: &Value,
    st: Style,
    image_size: Option<(u32, u32)>,
    header: &str,
) -> Vec<String> {
    let mut lines = Vec::new();
    let b = field
        .get("box")
        .and_then(|v| v.as_array())
        .map(|a| {
            [
                a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
                a.get(3).and_then(|v| v.as_f64()).unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0; 4]);
    let present = field.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let iou_conf = field.get("iou_conf").and_then(|v| v.as_f64());

    let conf_str = iou_conf
        .map(|c| format!("  iou_conf={:.1}%", c * 100.0))
        .unwrap_or_default();
    lines.push(format!(
        "{} → present={} {}",
        st.bold(header),
        st.bold_green(&format!("{:.1}%", present * 100.0)),
        st.dim(&conf_str)
    ));
    lines.push(format!(
        "  norm_box: [{:.4}, {:.4}, {:.4}, {:.4}]",
        b[0], b[1], b[2], b[3]
    ));
    if let Some((w, h)) = image_size {
        let px = [
            (b[0] * w as f64).round() as i64,
            (b[1] * h as f64).round() as i64,
            (b[2] * w as f64).round() as i64,
            (b[3] * h as f64).round() as i64,
        ];
        lines.push(format!(
            "  pixels ({w}x{h}): [{}, {}, {}, {}]",
            px[0], px[1], px[2], px[3]
        ));
    }
    lines
}

pub fn render_time_span_field(field: &Value, st: Style, header: &str) -> Vec<String> {
    let start = field
        .get("start_sec")
        .or_else(|| field.get("start_s"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let end = field
        .get("end_sec")
        .or_else(|| field.get("end_s"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let present = field.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
    vec![format!(
        "{} → {} → {}  {}",
        st.bold(header),
        st.bold_green(&fmt_timestamp(start)),
        st.bold_green(&fmt_timestamp(end)),
        st.dim(&format!("({start:.2}s..{end:.2}s, present={:.1}%)", present * 100.0))
    )]
}

pub fn render_text_span_field(field: &Value, st: Style, header: &str) -> Vec<String> {
    let text = field.get("text").and_then(|v| v.as_str()).unwrap_or("");
    let present = field.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
    vec![
        format!(
            "{}  {}",
            st.bold(header),
            st.dim(&format!("present={:.1}%", present * 100.0))
        ),
        format!("  {}", st.green(text)),
    ]
}

pub fn render_context_response(resp: &Value, st: Style, label: &str) -> String {
    let cid = resp.get("context_id").and_then(|v| v.as_str()).unwrap_or("?");
    let toks = resp.get("total_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
    let blocks = resp.get("num_blocks").and_then(|v| v.as_u64()).unwrap_or(0);
    format!(
        "{} {}  {}",
        st.bold_green(label),
        st.bold_cyan(cid),
        st.dim(&format!("tokens={toks} blocks={blocks}"))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for ch in chars.by_ref() {
                    if ch == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    fn bar_col(line: &str) -> usize {
        let plain = strip_ansi(line);
        plain
            .chars()
            .position(|c| c == '█' || c == '░')
            .expect("expected probability bar in rendered row")
    }

    #[test]
    fn test_categorical_bar_alignment_with_and_without_ansi() {
        let field = json!({
            "decision": "no",
            "best_option": "no",
            "epistemic_uncertainty": 0.046,
            "probs": { "no": 0.977, "yes": 0.023 },
            "credible_intervals_95": { "no": [0.92, 1.0], "yes": [0.0, 0.08] }
        });
        for enabled in [false, true] {
            let lines = render_categorical_field(&field, Style { enabled }, "Has secrets?");
            assert_eq!(lines.len(), 3);
            assert_eq!(bar_col(&lines[1]), bar_col(&lines[2]));
            assert_eq!(strip_ansi(&lines[1]), "  no    ██████████████████   97.7% [0.92, 1.00]");
            assert_eq!(strip_ansi(&lines[2]), "  yes   ░░░░░░░░░░░░░░░░░░    2.3% [0.00, 0.08]");
        }
    }

    #[test]
    fn test_multi_choice_and_score_bar_alignment_with_ansi() {
        let mc = json!({
            "probs": { "urgent": 0.91, "low": 0.12 }
        });
        let mc_lines = render_multi_choice_field(&mc, Style { enabled: true }, 0.5, "Tags");
        assert_eq!(bar_col(&mc_lines[1]), bar_col(&mc_lines[2]));

        let sc = json!({
            "expected_score": 4.2,
            "best_option": "4",
            "probs": { "1": 0.05, "4": 0.75, "5": 0.20 }
        });
        let sc_lines = render_score_field(&sc, Style { enabled: true }, "Quality");
        assert_eq!(bar_col(&sc_lines[1]), bar_col(&sc_lines[2]));
        assert_eq!(bar_col(&sc_lines[2]), bar_col(&sc_lines[3]));
    }
}
