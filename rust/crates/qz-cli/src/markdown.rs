use crate::render::Style;

/// Render Markdown into clean, Claude-Code / Codex-style ANSI terminal output.
/// When `st.enabled` is false (non-TTY pipe or `--no-color`), returns the plain text cleanly.
pub fn render_markdown(md: &str, st: Style) -> String {
    if !st.enabled {
        return md.to_string();
    }

    let mut out: Vec<String> = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();

    for raw_line in md.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                code_lang = rest.trim().to_string();
                let hdr = if code_lang.is_empty() {
                    "╭───".to_string()
                } else {
                    format!("╭─ {code_lang} ───")
                };
                out.push(format!("\x1b[2;36m{hdr}\x1b[0m"));
            } else {
                in_code = false;
                code_lang.clear();
                out.push("\x1b[2;36m╰──────────\x1b[0m".to_string());
            }
            continue;
        }

        if in_code {
            out.push(format!("\x1b[2;36m│\x1b[0m \x1b[38;5;252m{raw_line}\x1b[0m"));
            continue;
        }

        // Horizontal rules
        let t = raw_line.trim();
        if t.len() >= 3
            && (t.chars().all(|c| c == '-' || c == ' ')
                || t.chars().all(|c| c == '*' || c == ' ')
                || t.chars().all(|c| c == '_' || c == ' '))
            && t.chars().filter(|c| !c.is_whitespace()).count() >= 3
        {
            out.push("\x1b[2m────────────────────────────────────────\x1b[0m".to_string());
            continue;
        }

        // Headings
        if let Some(h) = trimmed.strip_prefix("### ") {
            out.push(format!("\x1b[1;36m{}\x1b[0m", render_inline(h)));
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            out.push(format!("\x1b[1;96m{}\x1b[0m", render_inline(h)));
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            out.push(format!("\x1b[1;4;96m{}\x1b[0m", render_inline(h)));
            continue;
        }

        // Blockquotes
        if let Some(q) = trimmed.strip_prefix("> ") {
            out.push(format!("\x1b[2;36m▎\x1b[0m \x1b[3m{}\x1b[0m", render_inline(q)));
            continue;
        }

        // Pipe tables
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            if is_table_separator(trimmed) {
                out.push(format!("\x1b[2m{raw_line}\x1b[0m"));
            } else {
                let styled_cells: Vec<String> = trimmed
                    .trim_matches('|')
                    .split('|')
                    .map(|c| format!(" {} ", render_inline(c.trim())))
                    .collect();
                out.push(format!(
                    "\x1b[2m│\x1b[0m{}\x1b[2m│\x1b[0m",
                    styled_cells.join("\x1b[2m│\x1b[0m")
                ));
            }
            continue;
        }

        // Bullet lists (`- `, `* `, `+ `) preserving indentation
        let indent_len = raw_line.len() - trimmed.len();
        let indent = &raw_line[..indent_len];
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            out.push(format!("{indent}\x1b[36m•\x1b[0m {}", render_inline(item)));
            continue;
        }

        // Numbered lists (`1. `, `2) `)
        if let Some((num, rest)) = split_ordered_list(trimmed) {
            out.push(format!("{indent}\x1b[1;36m{num}\x1b[0m {}", render_inline(rest)));
            continue;
        }

        out.push(render_inline(raw_line));
    }

    if in_code {
        out.push("\x1b[2;36m╰──────────\x1b[0m".to_string());
    }

    out.join("\n")
}

/// Render a dimmed, indented thinking block for `/think` mode.
pub fn render_thinking(reasoning: &str, st: Style) -> String {
    if !st.enabled {
        return format!("[thinking]\n{reasoning}\n[/thinking]");
    }
    let mut lines = vec!["\x1b[2;3m╭─ thought ───\x1b[0m".to_string()];
    for l in reasoning.lines() {
        lines.push(format!("\x1b[2;3m│ {l}\x1b[0m"));
    }
    lines.push("\x1b[2;3m╰──────────\x1b[0m".to_string());
    lines.join("\n")
}

fn is_table_separator(line: &str) -> bool {
    let inner = line.trim_matches('|');
    !inner.is_empty()
        && inner
            .chars()
            .all(|c| c == '-' || c == ':' || c == '|' || c.is_whitespace())
        && inner.contains('-')
}

fn split_ordered_list(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i + 1 >= bytes.len() {
        return None;
    }
    if (bytes[i] == b'.' || bytes[i] == b')') && bytes[i + 1] == b' ' {
        Some((&s[..=i], &s[i + 2..]))
    } else {
        None
    }
}

/// Render inline markdown (`code`, **bold**, *italic*, [label](url)).
fn render_inline(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut out = String::with_capacity(input.len() + 16);

    while i < n {
        // Inline code: `...`
        if chars[i] == '`' {
            if let Some(end) = (i + 1..n).find(|&j| chars[j] == '`') {
                let code: String = chars[i + 1..end].iter().collect();
                out.push_str("\x1b[96;48;5;236m ");
                out.push_str(&code);
                out.push_str(" \x1b[0m");
                i = end + 1;
                continue;
            }
        }

        // Bold: **...**
        if i + 1 < n && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(end) = (i + 2..n.saturating_sub(1)).find(|&j| chars[j] == '*' && chars[j + 1] == '*') {
                let inner: String = chars[i + 2..end].iter().collect();
                out.push_str("\x1b[1m");
                out.push_str(&render_inline(&inner));
                out.push_str("\x1b[22m");
                i = end + 2;
                continue;
            }
        }

        // Italic: *...* (avoid matching standalone `* `)
        if chars[i] == '*' && (i + 1 < n && !chars[i + 1].is_whitespace()) {
            if let Some(end) = (i + 1..n).find(|&j| chars[j] == '*' && !chars[j - 1].is_whitespace()) {
                let inner: String = chars[i + 1..end].iter().collect();
                out.push_str("\x1b[3m");
                out.push_str(&inner);
                out.push_str("\x1b[23m");
                i = end + 1;
                continue;
            }
        }

        // Links: [label](url)
        if chars[i] == '[' {
            if let Some(rb) = (i + 1..n).find(|&j| chars[j] == ']') {
                if rb + 1 < n && chars[rb + 1] == '(' {
                    if let Some(rp) = (rb + 2..n).find(|&j| chars[j] == ')') {
                        let label: String = chars[i + 1..rb].iter().collect();
                        let url: String = chars[rb + 2..rp].iter().collect();
                        out.push_str("\x1b[4;36m");
                        out.push_str(&label);
                        out.push_str("\x1b[0m \x1b[2m(");
                        out.push_str(&url);
                        out.push_str(")\x1b[0m");
                        i = rp + 1;
                        continue;
                    }
                }
            }
        }

        out.push(chars[i]);
        i += 1;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_markdown_plain_passthrough_when_no_color() {
        let src = "# Title\n- **bold** and `code`";
        assert_eq!(render_markdown(src, Style { enabled: false }), src);
    }

    #[test]
    fn test_markdown_ansi_renders_blocks_and_inline() {
        let src = "## Summary\n- **AP Sion**: `100%` *classic*\n```rust\nfn main() {}\n```";
        let out = render_markdown(src, Style { enabled: true });
        assert!(out.contains("Summary"));
        assert!(out.contains("•\x1b[0m "));
        assert!(out.contains("\x1b[1mAP Sion\x1b[22m"));
        assert!(out.contains("100%"));
        assert!(out.contains("╭─ rust ───"));
        assert!(out.contains("│"));
        assert!(out.contains("╰──────────"));
    }
}
