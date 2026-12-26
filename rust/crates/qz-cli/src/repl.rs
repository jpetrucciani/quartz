use crate::client::{QuartzClient, cache_dir, resolve_context_alias};
use crate::markdown::{render_markdown, render_thinking};
use crate::media::{MediaBuildOpts, build_media_payload};
use crate::render::{
    Style, fmt_ms, render_box_field, render_categorical_field, render_context_response,
    render_multi_choice_field, render_score_field, render_text_span_field, render_time_span_field,
};
use crate::{GlobalOpts, build_decision_request, parse_csv_options};
use anyhow::Result;
use rustyline::completion::{Completer, FilenameCompleter, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{Config, Context, Editor, Helper};
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;

const SLASH_COMMANDS: &[&str] = &[
    "/help",
    "/ctx mount ",
    "/ctx append ",
    "/ctx rm",
    "/check ",
    "/decide ",
    "/tag ",
    "/score ",
    "/span ",
    "/box ",
    "/think ",
    "/max-tokens ",
    "/clear",
    "/quit",
];

struct ReplHelper {
    file_completer: FilenameCompleter,
}

impl ReplHelper {
    fn new() -> Self {
        Self {
            file_completer: FilenameCompleter::new(),
        }
    }
}

impl Completer for ReplHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let up_to = &line[..pos];
        for prefix in ["/ctx mount ", "/ctx append "] {
            if let Some(path_part) = up_to.strip_prefix(prefix) {
                let (start, cands) = self.file_completer.complete(path_part, path_part.len(), ctx)?;
                return Ok((prefix.len() + start, cands));
            }
        }
        if up_to.starts_with('/') {
            let matches: Vec<Pair> = SLASH_COMMANDS
                .iter()
                .filter(|cmd| cmd.starts_with(up_to))
                .map(|cmd| Pair {
                    display: cmd.trim_end().to_string(),
                    replacement: (*cmd).to_string(),
                })
                .collect();
            return Ok((0, matches));
        }
        Ok((pos, Vec::new()))
    }
}

impl Hinter for ReplHelper {
    type Hint = String;
}
impl Highlighter for ReplHelper {}
impl Validator for ReplHelper {}
impl Helper for ReplHelper {}

fn repl_history_path() -> PathBuf {
    cache_dir().join("repl_history")
}

fn print_help(st: Style) {
    let help = format!(
        "\n{}\n\
  {}               Mount a text/code dir, image, audio, or video\n\
  {}              Append another file into the active context\n\
  {}                      Drop the active server context\n\
  {}              System-1 boolean check (yes/no + 95% CI)\n\
  {}    System-1 calibrated categorical choice\n\
  {}      System-1 multi-label tagging\n\
  {}        System-1 numeric rubric scoring\n\
  {}               System-1 audio/video/text span lookup\n\
  {}                Vision bounding-box grounding\n\
  {}   Toggle Gemma 4 thinking (shows dimmed trace)\n\
  {}            Set System-2 max output tokens\n\
  {}                      Clear chat history (keeps mounted context)\n\
  {}                       Exit the REPL (or press Ctrl+D)\n",
        st.bold_cyan("Quartz Split-Brain REPL Commands"),
        st.bold("/ctx mount <path>"),
        st.bold("/ctx append <path>"),
        st.bold("/ctx rm"),
        st.bold("/check <predicate>"),
        st.bold("/decide <q> | a,b,c"),
        st.bold("/tag <q> | a,b,c"),
        st.bold("/score <rubric> [| 1..5]"),
        st.bold("/span <query>"),
        st.bold("/box <query>"),
        st.bold("/think off|low|med|high"),
        st.bold("/max-tokens <n>"),
        st.bold("/clear"),
        st.bold("/quit"),
    );
    println!("{help}");
}

pub struct ReplOpts {
    pub file: Option<String>,
    pub context: Option<String>,
    pub max_tokens: usize,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub video_fps: Option<f64>,
    pub video_max_frames: Option<u32>,
    pub no_audio: bool,
}

pub fn run_repl(client: &QuartzClient, g: &GlobalOpts, st: Style, opts: ReplOpts) -> Result<i32> {
    let mut ctx_id = opts.context.as_deref().map(resolve_context_alias);
    let mut ctx_tokens: Option<u64> = None;
    let mut max_tokens = opts.max_tokens;
    let mut reasoning_effort = opts.reasoning_effort;

    let media_opts = || MediaBuildOpts {
        video_fps: opts.video_fps,
        video_max_frames: opts.video_max_frames,
        no_audio: opts.no_audio,
        ..Default::default()
    };

    if let Some(ref f) = opts.file {
        let (m, _) = build_media_payload(Some(f), &media_opts())?;
        let r = client.create_context(&m)?;
        ctx_id = r.get("context_id").and_then(|v| v.as_str()).map(|s| s.to_string());
        ctx_tokens = r.get("total_tokens").and_then(|v| v.as_u64());
        println!("{}", render_context_response(&r, st, "MOUNTED"));
    }

    println!(
        "{}  {}",
        st.bold_cyan("Quartz Split-Brain REPL"),
        st.dim("Enter to chat · Tab to complete /commands · Ctrl+R history · /help · Ctrl+D quit")
    );

    let rl_cfg = Config::builder()
        .auto_add_history(true)
        .max_history_size(500)?
        .build();
    let mut rl: Editor<ReplHelper, DefaultHistory> = Editor::with_config(rl_cfg)?;
    rl.set_helper(Some(ReplHelper::new()));

    let hist_path = repl_history_path();
    if let Some(parent) = hist_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = rl.load_history(&hist_path);

    let mut history: Vec<Value> = Vec::new();

    loop {
        let ctx_label = match (&ctx_id, ctx_tokens) {
            (Some(c), Some(t)) => format!("{c}·{t}t"),
            (Some(c), None) => c.clone(),
            (None, _) => "chat".to_string(),
        };
        let think_tag = reasoning_effort
            .as_deref()
            .map(|e| format!("·think:{e}"))
            .unwrap_or_default();
        let prompt = if st.enabled {
            format!("\x1b[1;36mqz[{ctx_label}{think_tag}]\x1b[0m \x1b[1m❯\x1b[0m ")
        } else {
            format!("qz[{ctx_label}{think_tag}] > ")
        };

        let line = match rl.readline(&prompt) {
            Ok(l) => l,
            Err(ReadlineError::Interrupted) => {
                // Ctrl+C cancels current line without quitting REPL
                continue;
            }
            Err(ReadlineError::Eof) => break,
            Err(e) => return Err(e.into()),
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit" | "/q") {
            break;
        }
        if matches!(trimmed, "/help" | "/?") {
            print_help(st);
            continue;
        }
        if trimmed == "/clear" {
            history.clear();
            println!("{}", st.dim("Conversation history cleared (mounted context preserved)."));
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/max-tokens ") {
            match rest.trim().parse::<usize>() {
                Ok(n) if n > 0 => {
                    max_tokens = n;
                    println!("{}", st.dim(&format!("max_tokens set to {max_tokens}")));
                }
                _ => eprintln!("{} Usage: /max-tokens <positive integer>", st.yellow("Note:")),
            }
            continue;
        }
        if trimmed == "/think" || trimmed.starts_with("/think ") {
            let arg = trimmed.strip_prefix("/think").unwrap_or("").trim().to_ascii_lowercase();
            match arg.as_str() {
                "" => {
                    let cur = reasoning_effort.as_deref().unwrap_or("off");
                    println!("{}", st.dim(&format!("thinking = {cur} (use /think off|low|medium|high)")));
                }
                "off" | "none" | "false" => {
                    reasoning_effort = None;
                    println!("{}", st.dim("thinking disabled"));
                }
                "on" | "low" => {
                    reasoning_effort = Some("low".to_string());
                    println!("{}", st.dim("thinking = low"));
                }
                "med" | "medium" => {
                    reasoning_effort = Some("medium".to_string());
                    println!("{}", st.dim("thinking = medium"));
                }
                "high" => {
                    reasoning_effort = Some("high".to_string());
                    println!("{}", st.dim("thinking = high"));
                }
                other => eprintln!("{} Unknown /think level `{other}` (use off|low|medium|high)", st.yellow("Note:")),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/ctx mount ") {
            match build_media_payload(Some(rest.trim()), &media_opts())
                .and_then(|(m, _)| client.create_context(&m))
            {
                Ok(r) => {
                    ctx_id = r.get("context_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                    ctx_tokens = r.get("total_tokens").and_then(|v| v.as_u64());
                    history.clear();
                    println!("{}", render_context_response(&r, st, "MOUNTED"));
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Mount error:")),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/ctx append ") {
            let Some(ref cid) = ctx_id else {
                eprintln!("{} No active context. Use /ctx mount <path> first.", st.yellow("Note:"));
                continue;
            };
            match build_media_payload(Some(rest.trim()), &media_opts())
                .and_then(|(m, _)| client.append_context(cid, &m))
            {
                Ok(r) => {
                    ctx_tokens = r.get("total_tokens").and_then(|v| v.as_u64());
                    println!("{}", render_context_response(&r, st, "APPENDED"));
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Append error:")),
            }
            continue;
        }
        if trimmed == "/ctx rm" {
            if let Some(cid) = ctx_id.take() {
                ctx_tokens = None;
                let _ = client.delete_context(&cid);
                println!("{}", st.dim(&format!("Removed {cid}")));
            } else {
                println!("{}", st.dim("No active context."));
            }
            continue;
        }
        if let Some(pred) = trimmed.strip_prefix("/check ") {
            let req = build_decision_request(
                g,
                json!([{"id": "check", "type": "choice", "question": pred.trim(), "options": ["yes", "no"]}]),
                json!({}),
                ctx_id.as_deref(),
                None,
                None,
                None,
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/check").cloned().unwrap_or(json!({}));
                    for l in render_categorical_field(&fld, st, pred.trim()) {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/decide ") {
            let Some((q, opts_s)) = rest.split_once('|') else {
                eprintln!("{} Usage: /decide <question> | opt1,opt2,opt3", st.yellow("Note:"));
                continue;
            };
            let opts = parse_csv_options(&[opts_s.to_string()]);
            let req = build_decision_request(
                g,
                json!([{"id": "decision", "type": "choice", "question": q.trim(), "options": opts}]),
                json!({}),
                ctx_id.as_deref(),
                None,
                None,
                None,
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/decision").cloned().unwrap_or(json!({}));
                    for l in render_categorical_field(&fld, st, q.trim()) {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/tag ") {
            let Some((q, lbls_s)) = rest.split_once('|') else {
                eprintln!("{} Usage: /tag <question> | label1,label2,label3", st.yellow("Note:"));
                continue;
            };
            let lbls = parse_csv_options(&[lbls_s.to_string()]);
            let req = build_decision_request(
                g,
                json!([{"id": "tags", "type": "multi_choice", "question": q.trim(), "options": lbls}]),
                json!({}),
                ctx_id.as_deref(),
                None,
                None,
                None,
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/tags").cloned().unwrap_or(json!({}));
                    for l in render_multi_choice_field(&fld, st, 0.5, q.trim()) {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/score ") {
            let (q, scale_s) = rest.split_once('|').unwrap_or((rest, "1,2,3,4,5"));
            let levels = parse_csv_options(&[scale_s.to_string()]);
            let req = build_decision_request(
                g,
                json!([{"id": "score", "type": "score", "question": q.trim(), "options": levels}]),
                json!({}),
                ctx_id.as_deref(),
                None,
                None,
                None,
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/score").cloned().unwrap_or(json!({}));
                    for l in render_score_field(&fld, st, q.trim()) {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }
        if let Some(q) = trimmed.strip_prefix("/span ") {
            let req = build_decision_request(
                g,
                json!([{"id": "span", "type": "time_span", "question": q.trim()}]),
                json!({}),
                ctx_id.as_deref(),
                None,
                None,
                None,
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/span").cloned().unwrap_or(json!({}));
                    let lines = if fld.get("text").is_some() {
                        render_text_span_field(&fld, st, q.trim())
                    } else {
                        render_time_span_field(&fld, st, q.trim())
                    };
                    for l in lines {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }
        if let Some(q) = trimmed.strip_prefix("/box ") {
            let req = build_decision_request(
                g,
                json!([{"id": "target", "type": "box", "question": q.trim()}]),
                json!({}),
                ctx_id.as_deref(),
                Some(true),
                Some(false),
                Some(true),
            );
            match client.decide(&req) {
                Ok(resp) => {
                    let fld = resp.pointer("/decisions/target").cloned().unwrap_or(json!({}));
                    for l in render_box_field(&fld, st, None, q.trim()) {
                        println!("{l}");
                    }
                }
                Err(e) => eprintln!("{} {e:#}", st.red("Error:")),
            }
            continue;
        }

        // System-2 Chat Turn with Rich Markdown Rendering
        history.push(json!({"role": "user", "content": trimmed}));
        let mut payload = serde_json::Map::new();
        payload.insert("messages".to_string(), Value::Array(history.clone()));
        payload.insert("max_tokens".to_string(), json!(max_tokens));
        payload.insert("use_mtp".to_string(), json!(true));
        payload.insert("stream".to_string(), json!(true));
        if let Some(ref cid) = ctx_id {
            payload.insert("context_id".to_string(), json!(cid));
        }
        if let Some(t) = opts.temperature {
            payload.insert("temperature".to_string(), json!(t));
        }
        if let Some(ref eff) = reasoning_effort {
            payload.insert("reasoning_effort".to_string(), json!(eff));
        }

        if st.enabled {
            print!("{}", st.dim("  … "));
            let _ = std::io::stdout().flush();
        }
        match client.chat_stream(&Value::Object(payload), |_| {}) {
            Ok((reply, reasoning, meta)) => {
                if st.enabled {
                    print!("\r\x1b[2K");
                }
                if reasoning_effort.is_some() {
                    if let Some(ref rc) = reasoning {
                        println!("{}\n", render_thinking(rc, st));
                    }
                }
                println!("{}", render_markdown(&reply, st));
                let mut foot = Vec::new();
                if let Some(ms) = meta.get("latency_ms").and_then(|v| v.as_f64()) {
                    foot.push(format!("latency={}", fmt_ms(Some(ms))));
                }
                if let Some(toks) = meta.get("completion_tokens").and_then(|v| v.as_u64()) {
                    foot.push(format!("tokens={toks}"));
                }
                if !foot.is_empty() {
                    println!("  {}\n", st.dim(&foot.join("  ")));
                } else {
                    println!();
                }
                if !reply.is_empty() {
                    history.push(json!({"role": "assistant", "content": reply}));
                }
            }
            Err(e) => {
                if st.enabled {
                    print!("\r\x1b[2K");
                }
                history.pop();
                eprintln!("{} {e:#}", st.red("Error:"));
            }
        }
    }

    let _ = rl.save_history(&hist_path);
    Ok(0)
}
