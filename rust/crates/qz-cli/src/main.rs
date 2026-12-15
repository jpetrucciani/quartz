mod client;
mod media;
mod render;

use anyhow::{Context, Result, bail};
use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::{Shell, generate};
use client::{
    QuartzClient, cache_dir, load_config, pull_hf_files, read_daemon_state,
    resolve_context_alias, resolve_endpoint, resolve_pull_spec, save_alias, save_config,
    start_local_daemon, stop_local_daemon,
};
use media::{
    MediaBuildOpts, Modality, annotate_box_image, assemble_video_frames,
    build_image_sequence_payload, build_media_payload, crop_box_image,
    crop_box_image_padded_base64, detect_modality, export_time_clip, extract_video_frames,
    get_image_size,
};
use render::{
    Style, render_box_field, render_categorical_field, render_context_response, render_meta_footer,
    render_multi_choice_field, render_score_field, render_text_span_field, render_time_span_field,
};
use serde_json::{Map, Value, json};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(
    name = "qz",
    version,
    about = "Fast, static pure-Rust multimodal CLI for Quartz System-1 Decisions & System-2 Chat"
)]
struct Cli {
    #[command(flatten)]
    global: GlobalOpts,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct GlobalOpts {
    /// Quartz server URL (precedence: --url > QUARTZ_URL > ~/.config/quartz/config.toml > http://127.0.0.1:8080)
    #[arg(long, global = true)]
    url: Option<String>,

    /// Optional path to file containing Bearer API key (alternative to QUARTZ_API_KEY env var)
    #[arg(long, global = true)]
    api_key_file: Option<PathBuf>,

    /// Emit raw JSON output for scripts and pipelines
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    /// Disable ANSI color output (also honors NO_COLOR)
    #[arg(long, global = true, default_value_t = false)]
    no_color: bool,

    /// System-1 readout mode (head, logit, ensemble)
    #[arg(long, global = true)]
    readout: Option<String>,

    /// Optional System-1 decision temperature override
    #[arg(long, global = true)]
    decision_temp: Option<f64>,

    /// Native S1->S2 cascade confidence threshold (e.g. 0.75)
    #[arg(long, global = true)]
    cascade: Option<f64>,

    /// Max System-2 tokens when cascade triggers
    #[arg(long, global = true)]
    cascade_tokens: Option<usize>,

    /// Gemma 4 native thinking effort on escalated cascade queries (low, medium, high)
    #[arg(long, global = true)]
    cascade_think: Option<String>,

    /// Enable pure-Rust deterministic calc/calendar/interval tools inside System-2 cascade
    #[arg(long, global = true, default_value_t = false)]
    cascade_tools: bool,

    /// Abstention threshold (default: 0.40)
    #[arg(long, global = true, default_value_t = 0.40)]
    abstain_threshold: f64,

    /// Adaptive looped-core iterations T in 1..3 (default: 1)
    #[arg(long, global = true, default_value_t = 1)]
    max_loops: usize,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Check Quartz server /health, /v1/models, and local daemon status
    Status,

    /// View or update ~/.config/quartz/config.toml
    Config {
        #[command(subcommand)]
        cmd: ConfigCmd,
    },

    /// Manage a local background `quartz serve` daemon
    Daemon {
        #[command(subcommand)]
        cmd: DaemonCmd,
    },

    /// Download a single Quartz model quant + lazy lm_head shard (+ LoRA sidecars on 4B) from HuggingFace
    Pull {
        /// Model preset: 4b, 4b-nvfp4, 4b-int8, 4b-q4_0, 2b, 2b-nvfp4, 2b-int8, 2b-q4_0
        model: String,
        /// Optional quantization override (nvfp4, int8, q4_0)
        #[arg(long)]
        quant: Option<String>,
        /// Optional HuggingFace repo override (default: jacobi/quartz-4b or jacobi/quartz-2b)
        #[arg(long)]
        repo: Option<String>,
        /// HuggingFace branch/tag revision (default: main)
        #[arg(long, default_value = "main")]
        revision: String,
        /// Destination directory (default: ~/.cache/quartz/models/quartz-<size>)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Skip downloading 4B zero-drift LoRA sidecars
        #[arg(long, default_value_t = false)]
        no_loras: bool,
        /// Re-download files even if they already exist locally
        #[arg(long, default_value_t = false)]
        force: bool,
    },

    /// Ground an object / UI element / document region in an image or video
    Box {
        /// Path to image or video file
        target: String,
        /// Object or referring expression to locate
        query: String,
        /// Vision token budget (default: 560 image, 140 video)
        #[arg(long)]
        budget: Option<u32>,
        /// Enable 2-pass coarse-to-fine box zoom
        #[arg(long, default_value_t = false)]
        zoom: bool,
        /// Enable 2x2 overlapping quadrant high-res tiling
        #[arg(long, default_value_t = false)]
        tiled: bool,
        /// Disable S1->S2 box cascade (use Pure-S1 only)
        #[arg(long, default_value_t = false)]
        no_cascade: bool,
        /// Write annotated image with bounding box (pure Rust, no Pillow needed)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write cropped bounding box image (pure Rust)
        #[arg(long)]
        crop: Option<PathBuf>,
        /// Video sampling FPS (default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        fps: f64,
        /// Max frames to process for video (default: 16)
        #[arg(long, default_value_t = 16)]
        max_frames: u32,
        /// Write annotated MP4 video (requires ffmpeg)
        #[arg(long)]
        out_video: Option<PathBuf>,
    },

    /// Fast OCR on an image, video, or directory of frame images (optional --region crop-zoom & --json-schema)
    Ocr {
        /// Path to image, video, or directory of image frames
        target: String,
        /// Vision token budget per image/frame (default: 560 image, 280 video; use 1120 for dense pages)
        #[arg(long)]
        budget: Option<u32>,
        /// Optional region/element to locate & crop first via `qz box` before OCR (great for tiny tables/labels)
        #[arg(long)]
        region: Option<String>,
        /// Custom OCR instruction / prompt override
        #[arg(long)]
        prompt: Option<String>,
        /// Path to JSON Schema file for structured OCR extraction (e.g. receipt/invoice JSON)
        #[arg(long)]
        json_schema: Option<PathBuf>,
        /// Video sampling FPS (default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        fps: f64,
        /// Max frames to OCR for video or image directory (default: 8)
        #[arg(long, default_value_t = 8)]
        max_frames: u32,
        /// Max output tokens (default: 512)
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Disable SSE token streaming
        #[arg(long, default_value_t = false)]
        no_stream: bool,
    },

    /// Calibrated categorical decision with 95% credible intervals
    Decide {
        question: String,
        /// Input file (text/image/audio/video) or `-` for stdin
        input: Option<String>,
        /// Comma-separated options (repeatable)
        #[arg(short = 'o', long = "options", required = true)]
        options: Vec<String>,
        /// Persistent context_id or local alias
        #[arg(short = 'c', long)]
        context: Option<String>,
        /// Field type: choice or noul
        #[arg(long = "type", default_value = "choice")]
        field_type: String,
        /// Optional vision token budget
        #[arg(long)]
        budget: Option<u32>,
        /// Automatically invoke /v1/escalate if abstained
        #[arg(long, default_value_t = false)]
        escalate: bool,
        #[arg(long, default_value_t = 128)]
        max_rationale_tokens: usize,
    },

    /// Shell-native boolean gate (exit 0=yes, 1=no, 2=abstain)
    Check {
        predicate: String,
        input: Option<String>,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long)]
        budget: Option<u32>,
        /// Suppress stdout (exit code only)
        #[arg(short = 'q', long, default_value_t = false)]
        quiet: bool,
    },

    /// Filter file paths (or stdin lines with --lines) by a System-1 predicate
    Filter {
        predicate: String,
        paths: Vec<String>,
        /// Treat inputs as raw text lines instead of file paths
        #[arg(long, default_value_t = false)]
        lines: bool,
        /// Minimum P(yes) threshold
        #[arg(long, default_value_t = 0.70)]
        min_conf: f64,
        #[arg(long)]
        budget: Option<u32>,
        /// Invert match selection
        #[arg(short = 'v', long, default_value_t = false)]
        invert: bool,
        /// Prefix output lines with P(yes) score
        #[arg(long, default_value_t = false)]
        show_conf: bool,
    },

    /// Calibrated numeric rubric score + 95% CI
    Score {
        rubric: String,
        input: Option<String>,
        #[arg(long, default_value = "1,2,3,4,5")]
        scale: String,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long)]
        budget: Option<u32>,
    },

    /// Multi-label independent probabilities
    Tag {
        question: String,
        input: Option<String>,
        #[arg(short = 'l', long = "labels", required = true)]
        labels: Vec<String>,
        #[arg(long, default_value_t = 0.50)]
        threshold: f64,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long)]
        budget: Option<u32>,
    },

    /// Extract exact text_span or audio/video time_span (with optional --clip via ffmpeg)
    Span {
        query: String,
        input: Option<String>,
        #[arg(short = 'c', long)]
        context: Option<String>,
        /// Force span type: text_span or time_span
        #[arg(long = "type")]
        span_type: Option<String>,
        /// Export matching audio/video clip via ffmpeg
        #[arg(long)]
        clip: Option<PathBuf>,
        #[arg(long)]
        fps: Option<f64>,
        #[arg(long)]
        max_frames: Option<u32>,
    },

    /// Run a multi-field JSON schema in ONE single-pass /v1/decide call
    Analyze {
        input: Option<String>,
        #[arg(long)]
        schema: PathBuf,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long)]
        budget: Option<u32>,
    },

    /// Manage persistent sparse ContextHandles (/v1/contexts)
    Ctx {
        #[command(subcommand)]
        cmd: CtxCmd,
    },

    /// Smart Q&A: fast System-1 span first, auto-escalating to System-2 chat
    Ask {
        /// Either "<question>" or <file|-> "<question>"
        #[arg(required = true)]
        ask_args: Vec<String>,
        #[arg(short = 'c', long)]
        context: Option<String>,
        /// Skip System-1 span and go directly to System-2 chat
        #[arg(long, default_value_t = false)]
        chat: bool,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long, default_value_t = false)]
        no_stream: bool,
    },

    /// System-2 chat completion with live SSE streaming & optional JSON Schema output
    Chat {
        prompt: String,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Path to JSON Schema file for strict OpenAI structured output
        #[arg(long)]
        json_schema: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        no_mtp: bool,
        #[arg(long, default_value_t = false)]
        no_stream: bool,
    },

    /// Interactive Split-Brain REPL (System-1 slash commands + System-2 chat)
    Repl {
        file: Option<String>,
        #[arg(short = 'c', long)]
        context: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        temperature: Option<f64>,
    },

    /// Generate shell tab-completion scripts (bash, zsh, fish, elvish, powershell)
    Completions {
        /// Target shell
        shell: Shell,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigCmd {
    /// Show resolved endpoint and config file path
    Show,
    /// Save default remote Quartz server URL (and optional api_key_file path) to ~/.config/quartz/config.toml
    Set {
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key_file: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
enum DaemonCmd {
    Start {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long = "lora")]
        loras: Vec<String>,
        #[arg(long, default_value_t = 60)]
        timeout: u64,
    },
    Status,
    Stop,
}

#[derive(Subcommand, Debug)]
enum CtxCmd {
    Mount {
        path: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        budget: Option<u32>,
        #[arg(long)]
        fps: Option<f64>,
        #[arg(long)]
        max_frames: Option<u32>,
        #[arg(long, default_value_t = 500)]
        max_files: usize,
        #[arg(long)]
        ext: Option<String>,
    },
    Append {
        context_id: String,
        path: String,
        #[arg(long)]
        budget: Option<u32>,
    },
    Rm {
        context_id: String,
    },
}

pub fn parse_csv_options(items: &[String]) -> Vec<String> {
    items
        .iter()
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn build_decision_request(
    g: &GlobalOpts,
    schema: Value,
    media: Value,
    context_id: Option<&str>,
    box_zoom: Option<bool>,
    box_tiled: Option<bool>,
    box_cascade: Option<bool>,
) -> Value {
    let mut obj = Map::new();
    obj.insert("schema".to_string(), schema);
    obj.insert("media".to_string(), media);
    obj.insert("abstain_threshold".to_string(), json!(g.abstain_threshold));
    obj.insert("max_loops".to_string(), json!(g.max_loops));
    if let Some(cid) = context_id {
        obj.insert("context_id".to_string(), json!(resolve_context_alias(cid)));
    }
    if let Some(ref r) = g.readout {
        obj.insert("readout".to_string(), json!(r));
    }
    if let Some(t) = g.decision_temp {
        obj.insert("decision_temperature".to_string(), json!(t));
    }
    if let Some(c) = g.cascade {
        obj.insert("cascade_conf_threshold".to_string(), json!(c));
    }
    if let Some(ct) = g.cascade_tokens {
        obj.insert("cascade_max_tokens".to_string(), json!(ct));
    }
    if let Some(ref effort) = g.cascade_think {
        obj.insert("cascade_reasoning_effort".to_string(), json!(effort));
    }
    if g.cascade_tools {
        obj.insert("cascade_tools".to_string(), json!(true));
    }
    if let Some(z) = box_zoom {
        obj.insert("box_zoom".to_string(), json!(z));
    }
    if let Some(t) = box_tiled {
        obj.insert("box_tiled".to_string(), json!(t));
    }
    if let Some(bc) = box_cascade {
        obj.insert("box_cascade".to_string(), json!(bc));
    }
    Value::Object(obj)
}

fn run_chat_turn(
    client: &QuartzClient,
    messages: Value,
    context_id: Option<&str>,
    max_tokens: usize,
    temperature: Option<f64>,
    reasoning_effort: Option<&str>,
    json_schema: Option<&Path>,
    use_mtp: bool,
    stream: bool,
    as_json: bool,
) -> Result<String> {
    let mut obj = Map::new();
    obj.insert("messages".to_string(), messages);
    obj.insert("max_tokens".to_string(), json!(max_tokens));
    obj.insert("use_mtp".to_string(), json!(use_mtp));
    obj.insert("stream".to_string(), json!(stream && !as_json));
    if let Some(cid) = context_id {
        obj.insert("context_id".to_string(), json!(resolve_context_alias(cid)));
    }
    if let Some(t) = temperature {
        obj.insert("temperature".to_string(), json!(t));
    }
    if let Some(eff) = reasoning_effort {
        obj.insert("reasoning_effort".to_string(), json!(eff));
    }
    if let Some(sp) = json_schema {
        let raw = std::fs::read_to_string(sp)
            .with_context(|| format!("Failed reading --json-schema {}", sp.display()))?;
        let schema_val: Value = serde_json::from_str(&raw)?;
        obj.insert(
            "response_format".to_string(),
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": sp.file_stem().and_then(|s| s.to_str()).unwrap_or("response"),
                    "strict": true,
                    "schema": schema_val
                }
            }),
        );
    }
    let payload = Value::Object(obj);

    if stream && !as_json {
        let mut out = std::io::stdout().lock();
        let (full, _meta) = client.chat_stream(&payload, |delta| {
            let _ = write!(out, "{delta}");
            let _ = out.flush();
        })?;
        writeln!(out)?;
        Ok(full)
    } else {
        let resp = client.post_json("/v1/chat/completions", &payload)?;
        let text = resp
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if as_json {
            println!("{}", serde_json::to_string_pretty(&resp)?);
        } else {
            println!("{text}");
        }
        Ok(text)
    }
}

fn make_client(g: &GlobalOpts) -> Result<QuartzClient> {
    let (url, key) = resolve_endpoint(g.url.as_deref(), g.api_key_file.as_deref())?;
    Ok(QuartzClient::new(url, key))
}

fn run(cli: Cli) -> Result<i32> {
    let g = &cli.global;
    let st = Style::detect(g.no_color);

    match cli.command {
        Commands::Config { cmd } => match cmd {
            ConfigCmd::Show => {
                let (url, key) = resolve_endpoint(g.url.as_deref(), g.api_key_file.as_deref())?;
                let cfg_file = client::config_path();
                if g.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "config_path": cfg_file.display().to_string(),
                            "resolved_url": url,
                            "auth_configured": key.is_some(),
                        }))?
                    );
                } else {
                    println!("config_path:     {}", cfg_file.display());
                    println!("resolved_url:    {url}");
                    println!("auth_configured: {}", key.is_some());
                }
                Ok(0)
            }
            ConfigCmd::Set { url, api_key_file } => {
                let mut cfg = load_config();
                if let Some(u) = url {
                    cfg.url = Some(u);
                }
                if let Some(f) = api_key_file {
                    cfg.api_key_file = Some(f);
                }
                let p = save_config(&cfg)?;
                println!("Saved configuration to {}", p.display());
                Ok(0)
            }
        },

        Commands::Daemon { cmd } => match cmd {
            DaemonCmd::Start {
                model,
                bind,
                backend,
                loras,
                timeout,
            } => {
                let d = start_local_daemon(&model, &bind, &backend, &loras, timeout)?;
                if g.json {
                    println!("{}", serde_json::to_string_pretty(&d)?);
                } else {
                    println!(
                        "{} pid={} url={} log={}",
                        st.bold_green("STARTED"),
                        d.pid,
                        d.url,
                        d.log_path
                    );
                }
                Ok(0)
            }
            DaemonCmd::Status => {
                let d = read_daemon_state();
                let alive = d.as_ref().map(|s| client::is_pid_alive(s.pid)).unwrap_or(false);
                if g.json {
                    println!("{}", serde_json::to_string_pretty(&json!({"running": alive, "daemon": d}))?);
                } else if let Some(s) = d {
                    let badge = if alive { st.bold_green("RUNNING") } else { st.yellow("STOPPED (stale)") };
                    println!("{badge} pid={} url={} model={}", s.pid, s.url, s.model);
                } else {
                    println!("{}", st.dim("No managed local daemon."));
                }
                Ok(if alive { 0 } else { 1 })
            }
            DaemonCmd::Stop => {
                let stopped = stop_local_daemon()?;
                if stopped {
                    println!("{}", st.green("Stopped local quartz daemon."));
                } else {
                    println!("{}", st.dim("No managed local daemon found."));
                }
                Ok(0)
            }
        },

        Commands::Pull {
            model,
            quant,
            repo,
            revision,
            dir,
            no_loras,
            force,
        } => {
            let spec = resolve_pull_spec(
                &model,
                quant.as_deref(),
                repo.as_deref(),
                !no_loras,
            )?;
            let dest = dir.unwrap_or_else(|| cache_dir().join("models").join(format!("quartz-{}", spec.size)));
            let model_path = pull_hf_files(&spec, &dest, &revision, force)?;
            if g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "repo_id": spec.repo_id,
                        "model_path": model_path.display().to_string(),
                        "dir": dest.display().to_string(),
                        "files": spec.files,
                    }))?
                );
            } else {
                println!(
                    "\n{} Ready: {}",
                    st.bold_green("PULLED"),
                    st.bold_cyan(&model_path.display().to_string())
                );
                println!("Run server:\n  quartz serve --model {} --backend auto", model_path.display());
            }
            Ok(0)
        }

        Commands::Status => {
            let client = make_client(g)?;
            let health = client.health()?;
            let models = client.models().ok();
            if g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "url": client.base_url,
                        "health": health,
                        "models": models,
                    }))?
                );
            } else {
                println!(
                    "{} {}  model={}  backend={}  quant={}",
                    st.bold_green("OK"),
                    st.bold_cyan(&client.base_url),
                    health
                        .get("model_id")
                        .or_else(|| health.get("model"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("?"),
                    health.get("backend").and_then(|v| v.as_str()).unwrap_or("?"),
                    health.get("quant_mode").and_then(|v| v.as_str()).unwrap_or("?"),
                );
            }
            Ok(0)
        }

        Commands::Box {
            target,
            query,
            budget,
            zoom,
            tiled,
            no_cascade,
            out,
            crop,
            fps,
            max_frames,
            out_video,
        } => {
            let client = make_client(g)?;
            let modality = detect_modality(Some(&target));
            let cascade = !no_cascade;

            if modality == Modality::Video {
                let tmp = std::env::temp_dir().join(format!("qz_vid_{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&tmp);
                std::fs::create_dir_all(&tmp)?;
                let frames = extract_video_frames(Path::new(&target), &tmp, fps, max_frames)?;
                let mut results = Vec::new();
                for (i, fp) in frames.iter().enumerate() {
                    let (m, _) = build_media_payload(
                        fp.to_str(),
                        &MediaBuildOpts {
                            vision_budget: Some(budget.unwrap_or(140)),
                            ..Default::default()
                        },
                    )?;
                    let req = build_decision_request(
                        g,
                        json!([{"id": "target", "type": "box", "question": query}]),
                        m,
                        None,
                        Some(zoom),
                        Some(tiled),
                        Some(cascade),
                    );
                    let resp = client.decide(&req)?;
                    let fld = resp.pointer("/decisions/target").cloned().unwrap_or(json!({}));
                    if out_video.is_some() {
                        if let Some(arr) = fld.get("box").and_then(|v| v.as_array()) {
                            let nb = [
                                arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                                arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                                arr.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
                                arr.get(3).and_then(|v| v.as_f64()).unwrap_or(0.0),
                            ];
                            let p = fld.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            annotate_box_image(fp, fp, nb, p)?;
                        }
                    }
                    results.push(json!({"frame": i, "t_s": (i as f64) / fps, "target": fld}));
                }
                if let Some(ref ov) = out_video {
                    assemble_video_frames(&tmp, ov, fps)?;
                }
                let _ = std::fs::remove_dir_all(&tmp);
                if g.json {
                    println!("{}", serde_json::to_string_pretty(&results)?);
                } else {
                    println!("Processed {} frames ({} fps) for \"{query}\"", results.len(), fps);
                    if let Some(ov) = out_video {
                        println!("Annotated video written to {}", ov.display());
                    }
                }
                return Ok(0);
            }

            let (m, _) = build_media_payload(
                Some(&target),
                &MediaBuildOpts {
                    vision_budget: Some(budget.unwrap_or(560)),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(
                g,
                json!([{"id": "target", "type": "box", "question": query}]),
                m,
                None,
                Some(zoom || cascade),
                Some(tiled),
                Some(cascade),
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/target").cloned().unwrap_or(json!({}));
            if let Some(arr) = fld.get("box").and_then(|v| v.as_array()) {
                let nb = [
                    arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                    arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                    arr.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
                    arr.get(3).and_then(|v| v.as_f64()).unwrap_or(0.0),
                ];
                let p = fld.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if let Some(ref o) = out {
                    annotate_box_image(Path::new(&target), o, nb, p)?;
                }
                if let Some(ref c) = crop {
                    crop_box_image(Path::new(&target), c, nb)?;
                }
            }
            if g.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                let sz = get_image_size(Path::new(&target));
                for line in render_box_field(&fld, st, sz, &query) {
                    println!("{line}");
                }
                println!("  {}", render_meta_footer(&resp, st));
            }
            Ok(0)
        }

        Commands::Ocr {
            target,
            budget,
            region,
            prompt,
            json_schema,
            fps,
            max_frames,
            max_tokens,
            no_stream,
        } => {
            let client = make_client(g)?;
            let target_path = Path::new(&target);
            if !target_path.exists() {
                bail!("Input path does not exist: {target}");
            }
            let is_dir = target_path.is_dir();
            let modality = if is_dir {
                Modality::Video
            } else {
                detect_modality(Some(&target))
            };
            if !matches!(modality, Modality::Image | Modality::Video) {
                bail!("`qz ocr` expects an image, video, or directory of images (got {target})");
            }

            let media_payload = if is_dir {
                build_image_sequence_payload(
                    target_path,
                    fps,
                    max_frames as usize,
                    budget.unwrap_or(280),
                )?
            } else if modality == Modality::Video {
                build_media_payload(
                    Some(&target),
                    &MediaBuildOpts {
                        video_fps: Some(fps),
                        video_max_frames: Some(max_frames),
                        video_token_budget: Some(budget.unwrap_or(280)),
                        ..Default::default()
                    },
                )?
                .0
            } else if let Some(ref reg_query) = region {
                // Step 1: Ground the requested region with flagship box cascade, crop with 10% margin in pure Rust!
                let (full_m, _) = build_media_payload(
                    Some(&target),
                    &MediaBuildOpts {
                        vision_budget: Some(560),
                        ..Default::default()
                    },
                )?;
                let box_req = build_decision_request(
                    g,
                    json!([{"id": "target", "type": "box", "question": reg_query}]),
                    full_m,
                    None,
                    Some(true),
                    Some(false),
                    Some(true),
                );
                let box_resp = client.decide(&box_req)?;
                let arr = box_resp
                    .pointer("/decisions/target/box")
                    .and_then(|v| v.as_array())
                    .context("Box grounding returned no `box` coordinates")?;
                let nb = [
                    arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                    arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                    arr.get(2).and_then(|v| v.as_f64()).unwrap_or(1.0),
                    arr.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0),
                ];
                let crop_b64 = crop_box_image_padded_base64(target_path, nb, 0.10)?;
                json!({
                    "image_base64": crop_b64,
                    "vision_token_budget": budget.unwrap_or(560),
                })
            } else {
                build_media_payload(
                    Some(&target),
                    &MediaBuildOpts {
                        vision_budget: Some(budget.unwrap_or(560)),
                        ..Default::default()
                    },
                )?
                .0
            };

            let ctx_resp = client.create_context(&media_payload)?;
            let cid = ctx_resp
                .get("context_id")
                .and_then(|v| v.as_str())
                .context("Server did not return `context_id` from /v1/contexts")?
                .to_string();

            let default_prompt = if modality == Modality::Video {
                "Transcribe all readable text appearing in these video frames. Group lines by timestamp [t=X.Xs] and omit repeated identical frames. Output only the transcribed text."
            } else {
                "Transcribe all readable text in this image verbatim, preserving layout and line breaks. Output only the transcribed text."
            };
            let user_prompt = prompt.as_deref().unwrap_or(default_prompt);

            let res = run_chat_turn(
                &client,
                json!([{"role": "user", "content": user_prompt}]),
                Some(&cid),
                max_tokens,
                Some(0.0),
                None,
                json_schema.as_deref(),
                true,
                !no_stream,
                g.json,
            );
            let _ = client.delete_context(&cid);
            res?;
            Ok(0)
        }

        Commands::Decide {
            question,
            input,
            options,
            context,
            field_type,
            budget,
            escalate,
            max_rationale_tokens,
        } => {
            let client = make_client(g)?;
            let opts = parse_csv_options(&options);
            if opts.is_empty() {
                bail!("At least one option is required via -o/--options");
            }
            let (m, _) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    vision_budget: budget,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(
                g,
                json!([{"id": "decision", "type": field_type, "question": question, "options": opts}]),
                m,
                context.as_deref(),
                None,
                None,
                None,
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/decision").cloned().unwrap_or(json!({}));
            if g.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                for line in render_categorical_field(&fld, st, &question) {
                    println!("{line}");
                }
                println!("  {}", render_meta_footer(&resp, st));
            }
            if escalate && fld.get("abstain").and_then(|v| v.as_bool()).unwrap_or(false) {
                if let Some(cid) = resp.get("context_id").and_then(|v| v.as_str()) {
                    let er = client.escalate(&json!({
                        "context_id": cid,
                        "field_id": "decision",
                        "question": question,
                        "options": opts,
                        "max_tokens": max_rationale_tokens,
                    }))?;
                    if !g.json {
                        println!(
                            "\n{} {}",
                            st.bold_cyan("ESCALATED RATIONALE:"),
                            er.get("rationale").and_then(|v| v.as_str()).unwrap_or("")
                        );
                    }
                }
            }
            Ok(0)
        }

        Commands::Check {
            predicate,
            input,
            context,
            budget,
            quiet,
        } => {
            let client = make_client(g)?;
            let (m, _) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    vision_budget: budget,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(
                g,
                json!([{"id": "check", "type": "choice", "question": predicate, "options": ["yes", "no"]}]),
                m,
                context.as_deref(),
                None,
                None,
                None,
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/check").cloned().unwrap_or(json!({}));
            let abstain = fld
                .get("needs_escalation")
                .or_else(|| fld.get("abstain"))
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| fld.get("decision").and_then(|v| v.as_str()) == Some("abstain"));
            let choice = fld
                .get("best_option")
                .or_else(|| fld.get("decision"))
                .or_else(|| fld.get("choice"))
                .and_then(|v| v.as_str())
                .unwrap_or("no");
            if !quiet {
                if g.json {
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                } else {
                    for line in render_categorical_field(&fld, st, &predicate) {
                        println!("{line}");
                    }
                }
            }
            Ok(if abstain {
                2
            } else if choice.eq_ignore_ascii_case("yes") {
                0
            } else {
                1
            })
        }

        Commands::Filter {
            predicate,
            mut paths,
            lines,
            min_conf,
            budget,
            invert,
            show_conf,
        } => {
            let client = make_client(g)?;
            if paths.is_empty() {
                for line in std::io::stdin().lock().lines() {
                    let l = line?;
                    if !l.trim().is_empty() {
                        paths.push(l);
                    }
                }
            }
            for item in paths {
                let m = if lines {
                    json!({"text": item})
                } else {
                    build_media_payload(
                        Some(&item),
                        &MediaBuildOpts {
                            vision_budget: budget,
                            ..Default::default()
                        },
                    )?
                    .0
                };
                let req = build_decision_request(
                    g,
                    json!([{"id": "check", "type": "choice", "question": predicate, "options": ["yes", "no"]}]),
                    m,
                    None,
                    None,
                    None,
                    None,
                );
                let resp = client.decide(&req)?;
                let p_yes = resp
                    .pointer("/decisions/check/probs/yes")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let matched = (p_yes >= min_conf) ^ invert;
                if matched {
                    if show_conf {
                        println!("{p_yes:.3}\t{item}");
                    } else {
                        println!("{item}");
                    }
                }
            }
            Ok(0)
        }

        Commands::Score {
            rubric,
            input,
            scale,
            context,
            budget,
        } => {
            let client = make_client(g)?;
            let levels = parse_csv_options(&[scale]);
            let (m, _) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    vision_budget: budget,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(
                g,
                json!([{"id": "score", "type": "score", "question": rubric, "options": levels}]),
                m,
                context.as_deref(),
                None,
                None,
                None,
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/score").cloned().unwrap_or(json!({}));
            if g.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                for line in render_score_field(&fld, st, &rubric) {
                    println!("{line}");
                }
                println!("  {}", render_meta_footer(&resp, st));
            }
            Ok(0)
        }

        Commands::Tag {
            question,
            input,
            labels,
            threshold,
            context,
            budget,
        } => {
            let client = make_client(g)?;
            let lbls = parse_csv_options(&labels);
            let (m, _) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    vision_budget: budget,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(
                g,
                json!([{"id": "tags", "type": "multi_choice", "question": question, "options": lbls}]),
                m,
                context.as_deref(),
                None,
                None,
                None,
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/tags").cloned().unwrap_or(json!({}));
            if g.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                for line in render_multi_choice_field(&fld, st, threshold, &question) {
                    println!("{line}");
                }
                println!("  {}", render_meta_footer(&resp, st));
            }
            Ok(0)
        }

        Commands::Span {
            query,
            input,
            context,
            span_type,
            clip,
            fps,
            max_frames,
        } => {
            let client = make_client(g)?;
            let (m, modality) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    video_fps: fps,
                    video_max_frames: max_frames,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let ftype = span_type.unwrap_or_else(|| {
                if matches!(modality, Modality::Audio | Modality::Video) {
                    "time_span".to_string()
                } else {
                    "text_span".to_string()
                }
            });
            let req = build_decision_request(
                g,
                json!([{"id": "span", "type": ftype, "question": query}]),
                m,
                context.as_deref(),
                None,
                None,
                None,
            );
            let resp = client.decide(&req)?;
            let fld = resp.pointer("/decisions/span").cloned().unwrap_or(json!({}));
            if let (Some(dst), Some(src)) = (clip, input.as_deref()) {
                if ftype == "time_span" {
                    let s = fld
                        .get("start_sec")
                        .or_else(|| fld.get("start_s"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let e = fld
                        .get("end_sec")
                        .or_else(|| fld.get("end_s"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    export_time_clip(Path::new(src), &dst, s, e)?;
                }
            }
            if g.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                let lines = if ftype == "time_span" {
                    render_time_span_field(&fld, st, &query)
                } else {
                    render_text_span_field(&fld, st, &query)
                };
                for line in lines {
                    println!("{line}");
                }
                println!("  {}", render_meta_footer(&resp, st));
            }
            Ok(0)
        }

        Commands::Analyze {
            input,
            schema,
            context,
            budget,
        } => {
            let client = make_client(g)?;
            let raw = std::fs::read_to_string(&schema)
                .with_context(|| format!("Failed reading schema {}", schema.display()))?;
            let schema_val: Value = serde_json::from_str(&raw)?;
            let (m, _) = build_media_payload(
                input.as_deref(),
                &MediaBuildOpts {
                    vision_budget: budget,
                    allow_stdin: context.is_none(),
                    ..Default::default()
                },
            )?;
            let req = build_decision_request(g, schema_val, m, context.as_deref(), None, None, None);
            let resp = client.decide(&req)?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
            Ok(0)
        }

        Commands::Ctx { cmd } => {
            let client = make_client(g)?;
            match cmd {
                CtxCmd::Mount {
                    path,
                    name,
                    budget,
                    fps,
                    max_frames,
                    max_files,
                    ext,
                } => {
                    let ext_filter = ext.map(|e| parse_csv_options(&[e]));
                    let (m, _) = build_media_payload(
                        Some(&path),
                        &MediaBuildOpts {
                            vision_budget: budget,
                            video_fps: fps,
                            video_max_frames: max_frames,
                            video_token_budget: budget,
                            allow_stdin: true,
                            max_files,
                            ext_filter,
                        },
                    )?;
                    let resp = client.create_context(&m)?;
                    if let (Some(alias), Some(cid)) = (name, resp.get("context_id").and_then(|v| v.as_str())) {
                        save_alias(&alias, cid)?;
                    }
                    if g.json {
                        println!("{}", serde_json::to_string_pretty(&resp)?);
                    } else {
                        println!("{}", render_context_response(&resp, st, "MOUNTED"));
                    }
                    Ok(0)
                }
                CtxCmd::Append {
                    context_id,
                    path,
                    budget,
                } => {
                    let cid = resolve_context_alias(&context_id);
                    let (m, _) = build_media_payload(
                        Some(&path),
                        &MediaBuildOpts {
                            vision_budget: budget,
                            allow_stdin: true,
                            ..Default::default()
                        },
                    )?;
                    let resp = client.append_context(&cid, &m)?;
                    if g.json {
                        println!("{}", serde_json::to_string_pretty(&resp)?);
                    } else {
                        println!("{}", render_context_response(&resp, st, "APPENDED"));
                    }
                    Ok(0)
                }
                CtxCmd::Rm { context_id } => {
                    let cid = resolve_context_alias(&context_id);
                    let resp = client.delete_context(&cid)?;
                    if g.json {
                        println!("{}", serde_json::to_string_pretty(&resp)?);
                    } else {
                        println!("{} Removed {cid}", st.green("✓"));
                    }
                    Ok(0)
                }
            }
        }

        Commands::Ask {
            ask_args,
            context,
            chat,
            max_tokens,
            temperature,
            no_stream,
        } => {
            let client = make_client(g)?;
            let (src, question) = if ask_args.len() == 1 {
                (None, ask_args[0].clone())
            } else {
                (Some(ask_args[0].as_str()), ask_args[1..].join(" "))
            };
            let mut cid_owned = context.as_deref().map(resolve_context_alias);
            if let Some(s) = src {
                let (m, _) = build_media_payload(Some(s), &MediaBuildOpts { allow_stdin: true, ..Default::default() })?;
                let r = client.create_context(&m)?;
                cid_owned = r.get("context_id").and_then(|v| v.as_str()).map(|s| s.to_string());
            }
            if !chat {
                let req = build_decision_request(
                    g,
                    json!([{"id": "span", "type": "text_span", "question": question}]),
                    json!({}),
                    cid_owned.as_deref(),
                    None,
                    None,
                    None,
                );
                if let Ok(resp) = client.decide(&req) {
                    let fld = resp.pointer("/decisions/span").cloned().unwrap_or(json!({}));
                    let present = fld.get("present_prob").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let txt = fld.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    if present >= 0.70 && !txt.trim().is_empty() {
                        if g.json {
                            println!("{}", serde_json::to_string_pretty(&resp)?);
                        } else {
                            for line in render_text_span_field(&fld, st, &question) {
                                println!("{line}");
                            }
                            println!("  {}", render_meta_footer(&resp, st));
                        }
                        return Ok(0);
                    }
                }
            }
            run_chat_turn(
                &client,
                json!([{"role": "user", "content": question}]),
                cid_owned.as_deref(),
                max_tokens,
                temperature,
                None,
                None,
                true,
                !no_stream,
                g.json,
            )?;
            Ok(0)
        }

        Commands::Chat {
            prompt,
            context,
            system,
            max_tokens,
            temperature,
            reasoning_effort,
            json_schema,
            no_mtp,
            no_stream,
        } => {
            let client = make_client(g)?;
            let mut msgs = Vec::new();
            if let Some(sys) = system {
                msgs.push(json!({"role": "system", "content": sys}));
            }
            msgs.push(json!({"role": "user", "content": prompt}));
            run_chat_turn(
                &client,
                Value::Array(msgs),
                context.as_deref(),
                max_tokens,
                temperature,
                reasoning_effort.as_deref(),
                json_schema.as_deref(),
                !no_mtp,
                !no_stream,
                g.json,
            )?;
            Ok(0)
        }

        Commands::Repl {
            file,
            context,
            max_tokens,
            temperature,
        } => {
            let client = make_client(g)?;
            let mut ctx_id = context.as_deref().map(resolve_context_alias);
            if let Some(ref f) = file {
                let (m, _) = build_media_payload(Some(f), &MediaBuildOpts::default())?;
                let r = client.create_context(&m)?;
                ctx_id = r.get("context_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                println!("{}", render_context_response(&r, st, "MOUNTED"));
            }
            let mut history: Vec<Value> = Vec::new();
            let stdin = std::io::stdin();
            let mut stdout = std::io::stdout();
            println!("Quartz Split-Brain REPL — type text for System-2 chat, or /help for System-1 commands.");
            loop {
                let tag = ctx_id.as_deref().unwrap_or("no-ctx");
                write!(stdout, "{} ", st.bold_cyan(&format!("qz[{tag}]>")))?;
                stdout.flush()?;
                let mut line = String::new();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/quit" || trimmed == "/exit" || trimmed == "/q" {
                    break;
                }
                if trimmed == "/help" || trimmed == "/?" {
                    println!("Commands: /ctx mount <path> | /ctx rm | /check <pred> | /clear | /quit");
                    continue;
                }
                if trimmed == "/clear" {
                    history.clear();
                    println!("History cleared.");
                    continue;
                }
                if let Some(rest) = trimmed.strip_prefix("/ctx mount ") {
                    let (m, _) = build_media_payload(Some(rest.trim()), &MediaBuildOpts::default())?;
                    let r = client.create_context(&m)?;
                    ctx_id = r.get("context_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                    println!("{}", render_context_response(&r, st, "MOUNTED"));
                    continue;
                }
                if trimmed == "/ctx rm" {
                    if let Some(cid) = ctx_id.take() {
                        let _ = client.delete_context(&cid);
                        println!("Removed {cid}");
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
                    let resp = client.decide(&req)?;
                    let fld = resp.pointer("/decisions/check").cloned().unwrap_or(json!({}));
                    for l in render_categorical_field(&fld, st, pred.trim()) {
                        println!("{l}");
                    }
                    continue;
                }
                history.push(json!({"role": "user", "content": trimmed}));
                match run_chat_turn(
                    &client,
                    Value::Array(history.clone()),
                    ctx_id.as_deref(),
                    max_tokens,
                    temperature,
                    None,
                    None,
                    true,
                    true,
                    false,
                ) {
                    Ok(reply) => {
                        if !reply.is_empty() {
                            history.push(json!({"role": "assistant", "content": reply}));
                        }
                    }
                    Err(e) => {
                        history.pop();
                        eprintln!("{} {e}", st.red("Error:"));
                    }
                }
            }
            Ok(0)
        }

        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            generate(shell, &mut cmd, "qz", &mut std::io::stdout());
            Ok(0)
        }
    }
}

fn main() {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => std::process::exit(code),
        Err(err) => {
            eprintln!("qz error: {err:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use client::parse_simple_toml;
    use media::box_norm_to_pixels;
    use render::{fmt_ms, fmt_timestamp, prob_bar};

    #[test]
    fn test_parse_csv_options() {
        let opts = parse_csv_options(&["yes, no".to_string(), "maybe, ".to_string()]);
        assert_eq!(opts, vec!["yes", "no", "maybe"]);
    }

    #[test]
    fn test_detect_modality() {
        assert_eq!(detect_modality(Some("photo.PNG")), Modality::Image);
        assert_eq!(detect_modality(Some("clip.wav")), Modality::Audio);
        assert_eq!(detect_modality(Some("dashcam.mp4")), Modality::Video);
        assert_eq!(detect_modality(Some("notes.txt")), Modality::Text);
        assert_eq!(detect_modality(Some("-")), Modality::Text);
        assert_eq!(detect_modality(None), Modality::None);
    }

    #[test]
    fn test_parse_simple_toml() {
        let cfg = parse_simple_toml(
            "# comment\nurl = \"https://qz.example.com:8080\"\napi_key_file = \"/run/secrets/qz\"\n",
        );
        assert_eq!(cfg.url.as_deref(), Some("https://qz.example.com:8080"));
        assert_eq!(cfg.api_key_file.as_deref(), Some("/run/secrets/qz"));
    }

    #[test]
    fn test_box_norm_to_pixels_and_render_helpers() {
        assert_eq!(box_norm_to_pixels([0.1, 0.2, 0.5, 0.8], 1000, 500), (100, 100, 500, 400));
        assert_eq!(prob_bar(0.5, 10), "█████░░░░░");
        assert_eq!(fmt_ms(Some(42.34)), "42.3ms");
        assert_eq!(fmt_ms(Some(1520.0)), "1.52s");
        assert_eq!(fmt_timestamp(65.4), "01:05.4");
    }

    #[test]
    fn test_resolve_pull_spec() {
        let s4 = resolve_pull_spec("4b", None, None, true).unwrap();
        assert_eq!(s4.repo_id, "jacobi/quartz-4b");
        assert_eq!(s4.quant, "nvfp4");
        assert_eq!(s4.files.len(), 5);
        assert!(s4.files.contains(&"loras/box_specialist.lora.safetensors".to_string()));

        let s4_i8 = resolve_pull_spec("4b-int8", None, None, false).unwrap();
        assert_eq!(s4_i8.files, vec!["quartz-4b-v8-int8.safetensors", "quartz-4b-v8-int8.lm_head.qshard"]);

        let s2 = resolve_pull_spec("2b-q4_0", None, None, true).unwrap();
        assert_eq!(s2.repo_id, "jacobi/quartz-2b");
        assert_eq!(s2.files, vec!["quartz-2b-v8-q4_0.safetensors", "quartz-2b-v8-q4_0.lm_head.qshard"]);
    }

    #[test]
    fn test_generate_shell_completions() {
        for sh in [Shell::Bash, Shell::Zsh, Shell::Fish] {
            let mut buf = Vec::new();
            let mut cmd = Cli::command();
            generate(sh, &mut cmd, "qz", &mut buf);
            let out = String::from_utf8(buf).unwrap();
            assert!(out.contains("qz"), "completion output for {sh:?} missing binary name");
            assert!(out.contains("ocr"), "completion output for {sh:?} missing subcommand");
        }
    }
}
