use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as AxumPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use clap::{CommandFactory, Parser, Subcommand};
use clap_complete::{Shell, generate};
use futures_util::stream;
use half::f16;
use quartz_format::MappedModel;
use quartz_kernels::{
    select_backend,
    sparse_attn::{
        apply_lazy_prope_25_vec_inplace, block_sparse_attn_single_head_hd512, score_compressed_blocks_gqa,
    },
};
use quartz_kv::{ColdSlabInt8, SlabLruCache};
use quartz_rt::{
    ChatCompletionRequest, ContextCreateResponse, DecisionRequest, DecisionResponse, EscalateRequest,
    EscalateResponse, MediaPayload, QuartzEngine,
};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Parser, Debug)]
#[command(
    name = "quartz",
    version,
    about = "Unified Dual-Head Multimodal Long-Context Engine (System 1 Decisions + System 2 Chat/MTP)"
)]
struct Cli {
    #[arg(long, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Generate shell tab-completion scripts (bash, zsh, fish, elvish, powershell)
    Completions {
        /// Target shell
        shell: Shell,
    },
    /// Run a single System-1 calibrated decision request (never faults lm_head!).
    Decide {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Benchmark System-1 decision latency on a real `.gdmodel`/`.qmodel` artifact (cold & warm).
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 3)]
        iters: usize,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Run Pillar-4 pure-Rust Quartz micro-benchmarks (1M-tok compressed block scan, head_dim=512
    /// sparse attention with lazy 25% p-RoPE, NOSA LRU cache locality, and INT8 slab compression).
    BenchKernels {
        #[arg(long, default_value_t = 16)]
        top_k: usize,
    },
    /// Run System-2 Chat Completion (with optional MTP speculative decoding & lossless verification).
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = true)]
        use_mtp: bool,
        #[arg(long, default_value_t = false)]
        compare_lossless: bool,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional zero-drift LoRA sidecar (`name=path.safetensors`, repeatable).
        #[arg(long = "lora")]
        loras: Vec<String>,
    },
    /// Benchmark Continuous Batching (`B = 1, 2, 4, 8`) on Blackwell NVFP4 / INT8 / Q4_0 with exact B=1 parity check.
    BenchBatch {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value = "1,2,4,8")]
        batch_sizes: String,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Start the unified Axum HTTP+SSE server with preemptive System-1 decision scheduling.
    Serve {
        #[arg(long)]
        model: PathBuf,
        /// Listen address (`127.0.0.1:8080` default; use `0.0.0.0:8080` only on trusted networks or behind TLS+auth).
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional zero-drift hot-swappable LoRA sidecars (`name=path.safetensors`, repeatable).
        #[arg(long = "lora")]
        loras: Vec<String>,
        /// Optional directory of `*.lora.safetensors` sidecars to auto-load (defaults to `<model_dir>/loras` when present on 4B models).
        #[arg(long)]
        lora_dir: Option<PathBuf>,
        /// Disable automatic loading of `<model_dir>/loras/*.lora.safetensors`.
        #[arg(long, default_value_t = false)]
        no_auto_loras: bool,
        /// Allow HTTP requests to reference local server filesystem paths (`image_path`, `audio_path`, `video_path`).
        /// Disabled by default to prevent arbitrary local file reads on exposed servers (also controlled by `QUARTZ_ALLOW_LOCAL_PATHS=1`).
        #[arg(long, default_value_t = false)]
        allow_local_paths: bool,
        /// Optional path to a file containing the Bearer API key required on `/v1/*` routes (alternative to `QUARTZ_API_KEY` env var).
        #[arg(long)]
        api_key_file: Option<PathBuf>,
        /// Optional server-side Tier-3 escalation endpoint URL (alternative to `QUARTZ_TIER3_URL`).
        #[arg(long)]
        tier3_url: Option<String>,
        /// Optional server-side Tier-3 model name (alternative to `QUARTZ_TIER3_MODEL`).
        #[arg(long)]
        tier3_model: Option<String>,
        /// Allow untrusted HTTP clients to specify arbitrary `cascade_tier3_url` endpoints (disabled by default to prevent SSRF).
        #[arg(long, default_value_t = false)]
        allow_client_tier3_url: bool,
    },
}

enum EngineJob {
    CreateContext(MediaPayload, oneshot::Sender<Result<ContextCreateResponse, String>>),
    AppendContext(String, MediaPayload, oneshot::Sender<Result<ContextCreateResponse, String>>),
    DeleteContext(String, oneshot::Sender<bool>),
    Decide(DecisionRequest, oneshot::Sender<Result<DecisionResponse, String>>),
    Chat(ChatCompletionRequest, oneshot::Sender<Result<quartz_rt::ChatCompletionResult, String>>),
    ChatBatch(Vec<String>, usize, oneshot::Sender<Result<quartz_rt::ChatBatchResult, String>>),
    Escalate(EscalateRequest, oneshot::Sender<Result<EscalateResponse, String>>),
}

#[derive(Clone)]
struct ServerState {
    /// High-priority queue for System-1 `/v1/decide` (preempts System-2 decode between ticks!).
    hp_tx: mpsc::Sender<EngineJob>,
    /// Normal-priority queue for `/v1/contexts`, `/v1/chat/completions`, and `/v1/escalate`.
    lp_tx: mpsc::Sender<EngineJob>,
    model_id: String,
    backend_name: String,
    quant_mode: String,
    num_layers: usize,
    hidden_size: usize,
    mtp_steps: usize,
    allow_local_paths: bool,
    api_key: Option<Arc<String>>,
    tier3_url: Option<String>,
    tier3_model: Option<String>,
    allow_client_tier3_url: bool,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn validate_media_paths(allow_local_paths: bool, media: &MediaPayload) -> Result<(), (StatusCode, Json<Value>)> {
    if allow_local_paths {
        return Ok(());
    }
    if media.image_path.is_some() || media.audio_path.is_some() || media.video_path.is_some() {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "Local filesystem media paths (`image_path`, `audio_path`, `video_path`) are disabled by default. Send base64 media payloads over HTTP, or start `quartz serve` with `--allow-local-paths` on trusted local hosts."
            })),
        ));
    }
    Ok(())
}

fn enforce_tier3_policy(
    server_url: Option<&str>,
    server_model: Option<&str>,
    allow_client_url: bool,
    req: &mut DecisionRequest,
) -> Result<(), (StatusCode, Json<Value>)> {
    if let Some(ref client_url) = req.cascade_tier3_url {
        let trimmed = client_url.trim();
        if !trimmed.is_empty() && !allow_client_url {
            let allowed = server_url.map(|u| u.trim() == trimmed).unwrap_or(false);
            if !allowed {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "error": "Client-supplied `cascade_tier3_url` is disabled by default to prevent SSRF. Configure `--tier3-url` / `QUARTZ_TIER3_URL` on the server (or pass `--allow-client-tier3-url` on trusted networks)."
                    })),
                ));
            }
        }
    } else if let Some(u) = server_url {
        req.cascade_tier3_url = Some(u.to_string());
    }
    if req.cascade_tier3_model.is_none() {
        if let Some(m) = server_model {
            req.cascade_tier3_model = Some(m.to_string());
        }
    }
    Ok(())
}

async fn bearer_auth_middleware(
    State(st): State<ServerState>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref expected) = st.api_key {
        let provided = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "));
        match provided {
            Some(tok) if constant_time_eq(tok.as_bytes(), expected.as_bytes()) => {}
            _ => {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(json!({"error": "Missing or invalid Bearer API key"})),
                )
                    .into_response();
            }
        }
    }
    next.run(req).await
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => tracing::info!("Received SIGINT, draining quartz server..."),
        _ = terminate => tracing::info!("Received SIGTERM, draining quartz server..."),
    }
}

/// Preemptive scheduler loop: ALWAYS drains high-priority System-1 `/v1/decide` jobs before
/// dispatching any lower-priority System-2 chat/ingest job, keeping System-1 p99 flat under load!
/// Supports low-latency micro-batching (`B = 1..=8`, 2.5 ms adaptive coalesce window, `QUARTZ_NO_S1_BATCH=1` kill-switch)
/// for concurrent pure-text System-1 `/v1/decide` requests.
fn preemptive_worker(
    engine: Arc<QuartzEngine>,
    mut hp_rx: mpsc::Receiver<EngineJob>,
    mut lp_rx: mpsc::Receiver<EngineJob>,
) {
    let no_s1_batch = std::env::var("QUARTZ_NO_S1_BATCH").ok().as_deref() == Some("1");
    let max_s1_batch: usize = std::env::var("QUARTZ_S1_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, 8);
    let fixed_win_us: Option<u64> = std::env::var("QUARTZ_S1_BATCH_WINDOW_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("worker runtime");
    rt.block_on(async move {
        let mut pending_hp: std::collections::VecDeque<EngineJob> = std::collections::VecDeque::new();
        let mut consec_single: u32 = 0;

        loop {
            let job = if let Some(j) = pending_hp.pop_front() {
                j
            } else if let Ok(hp_job) = hp_rx.try_recv() {
                hp_job
            } else {
                tokio::select! {
                    biased;
                    Some(j) = hp_rx.recv() => j,
                    Some(j) = lp_rx.recv() => j,
                    else => break,
                }
            };

            match job {
                EngineJob::Decide(req, tx) => {
                    if !no_s1_batch && max_s1_batch > 1 && QuartzEngine::is_s1_text_batchable(&req) {
                        let mut batch_reqs = Vec::with_capacity(max_s1_batch);
                        let mut batch_txs = Vec::with_capacity(max_s1_batch);
                        let mut est_chars = req.media.text.as_deref().map_or(0, str::len);
                        batch_reqs.push(req);
                        batch_txs.push(tx);

                        // 1. Immediately drain any already-queued batchable text Decide requests (0 us wait).
                        while batch_reqs.len() < max_s1_batch && est_chars < 32_000 {
                            match hp_rx.try_recv() {
                                Ok(EngineJob::Decide(r2, tx2))
                                    if QuartzEngine::is_s1_text_batchable(&r2)
                                        && est_chars + r2.media.text.as_deref().map_or(0, str::len) <= 32_000 =>
                                {
                                    est_chars += r2.media.text.as_deref().map_or(0, str::len);
                                    batch_reqs.push(r2);
                                    batch_txs.push(tx2);
                                }
                                Ok(other) => {
                                    pending_hp.push_back(other);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }

                        // 2. Short coalesce window (3.5 ms when concurrent, 0 ms during serial C=1 traffic).
                        let win_us = fixed_win_us.unwrap_or(if consec_single >= 3 { 0 } else { 3500 });
                        if win_us > 0 && batch_reqs.len() < max_s1_batch && pending_hp.is_empty() && est_chars < 32_000 {
                            let deadline = tokio::time::Instant::now() + std::time::Duration::from_micros(win_us);
                            while batch_reqs.len() < max_s1_batch && est_chars < 32_000 {
                                match tokio::time::timeout_at(deadline, hp_rx.recv()).await {
                                    Ok(Some(EngineJob::Decide(r2, tx2)))
                                        if QuartzEngine::is_s1_text_batchable(&r2)
                                            && est_chars + r2.media.text.as_deref().map_or(0, str::len) <= 32_000 =>
                                    {
                                        est_chars += r2.media.text.as_deref().map_or(0, str::len);
                                        batch_reqs.push(r2);
                                        batch_txs.push(tx2);
                                    }
                                    Ok(Some(other)) => {
                                        pending_hp.push_back(other);
                                        break;
                                    }
                                    _ => break,
                                }
                            }
                        }

                        if std::env::var_os("QUARTZ_DEBUG_S1_BATCH").is_some() {
                            eprintln!("[S1_BATCH] b={} est_chars={} consec_single={}", batch_reqs.len(), est_chars, consec_single);
                        }

                        if batch_reqs.len() > 1 {
                            consec_single = 0;
                            let results = engine.decide_batch(&batch_reqs);
                            for (tx_i, res) in batch_txs.into_iter().zip(results) {
                                let _ = tx_i.send(res.map_err(|e| e.to_string()));
                            }
                        } else {
                            consec_single = consec_single.saturating_add(1);
                            let res = engine.decide(&batch_reqs[0]).map_err(|e| e.to_string());
                            if let Some(tx0) = batch_txs.pop() {
                                let _ = tx0.send(res);
                            }
                        }
                    } else {
                        let res = engine.decide(&req).map_err(|e| e.to_string());
                        let _ = tx.send(res);
                    }
                }
                EngineJob::CreateContext(media, tx) => {
                    let res = engine.create_context(&media).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                }
                EngineJob::AppendContext(cid, media, tx) => {
                    let res = engine.append_context(&cid, &media).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                }
                EngineJob::DeleteContext(cid, tx) => {
                    let _ = tx.send(engine.delete_context(&cid));
                }
                EngineJob::Chat(req, tx) => {
                    let res = engine.chat_complete(&req).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                }
                EngineJob::ChatBatch(prompts, max_tokens, tx) => {
                    let res = engine.chat_complete_batch(&prompts, max_tokens).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                }
                EngineJob::Escalate(req, tx) => {
                    let res = engine.escalate(&req).map_err(|e| e.to_string());
                    let _ = tx.send(res);
                }
            }
        }
    });
}

async fn health(State(st): State<ServerState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "quartz",
        "model": st.model_id,
        "backend": st.backend_name,
        "quant_mode": st.quant_mode,
        "num_layers": st.num_layers,
        "hidden_size": st.hidden_size,
        "mtp_steps": st.mtp_steps,
        "endpoints": [
            "/health",
            "/v1/models",
            "/v1/contexts",
            "/v1/contexts/{id}/append",
            "/v1/decide",
            "/v1/decisions",
            "/v1/chat/completions",
            "/v1/escalate"
        ]
    }))
}

async fn list_models(State(st): State<ServerState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "owned_by": "quartz",
            "capabilities": {
                "dual_head": true,
                "sparse_prope_global": true,
                "looped_core_max_t": 3,
                "mtp_speculative_steps": st.mtp_steps,
                "persistent_contexts": true,
                "preemptive_decide": true,
                "modalities": ["text", "image", "audio", "video"],
                "question_types": ["predicate", "noul", "choice", "score", "multi_choice", "time_span", "box", "text_span"]
            }
        }]
    }))
}

async fn create_context_handler(
    State(st): State<ServerState>,
    Json(media): Json<MediaPayload>,
) -> Result<Json<ContextCreateResponse>, (StatusCode, Json<Value>)> {
    validate_media_paths(st.allow_local_paths, &media)?;
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::CreateContext(media, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(Ok(r)) => Ok(Json(r)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

async fn delete_context_handler(
    State(st): State<ServerState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::DeleteContext(id.clone(), tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(deleted) => Ok(Json(json!({"context_id": id, "deleted": deleted}))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

async fn append_context_handler(
    State(st): State<ServerState>,
    AxumPath(id): AxumPath<String>,
    Json(media): Json<MediaPayload>,
) -> Result<Json<ContextCreateResponse>, (StatusCode, Json<Value>)> {
    validate_media_paths(st.allow_local_paths, &media)?;
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::AppendContext(id, media, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(Ok(r)) => Ok(Json(r)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

async fn decide_handler(
    State(st): State<ServerState>,
    Json(mut req): Json<DecisionRequest>,
) -> Result<Json<DecisionResponse>, (StatusCode, Json<Value>)> {
    validate_media_paths(st.allow_local_paths, &req.media)?;
    enforce_tier3_policy(
        st.tier3_url.as_deref(),
        st.tier3_model.as_deref(),
        st.allow_client_tier3_url,
        &mut req,
    )?;
    if req.request_id.is_empty() {
        req.request_id = format!("qdec_{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    }
    let (tx, rx) = oneshot::channel();
    st.hp_tx
        .send(EngineJob::Decide(req, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(Ok(r)) => Ok(Json(r)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

/// OpenAI / LiteLLM Decisions API (`POST /v1/decisions`) drop-in compatibility wrapper
/// feeding directly into the high-priority preemptive System-1 queue.
async fn openai_decisions_handler(
    State(st): State<ServerState>,
    Json(payload): Json<Value>,
) -> Result<Json<DecisionResponse>, (StatusCode, Json<Value>)> {
    let text = payload
        .get("input")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let context_id = payload
        .get("context_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let max_loops = payload
        .get("max_loops")
        .and_then(|v| v.as_u64())
        .unwrap_or(1) as usize;
    let questions = payload
        .get("questions")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "Missing `questions` array"})),
            )
        })?;

    let mut schema = Vec::with_capacity(questions.len());
    for q in questions {
        let id = q.get("name").and_then(|v| v.as_str()).unwrap_or("field").to_string();
        let qtype = q.get("type").and_then(|v| v.as_str()).unwrap_or("choice");
        let field_type = match qtype {
            "predicate" => "noul",
            other => other,
        }
        .to_string();
        let question = q
            .get("instructions")
            .or_else(|| q.get("question"))
            .and_then(|v| v.as_str())
            .unwrap_or(&id)
            .to_string();
        let options: Vec<String> = if qtype == "predicate" {
            vec!["no".to_string(), "yes".to_string()]
        } else if let Some(arr) = q.get("choices").or_else(|| q.get("levels")).and_then(|v| v.as_array()) {
            arr.iter()
                .map(|x| x.as_str().map(|s| s.to_string()).unwrap_or_else(|| x.to_string()))
                .collect()
        } else {
            Vec::new()
        };
        schema.push(quartz_rt::SchemaFieldRequest {
            id,
            field_type,
            question,
            options,
            modality: None,
        });
    }

    let req = DecisionRequest {
        request_id: format!("odec_{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed)),
        context_id,
        media: MediaPayload {
            text,
            ..Default::default()
        },
        schema,
        abstain_threshold: payload
            .get("abstain_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.40) as f32,
        max_loops,
        top_k_blocks: None,
        readout: payload.get("readout").and_then(|v| v.as_str()).map(|s| s.to_string()),
        logit_temperature: payload.get("logit_temperature").and_then(|v| v.as_f64()).map(|v| v as f32),
        decision_temperature: payload
            .get("decision_temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        box_zoom: payload.get("box_zoom").and_then(|v| v.as_bool()),
        box_tiled: payload.get("box_tiled").and_then(|v| v.as_bool()),
        box_cascade: payload.get("box_cascade").and_then(|v| v.as_bool()),
        cascade_conf_threshold: payload
            .get("cascade_conf_threshold")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        cascade_max_tokens: payload
            .get("cascade_max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        cascade_reasoning_effort: payload
            .get("cascade_reasoning_effort")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        cascade_tools: payload.get("cascade_tools").and_then(|v| v.as_bool()),
        cascade_tier3_url: payload
            .get("cascade_tier3_url")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        cascade_tier3_model: payload
            .get("cascade_tier3_model")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        cascade_tier3_api_key: payload
            .get("cascade_tier3_api_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        cascade_tier3_threshold: payload
            .get("cascade_tier3_threshold")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
    };
    decide_handler(State(st), Json(req)).await
}

#[derive(Debug, serde::Deserialize)]
struct ChatBatchRequest {
    prompts: Vec<String>,
    #[serde(default = "default_batch_max_tokens")]
    max_tokens: usize,
}
fn default_batch_max_tokens() -> usize {
    64
}

async fn chat_completions_batch_handler(
    State(st): State<ServerState>,
    Json(req): Json<ChatBatchRequest>,
) -> Result<Json<quartz_rt::ChatBatchResult>, (StatusCode, Json<Value>)> {
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::ChatBatch(req.prompts, req.max_tokens, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(Ok(r)) => Ok(Json(r)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

async fn chat_completions_handler(
    State(st): State<ServerState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, (StatusCode, Json<Value>)> {
    use axum::response::IntoResponse;
    let is_stream = req.stream;
    let model_id = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::Chat(req, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    let res = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => return Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    };

    let cid = format!("chatcmpl-quartz-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    if is_stream {
        let chunk = json!({
            "id": cid,
            "object": "chat.completion.chunk",
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": res.text},
                "finish_reason": "stop"
            }],
            "quartz": {
                "verify_steps": res.verify_steps,
                "mtp_draft_accepted": res.mtp_draft_accepted,
                "lru_hit_rate": res.lru_hit_rate,
                "latency_ms": res.latency_ms
            }
        });
        let events = vec![
            Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
        ];
        Ok(Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        Ok(Json(json!({
            "id": cid,
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": res.text},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens
            },
            "quartz": {
                "verify_steps": res.verify_steps,
                "mtp_draft_accepted": res.mtp_draft_accepted,
                "lru_hit_rate": res.lru_hit_rate,
                "latency_ms": res.latency_ms
            }
        }))
        .into_response())
    }
}

async fn escalate_handler(
    State(st): State<ServerState>,
    Json(req): Json<EscalateRequest>,
) -> Result<Json<EscalateResponse>, (StatusCode, Json<Value>)> {
    let (tx, rx) = oneshot::channel();
    st.lp_tx
        .send(EngineJob::Escalate(req, tx))
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Queue closed"}))))?;
    match rx.await {
        Ok(Ok(r)) => Ok(Json(r)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": e})))),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "Worker dropped"})))),
    }
}

/// Pillar-4 Micro-Benchmark Suite: measures real AVX-512/AVX2 hardware speed on:
///   1. Hot-Tier FP16 compressed p-RoPE block scoring from 32K -> 1M tokens (512 -> 15,625 blocks!)
///   2. Custom `head_dim = 512` top-k block-sparse attention with fused lazy 25% p-RoPE vs dense
///   3. Cold-Tier INT8 slab quantization compression ratio & max error
///   4. NOSA LRU decode cache hit rate across 128 consecutive decode steps
fn run_kernel_benchmarks(top_k: usize) -> Value {
    let n_heads = 8usize;
    let kv_heads = 2usize;
    let head_dim = 512usize;
    let content_dim = 384usize;
    let block_size = 64usize;

    // 1. Hot-tier 384-dim FP16 compressed block scan scaling (32K -> 1M tokens!)
    let mut scan_scaling = Vec::new();
    let q_unrot: Vec<f32> = (0..n_heads * content_dim)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
        .collect();

    for &ctx_tokens in &[32_768usize, 131_072, 262_144, 524_288, 1_048_576] {
        let n_blocks = ctx_tokens / block_size;
        let k_cmp_f16: Vec<u16> = (0..n_blocks * kv_heads * content_dim)
            .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.04).to_bits())
            .collect();
        // Warmup
        let _ = score_compressed_blocks_gqa(
            &q_unrot, &k_cmp_f16, n_heads, kv_heads, content_dim, n_blocks, 1.1547, top_k, 2,
        );
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = score_compressed_blocks_gqa(
                &q_unrot, &k_cmp_f16, n_heads, kv_heads, content_dim, n_blocks, 1.1547, top_k, 2,
            );
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        // Hot index memory for all 4 unique global layers (keys FP16)
        let hot_k_mb_4layers = (n_blocks * 4 * kv_heads * content_dim * 2) as f64 / (1024.0 * 1024.0);
        scan_scaling.push(json!({
            "context_tokens": ctx_tokens,
            "num_blocks": n_blocks,
            "hot_keys_4layers_mb_fp16": (hot_k_mb_4layers * 100.0).round() / 100.0,
            "scan_ms_per_layer": (avg_ms * 1000.0).round() / 1000.0,
            "scan_ms_all_4_unique_layers": (avg_ms * 4.0 * 1000.0).round() / 1000.0,
        }));
    }

    // 2. Lazy 25% p-RoPE + head_dim=512 block-sparse top-k attention (all 8 heads)
    let slab_toks = block_size;
    let n_elem = slab_toks * kv_heads * head_dim;
    let k_raw: Vec<f32> = (0..n_elem).map(|i| ((i % 73) as f32 - 36.0) * 0.02).collect();
    let v_raw: Vec<f32> = (0..n_elem).map(|i| ((i % 67) as f32 - 33.0) * 0.02).collect();
    let cold_slab = ColdSlabInt8::quantize_from_f32(&k_raw, &v_raw, slab_toks, kv_heads, head_dim);
    let (k_dq, v_dq) = cold_slab.dequantize_to_f32();
    let max_quant_err = k_raw
        .iter()
        .zip(k_dq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let q_hd512: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i % 41) as f32 - 20.0) * 0.03)
        .collect();
    let slabs_vec: Vec<(&[f32], &[f32], usize, usize)> = (0..top_k)
        .map(|b| (k_dq.as_slice(), v_dq.as_slice(), slab_toks, b * 1024))
        .collect();

    let mut out_hd = vec![0.0f32; head_dim];
    let t_sp = Instant::now();
    let sp_iters = 10;
    for _ in 0..sp_iters {
        for h in 0..n_heads {
            let kvh = h / (n_heads / kv_heads);
            block_sparse_attn_single_head_hd512(
                &q_hd512[h * head_dim..(h + 1) * head_dim],
                &slabs_vec,
                kv_heads,
                kvh,
                head_dim,
                0.25,
                false,
                1_000_000,
                1_000_000.0,
                &mut out_hd,
            );
        }
    }
    let sparse_attn_ms = t_sp.elapsed().as_secs_f64() * 1000.0 / (sp_iters as f64);

    // Lazy 25% p-RoPE microbench (1024 tokens x 8 heads x 512)
    let mut rope_buf = vec![0.5f32; 1024 * n_heads * head_dim];
    let cos_one = vec![0.99f32; head_dim];
    let sin_one = vec![0.01f32; head_dim];
    let t_rp = Instant::now();
    for t in 0..1024 {
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            apply_lazy_prope_25_vec_inplace(
                &mut rope_buf[off..off + head_dim],
                &cos_one,
                &sin_one,
                head_dim,
                0.25,
                false,
            );
        }
    }
    let lazy_prope_1k_ms = t_rp.elapsed().as_secs_f64() * 1000.0;

    // 3. NOSA LRU decode cache hit rate (128 decode steps, 4 unique global layers, 85% temporal locality)
    let mut lru = SlabLruCache::new(128);
    let cold_pool: Vec<ColdSlabInt8> = (0..256)
        .map(|_| ColdSlabInt8::quantize_from_f32(&k_raw, &v_raw, slab_toks, kv_heads, head_dim))
        .collect();
    let t_lru = Instant::now();
    for step in 0..128usize {
        for &li in &[5usize, 11, 17, 23] {
            for slot in 0..top_k {
                // Realistic trained sparse locality: 14 of 16 blocks stay hot across adjacent tokens
                let bid = if slot < top_k.saturating_sub(2) {
                    (li * 7 + slot) % 256
                } else {
                    (step / 4 + slot * 13) % 256
                };
                let _ = lru.get_or_dequant(li, bid, &cold_pool[bid]);
            }
        }
    }
    let lru_bench_ms = t_lru.elapsed().as_secs_f64() * 1000.0;

    #[cfg(feature = "cuda")]
    let cuda_bench = {
        if let Ok(be) = select_backend("cuda") {
            if let Some(cuda) = be.as_cuda() {
                if cuda.has_nvrtc() {
                    if let Ok(mut sess) = cuda.lock_session() {
                        let mut gpu_scan = Vec::new();
                        let d_q = sess.alloc_f32(n_heads * content_dim).ok();
                        if let Some(d_q) = d_q {
                            let _ = sess.copy_h2d_f32(d_q, &q_unrot);
                            for &ctx_tokens in &[32_768usize, 131_072, 262_144, 524_288, 1_048_576] {
                                let nb = ctx_tokens / block_size;
                                let k_cmp_f16: Vec<u16> = (0..nb * kv_heads * content_dim)
                                    .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.04).to_bits())
                                    .collect();
                                let k_bytes = unsafe {
                                    std::slice::from_raw_parts(k_cmp_f16.as_ptr() as *const u8, k_cmp_f16.len() * 2)
                                };
                                if let (Ok(d_k), Ok(d_s)) = (
                                    sess.alloc_bytes(k_bytes.len()),
                                    sess.alloc_f32(n_heads * nb),
                                ) {
                                    let _ = sess.copy_h2d_bytes(d_k, k_bytes);
                                    let _ = sess.quartz_score_compressed_384_f16(
                                        d_q, d_k, d_s, nb, n_heads, kv_heads, content_dim, 1.1547,
                                    );
                                    let _ = sess.device_sync();
                                    let t0 = Instant::now();
                                    for _ in 0..50 {
                                        let _ = sess.quartz_score_compressed_384_f16(
                                            d_q, d_k, d_s, nb, n_heads, kv_heads, content_dim, 1.1547,
                                        );
                                    }
                                    let _ = sess.device_sync();
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;
                                    gpu_scan.push(json!({
                                        "context_tokens": ctx_tokens,
                                        "num_blocks": nb,
                                        "cuda_scan_ms_per_layer": (ms * 10000.0).round() / 10000.0,
                                        "cuda_scan_ms_all_4_unique_layers": (ms * 4.0 * 10000.0).round() / 10000.0,
                                    }));
                                    sess.free(d_k);
                                    sess.free(d_s);
                                }
                            }
                            sess.free(d_q);
                        }

                        // Benchmark custom `head_dim=512` fused INT8 + lazy 25% p-RoPE sparse attention kernel
                        let total_sel = top_k * block_size;
                        let k_q8_all: Vec<u8> = (0..total_sel * kv_heads * head_dim)
                            .map(|i| ((i % 127) as i8) as u8)
                            .collect();
                        let v_q8_all = k_q8_all.clone();
                        let scales_all = vec![0.02f32; total_sel * kv_heads];
                        let pos_all: Vec<i32> = (0..total_sel).map(|i| (i * 16) as i32).collect();
                        let mut gpu_sparse_hd512_ms = None;
                        if let (Ok(dq), Ok(dk), Ok(dks), Ok(dv), Ok(dvs), Ok(dpos), Ok(dout)) = (
                            sess.alloc_f32(n_heads * head_dim),
                            sess.alloc_bytes(k_q8_all.len()),
                            sess.alloc_f32(scales_all.len()),
                            sess.alloc_bytes(v_q8_all.len()),
                            sess.alloc_f32(scales_all.len()),
                            sess.alloc_i32(pos_all.len()),
                            sess.alloc_f32(n_heads * head_dim),
                        ) {
                            let _ = sess.copy_h2d_f32(dq, &q_hd512);
                            let _ = sess.copy_h2d_bytes(dk, &k_q8_all);
                            let _ = sess.copy_h2d_f32(dks, &scales_all);
                            let _ = sess.copy_h2d_bytes(dv, &v_q8_all);
                            let _ = sess.copy_h2d_f32(dvs, &scales_all);
                            let _ = sess.copy_h2d_i32(dpos, &pos_all);
                            let _ = sess.quartz_block_sparse_attn_hd512(
                                dq, dk, dks, dv, dvs, dpos, dout, 1, total_sel, n_heads, kv_heads, 1_000_000, 1_000_000.0, false,
                            );
                            let _ = sess.device_sync();
                            let t0 = Instant::now();
                            for _ in 0..50 {
                                let _ = sess.quartz_block_sparse_attn_hd512(
                                    dq, dk, dks, dv, dvs, dpos, dout, 1, total_sel, n_heads, kv_heads, 1_000_000, 1_000_000.0, false,
                                );
                            }
                            let _ = sess.device_sync();
                            gpu_sparse_hd512_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 / 50.0 * 10000.0).round() / 10000.0);
                            sess.free(dq);
                            sess.free(dk);
                            sess.free(dks);
                            sess.free(dv);
                            sess.free(dvs);
                            sess.free(dpos);
                            sess.free(dout);
                        }

                        Some(json!({
                            "backend": "cuda-nvrtc-rtx5090",
                            "hot_tier_scan_scaling_cuda": gpu_scan,
                            "block_sparse_attn_hd512_fused_int8_prope_8heads_ms": gpu_sparse_hd512_ms,
                        }))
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
    #[cfg(not(feature = "cuda"))]
    let cuda_bench: Option<Value> = None;

    #[cfg(target_arch = "x86_64")]
    let avx512_detected = std::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let avx512_detected = false;
    #[cfg(target_arch = "x86_64")]
    let avx2_detected = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_detected = false;

    json!({
        "top_k": top_k,
        "avx512_detected": avx512_detected,
        "avx2_detected": avx2_detected,
        "hot_tier_scan_scaling": scan_scaling,
        "block_sparse_attn_hd512_8heads_ms": (sparse_attn_ms * 1000.0).round() / 1000.0,
        "lazy_prope_25_1024tok_8heads_ms": (lazy_prope_1k_ms * 1000.0).round() / 1000.0,
        "cold_slab_int8_bytes_per_64tok": cold_slab.byte_size(),
        "cold_slab_fp32_bytes_per_64tok": n_elem * 8,
        "cold_slab_compression_ratio": ((n_elem * 8) as f64 / cold_slab.byte_size() as f64 * 100.0).round() / 100.0,
        "cold_slab_int8_max_abs_err": max_quant_err,
        "nosa_lru_decode_128steps": {
            "hits": lru.hits,
            "misses": lru.misses,
            "hit_rate": (lru.hit_rate() * 10000.0).round() / 10000.0,
            "total_ms": (lru_bench_ms * 100.0).round() / 100.0,
        },
        "cuda_nvrtc_bench": cuda_bench
    })
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    if let Some(t) = cli.threads {
        quartz_kernels::pool::set_num_threads(t);
    }

    match cli.command {
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            generate(shell, &mut cmd, "quartz", &mut std::io::stdout());
        }
        Commands::BenchKernels { top_k } => {
            let report = run_kernel_benchmarks(top_k);
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Decide {
            model,
            request,
            backend,
            tokenizer,
        } => {
            let mapped = MappedModel::open(&model)?;
            let be = select_backend(&backend)?;
            let engine = QuartzEngine::new(mapped, be, tokenizer.as_deref())?;
            let raw = std::fs::read_to_string(&request)
                .with_context(|| format!("Failed to read {}", request.display()))?;
            let req: DecisionRequest = serde_json::from_str(&raw)?;
            let resp = engine.decide(&req)?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::Bench {
            model,
            request,
            backend,
            iters,
            tokenizer,
        } => {
            let mapped = MappedModel::open(&model)?;
            let be = select_backend(&backend)?;
            let engine = QuartzEngine::new(mapped, be, tokenizer.as_deref())?;
            let raw = std::fs::read_to_string(&request)?;
            let req: DecisionRequest = serde_json::from_str(&raw)?;

            // 1. Inline cold/warm benchmark (direct parity with sift)
            let mut inline_ms = Vec::with_capacity(iters);
            let mut last_resp = None;
            for _ in 0..iters {
                let r = engine.decide(&req)?;
                inline_ms.push(r.latency_ms);
                last_resp = Some(r);
            }
            inline_ms.sort_by(|a, b| a.total_cmp(b));

            // 2. Persistent ContextHandle benchmark (ingest once -> warm /v1/decide queries!)
            let ctx_resp = engine.create_context(&req.media)?;
            let mut ctx_req = req.clone();
            ctx_req.context_id = Some(ctx_resp.context_id.clone());
            ctx_req.max_loops = 1;
            let mut warm_ctx_ms = Vec::with_capacity(iters);
            let mut ctx_dec_resp = None;
            for _ in 0..iters {
                let r = engine.decide(&ctx_req)?;
                warm_ctx_ms.push(r.latency_ms);
                ctx_dec_resp = Some(r);
            }
            warm_ctx_ms.sort_by(|a, b| a.total_cmp(b));

            let out = json!({
                "backend": engine.backend.name(),
                "model_layers": engine.model.manifest.num_layers,
                "hidden_size": engine.model.manifest.hidden_size,
                "lm_head_faulted_during_decide": engine.model.is_lm_head_loaded(),
                "inline_decide_p50_ms": inline_ms[inline_ms.len() / 2],
                "inline_decide_min_ms": inline_ms[0],
                "context_ingest": ctx_resp,
                "warm_context_decide_p50_ms": warm_ctx_ms[warm_ctx_ms.len() / 2],
                "warm_context_decide_min_ms": warm_ctx_ms[0],
                "last_inline_tokens": last_resp.as_ref().map(|r| r.num_prefill_tokens),
                "selected_blocks": ctx_dec_resp.as_ref().map(|r| &r.selected_block_ids),
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Chat {
            model,
            prompt,
            max_tokens,
            backend,
            use_mtp,
            compare_lossless,
            tokenizer,
            loras,
        } => {
            let mapped = MappedModel::open(&model)?;
            let be = select_backend(&backend)?;
            let mut engine = QuartzEngine::new(mapped, be, tokenizer.as_deref())?;
            let mut first_lora: Option<String> = None;
            for spec in &loras {
                if let Some((nm, pth)) = spec.split_once('=') {
                    engine.register_lora(nm, std::path::Path::new(pth))?;
                    if first_lora.is_none() {
                        first_lora = Some(nm.to_string());
                    }
                }
            }
            let mk_req = |mtp_flag: bool| ChatCompletionRequest {
                model: None,
                context_id: None,
                messages: vec![quartz_rt::ChatMessage {
                    role: "user".to_string(),
                    content: prompt.clone(),
                }],
                max_tokens,
                temperature: Some(0.0),
                stream: false,
                reasoning_effort: None,
                use_mtp: mtp_flag,
                response_format: None,
                lora_adapter: first_lora.clone(),
            };

            if compare_lossless {
                // Warmup weights & CUDA caches once (4 tokens) so baseline vs MTP is 100% honest warm-vs-warm!
                let mut warm_req = mk_req(true);
                warm_req.max_tokens = 4;
                let _ = engine.chat_complete(&warm_req)?;

                let base = engine.chat_complete(&mk_req(false))?;
                let spec = engine.chat_complete(&mk_req(true))?;
                let exact = base.token_ids == spec.token_ids;
                let speedup = spec.decode_tok_s / base.decode_tok_s.max(1e-6);
                let out = json!({
                    "backend": engine.backend.name(),
                    "quant_mode": engine.model.manifest.quant_mode,
                    "mtp_steps": engine.model.manifest.quartz.mtp_num_steps,
                    "lossless_exact_match": exact,
                    "speedup_x": (speedup * 1000.0).round() / 1000.0,
                    "baseline": base,
                    "mtp": spec,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                let res = engine.chat_complete(&mk_req(use_mtp))?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        }
        Commands::BenchBatch {
            model,
            backend,
            max_tokens,
            batch_sizes,
            tokenizer,
        } => {
            let mapped = MappedModel::open(&model)?;
            let quant_mode = mapped.manifest.quant_mode.clone();
            let be = select_backend(&backend)?;
            let be_name = be.name().to_string();
            let engine = QuartzEngine::new(mapped, be, tokenizer.as_deref())?;

            let prompt_pool: Vec<String> = vec![
                "Write a concise 3-sentence technical explanation of how FlashAttention reduces HBM memory traffic.".to_string(),
                "Explain in 3 concise sentences why KV cache quantization improves long-context LLM serving.".to_string(),
                "List 3 key architectural differences between sliding-window attention and full global attention.".to_string(),
                "Summarize in 3 short sentences how speculative decoding achieves lossless speedup.".to_string(),
                "Describe in 3 crisp sentences how FP4 block quantization preserves dynamic range.".to_string(),
                "Explain in 3 concise sentences why continuous batching increases GPU Tensor Core utilization.".to_string(),
                "Give a 3-sentence explanation of how CUDA Graphs eliminate host kernel launch overhead.".to_string(),
                "Summarize in 3 short sentences how grouped-query attention shrinks KV cache memory.".to_string(),
            ];

            // Warm GPU clocks with a tiny 8-token B=1 run
            let _ = engine.chat_complete_batch(&prompt_pool[..1], 8)?;

            // Collect B=1 reference outputs for all 8 prompts so we can verify 100% greedy token parity!
            let mut ref_seqs: Vec<Vec<u32>> = Vec::with_capacity(8);
            let mut b1_tok_s = 0.0f64;
            for (pi, p) in prompt_pool.iter().enumerate() {
                let r = engine.chat_complete_batch(&[p.clone()], max_tokens)?;
                if pi == 0 {
                    b1_tok_s = r.aggregate_decode_tok_s;
                }
                ref_seqs.push(r.token_ids.into_iter().next().unwrap_or_default());
            }

            let sizes: Vec<usize> = batch_sizes
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .filter(|&b| b >= 1 && b <= 8)
                .collect();

            let mut rows = Vec::new();
            for bsz in sizes {
                let slice = &prompt_pool[..bsz];
                let r = engine.chat_complete_batch(slice, max_tokens)?;
                let mut exact = true;
                for i in 0..bsz {
                    if r.token_ids[i] != ref_seqs[i] {
                        exact = false;
                    }
                }
                if bsz == 1 && r.aggregate_decode_tok_s > 0.0 {
                    b1_tok_s = r.aggregate_decode_tok_s;
                }
                rows.push(json!({
                    "batch_size": bsz,
                    "total_generated_tokens": r.total_generated_tokens,
                    "prefill_ms": (r.prefill_ms * 100.0).round() / 100.0,
                    "decode_ms": (r.decode_ms * 100.0).round() / 100.0,
                    "aggregate_decode_tok_s": (r.aggregate_decode_tok_s * 10.0).round() / 10.0,
                    "per_seq_decode_tok_s": (r.per_seq_decode_tok_s * 10.0).round() / 10.0,
                    "speedup_vs_b1": ((r.aggregate_decode_tok_s / b1_tok_s.max(1e-6)) * 100.0).round() / 100.0,
                    "exact_match_vs_b1": exact,
                }));
            }
            let out = json!({
                "model": model.display().to_string(),
                "backend": be_name,
                "quant_mode": quant_mode,
                "max_tokens": max_tokens,
                "results": rows,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Serve {
            model,
            bind,
            backend,
            model_id,
            tokenizer,
            loras,
            lora_dir,
            no_auto_loras,
            allow_local_paths,
            api_key_file,
            tier3_url,
            tier3_model,
            allow_client_tier3_url,
        } => {
            let mapped = MappedModel::open(&model)?;
            let m_id = model_id.unwrap_or_else(|| {
                model
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("quartz-4b")
                    .to_string()
            });
            let quant_mode = mapped.manifest.quant_mode.clone();
            let num_layers = mapped.manifest.num_layers;
            let hidden_size = mapped.manifest.hidden_size;
            let mtp_steps = mapped.manifest.quartz.mtp_num_steps;

            let be = select_backend(&backend)?;
            let backend_name = be.name().to_string();
            let mut engine_raw = QuartzEngine::new(mapped, be, tokenizer.as_deref())?;
            let mut explicit_lora_names = std::collections::HashSet::new();
            for spec in &loras {
                if let Some((nm, pth)) = spec.split_once('=') {
                    engine_raw.register_lora(nm, std::path::Path::new(pth))?;
                    explicit_lora_names.insert(nm.to_string());
                    tracing::info!("Registered zero-drift LoRA sidecar '{nm}' from {pth}");
                }
            }
            if !no_auto_loras {
                let candidate_dir = lora_dir.or_else(|| {
                    if hidden_size >= 2048 {
                        model.parent().map(|p| p.join("loras"))
                    } else {
                        None
                    }
                });
                if let Some(dir) = candidate_dir {
                    if dir.is_dir() {
                        if let Ok(entries) = std::fs::read_dir(&dir) {
                            let mut paths: Vec<PathBuf> = entries
                                .filter_map(|e| e.ok().map(|e| e.path()))
                                .filter(|p| {
                                    p.file_name()
                                        .and_then(|n| n.to_str())
                                        .map(|n| n.ends_with(".lora.safetensors"))
                                        .unwrap_or(false)
                                })
                                .collect();
                            paths.sort();
                            for p in paths {
                                let name = p
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .and_then(|n| n.strip_suffix(".lora.safetensors"))
                                    .unwrap_or("")
                                    .to_string();
                                if !name.is_empty() && !explicit_lora_names.contains(&name) {
                                    match engine_raw.register_lora(&name, &p) {
                                        Ok(()) => tracing::info!(
                                            "Auto-loaded zero-drift LoRA sidecar '{name}' from {}",
                                            p.display()
                                        ),
                                        Err(e) => tracing::warn!(
                                            "Skipped incompatible LoRA sidecar '{}': {e}",
                                            p.display()
                                        ),
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let engine = Arc::new(engine_raw);

            let allow_local = allow_local_paths
                || std::env::var("QUARTZ_ALLOW_LOCAL_PATHS").ok().as_deref() == Some("1");
            let api_key = if let Some(key_path) = api_key_file {
                let raw = std::fs::read_to_string(&key_path)
                    .with_context(|| format!("Failed reading --api-key-file {}", key_path.display()))?;
                let trimmed = raw.trim().to_string();
                anyhow::ensure!(!trimmed.is_empty(), "--api-key-file {} is empty", key_path.display());
                Some(Arc::new(trimmed))
            } else {
                std::env::var("QUARTZ_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .map(Arc::new)
            };
            let resolved_tier3_url = tier3_url
                .or_else(|| std::env::var("QUARTZ_TIER3_URL").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let resolved_tier3_model = tier3_model
                .or_else(|| std::env::var("QUARTZ_TIER3_MODEL").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let (hp_tx, hp_rx) = mpsc::channel(256);
            let (lp_tx, lp_rx) = mpsc::channel(256);
            let worker_eng = Arc::clone(&engine);
            std::thread::spawn(move || preemptive_worker(worker_eng, hp_rx, lp_rx));

            let state = ServerState {
                hp_tx,
                lp_tx,
                model_id: m_id,
                backend_name,
                quant_mode,
                num_layers,
                hidden_size,
                mtp_steps,
                allow_local_paths: allow_local,
                api_key: api_key.clone(),
                tier3_url: resolved_tier3_url,
                tier3_model: resolved_tier3_model,
                allow_client_tier3_url,
            };

            let v1_routes = Router::new()
                .route("/v1/models", get(list_models))
                .route("/v1/contexts", post(create_context_handler))
                .route("/v1/contexts/{id}", delete(delete_context_handler))
                .route("/v1/contexts/{id}/append", post(append_context_handler))
                .route("/v1/decide", post(decide_handler))
                .route("/v1/decisions", post(openai_decisions_handler))
                .route("/v1/chat/completions", post(chat_completions_handler))
                .route("/v1/chat/completions/batch", post(chat_completions_batch_handler))
                .route("/v1/escalate", post(escalate_handler))
                .layer(middleware::from_fn_with_state(state.clone(), bearer_auth_middleware));

            let app = Router::new()
                .route("/health", get(health))
                .merge(v1_routes)
                .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
                .with_state(state);

            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::bind(&bind).await?;
                tracing::info!(
                    "quartz server listening on http://{bind} (auth={}, allow_local_paths={})",
                    api_key.is_some(),
                    allow_local
                );
                axum::serve(listener, app)
                    .with_graceful_shutdown(shutdown_signal())
                    .await?;
                Ok::<(), anyhow::Error>(())
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_time_eq() {
        assert!(constant_time_eq(b"secret-key-123", b"secret-key-123"));
        assert!(!constant_time_eq(b"secret-key-123", b"secret-key-124"));
        assert!(!constant_time_eq(b"short", b"longer"));
    }

    #[test]
    fn test_validate_media_paths_blocks_local_paths_by_default() {
        let mut m = MediaPayload::default();
        assert!(validate_media_paths(false, &m).is_ok());
        m.image_path = Some("/etc/passwd".to_string());
        assert_eq!(validate_media_paths(false, &m).unwrap_err().0, StatusCode::FORBIDDEN);
        assert!(validate_media_paths(true, &m).is_ok());
    }

    #[test]
    fn test_enforce_tier3_policy_blocks_ssrf_by_default() {
        let mut req = DecisionRequest {
            request_id: "t1".to_string(),
            context_id: None,
            media: MediaPayload::default(),
            schema: vec![],
            abstain_threshold: 0.4,
            max_loops: 1,
            top_k_blocks: None,
            readout: None,
            logit_temperature: None,
            decision_temperature: None,
            box_zoom: None,
            box_tiled: None,
            box_cascade: None,
            cascade_conf_threshold: None,
            cascade_max_tokens: None,
            cascade_reasoning_effort: None,
            cascade_tools: None,
            cascade_tier3_url: Some("http://169.254.169.254/latest/meta-data".to_string()),
            cascade_tier3_model: None,
            cascade_tier3_api_key: None,
            cascade_tier3_threshold: None,
        };
        assert_eq!(
            enforce_tier3_policy(None, None, false, &mut req).unwrap_err().0,
            StatusCode::FORBIDDEN
        );
        assert!(enforce_tier3_policy(None, None, true, &mut req).is_ok());

        req.cascade_tier3_url = None;
        assert!(enforce_tier3_policy(Some("http://127.0.0.1:8081"), Some("m1"), false, &mut req).is_ok());
        assert_eq!(req.cascade_tier3_url.as_deref(), Some("http://127.0.0.1:8081"));
        assert_eq!(req.cascade_tier3_model.as_deref(), Some("m1"));
    }
}
