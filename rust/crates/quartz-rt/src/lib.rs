pub mod audio;
pub mod cpu_decode_session;
#[cfg(feature = "cuda")]
pub mod cuda_audio;
#[cfg(feature = "cuda")]
pub mod cuda_decode_session;
#[cfg(feature = "cuda")]
pub mod cuda_decoder;
#[cfg(feature = "cuda")]
pub mod cuda_mtp;
#[cfg(feature = "cuda")]
pub mod cuda_sparse_decoder;
#[cfg(feature = "cuda")]
pub mod cuda_vision;
pub mod decoder;
pub mod head;
pub mod json_schema;
pub mod lora;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal_decoder;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal_sparse_decoder;
pub mod mtp;
pub mod ops;
pub mod sparse_decoder;
#[cfg(test)]
mod sparse_mtp_tests;
pub mod tools;
pub mod vision;

use anyhow::{Context, Result, anyhow};
use half::f16;
use quartz_format::MappedModel;
use quartz_kernels::{Backend, sparse_attn::prope_split_dims};
use quartz_kv::{ContextHandle, ContextStore, PagedContext};
use quartz_media::{
    AUDIO_SEC_PER_TOKEN, DecodedImage, ImagePatchOutput, crop_and_patchify_image,
    crop_and_patchify_image_bytes, crop_decoded_image_and_patchify, decode_base64, decode_image,
    decode_image_bytes, extract_mel_spectrogram, load_and_patchify_image,
    load_and_patchify_image_bytes, load_wav_16khz_mono, load_wav_16khz_mono_bytes,
    patchify_decoded_image,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;
use tokenizers::Tokenizer;

use crate::decoder::{PrefixKvCache, run_gemma4_decoder_with_cache};
use crate::head::{HeadFieldOutput, beta_ci95, run_joint_schema_head};
#[cfg(feature = "cuda")]
use crate::head::{TextBatchHeadItem, run_joint_schema_head_text_batch};
use crate::mtp::{draft_greedy_mtp, lm_head_argmax, verify_speculative_greedy_ids};
use crate::sparse_decoder::{
    ingest_chunk_into_context, run_sparse_query_with_loops, run_sparse_query_with_loops_pinned,
};

static CTX_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MediaPayload {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default)]
    pub image_base64: Option<String>,
    #[serde(default = "default_vision_budget")]
    pub vision_token_budget: usize,
    #[serde(default)]
    pub audio_path: Option<String>,
    #[serde(default)]
    pub audio_base64: Option<String>,
    #[serde(default)]
    pub video_path: Option<String>,
    #[serde(default)]
    pub video_base64: Option<String>,
    #[serde(default)]
    pub video_frames: Vec<String>,
    #[serde(default)]
    pub video_frames_base64: Vec<String>,
    #[serde(default = "default_video_fps")]
    pub video_fps: f32,
    #[serde(default = "default_video_max_frames")]
    pub video_max_frames: usize,
    #[serde(default = "default_video_token_budget")]
    pub video_token_budget: usize,
    #[serde(default = "default_video_extract_audio")]
    pub video_extract_audio: bool,
}

impl MediaPayload {
    /// Returns true if any non-text media (image, audio, video, or video frames) is present.
    pub fn has_non_text_media(&self) -> bool {
        self.image_path.is_some()
            || self.image_base64.is_some()
            || self.audio_path.is_some()
            || self.audio_base64.is_some()
            || self.video_path.is_some()
            || self.video_base64.is_some()
            || !self.video_frames.is_empty()
            || !self.video_frames_base64.is_empty()
    }
}

fn default_vision_budget() -> usize {
    140
}
fn default_video_fps() -> f32 {
    1.0
}
fn default_video_max_frames() -> usize {
    8
}
fn default_video_token_budget() -> usize {
    70
}
fn default_video_extract_audio() -> bool {
    true
}
fn default_abstain_threshold() -> f32 {
    0.40
}
fn default_max_loops() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaFieldRequest {
    pub id: String,
    #[serde(rename = "type")]
    pub field_type: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub modality: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRequest {
    #[serde(default)]
    pub request_id: String,
    /// Optional persistent `ContextHandle` ID created via `POST /v1/contexts`.
    #[serde(default)]
    pub context_id: Option<String>,
    #[serde(default)]
    pub media: MediaPayload,
    pub schema: Vec<SchemaFieldRequest>,
    #[serde(default = "default_abstain_threshold")]
    pub abstain_threshold: f32,
    /// Adaptive Looped Core budget T in {1, 2, 3}.
    #[serde(default = "default_max_loops")]
    pub max_loops: usize,
    /// Optional override for sparse top-k blocks.
    #[serde(default)]
    pub top_k_blocks: Option<usize>,
    /// Optional System-1 readout mode: `"head"` (default `TwoStageJointSchemaHead`),
    /// `"logit"` (single-pass zero-fault tied-embedding option-letter logits `"A".."L"`, 0 `lm_head` faults!),
    /// or `"ensemble"` (50/50 blend of head + tied-embedding logits).
    #[serde(default)]
    pub readout: Option<String>,
    /// Optional temperature applied to `"logit"` readout softmax (default 1.0).
    #[serde(default)]
    pub logit_temperature: Option<f32>,
    /// Optional temperature override applied to `TwoStageJointSchemaHead` categorical logits
    /// (defaults to `manifest.quartz.decision_temperature`).
    #[serde(default)]
    pub decision_temperature: Option<f32>,
    /// Optional 2-pass coarse-to-fine zoom for `box` grounding fields on small/medium targets.
    #[serde(default)]
    pub box_zoom: Option<bool>,
    /// Optional 2x2 overlapping quadrant high-res tiling (effective 4x vision resolution!)
    /// for dense documents (`doc/doc`) and tiny objects (`coco/small`).
    #[serde(default)]
    pub box_tiled: Option<bool>,
    /// Optional Adaptive System-1 -> High-Res 1120-tok Vision Box Cascade:
    /// when a box field has uncertain Pass-1 `iou_conf < 0.55` (or `present_prob < 0.70`) at `< 1120`
    /// vision tokens, automatically escalates to a native `1120`-tok high-res scan before optional `box_zoom`!
    #[serde(default)]
    pub box_cascade: Option<bool>,
    /// Optional Native Adaptive System-1 -> System-2 Cascade confidence threshold (e.g. `0.65`).
    /// When set, any categorical/score field with System-1 `confidence < thresh` automatically
    /// escalates to concise System-2 CoT (`chat_complete` + MTP, reusing `context_id` if present!)
    /// inside the same `/v1/decide` call, while high-confidence queries stay pure 30ms System-1!
    #[serde(default)]
    pub cascade_conf_threshold: Option<f32>,
    /// Initial ordinary System-2 verification budget per field (1..=4096, default 384 or 1024 with thinking).
    #[serde(default)]
    pub cascade_max_tokens: Option<usize>,
    /// Optional Gemma 4 native `<|think|>` reasoning effort for System-2 cascade (e.g. `"medium"`, `"high"`).
    #[serde(default)]
    pub cascade_reasoning_effort: Option<String>,
    /// Enable pure-Rust deterministic calculator / calendar / timezone tools inside System-2 cascade.
    #[serde(default)]
    pub cascade_tools: Option<bool>,
    /// Optional Tier-3 remote/LAN OpenAI-compatible base URL (escalates only when S1 & S2 disagree or S1 conf < tier3_threshold).
    #[serde(default)]
    pub cascade_tier3_url: Option<String>,
    /// Optional Tier-3 model name (default `"qwen3.8"`).
    #[serde(default)]
    pub cascade_tier3_model: Option<String>,
    /// Optional Tier-3 Bearer API key (falls back to `OPENAI_API_KEY` env var).
    #[serde(default)]
    pub cascade_tier3_api_key: Option<String>,
    /// Optional Tier-3 ultra-low-confidence threshold (default `0.45`).
    #[serde(default)]
    pub cascade_tier3_threshold: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldDecisionOutput {
    Categorical {
        #[serde(rename = "type")]
        field_type: String,
        decision: String,
        best_option: String,
        probs: BTreeMap<String, f32>,
        credible_intervals_95: BTreeMap<String, [f32; 2]>,
        confidence: f32,
        epistemic_uncertainty: f32,
        evidence_strength: f32,
        needs_escalation: bool,
    },
    MultiChoice {
        #[serde(rename = "type")]
        field_type: String,
        probs: BTreeMap<String, f32>,
        credible_intervals_95: BTreeMap<String, [f32; 2]>,
        confidence: BTreeMap<String, f32>,
        epistemic_uncertainty: BTreeMap<String, f32>,
        needs_escalation: BTreeMap<String, bool>,
    },
    Score {
        #[serde(rename = "type")]
        field_type: String,
        decision: String,
        best_option: String,
        expected_score: f32,
        expected_score_ci_95: [f32; 2],
        probs: BTreeMap<String, f32>,
        credible_intervals_95: BTreeMap<String, [f32; 2]>,
        confidence: f32,
        epistemic_uncertainty: f32,
        evidence_strength: f32,
        needs_escalation: bool,
    },
    TimeSpan {
        #[serde(rename = "type")]
        field_type: String,
        present_prob: f32,
        start_sec: f32,
        end_sec: f32,
        needs_escalation: bool,
    },
    Box {
        #[serde(rename = "type")]
        field_type: String,
        present_prob: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        iou_conf: Option<f32>,
        #[serde(rename = "box")]
        box_xyxy: [f32; 4],
        needs_escalation: bool,
    },
    TextSpan {
        #[serde(rename = "type")]
        field_type: String,
        present_prob: f32,
        start_char: usize,
        end_char: usize,
        text: String,
        needs_escalation: bool,
    },
}

impl FieldDecisionOutput {
    fn needs_escalation(&self) -> bool {
        match self {
            Self::MultiChoice { needs_escalation, .. } => needs_escalation.values().any(|&flag| flag),
            Self::Categorical { needs_escalation, .. }
            | Self::Score { needs_escalation, .. }
            | Self::TimeSpan { needs_escalation, .. }
            | Self::Box { needs_escalation, .. }
            | Self::TextSpan { needs_escalation, .. } => *needs_escalation,
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResponse {
    pub request_id: String,
    pub backend: String,
    pub latency_ms: f64,
    pub num_prefill_tokens: usize,
    pub prefix_cache_hit: bool,
    pub abstain_threshold: f32,
    pub needs_escalation: bool,
    pub loops_executed: usize,
    pub selected_block_ids: Vec<usize>,
    pub lm_head_faulted: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cascade_escalated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_reasoning: Option<String>,
    pub decisions: BTreeMap<String, FieldDecisionOutput>,
}

impl DecisionResponse {
    fn finish_text_cascade(&mut self, reasonings: &[String]) {
        // Verification can resolve the last abstention even though the cascade ran.
        self.needs_escalation = self.decisions.values().any(FieldDecisionOutput::needs_escalation);
        if !reasonings.is_empty() {
            self.cascade_reasoning = Some(reasonings.join("\n---\n"));
        }
    }

    fn should_generate_rationale(&self, trigger_classes: &[String]) -> bool {
        self.needs_escalation
            || (!trigger_classes.is_empty()
                && self.decisions.values().any(|field| match field {
                    FieldDecisionOutput::Categorical { best_option, .. }
                    | FieldDecisionOutput::Score { best_option, .. } => trigger_classes.contains(best_option),
                    _ => false,
                }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextCreateResponse {
    pub context_id: String,
    pub total_tokens: usize,
    pub num_blocks: usize,
    pub hot_tier_bytes: usize,
    pub cold_tier_bytes: usize,
    pub sliding_ring_bytes: usize,
    pub ingest_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub context_id: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default = "default_use_mtp")]
    pub use_mtp: bool,
    /// Optional OpenAI Structured Outputs (`{"type":"json_object"}` or `{"type":"json_schema","json_schema":{...}}`).
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    /// Optional registered zero-drift LoRA sidecar adapter name (e.g. `"box_specialist"`, `"hard_reason"`).
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

impl DecisionRequest {
    fn initial_verification_chat(&self, prompt: String, lora_adapter: Option<String>) -> ChatCompletionRequest {
        let default_tokens = if self.cascade_reasoning_effort.is_some() { 1024 } else { 384 };
        ChatCompletionRequest {
            model: None,
            context_id: self.context_id.clone(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: prompt,
            }],
            max_tokens: self.cascade_max_tokens.unwrap_or(default_tokens).clamp(1, 4096),
            temperature: Some(0.0),
            stream: false,
            reasoning_effort: self.cascade_reasoning_effort.clone(),
            use_mtp: true,
            response_format: None,
            lora_adapter,
        }
    }
}

fn default_max_tokens() -> usize {
    64
}
fn default_use_mtp() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResult {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub verify_steps: usize,
    pub mtp_draft_accepted: usize,
    pub lru_hit_rate: f64,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EscalateRequest {
    pub decision: DecisionRequest,
    #[serde(default)]
    pub trigger_classes: Vec<String>,
    #[serde(default = "default_max_tokens")]
    pub max_rationale_tokens: usize,
    #[serde(default)]
    pub rationale_prompt: Option<String>,
    /// Optional reasoning effort for the System-2 rationale pass (`"low"`, `"medium"`, `"high"`).
    /// Defaults to `None` (thinking disabled) so short `max_rationale_tokens` budgets produce
    /// concise visible rationales without leaking or burning tokens on internal thought traces.
    #[serde(default)]
    pub rationale_reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EscalateResponse {
    pub decision: DecisionResponse,
    pub escalated: bool,
    pub rationale: Option<ChatCompletionResult>,
}

pub struct QuartzEngine {
    pub model: MappedModel,
    pub backend: Arc<dyn Backend>,
    pub tokenizer: Tokenizer,
    pub prefix_cache: PrefixKvCache,
    pub contexts: ContextStore,
    q_prefix_ids: Vec<u32>,
    opt_prefix_ids: Vec<u32>,
    mtp_shortlist_ids: Vec<u32>,
    cpu_shortlist_lm: OnceLock<Option<mtp::CpuShortlistLmHead>>,
    cpu_packed_weights: OnceLock<Option<cpu_decode_session::CpuPackedWeightCache>>,
    pub loras: std::collections::HashMap<String, Arc<lora::LoraAdapter>>,
}

fn encode_segment(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn clean_thought_prefix(raw: &str) -> String {
    let trimmed = raw.trim_start();
    let stripped = trimmed
        .strip_prefix("thought\r\n")
        .or_else(|| trimmed.strip_prefix("thought\n"))
        .or_else(|| trimmed.strip_prefix("thought "))
        .or_else(|| trimmed.strip_prefix("thought"))
        .unwrap_or(trimmed);
    stripped.trim().to_string()
}

/// Strip residual `<think>...</think>`, unclosed `<think>...`, or raw unclosed Gemma 4
/// `thought\n...` / `thought Thinking Process:...` wrappers from decoded text.
pub fn strip_text_thinking(raw: &str) -> (String, Option<String>) {
    let mut visible = String::with_capacity(raw.len());
    let mut thoughts: Vec<String> = Vec::new();
    let mut rest = raw;

    // 1. Handle explicit `<think>...</think>` (and unclosed `<think>...`) blocks.
    while let Some(start) = rest.find("<think>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            let inner = after_open[..end].trim();
            if !inner.is_empty() {
                thoughts.push(inner.to_string());
            }
            rest = &after_open[end + "</think>".len()..];
        } else {
            let inner = after_open.trim();
            if !inner.is_empty() {
                thoughts.push(inner.to_string());
            }
            rest = "";
            break;
        }
    }
    visible.push_str(rest);

    // 2. Handle orphaned `</think>` if a prompt prefilled `<think>` and only the closer was generated.
    if let Some(end) = visible.rfind("</think>") {
        let pre = visible[..end].trim();
        let post = visible[end + "</think>".len()..].trim_start_matches(['\r', '\n']);
        if !pre.is_empty() {
            thoughts.push(pre.to_string());
        }
        visible = post.to_string();
    }

    // 3. Handle raw Gemma 4 `<|channel>thought...` text leaked when `<|channel>` was stripped
    //    by `skip_special_tokens=true` and `max_tokens` truncated before `<channel|>`.
    let v_trim = visible.trim_start();
    if v_trim.starts_with("thought\n")
        || v_trim.starts_with("thought\r\n")
        || v_trim.starts_with("thought Thinking Process:")
    {
        let inner = clean_thought_prefix(v_trim);
        if !inner.is_empty() {
            thoughts.push(inner);
        }
        visible.clear();
    }

    let cleaned = if !thoughts.is_empty() {
        visible.trim_start_matches(['\r', '\n']).to_string()
    } else {
        visible
    };
    let reasoning = if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join("\n\n"))
    };
    (cleaned, reasoning)
}

/// Split Gemma 4 `<|channel>thought\n...<channel|>answer` tokens cleanly into `(answer, reasoning)`.
/// Always runs (even when `enable_thinking == false`) so an unexpected or truncated thinking block
/// never leaks into `text`.
fn decode_channel_split(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
    channel_start_id: Option<u32>,
    channel_end_id: u32,
) -> (String, Option<String>) {
    if let Some(pos) = token_ids.iter().rposition(|&id| id == channel_end_id) {
        let pre_raw = tokenizer.decode(&token_ids[..pos], true).unwrap_or_default();
        let pre = clean_thought_prefix(&pre_raw);
        let post_raw = tokenizer
            .decode(&token_ids[pos + 1..], true)
            .unwrap_or_default();
        let (post_clean, post_reasoning) = strip_text_thinking(&post_raw);
        let reasoning = match (pre.is_empty(), post_reasoning) {
            (false, Some(extra)) => Some(format!("{pre}\n\n{extra}")),
            (false, None) => Some(pre),
            (true, extra) => extra,
        };
        return (
            post_clean.trim_start_matches(['\r', '\n']).to_string(),
            reasoning,
        );
    }

    // Unclosed `<|channel>thought...` (e.g. `max_tokens` hit before `<channel|>` was emitted):
    // never leak the unfinished thinking monologue into `text`.
    if let Some(start_id) = channel_start_id {
        if let Some(start_pos) = token_ids.iter().position(|&id| id == start_id) {
            let before_raw = tokenizer
                .decode(&token_ids[..start_pos], true)
                .unwrap_or_default();
            let after_raw = tokenizer
                .decode(&token_ids[start_pos + 1..], true)
                .unwrap_or_default();
            let (before_clean, before_reasoning) = strip_text_thinking(&before_raw);
            let after_thought = clean_thought_prefix(&after_raw);
            let reasoning = match (before_reasoning, after_thought.is_empty()) {
                (Some(b), false) => Some(format!("{b}\n\n{after_thought}")),
                (Some(b), true) => Some(b),
                (None, false) => Some(after_thought),
                (None, true) => None,
            };
            return (before_clean.trim().to_string(), reasoning);
        }
    }

    let decoded = tokenizer.decode(token_ids, true).unwrap_or_default();
    strip_text_thinking(&decoded)
}

/// Result of continuous-batch chat completion (`B = 1..=8` concurrent prompts).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatBatchResult {
    pub batch_size: usize,
    pub outputs: Vec<String>,
    pub token_ids: Vec<Vec<u32>>,
    pub total_generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub aggregate_decode_tok_s: f64,
    pub per_seq_decode_tok_s: f64,
}

impl QuartzEngine {
    pub fn new(model: MappedModel, backend: Arc<dyn Backend>, external_tokenizer: Option<&Path>) -> Result<Self> {
        let tokenizer = if let Some(path) = external_tokenizer {
            Tokenizer::from_file(path)
                .map_err(|e| anyhow!("Failed to load tokenizer from {}: {e}", path.display()))?
        } else if let Some(bytes) = model.tokenizer_bytes() {
            Tokenizer::from_bytes(bytes)
                .map_err(|e| anyhow!("Failed to load embedded tokenizer.json: {e}"))?
        } else {
            return Err(anyhow!("No embedded tokenizer.json in model and no external tokenizer provided"));
        };

        let q_prefix_ids = encode_segment(&tokenizer, "\nQ: ")?;
        let opt_prefix_ids = encode_segment(&tokenizer, "\n- ")?;
        let shortlist_v: usize = std::env::var("QUARTZ_SHORTLIST_V")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32_768);
        let mtp_shortlist_ids = if model.manifest.quartz.mtp_num_steps > 0 && shortlist_v > 0 {
            mtp::build_shortlist_ids(&tokenizer, model.manifest.vocab_size, shortlist_v)
        } else {
            Vec::new()
        };

        Ok(Self {
            model,
            backend,
            tokenizer,
            prefix_cache: PrefixKvCache::new(64),
            contexts: ContextStore::new(512),
            q_prefix_ids,
            opt_prefix_ids,
            mtp_shortlist_ids,
            cpu_shortlist_lm: OnceLock::new(),
            cpu_packed_weights: OnceLock::new(),
            loras: std::collections::HashMap::new(),
        })
    }

    /// Register a zero-drift hot-swappable LoRA sidecar (`*.lora.safetensors` or PEFT dir) by name.
    pub fn register_lora(&mut self, name: impl Into<String>, path: &Path) -> Result<()> {
        let name = name.into();
        let adapter = Arc::new(lora::LoraAdapter::load(name.clone(), path)?);
        self.loras.insert(name, adapter);
        Ok(())
    }

    /// Create a persistent `ContextHandle` via Stream-Linear rolling ingestion (`POST /v1/contexts`).
    pub fn create_context(&self, media: &MediaPayload) -> Result<ContextCreateResponse> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let d = m.hidden_size;
        let unique_globals = m.unique_global_layers();
        let full_hd = m
            .layer_types
            .iter()
            .zip(m.layer_head_dims.iter())
            .find(|(lt, _)| lt.as_str() == "full_attention")
            .map(|(_, &hd)| hd)
            .unwrap_or(512);
        let (half, r) = prope_split_dims(full_hd, m.rope_full_partial_rotary_factor);
        let content_dim = (half - r) * 2;
        let kv_heads = m
            .layer_types
            .iter()
            .zip(m.layer_kv_heads.iter())
            .find(|(lt, _)| lt.as_str() == "full_attention")
            .map(|(_, &kvh)| kvh)
            .unwrap_or(m.num_key_value_heads);

        let ctx_id = format!("ctx_{}", CTX_SEQ.fetch_add(1, Ordering::Relaxed));
        let mut ctx = PagedContext::new(ctx_id.clone(), d, &unique_globals, kv_heads, full_hd, content_dim);

        self.append_media_to_ctx(&mut ctx, media, true)?;
        let resp = ContextCreateResponse {
            context_id: ctx_id,
            total_tokens: ctx.total_tokens,
            num_blocks: ctx.blocks.len(),
            hot_tier_bytes: ctx.hot_tier_bytes(),
            cold_tier_bytes: ctx.cold_tier_bytes(),
            sliding_ring_bytes: ctx.sliding_ring_bytes(),
            ingest_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        self.contexts.insert(ctx);
        Ok(resp)
    }

    /// Append a new text/image/audio/video chunk into an existing `ContextHandle` (CoW fork + update).
    pub fn append_context(&self, context_id: &str, media: &MediaPayload) -> Result<ContextCreateResponse> {
        let t0 = Instant::now();
        let existing = self
            .contexts
            .get(context_id)
            .ok_or_else(|| anyhow!("Unknown context_id: {context_id}"))?;
        let mut forked = existing.fork_cow(context_id.to_string());
        self.append_media_to_ctx(&mut forked, media, false)?;
        let resp = ContextCreateResponse {
            context_id: context_id.to_string(),
            total_tokens: forked.total_tokens,
            num_blocks: forked.blocks.len(),
            hot_tier_bytes: forked.hot_tier_bytes(),
            cold_tier_bytes: forked.cold_tier_bytes(),
            sliding_ring_bytes: forked.sliding_ring_bytes(),
            ingest_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        self.contexts.insert(forked);
        Ok(resp)
    }

    fn append_media_to_ctx(&self, ctx: &mut PagedContext, media: &MediaPayload, prepend_bos: bool) -> Result<()> {
        let m = &self.model.manifest;
        let st = &m.special_tokens;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();

        let mut ids: Vec<u32> = if prepend_bos { vec![st.bos_token_id] } else { Vec::new() };
        let mut vision_spans = Vec::new();
        let mut audio_spans = Vec::new();
        let mut img_positions = Vec::new();
        let mut aud_positions = Vec::new();

        let img_patches = if let Some(ref b64) = media.image_base64 {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            let raw = decode_base64(b64)?;
            Some(load_and_patchify_image_bytes(&raw, media.vision_token_budget, vc.patch_size, vc.pooling_kernel_size)?)
        } else if let Some(ref p) = media.image_path {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            Some(load_and_patchify_image(p, media.vision_token_budget, vc.patch_size, vc.pooling_kernel_size)?)
        } else {
            None
        };

        if let Some(ref patches) = img_patches {
            ids.push(st.boi_token_id);
            let s = ids.len();
            for i in 0..patches.num_soft_tokens {
                img_positions.push(s + i);
                ids.push(st.image_token_id);
            }
            let e = ids.len();
            ids.push(st.eoi_token_id);
            vision_spans.push((s, e, 0.0f32, Some(0)));
        }

        let existing_vis_frames = ctx
            .blocks
            .iter()
            .filter(|b| b.modality == quartz_media::blocks::Modality::Vision)
            .count();
        let mut video_frame_patches: Vec<ImagePatchOutput> = Vec::new();
        let mut video_frame_positions: Vec<Vec<usize>> = Vec::new();
        if !media.video_frames_base64.is_empty() {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            for b64 in media.video_frames_base64.iter().take(media.video_max_frames.max(1)) {
                let raw = decode_base64(b64)?;
                video_frame_patches.push(load_and_patchify_image_bytes(
                    &raw,
                    media.video_token_budget,
                    vc.patch_size,
                    vc.pooling_kernel_size,
                )?);
            }
        } else if !media.video_frames.is_empty() {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            for p in media.video_frames.iter().take(media.video_max_frames.max(1)) {
                video_frame_patches.push(load_and_patchify_image(
                    p,
                    media.video_token_budget,
                    vc.patch_size,
                    vc.pooling_kernel_size,
                )?);
            }
        }
        if !video_frame_patches.is_empty() {
            let fps = media.video_fps.max(1e-3);
            for (fi, vp) in video_frame_patches.iter().enumerate() {
                let frame_idx = existing_vis_frames + fi;
                let t_sec = (frame_idx as f32) / fps;
                let ts_str = format!("[t={t_sec:.1}s]");
                ids.extend_from_slice(&encode_segment(&self.tokenizer, &ts_str)?);
                ids.push(st.boi_token_id);
                let s = ids.len();
                let mut fpos = Vec::with_capacity(vp.num_soft_tokens);
                for i in 0..vp.num_soft_tokens {
                    fpos.push(s + i);
                    ids.push(st.video_token_id);
                }
                let e = ids.len();
                ids.push(st.eoi_token_id);
                vision_spans.push((s, e, t_sec * 1000.0, Some(frame_idx)));
                video_frame_positions.push(fpos);
            }
        }

        let aud_mel = if let Some(ref b64) = media.audio_base64 {
            let raw = decode_base64(b64)?;
            let pcm = load_wav_16khz_mono_bytes(&raw, 120.0)?;
            Some(extract_mel_spectrogram(&pcm)?)
        } else if let Some(ref p) = media.audio_path {
            let pcm = load_wav_16khz_mono(p, 120.0)?;
            Some(extract_mel_spectrogram(&pcm)?)
        } else {
            None
        };

        if let Some(ref mel) = aud_mel {
            ids.push(st.boa_token_id);
            let s = ids.len();
            for i in 0..mel.num_soft_tokens {
                aud_positions.push(s + i);
                ids.push(st.audio_token_id);
            }
            let e = ids.len();
            ids.push(st.eoa_token_id);
            audio_spans.push((s, e, 0.0f32));
        }

        if let Some(ref txt) = media.text {
            let toks = encode_segment(&self.tokenizer, txt)?;
            ids.extend_from_slice(&toks);
        }
        if ids.is_empty() {
            ids.extend_from_slice(&encode_segment(&self.tokenizer, " ")?);
        }

        let mut llm_ids = ids.clone();
        for &pos in img_positions
            .iter()
            .chain(video_frame_positions.iter().flat_map(|v| v.iter()))
            .chain(aud_positions.iter())
        {
            llm_ids[pos] = st.pad_token_id;
        }
        let mut embeds = vec![0.0f32; llm_ids.len() * d];
        for (t, &tok_id) in llm_ids.iter().enumerate() {
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                tok_id as usize,
                embed_scale,
                &mut embeds[t * d..(t + 1) * d],
            )?;
        }
        if let Some(ref patches) = img_patches {
            let feats = vision::encode_image(self.backend.as_ref(), &self.model, patches)?;
            for (i, &pos) in img_positions.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
        }
        for (vp, fpos) in video_frame_patches.iter().zip(video_frame_positions.iter()) {
            let feats = vision::encode_image(self.backend.as_ref(), &self.model, vp)?;
            for (i, &pos) in fpos.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
        }
        if let Some(ref mel) = aud_mel {
            let feats = audio::encode_audio(self.backend.as_ref(), &self.model, mel)?;
            for (i, &pos) in aud_positions.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
        }

        let chunk_sz: usize = std::env::var("QUARTZ_INGEST_CHUNK")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&v| v >= 128)
            .unwrap_or(2048);

        if llm_ids.len() <= chunk_sz || !vision_spans.is_empty() || !audio_spans.is_empty() {
            let _ = ingest_chunk_into_context(
                self.backend.as_ref(),
                &self.model,
                ctx,
                &self.contexts.decode_lru,
                &llm_ids,
                &embeds,
                &vision_spans,
                &audio_spans,
            )?;
        } else {
            // Stream-linear O(1)-VRAM chunked ingest for long contexts (4K -> 1M+ tokens!)
            let mut off = 0usize;
            while off < llm_ids.len() {
                let end = (off + chunk_sz).min(llm_ids.len());
                let _ = ingest_chunk_into_context(
                    self.backend.as_ref(),
                    &self.model,
                    ctx,
                    &self.contexts.decode_lru,
                    &llm_ids[off..end],
                    &embeds[off * d..end * d],
                    &[],
                    &[],
                )?;
                off = end;
            }
        }
        Ok(())
    }

    pub fn delete_context(&self, context_id: &str) -> bool {
        self.contexts.remove(context_id)
    }

    /// System-1 Fast Path (`POST /v1/decide`):
    /// Never faults `lm_head`! Supports BOTH persistent `context_id` (two-tier sparse + looped core!)
    /// AND inline single-shot payloads (exact parity with `sift`!).
    pub fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        if let Some(ref cid) = req.context_id {
            let ctx = self
                .contexts
                .get(cid)
                .ok_or_else(|| anyhow!("Unknown context_id: {cid}"))?;
            return self.decide_on_context(req, &ctx);
        }
        let mode = req.readout.as_deref().unwrap_or("head");
        let can_logit = req.schema.len() == 1
            && matches!(req.schema[0].field_type.as_str(), "noul" | "choice" | "score")
            && (2..=12).contains(&req.schema[0].options.len())
            && req.media.image_path.is_none()
            && req.media.image_base64.is_none()
            && req.media.audio_path.is_none()
            && req.media.audio_base64.is_none()
            && req.media.video_path.is_none()
            && req.media.video_frames.is_empty();
        if (mode == "logit" || mode == "ensemble") && can_logit {
            // The final S1 readout (tied logits, or the head/logit blend) goes through the shared
            // threshold verifier exactly once, like the default head readout below.
            return decide_inline_readout(
                mode == "ensemble",
                req,
                || self.decide_inline(req),
                || self.decide_inline_logit_tied(req),
                |resp| self.apply_text_cascade(req, resp),
            );
        }
        let mut cached_vis_emb: Option<(Vec<f32>, usize)> = None;
        let has_img = req.media.image_path.is_some() || req.media.image_base64.is_some();
        let no_fast_box = std::env::var("QUARTZ_NO_FAST_BOX").ok().as_deref() == Some("1");
        let need_multi_pass_img = has_img
            && (req.box_cascade.unwrap_or(false)
                || req.box_zoom.unwrap_or(false)
                || req.box_tiled.unwrap_or(false));
        // Decode the input image ONCE in memory for multi-pass Box/Zoom/SoM/Tiled pipelines
        // (eliminates 2x-3x redundant JPEG/PNG/base64 decodes with 0% accuracy impact!).
        let decoded_img: Option<DecodedImage> = if need_multi_pass_img && !no_fast_box {
            if let Some(ref b64) = req.media.image_base64 {
                decode_base64(b64).and_then(|raw| decode_image_bytes(&raw)).ok()
            } else if let Some(ref p) = req.media.image_path {
                decode_image(p).ok()
            } else {
                None
            }
        } else {
            None
        };
        let initial_patches: Option<ImagePatchOutput> = if let (Some(img), Some(vc)) = (
            decoded_img.as_ref(),
            self.model.manifest.vision_config.as_ref(),
        ) {
            patchify_decoded_image(
                img,
                req.media.vision_token_budget,
                vc.patch_size,
                vc.pooling_kernel_size,
            )
            .ok()
        } else {
            None
        };
        let mut resp = if req.box_cascade.unwrap_or(false) && has_img {
            self.decide_inline_with_patches(req, initial_patches, Some(&mut cached_vis_emb))?
        } else if initial_patches.is_some() {
            self.decide_inline_with_patches(req, initial_patches, None)?
        } else {
            self.decide_inline(req)?
        };

        // Optional 2x2 overlapping quadrant high-res tiling (4x effective pixel resolution!)
        if req.box_tiled.unwrap_or(false) && has_img {
            if let Some(vc) = self.model.manifest.vision_config.as_ref() {
                let tile_budget = req.media.vision_token_budget.clamp(280, 560);
                let quadrants: [[f32; 4]; 4] = [
                    [0.00, 0.00, 0.58, 0.58],
                    [0.42, 0.00, 1.00, 0.58],
                    [0.00, 0.42, 0.58, 1.00],
                    [0.42, 0.42, 1.00, 1.00],
                ];
                let box_fields: Vec<SchemaFieldRequest> =
                    req.schema.iter().filter(|f| f.field_type == "box").cloned().collect();
                if !box_fields.is_empty() {
                    let mut best_per_field: BTreeMap<String, (f32, [f32; 4], f32, Option<f32>)> =
                        BTreeMap::new();
                    // Seed with full-frame pass score
                    for fld in &box_fields {
                        if let Some(FieldDecisionOutput::Box {
                            present_prob,
                            iou_conf,
                            box_xyxy,
                            ..
                        }) = resp.decisions.get(&fld.id)
                        {
                            let sc = present_prob * (0.25 + iou_conf.unwrap_or(0.3));
                            best_per_field.insert(fld.id.clone(), (sc, *box_xyxy, *present_prob, *iou_conf));
                        }
                    }
                    for qrect in quadrants {
                        let cropped = if let Some(ref b64) = req.media.image_base64 {
                            decode_base64(b64).and_then(|raw| {
                                crop_and_patchify_image_bytes(
                                    &raw,
                                    qrect,
                                    tile_budget,
                                    vc.patch_size,
                                    vc.pooling_kernel_size,
                                )
                            })
                        } else if let Some(ref p) = req.media.image_path {
                            crop_and_patchify_image(
                                p,
                                qrect,
                                tile_budget,
                                vc.patch_size,
                                vc.pooling_kernel_size,
                            )
                        } else {
                            continue;
                        };
                        if let Ok((t_patches, cbox)) = cropped {
                            let mut sub_req = req.clone();
                            sub_req.schema = box_fields.clone();
                            sub_req.box_zoom = Some(false);
                            sub_req.box_tiled = Some(false);
                            if let Ok(t_resp) = self.decide_inline_with_patches(&sub_req, Some(t_patches), None) {
                                resp.latency_ms += t_resp.latency_ms;
                                let cw = (cbox[2] - cbox[0]).max(1e-6);
                                let ch = (cbox[3] - cbox[1]).max(1e-6);
                                for fld in &box_fields {
                                    if let Some(FieldDecisionOutput::Box {
                                        present_prob: t_pres,
                                        iou_conf: t_iou,
                                        box_xyxy: t_box,
                                        ..
                                    }) = t_resp.decisions.get(&fld.id)
                                    {
                                        // Mild boost for well-interior tile predictions over coarse full-frame
                                        let sc = t_pres * (0.30 + t_iou.unwrap_or(0.3));
                                        let mapped = [
                                            (cbox[0] + t_box[0] * cw).clamp(0.0, 1.0),
                                            (cbox[1] + t_box[1] * ch).clamp(0.0, 1.0),
                                            (cbox[0] + t_box[2] * cw).clamp(0.0, 1.0),
                                            (cbox[1] + t_box[3] * ch).clamp(0.0, 1.0),
                                        ];
                                        let replace = best_per_field
                                            .get(&fld.id)
                                            .map(|prev| sc > prev.0)
                                            .unwrap_or(true);
                                        if replace {
                                            best_per_field.insert(fld.id.clone(), (sc, mapped, *t_pres, *t_iou));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (fid, (_, mapped, t_pres, t_iou)) in best_per_field {
                        if let Some(FieldDecisionOutput::Box {
                            present_prob,
                            iou_conf,
                            box_xyxy,
                            ..
                        }) = resp.decisions.get_mut(&fid)
                        {
                            *box_xyxy = mapped;
                            *present_prob = t_pres;
                            *iou_conf = t_iou;
                        }
                    }
                }
            }
        }

        // Adaptive 2-pass coarse-to-fine zoom for System-1 box (when box_cascade is off; when box_cascade is on, S2 performs native box_2d zoom!)
        if req.box_zoom.unwrap_or(false) && !req.box_cascade.unwrap_or(false) && has_img {
            let vc = self.model.manifest.vision_config.as_ref();
            if let Some(vc) = vc {
                let mut refined: Vec<(String, [f32; 4], f32, Option<f32>, f64)> = Vec::new();
                for fld in &req.schema {
                    if fld.field_type != "box" {
                        continue;
                    }
                    if let Some(FieldDecisionOutput::Box {
                        present_prob,
                        box_xyxy,
                        ..
                    }) = resp.decisions.get(&fld.id)
                    {
                        let bw = (box_xyxy[2] - box_xyxy[0]).max(0.0);
                        let bh = (box_xyxy[3] - box_xyxy[1]).max(0.0);
                        let area = bw * bh;
                        if *present_prob >= 0.35 && area > 1e-4 && area < 0.25 {
                            let cx = 0.5 * (box_xyxy[0] + box_xyxy[2]);
                            let cy = 0.5 * (box_xyxy[1] + box_xyxy[3]);
                            // Tighter zoom (~4.5x) for tiny objects/text strips (`area < 0.08`)
                            let min_half = if area < 0.08 { 0.11f32 } else { 0.16f32 };
                            let pad_mult = if area < 0.08 { 1.10f32 } else { 1.15f32 };
                            let half_w = (bw * pad_mult).max(min_half).min(0.5);
                            let half_h = (bh * pad_mult).max(min_half).min(0.5);
                            let zoom_budget = if area < 0.08 {
                                req.media.vision_token_budget.clamp(280, 560)
                            } else {
                                req.media.vision_token_budget.clamp(140, 280)
                            };
                            let crop_req = [
                                (cx - half_w).clamp(0.0, 1.0 - 2.0 * half_w).clamp(0.0, 1.0),
                                (cy - half_h).clamp(0.0, 1.0 - 2.0 * half_h).clamp(0.0, 1.0),
                                (cx + half_w).clamp(2.0 * half_w, 1.0).clamp(0.0, 1.0),
                                (cy + half_h).clamp(2.0 * half_h, 1.0).clamp(0.0, 1.0),
                            ];
                            let cropped = if let Some(ref b64) = req.media.image_base64 {
                                decode_base64(b64).and_then(|raw| {
                                    crop_and_patchify_image_bytes(
                                        &raw,
                                        crop_req,
                                        zoom_budget,
                                        vc.patch_size,
                                        vc.pooling_kernel_size,
                                    )
                                })
                            } else if let Some(ref p) = req.media.image_path {
                                crop_and_patchify_image(
                                    p,
                                    crop_req,
                                    zoom_budget,
                                    vc.patch_size,
                                    vc.pooling_kernel_size,
                                )
                            } else {
                                continue;
                            };
                            if let Ok((z_patches, cbox)) = cropped {
                                let mut sub_req = req.clone();
                                sub_req.schema = vec![fld.clone()];
                                sub_req.box_zoom = Some(false);
                                sub_req.box_tiled = Some(false);
                                if let Ok(z_resp) = self.decide_inline_with_patches(&sub_req, Some(z_patches), None) {
                                    if let Some(FieldDecisionOutput::Box {
                                        present_prob: z_pres,
                                        iou_conf: z_iou,
                                        box_xyxy: z_box,
                                        ..
                                    }) = z_resp.decisions.get(&fld.id)
                                    {
                                        if *z_pres >= 0.40 {
                                            let cw = (cbox[2] - cbox[0]).max(1e-6);
                                            let ch = (cbox[3] - cbox[1]).max(1e-6);
                                            let mapped = [
                                                (cbox[0] + z_box[0] * cw).clamp(0.0, 1.0),
                                                (cbox[1] + z_box[1] * ch).clamp(0.0, 1.0),
                                                (cbox[0] + z_box[2] * cw).clamp(0.0, 1.0),
                                                (cbox[1] + z_box[3] * ch).clamp(0.0, 1.0),
                                            ];
                                            refined.push((fld.id.clone(), mapped, *z_pres, *z_iou, z_resp.latency_ms));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (fid, mapped, z_pres, z_iou, z_ms) in refined {
                    resp.latency_ms += z_ms;
                    if let Some(FieldDecisionOutput::Box {
                        present_prob,
                        iou_conf,
                        box_xyxy,
                        ..
                    }) = resp.decisions.get_mut(&fid)
                    {
                        *box_xyxy = mapped;
                        *present_prob = present_prob.max(z_pres);
                        if let Some(zi) = z_iou {
                            *iou_conf = Some(iou_conf.map(|old| 0.5 * old + 0.5 * zi).unwrap_or(zi));
                        }
                    }
                }
            }
        }

        // Native System-1 -> System-2 Multimodal Vision Box Cascade (`box_2d` in 0..1000 via the SAME Gemma 4 model!)
        if req.box_cascade.unwrap_or(false) && has_img {
            let s2_thresh = req.cascade_conf_threshold.unwrap_or(0.95);
            let s2_budget = req.media.vision_token_budget.max(560);
            let use_wbf = std::env::var("QUARTZ_BOX_WBF").map(|v| v == "1").unwrap_or(false);
            let use_vis_cot = std::env::var("QUARTZ_BOX_VISUAL_COT").map(|v| v == "1").unwrap_or(false);
            // Default-ON (Exp #5C + Grand Vision D winner: +0.56..+1.25 BoxIntel, +1.9..+7.1 Cal @ 606ms p50!)
            let use_som_verify = std::env::var("QUARTZ_BOX_SOM_VERIFY").map(|v| v != "0").unwrap_or(true);
            let use_vis_moe = std::env::var("QUARTZ_VISION_MOE_LORA").map(|v| v == "1").unwrap_or(false);
            let mut s2_updates: Vec<(String, [f32; 4], f32, f64)> = Vec::new();
            for fld in &req.schema {
                if fld.field_type != "box" {
                    continue;
                }
                if let Some(FieldDecisionOutput::Box {
                    present_prob,
                    iou_conf,
                    box_xyxy,
                    ..
                }) = resp.decisions.get(&fld.id)
                {
                    let conf = iou_conf.unwrap_or(*present_prob);
                    if conf < s2_thresh {
                        let reuse = if s2_budget == req.media.vision_token_budget {
                            cached_vis_emb.as_ref().map(|(v, n)| (v.as_slice(), *n))
                        } else {
                            None
                        };
                        // Experiment #6A: Zero-cost Vision Micro-LoRA Domain Router (< 0.05 ms, 0 ms CUDA-Graph swap!)
                        let moe_lora: Option<Option<&str>> = if use_vis_moe {
                            let ql = fld.question.to_ascii_lowercase();
                            let is_ui = [
                                "button", "icon", "menu", "tab ", "checkbox", "click", "toolbar", "settings",
                                "search bar", "window", "file named", "dialog", "sidebar", "nav", "link",
                                "switch", "toggle", "scroll", "dropdown", "close", "minimize", "folder",
                                "app ", "widget", "checkbox", "radio", "slider", "input", "textbox", "badge",
                                "notification", "bookmark", "download", "upload", "share", "filter", "sort",
                            ]
                            .iter()
                            .any(|k| ql.contains(k));
                            let is_doc = [
                                "table", "caption", "footnote", "header", "footer", "paragraph", "title",
                                "subtotal", "total", "invoice", "receipt", "transaction", "row for", "column",
                                "section", "figure", "entry", "price", "signature", "page ", "clause", "line item",
                                "balance", "amount", "statement", "form ", "field ",
                            ]
                            .iter()
                            .any(|k| ql.contains(k));
                            if is_ui {
                                // Preserve untouched frozen Gemma 4 native UI grounding (66.84 / 78%)!
                                Some(None)
                            } else if is_doc {
                                if self.loras.contains_key("box_doc") {
                                    Some(Some("box_doc"))
                                } else if self.loras.contains_key("box_specialist") {
                                    Some(Some("box_specialist"))
                                } else {
                                    Some(None)
                                }
                            } else if self.loras.contains_key("box_photo") {
                                Some(Some("box_photo"))
                            } else if self.loras.contains_key("box_specialist") {
                                Some(Some("box_specialist"))
                            } else {
                                Some(None)
                            }
                        } else {
                            None
                        };
                        let do_cot = use_vis_cot && conf < 0.42;
                        let first_res = self.run_multimodal_box_s2(req, &fld.question, s2_budget, reuse, None, moe_lora, do_cot);
                        let first_res = match first_res {
                            Ok(None) if do_cot => {
                                // Clean fallback to fast direct JSON prefill if Spatial CoT failed to emit JSON
                                self.run_multimodal_box_s2(req, &fld.question, s2_budget, reuse, None, moe_lora, false)
                            }
                            other => other,
                        };
                        match first_res {
                            Ok(Some((mut s2_box, mut s2_ms))) => {
                                let s2_coarse = s2_box;
                                let mut zoom_agree: Option<f32> = None;
                                let s1_s2_coarse_iou = box_iou_xyxy(*box_xyxy, s2_coarse);
                                let zoom_budget = if !no_fast_box {
                                    std::env::var("QUARTZ_BOX_ZOOM_BUDGET")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .unwrap_or(560)
                                } else {
                                    560
                                };
                                // S2 Coarse-to-Fine Crop Zoom for tiny/dense targets (UI icons, doc fields, small objects!)
                                if req.box_zoom.unwrap_or(false) {
                                    if let Some(vc) = self.model.manifest.vision_config.as_ref() {
                                        let bw = (s2_box[2] - s2_box[0]).max(0.0);
                                        let bh = (s2_box[3] - s2_box[1]).max(0.0);
                                        let area = bw * bh;
                                        // Skip redundant Pass-3 S2 Zoom when S1 and S2 coarse already strongly agree
                                        // on a non-tiny box (preserves crisp 560-tok zoom on all tiny/disagreeing targets!).
                                        let skip_zoom_strong_agree = !no_fast_box
                                            && ((area >= 0.02 && s1_s2_coarse_iou >= 0.48)
                                                || s1_s2_coarse_iou >= 0.65);
                                        if area > 1e-4 && area < 0.14 && !skip_zoom_strong_agree {
                                            let cx = 0.5 * (s2_box[0] + s2_box[2]);
                                            let cy = 0.5 * (s2_box[1] + s2_box[3]);
                                            let half_w = (bw * 2.4).clamp(0.18, 0.36);
                                            let half_h = (bh * 2.4).clamp(0.18, 0.36);
                                            let mut x0 = (cx - half_w).max(0.0);
                                            let mut y0 = (cy - half_h).max(0.0);
                                            let x1 = (x0 + 2.0 * half_w).min(1.0);
                                            let y1 = (y0 + 2.0 * half_h).min(1.0);
                                            x0 = (x1 - 2.0 * half_w).max(0.0);
                                            y0 = (y1 - 2.0 * half_h).max(0.0);
                                            let crop_req = [x0, y0, x1, y1];
                                            let cropped = if let Some(ref img) = decoded_img {
                                                crop_decoded_image_and_patchify(
                                                    img,
                                                    crop_req,
                                                    zoom_budget,
                                                    vc.patch_size,
                                                    vc.pooling_kernel_size,
                                                )
                                            } else if let Some(ref b64) = req.media.image_base64 {
                                                decode_base64(b64).and_then(|raw| {
                                                    crop_and_patchify_image_bytes(
                                                        &raw,
                                                        crop_req,
                                                        zoom_budget,
                                                        vc.patch_size,
                                                        vc.pooling_kernel_size,
                                                    )
                                                })
                                            } else if let Some(ref p) = req.media.image_path {
                                                crop_and_patchify_image(
                                                    p,
                                                    crop_req,
                                                    zoom_budget,
                                                    vc.patch_size,
                                                    vc.pooling_kernel_size,
                                                )
                                            } else {
                                                Err(anyhow!("no image"))
                                            };
                                            if let Ok((z_patches, cbox)) = cropped {
                                                if let Ok(Some((z_box, z_ms))) = self.run_multimodal_box_s2(
                                                    req,
                                                    &fld.question,
                                                    zoom_budget,
                                                    None,
                                                    Some(&z_patches),
                                                    moe_lora,
                                                    false,
                                                ) {
                                                    s2_ms += z_ms;
                                                    let cw = (cbox[2] - cbox[0]).max(1e-6);
                                                    let ch = (cbox[3] - cbox[1]).max(1e-6);
                                                    let mapped = [
                                                        (cbox[0] + z_box[0] * cw).clamp(0.0, 1.0),
                                                        (cbox[1] + z_box[1] * ch).clamp(0.0, 1.0),
                                                        (cbox[0] + z_box[2] * cw).clamp(0.0, 1.0),
                                                        (cbox[1] + z_box[3] * ch).clamp(0.0, 1.0),
                                                    ];
                                                    let z_iou = box_iou_xyxy(mapped, s2_coarse);
                                                    if z_iou >= 0.15 {
                                                        if use_wbf {
                                                            // Experiment #5A: Multi-View Weighted Box Fusion (WBF)
                                                            let s1_iou = box_iou_xyxy(*box_xyxy, mapped);
                                                            let (w_z, w_c, w_s1) = if s1_iou >= 0.35 {
                                                                (0.58f32, 0.32f32, 0.10f32)
                                                            } else {
                                                                (0.65f32, 0.35f32, 0.0f32)
                                                            };
                                                            s2_box = [
                                                                (w_z * mapped[0] + w_c * s2_coarse[0] + w_s1 * box_xyxy[0]).clamp(0.0, 1.0),
                                                                (w_z * mapped[1] + w_c * s2_coarse[1] + w_s1 * box_xyxy[1]).clamp(0.0, 1.0),
                                                                (w_z * mapped[2] + w_c * s2_coarse[2] + w_s1 * box_xyxy[2]).clamp(0.0, 1.0),
                                                                (w_z * mapped[3] + w_c * s2_coarse[3] + w_s1 * box_xyxy[3]).clamp(0.0, 1.0),
                                                            ];
                                                        } else {
                                                            s2_box = mapped;
                                                        }
                                                        zoom_agree = Some(z_iou);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                // Experiment #5A (View-2 Base Consensus): on strong S1<->S2 disagreement with LoRA active,
                                // run 1 fast (~100ms, reused vis_emb!) base-v8 second opinion and fuse agreeing consensus!
                                if use_wbf && box_iou_xyxy(*box_xyxy, s2_box) < 0.25 && self.loras.contains_key("box_specialist") && moe_lora != Some(None) {
                                    if let Ok(Some((b_box, b_ms))) = self.run_multimodal_box_s2(req, &fld.question, s2_budget, reuse, None, Some(None), false) {
                                        s2_ms += b_ms;
                                        let bs2 = box_iou_xyxy(b_box, s2_box);
                                        let bs1 = box_iou_xyxy(b_box, *box_xyxy);
                                        if bs2 >= 0.40 {
                                            s2_box = [
                                                (0.60 * s2_box[0] + 0.40 * b_box[0]).clamp(0.0, 1.0),
                                                (0.60 * s2_box[1] + 0.40 * b_box[1]).clamp(0.0, 1.0),
                                                (0.60 * s2_box[2] + 0.40 * b_box[2]).clamp(0.0, 1.0),
                                                (0.60 * s2_box[3] + 0.40 * b_box[3]).clamp(0.0, 1.0),
                                            ];
                                        } else if bs1 >= 0.50 && box_iou_xyxy(*box_xyxy, s2_box) < 0.15 {
                                            s2_box = [
                                                (0.65 * b_box[0] + 0.35 * box_xyxy[0]).clamp(0.0, 1.0),
                                                (0.65 * b_box[1] + 0.35 * box_xyxy[1]).clamp(0.0, 1.0),
                                                (0.65 * b_box[2] + 0.35 * box_xyxy[2]).clamp(0.0, 1.0),
                                                (0.65 * b_box[3] + 0.35 * box_xyxy[3]).clamp(0.0, 1.0),
                                            ];
                                        }
                                    }
                                }
                                // Experiment #5C (Conditional Perception Crop Verifier): if S1 & S2 strongly disagree
                                // AND S2 zoom consistency is weak AND S1 is a credible candidate, verify S1 via a zoomed crop!
                                let som_credible = no_fast_box || *present_prob >= 0.50;
                                if use_som_verify
                                    && som_credible
                                    && req.box_zoom.unwrap_or(false)
                                    && box_iou_xyxy(*box_xyxy, s2_box) < 0.25
                                    && zoom_agree.unwrap_or(0.0) < 0.45
                                {
                                    if let Some(vc) = self.model.manifest.vision_config.as_ref() {
                                        let s1w = (box_xyxy[2] - box_xyxy[0]).max(0.0);
                                        let s1h = (box_xyxy[3] - box_xyxy[1]).max(0.0);
                                        let s1a = s1w * s1h;
                                        let min_s1a = if no_fast_box { 1e-4 } else { 0.0015 };
                                        if s1a > min_s1a && s1a < 0.30 {
                                            let cx = 0.5 * (box_xyxy[0] + box_xyxy[2]);
                                            let cy = 0.5 * (box_xyxy[1] + box_xyxy[3]);
                                            let hw = (s1w * 2.2).clamp(0.18, 0.40);
                                            let hh = (s1h * 2.2).clamp(0.18, 0.40);
                                            let mut x0 = (cx - hw).max(0.0);
                                            let mut y0 = (cy - hh).max(0.0);
                                            let x1 = (x0 + 2.0 * hw).min(1.0);
                                            let y1 = (y0 + 2.0 * hh).min(1.0);
                                            x0 = (x1 - 2.0 * hw).max(0.0);
                                            y0 = (y1 - 2.0 * hh).max(0.0);
                                            let crop_req = [x0, y0, x1, y1];
                                            let cropped = if let Some(ref img) = decoded_img {
                                                crop_decoded_image_and_patchify(img, crop_req, zoom_budget, vc.patch_size, vc.pooling_kernel_size)
                                            } else if let Some(ref b64) = req.media.image_base64 {
                                                decode_base64(b64).and_then(|raw| crop_and_patchify_image_bytes(&raw, crop_req, zoom_budget, vc.patch_size, vc.pooling_kernel_size))
                                            } else if let Some(ref p) = req.media.image_path {
                                                crop_and_patchify_image(p, crop_req, zoom_budget, vc.patch_size, vc.pooling_kernel_size)
                                            } else {
                                                Err(anyhow!("no image"))
                                            };
                                            if let Ok((z_patches, cbox)) = cropped {
                                                if let Ok(Some((z_box, z_ms))) = self.run_multimodal_box_s2(req, &fld.question, zoom_budget, None, Some(&z_patches), moe_lora, false) {
                                                    s2_ms += z_ms;
                                                    let cw = (cbox[2] - cbox[0]).max(1e-6);
                                                    let ch = (cbox[3] - cbox[1]).max(1e-6);
                                                    let s1_mapped = [
                                                        (cbox[0] + z_box[0] * cw).clamp(0.0, 1.0),
                                                        (cbox[1] + z_box[1] * ch).clamp(0.0, 1.0),
                                                        (cbox[0] + z_box[2] * cw).clamp(0.0, 1.0),
                                                        (cbox[1] + z_box[3] * ch).clamp(0.0, 1.0),
                                                    ];
                                                    let s1_z_iou = box_iou_xyxy(s1_mapped, *box_xyxy);
                                                    if s1_z_iou >= 0.45 && s1_z_iou > zoom_agree.unwrap_or(0.0) + 0.15 {
                                                        s2_box = s1_mapped;
                                                        zoom_agree = Some(s1_z_iou);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let agree = box_iou_xyxy(*box_xyxy, s2_box);
                                let eff_agree = match zoom_agree {
                                    Some(za) => 0.65 * agree + 0.35 * za,
                                    None => agree,
                                };
                                let has_box_lora = self.loras.contains_key("box_specialist");
                                let cal_iou = if has_box_lora {
                                    (0.44 + 0.48 * eff_agree).clamp(0.28, 0.94)
                                } else {
                                    (0.26 + 0.62 * eff_agree).clamp(0.15, 0.92)
                                };
                                s2_updates.push((fld.id.clone(), s2_box, cal_iou, s2_ms));
                            }
                            Err(e) if std::env::var("QUARTZ_DEBUG_BOX_S2").map(|v| v == "1").unwrap_or(false) => {
                                eprintln!("[BOX_S2 ERR] {}", e);
                            }
                            _ => {}
                        }
                    }
                }
            }
            for (fid, s2_box, cal_iou, s2_ms) in s2_updates {
                resp.latency_ms += s2_ms;
                resp.cascade_escalated = true;
                resp.lm_head_faulted = self.model.is_lm_head_loaded();
                if let Some(FieldDecisionOutput::Box {
                    present_prob,
                    iou_conf,
                    box_xyxy,
                    ..
                }) = resp.decisions.get_mut(&fid)
                {
                    *box_xyxy = s2_box;
                    *present_prob = present_prob.max(0.88);
                    *iou_conf = Some(cal_iou);
                }
            }
        }
        // Native Adaptive 2-Tier / 3-Tier Cascade (S1 -> Local S2 [<|think|> + Optional Deterministic Tools] -> Optional Tier-3 Remote/LAN!)
        self.apply_text_cascade(req, &mut resp)?;
        Ok(resp)
    }

    /// Returns true if a `/v1/decide` request is eligible for packed multi-request System-1 GPU prefill.
    pub fn is_s1_text_batchable(req: &DecisionRequest) -> bool {
        req.context_id.is_none()
            && req.readout.as_deref().unwrap_or("head") == "head"
            && req.media.image_path.is_none()
            && req.media.image_base64.is_none()
            && req.media.audio_path.is_none()
            && req.media.audio_base64.is_none()
            && req.media.video_path.is_none()
            && req.media.video_frames.is_empty()
            && req.media.video_frames_base64.is_empty()
            && !req.box_cascade.unwrap_or(false)
            && !req.box_zoom.unwrap_or(false)
            && !req.box_tiled.unwrap_or(false)
            && !req.schema.iter().any(|f| f.field_type == "box")
    }

    /// Packed micro-batched System-1 `/v1/decide` execution for `B = 1..=8` concurrent text requests.
    /// Reads the 4B/2B decoder weights ONCE across all `B` requests simultaneously using block-diagonal
    /// packed causal GQA (`run_gemma4_decoder_cuda_packed`), then runs the joint schema head per item.
    pub fn decide_batch(&self, reqs: &[DecisionRequest]) -> Vec<Result<DecisionResponse>> {
        if reqs.is_empty() {
            return Vec::new();
        }
        if reqs.len() == 1 {
            return vec![self.decide(&reqs[0])];
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.backend.as_cuda() {
            if reqs.iter().all(Self::is_s1_text_batchable) {
                match self.decide_text_batch_cuda(cuda, reqs) {
                    Ok(mut resps) => {
                        let mut out = Vec::with_capacity(resps.len());
                        for (req, mut resp) in reqs.iter().zip(resps.drain(..)) {
                            match self.apply_text_cascade(req, &mut resp) {
                                Ok(()) => out.push(Ok(resp)),
                                Err(e) => out.push(Err(e)),
                            }
                        }
                        return out;
                    }
                    Err(e) => {
                        eprintln!("[quartz-rt] decide_text_batch_cuda fallback to serial: {e}");
                    }
                }
            }
        }
        reqs.iter().map(|r| self.decide(r)).collect()
    }

    #[cfg(feature = "cuda")]
    fn decide_text_batch_cuda(
        &self,
        cuda: &quartz_kernels::cuda::CudaBackend,
        reqs: &[DecisionRequest],
    ) -> Result<Vec<DecisionResponse>> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let st = &m.special_tokens;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();
        let ponder_vec: Option<Vec<f32>> = if m.num_ponder_tokens > 0 && self.model.has_tensor("ponder_embeds") {
            Some(self.model.tensor_to_f32_vec("ponder_embeds")?)
        } else {
            None
        };

        struct PreparedItem {
            llm_ids: Vec<u32>,
            embeds: Vec<f32>,
            state_start: usize,
            state_end: usize,
            txt_tok_span: Option<(usize, usize)>,
            txt_char_offs: Vec<(usize, usize)>,
            question_spans: Vec<(usize, usize)>,
            option_spans: Vec<Vec<(usize, usize)>>,
            field_ids: Vec<String>,
            field_types: Vec<String>,
        }

        let mut prepared = Vec::with_capacity(reqs.len());
        for req in reqs {
            let mut p_ids = vec![st.bos_token_id];
            let state_start = p_ids.len();
            let mut txt_tok_span = None;
            let mut txt_char_offs = Vec::new();
            if let Some(ref txt) = req.media.text {
                let enc = self
                    .tokenizer
                    .encode(txt.as_str(), false)
                    .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;
                let toks = enc.get_ids();
                if !toks.is_empty() {
                    let ts = p_ids.len();
                    p_ids.extend_from_slice(toks);
                    txt_tok_span = Some((ts, p_ids.len()));
                    txt_char_offs = enc.get_offsets().to_vec();
                }
            }
            if p_ids.len() == state_start {
                p_ids.extend_from_slice(&encode_segment(&self.tokenizer, " ")?);
            }
            let mut ponder_pos = Vec::new();
            for _ in 0..m.num_ponder_tokens {
                ponder_pos.push(p_ids.len());
                p_ids.push(st.pad_token_id);
            }
            let state_end = p_ids.len();

            let mut question_spans = Vec::with_capacity(req.schema.len());
            let mut option_spans = Vec::with_capacity(req.schema.len());
            let mut field_ids = Vec::with_capacity(req.schema.len());
            let mut field_types = Vec::with_capacity(req.schema.len());
            for fld in &req.schema {
                p_ids.extend_from_slice(&self.q_prefix_ids);
                let qs = p_ids.len();
                let q_toks = encode_segment(&self.tokenizer, &fld.question)?;
                if q_toks.is_empty() {
                    p_ids.push(st.pad_token_id);
                } else {
                    p_ids.extend_from_slice(&q_toks);
                }
                question_spans.push((qs, p_ids.len()));
                field_ids.push(fld.id.clone());
                field_types.push(fld.field_type.clone());

                let mut f_opts = Vec::with_capacity(fld.options.len());
                for opt in &fld.options {
                    p_ids.extend_from_slice(&self.opt_prefix_ids);
                    let os = p_ids.len();
                    let o_toks = encode_segment(&self.tokenizer, opt)?;
                    if o_toks.is_empty() {
                        p_ids.push(st.pad_token_id);
                    } else {
                        p_ids.extend_from_slice(&o_toks);
                    }
                    f_opts.push((os, p_ids.len()));
                }
                option_spans.push(f_opts);
            }

            let mut embeds = vec![0.0f32; p_ids.len() * d];
            for (t, &tok_id) in p_ids.iter().enumerate() {
                self.model.gather_row_f32(
                    "backbone.language_model.embed_tokens.weight",
                    tok_id as usize,
                    embed_scale,
                    &mut embeds[t * d..(t + 1) * d],
                )?;
            }
            if let Some(ref ponder) = ponder_vec {
                for (k, &pos) in ponder_pos.iter().enumerate() {
                    embeds[pos * d..(pos + 1) * d].copy_from_slice(&ponder[k * d..(k + 1) * d]);
                }
            }
            prepared.push(PreparedItem {
                llm_ids: p_ids,
                embeds,
                state_start,
                state_end,
                txt_tok_span,
                txt_char_offs,
                question_spans,
                option_spans,
                field_ids,
                field_types,
            });
        }

        let t_prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_dec0 = Instant::now();
        let id_slices: Vec<&[u32]> = prepared.iter().map(|p| p.llm_ids.as_slice()).collect();
        let emb_slices: Vec<&[f32]> = prepared.iter().map(|p| p.embeds.as_slice()).collect();
        let hiddens = cuda_decoder::run_gemma4_decoder_cuda_packed(
            cuda,
            &self.model,
            &id_slices,
            &emb_slices,
        )?;
        let t_dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

        let t_head0 = Instant::now();
        let can_batch_head = prepared.iter().all(|p| {
            p.field_types
                .iter()
                .all(|ft| matches!(ft.as_str(), "noul" | "choice" | "predicate" | "score"))
        });
        let all_head_outs: Vec<Vec<HeadFieldOutput>> = if can_batch_head {
            let head_items: Vec<TextBatchHeadItem<'_>> = reqs
                .iter()
                .zip(prepared.iter())
                .zip(hiddens.iter())
                .map(|((req, prep), hidden)| TextBatchHeadItem {
                    hidden,
                    state_span: (prep.state_start, prep.state_end),
                    question_spans: &prep.question_spans,
                    option_spans: &prep.option_spans,
                    field_ids: &prep.field_ids,
                    field_types: &prep.field_types,
                    decision_temp_override: req.decision_temperature,
                })
                .collect();
            run_joint_schema_head_text_batch(self.backend.as_ref(), &self.model, &head_items)?
        } else {
            let mut per = Vec::with_capacity(reqs.len());
            for ((req, prep), hidden) in reqs.iter().zip(prepared.iter()).zip(hiddens.iter()) {
                per.push(run_joint_schema_head(
                    self.backend.as_ref(),
                    &self.model,
                    hidden,
                    (prep.state_start, prep.state_end),
                    None,
                    &[],
                    None,
                    None,
                    prep.txt_tok_span,
                    &prep.question_spans,
                    &prep.option_spans,
                    &prep.field_ids,
                    &prep.field_types,
                    req.decision_temperature,
                    None,
                )?);
            }
            per
        };
        let mut out = Vec::with_capacity(reqs.len());
        for ((req, prep), head_out) in reqs.iter().zip(prepared.iter()).zip(all_head_outs.iter()) {
            out.push(self.format_decision_response(
                req,
                t0,
                prep.llm_ids.len(),
                false,
                1,
                Vec::new(),
                head_out,
                None,
                &prep.txt_char_offs,
                req.media.text.as_deref(),
            ));
        }
        let t_head_ms = t_head0.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("QUARTZ_DEBUG_S1_BATCH").is_some() {
            let tot_toks: usize = prepared.iter().map(|p| p.llm_ids.len()).sum();
            eprintln!(
                "[S1_BATCH_TIMING] b={} toks={} prep={t_prep_ms:.1}ms dec={t_dec_ms:.1}ms head={t_head_ms:.1}ms total={:.1}ms",
                reqs.len(),
                tot_toks,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(out)
    }

    fn apply_text_cascade(&self, req: &DecisionRequest, resp: &mut DecisionResponse) -> Result<()> {
        if let Some(thresh) = req.cascade_conf_threshold {
            if thresh > 0.0 {
                let use_tools = req.cascade_tools.unwrap_or(false);
                let tier3_url = req.cascade_tier3_url.as_deref().filter(|s| !s.trim().is_empty());
                let tier3_model = req.cascade_tier3_model.as_deref().unwrap_or("qwen3.8");
                let tier3_key_env = std::env::var("OPENAI_API_KEY").ok();
                let tier3_key = req.cascade_tier3_api_key.as_deref().or(tier3_key_env.as_deref());
                let tier3_thresh = req.cascade_tier3_threshold.unwrap_or(0.45);
                let mut reasonings: Vec<String> = Vec::new();
                for (fld, s1_conf, s1_best) in text_cascade_targets(req, resp) {
                    let mut prompt = String::new();
                    if let Some(ref txt) = req.media.text {
                        if req.context_id.is_none() && !txt.is_empty() {
                            prompt.push_str("Context:\n");
                            prompt.push_str(txt);
                            prompt.push_str("\n\n");
                        }
                    }
                    prompt.push_str("Question: ");
                    prompt.push_str(&fld.question);
                    prompt.push_str("\n\nValid choices:\n");
                    for opt in &fld.options {
                        prompt.push_str("- ");
                        prompt.push_str(opt);
                        prompt.push('\n');
                    }
                    // Inject exact zero-latency Gregorian calendar / interval facts on concise numeric/temporal prompts
                    // (skip on huge >4KB prose/policy contracts so irrelevant effective dates don't clutter policy logic!)
                    if use_tools && prompt.len() < 4000 {
                        if let Some(facts) = tools::precompute_context_facts(&prompt) {
                            prompt.push_str("\nVerified Deterministic Facts:\n");
                            prompt.push_str(&facts);
                            prompt.push('\n');
                        }
                    }
                    let use_retool = std::env::var("QUARTZ_CASCADE_RETOOL").map(|v| v == "1").unwrap_or(false);
                    let use_wait_forcing = std::env::var("QUARTZ_CASCADE_WAIT_FORCING").map(|v| v == "1").unwrap_or(false);
                    let use_text_moe = match std::env::var("QUARTZ_TEXT_MOE_LORA").ok().as_deref() {
                        Some("0" | "false" | "off") => false,
                        Some("1" | "true" | "on") => true,
                        _ => self.loras.contains_key("hard_reason") && self.loras.contains_key("hard_reason_math"),
                    };
                    let deepconf_b: usize = std::env::var("QUARTZ_CASCADE_DEEPCONF_B")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0)
                        .min(8);

                    // Only offer calc/calendar tool syntax on concise date/interval/currency arithmetic queries
                    // (avoid distracting long_policy prose or native <|think|> probability reasoning!)
                    let full_low_for_cue = prompt.to_ascii_lowercase();
                    let digit_cnt = full_low_for_cue.bytes().filter(|b| b.is_ascii_digit()).count();
                    let has_num_cue = use_tools && prompt.len() < 3500 && digit_cnt >= 4 && [
                        "date", "hour", "minute", "utc", "tz", "usd", "$", "prorat", "interest",
                        "discount", "deadline", "schedule", "tax", "business day", "weekday", "overlap",
                    ]
                    .iter()
                    .any(|k| full_low_for_cue.contains(k));
                    let has_retool_cue = use_retool && prompt.len() < 4200 && digit_cnt >= 4 && [
                        "date", "hour", "minute", "utc", "tz", "usd", "$", "prorat", "interest",
                        "discount", "deadline", "schedule", "tax", "business day", "weekday", "overlap",
                        "budget", "score", "weight", "sla", "vendor", "cost", "rate", "percent", "%", "ratio",
                    ]
                    .iter()
                    .any(|k| full_low_for_cue.contains(k));

                    if has_retool_cue {
                        prompt.push_str(
                            "\nThink step-by-step concisely. Whenever exact date/business-day arithmetic, timezone math, overlapping intervals, taxes/FX, or weighted multi-criteria scoring is needed, write a short ```python ... ``` block (using only standard math/datetime/fractions/decimal/statistics and print() the key numbers) to verify your math deterministically.\n\
                             Then end with a single line: FINAL: <exact choice label>",
                        );
                    } else if has_num_cue {
                        prompt.push_str(
                            "\nThink step-by-step concisely. If exact arithmetic, probability, dates, business days, timezones, or overlapping intervals are needed, you may emit lines of the form:\n\
                             TOOL: calc(expr) | bayes(p_h, p_eh, p_enh) | comb(n, k) | compound(p, r_pct, n) | solve_linear(a, b, c) | stats(v1, ...) | bdays(YYYY-MM-DD, YYYY-MM-DD) | add_bdays(YYYY-MM-DD, n) | days_between(d1, d2) | add_days(d, n) | weekday(d) | tz_diff_min(\"YYYY-MM-DD HH:MM\", off1_h, \"YYYY-MM-DD HH:MM\", off2_h) | merge_minutes(\"HH:MM-HH:MM\", ...)\n\
                             Then end with a single line: FINAL: <exact choice label>",
                        );
                    } else {
                        prompt.push_str(
                            "\nThink step-by-step concisely (verify any dates, arithmetic, exceptions, or overrides), \
                             then end your response with a single line: FINAL: <exact choice label>",
                        );
                    }
                    // Experiment #6B: Zero-cost Text Micro-LoRA Domain Router
                    let hard_lora = if use_text_moe {
                        let is_num_or_trade = prompt.len() < 4200 && digit_cnt >= 6 && [
                            "date", "hour", "minute", "utc", "tz", "usd", "$", "business day", "weekday",
                            "overlap", "tax", "prorat", "interest", "budget", "vendor", "weight", "score",
                        ]
                        .iter()
                        .any(|k| full_low_for_cue.contains(k));
                        if is_num_or_trade {
                            if self.loras.contains_key("hard_reason_math") {
                                Some("hard_reason_math".to_string())
                            } else {
                                None
                            }
                        } else if self.loras.contains_key("hard_reason") {
                            Some("hard_reason".to_string())
                        } else {
                            None
                        }
                    } else if self.loras.contains_key("hard_reason") {
                        Some("hard_reason".to_string())
                    } else {
                        None
                    };

                    let chat_req = req.initial_verification_chat(prompt.clone(), hard_lora.clone());

                    // Experiment #1: DeepConf Parallel Thinking (`B = 2..=8` CUDA Graph + Early-Pruning + Confidence-Weighted Voting!)
                    #[allow(unused_mut)]
                    let mut deepconf_vote_probs: Option<std::collections::HashMap<String, f32>> = None;
                    #[allow(unused_mut)]
                    let mut deepconf_best_text: Option<String> = None;
                    #[cfg(feature = "cuda")]
                    if deepconf_b >= 2 && req.context_id.is_none() {
                        if let Some(cuda) = self.backend.as_cuda() {
                            let enable_thinking = matches!(
                                req.cascade_reasoning_effort.as_deref().map(|s| s.to_ascii_lowercase()).as_deref(),
                                Some("low" | "medium" | "high" | "on" | "true")
                            );
                            let formatted = if enable_thinking {
                                format!("<|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{prompt}<turn|>\n<|turn>model\n")
                            } else {
                                format!("<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|thought>\n<thought|>")
                            };
                            if let Ok(mut p_ids) = encode_segment(&self.tokenizer, &formatted) {
                                let bos = self.model.manifest.special_tokens.bos_token_id;
                                if p_ids.first().copied() != Some(bos) {
                                    p_ids.insert(0, bos);
                                }
                                let eos_id = self.model.manifest.special_tokens.eos_token_id;
                                let eot_id = self.tokenizer.token_to_id("<turn|>").unwrap_or(106);
                                let lora_ref = hard_lora.as_deref().and_then(|n| self.loras.get(n)).map(|a| a.as_ref());
                                if let Ok(dc_out) = crate::cuda_decode_session::run_batched_deepconf_cuda(
                                    cuda,
                                    &self.model,
                                    &p_ids,
                                    deepconf_b,
                                    chat_req.max_tokens.clamp(32, 1024),
                                    0.65,
                                    0.90,
                                    eos_id,
                                    eot_id,
                                    lora_ref,
                                ) {
                                    resp.latency_ms += dc_out.prefill_ms + dc_out.decode_ms;
                                    resp.lm_head_faulted = self.model.is_lm_head_loaded();
                                    resp.cascade_escalated = true;
                                    let mut votes: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
                                    let mut w_tot = 0.0f32;
                                    let mut best_w = -1.0f32;
                                    let mut best_txt = String::new();
                                    for (bi, br) in dc_out.branches.iter().enumerate() {
                                        if br.pruned_early {
                                            continue;
                                        }
                                        let mut txt = self.tokenizer.decode(&br.token_ids, true).unwrap_or_default();
                                        // Execute ReTool Python block on winning greedy/sampled branch if enabled!
                                        if has_retool_cue {
                                            if let Some((_code, py_out)) = tools::extract_and_run_retool_python(&txt) {
                                                let follow_p = format!(
                                                    "{prompt}\n\nPrior analysis:\n{txt}\n\nVerified Python Execution Output (exact):\n{py_out}\n\nUsing this exact Python output, give a brief 1-2 line verification and end with: FINAL: <exact choice label>"
                                                );
                                                let f_req = ChatCompletionRequest {
                                                    model: None,
                                                    context_id: None,
                                                    messages: vec![ChatMessage { role: "user".to_string(), content: follow_p }],
                                                    max_tokens: 180,
                                                    temperature: Some(0.0),
                                                    stream: false,
                                                    reasoning_effort: None,
                                                    use_mtp: true,
                                                    response_format: None,
                                                    lora_adapter: hard_lora.clone(),
                                                };
                                                if let Ok(t_res) = self.chat_complete(&f_req) {
                                                    resp.latency_ms += t_res.latency_ms;
                                                    txt.push_str("\n[ReTool]\n");
                                                    txt.push_str(&py_out);
                                                    txt.push('\n');
                                                    txt.push_str(&t_res.text);
                                                }
                                            }
                                        }
                                        let trunc = txt.starts_with("thought\n") && !txt.to_ascii_uppercase().contains("FINAL:");
                                        if trunc {
                                            continue;
                                        }
                                        if let Some(ch) = parse_cascade_choice(&txt, &fld.options) {
                                            // DeepConf bottom-10% confidence + Consilience temporal convergence (`tail - head`)!
                                            let conv = (br.tail_logprob - br.head_logprob).clamp(-0.6, 0.6);
                                            let score = (br.bottom10_win_logprob + 0.35 * conv).clamp(-4.0, 0.5).exp();
                                            let greedy_bonus = if bi == 0 { 1.15f32 } else { 1.0f32 };
                                            let w = score * greedy_bonus;
                                            *votes.entry(ch).or_insert(0.0) += w;
                                            w_tot += w;
                                            if w > best_w {
                                                best_w = w;
                                                best_txt = txt;
                                            }
                                        }
                                    }
                                    if w_tot > 1e-6 {
                                        for v in votes.values_mut() {
                                            *v /= w_tot;
                                        }
                                        deepconf_vote_probs = Some(votes);
                                        deepconf_best_text = Some(best_txt);
                                    }
                                }
                            }
                        }
                    }

                    if let Some(dc_probs) = deepconf_vote_probs {
                        let full_text = deepconf_best_text.unwrap_or_default();
                        let top_dc = dc_probs
                            .iter()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|(k, _)| k.clone());
                        let w_s2 = if req.cascade_reasoning_effort.is_some() { 0.74f32 } else { 0.52f32 };
                        let w_s1 = 1.0 - w_s2;
                        if let Some(s2_top) = top_dc {
                            match resp.decisions.get_mut(&fld.id) {
                                Some(FieldDecisionOutput::Categorical { decision, best_option, probs, confidence, needs_escalation, .. }) => {
                                    let mut sum_p = 0.0f32;
                                    for (k, v) in probs.iter_mut() {
                                        let p_dc = dc_probs.get(k).copied().unwrap_or(0.0);
                                        *v = w_s1 * *v + w_s2 * p_dc;
                                        sum_p += *v;
                                    }
                                    let inv = if sum_p > 1e-6 { 1.0 / sum_p } else { 1.0 };
                                    let mut top_k = s2_top;
                                    let mut top_v = -1.0f32;
                                    for (k, v) in probs.iter_mut() {
                                        *v *= inv;
                                        if *v > top_v { top_v = *v; top_k = k.clone(); }
                                    }
                                    *decision = top_k.clone();
                                    *best_option = top_k;
                                    *confidence = top_v;
                                    *needs_escalation = false;
                                }
                                Some(FieldDecisionOutput::Score { decision, best_option, expected_score, probs, confidence, needs_escalation, .. }) => {
                                    *expected_score = blend_score(
                                        &fld.options,
                                        probs,
                                        ScoreVerification::Votes(&dc_probs),
                                        w_s2,
                                    );
                                    let mut top_k = s2_top;
                                    let mut top_v = -1.0f32;
                                    for opt_lbl in &fld.options {
                                        if let Some(v) = probs.get(opt_lbl) {
                                            if *v > top_v { top_v = *v; top_k = opt_lbl.clone(); }
                                        }
                                    }
                                    *decision = top_k.clone();
                                    *best_option = top_k;
                                    *confidence = top_v;
                                    *needs_escalation = false;
                                }
                                _ => {}
                            }
                        }
                        reasonings.push(format!("[DeepConf-B{deepconf_b} {}: {}]", fld.id, full_text.chars().take(400).collect::<String>()));
                    } else if let Ok(c_res) = self.chat_complete(&chat_req) {
                        resp.latency_ms += c_res.latency_ms;
                        resp.lm_head_faulted = self.model.is_lm_head_loaded();
                        resp.cascade_escalated = true;
                        let mut full_text = c_res.text;
                        let draft_reasoning = c_res.reasoning_content;
                        // Experiment #3: ReTool Safe AST-Whitelisted Python Sandbox Execution Round
                        if has_retool_cue {
                            if let Some((_code, py_out)) = tools::extract_and_run_retool_python(&full_text) {
                                let mut follow_prompt = prompt.clone();
                                follow_prompt.push_str("\n\nPrior analysis:\n");
                                follow_prompt.push_str(&full_text);
                                follow_prompt.push_str("\n\nVerified Python Execution Output (exact):\n");
                                follow_prompt.push_str(&py_out);
                                follow_prompt.push_str("\n\nUsing these exact Python execution results, give a brief 1-2 line verification and end with: FINAL: <exact choice label>");
                                let follow_req = ChatCompletionRequest {
                                    model: None,
                                    context_id: req.context_id.clone(),
                                    messages: vec![ChatMessage {
                                        role: "user".to_string(),
                                        content: follow_prompt,
                                    }],
                                    max_tokens: 180,
                                    temperature: Some(0.0),
                                    stream: false,
                                    reasoning_effort: None,
                                    use_mtp: true,
                                    response_format: None,
                                    lora_adapter: hard_lora.clone(),
                                };
                                if let Ok(t_res) = self.chat_complete(&follow_req) {
                                    resp.latency_ms += t_res.latency_ms;
                                    full_text.push_str("\n[ReTool Python Output]\n");
                                    full_text.push_str(&py_out);
                                    full_text.push('\n');
                                    full_text.push_str(&t_res.text);
                                }
                            }
                        }
                        // Pure-Rust deterministic tool execution round (0 external deps, < 5 us eval!)
                        if use_tools {
                            let tool_hits = tools::extract_and_run_tools(&full_text);
                            if !tool_hits.is_empty() {
                                let mut tool_block = String::from("Verified Tool Results (exact):\n");
                                for (call, out) in &tool_hits {
                                    tool_block.push_str(&format!("- {call} => {out}\n"));
                                }
                                let mut follow_prompt = prompt.clone();
                                follow_prompt.push_str("\n\nPrior analysis:\n");
                                follow_prompt.push_str(&full_text);
                                follow_prompt.push_str("\n\n");
                                follow_prompt.push_str(&tool_block);
                                follow_prompt.push_str("\nUsing these exact tool results, give a brief 1-2 line verification and end with: FINAL: <exact choice label>");
                                let follow_req = ChatCompletionRequest {
                                    model: None,
                                    context_id: req.context_id.clone(),
                                    messages: vec![ChatMessage {
                                        role: "user".to_string(),
                                        content: follow_prompt,
                                    }],
                                    max_tokens: 160,
                                    temperature: Some(0.0),
                                    stream: false,
                                    reasoning_effort: None,
                                    use_mtp: true,
                                    response_format: None,
                                    lora_adapter: hard_lora.clone(),
                                };
                                if let Ok(t_res) = self.chat_complete(&follow_req) {
                                    resp.latency_ms += t_res.latency_ms;
                                    full_text.push('\n');
                                    full_text.push_str(&tool_block);
                                    full_text.push('\n');
                                    full_text.push_str(&t_res.text);
                                }
                            }
                        }
                        let truncated_thought = (full_text.trim().is_empty() && draft_reasoning.is_some())
                            || (full_text.starts_with("thought\n")
                                && !full_text.to_ascii_uppercase().contains("FINAL:"));
                        let mut parsed = if truncated_thought {
                            None
                        } else {
                            parse_cascade_choice(&full_text, &fld.options)
                        };
                        let draft_analysis = if !full_text.trim().is_empty() {
                            full_text.as_str()
                        } else {
                            draft_reasoning.as_deref().unwrap_or("")
                        };
                        if parsed.is_none() && !draft_analysis.trim().is_empty() {
                            // Zero-parse-failure 24-token forced FINAL completion!
                            let mut fin_prompt = chat_req.messages[0].content.clone();
                            fin_prompt.push_str("\n\nDraft analysis:\n");
                            fin_prompt.push_str(draft_analysis);
                            fin_prompt.push_str("\n\nBased on the analysis above, output ONLY a single line: FINAL: <exact choice>");
                            let fin_req = ChatCompletionRequest {
                                model: None,
                                context_id: req.context_id.clone(),
                                messages: vec![ChatMessage {
                                    role: "user".to_string(),
                                    content: fin_prompt,
                                }],
                                max_tokens: 24,
                                temperature: Some(0.0),
                                stream: false,
                                reasoning_effort: None,
                                use_mtp: true,
                                response_format: None,
                                lora_adapter: hard_lora.clone(),
                            };
                            if let Ok(f_res) = self.chat_complete(&fin_req) {
                                resp.latency_ms += f_res.latency_ms;
                                full_text.push('\n');
                                full_text.push_str(&f_res.text);
                                parsed = parse_cascade_choice(&f_res.text, &fld.options)
                                    .or_else(|| parse_cascade_choice(&full_text, &fld.options));
                            }
                        }
                        // Experiment #2: Disagreement-Triggered "Wait" Budget Forcing (s1: Muennighoff et al. 2025)
                        if use_wait_forcing && !full_text.is_empty() {
                            let s1_s2_disagree = parsed.as_deref().map(|p| p != s1_best.as_str()).unwrap_or(true);
                            if s1_s2_disagree || s1_conf < 0.55 {
                                let mut wait_prompt = prompt.clone();
                                wait_prompt.push_str("\n\nInitial Draft Analysis:\n");
                                wait_prompt.push_str(&full_text.chars().take(2600).collect::<String>());
                                wait_prompt.push_str(
                                    "\n\nWait — pause and audit the draft above skeptically. Re-check every date, weekday, business-day count, exception, endorsement override, disqualifier, and arithmetic step from scratch. If the draft made any slip, correct it; otherwise confirm it. End with a single line: FINAL: <exact choice label>",
                                );
                                let wait_req = ChatCompletionRequest {
                                    model: None,
                                    context_id: req.context_id.clone(),
                                    messages: vec![ChatMessage {
                                        role: "user".to_string(),
                                        content: wait_prompt,
                                    }],
                                    max_tokens: 420,
                                    temperature: Some(0.0),
                                    stream: false,
                                    reasoning_effort: req.cascade_reasoning_effort.clone(),
                                    use_mtp: true,
                                    response_format: None,
                                    lora_adapter: hard_lora.clone(),
                                };
                                if let Ok(w_res) = self.chat_complete(&wait_req) {
                                    resp.latency_ms += w_res.latency_ms;
                                    if let Some(w_choice) = parse_cascade_choice(&w_res.text, &fld.options) {
                                        parsed = Some(w_choice);
                                        full_text.push_str("\n[Wait-Audit]\n");
                                        full_text.push_str(&w_res.text);
                                    }
                                }
                            }
                        }
                        // Optional Tier-3 Remote/LAN Escalation (ONLY if S1 & S2 disagree or S1 conf < tier3_thresh!)
                        let mut used_tier3 = false;
                        if let Some(t3_url) = tier3_url {
                            let s1_s2_disagree = parsed.as_deref().map(|p| p != s1_best.as_str()).unwrap_or(true);
                            if s1_conf < tier3_thresh || s1_s2_disagree {
                                // Clean reasoning prompt without local TOOL: syntax, with generous token budget for thinking models!
                                let mut t3_prompt = String::new();
                                if let Some(ref txt) = req.media.text {
                                    if !txt.is_empty() {
                                        t3_prompt.push_str("Context:\n");
                                        t3_prompt.push_str(txt);
                                        t3_prompt.push_str("\n\n");
                                    }
                                }
                                t3_prompt.push_str("Question: ");
                                t3_prompt.push_str(&fld.question);
                                t3_prompt.push_str("\n\nValid choices:\n");
                                for opt in &fld.options {
                                    t3_prompt.push_str("- ");
                                    t3_prompt.push_str(opt);
                                    t3_prompt.push('\n');
                                }
                                t3_prompt.push_str("\nVerify every date, number, policy exception, and edge case carefully. End your response with a single line: FINAL: <exact choice label>");
                                let t3_t0 = Instant::now();
                                if let Ok(t3_txt) = tools::call_tier3_chat(t3_url, tier3_model, tier3_key, &t3_prompt, 4096) {
                                    resp.latency_ms += t3_t0.elapsed().as_secs_f64() * 1000.0;
                                    if let Some(t3_choice) = parse_cascade_choice(&t3_txt, &fld.options) {
                                        parsed = Some(t3_choice);
                                        used_tier3 = true;
                                        full_text.push_str("\n[Tier-3]\n");
                                        full_text.push_str(&t3_txt);
                                    }
                                }
                            }
                        }
                        if let Some(s2_choice) = parsed {
                            let w_s2 = if used_tier3 {
                                0.85f32
                            } else if req.cascade_reasoning_effort.is_some() {
                                0.72f32
                            } else {
                                0.50f32
                            };
                            let w_s1 = 1.0 - w_s2;
                            match resp.decisions.get_mut(&fld.id) {
                                Some(FieldDecisionOutput::Categorical {
                                    decision,
                                    best_option,
                                    probs,
                                    confidence,
                                    needs_escalation,
                                    ..
                                }) => {
                                    let mut sum_p = 0.0f32;
                                    for (k, v) in probs.iter_mut() {
                                        *v = w_s1 * *v + if k == &s2_choice { w_s2 } else { 0.0 };
                                        sum_p += *v;
                                    }
                                    let inv = if sum_p > 1e-6 { 1.0 / sum_p } else { 1.0 };
                                    let mut top_k = s2_choice.clone();
                                    let mut top_v = -1.0f32;
                                    for (k, v) in probs.iter_mut() {
                                        *v *= inv;
                                        if *v > top_v {
                                            top_v = *v;
                                            top_k = k.clone();
                                        }
                                    }
                                    *decision = top_k.clone();
                                    *best_option = top_k;
                                    *confidence = top_v;
                                    *needs_escalation = false;
                                }
                                Some(FieldDecisionOutput::Score {
                                    decision,
                                    best_option,
                                    expected_score,
                                    probs,
                                    confidence,
                                    needs_escalation,
                                    ..
                                }) => {
                                    *expected_score = blend_score(
                                        &fld.options,
                                        probs,
                                        ScoreVerification::Choice(&s2_choice),
                                        w_s2,
                                    );
                                    let mut top_k = s2_choice.clone();
                                    let mut top_v = -1.0f32;
                                    for (k, v) in probs.iter() {
                                        if *v > top_v {
                                            top_v = *v;
                                            top_k = k.clone();
                                        }
                                    }
                                    *decision = top_k.clone();
                                    *best_option = top_k;
                                    *confidence = top_v;
                                    *needs_escalation = false;
                                }
                                _ => {}
                            }
                        }
                        reasonings.push(full_text);
                    }
                }
                resp.finish_text_cascade(&reasonings);
            }
        }
        Ok(())
    }

    /// Single-pass, zero-`lm_head`-fault tied-embedding option-letter logit readout (`"A".."L"`).
    /// Gathers ONLY the `K` option-letter rows directly from `embed_tokens.weight` (already resident
    /// for input embeddings; never touches `.lm_head.qshard` -> `lm_head_faulted = false`!), applying
    /// Gemma 4's exact `final_logit_softcapping` and softmax in a single forward pass (~26 ms on 5090).
    fn decide_inline_logit_tied(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();
        let fld = &req.schema[0];
        let n_opts = fld.options.len();
        let letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"];

        let state_txt = req.media.text.as_deref().unwrap_or("");
        let mut opts_block = String::new();
        for (i, opt) in fld.options.iter().enumerate() {
            opts_block.push_str(&format!("{}. {}\n", letters[i], opt));
        }
        let letter_list = letters[..n_opts].join(", ");
        let prompt = format!(
            "<|turn>user\n{state_txt}\n\nQuestion: {}\n\nOptions:\n{opts_block}\nChoose the single best option. Reply with ONLY the single capital letter ({letter_list}).<turn|>\n<|turn>model\n<|thought>\n<thought|>",
            fld.question
        );

        let enc = self
            .tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;
        let mut p_ids: Vec<u32> = Vec::with_capacity(1 + enc.get_ids().len());
        p_ids.push(m.special_tokens.bos_token_id);
        p_ids.extend_from_slice(enc.get_ids());
        let seq_len = p_ids.len();

        let no_pfx_cache = std::env::var("QUARTZ_NO_PREFIX_CACHE").ok().as_deref() == Some("1");
        #[cfg(feature = "cuda")]
        let cuda_opt = self.backend.as_cuda();
        #[cfg(not(feature = "cuda"))]
        let cuda_opt: Option<&()> = None;
        let (hidden, prefix_cache_hit) = if let Some(cuda) = cuda_opt {
            #[cfg(feature = "cuda")]
            {
                crate::cuda_decoder::run_gemma4_decoder_cuda_with_gpu_prefix_cache(
                    cuda,
                    &self.model,
                    &p_ids,
                    None,
                    None,
                    seq_len,
                    false,
                    no_pfx_cache,
                )?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cuda;
                unreachable!()
            }
        } else {
            let mut embeds = vec![0.0f32; seq_len * d];
            for (t, &tok_id) in p_ids.iter().enumerate() {
                self.model.gather_row_f32(
                    "backbone.language_model.embed_tokens.weight",
                    tok_id as usize,
                    embed_scale,
                    &mut embeds[t * d..(t + 1) * d],
                )?;
            }
            let pfx_hit = if !no_pfx_cache && seq_len >= 24 {
                self.prefix_cache.find_longest_prefix(&p_ids, 16, d)
            } else {
                None
            };
            let (h, captured_kvs, hit) = if let Some((lcp, p_kvs, _)) = pfx_hit {
                let (suf_h, cap, _) = run_gemma4_decoder_with_cache(
                    self.backend.as_ref(),
                    &self.model,
                    &p_ids[lcp..],
                    &embeds[lcp * d..],
                    lcp,
                    Some(&p_kvs),
                    false,
                    &[],
                )?;
                (suf_h, cap, true)
            } else {
                let should_cap = !no_pfx_cache && seq_len >= 16 && seq_len <= 4096;
                let (h, cap, _) = run_gemma4_decoder_with_cache(
                    self.backend.as_ref(),
                    &self.model,
                    &p_ids,
                    &embeds,
                    0,
                    None,
                    should_cap,
                    &[],
                )?;
                (h, cap, false)
            };
            if let Some(kvs) = captured_kvs {
                self.prefix_cache.insert_lru(crate::decoder::CachedPrefix {
                    prefix_len: seq_len,
                    input_ids: p_ids.clone(),
                    state_span: (0, seq_len),
                    ponder_positions: Vec::new(),
                    media_frame_span: None,
                    video_frame_spans: Vec::new(),
                    image_token_span: None,
                    image_grid_hw: None,
                    text_token_span: Some((0, seq_len)),
                    text_char_offsets: Vec::new(),
                    layer_kvs: kvs,
                    final_hidden: h.clone(),
                });
            }
            (h, hit)
        };

        let h_rows = hidden.len() / d;
        let h_last = &hidden[(h_rows - 1) * d..h_rows * d];
        let softcap = 30.0f32;
        let temp = req.logit_temperature.unwrap_or(1.0).max(0.05);

        let mut logits = Vec::with_capacity(n_opts);
        let mut row = vec![0.0f32; d];
        for i in 0..n_opts {
            let l_enc = self
                .tokenizer
                .encode(letters[i], false)
                .map_err(|e| anyhow!("Letter encode failed: {e}"))?;
            let tid = *l_enc.get_ids().last().ok_or_else(|| anyhow!("Empty letter token"))?;
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                tid as usize,
                1.0,
                &mut row,
            )?;
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += h_last[c] * row[c];
            }
            let capped = softcap * (dot / softcap).tanh();
            logits.push(capped / temp);
        }

        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
        for v in &mut exps {
            *v /= sum_e;
        }

        let mut probs = BTreeMap::new();
        let mut cis = BTreeMap::new();
        let mut best_idx = 0usize;
        for (i, opt) in fld.options.iter().enumerate() {
            probs.insert(opt.clone(), exps[i]);
            cis.insert(opt.clone(), [exps[i], exps[i]]);
            if exps[i] > exps[best_idx] {
                best_idx = i;
            }
        }
        let best_opt = fld.options[best_idx].clone();
        let conf = exps[best_idx];
        let entropy: f32 = -exps
            .iter()
            .filter(|&&p| p > 1e-12)
            .map(|&p| p * p.ln())
            .sum::<f32>();
        let norm_unc = (entropy / (n_opts as f32).ln().max(1e-6)).clamp(0.0, 1.0);
        let needs_esc = norm_unc > req.abstain_threshold;

        let out_field = if fld.field_type == "score" {
            let ev: f32 = exps.iter().enumerate().map(|(i, &p)| (i as f32) * p).sum();
            FieldDecisionOutput::Score {
                field_type: "score".to_string(),
                decision: best_opt.clone(),
                best_option: best_opt,
                expected_score: ev,
                expected_score_ci_95: [ev, ev],
                probs,
                credible_intervals_95: cis,
                confidence: conf,
                epistemic_uncertainty: norm_unc,
                evidence_strength: 1.0 / (norm_unc + 0.05),
                needs_escalation: needs_esc,
            }
        } else {
            FieldDecisionOutput::Categorical {
                field_type: fld.field_type.clone(),
                decision: best_opt.clone(),
                best_option: best_opt,
                probs,
                credible_intervals_95: cis,
                confidence: conf,
                epistemic_uncertainty: norm_unc,
                evidence_strength: 1.0 / (norm_unc + 0.05),
                needs_escalation: needs_esc,
            }
        };

        let mut decisions = BTreeMap::new();
        decisions.insert(fld.id.clone(), out_field);
        Ok(DecisionResponse {
            request_id: req.request_id.clone(),
            backend: self.backend.name().to_string(),
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            num_prefill_tokens: seq_len,
            prefix_cache_hit,
            abstain_threshold: req.abstain_threshold,
            needs_escalation: needs_esc,
            loops_executed: 1,
            selected_block_ids: Vec::new(),
            lm_head_faulted: self.model.is_lm_head_loaded(),
            cascade_escalated: false,
            cascade_reasoning: None,
            decisions,
        })
    }

    fn decide_on_context(&self, req: &DecisionRequest, ctx: &ContextHandle) -> Result<DecisionResponse> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let st = &m.special_tokens;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();

        // Pack `[PONDER] + [SCHEMA]` query tokens ONLY (never re-prefills context!)
        let mut q_ids: Vec<u32> = Vec::new();
        let ponder_start = 0usize;
        for _ in 0..m.num_ponder_tokens {
            q_ids.push(st.pad_token_id);
        }
        let ponder_end = q_ids.len();

        let mut question_spans = Vec::with_capacity(req.schema.len());
        let mut option_spans = Vec::with_capacity(req.schema.len());
        let mut field_ids = Vec::with_capacity(req.schema.len());
        let mut field_types = Vec::with_capacity(req.schema.len());

        for fld in &req.schema {
            q_ids.extend_from_slice(&self.q_prefix_ids);
            let qs = q_ids.len();
            let q_toks = encode_segment(&self.tokenizer, &fld.question)?;
            if q_toks.is_empty() {
                q_ids.push(st.pad_token_id);
            } else {
                q_ids.extend_from_slice(&q_toks);
            }
            let qe = q_ids.len();
            question_spans.push((qs, qe));
            field_ids.push(fld.id.clone());
            field_types.push(fld.field_type.clone());

            let mut f_opts = Vec::with_capacity(fld.options.len());
            for opt in &fld.options {
                q_ids.extend_from_slice(&self.opt_prefix_ids);
                let os = q_ids.len();
                let o_toks = encode_segment(&self.tokenizer, opt)?;
                if o_toks.is_empty() {
                    q_ids.push(st.pad_token_id);
                } else {
                    q_ids.extend_from_slice(&o_toks);
                }
                let oe = q_ids.len();
                f_opts.push((os, oe));
            }
            option_spans.push(f_opts);
        }

        let mut q_embeds = vec![0.0f32; q_ids.len() * d];
        for (t, &tok_id) in q_ids.iter().enumerate() {
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                tok_id as usize,
                embed_scale,
                &mut q_embeds[t * d..(t + 1) * d],
            )?;
        }
        if ponder_end > ponder_start && self.model.has_tensor("ponder_embeds") {
            let ponder = self.model.tensor_to_f32_vec("ponder_embeds")?;
            for k in 0..(ponder_end - ponder_start) {
                q_embeds[k * d..(k + 1) * d].copy_from_slice(&ponder[k * d..(k + 1) * d]);
            }
        }

        let top_k = req.top_k_blocks.unwrap_or(m.quartz.default_top_k_blocks.max(8));
        let (q_hidden, stats) = run_sparse_query_with_loops(
            self.backend.as_ref(),
            &self.model,
            ctx,
            None,
            &self.contexts.decode_lru,
            &q_ids,
            &q_embeds,
            req.max_loops.max(1),
            top_k,
            0.02,
        )?;

        // Assemble O(k) evidence memory = [selected_block_summaries ; ponder_hidden] + schema tokens
        let mut combined_hidden = Vec::new();
        for &bid in &stats.selected_blocks {
            if bid < ctx.blocks.len() {
                let s = bid * d;
                for c in 0..d {
                    combined_hidden.push(f16::from_bits(ctx.block_hidden_f16[s + c]).to_f32());
                }
            }
        }
        let ev_prefix_toks = combined_hidden.len() / d;
        combined_hidden.extend_from_slice(&q_hidden);

        let shifted_q_spans: Vec<(usize, usize)> = question_spans
            .iter()
            .map(|&(a, b)| (a + ev_prefix_toks, b + ev_prefix_toks))
            .collect();
        let shifted_o_spans: Vec<Vec<(usize, usize)>> = option_spans
            .iter()
            .map(|v| v.iter().map(|&(a, b)| (a + ev_prefix_toks, b + ev_prefix_toks)).collect())
            .collect();

        let head_out = run_joint_schema_head(
            self.backend.as_ref(),
            &self.model,
            &combined_hidden,
            (0, ev_prefix_toks + ponder_end),
            None,
            &[],
            None,
            None,
            None,
            &shifted_q_spans,
            &shifted_o_spans,
            &field_ids,
            &field_types,
            req.decision_temperature,
            None,
        )?;

        Ok(self.format_decision_response(
            req,
            t0,
            ctx.total_tokens + q_ids.len(),
            true,
            stats.loops_executed,
            stats.selected_blocks,
            &head_out,
            None,
            &[],
            None,
        ))
    }

    /// Native System-2 Multimodal Vision Box Grounding using Gemma 4's built-in `box_2d` `[ymin, xmin, ymax, xmax]`
    /// coordinate generation on the EXACT same already-loaded model (0 extra weights, zero duplicate SigLIP encode!).
    fn run_multimodal_box_s2(
        &self,
        req: &DecisionRequest,
        question: &str,
        vision_budget: usize,
        cached_vis: Option<(&[f32], usize)>,
        override_patches: Option<&ImagePatchOutput>,
        lora_override: Option<Option<&str>>,
        visual_cot: bool,
    ) -> Result<Option<([f32; 4], f64)>> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let st = &m.special_tokens;
        let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();

        let owned_vis: Option<(Vec<f32>, usize)> = if cached_vis.is_some() {
            None
        } else if let Some(patches) = override_patches {
            let (v, _) = vision::encode_image_with_prepool(self.backend.as_ref(), &self.model, patches, false)?;
            Some((v, patches.num_soft_tokens))
        } else {
            let patches = if let Some(ref b64) = req.media.image_base64 {
                let raw = decode_base64(b64)?;
                load_and_patchify_image_bytes(&raw, vision_budget, vc.patch_size, vc.pooling_kernel_size)?
            } else if let Some(ref p) = req.media.image_path {
                load_and_patchify_image(p, vision_budget, vc.patch_size, vc.pooling_kernel_size)?
            } else {
                return Ok(None);
            };
            let (v, _) = vision::encode_image_with_prepool(self.backend.as_ref(), &self.model, &patches, false)?;
            Some((v, patches.num_soft_tokens))
        };
        let (vis_emb, num_soft_tokens): (&[f32], usize) = match (cached_vis, &owned_vis) {
            (Some((v, n)), _) => (v, n),
            (None, Some((v, n))) => (v.as_slice(), *n),
            _ => return Ok(None),
        };

        // Clean target phrase from DecisionRequest question ("Locate X in the image." -> "X")
        let mut target = question.trim();
        for pref in ["Locate ", "locate ", "Find ", "find ", "Detect ", "detect "] {
            if let Some(rest) = target.strip_prefix(pref) {
                target = rest.trim();
                break;
            }
        }
        for suf in [" in the image.", " in the photo.", " on screen.", " in the screenshot.", "."] {
            if let Some(rest) = target.strip_suffix(suf) {
                target = rest.trim();
                break;
            }
        }
        let prompt_txt = if visual_cot {
            format!(
                "First briefly describe in one short sentence where {target} is located relative to nearby landmarks, then output JSON: {{\"box_2d\": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000."
            )
        } else {
            format!(
                "Detect {target}. Output ONLY JSON: {{\"box_2d\": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000."
            )
        };
        let enc = self
            .tokenizer
            .encode(prompt_txt.as_str(), false)
            .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;

        // Exact Gemma 4 multimodal turn template + direct `{"box_2d": [` assistant prefill (or Spatial CoT when `visual_cot=true`)!
        let box_prefill_ids = if visual_cot {
            encode_segment(&self.tokenizer, "<|channel>thought\n")?
        } else {
            encode_segment(&self.tokenizer, "<|thought>\n<thought|>{\"box_2d\": [")?
        };
        let max_box_toks = if visual_cot { 72 } else { 24 };
        let mut llm_ids: Vec<u32> = Vec::with_capacity(num_soft_tokens + enc.get_ids().len() + box_prefill_ids.len() + 24);
        llm_ids.push(st.bos_token_id);
        if visual_cot {
            let sys_think = encode_segment(&self.tokenizer, "<|turn>system\n<|think|>\n<turn|>\n")?;
            llm_ids.extend_from_slice(&sys_think);
        }
        llm_ids.extend_from_slice(&[105, 2364, 107]); // <|turn>user\n
        llm_ids.push(st.boi_token_id);
        let img_start = llm_ids.len();
        for _ in 0..num_soft_tokens {
            llm_ids.push(st.pad_token_id);
        }
        let img_end = llm_ids.len();
        llm_ids.push(st.eoi_token_id);
        llm_ids.extend_from_slice(enc.get_ids());
        llm_ids.extend_from_slice(&[106, 107, 105, 4368, 107]); // <turn|>\n<|turn>model\n
        llm_ids.extend_from_slice(&box_prefill_ids);

        let mut embeds = vec![0.0f32; llm_ids.len() * d];
        for (t, &tid) in llm_ids.iter().enumerate() {
            if t >= img_start && t < img_end {
                continue;
            }
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                tid as usize,
                embed_scale,
                &mut embeds[t * d..(t + 1) * d],
            )?;
        }
        let n_vis = (img_end - img_start).min(vis_emb.len() / d);
        embeds[img_start * d..(img_start + n_vis) * d].copy_from_slice(&vis_emb[..n_vis * d]);

        let eot_id = self.tokenizer.token_to_id("<turn|>").unwrap_or(106);
        let token_ids: Vec<u32> = {
            #[cfg(feature = "cuda")]
            {
                if let Some(cuda) = self.backend.as_cuda() {
                    let box_lora = match lora_override {
                        Some(Some(name)) => self.loras.get(name).map(|a| a.as_ref()),
                        Some(None) => None,
                        None => self.loras.get("box_specialist").map(|a| a.as_ref()),
                    };
                    let out = crate::cuda_decode_session::run_chat_cuda_persistent_with_embeds_lora(
                        cuda,
                        &self.model,
                        None,
                        &llm_ids,
                        Some(&embeds),
                        max_box_toks,
                        st.eos_token_id,
                        eot_id,
                        true,
                        false,
                        &self.mtp_shortlist_ids,
                        box_lora,
                    )?;
                    out.token_ids
                } else {
                    self.run_multimodal_box_s2_generic(&llm_ids, &embeds, max_box_toks, st.eos_token_id, eot_id)?
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = lora_override;
                self.run_multimodal_box_s2_generic(&llm_ids, &embeds, max_box_toks, st.eos_token_id, eot_id)?
            }
        };
        let raw_tail = self.tokenizer.decode(&token_ids, true).unwrap_or_default();
        let text = if visual_cot {
            raw_tail.clone()
        } else {
            format!("{{\"box_2d\": [{raw_tail}")
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let parsed = parse_box_2d_json(&text);
        if std::env::var("QUARTZ_DEBUG_BOX_S2").map(|v| v == "1").unwrap_or(false) {
            eprintln!("[BOX_S2] target={target:?} reused_vis={} parsed={parsed:?} ms={elapsed_ms:.0} raw={text:?}", cached_vis.is_some());
        }
        if let Some(xyxy) = parsed {
            return Ok(Some((xyxy, elapsed_ms)));
        }
        Ok(None)
    }

    /// Cross-backend (Apple Silicon Metal + x86_64 CPU) autoregressive fallback for System-2 multimodal `box_2d`.
    fn run_multimodal_box_s2_generic(
        &self,
        llm_ids: &[u32],
        embeds: &[f32],
        max_tokens: usize,
        eos_id: u32,
        eot_id: u32,
    ) -> Result<Vec<u32>> {
        let d = self.model.manifest.hidden_size;
        let embed_scale = (d as f32).sqrt();
        let (prefill_h, mut kvs_opt, _) = run_gemma4_decoder_with_cache(
            self.backend.as_ref(),
            &self.model,
            llm_ids,
            embeds,
            0,
            None,
            true,
            &[],
        )?;
        let mut last_h = prefill_h[(llm_ids.len() - 1) * d..].to_vec();
        let mut cur_tok = lm_head_argmax(self.backend.as_ref(), &self.model, &last_h, 1)?[0].0;
        let mut out_ids = Vec::with_capacity(max_tokens);
        let mut pos = llm_ids.len();
        let mut tok_emb = vec![0.0f32; d];
        while out_ids.len() < max_tokens && cur_tok != eos_id && cur_tok != eot_id {
            out_ids.push(cur_tok);
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                cur_tok as usize,
                embed_scale,
                &mut tok_emb,
            )?;
            let (step_h, next_kvs, _) = run_gemma4_decoder_with_cache(
                self.backend.as_ref(),
                &self.model,
                &[cur_tok],
                &tok_emb,
                pos,
                kvs_opt.as_deref(),
                true,
                &[],
            )?;
            kvs_opt = next_kvs;
            pos += 1;
            last_h.copy_from_slice(&step_h[..d]);
            cur_tok = lm_head_argmax(self.backend.as_ref(), &self.model, &last_h, 1)?[0].0;
        }
        Ok(out_ids)
    }

    fn decide_inline(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        self.decide_inline_with_patches(req, None, None)
    }

    fn decide_inline_with_patches(
        &self,
        req: &DecisionRequest,
        override_patches: Option<ImagePatchOutput>,
        cached_vis_out: Option<&mut Option<(Vec<f32>, usize)>>,
    ) -> Result<DecisionResponse> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let st = &m.special_tokens;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();

        let img_patches = if let Some(patches) = override_patches {
            Some(patches)
        } else if let Some(ref b64) = req.media.image_base64 {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            let raw = decode_base64(b64)?;
            Some(load_and_patchify_image_bytes(&raw, req.media.vision_token_budget, vc.patch_size, vc.pooling_kernel_size)?)
        } else if let Some(ref p) = req.media.image_path {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            Some(load_and_patchify_image(p, req.media.vision_token_budget, vc.patch_size, vc.pooling_kernel_size)?)
        } else {
            None
        };

        let mut video_frame_patches: Vec<ImagePatchOutput> = Vec::new();
        if !req.media.video_frames_base64.is_empty() {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            let max_f = req.media.video_max_frames.max(1);
            for b64 in req.media.video_frames_base64.iter().take(max_f) {
                let raw = decode_base64(b64)?;
                video_frame_patches.push(load_and_patchify_image_bytes(
                    &raw,
                    req.media.video_token_budget,
                    vc.patch_size,
                    vc.pooling_kernel_size,
                )?);
            }
        } else if !req.media.video_frames.is_empty() {
            let vc = m.vision_config.as_ref().context("Model has no vision_config")?;
            let max_f = req.media.video_max_frames.max(1);
            for p in req.media.video_frames.iter().take(max_f) {
                video_frame_patches.push(load_and_patchify_image(
                    p,
                    req.media.video_token_budget,
                    vc.patch_size,
                    vc.pooling_kernel_size,
                )?);
            }
        }

        let aud_mel = if let Some(ref b64) = req.media.audio_base64 {
            let raw = decode_base64(b64)?;
            let pcm = load_wav_16khz_mono_bytes(&raw, 30.0)?;
            Some(extract_mel_spectrogram(&pcm)?)
        } else if let Some(ref p) = req.media.audio_path {
            let pcm = load_wav_16khz_mono(p, 30.0)?;
            Some(extract_mel_spectrogram(&pcm)?)
        } else {
            None
        };

        let mut p_ids = vec![st.bos_token_id];
        let state_start = p_ids.len();
        let mut image_positions = Vec::new();
        let mut img_tok_span = None;
        let mut img_grid_hw = None;
        let mut video_frame_positions: Vec<Vec<usize>> = Vec::with_capacity(video_frame_patches.len());
        let mut video_frame_spans: Vec<(usize, usize)> = Vec::with_capacity(video_frame_patches.len());
        let mut audio_positions = Vec::new();
        let mut m_frame_span = None;
        let mut txt_tok_span = None;
        let mut txt_char_offs = Vec::new();

        if let Some(ref patches) = img_patches {
            p_ids.push(st.boi_token_id);
            let s = p_ids.len();
            for i in 0..patches.num_soft_tokens {
                image_positions.push(s + i);
                p_ids.push(st.image_token_id);
            }
            let e = p_ids.len();
            p_ids.push(st.eoi_token_id);
            img_tok_span = Some((s, e));
            img_grid_hw = Some(patches.grid_hw);
        }
        if !video_frame_patches.is_empty() {
            let fps = req.media.video_fps.max(1e-3);
            for (fi, vp) in video_frame_patches.iter().enumerate() {
                let t_sec = (fi as f32) / fps;
                let ts_str = format!("[t={t_sec:.1}s]");
                p_ids.extend_from_slice(&encode_segment(&self.tokenizer, &ts_str)?);
                p_ids.push(st.boi_token_id);
                let s = p_ids.len();
                let mut fpos = Vec::with_capacity(vp.num_soft_tokens);
                for i in 0..vp.num_soft_tokens {
                    fpos.push(s + i);
                    p_ids.push(st.video_token_id);
                }
                let e = p_ids.len();
                p_ids.push(st.eoi_token_id);
                video_frame_positions.push(fpos);
                video_frame_spans.push((s, e));
            }
        }
        if let Some(ref mel) = aud_mel {
            p_ids.push(st.boa_token_id);
            let s = p_ids.len();
            for i in 0..mel.num_soft_tokens {
                audio_positions.push(s + i);
                p_ids.push(st.audio_token_id);
            }
            let e = p_ids.len();
            p_ids.push(st.eoa_token_id);
            m_frame_span = Some((s, e));
        }
        if let Some(ref txt) = req.media.text {
            let enc = self
                .tokenizer
                .encode(txt.as_str(), false)
                .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;
            let toks = enc.get_ids();
            if !toks.is_empty() {
                let ts = p_ids.len();
                p_ids.extend_from_slice(toks);
                txt_tok_span = Some((ts, p_ids.len()));
                txt_char_offs = enc.get_offsets().to_vec();
            }
        }
        if p_ids.len() == state_start {
            p_ids.extend_from_slice(&encode_segment(&self.tokenizer, " ")?);
        }
        let mut ponder_pos = Vec::new();
        for _ in 0..m.num_ponder_tokens {
            ponder_pos.push(p_ids.len());
            p_ids.push(st.pad_token_id);
        }
        let state_end = p_ids.len();

        let mut question_spans = Vec::with_capacity(req.schema.len());
        let mut option_spans = Vec::with_capacity(req.schema.len());
        let mut field_ids = Vec::with_capacity(req.schema.len());
        let mut field_types = Vec::with_capacity(req.schema.len());
        for fld in &req.schema {
            p_ids.extend_from_slice(&self.q_prefix_ids);
            let qs = p_ids.len();
            let q_toks = encode_segment(&self.tokenizer, &fld.question)?;
            if q_toks.is_empty() {
                p_ids.push(st.pad_token_id);
            } else {
                p_ids.extend_from_slice(&q_toks);
            }
            question_spans.push((qs, p_ids.len()));
            field_ids.push(fld.id.clone());
            field_types.push(fld.field_type.clone());

            let mut f_opts = Vec::with_capacity(fld.options.len());
            for opt in &fld.options {
                p_ids.extend_from_slice(&self.opt_prefix_ids);
                let os = p_ids.len();
                let o_toks = encode_segment(&self.tokenizer, opt)?;
                if o_toks.is_empty() {
                    p_ids.push(st.pad_token_id);
                } else {
                    p_ids.extend_from_slice(&o_toks);
                }
                f_opts.push((os, p_ids.len()));
            }
            option_spans.push(f_opts);
        }

        let mut llm_ids = p_ids.clone();
        for &pos in image_positions
            .iter()
            .chain(video_frame_positions.iter().flat_map(|v| v.iter()))
            .chain(audio_positions.iter())
        {
            llm_ids[pos] = st.pad_token_id;
        }
        let is_pure_text = img_patches.is_none() && video_frame_patches.is_empty() && aud_mel.is_none();
        #[cfg(feature = "cuda")]
        let cuda_opt_inline = self.backend.as_cuda();
        #[cfg(not(feature = "cuda"))]
        let cuda_opt_inline: Option<&()> = None;
        let use_gpu_text_gather = is_pure_text && cuda_opt_inline.is_some();

        let mut embeds = if use_gpu_text_gather {
            Vec::new()
        } else {
            let mut buf = vec![0.0f32; llm_ids.len() * d];
            for (t, &tok_id) in llm_ids.iter().enumerate() {
                self.model.gather_row_f32(
                    "backbone.language_model.embed_tokens.weight",
                    tok_id as usize,
                    embed_scale,
                    &mut buf[t * d..(t + 1) * d],
                )?;
            }
            buf
        };
        let t_media_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_vis0 = Instant::now();
        let need_prepool = self.model.has_tensor("schema_head.box_refine_q.weight")
            && req.schema.iter().any(|f| f.field_type == "box");
        let mut prepool_vision = None;
        if let Some(ref patches) = img_patches {
            let (feats, pp) =
                vision::encode_image_with_prepool(self.backend.as_ref(), &self.model, patches, need_prepool)?;
            prepool_vision = pp;
            for (i, &pos) in image_positions.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
            if let Some(slot) = cached_vis_out {
                *slot = Some((feats, patches.num_soft_tokens));
            }
        }
        for (vp, fpos) in video_frame_patches.iter().zip(video_frame_positions.iter()) {
            let (feats, _) = vision::encode_image_with_prepool(self.backend.as_ref(), &self.model, vp, false)?;
            for (i, &pos) in fpos.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
        }
        let t_vis_ms = t_vis0.elapsed().as_secs_f64() * 1000.0;
        let t_aud0 = Instant::now();
        if let Some(ref mel) = aud_mel {
            let feats = audio::encode_audio(self.backend.as_ref(), &self.model, mel)?;
            for (i, &pos) in audio_positions.iter().enumerate() {
                embeds[pos * d..(pos + 1) * d].copy_from_slice(&feats[i * d..(i + 1) * d]);
            }
        }
        let t_aud_ms = t_aud0.elapsed().as_secs_f64() * 1000.0;
        let _ponder_vec: Option<Vec<f32>> = if !ponder_pos.is_empty() && self.model.has_tensor("ponder_embeds") {
            let ponder = self.model.tensor_to_f32_vec("ponder_embeds")?;
            if !use_gpu_text_gather {
                for (k, &pos) in ponder_pos.iter().enumerate() {
                    embeds[pos * d..(pos + 1) * d].copy_from_slice(&ponder[k * d..(k + 1) * d]);
                }
            }
            Some(ponder)
        } else {
            None
        };

        let t_dec0 = Instant::now();
        let no_pfx_cache = std::env::var("QUARTZ_NO_PREFIX_CACHE").ok().as_deref() == Some("1");
        let cacheable_text_end = if is_pure_text {
            txt_tok_span.map(|(_, e)| e).unwrap_or(0)
        } else {
            0
        };
        let (hidden, prefix_cache_hit) = if let (true, Some(cuda)) = (is_pure_text, cuda_opt_inline) {
            #[cfg(feature = "cuda")]
            {
                let ponder_ov = _ponder_vec.as_ref().and_then(|pv| {
                    let start = *ponder_pos.first()?;
                    let count = ponder_pos.len();
                    Some((start, &pv[..count * d]))
                });
                crate::cuda_decoder::run_gemma4_decoder_cuda_with_gpu_prefix_cache(
                    cuda,
                    &self.model,
                    &llm_ids,
                    None,
                    ponder_ov,
                    cacheable_text_end,
                    true,
                    no_pfx_cache,
                )?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cuda;
                unreachable!()
            }
        } else {
            let pfx_hit = if !no_pfx_cache && is_pure_text && cacheable_text_end >= 16 {
                self.prefix_cache
                    .find_longest_prefix(&llm_ids[..cacheable_text_end], 16, d)
                    .filter(|(lcp, _, h)| *lcp >= 16 && h.len() == *lcp * d)
            } else {
                None
            };
            if let Some((lcp, p_kvs, p_hidden)) = pfx_hit {
                let (suf_h, _, _) = run_gemma4_decoder_with_cache(
                    self.backend.as_ref(),
                    &self.model,
                    &llm_ids[lcp..],
                    &embeds[lcp * d..],
                    lcp,
                    Some(&p_kvs),
                    false,
                    &[],
                )?;
                let mut full_h = Vec::with_capacity(llm_ids.len() * d);
                full_h.extend_from_slice(&p_hidden);
                full_h.extend_from_slice(&suf_h);
                (full_h, true)
            } else {
                let should_cap = !no_pfx_cache
                    && is_pure_text
                    && cacheable_text_end >= 16
                    && cacheable_text_end <= 4096;
                let (h, cap_kvs, _) = run_gemma4_decoder_with_cache(
                    self.backend.as_ref(),
                    &self.model,
                    &llm_ids,
                    &embeds,
                    0,
                    None,
                    should_cap,
                    &[],
                )?;
                if let Some(kvs) = cap_kvs {
                    // Trim captured KV + hidden to `[0..cacheable_text_end]` (strictly before PONDER tokens!)
                    let trimmed_kvs: Vec<Option<crate::decoder::CachedLayerKv>> = kvs
                        .into_iter()
                        .map(|opt| {
                            opt.map(|mut kv| {
                                let keep = cacheable_text_end * kv.kv_heads * kv.head_dim;
                                kv.k.truncate(keep);
                                kv.v.truncate(keep);
                                kv
                            })
                        })
                        .collect();
                    self.prefix_cache.insert_lru(crate::decoder::CachedPrefix {
                        prefix_len: cacheable_text_end,
                        input_ids: llm_ids[..cacheable_text_end].to_vec(),
                        state_span: (state_start, cacheable_text_end),
                        ponder_positions: Vec::new(),
                        media_frame_span: None,
                        video_frame_spans: Vec::new(),
                        image_token_span: None,
                        image_grid_hw: None,
                        text_token_span: txt_tok_span,
                        text_char_offsets: Vec::new(),
                        layer_kvs: trimmed_kvs,
                        final_hidden: h[..cacheable_text_end * d].to_vec(),
                    });
                }
                (h, false)
            }
        };
        let t_dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

        let t_head0 = Instant::now();
        let head_out = run_joint_schema_head(
            self.backend.as_ref(),
            &self.model,
            &hidden,
            (state_start, state_end),
            m_frame_span,
            &video_frame_spans,
            img_tok_span,
            img_grid_hw,
            txt_tok_span,
            &question_spans,
            &option_spans,
            &field_ids,
            &field_types,
            req.decision_temperature,
            prepool_vision.as_ref(),
        )?;
        let t_head_ms = t_head0.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("QUARTZ_PROFILE_DECIDE").is_some() {
            eprintln!(
                "[QUARTZ_PROFILE_DECIDE] media={t_media_ms:.1}ms vision={t_vis_ms:.1}ms audio={t_aud_ms:.1}ms decoder={t_dec_ms:.1}ms head={t_head_ms:.1}ms total={:.1}ms (toks={}, vframes={}, prepool={})",
                t0.elapsed().as_secs_f64() * 1000.0,
                llm_ids.len(),
                video_frame_spans.len(),
                prepool_vision.is_some()
            );
        }

        Ok(self.format_decision_response(
            req,
            t0,
            llm_ids.len(),
            prefix_cache_hit,
            1,
            Vec::new(),
            &head_out,
            m_frame_span,
            &txt_char_offs,
            req.media.text.as_deref(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn format_decision_response(
        &self,
        req: &DecisionRequest,
        t0: Instant,
        num_prefill_tokens: usize,
        prefix_cache_hit: bool,
        loops_executed: usize,
        selected_block_ids: Vec<usize>,
        head_outputs: &[HeadFieldOutput],
        media_frame_span: Option<(usize, usize)>,
        text_char_offsets: &[(usize, usize)],
        raw_text: Option<&str>,
    ) -> DecisionResponse {
        let mut decisions = BTreeMap::new();

        for (fld, ho) in req.schema.iter().zip(head_outputs.iter()) {
            let out = match fld.field_type.as_str() {
                "noul" | "choice" | "predicate" => {
                    let mut probs = BTreeMap::new();
                    let mut cis = BTreeMap::new();
                    let s: f32 = ho.alpha.iter().sum();
                    let mut best_opt = String::new();
                    let mut best_p = -1.0f32;
                    for ((opt, &p), &a) in fld.options.iter().zip(ho.probs.iter()).zip(ho.alpha.iter()) {
                        probs.insert(opt.clone(), p);
                        cis.insert(opt.clone(), beta_ci95(a, (s - a).max(1e-4)));
                        if p > best_p {
                            best_p = p;
                            best_opt = opt.clone();
                        }
                    }
                    let esc = ho.epistemic_uncertainty >= req.abstain_threshold;
                    FieldDecisionOutput::Categorical {
                        field_type: fld.field_type.clone(),
                        decision: if esc { "uncertain".to_string() } else { best_opt.clone() },
                        best_option: best_opt,
                        probs,
                        credible_intervals_95: cis,
                        confidence: best_p.max(0.0),
                        epistemic_uncertainty: ho.epistemic_uncertainty,
                        evidence_strength: s,
                        needs_escalation: esc,
                    }
                }
                "score" => {
                    let mut probs = BTreeMap::new();
                    let mut cis = BTreeMap::new();
                    let s: f32 = ho.alpha.iter().sum();
                    let mut best_opt = String::new();
                    let mut best_p = -1.0f32;
                    let mut expected = 0.0f32;
                    for (i, ((opt, &p), &a)) in fld
                        .options
                        .iter()
                        .zip(ho.probs.iter())
                        .zip(ho.alpha.iter())
                        .enumerate()
                    {
                        probs.insert(opt.clone(), p);
                        cis.insert(opt.clone(), beta_ci95(a, (s - a).max(1e-4)));
                        expected += (i + 1) as f32 * p;
                        if p > best_p {
                            best_p = p;
                            best_opt = opt.clone();
                        }
                    }
                    let esc = ho.epistemic_uncertainty >= req.abstain_threshold;
                    FieldDecisionOutput::Score {
                        field_type: "score".to_string(),
                        decision: if esc { "uncertain".to_string() } else { best_opt.clone() },
                        best_option: best_opt,
                        expected_score: expected,
                        expected_score_ci_95: [expected - 0.5, expected + 0.5],
                        probs,
                        credible_intervals_95: cis,
                        confidence: best_p.max(0.0),
                        epistemic_uncertainty: ho.epistemic_uncertainty,
                        evidence_strength: s,
                        needs_escalation: esc,
                    }
                }
                "multi_choice" => {
                    let mut probs = BTreeMap::new();
                    let mut cis = BTreeMap::new();
                    let mut conf = BTreeMap::new();
                    let mut unc = BTreeMap::new();
                    let mut esc_map = BTreeMap::new();
                    for (i, opt) in fld.options.iter().enumerate() {
                        let p = ho.multi_probs.get(i).copied().unwrap_or(0.5);
                        let u = ho.multi_epistemic_uncertainty.get(i).copied().unwrap_or(1.0);
                        let ap = ho.multi_alpha_pos.get(i).copied().unwrap_or(1.0);
                        let bn = ho.multi_beta_neg.get(i).copied().unwrap_or(1.0);
                        let esc = u >= req.abstain_threshold;
                        probs.insert(opt.clone(), p);
                        cis.insert(opt.clone(), beta_ci95(ap, bn));
                        conf.insert(opt.clone(), p.max(1.0 - p));
                        unc.insert(opt.clone(), u);
                        esc_map.insert(opt.clone(), esc);
                    }
                    FieldDecisionOutput::MultiChoice {
                        field_type: "multi_choice".to_string(),
                        probs,
                        credible_intervals_95: cis,
                        confidence: conf,
                        epistemic_uncertainty: unc,
                        needs_escalation: esc_map,
                    }
                }
                "time_span" => {
                    let pres = ho.time_present_prob.unwrap_or(0.0);
                    let mut best_s = 0usize;
                    let mut best_e = 0usize;
                    if let (Some(sl), Some(el)) = (&ho.time_start_logits, &ho.time_end_logits) {
                        let mut best_sc = f32::NEG_INFINITY;
                        for s in 0..sl.len() {
                            for e in s..el.len() {
                                let sc = sl[s] + el[e];
                                if sc > best_sc {
                                    best_sc = sc;
                                    best_s = s;
                                    best_e = e;
                                }
                            }
                        }
                    }
                    let step_s = if media_frame_span.is_some() {
                        AUDIO_SEC_PER_TOKEN
                    } else {
                        1.0 / req.media.video_fps.max(1e-3)
                    };
                    FieldDecisionOutput::TimeSpan {
                        field_type: "time_span".to_string(),
                        present_prob: pres,
                        start_sec: best_s as f32 * step_s,
                        end_sec: (best_e + 1) as f32 * step_s,
                        needs_escalation: false,
                    }
                }
                "box" => FieldDecisionOutput::Box {
                    field_type: "box".to_string(),
                    present_prob: ho.box_present_prob.unwrap_or(0.0),
                    iou_conf: ho.box_iou_conf,
                    box_xyxy: ho.box_pred.unwrap_or([0.0; 4]),
                    needs_escalation: false,
                },
                "text_span" => {
                    let pres = ho.text_present_prob.unwrap_or(0.0);
                    let (mut sc, mut ec) = (0usize, 0usize);
                    if let (Some(sl), Some(el)) = (&ho.text_start_logits, &ho.text_end_logits) {
                        let n = sl.len().min(text_char_offsets.len());
                        let mut best_sc = f32::NEG_INFINITY;
                        let (mut bs, mut be) = (0, 0);
                        for s in 0..n {
                            for e in s..n {
                                let score = sl[s] + el[e];
                                if score > best_sc {
                                    best_sc = score;
                                    bs = s;
                                    be = e;
                                }
                            }
                        }
                        if n > 0 {
                            sc = text_char_offsets[bs].0;
                            ec = text_char_offsets[be].1;
                        }
                    }
                    let txt = raw_text
                        .and_then(|t| t.get(sc..ec))
                        .unwrap_or("")
                        .to_string();
                    FieldDecisionOutput::TextSpan {
                        field_type: "text_span".to_string(),
                        present_prob: pres,
                        start_char: sc,
                        end_char: ec,
                        text: txt,
                        needs_escalation: false,
                    }
                }
                _ => continue,
            };
            decisions.insert(fld.id.clone(), out);
        }

        DecisionResponse {
            request_id: req.request_id.clone(),
            backend: self.backend.name().to_string(),
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            num_prefill_tokens,
            prefix_cache_hit,
            abstain_threshold: req.abstain_threshold,
            needs_escalation: decisions.values().any(FieldDecisionOutput::needs_escalation),
            loops_executed,
            selected_block_ids,
            lm_head_faulted: self.model.is_lm_head_loaded(),
            cascade_escalated: false,
            cascade_reasoning: None,
            decisions,
        }
    }

    /// Continuous-batch System-2 Chat Completions (`B = 1..=8`) leveraging Blackwell `NVFP4` `M=1..8`
    /// Tensor Core weight sharing & CUDA Graph capture for high aggregate throughput.
    pub fn chat_complete_batch(&self, prompts: &[String], max_tokens: usize) -> Result<ChatBatchResult> {
        anyhow::ensure!(!prompts.is_empty() && prompts.len() <= 8, "batch size must be in 1..=8");
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.backend.as_cuda() {
            let m = &self.model.manifest;
            let eos_id = m.special_tokens.eos_token_id;
            let eot_id = self.tokenizer.token_to_id("<turn|>").unwrap_or(106);
            let mut prompt_id_vecs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
            for p in prompts {
                let formatted = format!("<|turn>user\n{p}<turn|>\n<|turn>model\n<|thought>\n<thought|>");
                let mut ids = vec![m.special_tokens.bos_token_id];
                ids.extend_from_slice(&encode_segment(&self.tokenizer, &formatted)?);
                prompt_id_vecs.push(ids);
            }
            let out = crate::cuda_decode_session::run_batched_chat_cuda(
                cuda,
                &self.model,
                &prompt_id_vecs,
                max_tokens,
                eos_id,
                eot_id,
            )?;
            let mut outputs = Vec::with_capacity(out.sequences.len());
            for seq in &out.sequences {
                let txt = self
                    .tokenizer
                    .decode(seq, true)
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                outputs.push(txt);
            }
            return Ok(ChatBatchResult {
                batch_size: prompts.len(),
                outputs,
                token_ids: out.sequences,
                total_generated_tokens: out.total_generated_tokens,
                prefill_ms: out.prefill_ms,
                decode_ms: out.decode_ms,
                aggregate_decode_tok_s: out.aggregate_decode_tok_s,
                per_seq_decode_tok_s: out.per_seq_decode_tok_s,
            });
        }

        // Cross-backend sequential fallback (CPU / Apple Silicon Metal)
        let t0 = Instant::now();
        let mut outputs = Vec::with_capacity(prompts.len());
        let mut token_ids = Vec::with_capacity(prompts.len());
        let mut total_gen = 0usize;
        for p in prompts {
            let r = self.chat_complete(&ChatCompletionRequest {
                model: None,
                context_id: None,
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: p.clone(),
                }],
                max_tokens,
                temperature: Some(0.0),
                stream: false,
                use_mtp: true,
                reasoning_effort: None,
                response_format: None,
                lora_adapter: None,
            })?;
            total_gen += r.completion_tokens;
            outputs.push(r.text);
            token_ids.push(r.token_ids);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let agg = (total_gen as f64) / (elapsed_ms / 1000.0).max(1e-9);
        Ok(ChatBatchResult {
            batch_size: prompts.len(),
            outputs,
            token_ids,
            total_generated_tokens: total_gen,
            prefill_ms: 0.0,
            decode_ms: elapsed_ms,
            aggregate_decode_tok_s: agg,
            per_seq_decode_tok_s: agg / (prompts.len() as f64),
        })
    }

    /// System-2 Chat Completions (`POST /v1/chat/completions`) with optional shared `context_id`,
    /// lossless **MTP / EAGLE-3 Speculative Decoding**, and OpenAI `response_format` (`json_object` / `json_schema`)!
    pub fn chat_complete(&self, req: &ChatCompletionRequest) -> Result<ChatCompletionResult> {
        let rf_spec = req
            .response_format
            .as_ref()
            .and_then(json_schema::ResponseFormatSpec::from_value);
        if let Some(spec) = rf_spec {
            let mut aug = req.clone();
            aug.response_format = None;
            aug.max_tokens = aug.max_tokens.max(192);
            let instr = spec.instruction();
            if let Some(last) = aug.messages.last_mut() {
                last.content.push_str("\n\n");
                last.content.push_str(&instr);
            } else {
                aug.messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: instr.clone(),
                });
            }
            let mut first = self.chat_complete_inner(&aug, Some("{"))?;
            if aug.reasoning_effort.is_none() && !first.text.trim_start().starts_with('{') {
                first.text = format!("{{{}", first.text);
            }
            match json_schema::enforce_response_format(&first.text, &spec) {
                Ok(canon) => {
                    first.text = canon;
                    return Ok(first);
                }
                Err(err_msg) => {
                    // Automatic 1-shot schema-repair retry!
                    let mut repair = aug.clone();
                    repair.reasoning_effort = None;
                    repair.max_tokens = repair.max_tokens.max(256);
                    repair.messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: first.text.clone(),
                    });
                    repair.messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Your JSON failed validation ({err_msg}). Output ONLY a corrected, strictly valid JSON object matching the schema."
                        ),
                    });
                    if let Ok(mut fixed) = self.chat_complete_inner(&repair, Some("{")) {
                        if !fixed.text.trim_start().starts_with('{') {
                            fixed.text = format!("{{{}", fixed.text);
                        }
                        fixed.latency_ms += first.latency_ms;
                        if let Ok(canon) = json_schema::enforce_response_format(&fixed.text, &spec) {
                            fixed.text = canon;
                            return Ok(fixed);
                        }
                    }
                    return Ok(first);
                }
            }
        }
        self.chat_complete_inner(req, None)
    }

    fn chat_complete_inner(&self, req: &ChatCompletionRequest, prefill_assistant: Option<&str>) -> Result<ChatCompletionResult> {
        let t0 = Instant::now();
        let m = &self.model.manifest;
        let d = m.hidden_size;
        let embed_scale = (d as f32).sqrt();
        let eos_id = m.special_tokens.eos_token_id;
        // Gemma 4 instruct end-of-turn stop token (`<turn|>` = 106)
        let eot_id = self.tokenizer.token_to_id("<turn|>").unwrap_or(106);
        let channel_start_id = self.tokenizer.token_to_id("<|channel>");
        let channel_end_id = self.tokenizer.token_to_id("<channel|>").unwrap_or(101);
        let enable_thinking = matches!(
            req.reasoning_effort.as_deref().map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("low" | "medium" | "high" | "on" | "true")
        );

        // Exact Google Gemma 4 canonical chat template (`<|turn>system\n<|think|>\n<turn|>\n` enables native thinking!)
        let mut prompt = String::new();
        let has_sys = req
            .messages
            .first()
            .map(|m| m.role == "system" || m.role == "developer")
            .unwrap_or(false);
        if enable_thinking && !has_sys {
            prompt.push_str("<|turn>system\n<|think|>\n<turn|>\n");
        }
        for (mi, msg) in req.messages.iter().enumerate() {
            let role = if msg.role == "assistant" { "model" } else { msg.role.as_str() };
            if mi == 0 && enable_thinking && has_sys {
                prompt.push_str(&format!("<|turn>system\n<|think|>\n{}<turn|>\n", msg.content));
            } else {
                prompt.push_str(&format!("<|turn>{}\n{}<turn|>\n", role, msg.content));
            }
        }
        // Official Gemma 4 `chat_template.jinja`: when `enable_thinking == false` (no `<|think|>`
        // in system turn), end the prompt with `<|turn>model\n` so Gemma 4 answers directly without
        // entering a thought channel (prefilling `<|channel>thought\n<channel|>` triggers unwanted
        // thought continuation on Gemma 4 E2B/E4B).
        prompt.push_str("<|turn>model\n");
        if !enable_thinking {
            if let Some(pf) = prefill_assistant {
                prompt.push_str(pf);
            }
        }

        // Only fork a `PagedContext` when `context_id` is provided; skip ephemeral `PagedContext::new`
        // allocation on the CUDA / CPU fast paths!
        let ctx_opt: Option<PagedContext> = if let Some(ref cid) = req.context_id {
            let base = self
                .contexts
                .get(cid)
                .ok_or_else(|| anyhow!("Unknown context_id: {cid}"))?;
            Some(base.fork_cow(format!("{cid}_gen")))
        } else {
            None
        };
        let base_ctx_tokens = ctx_opt.as_ref().map(|c| c.total_tokens).unwrap_or(0);

        let mut prompt_ids = Vec::new();
        if base_ctx_tokens == 0 {
            prompt_ids.push(m.special_tokens.bos_token_id);
        }
        prompt_ids.extend_from_slice(&encode_segment(&self.tokenizer, &prompt)?);
        let prompt_tokens = base_ctx_tokens + prompt_ids.len();

        // Use the 100% lossless L2/L3-resident ASCII MTP shortlist whenever the prompt is
        // predominantly ASCII (>=90% ASCII bytes) so punctuation like `—`, `’`, `•`, or `→` in
        // English/code text never disables K=3 speculative drafting (verifier always scores 262K!).
        let non_ascii_bytes = prompt.bytes().filter(|&b| b >= 0x80).count();
        let predominantly_ascii = non_ascii_bytes * 10 <= prompt.len();
        let use_ascii_shortlist = !enable_thinking && !self.mtp_shortlist_ids.is_empty() && predominantly_ascii;
        let no_pfx_cache = std::env::var("QUARTZ_NO_PREFIX_CACHE").ok().as_deref() == Some("1");

        // Fast-path: 100% persistent VRAM-resident CUDA Decode Session (0 cudaMalloc/step, 0 KV H2D/D2H,
        // 0 262K-vocab logit D2H copies, L2-resident Shortlist MTP + O(1) VRAM KV rollback!).
        // For true long-context sparse sessions (`base_ctx_tokens > 4096`), fall through to the O(k)
        // Two-Tier Sparse `cuda_sparse_decoder` (hot FP16 p-RoPE block scan + cold INT8 slabs)!
        #[cfg(feature = "cuda")]
        if base_ctx_tokens <= 4096 {
            if let Some(cuda) = self.backend.as_cuda() {
                if cuda.has_nvrtc() {
                    let base_opt = ctx_opt.as_ref().filter(|c| c.total_tokens > 0);
                    let high_effort = req.reasoning_effort.as_deref() == Some("high");
                    let sl_ids: &[u32] = if use_ascii_shortlist {
                        &self.mtp_shortlist_ids
                    } else {
                        &[]
                    };
                    let active_lora = req
                        .lora_adapter
                        .as_deref()
                        .and_then(|nm| self.loras.get(nm))
                        .map(|a| a.as_ref());
                    let ext_pfx = if !no_pfx_cache && base_opt.is_none() && prompt_ids.len() >= 16 {
                        self.prefix_cache.find_longest_prefix_kv(&prompt_ids, 16)
                    } else {
                        None
                    };
                    let ext_pfx_ref = ext_pfx.as_ref().map(|(lcp, kvs)| (*lcp, kvs.as_slice()));
                    let out = crate::cuda_decode_session::run_chat_cuda_persistent_with_embeds_lora_prefix(
                        cuda,
                        &self.model,
                        base_opt,
                        &prompt_ids,
                        None,
                        ext_pfx_ref,
                        req.max_tokens,
                        eos_id,
                        eot_id,
                        req.use_mtp,
                        high_effort,
                        sl_ids,
                        active_lora,
                    )?;
                    let (text, reasoning_content) = decode_channel_split(&self.tokenizer, &out.token_ids, channel_start_id, channel_end_id);
                    let lru_hit_rate = self
                        .contexts
                        .decode_lru
                        .lock()
                        .map(|l| l.hit_rate())
                        .unwrap_or(0.0);
                    return Ok(ChatCompletionResult {
                        text,
                        reasoning_content,
                        completion_tokens: out.token_ids.len(),
                        token_ids: out.token_ids,
                        prompt_tokens,
                        verify_steps: out.verify_steps,
                        mtp_draft_accepted: out.mtp_draft_accepted,
                        lru_hit_rate,
                        ttft_ms: out.ttft_ms,
                        decode_tok_s: out.decode_tok_s,
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
            }
        }

        // Fast-path: 100% persistent Zero-Alloc CPU Decode Session (0 ctx.clone(), 0 per-layer Vec allocs,
        // parallel head GQA, zero-tanh parallel 262K lm_head argmax, L3 Shortlist MTP + N-gram lookup
        // + PrefixKvCache reuse across repeated chat/escalate prompts!)
        let is_metal = {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                self.backend.as_metal().is_some()
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                false
            }
        };
        if !is_metal && base_ctx_tokens <= 4096 && std::env::var("QUARTZ_NO_CPU_SESSION").is_err() {
            let base_opt = ctx_opt.as_ref().filter(|c| c.total_tokens > 0);
            let high_effort = req.reasoning_effort.as_deref() == Some("high");
            let shortlist_lm = if req.use_mtp && use_ascii_shortlist {
                self.cpu_shortlist_lm
                    .get_or_init(|| mtp::CpuShortlistLmHead::build(&self.model, &self.mtp_shortlist_ids).ok())
                    .as_ref()
            } else {
                None
            };
            let packed_cache = self
                .cpu_packed_weights
                .get_or_init(|| cpu_decode_session::CpuPackedWeightCache::build(&self.model))
                .as_ref();
            let ext_pfx = if !no_pfx_cache && base_opt.is_none() && prompt_ids.len() >= 16 {
                self.prefix_cache.find_longest_prefix_kv(&prompt_ids, 16)
            } else {
                None
            };
            let ext_pfx_ref = ext_pfx.as_ref().map(|(lcp, kvs)| (*lcp, kvs.as_slice()));
            let should_capture_pfx =
                !no_pfx_cache && base_opt.is_none() && prompt_ids.len() >= 16 && prompt_ids.len() <= 4096;
            let out = crate::cpu_decode_session::run_chat_cpu_persistent_with_prefix(
                self.backend.as_ref(),
                &self.model,
                base_opt,
                &prompt_ids,
                ext_pfx_ref,
                should_capture_pfx,
                req.max_tokens,
                eos_id,
                eot_id,
                req.use_mtp,
                high_effort,
                shortlist_lm,
                packed_cache,
            )?;
            if let Some(cap_kvs) = out.captured_prefix_kv {
                self.prefix_cache.insert_lru(crate::decoder::CachedPrefix {
                    prefix_len: prompt_ids.len(),
                    input_ids: prompt_ids.clone(),
                    state_span: (0, prompt_ids.len()),
                    ponder_positions: Vec::new(),
                    media_frame_span: None,
                    video_frame_spans: Vec::new(),
                    image_token_span: None,
                    image_grid_hw: None,
                    text_token_span: None,
                    text_char_offsets: Vec::new(),
                    layer_kvs: cap_kvs,
                    final_hidden: Vec::new(),
                });
            }
            let (text, reasoning_content) = decode_channel_split(&self.tokenizer, &out.token_ids, channel_start_id, channel_end_id);
            let lru_hit_rate = self
                .contexts
                .decode_lru
                .lock()
                .map(|l| l.hit_rate())
                .unwrap_or(0.0);
            return Ok(ChatCompletionResult {
                text,
                reasoning_content,
                completion_tokens: out.token_ids.len(),
                token_ids: out.token_ids,
                prompt_tokens,
                verify_steps: out.verify_steps,
                mtp_draft_accepted: out.mtp_draft_accepted,
                lru_hit_rate,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let mut ctx = ctx_opt.unwrap_or_else(|| {
            let unique_globals = m.unique_global_layers();
            let full_hd = m
                .layer_types
                .iter()
                .zip(m.layer_head_dims.iter())
                .find(|(lt, _)| lt.as_str() == "full_attention")
                .map(|(_, &hd)| hd)
                .unwrap_or(512);
            let (half, r) = prope_split_dims(full_hd, m.rope_full_partial_rotary_factor);
            let kv_heads = m
                .layer_types
                .iter()
                .zip(m.layer_kv_heads.iter())
                .find(|(lt, _)| lt.as_str() == "full_attention")
                .map(|(_, &kvh)| kvh)
                .unwrap_or(m.num_key_value_heads);
            PagedContext::new("ephemeral_chat".into(), d, &unique_globals, kv_heads, full_hd, (half - r) * 2)
        });

        let mut p_embeds = vec![0.0f32; prompt_ids.len() * d];
        for (t, &tid) in prompt_ids.iter().enumerate() {
            self.model.gather_row_f32(
                "backbone.language_model.embed_tokens.weight",
                tid as usize,
                embed_scale,
                &mut p_embeds[t * d..(t + 1) * d],
            )?;
        }

        let top_k = m.quartz.default_top_k_blocks.max(16);
        let (prefill_h, prefill_stats) = if ctx.total_tokens > 0 {
            run_sparse_query_with_loops_pinned(
                self.backend.as_ref(),
                &self.model,
                &mut ctx,
                true,
                &self.contexts.decode_lru,
                &prompt_ids,
                &p_embeds,
                1,
                top_k,
                0.02,
                &[],
            )?
        } else {
            let h = ingest_chunk_into_context(
                self.backend.as_ref(),
                &self.model,
                &mut ctx,
                &self.contexts.decode_lru,
                &prompt_ids,
                &p_embeds,
                &[],
                &[],
            )?;
            (
                h,
                crate::sparse_decoder::QuartzDecodeStats {
                    loops_executed: 1,
                    selected_blocks: Vec::new(),
                    pass_deltas: Vec::new(),
                    lru_hit_rate: 0.0,
                },
            )
        };
        let pinned_blocks = prefill_stats.selected_blocks;

        let mut last_h = prefill_h[(prompt_ids.len() - 1) * d..].to_vec();
        let first_res = lm_head_argmax(self.backend.as_ref(), &self.model, &last_h, 1)?;
        let (mut cur_tok, _, mut cur_ent) = first_res[0];
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_decode = Instant::now();

        let mut generated: Vec<u32> = Vec::with_capacity(req.max_tokens);
        let mut verify_steps = 0usize;
        let mut mtp_draft_accepted = 0usize;
        let high_effort = req.reasoning_effort.as_deref() == Some("high");

        let is_stop = |t: u32| t == eos_id || t == eot_id;

        while generated.len() < req.max_tokens && !is_stop(cur_tok) {
            // Attempt MTP speculative draft if enabled & model has MTP weights
            let drafts = if req.use_mtp && m.quartz.mtp_num_steps > 0 {
                draft_greedy_mtp(self.backend.as_ref(), &self.model, &last_h, cur_tok, m.quartz.mtp_num_steps)?
            } else {
                Vec::new()
            };

            let mut step_toks = Vec::with_capacity(1 + drafts.len());
            step_toks.push(cur_tok);
            step_toks.extend_from_slice(&drafts);

            let mut step_embeds = vec![0.0f32; step_toks.len() * d];
            for (i, &tid) in step_toks.iter().enumerate() {
                self.model.gather_row_f32(
                    "backbone.language_model.embed_tokens.weight",
                    tid as usize,
                    embed_scale,
                    &mut step_embeds[i * d..(i + 1) * d],
                )?;
            }

            // Adaptive T=2 loop trigger when reasoning_effort="high" or top-2 entropy is high
            let step_loops = if high_effort || cur_ent > 0.55 { 2 } else { 1 };
            let (step_h, _stats, kv) = sparse_decoder::prepare_sparse_query(
                self.backend.as_ref(),
                &self.model,
                &ctx,
                true,
                &self.contexts.decode_lru,
                &step_toks,
                &step_embeds,
                step_loops,
                top_k,
                0.02,
                &pinned_blocks,
            )?;
            verify_steps += 1;

            let v_res = lm_head_argmax(self.backend.as_ref(), &self.model, &step_h, step_toks.len())?;

            if drafts.is_empty() {
                kv.commit(&mut ctx, &step_toks);
                generated.push(cur_tok);
                let (nxt_id, _, nxt_ent) = v_res[0];
                cur_tok = nxt_id;
                cur_ent = nxt_ent;
                last_h = step_h[..d].to_vec();
            } else {
                let verify_ids: Vec<u32> = v_res.iter().map(|&(id, _, _)| id).collect();
                let (accepted, n_acc) = verify_speculative_greedy_ids(cur_tok, &drafts, &verify_ids);
                mtp_draft_accepted += n_acc;

                // The verifier prediction is the next input and has no KV yet.
                kv.commit(&mut ctx, &step_toks[..1 + n_acc]);

                for &tok in &accepted[..accepted.len() - 1] {
                    if is_stop(tok) || generated.len() >= req.max_tokens {
                        cur_tok = eos_id;
                        break;
                    }
                    generated.push(tok);
                }
                if !is_stop(cur_tok) {
                    cur_tok = *accepted.last().unwrap();
                    let h_idx = n_acc.min(step_toks.len() - 1);
                    last_h = step_h[h_idx * d..(h_idx + 1) * d].to_vec();
                    cur_ent = v_res[h_idx].2;
                }
            }
        }

        let decode_sec = t_decode.elapsed().as_secs_f64().max(1e-6);
        let decode_tok_s = (generated.len().saturating_sub(1) as f64) / decode_sec;
        let (text, reasoning_content) = decode_channel_split(&self.tokenizer, &generated, channel_start_id, channel_end_id);
        let lru_hit_rate = self.contexts.decode_lru.lock().map(|l| l.hit_rate()).unwrap_or(0.0);

        Ok(ChatCompletionResult {
            text,
            reasoning_content,
            completion_tokens: generated.len(),
            token_ids: generated,
            prompt_tokens,
            verify_steps,
            mtp_draft_accepted,
            lru_hit_rate,
            ttft_ms,
            decode_tok_s,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Hybrid System 1 -> System 2 (`POST /v1/escalate`):
    /// Runs `/v1/decide` first; if `needs_escalation` or a `trigger_class` fires, immediately runs
    /// System-2 rationale generation grounded in the original media/context, decision schema, and
    /// chosen verdict (off the ALREADY-HOT `ContextHandle` when `context_id` is supplied).
    pub fn escalate(&self, req: &EscalateRequest) -> Result<EscalateResponse> {
        let dec = self.decide(&req.decision)?;
        if !dec.should_generate_rationale(&req.trigger_classes) {
            return Ok(EscalateResponse {
                decision: dec,
                escalated: false,
                rationale: None,
            });
        }

        // If the caller sent inline non-text media (image/audio/video) without a persistent
        // `context_id`, mount an ephemeral context for the rationale turn and clean it up after.
        let mut ephemeral_ctx_id: Option<String> = None;
        let rationale_ctx_id = if req.decision.context_id.is_some() {
            req.decision.context_id.clone()
        } else if req.decision.media.has_non_text_media() {
            let created = self.create_context(&req.decision.media)?;
            ephemeral_ctx_id = Some(created.context_id.clone());
            Some(created.context_id)
        } else {
            None
        };

        let prompt = build_escalate_rationale_prompt(req, &dec, ephemeral_ctx_id.is_some());
        let chat_req = ChatCompletionRequest {
            model: None,
            context_id: rationale_ctx_id,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: prompt,
            }],
            max_tokens: req.max_rationale_tokens,
            temperature: Some(0.0),
            stream: false,
            reasoning_effort: req.rationale_reasoning_effort.clone(),
            use_mtp: true,
            response_format: None,
            lora_adapter: None,
        };
        let rationale_res = self.chat_complete(&chat_req);
        if let Some(ref cid) = ephemeral_ctx_id {
            self.delete_context(cid);
        }
        let rationale = rationale_res?;
        Ok(EscalateResponse {
            decision: dec,
            escalated: true,
            rationale: Some(rationale),
        })
    }
}

/// Build a grounded rationale prompt for `/v1/escalate` containing the inline text context
/// (when not already mounted in a `context_id`), the schema questions/options, the structured
/// decision verdict, and the caller's `rationale_prompt`.
pub fn build_escalate_rationale_prompt(
    req: &EscalateRequest,
    dec: &DecisionResponse,
    inline_media_mounted: bool,
) -> String {
    let mut prompt = String::new();

    if req.decision.context_id.is_none() && !inline_media_mounted {
        if let Some(ref txt) = req.decision.media.text {
            if !txt.trim().is_empty() {
                prompt.push_str("Context:\n");
                prompt.push_str(txt.trim());
                prompt.push_str("\n\n");
            }
        }
    }

    if !req.decision.schema.is_empty() {
        prompt.push_str("Decision summary:\n");
        for fld in &req.decision.schema {
            prompt.push_str(&format!("- Field `{}` ({}):\n", fld.id, fld.field_type));
            if !fld.question.trim().is_empty() {
                prompt.push_str(&format!("  Question: {}\n", fld.question.trim()));
            }
            if !fld.options.is_empty() {
                prompt.push_str(&format!("  Options: {}\n", fld.options.join(", ")));
            }
            if let Some(out) = dec.decisions.get(&fld.id) {
                match out {
                    FieldDecisionOutput::Categorical {
                        decision,
                        best_option,
                        confidence,
                        needs_escalation,
                        ..
                    } => {
                        if decision == best_option {
                            prompt.push_str(&format!(
                                "  Selected: {} (confidence: {:.2}, needs_escalation: {})\n",
                                decision, confidence, needs_escalation
                            ));
                        } else {
                            prompt.push_str(&format!(
                                "  Selected: {} (top_option: {}, confidence: {:.2}, needs_escalation: {})\n",
                                decision, best_option, confidence, needs_escalation
                            ));
                        }
                    }
                    FieldDecisionOutput::Score {
                        decision,
                        best_option,
                        expected_score,
                        confidence,
                        needs_escalation,
                        ..
                    } => {
                        prompt.push_str(&format!(
                            "  Selected: {} (best_option: {}, expected_score: {:.2}, confidence: {:.2}, needs_escalation: {})\n",
                            decision, best_option, expected_score, confidence, needs_escalation
                        ));
                    }
                    FieldDecisionOutput::MultiChoice { probs, .. } => {
                        let summary: Vec<String> = probs
                            .iter()
                            .map(|(k, p)| format!("{k}={p:.2}"))
                            .collect();
                        prompt.push_str(&format!("  Probabilities: {}\n", summary.join(", ")));
                    }
                    FieldDecisionOutput::TimeSpan {
                        present_prob,
                        start_sec,
                        end_sec,
                        ..
                    } => {
                        prompt.push_str(&format!(
                            "  TimeSpan: {:.2}s..{:.2}s (present_prob: {:.2})\n",
                            start_sec, end_sec, present_prob
                        ));
                    }
                    FieldDecisionOutput::Box {
                        present_prob,
                        box_xyxy,
                        ..
                    } => {
                        prompt.push_str(&format!(
                            "  Box: [{:.3}, {:.3}, {:.3}, {:.3}] (present_prob: {:.2})\n",
                            box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3], present_prob
                        ));
                    }
                    FieldDecisionOutput::TextSpan {
                        present_prob,
                        text,
                        ..
                    } => {
                        prompt.push_str(&format!(
                            "  TextSpan: {:?} (present_prob: {:.2})\n",
                            text, present_prob
                        ));
                    }
                }
            }
        }
        prompt.push('\n');
    }

    let instruction = req
        .rationale_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Explain concisely what evidence supports the structured decision above and resolve any ambiguity.");
    prompt.push_str("Task:\n");
    prompt.push_str(instruction);
    prompt
}

enum ScoreVerification<'a> {
    Votes(&'a std::collections::HashMap<String, f32>),
    Choice(&'a str),
}

/// Blend S2 into S1 and return the expected zero-based index in schema order.
fn blend_score(
    options: &[String],
    probs: &mut BTreeMap<String, f32>,
    verification: ScoreVerification<'_>,
    w_s2: f32,
) -> f32 {
    let w_s1 = 1.0 - w_s2;
    let mut sum = 0.0;
    for (label, p) in probs.iter_mut() {
        let s2 = match verification {
            ScoreVerification::Votes(votes) => votes.get(label).copied().unwrap_or(0.0),
            ScoreVerification::Choice(choice) => f32::from(label == choice),
        };
        *p = w_s1 * *p + w_s2 * s2;
        sum += *p;
    }
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for p in probs.values_mut() {
            *p *= inv;
        }
    }
    options
        .iter()
        .enumerate()
        .map(|(i, label)| i as f32 * probs.get(label).copied().unwrap_or(0.0))
        .sum()
}

/// Extract the final chosen option from a concise System-2 CoT cascade response.
/// Fields of an inline text decision that the cascade must verify with S2: categorical or score
/// outputs with at least two options whose S1 confidence is strictly below the request threshold.
/// Empty when the cascade is off (no threshold, or a threshold `<= 0`); confidence equal to the
/// threshold skips verification, and a threshold above 1.0 (`always`) selects every eligible field.
fn text_cascade_targets<'a>(
    req: &'a DecisionRequest,
    resp: &DecisionResponse,
) -> Vec<(&'a SchemaFieldRequest, f32, String)> {
    let Some(thresh) = req.cascade_conf_threshold.filter(|t| *t > 0.0) else {
        return Vec::new();
    };
    let mut targets = Vec::new();
    for fld in &req.schema {
        if fld.options.len() < 2 {
            continue;
        }
        let (s1_conf, s1_best) = match resp.decisions.get(&fld.id) {
            Some(FieldDecisionOutput::Categorical { confidence, best_option, .. }) => (*confidence, best_option.clone()),
            Some(FieldDecisionOutput::Score { confidence, best_option, .. }) => (*confidence, best_option.clone()),
            _ => continue,
        };
        if s1_conf >= thresh {
            continue;
        }
        targets.push((fld, s1_conf, s1_best));
    }
    targets
}

/// Blends the tied-logit readout into the schema-head response for the single field of an
/// `"ensemble"` request (0.35 head + 0.65 logit, renormalized), updating the winner, confidence
/// and expected score in place.
fn blend_ensemble_readout(req: &DecisionRequest, head: &mut DecisionResponse, logit: &DecisionResponse) {
    let fid = &req.schema[0].id;
    if let (Some(out_h), Some(out_l)) = (head.decisions.get_mut(fid), logit.decisions.get(fid)) {
        let (probs_h, probs_l) = match (&*out_h, out_l) {
            (FieldDecisionOutput::Categorical { probs: ph, .. }, FieldDecisionOutput::Categorical { probs: pl, .. })
            | (FieldDecisionOutput::Score { probs: ph, .. }, FieldDecisionOutput::Score { probs: pl, .. }) => (ph.clone(), pl.clone()),
            _ => (BTreeMap::new(), BTreeMap::new()),
        };
        if !probs_h.is_empty() && probs_h.len() == probs_l.len() {
            let mut blended = BTreeMap::new();
            let mut sum = 0.0f32;
            for (k, &vh) in &probs_h {
                let vl = probs_l.get(k).copied().unwrap_or(0.0);
                let v = 0.35 * vh + 0.65 * vl;
                blended.insert(k.clone(), v);
                sum += v;
            }
            if sum > 0.0 {
                for v in blended.values_mut() {
                    *v /= sum;
                }
            }
            let (best_k, best_p) = blended
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, &v)| (k.clone(), v))
                .unwrap_or_default();
            match out_h {
                FieldDecisionOutput::Categorical { decision, best_option, probs, confidence, .. } => {
                    *probs = blended;
                    *best_option = best_k.clone();
                    *decision = best_k;
                    *confidence = best_p;
                }
                FieldDecisionOutput::Score { decision, best_option, probs, confidence, expected_score, .. } => {
                    let mut ev = 0.0f32;
                    for (i, opt) in req.schema[0].options.iter().enumerate() {
                        ev += (i as f32) * blended.get(opt).copied().unwrap_or(0.0);
                    }
                    *probs = blended;
                    *best_option = best_k.clone();
                    *decision = best_k;
                    *confidence = best_p;
                    *expected_score = ev;
                }
                _ => {}
            }
        }
    }
}

/// Scores an eligible inline text request with the `"logit"` or `"ensemble"` readout, then runs
/// `cascade` exactly once on the final S1 result (for ensemble: after blending, so the threshold
/// sees the blended confidence). The scorers and verifier are injected so the routing is testable
/// without model weights.
fn decide_inline_readout(
    ensemble: bool,
    req: &DecisionRequest,
    head: impl FnOnce() -> Result<DecisionResponse>,
    logit: impl FnOnce() -> Result<DecisionResponse>,
    cascade: impl FnOnce(&mut DecisionResponse) -> Result<()>,
) -> Result<DecisionResponse> {
    let mut resp = if ensemble {
        let mut r_head = head()?;
        let r_logit = logit()?;
        blend_ensemble_readout(req, &mut r_head, &r_logit);
        r_head.latency_ms += r_logit.latency_ms;
        r_head
    } else {
        logit()?
    };
    cascade(&mut resp)?;
    Ok(resp)
}

fn parse_cascade_choice(text: &str, options: &[String]) -> Option<String> {
    if text.is_empty() || options.is_empty() {
        return None;
    }
    // Extract canonical short label before `:` when option is formatted as `"label: description"`
    let opt_keys: Vec<(String, Option<String>)> = options
        .iter()
        .map(|o| {
            let full = o.trim().to_lowercase();
            let pref = o
                .split_once(':')
                .map(|(l, _)| l.trim().to_lowercase())
                .filter(|l| !l.is_empty() && l.len() < full.len());
            (full, pref)
        })
        .collect();

    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    // 1. Check explicit `FINAL:` / `ANSWER:` / `VERDICT:` line from the bottom up
    for line in lines.iter().rev().take(8) {
        let up = line.to_uppercase();
        for tag in ["FINAL:", "ANSWER:", "CHOICE:", "VERDICT:"] {
            if let Some(pos) = up.find(tag) {
                let raw = line[pos + tag.len()..]
                    .trim()
                    .trim_matches(|c: char| matches!(c, '*' | '"' | '\'' | '`' | '.' | ';' | ':' | '[' | ']' | '<' | '>'));
                let raw_low = raw.to_lowercase();
                if raw_low.is_empty() {
                    continue;
                }
                let raw_pref = raw_low.split_once(':').map(|(l, _)| l.trim()).unwrap_or(&raw_low);
                // 1a. Exact match on full option or label prefix
                for (i, (full, pref)) in opt_keys.iter().enumerate() {
                    if raw_low == *full || pref.as_deref() == Some(raw_low.as_str()) || pref.as_deref() == Some(raw_pref) {
                        return Some(options[i].clone());
                    }
                }
                // 1b. Substring match (prefer longest matching option/prefix)
                let mut best: Option<(usize, usize)> = None;
                for (i, (full, pref)) in opt_keys.iter().enumerate() {
                    if raw_low.contains(full.as_str()) {
                        if best.map(|(_, l)| full.len() > l).unwrap_or(true) {
                            best = Some((i, full.len()));
                        }
                    } else if let Some(p) = pref {
                        if raw_low.contains(p.as_str()) {
                            if best.map(|(_, l)| p.len() > l).unwrap_or(true) {
                                best = Some((i, p.len()));
                            }
                        }
                    } else if raw_low.len() >= 3 && full.starts_with(raw_low.as_str()) {
                        if best.map(|(_, l)| raw_low.len() > l).unwrap_or(true) {
                            best = Some((i, raw_low.len()));
                        }
                    }
                }
                if let Some((idx, _)) = best {
                    return Some(options[idx].clone());
                }
            }
        }
    }
    // 2. Fallback: last occurrence of any full option or label prefix (case-insensitive)
    let low_all = text.to_lowercase();
    let mut best_pos: Option<usize> = None;
    let mut best_opt: Option<String> = None;
    for (i, (full, pref)) in opt_keys.iter().enumerate() {
        let pos = low_all.rfind(full.as_str()).or_else(|| {
            pref.as_deref()
                .filter(|p| p.len() >= 3)
                .and_then(|p| low_all.rfind(p))
        });
        if let Some(p) = pos {
            if best_pos.map(|bp| p > bp).unwrap_or(true) {
                best_pos = Some(p);
                best_opt = Some(options[i].clone());
            }
        }
    }
    best_opt
}

fn box_iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ba = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let uni = aa + ba - inter;
    if uni > 1e-7 { inter / uni } else { 0.0 }
}

/// Parse Gemma 4's native `{"box_2d": [ymin, xmin, ymax, xmax]}` (0..1000 integer grid) -> `[x1, y1, x2, y2]` in `[0, 1]`.
/// Handles both bare objects `{"box_2d": [...]}` and JSON arrays `[{"box_2d": [...]}]`.
pub fn parse_box_2d_json(text: &str) -> Option<[f32; 4]> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find('[') {
        let start = pos + rel + 1;
        let Some(end_rel) = text[start..].find(']') else {
            break;
        };
        let inside = &text[start..start + end_rel];
        // If this `[` is an outer JSON array containing a nested `[`, advance to the inner `[`!
        if !inside.contains('[') {
            let nums: Vec<f32> = inside
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect();
            if nums.len() == 4 {
                let max_v = nums.iter().copied().fold(0.0f32, f32::max);
                let scale = if max_v <= 1.05 { 1.0f32 } else { 1000.0f32 };
                let y1 = (nums[0] / scale).clamp(0.0, 1.0);
                let x1 = (nums[1] / scale).clamp(0.0, 1.0);
                let y2 = (nums[2] / scale).clamp(0.0, 1.0);
                let x2 = (nums[3] / scale).clamp(0.0, 1.0);
                if x2 > x1 + 1e-3 && y2 > y1 + 1e-3 {
                    return Some([x1, y1, x2, y2]);
                }
            }
        }
        pos = start;
        if pos >= bytes.len() {
            break;
        }
    }
    None
}

#[cfg(test)]
mod cascade_tests {
    use super::{
        DecisionRequest, DecisionResponse, EscalateRequest, FieldDecisionOutput, MediaPayload,
        SchemaFieldRequest, build_escalate_rationale_prompt, decode_channel_split,
        parse_box_2d_json, parse_cascade_choice, strip_text_thinking,
    };
    use std::collections::BTreeMap;
    use tokenizers::Tokenizer;

    #[test]
    fn vote_and_choice_blends_use_zero_based_schema_order() {
        use super::{ScoreVerification, blend_score};

        let options = ["low", "medium", "high"].map(String::from);
        let mut vote_probs = BTreeMap::from([
            ("low".into(), 0.5),
            ("medium".into(), 0.25),
            ("high".into(), 0.25),
        ]);
        let mut choice_probs = vote_probs.clone();
        let votes = std::collections::HashMap::from([("low".into(), 1.0)]);
        let vote = blend_score(
            &options,
            &mut vote_probs,
            ScoreVerification::Votes(&votes),
            0.5,
        );
        let choice = blend_score(
            &options,
            &mut choice_probs,
            ScoreVerification::Choice("low"),
            0.5,
        );

        assert_eq!(vote_probs, choice_probs);
        assert_eq!(vote, choice);
        assert_eq!(vote, 0.375); // 0 * 0.75 + 1 * 0.125 + 2 * 0.125
    }

    #[test]
    fn split_votes_preserve_probability_on_nonwinning_scores() {
        use super::{ScoreVerification, blend_score};

        let options = ["low", "medium", "high"].map(String::from);
        let mut probs = BTreeMap::from([
            ("low".into(), 0.0),
            ("medium".into(), 1.0),
            ("high".into(), 0.0),
        ]);
        let votes = std::collections::HashMap::from([("low".into(), 0.75), ("high".into(), 0.25)]);
        let score = blend_score(&options, &mut probs, ScoreVerification::Votes(&votes), 0.5);

        assert_eq!(options.map(|label| probs[&label]), [0.375, 0.5, 0.125]);
        assert_eq!(score, 0.75); // 0 * 0.375 + 1 * 0.5 + 2 * 0.125
    }

    #[test]
    fn initial_verification_chat_budget() {
        let mut req: DecisionRequest = serde_json::from_str(r#"{"schema":[]}"#).unwrap();
        let budget = |req: &DecisionRequest| req.initial_verification_chat("verify".into(), None).max_tokens;
        assert_eq!(budget(&req), 384);
        req.cascade_reasoning_effort = Some("high".into());
        assert_eq!(budget(&req), 1024);

        for tokens in [1, 31, 2049, 4096] {
            let req = serde_json::from_value(serde_json::json!({
                "schema": [],
                "cascade_reasoning_effort": "high",
                "cascade_max_tokens": tokens
            })).unwrap();
            assert_eq!(budget(&req), tokens);
        }
    }

    fn mock_gemma_tokenizer() -> Tokenizer {
        let spec = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 100, "content": "<|channel>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 101, "content": "<channel|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "thought\n": 1,
                    "Thinking": 2,
                    "Process:": 3,
                    "missing": 4,
                    "Both": 5,
                    "fix": 6,
                    "retry": 7,
                    "logic.": 8
                },
                "unk_token": "<unk>"
            }
        });
        Tokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).unwrap()
    }

    #[test]
    fn test_parse_cascade_choice() {
        let opts = vec!["18 hours".to_string(), "19 hours".to_string(), "20 hours".to_string()];
        assert_eq!(
            parse_cascade_choice("Wed=2, Thu=7, Fri=7, Mon=3 -> 19.\nFINAL: 19 hours", &opts).as_deref(),
            Some("19 hours")
        );
        assert_eq!(
            parse_cascade_choice("Not 18 hours. Answer: **20 hours**.", &opts).as_deref(),
            Some("20 hours")
        );
        assert_eq!(
            parse_cascade_choice("Therefore the answer is 18 hours.", &opts).as_deref(),
            Some("18 hours")
        );
        assert_eq!(
            parse_box_2d_json("```json\n{\"box_2d\": [291, 725, 553, 765]}\n```"),
            Some([0.725, 0.291, 0.765, 0.553])
        );
        assert_eq!(
            parse_box_2d_json("```json\n[\n  {\"box_2d\": [247, 326, 755, 684], \"label\": \"the bus\"}\n]\n```"),
            Some([0.326, 0.247, 0.684, 0.755])
        );
    }

    #[test]
    fn test_strip_text_thinking() {
        assert_eq!(
            strip_text_thinking("<think>step 1\nstep 2</think>\nBoth modify the retry timeout."),
            (
                "Both modify the retry timeout.".to_string(),
                Some("step 1\nstep 2".to_string())
            )
        );
        assert_eq!(
            strip_text_thinking("<think>truncated reasoning without close"),
            (
                "".to_string(),
                Some("truncated reasoning without close".to_string())
            )
        );
        assert_eq!(
            strip_text_thinking("thought Thinking Process: 1. Analyze the Request..."),
            (
                "".to_string(),
                Some("Thinking Process: 1. Analyze the Request...".to_string())
            )
        );
        assert_eq!(
            strip_text_thinking("thought\n1. Check proposals"),
            ("".to_string(), Some("1. Check proposals".to_string()))
        );
        assert_eq!(
            strip_text_thinking("Normal concise rationale sentence."),
            ("Normal concise rationale sentence.".to_string(), None)
        );
    }

    #[test]
    fn test_decode_channel_split_closed_and_truncated() {
        let tok = mock_gemma_tokenizer();
        let ch_start = tok.token_to_id("<|channel>");
        let ch_end = tok.token_to_id("<channel|>").unwrap();
        let ids_closed = vec![
            ch_start.unwrap(),
            1, // "thought\n"
            2, // "Thinking"
            3, // "Process:"
            ch_end,
            5, // "Both"
            6, // "fix"
            7, // "retry"
            8, // "logic."
        ];
        let (text, reasoning) = decode_channel_split(&tok, &ids_closed, ch_start, ch_end);
        assert_eq!(text, "Both fix retry logic.");
        assert_eq!(reasoning.as_deref(), Some("Thinking Process:"));

        // Truncated inside thought (no `<channel|>` emitted): never leak thought into `text`.
        let ids_truncated = vec![ch_start.unwrap(), 1, 2, 3, 4];
        let (text_t, reasoning_t) = decode_channel_split(&tok, &ids_truncated, ch_start, ch_end);
        assert_eq!(text_t, "");
        assert_eq!(reasoning_t.as_deref(), Some("Thinking Process: missing"));

        // Closed `<channel|>` with empty post: never fall back to leaking the thought into `text`.
        let ids_empty_post = vec![ch_start.unwrap(), 1, 2, 3, ch_end];
        let (text_e, reasoning_e) = decode_channel_split(&tok, &ids_empty_post, ch_start, ch_end);
        assert_eq!(text_e, "");
        assert_eq!(reasoning_e.as_deref(), Some("Thinking Process:"));
    }

    fn resolved_choice_response() -> DecisionResponse {
        let mut decisions = BTreeMap::new();
        let mut probs = BTreeMap::new();
        probs.insert("none".to_string(), 0.14);
        probs.insert("T-0513".to_string(), 0.86);
        let mut cis = BTreeMap::new();
        cis.insert("none".to_string(), [0.05, 0.25]);
        cis.insert("T-0513".to_string(), [0.75, 0.95]);
        decisions.insert(
            "pick".to_string(),
            FieldDecisionOutput::Categorical {
                field_type: "choice".to_string(),
                decision: "T-0513".to_string(),
                best_option: "T-0513".to_string(),
                probs,
                credible_intervals_95: cis,
                confidence: 0.86,
                epistemic_uncertainty: 0.08,
                evidence_strength: 12.0,
                needs_escalation: false,
            },
        );
        DecisionResponse {
            request_id: "qesc_1".to_string(),
            backend: "cuda".to_string(),
            latency_ms: 42.0,
            num_prefill_tokens: 64,
            prefix_cache_hit: false,
            abstain_threshold: 0.4,
            needs_escalation: false,
            loops_executed: 1,
            selected_block_ids: vec![],
            lm_head_faulted: false,
            cascade_escalated: false,
            cascade_reasoning: None,
            decisions,
        }
    }

    #[test]
    fn resolved_cascade_skips_rationale_unless_winner_triggers_it() {
        let mut dec = resolved_choice_response();
        // Both vote and ordinary verification clear the field before finalization.
        dec.needs_escalation = true;
        dec.cascade_escalated = true;
        dec.finish_text_cascade(&["FINAL: T-0513".into()]);
        assert!(!dec.needs_escalation);
        assert!(dec.cascade_escalated);
        assert!(!dec.should_generate_rationale(&[]));
        assert!(!dec.should_generate_rationale(&["none".into()]));
        assert!(dec.should_generate_rationale(&["T-0513".into()]));
    }

    #[test]
    fn failed_score_verification_keeps_rationale_pending() {
        let mut dec = resolved_choice_response();
        dec.decisions.insert(
            "risk".into(),
            FieldDecisionOutput::Score {
                field_type: "score".into(),
                decision: "uncertain".into(),
                best_option: "high".into(),
                expected_score: 1.6,
                expected_score_ci_95: [1.1, 2.0],
                probs: BTreeMap::from([("low".into(), 0.4), ("high".into(), 0.6)]),
                credible_intervals_95: BTreeMap::new(),
                confidence: 0.6,
                epistemic_uncertainty: 0.7,
                evidence_strength: 3.0,
                needs_escalation: true,
            },
        );
        dec.needs_escalation = true;
        dec.cascade_escalated = true;
        dec.finish_text_cascade(&["FINAL: T-0513".into(), "unparseable".into()]);
        assert!(dec.needs_escalation);
        assert!(dec.should_generate_rationale(&[]));

        if let FieldDecisionOutput::Score { decision, needs_escalation, .. } =
            dec.decisions.get_mut("risk").unwrap()
        {
            *decision = "high".into();
            *needs_escalation = false;
        }
        dec.finish_text_cascade(&["FINAL: high".into()]);
        assert!(!dec.needs_escalation);
        assert!(dec.should_generate_rationale(&["high".into()]));
    }

    #[test]
    fn cascade_preserves_multi_choice_flags_per_response() {
        let mut batch = [resolved_choice_response(), resolved_choice_response()];
        for (dec, uncertain) in batch.iter_mut().zip([true, false]) {
            dec.needs_escalation = true;
            dec.cascade_escalated = true;
            dec.decisions.insert(
                "tags".into(),
                FieldDecisionOutput::MultiChoice {
                    field_type: "multi_choice".into(),
                    probs: BTreeMap::new(),
                    credible_intervals_95: BTreeMap::new(),
                    confidence: BTreeMap::new(),
                    epistemic_uncertainty: BTreeMap::new(),
                    needs_escalation: BTreeMap::from([("a".into(), false), ("b".into(), uncertain)]),
                },
            );
            dec.finish_text_cascade(&["FINAL: T-0513".into()]);
        }
        assert!(batch[0].needs_escalation);
        assert!(batch[0].should_generate_rationale(&[]));
        assert!(!batch[1].needs_escalation);
    }

    #[test]
    fn test_build_escalate_rationale_prompt_includes_media_schema_and_decision() {
        let req: EscalateRequest = serde_json::from_value(serde_json::json!({
            "decision": {
                "media": { "text": "New proposal: Add retry backoff.\n\nEarlier proposals:\n- T-0513 (proposed): Add exponential backoff on retries." },
                "schema": [
                    {
                        "id": "pick",
                        "type": "choice",
                        "options": ["none", "T-0513"],
                        "question": "Is the new proposal the same change as one of the earlier proposals?"
                    }
                ],
                "cascade_conf_threshold": 0.75,
                "cascade_reasoning_effort": "low",
                "max_loops": 1
            },
            "trigger_classes": ["T-0513"],
            "max_rationale_tokens": 96,
            "rationale_prompt": "In one concise sentence, explain which change the two proposals have in common."
        }))
        .unwrap();

        // Rationale reasoning effort must default to None (thinking disabled).
        assert!(req.rationale_reasoning_effort.is_none());

        let dec = resolved_choice_response();
        let prompt = build_escalate_rationale_prompt(&req, &dec, false);
        assert!(prompt.contains("New proposal: Add retry backoff."));
        assert!(prompt.contains("T-0513 (proposed): Add exponential backoff on retries."));
        assert!(prompt.contains("Field `pick` (choice):"));
        assert!(prompt.contains("Options: none, T-0513"));
        assert!(prompt.contains("Selected: T-0513 (confidence: 0.86"));
        assert!(prompt.contains("In one concise sentence, explain which change the two proposals have in common."));

        // When a persistent context_id is provided, omit duplicate inline text while keeping decision summary.
        let mut req_ctx = req.clone();
        req_ctx.decision.context_id = Some("ctx_123".to_string());
        let prompt_ctx = build_escalate_rationale_prompt(&req_ctx, &dec, false);
        assert!(!prompt_ctx.contains("New proposal: Add retry backoff."));
        assert!(prompt_ctx.contains("Selected: T-0513 (confidence: 0.86"));
        assert!(prompt_ctx.contains("Task:\nIn one concise sentence"));

        // Verify helper structs remain constructible for MediaPayload::has_non_text_media.
        let mut mp = MediaPayload {
            text: Some("only text".to_string()),
            ..Default::default()
        };
        assert!(!mp.has_non_text_media());
        mp.image_base64 = Some("abc".to_string());
        assert!(mp.has_non_text_media());
        let _ = SchemaFieldRequest {
            id: "x".to_string(),
            field_type: "noul".to_string(),
            question: "q".to_string(),
            options: vec!["no".to_string(), "yes".to_string()],
            modality: None,
        };
        let _ = DecisionRequest {
            request_id: String::new(),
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
            cascade_tier3_url: None,
            cascade_tier3_model: None,
            cascade_tier3_api_key: None,
            cascade_tier3_threshold: None,
        };
    }
}

#[cfg(test)]
mod inline_readout_cascade_tests {
    use super::{
        DecisionRequest, DecisionResponse, FieldDecisionOutput, MediaPayload, SchemaFieldRequest,
        decide_inline_readout, text_cascade_targets,
    };
    use std::cell::Cell;
    use std::collections::BTreeMap;

    const OPTS: [&str; 2] = ["no", "yes"];

    fn req(field_type: &str, readout: &str, threshold: Option<f32>) -> DecisionRequest {
        DecisionRequest {
            request_id: "t".to_string(),
            context_id: None,
            media: MediaPayload {
                text: Some("inline text".to_string()),
                ..Default::default()
            },
            schema: vec![SchemaFieldRequest {
                id: "f".to_string(),
                field_type: field_type.to_string(),
                question: "q".to_string(),
                options: OPTS.iter().map(|s| s.to_string()).collect(),
                modality: None,
            }],
            abstain_threshold: 0.4,
            max_loops: 1,
            top_k_blocks: None,
            readout: Some(readout.to_string()),
            logit_temperature: None,
            decision_temperature: None,
            box_zoom: None,
            box_tiled: None,
            box_cascade: None,
            cascade_conf_threshold: threshold,
            cascade_max_tokens: None,
            cascade_reasoning_effort: None,
            cascade_tools: None,
            cascade_tier3_url: None,
            cascade_tier3_model: None,
            cascade_tier3_api_key: None,
            cascade_tier3_threshold: None,
        }
    }

    /// An S1 response whose single field puts `p_yes` on "yes" (binary fractions keep f32 exact).
    fn s1(field_type: &str, p_yes: f32) -> DecisionResponse {
        let mut probs = BTreeMap::new();
        probs.insert("no".to_string(), 1.0 - p_yes);
        probs.insert("yes".to_string(), p_yes);
        let (best, conf) = if p_yes >= 0.5 { ("yes", p_yes) } else { ("no", 1.0 - p_yes) };
        let field = if field_type == "score" {
            FieldDecisionOutput::Score {
                field_type: "score".to_string(),
                decision: best.to_string(),
                best_option: best.to_string(),
                expected_score: p_yes,
                expected_score_ci_95: [p_yes, p_yes],
                probs,
                credible_intervals_95: BTreeMap::new(),
                confidence: conf,
                epistemic_uncertainty: 0.1,
                evidence_strength: 1.0,
                needs_escalation: false,
            }
        } else {
            FieldDecisionOutput::Categorical {
                field_type: field_type.to_string(),
                decision: best.to_string(),
                best_option: best.to_string(),
                probs,
                credible_intervals_95: BTreeMap::new(),
                confidence: conf,
                epistemic_uncertainty: 0.1,
                evidence_strength: 1.0,
                needs_escalation: false,
            }
        };
        let mut decisions = BTreeMap::new();
        decisions.insert("f".to_string(), field);
        DecisionResponse {
            request_id: "t".to_string(),
            backend: "test".to_string(),
            latency_ms: 1.0,
            num_prefill_tokens: 8,
            prefix_cache_hit: false,
            abstain_threshold: 0.4,
            needs_escalation: false,
            loops_executed: 1,
            selected_block_ids: vec![],
            lm_head_faulted: false,
            cascade_escalated: false,
            cascade_reasoning: None,
            decisions,
        }
    }

    fn conf_and_best(resp: &DecisionResponse) -> (f32, String) {
        match &resp.decisions["f"] {
            FieldDecisionOutput::Categorical { confidence, best_option, .. }
            | FieldDecisionOutput::Score { confidence, best_option, .. } => (*confidence, best_option.clone()),
            _ => panic!("unexpected field output"),
        }
    }

    struct Run {
        resp: DecisionResponse,
        head_calls: usize,
        logit_calls: usize,
        cascade_calls: usize,
        /// `(confidence, winner)` the verifier was asked to check, per verified field.
        verified: Vec<(f32, String)>,
    }

    /// Drives the production routing with canned S1 scorers and a stand-in S2 verifier that uses
    /// the production threshold selection and, like the real one, reports execution (and the
    /// generation shard it faults in) only for fields it actually verified.
    fn run(readout: &str, field_type: &str, threshold: Option<f32>, head_p: f32, logit_p: f32) -> Run {
        let r = req(field_type, readout, threshold);
        let (head_calls, logit_calls, cascade_calls) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let mut verified = Vec::new();
        let resp = decide_inline_readout(
            readout == "ensemble",
            &r,
            || {
                head_calls.set(head_calls.get() + 1);
                Ok(s1(field_type, head_p))
            },
            || {
                logit_calls.set(logit_calls.get() + 1);
                Ok(s1(field_type, logit_p))
            },
            |resp| {
                cascade_calls.set(cascade_calls.get() + 1);
                for (fld, conf, best) in text_cascade_targets(&r, resp) {
                    assert_eq!(fld.id, "f");
                    verified.push((conf, best));
                    resp.cascade_escalated = true;
                    resp.lm_head_faulted = true;
                }
                Ok(())
            },
        )
        .unwrap();
        Run {
            resp,
            head_calls: head_calls.get(),
            logit_calls: logit_calls.get(),
            cascade_calls: cascade_calls.get(),
            verified,
        }
    }

    // Ensemble fixture: head 0.25 / logit 1.0 on "yes" blends to 0.35 * 0.25 + 0.65 * 1.0 = 0.7375.
    const HEAD_P: f32 = 0.25;
    const LOGIT_P: f32 = 1.0;

    fn blended_conf() -> f32 {
        let yes = 0.35f32 * HEAD_P + 0.65f32 * LOGIT_P;
        let no = 0.35f32 * (1.0 - HEAD_P) + 0.65f32 * (1.0 - LOGIT_P);
        yes / (yes + no)
    }

    #[test]
    fn logit_readout_verifies_below_threshold_exactly_once() {
        for ft in ["choice", "score"] {
            // 0.75 < 0.8 -> verify; `always` is a threshold above 1.0 and verifies even at 1.0.
            for (thr, p) in [(0.8, 0.75), (1.01, 0.75), (1.01, 1.0)] {
                let out = run("logit", ft, Some(thr), 0.0, p);
                assert_eq!((out.head_calls, out.logit_calls, out.cascade_calls), (0, 1, 1), "{ft} thr={thr}");
                assert_eq!(out.verified, vec![(p, "yes".to_string())], "{ft} thr={thr}");
                assert!(out.resp.cascade_escalated, "{ft} thr={thr}");
            }
        }
    }

    #[test]
    fn logit_readout_skips_at_equality_and_when_off() {
        for ft in ["choice", "score"] {
            for thr in [Some(0.75), Some(0.5), Some(0.0), None] {
                let out = run("logit", ft, thr, 0.0, 0.75);
                assert_eq!((out.head_calls, out.logit_calls, out.cascade_calls), (0, 1, 1), "{ft} thr={thr:?}");
                assert!(out.verified.is_empty(), "{ft} thr={thr:?}");
                // Pure S1: no verifier execution reported and the generation shard stays untouched.
                assert!(!out.resp.cascade_escalated, "{ft} thr={thr:?}");
                assert!(!out.resp.lm_head_faulted, "{ft} thr={thr:?}");
                assert!(out.resp.cascade_reasoning.is_none(), "{ft} thr={thr:?}");
                assert_eq!(conf_and_best(&out.resp), (0.75, "yes".to_string()));
            }
        }
    }

    #[test]
    fn ensemble_readout_thresholds_on_blended_confidence_exactly_once() {
        let blended = blended_conf();
        // Sanity: the blend sits strictly between the two readouts' own confidences (0.75, 1.0),
        // so the thresholds below tell blended confidence apart from either input.
        assert!(blended < 0.75 && blended > 0.7);
        for ft in ["choice", "score"] {
            // 0.74 is above the blend but below both the head (0.75 on "no") and logit (1.0 on
            // "yes") confidences: only blended confidence triggers verification here.
            for thr in [0.74, 1.01] {
                let out = run("ensemble", ft, Some(thr), HEAD_P, LOGIT_P);
                assert_eq!((out.head_calls, out.logit_calls, out.cascade_calls), (1, 1, 1), "{ft} thr={thr}");
                assert_eq!(out.verified, vec![(blended, "yes".to_string())], "{ft} thr={thr}");
                assert!(out.resp.cascade_escalated, "{ft} thr={thr}");
            }
        }
    }

    #[test]
    fn ensemble_readout_skips_at_equality_and_when_off() {
        let blended = blended_conf();
        for ft in ["choice", "score"] {
            for thr in [Some(blended), Some(0.0), None] {
                let out = run("ensemble", ft, thr, HEAD_P, LOGIT_P);
                assert_eq!((out.head_calls, out.logit_calls, out.cascade_calls), (1, 1, 1), "{ft} thr={thr:?}");
                assert!(out.verified.is_empty(), "{ft} thr={thr:?}");
                assert!(!out.resp.cascade_escalated, "{ft} thr={thr:?}");
                assert!(!out.resp.lm_head_faulted, "{ft} thr={thr:?}");
                assert!(out.resp.cascade_reasoning.is_none(), "{ft} thr={thr:?}");
                assert_eq!(conf_and_best(&out.resp), (blended, "yes".to_string()));
                // Both S1 passes are accounted for in latency.
                assert_eq!(out.resp.latency_ms, 2.0);
            }
        }
    }

    #[test]
    fn cascade_targets_ignore_ineligible_fields() {
        // Fewer than two options never enters threshold verification, even under `always`.
        let mut r = req("choice", "logit", Some(1.01));
        r.schema[0].options.truncate(1);
        assert!(text_cascade_targets(&r, &s1("choice", 0.75)).is_empty());
        // A field with no S1 output is skipped rather than verified.
        let mut r = req("choice", "logit", Some(1.01));
        r.schema[0].id = "missing".to_string();
        assert!(text_cascade_targets(&r, &s1("choice", 0.75)).is_empty());
    }
}
