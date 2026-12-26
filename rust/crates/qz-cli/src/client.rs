use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct QzConfig {
    pub url: Option<String>,
    pub api_key_file: Option<String>,
}

pub fn config_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        PathBuf::from(xdg).join("quartz")
    } else if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".config").join("quartz")
    } else {
        PathBuf::from(".quartz")
    }
}

pub fn cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        PathBuf::from(xdg).join("quartz")
    } else if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".cache").join("quartz")
    } else {
        std::env::temp_dir().join("quartz-cache")
    }
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.toml")
}

/// Minimal, zero-dependency TOML key = "value" parser for `config.toml`.
pub fn parse_simple_toml(text: &str) -> QzConfig {
    let mut cfg = QzConfig::default();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = k.trim();
        let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
        if val.is_empty() {
            continue;
        }
        match key {
            "url" => cfg.url = Some(val),
            "api_key_file" => cfg.api_key_file = Some(val),
            _ => {}
        }
    }
    cfg
}

pub fn load_config() -> QzConfig {
    let p = config_path();
    std::fs::read_to_string(p)
        .map(|t| parse_simple_toml(&t))
        .unwrap_or_default()
}

pub fn save_config(cfg: &QzConfig) -> Result<PathBuf> {
    let p = config_path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut lines = vec![
        "# Quartz `qz` CLI configuration".to_string(),
        "# Keep API keys out of this file; set QUARTZ_API_KEY in your environment or use api_key_file.".to_string(),
    ];
    if let Some(ref u) = cfg.url {
        lines.push(format!("url = \"{u}\""));
    }
    if let Some(ref f) = cfg.api_key_file {
        lines.push(format!("api_key_file = \"{f}\""));
    }
    std::fs::write(&p, lines.join("\n") + "\n")?;
    Ok(p)
}

/// Precedence: CLI flag > env var > `~/.config/quartz/config.toml` > default.
pub fn resolve_endpoint(
    cli_url: Option<&str>,
    cli_key_file: Option<&Path>,
) -> Result<(String, Option<String>)> {
    let cfg = load_config();
    let url = cli_url
        .map(|s| s.to_string())
        .or_else(|| std::env::var("QUARTZ_URL").ok().filter(|s| !s.trim().is_empty()))
        .or(cfg.url)
        .unwrap_or_else(|| DEFAULT_URL.to_string());
    let clean_url = url.trim_end_matches('/').to_string();

    let api_key = if let Some(kf) = cli_key_file {
        let raw = std::fs::read_to_string(kf)
            .with_context(|| format!("Failed reading --api-key-file {}", kf.display()))?;
        Some(raw.trim().to_string())
    } else if let Ok(env_k) = std::env::var("QUARTZ_API_KEY") {
        let trimmed = env_k.trim().to_string();
        if trimmed.is_empty() { None } else { Some(trimmed) }
    } else if let Some(ref kf) = cfg.api_key_file {
        let raw = std::fs::read_to_string(kf)
            .with_context(|| format!("Failed reading api_key_file {kf}"))?;
        Some(raw.trim().to_string())
    } else {
        None
    };

    Ok((clean_url, api_key))
}

pub struct QuartzClient {
    pub base_url: String,
    api_key: Option<String>,
    agent: ureq::Agent,
}

impl QuartzClient {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let cfg = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(300)))
            .http_status_as_error(false)
            .build();
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            agent: cfg.into(),
        }
    }

    fn auth_header(&self) -> Option<String> {
        self.api_key.as_ref().map(|k| format!("Bearer {k}"))
    }

    fn check_status(status: u16, body: &str, path: &str) -> Result<Value> {
        if !(200..300).contains(&status) {
            bail!("HTTP {status} from {path}: {body}");
        }
        serde_json::from_str(body)
            .with_context(|| format!("Invalid JSON response from {path}: {body}"))
    }

    pub fn get_json(&self, path: &str) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.agent.get(&url);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let mut resp = req.call().with_context(|| format!("GET {url} failed"))?;
        let status = resp.status().as_u16();
        let body = resp.body_mut().read_to_string()?;
        Self::check_status(status, &body, path)
    }

    pub fn post_json(&self, path: &str, payload: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.agent.post(&url);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let mut resp = req.send_json(payload).with_context(|| format!("POST {url} failed"))?;
        let status = resp.status().as_u16();
        let body = resp.body_mut().read_to_string()?;
        Self::check_status(status, &body, path)
    }

    pub fn delete_json(&self, path: &str) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.agent.delete(&url);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let mut resp = req.call().with_context(|| format!("DELETE {url} failed"))?;
        let status = resp.status().as_u16();
        let body = resp.body_mut().read_to_string()?;
        Self::check_status(status, &body, path)
    }

    pub fn health(&self) -> Result<Value> {
        self.get_json("/health")
    }
    pub fn models(&self) -> Result<Value> {
        self.get_json("/v1/models")
    }
    pub fn decide(&self, req: &Value) -> Result<Value> {
        self.post_json("/v1/decide", req)
    }
    pub fn escalate(&self, req: &Value) -> Result<Value> {
        self.post_json("/v1/escalate", req)
    }
    pub fn create_context(&self, media: &Value) -> Result<Value> {
        self.post_json("/v1/contexts", media)
    }
    pub fn append_context(&self, cid: &str, media: &Value) -> Result<Value> {
        self.post_json(&format!("/v1/contexts/{cid}/append"), media)
    }
    pub fn delete_context(&self, cid: &str) -> Result<Value> {
        self.delete_json(&format!("/v1/contexts/{cid}"))
    }

    /// Streaming SSE chat completion — returns `(content, reasoning_content, quartz_meta)` and
    /// invokes `on_delta` for each streamed answer text chunk.
    pub fn chat_stream<F>(&self, req: &Value, mut on_delta: F) -> Result<(String, Option<String>, Value)>
    where
        F: FnMut(&str),
    {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut http = self.agent.post(&url);
        if let Some(auth) = self.auth_header() {
            http = http.header("Authorization", &auth);
        }
        let mut resp = http.send_json(req).with_context(|| format!("POST {url} failed"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let body = resp.body_mut().read_to_string()?;
            bail!("HTTP {status} from /v1/chat/completions: {body}");
        }
        let reader = BufReader::new(resp.body_mut().as_reader());
        let mut full = String::new();
        let mut reasoning = String::new();
        let mut last_meta = json!({});
        for line in reader.lines() {
            let line = line?;
            let Some(data) = line.strip_prefix("data:") else { continue };
            let trimmed = data.trim();
            if trimmed.is_empty() || trimmed == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                if let Some(rc) = val
                    .pointer("/choices/0/delta/reasoning_content")
                    .and_then(|v| v.as_str())
                {
                    reasoning.push_str(rc);
                }
                if let Some(delta) = val
                    .pointer("/choices/0/delta/content")
                    .and_then(|v| v.as_str())
                {
                    on_delta(delta);
                    full.push_str(delta);
                }
                if let Some(q) = val.get("quartz") {
                    last_meta = q.clone();
                }
            }
        }
        let rc_opt = if reasoning.trim().is_empty() {
            None
        } else {
            Some(reasoning)
        };
        Ok((full, rc_opt, last_meta))
    }
}

// ---------------------------------------------------------------------------
// Local Context Alias Store
// ---------------------------------------------------------------------------

fn alias_file() -> PathBuf {
    cache_dir().join("contexts.json")
}

pub fn load_aliases() -> BTreeMap<String, String> {
    std::fs::read_to_string(alias_file())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_alias(name: &str, ctx_id: &str) -> Result<()> {
    let mut m = load_aliases();
    m.insert(name.to_string(), ctx_id.to_string());
    let p = alias_file();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(p, serde_json::to_string_pretty(&m)?)?;
    Ok(())
}

pub fn resolve_context_alias(name_or_id: &str) -> String {
    load_aliases()
        .get(name_or_id)
        .cloned()
        .unwrap_or_else(|| name_or_id.to_string())
}

// ---------------------------------------------------------------------------
// Local Daemon Management (`qz daemon start|status|stop`)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
pub struct DaemonState {
    pub pid: u32,
    pub url: String,
    pub model: String,
    pub log_path: String,
}

fn daemon_state_path() -> PathBuf {
    cache_dir().join("daemon.json")
}

pub fn read_daemon_state() -> Option<DaemonState> {
    std::fs::read_to_string(daemon_state_path())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
}

pub fn is_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Path::new(&format!("/proc/{pid}")).exists()
            || Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

pub fn find_quartz_binary() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("QUARTZ_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("quartz");
            if sibling.exists() {
                return Ok(sibling);
            }
        }
    }
    for cand in [
        "rust/target/release/quartz",
        "rust/target/debug/quartz",
        "quartz",
    ] {
        let pb = PathBuf::from(cand);
        if pb.exists() {
            return Ok(pb);
        }
    }
    Ok(PathBuf::from("quartz"))
}

pub fn start_local_daemon(
    model: &str,
    bind: &str,
    backend: &str,
    loras: &[String],
    timeout_s: u64,
) -> Result<DaemonState> {
    let bin = find_quartz_binary()?;
    let cdir = cache_dir();
    std::fs::create_dir_all(&cdir)?;
    let log_path = cdir.join("daemon.log");
    let log_file = std::fs::File::create(&log_path)?;
    let log_err = log_file.try_clone()?;

    let mut cmd = Command::new(&bin);
    cmd.args(["serve", "--model", model, "--bind", bind, "--backend", backend]);
    for spec in loras {
        cmd.args(["--lora", spec]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn `{}`", bin.display()))?;
    let pid = child.id();
    let url = format!("http://{bind}");
    let client = QuartzClient::new(url.clone(), None);

    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(timeout_s) {
        if client.health().is_ok() {
            let st = DaemonState {
                pid,
                url,
                model: model.to_string(),
                log_path: log_path.display().to_string(),
            };
            std::fs::write(daemon_state_path(), serde_json::to_string_pretty(&st)?)?;
            return Ok(st);
        }
        if !is_pid_alive(pid) {
            bail!("Local `quartz serve` exited early. Check log: {}", log_path.display());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    bail!("Timed out waiting for `quartz serve` on {url}. Check log: {}", log_path.display());
}

pub fn stop_local_daemon() -> Result<bool> {
    let Some(st) = read_daemon_state() else {
        return Ok(false);
    };
    if is_pid_alive(st.pid) {
        let _ = Command::new("kill")
            .args(["-TERM", &st.pid.to_string()])
            .status();
    }
    let _ = std::fs::remove_file(daemon_state_path());
    Ok(true)
}

// ---------------------------------------------------------------------------
// HuggingFace Model Puller (`qz pull 4b|4b-int8|4b-q4_0|2b|2b-int8|2b-q4_0`)
// ---------------------------------------------------------------------------

pub const DEFAULT_HF_NAMESPACE: &str = "jacobi";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullSpec {
    pub repo_id: String,
    pub size: String,
    pub quant: String,
    pub files: Vec<String>,
}

pub fn resolve_pull_spec(
    model_spec: &str,
    quant_override: Option<&str>,
    repo_override: Option<&str>,
    include_loras: bool,
) -> Result<PullSpec> {
    let lower = model_spec.trim().to_ascii_lowercase();
    let (size, default_quant) = match lower.as_str() {
        "4b" | "quartz-4b" | "4b-nvfp4" | "quartz-4b-v8-nvfp4" => ("4b", "nvfp4"),
        "4b-int8" | "quartz-4b-v8-int8" => ("4b", "int8"),
        "4b-q4_0" | "4b-q4" | "quartz-4b-v8-q4_0" => ("4b", "q4_0"),
        "2b" | "quartz-2b" | "2b-nvfp4" | "quartz-2b-v8-nvfp4" => ("2b", "nvfp4"),
        "2b-int8" | "quartz-2b-v8-int8" => ("2b", "int8"),
        "2b-q4_0" | "2b-q4" | "quartz-2b-v8-q4_0" => ("2b", "q4_0"),
        _ => bail!(
            "Unknown model spec `{model_spec}`. Use one of: 4b, 4b-nvfp4, 4b-int8, 4b-q4_0, 2b, 2b-nvfp4, 2b-int8, 2b-q4_0"
        ),
    };
    let quant = quant_override
        .map(|q| q.trim().to_ascii_lowercase())
        .unwrap_or_else(|| default_quant.to_string());
    if !matches!(quant.as_str(), "nvfp4" | "int8" | "q4_0") {
        bail!("Unsupported quant `{quant}`. Expected one of: nvfp4, int8, q4_0");
    }
    let ns = std::env::var("QUARTZ_HF_NAMESPACE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HF_NAMESPACE.to_string());
    let repo_id = repo_override
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{ns}/quartz-{size}"));

    let stem = format!("quartz-{size}-v8-{quant}");
    let mut files = vec![
        format!("{stem}.safetensors"),
        format!("{stem}.lm_head.qshard"),
    ];
    if size == "4b" && include_loras {
        files.push("loras/box_specialist.lora.safetensors".to_string());
        files.push("loras/hard_reason.lora.safetensors".to_string());
        files.push("loras/hard_reason_math.lora.safetensors".to_string());
    }
    Ok(PullSpec {
        repo_id,
        size: size.to_string(),
        quant,
        files,
    })
}

pub fn pull_hf_files(spec: &PullSpec, dest_dir: &Path, revision: &str, force: bool) -> Result<PathBuf> {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let cfg = ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_connect(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = cfg.into();
    let hf_token = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let hf_endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let hf_base = hf_endpoint.trim_end_matches('/');

    std::fs::create_dir_all(dest_dir)?;

    for rel in &spec.files {
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if !force && out_path.exists() && out_path.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            eprintln!("✓ Skipping existing {}", out_path.display());
            continue;
        }
        let url = format!("{hf_base}/{}/resolve/{revision}/{rel}", spec.repo_id);
        eprintln!("↓ Downloading {rel} from {} ...", spec.repo_id);
        let mut req = agent.get(&url);
        if let Some(ref tok) = hf_token {
            req = req.header("Authorization", &format!("Bearer {tok}"));
        }
        let mut resp = req.call().with_context(|| format!("GET {url} failed"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            bail!("HTTP {status} downloading {url}: {}", body.chars().take(300).collect::<String>());
        }
        let total_bytes: Option<u64> = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());

        let tmp_path = out_path.with_extension("part");
        let mut reader = resp.body_mut().as_reader();
        let mut file = std::fs::File::create(&tmp_path)
            .with_context(|| format!("Failed creating {}", tmp_path.display()))?;
        let mut buf = vec![0u8; 256 * 1024];
        let mut written: u64 = 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        loop {
            let n = std::io::Read::read(&mut reader, &mut buf)?;
            if n == 0 {
                break;
            }
            std::io::Write::write_all(&mut file, &buf[..n])?;
            written += n as u64;
            if last_print.elapsed() >= Duration::from_millis(500) {
                let mb = written as f64 / (1024.0 * 1024.0);
                let rate = mb / t0.elapsed().as_secs_f64().max(1e-3);
                if let Some(tot) = total_bytes {
                    let tot_mb = tot as f64 / (1024.0 * 1024.0);
                    let pct = (written as f64 / tot.max(1) as f64) * 100.0;
                    eprint!("\r  {rel}: {mb:.1}/{tot_mb:.1} MiB ({pct:.1}%, {rate:.1} MiB/s)   ");
                } else {
                    eprint!("\r  {rel}: {mb:.1} MiB ({rate:.1} MiB/s)   ");
                }
                let _ = std::io::stderr().flush();
                last_print = Instant::now();
            }
        }
        std::io::Write::flush(&mut file)?;
        drop(file);
        std::fs::rename(&tmp_path, &out_path)?;
        let mb = written as f64 / (1024.0 * 1024.0);
        eprintln!("\r✓ Saved {} ({mb:.1} MiB)                                ", out_path.display());
    }
    Ok(dest_dir.join(&spec.files[0]))
}
