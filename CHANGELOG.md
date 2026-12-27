# Changelog

All notable changes to `quartz` and `qz` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Inline `logit` / `ensemble` readouts now honor cascade thresholds** (`rust/crates/quartz-rt/src/lib.rs`):
  - Eligible inline text decisions with `readout: "logit"` or `"ensemble"` previously returned before the shared S2 verifier, even under `always`. The final S1 result (for `ensemble`, the blended confidence) now passes through the same threshold logic exactly once; confidence equal to the threshold and cascade `off` still stay pure System-1. Mounted `context_id` decisions are unchanged.

## [0.2.0] - 2026-12-26

### Added

- **TypeSafe Jev / System-One Compatibility Endpoint (`POST /v1/systemone`)** (`rust/crates/quartz-server/src/main.rs`, `docs/server-and-api.md`):
  - Added wire-compatible `POST /v1/systemone` supporting `model`, `state` (string or JSON object/array) or `context_id`, and typed `questions` maps (`noul`, `choice`, `score`, and `multi_choice`), returning `{ model, answers, usage }` with canonical option keys and 0-indexed `score` expectations/legends.
  - Feeds directly into the high-priority preemptive System-1 queue with micro-batching support.
- **Opt-In HTTP Header Auto-Escalation Across `/v1/decide`, `/v1/decisions`, and `/v1/systemone`** (`rust/crates/quartz-server/src/main.rs`, `docs/server-and-api.md`):
  - Added `X-Quartz-Escalate` (alias `X-Quartz-Cascade`) with preset levels `off`, `fast`, `balanced`, `high`, and `always`, plus fine-grained override headers (`X-Quartz-Threshold`, `X-Quartz-Loops`, `X-Quartz-Tools`, `X-Quartz-Reasoning-Effort`, `X-Quartz-Max-Tokens`).
  - Returns non-breaking telemetry response headers (`X-Quartz-Escalate-Level`, `X-Quartz-Escalated`, `X-Quartz-Loops`, `X-Quartz-Latency-Ms`) and isolates forced System-2 (`always` / `threshold >= 1.0`) requests on `lp_tx` so pure System-1 traffic is never starved.
- **Interactive Readline + Rich Markdown `qz repl`** (`rust/crates/qz-cli/src/repl.rs`, `rust/crates/qz-cli/src/markdown.rs`):
  - Replaced raw stdin reading with `rustyline` (arrow keys, Emacs editing, `Ctrl+R` reverse search, persistent `~/.cache/quartz/repl_history`, `Ctrl+C` line cancel, and interactive `Tab` completion for slash commands and file paths).
  - Added a pure-Rust ANSI Markdown renderer (headings, bold/italic, inline code pills, bordered fenced code blocks, lists, tables, and dimmed `/think` trace blocks).
  - Expanded REPL slash commands (`/ctx mount`, `/ctx append`, `/ctx rm`, `/check`, `/decide`, `/tag`, `/score`, `/span`, `/box`, `/think`, `/max-tokens`, `/clear`, `/quit`) and raised default `--max-tokens` from `256` to `1024`.
- **Full-Video Uniform Sampling & Automatic Audio Track Ingestion** (`rust/crates/qz-cli/src/media.rs`):
  - Automatically probes video duration with `ffprobe` and uniformly samples `16` frames across the entire video duration (instead of only the first 12 seconds at 1 FPS) when `--fps` is not explicitly set.
  - Automatically extracts up to `120s` of 16 kHz mono WAV audio from video containers (`--no-audio` to opt out) so Gemma 4 sees frames across the whole video and hears the audio track together.
- **Expanded DevTool Cookbook & API Docs on `quartz.gemologic.dev`** (`docs/examples.md`, `docs/qz-cli.md`, `docs/server-and-api.md`):
  - Documented `/v1/systemone`, `/v1/escalate`, and `X-Quartz-Escalate` headers alongside pragmatic developer workflows for Git/PR automation, log triage, Playwright visual QA, screencast debugging, batch invoice extraction, and interactive `qz repl`.

### Performance

- **Official Gemma 4 Non-Thinking Generation Suffix (`2–5×` Faster Chat, Rationales & JSON Outputs)** (`rust/crates/quartz-rt/src/lib.rs`):
  - Aligned non-thinking prompts with Google's official Gemma 4 `chat_template.jinja` (`<|turn>model\n` without `<|channel>thought\n<channel|>`), eliminating ghost internal reasoning blocks and accelerating short `/v1/escalate` rationales by `2–3×` (and `json_schema` completions by `5×`).
- **Predominantly-ASCII MTP Shortlist Gate (`+35%` Decode on Unicode Prose)** (`rust/crates/quartz-rt/src/lib.rs`):
  - Replaced strict `prompt.is_ascii()` with a `>= 90%` ASCII-byte check so punctuation like `—`, `’`, `•`, or `→` no longer disables the 100% lossless L2/L3-resident K=3 MTP shortlist.
- **CPU Persistent Decode `PrefixKvCache` Reuse & Capture (`6–13×` Faster Shared-Prefix TTFT)** (`rust/crates/quartz-rt/src/decoder.rs`, `rust/crates/quartz-rt/src/cpu_decode_session.rs`, `rust/crates/quartz-rt/src/lib.rs`):
  - Added non-shadowing `find_longest_prefix_kv()` and wired prefix KV seeding + capture into `run_chat_cpu_persistent_with_prefix`, plus lazy ephemeral `PagedContext` construction on CUDA/CPU fast paths and zero-clone `DecisionRequest` dispatch in `systemone_handler`.

### Fixed

- **Eliminated Leaked Gemma 4 Thinking Monologues in `/v1/chat/completions` & `/v1/escalate`** (`rust/crates/quartz-rt/src/lib.rs`, `rust/crates/quartz-server/src/main.rs`):
  - Always split generated token sequences on `<|channel>` / `<channel|>` across CUDA, CPU, and long-context sparse decode paths (including unclosed/truncated thought blocks when `max_tokens` is hit and residual `<think>...</think>` wrappers), while exposing `reasoning_content` cleanly in JSON and SSE responses.
- **Grounded `/v1/escalate` Rationales & Disabled Default Thinking Budget Drain** (`rust/crates/quartz-rt/src/lib.rs`, `rust/crates/quartz-server/src/main.rs`, `rust/crates/qz-cli/src/main.rs`):
  - Grounded `/v1/escalate` rationale prompts with inline `decision.media.text` (or an ephemeral mounted context for inline image/audio/video), `decision.schema`, and the structured `dec.decisions` verdict alongside `rationale_prompt`.
  - Defaulted `escalate()` rationale generation to thinking-off (`rationale_reasoning_effort: None`, optional override on `EscalateRequest`) so short `max_rationale_tokens` budgets produce concise visible answers instead of burning tokens on internal thoughts.
  - Applied media-path and Tier-3 SSRF policy validation in `escalate_handler`, and fixed `qz decide --escalate` to send the current `EscalateRequest` shape and render `rationale.text`.

## [0.1.2] - 2026-12-14

### Added

- **VitePress Documentation Site (`quartz.gemologic.dev`)** (`.github/workflows/docs.yml`, `docs/`):
  - Added a VitePress + GitHub Pages documentation site covering Getting Started, Architecture & Internals, a live `qz` Examples & Cookbook, Server/API deployment, and RTX 3090, RTX 5090, and CPU benchmarks.

### Fixed

- **Aligned Probability Bars with ANSI Color Output in `qz`** (`rust/crates/qz-cli/src/render.rs`):
  - Padded option labels before applying ANSI color escape sequences in `render_categorical_field`, `render_multi_choice_field`, and `render_score_field` so highlighted winning options align cleanly with other rows.
  - Switched option label column widths from a fixed 18 characters to dynamic sizing based on the longest option label (minimum 4 characters).

## [0.1.1] - 2026-12-14

### Added

- **Shell Tab Completions (`qz completions` & `quartz completions`)** (`rust/crates/qz-cli/src/main.rs`, `rust/crates/quartz-server/src/main.rs`, `default.nix`, `docs/qz-cli.md`):
  - Added `clap_complete` support generating native completion scripts for `bash`, `zsh`, `fish`, `elvish`, and `powershell` on both `qz` and `quartz`.
  - Added `--version` flag to `quartz` (`quartz-server`).
  - Automatically bundles `bash`, `zsh`, and `fish` completions inside Nix `qz` packages (`installShellFiles`) and release tarballs.
- **Cargo.toml Version-Bump Auto-Release Pipeline** (`.github/workflows/release.yml`, `.github/workflows/ci.yml`):
  - Switched `Release` to trigger on `push` to `main` (and `workflow_dispatch`), automatically detecting an untagged `rust/Cargo.toml` version, validating `CHANGELOG.md`, building cross-platform `qz` + `quartz` artifacts with static `musl` verification, atomically creating the `v<version>` Git tag & GitHub Release, and publishing to `static.g7c.us`.
  - Added `CHANGELOG.md` version-section verification to `ci.yml`.

### Fixed

- **Runtime AVX-512 Feature Guards for `Q3_0` CPU Kernels** (`rust/crates/quartz-kernels/src/q3_cpu.rs`):
  - Added `std::is_x86_feature_detected!("avx512f" & "avx512bw" & "avx512vnni")` guards inside `gemm_q3_0_cpu` and `gemm_q3_0_dual_geglu_cpu` to prevent `SIGILL` on AVX2-only x86\_64 CPUs.
- **Lazy Python Package Re-exports** (`python/src/quartz/__init__.py`):
  - Replaced eager PyTorch imports with PEP 562 `__getattr__` lazy loading so `from quartz import qz` works in stdlib-only Python environments.

## [0.1.0] - 2026-12-09

### Added

- **Unified Dual-Head Multimodal Engine (`quartz`):** Pure-Rust 7-crate workspace (`quartz-format`, `quartz-media`, `quartz-kv`, `quartz-kernels`, `quartz-rt`, `quartz-server`, `qz-cli`) serving calibrated System-1 decisions (`/v1/decide`, `/v1/decisions`), persistent `1M`-token sparse multimodal contexts (`/v1/contexts`), and OpenAI-compatible System-2 streaming chat (`/v1/chat/completions`, strict `json_schema`, `/v1/escalate`) off one shared KV store with `0` `lm_head` page faults on System-1 traffic.
- **Multi-Backend Pure-Rust Kernels (`quartz-kernels`):**
  - NVIDIA CUDA NVRTC (`sm_80`–`sm_120a` Blackwell): bandwidth-bound `NVFP4` (`E2M1 × UE4M3`) GEMV (`M=1..3`) + Tensor Core `mma.m16n8k64` (`M=4..8`), FP16 TC Causal GQA FlashAttention-2 prefill (`10,008 tok/s`), CUDA-graphed SigLIP ViT & USM-Conformer (`95 ms` Audio / `62.5× RT`, `40 FPS` Video), lossless Dual-Graph Prompt-Lookup N-Gram + `EAGLE-3` + `MTP` speculative decoding, and zero-drift hot-swappable CUDA LoRA sidecars (`0.000000` S1 drift).
  - x86\_64 CPU (`AVX-512 VNNI` & `AVX2`) and Apple Silicon (`Metal MSL` + `Accelerate`).
- **Runtime Speed Optimizations:**
  - Adaptive micro-batched System-1 prefill + packed GPU schema head (`73.8 dec/s` at `C=8` on `4b-v8-nvfp4`, `2.57×` speedup).
  - GPU-VRAM prefix KV cache & zero-PCIe S1→S2 KV handoff (`3.15–4.88×` TTFT speedup on long documents).
  - Conditional `SoM` crop verifier + multi-threaded Catmull-Rom image resize (`68.79` BoxIntel / `78.7%` Acc@0.5 in `363.8 ms` p50).
- **Static Pure-Rust `qz` CLI (`qz-cli`):**
  - `5.8 MB` statically linked `x86_64-unknown-linux-musl` binary with pure-Rust HTTPS (`ureq` + `rustls`/`ring`) and pure-Rust PNG/JPEG/WebP box annotation (`--out`) & cropping (`--crop`) — zero Python or Pillow dependencies.
  - Full multimodal command suite: `pull` (streams a single quant + `.lm_head.qshard` + 4B LoRAs directly from HuggingFace), `status`, `config`, `daemon`, `ocr` (images, videos, frame directories, `--region`, `--json-schema`), `box`, `decide`, `check`, `filter`, `score`, `tag`, `span`, `analyze`, `ctx`, `ask`, `chat`, and interactive `repl`.
  - Nix packaging in `default.nix`: unwrapped static `qz-unwrapped` and `qz` wrapped with `ffmpeg-headless` in `PATH`.
- **Server Security Hardening:** Safe `127.0.0.1:8080` default bind, constant-time Bearer API key auth (`QUARTZ_API_KEY` / `--api-key-file`), opt-in `--allow-local-paths` guard against arbitrary host file reads, server-side `--tier3-url` SSRF protection, automatic zero-drift LoRA discovery from `<model_dir>/loras/`, and graceful `SIGINT`/`SIGTERM` shutdown.
- **Released `v8` Model Artifacts (HuggingFace):** Self-contained `quartz-4b` (`nvfp4`, `int8`, `q4_0` + promoted `box_specialist`, `hard_reason`, `hard_reason_math` LoRA sidecars) and `quartz-2b` (`nvfp4`, `int8`, `q4_0`), each with embedded Gemma 4 tokenizer (`__quartz.tokenizer_json`).
