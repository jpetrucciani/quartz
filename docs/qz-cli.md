# `qz` — Static Rust Multimodal CLI & Remote Server Guide

`qz` is a **~4.5 MB, statically linked pure-Rust CLI** (`x86_64-unknown-linux-musl` / `aarch64-unknown-linux-musl` / `aarch64-apple-darwin`, zero runtime library or Python dependencies) for talking to a local or remote hosted **Quartz** server:

- **System 1 (`/v1/decide`):** Fast, calibrated categorical decisions, boolean shell gates, multi-label tagging, numeric rubrics, bounding-box grounding (with pure-Rust `--out` box annotation & `--crop`, no Pillow required), and exact text/audio/video span extraction.
- **System 2 (`/v1/chat/completions`, `/v1/escalate`):** Live SSE streaming chat, strict OpenAI `json_schema` structured outputs, reasoning cascades, and persistent `1M`-token multimodal contexts.

---

## 1. Installing or Building the Static Rust `qz` Binary

### Prebuilt Static Binary (`static.g7c.us`)

```bash
VER=$(curl -fsSL https://static.g7c.us/qz/latest)
curl -fsSL "https://static.g7c.us/qz/${VER}/bin/x86_64-linux/qz" -o ~/.local/bin/qz
chmod +x ~/.local/bin/qz
qz --version
```

### Building from Source (Nix or Cargo)

Inside the repo's Nix environment (`direnv allow` or `nix-shell`):

```bash
# Option A: Build wrapped Nix package (static pure-Rust `qz` + `ffmpeg-headless` in PATH + shell completions)
nix-build default.nix -A qz
# Output: ./result/bin/qz

# Option B: Build unwrapped 100% static musl binary (~4.5 MB, zero runtime deps)
nix-build default.nix -A qz-unwrapped
# Or via cargo-zigbuild directly:
build-qz-static
# Output: rust/target/x86_64-unknown-linux-musl/release/qz

# Option C: Build via Cargo directly on any host (Linux / macOS / Windows)
cargo build --manifest-path rust/Cargo.toml --release -p qz-cli
# Output: rust/target/release/qz
```

### Shell Tab Completions (`bash`, `zsh`, `fish`, `elvish`, `powershell`)

Both `qz` and `quartz` generate native shell completions via `clap_complete` (and `nix-build -A qz` installs them automatically):

```bash
# Bash
qz completions bash > ~/.local/share/bash-completion/completions/qz
quartz completions bash > ~/.local/share/bash-completion/completions/quartz

# Zsh
qz completions zsh > ~/.zfunc/_qz
quartz completions zsh > ~/.zfunc/_quartz

# Fish
qz completions fish > ~/.config/fish/completions/qz.fish
quartz completions fish > ~/.config/fish/completions/quartz.fish
```

_Media dependencies:_ Image decoding, bounding-box annotation (`--out`), cropping (`--crop`), and frame-directory OCR (`qz ocr ./frames/`) are **100% pure Rust** inside the static binary. Only compressed video containers (`MP4`/`MOV`/`MKV`/`WebM`) use `ffmpeg` (automatically provided by the Nix `qz` wrapper via `ffmpeg-headless`).

---

## 2. Pulling Models (`qz pull`) & Starting a Hosted `quartz` Server

Download just the single quantization you want (+ matching `.lm_head.qshard` + all 3 zero-drift LoRA sidecars on `4B`) directly from HuggingFace (`jacobi/quartz-4b` / `jacobi/quartz-2b`) with zero extra tools:

```bash
# Pull 4B NVFP4 (~7.0 GiB + 177 MiB LoRAs -> ~/.cache/quartz/models/quartz-4b/)
qz pull 4b

# Other presets: 4b-int8, 4b-q4_0, 2b, 2b-int8, 2b-q4_0
qz pull 4b-int8 --dir ./models/quartz-4b
qz pull 2b-q4_0
```

Then start `quartz serve` on your GPU host (CUDA / Blackwell `NVFP4`, Apple Silicon Metal, or x86\_64 AVX-512/AVX2):

```bash
# 1. Start the server (auto-loads <model_dir>/loras/*.lora.safetensors on 4B models!)
#    Binds to 127.0.0.1:8080 by default with local filesystem path reads disabled.
./rust/target/release/quartz serve \
  --model artifacts/quartz-4b-v8-nvfp4.safetensors \
  --backend cuda

# 2. Exposing over a private Tailscale / LAN interface with Bearer auth
export QUARTZ_API_KEY="$(openssl rand -hex 24)"
# Or read from a root-owned/0600 secret file via --api-key-file /run/secrets/quartz_api_key
./rust/target/release/quartz serve \
  --model artifacts/quartz-4b-v8-nvfp4.safetensors \
  --bind 0.0.0.0:8080 \
  --backend cuda
```

### Server Security Defaults & Controls

| Option / Env Var                                     | Default                  | Purpose                                                                                                             |
| ---------------------------------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| `--bind`                                             | `127.0.0.1:8080`         | Safe loopback default; use TLS reverse proxy or WireGuard/Tailscale for remote access                               |
| `QUARTZ_API_KEY` / `--api-key-file`                  | unset                    | Enforces constant-time `Authorization: Bearer <key>` on all `/v1/*` endpoints (`/health` stays public)              |
| `--allow-local-paths` (`QUARTZ_ALLOW_LOCAL_PATHS=1`) | `false`                  | Disabled by default to prevent arbitrary server-side file reads (`qz` always sends base64 over HTTP)                |
| `--tier3-url` (`QUARTZ_TIER3_URL`)                   | unset                    | Server-side Tier-3 escalation endpoint (client-supplied `cascade_tier3_url` is rejected by default to prevent SSRF) |
| `--lora-dir` / `--no-auto-loras`                     | auto `<model_dir>/loras` | Auto-registers `*.lora.safetensors` sidecars (`box_specialist`, `hard_reason`, `hard_reason_math`) on `4B` models   |
| `QUARTZ_TEXT_MOE_LORA=1`                             | off                      | Enables zero-cost Text MoE LoRA routing (`hard_reason` + `hard_reason_math`) on escalated text decisions            |

---

## 3. Configuring `qz` to Talk to a Hosted Server

Configuration precedence is **`--url` CLI flag > `QUARTZ_URL` env var > `~/.config/quartz/config.toml` > `http://127.0.0.1:8080`**.

### Option A: Save Once with `qz config set` (Recommended)

```bash
qz config set --url https://quartz.example.internal
# Optional: point to a 0600 API key file (or export QUARTZ_API_KEY in your shell)
qz config set --api-key-file ~/.config/quartz/api.key

qz config show
qz status
```

This writes `~/.config/quartz/config.toml`:

```toml
# Quartz `qz` CLI configuration
# Keep API keys out of this file; set QUARTZ_API_KEY in your environment or use api_key_file.
url = "https://quartz.example.internal"
api_key_file = "/home/user/.config/quartz/api.key"
```

### Option B: Environment Variables or SSH Tunnel

```bash
# Tailscale / LAN GPU server
export QUARTZ_URL="http://gpu-node.tailnet.ts.net:8080"
export QUARTZ_API_KEY="your-secret-token"
qz status

# Or SSH tunnel to a server bound to 127.0.0.1:8080
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host &
qz --url http://127.0.0.1:8080 status
```

### Option C: Local Auto-Managed Daemon

```bash
qz daemon start --model artifacts/quartz-4b-v8-nvfp4.safetensors --backend cuda
qz daemon status
qz daemon stop
```

---

## 4. Command Reference & Multimodal Recipes

### Fast Image & Video OCR (`qz ocr`)

One-shot OCR on images, videos, or directories of frame images (automatically cleans up the server context afterward):

```bash
# Quick image OCR (560 tokens default; use --budget 1120 for dense full-page documents)
qz ocr receipt.png
qz ocr dense_scan.png --budget 1120

# Crop-first region OCR (grounds the region via `qz box`, crops in pure Rust, then OCRs the crop!)
qz ocr invoice.png --region "total amount due"

# Structured OCR directly into a validated JSON Schema
qz ocr receipt.png --json-schema receipt_schema.json

# Timestamped video OCR (extracts frames via ffmpeg at 280 tokens/frame)
qz ocr screencast.mp4 --fps 1 --max-frames 8 --budget 280

# Zero-ffmpeg OCR over a directory of frame images
qz ocr ./frames/ --fps 2 --budget 280
```

### Vision Grounding (`qz box`)

Uses flagship S1→S2 + Zoom + `box_specialist` cascade by default (`--no-cascade` for Pure-S1 only):

```bash
# Ground a UI element and write both an annotated PNG and a tight crop (pure Rust, no Pillow!)
qz box screenshot.png "the blue submit button" --out boxed.png --crop button.png

# Ground dense document fields with 2x2 high-res tiling
qz box invoice.png "total amount due" --tiled --out total.png

# Track an object across a video and write an annotated MP4 (requires ffmpeg)
qz box dashcam.mp4 "red delivery van" --fps 2 --max-frames 32 --out-video tracked.mp4

# Machine-readable JSON coordinates [x1, y1, x2, y2] + confidence
qz box photo.jpg "the ceramic mug" --json | jq '.decisions.target'
```

### Audio & Video Span Localization (`qz span`)

```bash
# Locate an event in audio and slice out the exact clip via ffmpeg
qz span "when the speaker mentions the refund policy" call.wav --clip refund.wav

# Locate an event in video and export the matching MP4 segment
qz span "person walks through the door" lobby.mp4 --fps 2 --clip entry.mp4

# Extract an exact text span from a file or stdin
qz span "termination notice period" contract.txt
```

### Shell Gates & Unix Pipeline Filtering (`qz check`, `qz filter`)

`qz check` exits with **`0` = yes**, **`1` = no**, **`2` = abstain/uncertain**:

```bash
# Branch in shell scripts on audio, image, video, or text
if qz check "caller sounds frustrated or asks to cancel" voicemail.wav -q; then
  echo "Escalate to retention team"
fi

# Filter local images against your hosted GPU server
qz filter "contains a readable receipt or invoice" ~/Downloads/*.png \
  | xargs -I{} mv {} ~/receipts/

# Filter text lines from stdin with confidence scores
cat tickets.txt | qz filter --lines --show-conf --min-conf 0.75 "reports a billing bug"
```

### Decisions, Tagging, Scoring & Joint Multi-Field Schemas

```bash
# Calibrated categorical decision with 95% credible intervals
qz decide "What is the caller's primary intent?" call.wav -o billing,support,sales,spam

# Hard text decision with native S1->S2 thinking + deterministic tools
qz decide --cascade 0.75 --cascade-think high --cascade-tools \
  "Does section 4 allow termination without cause?" policy.txt -o yes,no,conditional

# Multi-label independent tagging
qz tag "Which topics are discussed?" meeting.wav -l urgent,pricing,bug,security --threshold 0.5

# Numeric rubric scoring
qz score "Visual clarity and legibility of this slide" slide.png --scale 1,2,3,4,5

# Run a multi-field JSON schema in ONE forward pass
qz analyze invoice.png --schema triage_schema.json --json
```

### Persistent `1M`-Token Contexts, Structured Chat & Interactive REPL

```bash
# Mount a code directory and append an architecture diagram
qz ctx mount ./src --name myrepo --ext .rs,.py
qz ctx append myrepo architecture.png

# Fast S1 span lookup with automatic fallback to streaming S2 chat
qz ask -c myrepo "Which module handles CUDA graph caching?"

# Streaming System-2 chat or strict JSON Schema output
qz chat -c myrepo --max-tokens 512 "Summarize the concurrency model."
qz chat --json-schema incident_schema.json "Extract severity and owner from: P1 outage on auth-db, Alice paged."

# Interactive Split-Brain REPL (readline, Tab completion, Markdown rendering, full-video uniform sampling + audio)
qz repl call.wav
qz repl recording.mp4 --max-frames 16 --max-tokens 1024
qz repl ./src --think medium
```
