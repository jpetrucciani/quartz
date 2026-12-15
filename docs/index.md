---
layout: home

hero:
  name: quartz
  text: Dual-head multimodal engine & static Rust CLI
  tagline: Calibrated ~40 ms System-1 decisions, 1M-token sparse contexts, vision grounding, audio/video spans, and ~200–600 tok/s lossless System-2 chat on Gemma 4—in pure Rust with a 4.5 MB static CLI.
  image:
    src: /quartz.svg
    alt: quartz
  actions:
    - theme: brand
      text: Get Started
      link: /getting-started
    - theme: alt
      text: qz Examples
      link: /examples
    - theme: alt
      text: RTX 3090 & 5090 Benchmarks
      link: /benchmarks
    - theme: alt
      text: View on GitHub
      link: https://github.com/jpetrucciani/quartz

features:
  - icon: ⚡
    title: ~40 ms Calibrated System-1 Decisions
    details: Evidential Dirichlet / Beta schema head evaluates choices, scores, multi-label tags, boxes, and spans with 95% credible intervals and zero lm_head page faults—63.6 dec/s on an RTX 3090 and 73.8 dec/s on an RTX 5090.
    link: /benchmarks
    linkText: See RTX 3090 & 5090 benchmarks
  - icon: 🧰
    title: 4.5 MB Static Rust CLI (qz)
    details: Zero Python or CUDA runtime dependencies. Pipe git diffs, logs, images, WAV audio, or video straight from your laptop to a hosted GPU node for check, decide, tag, score, box, ocr, span, and chat.
    link: /examples
    linkText: Browse the qz cookbook
  - icon: 🎯
    title: SOTA 4B Vision Grounding & OCR
    details: Pure-Rust S1→S2 Zoom + Set-of-Mark box cascade with zero-drift box_specialist LoRA hits 68.79 BoxIntel (78.7% Acc@0.5)—beating vanilla Gemma-4-E4B-it by +10.55 pts while running 5.5× faster.
    link: /examples#vision-grounding-and-ocr
    linkText: Vision & OCR recipes
  - icon: 🔊
    title: Real-Time Audio & Multi-Frame Video
    details: Classify calls and localize exact timestamps (time_span + --clip) at 46× real-time on RTX 3090 (62.5× on RTX 5090) and 16–40 FPS on video—plus zero-ffmpeg frame-directory OCR.
    link: /examples#audio-and-video-workflows
    linkText: Audio & video recipes
  - icon: 🧠
    title: 1M-Token Linear Context + Looped Core
    details: Exact rotate_half 75% unrotated p-RoPE routing scans 1,000,000 tokens in 0.41 ms with 100% NIAH recall, backed by a GPU-VRAM Prefix KV Cache (4.3× warm reuse on RTX 3090) and adaptive T=1..3 reasoning loops.
    link: /architecture
    linkText: How Quartz works
  - icon: 🚀
    title: ~200–600 tok/s Lossless System-2 Chat
    details: Shares the exact same KV store as System-1 with 100% bit-exact MTP / EAGLE-3 speculative decoding, native Gemma 4 thinking, deterministic calc/calendar tools, and strict OpenAI JSON Schema output.
    link: /server-and-api
    linkText: Server & HTTP API
---

### Quick Install

```bash
# 1. Install static musl `qz` CLI (~4.5 MB, zero runtime dependencies)
VER=$(curl -fsSL https://static.g7c.us/qz/latest)
curl -fsSL "https://static.g7c.us/qz/${VER}/bin/x86_64-linux/qz" -o ~/.local/bin/qz
chmod +x ~/.local/bin/qz

# 2. Point `qz` at your hosted Quartz server (or run `qz pull 4b-int8` + `quartz serve`)
qz config set --url http://your-gpu-host:8017
qz status
```

### Daily `qz` Commands at a Glance

```bash
# Shell-native boolean gate (exit 0=yes, 1=no, 2=abstain)
git diff | qz check "Does this diff accidentally commit secrets or debug code?"

# Calibrated routing with 95% credible intervals (~40 ms on RTX 3090)
cat ticket.txt | qz decide "Route this support ticket" -o billing,support,security,sales

# Multi-label PR tagging & rubric scoring
git show --stat | qz tag "Which categories apply?" -l security,testing,breaking,docs
cat review.txt  | qz score "Rate engineering rigor" --scale 1,2,3,4,5

# Pure-Rust vision box grounding, annotation, crop & fast OCR
qz box screenshot.png "the blue submit button" --out boxed.png --crop button.png
qz ocr receipt.png --json-schema receipt_schema.json
qz ocr invoice.png --region "total amount due"

# Audio & video temporal span localization + clip export
qz span "when the caller mentions the refund policy" voicemail.wav --clip refund.wav

# Persistent 1M-token context + structured chat
qz ctx mount ./src --name repo --ext .rs,.py
qz chat -c repo --max-tokens 512 "Summarize the concurrency model."
```

[Read the Getting Started guide →](/getting-started)
