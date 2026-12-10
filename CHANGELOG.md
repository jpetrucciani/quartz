# Changelog

All notable changes to `quartz` and `qz` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
