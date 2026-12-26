# Architecture & What We Built

`quartz` upgrades **Gemma 4 (`E2B` & `E4B`)** into a **subquadratic, looped-depth, dual-head multimodal architecture** paired with a **7-crate pure-Rust inference engine** and static CLI. Instead of running one heavy autoregressive chat pass for every classification, routing, grounding, or retrieval task, Quartz serves **calibrated System-1 decisions** and **streaming System-2 chat** off the **exact same KV block store and loaded weights**.

---

## The Core Idea: Dual-Head Multimodal Engine

Most deployments force you to choose between:

- Fast, brittle encoder-only classifiers that can't read images, audio, video, or reason when uncertain, or
- Autoregressive LLMs that burn hundreds of milliseconds and `lm_head` memory bandwidth just to output `"yes"` or `"no"` with uncalibrated confidence.

Quartz fuses both into a single unified Gemma 4 model:

```text
                    ┌──────────────────────────────────────────┐
  Text / Image /    │   Gemma 4 Multimodal Encoders + Shared   │
  Audio / Video ───►│   Two-Tier Paged KV Block Store (1M+)    │
                    └────────────────────┬─────────────────────┘
                                         │
              ┌──────────────────────────┴──────────────────────────┐
              ▼                                                     ▼
   ┌──────────────────────┐                             ┌────────────────────────┐
   │  System-1 Decision   │   uncertain / cascade       │  System-2 Generation   │
   │  (/v1/decide)        ├────────────────────────────►│  (/v1/chat/completions)│
   │                      │   zero re-prefill KV reuse  │                        │
   │  • 0 lm_head faults  │                             │  • MTP K=3 / EAGLE-3   │
   │  • 7 field types     │                             │  • Prompt-Lookup N-Gram│
   │  • 95% CIs + abstain │                             │  • Native <|think|>    │
   │  • 20–40 ms p50      │                             │  • Strict JSON Schema  │
   └──────────────────────┘                             └────────────────────────┘
```

1. **Zero `lm_head` page faults on System-1:** The massive `262K`-vocab output projection lives in an isolated lazy-`mmap` `.lm_head.qshard` file. Pure System-1 `/v1/decide` traffic never touches a single byte of it.
2. **Preemptive System-1 priority queue:** Short System-1 decisions preempt long System-2 streaming generations between decode steps, maintaining stable System-1 p50 latency even while System-2 chats are active.
3. **Zero-PCIe S1→S2 KV handoff:** When a System-1 decision is uncertain (`--cascade 0.75`) or escalates via `/v1/escalate`, System-2 reuses the GPU-VRAM prefix KV cache directly without re-prefilling the document, image, audio, or video.

---

## Architectural Innovations on Gemma 4

### 1. Linear `1M+`-Token Context via Exact `rotate_half` p-RoPE Routing

Gemma 4 uses **Partial RoPE (p-RoPE)** on its global attention layers: 25% of each `head_dim = 512` head is rotated for position, and **75% (`[64:256] ∪ [320:512]`) is completely unrotated semantic content**.

- Probing frozen Gemma 4 showed the unrotated 75% retains **61.8% of key norm** and delivers **100% Recall@16 at 16K context (6.25% KV)** with zero training, whereas naively slicing `[0:128]` triggers a `rotate_half` phase-cancellation trap.
- Quartz exploits this with an asymmetric **Stream-Linear / Query-Sparse NSA+MoBA** block router over a **Two-Tier Paged Block Store**:
  - **Hot FP16 compressed index** across only the **4 unique global layers** (Gemma 4 shares KV across upper global layers), scanning **1,000,000 tokens in `0.41 ms`** on RTX 5090 (`3.16 ms` on AVX-512 CPU).
  - **Cold pre-RoPE INT8 slabs** + **NOSA-style LRU decode cache** (`96.2%` hit rate), delivering **100% (`56/56`) NIAH** from `4K` to `1,000,006` tokens.

### 2. Adaptive Looped Reasoning Core (`T ∈ {1, 2, 3}`)

Between the prelude and coda layers (strictly below Gemma 4's KV-sharing zone), Quartz inserts zero-initialized per-token recurrence gates ($\beta_r, W_{\text{loop}}$) with **Hybrid Cross-Loop KV Sharing**.

- Bit-exact `0.0` max abs diff at initialization (preserving stock Gemma 4 capabilities).
- Running `T = 2` or `T = 3` loops improves multi-hop evidence block discovery by **+15.6 to +18.8 pts** without adding parameters.

### 3. Calibrated Evidential `TwoStageJointSchemaHead`

A single `/v1/decide` call can evaluate any combination of **7 structured field types** simultaneously in one forward pass:

- `choice` & `noul` (categorical decisions + 95% credible intervals)
- `score` (calibrated expected numeric rubric + distribution)
- `multi_choice` (independent multi-label probabilities)
- `box` (2D spatial bounding-box localization `[x1, y1, x2, y2]` + `present_prob` + `iou_conf`)
- `time_span` (exact `[start_sec, end_sec]` audio/video temporal grounding)
- `text_span` (exact extractive span localization)

Evidential Dirichlet / Beta parameterization cuts calibration error (`ECE-15`) by **4.0×–5.3×** (`0.0067` on `4B` val, **`88.5` Calibration** on JevBench Public Text—#1 among 4B peers) and gives a principled epistemic uncertainty score for automatic abstention and escalation.

### 4. Zero-Drift Hot-Swappable CUDA LoRA Sidecars

Instead of merging specialist fine-tunes into base weights (which degrades general chat or calibration), `quartz serve` automatically discovers `<model_dir>/loras/*.lora.safetensors` on `4B` models and applies them **only on the relevant task path** with **`0.000000` drift** on base System-1/chat:

- **`box_specialist`** (`r=48` SFT + Visual-RFT soup): powers the S1→S2 Zoom + Set-of-Mark (`SoM`) box cascade (**`68.79` BoxIntel / `78.7%` Acc@0.5** vs vanilla Gemma-4-E4B-it's `58.24` / `66.0%`, while running **`5.5×` faster**).
- **`hard_reason` & `hard_reason_math`** (Text MoE RLVR LoRAs): optionally routed on escalated hard text decisions (`QUARTZ_TEXT_MOE_LORA=1`), pushing 100% local JevBench Public Text to **`86.1–88.3%`** (`94.1%` on `judge_hard`).

---

## Pure-Rust 7-Crate Workspace

Everything—tensor loading, media preprocessing, KV paging, GPU/CPU/Metal kernels, runtime scheduling, HTTP server, and the static CLI—is written in pure Rust under `rust/crates/`:

| Crate            | Role                                                                                                                                                                                                                                                        |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `quartz-format`  | Zero-copy `mmap` reader for spec-compliant `.safetensors`, `.lm_head.qshard`, native `QTZMD001`, and legacy `.gdmodel`                                                                                                                                      |
| `quartz-media`   | Pure-Rust image resize (multi-threaded Catmull-Rom), WAV/mel-spectrogram audio frontend, and frame preprocessing                                                                                                                                            |
| `quartz-kv`      | Two-Tier Paged Block Store, GPU-VRAM Prefix KV Cache, Copy-on-Write context forks, and cold INT8 slab LRU                                                                                                                                                   |
| `quartz-kernels` | Multi-backend compute kernels: **CUDA NVRTC** (`NVFP4`, `INT8`, `Q4_0`, `Q3_0_mix`, FP16 TC FlashAttention-2, CUDA Graphs, LoRA sidecars), **x86\_64 AVX-512 VNNI & AVX2**, and **Apple Silicon Metal MSL**                                                 |
| `quartz-rt`      | Unified runtime: adaptive micro-batched System-1 prefill, speculative decoding (`MTP K=3`, `EAGLE-3`, lossless Prompt-Lookup N-Gram), strict JSON Schema constrained decoding, deterministic `tools.rs` (calc/calendar/intervals), and S1→S2→Tier-3 cascade |
| `quartz-server`  | `quartz serve` HTTP server (`axum`), constant-time Bearer auth, SSRF/path guards, auto-LoRA loader, graceful shutdown                                                                                                                                       |
| `qz-cli`         | Static musl `qz` CLI (`ureq` + `rustls`/`ring`), pure-Rust box annotation & cropping (`image`), HuggingFace `qz pull`, and `clap_complete` shell completions                                                                                                |

---

## Research Trail

Every optimization and training iteration is documented with raw benchmarks and zero-contamination audits in the repository's [`research/`](../research) directory (22 technical reports covering the p-RoPE probe, sparse distillation, V1–V3 CUDA/CPU kernel sprints, Blackwell `NVFP4`, vision grounding cascades, zero-drift LoRAs, and runtime speedups).
