# Report 22: Quartz v8 Runtime & Blackwell CUDA Speed Optimizations

**Hardware:** Local NVIDIA RTX 5090 (32 GB GDDR7, Blackwell SM 12.0a, WSL2)  
**Scope:** All 5 Quartz runtime & CUDA latency/throughput optimizations with accuracy parity, lossless speculative verification, and per-feature environment kill-switches.

---

## Executive Summary (Before vs After on RTX 5090)

| #      | Optimization                                                    | Metric                                              | Before                                                | After                                                         | Speedup / Delta                                     | Parity / Accuracy                                                | Kill-Switch                                    |
| ------ | --------------------------------------------------------------- | --------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------- |
| **1**  | **Micro-Batched S1 Prefill + Packed GPU Schema Head**           | `4b-v8-nvfp4` `C=8` `original.jsonl`                | `28.66 dec/s` (`p50 274.3 ms`)                        | **`73.79 dec/s`** (**`p50 107.6 ms`**)                        | **2.57×** (`1.53×` vs `h2o-lightning-4b`'s `48.22`) | `32/32` argmax match (`max_prob_diff 0.0068`)                    | `QUARTZ_NO_S1_BATCH=1`                         |
| **1**  | **Micro-Batched S1 Prefill + Packed GPU Schema Head**           | `4b-v8-int8` `C=8` `original.jsonl`                 | `27.44 dec/s` (`p50 288.5 ms`)                        | **`69.71 dec/s`** (**`p50 113.4 ms`**)                        | **2.54×** (`p95 294.5 -> 120.9 ms`)                 | `32/32` argmax match (`max_prob_diff 0.0071`)                    | `QUARTZ_NO_S1_BATCH=1`                         |
| **2**  | **GPU-VRAM Prefix KV Cache + Zero-PCIe S1→S2 Handoff**          | `4b-v8-int8` S1→S2 TTFT (3,917 toks)                | `358.20 ms`                                           | **`113.71 ms`**                                               | **3.15×**                                           | `exact_match = true`                                             | `QUARTZ_NO_PREFIX_CACHE=1`                     |
| **2**  | **GPU-VRAM Prefix KV Cache + Zero-PCIe S1→S2 Handoff**          | `4b-v8-nvfp4` S1→S2 TTFT (3,917 toks)               | `355.38 ms`                                           | **`100.63 ms`**                                               | **3.53×**                                           | `exact_match = true`                                             | `QUARTZ_NO_PREFIX_CACHE=1`                     |
| **2**  | **GPU-VRAM Prefix KV Cache + Zero-PCIe S1→S2 Handoff**          | `4b-v8-int8` S2→S2 Follow-up TTFT / S1 Doc Repeat   | `304.1 ms` / `409.9 ms`                               | **`65.96 ms`** / **`145.67 ms`**                              | **4.61×** / **2.81×**                               | `exact_match = true` / **`0.000000`** prob diff                  | `QUARTZ_NO_PREFIX_CACHE=1`                     |
| **3**  | **Bandwidth-Bound Blackwell `NVFP4` GEMV Kernels**              | `4b-v8-nvfp4` `B=1` / `B=2` / `B=4` (`bench-batch`) | `114.6` / `212.7` / `375.3 tok/s` (`46.8` in Rep. 16) | **`210.0`** / **`357.2`** / **`479.8 tok/s`**                 | **1.83×** vs TC (**4.49×** vs Rep. 16!)             | `4/4 exact_match_vs_b1 = true`, `<1e-4` kernel parity            | `QUARTZ_NO_NVFP4_GEMV=1`                       |
| **3**  | **Bandwidth-Bound Blackwell `NVFP4` GEMV Kernels**              | `2b-v8-nvfp4` `B=1` / `B=2` / `B=4` (`bench-batch`) | `183.8` / `333.9` / `571.6 tok/s` (`78.5` in Rep. 16) | **`325.4`** / **`537.1`** / **`680.7 tok/s`**                 | **1.77×** vs TC (**4.15×** vs Rep. 16!)             | `4/4 exact_match_vs_b1 = true`, `quartz chat` `261.1 tok/s` (4B) | `QUARTZ_NO_NVFP4_GEMV=1`                       |
| **4**  | **Conditional `SoM` + Fast Catmull-Rom Resize + Single Decode** | 300-img ImageJevBench Box (`4b-v8-int8 @560`)       | `p50 632.9 ms`, `BoxIntel 68.72`, `Acc@0.5 78.0%`     | **`p50 363.8 ms`**, **`BoxIntel 68.79`**, **`Acc@0.5 78.7%`** | **1.74× faster** (`-269.1 ms` p50)                  | **+0.07 BoxIntel**, **+0.7% Acc@0.5**                            | `QUARTZ_NO_FAST_BOX=1`, `QUARTZ_SLOW_RESIZE=1` |
| **5a** | **Lossless Dual-Graph Prompt-Lookup N-Gram Spec Decode**        | Hard S2 `<                                          | channel>thought` (`4b-v8-int8`, 12×256 toks)          | `3,684 ms` (`M=1`), `3,065 ms` (`EAGLE-3`)                    | **`2,658 ms`** (`96.8 tok/s`)                       | **1.39× vs `M=1`**, **1.15× vs `EAGLE-3`**                       | **`12/12` (100.0%) bit-exact lossless**        | `QUARTZ_NO_SPEC_DECODE=1` |
| **5a** | **Lossless Dual-Graph Prompt-Lookup N-Gram Spec Decode**        | Hard S2 `<                                          | channel>thought` (`4b-v8-nvfp4`, 12×256 toks)         | `3,672 ms` (`M=1`), `2,926 ms` (`MTP`)                        | **`2,820 ms`** (`95.5 tok/s`)                       | **1.30× vs `M=1`**, **1.04× vs `MTP`**                           | **`12/12` (100.0%) bit-exact lossless**        | `QUARTZ_NO_SPEC_DECODE=1` |
| **5b** | **100% GPU-Resident + CUDA-Graphed Conformer & SigLIP ViT**     | Audio (`4b-v8-int8`, 250 clips)                     | `p50 218.9 ms`, `RTF 0.0347`                          | **`p50 96.8 ms`**, **`RTF 0.0165`** (60.6× RT)                | **2.26× faster** (`p95 392.3 -> 158.1 ms`)          | `cls_acc 92.15%`, `ts_acc_05 100.0%`                             | `QUARTZ_NO_AUDIO_GRAPH=1`                      |
| **5b** | **100% GPU-Resident + CUDA-Graphed Conformer & SigLIP ViT**     | Video (`4b-v8-int8`, 150 clips)                     | `p50 387.4 ms`, `13.24 FPS`                           | **`p50 120.3 ms`**, **`38.38 FPS`** (`49.8 FPS` timespan)     | **3.22× faster** (`2.90×` FPS)                      | `cls_acc 98.00%`, `ts_mean_iou 0.7492` (exact)                   | `QUARTZ_NO_VISION_GRAPH=1`                     |

---

## 1. Micro-Batched System-1 Prefill & Packed GPU Schema Head

### Implementation

- **Adaptive micro-batching queue (`rust/crates/quartz-server/src/main.rs`):** Coalesces concurrent batchable pure-text `/v1/decide` requests (`B = 1..8`, `3.5 ms` coalesce window when concurrent traffic is active; automatically drops to `0 ms` wait after 3 consecutive single-request arrivals so `C=1` pays zero latency penalty). Env controls: `QUARTZ_NO_S1_BATCH=1` (kill-switch), `QUARTZ_S1_BATCH_MAX`, `QUARTZ_S1_BATCH_WINDOW_US`.
- **Zero-alloc packed CUDA decoder (`rust/crates/quartz-rt/src/cuda_decoder.rs`):** Converted `run_gemma4_decoder_cuda_packed` from ~20 per-call `cudaMalloc`/`cudaFree` allocations to persistent `ScratchArena`, added GPU-resident INT8 `embed_tokens_per_layer` gather (`gather_i8_rows_f32`), fused PLE ops (`ple_init_scale_norm_combine`, `post_ple_norm_res_scale`), and dispatched each packed segment directly to the exact FP16 Tensor Core Flash Attention kernel (`sess.causal_gqa_attn`).
- **Packed GPU Schema Head (`rust/crates/quartz-rt/src/head.rs`, `lib.rs`):** Added `run_joint_schema_head_text_batch` to pack all `B` items into one pass through `evidence_layers`, `cross_field_layers`, and `option_scorer` with exact block-diagonal attention masks (reading the ~200M `d=2560` schema head weights once across the batch instead of `B` times, cutting `B=8` head latency from `~53 ms -> ~8 ms`), plus fast CPU `dot_f32_fast` for `[1, D]` `pool_span` scorers and skipping `beta_option_scorer` when no `multi_choice` field is requested.

### Live RTX 5090 Benchmark (`original.jsonl`, 32 items)

Raw JSON: [`research/opt1_s1_microbatch_bench.json`](opt1_s1_microbatch_bench.json)

| Model         | Concurrency | Before (`QUARTZ_NO_S1_BATCH=1`)                  | After (Micro-Batched)                                        | Speedup                  | Parity (`C=8` vs `C=1`)                   |
| ------------- | ----------- | ------------------------------------------------ | ------------------------------------------------------------ | ------------------------ | ----------------------------------------- |
| `4b-v8-nvfp4` | `C=1`       | `27.75 dec/s` (`p50 36.11 ms`)                   | `26.48 dec/s` (`p50 36.58 ms`)                               | `0.95×` (~0 ms overhead) | —                                         |
| `4b-v8-nvfp4` | `C=4`       | `28.37 dec/s` (`p50 139.13 ms`)                  | **`52.48 dec/s`** (`p50 72.97 ms`)                           | **1.85×**                | —                                         |
| `4b-v8-nvfp4` | `C=8`       | `28.66 dec/s` (`p50 274.32 ms`, `p95 291.56 ms`) | **`73.79 dec/s`** (**`p50 107.63 ms`**, **`p95 116.50 ms`**) | **2.57×**                | `32/32` argmax (`max_prob_diff 0.006775`) |
| `4b-v8-int8`  | `C=1`       | `25.89 dec/s` (`p50 38.23 ms`)                   | `25.66 dec/s` (`p50 38.70 ms`)                               | `0.99×`                  | —                                         |
| `4b-v8-int8`  | `C=4`       | `27.62 dec/s` (`p50 144.27 ms`)                  | **`52.25 dec/s`** (`p50 73.62 ms`)                           | **1.89×**                | —                                         |
| `4b-v8-int8`  | `C=8`       | `27.44 dec/s` (`p50 288.49 ms`, `p95 294.51 ms`) | **`69.71 dec/s`** (**`p50 113.35 ms`**, **`p95 120.94 ms`**) | **2.54×**                | `32/32` argmax (`max_prob_diff 0.007133`) |

---

## 2. GPU-VRAM Prefix KV Cache & Zero-PCIe S1→S2 KV Reuse

### Implementation

- **GPU-VRAM `GPU_PREFIX_CACHE` (`rust/crates/quartz-rt/src/cuda_decoder.rs`):** Added an LRU VRAM-resident prefix KV + final-hidden cache (up to 8 entries / 2 GiB VRAM cap, zero host clone, zero PCIe H2D/D2H, `<0.15 ms` D2D VRAM copy) plus GPU-resident `embed_tokens` gathering (`gather_i8_rows_f32`) for uncached suffixes only.
- **Zero-PCIe S1→S2 KV Handoff + VRAM Follow-up (`rust/crates/quartz-rt/src/cuda_decode_session.rs`, `lib.rs`, `decoder.rs`):**
  - Bumped `PERSISTENT_PLAN_CAP_KV = 4608` and `PERSISTENT_PLAN_CAP_PREFILL = 4096`.
  - Unified `decide_inline_logit_tied` prompt tokenization with `chat_complete_inner` (`[bos_token_id] + encode("<|turn>user\n...")`).
  - Wired `try_copy_gpu_prefix_kv_into_decode_plan` into both warm (`execute_cached_decode_plan`) and cold decode plan prefill paths (with clean zeroing of `[0..lcp]` in `d_e3_k_cache`/`d_e3_v_cache` so S1→S2 works even with EAGLE-3 active on `4b-v8-int8`).
  - Added `cached_prompt_ids` + `cached_e3_fused` to `CachedDecodePlan` for zero-copy S2→S2 multi-turn / follow-up VRAM reuse (including exact EAGLE-3 boundary edge `lcp - 1`).
  - Kill-switch: `QUARTZ_NO_PREFIX_CACHE=1`.

### Live RTX 5090 Benchmark

Raw JSON: [`research/opt2_prefix_and_s1s2_cache_bench.json`](opt2_prefix_and_s1s2_cache_bench.json)

| Model         | Workload (3,917-tok Long Doc / Orig)                 | Before (`NO_PREFIX_CACHE=1`) | After (GPU Prefix Cache) | Speedup           | Parity                                |
| ------------- | ---------------------------------------------------- | ---------------------------- | ------------------------ | ----------------- | ------------------------------------- |
| `4b-v8-int8`  | S1→S2 Handoff 1-tok TTFT (3,917 toks)                | `358.20 ms`                  | **`113.71 ms`**          | **3.15×**         | `exact_match = true`                  |
| `4b-v8-int8`  | S2→S2 Follow-up 1-tok TTFT (3,917 toks)              | `304.10 ms`                  | **`65.96 ms`**           | **4.61×**         | `exact_match = true`                  |
| `4b-v8-int8`  | S2→S2 Follow-up 24-tok E2E (3,917 toks)              | `506.79 ms`                  | **`241.74 ms`**          | **2.10×**         | `exact_match = true`                  |
| `4b-v8-int8`  | S1 Doc Repeat p50 (3,917 toks, 5/5 hits)             | `409.92 ms`                  | **`145.67 ms`**          | **2.81×**         | **`0.000000`** max prob diff          |
| `4b-v8-int8`  | S1 Shared Sys Prompt (`15/16`) / Orig Repeat (`8/8`) | `43.86` / `43.89 ms`         | `41.15` / `38.03 ms`     | `1.07×` / `1.15×` | `0.0006` / `0.0035` diff              |
| `4b-v8-nvfp4` | S1→S2 Handoff 1-tok TTFT (3,917 toks)                | `355.38 ms`                  | **`100.63 ms`**          | **3.53×**         | `exact_match = true`                  |
| `4b-v8-nvfp4` | S2→S2 Follow-up 1-tok TTFT (3,917 toks)              | `304.37 ms`                  | **`62.39 ms`**           | **4.88×**         | `exact_match = true`                  |
| `4b-v8-nvfp4` | S2→S2 Follow-up 24-tok E2E (3,917 toks)              | `554.84 ms`                  | **`238.15 ms`**          | **2.33×**         | FP16 cuBLAS tile tie-break at tok #17 |
| `4b-v8-nvfp4` | S1 Doc Repeat p50 (3,917 toks, 5/5 hits)             | `421.50 ms`                  | **`147.21 ms`**          | **2.86×**         | **`0.000000`** max prob diff          |

> **Roofline note on short `Orig` prompts (~160 toks):** On RTX 5090 (1.79 TB/s GDDR7, 420 TFLOPS FP16 TC), the prefill compute-to-bandwidth ridge point is ~235 tokens, so `M=35` (cached suffix) and `M=160` (full short prompt) are both weight-bandwidth bound (~20 ms + ~8 ms schema head). On long documents (>500–3,917 tokens) and S1→S2 escalations where compute dominates, GPU VRAM prefix caching delivers **2.8×–4.9×** speedups.

---

## 3. Bandwidth-Bound Blackwell `NVFP4` GEMV Kernels (`M=1..8`)

### Implementation

- **Zero-`ldexpf` bit-manipulation + exact FP16x2 E2M1 dot (`rust/crates/quartz-kernels/src/cuda_v3.rs`, `cuda.rs`):**
  - Replaced `ldexpf` in `qtz_ue4m3_to_f32` with 3-instruction bit shifts.
  - Added L1-resident unpacked `X_f16` (exact E2M1 `f16x2`) output to `quartz_quant_{f32,q8}_to_nvfp4_kernel` so GEMV kernels do zero activation unpacking, and implemented `qtz_dot16_e2m1_xf16` using exact FP16x2 FMAs (each 8-element half sums to `<= 288.0 <= 512.0` → 0.0-ULP exact in FP16).
  - Implemented 8 coalesced bandwidth-bound NVFP4 GEMV kernels (`w16`, `w32`, `qkv`, `dual_geglu` × `m1to3` and `m4to8`) sharing identical 16/32-lane warp reduction trees so `B=1..8` achieve **bit-exact parity (`exact_match_vs_b1 = true`)**, while retaining `mma.m16n8k64` TC kernels via kill-switches `QUARTZ_NO_NVFP4_GEMV=1` (pure TC for all `M`) and `QUARTZ_NVFP4_TC_M4=1` (GEMV for `M=1..3`, TC for `M>=4`).
  - Extended `test_blackwell_nvfp4_tc_bit_exact` to test all 4 kernel families across `M = 1, 2, 3, 4, 8` vs TC (`< 1e-4` parity) — **PASSING**.

### Live RTX 5090 `quartz bench-batch` Results (`max_tokens=64`)

Raw JSON: [`research/opt3_bench_batch_4b_nvfp4_after.json`](opt3_bench_batch_4b_nvfp4_after.json), [`research/opt3_bench_batch_2b_nvfp4_after.json`](opt3_bench_batch_2b_nvfp4_after.json)

| Model         | Batch | Report 16 Baseline | Pre-Opt TC (`NO_NVFP4_GEMV=1`) | After (NVFP4 GEMV) | Speedup vs TC / Rep. 16 | `exact_match_vs_b1` |
| ------------- | ----- | ------------------ | ------------------------------ | ------------------ | ----------------------- | ------------------- |
| `4b-v8-nvfp4` | `B=1` | `46.8 tok/s`       | `114.6 tok/s`                  | **`210.0 tok/s`**  | **1.83×** / **4.49×**   | `true`              |
| `4b-v8-nvfp4` | `B=2` | —                  | `212.7 tok/s`                  | **`357.2 tok/s`**  | **1.68×**               | `true`              |
| `4b-v8-nvfp4` | `B=4` | —                  | `375.3 tok/s`                  | **`479.8 tok/s`**  | **1.28×**               | `true`              |
| `4b-v8-nvfp4` | `B=8` | —                  | `601.9 tok/s`                  | **`592.5 tok/s`**  | `0.98×`                 | `true`              |
| `2b-v8-nvfp4` | `B=1` | `78.5 tok/s`       | `183.8 tok/s`                  | **`325.4 tok/s`**  | **1.77×** / **4.15×**   | `true`              |
| `2b-v8-nvfp4` | `B=2` | —                  | `333.9 tok/s`                  | **`537.1 tok/s`**  | **1.61×**               | `true`              |
| `2b-v8-nvfp4` | `B=4` | —                  | `571.6 tok/s`                  | **`680.7 tok/s`**  | **1.19×**               | `true`              |
| `2b-v8-nvfp4` | `B=8` | —                  | `866.1 tok/s`                  | **`857.3 tok/s`**  | `0.99×`                 | `true`              |

- Live `quartz chat` (with MTP) on `4b-v8-nvfp4`: **`182.3 -> 261.1 tok/s`** (now surpassing `4b-v8-int8`'s `249.9 tok/s`).

---

## 4. Conditional `SoM` Crop Verifier + Fast Vision Crop/Resize

### Implementation

- **Single-decode `DecodedImage` + Multi-threaded Separable Catmull-Rom Resize (`rust/crates/quartz-media/src/lib.rs`, `quartz-rt/src/lib.rs`):**
  - Decodes the input JPEG/PNG/WebP **once** into `DecodedImage` and reuses it directly across Full-Frame, S2 Zoom, SoM Crop Verifier, and `box_tiled` (eliminating 2×–3× redundant decodes).
  - Replaced single-threaded `imageops::resize(..., FilterType::CatmullRom)` (~60–110 ms on 2K/4K screenshots) with a multi-threaded (`std::thread::scope`, up to 8 cores) separable Catmull-Rom cubic resizer operating directly on any `(x1, y1, cw, ch)` sub-rectangle (~2–3 ms, preserving exact text/UI sharpness; `QUARTZ_SLOW_RESIZE=1` kill-switch).
- **Conditional S2 Zoom & `SoM` Verifier Gating (`rust/crates/quartz-rt/src/lib.rs`):**
  - Skips redundant Pass-3 S2 Zoom when S1 and S2 coarse already strongly agree (`(area >= 0.02 && s1_s2_coarse_iou >= 0.48) || s1_s2_coarse_iou >= 0.65`), while preserving full `560`-token Catmull-Rom zoom on all tiny (`area < 0.02`) and disagreeing targets.
  - Gates Pass-4 `SoM` Crop Verifier on credible S1 candidates (`*present_prob >= 0.50 && s1_area >= 0.0015`) when S1/S2 disagree (`IoU < 0.25`) and zoom consistency is weak (`< 0.45`).
  - Combined with CUDA-Graphed SigLIP ViT (Opt 5b). Kill-switches: `QUARTZ_NO_FAST_BOX=1`, `QUARTZ_SLOW_RESIZE=1`, `QUARTZ_BOX_SOM_VERIFY=0`.

### Live RTX 5090 Full 300-Image ImageJevBench Box Benchmark (`quartz-4b-v8-int8 @560` + `box_specialist.lora.safetensors`)

Raw JSON: [`research/opt4_box560_fast_som_bench.json`](opt4_box560_fast_som_bench.json) vs baseline [`research/jevbench_v8_4b_box560_flagship_promoted.json`](jevbench_v8_4b_box560_flagship_promoted.json)

| Metric                          | Baseline (Promoted Flagship) | After (Fast Conditional SoM + Catmull-Rom + ViT Graph) | Delta                           |
| ------------------------------- | ---------------------------- | ------------------------------------------------------ | ------------------------------- |
| **HTTP `p50`**                  | `632.92 ms`                  | **`363.76 ms`**                                        | **1.74× faster (`-269.16 ms`)** |
| **HTTP `p95`**                  | `910.59 ms`                  | **`839.53 ms`**                                        | `-71.06 ms`                     |
| **BoxIntel (`mean_iou × 100`)** | `68.72`                      | **`68.79`**                                            | **+0.07** (target `>= 68.4`)    |
| **`Acc@0.5`**                   | `78.00%`                     | **`78.67%`**                                           | **+0.67%** (target `>= 77.5%`)  |
| `coco/single` (`n=80`)          | `82.93` (`95.0%`)            | **`84.32` (`96.25%`)**                                 | `+1.39`                         |
| `coco/ref` (`n=70`)             | `73.59` (`81.4%`)            | `72.91` (`80.0%`)                                      | `-0.68`                         |
| `coco/small` (`n=50`)           | `48.61` (`58.0%`)            | **`48.67` (`60.0%`)**                                  | `+0.06` (`+2.0%` Acc@0.5)       |
| `doc/doc` (`n=50`)              | `62.50` (`68.0%`)            | `60.55` (`68.0%`)                                      | `0.0%` Acc@0.5                  |
| `ui/ui` (`n=50`)                | `65.51` (`76.0%`)            | **`66.55` (`78.0%`)**                                  | **`+1.04` (`+2.0%` Acc@0.5)**   |

---

## 5. Lossless Speculative Decoding for S2 Reasoning + CUDA-Graphed SigLIP ViT & Audio Conformer

### 5a. Lossless Dual-Graph Prompt-Lookup / N-Gram Self-Speculative Decoding

- **Implementation (`rust/crates/quartz-rt/src/cuda_decode_session.rs`):**
  - Added `PromptNgramDrafter` (O(1) 3-gram/2-gram lookup over `prompt_ids + generated`, `< 1 µs`/step on CPU) and `CudaSpecMode::PromptLookup(K)` (`K=3` default, `QUARTZ_NGRAM_K=1..5`).
  - Captures **dual CUDA Graphs** sharing the same VRAM buffers (`graph_exec` at `M = 1 + K = 4` for n-gram hits, `graph_exec_m1` at `M = 1` for n-gram misses → **0% slowdown on unmatchable prose**, zero neural drafter weights/compute, 100% bit-exact lossless greedy verification).
  - Auto-enabled for `high_effort` Looped-Core `<|channel>thought` reasoning (where it beats both `EAGLE-3` and `MTP`!) and as automatic fallback whenever `MTP`/`EAGLE-3` is unavailable (`base_ctx`, multimodal S2, or base models). Kill-switch: `QUARTZ_NO_SPEC_DECODE=1` (explicit override: `QUARTZ_SPEC_MODE=ngram|eagle3_k3|mtp`, `QUARTZ_SPEC_DECODE=1`).

#### Live RTX 5090 Hard S2 `<|channel>thought` Benchmark (12 `hard.jsonl` items × 256 toks, `reasoning_effort="high"`)

Raw JSON: [`research/opt5_spec_decode_s2_bench.json`](opt5_spec_decode_s2_bench.json)

| Model         | Mode                                  | Hard S2 `p50`    | Mean Latency     | End-to-End `tok/s` | Speedup vs `M=1`               | Exact Token Match vs `M=1`    |
| ------------- | ------------------------------------- | ---------------- | ---------------- | ------------------ | ------------------------------ | ----------------------------- |
| `4b-v8-int8`  | Baseline `M=1` (`NO_SPEC_DECODE=1`)   | `3,684.0 ms`     | `3,503.9 ms`     | `73.1 tok/s`       | `1.00×`                        | ref                           |
| `4b-v8-int8`  | Existing `EAGLE-3 K=3`                | `3,065.1 ms`     | `2,885.9 ms`     | `88.7 tok/s`       | `1.20×`                        | `12/12`                       |
| `4b-v8-int8`  | **NEW `PromptLookup N-Gram` (`K=3`)** | **`2,658.4 ms`** | **`2,643.3 ms`** | **`96.8 tok/s`**   | **1.39×** (`1.15×` vs EAGLE-3) | **`12/12` (100.0% lossless)** |
| `4b-v8-nvfp4` | Baseline `M=1` (`NO_SPEC_DECODE=1`)   | `3,672.0 ms`     | `3,455.9 ms`     | `74.1 tok/s`       | `1.00×`                        | ref                           |
| `4b-v8-nvfp4` | Existing `MTP K=3`                    | `2,926.2 ms`     | `2,811.5 ms`     | `91.1 tok/s`       | `1.25×`                        | `12/12`                       |
| `4b-v8-nvfp4` | **NEW `PromptLookup N-Gram` (`K=3`)** | **`2,819.9 ms`** | **`2,681.3 ms`** | **`95.5 tok/s`**   | **1.30×** (`1.04×` vs MTP)     | **`12/12` (100.0% lossless)** |

### 5b. 100% GPU-Resident + CUDA-Graphed Audio USM-Conformer & SigLIP ViT

- **CUDA Kernels & Stream Capture Fix (`rust/crates/quartz-kernels/src/cuda.rs`):**
  - Added `audio_chunked_rel_attn_f32_kernel` and `audio_glu_dwconv1d_f32_kernel`, eliminating all **24 Host↔GPU sync round-trips** per audio clip across the 12 Conformer layers.
  - Fixed 10 vision/audio kernel launch sites (`clip_inplace`, `silu_inplace`, `residual_add_scaled`, `vision_2d_rope`, `bidir_mha`, `vision_scale_pixels`, `vision_add_pos_embed`, `vision_pool_standardize`) that previously passed `null` (default stream 0) instead of `self.stream`, enabling 100% faithful CUDA Graph capture.
  - Added `CudaSession::scratch_ptrs()` so cached graphs automatically invalidate and re-capture if reusable FP16 scratch buffers grow on a later larger prefill.
- **Static-Shape CUDA Graph Caches (`cuda_vision.rs`, `cuda_audio.rs`):**
  - `VISION_GRAPH_CACHE` captures all 16 SigLIP ViT layers + 3×3 pooler + `embed_vision` per `(cuda_ptr, model_key, n_valid, n_soft)` (max 6 shapes, `QUARTZ_NO_VISION_GRAPH=1` kill-switch).
  - `AUDIO_GRAPH_CACHE` captures all 12 USM-Conformer layers + `output_proj` per bucketed `seq_pad = ceil32(seq_len)` (exact mathematical equivalence via causal conv1d + attention mask; max 6 shapes, `QUARTZ_NO_AUDIO_GRAPH=1` kill-switch).

#### Live RTX 5090 Audio & Video Benchmark (`bench_audio_video_v8.py`, 250 Audio + 150 Multi-Frame Video)

Raw JSON: [`research/opt5_audio_video_graph_after.json`](opt5_audio_video_graph_after.json), [`research/opt5_audio_video_graph_before.json`](opt5_audio_video_graph_before.json), Dec 7 baseline [`research/audio_video_v8_eval.json`](audio_video_v8_eval.json)

| Track (`4b-v8-int8`)      | Dec 7 Baseline                               | Eager GPU (`NO_*_GRAPH=1`, `SLOW_RESIZE=1`)  | **After (CUDA-Graphed + Fast Resize)**                     | Speedup vs Baseline       | Parity                                                  |
| ------------------------- | -------------------------------------------- | -------------------------------------------- | ---------------------------------------------------------- | ------------------------- | ------------------------------------------------------- |
| **Audio** (`n=250`)       | `p50 218.9 ms`, `p95 392.3 ms`, `RTF 0.0347` | `p50 100.2 ms`, `p95 158.3 ms`, `RTF 0.0168` | **`p50 96.8 ms`**, **`p95 158.1 ms`**, **`RTF 0.0165`**    | **2.26×** (`60.6×` RT)    | `cls_acc 92.15%`, `ts_acc_05 100.0%`                    |
| **Video** (`n=150`)       | `p50 387.4 ms`, `p95 432.5 ms`, `13.24 FPS`  | `p50 141.2 ms`, `p95 179.1 ms`, `32.67 FPS`  | **`p50 120.3 ms`**, **`p95 152.5 ms`**, **`38.38 FPS`**    | **3.22×** (**2.90×** FPS) | **`cls_acc 98.00%`**, **`ts_mean_iou 0.7492`** (exact!) |
| **Audio (`4b-v8-nvfp4`)** | —                                            | —                                            | **`p50 95.3 ms`**, **`RTF 0.0160`** (`62.5×` RT)           | —                         | `cls_acc 92.36%`, `ts_acc_05 97.06%`                    |
| **Video (`4b-v8-nvfp4`)** | —                                            | —                                            | **`p50 115.1 ms`**, **`39.99 FPS`** (`51.98 FPS` timespan) | —                         | `cls_acc 96.29%`, `ECE 0.0173`, `ts_mean_iou 0.7554`    |

---

## Verification Gate Status

- `cargo check --manifest-path rust/Cargo.toml`: **PASS (0 warnings)**
- `cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib`: **PASS (17/17 tests)** — including `test_blackwell_nvfp4_tc_bit_exact`, `test_cuda_lora_sidecar_parity`, `test_causal_gqa_flash_prefill_fp16tc_parity`, `test_bidir_mha_flash_hd64_fp16tc_parity`, `test_media_fixtures_match_pytorch`
- `pytest python/tests -q`: **PASS (26/26 tests)**
- `python/scripts/verify_v10_sidecars_and_prefill.py`: **PASS** (`s1_max_prob_diff = 0.0`, `s2_base_exact_with_loras_loaded = true`, `s2_base_exact_after_hot_swap_roundtrip = true`, `NVFP4` long-policy prefill `9,870.9 tok/s`, [v10_zero_drift_and_nvfp4_lora_verify.json](v10_zero_drift_and_nvfp4_lora_verify.json)).
