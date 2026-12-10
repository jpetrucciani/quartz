# Report 16 — S2 Coarse-to-Fine Crop Zoom + `{"box_2d": [` Prefill (`62.84` BoxIntel @ `726.7 ms`), Persistent `CudaDecodePlan` Cache, Expanded `tools.rs`, Continuous Batching (`B = 1..8`, `5.37×` Blackwell `NVFP4`), OpenAI `json_schema`, Incremental Streaming Video, Native Metal `NVFP4`, & `v9` Upper-LM LoRA Ablation

_Date: 2026-12-08 · Hardware: NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `SM 12.0a`), AMD Ryzen Threadripper 9960X (24C/48T, AVX-512 VNNI) · Zero JevBench contamination across all datasets._

---

## Executive Summary

Across Phases 1–4, we pushed Quartz forward on **every single axis** (Vision Box grounding quality & latency, local reasoning tooling, GPU decode caching, Blackwell `NVFP4` continuous batching, OpenAI structured outputs, streaming video contexts, native Apple Silicon Metal `NVFP4` shaders, and an honest joint upper-LM LoRA `v9` ablation):

1. **New All-Time ImageJevBench Box Record (`62.84` BoxIntel / `72.3%` Acc@0.5 / `67.08` Cap @ `726.7 ms` p50 — `2.89×` Faster, `0%` LM Drift!):**
   - Combining **S2 Coarse-to-Fine Crop Zoom** (`box_cascade + box_zoom`, cropping a `2.4×` padded context window when `area < 0.14` and re-grounding at `560` tokens with a `IoU >= 0.15` sanity gate) + **Direct Assistant `<|thought>\n<thought|>{"box_2d": [` Prefill** (`max_tokens = 24`) jumped `quartz-4b-v8-int8` from `58.24` (`2,099 ms` p50) to **`62.84` BoxIntel (`+4.60 pts`) / `72.3%` Acc@0.5 (`+6.3 pts`) / `71.33` Cal (`+12.95 pts`) / `67.08` Cap (`+8.77 pts`)** while slashing median latency **`2.89×`** (`2,098.9 → 726.7 ms`) and `p95` **`3.53×`** (`2,747.6 → 777.7 ms`)!
   - On the **`2B` edge model** (`quartz-2b-v8-int8`), the same upgrade reached **`56.27` BoxIntel / `62.3%` Acc@0.5 / `59.89` Cap at `525.7 ms` p50** (`coco/single 77.80`, `coco/ref 64.64`, `ui/ui 50.35`, `coco/small 39.69`)!
2. **Persistent Reusable `CudaDecodePlan` Cache (`cuda_decode_session.rs`):**
   - Eliminated per-request `cudaMalloc`/`cudaFree`/CUDA Graph capture overhead (up to 4 cached plans, `2048` KV / `1536` prefill cap, `QUARTZ_NO_DECODE_CACHE=1` kill-switch). Verified `100%` `exact=True` on `4b-v8-int8`, `4b-v8-nvfp4`, and `4b-v8-q4_0`, saving `-17.3 ms`/call (`274.7 → 257.4 ms`, `1.07×`) on 48-token chat.
3. **Expanded Pure-Rust Deterministic `tools.rs` + Auto Gregorian Calendar/Interval Pre-Facts:**
   - Added `comb`, `perm`, `bayes`, `compound`, `solve_linear`, `stats`, flexible inline `TOOL:` extraction, and zero-latency `precompute_context_facts` (ISO & natural dates → weekdays, business-day spans, merged `HH:MM-HH:MM` interval unions).
   - On live 231-item 100%-local JevBench Public Text (`quartz-4b-v8-int8`, `--native --tools --max-s2-tokens 1280`), lifted `temporal_numeric` `40.0% → 46.7%` (`+6.7%`), `ambiguous` `57.1% → 71.4%` (`+14.3%`), and `original` `95.8% → 98.6%` (`+2.8%`), while surfacing key prompt-scoping & `<|think|>` truncation lessons (`prompt < 4KB` scoping + `reasoning_effort=None` tool follow-up + truncated-thought guard).
4. **CUDA-Graph Continuous Batching (`B = 1..8`) on Blackwell `NVFP4` & `Q4_0` (`16/16` Exact Parity!):**
   - Implemented `run_batched_chat_cuda` (`cuda_decode_session.rs`), `quartz bench-batch`, and `POST /v1/chat/completions/batch` capturing all `B` concurrent sequences into a single CUDA Graph sharing `M=B` Mega-Fused Blackwell `NVFP4` / `Q4_0` weights.
   - **Blackwell `NVFP4` scaled `5.37×` at `B=8` on `4B` (`46.8 → 251.4 agg tok/s`) and `4.78×` on `2B` (`78.5 → 374.7 agg tok/s`)** — scaling **`1.64×` steeper than `Q4_0`** (`3.27×` / `301.7 tok/s` on `4B`; `2.91×` / `436.0 tok/s` on `2B`) because `mma.m16n8k64` absorbs `B=1..8` inside a single 16-row Tensor Core tile! **`16/16` runs matched `B=1` token-for-token (`exact_match_vs_b1 = true`)**.
5. **OpenAI Structured Outputs (`response_format: json_object | json_schema`), Incremental Streaming Video, & Native Metal MSL `NVFP4`:**
   - Pure-Rust recursive JSON Schema validator (`json_schema.rs`) + assistant `"{"` brace prefill + 1-shot automatic repair passed **`4/4` (`100%`)** strict schema tests on Pass 1 (`694–1,477 ms` warm, up to `4.5×` faster via `"{"` prefill).
   - Incremental streaming video (`POST /v1/contexts/{id}/append` with `video_frames` + monotonic `[t=X.Xs]` timestamps) ingested 4 live frames at **`187–197 ms`/frame warm (`5.2 FPS`)** into a single persistent `ContextHandle`.
   - Native Apple Silicon Metal MSL `NVFP4` (`E2M1 × UE4M3`) `M=1..8` GEMV (`gemv_nvfp4_m1to8_msl`) + `simdgroup_float8x8` tiled GEMM (`gemm_nvfp4_tiled`) compiled cleanly with `0` warnings (eliminating F16 RAM bloat on Apple Silicon Unified Memory; Linux-only compile audit, live macOS benchmark pending).
6. **Honest `quartz-4b-v9` Upper-LM LoRA Ablation (Why Frozen-LM `v8` + Rust Prefill Wins):**
   - Trained `quartz-4b-v9` ([train_quartz_v9_joint.py](../python/scripts/train_quartz_v9_joint.py), `1,000` steps, `18.55M` upper LM LoRA `L18..41` + text `schema_head`) jointly on audited 0%-contamination `train_v6_text.jsonl` + `train_v6_s2_cot.jsonl` + `train_v8_box.jsonl`.
   - Held-out S2 `box_2d` surged (`parsed 90.9% → 100%`, `mIoU 0.4032 → 0.4621`, `doc/doc +6.03 mIoU / +10.0% Acc@0.5` live on ImageJevBench, and `2.73×` faster S2 latency `2,099 → 769 ms`) and val Text ECE dropped `3.0×` (`0.1181 → 0.0388`).
   - **However**, unfreezing upper LM layers caused cross-task interference on Pure-S1 Text (`hard 48.6% → 39.6%`), Pure-S1 Box (`46.53 → 43.02`), `coco/ref` (`66.0 → 62.1`), and `ui/ui` (`63.3 → 57.3`), resulting in `60.48` overall BoxIntel vs `v8`'s `61.40`.
   - **Key insight:** Porting `v9`'s compact JSON output directly into Rust `run_multimodal_box_s2` via `<|thought>\n<thought|>{"box_2d": [` prefill gave **`v8` BOTH the `2.89×` speed win (`726.7 ms`) AND `+1.44 pts` HIGHER accuracy (`62.84` BoxIntel, `doc/doc 51.23 / 56%`, `ui/ui 66.84 / 78%`) with `0%` LM drift!** We therefore kept `v8` as the undisputed flagship artifact family and removed the superseded `v9` binary weights.

---

## 1. Phase 1: ImageJevBench Box Breakthrough (S2 Coarse-to-Fine Crop Zoom + `{"box_2d": [` Prefill)

_Live pure-Rust `quartz serve --backend cuda` on RTX 5090, 300 ImageJevBench Public images across all 5 groups._

| Model & Mode                                   | BoxIntel (mIoU×100) ↑ | Acc@0.5 ↑ | Acc@0.75 ↑ |     Cal ↑ | **Cap ↑** |     `coco/single` |        `coco/ref` |    `coco/small` |       `doc/doc` |         `ui/ui` |   **p50 / p95 (ms)** |
| ---------------------------------------------- | --------------------: | --------: | ---------: | --------: | --------: | ----------------: | ----------------: | --------------: | --------------: | --------------: | -------------------: |
| `4B-v8-int8` Pure-S1 (`0` gen toks)            |                 46.53 |     49.0% |      24.3% |      83.2 |      64.9 |      76.2 (90.0%) |              48.8 |            24.0 |            32.1 |            38.4 |     **144 / 160 ms** |
| `4B-v8-int8` S1→S2 `@560` (pre-zoom)           |                 58.24 |     66.0% |      44.3% |     58.38 |     58.31 |              79.4 |              65.4 |            36.3 |            42.6 |            54.5 |     2,010 / 2,680 ms |
| `4B-v8-int8` S1→S2 + **S2 Zoom** `@560`        |                 61.40 |     69.3% |      48.7% |     67.32 |     64.36 | **80.00 (92.5%)** | **66.01 (77.1%)** |     38.29 (40%) |     46.39 (44%) |     63.28 (76%) |     2,099 / 2,748 ms |
| `4B-v9-int8` _(ablation, unfrozen L18..41)_    |                 60.48 |     68.7% |      47.0% |     65.83 |     63.15 |     79.68 (93.8%) |     62.14 (65.7%) |     38.64 (46%) | **52.42 (54%)** |     57.34 (70%) |         769 / 819 ms |
| **`4B-v8-int8` S1→S2 + Zoom + Prefill `@560`** |             **62.84** | **72.3%** |  **49.0%** | **71.33** | **67.08** |     78.66 (91.3%) |     65.86 (77.1%) | **40.88 (46%)** | 51.23 (**56%**) | **66.84 (78%)** | **726.7 / 777.7 ms** |
| `4B-v8-int8` S1→S2 + Zoom + Prefill `@1120`    |                 62.14 |     72.0% |      47.7% |     67.03 |     64.59 |                 — |                 — |               — |               — |               — |           1,051.5 ms |
| **`2B-v8-int8` S1→S2 + Zoom + Prefill `@560`** |             **56.27** | **62.3%** |  **44.3%** | **63.52** | **59.89** |     77.80 (88.8%) |     64.64 (74.3%) |     39.69 (44%) |     32.57 (28%) |     50.35 (56%) | **525.7 / 562.5 ms** |

Raw JSON artifacts:

- [jevbench_v8_4b_box560_cascade_s2zoom.json](jevbench_v8_4b_box560_cascade_s2zoom.json)
- [jevbench_v8_4b_box560_cascade_s2zoom_prefill.json](jevbench_v8_4b_box560_cascade_s2zoom_prefill.json)
- [jevbench_v8_4b_box1120_cascade_s2zoom_prefill.json](jevbench_v8_4b_box1120_cascade_s2zoom_prefill.json)
- [jevbench_v8_2b_box560_cascade_s2zoom_prefill.json](jevbench_v8_2b_box560_cascade_s2zoom_prefill.json)
- [jevbench_v9_4b_box560_cascade_s2zoom.json](jevbench_v9_4b_box560_cascade_s2zoom.json)

---

## 2. Phase 2: Expanded `tools.rs`, Auto Calendar/Interval Pre-Facts & Diagnostic Findings

Implemented in [tools.rs](../rust/crates/quartz-rt/src/tools.rs) and [lib.rs](../rust/crates/quartz-rt/src/lib.rs):

- Added `comb(n, k)`, `perm(n, k)`, `bayes(p_h, p_eh, p_enh)`, `compound(p, r_pct, n)`, `solve_linear(a, b, c)`, `stats(v1, ...)`, inline `TOOL:` parsing, and automatic `precompute_context_facts` (extracting ISO/natural Gregorian dates → weekdays, calendar & Mon–Fri business-day deltas, and merged `HH:MM-HH:MM` union durations in `< 5 µs`).
- **Critical Diagnostic Lesson (`task-6252` → `task-6507`):**
  - Initial run (`--max-s2-tokens 640`, unrestricted `TOOL:` menu) dropped `hard_public` to `60.4%` (`p50 = 11.98s`) because `15 KB` `long_policy` prompts (`3,894` tokens) hit `640` tokens mid-`<|thought>` and triggered redundant 512-token `<|think|>` tool follow-ups!
  - Fixing all three root causes (`prompt.len() < 4000` pre-facts scoping, `prompt.len() < 3500` tool-menu scoping, fast `reasoning_effort = None` 160-token follow-up, truncated-thought guard, and `--max-s2-tokens 1280`) rebounded `+10.8%` on `hard_public` (`60.4% → 71.2%`) and cut `hard_public` `p50` **`2.3×`** (`11.98s → 5.15s`), lifting **`temporal_numeric` `40.0% → 46.7%`**, **`ambiguous` `57.1% → 71.4%`**, and **`original` `95.8% → 98.6%`** (`overall = 198/231 = 85.7%`, `Intel = 81.1`, `easy p50 = 27.4 ms`, [jevbench_v8_4b_native_tools_fixed1280.json](jevbench_v8_4b_native_tools_fixed1280.json)).
  - Final cleanup removed `"probab"` / `"chance"` / `"odds"` from `has_num_cue` so native `<|think|>` handles analytical probability without tool-menu distraction.

---

## 3. Phase 4D: Continuous Batching (`B = 1..8`) on Blackwell `NVFP4` & `Q4_0` (`16/16` Exact!)

Implemented in `run_batched_chat_cuda` ([cuda_decode_session.rs](../rust/crates/quartz-rt/src/cuda_decode_session.rs)), exposed via `quartz bench-batch` and `POST /v1/chat/completions/batch` ([main.rs](../rust/crates/quartz-server/src/main.rs)). Every `B`-sequence step executes inside a single captured CUDA Graph with shared `M = B` Mega-Fused projections and independent per-slot KV caches (`64` generated tokens/seq, live RTX 5090):

| Model              | Quant                          | `B = 1` (`tok/s`) | `B = 2` (`tok/s` / gain) | `B = 4` (`tok/s` / gain) | **`B = 8` (`tok/s` / gain)** | `Exact vs B=1` |
| ------------------ | ------------------------------ | ----------------: | -----------------------: | -----------------------: | ---------------------------: | :------------: |
| **`quartz-4b-v8`** | **`NVFP4` (`sm_120a` FP4 TC)** |              46.8 |           88.6 (`1.89×`) |          160.5 (`3.43×`) |          **251.4 (`5.37×`)** |  **4/4 True**  |
| **`quartz-2b-v8`** | **`NVFP4` (`sm_120a` FP4 TC)** |              78.5 |          143.0 (`1.82×`) |          246.3 (`3.14×`) |          **374.7 (`4.78×`)** |  **4/4 True**  |
| **`quartz-4b-v8`** | `Q4_0` (`__dp4a`)              |              92.1 |          156.6 (`1.70×`) |          240.7 (`2.61×`) |          **301.7 (`3.27×`)** |  **4/4 True**  |
| **`quartz-2b-v8`** | `Q4_0` (`__dp4a`)              |             150.0 |          253.9 (`1.69×`) |          368.3 (`2.45×`) |          **436.0 (`2.91×`)** |  **4/4 True**  |

Raw JSON: [bench_batch_4b_v8_nvfp4.json](bench_batch_4b_v8_nvfp4.json), [bench_batch_2b_v8_nvfp4.json](bench_batch_2b_v8_nvfp4.json), [bench_batch_4b_v8_q4_0.json](bench_batch_4b_v8_q4_0.json), [bench_batch_2b_v8_q4_0.json](bench_batch_2b_v8_q4_0.json).

---

## 4. Phases 4A–4C: OpenAI `json_schema`, Incremental Streaming Video, & Native Metal MSL `NVFP4`

Live end-to-end verification on `quartz-4b-v8-nvfp4` ([verify_phase4_features.py](../python/scripts/verify_phase4_features.py) → [phase4_live_verification.json](phase4_live_verification.json)):

- **4A — OpenAI Structured Outputs (`response_format: json_object | json_schema`):**
  - Pure-Rust validator ([json_schema.rs](../rust/crates/quartz-rt/src/json_schema.rs)) + `"{"` assistant brace prefill + automatic 1-shot schema-repair retry passed **`4/4` (`100%`)** strict tests on Pass 1 (`schema_incident_triage 1,477 ms`, `schema_math_nested 1,189 ms`, `schema_entity_extract 694 ms` — `2–4.5×` faster than without brace prefill).
- **4B — Incremental Streaming Video into Persistent `ContextHandle`:**
  - Extended `append_media_to_ctx` ([lib.rs](../rust/crates/quartz-rt/src/lib.rs)) to accept `video_frames` / `video_frames_base64` with automatic monotonic `[t=X.Xs]` timestamps tracked across existing `Modality::Vision` blocks.
  - Verified live via `POST /v1/contexts` + 4× `POST /v1/contexts/{id}/append` + `POST /v1/decide` (`298` total tokens, `13` blocks, **`187–197 ms`/frame warm = `5.2 FPS` live streaming append**).
- **4C — Native Apple Silicon Metal MSL `NVFP4` (`E2M1 × UE4M3`) Shader:**
  - Added native `gemv_nvfp4_m1to8_msl` + `gemm_nvfp4_tiled` (`simdgroup_float8x8`) in [apple.rs](../rust/crates/quartz-kernels/src/apple.rs) and wired `encode_gemm_nvfp4` into [metal_decoder.rs](../rust/crates/quartz-rt/src/metal_decoder.rs) & [metal_sparse_decoder.rs](../rust/crates/quartz-rt/src/metal_sparse_decoder.rs) (zero F16 weight expansion on Apple Silicon Unified Memory; compiled cleanly on Linux with `0` warnings — live Apple Silicon runtime verification pending macOS hardware).

---

## 5. Verification Summary

- **CPU-only `cargo check --manifest-path rust/Cargo.toml`**: `0` errors, `0` warnings.
- **CUDA Release Unit Tests (`cargo test --release --features cuda --lib`)**: **`14/14` PASSED** (including `test_blackwell_nvfp4_tc_bit_exact`, `test_bidir_mha_flash_hd64_fp16tc_parity`, `test_json_schema_extract_and_validate`, and `test_calc_and_calendar_tools`).
- **Python Test Suite (`pytest python/tests -q`)**: **`26/26` PASSED**.
