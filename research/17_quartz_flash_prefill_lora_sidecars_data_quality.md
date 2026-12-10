# Report 17 — FP16 Tensor Core Causal FlashAttention-2 Prefill (`9,809 tok/s`, `-8.4 GB` VRAM), Pure-Rust CUDA Zero-Drift Hot-Swappable LoRA Sidecars (`66.52` BoxIntel / `74.7%` Acc@0.5 / `69.68` Cap @ `600 ms`), & Quantitative Data-Quality Audit

_Date: 2026-12-08 · Hardware: NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `SM 12.0a`), AMD Ryzen Threadripper 9960X (24C/48T, AVX-512 VNNI) · Zero JevBench contamination across all datasets._

---

## Executive Summary

We completed three tightly connected engineering and data-quality breakthroughs on top of frozen `quartz-4b-v8`:

1. **Track #1 — FP16 Tensor Core Causal GQA FlashAttention-2 Prefill + Zero-VRAM-Bloat On-the-Fly GPU Scratch Dequant (`-8.4 GB` VRAM, `2.92×`–`3.81×` Faster Prefill, up to `9,809 tok/s`!):**
   - Wrote **`causal_gqa_flash_prefill_fp16tc_kernel`** ([cuda.rs](../rust/crates/quartz-kernels/src/cuda.rs)) using Blackwell FP16 Tensor Cores (`mma.sync.aligned.m16n8k16`, `Br=16, Bc=32`, 4 warps split `D/4`, `100%` of `Q` & `O` in registers, `40.25 KB` static SMEM, `head_dim ∈ {256, 512}`, arbitrary `pos_offset` & `sliding_window`, `QUARTZ_CAUSAL_ATTN_F32=1` A/B kill-switch).
   - Replaced CPU `host_embeds`/`host_ple` scatter-gather (`160 MB` H2D) with GPU-resident `gather_i8_rows_f32` ([cuda_decode_session.rs](../rust/crates/quartz-rt/src/cuda_decode_session.rs)).
   - Added pure-PTX headerless (`cvt.rn.f16.f32`) on-the-fly GPU scratch FP16 weight dequantization (`dequant_q8_to_f16_kernel`, `dequant_q4_0_split_to_f16_kernel`, `dequant_nvfp4_split_to_f16_kernel`) into a single reusable `~55 MB` `d_b_scratch` buffer, **eliminating `~8.4 GB` of duplicate FP16 VRAM and `7.7s` cold-start CPU dequant**!
   - **Live `3,695`–`3,796`-token `long_policy` prefill on RTX 5090:**
     - `quartz-4b-v8-int8`: `COLD_1` **`15,858.6 → 4,162.1 ms` (`3.81×` faster)**; `WARM_1` **`1,250.7 → 428.0–435.5 ms` (`8,485–8,633 tok/s`, `2.92×` faster, `100%` exact 64-tok match)**.
     - `quartz-4b-v8-q4_0`: `WARM_1` **`420.2 ms` (`8,793 tok/s`)**, end-to-end 64-tok `1,018.1 ms`.
     - `quartz-4b-v8-nvfp4`: `WARM_1` **`387.0 ms` for `3,796` tokens (`9,808.8 tok/s`!)**.

2. **Track #2 — Pure-Rust CUDA Zero-Drift Hot-Swappable LoRA Sidecars (`*.lora.safetensors`, `35.41 MB` FP16 in VRAM, `0.000000` Base Drift!):**
   - Implemented `lora_q8_down_f16_kernel`, `lora_up_add_f16_kernel`, `linear_device_f16tc_add` (`cuBLAS beta=1.0`), `lora_add_from_f32_f16` (prefill), and `lora_add_from_q8_f16` (decode `M=1..8`, CUDA-Graph safe) in [cuda.rs](../rust/crates/quartz-kernels/src/cuda.rs), plus `LoraAdapter::load` in [lora.rs](../rust/crates/quartz-rt/src/lora.rs) (auto-normalizing both native `*.lora.safetensors` and PEFT `adapter_model.safetensors`).
   - Wired `DecodePlanKey.lora_id` ([cuda_decode_session.rs](../rust/crates/quartz-rt/src/cuda_decode_session.rs)) so base and LoRA CUDA Graphs live side-by-side with **`0 ms` swap latency** and **`0.000000` max System-1 probability diff / bit-exact base chat** ([v10_zero_drift_and_nvfp4_lora_verify.json](v10_zero_drift_and_nvfp4_lora_verify.json)), exposed via `--lora name=path` on `quartz serve` / `quartz chat` and `lora_adapter` on `/v1/chat/completions`.
   - **New All-Time ImageJevBench Box Record (`quartz-4b-v8-int8` + `35.41 MB` `box_specialist` LoRA on noise-purged `v10_box_clean`):**
     - **`BoxIntel = 66.52` (`+3.68 pts` over previous record `62.84`)**
     - **`Acc@0.5 = 74.7%` (`+2.4%`)** · **`Acc@0.75 = 55.3%` (`+6.3%`!)**
     - **`Cal = 72.84` (`+1.51 pts`)** · **`Box Capability Score = 69.68` (`+2.60 pts`, new record!)**
     - **`http_p50_ms = 599.9–635.6 ms`** (`-91` to `-127 ms` faster than `726.7 ms` even with the LoRA active!)
     - Per-group highlights: **`coco/single = 83.17 (95.0%)`**, **`coco/ref = 73.64 (81.4%, +7.78 pts)`**, **`doc/doc = 56.49 (58.0%, +5.26 pts)`**, **`coco/small = 43.70 (50.0%, +2.82 pts)`** ([jevbench_v8_4b_box560_lora_specialist.json](jevbench_v8_4b_box560_lora_specialist.json)).

3. **Track #3 — Quantitative Data-Quality Audit & Honest `hard_reason` v1 Off-Policy Lesson:**
   - Audited `train_v8_box.jsonl` (`78,196` rows) & `data/quartz_v6/` (`13,395` text + `6,498` CoT) in [data_quality_audit_v8_v6.json](data_quality_audit_v8_v6.json).
   - **Vision Box Cleanup (`curate_clean_box_sidecar_data.py`):** Purged **`14,727` (`18.8%`)** noisy, ambiguous generic (`"the table"`, `"the figure"`), extreme-sliver (`>25:1`), full-image (`area > 0.80`), negative, and contradictory multi-GT rows + fixed template quote/punctuation artifacts → `63,469` clean train + `4,025` clean val ([clean_audit.json](../data/quartz_v10_box_clean/clean_audit.json)). Directly fueled the **`+9.75 mIoU` held-out clean val jump (`doc 15% → 60%`)** and **`+3.68 pts` live ImageJevBench BoxIntel record**!
   - **Honest `hard_reason` v1 Off-Policy Ablation:** Trained an experimental `35.41 MB` `hard_reason` sidecar on Python-synthesized `8K–14K`-char `long_policy` + hard reasoning templates ([audit_v10_hard_reason.json](../data/quartz_v10_hard_reason/audit_v10_hard_reason.json), `0` JevBench 12-gram overlaps). Live 231-item A/B ([jevbench_v8_4b_cascade_fastprefill_base_t075.json](jevbench_v8_4b_cascade_fastprefill_base_t075.json) vs [jevbench_v8_4b_cascade_fastprefill_lora_hard_t075.json](jevbench_v8_4b_cascade_fastprefill_lora_hard_t075.json)) showed **`long_policy` +5.3% (`52.6% → 57.9%`)**, **`trap` +12.5% (`87.5% → 100.0%`)**, and **`2.0×–2.55×` faster `hard_public` (`p50 3.51s → 1.78s`, `p95 13.23s → 5.19s`)**, **but regressed `temporal_numeric` (`46.7% → 13.3%`) and `ambiguous` (`71.4% → 28.6%`)** because off-policy 3-line synthetic templates (`val_ce = 0.065`) over-compressed Gemma 4's native `<|think|>` reasoning and suppressed `TOOL:` calls. We therefore **did not ship** `hard_reason` v1 (binary removed) and mapped the exact **On-Policy RLVR / Rejection-Sampling** cure below.

---

## 1. Track #1 — Prefill Latency & VRAM Savings (`3,695`–`3,796` Token `long_policy` Prompt)

| Artifact             | Quant   | Old `COLD_1` |         **New `COLD_1`** | Old `WARM_1` |             **New `WARM_1`** | **Prefill Throughput** | **VRAM Saved** | 64-tok Parity  |
| -------------------- | ------- | -----------: | -----------------------: | -----------: | ---------------------------: | ---------------------: | -------------: | :------------: |
| `quartz-4b-v8-int8`  | `INT8`  |  15,858.6 ms | **4,162.1 ms (`3.81×`)** |   1,250.7 ms | **428.0–435.5 ms (`2.92×`)** |  **8,485–8,633 tok/s** |  **`~8.4 GB`** | **100% Exact** |
| `quartz-4b-v8-q4_0`  | `Q4_0`  |            — |                        — |            — |                 **420.2 ms** |        **8,793 tok/s** |  **`~8.4 GB`** | **100% Exact** |
| `quartz-4b-v8-nvfp4` | `NVFP4` |            — |                        — |            — |   **387.0 ms** _(3,796 tok)_ |      **9,808.8 tok/s** |  **`~8.4 GB`** | **100% Exact** |

---

## 2. Track #2 — ImageJevBench Box Progression & Zero-Drift Verification (`300` Images, RTX 5090)

| Configuration (`quartz-4b-v8-int8` @ `560` tok)           | **BoxIntel ↑** | **Acc@0.5 ↑** | **Acc@0.75 ↑** | **Cal ↑** | **Cap ↑** |     `coco/single` |        `coco/ref` |    `coco/small` |       `doc/doc` |         `ui/ui` |         **p50 / p95 (ms)** | S1 Text Drift  |
| --------------------------------------------------------- | -------------: | ------------: | -------------: | --------: | --------: | ----------------: | ----------------: | --------------: | --------------: | --------------: | -------------------------: | :------------: |
| Pure-S1 (`0` gen toks)                                    |          46.53 |         49.0% |          24.3% |     83.20 |     64.86 |      76.2 (90.0%) |              48.8 |            24.0 |            32.1 |            38.4 |           **144 / 160 ms** |   `0.000000`   |
| S1→S2 + Zoom + `{"box_2d": [` Prefill (Report 16)         |          62.84 |         72.3% |          49.0% |     71.33 |     67.08 |     78.66 (91.3%) |     65.86 (77.1%) |     40.88 (46%) |     51.23 (56%) | **66.84 (78%)** |           726.7 / 777.7 ms |   `0.000000`   |
| **+ FP16 TC Prefill + `box_specialist` LoRA (`35.4 MB`)** |      **66.52** |     **74.7%** |      **55.3%** | **72.84** | **69.68** | **83.17 (95.0%)** | **73.64 (81.4%)** | **43.70 (50%)** | **56.49 (58%)** |     62.76 (74%) | **599.9–635.6 / 643.5 ms** | **`0.000000`** |

- **Zero-drift verification ([verify_v10_sidecars_and_prefill.py](../python/scripts/verify_v10_sidecars_and_prefill.py)):** With `--lora box_specialist=... --lora hard_reason=...` loaded simultaneously, `s1_max_prob_diff = 0.0` across 12 hard JevBench items, and System-2 base chat (`lora_adapter: None`) matched bit-for-bit both before and after hot-swapping to a LoRA sidecar and back. The exact same `35.41 MB` FP16 `.lora.safetensors` sidecar also attached cleanly to `quartz-4b-v8-nvfp4.safetensors` (`+81 ms` over `3,796` prefill + `64` decode tokens).

---

## 3. Track #3 — Data-Quality Findings & Next-Wave High-ROI Roadmap

Two sharp, empirical data-quality discoveries emerged directly from our A/B benchmarks:

1. **Why `ui/ui` dipped (`66.84 → 62.76`) while every other box group surged (`+2.8` to `+7.8 pts`):**
   - In `v10_box_clean`, `v8_ui_waveui` accounts for `16,681` rows (`75%` of UI training) vs only `1,121` rows from `v8_ui_screenspot`. `WaveUI` web-DOM annotations frequently wrap invisible CSS padding/containers around icons and buttons, whereas visual UI benchmarks (`ScreenSpot` / `OSWorld` / `ImageJevBench ui/ui`) expect tight pixel-aligned widget bounds.
   - **Next-Wave Vision Data Fix:** Re-weight UI toward tight visual grounding (`ScreenSpot-Pro`, `OSWorld-G`, `OmniAct`, `UGround`), add **hard-negative mining** (re-sampling boxes where `box_specialist` scores `0.15 < IoU < 0.50`), add `DocVQA`/`InfoVQA` OCR-anchored regions + `LVIS-small`, and add multi-object `detect_all` JSON (`[{"box_2d": [...], "label": "..."}]`).
2. **Why `hard_reason` v1 helped `long_policy` (+5.3%) & speed (`2.55×`) but hurt `temporal_numeric` & `ambiguous`:**
   - Training on off-policy synthetic 3-line thought templates (`val_ce = 0.065`) collapsed Gemma 4's natural self-verifying `<|think|>` chains and taught it to skip `TOOL: calc(...)` calls.
   - **Next-Wave Text Data Fix (On-Policy RLVR / Rejection Sampling — STaR):** Use our now-fast `quartz` binary (`9,809 tok/s` prefill + `B=8` batching) to generate `N = 4` **on-policy** `<|think|>` + `TOOL:` rollouts from frozen `quartz-4b-v8` itself on diverse, Python-verified problems (including realistic natural-prose SEC/EDGAR/SLA long contracts, calendar/timezone/tax problems, and multi-hop/tradeoff problems), and train `hard_reason` v2 **strictly on oracle-verified on-policy trajectories** (preserving Gemma 4's native thought style and `TOOL:` usage while reinforcing only winning reasoning chains!).

---

## 4. Verification Summary

- **CPU-only `cargo check --manifest-path rust/Cargo.toml`**: `0` errors, `0` warnings.
- **CUDA Release Unit Tests (`cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib`)**: **`17/17` PASSED** (including new `test_causal_gqa_flash_prefill_fp16tc_parity`, `test_cuda_lora_sidecar_parity`, and `test_lora_safetensors_roundtrip_and_key_norm`).
- **Python Test Suite (`pytest python/tests -q`)**: **`26/26` PASSED**.
- **Shipped LoRA Sidecar Artifact:** [box_specialist.lora.safetensors](../artifacts/loras/box_specialist.lora.safetensors) (`35.41 MB`, 240 FP16 tensors).
