# Research Report 07: Dark Magic V2 — Shortlist MTP, Blackwell `sm_120` L2 Streaming vs Cooperative Megakernel, CPU Hugepages + Zero-Logits `lm_head`, & EAGLE-3 Self-Distilled MTP

**Date:** 2026-12-03  
**Hardware:**

- **GPU:** NVIDIA GeForce RTX 5090 (32 GB GDDR7, `1,792 GB/s`, 170 SMs, 96 MB L2, Blackwell SM 12.0, WSL2 WDDM)
- **CPU:** AMD Ryzen Threadripper 9960X (24 physical Zen 4 cores / 48 threads, 4 CCDs, 128 MB L3, AVX-512 VNNI & AVX2+FMA+F16C, 4-channel DDR5)

**Raw Telemetry & Verification Artifacts:**

- Pre-Sprint Clean Baseline: [05_quartz_master_benchmark.md](05_quartz_master_benchmark.md)
- V1 Hyper-Optimization Baseline: [06_hyper_optimization_cuda_cpu.md](06_hyper_optimization_cuda_cpu.md) ([speed_final_all.json](speed_final_all.json))
- Stage C CUDA (`sm_120` + `ld.global.cs` Specialized CUDA Graph): [speed_v2_cuda_stage_c.json](speed_v2_cuda_stage_c.json)
- Stage C Opt-In 1-Launch Persistent Cooperative Megakernel Ablation: [speed_v2_mega_v1.json](speed_v2_mega_v1.json)
- Stage D CPU Ablation (Hugepages + Core Pinning + Padé GeLU + L3-Packed Shortlist + Zero-Logits `lm_head`): [speed_v2_cpu_stage_d.json](speed_v2_cpu_stage_d.json)
- Stage E Self-Distilled On-Policy MTP Logs: [mtp_v2_self_distill_2b.json](mtp_v2_self_distill_2b.json), [mtp_v2_self_distill_4b.json](mtp_v2_self_distill_4b.json)
- **Final V2 12-Cell Master Matrix (`4 models × 3 backends`, zero env flags):** [speed_v2_final_all.json](speed_v2_final_all.json)
- **Sustained 128-Token Multi-Domain (Prose / Code / JSON) Verification:** [speed_v2_diverse_and_128.json](speed_v2_diverse_and_128.json)

---

## Executive Summary

Building on V1 ([Report 06](06_hyper_optimization_cuda_cpu.md)), which had already hit **92–94% of RTX 5090 GDDR7 peak** on single-token decode, we attacked every remaining architectural, cache-hierarchy, OS/microarchitecture, and speculative-acceptance bottleneck across **both pure-Rust CUDA and pure-Rust CPU**:

- **RTX 5090 CUDA (`cuda-nvrtc-resident`, native `compute_120` + `ld.global.cs` + L2 Shortlist MTP $K=3$):**
  - **`quartz-2b-v1 Q4_0`**: `96.70` → `448.25` (V1) → **`609.09 tok/s`** (**+35.9% over V1, 6.30× over Pre-Sprint!** Base `420.23 tok/s`)
  - **`quartz-2b-v1 INT8`**: `112.54` → `376.07` (V1) → **`492.85 tok/s`** (**+31.1% over V1, 4.38× over Pre-Sprint!** Base `330.46 tok/s`)
  - **`quartz-4b-v1 Q4_0`**: `62.26` → `293.12` (V1) → **`404.89 tok/s`** (**+38.1% over V1, 6.50× over Pre-Sprint — 4B broke 400+ tok/s!** Base `247.03 tok/s`)
  - **`quartz-4b-v1 INT8`**: `73.57` → `211.18` (V1) → **`326.67 tok/s`** (**+54.7% over V1, 4.44× over Pre-Sprint!** Base `187.74 tok/s`, **`1.74×` lossless MTP!**)
- **Threadripper 9960X CPU (`24c` AVX-512 VNNI & AVX2, `MADV_HUGEPAGE` + Physical-Core Pinning + Zero-Logits `lm_head` + L3-Packed Shortlist MTP $K=3$):**
  - **`quartz-2b-v1 Q4_0`**: `24.17` → `66.45` (V1) → **`121.46 tok/s`** AVX-512 (**+82.8% over V1, 5.03× over Pre-Sprint — broke 120+ tok/s on pure CPU, peaking at `153.57 tok/s` on prose!**) / **`85.08 tok/s`** AVX2 (**+24.5% over V1**)
  - **`quartz-2b-v1 INT8`**: `21.42` → `48.85` (V1) → **`73.53 tok/s`** AVX-512 (**+50.5% over V1**) / **`80.20 tok/s`** AVX2 (**+56.9% over V1**)
  - **`quartz-4b-v1 Q4_0`**: `14.64` → `41.31` (V1) → **`75.58 tok/s`** AVX-512 (**+83.0% over V1, 5.16× over Pre-Sprint — 75+ tok/s on 4B pure CPU!**) / **`56.32 tok/s`** AVX2 (**+48.9% over V1**)
  - **`quartz-4b-v1 INT8`**: `13.68` → `22.22` (V1) → **`50.81 tok/s`** AVX-512 (**+128.7% over V1, `2.44×` MTP!**) / **`55.96 tok/s`** AVX2 (**+127.4% over V1, `2.57×` MTP!**)
- **100% Verification & Invariants:**
  - **12 / 12 `(model × backend)`** cells pass **`lossless_exact = true`** (zero env flags, default `K=3`, `V_short=32,768`).
  - **12 / 12** sustained multi-domain runs (prose, Python code, JSON triage at 128 tokens CUDA / 64 tokens CPU) pass **`Exact = True`**.
  - **`lm_head_faulted: false`** verified on System-1 `/v1/decide` (zero `lm_head` pages touched on System-1!).
  - **8/8 Rust workspace tests** (`0` compiler warnings) + **8/8 Python `pytest` tests** pass cleanly.

---

## Giant Master Table: Pre-Sprint → V1 → V2 Dark Magic (`4 Models × 3 Backends`)

_All V2 figures are default zero-env-var runs (`K=3`, `V_short=32,768`, 64 tokens CUDA / 32 tokens CPU) from [speed_v2_final_all.json](speed_v2_final_all.json) compared against V1 ([speed_final_all.json](speed_final_all.json)) and Pre-Sprint ([Report 05](05_quartz_master_benchmark.md))._

| Model         | Backend               | Pre-Sprint Base | V1 Base | **V2 Base** | Pre-Sprint MTP | V1 MTP | **V2 MTP** | **V2 vs V1 MTP** | **V2 vs Pre-Sprint** | **V2 MTP Spd** | **TTFT (ms)** | **Exact?** |
| ------------- | --------------------- | --------------: | ------: | ----------: | -------------: | -----: | ---------: | ---------------: | -------------------: | -------------: | ------------: | :--------: |
| **`2b-q4_0`** | `cuda-nvrtc-resident` |           89.49 |  390.44 |  **420.23** |          96.70 | 448.25 | **609.09** |       **+35.9%** |            **6.30×** |      **1.45×** |         17.36 |  **True**  |
| **`2b-int8`** | `cuda-nvrtc-resident` |           87.09 |  312.68 |  **330.46** |         112.54 | 376.07 | **492.85** |       **+31.1%** |            **4.38×** |      **1.49×** |         32.63 |  **True**  |
| **`4b-q4_0`** | `cuda-nvrtc-resident` |           69.10 |  229.73 |  **247.03** |          62.26 | 293.12 | **404.89** |       **+38.1%** |            **6.50×** |      **1.64×** |         20.50 |  **True**  |
| **`4b-int8`** | `cuda-nvrtc-resident` |           63.85 |  177.52 |  **187.74** |          73.57 | 211.18 | **326.67** |       **+54.7%** |            **4.44×** |      **1.74×** |         20.34 |  **True**  |
| **`2b-q4_0`** | `cpu-avx512-vnni`     |           33.01 |   69.73 |   **71.52** |          24.17 |  66.45 | **121.46** |       **+82.8%** |            **5.03×** |      **1.70×** |         62.63 |  **True**  |
| **`2b-int8`** | `cpu-avx512-vnni`     |           29.17 |   41.79 |   **40.42** |          21.42 |  48.85 |  **73.53** |       **+50.5%** |            **3.43×** |      **1.82×** |         61.43 |  **True**  |
| **`4b-q4_0`** | `cpu-avx512-vnni`     |           17.35 |   33.75 |   **33.59** |          14.64 |  41.31 |  **75.58** |       **+83.0%** |            **5.16×** |      **2.25×** |        114.08 |  **True**  |
| **`4b-int8`** | `cpu-avx512-vnni`     |           15.18 |   20.45 |   **20.84** |          13.68 |  22.22 |  **50.81** |      **+128.7%** |            **3.71×** |      **2.44×** |        109.19 |  **True**  |
| **`2b-q4_0`** | `cpu-avx2`            |           39.65 |   63.50 |   **61.73** |          21.83 |  68.36 |  **85.08** |       **+24.5%** |            **3.90×** |      **1.38×** |        129.43 |  **True**  |
| **`2b-int8`** | `cpu-avx2`            |           29.35 |   40.83 |   **40.45** |          24.53 |  51.11 |  **80.20** |       **+56.9%** |            **3.27×** |      **1.98×** |         84.16 |  **True**  |
| **`4b-q4_0`** | `cpu-avx2`            |           21.13 |   31.62 |   **32.79** |          13.69 |  37.82 |  **56.32** |       **+48.9%** |            **4.11×** |      **1.72×** |        262.18 |  **True**  |
| **`4b-int8`** | `cpu-avx2`            |           15.20 |   20.22 |   **21.81** |          14.54 |  24.61 |  **55.96** |      **+127.4%** |            **3.85×** |      **2.57×** |        156.69 |  **True**  |

---

## Stage-by-Stage Engineering & Ablation Analysis

### Stage B — L2/L3-Resident Frequency Shortlist MTP `lm_head` + Zero-Logits-Write `lm_head+argmax` + N-Gram Lookup (`CUDA + CPU`)

- **Problem:** Gemma 4's `262,144`-token vocabulary makes `lm_head` **216–641 MB**, so every MTP draft head was paying `~144 µs` on RTX 5090 (or `~4 ms` on CPU) just to argmax draft logits, forcing V1 to cap `K=1`.
- **Implementation:**
  - Built a lazy frequency-ranked `32,768`-token ASCII + special shortlist (`build_shortlist_ids` in [mtp.rs](../rust/crates/quartz-rt/src/mtp.rs), **8× smaller** -> `24 MB` Q4_0, 100% resident in RTX 5090's 96 MB L2 and Threadripper's 128 MB L3!) built lazily on first System-2 call so System-1 `/v1/decide` still faults **0** `lm_head` pages.
  - Added fused zero-logits-write `lm_head + warp-argmax` CUDA kernels (`sparse_attn.rs`), eliminating `4 × 262K × 4B = 4.2 MB` of DRAM logit traffic per verify step!
  - Added sub-microsecond trailing `{4,3,2}`-gram lookup (`lookup_ngram_draft` in [mtp.rs](../rust/crates/quartz-rt/src/mtp.rs)) on CPU, strictly verified by the full `262K` target verifier (**100% lossless**).
- **Measured Impact:** Pushed `2b-q4_0` CUDA MTP `448.25 → 481.88 tok/s` (+7.5%) and CPU AVX-512 MTP `66.45 → 75.35 tok/s` (+13.4%) even _before_ Blackwell `sm_120`, CPU dark magic, or Stage E retraining.

### Stage C — Native Blackwell `compute_120` + L2 Cache-Streaming `ld.global.cs` vs 1-Launch Cooperative Megakernel (Honest Ablation!)

- **What WON (Default Path — [speed_v2_cuda_stage_c.json](speed_v2_cuda_stage_c.json)):**
  - Auto-detected GPU compute capability via `cuDeviceGetAttribute` in [cuda.rs](../rust/crates/quartz-kernels/src/cuda.rs), compiling NVRTC directly for native **`compute_120`** on RTX 5090 (Blackwell ISA).
  - Applied PTX non-polluting cache-streaming loads **`ld.global.cs.v4.u32` / `ld.global.cs.v4.s32`** (`qtz_ld_cs_u4` / `qtz_ld_cs_i4` in [sparse_attn.rs](../rust/crates/quartz-kernels/src/sparse_attn.rs)) to one-shot streaming weights (`down_proj`, `o_proj`, `dual_geglu`, and full `262K` `lm_head`). This stops 1.5–4.8 GB of streaming backbone weights from evicting the hot `32K` shortlist `lm_head` and KV cache out of Blackwell's 96 MB L2!
  - **Result (pre-Stage E, `K=2`):** `2b-q4_0` jumped **`390.44 → 417.86 tok/s` base** (+7.0%) and **`448.25 → 516.17 tok/s` MTP** (+15.2%, breaking 500+ tok/s!); `4b-q4_0` jumped **`229.73 → 246.24` base / `300.99 tok/s` MTP** (breaking 300+ tok/s!).
- **What LOST (Opt-In `QUARTZ_MEGAKERNEL=1` Ablation — [speed_v2_mega_v1.json](speed_v2_mega_v1.json)):**
  - We implemented a complete 1-launch persistent cooperative megakernel ([cuda_megakernel.rs](../rust/crates/quartz-kernels/src/cuda_megakernel.rs)) via `cuLaunchCooperativeKernel` with adaptive 4/8/16-row GEMV, 256-CTA PLE gate, and release-acquire sense-reversing global L2 barriers, passing `4/4 Exact = True`.
  - **Head-to-Head Comparison (`K=2`, pre-Stage E, RTX 5090):**

| Model         | 1-Launch Cooperative Megakernel (Base / MTP) | **Specialized `sm_120` CUDA Graph + `ld.global.cs` (Base / MTP)** | Winner                      |
| ------------- | -------------------------------------------: | ----------------------------------------------------------------: | --------------------------- |
| **`2b-q4_0`** |                        356.24 / 420.43 tok/s |                                         **417.86 / 516.17 tok/s** | **Graph (+17.3% / +22.8%)** |
| **`2b-int8`** |                        294.43 / 376.61 tok/s |                                         **329.09 / 435.23 tok/s** | **Graph (+11.8% / +15.6%)** |
| **`4b-q4_0`** |                        226.42 / 286.58 tok/s |                                         **246.24 / 300.99 tok/s** | **Graph (+8.8% / +5.0%)**   |
| **`4b-int8`** |                        175.07 / 221.85 tok/s |                                         **186.89 / 227.36 tok/s** | **Graph (+6.8% / +2.5%)**   |

- **Why Specialized CUDA Graph Beats a Monolithic Megakernel on Blackwell:** On RTX 5090 (170 SMs), a monolithic megakernel carries high register pressure (128 regs/thread -> only **2 blocks/SM = 33% occupancy**) and pays **~420 software L2 atomic spin barriers** (~1.5–1.8 µs each), whereas specialized kernels inside a single `cuGraphLaunch` hit **6–8 blocks/SM (100% occupancy)** with hardware GigaThread dispatch (~1.2 µs) and zero cross-SM spin traffic. We kept the megakernel cleanly opt-in behind `QUARTZ_MEGAKERNEL=1` (lazy-compiled only when requested, saving ~4s startup compile time).

### Stage D — CPU Dark Magic (`MADV_HUGEPAGE`, Physical-Core Pinning, Padé GeLU, L3-Packed Shortlist, Zero-Logits `lm_head`, & `step_loops` Fix)

- **What WON (Default Path):**
  1. **Transparent 2 MB Hugepages (`madvise(..., MADV_HUGEPAGE)`):** Applied on `MappedModel` & lazy `MappedLmHeadShard` in [quartz-format/src/lib.rs](../rust/crates/quartz-format/src/lib.rs), slashing 4 KB dTLB shootdowns across 4.5–8.8 GB zero-copy `mmap` weights (+1.9% Base, +1.4% MTP, zero extra RSS).
  2. **Topology-Aware 1-to-1 Physical-Core Pinning (Workers + Caller Thread):** [pool.rs](../rust/crates/quartz-kernels/src/pool.rs) parses `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (`[0, 2, 4, ..., 46]` on Threadripper 9960X), pins workers `0..22` to physical cores `2, 4, ..., 46`, AND pins the caller thread (`tid = 0`) to physical core `0` — eliminating all SMT sibling port contention (+7.7% Base, +5.4% MTP!).
  3. **L3-Resident Compact Packed Shortlist (`288 B` split-nibble `PackedQ4_0` / pre-flipped `PackedQ8`):** [packed_cpu.rs](../rust/crates/quartz-kernels/src/packed_cpu.rs) converts all 16 `f16` scales in **1 `_mm512_cvtph_ps`**, uses zero-alloc `thread_local!` scratch, and packs **only the 24 MB `32K` shortlist** by default so it stays 100% resident in Threadripper's 128 MB L3!
  4. **Zero-Logits-Write Fused CPU `lm_head + top-2` (`gemm_q4_0_top2` / `gemm_q8_top2`):** Added in [avx512.rs](../rust/crates/quartz-kernels/src/avx512.rs) and [avx2.rs](../rust/crates/quartz-kernels/src/avx2.rs), eliminating `3.15–4.2 MB` of DRAM `logits_buf` writes/reads + second parallel pass on every verify step.
  5. **Padé `[7/6]` Rational GeLU (`fast_gelu_tanh_scalar`):** Replaces `libm tanh()` inside fused `dual_geglu` and PLE gates with a branchless rational approximation (< 1e-6 max error).
  6. **Lossless Equivalence & Speed Bugfix in `cpu_decode_session.rs`:** Fixed `step_loops = if high_effort || cur_ent > 0.55` → `if high_effort { 2 } else { 1 }` to match CUDA (`cuda_decode_session.rs`). Previously, a single high-entropy token could trigger Pass 2 of the Looped Core during `M=1` baseline while remaining `step_loops=1` inside an `M=4` MTP verify batch! Fixing this restored **12/12 `lossless_exact = true`** AND boosted CPU `2b-q4_0` Base `+7.4%` (`66.6 → 71.5 tok/s`)!
- **What LOST (Opt-In `QUARTZ_PACKED_CPU=1` Ablation):**
  - Packing the _entire_ 1.5–4.8 GB backbone into anonymous RAM doubled RSS and slightly trailed zero-copy `MADV_HUGEPAGE` `mmap` on `INT8` and `AVX2` (due to DRAM allocation footprint across 4 CCDs), whereas packing _only_ the hot 24 MB `32K` shortlist gave all the L3 speedup with zero RSS bloat. Full-backbone packing remains opt-in via `QUARTZ_PACKED_CPU=1`.

### Stage E — EAGLE-3-Style Self-Distilled On-Policy MTP Retraining (`2B` & `4B` on RTX 5090)

- **Root Cause Found:** Original Stage 3B trained on 82% off-policy dataset haystacks (`640 × 384 = 246K` tokens) and only 144 short rollouts including user prompt tokens, resulting in only **`28–29%`** Head-1 and **`18–23%`** Head-2/3 top-1 accuracy on real on-policy assistant chat (`E[tok/step] = 1.36` at `K=3` — only `0.36` accepted drafts/step!).
- **Implementation ([train_mtp_self_distill.py](../python/scripts/train_mtp_self_distill.py)):**
  - Generated **640 diverse on-policy greedy rollouts × 160 tokens (~100K pure assistant response tokens)** + **32 completely disjoint held-out validation rollouts** (zero overlap with `bench_speed_sprint.py`!) using the **exact Rust chat prompt template** (`<bos><|turn>user\n...<turn|>\n<|turn>model\n<|thought>\n<thought|>`).
  - Trained **ONLY `mtp.heads.{0..2}`** (touching **zero** bits of the backbone, System-1 head, global compressors, or looped core; V1 backed up to `quartz_modules.v1_backup.pt`) using **EAGLE-3 multi-step gradient flow** (`h_0 → head_0 → h_1 → head_1 → h_2 → head_2`) with `0.50 Top-64 KL + 0.50 Full-262K Top-1 CE + 0.25 SmoothL1(h_next, h_true_next)` for 20 epochs (`~7–9 min/model` on RTX 5090).
- **Held-Out Out-of-Sample Validation Jump (32 Disjoint Prompts, 5,056 Response Tokens):**

| Model              | Metric                                                   |         V1 MTP (Before) | **V2 Self-Distilled MTP (After)** |                       Gain |
| ------------------ | -------------------------------------------------------- | ----------------------: | --------------------------------: | -------------------------: |
| **`quartz-2b-v1`** | Teacher-Forced Top-1 (`head_1 / head_2 / head_3`)        | `29.5% / 19.4% / 18.5%` |       **`52.4% / 43.1% / 40.0%`** |   **+78% / +123% / +116%** |
| **`quartz-2b-v1`** | True Speculative Chain `E[tok/step]` (`K=1 / K=2 / K=3`) | `1.295 / 1.352 / 1.364` |       **`1.523 / 1.822 / 2.020`** | **+2.8× accepted drafts!** |
| **`quartz-4b-v1`** | Teacher-Forced Top-1 (`head_1 / head_2 / head_3`)        | `28.7% / 23.0% / 20.2%` |       **`56.3% / 46.6% / 43.3%`** |   **+97% / +103% / +114%** |
| **`quartz-4b-v1`** | True Speculative Chain `E[tok/step]` (`K=1 / K=2 / K=3`) | `1.286 / 1.351 / 1.363` |       **`1.562 / 1.899 / 2.130`** | **+3.1× accepted drafts!** |

- **Empirical `K` & Shortlist Sweep:** With acceptance tripled, **`K=3` + `V_short=32,768`** became the clear default winner across both CUDA (`609–618 tok/s` 2B Q4, `493–499 tok/s` 2B INT8, `405–409 tok/s` 4B Q4, `323–327 tok/s` 4B INT8) and CPU (`121 tok/s` 2B Q4, `76 tok/s` 4B Q4, `51–56 tok/s` 4B INT8).

---

## Sustained 128-Token Multi-Domain Verification (Prose / Code / JSON)

_From [speed_v2_diverse_and_128.json](speed_v2_diverse_and_128.json) (`128` completion tokens on RTX 5090 CUDA, `64` completion tokens on Threadripper 9960X AVX-512, default `K=3`, zero env vars):_

| Model         | Backend  | Domain                           | Base tok/s | **MTP tok/s** | **Speedup** | **Tok / Step** | **Exact?** |
| ------------- | -------- | -------------------------------- | ---------: | ------------: | ----------: | -------------: | :--------: |
| **`2b-q4_0`** | `cuda`   | Technical Prose (`128` tok)      |     400.31 |    **595.80** |   **1.49×** |           1.91 |  **True**  |
| **`2b-q4_0`** | `cuda`   | Python Code (`128` tok)          |     405.13 |    **523.02** |   **1.29×** |           1.64 |  **True**  |
| **`2b-q4_0`** | `cuda`   | JSON Incident Triage (`128` tok) |     383.88 |    **520.67** |   **1.36×** |           1.73 |  **True**  |
| **`2b-q4_0`** | `avx512` | Technical Prose (`64` tok)       |      67.40 |    **153.57** |   **2.28×** |       **2.91** |  **True**  |
| **`2b-q4_0`** | `avx512` | Python Code (`64` tok)           |      66.83 |     **89.78** |   **1.34×** |           1.68 |  **True**  |
| **`2b-q4_0`** | `avx512` | JSON Incident Triage (`64` tok)  |      67.01 |    **131.55** |   **1.96×** |       **2.46** |  **True**  |
| **`4b-q4_0`** | `cuda`   | Technical Prose (`128` tok)      |     237.94 |    **346.94** |   **1.46×** |           1.83 |  **True**  |
| **`4b-q4_0`** | `cuda`   | Python Code (`128` tok)          |     239.59 |    **328.90** |   **1.37×** |           1.71 |  **True**  |
| **`4b-q4_0`** | `cuda`   | JSON Incident Triage (`128` tok) |     228.60 |    **309.30** |   **1.35×** |           1.68 |  **True**  |
| **`4b-q4_0`** | `avx512` | Technical Prose (`64` tok)       |      33.40 |     **54.66** |   **1.64×** |           2.06 |  **True**  |
| **`4b-q4_0`** | `avx512` | Python Code (`64` tok)           |      33.85 |     **64.78** |   **1.91×** |       **2.29** |  **True**  |
| **`4b-q4_0`** | `avx512` | JSON Incident Triage (`64` tok)  |      34.75 |     **57.75** |   **1.66×** |           2.13 |  **True**  |

---

## Verification & Integrity Checklist

| Verification Check                                                      | Result                        |
| ----------------------------------------------------------------------- | ----------------------------- |
| Master 12-Cell `lossless_exact` (`4 models × {cuda, avx512, avx2}`)     | **12 / 12 PASS (`true`)**     |
| Multi-Domain Sustained 128-Token `lossless_exact` (Prose / Code / JSON) | **12 / 12 PASS (`true`)**     |
| System-1 `/v1/decide` Zero `lm_head` Page Faults (`lm_head_faulted`)    | **PASS (`false`)**            |
| `cargo test --manifest-path rust/Cargo.toml --release --features cuda`  | **8 / 8 PASS (`0` warnings)** |
| `pytest python/tests -v`                                                | **8 / 8 PASS**                |
| `../sift/` Untouched (Read-Only Constraint)                             | **Verified**                  |
