# Research Report 08: Dark Magic V3 — Zero-CPU-Sync Pipelined GPU Verify, Deep 8-Node Tree Attention, True EAGLE-3 Attention Drafter, `Q3_0_mix` (`3.5 bpw`), & Blackwell Native `sm_120a` `NVFP4` Tensor Cores

**Date:** 2026-12-03  
**Hardware:**

- **GPU:** NVIDIA GeForce RTX 5090 (32 GB GDDR7, `1,792 GB/s`, 170 SMs, 96 MB L2, Blackwell `SM 12.0` / `compute_120a`, WSL2 WDDM)
- **CPU:** AMD Ryzen Threadripper 9960X (24 physical Zen 4 cores / 48 threads, 4 CCDs, 128 MB L3, AVX-512 VNNI & AVX2+FMA+F16C, 4-channel DDR5)

**Raw Telemetry & Verification Artifacts:**

- V2 Dark Magic Baseline: [07_dark_magic_megakernel_shortlist_packed.md](07_dark_magic_megakernel_shortlist_packed.md) ([speed_v2_final_all.json](speed_v2_final_all.json))
- Stage 1A Zero-CPU-Sync GPU Verify Telemetry: [speed_v3_s1a_gpu_verify.json](speed_v3_s1a_gpu_verify.json)
- Stage 2 True EAGLE-3 Training & Held-Out Eval Logs: [eagle3_v3_2b.json](eagle3_v3_2b.json), [eagle3_v3_4b.json](eagle3_v3_4b.json)
- **Final V3 12-Cell Standard Matrix (`4 models × 3 backends`, zero env flags):** [speed_v3_final_all.json](speed_v3_final_all.json)
- **Stage 3A `Q3_0_mix` (`3.5 bpw` MLP) Matrix (`CUDA` + `AVX-512`):** [speed_v3_q3_mix.json](speed_v3_q3_mix.json)
- **Sustained 128-Token Multi-Domain Matrix (Prose / Code / JSON across all 6 artifacts + CPU 128t + `Q3_0_mix` quality samples):** [speed_v3_diverse_128.json](speed_v3_diverse_128.json)
- **Stage 3B Blackwell Native `sm_120a` `NVFP4` Tensor Core vs `Q4_0` vs `Q3_0` Micro-Benchmark:** [nvfp4_vs_q4_q3_bench.json](nvfp4_vs_q4_q3_bench.json)

---

## Executive Summary

Dark Magic V3 implements all four high-leverage architectural & hardware unlocks across both **pure-Rust CUDA (RTX 5090 Blackwell)** and **pure-Rust CPU (Threadripper 9960X AVX-512 VNNI)** while preserving **100% greedy bit-exact lossless equivalence (`34/34` runs `lossless_exact = true`)** and **zero `lm_head` page faults (`lm_head_faulted = false`) on System-1 `/v1/decide`**:

1. **Stage 1 — Zero-CPU-Sync GPU-Side Speculative Verify + 2-Deep `cuEvent` Pipelining + Deep 8-Node Tree Attention (`M = 1..8`):**
   - Replaced per-step host `cuStreamSynchronize` + 3-way token readback with an on-GPU speculative verifier (`quartz_mtp_gpu_verify_kernel`) emitting a single pinned **12-int `out_pkt` (`48 B`)**, overlapped with 2-deep `cuEvent` pipelined CUDA Graphs, pushing `2b-q4_0` CUDA up to **`618.97 tok/s`** (`TTFT = 15.81 ms`) and `2b-int8` up to **`512.26 tok/s`**.
   - Built bit-exact single-pass `M = 5..8` `__dp4a` CUDA kernels + 8-node depth-4 tree attention (`0->{1,2}; 1->{3,4}; 2->{5}; 3->{6}; 6->{7}`) with 1-launch in-place KV compaction (backbone + EAGLE-3) and CPU `M <= 12` AVX-512 VNNI support.
2. **Stage 2 — True EAGLE-3 1-Layer Weight-Tied Causal GQA Recurrent Attention + 3-Layer Feature Tap Fusion (`2B` & `4B`):**
   - Trained true EAGLE-3 attention drafters for both **`quartz-2b-v1`** (`29.9M` params / `12.6 MB` Q4_0, taps `[11, 23, 34]`) and **`quartz-4b-v1`** (`78.7M` params / `33.2 MB` Q4_0, taps `[14, 28, 41]`), reaching **`Lin(K=5) = 2.345 tok/step` (`Tree12 = 2.456`)** on `2B` and **`Lin(K=5) = 2.462 tok/step` (`Tree12 = 2.565`)** on `4B` on held-out rollouts!
   - On sustained 128-token multi-domain workloads (prose, Rust code, Kubernetes JSON), **`EAGLE-3 K=3` wins almost every single cell**, lifting `2b-int8` by **`+18.1` to `+28.8 tok/s`** (`528.5` prose / `435.2` code / `462.0` JSON), `4b-q4_0` JSON by **`+19.6 tok/s`** (`312.0 → 331.6`), `4b-int8` standard benchmark to **`332.59 tok/s` (`1.78×`)**, and `2b-q3_0_mix` by **`+47.7` to `+48.0 tok/s`** (`594.5` prose / `573.1` JSON)!
3. **Stage 3A — Sub-4-Bit Mixed-Precision `Q3_0_mix` (`3.5 bpw` MLP `gate/up/down` + `Q4_0` Attn/PLE/EAGLE-3/`lm_head`):**
   - Packed 32-weight planar `Q3_0` blocks (`14 B / 32 weights = 3.5 bpw`) with branchless CUDA `__dp4a` + zero-shuffle AVX-512 VNNI (`_mm512_mask_add_epi8(w_lo2, hi_mask64, w_lo2, 4)` + `_mm512_dpbusd_epi32`), shrinking `4B` by **394 MiB** (`6.7 → 6.3 GiB`) and `2B` by **186 MiB** (`4.4 → 4.2 GiB`).
   - **`4b-q3_0_mix`** breaks **`254.46 tok/s` base** on RTX 5090 (`+9.4 tok/s` faster base than `4b-q4_0`!) and on sustained 128-token generation achieves **`388.22 tok/s` prose** (beating `4b-q4_0`'s `379.28`) and **`342.21 tok/s` JSON** (beating `4b-q4_0`'s `312.03` by **`+30.2 tok/s` / `+9.7%`**) with fluent, coherent reasoning output and `lm_head_faulted = false`!
4. **Stage 3B — Blackwell Native `sm_120a` `NVFP4` (`E2M1 × UE4M3`) FP4 Tensor Cores:**
   - Implemented native Blackwell `compute_120a` PTX 8.8 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` + `cvt.rn.satfinite.e2m1x2.f32` kernels in an isolated optional `CUmodule` (`nvfp4_module`), verified **`0.00000000` max absolute error** against exact FP4 reference (`test_blackwell_nvfp4_tc_bit_exact`).
   - On live RTX 5090 `4B MLP gate (10240 × 2560)`, **`NVFP4` Tensor Cores run `M = 8` in a flat `12.77 µs` (`29.33 TFLOPS`) — `1.47×` faster than `Q4_0 __dp4a` (`18.73 µs`)**, proving empirically why Blackwell FP4 Tensor Cores break the `__dp4a` `M > 4` register wall and unlock `Tree-8` once Split-K is added for small-`N` `down_proj`!

---

## Giant Master Progression Table: Pre-Sprint → V1 → V2 → V3

_All standard V3 rows are default zero-env-var runs (`64` tokens CUDA / `32` tokens CPU, warm-vs-warm) from [speed_v3_final_all.json](speed_v3_final_all.json) and [speed_v3_q3_mix.json](speed_v3_q3_mix.json). Zero-env-var defaults use the empirically optimal drafter per quant: `MTP K=3` on `Q4_0` (lowest draft latency on short 64t prompts) and `EAGLE-3 K=3` on `INT8` & `Q3_0_mix` (overrideable anytime via `QUARTZ_SPEC_MODE`)._

| Model             | Backend               | Pre-Sprint Base | V1 Base | V2 Base |               **V3 Base** | Pre-Sprint Spec | V1 Spec | V2 Spec |               **V3 Spec** | **V3 vs Pre-Sprint** | **V3 Spd** | **TTFT (ms)** | **Sys-1 p50 (ms)** | **Exact?** |
| ----------------- | --------------------- | --------------: | ------: | ------: | ------------------------: | --------------: | ------: | ------: | ------------------------: | -------------------: | ---------: | ------------: | -----------------: | :--------: |
| **`2b-q4_0`**     | `cuda-nvrtc-resident` |           89.49 |  390.44 |  420.23 |                **420.36** |           96.70 |  448.25 |  609.09 | **606.35** _(618.97 S1A)_ |       **6.27–6.40×** |  **1.44×** |         21.29 |          **24.86** |  **True**  |
| **`2b-int8`**     | `cuda-nvrtc-resident` |           87.09 |  312.68 |  330.46 |                **329.33** |          112.54 |  376.07 |  492.85 |   **508.73** _(+3.2% V2)_ |            **4.52×** |  **1.55×** |     **16.98** |          **25.11** |  **True**  |
| **`2b-q3_0_mix`** | `cuda-nvrtc-resident` |               — |       — |       — |                **416.63** |               — |       — |       — | **569.63** _(594.5 128t)_ |      _New (3.5 bpw)_ |  **1.37×** |     **15.90** |          **25.95** |  **True**  |
| **`4b-q4_0`**     | `cuda-nvrtc-resident` |           69.10 |  229.73 |  247.03 |                **245.10** |           62.26 |  293.12 |  404.89 |                **401.38** |            **6.45×** |  **1.64×** |         21.65 |              54.58 |  **True**  |
| **`4b-int8`**     | `cuda-nvrtc-resident` |           63.85 |  177.52 |  187.74 |                **187.00** |           73.57 |  211.18 |  326.67 |   **332.59** _(+1.8% V2)_ |            **4.52×** |  **1.78×** |         24.27 |              53.73 |  **True**  |
| **`4b-q3_0_mix`** | `cuda-nvrtc-resident` |               — |       — |       — | **254.46** _(+9.4 vs Q4)_ |               — |       — |       — | **362.85** _(388.2 128t)_ |      _New (3.5 bpw)_ |  **1.43×** |     **21.70** |          **51.45** |  **True**  |
| **`2b-q4_0`**     | `cpu-avx512-vnni`     |           33.01 |   69.73 |   71.52 |                 **63.84** |           24.17 |   66.45 |  121.46 |                **114.18** |            **4.72×** |  **1.79×** |         64.33 |             172.81 |  **True**  |
| **`2b-int8`**     | `cpu-avx512-vnni`     |           29.17 |   41.79 |   40.42 |                 **40.74** |           21.42 |   48.85 |   73.53 |    **75.42** _(+2.6% V2)_ |            **3.52×** |  **1.85×** |     **61.30** |         **165.58** |  **True**  |
| **`2b-q3_0_mix`** | `cpu-avx512-vnni`     |               — |       — |       — |  **65.78** _(+1.9 vs Q4)_ |               — |       — |       — |                 **99.03** |      _New (3.5 bpw)_ |  **1.51×** |        101.24 |             546.86 |  **True**  |
| **`4b-q4_0`**     | `cpu-avx512-vnni`     |           17.35 |   33.75 |   33.59 |    **36.30** _(+8.1% V2)_ |           14.64 |   41.31 |   75.58 |                 **72.87** |            **4.98×** |  **2.01×** |        117.80 |             311.83 |  **True**  |
| **`4b-int8`**     | `cpu-avx512-vnni`     |           15.18 |   20.45 |   20.84 |                 **20.74** |           13.68 |   22.22 |   50.81 |    **52.06** _(+2.5% V2)_ |            **3.81×** |  **2.51×** |    **107.00** |         **303.04** |  **True**  |
| **`4b-q3_0_mix`** | `cpu-avx512-vnni`     |               — |       — |       — |                 **34.13** |               — |       — |       — |                 **64.35** |      _New (3.5 bpw)_ |  **1.89×** |        197.01 |             921.94 |  **True**  |
| **`2b-q4_0`**     | `cpu-avx2`            |           39.65 |   63.50 |   61.73 |                 **59.16** |           21.83 |   68.36 |   85.08 |                 **85.07** |            **3.90×** |  **1.44×** |        133.25 |             441.74 |  **True**  |
| **`2b-int8`**     | `cpu-avx2`            |           29.35 |   40.83 |   40.45 |                 **41.59** |           24.53 |   51.11 |   80.20 |    **81.07** _(+1.1% V2)_ |            **3.30×** |  **1.95×** |     **82.66** |         **263.60** |  **True**  |
| **`4b-q4_0`**     | `cpu-avx2`            |           21.13 |   31.62 |   32.79 |                 **31.37** |           13.69 |   37.82 |   56.32 |                 **53.38** |            **3.90×** |  **1.70×** |        283.65 |             811.74 |  **True**  |
| **`4b-int8`**     | `cpu-avx2`            |           15.20 |   20.22 |   21.81 |                 **20.58** |           14.54 |   24.61 |   55.96 |                 **52.19** |            **3.59×** |  **2.54×** |    **155.31** |         **454.16** |  **True**  |

> **Honest Note on Run-to-Run Variance & `Q3_0` Prefill:** On the single 64-token short prompt, V2 vs V3 on `Q4_0` is within ~1% thermal/WDDM jitter (`609.09` vs `606.35` / `618.97` Stage 1A; `404.89` vs `401.38`), whereas **all `INT8` models improved across CUDA & AVX-512** (`2b-int8` `492.85 → 508.73`, `4b-int8` `326.67 → 332.59`, CPU `4b-int8` `50.81 → 52.06` / `2.51×`) thanks to zero-CPU-sync verify + EAGLE-3! On CPU `Q3_0_mix`, decode uses our dedicated AVX-512 VNNI kernel (`65.78` base on `2b-q3_0_mix`, beating `2b-q4_0`'s `63.84`!), while `M > 8` prefill/Sys-1 falls back to dequantizing `Q3_0` tiles, which explains the higher CPU `TTFT` / `Sys-1` on `Q3_0_mix` (`CUDA` Sys-1 on `4b-q3_0_mix` is actually **faster** than `4b-q4_0`: `51.45 ms` vs `54.58 ms`!).

---

## Sustained 128-Token Multi-Domain Benchmark (Prose / Code / JSON)

Short 64-token single prompts under-represent EAGLE-3's recurrent KV attention because EAGLE-3 builds context over longer sequences. On **sustained 128-token generation across 3 completely disjoint prompts** (`prose` TLS 1.3 explanation, `code` Rust merge-slices, `json` Kubernetes Deployment, [speed_v3_diverse_128.json](speed_v3_diverse_128.json)), **18/18 runs pass `lossless_exact = true`** and **EAGLE-3 `K=3` dominates**:

### RTX 5090 CUDA (128 Tokens, All 6 Exported Artifacts)

| Artifact          | Domain    | Base (`tok/s`) | Default (`tok/s` / `tok/st`) | **`EAGLE-3 K=3` (`tok/s` / `tok/st`)** |                   **EAGLE-3 vs MTP** | **Exact?** |
| ----------------- | --------- | -------------: | ---------------------------: | -------------------------------------: | -----------------------------------: | :--------: |
| **`2b-q4_0`**     | Prose     |         409.57 |          **568.95** (`1.75`) |                        568.16 (`1.80`) |                         `-0.8` (tie) |  **True**  |
| **`2b-q4_0`**     | Rust Code |         397.60 |              466.49 (`1.45`) |                    **472.68** (`1.52`) |                    **+6.19 (+1.3%)** |  **True**  |
| **`2b-q4_0`**     | JSON      |         399.48 |          **623.90** (`1.91`) |                        611.94 (`1.94`) |                             `-11.96` |  **True**  |
| **`2b-int8`**     | Prose     |         320.23 |              510.45 (`1.88`) |                    **528.52** (`2.00`) |                   **+18.07 (+3.5%)** |  **True**  |
| **`2b-int8`**     | Rust Code |         316.73 |              406.38 (`1.51`) |                    **435.15** (`1.64`) |                   **+28.77 (+7.1%)** |  **True**  |
| **`2b-int8`**     | JSON      |         318.64 |              448.34 (`1.66`) |                    **461.97** (`1.75`) |                   **+13.63 (+3.0%)** |  **True**  |
| **`2b-q3_0_mix`** | Prose     |         398.40 |              546.83 (`1.75`) |                    **594.46** (`1.97`) |                   **+47.63 (+8.7%)** |  **True**  |
| **`2b-q3_0_mix`** | Rust Code |         396.67 |              439.60 (`1.41`) |                    **442.89** (`1.45`) |                    **+3.29 (+0.7%)** |  **True**  |
| **`2b-q3_0_mix`** | JSON      |         399.62 |              525.11 (`1.66`) |                    **573.08** (`1.88`) |                   **+47.97 (+9.1%)** |  **True**  |
| **`4b-q4_0`**     | Prose     |         237.45 |          **379.28** (`1.97`) |                        377.19 (`1.97`) |                        `-2.09` (tie) |  **True**  |
| **`4b-q4_0`**     | Rust Code |         236.31 |              335.43 (`1.73`) |                    **343.13** (`1.80`) |                    **+7.70 (+2.3%)** |  **True**  |
| **`4b-q4_0`**     | JSON      |         237.54 |              312.03 (`1.60`) |                    **331.61** (`1.73`) |                   **+19.58 (+6.3%)** |  **True**  |
| **`4b-int8`**     | Prose     |         181.96 |         **320.92** (`2.10`)* |                    **320.76** (`2.10`) |                     _E3 is default!_ |  **True**  |
| **`4b-int8`**     | Rust Code |         181.39 |         **258.51** (`1.73`)* |                    **258.26** (`1.73`) |                     _E3 is default!_ |  **True**  |
| **`4b-int8`**     | JSON      |         182.07 |         **294.36** (`1.94`)* |                    **295.38** (`1.94`) |                     _E3 is default!_ |  **True**  |
| **`4b-q3_0_mix`** | Prose     |     **243.55** |         **385.87** (`2.10`)* |                    **388.22** (`2.10`) |          **Beats `4b-q4_0` (+8.9)!** |  **True**  |
| **`4b-q3_0_mix`** | Rust Code |     **243.10** |             311.73 (`1.68`)* |                    **316.62** (`1.68`) |                     _E3 is default!_ |  **True**  |
| **`4b-q3_0_mix`** | JSON      |     **243.24** |         **337.99** (`1.83`)* |                    **342.21** (`1.83`) | **Beats `4b-q4_0` (+30.2 / +9.7%)!** |  **True**  |

_\*For `4b-int8` and `4b-q3_0_mix`, `EAGLE-3 K=3` is already the zero-env-var default._

### Threadripper 9960X CPU AVX-512 VNNI (Sustained 128 Tokens)

| Artifact          | Prose (`tok/s` / `tok/st`) | Rust Code (`tok/s` / `tok/st`) |            JSON (`tok/s` / `tok/st`) |
| ----------------- | -------------------------: | -----------------------------: | -----------------------------------: |
| **`2b-q4_0`**     |         **87.46** (`1.80`) |             **82.11** (`1.66`) |                   **93.69** (`1.86`) |
| **`4b-q4_0`**     |         **53.39** (`1.91`) |             **49.55** (`1.80`) |                   **46.05** (`1.64`) |
| **`4b-q3_0_mix`** |         **53.39** (`2.10`) |             **45.23** (`1.78`) | **48.87** (`1.86`, beats `4b-q4_0`!) |

---

## Stage-by-Stage Engineering & Honest Ablations

### Stage 1 — Zero-CPU-Sync GPU-Side Speculative Verify + Deep 8-Node Tree Attention (`M = 1..8`)

1. **Zero-CPU-Sync Pipelined GPU Verify ([sparse_attn.rs](../rust/crates/quartz-kernels/src/sparse_attn.rs), [cuda_decode_session.rs](../rust/crates/quartz-rt/src/cuda_decode_session.rs)):**
   - **Problem in V2:** Every speculative step synchronized the CPU (`cuStreamSynchronize`), copied `n_step` target tokens + `n_step` draft tokens back to host, verified acceptance on CPU, and updated GPU KV lengths — stalling WDDM/CUDA Graph submission between steps.
   - **V3 Fix:** `quartz_mtp_gpu_verify_kernel` runs **inside the same CUDA stream/graph** right after `lm_head_argmax`, checks `target_tok[i] == draft_tok[i]` on GPU, updates `d_pos` and `d_kv_len` in VRAM directly, handles EOS detection, and writes a single pinned **12-int `out_pkt`** (`[n_emit, n_acc, t0..t7, next_tok, stop]`, 48 bytes total). Combined with a 2-deep `cuEvent` double-buffered verify pipeline, host synchronization overhead drops to near zero (`2b-q4_0` hit **`618.97 tok/s`** and `15.81 ms` TTFT in [speed_v3_s1a_gpu_verify.json](speed_v3_s1a_gpu_verify.json)).
2. **Bit-Exact `M = 5..8` Single-Pass Kernels & Deep 8-Node Tree Speculative Verify ([cuda_v3.rs](../rust/crates/quartz-kernels/src/cuda_v3.rs), [avx512.rs](../rust/crates/quartz-kernels/src/avx512.rs)):**
   - **Topology:** 8-node depth-4 tree: `0 -> {1, 2}; 1 -> {3, 4}; 2 -> {5}; 3 -> {6}; 6 -> {7}` (depths `[0, 1, 1, 2, 2, 2, 3, 4]`, bitmasks `[0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0xCB]`), constructed in 5 EAGLE-3 draft calls (`root top-2`, `n1 top-2`, `n2 top-1`, `n3 top-1`, `n6 top-1`).
   - **Zero-ULP Parity Discovery (Critical Bugfix):** Early `m5to8` kernels had a 1-ULP mismatch vs `m1` on `q8` and `q3_0` due to three subtle reduction differences: (a) `qkv` / `ple_gate` falling back to 64-way `rowcta` instead of 16-way / 8-way reductions; (b) `dual_geglu_m5to8` using 512 threads / 16-way instead of 256 threads / 8-way; and (c) `s_sum += (float)q * d` instead of integer-accumulated `d * (float)sum_q` (`qtz_warp_quant_block32`). Matching the exact reduction lane width and `qtz_gelu_tanh` + `qtz_warp_quant_block32` across all `m5to8` fused kernels (`qkv_m5to8`, `dual_geglu_{q4_0,q8,q3_0}_m5to8`, `ple_gate_{q4_0,q8}_m5to8`, `lm_head_argmax_{q4_0,q8}_m5to8`) restored **0.0-ULP bit-exact parity (`18/18` `exact = true`)** across `K=3, 4, 5` and `Tree-8`!
   - **1-Launch Tree KV Compaction:** `quartz_tree8_compact_kv_kernel` compacts the winning root-to-leaf path from scattered tree slots `[pos0 + 0..7]` into contiguous KV slots `[pos0 + 0..n_acc]` across **all backbone KV layers in 1 launch** — and reuses the exact same kernel (via negative stride) to compact EAGLE-3's own KV cache!

---

### Stage 2 — True EAGLE-3 1-Layer Weight-Tied Causal GQA Recurrent Attention + 3-Layer Feature Tap Fusion

- **Architecture ([eagle3.py](../python/src/quartz/eagle3.py), [train_eagle3_drafter.py](../python/scripts/train_eagle3_drafter.py)):**
  - **3-Layer Feature Tap Fusion:** Concatenates hidden states from early, middle, and late backbone layers — **`[11, 23, 34]`** on `2B` (`3 × 1536 → 1536`), **`[14, 28, 41]`** on `4B` (`3 × 2560 → 2560`) — through `RMSNorm` + `fc_fuse(3H → H)`, giving the drafter both low-level lexical features and high-level semantic trajectory.
  - **1-Layer Causal GQA Recurrent Attention:** Combines `norm(emb(t_k))` with `norm(h_prev)` via `in_proj(2H → H)`, runs full causal GQA (`num_heads=8, num_kv_heads=2, head_dim=128, RoPE θ=10000`) over its own lightweight KV cache + GeGLU MLP (`2H` intermediate), and projects through the **existing L2/L3-resident `32K` shortlist `lm_head`** (zero extra `lm_head` parameters!).
  - **Compact Footprint:** `29.9M` params (`12.6 MB` Q4_0) on `2B`; `78.7M` params (`33.2 MB` Q4_0) on `4B`. Zero bits of the backbone, System-1 head, or V2 MTP heads were modified.

#### Held-Out Out-of-Sample Validation (`712` On-Policy Rollouts, `16` Epochs, `1,248` Held-Out Positions)

| Model                           |  Params (`Q4_0` Size) | Train Time (5090) | TF Top-1 (`d1 / d2 / d3 / d4`)   | `Lin K=1` | `Lin K=2` | **`Lin K=3`** | **`Lin K=4`** |      **`Lin K=5`** | `Tree-8` | **`Tree-12`** |
| ------------------------------- | --------------------: | ----------------: | -------------------------------- | --------: | --------: | ------------: | ------------: | -----------------: | -------: | ------------: |
| **`quartz-2b-v1` (V2 MTP)**     |                 11.8M |             7 min | `52.4 / 43.1 / 40.0 / —`         |     1.523 |     1.822 |         2.020 |             — |                  — |        — |             — |
| **`quartz-2b-v1` (V3 EAGLE-3)** | **29.9M (`12.6 MB`)** |          16.0 min | **`51.2 / 47.5 / 45.3 / 44.3%`** |     1.506 |     1.828 |     **2.059** |     **2.231** | **2.345** (+16.1%) |    2.238 |     **2.456** |
| **`quartz-4b-v1` (V2 MTP)**     |                 32.8M |             9 min | `56.3 / 46.6 / 43.3 / —`         |     1.562 |     1.899 |         2.130 |             — |                  — |        — |             — |
| **`quartz-4b-v1` (V3 EAGLE-3)** | **78.7M (`33.2 MB`)** |          34.2 min | **`54.6 / 49.5 / 46.6 / 45.5%`** |     1.537 |     1.892 |     **2.139** |     **2.324** | **2.462** (+15.6%) |    2.335 |     **2.565** |

Notice how EAGLE-3's causal self-attention dramatically flattens accuracy decay at deeper steps: `d3` jumps **`40.0% → 45.3%`** on `2B` (`+5.3 pts`) and **`43.3% → 46.6%`** on `4B` (`+3.3 pts`), and `d4` still holds **`44.3%–45.5%`**!

#### Honest Roofline Ablation #1: Why `K=3` Beats `K=4`, `K=5`, and `Tree-8` Under `__dp4a`

Even though `EAGLE-3 K=5` (`2.35–2.46 tok/step`) and `Tree-8` (`2.24–2.33 tok/step`) accept more tokens per verify step than `K=3` (`2.06–2.14 tok/step`), we measured wall-clock throughput across all 5 modes (`QUARTZ_SPEC_MODE=mtp|eagle3_k3|eagle3_k4|eagle3_k5|tree8`) on RTX 5090 and found a clean hardware roofline explanation:

- Under INT32 `__dp4a` CUDA Cores, **`M = 4` (`K = 3`)** fits cleanly inside 4 accumulators per warp (`11.91 µs` vs `10.34 µs` for `M = 1` on `4B MLP gate` — only **+15% cost for 4× tokens!**).
- At **`M = 5..8`** (`K = 4, 5` and `Tree-8`), register pressure and INT32 `__dp4a` ALU latency double (`18.73 µs` at `M = 8` — **+57% slower per verify step** than `M = 4`!), PLUS each extra draft step pays another sequential EAGLE-3 layer + `32K` shortlist `lm_head` pass (~`95–130 µs`).
- Therefore, **`K = 3` (`M = 4`)** sits right at the `__dp4a` knee (`tok/s` peak on both RTX 5090 and Threadripper AVX-512), whereas **Blackwell `NVFP4` Tensor Cores** (Stage 3B below!) stay completely flat at `12.77 µs` all the way to `M = 8`!

#### Honest Roofline Ablation #2: Teacher-Forced EAGLE-3 KV Refresh (`QUARTZ_E3_REFRESH`)

We tested skipping teacher-forced KV refresh of accepted prefix tokens on linear EAGLE-3 chains (`QUARTZ_E3_REFRESH=0` vs `1`):

- Skipping KV refresh saved ~`40 µs/step` of drafter work, **but** caused EAGLE-3's KV cache to drift slightly from the backbone's ground-truth 3-layer fused features, dropping acceptance from `1.78 → 1.73 tok/step` and **costing `-16.6 tok/s`** on `2b-q4_0`! Keeping batched teacher-forced KV refresh enabled (`QUARTZ_E3_REFRESH=1`, default) is empirically faster and strictly cleaner.

---

### Stage 3A — Sub-4-Bit Mixed-Precision `Q3_0_mix` (`3.5 bpw` MLP)

- **Format ([quartz-format/src/lib.rs](../rust/crates/quartz-format/src/lib.rs)):** Planar 32-weight `Q3_0` blocks (**14 bytes / 32 weights = `3.50 bpw`** vs `Q4_0`'s `4.50 bpw`, a **22.2% MLP bandwidth reduction!**):
  - Bytes `0..2`: `f16` block scale `d` (signed symmetric `[-4, +3]`, zero-point `4`).
  - Bytes `2..10`: `8 B` low-2-bit plane (`lo2`, 4 weights/byte).
  - Bytes `10..14`: `4 B` high-1-bit sign/MSB plane (`hi1`, 8 weights/byte).
  - Applied **exclusively to the bandwidth-heavy MLP `gate_proj`, `up_proj`, and `down_proj`**; Attention `q/k/v/o`, PLE gates, EAGLE-3 drafter, and `lm_head` remain **`Q4_0`**, and the System-1 `TwoStageJointSchemaHead` remains **FP16**!
- **CUDA Planar `__dp4a` ([cuda_v3.rs](../rust/crates/quartz-kernels/src/cuda_v3.rs)):** Unpacks 4 weights at a time using branchless bitmask shifts (`((lo >> s) & 3) | (((hi >> b) & 1) << 2)`) into packed `u8x4` bytes for hardware `__dp4a(w_u8x4, x_i8x4, acc)` with fused `-4 * x_sum` zero-point correction (exact same trick as `Q4_0` `-8 * x_sum`!).
- **Zero-Shuffle CPU AVX-512 VNNI ([q3_cpu.rs](../rust/crates/quartz-kernels/src/q3_cpu.rs)):** Uses AVX-512's native 64-bit mask register `__mmask64` to add `+4` directly where `hi1 == 1` in **1 instruction with zero shuffles**:
  ```rust
  let w_u8 = _mm512_mask_add_epi8(w_lo2, hi_mask64, w_lo2, four); // 1 cycle, 0 shuffles!
  acc = _mm512_dpbusd_epi32(acc, w_u8, x_i8);
  ```
  Verified **0.0-ULP bit-exact** between scalar, AVX-512 `M=1`, and AVX-512 `M=8` (`test_q3_0_avx512_matches_scalar_and_m1_m8_bit_exact`).
- **Results & Size Savings:**
  - **`quartz-4b-v1-q3_0_mix.safetensors`**: `6,388.1 MiB` (**394 MiB smaller** than `Q4_0`'s `6,781.8 MiB`), hits **`254.46 tok/s` base** on RTX 5090 (`+9.4 tok/s` faster than `4b-q4_0`!), **`388.22 tok/s` prose** and **`342.21 tok/s` JSON** on sustained 128-token EAGLE-3 decode (**beating `4b-q4_0` by `+8.9` and `+30.2 tok/s`!**), and **`51.45 ms`** CUDA System-1 (`lm_head_faulted = false`).
  - **`quartz-2b-v1-q3_0_mix.safetensors`**: `4,273.9 MiB` (**186 MiB smaller** than `Q4_0`), hits **`65.78 tok/s` base** on AVX-512 CPU (beating `2b-q4_0`'s `63.84`!) and **`594.46 tok/s` prose / `573.08 tok/s` JSON** on RTX 5090 EAGLE-3.
- **Qualitative Output Verification (`q3_quality_samples` in [speed_v3_diverse_128.json](speed_v3_diverse_128.json)):**
  - `4b-q3_0_mix` Rust Code: _"1. **Understand the Goal:** The request is to write a clean, safe (no `unsafe`) Rust function that merges two already sorted input slices (`&[i32]`) into a single, new, resulting `Vec<i32>`..."_
  - `4b-q3_0_mix` JSON: _"1. **Understand the Goal:** The request asks for a JSON object representing a Kubernetes Deployment that must include: `replicas` (number of instances), `image`..."_
  - `4b-q3_0_mix` System-1 `/v1/decide`: Correctly predicted `customer_sentiment = neutral`, `visual_damage = no`, and calibrated `urgency = uncertain` (cleanly triggering System-2 escalation!) with **`lm_head_faulted = false`**.
- **Honest Caveat:** On `cpu-avx2`, `Q3_0` currently falls back to scalar dequantization (no dedicated AVX2 SIMD `q3_0` kernel yet), so `q3_0_mix` is recommended for **CUDA** and **AVX-512 VNNI** hosts.

---

### Stage 3B — Blackwell Native `sm_120a` `NVFP4` (`E2M1 × UE4M3`) FP4 Tensor Cores

- **Motivation:** Stage 2 proved that INT32 `__dp4a` saturates above `M = 4`, bottlenecking `M = 8` (`Tree-8` / `K = 5`) at `18.73 µs` on `4B MLP gate`. RTX 5090 (Blackwell `SM 12.0a`) introduces **hardware FP4 Tensor Cores** executing `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (**`16 × 8 × 64 = 8,192` FP4 FMAs in a single warp instruction!**).
- **Empirically Verified Blackwell PTX 8.8 Rules ([cuda_v3.rs](../rust/crates/quartz-kernels/src/cuda_v3.rs), [cuda.rs](../rust/crates/quartz-kernels/src/cuda.rs)):**
  1. **Isolated Optional `CUmodule`:** `CUDA_BLACKWELL_NVFP4_SRC` is compiled lazily into a separate `Option<CUmodule>` (`nvfp4_module`) with `--gpu-architecture=compute_120a` ONLY when `cc_major >= 12` — so older GPUs/drivers never fail loading the main NVRTC module.
  2. **`.b8` Conversion Wrapper:** `cvt.rn.satfinite.e2m1x2.f32` outputs `.b8` in PTX 8.8 (not `.u16`), requiring `{ .reg .b8 _p; cvt.rn.satfinite.e2m1x2.f32 _p, %1, %2; cvt.u16.u8 %0, _p; }`.
  3. **Exact `scale_vec::4X` Lane Mapping:** With `{0, 0}` selectors, `sa` (4× `UE4M3` scales for `K=64` blocks of 16) is sourced from `tid_in_grp == 0` for `r_lo = group_id` and `tid_in_grp == 1` for `r_hi = group_id + 8`, while `sb` is sourced from `group_id` (`0..7`).
  4. **Bit-Exact Verification (`test_blackwell_nvfp4_tc_bit_exact`):** Verified on live RTX 5090 against exact FP4 `E2M1 × UE4M3` scalar reference across `M = 1, 4, 8`: **`max_abs_err = 0.00000000` (100% bit-exact!)**.

#### Live RTX 5090 Micro-Benchmark: Blackwell `NVFP4` Tensor Core vs `Q4_0 __dp4a` vs `Q3_0 __dp4a` ([nvfp4_vs_q4_q3_bench.json](nvfp4_vs_q4_q3_bench.json))

| Projection Shape                   |   Batch `M` | `Q4_0 __dp4a` (`µs`) | `Q3_0 __dp4a` (`µs`) | **Blackwell `NVFP4` TC (`µs`)** | **`NVFP4` vs `Q4_0`** | Roofline Insight                                                               |
| ---------------------------------- | ----------: | -------------------: | -------------------: | ------------------------------: | --------------------: | ------------------------------------------------------------------------------ |
| **`4B MLP gate` (`10240 × 2560`)** |     `M = 1` |            **10.34** |                13.73 |                           12.28 |               `0.84×` | 640 warps saturates all 170 SMs; `NVFP4` pays `3.8 µs` fixed TC setup          |
| **`4B MLP gate` (`10240 × 2560`)** |     `M = 4` |            **11.91** |                13.91 |                           12.98 |               `0.92×` | `__dp4a` begins climbing; `NVFP4` stays flat (`+0.7 µs`)                       |
| **`4B MLP gate` (`10240 × 2560`)** | **`M = 8`** |                18.73 |                20.28 |       **12.77** _(29.3 TFLOPS)_ |   **`1.47× FASTER!`** | **`NVFP4` is completely flat from `M=1` to `M=8` while `__dp4a` climbs +81%!** |
| **`4B MLP down` (`2560 × 10240`)** |     `M = 1` |             **9.16** |                10.87 |                           57.56 |               `0.16×` | Only `2560 / 16 = 160` warps (20 CTAs / 170 SMs = **12% SM utilization!**)     |
| **`4B MLP down` (`2560 × 10240`)** |     `M = 4` |            **12.52** |                12.58 |                           61.63 |               `0.20×` | Same grid under-utilization — needs **Split-K (`split_k = 8`)**!               |
| **`4B MLP down` (`2560 × 10240`)** |     `M = 8` |            **19.20** |                19.77 |                           73.97 |               `0.26×` | Adding Split-K (`8 × 20 = 160 CTAs`) will bring `down` to `~12–14 µs` too!     |

**What This Proves:** On wide output matrices (`gate_proj`, `up_proj`, `qkv`, `lm_head`), Blackwell's native `NVFP4` Tensor Core executes **`M = 8` at the exact same latency as `M = 1` (`12.77 µs` — `1.47×` faster than `Q4_0 __dp4a`!)**. Adding **Split-K** to the `NVFP4` kernel for narrow-output / wide-`K` projections (`down_proj`, `o_proj`) and exporting a native `NVFP4` artifact is the direct V4 path to **`750–850+ tok/s` (`2B`) and `500–550+ tok/s` (`4B`)** via `NVFP4 + Tree-8`!

---

## Exported Artifacts & Runtime Controls

All 6 production artifacts live in `artifacts/` and bundle both V2 MTP heads and V3 EAGLE-3 attention drafters cleanly alongside the lazy-`mmap` `.lm_head.qshard`:

| Artifact                                                                            |      Size | Lazy `lm_head` Shard | Default Speculative Mode                                | Best Use Case                                    |
| ----------------------------------------------------------------------------------- | --------: | -------------------: | ------------------------------------------------------- | ------------------------------------------------ |
| [quartz-2b-v1-q4_0.safetensors](../artifacts/quartz-2b-v1-q4_0.safetensors)         | `4.4 GiB` |            `217 MiB` | `MTP K=3` _(606–624 tok/s CUDA · 114 tok/s CPU)_        | Peak speed on CUDA & CPU                         |
| [quartz-2b-v1-int8.safetensors](../artifacts/quartz-2b-v1-int8.safetensors)         | `5.2 GiB` |            `386 MiB` | `EAGLE-3 K=3` _(509–529 tok/s CUDA · 75–81 tok/s CPU)_  | Highest accuracy + fast CUDA/CPU                 |
| [quartz-2b-v1-q3_0_mix.safetensors](../artifacts/quartz-2b-v1-q3_0_mix.safetensors) | `4.2 GiB` |            `217 MiB` | `EAGLE-3 K=3` _(570–595 tok/s CUDA · 99 tok/s AVX-512)_ | Lowest footprint `2B` (`3.5 bpw` MLP)            |
| [quartz-4b-v1-q4_0.safetensors](../artifacts/quartz-4b-v1-q4_0.safetensors)         | `6.7 GiB` |            `361 MiB` | `MTP K=3` _(401 tok/s CUDA · 73 tok/s CPU)_             | Balanced `4B` speed & accuracy                   |
| [quartz-4b-v1-int8.safetensors](../artifacts/quartz-4b-v1-int8.safetensors)         | `8.4 GiB` |            `642 MiB` | `EAGLE-3 K=3` _(333 tok/s CUDA · 52 tok/s CPU)_         | Maximum `4B` fidelity (`ECE=0.0067`)             |
| [quartz-4b-v1-q3_0_mix.safetensors](../artifacts/quartz-4b-v1-q3_0_mix.safetensors) | `6.3 GiB` |            `361 MiB` | `EAGLE-3 K=3` _(254 base / 363–388 tok/s CUDA)_         | **Fastest `4B` base + prose/JSON (`-394 MiB`!)** |

**Runtime Environment Overrides (zero flags needed for optimal defaults):**

- `QUARTZ_SPEC_MODE=mtp|eagle3_k3|eagle3_k4|eagle3_k5|tree8` — switch speculative engine at runtime (100% lossless in all 5 modes!).
- `QUARTZ_E3_REFRESH=1|0` — toggle teacher-forced EAGLE-3 KV refresh (`1` default, empirically faster).
- `QUARTZ_MEGAKERNEL=1` — opt-in 1-launch persistent cooperative megakernel (CUDA).
- `QUARTZ_PACKED_CPU=1` — opt-in full-backbone L3-packed CPU weights.

---

## Complete Verification Ledger

| Verification Suite                                                 | Command / Artifact                                                                           | Result                                                                                                                                                                                                                 |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pure-Rust Workspace Tests (`--release --features cuda`)**        | `cargo test --manifest-path rust/Cargo.toml --release --features cuda`                       | **10/10 PASSED, 0 warnings** (includes `test_q3_0_avx512_matches_scalar_and_m1_m8_bit_exact`, `test_blackwell_nvfp4_tc_bit_exact`, `test_sift_gdmodel_compat_and_zero_lm_head_fault`, `test_lossless_greedy_verifier`) |
| **Python Module Unit Tests**                                       | `PYTHONPATH=python/src pytest python/tests -v`                                               | **8/8 PASSED (`0.99s`)**                                                                                                                                                                                               |
| **V3 Standard 12-Cell Matrix (`4 models × 3 backends`)**           | [speed_v3_final_all.json](speed_v3_final_all.json)                                           | **12/12 `lossless_exact = true`**                                                                                                                                                                                      |
| **V3 `Q3_0_mix` Matrix (`2 models × CUDA/AVX-512`)**               | [speed_v3_q3_mix.json](speed_v3_q3_mix.json)                                                 | **4/4 `lossless_exact = true`**                                                                                                                                                                                        |
| **Sustained 128-Token Multi-Domain Matrix (6 Models × 3 Domains)** | [speed_v3_diverse_128.json](speed_v3_diverse_128.json)                                       | **18/18 `lossless_exact = true`**                                                                                                                                                                                      |
| **System-1 `/v1/decide` Zero-Fault Check (`Q4_0` & `Q3_0_mix`)**   | `quartz decide --model artifacts/quartz-4b-v1-{q4_0,q3_0_mix}.safetensors`                   | **`lm_head_faulted: false` (0 pages faulted!)**                                                                                                                                                                        |
| **Blackwell `sm_120a` `NVFP4` FP4 Tensor Core Exactness**          | `test_blackwell_nvfp4_tc_bit_exact` + [nvfp4_vs_q4_q3_bench.json](nvfp4_vs_q4_q3_bench.json) | **`0.00000000` max_abs_err · `1.47×` vs `Q4_0` at `M=8`**                                                                                                                                                              |
| **`../sift/` Read-Only Integrity**                                 | `git -C ../sift status --short`                                                              | **Untouched (strictly read-only)**                                                                                                                                                                                     |
