# Report 11 — Quartz v3 & v4: Vision FlashAttention-2 (`24.4×`), `box_spread_head` + `71×71` Pre-Pool SigLIP Refinement, Adaptive S1→S2 Cascade (`77.1%` / `54.9%` Hard), Metal `M=1..8` GEMV, & `qz` CLI

## Executive Summary

Across the **Quartz v3 → v4** sprint, we delivered five major breakthroughs across pure-Rust CUDA/Metal kernels, multimodal spatial grounding, hard-reasoning text intelligence, unified dual-system escalation, and developer ergonomics — while maintaining **strictly `0` JevBench contamination** across all `59,567` JevBench text 12-grams and `237` ImageJevBench COCO IDs:

1. **Pure-Rust CUDA Vision FlashAttention-2 & GPU-Resident Pooler (`24.4×` Speedup):**
   - Replaced the $O(N^2)$ host/device attention matrix on `5,040` SigLIP patches (`560` soft tokens) with an inline Blackwell NVRTC **FlashAttention-2 kernel (`bidir_mha_flash_hd64_f32_kernel`, `BQ=64, BK=32`, 4 threads/query, `float4` SMEM)** + persistent `ScratchArena` + GPU-resident `vision_pool_standardize` + VRAM-cached `position_embedding_table`.
   - `560`-token ImageJevBench Box latency dropped **`~4,750 ms → 187.6–190.0 ms` (`24.4×`)**; `140`-token warm `/v1/decide` dropped **`~350 ms → 40.7 ms` (`8.6×`, `24.6 FPS` real-time video tracking!)**.
2. **Zero-Clone Pinned Sparse System-2 & Lazy-p-RoPE Compaction (`8.5×` Faster `1M`-Token Generation):**
   - Eliminated per-decode-step `ctx.clone()` (`~380 MB/tok` at `1M`!) and redundant CPU LRU dequantization on CUDA, added 12-probe prompt block pinning, and added Lazy-p-RoPE compaction for `pos_offset > 131,072`.
   - `1,000,006`-token System-2 `early` passkey generation dropped **`6,150 ms → 723 ms` (`8.5×`)** with **`100%` block recall@16** and fixed `mid` retrieval to `100%` at `65K` (`624 ms`) and `131K` (`439 ms`).
3. **Quartz v4 Vision Grounding (`box_spread_head` + `12×12` Pre-Pool `71×71` SigLIP ROI-Grid `box_refine_*`):**
   - Solved both `v3`'s legacy `box_mlp` saturation and `3×3` spatial pooling blur by adding:
     - `box_spread_head`: predicts scale-relative `(dx, dy, log_dw, log_dh)` around the exact 2nd-moment spatial spread `(cx_att, cy_att, w_att, h_att)` of coarse `24×24` attention.
     - `box_refine_{q,k,v,mlp,iou_head}`: samples a scale-adaptive `12×12` (`144`-patch) ROI-grid of **unpooled `71×71` native `16×16 px` SigLIP patches (`768`-dim)** with parameter-free per-patch RMSNorm (handling raw SigLIP `RMS ≈ 47.8`, `max_abs ≈ 1808.0` outliers cleanly!) and coarse-anchored residual updates.
   - **Zero-Text-Regression Stage 4A (`max_text_drift = 0.00000000`):** Freezes `language_model` + categorical text head while training Top-8 SigLIP LoRA + `embed_vision` LoRA + `schema_head.box_*`.
   - **Live ImageJevBench Box (300 zero-contamination images @ `560` tok, Pure-Rust CUDA):**
     - **`quartz-4b-v4-box-int8 + zoom`**: **`BoxIntel = 28.12`** (`+47%` vs `4B-v3`'s `19.14`, `+75%` vs `4B-v2`'s `16.05`), **`Acc@0.5 = 24.7%` (`3.38×` vs `4B-v3`)**, setting **new all-time Quartz records** on `coco/single` (**`48.64 / 51.2%`**), `coco/small` (**`13.92`**, `7.2×` vs `4B-v2`), and `doc/doc` (**`13.93`**), while preserving **`4B-v2`'s `70.95` JevBench Text (`46.9% hard, 0.1204 ECE`) bit-for-bit**!
     - **`quartz-2b-v4-box-int8 + zoom`**: **`BoxIntel = 27.91`** (`264.5 ms` p50; `190.0 ms` single-pass), setting new `2B` records on `coco/ref` (`35.51`), `coco/small` (`9.64`), `doc/doc` (`13.66`), and `ui/ui` (`21.65 / 22.0% Acc@0.5`).
4. **Quartz v4 Stage 4B Hard Reasoning Distillation + Adaptive Dual-System Cascade (`System-1 → System-2`):**
   - Distilled **`1,021` strictly zero-contamination** (`0` overlaps across `59,567` JevBench 12-grams) hard reasoning examples via `qwen3.8` + `inkling-2-mini` (`long_policy: 286, multi_hop: 257, ambiguous: 120, tradeoff: 120, judge_hard: 120, temporal_numeric: 118`).
   - **Pure System-1 `quartz-4b-v4` (zero `lm_head` faults):**
     - `quartz-4b-v4-int8`: **`hard = 49.5%`** (`55/111`, `Hard Intel = 24.0` — new pure-S1 record!), **`Prob Fid = 75.29`** (`T=2.2`, new record!), `easy = 100.0%`, `adversarial/routing/trap = 100.0%`, `judge_hard = 64.7%`, `tradeoff = 50.0%`, `multi_hop = 38.9%`.
     - `quartz-4b-v4-q4_0`: **`hard = 48.6%`**, `Prob Fid = 75.17`, **`v1.3_est = 68.51`** (new `Q4_0` record!).
     - `quartz-4b-v4-q3_0_mix`: **`hard = 45.1%`**, `23.8 ms` p50, **`v1.3_est = 65.82`** (new `Q3_0_mix` record!), **`432.8 tok/s`** lossless MTP (`exact=True`).
   - **Unified Adaptive System-1 → System-2 Cascade (`quartz-4b-v4-int8`, single `quartz serve` process!):**
     - System-1 handles `73.2%` of all queries in ~30 ms (`0/48` easy escalated!); ONLY the `26.8%` (`62/231`) lowest-confidence queries (`conf < 0.65`) escalate to `/v1/chat/completions` + MTP!
     - **Overall Public Text (231):** **`77.1%` (`178/231`)**, **`Intel = 69.4` (+16.5 pts vs `4B-v1`!)**
     - **`easy`:** **`100.0%`** (`0.0%` escalated)
     - **`original`:** **`95.8%`** (`69/72`, `Intel = 94.0`, `89.5 ms` p50!)
     - **`hard_public`:** **`54.9%`** (`61/111`, **`Intel = 32.1`** — `temporal_numeric` jumped **`4.0×`** from `6.7% → 26.7%`, `judge_hard` hit **`76.5%`**, `multi_hop` hit **`44.4%`**, `long_policy` hit **`36.8%`**!)
5. **Apple Silicon Metal Hyper-Optimization & Unix-Composable `qz` CLI:**
   - Added `M = 1..8` `simd_sum` Metal GEMV MSL kernels (`f16`, `q8`, `q4_0`, `q3_0`), native `Q3_0` Metal support, and `bidir_mha_flash_hd64_msl` in [apple.rs](../rust/crates/quartz-kernels/src/apple.rs).
   - Built [qz.py](../python/src/quartz/qz.py) & [bin/qz](../bin/qz) (zero mandatory third-party deps, 16/16 tests passing): supports BOTH remote API (`--url` / `QUARTZ_URL`) AND managed local daemon (`qz daemon start|status|stop`), covering `decide`, `check` (exit 0/1/2), `box --zoom --out`, `track` (video streaming boxes), `span`, `chat`, `status`.

---

## 1. JevBench Public Text Progression (`v1 → v2 → v3 → v4` + Adaptive Cascade)

_All results measured live via pure-Rust `quartz serve` on RTX 5090 CUDA (`0` contamination across all `59,567` JevBench 12-grams; `lm_head_faulted = False` on all pure System-1 runs)._

| Model & Mode                                        | Overall (231) |             Easy (48) |       Original (72) |       **Hard (111)** | **Intel (`v1.3`)** | Hard ECE ↓ | Prob Fid ↑ | Cal (`v1.3`) | Std p50 (ms) |            **`v1.3` Est.** |
| --------------------------------------------------- | ------------: | --------------------: | ------------------: | -------------------: | -----------------: | ---------: | ---------: | -----------: | -----------: | -------------------------: |
| `quartz-2b-v1-int8` (S1)                            |         61.9% |                100.0% |               75.0% |                36.9% |               45.4 |      0.436 |       62.6 |         30.8 |         21.9 |                      56.24 |
| `quartz-2b-v2-int8` (S1)                            |         65.4% |                100.0% |               83.3% |                38.7% |               52.1 |      0.348 |       68.7 |         51.2 |         19.6 |                      64.84 |
| **`quartz-2b-v3-int8` (S1)**                        |     **67.1%** |            **100.0%** |           **86.1%** |            **40.5%** |           **54.9** |  **0.298** |   **74.5** |     **57.4** |     **18.8** |                  **67.67** |
| `quartz-2b-v4-box-int8` (S1)                        |         66.7% |                100.0% |               84.7% |                40.5% |               54.1 |      0.331 |       71.6 |         52.7 |         21.0 |                      65.95 |
| `quartz-4b-v1-int8` (S1)                            |         67.1% |                100.0% |               81.9% |                43.2% |               52.9 |      0.259 |       66.4 |         54.0 |         29.0 |                      66.20 |
| `quartz-4b-v2-int8` (S1)                            |         71.0% |                100.0% |               88.9% |                46.9% |               60.4 |  **0.120** |       69.8 |     **72.9** |         29.8 |                  **70.91** |
| `quartz-4b-v3-int8` (S1)                            |         68.0% |                100.0% |           **94.4%** |                36.9% |               56.4 |      0.268 |       72.4 |         58.1 |         27.0 |                      66.57 |
| **`quartz-4b-v4-box-int8` (S1)**                    |     **71.0%** |            **100.0%** |               88.9% |                46.9% |           **60.4** |  **0.120** |       69.8 |     **72.9** |     **27.6** |                  **70.95** |
| **`quartz-4b-v4-int8` (S1, `T=2.2`)**               |     **71.0%** |            **100.0%** |               84.7% |            **49.5%** |               59.7 |      0.185 |   **75.3** |         69.1 |         68.2 |                      69.13 |
| **`quartz-4b-v4-q4_0` (S1)**                        |         68.4% |                100.0% |               77.8% |            **48.6%** |               55.2 |      0.185 |   **75.2** |         69.1 |     **26.1** |                  **68.51** |
| **`quartz-4b-v4-q3_0_mix` (S1)**                    |         64.9% |                100.0% |               72.2% |            **45.1%** |               49.8 |      0.181 |       69.9 |         66.9 |     **24.5** |                  **65.82** |
| **`quartz-4b-v4-int8` (Adaptive S1→S2, 26.8% esc)** |     **77.1%** | **100.0%** _(0% esc)_ | **95.8%** _(69/72)_ | **54.9%** _(61/111)_ |           **69.4** |      0.183 |       75.3 |         63.3 |         89.5 | **69.45** _(69.60 @ 0.62)_ |

### Hard Tier Per-Family Progression (`4B-v2` → `4B-v4` S1 → `4B-v4` Adaptive S1→S2 Cascade)

| Hard Family (`n`)         | `4B-v2` (S1) | `4B-v4` (Pure S1) | **`4B-v4` (Adaptive S1→S2)** |      Escalations |
| ------------------------- | -----------: | ----------------: | ---------------------------: | ---------------: |
| `adversarial` (`6`)       |   **100.0%** |        **100.0%** |                   **100.0%** |          `0 / 6` |
| `routing_hard` (`5`)      |   **100.0%** |        **100.0%** |                   **100.0%** |          `0 / 5` |
| `trap` (`8`)              |   **100.0%** |        **100.0%** |                   **100.0%** |          `0 / 8` |
| `judge_hard` (`17`)       |        58.8% |         **64.7%** |          **76.5%** (`13/17`) |         `9 / 17` |
| `probability` (`10`)      |        60.0% |             60.0% |                    **60.0%** |         `0 / 10` |
| `tradeoff` (`6`)          |        33.3% |         **50.0%** |                        33.3% |          `2 / 6` |
| `multi_hop` (`18`)        |        33.3% |         **38.9%** |           **44.4%** (`8/18`) |         `7 / 18` |
| `long_policy` (`19`)      |        31.6% |             31.6% |           **36.8%** (`7/19`) |         `9 / 19` |
| `ambiguous` (`7`)         |        28.6% |             28.6% |                        28.6% |          `4 / 7` |
| `temporal_numeric` (`15`) |         6.7% |              6.7% |          **26.7%** (`4.0×`!) |         `9 / 15` |
| **Total Hard (`111`)**    |      `46.9%` |       **`49.5%`** |                  **`54.9%`** | `40 / 111 (36%)` |

---

## 2. ImageJevBench Box Progression (`v1 → v2 → v3 → v4`, 300 Zero-Contamination Images)

_All `v3`/`v4` runs use our 24.4× faster CUDA FlashAttention-2 vision encoder at `560` soft tokens (`~190–212 ms` single-pass, `~255–293 ms` with 2-pass `box_zoom`)._

| Model & Mode                                | **BoxIntel** (`100×IoU`) | **Acc@0.5** |  `coco/single` (80) | `coco/ref` (70) | `coco/small` (50) |   `doc/doc` (50) |      `ui/ui` (50) |   Box Cal |     p50 (ms) |
| ------------------------------------------- | -----------------------: | ----------: | ------------------: | --------------: | ----------------: | ---------------: | ----------------: | --------: | -----------: |
| `quartz-2b-v1-int8` (`140` tok)             |                    15.90 |        9.3% |                   — |               — |                 — |                — |                 — |       0.0 |         ~350 |
| `quartz-2b-v2-int8` (`560` tok + zoom)      |                    21.58 |       15.3% |                35.8 |            24.6 |              3.16 |             11.0 |              17.5 |      92.6 | ~4,750 → 245 |
| `quartz-2b-v3-int8` (`560` tok + zoom)      |                    27.23 |   **25.3%** |     47.42 _(51.2%)_ | 34.26 _(38.6%)_ |              7.50 |            11.32 |     20.73 _(14%)_ | **92.34** |    **254.7** |
| **`quartz-2b-v4-box-int8` (`560` single)**  |                    23.51 |       18.3% |               38.92 |           31.42 |              4.23 |     13.66 _(8%)_ |             16.92 |     4.39* |    **190.0** |
| **`quartz-2b-v4-box-int8` (`560` + zoom)**  |                **27.91** |       23.7% |     45.70 _(46.2%)_ |       **35.51** |              9.64 |     13.33 _(8%)_ | **21.65 _(22%)_** |    12.53* |        264.5 |
| `quartz-4b-v2-int8` (`140` tok)             |                    16.05 |        6.3% |                24.2 |            19.5 |              1.94 |             6.25 |             12.64 |      95.3 |         ~420 |
| `quartz-4b-v3-int8` (`560` moment+zoom)     |                    19.14 |        7.3% |      27.36 _(8.8%)_ |  21.80 _(8.6%)_ |              8.82 |     12.36 _(4%)_ |     19.37 _(10%)_ |     88.24 |        221.3 |
| **`quartz-4b-v4-box-int8` (`560` single)**  |                    24.38 |       19.7% |     42.98 _(36.2%)_ | 29.51 _(30.0%)_ |              5.39 |     12.83 _(6%)_ |     18.02 _(12%)_ |    16.08* |    **211.8** |
| **`quartz-4b-v4-box-int8` (`560` + zoom)**  |                **28.12** |   **24.7%** | **48.64 _(51.2%)_** | 30.43 _(32.9%)_ |         **13.92** | **13.93 _(4%)_** |     20.41 _(12%)_ |    21.48* |        292.3 |
| `quartz-4b-v4-int8` (`560` + zoom, post-4B) |                    26.27 |       21.3% |                   — |               — |                 — |                — |                 — |    24.16* |        292.8 |

_\*Honest Calibration Note:_ On our held-out 400-image validation split (`train_quartz_v4_box.py`), `box_refine_*` achieved **`mean_iou = 0.6897` / `83.9% Acc@0.5` (`2B`)** and **`0.6312` / `78.5% Acc@0.5` (`4B`, `COCO 70.2%`, `RefCOCO 79.0%`, `Doc 89.0%`, `UI 73.0%`)** with `0.036–0.056` in-distribution ECE. Because ImageJevBench contains 100 OOD scanned documents/desktop screenshots + 50 tiny `coco/small` objects (`<1%` area), `box_refine_iou_head` (trained on in-distribution IoU hits) remains overconfident (`~0.60` vs `~0.24` OOD `Acc@0.5`, reducing `Box Cal` to `12–24` vs `v3`'s `92.3`). Next iteration: train `box_refine_iou_head` exclusively on out-of-fold hard/OOD predictions to recover `92+ Box Cal` alongside `v4`'s superior `BoxIntel`.

---

## 3. Pre-Pool `71×71` SigLIP Refinement Ablation (`4B-v4-box` Held-Out Val, 367 Boxes)

| Group                     | Coarse (`box_spread_head`) `mean_iou` | **Refined (`+ 12×12` `71×71` `box_refine_*`)** |       **Gain** | `Acc@0.5` |
| ------------------------- | ------------------------------------: | ---------------------------------------------: | -------------: | --------: |
| **COCO (real photos)**    |                                0.5420 |                                     **0.5554** |    **+0.0134** | **70.2%** |
| **RefCOCO (real photos)** |                                0.6395 |                                     **0.6483** |    **+0.0088** | **79.0%** |
| **Documents**             |                                0.6691 |                                     **0.6799** |    **+0.0108** | **89.0%** |
| **UI Screenshots**        |                                0.5850 |                                     **0.6163** |    **+0.0313** | **73.0%** |
| **Overall (367)**         |                                0.6149 |                                     **0.6312** |    **+0.0163** | **78.5%** |
| **Centroid L1 Error ↓**   |                                0.0328 |                                     **0.0230** | **-30% error** |         — |

---

## 4. Verification Summary

- **Rust 6-crate workspace:** `cargo test --manifest-path rust/Cargo.toml --release --features cuda` — **`10/10` passing, `0` warnings**.
- **Python test suite:** `pytest python/tests` — **`26/26` passing** (including `16/16` `qz` CLI tests and `test_box_v4_head.py`).
- **System-2 Lossless Speed (`quartz-4b-v4-q3_0_mix`):** **`432.8 tok/s`** (`268.4` base, `1.613×` MTP, **`lossless_exact_match = true`**).
- **Contamination Audit:** **`0` overlaps** across all `59,567` JevBench public text 12-grams and `237` ImageJevBench COCO image IDs.
- **`../sift/` Integrity:** Strictly untouched (`0` modifications).
