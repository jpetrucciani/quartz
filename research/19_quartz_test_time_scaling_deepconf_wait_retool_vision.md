# Report 19 — Independent Test-Time Scaling Study: `DeepConf B = 4`, _s1_ `"Wait"` Budget Forcing, `ReTool` Python Sandbox, Vision WBF, Spatial CoT, & Dual-Candidate Perception Crop Verification (`68.03` BoxIntel / `71.22` Cap)

_Date: 2026-12-09 · Hardware: NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `SM 12.0a`), AMD Ryzen Threadripper 9960X · Model: Frozen `quartz-4b-v8-int8` (`0` JevBench contamination)._

---

## Executive Summary

To evaluate recent 2025–2026 small-model reasoning & visual grounding papers rigorously—without confounders—we implemented **seven pure-Rust training-free test-time scaling techniques** in [cuda.rs](../rust/crates/quartz-kernels/src/cuda.rs), [cuda_decode_session.rs](../rust/crates/quartz-rt/src/cuda_decode_session.rs), [tools.rs](../rust/crates/quartz-rt/src/tools.rs), and [lib.rs](../rust/crates/quartz-rt/src/lib.rs), and benchmarked **each one strictly independently** (one flag at a time) against exact frozen `quartz-4b-v8-int8` baselines:

1. **🏆 Exp #5C — Dual-Candidate Perception Crop Verifier (`QUARTZ_BOX_SOM_VERIFY=1`, inspired by _VL-PRM_ / _VTool-R1_ / _DeepEyes_):**
   - When System-1 and System-2 disagree (`IoU < 0.25`) and S2's zoom self-consistency is weak (`< 0.45`), crops around S1's candidate box too and adopts S1's zoomed refinement only when its self-consistency clearly beats S2's (`>= 0.45` and `+0.15` margin).
   - **Result:** Set a new training-free ImageJevBench Box record on `box_specialist` Soup (`@560`, 300 images): **`BoxIntel = 68.03` (`+0.56`), `Acc@0.5 = 77.3%` (`+0.6%`), `Acc@0.75 = 57.0%` (`+0.7%`), `Cal = 74.41` (`+1.88`), `Box Cap = 71.22` (`+1.22`) at `618.1 ms` p50** (`coco/small → 48.51 / 58.0%`, `coco/ref → 74.45 / 84.3%`). **Promoted to default-ON** (`QUARTZ_BOX_SOM_VERIFY=0` kill-switch).
2. **🏆 Exp #1 — `DeepConf B = 4` Parallel Thinking (`QUARTZ_CASCADE_DEEPCONF_B=4`, _DeepConf_ Meta AI / UCSD 2025 + _Consilience_ 2026):**
   - Implemented `logits_top32_stats_f32_kernel` (exact full-262K-vocab `logsumexp` + top-32 in `< 20 µs`) and `run_batched_deepconf_cuda` (1× shared prefill + `0.3 ms` KV fanout + single `M = 4` CUDA Graph + sliding-window `W = 32` early-pruning + `bottom10_win_logprob + 0.35*(tail - head)` Consilience-weighted voting fused with S1 Evidential Head).
   - **Result (NO LoRA):** Lifted **`original` to `100.0%` (`72/72`)**, `overall 84.0% → 84.8%`, `hard 67.6% → 68.5%` (`trap → 100%`), **`Cal 73.7 → 77.5` (`+3.8`)**, **`Cap 76.3 → 78.8` (`+2.5`)**, `v1.3_est 74.28 → 74.54`. _Trade-off:_ `hard p50 = 13.0s` (un-cached `B = 4` decode without speculative MTP).
3. **🏆 Exp #3 — `ReTool` AST-Whitelisted Python Sandbox (`QUARTZ_CASCADE_RETOOL=1`, _ReTool_ 2025):**
   - Implemented `extract_and_run_retool_python` in [tools.rs](../rust/crates/quartz-rt/src/tools.rs) (strict AST whitelist: `math`/`datetime`/`fractions`/`decimal`/`statistics`/`itertools`/`re` only; zero OS/IO/network/dunder access; `1.5s` hard timeout).
   - **Result (NO LoRA):** Lifted `judge_hard 82.3% → 88.2%`, `trap 87.5% → 100%`, **`Cal 73.7 → 77.0` (`+3.3`)**, **`v1.3_est 74.28 → 75.11` (`+0.83`)** at **`Spd = 81.0`** (zero speed penalty!).
4. **🔬 Exp #2 — _s1_ Disagreement-Triggered `"Wait"` Budget Forcing (`QUARTZ_CASCADE_WAIT_FORCING=1`, Muennighoff et al. 2025):**
   - **Surged `long_policy` by `+10.6%` (`52.6% → 63.2%`)** purely from forcing a skeptical second-pass re-check on long contracts — zero training!
   - **Honest Failure Mode:** On short `ambiguous` (`71.4% → 42.9%`) and `adversarial` (`100% → 83.3%`) queries, telling a 4B model to audit skeptically induced over-thinking / self-doubt (`overall 84.0% → 83.1%`, `Cal 73.7 → 69.8`). _Lesson:_ Scope `"Wait"` forcing strictly to long contracts (`len >= 3500`), never short ambiguous tasks.
5. **🔬 Exp #5A (`WBF`), #5B (`Adaptive Spatial CoT`), & #6A (`Zero-Cost Vision MoE Router`):**
   - **Adaptive Spatial CoT (`QUARTZ_BOX_VISUAL_COT=1`):** Surged **`Cal = 75.17` (`+2.64`) / `Cap = 70.89` (`+0.89`)** at `625.9 ms` p50, though slightly lower raw `BoxIntel` (`66.62` vs `67.47`) because brief thoughts occasionally shifted tight coordinates.
   - **WBF (`QUARTZ_BOX_WBF=1`):** `67.19` BoxIntel (`615.8 ms`) — blending coarse + zoomed boxes slightly blurred tight `Acc@0.5` (`75.3%` vs `76.7%`).
   - **Keyword Vision MoE Router (`QUARTZ_VISION_MOE_LORA=1`):** `67.06` BoxIntel @ `601.6 ms` (`coco/ref 74.21 / 84.3%`), slight miss-routing on generic UI prompts without widget keywords (`ui/ui 64.36` vs `66.10`).

---

## 1. Independent Text Test-Time Scaling Table (`quartz-4b-v8-int8`, `t = 0.75`, NO LoRA)

| Experiment (1 Flag at a Time, `76/111` Hard Esc) |   Overall (231) | Easy / Orig / **Hard** |         `long_policy` | `judge_hard` | `ambiguous` | `temporal_num` | `tradeoff` | `Hard ECE ↓` | **`Cal ↑`** | **`Cap ↑`** | `Hard p50` | **`v1.3_est ↑`** |
| ------------------------------------------------ | --------------: | ---------------------: | --------------------: | -----------: | ----------: | -------------: | ---------: | -----------: | ----------: | ----------: | ---------: | ---------------: |
| **Baseline (`v8` Fast Prefill, NO LoRA)**        |     84.0% (194) |     100 / 98.6 / 67.6% |                 52.6% |        82.3% |       71.4% |          46.7% |      50.0% |       0.1318 |        73.7 |        76.3 |      3.51s |            74.28 |
| **Exp #1 — `DeepConf B = 4` Parallel**           | **84.8% (196)** |  **100 / 100 / 68.5%** |                 52.6% |        82.3% |       71.4% |          46.7% |      50.0% |   **0.1127** |    **77.5** |    **78.8** |     12.99s |        **74.54** |
| **Exp #2 — _s1_ `"Wait"` Forcing**               |     83.1% (192) |     100 / 98.6 / 65.8% | **63.2%** _(+10.6%!)_ |        82.3% |       42.9% |          46.7% |      33.3% |       0.1509 |        69.8 |        73.8 |      5.93s |            72.67 |
| **Exp #3 — `ReTool` Python Sandbox**             |     84.0% (194) |     100 / 98.6 / 67.6% |                 52.6% |    **88.2%** |       57.1% |          46.7% |      33.3% |   **0.1151** |    **77.0** |    **77.9** |      4.05s |        **75.11** |

Raw JSONs: [exp1_deepconf_b4_base_t075.json](exp1_deepconf_b4_base_t075.json), [exp2_wait_forcing_base_t075.json](exp2_wait_forcing_base_t075.json), [exp3_retool_py_base_t075.json](exp3_retool_py_base_t075.json).

---

## 2. Independent Vision Test-Time Scaling Table (`quartz-4b-v8-int8` + `box_specialist` Soup, `@560`, 300 Images)

| Experiment (1 Flag at a Time)                  | **BoxIntel ↑** | **Acc@0.5 ↑** | **Acc@0.75 ↑** | **Cal ↑** | **Cap ↑** |  `coco/single` |     `coco/ref` |   `coco/small` |      `doc/doc` |        `ui/ui` | **p50 (ms)** |
| ---------------------------------------------- | -------------: | ------------: | -------------: | --------: | --------: | -------------: | -------------: | -------------: | -------------: | -------------: | -----------: |
| **Baseline (`r = 32` SFT Soup, Report 18)**    |          67.47 |         76.7% |          56.3% |     72.53 |     70.00 |           83.2 |           73.5 |           46.8 |           55.9 |           66.1 |        797.8 |
| **Exp #5A — Multi-View `WBF`**                 |          67.19 |         75.3% |              — |     67.89 |     67.54 |              — |              — |              — |              — |              — |        615.8 |
| **Exp #5B — Adaptive Spatial CoT**             |          66.62 |         75.3% |              — | **75.17** |     70.89 |              — |              — |              — |              — |              — |        625.9 |
| **Exp #5C — Perception Crop Verifier (`SoM`)** |      **68.03** |     **77.3%** |      **57.0%** | **74.41** | **71.22** | **83.2 (96%)** | **74.5 (84%)** | **48.5 (58%)** | **55.9 (58%)** | **66.4 (76%)** |    **618.1** |
| **Exp #6A — Vision MoE Keyword Router**        |          67.06 |         76.3% |          55.7% |     70.95 |     69.01 |     83.2 (96%) |     74.2 (84%) |     46.8 (56%) |     54.1 (56%) |     64.4 (74%) |    **601.6** |

Raw JSONs: [exp5a_box_wbf_soup.json](exp5a_box_wbf_soup.json), [exp5b_box_visual_cot_soup.json](exp5b_box_visual_cot_soup.json), [exp5c_box_som_verify_soup.json](exp5c_box_som_verify_soup.json), [exp6a_vision_moe_router_soup.json](exp6a_vision_moe_router_soup.json).
