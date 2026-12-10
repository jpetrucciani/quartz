# Report 20 — Online RLVR (`Visual-RFT` Direct-IoU DAPO & `ReTool` Text DAPO), Zero-Cost Micro-LoRA MoE Routing (`Cal = 88.5`, `Cap = 85.1`, `86.6%` / `73.0%` Hard), & Grand Combined Stack (`68.72` BoxIntel / `78.0%` Acc@0.5 / `79.62` Cal / `74.17` Cap @ `606 ms`, `doc/doc = 62.5 / 68%`)

_Date: 2026-12-09 · Hardware: NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `SM 12.0a`), AMD Ryzen Threadripper 9960X · Strictly 0% JevBench / ImageJevBench contamination._

---

## Executive Summary

Building directly on the independent test-time scaling findings in [Report 19](19_quartz_test_time_scaling_deepconf_wait_retool_vision.md), we trained **two true online RLVR (`Dr.GRPO + DAPO`) LoRA sidecars** (`Visual-RFT` Direct-IoU+GIoU for Vision and `ReTool` Python-in-the-Loop for Text), evaluated **Zero-Cost Micro-LoRA MoE Routing**, and benchmarked **Grand Combined Stacks** uniting our verified winners — shattering all-time records on **both** ImageJevBench Box and 100%-Local JevBench Text Calibration/Capability with **`0.000000` System-1 & base chat drift**:

1. **🏆 Grand Vision D — 3-Way SFT + `Visual-RFT` (`Dr.GRPO + DAPO`) Soup (`r = 48`) + Perception Crop Verifier (`QUARTZ_BOX_SOM_VERIFY=1`, now Default-ON!):**
   - **All-Time ImageJevBench Box Record (`quartz-4b-v8-int8 @560`, 300 images):**
     - **`BoxIntel = 68.72`** (`+5.88 pts` over pre-LoRA `v8` `62.84`, **`+10.48 pts` over vanilla `gemma-4-E4B-it` `58.24`!**)
     - **`Acc@0.5 = 78.0%`** (`+5.7%` over `v8`, **`+12.0%` over vanilla `E4B-it`!**)
     - **`Acc@0.75 = 57.3%`** (`+8.3%` over `v8`, **`+13.0%` over vanilla `E4B-it`!**)
     - **`Calibration = 79.62`** (`ECE@0.5 = 0.1019`, `+8.29 pts` over `v8`!)
     - **`Box Capability Score = 74.17`** (`+7.09 pts` over `v8`!)
     - **`http_p50_ms = 606.4 ms`** (`3.3×` faster than vanilla `E4B-it`'s `2,010 ms`!)
   - **Per-group explosion:** **`doc/doc = 62.50 / 68.0% Acc@0.5` (`+11.27 pts` over `v8`, `+19.90 pts` over vanilla `E4B-it`!!)**, **`coco/small = 48.61 / 58.0%` (`+7.73 pts` over `v8`)**, **`coco/single = 82.93 / 95.0%`**, **`coco/ref = 73.59 / 81.4%`**, **`ui/ui = 65.51 / 76.0%`** ([exp7d_grand_vision_soup_rft_som.json](exp7d_grand_vision_soup_rft_som.json)).
   - **Why the 3-way Synergy Worked So Strongly:** Cold-start `Visual-RFT` (`Dr.GRPO + DAPO`, Exp #4A) directly optimizing `R = IoU + 0.5·GIoU + 0.15·format` tripled online rollout `mean_IoU` (`0.0818 → 0.2581`) and delivered extraordinary live box calibration (**`Cal = 85.57` / `Cap = 73.21`**), though without SFT warm-start its standalone `BoxIntel` was `60.84`. Combining **`0.85 · SFT_Soup + 0.25 · Visual-RFT_DAPO`** with **Dual-Candidate Perception Crop Verification** fused SFT's high coordinate recall with RLVR's sharp spatial calibration!

2. **🏆 Exp #6B & Grand Text A — Zero-Cost Text MoE Micro-LoRA Domain Router (`QUARTZ_TEXT_MOE_LORA=1`, `0 ms` CUDA-Graph Swap!):**
   - **Exp #6B (`hard_reason` RLVR on prose/policy + `hard_reason_math` Online `ReTool` DAPO + `ReTool` sandbox on numeric/tradeoff):**
     - **All-Time 100%-Local Calibration & Capability Record:** **`Hard ECE = 0.0577` (`-56.2%` error vs base `0.1318`) → `Cal = 88.5`** (beats even our 3-Tier `86.2` and `Gemma-4-31B-IT` `79.2`!), **`Cap = 85.1` (`+8.8 pts` vs base)**, **`v1.3_est = 78.29` (`+4.01 pts` vs base)**, **`ambiguous = 85.7%` (`6/7`)**, **`long_policy = 73.7%` (`14/19`)**, **`judge_hard = 94.1%` (`16/17`)** ([exp6b_text_moe_lora_router_t075.json](exp6b_text_moe_lora_router_t075.json)).
   - **Grand Text A (`hard_reason` RLVR on prose/policy + untouched base `v8` + pure-Rust `tools.rs` on numeric/tradeoff):**
     - **Peak Fast-Prefill Accuracy Record:** **`200/231` (`86.6%` overall, `73.0%` hard — `+5.4%` hard over base!)** at **`3.33s` hard p50 (`Spd = 81.1`, faster than base!)** with **zero regression on any single family** (`long_policy 73.7%`, `judge_hard 88.2%`, `trap 100%`, `temporal_numeric 46.7%`, `tradeoff 50.0%`, `multi_hop 66.7%`, [exp7a_grand_text_moe_policy_base_math_t075.json](exp7a_grand_text_moe_policy_base_math_t075.json)).
   - **Honest Grand Text B Finding (`DeepConf B = 4` + Text MoE + `ReTool`):** Scored `84.4%` / `Cal 80.7` / `v1.3_est 75.05` (`ambiguous 85.7%`, `judge_hard 94.1%`) — `long_policy` dropped (`73.7% → 47.4%`) because `DeepConf B = 4` capped `max_new_tokens = 1024` (vs `1280`) and early-pruned long multi-clause contract rollouts. _Lesson:_ Keep `DeepConf B = 4` opt-in for medium-length high-variance queries, and use **Fast Text MoE (`Exp #6B` / `Grand Text A`)** as the flagship 100%-local text configuration!

---

## 1. Phase 2 & Phase 3 Complete Text Scoreboard (`quartz-4b-v8-int8`, `t = 0.75`, `76/111` Hard Esc)

| Configuration                                                   |   Overall (231) | Easy / Orig / **Hard** | `long_policy` | `judge_hard` | `ambiguous` | `temporal_num` | `tradeoff` | `Hard ECE ↓` | **`Cal ↑`** | **`Cap ↑`** | `Hard p50` | **`v1.3_est ↑`** |
| --------------------------------------------------------------- | --------------: | ---------------------: | ------------: | -----------: | ----------: | -------------: | ---------: | -----------: | ----------: | ----------: | ---------: | ---------------: |
| Base `v8` (Fast Prefill, NO LoRA)                               |     84.0% (194) |     100 / 98.6 / 67.6% |         52.6% |        82.3% |       71.4% |          46.7% |      50.0% |       0.1318 |        73.7 |        76.3 |      3.51s |            74.28 |
| `hard_reason` v2 (On-Policy STaR, Report 18)                    |     86.1% (199) |     100 / 98.6 / 72.1% |     **73.7%** |    **94.1%** |       71.4% |          40.0% |      33.3% |       0.0802 |        84.0 |        82.8 |      3.89s |            77.42 |
| **Exp #4B — Online `ReTool` + `DAPO` (40 steps)**               |     84.4% (195) |     100 / 98.6 / 68.5% |         63.2% |        88.2% |   **85.7%** |          33.3% |      33.3% |       0.0940 |        81.2 |        80.3 |      4.58s |            76.37 |
| **Exp #6B — Text MoE (`hard_reason` + `math` DAPO + `ReTool`)** |     86.1% (199) |     100 / 98.6 / 72.1% |     **73.7%** |    **94.1%** |   **85.7%** |          33.3% |      33.3% |   **0.0577** |    **88.5** |    **85.1** |      4.44s |        **78.29** |
| **Grand Text A — Text MoE (`hard_reason` + Base `v8`+`tools`)** | **86.6% (200)** | **100 / 98.6 / 73.0%** |     **73.7%** |        88.2% |       71.4% |      **46.7%** |  **50.0%** |       0.0906 |        81.9 |        82.1 |  **3.33s** |            77.11 |
| Grand Text B — `DeepConf B=4` + Text MoE + `ReTool`             |     84.4% (195) |     100 / 98.6 / 68.5% |         47.4% |    **94.1%** |   **85.7%** |          40.0% |      33.3% |       0.0965 |        80.7 |        80.1 |     14.94s |            75.05 |

---

## 2. Phase 2 & Phase 3 Complete Vision Scoreboard (`quartz-4b-v8-int8 @560`, 300 ImageJevBench Images)

| Configuration (`@560` Zoom + Prefill)                                        | **BoxIntel ↑** | **Acc@0.5 ↑** | **Acc@0.75 ↑** | **Cal ↑** | **Cap ↑** |  `coco/single` |     `coco/ref` |   `coco/small` |      `doc/doc` |        `ui/ui` | **p50 (ms)** |
| ---------------------------------------------------------------------------- | -------------: | ------------: | -------------: | --------: | --------: | -------------: | -------------: | -------------: | -------------: | -------------: | -----------: |
| Vanilla `E4B-it` pre-zoom (`v8` S1→S2)                                       |          58.24 |         66.0% |          44.3% |     58.38 |     58.31 |           79.4 |           65.4 |           36.3 |           42.6 |           54.5 |        2,010 |
| Base `v8` + Zoom + Prefill (NO LoRA)                                         |          62.84 |         72.3% |          49.0% |     71.33 |     67.08 |     78.7 (91%) |     65.9 (77%) |     40.9 (46%) |     51.2 (56%) | **66.8 (78%)** |        726.7 |
| **Exp #4A — Cold-Start `Visual-RFT` (`Dr.GRPO+DAPO`)**                       |          60.84 |         68.3% |              — | **85.57** |     73.21 |              — |              — |              — |              — |              — |        670.8 |
| SFT Soup (`r=32`) + `SoM` Verifier (Exp #5C)                                 |          68.03 |         77.3% |          57.0% |     74.41 |     71.22 | **83.2 (96%)** | **74.5 (84%)** |     48.5 (58%) |     55.9 (58%) |     66.4 (76%) |        618.1 |
| Grand Vision C — SFT Soup + `SoM` + `WBF`                                    |          67.51 |         75.7% |              — |     68.73 |     68.12 |              — |              — |              — |              — |              — |        614.2 |
| **Grand Vision D — 3-Way SFT+`Visual-RFT` Soup (`r=48`) + `SoM` (PROMOTED)** |      **68.72** |     **78.0%** |      **57.3%** | **79.62** | **74.17** | **82.9 (95%)** | **73.6 (81%)** | **48.6 (58%)** | **62.5 (68%)** | **65.5 (76%)** |    **606.4** |

---

## 3. Promoted Production Artifacts & Verification

- **Promoted Zero-Drift LoRA Sidecars (`artifacts/loras/`):**
  - [box_specialist.lora.safetensors](../artifacts/loras/box_specialist.lora.safetensors) (`106.2 MB`, `r = 48`, 3-way SFT + `Visual-RFT` DAPO Soup — **`68.72` BoxIntel / `78.0%` Acc@0.5 / `57.3%` Acc@0.75 / `79.62` Cal / `74.17` Cap @ `606 ms`**!)
  - [hard_reason.lora.safetensors](../artifacts/loras/hard_reason.lora.safetensors) (`35.4 MB`, `r = 16`, On-Policy STaR RLVR — **`73.7%` `long_policy` / `94.1%` `judge_hard` / `84.0` Cal**)
  - [hard_reason_math.lora.safetensors](../artifacts/loras/hard_reason_math.lora.safetensors) (`35.4 MB`, `r = 16`, Online `ReTool` DAPO RLVR — **`85.7%` `ambiguous` / `88.5` MoE Cal / `85.1` MoE Cap / `78.29` `v1.3_est`**)
- **Default-ON Runtime Improvement:** Dual-Candidate Perception Crop Verifier (`use_som_verify`) enabled by default in [lib.rs](../rust/crates/quartz-rt/src/lib.rs#L1004-L1007) (`QUARTZ_BOX_SOM_VERIFY=0` kill-switch).
- **Full Suite & Zero-Drift Verification:** `cargo check` (`0` warnings), `cargo test --release --features cuda --lib` (**`17/17` PASSED**), `pytest python/tests -q` (**`26/26` PASSED**), and [verify_v10_sidecars_and_prefill.py](../python/scripts/verify_v10_sidecars_and_prefill.py) (**`0.000000` S1 drift** & **bit-exact base chat** on both `INT8` and `NVFP4`).
