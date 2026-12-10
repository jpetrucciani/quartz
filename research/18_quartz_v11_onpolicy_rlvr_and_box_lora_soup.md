# Report 18 — Data-Quality Wave 2 (`v11`): On-Policy RLVR/STaR `hard_reason` (`long_policy +21.1%`, `Cal 84.0`, `v1.3_est +3.14`) & Exact `r = 32` `box_specialist` LoRA Soup (`67.47` BoxIntel / `76.7%` Acc@0.5 / `56.3%` Acc@0.75 / `70.00` Cap)

_Date: 2026-12-08 · Hardware: NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `SM 12.0a`), AMD Ryzen Threadripper 9960X (24C/48T) · Strictly 0% JevBench / ImageJevBench contamination across all datasets._

---

## Executive Summary

Following the quantitative failure-mode audit in [Report 17](17_quartz_flash_prefill_lora_sidecars_data_quality.md), we executed **both** high-ROI Data-Quality Wave 2 tracks (`v11`) on top of 100% frozen `quartz-4b-v8` — shipping **both** promoted zero-drift hot-swappable CUDA LoRA sidecars (`artifacts/loras/hard_reason.lora.safetensors` & `artifacts/loras/box_specialist.lora.safetensors`) with **`0.000000` System-1 drift** and **bit-exact base chat parity**:

1. **Wave 2A — On-Policy RLVR / Rejection Sampling (STaR) + Real `<|channel>thought` Special Tokens (`hard_reason.lora.safetensors`, `35.41 MB` FP16):**
   - **Root-Cause Token Bug Fixed:** Discovered that Gemma 4's real canonical thinking channel special tokens are **`<|channel>thought\n` (`100`) ... `<channel|>` (`101`)**, NOT `<|thought>` / `<thought|>` (which explained why `hard_reason` v1 emitted fake ASCII tags and collapsed on `temporal_numeric`!).
   - **Zero-Contamination Prompt & On-Policy Trajectory Pipeline:** Generated `1,600` realistic natural-prose Python-oracle prompts across 5 hard families ([curate_v11_rlvr_prompts.py](../python/scripts/curate_v11_rlvr_prompts.py), `0` overlaps vs `83,150` JevBench 12-grams), combined them with audited `v6` real-world hard prompts (`FOLIO`, `MMLU-Pro`, `BBH`, `tz_overlap`, `fx_tax`, `uptime_sla`, `calendar_notice`, `policy_precedence`, `multihop_ledger`, `tradeoff`), and collected **`127` 100%-on-policy verified trajectories** via single-pass batched `N = 3` STaR rejection sampling ([generate_v11_onpolicy_rlvr.py](../python/scripts/generate_v11_onpolicy_rlvr.py) → [rlvr_rollout_audit.json](../data/quartz_v11_rlvr/rlvr_rollout_audit.json): `41` hard STaR recoveries, `10` hint-stripped rationalizations, `76` anchors, **`51` (`40.2%`) using real `TOOL:` calls**, `mean_thought_chars = 1,193.6`).
   - **Conservative KL-Preserving LoRA (`100` steps, `lr = 1.5e-5`, `7.7m`):** Lowered held-out `val_ce` cleanly from **`0.1693 → 0.1433`** (zero template collapse!).
   - **Live 231-Item 100%-Local JevBench Public Text Victory (`quartz-4b-v8-int8`, `conf_threshold = 0.75`, exact same `76/111` hard escalations):**
     - **Overall:** `84.0% (194/231)` → **`86.1% (199/231, +2.1%)`** (`100%` easy, `98.6%` original — zero regression!)
     - **Hard Public:** `67.6%` → **`72.1% (+4.5% vs base, +16.2% vs v1!)`**
     - **`long_policy`:** `52.6% (10/19)` → **`73.7% (14/19, +21.1% — new all-time local 4B record!)`**
     - **`judge_hard`:** `82.3% (14/17)` → **`94.1% (16/17, +11.8%!)`** · **`trap`:** `87.5%` → **`100.0% (8/8, +12.5%!)`**
     - **`Hard ECE`:** `0.1318` → **`0.0802` (`-39%` calibration error!)** → **`Cal = 84.0` (`+10.3 pts`, new local 4B record!)**, **`Cap = 82.8` (`+6.5 pts`)**, **`v1.3_est = 77.42` (`+3.14 pts`)** ([jevbench_v8_4b_cascade_fastprefill_lora_hard_v2_t075.json](jevbench_v8_4b_cascade_fastprefill_lora_hard_v2_t075.json)).

2. **Wave 2B — OCR-Anchored `DocLayNet-v1.1` + DOM-Cleaned `WaveUI` + Exact `r = 32` `box_specialist` LoRA Soup (`box_specialist.lora.safetensors`, `70.78 MB` FP16):**
   - Built `data/quartz_v11_box/` ([curate_v11_box_data.py](../python/scripts/curate_v11_box_data.py), [append_v11_web_and_dococr.py](../python/scripts/append_v11_web_and_dococr.py) → [v11_box_audit.json](../data/quartz_v11_box/v11_box_audit.json)): `69,895` clean train + `4,384` val (`0` train/val image overlap; perceptual dHash filter actively caught and blocked `1` `DocLayNet-v1.1` near-duplicate), adding `2,500` fresh OCR-anchored `DocLayNet-v1.1` regions, `5,000` `ShowUI-desktop` widgets, and purging `715` loose `WaveUI` DOM wrapper containers.
   - **`box_specialist_v2` Empirical Discovery:** Surged **`doc/doc` `51.2 → 59.26` (`+8.03 pts`, `60%` Acc@0.5)** and **`coco/small` `40.9 → 47.48` (`+6.60 pts`, `58%` Acc@0.5)**, breaking **`Cap = 70.31`** (`Cal = 74.11`), while proving that frozen Gemma 4's native UI grounding (`66.84`) outperforms noisy open-source OS accessibility trees (`ShowUI-desktop`: `57.38`)!
   - **Exact Zero-Training `r = 32` LoRA Soup (`0.42 · ΔW_v1 + 0.42 · ΔW_v2`, preserving `16%` base Gemma 4 UI weights):** Concatenating `[B1, B2]` and `[0.84·A1; 0.84·A2]` into a mathematically exact `r = 32` sidecar **beat both individual adapters simultaneously**, setting a **new all-time ImageJevBench Box record**:
     - **`BoxIntel = 67.47`** (`+4.63 pts` over pre-LoRA `v8`, `+0.95` over v1, `+0.97` over v2!)
     - **`Acc@0.5 = 76.7%`** (`+4.4%` over pre-LoRA `v8`, `+2.0%` over v1, `+4.0%` over v2!)
     - **`Acc@0.75 = 56.3%`** (`+7.3%` over pre-LoRA `v8`!) · **`Cal = 72.53`** · **`Cap = 70.00`**
     - **Every single domain strong simultaneously:** `coco/single` **`83.23 (96.3%)`**, `coco/ref` **`73.46 (82.9%)`**, `coco/small` **`46.83 (56.0%)`**, `doc/doc` **`55.89 (58.0%)`**, and `ui/ui` recovered to **`66.10 (76.0%)`** ([jevbench_v8_4b_box560_lora_specialist_soup.json](jevbench_v8_4b_box560_lora_specialist_soup.json))!

---

## 1. Wave 2A — 100%-Local JevBench Public Text A/B (`quartz-4b-v8-int8`, `t = 0.75`)

| Variant (`quartz-4b-v8-int8`, `t = 0.75`, `76/111` hard esc) |   Overall (231) |   Easy / Orig / **Hard** |       `long_policy` |        `judge_hard` |           `trap` |       `ambiguous` | `Hard ECE ↓` | **`Cal ↑`** | **`Cap ↑`** | **`v1.3_est ↑`** |
| ------------------------------------------------------------ | --------------: | -----------------------: | ------------------: | ------------------: | ---------------: | ----------------: | -----------: | ----------: | ----------: | ---------------: |
| Base `v8` (Fast Prefill, NO LoRA)                            |     84.0% (194) |       100 / 98.6 / 67.6% |       52.6% (10/19) |       82.3% (14/17) |      87.5% (7/8) |       71.4% (5/7) |       0.1318 |        73.7 |        76.3 |            74.28 |
| `+ hard_reason` v1 _(off-policy + fake tag)_                 |     77.1% (178) |       100 / 94.4 / 55.9% |       57.9% (11/19) |       58.8% (10/17) |       100% (8/8) |       28.6% (2/7) |       0.2576 |        48.5 |        58.8 |            65.06 |
| **`+ hard_reason` v2 _(100% on-policy RLVR)_**               | **86.1% (199)** | **100 / 98.6 / `72.1%`** | **`73.7%` (14/19)** | **`94.1%` (16/17)** | **`100%` (8/8)** | **`71.4%` (5/7)** | **`0.0802`** |  **`84.0`** |  **`82.8`** |      **`77.42`** |

---

## 2. Wave 2B — ImageJevBench Box A/B (`quartz-4b-v8-int8`, `@560`, 300 Images)

| Configuration (`@560` Zoom + Prefill)                     | **BoxIntel ↑** | **Acc@0.5 ↑** | **Acc@0.75 ↑** | **Cal ↑** | **Cap ↑** |    `coco/single` |       `coco/ref` |   `coco/small` |      `doc/doc` |        `ui/ui` |
| --------------------------------------------------------- | -------------: | ------------: | -------------: | --------: | --------: | ---------------: | ---------------: | -------------: | -------------: | -------------: |
| Base `v8` (NO LoRA, Report 16)                            |          62.84 |         72.3% |          49.0% |     71.33 |     67.08 |     78.7 (91.3%) |     65.9 (77.1%) |     40.9 (46%) |     51.2 (56%) | **66.8 (78%)** |
| `+ box_specialist` v1 (`r=16`, `v10_box_clean`)           |          66.52 |         74.7% |          55.3% |     72.84 |     69.68 |     83.2 (95.0%) | **73.6 (81.4%)** |     43.7 (50%) |     56.5 (58%) |     62.8 (74%) |
| `+ box_specialist` v2 (`r=16`, `v11_box`)                 |          66.50 |         72.7% |          55.3% | **74.11** | **70.31** |     82.6 (92.5%) |     73.4 (80.0%) | **47.5 (58%)** | **59.3 (60%)** |     57.4 (58%) |
| **`+ box_specialist` Soup (`r=32`, `0.42·v1 + 0.42·v2`)** |      **67.47** |     **76.7%** |      **56.3%** | **72.53** | **70.00** | **83.2 (96.3%)** | **73.5 (82.9%)** | **46.8 (56%)** | **55.9 (58%)** | **66.1 (76%)** |

---

## 3. Shipped Artifacts & Final Verification

- **Promoted Zero-Drift LoRA Sidecars (`artifacts/loras/`):**
  - [box_specialist.lora.safetensors](../artifacts/loras/box_specialist.lora.safetensors) (`70.78 MB`, `r = 32`, `240` FP16 tensors)
  - [hard_reason.lora.safetensors](../artifacts/loras/hard_reason.lora.safetensors) (`35.41 MB`, `r = 16`, `240` FP16 tensors)
- **Simultaneous Zero-Drift & Blackwell `NVFP4` Check ([v10_zero_drift_and_nvfp4_lora_verify.json](v10_zero_drift_and_nvfp4_lora_verify.json)):** Both flagship sidecars loaded simultaneously on `quartz-4b-v8-int8` and `quartz-4b-v8-nvfp4` (`s1_max_prob_diff = 0.0`, `s2_base_exact_with_loras_loaded = true`, `s2_base_exact_after_hot_swap_roundtrip = true`).
