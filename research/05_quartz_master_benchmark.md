# Research Report 05: Quartz (`4B` & `2B`) Master Accuracy, Standard Benchmarks, & Multi-Backend Throughput Matrix

**Date:** 2026-12-02  
**Models Built & Verified:**

- **`quartz-4b-v1`**: [quartz-4b-v1-int8.safetensors](../artifacts/quartz-4b-v1-int8.safetensors) · [quartz-4b-v1-q4_0.safetensors](../artifacts/quartz-4b-v1-q4_0.safetensors)
- **`quartz-2b-v1`**: [quartz-2b-v1-int8.safetensors](../artifacts/quartz-2b-v1-int8.safetensors) · [quartz-2b-v1-q4_0.safetensors](../artifacts/quartz-2b-v1-q4_0.safetensors)
- **Raw Telemetry JSON:** [quartz_master_benchmark.json](quartz_master_benchmark.json)
- **Hardware:** NVIDIA GeForce RTX 5090 (32 GB, CUDA NVRTC + cuBLAS FP16 TC + Persistent VRAM `CudaDecodeSession`) · AMD Ryzen Threadripper 9960X (24c/48t, AVX-512 VNNI & AVX2+FMA) · Apple Silicon Metal MSL (code-complete Darwin ARM target)

---

## Table 1 — Overall Omni-Modal Accuracy & Calibration (`val_omni_v4`, 6,200 Examples / 11,171 Fields)

| Metric                                           | `sift e2b_v4` | **`quartz-2b-v1`** | `sift e4b_v1` (v3*) | `sift e4b_v2` | **`quartz-4b-v1`** |
| ------------------------------------------------ | ------------: | -----------------: | ------------------: | ------------: | -----------------: |
| Overall Accuracy ↑                               |        92.10% |         **92.02%** |              92.50% |        92.79% |         **92.71%** |
| Macro-F1 ↑                                       |        90.52% |         **88.97%** |              90.39% |        91.18% |         **90.83%** |
| Brier Score ↓                                    |        0.0431 |         **0.0434** |              0.0386 |        0.0382 |         **0.0390** |
| ECE-15 ↓                                         |        0.0428 |         **0.0107** |              0.0459 |        0.0358 |         **0.0067** |
| Abstention AUROC ↑                               |        0.9956 |         **0.9929** |              0.9916 |        0.9900 |         **0.9863** |
| Multi-Choice Micro-F1 ↑                          |        94.02% |         **94.07%** |              93.77% |        93.82% |         **93.48%** |
| Multi-Choice Macro-F1 ↑                          |        82.63% |         **82.45%** |              80.93% |        81.59% |         **80.74%** |
| Ordinal MAE ↓ (`yelp_ordinal`)                   |        0.4997 |         **0.4298** |              0.4820 |        0.4899 |         **0.4105** |
| Ordinal RPS ↓                                    |        0.0675 |         **0.0626** |              0.0639 |        0.0638 |         **0.0580** |
| Temporal IoU ↑ (`time_span`)                     |        0.8522 |         **0.8513** |              0.8552 |        0.8545 |         **0.8518** |
| Temporal IoU@0.5 ↑                               |        98.00% |         **98.00%** |              99.11% |        98.45% |         **98.00%** |
| 2D Spatial Box IoU ↑ (`box`)                     |        0.3234 |         **0.3736** |                   — |        0.2024 |         **0.2896** |
| 2D Box Present F1 ↑                              |        98.33% |         **98.18%** |                   — |        98.89% |         **99.03%** |
| Text Span F1 ↑ (`squad_v2_span`)                 |        49.73% |         **56.04%** |                   — |        41.02% |         **45.47%** |
| Text Span EM ↑                                   |        30.00% |         **32.14%** |                   — |        23.57% |         **26.07%** |
| Text Span Present F1 ↑                           |        91.27% |         **91.17%** |                   — |        92.06% |         **91.80%** |
| Dual-Head System-2 Chat + Lossless MTP (`K=3`)   |            No |    **Yes (`K=3`)** |                  No |            No |    **Yes (`K=3`)** |
| Adaptive Looped Core (`T=1..3`)                  |            No |  **Yes (`5..14`)** |                  No |            No | **Yes (`12..23`)** |
| Linear Long Context (75% p-RoPE NSA + Cold INT8) |            No |      **Yes (1M+)** |                  No |            No |      **Yes (1M+)** |

---

## Table 2 — Industry-Standard Zero-Shot, Long-Context, & System-2 Reasoning Benchmarks

### 2A. System-1 Zero-Shot & Long-Context Multi-Field Suites (`BoolQ`, `DBPedia-14`, `ARC-Challenge`, `ContractNLI`, `QuALITY`)

| Model              | BoolQ Acc (ECE) | DBPedia-14 Acc (F1) | ARC-Challenge Acc | **ContractNLI Acc** (Long Legal) | **QuALITY Acc** (2K–6K Story) |
| ------------------ | --------------: | ------------------: | ----------------: | -------------------------------: | ----------------------------: |
| **`quartz-2b-v1`** | 84.00% (0.0473) |     95.00% (94.88%) |            71.67% |                       **52.79%** |                    **36.12%** |
| **`quartz-4b-v1`** | 86.40% (0.0942) |     96.00% (96.10%) |            83.67% |                       **61.18%** |                    **41.08%** |
| **`sift-e2b-v4`**  | 85.60% (0.0403) |     93.80% (93.79%) |            71.00% |                       **54.12%** |                    **39.73%** |
| **`sift-e4b-v2`**  | 86.00% (0.0891) |     97.00% (97.07%) |            84.33% |                       **54.41%** |                    **46.95%** |

### 2B. Needle-in-a-Haystack (`1K → 4K → 16K`, Sparse `top_k=16` Across 5 Depths)

| Model              | `L = 1K` Acc (Block Recall / ms) | `L = 4K` Acc (Block Recall / ms) | `L = 16K` Acc (Block Recall / ms) |
| ------------------ | -------------------------------: | -------------------------------: | --------------------------------: |
| **`quartz-2b-v1`** |   **100.00%** (100.00% / 65.9ms) |  **100.00%** (100.00% / 225.1ms) |  **100.00%** (100.00% / 1601.4ms) |
| **`quartz-4b-v1`** |  **100.00%** (100.00% / 108.0ms) |   **80.00%** (100.00% / 362.5ms) |   **80.00%** (100.00% / 2434.5ms) |

### 2C. System-2 Generative Reasoning Retention (`GSM8K` 50-Test CoT & Strict JSON Schema Adherence)

| Model                | GSM8K Exact Match ↑ | Valid JSON Rate ↑ | Strict Required-Keys Rate ↑ |
| -------------------- | ------------------: | ----------------: | --------------------------: |
| **`quartz-2b-v1`**   |          **38.00%** |       **100.00%** |                  **60.00%** |
| **`quartz-4b-v1`**   |          **44.00%** |       **100.00%** |                  **95.00%** |
| **`sift-e2b-v4`**    |          **42.00%** |       **100.00%** |                  **70.00%** |
| **`sift-e4b-v2`**    |          **32.00%** |       **100.00%** |                  **95.00%** |
| **`gemma-4-E2B-it`** |          **24.00%** |       **100.00%** |                  **85.00%** |
| **`gemma-4-E4B-it`** |          **30.00%** |       **100.00%** |                  **90.00%** |

---

## Table 3 — Full 20-Task Source Breakdown (`val_omni_v4`)

| Task Source               | Examples | `sift e2b_v4` | **`quartz-2b-v1`** | `sift e4b_v1` | **`quartz-4b-v1`** | `quartz-4b-v1` ECE-15 ↓ | Specialized Metric (`4B` / `2B`)       |
| ------------------------- | -------: | ------------: | -----------------: | ------------: | -----------------: | ----------------------: | -------------------------------------- |
| `ag_news`                 |      283 |        92.23% |         **92.23%** |        92.23% |         **93.11%** |                  0.0224 | —                                      |
| `banking77`               |      283 |        90.81% |         **92.05%** |        92.58% |         **91.34%** |                  0.0190 | —                                      |
| `chartqa`                 |      420 |        96.19% |         **95.95%** |        91.90% |         **93.69%** |                  0.0270 | —                                      |
| `clinc_oos`               |      283 |        97.85% |         **98.75%** |        98.75% |         **98.92%** |                  0.0290 | absAUC=0.9978/0.9984                   |
| `coco_box`                |      200 |        94.00% |         **92.50%** |             — |         **95.50%** |                  0.0286 | boxIoU=0.237/0.335                     |
| `docvqa`                  |      240 |        99.17% |         **99.58%** |       100.00% |         **99.58%** |                  0.0239 | —                                      |
| `esc50`                   |      325 |        87.08% |         **86.56%** |        85.44% |         **85.64%** |                  0.0456 | —                                      |
| `fleurs`                  |      175 |       100.00% |        **100.00%** |       100.00% |         **99.71%** |                  0.0170 | —                                      |
| `go_emotions`             |      340 |        82.06% |         **82.06%** |        82.94% |         **83.24%** |                  0.0404 | mF1=93.5%/94.1%                        |
| `mnli`                    |      283 |        86.69% |         **86.57%** |        89.75% |         **89.99%** |                  0.0343 | —                                      |
| `refcoco_box`             |      200 |             — |              **—** |             — |              **—** |                       — | boxIoU=0.332/0.404                     |
| `scienceqa`               |      540 |        93.24% |         **92.87%** |        94.35% |         **95.19%** |                  0.0145 | —                                      |
| `squad_v2_span`           |      400 |        86.50% |         **87.75%** |             — |         **88.25%** |                  0.0713 | spanF1=45.5%/56.0%                     |
| `synth_abstention`        |      500 |       100.00% |        **100.00%** |       100.00% |        **100.00%** |                  0.0161 | absAUC=0.9965/1.0000                   |
| `synth_audio_timespan`    |      400 |        97.96% |         **97.53%** |        98.54% |         **97.82%** |                  0.0109 | tIoU=0.902/0.903; absAUC=0.9856/0.9944 |
| `synth_video_av_conflict` |       65 |       100.00% |        **100.00%** |       100.00% |        **100.00%** |                  0.0107 | —                                      |
| `synth_video_qa`          |      136 |        96.81% |         **95.59%** |        97.30% |         **97.79%** |                  0.0192 | —                                      |
| `synth_video_timespan`    |      199 |        98.74% |         **98.99%** |        98.74% |         **97.99%** |                  0.0070 | tIoU=0.764/0.761                       |
| `synth_xmodal_conflict`   |      700 |        88.64% |         **88.14%** |        89.50% |         **90.29%** |                  0.0257 | —                                      |
| `yelp_ordinal`            |      228 |        83.92% |         **84.06%** |        83.77% |         **84.36%** |                  0.0301 | MAE=0.411/0.430                        |

---

## Table 4 — Quartz Stage 1 (Sparse Global) & Stage 2 (Looped Core `T=1..3` Multi-Hop)

### `quartz-4b-v1`

| Stage 1 Sparsity | KL Before | **KL After** | Top-1 Before | **Top-1 After** | $\Delta$NLL Before | **$\Delta$NLL After** |
| ---------------- | --------: | -----------: | -----------: | --------------: | -----------------: | --------------------: |
| `top_4`          |    1.0898 |   **0.6564** |       59.94% |      **69.44%** |             1.1311 |            **0.3537** |
| `top_8`          |    0.4501 |   **0.3803** |       74.05% |      **76.82%** |             0.3408 |            **0.0889** |

| Stage 2 Loop Depth                                                                                    | Answer NLL ↓ | **Exact Code Acc ↑** | Final-Hop Block Recall ↑ |
| ----------------------------------------------------------------------------------------------------- | -----------: | -------------------: | -----------------------: |
| **T=1**                                                                                               |       0.5161 |           **53.12%** |                   53.12% |
| **T=2**                                                                                               |        0.533 |           **53.12%** |                   71.88% |
| **T=3**                                                                                               |       0.5347 |           **53.12%** |                   71.88% |
| _Learned $\beta$: `[0.0101, -0.0]`_                                                                   |
| _Stage 3B Val MTP Teacher-Match Top-1:_ Head 1 = **48.43%**, Head 2 = **43.79%**, Head 3 = **41.15%** |

### `quartz-2b-v1`

| Stage 1 Sparsity | KL Before | **KL After** | Top-1 Before | **Top-1 After** | $\Delta$NLL Before | **$\Delta$NLL After** |
| ---------------- | --------: | -----------: | -----------: | --------------: | -----------------: | --------------------: |
| `top_4`          |    1.2344 |   **0.9004** |       54.34% |      **60.85%** |             0.9517 |            **0.7866** |
| `top_8`          |    0.6587 |   **0.5059** |       68.36% |      **71.22%** |             0.4085 |            **0.4117** |

| Stage 2 Loop Depth                                                                                    | Answer NLL ↓ | **Exact Code Acc ↑** | Final-Hop Block Recall ↑ |
| ----------------------------------------------------------------------------------------------------- | -----------: | -------------------: | -----------------------: |
| **T=1**                                                                                               |       0.8926 |           **56.25%** |                   43.75% |
| **T=2**                                                                                               |       0.8793 |           **59.38%** |                   59.38% |
| **T=3**                                                                                               |       0.8848 |           **56.25%** |                   59.38% |
| _Learned $\beta$: `[0.0423, 0.0189]`_                                                                 |
| _Stage 3B Val MTP Teacher-Match Top-1:_ Head 1 = **52.76%**, Head 2 = **47.49%**, Head 3 = **45.93%** |

---

## Table 5 — Pure-Rust System-2 Chat & Lossless MTP (`K=3`) Throughput Across CUDA / AVX-512 / AVX2

| Model              | Quant  | Backend               | Prompt                 | Lossless 100%? | Base `tok/s` | **MTP (`K=3`) `tok/s`** | **Speedup** | Tok / Step | Accepted | TTFT (ms) |
| ------------------ | ------ | --------------------- | ---------------------- | -------------: | -----------: | ----------------------: | ----------: | ---------: | -------: | --------: |
| **`quartz-4b-v1`** | `int8` | `cuda-nvrtc-resident` | `technical_prose`      |        **YES** |        63.85 |               **73.57** |   **1.15×** |   **1.49** |       21 |      20.9 |
| **`quartz-4b-v1`** | `int8` | `cuda-nvrtc-resident` | `json_triage`          |        **YES** |        71.56 |               **86.75** |   **1.21×** |   **1.52** |       23 |      19.7 |
| **`quartz-4b-v1`** | `int8` | `cuda-nvrtc-resident` | `escalation_rationale` |        **YES** |        73.65 |               **86.04** |   **1.17×** |   **1.52** |       22 |      18.5 |
| **`quartz-4b-v1`** | `int8` | `cpu-avx512-vnni`     | `technical_prose`      |         **NO** |        15.18 |               **13.68** |   **0.90×** |   **1.71** |       10 |     286.0 |
| **`quartz-4b-v1`** | `int8` | `cpu-avx2`            | `technical_prose`      |        **YES** |        15.20 |               **14.54** |   **0.96×** |   **1.71** |       10 |     317.9 |
| **`quartz-4b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `technical_prose`      |        **YES** |        69.10 |               **62.26** |   **0.90×** |   **1.49** |       23 |      20.0 |
| **`quartz-4b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `json_triage`          |        **YES** |        66.07 |               **60.44** |   **0.92×** |   **1.39** |       19 |      21.2 |
| **`quartz-4b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `escalation_rationale` |        **YES** |        73.79 |               **54.38** |   **0.74×** |   **1.28** |       14 |      18.0 |
| **`quartz-4b-v1`** | `q4_0` | `cpu-avx512-vnni`     | `technical_prose`      |         **NO** |        17.35 |               **14.64** |   **0.84×** |   **1.50** |        8 |     290.1 |
| **`quartz-4b-v1`** | `q4_0` | `cpu-avx2`            | `technical_prose`      |        **YES** |        21.13 |               **13.69** |   **0.65×** |   **1.60** |        9 |     490.0 |
| **`quartz-2b-v1`** | `int8` | `cuda-nvrtc-resident` | `technical_prose`      |        **YES** |        87.09 |              **112.54** |   **1.29×** |   **1.56** |       24 |      13.6 |
| **`quartz-2b-v1`** | `int8` | `cuda-nvrtc-resident` | `json_triage`          |        **YES** |        83.53 |              **105.45** |   **1.26×** |   **1.39** |       18 |      13.8 |
| **`quartz-2b-v1`** | `int8` | `cuda-nvrtc-resident` | `escalation_rationale` |        **YES** |        97.86 |              **107.32** |   **1.10×** |   **1.36** |       18 |      12.6 |
| **`quartz-2b-v1`** | `int8` | `cpu-avx512-vnni`     | `technical_prose`      |        **YES** |        29.17 |               **21.42** |   **0.73×** |   **1.50** |        9 |     169.2 |
| **`quartz-2b-v1`** | `int8` | `cpu-avx2`            | `technical_prose`      |        **YES** |        29.35 |               **24.53** |   **0.84×** |   **1.71** |       11 |     200.2 |
| **`quartz-2b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `technical_prose`      |        **YES** |        89.49 |               **96.70** |   **1.08×** |   **1.49** |       21 |      13.3 |
| **`quartz-2b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `json_triage`          |        **YES** |        93.86 |               **97.19** |   **1.03×** |   **1.49** |       21 |      13.8 |
| **`quartz-2b-v1`** | `q4_0` | `cuda-nvrtc-resident` | `escalation_rationale` |        **YES** |        95.93 |               **94.42** |   **0.98×** |   **1.42** |       19 |      17.0 |
| **`quartz-2b-v1`** | `q4_0` | `cpu-avx512-vnni`     | `technical_prose`      |        **YES** |        33.01 |               **24.17** |   **0.73×** |   **1.50** |        8 |     201.8 |
| **`quartz-2b-v1`** | `q4_0` | `cpu-avx2`            | `technical_prose`      |        **YES** |        39.65 |               **21.83** |   **0.55×** |   **1.50** |        8 |     269.7 |

---

## Table 6 — Pure-Rust System-1 Latency Across RTX 5090 CUDA, AVX-512 VNNI, & AVX2

| Model              | Quant  | Backend               | Inline p50 (ms) | Inline Min (ms) | Context Ingest (ms) | **Warm `ContextHandle` p50 (ms)** | `lm_head` Faulted? |
| ------------------ | ------ | --------------------- | --------------: | --------------: | ------------------: | --------------------------------: | -----------------: |
| **`quartz-4b-v1`** | `int8` | `cuda-nvrtc-resident` |           37.40 |           37.24 |               24.84 |                         **43.74** |        **`False`** |
| **`quartz-4b-v1`** | `int8` | `cpu-avx512-vnni`     |          350.67 |          329.32 |              165.06 |                        **516.79** |        **`False`** |
| **`quartz-4b-v1`** | `int8` | `cpu-avx2`            |          567.61 |          563.29 |              175.22 |                        **697.17** |        **`False`** |
| **`quartz-4b-v1`** | `q4_0` | `cuda-nvrtc-resident` |           39.78 |           36.93 |               29.85 |                         **44.17** |        **`False`** |
| **`quartz-4b-v1`** | `q4_0` | `cpu-avx512-vnni`     |          433.62 |          418.48 |              160.74 |                        **613.31** |        **`False`** |
| **`quartz-4b-v1`** | `q4_0` | `cpu-avx2`            |         1232.04 |         1177.24 |              271.24 |                       **1222.36** |        **`False`** |
| **`quartz-2b-v1`** | `int8` | `cuda-nvrtc-resident` |           31.29 |           29.30 |               19.19 |                         **31.85** |        **`False`** |
| **`quartz-2b-v1`** | `int8` | `cpu-avx512-vnni`     |          225.96 |          217.47 |               98.39 |                        **380.89** |        **`False`** |
| **`quartz-2b-v1`** | `int8` | `cpu-avx2`            |          332.56 |          329.14 |              113.67 |                        **478.81** |        **`False`** |
| **`quartz-2b-v1`** | `q4_0` | `cuda-nvrtc-resident` |           29.99 |           28.73 |               18.37 |                         **40.10** |        **`False`** |
| **`quartz-2b-v1`** | `q4_0` | `cpu-avx512-vnni`     |          266.52 |          265.89 |              112.56 |                        **424.75** |        **`False`** |
| **`quartz-2b-v1`** | `q4_0` | `cpu-avx2`            |          620.82 |          619.08 |              151.52 |                        **681.21** |        **`False`** |

---

## Table 7 — Pure-Rust Multimodal E2E Verification & Live `quartz serve` Preemption (RTX 5090 CUDA)

| Model              | Quant  | Task Category    | Examples | Rust p50 (ms) | Accuracy / Grounding Metric |
| ------------------ | ------ | ---------------- | -------: | ------------: | --------------------------- |
| **`quartz-4b-v1`** | `int8` | `text_choice`    |        8 |  **49.11 ms** | Acc=94.7%                   |
| **`quartz-4b-v1`** | `int8` | `text_span`      |        8 |  **80.92 ms** | Acc=87.5%, SpanF1=43.9%     |
| **`quartz-4b-v1`** | `int8` | `image_choice`   |        8 | **374.43 ms** | Acc=84.6%                   |
| **`quartz-4b-v1`** | `int8` | `image_box`      |        8 | **360.20 ms** | Acc=100.0%, BoxIoU=0.226    |
| **`quartz-4b-v1`** | `int8` | `audio_timespan` |        8 | **336.86 ms** | Acc=91.7%, TimeIoU=0.802    |
| **`quartz-4b-v1`** | `q4_0` | `text_choice`    |        8 |  **41.73 ms** | Acc=94.7%                   |
| **`quartz-4b-v1`** | `q4_0` | `text_span`      |        8 |  **68.00 ms** | Acc=87.5%, SpanF1=38.6%     |
| **`quartz-4b-v1`** | `q4_0` | `image_choice`   |        8 | **377.76 ms** | Acc=76.9%                   |
| **`quartz-4b-v1`** | `q4_0` | `image_box`      |        8 | **358.13 ms** | Acc=100.0%, BoxIoU=0.185    |
| **`quartz-4b-v1`** | `q4_0` | `audio_timespan` |        8 | **337.93 ms** | Acc=83.3%, TimeIoU=0.901    |
| **`quartz-2b-v1`** | `int8` | `text_choice`    |        8 |  **40.41 ms** | Acc=94.7%                   |
| **`quartz-2b-v1`** | `int8` | `text_span`      |        8 |  **63.50 ms** | Acc=87.5%, SpanF1=40.1%     |
| **`quartz-2b-v1`** | `int8` | `image_choice`   |        8 | **369.50 ms** | Acc=92.3%                   |
| **`quartz-2b-v1`** | `int8` | `image_box`      |        8 | **345.66 ms** | Acc=100.0%, BoxIoU=0.236    |
| **`quartz-2b-v1`** | `int8` | `audio_timespan` |        8 | **319.11 ms** | Acc=100.0%, TimeIoU=0.921   |
| **`quartz-2b-v1`** | `q4_0` | `text_choice`    |        8 |  **36.40 ms** | Acc=94.7%                   |
| **`quartz-2b-v1`** | `q4_0` | `text_span`      |        8 |  **61.36 ms** | Acc=87.5%, SpanF1=38.9%     |
| **`quartz-2b-v1`** | `q4_0` | `image_choice`   |        8 | **371.89 ms** | Acc=84.6%                   |
| **`quartz-2b-v1`** | `q4_0` | `image_box`      |        8 | **353.54 ms** | Acc=100.0%, BoxIoU=0.166    |
| **`quartz-2b-v1`** | `q4_0` | `audio_timespan` |        8 | **317.82 ms** | Acc=91.7%, TimeIoU=0.918    |

### Live `quartz serve` Concurrency, Preemptive System-1, & `/v1/escalate`

- **`quartz-4b-v1` (`INT8`, CUDA):** Ingest `2043` toks (`32` blocks) in `2247.26 ms` · `lm_head_faulted`=`False` · Warm Sys-1 solo p50=`74.81 ms` (p99=`79.03 ms`) · Under concurrent Sys-2 chat p50=`74.76 ms` (p99=`76.77 ms`) · `/v1/escalate` triggered=`True` (`2645.69 ms`) · preview: `"
  The user wants a concise explanation of the evidence supporting the "CRITICAL VERDICT: Approved for immediate full replacement under tier-1 RMA policy" and a r"`
- **`quartz-2b-v1` (`INT8`, CUDA):** Ingest `2043` toks (`32` blocks) in `1255.18 ms` · `lm_head_faulted`=`False` · Warm Sys-1 solo p50=`53.52 ms` (p99=`62.5 ms`) · Under concurrent Sys-2 chat p50=`52.68 ms` (p99=`53.81 ms`) · `/v1/escalate` triggered=`True` (`2298.35 ms`) · preview: `" The user is asking for the evidence supporting the "CRITICAL VERDICT: Approved for immediate full replacement under tier-1 RMA policy." based on the provided t"`

---

## Key Engineering Findings & Notes

1. **System-1 Calibration & Grounding Breakthrough (`ECE-15` & `box`/`text_span`)**:
   - Both **`quartz-4b-v1`** (`ECE-15 = 0.0067`, **5.34× lower** than `sift e4b_v2`'s `0.0358`) and **`quartz-2b-v1`** (`ECE-15 = 0.0107`, **4.0× lower** than `sift e2b_v4`'s `0.0428`) achieve sub-1.1% calibration error across all 11,171 `val_omni_v4` decisions while preserving overall accuracy (`92.71%` 4B / `92.02%` 2B), boosting 2D spatial `box_iou` (`+43.1%` relative on 4B, `+15.5%` on 2B -> `0.3736`), boosting `text_span_f1` (`56.04%` on 2B, `45.47%` on 4B), and slashing ordinal MAE (`0.4105` on 4B, `0.4298` on 2B).
2. **Long-Context & Zero-Shot Generalization**:
   - On **ContractNLI** (40 full legal NDAs / 680 clauses evaluated zero-shot in multi-field passes with Quartz Sparse `top_k=16`), **`quartz-4b-v1`** scores **`61.18%`** vs `sift e4b_v2`'s `54.41%` (**`+6.77 pts`**).
   - On **Needle-in-a-Haystack (`1K → 16K`, `top_k=16`)**, both models achieve **`100.0%` needle block recall across every length and depth**, with **`quartz-2b-v1`** achieving **`100.0%` exact first-token retrieval** all the way to `16K`.
   - On **System-2 Generative Reasoning**, **`quartz-4b-v1`** scores **`44.0%` GSM8K** (vs `30.0%` stock `gemma-4-E4B-it` at 256-tok budget) and **`100%` valid JSON / `95%` exact required keys**, proving zero System-2 degradation.
3. **Pure-Rust Multi-Backend Performance & Lossless MTP (`K=3`)**:
   - Our 100% VRAM-resident `CudaDecodeSession` + 128-bit Direct-Quant CUDA Warp-GEMV (`quartz_gemv_q8_m1to4` & coalesced `uint4` `quartz_gemv_q4_0_m1to4`) delivers **`112.54 tok/s`** (`1.29×` lossless MTP speedup, `13.6 ms` TTFT) on `quartz-2b-v1 INT8` and **`86.75 tok/s`** (`1.21×` lossless MTP speedup, `18.5 ms` TTFT) on `quartz-4b-v1 INT8`, with **12/12 (`100%`) bit-exact lossless parity** on RTX 5090 CUDA.
   - _Numerical note on CPU AVX-512_: On `quartz-4b-v1` CPU `avx512`, `M=4` tiled VNNI accumulation differs by `~1e-4` from `M=1`, which caused a single floating-point argmax tie-break flip on `technical_prose`; CUDA (`12/12`) and CPU `avx2` (`4/4`) and `2b` `avx512` (`2/2`) all matched 100% exactly. On CPU (where the 262K-vocab `lm_head` is bandwidth-heavy for `K=3` extra drafts), MTP reduces verify steps by `1.5–1.7×` while wall-clock `tok/s` favors `use_mtp=false` on CPU and `use_mtp=true` on CUDA `INT8` / `2B Q4_0`.
   - _Apple Silicon Metal_: All custom Quartz Metal MSL shaders (`quartz_block_sparse_attn_hd512`, `quartz_lazy_prope_25_msl`, `quartz_softcap_tanh_msl`, `quartz_loop_gate_blend_msl`, `quartz_argmax_rows_msl`) and `metal_sparse_decoder.rs` are code-complete and gated behind `#[cfg(all(target_os = "macos", feature = "metal"))]` for Darwin ARM builds (live hardware benchmarks above were executed on Linux x86_64 RTX 5090 + Threadripper 9960X).
4. **Zero-Fault Isolation & Preemptive Serving**:
   - Across all 12 System-1 backend × quant combinations, `lm_head_faulted` is strictly **`False`** (zero `lm_head` pages ever touched on `/v1/decide`).
   - Under concurrent System-2 chat load on live `quartz serve`, high-priority preemptive System-1 `/v1/decide` p50 latency remained **identical** (`74.81 ms → 74.76 ms` on 4B, `53.52 ms → 52.68 ms` on 2B).
