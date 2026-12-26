# Benchmarks (RTX 3090, RTX 5090 & CPU)

All numbers below come from live runs of the pure-Rust `quartz` engine with **100% bit-exact lossless speculative decoding** and **0% benchmark contamination** (audited across 12-grams, COCO IDs, file SHA-256, and perceptual dHash).

---

## 1. Live Hosted RTX 3090 (24 GB Ampere) — `quartz-4b-v8-int8`

Measured directly over LAN HTTP against a hosted **NVIDIA GeForce RTX 3090 (24 GB GDDR6X, Ampere `SM 8.6`)** serving `quartz-4b-v8-int8` (`cuda-nvrtc-resident`, `MTP K=3`, auto-loaded LoRA sidecars):

### System-1 Decisions & Prefix KV Cache (RTX 3090)

| Workload                                                       | Concurrency |                      Latency (p50) | Latency (p95) | Throughput / Speedup | Notes                                      |
| -------------------------------------------------------------- | :---------: | ---------------------------------: | ------------: | -------------------: | ------------------------------------------ |
| **Short Text Decision** (`/v1/decide`)                         |    `C=1`    | **`43.1 ms`** srv (`45.8 ms` HTTP) |     `48.5 ms` |     **`21.6 dec/s`** | `0` `lm_head` page faults                  |
| **Concurrent Decisions** (`/v1/decide`)                        |    `C=4`    |                          `78.5 ms` |    `113.5 ms` |     **`47.4 dec/s`** | Micro-batched S1 prefill                   |
| **Concurrent Decisions** (`/v1/decide`)                        |    `C=8`    |                         `124.6 ms` |    `128.8 ms` |     **`63.6 dec/s`** | `2.95×` over `C=1`                         |
| **Joint 3-Field Schema** (`choice` + `score` + `multi_choice`) |    `C=1`    | **`47.5 ms`** srv (`50.1 ms` HTTP) |             — |   **`~60 fields/s`** | All 3 fields in **one** pass               |
| **Long Document (`~2.4K` tok) — Cold 1st Query**               |    `C=1`    |                         `952.7 ms` |             — |              `1.00×` | Prefills & caches prefix KV                |
| **Long Document (`~2.4K` tok) — Warm Follow-ups**              |    `C=1`    |                     **`219.5 ms`** |    `222.7 ms` |   **`4.34×` faster** | GPU-VRAM Prefix KV Cache hit (`5/5` exact) |

### System-2 Chat & Strict JSON Schema (RTX 3090, 128 Tokens)

| Domain / Mode                                  | Base (`tok/s`) | Lossless `MTP` (`tok/s`) | Spec Speedup | Wall Time (`128` tok) |   Exact Greedy Match?    |
| ---------------------------------------------- | -------------: | -----------------------: | -----------: | --------------------: | :----------------------: |
| **Technical Prose** (`B=1`)                    |        `108.9` |        **`170.0 tok/s`** |      `1.56×` |              `753 ms` | **Yes (100% bit-exact)** |
| **Rust Code** (`B=1`)                          |        `112.7` |        **`171.4 tok/s`** |      `1.52×` |              `747 ms` | **Yes (100% bit-exact)** |
| **Structured JSON** (`B=1`)                    |        `112.1` |        **`199.5 tok/s`** |  **`1.78×`** |          **`642 ms`** | **Yes (100% bit-exact)** |
| **Strict JSON Schema Extraction** (`4` fields) |              — |                        — |            — |        **`359.6 ms`** | **`100%` schema-valid**  |

### Multimodal Vision, Audio & Video (RTX 3090)

| Modality & Task                                           | Input                        |    p50 Latency |    Throughput / Speed | Details                                                   |
| --------------------------------------------------------- | ---------------------------- | -------------: | --------------------: | --------------------------------------------------------- |
| **Vision Decision** (`140` tok budget)                    | `fixtures/box_photo.jpg`     |  **`85.9 ms`** |        **`11.7 FPS`** | Single-pass visual classification                         |
| **Vision Box Grounding — Pure-S1** (`560` tok)            | `fixtures/box_photo.jpg`     | **`247.3 ms`** |             `4.0 FPS` | `present=97.2%`, `0` generated tokens                     |
| **Vision Box Grounding — S1→S2 Zoom Cascade** (`560` tok) | `fixtures/box_photo.jpg`     | **`601.4 ms`** |                     — | `present=97.2%`, `iou_conf=72.2%` (`box_specialist` LoRA) |
| **Audio Joint (`choice` + `time_span`)**                  | `12.0 s` WAV voicemail       | **`260.0 ms`** | **`46.1×` real-time** | `RTF = 0.022`, `present=99.1%` (`4.20s..8.64s`)           |
| **Multi-Frame Video Joint (`choice` + `time_span`)**      | `8` frames @ `140` tok/frame | **`492.2 ms`** |        **`16.3 FPS`** | Joint action check + timestamp span                       |

---

## 2. Flagship RTX 5090 (Blackwell `SM 12.0a`, 32 GB) — Quality & Speed Scoreboard

Measured on an **NVIDIA RTX 5090 (32 GB GDDR7)** running `quartz-4b-v8` (`NVFP4` / `INT8` + auto-LoRAs) and `quartz-2b-v8`:

| Track                                                  | `quartz-4b-v8` (`int8` / `nvfp4` + Auto-LoRAs)                        | `quartz-2b-v8`                                                   | Reference / Peer Context                                                                                                          |
| ------------------------------------------------------ | --------------------------------------------------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **ImageJevBench Box (`300` imgs)**                     | **`68.79` BoxIntel · `78.7%` Acc@0.5 · `79.6` Cal @ `364 ms`**        | **`56.27` BoxIntel · `62.3%` Acc@0.5 @ `526 ms`**                | Vanilla `Gemma-4-E4B-it`: `58.24` / `66.0%` @ `2,010 ms` (**`+10.55` pts, `5.5×` faster**)                                        |
| **JevBench Public Text (`231` items, 100% Local MoE)** | **`86.1–88.3%` (`72.1–76.6%` Hard) · `Cal 88.5` (`ECE 0.0577`)**      | `73.2%` Cascade (`69.5` Pure-S1 @ `20–23 ms`)                    | **#1 Calibration among `4B` peers** (`Imajev-4B 80.4`, `h2o-lightning-4b 87.3`); beats `h2o` on `judge_hard` (`94.1%` vs `70.6%`) |
| **JevBench Text (Pure-S1, `C=8`)**                     | **`73.8 dec/s` (`108 ms` p50, `NVFP4`) · `73.2%` / `Cal 83.3`**       | `~20–23 ms` (`9–30×` faster than `2B` peers)                     | **`1.53×` higher `C=8` throughput** than `h2o-lightning-4b` (`48.2 dec/s`)                                                        |
| **Audio (`500` held-out clips)**                       | **`92.2%` Cls · `100.0%` `tAcc@0.5` (`0.901` tIoU) @ `95 ms`**        | **`92.1%` Cls · `94.1%` `tAcc@0.5`**                             | **`62.5×` faster than real-time** (`RTF 0.016`)                                                                                   |
| **Multi-Frame Video (`265` clips)**                    | **`98.0%` Cls · `96.3–97.6%` `tAcc@0.5` @ `38.4–40.0 FPS`**           | **`97.8%` Cls · `100.0%` `tAcc@0.5` @ `25.7+ FPS`**              | `100%` AV Conflict accuracy                                                                                                       |
| **Long Context (`4K → 1,000,006` tok)**                | **`100%` (`56/56`) NIAH · `10,008 tok/s` Prefill · `3.53×` KV Reuse** | **`100%` (`56/56`) NIAH**                                        | `0.41 ms` 1M-tok hot scan · `71–115 ms` S1 retrieval · `723 ms` 1M-tok passkey gen                                                |
| **Chat & OCR (`0.000000` Drift)**                      | **`261` (`B=1`) / `592.5` (`B=8`) `tok/s` (`NVFP4`, `6.6 GiB`)**      | **`325` (`B=1`) / `857.3` (`B=8`) `tok/s` (`NVFP4`, `4.4 GiB`)** | `Q4_0` hits **`401`** (`4B`) / **`606+`** (`2B`) `tok/s` CUDA                                                                     |

---

## 3. Multi-Backend Throughput Matrix (RTX 5090 CUDA vs AVX-512 vs AVX2)

Warm-vs-warm default runs (`64` tokens CUDA / `32` tokens CPU, **100% greedy bit-exact lossless**). Hardware: **RTX 5090 (32 GB GDDR7)** & **AMD Threadripper 9960X (24 physical Zen 4 cores)**:

| Model             | Backend      | Base (`tok/s`) |     Lossless Spec (`tok/s`) | TTFT (`ms`) | System-1 p50 (`ms`) |
| ----------------- | ------------ | -------------: | --------------------------: | ----------: | ------------------: |
| **`2b-q4_0`**     | `cuda-nvrtc` |        `420.4` |  **`606.4`** (`619.0` peak) | `15.8–21.3` |          **`24.9`** |
| **`2b-int8`**     | `cuda-nvrtc` |        `329.3` |                 **`508.7`** |  **`17.0`** |          **`25.1`** |
| **`4b-q4_0`**     | `cuda-nvrtc` |        `245.1` |                 **`401.4`** |      `21.7` |              `54.6` |
| **`4b-int8`**     | `cuda-nvrtc` |        `187.0` |     **`332.6`** (`EAGLE-3`) |      `24.3` |              `53.7` |
| **`4b-q3_0_mix`** | `cuda-nvrtc` |        `254.5` |  **`388.2`** (`128t` prose) |  **`21.7`** |          **`51.5`** |
| **`2b-q4_0`**     | `cpu-avx512` |         `63.8` | **`114.2`** (`153.6` prose) |      `64.3` |             `172.8` |
| **`2b-int8`**     | `cpu-avx512` |         `40.7` |                  **`75.4`** |  **`61.3`** |         **`165.6`** |
| **`4b-q4_0`**     | `cpu-avx512` |         `36.3` |                  **`72.9`** |     `117.8` |             `311.8` |
| **`4b-int8`**     | `cpu-avx512` |         `20.7` |                  **`52.1`** |     `107.0` |             `303.0` |
| **`2b-q4_0`**     | `cpu-avx2`   |         `59.2` |                  **`85.1`** |     `133.3` |             `441.7` |
| **`4b-q4_0`**     | `cpu-avx2`   |         `31.4` |                  **`53.4`** |     `283.7` |             `811.7` |

---

## 4. What Each Benchmark Measures

- **JevBench Public Text (`231` decisions — `48` easy, `72` original, `111` hard):** Structured classification, policy compliance, multi-hop reasoning, math/temporal logic, and probability calibration (**Calibration** = `100 × (1 − 2·ECE)`).
- **ImageJevBench Box (`300` images, `@560` tokens):** Open-vocabulary 2D bounding-box localization across `coco/single`, `coco/ref`, `coco/small`, `doc/doc` (dense invoices/forms), and `ui/ui` (desktop/web screenshots). **BoxIntel** = `mean_IoU × 100`.
- **Audio & Multi-Frame Video (`765` held-out clips):** Classification accuracy + exact temporal interval localization (`time_span` `tAcc@0.5`, `tIoU`) + Real-Time Factor (`RTF`) / Video `FPS`.
- **Long-Context Sparse NIAH (`4K → 1,000,006` tokens):** Block recall, System-1 retrieval accuracy, and exact System-2 passkey generation at 1M tokens.

For full historical progressions, ablations, and raw JSON measurements, see the [`research/`](../research) directory in the repository.
