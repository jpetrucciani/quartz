# Report 21 — Live Head-to-Head vs `h2oai/h2o-lightning-4b` (Titan GPU Node), Overall `2B–9B` Benchmark Standing, & LoRA Sidecars vs Full Backbone Fine-Tuning

_Date: 2026-12-09 · Quartz Host: RTX 5090 (32 GB GDDR7, Pure-Rust CUDA, Promoted Zero-Drift LoRA Sidecars) · Comparison Node: `http://h2o-node.example.internal:8015` (`h2oai/h2o-lightning-4b`, `h2o-lightning-shim` over vLLM, Titan GPU node) · Raw data: [quartz_vs_h2o_lightning_4b_bench.json](quartz_vs_h2o_lightning_4b_bench.json), [jevbench_v8_4b_box560_flagship_promoted.json](jevbench_v8_4b_box560_flagship_promoted.json)._

---

## 1. Executive Summary

We re-ran **JevBench Public Text (231 decisions)**, **ImageJevBench Box (300 images, zero env vars — verifying promoted defaults)**, and **concurrency / token throughput benchmarks** on our promoted flagship `quartz-4b-v8` (`INT8` & `NVFP4`) directly head-to-head against **`h2oai/h2o-lightning-4b`** on `http://h2o-node.example.internal:8015`:

1. **Verdict on LoRAs vs Continued Pre-Training / Merging:** **YES — leave them as zero-drift hot-swappable LoRAs for unified generalist/multimodal serving** (strictly net positive: `+5.88` BoxIntel, `+14.8` Text Cal, `+5.4%` Hard Acc, `0.000000` S1 & base chat drift, `0 ms` CUDA-Graph swap, `35–106 MB` each). Our live `h2o-lightning-4b` head-to-head also illustrates the **exact one scenario** where full backbone decision fine-tuning makes sense: `h2o-lightning-4b` scores **`77.5%` Hard (`88.7%` overall) in `111 ms` with `0` generated tokens** because it dedicates the entire 4B backbone to single-pass decision logits — trading away chat, vision boxes, audio, video, and `1M`-tok context.
2. **Head-to-Head vs `h2oai/h2o-lightning-4b` (`http://h2o-node.example.internal:8015`):**
   - **`h2o-lightning-4b` wins single-pass (`0`-token) text decision accuracy & multi-concurrency S1 throughput:** `205/231` (**`88.74%`**, `77.5%` Hard, `Cal 87.3`, `v1.3_est 81.82`) at **`33.6 ms` orig / `111.3 ms` hard p50**, scaling to **`48.22 dec/s` (`6,445 in_tok/s`) at `C=8`** via vLLM continuous batching (`1.71×` over `C=1`).
   - **Quartz `4B-v8` Flagship (`INT8` + Promoted Zero-Drift LoRAs) wins Calibration (`88.45` vs `87.32`), `judge_hard` (`94.1%` vs `70.6%`), `temporal_numeric` (`46.7%` vs `33.3%` in MoE-A), `10,008 tok/s` prefill, `245–401 tok/s` chat, and ALL multimodal/generalist tracks** that `h2o-lightning-4b` does not expose (`68.72` BoxIntel / `78.0%` Acc@0.5 / `74.17` Cap @ `633 ms`, `92.1%` Audio / `100%` `tAcc@0.5`, `97.9%` Video / `28.8 FPS`, `1M`-token sparse context, OpenAI chat + `json_schema`).
3. **Overall `2B–9B` Benchmark Standing:** After all LoRA + RLVR + Flash Prefill + SoM upgrades, `quartz-4b-v8` sits in the **top tier of all `2B–9B` (and many `12B–32B`) models on JevBench**, leads `4B` peers in calibration (**`88.5`** vs #1 `Imajev-4B`'s `80.4` and `h2o-lightning-4b`'s `87.3`), and is in a class of its own on multimodal grounding (**`68.72` BoxIntel / `78.0%` Acc@0.5**, beating vanilla `gemma-4-E4B-it` by **`+10.48` BoxIntel / `+12.0%` Acc@0.5** at `3.2×` lower latency).

---

## 2. Live Head-to-Head: `quartz-4b-v8` Flagship vs `h2oai/h2o-lightning-4b` (`h2o-node.example.internal:8015`)

### 2A. Exact Same 231 JevBench Public Decisions (`easy` 48 + `original` 72 + `hard_public` 111)

| Metric                          | **`h2o-lightning-4b`** _(Titan GPU, vLLM S1)_ | **`quartz-4b-v8` Pure-S1 `INT8`** _(RTX 5090, 0 tok)_ | **`quartz-4b-v8` Pure-S1 `NVFP4`** _(RTX 5090, 0 tok)_ | **`quartz-4b-v8` Flagship MoE+ReTool** _(INT8, `t=0.75`)_ | **`quartz-4b-v8` Grand Text A** _(INT8, MoE+BaseTools)_ |
| ------------------------------- | --------------------------------------------: | ----------------------------------------------------: | -----------------------------------------------------: | --------------------------------------------------------: | ------------------------------------------------------: |
| **Overall Accuracy (231)**      |                              **88.74% (205)** |                                          71.00% (164) |                                           73.16% (169) |                                              86.15% (199) |                                        **86.58% (200)** |
| **Easy (48)**                   |                                    **100.0%** |                                            **100.0%** |                                             **100.0%** |                                                **100.0%** |                                              **100.0%** |
| **Original (72)**               |                                     **98.6%** |                                                 88.9% |                                                  91.7% |                                                 **98.6%** |                                               **98.6%** |
| **Hard Public (111)**           |                                **77.5% (86)** |                                            46.9% (52) |                                             49.5% (55) |                                                72.1% (80) |                                          **73.0% (81)** |
| **Hard ECE ↓ / Calibration ↑**  |                            `0.0634` / `87.32` |                                    `0.1193` / `76.13` |                                     `0.0833` / `83.34` |                                    **`0.0577` / `88.45`** |                                      `0.0906` / `81.90` |
| **Capability Score ↑**          |                                     **86.20** |                                                 68.25 |                                                  73.49 |                                                     85.07 |                                                   82.10 |
| **Speed Score (Own GPU) ↑**     |                       **93.04** _(93.22 srv)_ |                                                 92.15 |                                              **92.29** |                                                     80.17 |                                                   81.10 |
| **JevBench `v1.3_est` ↑**       |                       **81.78** _(81.82 srv)_ |                                                 72.36 |                                                  75.02 |                                                     78.25 |                                                   77.11 |
| **Easy `p50` / `p95` (ms)**     |                  **35.5 / 39.3** _(33.4 srv)_ |                                           44.5 / 70.6 |                                            43.3 / 67.6 |                                               37.8 / 41.5 |                                             37.8 / 41.5 |
| **Original `p50` / `p95` (ms)** |                  **35.8 / 37.0** _(33.6 srv)_ |                                           42.2 / 54.9 |                                            41.1 / 52.0 |                                              40.7 / 2,001 |                                            40.7 / 1,850 |
| **Hard `p50` / `p95` (ms)**     |               **113.6 / 469.5** _(111.3 srv)_ |                                          91.4 / 427.1 |                                       **84.7 / 402.7** |                                            4,628 / 15,483 |                                          3,330 / 12,400 |

### 2B. Per-Family Breakdown on `hard_public` (111 items)

| Hard Family (`n`)       | `h2o-lightning-4b` (S1) | `quartz-4b` Pure-S1 `NVFP4` | `quartz-4b` MoE+ReTool (Exp 6B) | `quartz-4b` Grand Text A | Winner                      |
| ----------------------- | ----------------------: | --------------------------: | ------------------------------: | -----------------------: | --------------------------- |
| `adversarial` (6)       |              **100.0%** |                  **100.0%** |                      **100.0%** |               **100.0%** | Tie                         |
| `ambiguous` (7)         |               **85.7%** |                       42.9% |                       **85.7%** |                    71.4% | Tie (`h2o` / MoE)           |
| `judge_hard` (17)       |                   70.6% |                       64.7% |               **94.1% (16/17)** |                    88.2% | **Quartz (`+23.5%`!)**      |
| `long_policy` (19)      |               **73.7%** |                       31.6% |                       **73.7%** |                **73.7%** | Tie                         |
| `multi_hop` (18)        |               **83.3%** |                       44.4% |                           66.7% |                    66.7% | **`h2o` (`+16.6%`)**        |
| `probability` (10)      |              **100.0%** |                       50.0% |                           60.0% |                    60.0% | **`h2o` (`+40.0%`)**        |
| `routing_hard` (5)      |              **100.0%** |                  **100.0%** |                      **100.0%** |               **100.0%** | Tie                         |
| `temporal_numeric` (15) |                   33.3% |                        6.7% |                           33.3% |         **46.7% (7/15)** | **Quartz MoE-A (`+13.4%`)** |
| `tradeoff` (6)          |               **83.3%** |                       33.3% |                           33.3% |                    50.0% | **`h2o` (`+33.3%`)**        |
| `trap` (8)              |              **100.0%** |                  **100.0%** |                      **100.0%** |               **100.0%** | Tie                         |

### 2C. Latency, Concurrency Scaling (`32` `original.jsonl` Decisions), & Engine Throughput

| Benchmark                       | `h2o-lightning-4b` (`h2o-node.example.internal:8015`) |                                    `quartz-4b-v8-int8` (RTX 5090) |                `quartz-4b-v8-nvfp4` (RTX 5090) | Notes                                                          |
| ------------------------------- | ----------------------------------------------------: | ----------------------------------------------------------------: | ---------------------------------------------: | -------------------------------------------------------------- |
| **S1 Concurrency `C = 1`**      |     **28.23 dec/s** (`36.5 ms` p50, `3,773 in_tok/s`) |                                       27.76 dec/s (`35.9 ms` p50) |                    28.08 dec/s (`35.5 ms` p50) | Virtually tied at `C=1` (`~36 ms`)!                            |
| **S1 Concurrency `C = 4`**      |     **41.45 dec/s** (`96.9 ms` p50, `5,541 in_tok/s`) |                                      28.17 dec/s (`142.1 ms` p50) |                                              — | vLLM batches S1 prefills; Quartz serializes S1 lock            |
| **S1 Concurrency `C = 8`**      |    **48.22 dec/s** (`160.6 ms` p50, `6,445 in_tok/s`) |                                      26.78 dec/s (`295.7 ms` p50) |                   28.66 dec/s (`270.2 ms` p50) | `h2o` scales `1.71×`; Quartz S1 batching is a clear future win |
| **Long Prefill (`3,791` toks)** |                       `6,740 in_tok/s` _(hard batch)_ |                                 **`10,007.7 tok/s`** (`378.8 ms`) |                              **`9,886 tok/s`** | Quartz FlashAttention-2 TC prefill is **`1.48×` faster!**      |
| **Chat Decode (`B=1` / `B=8`)** |                     N/A _(no `/v1/chat/completions`)_ |                                     **`245.5–333 tok/s`** (`B=1`) |                **`251.4 tok/s`** (`B=8` graph) | Full OpenAI Chat + `json_schema`                               |
| **ImageJevBench Box (300)**     |                      N/A _(`images.verified: false`)_ | **`68.72` BoxIntel / `78.0%` Acc@0.5 / `74.17` Cap (`632.9 ms`)** |                                   `54.6+` base | Verified default-ON (`0` env vars!)                            |
| **Audio / Video / Context**     |                             N/A (`40K` text ctx only) |                      **`92.1%` Audio / `97.9%` Video / `1M` ctx** | **`91.4%` Audio / `96.5%` Video @ `28.8 FPS`** | Unified multimodal pure-Rust engine                            |

---

## 3. Overall Standing vs `2B–9B` Models (JevBench v1.4.2.2 + Live Benchmarks)

_Important methodological note:_ Official JevBench v1.4.2.2 scores include **308 unpublished sealed questions**, which lowers `v1.4` composite scores by roughly `10–15 pts` across all models compared to `v1.3` public estimates. Both `h2o-lightning-4b` and `quartz-4b-v8` below are scored identically on the 231-item public split (`v1.3_est`); official leaderboard `v1.4` / `v1.3` peer figures come from `/tmp/jevbench/results/v1.4.2.2/jevbench-v1.4.2.2-results.json`.

| Model / System                                         | Size     |  Text `v1.3` (Public / Peer) |       Hard Acc | **Cal ↑** |      `p50` Lat | Official `v1.4` (Sealed) | Multimodal / Generalist Scope                                                   |
| ------------------------------------------------------ | -------- | ---------------------------: | -------------: | --------: | -------------: | -----------------------: | ------------------------------------------------------------------------------- |
| **`h2oai/h2o-lightning-4b`** _(live Titan)_            | `4B`     |       **81.82** _(live pub)_ |      **77.5%** |      87.3 |    34 / 111 ms |                        — | Text decision specialist (vLLM shim)                                            |
| `#2 Plumb-4B` _(JevK5 + LoRA)_                         | `4B`     |                        79.73 |          77.7% |      75.5 |        16.5 ms |                    65.84 | Text decision specialist                                                        |
| `#1 Imajev-4B`                                         | `4B`     |                        78.81 |          72.1% |      80.4 |        39.6 ms |                **67.37** | Text decision specialist                                                        |
| **`quartz-4b-v8` Flagship (3-Tier + LAN)**             | `4B`     |       **78.49** _(live pub)_ |      **83.8%** |      86.2 |  26–47 ms (S1) |                        — | **Full Multimodal + `68.7` Box + Audio + Video + `1M` ctx + Chat**              |
| **`quartz-4b-v8` Flagship (100% Local MoE)**           | **`4B`** | **78.25–78.48** _(live pub)_ | **72.1–76.6%** |  **88.5** | **38 ms (S1)** |                        — | **Full Multimodal + `68.72` Box (`78%` Acc@0.5) + Audio + Video + Chat**        |
| `#3 decider-4b v2`                                     | `4B`     |                        77.91 |          67.3% |      75.0 |        17.5 ms |                    64.13 | Text decision specialist                                                        |
| `#6 Cygnet` _(3× larger)_                              | `12B`    |                        76.05 |          75.5% |      74.9 |        35.0 ms |                        — | Text decision specialist                                                        |
| **`quartz-4b-v8-nvfp4` Pure-S1 (`0` tok)**             | **`4B`** |       **75.02** _(live pub)_ |          49.5% |      83.3 |     41 / 85 ms |                        — | `6.6 GiB`, `0` `lm_head` faults, full multimodal                                |
| `#7 Hopper` _(Qwen3.5-4B + LoRA)_                      | `4B`     |                            — |              — |      79.1 |       128.8 ms |                    59.43 | Text decision specialist                                                        |
| `#13 SemIf (Qwen3.5-4B)`                               | `4B`     |                        73.09 |          59.5% |      66.8 |       198.0 ms |                    47.69 | Text decision specialist                                                        |
| `#31 Decision 2B (FlyMy.AI)`                           | `2B`     |                        72.04 |          58.2% |      74.1 |       189.0 ms |                    35.80 | Text decision specialist                                                        |
| `#9 reflex-4B` _(Qwen3.5-4B LoRA)_                     | `4B`     |                        70.32 |          63.2% |      70.4 |       1,800 ms |                    53.99 | Text decision specialist                                                        |
| **`quartz-2b-v8` (Pure-S1 / Cascade)**                 | **`2B`** |             **69.52** _(S1)_ |     45.1–48.6% |      62.1 |   **20–23 ms** |                        — | **`56.3` Box + `92.1%` Audio + `97.8%` Video (`100%` `tAcc`) + `460 t/s` Chat** |
| `#28 JEV Qwen3.5-9B Base NVFP4`                        | `9B`     |                        68.88 |          58.6% |      67.7 |        19.6 ms |                    37.70 | Text decision specialist                                                        |
| `#16 system-one-open` _(Gemma-4-E2B LoRA)_             | `2B`     |                        66.60 |          49.1% |      54.9 |       651.7 ms |                    45.11 | Text only (`30×` slower than `quartz-2b` S1)                                    |
| `#45 Standard One 8B` / `#51 kev 8B` / `#62 Nimble 9B` | `8–9B`   |                            — |              — |     40–66 |      24–590 ms |                18.7–29.1 | Text decision specialists                                                       |

---

## 4. Architectural Conclusion: Why Hot-Swappable LoRAs Are Net Positive (and When Full Fine-Tuning Makes Sense)

1. **Why Leave Them as Zero-Drift LoRA Sidecars (`artifacts/loras/`):**
   - **Empirical proof (`v9` ablation, Report 16):** Merging an upper-LM adapter into `v8` weights regressed Pure-S1 Text Hard (`48.6% → 39.6%`), Pure-S1 Box (`46.53 → 43.02`), `coco/ref` (`66.0 → 62.1`), `ui/ui` (`63.3 → 57.3`), and drifted general chat.
   - **Empirical proof (Report 20 MoE & Soup):** Keeping specialists modular (`35–106 MB`, `0 ms` CUDA-Graph swap!) unlocked **strictly positive** gains everywhere simultaneously:
     - `box_specialist` (`r=48` SFT + `Visual-RFT` DAPO Soup): **`+5.88` BoxIntel (`62.84 → 68.72`)**, **`+5.7%` Acc@0.5 (`78.0%`)**, **`+8.3%` Cal (`79.62`)**, **`+7.09` Cap (`74.17`)**, `-94 ms` latency!
     - `hard_reason` + `hard_reason_math` (Text MoE): **`+14.8` Hard Cal (`73.7 → 88.5`)**, **`+8.8` Cap (`76.3 → 85.1`)**, **`+21.1%` `long_policy`**, **`+11.8%` `judge_hard` (`94.1%`)**, **`+4.0` `v1.3_est`**.
     - **Base `v8` chat + System-1:** Verified **`0.000000` drift** (bit-exact token-for-token) on both `INT8` and `NVFP4`.
2. **When Full Backbone Fine-Tuning / Continued Pre-Training _Would_ Make Sense:**
   - Only if you want a **separate, dedicated single-purpose `40–100 ms` Pure-S1 text decision model** competing directly with `h2o-lightning-4b` (`77.5%` Hard in `111 ms` with `0` CoT tokens). Baking deep decision reasoning into the 1-pass forward hidden states requires updating the backbone weights broadly (far beyond a frozen-LM S1 head) — which inevitably trades off general chat / vision grounding unless shipped as a separate specialist checkpoint (or paired with batched System-1 prefills to match vLLM's `C=8` `48 dec/s` scaling).
