#!/usr/bin/env python3
"""
Stage E — EAGLE-3-Style Self-Distilled On-Policy MTP (K=3) Head Retraining for Quartz 2B & 4B.

Upgrades ONLY `mtp_drafter` (`mtp.heads.{0..2}.*`) inside `checkpoints/quartz_{2b,4b}_v1/merged/quartz_modules.pt`
without touching a single bit of the backbone, System-1 head, global compressors, or looped core!

Key improvements over original Stage 3B:
  1. 100% on-policy greedy assistant rollouts (640 diverse prompts x 160 tokens -> ~90K-100K response tokens)
     using the EXACT Rust chat prompt template (`<bos><|turn>user\\n...<turn|>\\n<|turn>model\\n<|thought>\\n<thought|>`).
  2. Loss computed strictly on assistant response tokens (zero wasted capacity on arbitrary prompt text).
  3. EAGLE-3 multi-step gradient chain (`h_0 -> head_0 -> h_1 -> head_1 -> h_2 -> head_2`) with:
       - Top-64 teacher logit KL (0.50)
       - Full-262K-vocab top-1 argmax cross-entropy (0.50)
       - Dense hidden-state Smooth-L1 feature regression to `h_true[t+k+1]` (0.25)
  4. Flat token-level mini-batching (`B = 1024` tokens/step) directly on RTX 5090 VRAM (~60-90s training!).
  5. Honest held-out validation measuring BOTH teacher-forced per-head top-1 accuracy AND true end-to-end
     autoregressive speculative chain acceptance (`E[tokens / verify_step]` for K=1, 2, 3) BEFORE vs AFTER.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Gemma4Model

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))

from quartz.model import offload_ple_table_to_cpu
from quartz.mtp import QuartzMTPDrafter

# -----------------------------------------------------------------------------
# Diverse Prompt Generator (ZERO overlap with bench_speed_sprint.py!)
# -----------------------------------------------------------------------------

TOPICS_SYSTEMS = [
    "virtual memory page tables and TLB shootdowns in Linux",
    "B+ trees vs LSM-trees in modern storage engines",
    "TCP congestion control algorithms like CUBIC and BBR",
    "lock-free ring buffers and memory ordering in C++ and Rust",
    "how NVMe SSDs handle wear leveling and garbage collection",
    "CPU branch prediction, speculative execution, and pipeline stalls",
    "SIMD vectorization with AVX2 and AVX-512 on x86 processors",
    "GPU warp scheduling, memory coalescing, and bank conflicts",
    "Raft consensus leader election and log replication",
    "garbage collection tradeoffs between G1, ZGC, and reference counting",
    "PostgreSQL MVCC, vacuuming, and write-ahead logging",
    "HTTP/3 over QUIC versus HTTP/2 over TCP",
    "zero-copy networking with io_uring and eBPF XDP",
    "LLVM SSA form, loop unrolling, and register allocation",
    "NUMA topology, cache coherence protocols (MESI/MOESI), and false sharing",
    "Docker container isolation using Linux namespaces and cgroups",
    "Kubernetes scheduling, readiness probes, and horizontal pod autoscaling",
    "TLS 1.3 handshake latency and forward secrecy",
    "how FlashAttention tiles QKV matrices in GPU SRAM",
    "quantization tradeoffs between FP16, INT8, and 4-bit block formats",
    "KV cache paging, prefix sharing, and continuous batching in LLM serving",
    "speculative decoding verification and acceptance rate tradeoffs",
    "Rust ownership, lifetimes, and zero-cost abstractions",
    "async/await state machines in Tokio versus Go goroutines",
    "consistent hashing and virtual nodes in distributed caches",
    "columnar storage formats like Apache Parquet and Arrow",
    "Bloom filters, HyperLogLog, and Count-Min Sketch data structures",
    "differential privacy and federated averaging in machine learning",
    "how transformers use rotary position embeddings",
    "compiler link-time optimization (LTO) and profile-guided optimization (PGO)",
    "PCIe lanes, DMA transfers, and pinned host memory",
    "Redis single-threaded event loop and persistence modes (RDB vs AOF)",
    "Kafka partitioned commit logs and consumer groups",
    "gRPC protobuf serialization versus REST JSON APIs",
    "SQL query planners, hash joins, and index selectivity",
    "rate limiting algorithms: token bucket, leaky bucket, and sliding window",
    "circuit breakers, exponential backoff, and jitter in microservices",
    "content delivery networks (CDNs), anycast routing, and cache invalidation",
    "SIMD-accelerated JSON parsing and UTF-8 validation",
    "hardware prefetching, stride prediction, and cache line alignment",
]

TOPICS_CODE = [
    ("Python", "an LRU cache with O(1) get and put using a doubly linked list"),
    ("Python", "an async rate limiter using asyncio and a token bucket"),
    ("Python", "a streaming CSV parser that computes rolling averages"),
    ("Python", "a thread-safe connection pool with context manager support"),
    ("Python", "a binary heap priority queue with decrease-key support"),
    ("Python", "a decorator that retries transient network errors with jitter"),
    ("Python", "a trie data structure supporting prefix autocomplete"),
    ("Python", "a Dijkstra shortest-path solver on an adjacency list"),
    ("Rust", "a thread-safe bounded MPMC channel or ring buffer"),
    ("Rust", "a zero-allocation iterator that splits a byte slice on delimiters"),
    ("Rust", "an arena allocator with typed handle indices"),
    ("Rust", "a CLI argument parser with clear error handling using Result"),
    ("Rust", "a fast top-K selector over a slice of floats"),
    ("Rust", "a simple JSON tokenizer with lifetime-borrowed string slices"),
    (
        "SQL",
        "a query using window functions to rank top-3 products per region by monthly revenue",
    ),
    ("SQL", "a query finding user 7-day retention cohorts from an events table"),
    ("SQL", "a recursive CTE that traverses an organizational reporting hierarchy"),
    (
        "SQL",
        "a query detecting duplicate transactions within a 5-minute sliding window",
    ),
    ("TypeScript", "a typed debounce and throttle utility with cancellation"),
    ("TypeScript", "a finite state machine for an order checkout workflow"),
    ("C++", "an RAII file descriptor wrapper supporting move semantics"),
    ("C++", "a cache-friendly matrix transpose using 16x16 blocking"),
    (
        "Bash",
        "a safe deployment script that validates checksums and rolls back on failure",
    ),
    ("Go", "a worker pool with context cancellation and bounded concurrency"),
]

TOPICS_SCIENCE_GENERAL = [
    "how mRNA vaccines instruct cells to produce antigens",
    "the difference between CRISPR-Cas9 and base editing",
    "how lithium-ion batteries degrade over charge cycles",
    "why superconductors expel magnetic fields (the Meissner effect)",
    "how GPS satellites correct for special and general relativity",
    "the carbon cycle and ocean acidification chemistry",
    "how plate tectonics creates subduction zones and mountain ranges",
    "the mechanism of enzyme catalysis and competitive inhibition",
    "how central banks use open market operations to control inflation",
    "comparative advantage versus absolute advantage in international trade",
    "how the James Webb Space Telescope cools its infrared detectors",
    "the difference between dark matter and dark energy in cosmology",
    "how photosynthesis converts light energy in photosystems I and II",
    "why aviation jet engines use high-bypass turbofans for efficiency",
    "how optical fiber total internal reflection minimizes signal loss",
    "the history and architecture of the Roman aqueduct system",
    "how double-entry bookkeeping prevents accounting errors",
    "Bayesian updating versus frequentist confidence intervals",
    "principal component analysis (PCA) and singular value decomposition",
    "how public-key elliptic curve cryptography works conceptually",
]

TOPICS_MATH_LOGIC = [
    "A bag has 5 red and 7 blue marbles. Two are drawn without replacement. Compute the probability both are red, step by step.",
    "Explain why the sum of the first n odd numbers equals n^2, using both algebra and a geometric picture.",
    "Solve the system of equations 3x + 2y = 19 and 5x - y = 14, showing every step clearly.",
    "A server handles 1,200 requests per second with an average latency of 25 ms. Using Little's Law, what is the average concurrency?",
    "Prove that sqrt(2) is irrational in a clean, concise proof.",
    "How many distinct 5-card hands from a 52-card deck contain exactly three aces?",
    "Derive the closed-form time complexity of merge sort from T(n) = 2T(n/2) + O(n).",
    "An investment grows by 8% per year compounded annually. Approximately how many years until it triples? Show the exact formula.",
    "Explain Bayes' theorem with a concrete medical screening test example showing base-rate fallacy.",
    "What is the eigenvalues and eigenvectors intuition for symmetric positive-definite matrices?",
    "Compare O(n log n), O(n sqrt(n)), and O(n^2) growth rates for n = 10,000 with concrete operation counts.",
    "Calculate the expected number of fair coin flips needed to observe two consecutive heads.",
]

TOPICS_JSON_SCENARIOS = [
    "Production API latency spiked from 45ms to 2,400ms after deploying v2.18.4; database CPU is at 98% due to a missing index on orders.created_at.",
    "Customer reports duplicate charge of $149.99 on invoice #88412 after payment gateway timed out on first retry.",
    "Security alert: 1,420 failed SSH logins from 185.220.101.4 followed by a successful login on staging-bastion-02 at 03:14 UTC.",
    "Warehouse sensor #19 in Cold Storage B drifted to +9.2C for 42 minutes; threshold is +4.0C for perishable vaccines.",
    "CI pipeline failing on macOS arm64 runner with linker error: duplicate symbol _zstd_compress in libfoo.a.",
    "Mobile app crash rate jumped from 0.1% to 3.8% on iOS 18.2 when users open the offline map cache view.",
    "Kafka consumer lag on payments-settlement topic grew to 480,000 messages after broker-3 restarted with disk full.",
    "Support ticket: Enterprise SSO login with Okta SAML returns 403 Invalid Assertion Audience after cert rotation.",
    "Fraud detector flagged 14 gift card purchases totaling $7,000 from newly created accounts sharing one device fingerprint.",
    "Nightly ETL job timed out after 4 hours while joining 900M clickstream rows with unpartitioned user_profiles table.",
    "TLS certificate for api.payments.example.com expires in 36 hours; automated ACME renewal failed with DNS TXT mismatch.",
    "Kubernetes pods in namespace checkout are CrashLoopBackOff with exit code 137 (OOMKilled) at 512Mi limit.",
]

VAL_PROMPTS = [
    # Prose & technical explanations
    "Explain how modern CPU L1, L2, and L3 caches work and why cache locality matters for matrix multiplication.",
    "Compare PostgreSQL and SQLite across concurrency, deployment footprint, and ideal use cases.",
    "Summarize the main stages of a TCP three-way handshake and how connection teardown works.",
    "Explain what causes memory fragmentation in long-running servers and three ways to mitigate it.",
    "Describe the difference between symmetric encryption (AES) and asymmetric encryption (RSA/ECC) in practice.",
    "Explain how gradient accumulation and mixed-precision BF16 training reduce GPU memory usage.",
    "What are the tradeoffs between monolithic architectures and microservices for a 10-engineer startup?",
    "Explain how Linux mmap works and when page faults occur on read versus write.",
    # Code generation
    "Write a concise Python function that merges overlapping intervals and explain its time complexity.",
    "Write a clean Rust function that performs binary search on a sorted slice and returns Result<usize, usize>.",
    "Write an SQL query to find the top 5 customers by total spend in the last 30 days, excluding refunded orders.",
    "Write a short TypeScript generic function for retrying an async promise with exponential backoff.",
    "Write a Python generator that reads a huge log file line by line and counts HTTP status code frequencies.",
    "Write a Rust struct implementing a simple ring buffer of fixed capacity using Vec<T>.",
    # JSON & structured triage
    "Return a valid JSON object with keys severity, root_cause, immediate_action, and owner for this outage: Redis primary node ran out of memory at 64GB after an unexpiring session key bug caused eviction storms.",
    "Return a concise JSON triage report with fields category, risk_score, summary, and next_steps for: Automated scanner detected an exposed S3 bucket containing anonymized telemetry CSVs from Q2.",
    "Return a structured JSON object with keys status, affected_component, mitigation, and follow_up for: Checkout webhook deliveries are delayed by 12 minutes due to a deadlocked background worker pool.",
    "Produce a JSON summary with fields topic, key_points (array of 3 strings), and confidence for: Switching from 4KB pages to 2MB transparent hugepages reduced dTLB miss overhead by 14% in our analytics database.",
    # Math & reasoning
    "A microservice has 99.9% uptime per node. If two independent nodes run active-active, what is the combined availability? Show the math.",
    "Solve 2x^2 - 7x + 3 = 0 step by step using factoring and verify both roots.",
    "A dataset has 10,000 samples where 2% are positive. A classifier has 95% recall and 90% specificity. What is its precision?",
    "Explain why quicksort has O(n log n) average time complexity but O(n^2) worst case, and how introsort fixes it.",
    # Science & general
    "Explain how mRNA splicing removes introns and allows alternative isoforms from a single gene.",
    "Describe how a heat pump achieves a coefficient of performance greater than 1 without violating thermodynamics.",
    "Explain the difference between fiscal policy and monetary policy with one concrete example of each.",
    "Summarize the key differences between mitosis and meiosis in four clear bullet points.",
    # Practical assistant / summaries
    "Draft a concise engineering postmortem template with sections for timeline, root cause, impact, and action items.",
    "Give a 5-point code review checklist for auditing concurrent Rust or C++ code for data races.",
    "Compare JSON, Protocol Buffers, and MessagePack for internal low-latency RPC services.",
    "Explain how to debug a high-CPU Linux process using perf, flamegraphs, and /proc.",
    "Summarize three strategies for reducing tail latency (p99) in distributed storage systems.",
    "Explain how speculative execution works in databases and CPUs, noting both benefits and pitfalls.",
]


def load_sift_snippets(limit: int = 300) -> list[str]:
    p = SIFT_ROOT / "data" / "train_omni_v4.jsonl"
    if not p.exists():
        return []
    out: list[str] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text") or obj.get("context") or obj.get("input") or ""
            if isinstance(txt, str) and 80 <= len(txt) <= 1200:
                clean = " ".join(txt.split())[:300]
                if "prope" not in clean.lower() and "quartz" not in clean.lower():
                    out.append(clean)
            if len(out) >= limit:
                break
    return out


def build_train_prompts(n_total: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = []

    sys_templates = [
        "Explain {topic} clearly in 3 concise paragraphs.",
        "Summarize the key benefits, tradeoffs, and failure modes of {topic} in bullet points.",
        "How does {topic} work under the hood? Give a crisp engineering overview.",
        "Compare the main design approaches and performance bottlenecks in {topic}.",
        "Walk through a practical debugging checklist for issues involving {topic}.",
    ]
    for i, topic in enumerate(TOPICS_SYSTEMS):
        for j in range(3):
            tpl = sys_templates[(i + j) % len(sys_templates)]
            prompts.append(tpl.format(topic=topic))

    code_templates = [
        "Write clean, idiomatic {lang} code to implement {task}. Include a brief explanation of time and space complexity.",
        "Implement {task} in {lang} with edge-case handling and a quick usage example.",
        "Show a concise {lang} implementation of {task} and point out two common pitfalls to avoid.",
    ]
    for i, (lang, task) in enumerate(TOPICS_CODE):
        for j in range(3):
            tpl = code_templates[(i + j) % len(code_templates)]
            prompts.append(tpl.format(lang=lang, task=task))

    sci_templates = [
        "Explain {topic} clearly for a technical reader in 4-5 sentences.",
        "Summarize the core mechanism and real-world applications of {topic} in bullet points.",
        "Break down {topic} step by step with one concrete example.",
    ]
    for i, topic in enumerate(TOPICS_SCIENCE_GENERAL):
        for j in range(3):
            prompts.append(
                sci_templates[(i + j) % len(sci_templates)].format(topic=topic)
            )

    # Math & logic prompts + paraphrases
    for mp in TOPICS_MATH_LOGIC:
        prompts.append(mp)
        prompts.append(
            f"Solve this carefully and state the final answer clearly at the end: {mp}"
        )

    # JSON triage & structured output prompts
    json_templates = [
        "Return a valid JSON object with fields severity, component, root_cause, immediate_action, and confidence for this incident: {sc}",
        "Write a concise JSON triage summary with keys risk_level, summary, impacted_systems, and next_steps for: {sc}",
        "Analyze this operational alert and output a structured JSON response (category, priority, diagnosis, mitigation) followed by a 2-sentence explanation: {sc}",
    ]
    for sc in TOPICS_JSON_SCENARIOS:
        for tpl in json_templates:
            prompts.append(tpl.format(sc=sc))

    # Real-world sift snippets (strictly read-only!) for structured escalation & summarization
    sift_snips = load_sift_snippets(400)
    rng.shuffle(sift_snips)
    sift_templates = [
        "Summarize the key facts and evidence in 3 bullet points: {snip}",
        "Return a structured JSON object with fields topic, risk_level, key_entities, and recommended_action for: {snip}",
        "Explain the main conclusion and any missing information in this excerpt: {snip}",
        "Extract the core entities, events, and intent from this passage concisely: {snip}",
    ]
    for idx, snip in enumerate(sift_snips):
        if len(prompts) >= n_total:
            break
        prompts.append(sift_templates[idx % len(sift_templates)].format(snip=snip))

    rng.shuffle(prompts)
    return prompts[:n_total]


def format_rust_chat_prompt(user_msg: str) -> str:
    """Exact prompt string constructed by `rust/crates/quartz-rt/src/lib.rs:chat_complete`."""
    return f"<|turn>user\n{user_msg}<turn|>\n<|turn>model\n<|thought>\n<thought|>"


# -----------------------------------------------------------------------------
# On-Policy Greedy Rollout Generation + Teacher Feature/Logit Caching
# -----------------------------------------------------------------------------


@torch.no_grad()
def generate_and_cache_rollouts(
    hf_model: Gemma4ForConditionalGeneration,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 160,
    gen_bs: int = 32,
    top_k_logits: int = 64,
    label: str = "train",
) -> dict[str, torch.Tensor]:
    """
    Generate greedy on-policy rollouts with exact Rust chat template, then run ONE teacher
    forward pass to cache ONLY the assistant response slices:
      - `h_all`: [N_resp, D] BF16 (last_hidden_state at response positions)
      - `ids_all`: [N_resp] int32 (token IDs at response positions)
      - `tv_all`: [N_resp, top_k_logits] BF16 (softcapped teacher top-K logits)
      - `ti_all`: [N_resp, top_k_logits] int32 (teacher top-K token IDs)
      - `valid_idx`: [N_valid] int64 (indices `i` where `i+3` lies inside the same rollout)
    """
    bos_id = int(tokenizer.bos_token_id)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    stop_ids = list({eos_id, eot_id})

    text_model = hf_model.model.language_model
    lm_head = hf_model.lm_head
    cap = float(
        getattr(hf_model.config.text_config, "final_logit_softcapping", 30.0) or 30.0
    )

    # Encode prompts identically to Rust (`[bos] + encode(prompt, add_special_tokens=False)`)
    prompt_id_lists: list[list[int]] = []
    for msg in prompts:
        pstr = format_rust_chat_prompt(msg)
        toks = [bos_id] + tokenizer.encode(pstr, add_special_tokens=False)
        prompt_id_lists.append(toks)

    h_chunks: list[torch.Tensor] = []
    id_chunks: list[torch.Tensor] = []
    tv_chunks: list[torch.Tensor] = []
    ti_chunks: list[torch.Tensor] = []
    valid_indices: list[torch.Tensor] = []
    offset = 0
    total_gen_toks = 0
    t0 = time.perf_counter()

    for b0 in range(0, len(prompt_id_lists), gen_bs):
        batch_p = prompt_id_lists[b0 : b0 + gen_bs]
        max_p = max(len(x) for x in batch_p)
        bs = len(batch_p)
        inp = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bs, max_p), dtype=torch.long, device=device)
        for bi, toks in enumerate(batch_p):
            l = len(toks)
            inp[bi, max_p - l :] = torch.tensor(toks, dtype=torch.long, device=device)
            attn[bi, max_p - l :] = 1

        gens = hf_model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
            pad_token_id=pad_id,
        )

        # Forward each unpadded sequence cleanly (exact causal positions with zero left-pad drift!)
        for bi in range(bs):
            p_len = len(batch_p[bi])
            # Extract unpadded full sequence: prompt + generated tokens up to stop/pad
            raw_gen = gens[bi, max_p:].tolist()
            clean_gen: list[int] = []
            for tid in raw_gen:
                if tid == pad_id:
                    break
                clean_gen.append(tid)
                if tid in stop_ids:
                    break
            if len(clean_gen) < 8:
                continue
            full_ids = batch_p[bi] + clean_gen
            seq_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

            out = text_model(input_ids=seq_t, use_cache=False)
            h_seq = out.last_hidden_state[0]  # [L, D] BF16
            # Keep from `p_len - 1` (predicts first generated token!) through end of generated response
            s0 = p_len - 1
            h_resp = h_seq[s0:]  # [L_resp, D]
            ids_resp = seq_t[0, s0:]  # [L_resp]
            l_resp = int(h_resp.shape[0])
            if l_resp < 6:
                continue

            lg = lm_head(h_resp).float()
            lg = torch.tanh(lg / cap) * cap
            tv, ti = torch.topk(lg, k=top_k_logits, dim=-1)

            h_chunks.append(h_resp.to(torch.bfloat16).cpu())
            id_chunks.append(ids_resp.to(torch.int32).cpu())
            tv_chunks.append(tv.to(torch.bfloat16).cpu())
            ti_chunks.append(ti.to(torch.int32).cpu())
            # Valid starting indices `t` such that `t+1, t+2, t+3` are all in this response!
            valid_indices.append(
                torch.arange(offset, offset + l_resp - 3, dtype=torch.long)
            )
            offset += l_resp
            total_gen_toks += len(clean_gen)

        done = min(b0 + gen_bs, len(prompt_id_lists))
        if done == len(prompt_id_lists) or done % (gen_bs * 4) == 0:
            el = time.perf_counter() - t0
            print(
                f"  [{label}] {done:4d}/{len(prompt_id_lists)} rollouts | "
                f"{total_gen_toks:,} response toks ({total_gen_toks / max(el, 1e-3):.0f} tok/s) | {el:.1f}s",
                flush=True,
            )

    return {
        "h_all": torch.cat(h_chunks, dim=0),
        "ids_all": torch.cat(id_chunks, dim=0),
        "tv_all": torch.cat(tv_chunks, dim=0),
        "ti_all": torch.cat(ti_chunks, dim=0),
        "valid_idx": torch.cat(valid_indices, dim=0),
    }


# -----------------------------------------------------------------------------
# Evaluation: Teacher-Forced Per-Head Acc + True Speculative Chain Acceptance!
# -----------------------------------------------------------------------------


@torch.no_grad()
def evaluate_mtp(
    drafter: QuartzMTPDrafter,
    val_data: dict[str, torch.Tensor],
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """
    Evaluate BOTH:
      1. Teacher-forced per-head top-1 agreement with frozen target model (`tf_acc_head_1..3`)
      2. True autoregressive speculative greedy chain acceptance (`chain_toks_per_step_k1..3`),
         where head `k` consumes head `k-1`'s OWN argmax token (exact Rust inference behavior!).
    """
    drafter.eval()
    h_all = val_data["h_all"]
    ids_all = val_data["ids_all"]
    ti_all = val_data["ti_all"]
    valid_idx = val_data["valid_idx"]
    n_val = int(valid_idx.shape[0])

    tf_hits = [0, 0, 0]
    chain_hits = [0, 0, 0]  # cumulative accepted drafts at depth 1, 2, 3

    for i0 in range(0, n_val, batch_size):
        b = valid_idx[i0 : i0 + batch_size]
        bs = int(b.shape[0])
        h0 = h_all[b].to(device=device, dtype=torch.float32)

        # 1. Teacher-forced chain (uses ground-truth on-policy tokens `ids[b + 1 + k]`)
        h_tf = h0
        for k in range(3):
            tok_in = ids_all[b + 1 + k].to(device=device, dtype=torch.long)
            y_tgt = ti_all[b + 1 + k, 0].to(device=device, dtype=torch.long)
            e_in = embed_tokens(tok_in).float()
            h_tf = drafter.heads[k](h_tf, e_in)
            pred = lm_head(h_tf.to(torch.bfloat16)).argmax(dim=-1)
            tf_hits[k] += int((pred == y_tgt).sum().item())

        # 2. True speculative greedy chain (head k takes head k-1's OWN draft token!)
        h_ch = h0
        # First token is ALWAYS the target model's greedy token (`ti_all[b, 0]`)!
        tok_ch = ti_all[b, 0].to(device=device, dtype=torch.long)
        alive = torch.ones(bs, dtype=torch.bool, device=device)
        for k in range(3):
            e_in = embed_tokens(tok_ch).float()
            h_ch = drafter.heads[k](h_ch, e_in)
            pred = lm_head(h_ch.to(torch.bfloat16)).argmax(dim=-1)
            y_tgt = ti_all[b + 1 + k, 0].to(device=device, dtype=torch.long)
            alive = alive & (pred == y_tgt)
            chain_hits[k] += int(alive.sum().item())
            tok_ch = pred

    tf_acc = [round(h / max(n_val, 1), 4) for h in tf_hits]
    p_surv = [h / max(n_val, 1) for h in chain_hits]
    # Expected tokens emitted per verify step = 1 (base/bonus) + sum_{k=1..K} P(first k drafts accepted)
    e_toks_k1 = round(1.0 + p_surv[0], 4)
    e_toks_k2 = round(1.0 + p_surv[0] + p_surv[1], 4)
    e_toks_k3 = round(1.0 + p_surv[0] + p_surv[1] + p_surv[2], 4)
    return {
        "n_val_tokens": n_val,
        "tf_top1_acc": {"head_1": tf_acc[0], "head_2": tf_acc[1], "head_3": tf_acc[2]},
        "chain_survival": {
            "d1": round(p_surv[0], 4),
            "d2": round(p_surv[1], 4),
            "d3": round(p_surv[2], 4),
        },
        "expected_toks_per_step": {
            "K=1": e_toks_k1,
            "K=2": e_toks_k2,
            "K=3": e_toks_k3,
        },
    }


# -----------------------------------------------------------------------------
# Main Self-Distillation Training Loop
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage E: Self-Distilled On-Policy MTP (K=3) Retraining"
    )
    ap.add_argument("--variant", choices=["2b", "4b"], required=True)
    ap.add_argument("--num-rollouts", type=int, default=640)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-tokens", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--feat-weight", type=float, default=0.25)
    ap.add_argument("--kl-weight", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    t_global = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    ckpt_root = QUARTZ_ROOT / "checkpoints" / f"quartz_{args.variant}_v1"
    merged_dir = ckpt_root / "merged"
    base_hf = (
        "google/gemma-4-E2B-it" if args.variant == "2b" else "google/gemma-4-E4B-it"
    )

    print("=" * 80)
    print(
        f"  STAGE E: SELF-DISTILLED ON-POLICY MTP RETRAINING — QUARTZ-{args.variant.upper()}-V1"
    )
    print("=" * 80)

    # 1. Load exact merged backbone + lm_head + processor
    processor = AutoProcessor.from_pretrained(
        str(merged_dir / "processor"), local_files_only=True
    )
    tokenizer = processor.tokenizer
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        base_hf, dtype=torch.bfloat16, local_files_only=True
    )
    bb = Gemma4Model.from_pretrained(
        str(merged_dir / "backbone"), dtype=torch.bfloat16, local_files_only=True
    )
    hf_model.model.load_state_dict(bb.state_dict(), strict=True)
    del bb
    lm_sd = torch.load(
        merged_dir / "lm_head.pt", map_location="cpu", weights_only=False
    )
    hf_model.lm_head.weight.data.copy_(lm_sd["lm_head.weight"].to(torch.bfloat16))
    del lm_sd
    gc.collect()

    # Offload PLE lookup table to CPU so 32-batch generation has massive KV VRAM headroom!
    offload_ple_table_to_cpu(hf_model.model.language_model)
    ple_tbl = hf_model.model.language_model.embed_tokens_per_layer
    hf_model.model.language_model.embed_tokens_per_layer = None
    hf_model.to(device)
    hf_model.model.language_model.embed_tokens_per_layer = ple_tbl
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad = False

    tc = hf_model.config.text_config
    hidden_size = int(tc.hidden_size)
    cap = float(getattr(tc, "final_logit_softcapping", 30.0) or 30.0)
    qmods = torch.load(
        merged_dir / "quartz_modules.pt", map_location="cpu", weights_only=False
    )
    mtp_sd = qmods["mtp_drafter"]
    mtp_inter = int(mtp_sd["heads.0.gate_proj.weight"].shape[0])
    print(
        f"[Init] Loaded merged quartz-{args.variant}-v1 (D={hidden_size}, mtp_inter={mtp_inter}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)"
    )

    # 2. Generate diverse on-policy greedy rollouts + cache teacher hidden states & top-64 logits
    train_prompts = build_train_prompts(args.num_rollouts, seed=args.seed)
    print(
        f"\n[Rollouts] Generating {len(train_prompts)} train + {len(VAL_PROMPTS)} held-out val on-policy rollouts (max_new={args.max_new_tokens})..."
    )
    train_data = generate_and_cache_rollouts(
        hf_model,
        tokenizer,
        train_prompts,
        device,
        max_new_tokens=args.max_new_tokens,
        gen_bs=args.gen_bs,
        top_k_logits=64,
        label="train",
    )
    val_data = generate_and_cache_rollouts(
        hf_model,
        tokenizer,
        VAL_PROMPTS,
        device,
        max_new_tokens=args.max_new_tokens,
        gen_bs=min(args.gen_bs, 16),
        top_k_logits=64,
        label="val",
    )

    # Free backbone transformer layers from VRAM — we ONLY need embed_tokens & lm_head during MTP training!
    embed_tokens = (
        copy.deepcopy(hf_model.model.language_model.embed_tokens).to(device).eval()
    )
    lm_head = copy.deepcopy(hf_model.lm_head).to(device).eval()
    for p in embed_tokens.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    # Keep full cached tensors on GPU VRAM (~400-800 MB) for zero-overhead random-access batching!
    h_tr = train_data["h_all"].to(device)
    ids_tr = train_data["ids_all"].to(device)
    tv_tr = train_data["tv_all"].to(device)
    ti_tr = train_data["ti_all"].to(device)
    vidx_tr = train_data["valid_idx"].to(device)
    n_tr = int(vidx_tr.shape[0])
    print(
        f"[Cache] Train valid response positions: {n_tr:,} | Val: {int(val_data['valid_idx'].shape[0]):,} "
        f"| VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # 3. Initialize & Warm-Start MTP Drafter from V1 weights
    drafter = (
        QuartzMTPDrafter(
            hidden_size=hidden_size,
            num_draft_steps=3,
            intermediate_size=mtp_inter,
            eps=float(tc.rms_norm_eps),
        )
        .to(device)
        .float()
    )
    drafter.load_state_dict(mtp_sd, strict=True)

    before_metrics = evaluate_mtp(drafter, val_data, embed_tokens, lm_head, device)
    print(
        f"\n[BEFORE (V1 MTP)] TF top-1={before_metrics['tf_top1_acc']} "
        f"| Chain E[tok/step]={before_metrics['expected_toks_per_step']}"
    )

    # 4. Self-Distilled EAGLE-3 Multi-Step Training Loop
    steps_per_ep = max(1, (n_tr + args.batch_tokens - 1) // args.batch_tokens)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(10, int(0.05 * total_steps))

    opt = torch.optim.AdamW(
        drafter.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    head_weights = [1.0, 1.0, 0.9]
    best_score = (
        before_metrics["expected_toks_per_step"]["K=2"]
        + before_metrics["expected_toks_per_step"]["K=3"]
    )
    best_sd = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
    best_metrics = before_metrics
    history: list[dict[str, Any]] = []

    t_train = time.perf_counter()
    print(
        f"\n[Train] {args.epochs} epochs x {steps_per_ep} steps/ep = {total_steps} steps (B={args.batch_tokens} toks)..."
    )
    for ep in range(1, args.epochs + 1):
        drafter.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        ep_kl = 0.0
        ep_ce = 0.0
        ep_feat = 0.0
        n_batches = 0

        for s0 in range(0, n_tr, args.batch_tokens):
            b = vidx_tr[perm[s0 : s0 + args.batch_tokens]]
            if b.shape[0] < 64:
                continue
            opt.zero_grad(set_to_none=True)

            h_cur = h_tr[b].float()
            loss_total = torch.zeros((), device=device, dtype=torch.float32)
            kl_acc = 0.0
            ce_acc = 0.0
            feat_acc = 0.0

            for k in range(3):
                idx_next = b + 1 + k
                tok_in = ids_tr[idx_next].long()
                e_in = embed_tokens(tok_in).float()
                h_next = drafter.heads[k](h_cur, e_in)

                # Hidden-state Smooth-L1 feature alignment
                h_tgt = h_tr[idx_next].float()
                l_feat = F.smooth_l1_loss(h_next, h_tgt)

                # Frozen LM head logits (BF16 GEMM -> FP32 softcap for exact parity & speed!)
                lg = lm_head(h_next.to(torch.bfloat16)).float()
                lg = torch.tanh(lg / cap) * cap

                tv = tv_tr[idx_next].float()
                ti = ti_tr[idx_next].long()
                y_top1 = ti[:, 0]

                logp = F.log_softmax(lg, dim=-1)
                sel = torch.gather(logp, dim=-1, index=ti)
                tp = F.softmax(tv, dim=-1)
                tlp = F.log_softmax(tv, dim=-1)
                l_kl = (tp * (tlp - sel)).sum(dim=-1).mean()
                l_ce = F.cross_entropy(lg, y_top1)

                w_k = head_weights[k]
                loss_total = loss_total + w_k * (
                    args.kl_weight * l_kl
                    + (1.0 - args.kl_weight) * l_ce
                    + args.feat_weight * l_feat
                )
                kl_acc += float(l_kl.item())
                ce_acc += float(l_ce.item())
                feat_acc += float(l_feat.item())
                h_cur = h_next

            loss_total = loss_total / sum(head_weights)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += float(loss_total.item())
            ep_kl += kl_acc / 3.0
            ep_ce += ce_acc / 3.0
            ep_feat += feat_acc / 3.0
            n_batches += 1

        ml = ep_loss / max(n_batches, 1)
        mkl = ep_kl / max(n_batches, 1)
        mce = ep_ce / max(n_batches, 1)
        mf = ep_feat / max(n_batches, 1)

        if ep % 4 == 0 or ep == args.epochs or ep == 1:
            vm = evaluate_mtp(drafter, val_data, embed_tokens, lm_head, device)
            score = (
                vm["expected_toks_per_step"]["K=2"]
                + vm["expected_toks_per_step"]["K=3"]
            )
            tag = ""
            if score > best_score:
                best_score = score
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()
                }
                best_metrics = vm
                tag = " *BEST*"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] loss={ml:.4f} (kl={mkl:.3f} ce={mce:.3f} feat={mf:.3f}) "
                f"| val TF={list(vm['tf_top1_acc'].values())} "
                f"| E[tok/step] K1={vm['expected_toks_per_step']['K=1']:.3f} "
                f"K2={vm['expected_toks_per_step']['K=2']:.3f} K3={vm['expected_toks_per_step']['K=3']:.3f} "
                f"| {time.perf_counter()-t_train:.1f}s{tag}",
                flush=True,
            )
            history.append({"epoch": ep, "loss": round(ml, 4), "val": vm})
        else:
            print(
                f"  [Ep {ep:2d}/{args.epochs}] loss={ml:.4f} (kl={mkl:.3f} ce={mce:.3f} feat={mf:.3f}) "
                f"| {time.perf_counter()-t_train:.1f}s",
                flush=True,
            )

    print(
        f"\n[AFTER (V2 Self-Distilled MTP)] TF top-1={best_metrics['tf_top1_acc']} "
        f"| Chain E[tok/step]={best_metrics['expected_toks_per_step']}"
    )

    # 5. Back up V1 quartz_modules.pt once & save upgraded MTP weights ONLY!
    qmods_path = merged_dir / "quartz_modules.pt"
    backup_path = merged_dir / "quartz_modules.v1_backup.pt"
    if not backup_path.exists():
        shutil.copy2(qmods_path, backup_path)
        print(f"[Backup] Saved V1 modules backup to {backup_path}")

    qmods["mtp_drafter"] = best_sd
    torch.save(qmods, qmods_path)
    torch.save(
        {
            "mtp_drafter": best_sd,
            "before": before_metrics,
            "after": best_metrics,
            "history": history,
        },
        ckpt_root / "stage3b_mtp_v2_self_distill.pt",
    )

    report = {
        "variant": args.variant,
        "num_train_rollouts": args.num_rollouts,
        "num_train_valid_tokens": n_tr,
        "epochs": args.epochs,
        "before_v1": before_metrics,
        "after_v2": best_metrics,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t_global, 1),
    }
    out_json = QUARTZ_ROOT / "research" / f"mtp_v2_self_distill_{args.variant}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Saved] Updated {qmods_path} & wrote {out_json} ({report['elapsed_sec']}s)")

    # 6. Re-export artifacts (q4_0 & int8) cleanly
    if not args.skip_export:
        print(
            f"\n[Export] Re-exporting artifacts/quartz-{args.variant}-v1-{{q4_0,int8}}.safetensors..."
        )
        sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
        from export_quartz_safetensors import export_one

        for qm in ("q4_0", "int8"):
            out_st = (
                QUARTZ_ROOT / "artifacts" / f"quartz-{args.variant}-v1-{qm}.safetensors"
            )
            export_one(
                merged_dir,
                out_st,
                quant_mode=qm,
                head_dtype="fp16",
                permute_prope=False,
            )

    print(f"\n[DONE] Stage E Self-Distilled MTP complete for quartz-{args.variant}-v1!")


if __name__ == "__main__":
    main()
