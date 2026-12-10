#!/usr/bin/env python3
"""
Experiment 1: Zero-Shot p-RoPE Unrotated Content Routing Probe on Real `google/gemma-4-E4B-it`.

Tests the central architectural thesis of SPEC.md §2.3 directly on frozen pretrained E4B weights
(zero training, alpha_cmp = 0):
  1. Unrotated 75% p-RoPE block mean-pooling (`[64:256] U [320:512]`, exact `rotate_half` layout)
  2. Naive contiguous `[128:512]` slice (measuring the real cost of missing Gemma 4's `rotate_half` trap!)
  3. Post-RoPE full 512-dim block mean-pooling (measuring phase cancellation from averaging rotated dims)
  4. Post-RoPE 25% rotated-only block mean-pooling (ablation isolating positional phase washout)

Evaluates across context lengths (2K, 4K, 8K, 16K) and needle depths (10%, 30%, 50%, 70%, 90%)
using real `../sift/data/val_omni_v4.jsonl` text documents as distractors and synthetic + real
passkey/fact needles, logging Recall@k (k=4, 8, 16, 32), MRR, exact attention mass captured,
and key-norm phase-cancellation retention across all 7 global layers (5, 11, 17, 23, 29, 35, 41).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quartz.attention import (
    apply_lazy_prope,
    extract_rotated_prope,
    extract_unrotated_prope,
)
from quartz.model import offload_ple_table_to_cpu


def load_distractor_pool(sift_val_path: Path, max_docs: int = 800) -> list[str]:
    docs: list[str] = []
    with sift_val_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            txt = (row.get("text") or "").strip()
            if len(txt) >= 120:
                docs.append(txt)
            if len(docs) >= max_docs:
                break
    return docs


NEEDLES = [
    (
        "INTERNAL AUDIT RECORD #7741: The emergency failover datacenter vault code for Project Helios is AMBER-9482-QUARTZ and the lead incident commander is Dr. Elena Vance.",
        "Question: What is the emergency failover datacenter vault code for Project Helios and who is the lead incident commander?\nAnswer:",
    ),
    (
        "SHIPPING MANIFEST UPDATE: Container #CX-4092 bound for Rotterdam contains 14,500 lithium-iron battery modules inspected by Harbor Customs Officer Marcus Lindholm on Tuesday.",
        "Question: What does container #CX-4092 contain and who inspected it?\nAnswer:",
    ),
    (
        "CLINICAL TRIAL MEMO 19B: Cohort Delta-7 achieved a 94.3% biomarker response rate at dosage 12.5mg under protocol supervision by Dr. Priya Nair in Zurich.",
        "Question: What biomarker response rate did Cohort Delta-7 achieve and who supervised the protocol?\nAnswer:",
    ),
    (
        "TREASURY WIRE LOG: Settlement reference TW-88301 transferred 4.28 million Swiss francs to Meridian Aerospace escrow account ending in 6619 on April 14.",
        "Question: How much was transferred in settlement reference TW-88301 and to which company?\nAnswer:",
    ),
    (
        "OBSERVATORY TELEMETRY NOTE: Exoplanet candidate KIC-90412b exhibited an orbital period of 18.74 days with an atmospheric methane spike confirmed by Telescope Array North.",
        "Question: What orbital period did exoplanet candidate KIC-90412b exhibit and which array confirmed the methane spike?\nAnswer:",
    ),
]


def build_needle_haystack(
    tokenizer,
    distractors: list[str],
    target_ctx_tokens: int,
    depth_frac: float,
    needle_text: str,
    query_text: str,
    rng: random.Random,
    block_size: int = 64,
) -> tuple[list[int], int, int, int, list[int]]:
    """
    Build `[BOS] + haystack_prefix + needle + haystack_suffix + query` with exact needle token span
    and gold block IDs.
    """
    needle_ids = tokenizer.encode(
        "\n\n" + needle_text + "\n\n", add_special_tokens=False
    )
    query_ids = tokenizer.encode("\n\n" + query_text, add_special_tokens=False)

    filler_budget = max(block_size * 2, target_ctx_tokens - len(needle_ids))
    pre_budget = int(filler_budget * depth_frac)
    post_budget = max(block_size, filler_budget - pre_budget)

    def make_filler(budget: int) -> list[int]:
        ids: list[int] = []
        while len(ids) < budget:
            doc = distractors[rng.randrange(len(distractors))]
            ids.extend(tokenizer.encode(doc + "\n\n", add_special_tokens=False))
        return ids[:budget]

    pre_ids = make_filler(pre_budget)
    post_ids = make_filler(post_budget)

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    ctx_ids = bos + pre_ids + needle_ids + post_ids
    # Align context to multiple of block_size for clean block statistics
    rem = len(ctx_ids) % block_size
    if rem != 0:
        ctx_ids.extend(make_filler(block_size - rem))

    needle_start = len(bos) + len(pre_ids)
    needle_end = needle_start + len(needle_ids)
    ctx_len = len(ctx_ids)

    gold_blocks = sorted(
        set(range(needle_start // block_size, (needle_end - 1) // block_size + 1))
    )
    full_ids = ctx_ids + query_ids
    return full_ids, ctx_len, needle_start, needle_end, gold_blocks


@torch.no_grad()
def run_probe() -> None:
    t_start = time.time()
    checkpoint = "google/gemma-4-E4B-it"
    sift_val = Path(__file__).resolve().parents[3] / "sift/data/val_omni_v4.jsonl"
    out_json = Path(
        "research/probe_prope_routing_results.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading tokenizer & {checkpoint} (text decoder on CUDA, 5.6 GB PLE table on CPU)..."
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    )
    model.eval()
    tm = model.model.language_model
    # Free unused multimodal towers & lm_head; keep 5.6 GB PLE table on CPU so peak VRAM stays < 7.5 GB!
    del model.model.vision_tower, model.model.audio_tower, model.lm_head
    offload_ple_table_to_cpu(tm)
    # Move layers + norms + projections to CUDA while keeping embed_tokens_per_layer on CPU
    ple_tbl = tm.embed_tokens_per_layer
    tm.embed_tokens_per_layer = None
    tm.to("cuda")
    tm.embed_tokens_per_layer = ple_tbl
    cfg = tm.config
    print(f"CUDA allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    global_layers = [
        i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"
    ]
    unique_global = [
        i
        for i in global_layers
        if not getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False)
    ]
    donor_global = unique_global[-1]
    print(
        f"Global layers: {global_layers} | Unique KV global layers: {unique_global} | Donor: {donor_global}"
    )

    distractors = load_distractor_pool(sift_val)
    print(f"Loaded {len(distractors)} real distractor documents from {sift_val.name}")

    # Capture ONLY query-tail Q (`q_post[:, :, ctx_len:, :]`) and K (`k_pre`, `k_post`) on CPU
    # so 16K-token E4B forward passes stay 100% inside 32 GB RTX 5090 VRAM with zero PCIe spill!
    captured: dict[int, dict[str, torch.Tensor]] = {}
    current_ctx_len = [0]
    hooks = []

    def make_hook(layer_idx: int):
        attn = tm.layers[layer_idx].self_attn
        is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
        head_dim = int(attn.head_dim)
        num_heads = int(attn.q_proj.out_features // head_dim)
        num_kv = (
            int(attn.k_proj.out_features // head_dim)
            if not is_shared
            else int(cfg.num_key_value_heads)
        )

        def pre_hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get(
                "position_embeddings", args[1] if len(args) > 1 else None
            )
            cos, sin = pos_emb
            B, L, _ = hs.shape
            c_len = current_ctx_len[0]

            # Project Q ONLY for the query tail `[c_len:]` (tiny: ~25 tokens instead of 16,384!)
            hs_q = hs[:, c_len:, :]
            cos_q = cos[:, c_len:, :]
            sin_q = sin[:, c_len:, :]
            q_pre = module.q_norm(
                module.q_proj(hs_q).view(B, L - c_len, num_heads, head_dim)
            )
            q_post = apply_lazy_prope(
                q_pre, cos_q.unsqueeze(2), sin_q.unsqueeze(2), 0.25
            ).transpose(1, 2)
            entry: dict[str, torch.Tensor] = {"q_post": q_post.detach().cpu()}
            if not is_shared:
                hs_c = hs[:, :c_len, :]
                cos_c = cos[:, :c_len, :]
                sin_c = sin[:, :c_len, :]
                k_pre = module.k_norm(
                    module.k_proj(hs_c).view(B, c_len, num_kv, head_dim)
                ).transpose(1, 2)
                k_post = apply_lazy_prope(
                    k_pre, cos_c.unsqueeze(1), sin_c.unsqueeze(1), 0.25
                )
                entry["k_pre"] = k_pre.detach().cpu()
                entry["k_post"] = k_post.detach().cpu()
            captured[layer_idx] = entry

        return pre_hook

    for li in global_layers:
        hooks.append(
            tm.layers[li].self_attn.register_forward_pre_hook(
                make_hook(li), with_kwargs=True
            )
        )

    block_size = 64
    ctx_lengths = [2048, 4096, 8192, 16384]
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    ks = [4, 8, 16, 32]
    methods = ["unrot_75_exact", "naive_128_512", "post_rope_full", "rot_25_only"]

    results: dict[str, dict] = {
        "checkpoint": checkpoint,
        "block_size": block_size,
        "global_layers": global_layers,
        "unique_global_layers": unique_global,
        "by_length": {},
    }

    rng = random.Random(2026)

    for ctx_len_target in ctx_lengths:
        n_blocks = ctx_len_target // block_size
        agg = {
            m: {
                "recall": {k: [] for k in ks},
                "mrr": [],
                "best_rank": [],
                "attn_mass_captured_k16": [],
                "by_layer_recall_k16": {li: [] for li in global_layers},
                "by_layer_mrr": {li: [] for li in global_layers},
            }
            for m in methods
        }
        norm_retention = {"unrot_75": [], "rot_25": [], "post_rope_full": []}
        prefill_ms_list = []

        for trial_idx, depth in enumerate(depths):
            needle_txt, query_txt = NEEDLES[trial_idx % len(NEEDLES)]
            full_ids, ctx_len, n_start, n_end, gold_blocks = build_needle_haystack(
                tokenizer,
                distractors,
                ctx_len_target,
                depth,
                needle_txt,
                query_txt,
                rng,
                block_size,
            )
            n_blk = ctx_len // block_size
            input_ids = torch.tensor([full_ids], device="cuda", dtype=torch.long)

            captured.clear()
            current_ctx_len[0] = ctx_len
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = tm(input_ids=input_ids, use_cache=False)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            prefill_ms_list.append(prefill_ms)

            # Measure phase-cancellation norm retention on unique global layers
            for li in unique_global:
                k_post = (
                    captured[li]["k_post"][0].to("cuda").float()
                )  # [H_kv, ctx_len, 512]
                H_kv = k_post.shape[0]
                k_blk = k_post.view(H_kv, n_blk, block_size, 512)

                u = extract_unrotated_prope(k_blk, 0.25)
                r = extract_rotated_prope(k_blk, 0.25)
                norm_retention["unrot_75"].append(
                    (
                        u.mean(dim=2).norm(dim=-1)
                        / u.norm(dim=-1).mean(dim=2).clamp(min=1e-6)
                    )
                    .mean()
                    .item()
                )
                norm_retention["rot_25"].append(
                    (
                        r.mean(dim=2).norm(dim=-1)
                        / r.norm(dim=-1).mean(dim=2).clamp(min=1e-6)
                    )
                    .mean()
                    .item()
                )
                norm_retention["post_rope_full"].append(
                    (
                        k_blk.mean(dim=2).norm(dim=-1)
                        / k_blk.norm(dim=-1).mean(dim=2).clamp(min=1e-6)
                    )
                    .mean()
                    .item()
                )

            # Evaluate routing accuracy for each method across all 7 global layers
            for li in global_layers:
                donor = li if li in unique_global else donor_global
                q_all = captured[li]["q_post"][0].to("cuda").float()  # [H, L_q, 512]
                k_pre = (
                    captured[donor]["k_pre"][0].to("cuda").float()
                )  # [H_kv, ctx_len, 512]
                k_post = (
                    captured[donor]["k_post"][0].to("cuda").float()
                )  # [H_kv, ctx_len, 512]

                H, L_q, D = q_all.shape
                H_kv = k_pre.shape[0]
                G = H // H_kv

                # Exact dense attention mass per block (ground-truth oracle target for top-k capture!)
                k_post_rep = (
                    k_post[:, None, :, :]
                    .expand(H_kv, G, ctx_len, D)
                    .reshape(H, ctx_len, D)
                )
                exact_logits = torch.matmul(
                    q_all, k_post_rep.transpose(-2, -1)
                )  # [H, L_q, ctx_len], scale=1.0
                exact_probs = F.softmax(exact_logits, dim=-1)  # [H, L_q, ctx_len]
                exact_blk_mass = (
                    exact_probs.view(H, L_q, n_blk, block_size)
                    .sum(dim=-1)
                    .mean(dim=(0, 1))
                )  # [n_blk]

                # Block-averaged keys for each of the 4 routing methods
                k_pre_blk = k_pre.view(H_kv, n_blk, block_size, D)
                k_post_blk = k_post.view(H_kv, n_blk, block_size, D)

                method_scores: dict[str, torch.Tensor] = {}

                # 1. Exact 75% unrotated p-RoPE (`[64:256] U [320:512]`)
                q_u = extract_unrotated_prope(q_all, 0.25)  # [H, L_q, 384]
                k_u = extract_unrotated_prope(k_pre_blk, 0.25).mean(
                    dim=2
                )  # [H_kv, n_blk, 384]
                k_u_rep = (
                    k_u[:, None, :, :]
                    .expand(H_kv, G, n_blk, 384)
                    .reshape(H, n_blk, 384)
                )
                s_u = (
                    torch.matmul(q_u, k_u_rep.transpose(-2, -1))
                    .max(dim=1)
                    .values.mean(dim=0)
                )  # [n_blk]
                method_scores["unrot_75_exact"] = s_u

                # 2. Naive contiguous `[128:512]` (demonstrating the rotate_half bug!)
                q_n = q_all[..., 128:]
                k_n = k_post_blk[..., 128:].mean(dim=2)
                k_n_rep = (
                    k_n[:, None, :, :]
                    .expand(H_kv, G, n_blk, 384)
                    .reshape(H, n_blk, 384)
                )
                s_n = (
                    torch.matmul(q_n, k_n_rep.transpose(-2, -1))
                    .max(dim=1)
                    .values.mean(dim=0)
                )
                method_scores["naive_128_512"] = s_n

                # 3. Post-RoPE full 512-dim block mean (phase cancellation!)
                k_f = k_post_blk.mean(dim=2)
                k_f_rep = (
                    k_f[:, None, :, :]
                    .expand(H_kv, G, n_blk, 512)
                    .reshape(H, n_blk, 512)
                )
                s_f = (
                    torch.matmul(q_all, k_f_rep.transpose(-2, -1))
                    .max(dim=1)
                    .values.mean(dim=0)
                )
                method_scores["post_rope_full"] = s_f

                # 4. Post-RoPE 25% rotated-only block mean (ablation)
                q_r = extract_rotated_prope(q_all, 0.25)
                k_r = extract_rotated_prope(k_post_blk, 0.25).mean(dim=2)
                k_r_rep = (
                    k_r[:, None, :, :]
                    .expand(H_kv, G, n_blk, 128)
                    .reshape(H, n_blk, 128)
                )
                s_r = (
                    torch.matmul(q_r, k_r_rep.transpose(-2, -1))
                    .max(dim=1)
                    .values.mean(dim=0)
                )
                method_scores["rot_25_only"] = s_r

                for m_name, blk_scores in method_scores.items():
                    ranked = torch.argsort(blk_scores, descending=True).tolist()
                    rank_pos = {bid: r + 1 for r, bid in enumerate(ranked)}
                    best_r = min(rank_pos[gb] for gb in gold_blocks)
                    mrr = 1.0 / best_r
                    agg[m_name]["best_rank"].append(best_r)
                    agg[m_name]["mrr"].append(mrr)
                    agg[m_name]["by_layer_mrr"][li].append(mrr)
                    for k in ks:
                        hit = 1.0 if best_r <= min(k, n_blk) else 0.0
                        agg[m_name]["recall"][k].append(hit)
                        if k == 16:
                            agg[m_name]["by_layer_recall_k16"][li].append(hit)
                    top16 = ranked[: min(16, n_blk)]
                    mass16 = float(exact_blk_mass[top16].sum().item())
                    agg[m_name]["attn_mass_captured_k16"].append(mass16)

            del input_ids
            captured.clear()
            torch.cuda.empty_cache()

        summary_len = {
            "num_blocks": n_blocks,
            "mean_dense_prefill_ms": round(
                sum(prefill_ms_list) / len(prefill_ms_list), 2
            ),
            "norm_retention": {
                k: round(sum(v) / len(v), 4) for k, v in norm_retention.items()
            },
            "methods": {},
        }
        for m_name in methods:
            d_m = agg[m_name]
            summary_len["methods"][m_name] = {
                "recall": {
                    str(k): round(sum(d_m["recall"][k]) / len(d_m["recall"][k]), 4)
                    for k in ks
                },
                "mrr": round(sum(d_m["mrr"]) / len(d_m["mrr"]), 4),
                "mean_best_rank": round(
                    sum(d_m["best_rank"]) / len(d_m["best_rank"]), 2
                ),
                "attn_mass_k16": round(
                    sum(d_m["attn_mass_captured_k16"])
                    / len(d_m["attn_mass_captured_k16"]),
                    4,
                ),
                "by_layer_recall_k16": {
                    str(li): round(sum(vals) / len(vals), 4)
                    for li, vals in d_m["by_layer_recall_k16"].items()
                },
                "by_layer_mrr": {
                    str(li): round(sum(vals) / len(vals), 4)
                    for li, vals in d_m["by_layer_mrr"].items()
                },
            }

        results["by_length"][str(ctx_len_target)] = summary_len
        u_r16 = summary_len["methods"]["unrot_75_exact"]["recall"]["16"]
        f_r16 = summary_len["methods"]["post_rope_full"]["recall"]["16"]
        n_r16 = summary_len["methods"]["naive_128_512"]["recall"]["16"]
        r_r16 = summary_len["methods"]["rot_25_only"]["recall"]["16"]
        print(
            f"[L={ctx_len_target:5d} | N_b={n_blocks:3d} | dense={summary_len['mean_dense_prefill_ms']:6.1f}ms] "
            f"R@16: unrot75={u_r16:.3f} | post_full={f_r16:.3f} | naive128={n_r16:.3f} | rot25={r_r16:.3f} | "
            f"norm_ret(u75={summary_len['norm_retention']['unrot_75']:.3f} vs r25={summary_len['norm_retention']['rot_25']:.3f})"
        )

    for h in hooks:
        h.remove()

    results["elapsed_sec"] = round(time.time() - t_start, 2)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Experiment 1 results -> {out_json}")


if __name__ == "__main__":
    run_probe()
