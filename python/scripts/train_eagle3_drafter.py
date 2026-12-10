#!/usr/bin/env python3
"""
V3 Stage 2 — True EAGLE-3 (1-Layer Recurrent Causal GQA Attention + 3-Layer Feature Fusion) Drafter Training.

Trains a single compact weight-tied EAGLE-3 layer (`12.6 MB` Q4_0 on 2B / `33.2 MB` Q4_0 on 4B —
100% resident in RTX 5090 96 MB L2 & Threadripper 128 MB L3!) on 800 diverse on-policy greedy rollouts
using exact vectorized 4-step training-time-test attention unrolling.

Appends `eagle3_drafter` cleanly into `checkpoints/quartz_{2b,4b}_v1/merged/quartz_modules.pt`
without modifying a single bit of the backbone, System-1 head, global compressors, looped core,
or existing `mtp_drafter` weights!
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
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from quartz.eagle3 import Eagle3Drafter, build_rope_cos_sin
from quartz.model import offload_ple_table_to_cpu
from train_mtp_self_distill import (
    VAL_PROMPTS,
    build_train_prompts,
    format_rust_chat_prompt,
)


@torch.no_grad()
def generate_and_cache_eagle3_rollouts(
    hf_model: Gemma4ForConditionalGeneration,
    tokenizer,
    prompts: list[str],
    tap_layers: list[int],
    device: torch.device,
    max_new_tokens: int = 160,
    gen_bs: int = 32,
    top_k_logits: int = 64,
    label: str = "train",
) -> list[dict[str, Any]]:
    """
    Generate greedy on-policy rollouts using exact Rust chat template, then run ONE teacher
    forward pass with layer hooks to capture `(h_tap0, h_tap1, h_tap2, h_final, ids, tv, ti, p_len)`.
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

    # Register lightweight hooks on the 3 tap layers
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for li in tap_layers:

        def _mk(idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()

            return _hook

        hooks.append(text_model.layers[li].register_forward_hook(_mk(li)))

    prompt_id_lists = [
        [bos_id]
        + tokenizer.encode(format_rust_chat_prompt(msg), add_special_tokens=False)
        for msg in prompts
    ]

    items: list[dict[str, Any]] = []
    total_gen_toks = 0
    t0 = time.perf_counter()

    try:
        for b0 in range(0, len(prompt_id_lists), gen_bs):
            batch_p = prompt_id_lists[b0 : b0 + gen_bs]
            max_p = max(len(x) for x in batch_p)
            bs = len(batch_p)
            inp = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bs, max_p), dtype=torch.long, device=device)
            for bi, toks in enumerate(batch_p):
                l = len(toks)
                inp[bi, max_p - l :] = torch.tensor(
                    toks, dtype=torch.long, device=device
                )
                attn[bi, max_p - l :] = 1

            # Disable hooks during autoregressive generation!
            for h in hooks:
                h.remove()
            hooks.clear()

            gens = hf_model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=pad_id,
            )

            # Re-enable hooks for single-pass teacher feature + logit capture
            for li in tap_layers:

                def _mk(idx: int):
                    def _hook(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        captured[idx] = h.detach()

                    return _hook

                hooks.append(text_model.layers[li].register_forward_hook(_mk(li)))

            for bi in range(bs):
                p_len = len(batch_p[bi])
                raw_gen = gens[bi, max_p:].tolist()
                clean_gen: list[int] = []
                for tid in raw_gen:
                    if tid == pad_id:
                        break
                    clean_gen.append(tid)
                    if tid in stop_ids:
                        break
                if len(clean_gen) < 10:
                    continue
                full_ids = batch_p[bi] + clean_gen
                seq_t = torch.tensor(
                    full_ids, dtype=torch.long, device=device
                ).unsqueeze(0)
                captured.clear()
                out = text_model(input_ids=seq_t, use_cache=False)
                h_final = out.last_hidden_state[0]  # [L, D] BF16 (post final_norm!)

                # Compute teacher top-K logits ONLY on response tail `[p_len - 1 .. L-1]`
                s0 = p_len - 1
                lg = lm_head(h_final[s0:]).float()
                lg = torch.tanh(lg / cap) * cap
                tv, ti = torch.topk(lg, k=top_k_logits, dim=-1)

                items.append(
                    {
                        "ids": seq_t[0].to(torch.int32).cpu(),
                        "h0": captured[tap_layers[0]][0].to(torch.bfloat16).cpu(),
                        "h1": captured[tap_layers[1]][0].to(torch.bfloat16).cpu(),
                        "h2": captured[tap_layers[2]][0].to(torch.bfloat16).cpu(),
                        "h_final_resp": h_final[s0:].to(torch.bfloat16).cpu(),
                        "tv_resp": tv.to(torch.bfloat16).cpu(),
                        "ti_resp": ti.to(torch.int32).cpu(),
                        "p_len": p_len,
                    }
                )
                total_gen_toks += len(clean_gen)

            done = min(b0 + gen_bs, len(prompt_id_lists))
            if done == len(prompt_id_lists) or done % (gen_bs * 4) == 0:
                el = time.perf_counter() - t0
                print(
                    f"  [{label}] {done:4d}/{len(prompt_id_lists)} rollouts | "
                    f"{total_gen_toks:,} response toks ({total_gen_toks / max(el, 1e-3):.0f} tok/s) | {el:.1f}s",
                    flush=True,
                )
    finally:
        for h in hooks:
            h.remove()

    return items


@torch.no_grad()
def evaluate_eagle3_incremental(
    drafter: Eagle3Drafter,
    val_items: list[dict[str, Any]],
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """
    Exact incremental KV-cached evaluation on held-out validation rollouts measuring:
      1. Teacher-forced top-1 accuracy at depths k=1..4 (`tf_top1_acc`)
      2. True linear speculative chain `E[tok/step]` for K = 1, 2, 3, 4, 5
      3. True **8-node dynamic tree** (`0 -> {1,2}; 1 -> {3,4}; 2 -> {5}; 3 -> {6,7}`) `E[tok/step]`!
      4. True **12-node dynamic tree** (`0 -> {1,2}; 1 -> {3,4}; 2 -> {5,6}; 3 -> {7,8}; 4 -> {9}; 5 -> {10}; 7 -> {11}`) `E[tok/step]`!
    """
    drafter.eval()
    max_len = max(int(it["ids"].shape[0]) for it in val_items) + 16
    cos_all, sin_all = build_rope_cos_sin(
        max_len, drafter.head_dim, drafter.rope_theta, device=device
    )

    tf_hits = [0, 0, 0, 0]
    tf_tot = [0, 0, 0, 0]
    chain_hits = [0, 0, 0, 0, 0]  # depths 1..5
    chain_tot = 0
    tree8_toks_sum = 0
    tree12_toks_sum = 0
    tree_tot = 0

    for it in val_items:
        ids = it["ids"].to(device=device, dtype=torch.long)
        L = int(ids.shape[0])
        p_len = int(it["p_len"])
        h0 = it["h0"].to(device=device, dtype=torch.float32).unsqueeze(0)
        h1 = it["h1"].to(device=device, dtype=torch.float32).unsqueeze(0)
        h2 = it["h2"].to(device=device, dtype=torch.float32).unsqueeze(0)
        ti_resp = it["ti_resp"].to(
            device=device, dtype=torch.long
        )  # [L - (p_len - 1), 64]

        # 1. Fast vectorized TF accuracy (k=1..4)
        outs = drafter.forward_train_unroll(
            h0, h1, h2, ids.unsqueeze(0), embed_tokens, k_steps=4
        )
        s0 = p_len - 1
        for k, h_k in enumerate(outs):
            # h_k[:, i] predicts token after ids[i + 1 + k] -> ti_resp[(i - s0) + 1 + k, 0]
            t_len = int(h_k.shape[1])
            if t_len <= s0:
                continue
            h_sl = h_k[0, s0:]  # [n_r, D]
            n_r = int(h_sl.shape[0])
            y_tgt = ti_resp[1 + k : 1 + k + n_r, 0]
            m = min(n_r, int(y_tgt.shape[0]))
            if m <= 0:
                continue
            pred = lm_head(h_sl[:m].to(torch.bfloat16)).argmax(dim=-1)
            tf_hits[k] += int((pred == y_tgt[:m]).sum().item())
            tf_tot[k] += m

        # 2. Exact incremental KV-cached Linear (K=1..5) + Tree-8 + Tree-12 simulation on response positions
        #    Precompute step-0 K_0, V_0 across whole sequence once!
        h_fused = drafter.fuse_backbone_taps(h0, h1, h2)  # [1, L, D]
        emb_all = embed_tokens(ids).float()  # [L, D]
        x0 = drafter.fusion_proj(
            torch.cat(
                [
                    drafter.h_norm(h_fused[:, :-1]),
                    drafter.e_norm(emb_all[1:].unsqueeze(0)),
                ],
                dim=-1,
            )
        )
        _, k0_all, v0_all = drafter._qkv_prep(x0, cos_all[: L - 1], sin_all[: L - 1])
        k0_all = k0_all[0]  # [KVH, L-1, hd]
        v0_all = v0_all[0]

        # Sample every 4th response position across all 32 val rollouts (~1,200 exact tree evals -> ~1.5s!)
        for t in range(s0, L - 6, 4):
            r_idx = t - s0
            # Ground truth next 5 greedy tokens from target model:
            gt = [int(ti_resp[r_idx + 1 + d, 0].item()) for d in range(5)]
            root_next = int(ti_resp[r_idx, 0].item())  # token fed to step 0!
            kv_k_base = k0_all[:, :t, :]
            kv_v_base = v0_all[:, :t, :]

            # --- Linear chain K=1..5 ---
            h_c = h_fused[0, t : t + 1]
            tok_c = root_next
            kk, vv = kv_k_base, kv_v_base
            alive = True
            for d in range(5):
                e_c = embed_tokens(torch.tensor([tok_c], device=device)).float()
                h_c, kn, vn = drafter.step_single(
                    h_c,
                    e_c,
                    t + d,
                    kk,
                    vv,
                    cos_all[t + d : t + d + 1],
                    sin_all[t + d : t + d + 1],
                )
                kk = torch.cat([kk, kn], dim=1)
                vv = torch.cat([vv, vn], dim=1)
                pred_tok = int(lm_head(h_c.to(torch.bfloat16)).argmax(dim=-1).item())
                if alive and pred_tok == gt[d]:
                    chain_hits[d] += 1
                else:
                    alive = False
                tok_c = pred_tok
            chain_tot += 1

            # --- Exact 8-Node & 12-Node Tree Evaluation ---
            # Step 0 (root -> top-2: n1, n2)
            e0 = embed_tokens(torch.tensor([root_next], device=device)).float()
            h_n0, kn0, vn0 = drafter.step_single(
                h_fused[0, t : t + 1],
                e0,
                t,
                kv_k_base,
                kv_v_base,
                cos_all[t : t + 1],
                sin_all[t : t + 1],
            )
            top2_d1 = torch.topk(
                lm_head(h_n0.to(torch.bfloat16))[0], k=2
            ).indices.tolist()
            n1, n2 = top2_d1[0], top2_d1[1]
            kk0 = torch.cat([kv_k_base, kn0], dim=1)
            vv0 = torch.cat([kv_v_base, vn0], dim=1)

            # Check if depth-1 hits n1 or n2!
            if gt[0] == n1:
                # Expand n1 -> top-2 (n3, n4)
                e1 = embed_tokens(torch.tensor([n1], device=device)).float()
                h_n1, kn1, vn1 = drafter.step_single(
                    h_n0,
                    e1,
                    t + 1,
                    kk0,
                    vv0,
                    cos_all[t + 1 : t + 2],
                    sin_all[t + 1 : t + 2],
                )
                top2_d2 = torch.topk(
                    lm_head(h_n1.to(torch.bfloat16))[0], k=2
                ).indices.tolist()
                n3, n4 = top2_d2[0], top2_d2[1]
                kk1 = torch.cat([kk0, kn1], dim=1)
                vv1 = torch.cat([vv0, vn1], dim=1)
                if gt[1] == n3:
                    # Expand n3 -> top-2 (n6, n7)
                    e3 = embed_tokens(torch.tensor([n3], device=device)).float()
                    h_n3, kn3, vn3 = drafter.step_single(
                        h_n1,
                        e3,
                        t + 2,
                        kk1,
                        vv1,
                        cos_all[t + 2 : t + 3],
                        sin_all[t + 2 : t + 3],
                    )
                    top2_d3 = torch.topk(
                        lm_head(h_n3.to(torch.bfloat16))[0], k=2
                    ).indices.tolist()
                    if gt[2] in top2_d3:
                        tree8_toks_sum += 4  # root + d1 + d2 + d3 accepted!
                        # Tree-12 also expands top-1 of n6 (node 11) to depth 4!
                        if gt[2] == top2_d3[0]:
                            e6 = embed_tokens(
                                torch.tensor([top2_d3[0]], device=device)
                            ).float()
                            kk3 = torch.cat([kk1, kn3], dim=1)
                            vv3 = torch.cat([vv1, vn3], dim=1)
                            h_n6, _, _ = drafter.step_single(
                                h_n3,
                                e6,
                                t + 3,
                                kk3,
                                vv3,
                                cos_all[t + 3 : t + 4],
                                sin_all[t + 3 : t + 4],
                            )
                            top1_d4 = int(
                                lm_head(h_n6.to(torch.bfloat16)).argmax(dim=-1).item()
                            )
                            tree12_toks_sum += 5 if gt[3] == top1_d4 else 4
                        else:
                            tree12_toks_sum += 4
                    else:
                        tree8_toks_sum += 3
                        tree12_toks_sum += 3
                elif gt[1] == n4:
                    tree8_toks_sum += 3
                    # Tree-12 also expands n4 -> top-1 (node 9)!
                    e4 = embed_tokens(torch.tensor([n4], device=device)).float()
                    h_n4, _, _ = drafter.step_single(
                        h_n1,
                        e4,
                        t + 2,
                        kk1,
                        vv1,
                        cos_all[t + 2 : t + 3],
                        sin_all[t + 2 : t + 3],
                    )
                    top1_n9 = int(
                        lm_head(h_n4.to(torch.bfloat16)).argmax(dim=-1).item()
                    )
                    tree12_toks_sum += 4 if gt[2] == top1_n9 else 3
                else:
                    tree8_toks_sum += 2
                    tree12_toks_sum += 2
            elif gt[0] == n2:
                # Expand n2 -> top-2 (n5 in tree8, n5+n6 in tree12)
                e2 = embed_tokens(torch.tensor([n2], device=device)).float()
                h_n2, kn2, vn2 = drafter.step_single(
                    h_n0,
                    e2,
                    t + 1,
                    kk0,
                    vv0,
                    cos_all[t + 1 : t + 2],
                    sin_all[t + 1 : t + 2],
                )
                top2_n2 = torch.topk(
                    lm_head(h_n2.to(torch.bfloat16))[0], k=2
                ).indices.tolist()
                if gt[1] == top2_n2[0]:
                    tree8_toks_sum += 3
                    # Tree-12 expands n5 -> top-1 (node 10)
                    kk2 = torch.cat([kk0, kn2], dim=1)
                    vv2 = torch.cat([vv0, vn2], dim=1)
                    e5 = embed_tokens(torch.tensor([top2_n2[0]], device=device)).float()
                    h_n5, _, _ = drafter.step_single(
                        h_n2,
                        e5,
                        t + 2,
                        kk2,
                        vv2,
                        cos_all[t + 2 : t + 3],
                        sin_all[t + 2 : t + 3],
                    )
                    top1_n10 = int(
                        lm_head(h_n5.to(torch.bfloat16)).argmax(dim=-1).item()
                    )
                    tree12_toks_sum += 4 if gt[2] == top1_n10 else 3
                elif gt[1] == top2_n2[1]:
                    tree8_toks_sum += 2
                    tree12_toks_sum += 3
                else:
                    tree8_toks_sum += 2
                    tree12_toks_sum += 2
            else:
                tree8_toks_sum += 1
                tree12_toks_sum += 1
            tree_tot += 1

    tf_acc = {f"d{k+1}": round(tf_hits[k] / max(tf_tot[k], 1), 4) for k in range(4)}
    p_ch = [h / max(chain_tot, 1) for h in chain_hits]
    e_lin = {f"K={k}": round(1.0 + sum(p_ch[:k]), 4) for k in range(1, 6)}
    return {
        "n_eval_positions": tree_tot,
        "tf_top1_acc": tf_acc,
        "linear_chain_e_toks": e_lin,
        "tree8_e_toks": round(tree8_toks_sum / max(tree_tot, 1), 4),
        "tree12_e_toks": round(tree12_toks_sum / max(tree_tot, 1), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="V3 Stage 2: EAGLE-3 Recurrent Attention Drafter Training"
    )
    ap.add_argument("--variant", choices=["2b", "4b"], required=True)
    ap.add_argument("--num-rollouts", type=int, default=800)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-seqs", type=int, default=8)
    ap.add_argument("--k-unroll", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--feat-weight", type=float, default=0.20)
    ap.add_argument("--kl-weight", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=2026)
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
        f"  V3 STAGE 2: EAGLE-3 RECURRENT ATTENTION DRAFTER — QUARTZ-{args.variant.upper()}-V1"
    )
    print("=" * 80)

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
    num_layers = int(tc.num_hidden_layers)
    cap = float(getattr(tc, "final_logit_softcapping", 30.0) or 30.0)
    tap_layers = [num_layers // 3, (2 * num_layers) // 3, num_layers - 1]
    print(
        f"[Init] quartz-{args.variant}-v1 (layers={num_layers}, D={hidden_size}, tap_layers={tap_layers}, "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)"
    )

    # 1. Generate & cache rollouts with 3-layer feature taps!
    train_prompts = build_train_prompts(args.num_rollouts, seed=args.seed)
    print(
        f"\n[Rollouts] Generating {len(train_prompts)} train + {len(VAL_PROMPTS)} held-out val rollouts..."
    )
    train_items = generate_and_cache_eagle3_rollouts(
        hf_model,
        tokenizer,
        train_prompts,
        tap_layers,
        device,
        max_new_tokens=args.max_new_tokens,
        gen_bs=args.gen_bs,
        top_k_logits=64,
        label="train",
    )
    val_items = generate_and_cache_eagle3_rollouts(
        hf_model,
        tokenizer,
        VAL_PROMPTS,
        tap_layers,
        device,
        max_new_tokens=args.max_new_tokens,
        gen_bs=min(args.gen_bs, 16),
        top_k_logits=64,
        label="val",
    )

    # Free backbone layers from VRAM — keep ONLY embed_tokens & lm_head!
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

    # 2. Initialize Eagle3Drafter (1 compact weight-tied GQA attention + GeGLU layer!)
    drafter = (
        Eagle3Drafter(
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_theta=10000.0,
            eps=float(tc.rms_norm_eps),
        )
        .to(device)
        .float()
    )
    n_params = sum(p.numel() for p in drafter.parameters())
    print(
        f"[Eagle3] Initialized Eagle3Drafter ({n_params/1e6:.2f}M params total; ~{n_params*4.5/8/1e6:.1f} MB Q4_0)"
    )

    # 3. Training Loop (length-sorted micro-batching to minimize padding!)
    steps_per_ep = max(1, (len(train_items) + args.batch_seqs - 1) // args.batch_seqs)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(10, int(0.06 * total_steps))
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
    step_weights = [1.0, 1.0, 0.9, 0.8][: args.k_unroll]
    best_score = 0.0
    best_sd = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    t_train = time.perf_counter()
    print(
        f"\n[Train] {args.epochs} epochs x {steps_per_ep} steps/ep (B={args.batch_seqs} seqs, K={args.k_unroll} unroll)..."
    )
    for ep in range(1, args.epochs + 1):
        drafter.train()
        # Mild length bucketing with randomness: sort by length + noise so padding waste is < 5%!
        order = sorted(
            range(len(train_items)),
            key=lambda i: int(train_items[i]["ids"].shape[0]) + random.randint(-24, 24),
        )
        # Shuffle batch order!
        batches = [
            order[i : i + args.batch_seqs]
            for i in range(0, len(order), args.batch_seqs)
        ]
        random.shuffle(batches)

        ep_loss = ep_kl = ep_ce = ep_feat = 0.0
        n_b = 0
        for b_idxs in batches:
            bs = len(b_idxs)
            lens = [int(train_items[i]["ids"].shape[0]) for i in b_idxs]
            max_l = max(lens)

            ids_b = torch.zeros((bs, max_l), dtype=torch.long, device=device)
            h0_b = torch.zeros(
                (bs, max_l, hidden_size), dtype=torch.float32, device=device
            )
            h1_b = torch.zeros(
                (bs, max_l, hidden_size), dtype=torch.float32, device=device
            )
            h2_b = torch.zeros(
                (bs, max_l, hidden_size), dtype=torch.float32, device=device
            )
            for bi, idx in enumerate(b_idxs):
                l = lens[bi]
                it = train_items[idx]
                ids_b[bi, :l] = it["ids"].to(device=device, dtype=torch.long)
                h0_b[bi, :l] = it["h0"].to(device=device, dtype=torch.float32)
                h1_b[bi, :l] = it["h1"].to(device=device, dtype=torch.float32)
                h2_b[bi, :l] = it["h2"].to(device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            outs = drafter.forward_train_unroll(
                h0_b, h1_b, h2_b, ids_b, embed_tokens, k_steps=args.k_unroll
            )

            loss_total = torch.zeros((), device=device, dtype=torch.float32)
            kl_sum = ce_sum = feat_sum = 0.0
            valid_k = 0

            for k, h_k in enumerate(outs):
                # Gather ONLY valid assistant response positions across batch (zero padded lm_head work!)
                h_list, hf_list, tv_list, ti_list = [], [], [], []
                for bi, idx in enumerate(b_idxs):
                    it = train_items[idx]
                    p_len = int(it["p_len"])
                    l = lens[bi]
                    s0 = p_len - 1
                    n_resp = l - s0
                    # Position `i` in `h_k` predicts target at `r = (i - s0) + 1 + k`
                    m = n_resp - 1 - k
                    if m <= 0:
                        continue
                    h_list.append(h_k[bi, s0 : s0 + m])
                    hf_list.append(
                        it["h_final_resp"][1 + k : 1 + k + m].to(
                            device=device, dtype=torch.float32
                        )
                    )
                    tv_list.append(
                        it["tv_resp"][1 + k : 1 + k + m].to(
                            device=device, dtype=torch.float32
                        )
                    )
                    ti_list.append(
                        it["ti_resp"][1 + k : 1 + k + m].to(
                            device=device, dtype=torch.long
                        )
                    )
                if not h_list:
                    continue

                h_flat = torch.cat(h_list, dim=0)
                hf_flat = torch.cat(hf_list, dim=0)
                tv_flat = torch.cat(tv_list, dim=0)
                ti_flat = torch.cat(ti_list, dim=0)

                l_feat = F.smooth_l1_loss(h_flat, hf_flat)
                lg = lm_head(h_flat.to(torch.bfloat16)).float()
                lg = torch.tanh(lg / cap) * cap

                logp = F.log_softmax(lg, dim=-1)
                sel = torch.gather(logp, dim=-1, index=ti_flat)
                tp = F.softmax(tv_flat, dim=-1)
                tlp = F.log_softmax(tv_flat, dim=-1)
                l_kl = (tp * (tlp - sel)).sum(dim=-1).mean()
                l_ce = F.cross_entropy(lg, ti_flat[:, 0])

                wk = step_weights[k]
                loss_total = loss_total + wk * (
                    args.kl_weight * l_kl
                    + (1.0 - args.kl_weight) * l_ce
                    + args.feat_weight * l_feat
                )
                kl_sum += float(l_kl.item())
                ce_sum += float(l_ce.item())
                feat_sum += float(l_feat.item())
                valid_k += 1

            if valid_k == 0:
                continue
            loss_total = loss_total / sum(step_weights[:valid_k])
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += float(loss_total.item())
            ep_kl += kl_sum / valid_k
            ep_ce += ce_sum / valid_k
            ep_feat += feat_sum / valid_k
            n_b += 1

        ml = ep_loss / max(n_b, 1)
        mkl = ep_kl / max(n_b, 1)
        mce = ep_ce / max(n_b, 1)
        mf = ep_feat / max(n_b, 1)

        if ep % 4 == 0 or ep == 1 or ep == args.epochs:
            vm = evaluate_eagle3_incremental(
                drafter, val_items, embed_tokens, lm_head, device
            )
            score = vm["tree8_e_toks"] + vm["linear_chain_e_toks"]["K=4"]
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
                f"| TF={list(vm['tf_top1_acc'].values())} "
                f"| Lin(K3={vm['linear_chain_e_toks']['K=3']:.3f}, K4={vm['linear_chain_e_toks']['K=4']:.3f}, K5={vm['linear_chain_e_toks']['K=5']:.3f}) "
                f"| Tree8={vm['tree8_e_toks']:.3f} Tree12={vm['tree12_e_toks']:.3f} "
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

    assert best_sd is not None
    print(f"\n[BEST EAGLE-3] {json.dumps(best_metrics, indent=2)}")

    # 4. Append `eagle3_drafter` + `eagle3_config` cleanly into `quartz_modules.pt`!
    qmods_path = merged_dir / "quartz_modules.pt"
    qmods = torch.load(qmods_path, map_location="cpu", weights_only=False)
    eagle3_cfg = {
        "tap_layers": tap_layers,
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_heads": 8,
        "num_kv_heads": 2,
        "head_dim": 128,
        "rope_theta": 10000.0,
    }
    qmods["eagle3_drafter"] = best_sd
    qmods["eagle3_config"] = eagle3_cfg
    torch.save(qmods, qmods_path)
    torch.save(
        {
            "eagle3_drafter": best_sd,
            "eagle3_config": eagle3_cfg,
            "best_metrics": best_metrics,
            "history": history,
        },
        ckpt_root / "stage3c_eagle3.pt",
    )

    report = {
        "variant": args.variant,
        "eagle3_config": eagle3_cfg,
        "num_params": n_params,
        "num_train_rollouts": len(train_items),
        "epochs": args.epochs,
        "best_metrics": best_metrics,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t_global, 1),
    }
    out_json = QUARTZ_ROOT / "research" / f"eagle3_v3_{args.variant}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Saved] Appended eagle3_drafter to {qmods_path} & wrote {out_json} ({report['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
