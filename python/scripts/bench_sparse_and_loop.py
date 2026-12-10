#!/usr/bin/env python3
"""
Experiment 2: Quartz-4B Architecture Verification & Micro-Uptraining Benchmarks on RTX 5090.

Runs four real, reproducible experiments on `google/gemma-4-E4B-it`:
  Part A — Exact Identity Parity:
    Verify `Quartz4BModel` at init (`alpha_cmp=0, gate_scale=0, beta=0`) matches stock HF
    `Gemma4ForConditionalGeneration` in `dense`, `nsa_dual (top_k >= N_b)`, and `T=1..3`.
  Part B — Stage 1 Sparse Global Distillation (Frozen E4B Backbone):
    Distill the 4 unique global BlockCompressors + 7 query gates against Dense E4B logits
    over 4K-token packed real documents, comparing KL divergence & top-1 token agreement
    before vs after distillation for `top_k in {4, 8, 16}` (6.25% to 25% of context!).
  Part C — Stage 2 Gated Loop Multi-Hop Retrofit (T=1 vs T=2 vs T=3):
    Synthetic 2-hop key-value GraphWalks buried in 2K distractors (Hop 1 -> Hop 2 -> Answer),
    training ONLY loop gates (`beta_r, W_loop`) + lightweight core LoRA (`r=8` on layers 17 & 23),
    comparing T=1 vs T=2 vs T=3 answer NLL, exact-match accuracy, and 2nd-hop block discovery!
  Part D — System-2 MTP Speculative Drafter (K=3) Micro-Training & Lossless Speedup:
    Train `QuartzMTPDrafter` on frozen E4B Coda hidden states, then measure per-head acceptance
    rates, mean accepted tokens/step, exact 100% lossless greedy parity, and RTX 5090 speedup!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quartz.blocks import build_typed_blocks
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu
from quartz.mtp import verify_speculative_greedy


def load_texts(path: Path, max_n: int = 1000) -> list[str]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            t = (row.get("text") or "").strip()
            if len(t) >= 120:
                out.append(t)
            if len(out) >= max_n:
                break
    return out


def make_packed_chunks(
    tokenizer, texts: list[str], seq_len: int, n_chunks: int, seed: int = 7
) -> list[torch.LongTensor]:
    rng = random.Random(seed)
    chunks = []
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    for _ in range(n_chunks):
        ids = list(bos)
        while len(ids) < seq_len:
            t = texts[rng.randrange(len(texts))]
            ids.extend(tokenizer.encode(t + "\n\n", add_special_tokens=False))
        chunks.append(torch.tensor([ids[:seq_len]], dtype=torch.long))
    return chunks


# Synthetic 2-hop GraphWalks generator:
# Entity A -> links to Bridge B (at offset 1)
# Bridge B -> holds Secret Code C (at offset 2, far away in distractors)
# Query asks: "What is the secret code for Entity A?"
# Under tight top-k sparsity, Pass 1 finds Block(A -> B), then Pass 2 uses updated hidden state
# carrying "Bridge B" to pull Block(B -> C)!
ENTITIES = [
    "Cobalt",
    "Onyx",
    "Beryl",
    "Topaz",
    "Jasper",
    "Garnet",
    "Zircon",
    "Agate",
    "Mica",
    "Flint",
    "Slate",
    "Basalt",
    "Pumice",
    "Obsidian",
    "Calcite",
    "Dolomite",
]
BRIDGES = [
    "Sector-K9",
    "Vault-M4",
    "Node-R7",
    "Relay-V2",
    "Bay-T5",
    "Dock-P8",
    "Grid-W3",
    "Wing-H6",
    "Arch-D1",
    "Deck-L0",
    "Core-F8",
    "Gate-N3",
]
CODES = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]


def make_two_hop_sample(
    tokenizer,
    distractors: list[str],
    target_ctx: int,
    rng: random.Random,
) -> tuple[torch.LongTensor, int, int, list[int], list[int]]:
    ent = rng.choice(ENTITIES)
    br = rng.choice(BRIDGES)
    code = rng.choice(CODES)
    # Add distractor links so the model genuinely must follow the 2-hop chain
    other_ents = [e for e in ENTITIES if e != ent]
    other_brs = [b for b in BRIDGES if b != br]
    other_codes = [c for c in CODES if c != code]

    hop1_txt = f"\n[DIRECTORY] Record for {ent}: assigned relay is {br}.\n"
    hop2_txt = f"\n[VAULT] Assigned relay {br} unlocks clearance token: {code}.\n"
    decoy1 = f"\n[DIRECTORY] Record for {rng.choice(other_ents)}: assigned relay is {rng.choice(other_brs)}.\n"
    decoy2 = f"\n[VAULT] Assigned relay {rng.choice(other_brs)} unlocks clearance token: {rng.choice(other_codes)}.\n"
    query_txt = f"\nQuestion: Follow the directory and vault records. What is the single-word clearance token for {ent}?\nAnswer:"

    hop1_ids = tokenizer.encode(hop1_txt, add_special_tokens=False)
    hop2_ids = tokenizer.encode(hop2_txt, add_special_tokens=False)
    dec1_ids = tokenizer.encode(decoy1, add_special_tokens=False)
    dec2_ids = tokenizer.encode(decoy2, add_special_tokens=False)
    q_ids = tokenizer.encode(query_txt, add_special_tokens=False)
    ans_id = tokenizer.encode(" " + code, add_special_tokens=False)[0]

    def filler(n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            out.extend(
                tokenizer.encode(
                    distractors[rng.randrange(len(distractors))] + "\n",
                    add_special_tokens=False,
                )
            )
        return out[:n]

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    seg = max(128, (target_ctx - 200) // 4)
    # Place Hop 1 early, decoys in middle, Hop 2 far away (ensuring distinct 64-tok blocks)
    ids = list(bos)
    ids.extend(filler(rng.randint(64, seg)))
    h1_s = len(ids)
    ids.extend(hop1_ids)
    h1_e = len(ids)
    ids.extend(filler(seg))
    ids.extend(dec1_ids)
    ids.extend(filler(seg))
    h2_s = len(ids)
    ids.extend(hop2_ids)
    h2_e = len(ids)
    ids.extend(filler(rng.randint(64, seg)))
    ids.extend(dec2_ids)
    ids.extend(filler(64))

    # Align to 64 tokens before query
    rem = len(ids) % 64
    if rem:
        ids.extend(filler(64 - rem))

    ctx_len = len(ids)
    hop1_blks = sorted(set(range(h1_s // 64, (h1_e - 1) // 64 + 1)))
    hop2_blks = sorted(set(range(h2_s // 64, (h2_e - 1) // 64 + 1)))

    full_ids = ids + q_ids
    return (
        torch.tensor([full_ids], dtype=torch.long),
        ctx_len,
        ans_id,
        hop1_blks,
        hop2_blks,
    )


def main() -> None:
    t_all = time.time()
    checkpoint = "google/gemma-4-E4B-it"
    sift_train = Path(__file__).resolve().parents[3] / "sift/data/train_omni_v4.jsonl"
    sift_val = Path(__file__).resolve().parents[3] / "sift/data/val_omni_v4.jsonl"
    out_json = Path(
        "research/bench_sparse_and_loop_results.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading {checkpoint} into Quartz4BModel on RTX 5090 (5.6 GB PLE table on CPU)..."
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    )
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad = False
    # Offload unused vision/audio towers + 5.6 GB PLE table to CPU so peak VRAM stays < 8 GB!
    del hf_model.model.vision_tower, hf_model.model.audio_tower
    offload_ple_table_to_cpu(hf_model.model.language_model)
    ple_tbl = hf_model.model.language_model.embed_tokens_per_layer
    hf_model.model.language_model.embed_tokens_per_layer = None
    hf_model.to("cuda")
    hf_model.model.language_model.embed_tokens_per_layer = ple_tbl

    qmodel = Quartz4BModel(
        hf_model=hf_model,
        num_ponder_tokens=4,
        max_loops=3,
        default_top_k=16,
        mtp_steps=3,
        mtp_intermediate=2560,
    )
    # Move only newly added Quartz adapters to CUDA (leave PLE table on CPU!)
    qmodel.quartz_global_attns.to("cuda")
    qmodel.looped_core.to("cuda")
    qmodel.ponder_embeds.data = qmodel.ponder_embeds.data.to("cuda")
    qmodel.question_pooler.to("cuda")
    qmodel.option_pooler.to("cuda")
    qmodel.schema_head.to("cuda")
    qmodel.mtp_drafter.to("cuda")
    print(f"CUDA allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    # Keep trainable lightweight Quartz adapters in FP32 for crisp AdamW stability
    for m in qmodel.quartz_global_attns.values():
        if m.compressor is not None:
            m.compressor.float()
        m.query_gate.float()
        m.gate_scale.data = m.gate_scale.data.float()
    qmodel.looped_core.float()
    qmodel.mtp_drafter.to(dtype=torch.bfloat16)

    results: dict = {"checkpoint": checkpoint}

    # =========================================================================
    # PART A: Exact Numerical Identity Parity vs Stock HF Gemma 4 E4B-it
    # =========================================================================
    print("\n=== Part A: Exact Numerical Identity Proof ===")
    prompt = (
        "The quartz-4b architecture extends Gemma 4 E4B with subquadratic p-RoPE sparse global "
        "attention, a zero-initialized looped reasoning core on layers 12 to 23, and dual heads."
    )
    test_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        ref_out = hf_model(input_ids=test_ids, use_cache=False)
        ref_logits = ref_out.logits.float()

        out_dense = qmodel.forward_backbone(
            input_ids=test_ids, regime="dense", num_loops=1
        )
        out_nsa_all = qmodel.forward_backbone(
            input_ids=test_ids, regime="nsa_dual", top_k=64, num_loops=1
        )
        out_loop2 = qmodel.forward_backbone(
            input_ids=test_ids, regime="nsa_dual", top_k=64, num_loops=2
        )
        out_loop3 = qmodel.forward_backbone(
            input_ids=test_ids, regime="nsa_dual", top_k=64, num_loops=3
        )

        diff_dense = float((ref_logits - out_dense.logits.float()).abs().max().item())
        diff_nsa_all = float(
            (ref_logits - out_nsa_all.logits.float()).abs().max().item()
        )
        diff_loop2 = float(
            (out_nsa_all.logits.float() - out_loop2.logits.float()).abs().max().item()
        )
        diff_loop3 = float(
            (out_nsa_all.logits.float() - out_loop3.logits.float()).abs().max().item()
        )
        top1_match_dense = float(
            (ref_logits.argmax(-1) == out_dense.logits.argmax(-1)).float().mean().item()
        )
        top1_match_nsa = float(
            (ref_logits.argmax(-1) == out_nsa_all.logits.argmax(-1))
            .float()
            .mean()
            .item()
        )

    results["part_a_identity"] = {
        "seq_len": int(test_ids.shape[1]),
        "max_abs_diff_dense_vs_hf": diff_dense,
        "max_abs_diff_nsa_all_vs_hf": diff_nsa_all,
        "max_abs_diff_t2_vs_t1_at_init": diff_loop2,
        "max_abs_diff_t3_vs_t1_at_init": diff_loop3,
        "top1_match_dense_vs_hf": top1_match_dense,
        "top1_match_nsa_all_vs_hf": top1_match_nsa,
    }
    print(json.dumps(results["part_a_identity"], indent=2))

    # =========================================================================
    # PART B: Stage 1 Sparse Global Distillation (Frozen E4B Backbone)
    # =========================================================================
    print("\n=== Part B: Stage 1 Sparse Global Distillation (Frozen E4B) ===")
    train_texts = load_texts(sift_train, max_n=600)
    val_texts = load_texts(sift_val, max_n=300)
    # 1024-tok chunks = 16 blocks of 64 tokens -> testing top_k in {2, 4, 8} (12.5% to 50% KV!)
    train_chunks = make_packed_chunks(
        tokenizer, train_texts, seq_len=1024, n_chunks=24, seed=101
    )
    val_chunks = make_packed_chunks(
        tokenizer, val_texts, seq_len=1024, n_chunks=8, seed=202
    )

    @torch.no_grad()
    def eval_sparse_kl(chunks: list[torch.LongTensor], top_ks: list[int]) -> dict:
        out_metrics = {}
        # Precompute dense reference logits on tail 192 tokens (where long-range blocks matter!)
        tail_n = 192
        dense_refs = []
        for ch in chunks:
            ids = ch.to("cuda")
            d_out = qmodel.forward_backbone(input_ids=ids, regime="dense", num_loops=1)
            dense_refs.append(d_out.logits[:, -tail_n:, :].float().cpu())

        for k in top_ks:
            kls, top1s, nlls_sparse, nlls_dense = [], [], [], []
            for ch, ref_l in zip(chunks, dense_refs):
                ids = ch.to("cuda")
                s_out = qmodel.forward_backbone(
                    input_ids=ids, regime="nsa_dual", top_k=k, num_loops=1
                )
                sp_l = s_out.logits[:, -tail_n:, :].float()
                rf_l = ref_l.to("cuda")

                p_ref = F.softmax(rf_l, dim=-1)
                log_p_ref = F.log_softmax(rf_l, dim=-1)
                log_p_sp = F.log_softmax(sp_l, dim=-1)
                kl = (p_ref * (log_p_ref - log_p_sp)).sum(dim=-1).mean().item()
                t1 = (rf_l.argmax(dim=-1) == sp_l.argmax(dim=-1)).float().mean().item()

                tgt = ids[:, -tail_n + 1 :]
                nll_s = F.cross_entropy(
                    sp_l[:, :-1, :].reshape(-1, sp_l.size(-1)), tgt.reshape(-1)
                ).item()
                nll_d = F.cross_entropy(
                    rf_l[:, :-1, :].reshape(-1, rf_l.size(-1)), tgt.reshape(-1)
                ).item()
                kls.append(kl)
                top1s.append(t1)
                nlls_sparse.append(nll_s)
                nlls_dense.append(nll_d)

            out_metrics[str(k)] = {
                "kv_fraction": round(k / 16.0, 3),
                "kl_vs_dense": round(sum(kls) / len(kls), 4),
                "top1_agreement": round(sum(top1s) / len(top1s), 4),
                "sparse_nll": round(sum(nlls_sparse) / len(nlls_sparse), 4),
                "dense_nll": round(sum(nlls_dense) / len(nlls_dense), 4),
                "delta_nll": round(
                    (sum(nlls_sparse) - sum(nlls_dense)) / len(nlls_sparse), 4
                ),
            }
        return out_metrics

    stage1_before = eval_sparse_kl(val_chunks, [2, 4, 8])
    print("Before Stage 1 distillation:", json.dumps(stage1_before, indent=2))

    # Train ONLY BlockCompressor + query_gate + gate_scale (100% backbone frozen!)
    stage1_params = []
    for qa in qmodel.quartz_global_attns.values():
        if qa.compressor is not None:
            stage1_params.extend(list(qa.compressor.parameters()))
        stage1_params.extend(list(qa.query_gate.parameters()))
        stage1_params.append(qa.gate_scale)
    n_stage1_params = sum(p.numel() for p in stage1_params)
    print(
        f"Stage 1 trainable parameters: {n_stage1_params:,} ({n_stage1_params/1e6:.2f}M)"
    )

    opt1 = torch.optim.AdamW(stage1_params, lr=2e-3, weight_decay=0.01)
    # Precompute dense teacher logits for the 24 train chunks (on last 128 tokens -> super fast!)
    tail_tr = 128
    with torch.no_grad():
        teacher_logits_tr = []
        for ch in train_chunks:
            ids = ch.to("cuda")
            dl = qmodel.forward_backbone(
                input_ids=ids, regime="dense", num_loops=1
            ).logits[:, -tail_tr:, :]
            # Store top-64 teacher distribution (compact & fast KL!)
            topv, topi = torch.topk(dl.float(), k=64, dim=-1)
            teacher_logits_tr.append((topv.cpu(), topi.cpu()))

    t_s1 = time.perf_counter()
    s1_steps = 36
    s1_loss_hist = []
    for step in range(s1_steps):
        idx = step % len(train_chunks)
        ids = train_chunks[idx].to("cuda")
        tv, ti = teacher_logits_tr[idx]
        tv, ti = tv.to("cuda"), ti.to("cuda")

        opt1.zero_grad()
        # Train at aggressive sparsity (top_k=4 out of 16 blocks = 25% KV)
        s_out = qmodel.forward_backbone(
            input_ids=ids, regime="nsa_dual", top_k=4, num_loops=1
        )
        sp_l = s_out.logits[:, -tail_tr:, :].float()
        sp_logp = F.log_softmax(sp_l, dim=-1)
        sp_sel_logp = torch.gather(sp_logp, dim=-1, index=ti)
        t_p = F.softmax(tv, dim=-1)
        t_logp = F.log_softmax(tv, dim=-1)
        loss = (t_p * (t_logp - sp_sel_logp)).sum(dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stage1_params, 1.0)
        opt1.step()
        s1_loss_hist.append(float(loss.item()))
        if (step + 1) % 12 == 0:
            a_vals = [
                round(float(qa.compressor.alpha_cmp.item()), 4)
                for qa in qmodel.quartz_global_attns.values()
                if qa.compressor is not None
            ]
            g_vals = [
                round(float(qa.gate_scale.abs().mean().item()), 4)
                for qa in qmodel.quartz_global_attns.values()
            ]
            print(
                f"  [Stage 1 step {step+1}/{s1_steps}] kl={loss.item():.4f} alpha_cmp={a_vals} |gate|={g_vals}"
            )

    s1_sec = round(time.perf_counter() - t_s1, 2)
    stage1_after = eval_sparse_kl(val_chunks, [2, 4, 8])
    print("After Stage 1 distillation:", json.dumps(stage1_after, indent=2))

    results["part_b_stage1_distill"] = {
        "trainable_params": n_stage1_params,
        "steps": s1_steps,
        "train_sec": s1_sec,
        "initial_kl": round(s1_loss_hist[0], 4),
        "final_kl": round(s1_loss_hist[-1], 4),
        "before": stage1_before,
        "after": stage1_after,
    }

    # =========================================================================
    # PART C: Stage 2 Gated Loop Multi-Hop Experiment (T=1 vs T=2 vs T=3)
    # =========================================================================
    print(
        "\n=== Part C: Stage 2 Gated Loop Multi-Hop Benchmark (T=1 vs T=2 vs T=3) ==="
    )
    # Freeze Stage 1 params; train ONLY loop gates (`beta_r, W_loop`) on synthetic 2-hop GraphWalks!
    for p in stage1_params:
        p.requires_grad = False
    for p in qmodel.looped_core.parameters():
        p.requires_grad = True
    loop_params = list(qmodel.looped_core.parameters())
    n_loop_params = sum(p.numel() for p in loop_params)
    print(
        f"Stage 2 loop-gate trainable params: {n_loop_params:,} ({n_loop_params/1e6:.2f}M)"
    )

    rng_mh = random.Random(303)
    mh_train = [
        make_two_hop_sample(tokenizer, train_texts, 1024, rng_mh) for _ in range(18)
    ]
    mh_val = [
        make_two_hop_sample(tokenizer, val_texts, 1024, rng_mh) for _ in range(10)
    ]
    code_tok_ids = [
        tokenizer.encode(" " + c, add_special_tokens=False)[0] for c in CODES
    ]

    @torch.no_grad()
    def eval_multihop(dataset, num_loops: int, top_k: int = 6) -> dict:
        nlls, accs, hop2_hits, deltas = [], [], [], []
        for ids_cpu, ctx_len, ans_id, h1_blks, h2_blks in dataset:
            ids = ids_cpu.to("cuda")
            out = qmodel.forward_backbone(
                input_ids=ids, regime="nsa_dual", top_k=top_k, num_loops=num_loops
            )
            last_logits = out.logits[0, -1, :].float()
            nll = F.cross_entropy(
                last_logits.unsqueeze(0), torch.tensor([ans_id], device="cuda")
            ).item()
            # Restricted accuracy over the 8 clearance codes + unrestricted top-1
            cand_scores = last_logits[code_tok_ids]
            pred_code_id = code_tok_ids[int(cand_scores.argmax().item())]
            accs.append(1.0 if pred_code_id == ans_id else 0.0)
            nlls.append(nll)
            if out.loop_state.pass_deltas:
                deltas.append(out.loop_state.pass_deltas[-1])
            # Check if ANY global layer across ANY loop pass retrieved Hop-2 block
            retrieved = set()
            for pass_sel in out.loop_state.selected_blocks_per_pass:
                for sel_t in pass_sel.values():
                    retrieved.update(sel_t[0].reshape(-1).tolist())
            for sel_t in out.selected_blocks.values():
                retrieved.update(sel_t[0].reshape(-1).tolist())
            hop2_hits.append(1.0 if any(b in retrieved for b in h2_blks) else 0.0)
        return {
            "num_loops": num_loops,
            "code_acc": round(sum(accs) / len(accs), 4),
            "answer_nll": round(sum(nlls) / len(nlls), 4),
            "hop2_block_recall": round(sum(hop2_hits) / len(hop2_hits), 4),
            "mean_final_delta": round(sum(deltas) / len(deltas), 5) if deltas else 0.0,
        }

    mh_before_t1 = eval_multihop(mh_val, num_loops=1, top_k=6)
    print("Multi-hop before Stage 2 (T=1, top_k=6):", mh_before_t1)

    opt2 = torch.optim.AdamW(loop_params, lr=5e-3, weight_decay=0.01)
    t_s2 = time.perf_counter()
    s2_steps = 36
    for step in range(s2_steps):
        ids_cpu, ctx_len, ans_id, h1_blks, h2_blks = mh_train[step % len(mh_train)]
        ids = ids_cpu.to("cuda")
        opt2.zero_grad()
        # Train with T=3 passes so passes 2 & 3 learn to refine multi-hop representations
        out = qmodel.forward_backbone(
            input_ids=ids, regime="nsa_dual", top_k=6, num_loops=3
        )
        last_logits = out.logits[0, -1, :].float()
        loss = F.cross_entropy(
            last_logits.unsqueeze(0), torch.tensor([ans_id], device="cuda")
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(loop_params, 1.0)
        opt2.step()
        if (step + 1) % 12 == 0:
            betas = [round(float(b), 4) for b in qmodel.looped_core.beta.tolist()]
            print(
                f"  [Stage 2 step {step+1}/{s2_steps}] loss={loss.item():.4f} beta={betas}"
            )
    s2_sec = round(time.perf_counter() - t_s2, 2)

    mh_after = {
        "T1": eval_multihop(mh_val, num_loops=1, top_k=6),
        "T2": eval_multihop(mh_val, num_loops=2, top_k=6),
        "T3": eval_multihop(mh_val, num_loops=3, top_k=6),
    }
    print("Multi-hop after Stage 2:", json.dumps(mh_after, indent=2))
    results["part_c_stage2_loop"] = {
        "trainable_params": n_loop_params,
        "steps": s2_steps,
        "train_sec": s2_sec,
        "learned_beta": [round(float(b), 4) for b in qmodel.looped_core.beta.tolist()],
        "before_T1": mh_before_t1,
        "after": mh_after,
    }

    # =========================================================================
    # PART D: System-2 MTP Speculative Drafter (K=3) Training & Lossless Bench
    # =========================================================================
    print("\n=== Part D: MTP Speculative Drafter (K=3) Micro-Training & Speedup ===")
    for p in loop_params:
        p.requires_grad = False
    qmodel.mtp_drafter.float()
    mtp_params = list(qmodel.mtp_drafter.parameters())
    for p in mtp_params:
        p.requires_grad = True
    n_mtp_params = sum(p.numel() for p in mtp_params)
    print(f"MTP Drafter (K=3) params: {n_mtp_params:,} ({n_mtp_params/1e6:.2f}M)")

    # Collect frozen E4B Coda hidden states on 384-tok real text snippets
    mtp_train_chunks = make_packed_chunks(
        tokenizer, train_texts, seq_len=384, n_chunks=64, seed=404
    )
    mtp_val_chunks = make_packed_chunks(
        tokenizer, val_texts, seq_len=384, n_chunks=12, seed=505
    )

    with torch.no_grad():
        cached_tr = []
        for ch in mtp_train_chunks:
            ids = ch.to("cuda")
            h = hf_model.model.language_model(
                input_ids=ids, use_cache=False
            ).last_hidden_state.cpu()
            cached_tr.append((ids.cpu(), h))
        cached_val = []
        for ch in mtp_val_chunks:
            ids = ch.to("cuda")
            h = hf_model.model.language_model(
                input_ids=ids, use_cache=False
            ).last_hidden_state.cpu()
            cached_val.append((ids.cpu(), h))

    # Wrap lm_head in a bf16->fp32 callable so frozen lm_head stays bf16 while MTP trains in fp32
    def lm_head_cast(x: torch.Tensor) -> torch.Tensor:
        return hf_model.lm_head(x.to(torch.bfloat16))

    opt_mtp = torch.optim.AdamW(mtp_params, lr=1e-3, weight_decay=0.01)
    t_mtp = time.perf_counter()
    mtp_epochs = 4
    for ep in range(mtp_epochs):
        losses_ep = []
        for ids_c, h_c in cached_tr:
            ids_g = ids_c.to("cuda")
            h_g = h_c.to("cuda").float()
            opt_mtp.zero_grad()
            loss_m, _ = qmodel.mtp_drafter.forward_training(
                h_g, ids_g, hf_model.model.language_model.embed_tokens, lm_head_cast
            )
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            opt_mtp.step()
            losses_ep.append(float(loss_m.item()))
        print(
            f"  [MTP epoch {ep+1}/{mtp_epochs}] loss={sum(losses_ep)/len(losses_ep):.4f}"
        )
    mtp_train_sec = round(time.perf_counter() - t_mtp, 2)

    # Evaluate MTP top-1 teacher-forced accuracy on held-out val texts
    qmodel.mtp_drafter.eval().to(torch.bfloat16)
    with torch.no_grad():
        val_head_accs = [[], [], []]
        for ids_c, h_c in cached_val:
            _, accs = qmodel.mtp_drafter.forward_training(
                h_c.to("cuda", dtype=torch.bfloat16),
                ids_c.to("cuda"),
                hf_model.model.language_model.embed_tokens,
                hf_model.lm_head,
            )
            for ki, a in enumerate(accs):
                val_head_accs[ki].append(a)
        mean_head_accs = [round(sum(x) / len(x), 4) for x in val_head_accs]

    # End-to-end Lossless Speculative Decode vs Standard Greedy Decode on RTX 5090 (32 generated tokens)
    gen_prompt = (
        "Summarize the engineering benefits of combining sparse block attention with a looped "
        "reasoning core and multi-token speculative decoding in a native Rust server:\n"
    )
    prompt_ids = tokenizer(gen_prompt, return_tensors="pt").input_ids.to("cuda")
    gen_len = 32

    with torch.no_grad():
        # 1. Baseline greedy decode (1 token/forward)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cur_ids = prompt_ids.clone()
        out_base = hf_model(input_ids=cur_ids, use_cache=True)
        past_base = out_base.past_key_values
        next_tok = out_base.logits[:, -1:, :].argmax(dim=-1)
        base_gen = [int(next_tok.item())]
        for _ in range(gen_len - 1):
            out_step = hf_model(
                input_ids=next_tok, past_key_values=past_base, use_cache=True
            )
            past_base = out_step.past_key_values
            next_tok = out_step.logits[:, -1:, :].argmax(dim=-1)
            base_gen.append(int(next_tok.item()))
        torch.cuda.synchronize()
        base_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Lossless MTP Speculative Decode (draft K=3, verify 4 tokens in 1 forward pass!)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_sp = hf_model(
            input_ids=prompt_ids, use_cache=True, output_hidden_states=True
        )
        past_sp = out_sp.past_key_values
        last_h = out_sp.hidden_states[-1][:, -1, :]  # [1, D]
        first_tok = out_sp.logits[:, -1, :].argmax(dim=-1)  # [1]
        spec_gen: list[int] = []
        verify_steps = 0
        total_draft_accepted = 0

        while len(spec_gen) < gen_len:
            draft_tensors = qmodel.mtp_drafter.draft_greedy(
                last_h,
                first_tok,
                hf_model.model.language_model.embed_tokens,
                hf_model.lm_head,
            )
            draft_ids = [int(d.item()) for d in draft_tensors]
            verify_in = torch.tensor(
                [[int(first_tok.item())] + draft_ids], device="cuda", dtype=torch.long
            )

            prev_cache_len = past_sp.get_seq_length()
            out_v = hf_model(
                input_ids=verify_in,
                past_key_values=past_sp,
                use_cache=True,
                output_hidden_states=True,
            )
            verify_steps += 1
            accepted, n_acc = verify_speculative_greedy(
                int(first_tok.item()), draft_ids, out_v.logits[0]
            )
            total_draft_accepted += n_acc

            # Keep KV cache aligned to `prev_cache_len + 1 + n_acc` (drop rejected tail entries!)
            n_reject = len(draft_ids) - n_acc
            if n_reject > 0:
                past_sp.crop(-n_reject)

            # `accepted` has `1 + n_acc` committed tokens + 1 next token `accepted[-1]`
            spec_gen.extend(accepted[:-1])
            first_tok = torch.tensor([accepted[-1]], device="cuda", dtype=torch.long)
            last_h = out_v.hidden_states[-1][:, n_acc, :]

        if len(spec_gen) < gen_len:
            spec_gen.append(int(first_tok.item()))
        spec_gen = spec_gen[:gen_len]
        torch.cuda.synchronize()
        spec_ms = (time.perf_counter() - t0) * 1000.0

    exact_match_lossless = spec_gen == base_gen
    mean_tokens_per_step = round(len(spec_gen) / max(verify_steps, 1), 3)

    results["part_d_mtp_speculative"] = {
        "mtp_params": n_mtp_params,
        "mtp_train_sec": mtp_train_sec,
        "val_head_top1_acc": {f"head_{k+1}": mean_head_accs[k] for k in range(3)},
        "gen_tokens": gen_len,
        "lossless_exact_match": exact_match_lossless,
        "verify_steps": verify_steps,
        "total_draft_accepted": total_draft_accepted,
        "mean_tokens_per_verify_step": mean_tokens_per_step,
        "baseline_greedy_ms": round(base_ms, 2),
        "mtp_speculative_ms": round(spec_ms, 2),
        "baseline_tok_per_s": round(gen_len / (base_ms / 1000.0), 2),
        "mtp_tok_per_s": round(gen_len / (spec_ms / 1000.0), 2),
        "speedup_x": round(base_ms / max(spec_ms, 1e-6), 3),
        "decoded_preview": tokenizer.decode(spec_gen[:24]),
    }
    print(json.dumps(results["part_d_mtp_speculative"], indent=2))

    results["total_elapsed_sec"] = round(time.time() - t_all, 2)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 2 results -> {out_json}")


if __name__ == "__main__":
    main()
