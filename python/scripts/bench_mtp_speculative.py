#!/usr/bin/env python3
"""
Standalone Part D Benchmark: System-2 Multi-Token Prediction (MTP, K=3) Speculative Drafter
on `google/gemma-4-E4B-it` (RTX 5090).

Trains ONLY the lightweight 3-step `QuartzMTPDrafter` (~98.3M params, sharing frozen E4B
`embed_tokens` + `lm_head`) using EAGLE-style teacher-aligned distillation on frozen E4B
Coda hidden states (`train_omni_v4.jsonl`), then benchmarks on unseen prompts:
  1. Held-out per-head top-1 teacher-match accuracy (head 1, head 2, head 3) on `val_omni_v4`
  2. 100% lossless token-for-token greedy equivalence vs standard autoregressive E4B decode
  3. Mean accepted tokens per verify step & wall-clock RTX 5090 tok/s speedup!
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quartz.model import offload_ple_table_to_cpu
from quartz.mtp import QuartzMTPDrafter, verify_speculative_greedy


def load_texts(path: Path, max_n: int = 800) -> list[str]:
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


def make_chunks(
    tokenizer, texts: list[str], seq_len: int, n: int, seed: int
) -> list[torch.LongTensor]:
    rng = random.Random(seed)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    chunks = []
    for _ in range(n):
        ids = list(bos)
        while len(ids) < seq_len:
            ids.extend(
                tokenizer.encode(
                    texts[rng.randrange(len(texts))] + "\n\n", add_special_tokens=False
                )
            )
        chunks.append(torch.tensor([ids[:seq_len]], dtype=torch.long))
    return chunks


def teacher_aligned_mtp_loss(
    drafter: QuartzMTPDrafter,
    coda_hidden: torch.Tensor,  # [B, L, D]
    input_ids: torch.LongTensor,  # [B, L]
    teacher_next_ids: torch.LongTensor,  # [B, L] where teacher_next_ids[:, t] = argmax(E4B_logits[:, t])
    embed_tokens: torch.nn.Module,
    lm_head_fn,
) -> tuple[torch.Tensor, list[float]]:
    """
    EAGLE-style teacher-aligned MTP loss:
      Head k receives (h_cur[t], embed(input_ids[t+1+k])) and predicts
      `teacher_next_ids[t+1+k]` (the exact token E4B itself greedily predicts after `input_ids[t+1+k]`).
    """
    _, L, _ = coda_hidden.shape
    tok_embeds = embed_tokens(input_ids).to(coda_hidden.dtype)
    total_loss = torch.zeros((), device=coda_hidden.device, dtype=torch.float32)
    per_head_acc: list[float] = []
    h_cur = coda_hidden
    valid = 0
    for k, head in enumerate(drafter.heads):
        shift_in = k + 1
        if L <= shift_in + 1:
            break
        T_len = L - shift_in
        h_in = h_cur[:, :T_len, :]
        e_in = tok_embeds[:, shift_in : shift_in + T_len, :]
        y_tgt = teacher_next_ids[:, shift_in : shift_in + T_len]

        h_next = head(h_in, e_in)
        logits = lm_head_fn(h_next).float()
        loss_k = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y_tgt.reshape(-1)
        )
        total_loss = total_loss + loss_k
        valid += 1
        with torch.no_grad():
            per_head_acc.append(
                float((logits.argmax(dim=-1) == y_tgt).float().mean().item())
            )
        h_cur = h_next
    return total_loss / max(valid, 1), per_head_acc


def main() -> None:
    checkpoint = "google/gemma-4-E4B-it"
    out_json = Path(
        "research/mtp_speculative_results.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    )
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad = False

    del hf_model.model.vision_tower, hf_model.model.audio_tower
    offload_ple_table_to_cpu(hf_model.model.language_model)
    ple_tbl = hf_model.model.language_model.embed_tokens_per_layer
    hf_model.model.language_model.embed_tokens_per_layer = None
    hf_model.to("cuda")
    hf_model.model.language_model.embed_tokens_per_layer = ple_tbl

    d_model = int(hf_model.model.language_model.config.hidden_size)
    eps = float(hf_model.model.language_model.config.rms_norm_eps)
    drafter = QuartzMTPDrafter(
        hidden_size=d_model, num_draft_steps=3, intermediate_size=2560, eps=eps
    ).to("cuda")
    n_params = sum(p.numel() for p in drafter.parameters())
    print(
        f"Loaded E4B + QuartzMTPDrafter (K=3, {n_params/1e6:.2f}M params) | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    train_texts = load_texts(
        Path(__file__).resolve().parents[3] / "sift/data/train_omni_v4.jsonl", 600
    )
    val_texts = load_texts(
        Path(__file__).resolve().parents[3] / "sift/data/val_omni_v4.jsonl", 200
    )
    tr_chunks = make_chunks(tokenizer, train_texts, seq_len=384, n=128, seed=404)
    val_chunks = make_chunks(tokenizer, val_texts, seq_len=384, n=16, seed=505)

    # Pre-cache frozen E4B Coda hidden states + exact E4B greedy teacher targets
    with torch.no_grad():
        cached_tr = []
        for ch in tr_chunks:
            ids = ch.to("cuda")
            h = hf_model.model.language_model(
                input_ids=ids, use_cache=False
            ).last_hidden_state
            t_next = hf_model.lm_head(h).argmax(dim=-1)
            cached_tr.append((ids.cpu(), h.cpu(), t_next.cpu()))
        cached_val = []
        for ch in val_chunks:
            ids = ch.to("cuda")
            h = hf_model.model.language_model(
                input_ids=ids, use_cache=False
            ).last_hidden_state
            t_next = hf_model.lm_head(h).argmax(dim=-1)
            cached_val.append((ids.cpu(), h.cpu(), t_next.cpu()))

    def lm_head_cast(x: torch.Tensor) -> torch.Tensor:
        return hf_model.lm_head(x.to(torch.bfloat16))

    opt = torch.optim.AdamW(drafter.parameters(), lr=1.2e-3, weight_decay=0.01)
    t_tr = time.perf_counter()
    epochs = 6
    epoch_losses = []
    for ep in range(epochs):
        losses = []
        for ids_c, h_c, tn_c in cached_tr:
            opt.zero_grad()
            loss, _ = teacher_aligned_mtp_loss(
                drafter,
                h_c.to("cuda").float(),
                ids_c.to("cuda"),
                tn_c.to("cuda"),
                hf_model.model.language_model.embed_tokens,
                lm_head_cast,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        mean_l = sum(losses) / len(losses)
        epoch_losses.append(round(mean_l, 4))
        print(f"  [MTP epoch {ep+1}/{epochs}] loss={mean_l:.4f}")
    train_sec = round(time.perf_counter() - t_tr, 2)

    drafter.eval().to(torch.bfloat16)
    with torch.no_grad():
        val_accs = [[], [], []]
        for ids_c, h_c, tn_c in cached_val:
            _, accs = teacher_aligned_mtp_loss(
                drafter,
                h_c.to("cuda", dtype=torch.bfloat16),
                ids_c.to("cuda"),
                tn_c.to("cuda"),
                hf_model.model.language_model.embed_tokens,
                hf_model.lm_head,
            )
            for ki, a in enumerate(accs):
                val_accs[ki].append(a)
        mean_val_accs = [round(sum(x) / len(x), 4) for x in val_accs]
    print("Held-out MTP teacher-match top-1 accuracy (heads 1..3):", mean_val_accs)

    # Benchmark lossless greedy speculative decode across 3 unseen chat-templated prompts x 64 tokens
    raw_prompts = [
        "Summarize the engineering benefits of combining sparse block attention with a looped reasoning core and multi-token speculative decoding in a native Rust server.",
        "Write a concise JSON incident triage checklist for an enterprise customer reporting physical laptop shipping damage.",
        "Explain why proportional RoPE (25% rotated, 75% unrotated) prevents phase cancellation when pooling keys across 64-token blocks.",
    ]
    gen_len = 64
    per_prompt = []

    with torch.no_grad():
        for pi, user_msg in enumerate(raw_prompts):
            chat_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tokenizer(chat_str, return_tensors="pt").input_ids.to("cuda")

            # Warm up CUDA allocator/kernels once on prompt 0
            if pi == 0:
                _ = hf_model(input_ids=p_ids, use_cache=True)
                torch.cuda.synchronize()

            # Baseline 1-tok greedy decode
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_b = hf_model(input_ids=p_ids, use_cache=True)
            past_b = out_b.past_key_values
            nxt = out_b.logits[:, -1:, :].argmax(dim=-1)
            base_gen = [int(nxt.item())]
            for _ in range(gen_len - 1):
                ob = hf_model(input_ids=nxt, cache=past_b, use_cache=True)
                past_b = ob.past_key_values
                nxt = ob.logits[:, -1:, :].argmax(dim=-1)
                base_gen.append(int(nxt.item()))
            torch.cuda.synchronize()
            base_ms = (time.perf_counter() - t0) * 1000.0

            # Lossless MTP K=3 speculative decode (draft 3, verify 4 in 1 forward pass!)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_s = hf_model(input_ids=p_ids, use_cache=True, output_hidden_states=True)
            past_s = out_s.past_key_values
            last_h = out_s.hidden_states[-1][:, -1, :]
            first_tok = out_s.logits[:, -1, :].argmax(dim=-1)
            spec_gen: list[int] = []
            verify_steps = 0
            draft_accepted = 0

            while len(spec_gen) < gen_len:
                drafts = drafter.draft_greedy(
                    last_h,
                    first_tok,
                    hf_model.model.language_model.embed_tokens,
                    hf_model.lm_head,
                )
                draft_ids = [int(d.item()) for d in drafts]
                verify_in = torch.tensor(
                    [[int(first_tok.item())] + draft_ids],
                    device="cuda",
                    dtype=torch.long,
                )

                out_v = hf_model(
                    input_ids=verify_in,
                    cache=past_s,
                    use_cache=True,
                    output_hidden_states=True,
                )
                verify_steps += 1
                accepted, n_acc = verify_speculative_greedy(
                    int(first_tok.item()), draft_ids, out_v.logits[0]
                )
                draft_accepted += n_acc

                # Pop rejected draft tail entries cleanly (transformers 5.x negative crop)
                n_reject = len(draft_ids) - n_acc
                if n_reject > 0:
                    past_s.crop(-n_reject)

                spec_gen.extend(accepted[:-1])
                first_tok = torch.tensor(
                    [accepted[-1]], device="cuda", dtype=torch.long
                )
                last_h = out_v.hidden_states[-1][:, n_acc, :]

            if len(spec_gen) < gen_len:
                spec_gen.append(int(first_tok.item()))
            spec_gen = spec_gen[:gen_len]
            torch.cuda.synchronize()
            spec_ms = (time.perf_counter() - t0) * 1000.0

            exact = spec_gen == base_gen
            prefix_match = 0
            for a, b in zip(spec_gen, base_gen):
                if a == b:
                    prefix_match += 1
                else:
                    break
            rec = {
                "prompt_idx": pi,
                "gen_tokens": gen_len,
                "lossless_exact_match": exact,
                "exact_prefix_tokens": prefix_match,
                "verify_steps": verify_steps,
                "draft_accepted": draft_accepted,
                "mean_tokens_per_step": round(gen_len / max(verify_steps, 1), 3),
                "baseline_ms": round(base_ms, 2),
                "mtp_ms": round(spec_ms, 2),
                "baseline_tok_s": round(gen_len / (base_ms / 1000.0), 2),
                "mtp_tok_s": round(gen_len / (spec_ms / 1000.0), 2),
                "speedup_x": round(base_ms / max(spec_ms, 1e-6), 3),
                "sample_preview": tokenizer.decode(spec_gen[:24]).replace("\n", " "),
            }
            per_prompt.append(rec)
            print(
                f"  [Prompt {pi}] exact={exact} (prefix={prefix_match}/{gen_len}) "
                f"draft_acc={draft_accepted} tok/step={rec['mean_tokens_per_step']} "
                f"speedup={rec['speedup_x']}x ({rec['baseline_tok_s']} -> {rec['mtp_tok_s']} tok/s)"
            )

    summary = {
        "mtp_params": n_params,
        "train_chunks": len(tr_chunks),
        "train_epochs": epochs,
        "train_sec": train_sec,
        "epoch_losses": epoch_losses,
        "val_head_top1_acc": {f"head_{k+1}": mean_val_accs[k] for k in range(3)},
        "all_prompts_lossless_exact": all(
            r["lossless_exact_match"] for r in per_prompt
        ),
        "avg_tokens_per_verify_step": round(
            sum(r["mean_tokens_per_step"] for r in per_prompt) / len(per_prompt), 3
        ),
        "avg_speedup_x": round(
            sum(r["speedup_x"] for r in per_prompt) / len(per_prompt), 3
        ),
        "avg_baseline_tok_s": round(
            sum(r["baseline_tok_s"] for r in per_prompt) / len(per_prompt), 2
        ),
        "avg_mtp_tok_s": round(
            sum(r["mtp_tok_s"] for r in per_prompt) / len(per_prompt), 2
        ),
        "per_prompt": per_prompt,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
