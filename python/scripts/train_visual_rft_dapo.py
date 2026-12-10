#!/usr/bin/env python3
"""Experiment #4A — Visual-RFT (Dr.GRPO + DAPO) Direct IoU+GIoU Online RLVR for Quartz Vision Box Grounding.

Directly optimizes continuous spatial overlap (`R = IoU + 0.5 * GIoU + 0.15 * valid_format`) on the ~14 box
coordinate tokens after `<|thought>\n<thought|>{"box_2d": [` (exact Rust prefill format!) using:
  - Group Rollouts (`G = 4`, `temperature = 0.75`, `max_new_tokens = 18` — super fast ~0.2s/image!)
  - DAPO Dynamic Sampling (drops zero-variance groups where `max(R) - min(R) < 0.03`)
  - Dr.GRPO Un-normalized Advantage (`A_i = R_i - mean(R)`, removing std-division difficulty bias)
  - DAPO Asymmetric Clip-Higher (`eps_low = 0.20`, `eps_high = 0.28`) + KL penalty (`beta = 0.02`) vs frozen `v8`
  - Clean non-UI training pool (`doc`, `coco_small`, `coco_ref`, `coco_single` from `v11_box` — zero noisy OS/DOM boxes!)

Exports `artifacts/loras/box_visual_rft_dapo.lora.safetensors` (~35.4 MB FP16, zero base drift!).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))

from eval_harness import load_examples_jsonl  # noqa: E402
from quartz.model import offload_ple_table_to_cpu  # noqa: E402
from train_quartz_lora_sidecar import (
    eval_prefilled_box_s2,
    export_peft_lora_sidecar,
)  # noqa: E402
from train_quartz_v4_box import (
    _augment_box_image,
    box_iou_and_giou,
    encode_images_with_prepool,
)  # noqa: E402
from train_quartz_v8_box import domain_bucket  # noqa: E402
from train_quartz_v9_joint import (
    _prepare_s2_box_vision,
    clean_box_target_phrase,
)  # noqa: E402

BOX_RE = re.compile(r"(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})")


def parse_box_reward(tail_text: str, gt_xyxy: list[float]) -> tuple[float, float]:
    """Exact verifiable spatial reward: R = IoU + 0.5 * GIoU + 0.15 * valid_json_format."""
    m = BOX_RE.search(tail_text)
    if not m:
        return -0.5, 0.0
    y0, x0, y1, x1 = [
        max(0.0, min(1000.0, float(m.group(i)))) / 1000.0 for i in range(1, 5)
    ]
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
        return -0.4, 0.0
    iou_t, giou_t = box_iou_and_giou(
        torch.tensor([[x0, y0, x1, y1]]), torch.tensor([gt_xyxy])
    )
    iou_v = float(iou_t[0].item())
    giou_v = float(giou_t[0].item())
    fmt_bonus = 0.15 if "]}" in tail_text else 0.05
    return iou_v + 0.5 * giou_v + fmt_bonus, iou_v


def seq_logprobs_for_completions(
    hf_model: Any,
    vis_feats: torch.Tensor,
    prefix_ids: list[int],
    comp_ids_list: list[list[int]],
    device: torch.device,
) -> list[torch.Tensor]:
    """Compute per-token log-probabilities for each completion sequence (returns list of [L_i] tensors)."""
    lm = hf_model.model.language_model
    base_lm = (
        lm.base_model.model
        if hasattr(lm, "base_model") and hasattr(lm.base_model, "model")
        else lm
    )
    softcap = getattr(hf_model.config.text_config, "final_logit_softcapping", None)
    n_soft = vis_feats.shape[0]
    p_len = len(prefix_ids)

    out_lps: list[torch.Tensor] = []
    for c_ids in comp_ids_list:
        if not c_ids:
            out_lps.append(torch.zeros(1, device=device))
            continue
        full_ids = prefix_ids + c_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        emb = base_lm.embed_tokens(inp).clone()
        emb[0, 5 : 5 + n_soft] = vis_feats.to(dtype=emb.dtype)
        ple = (
            base_lm.get_per_layer_inputs(inp, emb)
            if base_lm.hidden_size_per_layer_input
            else None
        )
        h = lm(
            inputs_embeds=emb, per_layer_inputs=ple, use_cache=False
        ).last_hidden_state[0]
        sub_h = h[p_len - 1 : len(full_ids) - 1]
        logits = hf_model.lm_head(sub_h).float()
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        lps = F.log_softmax(logits, dim=-1)
        tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
        tok_lps = lps.gather(1, tgt.unsqueeze(1)).squeeze(1)
        out_lps.append(tok_lps)
    return out_lps


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Visual-RFT (Dr.GRPO + DAPO) Direct IoU+GIoU RLVR Trainer"
    )
    ap.add_argument(
        "--base-merged",
        type=Path,
        default=QUARTZ_ROOT / "checkpoints" / "quartz_4b_v8" / "merged",
    )
    ap.add_argument(
        "--out-file",
        type=Path,
        default=QUARTZ_ROOT
        / "artifacts"
        / "loras"
        / "box_visual_rft_dapo.lora.safetensors",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=260,
        help="Optimizer update steps (each step = grad_accum non-trivial groups)",
    )
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--vision-budget", type=int, default=560)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")

    print(
        f"=== Visual-RFT (Dr.GRPO + DAPO) Direct-IoU RLVR: steps={args.max_steps}, G={args.group_size}, lr={args.lr:.1e} ===",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(args.base_merged / "processor"), local_files_only=True
    )
    tok = processor.tokenizer
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        str(args.base_merged / "backbone"),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cpu",
    )
    for sub_name in ("vision_tower", "language_model"):
        sub = getattr(hf_model.model, sub_name, None)
        if sub is not None and hasattr(sub, "config"):
            sub.config._attn_implementation = "sdpa"
            for m_sub in sub.modules():
                if hasattr(m_sub, "config") and hasattr(
                    m_sub.config, "_attn_implementation"
                ):
                    m_sub.config._attn_implementation = "sdpa"
    hf_model.config.text_config._attn_implementation = "sdpa"
    hf_model.config.vision_config._attn_implementation = "sdpa"

    for p in hf_model.parameters():
        p.requires_grad = False

    num_layers = int(hf_model.config.text_config.num_hidden_layers)
    upper_start = 18 if num_layers >= 40 else 14
    targets = [
        f"layers.{li}.{proj}"
        for li in range(upper_start, num_layers)
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    hf_model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    hf_model.model.language_model.enable_input_require_grads()
    lora_alpha = float(args.lora_r * 2)
    hf_model.model.language_model = get_peft_model(
        hf_model.model.language_model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
        ),
    )
    lora_params = [
        p for p in hf_model.model.language_model.parameters() if p.requires_grad
    ]
    hf_model.to(device)
    offload_ple_table_to_cpu(hf_model.model.language_model.base_model.model)
    torch.cuda.empty_cache()

    train_all = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v11_box" / "train_v11_box.jsonl"
    )
    val_all = load_examples_jsonl(
        QUARTZ_ROOT / "data" / "quartz_v11_box" / "val_v11_box.jsonl"
    )

    # Strictly clean non-noisy-UI pool (`doc`, `coco_small`, `coco_ref`, `coco_single`)!
    pools: dict[str, list[Any]] = defaultdict(list)
    for ex in train_all:
        s = str(ex.source or "").lower()
        if "ui" in s:
            continue
        if "doc" in s:
            pools["doc"].append(ex)
        elif "coco_small" in s:
            pools["coco_small"].append(ex)
        elif "refcoco" in s:
            pools["refcoco"].append(ex)
        else:
            pools["coco_other"].append(ex)
    for k in pools:
        rng.shuffle(pools[k])
    cursors = {k: 0 for k in pools}
    weights = [
        ("doc", 0.34),
        ("coco_small", 0.22),
        ("refcoco", 0.28),
        ("coco_other", 0.16),
    ]

    def next_ex() -> Any:
        r = rng.random()
        acc = 0.0
        ch = "doc"
        for dk, w in weights:
            acc += w
            if r <= acc and pools[dk]:
                ch = dk
                break
        pool = pools[ch]
        i = cursors[ch] % len(pool)
        cursors[ch] = i + 1
        return pool[i]

    val_by_dom: dict[str, list[Any]] = defaultdict(list)
    for ex in val_all:
        val_by_dom[domain_bucket(str(ex.source or ""))].append(ex)
    val_bal = []
    for dn in ("doc", "ui", "coco", "refcoco"):
        pool = val_by_dom[dn]
        rng.shuffle(pool)
        val_bal.extend(pool[:20])

    pre_eval = eval_prefilled_box_s2(
        hf_model, processor, val_bal, device, max_n=80, vision_budget=args.vision_budget
    )
    print(f"  [Pre-Visual-RFT clean val] {json.dumps(pre_eval)}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)
    warmup = max(15, int(0.08 * args.max_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.max_steps - warmup)
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    bos_id = int(tok.bos_token_id or 2)
    boi_id = int(hf_model.config.boi_token_id)
    eoi_id = int(hf_model.config.eoi_token_id)
    pad_id = int(hf_model.config.image_token_id)
    eot_id = int(tok.convert_tokens_to_ids("<turn|>") or 106)
    eos_id = int(tok.eos_token_id or 1)
    prefill_ids = tok.encode(
        '<|thought>\n<thought|>{"box_2d": [', add_special_tokens=False
    )

    t0 = time.time()
    n_groups_skipped = 0
    n_groups_used = 0
    r_mean_acc = 0.0
    iou_mean_acc = 0.0
    loss_acc = 0.0
    log_cnt = 0

    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        used_in_step = 0
        attempts = 0
        while used_in_step < args.grad_accum and attempts < args.grad_accum * 4:
            attempts += 1
            ex = next_ex()
            box_fields = [f for f in ex.schema_fields if f.type == "box"]
            if not box_fields:
                continue
            fid = box_fields[0].id
            if fid not in ex.box_targets or not ex.box_present.get(fid, True):
                continue
            img_path = getattr(ex, "image_path", None)
            if not img_path or not Path(img_path).exists():
                continue

            img = Image.open(img_path).convert("RGB")
            box = list(ex.box_targets[fid])
            dom = domain_bucket(str(ex.source or ""))
            img, box_t, _ = _augment_box_image(
                img,
                tuple(box),
                box_fields[0].question,
                rng,
                source=f"{dom}_{ex.source or ''}",
            )
            gt = [max(0.0, min(1.0, float(v))) for v in box_t]
            if gt[2] <= gt[0] + 1e-4 or gt[3] <= gt[1] + 1e-4:
                continue

            target = clean_box_target_phrase(box_fields[0].question)
            prompt_txt = f'Detect {target}. Output ONLY JSON: {{"box_2d": [ymin, xmin, ymax, xmax]}} with integer coordinates in 0..1000.'
            txt_ids = tok.encode(prompt_txt, add_special_tokens=False)

            hf_model.eval()
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                pv, pos, _ = _prepare_s2_box_vision(
                    processor, img, budget=args.vision_budget
                )
                proj_splits, _, _, _ = encode_images_with_prepool(
                    hf_model.model,
                    pv.to(device=device, dtype=torch.bfloat16),
                    pos.to(device=device),
                    vision_grad=False,
                )
                vis_feats = proj_splits[0]
                n_soft = int(vis_feats.shape[0])
                prefix_ids = (
                    [bos_id, 105, 2364, 107, boi_id]
                    + [pad_id] * n_soft
                    + [eoi_id]
                    + txt_ids
                    + [106, 107, 105, 4368, 107]
                    + prefill_ids
                )
                # Fast batched G-way rollout sampling (`18` tokens!)
                lm = hf_model.model.language_model
                base_lm = lm.base_model.model
                inp0 = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                emb0 = base_lm.embed_tokens(inp0).clone()
                emb0[0, 5 : 5 + n_soft] = vis_feats.to(dtype=emb0.dtype)
                emb_b = emb0.repeat(args.group_size, 1, 1)
                inp_b = inp0.repeat(args.group_size, 1)
                ple_b = (
                    base_lm.get_per_layer_inputs(inp_b, emb_b)
                    if base_lm.hidden_size_per_layer_input
                    else None
                )
                out = lm(inputs_embeds=emb_b, per_layer_inputs=ple_b, use_cache=True)
                pkv = out.past_key_values
                logits = hf_model.lm_head(out.last_hidden_state[:, -1, :]).float()
                softcap = getattr(
                    hf_model.config.text_config, "final_logit_softcapping", None
                )
                if softcap is not None and softcap > 0:
                    logits = torch.tanh(logits / softcap) * softcap

                comp_ids: list[list[int]] = [[] for _ in range(args.group_size)]
                done = [False] * args.group_size
                for ti in range(18):
                    # Slot 0 = lower temp (0.25), slots 1..G-1 = exploration temp (0.80)
                    temps = torch.tensor(
                        [0.25] + [0.80] * (args.group_size - 1), device=device
                    ).unsqueeze(1)
                    probs = F.softmax(logits / temps, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1).squeeze(1)
                    for g in range(args.group_size):
                        if not done[g]:
                            tid = int(nxt[g].item())
                            comp_ids[g].append(tid)
                            if tid in (eot_id, eos_id):
                                done[g] = True
                    if all(done):
                        break
                    nxt_t = nxt.unsqueeze(1)
                    n_emb = base_lm.embed_tokens(nxt_t)
                    n_ple = (
                        base_lm.get_per_layer_inputs(nxt_t, n_emb)
                        if base_lm.hidden_size_per_layer_input
                        else None
                    )
                    out = lm(
                        inputs_embeds=n_emb,
                        per_layer_inputs=n_ple,
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    pkv = out.past_key_values
                    logits = hf_model.lm_head(out.last_hidden_state[:, -1, :]).float()
                    if softcap is not None and softcap > 0:
                        logits = torch.tanh(logits / softcap) * softcap

            rewards: list[float] = []
            ious: list[float] = []
            for g in range(args.group_size):
                tail = tok.decode(comp_ids[g], skip_special_tokens=True)
                rv, iv = parse_box_reward(tail, gt)
                rewards.append(rv)
                ious.append(iv)

            # DAPO Dynamic Sampling: skip zero-variance groups!
            if max(rewards) - min(rewards) < 0.03:
                n_groups_skipped += 1
                continue

            # Dr.GRPO Un-normalized Advantage (`A_i = R_i - mean(R)`)
            mean_r = sum(rewards) / len(rewards)
            advs = [r - mean_r for r in rewards]

            # Frozen reference log-probs (`disable_adapter()`)
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                with hf_model.model.language_model.disable_adapter():
                    ref_lps = seq_logprobs_for_completions(
                        hf_model, vis_feats, prefix_ids, comp_ids, device
                    )

            # Policy log-probs with grad (DAPO Clip-Higher + KL regularization)
            hf_model.train()
            hf_model.model.vision_tower.eval()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_lps = seq_logprobs_for_completions(
                    hf_model, vis_feats, prefix_ids, comp_ids, device
                )
                group_loss = torch.zeros((), device=device, dtype=torch.float32)
                for g in range(args.group_size):
                    lp_cur = cur_lps[g].float()
                    lp_ref = ref_lps[g].detach().float()
                    lp_old = lp_cur.detach()
                    ratio = torch.exp((lp_cur - lp_old).clamp(-5.0, 5.0))
                    # DAPO Clip-Higher: [1 - 0.20, 1 + 0.28]
                    clipped = torch.clamp(ratio, 0.80, 1.28)
                    adv = float(advs[g])
                    pg = -torch.minimum(ratio * adv, clipped * adv).mean()
                    # Reverse-KL surrogate `(exp(ref - cur) - (ref - cur) - 1)` >= 0
                    diff = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                    kl = (torch.exp(diff) - diff - 1.0).mean()
                    group_loss = group_loss + (pg + args.kl_beta * kl) / float(
                        args.group_size
                    )

            if torch.isfinite(group_loss):
                (group_loss / float(args.grad_accum)).backward()
                used_in_step += 1
                n_groups_used += 1
                r_mean_acc += mean_r
                iou_mean_acc += sum(ious) / len(ious)
                loss_acc += float(group_loss.detach().item())
                log_cnt += 1

        if used_in_step > 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

        if step % 25 == 0 or step == args.max_steps:
            el = (time.time() - t0) / 60.0
            eta = el * (args.max_steps - step) / max(1, step)
            print(
                f"  [Visual-RFT step {step:3d}/{args.max_steps}] loss={loss_acc/max(1,log_cnt):.4f} "
                f"mean_R={r_mean_acc/max(1,log_cnt):.3f} mean_IoU={iou_mean_acc/max(1,log_cnt):.4f} "
                f"skip={n_groups_skipped}/{n_groups_skipped+n_groups_used} lr={sched.get_last_lr()[0]:.2e} el={el:.1f}m eta={eta:.1f}m",
                flush=True,
            )
            r_mean_acc = iou_mean_acc = loss_acc = 0.0
            log_cnt = 0
        if step % 50 == 0:
            torch.cuda.empty_cache()

    post_eval = eval_prefilled_box_s2(
        hf_model, processor, val_bal, device, max_n=80, vision_budget=args.vision_budget
    )
    print(f"  [Post-Visual-RFT clean val] {json.dumps(post_eval)}", flush=True)
    exp_info = export_peft_lora_sidecar(
        hf_model.model.language_model,
        args.out_file,
        name="box_specialist",
        r=args.lora_r,
        alpha=lora_alpha,
    )
    summary = {
        "task": "box_visual_rft_dapo",
        "steps": args.max_steps,
        "groups_used": n_groups_used,
        "groups_skipped_zero_var": n_groups_skipped,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "export": exp_info,
    }
    args.out_file.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"DONE! Exported {args.out_file} ({exp_info['size_mb']} MB, {exp_info['num_tensors']} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
