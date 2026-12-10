"""
Reusable Three-Stage Homelab Uptraining Pipeline (`SPEC.md` §3):
  - Stage 1: Sparse Global Distillation (frozen E4B backbone; trains 4 unique BlockCompressors +
    7 global query gates via KL divergence vs dense E4B logits + global layer MSE)
  - Stage 2: Gated Loop Retrofit (trains zero-init loop gates `beta_r, W_loop` + LoRA r=16 on
    Looped Core layers 12..23 + optional MTP draft heads on multi-hop GraphWalks/BABILong)
  - Stage 3: Dual-Head Training (trains TwoStageJointSchemaHead + global router/gates + Core/Coda
    LoRA + MTP heads on 85-90% haystack-wrapped `sift` decision data + 10-15% multimodal chat KL replay)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from quartz.head import router_supervision_loss
from quartz.model import Quartz4BModel


@dataclass
class StageConfig:
    stage: int  # 1, 2, or 3
    lr: float = 2e-4
    weight_decay: float = 0.01
    top_k_blocks: int = 16
    max_loops: int = 3
    w_router_aux: float = 0.10
    w_mtp: float = 0.20
    w_chat_kl: float = 0.15
    w_halt_reg: float = 0.01


def configure_trainable_params(qmodel: Quartz4BModel, stage: int) -> list[nn.Parameter]:
    """
    Freeze/unfreeze exact parameter subsets for Stage 1, Stage 2, or Stage 3 per SPEC.md §3.
    Never destabilizes pretrained Gemma 4 E4B weights.
    """
    for p in qmodel.parameters():
        p.requires_grad = False

    trainable: list[nn.Parameter] = []

    if stage == 1:
        # Stage 1: 4 unique BlockCompressors + 7 global query gates ONLY
        for qa in qmodel.quartz_global_attns.values():
            if qa.compressor is not None:
                for p in qa.compressor.parameters():
                    p.requires_grad = True
                    trainable.append(p)
            for p in qa.query_gate.parameters():
                p.requires_grad = True
                trainable.append(p)
            qa.gate_scale.requires_grad = True
            trainable.append(qa.gate_scale)

    elif stage == 2:
        # Stage 2: Loop gates (`beta`, `loop_gate`) + MTP drafter (attach PEFT LoRA on layers 12..23 externally)
        for p in qmodel.looped_core.parameters():
            p.requires_grad = True
            trainable.append(p)
        for p in qmodel.mtp_drafter.parameters():
            p.requires_grad = True
            trainable.append(p)

    elif stage == 3:
        # Stage 3: Dual-head (TwoStageJointSchemaHead + poolers + PONDER + global routers + loop gates + MTP)
        qmodel.ponder_embeds.requires_grad = True
        trainable.append(qmodel.ponder_embeds)
        for mod in (
            qmodel.question_pooler,
            qmodel.option_pooler,
            qmodel.schema_head,
            qmodel.looped_core,
            qmodel.mtp_drafter,
        ):
            for p in mod.parameters():
                p.requires_grad = True
                trainable.append(p)
        for qa in qmodel.quartz_global_attns.values():
            if qa.compressor is not None:
                for p in qa.compressor.parameters():
                    p.requires_grad = True
                    trainable.append(p)
            for p in qa.query_gate.parameters():
                p.requires_grad = True
                trainable.append(p)
            qa.gate_scale.requires_grad = True
            trainable.append(qa.gate_scale)
    else:
        raise ValueError(f"Unsupported stage={stage}; expected 1, 2, or 3")

    return trainable


def stage1_distillation_step(
    qmodel: Quartz4BModel,
    input_ids: torch.LongTensor,
    teacher_top_vals: torch.Tensor,  # [B, L_tail, K_vocab]
    teacher_top_idx: torch.LongTensor,  # [B, L_tail, K_vocab]
    top_k_blocks: int = 16,
) -> torch.Tensor:
    """Compute top-K teacher KL divergence on the sequence tail for Stage 1 sparse distillation."""
    tail_n = teacher_top_vals.shape[1]
    out = qmodel.forward_backbone(
        input_ids=input_ids,
        regime="nsa_dual",
        top_k=top_k_blocks,
        num_loops=1,
        compute_lm_logits=True,
    )
    assert out.logits is not None
    sp_l = out.logits[:, -tail_n:, :].float()
    sp_logp = F.log_softmax(sp_l, dim=-1)
    sp_sel = torch.gather(sp_logp, dim=-1, index=teacher_top_idx)
    t_p = F.softmax(teacher_top_vals.float(), dim=-1)
    t_logp = F.log_softmax(teacher_top_vals.float(), dim=-1)
    return (t_p * (t_logp - sp_sel)).sum(dim=-1).mean()


def stage2_loop_step(
    qmodel: Quartz4BModel,
    input_ids: torch.LongTensor,
    labels: torch.LongTensor,
    cfg: StageConfig,
) -> dict[str, torch.Tensor]:
    """Stage 2 Gated Loop + MTP training step with light halt regularization."""
    out = qmodel.forward_backbone(
        input_ids=input_ids,
        regime="nsa_dual",
        top_k=cfg.top_k_blocks,
        num_loops=cfg.max_loops,
        compute_lm_logits=True,
    )
    assert out.logits is not None
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    ce_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
    # Halt regularization encourages smaller loop delta when unnecessary
    halt_reg = qmodel.looped_core.beta.abs().mean()
    mtp_loss, _ = qmodel.mtp_drafter.forward_training(
        out.last_hidden_state,
        labels,
        qmodel.text_model.embed_tokens,
        qmodel.lm_head,
    )
    total = ce_loss + cfg.w_halt_reg * halt_reg + cfg.w_mtp * mtp_loss
    return {
        "loss": total,
        "ce_loss": ce_loss,
        "mtp_loss": mtp_loss,
        "halt_reg": halt_reg,
    }


def stage3_router_aux_loss(
    router_scores: dict[int, torch.Tensor],
    gold_block_mask: torch.Tensor,
) -> torch.Tensor:
    return router_supervision_loss(router_scores, gold_block_mask)
