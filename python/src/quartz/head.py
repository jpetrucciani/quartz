from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from quartz.blocks import BlockMeta


class SpanAttentionPooler(nn.Module):
    """Learned attention pooling over variable-length spans (exact parity with `sift` & Rust)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.scorer = nn.Linear(d_model, 1)

    def pool_span(self, span_hidden: torch.Tensor) -> torch.Tensor:
        if span_hidden.shape[0] == 1:
            return span_hidden[0]
        weights = F.softmax(self.scorer(span_hidden).squeeze(-1), dim=0)
        return torch.matmul(weights, span_hidden)


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L_q, D = query.shape
        L_k = key_value.shape[1]
        q = self.q_proj(query).view(B, L_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(key_value)
            .view(B, L_k, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(key_value)
            .view(B, L_k, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        valid = None
        if key_mask is not None:
            valid = key_mask[:, None, None, :].to(torch.bool)
        if attn_mask is not None:
            am = attn_mask[:, None, :, :].to(torch.bool)
            valid = am if valid is None else (valid & am)
        if valid is not None:
            any_valid = valid.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~valid, -1e4)
            weights = F.softmax(scores, dim=-1) * any_valid.to(scores.dtype)
        else:
            weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L_q, D)
        return self.o_proj(out)


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class EvidenceRouterLayer(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
        opt_self_attn_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.drop1(
            self.self_attn(
                self.norm1(x),
                self.norm1(x),
                key_mask=opt_mask,
                attn_mask=opt_self_attn_mask,
            )
        )
        x = x + self.drop2(self.cross_attn(self.norm2(x), memory, key_mask=memory_mask))
        x = x + self.drop3(self.ffn(self.norm3(x)))
        if opt_mask is not None:
            x = x * opt_mask.unsqueeze(-1).to(x.dtype)
        return x


class CrossFieldLayer(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, question_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.drop1(
            self.self_attn(self.norm1(x), self.norm1(x), key_mask=question_mask)
        )
        x = x + self.drop2(self.ffn(self.norm2(x)))
        if question_mask is not None:
            x = x * question_mask.unsqueeze(-1).to(x.dtype)
        return x


class TwoStageJointSchemaHead(nn.Module):
    """
    Quartz System-1 Joint Schema Decision Head (upgraded from `sift/python/src/head.py`):
      - 100% weight-name compatible with `sift` `e4b_v1` checkpoints (can warm-start directly!).
      - Adds **Two-Stage Sparse Evidence Routing** so System-1 inference stays O(1) memory &
        sub-25ms even over 1M-token contexts:
          * Instead of attending over all 1M `state_hidden` tokens, `evidence_memory` contains
            ONLY `[top_k_selected_block_tokens ; ponder_tokens]` (typically <= 1,028 tokens!).
          * Adds optional `block_scorer` head to re-rank blocks & map 1D `time_span` / `text_span`
            predictions directly back through `BlockMeta` wall-clock timestamps & char offsets!
    """

    def __init__(
        self,
        d_model: int = 2560,
        n_heads: int = 16,
        n_evidence_layers: int = 2,
        n_cross_field_layers: int = 2,
        dropout: float = 0.1,
        enable_box_v4: bool = False,
        vision_hidden_size: int = 768,
        refine_dim: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        ffn_dim = d_model * 2

        self.evidence_layers = nn.ModuleList(
            [
                EvidenceRouterLayer(d_model, n_heads, ffn_dim, dropout)
                for _ in range(n_evidence_layers)
            ]
        )
        self.evidence_final_norm = nn.LayerNorm(d_model)

        self.cross_field_layers = nn.ModuleList(
            [
                CrossFieldLayer(d_model, n_heads, ffn_dim, dropout)
                for _ in range(n_cross_field_layers)
            ]
        )
        self.cross_field_final_norm = nn.LayerNorm(d_model)

        self.option_scorer = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.beta_option_scorer = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.time_start_proj = nn.Linear(d_model, d_model)
        self.time_end_proj = nn.Linear(d_model, d_model)
        self.time_present_proj = nn.Linear(d_model, 1)

        self.box_q_proj = nn.Linear(d_model, d_model)
        self.box_k_proj = nn.Linear(d_model, d_model)
        self.box_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 2),
            nn.Linear(d_model * 2 + 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 5),
        )
        # Optional calibrated localization-quality head predicting P(IoU >= 0.5)
        self.box_iou_head = nn.Linear(d_model * 2 + 2, 1)
        nn.init.zeros_(self.box_iou_head.weight)
        nn.init.constant_(self.box_iou_head.bias, -0.5)

        # Optional v4 Spatial-Spread + Pre-Pool 71x71 SigLIP Local Refinement Head
        # (100% backwards-compatible: omitted unless `enable_box_v4=True`)
        self.enable_box_v4 = bool(enable_box_v4)
        self.refine_dim = int(refine_dim)
        if enable_box_v4:
            self.box_spread_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(d_model * 2 + 4),
                nn.Linear(d_model * 2 + 4, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4),
            )
            nn.init.zeros_(self.box_spread_head[3].weight)
            nn.init.zeros_(self.box_spread_head[3].bias)

            self.box_refine_q: nn.Module | None = nn.Linear(d_model, refine_dim)
            self.box_refine_k: nn.Module | None = nn.Linear(
                vision_hidden_size, refine_dim
            )
            self.box_refine_v: nn.Module | None = nn.Linear(
                vision_hidden_size, refine_dim
            )
            ref_in_dim = refine_dim * 2 + 8
            self.box_refine_mlp: nn.Module | None = nn.Sequential(
                nn.LayerNorm(ref_in_dim),
                nn.Linear(ref_in_dim, refine_dim),
                nn.GELU(),
                nn.Linear(refine_dim, 4),
            )
            nn.init.zeros_(self.box_refine_mlp[3].weight)
            nn.init.zeros_(self.box_refine_mlp[3].bias)
            self.box_refine_iou_head: nn.Module | None = nn.Linear(ref_in_dim, 1)
            nn.init.zeros_(self.box_refine_iou_head.weight)
            nn.init.constant_(self.box_refine_iou_head.bias, -0.5)
        else:
            self.box_spread_head = None
            self.box_refine_q = None
            self.box_refine_k = None
            self.box_refine_v = None
            self.box_refine_mlp = None
            self.box_refine_iou_head = None

        self.text_start_proj = nn.Linear(d_model, d_model)
        self.text_end_proj = nn.Linear(d_model, d_model)
        self.text_present_proj = nn.Linear(d_model, 1)

    @staticmethod
    def gather_selected_evidence_memory(
        full_hidden: torch.Tensor,  # [L, D]
        blocks: list[BlockMeta],
        selected_block_ids: list[int],
        ponder_positions: list[int],
        max_evidence_tokens: int = 1024,
    ) -> tuple[torch.Tensor, list[int]]:
        """
        Build compact O(k * 64) evidence memory from top-k selected blocks + `[PONDER]` registers
        rather than storing/attending over all 1M context tokens.
        Returns `(evidence_hidden [L_ev, D], source_token_indices)`.
        """
        seen: set[int] = set()
        indices: list[int] = []
        for bid in selected_block_ids:
            if 0 <= bid < len(blocks):
                blk = blocks[bid]
                for ti in range(blk.token_start, blk.token_end):
                    if ti not in seen and len(indices) < max_evidence_tokens:
                        seen.add(ti)
                        indices.append(ti)
        for pi in ponder_positions:
            if pi not in seen and 0 <= pi < full_hidden.shape[0]:
                seen.add(pi)
                indices.append(pi)
        indices.sort()
        idx_t = torch.tensor(indices, device=full_hidden.device, dtype=torch.long)
        return full_hidden[idx_t], indices

    def forward(
        self,
        evidence_hidden: torch.Tensor,  # [B, L_ev, D] (top-k selected blocks + PONDER)
        question_slots: torch.Tensor,  # [B, N_q, D]
        option_slots: torch.Tensor,  # [B, N_q, N_o, D]
        evidence_mask: torch.Tensor | None = None,
        question_mask: torch.Tensor | None = None,
        option_mask: torch.Tensor | None = None,
        media_frame_hidden: torch.Tensor | None = None,
        media_frame_mask: torch.Tensor | None = None,
        image_token_hidden: torch.Tensor | None = None,
        image_token_coords: torch.Tensor | None = None,
        image_token_mask: torch.Tensor | None = None,
        prepool_vision_hidden: torch.Tensor | None = None,  # [B, N_patch, 768]
        prepool_vision_coords: torch.Tensor | None = None,  # [B, N_patch, 2]
        prepool_vision_mask: torch.Tensor | None = None,  # [B, N_patch] bool
        prepool_vision_grid_hw: (
            torch.Tensor | None
        ) = None,  # [B, 2] long (grid_h, grid_w)
        text_token_hidden: torch.Tensor | None = None,
        text_token_mask: torch.Tensor | None = None,
        decision_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        B, N_q, N_o, D = option_slots.shape
        device = option_slots.device
        dtype = option_slots.dtype

        if question_mask is None:
            question_mask = torch.ones((B, N_q), dtype=torch.bool, device=device)
        if option_mask is None:
            option_mask = torch.ones((B, N_q, N_o), dtype=torch.bool, device=device)
        else:
            option_mask = option_mask & question_mask.unsqueeze(-1)

        q_ids = torch.arange(N_q, device=device).repeat_interleave(N_o)
        same_q = (
            (q_ids.unsqueeze(0) == q_ids.unsqueeze(1)).unsqueeze(0).expand(B, -1, -1)
        )

        flat_opt_mask = option_mask.view(B, N_q * N_o)
        flat_opts = option_slots.view(B, N_q * N_o, D) * flat_opt_mask.unsqueeze(-1).to(
            dtype
        )

        if N_o > 0 and flat_opt_mask.any():
            for layer in self.evidence_layers:
                flat_opts = layer(
                    flat_opts,
                    memory=evidence_hidden,
                    opt_mask=flat_opt_mask,
                    opt_self_attn_mask=same_q,
                    memory_mask=evidence_mask,
                )
            flat_opts = self.evidence_final_norm(flat_opts) * flat_opt_mask.unsqueeze(
                -1
            ).to(dtype)

        routed_opts = flat_opts.view(B, N_q, N_o, D)
        opt_counts = option_mask.sum(dim=2, keepdim=True).to(dtype).clamp(min=1.0)
        pooled_opts = routed_opts.sum(dim=2) / opt_counts
        q_enriched = (question_slots + pooled_opts) * question_mask.unsqueeze(-1).to(
            dtype
        )

        q_joint = q_enriched
        for layer in self.cross_field_layers:
            q_joint = layer(q_joint, question_mask=question_mask)
        q_joint = self.cross_field_final_norm(q_joint) * question_mask.unsqueeze(-1).to(
            dtype
        )

        q_exp = q_joint.unsqueeze(2).expand(-1, -1, N_o, -1)
        pair_feat = torch.cat([q_exp, routed_opts], dim=-1)
        opt_mask_f = option_mask.to(dtype)
        has_opts = option_mask.any(dim=-1)

        logits = self.option_scorer(pair_feat).squeeze(-1)
        if decision_temperature != 1.0:
            logits = logits / max(float(decision_temperature), 0.05)
        logits = logits.masked_fill(~option_mask, -1e4)
        alpha = (F.softplus(logits) + 1.0) * opt_mask_f
        strength = alpha.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        probs = alpha / strength
        k_valid = option_mask.sum(dim=-1).to(dtype).clamp(min=1.0)
        epistemic_uncertainty = (k_valid / strength.squeeze(-1)) * has_opts.to(dtype)

        beta_logits = self.beta_option_scorer(pair_feat)
        beta_alpha = (F.softplus(beta_logits) + 1.0) * opt_mask_f.unsqueeze(-1)
        beta_strength = beta_alpha.sum(dim=-1).clamp(min=1e-6)
        multi_probs = (beta_alpha[..., 0] / beta_strength) * opt_mask_f
        multi_epistemic_uncertainty = (2.0 / beta_strength) * opt_mask_f

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "alpha": alpha,
            "probs": probs,
            "epistemic_uncertainty": epistemic_uncertainty,
            "beta_logits": beta_logits,
            "beta_alpha": beta_alpha,
            "multi_probs": multi_probs,
            "multi_epistemic_uncertainty": multi_epistemic_uncertainty,
            "question_hidden": q_joint,
        }

        if media_frame_hidden is not None and media_frame_hidden.shape[1] > 0:
            scale = 1.0 / math.sqrt(D)
            s_log = (
                torch.bmm(
                    self.time_start_proj(q_joint), media_frame_hidden.transpose(1, 2)
                )
                * scale
            )
            e_log = (
                torch.bmm(
                    self.time_end_proj(q_joint), media_frame_hidden.transpose(1, 2)
                )
                * scale
            )
            if media_frame_mask is not None:
                fm = media_frame_mask.unsqueeze(1)
                s_log = s_log.masked_fill(~fm, -1e4)
                e_log = e_log.masked_fill(~fm, -1e4)
            out["time_start_logits"] = s_log
            out["time_end_logits"] = e_log
            out["time_present_logit"] = self.time_present_proj(q_joint).squeeze(-1)

        if (
            image_token_hidden is not None
            and image_token_coords is not None
            and image_token_hidden.shape[1] > 0
        ):
            scale = 1.0 / math.sqrt(D)
            q_b = self.box_q_proj(q_joint)
            k_b = self.box_k_proj(image_token_hidden)
            b_scores = torch.bmm(q_b, k_b.transpose(1, 2)) * scale
            if image_token_mask is not None:
                im = image_token_mask.unsqueeze(1)
                any_im = im.any(dim=-1, keepdim=True)
                b_scores = b_scores.masked_fill(~im, -1e4)
                b_att = F.softmax(b_scores, dim=-1) * any_im.to(dtype)
            else:
                b_att = F.softmax(b_scores, dim=-1)
            img_ctx = torch.bmm(b_att, image_token_hidden)
            coords_f = image_token_coords.to(dtype)
            center_att = torch.bmm(b_att, coords_f)  # [B, N_q, 2]
            box_in = torch.cat([q_joint, img_ctx, center_att], dim=-1)
            b_raw = self.box_mlp(box_in)  # [B, N_q, 5]
            out["box_present_logit"] = b_raw[..., 4]
            out["box_attn_logits"] = b_scores
            out["box_center_att"] = center_att
            out["box_token_coords"] = image_token_coords
            out["box_token_mask"] = image_token_mask

            if self.box_spread_head is not None:
                # 2nd-moment spatial spread from b_att: for uniform [x1, x2], width = 2*sqrt(3)*std!
                diff_sq = (
                    coords_f.unsqueeze(1) - center_att.unsqueeze(2)
                ) ** 2  # [B, N_q, N_img, 2]
                var_xy = (
                    (b_att.unsqueeze(-1) * diff_sq).sum(dim=2).clamp(min=1e-5)
                )  # [B, N_q, 2]
                wh_att = (3.4641016 * torch.sqrt(var_xy)).clamp(
                    min=0.015, max=1.0
                )  # [B, N_q, 2]
                spread_in = torch.cat([q_joint, img_ctx, center_att, wh_att], dim=-1)
                s_raw = self.box_spread_head(spread_in)
                cx_c = (
                    center_att[..., 0]
                    + 0.35 * wh_att[..., 0] * torch.tanh(s_raw[..., 0])
                ).clamp(0.0, 1.0)
                cy_c = (
                    center_att[..., 1]
                    + 0.35 * wh_att[..., 1] * torch.tanh(s_raw[..., 1])
                ).clamp(0.0, 1.0)
                bw_c = (
                    wh_att[..., 0] * torch.exp(s_raw[..., 2].clamp(-2.0, 2.0))
                ).clamp(0.005, 1.0)
                bh_c = (
                    wh_att[..., 1] * torch.exp(s_raw[..., 3].clamp(-2.0, 2.0))
                ).clamp(0.005, 1.0)
                cx, cy, bw, bh = cx_c, cy_c, bw_c, bh_c
                x1_c = (cx_c - 0.5 * bw_c).clamp(0.0, 1.0)
                y1_c = (cy_c - 0.5 * bh_c).clamp(0.0, 1.0)
                x2_c = (cx_c + 0.5 * bw_c).clamp(0.0, 1.0)
                y2_c = (cy_c + 0.5 * bh_c).clamp(0.0, 1.0)
                out["box_coarse_pred"] = torch.stack([x1_c, y1_c, x2_c, y2_c], dim=-1)
                out["box_wh_att"] = wh_att
            else:
                cx = (center_att[..., 0] + 0.5 * torch.tanh(b_raw[..., 0])).clamp(
                    0.0, 1.0
                )
                cy = (center_att[..., 1] + 0.5 * torch.tanh(b_raw[..., 1])).clamp(
                    0.0, 1.0
                )
                bw = torch.sigmoid(b_raw[..., 2])
                bh = torch.sigmoid(b_raw[..., 3])
                cx_c, cy_c, bw_c, bh_c = cx, cy, bw, bh

            iou_logit = self.box_iou_head(box_in).squeeze(-1)

            # Pre-Pool 71x71 SigLIP 12x12 ROI-Grid Local Refinement Head (`box_refine_*`):
            # Samples a scale-adaptive 12x12 (=144) grid of native 16x16px SigLIP patches spanning
            # `[cx_c +/- rx] x [cy_c +/- ry]` so BOTH tiny (1%) AND huge (90%) objects cover all 4 edges!
            if (
                self.box_refine_q is not None
                and self.box_refine_k is not None
                and self.box_refine_v is not None
                and self.box_refine_mlp is not None
                and prepool_vision_hidden is not None
                and prepool_vision_coords is not None
                and prepool_vision_hidden.shape[1] > 0
            ):
                B_sz, N_q_sz, _ = q_joint.shape
                N_p = prepool_vision_hidden.shape[1]
                G_roi = 12
                K_ref = G_roi * G_roi  # 144
                p_vis = prepool_vision_hidden.to(dtype)
                p_xy = prepool_vision_coords.to(dtype)  # [B, N_p, 2]
                if prepool_vision_mask is None:
                    p_mask = torch.ones((B_sz, N_p), dtype=torch.bool, device=device)
                else:
                    p_mask = prepool_vision_mask

                if prepool_vision_grid_hw is not None:
                    gh_p = (
                        prepool_vision_grid_hw[:, 0]
                        .to(device=device, dtype=torch.long)
                        .clamp(min=1)
                    )
                    gw_p = (
                        prepool_vision_grid_hw[:, 1]
                        .to(device=device, dtype=torch.long)
                        .clamp(min=1)
                    )
                else:
                    # Recover (grid_h, grid_w) from patch-0 coords `(0.5 / gw, 0.5 / gh)`
                    gw_p = (
                        torch.round(0.5 / p_xy[:, 0, 0].float().clamp(min=1e-4))
                        .long()
                        .clamp(min=1)
                    )
                    gh_p = (
                        torch.round(0.5 / p_xy[:, 0, 1].float().clamp(min=1e-4))
                        .long()
                        .clamp(min=1)
                    )

                n_valid_b = p_mask.sum(dim=-1).clamp(min=1)  # [B]
                rx = (0.75 * bw_c.float()).clamp(min=0.08)  # [B, N_q]
                ry = (0.75 * bh_c.float()).clamp(min=0.08)
                wx1 = (cx_c.float() - rx).clamp(0.0, 1.0)
                wx2 = (cx_c.float() + rx).clamp(0.0, 1.0)
                wy1 = (cy_c.float() - ry).clamp(0.0, 1.0)
                wy2 = (cy_c.float() + ry).clamp(0.0, 1.0)

                u_grid = (
                    torch.arange(G_roi, device=device, dtype=torch.float32) + 0.5
                ) / float(
                    G_roi
                )  # [12]
                # [B, N_q, 12]
                gx_s = wx1.unsqueeze(-1) + u_grid.view(1, 1, G_roi) * (
                    wx2 - wx1
                ).unsqueeze(-1)
                gy_s = wy1.unsqueeze(-1) + u_grid.view(1, 1, G_roi) * (
                    wy2 - wy1
                ).unsqueeze(-1)

                gw_f = gw_p.view(B_sz, 1, 1).float()
                gh_f = gh_p.view(B_sz, 1, 1).float()
                px_i = torch.floor(gx_s * gw_f).long().clamp(min=0)
                px_i = torch.minimum(px_i, gw_p.view(B_sz, 1, 1) - 1)
                py_i = torch.floor(gy_s * gh_f).long().clamp(min=0)
                py_i = torch.minimum(py_i, gh_p.view(B_sz, 1, 1) - 1)

                # Row-major 12x12 grid: [B, N_q, 12, 12] -> [B, N_q, 144]
                top_idx = (
                    py_i.unsqueeze(-1) * gw_p.view(B_sz, 1, 1, 1) + px_i.unsqueeze(-2)
                ).view(B_sz, N_q_sz, K_ref)
                top_idx = torch.minimum(top_idx, (n_valid_b - 1).view(B_sz, 1, 1))

                # Gather local patches & coordinates: [B, N_q, K_ref, ...]
                flat_idx_vis = top_idx.view(B_sz, N_q_sz * K_ref, 1).expand(
                    -1, -1, p_vis.shape[-1]
                )
                loc_vis = torch.gather(p_vis, 1, flat_idx_vis).view(
                    B_sz, N_q_sz, K_ref, -1
                )
                # Parameter-free per-patch RMSNorm (raw SigLIP pre-pool RMS is ~48 with outliers up to ~1800!)
                loc_rms = torch.rsqrt(
                    loc_vis.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6
                ).to(dtype)
                loc_vis = loc_vis * loc_rms
                flat_idx_xy = top_idx.view(B_sz, N_q_sz * K_ref, 1).expand(-1, -1, 2)
                loc_xy = torch.gather(p_xy, 1, flat_idx_xy).view(B_sz, N_q_sz, K_ref, 2)
                loc_mask = torch.gather(
                    p_mask, 1, top_idx.view(B_sz, N_q_sz * K_ref)
                ).view(B_sz, N_q_sz, K_ref)

                q_ref = self.box_refine_q(q_joint)  # [B, N_q, R]
                k_ref = self.box_refine_k(loc_vis)  # [B, N_q, K_ref, R]
                v_ref = self.box_refine_v(loc_vis)  # [B, N_q, K_ref, R]
                r_scale = 1.0 / math.sqrt(self.refine_dim)
                r_scores = (q_ref.unsqueeze(2) * k_ref).sum(
                    dim=-1
                ) * r_scale  # [B, N_q, K_ref]
                r_scores = r_scores.masked_fill(~loc_mask, -1e4)
                r_att = F.softmax(r_scores, dim=-1) * loc_mask.any(
                    dim=-1, keepdim=True
                ).to(dtype)

                ctx_ref = (r_att.unsqueeze(-1) * v_ref).sum(dim=2)  # [B, N_q, R]
                ctr_f = (r_att.unsqueeze(-1) * loc_xy).sum(dim=2)  # [B, N_q, 2]
                var_f = (
                    (r_att.unsqueeze(-1) * ((loc_xy - ctr_f.unsqueeze(2)) ** 2))
                    .sum(dim=2)
                    .clamp(min=1e-5)
                )
                wh_f = (3.4641016 * torch.sqrt(var_f)).clamp(min=0.01, max=1.0)
                coarse_geom = torch.stack([cx_c, cy_c, bw_c, bh_c], dim=-1)
                ref_in = torch.cat([q_ref, ctx_ref, ctr_f, wh_f, coarse_geom], dim=-1)
                d_ref = self.box_refine_mlp(ref_in)
                # Coarse-anchored zero-init residual: at step 0 (`d_ref=0`), `box_pred == box_coarse_pred`!
                cx = (cx_c + 0.35 * bw_c * torch.tanh(d_ref[..., 0])).clamp(0.0, 1.0)
                cy = (cy_c + 0.35 * bh_c * torch.tanh(d_ref[..., 1])).clamp(0.0, 1.0)
                bw = (bw_c * torch.exp(d_ref[..., 2].clamp(-1.5, 1.5))).clamp(
                    0.005, 1.0
                )
                bh = (bh_c * torch.exp(d_ref[..., 3].clamp(-1.5, 1.5))).clamp(
                    0.005, 1.0
                )
                if self.box_refine_iou_head is not None:
                    iou_logit = self.box_refine_iou_head(ref_in).squeeze(-1)
                out["box_refine_attn_logits"] = r_scores
                out["box_refine_coords"] = loc_xy
                out["box_refine_mask"] = loc_mask
                out["box_refine_center_att"] = ctr_f

            x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
            y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
            x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
            y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
            out["box_pred"] = torch.stack([x1, y1, x2, y2], dim=-1)
            out["box_iou_logit"] = iou_logit
            out["box_iou_conf"] = torch.sigmoid(iou_logit)

        if text_token_hidden is not None and text_token_hidden.shape[1] > 0:
            scale = 1.0 / math.sqrt(D)
            ts_log = (
                torch.bmm(
                    self.text_start_proj(q_joint), text_token_hidden.transpose(1, 2)
                )
                * scale
            )
            te_log = (
                torch.bmm(
                    self.text_end_proj(q_joint), text_token_hidden.transpose(1, 2)
                )
                * scale
            )
            if text_token_mask is not None:
                tm = text_token_mask.unsqueeze(1)
                ts_log = ts_log.masked_fill(~tm, -1e4)
                te_log = te_log.masked_fill(~tm, -1e4)
            out["text_start_logits"] = ts_log
            out["text_end_logits"] = te_log
            out["text_present_logit"] = self.text_present_proj(q_joint).squeeze(-1)

        return out


def router_supervision_loss(
    router_scores_by_layer: dict[int, torch.Tensor],  # layer_idx -> [B, H_kv, L_q, N_b]
    gold_block_mask: torch.Tensor,  # [B, N_b] float/bool (1.0 on gold evidence blocks)
) -> torch.Tensor:
    """
    Stage 3 Auxiliary Router Supervision Loss (SPEC.md §3):
    Binary cross-entropy on compressed-branch block routing scores against `gold_block_ids`
    so the sparse router learns directly which blocks carry decision-critical evidence.
    """
    losses = []
    for scores in router_scores_by_layer.values():
        # Pool across queries & KV heads -> [B, N_b]
        blk_logits = (
            torch.nan_to_num(scores.float(), nan=-20.0, neginf=-20.0)
            .max(dim=2)
            .values.mean(dim=1)
        )
        n_b = min(blk_logits.shape[-1], gold_block_mask.shape[-1])
        losses.append(
            F.binary_cross_entropy_with_logits(
                blk_logits[:, :n_b],
                gold_block_mask[:, :n_b].to(
                    device=blk_logits.device, dtype=torch.float32
                ),
            )
        )
    if not losses:
        return torch.zeros((), device=gold_block_mask.device)
    return torch.stack(losses).mean()
