from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import Gemma4ForConditionalGeneration
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

from quartz.attention import GlobalKVSlabStore, QuartzGlobalAttention
from quartz.blocks import BlockMeta, build_typed_blocks
from quartz.head import SpanAttentionPooler, TwoStageJointSchemaHead
from quartz.looped_core import HybridLoopState, QuartzLoopedCore
from quartz.mtp import QuartzMTPDrafter


@dataclass
class QuartzForwardOutput:
    last_hidden_state: torch.Tensor  # [B, L_q, D]
    logits: torch.Tensor | None  # [B, L_q, V] (None on System-1 /v1/decide calls!)
    loop_state: HybridLoopState
    router_scores: dict[int, torch.Tensor]
    selected_blocks: dict[int, torch.Tensor]


def offload_ple_table_to_cpu(text_model: nn.Module) -> None:
    """
    Keep the giant 262,144 x (42 * 256) = 5.6 GB `embed_tokens_per_layer` lookup table on CPU
    (mirroring Quartz/Sift Rust's zero-VRAM mmap PLE gather!), transferring only the tiny
    `[B, L, 42, 256]` per-sequence slice to CUDA. Saves ~5.6 GB VRAM with 0.0 numerical diff!
    """
    if not hasattr(text_model, "embed_tokens_per_layer"):
        return
    text_model.embed_tokens_per_layer = text_model.embed_tokens_per_layer.to("cpu")
    orig_get_ple = text_model.get_per_layer_inputs

    def _cpu_gather_ple(
        input_ids: torch.LongTensor, inputs_embeds: torch.Tensor | None = None
    ):
        if input_ids is None:
            return orig_get_ple(input_ids, inputs_embeds)
        dev = input_ids.device
        ids_cpu = input_ids.detach().to("cpu")
        emb_tbl = text_model.embed_tokens_per_layer
        v_ple = int(
            getattr(
                text_model.config, "vocab_size_per_layer_input", emb_tbl.num_embeddings
            )
        )
        mask = ids_cpu >= v_ple
        safe_ids = torch.where(mask, torch.zeros_like(ids_cpu), ids_cpu)
        out = emb_tbl(safe_ids)
        out = out.reshape(
            *ids_cpu.shape,
            text_model.config.num_hidden_layers,
            text_model.hidden_size_per_layer_input,
        )
        return out.to(device=dev, non_blocking=True)

    text_model.get_per_layer_inputs = _cpu_gather_ple


class Quartz4BModel(nn.Module):
    """
    Unified `quartz-4b` Dual-Head Architecture on top of Gemma 4 E4B (42 layers, 5 local + 1 global x 7):
      - Prelude (layers 0..11, global layers 5, 11): T=1 always
      - Looped Core (layers 12..23, global layers 17, 23): T in {1, 2, 3} with zero-init per-token gates
        & Hybrid Cross-Loop KV sharing (strictly below E4B's upper 18-layer KV-sharing zone 24..41!)
      - Coda (layers 24..41, global layers 29, 35, 41): T=1 always, reusing layer 23's global KV slabs
      - System-1 Head: `TwoStageJointSchemaHead` + `[PONDER]` registers (never touches `lm_head`!)
      - System-2 Head: Isolated `lm_head` (262K vocab) + `QuartzMTPDrafter` (K=3 speculative heads)
    """

    def __init__(
        self,
        hf_model: Gemma4ForConditionalGeneration,
        num_ponder_tokens: int = 4,
        max_loops: int = 3,
        default_top_k: int = 16,
        mtp_steps: int = 3,
        mtp_intermediate: int = 2560,
        head_num_heads: int = 16,
        enable_box_v4: bool = False,
        refine_dim: int = 256,
    ):
        super().__init__()
        self.hf_model = hf_model
        self.text_model = hf_model.model.language_model
        self.lm_head = hf_model.lm_head
        self.text_cfg = self.text_model.config
        self.d_model = int(self.text_cfg.hidden_size)
        self.num_layers = int(self.text_cfg.num_hidden_layers)
        self.num_ponder_tokens = num_ponder_tokens

        partial_rotary = float(
            getattr(
                self.text_cfg,
                "rope_parameters",
                {},
            )
            .get("full_attention", {})
            .get("partial_rotary_factor", 0.25)
        )

        # Wrap all 7 global layers (5, 11, 17, 23, 29, 35, 41) with QuartzGlobalAttention.
        # Only unique global layers (5, 11, 17, 23) allocate a BlockCompressor;
        # KV-shared global layers (29, 35, 41) reuse layer 23's GlobalKVSlabStore!
        self.global_layer_indices: list[int] = []
        self.unique_global_layers: list[int] = []
        self.donor_global_layer: int = 23
        self.quartz_global_attns = nn.ModuleDict()

        for li, layer in enumerate(self.text_model.layers):
            ltype = self.text_cfg.layer_types[li]
            if ltype == "full_attention":
                self.global_layer_indices.append(li)
                is_shared = bool(getattr(layer.self_attn, "is_kv_shared_layer", False))
                if not is_shared:
                    self.unique_global_layers.append(li)
                    self.donor_global_layer = li
                self.quartz_global_attns[str(li)] = QuartzGlobalAttention(
                    base_attn=layer.self_attn,
                    layer_idx=li,
                    is_kv_shared=is_shared,
                    partial_rotary_factor=partial_rotary,
                    default_top_k=default_top_k,
                )

        # Looped Core spans 2 full local+global cycles strictly below the KV-sharing zone:
        #   - E4B (42 layers, 5:1, 18 KV-shared): core = 12..24 (global layers 17, 23)
        #   - E2B (35 layers, 4:1, 20 KV-shared): core = 5..15  (global layers 9, 14)
        core_end = self.num_layers - int(
            getattr(self.text_cfg, "num_kv_shared_layers", 18)
        )
        core_span = 10 if self.num_layers == 35 else 12
        core_start = max(0, core_end - core_span)
        self.looped_core = QuartzLoopedCore(
            hidden_size=self.d_model,
            core_start=core_start,
            core_end=core_end,
            max_loops=max_loops,
        )

        # Dual Output Heads
        self.ponder_embeds = nn.Parameter(
            torch.randn(num_ponder_tokens, self.d_model) * 0.02
        )
        self.question_pooler = SpanAttentionPooler(self.d_model)
        self.option_pooler = SpanAttentionPooler(self.d_model)
        vc = getattr(hf_model.config, "vision_config", None)
        vision_hidden_size = (
            int(getattr(vc, "hidden_size", 768)) if vc is not None else 768
        )
        self.schema_head = TwoStageJointSchemaHead(
            d_model=self.d_model,
            n_heads=head_num_heads,
            enable_box_v4=enable_box_v4,
            vision_hidden_size=vision_hidden_size,
            refine_dim=refine_dim,
        )
        self.mtp_drafter = QuartzMTPDrafter(
            hidden_size=self.d_model,
            num_draft_steps=mtp_steps,
            intermediate_size=mtp_intermediate,
            eps=float(self.text_cfg.rms_norm_eps),
        )

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str = "google/gemma-4-E4B-it",
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        **kwargs: Any,
    ) -> Quartz4BModel:
        hf = Gemma4ForConditionalGeneration.from_pretrained(checkpoint, dtype=dtype)
        model = cls(hf, **kwargs)
        model.to(device=device)
        # Keep newly added lightweight routing/loop/head params in FP32 or matching dtype cleanly
        return model

    def _run_global_layer(
        self,
        li: int,
        h: torch.Tensor,
        pli: torch.Tensor | None,
        pos_emb_full: tuple[torch.Tensor, torch.Tensor],
        query_positions: torch.LongTensor,
        loop_state: HybridLoopState,
        blocks: list[BlockMeta] | None,
        regime: Literal["dense", "stream_linear", "nsa_dual"],
        top_k: int | None,
        grad_checkpoint: bool = False,
    ) -> torch.Tensor:
        layer = self.text_model.layers[li]
        qattn: QuartzGlobalAttention = self.quartz_global_attns[str(li)]
        residual = h
        normed = layer.input_layernorm(h)

        if qattn.is_kv_shared:
            donor_store = loop_state.global_slabs[self.donor_global_layer]
            attn_out, _ = qattn.forward_quartz(
                hidden_states=normed,
                position_embeddings=pos_emb_full,
                query_positions=query_positions,
                slab_store=donor_store,
                blocks=blocks,
                regime=regime,
                top_k=top_k,
            )
        else:
            existing = loop_state.global_slabs.get(li)
            attn_out, updated = qattn.forward_quartz(
                hidden_states=normed,
                position_embeddings=pos_emb_full,
                query_positions=query_positions,
                slab_store=existing,
                blocks=blocks,
                regime=regime,
                top_k=top_k,
            )
            loop_state.global_slabs[li] = updated

        h = residual + layer.post_attention_layernorm(attn_out)

        def _mlp_ple_tail(x: torch.Tensor, _layer=layer, _pli=pli) -> torch.Tensor:
            r = x
            x = r + _layer.post_feedforward_layernorm(
                _layer.mlp(_layer.pre_feedforward_layernorm(x))
            )
            if getattr(_layer, "hidden_size_per_layer_input", 0) and _pli is not None:
                r = x
                ple_h = _layer.act_fn(_layer.per_layer_input_gate(x)) * _pli
                x = r + _layer.post_per_layer_input_norm(
                    _layer.per_layer_projection(ple_h)
                )
            return x * _layer.layer_scalar

        if grad_checkpoint and torch.is_grad_enabled() and h.requires_grad:
            return grad_ckpt(_mlp_ple_tail, h, use_reentrant=False)
        return _mlp_ple_tail(h)

    def forward_backbone(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_offset: int = 0,
        blocks: list[BlockMeta] | None = None,
        regime: Literal["dense", "stream_linear", "nsa_dual"] = "nsa_dual",
        num_loops: int = 1,
        top_k: int | None = None,
        adaptive_halt: bool = False,
        compute_lm_logits: bool = True,
        logits_last_n: int | None = None,
        grad_checkpoint: bool = False,
        loop_state: HybridLoopState | None = None,
    ) -> QuartzForwardOutput:
        """
        Execute Prelude (0..11) -> Looped Core (12..23, T=1..3) -> Coda (24..41).
        Guarantees exact numerical identity to Dense Gemma 4 E4B when
        `regime="dense"` OR (`regime="nsa_dual"`, `top_k >= N_blocks`, `alpha_cmp=0`, `gate_scale=0`, `beta=0`).
        """
        tm = self.text_model
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = tm.embed_tokens(input_ids)
        B, L, _ = inputs_embeds.shape
        device = inputs_embeds.device

        per_layer_inputs = None
        if tm.hidden_size_per_layer_input:
            raw_pli = tm.get_per_layer_inputs(input_ids, inputs_embeds)
            per_layer_inputs = tm.project_per_layer_inputs(inputs_embeds, raw_pli)

        query_positions = torch.arange(
            position_offset, position_offset + L, device=device, dtype=torch.long
        )
        position_ids = query_positions.unsqueeze(0).expand(B, -1)

        # Compute exact Gemma 4 rotary embeddings (sliding theta=10k, full p-RoPE theta=1M p=0.25)
        pos_emb_sliding = tm.rotary_emb(
            inputs_embeds, position_ids, layer_type="sliding_attention"
        )
        pos_emb_full = tm.rotary_emb(
            inputs_embeds, position_ids, layer_type="full_attention"
        )

        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        sliding_mask = create_sliding_window_causal_mask(**mask_kwargs)

        if loop_state is None:
            loop_state = HybridLoopState()

        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        eff_blocks = blocks if blocks is not None else build_typed_blocks(L)
        qattn_map = {int(k): v for k, v in self.quartz_global_attns.items()}

        h = inputs_embeds

        # 1. Prelude (layers 0..core_start-1): always T=1
        for li in range(0, self.looped_core.core_start):
            pli = (
                per_layer_inputs[:, :, li, :] if per_layer_inputs is not None else None
            )
            if li in qattn_map:
                h = self._run_global_layer(
                    li,
                    h,
                    pli,
                    pos_emb_full,
                    query_positions,
                    loop_state,
                    eff_blocks,
                    regime,
                    top_k,
                    grad_checkpoint=grad_checkpoint,
                )
            else:
                if grad_checkpoint and torch.is_grad_enabled() and h.requires_grad:

                    def _run_pre(
                        x: torch.Tensor, _layer=tm.layers[li], _pli=pli
                    ) -> torch.Tensor:
                        return _layer(
                            hidden_states=x,
                            per_layer_input=_pli,
                            shared_kv_states=shared_kv_states,
                            position_embeddings=pos_emb_sliding,
                            attention_mask=sliding_mask,
                        )

                    h = grad_ckpt(_run_pre, h, use_reentrant=False)
                else:
                    h = tm.layers[li](
                        hidden_states=h,
                        per_layer_input=pli,
                        shared_kv_states=shared_kv_states,
                        position_embeddings=pos_emb_sliding,
                        attention_mask=sliding_mask,
                    )

        # 2. Looped Core (layers core_start..core_end-1): T in {1, 2, 3} with Hybrid Cross-Loop KV Sharing
        eff_loops = max(1, min(num_loops, self.looped_core.max_loops))
        h = self.looped_core.run_core_pass(
            layers=tm.layers,
            quartz_global_attns=qattn_map,
            hidden_states=h,
            per_layer_inputs=per_layer_inputs,
            pos_emb_sliding=pos_emb_sliding,
            pos_emb_full=pos_emb_full,
            query_positions=query_positions,
            sliding_mask=sliding_mask,
            shared_kv_states=shared_kv_states,
            loop_state=loop_state,
            regime=regime,
            top_k=top_k,
            reuse_global_slabs=False,
            grad_checkpoint=grad_checkpoint,
        )
        loops_done = 1

        for pass_idx in range(1, eff_loops):
            # Pass a scratch copy of `shared_kv_states` so extra loop passes NEVER clobber
            # the Pass-1 sliding-attention donor KV before gating (guarantees exact 0.0
            # drift at init when beta == 0!).
            scratch_shared_kv = dict(shared_kv_states)
            h_core_out = self.looped_core.run_core_pass(
                layers=tm.layers,
                quartz_global_attns=qattn_map,
                hidden_states=h,
                per_layer_inputs=per_layer_inputs,
                pos_emb_sliding=pos_emb_sliding,
                pos_emb_full=pos_emb_full,
                query_positions=query_positions,
                sliding_mask=sliding_mask,
                shared_kv_states=scratch_shared_kv,
                loop_state=loop_state,
                regime=regime,
                top_k=top_k,
                reuse_global_slabs=True,
                grad_checkpoint=grad_checkpoint,
            )
            h, rel_delta = self.looped_core.apply_loop_update(
                h, h_core_out, pass_idx=pass_idx
            )
            loop_state.pass_deltas.append(rel_delta)
            loops_done += 1
            if adaptive_halt and rel_delta < self.looped_core.halt_delta_eps:
                break

        loop_state.loops_executed = loops_done

        # 3. Coda (layers core_end..num_layers-1): always T=1, preserving upper KV sharing
        for li in range(self.looped_core.core_end, self.num_layers):
            pli = (
                per_layer_inputs[:, :, li, :] if per_layer_inputs is not None else None
            )
            if li in qattn_map:
                h = self._run_global_layer(
                    li,
                    h,
                    pli,
                    pos_emb_full,
                    query_positions,
                    loop_state,
                    eff_blocks,
                    regime,
                    top_k,
                    grad_checkpoint=grad_checkpoint,
                )
            else:
                if grad_checkpoint and torch.is_grad_enabled() and h.requires_grad:

                    def _run_coda(
                        x: torch.Tensor, _layer=tm.layers[li], _pli=pli
                    ) -> torch.Tensor:
                        return _layer(
                            hidden_states=x,
                            per_layer_input=_pli,
                            shared_kv_states=shared_kv_states,
                            position_embeddings=pos_emb_sliding,
                            attention_mask=sliding_mask,
                        )

                    h = grad_ckpt(_run_coda, h, use_reentrant=False)
                else:
                    h = tm.layers[li](
                        hidden_states=h,
                        per_layer_input=pli,
                        shared_kv_states=shared_kv_states,
                        position_embeddings=pos_emb_sliding,
                        attention_mask=sliding_mask,
                    )

        last_hidden = tm.norm(h)
        logits = None
        if compute_lm_logits:
            h_lm = (
                last_hidden[:, -logits_last_n:, :]
                if logits_last_n is not None
                else last_hidden
            )
            logits = self.lm_head(h_lm)
            softcap = getattr(self.text_cfg, "final_logit_softcapping", None)
            if softcap is not None and softcap > 0:
                logits = torch.tanh(logits / softcap) * softcap

        router_scores = {
            li: qattn.last_router_scores
            for li, qattn in qattn_map.items()
            if qattn.last_router_scores is not None
        }
        selected_blocks = {
            li: qattn.last_selected_blocks
            for li, qattn in qattn_map.items()
            if qattn.last_selected_blocks is not None
        }

        return QuartzForwardOutput(
            last_hidden_state=last_hidden,
            logits=logits,
            loop_state=loop_state,
            router_scores=router_scores,
            selected_blocks=selected_blocks,
        )
