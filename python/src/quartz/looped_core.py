from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_ckpt

from quartz.attention import GlobalKVSlabStore, QuartzGlobalAttention


@dataclass
class HybridLoopState:
    """
    Hybrid Cross-Loop KV State (SPEC.md §2.4):
      - `global_slabs`: Pass-1 context KV slabs for the 4 unique global layers (`5, 11, 17, 23`).
        Reused across loop passes r = 2..T so KV memory stays O(1) w.r.t. loop depth T!
      - `sliding_kvs`: Local 512-token ring-buffer KVs for unique sliding layers (`0..22`).
      - `pass_deltas`: Relative hidden-state change `||h^(r+1) - h^(r)|| / ||h^(r)||` per loop pass.
      - `selected_blocks_per_pass`: Top-k blocks retrieved on each loop pass (enables multi-hop trace!).
    """

    global_slabs: dict[int, GlobalKVSlabStore] = field(default_factory=dict)
    sliding_kvs: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
    pass_deltas: list[float] = field(default_factory=list)
    selected_blocks_per_pass: list[dict[int, torch.Tensor]] = field(
        default_factory=list
    )
    loops_executed: int = 1


class QuartzLoopedCore(nn.Module):
    """
    Prelude (0..11) / Looped Core (12..23) / Coda (24..41) loop controller (SPEC.md §2.4).

    Spans layers `12..23` (2 full 5:1 cycles, global layers `17` and `23`, strictly below
    Gemma 4 E4B's upper 18-layer KV-sharing zone `24..41`).

    Between pass r and r+1:
        h^(r+1) = h^(r) + tanh(beta_r) * sigmoid(W_loop(h^(r))) * Core(h^(r))
    with `beta_r = 0` at init so Pass 1 is identity-equivalent to the Stage 1 model and
    adding extra passes at init causes ZERO drift (`delta == 0.0`).
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        core_start: int = 12,
        core_end: int = 24,  # exclusive -> layers 12..23
        max_loops: int = 3,
        halt_delta_eps: float = 0.02,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.core_start = core_start
        self.core_end = core_end
        self.max_loops = max_loops
        self.halt_delta_eps = halt_delta_eps

        # Per-pass zero-initialized scalar gate `beta_r` for passes 2..max_loops
        self.beta = nn.Parameter(torch.zeros(max(max_loops - 1, 1)))
        # Per-token learned gate `W_loop`
        self.loop_gate = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.loop_gate.weight)
        nn.init.zeros_(self.loop_gate.bias)

    def apply_loop_update(
        self,
        h_prev: torch.Tensor,
        h_core_out: torch.Tensor,
        pass_idx: int,  # 1-indexed extra pass (1 for T=2, 2 for T=3)
    ) -> tuple[torch.Tensor, float]:
        """Compute gated residual update and relative hidden delta."""
        idx = min(pass_idx - 1, self.beta.numel() - 1)
        gate_w = self.loop_gate(h_prev.to(self.loop_gate.weight.dtype))
        gate = torch.tanh(self.beta[idx]) * torch.sigmoid(gate_w)
        delta = gate.to(h_prev.dtype) * h_core_out
        h_next = h_prev + delta
        with torch.no_grad():
            rel_delta = float(
                (delta.float().norm() / (h_prev.float().norm().clamp(min=1e-6))).item()
            )
        return h_next, rel_delta

    def run_core_pass(
        self,
        layers: nn.ModuleList,
        quartz_global_attns: dict[int, QuartzGlobalAttention],
        hidden_states: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
        pos_emb_sliding: tuple[torch.Tensor, torch.Tensor],
        pos_emb_full: tuple[torch.Tensor, torch.Tensor],
        query_positions: torch.LongTensor,
        sliding_mask: torch.Tensor | None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
        loop_state: HybridLoopState,
        regime: Literal["dense", "stream_linear", "nsa_dual"] = "nsa_dual",
        top_k: int | None = None,
        reuse_global_slabs: bool = False,
        grad_checkpoint: bool = False,
    ) -> torch.Tensor:
        """
        Execute one pass through layers `[core_start .. core_end)`.
        When `reuse_global_slabs=True` (passes 2..T), global layers `17` and `23` reuse
        Pass 1's context KV slabs from `loop_state.global_slabs` while re-querying the
        hot compressed p-RoPE index with the updated hidden state `hidden_states`!
        """
        h = hidden_states
        pass_selected: dict[int, torch.Tensor] = {}

        for li in range(self.core_start, self.core_end):
            layer = layers[li]
            pli = (
                per_layer_inputs[:, :, li, :] if per_layer_inputs is not None else None
            )

            if li in quartz_global_attns:
                qattn = quartz_global_attns[li]
                residual = h
                normed = layer.input_layernorm(h)

                # Hybrid Cross-Loop KV Sharing:
                # Pass 1 populates `loop_state.global_slabs[li]` (appending query tokens onto context).
                # Passes 2..T reuse Pass 1's global slabs WITHOUT duplicating context KV,
                # while re-querying the hot compressed index to discover 2nd/3rd-hop blocks!
                existing_slab = loop_state.global_slabs.get(li)
                if reuse_global_slabs and existing_slab is not None:
                    # Temporarily execute in KV-shared query-only mode against Pass-1 slab store
                    saved_flag = qattn.is_kv_shared
                    qattn.is_kv_shared = True
                    try:
                        attn_out, _ = qattn.forward_quartz(
                            hidden_states=normed,
                            position_embeddings=pos_emb_full,
                            query_positions=query_positions,
                            slab_store=existing_slab,
                            regime=regime,
                            top_k=top_k,
                        )
                    finally:
                        qattn.is_kv_shared = saved_flag
                else:
                    attn_out, updated_slab = qattn.forward_quartz(
                        hidden_states=normed,
                        position_embeddings=pos_emb_full,
                        query_positions=query_positions,
                        slab_store=existing_slab,
                        regime=regime,
                        top_k=top_k,
                    )
                    loop_state.global_slabs[li] = updated_slab

                if qattn.last_selected_blocks is not None:
                    pass_selected[li] = qattn.last_selected_blocks.detach()

                h = residual + layer.post_attention_layernorm(attn_out)

                # Standard Gemma 4 MLP + PLE + layer_scalar
                def _mlp_ple_tail(
                    x: torch.Tensor, _layer=layer, _pli=pli
                ) -> torch.Tensor:
                    r = x
                    x = r + _layer.post_feedforward_layernorm(
                        _layer.mlp(_layer.pre_feedforward_layernorm(x))
                    )
                    if (
                        getattr(_layer, "hidden_size_per_layer_input", 0)
                        and _pli is not None
                    ):
                        r = x
                        ple_h = _layer.act_fn(_layer.per_layer_input_gate(x)) * _pli
                        x = r + _layer.post_per_layer_input_norm(
                            _layer.per_layer_projection(ple_h)
                        )
                    return x * _layer.layer_scalar

                if grad_checkpoint and torch.is_grad_enabled() and h.requires_grad:
                    h = grad_ckpt(_mlp_ple_tail, h, use_reentrant=False)
                else:
                    h = _mlp_ple_tail(h)
            else:
                # Local sliding-window layer (already O(n), 512-token window)
                # Keep sliding-donor layer (core_end - 2) uncheckpointed so `shared_kv_states` is populated cleanly.
                if (
                    grad_checkpoint
                    and torch.is_grad_enabled()
                    and h.requires_grad
                    and li != (self.core_end - 2)
                ):

                    def _run_sl(
                        x: torch.Tensor, _layer=layer, _pli=pli
                    ) -> torch.Tensor:
                        return _layer(
                            hidden_states=x,
                            per_layer_input=_pli,
                            shared_kv_states=shared_kv_states,
                            position_embeddings=pos_emb_sliding,
                            attention_mask=sliding_mask,
                        )

                    h = grad_ckpt(_run_sl, h, use_reentrant=False)
                else:
                    h = layer(
                        hidden_states=h,
                        per_layer_input=pli,
                        shared_kv_states=shared_kv_states,
                        position_embeddings=pos_emb_sliding,
                        attention_mask=sliding_mask,
                    )

        loop_state.selected_blocks_per_pass.append(pass_selected)
        return h
