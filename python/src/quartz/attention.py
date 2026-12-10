from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from quartz.blocks import BlockMeta, Modality, build_typed_blocks


def prope_split_dims(
    head_dim: int = 512, partial_rotary_factor: float = 0.25
) -> tuple[int, int]:
    """
    Gemma 4 uses HuggingFace `rotate_half` proportional RoPE:
      - `half = head_dim // 2` (256 for E4B global layers)
      - `rope_angles = int(math.floor(partial_rotary_factor * head_dim / 2.0))` (64 for p=0.25)
      - Rotated 25% channels live at `[0 : rope_angles]` AND `[half : half + rope_angles]` (128 dims total)
      - Unrotated 75% pure-semantic channels live at `[rope_angles : half]` AND `[half + rope_angles : head_dim]` (384 dims)
    """
    half = head_dim // 2
    rope_angles = int(math.floor(partial_rotary_factor * head_dim / 2.0))
    return half, rope_angles


def extract_unrotated_prope(
    x: torch.Tensor,
    partial_rotary_factor: float = 0.25,
) -> torch.Tensor:
    """
    Extract the exact 75% unrotated semantic channels from a Gemma 4 global tensor `[..., head_dim]`.
    Zero phase cancellation: these dimensions have `inv_freq == 0` (`cos=1, sin=0`).
    """
    head_dim = x.shape[-1]
    half, r = prope_split_dims(head_dim, partial_rotary_factor)
    return torch.cat([x[..., r:half], x[..., half + r :]], dim=-1)


def extract_rotated_prope(
    x: torch.Tensor,
    partial_rotary_factor: float = 0.25,
) -> torch.Tensor:
    """Extract the exact 25% rotated positional channels `[0:r] U [half:half+r]`."""
    head_dim = x.shape[-1]
    half, r = prope_split_dims(head_dim, partial_rotary_factor)
    return torch.cat([x[..., :r], x[..., half : half + r]], dim=-1)


def apply_lazy_prope(
    k_pre_rope: torch.Tensor,  # [..., head_dim]
    cos: torch.Tensor,  # broadcastable [..., head_dim]
    sin: torch.Tensor,  # broadcastable [..., head_dim]
    partial_rotary_factor: float = 0.25,
) -> torch.Tensor:
    """
    Apply proportional RoPE lazily ONLY to the 25% rotated channels `[0:r]` and `[half:half+r]`,
    leaving the 75% unrotated content slice untouched. Exact mathematical equivalence to full
    `apply_rotary_pos_emb` on Gemma 4 global layers, while saving 75% of trig/multiply ops.
    """
    head_dim = k_pre_rope.shape[-1]
    half, r = prope_split_dims(head_dim, partial_rotary_factor)
    x1 = k_pre_rope[..., :r]
    x2 = k_pre_rope[..., half : half + r]
    c1 = cos[..., :r]
    s1 = sin[..., :r]
    c2 = cos[..., half : half + r]
    s2 = sin[..., half : half + r]

    rot1 = x1 * c1 - x2 * s1
    rot2 = x2 * c2 + x1 * s2
    return torch.cat(
        [rot1, k_pre_rope[..., r:half], rot2, k_pre_rope[..., half + r :]],
        dim=-1,
    )


def prope_contiguous_perm_indices(
    head_dim: int = 512, partial_rotary_factor: float = 0.25
) -> torch.LongTensor:
    """
    Permutation mapping Gemma 4 `rotate_half` layout -> contiguous `[rot_lo(64), rot_hi(64), unrot(384)]`.
    Used at `.qmodel` export time so Rust/CUDA/Metal/AVX-512 kernels read the 75% content slice
    and 25% rotary slice as single contiguous spans with zero gather overhead.
    """
    half, r = prope_split_dims(head_dim, partial_rotary_factor)
    idx = (
        list(range(0, r))
        + list(range(half, half + r))
        + list(range(r, half))
        + list(range(half + r, head_dim))
    )
    return torch.tensor(idx, dtype=torch.long)


class BlockCompressor(nn.Module):
    """
    Unrotated p-RoPE Block Compressor (SPEC.md §2.3):
      k_b^cmp = Mean(K_b^content) + alpha_cmp * MLP_cmp(Mean(K_b^content)) + e_mod(b)
      v_b^cmp = Mean(V_b)         + alpha_cmp * MLP_v(Mean(V_b))

    Initialized with `alpha_cmp = 0.0` and `e_mod = 0.0` so Stage 1 starts cleanly as
    exact parameter-free MoBA mean-pooling over the 75% unrotated semantic channels.
    """

    def __init__(
        self,
        num_kv_heads: int = 2,
        head_dim: int = 512,
        partial_rotary_factor: float = 0.25,
        mlp_ratio: float = 1.0,
    ):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        half, r = prope_split_dims(head_dim, partial_rotary_factor)
        self.content_dim = (half - r) * 2  # 384 for head_dim=512, p=0.25

        k_hid = max(64, int(self.content_dim * mlp_ratio))
        v_hid = max(64, int(head_dim * mlp_ratio))

        self.k_mlp = nn.Sequential(
            nn.Linear(self.content_dim, k_hid),
            nn.GELU(),
            nn.Linear(k_hid, self.content_dim),
        )
        self.v_mlp = nn.Sequential(
            nn.Linear(head_dim, v_hid),
            nn.GELU(),
            nn.Linear(v_hid, head_dim),
        )
        # Zero-initialized residual scale & 3-way modality embedding (text / vision / audio)
        self.alpha_cmp = nn.Parameter(torch.zeros(1))
        self.modality_embed = nn.Embedding(3, self.content_dim)
        nn.init.zeros_(self.modality_embed.weight)

    def compress_blocks(
        self,
        k_pre_rope: torch.Tensor,  # [B, H_kv, L, head_dim]
        v: torch.Tensor,  # [B, H_kv, L, head_dim]
        blocks: list[BlockMeta],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compress variable-length typed blocks into:
          k_cmp: [B, H_kv, N_blocks, content_dim (384)]
          v_cmp: [B, H_kv, N_blocks, head_dim (512)]
        """
        B, H_kv, L, D = k_pre_rope.shape
        device = k_pre_rope.device
        dtype = k_pre_rope.dtype

        k_content = extract_unrotated_prope(
            k_pre_rope, self.partial_rotary_factor
        )  # [B, H_kv, L, 384]

        # Fast vectorized path when all blocks have uniform size (common text-only case)
        n_blocks = len(blocks)
        if n_blocks == 0:
            return (
                torch.empty((B, H_kv, 0, self.content_dim), device=device, dtype=dtype),
                torch.empty((B, H_kv, 0, D), device=device, dtype=dtype),
            )

        first_len = blocks[0].num_tokens
        uniform = (
            all(b.num_tokens == first_len for b in blocks)
            and blocks[0].token_start == 0
            and blocks[-1].token_end == L
        )
        if uniform:
            k_mean = k_content.view(
                B, H_kv, n_blocks, first_len, self.content_dim
            ).mean(dim=3)
            v_mean = v.view(B, H_kv, n_blocks, first_len, D).mean(dim=3)
        else:
            k_means = []
            v_means = []
            for blk in blocks:
                s, e = blk.token_start, min(blk.token_end, L)
                k_means.append(k_content[:, :, s:e, :].mean(dim=2))
                v_means.append(v[:, :, s:e, :].mean(dim=2))
            k_mean = torch.stack(k_means, dim=2)  # [B, H_kv, N_b, 384]
            v_mean = torch.stack(v_means, dim=2)  # [B, H_kv, N_b, 512]

        mod_ids = torch.tensor(
            [int(b.modality) for b in blocks], device=device, dtype=torch.long
        )
        e_mod = self.modality_embed(mod_ids).to(dtype=dtype)  # [N_b, 384]

        alpha = self.alpha_cmp.to(dtype=dtype)
        # Cast through compressor parameter dtype safely
        p_dtype = self.k_mlp[0].weight.dtype
        k_delta = self.k_mlp(k_mean.to(p_dtype)).to(dtype)
        v_delta = self.v_mlp(v_mean.to(p_dtype)).to(dtype)

        k_cmp = k_mean + alpha * k_delta + e_mod[None, None, :, :]
        v_cmp = v_mean + alpha * v_delta
        return k_cmp, v_cmp


@dataclass
class GlobalKVSlabStore:
    """
    Two-tier per-layer KV state for one unique global layer (`5, 11, 17, 23`):
      - Hot tier: `k_cmp` [B, H_kv, N_blocks, 384], `v_cmp` [B, H_kv, N_blocks, 512]
      - Cold tier: pre-RoPE `k_pre_rope` [B, H_kv, L, 512], `v` [B, H_kv, L, 512]
      - `blocks`: `BlockMeta` table
    """

    k_cmp: torch.Tensor
    v_cmp: torch.Tensor
    k_pre_rope: torch.Tensor
    v: torch.Tensor
    blocks: list[BlockMeta]
    cos_full: torch.Tensor | None = None
    sin_full: torch.Tensor | None = None


class QuartzGlobalAttention(nn.Module):
    """
    Drop-in wrapper around a pretrained `Gemma4TextAttention` on global layers
    (`5, 11, 17, 23, 29, 35, 41`):
      - Unique global layers (`5, 11, 17, 23`) own a `BlockCompressor` and populate a
        two-tier `GlobalKVSlabStore` (hot compressed unrotated index + cold pre-RoPE slabs).
      - KV-shared global layers (`29, 35, 41`) reuse layer 23's `GlobalKVSlabStore`
        while applying their own `q_proj`, `q_norm`, `o_proj`, and query gate `W_g`.
      - Supports 3 execution regimes:
          1. `"dense"`: Exact Gemma 4 dense attention (parity reference).
          2. `"stream_linear"`: Linear context ingestion attending only to compressed block
             summaries + recent local window (zero quadratic global attention).
          3. `"nsa_dual"`: Dual-branch NSA (compressed branch `O_cmp` + top-k selected
             cold-slab branch `O_sel` with lazy 25% p-RoPE + learned query gate `W_g`).
      - At init (`alpha_cmp=0`, `gate_scale=0`), `"nsa_dual"` with `top_k >= N_blocks`
        is numerically identical to Dense Gemma 4 E4B.
    """

    def __init__(
        self,
        base_attn: nn.Module,
        layer_idx: int,
        is_kv_shared: bool = False,
        partial_rotary_factor: float = 0.25,
        default_top_k: int = 16,
        local_window_tokens: int = 512,
        block_size: int = 64,
    ):
        super().__init__()
        self.base_attn = base_attn
        self.layer_idx = layer_idx
        self.is_kv_shared = is_kv_shared
        self.partial_rotary_factor = partial_rotary_factor
        self.default_top_k = default_top_k
        self.local_window_tokens = local_window_tokens
        self.block_size = block_size

        self.head_dim = int(base_attn.head_dim)
        self.num_heads = int(base_attn.q_proj.out_features // self.head_dim)
        if hasattr(base_attn, "k_proj") and base_attn.k_proj is not None:
            self.num_kv_heads = int(base_attn.k_proj.out_features // self.head_dim)
        else:
            self.num_kv_heads = int(getattr(base_attn.config, "num_key_value_heads", 2))
        self.hidden_size = int(base_attn.q_proj.in_features)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = float(getattr(base_attn, "scaling", 1.0))

        half, r = prope_split_dims(self.head_dim, partial_rotary_factor)
        self.content_dim = (half - r) * 2
        # Scale correction when scoring 384-dim unrotated slice vs 512-dim full head
        self.content_scale = self.scaling * math.sqrt(self.head_dim / self.content_dim)

        self.compressor = (
            None
            if is_kv_shared
            else BlockCompressor(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                partial_rotary_factor=partial_rotary_factor,
            )
        )

        # Learned per-head query gate: O = (1 - g_cmp) * O_sel + g_cmp * O_cmp
        # where g_cmp = tanh(gate_scale) * sigmoid(W_g(q_hidden))
        # Initializing gate_scale = 0.0 guarantees EXACT identity to Dense E4B when top_k >= N_blocks!
        self.query_gate = nn.Linear(self.hidden_size, self.num_heads)
        nn.init.zeros_(self.query_gate.weight)
        nn.init.zeros_(self.query_gate.bias)
        self.gate_scale = nn.Parameter(torch.zeros(self.num_heads))

        self.last_router_scores: torch.Tensor | None = None
        self.last_selected_blocks: torch.Tensor | None = None

    def project_qkv_pre_rope(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Project Q (post-norm + post-p-RoPE) and K_pre_rope (post-k_norm, pre-RoPE), V (post-v_norm)."""
        B, L, _ = hidden_states.shape
        cos, sin = position_embeddings

        q = self.base_attn.q_proj(hidden_states).view(
            B, L, self.num_heads, self.head_dim
        )
        q = self.base_attn.q_norm(q)
        q = apply_lazy_prope(
            q, cos.unsqueeze(2), sin.unsqueeze(2), self.partial_rotary_factor
        )
        q = q.transpose(1, 2)  # [B, H, L, D]

        if self.is_kv_shared:
            return q, None, None

        k = self.base_attn.k_proj(hidden_states).view(
            B, L, self.num_kv_heads, self.head_dim
        )
        k = self.base_attn.k_norm(k).transpose(1, 2)  # [B, H_kv, L, D] PRE-ROPE!

        v = self.base_attn.v_proj(hidden_states).view(
            B, L, self.num_kv_heads, self.head_dim
        )
        v = self.base_attn.v_norm(v).transpose(1, 2)  # [B, H_kv, L, D]
        return q, k, v

    @staticmethod
    def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return x
        B, H_kv, L, D = x.shape
        return (
            x[:, :, None, :, :]
            .expand(B, H_kv, n_rep, L, D)
            .reshape(B, H_kv * n_rep, L, D)
        )

    def _compute_compressed_branch(
        self,
        q: torch.Tensor,  # [B, H, L_q, D]
        k_cmp: torch.Tensor,  # [B, H_kv, N_b, 384]
        v_cmp: torch.Tensor,  # [B, H_kv, N_b, 512]
        query_positions: torch.LongTensor,  # [L_q]
        blocks: list[BlockMeta],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute compressed-branch attention `O_cmp` and causal block-routing scores
        `router_scores` [B, H_kv, L_q, N_b] using ONLY the unrotated 75% content dims.
        A query at position `p` may attend to any block whose `token_start <= p`.
        """
        B, H, L_q, D = q.shape
        N_b = k_cmp.shape[2]
        q_content = extract_unrotated_prope(
            q, self.partial_rotary_factor
        )  # [B, H, L_q, 384]
        k_cmp_rep = self._repeat_kv(k_cmp, self.num_kv_groups)  # [B, H, N_b, 384]
        v_cmp_rep = self._repeat_kv(v_cmp, self.num_kv_groups)  # [B, H, N_b, 512]

        scores = (
            torch.matmul(q_content, k_cmp_rep.transpose(-2, -1)) * self.content_scale
        )  # [B, H, L_q, N_b]

        # Causal block mask: block b is visible to query at pos p iff block.token_start <= p
        blk_starts = torch.tensor(
            [b.token_start for b in blocks], device=q.device, dtype=torch.long
        )
        causal_blk = blk_starts.unsqueeze(0) <= query_positions.unsqueeze(
            1
        )  # [L_q, N_b]
        scores = scores.masked_fill(~causal_blk[None, None, :, :], float("-inf"))

        weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
        weights = torch.nan_to_num(weights, nan=0.0)
        o_cmp = torch.matmul(weights, v_cmp_rep)  # [B, H, L_q, D]

        # Aggregate scores across GQA head groups for KV-head block selection: [B, H_kv, L_q, N_b]
        router_scores = scores.view(
            B, self.num_kv_heads, self.num_kv_groups, L_q, N_b
        ).mean(dim=2)
        return o_cmp, router_scores

    def forward_quartz(
        self,
        hidden_states: torch.Tensor,  # [B, L_q, hidden_size]
        position_embeddings: tuple[
            torch.Tensor, torch.Tensor
        ],  # (cos, sin) for query tokens
        query_positions: torch.LongTensor,  # [L_q] absolute positions
        slab_store: GlobalKVSlabStore | None = None,
        blocks: list[BlockMeta] | None = None,
        regime: Literal["dense", "stream_linear", "nsa_dual"] = "nsa_dual",
        top_k: int | None = None,
        always_include_recent_blocks: int = 2,
    ) -> tuple[torch.Tensor, GlobalKVSlabStore]:
        """
        Execute Quartz global attention and return `(o_proj_out, updated_slab_store)`.
        """
        B, L_q, _ = hidden_states.shape
        cos_q, sin_q = position_embeddings
        q, k_new_pre, v_new = self.project_qkv_pre_rope(
            hidden_states, position_embeddings
        )

        # Build or update two-tier slab store
        if self.is_kv_shared:
            if slab_store is None:
                raise ValueError(
                    f"KV-shared global layer {self.layer_idx} requires donor slab_store"
                )
            store = slab_store
        else:
            assert (
                k_new_pre is not None
                and v_new is not None
                and self.compressor is not None
            )
            if slab_store is None:
                eff_blocks = (
                    blocks
                    if blocks is not None
                    else build_typed_blocks(L_q, text_block_size=self.block_size)
                )
                k_cmp, v_cmp = self.compressor.compress_blocks(
                    k_new_pre, v_new, eff_blocks
                )
                store = GlobalKVSlabStore(
                    k_cmp=k_cmp,
                    v_cmp=v_cmp,
                    k_pre_rope=k_new_pre,
                    v=v_new,
                    blocks=eff_blocks,
                    cos_full=cos_q,
                    sin_full=sin_q,
                )
            else:
                # Append new query/decode tokens onto existing cold store + compress new blocks
                prev_len = slab_store.k_pre_rope.shape[2]
                k_all_pre = torch.cat([slab_store.k_pre_rope, k_new_pre], dim=2)
                v_all = torch.cat([slab_store.v, v_new], dim=2)
                cos_all = (
                    torch.cat([slab_store.cos_full, cos_q], dim=1)
                    if slab_store.cos_full is not None
                    else cos_q
                )
                sin_all = (
                    torch.cat([slab_store.sin_full, sin_q], dim=1)
                    if slab_store.sin_full is not None
                    else sin_q
                )
                new_blocks = build_typed_blocks(L_q, text_block_size=self.block_size)
                shifted_new: list[BlockMeta] = []
                base_bid = len(slab_store.blocks)
                base_page = (
                    slab_store.blocks[-1].cold_page_start
                    + slab_store.blocks[-1].cold_page_count
                    if slab_store.blocks
                    else 0
                )
                for nb in new_blocks:
                    shifted_new.append(
                        BlockMeta(
                            block_id=base_bid + nb.block_id,
                            modality=nb.modality,
                            token_start=prev_len + nb.token_start,
                            token_end=prev_len + nb.token_end,
                            cold_page_start=base_page + nb.cold_page_start,
                            cold_page_count=nb.cold_page_count,
                            start_ms=nb.start_ms,
                            end_ms=nb.end_ms,
                            frame_idx=nb.frame_idx,
                            is_gold=nb.is_gold,
                        )
                    )
                k_cmp_new, v_cmp_new = self.compressor.compress_blocks(
                    k_new_pre, v_new, new_blocks
                )
                store = GlobalKVSlabStore(
                    k_cmp=torch.cat([slab_store.k_cmp, k_cmp_new], dim=2),
                    v_cmp=torch.cat([slab_store.v_cmp, v_cmp_new], dim=2),
                    k_pre_rope=k_all_pre,
                    v=v_all,
                    blocks=slab_store.blocks + shifted_new,
                    cos_full=cos_all,
                    sin_full=sin_all,
                )

        L_kv = store.k_pre_rope.shape[2]
        kv_positions = torch.arange(L_kv, device=hidden_states.device, dtype=torch.long)

        # --- Regime 1: Dense reference ---
        if regime == "dense":
            assert store.cos_full is not None and store.sin_full is not None
            k_rot = apply_lazy_prope(
                store.k_pre_rope,
                store.cos_full[:, :L_kv].unsqueeze(1),
                store.sin_full[:, :L_kv].unsqueeze(1),
                self.partial_rotary_factor,
            )
            k_rep = self._repeat_kv(k_rot, self.num_kv_groups)
            v_rep = self._repeat_kv(store.v, self.num_kv_groups)
            causal = kv_positions.unsqueeze(0) <= query_positions.unsqueeze(
                1
            )  # [L_q, L_kv]
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=causal, scale=self.scaling
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, L_q, -1)
            return self.base_attn.o_proj(attn_out), store

        # --- Compressed Branch (used by both stream_linear & nsa_dual) ---
        o_cmp, router_scores = self._compute_compressed_branch(
            q, store.k_cmp, store.v_cmp, query_positions, store.blocks
        )
        self.last_router_scores = router_scores

        # --- Regime 2: Stream-Linear Prefill (compressed blocks + local 512-tok window) ---
        if regime == "stream_linear":
            assert store.cos_full is not None and store.sin_full is not None
            # Only materialize rotated K for the recent local window tokens
            min_q = int(query_positions.min().item())
            win_start = max(0, min_q - self.local_window_tokens + 1)
            k_win_pre = store.k_pre_rope[:, :, win_start:L_kv, :]
            v_win = store.v[:, :, win_start:L_kv, :]
            k_win_rot = apply_lazy_prope(
                k_win_pre,
                store.cos_full[:, win_start:L_kv].unsqueeze(1),
                store.sin_full[:, win_start:L_kv].unsqueeze(1),
                self.partial_rotary_factor,
            )
            k_win_rep = self._repeat_kv(k_win_rot, self.num_kv_groups)
            v_win_rep = self._repeat_kv(v_win, self.num_kv_groups)
            win_pos = kv_positions[win_start:L_kv]
            win_mask = (win_pos.unsqueeze(0) <= query_positions.unsqueeze(1)) & (
                win_pos.unsqueeze(0)
                > (query_positions.unsqueeze(1) - self.local_window_tokens)
            )
            o_win = F.scaled_dot_product_attention(
                q, k_win_rep, v_win_rep, attn_mask=win_mask, scale=self.scaling
            )
            g_raw = torch.sigmoid(
                self.query_gate(hidden_states.to(self.query_gate.weight.dtype))
            )
            g_cmp = (
                (torch.tanh(self.gate_scale)[None, None, :] * g_raw)
                .transpose(1, 2)
                .unsqueeze(-1)
                .to(q.dtype)
            )
            # In stream_linear mode, blend compressed gist and local exact window
            attn_out = (1.0 - g_cmp) * o_win + g_cmp * o_cmp
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, L_q, -1)
            return self.base_attn.o_proj(attn_out), store

        # --- Regime 3: NSA Dual-Branch (Compressed + Top-k Selected Cold Slabs + Lazy p-RoPE) ---
        N_b = len(store.blocks)
        k_sel = min(top_k if top_k is not None else self.default_top_k, N_b)

        # Select top-k blocks per (batch, kv_head) using query-pooled or per-query routing.
        # For query/decision/decode slices, union top-k across queries in the chunk (plus recent blocks)
        # so cold-slab gather is contiguous & hardware-friendly!
        agg_scores = (
            torch.nan_to_num(router_scores, nan=-1e9, neginf=-1e9).max(dim=2).values
        )  # [B, H_kv, N_b]
        if k_sel >= N_b:
            sel_blk_ids = (
                torch.arange(N_b, device=hidden_states.device)
                .view(1, 1, N_b)
                .expand(B, self.num_kv_heads, N_b)
            )
        else:
            # Always keep the most recent `always_include_recent_blocks` blocks for local continuity
            forced = min(always_include_recent_blocks, k_sel)
            if forced > 0:
                boost = agg_scores.clone()
                boost[:, :, N_b - forced :] = 1e9
                _, sel_blk_ids = torch.topk(boost, k=k_sel, dim=-1, sorted=False)
            else:
                _, sel_blk_ids = torch.topk(agg_scores, k=k_sel, dim=-1, sorted=False)
            sel_blk_ids, _ = torch.sort(sel_blk_ids, dim=-1)

        self.last_selected_blocks = sel_blk_ids

        # Gather selected cold-slab tokens, apply LAZY 25% p-RoPE ONLY to gathered tokens, run exact attn
        assert store.cos_full is not None and store.sin_full is not None
        o_sel = torch.zeros_like(q)
        for b in range(B):
            for kvh in range(self.num_kv_heads):
                bids = sel_blk_ids[b, kvh].tolist()
                tok_indices: list[int] = []
                for bid in bids:
                    blk = store.blocks[bid]
                    tok_indices.extend(range(blk.token_start, min(blk.token_end, L_kv)))
                idx_t = torch.tensor(
                    tok_indices, device=hidden_states.device, dtype=torch.long
                )

                k_gathered_pre = store.k_pre_rope[
                    b : b + 1, kvh : kvh + 1, idx_t, :
                ]  # [1, 1, L_sel, D]
                v_gathered = store.v[b : b + 1, kvh : kvh + 1, idx_t, :]
                cos_g = store.cos_full[b : b + 1, idx_t, :].unsqueeze(1)
                sin_g = store.sin_full[b : b + 1, idx_t, :].unsqueeze(1)
                k_gathered_rot = apply_lazy_prope(
                    k_gathered_pre, cos_g, sin_g, self.partial_rotary_factor
                )

                h0 = kvh * self.num_kv_groups
                h1 = h0 + self.num_kv_groups
                q_grp = q[b : b + 1, h0:h1, :, :]  # [1, G, L_q, D]
                k_grp = k_gathered_rot.expand(1, self.num_kv_groups, -1, -1)
                v_grp = v_gathered.expand(1, self.num_kv_groups, -1, -1)

                causal_sel = idx_t.unsqueeze(0) <= query_positions.unsqueeze(
                    1
                )  # [L_q, L_sel]
                o_sel[b : b + 1, h0:h1, :, :] = F.scaled_dot_product_attention(
                    q_grp, k_grp, v_grp, attn_mask=causal_sel, scale=self.scaling
                )

        # Learned Query Gate: O = (1 - g_cmp) * O_sel + g_cmp * O_cmp
        # At init (`gate_scale = 0`), `g_cmp == 0`, so `O == O_sel` (exact Dense E4B parity when k_sel == N_b!)
        g_raw = torch.sigmoid(
            self.query_gate(hidden_states.to(self.query_gate.weight.dtype))
        )  # [B, L_q, H]
        g_cmp = (
            (torch.tanh(self.gate_scale)[None, None, :] * g_raw)
            .transpose(1, 2)
            .unsqueeze(-1)
            .to(q.dtype)
        )
        attn_out = (1.0 - g_cmp) * o_sel + g_cmp * o_cmp
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L_q, -1)
        return self.base_attn.o_proj(attn_out), store
