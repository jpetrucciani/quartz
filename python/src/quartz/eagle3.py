"""
True EAGLE-3 Weight-Tied Recurrent Attention + 3-Layer Feature Fusion Drafter (`quartz` V3).

Engineered for 1-to-1 numerical parity with pure-Rust CUDA & CPU (`quartz-rt`):
  1. Multi-layer feature fusion (`fc_fuse`): taps 3 backbone layers `[L//3, 2L//3, L-1]`,
     RMSNorms each (`tap_norms.{0,1,2}`), concatenates `[3*D]`, and projects to `[D]`.
  2. Recurrent weight-tied EAGLE-3 layer (12.6 MB Q4_0 on 2B / 33.2 MB Q4_0 on 4B — 100% L2/L3 resident!):
       - `x = fusion_proj([RMSNorm(h_prev), RMSNorm(embed_next)])`
       - Causal GQA Self-Attention (`n_heads=8, kv_heads=2, head_dim=128`, standard 100% RoPE theta=10000,
         Gemma-4-style `q_norm`, `k_norm`, unweighted `v_norm`, `scale=1.0` -> reuses exact Rust GQA kernels!)
       - `m = x + o_proj(attn_out)`
       - `h_raw = m + down_proj(gelu_tanh(gate_proj(mlp_norm(m))) * up_proj(mlp_norm(m)))`
       - `h_out = final_norm(h_raw)` -> feeds into shared `32K` shortlist `lm_head` AND next recurrent step!
  3. Supports BOTH arbitrary-depth linear chains (`K = 1..6`) AND 8-node dynamic draft trees
     (`0 -> {1,2}; 1 -> {3,4}; 2 -> {5}; 3 -> {6,7}`) with ZERO extra draft weights!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from quartz.mtp import SimpleRMSNorm


def build_rope_cos_sin(
    max_len: int,
    head_dim: int = 128,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, half, dtype=torch.float32, device=device) * 2.0 / head_dim)
    )
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [max_len, half]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)  # [max_len, head_dim]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def apply_rope_1d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Exact Gemma/Rust rotate_half 1D RoPE. x: [..., head_dim], cos/sin broadcastable."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


def rms_norm_unweighted(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig)


class Eagle3Drafter(nn.Module):
    """
    Weight-tied 1-layer EAGLE-3 Attention + 3-Layer Feature Fusion speculative drafter.
    """

    def __init__(
        self,
        hidden_size: int = 1536,
        intermediate_size: int | None = None,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size or (hidden_size * 2)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.eps = eps

        # 3-layer backbone feature fusion
        self.tap_norms = nn.ModuleList(
            [SimpleRMSNorm(hidden_size, eps=eps) for _ in range(3)]
        )
        self.fc_fuse = nn.Linear(hidden_size * 3, hidden_size, bias=False)

        # Token + hidden fusion
        self.h_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.e_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.fusion_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)

        # Lightweight Causal GQA Attention (Gemma-4-style q/k/v norms, scale=1.0 -> exact Rust GQA parity!)
        self.attn_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = SimpleRMSNorm(head_dim, eps=eps)
        self.k_norm = SimpleRMSNorm(head_dim, eps=eps)

        # Residual GeGLU MLP + final norm
        self.mlp_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.gate_proj = nn.Linear(hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, hidden_size, bias=False)
        self.final_norm = SimpleRMSNorm(hidden_size, eps=eps)

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            # Start fc_fuse close to final layer tap_2, fusion_proj close to h_prev, small residual outs
            self.fc_fuse.weight.zero_()
            d = self.hidden_size
            self.fc_fuse.weight[:, 2 * d :].copy_(torch.eye(d))
            nn.init.normal_(self.fc_fuse.weight[:, : 2 * d], std=0.01)

            self.fusion_proj.weight.zero_()
            self.fusion_proj.weight[:, :d].copy_(torch.eye(d))
            nn.init.normal_(self.fusion_proj.weight[:, d:], std=0.01)

            nn.init.normal_(self.o_proj.weight, std=0.01)
            nn.init.normal_(self.down_proj.weight, std=0.01)

    def fuse_backbone_taps(
        self, h0: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor
    ) -> torch.Tensor:
        cat = torch.cat(
            [self.tap_norms[0](h0), self.tap_norms[1](h1), self.tap_norms[2](h2)],
            dim=-1,
        )
        return self.fc_fuse(cat)

    def _qkv_prep(
        self,
        x: torch.Tensor,  # [B, L, D]
        cos: torch.Tensor,  # [L, hd]
        sin: torch.Tensor,  # [L, hd]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        xn = self.attn_norm(x)
        q = self.q_proj(xn).view(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(xn).view(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(xn).view(B, L, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = rms_norm_unweighted(v, eps=self.eps)

        c = cos.view(1, L, 1, self.head_dim).to(q.dtype)
        s = sin.view(1, L, 1, self.head_dim).to(q.dtype)
        q = apply_rope_1d(q, c, s).transpose(1, 2)  # [B, H, L, hd]
        k = apply_rope_1d(k, c, s).transpose(1, 2)  # [B, KVH, L, hd]
        v = v.transpose(1, 2)  # [B, KVH, L, hd]
        return q, k, v

    def _finish_block(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        # attn_out: [B, H, L, hd]
        B, H, L, hd = attn_out.shape
        ao = attn_out.transpose(1, 2).contiguous().view(B, L, H * hd)
        m = x + self.o_proj(ao)
        zn = self.mlp_norm(m)
        mlp = self.down_proj(
            F.gelu(self.gate_proj(zn), approximate="tanh") * self.up_proj(zn)
        )
        return self.final_norm(m + mlp)

    def forward_train_unroll(
        self,
        h_tap0: torch.Tensor,  # [B, L, D]
        h_tap1: torch.Tensor,  # [B, L, D]
        h_tap2: torch.Tensor,  # [B, L, D]
        input_ids: torch.LongTensor,  # [B, L]
        embed_tokens: nn.Module,
        k_steps: int = 4,
    ) -> list[torch.Tensor]:
        """
        100% vectorized EAGLE-3 K-step training-time-test unroll!
        Returns `[h_out_0, h_out_1, ..., h_out_{K-1}]` where `h_out_k` has shape `[B, L - 1 - k, D]`
        and `h_out_k[:, i, :]` predicts the token AFTER `input_ids[:, i + 1 + k]`!
        """
        B, L, _ = h_tap0.shape
        device = h_tap0.device
        gqa_rep = self.num_heads // self.num_kv_heads

        h_fused = self.fuse_backbone_taps(h_tap0, h_tap1, h_tap2)  # [B, L, D]
        tok_embeds = embed_tokens(input_ids).to(h_fused.dtype)
        cos_all, sin_all = build_rope_cos_sin(
            L + 4, self.head_dim, self.rope_theta, device=device
        )

        outputs: list[torch.Tensor] = []
        # Step 0 base context KV (`K_0, V_0` expanded to H heads) + per-step self-chain KVs `chain_k/v`
        k0_exp: torch.Tensor | None = None
        v0_exp: torch.Tensor | None = None
        chain_k: list[torch.Tensor] = []
        chain_v: list[torch.Tensor] = []

        h_cur = h_fused[:, :-1, :]  # [B, L-1, D]
        for k in range(k_steps):
            t_len = L - 1 - k
            if t_len <= 1:
                break
            h_in = h_cur[:, :t_len, :]
            e_in = tok_embeds[:, 1 + k : 1 + k + t_len, :]
            x = self.fusion_proj(
                torch.cat([self.h_norm(h_in), self.e_norm(e_in)], dim=-1)
            )

            # Positions are `k .. k + t_len - 1` (exact RoPE position of the drafted token!)
            q, k_new, v_new = self._qkv_prep(
                x, cos_all[k : k + t_len], sin_all[k : k + t_len]
            )
            k_exp = k_new.repeat_interleave(gqa_rep, dim=1)  # [B, H, t_len, hd]
            v_exp = v_new.repeat_interleave(gqa_rep, dim=1)

            if k == 0:
                k0_exp = k_exp
                v0_exp = v_exp
                # Standard causal attention over prefix `0..i` with scale=1.0 (Gemma-4 q/k norm!)
                scores = torch.matmul(
                    q, k0_exp.transpose(-2, -1)
                )  # [B, H, t_len, t_len]
                causal_mask = torch.triu(
                    torch.ones((t_len, t_len), dtype=torch.bool, device=device),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, float("-inf"))
                probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                attn_out = torch.matmul(probs, v0_exp)
            else:
                assert k0_exp is not None and v0_exp is not None
                # Position `i` attends to `K_0[0..i]` PLUS its own chain `chain_k[0][i], ..., chain_k[k-2][i], k_exp[i]`!
                k0_sl = k0_exp[:, :, :t_len, :]
                v0_sl = v0_exp[:, :, :t_len, :]
                sc_ctx = torch.matmul(
                    q, k0_sl.transpose(-2, -1)
                )  # [B, H, t_len, t_len]
                causal_mask = torch.triu(
                    torch.ones((t_len, t_len), dtype=torch.bool, device=device),
                    diagonal=1,
                )
                sc_ctx = sc_ctx.masked_fill(causal_mask, float("-inf"))

                extra_sc = []
                extra_vs = []
                for prev_k, prev_v in zip(chain_k, chain_v):
                    pk = prev_k[:, :, :t_len, :]
                    pv = prev_v[:, :, :t_len, :]
                    extra_sc.append((q * pk).sum(dim=-1, keepdim=True))
                    extra_vs.append(pv)
                extra_sc.append((q * k_exp).sum(dim=-1, keepdim=True))
                extra_vs.append(v_exp)

                all_sc = torch.cat(
                    [sc_ctx] + extra_sc, dim=-1
                )  # [B, H, t_len, t_len + k]
                all_p = F.softmax(all_sc, dim=-1, dtype=torch.float32).to(q.dtype)
                p_ctx = all_p[..., :t_len]
                attn_out = torch.matmul(p_ctx, v0_sl)
                for idx_e, ev in enumerate(extra_vs):
                    attn_out = (
                        attn_out + all_p[..., t_len + idx_e : t_len + idx_e + 1] * ev
                    )

                chain_k.append(k_exp)
                chain_v.append(v_exp)

            h_next = self._finish_block(x, attn_out)
            outputs.append(h_next)
            h_cur = h_next

        return outputs

    @torch.no_grad()
    def step_single(
        self,
        h_prev: torch.Tensor,  # [1, D]
        tok_embed: torch.Tensor,  # [1, D]
        pos: int,
        k_cache: torch.Tensor,  # [KVH, kv_len, hd]
        v_cache: torch.Tensor,  # [KVH, kv_len, hd]
        cos_pos: torch.Tensor,  # [1, hd]
        sin_pos: torch.Tensor,  # [1, hd]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single incremental decode/tree-draft step; returns `(h_out [1, D], k_new [KVH, 1, hd], v_new [KVH, 1, hd])`."""
        x = self.fusion_proj(
            torch.cat([self.h_norm(h_prev), self.e_norm(tok_embed)], dim=-1)
        ).unsqueeze(
            0
        )  # [1, 1, D]
        q, k_new, v_new = self._qkv_prep(
            x, cos_pos, sin_pos
        )  # q: [1, H, 1, hd], k/v: [1, KVH, 1, hd]
        k_cat = torch.cat(
            [k_cache.unsqueeze(0), k_new], dim=2
        )  # [1, KVH, kv_len+1, hd]
        v_cat = torch.cat([v_cache.unsqueeze(0), v_new], dim=2)
        gqa_rep = self.num_heads // self.num_kv_heads
        ke = k_cat.repeat_interleave(gqa_rep, dim=1)
        ve = v_cat.repeat_interleave(gqa_rep, dim=1)
        sc = torch.matmul(q, ke.transpose(-2, -1))  # [1, H, 1, kv_len+1]
        p = F.softmax(sc, dim=-1, dtype=torch.float32).to(q.dtype)
        ao = torch.matmul(p, ve)  # [1, H, 1, hd]
        h_out = self._finish_block(x, ao)[0]  # [1, D]
        return h_out, k_new[0], v_new[0]
