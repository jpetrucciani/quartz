from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleRMSNorm(nn.Module):
    """Exact Gemma-style RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight`) matching Rust `rms_norm_rows`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(orig_dtype)


class MTPDraftHead(nn.Module):
    """
    Single Multi-Token Prediction (MTP) draft step module (DeepSeek-V3 / EAGLE-style),
    engineered for 1-to-1 numerical parity and sub-millisecond execution in pure Rust (`quartz-rt`):
      1. `z = fusion_proj(cat([RMSNorm(h_prev), RMSNorm(embed_next)]))`
      2. Residual GeGLU MLP refinement: `h_out = z + down_proj(gelu_tanh(gate_proj(norm(z))) * up_proj(norm(z)))`
      3. `h_out = final_norm(h_out)` -> feeds directly into the shared lazy-mmap `lm_head`.

    Parameter count at D=2560, inter=2560: ~32.8M (~32 MB INT8, ~18 MB Q4_0 per draft step).
    """

    def __init__(
        self, hidden_size: int = 2560, intermediate_size: int = 2560, eps: float = 1e-6
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.h_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.e_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.fusion_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.mlp_norm = SimpleRMSNorm(hidden_size, eps=eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.final_norm = SimpleRMSNorm(hidden_size, eps=eps)

        # Initialize fusion_proj so step-0 starts close to identity on h_prev
        with torch.no_grad():
            self.fusion_proj.weight.zero_()
            self.fusion_proj.weight[:, :hidden_size].copy_(torch.eye(hidden_size))
            nn.init.normal_(self.fusion_proj.weight[:, hidden_size:], std=0.01)
            nn.init.normal_(self.down_proj.weight, std=0.005)

    def forward(
        self, h_prev: torch.Tensor, next_tok_embed: torch.Tensor
    ) -> torch.Tensor:
        hn = self.h_norm(h_prev)
        en = self.e_norm(next_tok_embed)
        z = self.fusion_proj(torch.cat([hn, en], dim=-1))
        zn = self.mlp_norm(z)
        mlp_out = self.down_proj(
            F.gelu(self.gate_proj(zn), approximate="tanh") * self.up_proj(zn)
        )
        return self.final_norm(z + mlp_out)


class QuartzMTPDrafter(nn.Module):
    """
    K-step Multi-Token Prediction speculative drafter for System-2 `/v1/chat/completions` & `/v1/escalate`.
    Shares the backbone's `embed_tokens` and lazy-mmap `lm_head` (zero extra 262K vocab table!).
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        num_draft_steps: int = 3,
        intermediate_size: int = 2560,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_draft_steps = num_draft_steps
        self.heads = nn.ModuleList(
            [
                MTPDraftHead(hidden_size, intermediate_size, eps=eps)
                for _ in range(num_draft_steps)
            ]
        )

    def forward_training(
        self,
        coda_hidden: torch.Tensor,  # [B, L, D] (final RMSNormed hidden states)
        target_ids: torch.LongTensor,  # [B, L]
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, list[float]]:
        """
        Compute averaged MTP next-k-token cross-entropy loss across k = 1..K draft heads.
        Head `k` (0-indexed) receives `(h_k[t], embed(tok_{t+1+k}))` and predicts `tok_{t+2+k}`.
        """
        B, L, _ = coda_hidden.shape
        device = coda_hidden.device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        per_head_acc: list[float] = []

        # Safe token embedding lookup (replace ignore_index with 0 before embed)
        safe_ids = target_ids.clamp(min=0)
        tok_embeds = embed_tokens(safe_ids).to(coda_hidden.dtype)

        h_cur = coda_hidden
        valid_heads = 0
        for k, head in enumerate(self.heads):
            # Shift by (k + 1) for input token, (k + 2) for prediction target
            shift_in = k + 1
            shift_tgt = k + 2
            if L <= shift_tgt:
                break
            h_in = h_cur[:, : L - shift_tgt, :]
            e_in = tok_embeds[:, shift_in : L - 1, :]
            y_tgt = target_ids[:, shift_tgt:]

            h_next = head(h_in, e_in)
            logits = lm_head(h_next).float()
            loss_k = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y_tgt.reshape(-1),
                ignore_index=ignore_index,
            )
            total_loss = total_loss + loss_k
            valid_heads += 1

            with torch.no_grad():
                mask = y_tgt != ignore_index
                if mask.any():
                    acc_k = (
                        (logits.argmax(dim=-1)[mask] == y_tgt[mask])
                        .float()
                        .mean()
                        .item()
                    )
                else:
                    acc_k = 0.0
                per_head_acc.append(acc_k)

            # Feed refined hidden state into next draft depth (padded cleanly to keep index alignment)
            h_cur = h_next

        if valid_heads > 0:
            total_loss = total_loss / valid_heads
        return total_loss, per_head_acc

    @torch.no_grad()
    def draft_greedy(
        self,
        last_hidden: torch.Tensor,  # [B, D]
        first_token: torch.LongTensor,  # [B] (main LM head's argmax token t+1)
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        max_draft: int | None = None,
    ) -> list[torch.LongTensor]:
        """
        Draft `K` speculative tokens `[t+2, ..., t+1+K]` autoregressively using only the lightweight
        MTP heads + shared `lm_head`. Losslessly verified in one batched forward pass!
        """
        n_steps = min(max_draft or self.num_draft_steps, self.num_draft_steps)
        drafted: list[torch.LongTensor] = []
        h_cur = last_hidden
        tok_cur = first_token

        for k in range(n_steps):
            e_cur = embed_tokens(tok_cur).to(h_cur.dtype)
            h_cur = self.heads[k](h_cur, e_cur)
            logits = lm_head(h_cur)
            tok_cur = logits.argmax(dim=-1)
            drafted.append(tok_cur)

        return drafted


def verify_speculative_greedy(
    main_first_token: int,
    draft_tokens: list[int],
    verify_logits: torch.Tensor,  # [1 + len(draft_tokens), vocab_size]
) -> tuple[list[int], int]:
    """
    Lossless greedy speculative verification (exact mathematical equivalence to standard decoding):
      - `verify_logits[0]` predicts token after `main_first_token` (compares against `draft_tokens[0]`)
      - `verify_logits[i]` predicts token after `draft_tokens[i-1]`
    Returns `(accepted_tokens, num_draft_accepted)` where `accepted_tokens` always has length >= 2
    (`main_first_token` + `num_draft_accepted` + 1 bonus/correction token from `verify_logits`).
    """
    accepted = [main_first_token]
    num_draft_accepted = 0
    for i, d_tok in enumerate(draft_tokens):
        pred = int(verify_logits[i].argmax().item())
        if pred == d_tok:
            accepted.append(d_tok)
            num_draft_accepted += 1
        else:
            accepted.append(pred)
            return accepted, num_draft_accepted
    # All K draft tokens accepted -> emit bonus token from final position!
    bonus = int(verify_logits[len(draft_tokens)].argmax().item())
    accepted.append(bonus)
    return accepted, num_draft_accepted
