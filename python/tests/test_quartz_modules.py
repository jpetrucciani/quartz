from __future__ import annotations

import random

import torch

from quartz.attention import (
    BlockCompressor,
    apply_lazy_prope,
    extract_rotated_prope,
    extract_unrotated_prope,
    prope_contiguous_perm_indices,
    prope_split_dims,
)
from quartz.blocks import BlockMeta, Modality, build_typed_blocks
from quartz.head import TwoStageJointSchemaHead, router_supervision_loss
from quartz.export_qmodel import (
    export_lm_head_shard,
    permute_global_layer_weights_for_prope,
)
from quartz.looped_core import QuartzLoopedCore
from quartz.mtp import QuartzMTPDrafter, verify_speculative_greedy


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _hf_apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    return (x * cos) + (_hf_rotate_half(x) * sin)


def _build_gemma4_prope(
    seq_len: int, head_dim: int = 512, theta: float = 1e6, p: float = 0.25
):
    half, r = prope_split_dims(head_dim, p)
    inv_freq = torch.zeros(half, dtype=torch.float32)
    i = torch.arange(r, dtype=torch.float32)
    inv_freq[:r] = 1.0 / (theta ** (2.0 * i / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    angles = pos * inv_freq.unsqueeze(0)  # [L, half]
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).unsqueeze(
        0
    )  # [1, L, head_dim]
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).unsqueeze(0)
    return cos, sin


def test_prope_lazy_matches_hf_exact():
    """Verify `apply_lazy_prope` matches HF `apply_rotary_pos_emb` bit-for-bit on head_dim=512, p=0.25."""
    torch.manual_seed(0)
    B, H, L, D = 2, 2, 128, 512
    k = torch.randn(B, H, L, D)
    cos, sin = _build_gemma4_prope(L, D, theta=1e6, p=0.25)

    k_hf = _hf_apply_rotary_pos_emb(k, cos.unsqueeze(1), sin.unsqueeze(1))
    k_lazy = apply_lazy_prope(
        k, cos.unsqueeze(1), sin.unsqueeze(1), partial_rotary_factor=0.25
    )

    assert torch.allclose(
        k_hf, k_lazy, atol=1e-6
    ), f"Max diff: {(k_hf - k_lazy).abs().max().item()}"

    # Verify the 75% unrotated channels are strictly invariant to RoPE!
    k_unrot_pre = extract_unrotated_prope(k, 0.25)
    k_unrot_post = extract_unrotated_prope(k_hf, 0.25)
    assert k_unrot_pre.shape[-1] == 384
    assert extract_rotated_prope(k, 0.25).shape[-1] == 128
    assert torch.equal(
        k_unrot_pre, k_unrot_post
    ), "Unrotated 75% channels must be exact RoPE invariants!"


def test_prope_contiguous_permutation_preserves_dot_product():
    torch.manual_seed(1)
    q = torch.randn(4, 512)
    k = torch.randn(4, 512)
    perm = prope_contiguous_perm_indices(512, 0.25)
    assert len(perm) == 512 and len(set(perm.tolist())) == 512
    dot_orig = (q * k).sum(dim=-1)
    dot_perm = (q[:, perm] * k[:, perm]).sum(dim=-1)
    assert torch.allclose(dot_orig, dot_perm, atol=1e-5)
    # After permutation, last 384 dims equal extract_unrotated_prope
    assert torch.equal(k[:, perm][:, 128:], extract_unrotated_prope(k, 0.25))


def test_block_compressor_moba_init_identity():
    torch.manual_seed(2)
    comp = BlockCompressor(num_kv_heads=2, head_dim=512, partial_rotary_factor=0.25)
    k = torch.randn(1, 2, 192, 512)
    v = torch.randn(1, 2, 192, 512)
    blocks = build_typed_blocks(192, text_block_size=64)
    assert len(blocks) == 3

    k_cmp, v_cmp = comp.compress_blocks(k, v, blocks)
    assert k_cmp.shape == (1, 2, 3, 384)
    assert v_cmp.shape == (1, 2, 3, 512)

    # At init (alpha_cmp=0, e_mod=0), must equal exact mean pooling over unrotated 75% slice!
    k_unrot = extract_unrotated_prope(k, 0.25).view(1, 2, 3, 64, 384).mean(dim=3)
    v_mean = v.view(1, 2, 3, 64, 512).mean(dim=3)
    assert torch.allclose(k_cmp, k_unrot, atol=1e-6)
    assert torch.allclose(v_cmp, v_mean, atol=1e-6)


def test_typed_multimodal_block_framing():
    blocks = build_typed_blocks(
        seq_len=400,
        text_block_size=64,
        audio_block_tokens=64,
        vision_spans=[(64, 204, 1500.0, 0)],  # 140-token image -> 3 cold pages of 64
        audio_spans=[
            (204, 332, 2000.0)
        ],  # 128 audio tokens -> 2 blocks of 64 (2.56s each)
        gold_token_spans=[(210, 250)],
    )
    assert blocks[0].modality == Modality.TEXT and blocks[0].num_tokens == 64
    assert (
        blocks[1].modality == Modality.VISION
        and blocks[1].num_tokens == 140
        and blocks[1].cold_page_count == 3
    )
    assert blocks[2].modality == Modality.AUDIO and blocks[2].is_gold
    assert blocks[2].start_ms == 2000.0 and abs(blocks[2].end_ms - 4560.0) < 1e-4
    assert blocks[3].modality == Modality.AUDIO and not blocks[3].is_gold


def test_looped_core_zero_init_identity():
    core = QuartzLoopedCore(hidden_size=128, max_loops=3)
    h0 = torch.randn(2, 16, 128)
    h_core = torch.randn(2, 16, 128)
    h1, delta = core.apply_loop_update(h0, h_core, pass_idx=1)
    assert delta == 0.0
    assert torch.equal(h0, h1)


def test_mtp_drafter_and_lossless_verification():
    torch.manual_seed(3)
    D, V = 128, 256
    embed = torch.nn.Embedding(V, D)
    lm_head = torch.nn.Linear(D, V, bias=False)
    drafter = QuartzMTPDrafter(hidden_size=D, num_draft_steps=3, intermediate_size=128)

    h = torch.randn(2, 16, D)
    y = torch.randint(0, V, (2, 16))
    loss, accs = drafter.forward_training(h, y, embed, lm_head)
    assert loss.isfinite() and len(accs) == 3

    drafts = drafter.draft_greedy(h[:1, -1], y[:1, -1], embed, lm_head)
    assert len(drafts) == 3

    # Lossless greedy verification test: 2 accepted, 3rd rejected
    draft_ids = [10, 20, 30]
    verify_logits = torch.full((4, V), -10.0)
    verify_logits[0, 10] = 5.0  # accepts draft 0
    verify_logits[1, 20] = 5.0  # accepts draft 1
    verify_logits[2, 99] = 5.0  # rejects draft 2 (30 -> 99)
    accepted, n_acc = verify_speculative_greedy(5, draft_ids, verify_logits)
    assert accepted == [5, 10, 20, 99]
    assert n_acc == 2


def test_two_stage_schema_head_and_router_loss():
    torch.manual_seed(4)
    head = TwoStageJointSchemaHead(
        d_model=64, n_heads=4, n_evidence_layers=1, n_cross_field_layers=1
    )
    ev = torch.randn(2, 32, 64)
    q = torch.randn(2, 3, 64)
    o = torch.randn(2, 3, 4, 64)
    out = head(ev, q, o)
    assert out["probs"].shape == (2, 3, 4)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(2, 3), atol=1e-5)

    r_scores = {17: torch.randn(2, 2, 5, 10), 23: torch.randn(2, 2, 5, 10)}
    gold = torch.zeros(2, 10)
    gold[:, 4] = 1.0
    rloss = router_supervision_loss(r_scores, gold)
    assert rloss.isfinite() and rloss.item() > 0.0


def test_export_lm_head_shard_and_prope_weight_permutation(tmp_path):
    torch.manual_seed(5)
    w = torch.randn(128, 64)
    shard = export_lm_head_shard(w, tmp_path / "test.lm_head.qshard", quant_mode="int8")
    raw = shard.read_bytes()
    assert raw[:8] == b"QTZLM001"
    assert len(raw) > 128 * 64

    # Verify weight permutation preserves q.k dot product on head_dim=512
    q_w = torch.randn(8 * 512, 32)
    k_w = torch.randn(2 * 512, 32)
    sd = {
        "backbone.language_model.layers.5.self_attn.q_proj.weight": q_w,
        "backbone.language_model.layers.5.self_attn.k_proj.weight": k_w,
    }
    perm_sd = permute_global_layer_weights_for_prope(
        sd, [5], head_dim=512, partial_rotary_factor=0.25
    )
    x = torch.randn(4, 32)
    q1 = (x @ q_w.T).view(4, 8, 512)
    k1 = (x @ k_w.T).view(4, 2, 512)
    q2 = (
        x @ perm_sd["backbone.language_model.layers.5.self_attn.q_proj.weight"].T
    ).view(4, 8, 512)
    k2 = (
        x @ perm_sd["backbone.language_model.layers.5.self_attn.k_proj.weight"].T
    ).view(4, 2, 512)
    dot1 = (q1[:, 0] * k1[:, 0]).sum(dim=-1)
    dot2 = (q2[:, 0] * k2[:, 0]).sum(dim=-1)
    assert torch.allclose(dot1, dot2, atol=1e-4)
