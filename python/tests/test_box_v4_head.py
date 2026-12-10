from __future__ import annotations

import sys
from pathlib import Path

import torch

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))

from quartz.head import TwoStageJointSchemaHead  # noqa: E402


def _make_synthetic_inputs(
    d_model: int = 64, d_vis: int = 32, gh: int = 8, gw: int = 8, pk: int = 3
):
    torch.manual_seed(123)
    B, N_q, N_o = 1, 1, 1
    n_img = gh * gw
    gh_p, gw_p = gh * pk, gw * pk
    n_pp = gh_p * gw_p

    ev = torch.randn(B, 8, d_model)
    qs = torch.randn(B, N_q, d_model)
    os_ = torch.zeros(B, N_q, N_o, d_model)
    om = torch.zeros(B, N_q, N_o, dtype=torch.bool)
    qm = torch.ones(B, N_q, dtype=torch.bool)

    img_h = torch.randn(B, n_img, d_model)
    idx = torch.arange(n_img)
    gy = idx // gw
    gx = idx % gw
    img_xy = torch.stack(
        [(gx.float() + 0.5) / gw, (gy.float() + 0.5) / gh], dim=-1
    ).unsqueeze(0)
    img_m = torch.ones(B, n_img, dtype=torch.bool)

    pp_h = torch.randn(B, n_pp, d_vis) * 48.0  # simulate raw SigLIP ~48 RMS!
    pp_h[0, 0, 0] = 1800.0
    p_idx = torch.arange(n_pp)
    py = p_idx // gw_p
    px = p_idx % gw_p
    pp_xy = torch.stack(
        [(px.float() + 0.5) / gw_p, (py.float() + 0.5) / gh_p], dim=-1
    ).unsqueeze(0)
    pp_m = torch.ones(B, n_pp, dtype=torch.bool)
    pp_hw = torch.tensor([[gh_p, gw_p]], dtype=torch.long)
    return ev, qs, os_, om, qm, img_h, img_xy, img_m, pp_h, pp_xy, pp_m, pp_hw


def test_v4_zero_init_coarse_equals_refined_and_scale_invariant():
    head = TwoStageJointSchemaHead(
        d_model=64, n_heads=4, enable_box_v4=True, vision_hidden_size=32, refine_dim=32
    )
    head.eval()
    ev, qs, os_, om, qm, img_h, img_xy, img_m, pp_h, pp_xy, pp_m, pp_hw = (
        _make_synthetic_inputs()
    )

    out1 = head(
        evidence_hidden=ev,
        question_slots=qs,
        option_slots=os_,
        question_mask=qm,
        option_mask=om,
        image_token_hidden=img_h,
        image_token_coords=img_xy,
        image_token_mask=img_m,
        prepool_vision_hidden=pp_h,
        prepool_vision_coords=pp_xy,
        prepool_vision_mask=pp_m,
        prepool_vision_grid_hw=pp_hw,
    )
    assert "box_coarse_pred" in out1
    assert "box_refine_attn_logits" in out1
    assert out1["box_refine_attn_logits"].shape == (1, 1, 144)
    # Zero-init residual guarantee: box_pred == box_coarse_pred!
    assert torch.allclose(out1["box_pred"], out1["box_coarse_pred"], atol=1e-6)

    # Scale invariance of per-patch RMSNorm in box_refine_* (scaling pp_h by 10x leaves r_scores invariant!)
    out2 = head(
        evidence_hidden=ev,
        question_slots=qs,
        option_slots=os_,
        question_mask=qm,
        option_mask=om,
        image_token_hidden=img_h,
        image_token_coords=img_xy,
        image_token_mask=img_m,
        prepool_vision_hidden=pp_h * 10.0,
        prepool_vision_coords=pp_xy,
        prepool_vision_mask=pp_m,
        prepool_vision_grid_hw=pp_hw,
    )
    assert torch.allclose(
        out1["box_refine_attn_logits"], out2["box_refine_attn_logits"], atol=1e-4
    )
    assert torch.isfinite(out1["box_refine_attn_logits"]).all()
    assert out1["box_refine_attn_logits"].abs().max().item() < 10.0


def test_v4_gradients_flow_to_spread_refine_and_prepool():
    head = TwoStageJointSchemaHead(
        d_model=64, n_heads=4, enable_box_v4=True, vision_hidden_size=32, refine_dim=32
    )
    ev, qs, os_, om, qm, img_h, img_xy, img_m, pp_h, pp_xy, pp_m, pp_hw = (
        _make_synthetic_inputs()
    )
    pp_h = pp_h.clone().requires_grad_(True)
    # Perturb final refine layer slightly from zero so gradients flow through box_pred too
    with torch.no_grad():
        head.box_refine_mlp[3].weight.normal_(0.0, 0.01)
    out = head(
        evidence_hidden=ev,
        question_slots=qs,
        option_slots=os_,
        question_mask=qm,
        option_mask=om,
        image_token_hidden=img_h,
        image_token_coords=img_xy,
        image_token_mask=img_m,
        prepool_vision_hidden=pp_h,
        prepool_vision_coords=pp_xy,
        prepool_vision_mask=pp_m,
        prepool_vision_grid_hw=pp_hw,
    )
    loss = (
        out["box_pred"].sum()
        + out["box_coarse_pred"].sum()
        + out["box_refine_attn_logits"].pow(2).mean()
        + out["box_iou_logit"].sum()
    )
    loss.backward()
    assert pp_h.grad is not None and pp_h.grad.abs().sum().item() > 0.0
    assert head.box_spread_head[3].weight.grad.abs().sum().item() > 0.0
    assert head.box_refine_q.weight.grad.abs().sum().item() > 0.0
    assert head.box_refine_k.weight.grad.abs().sum().item() > 0.0
    assert head.box_refine_v.weight.grad.abs().sum().item() > 0.0
    assert head.box_refine_mlp[3].weight.grad.abs().sum().item() > 0.0
    assert head.box_refine_iou_head.weight.grad.abs().sum().item() > 0.0
