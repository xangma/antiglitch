import math

import torch

from antiglitch.cvnn.es.losses import (
    glitch_param5_loss,
    param5_layout,
    param5_phase_delta,
    phi_to_phasor,
)


def _angle_to_sincos_pred(pred_angle: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    layout_a = param5_layout("angle")
    layout_s = param5_layout("sincos")
    out = torch.zeros(pred_angle.shape[0], len(layout_s), dtype=pred_angle.dtype)
    out[:, layout_s["log_amp"]] = pred_angle[:, layout_a["log_amp"]]
    s, c = phi_to_phasor(pred_angle[:, layout_a["phi_angle"]])
    out[:, layout_s["phi_sin"]] = scale * s
    out[:, layout_s["phi_cos"]] = scale * c
    out[:, layout_s["log_f0"]] = pred_angle[:, layout_a["log_f0"]]
    out[:, layout_s["log_gamma"]] = pred_angle[:, layout_a["log_gamma"]]
    out[:, layout_s["t0"]] = pred_angle[:, layout_a["t0"]]
    return out


def test_phi_head_ab_circular_metrics_match():
    eps = 1e-3
    target = torch.tensor(
        [
            [0.0, math.pi - eps, 1.0, 0.6, 0.0],
            [0.2, -math.pi + eps, 1.1, 0.5, 0.01],
            [-0.1, 0.1, 1.2, 0.4, -0.01],
            [0.3, -0.3, 0.9, 0.7, 0.02],
        ],
        dtype=torch.float32,
    )
    pred_angle = target.clone()
    pred_angle[0, 1] = -math.pi + eps
    pred_angle[1, 1] = math.pi - eps
    pred_angle[2, 1] = target[2, 1] + 0.15
    pred_angle[3, 1] = target[3, 1] - 0.1
    pred_sincos = _angle_to_sincos_pred(pred_angle, scale=2.0)

    loss_a, comps_a = glitch_param5_loss(pred_angle, target, phi_head="angle")
    loss_s, comps_s = glitch_param5_loss(pred_sincos, target, phi_head="sincos")

    assert torch.isfinite(loss_a)
    assert torch.isfinite(loss_s)
    assert torch.isclose(
        comps_a["phi_circ_mae_rad"], comps_s["phi_circ_mae_rad"], atol=1e-6, rtol=1e-6
    )
    assert torch.isclose(
        comps_a["phi_circ_rmse_rad"],
        comps_s["phi_circ_rmse_rad"],
        atol=1e-6,
        rtol=1e-6,
    )


def test_phi_head_wrap_boundary_error_is_small():
    eps = 5e-4
    target = torch.tensor([[0.0, math.pi - eps, 1.0, 0.8, 0.0]], dtype=torch.float32)
    pred_angle = target.clone()
    pred_angle[:, 1] = -math.pi + eps
    pred_sincos = _angle_to_sincos_pred(pred_angle)

    delta_a = param5_phase_delta(pred_angle, target, phi_head="angle").abs().item()
    delta_s = param5_phase_delta(pred_sincos, target, phi_head="sincos").abs().item()
    assert delta_a < 0.01
    assert delta_s < 0.01
