import math

import torch

from antiglitch.cvnn.es.losses import compute_loss
from antiglitch.physics.antiglitch_fd import torch_fglitch_from_sample


def _make_scaled_param5_batch(batch: int, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    A = torch.linspace(0.7, 1.5, batch)
    phi = torch.linspace(-0.6 * math.pi, 0.6 * math.pi, batch)
    # Keep physical params within current residual-path clamp bounds.
    f0 = torch.linspace(4.0, 16.0, batch)
    gamma = torch.linspace(0.8, 2.0, batch)
    t0 = torch.linspace(-0.01, 0.01, batch)
    pred = torch.stack(
        (torch.log1p(A), phi, torch.log1p(f0), torch.log1p(gamma), t0), dim=-1
    )
    return pred, pred.clone()


def _physics_ctx(freqs: torch.Tensor, weighting: str) -> dict:
    invasd = torch.linspace(0.8, 1.2, freqs.numel())
    ctx = {
        "use_physics_residual": True,
        "freqs": freqs,
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freqs.numel()), torch.ones(freqs.numel())),
            "imag": (torch.zeros(freqs.numel()), torch.ones(freqs.numel())),
        },
        "target_kind": "param5",
        "match_energy": False,
        "resid_relative": False,
        "lambda_param": 1.0,
        "lambda_resid": 1.0,
        "residual_weighting": weighting,
        "invasd_ref": invasd,
        "psd_ref": torch.reciprocal(torch.clamp(invasd.pow(2), min=1e-8)),
    }
    return ctx


def test_residual_is_near_zero_for_exact_template_across_weightings():
    freqs = torch.linspace(8.0, 2048.0, 64)
    pred, target = _make_scaled_param5_batch(batch=4, freqs=freqs)
    A = torch.expm1(pred[:, 0])
    phi = pred[:, 1]
    f0 = torch.expm1(pred[:, 2])
    gamma = torch.expm1(pred[:, 3])
    t0 = pred[:, 4]
    h = torch_fglitch_from_sample(A, phi, f0, gamma, t0, freqs=freqs).to(torch.complex64)

    for weighting in ("none", "invasd", "psd"):
        total, comps = compute_loss(
            pred,
            target,
            mode="param5",
            x=h,
            physics_ctx=_physics_ctx(freqs, weighting),
            return_components=True,
        )
        resid = float(comps["resid"])
        assert torch.isfinite(total)
        assert math.isfinite(resid)
        assert resid < 1e-6


def test_residual_weighting_monotonic_with_noise_scale():
    freqs = torch.linspace(8.0, 2048.0, 64)
    pred, target = _make_scaled_param5_batch(batch=4, freqs=freqs)
    A = torch.expm1(pred[:, 0])
    phi = pred[:, 1]
    f0 = torch.expm1(pred[:, 2])
    gamma = torch.expm1(pred[:, 3])
    t0 = pred[:, 4]
    h = torch_fglitch_from_sample(A, phi, f0, gamma, t0, freqs=freqs).to(torch.complex64)

    torch.manual_seed(11)
    noise = torch.randn_like(h)
    scales = [0.0, 0.02, 0.06]

    for weighting in ("none", "invasd", "psd"):
        resid_vals: list[float] = []
        for s in scales:
            x = h + s * noise
            total, comps = compute_loss(
                pred,
                target,
                mode="param5",
                x=x,
                physics_ctx=_physics_ctx(freqs, weighting),
                return_components=True,
            )
            resid = float(comps["resid"])
            assert torch.isfinite(total)
            assert math.isfinite(resid)
            resid_vals.append(resid)
        assert resid_vals[0] <= resid_vals[1] + 1e-8
        assert resid_vals[1] <= resid_vals[2] + 1e-8
