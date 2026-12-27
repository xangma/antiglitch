import pytest
import torch

from antiglitch.cvnn.es.losses import compute_loss


def _physics_ctx(fbins: int, strict: bool = False) -> dict:
    return {
        "use_physics_residual": True,
        "freqs": torch.linspace(0.0, 4096.0, fbins, dtype=torch.float32),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(fbins), torch.ones(fbins)),
            "imag": (torch.zeros(fbins), torch.ones(fbins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "lambda_param": 1.0,
        "lambda_resid": 1.0,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(fbins, dtype=torch.float32),
        "strict_finite": strict,
    }


def test_sincos_psd_nonfinite_residual_is_penalized_not_zeroed():
    bsz, fbins = 4, 16
    pred = torch.zeros(bsz, 6, dtype=torch.float32)
    pred[:, 2] = 1.0  # phi phasor cos component
    target = torch.zeros(bsz, 5, dtype=torch.float32)
    x = torch.complex(torch.randn(bsz, fbins), torch.randn(bsz, fbins))
    x[0, 0] = torch.complex(torch.tensor(float("nan")), torch.tensor(0.0))

    total, comps = compute_loss(
        pred,
        target,
        "param5",
        x=x,
        physics_ctx=_physics_ctx(fbins),
        phi_head="sincos",
        return_components=True,
    )
    assert torch.isfinite(total)
    assert float(total.item()) > 0.0
    assert float(comps["resid"].item()) > 0.0
    assert float(comps["resid_nonfinite_frac"].item()) > 0.0


def test_sincos_psd_strict_finite_raises():
    bsz, fbins = 2, 8
    pred = torch.zeros(bsz, 6, dtype=torch.float32)
    pred[:, 2] = 1.0
    target = torch.zeros(bsz, 5, dtype=torch.float32)
    x = torch.complex(torch.randn(bsz, fbins), torch.randn(bsz, fbins))
    x[0, 0] = torch.complex(torch.tensor(float("inf")), torch.tensor(0.0))

    with pytest.raises(FloatingPointError):
        compute_loss(
            pred,
            target,
            "param5",
            x=x,
            physics_ctx=_physics_ctx(fbins, strict=True),
            phi_head="sincos",
        )
