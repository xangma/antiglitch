import torch

from antiglitch.cvnn.es.losses import compute_loss


def test_loss_finite_param5_with_physics():
    torch.manual_seed(0)
    pred = torch.randn(4, 5) * 0.5
    tgt = torch.randn(4, 5) * 0.5
    # synthetic complex spectrogram
    x = torch.randn(4, 16, dtype=torch.cfloat)
    freqs = torch.linspace(0.0, 1.0, 16)
    # simple identity scalers
    target_scalers = [(0.0, 1.0)] * 5
    feature_scalers = {"real": (0.0, 1.0), "imag": (0.0, 1.0)}

    physics_ctx = {
        "use_physics_residual": True,
        "freqs": freqs,
        "target_scalers": target_scalers,
        "feature_scalers": feature_scalers,
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "lambda_param": 1.0,
        "lambda_resid": 0.3,
    }

    total, comps = compute_loss(
        pred, tgt, "param5", x=x, physics_ctx=physics_ctx, return_components=True
    )

    assert torch.isfinite(total).all()
    assert torch.isfinite(comps["env"]).all()
    assert torch.isfinite(comps["shift"]).all() if "shift" in comps else True
    assert torch.isfinite(comps.get("param", torch.tensor(0.0))).all()
    assert torch.isfinite(comps.get("resid", torch.tensor(0.0))).all()
