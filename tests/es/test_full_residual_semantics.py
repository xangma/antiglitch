import numpy as np
import torch

from antiglitch.cvnn import catalogue
from antiglitch.cvnn.catalogue import augsample
from antiglitch.cvnn.es.losses import glitch_loss_fn
from antiglitch.cvnn.schema import predFields, targetFields


def _dist_amp_stub() -> dict[str, np.ndarray]:
    return {
        k: np.asarray([1.5, 2.0, 2.5], dtype=np.float32)
        for k in sorted(catalogue.label_map.values())
    }


def test_full_targets_mask_residual_after_augmented_noise():
    X = np.ones((1, 513), dtype=np.complex64)
    Y = np.asarray([[2.0, 1.0, 0.0, 100.0, 1.5, 30.0, 7.0]], dtype=np.float32)
    K = np.asarray([0], dtype=np.int16)
    I = np.asarray(["H1"])

    rng = np.random.default_rng(42)
    _, Y_aug = augsample(
        X,
        Y,
        rng,
        K,
        _dist_amp_stub(),
        ifo=I,
        noise_ok=True,
        phase_ok=False,
        time_ok=False,
        rescale_amp=False,
    )

    assert not np.isclose(float(Y_aug[0, 5]), float(Y[0, 5]))  # SNR updated
    assert float(Y_aug[0, 6]) == float(Y[0, 6])  # residual channel is stale

    ds = object.__new__(catalogue.GlitchDataset)
    ds.target_kind = "full"
    ds.split = "train"
    ds.noise = True
    ds.ap = False
    ds.at = False
    ds.scalers = {"Y": [(0.0, 1.0)] * 7}

    Y_scaled = catalogue.GlitchDataset._scale_Y(ds, Y_aug.copy())
    assert np.isnan(Y_scaled[0, 5:]).all()


def test_full_loss_ignores_residual_when_target_is_nan():
    torch.manual_seed(7)
    B = 4
    pred_dim = int(predFields.PHI) + 1
    target_dim = int(targetFields.RESIDUAL) + 1

    pred_a = torch.randn(B, pred_dim, dtype=torch.float32)
    pred_b = pred_a.clone()
    pred_b[:, int(predFields.RESIDUAL)] += 50.0
    pred_b[:, int(predFields.LOGSIG_RES)] += 1.5

    target = torch.randn(B, target_dim, dtype=torch.float32)
    target[:, int(targetFields.RESIDUAL)] = float("nan")

    loss_a = glitch_loss_fn(pred_a, target)
    loss_b = glitch_loss_fn(pred_b, target)

    assert torch.isfinite(loss_a)
    assert torch.isfinite(loss_b)
    torch.testing.assert_close(loss_a, loss_b, rtol=0.0, atol=1e-6)
