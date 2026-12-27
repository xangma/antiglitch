import numpy as np
import pytest
import torch

from antiglitch.cvnn.catalogue import _FREQS_DS, augsample, time_shift
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.losses import compute_loss
from antiglitch.cvnn.es_cvnn_models import GlitchParamTransformer, RelativeLogFreqBias1D
from scripts.eggroll_es_cvnn import build_model


def _detector_ctx(batch: int, n_freq: int, n_det: int = 1) -> dict[str, torch.Tensor]:
    det_id = torch.arange(n_det, dtype=torch.long).view(1, n_det).repeat(batch, 1)
    psd_stats = torch.zeros(batch, n_det, 4, dtype=torch.float32)
    antenna = torch.zeros(batch, n_det, 2, dtype=torch.float32)
    antenna[..., 0] = 1.0
    log_psd = torch.zeros(batch, n_det, n_freq, dtype=torch.float32)
    return {
        "detector_id": det_id,
        "psd_stats": psd_stats,
        "antenna": antenna,
        "log_psd": log_psd,
    }


def test_transformer_shape_contracts():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        detector_conditioning=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(3, 513, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x, detector_ctx=_detector_ctx(batch=3, n_freq=513, n_det=1))
    assert y.shape == (3, 5)

    cfg2 = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        phi_head="sincos",
        two_component=True,
        detector_conditioning=True,
        device="cpu",
    )
    model2 = build_model(cfg2, torch.device("cpu"))
    x2 = torch.randn(2, 2, 513, dtype=torch.complex64)
    with torch.no_grad():
        y2 = model2(x2, detector_ctx=_detector_ctx(batch=2, n_freq=513, n_det=2))
    assert y2.shape == (2, 11)


def test_transformer_forward_without_rel_pos_bias():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        transformer_use_rel_pos_bias=False,
        detector_conditioning=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 257, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x, detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=1))
    assert y.shape == (2, 5)


def test_transformer_forward_with_log_freq_rel_pos_bias():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        transformer_use_rel_pos_bias=True,
        transformer_rel_pos_scheme="log_freq",
        transformer_log_freq_buckets=32,
        transformer_log_freq_max_ratio=8.0,
        detector_conditioning=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 257, dtype=torch.complex64)
    freqs = torch.linspace(20.0, 1024.0, 257)
    with torch.no_grad():
        y = model(x, freq_feat=freqs, detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=1))
    assert y.shape == (2, 5)


def test_log_freq_bucket_indices_are_signed_symmetric():
    mod = RelativeLogFreqBias1D(
        num_heads=2,
        num_buckets=8,
        max_log_distance=float(np.log(8.0)),
    )
    freqs = torch.tensor([20.0, 40.0, 80.0], dtype=torch.float32)
    idx = mod._bucket_indices_from_freq(freqs)
    center = int(mod.num_buckets)
    assert int(idx[0, 0]) == center
    assert int(idx[1, 1]) == center
    assert int(idx[0, 2]) < center
    assert int(idx[2, 0]) > center
    assert torch.equal(idx, (2 * center - idx).transpose(0, 1))


def test_transformer_shape_contracts_with_freq_features():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        detector_conditioning=True,
        use_freq_features=True,
        freq_features="log_f,f_norm,f_m53",
        freq_feature_norm="band_mean",
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    assert int(model.input_proj.in_features) == 5
    x = torch.randn(2, 257, dtype=torch.complex64)
    freqs = torch.linspace(10.0, 600.0, 257)
    with torch.no_grad():
        y = model(
            x,
            freq_feat=freqs,
            detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=1),
        )
    assert y.shape == (2, 5)


def test_transformer_shape_contracts_with_detector_fusion_concat():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        detector_conditioning=True,
        detector_fusion="concat",
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 2, 257, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x, detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=2))
    assert y.shape == (2, 5)


def test_transformer_shape_contracts_with_detector_fusion_latent_xattn():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        detector_conditioning=True,
        detector_fusion="latent_xattn",
        num_latents=4,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 2, 257, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x, detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=2))
    assert y.shape == (2, 5)


def test_transformer_detector_token_positions_are_deterministic():
    model = GlitchParamTransformer(
        d_model=32,
        num_heads=4,
        num_layers=1,
        detector_fusion="concat",
    )
    pos = model._det_token_positions(n_det=3, stream_len=5, device=torch.device("cpu"))
    assert pos.tolist() == [0, 6, 12]


def test_transformer_freq_coord_values_are_deterministic():
    model = GlitchParamTransformer(
        d_model=32,
        num_heads=4,
        num_layers=1,
        ff_mult=2.0,
        use_freq_features=True,
        freq_features="log_f,f_norm,f_m53",
        freq_feature_norm="band_mean",
    )
    freqs = torch.tensor([10.0, 20.0, 40.0], dtype=torch.float32)
    feat = model._build_freq_coord_features(freqs)
    assert feat.shape == (3, 3)
    expected_log = torch.log(freqs)
    expected_norm = (freqs - freqs.min()) / (freqs.max() - freqs.min())
    expected_m53 = torch.pow(freqs, -5.0 / 3.0)
    expected_m53 = expected_m53 / expected_m53.mean()
    assert torch.allclose(feat[:, 0], expected_log, atol=1e-6, rtol=1e-6)
    assert torch.allclose(feat[:, 1], expected_norm, atol=1e-6, rtol=1e-6)
    assert torch.allclose(feat[:, 2], expected_m53, atol=1e-6, rtol=1e-6)


def test_transformer_uncertainty_output_shape():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        phi_head="sincos",
        predict_uncertainty=True,
        detector_conditioning=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 257, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x, detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=1))
    # sincos param5 => 6 mean + 6 log_std
    assert y.shape == (2, 12)


def test_fd_augmentations_phase_and_time_are_correct():
    rng = np.random.default_rng(123)
    x = (
        rng.normal(size=(1, 513)).astype(np.float32)
        + 1j * rng.normal(size=(1, 513)).astype(np.float32)
    ).astype(np.complex64)
    dt = np.asarray([0.003], dtype=np.float64)
    x_shift, dt_used = time_shift(x.copy(), np.random.default_rng(7), dt=dt)
    expected = x * np.exp(
        -2j * np.pi * _FREQS_DS.astype(np.float64)[None, :] * dt_used[..., None]
    )
    assert np.allclose(x_shift, expected.astype(np.complex64), atol=1e-5, rtol=1e-5)

    y = np.zeros((1, 7), dtype=np.float32)
    y[..., 0] = 1.0
    dist_amp = {
        "lowblip": np.asarray([1.0], dtype=np.float32),
        "blip": np.asarray([1.0], dtype=np.float32),
        "koi": np.asarray([1.0], dtype=np.float32),
        "tomte": np.asarray([1.0], dtype=np.float32),
    }
    x_phase, _ = augsample(
        x.copy(),
        y.copy(),
        np.random.default_rng(11),
        np.asarray([0]),
        dist_amp,
        ifo=np.asarray(["H1"]),
        noise_ok=False,
        phase_ok=True,
        time_ok=False,
        tilt_ok=False,
        rescale_amp=False,
    )
    ratio = x_phase[0] / x[0]
    mask = np.abs(x[0]) > 1e-6
    ratio = ratio[mask]
    ratio = ratio / ratio[0]
    assert np.allclose(ratio, np.ones_like(ratio), atol=1e-5, rtol=1e-5)
    assert np.allclose(np.abs(x_phase), np.abs(x), atol=1e-5, rtol=1e-5)


def test_transformer_fd_alignment_phase_ramp_and_inverse():
    torch.manual_seed(0)
    model = GlitchParamTransformer(
        d_model=32,
        num_heads=4,
        num_layers=1,
    )
    z = torch.randn(2, 2, 64, dtype=torch.complex64)
    freqs = torch.linspace(20.0, 1024.0, 64)
    dt = torch.tensor([0.001, -0.002], dtype=torch.float32)
    z_shift = model._apply_fd_time_alignment(
        z,
        align_dt=dt,
        align_freqs_hz=freqs,
    )
    phase = torch.exp(
        torch.complex(
            torch.zeros(1, 1, 64, dtype=torch.float32),
            -2.0 * np.pi * freqs.view(1, 1, 64) * dt.view(2, 1, 1),
        )
    )
    expected = z * phase
    assert torch.allclose(z_shift, expected, atol=1e-5, rtol=1e-5)

    z_rec = model._apply_fd_time_alignment(
        z_shift,
        align_dt=-dt,
        align_freqs_hz=freqs,
    )
    assert torch.allclose(z_rec, z, atol=1e-5, rtol=1e-5)


def test_transformer_fd_phase_alignment_rotation_and_inverse():
    torch.manual_seed(0)
    model = GlitchParamTransformer(
        d_model=32,
        num_heads=4,
        num_layers=1,
    )
    z = torch.randn(2, 2, 64, dtype=torch.complex64)
    dphi = torch.tensor([0.5, -0.75], dtype=torch.float32)
    z_rot = model._apply_fd_phase_alignment(
        z,
        align_dphi=dphi,
    )
    rot = torch.exp(
        torch.complex(
            torch.zeros(2, 1, 1, dtype=torch.float32),
            -dphi.view(2, 1, 1),
        )
    )
    expected = z * rot
    assert torch.allclose(z_rot, expected, atol=1e-5, rtol=1e-5)

    z_rec = model._apply_fd_phase_alignment(
        z_rot,
        align_dphi=-dphi,
    )
    assert torch.allclose(z_rec, z, atol=1e-5, rtol=1e-5)


def test_transformer_forward_accepts_fd_alignment_args():
    cfg = ESConfig(
        model_name="param_transformer",
        target_kind="param5",
        detector_conditioning=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    freqs = torch.linspace(20.0, 1024.0, 257)
    x1 = torch.randn(2, 257, dtype=torch.complex64)
    dt1 = torch.tensor([0.001, -0.001], dtype=torch.float32)
    dphi1 = torch.tensor([0.2, -0.2], dtype=torch.float32)
    with torch.no_grad():
        y1 = model(
            x1,
            detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=1),
            align_dt=dt1,
            align_dphi=dphi1,
            align_freqs_hz=freqs,
        )
    assert y1.shape == (2, 5)

    x2 = torch.randn(2, 2, 257, dtype=torch.complex64)
    dt2 = torch.tensor([[0.001, 0.001], [-0.001, -0.001]], dtype=torch.float32)
    dphi2 = torch.tensor([[0.2, 0.2], [-0.2, -0.2]], dtype=torch.float32)
    with torch.no_grad():
        y2 = model(
            x2,
            detector_ctx=_detector_ctx(batch=2, n_freq=257, n_det=2),
            align_dt=dt2,
            align_dphi=dphi2,
            align_freqs_hz=freqs,
        )
    assert y2.shape == (2, 5)


def test_transformer_forward_loss_smoke_with_overlap():
    torch.manual_seed(0)
    batch, n_freq = 4, 513
    x = torch.randn(batch, n_freq, dtype=torch.complex64)
    y = torch.zeros(batch, 5, dtype=torch.float32)
    y[:, 1] = 0.1  # phase channel
    model = GlitchParamTransformer(
        d_model=64,
        num_heads=4,
        num_layers=2,
        ff_mult=2.0,
        dropout=0.0,
    )
    pred = model(x, detector_ctx=_detector_ctx(batch=batch, n_freq=n_freq, n_det=1))
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(0.0, 4096.0, n_freq),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(n_freq), torch.ones(n_freq)),
            "imag": (torch.zeros(n_freq), torch.ones(n_freq)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(n_freq),
        "lambda_overlap": 0.2,
    }
    total, comps = compute_loss(
        pred,
        y,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        objective="hybrid",
        return_components=True,
    )
    assert torch.isfinite(total)
    assert "overlap" in comps
    assert torch.isfinite(comps["overlap"])


def test_transformer_tiny_train_step_loss_decreases():
    torch.manual_seed(0)
    batch, n_freq = 64, 257
    x = torch.randn(batch, n_freq, dtype=torch.complex64)
    m_re = x.real.mean(dim=-1)
    m_im = x.imag.mean(dim=-1)
    y = torch.stack(
        (
            m_re,
            torch.atan2(m_im, m_re + 1e-6),
            x.real[:, : n_freq // 2].mean(dim=-1),
            x.imag[:, : n_freq // 2].mean(dim=-1),
            x.real[:, n_freq // 2 :].mean(dim=-1),
        ),
        dim=-1,
    ).float()

    model = GlitchParamTransformer(
        d_model=48,
        num_heads=4,
        num_layers=2,
        ff_mult=2.0,
        dropout=0.0,
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    ctx = _detector_ctx(batch=batch, n_freq=n_freq, n_det=1)
    losses: list[float] = []
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        pred = model(x, detector_ctx=ctx)
        loss = compute_loss(pred, y, mode="param5", objective="param")
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    assert np.isfinite(np.asarray(losses)).all()
    assert losses[-1] < losses[0]


def test_phase_control_equivariance_parameter_counts_and_gradients():
    from antiglitch.cvnn.es.config import PHASE_MODELS
    from types import SimpleNamespace

    ds = SimpleNamespace(
        get_target_scalers=lambda: [(4., 1.), (0., 1.), (5., .5), (1., .2), (0., .01)],
        get_feature_scalers=lambda: {"real": (np.zeros(513), np.ones(513))},
        get_freqs=lambda: _FREQS_DS,
    )
    x = torch.randn(3, 513, dtype=torch.complex64)
    rotation = torch.exp(1j * torch.tensor([0.3, -2.0, 1.5]))
    ctx = {"invasd": torch.rand(3, 513)}
    counts = []
    for variant in PHASE_MODELS:
        cfg = ESConfig(model_name=variant, target_kind="param5", phi_head="sincos", seed=4)
        model = build_model(cfg, torch.device("cpu"))
        model.configure_dataset(ds)
        counts.append(sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()))
        y = model(x, ctx)
        assert y.shape == (3, 6)
        y.sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        rotated = model(x * rotation[:, None], ctx)
        if variant == "phase_magnitude":
            torch.testing.assert_close(y, rotated)
        if model.equivariant:
            torch.testing.assert_close(y[:, [0, 3, 4, 5]], rotated[:, [0, 3, 4, 5]])
            torch.testing.assert_close(torch.complex(rotated[:, 2], rotated[:, 1]),
                                       torch.complex(y[:, 2], y[:, 1]) * rotation)
    assert max(counts) / min(counts) < 1.1


def test_complex_projection_ignores_endpoints_and_zero_energy():
    from antiglitch.physics.antiglitch_fd import project_complex_amplitude

    unit = torch.randn(3, 513, dtype=torch.complex64)
    unit[2] = 0
    data = unit * (2 + 3j)
    data[:, [0, -1]] = 1e5
    got = project_complex_amplitude(data, unit.requires_grad_())
    torch.testing.assert_close(got, torch.tensor([2+3j, 2+3j, 0j]))
    got.abs().sum().backward()
    assert unit.grad.isfinite().all()


@pytest.mark.parametrize("model_args, expected", [
    ([], "phase_equivariant"),
    (["--model_name", "phase_hybrid"], "phase_hybrid"),
])
def test_phase_cli_checkpoint_round_trip(raw_catalogue, tmp_path, monkeypatch, model_args, expected):
    import json
    from scripts import eval_static, train_cvnn, train_transformer_sgd
    from antiglitch.cvnn.es.loaders import make_dataloaders
    from antiglitch.cvnn.es.inference import load_predict_trainer, predict_waveform

    def loaders(**kwargs):
        return make_dataloaders(**kwargs, datadir=raw_catalogue)

    monkeypatch.setattr(train_transformer_sgd, "make_dataloaders", loaders)
    out = tmp_path / expected
    assert train_cvnn.main([
        "--device", "cpu", "--outdir", str(out), "--num_workers", "0",
        "--sgd_epochs", "1", "--sgd_max_train_batches", "1", *model_args,
    ]) == 0
    report = out / "validation.json"
    eval_static.main(["--datadir", str(raw_catalogue), "--ckpt",
                      str(out / "checkpoint" / "sgd_best.pt"), "--output", str(report)])
    summary = json.loads(report.read_text())
    cfg = json.loads((out / "config_resolved.json").read_text())
    assert cfg["derived"]["manifest_hash"] == summary["manifest_hash"]
    assert summary["split"] == "validation"
    assert cfg["es_config"]["model_name"] == expected
    ratio = summary["medians"][expected]["all"]["energy_ratio"]
    assert np.isfinite(ratio)
    if expected == "phase_hybrid":
        assert ratio <= 1.00001

    # A common rotation should survive checkpoint restoration and waveform synthesis.
    checkpoint = torch.load(out / "checkpoint" / "sgd_best.pt", map_location="cpu", weights_only=True)
    train, val = loaders(device="cpu", batch_size=2, num_workers=0, target_kind="param5", seed=123)
    trainer = load_predict_trainer(checkpoint, train, val, out)
    x, _, ctx = next(iter(val))
    rotation = torch.exp(1j * torch.linspace(-2.8, 1.3, len(x)))[:, None]
    wave, params = predict_waveform(trainer, x, ctx)
    rotated, shifted = predict_waveform(trainer, x * rotation, ctx)
    assert wave.abs().sum(-1).gt(0).all()
    torch.testing.assert_close(shifted[:, [0, 2, 3, 4]], params[:, [0, 2, 3, 4]])
    torch.testing.assert_close(rotated, wave * rotation, rtol=1e-4, atol=1e-5)


def test_attention_zero_imaginary_weight_is_standard_attention():
    from antiglitch.cvnn.es_cvnn_models import SpectralSelfAttention, SpectralCrossAttention

    q = torch.randn(2, 2, 8, 5)
    for cls in (SpectralSelfAttention, SpectralCrossAttention):
        layer = cls(d_model=10, num_heads=2, dropout=0., complex_score_alpha=0.)
        torch.testing.assert_close(layer._complex_scores(q, q), layer._standard_scores(q, q))
