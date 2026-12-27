from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from antiglitch.cvnn import WaveformCNN
from scripts import compare_models
from scripts.compare_models import _build_grid, _extract_metrics, build_arg_parser


def _parse_args(*extra: str):
    parser = build_arg_parser()
    return parser.parse_args(["--outdir", "reports/tmp_ablate", *extra])


def test_transformer_ablation_grid_builds_expected_size():
    args = _parse_args(
        "--complex_aware_attention",
        "0,1",
        "--rel_pos_bias",
        "0,1",
        "--rel_pos_scheme",
        "index,log_freq",
        "--input_mode",
        "fd,tf",
        "--overlap_weight",
        "0,0.05",
        "--use_freq_features",
        "0,1",
        "--detector_fusion",
        "none,concat",
    )
    grid = _build_grid(args)
    assert len(grid) == 128
    labels = {g.label() for g in grid}
    assert len(labels) == 128
    schemes = {g.rel_pos_scheme for g in grid}
    assert schemes == {"index", "log_freq"}


def test_transformer_ablation_parser_accepts_alignment_args():
    args = _parse_args(
        "--align_mode",
        "none,gt",
        "--align_ref_t0",
        "0.125",
        "--align_warmup_steps",
        "3",
        "--align_pred_every_n_steps",
        "5",
        "--phase_align_mode",
        "none,zero_mean",
        "--phase_align_ref_phi",
        "0.75",
        "--phase_align_warmup_steps",
        "7",
        "--phase_align_pred_every_n_steps",
        "9",
        "--phase_align_band_fmin",
        "30",
        "--phase_align_band_fmax",
        "600",
    )
    assert args.align_mode == "none,gt"
    assert args.align_ref_t0 == 0.125
    assert args.align_warmup_steps == 3
    assert args.align_pred_every_n_steps == 5
    assert args.phase_align_mode == "none,zero_mean"
    assert args.phase_align_ref_phi == 0.75
    assert args.phase_align_warmup_steps == 7
    assert args.phase_align_pred_every_n_steps == 9
    assert args.phase_align_band_fmin == 30.0
    assert args.phase_align_band_fmax == 600.0


def test_transformer_ablation_default_alignment_keeps_grid_unchanged():
    base = _parse_args(
        "--complex_aware_attention",
        "0",
        "--rel_pos_bias",
        "1",
        "--input_mode",
        "fd,tf",
        "--overlap_weight",
        "0",
        "--use_freq_features",
        "0",
        "--detector_fusion",
        "none",
    )
    explicit = _parse_args(
        "--complex_aware_attention",
        "0",
        "--rel_pos_bias",
        "1",
        "--input_mode",
        "fd,tf",
        "--overlap_weight",
        "0",
        "--use_freq_features",
        "0",
        "--detector_fusion",
        "none",
        "--align_mode",
        "none",
        "--phase_align_mode",
        "none",
    )
    grid_base = _build_grid(base)
    grid_explicit = _build_grid(explicit)
    assert len(grid_base) == 2
    assert len(grid_explicit) == 2
    assert [g.label() for g in grid_base] == [g.label() for g in grid_explicit]


def test_transformer_ablation_grid_expands_for_fd_alignment_axes():
    args = _parse_args(
        "--complex_aware_attention",
        "0",
        "--rel_pos_bias",
        "1",
        "--input_mode",
        "fd",
        "--overlap_weight",
        "0",
        "--use_freq_features",
        "0",
        "--detector_fusion",
        "none",
        "--align_mode",
        "none,gt",
        "--phase_align_mode",
        "none,gt",
    )
    grid = _build_grid(args)
    assert len(grid) == 4
    assert {g.align_mode for g in grid} == {"none", "gt"}
    assert {g.phase_align_mode for g in grid} == {"none", "gt"}


def test_transformer_ablation_grid_collapses_alignment_for_tf_mode():
    args = _parse_args(
        "--complex_aware_attention",
        "0",
        "--rel_pos_bias",
        "1",
        "--input_mode",
        "fd,tf",
        "--overlap_weight",
        "0",
        "--use_freq_features",
        "0",
        "--detector_fusion",
        "none",
        "--align_mode",
        "none,gt",
        "--phase_align_mode",
        "none,gt",
    )
    grid = _build_grid(args)
    assert len(grid) == 5
    tf_cfgs = [cfg for cfg in grid if cfg.input_mode == "tf"]
    assert len(tf_cfgs) == 1
    assert tf_cfgs[0].align_mode == "none"
    assert tf_cfgs[0].phase_align_mode == "none"


def test_transformer_ablation_main_writes_alignment_columns_and_values(
    tmp_path: Path, monkeypatch
):
    seen_labels: list[str] = []

    def _fake_run_one(args, cfg, run_dir):
        seen_labels.append(cfg.label())
        return {
            "loss": 0.1,
            "param_mae_log_amp": 0.2,
            "param_mse_log_amp": 0.3,
            "param_mae_log_f0": 0.4,
            "param_mse_log_f0": 0.5,
            "param_mae_log_gamma": 0.6,
            "param_mse_log_gamma": 0.7,
            "param_mae_t0": 0.8,
            "param_mse_t0": 0.9,
            "t0_abs_p90": 1.0,
            "phi_circ_mae_rad": 1.1,
            "phi_circ_rmse_rad": 1.2,
            "overlap": 1.3,
        }

    monkeypatch.setattr(compare_models, "_run_one", _fake_run_one)
    outdir = tmp_path / "ablate"
    compare_models.main(
        [
            "--outdir",
            str(outdir),
            "--complex_aware_attention",
            "0",
            "--rel_pos_bias",
            "1",
            "--input_mode",
            "fd",
            "--overlap_weight",
            "0",
            "--use_freq_features",
            "0",
            "--detector_fusion",
            "none",
            "--align_mode",
            "none,gt",
            "--phase_align_mode",
            "none,zero_mean",
            "--phase_align_band_fmin",
            "30",
            "--phase_align_band_fmax",
            "600",
        ]
    )

    rows = list(csv.DictReader((outdir / "ablation_results.csv").open(encoding="utf-8")))
    assert rows
    assert "align_mode" in rows[0]
    assert "phase_align_mode" in rows[0]
    assert "align_ref_t0" in rows[0]
    assert "phase_align_band_fmin" in rows[0]
    assert {row["align_mode"] for row in rows} == {"none", "gt"}
    assert {row["phase_align_mode"] for row in rows} == {"none", "zero_mean"}

    payload = json.loads((outdir / "ablation_results.json").read_text(encoding="utf-8"))
    values = payload["rows"]
    assert {row["align_mode"] for row in values} == {"none", "gt"}
    assert {row["phase_align_mode"] for row in values} == {"none", "zero_mean"}
    zero_mean_rows = [row for row in values if row["phase_align_mode"] == "zero_mean"]
    assert zero_mean_rows
    assert all(row["phase_align_band_fmin"] == 30.0 for row in zero_mean_rows)
    assert all(row["phase_align_band_fmax"] == 600.0 for row in zero_mean_rows)
    assert any("_agt_" in label for label in seen_labels)
    assert any(label.endswith("_pzero_mean") for label in seen_labels)


def test_transformer_ablation_extract_metrics_from_sgd_payload():
    payload = {
        "best_val_loss": 0.7,
        "best_val": {
            "param_mae_log_amp": 0.1,
            "param_mse_log_amp": 0.2,
            "param_mae_t0": 0.03,
            "t0_abs_p90": 0.08,
            "phi_circ_mae_rad": 0.5,
            "overlap": 0.9,
        },
    }
    out = _extract_metrics(payload)
    assert out["loss"] == 0.7
    assert out["param_mae_log_amp"] == 0.1
    assert out["param_mse_log_amp"] == 0.2
    assert out["param_mae_t0"] == 0.03
    assert out["t0_abs_p90"] == 0.08
    assert out["phi_circ_mae_rad"] == 0.5
    assert out["overlap"] == 0.9
    assert out["phi_circ_rmse_rad"] is None
    with pytest.raises(ValueError, match="Missing validation loss"):
        _extract_metrics({"best_val": {}})
    with pytest.raises(ValueError, match="Non-finite validation metric: overlap"):
        _extract_metrics({"best_val": {"loss": 1.0, "overlap": float("nan")}})


def test_primary_phase_comparison():
    grid = _build_grid(_parse_args("--phase_comparison", "primary"))
    assert [cfg.model_name for cfg in grid] == ["phase_equivariant", "phase_hybrid", "phase_real"]
    assert _build_grid(_parse_args("--phase_comparison", "all")) == _build_grid(_parse_args("--phase_comparison"))


@pytest.mark.parametrize("correction", [False, True])
def test_waveform_reconstruction(correction):
    import torch

    x, h = torch.randn(2, 3, 513, dtype=torch.complex64)
    rot = torch.exp(torch.tensor(0.71j))
    for complex_conv, radial in ((False, False), (True, False), (False, True)):
        model = WaveformCNN(complex_conv=complex_conv, correction=correction, radial=radial)
        if radial:
            assert all(layer.bias is None and not layer.weight.is_complex() for layer in model.layers)
        y = model(x, h)
        assert y.shape == x.shape and not y[:, [0, -1]].any()
        if not correction:
            torch.testing.assert_close(y, model(x))
        if complex_conv:
            torch.testing.assert_close(model(rot*x, rot*h), rot*y, atol=2e-6, rtol=1e-5)
        (y-h).abs().square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("evolution", [None, "curvature", "magnitude"])
def test_joint_estimator_and_paired_loss(evolution):
    import torch
    from scripts.eval_static import signal_response

    model = WaveformCNN(complex_conv=True, correction=False, joint=True, evolution=evolution)
    x, signal, glitch = torch.randn(3, 4, 513, dtype=torch.complex64)
    rotation = torch.exp(torch.tensor(1.4j))
    if evolution:
        tone = torch.exp(.3j * torch.arange(12))[None, None]
        y = model._phase_channels(tone)
        torch.testing.assert_close(y[:, 1:, 3:-3], tone[:, :, 3:-3].expand(-1, 2, -1) / 2)
        chirp = torch.exp(.1j * torch.arange(12).square())[None, None]
        offset = .2j if evolution == "curvature" else 0j
        torch.testing.assert_close(model._phase_channels(chirp)[0, 1, 5], chirp[0, 0, 5]*torch.exp(torch.tensor(offset))/2)
        assert not model(torch.zeros_like(x)).any()
    g, h = model(x, components=True)
    torch.testing.assert_close(g, model(x))
    for y, rotated in zip((g, h), model(x * rotation, components=True), strict=True):
        assert not y[:, [0, -1]].any()
        torch.testing.assert_close(rotated, rotation * y, atol=2e-6, rtol=1e-5)
    known = torch.tensor([True, True, False, False])
    loss = compare_models._joint_loss(model, x, signal, glitch, known, 1.)
    control = compare_models._joint_loss(model, x, signal, glitch, known, 0.)
    _, distortion = signal_response(x - g, x + signal - model(x + signal), signal)
    torch.testing.assert_close(loss - control, distortion.square())
    other = compare_models._joint_loss(model, x, signal, glitch * 20, known, 1.)
    torch.testing.assert_close(loss[~known], other[~known])
    paired = compare_models._joint_loss(model, x, signal, glitch, known, 1., background=-x)
    # The sum vanishes, so the complex model predicts zero against a target of sqrt(2) x.
    torch.testing.assert_close(paired - loss, 2 * x[:, 1:-1].abs().square().mean(1) * ~known)
    paired.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("variant", ["blind", "mask", "split", "cartesian", "radial"])
def test_phase_controls(variant):
    import torch

    x = torch.randn(4, 513, dtype=torch.complex64)
    rot = torch.exp(6j * torch.rand_like(x.real))
    model = WaveformCNN(variant=variant, correction=False, joint=True)
    y = model(x, components=True)
    if variant == "blind":
        torch.testing.assert_close(model(x * rot, components=True), y)
    elif variant == "mask":
        # Undo only the observed phase supplied at reconstruction.
        torch.testing.assert_close(model(x, rotation=rot, components=True), y)
    else:
        assert not torch.allclose(model(1j*x), 1j*y[0])
    sum(v.abs().mean() for v in y).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_radial_filters_are_widely_linear():
    import torch
    from torch.nn.functional import conv1d

    # Every paired real filter [A B; C D] implements W z + V conj(z).
    for layer in WaveformCNN(variant="radial", correction=False, joint=True).layers:
        (a, b), (c, d) = (row.chunk(2, 1) for row in layer.weight.chunk(2, 0))
        w, v = (a+d+1j*(c-b))/2, (a-d+1j*(c+b))/2
        z = torch.randn(2, w.size(1), 63, dtype=torch.complex64)
        kw = dict(padding=layer.padding, dilation=layer.dilation)
        actual = layer(torch.cat((z.real, z.imag), 1))
        expected = conv1d(z, w, **kw) + conv1d(z.conj(), v, **kw)
        torch.testing.assert_close(torch.complex(*actual.chunk(2, 1)), expected)


def test_invalid_model_list_writes_nothing(tmp_path):
    outdir = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Magnitude-only"):
        compare_models.main(["--outdir", str(outdir), "--waveform_seeds", "7", "--waveform_models", "real", "mask"])
    assert not outdir.exists()


@pytest.mark.parametrize("variant", ["real", "complex", "radial"])
def test_legacy_waveform_checkpoint(tmp_path, variant):
    import torch

    path = tmp_path / "legacy.pt"
    flags = {"complex_conv": variant == "complex"}
    if variant == "radial":
        flags["radial"] = True
    torch.save(dict(model_state={}, **flags), path)
    expected = dict(variant=variant, noise_pair=False, evolution=None, natural_phase=False, trigger_fraction=1., **flags)
    assert compare_models._load_waveform_checkpoint(path, expected, "cpu") == {}
    with pytest.raises(ValueError, match="natural_phase"):
        compare_models._load_waveform_checkpoint(path, dict(expected, natural_phase=True), "cpu")


def test_trigger_subsets():
    import numpy as np

    class Sample:
        group_ids = np.repeat(np.arange(24), 2)
        train_ids = np.array([("H1", "koi", i) for i in range(48)])
        X_raw = np.zeros((48, 513), np.complex64)

        def __len__(self):
            return len(self.group_ids)

    ds = Sample()
    small, large = [compare_models._trigger_map(ds, f, 123) for f in (.125, .5)]
    assert set(small) < set(large) and len(small) == len(large) == len(ds)
    np.testing.assert_array_equal(np.unique(small), np.flatnonzero(np.isin(ds.group_ids, ds.group_ids[small])))
    assert len(set(small)) == 6 and set(small) != set(compare_models._trigger_map(ds, .125, 124))


def test_training_targets_exclude_signals():
    import torch

    noise, glitch = torch.randn(2, 8, 513, dtype=torch.complex64)
    signal = torch.randn(2, 513, dtype=torch.complex64)
    x, target, scale = compare_models._training_cases(noise, glitch, signal)
    assert x.shape == target.shape == (4, 8, 513)
    torch.testing.assert_close(x[0], noise + glitch)
    torch.testing.assert_close(x[2], noise)
    for k in (0, 2):
        torch.testing.assert_close(x[k+1], x[k] + signal.repeat(4, 1))
        torch.testing.assert_close(target[k], target[k+1])
        torch.testing.assert_close(scale[k], scale[k+1])
    torch.testing.assert_close(target[0], glitch)
    assert not target[2:].any()
    torch.testing.assert_close(scale[2], signal.abs().square().sum(1).repeat(4))


def test_preservation_matching_holds_out_whole_groups():
    import numpy as np

    groups = ["a", "a", "b", "c"]
    p = np.array([1j, 2, 1 + 2j, 0])
    scores = dict(overlap=abs(p - 1)**2, overlap_power=abs(p)**2, overlap_gain=[0, 0, .8, .6],
                  overlap_distortion=[1, 1, .3, .7], gain=[.5]*4, distortion=[.8]*4)
    matched = compare_models._matched_scores(scores, groups)
    a = np.asarray(matched["gain90"]["strength"])
    np.testing.assert_allclose(a, [.1/.3, .1/.3, .1/.7, .1/.6])
    np.testing.assert_allclose(matched["gain90"]["overlap"], abs(a*p - 1)**2)
    np.testing.assert_allclose(matched["distortion10"]["strength"][:2], .2)
    shifted = dict(scores, overlap_gain=[.99]*4)
    replay = compare_models._matched_scores(shifted, groups, scores)
    np.testing.assert_allclose(replay["gain90"]["overlap_gain"], 1 - .01*a)
    assert compare_models._matched_scores(shifted, groups)["gain90"]["strength"] == [1.]*4


def test_real_benchmark(tmp_path):
    import torch
    from scripts.eval_static import archive_power, central_power, fit_bank, torch_fglitch_from_sample

    f = torch.fft.rfftfreq(1024, 1/8192)
    inv = torch.ones(1, 513)
    inv[:, [0, -1]] = 0
    row = dict(ifo="H1", ml_label="Blip", num=37, f0=143., gbw=2.3, time=.00133, amp_r=0., amp_i=20.)
    args = [torch.tensor([v]) for v in (1., 0., row["f0"], row["gbw"], row["time"])]
    unit = torch_fglitch_from_sample(*args, f, inv)
    glitch = 20j * unit / unit.norm()
    assert (fit_bank(glitch, f, inv, "refined") - glitch).norm() < 1e-4
    wave = torch.exp(-((f / 1000 - 1) * 6).square() - 2j * torch.pi * f * 7/8192) * inv * 10j
    for method in ("wavelet", "wavelet_bayes"):
        assert (fit_bank(wave, f, inv, method) - wave).norm() < .01 * wave.norm()

    noise = torch.zeros(1, 1024)
    noise[0, [0, 511]] = torch.tensor([2., 100.])
    x = glitch + torch.fft.rfft(noise, norm="ortho")
    row.update(power=central_power(x).item(), residual=4/512)
    path = tmp_path / "fits.json"
    path.write_text(json.dumps({k: {"5": v} for k, v in row.items()}))
    ids = [("H1", "blip", 37)]
    assert archive_power(path, ids, x, f, inv, normalized=True) == pytest.approx([4/512], rel=1e-5)
    assert archive_power(path, ids, x, f, inv, normalized=False) == [None]
    assert archive_power(path, ids, x*2, f, inv, normalized=True) == [None]


def test_joint_bayes_against_data_covariance():
    import torch
    from scripts.eval_static import _joint_mean

    g = torch.eye(3, dtype=torch.complex128)[:2]
    h = torch.stack((g[0], (g[0] + 1j*g[1])/2**.5))
    x = torch.tensor([[0, 0, 0], [2+4j, 3-1j, 1], [20j, -10, 3]], dtype=g.dtype)
    weights, fits = [], []
    for a in (g[0]*0, *g):
        for b in (h[0]*0, *h):
            cov = torch.eye(3) + 200*torch.outer(a, a.conj()) + 72*torch.outer(b, b.conj())
            y = torch.linalg.solve(cov, x.T).T
            prior = (1 if a.any() else 2) * (1 if b.any() else 2)
            weights.append(prior * (-(x.conj()*y).sum(1).real).exp() / torch.linalg.det(cov).real)
            fits.append(200 * (y @ a.conj())[:, None] * a)
    p = torch.stack(weights)
    expected = (p[..., None] * torch.stack(fits)).sum(0) / p.sum(0)[:, None]
    torch.testing.assert_close(_joint_mean(x, g, h, 1), expected)
    torch.testing.assert_close(_joint_mean(x*1j, g, h.repeat(2, 1)), expected*1j)


def test_inspiral_context():
    import numpy as np
    import torch
    from antiglitch.utils import inspiral_fd
    from scripts.eval_static import predict_merger

    strain = np.random.default_rng(0).normal(size=32768)
    before = inspiral_fd(strain, 16384)
    strain[16384-640:] = 1e8
    np.testing.assert_array_equal(before, inspiral_fd(strain, 16384))
    with pytest.raises(ValueError, match="pre-trigger"):
        inspiral_fd(strain, 512)
    lead = torch.full((1, 100), 1j)
    crop = torch.tensor([[6+6j]])
    observations = torch.stack((lead * 0, lead, 1j * lead, lead * 0))
    observations[3, 0, 0] = 1e6
    pred = predict_merger(observations, lead, crop, torch.ones_like(lead.real), torch.ones(1, 1))
    torch.testing.assert_close(pred[0], torch.zeros_like(crop))
    torch.testing.assert_close(pred[1], crop * (100/101))
    torch.testing.assert_close(pred[2], 1j * pred[1])
    assert pred[3].abs().max() < 1e-6


def test_waveform_comparison(tmp_path, raw_catalogue):
    import numpy as np
    import torch

    common = ["--datadir", str(raw_catalogue), "--outdir", str(tmp_path), "--waveform_seeds", "7",
              "--sgd_epochs", "1", "--sgd_warmup_steps", "0"]
    args = [*common, "--waveform_models", "real", "complex", "radial"]
    compare_models.main(args)
    report = json.loads((tmp_path / "waveforms.json").read_text())
    assert report["split"] == "validation"
    ids = report["events"]
    signals = tmp_path / "signals.npz"
    np.savez(signals, event_ids=ids, strain_fd=np.ones((len(ids), 513), dtype=np.complex64))
    compare_models.main([*args, "--injections", str(signals)])
    models = json.loads((tmp_path / "waveforms.json").read_text())["models"]
    assert len(models) == 9
    for key, row in models.items():
        assert row["scores"]["single"] == report["models"][key]["scores"]["single"]
        assert np.isfinite(list(row["scores"].values())).all()
        if key.endswith("_7"):
            ckpt = torch.load(tmp_path / f"{key}.pt", weights_only=True)
            assert ckpt["manifest_hash"] == report["manifest_hash"]
    for field in ("single", "double", "curved", "real", "gain", "overlap", "overlap_gain"):
        np.testing.assert_allclose(models["unchanged"]["scores"][field], 1, atol=1e-5)
    np.testing.assert_allclose(models["unchanged"]["scores"]["overlap_distortion"], 0, atol=1e-5)

    replay = tmp_path / "replay"
    replay_args = [*args, "--injections", str(signals), "--replay_dir", str(tmp_path),
                   "--outdir", str(replay), "--match_reference", str(tmp_path / "waveforms.json")]
    compare_models.main(replay_args)
    rescored = json.loads((replay / "waveforms.json").read_text())["models"]
    assert not list(replay.glob("*.pt"))
    for name in models:
        assert rescored[name]["matched"] == models[name]["matched"]
    with pytest.raises(ValueError, match="fresh report"):
        compare_models.main(replay_args)

    from antiglitch.cvnn.es.loaders import make_dataloaders
    train, _ = make_dataloaders(torch.device("cpu"), 16, 0, datadir=raw_catalogue, seed=123, target_kind="param5")
    training = tmp_path / "training.npz"
    with pytest.raises(ValueError, match="ordered"):
        compare_models.main([*args, "--train_injections", str(signals)])
    train_ids = train.dataset.event_ids
    spectra = np.zeros((len(train_ids), 513), dtype=np.complex64)
    np.savez(training, event_ids=train_ids, strain_fd=spectra)
    with pytest.raises(ValueError, match="in-band energy"):
        compare_models.main([*args, "--train_injections", str(training)])
    spectra[:, 1:-1] = 1j
    np.savez(training, event_ids=train_ids, strain_fd=spectra)
    compare_models.main([*args, "--train_injections", str(training), "--injections", str(signals)])
    mixed = json.loads((tmp_path / "waveforms.json").read_text())
    with pytest.raises(ValueError, match="different weights"):
        compare_models.main([*replay_args, "--outdir", str(tmp_path / "mismatch"),
                             "--match_reference", str(replay / "waveforms.json")])
    assert mixed["training_cases"] == 4 and mixed["n_train"] == report["n_train"]
    for key, row in mixed["models"].items():
        if key.endswith("_7"):
            assert np.isfinite(row["loss"]).all() and row["loss"] != models[key]["loss"]
        else:
            assert row == models[key]

    joint = tmp_path / "joint"
    options = [*common, "--joint_weight", "1", "--noise_pair", "--injections", str(signals),
               "--waveform_models", *WaveformCNN.variants,
               "--natural_phase", "--trigger_fraction", ".25"]
    with pytest.raises(ValueError, match="training injections"):
        compare_models.main(options)
    compare_models.main([*options, "--train_injections", str(training), "--outdir", str(joint)])
    loaded = tmp_path / "loaded"
    with pytest.raises(ValueError, match="metadata mismatch"):
        compare_models.main([*options, "--trigger_fraction", "1", "--replay_dir", str(joint), "--outdir", str(loaded)])
    compare_models.main([*options, "--replay_dir", str(joint), "--outdir", str(loaded)])
    first, second = [json.loads((p / "waveforms.json").read_text())["models"] for p in (joint, loaded)]
    for variant in WaveformCNN.variants:
        name = f"{variant}_joint_7"
        assert np.isfinite(first[name]["loss"]).all()
        assert first[name]["scores"] == second[name]["scores"]

    dest = tmp_path / "context"
    context = [*options, "--replay_dir", str(joint), "--context_bank", str(training), "--outdir", str(dest)]
    with pytest.raises(ValueError, match="lead_fd"):
        compare_models.main(context)
    np.savez(training, event_ids=train_ids, strain_fd=spectra, lead_fd=np.zeros((len(train_ids), 226), np.complex64))
    np.savez(signals, event_ids=ids, strain_fd=np.ones((len(ids), 513), np.complex64),
             lead_fd=np.ones((len(ids), 226), np.complex64))
    compare_models.main(context)
    replayed = json.loads((dest / "waveforms.json").read_text())
    np.testing.assert_array_equal(replayed["context_gain"], 0)
    assert replayed["models"] == second
    bayes = tmp_path / "bayes"
    compare_models.main([*options, "--replay_dir", str(joint), "--joint_bank", str(training), "--outdir", str(bayes)])
    scores = json.loads((bayes / "waveforms.json").read_text())["models"]["joint_bayes"]["scores"]
    assert np.isfinite(list(scores.values())).all()


def test_phase_grid_uses_shared_optimizer_and_distinct_models(tmp_path, monkeypatch, raw_catalogue):
    import math
    from functools import partial
    from scripts import train_transformer_sgd, eval_static

    loaders = partial(train_transformer_sgd.make_dataloaders, datadir=raw_catalogue)
    monkeypatch.setattr(train_transformer_sgd, "make_dataloaders", loaders)

    def run(cmd):
        if cmd[1] == "scripts/train_transformer_sgd.py":
            assert train_transformer_sgd.main(cmd[2:]) == 0
        else:
            assert cmd[1] == "scripts/eval_static.py"
            eval_static.main([*cmd[2:], "--datadir", str(raw_catalogue)])

    monkeypatch.setattr(compare_models, "_run", run)
    compare_models.main(["--phase_comparison", "--outdir", str(tmp_path),
                         "--sgd_epochs", "1", "--sgd_max_train_batches", "1",
                         "--train_batch_size", "2"])
    rows = json.loads((tmp_path / "ablation_results.json").read_text())["rows"]
    roles = {row["model_name"]: row["phase_role"] for row in rows}
    assert roles["phase_equivariant"] == "primary"
    assert roles["phase_hybrid"] == "physics_comparator"
    assert roles["phase_real"] == "real_baseline"
    assert {r["model_name"] for r in rows} == {
        "phase_magnitude", "phase_real", "phase_time", "phase_complex",
        "phase_equivariant", "phase_hybrid", "param_transformer",
    }
    configs = []
    for row in rows:
        assert row["overlap"] is None
        assert all(math.isfinite(row[k]) for k in ("loss", "energy_ratio", "median_delta_vs_real",
                                                   "delta_ci_low", "delta_ci_high"))
        path = Path(row["run_dir"]) / "config_resolved.json"
        configs.append(json.loads(path.read_text())["es_config"])
    for key in ("sgd_epochs", "sgd_lr", "train_batch_size", "seed", "phi_head",
                "lambda_overlap", "predict_uncertainty"):
        assert len({cfg[key] for cfg in configs}) == 1


def test_paired_comparison_uses_event_differences(tmp_path):
    rows = []
    for model, values in (("phase_real", (1., .5)), ("phase_complex", (.75, .25))):
        root = tmp_path / model
        root.mkdir()
        rows.append({"model_name": model, "run_dir": str(root)})
        events = [dict(method=model, event=str(j), group="shared", energy_ratio=v)
                  for j, v in enumerate(values)]
        file = root / "subtraction.json"
        file.write_text(json.dumps({"events": events, "manifest_hash": "abc"}))
    compare_models._paired_differences(rows)
    assert rows[1]["median_delta_vs_real"] == rows[1]["delta_ci_high"] == -.25
    file.write_text(json.dumps({"events": events[::-1], "manifest_hash": "abc"}))
    with pytest.raises(ValueError):
        compare_models._paired_differences(rows)
