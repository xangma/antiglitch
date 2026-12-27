import json
from pathlib import Path

import pytest

from scripts import evaluate_baseline


def test_run_baseline_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_smoke"
    rc = evaluate_baseline.main(
        [
            "--outdir",
            str(outdir),
            "--generations",
            "1",
            "--population_size",
            "2",
            "--eval_batches_per_member",
            "1",
            "--num_plots",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    cfg_path = outdir / "config_resolved.json"
    env_path = outdir / "env.json"
    metrics_path = outdir / "metrics.json"
    readme_path = outdir / "README.txt"
    ckpt_dir = outdir / "checkpoint"
    ckpt_file = ckpt_dir / "es_cvnn.pt"

    assert cfg_path.exists()
    assert env_path.exists()
    assert metrics_path.exists()
    assert readme_path.exists()
    assert ckpt_dir.exists()
    assert ckpt_file.exists()

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    env = json.loads(env_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert "args" in cfg
    assert "es_config" in cfg
    assert "derived" in cfg
    assert "git_commit" in env
    assert "git_dirty" in env
    assert "python_version" in env
    assert "torch_version" in env
    assert "command_line" in env
    assert "requested_device" in env
    assert "effective_device" in env
    assert "cuda_diagnostics" in env
    assert "train_eval" in metrics
    assert "test_eval" in metrics
    assert "requested_device" in cfg["derived"]
    assert "effective_device" in cfg["derived"]

    for section in ("train_eval", "test_eval"):
        row = metrics[section]
        for key in (
            "residual_energy_psd",
            "phi_circ_mae_rad",
            "phi_circ_rmse_rad",
            "residual_energy_psd_k0",
            "residual_energy_psd_k1",
            "residual_energy_psd_k2",
            "residual_energy_psd_k3",
            "n_k0",
            "n_k1",
            "n_k2",
            "n_k3",
        ):
            assert key in row


def test_run_baseline_require_cuda_fails_loud(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(evaluate_baseline.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(evaluate_baseline.torch.cuda, "device_count", lambda: 0)
    outdir = tmp_path / "baseline_require_cuda"
    with pytest.raises(RuntimeError) as ei:
        evaluate_baseline.main(
            [
                "--outdir",
                str(outdir),
                "--device",
                "cuda",
                "--require_device",
                "cuda",
                "--generations",
                "1",
                "--population_size",
                "2",
                "--eval_batches_per_member",
                "1",
                "--num_plots",
                "0",
            ]
        )
    msg = str(ei.value)
    assert "torch.version.cuda" in msg
    assert "sys.executable" in msg


def test_run_baseline_subtraction_preset_sets_materialize_train():
    args = evaluate_baseline._parse_args(["--preset", "subtraction_prod"])
    applied = evaluate_baseline._apply_subtraction_prod_preset(args, {"--preset"})
    assert args.two_component == 0
    assert "materialize_train" in applied
    assert args.materialize_train == 1
    assert args.materialize_test == 0


def test_run_baseline_basis_mode_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_basis_smoke"
    rc = evaluate_baseline.main(
        [
            "--outdir",
            str(outdir),
            "--generations",
            "1",
            "--population_size",
            "2",
            "--eval_batches_per_member",
            "1",
            "--max_eval_batches",
            "1",
            "--num_plots",
            "0",
            "--device",
            "cpu",
            "--basis_mode",
            "learned",
            "--basis_size",
            "2",
            "--lambda_basis_l1",
            "0.0",
            "--lambda_basis_energy",
            "0.0",
        ]
    )
    assert rc == 0
    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = metrics["test_eval"]
    for key in (
        "basis_coeff_l1_mean",
        "basis_energy_weighted_mean",
        "basis_active_frac",
        "basis_coeff_l1_mean_k0",
        "basis_energy_weighted_mean_k0",
        "basis_active_frac_k0",
    ):
        assert key in test_eval
