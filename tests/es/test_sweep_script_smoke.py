import csv
import json
from pathlib import Path

import pytest

from scripts import sweep_models
from scripts import analyze_label_quality

pytestmark = pytest.mark.usefixtures("baseline_catalogue")


def test_run_flag_sweep_tiny_smoke(tmp_path: Path):
    outdir = tmp_path / "flag_sweep"
    rc = sweep_models.main([
        "--outdir",
        str(outdir),
        "--device",
        "cpu",
        "--tiny",
        "--seeds",
        "123,124",
        "--no_plots",
    ])
    assert rc == 0

    csv_path = outdir / "results.csv"
    json_path = outdir / "results.json"
    agg_path = outdir / "results_agg.csv"
    assert csv_path.exists()
    assert json_path.exists()
    assert agg_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for col in (
        "seed",
        "phi_head",
        "two_component",
        "comp2_mode",
        "comp2_gating",
        "basis_mode",
        "basis_size",
        "lambda_basis_l1",
        "lambda_basis_energy",
        "use_physics_residual",
        "residual_weighting",
        "lambda_resid",
        "loss_total",
        "loss_env",
        "loss_shift",
        "loss_resid_obj",
        "phi_circ_mae_rad",
        "phi_circ_rmse_rad",
        "residual_energy_none",
        "residual_energy_invasd",
        "residual_energy_psd",
        "h1_energy_weighted",
        "h2_energy_weighted",
        "comp2_energy_ratio",
        "comp2_energy_ratio_invalid_reason",
        "basis_coeff_l1_mean",
        "basis_energy_weighted_mean",
        "basis_active_frac",
        "basis_coeff_l1_mean_k0",
        "basis_energy_weighted_mean_k0",
        "basis_active_frac_k0",
        "h1_energy_weighted_k1",
        "h2_energy_weighted_k1",
        "comp2_energy_ratio_k1",
        "residual_energy_psd_k0",
        "residual_energy_invasd_k0",
        "phi_circ_mae_rad_k0",
        "param_rmse_log_f0_k0",
        "n_k0",
        "resid_metric_over_obj",
        "resid_metric_invasd_over_obj",
        "fit_std",
    ):
        assert col in rows[0]

    with agg_path.open("r", encoding="utf-8", newline="") as f:
        agg_rows = list(csv.DictReader(f))
    assert agg_rows
    for col in (
        "phi_head",
        "two_component",
        "comp2_mode",
        "comp2_gating",
        "basis_mode",
        "basis_size",
        "lambda_basis_l1",
        "lambda_basis_energy",
        "use_physics_residual",
        "residual_weighting",
        "lambda_resid",
        "n_seeds",
        "loss_total_mean",
        "loss_total_std",
        "residual_energy_psd_mean",
        "residual_energy_psd_std",
        "h1_energy_weighted_mean",
        "h2_energy_weighted_mean",
        "comp2_energy_ratio_mean",
        "basis_coeff_l1_mean_mean",
        "basis_energy_weighted_mean_mean",
        "basis_active_frac_mean",
        "residual_energy_psd_k0_mean",
        "residual_energy_psd_k0_std",
        "n_k0_mean",
        "n_k0_std",
    ):
        assert col in agg_rows[0]


def test_run_flag_sweep_safe_mode_resume_chunk(tmp_path: Path):
    outdir = tmp_path / "flag_sweep_resume"
    base_args = [
        "--outdir",
        str(outdir),
        "--device",
        "cpu",
        "--tiny",
        "--seeds",
        "123,124",
        "--resume",
        "--max_runs",
        "1",
        "--safe_mode",
        "--torch_threads",
        "1",
        "--torch_interop_threads",
        "1",
        "--no_plots",
    ]

    assert sweep_models.main(base_args) == 0
    with (outdir / "results.csv").open("r", encoding="utf-8", newline="") as f:
        rows1 = list(csv.DictReader(f))
    assert len(rows1) == 1

    assert sweep_models.main(base_args) == 0
    with (outdir / "results.csv").open("r", encoding="utf-8", newline="") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == 2

    assert sweep_models.main(base_args) == 0
    with (outdir / "results.csv").open("r", encoding="utf-8", newline="") as f:
        rows3 = list(csv.DictReader(f))
    assert len(rows3) == 2


def test_run_flag_sweep_guardrail_strict_blocks_risky(monkeypatch, tmp_path: Path):
    outdir = tmp_path / "flag_sweep_guardrail"

    def _risky_only(*_, **__):
        return [
            {
                "phi_head": "sincos",
                "use_physics_residual": True,
                "residual_weighting": "psd",
                "lambda_resid": 0.03,
            }
        ]

    monkeypatch.setattr(sweep_models, "_sweep_grid", _risky_only)

    with pytest.raises(ValueError, match="risky combo blocked"):
        sweep_models.main(
            [
                "--outdir",
                str(outdir),
                "--device",
                "cpu",
                "--strict_config",
                "--no_plots",
            ]
        )


def test_run_flag_sweep_guardrail_marks_invalid(monkeypatch, tmp_path: Path):
    outdir = tmp_path / "flag_sweep_guardrail_non_strict"

    def _risky_only(*_, **__):
        return [
            {
                "phi_head": "sincos",
                "use_physics_residual": True,
                "residual_weighting": "psd",
                "lambda_resid": 0.03,
            }
        ]

    monkeypatch.setattr(sweep_models, "_sweep_grid", _risky_only)
    rc = sweep_models.main(
        [
            "--outdir",
            str(outdir),
            "--device",
            "cpu",
            "--no_plots",
        ]
    )
    assert rc == 0
    with (outdir / "results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0].get("invalid_reason", "")


def test_run_flag_sweep_tiny_deployable_smoke(tmp_path: Path):
    outdir = tmp_path / "flag_sweep_deployable"
    rc = sweep_models.main(
        [
            "--outdir",
            str(outdir),
            "--device",
            "cpu",
            "--tiny",
            "--deployable_only",
            "--max_runs",
            "1",
            "--no_plots",
        ]
    )
    assert rc == 0
    ranked_path = outdir / "deployable_ranked.csv"
    assert ranked_path.exists()
    with ranked_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for col in (
        "rank",
        "two_component",
        "comp2_gating",
        "lambda_comp2",
        "residual_energy_psd_k1_mean",
        "residual_energy_psd_worstclass_mean",
        "phi_circ_mae_rad_mean",
    ):
        assert col in rows[0]


def test_analyze_label_quality_smoke(tmp_path: Path, raw_catalogue):
    outdir = tmp_path / "label_quality"
    rc = analyze_label_quality.main(
        [
            "--datadir", str(raw_catalogue),
            "--outdir",
            str(outdir),
            "--n_max",
            "32",
            "--num_plots",
            "0",
            "--split",
            "validation",
            "--use_psd_weighting",
            "psd",
        ]
    )
    assert rc == 0
    summary_path = outdir / "summary.json"
    rows_path = outdir / "label_fit_ratios.csv"
    assert summary_path.exists()
    assert rows_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "overall_ratio" in summary
    assert "per_class_ratio" in summary
    assert "within_between" in summary
