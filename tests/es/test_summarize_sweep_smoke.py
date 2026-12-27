from pathlib import Path

from scripts import sweep_models, summarize_sweep


def test_summarize_sweep_smoke(tmp_path: Path, capsys, baseline_catalogue):
    outdir = tmp_path / "flag_sweep"
    rc_run = sweep_models.main(
        [
            "--outdir",
            str(outdir),
            "--device",
            "cpu",
            "--tiny",
            "--seeds",
            "123,124",
            "--no_plots",
        ]
    )
    assert rc_run == 0

    rc_sum = summarize_sweep.main(
        [
            "--outdir",
            str(outdir),
            "--primary",
            "residual_energy_psd_worstclass_mean",
            "--secondary",
            "phi_circ_mae_rad_mean",
            "--min_fit_std",
            "0",
        ]
    )
    assert rc_sum == 0

    ranked_path = outdir / "ranked.csv"
    summary_path = outdir / "summary.txt"
    assert ranked_path.exists()
    assert summary_path.exists()
    assert ranked_path.read_text(encoding="utf-8").strip()
    assert summary_path.read_text(encoding="utf-8").strip()

    captured = capsys.readouterr()
    assert "Recommended" in captured.out
    assert "Best worstclass residual config" in captured.out
    assert "Best use_physics_residual=0" in captured.out
    assert "Best use_physics_residual=1" in captured.out
