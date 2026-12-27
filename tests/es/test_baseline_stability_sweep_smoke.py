import csv
import json
from pathlib import Path

from scripts import evaluate_baseline


def test_baseline_stability_sweep_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_stability"
    rc = evaluate_baseline.main(
        [
            "--outdir",
            str(outdir),
            "--device",
            "cpu",
            "--generations",
            "1",
            "--population_size",
            "2",
            "--train_batch_size",
            "8",
            "--materialize_train",
            "0",
            "--max_eval_batches",
            "1",
            "--num_plots",
            "0",
            "--sweep_stability",
            "--seeds",
            "123,124",
            "--sigma_values",
            "0.01",
            "--eval_batches_values",
            "1",
        ]
    )
    assert rc == 0

    per_seed = outdir / "stability_per_seed.csv"
    agg = outdir / "stability_agg.json"
    ranked = outdir / "stability_ranked.csv"
    summary = outdir / "stability.txt"
    assert per_seed.exists()
    assert agg.exists()
    assert ranked.exists()
    assert summary.exists()

    with per_seed.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for key in (
        "seed",
        "sigma",
        "eval_batches_per_member",
        "test_residual_energy_psd_k1",
        "test_residual_energy_psd_worstclass",
        "test_residual_energy_psd_nonkoi_max",
        "test_frac_nonfinite_h",
        "test_frac_nonfinite_resid",
        "test_invalid_reason",
        "test_used_fallback_metrics",
        "test_aborted",
    ):
        assert key in rows[0]

    agg_obj = json.loads(agg.read_text(encoding="utf-8"))
    assert isinstance(agg_obj, dict)
    assert isinstance(agg_obj.get("rows"), list)
    assert agg_obj["rows"]

    with ranked.open("r", encoding="utf-8", newline="") as f:
        ranked_rows = list(csv.DictReader(f))
    assert ranked_rows
    cols = set(ranked_rows[0].keys())
    for key in (
        "rank",
        "sigma",
        "eval_batches_per_member",
        "test_residual_energy_psd_k1_mean",
        "test_residual_energy_psd_worstclass_mean",
        "test_residual_energy_psd_nonkoi_max_mean",
        "n_valid",
        "invalid_count",
    ):
        assert key in cols
    assert any(int(float(r.get("n_valid", 0))) > 0 for r in ranked_rows)
