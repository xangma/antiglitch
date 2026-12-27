import csv
import json
from pathlib import Path

from scripts import evaluate_baseline


def test_baseline_ab_multiseed_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_ab_multiseed"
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
            "--eval_batches_per_member",
            "1",
            "--max_eval_batches",
            "1",
            "--num_plots",
            "0",
            "--ab_compare_two_component",
            "--seeds",
            "123,124",
            "--lambda_comp2_values",
            "0.001",
        ]
    )
    assert rc == 0

    per_seed = outdir / "compare_per_seed.csv"
    agg = outdir / "compare_agg.json"
    ranked = outdir / "compare_ranked.csv"
    assert per_seed.exists()
    assert agg.exists()
    assert ranked.exists()

    with per_seed.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    cols = set(rows[0].keys())
    for key in (
        "seed",
        "variant",
        "lambda_comp2",
        "test_residual_energy_psd_k1",
        "test_residual_energy_psd_worstclass",
        "test_invalid_reason",
        "test_frac_nonfinite_h",
    ):
        assert key in cols
    variants = {r.get("variant") for r in rows}
    assert "A" in variants
    assert "B" in variants

    agg_obj = json.loads(agg.read_text(encoding="utf-8"))
    assert isinstance(agg_obj, dict)
    assert isinstance(agg_obj.get("rows"), list)
    assert agg_obj["rows"]
