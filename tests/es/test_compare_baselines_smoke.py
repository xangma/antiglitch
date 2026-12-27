import json
from pathlib import Path

from scripts import compare_baselines
from scripts import evaluate_baseline


def test_compare_baselines_smoke(tmp_path: Path, baseline_catalogue):
    a_outdir = tmp_path / "baseline_a"
    b_outdir = tmp_path / "baseline_b"
    cmp_outdir = tmp_path / "baseline_cmp"
    common = [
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
    rc_a = evaluate_baseline.main(["--outdir", str(a_outdir), "--two_component", "0", *common])
    rc_b = evaluate_baseline.main(
        [
            "--outdir",
            str(b_outdir),
            "--preset",
            "subtraction_prod",
            "--materialize_train",
            "0",
            "--two_component",
            "1",
            "--lambda_comp2",
            "1e-4",
            *common,
        ]
    )
    assert rc_a == 0
    assert rc_b == 0
    rc_cmp = compare_baselines.main(
        ["--a", str(a_outdir), "--b", str(b_outdir), "--outdir", str(cmp_outdir)]
    )
    assert rc_cmp == 0
    cmp_json = cmp_outdir / "compare_baselines.json"
    cmp_txt = cmp_outdir / "compare_baselines.txt"
    assert cmp_json.exists()
    assert cmp_txt.exists()
    payload = json.loads(cmp_json.read_text(encoding="utf-8"))
    assert "metrics" in payload
    assert "config_differences" in payload
    assert "arg_differences" in payload
    assert "residual_energy_psd_k1" in payload["metrics"]
    txt = cmp_txt.read_text(encoding="utf-8")
    assert "Metric deltas (B - A):" in txt
    assert "Config differences:" in txt
