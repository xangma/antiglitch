import json
import math
from pathlib import Path

from scripts import evaluate_baseline


def test_eval_metrics_no_nan_per_class(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_eval_no_nan"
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
            "2",
            "--num_plots",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = metrics.get("test_eval", {})
    resid_global = float(test_eval.get("residual_energy_psd", float("nan")))

    if math.isfinite(resid_global):
        for k in (0, 1, 2, 3):
            nk = int(float(test_eval.get(f"n_k{k}", 0) or 0))
            if nk <= 0:
                continue
            vk = float(test_eval.get(f"residual_energy_psd_k{k}", float("nan")))
            assert math.isfinite(vk), (
                f"expected finite residual_energy_psd_k{k} when n_k{k}={nk} and "
                f"residual_energy_psd is finite; got {vk}"
            )

    reason = str(test_eval.get("invalid_reason", ""))
    assert "eval_metric_nan_in_per_class" not in reason
