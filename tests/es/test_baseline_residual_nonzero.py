import json
import math
from pathlib import Path

import torch

from scripts import evaluate_baseline


def test_baseline_residual_energy_is_positive_or_fails_loud(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_nonzero"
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
            "--two_component",
            "1",
            "--comp2_gating",
            "none",
        ]
    )
    assert rc == 0
    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = metrics["test_eval"]
    resid = float(test_eval.get("residual_energy_psd", float("nan")))
    reason = str(test_eval.get("invalid_reason", ""))
    frac_h = float(test_eval.get("frac_nonfinite_h", float("nan")))
    frac_resid = float(test_eval.get("frac_nonfinite_resid", float("nan")))
    if math.isfinite(resid):
        assert resid > 0.0
        assert frac_h == 0.0
        assert frac_resid == 0.0
    else:
        assert "nonfinite_residual_metric" in reason


def test_baseline_nan_template_sets_nonfinite_reason(monkeypatch, tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_nan_template"

    def _nan_synth(y_phys, freqs, return_debug=False, **_kwargs):
        b = int(y_phys.shape[0])
        f = int(freqs.shape[0])
        re = torch.full((b, f), float("nan"), device=y_phys.device)
        im = torch.zeros((b, f), device=y_phys.device)
        h = torch.complex(re, im)
        if return_debug:
            return h, {"env_exp_clip_count": 0.0, "env_exp_clip_frac": 0.0}
        return h

    monkeypatch.setattr("antiglitch.cvnn.es.inference.synth_param5_from_decoded", _nan_synth)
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
            "--two_component",
            "1",
            "--comp2_gating",
            "none",
        ]
    )
    assert rc == 0
    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = metrics["test_eval"]
    resid = float(test_eval.get("residual_energy_psd", float("nan")))
    assert math.isnan(resid)
    reason = str(test_eval.get("invalid_reason", ""))
    assert "nonfinite_residual_metric" in reason


def test_ab_row_with_fallback_reason_and_finite_metrics_is_not_invalid():
    row = {
        "test_aborted": 0,
        "test_residual_energy_psd": 123.0,
        "test_frac_nonfinite_h": 0.0,
        "test_frac_nonfinite_resid": 0.0,
        "test_frac_nonfinite_psd": 0.0,
        "test_invalid_reason": "non-finite residual metric encountered",
        "test_used_fallback_metrics": 1,
    }
    assert evaluate_baseline._is_invalid_eval(row) is False
