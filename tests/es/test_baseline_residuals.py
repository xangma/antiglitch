import json
import math
from pathlib import Path

import numpy as np
import torch

from antiglitch.cvnn.es.losses import decode_param5_pred
from scripts import evaluate_baseline


def test_baseline_dual_residual_metrics_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_dual"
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
            "--num_plots",
            "0",
            "--two_component",
            "1",
            "--comp2_gating",
            "none",
        ]
    )
    assert rc == 0
    m = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = m["test_eval"]
    for k in (
        "residual_energy_psd_theta1_only",
        "residual_energy_psd_theta1_plus_theta2",
        "delta_residual_energy_psd",
        "residual_energy_psd_k1_theta1_only",
        "residual_energy_psd_k1_theta1_plus_theta2",
        "delta_residual_energy_psd_k1",
    ):
        assert k in test_eval
    r = float(test_eval.get("comp2_energy_ratio", float("nan")))
    assert (math.isnan(r) or math.isfinite(r)) and not math.isinf(r)
    log_amp_mean = float(test_eval.get("comp2_log_amp_mean", float("nan")))
    if math.isfinite(log_amp_mean):
        assert log_amp_mean < 100.0


def test_comp2_amp_mapping_for_angle_and_sincos_heads():
    z_amp2 = float(np.log(4.0))
    pred_angle = torch.zeros(1, 10, dtype=torch.float32)
    pred_angle[0, 5] = z_amp2
    scales = [(0., 1.)] * 5
    _, p2_angle = decode_param5_pred(pred_angle, scales, two_component=True)
    pred_sincos = torch.zeros(1, 11, dtype=torch.float32)
    pred_sincos[0, 6] = z_amp2
    _, p2_sincos = decode_param5_pred(pred_sincos, scales, phi_head="sincos", two_component=True)
    amp2_a, amp2_s = p2_angle[:, 0], p2_sincos[:, 0]
    torch.testing.assert_close(amp2_a, torch.tensor([3.]))
    assert torch.allclose(amp2_a, amp2_s, atol=1e-6)


def test_baseline_ab_compare_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_ab"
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
            "--num_plots",
            "0",
            "--ab_compare_two_component",
            "--lambda_comp2_values",
            "0.001",
        ]
    )
    assert rc == 0
    cmp_path = outdir / "compare.txt"
    assert cmp_path.exists()
    txt = cmp_path.read_text(encoding="utf-8")
    assert "delta_residual_energy_psd_k1" in txt


def test_comp2_ratio_tiny_h1_energy_sets_reason(tmp_path: Path, baseline_catalogue, monkeypatch):
    def _tiny_h1(*args, **kwargs):
        h = args[0]
        n = int(h.shape[0])
        return torch.zeros(n, dtype=torch.float64, device=h.device)

    monkeypatch.setattr(evaluate_baseline, "_weighted_template_energy", _tiny_h1)
    outdir = tmp_path / "baseline_ratio_guard"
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
            "--num_plots",
            "0",
            "--two_component",
            "1",
            "--comp2_gating",
            "none",
        ]
    )
    assert rc == 0
    m = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    reason = str(m["test_eval"].get("comp2_energy_ratio_invalid_reason", ""))
    ratio = float(m["test_eval"].get("comp2_energy_ratio", float("nan")))
    assert "tiny_h1_energy" in reason
    assert math.isnan(ratio)


def test_baseline_bump_mode_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline_bump"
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
            "--num_plots",
            "0",
            "--two_component",
            "1",
            "--comp2_mode",
            "bump",
            "--comp2_gating",
            "none",
        ]
    )
    assert rc == 0
    m = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    t = m["test_eval"]
    assert math.isfinite(float(t.get("frac_nonfinite_h", float("nan"))))
    assert "h1_energy_weighted" in t
    assert "h2_energy_weighted" in t
