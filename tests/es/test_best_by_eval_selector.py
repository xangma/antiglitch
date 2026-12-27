import csv
import json
from pathlib import Path

from antiglitch.cvnn.es.trainer import (
    select_best_eval_row_from_history,
    write_best_by_eval_json,
)


def _write_fake_history(path: Path) -> None:
    rows = [
        {
            "gen": 1,
            "split": "test",
            "fit_best_total": -7.0,
            "fit_best_gen": -7.1,
            "residual_energy_psd": 100.0,
            "residual_energy_psd_k1": 120.0,
            "worstclass": 120.0,
            "nonkoi_max": 90.0,
            "param_rmse_mean": 0.40,
            "param_rmse_mean_k1": 0.55,
            "param_score_mean": 3.10,
            "param_score_mean_k1": 3.60,
            "phi_circ_mae_rad": 1.90,
        },
        {
            "gen": 2,
            "split": "test",
            "fit_best_total": -6.0,
            "fit_best_gen": -6.2,
            "residual_energy_psd": 80.0,
            "residual_energy_psd_k1": 70.0,
            "worstclass": 85.0,
            "nonkoi_max": 65.0,
            "param_rmse_mean": 0.28,
            "param_rmse_mean_k1": 0.22,
            "param_score_mean": 2.20,
            "param_score_mean_k1": 1.80,
            "phi_circ_mae_rad": 1.35,
        },
        {
            "gen": 3,
            "split": "test",
            "fit_best_total": -6.5,
            "fit_best_gen": -6.7,
            "residual_energy_psd": 75.0,
            "residual_energy_psd_k1": 90.0,
            "worstclass": 95.0,
            "nonkoi_max": 60.0,
            "param_rmse_mean": 0.31,
            "param_rmse_mean_k1": 0.30,
            "param_score_mean": 2.60,
            "param_score_mean_k1": 2.40,
            "phi_circ_mae_rad": 1.45,
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_best_by_eval_selector_and_json(tmp_path: Path):
    hist = tmp_path / "eval_history.csv"
    _write_fake_history(hist)

    by_k1 = select_best_eval_row_from_history(hist, "eval_test_k1")
    assert by_k1 is not None
    assert int(by_k1["gen"]) == 2
    assert str(by_k1["metric_key"]) == "residual_energy_psd_k1"

    by_worst = select_best_eval_row_from_history(hist, "eval_test_worstclass")
    assert by_worst is not None
    assert int(by_worst["gen"]) == 2

    by_fit = select_best_eval_row_from_history(hist, "fitness")
    assert by_fit is not None
    assert int(by_fit["gen"]) == 2
    assert str(by_fit["metric_key"]) == "fit_best_total"

    by_param = select_best_eval_row_from_history(hist, "eval_test_param_rmse_mean")
    assert by_param is not None
    assert int(by_param["gen"]) == 2
    assert str(by_param["metric_key"]) == "param_rmse_mean"

    by_phi = select_best_eval_row_from_history(hist, "eval_test_phi_mae_rad")
    assert by_phi is not None
    assert int(by_phi["gen"]) == 2
    assert str(by_phi["metric_key"]) == "phi_circ_mae_rad"

    by_param_k1 = select_best_eval_row_from_history(hist, "eval_test_param_rmse_k1")
    assert by_param_k1 is not None
    assert int(by_param_k1["gen"]) == 2
    assert str(by_param_k1["metric_key"]) == "param_rmse_mean_k1"

    by_score = select_best_eval_row_from_history(hist, "eval_test_param_score_mean")
    assert by_score is not None
    assert int(by_score["gen"]) == 2
    assert str(by_score["metric_key"]) == "param_score_mean"

    by_score_k1 = select_best_eval_row_from_history(hist, "eval_test_param_score_k1")
    assert by_score_k1 is not None
    assert int(by_score_k1["gen"]) == 2
    assert str(by_score_k1["metric_key"]) == "param_score_mean_k1"

    out = write_best_by_eval_json(tmp_path, "eval_test_k1", by_k1)
    assert out is not None and out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["select_best_by"] == "eval_test_k1"
    assert int(payload["best"]["gen"]) == 2
