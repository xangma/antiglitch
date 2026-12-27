import json
from pathlib import Path

from antiglitch.cvnn.es.trainer import EggrollESTrainer
from scripts import eggroll_es_cvnn
from scripts import summarize_training


def test_es_eval_bundle_smoke(
    tmp_path: Path,
    monkeypatch,
    dummy_model_param5,
    train_loader_param5,
):
    eval_outdir = tmp_path / "es_eval_bundle"

    def _fake_build_model(cfg, device):
        return dummy_model_param5.to(device)

    def _fake_make_dataloaders(**kwargs):
        return train_loader_param5, train_loader_param5

    def _fake_eval_bundle_metrics(self, **kwargs):
        train = {
            "residual_energy_psd": 10.0,
            "residual_energy_psd_k0": 9.0,
            "residual_energy_psd_k1": 11.0,
            "residual_energy_psd_k2": 8.0,
            "residual_energy_psd_k3": 7.0,
            "frac_nonfinite_h": 0.0,
            "frac_nonfinite_resid": 0.0,
        }
        test = {
            "residual_energy_psd": 12.0,
            "residual_energy_psd_k0": 10.0,
            "residual_energy_psd_k1": 13.0,
            "residual_energy_psd_k2": 9.0,
            "residual_energy_psd_k3": 8.0,
            "frac_nonfinite_h": 0.0,
            "frac_nonfinite_resid": 0.0,
        }
        return train, test

    monkeypatch.setattr(eggroll_es_cvnn, "build_model", _fake_build_model)
    monkeypatch.setattr(eggroll_es_cvnn, "make_dataloaders", _fake_make_dataloaders)
    monkeypatch.setattr(EggrollESTrainer, "_evaluate_bundle_metrics", _fake_eval_bundle_metrics)

    eggroll_es_cvnn.main(
        [
            "--log_dir", str(tmp_path / "logs"),
            "--ckpt_path", str(tmp_path / "model.pt"),
            "--device",
            "cpu",
            "--generations",
            "1",
            "--population_size",
            "2",
            "--eval_batches_per_member",
            "1",
            "--train_batch_size",
            "2",
            "--num_workers",
            "0",
            "--model_name",
            "param_encoder",
            "--target_kind",
            "param5",
            "--log_backend",
            "none",
            "--run_name",
            "es_evalbundle_smoke",
            "--eval_bundle",
            "1",
            "--eval_bundle_outdir",
            str(eval_outdir),
            "--eval_max_eval_batches",
            "4",
            "--eval_every_gens",
            "0",
            "--eval_num_plots",
            "0",
        ]
    )

    metrics_path = eval_outdir / "metrics.json"
    cfg_path = eval_outdir / "config_resolved.json"
    env_path = eval_outdir / "env.json"
    history_path = eval_outdir / "eval_history.csv"
    assert metrics_path.exists()
    assert cfg_path.exists()
    assert env_path.exists()
    assert history_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    env = json.loads(env_path.read_text(encoding="utf-8"))

    assert "train_eval" in metrics
    assert "test_eval" in metrics
    assert "es_config" in cfg
    assert "git_commit" in env
    lines = [ln for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 3  # header + train + test
    assert "fit_best_total" in lines[0]
    assert "fit_best_gen" in lines[0]


def test_es_eval_bundle_enforces_baseline_ids_hash(
    tmp_path: Path,
    monkeypatch,
    dummy_model_param5,
    train_loader_param5,
):
    eval_outdir = tmp_path / "es_eval_bundle_enforced"
    baseline_dir = tmp_path / "baseline_ref"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "metrics.json").write_text(
        json.dumps({"test_eval": {"ids_hash": "baseline_hash_123", "max_eval_batches": 1}}),
        encoding="utf-8",
    )
    (baseline_dir / "eval_ids.json").write_text(
        json.dumps({"test": {"ids": ["id0", "id1"], "k": [0, 1], "ids_hash": "baseline_hash_123", "n_samples": 2}}),
        encoding="utf-8",
    )

    def _fake_build_model(cfg, device):
        return dummy_model_param5.to(device)

    def _fake_make_dataloaders(**kwargs):
        return train_loader_param5, train_loader_param5

    def _fake_eval_bundle_metrics(self, **kwargs):
        train = {
            "residual_energy_psd": 10.0,
            "residual_energy_psd_k0": 9.0,
            "residual_energy_psd_k1": 11.0,
            "residual_energy_psd_k2": 8.0,
            "residual_energy_psd_k3": 7.0,
            "frac_nonfinite_h": 0.0,
            "frac_nonfinite_resid": 0.0,
            "ids_hash": "train_hash",
            "n_samples": 2,
            "n_k0": 1,
            "n_k1": 1,
            "n_k2": 0,
            "n_k3": 0,
        }
        test = {
            "residual_energy_psd": 12.0,
            "residual_energy_psd_k0": 10.0,
            "residual_energy_psd_k1": 13.0,
            "residual_energy_psd_k2": 9.0,
            "residual_energy_psd_k3": 8.0,
            "frac_nonfinite_h": 0.0,
            "frac_nonfinite_resid": 0.0,
            "ids_hash": "baseline_hash_123",
            "n_samples": 2,
            "n_k0": 1,
            "n_k1": 1,
            "n_k2": 0,
            "n_k3": 0,
            "eval_ids": ["id0", "id1"],
            "eval_k": [0, 1],
        }
        return train, test

    monkeypatch.setattr(eggroll_es_cvnn, "build_model", _fake_build_model)
    monkeypatch.setattr(eggroll_es_cvnn, "make_dataloaders", _fake_make_dataloaders)
    monkeypatch.setattr(EggrollESTrainer, "_evaluate_bundle_metrics", _fake_eval_bundle_metrics)

    eggroll_es_cvnn.main(
        [
            "--log_dir", str(tmp_path / "logs"),
            "--ckpt_path", str(tmp_path / "model.pt"),
            "--device",
            "cpu",
            "--generations",
            "1",
            "--population_size",
            "2",
            "--eval_batches_per_member",
            "1",
            "--train_batch_size",
            "2",
            "--num_workers",
            "0",
            "--model_name",
            "param_encoder",
            "--target_kind",
            "param5",
            "--log_backend",
            "none",
            "--run_name",
            "es_evalbundle_enforced",
            "--eval_bundle",
            "1",
            "--eval_bundle_outdir",
            str(eval_outdir),
            "--eval_baseline_dir",
            str(baseline_dir),
            "--eval_max_eval_batches",
            "4",
            "--eval_every_gens",
            "0",
            "--eval_num_plots",
            "0",
        ]
    )

    metrics = json.loads((eval_outdir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_eval"]["ids_hash"] == "baseline_hash_123"


def test_param_objective_eval_bundle_smoke(
    tmp_path: Path,
    monkeypatch,
    dummy_model_param5,
    train_loader_param5,
):
    eval_outdir = tmp_path / "es_eval_bundle_param"
    baseline_dir = tmp_path / "baseline_ref_param"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "metrics.json").write_text(
        json.dumps({"test_eval": {"ids_hash": "param_hash_123", "max_eval_batches": 1}}),
        encoding="utf-8",
    )
    (baseline_dir / "eval_ids.json").write_text(
        json.dumps({"test": {"ids": ["id0", "id1"], "k": [0, 1], "ids_hash": "param_hash_123", "n_samples": 2}}),
        encoding="utf-8",
    )

    def _fake_build_model(cfg, device):
        return dummy_model_param5.to(device)

    def _fake_make_dataloaders(**kwargs):
        return train_loader_param5, train_loader_param5

    def _fake_eval_bundle_metrics(self, **kwargs):
        train = {
            "ids_hash": "train_hash_param",
            "n_samples": 2,
            "n_k0": 1,
            "n_k1": 1,
            "n_k2": 0,
            "n_k3": 0,
            "residual_energy_psd": 10.0,
            "residual_energy_psd_k0": 9.0,
            "residual_energy_psd_k1": 11.0,
            "residual_energy_psd_k2": 8.0,
            "residual_energy_psd_k3": 7.0,
            "phi_circ_mae_rad": 1.2,
            "param_rmse_log_amp": 0.2,
            "param_rmse_log_f0": 0.3,
            "param_rmse_log_gamma": 0.4,
            "param_rmse_t0": 0.5,
            "param_rmse_mean": 0.35,
            "param_rmse_mean_k1": 0.4,
            "param_score_mean": 2.1,
            "param_score_mean_k1": 2.4,
            "frac_nonfinite_h": 0.0,
            "frac_nonfinite_resid": 0.0,
        }
        test = dict(train)
        test["ids_hash"] = "param_hash_123"
        test["eval_ids"] = ["id0", "id1"]
        test["eval_k"] = [0, 1]
        return train, test

    monkeypatch.setattr(eggroll_es_cvnn, "build_model", _fake_build_model)
    monkeypatch.setattr(eggroll_es_cvnn, "make_dataloaders", _fake_make_dataloaders)
    monkeypatch.setattr(EggrollESTrainer, "_evaluate_bundle_metrics", _fake_eval_bundle_metrics)

    eggroll_es_cvnn.main(
        [
            "--log_dir", str(tmp_path / "logs"),
            "--ckpt_path", str(tmp_path / "model.pt"),
            "--device",
            "cpu",
            "--generations",
            "1",
            "--population_size",
            "4",
            "--eval_batches_per_member",
            "1",
            "--train_batch_size",
            "2",
            "--num_workers",
            "0",
            "--model_name",
            "param_encoder",
            "--target_kind",
            "param5",
            "--objective",
            "param",
            "--log_backend",
            "none",
            "--run_name",
            "es_evalbundle_param_smoke",
            "--eval_bundle",
            "1",
            "--eval_bundle_outdir",
            str(eval_outdir),
            "--eval_baseline_dir",
            str(baseline_dir),
            "--select_best_by",
            "eval_test_param_rmse_mean",
            "--eval_max_eval_batches",
            "2",
        ]
    )

    metrics = json.loads((eval_outdir / "metrics.json").read_text(encoding="utf-8"))
    test_eval = metrics["test_eval"]
    assert float(test_eval["param_rmse_mean"]) == 0.35
    assert float(test_eval["param_rmse_log_amp"]) == 0.2
    assert float(test_eval["param_score_mean"]) == 2.1
    assert float(test_eval["param_score_mean_k1"]) == 2.4
    assert float(test_eval["phi_circ_mae_rad"]) == 1.2
    assert float(test_eval["residual_energy_psd_k1"]) == 11.0


def test_summarize_run_smoke(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "train_eval": {
                    "residual_energy_psd": 10.0,
                    "residual_energy_psd_k0": 9.0,
                    "residual_energy_psd_k1": 12.0,
                    "residual_energy_psd_k2": 8.5,
                    "residual_energy_psd_k3": 8.0,
                    "phi_circ_mae_rad": 2.1,
                    "n_k0": 10,
                    "n_k1": 10,
                    "n_k2": 10,
                    "n_k3": 10,
                },
                "test_eval": {
                    "residual_energy_psd": 11.0,
                    "residual_energy_psd_k0": 10.0,
                    "residual_energy_psd_k1": 13.0,
                    "residual_energy_psd_k2": 9.0,
                    "residual_energy_psd_k3": 8.0,
                    "phi_circ_mae_rad": 2.0,
                    "n_k0": 5,
                    "n_k1": 5,
                    "n_k2": 5,
                    "n_k3": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "config_resolved.json").write_text(
        json.dumps(
            {
                "es_config": {
                    "seed": 123,
                    "preset": "subtraction_prod",
                    "noise_scale": 0.003,
                    "eval_batches_per_member": 4,
                    "fixed_eval_batches": True,
                    "materialize_train": True,
                    "materialize_test": False,
                },
                "derived": {"effective_device": "cpu", "eval_batches_hash": "abc123"},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "env.json").write_text(
        json.dumps({"git_commit": "deadbeef", "git_dirty": True}), encoding="utf-8"
    )
    (run_dir / "eval_history.csv").write_text(
        "gen,split,residual_energy_psd,residual_energy_psd_k0,residual_energy_psd_k1,residual_energy_psd_k2,residual_energy_psd_k3,worstclass,nonkoi_max,phi_circ_mae_rad\n"
        "1,test,20,19,22,18,17,22,19,2.2\n"
        "2,test,15,14,18,13,12,18,14,2.1\n"
        "3,test,11,10,13,9,8,13,10,2.0\n",
        encoding="utf-8",
    )
    (run_dir / "train.log").write_text(
        "[gen 0001] | loss_mean=7.1 | fit_mean=-7.1 | fit_std=0.2 | fit_best_gen=-6.9 | fit_best_total=-6.9\n"
        "[gen 0002] | loss_mean=6.8 | fit_mean=-6.8 | fit_std=0.3 | fit_best_gen=-6.5 | fit_best_total=-6.5\n",
        encoding="utf-8",
    )

    rc = summarize_training.main(["--run_dir", str(run_dir), "--num_examples", "0"])
    assert rc == 0
    md = run_dir / "run_report.md"
    js = run_dir / "run_report.json"
    assert md.exists()
    assert js.exists()
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert "identity" in payload
    assert "training" in payload
    assert "eval" in payload
