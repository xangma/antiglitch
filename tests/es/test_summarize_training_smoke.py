import json
from pathlib import Path

from scripts import evaluate_baseline
from scripts import summarize_training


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
                },
                "test_eval": {
                    "residual_energy_psd": 11.0,
                    "residual_energy_psd_k0": 10.0,
                    "residual_energy_psd_k1": 13.0,
                    "residual_energy_psd_k2": 9.0,
                    "residual_energy_psd_k3": 8.0,
                    "phi_circ_mae_rad": 2.0,
                    "ids_hash": "abc123hash",
                    "n_samples": 20,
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
        json.dumps(
            {
                "git_commit": "deadbeef",
                "git_dirty": True,
                "requested_device": "cuda",
                "effective_device": "cuda",
                "cuda_diagnostics": {"cuda_device_names": ["GPU-0"]},
            }
        ),
        encoding="utf-8",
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
    baseline_dir = tmp_path / "baseline_ref"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "metrics.json").write_text(
        json.dumps({"test_eval": {"ids_hash": "abc123hash"}}), encoding="utf-8"
    )

    rc = summarize_training.main(
        [
            "--run_dir",
            str(run_dir),
            "--num_examples",
            "0",
            "--canonical_baseline_dir",
            str(baseline_dir),
        ]
    )
    assert rc == 0
    md = run_dir / "run_report.md"
    js = run_dir / "run_report.json"
    diag = run_dir / "run_report_diagnostics.png"
    assert md.exists()
    assert js.exists()
    assert diag.exists()
    chat = run_dir / "chat_summary.txt"
    assert chat.exists()
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert "identity" in payload
    assert "training" in payload
    assert "eval" in payload
    assert payload["identity"]["ids_hash"] == "abc123hash"
    assert payload["identity"]["requested_device"] == "cuda"
    assert payload["identity"]["effective_device"] == "cuda"
    assert payload["identity"]["cuda_name"] == "GPU-0"
    assert payload["parity"]["ids_hash_match"] is True
    assert payload["parity"]["canonical_baseline_dir"] == str(baseline_dir)
    md_text = md.read_text(encoding="utf-8")
    assert "abc123hash" in md_text


def test_summarize_run_generate_examples_smoke(tmp_path: Path, baseline_catalogue):
    outdir = tmp_path / "baseline"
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
            "1",
            "--num_plots",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rc = summarize_training.main(
        [
            "--run_dir",
            str(outdir),
            "--num_examples",
            "6",
            "--generate_examples",
            "1",
            "--plot_split",
            "test",
        ]
    )
    assert rc == 0
    report_examples = outdir / "report_examples"
    pngs = sorted(report_examples.glob("*.png"))
    assert (outdir / "run_report_diagnostics.png").exists()
    md = (outdir / "run_report.md").read_text(encoding="utf-8")
    if pngs:
        names = [p.name for p in pngs]
        assert len(names) == len(set(names)), "example filenames must be unique"
        assert all("_report_" in n for n in names), "expected traceable report filename pattern"
        assert any(p.name in md for p in pngs)
    else:
        ml = md.lower()
        assert ("strict checkpoint load failed" in ml) or ("none available in this run directory" in ml)
