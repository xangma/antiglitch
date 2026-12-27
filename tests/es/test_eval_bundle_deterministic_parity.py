from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.eval_bundle import compute_baseline_style_metrics
from scripts.eggroll_es_cvnn import build_model


def _close(a: dict, b: dict, key: str) -> None:
    va = float(a.get(key, float("nan")))
    vb = float(b.get(key, float("nan")))
    assert math.isfinite(va), f"{key} expected finite, got {va}"
    assert math.isfinite(vb), f"{key} actual finite, got {vb}"
    assert va == pytest.approx(vb, rel=1e-6, abs=1e-6), key


def test_eval_bundle_deterministic_parity(tmp_path: Path, raw_catalogue):
    cfg = ESConfig(
        device="cpu",
        model_name="param_encoder",
        target_kind="param5",
        generations=1,
        population_size=2,
        eval_batches_per_member=1,
        train_batch_size=8,
        num_workers=0,
        seed=123,
        materialize=False,
        materialize_train=False,
        materialize_test=False,
        use_physics_residual=True,
        residual_weighting="psd",
        lambda_resid=0.03,
        two_component=False,
        basis_mode="off",
        eval_bundle=True,
        eval_max_eval_batches=2,
        log_backend="none",
        run_name="eval_bundle_parity_test",
    )
    device = torch.device("cpu")
    model = build_model(cfg, device)
    train_loader, val_loader = make_dataloaders(
        device=device,
        datadir=raw_catalogue,
        batch_size=cfg.train_batch_size,
        num_workers=cfg.num_workers,
        materialize=bool(cfg.materialize),
        materialize_train=bool(cfg.materialize_train),
        materialize_test=bool(cfg.materialize_test),
        outtype="complex",
        target_kind=cfg.target_kind,
        seed=cfg.seed,
        pin_memory=False,
        persistent_workers=False,
        return_k=False,
        return_detector_ctx=True,
    )
    trainer = EggrollESTrainer(model, train_loader, val_loader, cfg, Path(tmp_path))
    trainer.model.eval()
    try:
        _, expected_test = compute_baseline_style_metrics(
            trainer, max_eval_batches=int(cfg.eval_max_eval_batches)
        )
        _, actual_test = trainer._evaluate_bundle_metrics()
    finally:
        trainer.logger.finish()

    assert expected_test["split"] == "validation"
    assert expected_test.get("ids_hash") == actual_test.get("ids_hash")
    assert int(expected_test.get("n_samples", -1)) == int(actual_test.get("n_samples", -2))
    for k in (0, 1, 2, 3):
        assert int(expected_test.get(f"n_k{k}", -1)) == int(actual_test.get(f"n_k{k}", -2))

    for key in (
        "residual_energy_psd",
        "residual_energy_psd_k0",
        "residual_energy_psd_k1",
        "residual_energy_psd_k2",
        "residual_energy_psd_k3",
    ):
        if "_k" not in key or expected_test[f"n_{key[-2:]}"] > 0:
            _close(expected_test, actual_test, key)
        else:
            assert math.isnan(expected_test[key]) and math.isnan(actual_test[key])



def test_event_selection_validates_both_ids_and_indices(raw_catalogue):
    from antiglitch.cvnn.eval_bundle import _clone_loader_for_eval_ids, _collect_eval_meta

    _, loader = make_dataloaders("cpu", 2, 0, datadir=raw_catalogue, target_kind="param5")
    ids = list(loader.dataset.event_ids)
    subset = _clone_loader_for_eval_ids(loader, ids[::-1], pin_memory=False)
    meta = _collect_eval_meta(subset, max_eval_batches=1, include_eval_ids=True)
    assert meta["eval_ids"] == ids[::-1]
    with pytest.raises(ValueError):
        _clone_loader_for_eval_ids(loader, ids[::-1], eval_indices=[0, 1], pin_memory=False)
    with pytest.raises(ValueError):
        _clone_loader_for_eval_ids(loader, ["unknown"], pin_memory=False)


def test_frozen_es_hybrid_subtraction_and_signal_recovery(raw_catalogue, tmp_path):
    import json
    import numpy as np
    from scripts import eval_static

    cfg = ESConfig(device="cpu", model_name="phase_hybrid", seed=13, phi_head="sincos",
                   target_kind="param5", use_physics_residual=True, run_name="hybrid")
    train, val = make_dataloaders("cpu", 4, 0, seed=13, datadir=raw_catalogue, target_kind="param5")
    model = build_model(cfg, torch.device("cpu"))
    trainer = EggrollESTrainer(model, train, val, cfg, tmp_path)
    path, output = tmp_path / "model.pt", tmp_path / "out.json"
    trainer._save_ckpt_to(path, 0, 0.0)
    ids = val.dataset.event_ids
    injections = tmp_path / "signals.npz"
    np.savez(injections, event_ids=ids, strain_fd=np.full((len(ids), 513), 1+1j))
    eval_static.main(["--datadir", str(raw_catalogue), "--ckpt", str(path), "--output", str(output),
                      "--injections", str(injections)])
    result = json.loads(output.read_text())
    assert result["medians"]["unchanged"]["all"]["signal_gain"] == pytest.approx(1., abs=1e-5)
    for name in ("analytic", "phase_hybrid"):
        assert result["medians"][name]["all"]["n"] == len(ids)
        assert result["medians"][name]["all"]["energy_ratio"] <= 1.00001
    assert {r["event"] for r in result["events"]} == set(ids)


def test_analytic_fit_recovers_noiseless_glitch_both_delay_signs():
    from scripts.eval_static import fit_bank
    from antiglitch.physics.antiglitch_fd import torch_fglitch_from_sample

    freqs = torch.fft.rfftfreq(1024, 1 / 8192)
    inv = torch.rand(2, 513)
    signal = torch_fglitch_from_sample(
        torch.tensor([5., 3.]), torch.tensor([.5, -2.]), torch.tensor([10., 600.]),
        torch.tensor([.25, 8.]), torch.tensor([-37, 80]) / 8192, freqs, inv,
    )
    estimate = fit_bank(signal, freqs, inv)
    torch.testing.assert_close(estimate[:, 1:-1], signal[:, 1:-1], rtol=1e-4, atol=1e-4)
