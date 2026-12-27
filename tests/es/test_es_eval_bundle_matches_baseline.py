from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from scripts.eggroll_es_cvnn import build_model
from scripts.evaluate_baseline import _evaluate_train_and_test


def _assert_close_metric(a: dict, b: dict, key: str) -> None:
    va = float(a.get(key, float("nan")))
    vb = float(b.get(key, float("nan")))
    if math.isnan(va) and math.isnan(vb):
        return
    assert math.isfinite(va), f"{key} expected finite, got {va}"
    assert math.isfinite(vb), f"{key} actual finite, got {vb}"
    assert va == pytest.approx(vb, rel=1e-6, abs=1e-6), key


def test_es_eval_bundle_matches_baseline(tmp_path: Path, raw_catalogue):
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
        eval_max_eval_batches=3,
        log_backend="none",
        run_name="eval_bundle_match_test",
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
    )
    trainer = EggrollESTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        Path(tmp_path),
    )
    trainer.model.eval()
    try:
        torch.manual_seed(321)
        np.random.seed(321)
        random.seed(321)
        expected_train, expected_test = _evaluate_train_and_test(
            trainer,
            max_eval_batches=int(cfg.eval_max_eval_batches),
        )
        torch.manual_seed(321)
        np.random.seed(321)
        random.seed(321)
        actual_train, actual_test = trainer._evaluate_bundle_metrics()
    finally:
        trainer.logger.finish()

    keys = [
        "residual_energy_psd",
        "residual_energy_psd_k0",
        "residual_energy_psd_k1",
        "residual_energy_psd_k2",
        "residual_energy_psd_k3",
    ]
    for key in keys:
        _assert_close_metric(expected_test, actual_test, key)
    # A short evaluation need not contain every class. Never impute absent class scores.
    for key in keys:
        observed = "_k" not in key or actual_train[f"n_{key[-2:]}"] > 0
        value = float(actual_train[key])
        assert math.isfinite(value) if observed else math.isnan(value)
