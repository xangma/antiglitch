from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.sgd_trainer import AdamWSGDTrainer
from antiglitch.cvnn.es.losses import target_in_param_head_space
from antiglitch.cvnn.loggers import RunLogger
from scripts import analyze_label_quality, calibrate_uncertainty
from scripts.calibrate_uncertainty import (
    central_interval_quantile,
    fit_temperatures,
    summarize_metrics,
)
from scripts.eggroll_es_cvnn import build_model


class _TinyComplexDataset(Dataset):
    def __init__(self, n: int = 32, n_freq: int = 96) -> None:
        g = torch.Generator().manual_seed(7)
        self.n_freq = int(n_freq)
        xr = torch.randn(n, n_freq, generator=g)
        xi = torch.randn(n, n_freq, generator=g)
        self.x = torch.complex(xr, xi).to(torch.complex64)
        m_re = self.x.real.mean(dim=-1)
        m_im = self.x.imag.mean(dim=-1)
        self.y = torch.stack(
            (
                m_re,
                torch.atan2(m_im, m_re + 1e-6),
                self.x.real[:, : n_freq // 2].mean(dim=-1),
                self.x.imag[:, : n_freq // 2].mean(dim=-1),
                self.x.real[:, n_freq // 2 :].mean(dim=-1),
            ),
            dim=-1,
        ).float()

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]

    def get_freqs(self):
        return np.linspace(20.0, 1024.0, self.n_freq, dtype=np.float32)


def test_sgd_trainer_tiny_step_updates_params_and_finite_loss(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        train_batch_size=8,
        sgd_epochs=2,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=3,
        sgd_max_val_batches=2,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=32, n_freq=96)
    val_ds = _TinyComplexDataset(n=16, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )

    p0 = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    init_val = trainer.evaluate(val_loader, max_batches=2)
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=2)
    p1 = torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    assert np.isfinite(init_val["loss"])
    assert np.isfinite(final_val["loss"])
    assert np.isfinite(summary.best_val_loss)
    assert summary.best_epoch >= 0
    assert torch.sum(torch.abs(p1 - p0)).item() > 0.0
    payload = torch.load(cfg.ckpt_path, weights_only=True)
    assert payload["preprocessing"]["freqs"] == train_ds.get_freqs().tolist()
    assert (
        final_val["loss"] <= init_val["loss"]
        or float(summary.best_val_loss) <= float(init_val["loss"])
    )


def test_sgd_trainer_tiny_step_uncertainty_mode(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        predict_uncertainty=True,
        nll_distribution="gaussian",
        uncertainty_log_std_min=-7.0,
        uncertainty_log_std_max=2.0,
        train_batch_size=8,
        sgd_epochs=2,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=3,
        sgd_max_val_batches=2,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=32, n_freq=96)
    val_ds = _TinyComplexDataset(n=16, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    init_val = trainer.evaluate(val_loader, max_batches=2)
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=2)
    assert np.isfinite(init_val["loss"])
    assert np.isfinite(final_val["loss"])
    assert np.isfinite(summary.best_val_loss)
    assert "coverage_1sigma_macro" in final_val
    assert "coverage_2sigma_macro" in final_val
    assert "coverage_1sigma_phi_sin" not in final_val
    assert "coverage_1sigma_phi_cos" not in final_val
    assert np.isfinite(final_val["coverage_1sigma_macro"])
    assert np.isfinite(final_val["coverage_2sigma_macro"])


def test_sgd_trainer_tiny_step_with_freq_features(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        use_freq_features=True,
        freq_features="log_f,f_norm,f_m53",
        freq_feature_norm="band_mean",
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=2,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_log_freq_rel_pos_bias(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        transformer_use_rel_pos_bias=True,
        transformer_rel_pos_scheme="log_freq",
        transformer_log_freq_buckets=32,
        transformer_log_freq_max_ratio=8.0,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=2,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_gt_alignment(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        align_mode="gt",
        align_ref_t0=0.0,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=2,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_pred_alignment(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        align_mode="pred",
        align_ref_t0=0.0,
        align_warmup_steps=0,
        align_pred_every_n_steps=1,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_gt_phase_alignment(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        phase_align_mode="gt",
        phase_align_ref_phi=0.0,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_pred_phase_alignment(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        phase_align_mode="pred",
        phase_align_ref_phi=0.0,
        phase_align_warmup_steps=0,
        phase_align_pred_every_n_steps=1,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_sgd_trainer_tiny_step_with_zero_mean_phase_alignment(tmp_path):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        phase_align_mode="zero_mean",
        phase_align_ref_phi=0.0,
        phase_align_band_fmin=30.0,
        phase_align_band_fmax=600.0,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


@pytest.mark.parametrize("detector_fusion", ["concat", "latent_xattn"])
def test_sgd_trainer_tiny_step_with_detector_fusion(tmp_path, detector_fusion):
    torch.manual_seed(0)
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        param_loss_type="huber",
        detector_fusion=str(detector_fusion),
        num_latents=4,
        train_batch_size=8,
        sgd_epochs=1,
        sgd_lr=2e-3,
        sgd_weight_decay=0.0,
        sgd_grad_clip=1.0,
        sgd_warmup_steps=2,
        sgd_max_train_batches=2,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        lambda_overlap=0.0,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    train_ds = _TinyComplexDataset(n=16, n_freq=96)
    val_ds = _TinyComplexDataset(n=8, n_freq=96)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=torch.device("cpu"),
        log_path=tmp_path,
        logger=RunLogger(backend="none"),
    )
    summary = trainer.train()
    final_val = trainer.evaluate(val_loader, max_batches=1)
    assert np.isfinite(summary.best_val_loss)
    assert np.isfinite(final_val["loss"])


def test_uncertainty_coverage_metrics_perfect_prediction(tmp_path):
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        predict_uncertainty=True,
        nll_distribution="gaussian",
        uncertainty_log_std_min=-7.0,
        uncertainty_log_std_max=2.0,
        train_batch_size=4,
        sgd_epochs=1,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    ds = _TinyComplexDataset(n=8, n_freq=64)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    trainer = AdamWSGDTrainer(
        model,
        loader,
        loader,
        cfg,
        device=torch.device("cpu"),
        log_path=Path(tmp_path),
        logger=RunLogger(backend="none"),
    )
    target = ds.y[:4]
    target_head = target_in_param_head_space(target, phi_head="sincos")
    log_std = torch.full_like(target_head, -2.0)
    pred = torch.cat((target_head, log_std), dim=-1)
    metrics = trainer._summarize_uncertainty_metrics(pred, target)
    assert metrics["coverage_1sigma_macro"] == pytest.approx(1.0)
    assert metrics["coverage_2sigma_macro"] == pytest.approx(1.0)
    assert "coverage_1sigma_phi_sin" not in metrics
    assert "coverage_1sigma_phi_cos" not in metrics


def test_uncertainty_sigma_abs_err_corr_positive(tmp_path):
    cfg = ESConfig(
        ckpt_path=str(tmp_path / "sgd_best.pt"),
        train_mode="sgd",
        model_name="param_transformer",
        target_kind="param5",
        objective="param",
        phi_head="sincos",
        predict_uncertainty=True,
        nll_distribution="gaussian",
        uncertainty_log_std_min=-7.0,
        uncertainty_log_std_max=2.0,
        uncertainty_include_phase=False,
        train_batch_size=4,
        sgd_epochs=1,
        sgd_max_train_batches=1,
        sgd_max_val_batches=1,
        detector_conditioning=False,
        use_physics_residual=False,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    ds = _TinyComplexDataset(n=8, n_freq=64)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    trainer = AdamWSGDTrainer(
        model,
        loader,
        loader,
        cfg,
        device=torch.device("cpu"),
        log_path=Path(tmp_path),
        logger=RunLogger(backend="none"),
    )

    target = ds.y[:4]
    target_head = target_in_param_head_space(target, phi_head="sincos")
    pred_mean = target_head.clone()
    scalar_idx = [0, 3, 4, 5]
    for i, idx in enumerate(scalar_idx):
        pred_mean[:, idx] += torch.tensor([0.0, 0.1, 0.2, 0.3]) * float(i + 1)
    pred_logstd = torch.full_like(target_head, -2.0)
    # sigma increases with error magnitude for scalar channels
    pred_logstd[:, scalar_idx] = torch.log(
        torch.tensor(
            [
                [0.05, 0.06, 0.07, 0.08],
                [0.10, 0.11, 0.12, 0.13],
                [0.20, 0.21, 0.22, 0.23],
                [0.35, 0.36, 0.37, 0.38],
            ],
            dtype=pred_logstd.dtype,
        )
    )
    pred = torch.cat((pred_mean, pred_logstd), dim=-1)
    metrics = trainer._summarize_uncertainty_metrics(pred, target)
    assert metrics["sigma_abs_err_corr_macro"] > 0.5


def test_uncertainty_temperature_calibration_toy_gaussian():
    target = np.zeros((4, 4), dtype=np.float64)
    mu = np.array([[0.1, 0.2, 0.4, 0.8], [0.2, 0.4, 0.8, 1.6], [0.3, 0.6, 1.2, 2.4], [0.4, 0.8, 1.6, 3.2]], dtype=np.float64)
    sigma = np.full_like(mu, 0.1)
    before = summarize_metrics(target, mu, sigma, dist="gaussian", dof=4.0)
    temp_g = fit_temperatures(target, mu, sigma, dist="gaussian", dof=4.0, mode="global")
    temp_p = fit_temperatures(target, mu, sigma, dist="gaussian", dof=4.0, mode="per_param")
    after_g = summarize_metrics(target, mu, sigma * temp_g.reshape(1, -1), dist="gaussian", dof=4.0)
    after_p = summarize_metrics(target, mu, sigma * temp_p.reshape(1, -1), dist="gaussian", dof=4.0)
    assert np.allclose(temp_g, np.repeat(temp_g[0], 4))
    assert np.allclose(sigma * temp_g.reshape(1, -1), sigma * temp_g[0])
    assert after_g["nll_macro"] <= before["nll_macro"] + 1e-9
    assert after_p["nll_macro"] <= after_g["nll_macro"] + 1e-9
    assert len(np.unique(np.round(temp_p, 6))) > 1


def test_student_t_central_interval_quantiles_nu4():
    assert central_interval_quantile("student_t", 4.0, 0.68) == pytest.approx(1.1343966379740469)
    assert central_interval_quantile("student_t", 4.0, 0.90) == pytest.approx(2.131846786326649)
    assert central_interval_quantile("student_t", 4.0, 0.95) == pytest.approx(2.7764451051977987)


def test_student_t_nominal_coverage_metrics_are_reported():
    target = np.zeros((4, 4), dtype=np.float64)
    mu = np.array([[0.5, 0.5, 0.5, 0.5], [1.05, 1.05, 1.05, 1.05], [2.0, 2.0, 2.0, 2.0], [2.5, 2.5, 2.5, 2.5]], dtype=np.float64)
    sigma = np.ones_like(mu)
    metrics = summarize_metrics(target, mu, sigma, dist="student_t", dof=4.0)
    assert metrics["scale_1x_coverage_macro"] == pytest.approx(0.25)
    assert metrics["coverage_68_macro"] == pytest.approx(0.50)
    assert metrics["coverage_90_macro"] == pytest.approx(0.75)
    assert metrics["coverage_95_macro"] == pytest.approx(1.0)
    assert metrics["scale_1x_coverage_log_amp"] == pytest.approx(0.25)
    assert metrics["coverage_68_log_amp"] == pytest.approx(0.50)
    assert metrics["coverage_90_log_amp"] == pytest.approx(0.75)
    assert metrics["coverage_95_log_amp"] == pytest.approx(1.0)


def test_alignment_centers_native_spectrum_and_restores_seconds_and_phase(tmp_path):
    cfg = ESConfig(model_name="param_transformer", target_kind="param5", phi_head="sincos",
                   align_mode="pred", phase_align_mode="pred", transformer_d_model=16,
                   transformer_heads=2, transformer_layers=1)
    ds = _TinyComplexDataset(n=2, n_freq=513)
    ds.get_freqs = lambda: np.arange(513) * 8.
    ds.get_target_scalers = lambda: [(0., 1.)] * 4 + [(0.0002, 0.002)]
    loader = DataLoader(ds, batch_size=2)
    model = build_model(cfg, torch.device("cpu"))
    trainer = AdamWSGDTrainer(model, loader, loader, cfg, device=torch.device("cpu"), log_path=tmp_path)
    freq = torch.tensor(ds.get_freqs(), dtype=torch.float32)
    t = torch.tensor([0.001, -0.002])
    phi = torch.tensor([-2.5, 1.2])
    x = torch.exp(1j * (phi[:, None] - 2 * torch.pi * t[:, None] * freq))
    target = torch.zeros(2, 5)
    target[:, 4] = (t - 0.0002) / 0.002
    target[:, 1] = phi
    pred = target_in_param_head_space(target, "sincos")
    dt = trainer._build_align_dt(None, pred, training=False, step=0)
    dp = trainer._build_align_dphi(x, None, pred, training=False, step=0)
    shifted = model._apply_fd_time_alignment(x[:, None], align_dt=dt, align_freqs_hz=freq)
    centered = model._apply_fd_phase_alignment(shifted, align_dphi=dp)
    torch.testing.assert_close(centered, torch.ones_like(centered), atol=1e-5, rtol=0)
    anchor = torch.zeros_like(pred)
    anchor[:, 2], anchor[:, 5] = 1., -0.1
    torch.testing.assert_close(trainer._restore_frame(anchor, dt, dp), pred)


def test_sgd_evaluation_uses_global_errors(tmp_path):
    ds = _TinyComplexDataset(n=5)
    ds.y.zero_()
    ds.y[-1, 4] = 10.
    loader = DataLoader(ds, batch_size=4)
    cfg = ESConfig(model_name="param_transformer", target_kind="param5", phi_head="angle")
    model = build_model(cfg, torch.device("cpu"))
    trainer = AdamWSGDTrainer(model, loader, loader, cfg, device=torch.device("cpu"), log_path=tmp_path)
    trainer._model_forward = lambda x, y, **kwargs: (torch.zeros_like(y), x)
    metrics = trainer.evaluate(loader)
    assert metrics["t0_abs_p90"] == pytest.approx(6.)
    assert metrics["param_mae_t0"] == pytest.approx(2.)
    assert metrics["param_mae_log_amp"] == metrics["phi_circ_mae_rad"] == 0.


@pytest.mark.parametrize("metrics", [None, {}, {"loss": float("nan")}])
def test_sgd_accepts_zero_loss_and_rejects_invalid_validation(tmp_path, metrics):
    cfg = ESConfig(target_kind="param5", phi_head="angle", objective="param", sgd_epochs=1,
                   ckpt_path=str(tmp_path / "best.pt"))
    x = torch.zeros(2, 5)
    loader = DataLoader(torch.utils.data.TensorDataset(x, x), batch_size=2)
    model = torch.nn.Linear(5, 5, bias=False)
    trainer = AdamWSGDTrainer(model, loader, loader, cfg, device=torch.device("cpu"), log_path=tmp_path)
    if metrics is None:
        assert trainer.train().best_val_loss == 0.
        assert torch.count_nonzero(model.weight.grad) == 0
        assert Path(cfg.ckpt_path).exists()
    else:
        trainer.evaluate = lambda *args, **kwargs: metrics
        with pytest.raises(ValueError, match="validation loss"):
            trainer.train()
        assert not Path(cfg.ckpt_path).exists()


def test_strict_label_and_calibration_inference(tmp_path, raw_catalogue, monkeypatch):
    cfg = ESConfig(train_mode="sgd", model_name="param_transformer", target_kind="param5",
                   phi_head="sincos", predict_uncertainty=True, objective="param", device="cpu",
                   transformer_layers=1, transformer_heads=2, transformer_d_model=16, seed=32)
    train, val = make_dataloaders(torch.device("cpu"), 8, 0, datadir=raw_catalogue,
                                  target_kind="param5", seed=32, return_detector_ctx=True)
    model = build_model(cfg, torch.device("cpu"))
    trainer = AdamWSGDTrainer(model, train, val, cfg, device=torch.device("cpu"), log_path=tmp_path)
    payload = dict(config=asdict(cfg), model_state=model.state_dict(), preprocessing=trainer._preprocessing())
    run = tmp_path / "run"
    dest = run / "checkpoint" / "sgd_best.pt"
    dest.parent.mkdir(parents=True)
    torch.save(payload, dest)
    out = tmp_path / "reports"
    analyze_label_quality.main(["--datadir", str(raw_catalogue), "--outdir", str(out),
                                "--compare_pred_ckpt", str(dest), "--n_max", "1"])
    comparison = json.loads((out / "summary.json").read_text())["compare_pred"]
    assert comparison["strict_loaded"]
    assert "overall_ratio_pred" in comparison and "label_vs_pred_rmse" in comparison
    seen = []
    def loaders(**kwargs):
        seen.append(kwargs["eval_split"])
        return make_dataloaders(**kwargs, datadir=raw_catalogue)
    monkeypatch.setattr(calibrate_uncertainty, "make_dataloaders", loaders)
    calibrate_uncertainty.main(["--run_dir", str(run), "--outdir", str(out)])
    assert seen == ["calibration", "test"]
    payload["preprocessing"]["manifest_hash"] = "different"
    with pytest.raises(ValueError, match="manifest"):
        analyze_label_quality.load_predict_trainer(payload, train, val, tmp_path)
