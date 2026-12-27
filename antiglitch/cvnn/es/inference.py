"""Build models, validate checkpoints and reconstruct whitened single-event spectra."""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ESConfig, PHASE_MODELS
from .losses import (
    learned_basis_waveform,
    decode_param5_pred,
    split_param5_uncertainty_prediction,
    split_param5_with_basis,
    synth_param5_from_decoded,
)
from .noise import flatten_model_parameters, unflatten_model_parameters
from .sgd_trainer import AdamWSGDTrainer, dataset_preprocessing
from antiglitch.cvnn.es_cvnn_models import (
    PhaseBenchmarkCNN,
    GlitchNetMSRes,
    GlitchNetMSResSmall,
    GlitchParamUNet,
    GlitchParamEncoder,
    GlitchParamTransformer,
    GlitchParamEncoderLoRA,
)


def build_model(cfg: ESConfig, device: torch.device) -> torch.nn.Module:
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
    if cfg.model_name in PHASE_MODELS:
        if cfg.outtype != "complex" or cfg.phi_head != "sincos" or cfg.target_kind != "param5":
            raise ValueError("Phase models require complex inputs, param5 and a sincos head")
        if (
            cfg.predict_uncertainty
            or cfg.two_component
            or cfg.basis_mode != "off"
            or cfg.align_mode != "none"
            or cfg.phase_align_mode != "none"
        ):
            raise ValueError("Phase controls use a single component without uncertainty or alignment")
        return PhaseBenchmarkCNN(cfg.model_name).to(device)
    models = {
        "msres": GlitchNetMSRes,
        "msres_small": GlitchNetMSResSmall,
        "param_unet": GlitchParamUNet,
        "param_encoder": GlitchParamEncoder,
        "param_encoder_lora": GlitchParamEncoderLoRA,
        "param_transformer": GlitchParamTransformer,
    }
    if cfg.model_name not in models:
        raise ValueError(f"Unknown model_name: {cfg.model_name}")
    model = models[cfg.model_name]
    if cfg.model_name.startswith("param_"):
        cfg.target_kind = "param5"
    options = vars(cfg).copy()
    if model is GlitchParamTransformer:
        cfg.detector_conditioning = True
        options.update(
            {
                key.removeprefix("transformer_"): value
                for key, value in vars(cfg).items()
                if key.startswith("transformer_")
            }
        )
        options.update(
            num_heads=cfg.transformer_heads,
            num_layers=cfg.transformer_layers,
            num_detectors=cfg.detector_num_embeddings,
            psd_stats_dim=cfg.detector_psd_stats_dim,
            log_freq_num_buckets=cfg.transformer_log_freq_buckets,
        )
    else:
        options["act_kwargs"] = {"bias": cfg.activation_bias}
        if cfg.activation == "phase_gate":
            options["act_kwargs"]["slope"] = cfg.activation_slope
    accepted = inspect.signature(model).parameters
    return model(**{key: options[key] for key in accepted if key in options}).to(device)


def restore_es_buffers(model, buffers):
    """Restore persistent buffers without overwriting the chosen ES weights via a wFM alias."""
    parameters = dict(model.named_parameters(remove_duplicate=False))
    model.load_state_dict({**buffers, **parameters}, strict=True)


def load_predict_trainer(
    checkpoint: dict,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    outdir: Path,
    *,
    device: torch.device = torch.device("cpu"),
    mode: str = "theta_best",
) -> AdamWSGDTrainer:
    """Restore strict SGD or ES weights using the same label-free inference path."""
    cfg = ESConfig(**checkpoint["config"])
    cfg.device = str(device)
    if "gt" in (cfg.align_mode, cfg.phase_align_mode) or (
        cfg.two_component and cfg.comp2_gating == "oracle"
    ):
        raise ValueError("Ground-truth alignment and oracle gating are diagnostic only")
    prep = checkpoint.get("preprocessing") or {}
    if not prep.get("manifest_hash") or any(
        dataset_preprocessing(loader.dataset) != prep for loader in (train_loader, eval_loader)
    ):
        raise ValueError("Checkpoint manifest, frequency grid or scalers differ from data")
    model = build_model(cfg, device)
    trainer = AdamWSGDTrainer(model, train_loader, eval_loader, cfg, device=device, log_path=outdir)
    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    else:
        if mode not in ("theta_best", "theta_current"):
            raise ValueError("Invalid ES checkpoint mode")
        theta = checkpoint["theta_best" if mode == "theta_best" else "theta"]
        flat, meta = flatten_model_parameters(model)
        keys = ("shape", "numel", "is_complex", "dtype")
        saved = checkpoint["meta"]
        if (
            flat.shape != theta.shape
            or len(meta) != len(saved)
            or any(
                getattr(actual, k) != expected[k] for actual, expected in zip(meta, saved) for k in keys
            )
        ):
            raise ValueError("ES parameter layout differs from model")
        unflatten_model_parameters(model, theta, meta)
        if "buffers" in checkpoint:
            restore_es_buffers(model, checkpoint["buffers"])
    model.eval()
    return trainer


def point_head(pred, cfg):
    if not getattr(cfg, "predict_uncertainty", False):
        return pred
    mean, _, tail = split_param5_uncertainty_prediction(
        pred, phi_head=cfg.phi_head, two_component=cfg.two_component, predict_uncertainty=True
    )
    return mean if tail is None else torch.cat((mean, tail), dim=-1)


@dataclass
class Reconstruction:
    primary: torch.Tensor
    secondary: torch.Tensor
    basis: torch.Tensor
    params: torch.Tensor
    raw_params: torch.Tensor
    secondary_params: torch.Tensor | None
    clip_count: float

    @property
    def total(self):
        return self.primary + self.secondary + self.basis


def reconstruct(pred, cfg, scalers, freqs, ctx, *, labels=None, debug=False) -> Reconstruction:
    """Decode point estimates in the original frame. Templates and basis are whitened."""
    params, _, coeffs = split_param5_with_basis(
        pred,
        phi_head=cfg.phi_head,
        two_component=cfg.two_component,
        basis_mode=cfg.basis_mode,
        basis_size=cfg.basis_size,
    )
    y1, y2, raw, _ = decode_param5_pred(
        params,
        scalers,
        phi_head=cfg.phi_head,
        two_component=cfg.two_component,
        comp2_mode=cfg.comp2_mode,
        return_unclamped=True,
    )
    inv = ctx["invasd"]
    clips = 0.0

    def synth(y, mode):
        nonlocal clips
        result = synth_param5_from_decoded(y, freqs, template_mode=mode, invasd=inv, return_debug=debug)
        if debug:
            result, stats = result
            clips += stats["env_exp_clip_count"]
        return result

    h1 = synth(y1, "lognormal")
    h2 = torch.zeros_like(h1) if y2 is None else synth(y2, cfg.comp2_mode)
    if y2 is not None and cfg.comp2_gating == "oracle":
        if labels is None:
            raise ValueError("Oracle gating requires class labels")
        h2 = h2 * (labels == 1).view(-1, 1)
    residual_basis = torch.zeros_like(h1)
    if coeffs is not None:
        residual_basis = learned_basis_waveform(coeffs, ctx, freq_len=len(freqs))
    for spectrum in (h1, h2, residual_basis):
        spectrum[..., [0, -1]] = 0
    return Reconstruction(h1, h2, residual_basis, y1, raw, y2, clips)


@torch.no_grad()
def predict_waveform(trainer: AdamWSGDTrainer, xb: torch.Tensor, ctx: dict):
    """Predict in the original frame from scaled strain and measured detector data alone."""
    cfg = trainer.cfg
    if "gt" in (cfg.align_mode, cfg.phase_align_mode) or cfg.comp2_gating == "oracle":
        raise ValueError("Label-free inference requires configuration without oracle inputs")
    trainer.model.eval()
    trainer._batch_detector_ctx = {k: v.to(trainer.device) for k, v in ctx.items()}
    raw, _ = trainer._model_forward(xb.to(trainer.device), training=False, step=0)
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Non-finite prediction")
    pred = point_head(raw.float(), cfg)
    context = dict(trainer._batch_detector_ctx)
    if cfg.basis_mode == "learned":
        context.update(
            basis_norm=cfg.basis_norm, basis_re=trainer.model.basis_re, basis_im=trainer.model.basis_im
        )
    result = reconstruct(pred, cfg, trainer._target_scalers, trainer._freqs_hz, context)
    return result.total, result.params
