from __future__ import annotations

import inspect
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from antiglitch.cvnn.catalogue import unscale_targets_tensor
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.losses import (
    compute_loss,
    param5_layout,
    param5_output_dim,
    param5_phase_delta,
    param5_to_angle_space,
    param5_uncertainty_channels,
    split_param5_uncertainty_prediction,
    target_in_param_head_space,
    uncertainty_nll_terms,
)
from antiglitch.cvnn.loggers import RunLogger


@dataclass
class SGDTrainSummary:
    best_epoch: int
    best_val_loss: float
    history: list[dict[str, float]]
    best_metrics: dict[str, float]


def dataset_preprocessing(ds) -> dict[str, Any]:
    """Plain metadata shared by ES, AdamW, and strict inference."""
    features = ds.get_feature_scalers() if (
        hasattr(ds, "get_feature_scalers") and getattr(ds, "out", "complex") == "complex"
    ) else {}
    return {
        "manifest_hash": getattr(ds, "manifest_hash", None),
        "freqs": np.asarray(ds.get_freqs()).tolist() if hasattr(ds, "get_freqs") else None,
        "target_scalers": (
            np.asarray(ds.get_target_scalers()).tolist() if hasattr(ds, "get_target_scalers") else None
        ),
        "feature_scalers": {
            name: [np.asarray(value).tolist() for value in pair] for name, pair in features.items()
        },
    }


def _warmup_cosine_lr_lambda(
    step: int, *, total_steps: int, warmup_steps: int
) -> float:
    total = int(max(1, total_steps))
    warm = int(max(0, warmup_steps))
    if warm > 0 and step < warm:
        return float(step + 1) / float(warm)
    if total <= warm:
        return 1.0
    t = float(step - warm) / float(max(1, total - warm))
    t = min(1.0, max(0.0, t))
    return 0.5 * (1.0 + math.cos(math.pi * t))


class AdamWSGDTrainer:
    """
    Minimal AdamW trainer for PE-oriented backprop runs.
    Reuses dataset, model forward contract, and compute_loss objective plumbing.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: ESConfig,
        *,
        device: torch.device,
        log_path: Path,
        logger: RunLogger | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = config
        self.device = torch.device(device)
        self.log_path = Path(log_path)
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.logger = logger if logger is not None else RunLogger(backend="none")

        self.model.to(self.device)

        fwd_params = set(inspect.signature(self.model.forward).parameters.keys())
        self._accepts_freq_feat = "freq_feat" in fwd_params
        self._accepts_detector_ctx = "detector_ctx" in fwd_params
        self._accepts_align_dt = "align_dt" in fwd_params
        self._accepts_align_dphi = "align_dphi" in fwd_params
        self._accepts_align_freqs_hz = "align_freqs_hz" in fwd_params

        self._freq_feat: torch.Tensor | None = None
        self._freqs_hz: torch.Tensor | None = None
        self._batch_detector_ctx: dict[str, torch.Tensor] | None = None
        self._target_scalers: list[tuple[float, float]] | None = None
        self._t0_idx = int(param5_layout("angle")["t0"])
        self._phi_idx = int(param5_layout("angle")["phi_angle"])
        self._align_mode = str(getattr(self.cfg, "align_mode", "none")).lower()
        if self._align_mode not in {"none", "gt", "pred"}:
            self._align_mode = "none"
        self._align_ref_t0 = float(getattr(self.cfg, "align_ref_t0", 0.0))
        self._align_warmup_steps = int(max(0, getattr(self.cfg, "align_warmup_steps", 0)))
        self._align_pred_every_n_steps = int(
            max(1, getattr(self.cfg, "align_pred_every_n_steps", 1))
        )
        self._phase_align_mode = str(
            getattr(self.cfg, "phase_align_mode", "none")
        ).lower()
        if self._phase_align_mode not in {"none", "gt", "pred", "zero_mean"}:
            self._phase_align_mode = "none"
        self._phase_align_ref_phi = float(
            getattr(self.cfg, "phase_align_ref_phi", 0.0)
        )
        self._phase_align_warmup_steps = int(
            max(0, getattr(self.cfg, "phase_align_warmup_steps", 0))
        )
        self._phase_align_pred_every_n_steps = int(
            max(1, getattr(self.cfg, "phase_align_pred_every_n_steps", 1))
        )
        self._phase_align_band_fmin = getattr(self.cfg, "phase_align_band_fmin", None)
        self._phase_align_band_fmax = getattr(self.cfg, "phase_align_band_fmax", None)
        if self._phase_align_band_fmin is not None:
            self._phase_align_band_fmin = float(self._phase_align_band_fmin)
        if self._phase_align_band_fmax is not None:
            self._phase_align_band_fmax = float(self._phase_align_band_fmax)
        self._phase_band_mask_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._global_step = 0
        self._physics_ctx = self._build_physics_ctx()
        if hasattr(self.model, "configure_dataset"):
            self.model.configure_dataset(self.train_loader.dataset)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg.sgd_lr),
            betas=(float(self.cfg.adam_beta1), float(self.cfg.adam_beta2)),
            eps=float(self.cfg.adam_eps),
            weight_decay=float(self.cfg.sgd_weight_decay),
        )
        self._use_amp = bool(self.cfg.sgd_amp and self.device.type == "cuda")
        try:
            self._scaler = torch.amp.GradScaler(
                "cuda", enabled=self._use_amp
            )
        except Exception:
            self._scaler = torch.cuda.amp.GradScaler(enabled=self._use_amp)

        max_train_batches = int(max(0, self.cfg.sgd_max_train_batches))
        steps_per_epoch = len(self.train_loader)
        if max_train_batches > 0:
            steps_per_epoch = min(steps_per_epoch, max_train_batches)
        total_steps = max(1, int(self.cfg.sgd_epochs) * int(steps_per_epoch))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: _warmup_cosine_lr_lambda(
                int(s),
                total_steps=total_steps,
                warmup_steps=int(self.cfg.sgd_warmup_steps),
            ),
        )

    def _build_physics_ctx(self) -> dict[str, Any] | None:
        ds = getattr(self.train_loader, "dataset", None)
        if ds is None:
            return None
        if hasattr(ds, "get_freqs"):
            self._freqs_hz = torch.as_tensor(
                ds.get_freqs(), dtype=torch.float32, device=self.device
            )
        need_hz_grid = self.cfg.use_freq_features or (
            self.cfg.model_name == "param_transformer"
            and self.cfg.transformer_rel_pos_scheme == "log_freq"
        )
        if need_hz_grid and self._freqs_hz is not None:
            self._freq_feat = self._freqs_hz
        elif self._accepts_freq_feat and hasattr(ds, "get_freq_features"):
            self._freq_feat = torch.as_tensor(ds.get_freq_features("log"), device=self.device)

        physics_ctx: dict[str, Any] = {
            "lambda_param": float(getattr(self.cfg, "lambda_param", 1.0)),
            "lambda_resid": float(getattr(self.cfg, "lambda_resid", 1.0)),
            "lambda_overlap": float(getattr(self.cfg, "lambda_overlap", 0.0)),
            "lambda_nuisance_phase": float(
                getattr(self.cfg, "lambda_nuisance_phase", 0.0)
            ),
            "lambda_nuisance_t0": float(getattr(self.cfg, "lambda_nuisance_t0", 0.0)),
            "target_kind": str(getattr(self.cfg, "target_kind", "param5")),
            "residual_weighting": str(getattr(self.cfg, "residual_weighting", "none")),
            "comp2_mode": str(getattr(self.cfg, "comp2_mode", "lognormal")),
            "use_physics_residual": bool(getattr(self.cfg, "use_physics_residual", False)),
            "match_energy": False,
            "strict_finite": True,
            "resid_relative": True,
            "overlap_as_aux": True,
            "amp_from_latent": False,
            "resid_decode_unclamped": False,
        }

        if self._freqs_hz is not None:
            physics_ctx["freqs"] = self._freqs_hz
        if hasattr(ds, "get_target_scalers"):
            self._target_scalers = ds.get_target_scalers()
            physics_ctx["target_scalers"] = self._target_scalers
        if hasattr(ds, "get_feature_scalers") and getattr(ds, "out", "complex") == "complex":
            physics_ctx["feature_scalers"] = ds.get_feature_scalers()
        if self.cfg.basis_mode == "learned":
            physics_ctx.update(
                basis_re=self.model.basis_re,
                basis_im=self.model.basis_im,
                basis_norm=self.cfg.basis_norm,
                lambda_basis_l1=self.cfg.lambda_basis_l1,
                lambda_basis_energy=self.cfg.lambda_basis_energy,
            )
        if self.cfg.use_physics_residual or self.cfg.lambda_overlap > 0:
            if self._freqs_hz is None or self._target_scalers is None:
                raise ValueError("Physics losses require the frequency grid and target scalers")
            if self.cfg.use_physics_residual and "feature_scalers" not in physics_ctx:
                raise ValueError("Residual loss requires complex feature scalers")
        return physics_ctx

    def _preprocessing(self) -> dict[str, Any]:
        return dataset_preprocessing(getattr(self.train_loader, "dataset", None))

    def _alignment_common_enabled(self) -> bool:
        if str(getattr(self.cfg, "target_kind", "")).lower() != "param5":
            return False
        if str(getattr(self.cfg, "model_name", "")).lower() != "param_transformer":
            return False
        if bool(getattr(self.cfg, "transformer_use_tf_mode", False)):
            return False
        return True

    def _time_align_is_enabled(self) -> bool:
        if self._align_mode == "none":
            return False
        if not self._alignment_common_enabled():
            return False
        if not self._accepts_align_dt:
            return False
        if self._freqs_hz is None:
            return False
        return True

    def _phase_align_is_enabled(self) -> bool:
        if self._phase_align_mode == "none":
            return False
        if not self._alignment_common_enabled():
            return False
        if not self._accepts_align_dphi:
            return False
        return True

    def _t0_to_seconds(self, t0: torch.Tensor) -> torch.Tensor:
        if self._target_scalers is None:
            return t0
        mu, sigma = self._target_scalers[self._t0_idx]
        return t0 * float(sigma) + float(mu)

    def _primary_prediction(self, pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The first mean head precedes uncertainty, second component and basis outputs."""
        raw = pred[..., :param5_output_dim(self.cfg.phi_head)]
        return raw, param5_to_angle_space(raw, self.cfg.phi_head)

    @staticmethod
    def _wrap_angle_rad(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _time_pred_alignment_active(self, *, training: bool, step: int) -> bool:
        if not self._time_align_is_enabled():
            return False
        if self._align_mode != "pred":
            return False
        if not training:
            return True
        if int(step) < self._align_warmup_steps:
            return False
        if (int(step) % int(self._align_pred_every_n_steps)) != 0:
            return False
        return True

    def _phase_pred_alignment_active(self, *, training: bool, step: int) -> bool:
        if not self._phase_align_is_enabled():
            return False
        if self._phase_align_mode != "pred":
            return False
        if not training:
            return True
        if int(step) < self._phase_align_warmup_steps:
            return False
        if (int(step) % int(self._phase_align_pred_every_n_steps)) != 0:
            return False
        return True

    def _resolve_freq_vector(
        self,
        n_freq: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self._freqs_hz is None:
            return torch.linspace(
                1.0, float(max(2, n_freq)), n_freq, device=device, dtype=dtype
            )
        freq = self._freqs_hz.to(device=device, dtype=dtype).view(-1)
        if int(freq.shape[0]) != int(n_freq):
            freq = torch.nn.functional.interpolate(
                freq.view(1, 1, -1),
                size=int(n_freq),
                mode="linear",
                align_corners=False,
            ).view(-1)
        return freq

    def _resolve_phase_band_mask(
        self,
        n_freq: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        key = (int(n_freq), str(device))
        cached = self._phase_band_mask_cache.get(key)
        if cached is not None and cached.device == device:
            return cached
        freq = self._resolve_freq_vector(
            n_freq,
            device=device,
            dtype=torch.float32,
        )
        mask = torch.ones(n_freq, device=device, dtype=torch.bool)
        if self._phase_align_band_fmin is not None:
            mask = mask & (freq >= float(self._phase_align_band_fmin))
        if self._phase_align_band_fmax is not None:
            mask = mask & (freq <= float(self._phase_align_band_fmax))
        if not bool(mask.any()):
            mask = torch.ones(n_freq, device=device, dtype=torch.bool)
        self._phase_band_mask_cache[key] = mask
        return mask

    def _estimate_zero_mean_phase(
        self,
        xb: torch.Tensor,
    ) -> torch.Tensor:
        x = xb
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise ValueError(f"Expected FD input rank 2/3 for zero_mean, got {tuple(x.shape)}")
        if not torch.is_complex(x):
            x = torch.complex(x, torch.zeros_like(x))
        n_freq = x.shape[-1]
        mask = self._resolve_phase_band_mask(n_freq, device=x.device)
        x_band = x[..., mask]
        w = x_band.abs()
        # A shared rotation preserves inter-detector phase differences.
        z = (w * x_band).sum(dim=(-1, -2))
        return torch.atan2(z.imag, z.real)

    def _build_align_dt(
        self,
        yb: torch.Tensor | None,
        pred0: torch.Tensor | None,
        *,
        training: bool,
        step: int,
    ) -> torch.Tensor | None:
        if not self._time_align_is_enabled():
            return None
        if self._align_mode == "gt":
            if yb is None:
                return None
            t0 = self._t0_to_seconds(yb.float()[..., self._t0_idx])
            return self._align_ref_t0 - t0
        if self._align_mode != "pred":
            return None
        if not self._time_pred_alignment_active(training=training, step=step):
            return None
        if pred0 is None:
            return None
        _, pred_angle = self._primary_prediction(pred0.detach())
        t0_pred = self._t0_to_seconds(pred_angle[..., self._t0_idx])
        return self._align_ref_t0 - t0_pred

    def _build_align_dphi(
        self,
        xb_for_phase: torch.Tensor,
        yb: torch.Tensor | None,
        pred0: torch.Tensor | None,
        *,
        training: bool,
        step: int,
    ) -> torch.Tensor | None:
        if not self._phase_align_is_enabled():
            return None
        mode = self._phase_align_mode
        if mode == "gt":
            if yb is None:
                return None
            phi_true = yb.float()[..., self._phi_idx]
            dphi = phi_true - float(self._phase_align_ref_phi)
            return self._wrap_angle_rad(dphi)
        if mode == "pred":
            if not self._phase_pred_alignment_active(training=training, step=step):
                return None
            if pred0 is None:
                return None
            _, pred_angle = self._primary_prediction(pred0.detach())
            phi_pred = pred_angle[..., self._phi_idx]
            dphi = phi_pred - float(self._phase_align_ref_phi)
            return self._wrap_angle_rad(dphi)
        if mode == "zero_mean":
            phi0 = self._estimate_zero_mean_phase(xb_for_phase).detach()
            dphi = phi0 - float(self._phase_align_ref_phi)
            return self._wrap_angle_rad(dphi)
        return None

    def _restore_frame(
        self, pred: torch.Tensor, dt: torch.Tensor | None, dphi: torch.Tensor | None
    ) -> torch.Tensor:
        """Undo a time shift and phase rotation on the mean heads only."""
        if dt is None and dphi is None:
            return pred
        cols = list(pred.unbind(dim=-1))
        heads = [(0, self.cfg.phi_head)]
        if self.cfg.two_component:
            heads.append((param5_output_dim(self.cfg.phi_head), "angle"))
        for start, head in heads:
            layout = param5_layout(head)
            if dt is not None:
                scale = self._target_scalers[self._t0_idx][1] if self._target_scalers else 1.0
                i = start + layout["t0"]
                cols[i] = cols[i] - dt / scale
            if dphi is None:
                continue
            if head == "angle":
                i = start + layout["phi_angle"]
                cols[i] = self._wrap_angle_rad(cols[i] + dphi)
            else:
                i, j = start + layout["phi_sin"], start + layout["phi_cos"]
                sn, cs = cols[i], cols[j]
                cols[i] = sn * dphi.cos() + cs * dphi.sin()
                cols[j] = cs * dphi.cos() - sn * dphi.sin()
        return torch.stack(cols, dim=-1)

    def _unpack_batch(
        self, batch: tuple[Any, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("Batch must be tuple/list with at least (x, y)")
        xb = batch[0].to(self.device, non_blocking=True)
        yb = batch[1].to(self.device, non_blocking=True)
        kb: torch.Tensor | None = None
        detector_ctx: dict[str, torch.Tensor] | None = None
        if len(batch) >= 3:
            third = batch[2]
            if isinstance(third, dict):
                detector_ctx = third
            elif torch.is_tensor(third):
                kb = third.to(self.device, non_blocking=True)
        if len(batch) >= 4 and isinstance(batch[3], dict):
            detector_ctx = batch[3]
        if detector_ctx is not None:
            moved: dict[str, torch.Tensor] = {}
            for key, val in detector_ctx.items():
                if torch.is_tensor(val):
                    moved[str(key)] = val.to(self.device, non_blocking=True)
                else:
                    moved[str(key)] = torch.as_tensor(val, device=self.device)
            detector_ctx = moved
        self._batch_detector_ctx = detector_ctx
        return xb, yb, kb

    def _model_forward_base(
        self,
        xb: torch.Tensor,
        *,
        align_dt: torch.Tensor | None = None,
        align_dphi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {}
        if self._accepts_freq_feat and self._freq_feat is not None:
            kwargs["freq_feat"] = self._freq_feat
        if self._accepts_detector_ctx and self._batch_detector_ctx is not None:
            kwargs["detector_ctx"] = self._batch_detector_ctx
        if self._accepts_align_dt and align_dt is not None:
            kwargs["align_dt"] = align_dt
            if self._accepts_align_freqs_hz and self._freqs_hz is not None:
                kwargs["align_freqs_hz"] = self._freqs_hz
        if self._accepts_align_dphi and align_dphi is not None:
            kwargs["align_dphi"] = align_dphi
        return self.model(xb, **kwargs)

    def _model_forward(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor | None = None,
        *,
        training: bool,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_pred0 = self._time_pred_alignment_active(
            training=training, step=step
        ) or self._phase_pred_alignment_active(training=training, step=step)
        pred0: torch.Tensor | None = None
        if need_pred0:
            with torch.no_grad():
                pred0 = self._model_forward_base(
                    xb, align_dt=None, align_dphi=None
                )
        align_dt = self._build_align_dt(
            yb, pred0, training=training, step=step
        )
        xb_after_time = xb
        if align_dt is not None and self._phase_align_mode == "zero_mean":
            xb_after_time = self.model._apply_fd_time_alignment(
                xb.unsqueeze(1) if xb.ndim == 2 else xb,
                align_dt=align_dt, align_freqs_hz=self._freqs_hz,
            )
        align_dphi = self._build_align_dphi(
            xb_after_time,
            yb,
            pred0,
            training=training,
            step=step,
        )
        pred = self._model_forward_base(
            xb, align_dt=align_dt, align_dphi=align_dphi
        )
        return self._restore_frame(pred, align_dt, align_dphi), xb

    def _loss_kwargs(
        self, *, xb: torch.Tensor, kb: torch.Tensor | None, return_components: bool
    ) -> dict[str, Any]:
        ctx = dict(self._physics_ctx or {}, strict_finite=True)
        if self._batch_detector_ctx is not None:
            ctx["invasd"] = self._batch_detector_ctx.get("invasd")
        return {
            "mode": str(self.cfg.target_kind),
            "x": xb,
            "physics_ctx": ctx,
            "objective": str(self.cfg.objective),
            "phi_head": str(self.cfg.phi_head),
            "k_label": kb,
            "two_component": bool(self.cfg.two_component),
            "comp2_gating": str(self.cfg.comp2_gating),
            "lambda_comp2": float(self.cfg.lambda_comp2),
            "basis_mode": str(self.cfg.basis_mode),
            "basis_size": int(self.cfg.basis_size),
            "param_loss_type": str(self.cfg.param_loss_type),
            "predict_uncertainty": bool(getattr(self.cfg, "predict_uncertainty", False)),
            "nll_distribution": str(getattr(self.cfg, "nll_distribution", "gaussian")),
            "uncertainty_student_t_dof": float(
                getattr(self.cfg, "uncertainty_student_t_dof", 5.0)
            ),
            "uncertainty_log_std_min": float(
                getattr(self.cfg, "uncertainty_log_std_min", -7.0)
            ),
            "uncertainty_log_std_max": float(
                getattr(self.cfg, "uncertainty_log_std_max", 2.0)
            ),
            "uncertainty_include_phase": bool(
                getattr(self.cfg, "uncertainty_include_phase", False)
            ),
            "return_components": bool(return_components),
        }

    def _summarize_param_metrics(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> dict[str, float]:
        if str(self.cfg.target_kind) != "param5":
            return {}
        pred_raw, pred_angle = self._primary_prediction(pred)
        target_f = target.float()
        layout = param5_layout("angle")

        metrics: dict[str, float] = {}
        if self._target_scalers is not None:
            pred_phys = unscale_targets_tensor(pred_angle, self._target_scalers, target_kind="param5")
            target_phys = unscale_targets_tensor(target_f, self._target_scalers, target_kind="param5")
        for name in ("log_amp", "log_f0", "log_gamma", "t0"):
            idx = layout[name]
            err = pred_angle[..., idx] - target_f[..., idx]
            if self._target_scalers is not None:
                err = err * self._target_scalers[idx][1]
                if name.startswith("log_"):
                    physical = pred_phys[..., idx] - target_phys[..., idx]
                    metrics[f"param_mae_{name[4:]}"] = float(physical.abs().mean())
                    metrics[f"param_mse_{name[4:]}"] = float(physical.square().mean())
            metrics[f"param_mae_{name}"] = float(err.abs().mean())
            metrics[f"param_mse_{name}"] = float(err.square().mean())
            if name == "t0":
                metrics["t0_abs_p90"] = float(torch.quantile(err.abs().reshape(-1), 0.90))
        phi_delta = param5_phase_delta(
            pred_raw, target_f, phi_head=str(self.cfg.phi_head)
        )
        metrics["phi_circ_mae_rad"] = float(phi_delta.abs().mean().detach().cpu())
        metrics["phi_circ_rmse_rad"] = float(
            torch.sqrt(phi_delta.pow(2).mean()).detach().cpu()
        )
        return metrics

    def _summarize_uncertainty_metrics(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> dict[str, float]:
        if str(self.cfg.target_kind) != "param5":
            return {}
        if not bool(getattr(self.cfg, "predict_uncertainty", False)):
            return {}
        pred_mean, pred_log_std, _ = split_param5_uncertainty_prediction(
            pred,
            phi_head=str(self.cfg.phi_head),
            two_component=bool(self.cfg.two_component),
            predict_uncertainty=True,
        )
        if pred_log_std is None:
            return {}
        head_dim = int(param5_output_dim(str(self.cfg.phi_head)))
        mu = pred_mean[..., :head_dim]
        target_head = target_in_param_head_space(target.float(), phi_head=str(self.cfg.phi_head))
        include_phase = bool(getattr(self.cfg, "uncertainty_include_phase", False))
        unc_idx, names = param5_uncertainty_channels(
            phi_head=str(self.cfg.phi_head),
            include_phase=include_phase,
        )
        idx_t = torch.as_tensor(unc_idx, device=mu.device, dtype=torch.long)
        mu = mu.index_select(dim=-1, index=idx_t)
        target_head = target_head.index_select(dim=-1, index=idx_t)
        log_std = pred_log_std[..., :head_dim].clamp(
            min=float(getattr(self.cfg, "uncertainty_log_std_min", -7.0)),
            max=float(getattr(self.cfg, "uncertainty_log_std_max", 2.0)),
        )
        log_std = log_std.index_select(dim=-1, index=idx_t)
        sigma = torch.exp(log_std)
        err = mu - target_head
        if include_phase and str(self.cfg.phi_head).lower() == "angle":
            phi_idx = int(param5_layout("angle")["phi_angle"])
            if phi_idx in unc_idx:
                p = int(unc_idx.index(phi_idx))
            else:
                p = -1
            if p >= 0:
                err_phi = torch.atan2(
                    torch.sin(err[..., p]), torch.cos(err[..., p])
                )
                err = err.clone()
                err[..., p] = err_phi

        dist = str(getattr(self.cfg, "nll_distribution", "gaussian")).lower()
        dof = float(getattr(self.cfg, "uncertainty_student_t_dof", 5.0))
        nll = uncertainty_nll_terms(err, log_std, dist, dof)

        abs_err = err.abs()
        # Student-t scale is not its standard deviation.
        std = sigma
        if dist == "student_t":
            std = sigma * math.sqrt(dof / (dof - 2)) if dof > 2 else None
        cov1 = (abs_err <= std).float() if std is not None else None
        cov2 = (abs_err <= 2.0 * std).float() if std is not None else None
        out: dict[str, float] = {}
        means = {"nll": nll, "sigma_mean": sigma, "coverage_1sigma": cov1, "coverage_2sigma": cov2}
        for key, values in means.items():
            for i, name in enumerate(names):
                out[f"{key}_{name}"] = float(values[..., i].mean()) if values is not None else float("nan")
            out[f"{key}_macro"] = float(values.mean()) if values is not None else float("nan")
        for i, name in enumerate(names):
            s_i = sigma[..., i].reshape(-1).detach().cpu().numpy()
            e_i = abs_err[..., i].reshape(-1).detach().cpu().numpy()
            if s_i.size <= 1 or float(np.std(s_i)) < 1e-12 or float(np.std(e_i)) < 1e-12:
                corr_i = 0.0
            else:
                corr_i = float(np.corrcoef(s_i, e_i)[0, 1])
                if not np.isfinite(corr_i):
                    corr_i = 0.0
            out[f"sigma_abs_err_corr_{name}"] = corr_i
        out["sigma_abs_err_corr_macro"] = float(np.mean([out[f"sigma_abs_err_corr_{name}"] for name in names]))
        return out

    def evaluate(self, loader, *, max_batches: int = 0) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_count = 0
        component_sums: dict[str, float] = {}
        predictions, targets = [], []
        with torch.no_grad():
            for b_idx, batch in enumerate(loader):
                if int(max_batches) > 0 and b_idx >= int(max_batches):
                    break
                xb, yb, kb = self._unpack_batch(batch)
                pred, xb_used = self._model_forward(
                    xb,
                    yb,
                    training=False,
                    step=int(self._global_step),
                )
                loss, comps = compute_loss(
                    pred,
                    yb,
                    **self._loss_kwargs(xb=xb_used, kb=kb, return_components=True),
                )
                bs = int(yb.shape[0])
                total_loss += float(loss.detach().cpu()) * bs
                total_count += bs
                for key in ("overlap", "resid"):
                    if key in comps:
                        component_sums[key] = component_sums.get(key, 0.0) + bs * float(comps[key])
                predictions.append(pred.float().cpu())
                targets.append(yb.float().cpu())
        if not total_count:
            raise ValueError("Cannot evaluate an empty split")
        # Pool examples before estimating percentiles, correlations and RMSE.
        pred, target = torch.cat(predictions), torch.cat(targets)
        out = {"loss": total_loss / total_count}
        out.update({k: value / total_count for k, value in component_sums.items()})
        out.update(self._summarize_param_metrics(pred, target))
        out.update(self._summarize_uncertainty_metrics(pred, target))
        return out

    def train(self) -> SGDTrainSummary:
        history: list[dict[str, float]] = []
        best_val = float("inf")
        best_epoch = -1
        best_metrics: dict[str, float] = {}
        best_path = Path(self.cfg.ckpt_path)
        best_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(int(self.cfg.sgd_epochs)):
            self.model.train()
            running_loss = 0.0
            seen = 0
            max_batches = int(max(0, self.cfg.sgd_max_train_batches))
            for b_idx, batch in enumerate(self.train_loader):
                if max_batches > 0 and b_idx >= max_batches:
                    break
                xb, yb, kb = self._unpack_batch(batch)
                self.optimizer.zero_grad(set_to_none=True)
                autocast_enabled = bool(self._use_amp)
                with torch.autocast(
                    device_type=str(self.device.type),
                    dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    pred, xb_used = self._model_forward(
                        xb,
                        yb,
                        training=True,
                        step=int(self._global_step),
                    )
                    loss = compute_loss(
                        pred,
                        yb,
                        **self._loss_kwargs(xb=xb_used, kb=kb, return_components=False),
                    )

                if self._use_amp:
                    self._scaler.scale(loss).backward()
                    if float(self.cfg.sgd_grad_clip) > 0.0:
                        self._scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), float(self.cfg.sgd_grad_clip), error_if_nonfinite=True
                        )
                    self._scaler.step(self.optimizer)
                    self._scaler.update()
                else:
                    loss.backward()
                    if float(self.cfg.sgd_grad_clip) > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), float(self.cfg.sgd_grad_clip), error_if_nonfinite=True
                        )
                    self.optimizer.step()
                self.scheduler.step()

                bs = int(yb.shape[0])
                running_loss += float(loss.detach().cpu()) * bs
                seen += bs
                self._global_step += 1

            if not seen:
                raise ValueError("Cannot train on an empty split")
            train_loss = running_loss / seen
            val_metrics = self.evaluate(
                self.val_loader, max_batches=int(max(0, self.cfg.sgd_max_val_batches))
            )
            if "loss" not in val_metrics or not math.isfinite(val_metrics["loss"]):
                raise ValueError("Missing or non-finite validation loss")
            val_loss = float(val_metrics["loss"])
            lr = float(self.optimizer.param_groups[0]["lr"])
            metrics = {
                "train_loss": train_loss,
                "lr": lr,
                **{f"val_{key}": float(value) for key, value in val_metrics.items()},
            }
            history.append({"epoch": float(epoch), **metrics})
            self.logger.log_scalars(metrics, step=epoch, prefix="sgd")
            self.logger.flush()

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = int(epoch)
                best_metrics = dict(val_metrics)
                payload = {
                    "epoch": best_epoch,
                    "model_state": self.model.state_dict(),
                    "preprocessing": self._preprocessing(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "scheduler_state": self.scheduler.state_dict(),
                    "config": asdict(self.cfg),
                    "best_val_loss": best_val,
                    "best_metrics": best_metrics,
                }
                torch.save(payload, best_path)

            logging.info(
                "[sgd] epoch=%d train_loss=%.6f val_loss=%.6f lr=%.3e",
                epoch,
                train_loss,
                val_loss,
                lr,
            )

        summary = SGDTrainSummary(
            best_epoch=best_epoch,
            best_val_loss=float(best_val),
            history=history,
            best_metrics={k: float(v) for k, v in best_metrics.items()},
        )
        summary_path = self.log_path / "sgd_train_summary.json"
        summary_path.write_text(
            json.dumps(asdict(summary), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return summary


__all__ = ["AdamWSGDTrainer", "SGDTrainSummary"]
