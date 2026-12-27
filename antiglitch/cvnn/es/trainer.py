import logging
import math
import os
import time
import random
import inspect
import json
import csv
import hashlib
import platform
import shlex
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, List, Sequence
from collections import OrderedDict
import numpy as np
from dataclasses import asdict

# Matplotlib is optional; skip if not installed (used for occasional plots).
try:  # pragma: no cover
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    import torch.cuda.nvtx as nvtx  # type: ignore
except Exception:  # pragma: no cover
    nvtx = None

try:
    from torch.profiler import (
        ProfilerActivity,
        profile,
        record_function,
        schedule,
        tensorboard_trace_handler,
    )

    _HAS_PROFILER = True
except Exception:  # pragma: no cover
    ProfilerActivity = None
    profile = None
    record_function = lambda name: nullcontext()  # type: ignore
    schedule = None
    tensorboard_trace_handler = None
    _HAS_PROFILER = False

try:
    from torch.func import functional_call, vmap

    _HAS_TORCH_FUNC = True
except Exception:
    functional_call = None
    vmap = None
    _HAS_TORCH_FUNC = False

try:
    from torch._subclasses.complex_tensor import ComplexTensor

    _HAS_COMPLEX_TENSOR = True
except Exception:
    ComplexTensor = None
    _HAS_COMPLEX_TENSOR = False

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.loggers import RunLogger, init_logger
from antiglitch.cvnn.es.noise import (
    ParamMeta,
    flatten_model_parameters,
    _params_from_theta,
    unflatten_model_parameters,
    sample_low_rank_outer_noise_per_member,
    sample_low_rank_outer_noise_per_member_fast,
    _matrix_dims,
    _matrix_dims_with_complex,
)
from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA
from antiglitch.cvnn.es.sgd_trainer import dataset_preprocessing
from antiglitch.cvnn.es.inference import restore_es_buffers
from antiglitch.cvnn.es.losses import (
    compute_loss,
    normalize_comp2_gating,
    normalize_comp2_mode,
    normalize_objective,
    normalize_phi_head,
    param5_layout,
    param5_output_dim,
    param5_phase_delta,
    split_param5_prediction,
)
from antiglitch.cvnn.es.loaders import (
    infinite_loader,
    make_dataloaders,
    sample_shared_batches,
    _dim_labels,
)
from antiglitch.cvnn.catalogue import unscale_targets_tensor

# Backward-compatibility symbol for tests that monkeypatch this name.
SummaryWriter = None


def _attach_file_logger(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.level = logging.INFO
    already = [
        h
        for h in root.handlers
        if isinstance(h, logging.FileHandler)
        and Path(getattr(h, "baseFilename", "")) == log_file
    ]
    if already:
        return
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(root.level)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s: %(message)s", "%H:%M:%S"
        )
    )
    root.addHandler(fh)


def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def select_best_eval_row_from_history(
    eval_history_path: Path, select_best_by: str
) -> dict[str, Any] | None:
    if not eval_history_path.exists():
        return None
    try:
        rows = list(csv.DictReader(eval_history_path.open("r", encoding="utf-8")))
    except Exception:
        return None
    test_rows = [r for r in rows if str(r.get("split", "")).strip().lower() == "test"]
    if not test_rows:
        return None

    mode = str(select_best_by).lower()
    if mode == "fitness":
        key = "fit_best_total"
        maximize = True
    elif mode == "eval_test_k1":
        key = "residual_energy_psd_k1"
        maximize = False
    elif mode == "eval_test_worstclass":
        key = "worstclass"
        maximize = False
    elif mode == "eval_test_global":
        key = "residual_energy_psd"
        maximize = False
    elif mode == "eval_test_param_rmse_mean":
        key = "param_rmse_mean"
        maximize = False
    elif mode == "eval_test_phi_mae_rad":
        key = "phi_circ_mae_rad"
        maximize = False
    elif mode == "eval_test_param_rmse_k1":
        key = "param_rmse_mean_k1"
        maximize = False
    elif mode == "eval_test_param_score_mean":
        key = "param_score_mean"
        maximize = False
    elif mode == "eval_test_param_score_k1":
        key = "param_score_mean_k1"
        maximize = False
    else:
        key = "fit_best_total"
        maximize = True

    best: dict[str, Any] | None = None
    best_val: float | None = None
    for r in test_rows:
        v = _safe_float(r.get(key))
        g = int(_safe_float(r.get("gen")))
        if not math.isfinite(v) or g <= 0:
            continue
        if best is None:
            best = r
            best_val = v
            continue
        if maximize:
            if v > float(best_val):
                best = r
                best_val = v
        else:
            if v < float(best_val):
                best = r
                best_val = v
    if best is None:
        return None
    out = dict(best)
    out["select_best_by"] = mode
    out["metric_key"] = key
    out["metric_value"] = float(best_val) if best_val is not None else float("nan")
    out["gen"] = int(_safe_float(best.get("gen")))
    return out


def write_best_by_eval_json(
    outdir: Path, select_best_by: str, best_row: dict[str, Any] | None
) -> Path | None:
    if best_row is None:
        return None
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "best_by_eval.json"
    payload = {
        "select_best_by": str(select_best_by),
        "best": best_row,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


class EggrollESTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        config: ESConfig,
        log_path: Path,
        logger: RunLogger | None = None,
    ) -> None:
        self.run_name = config.run_name or time.strftime("%Y%m%d-%H%M%S")
        config.run_name = self.run_name
        self.log_path = log_path / self.run_name
        self.stdout_log_file = self.log_path / "stdout.log"
        _attach_file_logger(self.stdout_log_file)
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        if hasattr(self.model, "configure_dataset"):
            self.model.configure_dataset(train_loader.dataset)
        self.config = config
        self.log_path.mkdir(parents=True, exist_ok=True)
        self._owns_logger = logger is None
        if logger is None:
            backend = str(getattr(config, "log_backend", "none")).lower()
            if backend == "none" and bool(getattr(config, "enable_tensorboard", False)):
                backend = "tensorboard"
            logger = init_logger(
                backend=backend,
                log_dir=self.log_path,
                run_name=self.run_name,
                wandb_project=str(getattr(config, "wandb_project", "antiglitch")),
                wandb_entity=getattr(config, "wandb_entity", None),
                wandb_tags=getattr(config, "wandb_tags", None),
                wandb_mode=str(getattr(config, "wandb_mode", "online")),
                config=asdict(config),
            )
        self.logger = logger
        self.writer = logger if logger.enabled else None
        self.outtype = getattr(config, "outtype", "complex")
        theta_device = self.device
        self.noise_device = (
            torch.device(config.noise_device) if config.noise_device else theta_device
        )
        self._adam_m: torch.Tensor | None = None
        self._adam_v: torch.Tensor | None = None
        self.theta, self.meta = flatten_model_parameters(
            self.model, device=theta_device
        )
        self.theta_best = self.theta.clone()
        self.dim = self.theta.numel()
        self.start_gen = 0
        self.prev_best_fitness = -float("inf")
        self._seed = getattr(config, "seed", None)
        if self._seed is not None:
            torch.manual_seed(self._seed)
            try:
                torch.cuda.manual_seed_all(self._seed)
            except Exception:
                pass
            np.random.seed(self._seed)
            random.seed(self._seed)
            # enforce deterministic kernels when a seed is requested
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        self.profile_enabled = bool(config.profile and _HAS_PROFILER)
        self.profile_steps = (
            max(1, int(config.profile_steps)) if self.profile_enabled else 0
        )
        self.profile_dir = (
            Path(config.profile_dir)
            if config.profile_dir
            else self.log_path / "profiler"
        )
        self.profiler = None
        self.mem_snapshot_interval = max(0, int(config.memory_snapshot_interval or 0))
        self._logged_batch_devices = False
        self.nvtx_enabled = bool(config.nvtx and nvtx is not None)
        self.vectorized_eval = bool(config.vectorized_eval and _HAS_TORCH_FUNC)
        self.vec_chunk = (
            config.vectorized_eval_chunk
            if config.vectorized_eval_chunk and config.vectorized_eval_chunk > 0
            else config.population_size
        )
        _dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
        self.vec_autocast_dtype = _dtype_map.get(
            str(config.vectorized_eval_autocast).lower()
            if config.vectorized_eval_autocast
            else None,
            None,
        )
        self._vectorized_eval_disabled = False
        self.use_complex_tensor_inputs = bool(
            config.complex_tensor_inputs and _HAS_COMPLEX_TENSOR
        )
        self._param_names = [name for name, _ in self.model.named_parameters()]
        self._comp2_param_names = [
            n
            for n in self._param_names
            if n.startswith("head_env2.") or n.startswith("head_shift2.")
        ]
        fwd_params = set(inspect.signature(self.model.forward).parameters.keys())
        self._accepts_freq_feat = "freq_feat" in fwd_params
        self._accepts_detector_ctx = "detector_ctx" in fwd_params
        self._accepts_low_rank = "low_rank" in fwd_params
        self._accepts_sigma = "sigma" in fwd_params
        self.train_loader = train_loader
        self.val_loader = val_loader
        self._train_iter = infinite_loader(train_loader)
        self.best_val_loss = float("inf")
        self.ema_loss: float | None = None
        self._mag_quant_target = bool(config.use_mag_quant)
        self._mag_quant_enabled = bool(
            config.use_mag_quant and config.mag_quant_warmup <= 0
        )
        self.n_train = (
            len(train_loader.dataset) if hasattr(train_loader, "dataset") else None
        )
        self.n_val = (
            len(val_loader.dataset)
            if (val_loader and hasattr(val_loader, "dataset"))
            else None
        )
        self.bs_train = getattr(train_loader, "batch_size", None)
        self.bs_val = getattr(val_loader, "batch_size", None)
        self.loss_mode = getattr(config, "target_kind", "full")
        self.objective = normalize_objective(getattr(config, "objective", "subtract"))
        self.phi_head = normalize_phi_head(getattr(config, "phi_head", "angle"))
        self.param_loss_type = str(getattr(config, "param_loss_type", "mse"))
        self.predict_uncertainty = bool(getattr(config, "predict_uncertainty", False))
        self.nll_distribution = str(getattr(config, "nll_distribution", "gaussian"))
        self.uncertainty_student_t_dof = float(
            getattr(config, "uncertainty_student_t_dof", 5.0)
        )
        self.uncertainty_log_std_min = float(
            getattr(config, "uncertainty_log_std_min", -7.0)
        )
        self.uncertainty_log_std_max = float(
            getattr(config, "uncertainty_log_std_max", 2.0)
        )
        self.uncertainty_include_phase = bool(
            getattr(config, "uncertainty_include_phase", False)
        )
        self.two_component = bool(getattr(config, "two_component", False))
        self.comp2_mode = normalize_comp2_mode(
            getattr(config, "comp2_mode", "lognormal")
        )
        self.comp2_gating = normalize_comp2_gating(
            getattr(config, "comp2_gating", "none")
        )
        if self.two_component and not self._comp2_param_names:
            logging.warning(
                "two_component=1 but no comp2 head parameters were found in named_parameters()"
            )
        self.lambda_comp2 = float(getattr(config, "lambda_comp2", 0.01))
        self.lambda_comp2_softcap = float(
            getattr(config, "lambda_comp2_softcap", 0.0)
        )
        self.comp2_log_amp_softcap = float(
            getattr(config, "comp2_log_amp_softcap", 10.0)
        )
        self.basis_mode = str(getattr(config, "basis_mode", "off")).lower()
        self.basis_size = int(getattr(config, "basis_size", 4))
        self.lambda_basis_l1 = float(getattr(config, "lambda_basis_l1", 0.0))
        self.lambda_basis_energy = float(getattr(config, "lambda_basis_energy", 0.0))
        self.basis_norm = str(getattr(config, "basis_norm", "unit_energy")).lower()
        if self.basis_mode == "learned":
            has_basis = (
                getattr(self.model, "head_basis", None) is not None
                and getattr(self.model, "basis_re", None) is not None
                and getattr(self.model, "basis_im", None) is not None
            )
            if not has_basis:
                logging.warning(
                    "basis_mode=learned requested but model has no basis parameters; disabling basis mode."
                )
                self.basis_mode = "off"
                self.basis_size = 0
        self.use_physics_residual = bool(getattr(config, "use_physics_residual", False))
        self.lambda_param = float(getattr(config, "lambda_param", 1.0))
        self.lambda_resid = float(getattr(config, "lambda_resid", 1.0))
        self.lambda_overlap = float(getattr(config, "lambda_overlap", 0.0))
        self.lambda_nuisance_phase = float(
            getattr(config, "lambda_nuisance_phase", 0.0)
        )
        self.lambda_nuisance_t0 = float(getattr(config, "lambda_nuisance_t0", 0.0))
        self.lambda_resid_warmup = int(getattr(config, "lambda_resid_warmup", 0))
        self.residual_weighting = str(
            getattr(config, "residual_weighting", "none")
        ).lower()
        self.wandb_artifacts = bool(getattr(config, "wandb_artifacts", False))
        self.eval_bundle_enabled = bool(getattr(config, "eval_bundle", False))
        self.eval_bundle_every = int(getattr(config, "eval_every_gens", 0))
        self.eval_max_eval_batches = int(
            getattr(config, "eval_max_eval_batches", 64)
        )
        self.eval_num_plots = int(getattr(config, "eval_num_plots", 0))
        self.eval_materialize_train = getattr(config, "eval_materialize_train", None)
        self.eval_materialize_test = getattr(config, "eval_materialize_test", None)
        self.eval_baseline_dir = (
            Path(str(getattr(config, "eval_baseline_dir", "") or "")).resolve()
            if getattr(config, "eval_baseline_dir", None)
            else None
        )
        self.strict_ckpt_load = bool(getattr(config, "strict_ckpt_load", True))
        cfg_eval_outdir = getattr(config, "eval_bundle_outdir", None)
        self.eval_bundle_outdir = (
            Path(cfg_eval_outdir)
            if cfg_eval_outdir
            else (self.log_path / "eval_bundle")
        )
        self.fixed_eval_batches = bool(getattr(config, "fixed_eval_batches", False))
        cfg_fixed_n = getattr(config, "fixed_eval_batches_n", None)
        self.fixed_eval_batches_n = (
            int(cfg_fixed_n) if cfg_fixed_n is not None and int(cfg_fixed_n) > 0 else None
        )
        self.select_best_by = str(getattr(config, "select_best_by", "fitness")).lower()
        if self.select_best_by not in {
            "fitness",
            "eval_test_k1",
            "eval_test_worstclass",
            "eval_test_global",
            "eval_test_param_rmse_mean",
            "eval_test_phi_mae_rad",
            "eval_test_param_rmse_k1",
            "eval_test_param_score_mean",
            "eval_test_param_score_k1",
        }:
            logging.warning("Unknown select_best_by=%s; falling back to fitness", self.select_best_by)
            self.select_best_by = "fitness"
        if self.select_best_by != "fitness" and not self.eval_bundle_enabled:
            raise ValueError("--select_best_by requires --eval_bundle 1 for eval-metric selection.")
        if self.eval_bundle_enabled and self.objective != "subtract" and self.eval_baseline_dir is None:
            raise ValueError(
                "objective!=subtract with --eval_bundle requires --eval_baseline_dir for canonical parity."
            )
        self._fixed_shared_batches: dict[int, List[tuple[torch.Tensor, ...]]] = {}
        self._fixed_eval_batches_meta: dict[int, dict[str, Any]] = {}
        self.eval_batches_hash: str | None = None
        self.eval_batches_n: int = 0
        self.eval_batches_size: int = 0
        self._eval_baseline_constraints: dict[str, Any] | None = None
        self._eval_baseline_val_loader: DataLoader | None = None
        self._eval_baseline_val_loader_key: tuple[Any, ...] | None = None
        self._last_eval_bundle_gen: int | None = None
        self._freq_feat: torch.Tensor | None = None
        self._batch_detector_ctx: dict[str, torch.Tensor] | None = None
        self._physics_ctx: dict | None = None
        self.num_workers = getattr(train_loader, "num_workers", config.num_workers)
        self._since_fit_improve = 0
        self._current_gen = 0
        self.last_gen_fit_diag: dict[str, float | int] = {}
        self._fit_best_total_latest: float = float("nan")
        self._fit_best_gen_latest: float = float("nan")
        self._best_by_eval_gen_written: int | None = None
        # deterministic generators for noise and member seeds
        self._noise_gen = torch.Generator(device=self.noise_device)
        self._seed_gen = torch.Generator(device="cpu")
        if self._seed is not None:
            self._noise_gen.manual_seed(self._seed)
            self._seed_gen.manual_seed(self._seed + 1)
        self._init_fixed_eval_batches()
        self._log_run_metadata_once()
        self._init_physics_and_features()
        self._init_profiler()

    def _estimate_invasd_reference(
        self, ds, freqs: torch.Tensor, max_samples: int = 4096
    ) -> torch.Tensor:
        """
        Estimate a stable reference inverse-ASD curve from training IDs.
        Falls back to ones if dataset metadata is unavailable.
        """
        fallback = torch.ones_like(freqs, dtype=torch.float32, device=self.device)
        ids = getattr(ds, "train_ids", None)
        glitches = getattr(ds, "glitches", None)
        if ids is None or glitches is None:
            return fallback

        try:
            n_bins = int(freqs.numel())
            acc = np.zeros(n_bins, dtype=np.float64)
            used = 0
            for rec_id in ids[: min(len(ids), max_samples)]:
                ifo = str(rec_id["ifo"])
                key = str(rec_id["key"])
                num = int(rec_id["num"])
                inv = glitches[ifo][key][num].get("invasd")
                if inv is None:
                    continue
                inv_arr = np.asarray(inv, dtype=np.float64).reshape(-1)
                if inv_arr.shape[0] != n_bins:
                    continue
                acc += inv_arr
                used += 1
            if used == 0:
                return fallback
            mean_inv = np.clip(acc / used, 1e-8, None).astype(np.float32)
            return torch.as_tensor(mean_inv, dtype=torch.float32, device=self.device)
        except Exception as err:
            logging.warning(
                "Failed to estimate invasd reference for residual weighting: %s", err
            )
            return fallback

    def _init_physics_and_features(self) -> None:
        """
        Prepare cached frequency features and physics-context scalers if available.

        - _freq_feat is passed to models that accept an auxiliary frequency channel.
        - _physics_ctx supplies the physics residual with unscaled targets and inputs.
        """
        ds = getattr(self.train_loader, "dataset", None)
        if ds is None:
            return

        # Optional frequency feature vector.
        # For transformer frequency-coordinate tokens, pass raw Hz grid.
        # For legacy models, keep existing normalized log-f feature behavior.
        need_hz_grid = bool(getattr(self.config, "use_freq_features", False)) or (
            str(getattr(self.config, "transformer_rel_pos_scheme", "index")).lower()
            == "log_freq"
        )
        if (
            str(getattr(self.config, "model_name", "")).lower() == "param_transformer"
            and need_hz_grid
            and hasattr(ds, "get_freqs")
        ):
            try:
                self._freq_feat = torch.as_tensor(
                    ds.get_freqs(), dtype=torch.float32, device=self.device
                )
            except Exception as err:
                logging.warning("Failed to init frequency grid for transformer: %s", err)
        elif bool(getattr(self.config, "use_freq_features", False)) and hasattr(ds, "get_freqs"):
            try:
                self._freq_feat = torch.as_tensor(
                    ds.get_freqs(), dtype=torch.float32, device=self.device
                )
            except Exception as err:
                logging.warning("Failed to init frequency grid for transformer: %s", err)
        elif hasattr(ds, "get_freq_features"):
            try:
                self._freq_feat = torch.as_tensor(
                    ds.get_freq_features("log"), device=self.device
                )
            except Exception as err:
                logging.warning("Failed to init freq features: %s", err)

        if not self.use_physics_residual and not self.lambda_overlap and self.basis_mode == "off":
            return

        try:
            freqs = torch.as_tensor(
                ds.get_freqs(), dtype=torch.float32, device=self.device
            )
            target_scalers = ds.get_target_scalers()
            feature_scalers = ds.get_feature_scalers()
            weighting = "none" if getattr(ds, "return_detector_ctx", False) else self.residual_weighting
            if weighting not in {"none", "invasd", "psd"}:
                logging.warning(
                    "Unknown residual_weighting '%s'; using 'none'", weighting
                )
                weighting = "none"
                self.residual_weighting = "none"
            invasd_ref = None
            psd_ref = None
            if weighting != "none":
                invasd_ref = self._estimate_invasd_reference(ds, freqs)
                if weighting == "psd":
                    psd_ref = torch.clamp(
                        torch.reciprocal(torch.clamp(invasd_ref, min=1e-8).pow(2)),
                        min=1e-8,
                        max=1e8,
                    )
            self._physics_ctx = {
                "use_physics_residual": self.use_physics_residual,
                "freqs": freqs,
                "target_scalers": target_scalers,
                "feature_scalers": feature_scalers,
                "target_kind": self.loss_mode,
                "objective": self.objective,
                "match_energy": False,
                "resid_relative": True,
                "lambda_param": self.lambda_param,
                "lambda_resid": self.lambda_resid,
                "lambda_overlap": self.lambda_overlap,
                "lambda_nuisance_phase": self.lambda_nuisance_phase,
                "lambda_nuisance_t0": self.lambda_nuisance_t0,
                "amp_from_latent": bool(getattr(self.config, "amp_from_latent", False)),
                "resid_decode_unclamped": bool(
                    getattr(self.config, "resid_decode_unclamped", False)
                ),
                "lambda_resid_warmup": self.lambda_resid_warmup,
                "two_component": self.two_component,
                "comp2_mode": self.comp2_mode,
                "comp2_gating": self.comp2_gating,
                "lambda_comp2": self.lambda_comp2,
                "lambda_comp2_softcap": self.lambda_comp2_softcap,
                "comp2_log_amp_softcap": self.comp2_log_amp_softcap,
                "basis_mode": self.basis_mode,
                "basis_size": self.basis_size,
                "lambda_basis_l1": self.lambda_basis_l1,
                "lambda_basis_energy": self.lambda_basis_energy,
                "basis_norm": self.basis_norm,
                "basis_re_name": "basis_re",
                "basis_im_name": "basis_im",
                "basis_re": getattr(self.model, "basis_re", None),
                "basis_im": getattr(self.model, "basis_im", None),
                "residual_weighting": weighting,
                "invasd_ref": invasd_ref,
                "psd_ref": psd_ref,
            }
        except Exception as err:
            if hasattr(ds, "manifest_hash"):
                raise ValueError("Physics objective requires a calibrated complex dataset") from err
            logging.warning("No physics context on this dataset: %s", err)
            self._physics_ctx = None
            self.use_physics_residual = False

    # ---------- helpers ----------
    def _init_profiler(self) -> None:
        if not self.profile_enabled:
            return
        activities = [ProfilerActivity.CPU] if ProfilerActivity else []
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        prof_schedule = (
            schedule(wait=0, warmup=0, active=self.profile_steps, repeat=1)
            if schedule
            else None
        )
        try:
            self.profiler = profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
                acc_events=True,
                with_stack=False,
                schedule=prof_schedule,
                on_trace_ready=tensorboard_trace_handler(str(self.profile_dir))
                if tensorboard_trace_handler and prof_schedule is not None
                else None,
            )
            self.profiler.__enter__()
            logging.info(
                "Profiler enabled for %d generation(s); traces -> %s",
                self.profile_steps,
                self.profile_dir,
            )
        except Exception as err:
            logging.warning("Failed to start profiler: %s", err)
            self.profiler = None
            self.profile_enabled = False

    def _profiler_step(self) -> None:
        if not self.profiler:
            return
        try:
            self.profiler.step()
        except Exception as err:
            logging.warning("Profiler step failed: %s; disabling profiler", err)
            self._close_profiler()

    def _physics_ctx_for_gen(self, gen: int) -> dict | None:
        if not self._physics_ctx:
            return None
        ctx = dict(self._physics_ctx)
        warmup = ctx.get("lambda_resid_warmup", 0)
        if warmup and gen < warmup:
            ctx["lambda_resid"] = 0.0
        return ctx

    def _nvtx_range(self, name: str):
        if self.nvtx_enabled and nvtx is not None and torch.cuda.is_available():
            return nvtx.range(name)
        return nullcontext()

    def _record(self, name: str):
        return record_function(name) if self.profile_enabled else nullcontext()

    def _adam_update(self, grad_hat: torch.Tensor, gen: int) -> torch.Tensor:
        if self._adam_m is None:
            self._adam_m = torch.zeros_like(grad_hat)
            self._adam_v = torch.zeros_like(grad_hat)
        self._adam_m = (
            self.config.adam_beta1 * self._adam_m
            + (1 - self.config.adam_beta1) * grad_hat
        )
        self._adam_v = self.config.adam_beta2 * self._adam_v + (
            1 - self.config.adam_beta2
        ) * (grad_hat * grad_hat)
        bias_correction1 = 1 - self.config.adam_beta1**gen
        bias_correction2 = 1 - self.config.adam_beta2**gen
        m_hat = self._adam_m / bias_correction1
        v_hat = self._adam_v / bias_correction2
        return self.config.learning_rate * m_hat / (v_hat.sqrt() + self.config.adam_eps)

    def _maybe_snapshot_memory(self, gen: int) -> None:
        if (
            self.mem_snapshot_interval <= 0
            or gen % self.mem_snapshot_interval != 0
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return
        try:
            summary = torch.cuda.memory_summary(self.device, abbreviated=False)
            path = self.log_path / f"memory_gen{gen:04d}.txt"
            path.write_text(summary)
            logging.info("Wrote CUDA memory snapshot for gen %04d -> %s", gen, path)
        except Exception as err:
            logging.warning("Failed to snapshot CUDA memory at gen %04d: %s", gen, err)

    def _close_profiler(self) -> None:
        if not self.profiler:
            return
        try:
            self.profiler.__exit__(None, None, None)
        finally:
            self.profiler = None
            self.profile_enabled = False

    def _current_state(self) -> OrderedDict[str, torch.Tensor]:
        """
        Rebuild a stateless parameter/buffer mapping from the latest theta.
        Used for logging/inference when vectorized_eval keeps the live module
        parameters stale.
        """
        params = _params_from_theta(self.theta, self.meta, self._param_names)
        buffers = OrderedDict(
            (name, b.detach()) for name, b in self.model.named_buffers()
        )
        state = OrderedDict()
        state.update(params)
        state.update(buffers)
        return state

    def _predict_batch(self, xb: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that is correct whether we are using stateless/vec eval
        or the in-place parameter updates.
        """
        if self.vectorized_eval:
            return self._model_forward(xb, state=self._current_state())
        return self._model_forward(xb)

    def _unpack_batch(
        self,
        batch: tuple[torch.Tensor, ...]
        | list[torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("Expected batch tuple/list with at least (x, y)")
        xb = batch[0].to(self.device, non_blocking=True)
        if (
            self.use_complex_tensor_inputs
            and torch.is_complex(xb)
            and _HAS_COMPLEX_TENSOR
        ):
            xb = ComplexTensor.from_interleaved(xb)
        yb = batch[1].to(self.device, non_blocking=True).float()
        kb = None
        detector_ctx = None
        if len(batch) > 2:
            third = batch[2]
            if isinstance(third, dict):
                detector_ctx = third
            elif torch.is_tensor(third):
                kb = third.to(self.device, non_blocking=True).long().view(-1)
            if len(batch) > 3 and isinstance(batch[3], dict):
                detector_ctx = batch[3]
        if detector_ctx is not None and isinstance(detector_ctx, dict):
            moved: dict[str, torch.Tensor] = {}
            for key, value in detector_ctx.items():
                if torch.is_tensor(value):
                    moved[key] = value.to(self.device, non_blocking=True)
                else:
                    moved[key] = torch.as_tensor(value, device=self.device)
            self._batch_detector_ctx = moved
        else:
            self._batch_detector_ctx = None
        return xb, yb, kb

    def _batch_physics(self, ctx: dict | None) -> dict | None:
        inv = (getattr(self, "_batch_detector_ctx", None) or {}).get("invasd")
        if inv is None:
            return ctx
        return {**(ctx or {}), "invasd": inv, "residual_weighting": "none", "match_energy": False}

    def _k_for_loss(self, kb: torch.Tensor | None) -> torch.Tensor | None:
        if self.two_component and self.comp2_gating == "oracle":
            return kb
        return None

    def _hash_values(self, values: Sequence[str]) -> str:
        h = hashlib.sha1()
        for value in values:
            h.update(str(value).encode("utf-8", errors="ignore"))
            h.update(b"\n")
        return h.hexdigest()

    def _ids_for_indices(self, idxs: Sequence[int]) -> list[str]:
        ds = getattr(self.train_loader, "dataset", None)
        i_raw = getattr(ds, "event_ids", None)
        if i_raw is not None and len(i_raw) > 0:
            out: list[str] = []
            for i in idxs:
                j = int(i)
                if 0 <= j < len(i_raw):
                    out.append(str(i_raw[j]))
                else:
                    out.append(str(j))
            return out
        return [str(int(i)) for i in idxs]

    def _batch_indices_for_fixed_eval(self, num_batches: int) -> list[list[int]]:
        if num_batches <= 0:
            return []
        batch_size = int(self.bs_train or getattr(self.train_loader, "batch_size", 1) or 1)
        batch_size = max(1, batch_size)
        idx_batches: list[list[int]] = []
        try:
            batch_sampler = iter(self.train_loader.batch_sampler)
            for _ in range(int(num_batches)):
                idx = next(batch_sampler)
                idx_batches.append([int(i) for i in idx])
        except StopIteration:
            pass
        except Exception:
            idx_batches = []

        if len(idx_batches) >= int(num_batches):
            return idx_batches[: int(num_batches)]

        ds = getattr(self.train_loader, "dataset", None)
        n = int(len(ds)) if ds is not None else 0
        if n <= 0:
            raise RuntimeError("Cannot build fixed eval batches: empty train dataset")
        rng = np.random.default_rng(int(self._seed or 0) + 104729 * int(num_batches))
        while len(idx_batches) < int(num_batches):
            replace = n < batch_size
            draw = rng.choice(n, size=batch_size, replace=replace).tolist()
            idx_batches.append([int(i) for i in draw])
        return idx_batches

    def _load_batch_by_indices(
        self, idxs: Sequence[int]
    ) -> tuple[torch.Tensor, ...]:
        ds = getattr(self.train_loader, "dataset", None)
        if ds is None:
            raise RuntimeError("Cannot load fixed eval batch: missing dataset")
        if hasattr(ds, "__getitems__"):
            samples = ds.__getitems__([int(i) for i in idxs])
        else:
            samples = [ds[int(i)] for i in idxs]
        if not samples:
            raise RuntimeError("Cannot load fixed eval batch: empty sample list")
        first = samples[0]
        if not isinstance(first, (tuple, list)) or len(first) < 2:
            raise RuntimeError("Unexpected dataset sample shape while building fixed eval batch")
        xb = torch.stack([s[0] for s in samples], dim=0)
        yb = torch.stack([s[1] for s in samples], dim=0)
        if len(first) > 2:
            third = first[2]
            if isinstance(third, dict):
                ctx = {
                    key: torch.stack([s[2][key] for s in samples], dim=0)
                    for key in third.keys()
                }
                return xb, yb, ctx
            kb = torch.stack([s[2] for s in samples], dim=0).long().view(-1)
            if len(first) > 3 and isinstance(first[3], dict):
                ctx = {
                    key: torch.stack([s[3][key] for s in samples], dim=0)
                    for key in first[3].keys()
                }
                return xb, yb, kb, ctx
            return xb, yb, kb
        return xb, yb

    def _build_fixed_shared_batches(
        self, num_batches: int
    ) -> tuple[
        List[tuple[torch.Tensor, ...]], dict[str, Any]
    ]:
        idx_batches = self._batch_indices_for_fixed_eval(int(num_batches))
        batches: List[tuple[torch.Tensor, ...]] = []
        ids_for_hash: list[str] = []
        flat_indices: list[int] = []
        for idxs in idx_batches:
            batches.append(self._load_batch_by_indices(idxs))
            ids_for_hash.extend(self._ids_for_indices(idxs))
            flat_indices.extend([int(i) for i in idxs])
        batch_size = int(len(idx_batches[0])) if idx_batches else 0
        meta: dict[str, Any] = {
            "num_batches": int(len(idx_batches)),
            "batch_size": int(batch_size),
            "n_samples": int(len(flat_indices)),
            "ids_hash": self._hash_values(ids_for_hash)
            if ids_for_hash
            else self._hash_values([str(i) for i in flat_indices]),
        }
        return batches, meta

    def _init_fixed_eval_batches(self) -> None:
        if not self.fixed_eval_batches:
            return
        primary_n = (
            int(self.fixed_eval_batches_n)
            if self.fixed_eval_batches_n is not None
            else int(self.config.eval_batches_per_member)
        )
        counts = {int(primary_n)}
        if self.fixed_eval_batches_n is None:
            val_count = int(getattr(self.config, "eval_batches_per_member_val", 0) or 0)
            if val_count > 0:
                counts.add(val_count)
        for num_batches in sorted(c for c in counts if c > 0):
            batches, meta = self._build_fixed_shared_batches(num_batches)
            self._fixed_shared_batches[num_batches] = batches
            self._fixed_eval_batches_meta[num_batches] = meta
            logging.info(
                "fixed_eval_batches: n_batches=%d batch_size=%d n_samples=%d ids_hash=%s",
                int(meta.get("num_batches", 0)),
                int(meta.get("batch_size", 0)),
                int(meta.get("n_samples", 0)),
                str(meta.get("ids_hash", "")),
            )
        primary_meta = self._fixed_eval_batches_meta.get(
            int(primary_n), {}
        )
        self.eval_batches_hash = str(primary_meta.get("ids_hash", "")) or None
        self.eval_batches_n = int(primary_meta.get("num_batches", 0))
        self.eval_batches_size = int(primary_meta.get("batch_size", 0))

    def _shared_batches_for_gen(
        self, num_batches: int
    ) -> List[tuple[torch.Tensor, ...]]:
        if not self.fixed_eval_batches:
            return sample_shared_batches(
                self._train_iter,
                num_batches,
                device=self.device,
                wrap_complex=self.use_complex_tensor_inputs,
            )
        if self.fixed_eval_batches_n is not None and self.fixed_eval_batches_n > 0:
            num_batches = int(self.fixed_eval_batches_n)
        cached = self._fixed_shared_batches.get(int(num_batches))
        if cached is None:
            batches, meta = self._build_fixed_shared_batches(int(num_batches))
            self._fixed_shared_batches[int(num_batches)] = batches
            self._fixed_eval_batches_meta[int(num_batches)] = meta
            cached = batches
        return cached

    def _tb_pred_vs_target(
        self,
        gen: int,
        batch: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Log pred-vs-target density scatters (and optional hist overlays) to TB.
        Runs every `tb_interval` generations to keep overhead low.
        """
        if not self.writer or self.config.tb_interval <= 0:
            return
        if int(getattr(self.config, "log_examples", 0) or 0) <= 0:
            return
        if plt is None:
            return
        if gen != 1 and gen % self.config.tb_interval != 0:
            return

        xb, yb, _ = self._unpack_batch(batch)
        with torch.no_grad():
            preds = self._predict_batch(xb)
            if self.loss_mode == "param5":
                _, preds, _ = split_param5_prediction(
                    preds.float(),
                    phi_head=self.phi_head,
                    two_component=self.two_component,
                )

        preds_cpu = preds.detach().cpu()
        tgts_cpu = yb.detach().cpu()
        phys = None
        if self._physics_ctx:
            try:
                scalers = self._physics_ctx["target_scalers"]
                preds_phys = preds
                if self.loss_mode == "param5":
                    _, preds_phys, _ = split_param5_prediction(
                        preds,
                        phi_head=self.phi_head,
                        two_component=self.two_component,
                    )
                phys_preds = (
                    unscale_targets_tensor(
                        preds_phys, scalers, target_kind=self.loss_mode
                    )
                    .detach()
                    .cpu()
                )
                phys_tgts = (
                    unscale_targets_tensor(yb, scalers, target_kind=self.loss_mode)
                    .detach()
                    .cpu()
                )
                phys = (phys_preds, phys_tgts)
            except Exception as err:
                logging.debug("Pred-vs-target phys unscale failed: %s", err)
        num_dims = min(preds_cpu.shape[-1], tgts_cpu.shape[-1])
        if num_dims <= 0:
            return

        scatter_dims = (
            num_dims
            if self.config.tb_scatter_dims < 0
            else min(num_dims, self.config.tb_scatter_dims)
        )
        hist_dims = (
            0
            if self.config.tb_hist_dims == 0
            else (
                num_dims
                if self.config.tb_hist_dims < 0
                else min(num_dims, self.config.tb_hist_dims)
            )
        )
        if self.loss_mode == "param5":
            p5 = param5_layout("angle")
            idx_label = {
                p5["log_amp"]: "log_amp",
                p5["phi_angle"]: "phi",
                p5["log_f0"]: "log_f0",
                p5["log_gamma"]: "log_gamma",
                p5["t0"]: "t0",
            }
            labels = [idx_label.get(i, f"dim{i}") for i in range(num_dims)]
        else:
            labels = _dim_labels(num_dims)

        def _plot_set(root: str, pred_arr: torch.Tensor, tgt_arr: torch.Tensor):
            for d in range(scatter_dims):
                x = np.asarray(tgt_arr[:, d].float().tolist(), dtype=np.float64)
                y = np.asarray(pred_arr[:, d].float().tolist(), dtype=np.float64)
                mask = np.isfinite(x) & np.isfinite(y)
                if not mask.any():
                    continue
                x = x[mask]
                y = y[mask]
                lo = float(np.min([x.min(), y.min()]))
                hi = float(np.max([x.max(), y.max()]))
                span = hi - lo
                pad = 0.05 * (span if span > 0 else 1.0)
                lo -= pad
                hi += pad

                fig, ax = plt.subplots(figsize=(3, 3))
                hb = ax.hexbin(x, y, gridsize=50, mincnt=1, cmap="magma")
                ax.plot([lo, hi], [lo, hi], color="white", linestyle="--", linewidth=1)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                ax.set_xlabel("target")
                ax.set_ylabel("prediction")
                ax.set_title(labels[d])
                fig.colorbar(hb, ax=ax, label="count")
                self.writer.add_figure(f"{root}/{labels[d]}", fig, gen, close=True)

            for d in range(hist_dims):
                x = np.asarray(tgt_arr[:, d].float().tolist(), dtype=np.float64)
                y = np.asarray(pred_arr[:, d].float().tolist(), dtype=np.float64)
                mask = np.isfinite(x) & np.isfinite(y)
                if not mask.any():
                    continue
                x = x[mask]
                y = y[mask]
                fig, ax = plt.subplots(figsize=(3, 3))
                ax.hist(x, bins=60, density=True, alpha=0.6, label="target")
                ax.hist(y, bins=60, density=True, alpha=0.6, label="pred")
                ax.set_title(labels[d])
                ax.legend()
                self.writer.add_figure(f"{root}_dist/{labels[d]}", fig, gen, close=True)

        _plot_set("pred_vs_target", preds_cpu, tgts_cpu)
        if phys is not None:
            phys_preds, phys_tgts = phys
            _plot_set("pred_vs_target_phys", phys_preds, phys_tgts)

    def _batch_stats(self, batch: tuple[torch.Tensor, ...]) -> dict[str, float]:
        """
        Lightweight per-batch diagnostics to log in TB.
        """
        xb, yb, _ = self._unpack_batch(batch)
        stats: dict[str, float] = {}
        with torch.no_grad():
            xb_f = xb
            if torch.is_complex(xb_f):
                stats["input_phase_std"] = float(torch.angle(xb_f).std().item())
                xb_f = torch.abs(xb_f)
            xb_f = xb_f.float()
            stats["input_mag_mean"] = float(xb_f.mean().item())
            stats["input_mag_std"] = float(xb_f.std(unbiased=False).item())
            stats["input_mag_max"] = float(xb_f.max().item())
            yb_f = yb.float()
            stats["target_mean"] = float(yb_f.mean().item())
            stats["target_std"] = float(yb_f.std(unbiased=False).item())
            stats["target_min"] = float(yb_f.min().item())
            stats["target_max"] = float(yb_f.max().item())
            if self._freq_feat is not None:
                stats["freq_feat_mean"] = float(self._freq_feat.float().mean().item())
                stats["freq_feat_std"] = float(
                    self._freq_feat.float().std(unbiased=False).item()
                )
        return stats

    def _log_run_metadata_once(self) -> None:
        if not self.writer:
            return
        values = {
            "data/train_size": float(self.n_train or 0),
            "data/val_size": float(self.n_val or 0),
            "data/train_batch_size": float(self.bs_train or 0),
            "data/val_batch_size": float(self.bs_val or 0),
            "data/num_workers": float(self.num_workers or 0),
            "data/materialize_train": float(int(bool(getattr(self.config, "materialize_train", False)))),
            "data/materialize_test": float(int(bool(getattr(self.config, "materialize_test", False)))),
            "data/fixed_eval_batches": float(int(bool(self.fixed_eval_batches))),
            "data/fixed_eval_batches_n": float(
                int(self.fixed_eval_batches_n) if self.fixed_eval_batches_n is not None else 0
            ),
            "hparam/two_component": float(int(bool(self.two_component))),
            "hparam/basis_mode_learned": float(int(self.basis_mode == "learned")),
            "hparam/use_physics_residual": float(int(bool(self.use_physics_residual))),
            "hparam/lambda_resid": float(self.lambda_resid),
            "hparam/lambda_comp2": float(self.lambda_comp2),
            "hparam/noise_scale": float(self.config.noise_scale),
        }
        if self.fixed_eval_batches and self.eval_batches_hash:
            try:
                hash_scalar = float(int(self.eval_batches_hash[:12], 16))
            except Exception:
                hash_scalar = 0.0
            values["data/eval_batches_hash_num"] = hash_scalar
            values["data/eval_batches_n"] = float(self.eval_batches_n)
            values["data/eval_batches_size"] = float(self.eval_batches_size)
            logging.info(
                "data/eval_batches_hash=%s (n=%d, batch_size=%d)",
                self.eval_batches_hash,
                int(self.eval_batches_n),
                int(self.eval_batches_size),
            )
        self.writer.log_scalars(values, step=0)
        if (
            self.fixed_eval_batches
            and self.eval_batches_hash
            and getattr(self.writer, "backend", "") == "wandb"
            and getattr(self.writer, "_wandb_run", None) is not None
        ):
            try:
                self.writer._wandb_run.log(
                    {"data/eval_batches_hash": str(self.eval_batches_hash)}, step=0
                )
            except Exception:
                pass
        self.writer.flush()

    def _log_tensorboard(
        self,
        gen: int,
        avg_fit: float,
        best_fit: float,
        val_loss: float | None = None,
        batch_for_vis: tuple[torch.Tensor, ...] | None = None,
        grad_hat: torch.Tensor | None = None,
        noise_norms: torch.Tensor | None = None,
        delta_theta: torch.Tensor | None = None,
        best_gen: int | None = None,
        loss_mean: float | None = None,
        loss_best: float | None = None,
        ema_loss: float | None = None,
        fit_std: float | None = None,
        fit_var: float | None = None,
        fit_median: float | None = None,
        gen_best_fit: float | None = None,
        env_loss: float | None = None,
        shift_loss: float | None = None,
        param_loss: float | None = None,
        resid_loss: float | None = None,
        phi_circ_mae_rad: float | None = None,
        phi_circ_rmse_rad: float | None = None,
        fit_min: float | None = None,
        fit_max: float | None = None,
        raw_loss_mean: float | None = None,
        raw_loss_std: float | None = None,
        batch_stats: dict[str, float] | None = None,
    ) -> None:
        if not self.writer:
            return
        step_interval = max(1, int(getattr(self.config, "log_interval_steps", 1) or 1))
        if gen != 1 and gen % step_interval != 0:
            return
        self.writer.add_scalar("debug/step", gen, gen)
        self.writer.add_scalar("fit/avg", avg_fit, gen)
        self.writer.add_scalar("fit/best", best_fit, gen)
        self.writer.add_scalar("train/fit_mean", avg_fit, gen)
        self.writer.add_scalar("train/fit_best_total", best_fit, gen)
        if gen_best_fit is not None:
            self.writer.add_scalar("fit/gen_best", gen_best_fit, gen)
            self.writer.add_scalar("train/fit_best_gen", gen_best_fit, gen)
            self.writer.add_scalar("train/loss_best_gen", -float(gen_best_fit), gen)
        if fit_min is not None:
            self.writer.add_scalar("fit/min", fit_min, gen)
        if fit_max is not None:
            self.writer.add_scalar("fit/max", fit_max, gen)
        if fit_std is not None:
            self.writer.add_scalar("fit/std", fit_std, gen)
            self.writer.add_scalar("train/fit_std", fit_std, gen)
        if fit_var is not None:
            self.writer.add_scalar("fit/var", fit_var, gen)
        if fit_median is not None:
            self.writer.add_scalar("fit/median", fit_median, gen)
        if raw_loss_mean is not None:
            self.writer.add_scalar("fit/raw_loss_mean", raw_loss_mean, gen)
        if raw_loss_std is not None:
            self.writer.add_scalar("fit/raw_loss_std", raw_loss_std, gen)
        self.writer.add_scalar("hyper/sigma", float(self.config.noise_scale), gen)
        self.writer.add_scalar("hyper/alpha", float(self.config.learning_rate), gen)
        self.writer.add_scalar(
            "hyper/max_step_ratio", float(self.config.max_step_ratio), gen
        )
        if val_loss is not None:
            self.writer.add_scalar("val/loss", val_loss, gen)
        if self.best_val_loss < float("inf"):
            self.writer.add_scalar("val/best_loss", self.best_val_loss, gen)
        if loss_mean is not None:
            self.writer.add_scalar("loss/train_mean", loss_mean, gen)
            self.writer.add_scalar("train/loss_mean", loss_mean, gen)
            # Total weighted loss optimized by ES (negative fitness)
            self.writer.add_scalar("loss/total_weighted", loss_mean, gen)
        if loss_best is not None:
            self.writer.add_scalar("loss/best_so_far", loss_best, gen)
        if ema_loss is not None:
            self.writer.add_scalar("loss/train_ema", ema_loss, gen)
        if env_loss is not None:
            self.writer.add_scalar("loss/env", env_loss, gen)
        if shift_loss is not None:
            self.writer.add_scalar("loss/shift", shift_loss, gen)
        if param_loss is not None:
            self.writer.add_scalar("loss/param", param_loss, gen)
        if resid_loss is not None:
            self.writer.add_scalar("loss/resid", resid_loss, gen)
        if phi_circ_mae_rad is not None:
            self.writer.add_scalar("metric/phi_circ_mae_rad", phi_circ_mae_rad, gen)
        if phi_circ_rmse_rad is not None:
            self.writer.add_scalar("metric/phi_circ_rmse_rad", phi_circ_rmse_rad, gen)
        # Debug: head output scales (RMS) to spot drift
        if batch_for_vis is not None:
            xb_vis, yb_vis, _ = self._unpack_batch(batch_for_vis)
            with torch.no_grad():
                preds_dbg = self._predict_batch(xb_vis).float()
            if self.loss_mode == "param5":
                pred_dbg_raw, preds_dbg, _ = split_param5_prediction(
                    preds_dbg,
                    phi_head=self.phi_head,
                    two_component=self.two_component,
                )
                delta = param5_phase_delta(
                    pred_dbg_raw, yb_vis.float(), phi_head=self.phi_head
                )
                self.writer.add_scalar("metric/phi_circ_mae_rad", float(delta.abs().mean().item()), gen)
                self.writer.add_scalar("metric/phi_circ_rmse_rad", float(torch.sqrt(delta.pow(2).mean()).item()), gen)
            if preds_dbg.shape[-1] >= param5_output_dim("angle"):
                p5 = param5_layout("angle")
                log_amp_rms = preds_dbg[:, p5["log_amp"]].float().pow(2).mean().sqrt()
                phi_rms = preds_dbg[:, p5["phi_angle"]].float().pow(2).mean().sqrt()
                log_f0_rms = preds_dbg[:, p5["log_f0"]].float().pow(2).mean().sqrt()
                log_gamma_rms = preds_dbg[:, p5["log_gamma"]].float().pow(2).mean().sqrt()
                t0_rms = preds_dbg[:, p5["t0"]].float().pow(2).mean().sqrt()
                self.writer.add_scalar("debug/head_log_amp_rms", log_amp_rms, gen)
                self.writer.add_scalar("debug/head_phi_rms", phi_rms, gen)
                self.writer.add_scalar("debug/head_log_f0_rms", log_f0_rms, gen)
                self.writer.add_scalar("debug/head_log_gamma_rms", log_gamma_rms, gen)
                self.writer.add_scalar("debug/head_t0_rms", t0_rms, gen)
        if grad_hat is not None:
            self.writer.add_scalar("step/grad_norm", grad_hat.norm().item(), gen)
        if delta_theta is not None:
            dnorm = delta_theta.norm().item()
            tnorm = self.theta.norm().item()
            self.writer.add_scalar("step/dtheta_norm", dnorm, gen)
            self.writer.add_scalar("step/theta_norm", tnorm, gen)
            self.writer.add_scalar(
                "step/step_ratio", dnorm / (tnorm + 1e-8), gen
            )
            if noise_norms is not None:
                self.writer.add_scalar(
                    "step/noise_norm_mean", noise_norms.mean().item(), gen
                )
        if best_gen is not None:
            self.writer.add_scalar("checkpoint/best_gen", best_gen, gen)
        if batch_stats:
            for k, v in batch_stats.items():
                self.writer.add_scalar(f"data/{k}", v, gen)
        if batch_for_vis is not None:
            try:
                self._tb_pred_vs_target(gen, batch_for_vis)
            except Exception as err:
                logging.warning(
                    "Failed to log pred_vs_target plots at gen %04d: %s", gen, err
                )

    def _run_git(self, cmd: list[str]) -> tuple[int, str]:
        try:
            cp = subprocess.run(
                cmd,
                cwd=Path(__file__).resolve().parents[3],
                check=False,
                capture_output=True,
                text=True,
            )
            return int(cp.returncode), str(cp.stdout).strip()
        except Exception:
            return 1, ""

    def _jsonable(self, obj):
        if isinstance(obj, dict):
            return {str(k): self._jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._jsonable(v) for v in obj]
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        return obj

    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._jsonable(payload), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _get_eval_baseline_val_loader(
        self, baseline_es: dict[str, Any] | None
    ) -> DataLoader | None:
        if not isinstance(baseline_es, dict) or not baseline_es:
            return None
        try:
            seed = int(baseline_es.get("seed", self._seed))
        except Exception:
            seed = int(self._seed)
        target_kind = str(baseline_es.get("target_kind", self.loss_mode))
        mat_train = bool(baseline_es.get("materialize_train", False))
        mat_test = bool(baseline_es.get("materialize_test", False))
        mat_chunk = int(baseline_es.get("materialize_chunk", 8192) or 8192)
        bs = int(
            baseline_es.get("train_batch_size", self.config.train_batch_size)
            or self.config.train_batch_size
        )
        key = (seed, target_kind, mat_train, mat_test, mat_chunk, bs)
        if (
            self._eval_baseline_val_loader is not None
            and self._eval_baseline_val_loader_key == key
        ):
            return self._eval_baseline_val_loader

        _, val_loader = make_dataloaders(
            device=self.device,
            batch_size=bs,
            num_workers=0,
            materialize=bool(mat_train or mat_test),
            materialize_train=mat_train,
            materialize_test=mat_test,
            materialize_chunk=mat_chunk,
            outtype=self.outtype,
            target_kind=target_kind,
            rebuild_caches=False,
            seed=seed,
            return_detector_ctx=True,
            train_noise_aug=bool(getattr(self.config, "train_noise_aug", True)),
            train_aug_phase=bool(getattr(self.config, "train_aug_phase", True)),
            train_aug_time=bool(getattr(self.config, "train_aug_time", True)),
            return_k=bool(self.two_component and self.comp2_gating == "oracle"),
            pin_memory=False,
            persistent_workers=False,
        )
        self._eval_baseline_val_loader = val_loader
        self._eval_baseline_val_loader_key = key
        return val_loader

    def _eval_baseline_constraints_for_bundle(self) -> dict[str, Any] | None:
        if self.eval_baseline_dir is None:
            return None
        if self._eval_baseline_constraints is not None:
            return self._eval_baseline_constraints

        bdir = Path(self.eval_baseline_dir)
        metrics = self._read_json(bdir / "metrics.json")
        test = metrics.get("test_eval", {}) if isinstance(metrics.get("test_eval", {}), dict) else {}
        canonical_hash = str(test.get("ids_hash", "")).strip()
        if not canonical_hash:
            raise RuntimeError(
                f"eval_baseline_dir missing test_eval.ids_hash: {bdir / 'metrics.json'}"
            )
        max_batches = int(test.get("max_eval_batches", self.eval_max_eval_batches) or self.eval_max_eval_batches)
        baseline_cfg = self._read_json(bdir / "config_resolved.json")
        baseline_es = (
            baseline_cfg.get("es_config", {})
            if isinstance(baseline_cfg.get("es_config", {}), dict)
            else {}
        )

        ids_payload = self._read_json(bdir / "eval_ids.json")
        ids_block = ids_payload.get("test", {}) if isinstance(ids_payload.get("test", {}), dict) else {}
        eval_ids = ids_block.get("ids", [])
        eval_indices = ids_block.get("indices", [])
        has_ids = isinstance(eval_ids, list) and len(eval_ids) > 0
        has_indices = isinstance(eval_indices, list) and len(eval_indices) > 0
        n_samples_hint = int(ids_block.get("n_samples", len(eval_ids)) or len(eval_ids))
        unique_ids = (
            len({str(v) for v in eval_ids})
            if isinstance(eval_ids, list)
            else 0
        )
        ids_low_entropy = bool(
            has_ids
            and n_samples_hint > 8
            and unique_ids <= max(2, int(0.1 * n_samples_hint))
        )
        if (not has_indices) and (not has_ids or ids_low_entropy):
            from antiglitch.cvnn.eval_bundle import compute_baseline_style_metrics

            old_val_loader = self.val_loader
            try:
                baseline_val = self._get_eval_baseline_val_loader(baseline_es)
                if baseline_val is not None:
                    self.val_loader = baseline_val
                _, t_eval = compute_baseline_style_metrics(
                    self,
                    max_eval_batches=max_batches,
                    include_eval_ids=True,
                )
            finally:
                self.val_loader = old_val_loader
            eval_ids = t_eval.get("eval_ids", [])
            eval_k = t_eval.get("eval_k", [])
            eval_indices = t_eval.get("eval_indices", [])
            has_ids = isinstance(eval_ids, list) and len(eval_ids) > 0
            has_indices = isinstance(eval_indices, list) and len(eval_indices) > 0
            if not has_ids and not has_indices:
                raise RuntimeError(
                    f"Unable to construct eval_ids for baseline parity in {bdir}"
                )
            self._write_json(
                bdir / "eval_ids.json",
                {
                    "test": {
                        "ids": list(eval_ids) if has_ids else [],
                        "k": list(eval_k) if isinstance(eval_k, list) else [],
                        "indices": (
                            [int(v) for v in eval_indices]
                            if has_indices
                            else []
                        ),
                        "ids_hash": str(t_eval.get("ids_hash", "")),
                        "n_samples": int(t_eval.get("n_samples", 0) or 0),
                    }
                },
            )

        self._eval_baseline_constraints = {
            "baseline_dir": str(bdir),
            "ids_hash": canonical_hash,
            "eval_ids_test": [str(v) for v in eval_ids]
            if isinstance(eval_ids, list)
            else [],
            "eval_indices_test": [int(v) for v in eval_indices]
            if isinstance(eval_indices, list)
            else [],
            "max_eval_batches": int(max_batches),
            "baseline_es_config": baseline_es if isinstance(baseline_es, dict) else {},
        }
        return self._eval_baseline_constraints

    def _eval_bundle_env(self) -> dict:
        rc_hash, git_hash = self._run_git(["git", "rev-parse", "HEAD"])
        rc_dirty, _ = self._run_git(["git", "diff", "--quiet"])
        device_count = 0
        device_names: list[str] = []
        try:
            device_count = int(torch.cuda.device_count())
        except Exception:
            device_count = 0
        if device_count > 0:
            for i in range(min(2, device_count)):
                try:
                    device_names.append(str(torch.cuda.get_device_name(i)))
                except Exception as exc:
                    device_names.append(f"<error:{exc}>")
        requested_device = str(getattr(self.config, "device", "cpu"))
        effective_device = str(self.device)
        cuda_diag = {
            "torch_cuda_is_available": bool(torch.cuda.is_available()),
            "torch_version_cuda": str(torch.version.cuda),
            "torch_cudnn_enabled": bool(torch.backends.cudnn.enabled),
            "cuda_device_count": int(device_count),
            "cuda_device_names": device_names,
        }
        return {
            "git_commit": git_hash if rc_hash == 0 else None,
            "git_dirty": bool(rc_dirty != 0),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "command_line": "python " + " ".join(shlex.quote(a) for a in sys.argv),
            "requested_device": requested_device,
            "effective_device": effective_device,
            "cuda_diagnostics": cuda_diag,
        }

    def _evaluate_bundle_metrics(
        self,
        *,
        max_eval_batches: int | None = None,
        eval_ids_test: list[str] | None = None,
        eval_indices_test: list[int] | None = None,
    ) -> tuple[dict, dict]:
        from antiglitch.cvnn.eval_bundle import compute_baseline_style_metrics

        return compute_baseline_style_metrics(
            self,
            max_eval_batches=int(
                self.eval_max_eval_batches
                if max_eval_batches is None
                else max_eval_batches
            ),
            include_eval_ids=True,
            eval_ids_test=eval_ids_test,
            eval_indices_test=eval_indices_test,
        )

    def _log_eval_metrics(self, gen: int, train_metrics: dict, test_metrics: dict) -> None:
        if not self.writer:
            return

        def _scalar_subset(src: dict) -> dict[str, float]:
            out: dict[str, float] = {}
            for k in (
                "residual_energy_psd",
                "frac_nonfinite_h",
                "frac_nonfinite_resid",
                "frac_nonfinite_psd",
                "fit_std",
                "phi_circ_mae_rad",
                "phi_circ_rmse_rad",
                "param_rmse_mean",
                "param_score_mean",
            ):
                v = src.get(k)
                if isinstance(v, (int, float)):
                    out[k] = float(v)
            class_vals = []
            nonkoi = []
            for k in (0, 1, 2, 3):
                vk = src.get(f"residual_energy_psd_k{k}")
                if isinstance(vk, (int, float)):
                    out[f"residual_energy_psd_k{k}"] = float(vk)
                    class_vals.append(float(vk))
                    if k in (0, 2, 3):
                        nonkoi.append(float(vk))
                prm_k = src.get(f"param_rmse_mean_k{k}")
                if isinstance(prm_k, (int, float)):
                    out[f"param_rmse_mean_k{k}"] = float(prm_k)
                psc_k = src.get(f"param_score_mean_k{k}")
                if isinstance(psc_k, (int, float)):
                    out[f"param_score_mean_k{k}"] = float(psc_k)
            if class_vals:
                out["residual_energy_psd_worstclass"] = max(class_vals)
                out["worstclass"] = out["residual_energy_psd_worstclass"]
            if nonkoi:
                out["residual_energy_psd_nonkoi_max"] = max(nonkoi)
                out["nonkoi_max"] = out["residual_energy_psd_nonkoi_max"]
            if "residual_energy_psd" in out:
                out["global"] = out["residual_energy_psd"]
            return out

        self.writer.log_scalars(_scalar_subset(train_metrics), step=gen, prefix="eval/train")
        self.writer.log_scalars(_scalar_subset(test_metrics), step=gen, prefix="eval/test")
        self.writer.flush()

    def _append_eval_history(
        self,
        gen: int,
        split: str,
        metrics: dict,
        *,
        fit_best_total: float | None = None,
        fit_best_gen: float | None = None,
    ) -> None:
        outdir = self.eval_bundle_outdir
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / "eval_history.csv"
        class_vals = [
            float(metrics.get(f"residual_energy_psd_k{k}", float("nan"))) for k in (0, 1, 2, 3)
        ]
        finite_class = [v for v in class_vals if math.isfinite(v)]
        nonkoi_vals = [class_vals[k] for k in (0, 2, 3) if math.isfinite(class_vals[k])]
        row = {
            "gen": int(gen),
            "split": str(split),
            "fit_best_total": (
                float(fit_best_total)
                if fit_best_total is not None and math.isfinite(float(fit_best_total))
                else float("nan")
            ),
            "fit_best_gen": (
                float(fit_best_gen)
                if fit_best_gen is not None and math.isfinite(float(fit_best_gen))
                else float("nan")
            ),
            "residual_energy_psd": float(metrics.get("residual_energy_psd", float("nan"))),
            "residual_energy_psd_k0": class_vals[0],
            "residual_energy_psd_k1": class_vals[1],
            "residual_energy_psd_k2": class_vals[2],
            "residual_energy_psd_k3": class_vals[3],
            "worstclass": float(max(finite_class)) if finite_class else float("nan"),
            "nonkoi_max": float(max(nonkoi_vals)) if nonkoi_vals else float("nan"),
            "phi_circ_mae_rad": float(metrics.get("phi_circ_mae_rad", float("nan"))),
            "param_rmse_mean": float(metrics.get("param_rmse_mean", float("nan"))),
            "param_rmse_mean_k0": float(metrics.get("param_rmse_mean_k0", float("nan"))),
            "param_rmse_mean_k1": float(metrics.get("param_rmse_mean_k1", float("nan"))),
            "param_rmse_mean_k2": float(metrics.get("param_rmse_mean_k2", float("nan"))),
            "param_rmse_mean_k3": float(metrics.get("param_rmse_mean_k3", float("nan"))),
            "param_score_mean": float(metrics.get("param_score_mean", float("nan"))),
            "param_score_mean_k0": float(metrics.get("param_score_mean_k0", float("nan"))),
            "param_score_mean_k1": float(metrics.get("param_score_mean_k1", float("nan"))),
            "param_score_mean_k2": float(metrics.get("param_score_mean_k2", float("nan"))),
            "param_score_mean_k3": float(metrics.get("param_score_mean_k3", float("nan"))),
        }
        fields = list(row.keys())
        write_header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                w.writeheader()
            w.writerow(row)

    def _run_eval_bundle(self, gen: int, reason: str) -> None:
        if not self.eval_bundle_enabled:
            return
        outdir = self.eval_bundle_outdir
        outdir.mkdir(parents=True, exist_ok=True)

        use_best = self.theta_best is not None and self.theta_best.numel() == self.theta.numel()
        theta_orig = self.theta.clone()
        old_train_loader = self.train_loader
        old_val_loader = self.val_loader
        old_train_iter = self._train_iter
        plots_saved = 0
        try:
            if use_best:
                self.theta = self.theta_best.clone()
                if not self.vectorized_eval:
                    unflatten_model_parameters(self.model, self.theta, self.meta)

            override_train = self.eval_materialize_train is not None
            override_test = self.eval_materialize_test is not None
            requested_train = bool(getattr(self.config, "materialize_train", False))
            requested_test = bool(getattr(self.config, "materialize_test", False))
            if override_train:
                requested_train = bool(self.eval_materialize_train)
            if override_test:
                requested_test = bool(self.eval_materialize_test)

            if (
                (override_train or override_test)
                and (
                    requested_train != bool(getattr(self.config, "materialize_train", False))
                    or requested_test != bool(getattr(self.config, "materialize_test", False))
                )
            ):
                train_loader, val_loader = make_dataloaders(
                    device=self.device,
                    batch_size=self.config.train_batch_size,
                    num_workers=self.config.num_workers,
                    materialize=bool(requested_train or requested_test),
                    materialize_train=requested_train,
                    materialize_test=requested_test,
                    materialize_chunk=int(getattr(self.config, "materialize_chunk", 8192)),
                    outtype=self.outtype,
                    target_kind=self.loss_mode,
                    rebuild_caches=bool(getattr(self.config, "rebuild_caches", False)),
                    seed=self._seed,
                    return_detector_ctx=True,
                    train_noise_aug=bool(getattr(self.config, "train_noise_aug", True)),
                    train_aug_phase=bool(getattr(self.config, "train_aug_phase", True)),
                    train_aug_time=bool(getattr(self.config, "train_aug_time", True)),
                    return_k=bool(self.two_component and self.comp2_gating == "oracle"),
                    pin_memory=bool(self.device.type == "cuda" and self.config.num_workers > 0),
                    persistent_workers=False,
                )
                self.train_loader = train_loader
                self.val_loader = val_loader
                self._train_iter = infinite_loader(train_loader)

            baseline_constraints = self._eval_baseline_constraints_for_bundle()
            enforced_ids = (
                list(baseline_constraints.get("eval_ids_test", []))
                if baseline_constraints
                else None
            )
            enforced_indices = (
                list(baseline_constraints.get("eval_indices_test", []))
                if baseline_constraints
                else None
            )
            baseline_es = (
                baseline_constraints.get("baseline_es_config", {})
                if baseline_constraints
                else {}
            )
            if baseline_constraints:
                baseline_val = self._get_eval_baseline_val_loader(
                    baseline_es if isinstance(baseline_es, dict) else {}
                )
                if baseline_val is not None:
                    self.val_loader = baseline_val
            eval_batches_used = (
                int(baseline_constraints.get("max_eval_batches", self.eval_max_eval_batches))
                if baseline_constraints
                else int(self.eval_max_eval_batches)
            )
            train_metrics, test_metrics = self._evaluate_bundle_metrics(
                max_eval_batches=eval_batches_used,
                eval_ids_test=enforced_ids,
                eval_indices_test=enforced_indices,
            )
            if baseline_constraints:
                expected_hash = str(baseline_constraints.get("ids_hash", "")).strip()
                actual_hash = str(test_metrics.get("ids_hash", "")).strip()
                if expected_hash and actual_hash != expected_hash:
                    raise RuntimeError(
                        "eval_baseline_dir ids_hash mismatch: "
                        f"expected={expected_hash} actual={actual_hash} "
                        f"baseline_dir={baseline_constraints.get('baseline_dir')}"
                    )
            if self.eval_num_plots > 0:
                try:
                    from scripts.evaluate_baseline import _save_plots

                    plots_saved = int(
                        _save_plots(
                            self,
                            outdir=outdir,
                            split="test",
                            num_plots=int(self.eval_num_plots),
                            max_eval_batches=int(eval_batches_used),
                        )
                    )
                except Exception as err:
                    logging.warning("Eval bundle plot generation failed: %s", err)

            train_eval_ids = train_metrics.pop("eval_ids", None)
            test_eval_ids = test_metrics.pop("eval_ids", None)
            train_eval_k = train_metrics.pop("eval_k", None)
            test_eval_k = test_metrics.pop("eval_k", None)
            train_eval_indices = train_metrics.pop("eval_indices", None)
            test_eval_indices = test_metrics.pop("eval_indices", None)
            eval_ids_payload = {
                "train": {
                    "ids": train_eval_ids if isinstance(train_eval_ids, list) else [],
                    "k": train_eval_k if isinstance(train_eval_k, list) else [],
                    "indices": (
                        [int(v) for v in train_eval_indices]
                        if isinstance(train_eval_indices, list)
                        else []
                    ),
                    "ids_hash": str(train_metrics.get("ids_hash", "")),
                    "n_samples": int(train_metrics.get("n_samples", 0) or 0),
                },
                "test": {
                    "ids": test_eval_ids if isinstance(test_eval_ids, list) else [],
                    "k": test_eval_k if isinstance(test_eval_k, list) else [],
                    "indices": (
                        [int(v) for v in test_eval_indices]
                        if isinstance(test_eval_indices, list)
                        else []
                    ),
                    "ids_hash": str(test_metrics.get("ids_hash", "")),
                    "n_samples": int(test_metrics.get("n_samples", 0) or 0),
                },
            }

            metrics_payload = {
                "train_eval": train_metrics,
                "test_eval": test_metrics,
                "plots_saved": int(plots_saved),
                "eval_gen": int(gen),
                "eval_reason": str(reason),
            }
            cfg_payload = {
                "es_config": asdict(self.config),
                "derived": {
                    "run_name": str(self.run_name),
                    "log_path": str(self.log_path),
                    "eval_gen": int(gen),
                    "eval_reason": str(reason),
                    "used_best_theta": bool(use_best),
                    "fixed_eval_batches": bool(self.fixed_eval_batches),
                    "fixed_eval_batches_n": (
                        int(self.fixed_eval_batches_n)
                        if self.fixed_eval_batches_n is not None
                        else None
                    ),
                    "eval_batches_hash": self.eval_batches_hash,
                    "eval_batches_n": int(self.eval_batches_n),
                    "eval_batches_size": int(self.eval_batches_size),
                    "select_best_by": str(self.select_best_by),
                    "requested_device": str(getattr(self.config, "device", "cpu")),
                    "effective_device": str(self.device),
                    "eval_baseline_dir": (
                        str(self.eval_baseline_dir) if self.eval_baseline_dir else None
                    ),
                    "eval_baseline_ids_hash_expected": (
                        str(baseline_constraints.get("ids_hash"))
                        if baseline_constraints
                        else None
                    ),
                    "eval_baseline_ids_hash_actual": str(test_metrics.get("ids_hash", "")),
                },
            }
            env_payload = self._eval_bundle_env()
            cfg_payload["derived"]["git_commit"] = env_payload.get("git_commit")
            self._write_json(outdir / "metrics.json", metrics_payload)
            self._write_json(outdir / "config_resolved.json", cfg_payload)
            self._write_json(outdir / "env.json", env_payload)
            self._write_json(outdir / "eval_ids.json", eval_ids_payload)
            self._append_eval_history(
                gen,
                "train",
                train_metrics,
                fit_best_total=self._fit_best_total_latest,
                fit_best_gen=self._fit_best_gen_latest,
            )
            self._append_eval_history(
                gen,
                "test",
                test_metrics,
                fit_best_total=self._fit_best_total_latest,
                fit_best_gen=self._fit_best_gen_latest,
            )
            best_by_eval = select_best_eval_row_from_history(
                outdir / "eval_history.csv", self.select_best_by
            )
            if best_by_eval is not None:
                write_best_by_eval_json(outdir, self.select_best_by, best_by_eval)
                best_gen_eval = int(_safe_float(best_by_eval.get("gen")))
                if best_gen_eval == int(gen) and self._best_by_eval_gen_written != best_gen_eval:
                    best_ckpt = outdir / "checkpoint" / "es_cvnn_best_by_eval.pt"
                    self._save_ckpt_to(
                        best_ckpt,
                        gen=int(gen),
                        best_fitness=float(self._fit_best_total_latest)
                        if math.isfinite(self._fit_best_total_latest)
                        else float("-inf"),
                        best_val_loss=self.best_val_loss,
                    )
                    self._best_by_eval_gen_written = best_gen_eval
            self._log_eval_metrics(gen, train_metrics, test_metrics)
            self._last_eval_bundle_gen = int(gen)

            ckpt_src = Path(str(getattr(self.config, "ckpt_path", "") or "")).resolve()
            if ckpt_src.exists():
                ckpt_dst_dir = outdir / "checkpoint"
                ckpt_dst_dir.mkdir(parents=True, exist_ok=True)
                ckpt_dst = ckpt_dst_dir / ckpt_src.name
                if ckpt_src != ckpt_dst:
                    shutil.copy2(ckpt_src, ckpt_dst)

            if self.wandb_artifacts and self.writer and self.writer.backend == "wandb":
                ckpt_path = Path(self.config.ckpt_path)
                if ckpt_path.exists():
                    self.writer.log_artifact(
                        ckpt_path, name="es_checkpoint", artifact_type="model"
                    )
                self.writer.log_artifact(
                    outdir, name="eval_bundle", artifact_type="evaluation"
                )
        except Exception as err:
            msg = str(err)
            if "eval_baseline_dir ids_hash mismatch" in msg:
                raise
            logging.warning("Eval bundle failed at gen %04d: %s", gen, err)
        finally:
            self.train_loader = old_train_loader
            self.val_loader = old_val_loader
            self._train_iter = old_train_iter
            self.theta = theta_orig
            if not self.vectorized_eval:
                unflatten_model_parameters(self.model, self.theta, self.meta)

    def _maybe_periodic_eval_bundle(self, gen: int) -> None:
        if not self.eval_bundle_enabled or self.eval_bundle_every <= 0:
            return
        if gen % self.eval_bundle_every != 0:
            return
        self._run_eval_bundle(gen, reason="periodic")

    def _maybe_final_eval_bundle(self, gen: int) -> None:
        if not self.eval_bundle_enabled:
            return
        if self._last_eval_bundle_gen == int(gen):
            return
        self._run_eval_bundle(gen, reason="final")

    # ---------- training loop ----------
    def train(self) -> None:
        best_fitness = self.prev_best_fitness
        best_gen = self.start_gen
        last_gen = self.start_gen
        patience = 20
        since_best = 0
        if self.start_gen >= self.config.generations:
            logging.info(
                "Checkpoint already at generation %d >= total %d; nothing to do",
                self.start_gen,
                self.config.generations,
            )
            self._close_profiler()
            return
        try:
            for gen in range(self.start_gen + 1, self.config.generations + 1):
                last_gen = gen
                stop_after_log = False
                self._current_gen = gen
                t0 = time.perf_counter()
                num_batches = (
                    self.config.eval_batches_per_member
                    if not (
                        self.config.eval_batches_per_member_val
                        and gen % self.config.val_interval == 0
                    )
                    else self.config.eval_batches_per_member_val
                )
                shared_batches = self._shared_batches_for_gen(num_batches)
                physics_ctx = self._physics_ctx_for_gen(gen)

                use_lora = isinstance(self.model, GlitchParamEncoderLoRA)
                use_fast_lora = use_lora and getattr(
                    self.model, "use_fast_lora_conv", False
                )

                # Unified sampling so vectorized and non-vectorized runs draw identical A/B with the same seed.
                # Use fast (expanded) sampler whenever using LoRA, so the same factors can be reused across modes.
                if use_fast_lora:
                    A_stack, B_stack = sample_low_rank_outer_noise_per_member_fast(
                        self.meta,
                        self.config.rank,
                        self.config.population_size,
                        device=self.noise_device,
                        generator=self._noise_gen,
                    )
                else:
                    A_stack, B_stack = sample_low_rank_outer_noise_per_member(
                        self.meta,
                        self.config.rank,
                        self.config.population_size,
                        device=self.noise_device,
                        generator=self._noise_gen,
                    )

                # move to theta device if needed (covers fast and standard paths)
                keep_on_noise_dev = use_fast_lora and self.vectorized_eval
                if A_stack and A_stack[0].device != self.theta.device and not keep_on_noise_dev:
                    A_stack = [a.to(self.theta.device) for a in A_stack]
                    B_stack = [b.to(self.theta.device) for b in B_stack]

                # Validate factor lists align with meta to avoid silent skips downstream.
                if len(A_stack) != len(self.meta) or len(B_stack) != len(self.meta):
                    raise RuntimeError(
                        f"Sampled factor list length mismatch: got {len(A_stack)} A/B pairs for {len(self.meta)} params"
                    )
                for (A_param, B_param, m) in zip(A_stack, B_stack, self.meta):
                    out_std = m.shape[0]
                    out_exp = 2 * out_std if (m.is_complex and len(m.shape) in (3, 4)) else out_std
                    in_expected = _matrix_dims_with_complex(m)[1]

                    valid_normal = (A_param.shape[1] in (out_std, out_exp)) and (B_param.shape[1] == in_expected)
                    swapped_ok = (A_param.shape[1] == in_expected) and (B_param.shape[1] in (out_std, out_exp))

                    if not (valid_normal or swapped_ok):
                        raise RuntimeError(
                            f"Factor shape mismatch for param {m.shape}: "
                            f"A shape {A_param.shape}, B shape {B_param.shape}, "
                            f"expected A rows in {{{out_std}, {out_exp}}}, B rows {in_expected} "
                            f"(or swapped)."
                        )

                member_seeds = torch.randint(
                    0,
                    2**31 - 1,
                    (self.config.population_size,),
                    device="cpu",
                    dtype=torch.int64,
                    generator=self._seed_gen if self._seed is not None else None,
                ).tolist()

                with torch.no_grad():
                    fitness_tensor = None
                if self.vectorized_eval and not use_lora:
                    fitness_tensor = self._evaluate_population_vectorized(
                        A_stack, B_stack, shared_batches, physics_ctx
                    )
                elif (
                        self.vectorized_eval
                        and use_fast_lora
                        and A_stack is not None
                        and B_stack is not None
                    ):
                        fitness_tensor = self._evaluate_population_vectorized_fast_lora(
                            A_stack, B_stack, shared_batches, physics_ctx
                        )
                if fitness_tensor is None:
                    fitness_list = []
                    reuse_stack = A_stack is not None and B_stack is not None
                    for i in range(self.config.population_size):
                        # A_stack/B_stack are provided when vectorized eval was planned
                        # (e.g., fast LoRA path) but we fell back to per-member eval.
                        if reuse_stack:
                            A_member = [a[i] for a in A_stack]
                            B_member = [b[i] for b in B_stack]
                            if A_member and A_member[0].device != self.theta.device:
                                A_member = [a.to(self.theta.device) for a in A_member]
                                B_member = [b.to(self.theta.device) for b in B_member]
                        else:
                            assert member_seeds is not None
                            A_member, B_member = self._sample_member_AB_list(
                                member_seeds[i]
                            )
                        fit_i = self._evaluate_candidate(
                            A_member, B_member, shared_batches, physics_ctx
                        )
                        fitness_list.append(fit_i)
                    f_t = torch.tensor(fitness_list, device=self.theta.device)
                else:
                    f_t = fitness_tensor.to(self.theta.device)
                f_raw = f_t.clone()
                f_t = torch.nan_to_num(f_t, nan=-1e6, posinf=-1e6, neginf=-1e6)
                raw_loss = -f_t
                raw_loss_min = float(raw_loss.min().item())
                raw_loss_max = float(raw_loss.max().item())
                raw_loss_mean = float(raw_loss.mean().item())
                raw_loss_std = float(raw_loss.std(unbiased=False).item())
                raw_fit_std = float(f_t.std(unbiased=False).item())
                raw_nonfinite = int((~torch.isfinite(f_raw)).sum().item())
                n_penalty = int((f_t <= -1e6 + 1e-6).sum().item())
                fit_degenerate = bool(
                    torch.any(f_t <= -1e6 + 1e-6).item()
                    or torch.var(f_t, unbiased=False) < 1e-12
                )

                if fit_degenerate:
                    finite = torch.isfinite(f_t)
                    n = f_t.numel()
                    n_bad = int((~finite).sum().item())
                    n_clamped = int((f_t <= -1e6 + 1e-6).sum().item())
                    logging.info(
                        "Fitness degenerate at gen %04d: var=%.3e | min=%.4f max=%.4f "
                        "| clamped=%d/%d | nonfinite=%d",
                        gen,
                        float(torch.var(f_t, unbiased=False)),
                        float(f_t.min()),
                        float(f_t.max()),
                        n_clamped,
                        n,
                        n_bad,
                    )

                if self.writer:
                    self.writer.add_scalar("debug/gen", gen, gen)
                    self.writer.add_scalar("debug/fit_mean_raw", f_t.mean().item(), gen)
                    self.writer.flush()

                # fitness shaping (default: raw per-paper Eq.74)
                if self.config.fitness_shaping == "antithetic_sign":
                    f_weight = torch.zeros_like(f_t)
                    half = self.config.population_size // 2
                    for i in range(half):
                        diff = f_t[i] - f_t[i + half]
                        s = torch.sign(diff)
                        f_weight[i] = s
                        f_weight[i + half] = -s
                    if self.config.population_size % 2 != 0:
                        f_weight[-1] = 0.0
                elif self.config.fitness_shaping == "zscore":
                    f_center = f_t - f_t.mean()
                    f_std = f_t.std(unbiased=False) + 1e-8
                    f_weight = torch.clamp(f_center / f_std, -3.0, 3.0)
                else:  # "raw" (paper Eq.74)
                    f_weight = f_t

                best_idx = int(torch.argmax(f_t))
                best_this_gen = float(f_t[best_idx])
                shaped_min = float(f_weight.min().item())
                shaped_max = float(f_weight.max().item())
                shaped_mean = float(f_weight.mean().item())
                shaped_std = float(f_weight.std(unbiased=False).item())

                if (
                    self.vectorized_eval
                    and A_stack is not None
                    and B_stack is not None
                    and not use_lora
                ):
                    grad_parts: list[torch.Tensor] = []
                    delta_best_parts: list[torch.Tensor] = []
                    noise_norms_sq = torch.zeros(
                        self.config.population_size, device=self.theta.device
                    )
                    for A_param, B_param in zip(A_stack, B_stack):
                        # weighted sum over population: sum_i f_i * (A_i B_i^T)
                        param_rank = A_param.shape[-1]
                        weighted_delta = torch.einsum(
                            "p,por,pir->oi", f_weight, A_param, B_param
                        ) / math.sqrt(param_rank)
                        grad_parts.append(weighted_delta.reshape(-1))

                        # best member delta (for checkpointing best theta)
                        delta_best = torch.einsum(
                            "or,ir->oi",
                            A_param[best_idx],
                            B_param[best_idx],
                        ) / math.sqrt(param_rank)
                        delta_best_parts.append(delta_best.reshape(-1))

                        # noise norm per member: ||A B^T||_F via Gram matrices
                        gramA = torch.einsum("por,poq->prq", A_param, A_param)
                        gramB = torch.einsum("pir,piq->prq", B_param, B_param)
                        noise_norms_sq += torch.einsum("prq,prq->p", gramA, gramB) / (
                            param_rank
                        )

                    grad_hat = torch.cat(grad_parts) / (
                        self.config.population_size * self.config.noise_scale
                    )
                    delta_best_flat = torch.cat(delta_best_parts, dim=0)
                    best_theta_candidate = (
                        self.theta + self.config.noise_scale * delta_best_flat
                    )
                    noise_norms = torch.sqrt(noise_norms_sq)
                elif (
                    self.vectorized_eval
                    and use_fast_lora
                    and A_stack is not None
                    and B_stack is not None
                ):
                    delta_flat_all = self._outer_noise_flat(A_stack, B_stack).to(self.theta.device)
                    delta_best_flat = delta_flat_all[best_idx]
                    grad_hat = (f_weight.unsqueeze(1) * delta_flat_all).sum(dim=0) / (
                        self.config.population_size * self.config.noise_scale
                    )
                    best_theta_candidate = (
                        self.theta + self.config.noise_scale * delta_best_flat
                    )
                    noise_norms = delta_flat_all.norm(dim=1)
                else:
                    grad_accum = torch.zeros_like(self.theta)
                    noise_norms = torch.empty(
                        self.config.population_size, device=self.theta.device
                    )
                    best_theta_candidate = None
                    reuse_stack = A_stack is not None and B_stack is not None
                    for i in range(self.config.population_size):
                        if reuse_stack:
                            A_member = [a[i] for a in A_stack]
                            B_member = [b[i] for b in B_stack]
                            if A_member and A_member[0].device != self.theta.device:
                                A_member = [a.to(self.theta.device) for a in A_member]
                                B_member = [b.to(self.theta.device) for b in B_member]
                        else:
                            assert member_seeds is not None
                            A_member, B_member = self._sample_member_AB_list(
                                member_seeds[i]
                            )
                        noise_vec = self._outer_noise_flat(A_member, B_member)
                        grad_accum += f_weight[i] * noise_vec
                        noise_norms[i] = noise_vec.norm()
                        if i == best_idx:
                            best_theta_candidate = (
                                self.theta + self.config.noise_scale * noise_vec
                            )
                    grad_hat = grad_accum / (
                        self.config.population_size * self.config.noise_scale
                    )

                noise_norm_mean = float(noise_norms.mean().item())
                noise_norm_std = float(noise_norms.std(unbiased=False).item())
                noise_norm_min = float(noise_norms.min().item())
                noise_norm_max = float(noise_norms.max().item())
                param_sig_vals: list[float] = []
                probe_members = min(int(self.config.population_size), 4)
                for i in range(probe_members):
                    Ai = [a[i] for a in A_stack]
                    Bi = [b[i] for b in B_stack]
                    param_sig_vals.append(self._member_theta_signature(Ai, Bi))
                if param_sig_vals:
                    param_sig_t = torch.tensor(param_sig_vals, dtype=torch.float32)
                    param_sig_mean = float(param_sig_t.mean().item())
                    param_sig_std = float(param_sig_t.std(unbiased=False).item())
                    param_sig_min = float(param_sig_t.min().item())
                    param_sig_max = float(param_sig_t.max().item())
                else:
                    param_sig_mean = 0.0
                    param_sig_std = 0.0
                    param_sig_min = 0.0
                    param_sig_max = 0.0

                self.last_gen_fit_diag = {
                    "gen": int(gen),
                    "raw_loss_min": raw_loss_min,
                    "raw_loss_max": raw_loss_max,
                    "raw_loss_mean": raw_loss_mean,
                    "raw_loss_std": raw_loss_std,
                    "raw_fit_std": raw_fit_std,
                    "shaped_fit_min": shaped_min,
                    "shaped_fit_max": shaped_max,
                    "shaped_fit_mean": shaped_mean,
                    "shaped_fit_std": shaped_std,
                    "count_invalid_members": int(raw_nonfinite),
                    "count_penalty_members": int(n_penalty),
                    "sigma": float(self.config.noise_scale),
                    "noise_norm_mean": noise_norm_mean,
                    "noise_norm_std": noise_norm_std,
                    "noise_norm_min": noise_norm_min,
                    "noise_norm_max": noise_norm_max,
                    "param_sig_mean": param_sig_mean,
                    "param_sig_std": param_sig_std,
                    "param_sig_min": param_sig_min,
                    "param_sig_max": param_sig_max,
                    "fixed_eval_batches": int(bool(self.fixed_eval_batches)),
                    "eval_batches_n": int(num_batches),
                }
                if self.fixed_eval_batches and self.eval_batches_hash:
                    self.last_gen_fit_diag["eval_batches_hash"] = self.eval_batches_hash
                if fit_degenerate:
                    logging.warning(
                        "Flat-fit diag gen %04d | raw_loss[min=%.4e max=%.4e mean=%.4e std=%.4e] "
                        "| shaped_fit[min=%.4e max=%.4e mean=%.4e std=%.4e] "
                        "| invalid=%d penalty=%d sigma=%.3e "
                        "| noise_norm[min=%.3e max=%.3e mean=%.3e std=%.3e] "
                        "| param_sig[min=%.3e max=%.3e mean=%.3e std=%.3e]",
                        gen,
                        raw_loss_min,
                        raw_loss_max,
                        raw_loss_mean,
                        raw_loss_std,
                        shaped_min,
                        shaped_max,
                        shaped_mean,
                        shaped_std,
                        raw_nonfinite,
                        n_penalty,
                        float(self.config.noise_scale),
                        noise_norm_min,
                        noise_norm_max,
                        noise_norm_mean,
                        noise_norm_std,
                        param_sig_min,
                        param_sig_max,
                        param_sig_mean,
                        param_sig_std,
                    )

                if best_this_gen > best_fitness and best_theta_candidate is not None:
                    best_fitness = best_this_gen
                    self.theta_best = best_theta_candidate.clone()
                    best_gen = gen

                delta_theta = (
                    self.config.learning_rate * grad_hat
                    if not self.config.use_adam
                    else self._adam_update(grad_hat, gen)
                )

                max_step_ratio = self.config.max_step_ratio
                theta_norm = self.theta.norm()
                step_norm = delta_theta.norm()
                if step_norm > max_step_ratio * theta_norm:
                    delta_theta = delta_theta * (
                        max_step_ratio * theta_norm / (step_norm + 1e-8)
                    )

                with self._nvtx_range("step/update"):
                    self.theta += delta_theta
                    if (
                        not self.vectorized_eval
                    ):  # avoid in-place param writes under vmap
                        unflatten_model_parameters(self.model, self.theta, self.meta)

                avg_fit = float(f_t.mean())
                gen_best_fit = float(f_t.max())
                fit_std = float(f_t.std())
                fit_var = float(f_t.var(unbiased=False))
                fit_median = float(f_t.median())
                best_fitness = max(best_fitness, gen_best_fit)
                self._fit_best_total_latest = float(best_fitness)
                self._fit_best_gen_latest = float(gen_best_fit)
                if gen_best_fit > self.prev_best_fitness + 1e-4:
                    self._since_fit_improve = 0
                    self.prev_best_fitness = gen_best_fit
                else:
                    self._since_fit_improve += 1

                if self.config.sigma_decay < 1.0:
                    self.config.noise_scale = max(
                        self.config.sigma_min,
                        self.config.noise_scale * self.config.sigma_decay,
                    )
                if (
                    self._since_fit_improve >= self.config.auto_sigma_patience
                    and fit_var is not None
                    and fit_var > self.config.auto_var_thresh
                ):
                    old_sigma = self.config.noise_scale
                    old_lr = self.config.learning_rate
                    self.config.noise_scale = max(
                        self.config.sigma_min,
                        self.config.noise_scale * self.config.auto_sigma_factor,
                    )
                    self.config.learning_rate = (
                        self.config.learning_rate * self.config.auto_lr_factor
                    )
                    self._since_fit_improve = 0
                    logging.info(
                        "Auto-damped: sigma %.4e->%.4e | lr %.3e->%.3e (fit_var=%.4f)",
                        old_sigma,
                        self.config.noise_scale,
                        old_lr,
                        self.config.learning_rate,
                        fit_var,
                    )

                iter_time = time.perf_counter() - t0

                loss_mean = -avg_fit
                loss_best = -best_fitness
                if self.ema_loss is None:
                    self.ema_loss = loss_mean
                else:
                    self.ema_loss = 0.9 * self.ema_loss + 0.1 * loss_mean

                env_loss, shift_loss, phi_mae, phi_rmse = self._loss_components(
                    shared_batches
                )

                if gen % self.config.log_interval == 0 or gen == 1:
                    loss_best_gen = -float(gen_best_fit)
                    log_parts = [
                        f"[gen {gen:04d}]",
                        f"loss_mean={loss_mean:.4f}",
                        f"loss_best_gen={loss_best_gen:.4f}",
                        f"loss_ema={self.ema_loss:.4f}",
                        f"fit_mean={avg_fit:.4f}",
                        f"fit_std={fit_std:.4f}",
                        f"fit_var={fit_var:.4f}",
                        f"fit_med={fit_median:.4f}",
                        f"fit_best_gen={gen_best_fit:.4f}",
                        f"fit_best_total={best_fitness:.4f}",
                        f"dtheta_norm={delta_theta.norm().item():.3e}",
                        f"sigma={self.config.noise_scale:.4f}",
                        f"time={iter_time:.2f}s",
                    ]
                    if bool(getattr(self.config, "print_best_only", False)):
                        log_parts = [
                            f"[gen {gen:04d}]",
                            f"BEST fit_best_total={best_fitness:.4f}",
                            f"fit_best_gen={gen_best_fit:.4f}",
                            f"loss_best_gen={loss_best_gen:.4f}",
                            f"fit_mean={avg_fit:.4f}",
                            f"fit_std={fit_std:.4f}",
                            f"loss_mean={loss_mean:.4f}",
                            f"sigma={self.config.noise_scale:.4f}",
                            f"time={iter_time:.2f}s",
                        ]
                    if env_loss is not None and shift_loss is not None:
                        log_parts.append(f"loss_env={env_loss:.4f}")
                        log_parts.append(f"loss_shift={shift_loss:.4f}")
                    if phi_mae is not None and phi_rmse is not None:
                        log_parts.append(f"phi_mae={phi_mae:.4f}rad")
                        log_parts.append(f"phi_rmse={phi_rmse:.4f}rad")
                    logging.info(" | ".join(log_parts))

                val_loss = None
                if self.val_loader is not None and (
                    gen % self.config.val_interval == 0
                ):
                    val_loss = self._evaluate_val()
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        best_gen = gen
                        since_best = 0
                    else:
                        since_best += 1

                if since_best >= patience:
                    logging.info(
                        "Early stopping at gen %04d (no val improvement for %d checks)",
                        gen,
                        since_best,
                    )
                    self._save_ckpt(gen, best_fitness, self.best_val_loss)
                    stop_after_log = True

                vis_batch = shared_batches[0] if shared_batches else None
                batch_stats = self._batch_stats(vis_batch) if vis_batch is not None else None
                param_loss = resid_loss = None
                phi_circ_mae = phi_circ_rmse = None
                physics_ctx_now = self._physics_ctx_for_gen(gen)
                if (
                    self.use_physics_residual
                    and physics_ctx_now
                    and vis_batch is not None
                ):
                    xb_vis, yb_vis, kb_vis = self._unpack_batch(vis_batch)
                    with torch.no_grad():
                        _, comps = compute_loss(
                            self._predict_batch(xb_vis),
                            yb_vis,
                            self.loss_mode,
                            x=xb_vis,
                            physics_ctx=self._batch_physics(physics_ctx_now),
                            objective=self.objective,
                            phi_head=self.phi_head,
                            k_label=self._k_for_loss(kb_vis),
                            two_component=self.two_component,
                            comp2_gating=self.comp2_gating,
                            lambda_comp2=self.lambda_comp2,
                            basis_mode=self.basis_mode,
                            basis_size=self.basis_size,
                            param_loss_type=self.param_loss_type,
                            predict_uncertainty=self.predict_uncertainty,
                            nll_distribution=self.nll_distribution,
                            uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                            uncertainty_log_std_min=self.uncertainty_log_std_min,
                            uncertainty_log_std_max=self.uncertainty_log_std_max,
                            uncertainty_include_phase=self.uncertainty_include_phase,
                            return_components=True,
                        )
                    if comps:
                        param_loss = (
                            float(comps.get("param")) if "param" in comps else None
                        )
                        resid_loss = (
                            float(comps.get("resid")) if "resid" in comps else None
                        )
                        phi_circ_mae = (
                            float(comps.get("phi_circ_mae_rad"))
                            if "phi_circ_mae_rad" in comps
                            else None
                        )
                        phi_circ_rmse = (
                            float(comps.get("phi_circ_rmse_rad"))
                            if "phi_circ_rmse_rad" in comps
                            else None
                        )
                elif phi_mae is not None and phi_rmse is not None:
                    phi_circ_mae = phi_mae
                    phi_circ_rmse = phi_rmse
                self._log_tensorboard(
                    gen,
                    avg_fit,
                    best_fitness,
                    val_loss,
                    vis_batch,
                    grad_hat=grad_hat,
                    noise_norms=noise_norms,
                    delta_theta=delta_theta,
                    best_gen=best_gen,
                    loss_mean=loss_mean,
                    loss_best=loss_best,
                    ema_loss=self.ema_loss,
                    fit_std=fit_std,
                    fit_var=fit_var,
                    fit_median=fit_median,
                    gen_best_fit=gen_best_fit,
                    fit_min=float(f_t.min().item()),
                    fit_max=float(f_t.max().item()),
                    env_loss=env_loss,
                    shift_loss=shift_loss,
                    param_loss=param_loss,
                    resid_loss=resid_loss,
                    phi_circ_mae_rad=phi_circ_mae,
                    phi_circ_rmse_rad=phi_circ_rmse,
                    raw_loss_mean=raw_loss_mean,
                    raw_loss_std=raw_loss_std,
                    batch_stats=batch_stats,
                )
                if self.writer:
                    self.writer.add_scalar("time/iter_s", iter_time, gen)
                    self.writer.add_histogram("fit/pop", f_t.detach().cpu(), gen)
                    self.writer.flush()

                if (
                    gen % self.config.val_interval == 0
                    or gen == self.config.generations
                ):
                    self._save_ckpt(gen, best_fitness, self.best_val_loss)
                self._maybe_periodic_eval_bundle(gen)

                if stop_after_log:
                    self._maybe_final_eval_bundle(gen)
                    return
            self._maybe_final_eval_bundle(last_gen)
        finally:
            self._close_profiler()
            if self.writer:
                self.writer.flush()
            if self._owns_logger and self.logger is not None:
                self.logger.finish()

    # ---------- core model helpers ----------
    def _model_forward(
        self,
        xb: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
        low_rank: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        fwd_params = set()
        if (
            not hasattr(self, "_accepts_freq_feat")
            or not hasattr(self, "_accepts_detector_ctx")
            or not hasattr(self, "_accepts_low_rank")
            or not hasattr(self, "_accepts_sigma")
        ):
            try:
                fwd_params = set(inspect.signature(self.model.forward).parameters.keys())
            except Exception:
                fwd_params = set()
        accepts_freq_feat = (
            bool(getattr(self, "_accepts_freq_feat"))
            if hasattr(self, "_accepts_freq_feat")
            else ("freq_feat" in fwd_params)
        )
        accepts_detector_ctx = (
            bool(getattr(self, "_accepts_detector_ctx"))
            if hasattr(self, "_accepts_detector_ctx")
            else ("detector_ctx" in fwd_params)
        )
        accepts_low_rank = (
            bool(getattr(self, "_accepts_low_rank"))
            if hasattr(self, "_accepts_low_rank")
            else ("low_rank" in fwd_params)
        )
        accepts_sigma = (
            bool(getattr(self, "_accepts_sigma"))
            if hasattr(self, "_accepts_sigma")
            else ("sigma" in fwd_params)
        )
        kwargs: dict = {}
        if accepts_freq_feat and getattr(self, "_freq_feat", None) is not None:
            kwargs["freq_feat"] = self._freq_feat
        if accepts_detector_ctx and getattr(self, "_batch_detector_ctx", None) is not None:
            kwargs["detector_ctx"] = self._batch_detector_ctx
        if accepts_low_rank:
            kwargs["low_rank"] = low_rank
        if accepts_sigma:
            kwargs["sigma"] = getattr(getattr(self, "config", None), "noise_scale", 1.0)

        if state is None:
            return self.model(xb, **kwargs)
        # wFM registers a shared submodule twice. Check canonical names and swap each only once.
        expected = set(self._param_names).union(name for name, _ in self.model.named_buffers())
        if state.keys() != expected:
            raise ValueError("ES model state does not match parameter and buffer names")
        return functional_call(self.model, state, (xb,), kwargs=kwargs, tie_weights=False)

    def _low_rank_dict_for_member(
        self, A_list: Sequence[torch.Tensor], B_list: Sequence[torch.Tensor]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Use the same fully qualified parameter names for inference and ES updates."""
        EggrollESTrainer._assert_ab_alignment(self, A_list, B_list, context="_low_rank_dict_for_member")
        return dict(zip(self._param_names, zip(A_list, B_list), strict=True))

    def _assert_ab_alignment(
        self,
        A_list: Sequence[torch.Tensor],
        B_list: Sequence[torch.Tensor],
        *,
        context: str,
    ) -> None:
        n_meta = len(self.meta)
        if len(self._param_names) != n_meta:
            raise RuntimeError(
                f"{context}: parameter metadata mismatch (names={len(self._param_names)} meta={n_meta})"
            )
        if len(A_list) != n_meta or len(B_list) != n_meta:
            raise RuntimeError(
                f"{context}: perturbation list mismatch (A={len(A_list)} B={len(B_list)} meta={n_meta})"
            )

    def _loss_components(
        self, batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]
    ) -> tuple[float | None, float | None, float | None, float | None]:
        if self.loss_mode != "param5" or not batches:
            return None, None, None, None
        env_losses: list[float] = []
        shift_losses: list[float] = []
        phi_mae_losses: list[float] = []
        phi_rmse_losses: list[float] = []
        state = self._current_state() if self.vectorized_eval else None
        with torch.no_grad():
            for batch in batches:
                xb, yb, kb = self._unpack_batch(batch)
                pred = (
                    self._model_forward(xb, state=state)
                    if state is not None
                    else self._model_forward(xb)
                )
                _, comps = compute_loss(
                    pred,
                    yb,
                    self.loss_mode,
                    x=xb,
                    physics_ctx=self._batch_physics(self._physics_ctx_for_gen(self._current_gen)),
                    objective=self.objective,
                    phi_head=self.phi_head,
                    k_label=self._k_for_loss(kb),
                    two_component=self.two_component,
                    comp2_gating=self.comp2_gating,
                    lambda_comp2=self.lambda_comp2,
                    basis_mode=self.basis_mode,
                    basis_size=self.basis_size,
                    basis_state=state,
                    param_loss_type=self.param_loss_type,
                    predict_uncertainty=self.predict_uncertainty,
                    nll_distribution=self.nll_distribution,
                    uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                    uncertainty_log_std_min=self.uncertainty_log_std_min,
                    uncertainty_log_std_max=self.uncertainty_log_std_max,
                    uncertainty_include_phase=self.uncertainty_include_phase,
                    return_components=True,
                )
                env_losses.append(float(torch.nan_to_num(comps["env"]).detach()))
                shift_losses.append(float(torch.nan_to_num(comps["shift"]).detach()))
                if "phi_circ_mae_rad" in comps:
                    phi_mae_losses.append(
                        float(torch.nan_to_num(comps["phi_circ_mae_rad"]).detach())
                    )
                if "phi_circ_rmse_rad" in comps:
                    phi_rmse_losses.append(
                        float(torch.nan_to_num(comps["phi_circ_rmse_rad"]).detach())
                    )
        phi_mae = float(np.mean(phi_mae_losses)) if phi_mae_losses else None
        phi_rmse = float(np.mean(phi_rmse_losses)) if phi_rmse_losses else None
        return float(np.mean(env_losses)), float(np.mean(shift_losses)), phi_mae, phi_rmse

    def _sample_member_AB_list(
        self, seed: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        gen = torch.Generator(device=self.theta.device).manual_seed(int(seed))
        A_list: list[torch.Tensor] = []
        B_list: list[torch.Tensor] = []
        for m in self.meta:
            base_out, base_in = _matrix_dims(m.shape)
            rank = self.config.rank
            if m.is_complex and len(m.shape) in (3, 4):
                out_dim = 2 * base_out
                in_dim = 2 * base_in
                rank = rank * 2
            else:
                out_dim = base_out
                in_dim = base_in * (2 if m.is_complex else 1)
            A = torch.randn(out_dim, rank, device=self.theta.device, generator=gen)
            B = torch.randn(in_dim, rank, device=self.theta.device, generator=gen)
            A_list.append(A)
            B_list.append(B)
        return A_list, B_list

    def _outer_noise_flat(
        self, A_list: Sequence[torch.Tensor], B_list: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Flatten one perturbation or a population in the same layout as model parameters."""
        self._assert_ab_alignment(A_list, B_list, context="_outer_noise_flat")
        parts = []
        for a, b, meta in zip(A_list, B_list, self.meta):
            rows, cols = _matrix_dims_with_complex(meta)
            expanded = meta.is_complex and len(meta.shape) in (3, 4) and a.shape[-2] == 2 * rows
            if (a.shape[-2] != rows and not expanded) or b.shape[-2] != cols:
                raise RuntimeError(f"Factor shape mismatch for parameter {meta.shape}")
            # Use the number of real columns for both sampled and user-supplied factors.
            delta = (a @ b.transpose(-2, -1)) / math.sqrt(a.shape[-1])
            if expanded:
                top, bottom = delta.chunk(2, dim=-2)
                aa, ab = top.chunk(2, dim=-1)
                ba, bb = bottom.chunk(2, dim=-1)
                delta = 0.5 * torch.stack((aa + bb, ba - ab), dim=-1)
            parts.append(delta.reshape(*a.shape[:-2], meta.numel))
        return torch.cat(parts, dim=-1)

    def _member_theta_signature(
        self,
        A_list: Sequence[torch.Tensor],
        B_list: Sequence[torch.Tensor],
        max_elems: int = 128,
    ) -> float:
        noise_vec = self._outer_noise_flat(A_list, B_list).to(self.theta.device)
        n = min(int(max_elems), int(noise_vec.numel()), int(self.theta.numel()))
        if n <= 0:
            return 0.0
        probe = self.theta[:n] + self.config.noise_scale * noise_vec[:n]
        return float(probe.sum().item())

    def _evaluate_candidate(
        self,
        A_list: Sequence[torch.Tensor],
        B_list: Sequence[torch.Tensor],
        shared_batches: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        physics_ctx: dict | None,
    ) -> float:
        self._assert_ab_alignment(A_list, B_list, context="_evaluate_candidate")
        self.model.eval()
        use_fast_lora = isinstance(self.model, GlitchParamEncoderLoRA) and getattr(
            self.model, "use_fast_lora_conv", False
        )
        member_state = None
        if use_fast_lora:
            low_rank = self._low_rank_dict_for_member(A_list, B_list)
        elif self._accepts_low_rank:
            low_rank = list(zip(A_list, B_list))
        else:
            low_rank = None
            noise_vec = self._outer_noise_flat(A_list, B_list)
            theta_member = self.theta + self.config.noise_scale * noise_vec
            params = _params_from_theta(theta_member, self.meta, self._param_names)
            buffers = OrderedDict(
                (name, b.detach()) for name, b in self.model.named_buffers()
            )
            member_state = {**params, **buffers}
        losses: List[float] = []
        for batch in shared_batches:
            xb, yb, kb = self._unpack_batch(batch)
            if (
                self.vec_autocast_dtype is not None
                and self.device.type == "cuda"
            ):
                with torch.amp.autocast("cuda", dtype=self.vec_autocast_dtype):
                    pred = (
                        self._model_forward(xb, state=member_state)
                        if member_state is not None
                        else self._model_forward(xb, low_rank=low_rank)
                    )
                    loss = compute_loss(
                        pred,
                        yb,
                        self.loss_mode,
                        x=xb,
                        physics_ctx=self._batch_physics(physics_ctx),
                        objective=self.objective,
                        phi_head=self.phi_head,
                        k_label=self._k_for_loss(kb),
                        two_component=self.two_component,
                        comp2_gating=self.comp2_gating,
                        lambda_comp2=self.lambda_comp2,
                        basis_mode=self.basis_mode,
                        basis_size=self.basis_size,
                        basis_state=member_state,
                        param_loss_type=self.param_loss_type,
                        predict_uncertainty=self.predict_uncertainty,
                        nll_distribution=self.nll_distribution,
                        uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                        uncertainty_log_std_min=self.uncertainty_log_std_min,
                        uncertainty_log_std_max=self.uncertainty_log_std_max,
                        uncertainty_include_phase=self.uncertainty_include_phase,
                    )
            else:
                pred = (
                    self._model_forward(xb, state=member_state)
                    if member_state is not None
                    else self._model_forward(xb, low_rank=low_rank)
                )
                loss = compute_loss(
                    pred,
                    yb,
                    self.loss_mode,
                    x=xb,
                    physics_ctx=self._batch_physics(physics_ctx),
                    objective=self.objective,
                    phi_head=self.phi_head,
                    k_label=self._k_for_loss(kb),
                    two_component=self.two_component,
                    comp2_gating=self.comp2_gating,
                    lambda_comp2=self.lambda_comp2,
                    basis_mode=self.basis_mode,
                    basis_size=self.basis_size,
                    basis_state=member_state,
                    param_loss_type=self.param_loss_type,
                    predict_uncertainty=self.predict_uncertainty,
                    nll_distribution=self.nll_distribution,
                    uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                    uncertainty_log_std_min=self.uncertainty_log_std_min,
                    uncertainty_log_std_max=self.uncertainty_log_std_max,
                    uncertainty_include_phase=self.uncertainty_include_phase,
                )
            loss = torch.nan_to_num(loss, nan=1e6, posinf=1e6, neginf=1e6)
            loss = torch.clamp(loss, max=1e6)
            losses.append(loss.item())
        return -float(sum(losses) / len(losses))

    def _evaluate_population_vectorized(
        self,
        A_stack: Sequence[torch.Tensor] | None,
        B_stack: Sequence[torch.Tensor] | None,
        shared_batches: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        physics_ctx: dict | None,
    ) -> torch.Tensor | None:
        if self._vectorized_eval_disabled:
            return None
        if not self.vectorized_eval or not _HAS_TORCH_FUNC or functional_call is None:
            return None
        self.model.eval()
        try:
            if A_stack is None or B_stack is None:
                raise RuntimeError("A_stack and B_stack are required for vectorized eval")
            if len(A_stack) != len(self.meta) or len(B_stack) != len(self.meta):
                raise RuntimeError(
                    "Vectorized perturbation metadata mismatch "
                    f"(A={len(A_stack)} B={len(B_stack)} meta={len(self.meta)})"
                )
            base_params = _params_from_theta(self.theta, self.meta, self._param_names)
            base_buffers = OrderedDict(
                (name, b.detach()) for name, b in self.model.named_buffers()
            )

            def _loss_for_params(p_single: dict[str, torch.Tensor]) -> torch.Tensor:
                state = {**p_single, **base_buffers}
                total = 0.0
                for batch in shared_batches:
                    xb, yb, kb = self._unpack_batch(batch)
                    pred = self._model_forward(xb, state=state)
                    total = total + compute_loss(
                        pred,
                        yb,
                        self.loss_mode,
                        x=xb,
                        physics_ctx=self._batch_physics(physics_ctx),
                        objective=self.objective,
                        phi_head=self.phi_head,
                        k_label=self._k_for_loss(kb),
                        two_component=self.two_component,
                        comp2_gating=self.comp2_gating,
                        lambda_comp2=self.lambda_comp2,
                        basis_mode=self.basis_mode,
                        basis_size=self.basis_size,
                        basis_state=p_single,
                        param_loss_type=self.param_loss_type,
                        predict_uncertainty=self.predict_uncertainty,
                        nll_distribution=self.nll_distribution,
                        uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                        uncertainty_log_std_min=self.uncertainty_log_std_min,
                        uncertainty_log_std_max=self.uncertainty_log_std_max,
                        uncertainty_include_phase=self.uncertainty_include_phase,
                    )
                return -total / len(shared_batches)

            fitness_chunks: list[torch.Tensor] = []
            for start in range(0, self.config.population_size, self.vec_chunk):
                end = min(start + self.vec_chunk, self.config.population_size)
                params_batched = {}
                for idx, (name, p) in enumerate(base_params.items()):
                    A_chunk = A_stack[idx][start:end]  # [chunk, out, rank]
                    B_chunk = B_stack[idx][start:end]  # [chunk, in_flat, rank]
                    delta = torch.einsum("bor,bir->boi", A_chunk, B_chunk) / math.sqrt(
                        A_chunk.shape[-1]
                    )
                    if p.is_complex():
                        shaped = delta.view(delta.shape[0], *p.shape, 2)
                        delta = torch.complex(shaped[..., 0], shaped[..., 1])
                    else:
                        delta = delta.view(delta.shape[0], *p.shape)
                    params_batched[name] = p.unsqueeze(
                        0
                    ) + self.config.noise_scale * delta.to(p.device, p.dtype)

                if self.vec_autocast_dtype and self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.vec_autocast_dtype):
                        fit_chunk = vmap(_loss_for_params)(params_batched)
                else:
                    fit_chunk = vmap(_loss_for_params)(params_batched)
                fitness_chunks.append(fit_chunk)

            if not fitness_chunks:
                raise RuntimeError("No fitness results produced in vectorized eval")
            f_cat = torch.cat(fitness_chunks, dim=0)
            return torch.nan_to_num(f_cat, nan=-1e6, posinf=-1e6, neginf=-1e6)
        except Exception as err:
            logging.warning(
                "Vectorized eval failed: %s; disabling vectorized_eval", err
            )
            self.vectorized_eval = False
            self._vectorized_eval_disabled = True
            return None

    def _evaluate_population_vectorized_fast_lora(
        self,
        A_stack: Sequence[torch.Tensor],
        B_stack: Sequence[torch.Tensor],
        shared_batches: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        physics_ctx: dict | None,
    ) -> torch.Tensor | None:
        """
        Vectorized eval for fast LoRA path using two-stage (xB)->A^T conv without
        materializing dense delta weights. Falls back to per-member loop over low_rank dicts.
        """
        if self._vectorized_eval_disabled:
            return None
        if not self.vectorized_eval or not _HAS_TORCH_FUNC or functional_call is None:
            return None
        # For full trainer instances force eval-mode determinism; keep lightweight
        # external stubs in their current mode for compatibility tests.
        prev_training = self.model.training
        force_eval_mode = isinstance(self, EggrollESTrainer)
        if force_eval_mode:
            self.model.eval()
        buffers_backup = {name: b.detach().clone() for name, b in self.model.named_buffers()}
        cfg = getattr(self, "config", None)
        pop_size = int(
            getattr(cfg, "population_size", 0)
            or (int(A_stack[0].shape[0]) if A_stack else 0)
        )
        vec_chunk = int(
            getattr(self, "vec_chunk", 0)
            or getattr(cfg, "vec_chunk", 0)
            or getattr(cfg, "vectorized_eval_chunk", 0)
            or pop_size
            or 1
        )
        vec_chunk = max(1, vec_chunk)
        model_device = (
            self.theta.device
            if isinstance(getattr(self, "theta", None), torch.Tensor)
            else getattr(self, "device", torch.device("cpu"))
        )
        loss_sig = set(inspect.signature(compute_loss).parameters.keys())

        def _loss_for_member(A_member_list: list[torch.Tensor], B_member_list: list[torch.Tensor]) -> torch.Tensor:
            lr = self._low_rank_dict_for_member(A_member_list, B_member_list)
            if not lr:
                raise RuntimeError("Fast LoRA low_rank mapping is empty; conv weight keys may not match.")
            total = 0.0
            for batch in shared_batches:
                if hasattr(self, "_unpack_batch"):
                    xb, yb, kb = self._unpack_batch(batch)
                else:
                    xb = batch[0]
                    yb = batch[1]
                    kb = batch[2] if len(batch) > 2 else None
                pred = self._model_forward(xb, low_rank=lr)
                loss_kwargs = {
                    "x": xb,
                    "physics_ctx": EggrollESTrainer._batch_physics(self, physics_ctx),
                "objective": getattr(self, "objective", "subtract"),
                "phi_head": getattr(self, "phi_head", "angle"),
                "param_loss_type": getattr(self, "param_loss_type", "mse"),
                "predict_uncertainty": bool(
                    getattr(self, "predict_uncertainty", False)
                ),
                "nll_distribution": getattr(self, "nll_distribution", "gaussian"),
                "uncertainty_student_t_dof": float(
                    getattr(self, "uncertainty_student_t_dof", 5.0)
                ),
                "uncertainty_log_std_min": float(
                    getattr(self, "uncertainty_log_std_min", -7.0)
                ),
                "uncertainty_log_std_max": float(
                    getattr(self, "uncertainty_log_std_max", 2.0)
                ),
                "uncertainty_include_phase": bool(
                    getattr(self, "uncertainty_include_phase", False)
                ),
                "k_label": self._k_for_loss(kb) if hasattr(self, "_k_for_loss") else kb,
                "two_component": bool(getattr(self, "two_component", False)),
                    "comp2_gating": getattr(self, "comp2_gating", "none"),
                    "lambda_comp2": float(getattr(self, "lambda_comp2", 0.0)),
                    "basis_mode": getattr(self, "basis_mode", "off"),
                    "basis_size": int(getattr(self, "basis_size", 0)),
                }
                filtered_kwargs = {
                    k: v for k, v in loss_kwargs.items() if k in loss_sig
                }
                total = total + compute_loss(
                    pred,
                    yb,
                    self.loss_mode,
                    **filtered_kwargs,
                )
            return -total / len(shared_batches)

        try:
            fitness_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, pop_size, vec_chunk):
                    end = min(start + vec_chunk, pop_size)
                    A_chunk = [a[start:end].to(model_device) for a in A_stack]
                    B_chunk = [b[start:end].to(model_device) for b in B_stack]

                    fit_chunk = None
                    if self.vec_autocast_dtype and self.device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=self.vec_autocast_dtype):
                            try:
                                fit_chunk = vmap(_loss_for_member, in_dims=(0, 0))(A_chunk, B_chunk)
                            except Exception:
                                fit_chunk = None
                    else:
                        try:
                            fit_chunk = vmap(_loss_for_member, in_dims=(0, 0))(A_chunk, B_chunk)
                        except Exception:
                            fit_chunk = None
                    if fit_chunk is None:
                        fit_members: list[torch.Tensor] = []
                        for member_idx in range(end - start):
                            fit_members.append(
                                _loss_for_member(
                                    [a[member_idx] for a in A_chunk],
                                    [b[member_idx] for b in B_chunk],
                                )
                            )
                        fit_chunk = torch.stack(fit_members, dim=0)
                    fitness_chunks.append(fit_chunk)

            if not fitness_chunks:
                raise RuntimeError("No fitness results produced in vectorized fast LoRA eval")
            f_t = torch.cat(fitness_chunks, dim=0).to(model_device)
            return torch.nan_to_num(f_t, nan=-1e6, posinf=-1e6, neginf=-1e6)
        except Exception as err:
            logging.warning(
                "Vectorized fast LoRA eval failed: %s; disabling vectorized_eval", err
            )
            self.vectorized_eval = False
            self._vectorized_eval_disabled = True
            return None
        finally:
            with torch.no_grad():
                for (name, buf) in self.model.named_buffers():
                    if name in buffers_backup:
                        buf.copy_(buffers_backup[name])
            if force_eval_mode and prev_training:
                self.model.train(True)

    def _evaluate_val(self) -> float | None:
        if self.val_loader is None:
            return None
        self.model.eval()
        use_stateless = bool(self.vectorized_eval)
        if use_stateless:
            base_params = _params_from_theta(self.theta, self.meta, self._param_names)
            base_buffers = OrderedDict(
                (name, b.detach()) for name, b in self.model.named_buffers()
            )
        physics_ctx = self._physics_ctx_for_gen(getattr(self, "_current_gen", 0))
        total = 0.0
        count = 0
        for batch in self.val_loader:
            xb, yb, kb = self._unpack_batch(batch)
            if use_stateless:
                pred = self._model_forward(xb, state={**base_params, **base_buffers})
            else:
                pred = self._model_forward(xb)
            loss = compute_loss(
                pred,
                yb,
                self.loss_mode,
                x=xb,
                physics_ctx=self._batch_physics(physics_ctx),
                objective=self.objective,
                phi_head=self.phi_head,
                k_label=self._k_for_loss(kb),
                two_component=self.two_component,
                comp2_gating=self.comp2_gating,
                lambda_comp2=self.lambda_comp2,
                basis_mode=self.basis_mode,
                basis_size=self.basis_size,
                basis_state=base_params if use_stateless else None,
                param_loss_type=self.param_loss_type,
                predict_uncertainty=self.predict_uncertainty,
                nll_distribution=self.nll_distribution,
                uncertainty_student_t_dof=self.uncertainty_student_t_dof,
                uncertainty_log_std_min=self.uncertainty_log_std_min,
                uncertainty_log_std_max=self.uncertainty_log_std_max,
                uncertainty_include_phase=self.uncertainty_include_phase,
            )
            total += loss.item() * len(yb)
            count += len(yb)
        return total / max(1, count)

    def _save_ckpt_to(
        self,
        path: Path,
        gen: int,
        best_fitness: float,
        best_val_loss: float | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer_names = dict(self.model.named_buffers(remove_duplicate=False))
        torch.save(
            {
                "preprocessing": dataset_preprocessing(self.train_loader.dataset),
                "buffers": {name: buf.cpu() for name, buf in self.model.state_dict().items()
                            if name in buffer_names},
                "theta": self.theta.cpu(),
                "theta_best": self.theta_best.cpu(),
                "meta": [asdict(m) for m in self.meta],
                "config": asdict(self.config),
                "generation": gen,
                "best_fitness": best_fitness,
                "best_val_loss": best_val_loss,
                "adam_m": self._adam_m.cpu() if self._adam_m is not None else None,
                "adam_v": self._adam_v.cpu() if self._adam_v is not None else None,
            },
            path,
        )
        logging.info(
            "Saved checkpoint @gen %04d | best_fit=%.4f | best_val=%s -> %s",
            gen,
            best_fitness,
            f"{best_val_loss:.4e}" if best_val_loss is not None else "n/a",
            path,
        )

    def _save_ckpt(
        self, gen: int, best_fitness: float, best_val_loss: float | None = None
    ) -> None:
        ckpt_dir = Path(self.config.ckpt_path).parent
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._save_ckpt_to(
            Path(self.config.ckpt_path),
            gen=gen,
            best_fitness=best_fitness,
            best_val_loss=best_val_loss,
        )

    def _load_ckpt(self, path: Path, *, strict: bool | None = None) -> dict:
        ckpt = torch.load(path, map_location=self.theta.device)
        ckpt_meta = None
        if "meta" in ckpt:
            try:
                ckpt_meta = [ParamMeta(**m) for m in ckpt["meta"]]
            except Exception as err:
                logging.warning("Failed to parse meta from checkpoint: %s", err)

        def _adapt_theta(ck_theta: torch.Tensor, src_meta: Sequence[ParamMeta] | None) -> torch.Tensor:
            if src_meta is None:
                out = self.theta.clone()
                n = min(out.numel(), ck_theta.numel())
                out[:n] = ck_theta[:n].to(out.dtype)
                return out
            out = self.theta.clone()
            off_src = 0
            off_dst = 0
            for src_m, dst_m in zip(src_meta, self.meta):
                n = min(src_m.numel, dst_m.numel)
                if n > 0:
                    out[off_dst : off_dst + n] = ck_theta[off_src : off_src + n].to(out.dtype)
                off_src += src_m.numel
                off_dst += dst_m.numel
            return out

        ck_theta = ckpt["theta"].to(self.theta.device)
        ck_theta_best = ckpt.get("theta_best", ck_theta).to(self.theta.device)
        strict_mode = (
            bool(self.strict_ckpt_load) if strict is None else bool(strict)
        )
        if strict_mode and (
            int(ck_theta.numel()) != int(self.theta.numel())
            or int(ck_theta_best.numel()) != int(self.theta.numel())
        ):
            raise RuntimeError(
                "strict_ckpt_load=1 requires exact theta length match: "
                f"checkpoint theta={int(ck_theta.numel())} "
                f"checkpoint theta_best={int(ck_theta_best.numel())} "
                f"current theta={int(self.theta.numel())}"
            )
        if strict_mode and getattr(self.train_loader.dataset, "manifest_hash", None):
            if ckpt.get("preprocessing") != dataset_preprocessing(self.train_loader.dataset):
                raise RuntimeError("Checkpoint preprocessing does not match this dataset")
        compatible = (
            ckpt_meta is not None
            and len(ckpt_meta) == len(self.meta)
            and all((cm.numel, cm.shape, cm.dtype, cm.is_complex) ==
                    (sm.numel, sm.shape, sm.dtype, sm.is_complex)
                    for cm, sm in zip(ckpt_meta, self.meta))
        )
        if compatible:
            if "buffers" in ckpt:
                restore_es_buffers(self.model, ckpt["buffers"])
            self.theta = ck_theta
            self.theta_best = ck_theta_best
        else:
            if strict_mode:
                raise RuntimeError(
                    "strict_ckpt_load=1 requires exact checkpoint/model layout: "
                    f"checkpoint theta={int(ck_theta.numel())} current theta={int(self.theta.numel())}"
                )
            logging.warning(
                "Checkpoint/model layout mismatch (strict=False style load): checkpoint theta=%d current theta=%d",
                int(ck_theta.numel()),
                int(self.theta.numel()),
            )
            self.theta = _adapt_theta(ck_theta, ckpt_meta)
            self.theta_best = _adapt_theta(ck_theta_best, ckpt_meta)
        # Only unflatten onto the live model when not relying on vectorized eval
        if not self.vectorized_eval:
            unflatten_model_parameters(self.model, self.theta, self.meta)
        return {
            "generation": ckpt.get("generation", 0),
            "best_fitness": ckpt.get("best_fitness", -float("inf")),
            "best_val_loss": ckpt.get("best_val_loss", float("inf")),
            "config": ckpt.get("config", {}),
            "adam_m": ckpt.get("adam_m", None),
            "adam_v": ckpt.get("adam_v", None),
        }


__all__ = ["EggrollESTrainer"]
