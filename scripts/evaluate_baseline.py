from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.catalogue import inverse_feature_scaling_tensor
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.loggers import RunLogger, init_logger
from antiglitch.cvnn.es.losses import (
    amp_frac_from_linear,
    amp_max_value,
    comp2_energy_ratio_tensor,
    decode_param5_pred,
    param5_layout,
    param5_phys_bounds,
    weighted_template_energy,
)
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es.inference import build_model, point_head, reconstruct
from scripts.sweep_models import _apply_thread_limits, _evaluate_run, _get_refs

_CLASS_IDS = (0, 1, 2, 3)
_EPS = 1e-12


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run and freeze a reproducible ES baseline with bundled artifacts"
    )
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument(
        "--require_device",
        choices=("cpu", "cuda"),
        default=None,
        help="Fail-loud device requirement. If unmet, raise RuntimeError instead of falling back.",
    )
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument(
        "--preset",
        choices=("none", "subtraction_prod"),
        default="none",
        help="Optional preset. subtraction_prod applies deployable subtraction flags unless explicitly set.",
    )
    ap.add_argument(
        "--log_backend",
        choices=("none", "tensorboard", "wandb"),
        default="none",
        help="Optional experiment logger backend.",
    )
    ap.add_argument(
        "--log_dir",
        type=Path,
        default=None,
        help="Logging directory root (default: <outdir>/runs).",
    )
    ap.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional run name (default derives from timestamp + key flags).",
    )
    ap.add_argument("--wandb_project", type=str, default="antiglitch")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument(
        "--wandb_tags",
        type=str,
        default=None,
        help="Comma-separated W&B tags.",
    )
    ap.add_argument(
        "--wandb_mode",
        choices=("online", "offline", "disabled"),
        default="online",
    )
    ap.add_argument(
        "--log_interval_steps",
        type=int,
        default=1,
        help="Logger cadence in generations.",
    )
    ap.add_argument(
        "--log_examples",
        type=int,
        default=0,
        help="Optional logger example-plot count (0 disables).",
    )
    ap.add_argument("--model_name", type=str, default="param_encoder")
    ap.add_argument("--target_kind", type=str, default="param5")
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--population_size", type=int, default=8)
    ap.add_argument(
        "--noise_scale",
        type=float,
        default=None,
        help="ES sigma/noise scale override (defaults to ESConfig default when omitted).",
    )
    ap.add_argument("--eval_batches_per_member", type=int, default=2)
    ap.add_argument("--eval_batches_per_member_val", type=int, default=0)
    ap.add_argument("--train_batch_size", type=int, default=8)
    ap.add_argument(
        "--materialize_train",
        type=int,
        choices=[0, 1],
        default=0,
        help="Materialize train split to requested size with augmentation replacement.",
    )
    ap.add_argument(
        "--materialize_test",
        type=int,
        choices=[0, 1],
        default=0,
        help="Materialize test split (capped at base count; no oversample by default).",
    )
    ap.add_argument(
        "--materialize_chunk",
        type=int,
        default=8192,
        help="Chunk size used by dataset materialization cache builder.",
    )
    ap.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help=(
            "DataLoader workers. Dataset stays CPU-only; batches are moved to "
            "device in trainer/eval. CUDA + workers enables pin_memory."
        ),
    )
    ap.add_argument("--max_eval_batches", type=int, default=4)
    ap.add_argument("--log_interval", type=int, default=1)
    ap.add_argument("--val_interval", type=int, default=10)
    ap.add_argument("--phi_head", choices=("angle", "sincos"), default="angle")
    ap.add_argument("--two_component", type=int, choices=[0, 1], default=1)
    ap.add_argument(
        "--comp2_mode",
        choices=("lognormal", "bump"),
        default="lognormal",
        help="Component2 template mode: lognormal (legacy) or bump.",
    )
    ap.add_argument(
        "--comp2_gating",
        choices=("none", "oracle"),
        default="none",
        help="none=deployable always-on comp2, oracle=analysis-only class-gated comp2",
    )
    ap.add_argument("--lambda_comp2", type=float, default=0.001)
    ap.add_argument("--basis_mode", choices=("off", "learned"), default="off")
    ap.add_argument("--basis_size", type=int, default=4)
    ap.add_argument("--lambda_basis_l1", type=float, default=0.0)
    ap.add_argument("--lambda_basis_energy", type=float, default=0.0)
    ap.add_argument("--basis_init", choices=("zero", "small_random"), default="small_random")
    ap.add_argument("--basis_norm", choices=("none", "unit_energy"), default="unit_energy")
    ap.add_argument(
        "--comp2_init_zero",
        type=int,
        choices=[0, 1],
        default=1,
        help="Baseline-only stabilizer: initialize component2 log_amp bias near zero amplitude.",
    )
    ap.add_argument(
        "--lambda_comp2_softcap",
        type=float,
        default=0.0,
        help="Optional softcap penalty weight on component2 amplitude-fraction overflow.",
    )
    ap.add_argument(
        "--comp2_log_amp_softcap",
        type=float,
        default=10.0,
        help="Legacy name: linear amplitude softcap threshold (mapped to fraction by amp_max).",
    )
    ap.add_argument("--use_physics_residual", type=int, choices=[0, 1], default=1)
    ap.add_argument(
        "--residual_weighting",
        choices=("none", "invasd", "psd"),
        default="psd",
    )
    ap.add_argument("--lambda_resid", type=float, default=0.03)
    ap.add_argument("--num_plots", type=int, default=0)
    ap.add_argument("--plot_split", choices=("train", "test"), default="test")
    ap.add_argument("--safe_mode", type=int, choices=[0, 1], default=1)
    ap.add_argument("--torch_threads", type=int, default=None)
    ap.add_argument("--torch_interop_threads", type=int, default=None)
    ap.add_argument(
        "--ab_compare_two_component",
        action="store_true",
        help="Run A/B baseline compare: A=two_component 0, B=two_component 1 (comp2_gating none).",
    )
    ap.add_argument(
        "--sweep_stability",
        action="store_true",
        help="Sweep ES sigma and eval_batches_per_member under fixed subtraction_prod single-component config.",
    )
    ap.add_argument(
        "--sigma_values",
        type=str,
        default="0.003,0.005,0.01",
        help="Comma-separated sigma/noise_scale values for --sweep_stability.",
    )
    ap.add_argument(
        "--eval_batches_values",
        type=str,
        default="4,8",
        help="Comma-separated eval_batches_per_member values for --sweep_stability.",
    )
    ap.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds for A/B mode, e.g. 123,124,125")
    ap.add_argument(
        "--lambda_comp2_values",
        type=str,
        default="0,1e-4,3e-4,1e-3,3e-3,1e-2",
        help="Comma-separated lambda grid used for B in A/B mode.",
    )
    ap.add_argument(
        "--rank_primary",
        type=str,
        default="residual_energy_psd_k1",
        help="Primary metric stem for ranking in compare_ranked.csv (mean column used).",
    )
    return ap.parse_args(argv)


def _provided_cli_flags(argv: list[str]) -> set[str]:
    out: set[str] = set()
    for tok in argv:
        s = str(tok)
        if s.startswith("--"):
            out.add(s.split("=", 1)[0])
    return out


def _apply_subtraction_prod_preset(
    args: argparse.Namespace, provided_flags: set[str]
) -> list[str]:
    if str(getattr(args, "preset", "none")) != "subtraction_prod":
        return []
    mapping = (
        ("--phi_head", "phi_head", "angle"),
        ("--two_component", "two_component", 0),
        ("--materialize_train", "materialize_train", 1),
        ("--materialize_test", "materialize_test", 0),
        ("--use_physics_residual", "use_physics_residual", 1),
        ("--residual_weighting", "residual_weighting", "psd"),
        ("--lambda_resid", "lambda_resid", 0.03),
    )
    applied: list[str] = []
    for flag, attr, value in mapping:
        if flag in provided_flags:
            continue
        setattr(args, attr, value)
        applied.append(attr)
    return applied


def _default_outdir() -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path("reports") / f"baseline_{ts}"


def _default_run_name(args: argparse.Namespace) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return (
        f"{ts}_{str(args.model_name)}_{str(args.target_kind)}"
        f"_g{int(args.generations)}_p{int(args.population_size)}_s{int(args.seed)}"
    )


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_to_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _init_run_logger(args: argparse.Namespace, cfg: ESConfig, outdir: Path) -> RunLogger:
    log_root = Path(cfg.log_dir)
    log_path = log_root / str(cfg.run_name)
    return init_logger(
        backend=str(getattr(cfg, "log_backend", "none")),
        log_dir=log_path,
        run_name=str(cfg.run_name),
        wandb_project=str(getattr(cfg, "wandb_project", "antiglitch")),
        wandb_entity=getattr(cfg, "wandb_entity", None),
        wandb_tags=getattr(cfg, "wandb_tags", None),
        wandb_mode=str(getattr(cfg, "wandb_mode", "online")),
        config={
            "preset": str(getattr(args, "preset", "none")),
            "model_name": str(cfg.model_name),
            "target_kind": str(cfg.target_kind),
            "device": str(cfg.device),
            "seed": int(cfg.seed) if cfg.seed is not None else None,
            "generations": int(cfg.generations),
            "population_size": int(cfg.population_size),
            "noise_scale": float(cfg.noise_scale),
            "eval_batches_per_member": int(cfg.eval_batches_per_member),
        },
    )


def _log_baseline_summary(
    logger: RunLogger,
    *,
    cfg: ESConfig,
    train_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    if not logger.enabled:
        return
    step = int(getattr(cfg, "generations", 0))
    tr = {k: v for k, v in train_metrics.items() if isinstance(v, (int, float, np.floating, np.integer))}
    te = {k: v for k, v in test_metrics.items() if isinstance(v, (int, float, np.floating, np.integer))}
    logger.log_scalars(tr, step=step, prefix="train")
    logger.log_scalars(te, step=step, prefix="test")
    logger.flush()


def _run_git(cmd: list[str]) -> tuple[int, str]:
    try:
        cp = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return int(cp.returncode), str(cp.stdout).strip()
    except Exception:
        return 1, ""


def _env_payload(
    argv: list[str],
    *,
    requested_device: str | None = None,
    effective_device: str | None = None,
    cuda_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rc_hash, commit_hash = _run_git(["git", "rev-parse", "HEAD"])
    rc_diff, _ = _run_git(["git", "diff", "--quiet"])
    rc_status, status_short = _run_git(["git", "status", "--short"])
    return {
        "git_commit": commit_hash if rc_hash == 0 else "unknown",
        "git_dirty": bool(rc_diff != 0),
        "git_status_short": status_short if rc_status == 0 else "",
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "command_line": "python " + " ".join(shlex.quote(a) for a in argv),
        "requested_device": str(requested_device) if requested_device is not None else None,
        "effective_device": str(effective_device) if effective_device is not None else None,
        "cuda_diagnostics": dict(cuda_diagnostics or {}),
    }


def _resolve_device_with_diagnostics(
    requested_device: str,
    require_device: str | None,
) -> tuple[torch.device, dict[str, Any]]:
    requested = str(requested_device)
    requested_l = requested.lower()
    cuda_requested = requested_l.startswith("cuda")
    cuda_available = bool(torch.cuda.is_available())
    reason = "as_requested"
    effective_req = requested
    if cuda_requested and not cuda_available:
        effective_req = "cpu"
        reason = "cuda_unavailable_fallback"

    try:
        effective = torch.device(effective_req)
    except Exception:
        effective = torch.device("cpu")
        reason = "invalid_requested_device_fallback"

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

    diag: dict[str, Any] = {
        "requested_device": requested,
        "effective_device": str(effective),
        "reason": reason,
        "torch_cuda_is_available": cuda_available,
        "torch_version_cuda": str(torch.version.cuda),
        "torch_cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cuda_device_count": int(device_count),
        "cuda_device_names": device_names,
        "sys_executable": sys.executable,
        "torch_version": torch.__version__,
    }
    if cuda_requested and not cuda_available:
        diag["hint"] = "Are you running the CUDA-enabled environment? (e.g., conda run -n pt ...)"

    print(
        f"[device] requested={diag['requested_device']} effective={diag['effective_device']} reason={diag['reason']}"
    )
    if cuda_requested:
        print(
            "[device] torch.cuda.is_available="
            f"{diag['torch_cuda_is_available']} torch.version.cuda={diag['torch_version_cuda']} "
            f"cudnn.enabled={diag['torch_cudnn_enabled']}"
        )
        print(
            f"[device] cuda_device_count={diag['cuda_device_count']} "
            f"cuda_device_names={diag['cuda_device_names']}"
        )
        print(f"[device] sys.executable={diag['sys_executable']}")
        print(f"[device] torch.__version__={diag['torch_version']}")
        if "hint" in diag:
            print(f"[device] hint={diag['hint']}")

    req = str(require_device).lower() if require_device is not None else None
    if req is not None and str(effective.type) != req:
        raise RuntimeError(
            "Required device is unavailable. "
            f"torch.version.cuda={diag['torch_version_cuda']} "
            f"sys.executable={diag['sys_executable']} "
            + json.dumps(diag, sort_keys=True)
        )
    return effective, diag


def _build_cfg(args: argparse.Namespace, outdir: Path) -> ESConfig:
    ckpt_dir = outdir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_dir) if args.log_dir is not None else (outdir / "runs")
    run_name = str(args.run_name) if args.run_name else _default_run_name(args)
    return ESConfig(
        generations=int(args.generations),
        population_size=int(args.population_size),
        noise_scale=float(args.noise_scale)
        if getattr(args, "noise_scale", None) is not None
        else ESConfig.noise_scale,
        eval_batches_per_member=int(args.eval_batches_per_member),
        eval_batches_per_member_val=int(args.eval_batches_per_member_val),
        train_batch_size=int(args.train_batch_size),
        num_workers=int(args.num_workers),
        materialize=bool(int(args.materialize_train) or int(args.materialize_test)),
        materialize_train=bool(args.materialize_train),
        materialize_test=bool(args.materialize_test),
        materialize_chunk=int(args.materialize_chunk),
        device=str(args.device),
        model_name=str(args.model_name),
        target_kind=str(args.target_kind),
        log_interval=int(args.log_interval),
        val_interval=int(args.val_interval),
        phi_head=str(args.phi_head),
        two_component=bool(args.two_component),
        comp2_mode=str(args.comp2_mode),
        comp2_gating=str(args.comp2_gating),
        lambda_comp2=float(args.lambda_comp2),
        lambda_comp2_softcap=float(args.lambda_comp2_softcap),
        comp2_log_amp_softcap=float(args.comp2_log_amp_softcap),
        basis_mode=str(args.basis_mode),
        basis_size=int(args.basis_size),
        lambda_basis_l1=float(args.lambda_basis_l1),
        lambda_basis_energy=float(args.lambda_basis_energy),
        basis_init=str(args.basis_init),
        basis_norm=str(args.basis_norm),
        use_physics_residual=bool(args.use_physics_residual),
        residual_weighting=str(args.residual_weighting),
        lambda_resid=float(args.lambda_resid),
        enable_tensorboard=(str(args.log_backend) == "tensorboard"),
        log_backend=str(args.log_backend),
        log_dir=str(log_root),
        wandb_project=str(args.wandb_project),
        wandb_entity=args.wandb_entity,
        wandb_tags=args.wandb_tags,
        wandb_mode=str(args.wandb_mode),
        ckpt_path=str(ckpt_dir / "es_cvnn.pt"),
        run_name=run_name,
        log_interval_steps=int(args.log_interval_steps),
        log_examples=int(args.log_examples),
        seed=int(args.seed),
    )


def _maybe_get_k(
    batch,
    cursor: int,
    k_raw: np.ndarray | None,
    base_k_raw: np.ndarray | None,
    sub_idx: np.ndarray | list[int] | None,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if isinstance(batch, (tuple, list)) and len(batch) >= 3 and torch.is_tensor(batch[2]):
        kb = batch[2].to(device, non_blocking=True).long().view(-1)
        return kb, cursor + int(kb.shape[0])
    bs = int(batch[1].shape[0])
    if k_raw is not None and cursor + bs <= len(k_raw):
        kb = torch.as_tensor(k_raw[cursor : cursor + bs], device=device, dtype=torch.long)
    elif base_k_raw is not None and sub_idx is not None and cursor + bs <= len(sub_idx):
        loc = [int(sub_idx[cursor + j]) for j in range(bs)]
        kb = torch.as_tensor(
            np.asarray(base_k_raw, dtype=np.int64)[loc],
            device=device,
            dtype=torch.long,
        )
    else:
        kb = torch.full((bs,), -1, device=device, dtype=torch.long)
    return kb, cursor + bs


def _weighted_template_energy(
    h: torch.Tensor,
    residual_weighting: str,
    inv_ref: torch.Tensor,
    psd_ref: torch.Tensor,
) -> torch.Tensor:
    return weighted_template_energy(
        h,
        residual_weighting=residual_weighting,
        invasd_ref=inv_ref,
        psd_ref=psd_ref,
    )


def _append_reason(base: str | None, extra: str) -> str:
    b = str(base or "").strip()
    if not b:
        return extra
    if extra in b:
        return b
    return f"{b}; {extra}"


def _apply_comp2_init_zero(model: torch.nn.Module, log_amp_bias: float = -10.0) -> int:
    touched = 0
    for mod in model.modules():
        head_env2 = getattr(mod, "head_env2", None)
        if isinstance(head_env2, torch.nn.Linear) and head_env2.bias is not None:
            if head_env2.bias.numel() >= 1:
                with torch.no_grad():
                    head_env2.bias[0] = float(log_amp_bias)
                touched += 1
    return touched


def _theta_stats_init() -> dict[str, float]:
    return {
        "amp_min": float("inf"),
        "amp_max": float("-inf"),
        "phi_min": float("inf"),
        "phi_max": float("-inf"),
        "f0_min": float("inf"),
        "f0_max": float("-inf"),
        "f0_raw_min": float("inf"),
        "f0_raw_max": float("-inf"),
        "gamma_min": float("inf"),
        "gamma_max": float("-inf"),
        "gamma_raw_min": float("inf"),
        "gamma_raw_max": float("-inf"),
        "t0_min": float("inf"),
        "t0_max": float("-inf"),
        "t0_raw_min": float("inf"),
        "t0_raw_max": float("-inf"),
        "n": 0.0,
        "nonfinite": 0.0,
        "f0_nonpos": 0.0,
        "gamma_nonpos": 0.0,
        "t0_large": 0.0,
        "f0_bound_min": 0.0,
        "f0_bound_max": 0.0,
        "gamma_bound_min": 0.0,
        "gamma_bound_max": 0.0,
        "t0_bound_min": 0.0,
        "t0_bound_max": 0.0,
    }


def _theta_stats_update(
    stats: dict[str, float],
    y_phys: torch.Tensor,
    y_raw: torch.Tensor | None = None,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> None:
    p = param5_layout("angle")
    amp = y_phys[..., p["log_amp"]]
    phi = y_phys[..., p["phi_angle"]]
    f0 = y_phys[..., p["log_f0"]]
    gamma = y_phys[..., p["log_gamma"]]
    t0 = y_phys[..., p["t0"]]
    n = int(y_phys.shape[0])
    if n <= 0:
        return
    stats["n"] += float(n)
    finite_all = torch.isfinite(y_phys).all(dim=-1)
    stats["nonfinite"] += float((~finite_all).sum().item())
    stats["f0_nonpos"] += float(((f0 <= 0) & torch.isfinite(f0)).sum().item())
    stats["gamma_nonpos"] += float(((gamma <= 0) & torch.isfinite(gamma)).sum().item())
    stats["t0_large"] += float(((t0.abs() > 0.05) & torch.isfinite(t0)).sum().item())
    eps = 1e-6
    b = bounds or param5_phys_bounds()
    f0_lo, f0_hi = b["f0"]
    g_lo, g_hi = b["gamma"]
    t_lo, t_hi = b["t0"]
    f0_fin = torch.isfinite(f0)
    g_fin = torch.isfinite(gamma)
    t_fin = torch.isfinite(t0)
    stats["f0_bound_min"] += float(((f0 <= (f0_lo + eps)) & f0_fin).sum().item())
    stats["f0_bound_max"] += float(((f0 >= (f0_hi - eps)) & f0_fin).sum().item())
    stats["gamma_bound_min"] += float(((gamma <= (g_lo + eps)) & g_fin).sum().item())
    stats["gamma_bound_max"] += float(((gamma >= (g_hi - eps)) & g_fin).sum().item())
    stats["t0_bound_min"] += float(((t0 <= (t_lo + eps)) & t_fin).sum().item())
    stats["t0_bound_max"] += float(((t0 >= (t_hi - eps)) & t_fin).sum().item())
    for key, vec in (
        ("amp", amp),
        ("phi", phi),
        ("f0", f0),
        ("gamma", gamma),
        ("t0", t0),
    ):
        fin = torch.isfinite(vec)
        if fin.any():
            mn = float(vec[fin].min().item())
            mx = float(vec[fin].max().item())
            stats[f"{key}_min"] = min(float(stats[f"{key}_min"]), mn)
            stats[f"{key}_max"] = max(float(stats[f"{key}_max"]), mx)
    if y_raw is not None:
        for key, idx in (
            ("f0_raw", p["log_f0"]),
            ("gamma_raw", p["log_gamma"]),
            ("t0_raw", p["t0"]),
        ):
            raw = y_raw[..., idx]
            fin = torch.isfinite(raw)
            if fin.any():
                mn = float(raw[fin].min().item())
                mx = float(raw[fin].max().item())
                stats[f"{key}_min"] = min(float(stats[f"{key}_min"]), mn)
                stats[f"{key}_max"] = max(float(stats[f"{key}_max"]), mx)


def _theta_stats_finalize(stats: dict[str, float]) -> dict[str, float]:
    n = float(stats.get("n", 0.0))
    out = dict(stats)
    for key in ("amp", "phi", "f0", "gamma", "t0", "f0_raw", "gamma_raw", "t0_raw"):
        if not np.isfinite(float(out[f"{key}_min"])):
            out[f"{key}_min"] = float("nan")
        if not np.isfinite(float(out[f"{key}_max"])):
            out[f"{key}_max"] = float("nan")
    if n > 0:
        out["nonfinite_frac"] = float(out["nonfinite"] / n)
        out["f0_nonpos_frac"] = float(out["f0_nonpos"] / n)
        out["gamma_nonpos_frac"] = float(out["gamma_nonpos"] / n)
        out["t0_large_frac"] = float(out["t0_large"] / n)
        out["f0_bound_frac_min"] = float(out["f0_bound_min"] / n)
        out["f0_bound_frac_max"] = float(out["f0_bound_max"] / n)
        out["gamma_bound_frac_min"] = float(out["gamma_bound_min"] / n)
        out["gamma_bound_frac_max"] = float(out["gamma_bound_max"] / n)
        out["t0_bound_frac_min"] = float(out["t0_bound_min"] / n)
        out["t0_bound_frac_max"] = float(out["t0_bound_max"] / n)
    else:
        out["nonfinite_frac"] = float("nan")
        out["f0_nonpos_frac"] = float("nan")
        out["gamma_nonpos_frac"] = float("nan")
        out["t0_large_frac"] = float("nan")
        out["f0_bound_frac_min"] = float("nan")
        out["f0_bound_frac_max"] = float("nan")
        out["gamma_bound_frac_min"] = float("nan")
        out["gamma_bound_frac_max"] = float("nan")
        out["t0_bound_frac_min"] = float("nan")
        out["t0_bound_frac_max"] = float("nan")
    return out


def _weighted_resid_energy(
    resid: torch.Tensor,
    residual_weighting: str,
    inv_ref: torch.Tensor,
    psd_ref: torch.Tensor,
) -> torch.Tensor:
    power = resid.real.double().pow(2) + resid.imag.double().pow(2)
    mode = str(residual_weighting).lower()
    if mode == "invasd":
        w = inv_ref.double()
        while w.dim() < power.dim():
            w = w.unsqueeze(0)
        power = power * w.pow(2)
    elif mode == "psd":
        w = psd_ref.double()
        while w.dim() < power.dim():
            w = w.unsqueeze(0)
        power = power / torch.clamp(w, min=1e-8, max=1e8)
    return power.sum(dim=-1)


def _residual_weights_like(
    resid: torch.Tensor,
    residual_weighting: str,
    inv_ref: torch.Tensor,
    psd_ref: torch.Tensor,
) -> torch.Tensor:
    mode = str(residual_weighting).lower()
    base = resid.real.double()
    if mode == "invasd":
        w = inv_ref.double()
        while w.dim() < base.dim():
            w = w.unsqueeze(0)
        return w.expand_as(base)
    if mode == "psd":
        w = psd_ref.double()
        while w.dim() < base.dim():
            w = w.unsqueeze(0)
        return w.expand_as(base)
    return torch.ones_like(base, dtype=torch.float64)


def _comp2_stats_for_loader(
    trainer: EggrollESTrainer,
    loader,
    max_eval_batches: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "residual_energy_psd_theta1_only": float("nan"),
        "residual_energy_psd_theta1_plus_theta2": float("nan"),
        "delta_residual_energy_psd": float("nan"),
        "comp2_energy_ratio": float("nan"),
        "comp2_energy_ratio_invalid_reason": "",
        "h1_energy_weighted": float("nan"),
        "h2_energy_weighted": float("nan"),
        "comp2_amp_lin": float("nan"),
        "comp2_amp_lin_mean": float("nan"),
        "comp2_amp_frac_mean": float("nan"),
        "comp2_log_amp_mean": float("nan"),
        "comp2_penalty_term_mean": float("nan"),
        "frac_nonfinite_h": float("nan"),
        "frac_nonfinite_h_theta1_only": float("nan"),
        "frac_nonfinite_h_theta1_plus_theta2": float("nan"),
        "frac_nonfinite_resid": float("nan"),
        "frac_nonfinite_resid_theta1_only": float("nan"),
        "frac_nonfinite_resid_theta1_plus_theta2": float("nan"),
        "frac_nonfinite_psd": float("nan"),
        "theta_stats": {},
        "synth_env_exp_clip_count": 0.0,
        "synth_env_exp_clip_frac": 0.0,
        "comp2_invalid_reason": "",
    }
    for k in _CLASS_IDS:
        out[f"residual_energy_psd_k{k}_theta1_only"] = float("nan")
        out[f"residual_energy_psd_k{k}_theta1_plus_theta2"] = float("nan")
        out[f"delta_residual_energy_psd_k{k}"] = float("nan")
        out[f"comp2_energy_ratio_k{k}"] = float("nan")
        out[f"h1_energy_weighted_k{k}"] = float("nan")
        out[f"h2_energy_weighted_k{k}"] = float("nan")
        out[f"comp2_amp_lin_k{k}"] = float("nan")
        out[f"comp2_amp_frac_mean_k{k}"] = float("nan")
        out[f"comp2_log_amp_mean_k{k}"] = float("nan")

    refs = _get_refs(trainer)
    freqs, inv_ref, psd_ref, target_scalers, feature_scalers = refs
    p5 = param5_layout("angle")
    ds = loader.dataset
    k_src = getattr(ds, "k_raw", None)
    k_raw = np.asarray(k_src) if k_src is not None else None
    sub_idx = getattr(ds, "indices", None)
    base_ds = getattr(ds, "dataset", None)
    base_k_src = getattr(base_ds, "k_raw", None) if base_ds is not None else None
    base_k_raw = np.asarray(base_k_src) if base_k_src is not None else None

    cfg = trainer.config
    use_oracle = str(getattr(cfg, "comp2_gating", "none")).lower() == "oracle"
    resid_w = str(getattr(cfg, "residual_weighting", "none")).lower()

    psd1_sum = 0.0
    psd2_sum = 0.0
    in_sum = 0.0
    in_n = 0
    sum_ratio = 0.0
    sum_amp = 0.0
    sum_frac = 0.0
    sum_log_amp = 0.0
    sum_penalty = 0.0
    n = 0
    ratio_den = 0
    h1e_sum = 0.0
    h2e_sum = 0.0
    h_energy_n = 0
    amp_den = 0
    frac_den = 0
    log_den = 0
    pen_den = 0
    class_psd = {k: {"e1": 0.0, "e2": 0.0, "n": 0.0} for k in _CLASS_IDS}
    class_sum: dict[int, dict[str, float]] = {
        k: {
            "ratio": 0.0,
            "h1e": 0.0,
            "h2e": 0.0,
            "amp": 0.0,
            "amp_frac": 0.0,
            "log_amp": 0.0,
            "ratio_n": 0.0,
            "e_n": 0.0,
            "amp_n": 0.0,
            "frac_n": 0.0,
            "log_n": 0.0,
        }
        for k in _CLASS_IDS
    }
    theta_stats_global = _theta_stats_init()
    synth_clip_count = 0.0
    synth_clip_n = 0
    invalid_reason = ""
    warning_reason = ""
    ratio_invalid_reason = ""
    has_nonfinite_resid_metric = False
    nf_h1 = 0
    nf_hf = 0
    nf_r1 = 0
    nf_rf = 0
    nf_w = 0
    den_h1 = 0
    den_hf = 0
    den_r1 = 0
    den_rf = 0
    den_w = 0

    cursor = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_eval_batches:
                break
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                continue
            xb, _, _ = trainer._unpack_batch(batch)
            pred = point_head(trainer._predict_batch(xb).float(), cfg)
            ctx = trainer._batch_physics(trainer._physics_ctx_for_gen(cfg.generations))
            kb, cursor = _maybe_get_k(
                batch,
                cursor,
                k_raw,
                base_k_raw,
                sub_idx,
                trainer.device,
            )
            bs = len(pred)
            mask = (kb == 1).double() if use_oracle else torch.ones_like(kb, dtype=torch.float64)
            result = reconstruct(pred, cfg, target_scalers, freqs, ctx, labels=kb, debug=True)
            y1, y2 = result.params, result.secondary_params
            h1, h2, h_full = result.primary, result.secondary, result.total
            synth_clip_count += result.clip_count
            synth_clip_n += bs * len(freqs) * (1 + int(y2 is not None))
            _theta_stats_update(theta_stats_global, y1, result.raw_params)
            x_phys = inverse_feature_scaling_tensor(xb, feature_scalers).squeeze(1)
            x_phys[..., [0, -1]] = 0
            resid1 = x_phys - h1
            residf = x_phys - h_full
            e_psd_1 = _weighted_resid_energy(resid1, resid_w, inv_ref, psd_ref)
            e_psd_f = _weighted_resid_energy(residf, resid_w, inv_ref, psd_ref)
            e_in = _weighted_resid_energy(x_phys, resid_w, inv_ref, psd_ref)

            h1_fin = torch.isfinite(h1)
            hf_fin = torch.isfinite(h_full)
            r1_fin = torch.isfinite(resid1)
            rf_fin = torch.isfinite(residf)
            w_ref = _residual_weights_like(residf, resid_w, inv_ref, psd_ref)
            w_fin = torch.isfinite(w_ref)

            nf_h1 += int((~h1_fin).sum().item())
            nf_hf += int((~hf_fin).sum().item())
            nf_r1 += int((~r1_fin).sum().item())
            nf_rf += int((~rf_fin).sum().item())
            nf_w += int((~w_fin).sum().item())
            den_h1 += int(h1_fin.numel())
            den_hf += int(hf_fin.numel())
            den_r1 += int(r1_fin.numel())
            den_rf += int(rf_fin.numel())
            den_w += int(w_fin.numel())

            if not bool(h1_fin.all().item() and hf_fin.all().item() and r1_fin.all().item() and rf_fin.all().item() and w_fin.all().item()):
                has_nonfinite_resid_metric = True

            e1_fin = torch.isfinite(e_psd_1)
            ef_fin = torch.isfinite(e_psd_f)
            ein_fin = torch.isfinite(e_in)
            if not bool(e1_fin.all().item() and ef_fin.all().item()):
                has_nonfinite_resid_metric = True
            if e1_fin.any():
                psd1_sum += float(e_psd_1[e1_fin].sum().item())
            if ef_fin.any():
                psd2_sum += float(e_psd_f[ef_fin].sum().item())
            if ein_fin.any():
                in_sum += float(e_in[ein_fin].sum().item())
                in_n += int(ein_fin.sum().item())

            e1 = _weighted_template_energy(h1, resid_w, inv_ref, psd_ref).to(torch.float64)
            e2 = _weighted_template_energy(h2, resid_w, inv_ref, psd_ref).to(torch.float64)
            e2_eff = e2 * mask
            ratio, ratio_valid, ratio_tiny, ratio_reason = comp2_energy_ratio_tensor(
                e1, e2_eff, eps=1e-9
            )
            if ratio_reason:
                ratio_invalid_reason = _append_reason(ratio_invalid_reason, ratio_reason)
            if not bool((torch.isfinite(e1) & torch.isfinite(e2_eff)).all().item()):
                warning_reason = _append_reason(warning_reason, "non-finite comp2 energy ratio inputs")
            if ratio_valid.any():
                sum_ratio += float(ratio[ratio_valid].sum().item())
                ratio_den += int(ratio_valid.sum().item())
            e_fin = torch.isfinite(e1) & torch.isfinite(e2_eff)
            if e_fin.any():
                h1e_sum += float(e1[e_fin].sum().item())
                h2e_sum += float(e2_eff[e_fin].sum().item())
                h_energy_n += int(e_fin.sum().item())

            if y2 is not None:
                amp2 = torch.abs(y2[..., p5["log_amp"]].to(torch.float64)) * mask
                amp2_frac = amp_frac_from_linear(amp2, amp_max=amp_max_value()) * mask
                log_amp2 = torch.log1p(torch.clamp(amp2, min=0.0)) * mask
                if use_oracle:
                    active = mask > 0
                else:
                    active = torch.ones_like(mask, dtype=torch.bool)
                if active.any():
                    sum_amp += float(amp2[active].sum().item())
                    sum_frac += float(amp2_frac[active].sum().item())
                    sum_log_amp += float(log_amp2[active].sum().item())
                    amp_den += int(active.sum().item())
                    frac_den += int(active.sum().item())
                    log_den += int(active.sum().item())
                denom = torch.clamp(mask.sum(), min=1.0) if use_oracle else float(bs)
                sum_penalty += float((e2_eff.sum() / denom).item()) * float(getattr(cfg, "lambda_comp2", 0.0))
                pen_den += 1

            n += bs

            for k in _CLASS_IDS:
                m = kb == k
                nk = int(m.sum().item())
                if nk <= 0:
                    continue
                class_psd[k]["n"] += float(nk)
                m1 = m & e1_fin
                mf = m & ef_fin
                if m1.any():
                    class_psd[k]["e1"] += float(e_psd_1[m1].sum().item())
                if mf.any():
                    class_psd[k]["e2"] += float(e_psd_f[mf].sum().item())
                rv = ratio_valid & m
                if rv.any():
                    class_sum[k]["ratio"] += float(ratio[rv].sum().item())
                    class_sum[k]["ratio_n"] += float(rv.sum().item())
                ev = e_fin & m
                if ev.any():
                    class_sum[k]["h1e"] += float(e1[ev].sum().item())
                    class_sum[k]["h2e"] += float(e2_eff[ev].sum().item())
                    class_sum[k]["e_n"] += float(ev.sum().item())
                if y2 is not None:
                    class_sum[k]["amp"] += float(amp2[m].sum().item())
                    class_sum[k]["amp_frac"] += float(amp2_frac[m].sum().item())
                    class_sum[k]["log_amp"] += float(log_amp2[m].sum().item())
                    class_sum[k]["amp_n"] += float(nk)
                    class_sum[k]["frac_n"] += float(nk)
                    class_sum[k]["log_n"] += float(nk)

    frac_nf_h1 = float(nf_h1 / den_h1) if den_h1 > 0 else float("nan")
    frac_nf_hf = float(nf_hf / den_hf) if den_hf > 0 else float("nan")
    frac_nf_r1 = float(nf_r1 / den_r1) if den_r1 > 0 else float("nan")
    frac_nf_rf = float(nf_rf / den_rf) if den_rf > 0 else float("nan")
    frac_nf_w = float(nf_w / den_w) if den_w > 0 else float("nan")
    out["frac_nonfinite_h_theta1_only"] = frac_nf_h1
    out["frac_nonfinite_h_theta1_plus_theta2"] = frac_nf_hf
    out["frac_nonfinite_h"] = frac_nf_hf
    out["frac_nonfinite_resid_theta1_only"] = frac_nf_r1
    out["frac_nonfinite_resid_theta1_plus_theta2"] = frac_nf_rf
    out["frac_nonfinite_resid"] = frac_nf_rf
    out["frac_nonfinite_psd"] = frac_nf_w

    resid_invalid = bool(has_nonfinite_resid_metric)
    if (
        (np.isfinite(frac_nf_hf) and frac_nf_hf > 0.0)
        or (np.isfinite(frac_nf_rf) and frac_nf_rf > 0.0)
        or (np.isfinite(frac_nf_w) and frac_nf_w > 0.0)
    ):
        resid_invalid = True
    if resid_invalid:
        invalid_reason = _append_reason(invalid_reason, "nonfinite_residual_metric")

    if n > 0:
        out["residual_energy_psd_theta1_only"] = psd1_sum / float(n)
        out["residual_energy_psd_theta1_plus_theta2"] = psd2_sum / float(n)
        out["delta_residual_energy_psd"] = out["residual_energy_psd_theta1_only"] - out["residual_energy_psd_theta1_plus_theta2"]
    if ratio_den > 0:
        out["comp2_energy_ratio"] = sum_ratio / float(ratio_den)
    if h_energy_n > 0:
        out["h1_energy_weighted"] = h1e_sum / float(h_energy_n)
        out["h2_energy_weighted"] = h2e_sum / float(h_energy_n)
    if amp_den > 0:
        out["comp2_amp_lin"] = sum_amp / float(amp_den)
        out["comp2_amp_lin_mean"] = out["comp2_amp_lin"]
    if frac_den > 0:
        out["comp2_amp_frac_mean"] = sum_frac / float(frac_den)
    if log_den > 0:
        out["comp2_log_amp_mean"] = sum_log_amp / float(log_den)
    if pen_den > 0:
        out["comp2_penalty_term_mean"] = sum_penalty / float(pen_den)
    out["synth_env_exp_clip_count"] = float(synth_clip_count)
    out["synth_env_exp_clip_frac"] = (
        float(synth_clip_count / max(1, synth_clip_n)) if synth_clip_n > 0 else float("nan")
    )
    out["theta_stats"] = {"global": _theta_stats_finalize(theta_stats_global)}
    if n > 0 and not resid_invalid:
        resid_full = float(out["residual_energy_psd_theta1_plus_theta2"])
        mean_input_energy = float(in_sum / max(in_n, 1)) if in_n > 0 else float("nan")
        if (
            np.isfinite(resid_full)
            and resid_full < 1e-12
            and np.isfinite(float(out["frac_nonfinite_resid"]))
            and float(out["frac_nonfinite_resid"]) == 0.0
            and np.isfinite(mean_input_energy)
            and mean_input_energy > 0.0
        ):
            resid_invalid = True
            invalid_reason = _append_reason(invalid_reason, "suspicious_zero_residual")

    if resid_invalid:
        out["residual_energy_psd_theta1_only"] = float("nan")
        out["residual_energy_psd_theta1_plus_theta2"] = float("nan")
        out["delta_residual_energy_psd"] = float("nan")
        for k in _CLASS_IDS:
            out[f"residual_energy_psd_k{k}_theta1_only"] = float("nan")
            out[f"residual_energy_psd_k{k}_theta1_plus_theta2"] = float("nan")
            out[f"delta_residual_energy_psd_k{k}"] = float("nan")

    out["comp2_invalid_reason"] = invalid_reason
    out["comp2_energy_ratio_invalid_reason"] = ratio_invalid_reason
    out["comp2_warning_reason"] = warning_reason
    for k in _CLASS_IDS:
        nk = int(class_psd[k]["n"])
        if nk <= 0:
            continue
        if not resid_invalid:
            out[f"residual_energy_psd_k{k}_theta1_only"] = class_psd[k]["e1"] / float(nk)
            out[f"residual_energy_psd_k{k}_theta1_plus_theta2"] = class_psd[k]["e2"] / float(nk)
            out[f"delta_residual_energy_psd_k{k}"] = out[f"residual_energy_psd_k{k}_theta1_only"] - out[f"residual_energy_psd_k{k}_theta1_plus_theta2"]
        if class_sum[k]["ratio_n"] > 0:
            out[f"comp2_energy_ratio_k{k}"] = class_sum[k]["ratio"] / float(class_sum[k]["ratio_n"])
        if class_sum[k]["e_n"] > 0:
            out[f"h1_energy_weighted_k{k}"] = class_sum[k]["h1e"] / float(class_sum[k]["e_n"])
            out[f"h2_energy_weighted_k{k}"] = class_sum[k]["h2e"] / float(class_sum[k]["e_n"])
        if class_sum[k]["amp_n"] > 0:
            out[f"comp2_amp_lin_k{k}"] = class_sum[k]["amp"] / float(class_sum[k]["amp_n"])
        if class_sum[k]["frac_n"] > 0:
            out[f"comp2_amp_frac_mean_k{k}"] = class_sum[k]["amp_frac"] / float(class_sum[k]["frac_n"])
        if class_sum[k]["log_n"] > 0:
            out[f"comp2_log_amp_mean_k{k}"] = class_sum[k]["log_amp"] / float(class_sum[k]["log_n"])
    return out


def _merge_comp2_stats(
    trainer: EggrollESTrainer,
    train_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    max_eval_batches: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_extra = _comp2_stats_for_loader(trainer, trainer.train_loader, max_eval_batches)
    test_loader = trainer.val_loader or trainer.train_loader
    test_extra = _comp2_stats_for_loader(trainer, test_loader, max_eval_batches)
    train_metrics = dict(train_metrics)
    test_metrics = dict(test_metrics)
    train_metrics.update(train_extra)
    test_metrics.update(test_extra)
    train_metrics["residual_energy_psd"] = train_metrics.get("residual_energy_psd_theta1_plus_theta2", train_metrics.get("residual_energy_psd", float("nan")))
    test_metrics["residual_energy_psd"] = test_metrics.get("residual_energy_psd_theta1_plus_theta2", test_metrics.get("residual_energy_psd", float("nan")))
    for k in _CLASS_IDS:
        key = f"residual_energy_psd_k{k}"
        train_metrics[key] = train_metrics.get(f"{key}_theta1_plus_theta2", train_metrics.get(key, float("nan")))
        test_metrics[key] = test_metrics.get(f"{key}_theta1_plus_theta2", test_metrics.get(key, float("nan")))
    for mk in ("train_metrics", "test_metrics"):
        m = train_metrics if mk == "train_metrics" else test_metrics
        reason = str(m.get("comp2_invalid_reason", "")).strip()
        if reason:
            m["invalid_reason"] = _append_reason(m.get("invalid_reason"), reason)
    return train_metrics, test_metrics


def _evaluate_train_and_test(
    trainer: EggrollESTrainer,
    max_eval_batches: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    old_val = trainer.val_loader
    training = trainer.model.training
    trainer.model.eval()
    try:
        test_metrics = _evaluate_run(trainer, max_eval_batches=max_eval_batches)
        trainer.val_loader = None
        train_metrics = _evaluate_run(trainer, max_eval_batches=max_eval_batches)
        trainer.val_loader = old_val
        return _merge_comp2_stats(trainer, train_metrics, test_metrics, max_eval_batches)
    finally:
        trainer.val_loader = old_val
        trainer.model.train(training)



def _save_plots(
    trainer: EggrollESTrainer,
    outdir: Path,
    split: str,
    num_plots: int,
    max_eval_batches: int,
    selection_mode: str = "per_class",
    example_seed: int | None = None,
    allowed_ids: set[str] | None = None,
    allowed_indices: set[int] | None = None,
    rows_out: Path | None = None,
) -> int:
    if num_plots <= 0:
        return 0
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return 0

    loader = trainer.train_loader if split == "train" else (trainer.val_loader or trainer.train_loader)
    refs = _get_refs(trainer)
    freqs, inv_ref, psd_ref, target_scalers, feature_scalers = refs
    cfg = trainer.config
    resid_w = str(getattr(cfg, "residual_weighting", "none")).lower()
    p5 = param5_layout("angle")

    saved = 0
    per_class_saved = {k: 0 for k in _CLASS_IDS}
    rows: list[dict[str, Any]] = []
    ds = loader.dataset
    k_src = getattr(ds, "k_raw", None)
    i_src = getattr(ds, "event_ids", None)
    k_raw = np.asarray(k_src) if k_src is not None else None
    i_raw = np.asarray(i_src) if i_src is not None else None
    sub_idx = getattr(ds, "indices", None)
    base_ds = getattr(ds, "dataset", None)
    base_k_src = getattr(base_ds, "k_raw", None) if base_ds is not None else None
    base_i_src = getattr(base_ds, "event_ids", None) if base_ds is not None else None
    base_k_raw = np.asarray(base_k_src) if base_k_src is not None else None
    base_i_raw = np.asarray(base_i_src) if base_i_src is not None else None
    cursor = 0

    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_eval_batches:
                break
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                continue
            xb, _, _ = trainer._unpack_batch(batch)
            cursor_start = cursor
            kb, cursor = _maybe_get_k(
                batch,
                cursor,
                k_raw,
                base_k_raw,
                sub_idx,
                trainer.device,
            )
            pred = point_head(trainer._predict_batch(xb).float(), cfg)
            ctx = trainer._batch_physics(trainer._physics_ctx_for_gen(cfg.generations))
            result = reconstruct(pred, cfg, target_scalers, freqs, ctx, labels=kb)
            y1, h_tot = result.params, result.total
            yb = batch[1].to(trainer.device, non_blocking=True).float()
            y_true, _ = decode_param5_pred(yb, target_scalers)
            x_c = inverse_feature_scaling_tensor(xb, feature_scalers).squeeze(1)
            x_c[..., [0, -1]] = 0
            resid = x_c - h_tot

            for j in range(int(xb.shape[0])):
                k = int(kb[j].item()) if j < kb.shape[0] else -1
                sample_idx = cursor_start + j
                if sub_idx is not None and sample_idx < len(sub_idx):
                    global_idx = int(sub_idx[sample_idx])
                else:
                    global_idx = int(sample_idx)
                if allowed_indices is not None and global_idx not in allowed_indices:
                    continue
                if i_raw is not None and 0 <= sample_idx < len(i_raw):
                    sid = str(i_raw[sample_idx])
                elif base_i_raw is not None and 0 <= global_idx < len(base_i_raw):
                    sid = str(base_i_raw[global_idx])
                else:
                    sid = f"idx:{sample_idx}"
                if allowed_ids is not None and sid not in allowed_ids:
                    continue
                if selection_mode == "report":
                    e = _weighted_template_energy(
                        resid[j : j + 1], resid_w, inv_ref, psd_ref
                    )
                    score = float(e.reshape(-1)[0].item()) if e.numel() else float("nan")
                    rows.append(
                        {
                            "k": int(k),
                            "score": score,
                            "sid": sid,
                            "x": x_c[j].detach().cpu().numpy(),
                            "h": h_tot[j].detach().cpu().numpy(),
                            "r": resid[j].detach().cpu().numpy(),
                            "true_amp": float(y_true[j, p5["log_amp"]].item()),
                            "true_log_amp": float(math.log1p(max(0.0, float(y_true[j, p5["log_amp"]].item())))),
                            "pred_amp": float(y1[j, p5["log_amp"]].item()),
                            "true_phi": float(y_true[j, p5["phi_angle"]].item()),
                            "pred_phi": float(y1[j, p5["phi_angle"]].item()),
                            "phi_err": float(
                                (
                                    (float(y1[j, p5["phi_angle"]].item()) - float(y_true[j, p5["phi_angle"]].item()) + math.pi)
                                    % (2.0 * math.pi)
                                )
                                - math.pi
                            ),
                            "true_f0": float(y_true[j, p5["log_f0"]].item()),
                            "pred_f0": float(y1[j, p5["log_f0"]].item()),
                            "true_gamma": float(y_true[j, p5["log_gamma"]].item()),
                            "pred_gamma": float(y1[j, p5["log_gamma"]].item()),
                            "true_log_gamma": float(math.log(max(1e-12, float(y_true[j, p5["log_gamma"]].item())))),
                            "pred_log_gamma": float(math.log(max(1e-12, float(y1[j, p5["log_gamma"]].item())))),
                            "true_t0": float(y_true[j, p5["t0"]].item()),
                            "pred_t0": float(y1[j, p5["t0"]].item()),
                        }
                    )
                else:
                    if k not in _CLASS_IDS or per_class_saved[k] >= num_plots:
                        continue
                    fig, ax = plt.subplots(figsize=(6, 3))
                    f = freqs.detach().cpu().numpy()
                    ax.plot(f, np.abs(x_c[j].detach().cpu().numpy()), label="input")
                    ax.plot(f, np.abs(h_tot[j].detach().cpu().numpy()), label="template")
                    ax.plot(f, np.abs(resid[j].detach().cpu().numpy()), label="residual")
                    ax.set_title(f"{split} k{k} sample{per_class_saved[k]}")
                    ax.set_xlabel("f")
                    ax.set_ylabel("|.|")
                    ax.legend(loc="best", fontsize=8)
                    fig.tight_layout()
                    out_path = plots_dir / f"{split}_k{k}_sample{per_class_saved[k]}.png"
                    fig.savefig(out_path, dpi=110)
                    plt.close(fig)
                    per_class_saved[k] += 1
                    saved += 1
            if selection_mode != "report" and all(per_class_saved[k] >= num_plots for k in _CLASS_IDS):
                break
    if selection_mode == "report" and rows:
        f = freqs.detach().cpu().numpy()
        rng = np.random.default_rng(0 if example_seed is None else int(example_seed))
        picked: list[tuple[str, int]] = []
        used: set[int] = set()
        hardest = sorted(
            list(range(len(rows))),
            key=lambda i: float(rows[i]["score"]),
            reverse=True,
        )
        worst_n = min(6, len(hardest))
        for i in hardest[:worst_n]:
            if i in used:
                continue
            picked.append(("hard", int(i)))
            used.add(int(i))
        koi = [i for i, r in enumerate(rows) if int(r["k"]) == 1 and i not in used]
        for i in koi[:2]:
            picked.append(("koi", int(i)))
            used.add(int(i))
        nonk = [i for i, r in enumerate(rows) if int(r["k"]) in (0, 2, 3) and i not in used]
        if nonk:
            choose_n = min(max(0, int(num_plots) - len(picked)), len(nonk))
            sel = rng.choice(np.asarray(nonk, dtype=np.int64), size=choose_n, replace=False)
            for v in np.atleast_1d(sel).tolist():
                iv = int(v)
                if iv in used:
                    continue
                picked.append(("rand", iv))
                used.add(iv)
        max_keep = max(1, max(int(num_plots), worst_n))
        for idx, (cat, i) in enumerate(picked[:max_keep]):
            row = rows[int(i)]
            sid = str(row.get("sid", f"idx{i}"))
            sid_safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", sid).strip("-")
            sid_safe = sid_safe[:80] if sid_safe else f"idx{i}"
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(f, np.abs(row["x"]), label="input")
            ax.plot(f, np.abs(row["h"]), label="template")
            ax.plot(f, np.abs(row["r"]), label="residual")
            ax.set_title(
                f"{split} report idx{idx:02d} {cat} k{int(row['k'])} sid={sid_safe} score={float(row['score']):.3e}"
            )
            ax.set_xlabel("f")
            ax.set_ylabel("|.|")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            out_path = plots_dir / f"{split}_report_{idx:02d}_{cat}_k{int(row['k'])}_{sid_safe}.png"
            fig.savefig(out_path, dpi=110)
            plt.close(fig)
            saved += 1
        if rows_out is not None:
            try:
                rows_out.parent.mkdir(parents=True, exist_ok=True)
                slim_rows = [
                    {
                        "k": int(r["k"]),
                        "score": float(r["score"]),
                        "sid": str(r["sid"]),
                        "true_log_amp": float(r["true_log_amp"]),
                        "phi_err": float(r["phi_err"]),
                        "true_f0": float(r["true_f0"]),
                        "pred_f0": float(r["pred_f0"]),
                        "true_log_gamma": float(r["true_log_gamma"]),
                        "pred_log_gamma": float(r["pred_log_gamma"]),
                        "true_t0_ms": 1.0e3 * float(r["true_t0"]),
                        "pred_t0_ms": 1.0e3 * float(r["pred_t0"]),
                    }
                    for r in rows
                ]
                rows_out.write_text(
                    json.dumps(slim_rows, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
            except Exception:
                pass
    return saved


def _log_saved_plot_examples(
    logger: RunLogger,
    outdir: Path,
    limit: int,
    step: int,
) -> None:
    if not logger.enabled or limit <= 0:
        return
    plots_dir = outdir / "plots"
    if not plots_dir.exists():
        return
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for png in sorted(plots_dir.glob("*.png"))[:limit]:
        try:
            img = plt.imread(png)
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.imshow(img)
            ax.set_title(png.stem)
            ax.axis("off")
            fig.tight_layout()
            logger.log_figure(f"examples/{png.stem}", fig, step=step)
            plt.close(fig)
        except Exception:
            continue
    logger.flush()


def _write_readme(outdir: Path, cfg: ESConfig, args: argparse.Namespace) -> None:
    preset_line = (
        f"--preset {args.preset} "
        if str(getattr(args, "preset", "none")) != "none"
        else ""
    )
    lines = [
        "Baseline Freeze Artifacts",
        "=========================",
        "",
        "Files:",
        "- config_resolved.json: resolved CLI args, ES config, and derived runtime settings.",
        "- env.json: git/python/torch/platform environment metadata.",
        "- metrics.json: train/test evaluation metrics (global + per-class).",
        "- checkpoint/: saved checkpoint from this run.",
        "- plots/: optional spectra plots when --num_plots > 0 and matplotlib is available.",
        "",
        "Reproduce:",
        f"python scripts/evaluate_baseline.py {preset_line}"
        + " ".join(
            [
                f"--device {cfg.device}",
                f"--seed {cfg.seed}",
                f"--model_name {cfg.model_name}",
                f"--generations {cfg.generations}",
                f"--population_size {cfg.population_size}",
                f"--eval_batches_per_member {cfg.eval_batches_per_member}",
                f"--train_batch_size {cfg.train_batch_size}",
                f"--phi_head {cfg.phi_head}",
                f"--two_component {int(bool(cfg.two_component))}",
                f"--comp2_mode {getattr(cfg, 'comp2_mode', 'lognormal')}",
                f"--comp2_gating {cfg.comp2_gating}",
                f"--lambda_comp2 {cfg.lambda_comp2}",
                f"--lambda_comp2_softcap {getattr(cfg, 'lambda_comp2_softcap', 0.0)}",
                f"--comp2_log_amp_softcap {getattr(cfg, 'comp2_log_amp_softcap', 10.0)}",
                f"--use_physics_residual {int(bool(cfg.use_physics_residual))}",
                f"--residual_weighting {cfg.residual_weighting}",
                f"--lambda_resid {cfg.lambda_resid}",
                f"--max_eval_batches {args.max_eval_batches}",
                f"--num_plots {args.num_plots}",
                f"--log_backend {getattr(cfg, 'log_backend', 'none')}",
                f"--log_interval_steps {getattr(cfg, 'log_interval_steps', 1)}",
                f"--log_examples {getattr(cfg, 'log_examples', 0)}",
                f"--outdir {outdir}",
            ]
        ),
        "",
    ]
    (outdir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def _ab_worstclass(metric: dict[str, Any]) -> float:
    vals = []
    for k in _CLASS_IDS:
        v = metric.get(f"residual_energy_psd_k{k}", float("nan"))
        try:
            fv = float(v)
        except Exception:
            continue
        if np.isfinite(fv):
            vals.append(fv)
    return float(max(vals)) if vals else float("nan")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in cols:
                cols.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _parse_csv_ints(spec: str | None, fallback: list[int]) -> list[int]:
    if spec is None or not str(spec).strip():
        return list(fallback)
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    return vals or list(fallback)


def _parse_csv_floats(spec: str | None, fallback: list[float]) -> list[float]:
    if spec is None or not str(spec).strip():
        return list(fallback)
    vals = [float(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    return vals or list(fallback)


def _is_invalid_eval(row: dict[str, Any]) -> bool:
    if int(_float_or_nan(row.get("test_aborted", 0))) != 0:
        return True
    resid_psd = _float_or_nan(row.get("test_residual_energy_psd"))
    if not np.isfinite(resid_psd):
        return True
    for key in ("test_frac_nonfinite_h", "test_frac_nonfinite_resid", "test_frac_nonfinite_psd"):
        try:
            v = float(row.get(key, float("nan")))
        except Exception:
            continue
        if np.isfinite(v) and v > 0.0:
            return True
    return False


def _stability_worstclass_from_row(row: dict[str, Any]) -> float:
    vals = []
    for k in _CLASS_IDS:
        v = row.get(f"test_residual_energy_psd_k{k}_mean")
        if v is None:
            v = row.get(f"test_residual_energy_psd_k{k}")
        vals.append(_float_or_nan(v))
    vals = [v for v in vals if np.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def _stability_nonkoi_max_from_row(row: dict[str, Any]) -> float:
    vals = []
    for k in (0, 2, 3):
        v = row.get(f"test_residual_energy_psd_k{k}_mean")
        if v is None:
            v = row.get(f"test_residual_energy_psd_k{k}")
        vals.append(_float_or_nan(v))
    vals = [v for v in vals if np.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def _float_or_nan(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _run_ab_compare(args: argparse.Namespace, base_outdir: Path) -> int:
    script = Path(__file__).resolve()
    seeds = _parse_csv_ints(args.seeds, fallback=[int(args.seed)])
    lambda_grid = _parse_csv_floats(args.lambda_comp2_values, fallback=[float(args.lambda_comp2)])
    if not lambda_grid:
        lambda_grid = [float(args.lambda_comp2)]
    common = [
        "--device", str(args.device),
        "--model_name", str(args.model_name),
        "--target_kind", str(args.target_kind),
        "--generations", str(args.generations),
        "--population_size", str(args.population_size),
        "--eval_batches_per_member", str(args.eval_batches_per_member),
        "--eval_batches_per_member_val", str(args.eval_batches_per_member_val),
        "--train_batch_size", str(args.train_batch_size),
        "--materialize_train", str(args.materialize_train),
        "--materialize_test", str(args.materialize_test),
        "--materialize_chunk", str(args.materialize_chunk),
        "--num_workers", str(args.num_workers),
        "--max_eval_batches", str(args.max_eval_batches),
        "--log_interval", str(args.log_interval),
        "--log_backend", str(args.log_backend),
        "--wandb_project", str(args.wandb_project),
        "--wandb_mode", str(args.wandb_mode),
        "--log_interval_steps", str(args.log_interval_steps),
        "--log_examples", str(args.log_examples),
        "--val_interval", str(args.val_interval),
        "--phi_head", str(args.phi_head),
        "--comp2_mode", str(args.comp2_mode),
        "--comp2_init_zero", str(args.comp2_init_zero),
        "--use_physics_residual", str(args.use_physics_residual),
        "--residual_weighting", str(args.residual_weighting),
        "--lambda_resid", str(args.lambda_resid),
        "--lambda_comp2_softcap", str(args.lambda_comp2_softcap),
        "--comp2_log_amp_softcap", str(args.comp2_log_amp_softcap),
        "--num_plots", str(args.num_plots),
        "--plot_split", str(args.plot_split),
        "--safe_mode", str(args.safe_mode),
    ]
    if args.require_device is not None:
        common += ["--require_device", str(args.require_device)]
    if args.log_dir is not None:
        common += ["--log_dir", str(args.log_dir)]
    if args.run_name is not None:
        common += ["--run_name", str(args.run_name)]
    if args.wandb_entity is not None:
        common += ["--wandb_entity", str(args.wandb_entity)]
    if args.wandb_tags is not None:
        common += ["--wandb_tags", str(args.wandb_tags)]
    if str(getattr(args, "preset", "none")) != "none":
        common += ["--preset", str(args.preset)]
    if args.torch_threads is not None:
        common += ["--torch_threads", str(args.torch_threads)]
    if args.torch_interop_threads is not None:
        common += ["--torch_interop_threads", str(args.torch_interop_threads)]

    def _label_lambda(val: float) -> str:
        return str(val).replace("-", "m").replace("+", "").replace(".", "p")

    def _run_one(seed: int, two_component: int, lambda_comp2: float, outdir: Path) -> dict[str, Any] | None:
        cmd = [sys.executable, str(script), "--outdir", str(outdir)] + common + [
            "--seed", str(seed),
            "--two_component", str(two_component),
            "--comp2_gating", "none",
            "--lambda_comp2", str(lambda_comp2),
        ]
        cp = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
        if int(cp.returncode) != 0:
            return None
        metrics_path = outdir / "metrics.json"
        if not metrics_path.exists():
            return None
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8")).get("test_eval", {})
        except Exception:
            return None

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        a_outdir = base_outdir / f"seed{seed}" / "A_single"
        a_test = _run_one(seed=seed, two_component=0, lambda_comp2=0.0, outdir=a_outdir)
        if a_test is None:
            return 1
        row_a = {
            "seed": int(seed),
            "variant": "A",
            "phi_head": str(args.phi_head),
            "comp2_mode": str(args.comp2_mode),
            "two_component": 0,
            "comp2_gating": "none",
            "use_physics_residual": int(args.use_physics_residual),
            "residual_weighting": str(args.residual_weighting),
            "lambda_resid": float(args.lambda_resid),
            "lambda_comp2": 0.0,
            "test_residual_energy_psd": _float_or_nan(a_test.get("residual_energy_psd")),
            "test_residual_energy_psd_k0": _float_or_nan(a_test.get("residual_energy_psd_k0")),
            "test_residual_energy_psd_k1": _float_or_nan(a_test.get("residual_energy_psd_k1")),
            "test_residual_energy_psd_k2": _float_or_nan(a_test.get("residual_energy_psd_k2")),
            "test_residual_energy_psd_k3": _float_or_nan(a_test.get("residual_energy_psd_k3")),
            "test_residual_energy_psd_worstclass": _ab_worstclass(a_test),
            "test_phi_circ_mae_rad": _float_or_nan(a_test.get("phi_circ_mae_rad")),
            "test_invalid_reason": str(a_test.get("invalid_reason", "")),
            "test_aborted": int(a_test.get("aborted", 0)),
            "test_used_fallback_metrics": int(a_test.get("used_fallback_metrics", 0)),
            "test_frac_nonfinite_h": _float_or_nan(a_test.get("frac_nonfinite_h")),
            "test_frac_nonfinite_resid": _float_or_nan(a_test.get("frac_nonfinite_resid")),
            "test_frac_nonfinite_psd": _float_or_nan(a_test.get("frac_nonfinite_psd")),
            "test_comp2_energy_ratio": _float_or_nan(a_test.get("comp2_energy_ratio")),
            "test_comp2_energy_ratio_invalid_reason": str(a_test.get("comp2_energy_ratio_invalid_reason", "")),
            "test_h1_energy_weighted": _float_or_nan(a_test.get("h1_energy_weighted")),
            "test_h2_energy_weighted": _float_or_nan(a_test.get("h2_energy_weighted")),
            "test_h1_energy_weighted_k1": _float_or_nan(a_test.get("h1_energy_weighted_k1")),
            "test_h2_energy_weighted_k1": _float_or_nan(a_test.get("h2_energy_weighted_k1")),
            "test_comp2_energy_ratio_k1": _float_or_nan(a_test.get("comp2_energy_ratio_k1")),
            "test_comp2_log_amp_mean": _float_or_nan(a_test.get("comp2_log_amp_mean")),
            "test_comp2_log_amp_mean_k1": _float_or_nan(a_test.get("comp2_log_amp_mean_k1")),
            "test_comp2_penalty_term_mean": _float_or_nan(a_test.get("comp2_penalty_term_mean")),
        }
        row_a["invalid"] = int(_is_invalid_eval(row_a))
        rows.append(row_a)

        for lam in lambda_grid:
            b_outdir = base_outdir / f"seed{seed}" / f"B_two_component_lambda{_label_lambda(lam)}"
            b_test = _run_one(seed=seed, two_component=1, lambda_comp2=float(lam), outdir=b_outdir)
            if b_test is None:
                return 1
            row_b = {
                "seed": int(seed),
                "variant": "B",
                "phi_head": str(args.phi_head),
                "comp2_mode": str(args.comp2_mode),
                "two_component": 1,
                "comp2_gating": "none",
                "use_physics_residual": int(args.use_physics_residual),
                "residual_weighting": str(args.residual_weighting),
                "lambda_resid": float(args.lambda_resid),
                "lambda_comp2": float(lam),
                "test_residual_energy_psd": _float_or_nan(b_test.get("residual_energy_psd")),
                "test_residual_energy_psd_k0": _float_or_nan(b_test.get("residual_energy_psd_k0")),
                "test_residual_energy_psd_k1": _float_or_nan(b_test.get("residual_energy_psd_k1")),
                "test_residual_energy_psd_k2": _float_or_nan(b_test.get("residual_energy_psd_k2")),
                "test_residual_energy_psd_k3": _float_or_nan(b_test.get("residual_energy_psd_k3")),
                "test_residual_energy_psd_worstclass": _ab_worstclass(b_test),
                "test_phi_circ_mae_rad": _float_or_nan(b_test.get("phi_circ_mae_rad")),
                "test_invalid_reason": str(b_test.get("invalid_reason", "")),
                "test_aborted": int(b_test.get("aborted", 0)),
                "test_used_fallback_metrics": int(b_test.get("used_fallback_metrics", 0)),
                "test_frac_nonfinite_h": _float_or_nan(b_test.get("frac_nonfinite_h")),
                "test_frac_nonfinite_resid": _float_or_nan(b_test.get("frac_nonfinite_resid")),
                "test_frac_nonfinite_psd": _float_or_nan(b_test.get("frac_nonfinite_psd")),
                "test_comp2_energy_ratio": _float_or_nan(b_test.get("comp2_energy_ratio")),
                "test_comp2_energy_ratio_invalid_reason": str(b_test.get("comp2_energy_ratio_invalid_reason", "")),
                "test_h1_energy_weighted": _float_or_nan(b_test.get("h1_energy_weighted")),
                "test_h2_energy_weighted": _float_or_nan(b_test.get("h2_energy_weighted")),
                "test_h1_energy_weighted_k1": _float_or_nan(b_test.get("h1_energy_weighted_k1")),
                "test_h2_energy_weighted_k1": _float_or_nan(b_test.get("h2_energy_weighted_k1")),
                "test_comp2_energy_ratio_k1": _float_or_nan(b_test.get("comp2_energy_ratio_k1")),
                "test_comp2_log_amp_mean": _float_or_nan(b_test.get("comp2_log_amp_mean")),
                "test_comp2_log_amp_mean_k1": _float_or_nan(b_test.get("comp2_log_amp_mean_k1")),
                "test_comp2_penalty_term_mean": _float_or_nan(b_test.get("comp2_penalty_term_mean")),
            }
            row_b["invalid"] = int(_is_invalid_eval(row_b))
            rows.append(row_b)

    _write_csv(base_outdir / "compare_per_seed.csv", rows)

    group_cols = (
        "variant",
        "phi_head",
        "comp2_mode",
        "two_component",
        "comp2_gating",
        "use_physics_residual",
        "residual_weighting",
        "lambda_resid",
        "lambda_comp2",
    )
    metric_cols = [
        c
        for c in rows[0].keys()
        if c.startswith("test_") and c not in {"test_invalid_reason"}
    ]
    agg_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(c) for c in group_cols)
        grouped.setdefault(key, []).append(row)
    for key, items in grouped.items():
        valid = [r for r in items if int(r.get("invalid", 0)) == 0]
        rec: dict[str, Any] = {c: key[i] for i, c in enumerate(group_cols)}
        rec["invalid_count"] = int(len(items) - len(valid))
        rec["n_valid"] = int(len(valid))
        for col in metric_cols:
            vals = [_float_or_nan(r.get(col)) for r in valid]
            vals = [v for v in vals if np.isfinite(v)]
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals else float("nan")
            rec[f"{col}_std"] = float(np.std(vals)) if vals else float("nan")
        nkm = [rec.get(f"test_residual_energy_psd_k{k}_mean", float("nan")) for k in (0, 2, 3)]
        nkm = [float(v) for v in nkm if np.isfinite(v)]
        rec["test_residual_energy_psd_nonkoi_max_mean"] = float(max(nkm)) if nkm else float("nan")
        agg_rows.append(rec)

    _dump_json(base_outdir / "compare_agg.json", {"rows": agg_rows})

    def _rk(v: Any) -> float:
        fv = _float_or_nan(v)
        return fv if np.isfinite(fv) else float("inf")

    rank_col = str(args.rank_primary)
    if not rank_col.startswith("test_"):
        rank_col = f"test_{rank_col}"
    if not rank_col.endswith("_mean"):
        rank_col = f"{rank_col}_mean"

    ranked = sorted(
        agg_rows,
        key=lambda r: (
            _rk(r.get(rank_col)),
            _rk(r.get("test_residual_energy_psd_worstclass_mean")),
            _rk(r.get("test_residual_energy_psd_nonkoi_max_mean")),
        ),
    )
    rank_rows: list[dict[str, Any]] = []
    for i, row in enumerate(ranked, start=1):
        rr = dict(row)
        rr["rank"] = i
        rank_rows.append(rr)
    _write_csv(base_outdir / "compare_ranked.csv", rank_rows)

    a_rows = [r for r in ranked if str(r.get("variant")) == "A" and int(r.get("n_valid", 0)) > 0]
    b_rows = [r for r in ranked if str(r.get("variant")) == "B" and int(r.get("n_valid", 0)) > 0]
    a_best = a_rows[0] if a_rows else None
    b_best = b_rows[0] if b_rows else None
    a_k1 = _float_or_nan(a_best.get("test_residual_energy_psd_k1_mean")) if a_best else float("nan")
    a_k1_std = _float_or_nan(a_best.get("test_residual_energy_psd_k1_std")) if a_best else float("nan")
    b_k1 = _float_or_nan(b_best.get("test_residual_energy_psd_k1_mean")) if b_best else float("nan")
    b_k1_std = _float_or_nan(b_best.get("test_residual_energy_psd_k1_std")) if b_best else float("nan")
    delta = a_k1 - b_k1 if (math.isfinite(a_k1) and math.isfinite(b_k1)) else float("nan")
    delta_std = (
        math.sqrt(max(0.0, a_k1_std * a_k1_std + b_k1_std * b_k1_std))
        if (math.isfinite(a_k1_std) and math.isfinite(b_k1_std))
        else float("nan")
    )

    lines = [
        "A/B baseline comparison",
        "",
        f"Seeds: {','.join(str(s) for s in seeds)}",
        f"Lambda grid (B): {','.join(str(v) for v in lambda_grid)}",
        f"Rows: {len(rows)}",
        "",
        f"Best A test_residual_energy_psd_k1_mean+/-std: {a_k1} +/- {a_k1_std}",
        f"Best B test_residual_energy_psd_k1_mean+/-std: {b_k1} +/- {b_k1_std}",
        f"delta_residual_energy_psd_k1_mean (A-B): {delta} +/- {delta_std}",
    ]
    if b_best is not None:
        lines += [
            f"Best lambda_comp2: {b_best.get('lambda_comp2')}",
            f"Best B worstclass mean: {b_best.get('test_residual_energy_psd_worstclass_mean')}",
            f"Best B nonkoi max mean: {b_best.get('test_residual_energy_psd_nonkoi_max_mean')}",
            f"Best B n_valid: {b_best.get('n_valid')} invalid_count: {b_best.get('invalid_count')}",
        ]
    lines += [
        "",
        f"Wrote: {base_outdir / 'compare_per_seed.csv'}",
        f"Wrote: {base_outdir / 'compare_agg.json'}",
        f"Wrote: {base_outdir / 'compare_ranked.csv'}",
    ]
    (base_outdir / "compare.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"A/B comparison complete. Outputs in {base_outdir}")
    return 0


def _run_stability_sweep(
    args: argparse.Namespace, base_outdir: Path, provided_flags: set[str]
) -> int:
    script = Path(__file__).resolve()
    seeds = _parse_csv_ints(args.seeds, fallback=[int(args.seed)])
    sigma_vals = [v for v in _parse_csv_floats(args.sigma_values, fallback=[0.003, 0.005, 0.01]) if float(v) > 0.0]
    eval_vals = [v for v in _parse_csv_ints(args.eval_batches_values, fallback=[4, 8]) if int(v) > 0]
    if not sigma_vals:
        sigma_vals = [0.003, 0.005, 0.01]
    if not eval_vals:
        eval_vals = [4, 8]

    common = [
        "--device",
        str(args.device),
        "--model_name",
        str(args.model_name),
        "--target_kind",
        str(args.target_kind),
        "--generations",
        str(args.generations),
        "--population_size",
        str(args.population_size),
        "--eval_batches_per_member_val",
        str(args.eval_batches_per_member_val),
        "--train_batch_size",
        str(args.train_batch_size),
        "--num_workers",
        str(args.num_workers),
        "--max_eval_batches",
        str(args.max_eval_batches),
        "--log_interval",
        str(args.log_interval),
        "--log_backend",
        str(args.log_backend),
        "--wandb_project",
        str(args.wandb_project),
        "--wandb_mode",
        str(args.wandb_mode),
        "--log_interval_steps",
        str(args.log_interval_steps),
        "--log_examples",
        str(args.log_examples),
        "--val_interval",
        str(args.val_interval),
        "--num_plots",
        str(args.num_plots),
        "--plot_split",
        str(args.plot_split),
        "--safe_mode",
        str(args.safe_mode),
        "--preset",
        "subtraction_prod",
        "--two_component",
        "0",
        "--basis_mode",
        "off",
    ]
    if "--materialize_train" in provided_flags:
        common += ["--materialize_train", str(args.materialize_train)]
    if "--materialize_test" in provided_flags:
        common += ["--materialize_test", str(args.materialize_test)]
    if "--materialize_chunk" in provided_flags:
        common += ["--materialize_chunk", str(args.materialize_chunk)]
    if args.require_device is not None:
        common += ["--require_device", str(args.require_device)]
    if args.log_dir is not None:
        common += ["--log_dir", str(args.log_dir)]
    if args.run_name is not None:
        common += ["--run_name", str(args.run_name)]
    if args.wandb_entity is not None:
        common += ["--wandb_entity", str(args.wandb_entity)]
    if args.wandb_tags is not None:
        common += ["--wandb_tags", str(args.wandb_tags)]
    if args.torch_threads is not None:
        common += ["--torch_threads", str(args.torch_threads)]
    if args.torch_interop_threads is not None:
        common += ["--torch_interop_threads", str(args.torch_interop_threads)]

    def _label_float(v: float) -> str:
        return str(v).replace("-", "m").replace("+", "").replace(".", "p")

    def _run_one(seed: int, sigma: float, eval_batches: int, outdir: Path) -> dict[str, Any] | None:
        cmd = [sys.executable, str(script), "--outdir", str(outdir)] + common + [
            "--seed",
            str(seed),
            "--noise_scale",
            str(float(sigma)),
            "--eval_batches_per_member",
            str(int(eval_batches)),
        ]
        cp = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
        if int(cp.returncode) != 0:
            return None
        metrics_path = outdir / "metrics.json"
        if not metrics_path.exists():
            return None
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8")).get("test_eval", {})
        except Exception:
            return None

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for sigma in sigma_vals:
            for eval_batches in eval_vals:
                run_outdir = (
                    base_outdir
                    / f"seed{seed}"
                    / f"sigma{_label_float(float(sigma))}_eb{int(eval_batches)}"
                )
                test = _run_one(
                    seed=int(seed),
                    sigma=float(sigma),
                    eval_batches=int(eval_batches),
                    outdir=run_outdir,
                )
                if test is None:
                    return 1
                row = {
                    "seed": int(seed),
                    "sigma": float(sigma),
                    "eval_batches_per_member": int(eval_batches),
                    "test_residual_energy_psd": _float_or_nan(test.get("residual_energy_psd")),
                    "test_residual_energy_psd_k0": _float_or_nan(test.get("residual_energy_psd_k0")),
                    "test_residual_energy_psd_k1": _float_or_nan(test.get("residual_energy_psd_k1")),
                    "test_residual_energy_psd_k2": _float_or_nan(test.get("residual_energy_psd_k2")),
                    "test_residual_energy_psd_k3": _float_or_nan(test.get("residual_energy_psd_k3")),
                    "test_residual_energy_psd_worstclass": _ab_worstclass(test),
                    "test_residual_energy_psd_nonkoi_max": float("nan"),
                    "test_frac_nonfinite_h": _float_or_nan(test.get("frac_nonfinite_h")),
                    "test_frac_nonfinite_resid": _float_or_nan(test.get("frac_nonfinite_resid")),
                    "test_invalid_reason": str(test.get("invalid_reason", "")),
                    "test_used_fallback_metrics": int(test.get("used_fallback_metrics", 0)),
                    "test_aborted": int(test.get("aborted", 0)),
                }
                row["test_residual_energy_psd_nonkoi_max"] = _stability_nonkoi_max_from_row(row)
                row["invalid"] = int(_is_invalid_eval(row))
                rows.append(row)

    _write_csv(base_outdir / "stability_per_seed.csv", rows)

    group_cols = ("sigma", "eval_batches_per_member")
    metric_cols = [c for c in rows[0].keys() if c.startswith("test_") and c not in {"test_invalid_reason"}]
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(c) for c in group_cols), []).append(row)

    agg_rows: list[dict[str, Any]] = []
    for key, items in grouped.items():
        valid = [r for r in items if int(r.get("invalid", 0)) == 0]
        rec: dict[str, Any] = {c: key[i] for i, c in enumerate(group_cols)}
        rec["n_valid"] = int(len(valid))
        rec["invalid_count"] = int(len(items) - len(valid))
        for col in metric_cols:
            vals = [_float_or_nan(r.get(col)) for r in valid]
            vals = [v for v in vals if np.isfinite(v)]
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals else float("nan")
            rec[f"{col}_std"] = float(np.std(vals)) if vals else float("nan")
        rec["test_residual_energy_psd_worstclass_mean"] = _stability_worstclass_from_row(rec)
        rec["test_residual_energy_psd_nonkoi_max_mean"] = _stability_nonkoi_max_from_row(rec)
        agg_rows.append(rec)

    _dump_json(base_outdir / "stability_agg.json", {"rows": agg_rows})

    def _rk(v: Any) -> float:
        fv = _float_or_nan(v)
        return fv if np.isfinite(fv) else float("inf")

    ranked = sorted(
        agg_rows,
        key=lambda r: (
            _rk(r.get("test_residual_energy_psd_k1_mean")),
            _rk(r.get("test_residual_energy_psd_worstclass_mean")),
            _rk(r.get("test_residual_energy_psd_nonkoi_max_mean")),
        ),
    )
    rank_rows: list[dict[str, Any]] = []
    for i, row in enumerate(ranked, start=1):
        rr = dict(row)
        rr["rank"] = i
        rank_rows.append(rr)
    _write_csv(base_outdir / "stability_ranked.csv", rank_rows)

    best = ranked[0] if ranked else None
    lines = [
        "Stability sweep (sigma x eval_batches_per_member)",
        "",
        f"Seeds: {','.join(str(s) for s in seeds)}",
        f"Sigma grid: {','.join(str(v) for v in sigma_vals)}",
        f"Eval-batch grid: {','.join(str(v) for v in eval_vals)}",
        f"Rows: {len(rows)}",
    ]
    if best is not None:
        lines += [
            "",
            "Best config:",
            f"- sigma={best.get('sigma')} eval_batches_per_member={best.get('eval_batches_per_member')}",
            f"- test_residual_energy_psd_k1_mean +/- std: {best.get('test_residual_energy_psd_k1_mean')} +/- {best.get('test_residual_energy_psd_k1_std')}",
            f"- test_residual_energy_psd_worstclass_mean +/- std: {best.get('test_residual_energy_psd_worstclass_mean')} +/- {best.get('test_residual_energy_psd_worstclass_std')}",
            f"- test_residual_energy_psd_nonkoi_max_mean +/- std: {best.get('test_residual_energy_psd_nonkoi_max_mean')} +/- {best.get('test_residual_energy_psd_nonkoi_max_std')}",
            f"- n_valid={best.get('n_valid')} invalid_count={best.get('invalid_count')}",
            "",
            "Top 3:",
        ]
        for i, row in enumerate(ranked[:3], start=1):
            lines.append(
                f"{i}. sigma={row.get('sigma')} eval_batches_per_member={row.get('eval_batches_per_member')} "
                f"k1={row.get('test_residual_energy_psd_k1_mean')} "
                f"worst={row.get('test_residual_energy_psd_worstclass_mean')} "
                f"nonkoi={row.get('test_residual_energy_psd_nonkoi_max_mean')} "
                f"n_valid={row.get('n_valid')} invalid_count={row.get('invalid_count')}"
            )
    lines += [
        "",
        f"Wrote: {base_outdir / 'stability_per_seed.csv'}",
        f"Wrote: {base_outdir / 'stability_agg.json'}",
        f"Wrote: {base_outdir / 'stability_ranked.csv'}",
    ]
    (base_outdir / "stability.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Stability sweep complete. Outputs in {base_outdir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv if argv is None else ["scripts/evaluate_baseline.py", *argv])
    args = _parse_args(argv)
    provided_flags = _provided_cli_flags(raw_argv[1:])
    preset_applied = _apply_subtraction_prod_preset(args, provided_flags)
    outdir = args.outdir or _default_outdir()
    outdir.mkdir(parents=True, exist_ok=True)
    if bool(args.sweep_stability) and bool(args.ab_compare_two_component):
        raise ValueError("--sweep_stability and --ab_compare_two_component are mutually exclusive")
    if bool(args.sweep_stability):
        return _run_stability_sweep(args, outdir, provided_flags)
    if bool(args.ab_compare_two_component):
        return _run_ab_compare(args, outdir)

    thread_args = SimpleNamespace(
        safe_mode=bool(args.safe_mode),
        torch_threads=args.torch_threads,
        torch_interop_threads=args.torch_interop_threads,
    )
    applied_threads, applied_interop = _apply_thread_limits(thread_args)

    cfg = _build_cfg(args, outdir)
    requested_device = str(cfg.device)
    device, cuda_diag = _resolve_device_with_diagnostics(
        requested_device=requested_device,
        require_device=args.require_device,
    )
    if str(device) != requested_device:
        print(
            f"[evaluate_baseline] requested device '{requested_device}' unavailable; falling back to '{device}'"
        )
        cfg.device = str(device)
    return_k = bool(cfg.two_component and str(cfg.comp2_gating).lower() == "oracle")
    logger = _init_run_logger(args, cfg, outdir)

    model = build_model(cfg, device)
    comp2_init_touched = 0
    if bool(args.comp2_init_zero) and bool(cfg.two_component):
        comp2_init_touched = _apply_comp2_init_zero(model, log_amp_bias=-10.0)
    train_loader, val_loader = make_dataloaders(
        device=device,
        batch_size=cfg.train_batch_size,
        num_workers=cfg.num_workers,
        materialize=bool(cfg.materialize),
        materialize_train=bool(getattr(cfg, "materialize_train", False)),
        materialize_test=bool(getattr(cfg, "materialize_test", False)),
        materialize_chunk=int(getattr(cfg, "materialize_chunk", 8192)),
        outtype="complex",
        target_kind=cfg.target_kind,
        seed=cfg.seed,
        return_detector_ctx=True,
        train_noise_aug=bool(getattr(cfg, "train_noise_aug", True)),
        train_aug_phase=bool(getattr(cfg, "train_aug_phase", True)),
        train_aug_time=bool(getattr(cfg, "train_aug_time", True)),
        return_k=return_k,
        pin_memory=bool(device.type == "cuda" and cfg.num_workers > 0),
        persistent_workers=False,
    )
    trainer = EggrollESTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        Path(cfg.log_dir),
        logger=logger,
    )
    try:
        trainer.train()

        from antiglitch.cvnn.eval_bundle import compute_baseline_style_metrics

        train_metrics, test_metrics = compute_baseline_style_metrics(
            trainer,
            max_eval_batches=int(args.max_eval_batches),
        )
        _log_baseline_summary(
            logger,
            cfg=cfg,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
        )
        plots_saved = _save_plots(
            trainer,
            outdir=outdir,
            split=str(args.plot_split),
            num_plots=max(int(args.num_plots), int(args.log_examples)),
            max_eval_batches=int(args.max_eval_batches),
        )
        _log_saved_plot_examples(
            logger,
            outdir=outdir,
            limit=int(args.log_examples),
            step=int(cfg.generations),
        )
    finally:
        logger.finish()

    ckpt_src = Path(cfg.ckpt_path)
    ckpt_dir = outdir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_src.exists():
        ckpt_dst = ckpt_dir / ckpt_src.name
        if ckpt_src.resolve() != ckpt_dst.resolve():
            shutil.copy2(ckpt_src, ckpt_dst)

    resolved = {
        "args": vars(args),
        "es_config": asdict(cfg),
        "derived": {
            "requested_device": requested_device,
            "effective_device": str(device),
            "preset": str(getattr(args, "preset", "none")),
            "preset_applied_fields": list(preset_applied),
            "return_k": return_k,
            "comp2_init_zero": int(bool(args.comp2_init_zero)),
            "comp2_init_touched": int(comp2_init_touched),
            "max_eval_batches": int(args.max_eval_batches),
            "torch_threads": applied_threads,
            "torch_interop_threads": applied_interop,
            "outdir": str(outdir),
        },
    }
    metrics = {
        "train_eval": train_metrics,
        "test_eval": test_metrics,
        "plots_saved": int(plots_saved),
    }
    env = _env_payload(
        raw_argv,
        requested_device=requested_device,
        effective_device=str(device),
        cuda_diagnostics=cuda_diag,
    )

    _dump_json(outdir / "config_resolved.json", resolved)
    _dump_json(outdir / "metrics.json", metrics)
    _dump_json(outdir / "env.json", env)
    _write_readme(outdir, cfg, args)

    print(f"Baseline run complete. Artifacts written to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
