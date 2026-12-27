from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.catalogue import inverse_feature_scaling_tensor, label_map
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.losses import (
    comp2_energy_ratio_tensor,
    compute_loss,
    param5_layout,
    param5_phase_delta,
    split_param5_with_basis,
)
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es.inference import build_model, point_head, reconstruct

_EPS = 1e-12
_CLASS_IDS = (0, 1, 2, 3)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run a quick ES flag sweep for param5 models")
    ap.add_argument("--outdir", type=Path, default=Path("reports") / "flag_sweep")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--preset", choices=("tiny", "medium"), default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--population_size", type=int, default=None)
    ap.add_argument("--eval_batches_per_member", type=int, default=None)
    ap.add_argument("--eval_batches_per_member_val", type=int, default=None)
    ap.add_argument("--train_batch_size", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--target_kind", type=str, default="param5")
    ap.add_argument("--deployable_only", action="store_true")
    ap.add_argument("--two_component", type=int, choices=[0, 1], default=None)
    ap.add_argument("--comp2_mode", type=str, choices=["lognormal", "bump"], default="lognormal")
    ap.add_argument("--comp2_gating", type=str, choices=["none", "oracle"], default="none")
    ap.add_argument("--sweep_two_component", action="store_true")
    ap.add_argument("--sweep_comp2_gating", action="store_true")
    ap.add_argument("--lambda_comp2", type=float, default=0.01)
    ap.add_argument("--lambda_comp2_values", type=str, default="0.001,0.01,0.1")
    ap.add_argument("--basis_mode", type=str, choices=["off", "learned"], default="off")
    ap.add_argument("--basis_size", type=int, default=4)
    ap.add_argument("--lambda_basis_l1", type=float, default=0.0)
    ap.add_argument("--lambda_basis_energy", type=float, default=0.0)
    ap.add_argument("--basis_init", type=str, choices=["zero", "small_random"], default="small_random")
    ap.add_argument("--basis_norm", type=str, choices=["none", "unit_energy"], default="unit_energy")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds, e.g. 123,124,125")
    ap.add_argument("--num_seeds", type=int, default=None, help="Number of sequential seeds starting at --seed/base seed")
    ap.add_argument("--max_eval_batches", type=int, default=None)
    ap.add_argument("--lambda_resid_values", type=str, default="0.03,0.1,0.3,1.0")
    ap.add_argument("--limit_configs", type=int, default=None, help="Optional cap on number of flag-grid configs")
    ap.add_argument("--config_offset", type=int, default=0, help="Start index within generated config grid")
    ap.add_argument("--dump_label_map", action="store_true")
    ap.add_argument("--strict_config", action="store_true", help="Fail fast on known-unsafe config combinations")
    ap.add_argument("--allow_risky_combo", action="store_true", help="Allow risky sincos+physics+psd combo in sweep")
    ap.add_argument(
        "--residual_abort_threshold",
        type=float,
        default=1e12,
        help="Abort per-config eval when residual metric exceeds this threshold or becomes non-finite",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from existing results.json in outdir")
    ap.add_argument("--max_runs", type=int, default=None, help="Maximum number of new jobs to execute this invocation")
    ap.add_argument("--safe_mode", action="store_true", help="Apply conservative CPU-thread settings and flush results each run")
    ap.add_argument("--torch_threads", type=int, default=None)
    ap.add_argument("--torch_interop_threads", type=int, default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--no_plots", action="store_true")
    return ap.parse_args(argv)


def _resolve_runtime(args: argparse.Namespace) -> tuple[dict[str, int | str], str | None]:
    # Preserve pre-preset behavior when no preset/--tiny is provided.
    runtime: dict[str, int | str] = {
        "generations": 1,
        "population_size": 8,
        "eval_batches_per_member": 2,
        "eval_batches_per_member_val": 0,
        "train_batch_size": 8,
        "max_eval_batches": 2,
        "model_name": "param_encoder_lora",
        "seed": 123,
    }
    preset = "tiny" if args.tiny else args.preset
    if preset == "tiny":
        runtime.update(
            {
                "generations": 1,
                "population_size": 2,
                "eval_batches_per_member": 1,
                "eval_batches_per_member_val": 0,
                "train_batch_size": 8,
                "max_eval_batches": 1,
                "model_name": "param_encoder",
            }
        )
    elif preset == "medium":
        runtime.update(
            {
                "generations": 2,
                "population_size": 16,
                "eval_batches_per_member": 4,
                "eval_batches_per_member_val": 0,
                "train_batch_size": 8,
                "max_eval_batches": 4,
                "model_name": "param_encoder_lora",
            }
        )

    for k in (
        "generations",
        "population_size",
        "eval_batches_per_member",
        "eval_batches_per_member_val",
        "train_batch_size",
        "max_eval_batches",
        "model_name",
        "seed",
    ):
        v = getattr(args, k)
        if v is not None:
            runtime[k] = v
    return runtime, preset


def _parse_float_list(spec: str) -> list[float]:
    out = []
    for tok in str(spec).split(","):
        t = tok.strip()
        if not t:
            continue
        out.append(float(t))
    return out


def _resolve_seeds(args: argparse.Namespace, runtime: dict[str, int | str]) -> list[int]:
    base = int(runtime["seed"])
    if args.seeds:
        seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
        if not seeds:
            raise ValueError("--seeds provided but no valid integer seeds were parsed")
        return seeds
    if args.num_seeds is not None:
        if args.num_seeds < 1:
            raise ValueError("--num_seeds must be >= 1")
        return [base + i for i in range(args.num_seeds)]
    return [base]


def _job_key(
    seed: int, flags: dict
) -> tuple[int, str, int, str, str, str, str, str, str, int, str, str, str]:
    return (
        int(seed),
        str(flags["phi_head"]),
        int(flags.get("two_component", 0)),
        str(flags.get("comp2_mode", "lognormal")),
        str(flags.get("comp2_gating", "none")),
        str(flags.get("basis_mode", "off")),
        f"{int(flags.get('basis_size', 4))}",
        f"{float(flags.get('lambda_basis_l1', 0.0)):.8g}",
        f"{float(flags.get('lambda_basis_energy', 0.0)):.8g}",
        int(flags["use_physics_residual"]),
        str(flags["residual_weighting"]),
        f"{float(flags['lambda_resid']):.8g}",
        f"{float(flags.get('lambda_comp2', ESConfig.lambda_comp2)):.8g}",
    )


def _row_job_key(
    row: dict,
) -> tuple[int, str, int, str, str, str, str, str, str, int, str, str, str]:
    return (
        int(row["seed"]),
        str(row["phi_head"]),
        int(row.get("two_component", 0)),
        str(row.get("comp2_mode", "lognormal")),
        str(row.get("comp2_gating", "none")),
        str(row.get("basis_mode", "off")),
        f"{int(row.get('basis_size', 4))}",
        f"{float(row.get('lambda_basis_l1', 0.0)):.8g}",
        f"{float(row.get('lambda_basis_energy', 0.0)):.8g}",
        int(row["use_physics_residual"]),
        str(row["residual_weighting"]),
        f"{float(row['lambda_resid']):.8g}",
        f"{float(row.get('lambda_comp2', ESConfig.lambda_comp2)):.8g}",
    )


def _load_existing_rows(outdir: Path) -> list[dict]:
    jp = outdir / "results.json"
    if not jp.exists():
        return []
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [dict(r) for r in data]


def _apply_thread_limits(args: argparse.Namespace) -> tuple[int | None, int | None]:
    threads = args.torch_threads
    interop = args.torch_interop_threads
    if args.safe_mode:
        if threads is None:
            threads = max(1, min(4, (os.cpu_count() or 4) // 2))
        if interop is None:
            interop = 1
    if threads is not None:
        torch.set_num_threads(max(1, int(threads)))
    if interop is not None:
        try:
            torch.set_num_interop_threads(max(1, int(interop)))
        except RuntimeError:
            pass
    return threads, interop


def _sweep_grid(
    preset: str | None,
    lambda_vals: list[float],
    lambda_default: float,
    lambda_comp2_default: float,
    comp2_mode: str,
    two_values: list[int] | None = None,
    comp2_gating_values: list[str] | None = None,
) -> list[dict]:
    two_values = [0] if not two_values else two_values
    comp2_gating_values = ["none"] if not comp2_gating_values else comp2_gating_values
    grid = []
    for two_component in two_values:
        for comp2_gating in comp2_gating_values:
            for phi_head in ("angle", "sincos"):
                grid.append(
                    {
                        "phi_head": phi_head,
                        "two_component": int(two_component),
                        "comp2_mode": str(comp2_mode),
                        "comp2_gating": str(comp2_gating),
                        "use_physics_residual": False,
                        "residual_weighting": "none",
                        "lambda_resid": lambda_default,
                        "lambda_comp2": float(lambda_comp2_default),
                    }
                )
                for w in ("none", "invasd", "psd"):
                    for lam in lambda_vals:
                        grid.append(
                            {
                                "phi_head": phi_head,
                                "two_component": int(two_component),
                                "comp2_mode": str(comp2_mode),
                                "comp2_gating": str(comp2_gating),
                                "use_physics_residual": True,
                                "residual_weighting": w,
                                "lambda_resid": float(lam),
                                "lambda_comp2": float(lambda_comp2_default),
                            }
                        )
    return grid[:1] if preset == "tiny" else grid


def _deployable_grid(lambda_comp2_values: list[float], comp2_mode: str) -> list[dict]:
    vals = sorted({float(v) for v in lambda_comp2_values if float(v) > 0.0})
    if not vals:
        vals = [0.001, 0.01, 0.1]
    grid = [
        {
            "phi_head": "angle",
            "two_component": 0,
            "comp2_mode": str(comp2_mode),
            "comp2_gating": "none",
            "use_physics_residual": True,
            "residual_weighting": "psd",
            "lambda_resid": 0.03,
            "lambda_comp2": 0.0,
        }
    ]
    for lam in vals:
        grid.append(
            {
                "phi_head": "angle",
                "two_component": 1,
                "comp2_mode": str(comp2_mode),
                "comp2_gating": "none",
                "use_physics_residual": True,
                "residual_weighting": "psd",
                "lambda_resid": 0.03,
                "lambda_comp2": float(lam),
            }
        )
    return grid


def _is_risky_config(flags: dict) -> bool:
    return bool(
        flags.get("phi_head") == "sincos"
        and flags.get("use_physics_residual")
        and str(flags.get("residual_weighting", "none")).lower() == "psd"
    )


def _invalid_metrics(reason: str) -> dict[str, float | str]:
    out: dict[str, float | str] = {
        "loss_total": math.nan,
        "loss_env": math.nan,
        "loss_shift": math.nan,
        "loss_resid_obj": math.nan,
        "phi_circ_mae_rad": math.nan,
        "phi_circ_rmse_rad": math.nan,
        "residual_energy_none": math.nan,
        "residual_energy_invasd": math.nan,
        "residual_energy_psd": math.nan,
        "h1_energy_weighted": math.nan,
        "h2_energy_weighted": math.nan,
        "comp2_energy_ratio": math.nan,
        "comp2_energy_ratio_invalid_reason": "",
        "resid_metric_over_obj": math.nan,
        "resid_metric_invasd_over_obj": math.nan,
        "basis_coeff_l1_mean": math.nan,
        "basis_energy_weighted_mean": math.nan,
        "basis_active_frac": math.nan,
        "fit_mean": math.nan,
        "fit_std": math.nan,
        "fit_min": math.nan,
        "fit_max": math.nan,
    }
    for k in _CLASS_IDS:
        out[f"n_k{k}"] = 0
        out[f"residual_energy_none_k{k}"] = math.nan
        out[f"residual_energy_invasd_k{k}"] = math.nan
        out[f"residual_energy_psd_k{k}"] = math.nan
        out[f"basis_coeff_l1_mean_k{k}"] = math.nan
        out[f"basis_energy_weighted_mean_k{k}"] = math.nan
        out[f"basis_active_frac_k{k}"] = math.nan
        out[f"h1_energy_weighted_k{k}"] = math.nan
        out[f"h2_energy_weighted_k{k}"] = math.nan
        out[f"comp2_energy_ratio_k{k}"] = math.nan
        out[f"phi_circ_mae_rad_k{k}"] = math.nan
        out[f"param_rmse_log_amp_k{k}"] = math.nan
        out[f"param_rmse_log_f0_k{k}"] = math.nan
        out[f"param_rmse_log_gamma_k{k}"] = math.nan
        out[f"param_rmse_t0_k{k}"] = math.nan
        out[f"param_mae_log_amp_k{k}"] = math.nan
        out[f"param_mae_log_f0_k{k}"] = math.nan
        out[f"param_mae_log_gamma_k{k}"] = math.nan
        out[f"param_mae_t0_k{k}"] = math.nan
        out[f"param_rmse_mean_k{k}"] = math.nan
        out[f"param_score_mean_k{k}"] = math.nan
    for name in ("log_amp", "log_f0", "log_gamma", "t0", "amp", "f0", "gamma"):
        out[f"param_mae_{name}"] = math.nan
        out[f"param_rmse_{name}"] = math.nan
    out["param_rmse_mean"] = math.nan
    out["param_score_mean"] = math.nan
    out["invalid_reason"] = str(reason)
    out["aborted"] = 1
    out["invalid"] = 1
    return out


def _get_refs(trainer: EggrollESTrainer):
    ds = trainer.train_loader.dataset
    freqs = torch.as_tensor(ds.get_freqs(), dtype=torch.float32, device=trainer.device)
    inv = torch.ones_like(freqs)  # event spectra are already whitened
    psd = torch.reciprocal(torch.clamp(inv.pow(2), min=1e-8))
    return freqs, inv, psd, ds.get_target_scalers(), ds.get_feature_scalers()


def _residual_energy_vectors(pred, xb, refs, cfg, kb, ctx):
    freqs, _, _, scalers, features = refs
    result = reconstruct(pred, cfg, scalers, freqs, ctx, labels=kb)
    data = inverse_feature_scaling_tensor(xb, features).squeeze(1)
    data[..., [0, -1]] = 0

    def energy(spectrum):
        return spectrum.abs().double().square().sum(-1)

    residual = energy(data - result.total)
    e1, e2 = energy(result.primary), energy(result.secondary)
    ratio, _, _, reason = comp2_energy_ratio_tensor(e1, e2, eps=1e-9)
    return residual, e1, e2, energy(result.basis), ratio, reason


def _fitness_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"fit_mean": math.nan, "fit_std": math.nan, "fit_min": math.nan, "fit_max": math.nan}
    arr = np.asarray(vals, dtype=np.float64)
    return {"fit_mean": float(arr.mean()), "fit_std": float(arr.std()), "fit_min": float(arr.min()), "fit_max": float(arr.max())}


def _param_score_weights_from_cfg(cfg: Any) -> dict[str, float]:
    return {
        "log_amp": float(getattr(cfg, "param_w_log_amp", 1.0)),
        "log_f0": float(getattr(cfg, "param_w_log_f0", 1.0)),
        "log_gamma": float(getattr(cfg, "param_w_log_gamma", 1.0)),
        "t0_ms": float(getattr(cfg, "param_w_t0_ms", 1.0)),
        "phi": float(getattr(cfg, "param_w_phi", 1.0)),
    }


def _param_score(
    *,
    rmse_log_amp: float,
    rmse_log_f0: float,
    rmse_log_gamma: float,
    rmse_t0_s: float,
    phi_mae_rad: float,
    w: dict[str, float],
) -> float:
    vals = (rmse_log_amp, rmse_log_f0, rmse_log_gamma, rmse_t0_s, phi_mae_rad)
    if not all(math.isfinite(float(v)) for v in vals):
        return math.nan
    return float(
        float(w["log_amp"]) * float(rmse_log_amp)
        + float(w["log_f0"]) * float(rmse_log_f0)
        + float(w["log_gamma"]) * float(rmse_log_gamma)
        + float(w["t0_ms"]) * float(rmse_t0_s) * 1000.0
        + float(w["phi"]) * float(phi_mae_rad)
    )


def _init_class_stats() -> dict[int, dict[str, float]]:
    stats: dict[int, dict[str, float]] = {}
    for k in _CLASS_IDS:
        stats[k] = {
            "n": 0.0,
            "residual_energy_none": 0.0,
            "residual_energy_invasd": 0.0,
            "residual_energy_psd": 0.0,
            "basis_coeff_l1_sum": 0.0,
            "basis_coeff_n": 0.0,
            "basis_active_sum": 0.0,
            "basis_active_n": 0.0,
            "basis_energy_weighted": 0.0,
            "h1_energy_weighted": 0.0,
            "h2_energy_weighted": 0.0,
            "comp2_ratio_sum": 0.0,
            "comp2_ratio_n": 0.0,
            "phi_circ_mae_rad": 0.0,
            "sq_log_amp": 0.0,
            "sq_log_f0": 0.0,
            "sq_log_gamma": 0.0,
            "sq_t0": 0.0,
            "abs_log_amp": 0.0,
            "abs_log_f0": 0.0,
            "abs_log_gamma": 0.0,
            "abs_t0": 0.0,
        }
    return stats


def _finalize_class_stats(
    class_stats: dict[int, dict[str, float]],
    out: dict[str, float],
    *,
    param_score_w: dict[str, float],
) -> None:
    for k in _CLASS_IDS:
        c = class_stats[k]
        n = int(c["n"])
        out[f"n_k{k}"] = n
        if n <= 0:
            out[f"residual_energy_none_k{k}"] = math.nan
            out[f"residual_energy_invasd_k{k}"] = math.nan
            out[f"residual_energy_psd_k{k}"] = math.nan
            out[f"basis_coeff_l1_mean_k{k}"] = math.nan
            out[f"basis_energy_weighted_mean_k{k}"] = math.nan
            out[f"basis_active_frac_k{k}"] = math.nan
            out[f"h1_energy_weighted_k{k}"] = math.nan
            out[f"h2_energy_weighted_k{k}"] = math.nan
            out[f"comp2_energy_ratio_k{k}"] = math.nan
            out[f"phi_circ_mae_rad_k{k}"] = math.nan
            out[f"param_rmse_log_amp_k{k}"] = math.nan
            out[f"param_rmse_log_f0_k{k}"] = math.nan
            out[f"param_rmse_log_gamma_k{k}"] = math.nan
            out[f"param_rmse_t0_k{k}"] = math.nan
            out[f"param_mae_log_amp_k{k}"] = math.nan
            out[f"param_mae_log_f0_k{k}"] = math.nan
            out[f"param_mae_log_gamma_k{k}"] = math.nan
            out[f"param_mae_t0_k{k}"] = math.nan
            out[f"param_rmse_mean_k{k}"] = math.nan
            out[f"param_score_mean_k{k}"] = math.nan
            continue
        denom = float(n)
        out[f"residual_energy_none_k{k}"] = c["residual_energy_none"] / denom
        out[f"residual_energy_invasd_k{k}"] = c["residual_energy_invasd"] / denom
        out[f"residual_energy_psd_k{k}"] = c["residual_energy_psd"] / denom
        if c["basis_coeff_n"] > 0:
            out[f"basis_coeff_l1_mean_k{k}"] = c["basis_coeff_l1_sum"] / c["basis_coeff_n"]
        else:
            out[f"basis_coeff_l1_mean_k{k}"] = math.nan
        out[f"basis_energy_weighted_mean_k{k}"] = c["basis_energy_weighted"] / denom
        if c["basis_active_n"] > 0:
            out[f"basis_active_frac_k{k}"] = c["basis_active_sum"] / c["basis_active_n"]
        else:
            out[f"basis_active_frac_k{k}"] = math.nan
        out[f"h1_energy_weighted_k{k}"] = c["h1_energy_weighted"] / denom
        out[f"h2_energy_weighted_k{k}"] = c["h2_energy_weighted"] / denom
        if c["comp2_ratio_n"] > 0:
            out[f"comp2_energy_ratio_k{k}"] = c["comp2_ratio_sum"] / c["comp2_ratio_n"]
        else:
            out[f"comp2_energy_ratio_k{k}"] = math.nan
        out[f"phi_circ_mae_rad_k{k}"] = c["phi_circ_mae_rad"] / denom
        out[f"param_rmse_log_amp_k{k}"] = math.sqrt(c["sq_log_amp"] / denom)
        out[f"param_rmse_log_f0_k{k}"] = math.sqrt(c["sq_log_f0"] / denom)
        out[f"param_rmse_log_gamma_k{k}"] = math.sqrt(c["sq_log_gamma"] / denom)
        out[f"param_rmse_t0_k{k}"] = math.sqrt(c["sq_t0"] / denom)
        out[f"param_mae_log_amp_k{k}"] = c["abs_log_amp"] / denom
        out[f"param_mae_log_f0_k{k}"] = c["abs_log_f0"] / denom
        out[f"param_mae_log_gamma_k{k}"] = c["abs_log_gamma"] / denom
        out[f"param_mae_t0_k{k}"] = c["abs_t0"] / denom
        out[f"param_rmse_mean_k{k}"] = float(
            np.mean(
                [
                    out[f"param_rmse_log_amp_k{k}"],
                    out[f"param_rmse_log_f0_k{k}"],
                    out[f"param_rmse_log_gamma_k{k}"],
                    out[f"param_rmse_t0_k{k}"],
                ]
            )
        )
        out[f"param_score_mean_k{k}"] = _param_score(
            rmse_log_amp=float(out[f"param_rmse_log_amp_k{k}"]),
            rmse_log_f0=float(out[f"param_rmse_log_f0_k{k}"]),
            rmse_log_gamma=float(out[f"param_rmse_log_gamma_k{k}"]),
            rmse_t0_s=float(out[f"param_rmse_t0_k{k}"]),
            phi_mae_rad=float(out[f"phi_circ_mae_rad_k{k}"]),
            w=param_score_w,
        )


def _evaluate_run(
    trainer: EggrollESTrainer,
    max_eval_batches: int,
    residual_abort_threshold: float | None = None,
) -> dict[str, float | str]:
    loader = trainer.val_loader or trainer.train_loader
    refs = _get_refs(trainer)
    p5 = param5_layout("angle")
    base_ctx = trainer._physics_ctx_for_gen(trainer.config.generations)
    param_score_w = _param_score_weights_from_cfg(trainer.config)
    basis_mode = str(
        getattr(trainer, "basis_mode", getattr(trainer.config, "basis_mode", "off"))
    ).lower()
    basis_size = int(
        getattr(trainer, "basis_size", getattr(trainer.config, "basis_size", 4))
    )
    ds_eval = loader.dataset
    k_src = getattr(ds_eval, "k_raw", None)
    k_raw = np.asarray(k_src) if k_src is not None else None
    sub_idx = getattr(ds_eval, "indices", None)
    base_ds = getattr(ds_eval, "dataset", None)
    base_k_src = getattr(base_ds, "k_raw", None) if base_ds is not None else None
    base_k_raw = np.asarray(base_k_src) if base_k_src is not None else None

    losses = {
        "loss_total": 0.0,
        "loss_env": 0.0,
        "loss_shift": 0.0,
        "loss_resid_obj": 0.0,
        "phi_circ_mae_rad": 0.0,
        "phi_circ_rmse_rad": 0.0,
        "basis_coeff_l1_mean": 0.0,
        "basis_energy_weighted_mean": 0.0,
        "basis_active_frac": 0.0,
    }
    e_none = e_inv = e_psd = 0.0
    basis_energy = 0.0
    h1e = h2e = 0.0
    h_ratio_sum = 0.0
    h_ratio_n = 0
    ratio_invalid_reason = ""
    preds, tgts = [], []
    fit_vals: list[float] = []
    class_stats = _init_class_stats()
    n_batches = 0
    n_samples = 0
    cursor = 0
    abort_thr = None
    if residual_abort_threshold is not None and residual_abort_threshold > 0:
        abort_thr = float(residual_abort_threshold)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_eval_batches:
                break
            xb, yb, kb_batch = trainer._unpack_batch(batch)
            physics_ctx = trainer._batch_physics(base_ctx)
            bs = int(yb.shape[0])
            if kb_batch is not None:
                kb = kb_batch.view(-1)
            elif k_raw is not None and cursor + bs <= len(k_raw):
                kb = torch.as_tensor(k_raw[cursor : cursor + bs], device=yb.device, dtype=torch.long)
            elif (
                base_k_raw is not None
                and sub_idx is not None
                and cursor + bs <= len(sub_idx)
            ):
                loc = [int(sub_idx[cursor + j]) for j in range(bs)]
                kb = torch.as_tensor(
                    np.asarray(base_k_raw, dtype=np.int64)[loc],
                    device=yb.device,
                    dtype=torch.long,
                )
            else:
                kb = torch.full((bs,), -1, device=yb.device, dtype=torch.long)
            cursor += bs
            pred = trainer._predict_batch(xb).float()
            total, comps = compute_loss(
                pred,
                yb,
                "param5",
                x=xb,
                physics_ctx=physics_ctx,
                objective=str(getattr(trainer.config, "objective", "subtract")),
                phi_head=trainer.phi_head,
                k_label=(
                    kb
                    if bool(getattr(trainer.config, "two_component", False))
                    and str(getattr(trainer.config, "comp2_gating", "none")) == "oracle"
                    else None
                ),
                two_component=bool(getattr(trainer.config, "two_component", False)),
                comp2_gating=str(getattr(trainer.config, "comp2_gating", "none")),
                lambda_comp2=float(
                    getattr(
                        trainer.config,
                        "lambda_comp2",
                        0.01,
                    )
                ),
                basis_mode=basis_mode,
                basis_size=basis_size,
                predict_uncertainty=trainer.config.predict_uncertainty,
                param_loss_type=trainer.config.param_loss_type,
                nll_distribution=trainer.config.nll_distribution,
                uncertainty_student_t_dof=trainer.config.uncertainty_student_t_dof,
                uncertainty_include_phase=trainer.config.uncertainty_include_phase,
                return_components=True,
            )
            if not bool(torch.isfinite(total).item()):
                return _invalid_metrics("non-finite total loss during eval")
            fit_vals.append(-float(total.item()))
            pred = point_head(pred, trainer.config)
            _, pred_angle, pred_basis = split_param5_with_basis(
                pred,
                phi_head=trainer.phi_head,
                two_component=bool(getattr(trainer.config, "two_component", False)),
                basis_mode=basis_mode,
                basis_size=basis_size,
            )
            de = param5_phase_delta(pred_angle, yb, phi_head="angle")
            mu, std = torch.as_tensor(refs[3], device=pred.device, dtype=pred.dtype).T
            pred_angle = pred_angle * std + mu
            yb = yb * std + mu
            losses["loss_total"] += bs * float(total.item())
            losses["loss_env"] += bs * float(comps["env"].item())
            losses["loss_shift"] += bs * float(comps["shift"].item())
            resid_base = float(comps.get("resid", torch.tensor(0.0, device=pred.device)).item())
            losses["loss_resid_obj"] += bs * float(trainer.config.lambda_resid) * resid_base
            losses["phi_circ_mae_rad"] += bs * float(de.abs().mean().item())
            losses["phi_circ_rmse_rad"] += bs * float(de.pow(2).mean().item())
            c_abs = None
            if pred_basis is not None and basis_size > 0:
                c_re = pred_basis[:, :basis_size]
                c_im = pred_basis[:, basis_size : 2 * basis_size]
                c_abs = torch.sqrt(c_re.pow(2) + c_im.pow(2) + _EPS)
                losses["basis_coeff_l1_mean"] += bs * float(c_abs.mean().item())
                losses["basis_active_frac"] += bs * float((c_abs > 1e-3).float().mean().item())
            resid_nf = float(
                comps.get(
                    "resid_nonfinite_frac",
                    torch.tensor(0.0, device=pred.device),
                ).item()
            )
            if bool(trainer.config.use_physics_residual) and resid_nf > 0.0:
                return _invalid_metrics(
                    f"non-finite residual path detected (frac={resid_nf:.4g})"
                )
            (e_psd_vec, h1e_vec, h2e_vec, b_energy_vec,
             ratio_vec, ratio_reason) = _residual_energy_vectors(
                pred, xb, refs, trainer.config, kb, physics_ctx,
            )
            # Preserve legacy report keys. All three now use the same whitened energy.
            e_none_vec = e_inv_vec = e_psd_vec
            bad_rows = ~torch.isfinite(e_psd_vec)
            if ratio_reason:
                ratio_invalid_reason = ratio_reason if not ratio_invalid_reason else ratio_invalid_reason
            if bool(bad_rows.any().item()):
                return _invalid_metrics("non-finite residual metric encountered")
            if bool(trainer.config.use_physics_residual) and abort_thr is not None:
                max_psd = float(
                    torch.nan_to_num(
                        e_psd_vec, nan=float("inf"), posinf=float("inf"), neginf=float("inf")
                    ).max().item()
                )
                if (not math.isfinite(max_psd)) or max_psd > abort_thr:
                    return _invalid_metrics(
                        f"residual_energy_psd exceeded threshold {abort_thr:.4g} (max={max_psd:.4g})"
                    )
            e_none += float(e_none_vec.sum().item())
            e_inv += float(e_inv_vec.sum().item())
            e_psd += float(e_psd_vec.sum().item())
            basis_energy += float(torch.nan_to_num(b_energy_vec, nan=0.0).sum().item())
            h1e += float(torch.nan_to_num(h1e_vec, nan=0.0).sum().item())
            h2e += float(torch.nan_to_num(h2e_vec, nan=0.0).sum().item())
            rv = torch.isfinite(ratio_vec)
            if rv.any():
                h_ratio_sum += float(ratio_vec[rv].sum().item())
                h_ratio_n += int(rv.sum().item())

            d_log_amp = pred_angle[:, p5["log_amp"]] - yb[:, p5["log_amp"]]
            d_log_f0 = pred_angle[:, p5["log_f0"]] - yb[:, p5["log_f0"]]
            d_log_gamma = pred_angle[:, p5["log_gamma"]] - yb[:, p5["log_gamma"]]
            d_t0 = pred_angle[:, p5["t0"]] - yb[:, p5["t0"]]
            de_abs = de.abs()
            for k in _CLASS_IDS:
                m = kb == k
                nk = int(m.sum().item())
                if nk <= 0:
                    continue
                cs = class_stats[k]
                cs["n"] += nk
                cs["residual_energy_none"] += float(e_none_vec[m].sum().item())
                cs["residual_energy_invasd"] += float(e_inv_vec[m].sum().item())
                cs["residual_energy_psd"] += float(e_psd_vec[m].sum().item())
                cs["basis_energy_weighted"] += float(
                    torch.nan_to_num(b_energy_vec[m], nan=0.0).sum().item()
                )
                cs["h1_energy_weighted"] += float(torch.nan_to_num(h1e_vec[m], nan=0.0).sum().item())
                cs["h2_energy_weighted"] += float(torch.nan_to_num(h2e_vec[m], nan=0.0).sum().item())
                rvk = m & torch.isfinite(ratio_vec)
                if rvk.any():
                    cs["comp2_ratio_sum"] += float(ratio_vec[rvk].sum().item())
                    cs["comp2_ratio_n"] += float(rvk.sum().item())
                if c_abs is not None:
                    coeff_vals = c_abs[m]
                    cs["basis_coeff_l1_sum"] += float(coeff_vals.sum().item())
                    cs["basis_coeff_n"] += float(coeff_vals.numel())
                    cs["basis_active_sum"] += float((coeff_vals > 1e-3).float().sum().item())
                    cs["basis_active_n"] += float(coeff_vals.numel())
                cs["phi_circ_mae_rad"] += float(de_abs[m].sum().item())
                cs["sq_log_amp"] += float(d_log_amp[m].pow(2).sum().item())
                cs["sq_log_f0"] += float(d_log_f0[m].pow(2).sum().item())
                cs["sq_log_gamma"] += float(d_log_gamma[m].pow(2).sum().item())
                cs["sq_t0"] += float(d_t0[m].pow(2).sum().item())
                cs["abs_log_amp"] += float(d_log_amp[m].abs().sum().item())
                cs["abs_log_f0"] += float(d_log_f0[m].abs().sum().item())
                cs["abs_log_gamma"] += float(d_log_gamma[m].abs().sum().item())
                cs["abs_t0"] += float(d_t0[m].abs().sum().item())

            preds.append(pred_angle.detach().cpu())
            tgts.append(yb.detach().cpu())
            n_batches += 1
            n_samples += int(bs)

    if n_batches == 0 or n_samples == 0 or not preds or not tgts:
        return _invalid_metrics("no evaluation batches available")

    pred_all = torch.cat(preds, dim=0)
    tgt_all = torch.cat(tgts, dim=0)
    out: dict[str, float] = {k: v / n_samples for k, v in losses.items()}
    out["phi_circ_rmse_rad"] = math.sqrt(out["phi_circ_rmse_rad"])
    out["residual_energy_none"] = e_none / float(max(1, n_samples))
    out["residual_energy_invasd"] = e_inv / float(max(1, n_samples))
    out["residual_energy_psd"] = e_psd / float(max(1, n_samples))
    out["basis_energy_weighted_mean"] = basis_energy / float(max(1, n_samples))
    out["h1_energy_weighted"] = h1e / float(max(1, n_samples))
    out["h2_energy_weighted"] = h2e / float(max(1, n_samples))
    out["comp2_energy_ratio"] = (h_ratio_sum / h_ratio_n) if h_ratio_n > 0 else math.nan
    out["comp2_energy_ratio_invalid_reason"] = ratio_invalid_reason
    out["resid_metric_over_obj"] = out["residual_energy_psd"] / (out["loss_resid_obj"] + _EPS)
    out["resid_metric_invasd_over_obj"] = out["residual_energy_invasd"] / (out["loss_resid_obj"] + _EPS)
    out["param_w_log_amp"] = float(param_score_w["log_amp"])
    out["param_w_log_f0"] = float(param_score_w["log_f0"])
    out["param_w_log_gamma"] = float(param_score_w["log_gamma"])
    out["param_w_t0_ms"] = float(param_score_w["t0_ms"])
    out["param_w_phi"] = float(param_score_w["phi"])
    out.update(_fitness_stats(fit_vals))
    _finalize_class_stats(class_stats, out, param_score_w=param_score_w)

    for name in ("log_amp", "log_f0", "log_gamma", "t0"):
        d = p5[name]
        diff = pred_all[:, d] - tgt_all[:, d]
        out[f"param_mae_{name}"] = float(diff.abs().mean().item())
        out[f"param_rmse_{name}"] = float(torch.sqrt(diff.pow(2).mean()).item())
    out["param_rmse_mean"] = float(
        np.mean(
            [
                out["param_rmse_log_amp"],
                out["param_rmse_log_f0"],
                out["param_rmse_log_gamma"],
                out["param_rmse_t0"],
            ]
        )
    )
    out["param_score_mean"] = _param_score(
        rmse_log_amp=float(out["param_rmse_log_amp"]),
        rmse_log_f0=float(out["param_rmse_log_f0"]),
        rmse_log_gamma=float(out["param_rmse_log_gamma"]),
        rmse_t0_s=float(out["param_rmse_t0"]),
        phi_mae_rad=float(out["phi_circ_mae_rad"]),
        w=param_score_w,
    )
    for src, dst in (("log_amp", "amp"), ("log_f0", "f0"), ("log_gamma", "gamma")):
        d = p5[src]
        p_lin = torch.expm1(pred_all[:, d])
        t_lin = torch.expm1(tgt_all[:, d])
        diff = p_lin - t_lin
        out[f"param_mae_{dst}"] = float(diff.abs().mean().item())
        out[f"param_rmse_{dst}"] = float(torch.sqrt(diff.pow(2).mean()).item())
    out["invalid_reason"] = ""
    out["aborted"] = 0
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    cols: list[str] = []
    for row in rows:
        for k in row.keys():
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _aggregate_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    group_keys = (
        "phi_head",
        "two_component",
        "comp2_mode",
        "comp2_gating",
        "basis_mode",
        "basis_size",
        "lambda_basis_l1",
        "lambda_basis_energy",
        "use_physics_residual",
        "residual_weighting",
        "lambda_resid",
        "lambda_comp2",
    )
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (
            row.get("phi_head"),
            int(row.get("two_component", 0)),
            str(row.get("comp2_mode", "lognormal")),
            str(row.get("comp2_gating", "none")),
            str(row.get("basis_mode", "off")),
            int(row.get("basis_size", 4)),
            float(row.get("lambda_basis_l1", 0.0)),
            float(row.get("lambda_basis_energy", 0.0)),
            row.get("use_physics_residual"),
            row.get("residual_weighting"),
            row.get("lambda_resid"),
            float(row.get("lambda_comp2", ESConfig.lambda_comp2)),
        )
        grouped.setdefault(key, []).append(row)

    agg_rows: list[dict] = []
    sample = rows[0]
    numeric_cols = []
    for k, v in sample.items():
        if k in group_keys or k == "seed":
            continue
        if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            numeric_cols.append(k)

    def _row_invalid_for_agg(row: dict) -> bool:
        try:
            if int(float(row.get("aborted", 0))) != 0:
                return True
        except (TypeError, ValueError):
            return True
        try:
            resid = float(row.get("residual_energy_psd", math.nan))
        except (TypeError, ValueError):
            return True
        if not math.isfinite(resid):
            return True
        for k in ("frac_nonfinite_h", "frac_nonfinite_resid", "frac_nonfinite_psd"):
            if k in row:
                try:
                    fv = float(row.get(k, math.nan))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv > 0.0:
                    return True
        return False

    for key, items in grouped.items():
        out = {k: key[i] for i, k in enumerate(group_keys)}
        out["n_seeds"] = len(items)
        valid_items = [r for r in items if not _row_invalid_for_agg(r)]
        out["n_valid"] = len(valid_items)
        out["invalid_count"] = len(items) - len(valid_items)
        for col in numeric_cols:
            vals = np.asarray([float(r[col]) for r in valid_items], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                out[f"{col}_mean"] = math.nan
                out[f"{col}_std"] = math.nan
            else:
                out[f"{col}_mean"] = float(finite.mean())
                out[f"{col}_std"] = float(finite.std())
        agg_rows.append(out)
    return agg_rows


def _default_label_names() -> dict[int, str]:
    names = sorted(set(label_map.values()))
    return {k: names[k] if k < len(names) else f"unknown_{k}" for k in _CLASS_IDS}


def _update_label_map_stats(
    stats: dict[int, dict[str, object]],
    ds,
) -> None:
    k_src = getattr(ds, "k_raw", None)
    i_src = getattr(ds, "event_ids", None)
    if k_src is None or i_src is None:
        return
    k_arr = np.asarray(k_src).astype(np.int64, copy=False)
    i_arr = np.asarray(i_src)
    for k in _CLASS_IDS:
        idx = np.where(k_arr == k)[0]
        rec = stats[k]
        rec["count"] = int(rec["count"]) + int(len(idx))
        ex = rec["example_i_arr"]
        if not isinstance(ex, list):
            ex = []
        for j in idx[: max(0, 4 - len(ex))]:
            v = str(i_arr[j])
            if v not in ex:
                ex.append(v)
            if len(ex) >= 4:
                break
        rec["example_i_arr"] = ex


def _write_label_map(outdir: Path, stats: dict[int, dict[str, object]]) -> None:
    label_names = _default_label_names()
    payload = {
        "k_counts": {str(k): int(stats[k]["count"]) for k in _CLASS_IDS},
        "labels": {
            str(k): {
                "name": label_names.get(k, f"unknown_{k}"),
                "example_i_arr": list(stats[k]["example_i_arr"]),
            }
            for k in _CLASS_IDS
        },
    }
    path = outdir / "label_map.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote label map to {path}")


def _persist_outputs(outdir: Path, rows: list[dict]) -> tuple[Path, Path, Path, list[dict]]:
    csv_path = outdir / "results.csv"
    json_path = outdir / "results.json"
    agg_csv_path = outdir / "results_agg.csv"
    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    agg_rows = _aggregate_rows(rows)
    if agg_rows:
        _write_csv(agg_csv_path, agg_rows)
    return csv_path, json_path, agg_csv_path, agg_rows


def _write_deployable_ranked(outdir: Path, agg_rows: list[dict]) -> Path | None:
    if not agg_rows:
        return None
    candidates = []
    for row in agg_rows:
        if str(row.get("comp2_gating", "none")) != "none":
            continue
        if int(row.get("use_physics_residual", 0)) != 1:
            continue
        if str(row.get("residual_weighting", "none")) != "psd":
            continue
        if str(row.get("phi_head", "angle")) != "angle":
            continue
        if abs(float(row.get("lambda_resid", 0.0)) - 0.03) > 1e-9:
            continue
        rr = dict(row)
        vals = []
        for k in _CLASS_IDS:
            v = rr.get(f"residual_energy_psd_k{k}_mean", math.nan)
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                pass
        finite_vals = [v for v in vals if math.isfinite(v)]
        rr["residual_energy_psd_worstclass_mean"] = (
            max(finite_vals) if finite_vals else math.nan
        )
        candidates.append(rr)
    if not candidates:
        return None
    rank_cols = (
        "residual_energy_psd_k1_mean",
        "residual_energy_psd_worstclass_mean",
        "phi_circ_mae_rad_mean",
    )
    def _num(row: dict, key: str) -> float:
        try:
            v = float(row.get(key, math.nan))
        except (TypeError, ValueError):
            return math.inf
        return v if math.isfinite(v) else math.inf
    ranked = sorted(
        candidates,
        key=lambda r: tuple(_num(r, c) for c in rank_cols),
    )
    rows_out = []
    for i, row in enumerate(ranked, start=1):
        rr = dict(row)
        rr["rank"] = i
        rows_out.append(rr)
    out_path = outdir / "deployable_ranked.csv"
    _write_csv(out_path, rows_out)
    return out_path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    applied_threads, applied_interop = _apply_thread_limits(args)
    runtime, preset = _resolve_runtime(args)
    seeds = _resolve_seeds(args, runtime)
    lambda_vals = [v for v in _parse_float_list(args.lambda_resid_values) if v > 0]
    if not lambda_vals:
        raise ValueError("--lambda_resid_values must include at least one positive value")
    lambda_comp2_vals = [v for v in _parse_float_list(args.lambda_comp2_values) if v >= 0]
    if not lambda_comp2_vals:
        lambda_comp2_vals = [0.001, 0.01, 0.1]
    lambda_default = float(ESConfig.lambda_resid)

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "ckpts").mkdir(exist_ok=True)

    rows = _load_existing_rows(outdir) if args.resume else []
    existing = {_row_job_key(r) for r in rows} if rows else set()
    if args.deployable_only:
        if args.sweep_comp2_gating or str(args.comp2_gating).lower() == "oracle":
            print("[deployable_only] forcing comp2_gating=none (oracle gating excluded)")
        grid = _deployable_grid(lambda_comp2_vals, comp2_mode=str(args.comp2_mode))
    else:
        if args.two_component is not None:
            two_values = [int(args.two_component)]
        elif args.sweep_two_component:
            two_values = [0, 1]
        else:
            two_values = [0]
        if args.sweep_comp2_gating:
            comp2_gating_values = ["none", "oracle"]
        else:
            comp2_gating_values = [str(args.comp2_gating)]
        grid = _sweep_grid(
            preset,
            lambda_vals=lambda_vals,
            lambda_default=lambda_default,
            lambda_comp2_default=float(args.lambda_comp2),
            comp2_mode=str(args.comp2_mode),
            two_values=two_values,
            comp2_gating_values=comp2_gating_values,
        )
    if args.config_offset:
        if args.config_offset < 0:
            raise ValueError("--config_offset must be >= 0")
        grid = grid[int(args.config_offset) :]
    if args.limit_configs is not None:
        if args.limit_configs < 0:
            raise ValueError("--limit_configs must be >= 0")
        grid = grid[: int(args.limit_configs)]
    total_jobs = len(seeds) * len(grid)
    print(
        f"Sweep plan: total_jobs={total_jobs} seeds={len(seeds)} configs={len(grid)} "
        f"resume={args.resume} existing_rows={len(rows)} max_runs={args.max_runs} "
        f"threads={applied_threads} interop={applied_interop}"
    )
    label_stats = {k: {"count": 0, "example_i_arr": []} for k in _CLASS_IDS}
    ran = 0
    skipped_resume = 0
    stop = False
    for seed in seeds:
        did_collect_label_stats = False
        for i, flags in enumerate(grid):
            run_flags = dict(flags)
            run_flags.setdefault("basis_mode", str(getattr(args, "basis_mode", "off")))
            run_flags.setdefault("basis_size", int(getattr(args, "basis_size", 4)))
            run_flags.setdefault(
                "lambda_basis_l1", float(getattr(args, "lambda_basis_l1", 0.0))
            )
            run_flags.setdefault(
                "lambda_basis_energy",
                float(getattr(args, "lambda_basis_energy", 0.0)),
            )
            key = _job_key(seed, run_flags)
            if args.resume and key in existing:
                skipped_resume += 1
                continue
            if args.max_runs is not None and ran >= args.max_runs:
                stop = True
                break
            if _is_risky_config(run_flags) and not args.allow_risky_combo:
                reason = (
                    "risky combo blocked: phi_head=sincos + use_physics_residual=1 "
                    "+ residual_weighting=psd. Use --allow_risky_combo to override."
                )
                if args.strict_config:
                    raise ValueError(reason)
                print(f"[guardrail] {reason}")
                row = {
                    "seed": int(seed),
                    "phi_head": str(run_flags["phi_head"]),
                    "two_component": int(run_flags.get("two_component", 0)),
                    "comp2_mode": str(run_flags.get("comp2_mode", args.comp2_mode)),
                    "comp2_gating": str(run_flags.get("comp2_gating", "none")),
                    "basis_mode": str(getattr(args, "basis_mode", "off")),
                    "basis_size": int(getattr(args, "basis_size", 4)),
                    "lambda_basis_l1": float(getattr(args, "lambda_basis_l1", 0.0)),
                    "lambda_basis_energy": float(getattr(args, "lambda_basis_energy", 0.0)),
                    "use_physics_residual": int(run_flags["use_physics_residual"]),
                    "residual_weighting": str(run_flags["residual_weighting"]),
                    "lambda_resid": float(run_flags["lambda_resid"]),
                    "lambda_comp2": float(run_flags.get("lambda_comp2", args.lambda_comp2)),
                }
                row.update(_invalid_metrics(reason))
                rows.append(row)
                existing.add(key)
                ran += 1
                if args.safe_mode:
                    _persist_outputs(outdir, rows)
                continue
            cfg = ESConfig(
                generations=int(runtime["generations"]),
                population_size=int(runtime["population_size"]),
                eval_batches_per_member=int(runtime["eval_batches_per_member"]),
                eval_batches_per_member_val=int(runtime["eval_batches_per_member_val"]),
                train_batch_size=int(runtime["train_batch_size"]),
                num_workers=args.num_workers,
                device=args.device,
                model_name=str(runtime["model_name"]),
                target_kind=args.target_kind,
                phi_head=run_flags["phi_head"],
                two_component=bool(run_flags.get("two_component", 0)),
                comp2_mode=str(run_flags.get("comp2_mode", args.comp2_mode)),
                comp2_gating=str(run_flags.get("comp2_gating", "none")),
                lambda_comp2=float(run_flags.get("lambda_comp2", args.lambda_comp2)),
                basis_mode=str(getattr(args, "basis_mode", "off")),
                basis_size=int(getattr(args, "basis_size", 4)),
                lambda_basis_l1=float(getattr(args, "lambda_basis_l1", 0.0)),
                lambda_basis_energy=float(getattr(args, "lambda_basis_energy", 0.0)),
                basis_init=str(getattr(args, "basis_init", "small_random")),
                basis_norm=str(getattr(args, "basis_norm", "unit_energy")),
                use_physics_residual=run_flags["use_physics_residual"],
                residual_weighting=run_flags["residual_weighting"],
                lambda_resid=float(run_flags["lambda_resid"]),
                enable_tensorboard=False,
                log_dir=str(outdir / "runs" / f"seed_{seed}"),
                ckpt_path=str(outdir / "ckpts" / f"sweep_seed{seed}_{i:03d}.pt"),
                run_name=f"sweep_s{seed}_{i:03d}",
                seed=int(seed),
            )
            device = torch.device(
                cfg.device
                if torch.cuda.is_available() or str(cfg.device) == "cpu"
                else "cpu"
            )
            if str(device) != str(cfg.device):
                print(
                    f"[sweep] requested device '{cfg.device}' unavailable; falling back to '{device}'"
                )
                cfg.device = str(device)
            model = build_model(cfg, device)
            tr, va = make_dataloaders(
                device=device,
                batch_size=cfg.train_batch_size,
                num_workers=cfg.num_workers,
                materialize=False,
                outtype="complex",
                target_kind=cfg.target_kind,
                seed=cfg.seed,
                return_detector_ctx=True,
                return_k=bool(cfg.two_component and str(cfg.comp2_gating) == "oracle"),
                pin_memory=bool(device.type == "cuda" and cfg.num_workers > 0),
                persistent_workers=False,
            )
            if args.dump_label_map and not did_collect_label_stats:
                _update_label_map_stats(label_stats, tr.dataset)
                _update_label_map_stats(label_stats, va.dataset)
                did_collect_label_stats = True
            trainer = EggrollESTrainer(model, tr, va, cfg, Path(cfg.log_dir))
            trainer.train()
            row = {
                "seed": int(seed),
                "phi_head": cfg.phi_head,
                "two_component": int(bool(cfg.two_component)),
                "comp2_mode": str(getattr(cfg, "comp2_mode", "lognormal")),
                "comp2_gating": str(getattr(cfg, "comp2_gating", "none")),
                "use_physics_residual": int(cfg.use_physics_residual),
                "basis_mode": str(getattr(cfg, "basis_mode", "off")),
                "basis_size": int(getattr(cfg, "basis_size", 4)),
                "lambda_basis_l1": float(getattr(cfg, "lambda_basis_l1", 0.0)),
                "lambda_basis_energy": float(getattr(cfg, "lambda_basis_energy", 0.0)),
                "residual_weighting": cfg.residual_weighting,
                "lambda_resid": float(cfg.lambda_resid),
                "lambda_comp2": float(getattr(cfg, "lambda_comp2", args.lambda_comp2)),
            }
            row.update(
                _evaluate_run(
                    trainer,
                    max_eval_batches=int(runtime["max_eval_batches"]),
                    residual_abort_threshold=float(args.residual_abort_threshold),
                )
            )
            row["invalid"] = int(
                int(row.get("aborted", 0)) != 0
                or (not math.isfinite(float(row.get("residual_energy_psd", math.nan))))
                or any(
                    (
                        k in row
                        and math.isfinite(float(row.get(k, math.nan)))
                        and float(row.get(k, math.nan)) > 0.0
                    )
                    for k in ("frac_nonfinite_h", "frac_nonfinite_resid", "frac_nonfinite_psd")
                )
            )
            if row.get("invalid_reason"):
                print(
                    f"[guardrail] marking config invalid (seed={seed}, idx={i}): "
                    f"{row['invalid_reason']}"
                )
            rows.append(row)
            existing.add(key)
            ran += 1
            if args.safe_mode:
                _persist_outputs(outdir, rows)
        if stop:
            break

    csv_path, json_path, agg_csv_path, agg_rows = _persist_outputs(outdir, rows)
    deployable_ranked = None
    if args.deployable_only:
        deployable_ranked = _write_deployable_ranked(outdir, agg_rows)
    if args.dump_label_map:
        _write_label_map(outdir, label_stats)

    if not args.no_plots:
        try:
            import matplotlib.pyplot as plt

            labels = [
                f"{r['phi_head']}-two{int(r.get('two_component',0))}-m{r.get('comp2_mode','lognormal')}-g{r.get('comp2_gating','none')}-{r['use_physics_residual']}-{r['residual_weighting']}-l{r['lambda_resid']}-lc{r.get('lambda_comp2',args.lambda_comp2)}"
                for r in rows
            ]
            x = np.arange(len(rows))
            fig, ax = plt.subplots(figsize=(max(6, len(rows) * 1.2), 3))
            ax.bar(x, [r["phi_circ_mae_rad"] for r in rows])
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_title("phi_circ_mae_rad")
            fig.tight_layout()
            fig.savefig(outdir / "phi_circ_mae.png", dpi=120)
            plt.close(fig)
        except Exception:
            pass

    print(f"Sweep done: ran={ran} skipped_resume={skipped_resume} rows_total={len(rows)}")
    if agg_rows:
        print(f"Wrote sweep results to {csv_path}, {json_path}, and {agg_csv_path}")
    else:
        print(f"Wrote sweep results to {csv_path} and {json_path}")
    if deployable_ranked is not None:
        print(f"Wrote deployable ranking to {deployable_ranked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
