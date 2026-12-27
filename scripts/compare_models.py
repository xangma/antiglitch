from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antiglitch.cvnn import WaveformCNN
from antiglitch.cvnn.es.config import DEFAULT_PHASE_MODEL, PHASE_MODELS

PRIMARY_MODELS = {
    DEFAULT_PHASE_MODEL: "primary",
    "phase_hybrid": "physics_comparator",
    "phase_real": "real_baseline",
}


def _run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _parse_csv_bool(text: str) -> list[bool]:
    out: list[bool] = []
    for tok in str(text).split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t in {"1", "true", "t", "yes", "y"}:
            out.append(True)
        elif t in {"0", "false", "f", "no", "n"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid bool token '{tok}' in '{text}'")
    return out


def _parse_csv_float(text: str) -> list[float]:
    out: list[float] = []
    for tok in str(text).split(","):
        t = tok.strip()
        if not t:
            continue
        out.append(float(t))
    return out


def _choices(text: str, *allowed: str) -> list[str]:
    values = [value.strip().lower() for value in text.split(",") if value.strip()]
    for value in values:
        if value not in allowed:
            raise ValueError(f"Unsupported option {value!r}, expected one of {allowed}")
    return values


@dataclass(frozen=True)
class AblationCfg:
    complex_aware_attention: bool
    rel_pos_bias: bool
    input_mode: str
    overlap_weight: float
    use_freq_features: bool
    detector_fusion: str
    rel_pos_scheme: str
    align_mode: str
    phase_align_mode: str
    model_name: str = "param_transformer"

    def label(self) -> str:
        if self.model_name != "param_transformer":
            return self.model_name
        return (
            f"ca{int(self.complex_aware_attention)}_"
            f"rp{int(self.rel_pos_bias)}_"
            f"rs{self.rel_pos_scheme}_"
            f"im{self.input_mode}_"
            f"ov{self.overlap_weight:g}_"
            f"uf{int(self.use_freq_features)}_"
            f"df{self.detector_fusion}_"
            f"a{self.align_mode}_"
            f"p{self.phase_align_mode}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Compare phase models or run transformer ablations with AdamW."
        )
    )
    ap.add_argument("--outdir", type=str, required=True)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--waveform_seeds", type=int, nargs="+", help="Compare waveform estimators at these seeds")
    ap.add_argument("--datadir", default="data", help="Snippet folder for waveform comparison")
    ap.add_argument("--injections", help="Optional paired validation signals for waveform comparison")
    ap.add_argument("--train_injections", help="Independent training signals for four-way waveform mixtures")
    ap.add_argument("--joint_weight", type=float, help="Joint glitch and merger heads with this paired distortion penalty")
    ap.add_argument("--noise_pair", action="store_true", help="Train the joint glitch head with off-centre noise pairs")
    ap.add_argument("--natural_phase", action="store_true", help="Keep real training triggers at measured phase")
    ap.add_argument("--trigger_fraction", type=float, default=1., help="Fraction of real training groups per stratum")
    ap.add_argument("--phase_evolution", choices=("curvature", "magnitude"), help="Joint spectral phase features or control")
    ap.add_argument("--joint_bank", help="Joint Bayesian local fit with a training-only merger archive")
    ap.add_argument("--context_bank", help="Predict real-trigger mergers from earlier strain using training templates")
    ap.add_argument("--shuffle_context", action="store_true", help="Rotate merger predictions between validation events")
    ap.add_argument("--replay_dir", help="Evaluate saved waveform models without training or updating weights")
    ap.add_argument("--real_benchmark", action="store_true", help="Replay archived fits and refit conventional controls")
    ap.add_argument("--waveform_models", nargs="+", choices=WaveformCNN.variants)
    ap.add_argument("--match_reference", help="Freeze subtraction strengths from a prior validation replay")
    modes.add_argument(
        "--phase_comparison", nargs="?", const="all", choices=("primary", "all"),
        help="Run the equivariant, hybrid and real CNNs (primary) or all seven models (default).",
    )
    ap.add_argument("--baseline_dir", type=str, default="")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--train_mode", choices=("sgd",), default="sgd")
    ap.add_argument("--train_batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--materialize_train", type=int, choices=[0, 1], default=0)
    ap.add_argument("--materialize_test", type=int, choices=[0, 1], default=0)
    ap.add_argument("--max_eval_batches", type=int, default=32)
    ap.add_argument("--noise_scale", type=float, default=0.003)
    ap.add_argument("--run_name_prefix", type=str, default="transformer_ablate")

    # SGD knobs
    ap.add_argument("--sgd_epochs", type=int, default=5)
    ap.add_argument("--sgd_lr", type=float, default=1e-3)
    ap.add_argument("--sgd_weight_decay", type=float, default=0.01)
    ap.add_argument("--sgd_grad_clip", type=float, default=1.0)
    ap.add_argument("--sgd_warmup_steps", type=int, default=100)
    ap.add_argument("--sgd_max_train_batches", type=int, default=0)
    ap.add_argument("--sgd_max_val_batches", type=int, default=0)

    # ES knobs
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--population_size", type=int, default=16)
    ap.add_argument("--eval_batches_per_member", type=int, default=2)

    # Ablation grid
    ap.add_argument("--complex_aware_attention", type=str, default="0,1")
    ap.add_argument("--rel_pos_bias", type=str, default="0,1")
    ap.add_argument("--input_mode", type=str, default="fd,tf")
    ap.add_argument("--overlap_weight", type=str, default="0,0.05")
    ap.add_argument("--use_freq_features", type=str, default="0,1")
    ap.add_argument("--detector_fusion", type=str, default="none,concat")
    ap.add_argument("--align_mode", type=str, default="none")
    ap.add_argument("--align_ref_t0", type=float, default=0.0)
    ap.add_argument("--align_warmup_steps", type=int, default=0)
    ap.add_argument("--align_pred_every_n_steps", type=int, default=1)
    ap.add_argument("--phase_align_mode", type=str, default="none")
    ap.add_argument("--phase_align_ref_phi", type=float, default=0.0)
    ap.add_argument("--phase_align_warmup_steps", type=int, default=0)
    ap.add_argument("--phase_align_pred_every_n_steps", type=int, default=1)
    ap.add_argument("--phase_align_band_fmin", type=float, default=None)
    ap.add_argument("--phase_align_band_fmax", type=float, default=None)
    ap.add_argument(
        "--rel_pos_scheme",
        type=str,
        default="index",
        help="CSV list for transformer_rel_pos_scheme: index,log_freq",
    )
    ap.add_argument("--transformer_log_freq_buckets", type=int, default=48)
    ap.add_argument("--transformer_log_freq_max_ratio", type=float, default=8.0)
    return ap


def _build_grid(args: argparse.Namespace) -> list[AblationCfg]:
    if args.phase_comparison:
        names = PRIMARY_MODELS if args.phase_comparison == "primary" else (*PHASE_MODELS, "param_transformer")
        return [
            AblationCfg(False, name == "param_transformer", "fd", 0., False, "none",
                        "index", "none", "none", name)
            for name in names
        ]
    ca_vals = _parse_csv_bool(args.complex_aware_attention)
    rp_vals = _parse_csv_bool(args.rel_pos_bias)
    im_vals = _choices(args.input_mode, "fd", "tf")
    ov_vals = _parse_csv_float(args.overlap_weight)
    uf_vals = _parse_csv_bool(args.use_freq_features)
    df_vals = _choices(args.detector_fusion, "none", "concat", "latent_xattn")
    rs_vals = _choices(args.rel_pos_scheme, "index", "log_freq")
    align_vals = _choices(args.align_mode, "none", "gt", "pred")
    phase_align_vals = _choices(args.phase_align_mode, "none", "gt", "pred", "zero_mean")
    grid: list[AblationCfg] = []
    for ca, rp, rs, im, ov, uf, df in product(
        ca_vals, rp_vals, rs_vals, im_vals, ov_vals, uf_vals, df_vals
    ):
        # Alignment is FD-only; avoid redundant TF runs when users provide alignment lists.
        if str(im) == "fd":
            a_vals = align_vals
            p_vals = phase_align_vals
        else:
            a_vals = ["none"]
            p_vals = ["none"]
        for am, pm in product(a_vals, p_vals):
            grid.append(
                AblationCfg(
                    complex_aware_attention=ca,
                    rel_pos_bias=rp,
                    input_mode=im,
                    overlap_weight=float(ov),
                    use_freq_features=uf,
                    detector_fusion=df,
                    rel_pos_scheme=rs,
                    align_mode=str(am),
                    phase_align_mode=str(pm),
                )
            )
    if not grid:
        raise ValueError("Ablation grid is empty; provide at least one value per dimension.")
    return grid


def _extract_metrics(metrics_payload: dict[str, Any]) -> dict[str, float | None]:
    # SGD script format
    if "best_val" in metrics_payload:
        src = dict(metrics_payload.get("best_val", {}))
        src["loss"] = metrics_payload.get("best_val_loss", src.get("loss"))
    else:
        src = dict(metrics_payload.get("test_eval", {}))
    if src.get("loss") is None:
        raise ValueError("Missing validation loss")
    out: dict[str, float | None] = {}
    for key in (
        "loss",
        "param_mae_log_amp",
        "param_mse_log_amp",
        "param_mae_log_f0",
        "param_mse_log_f0",
        "param_mae_log_gamma",
        "param_mse_log_gamma",
        "param_mae_t0",
        "param_mse_t0",
        "t0_abs_p90",
        "phi_circ_mae_rad",
        "phi_circ_rmse_rad",
        "overlap",
    ):
        val = src.get(key)
        if val is not None and not np.isfinite(float(val)):
            raise ValueError(f"Non-finite validation metric: {key}")
        out[key] = None if val is None else float(val)
    return out


def _run_one(args: argparse.Namespace, cfg: AblationCfg, run_dir: Path) -> dict[str, float | None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    attn_mode = "complex" if cfg.complex_aware_attention else "standard"
    tf_mode = int(cfg.input_mode == "tf")
    rel_pos = int(cfg.rel_pos_bias)
    rel_pos_scheme = str(cfg.rel_pos_scheme) if rel_pos == 1 else "index"
    align_mode = str(cfg.align_mode) if tf_mode == 0 else "none"
    phase_align_mode = str(cfg.phase_align_mode) if tf_mode == 0 else "none"
    overlap_w = float(cfg.overlap_weight)
    use_freq_features = int(cfg.use_freq_features)
    detector_fusion = str(cfg.detector_fusion)
    phase_band_tag = ""
    if (
        phase_align_mode == "zero_mean"
        and args.phase_align_band_fmin is not None
        and args.phase_align_band_fmax is not None
    ):
        phase_band_tag = (
            f"_pb{float(args.phase_align_band_fmin):g}-{float(args.phase_align_band_fmax):g}"
        )
    run_name = f"{args.run_name_prefix}_{cfg.label()}{phase_band_tag}_s{int(args.seed)}"

    shared = (
        "device", "seed", "train_batch_size", "num_workers", "materialize_train",
        "materialize_test", "noise_scale", "sgd_epochs", "sgd_lr", "sgd_weight_decay",
        "sgd_grad_clip", "sgd_warmup_steps", "sgd_max_train_batches", "sgd_max_val_batches",
        "align_ref_t0", "align_warmup_steps", "align_pred_every_n_steps", "phase_align_ref_phi",
        "phase_align_warmup_steps", "phase_align_pred_every_n_steps",
    )
    options = {name: getattr(args, name) for name in shared}
    options.update(
        outdir=run_dir, preset="transformer_param_pe_sgd", train_mode="sgd",
        model_name=cfg.model_name, run_name=run_name, transformer_attn_score_mode=attn_mode,
        transformer_use_rel_pos_bias=rel_pos, transformer_rel_pos_scheme=rel_pos_scheme,
        transformer_use_tf_mode=tf_mode, lambda_overlap=overlap_w, use_freq_features=use_freq_features,
        detector_fusion=detector_fusion, align_mode=align_mode, phase_align_mode=phase_align_mode,
    )
    if rel_pos_scheme == "log_freq":
        options.update(transformer_log_freq_buckets=args.transformer_log_freq_buckets,
                       transformer_log_freq_max_ratio=args.transformer_log_freq_max_ratio)
    if phase_align_mode == "zero_mean":
        options.update(phase_align_band_fmin=args.phase_align_band_fmin,
                       phase_align_band_fmax=args.phase_align_band_fmax)
    cmd = [sys.executable, "scripts/train_transformer_sgd.py"]
    for key, value in options.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    if args.phase_comparison:
        cmd.extend(["--predict_uncertainty", "0", "--phi_head", "sincos", "--log_backend", "none"])
    _run(cmd)
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise RuntimeError(f"Missing metrics file: {metrics_path}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = _extract_metrics(payload)
    if args.phase_comparison:
        report = run_dir / "subtraction.json"
        _run([sys.executable, "scripts/eval_static.py", "--ckpt",
              str(run_dir / "checkpoint" / "sgd_best.pt"), "--device", args.device,
              "--split", "validation", "--output", str(report)])
        scores = json.loads(report.read_text(encoding="utf-8"))["medians"]
        metrics.update(energy_ratio=scores[cfg.model_name]["all"]["energy_ratio"],
                       worse_fraction=scores[cfg.model_name]["all"]["worse_fraction"],
                       analytic_ratio=scores["analytic"]["all"]["energy_ratio"])
    return metrics


def _paired_differences(rows):
    """Bootstrap matched event differences by independent GPS group for a single seed."""
    scores = {}
    reference_ids = None
    for row in rows:
        payload = json.loads((Path(row["run_dir"]) / "subtraction.json").read_text())
        name = row["model_name"]
        events = [e for e in payload["events"] if e["method"] == name]
        ids = (payload["manifest_hash"], [(e["group"], e["event"]) for e in events])
        if reference_ids is not None and ids != reference_ids:
            raise ValueError("Phase comparison requires identical evaluation events")
        reference_ids = ids
        scores[name] = np.array([e["energy_ratio"] for e in events])
    groups = np.array([group for group, _ in reference_ids[1]])
    indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([indices[i] for i in draw])
             for draw in rng.integers(len(indices), size=(2000, len(indices)))]
    for row in rows:
        delta = scores[row["model_name"]] - scores["phase_real"]
        lo, hi = np.percentile([np.median(delta[draw]) for draw in draws], [2.5, 97.5])
        row.update(phase_role=PRIMARY_MODELS.get(row["model_name"], "additional_control"),
                   median_delta_vs_real=float(np.median(delta)),
                   delta_ci_low=float(lo), delta_ci_high=float(hi))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _row_from_cfg(
    args: argparse.Namespace, cfg: AblationCfg, run_dir: Path, metrics: dict[str, float | None]
) -> dict[str, Any]:
    tf_mode = int(str(cfg.input_mode) == "tf")
    rel_pos_eff = int(cfg.rel_pos_bias)
    rel_scheme_eff = str(cfg.rel_pos_scheme) if rel_pos_eff == 1 else "index"
    align_eff = str(cfg.align_mode) if tf_mode == 0 else "none"
    phase_eff = str(cfg.phase_align_mode) if tf_mode == 0 else "none"
    return {
        "idx": -1,
        "model_name": cfg.model_name,
        "seed": args.seed,
        "train_mode": str(args.train_mode),
        "run_dir": str(run_dir),
        "complex_aware_attention": int(cfg.complex_aware_attention),
        "rel_pos_bias": rel_pos_eff,
        "rel_pos_scheme": rel_scheme_eff,
        "log_freq_num_buckets": int(args.transformer_log_freq_buckets),
        "log_freq_max_ratio": float(args.transformer_log_freq_max_ratio),
        "input_mode": str(cfg.input_mode),
        "overlap_weight": float(cfg.overlap_weight),
        "use_freq_features": int(cfg.use_freq_features),
        "detector_fusion": str(cfg.detector_fusion),
        "align_mode": align_eff,
        "align_ref_t0": float(args.align_ref_t0),
        "align_warmup_steps": int(args.align_warmup_steps),
        "align_pred_every_n_steps": int(args.align_pred_every_n_steps),
        "phase_align_mode": phase_eff,
        "phase_align_ref_phi": float(args.phase_align_ref_phi),
        "phase_align_warmup_steps": int(args.phase_align_warmup_steps),
        "phase_align_pred_every_n_steps": int(args.phase_align_pred_every_n_steps),
        "phase_align_band_fmin": (
            float(args.phase_align_band_fmin) if args.phase_align_band_fmin is not None else None
        ),
        "phase_align_band_fmax": (
            float(args.phase_align_band_fmax) if args.phase_align_band_fmax is not None else None
        ),
        **metrics,
    }


def _energy(spectrum):
    return spectrum.abs().square().sum(-1)


def _training_cases(noise, glitch, signal=None):
    """Keep the target restricted to the glitch, even when a signal overlaps it."""
    import torch

    energy = _energy(glitch)
    if signal is None:
        return (noise + glitch)[None], glitch[None], energy[None]
    signal = signal.repeat(4, 1)
    zero = torch.zeros_like(glitch)
    # Use the paired signal energy as the penalty scale where there is no glitch.
    scale = _energy(signal)
    return (
        torch.stack((noise + glitch, noise + glitch + signal, noise, noise + signal)),
        torch.stack((glitch, glitch, zero, zero)),
        torch.stack((energy, energy, scale, scale)),
    )


def _joint_loss(model, base, signal, glitch, known, penalty, background=None):
    """The injected difference is known even on real triggers where the glitch is unknown."""
    import torch

    g, h = model(torch.cat((base, base + signal)), components=True)
    g0, g1 = g.chunk(2)
    h0, h1 = h.chunk(2)
    es, eg = _energy(signal), _energy(glitch)
    # Above time-domain norm 40, weight relative errors linearly with glitch amplitude.
    scale = torch.where(eg > 0, eg / (eg / (40**2 / 2)).clamp_min(1).sqrt(), es)
    reconstruction = (_energy(g0 - glitch) + _energy(g1 - glitch)) / (2 * scale)
    merger = torch.where(known, (_energy(h0) + _energy(h1 - signal)) / 2, _energy(h1 - h0 - signal))
    loss = reconstruction * known + (0.2 * merger + penalty * _energy(g1 - g0)) / es
    if background is not None and (~known).any():
        # Exchangeable noise cancels in the conditional mean of the difference given the sum.
        x, b = base[~known] / np.sqrt(2), background[~known] / np.sqrt(2)
        observed = x + b
        error = (model(observed) - (x - b))[:, 1:-1]
        rms = observed[:, 1:-1].abs().square().mean(1).clamp_min(1).sqrt()
        loss[~known] += error.abs().square().mean(1) / rms
    return loss


def _trigger_map(ds, fraction, seed):
    """Repeat nested subsets at fixed update count. Stratify groups by the first event."""
    import torch
    from scripts.eval_static import central_power

    rng = np.random.default_rng(seed)
    groups, first = np.unique(ds.group_ids, return_index=True)
    loud = central_power(torch.as_tensor(ds.X_raw[first])) > 2
    strata = {}
    for group, (ifo, kind, _), flag in zip(groups, ds.train_ids[first].tolist(), loud.tolist(), strict=True):
        strata.setdefault((ifo, kind, flag), []).append(group)
    selected = []
    for ids in strata.values():
        count = max(1, round(len(ids) * fraction))
        selected.extend(rng.permutation(ids)[:count])
    members = np.flatnonzero(np.isin(ds.group_ids, selected))
    return np.resize(rng.permutation(members), len(ds))


def _train_waveform(args, seed, model, x, fit, target, reference, pairs=None, trigger_map=None):
    import torch
    from antiglitch.cvnn.es.sgd_trainer import _warmup_cosine_lr_lambda

    rng = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sgd_lr, weight_decay=args.sgd_weight_decay)
    cases, rows, _ = x.shape
    sources = rows // 4
    steps = args.sgd_epochs * ((rows - 1) // args.train_batch_size + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _warmup_cosine_lr_lambda(
        step, total_steps=steps, warmup_steps=args.sgd_warmup_steps))
    history = []
    for epoch in range(args.sgd_epochs):
        errors = []
        order = torch.randperm(rows, device=x.device, generator=rng)
        for ix in order.split(args.train_batch_size):
            # One case per window per epoch. Cycle every window through all cases.
            case = (ix // sources + ix % sources + epoch) % (4 if pairs is not None else cases)
            # Consume the same random draw even when keeping the measured phase.
            rot = torch.exp(2j * torch.pi * torch.rand(len(ix), 1, device=x.device, generator=rng))
            optimizer.zero_grad(set_to_none=True)
            if pairs is not None:
                triggers, bank, inv = pairs
                # Only the real-trigger case changes under subsampling or phase preservation.
                measured = case == 3
                if trigger_map is not None:
                    mapped = ix // sources * sources + trigger_map[ix % sources]
                    ix = torch.where(measured, mapped, ix)
                if args.natural_phase:
                    rot = torch.where(measured[:, None], 1., rot)
                # Redraw the merger independently of the source and whiten with the recipient PSD.
                phase, strength, loud = torch.rand(3, len(ix), 1, device=x.device, generator=rng)
                signal = bank[torch.randint(sources, ix.shape, device=x.device, generator=rng)] * inv[ix]
                signal = signal / signal.norm(dim=1, keepdim=True) * (6 * 4**strength / np.sqrt(2))
                signal = signal * torch.exp(2j * torch.pi * phase)
                glitch = target[0, ix] * torch.where(case[:, None] == 1, 2 * 6**loud, 1.)
                glitch = glitch * (case[:, None] < 2)
                noise = x[0, ix]
                base = torch.where(measured[:, None], triggers[ix % sources], noise + glitch)
                background = noise * rot if args.noise_pair else None
                loss = _joint_loss(model, base * rot, signal, glitch * rot, ~measured, args.joint_weight, background)
            else:
                pred = model(x[case, ix] * rot, fit[case, ix] * rot)
                loss = _energy(pred - target[case, ix] * rot) / reference[case, ix]
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.sgd_grad_clip, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            errors.append(loss.detach())
        history.append(float(torch.cat(errors).mean()))
    return history


def _matched_scores(scores, groups, reference=None):
    """Estimate a subtraction fraction outside each event group, separately per model and seed."""
    _, index = np.unique(groups, return_inverse=True)
    count = np.bincount(index)
    if len(count) < 2:
        raise ValueError("Matching requires at least two independent validation groups")
    scores = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    ref = scores if reference is None else reference
    result = {}
    for key, cost in (("gain90", 1 - np.asarray(ref["overlap_gain"])),
                      ("distortion10", ref["overlap_distortion"])):
        means = np.bincount(index, weights=cost) / count
        held_out = (means.sum() - means[index]) / (len(count) - 1)
        a = 0.1 / np.maximum(held_out, 0.1)
        # ||a p - g||² / ||g||² interpolates the full error with a quadratic correction.
        error = 1 + a * (scores["overlap"] - 1) - a * (1 - a) * scores["overlap_power"]
        row = dict(strength=a, overlap=error)
        for prefix in ("", "overlap_"):
            row[prefix + "gain"] = 1 - a * (1 - scores[prefix + "gain"])
            row[prefix + "distortion"] = a * scores[prefix + "distortion"]
        result[key] = {k: v.tolist() for k, v in row.items()}
    return result


def _load_waveform_checkpoint(path, metadata, device):
    """Check the dataset and training options before replaying frozen weights."""
    import torch

    saved = torch.load(path, map_location=device, weights_only=True)
    # Earlier runs used random rotations and the full training set.
    if "variant" not in saved:
        saved["variant"] = WaveformCNN.variant_from_flags(
            saved.get("complex_conv", False), saved.get("radial", False)
        )
    saved.setdefault("noise_pair", False)
    saved.setdefault("evolution", None)
    saved.setdefault("natural_phase", False)
    saved.setdefault("trigger_fraction", 1.)
    for field, value in metadata.items():
        if field not in saved or saved[field] != value:
            raise ValueError(f"Checkpoint metadata mismatch for {path.stem} ({field})")
    return saved["model_state"]


def _validate_waveform_options(args, outdir):
    """Reject incompatible settings before loading any snippets or writing checkpoints."""
    joint = args.joint_weight is not None
    if not 0 < args.trigger_fraction <= 1:
        raise ValueError("Use a trigger fraction in (0, 1]")
    if not joint and (args.noise_pair or args.phase_evolution or args.natural_phase or args.trigger_fraction < 1):
        raise ValueError("These training controls require --joint_weight")
    if args.shuffle_context and not args.context_bank:
        raise ValueError("Shuffling requires a context bank")
    if args.context_bank and not (args.replay_dir and args.injections and joint):
        raise ValueError("Inspiral context requires joint replay with validation injections")
    if args.joint_bank and (not joint or args.context_bank):
        raise ValueError("--joint_bank requires local joint estimation")
    if args.real_benchmark and not args.replay_dir:
        raise ValueError("Use --real_benchmark with frozen weights via --replay_dir")
    if not args.waveform_seeds:
        if any((args.injections, args.train_injections, args.replay_dir, args.match_reference,
                args.waveform_models, args.datadir != "data", joint)):
            raise ValueError("Use --waveform_seeds for custom data and injections")
        return
    for variant in args.waveform_models or ():
        WaveformCNN.validate_variant(variant, joint=joint, evolution=args.phase_evolution)
    if min(args.sgd_epochs, args.train_batch_size, args.sgd_grad_clip) <= 0:
        raise ValueError("Waveform comparison requires positive epochs, batch size and gradient clip")
    if len(set(args.waveform_seeds)) != len(args.waveform_seeds):
        raise ValueError("Use distinct waveform seeds")
    if joint and (not np.isfinite(args.joint_weight) or args.joint_weight < 0 or
                  not (args.train_injections or args.replay_dir)):
        raise ValueError("Joint estimation needs a finite nonnegative weight and training injections or replay")
    if args.replay_dir and (args.train_injections or (outdir / "waveforms.json").exists()):
        raise ValueError("Replay needs a fresh report path and no training injections")
    if args.match_reference and not (args.replay_dir and args.injections):
        raise ValueError("Use a matching reference with replay and validation injections")


def _compare_waveforms(args, outdir):
    """Train for a fixed budget. Only evaluate the final weights on validation."""
    import torch
    from scripts.eval_static import (
        archive_power, bank_estimate, central_power, joint_bayes, load_injections,
        merger_context, signal_response, waveform_examples,
    )
    from antiglitch.cvnn.es.loaders import make_dataloaders

    joint = args.joint_weight is not None
    device = torch.device(args.device)
    train, val = make_dataloaders(device, args.train_batch_size, 0, seed=123,
                                  target_kind="param5", datadir=args.datadir)
    ds = val.dataset
    if set(train.dataset.group_ids) & set(ds.group_ids):
        raise ValueError("Training and validation groups overlap")

    def injections(path, dataset, inv=None):
        strain = load_injections(path, dataset.event_ids).to(device)
        if inv is not None:
            strain = strain * inv[:len(dataset)]
        strain[:, [0, -1]] = 0
        power = _energy(strain)
        if not (torch.isfinite(power) & (power > 0)).all():
            raise ValueError("Each injection needs finite positive in-band energy")
        return strain

    pairs = None
    if not args.replay_dir:
        noise, glitch, freqs, weight = waveform_examples(train.dataset, device)
        if joint:
            bank = injections(args.train_injections, train.dataset)
            pairs = torch.as_tensor(train.dataset.X_raw, device=device), bank, weight
            x, target, fit, reference = noise[None], glitch[None], None, None
        else:
            training = injections(args.train_injections, train.dataset, weight) if args.train_injections else None
            x, target, reference = _training_cases(noise, glitch, training)
            fit = torch.stack([bank_estimate(case, freqs, weight) for case in x])
    background, truth, freqs, inv = waveform_examples(ds, device)
    n = len(ds)
    raw = torch.as_tensor(ds.X_raw, device=device)
    real = raw.clone()
    real[:, [0, -1]] = 0
    # Hold out a nonlinear phase law to probe transfer beyond the training family.
    curved = truth[:2*n] * torch.exp(3j * (freqs / 300).square())
    data = [background + truth, background[:2*n] + curved, background[:n], real]
    if args.injections:
        signal = injections(args.injections, ds, inv)
        repeated = signal.repeat(4, 1)
        data.extend((real + signal, data[0] + repeated))
    context_hash = None
    if args.context_bank:
        context_hash = sha256(Path(args.context_bank).read_bytes()).hexdigest()
        context = merger_context(ds, train.dataset.event_ids, args.context_bank, args.injections, inv[:n])
        if args.shuffle_context:
            if n < 2 or np.any(ds.group_ids == np.roll(ds.group_ids, 1)):
                raise ValueError("Shuffled context must come from another validation group")
            context = context.roll(1, dims=1)
        data[3], data[4] = real - context[0], real + signal - context[1]
    observed = torch.cat(data)
    weights = inv[:n].repeat(len(observed)//n, 1)
    base = bank_estimate(observed, freqs, weights)
    report = dict(manifest_hash=ds.manifest_hash, split=ds.split, events=ds.event_ids.tolist(),
                  groups=ds.group_ids.tolist(), options=vars(args), models={})
    if args.real_benchmark or joint:
        report["sources"] = ds.test_ids.tolist()
    if args.joint_bank:
        report["joint_sha256"] = sha256(Path(args.joint_bank).read_bytes()).hexdigest()
    if args.context_bank:
        gain, distortion = signal_response(*context, signal)
        report.update(context_sha256=context_hash, context_weighting="power9", context_gain=gain.tolist(),
                      context_error=distortion.tolist(), context_null_power=central_power(context[0]).tolist())
    if args.real_benchmark:
        report["archive"] = {}
        for name in ("mle", "v3"):
            path = Path(args.datadir) / f"all_PE_{name}.json"
            powers = archive_power(path, report["sources"], raw, freqs, inv[:n], normalized=name == "mle")
            report["archive"][name] = dict(sha256=sha256(path.read_bytes()).hexdigest(), power512=powers)
    if not args.replay_dir:
        report.update(n_train=len(noise), training_cases=4 if joint else len(x))
    frozen = None
    if args.match_reference:
        frozen = json.loads(Path(args.match_reference).read_text())
        if frozen.get("joint_sha256") != report.get("joint_sha256"):
            raise ValueError("Matching reference must use the same joint bank")
        if (any(frozen.get(k) != report.get(k) for k in ("context_sha256", "context_weighting")) or
                frozen["options"].get("shuffle_context", False) != args.shuffle_context):
            raise ValueError("Matching reference must use the same inspiral context")
        if any(frozen[k] != report[k] for k in ("manifest_hash", "split", "events", "groups")):
            raise ValueError("Matching reference must use the same ordered validation groups")
        if args.real_benchmark and "archive" not in frozen:
            raise ValueError("Generate the matching reference with --real_benchmark too")

    def score(name, pred, **info):
        estimates, extrapolation, removed, centre, *injected = pred.split([len(d) for d in data])
        error = torch.cat((_energy(estimates - truth) / _energy(truth),
                           _energy(extrapolation - curved) / _energy(curved)))
        single, double, extrapolated = error.view(3, 2, n).mean(1)
        clean = real - centre
        metrics = dict(single=single, double=double, curved=extrapolated,
                       background=_energy(removed) / _energy(background[:n]),
                       real=_energy(clean) / _energy(real))
        if args.real_benchmark or joint:
            # Preserve the measured DC and Nyquist bins in the time-domain residual.
            metrics.update(power512=central_power(raw - centre), fit_power512=central_power(centre))
        if args.injections:
            metrics["gain"], metrics["distortion"] = signal_response(clean, real + signal - injected[0], signal)
            metrics["injected_power512"] = central_power(raw - injected[0])
            gain, distortion = signal_response(data[0] - estimates, data[-1] - injected[1], repeated)
            metrics["overlap"] = (_energy(injected[1] - truth) / _energy(truth)).view(4, n).mean(0)
            metrics["overlap_power"] = (_energy(injected[1]) / _energy(truth)).view(4, n).mean(0)
            metrics["overlap_gain"] = gain.view(4, n).mean(0)
            metrics["overlap_distortion"] = distortion.view(4, n).mean(0)
        scores = {k: v.tolist() for k, v in metrics.items()}
        if args.injections and len(set(ds.group_ids)) > 1:
            ref = frozen["models"][name]["scores"] if frozen is not None else None
            info["matched"] = _matched_scores(scores, ds.group_ids, ref)
        report["models"][name] = dict(**info, scores=scores)
        print(name, {k: round(float(v.median()), 5) for k, v in metrics.items()}, flush=True)

    score("unchanged", torch.zeros_like(base))
    score("analytic", base)
    score("analytic_twice", base + bank_estimate(observed - base, freqs, weights))
    if args.joint_bank:
        score("lognormal_bayes", bank_estimate(observed, freqs, weights, "lognormal_bayes"))
        score("joint_bayes", joint_bayes(observed, freqs, inv[:n], injections(args.joint_bank, train.dataset)))
    if args.real_benchmark:
        for method in ("refined", "wavelet", "wavelet_bayes"):
            score(method, bank_estimate(observed, freqs, weights, method))
    variants = dict.fromkeys(args.waveform_models or ("real", "complex"))
    corrections = (False,) if joint else (False, True)
    for seed in args.waveform_seeds:
        mapping = None
        if args.trigger_fraction < 1:
            indices = _trigger_map(train.dataset, args.trigger_fraction, seed)
            mapping = torch.as_tensor(indices, device=device)
            report.setdefault("training_triggers", {})[seed] = np.unique(indices).tolist()
        for correction, variant in product(corrections, variants):
            mode = "joint" if joint else "correction" if correction else "direct"
            key = f"{variant}_{mode}_{seed}"
            torch.manual_seed(seed)
            model = WaveformCNN(
                variant=variant, correction=correction, joint=joint, evolution=args.phase_evolution,
            ).to(device)
            metadata = dict(correction=correction, complex_conv=model.complex_conv, variant=variant,
                            manifest_hash=ds.manifest_hash, seed=seed)
            if model.radial:
                metadata["radial"] = True
            if joint:
                metadata.update(joint_weight=args.joint_weight, noise_pair=args.noise_pair, evolution=args.phase_evolution,
                                natural_phase=args.natural_phase, trigger_fraction=args.trigger_fraction)
            path = Path(args.replay_dir or outdir) / f"{key}.pt"
            if args.replay_dir:
                model.load_state_dict(_load_waveform_checkpoint(path, metadata, device))
                history = []
            else:
                history = _train_waveform(args, seed, model, x, fit, target, reference, pairs, mapping)
                torch.save(dict(model_state=model.state_dict(), **metadata), path)
            digest = sha256(path.read_bytes()).hexdigest()
            if frozen is not None and frozen["models"][key].get("checkpoint_sha256") != digest:
                raise ValueError(f"Matching reference uses different weights for {key}")
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(a, b) for a, b in zip(observed.split(64), base.split(64), strict=True)])
            count = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
            score(key, pred, loss=history, parameters=count, checkpoint_sha256=digest)
    (outdir / "waveforms.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    outdir = Path(args.outdir).resolve()
    _validate_waveform_options(args, outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.waveform_seeds:
        return _compare_waveforms(args, outdir)
    grid = _build_grid(args)
    rows: list[dict[str, Any]] = []
    print(f"[ablation] runs={len(grid)} train_mode={args.train_mode}")
    for idx, cfg in enumerate(grid):
        run_dir = outdir / "runs" / f"{idx:02d}_{cfg.label()}"
        metrics = _run_one(args, cfg, run_dir)
        row = _row_from_cfg(args, cfg, run_dir, metrics)
        row["idx"] = int(idx)
        rows.append(row)
        print(f"[{idx+1}/{len(grid)}] {cfg.label()} validation loss {metrics['loss']:.5g}")

    if args.phase_comparison:
        _paired_differences(rows)
    _write_csv(outdir / "ablation_results.csv", rows)
    (outdir / "ablation_results.json").write_text(
        json.dumps({"rows": rows}, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )

    if str(args.baseline_dir).strip():
        print(
            "[ablation] baseline_dir provided but direct compare is skipped for SGD ablation outputs."
        )

    print(f"[ablation] wrote {outdir / 'ablation_results.csv'}")


if __name__ == "__main__":
    main()
