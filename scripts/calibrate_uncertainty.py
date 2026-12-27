from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm, t as student_t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.losses import (
    param5_uncertainty_channels,
    split_param5_uncertainty_prediction,
    target_in_param_head_space,
    uncertainty_nll_terms,
)
from antiglitch.cvnn.es.inference import load_predict_trainer

PARAMS = ("log_amp", "log_f0", "log_gamma", "t0")
NOMINAL_LEVELS = (0.68, 0.90, 0.95)

def central_interval_quantile(dist: str, dof: float, coverage: float) -> float:
    p = 0.5 * (1.0 + float(coverage))
    if str(dist).lower() == "student_t":
        return float(student_t.ppf(p, float(dof)))
    return float(norm.ppf(p))


def summarize_metrics(target: np.ndarray, mu: np.ndarray, sigma: np.ndarray, *, dist: str, dof: float, names: tuple[str, ...] = PARAMS) -> dict[str, float]:
    err = torch.as_tensor(mu - target, dtype=torch.float64)
    scale = torch.as_tensor(sigma, dtype=torch.float64).clamp_min(1e-9)
    nll = uncertainty_nll_terms(err, scale.log(), dist, dof).numpy()
    ae = err.abs().numpy()
    nominal_q = {level: central_interval_quantile(dist, dof, level) for level in NOMINAL_LEVELS}
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        s, e = sigma[:, i], ae[:, i]
        corr = 0.0 if s.std() < 1e-12 or e.std() < 1e-12 else float(np.corrcoef(s, e)[0, 1])
        out[f"nll_{name}"] = float(nll[:, i].mean())
        out[f"sigma_mean_{name}"] = float(s.mean())
        out[f"scale_1x_coverage_{name}"] = float((e <= s).mean())
        out[f"scale_2x_coverage_{name}"] = float((e <= (2.0 * s)).mean())
        for level, q in nominal_q.items():
            out[f"coverage_{int(round(100 * level))}_{name}"] = float((e <= (q * s)).mean())
        out[f"sigma_abs_err_corr_{name}"] = 0.0 if not np.isfinite(corr) else corr
    out["nll_macro"] = float(np.mean([out[f"nll_{n}"] for n in names]))
    out["scale_1x_coverage_macro"] = float(np.mean([out[f"scale_1x_coverage_{n}"] for n in names]))
    out["scale_2x_coverage_macro"] = float(np.mean([out[f"scale_2x_coverage_{n}"] for n in names]))
    for level in NOMINAL_LEVELS:
        key = int(round(100 * level))
        out[f"coverage_{key}_macro"] = float(np.mean([out[f"coverage_{key}_{n}"] for n in names]))
    out["sigma_mean_macro"] = float(np.mean([out[f"sigma_mean_{n}"] for n in names]))
    out["sigma_abs_err_corr_macro"] = float(np.mean([out[f"sigma_abs_err_corr_{n}"] for n in names]))
    return out

def fit_temperatures(target: np.ndarray, mu: np.ndarray, sigma: np.ndarray, *, dist: str, dof: float, mode: str) -> np.ndarray:
    err_t = torch.as_tensor(mu - target, dtype=torch.float64)
    sig_t = torch.as_tensor(np.clip(sigma, 1e-9, None), dtype=torch.float64)
    log_t = torch.zeros(err_t.shape[1] if mode == "per_param" else 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], max_iter=64, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        ls = sig_t.log() + log_t
        loss = uncertainty_nll_terms(err_t, ls, dist, dof).mean()
        loss.backward()
        return loss

    opt.step(closure)
    out = log_t.detach().exp().cpu().numpy()
    return np.repeat(out, err_t.shape[1]) if out.size == 1 else out


def export_predictions(
    cfg: ESConfig, checkpoint: dict, pred_path: Path, *, split: str, max_batches: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device(cfg.device)
    train_loader, val_loader = make_dataloaders(
        device=device, batch_size=cfg.train_batch_size, num_workers=cfg.num_workers,
        eval_split=split, materialize=False, outtype=cfg.outtype, target_kind=cfg.target_kind,
        seed=cfg.seed, return_detector_ctx=True, train_noise_aug=cfg.train_noise_aug,
        train_aug_phase=cfg.train_aug_phase, train_aug_time=cfg.train_aug_time,
        train_rescale_amp=getattr(cfg, "train_rescale_amp", False),
    )
    trainer = load_predict_trainer(
        checkpoint, train_loader, val_loader, pred_path.parent, device=device,
    )
    idx, _ = param5_uncertainty_channels(phi_head=cfg.phi_head, include_phase=False)
    idx_t = torch.as_tensor(idx, device=device)
    ys, mus, sigs = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if max_batches > 0 and i >= max_batches:
                break
            xb, yb, _ = trainer._unpack_batch(batch)
            pred, _ = trainer._model_forward(xb, training=False, step=0)
            mean, log_std, _ = split_param5_uncertainty_prediction(
                pred, phi_head=cfg.phi_head, two_component=cfg.two_component,
                predict_uncertainty=True,
            )
            head = target_in_param_head_space(yb.float(), phi_head=cfg.phi_head)
            ys.append(head.index_select(-1, idx_t).cpu().numpy())
            mus.append(mean.index_select(-1, idx_t).cpu().numpy())
            log_scale = log_std.index_select(-1, idx_t).clamp(
                cfg.uncertainty_log_std_min, cfg.uncertainty_log_std_max
            )
            sigs.append(log_scale.exp().cpu().numpy())
    if not ys:
        raise ValueError(f"Empty {split} split")
    target, mu, sigma = np.concatenate(ys), np.concatenate(mus), np.concatenate(sigs)
    if not all(np.isfinite(a).all() for a in (target, mu, sigma)):
        raise FloatingPointError(f"Non-finite {split} predictions or targets")
    hdr = ",".join(sum(([f"target_{n}", f"mu_{n}", f"sigma_{n}"] for n in PARAMS), []))
    np.savetxt(pred_path, np.column_stack(sum(([target[:, i], mu[:, i], sigma[:, i]] for i in range(len(PARAMS))), [])), delimiter=",", header=hdr, comments="")
    return target, mu, sigma


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Post-hoc sigma temperature calibration for PE uncertainty runs.")
    ap.add_argument("--run_dir", action="append", required=True, help="Existing train_transformer_sgd.py run directory.")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max_batches", type=int, default=0)
    args = ap.parse_args(argv)
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for run_s in args.run_dir:
        run_dir = Path(run_s).resolve()
        checkpoint = torch.load(
            run_dir / "checkpoint" / "sgd_best.pt", map_location="cpu", weights_only=True
        )
        cfg = ESConfig(**checkpoint["config"])
        if not cfg.predict_uncertainty or "gt" in (cfg.align_mode, cfg.phase_align_mode):
            raise ValueError("Calibration requires an uncertainty head and label-free inference")
        if not checkpoint.get("preprocessing", {}).get("manifest_hash"):
            raise ValueError("Calibration requires a checkpoint with a recorded event partition")
        if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
            cfg.device = "cpu"
        dist, dof = cfg.nll_distribution, cfg.uncertainty_student_t_dof
        fit = export_predictions(
            cfg, checkpoint, outdir / f"{run_dir.name}_calibration_predictions.csv",
            split="calibration", max_batches=args.max_batches,
        )
        temps = {"before": np.ones(len(PARAMS))}
        for mode in ("global", "per_param"):
            temps[mode] = fit_temperatures(*fit, dist=dist, dof=dof, mode=mode)
        target, mu, sigma = export_predictions(
            cfg, checkpoint, outdir / f"{run_dir.name}_test_predictions.csv",
            split="test", max_batches=args.max_batches,
        )
        meta = {
            "seed": cfg.seed, "run_name": cfg.run_name, "dist": dist, "dof": dof,
            "manifest_hash": checkpoint["preprocessing"]["manifest_hash"],
            "fit_split": "calibration", "fit_count": len(fit[0]),
            "score_split": "test", "score_count": len(target),
        }
        run_rows = []
        for mode, temp in temps.items():
            row = {"run_dir": str(run_dir), "run_name": meta["run_name"], "seed": meta["seed"], "calibration_mode": mode}
            row.update({f"temp_{n}": float(temp[i]) for i, n in enumerate(PARAMS)})
            row.update(summarize_metrics(target, mu, sigma * temp.reshape(1, -1), dist=dist, dof=dof))
            rows.append(row)
            run_rows.append(row)
        (outdir / f"{run_dir.name}_calibration.json").write_text(json.dumps({"meta": meta, "rows": run_rows}, indent=2), encoding="utf-8")
    keys = [k for k in rows[0] if k not in {"run_dir", "run_name", "seed", "calibration_mode"}]
    agg = []
    for mode in ("before", "global", "per_param"):
        group = [r for r in rows if r["calibration_mode"] == mode]
        out = {"calibration_mode": mode, "num_runs": len(group)}
        for k in keys:
            vals = np.asarray([float(r[k]) for r in group], dtype=np.float64)
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std(ddof=0))
        agg.append(out)
    for name, payload in (("per_run_metrics.json", rows), ("config_summary.json", agg)):
        (outdir / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, payload in (("per_run_metrics.csv", rows), ("config_summary.csv", agg)):
        hdr = list(payload[0].keys())
        np.savetxt(outdir / name, np.array([[str(r.get(k, "")) for k in hdr] for r in payload], dtype=str), fmt="%s", delimiter=",", header=",".join(hdr), comments="")
    print(f"Calibration artifacts written to {outdir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
