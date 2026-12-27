from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.catalogue import inverse_feature_scaling_tensor, unscale_targets_tensor
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.losses import (
    param5_layout,
    synth_param5_from_decoded,
)
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.inference import load_predict_trainer, predict_waveform


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Label-quality diagnostics for param5 labels.")
    p.add_argument("--datadir", type=Path, default=Path("data"))
    p.add_argument("--split", choices=("train", "validation", "calibration", "test"), default="validation")
    p.add_argument("--n_max", type=int, default=2000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--use_psd_weighting", choices=("none", "psd", "invasd"), default="psd")
    p.add_argument("--target_kind", choices=("param5",), default="param5")
    p.add_argument("--num_plots", type=int, default=0)
    p.add_argument("--compare_pred_ckpt", type=Path, default=None)
    p.add_argument("--compare_pred_mode", choices=("theta_best", "theta_current"), default="theta_best")
    p.add_argument("--compare_baseline", choices=("zero", "random"), default="zero")
    p.add_argument("--n_examples_print", type=int, default=10)
    return p.parse_args(argv)


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": math.nan, "median": math.nan, "p90": math.nan}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def _within_between(rows: list[dict[str, Any]], key: str, cls: int | None = None) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if cls is not None and int(r["k_arr"]) != int(cls):
            continue
        v = float(r[key])
        if math.isfinite(v):
            groups[str(r["group_id"])].append(v)
    if key == "phi":
        from scipy.stats import circmean, circstd
        mean, std = circmean, circstd
    else:
        mean, std = np.mean, np.std
    within = [float(std(v)) for v in groups.values() if len(v) >= 2]
    means = [float(mean(v)) for v in groups.values()]
    bstd = float(std(means)) if means else math.nan
    wmed = float(np.median(np.asarray(within, dtype=np.float64))) if within else math.nan
    wob = float(wmed / max(bstd, 1e-12)) if math.isfinite(wmed) and math.isfinite(bstd) else math.nan
    return {"groups_total": int(len(groups)), "groups_multi": int(sum(1 for v in groups.values() if len(v) >= 2)), "within_std_median": wmed, "between_std": bstd, "within_over_between": wob}


def _weighted_resid_energy(resid: torch.Tensor, mode: str, inv: torch.Tensor) -> torch.Tensor:
    """Input and template are already whitened. Only use complex rFFT bins."""
    z = resid[..., 1:-1]
    if mode == "none":
        response = inv[..., 1:-1]
        z = torch.where(response > 0, z / response.clamp_min(1e-12), 0)
    return (z.real.double().square() + z.imag.double().square()).sum(-1)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    outdir = args.outdir or (Path("reports") / f"label_quality_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = (
        torch.load(args.compare_pred_ckpt, map_location="cpu", weights_only=True)
        if args.compare_pred_ckpt else None
    )
    cfg = ESConfig(**checkpoint["config"]) if checkpoint else ESConfig(seed=args.seed)
    train_loader, loader = make_dataloaders(
        device=torch.device("cpu"), batch_size=64, num_workers=0, datadir=args.datadir,
        seed=cfg.seed, target_kind=args.target_kind, return_k=True, return_detector_ctx=True,
        eval_split=args.split if args.split != "train" else "validation",
        train_noise_aug=cfg.train_noise_aug, train_aug_phase=cfg.train_aug_phase,
        train_aug_time=cfg.train_aug_time, train_rescale_amp=getattr(cfg, "train_rescale_amp", False),
    )
    if args.split == "train":
        ds = train_loader.dataset
        ds.noise = ds.ap = ds.at = ds.rescale_amp = False
        loader = DataLoader(ds, batch_size=64, shuffle=False)
    ds = loader.dataset
    freqs = torch.as_tensor(ds.get_freqs(), dtype=torch.float32)
    if not torch.equal(freqs, torch.fft.rfftfreq(1024, d=1 / 8192)):
        raise ValueError("Label diagnostics require native FFT bins")
    feature_scalers, scalers = ds.get_feature_scalers(), ds.get_target_scalers()
    mu = torch.as_tensor([m for m, _ in scalers], dtype=torch.float32)
    sigma = torch.as_tensor([s for _, s in scalers], dtype=torch.float32)
    ids_src = ds.event_ids
    rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    p5 = param5_layout("angle")
    trainer_pred = None
    if checkpoint is not None:
        trainer_pred = load_predict_trainer(
            checkpoint, train_loader, loader, outdir, mode=args.compare_pred_mode
        )
    cursor = 0
    with torch.no_grad():
        for xb, yb, kb, ctx in loader:
            if len(rows) >= int(args.n_max):
                break
            bs = int(yb.shape[0])
            if len(rows) + bs > int(args.n_max):
                keep = int(args.n_max) - len(rows)
                xb, yb, kb, bs = xb[:keep], yb[:keep], kb[:keep], keep
                ctx = {k: value[:keep] for k, value in ctx.items()}
            inv = ctx["invasd"]
            y_phys = unscale_targets_tensor(yb.float(), scalers, target_kind=args.target_kind)
            h_label = synth_param5_from_decoded(y_phys, freqs, invasd=inv)
            d_phys = inverse_feature_scaling_tensor(xb, feature_scalers)
            if d_phys.dim() == 3 and d_phys.shape[1] == 1:
                d_phys = d_phys.squeeze(1)
            if not torch.is_complex(d_phys):
                d_phys = torch.complex(d_phys, torch.zeros_like(d_phys))
            e_zero = _weighted_resid_energy(d_phys, args.use_psd_weighting, inv)
            if str(args.compare_baseline).lower() == "random":
                g = torch.Generator(device="cpu")
                g.manual_seed(int(args.seed) + int(cursor))
                rr = torch.randn(d_phys.shape, dtype=torch.float32, generator=g)
                ri = torch.randn(d_phys.shape, dtype=torch.float32, generator=g)
                h_base = torch.complex(rr, ri).to(d_phys.dtype)
                s = torch.clamp(
                    d_phys.abs().mean(dim=-1, keepdim=True) / torch.clamp(h_base.abs().mean(dim=-1, keepdim=True), min=1e-8),
                    min=0.0,
                    max=10.0,
                )
                e_base = _weighted_resid_energy(d_phys - h_base * s, args.use_psd_weighting, inv)
            else:
                e_base = e_zero
            e_label = _weighted_resid_energy(d_phys - h_label, args.use_psd_weighting, inv)
            if not bool(torch.isfinite(e_base).all().item() and torch.isfinite(e_zero).all().item() and torch.isfinite(e_label).all().item()):
                raise RuntimeError("non-finite label residual energies encountered")
            y_un = (yb.float() * sigma.unsqueeze(0) + mu.unsqueeze(0)).cpu().numpy()
            ratio = (e_label / torch.clamp(e_base, min=1e-12)).cpu().numpy()
            pred_ratio = None
            if trainer_pred is not None:
                h_pred, y1 = predict_waveform(trainer_pred, xb, ctx)
                e_pred = _weighted_resid_energy(d_phys - h_pred, args.use_psd_weighting, inv)
                if not bool(torch.isfinite(e_pred).all().item()):
                    raise RuntimeError("non-finite prediction residual energies encountered")
                pred_ratio = (e_pred / torch.clamp(e_base, min=1e-12)).cpu().numpy()
            for j in range(bs):
                rows.append({"i_arr": str(ids_src[cursor + j]), "group_id": str(ds.group_ids[cursor + j]), "k_arr": int(kb[j].item()), "E_zero": float(e_zero[j].item()), "E_label": float(e_label[j].item()), "ratio": float(ratio[j]), "log_amp": float(y_un[j, 0]), "phi": float(y_un[j, 1]), "log_f0": float(y_un[j, 2]), "log_gamma": float(y_un[j, 3]), "t0": float(y_un[j, 4])})
                if pred_ratio is not None:
                    pred_rows.append(
                        {
                            "i_arr": str(ids_src[cursor + j]),
                            "k_arr": int(kb[j].item()),
                            "ratio_label": float(ratio[j]),
                            "ratio_pred": float(pred_ratio[j]),
                            "label_amp": float(y_phys[j, p5["log_amp"]].item()),
                            "label_f0": float(y_phys[j, p5["log_f0"]].item()),
                            "label_gamma": float(y_phys[j, p5["log_gamma"]].item()),
                            "label_t0": float(y_phys[j, p5["t0"]].item()),
                            "pred_amp": float(y1[j, p5["log_amp"]].item()),
                            "pred_f0": float(y1[j, p5["log_f0"]].item()),
                            "pred_gamma": float(y1[j, p5["log_gamma"]].item()),
                            "pred_t0": float(y1[j, p5["t0"]].item()),
                        }
                    )
            cursor += bs
    if not rows:
        raise RuntimeError("no rows evaluated")
    with (outdir / "label_fit_ratios.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["i_arr", "group_id", "k_arr", "E_zero", "E_label", "ratio", "log_amp", "phi", "log_f0", "log_gamma", "t0"])
        w.writeheader()
        w.writerows(rows)
    ratio_all = [float(r["ratio"]) for r in rows]
    by_class = {f"k{k}": [float(r["ratio"]) for r in rows if int(r["k_arr"]) == k] for k in (0, 1, 2, 3)}
    summary = {
        "config": {"manifest_hash": ds.manifest_hash, "split": args.split, "n_max": int(args.n_max), "seed": int(args.seed), "weighting": str(args.use_psd_weighting), "target_kind": str(args.target_kind)},
        "overall_ratio": {**_stats(ratio_all), "count_ratio_gt_1": int(sum(v > 1.0 for v in ratio_all)), "count_ratio_ge_0p95": int(sum(v >= 0.95 for v in ratio_all))},
        "per_class_ratio": {k: {**_stats(v), "count_ratio_gt_1": int(sum(x > 1.0 for x in v)), "count_ratio_ge_0p95": int(sum(x >= 0.95 for x in v))} for k, v in by_class.items()},
        "within_between": {"overall": {p: _within_between(rows, p, None) for p in ("log_amp", "phi", "log_f0", "log_gamma", "t0")}, **{f"k{k}": {p: _within_between(rows, p, k) for p in ("log_amp", "phi", "log_f0", "log_gamma", "t0")} for k in (0, 1, 2, 3)}},
    }
    if pred_rows:
        ratio_pred_all = [float(r["ratio_pred"]) for r in pred_rows]
        by_class_pred = {f"k{k}": [float(r["ratio_pred"]) for r in pred_rows if int(r["k_arr"]) == k] for k in (0, 1, 2, 3)}
        rmse = {}
        for key in ("amp", "f0", "gamma", "t0"):
            d = np.asarray([float(r[f"pred_{key}"]) - float(r[f"label_{key}"]) for r in pred_rows], dtype=np.float64)
            rmse[f"rmse_{key}"] = float(np.sqrt(np.mean(np.square(d)))) if d.size else math.nan
        summary["compare_pred"] = {
            "ckpt_path": str(args.compare_pred_ckpt),
            "compare_pred_mode": str(args.compare_pred_mode),
            "compare_baseline": str(args.compare_baseline),
            "strict_loaded": True,
            "overall_ratio_pred": {**_stats(ratio_pred_all), "count_ratio_lt_1": int(sum(v < 1.0 for v in ratio_pred_all))},
            "per_class_ratio_pred": {k: {**_stats(v), "count_ratio_lt_1": int(sum(x < 1.0 for x in v))} for k, v in by_class_pred.items()},
            "label_vs_pred_rmse": rmse,
        }
        with (outdir / "label_vs_pred_rows.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            w.writeheader()
            w.writerows(pred_rows)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if int(args.num_plots) > 0:
        try:
            import matplotlib.pyplot as plt
            arr = np.asarray(ratio_all, dtype=np.float64)
            for name, vals in {"all": arr, **{k: np.asarray(v, dtype=np.float64) for k, v in by_class.items()}}.items():
                vv = vals[np.isfinite(vals)]
                if vv.size == 0:
                    continue
                x = np.sort(vv); y = np.arange(1, x.size + 1) / x.size
                plt.figure(figsize=(4, 3)); plt.plot(x, y); plt.xlabel("E_label/E_zero"); plt.ylabel("CDF"); plt.title(name); plt.tight_layout(); plt.savefig(outdir / f"ratio_cdf_{name}.png", dpi=120); plt.close()
        except Exception:
            pass
    print(f"[label-quality] rows={len(rows)} split={args.split} weighting={args.use_psd_weighting}")
    print(f"[label-quality] overall median={summary['overall_ratio']['median']:.6g} p90={summary['overall_ratio']['p90']:.6g} gt1={summary['overall_ratio']['count_ratio_gt_1']}")
    for k in ("k0", "k1", "k2", "k3"):
        s = summary["per_class_ratio"][k]
        print(f"[label-quality] {k} median={s['median']:.6g} p90={s['p90']:.6g} gt1={s['count_ratio_gt_1']} n={s['n']}")
    if pred_rows and "compare_pred" in summary:
        cp = summary["compare_pred"]
        print(
            f"[label-quality] pred overall median={cp['overall_ratio_pred']['median']:.6g} "
            f"p90={cp['overall_ratio_pred']['p90']:.6g} lt1={cp['overall_ratio_pred']['count_ratio_lt_1']}"
        )
        ordered = sorted(pred_rows, key=lambda r: float(r["ratio_label"]), reverse=True)[: max(0, int(args.n_examples_print))]
        for r in ordered:
            print(
                "[label-quality] ex "
                f"id={r['i_arr']} k={r['k_arr']} "
                f"ratio_label={r['ratio_label']:.4g} ratio_pred={r['ratio_pred']:.4g} "
                f"f0(label/pred)=({r['label_f0']:.3g}/{r['pred_f0']:.3g}) "
                f"gamma=({r['label_gamma']:.3g}/{r['pred_gamma']:.3g}) "
                f"t0=({r['label_t0']:.3g}/{r['pred_t0']:.3g}) "
                f"amp=({r['label_amp']:.3g}/{r['pred_amp']:.3g})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
