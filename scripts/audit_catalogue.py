from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn import catalogue
from antiglitch.cvnn.catalogue import (
    GlitchDataset,
    amp_rescale,
    get_data,
    noise,
    seed_worker_rng,
    time_shift,
)
from antiglitch.physics.antiglitch_fd import torch_fglitch_from_sample
from antiglitch.utils import extract_glitch, to_fd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency
    plt = None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Audit GlitchDataset data generation path")
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--cache_prefix", default="antiglitch_cvnn_dataset_clean")
    ap.add_argument("--outtype", choices=("complex", "polar", "time"), default="complex")
    ap.add_argument("--target_kind", choices=("param5", "full"), default="param5")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--tr_size", type=int, default=70000)
    ap.add_argument("--te_size", type=int, default=30000)
    ap.add_argument("--eval_split", choices=("validation", "calibration", "test"), default="validation")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--num_plots", type=int, default=6)
    ap.add_argument("--outdir", default="reports/data_audit")
    ap.add_argument("--tiny", action="store_true")
    return ap.parse_args(argv)


def _wrap_phase(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _n_subset(n: int, total: int) -> int:
    return max(1, min(int(n), int(total)))


def _sample_idx(rng: np.random.Generator, n: int, total: int) -> np.ndarray:
    n_eff = _n_subset(n, total)
    return rng.choice(total, size=n_eff, replace=False)


def _target_names(kind: str) -> list[str]:
    if kind == "param5":
        return ["log_amp", "phi", "log_f0", "log_gamma", "t0"]
    return ["log_amp", "phi", "t0", "f0", "log_gamma", "log_snr", "log_residual"]


def _class_map() -> dict[int, str]:
    inv = {v: k for k, v in catalogue.label_map.items()}
    return {k: inv.get(slug, slug) for k, slug in enumerate(sorted(catalogue.label_map.values()))}


def _scalar(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _verdict(level: str, message: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": level, "message": message, "evidence": evidence}


def _stats_1d(x: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "p01": float(np.quantile(x, 0.01)),
        "p50": float(np.quantile(x, 0.50)),
        "p99": float(np.quantile(x, 0.99)),
    }


def _time_shift_check(freqs: np.ndarray, x0: np.ndarray, dt: float = 0.003) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    x_shift, used_dt = time_shift(x0[None, :], rng=rng, dt=np.asarray([dt], dtype=np.float64))
    used_dt = float(used_dt[0])
    phase_delta = np.angle(x_shift[0] * np.conjugate(x0))
    expected = -2.0 * np.pi * freqs * used_dt
    err = _wrap_phase(phase_delta - expected)[1:]
    y = np.unwrap(phase_delta[1:])
    slope = float(np.polyfit(freqs[1:], y, 1)[0])
    energy_ratio = float(
        np.sum(np.abs(x_shift[0]) ** 2) / np.maximum(np.sum(np.abs(x0) ** 2), 1e-12)
    )
    return {
        "dt": used_dt,
        "phase_mae_rad": float(np.mean(np.abs(err))),
        "phase_rmse_rad": float(np.sqrt(np.mean(err**2))),
        "slope_est": slope,
        "slope_expected": float(-2.0 * np.pi * used_dt),
        "energy_ratio": energy_ratio,
    }


def _global_phase_check(ds: GlitchDataset, idx: int) -> dict[str, float]:
    x, y = ds.X_raw[idx], ds.Y_raw[idx]
    x_rot, y_rot = catalogue.augsample(
        x, y, np.random.default_rng(24), ds.k_raw[idx], ds.dist_amp,
        ifo=ds.i_raw[idx], noise_ok=False, time_ok=False, phase_ok=True,
    )
    phi = np.arctan2(y_rot[1], y_rot[0]) - np.arctan2(y[1], y[0])
    shift = _wrap_phase(np.angle(x_rot * np.conjugate(x)) - phi)
    return {
        "label_phase_shift": float(phi),
        "phase_mae_rad": float(np.mean(np.abs(shift[np.abs(x) > 1e-8]))),
        "relative_mag_diff": float(np.linalg.norm(np.abs(x_rot) - np.abs(x)) / max(np.linalg.norm(x), 1e-12)),
    }


def _roundtrip(ds: GlitchDataset, indices: np.ndarray) -> dict[str, float]:
    """Compare the loader, inverse transforms and physical template to raw files."""
    samples = [ds[int(i)] for i in indices]
    y = torch.stack([row[1] for row in samples])
    physical = catalogue.unscale_targets_tensor(y, ds.get_target_scalers(), ds.target_kind)
    raw = ds.Y_raw[indices]
    phi = np.arctan2(raw[:, 1], raw[:, 0])
    errors = {"phase_rad": float(np.max(np.abs(_wrap_phase(physical[:, 1].numpy() - phi))))}
    if ds.out != "complex" or catalogue.USE_LOG_FREQ_GRID:
        return errors
    x = torch.stack([row[0] for row in samples])
    observed = catalogue.inverse_feature_scaling_tensor(x, ds.get_feature_scalers()).numpy()
    inv = torch.stack([row[-1]["invasd"] for row in samples])
    expected, filters = [], []
    for ifo, key, num in ds.test_ids[indices].tolist():
        with np.load(ds.glitches[ifo][key][num]["npz_path"]) as npz:
            asd, crop, _ = extract_glitch(npz)
        expected.append(to_fd(crop))
        filters.append(asd)

    def relative(a, b):
        denom = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        return float(np.max(np.linalg.norm(a - b, axis=1) / denom))

    errors["strain"] = relative(observed, np.asarray(expected))
    errors["invasd"] = relative(inv.numpy(), np.asarray(filters))
    if ds.target_kind == "param5":
        f = ds.get_freqs()
        template = torch_fglitch_from_sample(*physical.T, freqs=torch.as_tensor(f), invasd=inv)
        a, b, t, f0, gamma = raw[:, :5].astype(np.float64).T[:, :, None]
        analytic = (a + 1j*b) * np.exp(-0.5*gamma*np.log(f[1:] / f0)**2 - 2j*np.pi*f[1:]*t)
        errors["whitened_template"] = relative(template.numpy()[:, 1:], analytic * np.asarray(filters)[:, 1:])
    return errors


def _envelope_check(freqs: np.ndarray, y_raw0: np.ndarray) -> dict[str, float]:
    amp_r, amp_i, t0, f0, gamma = [float(v) for v in y_raw0[:5]]
    A = float(np.hypot(amp_r, amp_i))
    phi = float(np.arctan2(amp_i, amp_r))
    h = torch_fglitch_from_sample(
        A=torch.tensor([A], dtype=torch.float32),
        phi=torch.tensor([phi], dtype=torch.float32),
        f0=torch.tensor([max(f0, 1e-6)], dtype=torch.float32),
        gamma=torch.tensor([max(gamma, 1e-6)], dtype=torch.float32),
        t0=torch.tensor([t0], dtype=torch.float32),
        freqs=torch.as_tensor(freqs, dtype=torch.float32),
    )[0]
    env = torch.abs(h).cpu().numpy()
    x2 = (np.log(np.clip(freqs[1:], 1e-6, None)) - np.log(max(f0, 1e-6))) ** 2
    # The template intentionally clips its exponent at −50. Fit only its quadratic part.
    active = -0.5 * gamma * x2 > -49.0
    x2 = x2[active]
    y = np.log(env[1:][active].astype(np.float64))
    coef = np.polyfit(x2, y, deg=1)
    y_hat = np.polyval(coef, x2)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    return {
        "f0_hz": f0,
        "gamma": gamma,
        "quad_slope_fit": float(coef[0]),
        "quad_slope_expected": float(-0.5 * gamma),
        "quad_slope_abs_err": float(abs(coef[0] + 0.5 * gamma)),
        "quad_fit_r2": float(1.0 - ss_res / ss_tot),
    }


def _augmentation_label_checks(ds: GlitchDataset, idx: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(777)
    x0 = ds.X_raw[idx : idx + 1]
    y0 = ds.Y_raw[idx : idx + 1].copy()
    k0 = int(ds.k_raw[idx])

    xa, ya = amp_rescale(x0, y0.copy(), rng, k0, ds.dist_amp)
    amp0 = np.hypot(y0[0, 0], y0[0, 1])
    amp1 = np.hypot(ya[0, 0], ya[0, 1])
    scale = float(amp1 / max(amp0, 1e-12))
    ratio = np.abs(xa[0]) / np.maximum(np.abs(x0[0]), 1e-12)
    amp_rescale_metrics = {
        "scale_factor": scale,
        "ratio_mean": float(np.mean(ratio)),
        "ratio_std": float(np.std(ratio)),
        "log_amp_delta": float(np.log1p(amp1) - np.log1p(amp0)),
    }

    xn, snr_db = noise(xa, rng, p_sig_ref=np.mean(np.abs(xa) ** 2, axis=-1, keepdims=True))
    p_sig = np.mean(np.abs(xa) ** 2, axis=-1)
    p_noise = np.mean(np.abs(xn - xa) ** 2, axis=-1)
    emp_snr = 10.0 * np.log10(np.maximum(p_sig, 1e-12) / np.maximum(p_noise, 1e-12))
    noise_metrics = {
        "snr_label_db": float(snr_db[0]),
        "snr_empirical_db": float(emp_snr[0]),
        "snr_abs_err_db": float(abs(emp_snr[0] - snr_db[0])),
    }

    xt, dt = time_shift(xa, rng, dt=np.asarray([0.0025], dtype=np.float64))
    time_metrics = _time_shift_check(ds.get_freqs(), xa[0], dt=float(dt[0]))
    return {
        "amp_rescale": amp_rescale_metrics,
        "noise": noise_metrics,
        "time_shift": time_metrics,
    }


def _reproducibility_check(args: argparse.Namespace, ifos, glitches, dists, dist_amp) -> dict[str, Any]:
    device = torch.device("cpu")

    def collect(num_workers: int) -> list[tuple[np.ndarray, np.ndarray]]:
        ds = GlitchDataset(
            args.datadir,
            ifos,
            glitches,
            dists,
            dist_amp,
            tr_size=args.tr_size,
            te_size=args.te_size,
            device=device,
            noise=True,
            aug_phase=True,
            aug_time=True,
            split="train",
            cache_prefix=args.cache_prefix,
            outtype=args.outtype,
            target_kind=args.target_kind,
            seed=args.seed,
            materialize=False,
            return_k=False,
        )
        loader = DataLoader(
            ds,
            batch_size=min(8, len(ds)),
            shuffle=True,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=False,
            worker_init_fn=seed_worker_rng,
            generator=torch.Generator().manual_seed(args.seed),
        )
        out: list[tuple[np.ndarray, np.ndarray]] = []
        it = iter(loader)
        for _ in range(min(2, len(loader))):
            xb, yb = next(it)
            out.append((xb.detach().cpu().numpy(), yb.detach().cpu().numpy()))
        return out

    run0_a = collect(0)
    run0_b = collect(0)
    run2_a = collect(2)
    run2_b = collect(2)

    same0 = all(np.allclose(a[0], b[0]) and np.allclose(a[1], b[1], equal_nan=True) for a, b in zip(run0_a, run0_b))
    same2 = all(np.allclose(a[0], b[0]) and np.allclose(a[1], b[1], equal_nan=True) for a, b in zip(run2_a, run2_b))
    cross = all(np.allclose(a[0], b[0]) and np.allclose(a[1], b[1], equal_nan=True) for a, b in zip(run0_a, run2_a))
    return {
        "same_seed_num_workers_0": bool(same0),
        "same_seed_num_workers_2": bool(same2),
        "same_seed_cross_workers_0_vs_2": bool(cross),
    }


def _psd_safety_check(datadir: Path, ids: np.ndarray, n: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 9)
    idx = _sample_idx(rng, n, len(ids))
    nonfinite_psd = 0
    nonpos_psd = 0
    nonfinite_inv_naive = 0
    nonfinite_extract = 0
    min_psd = math.inf
    for j in idx:
        rec = ids[int(j)]
        p = datadir / f"{rec['ifo']}-{rec['key']}-{int(rec['num']):04d}.npz"
        with np.load(p, mmap_mode="r") as npz:
            # DC and the first nine bins are explicitly nulled by inverse_asd.
            psd = np.asarray(npz["psd"])[10:4097]
            nonfinite_psd += int(np.size(psd) - np.count_nonzero(np.isfinite(psd)))
            nonpos_psd += int(np.count_nonzero(psd <= 0.0))
            min_psd = float(min(min_psd, float(np.nanmin(psd))))
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_naive = (4096.0 * psd) ** -0.5
            nonfinite_inv_naive += int(np.size(inv_naive) - np.count_nonzero(np.isfinite(inv_naive)))
            inv_ds, whts, _ = extract_glitch(npz)
            nonfinite_extract += int(
                np.size(inv_ds) - np.count_nonzero(np.isfinite(inv_ds))
                + np.size(whts) - np.count_nonzero(np.isfinite(whts))
            )
    return {
        "samples_checked": int(len(idx)),
        "nonfinite_psd_values": int(nonfinite_psd),
        "nonpositive_psd_values": int(nonpos_psd),
        "nonfinite_inv_naive_values": int(nonfinite_inv_naive),
        "nonfinite_extract_values": int(nonfinite_extract),
        "min_psd": float(min_psd),
    }


def _per_class_diagnostics(
    datadir: Path,
    train: GlitchDataset,
    subset_idx: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    class_names = _class_map()
    out: dict[str, Any] = {}
    for k in sorted(np.unique(train.k_raw).tolist()):
        key = f"k{k}"
        full_idx = np.where(train.k_raw == k)[0]
        sub_pos = np.where(train.k_raw[subset_idx] == k)[0]
        sub_idx = subset_idx[sub_pos]
        if len(sub_idx) == 0:
            out[key] = {
                "class_name": class_names.get(int(k), "unknown"),
                "n_train_full": int(len(full_idx)),
                "n_train_subset": 0,
                "x_energy_mean": None,
                "x_energy_std": None,
                "psd_clip_fraction_mean": None,
                "snr_label_abs_err_db_mean": None,
            }
            continue

        xk = train.X_raw[sub_idx]
        energy = np.mean(np.abs(xk) ** 2, axis=-1)

        rng = np.random.default_rng(seed + 1000 + int(k))
        snr_err: list[float] = []
        psd_clip_frac: list[float] = []
        for j in sub_idx[:64]:
            x0 = train.X_raw[int(j) : int(j) + 1]
            p_sig = np.mean(np.abs(x0) ** 2, axis=-1, keepdims=True)
            xn, snr_db = noise(x0, rng, p_sig_ref=p_sig)
            p_noise = np.mean(np.abs(xn - x0) ** 2, axis=-1)
            emp_snr = 10.0 * np.log10(
                np.maximum(p_sig.reshape(-1), 1e-12) / np.maximum(p_noise.reshape(-1), 1e-12)
            )
            snr_err.append(float(abs(emp_snr[0] - snr_db[0])))

            rec = train.train_ids[int(j)]
            path = datadir / f"{rec['ifo']}-{rec['key']}-{int(rec['num']):04d}.npz"
            with np.load(path, mmap_mode="r") as npz:
                psd = np.asarray(npz["psd"])
            psd_clip_frac.append(float(np.mean(psd <= 1e-12)))

        out[key] = {
            "class_name": class_names.get(int(k), "unknown"),
            "n_train_full": int(len(full_idx)),
            "n_train_subset": int(len(sub_idx)),
            "x_energy_mean": float(np.mean(energy)),
            "x_energy_std": float(np.std(energy)),
            "psd_clip_fraction_mean": float(np.mean(psd_clip_frac)) if psd_clip_frac else None,
            "snr_label_abs_err_db_mean": float(np.mean(snr_err)) if snr_err else None,
        }
    return out


def _save_plots(
    outdir: Path,
    freqs: np.ndarray,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    k_counts_train: dict[str, int],
    k_counts_test: dict[str, int],
    target_names: list[str],
    num_plots: int,
    eval_split: str,
) -> list[str]:
    if plt is None or num_plots <= 0:
        return []
    paths: list[str] = []

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.8))
    ax.loglog(freqs[1:], np.mean(np.abs(x_tr), axis=0)[1:] + 1e-12, label="train")
    ax.loglog(freqs[1:], np.mean(np.abs(x_te), axis=0)[1:] + 1e-12, label=eval_split)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("mean |X(f)|")
    ax.legend()
    p0 = outdir / f"mean_abs_spectrum_train_vs_{eval_split}.png"
    fig.tight_layout()
    fig.savefig(p0, dpi=130)
    plt.close(fig)
    paths.append(str(p0))

    fig, axs = plt.subplots(min(3, y_tr.shape[-1]), 1, figsize=(8, 7), sharex=False)
    axs = np.atleast_1d(axs)
    for k, ax in enumerate(axs):
        ax.hist(y_tr[:, k], bins=40, alpha=0.5, label="train")
        ax.hist(y_te[:, k], bins=40, alpha=0.5, label=eval_split)
        ax.set_title(target_names[k])
        ax.legend()
    p1 = outdir / f"target_histograms_train_vs_{eval_split}.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    paths.append(str(p1))

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.6))
    labels = sorted(set(k_counts_train) | set(k_counts_test))
    x = np.arange(len(labels))
    tr = [k_counts_train.get(k, 0) for k in labels]
    te = [k_counts_test.get(k, 0) for k in labels]
    ax.bar(x - 0.2, tr, width=0.4, label="train")
    ax.bar(x + 0.2, te, width=0.4, label=eval_split)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("count")
    ax.legend()
    p2 = outdir / f"class_counts_train_vs_{eval_split}.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    paths.append(str(p2))

    return paths[: max(0, int(num_plots))]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.tiny:
        args.n_train = min(args.n_train, 64)
        args.n_test = min(args.n_test, 64)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    datadir = Path(args.datadir)
    device = torch.device("cpu")
    rng = np.random.default_rng(args.seed)

    dists, glitches, ifos, _, dist_amp = get_data(str(datadir))
    train = GlitchDataset(
        str(datadir), ifos, glitches, dists, dist_amp, args.tr_size, args.te_size, device,
        noise=True, aug_phase=True, aug_time=True, split="train", outtype=args.outtype,
        target_kind=args.target_kind, cache_prefix=args.cache_prefix, seed=args.seed, materialize=False, return_k=True,
    )
    test = GlitchDataset(
        str(datadir), ifos, glitches, dists, dist_amp, args.tr_size, args.te_size, device,
        noise=False, aug_phase=False, aug_time=False, split=args.eval_split, outtype=args.outtype,
        return_detector_ctx=True,
        target_kind=args.target_kind, cache_prefix=args.cache_prefix, seed=args.seed, materialize=False, return_k=True,
    )

    it = _sample_idx(rng, args.n_train, len(train.X_raw))
    iv = _sample_idx(rng, args.n_test, len(test.X_raw))
    x_tr, y_tr = train.X_raw[it], train.Y_raw[it]
    x_te, y_te = test.X_raw[iv], test.Y_raw[iv]
    y_proc_tr = train._preprocess_targets(y_tr.copy())
    y_proc_te = test._preprocess_targets(y_te.copy())
    freqs = train.get_freqs()

    ids_overlap = len(set(train.train_ids.tolist()) & set(test.test_ids.tolist()))
    event_overlap = len(set(train.event_ids) & set(test.event_ids))
    group_overlap = len(set(train.group_ids) & set(test.group_ids))
    tr_hash = int(catalogue._hash_ids(train.train_ids))
    te_hash = int(catalogue._hash_ids(test.test_ids))
    tr_cache, te_cache = train.tc, test.sc
    with np.load(tr_cache, allow_pickle=True) as t:
        tr_meta = {k: _scalar(t[k].item()) for k in ("ids_hash", "cache_version", "grid", "manifest_hash") if k in t.files}
        tr_scaler_cfg = t["scalers"].item().get("_cfg") if "scalers" in t.files else None
    with np.load(te_cache, allow_pickle=True) as t:
        te_meta = {k: _scalar(t[k].item()) for k in ("ids_hash", "cache_version", "grid", "manifest_hash") if k in t.files}

    mag_tr = np.abs(train.X_raw)
    mag_te = np.abs(test.X_raw)
    median_train, median_eval = np.median(mag_tr, axis=0), np.median(mag_te, axis=0)
    drift_median = np.linalg.norm(median_train - median_eval) / max(np.linalg.norm(median_eval), 1e-12)
    mean_mag_tr = np.mean(mag_tr, axis=0)
    mean_mag_te = np.mean(mag_te, axis=0)
    std_mag_tr = np.std(mag_tr, axis=0)
    std_mag_te = np.std(mag_te, axis=0)
    drift_spec_mean = float(np.linalg.norm(mean_mag_tr - mean_mag_te) / np.maximum(np.linalg.norm(mean_mag_te), 1e-12))
    drift_spec_std = float(np.linalg.norm(std_mag_tr - std_mag_te) / np.maximum(np.linalg.norm(std_mag_te), 1e-12))

    target_names = _target_names(args.target_kind)
    target_stats = {}
    for k, name in enumerate(target_names):
        d = y_proc_tr[:, k] - y_proc_te[:, k].mean()
        pooled = float(np.sqrt(np.var(y_proc_tr[:, k]) + np.var(y_proc_te[:, k]) + 1e-12))
        target_stats[name] = {
            "train": _stats_1d(y_proc_tr[:, k]),
            args.eval_split: _stats_1d(y_proc_te[:, k]),
            "mean_delta_over_pooled_std": float((y_proc_tr[:, k].mean() - y_proc_te[:, k].mean()) / pooled),
            "std_ratio_train_over_test": float(np.std(y_proc_tr[:, k]) / np.maximum(np.std(y_proc_te[:, k]), 1e-12)),
            "mean_centered_l2": float(np.sqrt(np.mean(d**2))),
        }

    class_names = _class_map()
    k_counts_train = {f"{k}:{class_names.get(k, 'unknown')}": int(np.sum(train.k_raw == k)) for k in sorted(np.unique(train.k_raw))}
    k_counts_test = {f"{k}:{class_names.get(k, 'unknown')}": int(np.sum(test.k_raw == k)) for k in sorted(np.unique(test.k_raw))}

    checks: dict[str, dict[str, Any]] = {}
    checks["split_leakage"] = _verdict(
        "PASS" if ids_overlap == event_overlap == group_overlap == 0 and tr_hash != te_hash else "FAIL",
        f"Train and {args.eval_split} share no source IDs, strain or overlap groups",
        {"overlap_count": ids_overlap, "event_overlap": event_overlap, "group_overlap": group_overlap,
         "train_ids_hash": tr_hash, "eval_ids_hash": te_hash},
    )
    checks["cache_metadata"] = _verdict(
        (
            "PASS"
            if tr_meta.get("grid") == te_meta.get("grid")
            and tr_meta.get("cache_version") == te_meta.get("cache_version")
            and tr_meta.get("manifest_hash") == te_meta.get("manifest_hash") == train.manifest_hash
            and tr_meta.get("ids_hash") == tr_hash and te_meta.get("ids_hash") == te_hash
            and tr_scaler_cfg == train._scaler_config()
            else "FAIL"
        ),
        "cache metadata consistency",
        {
            "train": tr_meta,
            args.eval_split: te_meta,
            "train_scaler_cfg": tr_scaler_cfg,
            "expected_train_scaler_cfg": train._scaler_config(),
        },
    )
    checks["finite_arrays"] = _verdict(
        "PASS" if all(np.isfinite(v).all() for v in (x_tr, y_tr, x_te, y_te)) else "FAIL",
        "subset array finiteness",
        {
            "train_x_finite": bool(np.isfinite(x_tr.real).all() and np.isfinite(x_tr.imag).all()),
            "test_x_finite": bool(np.isfinite(x_te.real).all() and np.isfinite(x_te.imag).all()),
            "train_y_finite": bool(np.isfinite(y_tr).all()),
            "test_y_finite": bool(np.isfinite(y_te).all()),
        },
    )
    tchk = _time_shift_check(freqs, x_tr[0], dt=0.003)
    checks["augmentation_time_shift"] = _verdict(
        "PASS" if tchk["phase_mae_rad"] < 2e-3 and abs(tchk["energy_ratio"] - 1.0) < 2e-3 else "WARN",
        "time shift phase ramp and energy conservation",
        tchk,
    )
    pchk = _global_phase_check(train, int(it[0]))
    checks["augmentation_global_phase"] = _verdict(
        "PASS" if pchk["phase_mae_rad"] < 2e-3 and pchk["relative_mag_diff"] < 1e-6 else "WARN",
        "global phase rotation preserves |X| and adds constant phase",
        pchk,
    )
    achk = _augmentation_label_checks(train, idx=int(it[0]))
    checks["augmentation_label_consistency"] = _verdict(
        "PASS" if achk["noise"]["snr_abs_err_db"] < 2.0 and achk["amp_rescale"]["ratio_std"] < 1e-3 else "WARN",
        "amp/noise/time augmentation label consistency",
        achk,
    )
    echk = _envelope_check(freqs, y_tr[0])
    checks["lognormal_envelope"] = _verdict(
        "PASS" if echk["quad_fit_r2"] > 0.995 and echk["quad_slope_abs_err"] < 0.1 else "WARN",
        "analytic envelope remains quadratic in log-frequency",
        echk,
    )
    rchk = _reproducibility_check(args, ifos, glitches, dists, dist_amp)
    checks["seed_reproducibility"] = _verdict(
        "PASS" if rchk["same_seed_num_workers_0"] and rchk["same_seed_num_workers_2"] else "WARN",
        "same-seed reproducibility with worker_init_fn",
        rchk,
    )
    pschk = _psd_safety_check(datadir, train.train_ids, n=min(256, len(train.train_ids)), seed=args.seed)
    if pschk["nonfinite_psd_values"] > 0 or pschk["nonfinite_extract_values"] > 0:
        psd_level = "FAIL"
    elif pschk["nonfinite_inv_naive_values"] > 0 or pschk["nonpositive_psd_values"] > 0:
        psd_level = "WARN"
    else:
        psd_level = "PASS"
    checks["psd_numeric_safety"] = _verdict(
        psd_level,
        "PSD and whitening numeric finiteness",
        pschk,
    )

    tr_scalers = np.asarray(train.get_target_scalers(), dtype=np.float64)
    te_scalers = np.asarray(test.get_target_scalers(), dtype=np.float64)
    scaler_delta = float(np.max(np.abs(tr_scalers - te_scalers)))
    checks["scaler_consistency"] = _verdict(
        "PASS" if scaler_delta < 1e-8 and np.array_equal(tr_scalers[1], [0, 1]) else "FAIL",
        "Shared train and evaluation scalers with identity phase",
        {"max_abs_delta": scaler_delta, "train_scalers": train.get_target_scalers()},
    )
    errors = _roundtrip(test, iv)
    checks["physical_roundtrip"] = _verdict(
        "FAIL" if not all(v < 1e-4 for v in errors.values()) else "PASS" if "strain" in errors else "WARN",
        "Maximum absolute phase error and relative native FFT errors where available",
        errors,
    )

    checks["distribution_drift"] = _verdict(
        "PASS" if drift_spec_mean < 0.5 and drift_spec_std < 0.5 else "WARN",
        "train/evaluation spectral drift over all events",
        {"spectral_mean_rel_l2": drift_spec_mean, "spectral_std_rel_l2": drift_spec_std,
         "spectral_median_rel_l2": float(drift_median)},
    )

    per_class = _per_class_diagnostics(
        datadir=datadir,
        train=train,
        subset_idx=it,
        seed=args.seed,
    )

    plots = _save_plots(
        outdir, freqs, x_tr, x_te, y_proc_tr, y_proc_te, k_counts_train, k_counts_test, target_names,
        args.num_plots, args.eval_split,
    )
    summary = {
        "args": vars(args),
        "dataset_sizes": {"train_len": int(len(train)), f"{args.eval_split}_len": int(len(test))},
        "cache_paths": {"train": str(tr_cache), args.eval_split: str(te_cache)},
        "cache_meta": {"train": tr_meta, args.eval_split: te_meta},
        "split_hashes": {"train_ids_hash": tr_hash, "eval_ids_hash": te_hash},
        "freq_grid": {"n_bins": int(len(freqs)), "f_min": float(freqs.min()), "f_max": float(freqs.max())},
        "class_counts": {"train": k_counts_train, args.eval_split: k_counts_test},
        "per_class_diagnostics": per_class,
        "spectral_summary": {
            "train_mag_mean": _stats_1d(mean_mag_tr),
            "test_mag_mean": _stats_1d(mean_mag_te),
            "spectral_mean_rel_l2": drift_spec_mean,
            "spectral_std_rel_l2": drift_spec_std,
        },
        "target_summary": target_stats,
        "checks": checks,
        "plots": plots,
    }

    out = outdir / "summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(out), "checks": checks}, indent=2))
    return int(any(c["verdict"] == "FAIL" for c in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
