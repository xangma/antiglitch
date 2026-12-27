"""
Lightweight dataset sanity checks for the CVNN pipeline.

Checks:
1) Plot a few raw FD samples (magnitude + phase).
2) Verify time-shift augmentation matches a linear phase ramp.
3) Verify the analytic log-normal envelope is quadratic in log-frequency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.catalogue import GlitchDataset, get_data
from scripts.audit_catalogue import _time_shift_check, _envelope_check

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional plotting dependency
    plt = None


def _plot_samples(freqs: np.ndarray, X: np.ndarray, outpath: Path, n: int) -> None:
    if plt is None:
        return
    n = max(1, min(n, len(X)))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i in range(n):
        spec = X[i]
        axes[0].loglog(freqs[1:], np.abs(spec[1:]) + 1e-12, alpha=0.8)
        axes[1].semilogx(freqs[1:], np.angle(spec[1:]), alpha=0.8)
    axes[0].set_ylabel("|X(f)|")
    axes[0].set_title("Raw FD sample magnitudes")
    axes[1].set_ylabel("phase(X(f)) [rad]")
    axes[1].set_xlabel("frequency [Hz]")
    axes[1].set_title("Raw FD sample phases")
    fig.tight_layout()
    fig.savefig(outpath, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate CVNN dataset sanity checks")
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--split", choices=["train", "validation", "calibration", "test"], default="train")
    ap.add_argument("--tr-size", type=int, default=2048)
    ap.add_argument("--te-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-plots", type=int, default=4)
    ap.add_argument("--target-kind", choices=["full", "param5"], default="full")
    ap.add_argument("--dt", type=float, default=0.003)
    ap.add_argument("--max-phase-mae", type=float, default=0.15)
    ap.add_argument("--min-envelope-r2", type=float, default=0.995)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--outdir", default="reports/dataset_validation")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    dists, glitches, ifos, keys, dist_amp = get_data(args.datadir)
    ds = GlitchDataset(
        args.datadir,
        ifos,
        glitches,
        dists,
        dist_amp,
        tr_size=args.tr_size,
        te_size=args.te_size,
        device=device,
        noise=False,
        aug_phase=False,
        aug_time=False,
        split=args.split,
        outtype="complex",
        target_kind=args.target_kind,
        seed=args.seed,
        materialize=False,
    )
    if len(ds) == 0:
        raise RuntimeError("Dataset is empty; cannot validate.")

    freqs = ds.get_freqs()
    spectra_path = outdir / "sample_spectra.png"
    if plt is not None and args.num_plots > 0:
        _plot_samples(freqs, ds.X_raw, spectra_path, args.num_plots)
    else:
        spectra_path = None
    time_stats = _time_shift_check(freqs, ds.X_raw[0], args.dt)
    env_stats = _envelope_check(freqs, ds.Y_raw[0])

    summary = {
        "split": args.split,
        "n_samples": int(len(ds)),
        "target_kind": args.target_kind,
        "time_shift_check": time_stats,
        "envelope_check": env_stats,
        "artifacts": {"sample_spectra": str(spectra_path) if spectra_path else None},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))

    if args.strict:
        if time_stats["phase_mae_rad"] > args.max_phase_mae:
            raise SystemExit(
                f"Phase MAE {time_stats['phase_mae_rad']:.4f} > {args.max_phase_mae:.4f}"
            )
        if env_stats["quad_fit_r2"] < args.min_envelope_r2:
            raise SystemExit(
                f"Envelope R2 {env_stats['quad_fit_r2']:.4f} < {args.min_envelope_r2:.4f}"
            )


if __name__ == "__main__":
    main()
