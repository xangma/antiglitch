"""Evaluate frozen models and an analytic fit without using parameter labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antiglitch.cvnn.catalogue import inverse_feature_scaling_tensor
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.inference import load_predict_trainer, predict_waveform
from antiglitch.physics.antiglitch_fd import project_complex_amplitude, torch_fglitch_from_sample


def fit_bank(data, freqs, inv):
    """Search lognormal shapes and integer delays within the catalogue prior ±10 ms."""
    f0, gamma = torch.cartesian_prod(
        torch.logspace(1, np.log10(600), 16, device=data.device),
        torch.logspace(np.log10(0.25), np.log10(8), 6, device=data.device),
    ).T
    zeros = torch.zeros_like(f0)
    bank = torch_fglitch_from_sample(torch.ones_like(f0), zeros, f0, gamma, zeros, freqs)
    unit = bank[None] * inv[:, None]
    unit[..., [0, -1]] = 0
    energy = unit.abs().square().sum(-1)
    # A one-sided complex correlation maximizes over phase for each time shift.
    corr = torch.fft.ifft(unit.conj() * data[:, None], n=1024, norm="forward")
    shifts = torch.arange(-81, 82, device=data.device)
    peak, idx = corr[..., shifts].abs().max(-1)
    score = peak.square() / energy.clamp_min(1e-12)
    best = score.argmax(-1)
    rows = torch.arange(len(data), device=data.device)
    delay = shifts[idx[rows, best]] / 8192
    template = unit[rows, best] * torch.exp(-2j * torch.pi * delay[:, None] * freqs)
    return template * project_complex_amplitude(data, template)[:, None]


def waveform_examples(ds, device):
    """Four non-overlapping backgrounds per source, then independent single and double injections."""
    from antiglitch.utils import extract_glitch, to_fd

    rng = np.random.default_rng(2026 if ds.split == "train" else 2027)
    ids = ds.train_ids if ds.split == "train" else ds.test_ids
    noise = []
    for i, k, n in ids.tolist():
        with np.load(ds.glitches[i][k][n]["npz_path"], allow_pickle=False) as snippet:
            _, _, series = extract_glitch(snippet)
        # Avoid the trigger and the whitening filter edges. Veto loud neighbouring transients.
        blocks = series.reshape(32, 1024)[np.r_[5:12, 20:27]]
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        available = np.flatnonzero(rms <= 1.5 * np.median(rms))
        noise.append([to_fd(blocks[j]) for j in rng.choice(available, 4, replace=False)])
    noise = torch.as_tensor(np.stack(noise, axis=1), dtype=torch.complex64, device=device).flatten(0, 1)
    noise[:, [0, -1]] = 0
    freqs = torch.as_tensor(ds.get_freqs(), device=device, dtype=torch.float32)
    if not torch.equal(freqs.cpu(), torch.fft.rfftfreq(1024, 1/8192)):
        raise ValueError("Waveform comparison requires native FFT bins")
    inv = torch.as_tensor(ds._invasd, device=device).repeat(4, 1)
    count = len(noise)

    def draw(low, high):
        return torch.tensor(rng.uniform(low, high, (count, 1)), dtype=torch.float32, device=device)

    def pulse():
        f0, width = 30 * (400/30)**draw(0, 1), 0.6 * 12**draw(0, 1)
        z = torch_fglitch_from_sample(
            torch.ones_like(f0[:, 0]), draw(-np.pi, np.pi)[:, 0], f0[:, 0], width[:, 0],
            draw(-.008, .008)[:, 0], freqs, inv,
        )
        z[:, [0, -1]] = 0
        return z / z.norm(dim=1, keepdim=True)

    target = pulse()
    half = count // 2
    target[half:] += (pulse() * draw(.5, 1))[half:]
    target *= draw(10, 40) / (np.sqrt(2) * target.norm(dim=1, keepdim=True))
    if not torch.isfinite(target + noise).all():
        raise ValueError("Invalid injected examples")
    return noise, target, freqs, inv


def bank_estimate(x, freqs, inv):
    """Limit FFT scratch space while processing a whole comparison set."""
    return torch.cat([fit_bank(a, freqs, b) for a, b in zip(x.split(32), inv.split(32), strict=True)])


def signal_response(cleaned, cleaned_injected, signal):
    """Measure the paired change along the injection and total fractional distortion."""
    recovered = cleaned_injected - cleaned
    energy = signal.abs().square().sum(-1)
    if not (energy > 0).all():
        raise ValueError("Each injection needs positive energy in the analysis band")
    gain = (signal.conj() * recovered).real.sum(-1) / energy
    distortion = ((recovered - signal).abs().square().sum(-1) / energy).sqrt()
    return gain, distortion


def load_injections(path, ids):
    with np.load(path, allow_pickle=False) as archive:
        signal = archive["strain_fd"]
        if not np.array_equal(archive["event_ids"], ids) or signal.shape != (len(ids), 513):
            raise ValueError("Expected one ordered 513-bin spectrum per evaluation event")
        if not np.iscomplexobj(signal) or not np.isfinite(signal).all():
            raise ValueError("Injection spectra must be complex and finite")
        return torch.as_tensor(signal, dtype=torch.complex64)


@torch.no_grad()
def evaluate(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True) if args.ckpt else None
    cfg = ESConfig(**checkpoint["config"]) if checkpoint else ESConfig(seed=123)
    train, evaluation = make_dataloaders(
        device,
        args.batch_size,
        0,
        datadir=args.datadir,
        target_kind="param5",
        seed=cfg.seed,
        return_detector_ctx=True,
        eval_split=args.split,
        train_noise_aug=cfg.train_noise_aug,
        train_aug_phase=cfg.train_aug_phase,
        train_aug_time=cfg.train_aug_time,
    )
    ds = evaluation.dataset
    freqs = torch.as_tensor(ds.get_freqs(), dtype=torch.float32, device=device)
    if not torch.equal(freqs.cpu(), torch.fft.rfftfreq(1024, 1 / 8192)):
        raise ValueError("Subtraction requires the native FFT grid")
    features = ds.get_feature_scalers()
    scale = torch.as_tensor(features["real"][1], device=device)
    injections = load_injections(args.injections, ds.event_ids) if args.injections else None
    trainer = (
        load_predict_trainer(checkpoint, train, evaluation, Path.cwd(), device=device)
        if checkpoint
        else None
    )
    rows = []
    for i, (xb, _, ctx) in enumerate(evaluation):
        if args.batches and i >= args.batches:
            break
        xb = xb.to(device)
        data = inverse_feature_scaling_tensor(xb, features)
        inv = ctx["invasd"].to(device)
        start = i * args.batch_size
        signal = None
        if injections is not None:
            signal = injections[start : start + len(data)].to(device) * inv
            signal[:, [0, -1]] = 0
        methods = {
            "unchanged": lambda d: torch.zeros_like(d),
            "analytic": lambda d: fit_bank(d, freqs, inv),
        }
        if trainer:
            methods[cfg.model_name] = lambda d: predict_waveform(trainer, d / scale, ctx)[0]
        for method, estimate in methods.items():
            cleaned = data - estimate(data)
            ratio = cleaned[:, 1:-1].abs().square().sum(-1) / data[:, 1:-1].abs().square().sum(-1)
            values = {"energy_ratio": ratio}
            if signal is not None:
                injected = data + signal
                gain, error = signal_response(cleaned, injected - estimate(injected), signal)
                values.update(signal_gain=gain, signal_distortion=error)
            if not all(torch.isfinite(v).all() for v in values.values()):
                raise FloatingPointError(f"Invalid {method} score")
            for j in range(len(data)):
                idx = start + j
                rows.append(
                    dict(
                        method=method,
                        event=str(ds.event_ids[idx]),
                        group=str(ds.group_ids[idx]),
                        detector=str(ds.i_raw[idx]),
                        k=int(ds.k_raw[idx]),
                        **{k: float(v[j]) for k, v in values.items()},
                    )
                )
    if not rows:
        raise ValueError("No events evaluated")
    summary = {}
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        groups = {"all": subset}
        for row in subset:
            groups.setdefault(row["detector"], []).append(row)
            groups.setdefault(f"k{row['k']}", []).append(row)
        summary[method] = {
            label: dict(
                n=len(group),
                worse_fraction=float(np.mean([r["energy_ratio"] > 1 for r in group])),
                **{k: float(np.median([r[k] for r in group])) for k in values},
            )
            for label, group in groups.items()
        }
    return dict(split=args.split, manifest_hash=ds.manifest_hash, medians=summary, events=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=Path("data"))
    parser.add_argument("--ckpt", type=Path, help="Optional frozen param5 checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=0, help="Zero evaluates the entire split")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--injections", type=Path, help="NPZ with event_ids and unwhitened strain_fd")
    parser.add_argument("--output", type=Path, help="Write summaries and paired per-event scores")
    args = parser.parse_args(argv)
    result = evaluate(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["medians"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
