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

from antiglitch.cvnn.catalogue import inverse_feature_scaling_tensor, label_map
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.inference import load_predict_trainer, predict_waveform
from antiglitch.physics.antiglitch_fd import project_complex_amplitude, torch_fglitch_from_sample


def central_power(spectrum):
    """Antiglitch §V, mean square over the central 62.5 ms of whitened strain."""
    return torch.fft.irfft(spectrum, norm="ortho").roll(512, -1)[..., 256:768].square().mean(-1)


def archive_power(path, ids, data, freqs, inv, *, normalized):
    """Replay archived parameter estimates. Reject ambiguous IDs and flag mismatched observations."""
    table = json.loads(path.read_text())
    index = {(table["ifo"][i], label_map[table["ml_label"][i]], n): i for i, n in table["num"].items()}
    if len(index) != len(table["num"]) or not set(ids) <= index.keys():
        raise ValueError(f"Missing or duplicate archive identifiers in {path.name}")

    def column(key):
        return torch.tensor([table[key][index[k]] for k in ids], device=data.device, dtype=torch.float64)

    amp = torch.complex(column("amp_r"), column("amp_i"))
    unit = torch_fglitch_from_sample(torch.ones_like(amp.real), torch.zeros_like(amp.real),
                                    column("f0"), column("gbw"), column("time"), freqs, inv,
                                    out_dtype=torch.complex128)
    if normalized:
        unit = unit / unit.norm(dim=1, keepdim=True)
    residual = central_power(data - amp[:, None] * unit)
    valid = (torch.isclose(central_power(data).double(), column("power"), rtol=1e-5)
             & torch.isclose(residual, column("residual"), rtol=1e-5))
    return [p if ok else None for p, ok in zip(residual.tolist(), valid.tolist(), strict=True)]


def _lognormal_bank(freqs, dtype=torch.complex64):
    f0, gamma = torch.cartesian_prod(
        torch.logspace(1, np.log10(600), 16, device=freqs.device),
        torch.logspace(np.log10(0.25), np.log10(8), 6, device=freqs.device),
    ).T
    zeros = torch.zeros_like(f0)
    bank = torch_fglitch_from_sample(torch.ones_like(f0), zeros, f0, gamma, zeros, freqs, out_dtype=dtype)
    return f0, gamma, bank


def _joint_mean(x, glitches, mergers, chunk=128):
    """Posterior mean glitch, integrating both complex amplitudes and both atom indices."""
    def atoms(bank, variance):
        norm = bank.norm(dim=1, keepdim=True)
        if not (torch.isfinite(norm) & (norm > 0)).all():
            raise ValueError("Invalid whitened template energy")
        return torch.nn.functional.pad(bank * (np.sqrt(variance) / norm), (0, 0, 1, 0))

    g, h = atoms(glitches, 200), atoms(mergers, 72)
    b = (x @ h.mH)[:, None, :]
    hh = 1 + h.abs().square().sum(1)
    evidence, means = [], []
    for i, block in enumerate(g.split(chunk)):
        # Schur complement of I + T†T, T = [glitch, merger], unit complex noise.
        a = (x @ block.mH)[..., None]
        gg = 1 + block.abs().square().sum(1, keepdim=True)
        cross = block.conj() @ h.T
        schur = hh - cross.abs().square() / gg
        residual = b - cross.conj() * (a / gg)
        logits = a.abs().square() / gg - gg.log() + residual.abs().square() / schur - schur.log()
        # Each zero atom has the same mass as all nonzero atoms of its family together.
        logits[..., 0] += np.log(len(mergers))
        if i == 0:
            logits[:, 0] += np.log(len(glitches))
        evidence.append(logits.logsumexp(-1))
        mean = (a - cross * (residual / schur)) / gg
        means.append((logits.softmax(-1) * mean).sum(-1))
    return (torch.cat(evidence, 1).softmax(1) * torch.cat(means, 1)) @ g


def joint_bayes(data, freqs, inv, mergers):
    """Reuse each detector PSD across independent observations in repeated catalogue order."""
    _, _, bank = _lognormal_bank(freqs, torch.complex128)
    dt = torch.arange(-81, 82, device=data.device, dtype=torch.float64) / 8192
    delay = torch.exp(-2j * torch.pi * dt[:, None] * freqs[1:-1])
    glitches = (bank[:, None, 1:-1] * delay).flatten(0, 1)
    x = data.reshape(-1, len(inv), len(freqs))[..., 1:-1].cdouble()
    signals = mergers[:, 1:-1].cdouble()
    rows = [_joint_mean(obs, glitches * w, signals * w)
            for obs, w in zip(x.unbind(1), inv[:, 1:-1], strict=True)]
    return torch.nn.functional.pad(torch.stack(rows, 1), (1, 1)).reshape_as(data).to(data)


def fit_bank(data, freqs, inv, method="analytic"):
    """Fit a whitened lognormal or analytic sine-Gaussian within ±10 ms."""
    if method in ("wavelet", "wavelet_bayes"):
        # Loud events can have nearly tied log weights of order 100,000.
        centre, q = torch.cartesian_prod(torch.logspace(np.log10(40), 3, 16, dtype=torch.float64),
                                        torch.linspace(3, 12, 6, dtype=torch.float64)).T.to(data.device)
        bank = torch.exp(-((freqs / centre[:, None] - 1) * q[:, None] / 2).square())
    elif method in ("analytic", "refined", "lognormal_bayes"):
        dtype = torch.complex128 if method == "lognormal_bayes" else torch.complex64
        f0, gamma, bank = _lognormal_bank(freqs, dtype)
    else:
        raise ValueError(f"Unknown bank method {method}")
    unit = bank[None] * inv[:, None]
    unit[..., [0, -1]] = 0
    energy = unit.abs().square().sum(-1)
    # A one-sided complex correlation maximizes over phase for each time shift.
    corr = torch.fft.ifft(unit.conj() * data[:, None], n=1024, norm="forward")
    shifts = torch.arange(-81, 82, device=data.device)
    if method in ("wavelet_bayes", "lognormal_bayes"):
        # Equal prior odds of noise vs one uniformly chosen unit atom. Circular
        # Gaussian coefficient variance 200 and unit whitened complex noise variance.
        norm = energy.clamp_min(1e-12).sqrt()[..., None]
        z = corr[..., shifts] / norm
        variance = 200
        shrink = variance / (1 + variance)
        logits = shrink * z.abs().square().flatten(1) - np.log((1 + variance) * z[0].numel())
        probs = torch.nn.functional.pad(logits, (0, 1)).softmax(1)[:, :-1].view_as(z)
        coeff = torch.zeros_like(corr)
        coeff[..., shifts] = shrink * probs * z / norm
        return (unit * torch.fft.fft(coeff)[..., :len(freqs)]).sum(1).to(data)
    peak, idx = corr[..., shifts].abs().max(-1)
    score = peak.square() / energy.clamp_min(1e-12)
    best = score.argmax(-1)
    rows = torch.arange(len(data), device=data.device)
    delay = shifts[idx[rows, best]] / 8192
    if method == "refined":
        return _refine(data, freqs, inv, torch.stack((f0[best], gamma[best], delay), dim=1))
    template = unit[rows, best] * torch.exp(-2j * torch.pi * delay[:, None] * freqs)
    return (template * project_complex_amplitude(data, template)[:, None]).to(data)


def _refine(data, freqs, inv, start):
    """Continuous bounded least squares from each grid maximum, profiling out complex amplitude."""
    from scipy.optimize import least_squares

    grid = freqs.cpu().double()
    estimates = []
    for x, weight, initial in zip(data.cpu().cdouble(), inv.cpu().double(), start.cpu(), strict=True):
        def residual(params):
            f0, width, time = torch.from_numpy(params).view(3, 1)
            unit = torch_fglitch_from_sample(torch.ones_like(f0), torch.zeros_like(f0), f0, width,
                                            time, grid, weight, out_dtype=torch.complex128)[0]
            unit[[0, -1]] = 0
            return torch.view_as_real(x - unit * project_complex_amplitude(x, unit)).numpy().ravel()

        bounds = ([10, .25, -.01], [600, 8, .01])
        fit = least_squares(residual, np.clip(initial.numpy(), *bounds), bounds=bounds, x_scale="jac")
        if not fit.success:
            raise RuntimeError(fit.message)
        estimates.append(x - torch.from_numpy(fit.fun.view(np.complex128)))
    return torch.stack(estimates).to(data)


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


def bank_estimate(x, freqs, inv, method="analytic"):
    """Limit FFT scratch space while processing a whole comparison set."""
    return torch.cat([fit_bank(a, freqs, b, method) for a, b in zip(x.split(32), inv.split(32), strict=True)])


def signal_response(cleaned, cleaned_injected, signal):
    """Measure the paired change along the injection and total fractional distortion."""
    recovered = cleaned_injected - cleaned
    energy = signal.abs().square().sum(-1)
    if not (energy > 0).all():
        raise ValueError("Each injection needs positive energy in the analysis band")
    gain = (signal.conj() * recovered).real.sum(-1) / energy
    distortion = ((recovered - signal).abs().square().sum(-1) / energy).sqrt()
    return gain, distortion


def load_injections(path, ids, *, lead=False):
    field, bins = ("lead_fd", 226) if lead else ("strain_fd", 513)
    with np.load(path, allow_pickle=False) as archive:
        if field not in archive or not np.array_equal(archive["event_ids"], ids):
            raise ValueError(f"Expected ordered event IDs and {field} in {path}")
        signal = archive[field]
        if signal.shape != (len(ids), bins):
            raise ValueError(f"Expected one ordered {bins}-bin spectrum per event")
        if not np.iscomplexobj(signal) or not np.isfinite(signal).all():
            raise ValueError("Injection spectra must be complex and finite")
        return torch.as_tensor(signal, dtype=torch.complex64)


def predict_merger(observed, lead, crop, lead_weight, crop_weight):
    """Average the complex continuations of training templates, including a noise-only hypothesis."""
    # Set the circular Gaussian amplitude prior to RMS local time-domain norm 12.
    precision = (crop_weight.square() @ crop.abs().square().T) / 72
    if not (torch.isfinite(precision) & (precision > 0)).all():
        raise ValueError("Each merger template needs positive local energy")
    # Estimate excess power separately for each observation, including each injection.
    power = torch.nn.functional.avg_pool1d(observed.abs().square(), 9, stride=1, padding=4, count_include_pad=False)
    inv_var = power.clamp_min(1).reciprocal()
    total = precision + (lead_weight.square() * inv_var) @ lead.abs().square().T
    correlation = (observed * lead_weight * inv_var) @ lead.conj().T
    logits = correlation.abs().square() / total + (precision / total).log() - np.log(len(lead))
    prob = torch.nn.functional.pad(logits, (0, 1)).softmax(-1)[..., :-1]
    return ((prob * correlation / total) @ crop) * crop_weight


def merger_context(dataset, train_ids, bank, injections, inv):
    """Predict the local signal using only earlier detector data for each paired observation."""
    from antiglitch.utils import downsample_invasd, inspiral_fd, inverse_asd

    strain, weights = [], []
    for i, k, n in dataset.test_ids.tolist():
        with np.load(dataset.glitches[i][k][n]["npz_path"], allow_pickle=False) as snippet:
            data = snippet["data"]
            strain.append(inspiral_fd(data, len(data)//2))
            weights.append(downsample_invasd(inverse_asd(snippet["psd"]), 8192)[30:256])
    # Orthonormal FFT filter lengths in extract_glitch (32768), lead (8192) and crop (1024).
    weight = torch.as_tensor(np.stack(weights), dtype=torch.float32, device=inv.device)
    noise = torch.as_tensor(np.stack(strain), dtype=torch.complex64, device=inv.device) * (weight / 2)
    weight = weight * np.sqrt(8)
    added = load_injections(injections, dataset.event_ids, lead=True).to(inv.device) * weight
    lead = load_injections(bank, train_ids, lead=True).to(inv.device)
    crop = load_injections(bank, train_ids).to(inv.device)
    crop[:, [0, -1]] = 0
    return predict_merger(torch.stack((noise, noise + added)), lead, crop, weight, inv)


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
