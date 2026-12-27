"""Prepare IMRPhenomD plus-polarization injections for the waveform comparison."""

import argparse

import lal
import lalsimulation as lalsim
import numpy as np
from scipy.signal.windows import tukey

from antiglitch.utils import inspiral_fd


def simulate(event_ids, invasd, seed, *, primary=(25, 60), secondary=(15, 25), broad=False):
    if invasd.shape != (len(event_ids), 513):
        raise ValueError("Expected a 513-bin inverse ASD per event")
    rng = np.random.default_rng(seed)
    spectra, leads, params = [], [], []
    ranges = [(primary, secondary)]
    if broad:
        ranges += [((12, 20), (8, 12)), ((65, 95), (25, 45))]
    for i, weight in enumerate(invasd):
        m1, m2 = (rng.uniform(*bounds) for bounds in ranges[i % len(ranges)])
        s1, s2 = rng.uniform(-0.5, 0.5, 2)
        phase, inc = rng.uniform(0, 2*np.pi), np.arccos(rng.uniform(-1, 1))
        shift = rng.integers(-81, 82)
        hp, hc = lalsim.SimInspiralChooseTDWaveform(
            m1*lal.MSUN_SI, m2*lal.MSUN_SI, 0, 0, s1, 0, 0, s2, 400e6*lal.PC_SI,
            inc, phase, 0, 0, 0, 1/8192, 25, 25, lal.CreateDict(), lalsim.IMRPhenomD)
        peak = np.argmax(hp.data.data**2 + hc.data.data**2)
        series = np.pad(hp.data.data, 9216)
        centre = peak + 9216 - shift
        crop = series[centre-512:centre+512] * tukey(1024, 0.2)
        fd = np.fft.rfft(np.roll(crop, -512), norm="ortho")
        fd[[0, -1]] = 0
        scale = np.sqrt(2) * np.linalg.norm(fd * weight)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid in-band signal norm")
        spectra.append(fd * (12 / scale))
        leads.append(inspiral_fd(series, centre) * (12 / scale))
        params.append((m1, m2, s1, s2, phase, inc, shift))
    return dict(event_ids=event_ids, strain_fd=np.asarray(spectra, np.complex64),
                lead_fd=np.asarray(leads, np.complex64), seed=seed, params=params,
                columns=["m1_solar", "m2_solar", "spin_z1", "spin_z2", "phi", "inclination", "shift_samples"])


if __name__ == "__main__":
    from antiglitch.cvnn.es.loaders import make_dataloaders

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", default="data")
    parser.add_argument("--broad", action="store_true", help="Cycle through original, light and heavy binaries")
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("output")
    args = parser.parse_args()
    train, val = make_dataloaders("cpu", 128, 0, target_kind="param5", seed=123, datadir=args.datadir)
    dataset, seed = (train.dataset, 20261228) if args.split == "train" else (val.dataset, 20261227)
    injections = simulate(dataset.event_ids, dataset._invasd, seed, broad=args.broad)
    with open(args.output, "xb") as handle:
        np.savez(handle, **injections)
