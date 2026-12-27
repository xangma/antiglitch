"""Catalogue, disjoint event splits and physical FFT inputs for antiglitch."""
from __future__ import annotations
import hashlib
import inspect
import json
import logging
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from antiglitch.utils import downsample_invasd, extract_glitch, inverse_asd, irfft, to_fd

logger = logging.getLogger("cvnn.data")
ASSERT_SNR_LABEL = os.getenv("CVNN_ASSERT_SNR", "0").lower() in ("1", "true", "yes")
_logged_tags = set()


def log_once(tag: str, msg: str) -> None:
    """Log a named transformation once per process."""
    if tag not in _logged_tags:
        logger.info(msg)
        _logged_tags.add(tag)


def seed_worker_rng(worker_id: int) -> None:
    """Give each data-loader worker its own generator derived from PyTorch's seed."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    seed = info.seed % (2**32)
    ds = info.dataset
    if hasattr(ds, "seed"):
        ds.seed = seed
    ds.rng = np.random.default_rng(seed)


label_map = {  # human → short slug used in filenames
    "Blip_Low_Frequency": "lowblip",
    "Blip": "blip",
    "Koi_Fish": "koi",
    "Tomte": "tomte",
}
_IDX2KEY = sorted(label_map.values())
flds = [
    "f0",
    "f0_sd",
    "gbw",
    "gbw_sd",
    "amp_r",
    "amp_r_sd",
    "amp_i",
    "amp_i_sd",
    "time",
    "time_sd",
    "snr",
    "residual",
    "num",
]
DATA_CACHE_VERSION = 3  # bump when the on-disk representation changes
MAT_CACHE_VERSION = 4


def _antenna_proxy_for_ifo(ifo: str) -> np.ndarray:
    # Sky position and polarization are unknown. Supply no fictitious detector response.
    return np.zeros(2, dtype=np.float32)


def _psd_stats_from_invasd(invasd: np.ndarray | None) -> np.ndarray:
    if invasd is None:
        return np.zeros(4, dtype=np.float32)
    inv = np.asarray(invasd, dtype=np.float64).reshape(-1)
    if inv.size == 0:
        return np.zeros(4, dtype=np.float32)
    psd = np.reciprocal(np.clip(inv, 1e-8, None) ** 2)
    psd = np.clip(psd, 1e-8, 1e8)
    log_psd = np.log(psd)
    n = int(log_psd.size)
    lo = float(log_psd[: max(1, n // 3)].mean())
    hi = float(log_psd[max(0, (2 * n) // 3) :].mean())
    return np.asarray(
        [float(log_psd.mean()), float(log_psd.std()), lo, hi], dtype=np.float32
    )


# ───── frequency bin centres (used for time_shift + log‑frequency re‑gridding) ────
_FD_NSAMPLES = 1024  # length of whitened snippets / rFFT input
_FD_FS = 8192.0  # Hz
_FREQS_NATIVE = np.fft.rfftfreq(
    _FD_NSAMPLES, d=1 / _FD_FS
)  # linear 0‑4096 Hz, 8 Hz step

# Keep the native FFT for synthesis and inversion. Log interpolation is legacy opt-in.
_FREQ_GRID_KIND = os.getenv("CVNN_FREQ_GRID", "linear").lower()
if os.getenv("ALLOW_FALLBACK_FREQ_GRID", "0").lower() in ("1", "true", "yes"):
    _FREQ_GRID_KIND = "linear"
if _FREQ_GRID_KIND not in ("linear", "log"):
    raise ValueError("CVNN_FREQ_GRID must be linear or log")
USE_LOG_FREQ_GRID = _FREQ_GRID_KIND == "log"


def _log_freq_grid(
    n_bins: int, f_min: float | None = None, f_max: float | None = None
) -> np.ndarray:
    """Return a monotonic log-spaced grid with an explicit DC bin."""
    if f_min is None:
        f_min = float(_FREQS_NATIVE[1])  # first positive bin (8 Hz)
    if f_max is None:
        f_max = float(_FREQS_NATIVE[-1])  # Nyquist (4096 Hz)
    log_bins = np.geomspace(
        f_min, f_max, num=n_bins - 1, endpoint=True, dtype=np.float64
    )
    freqs = np.empty(n_bins, dtype=np.float64)
    freqs[0] = 0.0
    freqs[1:] = log_bins
    return freqs


_FREQS_DS = _log_freq_grid(len(_FREQS_NATIVE)) if USE_LOG_FREQ_GRID else _FREQS_NATIVE


def _interp_to_grid_complex(
    spec: np.ndarray,
    src_freqs: np.ndarray = _FREQS_NATIVE,
    dst_freqs: np.ndarray = _FREQS_DS,
) -> np.ndarray:
    """
    Interpolate a 1-D complex spectrum from *src_freqs* to *dst_freqs*.

    Real/imag parts are interpolated independently to avoid phase-wrapping
    issues that would arise from angle interpolation across discontinuities.
    """
    if spec.shape[-1] != len(src_freqs):
        raise ValueError(
            f"Expected spectrum with {len(src_freqs)} bins, got shape {spec.shape}"
        )
    re = np.interp(dst_freqs, src_freqs, spec.real)
    im = np.interp(dst_freqs, src_freqs, spec.imag)
    return (re + 1j * im).astype(np.complex64)


def _interp_to_grid_real(
    arr: np.ndarray,
    src_freqs: np.ndarray = _FREQS_NATIVE,
    dst_freqs: np.ndarray = _FREQS_DS,
) -> np.ndarray:
    """Interpolate a 1-D real-valued array from *src_freqs* to *dst_freqs*."""
    if arr.shape[-1] != len(src_freqs):
        raise ValueError(
            f"Expected array with {len(src_freqs)} bins, got shape {arr.shape}"
        )
    return np.interp(dst_freqs, src_freqs, arr).astype(np.float32)


# ─────────────────────────── helper for stability ───────────────────────────


def _cart2polar_amp(y: np.ndarray) -> np.ndarray:
    """Convert in-place (*, 2) cartesian (Re, Im) → (|A|, ∠A)."""
    amp = y[..., 0] + 1j * y[..., 1]
    mag = np.nan_to_num(np.abs(amp), nan=1e-6)
    phase = np.nan_to_num(np.angle(amp), nan=0.0)

    y[..., 0] = mag
    y[..., 1] = phase
    return y


# ────────────────────────── lightweight snippet shell ───────────────────────


class DummySnip:
    """PE fields compatible with the original snippet interface."""

    def __init__(self) -> None:
        self.inf: dict = {}  # will be filled from JSON PE file


# ──────────────────────── catalogue construction utils ──────────────────────


def _quick_invasd(psd: np.ndarray) -> np.ndarray:
    """
    Down-sampled  1/√PSD  for whitening.

    • Clamps the PSD below 1e-12 to prevent divide-by-zero.
    • First 10 bins are nulled (don’t trust the DC region).
    """
    inv_ds = downsample_invasd(inverse_asd(psd))
    if USE_LOG_FREQ_GRID:
        inv_ds = _interp_to_grid_real(
            inv_ds, src_freqs=_FREQS_NATIVE, dst_freqs=_FREQS_DS
        )
    return inv_ds


def _save_cache(path, **arrays):
    """A concurrent reader should see only complete cache files."""
    with TemporaryDirectory(dir=Path(path).parent) as tmp:
        staged = Path(tmp) / "cache.npz"
        np.savez(staged, **arrays)
        os.replace(staged, path)


def _hash_ids(ids: np.ndarray) -> np.uint64:
    """Stable hash for a structured ids array."""
    digest = hashlib.sha1(ids.tobytes()).digest()
    return np.frombuffer(digest[:8], dtype=np.uint64)[0]


# ─────────────────── main file system walk / metadata build ─────────────────


class _CatalogueReader(pickle.Unpickler):
    """The optional Gravity Spy map stores NumPy scalar pairs."""
    def find_class(self, module, name):
        if (module, name) in {
            ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected catalogue type {module}.{name}")


def get_data(datadir: str):
    """Join file identifiers to PE summaries and optional detector/GPS metadata."""
    root = Path(datadir)
    metadata = {}
    if (root / "key2gspy.pkl").exists():
        with (root / "key2gspy.pkl").open("rb") as stream:
            metadata = _CatalogueReader(stream).load()
    with (root / "all_PE_v3.json").open() as stream:
        js = json.load(stream)
    labels = {}
    for idx, num in js["num"].items():
        key = label_map.get(js["ml_label"][idx])
        if key is None:
            continue
        ident = (js["ifo"][idx], key, int(num))
        if ident in labels:
            raise ValueError(f"Duplicate PE label for {ident}")
        labels[ident] = {f: js[f][idx] for f in flds if f in js}

    glitches = {}
    for path in sorted(root.glob("*.npz")):
        match = re.fullmatch(r"([A-Z0-9]+)-([a-z]+)-(\d+)\.npz", path.name)
        if not match:
            continue
        ifo, key, num = match.groups()
        ident = (ifo, key, int(num))
        if ident not in labels:
            raise ValueError(f"No PE label for {path.name}")
        snip = DummySnip()
        snip.inf = labels[ident]
        required = ("amp_r", "amp_i", "time", "f0", "gbw", "snr", "residual")
        if not np.isfinite(np.asarray([snip.inf.get(f) for f in required], dtype=float)).all():
            raise ValueError(f"Missing or nonfinite PE parameters for {path.name}")
        gps, source = metadata.get(ident, (None, None))
        with np.load(path, allow_pickle=False) as npz:
            psd = npz["psd"]
            data = npz["data"]
            if data.shape != (4 * 8192,) or not np.isfinite(data).all():
                raise ValueError(f"Expected 4 seconds of finite 8192 Hz data in {path.name}")
            rec = {
                "npz_path": str(path), "snip": snip,
                "invasd": _quick_invasd(psd).astype(np.float32),
                "event": hashlib.sha256(data.tobytes()).hexdigest(),
                "psd_hash": hashlib.sha256(psd.tobytes()).hexdigest(),
                "gps": float(gps) if gps is not None else None,
                "source": str(source) if source is not None else None,
            }
        bucket = glitches.setdefault(ifo, {}).setdefault(key, {})
        if int(num) in bucket:
            raise ValueError(f"Duplicate file identifier {ident}")
        bucket[int(num)] = rec
    ifos = sorted(glitches)
    missing = sum(r["gps"] is None for g in glitches.values() for b in g.values() for r in b.values())
    if missing:
        logger.warning("%d snippets lack GPS times. Overlap checks are limited to available metadata.", missing)
    keys = sorted({k for ifo in ifos for k in glitches[ifo]})

    # 5) Build per-class empirical distributions for augmentation statistics
    dist: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        i: {k: defaultdict(list) for k in keys} for i in ifos
    }

    for ifo in glitches:
        for key in glitches[ifo]:
            for num, rec in glitches[ifo][key].items():
                for f in ("f0", "gbw", "amp_r", "amp_i", "time", "snr", "residual"):
                    # raw value ─ always present
                    dist[ifo][key][f].append(rec["snip"].inf[f])
                    # sd value ─ may be missing → use 0.0 placeholder
                    dist[ifo][key][f"{f}_sd"].append(
                        rec["snip"].inf.get(f"{f}_sd", 0.0)
                    )

    dist_amp = {k: [] for k in keys}
    for ifo in glitches:
        for key in glitches[ifo]:
            for num, rec in glitches[ifo][key].items():
                a = rec["snip"].inf
                dist_amp[key].append(np.hypot(a["amp_r"], a["amp_i"]))
    for key in keys:  # convert to ndarray for speed
        dist_amp[key] = np.asarray(dist_amp[key], dtype=np.float32)
    return dist, glitches, ifos, keys, dist_amp


# ─────────────────────────── augmentation primitives ────────────────────────


def amp_rescale(
    X: np.ndarray,
    Y: np.ndarray,
    rng: np.random.Generator,
    key,
    amp_pools: Dict[str, np.ndarray],
    clip: Tuple[float, float] = (1e-3, 5e2),
):
    """
    Rescale a glitch to a *new* |A| drawn from the empirical pool of its class.

    `key` can be
        • scalar str  ('blip', 'koi', …)
        • scalar int  (0…3)
        • 1-D ndarray of str  or int  (vectorised batch case)
    """
    # ── 1.  normalise key(s) to class strings ─────────────────────────────
    if isinstance(key, np.ndarray):
        if np.issubdtype(key.dtype, np.integer):
            key_strs = np.take(_IDX2KEY, key.astype(int))  # vectorised int→str
        else:
            key_strs = key  # already strings
        # one random amplitude per sample  → 1-D array (batch,)
        Anew = np.asarray(
            [rng.choice(amp_pools[ks]) for ks in key_strs], dtype=np.float32
        )
    else:
        # scalar
        if isinstance(key, (int, np.integer)):
            key_str = _IDX2KEY[int(key)]
        else:
            key_str = key
        Anew = np.float32(rng.choice(amp_pools[key_str]))

    # ensure shapes are aligned with Y[...,0]
    Aold = np.abs(Y[..., 0] + 1j * Y[..., 1]) + 1e-12  # avoid /0
    scale = np.clip(Anew / Aold, *clip)  # safe range

    # broadcast over frequency bins & (amp_r, amp_i)
    X = X * scale[..., None]
    Y[..., :2] *= scale[..., None]
    return X, Y


def noise(
    x: np.ndarray,
    rng: np.random.Generator,
    p_sig_ref: np.ndarray | float | None = None,
    snr_range=(10.0, 25.0),
):
    """
    Add circular-complex AWGN such that the *power* SNR is uniform in
    `snr_range` [dB]. Returns (x_noisy, snr_db_used).

    SNR convention: power ratio uses mean |x|^2 (optionally `p_sig_ref` if
    supplied) vs. injected noise power; reported in dB.
    """
    snr_db = rng.uniform(*snr_range, size=x.shape[:-1])

    # use pre-rescale power if supplied; else compute per-sample power
    if p_sig_ref is not None:
        p_sig = np.asarray(p_sig_ref, dtype=np.float64)
    else:
        p_sig = np.mean(np.abs(x) ** 2, axis=-1, keepdims=True)

    # ensure broadcastable shapes
    p_sig = np.expand_dims(p_sig, axis=-1) if p_sig.ndim == x.ndim - 1 else p_sig
    snr_lin = 10 ** (snr_db / 10.0)
    sigma = np.sqrt(p_sig / (2.0 * snr_lin[..., None]))
    n = rng.normal(scale=sigma, size=x.shape) + 1j * rng.normal(
        scale=sigma, size=x.shape
    )
    return x + n, snr_db


_DT_MAX = 0.01


def time_shift(
    x: np.ndarray,
    rng: np.random.Generator,
    dt_max: float = _DT_MAX,
    dt: np.ndarray | float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a random global time-shift  Δt ∈ [−dt_max, +dt_max] s via the exact
    phase ramp  x·e^(-j2πfΔt).

    Matches the analytic glitch model phase term exp(-2π i f t0). Pass a
    fixed *dt* to make the shift deterministic (useful for tests).

    Returns:  (shifted x, Δt)  so that labels can be updated downstream.
    """
    if dt is None:
        dt = rng.uniform(-dt_max, dt_max, size=x.shape[:-1])
    dt = np.asarray(dt, dtype=np.float64)
    if dt.shape != x.shape[:-1]:
        dt = np.broadcast_to(dt, x.shape[:-1])
    rot = np.exp(-1j * 2.0 * np.pi * _FREQS_DS * dt[..., None])
    return x * rot, dt.astype(np.float64)


def augsample(
    X,
    Y,
    rng,
    k,
    dist_amp,
    ifo=None,
    noise_ok=True,
    phase_ok=True,
    time_ok=True,
    tilt_ok=False,
    rescale_amp=False,
):
    """
    Jointly augment X and Y. Rescaling the noise with the signal is opt-in.
    """
    X = X.copy()
    Y = Y.copy()

    if rescale_amp:
        X, Y = amp_rescale(X, Y, rng, k, dist_amp)

    p_sig_cur = np.mean(np.abs(X) ** 2, axis=-1, keepdims=True)

    if noise_ok:
        X_before_noise = X.copy()
        X, snr_db = noise(X, rng, p_sig_ref=p_sig_cur)
        Y[..., 5] = snr_db
        if ASSERT_SNR_LABEL:
            p_noise = np.mean(np.abs(X - X_before_noise) ** 2, axis=-1, keepdims=True)
            emp_snr = 10.0 * np.log10(
                np.maximum(p_sig_cur, 1e-12) / np.maximum(p_noise, 1e-12)
            )
            if not np.allclose(emp_snr, snr_db, atol=2.0):
                raise AssertionError(
                    f"SNR label mismatch: expected {snr_db.mean():.2f}dB, "
                    f"empirical {emp_snr.mean():.2f}dB"
                )

    # ─── global phase rotation ─────────────────────────────────────────────
    if phase_ok:
        phi = rng.uniform(-np.pi, np.pi, size=X.shape[:-1])
        rot = np.exp(1j * phi)  # (...,)

        # rotate input
        X *= rot[..., None]  # broadcast over freq bins

        # rotate label amplitude
        amp = (Y[..., 0] + 1j * Y[..., 1]) * rot
        Y[..., 0] = amp.real
        Y[..., 1] = amp.imag

    # ─── global occurrence-time shift ──────────────────────────────────────
    if time_ok:
        X, dt = time_shift(X, rng)  # uses true freqs
        Y[..., 2] += dt

    if tilt_ok:
        X = psd_tilt(X, rng)

    return X, Y


def phase_rotate(x, rng):
    phi = rng.uniform(0.0, 2 * np.pi, size=x.shape[:-1])
    rot = np.exp(1j * phi)[..., None]
    return x * rot, phi.astype(np.float32)


def psd_tilt(x, rng, alpha_std=0.05):
    freqs = _FREQS_DS.astype(np.float32, copy=False)
    alpha = rng.normal(scale=alpha_std, size=x.shape[:-1])
    tilt = (freqs / 200.0) ** alpha[..., None]
    return x * tilt


# ────────────────── internal helpers for cache / FD access ──────────────────


def _ensure_fd(rec: dict) -> np.ndarray:
    """Cache a whitened spectrum on first access."""
    if "fd" in rec:
        return rec["fd"]
    with np.load(rec["npz_path"]) as npz:
        inv, whts, _ = extract_glitch(npz)
    fd = to_fd(whts)
    if USE_LOG_FREQ_GRID:
        fd = _interp_to_grid_complex(fd, src_freqs=_FREQS_NATIVE, dst_freqs=_FREQS_DS)
        inv = _interp_to_grid_real(inv, src_freqs=_FREQS_NATIVE, dst_freqs=_FREQS_DS)
    rec.update(
        {
            "fd": fd.astype(np.complex64, copy=False),
            "invasd": inv.astype(np.float32, copy=False),
        }
    )
    return rec["fd"]


class GlitchDataset(torch.utils.data.Dataset):
    """Load disjoint train, validation, calibration or test events on CPU.

    Training can stream new augmentations or materialize replacement draws.
    Evaluation always uses the original events in catalogue order. Optionally
    include class indices and physical detector context for each returned row.
    """

    def __init__(
        self,
        datadir: str,
        ifos: Sequence[str],
        glitches,
        distributions,
        dist_amp,
        tr_size: int,
        te_size: int,
        device,
        noise=True,
        aug_phase=True,
        aug_time=True,
        split="train",
        outtype="complex",
        target_kind: str = "full",
        cache_prefix="antiglitch_cvnn_dataset_clean",
        seed=0,
        materialize: bool = False,
        materialize_train: bool | None = None,
        materialize_test: bool | None = None,
        materialize_chunk: int = 8192,
        return_k: bool = False,
        return_detector_ctx: bool = False,
        eval_split: str = "validation",
        rescale_amp: bool = False,
        rebuild_cache: bool = False,
    ):
        self.eval_split = eval_split if split == "train" else split
        if self.eval_split not in ("validation", "calibration", "test"):
            raise ValueError(f"Unknown evaluation split {self.eval_split!r}")
        if outtype == "time" and USE_LOG_FREQ_GRID:
            raise ValueError("Time-domain inputs require the native linear FFT grid")
        if tr_size <= 0 or te_size <= 0:
            raise ValueError("Both split sizes must be positive")
        self.rescale_amp = bool(rescale_amp)
        self.rebuild_cache = rebuild_cache
        assert target_kind in ("full", "param5"), (
            "target_kind must be 'full' or 'param5'"
        )
        self.materialize_train = (
            bool(materialize)
            if materialize_train is None
            else bool(materialize_train)
        )
        self.materialize_test = (
            bool(materialize) if materialize_test is None else bool(materialize_test)
        )
        self.materialize = (
            self.materialize_train if split == "train" else self.materialize_test
        )
        self.materialize_chunk = int(materialize_chunk)
        self.requested_tr = int(tr_size)
        self.requested_te = int(te_size)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.device = device
        self.noise, self.ap, self.at = noise, aug_phase, aug_time
        self.split = split
        self.out = outtype
        self.target_kind = target_kind
        self.return_k = bool(return_k)
        self.return_detector_ctx = bool(return_detector_ctx)
        self.datadir = datadir
        self.ifos = ifos
        self.glitches = glitches
        self._detector_to_id = {str(ifo): int(i) for i, ifo in enumerate(self.ifos)}
        self.manifest_hash = ""
        self._events = {}
        self.train_ids, self.test_ids = self._ensure_splits(tr_size, te_size)
        tag = (f"{cache_prefix}_v{DATA_CACHE_VERSION}_{self.manifest_hash[:16]}_"
               f"{_FREQ_GRID_KIND}_{outtype}_{target_kind}_seed{seed}")
        self.tc = os.path.join(datadir, f"{tag}_train{tr_size}.npz")
        self.sc = os.path.join(datadir, f"{tag}_{self.eval_split}{te_size}.npz")

        self._ensure_cache(self.tc, self.train_ids)  # create if missing
        self._load_train_arrays()
        # Never draw amplitudes from the caller's full catalogue.
        amp = np.hypot(self.Y_tr[:, 0], self.Y_tr[:, 1])
        self.dist_amp = {key: amp[self.K_tr == i] for i, key in enumerate(_IDX2KEY)}
        if (
            not hasattr(self, "D_tr")
            or not hasattr(self, "P_tr")
            or not hasattr(self, "A_tr")
        ):
            self.D_tr = np.asarray(
                [self._detector_to_id.get(str(ifo), 0) for ifo in self.I_tr],
                dtype=np.int16,
            )
            self.P_tr = np.zeros((len(self.I_tr), 4), dtype=np.float32)
            self.A_tr = np.stack(
                [_antenna_proxy_for_ifo(str(ifo)) for ifo in self.I_tr],
                axis=0,
            ).astype(np.float32)

        self._ensure_scalers()

        if split != "train":
            self._ensure_cache(self.sc, self.test_ids)

        # Decide whether to stream-augment (default) or use a fully
        # materialised cache that already contains the requested sample count.
        if self.materialize:
            if split == "train":
                with np.load(self.tc) as t:
                    ids_hash = (
                        t["ids_hash"]
                        if "ids_hash" in t.files
                        else _hash_ids(self.train_ids)
                    )
                srcX, srcY, srcK, srcI = self.X_tr, self.Y_tr, self.K_tr, self.I_tr
                srcD, srcP, srcA = self.D_tr, self.P_tr, self.A_tr
                target_size = self.requested_tr
                logger.info(
                    "Base events available: %d. Materializing %d augmented train samples (replacement) -> %s",
                    len(srcX),
                    target_size,
                    os.path.basename(self._materialized_path("train", target_size)),
                )
            else:
                with np.load(self.sc) as t:
                    ids_hash = (
                        t["ids_hash"]
                        if "ids_hash" in t.files
                        else _hash_ids(self.test_ids)
                    )
                    srcX, srcY, srcK, srcI = (
                        t["x_arr"],
                        t["y_arr"],
                        t["k_arr"],
                        t["i_arr"],
                    )
                    srcD, srcP, srcA = self._detector_arrays_from_loaded(t, srcI)
                target_size = min(self.requested_te, len(srcX))  # never oversample val
                logger.info(
                    "Materializing test split to %d samples (requested=%d, base=%d)",
                    target_size,
                    self.requested_te,
                    len(srcX),
                )

            mat_sig = inspect.signature(self._ensure_materialized_cache).parameters
            extra_kwargs = {}
            if "D_src" in mat_sig:
                extra_kwargs["D_src"] = srcD
            if "P_src" in mat_sig:
                extra_kwargs["P_src"] = srcP
            if "A_src" in mat_sig:
                extra_kwargs["A_src"] = srcA
            mat_path = self._ensure_materialized_cache(
                split,
                target_size,
                srcX,
                srcY,
                srcK,
                srcI,
                ids_hash,
                **extra_kwargs,
            )
        fn = mat_path if self.materialize else self.tc if split == "train" else self.sc
        with np.load(fn) as tmp:
            self.X_raw, self.Y_raw = tmp["x_arr"], tmp["y_arr"]
            self.k_raw, self.i_raw = tmp["k_arr"], tmp["i_arr"]
            self.det_id_raw, self.det_psd_stats_raw, self.det_antenna_raw = (
                self._detector_arrays_from_loaded(tmp, self.i_raw)
            )
            self.size = len(self.X_raw)
            self.Y_materialized = tmp["y_scaled"] if self.materialize else None
            ids = self.train_ids if split == "train" else self.test_ids
            self._source_idx = tmp.get("source_idx", np.arange(self.size) % len(ids))
            if len(self._source_idx) != self.size or np.any((self._source_idx < 0) | (self._source_idx >= len(ids))):
                raise ValueError(f"Invalid event mapping in {fn}")

        events = [self._events.get(row, (str(row), str(row))) for row in ids.tolist()]
        self.event_ids, self.group_ids = np.asarray(events)[self._source_idx].T
        if self.return_detector_ctx:
            self._invasd = np.stack([
                self.glitches[i][k][n]["invasd"] for i, k, n in ids.tolist()
            ]).astype(np.float32)

        # ---- pre-compute scaled targets to avoid work in __getitem__ ------
        self.Y_scaled = (
            self.Y_materialized
            if self.materialize
            else self._scale_Y(self.Y_raw.copy())
        )
        if split == "train" and os.getenv("ANTIGLITCH_ENABLE_TB") == "1":
            self._tb_dump_target_hists(self._scale_Y(self.Y_tr.copy()))

    @staticmethod
    def _log_transform(Y: np.ndarray) -> np.ndarray:
        Y = Y.copy()
        Y[..., 0] = np.log1p(Y[..., 0])
        Y[..., 4:] = np.log1p(Y[..., 4:])
        return Y

    @staticmethod
    def _is_phase_index(idx: int) -> bool:
        return idx == 1

    def _preprocess_targets(self, Y: np.ndarray) -> np.ndarray:
        """
        Convert raw target columns (amp_r, amp_i, t, f0, gbw, snr, residual)
        into the requested representation for scaling/learning.

        Note: for `target_kind="full"`, the residual channel is copied from the
        PE label. Under train-time augmentation (especially AWGN), that residual
        is no longer physically consistent with the augmented input, so it is
        masked in `_scale_Y` for training samples.
        """
        if self.target_kind == "full":
            return self._log_transform(_cart2polar_amp(Y))

        # target_kind == "param5": [log_amp, phase, log_f0, log_gamma, t0]
        Yp = _cart2polar_amp(Y)
        log_amp = np.log1p(Yp[..., 0])
        phase = Yp[..., 1]
        log_f0 = np.log1p(np.clip(Yp[..., 3], a_min=0.0, a_max=None))
        log_gamma = np.log1p(np.clip(Yp[..., 4], a_min=0.0, a_max=None))
        t0 = Yp[..., 2]
        return np.stack((log_amp, phase, log_f0, log_gamma, t0), axis=-1)

    def _tb_dump_target_hists(self, Y_scaled):
        """Import TensorBoard only when explicitly enabled."""
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("TensorBoard is unavailable. Skipping target histograms.")
            return
        wr = SummaryWriter(str(Path(self.tc).with_suffix("")))  # runs next to cache
        names = ("A", "phi", "t", "f0", "gbw", "snr", "residual")
        if Y_scaled.shape[-1] == 5:
            names = ("logA", "phi", "log_f0", "log_gamma", "t0")
        for k in range(Y_scaled.shape[-1]):
            vals = np.asarray(Y_scaled[..., k])
            finite = np.isfinite(vals)
            if not np.any(finite):
                continue
            wr.add_histogram(f"dataset/{names[k]}", vals[finite], global_step=0)
        wr.close()

    # ──────────────────────── cache constructors ───────────────────────────
    def _ensure_splits(self, tr_size: int, te_size: int):
        """Deduplicate strain first, keeping transitive four-second overlaps together."""
        parents, sources, windows, events = {}, {}, [], {}
        digest = hashlib.sha256()

        def root(event):
            while parents[event] != event:
                parents[event] = parents[parents[event]]
                event = parents[event]
            return event

        def join(a, b):
            a, b = root(a), root(b)
            parents[max(a, b)] = min(a, b)

        for ifo in sorted(self.ifos):
            for key, bucket in sorted(self.glitches[ifo].items()):
                for num, rec in sorted(bucket.items()):
                    ident = (ifo, key, num)
                    if "event" not in rec:
                        rec["event"] = hashlib.sha256(_ensure_fd(rec).tobytes()).hexdigest()
                    event = rec["event"]
                    parents.setdefault(event, event)
                    events.setdefault(event, ident)
                    source, gps = rec.get("source"), rec.get("gps")
                    if source:
                        join(event, sources.setdefault(source, event))
                    if gps is not None:
                        if not np.isfinite(gps):
                            raise ValueError(f"Invalid GPS time for {ident}")
                        windows.append((gps, event))
                    fields = (ident, event, rec.get("psd_hash"), source, gps, rec["snip"].inf)
                    digest.update(json.dumps(fields, sort_keys=True, default=str).encode())

        # A coincident astrophysical signal may appear in multiple detectors.
        windows.sort()
        for (t1, a), (t2, b) in zip(windows, windows[1:]):
            if t2 - t1 < 4.0:
                join(a, b)
        groups = defaultdict(list)
        for event, ident in sorted(events.items()):
            self._events[ident] = (event, root(event))
            groups[root(event)].append(ident)

        # SHA-256 order gives a fixed pseudorandom assignment across optimizer seeds.
        ordered = sorted(groups)
        if len(ordered) < 4:
            raise ValueError("At least four independent event groups are required")
        n = max(1, round(len(ordered) / 10))
        partitions = {
            "train": ordered[:-3*n],
            "validation": ordered[-3*n:-2*n],
            "calibration": ordered[-2*n:-n],
            "test": ordered[-n:],
        }
        digest.update(json.dumps((partitions, tr_size, te_size)).encode())
        self.manifest_hash = digest.hexdigest()

        def ids(name, limit):
            rows = [row for group in partitions[name] for row in groups[group]]
            return np.array(rows[:limit], dtype=[("ifo", "U2"), ("key", "U16"), ("num", "<i4")])

        return ids("train", tr_size), ids(self.eval_split, te_size)

    def _ensure_cache(self, fname: str, ids):
        """
        Build an NPZ cache with provided snippet identifiers if `fname` is absent.

        The cache stores:
            x_arr : (N, 513) complex64 raw FD spectra
            y_arr : (N,   7) float32 raw targets (cartesian amp)
        """
        ids_hash = _hash_ids(ids)

        rebuild = self.rebuild_cache and (fname != self.tc or self.split == "train")
        if os.path.exists(fname) and not rebuild:
            try:
                with np.load(fname) as t:
                    version = (
                        int(t["cache_version"]) if "cache_version" in t.files else 0
                    )
                    grid = (
                        str(t["grid"].item())
                        if "grid" in t.files
                        else "linear"  # legacy caches were linear-only
                    )
                    ids_match = "ids_hash" in t.files and t["ids_hash"] == ids_hash
                    if (
                        ids_match
                        and str(t["manifest_hash"]) == self.manifest_hash
                        and version == DATA_CACHE_VERSION
                        and grid == _FREQ_GRID_KIND
                    ):
                        return
            except Exception as err:
                logger.warning(
                    "Cache %s unreadable (%s) - rebuilding",
                    os.path.basename(fname),
                    err,
                )
            logger.info(
                "Cache %s exists but split/grid/version changed – rebuilding",
                os.path.basename(fname),
            )

        N = len(ids)
        X = np.empty((N, 513), np.complex64)
        Y = np.empty((N, 7), np.float32)
        key_idx_map = {k: i for i, k in enumerate(sorted(list(label_map.values())))}

        K = np.empty(N, np.int16)  # class index
        I = np.empty(N, dtype="U2")  # IFO as 2-char string
        D = np.empty(N, np.int16)  # detector id
        P = np.empty((N, 4), np.float32)  # compact PSD stats
        A = np.empty((N, 2), np.float32)  # antenna-pattern proxy

        for i, rec_id in enumerate(ids):
            ifo = rec_id["ifo"]
            key = rec_id["key"]
            num = int(rec_id["num"])
            rec = self.glitches[ifo][key][num]
            fd = _ensure_fd(rec)
            X[i] = fd
            inf = rec["snip"].inf
            Y[i] = (
                inf["amp_r"],
                inf["amp_i"],
                inf["time"],
                inf["f0"],
                inf["gbw"],
                inf["snr"],
                inf["residual"],
            )
            K[i] = key_idx_map[key]
            I[i] = ifo
            D[i] = int(self._detector_to_id.get(str(ifo), 0))
            P[i] = _psd_stats_from_invasd(rec.get("invasd"))
            A[i] = _antenna_proxy_for_ifo(str(ifo))

        _save_cache(
            fname,
            ids=ids,
            manifest_hash=self.manifest_hash,
            x_arr=X,
            y_arr=Y,
            k_arr=K,
            i_arr=I,
            det_id_arr=D,
            det_psd_stats_arr=P,
            det_antenna_arr=A,
            ids_hash=ids_hash,
            cache_version=DATA_CACHE_VERSION,
            grid=_FREQ_GRID_KIND,
        )
        logger.info("Built new cache %s  (N=%d)", os.path.basename(fname), N)

    # ----------------------- materialised caches ---------------------------
    def _materialized_path(self, split: str, size: int) -> str:
        """
        Return filename for fully materialised (pre-augmented) split.
        """
        base = Path(self.tc if split == "train" else self.sc).stem
        return str(Path(self.datadir) / f"{base}_mat{size}.npz")

    def _ensure_materialized_cache(
        self,
        split: str,
        target_size: int,
        X_src,
        Y_src,
        K_src,
        I_src,
        ids_hash,
        D_src=None,
        P_src=None,
        A_src=None,
    ):
        """
        Build (or load) a cache where *all* augmentations have been baked in.

        This lets us oversample a tiny catalogue to an arbitrarily large
        dataset exactly once, then train with fast, deterministic loads.
        """
        if target_size <= 0:
            raise ValueError("Materialised dataset needs target_size > 0")

        path = self._materialized_path(split, target_size)
        cfg = {
            "version": MAT_CACHE_VERSION,
            "manifest_hash": self.manifest_hash,
            "scaler_cfg": self.scalers.get("_cfg"),
            "chunk": self.materialize_chunk,
            "split": split,
            "target_size": int(target_size),
            "ids_hash": int(ids_hash),
            "out": self.out,
            "target_kind": self.target_kind,
            "grid": _FREQ_GRID_KIND,
            "noise": bool(self.noise),
            "aug_phase": bool(self.ap),
            "aug_time": bool(self.at),
            "seed": int(self.seed),
            "_cfg": self._scaler_config(),
        }

        if os.path.exists(path) and not self.rebuild_cache:
            with np.load(path, allow_pickle=True) as t:
                meta = t["meta"].item() if "meta" in t.files else {}
                if meta == cfg and "source_idx" in t.files:
                    return path
            logger.info(
                "Materialised cache %s exists but config changed – rebuilding",
                os.path.basename(path),
            )

        logger.info(
            "Materialising %s split to %d samples (chunk=%d) …",
            split,
            target_size,
            self.materialize_chunk,
        )

        rng = np.random.default_rng(self.seed if split == "train" else self.seed + 17)
        chunk = max(1, self.materialize_chunk)
        N = target_size
        target_dim = 5 if self.target_kind == "param5" else 7
        out_X_dtype = np.float32 if self.out == "time" else np.complex64
        out_shape = (N, 2 * (X_src.shape[-1] - 1) if self.out == "time" else X_src.shape[-1])
        X_out = np.empty(out_shape, dtype=out_X_dtype)
        Y_raw_out = np.empty((N, Y_src.shape[-1]), dtype=np.float32)
        Y_scaled_out = np.empty((N, target_dim), dtype=np.float32)
        K_out = np.empty(N, dtype=K_src.dtype)
        I_out = np.empty(N, dtype=I_src.dtype)
        D_out = np.empty(N, dtype=np.int16)
        P_out = np.empty((N, 4), dtype=np.float32)
        A_out = np.empty((N, 2), dtype=np.float32)

        # Keep original event indices instead of copying 513-bin PSDs for every draw.
        source_idx = rng.integers(len(X_src), size=N) if split == "train" else np.arange(N)
        cursor = 0
        while cursor < N:
            n = min(chunk, N - cursor)
            idx = source_idx[cursor : cursor + n]
            Xb = X_src[idx]
            Yb = Y_src[idx]
            Kb = K_src[idx]
            Ib = I_src[idx]
            if D_src is not None and len(D_src) == len(X_src):
                Db = np.asarray(D_src, dtype=np.int16)[idx]
            else:
                Db = np.asarray(
                    [self._detector_to_id.get(str(ifo), 0) for ifo in Ib],
                    dtype=np.int16,
                )
            if P_src is not None and len(P_src) == len(X_src):
                Pb = np.asarray(P_src, dtype=np.float32)[idx]
            else:
                Pb = np.zeros((n, 4), dtype=np.float32)
            if A_src is not None and len(A_src) == len(X_src):
                Ab = np.asarray(A_src, dtype=np.float32)[idx]
            else:
                Ab = np.stack(
                    [_antenna_proxy_for_ifo(str(ifo)) for ifo in Ib], axis=0
                ).astype(np.float32)

            Xa, Ya = self._prepare_sample(Xb, Yb, Kb, Ib, rng)
            Ys = self._scale_Y(Ya.copy())

            X_out[cursor : cursor + n] = Xa.astype(out_X_dtype, copy=False)
            Y_raw_out[cursor : cursor + n] = Ya.astype(np.float32, copy=False)
            Y_scaled_out[cursor : cursor + n] = Ys.astype(np.float32, copy=False)
            K_out[cursor : cursor + n] = Kb
            I_out[cursor : cursor + n] = Ib
            D_out[cursor : cursor + n] = Db
            P_out[cursor : cursor + n] = Pb
            A_out[cursor : cursor + n] = Ab
            cursor += n

        _save_cache(
            path,
            source_idx=source_idx,
            x_arr=X_out,
            y_arr=Y_raw_out,
            y_scaled=Y_scaled_out,
            k_arr=K_out,
            i_arr=I_out,
            det_id_arr=D_out,
            det_psd_stats_arr=P_out,
            det_antenna_arr=A_out,
            meta=cfg,
        )
        logger.info("Built materialised cache %s  (N=%d)", os.path.basename(path), N)
        return path

    def _load_train_arrays(self):
        """Load the train cache used for scaler statistics generation."""
        with np.load(self.tc) as t:
            self.X_tr, self.Y_tr = t["x_arr"], t["y_arr"]
            self.K_tr, self.I_tr = t["k_arr"], t["i_arr"]
            self.D_tr, self.P_tr, self.A_tr = self._detector_arrays_from_loaded(t, self.I_tr)

    def _detector_arrays_from_loaded(
        self, npz_obj, ifo_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "det_id_arr" in npz_obj.files:
            det_id = np.asarray(npz_obj["det_id_arr"], dtype=np.int16)
        else:
            det_id = np.asarray(
                [self._detector_to_id.get(str(ifo), 0) for ifo in ifo_arr],
                dtype=np.int16,
            )
        if "det_psd_stats_arr" in npz_obj.files:
            det_psd_stats = np.asarray(npz_obj["det_psd_stats_arr"], dtype=np.float32)
        else:
            det_psd_stats = np.zeros((len(ifo_arr), 4), dtype=np.float32)
        if "det_antenna_arr" in npz_obj.files:
            det_antenna = np.asarray(npz_obj["det_antenna_arr"], dtype=np.float32)
        else:
            det_antenna = np.stack(
                [_antenna_proxy_for_ifo(str(ifo)) for ifo in ifo_arr], axis=0
            ).astype(np.float32)
        return det_id, det_psd_stats, det_antenna

    def _scaler_config(self):
        """Configuration fingerprint so cached scalers match augmentation setup."""
        return {
            "noise": bool(self.noise),
            "aug_phase": bool(self.ap),
            "aug_time": bool(self.at),
            "outtype": self.out,
            "target_kind": self.target_kind,
            "cache_version": DATA_CACHE_VERSION,
            "freq_grid": _FREQ_GRID_KIND,
            "rescale_amp": self.rescale_amp,
        }

    def _scaler_aug_cfg(self) -> dict[str, bool]:
        return {
            "noise": bool(self.noise),
            "aug_phase": bool(self.ap),
            "aug_time": bool(self.at),
        }

    def _scaler_metadata(self, ids_hash: int, scaler_cfg: dict[str, bool]) -> dict:
        return {
            "scaler_cfg": dict(scaler_cfg),
            "grid": _FREQ_GRID_KIND,
            "outtype": self.out,
            "target_kind": self.target_kind,
            "ids_hash": int(ids_hash),
            "cache_version": int(DATA_CACHE_VERSION),
            "source_split": "train",
        }

    # ---------------------------- scalers -----------------------------------
    def _ensure_scalers(self):
        """
        Compute (or reuse) feature/target scalers and stash them in
        `self.scalers`.

        Single source of truth: the TRAIN cache (`self.tc`) scaler blob.
        For `split="test"`, we only load scalers from `self.tc`; test init
        never writes train scalers back to disk.
        """

        def _extract_scaler_cfg(s: dict) -> dict[str, bool] | None:
            cfg = s.get("scaler_cfg", s.get("_cfg"))
            if isinstance(cfg, dict):
                return {k: bool(cfg.get(k, False)) for k in ("noise", "aug_phase", "aug_time")}
            return None

        def _with_scaler_metadata(
            s: dict, ids_hash: int, scaler_cfg: dict[str, bool] | None = None
        ) -> dict:
            out = dict(s)
            cfg = scaler_cfg if scaler_cfg is not None else _extract_scaler_cfg(out)
            if cfg is None:
                cfg = self._scaler_aug_cfg()
            out.update(self._scaler_metadata(ids_hash, cfg))
            # Keep legacy key for compatibility with older tooling.
            out["_cfg"] = {
                **cfg,
                "rescale_amp": out.get("_cfg", {}).get("rescale_amp", getattr(self, "rescale_amp", False)),
                "outtype": self.out,
                "target_kind": self.target_kind,
                "cache_version": int(DATA_CACHE_VERSION),
                "freq_grid": _FREQ_GRID_KIND,
            }
            return out

        def _needs_rebuild(s, train_ids_hash: int, require_scaler_cfg_match: bool):
            if not isinstance(s, dict):
                return True

            metadata_ok = (
                str(s.get("grid", "")) == _FREQ_GRID_KIND
                and str(s.get("outtype", "")) == self.out
                and str(s.get("target_kind", "")) == self.target_kind
                and int(s.get("cache_version", -1)) == int(DATA_CACHE_VERSION)
                and int(s.get("ids_hash", -1)) == int(train_ids_hash)
                and str(s.get("source_split", "train")) == "train"
            )
            if not metadata_ok:
                return True

            y_stats = s.get("Y")
            if not isinstance(y_stats, (list, tuple)):
                return True
            expected_y_dim = 5 if self.target_kind == "param5" else 7
            if len(y_stats) != expected_y_dim:
                return True
            if not isinstance(y_stats[1], (list, tuple)) or tuple(y_stats[1]) != (0.0, 1.0):
                return True
            for pair in y_stats:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    return True
                mu, sigma = float(pair[0]), float(pair[1])
                if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0.0:
                    return True

            scaler_cfg = _extract_scaler_cfg(s)
            if scaler_cfg is None:
                return True
            if require_scaler_cfg_match and (
                scaler_cfg != self._scaler_aug_cfg()
                or s.get("_cfg", {}).get("rescale_amp", False) != getattr(self, "rescale_amp", False)
            ):
                return True

            def _check_pair(name: str) -> bool:
                if name not in s:
                    return False
                mu, sigma = s[name]
                mu_a = np.asarray(mu)
                sigma_a = np.asarray(sigma)
                if mu_a.shape != sigma_a.shape:
                    return False
                if np.any(~np.isfinite(mu_a)) or np.any(~np.isfinite(sigma_a)):
                    return False
                if np.any(sigma_a <= 0.0):
                    return False
                return True

            if self.out == "complex":
                if not (_check_pair("X_real") and _check_pair("X_imag")):
                    return True
                (mr, sr), (mi, si) = s["X_real"], s["X_imag"]
                return np.any(mr) or np.any(mi) or not np.array_equal(sr, si)
            if self.out == "polar":
                return not (_check_pair("X_mag") and _check_pair("X_ang"))
            if self.out == "time":
                return not _check_pair("X_td")
            return True

        ids_hash = _hash_ids(self.train_ids)
        require_scaler_cfg_match = self.split == "train"
        with np.load(self.tc, allow_pickle=True) as t:
            cached_scalers = t["scalers"].item() if "scalers" in t.files else None
            if cached_scalers is not None and not _needs_rebuild(
                cached_scalers,
                ids_hash,
                require_scaler_cfg_match=require_scaler_cfg_match,
            ):
                self.scalers = _with_scaler_metadata(cached_scalers, ids_hash)
                logger.debug("Loaded scalers from existing cache – rebuild skipped")
                return

            X_full = t["x_arr"]
            Y_raw_full = t["y_arr"].copy()
            K_full = t["k_arr"]
            I_full = t["i_arr"]
            D_full, P_full, A_full = self._detector_arrays_from_loaded(t, I_full)

        if self.out == "complex":
            # A common real scale commutes with any frequency-dependent phase ramp.
            rms = np.sqrt(np.mean(np.abs(X_full).astype(np.float64)**2, axis=0) / 2)
            rms[rms == 0] = 1.0
            pair = (np.zeros_like(rms, dtype=np.float32), rms.astype(np.float32))
            scalers = {"X_real": pair, "X_imag": pair, "Y": []}
        elif self.out == "polar":
            log_once("scale_Xpolar", "Input X: polar |A|/∠A per-bin μ/σ")
            if np.iscomplexobj(X_full):
                mag = np.abs(X_full)
                ang = np.angle(X_full)
            elif X_full.shape[-1] == 2:
                mag = X_full[..., 0]
                ang = X_full[..., 1]
            else:
                half = X_full.shape[-1] // 2
                mag = X_full[..., :half]
                ang = X_full[..., half:]
            μmag = mag.mean(axis=0)
            σmag = mag.std(axis=0)
            σmag[σmag == 0] = 1.0
            μang = ang.mean(axis=0)
            σang = ang.std(axis=0)
            σang[σang == 0] = 1.0
            scalers = {
                "X_mag": (μmag.astype(np.float32), σmag.astype(np.float32)),
                "X_ang": (μang.astype(np.float32), σang.astype(np.float32)),
                "Y": [],
            }
        else:
            log_once("scale_Xtd", "Input X: using time-domain format (via irfft)")
            Xtd = irfft(X_full)
            μ, σ = Xtd.mean(), Xtd.std() or 1.0
            scalers = {"X_td": (μ, σ), "Y": []}

        # target stats (already preprocessed per target_kind)
        Y_full = self._preprocess_targets(Y_raw_full.copy())
        for k in range(Y_full.shape[-1]):
            col = Y_full[:, k]
            if self._is_phase_index(k):  # leave phase unscaled
                scalers["Y"].append((0.0, 1.0))
                continue
            scalers["Y"].append((float(col.mean()), float(col.std() or 1.0)))

        # Independent uniform time jitter contributes dt_max²/3 to the variance.
        if self.at:
            time_idx = 4 if self.target_kind == "param5" else 2
            col = Y_full[:, time_idx]
            scalers["Y"][time_idx] = (float(col.mean()), float(np.sqrt(col.var() + _DT_MAX**2 / 3)))

        scalers = _with_scaler_metadata(
            scalers,
            ids_hash,
            scaler_cfg=self._scaler_aug_cfg(),
        )
        if self.target_kind == "full" and (self.noise or self.ap or self.at or getattr(self, "rescale_amp", False)):
            scalers["Y"][6] = (0.0, 1.0)
            scalers["full_residual_policy"] = "ignore_when_augmented"

        if self.split != "train":
            # Never overwrite train cache scalers when initialising test/val datasets.
            logger.warning(
                "Train scaler blob missing/incompatible; recomputed scalers in-memory for test split (train cache not modified)."
            )
            self.scalers = scalers
            return

        # persist
        _save_cache(
            self.tc,
            ids=self.train_ids,
            manifest_hash=self.manifest_hash,
            x_arr=X_full,
            y_arr=Y_raw_full,
            k_arr=K_full,
            i_arr=I_full,
            det_id_arr=D_full,
            det_psd_stats_arr=P_full,
            det_antenna_arr=A_full,
            scalers=scalers,
            ids_hash=ids_hash,
            cache_version=DATA_CACHE_VERSION,
            grid=_FREQ_GRID_KIND,
        )
        self.scalers = scalers

    # -------------------------- target scaling -----------------------------
    def _scale_Y(self, Y):
        Y_proc = self._preprocess_targets(Y)
        if (
            self.target_kind == "full"
            and self.split == "train"
            and (self.noise or self.ap or self.at or getattr(self, "rescale_amp", False))
            and Y_proc.shape[-1] > 6
        ):
            # Residual target is stale after augmentation; mark as NaN so
            # downstream losses can ignore it.
            Y_proc[..., 6] = np.nan
            if self.noise or getattr(self, "rescale_amp", False):
                # Added-noise power in dB is a different quantity from the PE SNR.
                Y_proc[..., 5] = np.nan
        for k in range(Y_proc.shape[-1]):
            if self._is_phase_index(k):
                continue
            μ, σ = self.scalers["Y"][k]
            Y_proc[..., k] = (Y_proc[..., k] - μ) / σ
        return Y_proc

    # ─────────────────────——— PyTorch dataset API ————————————————
    def __len__(self) -> int:
        return self.size

    def _detector_ctx_at(self, idx: int) -> dict[str, torch.Tensor]:
        inv = self._invasd[self._source_idx[idx]]
        log_psd = -2 * np.log(np.clip(inv, 1e-4, 1e4))
        return {
            "detector_id": torch.as_tensor(self.det_id_raw[idx], dtype=torch.long),
            "psd_stats": torch.as_tensor(self.det_psd_stats_raw[idx], dtype=torch.float32),
            "antenna": torch.as_tensor(self.det_antenna_raw[idx], dtype=torch.float32),
            "log_psd": torch.as_tensor(log_psd, dtype=torch.float32),
            "invasd": torch.as_tensor(inv, dtype=torch.float32),
        }

    def _prepare_sample(self, x, y, k, ifo, rng):
        """Apply the same augmentation and feature scaling to one or many spectra."""
        if self.split == "train":
            x, y = augsample(
                x, y, rng, k, self.dist_amp, ifo=ifo, noise_ok=self.noise,
                phase_ok=self.ap, time_ok=self.at, rescale_amp=self.rescale_amp,
            )
        if self.out == "complex":
            # Both quadratures have the same scale and zero mean.
            x = x / self.scalers["X_real"][1]
        elif self.out == "polar":
            mu_mag, std_mag = self.scalers["X_mag"]
            mu_ang, std_ang = self.scalers["X_ang"]
            mag = (np.abs(x) - mu_mag) / std_mag
            angle = (np.angle(x) - mu_ang) / std_ang
            x = mag * np.exp(1j * angle)
        else:
            mu, std = self.scalers["X_td"]
            x = (irfft(x) - mu) / std
        return x, y

    def __getitem__(self, idx: int):
        x, y = self.X_raw[idx], self.Y_scaled[idx]
        if not self.materialize:
            x, raw = self._prepare_sample(x, self.Y_raw[idx], self.k_raw[idx], self.i_raw[idx], self.rng)
            if self.split == "train":
                y = self._scale_Y(raw)
        dtype = torch.float32 if self.out == "time" else torch.complex64
        sample = (torch.as_tensor(x, dtype=dtype), torch.as_tensor(y, dtype=torch.float32))
        if self.return_k:
            sample += (torch.as_tensor(int(self.k_raw[idx]), dtype=torch.long),)
        if self.return_detector_ctx:
            sample += (self._detector_ctx_at(idx),)
        return sample

    def __getitems__(self, idxs):
        """
        Compatibility batch accessor. Returns a *list* of (X, Y) pairs so
        PyTorch's default collation stacks them correctly. This avoids the
        double-collation issue when DataLoader calls `dataset[batch_indices]`.
        """
        idxs_arr = np.asarray(idxs).ravel()
        return [self.__getitem__(int(i)) for i in idxs_arr]

    # --------------------------- public helpers ----------------------------
    def get_freqs(self) -> np.ndarray:
        """
        Return a copy of the frequency grid (Hz) used for FD snippets.
        Useful for physics-informed losses that need the exact FD bin centres.
        """
        return _FREQS_DS.copy()

    def get_target_scalers(self):
        """Return the target scaler list [(mean, std), ...]."""
        return self.scalers["Y"]

    def get_feature_scalers(self):
        """
        Return feature scalers for complex FD inputs:
            {"real": (mu_r, sigma_r), "imag": (mu_i, sigma_i)}
        """
        if self.out != "complex":
            raise ValueError("Feature scalers are only defined for complex outtype.")
        return {"real": self.scalers["X_real"], "imag": self.scalers["X_imag"]}

    def get_freq_features(self, kind: str = "log") -> np.ndarray:
        """
        Return a normalised frequency feature vector aligned with FD bins.
        kind:
          - "linear": f normalised to zero mean / unit std
          - "log": log(f + eps) normalised likewise (emphasises low frequencies)
        """
        freqs = self.get_freqs()
        if kind == "log":
            eps = 1e-3
            feat = np.log(freqs + eps)
        else:
            feat = freqs
        feat = (feat - feat.mean()) / (feat.std() + 1e-8)
        return feat.astype(np.float32)


# --------------------------------------------------------------------------
# Module-level helpers for physics-informed training
def unscale_targets_tensor(
    y_scaled: torch.Tensor,
    scalers: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    target_kind: str = "param5",
) -> torch.Tensor:
    """
    Invert standardisation + log transforms applied to targets.

    Parameters
    ----------
    y_scaled : (B, D) tensor in scaled space
    scalers  : list/tuple of (mean, std) pairs for each target dim
    target_kind : "param5" or "full"

    Returns
    -------
    y_phys : (B, D) tensor of physical parameters
    """
    if y_scaled.shape[-1] != len(scalers):
        raise ValueError(
            f"Scaler length {len(scalers)} does not match target dim {y_scaled.shape[-1]}"
        )
    device = y_scaled.device
    dtype = y_scaled.dtype
    mu = torch.as_tensor([m for m, _ in scalers], device=device, dtype=dtype)
    sigma = torch.as_tensor([s for _, s in scalers], device=device, dtype=dtype)
    y_unstd = y_scaled * sigma + mu
    # Phase is already in radians, including when reading legacy metadata.
    y_unstd[..., 1] = y_scaled[..., 1]

    if target_kind == "param5":
        y_phys = y_unstd.clone()
        # [log_amp, phase, log_f0, log_gamma, t0]
        y_phys[..., 0] = torch.expm1(y_unstd[..., 0])
        y_phys[..., 2] = torch.expm1(y_unstd[..., 2])
        y_phys[..., 3] = torch.expm1(y_unstd[..., 3])
        return y_phys

    if target_kind == "full":
        y_phys = y_unstd.clone()
        # full target ordering after _log_transform(_cart2polar_amp):
        # [log_amp, phase, t, f0, log_gbw, log_snr, log_residual, ...]
        if y_phys.shape[-1] > 0:
            y_phys[..., 0] = torch.expm1(y_unstd[..., 0])
        if y_phys.shape[-1] > 4:
            y_phys[..., 4] = torch.expm1(y_unstd[..., 4])
        if y_phys.shape[-1] > 5:
            y_phys[..., 5] = torch.expm1(y_unstd[..., 5])
        if y_phys.shape[-1] > 6:
            y_phys[..., 6] = torch.expm1(y_unstd[..., 6])
        return y_phys

    raise ValueError(f"Unsupported target_kind '{target_kind}' for unscale_targets_tensor")


def inverse_feature_scaling_tensor(
    x_scaled: torch.Tensor,
    feature_scalers: dict,
) -> torch.Tensor:
    """
    Undo per-bin mean/std scaling applied to complex FD inputs.

    Parameters
    ----------
    x_scaled : complex tensor of shape (B, F) or (B, 1, F)
    feature_scalers : {"real": (mu_r, std_r), "imag": (mu_i, std_i)}

    Returns
    -------
    x_phys : complex tensor with the same shape as `x_scaled`
    """
    if "real" not in feature_scalers or "imag" not in feature_scalers:
        raise ValueError("feature_scalers must contain 'real' and 'imag' entries")

    mu_r, std_r = feature_scalers["real"]
    mu_i, std_i = feature_scalers["imag"]

    def _to_torch(arr):
        return torch.as_tensor(arr, device=x_scaled.device, dtype=x_scaled.real.dtype)

    mu_r_t = _to_torch(mu_r)
    std_r_t = _to_torch(std_r)
    mu_i_t = _to_torch(mu_i)
    std_i_t = _to_torch(std_i)

    if x_scaled.dim() == 1:
        x_scaled = x_scaled.unsqueeze(0)
    if x_scaled.dim() == 2:
        mu_r_t = mu_r_t.unsqueeze(0)
        std_r_t = std_r_t.unsqueeze(0)
        mu_i_t = mu_i_t.unsqueeze(0)
        std_i_t = std_i_t.unsqueeze(0)
    elif x_scaled.dim() == 3:
        mu_r_t = mu_r_t.unsqueeze(0).unsqueeze(0)
        std_r_t = std_r_t.unsqueeze(0).unsqueeze(0)
        mu_i_t = mu_i_t.unsqueeze(0).unsqueeze(0)
        std_i_t = std_i_t.unsqueeze(0).unsqueeze(0)
    else:
        raise ValueError(f"Expected x_scaled with 1-3 dims, got {x_scaled.shape}")

    phys_real = x_scaled.real * std_r_t + mu_r_t
    phys_imag = x_scaled.imag * std_i_t + mu_i_t
    return torch.complex(phys_real, phys_imag)
