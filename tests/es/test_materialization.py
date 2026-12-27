from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from antiglitch.cvnn.catalogue import GlitchDataset


def _patch_glitchdataset_minimal(monkeypatch, *, patch_materialized_cache: bool = True):
    dt = np.dtype([("ifo", "U2"), ("key", "U16"), ("num", "<i4")])
    train_ids = np.array([("H1", "k", i) for i in range(7)], dtype=dt)
    test_ids = np.array([("H1", "k", i) for i in range(7, 10)], dtype=dt)

    def _ensure_splits(self, tr_size, te_size):
        _ = tr_size, te_size
        return train_ids, test_ids

    def _ensure_cache(self, fname, ids):
        n = len(ids)
        x_arr = np.ones((n, 513), dtype=np.complex64)
        y_arr = np.ones((n, 7), dtype=np.float32)
        k_arr = np.zeros((n,), dtype=np.int16)
        i_arr = np.array(["H1"] * n, dtype="<U2")
        np.savez(
            fname,
            x_arr=x_arr,
            y_arr=y_arr,
            k_arr=k_arr,
            i_arr=i_arr,
            ids_hash=np.int64(123),
        )

    def _load_train_arrays(self):
        with np.load(self.tc, allow_pickle=False) as t:
            self.X_tr = t["x_arr"]
            self.Y_tr = t["y_arr"]
            self.K_tr = t["k_arr"]
            self.I_tr = t["i_arr"]

    def _ensure_scalers(self):
        zeros = np.zeros((513,), dtype=np.float32)
        ones = np.ones((513,), dtype=np.float32)
        self.scalers = {"X_real": (zeros, ones), "X_imag": (zeros, ones)}
        self.y_scalers = [(0.0, 1.0)] * 7

    def _scale_Y(self, y):
        return np.asarray(y, dtype=np.float32)

    def _tb_dump_target_hists(self, _y):
        return None

    def _ensure_materialized_cache(
        self,
        split,
        target_size,
        X_src,
        Y_src,
        K_src,
        I_src,
        ids_hash,
    ):
        _ = split, X_src, Y_src, K_src, I_src, ids_hash
        p = self._materialized_path(split, target_size)
        x_arr = np.ones((target_size, 513), dtype=np.complex64)
        y_arr = np.ones((target_size, 7), dtype=np.float32)
        y_scaled = np.ones((target_size, 7), dtype=np.float32)
        k_arr = np.zeros((target_size,), dtype=np.int16)
        i_arr = np.array(["H1"] * target_size, dtype="<U2")
        np.savez(
            p,
            x_arr=x_arr,
            y_arr=y_arr,
            y_scaled=y_scaled,
            k_arr=k_arr,
            i_arr=i_arr,
            meta={},
        )
        return p

    monkeypatch.setattr(GlitchDataset, "_ensure_splits", _ensure_splits)
    monkeypatch.setattr(GlitchDataset, "_ensure_cache", _ensure_cache)
    monkeypatch.setattr(GlitchDataset, "_load_train_arrays", _load_train_arrays)
    monkeypatch.setattr(GlitchDataset, "_ensure_scalers", _ensure_scalers)
    monkeypatch.setattr(GlitchDataset, "_scale_Y", _scale_Y)
    monkeypatch.setattr(GlitchDataset, "_tb_dump_target_hists", _tb_dump_target_hists)
    if patch_materialized_cache:
        monkeypatch.setattr(
            GlitchDataset, "_ensure_materialized_cache", _ensure_materialized_cache
        )
    else:
        import antiglitch.cvnn.catalogue as catalogue

        monkeypatch.setattr(
            catalogue,
            "augsample",
            lambda X, Y, rng, K, dist_amp, **kwargs: (X, Y),
        )


def _mk_dataset(tmp_path, *, split: str, materialize_train: bool, materialize_test: bool):
    return GlitchDataset(
        datadir=str(tmp_path),
        ifos=["H1"],
        glitches={"H1": {"k": [0]}},
        distributions={},
        dist_amp=[1.0],
        tr_size=20,
        te_size=10,
        device=torch.device("cpu"),
        noise=True,
        aug_phase=True,
        aug_time=True,
        split=split,
        outtype="complex",
        target_kind="full",
        seed=123,
        materialize=False,
        materialize_train=materialize_train,
        materialize_test=materialize_test,
        materialize_chunk=8,
    )


def test_materialize_train_hits_requested_count(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO")
    _patch_glitchdataset_minimal(monkeypatch)
    ds = _mk_dataset(
        tmp_path,
        split="train",
        materialize_train=True,
        materialize_test=False,
    )
    assert len(ds) == 20
    joined = "\n".join(r.message for r in caplog.records)
    assert "Materializing 20 augmented train samples" in joined


def test_materialize_train_off_caps_to_base(monkeypatch, tmp_path):
    _patch_glitchdataset_minimal(monkeypatch)
    ds = _mk_dataset(
        tmp_path,
        split="train",
        materialize_train=False,
        materialize_test=False,
    )
    assert len(ds) == 7


def test_materialize_test_caps_to_base(monkeypatch, tmp_path):
    _patch_glitchdataset_minimal(monkeypatch)
    ds = _mk_dataset(
        tmp_path,
        split="test",
        materialize_train=True,
        materialize_test=True,
    )
    assert len(ds) == 3


def test_materialized_cache_reused_on_rerun(monkeypatch, tmp_path):
    _patch_glitchdataset_minimal(monkeypatch, patch_materialized_cache=False)
    ds1 = _mk_dataset(
        tmp_path,
        split="train",
        materialize_train=True,
        materialize_test=False,
    )
    mat_path = ds1._materialized_path("train", 20)
    assert len(ds1) == 20
    mtime1 = np.int64(np.asarray([Path(mat_path).stat().st_mtime_ns])[0])
    ds2 = _mk_dataset(
        tmp_path,
        split="train",
        materialize_train=True,
        materialize_test=False,
    )
    assert len(ds2) == 20
    mtime2 = np.int64(np.asarray([Path(mat_path).stat().st_mtime_ns])[0])
    assert mtime2 == mtime1


def test_catalogue_splits_cache_phase_and_whitening(raw_catalogue):
    import json
    from itertools import combinations
    from antiglitch.cvnn.catalogue import get_data, inverse_feature_scaling_tensor, unscale_targets_tensor
    from antiglitch.utils import extract_glitch, to_fd

    def build(split, *, seed=123, materialize=False):
        distributions, glitches, ifos, _, amp = get_data(raw_catalogue)
        return GlitchDataset(
            raw_catalogue, ifos, glitches, distributions, amp, 40, 30, "cpu",
            split=split, seed=seed, materialize=materialize, materialize_chunk=1,
            target_kind="param5", return_detector_ctx=True,
            noise=False, aug_phase=False, aug_time=False,
        )

    train, val, cal, test = datasets = [
        build(s) for s in ("train", "validation", "calibration", "test")
    ]
    assert len({d.manifest_hash for d in datasets}) == 1
    assert sum(len(d) for d in datasets) == 20
    assert sum(len(set(d.group_ids)) for d in datasets) == 18
    for a, b in combinations(datasets, 2):
        assert set(a.event_ids).isdisjoint(b.event_ids)
        assert set(a.group_ids).isdisjoint(b.group_ids)
    np.testing.assert_array_equal(train.event_ids, build("train", seed=77).event_ids)
    np.testing.assert_array_equal(val.event_ids, build("validation", materialize=True).event_ids)
    np.testing.assert_allclose(train.dist_amp["blip"], np.hypot(*train.Y_raw[:, :2].T))
    np.testing.assert_array_equal(train.get_freqs(), 8 * np.arange(513))

    (mu, real), (mu_i, imag) = train.get_feature_scalers().values()
    assert not mu.any() and not mu_i.any()
    np.testing.assert_array_equal(real, imag)
    cold, warm = train, build("train")
    np.testing.assert_array_equal(cold._invasd, warm._invasd)
    materialized = build("train", materialize=True)
    source = dict(zip(train.event_ids, train.train_ids["num"]))
    for j, event in enumerate(materialized.event_ids):
        num = source[event]
        with np.load(raw_catalogue / f"H1-blip-{num:04d}.npz") as raw:
            inv, crop, _ = extract_glitch(raw)
        x, y, ctx = materialized[j]
        np.testing.assert_allclose(ctx["invasd"], inv, rtol=1e-6)
        recovered = inverse_feature_scaling_tensor(x, materialized.get_feature_scalers())
        np.testing.assert_allclose(recovered[0], to_fd(crop), atol=1e-6)
        phys = unscale_targets_tensor(y, materialized.get_target_scalers())
        np.testing.assert_allclose(phys[0], np.hypot(10 + num, 0.01), rtol=1e-6)

    # Content fallback keeps duplicates together without the optional GPS map.
    (raw_catalogue / "key2gspy.pkl").unlink()
    fallback = build("train")
    assert fallback.manifest_hash != train.manifest_hash
    assert len(fallback) == 14
    labels = raw_catalogue / "all_PE_v3.json"
    updated = json.loads(labels.read_text())
    updated["f0"]["0"] += 100
    labels.write_text(json.dumps(updated))
    assert build("train").manifest_hash != fallback.manifest_hash


def test_augmentation_keeps_phase_in_radians(raw_catalogue):
    from antiglitch.cvnn.catalogue import get_data, unscale_targets_tensor

    dist, glitches, ifos, _, amp = get_data(raw_catalogue)
    ds = GlitchDataset(raw_catalogue, ifos, glitches, dist, amp, 20, 10, "cpu",
                       target_kind="param5", materialize_train=True)
    scalers = ds.get_target_scalers()
    assert scalers[1] == (0.0, 1.0)
    y = torch.as_tensor(ds.Y_scaled)
    expected = np.arctan2(ds.Y_raw[:, 1], ds.Y_raw[:, 0])
    for phase_scaler in [(0.0, 1.0), (-0.17, 1.89)]:
        legacy = [scalers[0], phase_scaler, *scalers[2:]]
        np.testing.assert_allclose(unscale_targets_tensor(y, legacy)[:, 1], expected, atol=1e-6)


def test_coincident_windows_across_detectors_share_a_group(raw_catalogue):
    from antiglitch.cvnn.catalogue import get_data

    dist, glitches, _, _, amp = get_data(raw_catalogue)
    second = glitches["H1"]["blip"].pop(2)
    glitches["L1"] = {"blip": {2: second}}
    dataset = GlitchDataset(raw_catalogue, ["H1", "L1"], glitches, dist, amp,
                            40, 30, "cpu", split="train", target_kind="param5")
    assert dataset._events["H1", "blip", 3][1] == dataset._events["L1", "blip", 2][1]
