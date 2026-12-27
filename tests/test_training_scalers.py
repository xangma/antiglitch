import numpy as np

from antiglitch.cvnn import catalogue


def _make_ids() -> np.ndarray:
    ids = np.empty(2, dtype=[("ifo", "U2"), ("key", "U16"), ("num", "<i4")])
    ids[0] = ("H1", "blip", 1)
    ids[1] = ("L1", "koi", 2)
    return ids


def _build_scalers(
    bins: int,
    scaler_cfg: dict[str, bool],
    ids_hash: int,
) -> dict:
    return {
        "X_real": (np.zeros(bins, dtype=np.float32), np.ones(bins, dtype=np.float32)),
        "X_imag": (np.zeros(bins, dtype=np.float32), np.ones(bins, dtype=np.float32)),
        "Y": [(0.0, 1.0)] * 5,
        "scaler_cfg": dict(scaler_cfg),
        "grid": catalogue._FREQ_GRID_KIND,
        "outtype": "complex",
        "target_kind": "param5",
        "ids_hash": int(ids_hash),
        "cache_version": int(catalogue.DATA_CACHE_VERSION),
        "source_split": "train",
        "_cfg": {
            **dict(scaler_cfg),
            "outtype": "complex",
            "target_kind": "param5",
            "cache_version": int(catalogue.DATA_CACHE_VERSION),
            "freq_grid": catalogue._FREQ_GRID_KIND,
        },
    }


def _make_ds_stub(cache: str, ids: np.ndarray, split: str, noise: bool, ap: bool, at: bool):
    ds = object.__new__(catalogue.GlitchDataset)
    ds.tc = cache
    ds.train_ids = ids
    ds.out = "complex"
    ds.noise = noise
    ds.ap = ap
    ds.at = at
    ds.target_kind = "param5"
    ds.split = split
    return ds


def test_ensure_scalers_reuses_valid_cached_scalers(tmp_path, monkeypatch):
    bins = 513
    ids = _make_ids()
    cache = tmp_path / "train_cache.npz"

    x_arr = (np.ones((2, bins)) + 1j * np.ones((2, bins))).astype(np.complex64)
    y_arr = np.zeros((2, 7), dtype=np.float32)
    k_arr = np.array([0, 1], dtype=np.int16)
    i_arr = np.array(["H1", "L1"], dtype="U2")
    scaler_cfg = {"noise": True, "aug_phase": True, "aug_time": True}
    ids_hash = int(catalogue._hash_ids(ids))
    scalers = _build_scalers(bins, scaler_cfg=scaler_cfg, ids_hash=ids_hash)

    np.savez(
        cache,
        x_arr=x_arr,
        y_arr=y_arr,
        k_arr=k_arr,
        i_arr=i_arr,
        scalers=scalers,
        ids_hash=ids_hash,
        cache_version=catalogue.DATA_CACHE_VERSION,
        grid=catalogue._FREQ_GRID_KIND,
    )

    ds = _make_ds_stub(str(cache), ids, split="train", noise=True, ap=True, at=True)

    def _unexpected_savez(*_args, **_kwargs):
        raise AssertionError("Scaler cache should be reused; rebuild/write was not expected")

    monkeypatch.setattr(catalogue.np, "savez", _unexpected_savez)
    catalogue.GlitchDataset._ensure_scalers(ds)

    assert "Y" in ds.scalers
    assert len(ds.scalers["Y"]) == 5
    assert ds.scalers["scaler_cfg"] == scaler_cfg
    assert ds.scalers["source_split"] == "train"
    assert int(ds.scalers["ids_hash"]) == ids_hash


def test_test_split_reuses_train_scalers_even_when_aug_flags_differ(tmp_path, monkeypatch):
    bins = 513
    ids = _make_ids()
    cache = tmp_path / "train_cache.npz"

    x_arr = (np.ones((2, bins)) + 1j * np.ones((2, bins))).astype(np.complex64)
    y_arr = np.zeros((2, 7), dtype=np.float32)
    k_arr = np.array([0, 1], dtype=np.int16)
    i_arr = np.array(["H1", "L1"], dtype="U2")
    train_cfg = {"noise": True, "aug_phase": True, "aug_time": True}
    ids_hash = int(catalogue._hash_ids(ids))
    scalers = _build_scalers(bins, scaler_cfg=train_cfg, ids_hash=ids_hash)

    np.savez(
        cache,
        x_arr=x_arr,
        y_arr=y_arr,
        k_arr=k_arr,
        i_arr=i_arr,
        scalers=scalers,
        ids_hash=ids_hash,
        cache_version=catalogue.DATA_CACHE_VERSION,
        grid=catalogue._FREQ_GRID_KIND,
    )

    ds_train = _make_ds_stub(str(cache), ids, split="train", noise=True, ap=True, at=True)
    catalogue.GlitchDataset._ensure_scalers(ds_train)

    ds_test = _make_ds_stub(str(cache), ids, split="test", noise=False, ap=False, at=False)

    def _unexpected_savez(*_args, **_kwargs):
        raise AssertionError("Test split must not overwrite train scalers")

    monkeypatch.setattr(catalogue.np, "savez", _unexpected_savez)
    catalogue.GlitchDataset._ensure_scalers(ds_test)

    assert ds_test.scalers["source_split"] == "train"
    assert ds_test.scalers["scaler_cfg"] == train_cfg
    assert int(ds_test.scalers["ids_hash"]) == ids_hash

    for k in (0, 2, 3, 4):
        m_tr, s_tr = ds_train.scalers["Y"][k]
        m_te, s_te = ds_test.scalers["Y"][k]
        assert float(m_tr) == float(m_te)
        assert float(s_tr) == float(s_te)
