import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from antiglitch.cvnn.es import loaders
from antiglitch.utils import extract_glitch


class _ToyDataset(Dataset):
    def __init__(self, length=4, dim=3, target_dim=5):
        self.length = length
        self.dim = dim
        self.target_dim = target_dim

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(idx + 1)
        return torch.randn(self.dim, generator=gen), torch.randn(self.target_dim, generator=gen)


def test_infinite_loader_cycles():
    ds = _ToyDataset(length=2)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    it = loaders.infinite_loader(loader)
    batches = [next(it)[0] for _ in range(3)]
    assert torch.allclose(batches[0], batches[2])


def test_sample_shared_batches_on_device(device_cpu):
    ds = _ToyDataset(length=4)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    it = loaders.infinite_loader(loader)
    batches = loaders.sample_shared_batches(it, num_batches=2, device=device_cpu)
    assert len(batches) == 2
    xb, yb = batches[0]
    assert xb.device.type == "cpu" and yb.device.type == "cpu"
    assert xb.shape[0] == 2


def test_dim_labels_prefers_schema_names():
    labels = loaders._dim_labels(4)
    assert labels[:4] == ["MODA", "PHI", "DT", "F0"]


def test_make_dataloaders_with_stubbed_dataset(monkeypatch, device_cpu, tmp_path):
    calls = {}

    def fake_get_data(datadir):
        calls["get_data"] = True
        return [], [], ["H1"], ["k"], [1.0]

    class FakeGlitchDataset(Dataset):
        def __init__(self, *args, split="train", **kwargs):
            self.split = split
            self.length = 6 if split == "train" else 3
            self.target_kind = kwargs.get("target_kind", "full")
            calls[f"{split}_seed"] = kwargs.get("seed")
            calls[f"{split}_materialize"] = kwargs.get("materialize")
            calls[f"{split}_materialize_train"] = kwargs.get("materialize_train")
            calls[f"{split}_materialize_test"] = kwargs.get("materialize_test")
            calls[f"{split}_materialize_chunk"] = kwargs.get("materialize_chunk")
            calls[f"{split}_return_detector_ctx"] = kwargs.get("return_detector_ctx")
            calls[f"{split}_noise"] = kwargs.get("noise")
            calls[f"{split}_aug_phase"] = kwargs.get("aug_phase")
            calls[f"{split}_aug_time"] = kwargs.get("aug_time")

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(idx + (0 if self.split == "train" else 100))
            x = torch.randn(4, generator=gen)
            tgt_dim = 5 if self.target_kind == "param5" else 7
            y = torch.randn(tgt_dim, generator=gen)
            return x, y

    monkeypatch.setattr(loaders, "get_data", fake_get_data)
    monkeypatch.setattr(loaders, "GlitchDataset", FakeGlitchDataset)

    train_loader, val_loader = loaders.make_dataloaders(
        device=device_cpu,
        batch_size=4,
        num_workers=0,
        materialize=False,
        materialize_train=True,
        materialize_test=False,
        materialize_chunk=16,
        outtype="complex",
        target_kind="full",
        rebuild_caches=False,
        seed=123,
        return_detector_ctx=True,
        train_noise_aug=False,
        train_aug_phase=False,
        train_aug_time=True,
    )
    assert calls.get("get_data") is True
    assert isinstance(train_loader, DataLoader)
    assert isinstance(val_loader, DataLoader)
    assert train_loader.worker_init_fn is loaders.seed_worker_rng
    assert val_loader.worker_init_fn is loaders.seed_worker_rng
    assert calls["train_seed"] == 123
    assert calls["validation_seed"] == 123
    assert calls["train_materialize"] is True
    assert calls["validation_materialize"] is False
    assert calls["train_materialize_train"] is True
    assert calls["train_materialize_test"] is False
    assert calls["validation_materialize_train"] is True
    assert calls["validation_materialize_test"] is False
    assert calls["train_materialize_chunk"] == 16
    assert calls["validation_materialize_chunk"] == 16
    assert calls["train_return_detector_ctx"] is True
    assert calls["validation_return_detector_ctx"] is True
    assert calls["train_noise"] is False
    assert calls["train_aug_phase"] is False
    assert calls["train_aug_time"] is True
    assert calls["validation_noise"] is False
    assert calls["validation_aug_phase"] is False
    assert calls["validation_aug_time"] is False
    xb, yb = next(iter(train_loader))
    assert xb.shape[0] <= 4
    assert yb.shape[-1] == 7


def test_extract_glitch_clips_psd_floor(tmp_path):
    n = 4 * 8192
    psd = np.ones(5000, dtype=np.float64)
    psd[:32] = 0.0
    data = np.random.default_rng(123).normal(size=n).astype(np.float64)
    p = tmp_path / "sample.npz"
    np.savez(p, psd=psd, data=data)

    with np.load(p) as npz:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            inv_ds, whts, whts_long = extract_glitch(npz)

    msgs = [str(w.message).lower() for w in rec]
    assert not any("divide by zero" in m for m in msgs)
    assert np.isfinite(inv_ds).all()
    assert np.isfinite(whts).all()
    assert np.isfinite(whts_long).all()
    assert inv_ds.shape == (513,)
    assert whts.shape == (1024,)


def test_eval_loaders_share_training_preprocessing_without_removing_unrelated_caches(raw_catalogue):
    unrelated = raw_catalogue / "other_cvnn_dataset_train1.npz"
    unrelated.write_bytes(b"unrelated")
    for split in ("validation", "calibration", "test"):
        train, evaluation = loaders.make_dataloaders(
            "cpu", 4, 0, datadir=raw_catalogue, eval_split=split,
            target_kind="param5", seed=42, rebuild_caches=(split == "calibration"),
        )
        t, e = train.dataset, evaluation.dataset
        assert e.split == split
        assert e.manifest_hash == t.manifest_hash
        assert e.get_target_scalers() == t.get_target_scalers()
        for name, pair in t.get_feature_scalers().items():
            np.testing.assert_array_equal(e.get_feature_scalers()[name], pair)
        assert next(iter(evaluation))[-1]["invasd"].shape == (len(e), 513)
    assert unrelated.read_bytes() == b"unrelated"
