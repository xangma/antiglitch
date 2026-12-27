import os
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


class TinyDataset(Dataset):
    """Deterministic tiny dataset for fast CPU tests."""

    def __init__(self, length: int = 8, input_dim: int = 4, target_kind: str = "param5"):
        self.length = length
        self.input_dim = input_dim
        self.target_kind = target_kind

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        gen = torch.Generator().manual_seed(idx)
        x = torch.randn(self.input_dim, generator=gen, dtype=torch.float32)
        if self.target_kind == "param5":
            y = torch.randn(5, generator=gen, dtype=torch.float32)
        else:
            # 7 targets matching targetFields in schema.py
            y = torch.randn(7, generator=gen, dtype=torch.float32)
        return x, y


class TinyModelParam5(nn.Module):
    """Small MLP that outputs 5 parameters for param5 loss mode."""

    def __init__(self, input_dim: int = 4, hidden: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1).float()
        return self.net(x)


class TinyModelFull(nn.Module):
    """Small MLP that outputs 13 parameters (matching full glitch head)."""

    def __init__(self, input_dim: int = 4, hidden: int = 8, output_dim: int = 13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1).float()
        return self.net(x)


@pytest.fixture()
def device_cpu():
    return torch.device("cpu")


@pytest.fixture()
def tiny_dataset_param5():
    return TinyDataset(target_kind="param5")


@pytest.fixture()
def tiny_dataset_full():
    return TinyDataset(target_kind="full")


@pytest.fixture()
def train_loader_param5(tiny_dataset_param5):
    return DataLoader(tiny_dataset_param5, batch_size=2, shuffle=False)


@pytest.fixture()
def train_loader_full(tiny_dataset_full):
    return DataLoader(tiny_dataset_full, batch_size=2, shuffle=False)


@pytest.fixture()
def dummy_model_param5():
    return TinyModelParam5()


@pytest.fixture()
def dummy_model_full():
    return TinyModelFull()


class StubSummaryWriter:
    """
    Lightweight SummaryWriter stub that records scalars/histograms and
    creates a placeholder event file on disk so tests can assert existence.
    """

    def __init__(self, log_dir: str | os.PathLike[str]):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.scalars: list[tuple[str, float, int | None]] = []
        self.hist_tags: list[str] = []
        self.closed = False
        self.event_file = self.log_dir / "events.tfevents.stub"
        self.event_file.write_text("stub")

    def add_scalar(self, tag, scalar_value, global_step=None, *args, **kwargs):
        try:
            val = float(scalar_value)
        except Exception:
            val = float(torch.as_tensor(scalar_value).item())
        self.scalars.append((tag, val, global_step))

    def add_histogram(self, tag, values, global_step=None, *args, **kwargs):
        self.hist_tags.append(tag)

    def flush(self):
        return None

    def close(self):
        self.closed = True


@pytest.fixture()
def summary_writer_stub(monkeypatch):
    # Patch both torch.utils.tensorboard and trainer import to avoid real TB dependency
    monkeypatch.setattr("torch.utils.tensorboard.SummaryWriter", StubSummaryWriter)
    monkeypatch.setattr("antiglitch.cvnn.es.trainer.SummaryWriter", StubSummaryWriter)
    return StubSummaryWriter


@pytest.fixture()
def raw_catalogue(tmp_path):
    """Synthetic four-second snippets with one duplicate and chained GPS overlaps."""
    import json
    import pickle
    import numpy as np

    root = tmp_path / "data"
    root.mkdir()
    labels, metadata = {}, {}
    for i in range(21):
        data = np.random.default_rng(max(i, 1)).normal(size=32768).astype(np.float32)
        psd = np.full(8193, i + 1.0)
        psd[4097:] = 1e-10
        np.savez(root / f"H1-blip-{i:04d}.npz", data=data, psd=psd)
        gps = 2.5 * i if i < 4 else 10.0 * i
        metadata["H1", "blip", i] = (np.float64(gps), np.str_(f"gspy{i}"))
        row = dict(ifo="H1", ml_label="Blip", num=i, f0=100+i, gbw=1.2, time=0.001,
                   amp_r=-10-i, amp_i=(-1)**i * 0.01, snr=12.0, residual=1.0)
        for key, value in row.items():
            labels.setdefault(key, {})[str(i)] = value
    (root / "all_PE_v3.json").write_text(json.dumps(labels))
    (root / "key2gspy.pkl").write_bytes(pickle.dumps(metadata))
    return root


@pytest.fixture
def baseline_catalogue(raw_catalogue, monkeypatch):
    """Baseline and sweep commands launch subprocesses that need the same fixture."""
    monkeypatch.setenv("ANTIGLITCH_DATADIR", str(raw_catalogue))
