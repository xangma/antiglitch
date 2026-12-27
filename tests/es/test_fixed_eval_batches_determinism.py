from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer


class _DeterministicDataset(Dataset):
    def __init__(self, n: int = 24, in_dim: int = 8) -> None:
        self.n = int(n)
        self.in_dim = int(in_dim)
        self.i_raw = np.asarray([f"id_{i:04d}" for i in range(self.n)], dtype=object)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        g = torch.Generator().manual_seed(int(idx) + 17)
        x = torch.randn(self.in_dim, generator=g, dtype=torch.float32)
        y = torch.randn(5, generator=g, dtype=torch.float32)
        return x, y


class _TinyParam5Model(nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def _build_trainer(tmp_path: Path, seed: int, *, fixed_eval_batches: bool, generations: int = 1):
    ds = _DeterministicDataset()
    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )
    cfg = ESConfig(
        population_size=8,
        rank=2,
        generations=int(generations),
        eval_batches_per_member=2,
        eval_batches_per_member_val=1,
        log_interval=1,
        val_interval=2,
        noise_scale=0.05,
        learning_rate=0.03,
        use_adam=False,
        device="cpu",
        noise_device="cpu",
        target_kind="param5",
        use_physics_residual=False,
        seed=int(seed),
        fixed_eval_batches=bool(fixed_eval_batches),
        log_backend="none",
        log_dir=str(tmp_path / f"logs_s{seed}"),
        ckpt_path=str(tmp_path / f"ckpt_s{seed}.pt"),
    )
    model = _TinyParam5Model()
    return EggrollESTrainer(model, loader, None, cfg, Path(cfg.log_dir))


def test_fixed_eval_batches_hash_is_seed_deterministic(tmp_path):
    trainer_a = _build_trainer(tmp_path, seed=123, fixed_eval_batches=True)
    trainer_b = _build_trainer(tmp_path, seed=123, fixed_eval_batches=True)
    trainer_c = _build_trainer(tmp_path, seed=124, fixed_eval_batches=True)

    assert trainer_a.eval_batches_hash
    assert trainer_b.eval_batches_hash
    assert trainer_a.eval_batches_hash == trainer_b.eval_batches_hash
    assert trainer_a.eval_batches_n == trainer_b.eval_batches_n
    assert trainer_a.eval_batches_size == trainer_b.eval_batches_size
    assert trainer_a._fixed_eval_batches_meta[2]["ids_hash"] == trainer_b._fixed_eval_batches_meta[2]["ids_hash"]

    # Different seed should (very likely) produce a different fixed selection/hash.
    assert trainer_c.eval_batches_hash
    assert trainer_c.eval_batches_hash != trainer_a.eval_batches_hash


def test_fixed_eval_batches_smoke_training_records_hash_and_nonflat_fit(tmp_path):
    trainer = _build_trainer(
        tmp_path,
        seed=321,
        fixed_eval_batches=True,
        generations=2,
    )
    trainer.train()
    diag = dict(trainer.last_gen_fit_diag)
    assert diag.get("fixed_eval_batches", 0) == 1
    assert isinstance(diag.get("eval_batches_hash"), str)
    fit_std = float(diag.get("raw_fit_std", 0.0))
    assert fit_std > 0.0
