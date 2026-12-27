import gc
import warnings
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.losses import compute_loss
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es import loaders


class _CpuOnlyParam5Dataset(Dataset):
    def __init__(self, n: int = 16, x_dim: int = 4):
        self.n = int(n)
        self.x_dim = int(x_dim)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        g = torch.Generator().manual_seed(int(idx) + 11)
        x = torch.randn(self.x_dim, generator=g, dtype=torch.float32)
        y = torch.randn(5, generator=g, dtype=torch.float32)
        return x, y


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_workers_no_cuda_ipc_warning_and_device_transfer(
    tmp_path: Path,
    dummy_model_param5,
    capfd,
):
    baseline_mem = torch.cuda.memory_allocated()
    ds = _CpuOnlyParam5Dataset(n=16, x_dim=4)
    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=False,
    )
    cfg = ESConfig(
        population_size=2,
        generations=1,
        eval_batches_per_member=1,
        eval_batches_per_member_val=0,
        train_batch_size=4,
        num_workers=2,
        device="cuda",
        noise_device="cuda",
        model_name="param_encoder",
        target_kind="param5",
        use_physics_residual=False,
        enable_tensorboard=False,
        ckpt_path=str(tmp_path / "gpu_safe_ckpt.pt"),
        log_dir=str(tmp_path / "tb"),
        seed=123,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        trainer = EggrollESTrainer(
            dummy_model_param5,
            loader,
            val_loader=None,
            config=cfg,
            log_path=Path(cfg.log_dir),
        )
        trainer.train()
        batch = next(iter(loader))
        xb, yb, kb = trainer._unpack_batch(batch)
        assert kb is None
        assert xb.device.type == "cuda"
        assert yb.device.type == "cuda"
        del xb, yb, kb
        del trainer
        del loader
        del ds
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    stderr = capfd.readouterr().err
    msg_list = [str(w.message) for w in rec]
    assert not any("CudaIPCTypes" in m for m in msg_list)
    assert "CudaIPCTypes" not in stderr
    assert torch.cuda.memory_allocated() <= baseline_mem + (128 * 1024 * 1024)


def test_unpack_batch_device_transfer_and_backward_cpu(
    tmp_path: Path,
    dummy_model_param5,
    train_loader_param5,
):
    cfg = ESConfig(
        population_size=2,
        generations=1,
        eval_batches_per_member=1,
        eval_batches_per_member_val=0,
        train_batch_size=2,
        num_workers=0,
        device="cpu",
        noise_device="cpu",
        target_kind="param5",
        use_physics_residual=False,
        enable_tensorboard=False,
        ckpt_path=str(tmp_path / "cpu_unpack_ckpt.pt"),
        log_dir=str(tmp_path / "tb"),
    )
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    batch = next(iter(train_loader_param5))
    xb, yb, kb = trainer._unpack_batch(batch)
    assert kb is None
    assert xb.device.type == "cpu"
    assert yb.device.type == "cpu"
    pred = trainer._model_forward(xb)
    loss = compute_loss(pred, yb, "param5")
    assert torch.isfinite(loss).item()
    trainer.model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in trainer.model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads)


def test_make_dataloaders_cuda_workers_pin_memory_auto(monkeypatch):
    def fake_get_data(datadir):
        return [], [], ["H1"], ["k"], [1.0]

    class FakeGlitchDataset(Dataset):
        def __init__(self, *args, split="train", **kwargs):
            self.split = split
            self.length = 6 if split == "train" else 3

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            g = torch.Generator().manual_seed(idx + (0 if self.split == "train" else 100))
            return torch.randn(4, generator=g), torch.randn(5, generator=g)

    monkeypatch.setattr(loaders, "get_data", fake_get_data)
    monkeypatch.setattr(loaders, "GlitchDataset", FakeGlitchDataset)

    tr, va = loaders.make_dataloaders(
        device=torch.device("cuda"),
        batch_size=2,
        num_workers=2,
        materialize=False,
        outtype="complex",
        target_kind="param5",
        seed=123,
    )
    assert tr.pin_memory is True
    assert va.pin_memory is True
    assert tr.persistent_workers is False
    assert va.persistent_workers is False
