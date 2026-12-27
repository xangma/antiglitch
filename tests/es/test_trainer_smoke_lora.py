import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA


class TinySpecDataset(Dataset):
    """Deterministic tiny dataset for LoRA smoke tests."""

    def __init__(self, length: int = 6, t: int = 16):
        self.length = length
        self.t = t

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(idx)
        # single-channel complex spectrogram (B, T) -> trainer will add channel dim
        re = torch.randn(self.t, generator=gen)
        im = torch.randn(self.t, generator=gen)
        x = torch.complex(re, im)
        y = torch.randn(5, generator=gen)
        return x, y

    # Optional frequency helpers used by trainer/model
    def get_freq_features(self, kind="log"):
        return np.linspace(0.0, 1.0, self.t, dtype=np.float32)


def _cfg(tmp_path):
    return ESConfig(
        population_size=4,
        rank=2,
        generations=1,
        eval_batches_per_member=1,
        eval_batches_per_member_val=0,
        log_interval=1,
        val_interval=10,
        noise_scale=0.01,
        learning_rate=0.05,
        use_adam=False,
        device="cpu",
        noise_device="cpu",
        ckpt_path=str(tmp_path / "ckpt.pt"),
        log_dir=str(tmp_path / "tb"),
        enable_tensorboard=False,
        vectorized_eval=False,
        target_kind="param5",
        use_physics_residual=False,
        use_fast_lora_conv=True,
        model_name="param_encoder_lora",
    )


def test_trainer_smoke_param_encoder_lora(tmp_path):
    ds = TinySpecDataset()
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    model = GlitchParamEncoderLoRA(
        channels=(8,),
        strides=(1,),
        pool_size=1,
        conv_type="conv",
        use_fast_lora_conv=False,
        use_freq_channel=True,
    )
    cfg = _cfg(tmp_path)
    trainer = EggrollESTrainer(
        model,
        loader,
        val_loader=None,
        config=cfg,
        log_path=tmp_path,
    )
    theta_before = trainer.theta.clone()
    trainer.train()
    assert not torch.allclose(trainer.theta, theta_before)
