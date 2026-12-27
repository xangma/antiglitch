from pathlib import Path

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer


def test_logging_noop_smoke(tmp_path, dummy_model_param5, train_loader_param5):
    cfg = ESConfig(
        population_size=2,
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
        log_dir=str(tmp_path / "logs"),
        enable_tensorboard=False,
        log_backend="none",
        target_kind="param5",
        use_physics_residual=False,
    )
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    trainer.train()
    assert trainer.writer is None
