from pathlib import Path

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer


def test_es_fitness_nonflat_smoke(
    tmp_path, dummy_model_param5, train_loader_param5, summary_writer_stub
):
    cfg = ESConfig(
        population_size=8,
        rank=2,
        generations=1,
        eval_batches_per_member=2,
        eval_batches_per_member_val=0,
        log_interval=1,
        val_interval=10,
        noise_scale=0.05,
        learning_rate=0.05,
        use_adam=False,
        device="cpu",
        noise_device="cpu",
        ckpt_path=str(tmp_path / "ckpt.pt"),
        log_dir=str(tmp_path / "tb"),
        enable_tensorboard=True,
        vectorized_eval=False,
        target_kind="param5",
        use_physics_residual=False,
        seed=123,
    )
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    trainer.train()
    diag = getattr(trainer, "last_gen_fit_diag", {})
    fit_std = float(diag.get("raw_fit_std", 0.0))
    raw_loss_std = float(diag.get("raw_loss_std", 0.0))
    param_sig_std = float(diag.get("param_sig_std", 0.0))
    # Accept either non-flat fitness directly, or at least non-flat raw losses.
    assert (fit_std > 0.0) or (raw_loss_std > 0.0)
    # Member perturbations should produce distinct candidate signatures.
    assert param_sig_std > 0.0
