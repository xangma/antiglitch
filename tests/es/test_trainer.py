from pathlib import Path
from collections import OrderedDict
import torch
import pytest
from torch import nn
from torch.utils.data import DataLoader, Dataset
from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es.noise import sample_low_rank_outer_noise_per_member
from antiglitch.cvnn.es.noise import _params_from_theta
from antiglitch.cvnn.es.losses import amp_from_latent, amp_max_value, param5_output_dim
from antiglitch.cvnn.es.loaders import sample_shared_batches
from antiglitch.cvnn.loggers import RunLogger

try:
    from torch.func import functional_call, vmap  # noqa: F401

    TORCH_FUNC_AVAILABLE = True
except Exception:  # pragma: no cover - guarded by skip
    TORCH_FUNC_AVAILABLE = False


def _small_config(tmp_path, population=4, generations=1, vectorized=False, tb=True):
    return ESConfig(
        population_size=population,
        rank=2,
        generations=generations,
        eval_batches_per_member=1,
        eval_batches_per_member_val=0,
        log_interval=1,
        val_interval=10,
        noise_scale=0.1,
        learning_rate=0.05,
        use_adam=False,
        device="cpu",
        noise_device="cpu",
        ckpt_path=str(tmp_path / "ckpt.pt"),
        log_dir=str(tmp_path / "tb"),
        enable_tensorboard=tb,
        vectorized_eval=vectorized,
        target_kind="param5",
        use_physics_residual=False,
    )


def test_save_and_load_checkpoint_restores_theta(tmp_path, dummy_model_param5, train_loader_param5, summary_writer_stub):
    cfg = _small_config(tmp_path)
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    theta_orig = trainer.theta.clone()
    trainer._save_ckpt(gen=0, best_fitness=1.23, best_val_loss=4.56)
    # perturb state then reload
    trainer.theta += 5.0
    meta_before = [m.numel for m in trainer.meta]
    stats = trainer._load_ckpt(Path(cfg.ckpt_path))
    assert torch.allclose(trainer.theta, theta_orig)
    assert meta_before == [m.numel for m in trainer.meta]
    assert pytest.approx(stats["best_fitness"]) == 1.23
    assert pytest.approx(stats["best_val_loss"]) == 4.56


def test_train_single_generation_updates_theta_and_logs(
    tmp_path, dummy_model_param5, train_loader_param5, summary_writer_stub
):
    cfg = _small_config(tmp_path, population=4, generations=1)
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    theta_before = trainer.theta.clone()
    trainer.train()
    assert not torch.allclose(trainer.theta, theta_before)
    # event file stub created
    assert trainer.writer is not None
    assert hasattr(trainer.writer, "event_file")
    assert trainer.writer.event_file.exists()
    assert trainer.writer.event_file.stat().st_size > 0
    tags = {t for t, _, _ in trainer.writer.scalars}
    assert "debug/gen" in tags
    assert "fit/avg" in tags
    assert "loss/train_mean" in tags


def test_tensorboard_scalars_present_with_stub(
    tmp_path, dummy_model_param5, train_loader_param5, summary_writer_stub
):
    cfg = _small_config(tmp_path, population=4, generations=1)
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    trainer.train()
    tags = {t for t, _, _ in trainer.writer.scalars}
    assert {"debug/gen", "fit/avg", "loss/train_mean"} <= tags


@pytest.mark.skipif(not TORCH_FUNC_AVAILABLE, reason="torch.func not available")
def test_vectorized_eval_returns_fitness_tensor(
    tmp_path, dummy_model_param5, train_loader_param5
):
    cfg = _small_config(tmp_path, population=4, generations=1, vectorized=True, tb=False)
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    loader_iter = trainer._train_iter
    shared_batches = sample_shared_batches(loader_iter, num_batches=1, device=trainer.device)
    A_stack, B_stack = sample_low_rank_outer_noise_per_member(
        trainer.meta, trainer.config.rank, trainer.config.population_size, device=trainer.noise_device
    )
    fit = trainer._evaluate_population_vectorized(A_stack, B_stack, shared_batches, physics_ctx=None)
    assert fit is not None
    assert fit.shape == (trainer.config.population_size,)
    assert torch.isfinite(fit).all()
    assert trainer.vectorized_eval is True
    assert trainer._vectorized_eval_disabled is False


@pytest.mark.skipif(not TORCH_FUNC_AVAILABLE, reason="torch.func not available")
def test_train_with_vectorized_eval_uses_path(
    tmp_path, dummy_model_param5, train_loader_param5, summary_writer_stub, monkeypatch
):
    cfg = _small_config(tmp_path, population=4, generations=1, vectorized=True, tb=True)
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    called = {}
    original = trainer._evaluate_population_vectorized

    def wrapper(A_stack, B_stack, shared_batches, physics_ctx):
        called["count"] = called.get("count", 0) + 1
        return original(A_stack, B_stack, shared_batches, physics_ctx)

    monkeypatch.setattr(trainer, "_evaluate_population_vectorized", wrapper)

    theta_before = trainer.theta.clone()
    trainer.train()
    assert called.get("count", 0) >= 1
    assert not torch.allclose(trainer.theta, theta_before)
    assert trainer._vectorized_eval_disabled is False
    tags = {t for t, _, _ in trainer.writer.scalars}
    assert "debug/gen" in tags


class _TinyComp2Dataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx + 11)
        x = torch.randn(16, generator=g) + 1j * torch.randn(16, generator=g)
        y = torch.zeros(5)
        return x.to(torch.complex64), y.to(torch.float32)


class _TinyComp2Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 12)
        self.head_env = nn.Linear(12, 3)
        self.head_shift = nn.Linear(12, 2)
        self.head_env2 = nn.Linear(12, 3)
        self.head_shift2 = nn.Linear(12, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x if x.dim() == 2 else x.squeeze(1)
        feats = torch.cat([z.real, z.imag], dim=-1).float()
        h = torch.relu(self.fc(feats))
        env1, shift1 = self.head_env(h), self.head_shift(h)
        env2, shift2 = self.head_env2(h), self.head_shift2(h)
        out1 = torch.cat((env1[:, :1], shift1[:, :1], env1[:, 1:3], shift1[:, 1:2]), dim=1)
        out2 = torch.cat((env2[:, :1], shift2[:, :1], env2[:, 1:3], shift2[:, 1:2]), dim=1)
        return torch.cat((out1, out2), dim=1)


def test_comp2_perturbation_changes_theta2_outputs(tmp_path):
    loader = DataLoader(_TinyComp2Dataset(), batch_size=4, shuffle=False)
    cfg = _small_config(tmp_path, population=4, generations=1, tb=False)
    cfg.two_component = True
    cfg.comp2_gating = "none"
    cfg.use_physics_residual = False
    cfg.noise_scale = 0.05
    model = _TinyComp2Model()
    trainer = EggrollESTrainer(
        model,
        loader,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    assert any(n.startswith("head_env2.") for n in trainer._param_names)
    xb, _, _ = trainer._unpack_batch(next(iter(loader)))
    with torch.no_grad():
        y0 = trainer._model_forward(xb)
        A_list, B_list = trainer._sample_member_AB_list(seed=999)
        noise_vec = trainer._outer_noise_flat(A_list, B_list)
        theta_member = trainer.theta + trainer.config.noise_scale * noise_vec
        params = _params_from_theta(theta_member, trainer.meta, trainer._param_names)
        state = OrderedDict(params)
        state.update((name, b.detach()) for name, b in trainer.model.named_buffers())
        y1 = trainer._model_forward(xb, state=state)
    base_dim = param5_output_dim("angle")
    delta_theta2_norm = float((y1[:, base_dim:] - y0[:, base_dim:]).norm().item())
    assert delta_theta2_norm > 0.0
    amp2 = amp_from_latent(y1[:, base_dim])
    assert torch.isfinite(amp2).all()
    sat_frac = float((amp2 >= (amp_max_value() - 1e-3)).float().mean().item())
    assert sat_frac < 1.0


def test_strict_ckpt_load_raises_on_layout_mismatch(
    tmp_path, dummy_model_param5, train_loader_param5
):
    cfg = _small_config(tmp_path, tb=False)
    cfg.strict_ckpt_load = True
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
    )
    trainer._save_ckpt(gen=1, best_fitness=0.0, best_val_loss=0.0)
    ck = torch.load(Path(cfg.ckpt_path), map_location="cpu")
    ck["theta"] = ck["theta"][:-1]
    ck["theta_best"] = ck["theta_best"][:-1]
    bad = tmp_path / "bad_ckpt.pt"
    torch.save(ck, bad)
    with pytest.raises(RuntimeError, match="strict_ckpt_load=1"):
        trainer._load_ckpt(bad, strict=True)
    trainer.logger.finish()


def test_wandb_eval_batches_hash_logged_as_string(
    tmp_path, dummy_model_param5, train_loader_param5
):
    class _WBRun:
        def __init__(self):
            self.logs = []

        def log(self, payload, step=None):
            self.logs.append((dict(payload), step))

        def finish(self):
            return None

    wb = _WBRun()
    logger = RunLogger(backend="wandb", wandb_run=wb, run_name="x", log_dir=str(tmp_path))
    cfg = _small_config(tmp_path, tb=False)
    cfg.fixed_eval_batches = True
    cfg.eval_batches_per_member = 1
    trainer = EggrollESTrainer(
        dummy_model_param5,
        train_loader_param5,
        val_loader=None,
        config=cfg,
        log_path=Path(cfg.log_dir),
        logger=logger,
    )
    hash_logs = [p for (p, _) in wb.logs if "data/eval_batches_hash" in p]
    assert hash_logs, "expected wandb string hash log"
    assert isinstance(hash_logs[-1]["data/eval_batches_hash"], str)
    trainer.logger.finish()
