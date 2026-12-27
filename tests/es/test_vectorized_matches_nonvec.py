import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer, _HAS_TORCH_FUNC
from antiglitch.cvnn.es.noise import sample_low_rank_outer_noise_per_member


@pytest.mark.skipif(not _HAS_TORCH_FUNC, reason="torch.func.vmap not available")
def test_vectorized_equals_nonvectorized_single_batch(monkeypatch, tmp_path):
    device = "cpu"
    pop = 2
    rank = 1
    torch.manual_seed(1234)

    # simple deterministic model (no dropout/bn)
    model = torch.nn.Linear(1, 1, bias=False)
    # tiny dataset: single batch
    xb = torch.randn(2, 1)
    yb = torch.randn(2, 1)
    dl = DataLoader(TensorDataset(xb, yb), batch_size=2)

    cfg = ESConfig(
        population_size=pop,
        rank=rank,
        generations=1,
        vectorized_eval=True,
        device=device,
        noise_device=device,
        seed=42,
    )

    trainer = EggrollESTrainer(model, dl, None, cfg, tmp_path)

    # Patch compute_loss to a simple MSE to avoid domain-specific shapes
    import antiglitch.cvnn.es.trainer as tr_mod

    def simple_loss(pred, tgt, *_, **__):
        return torch.mean((pred - tgt) ** 2)

    monkeypatch.setattr(tr_mod, "compute_loss", simple_loss)
    monkeypatch.setattr(trainer, "compute_loss", simple_loss, raising=False)
    # prepare shared batch once
    shared_batches = [(xb, yb)]

    # sample factors from the trainer's noise generator to share across paths
    A_stack, B_stack = sample_low_rank_outer_noise_per_member(
        trainer.meta,
        cfg.rank,
        cfg.population_size,
        device=trainer.noise_device,
        generator=trainer._noise_gen,
    )

    f_vec = trainer._evaluate_population_vectorized(
        A_stack, B_stack, shared_batches, physics_ctx=None
    )
    assert f_vec is not None

    # manual per-member evaluation (non-vectorized) using same factors and identical perturbation
    fitness_list = []
    sigma = cfg.noise_scale
    for i in range(pop):
        A_member = [a[i] for a in A_stack]
        B_member = [b[i] for b in B_stack]
        delta = (A_member[0] @ B_member[0].t()) / (rank ** 0.5)
        w_pert = model.weight + sigma * delta.view_as(model.weight)
        state = {"weight": w_pert}
        pred = tr_mod.functional_call(model, state, (xb,))
        loss = simple_loss(pred, yb)
        fitness_list.append(-loss.item())
    f_manual = torch.tensor(fitness_list)

    torch.testing.assert_close(f_vec.cpu(), f_manual, atol=1e-6, rtol=1e-6)
