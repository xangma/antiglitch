import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.trainer import EggrollESTrainer


class DummyDropModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(p=0.5)
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, xb, low_rank=None, sigma=1.0):
        return self.drop(xb)


def test_fast_eval_uses_eval_mode(monkeypatch, tmp_path):
    device = "cpu"
    pop = 3
    rank = 1
    # dataset with a single batch
    ds = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
    dl = DataLoader(ds, batch_size=2)

    cfg = ESConfig(
        population_size=pop,
        rank=rank,
        generations=1,
        vectorized_eval=True,
        device=device,
        noise_device=device,
        seed=42,
    )

    trainer = EggrollESTrainer(DummyDropModel(), dl, None, cfg, tmp_path)

    # Monkeypatch low-rank mapping and loss to keep things simple and deterministic
    def fake_lr(A_list, B_list):
        return {"w": (A_list[0], B_list[0])}

    trainer._low_rank_dict_for_member = fake_lr  # type: ignore

    def fake_loss(pred, yb, loss_mode, **kwargs):
        return pred.mean()

    import antiglitch.cvnn.es.trainer as tr_mod

    monkeypatch.setattr(tr_mod, "compute_loss", fake_loss)
    monkeypatch.setattr(trainer, "_model_forward", lambda xb, low_rank=None: trainer.model(xb))

    # pre-sample A/B (simple shapes for the single parameter)
    A_stack = [torch.randn(pop, 1, rank)]
    B_stack = [torch.randn(pop, 1, rank)]
    shared_batches = [(torch.ones(2, 1), torch.zeros(2, 1))]

    torch.manual_seed(0)
    f1 = trainer._evaluate_population_vectorized_fast_lora(
        A_stack, B_stack, shared_batches, physics_ctx=None
    )
    f2 = trainer._evaluate_population_vectorized_fast_lora(
        A_stack, B_stack, shared_batches, physics_ctx=None
    )

    assert f1 is not None and f2 is not None
    # If eval mode is enforced, dropout is disabled and results match across calls.
    torch.testing.assert_close(f1, f2)
