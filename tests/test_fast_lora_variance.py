import types
import torch

from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es.noise import ParamMeta


def test_fast_lora_vectorized_variance_nonzero(monkeypatch):
    torch.manual_seed(0)

    # Stub trainer with minimal fields needed by _evaluate_population_vectorized_fast_lora
    cfg = types.SimpleNamespace(
        population_size=2,
        rank=2,
        vec_chunk=2,
        vectorized_eval=True,
        noise_scale=0.1,
    )
    meta = [
        ParamMeta(
            shape=torch.Size([2, 2, 1]),
            numel=4,
            is_complex=True,
            dtype=torch.complex64,
            device=torch.device("cpu"),
        )
    ]
    trainer = types.SimpleNamespace(
        config=cfg,
        device=torch.device("cpu"),
        vec_autocast_dtype=None,
        _vectorized_eval_disabled=False,
        _freq_feat=None,
        meta=meta,
        vectorized_eval=True,
        loss_mode="full",
        theta=torch.zeros(4),  # placeholder to satisfy attribute access in helper
    )

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def eval(self):
            return self

    trainer.model = _DummyModel()

    # Simple low-rank dict builder for one conv weight
    def _low_rank_dict_for_member(A_list, B_list):
        return {
            "branches.0.weight": (A_list[0], B_list[0]),
            "branches.0.conv.weight": (A_list[0], B_list[0]),
        }

    trainer._low_rank_dict_for_member = _low_rank_dict_for_member

    # Model forward that depends on low_rank to create population differences
    def _model_forward(xb, low_rank=None, state=None, low_rank_unused=None):
        noise_val = 0.0
        if low_rank:
            A, B = next(iter(low_rank.values()))
            noise_val = (A.sum() + B.sum()).item()
        return xb + noise_val

    trainer._model_forward = _model_forward

    # Monkeypatch compute_loss to a simple L2 between pred and target
    import antiglitch.cvnn.es.trainer as tr_mod

    def fake_compute_loss(
        pred, tgt, loss_mode, x=None, physics_ctx=None, return_components=False
    ):
        loss = ((pred.real - tgt) ** 2).mean()
        return loss if not return_components else (loss, {})

    monkeypatch.setattr(tr_mod, "compute_loss", fake_compute_loss)
    # Force vectorized fast path guard to pass
    monkeypatch.setattr(tr_mod, "_HAS_TORCH_FUNC", True, raising=False)
    monkeypatch.setattr(
        tr_mod, "functional_call", lambda *args, **kwargs: None, raising=False
    )

    # Build A/B stacks consistent with fast sampler shapes for complex conv
    A_stack = [torch.randn(cfg.population_size, 4, cfg.rank)]
    B_stack = [torch.randn(cfg.population_size, 4, cfg.rank)]

    xb = torch.randn(1, 1, 8)
    yb = torch.zeros_like(xb)
    shared_batches = [(xb, yb)]

    f_t = EggrollESTrainer._evaluate_population_vectorized_fast_lora(
        trainer, A_stack, B_stack, shared_batches, physics_ctx=None
    )

    assert f_t is not None
    assert torch.var(f_t) > 0, (
        "Fitness variance is zero; low-rank noise not affecting loss"
    )
