import types
import torch

from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA
from antiglitch.cvnn.es.noise import flatten_model_parameters, sample_low_rank_outer_noise_per_member_fast
from antiglitch.cvnn.es.trainer import EggrollESTrainer


def test_fast_lora_eval_produces_variance(monkeypatch):
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = GlitchParamEncoderLoRA(
        channels=[4],
        strides=[1],
        pool_size=1,
        use_freq_channel=False,
        use_fast_lora_conv=True,
        conv_type="conv",
    ).to(device)
    theta, meta = flatten_model_parameters(model, device=device)

    # Config/fields needed by _evaluate_population_vectorized_fast_lora
    cfg = types.SimpleNamespace(
        population_size=4,
        rank=2,
        vec_chunk=4,
        vectorized_eval=True,
        noise_scale=0.1,
    )
    trainer = types.SimpleNamespace(
        config=cfg,
        device=device,
        vec_autocast_dtype=None,
        _vectorized_eval_disabled=False,
        _freq_feat=None,
        meta=meta,
        vectorized_eval=True,
        loss_mode="full",
        model=model,
        theta=theta,
        _low_rank_dict_for_member=None,  # filled below
        _model_forward=None,  # filled below
    )

    # Use the trainer's own helper
    trainer._low_rank_dict_for_member = EggrollESTrainer._low_rank_dict_for_member.__get__(
        trainer, EggrollESTrainer
    )
    trainer._model_forward = EggrollESTrainer._model_forward.__get__(
        trainer, EggrollESTrainer
    )
    trainer._param_names = [name for name, _ in model.named_parameters()]

    # Monkeypatch compute_loss to simple L2
    import antiglitch.cvnn.es.trainer as tr_mod

    def fake_compute_loss(pred, tgt, loss_mode, x=None, physics_ctx=None, return_components=False):
        # energy-based loss; works for real or complex tensors
        loss = (pred.real.pow(2)).mean()
        if torch.is_complex(pred):
            loss = loss + (pred.imag.pow(2)).mean()
        return loss if not return_components else (loss, {})

    monkeypatch.setattr(tr_mod, "compute_loss", fake_compute_loss)

    A_stack, B_stack = sample_low_rank_outer_noise_per_member_fast(
        meta, rank=cfg.rank, population=cfg.population_size, device=device
    )

    xb = torch.randn(1, 1, 64, dtype=torch.complex64, device=device)
    yb = torch.zeros((1, 5), device=device)  # match model output shape
    shared_batches = [(xb, yb)]

    # Manual per-member predictions to verify noise takes effect
    preds = []
    losses = []
    for i in range(cfg.population_size):
        A_member = [a[i] for a in A_stack]
        B_member = [b[i] for b in B_stack]
        lr = trainer._low_rank_dict_for_member(A_member, B_member)
        with torch.no_grad():
            pred_i = trainer._model_forward(xb, low_rank=lr)
        preds.append(pred_i)
        losses.append(fake_compute_loss(pred_i, yb, loss_mode="full"))

    assert not torch.allclose(preds[0], preds[1]), "Per-member preds identical; low-rank not applied"
    manual_var = torch.var(torch.stack([l.detach() for l in losses]))
    assert manual_var > 0, "Manual losses have zero variance"

    f_t = EggrollESTrainer._evaluate_population_vectorized_fast_lora(
        trainer, A_stack, B_stack, shared_batches, physics_ctx=None
    )

    assert f_t is not None
    manual_losses = torch.stack([l.detach() for l in losses]).flatten()
    assert torch.allclose(
        f_t.cpu(), -manual_losses, atol=1e-6
    ), f"f_t {f_t} does not match manual {-manual_losses}"
    assert torch.var(f_t) > 0, f"Fast LoRA vectorized eval produced zero variance fitness. f_t={f_t}"
    # Should match manual loss variance (up to numerical tolerance/sign)
    assert torch.allclose(
        torch.var(f_t), manual_var, atol=1e-6
    ), "Vectorized eval variance does not match manual variance"
