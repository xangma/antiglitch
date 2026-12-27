import copy

import pytest
import torch

from antiglitch.cvnn.es.noise import (
    flatten_model_parameters,
    sample_low_rank_outer_noise_per_member_fast,
    unflatten_model_parameters,
)
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA


def _trainer(model):
    trainer = EggrollESTrainer.__new__(EggrollESTrainer)
    trainer.theta, trainer.meta = flatten_model_parameters(model)
    trainer._param_names = [name for name, _ in model.named_parameters()]
    return trainer


def test_expected_elems_complex_linear_not_skipped():
    trainer = _trainer(torch.nn.Linear(5, 3, bias=False, dtype=torch.complex64))
    a, b = torch.randn(4, 3, 2), torch.randn(4, 10, 2)
    actual = trainer._outer_noise_flat([a], [b])
    torch.testing.assert_close(actual, (a @ b.mT).flatten(1) / 2**0.5)


@pytest.mark.parametrize("kernel", ["conv", "wfm"])
@torch.no_grad()
def test_fast_predictions_match_saved_dense_candidates(kernel):
    torch.manual_seed(18)
    model = GlitchParamEncoderLoRA(channels=(8,), strides=(1,), pool_size=1,
                                   conv_type=kernel, use_fast_lora_conv=True).eval()
    trainer = _trainer(model)
    a, b = sample_low_rank_outer_noise_per_member_fast(trainer.meta, 2, 3, torch.device("cpu"))
    updates = trainer._outer_noise_flat(a, b)
    x = torch.randn(2, 24, dtype=torch.complex64)
    dense = copy.deepcopy(model)
    for i, update in enumerate(updates):
        ai, bi = [t[i] for t in a], [t[i] for t in b]
        torch.testing.assert_close(trainer._outer_noise_flat(ai, bi), update)
        factors = trainer._low_rank_dict_for_member(ai, bi)
        unflatten_model_parameters(dense, trainer.theta + 0.01 * update, trainer.meta)
        torch.testing.assert_close(model(x, low_rank=factors, sigma=0.01), dense(x),
                                   atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(flatten_model_parameters(model)[0], trainer.theta)
