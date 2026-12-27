import torch
import pytest

from antiglitch.cvnn.es.noise import ParamMeta
from antiglitch.cvnn.es import trainer as tr


def test_factor_shape_mismatch_raises():
    m = ParamMeta(
        shape=torch.Size([2, 3, 5]),
        numel=2 * 3 * 5 * 2,
        is_complex=True,
        dtype=torch.complex64,
        device=torch.device("cpu"),
    )
    A_bad = [torch.randn(4, 7, 2)]  # invalid rows (neither out nor 2*out)
    B_bad = [torch.randn(4, 999, 2)]  # invalid in rows
    trainer = tr.EggrollESTrainer.__new__(tr.EggrollESTrainer)
    trainer.meta, trainer._param_names = [m], ["weight"]
    with pytest.raises(RuntimeError, match="Factor shape mismatch"):
        trainer._outer_noise_flat(A_bad, B_bad)
