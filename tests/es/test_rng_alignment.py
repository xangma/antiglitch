import copy

import torch
from torch.utils.data import DataLoader, TensorDataset

from antiglitch.cvnn.es.config import ESConfig
from antiglitch.cvnn.es.noise import sample_low_rank_outer_noise_per_member
from antiglitch.cvnn.es.trainer import EggrollESTrainer


def test_vectorized_toggle_same_ab_stream(tmp_path):
    device = "cpu"
    model_a = torch.nn.Linear(1, 1)
    model_b = copy.deepcopy(model_a)
    ds = TensorDataset(torch.zeros(1, 1), torch.zeros(1, 1))
    dl = DataLoader(ds, batch_size=1)

    cfg_base = ESConfig(
        population_size=4,
        rank=2,
        generations=1,
        vectorized_eval=False,
        device=device,
        noise_device=device,
        seed=123,
    )
    cfg_vec = copy.deepcopy(cfg_base)
    cfg_vec.vectorized_eval = True

    trainer_a = EggrollESTrainer(model_a, dl, None, cfg_base, tmp_path / "a")
    trainer_b = EggrollESTrainer(model_b, dl, None, cfg_vec, tmp_path / "b")

    A1, B1 = sample_low_rank_outer_noise_per_member(
        trainer_a.meta,
        cfg_base.rank,
        cfg_base.population_size,
        device=trainer_a.noise_device,
        generator=trainer_a._noise_gen,
    )
    A2, B2 = sample_low_rank_outer_noise_per_member(
        trainer_b.meta,
        cfg_vec.rank,
        cfg_vec.population_size,
        device=trainer_b.noise_device,
        generator=trainer_b._noise_gen,
    )

    # Check equality per parameter
    for a1, a2 in zip(A1, A2):
        torch.testing.assert_close(a1, a2)
    for b1, b2 in zip(B1, B2):
        torch.testing.assert_close(b1, b2)
