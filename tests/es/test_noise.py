import torch
from antiglitch.cvnn.es.noise import (
    flatten_model_parameters,
    unflatten_model_parameters,
    _params_from_theta,
    sample_low_rank_noise,
    sample_antithetic_v,
)


def test_flatten_unflatten_roundtrip(dummy_model_param5):
    theta, meta = flatten_model_parameters(dummy_model_param5)
    new_theta = theta + 1.0
    unflatten_model_parameters(dummy_model_param5, new_theta, meta)
    theta_after, _ = flatten_model_parameters(dummy_model_param5)
    assert torch.allclose(theta_after, new_theta)


def test_params_from_theta_matches_named_parameters(dummy_model_param5):
    theta, meta = flatten_model_parameters(dummy_model_param5)
    names = [n for n, _ in dummy_model_param5.named_parameters()]
    restored = _params_from_theta(theta, meta, names)
    for (name, p), r in zip(dummy_model_param5.named_parameters(), restored.values()):
        assert torch.allclose(p, r), f"Mismatch for {name}"


def test_sample_low_rank_noise_shapes_and_antithetic(dummy_model_param5):
    theta, meta = flatten_model_parameters(dummy_model_param5)
    population = 6
    rank = 2
    V, A_list, A_cat = sample_low_rank_noise(meta, rank, population, device=theta.device)
    assert V.shape == (population, rank)
    assert len(A_list) == len(meta)
    assert A_cat.shape == (rank, theta.numel())
    half = population // 2
    assert torch.allclose(V[:half], -V[half : half * 2])


def test_sample_antithetic_v_pairs():
    population = 4
    rank = 3
    V = sample_antithetic_v(population, rank, device=torch.device("cpu"))
    half = population // 2
    assert V.shape == (population, rank)
    assert torch.allclose(V[:half], -V[half : half * 2])
