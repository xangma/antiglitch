import torch

from antiglitch.cvnn.es.noise import (
    ParamMeta,
    sample_low_rank_outer_noise_per_member_fast,
)


def test_fast_sampler_deterministic_and_shapes():
    device = torch.device("cpu")
    meta = [
        ParamMeta(
            shape=torch.Size([4, 2, 5]),
            numel=4 * 2 * 5 * 2,  # complex view_as_real adds trailing dim=2
            is_complex=True,
            dtype=torch.complex64,
            device=device,
        )
    ]
    rank = 2
    population = 3

    gen1 = torch.Generator(device=device).manual_seed(1234)
    gen2 = torch.Generator(device=device).manual_seed(1234)

    A_list1, B_list1 = sample_low_rank_outer_noise_per_member_fast(
        meta, rank, population, device=device, generator=gen1
    )
    A_list2, B_list2 = sample_low_rank_outer_noise_per_member_fast(
        meta, rank, population, device=device, generator=gen2
    )

    assert len(A_list1) == len(B_list1) == len(meta) == 1
    assert len(A_list2) == len(B_list2) == len(meta) == 1

    out_base = meta[0].shape[0]
    in_base = int(torch.tensor(meta[0].shape[1:]).prod().item())

    assert A_list1[0].shape == (population, 2 * out_base, 2 * rank)
    assert B_list1[0].shape == (population, 2 * in_base, 2 * rank)

    torch.testing.assert_close(A_list1[0], A_list2[0])
    torch.testing.assert_close(B_list1[0], B_list2[0])
