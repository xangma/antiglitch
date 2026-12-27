import torch

from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA
from antiglitch.cvnn.es.noise import (
    flatten_model_parameters,
    sample_low_rank_outer_noise_per_member_fast,
)


def _low_rank_dict_for_member(model, A_list, B_list, meta):
    """
    Mirror trainer._low_rank_dict_for_member so fast LoRA blocks pick up factors.
    """
    lr = {}
    for (name, _p), A, B, m in zip(model.named_parameters(), A_list, B_list, meta):
        if len(m.shape) != 3:
            continue
        lr[name] = (A, B)
        if ".branches." in name and name.endswith("weight"):
            parts = name.split(".")
            bidx = parts[parts.index("branches") + 1]
            lr[f"branches.{bidx}.weight"] = (A, B)
            lr[f"branches.{bidx}.conv.weight"] = (A, B)
        if ".bottleneck" in name and name.endswith("weight"):
            lr["bottleneck.weight"] = (A, B)
            lr["bottleneck.conv.weight"] = (A, B)
        if ".proj" in name and name.endswith("weight"):
            lr["proj.weight"] = (A, B)
            lr["proj.conv.weight"] = (A, B)
    return lr


def test_fast_lora_outputs_differ_with_noise():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlitchParamEncoderLoRA(
        channels=[4],
        strides=[1],
        pool_size=1,
        use_freq_channel=False,
        use_fast_lora_conv=True,
    ).to(device)
    theta, meta = flatten_model_parameters(model, device=device)
    A_stack, B_stack = sample_low_rank_outer_noise_per_member_fast(
        meta, rank=2, population=2, device=device
    )

    # Build per-member low-rank dicts
    lr0 = _low_rank_dict_for_member(
        model, [a[0] for a in A_stack], [b[0] for b in B_stack], meta
    )
    lr1 = _low_rank_dict_for_member(
        model, [a[1] for a in A_stack], [b[1] for b in B_stack], meta
    )

    z = torch.randn(2, 1, 16, dtype=torch.complex64, device=device)
    out0 = model(z, low_rank=lr0, sigma=0.1)
    out1 = model(z, low_rank=lr1, sigma=0.1)

    # If noise is applied, outputs should differ
    assert not torch.allclose(out0, out1), "Fast LoRA outputs identical; noise not applied"

    # Variance over population should be non-zero
    stacked = torch.stack([out0, out1], dim=0)  # [pop, B, D]
    var = stacked.var(dim=0, unbiased=False).mean()
    assert var > 0, "Population variance is zero; fast LoRA perturbations ineffective"
