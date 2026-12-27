import torch

from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA


def make_factors_for_model(model, rank=2, device="cpu"):
    lr = {}
    for name, p in model.named_parameters():
        # Only perturb complex conv weights used by fast LoRA path
        if not (p.is_complex() and p.ndim == 3 and name.endswith("weight")):
            continue
        out_c, in_c, k = p.shape
        A = torch.randn(2 * out_c, rank, device=device)
        B = torch.randn(2 * in_c * k, rank, device=device)
        lr[name] = (A, B)
        if ".branches." in name:
            parts = name.split(".")
            bidx = parts[parts.index("branches") + 1]
            lr[f"branches.{bidx}.weight"] = (A, B)
            lr[f"branches.{bidx}.conv.weight"] = (A, B)
        if ".bottleneck" in name:
            lr["bottleneck.weight"] = (A, B)
            lr["bottleneck.conv.weight"] = (A, B)
        if ".proj" in name:
            lr["proj.weight"] = (A, B)
            lr["proj.conv.weight"] = (A, B)
    return lr


def test_fast_lora_forward_outputs_differ():
    torch.manual_seed(0)
    model = GlitchParamEncoderLoRA(
        channels=[4],
        strides=[1],
        pool_size=1,
        use_freq_channel=False,
        use_fast_lora_conv=True,
        conv_type="conv",
    )

    lr0 = make_factors_for_model(model, rank=2)
    lr1 = make_factors_for_model(model, rank=2)

    z = torch.randn(2, 1, 64, dtype=torch.complex64)
    with torch.no_grad():
        out0 = model(z, low_rank=lr0, sigma=0.1)
        out1 = model(z, low_rank=lr1, sigma=0.1)

    assert not torch.allclose(
        out0, out1
    ), "Fast LoRA outputs identical for different low-rank samples; perturbations not applied"
