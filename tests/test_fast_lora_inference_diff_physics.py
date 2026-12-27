import torch
import copy

from antiglitch.cvnn.es_cvnn_models import GlitchParamEncoderLoRA
from antiglitch.cvnn.es.losses import compute_loss


def _dense_delta_for_param(p: torch.Tensor, A: torch.Tensor, B: torch.Tensor, sigma: float) -> torch.Tensor:
    r = A.shape[1]
    delta = (A @ B.t()) / r**0.5
    if p.is_complex() and p.ndim == 3 and A.shape[0] == 2 * p.shape[0]:
        out = p.shape[0]
        in_k = p.shape[1] * p.shape[2]
        delta = delta.view(2 * out, 2 * in_k)
        A_blk = delta[:out, :in_k]
        B_blk = delta[:out, in_k:]
        C_blk = delta[out:, :in_k]
        D_blk = delta[out:, in_k:]
        re = 0.5 * (A_blk + D_blk)
        im = 0.5 * (C_blk - B_blk)
        delta_c = torch.complex(re.view_as(p.real), im.view_as(p.real))
        return sigma * delta_c
    if p.is_complex():
        return sigma * delta.view_as(p.real).to(p.device).view_as(p)
    return sigma * delta.view_as(p).to(p.device)


def test_fast_lora_matches_dense_with_physics():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlitchParamEncoderLoRA(
        channels=(8,),
        strides=(1,),
        pool_size=1,
        conv_type="conv",  # avoid wFM helper complexity for this equivalence test
        use_fast_lora_conv=True,
        use_freq_channel=True,
    ).to(device)

    B, T = 2, 16
    xb = torch.randn(B, T, device=device, dtype=torch.cfloat)
    yb = torch.randn(B, 5, device=device)
    freq_feat = torch.linspace(0, 1, T, device=device).unsqueeze(0).unsqueeze(0)

    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(0.0, 1.0, T, device=device),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {"real": (0.0, 1.0), "imag": (0.0, 1.0)},
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "lambda_param": 1.0,
        "lambda_resid": 0.3,
    }

    sigma = 0.01
    rank = 2
    # freeze weights for reproducibility
    for p in model.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.02)

    A_list = []
    B_list = []
    for name, p in model.named_parameters():
        if p.is_complex() and p.ndim == 3:
            out_dim = p.shape[0]
            in_dim = p.shape[1] * p.shape[2] * 2
            A = torch.randn(out_dim * 2, rank, device=device)
            B = torch.randn(in_dim, rank, device=device)
        else:
            out_dim = p.shape[0]
            in_dim = int(torch.tensor(p.shape[1:]).prod().item())
            A = torch.randn(out_dim, rank, device=device)
            B = torch.randn(in_dim, rank, device=device)
        A_list.append(A)
        B_list.append(B)

    # Dense materialized model
    model_dense = copy.deepcopy(model).to(device)
    with torch.no_grad():
        for p_dense, A, B in zip(model_dense.parameters(), A_list, B_list):
            p_dense.add_(_dense_delta_for_param(p_dense, A, B, sigma))

    # Fast low_rank dict
    low_rank = {}
    for (name, p), A, B in zip(model.named_parameters(), A_list, B_list):
        low_rank[name] = (A, B)
        if name.endswith("weight"):
            parts = name.split(".")
            if "encoder" in parts:
                idx = parts[parts.index("encoder") + 1]
                if "branches" in parts:
                    bidx = parts[parts.index("branches") + 1]
                    low_rank[f"encoder.{idx}.branches.{bidx}.conv.weight"] = (A, B)
                if "bottleneck" in parts:
                    low_rank[f"encoder.{idx}.bottleneck.conv.weight"] = (A, B)
                if "proj" in parts:
                    low_rank[f"encoder.{idx}.proj.conv.weight"] = (A, B)

    with torch.no_grad():
        dense_out = model_dense(xb, freq_feat=freq_feat, low_rank=None, sigma=1.0)
        fast_out = model(xb, freq_feat=freq_feat, low_rank=low_rank, sigma=sigma)
    dense_loss, _ = compute_loss(dense_out, yb, "param5", x=xb, physics_ctx=physics_ctx, return_components=True)
    fast_loss, _ = compute_loss(fast_out, yb, "param5", x=xb, physics_ctx=physics_ctx, return_components=True)

    assert torch.allclose(dense_loss, fast_loss, atol=1e-2, rtol=1e-2)
