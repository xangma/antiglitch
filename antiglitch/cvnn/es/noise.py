from dataclasses import dataclass
from typing import Sequence, List, OrderedDict
import math
import torch
from torch import nn


@dataclass
class ParamMeta:
    shape: torch.Size
    numel: int
    is_complex: bool
    dtype: torch.dtype
    device: torch.device


def flatten_model_parameters(
    model: nn.Module, device: torch.device | str | None = None
) -> tuple[torch.Tensor, list[ParamMeta]]:
    # Use explicit device if provided; otherwise infer from first parameter to avoid
    # mixed-device cat errors when the model already resides on GPU.
    params = list(model.parameters())
    target_device = (
        torch.device(device)
        if device is not None
        else (params[0].device if params else torch.device("cpu"))
    )
    flats: List[torch.Tensor] = []
    meta: List[ParamMeta] = []
    for p in params:
        data = p.detach()
        if data.is_complex():
            real_view = torch.view_as_real(data).contiguous()
            flat = real_view.view(-1)
        else:
            flat = data.contiguous().view(-1)
        flat = flat.to(target_device)
        flats.append(flat.float())
        meta.append(
            ParamMeta(
                shape=data.shape,
                numel=flat.numel(),
                is_complex=data.is_complex(),
                dtype=data.dtype,
                device=data.device,
            )
        )
    theta = torch.cat(flats)
    return theta, meta


def _params_from_theta(
    theta: torch.Tensor, meta: Sequence[ParamMeta], names: Sequence[str]
) -> OrderedDict[str, torch.Tensor]:
    params: OrderedDict[str, torch.Tensor] = OrderedDict()
    offset = 0
    for name, m in zip(names, meta):
        chunk = theta[offset : offset + m.numel]
        offset += m.numel
        if m.is_complex:
            shaped = chunk.contiguous().view(*m.shape, 2)
            restored = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            restored = chunk.view(m.shape)
        params[name] = restored.to(device=m.device, dtype=m.dtype)
    assert offset == theta.numel()
    return params


@torch.no_grad()
def unflatten_model_parameters(
    model: nn.Module, theta: torch.Tensor, meta: Sequence[ParamMeta]
) -> None:
    offset = 0
    for p, m in zip(model.parameters(), meta):
        chunk = theta[offset : offset + m.numel]
        offset += m.numel
        if m.is_complex:
            shaped = chunk.contiguous().view(*m.shape, 2)
            restored = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            restored = chunk.view(m.shape)
        p.copy_(restored.to(device=p.device, dtype=p.dtype))
    assert offset == theta.numel()


@torch.no_grad()
def apply_noise_inplace(
    model: nn.Module,
    noise_vec: torch.Tensor,
    meta: Sequence[ParamMeta],
    scale: float,
) -> None:
    offset = 0
    for p, m in zip(model.parameters(), meta):
        chunk = noise_vec[offset : offset + m.numel]
        offset += m.numel
        if m.is_complex:
            shaped = chunk.contiguous().view(*m.shape, 2)
            delta = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            delta = chunk.view(m.shape)
        p.data.add_(delta.to(p.device, dtype=p.dtype), alpha=scale)
    assert offset == noise_vec.numel()


@torch.no_grad()
def apply_low_rank_noise_inplace(
    model: nn.Module,
    v_row: torch.Tensor,
    A_list: Sequence[torch.Tensor],
    meta: Sequence[ParamMeta],
    rank: int,
    scale: float,
) -> None:
    v_row = v_row.to(next(model.parameters()).device)
    for p, A, m in zip(model.parameters(), A_list, meta):
        delta_flat = (v_row @ A) / math.sqrt(rank)
        if m.is_complex:
            shaped = delta_flat.contiguous().view(*m.shape, 2)
            delta = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            delta = delta_flat.view(m.shape)
        p.data.add_(delta.to(p.device, dtype=p.dtype), alpha=scale)


def reshape_noise_to_params(
    noise: torch.Tensor, meta: Sequence[ParamMeta]
) -> list[torch.Tensor]:
    reshaped: list[torch.Tensor] = []
    offset = 0
    for m in meta:
        chunk = noise[..., offset : offset + m.numel]
        offset += m.numel
        if m.is_complex:
            shaped = chunk.contiguous().view(*noise.shape[:-1], *m.shape, 2)
            chunk = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            chunk = chunk.view(*noise.shape[:-1], *m.shape)
        reshaped.append(chunk)
    assert offset == noise.shape[-1]
    return reshaped


# --- Low-rank outer-product utilities ---

def _matrix_dims(shape: torch.Size) -> tuple[int, int]:
    """
    Map a parameter shape to an (out_dim, in_dim_flat) pair for outer-product noise.
    - Linear: (out, in)
    - Conv:   (out, in*kh*kw)
    - Bias / 1D: (out, 1)
    - Fallback: (shape[0], product of remaining dims or 1)
    """
    if len(shape) == 2:
        return shape[0], shape[1]
    if len(shape) == 4:
        return shape[0], shape[1] * shape[2] * shape[3]
    if len(shape) == 1:
        return shape[0], 1
    out_dim = shape[0]
    rest = int(torch.tensor(shape[1:]).prod().item()) if len(shape) > 1 else 1
    rest = max(rest, 1)
    return out_dim, rest


def _matrix_dims_with_complex(m: ParamMeta) -> tuple[int, int]:
    out_dim, in_dim = _matrix_dims(m.shape)
    if m.is_complex:
        in_dim *= 2  # account for real/imag flattening
    return out_dim, in_dim


def _matrix_dims_with_complex_expand_out(m: ParamMeta, expand_out: bool) -> tuple[int, int]:
    out_dim, in_dim = _matrix_dims(m.shape)
    if m.is_complex:
        in_dim *= 2
        if expand_out:
            out_dim *= 2
    return out_dim, in_dim


@torch.no_grad()
def apply_low_rank_outer_noise_inplace(
    model: nn.Module,
    A_list: Sequence[torch.Tensor],
    B_list: Sequence[torch.Tensor],
    meta: Sequence[ParamMeta],
    rank: int,
    scale: float,
) -> None:
    """
    Add low-rank outer-product noise E = (1/sqrt(r)) A B^T per parameter.
    A_list[k]: [out_dim, rank]; B_list[k]: [in_dim_flat, rank]
    """
    for p, A, B, m in zip(model.parameters(), A_list, B_list, meta):
        out_dim, in_dim = _matrix_dims_with_complex(m)
        delta_mat = (A @ B.t()) / math.sqrt(rank)  # [out_dim, in_dim]
        delta_flat = delta_mat.reshape(-1)
        if m.is_complex:
            shaped = delta_flat.contiguous().view(*m.shape, 2)
            delta = torch.complex(shaped[..., 0], shaped[..., 1])
        else:
            delta = delta_flat.view(m.shape)
        p.data.add_(delta.to(p.device, dtype=p.dtype), alpha=scale)


def sample_low_rank_outer_noise_per_member(
    meta: Sequence[ParamMeta],
    rank: int,
    population: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Sample independent (A,B) skinny matrices per member and per parameter.
    Returns:
        A_stack: list over params -> [population, out_dim, rank]
        B_stack: list over params -> [population, in_dim_flat, rank]
    Antithetic pairing achieved by flipping sign of the second half on A.
    """
    out_list: list[list[torch.Tensor]] = []
    in_list: list[list[torch.Tensor]] = []
    half = population // 2
    signs = torch.cat(
        [torch.ones(half, device=device), -torch.ones(half, device=device)]
    )
    if signs.numel() < population:
        signs = torch.cat([signs, torch.ones(1, device=device)])[:population]
    for m in meta:
        out_dim, in_dim = _matrix_dims_with_complex(m)
        A = torch.randn(population, out_dim, rank, device=device, generator=generator)
        B = torch.randn(population, in_dim, rank, device=device, generator=generator)
        # Apply antithetic sign to A only; flipping both A and B cancels the effect.
        A = A * signs.view(-1, 1, 1)
        out_list.append(A)
        in_list.append(B)
    return out_list, in_list


def sample_low_rank_outer_noise_per_member_fast(
    meta: Sequence[ParamMeta],
    rank: int,
    population: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Variant that expands the OUT dimension for complex conv params so that
    (xB)->(A^T) two-stage conv can reconstruct complex deltas without dense materialization.
    """
    out_list: list[torch.Tensor] = []
    in_list: list[torch.Tensor] = []
    half = population // 2
    signs = torch.cat(
        [torch.ones(half, device=device), -torch.ones(half, device=device)]
    )
    if signs.numel() < population:
        signs = torch.cat([signs, torch.ones(1, device=device)])[:population]
    signs = signs.view(-1, 1, 1)

    for m in meta:
        is_conv_complex = m.is_complex and len(m.shape) in (3, 4)

        # For complex conv weights, enforce block-structured (Re/Im) factors so the
        # induced real kernel [[Re,-Im],[Im,Re]] stays on the complex manifold.
        # This requires doubling the effective rank (2 * r).
        if is_conv_complex:
            out_base = m.shape[0]
            in_base = int(torch.tensor(m.shape[1:]).prod().item())

            A_re = torch.randn(
                population, out_base, rank, device=device, generator=generator
            )
            A_im = torch.randn(
                population, out_base, rank, device=device, generator=generator
            )
            B_re = torch.randn(
                population, in_base, rank, device=device, generator=generator
            )
            B_im = torch.randn(
                population, in_base, rank, device=device, generator=generator
            )

            # Build block factors: A_exp = [[A_re, -A_im]; [A_im, A_re]], shape [pop, 2*out, 2*rank]
            A_top = torch.cat([A_re, -A_im], dim=2)
            A_bot = torch.cat([A_im, A_re], dim=2)
            A_exp = torch.cat([A_top, A_bot], dim=1)

            # B_exp = [[B_re, -B_im]; [B_im, B_re]], shape [pop, 2*in_flat, 2*rank]
            B_left = torch.cat([B_re, -B_im], dim=2)
            B_right = torch.cat([B_im, B_re], dim=2)
            B_exp = torch.cat([B_left, B_right], dim=1)

            out_list.append(A_exp * signs)
            in_list.append(B_exp)
            continue

        expand_out = len(m.shape) in (3, 4)  # conv weights: 1D (C_out, C_in, k) or 2D
        out_dim, in_dim = _matrix_dims_with_complex_expand_out(m, expand_out)
        A = torch.randn(population, out_dim, rank, device=device, generator=generator)
        B = torch.randn(population, in_dim, rank, device=device, generator=generator)
        out_list.append(A * signs)
        in_list.append(B)
    return out_list, in_list


def sample_low_rank_noise(
    meta: Sequence[ParamMeta], rank: int, population: int, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    A_list: list[torch.Tensor] = [torch.randn(rank, m.numel, device=device) for m in meta]
    A_cat = torch.cat(A_list, dim=1)
    half = population // 2
    V_half = torch.randn(half, rank, device=device)
    V = torch.cat([V_half, -V_half], dim=0)
    if V.shape[0] < population:
        extra_v = torch.randn(1, rank, device=device)
        V = torch.cat([V, extra_v], dim=0)[:population]
    return V, A_list, A_cat


def sample_low_rank_noise_per_member(
    meta: Sequence[ParamMeta], rank: int, population: int, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    Sample independent skinny matrices for each population member so that
    the aggregated update can reach rank up to N*rank.
    Returns:
        V:          [population, rank] antithetic left factors
        A_stack:    list of tensors, one per parameter, each shape [population, rank, numel]
    """
    A_stack: list[torch.Tensor] = [
        torch.randn(population, rank, m.numel, device=device) for m in meta
    ]
    half = population // 2
    V_half = torch.randn(half, rank, device=device)
    V = torch.cat([V_half, -V_half], dim=0)
    if V.shape[0] < population:
        extra_v = torch.randn(1, rank, device=device)
        V = torch.cat([V, extra_v], dim=0)[:population]
    return V, A_stack


def sample_antithetic_v(population: int, rank: int, device: torch.device) -> torch.Tensor:
    half = population // 2
    V_half = torch.randn(half, rank, device=device)
    V = torch.cat([V_half, -V_half], dim=0)
    if V.shape[0] < population:
        extra_v = torch.randn(1, rank, device=device)
        V = torch.cat([V, extra_v], dim=0)[:population]
    return V


__all__ = [
    "ParamMeta",
    "flatten_model_parameters",
    "_params_from_theta",
    "unflatten_model_parameters",
    "apply_noise_inplace",
    "apply_low_rank_noise_inplace",
    "apply_low_rank_outer_noise_inplace",
    "reshape_noise_to_params",
    "sample_low_rank_noise",
    "sample_low_rank_noise_per_member",
    "sample_low_rank_outer_noise_per_member",
    "sample_low_rank_outer_noise_per_member_fast",
    "sample_antithetic_v",
]
