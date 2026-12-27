"""Torch wrapper for the analytic antiglitch frequency-domain model.

The functions here mirror `antiglitch.model.fglitch_from_sample /
fglitch_normed` but operate on torch tensors so they can run on GPU inside
training loops.
"""

from __future__ import annotations

import math
import torch


def _log_env(
    freqs: torch.Tensor,
    f0: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    exp_clip: float | None = 50.0,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """
    Compute the log-normal envelope used by the analytic glitch model:
        exp(-0.5 * gamma * (log f - log f0)^2)
    Shapes:
        freqs : (F,)
        f0    : (B,)
        gamma : (B,)
    Returns:
        env   : (B, F)
    """
    freqs_safe = freqs.clamp_min(eps)
    log_f = torch.log(freqs_safe)
    log_f0 = torch.log(f0.clamp_min(eps)).unsqueeze(-1)
    gamma = gamma.unsqueeze(-1)
    expo = -0.5 * gamma * (log_f - log_f0) ** 2
    clip_count = 0
    clip_frac = 0.0
    if exp_clip is not None:
        expo_clamped = expo.clamp(min=-float(exp_clip), max=float(exp_clip))
        if return_debug:
            clip_count = int(expo_clamped.ne(expo).sum().item())
            clip_frac = float(clip_count / max(1, expo.numel()))
        expo = expo_clamped
    env = torch.exp(expo)
    if return_debug:
        return env, {"env_exp_clip_count": float(clip_count), "env_exp_clip_frac": clip_frac}
    return env


def torch_fglitch_from_sample(
    A: torch.Tensor,
    phi: torch.Tensor,
    f0: torch.Tensor,
    gamma: torch.Tensor,
    t0: torch.Tensor,
    freqs: torch.Tensor,
    invasd: torch.Tensor | None = None,
    eps: float = 1e-12,
    exp_clip: float | None = 50.0,
    return_debug: bool = False,
    out_dtype: torch.dtype = torch.complex64,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """
    Torch version of the analytic antiglitch FD model.

    Parameters
    ----------
    A, phi, f0, gamma, t0 : (B,) tensors of physical parameters
    freqs                 : (F,) tensor of frequency bins (Hz)
    invasd                : optional (B, F) tensor; if provided, multiplies
                            the template by invasd to mimic `fglitch_normed`.
    eps                   : numeric floor to keep log() stable

    Returns
    -------
    h_fd : (B, F) complex tensor on the same grid as `freqs`.
    """
    if freqs.dim() != 1:
        raise ValueError(f"`freqs` must be 1-D, got shape {tuple(freqs.shape)}")
    B = A.shape[0]
    device = A.device
    work_dtype = torch.float64
    freqs_t = freqs.to(device=device, dtype=work_dtype)
    A_t = A.to(device=device, dtype=work_dtype)
    phi_t = phi.to(device=device, dtype=work_dtype)
    f0_t = f0.to(device=device, dtype=work_dtype)
    gamma_t = gamma.to(device=device, dtype=work_dtype)
    t0_t = t0.to(device=device, dtype=work_dtype)
    env_dbg: dict[str, float] = {"env_exp_clip_count": 0.0, "env_exp_clip_frac": 0.0}
    env = _log_env(
        freqs_t,
        f0_t,
        gamma_t,
        eps=eps,
        exp_clip=exp_clip,
        return_debug=return_debug,
    )
    if return_debug:
        env, env_dbg = env  # type: ignore[assignment]
    phase = phi_t.unsqueeze(-1) - 2.0 * math.pi * freqs_t * t0_t.unsqueeze(-1)
    carrier = torch.exp(torch.complex(torch.zeros_like(phase), phase))
    template = A_t.unsqueeze(-1) * env * carrier

    if invasd is not None:
        inv = invasd.to(device=device, dtype=work_dtype)
        if inv.dim() == 1:
            inv = inv.unsqueeze(0).expand(B, -1)
        if inv.shape != template.shape:
            raise ValueError(
                f"invasd shape {tuple(inv.shape)} incompatible with template {tuple(template.shape)}"
            )
        template = template * inv

    tr = torch.nan_to_num(template.real, nan=0.0, posinf=1e6, neginf=-1e6)
    ti = torch.nan_to_num(template.imag, nan=0.0, posinf=1e6, neginf=-1e6)
    template = torch.complex(tr, ti).to(dtype=out_dtype)
    if return_debug:
        return template, env_dbg
    return template


def project_complex_amplitude(data: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """Least-squares complex coefficient in whitened rFFT space, excluding real endpoints."""
    if data.shape != template.shape or data.shape[-1] < 3:
        raise ValueError("Expected matching native rFFT spectra")
    unit = template[..., 1:-1]
    energy = unit.abs().square().sum(-1)
    dot = (unit.conj() * data[..., 1:-1]).sum(-1)
    return torch.where(energy > 1e-12, dot / energy.clamp_min(1e-12), 0.0)


__all__ = ["torch_fglitch_from_sample", "project_complex_amplitude"]
