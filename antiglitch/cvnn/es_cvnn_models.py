"""
ES-specific CVNN models and activation variants for GlitchNet experiments.

This module mirrors the main GlitchNetMSRes architecture from ``cvnn_models``
and adds ES-friendly tweaks such as configurable complex activations and
optional magnitude quantisation. A smaller variant is provided for faster
Evolution-Strategies sweeps.
"""

from __future__ import annotations

import math
from typing import Sequence

import complextorch.nn as cvnn
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from .cvnn_models import ComplexSE, SafeModReLU, SimpleComplexBN1d
from .catalogue import _FREQS_DS, USE_LOG_FREQ_GRID
from antiglitch.physics.antiglitch_fd import project_complex_amplitude, torch_fglitch_from_sample

__all__ = [
    "quantize_mag",
    "make_complex_activation",
    "ClippedModReLU",
    "PhaseGate",
    "MultiScaleCResBlock",
    "GlitchNetMSRes",
    "GlitchNetMSResSmall",
    "GlitchParamUNet",
    "GlitchParamEncoder",
    "GlitchParamTransformer",
    "PhaseBenchmarkCNN",
    "WaveformCNN",
    "MultiScaleCResBlockLoRA",
    "GlitchParamEncoderLoRA",
]


# --------------------------------------------------------------------------- #
def _normalize_phi_head(phi_head: str) -> str:
    v = str(phi_head).lower()
    if v not in {"angle", "sincos"}:
        raise ValueError(f"Unsupported phi_head '{phi_head}'")
    return v


def _pack_param5_outputs(
    env: torch.Tensor,
    shift: torch.Tensor,
    phi_head: str,
    env2: torch.Tensor | None = None,
    shift2: torch.Tensor | None = None,
) -> torch.Tensor:
    if phi_head == "sincos":
        # [log_amp, sin(phi), cos(phi), log_f0, log_gamma, t0]
        out = torch.cat(
            (env[:, 0:1], shift[:, 0:2], env[:, 1:3], shift[:, 2:3]), dim=1
        )
    else:
        # [log_amp, phi, log_f0, log_gamma, t0]
        out = torch.cat((env[:, 0:1], shift[:, 0:1], env[:, 1:3], shift[:, 1:2]), dim=1)
    if env2 is not None and shift2 is not None:
        # Component-2 is always emitted in angle parameterization:
        # [log_amp2, phi2, log_f02, log_gamma2, t02]
        out2 = torch.cat(
            (env2[:, 0:1], shift2[:, 0:1], env2[:, 1:3], shift2[:, 1:2]), dim=1
        )
        out = torch.cat((out, out2), dim=1)
    return out


# --------------------------------------------------------------------------- #
# Input normalisation / phase helpers
def _complex_instance_norm(
    z: torch.Tensor, center: bool = True, norm_mag: bool = True, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Per-sample (B, C, T) complex centering and optional magnitude normalisation.

    Returns (z_norm, log_magnitude). The magnitude token is log1p of the global
    mean |z| before normalisation so the head can still recover absolute scale.
    """
    log_magnitude = None
    if center:
        mean_real = z.real.mean(dim=-1, keepdim=True)
        mean_imag = z.imag.mean(dim=-1, keepdim=True)
        z = torch.complex(z.real - mean_real, z.imag - mean_imag)

    if norm_mag:
        mag_scale = z.abs().mean(dim=(1, 2), keepdim=True)
        z = z / (mag_scale + eps)
        log_magnitude = torch.log1p(mag_scale.squeeze(-1).squeeze(-1)).unsqueeze(1)

    return z, log_magnitude


def _phase_slopes_threeband(
    phi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute wrapped phase slopes in three bands (low/mid/high) defined by
    absolute frequency thresholds (<64 Hz, 64–512 Hz, >512 Hz) on the FD grid.
    Uses the same grid as the dataset, including after striding.

    phi: (B, C, T)
    Returns three tensors shaped (B, C).
    """
    dphi = phi[..., 1:] - phi[..., :-1]
    dphi = torch.remainder(dphi + math.pi, 2 * math.pi) - math.pi  # wrap to (-pi, pi]

    grid = torch.as_tensor(_FREQS_DS, device=phi.device, dtype=torch.float32)
    freqs = F.interpolate(grid[None, None], size=phi.size(-1), mode="linear",
                          align_corners=True)[0, 0, 1:]
    low_mask = freqs < 64.0
    mid_mask = (freqs >= 64.0) & (freqs < 512.0)
    high_mask = freqs >= 512.0

    def _band_mean(mask: torch.Tensor) -> torch.Tensor:
        if mask.any():
            return (dphi * mask.to(dphi.dtype)).sum(dim=-1) / mask.sum()
        return dphi.mean(dim=-1)

    dphi_low = _band_mean(low_mask)
    dphi_mid = _band_mean(mid_mask)
    dphi_high = _band_mean(high_mask)

    return dphi_low, dphi_mid, dphi_high


# --------------------------------------------------------------------------- #
# Activation helpers
def quantize_mag(z: torch.Tensor, levels: int = 16) -> torch.Tensor:
    """
    Quantise the magnitude of a complex tensor to `levels` bins while keeping
    the phase unchanged. Useful to regularise large activations during ES
    exploration. No-op if the tensor is all zeros.
    """
    if levels <= 0:
        raise ValueError("levels must be positive")
    r = z.abs()
    r_max = r.detach().max()
    step = (r_max + 1e-8) / float(levels)
    q = torch.round(r / step) * step
    return q * z / (r + 1e-8)


class ClippedModReLU(cvnn.modReLU):
    """
    modReLU variant that clamps magnitudes before gating to improve robustness
    under large ES perturbations.
    """

    def __init__(self, max_mag: float = 5.0, bias: float = -0.1):
        super().__init__(bias=bias)
        self.max_mag = max_mag

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.abs(z)
        r_clamped = torch.clamp(r, max=self.max_mag)
        b = getattr(self, "bias", 0.0)
        s = F.relu(r_clamped + b) / (r_clamped + 1e-8)
        return s * z


class PhaseGate(nn.Module):
    """
    Phase-preserving gate: scales unit-magnitude phase tokens with a sigmoid
    of the magnitude. Keeps the output on the unit circle.

    Added slope to let ES open/close the gate more flexibly under noise.
    """

    def __init__(self, bias: float = 0.0, slope: float = 1.0):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        self.slope = nn.Parameter(torch.tensor(slope, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.abs(z)
        phi = torch.angle(z)
        gate = torch.sigmoid(self.slope * r + self.bias)
        return gate * torch.exp(1j * phi)


def make_complex_activation(name: str, **kw) -> nn.Module:
    """
    Factory for complex activations used inside CVNN blocks.
    """
    name = name.lower()
    if name == "modrelu":
        return SafeModReLU(bias=kw.get("bias", -0.1))
    if name == "clipped_modrelu":
        return ClippedModReLU(bias=kw.get("bias", -0.1), max_mag=kw.get("max_mag", 5.0))
    if name == "phase_gate":
        return PhaseGate(bias=kw.get("bias", -0.1), slope=kw.get("slope", 1.0))
    raise ValueError(f"Unknown activation: {name}")


# --------------------------------------------------------------------------- #
# Building blocks and models


class MultiScaleCResBlock(nn.Module):
    """
    Complex residual block with parallel receptive fields and configurable
    activation/quantisation. Mirrors the version in ``cvnn_models`` but adds:
      - activation: choose between modReLU, clipped modReLU, or PhaseGate
      - optional magnitude quantisation after branch merge
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        stride: int = 1,
        conv_type: str = "wfm",
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 1, 2),
        dropout: float | None = 0.1,
        use_se: bool = True,
        activation: str = "modrelu",
        use_mag_quant: bool = False,
        mag_levels: int = 16,
        act_kwargs: dict | None = None,
    ):
        super().__init__()
        assert len(kernels) == len(dilations), "kernels and dilations must align"
        Conv = cvnn.wFMConv1d if conv_type == "wfm" else cvnn.Conv1d
        self._c_out = c_out
        self.use_mag_quant = use_mag_quant
        self.mag_levels = mag_levels

        self.branches = nn.ModuleList()
        for k, d in zip(kernels, dilations):
            if conv_type == "wfm":
                # wFMConv1d has no dilation arg; emulate dilation with a larger kernel.
                k_eff = 1 + (k - 1) * d
                pad = (k_eff - 1) // 2
                self.branches.append(
                    Conv(c_in, c_out, kernel_size=k_eff, stride=stride, padding=pad)
                )
            else:
                pad = ((k - 1) // 2) * d
                self.branches.append(
                    Conv(
                        c_in,
                        c_out,
                        kernel_size=k,
                        stride=stride,
                        padding=pad,
                        dilation=d,
                    )
                )

        self.bn_merge = SimpleComplexBN1d(c_out * len(self.branches))
        self.bottleneck = cvnn.Conv1d(c_out * len(self.branches), c_out, kernel_size=1)
        self.bn_out = SimpleComplexBN1d(c_out)
        self.act = make_complex_activation(activation, **(act_kwargs or {}))
        self.drop = cvnn.Dropout(dropout) if dropout else nn.Identity()
        self.se = ComplexSE(c_out) if use_se else nn.Identity()

        self.proj = (
            Conv(c_in, c_out, kernel_size=1, stride=stride)
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, z: torch.Tensor, *, _convs=None, _prefix="") -> torch.Tensor:
        def convolve(layer, x, name):
            factors = _convs.get(f"{_prefix}{name}.conv.weight") if _convs else None
            if factors is None:
                return layer(x)
            return _conv1d_lora_forward_any(layer, x, *factors)

        branches: list[torch.Tensor] = []
        for idx, branch in enumerate(self.branches):
            o = convolve(branch, z, f"branches.{idx}")
            if o.dim() == 2 and o.shape[0] == self._c_out:
                o = o.unsqueeze(0)  # restore batch dim for batch=1 case
            if o.dim() != 3:
                raise RuntimeError(
                    f"Expected 3D tensor from branch, got shape {o.shape}"
                )
            if o.shape[1] == self._c_out:
                pass
            elif o.shape[2] == self._c_out:
                o = o.transpose(1, 2).contiguous()
            else:
                raise RuntimeError(
                    f"Unexpected branch shape {o.shape}; cannot find channel dim = {self._c_out}"
                )
            branches.append(o)

        x = torch.cat(branches, dim=1)
        if self.use_mag_quant:
            x = quantize_mag(x, levels=self.mag_levels)
        x = self.bn_merge(x)
        x = self.act(x)
        x = convolve(self.bottleneck, x, "bottleneck")
        x = self.se(x)
        x = self.drop(self.bn_out(x))

        res = convolve(self.proj, z, "proj")
        return self.act(x + res)


class MultiScaleCResBlockLoRA(MultiScaleCResBlock):
    """Use the standard block, with a factored correction for complex kernels."""

    def forward_fast(self, z, low_rank, sigma, block_idx=0):
        return _lora_call(self, (z,), low_rank, sigma, prefix=f"encoder.{block_idx}.")


class GlitchNetMSRes(nn.Module):
    """
    ES-ready multi-scale complex residual CNN (baseline size).
    Behaviour matches ``cvnn_models.GlitchNetMSRes`` when using defaults.
    """

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128),
        strides: Sequence[int] = (1, 2, 2, 2),
        pool_size: int = 4,
        conv_type: str = "wfm",
        dropout: float | None = 0.10,
        use_se: bool = True,
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 1, 2),
        activation: str = "modrelu",
        edge_clamp: bool = False,
        use_mag_quant: bool = False,
        mag_levels: int = 16,
        act_kwargs: dict | None = None,
        inst_norm: bool = True,
        norm_mag: bool = True,
        phi_head: str = "angle",
        two_component: bool = False,
    ):
        super().__init__()
        assert len(channels) == len(strides)
        self.conv_layers = nn.ModuleList()
        c_in = 1
        n_blocks = len(channels) * 2
        block_idx = 0
        for c_out, st in zip(channels, strides):
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, n_blocks - 1)
                else activation
            )
            self.conv_layers.append(
                MultiScaleCResBlock(
                    c_in,
                    c_out,
                    stride=st,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            block_idx += 1
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, n_blocks - 1)
                else activation
            )
            self.conv_layers.append(
                MultiScaleCResBlock(
                    c_out,
                    c_out,
                    stride=1,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            c_in = c_out
            block_idx += 1

        self.gap = cvnn.AdaptiveAvgPool1d(pool_size)

        self.inst_norm = inst_norm
        self.norm_mag = norm_mag

        feat_dim = 2 * channels[-1] * pool_size + 3 * channels[-1] + 2
        self.out = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout if dropout else 0.0),
            nn.Linear(256, 13),
        )

    def __len__(self) -> int:
        # Matches nn.Module semantics but makes length explicit for helpers expecting len()
        return len(self.conv_layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            z = z.unsqueeze(1)

        # Per-sample complex centering / magnitude normalisation
        z, log_magnitude = _complex_instance_norm(
            z, center=self.inst_norm, norm_mag=self.norm_mag
        )
        if log_magnitude is None:
            log_magnitude = torch.zeros(
                (z.shape[0], 1), device=z.device, dtype=z.real.dtype
            )

        for block in self.conv_layers:
            z = block(z)

        phi = torch.angle(z)
        slope_low, slope_mid, slope_high = _phase_slopes_threeband(phi)

        phase_token = torch.atan2(
            z.imag.mean(dim=(1, 2)), z.real.mean(dim=(1, 2))
        ).unsqueeze(1)
        phase_token = torch.sin(phase_token)

        pooled = self.gap(z)
        feats = torch.cat(
            (
                pooled.real.flatten(1),
                pooled.imag.flatten(1),
                slope_low,
                slope_mid,
                slope_high,
                phase_token,
                log_magnitude,
            ),
            dim=1,
        )
        return self.out(feats.float())


class GlitchNetMSResSmall(nn.Module):
    """
    Lightweight GlitchNet variant for ES sweeps.
    Shares the same head/output semantics (13 real outputs).
    """

    def __init__(
        self,
        channels: Sequence[int] = (8, 16, 32),
        strides: Sequence[int] = (1, 2, 2),
        pool_size: int = 2,
        conv_type: str = "wfm",
        dropout: float | None = 0.05,
        use_se: bool = False,
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 1, 2),
        activation: str = "modrelu",
        edge_clamp: bool = False,
        use_mag_quant: bool = False,
        mag_levels: int = 16,
        act_kwargs: dict | None = None,
        inst_norm: bool = True,
        norm_mag: bool = True,
    ):
        super().__init__()
        assert len(channels) == len(strides)
        self.conv_layers = nn.ModuleList()
        c_in = 1
        n_blocks = len(channels) * 2
        block_idx = 0
        for c_out, st in zip(channels, strides):
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, n_blocks - 1)
                else activation
            )
            self.conv_layers.append(
                MultiScaleCResBlock(
                    c_in,
                    c_out,
                    stride=st,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            block_idx += 1
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, n_blocks - 1)
                else activation
            )
            self.conv_layers.append(
                MultiScaleCResBlock(
                    c_out,
                    c_out,
                    stride=1,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            c_in = c_out
            block_idx += 1

        self.gap = cvnn.AdaptiveAvgPool1d(pool_size)
        self.inst_norm = inst_norm
        self.norm_mag = norm_mag

        feat_dim = 2 * channels[-1] * pool_size + 3 * channels[-1] + 2
        self.out = nn.Sequential(
            nn.Linear(feat_dim, 192),
            nn.ReLU(),
            nn.Dropout(dropout if dropout else 0.0),
            nn.Linear(192, 13),
        )

    def __len__(self) -> int:
        return len(self.conv_layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            z = z.unsqueeze(1)

        z, log_magnitude = _complex_instance_norm(
            z, center=self.inst_norm, norm_mag=self.norm_mag
        )
        if log_magnitude is None:
            log_magnitude = torch.zeros(
                (z.shape[0], 1), device=z.device, dtype=z.real.dtype
            )

        for block in self.conv_layers:
            z = block(z)

        phi = torch.angle(z)
        slope_low, slope_mid, slope_high = _phase_slopes_threeband(phi)

        phase_token = torch.atan2(
            z.imag.mean(dim=(1, 2)), z.real.mean(dim=(1, 2))
        ).unsqueeze(1)
        phase_token = torch.sin(phase_token)

        pooled = self.gap(z)
        feats = torch.cat(
            (
                pooled.real.flatten(1),
                pooled.imag.flatten(1),
                slope_low,
                slope_mid,
                slope_high,
                phase_token,
                log_magnitude,
            ),
            dim=1,
        )
        return self.out(feats.float())


class GlitchParamUNet(nn.Module):
    """
    Complex U-Net-style CNN that predicts the 5 quasi-physical glitch parameters
    (log_amp, phase, log_f0, log_gamma, t0) from frequency-domain inputs.
    """

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128),
        strides: Sequence[int] = (1, 2, 2, 2),
        pool_size: int = 4,
        conv_type: str = "wfm",
        dropout: float | None = 0.1,
        use_se: bool = True,
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 1, 2),
        activation: str = "modrelu",
        edge_clamp: bool = False,
        use_mag_quant: bool = False,
        mag_levels: int = 16,
        act_kwargs: dict | None = None,
        inst_norm: bool = True,
        norm_mag: bool = True,
        phi_head: str = "angle",
        two_component: bool = False,
    ):
        super().__init__()
        assert len(channels) == len(strides), "channels and strides must align"
        Conv = cvnn.wFMConv1d if conv_type == "wfm" else cvnn.Conv1d
        act_kwargs = act_kwargs or {}

        n_enc = len(channels)
        n_dec = max(len(channels) - 1, 0)
        total_blocks = n_enc + n_dec + 1  # encoder + decoder + bottleneck
        block_idx = 0

        self.encoder = nn.ModuleList()
        c_in = 1
        for c_out, st in zip(channels, strides):
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, total_blocks - 1)
                else activation
            )
            self.encoder.append(
                MultiScaleCResBlock(
                    c_in,
                    c_out,
                    stride=st,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            block_idx += 1
            c_in = c_out

        use_act = (
            "clipped_modrelu"
            if edge_clamp and block_idx in (0, total_blocks - 1)
            else activation
        )
        self.bottleneck = MultiScaleCResBlock(
            c_in,
            c_in,
            stride=1,
            conv_type=conv_type,
            kernels=kernels,
            dilations=dilations,
            dropout=dropout,
            use_se=use_se,
            activation=use_act,
            use_mag_quant=use_mag_quant,
            mag_levels=mag_levels,
            act_kwargs=act_kwargs,
        )
        block_idx += 1

        self.up_convs = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for c_skip in reversed(channels[:-1]):
            use_act = (
                "clipped_modrelu"
                if edge_clamp and block_idx in (0, total_blocks - 1)
                else activation
            )
            self.up_convs.append(Conv(c_in, c_skip, kernel_size=3, padding=1))
            self.decoder.append(
                MultiScaleCResBlock(
                    c_skip + c_skip,
                    c_skip,
                    stride=1,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            c_in = c_skip
            block_idx += 1

        self.gap = cvnn.AdaptiveAvgPool1d(pool_size)
        self.inst_norm = inst_norm
        self.norm_mag = norm_mag

        feat_dim = 2 * channels[0] * pool_size + 3 * channels[0] + 2
        hidden = 256
        drop_p = dropout if dropout else 0.0
        self.phi_head = _normalize_phi_head(phi_head)
        self.two_component = bool(two_component)
        self.head_shared = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(drop_p),
        )
        self.head_env = nn.Linear(hidden, 3)  # log_amp, log_f0, log_gamma
        self.head_shift = nn.Linear(hidden, 3 if self.phi_head == "sincos" else 2)
        if self.two_component:
            self.head_env2 = nn.Linear(hidden, 3)
            self.head_shift2 = nn.Linear(hidden, 2)
        else:
            self.head_env2 = None
            self.head_shift2 = None

    @staticmethod
    def _complex_interp(z: torch.Tensor, target_length: int) -> torch.Tensor:
        real = F.interpolate(
            z.real, size=target_length, mode="linear", align_corners=False
        )
        imag = F.interpolate(
            z.imag, size=target_length, mode="linear", align_corners=False
        )
        return torch.complex(real, imag)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            z = z.unsqueeze(1)
        if z.dim() != 3:
            raise ValueError(f"Expected input of shape (B, C, T), got {z.shape}")

        z, log_magnitude = _complex_instance_norm(
            z, center=self.inst_norm, norm_mag=self.norm_mag
        )
        if log_magnitude is None:
            log_magnitude = torch.zeros(
                (z.shape[0], 1), device=z.device, dtype=z.real.dtype
            )

        skips: list[torch.Tensor] = []
        for block in self.encoder:
            z = block(z)
            skips.append(z)

        z = self.bottleneck(z)

        for up_conv, dec_block, skip in zip(
            self.up_convs, self.decoder, reversed(skips[:-1])
        ):
            z = self._complex_interp(z, target_length=skip.shape[-1])
            z = up_conv(z)
            if z.dim() == 2:
                z = z.unsqueeze(0)
            if z.dim() != 3:
                raise RuntimeError(f"Expected 3D tensor after upsample, got {z.shape}")
            z = torch.cat((z, skip), dim=1)
            z = dec_block(z)

        phi = torch.angle(z)
        slope_low, slope_mid, slope_high = _phase_slopes_threeband(phi)

        phase_token = torch.atan2(z.imag.mean(dim=(1, 2)), z.real.mean(dim=(1, 2)))
        phase_token = torch.sin(phase_token).unsqueeze(1)

        pooled = self.gap(z)
        feats = torch.cat(
            (
                pooled.real.flatten(1),
                pooled.imag.flatten(1),
                slope_low,
                slope_mid,
                slope_high,
                phase_token,
                log_magnitude,
            ),
            dim=1,
        )
        shared = self.head_shared(feats.float())
        env = self.head_env(shared)
        shift = self.head_shift(shared)
        env2 = self.head_env2(shared) if self.head_env2 is not None else None
        shift2 = self.head_shift2(shared) if self.head_shift2 is not None else None
        return _pack_param5_outputs(
            env, shift, self.phi_head, env2=env2, shift2=shift2
        )


class GlitchParamEncoder(nn.Module):
    """
    Encoder-only complex CNN that predicts a 5D parameter vector from
    frequency-domain inputs.

    Semantics of the 5 parameters (e.g. log_amp, phase, log_f0, log_gamma, t0)
    and their scaling are determined by the data pipeline. The network just
    outputs a 5D real-valued vector.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128, 256),
        strides: Sequence[int] = (1, 2, 2, 2),
        pool_size: int = 4,
        conv_type: str = "wfm",
        dropout: float | None = 0.1,
        use_se: bool = True,
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 1, 2),
        activation: str = "modrelu",
        edge_clamp: bool = False,
        use_mag_quant: bool = False,
        mag_levels: int = 16,
        act_kwargs: dict | None = None,
        inst_norm: bool = True,
        norm_mag: bool = True,
        use_freq_channel: bool = True,
        use_fast_lora_conv: bool = False,
        phi_head: str = "angle",
        two_component: bool = False,
        basis_mode: str = "off",
        basis_size: int = 4,
        basis_init: str = "small_random",
        basis_norm: str = "unit_energy",
    ):
        super().__init__()
        assert len(channels) == len(strides), "channels and strides must align"
        act_kwargs = act_kwargs or {}

        self.use_fast_lora_conv = bool(use_fast_lora_conv)
        if use_fast_lora_conv:
            if isinstance(self, GlitchParamEncoderLoRA):
                dropout = None
            else:
                # Preserve the standard encoder's historical kernel selection.
                conv_type = "conv"

        self.encoder = nn.ModuleList()
        self.use_freq_channel = use_freq_channel
        c_in = 2 if self.use_freq_channel else 1
        n_blocks = len(channels)
        Block = MultiScaleCResBlockLoRA if use_fast_lora_conv else MultiScaleCResBlock

        # Encoder: stack of blocks with optional downsampling
        for idx, (c_out, st) in enumerate(zip(channels, strides)):
            use_act = (
                "clipped_modrelu"
                if edge_clamp and idx in (0, n_blocks - 1)
                else activation
            )
            self.encoder.append(
                Block(
                    c_in,
                    c_out,
                    stride=st,
                    conv_type=conv_type,
                    kernels=kernels,
                    dilations=dilations,
                    dropout=dropout,
                    use_se=use_se,
                    activation=use_act,
                    use_mag_quant=use_mag_quant,
                    mag_levels=mag_levels,
                    act_kwargs=act_kwargs,
                )
            )
            c_in = c_out

        self.gap = cvnn.AdaptiveAvgPool1d(pool_size)

        # Final encoder channels
        c_final = channels[-1]
        # Features = pooled real/imag + 3 phase-slope bands + phase token + mag token
        self.inst_norm = inst_norm
        self.norm_mag = norm_mag
        feat_dim = 2 * c_final * pool_size + 3 * c_final + 2

        hidden = 256
        drop_p = dropout if dropout else 0.0
        self.phi_head = _normalize_phi_head(phi_head)
        self.two_component = bool(two_component)
        self.basis_mode = str(basis_mode).lower()
        self.basis_size = int(basis_size)
        self.basis_init = str(basis_init).lower()
        self.basis_norm = str(basis_norm).lower()
        if self.basis_mode not in {"off", "learned"}:
            raise ValueError(f"Unsupported basis_mode '{basis_mode}'")
        if self.basis_norm not in {"none", "unit_energy"}:
            raise ValueError(f"Unsupported basis_norm '{basis_norm}'")
        if self.basis_mode == "learned" and self.basis_size < 1:
            raise ValueError("basis_size must be >= 1 when basis_mode=learned")
        self.head_shared = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(drop_p),
        )
        self.head_env = nn.Linear(hidden, 3)  # log_amp, log_f0, log_gamma
        self.head_shift = nn.Linear(hidden, 3 if self.phi_head == "sincos" else 2)
        if self.two_component:
            self.head_env2 = nn.Linear(hidden, 3)
            self.head_shift2 = nn.Linear(hidden, 2)
        else:
            self.head_env2 = None
            self.head_shift2 = None
        if self.basis_mode == "learned":
            self.head_basis = nn.Linear(hidden, 2 * self.basis_size)
            basis_bins = 513
            if self.basis_init == "zero":
                basis_re = torch.zeros(self.basis_size, basis_bins)
                basis_im = torch.zeros(self.basis_size, basis_bins)
            else:
                basis_re = 1e-3 * torch.randn(self.basis_size, basis_bins)
                basis_im = 1e-3 * torch.randn(self.basis_size, basis_bins)
            self.basis_re = nn.Parameter(basis_re)
            self.basis_im = nn.Parameter(basis_im)
        else:
            self.head_basis = None
            self.basis_re = None
            self.basis_im = None

    def forward(
        self, z: torch.Tensor, freq_feat: torch.Tensor | None = None, *, _convs=None
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z : complex tensor, shape (B, T) or (B, C, T)
        freq_feat : optional real tensor with frequency features,
                    shape (F,) or (1,1,F); required if use_freq_channel=True.
        """
        # z: (B, T) or (B, C, T), complex
        if z.dim() == 2:
            z = z.unsqueeze(1)
        if z.dim() != 3:
            raise ValueError(f"Expected input of shape (B, C, T), got {z.shape}")

        if self.use_freq_channel:
            if freq_feat is None:
                # Graceful fallback: use zero frequency feature to avoid crashing legacy call sites.
                freq_feat_ = torch.zeros(
                    (1, 1, z.shape[-1]), device=z.device, dtype=z.real.dtype
                )
            elif freq_feat.dim() == 1:
                freq_feat_ = freq_feat[None, None, :]
            elif freq_feat.dim() == 3:
                freq_feat_ = freq_feat
            else:
                raise ValueError("freq_feat must have shape (F,) or (1,1,F)")
            if freq_feat_.shape[-1] != z.shape[-1]:
                raise ValueError(
                    f"freq_feat length {freq_feat_.shape[-1]} must match input T {z.shape[-1]}"
                )
            B = z.shape[0]
            freq_feat_ = freq_feat_.to(z.device, dtype=z.real.dtype).expand(B, -1, -1)
            freq_complex = torch.complex(freq_feat_, torch.zeros_like(freq_feat_))
            z = torch.cat([z, freq_complex], dim=1)

        z, log_magnitude = _complex_instance_norm(
            z, center=self.inst_norm, norm_mag=self.norm_mag
        )
        if log_magnitude is None:
            log_magnitude = torch.zeros(
                (z.shape[0], 1), device=z.device, dtype=z.real.dtype
            )

        # Encoder
        for idx, block in enumerate(self.encoder):
            z = block(z, _convs=_convs, _prefix=f"encoder.{idx}.")

        # Phase-based statistics from final encoder output
        phi = torch.angle(z)  # (B, C_final, T_enc)
        slope_low, slope_mid, slope_high = _phase_slopes_threeband(
            phi
        )  # each (B, C_final)

        # Global "phase token": direction of mean complex value
        mean_real = z.real.mean(dim=(1, 2))
        mean_imag = z.imag.mean(dim=(1, 2))
        phase_token = torch.atan2(mean_imag, mean_real)
        phase_token = torch.sin(phase_token).unsqueeze(1)  # (B, 1)

        # Global average pooling over time
        pooled = self.gap(z)  # (B, C_final, pool_size)

        feats = torch.cat(
            (
                pooled.real.flatten(1),
                pooled.imag.flatten(1),
                slope_low,
                slope_mid,
                slope_high,
                phase_token,
                log_magnitude,
            ),
            dim=1,
        )

        shared = self.head_shared(feats.float())
        env = self.head_env(shared)
        shift = self.head_shift(shared)
        env2 = self.head_env2(shared) if self.head_env2 is not None else None
        shift2 = self.head_shift2(shared) if self.head_shift2 is not None else None
        out = _pack_param5_outputs(
            env, shift, self.phi_head, env2=env2, shift2=shift2
        )
        if self.head_basis is not None:
            out = torch.cat((out, self.head_basis(shared)), dim=1)
        return out


def _phase_activation(z: torch.Tensor, *, radial: bool) -> torch.Tensor:
    """Gate paired quadratures by their shared magnitude or apply SiLU per component."""
    if not radial:
        return torch.complex(F.silu(z.real), F.silu(z.imag)) if z.is_complex() else F.silu(z)
    if z.is_complex():
        return z * torch.sigmoid(z.abs())
    # Free real filters store all real channels before their imaginary partners.
    magnitude = torch.linalg.vector_norm(z.unflatten(1, (2, -1)), dim=1)
    return z * magnitude.sigmoid().repeat(1, 2, 1)


class WaveformCNN(nn.Module):
    """Predict a glitch directly, as a correction, or jointly with a merger."""

    variants = ("real", "complex", "radial", "cartesian", "split", "mask", "blind")

    @staticmethod
    def variant_from_flags(complex_conv: bool, radial: bool) -> str:
        """Translate the flags used by older callers and saved checkpoints."""
        if complex_conv and radial:
            raise ValueError("Choose one waveform variant")
        if complex_conv:
            return "complex"
        return "radial" if radial else "real"

    @classmethod
    def validate_variant(cls, variant: str, *, joint: bool, evolution: str | None) -> None:
        if variant not in cls.variants:
            raise ValueError(f"Unknown waveform variant: {variant}")
        if evolution is not None and (not joint or evolution not in ("curvature", "magnitude")):
            raise ValueError("Phase features require a joint model and curvature or magnitude")
        if variant in ("mask", "blind") and (not joint or evolution):
            raise ValueError("Magnitude-only inputs require joint estimation without phase features")

    def __init__(
        self, *, correction: bool, joint: bool = False, evolution: str | None = None,
        variant: str | None = None, complex_conv: bool = False, radial: bool = False,
    ):
        super().__init__()
        if variant is None:
            variant = self.variant_from_flags(complex_conv, radial)
        elif radial or complex_conv:
            raise ValueError("Choose one waveform variant")
        self.validate_variant(variant, joint=joint, evolution=evolution)
        if joint and correction:
            raise ValueError("Joint estimation uses measured strain alone")

        self.variant = variant
        self.radial = variant == "radial"
        self.complex_conv = variant in ("complex", "split")
        self.magnitude_only = variant in ("mask", "blind")
        self.evolution = evolution
        self.correction = correction
        self.joint = joint
        if joint:
            # Zero time is at index 0. Keep ±96 samples and taper smoothly to zero at ±256.
            lag = torch.arange(-512, 512).roll(512).abs()
            self.register_buffer("taper", torch.sin((256 - lag).div(160).clamp(0, 1) * (math.pi / 2)).square())

        width, channels, dtype = (17, 1, torch.complex64) if self.complex_conv else (24, 2, torch.float32)
        inputs = 1 if self.magnitude_only else channels * (3 if evolution else 1 + correction)
        outputs = 2 if self.variant == "mask" else channels * (1 + joint)
        sizes = [inputs, *([width] * 6), outputs]
        self.layers = nn.ModuleList(
            nn.Conv1d(a, b, 5, padding=2*d, dilation=d, bias=self.variant == "real", dtype=dtype)
            for a, b, d in zip(sizes[:-1], sizes[1:], (1, 2, 4, 8, 4, 2, 1), strict=True)
        )

    def _phase_channels(self, z):
        """Add the phase second difference to the central phase, cancelling linear delay."""
        unit = z / (1 + z.abs().square()).sqrt()
        channels = [z]
        for d in (1, 3):
            pair = F.pad(unit[..., :-2*d] * unit[..., 2*d:], (d, d))
            channels.append(pair * z.conj() if self.evolution == "curvature" else pair.abs() * z)
        return torch.cat(channels, 1)

    def _predict_spectrum(self, spectrum):
        """Map interior frequency bins to one complex spectrum per head."""
        z = self._phase_channels(spectrum) if self.evolution else spectrum
        if self.magnitude_only:
            z = z.abs()
        elif not self.complex_conv:
            z = torch.cat((z.real, z.imag), 1)

        radial_gate = self.variant in ("complex", "radial")
        for layer in self.layers[:-1]:
            z = _phase_activation(layer(z), radial=radial_gate)
        z = self.layers[-1](z)
        if self.variant == "mask":
            return z.abs() * spectrum.sgn()
        return z if self.complex_conv else torch.complex(*z.chunk(2, dim=1))

    def forward(self, data, fit=None, *, components=False, rotation=None):
        if components and not self.joint:
            raise ValueError("Only joint estimation returns both components")
        if self.correction and fit is None:
            raise ValueError("A correction requires an analytic fit")
        inputs = torch.stack((data, fit), 1) if self.correction else data[:, None]
        spectrum = inputs[..., 1:-1]
        if rotation is None:
            z = self._predict_spectrum(spectrum)
        else:
            # Undo the probe on both heads before the fixed time-domain taper.
            phase = rotation[:, None, 1:-1]
            z = self._predict_spectrum(spectrum * phase) * phase.conj()
        if self.joint:
            # A complex transform of positive frequencies preserves common phase rotations.
            pulse = torch.fft.ifft(F.pad(z[:, 0], (1, 0)), n=1024)
            glitch = F.pad(torch.fft.fft(pulse * self.taper)[:, 1:512], (1, 1))
            return (glitch, F.pad(z[:, 1], (1, 1))) if components else glitch
        pred = z[:, 0]
        return F.pad(pred + fit[:, 1:-1] if self.correction else pred, (1, 1))


class PhaseBenchmarkCNN(nn.Module):
    """Matched-depth controls with approximately 15k trainable real scalars each."""

    def __init__(self, variant: str):
        super().__init__()
        if USE_LOG_FREQ_GRID:
            raise ValueError("Phase comparisons require the native rFFT grid")
        self.variant = variant
        self.equivariant = variant in {"phase_equivariant", "phase_hybrid"}
        self.complex_conv = self.equivariant or variant == "phase_complex"
        width = 24 if self.equivariant else 21 if self.complex_conv else 32
        inputs = 2 if variant == "phase_real" else 1
        dtype = torch.complex64 if self.complex_conv else torch.float32
        self.layers = nn.ModuleList(
            nn.Conv1d(c, width, 5, stride=2, padding=2, bias=not self.equivariant, dtype=dtype)
            for c in (inputs, width, width)
        )
        features = width * 8 * (2 if variant == "phase_complex" else 1)
        outputs = 3 if variant == "phase_hybrid" else 4 if self.equivariant else 6
        self.head = nn.Sequential(nn.Linear(features, 16), nn.SiLU(), nn.Linear(16, outputs))
        if variant == "phase_equivariant":
            self.phase = nn.Linear(features, 1, dtype=torch.complex64, bias=False)

    def configure_dataset(self, ds):
        if self.variant != "phase_hybrid":
            return
        device = self.layers[0].weight.device
        fs = ds.get_feature_scalers()
        for name, values in (("freqs", ds.get_freqs()), ("scales", ds.get_target_scalers()),
                             ("rms", fs["real"][1])):
            self.register_buffer(name, torch.as_tensor(values, device=device, dtype=torch.float32),
                                 persistent=False)

    def forward(self, x, detector_ctx=None):
        if x.ndim == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.ndim != 2 or not x.is_complex():
            raise ValueError("Expected one complex spectrum per event")
        # Give every control the same continuous-phase bins, including time-domain input.
        x = x.clone()
        x[:, [0, -1]] = 0
        z = x[:, None]
        if self.variant == "phase_real":
            z = torch.stack((x.real, x.imag), dim=1)
        elif self.variant == "phase_magnitude":
            z = z.abs()
        elif self.variant == "phase_time":
            z = torch.fft.irfft(z, norm="ortho")
        for conv in self.layers:
            z = _phase_activation(conv(z), radial=self.equivariant)

        def pool(t):
            return F.adaptive_avg_pool1d(t, 8).flatten(1)

        if not self.equivariant:
            return self.head(pool(torch.cat((z.real, z.imag), 1) if self.complex_conv else z))
        invariant = self.head(pool(z.abs()))
        if self.variant == "phase_equivariant":
            c = self.phase(torch.complex(pool(z.real), pool(z.imag))).squeeze(-1)
            log_amp, shape = invariant[:, 0], invariant[:, 1:]
        else:
            if detector_ctx is None or "invasd" not in detector_ctx or not hasattr(self, "rms"):
                raise ValueError("Configure the hybrid model with dataset scales and supply event invasd")
            from .es.losses import clamp_param5_phys
            shape = invariant
            f, g, t = (shape * self.scales[2:, 1] + self.scales[2:, 0]).unbind(-1)
            one = torch.ones_like(f)
            phys = clamp_param5_phys(torch.stack((one, one * 0, f.expm1(), g.expm1(), t), -1))
            unit = torch_fglitch_from_sample(*phys.unbind(-1), self.freqs, detector_ctx["invasd"])
            c = project_complex_amplitude(x * self.rms, unit)
            log_amp = (c.abs().log1p() - self.scales[0, 0]) / self.scales[0, 1]
        phase = c / c.abs().clamp_min(1e-8)
        return torch.cat((torch.stack((log_amp, phase.imag, phase.real), -1), shape), -1)


class RelativePositionBias1D(nn.Module):
    """
    Learnable relative positional bias over a single axis (frequency bins).
    """

    def __init__(self, num_heads: int, max_distance: int = 256) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.max_distance = int(max(1, max_distance))
        self.table = nn.Embedding(2 * self.max_distance + 1, self.num_heads)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        # positions: (L,)
        rel = positions.view(-1, 1) - positions.view(1, -1)
        rel = rel.clamp(min=-self.max_distance, max=self.max_distance)
        rel = rel + self.max_distance
        bias = self.table(rel.long())  # (L, L, H)
        return bias.permute(2, 0, 1).contiguous()  # (H, L, L)


class RelativeLogFreqBias1D(nn.Module):
    """
    Learnable relative positional bias bucketed by signed log-frequency distance.
    """

    def __init__(
        self,
        num_heads: int,
        num_buckets: int = 48,
        max_log_distance: float = math.log(8.0),
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.num_buckets = int(max(2, num_buckets))
        self.max_log_distance = float(max(1e-6, max_log_distance))
        self.eps = float(max(1e-20, eps))
        self.table = nn.Embedding(2 * self.num_buckets + 1, self.num_heads)

    def _bucket_indices_from_freq(self, freqs_hz: torch.Tensor) -> torch.Tensor:
        f = freqs_hz.to(dtype=torch.float32).clamp_min(self.eps)
        log_f = torch.log(f)
        rel = log_f.view(-1, 1) - log_f.view(1, -1)
        rel = rel.clamp(min=-self.max_log_distance, max=self.max_log_distance)
        center = int(self.num_buckets)
        abs_idx = torch.floor(
            (rel.abs() / self.max_log_distance) * float(self.num_buckets)
        ).long()
        abs_idx = abs_idx.clamp(min=0, max=self.num_buckets - 1)
        idx = torch.full_like(abs_idx, fill_value=center)
        pos = rel > 0
        neg = rel < 0
        idx[pos] = center + 1 + abs_idx[pos]
        idx[neg] = center - 1 - abs_idx[neg]
        return idx

    def forward(self, freqs_hz: torch.Tensor) -> torch.Tensor:
        idx = self._bucket_indices_from_freq(freqs_hz)
        bias = self.table(idx.long())  # (L, L, H)
        return bias.permute(2, 0, 1).contiguous()  # (H, L, L)


class RelativePositionBias2D(nn.Module):
    """
    Relative positional bias over time-frequency token grids.
    """

    def __init__(self, num_heads: int, max_time_distance: int = 64, max_freq_distance: int = 256) -> None:
        super().__init__()
        self.time_bias = RelativePositionBias1D(num_heads, max_distance=max_time_distance)
        self.freq_bias = RelativePositionBias1D(num_heads, max_distance=max_freq_distance)

    def forward(self, time_positions: torch.Tensor, freq_positions: torch.Tensor) -> torch.Tensor:
        t_bias = self.time_bias(time_positions)
        f_bias = self.freq_bias(freq_positions)
        return t_bias + f_bias


class SpectralSelfAttention(nn.Module):
    """
    Multi-head self-attention with optional complex-aware score construction.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        score_mode: str = "standard",
        complex_score_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        score_mode = str(score_mode).lower()
        if score_mode not in {"standard", "complex"}:
            raise ValueError(f"Unsupported score_mode '{score_mode}'")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.score_mode = score_mode
        self.complex_score_alpha = float(complex_score_alpha)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(dropout))
        self.out_drop = nn.Dropout(float(dropout))

    def _standard_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # q, k: (B, H, L, Dh)
        scale = float(self.head_dim) ** -0.5
        return torch.matmul(q, k.transpose(-2, -1)) * scale

    def _complex_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # Split each head feature into pseudo-complex pairs to preserve conjugate structure.
        half = self.head_dim // 2
        extra = self.head_dim - (2 * half)
        if half <= 0:
            return self._standard_scores(q, k)
        q_re = q[..., :half]
        q_im = q[..., half : 2 * half]
        k_re = k[..., :half]
        k_im = k[..., half : 2 * half]
        score_re = torch.matmul(q_re, k_re.transpose(-2, -1)) + torch.matmul(
            q_im, k_im.transpose(-2, -1)
        )
        if self.complex_score_alpha != 0.0:
            score_im = torch.matmul(q_im, k_re.transpose(-2, -1)) - torch.matmul(
                q_re, k_im.transpose(-2, -1)
            )
            score_re = score_re + float(self.complex_score_alpha) * score_im.abs()
        if extra > 0:
            q_ex = q[..., 2 * half :]
            k_ex = k[..., 2 * half :]
            score_re = score_re + torch.matmul(q_ex, k_ex.transpose(-2, -1))
        scale = float(self.head_dim) ** -0.5
        return score_re * scale

    def forward(self, x: torch.Tensor, rel_bias: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Dh)
        if self.score_mode == "complex":
            attn_scores = self._complex_scores(q, k)
        else:
            attn_scores = self._standard_scores(q, k)
        if rel_bias is not None:
            attn_scores = attn_scores + rel_bias.unsqueeze(0)
        attn = torch.softmax(attn_scores.float(), dim=-1).to(q.dtype)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # (B, H, L, Dh)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        out = self.proj(out)
        return self.out_drop(out)


class SpectralCrossAttention(nn.Module):
    """
    Multi-head cross-attention with optional complex-aware score construction.
    Queries come from one sequence and keys/values from a separate context stream.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        score_mode: str = "standard",
        complex_score_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        score_mode = str(score_mode).lower()
        if score_mode not in {"standard", "complex"}:
            raise ValueError(f"Unsupported score_mode '{score_mode}'")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.score_mode = score_mode
        self.complex_score_alpha = float(complex_score_alpha)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(dropout))
        self.out_drop = nn.Dropout(float(dropout))

    def _standard_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        scale = float(self.head_dim) ** -0.5
        return torch.matmul(q, k.transpose(-2, -1)) * scale

    def _complex_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        extra = self.head_dim - (2 * half)
        if half <= 0:
            return self._standard_scores(q, k)
        q_re = q[..., :half]
        q_im = q[..., half : 2 * half]
        k_re = k[..., :half]
        k_im = k[..., half : 2 * half]
        score_re = torch.matmul(q_re, k_re.transpose(-2, -1)) + torch.matmul(
            q_im, k_im.transpose(-2, -1)
        )
        if self.complex_score_alpha != 0.0:
            score_im = torch.matmul(q_im, k_re.transpose(-2, -1)) - torch.matmul(
                q_re, k_im.transpose(-2, -1)
            )
            score_re = score_re + float(self.complex_score_alpha) * score_im.abs()
        if extra > 0:
            q_ex = q[..., 2 * half :]
            k_ex = k[..., 2 * half :]
            score_re = score_re + torch.matmul(q_ex, k_ex.transpose(-2, -1))
        scale = float(self.head_dim) ** -0.5
        return score_re * scale

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        kv_len = int(context.shape[1])
        q = self.q_proj(query).view(bsz, q_len, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3).contiguous()
        kv = self.kv_proj(context).view(bsz, kv_len, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4).contiguous()
        k, v = kv[0], kv[1]
        if self.score_mode == "complex":
            scores = self._complex_scores(q, k)
        else:
            scores = self._standard_scores(q, k)
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, q_len, self.d_model)
        out = self.proj(out)
        return self.out_drop(out)


class LatentCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_mult: float = 2.0,
        dropout: float = 0.1,
        score_mode: str = "standard",
        complex_score_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        ff_dim = int(max(4, round(float(d_model) * float(ff_mult))))
        self.norm_q = nn.LayerNorm(int(d_model))
        self.norm_kv = nn.LayerNorm(int(d_model))
        self.cross_attn = SpectralCrossAttention(
            d_model=int(d_model),
            num_heads=int(num_heads),
            dropout=float(dropout),
            score_mode=score_mode,
            complex_score_alpha=float(complex_score_alpha),
        )
        self.norm_ff = nn.LayerNorm(int(d_model))
        self.ff = nn.Sequential(
            nn.Linear(int(d_model), ff_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_dim, int(d_model)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, latents: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        latents = latents + self.cross_attn(self.norm_q(latents), self.norm_kv(context))
        latents = latents + self.ff(self.norm_ff(latents))
        return latents


class SpectralTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_mult: float = 4.0,
        dropout: float = 0.1,
        score_mode: str = "standard",
        complex_score_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        ff_dim = int(max(4, round(float(d_model) * float(ff_mult))))
        self.norm1 = nn.LayerNorm(int(d_model))
        self.attn = SpectralSelfAttention(
            d_model=int(d_model),
            num_heads=int(num_heads),
            dropout=float(dropout),
            score_mode=score_mode,
            complex_score_alpha=float(complex_score_alpha),
        )
        self.norm2 = nn.LayerNorm(int(d_model))
        self.ff = nn.Sequential(
            nn.Linear(int(d_model), ff_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_dim, int(d_model)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor, rel_bias: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rel_bias=rel_bias)
        x = x + self.ff(self.norm2(x))
        return x


class GlitchParamTransformer(nn.Module):
    """
    Transformer-based parameter regressor over whitened FD spectra.

    Input:
      - complex tensor shaped (B, F) or (B, D, F), where D is detector count.
    Output:
      - param5 prediction in angle/sincos format, optionally with component-2.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_mult: float = 4.0,
        dropout: float = 0.1,
        phi_head: str = "angle",
        two_component: bool = False,
        num_detectors: int = 8,
        detector_cond_dim: int = 8,
        psd_stats_dim: int = 4,
        use_tf_mode: bool = False,
        tf_n_fft: int = 128,
        tf_hop_length: int = 32,
        tf_win_length: int = 128,
        max_rel_freq: int = 256,
        max_rel_time: int = 64,
        use_rel_pos_bias: bool = True,
        rel_pos_scheme: str = "index",
        log_freq_num_buckets: int = 48,
        log_freq_max_ratio: float = 8.0,
        use_freq_features: bool = False,
        freq_features: str = "log_f,f_norm,f_m53",
        freq_feature_norm: str = "band_mean",
        attn_score_mode: str = "standard",
        complex_score_alpha: float = 0.25,
        predict_uncertainty: bool = False,
        detector_fusion: str = "none",
        num_latents: int = 8,
        phase_align_mode: str = "none",
        phase_align_ref_phi: float = 0.0,
        phase_align_band_fmin: float | None = None,
        phase_align_band_fmax: float | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.phi_head = _normalize_phi_head(phi_head)
        self.two_component = bool(two_component)
        self.use_tf_mode = bool(use_tf_mode)
        self.tf_n_fft = int(tf_n_fft)
        self.tf_hop_length = int(tf_hop_length)
        self.tf_win_length = int(tf_win_length)
        self.use_rel_pos_bias = bool(use_rel_pos_bias)
        self.rel_pos_scheme = str(rel_pos_scheme).lower()
        if self.rel_pos_scheme not in {"index", "log_freq"}:
            raise ValueError(
                f"Unsupported rel_pos_scheme '{rel_pos_scheme}'. "
                "Expected one of: index, log_freq."
            )
        self.log_freq_num_buckets = int(max(2, log_freq_num_buckets))
        self.log_freq_max_ratio = float(max(1.001, log_freq_max_ratio))
        self.use_freq_features = bool(use_freq_features)
        self.predict_uncertainty = bool(predict_uncertainty)
        self.num_detectors = int(max(1, num_detectors))
        self.psd_stats_dim = int(max(0, psd_stats_dim))
        self.phase_align_mode = str(phase_align_mode).lower()
        self.phase_align_ref_phi = float(phase_align_ref_phi)
        self.phase_align_band_fmin = (
            None if phase_align_band_fmin is None else float(phase_align_band_fmin)
        )
        self.phase_align_band_fmax = (
            None if phase_align_band_fmax is None else float(phase_align_band_fmax)
        )
        self.detector_fusion = str(detector_fusion).lower()
        if self.detector_fusion not in {"none", "concat", "latent_xattn"}:
            raise ValueError(
                f"Unsupported detector_fusion '{detector_fusion}'. "
                "Expected one of: none, concat, latent_xattn."
            )
        self.num_latents = int(max(1, num_latents))
        self.freq_feature_norm = str(freq_feature_norm).lower()
        if self.freq_feature_norm not in {"band_mean", "minmax", "none"}:
            raise ValueError(
                f"Unsupported freq_feature_norm '{freq_feature_norm}'"
            )
        self.freq_feature_names = self._parse_freq_feature_names(freq_features)
        if not self.use_freq_features:
            self.freq_feature_names = []
        self.n_freq_features = int(len(self.freq_feature_names))

        self.input_proj = nn.Linear(2 + self.n_freq_features, self.d_model)
        self.psd_token_proj = nn.Linear(1, self.d_model)
        self.det_token_embed = nn.Embedding(self.num_detectors, self.d_model)
        self.detector_cond_dim = int(max(2, detector_cond_dim))
        self.det_cond_embed = nn.Embedding(self.num_detectors, self.detector_cond_dim)
        cond_in = self.detector_cond_dim + self.psd_stats_dim + 2  # + antenna(2)
        self.cond_to_film = nn.Sequential(
            nn.LayerNorm(cond_in),
            nn.Linear(cond_in, 2 * self.d_model),
        )
        if self.detector_fusion == "concat":
            self.det_fusion_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
            self.det_fusion_cond_proj = nn.Linear(cond_in, self.d_model)
        else:
            self.det_fusion_token = None
            self.det_fusion_cond_proj = None
        self.rel_bias_freq = RelativePositionBias1D(
            num_heads=int(num_heads), max_distance=int(max_rel_freq)
        )
        if self.rel_pos_scheme == "log_freq":
            self.rel_bias_freq_log = RelativeLogFreqBias1D(
                num_heads=int(num_heads),
                num_buckets=self.log_freq_num_buckets,
                max_log_distance=math.log(self.log_freq_max_ratio),
            )
        else:
            self.rel_bias_freq_log = None
        self.rel_bias_tf = RelativePositionBias2D(
            num_heads=int(num_heads),
            max_time_distance=int(max_rel_time),
            max_freq_distance=int(max_rel_freq),
        )
        self.blocks = nn.ModuleList(
            [
                SpectralTransformerBlock(
                    d_model=self.d_model,
                    num_heads=int(num_heads),
                    ff_mult=float(ff_mult),
                    dropout=float(dropout),
                    score_mode=str(attn_score_mode),
                    complex_score_alpha=float(complex_score_alpha),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        if self.detector_fusion == "latent_xattn":
            self.latent_tokens = nn.Parameter(
                torch.randn(1, self.num_latents, self.d_model) * 0.02
            )
            self.latent_cross = LatentCrossAttentionBlock(
                d_model=self.d_model,
                num_heads=int(num_heads),
                ff_mult=max(1.5, float(ff_mult) / 2.0),
                dropout=float(dropout),
                score_mode=str(attn_score_mode),
                complex_score_alpha=float(complex_score_alpha),
            )
            self.latent_blocks = nn.ModuleList(
                [
                    SpectralTransformerBlock(
                        d_model=self.d_model,
                        num_heads=int(num_heads),
                        ff_mult=max(1.5, float(ff_mult) / 2.0),
                        dropout=float(dropout),
                        score_mode=str(attn_score_mode),
                        complex_score_alpha=float(complex_score_alpha),
                    )
                    for _ in range(max(1, int(num_layers // 2)))
                ]
            )
            self.latent_norm = nn.LayerNorm(self.d_model)
        else:
            self.latent_tokens = None
            self.latent_cross = None
            self.latent_blocks = None
            self.latent_norm = None
        self.head_shared = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.param_out_dim = (
            6 if self.phi_head == "sincos" else 5
        ) + (5 if self.two_component else 0)
        self.head_env = nn.Linear(self.d_model, 3)
        self.head_shift = nn.Linear(
            self.d_model, 3 if self.phi_head == "sincos" else 2
        )
        if self.two_component:
            self.head_env2 = nn.Linear(self.d_model, 3)
            self.head_shift2 = nn.Linear(self.d_model, 2)
        else:
            self.head_env2 = None
            self.head_shift2 = None
        self.head_log_std = (
            nn.Linear(self.d_model, int(self.param_out_dim))
            if self.predict_uncertainty
            else None
        )
        self.register_buffer("_tf_window", torch.empty(0), persistent=False)
        self.register_buffer("_cached_freq_grid", torch.empty(0), persistent=False)
        self.register_buffer("_cached_freq_coord", torch.empty(0), persistent=False)

    @staticmethod
    def _parse_freq_feature_names(spec: str) -> list[str]:
        allowed = {"log_f", "f_norm", "f_m53"}
        out: list[str] = []
        for tok in str(spec).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t not in allowed:
                raise ValueError(
                    f"Unsupported frequency feature '{tok}'. Allowed: log_f,f_norm,f_m53"
                )
            if t not in out:
                out.append(t)
        if not out:
            out = ["log_f", "f_norm", "f_m53"]
        return out

    def _resolve_freq_grid(
        self,
        freq_feat: torch.Tensor | None,
        n_freq: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        eps = 1e-12
        if freq_feat is None:
            return torch.linspace(
                1.0, float(max(2, n_freq)), n_freq, device=device, dtype=dtype
            )
        f = torch.as_tensor(freq_feat, device=device, dtype=dtype)
        if f.dim() == 1:
            pass
        elif f.dim() == 3:
            f = f.reshape(-1, f.shape[-1])[0]
        else:
            raise ValueError(
                f"freq_feat must be 1D (F,) or 3D with last dim F, got {tuple(f.shape)}"
            )
        if int(f.shape[-1]) != int(n_freq):
            f = F.interpolate(
                f.view(1, 1, -1), size=int(n_freq), mode="linear", align_corners=False
            ).view(-1)
        if not torch.isfinite(f).all() or f[0] < 0 or (f[1:] <= eps).any():
            # Backward-compatible fallback for callers that pass normalized non-Hz features.
            f = torch.linspace(
                1.0, float(max(2, n_freq)), n_freq, device=device, dtype=dtype
            )
        return f

    def _build_freq_coord_features(self, freqs_hz: torch.Tensor) -> torch.Tensor:
        eps = 1e-12
        f = freqs_hz.to(dtype=torch.float32)
        positive = torch.where(f > 0, f, torch.ones_like(f))
        fmin = f.min()
        fmax = f.max()
        denom = (fmax - fmin).clamp_min(eps)
        log_f = torch.log(positive)
        f_norm = (f - fmin) / denom
        f_m53 = torch.where(f > 0, positive.pow(-5.0 / 3.0), 0.0)

        if self.freq_feature_norm == "band_mean":
            f_m53 = f_m53 / f_m53.mean().clamp_min(eps)
        elif self.freq_feature_norm == "minmax":
            log_f = (log_f - log_f.min()) / (log_f.max() - log_f.min()).clamp_min(eps)
            f_m53 = (f_m53 - f_m53.min()) / (f_m53.max() - f_m53.min()).clamp_min(eps)

        feat_map = {
            "log_f": log_f,
            "f_norm": f_norm,
            "f_m53": f_m53,
        }
        return torch.stack([feat_map[name] for name in self.freq_feature_names], dim=-1)

    def _freq_coord_features(
        self,
        freq_feat: torch.Tensor | None,
        n_freq: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if (not self.use_freq_features) or self.n_freq_features <= 0:
            return None
        freqs_hz = self._resolve_freq_grid(
            freq_feat=freq_feat, n_freq=n_freq, device=device, dtype=dtype
        )
        cache_ok = (
            self._cached_freq_coord.numel() > 0
            and self._cached_freq_coord.shape == (n_freq, self.n_freq_features)
            and self._cached_freq_coord.device == device
            and self._cached_freq_coord.dtype == dtype
            and self._cached_freq_grid.shape == freqs_hz.shape
            and self._cached_freq_grid.device == device
            and self._cached_freq_grid.dtype == dtype
            and torch.equal(self._cached_freq_grid, freqs_hz)
        )
        if not cache_ok:
            coords = self._build_freq_coord_features(freqs_hz).to(
                device=device, dtype=dtype
            )
            self._cached_freq_grid = freqs_hz.detach()
            self._cached_freq_coord = coords.detach()
        return self._cached_freq_coord

    def _apply_fd_time_alignment(
        self,
        z: torch.Tensor,
        *,
        align_dt: torch.Tensor,
        align_freqs_hz: torch.Tensor | None,
    ) -> torch.Tensor:
        # z: (B, D, F), complex
        if not torch.is_complex(z):
            z = torch.complex(z, torch.zeros_like(z))
        bsz, n_det, n_freq = z.shape
        freq = self._resolve_freq_grid(
            freq_feat=align_freqs_hz,
            n_freq=n_freq,
            device=z.device,
            dtype=z.real.dtype,
        ).view(1, 1, n_freq)
        dt = torch.as_tensor(align_dt, device=z.device, dtype=z.real.dtype)
        if dt.dim() == 0:
            dt = dt.view(1, 1, 1).expand(bsz, n_det, 1)
        elif dt.dim() == 1:
            if int(dt.shape[0]) != bsz:
                raise ValueError(
                    f"align_dt batch mismatch: got {int(dt.shape[0])}, expected {bsz}"
                )
            dt = dt.view(bsz, 1, 1).expand(bsz, n_det, 1)
        elif dt.dim() == 2:
            if int(dt.shape[0]) != bsz:
                raise ValueError(
                    f"align_dt batch mismatch: got {int(dt.shape[0])}, expected {bsz}"
                )
            if int(dt.shape[1]) == 1:
                dt = dt.view(bsz, 1, 1).expand(bsz, n_det, 1)
            elif int(dt.shape[1]) == n_det:
                dt = dt.unsqueeze(-1)
            else:
                raise ValueError(
                    f"align_dt detector dim mismatch: got {int(dt.shape[1])}, expected 1 or {n_det}"
                )
        elif dt.dim() == 3:
            if tuple(dt.shape) != (bsz, n_det, 1):
                raise ValueError(
                    f"align_dt shape must be (B,D,1) when rank-3, got {tuple(dt.shape)}"
                )
        else:
            raise ValueError(
                f"align_dt must be scalar, (B,), (B,1|D), or (B,D,1); got {tuple(dt.shape)}"
            )
        phase = torch.exp(
            torch.complex(
                torch.zeros_like(freq * dt),
                -2.0 * math.pi * freq * dt,
            )
        )
        return z * phase

    def _apply_fd_phase_alignment(
        self,
        z: torch.Tensor,
        *,
        align_dphi: torch.Tensor,
    ) -> torch.Tensor:
        # z: (B, D, F), complex
        if not torch.is_complex(z):
            z = torch.complex(z, torch.zeros_like(z))
        bsz, n_det, _ = z.shape
        dphi = torch.as_tensor(align_dphi, device=z.device, dtype=z.real.dtype)
        if dphi.dim() == 0:
            dphi = dphi.view(1, 1, 1).expand(bsz, n_det, 1)
        elif dphi.dim() == 1:
            if int(dphi.shape[0]) != bsz:
                raise ValueError(
                    f"align_dphi batch mismatch: got {int(dphi.shape[0])}, expected {bsz}"
                )
            dphi = dphi.view(bsz, 1, 1).expand(bsz, n_det, 1)
        elif dphi.dim() == 2:
            if int(dphi.shape[0]) != bsz:
                raise ValueError(
                    f"align_dphi batch mismatch: got {int(dphi.shape[0])}, expected {bsz}"
                )
            if int(dphi.shape[1]) == 1:
                dphi = dphi.view(bsz, 1, 1).expand(bsz, n_det, 1)
            elif int(dphi.shape[1]) == n_det:
                dphi = dphi.unsqueeze(-1)
            else:
                raise ValueError(
                    f"align_dphi detector dim mismatch: got {int(dphi.shape[1])}, expected 1 or {n_det}"
                )
        elif dphi.dim() == 3:
            if tuple(dphi.shape) != (bsz, n_det, 1):
                raise ValueError(
                    "align_dphi shape must be (B,D,1) when rank-3, "
                    f"got {tuple(dphi.shape)}"
                )
        else:
            raise ValueError(
                "align_dphi must be scalar, (B,), (B,1|D), or (B,D,1); "
                f"got {tuple(dphi.shape)}"
            )
        rot = torch.exp(
            torch.complex(
                torch.zeros_like(dphi),
                -dphi,
            )
        )
        return z * rot

    def _get_tf_window(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._tf_window.numel() != int(self.tf_win_length):
            win = torch.hann_window(self.tf_win_length, periodic=True)
            self._tf_window = win
        return self._tf_window.to(device=device, dtype=dtype)

    def _parse_detector_ctx(
        self,
        detector_ctx: dict | None,
        bsz: int,
        n_det: int,
        n_freq: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        det_id = torch.zeros((bsz, n_det), device=device, dtype=torch.long)
        psd_stats = torch.zeros(
            (bsz, n_det, self.psd_stats_dim), device=device, dtype=dtype
        )
        antenna = torch.zeros((bsz, n_det, 2), device=device, dtype=dtype)
        log_psd = None
        if isinstance(detector_ctx, dict):
            if "detector_id" in detector_ctx:
                d = detector_ctx["detector_id"]
                det_id = torch.as_tensor(d, device=device, dtype=torch.long)
                if det_id.dim() == 1:
                    det_id = det_id.view(bsz, 1)
            if "psd_stats" in detector_ctx and self.psd_stats_dim > 0:
                p = torch.as_tensor(detector_ctx["psd_stats"], device=device, dtype=dtype)
                if p.dim() == 2:
                    p = p.unsqueeze(1)
                if p.shape[-1] != self.psd_stats_dim:
                    if p.shape[-1] > self.psd_stats_dim:
                        p = p[..., : self.psd_stats_dim]
                    else:
                        pad = torch.zeros(
                            (*p.shape[:-1], self.psd_stats_dim - p.shape[-1]),
                            device=device,
                            dtype=dtype,
                        )
                        p = torch.cat((p, pad), dim=-1)
                psd_stats = p
            if "antenna" in detector_ctx:
                a = torch.as_tensor(detector_ctx["antenna"], device=device, dtype=dtype)
                if a.dim() == 2:
                    a = a.unsqueeze(1)
                if a.shape[-1] >= 2:
                    antenna = a[..., :2]
            if "log_psd" in detector_ctx:
                lp = torch.as_tensor(detector_ctx["log_psd"], device=device, dtype=dtype)
                if lp.dim() == 2:
                    lp = lp.unsqueeze(1)
                if lp.shape[-1] != n_freq:
                    lp_r = lp.reshape(-1, 1, lp.shape[-1])
                    lp = F.interpolate(
                        lp_r,
                        size=n_freq,
                        mode="linear",
                        align_corners=False,
                    ).reshape(lp.shape[0], lp.shape[1], n_freq)
                log_psd = lp
        det_id = det_id.clamp(min=0, max=self.num_detectors - 1)
        if det_id.shape[0] != bsz:
            det_id = det_id[:bsz]
        if det_id.shape[1] != n_det:
            if det_id.shape[1] == 1 and n_det > 1:
                det_id = det_id.expand(bsz, n_det)
            else:
                det_id = torch.zeros((bsz, n_det), device=device, dtype=torch.long)
        if psd_stats.shape[:2] != (bsz, n_det):
            psd_stats = psd_stats[:, :1].expand(bsz, n_det, -1)
        if antenna.shape[:2] != (bsz, n_det):
            antenna = antenna[:, :1].expand(bsz, n_det, -1)
        if log_psd is not None and log_psd.shape[:2] != (bsz, n_det):
            log_psd = log_psd[:, :1].expand(bsz, n_det, -1)
        return det_id, psd_stats, antenna, log_psd

    def _detector_summary_tokens(
        self,
        det_id: torch.Tensor,
        psd_stats: torch.Tensor,
        antenna: torch.Tensor,
    ) -> torch.Tensor:
        tok = self.det_token_embed(det_id)
        if self.det_fusion_cond_proj is not None:
            cond = torch.cat((self.det_cond_embed(det_id), psd_stats, antenna), dim=-1)
            tok = tok + self.det_fusion_cond_proj(cond)
        if self.det_fusion_token is not None:
            tok = tok + self.det_fusion_token.expand(tok.shape[0], tok.shape[1], -1)
        return tok

    @staticmethod
    def _det_token_positions(
        n_det: int,
        stream_len: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        step = int(stream_len) + 1
        return (
            torch.arange(int(n_det), device=device, dtype=torch.long) * int(step)
        )

    def _apply_concat_fusion(
        self,
        x: torch.Tensor,
        det_tokens: torch.Tensor,
        *,
        n_det: int,
        pos_tensors: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        bsz, total_len, _ = x.shape
        if int(n_det) <= 0 or (int(total_len) % int(n_det)) != 0:
            raise ValueError(
                f"Invalid concat fusion layout: total_len={total_len} n_det={n_det}"
            )
        stream_len = int(total_len // int(n_det))
        x = x.view(bsz, n_det, stream_len, self.d_model)
        x = torch.cat((det_tokens.unsqueeze(2), x), dim=2)
        x = x.reshape(bsz, n_det * (stream_len + 1), self.d_model)

        out_pos: list[torch.Tensor] = []
        for pos in pos_tensors:
            p = pos.view(n_det, stream_len)
            det_pos = torch.full(
                (n_det, 1),
                -1,
                device=pos.device,
                dtype=pos.dtype,
            )
            p_ext = torch.cat((det_pos, p), dim=1).reshape(-1)
            out_pos.append(p_ext)
        det_pos_idx = self._det_token_positions(
            n_det=n_det, stream_len=stream_len, device=x.device
        )
        return x, out_pos, det_pos_idx

    def _tokenize_frequency(
        self,
        z: torch.Tensor,
        det_id: torch.Tensor,
        psd_stats: torch.Tensor,
        antenna: torch.Tensor,
        log_psd: torch.Tensor | None,
        freq_coord: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # z: (B, D, F), complex
        bsz, n_det, n_freq = z.shape
        pair = torch.stack((z.real, z.imag), dim=-1)  # (B, D, F, 2)
        if freq_coord is not None:
            fc = freq_coord.view(1, 1, n_freq, self.n_freq_features).expand(
                bsz, n_det, n_freq, self.n_freq_features
            )
            pair = torch.cat((pair, fc), dim=-1)
        x = self.input_proj(pair)
        if log_psd is not None:
            x = x + self.psd_token_proj(log_psd.unsqueeze(-1))
        det_tok = self.det_token_embed(det_id)
        x = x + det_tok.unsqueeze(2)

        cond = torch.cat((self.det_cond_embed(det_id), psd_stats, antenna), dim=-1)
        gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
        x = x * (1.0 + gamma.unsqueeze(2)) + beta.unsqueeze(2)

        x = x.reshape(bsz, n_det * n_freq, self.d_model)
        freq_pos = torch.arange(n_freq, device=z.device).view(1, n_freq).expand(n_det, -1)
        freq_pos = freq_pos.reshape(-1)
        return x, freq_pos

    def _tokenize_time_frequency(
        self,
        z: torch.Tensor,
        det_id: torch.Tensor,
        psd_stats: torch.Tensor,
        antenna: torch.Tensor,
        log_psd: torch.Tensor | None,
        freq_coord: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: (B, D, F), complex
        bsz, n_det, n_freq = z.shape
        n_time = max(2, 2 * (n_freq - 1))
        x_time = torch.fft.irfft(z, n=n_time, dim=-1)
        bd = bsz * n_det
        x_time = x_time.reshape(bd, n_time)
        window = self._get_tf_window(device=z.device, dtype=x_time.dtype)
        spec = torch.stft(
            x_time,
            n_fft=self.tf_n_fft,
            hop_length=self.tf_hop_length,
            win_length=self.tf_win_length,
            window=window,
            return_complex=True,
            center=True,
        )  # (BD, Ftf, Ttf)
        n_f_tf = int(spec.shape[-2])
        n_t_tf = int(spec.shape[-1])
        spec = spec.reshape(bsz, n_det, n_f_tf, n_t_tf).permute(0, 1, 3, 2).contiguous()
        pair = torch.stack((spec.real, spec.imag), dim=-1)  # (B, D, Ttf, Ftf, 2)
        if freq_coord is not None:
            fc = freq_coord.transpose(0, 1).unsqueeze(0)  # (1, C, F)
            fc = F.interpolate(
                fc, size=n_f_tf, mode="linear", align_corners=False
            ).squeeze(0).transpose(0, 1)  # (Ftf, C)
            fc = fc.view(1, 1, 1, n_f_tf, self.n_freq_features).expand(
                bsz, n_det, n_t_tf, n_f_tf, self.n_freq_features
            )
            pair = torch.cat((pair, fc), dim=-1)
        x = self.input_proj(pair)
        if log_psd is not None:
            lp = log_psd.reshape(bd, 1, n_freq)
            lp = F.interpolate(lp, size=n_f_tf, mode="linear", align_corners=False)
            lp = lp.reshape(bsz, n_det, n_f_tf)
            x = x + self.psd_token_proj(lp.unsqueeze(2).unsqueeze(-1))
        det_tok = self.det_token_embed(det_id)
        x = x + det_tok.unsqueeze(2).unsqueeze(2)

        cond = torch.cat((self.det_cond_embed(det_id), psd_stats, antenna), dim=-1)
        gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
        x = x * (1.0 + gamma.unsqueeze(2).unsqueeze(2)) + beta.unsqueeze(2).unsqueeze(2)

        x = x.reshape(bsz, n_det * n_t_tf * n_f_tf, self.d_model)
        time_pos = torch.arange(n_t_tf, device=z.device).view(1, n_t_tf, 1).expand(n_det, -1, n_f_tf)
        freq_pos = torch.arange(n_f_tf, device=z.device).view(1, 1, n_f_tf).expand(n_det, n_t_tf, -1)
        return x, time_pos.reshape(-1), freq_pos.reshape(-1)

    def forward(
        self,
        z: torch.Tensor,
        freq_feat: torch.Tensor | None = None,
        detector_ctx: dict | None = None,
        align_dt: torch.Tensor | None = None,
        align_freqs_hz: torch.Tensor | None = None,
        align_dphi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z.dim() == 2:
            z = z.unsqueeze(1)  # (B, 1, F)
        if z.dim() != 3:
            raise ValueError(f"Expected (B,F) or (B,D,F) complex input, got {tuple(z.shape)}")
        if not torch.is_complex(z):
            z = torch.complex(z, torch.zeros_like(z))
        if (not self.use_tf_mode) and align_dt is not None:
            z = self._apply_fd_time_alignment(
                z,
                align_dt=align_dt,
                align_freqs_hz=align_freqs_hz,
            )
        if (not self.use_tf_mode) and align_dphi is not None:
            z = self._apply_fd_phase_alignment(
                z,
                align_dphi=align_dphi,
            )
        bsz, n_det, n_freq = z.shape
        det_id, psd_stats, antenna, log_psd = self._parse_detector_ctx(
            detector_ctx=detector_ctx,
            bsz=bsz,
            n_det=n_det,
            n_freq=n_freq,
            device=z.device,
            dtype=z.real.dtype,
        )
        freq_coord = self._freq_coord_features(
            freq_feat=freq_feat,
            n_freq=n_freq,
            device=z.device,
            dtype=z.real.dtype,
        )
        det_token_pos_idx: torch.Tensor | None = None
        if self.use_tf_mode:
            x, t_pos, f_pos = self._tokenize_time_frequency(
                z, det_id, psd_stats, antenna, log_psd, freq_coord=freq_coord
            )
            if self.detector_fusion == "concat":
                det_tok = self._detector_summary_tokens(det_id, psd_stats, antenna)
                x, pos_out, det_token_pos_idx = self._apply_concat_fusion(
                    x,
                    det_tokens=det_tok,
                    n_det=n_det,
                    pos_tensors=[t_pos, f_pos],
                )
                t_pos, f_pos = pos_out[0], pos_out[1]
            rel_bias = self.rel_bias_tf(t_pos, f_pos) if self.use_rel_pos_bias else None
        else:
            x, f_pos = self._tokenize_frequency(
                z, det_id, psd_stats, antenna, log_psd, freq_coord=freq_coord
            )
            if self.detector_fusion == "concat":
                det_tok = self._detector_summary_tokens(det_id, psd_stats, antenna)
                x, pos_out, det_token_pos_idx = self._apply_concat_fusion(
                    x,
                    det_tokens=det_tok,
                    n_det=n_det,
                    pos_tensors=[f_pos],
                )
                f_pos = pos_out[0]
            if self.use_rel_pos_bias:
                if self.rel_pos_scheme == "log_freq" and self.rel_bias_freq_log is not None:
                    freqs_hz = self._resolve_freq_grid(
                        freq_feat=freq_feat,
                        n_freq=n_freq,
                        device=z.device,
                        dtype=z.real.dtype,
                    )
                    freq_seq = freqs_hz.view(1, n_freq).expand(n_det, -1).reshape(-1)
                    bias_base = self.rel_bias_freq_log(freq_seq)
                    if self.detector_fusion == "concat":
                        full_len = int(x.shape[1])
                        det_idx = self._det_token_positions(
                            n_det=n_det,
                            stream_len=n_freq,
                            device=z.device,
                        )
                        det_mask = torch.zeros(
                            full_len, device=z.device, dtype=torch.bool
                        )
                        det_mask[det_idx] = True
                        non_det_idx = torch.arange(full_len, device=z.device)[~det_mask]
                        rel_bias = torch.zeros(
                            int(bias_base.shape[0]),
                            full_len,
                            full_len,
                            device=bias_base.device,
                            dtype=bias_base.dtype,
                        )
                        rel_bias[:, non_det_idx[:, None], non_det_idx[None, :]] = bias_base
                    else:
                        rel_bias = bias_base
                else:
                    rel_bias = self.rel_bias_freq(f_pos)
            else:
                rel_bias = None

        for block in self.blocks:
            x = block(x, rel_bias=rel_bias)
        x = self.norm(x)
        if self.detector_fusion == "concat":
            if det_token_pos_idx is None:
                pooled = x.mean(dim=1)
            else:
                pooled = x.index_select(dim=1, index=det_token_pos_idx).mean(dim=1)
        elif self.detector_fusion == "latent_xattn":
            if self.latent_tokens is None or self.latent_cross is None:
                pooled = x.mean(dim=1)
            else:
                latents = self.latent_tokens.expand(bsz, -1, -1)
                latents = self.latent_cross(latents, x)
                if self.latent_blocks is not None:
                    for block in self.latent_blocks:
                        latents = block(latents, rel_bias=None)
                if self.latent_norm is not None:
                    latents = self.latent_norm(latents)
                pooled = latents.mean(dim=1)
        else:
            pooled = x.mean(dim=1)
        shared = self.head_shared(pooled)
        env = self.head_env(shared)
        shift = self.head_shift(shared)
        env2 = self.head_env2(shared) if self.head_env2 is not None else None
        shift2 = self.head_shift2(shared) if self.head_shift2 is not None else None
        out = _pack_param5_outputs(
            env, shift, self.phi_head, env2=env2, shift2=shift2
        )
        if self.head_log_std is not None:
            out = torch.cat((out, self.head_log_std(shared)), dim=1)
        return out


# ---------------- LoRA helpers ---------------- #

def _conv1d_lora_forward_any(layer, x, factors, sigma):
    """Project a real block update onto complex-linear kernels without building A @ B.T."""
    a, b = factors
    conv = layer.conv
    channels, inputs, kernel = conv.weight.shape
    rank = a.shape[1]
    if a.shape != (2 * channels, rank) or b.shape != (2 * inputs * kernel, rank):
        raise ValueError("Invalid expanded complex convolution factors")
    # The complex projection is (Ar + i Ai) @ (Br - i Bi).T / 2.
    left = torch.complex(*a.chunk(2)).unsqueeze(-1)
    right = torch.complex(*b.chunk(2)).conj().T.reshape(rank, inputs, kernel)
    hidden = F.conv1d(x, right, stride=conv.stride, padding=conv.padding, dilation=conv.dilation)
    return layer(x) + F.conv1d(hidden, left) * (sigma / (2 * math.sqrt(rank)))


def _lora_call(module, inputs, low_rank, sigma, *, prefix=""):
    """Use native layer implementations for all parameters except expanded complex kernels."""
    if not isinstance(low_rank, dict):
        low_rank = dict(zip((n for n, _ in module.named_parameters()), low_rank, strict=True))
    params, convs = {}, {}
    for name, p in module.named_parameters():
        pair = low_rank.get(prefix + name, low_rank.get(name))
        if pair is None:
            continue
        a, b = pair
        if p.is_complex() and p.ndim == 3 and a.shape[0] == 2 * p.shape[0]:
            convs[name] = (pair, sigma)
            continue
        base = torch.view_as_real(p) if p.is_complex() else p
        delta = (a @ b.T).reshape_as(base) / math.sqrt(a.shape[-1])
        updated = base + sigma * delta
        params[name] = torch.view_as_complex(updated) if p.is_complex() else updated
    if low_rank and not params and not convs:
        raise ValueError("No low-rank factors matched model parameters")
    # wFM registers one submodule under two paths. Swap its parameters exactly once.
    return functional_call(module, params, inputs, {"_convs": convs}, tie_weights=False)


class GlitchParamEncoderLoRA(GlitchParamEncoder):
    """Apply named or ordered ES perturbations while sharing the full encoder and heads."""

    def forward(self, z, freq_feat=None, low_rank=None, sigma=1.0, *, _convs=None):
        if low_rank is None:
            return super().forward(z, freq_feat, _convs=_convs)
        return _lora_call(self, (z, freq_feat), low_rank, sigma)
