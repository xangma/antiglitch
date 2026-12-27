import math
import torch
import torch.nn.functional as F
from antiglitch.cvnn.schema import IDX_TGT_MU, predFields, targetFields
from antiglitch.cvnn.catalogue import (
    unscale_targets_tensor,
    inverse_feature_scaling_tensor,
)
from antiglitch.physics.antiglitch_fd import torch_fglitch_from_sample

_EPS = 1e-8
_PARAM5_PHYS_BOUNDS = {
    "amp": (0.0, 1e4),
    "f0": (10.0, 600.0),
    "gamma": (0.25, 8.0),
    "t0": (-0.05, 0.05),
}
_AMP_MAX = float(_PARAM5_PHYS_BOUNDS["amp"][1])
_BUMP_BOUNDS = {
    "fc": (40.0, 90.0),
    "w": (1.0, 20.0),
}


def normalize_phi_head(phi_head: str) -> str:
    v = str(phi_head).lower()
    if v not in {"angle", "sincos"}:
        raise ValueError(f"Unsupported phi_head '{phi_head}'")
    return v


def normalize_comp2_gating(comp2_gating: str) -> str:
    v = str(comp2_gating).lower()
    if v not in {"none", "oracle"}:
        raise ValueError(f"Unsupported comp2_gating '{comp2_gating}'")
    return v


def normalize_comp2_mode(comp2_mode: str) -> str:
    v = str(comp2_mode).lower()
    if v not in {"lognormal", "bump"}:
        raise ValueError(f"Unsupported comp2_mode '{comp2_mode}'")
    return v


def normalize_basis_mode(basis_mode: str) -> str:
    v = str(basis_mode).lower()
    if v not in {"off", "learned"}:
        raise ValueError(f"Unsupported basis_mode '{basis_mode}'")
    return v


def normalize_basis_norm(basis_norm: str) -> str:
    v = str(basis_norm).lower()
    if v not in {"none", "unit_energy"}:
        raise ValueError(f"Unsupported basis_norm '{basis_norm}'")
    return v


def normalize_objective(objective: str) -> str:
    v = str(objective).lower()
    if v not in {"subtract", "param", "hybrid"}:
        raise ValueError(f"Unsupported objective '{objective}'")
    return v


def param5_phys_bounds() -> dict[str, tuple[float, float]]:
    return dict(_PARAM5_PHYS_BOUNDS)


def amp_max_value() -> float:
    return _AMP_MAX


def amp_from_latent(z_amp: torch.Tensor, amp_max: float | None = None) -> torch.Tensor:
    """Bound unconstrained amp channel to [0, amp_max] via sigmoid."""
    max_v = float(_AMP_MAX if amp_max is None else amp_max)
    return max_v * torch.sigmoid(z_amp)


def amp_frac_from_linear(amp_lin: torch.Tensor, amp_max: float | None = None) -> torch.Tensor:
    max_v = float(_AMP_MAX if amp_max is None else amp_max)
    return torch.clamp(amp_lin / max_v, min=0.0, max=1.0)


def amp_softcap_frac_from_threshold(
    softcap_linear: float, amp_max: float | None = None
) -> float:
    max_v = float(_AMP_MAX if amp_max is None else amp_max)
    return float(min(1.0, max(0.0, float(softcap_linear) / max_v)))


def _bounded_from_latent(z: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return float(lo) + (float(hi) - float(lo)) * torch.sigmoid(z)


def comp2_energy_ratio_tensor(
    e1: torch.Tensor, e2: torch.Tensor, eps: float = 1e-9
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    e1f = e1.to(torch.float64)
    e2f = e2.to(torch.float64)
    finite = torch.isfinite(e1f) & torch.isfinite(e2f)
    tiny = finite & (e1f < float(eps))
    valid = finite & (e1f >= float(eps))
    ratio = torch.full_like(e1f, float("nan"), dtype=torch.float64)
    ratio[valid] = e2f[valid] / torch.clamp(e1f[valid], min=float(eps))
    reason = "tiny_h1_energy" if bool(tiny.any().item()) else ""
    return ratio, valid, tiny, reason


def _comp2_mask(
    k_label: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    comp2_gating: str,
) -> torch.Tensor:
    comp2_gating = normalize_comp2_gating(comp2_gating)
    if comp2_gating == "none":
        return torch.ones(batch_size, device=device, dtype=dtype)
    if k_label is None:
        return torch.zeros(batch_size, device=device, dtype=dtype)
    return (k_label.to(device).view(-1) == 1).to(dtype)


def clamp_param5_phys(y_phys: torch.Tensor) -> torch.Tensor:
    y = torch.nan_to_num(y_phys, nan=0.0, posinf=1e6, neginf=-1e6)
    amp, phi, f0, gamma, t0 = y.unbind(-1)
    bounds = _PARAM5_PHYS_BOUNDS
    return torch.stack((
        amp.clamp(*bounds["amp"]), phi, f0.clamp(*bounds["f0"]),
        gamma.clamp(*bounds["gamma"]), t0.clamp(*bounds["t0"]),
    ), dim=-1)


def param5_output_dim(phi_head: str = "angle") -> int:
    return len(param5_layout(phi_head))


def param5_total_output_dim(
    phi_head: str = "angle", two_component: bool = False
) -> int:
    return param5_output_dim(phi_head) + (param5_output_dim("angle") if two_component else 0)


def split_param5_prediction(
    pred: torch.Tensor, phi_head: str = "angle", two_component: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    base_dim = param5_output_dim(phi_head)
    expected = param5_total_output_dim(phi_head, two_component=two_component)
    if pred.shape[-1] != expected:
        raise ValueError(
            f"param5 pred expects dim {expected} for phi_head={phi_head} two_component={int(bool(two_component))}, got {tuple(pred.shape)}"
        )
    pred1_raw = pred[..., :base_dim]
    pred1_angle = param5_to_angle_space(pred1_raw, phi_head=phi_head)
    pred2 = pred[..., base_dim:] if two_component else None
    return pred1_raw, pred1_angle, pred2


def split_param5_with_basis(
    pred: torch.Tensor,
    phi_head: str = "angle",
    two_component: bool = False,
    basis_mode: str = "off",
    basis_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    basis_mode = normalize_basis_mode(basis_mode)
    base_dim = param5_total_output_dim(phi_head, two_component=two_component)
    tail_dim = 2 * int(basis_size) if basis_mode == "learned" else 0
    expected = base_dim + tail_dim
    if pred.shape[-1] != expected:
        raise ValueError(
            f"param5+basis expects dim {expected} (base={base_dim}, tail={tail_dim}), got {tuple(pred.shape)}"
        )
    pred_param = pred[..., :base_dim]
    pred_basis = pred[..., base_dim:] if tail_dim > 0 else None
    _, pred_angle, _ = split_param5_prediction(
        pred_param, phi_head=phi_head, two_component=two_component
    )
    return pred_param, pred_angle, pred_basis


def param5_layout(phi_head: str = "angle") -> dict[str, int]:
    phi_head = normalize_phi_head(phi_head)
    if phi_head == "angle":
        return {
            "log_amp": 0,
            "phi_angle": 1,
            "log_f0": 2,
            "log_gamma": 3,
            "t0": 4,
        }
    return {
        "log_amp": 0,
        "phi_sin": 1,
        "phi_cos": 2,
        "log_f0": 3,
        "log_gamma": 4,
        "t0": 5,
    }


def phi_to_phasor(phi_angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.sin(phi_angle), torch.cos(phi_angle)


def phasor_to_angle(phi_sin: torch.Tensor, phi_cos: torch.Tensor) -> torch.Tensor:
    # atan2 has undefined derivative at the origin. Use zero phase there.
    zero = (phi_sin == 0) & (phi_cos == 0)
    return torch.atan2(phi_sin, torch.where(zero, torch.ones_like(phi_cos), phi_cos))


def param5_to_angle_space(pred: torch.Tensor, phi_head: str = "angle") -> torch.Tensor:
    layout = param5_layout(phi_head)
    if "phi_angle" in layout:
        if pred.shape[-1] != param5_output_dim("angle"):
            raise ValueError(
                f"angle phi_head expects (B,{param5_output_dim('angle')}) pred, got {tuple(pred.shape)}"
            )
        return pred
    if pred.shape[-1] != param5_output_dim("sincos"):
        raise ValueError(
            f"sincos phi_head expects (B,{param5_output_dim('sincos')}) pred, got {tuple(pred.shape)}"
        )
    phi = phasor_to_angle(
        pred[..., layout["phi_sin"]],
        pred[..., layout["phi_cos"]],
    )
    return torch.stack(
        (
            pred[..., layout["log_amp"]],
            phi,
            pred[..., layout["log_f0"]],
            pred[..., layout["log_gamma"]],
            pred[..., layout["t0"]],
        ),
        dim=-1,
    )


def param5_phase_delta(
    pred: torch.Tensor, target: torch.Tensor, phi_head: str = "angle"
) -> torch.Tensor:
    target_layout = param5_layout("angle")
    if target.shape[-1] != param5_output_dim("angle"):
        raise ValueError(
            f"param5 target must be shape (B,{param5_output_dim('angle')}), got {tuple(target.shape)}"
        )
    t_phi = target[..., target_layout["phi_angle"]]
    t_sin, t_cos = phi_to_phasor(t_phi)

    pred_layout = param5_layout(phi_head)
    if "phi_angle" in pred_layout:
        if pred.shape[-1] != param5_output_dim("angle"):
            raise ValueError(
                f"angle phi_head expects (B,{param5_output_dim('angle')}) pred, got {tuple(pred.shape)}"
            )
        p_phi = pred[..., pred_layout["phi_angle"]]
        p_sin, p_cos = phi_to_phasor(p_phi)
    else:
        if pred.shape[-1] != param5_output_dim("sincos"):
            raise ValueError(
                f"sincos phi_head expects (B,{param5_output_dim('sincos')}) pred, got {tuple(pred.shape)}"
            )
        p_phi = phasor_to_angle(
            pred[..., pred_layout["phi_sin"]],
            pred[..., pred_layout["phi_cos"]],
        )
        p_sin, p_cos = phi_to_phasor(p_phi)

    cross = p_sin * t_cos - p_cos * t_sin
    dot = p_cos * t_cos + p_sin * t_sin
    return torch.atan2(cross, dot)


def _safe_nll(
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    tgt: torch.Tensor,
    sigma_reg: float = 1e-4,
    clamp: tuple[float, float] = (-6.0, 6.0),
    eps: float = 1e-6,
) -> torch.Tensor:
    log_sigma = torch.clamp(log_sigma, *clamp)
    var = torch.exp(2 * log_sigma) + eps
    mask = torch.isfinite(tgt)
    tgt_safe = torch.where(mask, tgt, mu.detach())
    terms = (tgt_safe - mu).pow(2) / var + 2 * log_sigma
    terms = torch.where(mask, terms, torch.zeros_like(terms))
    denom = mask.float().sum().clamp_min(1.0)
    nll = terms.sum() / denom
    reg = torch.where(mask, log_sigma**2, torch.zeros_like(log_sigma))
    nll += sigma_reg * reg.sum() / denom
    return nll


def mse_angle(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return (
        (torch.sin(pred) - torch.sin(true)) ** 2
        + (torch.cos(pred) - torch.cos(true)) ** 2
    ).mean()


def _regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str = "mse",
) -> torch.Tensor:
    kind = str(loss_type).lower()
    if kind == "mse":
        return F.mse_loss(pred, target)
    if kind == "huber":
        return F.smooth_l1_loss(pred, target)
    if kind == "l1":
        return F.l1_loss(pred, target)
    raise ValueError(f"Unsupported loss_type '{loss_type}'")


def phase_sincos_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    phi_head: str = "angle",
    loss_type: str = "huber",
    normalize_pred: bool = True,
    loss_mode: str = "dot",
) -> torch.Tensor:
    """
    Phase loss in sin/cos space to avoid wrap discontinuities.
    """
    target_layout = param5_layout("angle")
    t_phi = target[..., target_layout["phi_angle"]]
    t_sin, t_cos = phi_to_phasor(t_phi)

    pred_layout = param5_layout(phi_head)
    if "phi_angle" in pred_layout:
        p_phi = pred[..., pred_layout["phi_angle"]]
        p_sin, p_cos = phi_to_phasor(p_phi)
    else:
        p_sin = pred[..., pred_layout["phi_sin"]]
        p_cos = pred[..., pred_layout["phi_cos"]]
        if normalize_pred:
            norm = (p_sin.square() + p_cos.square()).clamp_min(_EPS).sqrt()
            p_sin = p_sin / norm
            p_cos = p_cos / norm

    mode = str(loss_mode).lower()
    if mode == "dot":
        dot = (p_sin * t_sin + p_cos * t_cos).clamp(min=-1.0, max=1.0)
        return (1.0 - dot).mean()
    p = torch.stack((p_sin, p_cos), dim=-1)
    t = torch.stack((t_sin, t_cos), dim=-1)
    return _regression_loss(p, t, loss_type=loss_type)


def target_in_param_head_space(target: torch.Tensor, phi_head: str) -> torch.Tensor:
    """
    Convert 5-D angle-space targets to the configured param head space.
    """
    phi_head = normalize_phi_head(phi_head)
    if phi_head == "angle":
        return target
    p = param5_layout("angle")
    phi = target[..., p["phi_angle"]]
    sin_t, cos_t = phi_to_phasor(phi)
    return torch.stack(
        (
            target[..., p["log_amp"]],
            sin_t,
            cos_t,
            target[..., p["log_f0"]],
            target[..., p["log_gamma"]],
            target[..., p["t0"]],
        ),
        dim=-1,
    )


def param5_uncertainty_channels(
    phi_head: str = "angle",
    *,
    include_phase: bool = False,
) -> tuple[list[int], list[str]]:
    """
    Select channels used for uncertainty NLL/coverage.
    Defaults to scalar PE channels only (phase excluded).
    """
    phi_head = normalize_phi_head(phi_head)
    layout = param5_layout(phi_head)
    if phi_head == "angle":
        names = (
            ["log_amp", "phi_angle", "log_f0", "log_gamma", "t0"]
            if bool(include_phase)
            else ["log_amp", "log_f0", "log_gamma", "t0"]
        )
    else:
        names = (
            ["log_amp", "phi_sin", "phi_cos", "log_f0", "log_gamma", "t0"]
            if bool(include_phase)
            else ["log_amp", "log_f0", "log_gamma", "t0"]
        )
    idx = [int(layout[n]) for n in names]
    return idx, names


def _gaussian_nll(err: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        err.pow(2) * torch.exp(-2.0 * log_std)
        + 2.0 * log_std
        + math.log(2.0 * math.pi)
    )


def _student_t_nll(err: torch.Tensor, log_std: torch.Tensor, dof: float) -> torch.Tensor:
    nu = float(max(1e-3, dof))
    z2 = err.pow(2) * torch.exp(-2.0 * log_std)
    c = (
        math.lgamma(nu / 2.0) - math.lgamma((nu + 1.0) / 2.0)
        + 0.5 * math.log(nu * math.pi)
    )
    return c + log_std + 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)


def uncertainty_nll_terms(
    err: torch.Tensor, log_scale: torch.Tensor, distribution: str, dof: float
) -> torch.Tensor:
    if distribution == "gaussian":
        return _gaussian_nll(err, log_scale)
    if distribution == "student_t":
        return _student_t_nll(err, log_scale, dof)
    raise ValueError(f"Unsupported nll distribution '{distribution}'")


def param_uncertainty_nll(
    pred_mean_head: torch.Tensor,
    pred_log_std_head: torch.Tensor,
    target_head: torch.Tensor,
    *,
    phi_head: str,
    distribution: str = "gaussian",
    student_t_dof: float = 5.0,
    log_std_min: float = -7.0,
    log_std_max: float = 2.0,
    phase_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return mean NLL and clamped log_std (for diagnostics).
    """
    dist = str(distribution).lower()
    if pred_mean_head.shape != target_head.shape:
        raise ValueError(
            f"pred_mean_head {tuple(pred_mean_head.shape)} and target_head {tuple(target_head.shape)} mismatch"
        )
    if pred_log_std_head.shape != target_head.shape:
        raise ValueError(
            f"pred_log_std_head {tuple(pred_log_std_head.shape)} and target_head {tuple(target_head.shape)} mismatch"
        )
    log_std = pred_log_std_head.clamp(min=float(log_std_min), max=float(log_std_max))
    err = pred_mean_head - target_head
    p_idx = phase_index
    if (
        p_idx is None
        and normalize_phi_head(phi_head) == "angle"
        and err.shape[-1] == param5_output_dim("angle")
    ):
        p_idx = int(param5_layout("angle")["phi_angle"])
    if p_idx is not None:
        err_phi = torch.atan2(torch.sin(err[..., p_idx]), torch.cos(err[..., p_idx]))
        err = err.clone()
        err[..., p_idx] = err_phi
    nll = uncertainty_nll_terms(err, log_std, dist, student_t_dof)
    return nll.mean(), log_std


def split_param5_uncertainty_prediction(
    pred: torch.Tensor,
    *,
    phi_head: str,
    two_component: bool,
    predict_uncertainty: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Split param5 prediction into mean, optional log_std block, and optional tail.
    """
    if not predict_uncertainty:
        return pred, None, None
    base_dim = param5_total_output_dim(phi_head, two_component=two_component)
    if pred.shape[-1] < 2 * base_dim:
        raise ValueError(
            f"predict_uncertainty=1 expects at least {2*base_dim} outputs, got {tuple(pred.shape)}"
        )
    mean = pred[..., :base_dim]
    log_std = pred[..., base_dim : 2 * base_dim]
    tail = pred[..., 2 * base_dim :]
    return mean, log_std, tail


def glitch_loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mu, log_sigma = pred[:, : predFields.PHI].reshape(-1, 6, 2).unbind(-1)
    tgt = target[:, IDX_TGT_MU]
    return _safe_nll(mu, log_sigma, tgt) + mse_angle(
        pred[:, predFields.PHI], target[:, targetFields.PHI]
    )


def glitch_param5_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    phi_head: str = "angle",
    k_label: torch.Tensor | None = None,
    two_component: bool = False,
    comp2_gating: str = "none",
    lambda_comp2: float = 0.01,
    param_loss_type: str = "mse",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    comp2_gating = normalize_comp2_gating(comp2_gating)
    expected_dim = param5_total_output_dim(
        phi_head, two_component=two_component
    )
    target_dim = param5_output_dim("angle")
    if pred.shape[-1] != expected_dim or target.shape[-1] != target_dim:
        raise ValueError(
            f"param5 loss expects pred (B,{expected_dim}) and target (B,{target_dim}), got {pred.shape} / {target.shape}"
        )
    # Clamp to keep MSE stable and prevent runaway magnitudes
    pred = torch.clamp(pred, -20.0, 20.0)
    target = torch.clamp(target, -20.0, 20.0)

    layout = param5_layout("angle")
    pred_raw, pred_angle, pred2_angle = split_param5_prediction(
        pred, phi_head=phi_head, two_component=two_component
    )
    log_amp = pred_angle[..., layout["log_amp"]]
    phi = pred_angle[..., layout["phi_angle"]]
    log_f0 = pred_angle[..., layout["log_f0"]]
    log_gamma = pred_angle[..., layout["log_gamma"]]
    t0 = pred_angle[..., layout["t0"]]

    t_log_amp = target[..., layout["log_amp"]]
    t_phi = target[..., layout["phi_angle"]]
    t_log_f0 = target[..., layout["log_f0"]]
    t_log_gamma = target[..., layout["log_gamma"]]
    t_t0 = target[..., layout["t0"]]
    env_loss = (
        _regression_loss(log_amp, t_log_amp, loss_type=param_loss_type)
        + _regression_loss(log_f0, t_log_f0, loss_type=param_loss_type)
        + _regression_loss(log_gamma, t_log_gamma, loss_type=param_loss_type)
    )
    if normalize_phi_head(phi_head) == "angle" and str(param_loss_type).lower() == "mse":
        phi_loss = mse_angle(phi, t_phi)
    else:
        phi_loss = phase_sincos_loss(
            pred_raw,
            target,
            phi_head=phi_head,
            loss_type=param_loss_type,
            normalize_pred=True,
        )
    shift_loss = phi_loss + _regression_loss(t0, t_t0, loss_type=param_loss_type)
    phi_delta = param5_phase_delta(pred_raw, target, phi_head=phi_head)
    phi_circ_mae = phi_delta.abs().mean()
    phi_circ_rmse = torch.sqrt(phi_delta.pow(2).mean())
    total = env_loss + shift_loss
    comps = {
        "env": env_loss,
        "shift": shift_loss,
        "phi_circ_mae_rad": phi_circ_mae,
        "phi_circ_rmse_rad": phi_circ_rmse,
    }
    if two_component and pred2_angle is not None and comp2_gating == "oracle":
        comp2_mask = _comp2_mask(
            k_label,
            pred2_angle.shape[0],
            device=pred2_angle.device,
            dtype=pred2_angle.dtype,
            comp2_gating=comp2_gating,
        )
        comp2_amp = pred2_angle[..., layout["log_amp"]]
        denom = torch.clamp(comp2_mask.sum(), min=1.0)
        comp2_reg = ((comp2_amp.pow(2) * comp2_mask).sum()) / denom
        total = total + float(lambda_comp2) * comp2_reg
        comps["comp2_reg"] = comp2_reg
    return total, comps


def param5_point_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    phi_head: str = "angle",
    two_component: bool = False,
    param_loss_type: str = "huber",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred1_raw, pred1_angle, _ = split_param5_prediction(
        pred, phi_head=phi_head, two_component=two_component
    )
    target_dim = param5_output_dim("angle")
    if target.shape[-1] != target_dim:
        raise ValueError(
            f"param5 point loss expects target (B,{target_dim}), got {tuple(target.shape)}"
        )
    p = param5_layout("angle")
    env_loss = (
        _regression_loss(
            pred1_angle[..., p["log_amp"]],
            target[..., p["log_amp"]],
            loss_type=param_loss_type,
        )
        + _regression_loss(
            pred1_angle[..., p["log_f0"]],
            target[..., p["log_f0"]],
            loss_type=param_loss_type,
        )
        + _regression_loss(
            pred1_angle[..., p["log_gamma"]],
            target[..., p["log_gamma"]],
            loss_type=param_loss_type,
        )
    )
    t0_loss = _regression_loss(
        pred1_angle[..., p["t0"]],
        target[..., p["t0"]],
        loss_type=param_loss_type,
    )
    phi_delta = param5_phase_delta(pred1_raw, target, phi_head=phi_head)
    phi_loss = phase_sincos_loss(
        pred1_raw,
        target,
        phi_head=phi_head,
        loss_type=param_loss_type,
        normalize_pred=True,
    )
    shift_loss = t0_loss + phi_loss
    total = env_loss + shift_loss
    comps = {
        "env": env_loss,
        "shift": shift_loss,
        "phi_circ_mae_rad": phi_delta.abs().mean(),
        "phi_circ_rmse_rad": torch.sqrt(phi_delta.pow(2).mean()),
    }
    return total, comps


def param5_uncertainty_loss(
    pred_mean: torch.Tensor,
    pred_log_std: torch.Tensor,
    target: torch.Tensor,
    *,
    phi_head: str = "angle",
    two_component: bool = False,
    nll_distribution: str = "gaussian",
    student_t_dof: float = 5.0,
    log_std_min: float = -7.0,
    log_std_max: float = 2.0,
    uncertainty_include_phase: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target_dim = param5_output_dim("angle")
    if target.shape[-1] != target_dim:
        raise ValueError(
            f"param5 uncertainty loss expects target (B,{target_dim}), got {tuple(target.shape)}"
        )
    base_dim = param5_output_dim(phi_head)
    if pred_mean.shape[-1] < base_dim or pred_log_std.shape[-1] < base_dim:
        raise ValueError(
            f"param5 uncertainty loss expects at least {base_dim} mean/log_std dims, "
            f"got {tuple(pred_mean.shape)} / {tuple(pred_log_std.shape)}"
        )
    pred_mean_primary = pred_mean[..., :base_dim]
    pred_log_std_primary = pred_log_std[..., :base_dim]
    target_head = target_in_param_head_space(target, phi_head=phi_head)
    unc_idx, _ = param5_uncertainty_channels(
        phi_head=phi_head, include_phase=bool(uncertainty_include_phase)
    )
    gather_idx = torch.as_tensor(
        unc_idx, device=pred_mean_primary.device, dtype=torch.long
    )
    mean_for_nll = pred_mean_primary.index_select(dim=-1, index=gather_idx)
    log_std_for_nll = pred_log_std_primary.index_select(dim=-1, index=gather_idx)
    target_for_nll = target_head.index_select(dim=-1, index=gather_idx)
    phase_index = None
    if bool(uncertainty_include_phase) and normalize_phi_head(phi_head) == "angle":
        full_phase_idx = int(param5_layout("angle")["phi_angle"])
        if full_phase_idx in unc_idx:
            phase_index = int(unc_idx.index(full_phase_idx))
    nll, log_std_clamped = param_uncertainty_nll(
        mean_for_nll,
        log_std_for_nll,
        target_for_nll,
        phi_head=phi_head,
        distribution=nll_distribution,
        student_t_dof=student_t_dof,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
        phase_index=phase_index,
    )
    phase_dot = phase_sincos_loss(
        pred_mean_primary,
        target,
        phi_head=phi_head,
        normalize_pred=True,
        loss_mode="dot",
    )
    total = nll + phase_dot
    pred_raw_primary = pred_mean_primary
    phi_delta = param5_phase_delta(pred_raw_primary, target, phi_head=phi_head)
    comps = {
        "nll": nll,
        "phase_dot": phase_dot,
        "log_std_mean": log_std_clamped.mean(),
        "phi_circ_mae_rad": phi_delta.abs().mean(),
        "phi_circ_rmse_rad": torch.sqrt(phi_delta.pow(2).mean()),
        "env": total,
        "shift": torch.zeros_like(total),
    }
    return total, comps


def _weight_vector(
    src: torch.Tensor | None, template: torch.Tensor, name: str
) -> torch.Tensor:
    if src is None:
        raise ValueError(f"{name} weighting requested but '{name}_ref' is missing")
    w = torch.as_tensor(src, device=template.device, dtype=template.real.dtype)
    while w.dim() < template.dim():
        w = w.unsqueeze(0)
    if w.shape[-1] != template.shape[-1]:
        raise ValueError(
            f"{name}_ref shape {tuple(w.shape)} incompatible with residual {tuple(template.shape)}"
        )
    return w


def _zero_rfft_endpoints(x: torch.Tensor) -> torch.Tensor:
    """DC and Nyquist carry no continuous phase on the native 1024-sample grid."""
    return F.pad(x[..., 1:-1], (1, 1)) if x.shape[-1] == 513 else x


def learned_basis_waveform(
    coeffs: torch.Tensor,
    physics_ctx: dict,
    *,
    freq_len: int,
    basis_state: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Combine complex residual modes in the same space as the measured strain."""
    state = basis_state or {}
    re = state.get(physics_ctx.get("basis_re_name", "basis_re"), physics_ctx.get("basis_re"))
    im = state.get(physics_ctx.get("basis_im_name", "basis_im"), physics_ctx.get("basis_im"))
    if re is None or im is None:
        raise ValueError("Learned residual requires real and imaginary basis vectors")
    re = torch.as_tensor(re, device=coeffs.device, dtype=torch.float32)
    im = torch.as_tensor(im, device=coeffs.device, dtype=torch.float32)
    size = coeffs.shape[-1] // 2
    if re.ndim != 2 or im.shape != re.shape or re.shape[0] < size or coeffs.shape[-1] % 2:
        raise ValueError("Learned basis vectors and coefficients have incompatible shapes")
    modes = torch.stack((re[:size], im[:size]))
    if modes.shape[-1] != freq_len:
        modes = F.interpolate(modes, size=freq_len, mode="linear", align_corners=False)
    basis = torch.complex(*modes.unbind())
    whitened = physics_ctx.get("invasd") is not None
    if whitened:
        basis = _zero_rfft_endpoints(basis)
    if normalize_basis_norm(physics_ctx.get("basis_norm", "unit_energy")) == "unit_energy":
        energy = weighted_template_energy(
            basis,
            residual_weighting="none" if whitened else physics_ctx.get("residual_weighting", "none"),
            invasd_ref=physics_ctx.get("invasd_ref"),
            psd_ref=physics_ctx.get("psd_ref"),
        )
        basis = basis / energy.clamp_min(1e-12).sqrt().unsqueeze(-1).to(basis.dtype)
    weights = torch.complex(*coeffs.float().chunk(2, dim=-1))
    return weights @ basis


def decode_param5_pred(
    pred: torch.Tensor,
    target_scalers,
    *,
    phi_head: str = "angle",
    two_component: bool = False,
    comp2_mode: str = "lognormal",
    target_kind: str = "param5",
    amp_from_latent_decode: bool = False,
    clamp_abs: float = 20.0,
    return_unclamped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    _, pred1_angle, pred2_raw = split_param5_prediction(
        pred, phi_head=phi_head, two_component=two_component
    )
    p5 = param5_layout("angle")
    y1_raw = unscale_targets_tensor(pred1_angle, target_scalers, target_kind=target_kind)
    if amp_from_latent_decode:
        # Channel-0 is an unconstrained amplitude latent; decode it with a bounded sigmoid.
        y1_raw[..., p5["log_amp"]] = amp_from_latent(pred1_angle[..., p5["log_amp"]])
    y1 = clamp_param5_phys(y1_raw)
    y2 = None
    y2_raw = None
    if two_component and pred2_raw is not None:
        comp2_mode = normalize_comp2_mode(comp2_mode)
        y2_raw = unscale_targets_tensor(pred2_raw, target_scalers, target_kind=target_kind)
        if amp_from_latent_decode:
            y2_raw[..., p5["log_amp"]] = amp_from_latent(pred2_raw[..., p5["log_amp"]])
        if comp2_mode == "bump":
            y2_raw[..., p5["log_f0"]] = _bounded_from_latent(
                pred2_raw[..., p5["log_f0"]], *_BUMP_BOUNDS["fc"]
            )
            y2_raw[..., p5["log_gamma"]] = _bounded_from_latent(
                pred2_raw[..., p5["log_gamma"]], *_BUMP_BOUNDS["w"]
            )
            amp, phi, fc, width, t0 = y2_raw.unbind(-1)
            y2 = torch.stack((amp.clamp(*_PARAM5_PHYS_BOUNDS["amp"]), phi,
                              fc, width, t0.clamp(*_PARAM5_PHYS_BOUNDS["t0"])), dim=-1)
        else:
            y2 = clamp_param5_phys(y2_raw)
    if return_unclamped:
        return y1, y2, y1_raw, y2_raw
    return y1, y2


def synth_param5_from_decoded(
    y_phys: torch.Tensor,
    freqs: torch.Tensor,
    *,
    template_mode: str = "lognormal",
    invasd: torch.Tensor | None = None,
    exp_clip: float | None = 50.0,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    p = param5_layout("angle")
    mode = normalize_comp2_mode(template_mode)
    if mode == "lognormal":
        return torch_fglitch_from_sample(
            y_phys[..., p["log_amp"]],
            y_phys[..., p["phi_angle"]],
            y_phys[..., p["log_f0"]],
            y_phys[..., p["log_gamma"]],
            y_phys[..., p["t0"]],
            freqs=freqs,
            invasd=invasd,
            exp_clip=exp_clip,
            return_debug=return_debug,
        )

    # bump mode:
    # h2(f) = A2 * exp(i phi2) * exp(-2π i f t02) * exp(-(f - fc)^2 / (2 w^2))
    A = y_phys[..., p["log_amp"]].to(torch.float64)
    phi = y_phys[..., p["phi_angle"]].to(torch.float64)
    fc = y_phys[..., p["log_f0"]].to(torch.float64)
    w = y_phys[..., p["log_gamma"]].to(torch.float64).clamp_min(1e-6)
    t0 = y_phys[..., p["t0"]].to(torch.float64)
    f = freqs.to(device=y_phys.device, dtype=torch.float64).unsqueeze(0)
    env = torch.exp(-((f - fc.unsqueeze(-1)).pow(2)) / (2.0 * w.unsqueeze(-1).pow(2)))
    phase = phi.unsqueeze(-1) - (2.0 * torch.pi * f * t0.unsqueeze(-1))
    carrier = torch.complex(torch.cos(phase), torch.sin(phase))
    h = A.unsqueeze(-1) * env * carrier
    if invasd is not None:
        inv = invasd.to(device=h.device, dtype=h.real.dtype)
        if inv.shape not in (freqs.shape, h.shape):
            raise ValueError(f"invasd shape {inv.shape} incompatible with {h.shape}")
        h = h * inv
    h = h.to(torch.complex64)
    if return_debug:
        return h, {"env_exp_clip_count": 0.0}
    return h


def weighted_template_energy(
    h: torch.Tensor,
    *,
    residual_weighting: str,
    invasd_ref: torch.Tensor | None,
    psd_ref: torch.Tensor | None,
) -> torch.Tensor:
    power = h.real.to(torch.float64).pow(2) + h.imag.to(torch.float64).pow(2)
    mode = str(residual_weighting).lower()
    if mode == "invasd":
        inv = _weight_vector(invasd_ref, h, "invasd").to(torch.float64)
        power = power * inv.pow(2)
    elif mode == "psd":
        if psd_ref is None:
            inv = _weight_vector(invasd_ref, h, "invasd").to(torch.float64)
            psd = torch.reciprocal(torch.clamp(inv.pow(2), min=1e-8))
        else:
            psd = _weight_vector(psd_ref, h, "psd").to(torch.float64)
        power = power / torch.clamp(psd, min=1e-8, max=1e8)
    return power.sum(dim=-1)


def spectral_match_loss(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    *,
    residual_weighting: str,
    invasd_ref: torch.Tensor | None,
    psd_ref: torch.Tensor | None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Return one minus signed overlap. A phase flip must penalize subtraction.
    """
    mode = str(residual_weighting).lower()
    if mode == "invasd":
        w = _weight_vector(invasd_ref, h_pred, "invasd").to(torch.float64).pow(2)
    elif mode == "psd":
        if psd_ref is None:
            inv = _weight_vector(invasd_ref, h_pred, "invasd").to(torch.float64)
            w = torch.clamp(inv.pow(2), min=1e-8, max=1e8)
        else:
            psd = _weight_vector(psd_ref, h_pred, "psd").to(torch.float64)
            w = torch.reciprocal(torch.clamp(psd, min=1e-8, max=1e8))
    else:
        w = torch.ones_like(h_pred.real, dtype=torch.float64)
    pr = h_pred.real.to(torch.float64)
    pi = h_pred.imag.to(torch.float64)
    tr = h_true.real.to(torch.float64)
    ti = h_true.imag.to(torch.float64)
    inner_re = ((pr * tr + pi * ti) * w).sum(dim=-1)
    n_pred = torch.sqrt((((pr.pow(2) + pi.pow(2)) * w).sum(dim=-1)).clamp_min(float(eps)))
    n_true = torch.sqrt((((tr.pow(2) + ti.pow(2)) * w).sum(dim=-1)).clamp_min(float(eps)))
    match = (inner_re / (n_pred * n_true)).clamp(min=-1.0, max=1.0)
    return 1.0 - match


def compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mode: str,
    x: torch.Tensor | None = None,
    physics_ctx: dict | None = None,
    phi_head: str = "angle",
    k_label: torch.Tensor | None = None,
    two_component: bool = False,
    comp2_gating: str = "none",
    lambda_comp2: float = 0.01,
    basis_mode: str = "off",
    basis_size: int = 0,
    basis_state: dict[str, torch.Tensor] | None = None,
    objective: str = "subtract",
    param_loss_type: str = "mse",
    predict_uncertainty: bool = False,
    nll_distribution: str = "gaussian",
    uncertainty_student_t_dof: float = 5.0,
    uncertainty_log_std_min: float = -7.0,
    uncertainty_log_std_max: float = 2.0,
    uncertainty_include_phase: bool = False,
    return_components: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    comps: dict[str, torch.Tensor] = {}
    # Work in float32 for stability even if caller uses autocast
    pred_f = pred.float()
    target_f = target.float()
    invalid = ~pred_f.isfinite().all()
    if mode == "param5":
        invalid = invalid | ~target_f.isfinite().all()
    invasd = physics_ctx.get("invasd") if physics_ctx else None
    if invasd is not None:
        invalid = invalid | ~invasd.isfinite().all()
        # Inputs are whitened. Whiten each synthesized template exactly once.
        physics_ctx = {**physics_ctx, "residual_weighting": "none", "match_energy": False}
        invasd = _zero_rfft_endpoints(invasd)
    phi_head = normalize_phi_head(phi_head)
    comp2_gating = normalize_comp2_gating(comp2_gating)
    basis_mode = normalize_basis_mode(basis_mode)
    objective = normalize_objective(objective)
    basis_size = int(max(0, basis_size))
    pred_core_f = pred_f
    pred_unc_logstd_f = None
    if mode == "param5" and bool(predict_uncertainty):
        pred_unc_mean, pred_unc_logstd, pred_tail = split_param5_uncertainty_prediction(
            pred_f,
            phi_head=phi_head,
            two_component=two_component,
            predict_uncertainty=True,
        )
        pred_unc_logstd_f = pred_unc_logstd
        pred_core_f = (
            pred_unc_mean
            if pred_tail is None or pred_tail.numel() == 0
            else torch.cat((pred_unc_mean, pred_tail), dim=-1)
        )
    if mode == "param5" and basis_mode == "off":
        base_dim = param5_total_output_dim(phi_head, two_component=two_component)
        extra = int(pred_core_f.shape[-1]) - int(base_dim)
        if extra > 0 and extra % 2 == 0:
            basis_mode = "learned"
            basis_size = extra // 2

    pred_param_f = pred_core_f
    pred_basis_f = None
    if mode == "param5":
        pred_param_f, pred_angle, pred_basis_f = split_param5_with_basis(
            pred_core_f,
            phi_head=phi_head,
            two_component=two_component,
            basis_mode=basis_mode,
            basis_size=basis_size,
        )

        subtract_loss, subtract_comps = glitch_param5_loss(
            pred_param_f,
            target_f,
            phi_head=phi_head,
            k_label=k_label,
            two_component=two_component,
            comp2_gating=comp2_gating,
            lambda_comp2=lambda_comp2,
            param_loss_type=param_loss_type,
        )
        if bool(predict_uncertainty) and pred_unc_logstd_f is not None:
            point_loss, point_comps = param5_uncertainty_loss(
                pred_param_f,
                pred_unc_logstd_f,
                target_f,
                phi_head=phi_head,
                two_component=two_component,
                nll_distribution=nll_distribution,
                student_t_dof=float(uncertainty_student_t_dof),
                log_std_min=float(uncertainty_log_std_min),
                log_std_max=float(uncertainty_log_std_max),
                uncertainty_include_phase=bool(uncertainty_include_phase),
            )
        else:
            point_loss, point_comps = param5_point_loss(
                pred_param_f,
                target_f,
                phi_head=phi_head,
                two_component=two_component,
                param_loss_type=param_loss_type,
            )
        if objective in {"param", "hybrid"}:
            base_loss = point_loss
            comps = dict(point_comps)
            comps["param"] = point_loss
        else:
            base_loss = subtract_loss
            comps = dict(subtract_comps)
        comps["param_point"] = point_loss
        comps["subtract_obj"] = subtract_loss
    else:
        base_loss = glitch_loss_fn(pred_f, target_f)

    lambda_param = float(physics_ctx.get("lambda_param", 1.0)) if physics_ctx else 1.0
    total = lambda_param * base_loss

    if mode == "param5":
        lambda_nuis_phase = (
            float(physics_ctx.get("lambda_nuisance_phase", 0.0))
            if physics_ctx
            else 0.0
        )
        lambda_nuis_t0 = (
            float(physics_ctx.get("lambda_nuisance_t0", 0.0))
            if physics_ctx
            else 0.0
        )
        if (lambda_nuis_phase > 0.0) or (lambda_nuis_t0 > 0.0):
            p5 = param5_layout("angle")
            phi_delta = param5_phase_delta(
                pred_param_f[..., :param5_output_dim(phi_head)], target_f, phi_head=phi_head
            )
            nuis_phase = phi_delta.abs().mean()
            nuis_t0 = F.smooth_l1_loss(
                pred_angle[..., p5["t0"]], target_f[..., p5["t0"]]
            )
            if lambda_nuis_phase > 0.0:
                total = total + lambda_nuis_phase * nuis_phase
                comps["nuisance_phase"] = torch.nan_to_num(
                    nuis_phase, nan=0.0, posinf=50.0, neginf=50.0
                )
            if lambda_nuis_t0 > 0.0:
                total = total + lambda_nuis_t0 * nuis_t0
                comps["nuisance_t0"] = torch.nan_to_num(
                    nuis_t0, nan=0.0, posinf=50.0, neginf=50.0
                )

    if mode == "param5" and physics_ctx:
        lambda_overlap_aux = float(physics_ctx.get("lambda_overlap", 0.0))
        use_phys_resid = bool(physics_ctx.get("use_physics_residual", False))
        overlap_as_aux = bool(physics_ctx.get("overlap_as_aux", True))
        if (
            lambda_overlap_aux > 0.0
            and overlap_as_aux
            and (objective == "param" or not use_phys_resid)
        ):
            freqs = torch.as_tensor(physics_ctx["freqs"], device=pred_f.device)
            target_scalers = physics_ctx["target_scalers"]
            target_kind = physics_ctx.get("target_kind", mode)
            comp2_mode = normalize_comp2_mode(physics_ctx.get("comp2_mode", "lognormal"))
            y_pred, y2_pred = decode_param5_pred(
                pred_param_f,
                target_scalers,
                phi_head=phi_head,
                two_component=two_component,
                comp2_mode=comp2_mode,
                target_kind=target_kind,
                amp_from_latent_decode=bool(physics_ctx.get("amp_from_latent", False)),
                clamp_abs=20.0,
            )
            y_true = clamp_param5_phys(
                unscale_targets_tensor(target_f, target_scalers, target_kind=target_kind)
            )
            h_pred = synth_param5_from_decoded(y_pred, freqs=freqs, invasd=invasd)
            if two_component and y2_pred is not None:
                h2_pred = synth_param5_from_decoded(
                    y2_pred, freqs=freqs, template_mode=comp2_mode, invasd=invasd
                )
                if comp2_gating == "oracle":
                    m = _comp2_mask(
                        k_label,
                        pred_f.shape[0],
                        device=pred_f.device,
                        dtype=pred_f.dtype,
                        comp2_gating=comp2_gating,
                    )
                    h_pred = h_pred + m.unsqueeze(-1) * h2_pred
                else:
                    h_pred = h_pred + h2_pred
            h_true = synth_param5_from_decoded(y_true, freqs=freqs, invasd=invasd)
            residual_weighting = str(physics_ctx.get("residual_weighting", "none")).lower()
            overlap_aux = spectral_match_loss(
                h_pred,
                h_true,
                residual_weighting=residual_weighting,
                invasd_ref=physics_ctx.get("invasd_ref"),
                psd_ref=physics_ctx.get("psd_ref"),
            ).mean()
            total = total + lambda_overlap_aux * overlap_aux
            comps["overlap"] = torch.nan_to_num(
                overlap_aux, nan=0.0, posinf=50.0, neginf=50.0
            )

    if (
        physics_ctx
        and physics_ctx.get("use_physics_residual", False)
        and objective in {"subtract", "hybrid"}
    ):
        if x is None:
            raise ValueError("physics residual requested but input batch `x` is None")
        freqs = physics_ctx["freqs"].to(pred_f.device)
        target_scalers = physics_ctx["target_scalers"]
        feature_scalers = physics_ctx["feature_scalers"]
        target_kind = physics_ctx.get("target_kind", mode)
        comp2_mode = normalize_comp2_mode(physics_ctx.get("comp2_mode", "lognormal"))
        match_energy = bool(physics_ctx.get("match_energy", False))
        resid_relative = bool(physics_ctx.get("resid_relative", True))

        y_phys, y2_phys, y_raw, y2_raw = decode_param5_pred(
            pred_param_f,
            target_scalers,
            phi_head=phi_head,
            two_component=two_component,
            comp2_mode=comp2_mode,
            target_kind=target_kind,
            amp_from_latent_decode=bool(physics_ctx.get("amp_from_latent", False)),
            return_unclamped=True,
        )
        if physics_ctx.get("resid_decode_unclamped", invasd is None):
            y_phys, y2_phys = y_raw, y2_raw
        if y_phys.shape[-1] != param5_output_dim("angle"):
            raise ValueError(
                f"Physics residual expects 5-D parameter vectors, got shape {tuple(y_phys.shape)}"
            )

        # keep complex dtype; downstream uses .real/.imag, so avoid dropping imag part
        x_phys = inverse_feature_scaling_tensor(x, feature_scalers)
        if x_phys.dim() == 3 and x_phys.shape[1] == 1:
            x_phys = x_phys.squeeze(1)
        if invasd is not None:
            x_phys = _zero_rfft_endpoints(x_phys)

        h_hat = synth_param5_from_decoded(y_phys, freqs=freqs, invasd=invasd)
        residual_weighting = str(physics_ctx.get("residual_weighting", "none")).lower()
        basis_l1_term = None
        basis_energy_term = None
        overlap_loss = None
        if pred_basis_f is not None:
            h_basis = learned_basis_waveform(
                pred_basis_f, physics_ctx, freq_len=freqs.shape[-1], basis_state=basis_state,
            )
            h_hat = h_hat + h_basis
            c_re, c_im = pred_basis_f.chunk(2, dim=-1)
            basis_l1_term = torch.sqrt(c_re.square() + c_im.square() + _EPS).mean()
            basis_energy_term = weighted_template_energy(
                h_basis,
                residual_weighting=residual_weighting,
                invasd_ref=physics_ctx.get("invasd_ref"),
                psd_ref=physics_ctx.get("psd_ref"),
            ).mean()
        h2_hat = None
        comp2_mask = None
        if two_component and y2_phys is not None:
            h2_hat = synth_param5_from_decoded(
                y2_phys, freqs=freqs, template_mode=comp2_mode, invasd=invasd
            )
            comp2_mask = _comp2_mask(
                k_label,
                pred_f.shape[0],
                device=pred_f.device,
                dtype=pred_f.dtype,
                comp2_gating=comp2_gating,
            )
            h_hat = h_hat + comp2_mask.unsqueeze(-1) * h2_hat
        # Ensure complex dtype for downstream energy calculations
        if not torch.is_complex(x_phys):
            x_phys = torch.complex(x_phys, torch.zeros_like(x_phys))

        if match_energy:
            eps = 1e-12
            x_power = (x_phys.real.pow(2) + x_phys.imag.pow(2)).sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-9)
            h_power = (h_hat.real.pow(2) + h_hat.imag.pow(2)).sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-9)
            scale = torch.sqrt((x_power + eps) / (h_power + eps))
            h_hat = h_hat * scale
        resid = x_phys - h_hat
        resid_power_raw = resid.real.pow(2) + resid.imag.pow(2)
        sig_power_raw = x_phys.real.pow(2) + x_phys.imag.pow(2)
        resid_nonfinite = ~torch.isfinite(resid_power_raw)
        sig_nonfinite = ~torch.isfinite(sig_power_raw)
        nonfinite_mask = resid_nonfinite | sig_nonfinite
        nonfinite_frac = nonfinite_mask.float().mean()
        invalid = invalid | nonfinite_mask.any()
        resid_power = torch.nan_to_num(resid_power_raw, nan=1e6, posinf=1e6)
        sig_power = torch.nan_to_num(sig_power_raw, nan=1e6, posinf=1e6)
        if residual_weighting == "invasd":
            inv = _weight_vector(physics_ctx.get("invasd_ref"), resid, "invasd")
            power_w = inv.pow(2)
            resid_power = resid_power * power_w
            sig_power = sig_power * power_w
        elif residual_weighting == "psd":
            psd = physics_ctx.get("psd_ref")
            if psd is None:
                inv = _weight_vector(physics_ctx.get("invasd_ref"), resid, "invasd")
                psd = torch.reciprocal(torch.clamp(inv.pow(2), min=1e-8))
            psd_w = _weight_vector(psd, resid, "psd").clamp(min=1e-8, max=1e8)
            resid_power = resid_power / psd_w
            sig_power = sig_power / psd_w
        elif residual_weighting != "none":
            raise ValueError(f"Unsupported residual_weighting '{residual_weighting}'")
        lambda_overlap = float(physics_ctx.get("lambda_overlap", 0.0))
        if lambda_overlap > 0.0:
            y_true_phys = clamp_param5_phys(
                unscale_targets_tensor(target_f, target_scalers, target_kind=target_kind)
            )
            h_true = synth_param5_from_decoded(y_true_phys, freqs=freqs, invasd=invasd)
            overlap_loss = spectral_match_loss(
                h_hat,
                h_true,
                residual_weighting=residual_weighting,
                invasd_ref=physics_ctx.get("invasd_ref"),
                psd_ref=physics_ctx.get("psd_ref"),
            ).mean()

        comp2_reg_term = None
        comp2_softcap_term = None
        if two_component and h2_hat is not None:
            h2_power = h2_hat.real.pow(2) + h2_hat.imag.pow(2)
            if residual_weighting == "invasd":
                h2_power = h2_power * power_w
            elif residual_weighting == "psd":
                h2_power = h2_power / psd_w
            h2_energy = h2_power.sum(dim=-1).clamp(max=1e6)
            if comp2_mask is None or comp2_gating == "none":
                comp2_reg = h2_energy.mean()
            else:
                denom = torch.clamp(comp2_mask.sum(), min=1.0)
                comp2_reg = (h2_energy * comp2_mask).sum() / denom
            comp2_reg_term = comp2_reg
            softcap = float(physics_ctx.get("comp2_log_amp_softcap", 10.0))
            lam_softcap = float(physics_ctx.get("lambda_comp2_softcap", 0.0))
            if lam_softcap > 0.0 and y2_phys is not None:
                amp2_lin = y2_phys[..., param5_layout("angle")["log_amp"]]
                amp2_frac = amp_frac_from_linear(amp2_lin)
                frac_cap = amp_softcap_frac_from_threshold(softcap)
                comp2_softcap_term = F.relu(amp2_frac - frac_cap).pow(2).mean()

        resid_energy = resid_power.sum(dim=-1)
        if resid_relative:
            sig_energy = sig_power.sum(dim=-1).clamp_min(1e-9)
            resid_loss = (resid_energy / sig_energy).mean()
        else:
            resid_loss = resid_energy.mean()
        # Penalise non-finite trajectories instead of letting total collapse to zero.
        resid_loss = resid_loss + 50.0 * nonfinite_frac

        lambda_resid = float(physics_ctx.get("lambda_resid", 1.0))
        total = total + lambda_resid * resid_loss
        if overlap_loss is not None:
            total = total + lambda_overlap * overlap_loss
        if basis_l1_term is not None:
            total = total + float(physics_ctx.get("lambda_basis_l1", 0.0)) * basis_l1_term
        if basis_energy_term is not None:
            total = total + float(physics_ctx.get("lambda_basis_energy", 0.0)) * basis_energy_term
        if comp2_reg_term is not None:
            total = total + float(lambda_comp2) * comp2_reg_term
        if comp2_softcap_term is not None:
            total = total + float(physics_ctx.get("lambda_comp2_softcap", 0.0)) * comp2_softcap_term
        comps["param"] = base_loss
        comps["resid"] = torch.nan_to_num(resid_loss, nan=0.0, posinf=50.0, neginf=-50.0)
        comps["resid_nonfinite_frac"] = nonfinite_frac.detach()
        if basis_l1_term is not None:
            comps["basis_l1"] = torch.nan_to_num(
                basis_l1_term, nan=0.0, posinf=1e6, neginf=0.0
            )
        if basis_energy_term is not None:
            comps["basis_energy"] = torch.nan_to_num(
                basis_energy_term, nan=0.0, posinf=1e6, neginf=0.0
            )
        if comp2_reg_term is not None:
            comps["comp2_reg"] = torch.nan_to_num(
                comp2_reg_term, nan=0.0, posinf=1e6, neginf=0.0
            )
        if comp2_softcap_term is not None:
            comps["comp2_softcap"] = torch.nan_to_num(
                comp2_softcap_term, nan=0.0, posinf=1e6, neginf=0.0
            )
        if overlap_loss is not None:
            comps["overlap"] = torch.nan_to_num(
                overlap_loss, nan=0.0, posinf=50.0, neginf=50.0
            )

    invalid = invalid | ~torch.isfinite(total)
    if physics_ctx and physics_ctx.get("strict_finite", False) and invalid:
        raise FloatingPointError("Non-finite model output, label or loss")
    total = torch.where(invalid, torch.full_like(total, 1e12), total)
    return (total, comps) if return_components else total


__all__ = [
    "learned_basis_waveform",
    "normalize_phi_head",
    "normalize_comp2_gating",
    "normalize_comp2_mode",
    "normalize_basis_mode",
    "normalize_basis_norm",
    "normalize_objective",
    "param5_phys_bounds",
    "amp_max_value",
    "amp_from_latent",
    "amp_frac_from_linear",
    "amp_softcap_frac_from_threshold",
    "clamp_param5_phys",
    "param5_layout",
    "param5_output_dim",
    "param5_total_output_dim",
    "split_param5_prediction",
    "split_param5_with_basis",
    "phi_to_phasor",
    "phasor_to_angle",
    "param5_to_angle_space",
    "param5_phase_delta",
    "target_in_param_head_space",
    "param5_uncertainty_channels",
    "param_uncertainty_nll",
    "uncertainty_nll_terms",
    "split_param5_uncertainty_prediction",
    "decode_param5_pred",
    "synth_param5_from_decoded",
    "weighted_template_energy",
    "spectral_match_loss",
    "comp2_energy_ratio_tensor",
    "_safe_nll",
    "mse_angle",
    "phase_sincos_loss",
    "glitch_loss_fn",
    "glitch_param5_loss",
    "param5_point_loss",
    "param5_uncertainty_loss",
    "compute_loss",
]
