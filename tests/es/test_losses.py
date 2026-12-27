import torch
import pytest
import math
from antiglitch.cvnn.es.losses import (
    amp_from_latent,
    amp_max_value,
    comp2_energy_ratio_tensor,
    decode_param5_pred,
    glitch_loss_fn,
    glitch_param5_loss,
    compute_loss,
    learned_basis_waveform,
    param_uncertainty_nll,
    param5_uncertainty_channels,
    param5_phase_delta,
    split_param5_uncertainty_prediction,
    target_in_param_head_space,
    phase_sincos_loss,
    split_param5_prediction,
    synth_param5_from_decoded,
    spectral_match_loss,
    uncertainty_nll_terms,
)
from antiglitch.cvnn.catalogue import unscale_targets_tensor


def test_signed_overlap_and_finite_loss_guards():
    x = torch.ones(3, 8, dtype=torch.complex64)
    y = x * torch.tensor([1., 1j, -1.])[:, None]
    losses = spectral_match_loss(y, x, residual_weighting="none", invasd_ref=None, psd_ref=None)
    torch.testing.assert_close(losses, torch.arange(3, dtype=losses.dtype))
    pred = torch.zeros(1, 6, requires_grad=True)
    target = torch.zeros(1, 5)
    compute_loss(pred, target, "param5", phi_head="sincos", objective="param").backward()
    assert torch.isfinite(pred.grad).all()
    bad = target.clone()
    bad[:, 0] = float("nan")
    assert compute_loss(bad, target, "param5") > 100
    with pytest.raises(FloatingPointError):
        compute_loss(bad, target, "param5", physics_ctx={"strict_finite": True})


@pytest.mark.parametrize("dof", [1., 4., 11.])
def test_student_t_nll_matches_torch(dof):
    errors = torch.tensor([-1.2, 0., 3.])
    scale = torch.tensor([0.1, 1., 2.])
    ref = -torch.distributions.StudentT(dof, scale=scale).log_prob(errors)
    torch.testing.assert_close(uncertainty_nll_terms(errors, scale.log(), "student_t", dof), ref)


def test_whitened_loss_uses_each_event_once_and_backpropagates():
    freq = torch.arange(513) * 8.
    inv = torch.stack([torch.linspace(0., 1., 513), torch.linspace(1., 0., 513)])
    label = torch.tensor([[6., 0.7, 4., 1., 0.001]]).expand(2, -1)
    y = unscale_targets_tensor(label, [(0., 1.)] * 5)
    for kind in ("lognormal", "bump"):
        raw = synth_param5_from_decoded(y, freq, template_mode=kind)
        white = synth_param5_from_decoded(y, freq, template_mode=kind, invasd=inv)
        torch.testing.assert_close(white, raw * inv)
    x = synth_param5_from_decoded(y, freq, invasd=inv)
    x[:, [0, -1]] = 500.
    ctx = dict(
        use_physics_residual=True, target_scalers=[(0., 1.)] * 5, lambda_overlap=0.1,
        feature_scalers={"real": (0., 1.), "imag": (0., 1.)}, freqs=freq,
        invasd=inv, residual_weighting="psd", match_energy=True,
    )
    pred = target_in_param_head_space(label, phi_head="sincos")
    pred[:, 0] = torch.log1p(0.5 * torch.expm1(pred[:, 0]))
    pred.requires_grad_()
    for objective in ("param", "hybrid"):
        total, comps = compute_loss(
            pred, label, "param5", x=x, phi_head="sincos", objective=objective,
            physics_ctx=ctx, return_components=True,
        )
        total.backward()
        assert torch.isfinite(pred.grad).all()
        if objective == "hybrid":
            assert float(comps["resid"].detach()) == pytest.approx(0.25, abs=1e-5)


def test_whitened_basis_excludes_real_bins_before_normalization():
    modes = torch.zeros(1, 513)
    modes[:, [0, -1]] = 1e4
    modes[:, 1] = 2.
    modes.requires_grad_()
    coeffs = torch.tensor([[3., 4.]], requires_grad=True)
    ctx = dict(basis_re=modes, basis_im=torch.zeros_like(modes), invasd=torch.ones_like(modes))
    waveform = learned_basis_waveform(coeffs, ctx, freq_len=513)
    assert waveform[0, 1] == 3 + 4j
    assert torch.count_nonzero(waveform) == 1
    waveform.abs().square().sum().backward()
    torch.testing.assert_close(coeffs.grad, 2 * coeffs)
    assert not modes.grad[:, [0, -1]].any()
    with pytest.raises(ValueError, match="basis vectors"):
        learned_basis_waveform(coeffs, {}, freq_len=513)
    with torch.no_grad():
        modes[:, 1] = float("nan")
    ctx.update(
        strict_finite=True, use_physics_residual=True, freqs=torch.arange(513) * 8.,
        target_scalers=[(0., 1.)] * 5, feature_scalers={"real": (0., 1.), "imag": (0., 1.)},
    )
    with pytest.raises(FloatingPointError):
        compute_loss(torch.ones(1, 7), torch.zeros(1, 5), "param5", x=waveform, physics_ctx=ctx,
                     basis_mode="learned", basis_size=1)


def test_glitch_loss_no_nan_on_extreme_inputs():
    # Large values should be clamped and stay finite
    pred = torch.full((2, 13), 50.0)
    target = torch.zeros(2, 7)
    loss = glitch_loss_fn(pred, target)
    assert torch.isfinite(loss)


def test_glitch_param5_loss_components_and_total():
    pred = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5], [0.2, -0.1, 0.0, 0.1, -0.2]])
    target = torch.zeros_like(pred)
    total, comps = glitch_param5_loss(pred, target)
    assert "env" in comps and "shift" in comps
    assert torch.isclose(total, comps["env"] + comps["shift"])


def test_glitch_param5_loss_bad_shape_raises():
    pred = torch.randn(2, 4)
    target = torch.randn(2, 5)
    with pytest.raises(ValueError):
        glitch_param5_loss(pred, target)


def test_compute_loss_param5_returns_components():
    pred = torch.randn(2, 5)
    target = torch.zeros_like(pred)
    total, comps = compute_loss(pred, target, mode="param5", return_components=True)
    assert "env" in comps and "shift" in comps
    assert torch.isclose(total, comps["env"] + comps["shift"])


def test_compute_loss_with_physics_residual_finishes():
    batch = 2
    freq_bins = 8
    pred = torch.zeros(batch, 5)
    target = torch.zeros_like(pred)
    x = torch.ones(batch, freq_bins, dtype=torch.complex64)
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 5.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
    }
    total, comps = compute_loss(
        pred, target, mode="param5", x=x, physics_ctx=physics_ctx, return_components=True
    )
    assert torch.isfinite(total)
    assert "param" in comps and "resid" in comps


def test_compute_loss_with_weighted_residual_variants():
    torch.manual_seed(0)
    batch = 3
    freq_bins = 16
    pred = torch.randn(batch, 5) * 0.2
    target = torch.zeros_like(pred)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    invasd = torch.linspace(0.5, 1.5, freq_bins)

    base_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 5.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": False,
        "resid_relative": True,
        "lambda_param": 1.0,
        "lambda_resid": 1.0,
    }

    none_loss = compute_loss(
        pred, target, mode="param5", x=x, physics_ctx={**base_ctx, "residual_weighting": "none"}
    )
    invasd_loss = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx={**base_ctx, "residual_weighting": "invasd", "invasd_ref": invasd},
    )
    psd_loss = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx={
            **base_ctx,
            "residual_weighting": "psd",
            "invasd_ref": invasd,
            "psd_ref": torch.reciprocal(torch.clamp(invasd.pow(2), min=1e-8)),
        },
    )

    assert torch.isfinite(none_loss)
    assert torch.isfinite(invasd_loss)
    assert torch.isfinite(psd_loss)
    assert torch.isclose(invasd_loss, psd_loss, atol=1e-5, rtol=1e-4)


def test_decode_param5_pred_matches_manual_transform():
    torch.manual_seed(0)
    pred = torch.randn(4, 11)  # sincos + two_component
    scalers = [(0.2, 0.7), (0.0, 1.0), (0.1, 0.5), (0.2, 0.6), (-0.1, 0.4)]
    _, p1, p2 = split_param5_prediction(pred, phi_head="sincos", two_component=True)
    y1, y2, y1_raw, y2_raw = decode_param5_pred(
        pred,
        scalers,
        phi_head="sincos",
        two_component=True,
        target_kind="param5",
        amp_from_latent_decode=True,
        clamp_abs=20.0,
        return_unclamped=True,
    )
    y1_manual = unscale_targets_tensor(p1, scalers, target_kind="param5")
    y2_manual = unscale_targets_tensor(p2, scalers, target_kind="param5")
    assert torch.allclose(y1_raw[..., 1:], y1_manual[..., 1:], atol=1e-6, rtol=0.0)
    assert y2_raw is not None and torch.allclose(y2_raw[..., 1:], y2_manual[..., 1:], atol=1e-6, rtol=0.0)
    assert torch.allclose(y1_raw[..., 0], amp_from_latent(p1[..., 0]), atol=1e-6, rtol=0.0)
    assert y2_raw is not None and torch.allclose(y2_raw[..., 0], amp_from_latent(p2[..., 0]), atol=1e-6, rtol=0.0)
    assert torch.all(y1[:, 2] >= 10.0) and torch.all(y1[:, 2] <= 600.0)
    assert y2 is not None and torch.all(y2[:, 2] >= 10.0) and torch.all(y2[:, 2] <= 600.0)
    assert torch.all(y1[:, 0] >= 0.0) and torch.all(y1[:, 0] <= amp_max_value())
    assert y2 is not None and torch.all(y2[:, 0] >= 0.0) and torch.all(y2[:, 0] <= amp_max_value())


def test_amp_from_latent_is_bounded_and_monotonic():
    z = torch.tensor([-100.0, -5.0, 0.0, 5.0, 100.0], dtype=torch.float32)
    amp = amp_from_latent(z)
    amp_max = amp_max_value()
    assert torch.all(amp >= 0.0)
    assert torch.all(amp <= amp_max)
    assert torch.all(amp[1:] >= amp[:-1])


def test_comp2_energy_ratio_tiny_denominator_is_nan_with_reason():
    e1 = torch.tensor([1e-12, 2.0], dtype=torch.float64)
    e2 = torch.tensor([10.0, 1.0], dtype=torch.float64)
    ratio, valid, tiny, reason = comp2_energy_ratio_tensor(e1, e2, eps=1e-9)
    assert bool(tiny[0].item()) is True
    assert bool(valid[0].item()) is False
    assert torch.isnan(ratio[0])
    assert bool(valid[1].item()) is True
    assert torch.isclose(ratio[1], torch.tensor(0.5, dtype=torch.float64))
    assert reason == "tiny_h1_energy"


def test_decode_param5_pred_returns_unclamped_values_when_requested():
    pred = torch.zeros(2, 5)
    pred[:, 2] = 100.0  # drives decoded f0 above clamp bound
    scalers = [(0.0, 1.0)] * 5
    y1, y2, y1_raw, y2_raw = decode_param5_pred(
        pred,
        scalers,
        phi_head="angle",
        two_component=False,
        target_kind="param5",
        clamp_abs=20.0,
        return_unclamped=True,
    )
    assert y2 is None and y2_raw is None
    assert torch.all(y1[:, 2] <= 600.0)
    assert torch.any(y1_raw[:, 2] > 600.0)


def test_sincos_phase_wrap_boundary_small_error():
    eps = 1e-3
    target = torch.tensor([[0.0, math.pi - eps, 0.0, 0.0, 0.0]], dtype=torch.float32)
    # [log_amp, sin(phi), cos(phi), log_f0, log_gamma, t0]
    pred = torch.tensor(
        [[0.0, math.sin(-math.pi + eps), math.cos(-math.pi + eps), 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    _, comps = glitch_param5_loss(pred, target, phi_head="sincos")
    assert float(comps["phi_circ_mae_rad"]) < 0.01


def test_sincos_phase_normalization_invariant():
    target = torch.tensor([[0.0, math.pi / 2, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pred_unit = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pred_scaled = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    delta_unit = param5_phase_delta(pred_unit, target, phi_head="sincos")
    delta_scaled = param5_phase_delta(pred_scaled, target, phi_head="sincos")
    assert torch.allclose(delta_unit, delta_scaled, atol=1e-7, rtol=0.0)


def test_phase_sincos_loss_wrap_boundary_small():
    eps = 1e-3
    target = torch.tensor([[0.0, math.pi - eps, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pred = torch.tensor(
        [[0.0, math.sin(-math.pi + eps), math.cos(-math.pi + eps), 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    loss = phase_sincos_loss(pred, target, phi_head="sincos", loss_type="huber")
    assert float(loss) < 1e-4


def test_phase_sincos_loss_invariant_under_global_phase_shift():
    target = torch.zeros(8, 5, dtype=torch.float32)
    base_phi = torch.linspace(-2.8, 2.8, 8)
    target[:, 1] = base_phi
    pred = torch.zeros(8, 6, dtype=torch.float32)
    pred[:, 1] = torch.sin(base_phi + 0.15)
    pred[:, 2] = torch.cos(base_phi + 0.15)

    shift = 1.1
    target_shift = target.clone()
    target_shift[:, 1] = target_shift[:, 1] + shift
    pred_shift = pred.clone()
    pred_shift[:, 1] = torch.sin(base_phi + 0.15 + shift)
    pred_shift[:, 2] = torch.cos(base_phi + 0.15 + shift)

    l0 = phase_sincos_loss(pred, target, phi_head="sincos", loss_type="huber")
    l1 = phase_sincos_loss(
        pred_shift, target_shift, phi_head="sincos", loss_type="huber"
    )
    assert torch.allclose(l0, l1, atol=1e-6, rtol=1e-6)


def test_koi_comp2_mask_zero_for_non_koi_in_residual():
    batch = 3
    freq_bins = 16
    target = torch.zeros(batch, 5)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    # angle head + second component => 10 dims
    pred_a = torch.zeros(batch, 10)
    pred_b = pred_a.clone()
    pred_b[:, 5:] = torch.tensor([2.0, 1.0, 1.5, -1.0, 0.5])  # large comp2
    k_non_koi = torch.zeros(batch, dtype=torch.long)  # k=0 only
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 5.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
    }
    la = compute_loss(
        pred_a,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        k_label=k_non_koi,
        two_component=True,
        comp2_gating="oracle",
        lambda_comp2=0.1,
    )
    lb = compute_loss(
        pred_b,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        k_label=k_non_koi,
        two_component=True,
        comp2_gating="oracle",
        lambda_comp2=0.1,
    )
    assert torch.isfinite(la)
    assert torch.isfinite(lb)
    assert torch.allclose(la, lb, atol=1e-6, rtol=0.0)


def test_comp2_gating_none_does_not_require_k_labels_and_penalizes_all():
    batch = 3
    freq_bins = 16
    target = torch.zeros(batch, 5)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    pred = torch.zeros(batch, 10)
    pred[:, 5:] = torch.tensor([1.5, 0.5, 1.2, -0.8, 0.4])  # non-zero component2
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 5.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": False,
        "resid_relative": True,
    }
    total0, comps0 = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        k_label=None,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.0,
        return_components=True,
    )
    total1, comps1 = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        k_label=None,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.1,
        return_components=True,
    )
    assert torch.isfinite(total0)
    assert torch.isfinite(total1)
    assert "comp2_reg" in comps1
    assert float(comps1["comp2_reg"]) > 0.0
    assert float(total1) > float(total0)


def test_comp2_softcap_penalty_increases_smoothly_and_stays_finite():
    batch = 4
    freq_bins = 16
    target = torch.zeros(batch, 5)
    x = torch.zeros(batch, freq_bins, dtype=torch.complex64)
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 5.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": False,
        "resid_relative": False,
        "lambda_param": 0.0,
        "lambda_resid": 0.0,
        "lambda_comp2_softcap": 0.5,
        "comp2_log_amp_softcap": 10.0,
    }

    pred_lo = torch.zeros(batch, 10)
    pred_md = torch.zeros(batch, 10)
    pred_hi = torch.zeros(batch, 10)
    pred_lo[:, 5] = 2.0
    pred_md[:, 5] = 3.0
    pred_hi[:, 5] = 4.0

    l0, c0 = compute_loss(
        pred_lo,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.0,
        return_components=True,
    )
    l1, c1 = compute_loss(
        pred_md,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.0,
        return_components=True,
    )
    l2, c2 = compute_loss(
        pred_hi,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.0,
        return_components=True,
    )
    assert torch.isfinite(l0) and torch.isfinite(l1) and torch.isfinite(l2)
    s0 = float(c0.get("comp2_softcap", torch.tensor(0.0)))
    s1 = float(c1.get("comp2_softcap", torch.tensor(0.0)))
    s2 = float(c2.get("comp2_softcap", torch.tensor(0.0)))
    assert s0 >= 0.0
    assert s2 > s1 > s0
    assert float(l2) > float(l1) > float(l0)


def test_koi_comp2_koi_only_batch_stays_finite():
    batch = 4
    freq_bins = 32
    pred = torch.randn(batch, 10) * 0.2
    target = torch.randn(batch, 5) * 0.1
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    k_koi = torch.ones(batch, dtype=torch.long)  # k=1
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(1.0, 10.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(freq_bins),
        "strict_finite": True,
    }
    total, comps = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        k_label=k_koi,
        two_component=True,
        comp2_gating="oracle",
        lambda_comp2=0.01,
        return_components=True,
    )
    assert torch.isfinite(total)
    assert torch.isfinite(comps["resid"])


def test_comp2_bump_mode_physics_path_stays_finite():
    batch = 3
    freq_bins = 24
    pred = torch.randn(batch, 10) * 0.2
    target = torch.zeros(batch, 5)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(10.0, 600.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(freq_bins),
        "comp2_mode": "bump",
    }
    total, comps = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        two_component=True,
        comp2_gating="none",
        lambda_comp2=0.01,
        return_components=True,
    )
    assert torch.isfinite(total)
    assert torch.isfinite(comps["resid"])


def test_compute_loss_basis_mode_learned_stays_finite():
    torch.manual_seed(0)
    batch = 3
    freq_bins = 32
    basis_size = 2
    # param5 angle (5) + basis coeff tail (2*basis_size)
    pred = torch.randn(batch, 5 + (2 * basis_size)) * 0.1
    target = torch.zeros(batch, 5)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(10.0, 600.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(freq_bins),
        "basis_re": 1e-3 * torch.randn(basis_size, freq_bins),
        "basis_im": 1e-3 * torch.randn(basis_size, freq_bins),
        "basis_norm": "unit_energy",
        "lambda_basis_l1": 1e-4,
        "lambda_basis_energy": 1e-4,
    }
    total, comps = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        basis_mode="learned",
        basis_size=basis_size,
        return_components=True,
    )
    assert torch.isfinite(total)
    assert torch.isfinite(comps["resid"])
    assert "basis_l1" in comps
    assert "basis_energy" in comps


def test_compute_loss_overlap_term_is_reported_and_finite():
    torch.manual_seed(0)
    batch = 3
    freq_bins = 32
    pred = torch.randn(batch, 5) * 0.1
    target = torch.zeros(batch, 5)
    x = torch.randn(batch, freq_bins, dtype=torch.complex64)
    physics_ctx = {
        "use_physics_residual": True,
        "freqs": torch.linspace(10.0, 600.0, freq_bins),
        "target_scalers": [(0.0, 1.0)] * 5,
        "feature_scalers": {
            "real": (torch.zeros(freq_bins), torch.ones(freq_bins)),
            "imag": (torch.zeros(freq_bins), torch.ones(freq_bins)),
        },
        "target_kind": "param5",
        "match_energy": True,
        "resid_relative": True,
        "residual_weighting": "psd",
        "psd_ref": torch.ones(freq_bins),
        "lambda_overlap": 0.2,
    }
    total, comps = compute_loss(
        pred,
        target,
        mode="param5",
        x=x,
        physics_ctx=physics_ctx,
        objective="hybrid",
        return_components=True,
    )
    assert torch.isfinite(total)
    assert "overlap" in comps
    assert torch.isfinite(comps["overlap"])


def test_compute_loss_nuisance_weights_increase_total():
    pred = torch.zeros(4, 5)
    target = torch.zeros(4, 5)
    target[:, 1] = 1.0
    target[:, 4] = 0.5
    base = compute_loss(pred, target, mode="param5", objective="param")
    with_nuis = compute_loss(
        pred,
        target,
        mode="param5",
        objective="param",
        physics_ctx={
            "lambda_nuisance_phase": 1.0,
            "lambda_nuisance_t0": 1.0,
        },
    )
    assert torch.isfinite(base)
    assert torch.isfinite(with_nuis)
    assert float(with_nuis) > float(base)


@pytest.mark.parametrize("dist", ["gaussian", "student_t"])
def test_param_uncertainty_nll_has_finite_gradients(dist: str):
    torch.manual_seed(0)
    pred_mean = torch.randn(5, 6, requires_grad=True)
    pred_logstd = torch.randn(5, 6, requires_grad=True)
    target = torch.randn(5, 5)
    target_head = target_in_param_head_space(target, phi_head="sincos")
    nll, _ = param_uncertainty_nll(
        pred_mean,
        pred_logstd,
        target_head,
        phi_head="sincos",
        distribution=dist,
        student_t_dof=4.0,
        log_std_min=-7.0,
        log_std_max=2.0,
    )
    nll.backward()
    assert torch.isfinite(nll)
    assert pred_mean.grad is not None and torch.isfinite(pred_mean.grad).all()
    assert pred_logstd.grad is not None and torch.isfinite(pred_logstd.grad).all()


def test_compute_loss_param5_uncertainty_mode_smoke():
    torch.manual_seed(0)
    batch = 4
    base_dim = 6
    pred_mean = torch.randn(batch, base_dim)
    pred_logstd = torch.randn(batch, base_dim) * 0.1
    pred = torch.cat((pred_mean, pred_logstd), dim=-1)
    target = torch.zeros(batch, 5)
    total, comps = compute_loss(
        pred,
        target,
        mode="param5",
        objective="param",
        phi_head="sincos",
        predict_uncertainty=True,
        nll_distribution="gaussian",
        uncertainty_log_std_min=-7.0,
        uncertainty_log_std_max=2.0,
        return_components=True,
    )
    assert torch.isfinite(total)
    assert "nll" in comps
    assert torch.isfinite(comps["nll"])


def test_split_param5_uncertainty_prediction_shapes():
    pred = torch.randn(2, 12)
    mean, logstd, tail = split_param5_uncertainty_prediction(
        pred,
        phi_head="sincos",
        two_component=False,
        predict_uncertainty=True,
    )
    assert mean.shape == (2, 6)
    assert logstd is not None and logstd.shape == (2, 6)
    assert tail is not None and tail.shape == (2, 0)


def test_param5_uncertainty_channels_default_scalar_only():
    idx, names = param5_uncertainty_channels("sincos", include_phase=False)
    assert names == ["log_amp", "log_f0", "log_gamma", "t0"]
    assert idx == [0, 3, 4, 5]


def test_param5_uncertainty_scalar_nll_ignores_phase_logstd():
    torch.manual_seed(0)
    batch = 4
    base_dim = 6
    pred_mean = torch.randn(batch, base_dim)
    target = torch.randn(batch, 5)
    target_head = target_in_param_head_space(target, phi_head="sincos")
    pred_mean[:, 1:3] = target_head[:, 1:3]  # keep phase identical so phase_dot is unchanged

    pred_logstd_a = torch.full((batch, base_dim), -1.0)
    pred_logstd_b = pred_logstd_a.clone()
    pred_logstd_b[:, 1:3] = 2.0  # alter only phi_sin/phi_cos uncertainty

    pred_a = torch.cat((pred_mean, pred_logstd_a), dim=-1)
    pred_b = torch.cat((pred_mean, pred_logstd_b), dim=-1)

    _, comps_a = compute_loss(
        pred_a,
        target,
        mode="param5",
        objective="param",
        phi_head="sincos",
        predict_uncertainty=True,
        nll_distribution="student_t",
        uncertainty_student_t_dof=4.0,
        uncertainty_include_phase=False,
        return_components=True,
    )
    _, comps_b = compute_loss(
        pred_b,
        target,
        mode="param5",
        objective="param",
        phi_head="sincos",
        predict_uncertainty=True,
        nll_distribution="student_t",
        uncertainty_student_t_dof=4.0,
        uncertainty_include_phase=False,
        return_components=True,
    )
    assert torch.allclose(comps_a["nll"], comps_b["nll"], atol=1e-7, rtol=0.0)
