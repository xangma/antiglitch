import json
import sys
from pathlib import Path
import pytest
import torch
from antiglitch.cvnn.es.config import ESConfig, build_arg_parser, parse_args
from scripts.eggroll_es_cvnn import build_model


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    cfg = parse_args()
    default = ESConfig()
    assert cfg.train_mode == default.train_mode
    assert cfg.population_size == default.population_size
    assert cfg.noise_scale == default.noise_scale
    assert cfg.use_adam == default.use_adam
    assert cfg.run_name == default.run_name
    assert cfg.vectorized_eval == default.vectorized_eval


def test_build_arg_parser_overrides():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--population_size",
            "8",
            "--noise_scale",
            "0.2",
            "--use_adam",
            "--learning_rate",
            "0.01",
            "--run_name",
            "unit",
            "--compile",
            "--vectorized_eval",
            "--model_name",
            "param_transformer",
            "--transformer_d_model",
            "96",
            "--transformer_heads",
            "4",
            "--transformer_use_rel_pos_bias",
            "0",
            "--transformer_rel_pos_scheme",
            "log_freq",
            "--transformer_log_freq_buckets",
            "40",
            "--transformer_log_freq_max_ratio",
            "10.0",
            "--use_freq_features",
            "1",
            "--freq_features",
            "log_f,f_norm,f_m53",
            "--freq_feature_norm",
            "band_mean",
            "--detector_conditioning",
            "1",
            "--detector_fusion",
            "concat",
            "--num_latents",
            "12",
            "--train_aug_phase",
            "0",
            "--align_mode",
            "gt",
            "--align_ref_t0",
            "0.001",
            "--align_warmup_steps",
            "5",
            "--align_pred_every_n_steps",
            "3",
            "--phase_align_mode",
            "zero_mean",
            "--phase_align_ref_phi",
            "0.25",
            "--phase_align_warmup_steps",
            "7",
            "--phase_align_pred_every_n_steps",
            "4",
            "--phase_align_band_fmin",
            "30.0",
            "--phase_align_band_fmax",
            "600.0",
            "--lambda_overlap",
            "0.2",
            "--param_loss_type",
            "huber",
            "--predict_uncertainty",
            "1",
            "--nll_distribution",
            "student_t",
            "--uncertainty_student_t_dof",
            "4.0",
            "--uncertainty_log_std_min",
            "-6.0",
            "--uncertainty_log_std_max",
            "1.5",
            "--uncertainty_include_phase",
            "1",
            "--sgd_epochs",
            "3",
            "--sgd_lr",
            "0.0005",
            "--residual_weighting",
            "psd",
            "--phi_head",
            "sincos",
            "--two_component",
            "1",
            "--comp2_mode",
            "bump",
            "--comp2_gating",
            "oracle",
            "--lambda_comp2",
            "0.02",
            "--lambda_comp2_softcap",
            "0.03",
            "--comp2_log_amp_softcap",
            "9.5",
            "--materialize_train",
            "1",
            "--materialize_test",
            "0",
            "--materialize_chunk",
            "1024",
            "--log_backend",
            "wandb",
            "--wandb_project",
            "ag-test",
            "--wandb_mode",
            "offline",
            "--log_interval_steps",
            "3",
            "--log_examples",
            "2",
            "--fixed_eval_batches",
            "1",
            "--fixed_eval_batches_n",
            "16",
            "--print_best_only",
            "1",
            "--strict_ckpt_load",
            "1",
            "--eval_baseline_dir",
            "reports/baseline_ref",
            "--objective",
            "hybrid",
            "--select_best_by",
            "eval_test_param_score_mean",
            "--param_w_log_amp",
            "1.5",
            "--param_w_log_f0",
            "1.1",
            "--param_w_log_gamma",
            "0.9",
            "--param_w_t0_ms",
            "2.0",
            "--param_w_phi",
            "0.7",
            "--train_mode",
            "sgd",
        ]
    )
    assert args.train_mode == "sgd"
    assert args.population_size == 8
    assert args.noise_scale == 0.2
    assert args.use_adam is True
    assert args.learning_rate == 0.01
    assert args.run_name == "unit"
    assert args.compile is True
    assert args.vectorized_eval is True
    assert args.model_name == "param_transformer"
    assert args.transformer_d_model == 96
    assert args.transformer_heads == 4
    assert args.transformer_use_rel_pos_bias == 0
    assert args.transformer_rel_pos_scheme == "log_freq"
    assert args.transformer_log_freq_buckets == 40
    assert args.transformer_log_freq_max_ratio == pytest.approx(10.0)
    assert args.use_freq_features == 1
    assert args.freq_features == "log_f,f_norm,f_m53"
    assert args.freq_feature_norm == "band_mean"
    assert args.detector_conditioning == 1
    assert args.detector_fusion == "concat"
    assert args.num_latents == 12
    assert args.train_aug_phase == 0
    assert args.align_mode == "gt"
    assert args.align_ref_t0 == pytest.approx(0.001)
    assert args.align_warmup_steps == 5
    assert args.align_pred_every_n_steps == 3
    assert args.phase_align_mode == "zero_mean"
    assert args.phase_align_ref_phi == pytest.approx(0.25)
    assert args.phase_align_warmup_steps == 7
    assert args.phase_align_pred_every_n_steps == 4
    assert args.phase_align_band_fmin == pytest.approx(30.0)
    assert args.phase_align_band_fmax == pytest.approx(600.0)
    assert args.lambda_overlap == pytest.approx(0.2)
    assert args.param_loss_type == "huber"
    assert args.predict_uncertainty == 1
    assert args.nll_distribution == "student_t"
    assert args.uncertainty_student_t_dof == pytest.approx(4.0)
    assert args.uncertainty_log_std_min == pytest.approx(-6.0)
    assert args.uncertainty_log_std_max == pytest.approx(1.5)
    assert args.uncertainty_include_phase == 1
    assert args.sgd_epochs == 3
    assert args.sgd_lr == pytest.approx(0.0005)
    assert args.residual_weighting == "psd"
    assert args.phi_head == "sincos"
    assert args.two_component == 1
    assert args.comp2_mode == "bump"
    assert args.comp2_gating == "oracle"
    assert args.lambda_comp2 == 0.02
    assert args.lambda_comp2_softcap == 0.03
    assert args.comp2_log_amp_softcap == 9.5
    assert args.materialize_train == 1
    assert args.materialize_test == 0
    assert args.materialize_chunk == 1024
    assert args.log_backend == "wandb"
    assert args.wandb_project == "ag-test"
    assert args.wandb_mode == "offline"
    assert args.log_interval_steps == 3
    assert args.log_examples == 2
    assert args.fixed_eval_batches == 1
    assert args.fixed_eval_batches_n == 16
    assert args.print_best_only == 1
    assert args.strict_ckpt_load == 1
    assert args.eval_baseline_dir == "reports/baseline_ref"
    assert args.objective == "hybrid"
    assert args.select_best_by == "eval_test_param_score_mean"
    assert args.param_w_log_amp == pytest.approx(1.5)
    assert args.param_w_log_f0 == pytest.approx(1.1)
    assert args.param_w_log_gamma == pytest.approx(0.9)
    assert args.param_w_t0_ms == pytest.approx(2.0)
    assert args.param_w_phi == pytest.approx(0.7)


def test_build_model_msres_small_accepts_default_kwargs():
    cfg = ESConfig(model_name="msres_small", device="cpu")
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 32, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 13)


def test_build_model_param_encoder_sincos_head_outputs_6():
    cfg = ESConfig(model_name="param_encoder", target_kind="param5", phi_head="sincos", device="cpu")
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 32, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 6)


def test_build_model_param_encoder_sincos_two_component_outputs_11():
    cfg = ESConfig(
        model_name="param_encoder",
        target_kind="param5",
        phi_head="sincos",
        two_component=True,
        device="cpu",
    )
    model = build_model(cfg, torch.device("cpu"))
    x = torch.randn(2, 32, dtype=torch.complex64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 11)


def test_parse_args_subtraction_prod_preset_applies_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--preset", "subtraction_prod"])
    cfg = parse_args()
    assert cfg.preset == "subtraction_prod"
    assert cfg.phi_head == "angle"
    assert cfg.two_component is False
    assert cfg.materialize_train is True
    assert cfg.materialize_test is False
    assert cfg.use_physics_residual is True
    assert cfg.residual_weighting == "psd"
    assert cfg.lambda_resid == pytest.approx(0.03)


def test_parse_args_param_prod_preset_applies_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--preset", "param_prod"])
    cfg = parse_args()
    assert cfg.preset == "param_prod"
    assert cfg.objective == "param"
    assert cfg.eval_bundle is True
    assert cfg.fixed_eval_batches is True
    assert cfg.fixed_eval_batches_n == 16
    assert cfg.select_best_by == "eval_test_param_rmse_mean"
    assert cfg.materialize_train is True
    assert cfg.materialize_test is False


def test_parse_args_transformer_param_prod_preset_applies_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--preset", "transformer_param_prod"])
    cfg = parse_args()
    assert cfg.preset == "transformer_param_prod"
    assert cfg.model_name == "param_transformer"
    assert cfg.target_kind == "param5"
    assert cfg.objective == "param"
    assert cfg.detector_conditioning is True
    assert cfg.eval_bundle is True
    assert cfg.fixed_eval_batches is True
    assert cfg.fixed_eval_batches_n == 16


def test_parse_args_transformer_param_pe_sgd_preset_applies_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--preset", "transformer_param_pe_sgd"])
    cfg = parse_args()
    assert cfg.preset == "transformer_param_pe_sgd"
    assert cfg.train_mode == "sgd"
    assert cfg.model_name == "param_transformer"
    assert cfg.target_kind == "param5"
    assert cfg.objective == "param"
    assert cfg.phi_head == "sincos"
    assert cfg.param_loss_type == "huber"
    assert cfg.use_freq_features is False
    assert cfg.transformer_rel_pos_scheme == "index"
    assert cfg.transformer_log_freq_buckets == 48
    assert cfg.transformer_log_freq_max_ratio == pytest.approx(8.0)
    assert cfg.align_mode == "none"
    assert cfg.align_ref_t0 == pytest.approx(0.0)
    assert cfg.align_warmup_steps == 0
    assert cfg.align_pred_every_n_steps == 1
    assert cfg.phase_align_mode == "none"
    assert cfg.phase_align_ref_phi == pytest.approx(0.0)
    assert cfg.phase_align_warmup_steps == 0
    assert cfg.phase_align_pred_every_n_steps == 1
    assert cfg.phase_align_band_fmin is None
    assert cfg.phase_align_band_fmax is None
    assert cfg.predict_uncertainty is True
    assert cfg.nll_distribution == "student_t"
    assert cfg.uncertainty_student_t_dof == pytest.approx(4.0)
    assert cfg.uncertainty_include_phase is False
    assert cfg.detector_fusion == "none"
    assert cfg.num_latents == 8
    assert cfg.lambda_overlap == pytest.approx(0.0)
    assert cfg.use_physics_residual is False


def test_parse_args_subtraction_prod_preset_respects_explicit_overrides(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--preset",
            "subtraction_prod",
            "--two_component",
            "0",
            "--lambda_comp2",
            "0.5",
            "--residual_weighting",
            "invasd",
            "--materialize_train",
            "0",
        ],
    )
    cfg = parse_args()
    assert cfg.two_component is False
    assert cfg.lambda_comp2 == pytest.approx(0.5)
    assert cfg.residual_weighting == "invasd"
    assert cfg.materialize_train is False


ARCHIVED_CHECKPOINT = Path("antiglitch/checkpoints/v1_2_prod_seed123_best_by_eval_k1.pt")


def test_historical_checkpoint_selection():
    path = ARCHIVED_CHECKPOINT.with_suffix(".best_by_eval.json")
    if not path.is_file():
        pytest.skip("The historical v1.2 selection metadata is optional")
    metadata = json.loads(path.read_text())
    assert metadata["select_best_by"] == "eval_test_k1"
    assert metadata["best"]["split"] == "test"


def test_production_checkpoint_exists_and_loads():
    ckpt = ARCHIVED_CHECKPOINT
    if not ckpt.is_file():
        pytest.skip("The historical v1.2 weights are an optional local artifact")
    payload = torch.load(ckpt, map_location="cpu")
    assert isinstance(payload, dict), "Expected checkpoint payload dict."
    # ES checkpoints always include flattened theta plus metadata used for resume.
    assert "theta" in payload and ("generation" in payload or "gen" in payload)
