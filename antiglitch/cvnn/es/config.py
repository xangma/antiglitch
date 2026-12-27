import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
import torch

DEFAULT_PHASE_MODEL = "phase_equivariant"
PHASE_MODELS = ("phase_magnitude", "phase_time", "phase_real", "phase_complex",
                DEFAULT_PHASE_MODEL, "phase_hybrid")

# Defaults matching original script
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ESConfig:
    train_mode: str = "es"
    population_size: int = 64
    noise_scale: float = 0.01
    sigma_decay: float = 1.0
    sigma_min: float = 0.003
    learning_rate: float = 0.05
    use_adam: bool = False
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    rank: int = 16
    generations: int = 200
    eval_batches_per_member: int = 1
    eval_batches_per_member_val: int = 0
    fixed_eval_batches: bool = False
    fixed_eval_batches_n: int | None = None
    log_interval: int = 1
    print_best_only: bool = False
    progress_updates: int = 5
    val_interval: int = 20
    ckpt_path: str = str(PROJECT_ROOT / "checkpoints" / "es_cvnn.pt")
    log_dir: str = str(PROJECT_ROOT / "runs" / "tb")
    enable_tensorboard: bool = False
    log_backend: str = "none"
    wandb_project: str = "antiglitch"
    wandb_entity: str | None = None
    wandb_tags: str | None = None
    wandb_mode: str = "online"
    run_name: str | None = None
    log_interval_steps: int = 1
    log_examples: int = 0
    wandb_artifacts: bool = False
    eval_bundle: bool = False
    eval_bundle_outdir: str | None = None
    eval_every_gens: int = 0
    eval_max_eval_batches: int = 64
    eval_num_plots: int = 0
    eval_materialize_train: bool | None = None
    eval_materialize_test: bool | None = None
    eval_baseline_dir: str | None = None
    strict_ckpt_load: bool = True
    select_best_by: str = "fitness"
    tb_interval: int = 5
    tb_hist_dims: int = -1
    tb_scatter_dims: int = -1
    tb_embed: bool = False
    tb_embed_interval: int = 50
    train_batch_size: int = 512
    sgd_epochs: int = 10
    sgd_lr: float = 1e-3
    sgd_weight_decay: float = 0.01
    sgd_grad_clip: float = 1.0
    sgd_warmup_steps: int = 100
    sgd_amp: bool = False
    sgd_max_train_batches: int = 0
    sgd_max_val_batches: int = 0
    num_workers: int = 0
    device: str | torch.device = "cuda"
    require_device: str | None = None
    noise_device: str | torch.device | None = None
    materialize: bool = False
    materialize_train: bool = False
    materialize_test: bool = False
    materialize_chunk: int = 8192
    use_compile: bool = False
    compile_mode: str | None = None
    vectorized_eval: bool = False
    vectorized_eval_chunk: int = 0
    vectorized_eval_autocast: str | None = None
    complex_tensor_inputs: bool = False
    model_name: str = "msres"
    transformer_d_model: int = 128
    transformer_heads: int = 8
    transformer_layers: int = 4
    transformer_ff_mult: float = 4.0
    transformer_dropout: float = 0.1
    transformer_use_tf_mode: bool = False
    transformer_tf_n_fft: int = 128
    transformer_tf_hop_length: int = 32
    transformer_tf_win_length: int = 128
    transformer_max_rel_freq: int = 256
    transformer_max_rel_time: int = 64
    transformer_use_rel_pos_bias: bool = True
    transformer_rel_pos_scheme: str = "index"
    transformer_log_freq_buckets: int = 48
    transformer_log_freq_max_ratio: float = 8.0
    use_freq_features: bool = False
    freq_features: str = "log_f,f_norm,f_m53"
    freq_feature_norm: str = "band_mean"
    transformer_attn_score_mode: str = "standard"
    transformer_complex_score_alpha: float = 0.25
    detector_num_embeddings: int = 8
    detector_psd_stats_dim: int = 4
    detector_conditioning: bool = False
    detector_fusion: str = "none"
    num_latents: int = 8
    train_noise_aug: bool = True
    train_aug_phase: bool = True
    train_aug_time: bool = True
    align_mode: str = "none"
    align_ref_t0: float = 0.0
    align_warmup_steps: int = 0
    align_pred_every_n_steps: int = 1
    phase_align_mode: str = "none"
    phase_align_ref_phi: float = 0.0
    phase_align_warmup_steps: int = 0
    phase_align_pred_every_n_steps: int = 1
    phase_align_band_fmin: float | None = None
    phase_align_band_fmax: float | None = None
    target_kind: str = "full"
    objective: str = "subtract"
    phi_head: str = "angle"
    two_component: bool = False
    comp2_mode: str = "lognormal"
    comp2_gating: str = "none"
    lambda_comp2: float = 0.01
    lambda_comp2_softcap: float = 0.0
    comp2_log_amp_softcap: float = 10.0
    basis_mode: str = "off"
    basis_size: int = 4
    lambda_basis_l1: float = 0.0
    lambda_basis_energy: float = 0.0
    basis_init: str = "small_random"
    basis_norm: str = "unit_energy"
    use_physics_residual: bool = False
    lambda_param: float = 1.0
    lambda_resid: float = 1.0
    lambda_overlap: float = 0.0
    lambda_nuisance_phase: float = 0.0
    lambda_nuisance_t0: float = 0.0
    param_loss_type: str = "mse"
    predict_uncertainty: bool = False
    nll_distribution: str = "gaussian"
    uncertainty_student_t_dof: float = 5.0
    uncertainty_log_std_min: float = -7.0
    uncertainty_log_std_max: float = 2.0
    uncertainty_include_phase: bool = False
    param_w_log_amp: float = 1.0
    param_w_log_f0: float = 1.0
    param_w_log_gamma: float = 1.0
    param_w_t0_ms: float = 1.0
    param_w_phi: float = 1.0
    lambda_resid_warmup: int = 0
    residual_weighting: str = "none"
    activation: str = "modrelu"
    activation_bias: float = -0.1
    activation_slope: float = 1.0
    outtype: str = "complex"
    edge_clamp: bool = False
    use_mag_quant: bool = False
    mag_levels: int = 16
    mag_quant_warmup: int = 0
    resume: bool = False
    resume_ckpt: str | None = None
    seed: int | None = None
    fitness_shaping: str = "raw"
    profile: bool = False
    profile_steps: int = 1
    profile_dir: str | None = None
    memory_snapshot_interval: int = 0
    nvtx: bool = False
    auto_sigma_patience: int = 1_000_000
    auto_sigma_factor: float = 0.7
    auto_lr_factor: float = 0.7
    auto_var_thresh: float = 0.03
    max_step_ratio: float = 0.05
    rebuild_caches: bool = False
    use_fast_lora_conv: bool = False
    preset: str = "none"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EGGROLL-style ES trainer for CVNN")
    p.add_argument(
        "--train_mode",
        type=str,
        choices=["es", "sgd"],
        default=ESConfig.train_mode,
        help="Training backend: es (existing EGGROLL path) or sgd (AdamW backprop).",
    )
    p.add_argument("--population_size", type=int, default=ESConfig.population_size)
    p.add_argument("--noise_scale", type=float, default=ESConfig.noise_scale)
    p.add_argument("--sigma_decay", type=float, default=ESConfig.sigma_decay)
    p.add_argument("--sigma_min", type=float, default=ESConfig.sigma_min)
    p.add_argument(
        "--auto_sigma_patience", type=int, default=ESConfig.auto_sigma_patience
    )
    p.add_argument(
        "--auto_sigma_factor", type=float, default=ESConfig.auto_sigma_factor
    )
    p.add_argument("--auto_lr_factor", type=float, default=ESConfig.auto_lr_factor)
    p.add_argument("--auto_var_thresh", type=float, default=ESConfig.auto_var_thresh)
    p.add_argument("--max_step_ratio", type=float, default=ESConfig.max_step_ratio)
    p.add_argument("--learning_rate", type=float, default=ESConfig.learning_rate)
    p.add_argument("--use_adam", action="store_true", default=ESConfig.use_adam)
    p.add_argument("--adam_beta1", type=float, default=ESConfig.adam_beta1)
    p.add_argument("--adam_beta2", type=float, default=ESConfig.adam_beta2)
    p.add_argument("--adam_eps", type=float, default=ESConfig.adam_eps)
    p.add_argument("--rank", type=int, default=ESConfig.rank)
    p.add_argument("--generations", type=int, default=ESConfig.generations)
    p.add_argument(
        "--eval_batches_per_member", type=int, default=ESConfig.eval_batches_per_member
    )
    p.add_argument(
        "--eval_batches_per_member_val",
        type=int,
        default=ESConfig.eval_batches_per_member_val,
    )
    p.add_argument(
        "--fixed_eval_batches",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.fixed_eval_batches),
        help="Reuse one seeded set of shared eval batches across all generations.",
    )
    p.add_argument(
        "--fixed_eval_batches_n",
        type=int,
        default=ESConfig.fixed_eval_batches_n,
        help="Optional fixed number of shared eval batches when --fixed_eval_batches=1.",
    )
    p.add_argument("--log_interval", type=int, default=ESConfig.log_interval)
    p.add_argument(
        "--print_best_only",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.print_best_only),
        help="Emphasize best objective values in per-generation console logs.",
    )
    p.add_argument("--progress_updates", type=int, default=ESConfig.progress_updates)
    p.add_argument("--log_dir", type=str, default=ESConfig.log_dir)
    p.add_argument(
        "--log_backend",
        type=str,
        choices=["none", "tensorboard", "wandb"],
        default=ESConfig.log_backend,
        help="Optional experiment logger backend.",
    )
    p.add_argument("--wandb_project", type=str, default=ESConfig.wandb_project)
    p.add_argument("--wandb_entity", type=str, default=ESConfig.wandb_entity)
    p.add_argument(
        "--wandb_tags",
        type=str,
        default=ESConfig.wandb_tags,
        help="Comma-separated W&B tags.",
    )
    p.add_argument(
        "--wandb_mode",
        type=str,
        choices=["online", "offline", "disabled"],
        default=ESConfig.wandb_mode,
    )
    p.add_argument(
        "--wandb_artifacts",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.wandb_artifacts),
        help="When log_backend=wandb, optionally upload checkpoint/eval-bundle artifacts.",
    )
    p.add_argument("--profile", action="store_true", default=ESConfig.profile)
    p.add_argument("--profile_steps", type=int, default=ESConfig.profile_steps)
    p.add_argument("--profile_dir", type=str, default=ESConfig.profile_dir)
    p.add_argument(
        "--memory_snapshot_interval",
        type=int,
        default=ESConfig.memory_snapshot_interval,
    )
    p.add_argument("--nvtx", action="store_true", default=ESConfig.nvtx)
    p.add_argument("--run_name", type=str, default=ESConfig.run_name)
    p.add_argument(
        "--log_interval_steps",
        type=int,
        default=ESConfig.log_interval_steps,
        help="Logging cadence in generations for backend logger.",
    )
    p.add_argument(
        "--log_examples",
        type=int,
        default=ESConfig.log_examples,
        help="Optional example plot logging count (0 disables).",
    )
    p.add_argument(
        "--eval_bundle",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.eval_bundle),
        help="Enable baseline-style evaluation bundle writing during/after ES training.",
    )
    p.add_argument(
        "--eval_bundle_outdir",
        type=str,
        default=ESConfig.eval_bundle_outdir,
        help="Output folder for eval bundle artifacts (default: <run_log_dir>/eval_bundle).",
    )
    p.add_argument(
        "--eval_every_gens",
        type=int,
        default=ESConfig.eval_every_gens,
        help="Run eval bundle every N generations (0 = only end-of-run when enabled).",
    )
    p.add_argument(
        "--eval_max_eval_batches",
        type=int,
        default=ESConfig.eval_max_eval_batches,
        help="Max batches per split for eval bundle metric computation.",
    )
    p.add_argument(
        "--eval_num_plots",
        type=int,
        default=ESConfig.eval_num_plots,
        help="Optional number of per-class plots to emit in eval bundle.",
    )
    p.add_argument(
        "--eval_materialize_train",
        type=int,
        choices=[0, 1],
        default=ESConfig.eval_materialize_train,
        help="Optional eval-bundle override for train materialization (unset=inherit training loader setting).",
    )
    p.add_argument(
        "--eval_materialize_test",
        type=int,
        choices=[0, 1],
        default=ESConfig.eval_materialize_test,
        help="Optional eval-bundle override for test materialization (unset=inherit training loader setting).",
    )
    p.add_argument(
        "--eval_baseline_dir",
        type=str,
        default=ESConfig.eval_baseline_dir,
        help="Optional canonical baseline directory; when set, eval bundle enforces ids_hash parity.",
    )
    p.add_argument(
        "--strict_ckpt_load",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.strict_ckpt_load),
        help="Require exact checkpoint/model theta-size match when loading checkpoints.",
    )
    p.add_argument(
        "--select_best_by",
        type=str,
        choices=[
            "fitness",
            "eval_test_k1",
            "eval_test_worstclass",
            "eval_test_global",
            "eval_test_param_rmse_mean",
            "eval_test_phi_mae_rad",
            "eval_test_param_rmse_k1",
            "eval_test_param_score_mean",
            "eval_test_param_score_k1",
        ],
        default=ESConfig.select_best_by,
        help="Optional eval-bundle selector for writing es_cvnn_best_by_eval.pt.",
    )
    p.add_argument("--val_interval", type=int, default=ESConfig.val_interval)
    p.add_argument("--ckpt_path", type=str, default=ESConfig.ckpt_path)
    p.add_argument("--resume", action="store_true", default=ESConfig.resume)
    p.add_argument("--resume_ckpt", type=str, default=ESConfig.resume_ckpt)
    p.add_argument("--train_batch_size", type=int, default=ESConfig.train_batch_size)
    p.add_argument(
        "--sgd_epochs",
        type=int,
        default=ESConfig.sgd_epochs,
        help="Number of epochs for SGD/AdamW train_mode.",
    )
    p.add_argument(
        "--sgd_lr",
        type=float,
        default=ESConfig.sgd_lr,
        help="AdamW learning rate for SGD train_mode.",
    )
    p.add_argument(
        "--sgd_weight_decay",
        type=float,
        default=ESConfig.sgd_weight_decay,
        help="AdamW weight decay for SGD train_mode.",
    )
    p.add_argument(
        "--sgd_grad_clip",
        type=float,
        default=ESConfig.sgd_grad_clip,
        help="Gradient clipping max norm for SGD train_mode (<=0 disables).",
    )
    p.add_argument(
        "--sgd_warmup_steps",
        type=int,
        default=ESConfig.sgd_warmup_steps,
        help="Warmup steps before cosine LR decay in SGD train_mode.",
    )
    p.add_argument(
        "--sgd_amp",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.sgd_amp),
        help="Enable autocast AMP for SGD train_mode when supported.",
    )
    p.add_argument(
        "--sgd_max_train_batches",
        type=int,
        default=ESConfig.sgd_max_train_batches,
        help="Optional per-epoch cap on train batches for quick smoke runs (0 = full).",
    )
    p.add_argument(
        "--sgd_max_val_batches",
        type=int,
        default=ESConfig.sgd_max_val_batches,
        help="Optional cap on validation batches (0 = full).",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=ESConfig.num_workers,
        help=(
            "DataLoader worker processes. Dataset outputs stay on CPU; trainer "
            "moves batches to device. CUDA runs enable pin_memory when workers>0."
        ),
    )
    p.add_argument("--device", type=str, default=ESConfig.device)
    p.add_argument(
        "--require_device",
        type=str,
        choices=["cpu", "cuda"],
        default=ESConfig.require_device,
        help="Fail-loud device requirement (no fallback when unmet).",
    )
    p.add_argument("--noise_device", type=str, default=None)
    p.add_argument("--materialize", action="store_true", default=ESConfig.materialize)
    p.add_argument(
        "--materialize_train",
        type=int,
        choices=[0, 1],
        default=None,
        help="Materialize train split to requested size via augmentation replacement.",
    )
    p.add_argument(
        "--materialize_test",
        type=int,
        choices=[0, 1],
        default=None,
        help="Materialize test split (capped at base count unless oversample support is added).",
    )
    p.add_argument(
        "--materialize_chunk",
        type=int,
        default=ESConfig.materialize_chunk,
        help="Chunk size used by materialization cache builder.",
    )
    p.add_argument(
        "--rebuild_caches", action="store_true", default=ESConfig.rebuild_caches
    )
    p.add_argument(
        "--outtype", type=str, default="complex", choices=["complex", "polar", "time"]
    )
    p.add_argument("--tb_interval", type=int, default=ESConfig.tb_interval)
    p.add_argument("--tb_hist_dims", type=int, default=ESConfig.tb_hist_dims)
    p.add_argument("--tb_scatter_dims", type=int, default=ESConfig.tb_scatter_dims)
    p.add_argument("--tb_embed", action="store_true", default=ESConfig.tb_embed)
    p.add_argument("--tb_embed_interval", type=int, default=ESConfig.tb_embed_interval)
    p.add_argument("--compile", action="store_true", default=ESConfig.use_compile)
    p.add_argument("--compile_mode", type=str, default=ESConfig.compile_mode)
    p.add_argument(
        "--vectorized_eval", action="store_true", default=ESConfig.vectorized_eval
    )
    p.add_argument(
        "--vectorized_eval_chunk", type=int, default=ESConfig.vectorized_eval_chunk
    )
    p.add_argument(
        "--vectorized_eval_autocast",
        type=str,
        default=ESConfig.vectorized_eval_autocast,
    )
    p.add_argument(
        "--complex_tensor_inputs",
        action="store_true",
        default=ESConfig.complex_tensor_inputs,
    )
    p.add_argument(
        "--model_name",
        type=str,
        choices=[
            *PHASE_MODELS,
            "msres",
            "msres_small",
            "param_unet",
            "param_encoder",
            "param_encoder_lora",
            "param_transformer",
        ],
        default=ESConfig.model_name,
    )
    p.add_argument("--transformer_d_model", type=int, default=ESConfig.transformer_d_model)
    p.add_argument("--transformer_heads", type=int, default=ESConfig.transformer_heads)
    p.add_argument("--transformer_layers", type=int, default=ESConfig.transformer_layers)
    p.add_argument("--transformer_ff_mult", type=float, default=ESConfig.transformer_ff_mult)
    p.add_argument("--transformer_dropout", type=float, default=ESConfig.transformer_dropout)
    p.add_argument(
        "--transformer_use_tf_mode",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.transformer_use_tf_mode),
        help="Optional time-frequency tokenization mode for transformer model.",
    )
    p.add_argument("--transformer_tf_n_fft", type=int, default=ESConfig.transformer_tf_n_fft)
    p.add_argument("--transformer_tf_hop_length", type=int, default=ESConfig.transformer_tf_hop_length)
    p.add_argument("--transformer_tf_win_length", type=int, default=ESConfig.transformer_tf_win_length)
    p.add_argument("--transformer_max_rel_freq", type=int, default=ESConfig.transformer_max_rel_freq)
    p.add_argument("--transformer_max_rel_time", type=int, default=ESConfig.transformer_max_rel_time)
    p.add_argument(
        "--transformer_use_rel_pos_bias",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.transformer_use_rel_pos_bias),
        help="Enable learnable relative positional bias in transformer attention.",
    )
    p.add_argument(
        "--transformer_rel_pos_scheme",
        type=str,
        choices=["index", "log_freq"],
        default=ESConfig.transformer_rel_pos_scheme,
        help="Relative positional bias scheme for transformer FD attention.",
    )
    p.add_argument(
        "--transformer_log_freq_buckets",
        type=int,
        default=ESConfig.transformer_log_freq_buckets,
        help="Number of signed log-frequency buckets when transformer_rel_pos_scheme=log_freq.",
    )
    p.add_argument(
        "--transformer_log_freq_max_ratio",
        type=float,
        default=ESConfig.transformer_log_freq_max_ratio,
        help="Max frequency ratio spanned by log-frequency relative buckets before clipping.",
    )
    p.add_argument(
        "--use_freq_features",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.use_freq_features),
        help="Augment FD transformer tokens with frequency-coordinate features.",
    )
    p.add_argument(
        "--freq_features",
        type=str,
        default=ESConfig.freq_features,
        help="Comma-separated frequency features: log_f,f_norm,f_m53.",
    )
    p.add_argument(
        "--freq_feature_norm",
        type=str,
        choices=["band_mean", "minmax", "none"],
        default=ESConfig.freq_feature_norm,
        help="Normalization mode for frequency-coordinate features.",
    )
    p.add_argument(
        "--transformer_attn_score_mode",
        type=str,
        choices=["standard", "complex"],
        default=ESConfig.transformer_attn_score_mode,
        help="Transformer attention score mode: standard or complex-aware.",
    )
    p.add_argument(
        "--transformer_complex_score_alpha",
        type=float,
        default=ESConfig.transformer_complex_score_alpha,
        help="Weight on imaginary cross-term magnitude in complex-aware score mode.",
    )
    p.add_argument("--detector_num_embeddings", type=int, default=ESConfig.detector_num_embeddings)
    p.add_argument("--detector_psd_stats_dim", type=int, default=ESConfig.detector_psd_stats_dim)
    p.add_argument(
        "--detector_conditioning",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.detector_conditioning),
        help="Enable detector metadata conditioning input path.",
    )
    p.add_argument(
        "--detector_fusion",
        type=str,
        choices=["none", "concat", "latent_xattn"],
        default=ESConfig.detector_fusion,
        help="Explicit detector-stream fusion mode in transformer path.",
    )
    p.add_argument(
        "--num_latents",
        type=int,
        default=ESConfig.num_latents,
        help="Number of latent fusion tokens when detector_fusion=latent_xattn.",
    )
    p.add_argument(
        "--train_noise_aug",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.train_noise_aug),
        help="Enable train-time additive noise augmentation in FD.",
    )
    p.add_argument(
        "--train_aug_phase",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.train_aug_phase),
        help="Enable train-time global phase rotation augmentation in FD.",
    )
    p.add_argument(
        "--train_aug_time",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.train_aug_time),
        help="Enable train-time time-shift phase-ramp augmentation in FD.",
    )
    p.add_argument(
        "--align_mode",
        type=str,
        choices=["none", "gt", "pred"],
        default=ESConfig.align_mode,
        help="Optional FD coalescence-time alignment mode for transformer PE.",
    )
    p.add_argument(
        "--align_ref_t0",
        type=float,
        default=ESConfig.align_ref_t0,
        help="Reference coalescence time (seconds) used by FD alignment.",
    )
    p.add_argument(
        "--align_warmup_steps",
        type=int,
        default=ESConfig.align_warmup_steps,
        help="Disable pred alignment until this many SGD steps have elapsed.",
    )
    p.add_argument(
        "--align_pred_every_n_steps",
        type=int,
        default=ESConfig.align_pred_every_n_steps,
        help="In pred alignment mode, run aligned second pass every N SGD steps.",
    )
    p.add_argument(
        "--phase_align_mode",
        type=str,
        choices=["none", "gt", "pred", "zero_mean"],
        default=ESConfig.phase_align_mode,
        help="Optional FD global-phase alignment mode for transformer PE.",
    )
    p.add_argument(
        "--phase_align_ref_phi",
        type=float,
        default=ESConfig.phase_align_ref_phi,
        help="Reference global phase (radians) used by FD phase alignment.",
    )
    p.add_argument(
        "--phase_align_warmup_steps",
        type=int,
        default=ESConfig.phase_align_warmup_steps,
        help="Disable pred phase alignment until this many SGD steps have elapsed.",
    )
    p.add_argument(
        "--phase_align_pred_every_n_steps",
        type=int,
        default=ESConfig.phase_align_pred_every_n_steps,
        help="In pred phase alignment mode, run aligned second pass every N SGD steps.",
    )
    p.add_argument(
        "--phase_align_band_fmin",
        type=float,
        default=ESConfig.phase_align_band_fmin,
        help="Optional lower band edge (Hz) for zero_mean phase estimator.",
    )
    p.add_argument(
        "--phase_align_band_fmax",
        type=float,
        default=ESConfig.phase_align_band_fmax,
        help="Optional upper band edge (Hz) for zero_mean phase estimator.",
    )
    p.add_argument(
        "--target_kind",
        type=str,
        choices=["full", "param5"],
        default=ESConfig.target_kind,
    )
    p.add_argument(
        "--objective",
        type=str,
        choices=["subtract", "param", "hybrid"],
        default=ESConfig.objective,
        help="Training objective mode for param5: subtract (current), param (point estimate), hybrid (param + residual auxiliary).",
    )
    p.add_argument(
        "--phi_head",
        type=str,
        choices=["angle", "sincos"],
        default=ESConfig.phi_head,
        help="Param5 phase head representation: scalar angle or sin/cos phasor.",
    )
    p.add_argument(
        "--two_component",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.two_component),
        help="Enable an extra param5 component.",
    )
    p.add_argument(
        "--comp2_mode",
        type=str,
        choices=["lognormal", "bump"],
        default=ESConfig.comp2_mode,
        help="Component2 template mode: lognormal (legacy) or bump (koi-oriented Gaussian bump).",
    )
    p.add_argument(
        "--comp2_gating",
        type=str,
        choices=["none", "oracle"],
        default=ESConfig.comp2_gating,
        help="How component2 is applied: none=deployable always-on comp2; oracle=analysis-only uses ground-truth class labels (k==1 mask).",
    )
    p.add_argument(
        "--lambda_comp2",
        type=float,
        default=ESConfig.lambda_comp2,
        help="Regularization weight for component2 template energy.",
    )
    p.add_argument(
        "--lambda_comp2_softcap",
        type=float,
        default=ESConfig.lambda_comp2_softcap,
        help="Optional softcap penalty weight on component2 amplitude fraction above --comp2_log_amp_softcap/amp_max.",
    )
    p.add_argument(
        "--comp2_log_amp_softcap",
        type=float,
        default=ESConfig.comp2_log_amp_softcap,
        help="Legacy name: linear amplitude threshold used by --lambda_comp2_softcap (converted to fraction via amp_max).",
    )
    p.add_argument(
        "--basis_mode",
        type=str,
        choices=["off", "learned"],
        default=ESConfig.basis_mode,
        help="Optional additive learned residual basis in frequency domain.",
    )
    p.add_argument(
        "--basis_size",
        type=int,
        default=ESConfig.basis_size,
        help="Number of learned residual basis vectors when --basis_mode learned.",
    )
    p.add_argument(
        "--lambda_basis_l1",
        type=float,
        default=ESConfig.lambda_basis_l1,
        help="L1 regularization weight on per-example basis coefficients.",
    )
    p.add_argument(
        "--lambda_basis_energy",
        type=float,
        default=ESConfig.lambda_basis_energy,
        help="Weighted-energy regularization weight on basis contribution.",
    )
    p.add_argument(
        "--basis_init",
        type=str,
        choices=["zero", "small_random"],
        default=ESConfig.basis_init,
        help="Initialization for learned basis vectors.",
    )
    p.add_argument(
        "--basis_norm",
        type=str,
        choices=["none", "unit_energy"],
        default=ESConfig.basis_norm,
        help="Normalization applied to learned basis vectors in residual synthesis.",
    )
    p.add_argument(
        "--use_physics_residual",
        action="store_true",
        default=ESConfig.use_physics_residual,
    )
    p.add_argument("--lambda_param", type=float, default=ESConfig.lambda_param)
    p.add_argument("--lambda_resid", type=float, default=ESConfig.lambda_resid)
    p.add_argument(
        "--lambda_overlap",
        type=float,
        default=ESConfig.lambda_overlap,
        help="Optional whitened spectral overlap loss weight (physics path).",
    )
    p.add_argument(
        "--lambda_nuisance_phase",
        type=float,
        default=ESConfig.lambda_nuisance_phase,
        help="Optional phase-mismatch nuisance loss weight.",
    )
    p.add_argument(
        "--lambda_nuisance_t0",
        type=float,
        default=ESConfig.lambda_nuisance_t0,
        help="Optional coalescence-time mismatch nuisance loss weight.",
    )
    p.add_argument(
        "--param_loss_type",
        type=str,
        choices=["mse", "huber", "l1"],
        default=ESConfig.param_loss_type,
        help="Primary parameter regression loss type.",
    )
    p.add_argument(
        "--predict_uncertainty",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.predict_uncertainty),
        help="Enable per-parameter uncertainty outputs and NLL objective in param mode.",
    )
    p.add_argument(
        "--nll_distribution",
        type=str,
        choices=["gaussian", "student_t"],
        default=ESConfig.nll_distribution,
        help="NLL distribution when --predict_uncertainty=1.",
    )
    p.add_argument(
        "--uncertainty_student_t_dof",
        type=float,
        default=ESConfig.uncertainty_student_t_dof,
        help="Fixed Student-t degrees-of-freedom for uncertainty NLL.",
    )
    p.add_argument(
        "--uncertainty_log_std_min",
        type=float,
        default=ESConfig.uncertainty_log_std_min,
        help="Lower clamp for predicted log_std.",
    )
    p.add_argument(
        "--uncertainty_log_std_max",
        type=float,
        default=ESConfig.uncertainty_log_std_max,
        help="Upper clamp for predicted log_std.",
    )
    p.add_argument(
        "--uncertainty_include_phase",
        type=int,
        choices=[0, 1],
        default=int(ESConfig.uncertainty_include_phase),
        help="Include phase channel(s) in uncertainty NLL/coverage metrics.",
    )
    p.add_argument("--param_w_log_amp", type=float, default=ESConfig.param_w_log_amp)
    p.add_argument("--param_w_log_f0", type=float, default=ESConfig.param_w_log_f0)
    p.add_argument(
        "--param_w_log_gamma", type=float, default=ESConfig.param_w_log_gamma
    )
    p.add_argument("--param_w_t0_ms", type=float, default=ESConfig.param_w_t0_ms)
    p.add_argument("--param_w_phi", type=float, default=ESConfig.param_w_phi)
    p.add_argument(
        "--lambda_resid_warmup", type=int, default=ESConfig.lambda_resid_warmup
    )
    p.add_argument(
        "--residual_weighting",
        type=str,
        choices=["none", "invasd", "psd"],
        default=ESConfig.residual_weighting,
        help="Optional weighting for physics residual energy term.",
    )
    p.add_argument(
        "--activation",
        type=str,
        choices=["modrelu", "clipped_modrelu", "phase_gate"],
        default=ESConfig.activation,
    )
    p.add_argument("--activation_bias", type=float, default=ESConfig.activation_bias)
    p.add_argument("--activation_slope", type=float, default=ESConfig.activation_slope)
    p.add_argument("--edge_clamp", action="store_true", default=ESConfig.edge_clamp)
    p.add_argument(
        "--use_mag_quant", action="store_true", default=ESConfig.use_mag_quant
    )
    p.add_argument("--mag_levels", type=int, default=ESConfig.mag_levels)
    p.add_argument("--mag_quant_warmup", type=int, default=ESConfig.mag_quant_warmup)
    p.add_argument(
        "--use_fast_lora_conv",
        action="store_true",
        default=ESConfig.use_fast_lora_conv,
        help="Enable fast LoRA conv path for LoRA models",
    )
    p.add_argument("--seed", type=int, default=ESConfig.seed, help="Global seed for determinism")
    p.add_argument(
        "--preset",
        type=str,
        choices=[
            "none",
            "subtraction_prod",
            "param_prod",
            "transformer_param_prod",
            "transformer_param_pe_sgd",
        ],
        default=ESConfig.preset,
        help=(
            "Optional preset. subtraction_prod applies deployable subtraction flags; "
            "param_prod applies parameter-prediction flags "
            "unless those flags are explicitly passed. "
            "transformer_param_prod switches model_name to param_transformer with "
            "parameter-objective eval settings. "
            "transformer_param_pe_sgd selects AdamW PE training defaults for transformer."
        ),
    )
    p.add_argument(
        "--fitness_shaping",
        type=str,
        choices=["raw", "zscore", "antithetic_sign"],
        default=ESConfig.fitness_shaping,
        help="Fitness weighting scheme: raw (paper Eq.74), zscore (mean/std), or antithetic_sign.",
    )
    return p


def _provided_cli_flags(argv: list[str]) -> set[str]:
    out: set[str] = set()
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok.startswith("--"):
            out.add(tok.split("=", 1)[0])
        i += 1
    return out


def _apply_subtraction_prod_preset(args: argparse.Namespace, provided: set[str]) -> list[str]:
    if str(getattr(args, "preset", "none")) != "subtraction_prod":
        return []
    mapping = (
        ("--phi_head", "phi_head", "angle"),
        ("--two_component", "two_component", 0),
        ("--materialize_train", "materialize_train", 1),
        ("--materialize_test", "materialize_test", 0),
        ("--use_physics_residual", "use_physics_residual", True),
        ("--residual_weighting", "residual_weighting", "psd"),
        ("--lambda_resid", "lambda_resid", 0.03),
    )
    applied: list[str] = []
    for flag, attr, val in mapping:
        if flag in provided:
            continue
        setattr(args, attr, val)
        applied.append(attr)
    setattr(args, "_preset_applied_fields", applied)
    return applied


def _apply_param_prod_preset(args: argparse.Namespace, provided: set[str]) -> list[str]:
    if str(getattr(args, "preset", "none")) != "param_prod":
        return []
    mapping = (
        ("--objective", "objective", "param"),
        ("--eval_bundle", "eval_bundle", 1),
        ("--fixed_eval_batches", "fixed_eval_batches", 1),
        ("--fixed_eval_batches_n", "fixed_eval_batches_n", 16),
        ("--select_best_by", "select_best_by", "eval_test_param_rmse_mean"),
        ("--materialize_train", "materialize_train", 1),
        ("--materialize_test", "materialize_test", 0),
    )
    applied: list[str] = []
    for flag, attr, val in mapping:
        if flag in provided:
            continue
        setattr(args, attr, val)
        applied.append(attr)
    existing = list(getattr(args, "_preset_applied_fields", []))
    setattr(args, "_preset_applied_fields", existing + applied)
    return applied


def _apply_transformer_param_prod_preset(
    args: argparse.Namespace, provided: set[str]
) -> list[str]:
    if str(getattr(args, "preset", "none")) != "transformer_param_prod":
        return []
    mapping = (
        ("--model_name", "model_name", "param_transformer"),
        ("--target_kind", "target_kind", "param5"),
        ("--objective", "objective", "param"),
        ("--detector_conditioning", "detector_conditioning", 1),
        ("--eval_bundle", "eval_bundle", 1),
        ("--fixed_eval_batches", "fixed_eval_batches", 1),
        ("--fixed_eval_batches_n", "fixed_eval_batches_n", 16),
        ("--select_best_by", "select_best_by", "eval_test_param_rmse_mean"),
        ("--materialize_train", "materialize_train", 1),
        ("--materialize_test", "materialize_test", 0),
    )
    applied: list[str] = []
    for flag, attr, val in mapping:
        if flag in provided:
            continue
        setattr(args, attr, val)
        applied.append(attr)
    existing = list(getattr(args, "_preset_applied_fields", []))
    setattr(args, "_preset_applied_fields", existing + applied)
    return applied


def _apply_transformer_param_pe_sgd_preset(
    args: argparse.Namespace, provided: set[str]
) -> list[str]:
    if str(getattr(args, "preset", "none")) != "transformer_param_pe_sgd":
        return []
    mapping = (
        ("--train_mode", "train_mode", "sgd"),
        ("--model_name", "model_name", "param_transformer"),
        ("--target_kind", "target_kind", "param5"),
        ("--objective", "objective", "param"),
        ("--phi_head", "phi_head", "sincos"),
        ("--detector_conditioning", "detector_conditioning", 1),
        ("--detector_fusion", "detector_fusion", "none"),
        ("--num_latents", "num_latents", 8),
        ("--transformer_use_rel_pos_bias", "transformer_use_rel_pos_bias", 1),
        ("--transformer_rel_pos_scheme", "transformer_rel_pos_scheme", "index"),
        ("--transformer_log_freq_buckets", "transformer_log_freq_buckets", 48),
        ("--transformer_log_freq_max_ratio", "transformer_log_freq_max_ratio", 8.0),
        ("--use_freq_features", "use_freq_features", 0),
        ("--freq_features", "freq_features", "log_f,f_norm,f_m53"),
        ("--freq_feature_norm", "freq_feature_norm", "band_mean"),
        ("--param_loss_type", "param_loss_type", "huber"),
        ("--lambda_overlap", "lambda_overlap", 0.0),
        ("--lambda_nuisance_phase", "lambda_nuisance_phase", 0.0),
        ("--lambda_nuisance_t0", "lambda_nuisance_t0", 0.1),
        ("--use_physics_residual", "use_physics_residual", False),
        ("--align_mode", "align_mode", "none"),
        ("--align_ref_t0", "align_ref_t0", 0.0),
        ("--align_warmup_steps", "align_warmup_steps", 0),
        ("--align_pred_every_n_steps", "align_pred_every_n_steps", 1),
        ("--phase_align_mode", "phase_align_mode", "none"),
        ("--phase_align_ref_phi", "phase_align_ref_phi", 0.0),
        ("--phase_align_warmup_steps", "phase_align_warmup_steps", 0),
        ("--phase_align_pred_every_n_steps", "phase_align_pred_every_n_steps", 1),
        ("--phase_align_band_fmin", "phase_align_band_fmin", None),
        ("--phase_align_band_fmax", "phase_align_band_fmax", None),
        ("--materialize_train", "materialize_train", 1),
        ("--materialize_test", "materialize_test", 0),
        ("--predict_uncertainty", "predict_uncertainty", 1),
        ("--nll_distribution", "nll_distribution", "student_t"),
        ("--uncertainty_student_t_dof", "uncertainty_student_t_dof", 4.0),
        ("--uncertainty_log_std_min", "uncertainty_log_std_min", -7.0),
        ("--uncertainty_log_std_max", "uncertainty_log_std_max", 2.0),
        ("--uncertainty_include_phase", "uncertainty_include_phase", 0),
        ("--sgd_lr", "sgd_lr", 0.001),
        ("--sgd_weight_decay", "sgd_weight_decay", 0.01),
        ("--sgd_grad_clip", "sgd_grad_clip", 1.0),
        ("--sgd_warmup_steps", "sgd_warmup_steps", 100),
    )
    applied: list[str] = []
    for flag, attr, val in mapping:
        if flag in provided:
            continue
        setattr(args, attr, val)
        applied.append(attr)
    existing = list(getattr(args, "_preset_applied_fields", []))
    setattr(args, "_preset_applied_fields", existing + applied)
    return applied


def parse_args(argv: list[str] | None = None) -> ESConfig:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(argv)
    provided = _provided_cli_flags(raw)
    _apply_subtraction_prod_preset(args, provided)
    _apply_param_prod_preset(args, provided)
    _apply_transformer_param_prod_preset(args, provided)
    _apply_transformer_param_pe_sgd_preset(args, provided)
    if str(args.log_backend) == "tensorboard" and "--log_dir" not in provided:
        args.log_dir = str(PROJECT_ROOT / "runs" / "tb")
    m_train = bool(args.materialize) if args.materialize_train is None else bool(args.materialize_train)
    m_test = bool(args.materialize) if args.materialize_test is None else bool(args.materialize_test)
    return ESConfig(
        train_mode=str(args.train_mode),
        population_size=args.population_size,
        noise_scale=args.noise_scale,
        sigma_decay=args.sigma_decay,
        sigma_min=args.sigma_min,
        learning_rate=args.learning_rate,
        use_adam=args.use_adam,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_eps=args.adam_eps,
        rank=args.rank,
        generations=args.generations,
        eval_batches_per_member=args.eval_batches_per_member,
        eval_batches_per_member_val=args.eval_batches_per_member_val,
        fixed_eval_batches=bool(args.fixed_eval_batches),
        fixed_eval_batches_n=(
            None
            if args.fixed_eval_batches_n is None
            else int(args.fixed_eval_batches_n)
        ),
        log_interval=args.log_interval,
        print_best_only=bool(args.print_best_only),
        progress_updates=args.progress_updates,
        val_interval=args.val_interval,
        ckpt_path=args.ckpt_path,
        log_dir=args.log_dir,
        enable_tensorboard=(str(args.log_backend) == "tensorboard"),
        log_backend=args.log_backend,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_tags=args.wandb_tags,
        wandb_mode=args.wandb_mode,
        wandb_artifacts=bool(args.wandb_artifacts),
        run_name=args.run_name,
        log_interval_steps=args.log_interval_steps,
        log_examples=args.log_examples,
        eval_bundle=bool(args.eval_bundle),
        eval_bundle_outdir=args.eval_bundle_outdir,
        eval_every_gens=args.eval_every_gens,
        eval_max_eval_batches=args.eval_max_eval_batches,
        eval_num_plots=args.eval_num_plots,
        eval_materialize_train=(
            None
            if args.eval_materialize_train is None
            else bool(args.eval_materialize_train)
        ),
        eval_materialize_test=(
            None
            if args.eval_materialize_test is None
            else bool(args.eval_materialize_test)
        ),
        eval_baseline_dir=args.eval_baseline_dir,
        strict_ckpt_load=bool(args.strict_ckpt_load),
        select_best_by=str(args.select_best_by),
        tb_interval=args.tb_interval,
        tb_hist_dims=args.tb_hist_dims,
        tb_scatter_dims=args.tb_scatter_dims,
        tb_embed=args.tb_embed,
        tb_embed_interval=args.tb_embed_interval,
        train_batch_size=args.train_batch_size,
        sgd_epochs=int(args.sgd_epochs),
        sgd_lr=float(args.sgd_lr),
        sgd_weight_decay=float(args.sgd_weight_decay),
        sgd_grad_clip=float(args.sgd_grad_clip),
        sgd_warmup_steps=int(args.sgd_warmup_steps),
        sgd_amp=bool(args.sgd_amp),
        sgd_max_train_batches=int(args.sgd_max_train_batches),
        sgd_max_val_batches=int(args.sgd_max_val_batches),
        num_workers=args.num_workers,
        device=args.device,
        require_device=args.require_device,
        noise_device=args.noise_device,
        materialize=args.materialize,
        materialize_train=m_train,
        materialize_test=m_test,
        materialize_chunk=args.materialize_chunk,
        use_compile=args.compile,
        compile_mode=args.compile_mode,
        vectorized_eval=args.vectorized_eval,
        vectorized_eval_chunk=args.vectorized_eval_chunk,
        vectorized_eval_autocast=args.vectorized_eval_autocast,
        complex_tensor_inputs=args.complex_tensor_inputs,
        model_name=args.model_name,
        transformer_d_model=args.transformer_d_model,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_ff_mult=args.transformer_ff_mult,
        transformer_dropout=args.transformer_dropout,
        transformer_use_tf_mode=bool(args.transformer_use_tf_mode),
        transformer_tf_n_fft=args.transformer_tf_n_fft,
        transformer_tf_hop_length=args.transformer_tf_hop_length,
        transformer_tf_win_length=args.transformer_tf_win_length,
        transformer_max_rel_freq=args.transformer_max_rel_freq,
        transformer_max_rel_time=args.transformer_max_rel_time,
        transformer_use_rel_pos_bias=bool(args.transformer_use_rel_pos_bias),
        transformer_rel_pos_scheme=str(args.transformer_rel_pos_scheme),
        transformer_log_freq_buckets=int(args.transformer_log_freq_buckets),
        transformer_log_freq_max_ratio=float(args.transformer_log_freq_max_ratio),
        use_freq_features=bool(args.use_freq_features),
        freq_features=str(args.freq_features),
        freq_feature_norm=str(args.freq_feature_norm),
        transformer_attn_score_mode=args.transformer_attn_score_mode,
        transformer_complex_score_alpha=args.transformer_complex_score_alpha,
        detector_num_embeddings=args.detector_num_embeddings,
        detector_psd_stats_dim=args.detector_psd_stats_dim,
        detector_conditioning=bool(args.detector_conditioning),
        detector_fusion=str(args.detector_fusion),
        num_latents=int(args.num_latents),
        train_noise_aug=bool(args.train_noise_aug),
        train_aug_phase=bool(args.train_aug_phase),
        train_aug_time=bool(args.train_aug_time),
        align_mode=str(args.align_mode),
        align_ref_t0=float(args.align_ref_t0),
        align_warmup_steps=int(args.align_warmup_steps),
        align_pred_every_n_steps=int(args.align_pred_every_n_steps),
        phase_align_mode=str(args.phase_align_mode),
        phase_align_ref_phi=float(args.phase_align_ref_phi),
        phase_align_warmup_steps=int(args.phase_align_warmup_steps),
        phase_align_pred_every_n_steps=int(args.phase_align_pred_every_n_steps),
        phase_align_band_fmin=(
            None
            if args.phase_align_band_fmin is None
            else float(args.phase_align_band_fmin)
        ),
        phase_align_band_fmax=(
            None
            if args.phase_align_band_fmax is None
            else float(args.phase_align_band_fmax)
        ),
        target_kind=args.target_kind,
        objective=args.objective,
        phi_head=args.phi_head,
        two_component=bool(args.two_component),
        comp2_mode=args.comp2_mode,
        comp2_gating=args.comp2_gating,
        lambda_comp2=args.lambda_comp2,
        lambda_comp2_softcap=args.lambda_comp2_softcap,
        comp2_log_amp_softcap=args.comp2_log_amp_softcap,
        basis_mode=args.basis_mode,
        basis_size=args.basis_size,
        lambda_basis_l1=args.lambda_basis_l1,
        lambda_basis_energy=args.lambda_basis_energy,
        basis_init=args.basis_init,
        basis_norm=args.basis_norm,
        use_physics_residual=args.use_physics_residual,
        lambda_param=args.lambda_param,
        lambda_resid=args.lambda_resid,
        lambda_overlap=args.lambda_overlap,
        lambda_nuisance_phase=args.lambda_nuisance_phase,
        lambda_nuisance_t0=args.lambda_nuisance_t0,
        param_loss_type=str(args.param_loss_type),
        predict_uncertainty=bool(args.predict_uncertainty),
        nll_distribution=str(args.nll_distribution),
        uncertainty_student_t_dof=float(args.uncertainty_student_t_dof),
        uncertainty_log_std_min=float(args.uncertainty_log_std_min),
        uncertainty_log_std_max=float(args.uncertainty_log_std_max),
        uncertainty_include_phase=bool(args.uncertainty_include_phase),
        param_w_log_amp=args.param_w_log_amp,
        param_w_log_f0=args.param_w_log_f0,
        param_w_log_gamma=args.param_w_log_gamma,
        param_w_t0_ms=args.param_w_t0_ms,
        param_w_phi=args.param_w_phi,
        lambda_resid_warmup=args.lambda_resid_warmup,
        residual_weighting=args.residual_weighting,
        activation=args.activation,
        activation_bias=args.activation_bias,
        activation_slope=args.activation_slope,
        outtype=args.outtype,
        edge_clamp=args.edge_clamp,
        use_mag_quant=args.use_mag_quant,
        mag_levels=args.mag_levels,
        mag_quant_warmup=args.mag_quant_warmup,
        resume=args.resume,
        resume_ckpt=args.resume_ckpt,
        fitness_shaping=args.fitness_shaping,
        profile=args.profile,
        profile_steps=args.profile_steps,
        profile_dir=args.profile_dir,
        memory_snapshot_interval=args.memory_snapshot_interval,
        nvtx=args.nvtx,
        auto_sigma_patience=args.auto_sigma_patience,
        auto_sigma_factor=args.auto_sigma_factor,
        auto_lr_factor=args.auto_lr_factor,
        auto_var_thresh=args.auto_var_thresh,
        max_step_ratio=args.max_step_ratio,
        rebuild_caches=args.rebuild_caches,
        use_fast_lora_conv=args.use_fast_lora_conv,
        seed=args.seed,
        preset=args.preset,
    )


__all__ = ["ESConfig", "parse_args", "build_arg_parser", "PROJECT_ROOT"]
