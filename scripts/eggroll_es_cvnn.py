"""
Evolution-Strategies (ES) trainer for antiglitch CVNNs (refactored).
"""

from __future__ import annotations

import sys
import logging
import time
import json
from pathlib import Path
from typing import Any
import torch

# ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.es.config import parse_args, ESConfig
from antiglitch.cvnn.loggers import init_logger
from antiglitch.cvnn.es.trainer import EggrollESTrainer
from antiglitch.cvnn.es.sgd_trainer import AdamWSGDTrainer
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.inference import build_model


def _default_run_name(cfg: ESConfig) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    return f"{ts}_{cfg.model_name}_{cfg.target_kind}_s{float(cfg.noise_scale):g}"


def _resolve_device_with_diagnostics(
    requested_device: str,
    require_device: str | None,
) -> tuple[torch.device, dict[str, Any]]:
    requested = str(requested_device)
    requested_l = requested.lower()
    cuda_requested = requested_l.startswith("cuda")
    cuda_available = bool(torch.cuda.is_available())
    reason = "as_requested"
    effective_req = requested
    if cuda_requested and not cuda_available:
        effective_req = "cpu"
        reason = "cuda_unavailable_fallback"

    try:
        effective = torch.device(effective_req)
    except Exception:
        effective = torch.device("cpu")
        reason = "invalid_requested_device_fallback"

    device_count = 0
    device_names: list[str] = []
    try:
        device_count = int(torch.cuda.device_count())
    except Exception:
        device_count = 0
    if device_count > 0:
        for i in range(min(2, device_count)):
            try:
                device_names.append(str(torch.cuda.get_device_name(i)))
            except Exception as exc:
                device_names.append(f"<error:{exc}>")

    diag: dict[str, Any] = {
        "requested_device": requested,
        "effective_device": str(effective),
        "reason": reason,
        "torch_cuda_is_available": cuda_available,
        "torch_version_cuda": str(torch.version.cuda),
        "torch_cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cuda_device_count": int(device_count),
        "cuda_device_names": device_names,
        "sys_executable": sys.executable,
        "torch_version": torch.__version__,
    }
    if cuda_requested and not cuda_available:
        diag["hint"] = "Are you running the CUDA-enabled environment? (e.g., conda run -n pt ...)"

    print(
        f"[device] requested={diag['requested_device']} effective={diag['effective_device']} reason={diag['reason']}"
    )
    if cuda_requested:
        print(
            "[device] torch.cuda.is_available="
            f"{diag['torch_cuda_is_available']} torch.version.cuda={diag['torch_version_cuda']} "
            f"cudnn.enabled={diag['torch_cudnn_enabled']}"
        )
        print(
            f"[device] cuda_device_count={diag['cuda_device_count']} "
            f"cuda_device_names={diag['cuda_device_names']}"
        )
        print(f"[device] sys.executable={diag['sys_executable']}")
        print(f"[device] torch.__version__={diag['torch_version']}")
        if "hint" in diag:
            print(f"[device] hint={diag['hint']}")

    req = str(require_device).lower() if require_device is not None else None
    if req is not None and str(effective.type) != req:
        raise RuntimeError(
            "Required device is unavailable. "
            f"torch.version.cuda={diag['torch_version_cuda']} "
            f"sys.executable={diag['sys_executable']} "
            + json.dumps(diag, sort_keys=True)
        )
    return effective, diag


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    requested_device = str(cfg.device)
    device, _ = _resolve_device_with_diagnostics(
        requested_device=requested_device,
        require_device=getattr(cfg, "require_device", None),
    )
    if str(device) != requested_device:
        logging.warning(
            "Requested device '%s' unavailable; falling back to '%s'",
            requested_device,
            device,
        )
        cfg.device = str(device)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if str(getattr(cfg, "preset", "none")) == "subtraction_prod":
        logging.info("Preset active: subtraction_prod (deployable subtraction flags)")
    elif str(getattr(cfg, "preset", "none")) == "param_prod":
        logging.info("Preset active: param_prod (parameter objective + parity-ready eval settings)")
    elif str(getattr(cfg, "preset", "none")) == "transformer_param_prod":
        logging.info("Preset active: transformer_param_prod (transformer parameter objective settings)")
    if not cfg.run_name:
        cfg.run_name = _default_run_name(cfg)

    model = build_model(cfg, device)

    train_loader, val_loader = make_dataloaders(
        device=device,
        batch_size=cfg.train_batch_size,
        num_workers=cfg.num_workers,
        materialize=cfg.materialize,
        materialize_train=getattr(cfg, "materialize_train", cfg.materialize),
        materialize_test=getattr(cfg, "materialize_test", cfg.materialize),
        materialize_chunk=getattr(cfg, "materialize_chunk", 8192),
        outtype=cfg.outtype,
        target_kind=cfg.target_kind,
        rebuild_caches=cfg.rebuild_caches,
        seed=cfg.seed,
        return_detector_ctx=True,
        train_noise_aug=bool(getattr(cfg, "train_noise_aug", True)),
        train_aug_phase=bool(getattr(cfg, "train_aug_phase", True)),
        train_aug_time=bool(getattr(cfg, "train_aug_time", True)),
        return_k=bool(
            getattr(cfg, "two_component", False)
            and str(getattr(cfg, "comp2_gating", "none")).lower() == "oracle"
        ),
        pin_memory=bool(device.type == "cuda" and cfg.num_workers > 0),
        persistent_workers=False,
    )

    logger = init_logger(
        backend=str(getattr(cfg, "log_backend", "none")),
        log_dir=Path(cfg.log_dir) / str(cfg.run_name),
        run_name=str(cfg.run_name),
        wandb_project=str(getattr(cfg, "wandb_project", "antiglitch")),
        wandb_entity=getattr(cfg, "wandb_entity", None),
        wandb_tags=getattr(cfg, "wandb_tags", None),
        wandb_mode=str(getattr(cfg, "wandb_mode", "online")),
        config=cfg.__dict__,
    )
    if str(getattr(cfg, "train_mode", "es")).lower() == "sgd":
        trainer = AdamWSGDTrainer(
            model,
            train_loader,
            val_loader,
            cfg,
            device=device,
            log_path=Path(cfg.log_dir),
            logger=logger,
        )
    else:
        trainer = EggrollESTrainer(
            model,
            train_loader,
            val_loader,
            cfg,
            Path(cfg.log_dir),
            logger=logger,
        )
    try:
        trainer.train()
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
