from __future__ import annotations

import argparse
import json
import logging
import platform
import shlex
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn.es.config import parse_args
from antiglitch.cvnn.es.loaders import make_dataloaders
from antiglitch.cvnn.es.sgd_trainer import AdamWSGDTrainer
from antiglitch.cvnn.loggers import init_logger
from scripts.eggroll_es_cvnn import (
    _resolve_device_with_diagnostics,
    build_model,
)


def _parse_wrapper_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        description="Glitch parameter trainer (AdamW) using existing ES data/model/loss stack.",
        add_help=False,
    )
    ap.add_argument("--outdir", type=str, default=None)
    known, rest = ap.parse_known_args(argv)
    return known, rest


def _has_cli_flag(argv: list[str], flag: str) -> bool:
    key = str(flag).strip()
    if not key.startswith("--"):
        key = f"--{key}"
    prefix = f"{key}="
    for tok in argv:
        t = str(tok).strip()
        if t == key or t.startswith(prefix):
            return True
    return False


def _apply_wrapper_defaults(rest: list[str]) -> tuple[list[str], bool]:
    """
    Keep this entrypoint ergonomic:
    - no explicit preset -> use transformer PE SGD preset
    - no explicit log backend (and preset auto-applied) -> use tensorboard
    """
    args = list(rest)
    auto_preset = False
    if not _has_cli_flag(args, "--preset"):
        args = ["--preset", "transformer_param_pe_sgd", *args]
        auto_preset = True
    if auto_preset and not _has_cli_flag(args, "--log_backend"):
        args.extend(["--log_backend", "tensorboard"])
    return args, auto_preset


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_to_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _env_payload(argv: list[str], *, requested_device: str, effective_device: str) -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "command_line": "python " + " ".join(shlex.quote(a) for a in argv),
        "requested_device": str(requested_device),
        "effective_device": str(effective_device),
    }


def main(argv: list[str] | None = None) -> int:
    wrapper, rest = _parse_wrapper_args(argv)
    rest, _ = _apply_wrapper_defaults(rest)
    cfg = parse_args(rest)
    cfg.train_mode = "sgd"
    if not cfg.run_name:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        cfg.run_name = f"{ts}_{cfg.model_name}_sgd"

    requested_device = str(cfg.device)
    device, cuda_diag = _resolve_device_with_diagnostics(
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

    if wrapper.outdir:
        outdir = Path(wrapper.outdir).resolve()
    else:
        outdir = (PROJECT_ROOT / "reports" / str(cfg.run_name)).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = outdir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.ckpt_path = str(ckpt_dir / "sgd_best.pt")
    cfg.log_dir = str(outdir / "runs")

    model = build_model(cfg, device)
    return_k = bool(
        getattr(cfg, "two_component", False)
        and str(getattr(cfg, "comp2_gating", "none")).lower() == "oracle"
    )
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
        return_k=return_k,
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
    trainer = AdamWSGDTrainer(
        model,
        train_loader,
        val_loader,
        cfg,
        device=device,
        log_path=outdir,
        logger=logger,
    )
    try:
        summary = trainer.train()
        final_val = trainer.evaluate(
            val_loader, max_batches=int(max(0, cfg.sgd_max_val_batches))
        )
    finally:
        logger.finish()

    resolved = {
        "es_config": asdict(cfg),
        "derived": {
            "outdir": str(outdir),
            "requested_device": requested_device,
            "effective_device": str(device),
            "return_k": bool(return_k),
            "manifest_hash": train_loader.dataset.manifest_hash,
            "selection_split": "validation",
            "real_parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                   for p in model.parameters() if p.requires_grad),
        },
    }
    metrics = {
        "best_epoch": int(summary.best_epoch),
        "best_val_loss": float(summary.best_val_loss),
        "best_val": summary.best_metrics,
        "final_val": final_val,
    }
    env = _env_payload(
        list(sys.argv if argv is None else ["scripts/train_transformer_sgd.py", *argv]),
        requested_device=requested_device,
        effective_device=str(device),
    )
    env["cuda_diagnostics"] = cuda_diag
    _dump_json(outdir / "config_resolved.json", resolved)
    _dump_json(outdir / "metrics.json", metrics)
    _dump_json(outdir / "env.json", env)
    print(f"AdamW run complete. Artifacts written to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
