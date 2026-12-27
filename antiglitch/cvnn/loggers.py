from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


def _as_scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().mean().item())
    if isinstance(value, (np.floating, np.integer)):
        return float(value.item())
    return float(value)


def _split_tags(tags: str | Sequence[str] | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        return [t.strip() for t in tags.split(",") if t.strip()]
    out: list[str] = []
    for t in tags:
        s = str(t).strip()
        if s:
            out.append(s)
    return out


class RunLogger:
    def __init__(
        self,
        *,
        backend: str = "none",
        writer: Any | None = None,
        wandb_run: Any | None = None,
        wandb_module: Any | None = None,
        run_name: str | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.backend = str(backend).lower()
        self._writer = writer
        self._wandb_run = wandb_run
        self._wandb = wandb_module
        self.run_name = run_name
        self.log_dir = str(log_dir) if log_dir is not None else None

    @property
    def enabled(self) -> bool:
        return self.backend != "none"

    def log_scalars(self, values: Mapping[str, Any], step: int, prefix: str | None = None) -> None:
        if not values:
            return
        if self.backend == "tensorboard" and self._writer is not None:
            for key, value in values.items():
                if value is None:
                    continue
                tag = f"{prefix}/{key}" if prefix else str(key)
                self._writer.add_scalar(tag, _as_scalar(value), step)
            return
        if self.backend == "wandb" and self._wandb_run is not None:
            payload: dict[str, float] = {}
            for key, value in values.items():
                if value is None:
                    continue
                tag = f"{prefix}/{key}" if prefix else str(key)
                payload[tag] = _as_scalar(value)
            if payload:
                self._wandb_run.log(payload, step=int(step))

    def log_hist(self, name: str, values: Any, step: int) -> None:
        self.add_histogram(name, values, step)

    def log_figure(self, name: str, fig: Any, step: int) -> None:
        self.add_figure(name, fig, step)

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int | None = None, *_, **__) -> None:
        step = int(global_step or 0)
        self.log_scalars({tag: scalar_value}, step=step)

    def add_histogram(self, tag: str, values: Any, global_step: int | None = None, *_, **__) -> None:
        step = int(global_step or 0)
        if self.backend == "tensorboard" and self._writer is not None:
            self._writer.add_histogram(tag, values, step)
            return
        if self.backend == "wandb" and self._wandb_run is not None and self._wandb is not None:
            arr = np.asarray(torch.as_tensor(values).detach().cpu(), dtype=np.float64).reshape(-1)
            if arr.size == 0:
                return
            self._wandb_run.log({tag: self._wandb.Histogram(arr)}, step=step)

    def add_figure(self, tag: str, figure: Any, global_step: int | None = None, close: bool = False, *_, **__) -> None:
        step = int(global_step or 0)
        if self.backend == "tensorboard" and self._writer is not None:
            self._writer.add_figure(tag, figure, step, close=close)
            return
        if self.backend == "wandb" and self._wandb_run is not None and self._wandb is not None:
            self._wandb_run.log({tag: self._wandb.Image(figure)}, step=step)
            if close:
                try:
                    import matplotlib.pyplot as plt

                    plt.close(figure)
                except Exception:
                    pass

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str,
        artifact_type: str = "dataset",
    ) -> None:
        if self.backend != "wandb" or self._wandb_run is None or self._wandb is None:
            return
        p = Path(path)
        try:
            art = self._wandb.Artifact(str(name), type=str(artifact_type))
            if p.is_dir():
                art.add_dir(str(p))
            elif p.exists():
                art.add_file(str(p))
            else:
                return
            self._wandb_run.log_artifact(art)
        except Exception as err:
            logging.warning("W&B artifact logging failed for '%s': %s", p, err)

    def flush(self) -> None:
        if self.backend == "tensorboard" and self._writer is not None:
            try:
                self._writer.flush()
            except Exception:
                pass

    def finish(self) -> None:
        try:
            self.flush()
        finally:
            if self.backend == "tensorboard" and self._writer is not None:
                try:
                    self._writer.close()
                except Exception:
                    pass
            if self.backend == "wandb" and self._wandb_run is not None:
                try:
                    self._wandb_run.finish()
                except Exception:
                    pass

    def close(self) -> None:
        self.finish()

    def __getattr__(self, name: str) -> Any:
        if self._writer is not None and hasattr(self._writer, name):
            return getattr(self._writer, name)
        raise AttributeError(name)


def init_logger(
    *,
    backend: str = "none",
    log_dir: str | Path | None = None,
    run_name: str | None = None,
    wandb_project: str = "antiglitch",
    wandb_entity: str | None = None,
    wandb_tags: str | Sequence[str] | None = None,
    wandb_mode: str = "online",
    config: Mapping[str, Any] | None = None,
) -> RunLogger:
    mode = str(backend or "none").lower()
    if mode == "none":
        return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)

    if mode == "tensorboard":
        try:
            from torch.utils.tensorboard import SummaryWriter  # lazy import
        except Exception as err:
            logging.warning("TensorBoard backend unavailable (%s); falling back to no-op logger.", err)
            return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)
        writer = SummaryWriter(str(log_dir))
        return RunLogger(
            backend="tensorboard",
            writer=writer,
            run_name=run_name,
            log_dir=log_dir,
        )

    if mode == "wandb":
        wb_mode = str(wandb_mode or "online").lower()
        if wb_mode == "disabled":
            return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)
        try:
            import wandb  # lazy import
        except Exception as err:
            logging.warning("W&B backend unavailable (%s); falling back to no-op logger.", err)
            return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)

        try:
            run = wandb.init(
                project=str(wandb_project or "antiglitch"),
                entity=(str(wandb_entity) if wandb_entity else None),
                name=run_name,
                mode=wb_mode,
                dir=str(log_dir) if log_dir is not None else None,
                tags=_split_tags(wandb_tags),
                config=dict(config) if config is not None else None,
            )
        except Exception as err:
            logging.warning("W&B init failed (%s); falling back to no-op logger.", err)
            return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)

        return RunLogger(
            backend="wandb",
            wandb_run=run,
            wandb_module=wandb,
            run_name=run_name,
            log_dir=log_dir,
        )

    logging.warning("Unknown log backend '%s'; using no-op logger.", mode)
    return RunLogger(backend="none", run_name=run_name, log_dir=log_dir)


class DualLogger:
    """
    Backward-compatible mirror logger used by legacy code paths.
    """

    def __init__(self, run: Any, tb_writer: Any) -> None:
        self.run = run
        self.tb = tb_writer

    def add_scalar(self, tag: str, value: Any, step: int) -> None:
        self.tb.add_scalar(tag, value, step)
        if self.run is not None:
            self.run.log({tag: value}, step=step)

    def add_scalars(self, tag: str, tag_scalar_dict: Mapping[str, Any], step: int) -> None:
        if hasattr(self.tb, "add_scalars"):
            self.tb.add_scalars(tag, tag_scalar_dict, step)
        else:
            for k, v in tag_scalar_dict.items():
                self.tb.add_scalar(f"{tag}/{k}", v, step)
        if self.run is not None:
            payload = {f"{tag}/{k}": v for k, v in tag_scalar_dict.items()}
            self.run.log(payload, step=step)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tb, name)


__all__ = ["RunLogger", "init_logger", "DualLogger"]
