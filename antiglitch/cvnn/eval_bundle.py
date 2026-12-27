from __future__ import annotations

import hashlib
from copy import copy
from typing import Any

import numpy as np
from torch.utils.data import DataLoader, Subset

from antiglitch.cvnn.es.noise import unflatten_model_parameters


def _clone_loader_for_eval(loader: Any, *, pin_memory: bool) -> DataLoader:
    dataset = loader.dataset
    if getattr(dataset, "split", None) == "train" and not dataset.materialize:
        # Evaluation must not consume the training stream's augmentation RNG.
        dataset = copy(dataset)
        dataset.noise = dataset.ap = dataset.at = dataset.rescale_amp = False
    batch_size = int(getattr(loader, "batch_size", 1) or 1)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=bool(pin_memory),
        drop_last=False,
        collate_fn=getattr(loader, "collate_fn", None),
    )


def _clone_loader_for_eval_ids(
    loader: Any,
    eval_ids: list[str],
    *,
    eval_indices: list[int] | None = None,
    pin_memory: bool,
) -> DataLoader:
    ds = loader.dataset
    ids = list(map(str, getattr(ds, "event_ids", ())))
    if not ids:
        ids = [f"idx:{j}" for j in range(len(ds))]
    if eval_indices:
        indices = list(map(int, eval_indices))
        if any(i < 0 or i >= len(ids) for i in indices):
            raise ValueError("Evaluation index outside current partition")
        if eval_ids and [ids[i] for i in indices] != eval_ids:
            raise ValueError("Requested events do not match indices in this partition")
    else:
        by_id = {sid: j for j, sid in enumerate(ids)}
        if len(by_id) != len(ids) or not eval_ids or not set(eval_ids).issubset(by_id):
            raise ValueError("Missing or ambiguous evaluation event IDs")
        indices = [by_id[sid] for sid in eval_ids]
    if len(set(indices)) != len(indices):
        raise ValueError("Repeated evaluation events")
    subset = Subset(ds, indices)
    batch_size = int(getattr(loader, "batch_size", 1) or 1)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=bool(pin_memory),
        drop_last=False,
        collate_fn=getattr(loader, "collate_fn", None),
    )


def _collect_eval_meta(
    loader: Any, *, max_eval_batches: int, include_eval_ids: bool = False
) -> dict[str, Any]:
    counts = {k: 0 for k in (0, 1, 2, 3)}
    ids: list[str] = []
    ks: list[int] = []
    idxs: list[int] = []
    n_samples = 0
    cursor = 0
    ds = loader.dataset
    k_raw = getattr(ds, "k_raw", None)
    i_raw = getattr(ds, "event_ids", None)
    sub_idx = getattr(ds, "indices", None)
    base_ds = getattr(ds, "dataset", None)
    base_i_raw = getattr(base_ds, "event_ids", None) if base_ds is not None else None
    base_k_raw = getattr(base_ds, "k_raw", None) if base_ds is not None else None
    for bi, batch in enumerate(loader):
        if bi >= max_eval_batches:
            break
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            yb = batch[1]
            kb = batch[2] if len(batch) >= 3 and not isinstance(batch[2], dict) else None
            ib = batch[3] if len(batch) >= 4 and not isinstance(batch[3], dict) else None
            bs = int(getattr(yb, "shape", [0])[0])
        else:
            kb = None
            ib = None
            bs = int(getattr(batch, "shape", [0])[0])
        if bs <= 0:
            continue
        if kb is not None:
            k_arr = kb.detach().cpu().numpy().reshape(-1)
        elif k_raw is not None and cursor + bs <= len(k_raw):
            k_arr = k_raw[cursor : cursor + bs]
        elif base_k_raw is not None and sub_idx is not None and cursor + bs <= len(sub_idx):
            loc = [int(sub_idx[cursor + j]) for j in range(bs)]
            k_arr = [int(base_k_raw[j]) for j in loc]
        else:
            k_arr = None
        if k_arr is not None:
            k_vec = np.asarray(k_arr, dtype=np.int64).reshape(-1)
            for k in (0, 1, 2, 3):
                counts[k] += int((k_vec == k).sum())
            if include_eval_ids:
                ks.extend(int(v) for v in k_vec.tolist())
        if ib is not None:
            if hasattr(ib, "detach"):
                i_arr = ib.detach().cpu().numpy().reshape(-1)
            else:
                i_arr = np.asarray(ib).reshape(-1)
            ids.extend(str(v) for v in i_arr.tolist())
            if base_i_raw is not None and sub_idx is not None and cursor + bs <= len(sub_idx):
                idxs.extend(int(sub_idx[cursor + j]) for j in range(bs))
            else:
                idxs.extend(cursor + j for j in range(bs))
        elif i_raw is not None and cursor + bs <= len(i_raw):
            ids.extend(str(v) for v in i_raw[cursor : cursor + bs])
            idxs.extend(cursor + j for j in range(bs))
        elif base_i_raw is not None and sub_idx is not None and cursor + bs <= len(sub_idx):
            for j in range(bs):
                idxs.append(int(sub_idx[cursor + j]))
                ids.append(str(base_i_raw[int(sub_idx[cursor + j])]))
        else:
            ids.extend(f"idx:{cursor + j}" for j in range(bs))
            idxs.extend(cursor + j for j in range(bs))
        n_samples += bs
        cursor += bs
    sha = hashlib.sha1()
    for sid in ids:
        sha.update(sid.encode("utf-8", errors="ignore"))
        sha.update(b"\n")
    out = {
        "split": getattr(ds, "split", getattr(base_ds, "split", "unknown")),
        "manifest_hash": getattr(ds, "manifest_hash", getattr(base_ds, "manifest_hash", None)),
        "n_samples": int(n_samples),
        "n_k0": int(counts[0]),
        "n_k1": int(counts[1]),
        "n_k2": int(counts[2]),
        "n_k3": int(counts[3]),
        "ids_hash": sha.hexdigest(),
        "aggregation_mode": "sample_weighted",
        "max_eval_batches": int(max_eval_batches),
    }
    if include_eval_ids:
        out["eval_ids"] = ids
        out["eval_k"] = ks
        out["eval_indices"] = idxs
    return out


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _append_reason(base: str | None, extra: str) -> str:
    b = str(base or "").strip()
    if not b:
        return extra
    if extra in b:
        return b
    return f"{b}; {extra}"


def _enforce_per_class_finite(metrics: dict[str, Any], *, split: str) -> None:
    resid_global = _as_float(metrics.get("residual_energy_psd"))
    if not np.isfinite(resid_global):
        return
    bad_classes: list[str] = []
    for k in (0, 1, 2, 3):
        nk = int(_as_float(metrics.get(f"n_k{k}")))
        if nk <= 0:
            continue
        vk = _as_float(metrics.get(f"residual_energy_psd_k{k}"))
        if not np.isfinite(vk):
            bad_classes.append(f"k{k}")
    if not bad_classes:
        return
    metrics["aborted"] = 1
    metrics["eval_metric_nan_in_per_class"] = 1
    metrics["eval_metric_nan_split"] = str(split)
    metrics["eval_metric_nan_classes"] = ",".join(bad_classes)
    metrics["eval_metric_nan_ids_hash"] = str(metrics.get("ids_hash", ""))
    metrics["invalid_reason"] = _append_reason(
        metrics.get("invalid_reason"), "eval_metric_nan_in_per_class"
    )


def compute_baseline_style_metrics(
    trainer: Any,
    *,
    max_eval_batches: int,
    include_eval_ids: bool = False,
    eval_ids_test: list[str] | None = None,
    eval_indices_test: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute train/test metrics via the baseline runner path with deterministic
    eval loaders (shuffle=False, drop_last=False).
    """
    from scripts.evaluate_baseline import _evaluate_train_and_test

    old_train = trainer.train_loader
    old_val = trainer.val_loader
    pin = bool(getattr(trainer.device, "type", "cpu") == "cuda")
    eval_train = _clone_loader_for_eval(old_train, pin_memory=pin)
    eval_test_source = old_val if old_val is not None else old_train
    eval_test = (
        _clone_loader_for_eval_ids(
            eval_test_source,
            list(eval_ids_test) if eval_ids_test else [],
            eval_indices=list(eval_indices_test) if eval_indices_test else None,
            pin_memory=pin,
        )
        if (eval_ids_test or eval_indices_test)
        else _clone_loader_for_eval(eval_test_source, pin_memory=pin)
    )
    theta_orig = None
    theta_source = "current"
    if hasattr(trainer, "theta") and getattr(trainer, "theta", None) is not None:
        theta_orig = trainer.theta.clone()
        theta_best = getattr(trainer, "theta_best", None)
        if theta_best is not None and theta_best.numel() == trainer.theta.numel():
            trainer.theta = theta_best.clone()
            theta_source = "best"
            if not bool(getattr(trainer, "vectorized_eval", False)):
                unflatten_model_parameters(trainer.model, trainer.theta, trainer.meta)
    trainer.train_loader = eval_train
    trainer.val_loader = eval_test
    try:
        train_metrics, test_metrics = _evaluate_train_and_test(
            trainer, int(max_eval_batches)
        )
    finally:
        trainer.train_loader = old_train
        trainer.val_loader = old_val
        if theta_orig is not None:
            trainer.theta = theta_orig
            if not bool(getattr(trainer, "vectorized_eval", False)):
                unflatten_model_parameters(trainer.model, trainer.theta, trainer.meta)

    train_metrics = dict(train_metrics)
    test_metrics = dict(test_metrics)
    train_metrics.update(
        _collect_eval_meta(
            eval_train,
            max_eval_batches=int(max_eval_batches),
            include_eval_ids=bool(include_eval_ids),
        )
    )
    test_metrics.update(
        _collect_eval_meta(
            eval_test,
            max_eval_batches=int(max_eval_batches),
            include_eval_ids=bool(include_eval_ids),
        )
    )
    _enforce_per_class_finite(train_metrics, split="train")
    _enforce_per_class_finite(test_metrics, split="test")
    train_metrics["theta_source"] = theta_source
    test_metrics["theta_source"] = theta_source
    return train_metrics, test_metrics


__all__ = ["compute_baseline_style_metrics"]
