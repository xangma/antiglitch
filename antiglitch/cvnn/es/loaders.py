import os
from typing import Iterator, List
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from antiglitch.cvnn.catalogue import (
    GlitchDataset,
    get_data,
    seed_worker_rng,
)
from antiglitch.cvnn.schema import predFields, targetFields


def infinite_loader(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def sample_shared_batches(
    loader_iter: Iterator[tuple[torch.Tensor, ...]],
    num_batches: int,
    device: torch.device,
    wrap_complex: bool = False,
) -> List[tuple[torch.Tensor, ...]]:
    batches: List[tuple[torch.Tensor, ...]] = []
    # Keep worker-produced tensors on CPU. Device transfer happens in trainer loops.
    _ = device, wrap_complex
    for _ in range(num_batches):
        batch = next(loader_iter)
        xb, yb = batch[:2]
        extras = tuple(batch[2:]) if len(batch) > 2 else ()
        if len(extras) == 0:
            batches.append((xb, yb))
        else:
            batches.append((xb, yb, *extras))
    return batches


def _dim_labels(num_dims: int) -> List[str]:
    tgt_names = {f.value: f.name for f in targetFields}
    pred_names = {f.value: f.name for f in predFields}
    labels: List[str] = []
    for k in range(num_dims):
        label = tgt_names.get(k) or pred_names.get(k) or f"dim{k}"
        labels.append(label)
    return labels


def make_dataloaders(
    device: torch.device,
    batch_size: int,
    num_workers: int,
    materialize: bool = False,
    materialize_train: bool | None = None,
    materialize_test: bool | None = None,
    materialize_chunk: int = 8192,
    outtype: str = "complex",
    target_kind: str = "full",
    rebuild_caches: bool = False,
    seed: int | None = None,
    return_k: bool = False,
    return_detector_ctx: bool = True,
    train_noise_aug: bool = True,
    train_aug_phase: bool = True,
    train_aug_time: bool = True,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
    eval_split: str = "validation",
    train_rescale_amp: bool = False,
    datadir: str | Path | None = None,
):
    default_root = Path(__file__).resolve().parents[3] / "data"
    if datadir is None:
        datadir = os.environ.get("ANTIGLITCH_DATADIR", default_root)
    datadir = Path(datadir).resolve()
    if eval_split not in ("validation", "calibration", "test"):
        raise ValueError(f"Unknown evaluation split {eval_split!r}")
    dists, glitches, ifos, _, dist_amp = get_data(str(datadir))
    n_train, n_test = 70_000, 30_000
    dataset_seed = int(seed) if seed is not None else 0
    mat_train = bool(materialize) if materialize_train is None else bool(materialize_train)
    mat_test = bool(materialize) if materialize_test is None else bool(materialize_test)

    inputs = (str(datadir), ifos, glitches, dists, dist_amp, n_train, n_test, device)
    shared = dict(
        rebuild_cache=rebuild_caches,
        outtype=outtype,
        target_kind=target_kind,
        materialize_train=mat_train,
        materialize_test=mat_test,
        materialize_chunk=materialize_chunk,
        seed=dataset_seed,
        return_k=return_k,
        return_detector_ctx=return_detector_ctx,
    )
    train_set = GlitchDataset(
        *inputs,
        split="train",
        eval_split=eval_split,
        materialize=mat_train,
        noise=bool(train_noise_aug),
        aug_phase=bool(train_aug_phase),
        aug_time=bool(train_aug_time),
        rescale_amp=train_rescale_amp,
        **shared,
    )
    val_set = GlitchDataset(
        *inputs,
        split=eval_split,
        materialize=mat_test,
        noise=False,
        aug_phase=False,
        aug_time=False,
        **shared,
    )

    bs_train = min(batch_size, len(train_set))
    bs_val = min(batch_size, len(val_set))
    device_obj = torch.device(device)
    if pin_memory is None:
        pin_memory = bool(device_obj.type == "cuda" and num_workers > 0)
    if persistent_workers is None:
        # For CUDA workers, keep this disabled to avoid lingering CUDA IPC handles.
        persistent_workers = False
    worker_kwargs = dict(
        num_workers=num_workers,
        pin_memory=bool(pin_memory),
        persistent_workers=bool(persistent_workers) if num_workers > 0 else False,
        worker_init_fn=seed_worker_rng,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=bs_train,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        drop_last=len(train_set) >= bs_train,
        **worker_kwargs,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=bs_val,
        shuffle=False,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        drop_last=False,
        **worker_kwargs,
    )
    return train_loader, val_loader


__all__ = [
    "infinite_loader",
    "sample_shared_batches",
    "_dim_labels",
    "make_dataloaders",
]
