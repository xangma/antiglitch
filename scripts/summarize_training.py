from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create a compact run quality report")
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="Markdown output path")
    ap.add_argument("--baseline_dir", type=Path, default=None, help="Optional baseline run dir for diagnostics overlay.")
    ap.add_argument("--num_examples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--canonical_ids_hash", type=str, default=None)
    ap.add_argument("--canonical_baseline_dir", type=Path, default=None)
    ap.add_argument("--generate_examples", type=int, choices=[0, 1], default=1)
    ap.add_argument("--checkpoint_path", type=Path, default=None)
    ap.add_argument("--plot_split", choices=("test", "train"), default="test")
    ap.add_argument("--strict_ckpt_load", type=int, choices=[0, 1], default=1)
    return ap.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _eval_dir(run_dir: Path) -> Path:
    if (run_dir / "metrics.json").exists():
        return run_dir
    cand = run_dir / "eval_bundle"
    if (cand / "metrics.json").exists():
        return cand
    return run_dir


_GEN_RE = re.compile(r"\[gen\s+(\d+)\]", re.IGNORECASE)
_KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^|]+)")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_NONFINITE_RE = re.compile(r"\b(non[- ]?finite|nan|[+-]?inf)\b", re.IGNORECASE)


def _parse_log_metrics(line: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m = _GEN_RE.search(line)
    if m:
        out["gen"] = float(int(m.group(1)))
    for key, raw_val in _KV_RE.findall(line):
        m2 = _FLOAT_RE.search(raw_val)
        if not m2:
            continue
        try:
            out[key] = float(m2.group(0))
        except Exception:
            continue
    return out


def _training_summary(run_dir: Path) -> dict[str, Any]:
    logs = [
        run_dir / "train.log",
        run_dir / "stdout.log",
        run_dir.parent / "stdout.log",
        run_dir.parent / "train.log",
    ]
    log = next((p for p in logs if p.exists()), None)
    if log is None:
        return {"log_path": None}
    first = last = None
    nonfinite_hits = 0
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if _NONFINITE_RE.search(line):
            nonfinite_hits += 1
        row = _parse_log_metrics(line)
        if not row or "gen" not in row:
            continue
        if first is None:
            first = row
        last = row
    return {"log_path": str(log), "first": first or {}, "last": last or {}, "nonfinite_hits": int(nonfinite_hits)}


def _eval_summary(eval_dir: Path) -> dict[str, Any]:
    metrics = _load_json(eval_dir / "metrics.json")
    test = dict(metrics.get("test_eval", {}) if isinstance(metrics.get("test_eval", {}), dict) else {})
    train = dict(metrics.get("train_eval", {}) if isinstance(metrics.get("train_eval", {}), dict) else {})
    for block in (train, test):
        cls = [_as_float(block.get(f"residual_energy_psd_k{k}")) for k in (0, 1, 2, 3)]
        finite = [v for v in cls if math.isfinite(v)]
        nonk = [cls[k] for k in (0, 2, 3) if math.isfinite(cls[k])]
        if finite and "residual_energy_psd_worstclass" not in block:
            block["residual_energy_psd_worstclass"] = max(finite)
        if nonk and "residual_energy_psd_nonkoi_max" not in block:
            block["residual_energy_psd_nonkoi_max"] = max(nonk)
    return {"metrics": metrics, "train_eval": train, "test_eval": test}


def _eval_history(eval_dir: Path) -> dict[str, Any]:
    p = eval_dir / "eval_history.csv"
    if not p.exists():
        return {"path": None, "rows": []}
    with p.open("r", encoding="utf-8", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    test_rows = [r for r in rows if str(r.get("split", "")).lower() == "test"]
    if not test_rows:
        return {"path": str(p), "rows": []}
    mid = test_rows[len(test_rows) // 2]
    best = min(test_rows, key=lambda r: _as_float(r.get("residual_energy_psd_k1")))
    keep = [test_rows[0], mid, test_rows[-1], best]
    return {"path": str(p), "rows": keep}


def _load_eval_ids(eval_dir: Path) -> dict[str, Any]:
    p = eval_dir / "eval_ids.json"
    if not p.exists():
        return {}
    data = _load_json(p)
    return data if isinstance(data, dict) else {}


def _canonical_hash_from_baseline_dir(baseline_dir: Path | None) -> tuple[str, str | None]:
    if baseline_dir is None:
        return "", None
    metrics = _load_json(Path(baseline_dir) / "metrics.json")
    test = metrics.get("test_eval", {})
    if not isinstance(test, dict):
        return "", str(Path(baseline_dir))
    return str(test.get("ids_hash", "") or ""), str(Path(baseline_dir))


def _device_meta(
    env: dict[str, Any], derived: dict[str, Any], es_cfg: dict[str, Any]
) -> tuple[str, str, str]:
    requested = str(
        env.get("requested_device")
        or derived.get("requested_device")
        or es_cfg.get("device")
        or "unknown"
    )
    effective = str(
        env.get("effective_device")
        or derived.get("effective_device")
        or es_cfg.get("device")
        or "unknown"
    )
    cuda_diag = env.get("cuda_diagnostics", {})
    cuda_name = "unknown"
    if isinstance(cuda_diag, dict):
        names = cuda_diag.get("cuda_device_names")
        if isinstance(names, list) and names:
            cuda_name = str(names[0])
    return requested, effective, cuda_name


def _copy_examples(run_dir: Path, eval_dir: Path, n: int) -> list[str]:
    out = run_dir / "report_examples"
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*"):
        if stale.is_file():
            try:
                stale.unlink()
            except Exception:
                pass
    found: list[Path] = []
    for d in (eval_dir / "plots", run_dir / "plots", run_dir / "report_examples"):
        if d.exists():
            imgs = [p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            found.extend(sorted(imgs, key=lambda p: (0 if "_report_" in p.name else 1, p.name)))
    seen: set[str] = set()
    chosen: list[Path] = []
    for p in found:
        k = p.name.lower()
        if k in seen:
            continue
        seen.add(k)
        chosen.append(p)
        if len(chosen) >= max(0, int(n)):
            break
    out_rel: list[str] = []
    for p in chosen:
        dst = out / p.name
        if p.resolve() != dst.resolve():
            shutil.copy2(p, dst)
        out_rel.append(str(dst.relative_to(run_dir)))
    return out_rel


def _load_diag_rows(path: Path) -> list[dict[str, Any]]:
    data = _load_json(path)
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []
    except Exception:
        return []


def _resolve_checkpoint(
    run_dir: Path, eval_dir: Path, cfg: dict[str, Any], explicit: Path | None
) -> Path | None:
    cands: list[Path] = []
    if explicit is not None:
        cands.append(explicit)
    cands.append(eval_dir / "checkpoint" / "es_cvnn.pt")
    cands.append(run_dir / "checkpoint" / "es_cvnn.pt")
    es_cfg = cfg.get("es_config", {}) if isinstance(cfg.get("es_config"), dict) else {}
    ck_from_cfg = es_cfg.get("ckpt_path")
    if ck_from_cfg:
        cands.append(Path(str(ck_from_cfg)))
    cands.append(eval_dir.parent / "checkpoint" / "es_cvnn.pt")
    for p in cands:
        try:
            if p.exists():
                return p.resolve()
        except Exception:
            continue
    return None


def _generate_examples_posthoc(
    *,
    run_dir: Path,
    eval_dir: Path,
    cfg_json: dict[str, Any],
    split: str,
    num_examples: int,
    seed: int | None,
    checkpoint_path: Path | None,
    eval_ids_payload: dict[str, Any] | None = None,
    strict_ckpt_load: bool = True,
) -> tuple[list[str], str]:
    if num_examples <= 0:
        return [], ""
    ckpt = _resolve_checkpoint(run_dir, eval_dir, cfg_json, checkpoint_path)
    if ckpt is None:
        return _copy_examples(run_dir, eval_dir, num_examples), "checkpoint_not_found"
    split_ids: list[str] = []
    split_k: list[int] = []
    split_indices: list[int] = []
    if isinstance(eval_ids_payload, dict):
        split_block = eval_ids_payload.get(split, {})
        if isinstance(split_block, dict):
            ids_v = split_block.get("ids", [])
            k_v = split_block.get("k", [])
            idx_v = split_block.get("indices", [])
            if isinstance(ids_v, list):
                split_ids = [str(v) for v in ids_v]
            if isinstance(k_v, list):
                split_k = [int(v) for v in k_v]
            if isinstance(idx_v, list):
                split_indices = [int(v) for v in idx_v]

    try:
        import torch
        from antiglitch.cvnn.es.config import ESConfig
        from antiglitch.cvnn.es.loaders import make_dataloaders
        from antiglitch.cvnn.es.trainer import EggrollESTrainer
        from antiglitch.cvnn.eval_bundle import compute_baseline_style_metrics
        from antiglitch.cvnn.loggers import init_logger
        from scripts.eggroll_es_cvnn import build_model
        from scripts.evaluate_baseline import _save_plots
    except Exception as exc:
        return _copy_examples(run_dir, eval_dir, num_examples), f"imports_failed:{exc}"

    es_cfg_dict = cfg_json.get("es_config", {}) if isinstance(cfg_json.get("es_config"), dict) else {}
    try:
        cfg = ESConfig(**es_cfg_dict)
    except Exception as exc:
        return _copy_examples(run_dir, eval_dir, num_examples), f"es_config_parse_failed:{exc}"
    cfg.device = "cpu"
    cfg.num_workers = 0
    cfg.log_backend = "none"
    cfg.enable_tensorboard = False
    cfg.run_name = f"report_{cfg.run_name or 'eval'}"
    cfg.eval_bundle = False
    pin = False
    device = torch.device("cpu")
    try:
        train_loader, val_loader = make_dataloaders(
            device=device,
            batch_size=int(getattr(cfg, "train_batch_size", 8)),
            num_workers=0,
            materialize=False,
            materialize_train=False,
            materialize_test=bool(getattr(cfg, "materialize_test", False)),
            materialize_chunk=int(getattr(cfg, "materialize_chunk", 8192)),
            outtype=str(getattr(cfg, "outtype", "complex")),
            target_kind=str(getattr(cfg, "target_kind", "param5")),
            rebuild_caches=False,
            seed=int(seed) if seed is not None else getattr(cfg, "seed", None),
            return_k=True,
            pin_memory=pin,
            persistent_workers=False,
        )
        model = build_model(cfg, device)
        logger = init_logger(backend="none", log_dir=run_dir / "report_tmp", run_name=cfg.run_name)
        trainer = EggrollESTrainer(model, train_loader, val_loader, cfg, run_dir / "report_tmp", logger=logger)
        try:
            try:
                trainer._load_ckpt(ckpt, strict=bool(strict_ckpt_load))
            except RuntimeError as err:
                if bool(strict_ckpt_load):
                    return (
                        _copy_examples(run_dir, eval_dir, num_examples),
                        f"strict_ckpt_load_failed:{err}",
                    )
                raise
            max_batches = int(es_cfg_dict.get("eval_max_eval_batches", 64))
            tr_m, te_m = compute_baseline_style_metrics(
                trainer,
                max_eval_batches=max_batches,
                include_eval_ids=True,
                eval_ids_test=split_ids if split_ids else None,
                eval_indices_test=split_indices if split_indices else None,
            )
            block = te_m if split == "test" else tr_m
            invalid = bool(str(block.get("invalid_reason", "")).strip())
            invalid = invalid or float(block.get("frac_nonfinite_h", 0.0)) > 0.0
            invalid = invalid or float(block.get("frac_nonfinite_resid", 0.0)) > 0.0
            invalid = invalid or not math.isfinite(_as_float(block.get("residual_energy_psd")))
            if invalid:
                return _copy_examples(run_dir, eval_dir, num_examples), "nonfinite_residual_metric"
            if not split_ids:
                ids_from_eval = block.get("eval_ids", [])
                if isinstance(ids_from_eval, list):
                    split_ids = [str(v) for v in ids_from_eval]
            if not split_k:
                k_from_eval = block.get("eval_k", [])
                if isinstance(k_from_eval, list):
                    split_k = [int(v) for v in k_from_eval]
            if not split_indices:
                idx_from_eval = block.get("eval_indices", [])
                if isinstance(idx_from_eval, list):
                    split_indices = [int(v) for v in idx_from_eval]
            if split_ids:
                out_eval_ids = {
                    split: {
                        "ids": split_ids,
                        "k": split_k,
                        "indices": split_indices,
                        "ids_hash": str(block.get("ids_hash", "")),
                        "n_samples": int(block.get("n_samples", 0) or 0),
                    }
                }
                (eval_dir / "eval_ids.json").write_text(
                    json.dumps(out_eval_ids, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
            allowed_ids = set(split_ids) if split_ids else None
            allowed_indices = set(split_indices) if split_indices else None
            _save_plots(
                trainer,
                outdir=run_dir,
                split=split,
                num_plots=max(1, int(num_examples)),
                max_eval_batches=max_batches,
                selection_mode="report",
                example_seed=int(seed) if seed is not None else None,
                allowed_ids=allowed_ids,
                allowed_indices=allowed_indices,
                rows_out=run_dir / f"report_rows_{split}.json",
            )
        finally:
            logger.finish()
    except Exception as exc:
        return _copy_examples(run_dir, eval_dir, num_examples), f"example_generation_failed:{exc}"
    return _copy_examples(run_dir, eval_dir, num_examples), ""


def _write_png(path: Path, test_eval: dict[str, Any], history_rows: list[dict[str, Any]]) -> bool:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = [_as_float(test_eval.get(f"residual_energy_psd_k{k}")) for k in (0, 1, 2, 3)]
    ax.bar(["k0", "k1", "k2", "k3"], vals)
    ax.set_ylabel("residual_energy_psd")
    ax.set_title("Test residual by class")
    if history_rows:
        gens = [_as_float(r.get("gen")) for r in history_rows if math.isfinite(_as_float(r.get("gen")))]
        k1 = [_as_float(r.get("residual_energy_psd_k1")) for r in history_rows if math.isfinite(_as_float(r.get("gen")))]
        if gens and k1 and len(gens) == len(k1):
            ax2 = ax.twinx()
            ax2.plot(gens, k1, color="tab:red", marker="o", linewidth=1)
            ax2.set_ylabel("k1 trend (sampled)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def _stats_by_class(rows: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for k in (0, 1, 2, 3):
        cls = [r for r in rows if int(_as_float(r.get("k"))) == k]
        e = np.asarray([_as_float(r.get("score")) for r in cls], dtype=np.float64)
        p = np.asarray([abs(_as_float(r.get("phi_err"))) for r in cls], dtype=np.float64)
        e = e[np.isfinite(e)]
        p = p[np.isfinite(p)]
        out[k] = {
            "n": float(e.size),
            "res_median": float(np.median(e)) if e.size else float("nan"),
            "res_p90": float(np.percentile(e, 90)) if e.size else float("nan"),
            "phi_median": float(np.median(p)) if p.size else float("nan"),
            "phi_p90": float(np.percentile(p, 90)) if p.size else float("nan"),
        }
    return out


def _write_diagnostics_png(
    path: Path,
    rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]] | None = None,
) -> bool:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    axs = ax.ravel()
    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green", 3: "tab:red"}
    # 1) residual CDF by class
    for k in (0, 1, 2, 3):
        vals = np.asarray([_as_float(r.get("score")) for r in rows if int(_as_float(r.get("k"))) == k], dtype=np.float64)
        vals = np.sort(vals[np.isfinite(vals)])
        if vals.size:
            cdf = np.linspace(0.0, 1.0, vals.size, endpoint=True)
            axs[0].plot(vals, cdf, color=colors[k], label=f"k{k}")
    if baseline_rows:
        b = np.asarray([_as_float(r.get("score")) for r in baseline_rows], dtype=np.float64)
        b = np.sort(b[np.isfinite(b)])
        if b.size:
            axs[0].plot(b, np.linspace(0.0, 1.0, b.size), "k--", linewidth=1.0, label="baseline")
    axs[0].set_title("Residual energy CDF")
    axs[0].set_xlabel("residual_energy_psd (per-sample)")
    axs[0].set_ylabel("CDF")
    h0, l0 = axs[0].get_legend_handles_labels()
    if l0:
        axs[0].legend(fontsize=8)
    # 2) phi error hist by class
    for k in (0, 1, 2, 3):
        vals = np.asarray([_as_float(r.get("phi_err")) for r in rows if int(_as_float(r.get("k"))) == k], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            axs[1].hist(vals, bins=30, alpha=0.35, color=colors[k], label=f"k{k}")
    axs[1].set_title("Phi circular error histogram")
    axs[1].set_xlabel("wrapped phi error (rad)")
    h1, l1 = axs[1].get_legend_handles_labels()
    if l1:
        axs[1].legend(fontsize=8)
    # 3) residual vs log_amp
    for k in (0, 1, 2, 3):
        cls = [r for r in rows if int(_as_float(r.get("k"))) == k]
        x = np.asarray([_as_float(r.get("true_log_amp")) for r in cls], dtype=np.float64)
        y = np.asarray([_as_float(r.get("score")) for r in cls], dtype=np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        if m.any():
            axs[2].scatter(x[m], y[m], s=8, alpha=0.4, color=colors[k], label=f"k{k}")
    axs[2].set_title("Residual vs log_amp")
    axs[2].set_xlabel("true log_amp")
    axs[2].set_ylabel("residual_energy_psd")
    # 4) f0 pred vs true (log)
    xf = np.asarray([_as_float(r.get("true_f0")) for r in rows], dtype=np.float64)
    yf = np.asarray([_as_float(r.get("pred_f0")) for r in rows], dtype=np.float64)
    m = np.isfinite(xf) & np.isfinite(yf) & (xf > 0) & (yf > 0)
    if m.any():
        axs[3].scatter(xf[m], yf[m], s=8, alpha=0.5)
        lo, hi = float(np.min(xf[m])), float(np.max(xf[m]))
        axs[3].plot([lo, hi], [lo, hi], "k--", linewidth=1)
        axs[3].set_xscale("log")
        axs[3].set_yscale("log")
    axs[3].set_title("f0 predicted vs true")
    axs[3].set_xlabel("true f0 (Hz)")
    axs[3].set_ylabel("pred f0 (Hz)")
    # 5) log_gamma pred vs true
    xg = np.asarray([_as_float(r.get("true_log_gamma")) for r in rows], dtype=np.float64)
    yg = np.asarray([_as_float(r.get("pred_log_gamma")) for r in rows], dtype=np.float64)
    m = np.isfinite(xg) & np.isfinite(yg)
    if m.any():
        axs[4].scatter(xg[m], yg[m], s=8, alpha=0.5)
        lo, hi = float(np.min(xg[m])), float(np.max(xg[m]))
        axs[4].plot([lo, hi], [lo, hi], "k--", linewidth=1)
    axs[4].set_title("log_gamma predicted vs true")
    axs[4].set_xlabel("true log_gamma")
    axs[4].set_ylabel("pred log_gamma")
    # 6) t0 pred vs true (ms)
    xt = np.asarray([_as_float(r.get("true_t0_ms")) for r in rows], dtype=np.float64)
    yt = np.asarray([_as_float(r.get("pred_t0_ms")) for r in rows], dtype=np.float64)
    m = np.isfinite(xt) & np.isfinite(yt)
    if m.any():
        axs[5].scatter(xt[m], yt[m], s=8, alpha=0.5)
        lo, hi = float(np.min(xt[m])), float(np.max(xt[m]))
        axs[5].plot([lo, hi], [lo, hi], "k--", linewidth=1)
    axs[5].set_title("t0 predicted vs true")
    axs[5].set_xlabel("true t0 (ms)")
    axs[5].set_ylabel("pred t0 (ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir = args.run_dir.resolve()
    eval_dir = _eval_dir(run_dir)
    out_md = args.out.resolve() if args.out else (run_dir / "run_report.md")
    out_json = out_md.with_suffix(".json")
    out_png = out_md.with_suffix(".png")
    out_diag_png = run_dir / "run_report_diagnostics.png"

    cfg = _load_json(eval_dir / "config_resolved.json")
    env = _load_json(eval_dir / "env.json")
    training = _training_summary(run_dir)
    eval_data = _eval_summary(eval_dir)
    eval_ids = _load_eval_ids(eval_dir)
    hist = _eval_history(eval_dir)

    es_cfg = cfg.get("es_config", {}) if isinstance(cfg.get("es_config", {}), dict) else {}
    derived = cfg.get("derived", {}) if isinstance(cfg.get("derived", {}), dict) else {}
    seed = args.seed if args.seed is not None else es_cfg.get("seed")
    requested_device, effective_device, cuda_name = _device_meta(env, derived, es_cfg)
    if int(args.generate_examples) == 1:
        examples, ex_status = _generate_examples_posthoc(
            run_dir=run_dir,
            eval_dir=eval_dir,
            cfg_json=cfg,
            split=str(args.plot_split),
            num_examples=int(args.num_examples),
            seed=int(seed) if seed is not None else None,
            checkpoint_path=args.checkpoint_path,
            eval_ids_payload=eval_ids,
            strict_ckpt_load=bool(args.strict_ckpt_load),
        )
    else:
        examples, ex_status = _copy_examples(run_dir, eval_dir, args.num_examples), "disabled"
    rows = _load_diag_rows(run_dir / f"report_rows_{args.plot_split}.json")
    baseline_rows: list[dict[str, Any]] = []
    if args.baseline_dir is not None:
        b_run = Path(args.baseline_dir).resolve()
        b_eval = _eval_dir(b_run)
        b_rows_file = b_run / f"report_rows_{args.plot_split}.json"
        if not b_rows_file.exists():
            _generate_examples_posthoc(
                run_dir=b_run,
                eval_dir=b_eval,
                cfg_json=_load_json(b_eval / "config_resolved.json"),
                split=str(args.plot_split),
                num_examples=0,
                seed=args.seed,
                checkpoint_path=None,
                eval_ids_payload=_load_eval_ids(b_eval),
                strict_ckpt_load=bool(args.strict_ckpt_load),
            )
        baseline_rows = _load_diag_rows(b_rows_file)
    test_eval = eval_data["test_eval"]
    ids_hash = str(test_eval.get("ids_hash", ""))
    counts = [test_eval.get(f"n_k{k}") for k in (0, 1, 2, 3)]
    canonical_from_dir, canonical_dir = _canonical_hash_from_baseline_dir(
        args.canonical_baseline_dir
    )
    canonical = canonical_from_dir or (
        str(args.canonical_ids_hash).strip() if args.canonical_ids_hash else ""
    )
    canonical_mismatch = bool(canonical and ids_hash and canonical != ids_hash)
    payload = {
        "identity": {
            "run_dir": str(run_dir),
            "eval_dir": str(eval_dir),
            "git_commit": env.get("git_commit"),
            "git_dirty": env.get("git_dirty"),
            "requested_device": requested_device,
            "effective_device": effective_device,
            "cuda_name": cuda_name,
            "seed": seed,
            "preset": es_cfg.get("preset"),
            "sigma": es_cfg.get("noise_scale"),
            "eval_batches_per_member": es_cfg.get("eval_batches_per_member"),
            "fixed_eval_batches": es_cfg.get("fixed_eval_batches"),
            "materialize_train": es_cfg.get("materialize_train"),
            "materialize_test": es_cfg.get("materialize_test"),
            "eval_batches_hash": derived.get("eval_batches_hash"),
            "ids_hash": ids_hash,
            "n_k0": counts[0],
            "n_k1": counts[1],
            "n_k2": counts[2],
            "n_k3": counts[3],
        },
        "training": training,
        "eval": {"train_eval": eval_data["train_eval"], "test_eval": eval_data["test_eval"], "history_rows": hist["rows"]},
        "parity": {
            "canonical_ids_hash": canonical or None,
            "canonical_baseline_dir": canonical_dir,
            "ids_hash_match": None if not canonical else (not canonical_mismatch),
            "warning": "canonical_ids_hash_mismatch" if canonical_mismatch else "",
        },
        "examples": {"count": len(examples), "files": examples, "status": ex_status},
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    png_ok = _write_png(out_png, eval_data["test_eval"], hist["rows"])
    diag_ok = _write_diagnostics_png(out_diag_png, rows, baseline_rows=baseline_rows or None)
    class_stats = _stats_by_class(rows) if rows else {}
    lines = [
        "# Run Report",
        "",
        f"- ids_hash: `{ids_hash}`",
        f"- counts n_k0..n_k3: `{counts}`",
        f"- canonical_baseline_dir: `{canonical_dir or 'n/a'}`",
        f"- canonical_ids_hash: `{canonical or 'n/a'}`",
        f"- parity_match: `{False if canonical_mismatch else (True if canonical else 'n/a')}`",
        f"- run_dir: `{run_dir}`",
        f"- eval_dir: `{eval_dir}`",
        f"- git: `{env.get('git_commit')}` dirty={env.get('git_dirty')}",
        f"- device: requested=`{requested_device}` effective=`{effective_device}` cuda_name=`{cuda_name}` seed={seed} preset={es_cfg.get('preset')}",
        f"- sigma={es_cfg.get('noise_scale')} eval_batches={es_cfg.get('eval_batches_per_member')} fixed_eval_batches={es_cfg.get('fixed_eval_batches')}",
        f"- eval_batches_hash={derived.get('eval_batches_hash')}",
        "",
        "## Progress",
        f"- first_gen: `{training.get('first', {}).get('gen')}` fit_mean={training.get('first', {}).get('fit_mean')} fit_std={training.get('first', {}).get('fit_std')}",
        f"- last_gen: `{training.get('last', {}).get('gen')}` fit_mean={training.get('last', {}).get('fit_mean')} fit_std={training.get('last', {}).get('fit_std')}",
        f"- best_fit_total(last_seen)={training.get('last', {}).get('fit_best_total')} best_fit_gen(last_seen)={training.get('last', {}).get('fit_best_gen')}",
        f"- nonfinite_hits={training.get('nonfinite_hits', 0)}",
        "",
        "## Eval (test)",
        f"- residual_global={eval_data['test_eval'].get('residual_energy_psd')}",
        f"- residual_k0..k3={[eval_data['test_eval'].get(f'residual_energy_psd_k{k}') for k in (0,1,2,3)]}",
        f"- worstclass={eval_data['test_eval'].get('residual_energy_psd_worstclass')} nonkoi_max={eval_data['test_eval'].get('residual_energy_psd_nonkoi_max')}",
        f"- phi_circ_mae_rad={eval_data['test_eval'].get('phi_circ_mae_rad')}",
        f"- counts n_k0..n_k3={[eval_data['test_eval'].get(f'n_k{k}') for k in (0,1,2,3)]}",
        f"- ids_hash={eval_data['test_eval'].get('ids_hash')}",
        "",
    ]
    if canonical_mismatch:
        lines += ["> WARNING: canonical_ids_hash mismatch detected.", ""]
    if hist["rows"]:
        lines += ["## Eval History (sampled)", "", "| gen | k1 | worstclass | nonkoi_max |", "|---:|---:|---:|---:|"]
        for r in hist["rows"]:
            lines.append(f"| {r.get('gen')} | {r.get('residual_energy_psd_k1')} | {r.get('worstclass')} | {r.get('nonkoi_max')} |")
        lines.append("")
    if class_stats:
        lines += ["## Per-Class Summary", "", "| class | n | residual median | residual p90 | |phi| median | |phi| p90 |", "|---|---:|---:|---:|---:|---:|"]
        for k in (0, 1, 2, 3):
            s = class_stats.get(k, {})
            lines.append(
                f"| k{k} | {int(_as_float(s.get('n')))} | {s.get('res_median')} | {s.get('res_p90')} | {s.get('phi_median')} | {s.get('phi_p90')} |"
            )
        lines.append("")
    lines += ["## Diagnostics", f"- diagnostics_png: `{out_diag_png}` ({'written' if diag_ok else 'not available'})", ""]
    if examples:
        lines += ["## Examples", f"- status: `{ex_status}`", *(f"- `{p}`" for p in examples)]
    else:
        if str(ex_status).startswith("strict_ckpt_load_failed:"):
            reason = str(ex_status).split(":", 1)[1].strip()
            lines += [
                "## Examples",
                f"- status: `{ex_status}`",
                f"- Example generation skipped: strict checkpoint load failed: {reason}",
            ]
        else:
            lines += [
                "## Examples",
                f"- status: `{ex_status}`",
                "- none available in this run directory",
            ]
    lines += [
        "",
        "## Artifacts",
        f"- json: `{out_json}`",
        f"- png: `{out_png}` ({'written' if png_ok else 'not available'})",
        f"- diagnostics_png: `{out_diag_png}` ({'written' if diag_ok else 'not available'})",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    worstclass = test_eval.get("residual_energy_psd_worstclass")
    if worstclass is None:
        cls = [_as_float(test_eval.get(f"residual_energy_psd_k{k}")) for k in (0, 1, 2, 3)]
        cls = [v for v in cls if math.isfinite(v)]
        worstclass = max(cls) if cls else None
    nonkoi_max = test_eval.get("residual_energy_psd_nonkoi_max")
    if nonkoi_max is None:
        vals = [_as_float(test_eval.get("residual_energy_psd_k0")), _as_float(test_eval.get("residual_energy_psd_k2")), _as_float(test_eval.get("residual_energy_psd_k3"))]
        vals = [v for v in vals if math.isfinite(v)]
        nonkoi_max = max(vals) if vals else None
    # Derive per-class labels for compact chat summary.
    class_vals = {f"k{k}": _as_float(test_eval.get(f"residual_energy_psd_k{k}")) for k in (0, 1, 2, 3)}
    finite_cls = {k: v for k, v in class_vals.items() if math.isfinite(v)}
    worst_label = max(finite_cls, key=finite_cls.get) if finite_cls else "n/a"
    worst_value = finite_cls.get(worst_label) if finite_cls else None
    nonkoi_vals = {k: v for k, v in finite_cls.items() if k in ("k0", "k2", "k3")}
    nonkoi_label = max(nonkoi_vals, key=nonkoi_vals.get) if nonkoi_vals else "n/a"
    nonkoi_value = nonkoi_vals.get(nonkoi_label) if nonkoi_vals else None

    chat_lines = [
        "Identity",
        f"- git: {env.get('git_commit')} dirty={env.get('git_dirty')}",
        f"- device: requested={requested_device} effective={effective_device} cuda_name={cuda_name if cuda_name != 'unknown' else 'unknown (not recorded)'}",
        f"- run: seed={seed} preset={es_cfg.get('preset')} sigma={es_cfg.get('noise_scale')} eval_batches_per_member={es_cfg.get('eval_batches_per_member')} fixed_eval_batches={es_cfg.get('fixed_eval_batches')} eval_batches_hash={derived.get('eval_batches_hash')}",
        "",
        "Determinism",
        f"- ids_hash={ids_hash} n_samples={test_eval.get('n_samples')} n_k0={test_eval.get('n_k0')} n_k1={test_eval.get('n_k1')} n_k2={test_eval.get('n_k2')} n_k3={test_eval.get('n_k3')}",
        f"- canonical_baseline_dir={canonical_dir or 'n/a'}",
        f"- canonical_ids_hash={canonical or 'n/a'}",
        f"- canonical_ids_hash_match={'yes' if not canonical_mismatch and canonical else 'no' if canonical_mismatch else 'n/a'}",
        "",
        "Test Metrics",
        f"- residual_energy_psd={test_eval.get('residual_energy_psd')}",
        f"- residual_energy_psd_k0={test_eval.get('residual_energy_psd_k0')} k1={test_eval.get('residual_energy_psd_k1')} k2={test_eval.get('residual_energy_psd_k2')} k3={test_eval.get('residual_energy_psd_k3')}",
        f"- worstclass={worst_label} value={worst_value if worst_value is not None else worstclass}",
        f"- nonkoi_max={nonkoi_label} value={nonkoi_value if nonkoi_value is not None else nonkoi_max}",
        f"- phi_circ_mae_rad={test_eval.get('phi_circ_mae_rad')}",
        f"- frac_nonfinite_h={test_eval.get('frac_nonfinite_h')} frac_nonfinite_resid={test_eval.get('frac_nonfinite_resid')} frac_nonfinite_psd={test_eval.get('frac_nonfinite_psd')}",
        "",
        "Examples",
    ]
    if examples:
        chat_lines.extend([f"- {p}" for p in examples])
    else:
        if str(ex_status).startswith("strict_ckpt_load_failed:"):
            reason = str(ex_status).split(":", 1)[1].strip()
            chat_lines.append(f"- skipped: strict checkpoint load failed: {reason}")
        else:
            chat_lines.append(f"- none (status={ex_status})")
    (run_dir / "chat_summary.txt").write_text(
        "\n".join(chat_lines[:80]) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_md}")
    print(f"Wrote {out_json}")
    if png_ok:
        print(f"Wrote {out_png}")
    if diag_ok:
        print(f"Wrote {out_diag_png}")
    print(f"Wrote {run_dir / 'chat_summary.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
