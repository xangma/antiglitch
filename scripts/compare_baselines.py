from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare two baseline artifact folders")
    ap.add_argument("--a", type=Path, required=True, help="Baseline folder A")
    ap.add_argument("--b", type=Path, required=True, help="Baseline folder B")
    ap.add_argument("--outdir", type=Path, default=None, help="Output folder (default: --b)")
    ap.add_argument("--format", choices=("text", "json"), default="text")
    return ap.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing required file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse JSON at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected object JSON at {path}, got {type(data).__name__}")
    return data


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _pct_delta(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)) or abs(a) < 1e-12:
        return float("nan")
    return (b - a) / a * 100.0


def _worstclass(test_eval: dict[str, Any]) -> float:
    vals = [_as_float(test_eval.get(f"residual_energy_psd_k{k}")) for k in (0, 1, 2, 3)]
    vals = [v for v in vals if math.isfinite(v)]
    return max(vals) if vals else float("nan")


def _per_class_nan_invalid_reason(test_eval: dict[str, Any]) -> str:
    bad: list[str] = []
    for k in (0, 1, 2, 3):
        nk = _as_float(test_eval.get(f"n_k{k}"))
        vk = _as_float(test_eval.get(f"residual_energy_psd_k{k}"))
        if math.isfinite(nk) and nk > 0 and not math.isfinite(vk):
            bad.append(f"k{k}")
    if not bad:
        return ""
    return f"eval_metric_nan_in_per_class:{','.join(bad)}"


def _load_run(run_dir: Path) -> dict[str, Any]:
    metrics = _load_json(run_dir / "metrics.json")
    cfg = _load_json(run_dir / "config_resolved.json")
    env = _load_json(run_dir / "env.json")
    test_eval = metrics.get("test_eval")
    if not isinstance(test_eval, dict):
        raise ValueError(f"{run_dir / 'metrics.json'} missing object key 'test_eval'")
    if "residual_energy_psd_worstclass" not in test_eval:
        test_eval = dict(test_eval)
        test_eval["residual_energy_psd_worstclass"] = _worstclass(test_eval)
    nan_reason = _per_class_nan_invalid_reason(test_eval)
    if nan_reason:
        test_eval = dict(test_eval)
        base_reason = str(test_eval.get("invalid_reason", "")).strip()
        test_eval["invalid_reason"] = (
            f"{base_reason}; {nan_reason}".strip("; ").strip()
        )
        test_eval["eval_metric_nan_in_per_class"] = 1
    derived = cfg.get("derived", {}) if isinstance(cfg.get("derived"), dict) else {}
    return {
        "metrics": metrics,
        "config": cfg,
        "env": env,
        "test_eval": test_eval,
        "requested_device": env.get("requested_device", derived.get("requested_device")),
        "effective_device": env.get("effective_device", derived.get("effective_device")),
        "cuda_diagnostics": env.get("cuda_diagnostics", {}),
        "ids_hash": str(test_eval.get("ids_hash", "")),
    }


def _metric_diff(a_test: dict[str, Any], b_test: dict[str, Any], key: str) -> dict[str, Any]:
    a = _as_float(a_test.get(key))
    b = _as_float(b_test.get(key))
    return {"a": a, "b": b, "delta_b_minus_a": b - a, "pct_delta_b_minus_a": _pct_delta(a, b)}


def _config_diffs(a_cfg: dict[str, Any], b_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    a_es = a_cfg.get("es_config", {})
    b_es = b_cfg.get("es_config", {})
    if not isinstance(a_es, dict) or not isinstance(b_es, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(a_es.keys()) | set(b_es.keys())):
        va = a_es.get(key)
        vb = b_es.get(key)
        if va != vb:
            out[key] = {"a": va, "b": vb}
    return out


def _arg_diffs(a_cfg: dict[str, Any], b_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    a_args = a_cfg.get("args", {})
    b_args = b_cfg.get("args", {})
    if not isinstance(a_args, dict) or not isinstance(b_args, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(a_args.keys()) | set(b_args.keys())):
        va = a_args.get(key)
        vb = b_args.get(key)
        if va != vb:
            out[key] = {"a": va, "b": vb}
    return out


def _render_text(payload: dict[str, Any]) -> str:
    lines = [
        "Baseline Comparison",
        "",
        f"A: {payload['run_a']['path']}",
        f"B: {payload['run_b']['path']}",
        f"A git: {payload['run_a']['git_commit']} (dirty={payload['run_a']['git_dirty']})",
        f"B git: {payload['run_b']['git_commit']} (dirty={payload['run_b']['git_dirty']})",
        f"A device: requested={payload['run_a']['requested_device']} effective={payload['run_a']['effective_device']}",
        f"B device: requested={payload['run_b']['requested_device']} effective={payload['run_b']['effective_device']}",
        f"A ids_hash: {payload['run_a']['ids_hash']}",
        f"B ids_hash: {payload['run_b']['ids_hash']}",
        "",
        "Metric deltas (B - A):",
    ]
    a_cuda = payload["run_a"].get("cuda_diagnostics", {})
    b_cuda = payload["run_b"].get("cuda_diagnostics", {})
    if isinstance(a_cuda, dict) and a_cuda:
        lines.append(
            f"- A cuda: available={a_cuda.get('torch_cuda_is_available')} cuda={a_cuda.get('torch_version_cuda')} count={a_cuda.get('cuda_device_count')} names={a_cuda.get('cuda_device_names')}"
        )
    if isinstance(b_cuda, dict) and b_cuda:
        lines.append(
            f"- B cuda: available={b_cuda.get('torch_cuda_is_available')} cuda={b_cuda.get('torch_version_cuda')} count={b_cuda.get('cuda_device_count')} names={b_cuda.get('cuda_device_names')}"
        )
    if (isinstance(a_cuda, dict) and a_cuda) or (isinstance(b_cuda, dict) and b_cuda):
        lines.append("")
    for key, row in payload["metrics"].items():
        lines.append(
            f"- {key}: A={row['a']} B={row['b']} "
            f"delta={row['delta_b_minus_a']} pct={row['pct_delta_b_minus_a']}"
        )
    lines += [
        "",
        f"A invalid_reason: {payload['status']['a_invalid_reason']}",
        f"B invalid_reason: {payload['status']['b_invalid_reason']}",
        f"A used_fallback_metrics: {payload['status']['a_used_fallback_metrics']}",
        f"B used_fallback_metrics: {payload['status']['b_used_fallback_metrics']}",
    ]
    if payload["status"].get("a_eval_metric_nan_in_per_class"):
        lines.append("- A warning: per-class residual has NaN for class(es) with n_k>0")
    if payload["status"].get("b_eval_metric_nan_in_per_class"):
        lines.append("- B warning: per-class residual has NaN for class(es) with n_k>0")
    lines += ["", "Config differences:"]
    cfg_diff = payload.get("config_differences", {})
    if not cfg_diff:
        lines.append("- (none)")
    else:
        for key, row in cfg_diff.items():
            lines.append(f"- {key}: A={row['a']} B={row['b']}")
    lines += ["", "CLI arg differences:"]
    arg_diff = payload.get("arg_differences", {})
    if not arg_diff:
        lines.append("- (none)")
    else:
        for key, row in arg_diff.items():
            lines.append(f"- {key}: A={row['a']} B={row['b']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    outdir = args.outdir or args.b
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        run_a = _load_run(args.a)
        run_b = _load_run(args.b)
    except Exception as exc:
        print(f"[compare_baselines] {exc}", file=sys.stderr)
        return 1

    keys = [
        "residual_energy_psd",
        "residual_energy_psd_k0",
        "residual_energy_psd_k1",
        "residual_energy_psd_k2",
        "residual_energy_psd_k3",
        "residual_energy_psd_worstclass",
        "phi_circ_mae_rad",
        "comp2_energy_ratio",
        "comp2_energy_ratio_k1",
        "comp2_log_amp_mean",
        "comp2_log_amp_mean_k1",
        "comp2_penalty_term_mean",
        "basis_coeff_l1_mean",
        "basis_energy_weighted_mean",
        "basis_active_frac",
        "basis_coeff_l1_mean_k0",
        "basis_coeff_l1_mean_k1",
        "basis_coeff_l1_mean_k2",
        "basis_coeff_l1_mean_k3",
        "basis_energy_weighted_mean_k0",
        "basis_energy_weighted_mean_k1",
        "basis_energy_weighted_mean_k2",
        "basis_energy_weighted_mean_k3",
        "basis_active_frac_k0",
        "basis_active_frac_k1",
        "basis_active_frac_k2",
        "basis_active_frac_k3",
        "frac_nonfinite_h",
        "frac_nonfinite_resid",
        "frac_nonfinite_psd",
    ]
    metrics = {
        key: _metric_diff(run_a["test_eval"], run_b["test_eval"], key) for key in keys
    }
    payload = {
        "run_a": {
            "path": str(args.a),
            "git_commit": run_a["env"].get("git_commit", "unknown"),
            "git_dirty": bool(run_a["env"].get("git_dirty", False)),
            "requested_device": run_a.get("requested_device"),
            "effective_device": run_a.get("effective_device"),
            "cuda_diagnostics": run_a.get("cuda_diagnostics", {}),
            "ids_hash": run_a.get("ids_hash", ""),
        },
        "run_b": {
            "path": str(args.b),
            "git_commit": run_b["env"].get("git_commit", "unknown"),
            "git_dirty": bool(run_b["env"].get("git_dirty", False)),
            "requested_device": run_b.get("requested_device"),
            "effective_device": run_b.get("effective_device"),
            "cuda_diagnostics": run_b.get("cuda_diagnostics", {}),
            "ids_hash": run_b.get("ids_hash", ""),
        },
        "metrics": metrics,
        "status": {
            "a_invalid_reason": str(run_a["test_eval"].get("invalid_reason", "")),
            "b_invalid_reason": str(run_b["test_eval"].get("invalid_reason", "")),
            "a_used_fallback_metrics": int(run_a["test_eval"].get("used_fallback_metrics", 0)),
            "b_used_fallback_metrics": int(run_b["test_eval"].get("used_fallback_metrics", 0)),
            "a_eval_metric_nan_in_per_class": int(
                run_a["test_eval"].get("eval_metric_nan_in_per_class", 0)
            ),
            "b_eval_metric_nan_in_per_class": int(
                run_b["test_eval"].get("eval_metric_nan_in_per_class", 0)
            ),
        },
        "config_differences": _config_diffs(run_a["config"], run_b["config"]),
        "arg_differences": _arg_diffs(run_a["config"], run_b["config"]),
    }
    (outdir / "compare_baselines.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    text = _render_text(payload)
    (outdir / "compare_baselines.txt").write_text(text, encoding="utf-8")
    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
