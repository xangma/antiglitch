from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Summarize and rank flag sweep results")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--path", type=Path, default=None)
    ap.add_argument("--primary", type=str, default="residual_energy_psd")
    ap.add_argument("--secondary", type=str, default=None)
    ap.add_argument("--tertiary", type=str, default=None)
    ap.add_argument("--min_fit_std", type=float, default=1e-12)
    ap.add_argument("--allow_nonfinite", action="store_true")
    ap.add_argument("--top_k", type=int, default=8)
    return ap.parse_args(argv)


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.path is None:
        outdir = args.outdir or (Path("reports") / "flag_sweep")
        agg = outdir / "results_agg.csv"
        if agg.exists():
            return agg, outdir
        return outdir / "results.csv", outdir
    src = args.path
    outdir = args.outdir or src.parent
    return src, outdir


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of row dicts")
        return [dict(r) for r in data]
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _to_float(row: dict[str, Any], key: str) -> float:
    v = row.get(key, math.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _augment_worstclass_columns(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = set(rows[0].keys())
    raw_cols = [c for c in cols if re.fullmatch(r"residual_energy_psd_k[0-3]", c)]
    mean_cols = [c for c in cols if re.fullmatch(r"residual_energy_psd_k[0-3]_mean", c)]
    for row in rows:
        if raw_cols:
            vals = [_to_float(row, c) for c in raw_cols]
            vals = [v for v in vals if math.isfinite(v)]
            row["residual_energy_psd_worstclass"] = max(vals) if vals else math.nan
        if mean_cols:
            vals = [_to_float(row, c) for c in mean_cols]
            vals = [v for v in vals if math.isfinite(v)]
            row["residual_energy_psd_worstclass_mean"] = max(vals) if vals else math.nan


def _to_int01(v: Any) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _resolve_metric_name(requested: str, cols: set[str]) -> str:
    if requested in cols:
        return requested
    if f"{requested}_mean" in cols:
        return f"{requested}_mean"
    if requested.endswith("_mean") and requested[:-5] in cols:
        return requested[:-5]
    raise ValueError(f"Ranking metric '{requested}' not found in input columns")


def _fit_std_key(cols: set[str]) -> str | None:
    if "fit_std_mean" in cols:
        return "fit_std_mean"
    if "fit_std" in cols:
        return "fit_std"
    return None


def _filter_rows(
    rows: list[dict[str, Any]],
    rank_cols: list[str],
    min_fit_std: float,
    require_finite: bool,
) -> tuple[list[dict[str, Any]], bool]:
    cols = set(rows[0].keys()) if rows else set()
    fit_col = _fit_std_key(cols)
    kept = []
    for row in rows:
        if fit_col:
            fit_std = _to_float(row, fit_col)
            if not math.isfinite(fit_std) or fit_std <= min_fit_std:
                continue
        if require_finite and any(not math.isfinite(_to_float(row, col)) for col in rank_cols):
            continue
        kept.append(row)

    fallback_used = False
    if kept:
        return kept, fallback_used

    # Tiny sweeps can be fitness-degenerate; relax fit_std filter as fallback.
    for row in rows:
        if require_finite and any(not math.isfinite(_to_float(row, col)) for col in rank_cols):
            continue
        kept.append(row)
    fallback_used = bool(kept)
    return kept, fallback_used


def _rank_rows(rows: list[dict[str, Any]], rank_cols: list[str]) -> list[dict[str, Any]]:
    ranked = sorted(rows, key=lambda r: tuple(_to_float(r, c) for c in rank_cols))
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ranked, start=1):
        rr = dict(row)
        rr["rank"] = i
        out.append(rr)
    return out


def _format_row(row: dict[str, Any], rank_cols: list[str]) -> str:
    bits = [
        f"#{int(row['rank']):02d}",
        f"phi={row.get('phi_head')}",
        f"two={row.get('two_component', 0)}",
        f"g2={row.get('comp2_gating', 'none')}",
        f"resid={row.get('use_physics_residual')}",
        f"w={row.get('residual_weighting')}",
        f"lambda={row.get('lambda_resid')}",
    ]
    for col in rank_cols:
        v = _to_float(row, col)
        bits.append(f"{col}={v:.6g}")
    return " | ".join(bits)


def _best_row(rows: list[dict[str, Any]], rank_cols: list[str]) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(rows, key=lambda r: tuple(_to_float(r, c) for c in rank_cols))


def _best_by_metric(rows: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    if not rows:
        return None
    cand = [(r, _to_float(r, metric)) for r in rows]
    cand = [(r, v) for r, v in cand if math.isfinite(v)]
    if not cand:
        return None
    cand.sort(key=lambda rv: rv[1])
    return cand[0][0]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    src_path, outdir = _resolve_paths(args)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(src_path)
    _augment_worstclass_columns(rows)
    cols = set(rows[0].keys()) if rows else set()
    rank_cols = [_resolve_metric_name(c, cols) for c in (args.primary, args.secondary, args.tertiary) if c]
    filtered, fallback_used = _filter_rows(
        rows,
        rank_cols=rank_cols,
        min_fit_std=args.min_fit_std,
        require_finite=not args.allow_nonfinite,
    )
    if not filtered:
        print("No rows left after filtering; nothing to rank.")
        return 1

    ranked = _rank_rows(filtered, rank_cols)

    ranked_path = outdir / "ranked.csv"
    summary_path = outdir / "summary.txt"
    cols = ["rank"] + [c for c in ranked[0].keys() if c != "rank"]
    with ranked_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(ranked)

    top = ranked[0]
    lines = []
    lines.append(f"Input: {src_path}")
    lines.append(f"Rows total={len(rows)} ranked={len(ranked)}")
    lines.append(f"Rank metrics: {', '.join(rank_cols)}")
    if fallback_used:
        lines.append("Filter fallback used: fit_std threshold relaxed due empty set.")
    lines.append(
        "Recommended: "
        f"phi_head={top.get('phi_head')} "
        f"two_component={top.get('two_component', 0)} "
        f"comp2_gating={top.get('comp2_gating', 'none')} "
        f"use_physics_residual={top.get('use_physics_residual')} "
        f"residual_weighting={top.get('residual_weighting')} "
        f"lambda_resid={top.get('lambda_resid')}"
    )
    worst_metric = "residual_energy_psd_worstclass_mean" if "residual_energy_psd_worstclass_mean" in cols else (
        "residual_energy_psd_worstclass" if "residual_energy_psd_worstclass" in cols else None
    )
    if worst_metric:
        best_worst = _best_by_metric(ranked, worst_metric)
        if best_worst is not None:
            lines.append(
                "Best worstclass residual config: "
                f"phi_head={best_worst.get('phi_head')} "
                f"two_component={best_worst.get('two_component', 0)} "
                f"comp2_gating={best_worst.get('comp2_gating', 'none')} "
                f"use_physics_residual={best_worst.get('use_physics_residual')} "
                f"residual_weighting={best_worst.get('residual_weighting')} "
                f"lambda_resid={best_worst.get('lambda_resid')} "
                f"{worst_metric}={_to_float(best_worst, worst_metric):.6g}"
            )
    non_res = [r for r in ranked if _to_int01(r.get("use_physics_residual")) == 0]
    best_non_res = _best_row(non_res, rank_cols)
    if best_non_res:
        lines.append(
            "Best use_physics_residual=0: "
            f"phi_head={best_non_res.get('phi_head')} "
            f"two_component={best_non_res.get('two_component', 0)} "
            f"comp2_gating={best_non_res.get('comp2_gating', 'none')} "
            f"residual_weighting={best_non_res.get('residual_weighting')} "
            f"lambda_resid={best_non_res.get('lambda_resid')}"
        )
    else:
        lines.append("Best use_physics_residual=0: N/A")

    res = [r for r in ranked if _to_int01(r.get("use_physics_residual")) == 1]
    best_res = _best_row(res, rank_cols)
    if best_res:
        lines.append(
            "Best use_physics_residual=1: "
            f"phi_head={best_res.get('phi_head')} "
            f"two_component={best_res.get('two_component', 0)} "
            f"comp2_gating={best_res.get('comp2_gating', 'none')} "
            f"residual_weighting={best_res.get('residual_weighting')} "
            f"lambda_resid={best_res.get('lambda_resid')}"
        )
    else:
        lines.append("Best use_physics_residual=1: N/A")

    if res:
        lines.append("Best lambda_resid per residual_weighting:")
        for w in sorted({str(r.get("residual_weighting")) for r in res}):
            rows_w = [r for r in res if str(r.get("residual_weighting")) == w]
            best_w = _best_row(rows_w, rank_cols)
            if best_w is not None:
                lines.append(
                    f"- {w}: lambda_resid={best_w.get('lambda_resid')} "
                    f"phi_head={best_w.get('phi_head')} "
                    f"two_component={best_w.get('two_component', 0)} "
                    f"comp2_gating={best_w.get('comp2_gating', 'none')}"
                )
    per_class_cols = []
    for k in range(4):
        key = f"residual_energy_psd_k{k}_mean" if f"residual_energy_psd_k{k}_mean" in cols else (
            f"residual_energy_psd_k{k}" if f"residual_energy_psd_k{k}" in cols else None
        )
        if key:
            per_class_cols.append((k, key))
    if per_class_cols:
        lines.append("Per-class best residual configs:")
        for k, metric in per_class_cols:
            best_k = _best_by_metric(ranked, metric)
            if best_k is not None:
                lines.append(
                    f"- k{k}: phi_head={best_k.get('phi_head')} "
                    f"two_component={best_k.get('two_component', 0)} "
                    f"comp2_gating={best_k.get('comp2_gating', 'none')} "
                    f"use_physics_residual={best_k.get('use_physics_residual')} "
                    f"residual_weighting={best_k.get('residual_weighting')} "
                    f"lambda_resid={best_k.get('lambda_resid')} "
                    f"{metric}={_to_float(best_k, metric):.6g}"
                )
    lines.append("")
    lines.append("Top rows:")
    for row in ranked[: max(1, args.top_k)]:
        lines.append(_format_row(row, rank_cols))
    summary_text = "\n".join(lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")

    print(summary_text, end="")
    print(f"Wrote {ranked_path} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
