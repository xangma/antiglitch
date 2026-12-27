from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antiglitch.cvnn import catalogue

_CLASS_IDS = (0, 1, 2, 3)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Inspect GlitchDataset k_arr label mapping from cached NPZs"
    )
    ap.add_argument("--datadir", type=Path, default=Path("data"))
    ap.add_argument(
        "--cache_prefix",
        type=str,
        default="antiglitch_cvnn_dataset_clean",
    )
    ap.add_argument("--outdir", type=Path, default=Path("reports") / "label_map")
    ap.add_argument("--split", choices=("train", "validation", "calibration", "test"), default="train")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--tr_size", type=int, default=70000)
    ap.add_argument("--te_size", type=int, default=30000)
    ap.add_argument("--outtype", choices=("complex", "polar", "time"), default="complex")
    ap.add_argument("--target_kind", choices=("param5", "full"), default="param5")
    ap.add_argument("--max_examples", type=int, default=5)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dists, glitches, ifos, _, amp = catalogue.get_data(args.datadir)
    train = args.split == "train"
    ds = catalogue.GlitchDataset(
        args.datadir, ifos, glitches, dists, amp, args.tr_size, args.te_size, "cpu",
        split=args.split, target_kind=args.target_kind, outtype=args.outtype,
        cache_prefix=args.cache_prefix, seed=args.seed,
        noise=train, aug_time=train, aug_phase=train,
    )
    cache_path = ds.tc if train else ds.sc
    ids = ds.train_ids if train else ds.test_ids
    k_arr, i_arr = ds.k_raw, ds.i_raw
    name_by_slug = {v: k for k, v in catalogue.label_map.items()}
    slugs = sorted(name_by_slug)
    if not np.array_equal(ids["key"], np.take(slugs, k_arr)) or not np.array_equal(ids["ifo"], i_arr):
        raise ValueError("Cached classes or detectors disagree with the source catalogue")

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    per_k: dict[str, Any] = {}
    counts: dict[str, int] = {}
    examples_per_k: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for k in _CLASS_IDS:
        for j in np.flatnonzero(k_arr == k)[:max(0, args.max_examples)]:
            examples_per_k[k].append({
                "index": int(j), "i_arr": str(i_arr[j]), "ifo": str(ids[j]["ifo"]),
                "key": str(ids[j]["key"]), "num": int(ids[j]["num"]),
                "event_id": str(ds.event_ids[j]), "group_id": str(ds.group_ids[j]),
            })

    for k in _CLASS_IDS:
        idx = np.where(k_arr == k)[0]
        count = int(idx.size)
        counts[str(k)] = count
        i_examples = []
        for v in i_arr[idx][: max(0, int(args.max_examples))]:
            s = str(v)
            if s not in i_examples:
                i_examples.append(s)
        slug = slugs[k]
        per_k[str(k)] = {
            "slug": slug,
            "class_name": name_by_slug.get(slug, "unknown"),
            "count": count,
            "example_i_arr": i_examples,
            "example_ids": examples_per_k.get(k, []),
        }

    payload = {
        "split": args.split,
        "manifest_hash": ds.manifest_hash,
        "cache_path": str(cache_path),
        "k_counts": counts,
        "labels": per_k,
        "notes": [
            "k_arr indices are generated from sorted(label_map.values()) in catalogue.py",
            "Class and detector IDs are checked against the source catalogue",
        ],
    }
    out_path = outdir / "label_map.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Label map from: {cache_path}")
    print("k  slug      class_name              count")
    for k in _CLASS_IDS:
        info = per_k[str(k)]
        print(
            f"{k:<2} {info['slug']:<9} {info['class_name']:<22} {int(info['count']):>6}"
        )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
