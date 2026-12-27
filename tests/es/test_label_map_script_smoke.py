import json
from pathlib import Path

from scripts import inspect_label_map


def test_inspect_label_map_smoke(tmp_path: Path, raw_catalogue):
    outdir = tmp_path / "label_map"
    rc = inspect_label_map.main(
        [
            "--datadir", str(raw_catalogue),
            "--outdir",
            str(outdir),
            "--split",
            "train",
            "--seed",
            "0",
            "--tr_size",
            "70000",
            "--te_size",
            "30000",
            "--target_kind",
            "param5",
            "--outtype",
            "complex",
            "--max_examples",
            "2",
        ]
    )
    assert rc == 0
    path = outdir / "label_map.json"
    assert path.exists()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["manifest_hash"]
    assert Path(payload["cache_path"]).exists()
    assert len(payload["labels"]["0"]["example_ids"]) == 2
    assert "labels" in payload
    assert "k_counts" in payload
    for k in ("0", "1", "2", "3"):
        assert k in payload["labels"]
        assert "count" in payload["labels"][k]
        assert "class_name" in payload["labels"][k]


def test_data_audit_defaults_to_validation(tmp_path, raw_catalogue):
    from scripts import audit_catalogue

    outdir = tmp_path / "audit"
    assert audit_catalogue.main([
        "--datadir", str(raw_catalogue), "--outdir", str(outdir),
        "--num_plots", "0", "--tiny",
    ]) == 0
    summary = json.loads((outdir / "summary.json").read_text())
    assert "validation" in summary["cache_paths"]
    checks = summary["checks"]
    assert checks["split_leakage"]["evidence"]["group_overlap"] == 0
    assert checks["physical_roundtrip"]["evidence"]["whitened_template"] < 1e-4
    assert checks["physical_roundtrip"]["verdict"] == "PASS"
