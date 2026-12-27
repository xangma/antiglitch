import json
import sys
from pathlib import Path

from scripts import monitor_training


def test_monitor_script_smoke(tmp_path: Path):
    outdir = tmp_path / "monitor_smoke"
    code = (
        "import sys,time;"
        "print('[gen 0001] | loss=12.5 | fit_mean=-12.5 | fit_std=0.22 | sigma=0.003 | dtheta_norm=1.1e-2 | phi_mae=1.4rad');"
        "sys.stdout.flush();"
        "time.sleep(0.05);"
        "print('[gen 0002] | loss=9.1 | fit_mean=-9.1 | fit_std=0.18 | sigma=0.003 | phi_mae=1.2rad');"
        "sys.stdout.flush()"
    )

    rc = monitor_training.main(
        [
            "--outdir",
            str(outdir),
            "--run_name",
            "monitor_smoke",
            "--abort_on_bad",
            "1",
            "--print_every_secs",
            "0.1",
            "--tail_lines",
            "10",
            "--",
            sys.executable,
            "-c",
            code,
        ]
    )
    assert rc == 0

    log_path = outdir / "train.log"
    summary_path = outdir / "monitor_summary.json"
    assert log_path.exists()
    assert summary_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "start_time",
        "cmd",
        "launch_cmd",
        "last_metrics",
        "flat_fit_streak",
        "exit_code",
        "tail_lines",
    ):
        assert key in summary
    assert summary["exit_code"] == 0
    assert int(float(summary["last_metrics"].get("gen", -1))) == 2
