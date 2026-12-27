"""
Launch and monitor long ES runs with lightweight log parsing.

Example (v1.2 CUDA + W&B):
conda run -n pt python scripts/monitor_training.py \
  --env pt \
  --run_name v1_2_sigma003_seed123 \
  --abort_on_bad 1 \
  --max_loss_total 100000 \
  --max_consecutive_flat_fit 5 \
  --print_every_secs 2 \
  -- \
  python scripts/eggroll_es_cvnn.py \
    --device cuda --require_device cuda \
    --preset subtraction_prod \
    --noise_scale 0.003 \
    --eval_batches_per_member 4 \
    --generations 30 \
    --population_size 64 \
    --train_batch_size 16 \
    --num_workers 2 \
    --seed 123 \
    --log_backend wandb \
    --wandb_project antiglitch \
    --wandb_mode online \
    --run_name v1_2_sigma003_seed123 \
    --log_examples 2
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GEN_RE = re.compile(r"\[gen\s+(\d+)\]", re.IGNORECASE)
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^|]+)")
FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
NONFINITE_RE = re.compile(r"\b(non[- ]?finite|nan|[+-]?inf)\b", re.IGNORECASE)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ES command with live monitoring")
    ap.add_argument("--env", type=str, default=None, help="Conda env name for child process.")
    ap.add_argument("--cmd", type=str, default=None, help="Command string to execute.")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--abort_on_bad", type=int, choices=[0, 1], default=0)
    ap.add_argument("--max_loss_total", type=float, default=1e6)
    ap.add_argument("--max_nonfinite_frac", type=float, default=0.0)
    ap.add_argument("--min_fit_std", type=float, default=1e-9)
    ap.add_argument("--max_consecutive_flat_fit", type=int, default=5)
    ap.add_argument("--print_every_secs", type=float, default=2.0)
    ap.add_argument("--tail_lines", type=int, default=50)
    ap.add_argument("command", nargs=argparse.REMAINDER, help="Use -- <cmd ...>")
    return ap.parse_args(argv)


def _safe_run_name(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return out or "run"


def _default_run_name() -> str:
    return f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"


def _resolve_outdir(args: argparse.Namespace) -> Path:
    run_name = _safe_run_name(args.run_name or _default_run_name())
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.outdir is not None:
        return Path(args.outdir)
    return PROJECT_ROOT / "reports" / "runs" / f"{ts}_{run_name}"


def _command_from_args(args: argparse.Namespace) -> list[str]:
    if args.cmd:
        return shlex.split(str(args.cmd), posix=False)
    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    return cmd


def _looks_like_conda_run(cmd: list[str]) -> bool:
    if len(cmd) < 4:
        return False
    return cmd[0].lower() == "conda" and cmd[1].lower() == "run" and cmd[2] == "-n"


def _wrap_with_conda(cmd: list[str], env_name: str | None) -> tuple[list[str], str | None]:
    if not env_name:
        return cmd, None
    if _looks_like_conda_run(cmd):
        return cmd, env_name
    active = os.environ.get("CONDA_DEFAULT_ENV", "").strip()
    if active and active == env_name:
        return cmd, env_name
    return ["conda", "run", "-n", env_name, *cmd], env_name


def _extract_float(text: str) -> float | None:
    m = FLOAT_RE.search(str(text))
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def _parse_metrics(line: str) -> dict[str, float]:
    out: dict[str, float] = {}
    gen_match = GEN_RE.search(line)
    if gen_match:
        out["gen"] = float(int(gen_match.group(1)))
    for key, raw_val in KV_RE.findall(line):
        val = _extract_float(raw_val)
        if val is None:
            continue
        k = key.strip()
        out[k] = val
        if k == "loss":
            out["loss_total"] = val
        elif k == "phi_mae":
            out["phi_mae_rad"] = val
        elif k == "phi_rmse":
            out["phi_rmse_rad"] = val
    return out


def _monitor_payload(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "start_time": state["start_time"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "run_name": state["run_name"],
        "cmd": state["cmd"],
        "launch_cmd": state["launch_cmd"],
        "env": state["env"],
        "outdir": state["outdir"],
        "last_metrics": dict(state["last_metrics"]),
        "flat_fit_streak": int(state["flat_fit_streak"]),
        "nonfinite_detected": bool(state["nonfinite_detected"]),
        "nonfinite_hits": int(state["nonfinite_hits"]),
        "abort_triggered": bool(state["abort_triggered"]),
        "abort_reason": state.get("abort_reason"),
        "exit_code": state.get("exit_code"),
        "tail_lines": list(state["tail_lines"]),
    }


def _check_abort(state: dict[str, Any], args: argparse.Namespace) -> str | None:
    if not bool(args.abort_on_bad):
        return None
    metrics = state["last_metrics"]
    loss = metrics.get("loss_total")
    if isinstance(loss, (int, float)) and float(loss) > float(args.max_loss_total):
        return f"loss_total_exceeded:{loss}"
    if state["nonfinite_detected"]:
        return "nonfinite_detected"
    for key in ("frac_nonfinite_h", "frac_nonfinite_resid", "frac_nonfinite_psd"):
        val = metrics.get(key)
        if isinstance(val, (int, float)) and float(val) > float(args.max_nonfinite_frac):
            return f"{key}_exceeded:{val}"
    if int(state["flat_fit_streak"]) > int(args.max_consecutive_flat_fit):
        return f"flat_fit_streak_exceeded:{state['flat_fit_streak']}"
    return None


def _print_dashboard(state: dict[str, Any]) -> None:
    m = state["last_metrics"]
    gen = int(m.get("gen", -1)) if "gen" in m else -1
    loss = m.get("loss_total", m.get("loss"))
    fit_std = m.get("fit_std")
    sigma = m.get("sigma")
    phi = m.get("phi_mae_rad", m.get("phi_mae"))
    k1 = m.get("residual_energy_psd_k1")
    worst = m.get("residual_energy_psd_worstclass")
    nonk = m.get("residual_energy_psd_nonkoi_max")
    print(
        "[monitor] "
        f"gen={gen} loss={loss} fit_std={fit_std} sigma={sigma} "
        f"phi_mae={phi} flat_fit_streak={state['flat_fit_streak']}"
    )
    if k1 is not None or worst is not None or nonk is not None:
        print(
            "[monitor] "
            f"residual_k1={k1} residual_worst={worst} residual_nonkoi_max={nonk}"
        )
    if state["nonfinite_detected"]:
        print(f"[monitor] nonfinite_hits={state['nonfinite_hits']}")


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cmd = _command_from_args(args)
    if not cmd:
        raise SystemExit("No command provided. Use --cmd or -- <cmd ...>.")

    run_name = _safe_run_name(args.run_name or _default_run_name())
    outdir = _resolve_outdir(args)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train.log"
    summary_path = outdir / "monitor_summary.json"

    launch_cmd, env_name = _wrap_with_conda(cmd, args.env)
    print(f"[monitor] outdir={outdir}")
    print(f"[monitor] cmd={' '.join(cmd)}")
    print(f"[monitor] launch_cmd={' '.join(launch_cmd)}")

    state: dict[str, Any] = {
        "start_time": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "cmd": cmd,
        "launch_cmd": launch_cmd,
        "env": env_name,
        "outdir": str(outdir),
        "last_metrics": {},
        "flat_fit_streak": 0,
        "nonfinite_detected": False,
        "nonfinite_hits": 0,
        "abort_triggered": False,
        "abort_reason": None,
        "exit_code": None,
        "tail_lines": deque(maxlen=max(1, int(args.tail_lines))),
    }

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(
        launch_cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        universal_newlines=True,
        creationflags=creationflags,
    )

    q: queue.Queue[Any] = queue.Queue()
    eof = object()

    def _reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(eof)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    next_print = time.time() + max(0.1, float(args.print_every_secs))
    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as lf:
            done = False
            while not done:
                try:
                    item = q.get(timeout=0.2)
                except queue.Empty:
                    item = None

                if item is eof:
                    done = True
                elif isinstance(item, str):
                    line = item
                    lf.write(line)
                    lf.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    state["tail_lines"].append(line.rstrip("\n"))

                    metrics = _parse_metrics(line)
                    if metrics:
                        state["last_metrics"].update(metrics)
                        fit_std = metrics.get("fit_std")
                        if isinstance(fit_std, (int, float)):
                            if float(fit_std) <= float(args.min_fit_std):
                                state["flat_fit_streak"] += 1
                            else:
                                state["flat_fit_streak"] = 0

                    if NONFINITE_RE.search(line):
                        state["nonfinite_detected"] = True
                        state["nonfinite_hits"] += 1

                    reason = _check_abort(state, args)
                    if reason and proc.poll() is None:
                        state["abort_triggered"] = True
                        state["abort_reason"] = reason
                        print(f"[monitor] abort triggered: {reason}")
                        _terminate_process(proc)

                now = time.time()
                if now >= next_print:
                    _print_dashboard(state)
                    summary_path.write_text(
                        json.dumps(_monitor_payload(state), indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    next_print = now + max(0.1, float(args.print_every_secs))

            proc.wait(timeout=30)
    except KeyboardInterrupt:
        state["abort_triggered"] = True
        state["abort_reason"] = "keyboard_interrupt"
        print("[monitor] keyboard interrupt, terminating child...")
        _terminate_process(proc)
    finally:
        state["exit_code"] = int(proc.poll() if proc.poll() is not None else 1)
        summary_path.write_text(
            json.dumps(_monitor_payload(state), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    code = int(state["exit_code"])
    print(f"[monitor] exit_code={code} summary={summary_path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
