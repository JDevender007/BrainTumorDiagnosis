"""Stop the whole training queue as soon as one run finishes, then evaluate it.

Use case: "let seed 43 finish, then stop everything so I can shut the machine
down."  Training checkpoints every epoch, so every other run that is killed
mid-epoch simply resumes later from ``checkpoint_last.pt``.

What it does, in order:

1. polls every few seconds for ``<run-dir>/training_result.json`` (written only
   after the last epoch completes) -- nothing is interrupted before that;
2. kills the supervisor *tree* (``taskkill /T``), which also kills every
   concurrent trainer and prevents a freed slot from starting a new run;
3. runs the one-shot TEST evaluation of the finished run on an otherwise idle
   GPU, so the seed's number exists rather than being thrown away;
4. prints the metrics and exits 0.

Nothing is deleted and no checkpoint is touched.

Usage:
    python -X utf8 scripts/stop_after_run.py \
        --run results/phase3/runs/tamnet_clean_s43+iaug+pnorm \
        --supervisor-pid 36812
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLL_SECONDS = 5


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def pids_matching(fragment: str) -> list[int]:
    """PIDs of python processes whose command line contains *fragment*."""
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*{fragment}*' }} | "
        "Select-Object -ExpandProperty ProcessId"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True, text=True,
    )
    mine = os.getpid()
    return [int(x) for x in out.stdout.split() if x.strip().isdigit() and int(x) != mine]


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)


def stop_everything(supervisor_pid: int | None) -> None:
    targets = set()
    if supervisor_pid is not None:
        targets.add(supervisor_pid)
    targets.update(pids_matching("run_until_deadline.py"))
    for pid in sorted(targets):
        log(f"stopping supervisor tree PID {pid}")
        kill_tree(pid)

    # Safety net: any trainer still alive (e.g. supervisor already gone).
    for _ in range(12):
        stragglers = pids_matching("phase3_train.py")
        if not stragglers:
            break
        for pid in stragglers:
            log(f"stopping leftover trainer PID {pid}")
            kill_tree(pid)
        time.sleep(2)

    remaining = pids_matching("phase3_train.py") or pids_matching("run_until_deadline.py")
    log("all training processes stopped" if not remaining else f"still alive: {remaining}")


def main() -> int:
    ap = argparse.ArgumentParser(description="stop the queue once a run finishes, then evaluate it")
    ap.add_argument("--run", required=True, help="run directory to wait for (relative to repo root)")
    ap.add_argument("--supervisor-pid", type=int, default=None, help="PID of run_until_deadline.py")
    ap.add_argument("--timeout-min", type=float, default=180.0, help="give up after this long")
    ap.add_argument("--no-eval", action="store_true", help="stop without running the TEST evaluation")
    args = ap.parse_args()

    run_dir = (ROOT / args.run).resolve()
    marker = run_dir / "training_result.json"
    if not run_dir.exists():
        log(f"run directory not found: {run_dir}")
        return 2

    log(f"watching {run_dir.name} for training_result.json")
    log(f"will stop the queue afterwards{' (no eval)' if args.no_eval else ' and run its TEST eval'}")

    deadline = time.time() + args.timeout_min * 60
    while not marker.exists():
        if time.time() > deadline:
            log(f"timed out after {args.timeout_min:.0f} min - nothing was stopped")
            return 1
        time.sleep(POLL_SECONDS)

    result = json.loads(marker.read_text(encoding="utf-8"))
    log(
        "training finished: {:.2f} h, best val F1 {:.4f} @ epoch {}".format(
            result.get("duration_s", 0) / 3600,
            result.get("best_val_f1_weighted", float("nan")),
            result.get("best_epoch"),
        )
    )

    stop_everything(args.supervisor_pid)

    if args.no_eval:
        log("done - queue stopped, no evaluation requested")
        return 0

    log("running the one-shot TEST evaluation on the now-idle GPU")
    rc = subprocess.run(
        [
            sys.executable, "-X", "utf8", "scripts/phase3_evaluate.py",
            "--run-dir", str(run_dir.relative_to(ROOT)),
            "--split", "test",
            "--dataset", "internal",
            "--batch-size", "16",
            "--num-workers", "0",
        ],
        cwd=ROOT,
    ).returncode
    if rc != 0:
        log(f"evaluation failed (exit {rc}); the checkpoint is intact, re-run it manually")
        return 1

    metrics = run_dir / "eval_internal_test" / "metrics.json"
    if metrics.exists():
        m = json.loads(metrics.read_text(encoding="utf-8"))
        log(
            "TEST accuracy {:.4f} | macro-F1 {:.4f} | weighted-F1 {:.4f}".format(
                m["accuracy"], m["macro_f1"], m["weighted_f1"]
            )
        )
    log("all done - safe to shut the machine down")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
