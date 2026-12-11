"""Retraining entry point for the verified multitask protocol (unchanged).

Headline research experiments reuse existing verified checkpoints
(post-hoc selective prediction). This launcher exists for reproducibility:
it forwards to the original config-driven trainer. Executing it retrains
from scratch and requires explicit invocation; it is NOT run by default
in the research phase (see novelty_development/PHASE0_1_2_REPORT.md).

Usage (only if retraining is approved):
  python -m experiments.research.train_proposed --seed 42 --fusion reliability
"""
import subprocess
import sys


def main() -> int:
    print("Retraining is opt-in. Delegating to experiments.run (original protocol).")
    cmd = [sys.executable, "-m", "experiments.run", "--config", "configs/brisc_multitask.yaml"] + sys.argv[1:]
    print(" ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
