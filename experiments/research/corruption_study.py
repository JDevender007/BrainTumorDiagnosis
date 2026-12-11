"""Calibration under corruption (from evaluate_proposed stored probs).

Temperature fitted on validation-clean pseudo-logits (log probs) per seed;
ECE/Brier reported clean vs each corruption, before/after scaling.
Outputs outputs/research_selective/corruption_calibration.json
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

from evaluation.research.calibration import adaptive_ece, classwise_ece
from evaluation.uncertainty import fit_temperature
from metrics.metrics import compute_brier, compute_ece

ARMS = ["reliability", "concat", "attention", "cons"]
SEEDS = [42, 43, 44]
CONDS = ["clean", "gaussian_noise", "gaussian_blur", "motion_blur", "contrast", "brightness", "pixelate"]


def load(base, arm, seed, split, cond):
    p = base / f"{arm}_s{seed}" / f"{split}__{cond}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["probs"], d["labels"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/research_selective")
    ap.add_argument("--out", default="outputs/research_selective/corruption_calibration.json")
    args = ap.parse_args()
    base = Path(args.base)
    results = {}
    for arm in ARMS:
        results[arm] = {}
        for seed in SEEDS:
            vc = load(base, arm, seed, "val", "clean")
            if vc is None:
                continue
            pseudo = np.log(np.clip(vc[0], 1e-9, 1))
            T = fit_temperature(pseudo, vc[1], device="cpu")
            entry = {"temperature": float(T), "val": {}, "test": {}}
            for split in ("val", "official_test"):
                for cond in CONDS:
                    got = load(base, arm, seed, split, cond)
                    if got is None:
                        continue
                    probs, labels = got
                    z = pseudo if False else np.log(np.clip(probs, 1e-9, 1))
                    zs = z / max(T, 1e-6); zs = zs - zs.max(1, keepdims=True)
                    e = np.exp(zs); pt = e / e.sum(1, keepdims=True)
                    key = f"s{seed}:{cond}"
                    entry["val" if split == "val" else "test"][key] = {
                        "acc": float((probs.argmax(1) == labels).mean()),
                        "ece": compute_ece(probs, labels), "ece_temp": compute_ece(pt, labels),
                        "adaptive_ece": adaptive_ece(probs, labels), "classwise_ece": classwise_ece(probs, labels),
                        "brier": compute_brier(probs, labels),
                    }
            results[arm][f"s{seed}"] = entry
            print(f"{arm} s{seed} T={T:.3f} done", flush=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
