"""Ablation summary: signal subsets + dedup metrics per arm (from stored signals/probs).

Reads outputs/research_selective/*.npz via selective_study machinery by importing
its helpers; writes outputs/tables/table_ablation_research.md.
Primary ablations are computed inside selective_study (feature sets); this script
additionally reports dedup accuracy/Dice per arm-seed from stored dice/probs.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/research_selective")
    args = ap.parse_args()
    base = Path(args.base)
    dedup = None
    df = base / "dedup_flags.npz"
    if df.exists():
        dedup = ~np.load(df)["overlap"]
    lines = ["| Arm | Seed | Test acc (full) | Dedup acc | Test Dice (full) | Dedup Dice |", "|---|---|---|---|---|---|"]
    for arm in ("reliability", "concat", "attention", "cons"):
        for seed in (42, 43, 44):
            p = base / f"{arm}_s{seed}" / "official_test__clean.npz"
            if not p.exists():
                continue
            d = np.load(p)
            probs, labels = d["probs"], d["labels"]
            acc_full = float((probs.argmax(1) == labels).mean())
            dice_full = float(np.mean(d["dice"])) if "dice" in d.files else None
            acc_d = dice_d = None
            if dedup is not None and len(dedup) == len(labels):
                acc_d = float((probs.argmax(1)[dedup] == labels[dedup]).mean())
                if "dice" in d.files:
                    dice_d = float(np.mean(d["dice"][dedup]))
            lines.append(f"| {arm} | {seed} | {acc_full:.4f} | {acc_d} | {dice_full} | {dice_d} |")
    out = Path("outputs/tables/table_dedup_all_arms.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
