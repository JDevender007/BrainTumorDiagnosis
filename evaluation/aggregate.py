"""Aggregate run outputs into tables + statistical comparisons (measured files only).

Reads outputs/runs/<run>/eval_official_test/metrics.json (+ predictions.npz),
eval_val/metrics.json, training_history.json, robustness files.
Writes outputs/tables/*.md and outputs/statistics/statistics.json.

Usage:
  python -m evaluation.aggregate --runs outputs/runs --out outputs/tables
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

from evaluation.statistics import holm_correct, mcnemar_test, paired_bootstrap_ci
from metrics.metrics import classification_report


def _seed_of(name: str):
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def _group_key(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def collect(runs_dir: Path, split: str = "official_test"):
    groups: dict[str, list[dict]] = {}
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        mf = run_dir / f"eval_{split}" / "metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        small = run_dir / f"eval_{split}" / "probs_labels.npz"
        full = run_dir / f"eval_{split}" / "predictions.npz"
        entry = {"run": run_dir.name, "seed": _seed_of(run_dir.name), "metrics": m,
                 "pred_npz": str(small if small.exists() else full)}
        groups.setdefault(_group_key(run_dir.name), []).append(entry)
    return groups


def summarize(groups: dict) -> list[dict]:
    rows = []
    for gname, entries in sorted(groups.items()):
        def agg(key, sub=None):
            vals = []
            for e in entries:
                v = e["metrics"]
                if sub:
                    v = v.get(sub, {})
                if key in v and isinstance(v[key], (int, float)) and np.isfinite(v[key]):
                    vals.append(float(v[key]))
            return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))
        acc = agg("accuracy"); f1 = agg("macro_f1"); ece = agg("ece_15"); brier = agg("brier")
        dice = agg("dice_tumor_mean", "segmentation")
        rows.append({
            "group": gname, "n_seeds": len(entries),
            "accuracy": acc, "macro_f1": f1, "ece_15": ece, "brier": brier,
            "seg_dice": dice,
        })
    return rows


def fmt(x):
    m, s, n = x
    return f"{m:.4f} ± {s:.4f} (n={n})"


def write_tables(rows: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["| Model (group) | Accuracy | Macro-F1 | ECE15 | Brier | Seg Dice (tumor) | Seeds |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} | {fmt(r['ece_15'])} | "
                     f"{fmt(r['brier'])} | {fmt(r['seg_dice']) if r['seg_dice'][2] else '-'} | {r['n_seeds']} |")
    (out_dir / "table_main_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir/'table_main_results.md'}")


def paired_comparisons(groups: dict, out_path: Path):
    """Paired per-image comparisons on overlapping predictions (first seed per group)."""
    base = {}
    for gname, entries in groups.items():
        entries = sorted(entries, key=lambda e: (e["seed"] is None, e["seed"]))
        e = entries[0]
        try:
            d = np.load(e["pred_npz"])
            base[gname] = (d["labels"], d["probs"].argmax(1), d["probs"])
        except Exception:
            pass
    results = {}
    names = sorted(base)
    raw_p = {}
    for a, b in itertools.combinations(names, 2):
        ya, pa, probs_a = base[a]
        yb, pb, probs_b = base[b]
        if not (len(ya) == len(yb) and np.array_equal(ya, yb)):
            continue
        correct_a = (pa == ya).astype(float)
        correct_b = (pb == yb).astype(float)
        key = f"{a} vs {b}"
        mc = mcnemar_test(ya, pa, pb)
        boot = paired_bootstrap_ci(correct_a, correct_b, n_boot=2000, seed=42)
        results[key] = {"mcnemar": mc, "paired_bootstrap_accuracy": boot,
                        "acc_a": float(correct_a.mean()), "acc_b": float(correct_b.mean())}
        raw_p[key] = mc["p_value"]
    if raw_p:
        results["_holm"] = holm_correct(raw_p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path} ({len(raw_p)} comparisons)")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--stats-out", default="outputs/statistics/statistics.json")
    ap.add_argument("--split", default="official_test")
    args = ap.parse_args()
    groups = collect(Path(args.runs), split=args.split)
    if not groups:
        print("no eval metrics found — run evaluation first")
        return 1
    rows = summarize(groups)
    write_tables(rows, Path(args.out))
    paired_comparisons(groups, Path(args.stats_out))
    for r in rows:
        print(r["group"], fmt(r["accuracy"]), fmt(r["macro_f1"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
