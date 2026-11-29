"""Item-G paired comparison: clean vs intensity-aug + per-image-norm.

Both arms share the same seeds (42-46), the same internal TEST split and the
same 27x3 corruption protocol, so the honest comparison is per-seed paired
deltas, not a difference of two independently-pooled means.

Inputs (read-only):
  results/phase3/robustness.json       published clean-arm MRRS (0.8508 +/- 0.0035)
  results/phase3/robustness_iaug.json  item-G augmented-arm MRRS
  results/phase3/runs/tamnet_clean_s<seed>/eval_internal_test/metrics.json
  results/phase3/runs/tamnet_clean_s<seed>+iaug+pnorm/eval_internal_test/metrics.json

Output:
  results/phase3/item_g_paired_comparison.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PHASE3 = ROOT / "results" / "phase3"
RUNS = PHASE3 / "runs"
OUT = PHASE3 / "item_g_paired_comparison.json"

SEEDS = (42, 43, 44, 45, 46)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def mrrs_per_seed(path: Path) -> dict[int, float]:
    groups = load_json(path)["groups"]
    key = next(k for k in groups if k.startswith("tamnet_clean"))
    per = groups[key]["per_seed"]
    out = {}
    for name, val in per.items():
        seed = int(name.split("_s", 1)[1][:2])
        out[seed] = float(val)
    return out


def test_acc(run_name: str) -> float:
    m = RUNS / run_name / "eval_internal_test" / "metrics.json"
    return float(load_json(m)["accuracy"])


def paired(clean: dict[int, float], aug: dict[int, float], label: str) -> dict:
    seeds = sorted(set(clean) & set(aug))
    a = np.array([clean[s] for s in seeds], dtype=float)
    b = np.array([aug[s] for s in seeds], dtype=float)
    d = b - a
    n = len(d)
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    se = sd_d / np.sqrt(n)
    t, p = stats.ttest_rel(b, a)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    return {
        "metric": label,
        "n_pairs": n,
        "seeds": seeds,
        "clean_per_seed": {s: float(clean[s]) for s in seeds},
        "aug_per_seed": {s: float(aug[s]) for s in seeds},
        "delta_per_seed": {s: float(d[i]) for i, s in enumerate(seeds)},
        "clean_mean": float(a.mean()),
        "clean_sd_ddof1": float(a.std(ddof=1)),
        "aug_mean": float(b.mean()),
        "aug_sd_ddof1": float(b.std(ddof=1)),
        "mean_delta": mean_d,
        "sd_delta_ddof1": sd_d,
        "se_delta": float(se),
        "ci95_mean_delta": [mean_d - tcrit * se, mean_d + tcrit * se],
        "t_stat": float(t),
        "p_two_sided": float(p),
        "df": n - 1,
        "n_seeds_delta_positive": int((d > 0).sum()),
        "significant_at_0.05": bool(p < 0.05),
    }


def main() -> int:
    clean_mrrs = mrrs_per_seed(PHASE3 / "robustness.json")
    aug_mrrs = mrrs_per_seed(PHASE3 / "robustness_iaug.json")

    clean_acc = {s: test_acc(f"tamnet_clean_s{s}") for s in SEEDS}
    aug_acc = {s: test_acc(f"tamnet_clean_s{s}+iaug+pnorm") for s in SEEDS}

    acc = paired(clean_acc, aug_acc, "internal TEST accuracy")
    mrrs = paired(clean_mrrs, aug_mrrs, "MRRS over 27 corruptions")

    payload = {
        "kind": "phase3_item_g_paired_comparison",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": "does intensity augmentation + per-image normalization change "
                    "clean accuracy or corruption robustness?",
        "design": "same seeds, same internal TEST split, same 27x3 corruption "
                  "protocol; paired per-seed deltas (augmented - clean)",
        "rule": "headline = mean over seeds, std = sample ddof=1; a change is "
                "reported as real only if the paired 95% CI excludes 0",
        "accuracy": acc,
        "mrrs": mrrs,
        "sources": {
            "clean_mrrs": "results/phase3/robustness.json",
            "aug_mrrs": "results/phase3/robustness_iaug.json",
            "clean_acc": "results/phase3/runs/tamnet_clean_s<seed>/eval_internal_test/metrics.json",
            "aug_acc": "results/phase3/runs/tamnet_clean_s<seed>+iaug+pnorm/eval_internal_test/metrics.json",
        },
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for r in (acc, mrrs):
        lo, hi = r["ci95_mean_delta"]
        verdict = "REAL" if r["significant_at_0.05"] else "not distinguishable from 0"
        print(f"{r['metric']:28} clean {r['clean_mean']:.4f} +/- {r['clean_sd_ddof1']:.4f}  "
              f"aug {r['aug_mean']:.4f} +/- {r['aug_sd_ddof1']:.4f}")
        print(f"{'':28} delta {r['mean_delta']:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]  t={r['t_stat']:.2f} p={r['p_two_sided']:.3f}  "
              f"({r['n_seeds_delta_positive']}/{r['n_pairs']} seeds up)  {verdict}")
    print(f"\n wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
