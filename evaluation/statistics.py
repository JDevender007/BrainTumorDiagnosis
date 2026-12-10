"""Statistical validation: paired bootstrap CIs, McNemar, Holm correction, effect sizes.

BRISC has no patient identifiers: all resampling units are IMAGES (cluster ids
are used when supplied via `units`). CIs are therefore image-level (or
cluster-unit level) and must never be described as patient-level.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42,
                        confidence: float = 0.95, units: np.ndarray | None = None) -> dict:
    """CI for mean(a-b). If `units` given (cluster id per sample), resample units."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    if units is None:
        idx_all = np.arange(n)
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            boot.append(diff[idx].mean())
    else:
        units = np.asarray(units)
        uniq = np.unique(units)
        by_unit = {u: np.where(units == u)[0] for u in uniq}
        boot = []
        for _ in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_unit[u] for u in chosen])
            boot.append((a[idx] - b[idx]).mean())
    alpha = 1 - confidence
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    # paired t-test effect (descriptive, not a substitute for the bootstrap)
    try:
        t_stat, p_val = stats.ttest_rel(a, b)
    except Exception:
        t_stat, p_val = float("nan"), float("nan")
    dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else float("nan")
    return {
        "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
        "confidence": confidence, "n_boot": n_boot, "n": n,
        "unit_level": "cluster" if units is not None else "image",
        "paired_t": float(t_stat), "paired_t_p": float(p_val), "cohens_dz": float(dz),
        "boot_mean": float(np.mean(boot)), "boot_std": float(np.std(boot)),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    a_right = (pred_a == y_true); b_right = (pred_b == y_true)
    b_only = int(np.sum(a_right & ~b_right))
    c_only = int(np.sum(~a_right & b_right))
    n = b_only + c_only
    if n == 0:
        return {"b_a_only_correct": b_only, "c_b_only_correct": c_only, "statistic": 0.0, "p_value": 1.0, "n_discordant": 0}
    # exact binomial McNemar (two-sided)
    p = stats.binomtest(min(b_only, c_only), n, 0.5).pvalue
    return {"b_a_only_correct": b_only, "c_b_only_correct": c_only,
            "statistic": float(min(b_only, c_only)), "p_value": float(p), "n_discordant": int(n)}


def holm_correct(p_values: dict[str, float]) -> dict[str, dict]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running = max(running, adj)
        out[name] = {"p_raw": float(p), "p_holm": float(running), "significant_0.05": bool(running < 0.05)}
    return out
