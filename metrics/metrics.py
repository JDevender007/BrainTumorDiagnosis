"""Evaluation metrics: classification, segmentation (2D/3D), calibration, selective prediction."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import (
    accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)


def _safe_auc(fn, y_true_bin, scores):
    try:
        if len(np.unique(y_true_bin)) < 2:
            return float("nan")
        return float(fn(y_true_bin, scores))
    except Exception:
        return float("nan")


def classification_report(y_true: np.ndarray, probs: np.ndarray, class_names: list[str] | None = None) -> dict:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(axis=1)
    C = probs.shape[1]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(C)))
    per_class = {}
    for c in range(C):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
        name = class_names[c] if class_names else f"class_{c}"
        per_class[name] = {"precision": float(prec), "recall_sensitivity": float(sens),
                           "specificity": float(spec), "f1": float(f1), "support": int(cm[c].sum())}
    onehot = np.eye(C)[y_true]
    aurocs, auprs = [], []
    for c in range(C):
        aurocs.append(_safe_auc(roc_auc_score, (y_true == c).astype(int), probs[:, c]))
        auprs.append(_safe_auc(average_precision_score, (y_true == c).astype(int), probs[:, c]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_macro_ovr": float(np.nanmean(aurocs)) if aurocs else float("nan"),
        "pr_auc_macro_ovr": float(np.nanmean(auprs)) if auprs else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohens_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "ece_15": compute_ece(probs, y_true, 15),
        "brier": compute_brier(probs, y_true),
        "nll": float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true] + 1e-12))),
        "n": int(len(y_true)),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    C = probs.shape[1]
    onehot = np.eye(C)[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def segmentation_2d_metrics(pred_fg: np.ndarray, gt: np.ndarray) -> dict:
    """Binary 2D seg metrics with explicit empty-mask handling.

    pred_fg, gt: [N,H,W] bool. Dice for both-empty = 1 (counted + reported
    separately via empty_both_fraction); Dice for empty-GT/nonempty-pred = 0.
    """
    pred_fg = pred_fg.astype(bool)
    gt = gt.astype(bool)
    n = len(gt)
    dices, ious = [], []
    vol_diffs = []
    for i in range(n):
        p, g = pred_fg[i], gt[i]
        inter = np.logical_and(p, g).sum()
        if p.sum() == 0 and g.sum() == 0:
            dices.append(1.0); ious.append(1.0)
        else:
            dices.append(2 * inter / (p.sum() + g.sum()) if (p.sum() + g.sum()) else 1.0)
            union = np.logical_or(p, g).sum()
            ious.append(inter / union if union else 1.0)
        vol_diffs.append(abs(int(p.sum()) - int(g.sum())) / max(int(g.sum()), 1))
    tp = np.logical_and(pred_fg, gt).sum()
    fp = np.logical_and(pred_fg, ~gt).sum()
    fn = np.logical_and(~pred_fg, gt).sum()
    tn = np.logical_and(~pred_fg, ~gt).sum()
    return {
        "dice_tumor_mean": float(np.mean(dices)),
        "dice_tumor_std": float(np.std(dices)),
        "iou_mean": float(np.mean(ious)),
        "sensitivity_recall_fg": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision_fg": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "mean_abs_volume_diff_rel": float(np.mean(vol_diffs)),
        "empty_gt_fraction": float(np.mean(gt.reshape(n, -1).sum(1) == 0)),
        "empty_both_fraction": float(np.mean((pred_fg.reshape(n, -1).sum(1) == 0) & (gt.reshape(n, -1).sum(1) == 0))),
        "per_sample_dice": [float(x) for x in dices],
    }


def hd95(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """95th-percentile Hausdorff distance (mm). pred/gt bool arrays (2D or 3D)."""
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    def _surf(a):
        er = ndimage.binary_erosion(a)
        return a & ~er
    sp = tuple(spacing)[: pred.ndim] if len(spacing) >= pred.ndim else tuple(spacing) + (1.0,) * (pred.ndim - len(spacing))
    ps, gs = _surf(pred), _surf(gt)
    dt_g = ndimage.distance_transform_edt(~gs, sampling=sp)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=sp)
    d1 = dt_g[ps]
    d2 = dt_p[gs]
    all_d = np.concatenate([d1.ravel(), d2.ravel()])
    return float(np.percentile(all_d, 95))


def assd(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """Average symmetric surface distance (mm). Both-empty=0; one-empty=NaN."""
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    def _surf(a):
        return a & ~ndimage.binary_erosion(a)
    sp = tuple(spacing)[: pred.ndim] if len(spacing) >= pred.ndim else tuple(spacing) + (1.0,) * (pred.ndim - len(spacing))
    ps, gs = _surf(pred), _surf(gt)
    dt_g = ndimage.distance_transform_edt(~gs, sampling=sp)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=sp)
    return float(0.5 * (dt_g[ps].mean() + dt_p[gs].mean()))


def region_dice_3d(pred_labels: np.ndarray, gt_labels: np.ndarray) -> dict:
    """WT/TC/ET Dice from BraTS label maps (labels 0..4)."""
    regions = {
        "WT": [1, 2, 3, 4],
        "TC": [1, 3, 4],
        "ET": [3],
        "NETC": [1], "SNFH": [2], "RC": [4],
    }
    out = {}
    for name, labs in regions.items():
        p = np.isin(pred_labels, labs)
        g = np.isin(gt_labels, labs)
        if p.sum() == 0 and g.sum() == 0:
            d = 1.0
        elif p.sum() + g.sum() == 0:
            d = 1.0
        else:
            inter = np.logical_and(p, g).sum()
            d = 2 * inter / (p.sum() + g.sum())
        out[name] = float(d)
    return out


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> dict:
    """Risk-coverage curve data + AURC + selective risk at fixed coverages."""
    conf = np.asarray(confidence)
    correct = np.asarray(correct).astype(bool)
    order = np.argsort(-conf)
    sorted_correct = correct[order]
    n = len(conf)
    coverages = np.linspace(0.01, 1.0, 100)
    risks = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        risks.append(1.0 - sorted_correct[:k].mean())
    aurc = float(np.trapezoid(risks, coverages))
    sel = {}
    for cov in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
        k = max(1, int(round(cov * n)))
        sel[f"risk_at_coverage_{cov:.2f}"] = float(1.0 - sorted_correct[:k].mean())
        sel[f"accuracy_at_coverage_{cov:.2f}"] = float(sorted_correct[:k].mean())
    return {"aurc": aurc, "coverages": coverages.tolist(), "risks": [float(r) for r in risks], **sel}


def selective_metrics(probs: np.ndarray, labels: np.ndarray, uncertainty: np.ndarray | None = None) -> dict:
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    out = {"risk_coverage_confidence": risk_coverage(conf, correct)}
    if uncertainty is not None:
        # selective by LOW uncertainty first == HIGH (-uncertainty) confidence ordering
        out["risk_coverage_uncertainty"] = risk_coverage(-np.asarray(uncertainty), correct)
    return out
