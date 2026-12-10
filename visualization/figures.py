"""Generate publication figures from measured JSON outputs.

Every figure function reads result files; nothing is plotted from invented
numbers. Run: python -m visualization.figures --runs outputs/runs --out outputs/figures
Architecture/workflow diagrams are schematics of the implemented code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, precision_recall_curve


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}")


def architecture_diagram(out_dir: Path):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.5); ax.axis("off")
    def box(x, y, w, h, text, fc="#dbeafe"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="#1e3a5f", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#1e3a5f", lw=1.2))
    box(0.3, 5.2, 1.8, 0.8, "MRI input\n(BRISC 3x224x224,\nT1 slice)", "#fee2e2")
    box(2.6, 5.2, 1.8, 0.8, "Image-quality\nsignals\n(contrast,\nsharpness)", "#fef3c7")
    box(4.9, 5.2, 1.9, 0.8, "Shared encoder\n(DenseNet-121\ndefault)", "#dbeafe")
    box(7.3, 5.5, 1.7, 0.7, "Seg decoder\n(U-Net + skips)", "#dcfce7")
    box(7.3, 4.5, 1.7, 0.7, "fg_prob\n(sigmoid mask)", "#dcfce7")
    box(9.3, 5.0, 1.5, 0.7, "Tumor pooling\n(prob-weighted)", "#dcfce7")
    box(4.9, 3.4, 1.9, 0.8, "Reliability gate\n(entropy, fg mass,\ndisagreement,\nquality)", "#fde68a")
    box(7.3, 3.4, 1.7, 0.8, "Fused feature\nLN(g·t+(1-g)·g)", "#fde68a")
    box(9.3, 3.4, 1.5, 0.8, "Cls head\n+ MC-dropout\nhead", "#dbeafe")
    box(4.9, 1.6, 1.9, 0.8, "Tumor-presence\nconsistency loss\n(train only)", "#fee2e2")
    box(7.3, 1.6, 1.7, 0.8, "Calibration\n(temperature)\nSelective pred.", "#e0e7ff")
    box(9.3, 1.6, 1.5, 0.8, "Abstain /\naccept\n(risk-coverage)", "#e0e7ff")
    for (x1, y1, x2, y2) in [(2.1, 5.6, 2.6, 5.6), (4.4, 5.6, 4.9, 5.6), (6.8, 5.8, 7.3, 5.85),
                             (8.15, 5.5, 8.15, 5.2), (9.0, 4.85, 9.3, 5.2), (5.85, 5.2, 5.85, 4.2),
                             (6.8, 3.8, 7.3, 3.8), (9.0, 3.8, 9.3, 3.8), (5.85, 3.4, 5.85, 2.4),
                             (6.8, 2.0, 7.3, 2.0), (9.0, 2.0, 9.3, 2.0)]:
        arrow(x1, y1, x2, y2)
    ax.text(5.5, 6.35, "Proposed ReliabilityGatedMultiTaskNet (BRISC 2D pipeline)", ha="center", fontsize=12, weight="bold")
    ax.text(5.5, 0.35, "Gate input signals are computed per-sample at inference; consistency loss is training-only.\nBraTS 3D segmentation uses a separate UNet3D pipeline (not shown).", ha="center", fontsize=8, style="italic")
    _save(fig, out_dir, "fig1_architecture")


def workflow_diagram(out_dir: Path):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.2); ax.axis("off")
    steps = ["BRISC data\n(fixed official\ntest)", "pHash cluster\nsplit\n(train/val)",
             "Train arms\n(concat / attn /\nreliability)", "Validate &\nselect ckpt\n(val only)",
             "Corruption\nrobustness", "Calibration +\nensembles", "Statistics\n(bootstrap,\nMcNemar)", "Figures,\ntables,\nmanuscript"]
    for i, s in enumerate(steps):
        x = 0.25 + i * 1.35
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.15, 1.1, boxstyle="round,pad=0.05", fc="#dbeafe", ec="#1e3a5f"))
        ax.text(x + 0.575, 1.75, s, ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.35, 1.75), xytext=(x + 1.15, 1.75), arrowprops=dict(arrowstyle="->", color="#1e3a5f"))
    ax.text(5.5, 2.9, "Experimental workflow (test split touched once per final config)", ha="center", fontsize=12, weight="bold")
    _save(fig, out_dir, "fig2_workflow")


def confusion_roc_pr(pred_npz: Path, out_dir: Path, class_names):
    d = np.load(pred_npz)
    probs, labels = d["probs"], d["labels"]
    pred = probs.argmax(1)
    C = probs.shape[1]
    cm = np.zeros((C, C), dtype=int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    for i in range(C):
        for j in range(C):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(C), class_names, rotation=30, ha="right")
    ax.set_yticks(range(C), class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    for ax, kind in ((axes[1], "ROC"), (axes[2], "PR")):
        for c in range(C):
            yb = (labels == c).astype(int)
            if kind == "ROC":
                fpr, tpr, _ = roc_curve(yb, probs[:, c])
                ax.plot(fpr, tpr, label=class_names[c])
            else:
                prec, rec, _ = precision_recall_curve(yb, probs[:, c])
                ax.plot(rec, prec, label=class_names[c])
        ax.plot([0, 1], [0, 1] if kind == "ROC" else [1, 0], "k--", lw=0.8)
        ax.set_xlabel(kind); ax.set_ylabel("TPR" if kind == "ROC" else "Precision")
        ax.set_title(f"{kind} (one-vs-rest)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_confusion_roc_pr")


def calibration_fig(pred_npz: Path, out_dir: Path):
    d = np.load(pred_npz)
    probs, labels = d["probs"], d["labels"]
    conf = probs.max(1); correct = (probs.argmax(1) == labels).astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    edges = np.linspace(0, 1, 16)
    xs, ys, ws = [], [], []
    for i in range(15):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() > 0:
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ws.append(m.mean())
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axes[0].plot(xs, ys, "o-", label="Model")
    axes[0].set_xlabel("Mean predicted confidence"); axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Reliability diagram (15 bins)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    # risk-coverage
    order = np.argsort(-conf)
    sc = correct[order]
    cov = np.linspace(0.01, 1, 100)
    risk = [1 - sc[:max(1, int(round(c * len(sc))))].mean() for c in cov]
    axes[1].plot(cov, risk)
    axes[1].set_xlabel("Coverage (fraction accepted)"); axes[1].set_ylabel("Selective risk")
    axes[1].set_title(f"Risk-coverage (AURC={np.trapezoid(risk, cov):.4f})"); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "fig7_calibration_riskcoverage")


def robustness_fig(robust_json: Path, out_dir: Path):
    d = json.loads(Path(robust_json).read_text())
    cells = d.get("corruptions", [])
    names = sorted({c["corruption"] for c in cells})
    fig, ax = plt.subplots(figsize=(10, 5))
    for n in names:
        rows = sorted([c for c in cells if c["corruption"] == n], key=lambda c: c["severity"])
        ax.plot([r["severity"] for r in rows], [r["accuracy"] for r in rows], "o-", label=n)
    ax.axhline(d.get("clean_accuracy", 1.0), color="k", ls="--", label="clean")
    ax.set_xlabel("Severity (1=mild .. 3=strong)"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Robustness under corruptions (MRRS={d.get('mrrs', float('nan')):.3f})")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "fig9_robustness")


def seg_qualitative_fig(pred_npz: Path, images_dir: Path | None, out_dir: Path, max_n: int = 6):
    d = np.load(pred_npz)
    if "masks" not in d or d["masks"].size == 0 or "fg" not in d or d["fg"].size == 0:
        print("seg_qualitative: no masks/fg in predictions file, skipping")
        return
    masks, fg, labels = d["masks"], d["fg"], d["labels"]
    # pick cases: best, median, worst fg dice among tumor cases (gt nonempty)
    idx = [i for i in range(len(masks)) if masks[i].sum() > 0]
    def dice_i(i):
        p, g = fg[i] > 0.5, masks[i] > 0
        return 2 * np.logical_and(p, g).sum() / max(p.sum() + g.sum(), 1)
    idx.sort(key=dice_i)
    picks = [idx[0], idx[len(idx) // 2], idx[-1]] if len(idx) >= 3 else idx[:3]
    fig, axes = plt.subplots(1, len(picks) * 2, figsize=(3 * len(picks) * 2, 3))
    if len(picks) == 1:
        axes = [axes]
    for j, i in enumerate(picks):
        axes[2 * j].imshow(masks[i], cmap="gray")
        axes[2 * j].set_title(f"GT (class {int(labels[i])})"); axes[2 * j].axis("off")
        axes[2 * j + 1].imshow(fg[i], cmap="viridis", vmin=0, vmax=1)
        axes[2 * j + 1].set_title(f"Pred fg (Dice {dice_i(i):.3f})"); axes[2 * j + 1].axis("off")
    fig.tight_layout()
    _save(fig, out_dir, "fig6_segmentation_qualitative")


def generate_all(runs_dir: str | Path, out_dir: str | Path, pred_npz: str | None = None, robust_json: str | None = None):
    out = Path(out_dir)
    architecture_diagram(out)
    workflow_diagram(out)
    class_names = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]
    if pred_npz and Path(pred_npz).exists():
        confusion_roc_pr(Path(pred_npz), out, class_names)
        calibration_fig(Path(pred_npz), out)
        seg_qualitative_fig(Path(pred_npz), None, out)
    if robust_json and Path(robust_json).exists():
        robustness_fig(Path(robust_json), out)
    print(f"figures in {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--pred-npz", default=None)
    ap.add_argument("--robust-json", default=None)
    args = ap.parse_args()
    generate_all(args.runs, args.out, args.pred_npz, args.robust_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
