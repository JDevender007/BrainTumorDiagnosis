"""Error-detection AUROC bars per signal/arm."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def auroc_bars(auroc_by_signal: dict, path_out, title="Error-detection AUROC by signal"):
    names = list(auroc_by_signal)
    vals = [auroc_by_signal[n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(names)), vals)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AUROC (higher = errors more detectable)")
    ax.set_title(title); ax.set_ylim(0.4, 1.0); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path_out}")
