"""Risk-coverage curves per selective score."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def risk_coverage_by_signal(scores_by_name: dict, path_out):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (cov, risk) in scores_by_name.items():
        ax.plot(cov, risk, label=name)
    ax.set_xlabel("Coverage (fraction accepted)")
    ax.set_ylabel("Selective risk (error rate on accepted)")
    ax.set_title("Risk–coverage by selective score")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path_out}")
