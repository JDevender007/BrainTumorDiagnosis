"""MRRS bars per arm."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def mrrs_bars(mrrs_by_arm: dict, path_out, title="MRRS by arm (validation, seed42 checkpoints)"):
    names = list(mrrs_by_arm)
    vals = [mrrs_by_arm[n] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(range(len(names)), vals)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MRRS (mean corrupted/clean accuracy)")
    ax.set_title(title); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path_out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path_out}")
