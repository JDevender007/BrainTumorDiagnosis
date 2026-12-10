"""Graphical abstract: schematic pipeline (no measured numbers)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main(out="manuscript/graphical_abstract"):
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="#1e3a5f", lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#1e3a5f", lw=1.6))
    box(0.3, 1.5, 2.0, 1.2, "Brain MRI\nBRISC (paired)", "#fee2e2")
    box(2.9, 1.5, 2.2, 1.2, "Shared encoder\nDenseNet-121", "#dbeafe")
    box(5.7, 2.2, 2.2, 1.0, "Segmentation\nU-Net decoder", "#dcfce7")
    box(5.7, 0.9, 2.2, 1.0, "Reliability gate\nentropy·mass·\ndisagreement·quality", "#fde68a")
    box(8.5, 2.2, 1.5, 1.0, "Tumor mask", "#dcfce7")
    box(8.5, 0.9, 1.5, 1.0, "Tumor type", "#dbeafe")
    box(10.4, 1.5, 1.3, 1.2, "Accept /\nabstain\n(selective)", "#e0e7ff")
    for a, b in [((2.3, 2.1), (2.9, 2.1)), ((5.1, 2.3), (5.7, 2.6)), ((5.1, 1.8), (5.7, 1.4)),
                 ((7.9, 2.7), (8.5, 2.7)), ((7.9, 1.4), (8.5, 1.4)), ((10.0, 2.1), (10.4, 2.1))]:
        arrow(a[0], a[1], b[0], b[1])
    ax.text(6, 3.9, "Reliability-aware multi-task learning under degradation", ha="center", fontsize=14, weight="bold")
    ax.text(6, 0.25, "Cluster-decontaminated BRISC split  ·  corruption robustness  ·  calibration + selective prediction", ha="center", fontsize=10, style="italic")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
