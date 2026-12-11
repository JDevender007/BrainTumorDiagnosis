"""Architecture diagram for the research selective layer (extends fig1)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def architecture_diagram(out_dir):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    def box(x, y, w, h, text, fc="#dbeafe"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="#1e3a5f", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#1e3a5f", lw=1.3))
    box(0.3, 3.4, 1.9, 0.9, "MRI slice\n3x224x224", "#fee2e2")
    box(2.7, 3.4, 2.0, 0.9, "Verified multitask\nmodel (frozen)", "#dbeafe")
    box(5.2, 4.0, 2.0, 0.8, "Cls head\nprobs [B,4]", "#dcfce7")
    box(5.2, 2.9, 2.0, 0.8, "Seg decoder\nfg_prob [B,1,H,W]", "#dcfce7")
    box(7.7, 3.4, 1.9, 0.9, "Signals\nH_cls, H_seg,\ndisagreement", "#fde68a")
    box(7.7, 1.7, 1.9, 0.9, "Abstention model\n(val-fitted logistic)", "#fde68a")
    box(5.2, 1.7, 2.0, 0.9, "Temperature\n(val-fit)", "#e0e7ff")
    box(10.0, 1.7, 0.9, 0.9, "Accept /\nabstain", "#e0e7ff")
    for a, b in [((2.2, 3.85), (2.7, 3.85)), ((4.7, 4.0), (5.2, 4.3)), ((4.7, 3.6), (5.2, 3.2)),
                 ((7.2, 4.2), (7.7, 4.0)), ((7.2, 3.1), (7.7, 3.7)), ((8.6, 3.4), (8.6, 2.6)),
                 ((7.2, 2.15), (7.7, 2.15)), ((9.6, 2.15), (10.0, 2.15))]:
        arrow(a[0], a[1], b[0], b[1])
    ax.text(5.5, 5.0, "Research selective layer on verified multitask model (post-hoc, no retraining)", ha="center", fontsize=12, weight="bold")
    ax.text(5.5, 0.5, "Disagreement = |p_tumor(cls) - presence(seg)|. All fitting on validation only.", ha="center", fontsize=9, style="italic")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_research_architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_research_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_research_architecture")
