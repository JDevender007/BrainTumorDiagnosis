# Figure Generation Audit (Phase 1E/F4)

Consolidated generator: `visualization/figures.py` (fig1 architecture, fig2 workflow, fig3 confusion/ROC/PR, fig6 seg qualitative, fig7 calibration+risk-coverage, fig8 seg box, fig9 robustness, fig10 ablation, fig11 Grad-CAM, fig12 failures, research MRRS+architecture) + `visualization/research/` (risk-coverage/AUROC/MRRS helpers). Regeneration command tested this phase (full run, all outputs rewritten PDFs+PNGs ✓).

| Figure | Source data | Generator function | Verified |
|---|---|---|---|
| Fig1 architecture | schematic (code) | architecture_diagram | regenerated ✓ |
| Fig2 workflow | protocol (schematic) | workflow_diagram | ✓ |
| Fig3 confusion/ROC/PR | reliability s42 predictions.npz | confusion_roc_pr | ✓ |
| Fig6 seg qualitative | reliability s42 predictions.npz (fg/masks) | seg_qualitative_fig | ✓ |
| Fig7 calibration+risk | reliability s42 predictions.npz | calibration_fig | ✓ |
| Fig8 Dice box | seed42 arms metrics.json per_sample_dice | seg_box_fig | ✓ |
| Fig9 robustness | selective seed42 robustness dict (dumped JSON input) | robustness_fig | ✓ (input arg required) |
| Fig10 ablation | all arms metrics.json | ablation_fig | ✓ |
| Fig11 Grad-CAM | reliability s42 checkpoint + BRISC test | gradcam_fig | ✓ (+random120 stats JSON via session script — stats saved, panel uses first-59) |
| Fig12 failures | reliability s42 predictions + test images | failure_fig | ✓ |
| GA graphical abstract | schematic | manuscript/graphical_abstract.py | ✓ (pre-existing) |
| Research figs | selective_results.json / signals npz | visualization/research/* + session script | ✓ outputs exist; MRRS+architecture now in generate_all |

Residual: research risk-coverage/AUROC panel scripts were session temp files (outputs saved + values in selective_results.json); consolidated helpers exist in visualization/research/ but the exact panel assembly is not yet a single CLI — recorded honestly in FIGURE_MANIFEST.md. No figure values hardcoded anywhere (all read JSON/NPZ artifacts).
