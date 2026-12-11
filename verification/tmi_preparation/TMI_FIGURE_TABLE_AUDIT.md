# TMI Figure & Table Audit

Generators: visualization/figures.py (consolidated) + visualization/research/; manifest visualization/FIGURE_MANIFEST.md. Formats: PDF (vector) + PNG (300dpi). All values read from JSON/NPZ artifacts — no hardcoded metrics; no illustrative fake results.

## Figures inventory (18 pairs in outputs/figures/)
| Fig | Content | Provenance | TMI 10-page suitability |
|---|---|---|---|
| fig1_architecture | reliability model schematic | code schematic | INCLUDE (methods) |
| fig2_workflow | protocol workflow | schematic | optional |
| fig3_confusion_roc_pr | confusion+ROC+PR (reliability s42) | predictions.npz | INCLUDE (note saturated AUC context) |
| fig6_segmentation_qualitative | worst/med/best Dice picks | predictions.npz fg/masks | INCLUDE |
| fig7_calibration_riskcoverage | calibration + risk-coverage | predictions.npz | INCLUDE (combined small) |
| fig8_seg_box | per-sample Dice box | metrics.json | optional/merge |
| fig9_robustness | MRRS/corruption profile | selective JSONs | INCLUDE |
| fig10_ablation | fusion ablation bars | metrics.json | optional |
| fig11_gradcam | Grad-CAM panels (first-59 sample) | checkpoint+test images; stats JSONs | INCLUDE but caption must use random-119 stats + disclose sample; GC++ not shown (text only) |
| fig12_failure_analysis | lowest-confidence errors | predictions+images | INCLUDE small |
| GA graphical_abstract | summary graphic | schematic (manuscript/) | Optional Supporting Document for TMI |
| fig_research_* (7) | MRRS/AUROC×4/risk-coverage×2 | selective_results.json/signals | SELECT ≤2 (MRRS + disagreement AUROC) |

Recommendation for 10pp: Figs 1,3,6,9,11 + one research fig max; drop/merge the rest (TMI bans extension-style supplements — excluded figs cannot ride along as supplement).

## Tables inventory (outputs/tables/*.md, 5 files)
table_main_results (9 arms — INCLUDE as Table I), table_selective (MRRS/UQ — INCLUDE), table_brats (subset WT/TC/ET + ablations — INCLUDE labelled n=4), table_selective_research (AURC — fold into selective table), table_dedup_all_arms (INCLUDE as dedup table or compact in text). All generated from JSONs; captions must state n/split/contamination companion. Manuscript in-text tables (§6.1 etc.) duplicate these — TMI draft references the consolidated set.

## Caption/terminology checks
Readability ok at print size (vector PDF); units on axes; error bars = seed SD declared; "patient" never used for BRISC ✓; Fig4/5 are Fig3 panels (declared). Known cosmetic: fig11 per-example mass titles fixed previously.
