# Figure & Table Plan (manuscript mapping)

Source data: outputs/figures/ (18 PDF+PNG pairs), outputs/tables/ (5 .md tables), generators visualization/figures.py + visualization/research/, manifest visualization/FIGURE_MANIFEST.md. All generated from JSON/NPZ artifacts; no fabricated visualizations. Resolution: PDF vector + 300-dpi PNG; fonts embedded (matplotlib); axes labelled with units; error bars = seed SD declared in captions.

| Manuscript item | Figure/Table | Source | Caption must state |
|---|---|---|---|
| Fig1 (Methods) | fig1_architecture | code schematic | Reliability-gated architecture as implemented; concat/attention variants in text |
| Fig2 (Results-Leakage) | workflow/cluster schematic (derived: fig2_workflow) + dedup numbers in text/Table 1 note | brisc_cluster_split.json, dedup_flags.npz | 3,311 clusters; 402/1000 overlap; dedup n=598 |
| Fig3 (Main) | fig3_confusion_roc_pr | reliability s42 predictions.npz | Official test n=1,000; saturated AUC caveat (see stats) |
| Fig4 (Selective) | fig_research_auroc_single_disagreement + risk-coverage reliability (choose 1) | selective_results.json, signals npz | Val-corrupted sev-2; disagreement worse (numbers in text) |
| Fig5 (BraTS/seg) | fig6_segmentation_qualitative | predictions.npz (BRISC) | Worst/median/best by recorded Dice — selection rule in caption |
| Fig6 (Robustness) | fig9_robustness + fig_research_mrrs (choose 1) | outputs/selective/*.json | 30-cell grid; MRRS definition; validation split |
| Fig7 (Calibration) | fig7_calibration_riskcoverage | predictions.npz | Clean only — corruption ECE in text/Table 3 |
| Fig8 (Explainability) | fig11_gradcam | checkpoint + test images | Stats JSONs: random-119 lift 3.56× (panel sample first-59 — caption discloses); pituitary 0.94× |
| Table 1 | Main results | metrics.json ×19 | n=1000 full / 598 dedup companions; seeds; Holm note |
| Table 2 | BraTS subset | brats_eval_test.json ×2 + local masks | n=4 test; patch96 primary; ASSD mm @1mm |
| Table 3 | Robustness/selective/calibration | selective + corruption JSONs | Validation split; clean-vs-corrupt ECE separated |

Excluded from main text (keep in repo artifacts): fig8 box, fig10 ablation bars, fig12 failures, research AUROC singles ×3, second risk-coverage — cite numbers in text instead. At submission upload selected figures per Sci Rep portal designations (verify live).
