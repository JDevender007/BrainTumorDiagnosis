# Section 16 — Explainability & Failure Analysis

Status: PARTIAL (GC++/IG/occlusion implemented+smoke-tested this phase; full faithfulness study only for GC/GC++).

Evidence: evaluation/explainability.py; fig11/fig12; outputs/figures/gradcam_stats*.json; NEW evidence/gradcampp_faithfulness.json; tests/test_master_completion_gaps.py.

## Methods
| Method | Status |
|---|---|
| Grad-CAM | implemented (device-fixed), faithfulness: random-119 lift 3.56× (glioma 2.12/meningioma 5.28/pituitary 0.94) |
| **Grad-CAM++** | **ADDED this phase** (2nd-order alpha weighting); executed n=24 seeded tumor slices: lift 2.05× vs GC 3.01× same slices — GC++ NOT better here (honest negative) |
| **Integrated Gradients** | **ADDED** (baseline zeros, Riemann steps); shape/finiteness test; no full study |
| **Occlusion sensitivity** | **ADDED** (patch-drop maps); shape test; no full study |
| Segmentation attribution | predicted fg_prob = model's own seg output (fig6) ✓ |
| Uncertainty maps | uncertainty signals per-sample (research npz); no spatial unc. map study — gap noted |
| Error maps | fig12 lowest-confidence errors from predictions.npz ✓ |

## Failure analysis (from real artifacts)
False positives/negatives in fig12 panels; small-tumor & pituitary failures quantified via per-class Grad-CAM + per-sample Dice tails (fig8); corruption failures in selective/corruption JSONs (Gaussian-noise collapse); modality-specific failures BraTS ablation (zero-T2F); low-confidence errors dominate fig12. No fabricated cases — all panels generated from saved predictions/images.
Limits: heatmaps ≠ clinical interpretability (manuscript states); absolute mass-in-mask small (0.064).
Files changed: evaluation/explainability.py (+gradcam_plusplus, integrated_gradients, occlusion_sensitivity).
