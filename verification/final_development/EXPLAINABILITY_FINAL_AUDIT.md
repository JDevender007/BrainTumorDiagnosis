# Explainability Final Audit

Evidence: outputs/figures/fig11_gradcam.{pdf,png}, outputs/figures/gradcam_stats.json (first-59 subset), outputs/figures/gradcam_stats_random120.json (random sample, this phase).

## Implementation verified
- Grad-CAM on encoder feature map via single forward with return_map (evaluation/explainability.gradcam; device-fixed this project), weights = GAP of target-logit gradients, ReLU, bilinear resize to input, min-max normalisation ✓ dimensions/alignment code-inspected + visually inspected (fig11 panels: input / GT mask / heatmap overlay aligned).
- Target class = ground-truth class for faithfulness measurement (mass-in-mask vs GT tumor masks).

## Results (two sample regimes — both disclosed)
- First-59 tumor slices (discovery order, non-random): mass-in-mask 0.0342 vs uniform 0.0187 → lift 1.83× (n=59 after mask-size filter).
- **Seeded random sample (rng42, 120 tumor slices → n=119 after filter): mass-in-mask 0.0639 vs uniform 0.0179 → lift 3.56×**; per-class lift: Glioma 2.12×, Meningioma 5.28×, Pituitary 0.94× (no localization).
- Sample-selection sensitivity (1.83× vs 3.56×) is itself reported in manuscript §6.5/§10.

## Limitations
Absolute mass-in-mask remains small (0.064); pituitary localization absent; no incorrect-prediction panel in fig11 (failure fig12 covers errors separately); heatmaps do not prove reasoning or clinical validity (manuscript states this). Reproduction: visualization.figures gradcam_fig (first-59) + session script for random-120 (stats JSON saved; script logic: seeded choice over tumor test slices — fold into figures.py random mode if extending).
