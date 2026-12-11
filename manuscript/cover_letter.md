# Cover Letter (draft — complete after results)

Dear Editor,

We submit our manuscript, "Reliability-Aware Multi-Task Learning for Brain
Tumor Classification and Segmentation under Distribution Shift and Image
Degradation," for consideration as an original research article.

Our study makes three contributions: (1) a near-duplicate-cluster-grouped
evaluation protocol for BRISC that prevents identical scans from spanning
train/validation and reserves the official test set for a single final
evaluation; (2) a reliability-gated multitask model in which the predicted
segmentation mask is actually consumed by the classifier and the fusion
gate is driven by explicit reliability signals (segmentation entropy,
foreground mass, cross-task disagreement, image-quality proxies), evaluated
primarily under image corruption rather than only on clean data; and
(3) tumor-presence cross-task consistency with empty-mask semantics,
ablated multi-seed including negative-transfer reporting. Uncertainty is
characterised with MC dropout, deep ensembles and temperature scaling
through risk–coverage/selective-risk analysis. A separate BraTS arm
quantifies per-modality dependence of a 3D U-Net (WT/TC/ET Dice and HD95
under modality ablation).

Across three seeds on the official BRISC test, multitask arms reach 0.986–0.987 accuracy versus 0.977 for a DenseNet-121 classification-only baseline (paired McNemar p=0.0013 for reliability vs baseline; fusion variants are statistically indistinguishable after Holm correction), with tumor Dice ≈0.86, ECE ≈0.011–0.013, and temperature-scaled ensemble ECE ≈0.006–0.008. We report negative results where they occur: the reliability gate does not improve corruption robustness (MRRS 0.743 vs 0.761 concatenation) and consistency is neutral on clean data — both documented with gate diagnostics and paired statistics. On a BraTS-2024 subset, modality-dropout training trades 0.02 clean Dice for substantially better missing-modality robustness.

All results trace to committed run artifacts; code, split manifests and
configs are provided for reproducibility. The work uses public
de-identified data and makes no clinical-deployment claim.

Sincerely,
Devender J.
[Affiliation, department, address, professional email, and ORCID — TO CONFIRM by author before submission; see verification/final_development/AUTHOR_INFORMATION_TEMPLATE.md]
