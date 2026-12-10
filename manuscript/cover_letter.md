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

[RESULTS SENTENCE — insert only measured headline numbers with CIs.]

All results trace to committed run artifacts; code, split manifests and
configs are provided for reproducibility. The work uses public
de-identified data and makes no clinical-deployment claim.

Sincerely,
[Author block — to complete]
