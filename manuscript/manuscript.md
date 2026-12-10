# Reliability-Aware Multi-Task Learning for Brain Tumor Classification and Segmentation under Distribution Shift and Image Degradation

**Status: DRAFT — results sections to be populated only from measured run outputs (`outputs/runs/*/eval_*/metrics.json`). No placeholder numbers are results.**

## Abstract
[TO POPULATE after E01–E14: primary endpoints are (i) classification/segmentation performance under a fixed cluster-grouped BRISC protocol, (ii) robustness retention (MRRS) over a 30-cell corruption grid, and (iii) selective risk (AURC) for MC-dropout/ensemble/temperature-scaled predictors. Claims restricted to pre-registered falsification criteria in literature/novelty_analysis.md.]

**Keywords:** brain tumor MRI; multi-task learning; BRISC; BraTS; reliability gating; calibration; selective prediction; robustness

## 1. Introduction
Brain tumor MRI analysis requires both detecting/typing lesions and delineating
them. Public paired data (BRISC) now enables joint classification+segmentation
study, but three methodological problems recur in the applied literature:
(1) near-duplicate leakage across random image-level splits (the same scan
re-encoded under different planes/augmentations), (2) auxiliary segmentation
heads whose predictions never actually influence classification, and
(3) fusion/consistency mechanisms evaluated only on clean data. This study
addresses all three with a decontaminated protocol,
a reliability-gated multitask model whose gate is driven by explicit
per-sample reliability signals, a semantically valid tumor-presence
consistency loss, and corruption/selective-prediction evaluation as primary
endpoints. A separate 3D BraTS arm measures modality dependence of a
standalone volumetric U-Net. No clinical claim is made.

## 2. Related Work
See literature/related_work.md (verified spine: BRISC dataset paper,
nnU-Net, U-Net, backbone families, UNETR, MC dropout, deep ensembles,
SimCLR, BraTS2024 challenge). Temperature-scaling and selective-classification
citations are implemented as methods and flagged for final bibliographic
verification before submission.

## 3. Research Gap
See literature/research_gap_matrix.md. In brief: leakage-free splitting,
consumed predicted masks, presence-space consistency, degradation-first
evaluation, and abstention operating characteristics are missing from
typical BRISC-scale studies.

## 4. Contributions
1. Near-duplicate-cluster-grouped BRISC split (3,311 clusters) with preserved
   official test; quantified duplicate structure.
2. ReliabilityGatedMultiTaskNet: predicted-mask pooling + signal-gated fusion
   (segmentation entropy, foreground mass, cross-task disagreement, image-quality
   proxies), compared against matched concat and attention fusion.
3. Tumor-presence consistency loss (noisy-OR presence alignment, empty-mask safe),
   ablated multi-seed including negative-transfer reporting.
4. Uncertainty/selective evaluation: MC dropout (T=20, BatchNorm-eval), 3-seed
   deep ensembles, validation-fitted temperature scaling, risk–coverage/AURC.
5. BraTS modality-ablation protocol for a standalone 3D U-Net (WT/TC/ET).

## 5. Materials and Methods
### 5.1 Datasets
BRISC 2025 (Fateh et al. 2026): 6,000 T1 slices; classification
Glioma/Meningioma/Pituitary/No Tumor; binary masks for 4,793 tumor slices.
No patient identifiers exist; splits are near-duplicate-cluster-grouped
(pHash Hamming ≤6, union-find; 70/15/15 seed 42: 3,499/750/751), official
test (1,000) reserved for final evaluation. BraTS 2024 local subset:
200 cases/39 patients, patient-level split 27/5/7 patients; labels
0 bg, 1 NETC, 2 SNFH, 3 ET, 4 RC; regions WT/TC/ET derived accordingly.

### 5.2 Preprocessing
2D: resize 224, ImageNet normalisation; mask nearest-resize + threshold ≥128;
no-tumor mask = empty by label definition; horizontal flip + mild colour
jitter on training only (mask-aligned flip). 3D: per-modality z-score within
brain mask; 96³ patches with foreground-biased sampling.

### 5.3 Proposed architecture
Shared encoder (DenseNet-121 default) → U-Net-style seg decoder (skips) →
predicted soft mask → probability-weighted tumor pooling; global pooled
features; reliability gate g∈(0,1) from [seg-entropy, fg-mass,
|preliminary tumor-presence − mask presence|, contrast, sharpness];
fused = LayerNorm(g·t′ + (1−g)·g′); classification head + MC-dropout head.
BraTS uses a separate InstanceNorm 3D U-Net. Figure 1.

### 5.4 Loss functions
L = λcls·Lcls(CE/focal) + λseg·(Dice+BCE) + λcons·Lpresence + λrel·Lrel.
Presence: p_cls = 1−softmax(cls)[NoTumor]; p_seg = noisy-OR of fg prob over
8×8 max-pooled map; symmetric BCE with stop-gradients. Reliability loss
(optional ablation): BCE(gate, 1[IoU(pred,GT)>0.5]) train-only.
BraTS: Dice+CE multiclass.

### 5.5 Training protocol
AdamW (lr 3e-4, wd 1e-4), cosine schedule, ≤30 epochs, early stopping
(patience 7) on validation macro-F1, batch 32, AMP, grad-clip 1.0,
seeds 42–44 for primary arms. Validation-only checkpoint selection;
official test evaluated once per final config.

### 5.6 Evaluation
Classification: accuracy, macro-P/R/F1, weighted-F1, ROC/PR-AUC (OvR), MCC,
κ, per-class sensitivity/specificity, Brier, ECE(15), NLL. Segmentation (2D):
Dice/IoU with explicit both-empty handling, fg sensitivity/specificity/precision,
relative volume difference. BraTS: per-region Dice + HD95 (mm), per-case records.
Uncertainty: entropy/MI (MC T=20), ensemble disagreement, temperature scaling
(val-fit), ECE/Brier, risk–coverage + AURC, selective risk at fixed coverages,
error-detection AUROC. Robustness: 10 corruptions × 3 severities (noise,
blur, intensity, bias field, resolution, JPEG-like), MRRS = mean(acc_corr/acc_clean).
Efficiency: parameters, latency (batch1, warmed), peak memory.
Statistics: mean±SD over seeds; paired bootstrap CIs (image/cluster unit —
never patient-level for BRISC), McNemar, Holm correction, Cohen's dz.

## 6. Results
[TO POPULATE from outputs/runs/*/eval_*/metrics.json via tables generator:
Table 1 dataset characteristics; Table 2 classification baselines;
Table 3 segmentation baselines; Table 4 proposed model; Table 5 ablations;
Table 6 missing-modality (BraTS); Table 7 robustness; Table 8 calibration/
uncertainty; Table 9 statistics; Table 10 efficiency.
Figures 1–12 generated by visualization/figures.py from measured files only.]

## 7. Ablation Study
[TO POPULATE: fusion {concat, attention, reliability, reliability−disagreement,
reliability−quality} × consistency {0, 0.5} × seeds; pre-registered criteria.]

## 8. Robustness
[TO POPULATE: MRRS per arm, per-corruption curves, failure cases.]

## 9. Uncertainty and Calibration
[TO POPULATE: deterministic vs MC-dropout vs ensemble vs +temperature.]

## 10. Explainability
Grad-CAM with mass-in-mask faithfulness vs uniform baseline [TO POPULATE].

## 11. Statistical Analysis
[TO POPULATE: paired bootstrap CIs, McNemar, Holm-adjusted p-values.]

## 12. Discussion
[TO POPULATE honestly, including negative/negative-transfer findings.]

## 13. Limitations
No patient identifiers in BRISC (cluster-grouped image-level splits only);
single-sequence T1 slices for the 2D task (modality reliability reduces to
image-quality reliability there); BraTS local subset is small at patient
level (5 val / 7 test patients); nnU-Net/UNETR/Swin-UNETR not retrained
within budget (literature comparators only); internal/Kaggle pools excluded
from headline claims due to provenance/overlap; temperature/selective
citations pending final verification.

## 14. Ethical Considerations
Public de-identified datasets only; no patient data collected; no clinical
deployment claim; model output is not a diagnostic device.

## 15. Reproducibility
Seeded training, committed split manifests, config-per-run provenance
(config_used.yaml + run_info.json), AMD MI300X + local CUDA environments
documented in reproducibility/. Commands: reproducibility/experiment_commands.md.

## 16. Conclusion
[TO POPULATE from measured results.]

## References
See references.bib (verified entries only at submission).
