# Reliability, Uncertainty, and Robustness Evaluation for Brain Tumor Classification and Segmentation under Dataset Contamination and Image Degradation

**Authors:** Devender J. [affiliation and contact TO CONFIRM by author]
**Status:** Final draft — all numbers trace to measured run outputs (`outputs/runs/*/eval_*/metrics.json`, `outputs/selective/`, `outputs/research_selective/`). No placeholder numbers.

## Abstract
We study joint brain-tumor classification and segmentation on BRISC 2025 under a near-duplicate-cluster-grouped protocol (3,311 pHash clusters; official test reserved for final evaluation), with a reliability-gated multitask model whose gate is driven by segmentation entropy, foreground mass, cross-task disagreement and image-quality proxies, and a tumor-presence consistency loss with empty-mask semantics. Across three seeds, reliability (accuracy 0.9857±0.0035), concatenation (0.9873±0.0032) and consistency (0.9863±0.0038) fusion are statistically indistinguishable on the official test (paired bootstrap/McNemar with Holm correction); all exceed a DenseNet-121 classification-only baseline (0.9770±0.0035). Under a 30-cell corruption grid the reliability gate does not improve robustness retention (MRRS 0.743 vs 0.761 concatenation, 0.793 attention; ConvNeXt baseline 0.840) — the pre-registered gate hypothesis is therefore not supported, and we report this negative result with gate diagnostics (near-constant gate, std 0.007). MC-dropout entropy stratifies errors (AUROC 0.78–0.97 across arms), deep ensembles and temperature scaling improve calibration (ECE down to ~0.006–0.008). On a BraTS-2024 subset (24 cases), modality-dropout training costs 0.02 clean Dice but substantially improves missing-modality robustness. We also quantify BRISC train↔test near-duplicate overlap (40.2% of test) and report de-duplicated metrics throughout.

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

### 6.1 Main results (official BRISC test, n=1000; mean±SD over seeds)
| Arm | Accuracy | Macro-F1 | ECE15 | Brier | Seg Dice |
|---|---|---|---|---|---|
| Reliability (proposed) | 0.9857±0.0035 (n=3) | 0.9863 | 0.0131 | 0.0262 | 0.8577 |
| + Consistency λ=0.5 | 0.9863±0.0038 (n=3) | 0.9862 | 0.0112 | 0.0237 | 0.8516 |
| Concatenation | 0.9873±0.0032 (n=3) | 0.9871 | 0.0116 | 0.0235 | 0.8600 |
| Attention fusion | 0.9800±0.0035 (n=3) | 0.9797 | 0.0177 | 0.0352 | 0.8508 |
| DenseNet-121 cls-only | 0.9770±0.0035 (n=3) | 0.9785 | 0.0167 | 0.0386 | — |
| ResNet50 / EfficientNetV2-S / ConvNeXt-T / Swin-T (cls-only, seed42) | 0.9800 / 0.9810 / 0.9840 / 0.9650 | — | 0.0160–0.0229 | — | — |

De-duplicated official test (598 images with no train near-duplicate):
reliability seed42 accuracy 0.9849 vs 0.9890 full (overlap-only subset 0.9950),
indicating modest leakage inflation in the official split.

Paired comparisons (seed42, image-level bootstrap, Holm over 36 tests):
reliability vs concatenation McNemar p=0.39, CI includes 0;
reliability vs attention p=0.092 (Holm 1.0);
reliability vs +consistency p=1.0;
reliability vs DenseNet-only p=0.0013, CI [-0.023,-0.006] excluding 0.
No fusion arm is significantly superior to another after correction.

### 6.2 Robustness (30-cell corruption grid, validation, seed42 checkpoints)
MRRS: ConvNeXt 0.840 > attention 0.793 > Swin 0.776 > concat 0.761 >
reliability 0.743 > ResNet50 0.732 > consistency 0.713 > DenseNet-cls 0.695 >
EfficientNetV2-S 0.652. The reliability gate does not improve degradation
robustness; gate values on clean test are near-constant (mean 0.53, SD 0.007),
consistent with its failure to modulate under corruption. Contrast/brightness
collapses dominate the failure profile (Fig. 9/12).

### 6.3 Calibration, ensembles, selective prediction
MC-dropout entropy error-detection AUROC 0.78–0.97 across arms (best:
concat MI 0.978). Three-seed ensembles: consistency 0.992, concat 0.988,
reliability 0.987 test accuracy. Temperature scaling (val-fitted, T=1.1–2.0)
reduces ensemble ECE to 0.005–0.014. Risk–coverage AURC for single models
0.0014–0.0040 (attention lowest despite lower accuracy).

### 6.4 BraTS subset modality ablation (24-case subset, test n=4 cases)
Standard UNet3D full-modality mean WT/TC/ET Dice 0.793 (WT 0.844, TC 0.724,
ET 0.813; HD95 19.0/33.6/3.2 mm). Modality-dropout-trained model: 0.772 clean,
but far more robust to zeroed modalities (e.g. zero-T2F mean Dice 0.680 vs
0.529 standard; zero-T1n 0.726 vs 0.556). Dropping T1c mainly hurts ET
(0.509/0.449), dropping T2/FLAIR mainly hurts WT — clinically coherent.
Single-modality-only inputs collapse (only-T1c mean Dice ~0.13).

### 6.5 Explainability
Grad-CAM mass-in-mask for reliability seed42 on a seeded random sample of
119 tumor slices from the official test: 0.0639 vs 0.0179 uniform (lift
3.56×), per-class lifts Glioma 2.12×, Meningioma 5.28×, Pituitary 0.94×
(no localization for pituitary). An earlier first-59-slices convenience
sample gave a weaker 1.83× lift, illustrating sample-selection sensitivity;
both are disclosed. No clinical-interpretability claim is made.

## 7. Ablation Study
Fusion (3 seeds): concat ≥ reliability ≥ attention on accuracy, differences
within overlapping seed SDs and non-significant paired tests (§6.1).
Consistency λ=0.5 changes accuracy by ≤0.002 (paired p=1.0, seed42) and
reduces MRRS (0.713 vs 0.743): no benefit, possible mild negative transfer
under corruption. Gate diagnostics explain the reliability result: the gate
collapses to ~0.53±0.007 for all inputs, so the model effectively executes a
fixed ~50/50 mix — signal conditioning is not learned from these inputs
(entropy/mass/disagreement are too correlated with the easy clean distribution).

## 8. Robustness
See §6.2. All arms degrade most under contrast reduction and blur;
no arm is robust in absolute terms (best MRRS 0.84, ConvNeXt baseline).

## 9. Uncertainty and Calibration
See §6.3. Uncertainty estimators stratify errors well (AUROC up to 0.978)
even where accuracy differences are nil; temperature scaling reliably
reduces ECE. Selective prediction is therefore the most defensible
contribution: abstaining on the highest-entropy decile removes most errors
(selective risk at 90% coverage ≤0.005 for reliability seed42).

**Cross-task disagreement as a selective signal (new experiments).** We additionally tested whether classifier–segmentation disagreement (peak-presence based; §5.4) as an abstention score — alone or in a validation-fitted logistic model with all signals — beats classification entropy alone for selective prediction under corruption. It does not: validation-corrupted AURC (lower is better) for the all-signals logistic vs cls-entropy alone is 0.130 vs 0.119 (reliability), 0.121 vs 0.110 (concat), 0.097 vs 0.086 (attention), 0.128 vs 0.122 (consistency), averaged over seeds/conditions; on the de-duplicated test (reliability seed42, n=598) the paired AURC difference (all − cls-entropy) is +0.006 with 95% CI [-0.001, +0.015] including 0, point estimate favouring cls-entropy. This extends the MELBA-2026 composite-score negative result to the corruption + decontaminated regime: cross-task disagreement carries no incremental selective value beyond classification uncertainty here. De-duplicated accuracies across all multitask arms lie in 0.965–0.985 (vs 0.976–0.991 full-test), and de-duplicated Dice within 0.004 of full-test Dice per arm, confirming modest (≤1 pt) leakage inflation after cluster-grouped training. Calibration collapses under strong Gaussian noise (val ECE 0.010 clean → 0.632 corrupted for reliability seed42; validation-fitted temperature scaling recovers almost none of it, 0.587), consistent with cross-dataset calibration-transfer cautions.

## 10. Explainability
See §6.5 and Fig. 11. Grad-CAM localizes at 3.56× uniform lift on a random
119-slice sample (pituitary: no lift), with absolute mass-in-mask still small
(0.064); heatmap plausibility is not clinical interpretability.

## 11. Statistical Analysis
36 paired comparisons (McNemar exact + 2000-sample paired bootstrap,
image-level resampling, Holm correction) in outputs/statistics/.
Only baseline-vs-multitask differences (e.g. DenseNet-only vs reliability,
p=0.0013) survive; all fusion-vs-fusion comparisons are non-significant.

## 12. Discussion
The pre-registered reliability hypothesis (C1) is **not supported**: explicit
reliability signals do not improve clean accuracy, robustness retention, or
selective risk over concatenation, because the gate does not learn to vary.
Consistency (C2) is neutral on clean data and mildly harmful under corruption.
What does hold up: (i) multitask training with a consumed predicted mask and a
U-Net decoder beats classification-only DenseNet-121 on paired tests;
(ii) ensembles + temperature scaling + entropy-based abstention provide
usable selective prediction; (iii) modality-dropout training on BraTS trades
small clean Dice for large missing-modality gains. Cross-task disagreement
adds nothing as an abstention signal beyond classification entropy — alone
or in a combined logistic model, clean or corrupted, full or de-duplicated
test — mirroring the MELBA-2026 composite-score finding in a different
regime. Negative results are reported as measured; the decontaminated
protocol and dedup reporting are intended as reusable methodology for
BRISC-scale studies.

## 13. Limitations
BraTS results use a 24-case subset (16/4/4) due to dataset size (44.6 GB full local copy exceeds feasible upload within budget); full 200-case training is documented for rerun with the identical code/config. No patient identifiers in BRISC (cluster-grouped image-level splits only);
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
Under a decontaminated BRISC protocol, reliability-gated fusion,
tumor-presence consistency, and cross-task-disagreement selective prediction
do not outperform simpler fusion or classification-entropy abstention on
clean or corrupted data (pre-registered criteria unmet, paired CIs include
0), while multitask segmentation supervision, ensembling, temperature
scaling and entropy-based selective prediction provide measurable,
statistically supported benefits. On BraTS, modality-dropout training is
the robust choice when sequences may be missing. All numbers trace to
committed run artifacts; no clinical claim is made.

## References
See references.bib (verified entries only at submission).
