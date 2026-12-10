# Related Work

Scope note (2026-12-10): this is a focused review spine built from sources
verified in this environment (Crossref API + arXiv API; see
`literature_database.csv` verification column). Two items commonly cited in
this area — temperature scaling (Guo et al.) and selective classification
(Geifman & El-Yaniv) — are implemented and discussed below as *methods*, but
their exact bibliographic records are flagged `[VERIFY]` in the database and
excluded from `references.bib` until checked. No citation in this file should
be submitted without that final check.

## Datasets

**BRISC** (Fateh et al., Scientific Data 2026) provides 6,000 contrast-enhanced
T1 slices (Glioma/Meningioma/Pituitary/No Tumor) collated from multiple public
pools and re-annotated by radiologists, with paired binary masks for tumor
slices and plane metadata (axial/coronal/sagittal). It is currently the only
public dataset here that pairs 4-class labels with pixel masks, which is what
makes paired multitask evaluation possible at all. Its slices carry no patient
identifiers — a constraint this project handles explicitly via
near-duplicate-cluster splitting rather than pretending patient independence.

**BraTS** (Menze et al. 2015; de Verdier et al. 2024 for the post-treatment
glioma edition) is the reference multimodal 3D benchmark (T1n/T1c/T2w/T2-FLAIR,
sub-regions ET/SNFH/NETC/RC). BraTS has no pituitary/no-tumor classes, so it
cannot support the 4-class classification task; prior work that attributed
BraTS region Dice to a 2D classification model conflated two systems. This
project keeps the 3D BraTS pipeline strictly separate.

Public 2D pools (Kaggle brain-tumor MRI and derivatives) overlap BRISC's
source images substantially; treating them as independent external sets
without de-duplication inflates external-validation claims across much of
the applied literature.

## Classification backbones

Residual (He et al. 2016), densely connected (Huang et al. 2017), compound-scaled
EfficientNet (Tan & Le 2019), modernised ConvNeXt (Liu et al. 2022), shifted-window
Swin (Liu et al. 2021) and ViT (Dosovitskiy et al. 2021) define the encoder zoo.
On BRISC-scale data (single-sequence T1 slices) these differ mainly in
pretraining transfer and inductive bias; we therefore compare them under one
protocol instead of importing ImageNet rankings.

## Segmentation

U-Net (Ronneberger et al. 2015), its self-configuring descendant nnU-Net
(Isensee et al. 2021), and transformer encoders for 3D volumes (UNETR,
Hatamizadeh et al. 2022) set the segmentation standard. For paired 2D data a
shared-encoder U-Net decoder with skip connections is the honest baseline
against which any "segmentation-guided" claim must be measured; a no-skip
7x7-map decoder is not competitive and must not be the proposed head.

## Multitask learning, fusion, consistency

Joint classification+segmentation training is attractive when masks are
available, but two failure modes recur: (i) auxiliary heads that receive no
gradient (or whose predictions are never actually consumed by the classifier),
and (ii) consistency losses that align quantities living in different label
spaces (tumor *type* distribution vs segmentation *region* probabilities).
This project addresses both directly: the predicted soft mask is pooled into
the classifier branch in the forward pass, and consistency is defined on
tumor *presence* (1 − p(No Tumor) vs noisy-OR mask presence), which is the
only quantity both tasks share semantically for BRISC. Feature fusion in the
literature spans concatenation, attention/CBAM-style gating, and
uncertainty-conditioned mixing. Attention weighting alone is not novel; the
testable claim here is narrower — gating by explicit reliability signals
(segmentation entropy, foreground mass, cross-task disagreement, image-quality
proxies) should help *under degradation*, measured by robustness retention
and selective risk, with clean accuracy explicitly not oversold.

## Uncertainty, calibration, selective prediction

MC dropout (Gal & Ghahramani 2016), deep ensembles (Lakshminarayanan et al.
2017) and temperature scaling estimate complementary uncertainty signals;
only ensembles explore independent modes, and only temperature scaling
recalibrates confidence post-hoc. Selective prediction (accept/abstain by
confidence or entropy) converts uncertainty into a risk–coverage operating
characteristic rather than a single accuracy number. For medical imaging the
relevant question is not whether uncertainty exists but whether abstention
stratifies risk under corruption and shift — the endpoint used here (AURC,
selective risk at fixed coverages, error-detection AUROC).

## Robustness and domain shift

Corruption suites (noise, blur, intensity/bias-field, resolution) and
missing-modality stress tests probe failure modes that clean test accuracy
hides. For BraTS, modality dropout measures dependence on each sequence
(notably T1c for enhancing tumor). Cross-dataset evaluation is only valid
after de-duplication when pools share source images, as BRISC/Kaggle do.

## Explainability

Grad-CAM-style saliency is included with a quantitative faithfulness check
(mass-in-mask against ground-truth masks, compared to uniform and across
models). A heatmap that does not localize the annotated tumor is reported as
such; visual plausibility is never treated as clinical interpretability.
