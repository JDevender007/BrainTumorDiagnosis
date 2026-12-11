# Leakage-Aware Evaluation of Joint Brain Tumor Classification and Segmentation Under Image Degradation: A Pre-Registered Falsification Study on BRISC 2025 and a BraTS 2024 Subset

**Author:** Devender J. [affiliation, department, address, and professional email TO CONFIRM by author — see footnote requirement in the audit]

**Status:** T-MI-structured draft v1 (separate from the original manuscript). All quantitative claims trace to committed run artifacts. Original manuscript preserved unchanged.

## Abstract
Joint brain tumor classification and segmentation from magnetic resonance imaging is often evaluated on pooled image-level splits that leak near-duplicate images between training and test partitions, and on clean images only. We studied a publicly released paired dataset of 6,000 T1-weighted slices (classification training 5,000; test 1,000) under a near-duplicate-cluster-grouped protocol (3,311 perceptual-hash clusters; grouped 70/15/15 split with no cluster spanning partitions; official test reserved for final evaluation), and we quantified the leakage inherent to the official split: 402 of 1,000 official-test images (40.2%) have a near-duplicate in training. We pre-registered three hypotheses — that explicit reliability signals improve gated fusion, that tumor-presence consistency improves joint learning, and that classifier–segmentation disagreement improves selective prediction under corruption — and evaluated them with paired statistics, a 30-cell corruption grid, validation-fitted calibration, and de-duplicated test metrics throughout. All three hypotheses were falsified or neutral: concatenation matched or exceeded gated fusion, consistency was neutral on clean data and worse under corruption, and disagreement-based abstention was worse than classification entropy (paired de-duplicated difference +0.006 in risk-coverage area, 95% confidence interval [-0.001, 0.015]). Multitask training nonetheless exceeded classification-only training (paired p=0.0013), ensembles with temperature scaling calibrated well on clean data but not under strong noise, and modality-dropout training on a 24-case volumetric subset traded 0.02 clean Dice for substantially better missing-modality robustness. No clinical claim is made.

**Index Terms**—Brain tumor segmentation, classification, leakage, selective prediction, calibration, robustness.

## I. Introduction
Brain tumor management depends on both typing lesions and delineating them in magnetic resonance (MR) imaging. Paired public data now permit joint classification and segmentation study at scale, yet three methodological problems recur. First, image-level random splits leak: the same examination re-encoded under different planes or augmentations can appear in both training and test partitions, inflating reported accuracy. Second, auxiliary segmentation heads are frequently trained but never consumed by the classifier, so claimed "multitask" benefit is untested. Third, fusion and consistency mechanisms are usually evaluated on clean images only, although acquisition noise, motion, bias field, and missing sequences are routine failure modes.

This paper is a pre-registered evaluation study, not a claim of a superior architecture. We built a decontaminated protocol for the BRISC 2025 paired dataset, implemented a reliability-gated multitask network alongside matched concatenation and attention fusion, a semantically valid tumor-presence consistency loss, and a discrepancy-based selective-prediction study under corruption, and reported every endpoint on both the full official test and a de-duplicated subset. A separate volumetric arm on a 24-case BraTS 2024 subset quantifies missing-modality behavior of a standalone 3D U-Net with and without modality-dropout training. Where pre-registered hypotheses failed, we report the failure with diagnostics rather than reframing post hoc.

## II. Related Work
Joint segmentation and classification for brain tumor MR imaging has recently been pursued with domain-alignment and evidence-guided learning (DARE-FUSE [29]), while volumetric segmentation benchmarks (BraTS) and self-configuring pipelines (nnU-Net) define the segmentation state of practice, and U-Net remains the reference architecture. Backbones used here (ResNet, DenseNet, EfficientNet, ConvNeXt, Swin) are established image-classification families. Uncertainty quantification follows Monte-Carlo (MC) dropout, deep ensembles, and temperature scaling; selective classification follows the risk–coverage framework, with conformal prediction [30] as a complementary distribution-free alternative that we discuss but do not implement. Recent evaluation-oriented work has questioned composite uncertainty scores and calibration transfer under shift; our corruption-conditional tests extend those questions to a decontaminated paired benchmark. Full verified bibliography: Section References (30 entries; preprints labelled as such).

## III. Research Contributions
1) A near-duplicate-cluster-grouped split for BRISC (3,311 clusters) with quantified official-split overlap (402/1,000 near-duplicate; 61 exact perceptual-hash matches) and full/de-duplicated reporting for every arm. 2) A matched comparison of gated, concatenation, attention, and consistency multitask fusion (three seeds each) with paired statistics — concluding that the gated mechanism does not outperform simpler fusion. 3) A corruption-conditional selective-prediction study showing cross-task disagreement adds no value beyond classification entropy. 4) A volumetric missing-modality ablation (standard vs modality-dropout) on a patient-disjoint 24-case subset, reported as pilot-scale evidence.

## IV. Materials and Datasets
**BRISC 2025** (Fateh et al., Scientific Data, 2026; CC BY 4.0): 6,000 T1 slices; classification train 5,000 (Glioma 1,147; Meningioma 1,329; Pituitary 1,457; No Tumor 1,067), test 1,000 (254/306/300/140); segmentation 3,933 training and 860 test tumor-slice pairs with binary masks. No patient identifiers exist; all 2D inference is image-level, and no patient-level independence is claimed anywhere in this paper. **Splitting:** perceptual hash (8x8 discrete cosine transform, Hamming distance <=6, union-find) over the 5,000 training images yields 3,311 clusters (largest 103), assigned whole to train/validation/local-test (3,499/750/751, seed 42) with zero clusters spanning partitions; the official test is never used for selection, threshold, or calibration fitting. By the same hash, 402/1,000 official-test images match the cluster-training pool (near-duplicate) and 61 match exactly; de-duplicated evaluation retains 598 images. **BraTS 2024 subset:** post-treatment glioma, four modalities (native T1, contrast T1, T2, FLAIR), labels background, necrotic/non-enhancing core, edema, enhancing tumor, resection cavity; regions whole tumor (WT), tumor core (TC), enhancing tumor (ET). The local 200-case copy was reduced to a patient-disjoint 24-case subset (16 train/4 validation/4 test) for budget reasons; the full 200-case protocol is documented but was not executed, and the local copy's access route and data-use documentation remain unresolved (Section XII). Internal and Kaggle pools present on disk were excluded from all training and claims due to undocumented provenance and 74--95% source overlap with BRISC.

## V. Methodology
**2D model.** Shared encoder (DenseNet-121 default; ImageNet-pretrained) feeds a U-Net-style decoder; the predicted soft foreground probability (never the ground-truth mask) is pooled with encoder features. Fusion variants: reliability gating g = sigmoid(MLP[segmentation entropy, foreground mass, |preliminary presence - mask presence|, contrast, sharpness]) with fused = g * seg-features + (1-g) * global features; concatenation; attention pooling; and a consistency arm adding the presence loss. **Losses.** L = Lcls(CE/focal) + 0.5*Lseg(Dice+BCE) + lambda_cons*Lpresence + lambda_rel*Lrel. Presence aligns classifier tumor probability (1 - softmax[NoTumor]) with noisy-OR segmentation presence under stop-gradients in both directions, with explicit empty-mask semantics. **3D model.** Separate InstanceNorm 3D U-Net (1.40M parameters at base width 16), per-case per-modality z-score within the brain mask, 96^3 patches, sliding-window inference; modality-dropout arm zeros each sequence independently with probability 0.3 during training. **Uncertainty/selective.** MC dropout (20 passes, BatchNorm in eval mode, dropout reactivated), three-seed ensembles, validation-fitted temperature scaling, and risk--coverage/AURC with thresholds fitted on validation only. **Explainability.** Grad-CAM and Grad-CAM++ on the encoder feature map, scored by mass-in-mask against ground-truth tumor masks versus a uniform baseline.

## VI. Experimental Setup
AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, at most 30 epochs, early stopping (patience 7) on validation macro-F1, batch 32, automatic mixed precision, gradient clipping 1.0; seeds 42--44 for primary arms, seed 42 for single-seed baselines (labelled). Preprocessing: 224x224 resize (bilinear image, nearest mask, mask threshold >=128), fixed ImageNet normalization, mask-aligned horizontal flip and mild color jitter on training only; corruptions (10 types x 3 severities: Gaussian/shot/impulse noise, Gaussian/motion blur, brightness, contrast, pixelate, JPEG-like, bias field) applied in [0,1] pixel space at evaluation except for the labelled BraTS training ablation. Metrics: accuracy, macro precision/recall/F1, weighted F1, OvR ROC/PR-AUC, MCC, kappa, per-class sensitivity/specificity, ECE(15), Brier, NLL; Dice/IoU with both-empty convention, sensitivity/specificity/precision, relative volume difference; BraTS per-region Dice, HD95 and ASSD (mm, 1mm isotropic). Statistics: 2,000-sample paired bootstrap and McNemar exact tests (image/cluster unit for BRISC; case unit for BraTS) with Holm correction; DeLong test for paired AUCs.

## VII. Results
**Main (official test n=1,000; meanSD, 3 seeds; de-duplicated accuracy in brackets where computed).** Reliability 0.9857±0.0035 acc, Dice 0.8577; consistency 0.9863±0.0038, Dice 0.8516; concatenation 0.9873±0.0032, Dice 0.8600; attention 0.9800±0.0035, Dice 0.8508; DenseNet-121 classification-only 0.9770±0.0035; single-seed classification-only: ConvNeXt-Tiny 0.9840, EfficientNetV2-S 0.9810, ResNet50 0.9800, Swin-T 0.9650. De-duplicated accuracies across multitask arms span 0.965--0.985 (vs 0.976--0.991 full), i.e. leakage inflation is at most ~1.1 points after cluster-grouped training; de-duplicated Dice is within 0.004 per arm. Only multitask-vs-classification-only differences survive Holm correction (e.g. reliability vs DenseNet-only p=0.0013); no fusion-vs-fusion difference is significant.
**BraTS subset (patch 96; test n=4 cases).** Standard: WT/TC/ET Dice 0.844/0.724/0.813 (mean 0.793), HD95 19.0/33.6/3.2 mm. Modality-dropout: 0.830/0.705/0.780 (mean 0.772). Local patch-64 recomputation with saved masks (mean Dice 0.712; WT/TC/ET 0.743/0.665/0.728) reproduced same-run aggregates exactly (difference 0.0) and gives ASSD WT 6.99, TC 11.08, ET 4.20 mm.
**Efficiency.** Reliability model 18.43M parameters, 67.8 ms/batch-1 latency on an RTX 3050 (local), 74.4 MB checkpoint.

## VIII. Statistical Analysis
Thirty-six paired comparisons use exact McNemar tests and 2,000x paired bootstrap with Holm correction; effect sizes are reported with intervals. For tumor-vs-no-tumor discrimination on the official test, reliability, concatenation, and attention all attain AUC 1.000 — the comparison is saturated (zero placement variance), so DeLong differences between multitask arms are non-estimable (z undefined), a direct consequence of the contaminated, near-separable test ceiling. Reliability vs DenseNet classification-only gives AUC difference p=0.41 (not significant). We therefore make no superiority claim from these AUCs; the supported multitask advantage rests on the paired accuracy/error tests above. BRISC resampling is image/cluster-level only; BraTS resampling is case-level (n=4 test — pilot-scale, no generalization claim).

## IX. Robustness and Calibration
Mean retention (MRRS, validation, seed 42): ConvNeXt 0.840 > attention 0.793 > Swin 0.776 > concatenation 0.761 > reliability 0.743 > ResNet50 0.732 > consistency 0.713 > DenseNet-cls 0.695 > EfficientNetV2-S 0.652. The gate is near-constant (0.53±0.007 on clean test) and does not modulate under corruption — the mechanism of its failure. Clean calibration is good (ECE ~0.010; ensembles 0.005--0.014 after temperature scaling; MC-entropy error-detection AUROC 0.78--0.97) but collapses under strong Gaussian noise (validation ECE 0.010 -> 0.632; temperature scaling recovers only to 0.587). Under corruption, all-signals abstention is worse than classification entropy in every multitask arm (e.g. reliability AURC 0.130 vs 0.119); de-duplicated paired difference +0.006, 95% CI [-0.001, 0.015]. Synthetic corruption results are not evidence of external-site generalization, and none is claimed.

## X. Explainability and Failure Analysis
Grad-CAM mass-in-mask on a seeded random 119-slice tumor sample is 0.0639 vs 0.0187 uniform (lift 3.56x; glioma 2.12x, meningioma 5.28x, pituitary 0.94x — no pituitary localization); an earlier convenience sample gave 1.83x, demonstrating sample-selection sensitivity, disclosed here. In a new head-to-head on 24 seeded tumor slices, Grad-CAM lift (3.01x) exceeded Grad-CAM++ lift (2.05x). Absolute mass remains small; heatmaps are not clinical interpretability. Failure panels (lowest-confidence errors) are dominated by low-confidence, boundary, and small-tumor cases; corruption failures concentrate in contrast reduction and blur; BraTS failures concentrate in ET under T1c removal and WT under T2/FLAIR removal (mean Dice 0.680 vs 0.529 with modality-dropout training when T2/FLAIR is zeroed).

## XI. Discussion
The defensible contributions are methodological-evaluative: a reusable decontamination protocol with quantified official-split leakage, and three pre-registered negative results (gating, consistency, disagreement-selective) with mechanistic diagnostics (gate saturation from noisy-OR presence; supervision misalignment of the IoU-based reliability target). What is supported: consumed-mask multitask training beats classification-only; entropy/ensemble selective prediction works on clean data; modality-dropout training buys missing-sequence robustness at small clean cost. The saturated AUC ceiling on the official test is itself evidence that contaminated benchmarks cannot rank these systems — de-duplicated, cluster-grouped evaluation is required.

## XII. Limitations
(1) BRISC official test contains 40.2% near-duplicates of training images; absolute official-test scores are optimistic (de-duplicated companions reported throughout; contamination is inherent to the official split, not created here, and is not claimed eliminated). (2) BRISC has no patient identifiers; no patient-level independence or inference is claimed for 2D tasks. (3) BraTS evidence is a 24-case subset with 4 test cases (pilot-scale; HD95/ASSD are exploratory), the full 200-case protocol was not executed, and the local copy's access/licence documentation is unresolved — no BraTS result should be read as clinical validation. (4) No external-site or external-dataset validation exists in this study. (5) Historical MC-dropout raw passes were not persisted during the original runs (verified aggregates retained; export procedure added and demonstrated). (6) A ViT-B/16 classifier was implemented during revisions but not trained; it is not evaluated here. (7) Synthetic corruptions do not establish scanner/site generalization.

## XIII. Conclusion
Under leakage-aware evaluation, explicit reliability gating, presence consistency, and disagreement-based abstention do not outperform simpler fusion or entropy-based abstention, while multitask supervision, ensembling with temperature scaling, and modality-dropout training provide measurable, statistically supported benefits in their respective regimes. We recommend near-duplicate-cluster-grouped splitting and de-duplicated reporting as minimum practice for paired brain-tumor benchmarks.

## Acknowledgment
[TO CONFIRM before submission: affiliations/e-mails in first-page footnote per IEEE template; funding statement or "no external funding"; conflict-of-interest statement (including any cloud-compute credit disclosure); author contributions (CRediT); and the IEEE-required AI-use disclosure identifying the AI system(s) used and the sections affected. No entry in this paragraph may be submitted as-is.]

## References
[1] A. Fateh et al., "BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification," Scientific Data, vol. 13, pp. 361, 2026, doi: 10.1038/s41597-026-06753-y.

[2] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein, "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation," Nature Methods, vol. 18, pp. 203--211, 2021, doi: 10.1038/s41592-020-01008-z.

[3] O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2015, vol. 9351, pp. 234--241, 2015, doi: 10.1007/978-3-319-24574-4_28.

[4] Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," IEEE/CVF International Conference on Computer Vision (ICCV), 2021, doi: 10.1109/ICCV48922.2021.00986.

[5] M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," International Conference on Machine Learning (ICML), 2019, arXiv:1905.11946.

[6] Z. Liu, H. Mao, C. Wu, C. Feichtenhofer, T. Darrell, S. Xie, "A ConvNet for the 2020s," IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022, arXiv:2201.03545.

[7] A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," International Conference on Learning Representations (ICLR), 2021, arXiv:2010.11929.

[8] Y. Gal, Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," International Conference on Machine Learning (ICML), 2016, arXiv:1506.02142.

[9] T. Chen, S. Kornblith, M. Norouzi, G. Hinton, "A Simple Framework for Contrastive Learning of Visual Representations," International Conference on Machine Learning (ICML), 2020, arXiv:2002.05709.

[10] A. Hatamizadeh et al., "UNETR: Transformers for 3D Medical Image Segmentation," IEEE Winter Conference on Applications of Computer Vision Workshops (WACV), 2022, arXiv:2103.10504.

[11] B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," Advances in Neural Information Processing Systems (NeurIPS), 2017, arXiv:1612.01474.

[12] M. C. de Verdier, R. Saluja, L. Gagnon, et al., "The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI," arXiv preprint, 2024, arXiv:2405.18368.

[13] K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770--778, 2016, doi: 10.1109/CVPR.2016.90.

[14] G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger, "Densely Connected Convolutional Networks," IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2261--2269, 2017, doi: 10.1109/CVPR.2017.243.

[15] B. H. Menze, et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," IEEE Transactions on Medical Imaging, vol. 34, pp. 1993--2024, 2015, doi: 10.1109/TMI.2014.2377694.

[16] D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," International Conference on Learning Representations (ICLR), 2015, arXiv:1412.6980.

[17] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks," International Conference on Machine Learning (ICML), 2017, arXiv:1706.04599.

[18] Y. Geifman, R. El-Yaniv, "Selective Classification for Deep Neural Networks," Advances in Neural Information Processing Systems (NeurIPS), 2017, arXiv:1705.08500.

[19] G. E. Mosquera Rojas, S. R. van der Voort, C. M. Pirkl, S. Kaushik, M. Smits, S. Klein, "Towards Trustworthy AI for Glioma Diagnosis: A Task-Aware Evaluation of Uncertainty Quantification," Machine Learning for Biomedical Imaging (MELBA), 2026, doi: 10.59275/j.melba.2026-456d.

[20] J. Zhao, S. Li, "When evidence modeling meets knowledge distillation: Towards reliable contrast-enhanced knowledge distillation for non-contrast medical image segmentation," Medical Image Analysis, vol. 105, pp. 103677, 2025, doi: 10.1016/j.media.2025.103677.

[21] Z. Zhu, X. Ma, W. Wang, et al., "Boosting Knowledge Diversity, Accuracy, and Stability via Tri-Enhanced Distillation for Domain Continual Medical Image Segmentation," Medical Image Analysis, vol. 94, pp. 103112, 2024, doi: 10.1016/j.media.2024.103112.

[22] S. Lee, H. Kim, S. Hong, D. Han, M. Yi, "Missing Modality-Aware Calibration for Trustworthy Brain Tumor Segmentation," arXiv preprint (MICCAI 2026 poster), 2026, arXiv:2610.11419.

[23] P. Kaliaperumal, M. Kaliaperumal, "Trustworthy Medical Segmentation: Uncertainty-Aware U-Net Evaluation Under Clinical Image Degradation," arXiv preprint, 2026, arXiv:2607.22727.

[24] P. Patil, A. Jain, A. Krishnan, "Beyond the Performance Illusion: Structure-Aware Stratified Partitioning and Curriculum Distributionally Robust Optimization for Spatially Correlated Domains," arXiv preprint, 2026, arXiv:2607.02055.

[25] P. Jena, P. Mohanty, U. C. Pati, "FedTumor-IoMT: Federated Learning-Aided Brain Tumor Diagnosis on Resource-Constrained Edge IoMT Devices," arXiv preprint, 2026, arXiv:2611.32952.

[26] H. Zhang, S. Lam, Y. Lin, N. Chen, M. Li, "When Should We Trust Medical Image Models? Evaluating Confidence Reliability under Cross-Dataset Shift," arXiv preprint, 2026, arXiv:2611.29955.

[27] G. Tripodi, A. De Rosis, S. Rezaeiravesh, et al., "Uncertainty-driven training for three-dimensional calibrated lung nodule classification," Artificial Neural Networks and Machine Learning (ICANN), 2026, doi: 10.1007/978-3-032-38407-2_21.

[28] N. Sizemore, G. Liang, "PULSE: Single-Pass Pixel-Level Uncertainty for Medical Image-to-Image Models with a Beta Output Head," arXiv preprint, 2026, arXiv:2611.36411.

[29] Y. Liu et al., "DARE-FUSE: Domain Aligned Evidence Guided Learning for Joint Brain Tumor MRI," npj Digital Medicine, vol. 9, no. 1, pp. 178 (article number), 2026, doi: 10.1038/s41746-026-02365-3.

[30] A. N. Angelopoulos, S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv preprint, 2021, arXiv:2107.07511.
