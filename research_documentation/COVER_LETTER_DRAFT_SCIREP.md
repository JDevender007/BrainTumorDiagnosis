Dear Editors of Scientific Reports,

We submit our manuscript, "Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation in MRI: Cluster-Grouped Protocols, Fusion Ablations, and Corruption-Conditional Selective Prediction," for consideration.

Public paired brain-tumor benchmarks report accuracies near 99%, yet independent 2026 audits found hundreds of near-duplicate images shared across official train/test splits. Our study quantifies this leakage under definition-matched counting (402 of 1,000 BRISC 2025 official-test images have a ≤6-Hamming perceptual-hash neighbour in the cluster-training pool; 431 cross-split pairs at distance ≤4 versus 439 reported elsewhere) and asks which modelling conclusions survive decontamination. Under a reproducible cluster-grouped protocol, consumed-mask multitask learning significantly improves classification over classification-only training (paired p = 0.0013), while three widely assumed mechanisms — reliability-gated fusion, presence-consistency loss, and disagreement-based abstention — do not survive paired, corruption-conditional testing. Calibration collapses under strong noise in ways temperature scaling cannot repair, and conformal coverage is preserved only by inflating prediction sets. On patient-grouped BraTS 2024 (200 cases, four seeds per arm), modality-dropout training costs 0.027 mean Dice on complete inputs but improves missing-sequence Dice by up to 0.33.

We believe the work fits Scientific Reports because its contribution is methodological and evaluative: a reusable duplicate-aware protocol, definition-matched reconciliation with concurrent audits, and degradation-conditional uncertainty measurements that prior benchmark studies do not report. All experiments were executed and independently recomputed from saved predictions and masks; negative results are reported as findings.

Declarations: [AUTHOR TO COMPLETE — funding, competing interests, author contributions (CRediT), ethics/IRB statement for secondary public-data analysis, data/code availability with repository DOI, and AI-use disclosure wording per journal policy. Corresponding author: AUTHOR TO DESIGNATE.]

The manuscript has not been published or submitted elsewhere. We thank the editors and reviewers for their consideration.

Sincerely,
J. Devender and M. Vinoth
IFET College of Engineering
(jdevender007@gmail.com; vinothifet1984@gmail.com)
