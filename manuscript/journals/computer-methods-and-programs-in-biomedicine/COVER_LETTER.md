Dear Editors of Computer Methods and Programs in Biomedicine,

We submit for your consideration our manuscript, "A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions", for publication as a research article.

Public paired brain-tumor benchmarks report accuracies near 99%, yet independent 2026 audits found hundreds of near-duplicate images shared across official train/test splits. Our study quantifies this leakage under definition-matched counting and asks which modeling conclusions survive decontamination. Under a reproducible cluster-grouped protocol, consumed-mask multitask learning significantly improves classification over classification-only training (paired p = 0.0013), while three widely assumed mechanisms -- reliability-gated fusion, presence-consistency loss, and disagreement-based abstention -- do not survive paired, corruption-conditional testing. Calibration collapses under strong noise beyond repair by temperature scaling, and conformal coverage is preserved only by inflating prediction sets. On patient-grouped BraTS 2024 (200 cases, four seeds per arm), modality-dropout training costs 0.027 mean Dice on complete inputs but gains up to 0.331 under missing sequences. The BraTS evaluation was executed at full scale and every reported number was independently recomputed from saved predictions and masks (zero aggregate difference).

We believe the work fits Computer Methods and Programs in Biomedicine because of its focus on computational methods, reproducibility and medical image analysis. Its contribution is methodological and evaluative: a reusable duplicate-aware protocol, definition-matched reconciliation with concurrent audits, and degradation-conditional uncertainty measurements that prior benchmark studies do not report. Negative results are reported as findings, and no patient-level or clinical claims are made.

The manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the submission and declare no competing interests. [AUTHOR TO COMPLETE: funding statement, corresponding author, CRediT contributions, ethics statement, data/code availability, AI-use disclosure wording per journal policy.]

Thank you for your consideration.

Sincerely,
J. Devender and M. Vinoth
IFET College of Engineering, India
jdevender007@gmail.com; vinothifet1984@gmail.com
