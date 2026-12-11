# TMI Reference Verification

Bibliography: literature/references.bib — **30 entries** (28 prior + 2 added this phase after direct verification). Full audit trail: verification/final_development/FINAL_REFERENCE_AUDIT.md + DOI_VERIFICATION.md. IEEE-style list generated into the TMI draft (≤6 authors listed in full, else first + et al.; vol/issue/pages where verified; DOIs where record-verified).

## Directly verified this phase (new records fetched)
1. **DARE-FUSE** — VERIFIED via Crossref works/10.1038/s41746-026-02365-3 direct record: Liu, Sun, Niu, Wang, Yue, Zhang, Li, Guan, Zhang & Jia, "DARE-FUSE: Domain Aligned Evidence Guided Learning for Joint Brain Tumor MRI Segmentation and Classification," npj Digital Medicine, vol. 9, no. 1, art. 178, 2026, DOI 10.1038/s41746-026-02365-3 (published-online 2026-02-02). HIGHLY relevant (joint seg+cls). Cited in TMI draft §II generically (title-scoped claim only — no invented results). Bib key liu2026darefuse.
2. **Conformal prediction** — VERIFIED via arXiv API record: Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv:2107.07511 (2021). Cited as future-work alternative in §II (not implemented — stated). Bib key angelopoulos2021conformal. No journal/DOI claimed beyond the arXiv record.

## Previously verified (28)
Direct-Crossref: ResNet (10.1109/CVPR.2016.90, pp.770–778), DenseNet (10.1109/CVPR.2017.243, pp.2261–2269), BraTS benchmark (10.1109/TMI.2014.2377694, TMI 34(10):1993–2024), BRISC (10.1038/s41597-026-06753-y, CC-BY). API-record verified: nnU-Net, U-Net, Swin, EfficientNet, ConvNeXt, ViT, Gal MC-dropout, SimCLR, UNETR, ensembles, BraTS2024, Adam, Guo calibration, Geifman selective, MELBA'26, EGTA-KD, TED, + labelled preprints (MMA-LTS, SASP, FedTumor, PULSE, confidence-shift, degradation). Corrections applied earlier (UNETR/ensemble arXiv IDs, Geifman ID trap discarded).

## Remaining reference risks
- ~24 entries verified at API-record level (not publisher-page level) — acceptable for submission but owner may spot-check top-10 cited.
- Several 2026 preprints: ensure status matches final publication state at submission time (re-verify dates).
- IEEE format check at template pass (abbreviations of journal names per IEEE list).
No DOI invented anywhere; every DOI above was read from a Crossref/arXiv record this project.
