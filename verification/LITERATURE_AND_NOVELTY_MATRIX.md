# Literature and Novelty Matrix

Verification basis: Crossref API + arXiv API fetches performed 2026-12-10/11 during build; records in `literature/literature_database.csv` (verification column per row) and `literature/references.bib` (16 entries, verified only). This audit spot-checked the database structure and bib contents; full re-fetch of every DOI was not repeated (recorded evidence stands, flagged where provenance is indirect).

## Verified spine (13 strong + 3 via verified reference lists)
BRISC (Sci Data 2026, DOI verified Crossref, CC-BY), nnU-Net (Nat Methods 2021, Crossref), U-Net (MICCAI 2015, Crossref), Swin (ICCV 2021, Crossref 200), EfficientNet/ConvNeXt/ViT/MC-Dropout/SimCLR/UNETR(arXiv:2103.10504 — corrected from a wrong remembered ID during build)/Deep Ensembles(arXiv:1612.01474 — likewise corrected)/BraTS2024(arXiv:2405.18368)/Adam (arXiv API). ResNet/DenseNet/BraTS-benchmark DOIs via verified papers' reference lists (direct Crossref fetch was rate-limited 429 at build time — re-verify before submission).

## Explicitly unverified (excluded from .bib)
- Temperature scaling (Guo et al.): method implemented; bibliographic record not verified in-project. **Next action: verify DOI/PMLR record before citing.**
- Selective classification (Geifman & El-Yaniv): remembered arXiv ID proved WRONG during build (fetched an unrelated physics paper — caught by verification, not propagated). **Record must be sourced correctly before citing.**
- Swin-UNETR: excluded pending verification.

## Novelty matrix (summary; full text in literature/novelty_analysis.md)
| Prior work | Overlap with this project | Difference claimed here | Evidence |
|---|---|---|---|
| Uncertainty/attention-gated fusion family | Gate conditioned on seg entropy (ATGFM-like) | Disagreement+quality signals; predicted-mask consumption; corruption-primary endpoints | Falsified empirically (MRRS) and reported as negative — no novelty claim retained for the gate |
| Cross-task consistency (type↔region KL variants in wild) | Joint cls+seg training | Presence-space alignment (semantically valid label space) | Neutral effect measured (p=1.0 paired) — reported, not claimed as gain |
| MC dropout / ensembles / temperature / selective prediction | Methods themselves | Paired decontaminated evaluation under corruption on BRISC | Methods cited as established; contribution is protocol+measurement |
| BRISC benchmark papers | Same dataset/task | Cluster-grouped split + dedup reporting (40.2% test overlap quantified) | Manifest + recomputation evidence |

**Verdict:** Novelty as architecture = NOT SUPPORTED (honestly withdrawn). Novelty as evaluation protocol + negative-result documentation = supported by evidence. Manuscript framing matches this (no SOTA/superiority claims — grep-verified).

## Update 2026-12-11 (second audit)
Literature expanded (novelty phase): literature_matrix.csv (26 records), novelty_comparison.csv, updated_related_work.md, citation_verification.md, rejected_novelty_claims.md. Guo et al. (arXiv:1706.04599) and Geifman & El-Yaniv (arXiv:1705.08500) verified and added to references.bib (now 28 entries). Closest prior work: MELBA 2026 glioma task-aware UQ (composite negative), EGTA-KD/TED (MedIA uncertainty fusion), FedTumor seg-guided head, Kaliaperumal degradation UQ, MMA-LTS. Novelty verdict unchanged: architecture claim rejected; protocol/evaluation contribution stands. ResNet/DenseNet/BraTS-benchmark DOIs remain indirect-provenance (direct re-verify pending, CRITICAL_FIXES F2).
