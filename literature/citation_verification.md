# Citation Verification Log

Verified 2026-12-10/11 via Crossref API and arXiv API (title/author/year/venue/DOI-or-ID read from API records, not memory).

## Verified (in references.bib)
| Citation | Source of verification | Identifier |
|---|---|---|
| Fateh et al. BRISC | Crossref work record (full abstract/authors/license CC-BY) | DOI 10.1038/s41597-026-06753-y, Sci Data 13:361 (2026) |
| Isensee et al. nnU-Net | Crossref | DOI 10.1038/s41592-020-01008-z, Nat Methods 18:203–211 (2021) |
| Ronneberger et al. U-Net | Crossref | DOI 10.1007/978-3-319-24574-4_28, MICCAI 2015 |
| Liu et al. Swin | Crossref (200) | DOI 10.1109/ICCV48922.2021.00986 |
| Tan & Le EfficientNet | arXiv API | arXiv:1905.11946 (ICML 2019) |
| Liu et al. ConvNeXt | arXiv API | arXiv:2201.03545 (CVPR 2022) |
| Dosovitskiy et al. ViT | arXiv API | arXiv:2010.11929 (ICLR 2021) |
| Gal & Ghahramani MC Dropout | arXiv API | arXiv:1506.02142 (ICML 2016) |
| Chen et al. SimCLR | arXiv API | arXiv:2002.05709 (ICML 2020) |
| Hatamizadeh et al. UNETR | arXiv API title search | arXiv:2103.10504 (WACV 2022) — **corrected ID** (2103.10575 is an unrelated quantum-walks paper) |
| Lakshminarayanan et al. Deep Ensembles | arXiv API author search | arXiv:1612.01474 (NeurIPS 2017) — **corrected ID** (1611.27192 does not resolve) |
| de Verdier et al. BraTS2024 | arXiv API title search | arXiv:2405.18368 (2024) |
| Kingma & Ba Adam | arXiv API | arXiv:1412.6980 (ICLR 2015) |
| Guo et al. Calibration | arXiv API title search 2026-12-11 | arXiv:1706.04599 (ICML 2017) — **previously [VERIFY], now verified** |
| Geifman & El-Yaniv Selective | arXiv API title search 2026-12-11 | arXiv:1705.08500 (2017) — **previously [VERIFY]; correct ID is 1705.08500** (1705.08345 is an unrelated atomic-physics paper, caught and discarded) |
| Mosquera Rojas et al. MELBA 2026 | arXiv API (journal DOI in record) | DOI 10.59275/j.melba.2026-456d |
| Zhao & Li EGTA-KD | arXiv API (DOI in record) | DOI 10.1016/j.media.2025.103677 |
| Zhu et al. TED | arXiv API (DOI in record) | DOI 10.1016/j.media.2024.103112 |
| Lee et al. MMA-LTS | arXiv API | arXiv:2610.11419 (MICCAI 2026 poster) |
| Kaliaperumal degradation UQ | arXiv API | arXiv:2607.22727 |
| Patil et al. SASP | arXiv API | arXiv:2607.02055 |
| Jena et al. FedTumor | arXiv API | arXiv:2611.32952 |
| Zhang et al. confidence shift | arXiv API | arXiv:2611.29955 |
| Tripodi et al. uncertainty training | arXiv API (DOI in record) | DOI 10.1007/978-3-032-38407-2_21 |
| Sizemore & Liang PULSE | arXiv API | arXiv:2611.36411 |
| ResNet / DenseNet / BraTS-benchmark DOIs | Via verified reference lists (BRISC CR29/CR30; nnU-Net CR38) | Direct Crossref fetch was 429 rate-limited at build time — **re-verify DOIs directly before submission** (listed as indirect provenance in bib comments) |

## Not verified / excluded
- Swin-UNETR: no record verified in either round — excluded from bib (discussed as family only).
- Any venue/volume/page details not present in API records above (e.g. MELBA volume) are omitted rather than guessed.

## Corrections log (memory-vs-source discrepancies caught by verification)
1. UNETR arXiv ID 2103.10575 → wrong paper; correct **2103.10504**.
2. Deep Ensembles arXiv ID 1611.27192 → does not resolve; correct **1612.01474**.
3. Selective classification ID 1705.08345 → unrelated physics paper; correct **1705.08500**.
4. BraTS2024 guessed ID 2405.10382 → wrong paper; correct **2405.18368**.
Lesson recorded: never cite from memory; every ID above was read from an API record.
