# BRISC Leakage Disclosure (Phase 1C)

## Method (exact)
- Perceptual hash: DCT 8×8 low-frequency, median threshold → 64-bit pHash (datasets/phash.py).
- Near-duplicate: Hamming distance ≤ 6 (union-find clusters over official train pool 5,000: 3,311 clusters, largest 103).
- Exact duplicate check: SHA-256 of file bytes (sampled 500 train files in first audit: 0 dupes; pHash-exact train↔test matches counted separately below).
- Split: whole clusters assigned 70/15/15 seed 42 (train 3,499 / val 750 / test_local 751); 0 clusters span splits (recomputed twice, identical).

## Overlap result (recomputed twice, identical)
- Official test (1,000) vs cluster-train (3,499): **402 near-duplicates (40.2%)**, **61 exact pHash matches (6.1%)**, filename overlap 0.
- Flags saved: outputs/research_selective/dedup_flags.npz (test-order aligned).

## Metric impact (full vs deduplicated, n=598 retained)
- Reliability s42: acc .9890 → .9849; Dice .8624 → .8591 (dedup Dice from research signals .8591)
- All multitask arms (dedup table): acc .965–.985 vs full .976–.991 → inflation ≤ ~1.1 pts; Dice within .004/arm.
- Manuscript reports BOTH full and dedup everywhere (§6.1, §9, tables). Cluster-clean validation was used for all selection.

## Wording discipline
Clusters are image-level near-duplicate groups — never described as patients/subjects. Official-test absolutes always carry the contamination caveat. The contamination is inherent to BRISC's official split (pools collated from same public sources per dataset paper), not created by this project; our cluster split prevents *additional* train/val leakage beyond it.
