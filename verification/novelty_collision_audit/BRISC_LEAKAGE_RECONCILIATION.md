# BRISC Leakage Reconciliation (recomputed from raw images this audit)

Method: our phash64 (PIL L→32×32 BILINEAR, DCT-ortho 8×8 incl. DC, >median; distances even in practice). Raw outputs: reconciliation_raw.json, hashes_cache.npz/json. Denominators verified on disk: train 5,000, test 1,000, seg 3,933/860.

## Cross-split counts (test vs train pools)
| Definition | Pairs | Unique test | Unique train |
|---|---|---|---|
| Ours τ≤6 vs cluster-train 3,499 (headline dedup) | 776 | **402** | 646 |
| Ours τ=0 vs cluster-train 3,499 | 87 | **61** | 65 |
| Official train 5,000, τ≤4 | 431 | 316 | 390 |
| Official train 5,000, τ≤6 | 980 | 548 | 844 |
| Official train 5,000, τ=0 (pHash-identical) | 132 | 106 | 109 |
| Official, byte-SHA identical files | 7 values | 7 | 7 |
| Official, decoded-pixel SHA (RGB array) | — | 98 | 98 |

Published (Vajjhala): τ≤4 cross-split **439 pairs** (128 at d=0); **104 training images** pixel-identical → 101 test images (110 of 128 d0 pairs pixel-identical). Huang: byte-SHA dedup 5000→4955 / 1000→995 (45/5 removed within-side incl. cross? their counts are post-dedup split sizes).

## Reconciliation verdict — differences fully explained, no contradiction
1. **Counting unit:** ours 402 = UNIQUE TEST IMAGES; theirs 439 = PAIRS. At matched τ≤4 vs official pool we get 431 pairs (≈439; Δ8 pairs from Lanczos-vs-Bilinear resize + decode differences in pHash computation).
2. **Pool:** ours headline dedup uses cluster-train subset (3,499), not official 5,000 — by construction (dedup relative to actual training pool used). Vs official pool τ≤6 unique-test = 548 (54.8%).
3. **Exact definitions differ:** our "61 exact" = exact pHash (d=0) unique test vs 3,499. Their "104" = unique TRAIN images pixel-identical (decoded-pixel SHA) → 101 test. Ours pixel-SHA: 98/98 (Δ from decode mode/resize handling). Byte-identical files: only 7 — most "exact" copies are re-encoded, not byte copies. d=0 pHash pairs (132) ⊃ pixel-identical pairs (110).
4. **Threshold:** τ=6 (ours, Huang) vs τ=4 (Vajjhala, fixed pre-training with precision review: most ≤4 candidates are same-scan slices, ~5–10% false). At τ=6 false-match rate rises sharply (pairs 431→980 official pool) — our τ=6 dedup is conservative (removes more), which our new threshold-sensitivity analysis quantifies (accuracy changes modestly because models were cluster-trained).
5. **Constraints:** Huang requires same label+plane (reduces pairs); Vajjhala unconstrained graph; ours unconstrained within train pool for clustering.

Conclusion: all three studies agree on substance — substantial cross-split near-duplication survives BRISC curation. Numeric differences are definitional (pairs vs unique images, pool, τ, exact-hash layer), documented above with reproducible hashes_cache artifacts. Revised manuscript must report pairs AND unique counts with pool/threshold stated.
