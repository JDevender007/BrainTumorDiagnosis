# Scientific Integrity Audit (flags; no fabricated data found)

| # | Check | Finding | Severity / action |
|---|---|---|---|
|I1|Dataset version/counts|BRISC 6000 (5000/1000), seg 3933/860 verified on disk this audit ✓|OK|
|I2|Terminology "pre-registered"|×5 in SciRep ms; unverifiable externally (PRE_REGISTRATION_VERIFICATION)|MAJOR wording — replace before submission|
|I3|Dedup pool definition|Headline dedup (402/n=598) is vs cluster-train 3,499 at τ=6; vs official 5,000 τ=6 unique-test=548. Manuscripts must state pool+τ wherever 402/598 appear|MODERATE — disclose; threshold sensitivity now available|
|I4|Threshold aggressiveness|τ=6 removes 54.8% of test vs official pool; A τ=4 precision-reviewed (5–10% false). Ours lacks pair-precision review|MODERATE — cite A precision analysis; present τ-sensitivity table|
|I5|Statistical units|BRISC image-level bootstrap (A uses GROUP bootstrap — stronger for clustered test). Ours paired image bootstrap + cluster-aware selective study partially compensates; limitation must be stated|MINOR-MODERATE — disclose; group bootstrap possible from stored probs (future)|
|I6|Holm/DeLong|Holm over 36 ✓; DeLong saturation honestly non-estimable ✓ p=.41 preserved ✓|OK|
|I7|BraTS counts|Subset 16/4/4 cases = 16/4/4 patients verified from manifest (test IDs 02063/02066/02143/02609) ✓; earlier "27/5/7" error fixed in new ms drafts, original preserved|OK (corrected copies)|
|I8|Seg sample counts|Manuscript "4,793 tumor slices" = 3933+860 ✓|OK|
|I9|External/clinical claims|None in SciRep ms (grep: clinically validated 0) ✓|OK|
|I10|Calibration terminology|ECE15 top-label stated; clean vs corrupted separated ✓|OK|
|I11|Data availability/licence|BRISC CC-BY verified; BraTS unresolved stated ✓|OK (owner action outstanding)|
|I12|References/DOI|28→32 with DARE-FUSE/conformal + 2 collision papers added this audit (DOIs read from Crossref records); collision papers MUST be cited in revision|ACTION — update ms bibliography|
|I13|AUC saturation|Explained, no superiority claimed ✓|OK|
|I14|Confidence intervals|Paired CIs reported for primary comparisons ✓; BraTS n=4 no CI claims ✓|OK|

Overall: no fabrication, no hidden negatives, no patient-level/clinical overclaim. Two mandatory wording/disclosure corrections (I2, I3/I4) + citation updates (I12) before submission. Decision impact: supports B (incremental, correctable), not D.
