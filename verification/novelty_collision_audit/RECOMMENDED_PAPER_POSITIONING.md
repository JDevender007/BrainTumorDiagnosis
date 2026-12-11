# Recommended Paper Positioning (post-collision)

## Framing (replace current leakage-first framing)
"An independent replication and extension of duplicate-aware BRISC evaluation: we reproduce cross-split near-duplicate contamination under matched definitions (reconciled with Vajjhala et al. and Huang et al.), and extend the audit to (i) consumed-mask multitask fusion/consistency comparisons neither study performs, (ii) corruption-conditional selective-prediction and calibration-collapse measurements, (iii) threshold-sensitivity of de-duplicated scores, and (iv) a BraTS modality-dropout pilot. Three pre-specified (project-documented) hypotheses were falsified; we report mechanisms."

Title suggestion: "Replicating and extending duplicate-aware BRISC evaluation: consumed-mask multitask testing, corruption-conditional selective prediction, and threshold-sensitive decontamination" — no first/novel claims.

## Mandatory text corrections (exact replacements)
- "pre-registered" (×5) → "specified in project documentation prior to the selective-prediction experiments (no external registration)"
- Any "first/unique leakage quantification" language → cite Vajjhala et al. (Information 2026) + Huang et al. (Front. Med. 2026) as prior/concurrent reports; our counts as replication with reconciliation table (pairs + unique, pools, τ).
- Every "402 (40.2%)" → "402 unique test images with a τ≤6 near-duplicate in the 3,499-image cluster-training pool (776 pairs; 548 unique test images vs the full 5,000-image official training pool)".
- Add threshold-sensitivity + conformal results (RESEARCH_CONTRIBUTION_REDESIGN) as new Results subsections; add both papers to references (bib entries added this audit).
- Disclose image-level (not group) bootstrap as limitation vs Vajjhala group bootstrap.

## Venue guidance
Scientific Reports remains suitable IF reframed as replication+extension (soundness model tolerates incremental). IEEE JBHI/TMI: still not recommended (novelty screens). MELBA / Information / Frontiers-style evaluation venues are natural homes given collision papers' venues. Decision B stands regardless of venue.
