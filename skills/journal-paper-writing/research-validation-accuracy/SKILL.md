---
name: research-validation-accuracy
description: Research validation and scientific accuracy: experimental reproducibility, dataset verification, data integrity assessment, statistical significance testing, baseline comparison, performance metric validation, error analysis, ablation analysis, result consistency verification, research claim verification, evidence-based writing, and research ethics compliance. Use when verifying that every reported result recomputes from artifacts and every claim is supported before writing or submitting.
---

<!-- Generated 2026-12-14 as part of the journal-paper-writing skills pack.
     Ethics: original, verified content only; disclose AI assistance per journal policy. -->

# Research Validation & Scientific Accuracy

## When to use
- Pre-writing verification of results
- Auditing a draft's claims against artifacts
- Reproducibility/ethics sign-off before submission

## Workflow
1. **Experimental reproducibility.** Re-run or recompute from committed artifacts: configs, seeds, split manifests, checkpoints, stored predictions. Record environment (versions, hardware) and known non-determinism.
2. **Dataset verification.** Provenance, licence/access route, sizes, label definitions, split integrity (no leakage across partitions by construction: patient/cluster/group checks), dedup audit where applicable.
3. **Data integrity assessment.** Checksums/hashes where available; missing/corrupt file scan; label sanity (ranges, class balance); train/test contamination measurement with stated pool/threshold.
4. **Performance metric validation.** Recompute headline metrics from saved predictions/masks with independent code path; report diff vs stored aggregates (target 0.0). State empty-class/empty-mask conventions.
5. **Statistical significance testing.** Paired tests matched to design (McNemar/bootstrap/permutation), unit of analysis correct (image vs case vs patient), multiplicity correction, effect sizes and CIs alongside p-values.
6. **Baseline comparison.** Matched baselines under identical protocol; single-seed results labelled; no ranking claims on ties — check pairwise CIs first.
7. **Error analysis.** Failure cases classified (data, model, annotation, distribution shift); worst-case slices examined; metrics by subgroup/condition reported where they change conclusions.
8. **Ablation analysis.** Verify each ablation differs from reference in exactly one factor; paired comparisons; negative results preserved in report/manuscript.
9. **Result consistency verification.** Cross-check abstract vs results vs tables vs figures vs conclusion: identical numbers everywhere. Unit/rounding consistency.
10. **Research claim verification.** Claim-by-claim traceability matrix: each manuscript claim → artifact (file, table row, recomputation script). Unsupported claims are deleted or downgraded, never kept.
11. **Evidence-based writing.** Strength of language matched to evidence: "shows" only for direct measurement, "suggests" for inference, "may" for speculation. Exploratory analyses labelled.
12. **Research ethics compliance.** Secondary-data studies: licence terms, de-identification, IRB/exemption statement accurate (never invented). Human-subjects work: approval ID verified from documents. Conflicts/funding disclosed.

## Quality gates
- Recomputation diff = 0 (or explained rounding) for every headline number.
- Traceability matrix complete; zero unsupported claims.
- Leakage/contamination measured and disclosed with definitions.

## Outputs
Verification report (per-claim trace), recomputation evidence JSONs, integrity checklist sign-off.
