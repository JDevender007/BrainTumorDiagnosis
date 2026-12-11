# Limitations (consolidated honesty list)

1. BRISC: 40.2% official-test near-duplicate overlap (τ6 vs cluster-train; 54.8% unique-test vs full train at τ6); absolutes optimistic — dedup companions required. No patient identifiers → no patient-level claims possible.
2. Novelty: leakage/cluster contributions overlap two prior 2026 papers; reliability/consistency/disagreement hypotheses falsified/neutral; CUGE mechanism implemented but superiority NOT demonstrated (feasibility only).
3. BraTS: subset24 only, test n=4 cases; full 200-case NOT COMPLETED; local licence/access unresolved.
4. External validation: NOT COMPLETED; UCSF-PDGM identified (CC BY 4.0, 142GB) but not downloaded; BraTS-overlap exclusion required.
5. Clinical: research prototype only; no clinical evaluation/regulatory evidence; explainability partial (pituitary failure, GC++<GC, IG/occlusion unevaluated at scale).
6. Artifacts: 8/19 histories droplet-only; BraTS droplet masks not persisted (labelled local recompute); MC raw passes historical gap.
7. Statistics: image-level bootstrap (not group bootstrap) for BRISC primaries; BraTS n=4 no inference.
8. Compute: all headline training on since-destroyed droplet or local 4GB GPU; full CUGE ablation protocol est. ~30 GPU-h local — NOT RUN.
