# Independent Final Review (Phase 16) — strict reviewer stance

## Questions
1. **What is genuinely new?** (a) Quantified BRISC official-split contamination (40.2% near-dup train↔test) with cluster-grouped protocol + dedup reporting across all arms; (b) pre-registered falsification of reliability-gated fusion AND disagreement-based selective prediction under corruption (extending MELBA-2026's clean-data composite negative result to corrupted+dedup regime); (c) paired measurement that multitask supervision beats cls-only while fusion variants are indistinguishable. Nothing architectural is new.
2. **Closest prior work:** MELBA 2026 task-aware glioma UQ (composite score negative); EGTA-KD/TED uncertainty-guided fusion (MedIA); FedTumor segmentation-guided head (2026); Kaliaperumal degradation-UQ (2026, synthetic); SASP split auditing (2026); BRISC dataset paper benchmarks.
3. **What distinguishes this research?** Real paired BRISC data (not synthetic), corruption-conditional selective endpoints, de-duplicated test reporting, multi-seed paired statistics with Holm correction, and honest negative results with diagnostics (gate collapse SD 0.007; presence saturation caveat).
4. **Is the hypothesis supported?** No — H-D (disagreement improves selective risk) falsified: val-corrupted AURC all-signals worse than cls-entropy in all 4 arms; dedup paired CI [-0.001,+0.015] includes 0. Paper reports this as a result, not a failure to hide.
5. **Comparisons fair?** Yes — identical splits/preprocessing/protocol, val-only selection, seeded ≥3 for primaries, single-seed baselines labelled.
6. **Headline results reproducible?** Yes — 19/19 BRISC runs recompute from saved predictions (cons_s44 pulled+verified this phase), MRRS/ensemble/temperature arithmetic exact, checkpoints load-verified (21/21 + hashes in verification evidence).
7. **Leakage disclosed?** Yes — §6.1/§13 + dedup tables; official-test absolutes carry caveat everywhere.
8. **Patient-level claims correct?** BRISC: none made (image/cluster only) ✓. BraTS: patient-disjoint verified, subset n=4 test labelled pilot ✓.
9. **Statistics valid?** Image/cluster-unit paired bootstrap, exact McNemar, Holm over 36+ comparisons, effect sizes reported; no patient-level BRISC inference ✓.
10. **References verified?** 24 entries in references.bib now verified via Crossref/arXiv APIs this phase (incl. Guo 1706.04599, Geifman 1705.08500); ResNet/DenseNet/BraTS-benchmark DOIs still indirect (reference-list provenance) — re-verify directly before submission.
11. **Limitations stated?** Yes — §13 + BraTS subset scope + gate-collapse + presence-saturation caveats.
12. **Manuscript overclaim?** Grep-audited: no SOTA/clinical/patient-independent/generalization claims. Title retains "Reliability-Aware…" — defensible only because paper reports the reliability hypothesis test honestly; consider retitle to “…: A Decontaminated Robustness and Selective-Prediction Evaluation with Negative Reliability Results” if reviewers push (noted as option, title unchanged this phase).

## Contribution classification
- Established prior methods (used, not claimed): MC dropout, ensembles, temperature scaling, U-Net decoders, backbones.
- Engineering implementation: predicted-mask pooling consumption, cluster-split tooling, parallel MI300X queues, chunked artifact pull-back.
- Methodological contribution: leakage-aware BRISC evaluation protocol + dedup quantification (application of SASP-style principles with dataset-specific measurement).
- Experimentally supported contribution: multitask > cls-only (paired p=0.0013); selective prediction via cls entropy/ensembles/temperature (AUROC/AURC/ECE evidence); BraTS modality-dropout robustness trade-off (subset).
- Unproven hypothesis: none retained.
- Negative results: reliability gate, presence consistency (clean-neutral/corruption-negative), disagreement selective signal, calibration transfer under corruption.

## Verdict
Novelty is **insufficient for an architecture-novelty claim** and the manuscript does not make one. Duplicate the honest framing: a rigorous evaluation/negative-result paper with a reusable decontamination protocol is the defensible submission.
