# Rejected Novelty Claims

Claims considered and **rejected** (must not appear in manuscript/abstract/cover letter):

1. **"Novel reliability-gated fusion architecture"** — REJECTED. Uncertainty/attention-conditioned fusion is established (TED global uncertainty-guided fusion, MedIA 2024; EGTA-KD evidence modeling, MedIA 2025), and our gate empirically collapses to near-constant (SD 0.007) with no MRRS gain. The gate is a *tested hypothesis that failed*, reported as such.
2. **"Novel segmentation-guided classification"** — REJECTED. FedTumor-IoMT (2026) publishes a segmentation-guided classification head; ACS-nnU-Net (2023) publishes joint cls-proxy→seg benefit. Our predicted-mask pooling is an implementation-correctness improvement over the predecessor (which never passed a mask), not a novel method.
3. **"Novel cross-task consistency loss"** — REJECTED as method novelty. Presence-space alignment is a correctness fix (type-vs-region KL is semantically invalid), and measured effect is neutral (paired p=1.0). Claim retained only as "semantically valid formulation, ablated, no benefit found."
4. **"Novel uncertainty quantification (MC dropout/ensembles/temperature)"** — REJECTED. All established (Gal 2016; Lakshminarayanan 2017; Guo 2017 — now verified). Contribution is their paired evaluation under corruption with dedup protocol.
5. **"Novel leakage-aware splitting framework"** — REJECTED as framework novelty. SASP/CDRO (2026) publishes structure-aware partitioning generally; ours is a BRISC-specific application/quantification (40.2% overlap measurement + manifest), valuable as benchmark auditing, not as a new framework.
6. **"Missing-modality robustness method" (BraTS)** — REJECTED. 2026 literature is crowded at top venues (latent diffusion, SphereFlow NeurIPS, CAPS, MMA-LTS MICCAI). Our BraTS arm is a measurement/ablation study on a subset, explicitly not a method claim.
7. **"State-of-the-art / superior to existing methods"** — REJECTED (grep-verified absent from manuscript). Best single arm by accuracy is plain concatenation; best MRRS is ConvNeXt baseline.
8. **"Clinically ready / clinically validated / patient-independent / generalizes across hospitals"** — REJECTED (grep-verified absent; BRISC has no patient IDs; no external-site evaluation exists in this project).

## What survives as defensible contribution
- Quantified near-duplicate contamination of BRISC official split + cluster-grouped protocol + dedup reporting (all arms extendable locally).
- Falsification-grade negative results for reliability gating + presence consistency under pre-registered criteria, with gate diagnostics.
- Selective-prediction-under-corruption measurement (entropy/MI AUROC, AURC) across 9 arms × 3 seeds ensembling — with cross-task disagreement as selective score **not yet tested** (the one genuinely open, testable hypothesis carried into Phase 2/3; MELBA 2026 found composite trust scores do not beat single-task uncertainty on clean glioma molecular tasks — our corruption+dedup setting is the differentiated test).
