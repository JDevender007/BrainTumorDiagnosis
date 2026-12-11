# TMI Readiness Report — BrainTumorDiagnosis (2026-12-11)

## Decision: NOT SUITABLE FOR T-MI IN CURRENT FORM

### Evidence
1. **Novelty criterion (official Key Criteria + instructions):** TMI requires new science/novel approach with field impact beyond incremental advance, and explicitly does not publish applications of established methods lacking significant methodological innovation. Our three pre-registered methodological hypotheses (reliability gating, presence consistency, disagreement-selective) were falsified/neutral on measured evidence (MRRS .743 vs concat .761; consistency paired p=1.0; disagreement AURC worse, dedup CI includes 0). Surviving positives (multitask>cls-only p=0.0013; ensembles/temperature; entropy abstention; BraTS modality-dropout) are established components correctly reported as such. See TMI_NOVELTY_EVIDENCE_MATRIX.
2. **Evaluation scale:** strongest original element is evaluative (40.2% contamination quantification, dedup protocol). Valuable, but TMI desk-screen (~70% desk rejection; <10% accepted per official instructions) is calibrated for methodological breakthroughs.
3. **Dataset limits:** BraTS test n=4 (pilot), full 200-case not run, BraTS licence/access unresolved; no external validation; BRISC has no patient identifiers and saturated AUC ceiling prevents ranking multitask arms (DeLong non-estimable; vs DenseNet-cls p=0.41 ns) — each weakens a TMI-grade claim (TMI_DATASET_LIMITATIONS).
4. **Production incompleteness:** IEEE template not yet applied (10-page compliance unverified), author block/ORCID/CRediT/AI-disclosure incomplete — independently prevents submission even if scope fit.

### What IS ready (do not lose)
Manuscript content is scientifically accurate: 19/19 recompute exact, ASSD/DeLong/GC++ integrated, DARE-FUSE (Crossref-verified, npj Digit. Med. 2026) + conformal (arXiv-verified) cited, abstract 221 words, TMI-structured draft saved separately (original preserved, backups in backup/tmi_preparation/). As an evaluation/negative-results paper it is in strong shape for an evaluation-friendly venue (e.g. Scientific Reports), where the same evidence is an asset rather than a scope mismatch.

### To become TMI-suitable (major revision programme, TMI_SUBMISSION_ACTION_PLAN Path C)
New pre-registered method that beats matched baselines (e.g. corruption-trained reliability estimator) + full BraTS + external validation + resolved BraTS DUA + IEEE-template production. Estimated: needs owner GPU-spend approval and weeks of compute; no local shortcut exists.

### Unresolved requirements (summary)
Scientific: S1–S5 · Ethical/legal: BraTS DUA, AI disclosure completion · Authorship: block/ORCID/CRediT/e-mails · Formatting: IEEE template, 10pp verification, fig selection, portal keywords. Full lists in TMI_REMAINING_GAPS.md.

Journal acceptance is never guaranteed; this classification judges fit-to-TMI-criteria on current evidence, not manuscript integrity (which is intact).
