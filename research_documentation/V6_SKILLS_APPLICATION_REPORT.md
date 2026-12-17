# v6 Skills-Application Report — how the seven journal skills were applied

Manuscript: `research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v6.{md,docx}` + `_v6_IEEE.pdf` (10 pp) + native LaTeX `manuscript/latex_v6/main.tex` → `main.pdf` (9 pp, IEEEtran journal).
Evidence base (unchanged, verified): BRISC 19 main runs + 19 supplementary runs; BraTS full 200-case (8 trainings, ablation, reduced-data); all metrics recomputed from artifacts (diff 0.0). v6 supersedes v5 as the submission draft; v1–v5 retained. **Only one version may be submitted** (integrity: no duplicate submission).

## 1. journal-research-writing
- Problem framed as benchmark-evidence failure (leakage-inflated leaderboards); objectives = RQ1–RQ4 (Introduction).
- Gap: evidence-quality + measurement gaps, four-test justified (Phase 3 report); novelty bounded to searched set vs closest prior work [6], [8] with explicit delta (fine-tuned multitask + corruption-conditional endpoints). Contribution classified methodological-evaluative (Phase 4) — no architectural-novelty claim.
- Authorial voice pass applied in v6 edits (abstract opening, gap-design sentence, conclusion future-work sentence).

## 2. ai-content-originality-assessment
- Pattern audit: v5 text contains author-specific evidence throughout (exact paired statistics, definition-matched counts, failure anatomy) — classification (a/b) original analysis.
- Verification: every number traced to artifact (see §6 below); no claim retained without source.
- Disclosure: draft AI-use sentence added to Acknowledgment (literature organization, language editing, code/manuscript preparation support; experiments/verifications by authors) — **[AUTHOR TO CONFIRM journal-specific wording/system details before submission]**.

## 3. plagiarism-prevention-integrity
- Two-way citation audit on v6: cited-not-listed = [], listed-not-cited = [] (35/35).
- No verbatim external text beyond standard terminology; paraphrases rewritten from sources with citation at claim points.
- Self-overlap: v6 is a revision of the same study (versions v1–v5 in repo history) — submit exactly one version; do not submit v5 and v6 to different venues.
- No fabricated DOIs/authors/approvals; placeholders remain where owner facts are missing.

## 4. academic-humanization-editing
- Targeted edits only (meaning/numbers preserved): abstract opening restructured; one authorial design sentence added in Introduction; future-directions sentence added in Conclusion; repetitive transitions left where functional.
- Terminology consistent (de-duplicated, cluster-grouped, consumed-mask); abstract 241 words (IEEE ≤250).

## 5. journal-paper-development
- Section-by-section fidelity to v5 structure with v6 edits: title (honest, no "novel/first"), abstract last-written from body numbers, keywords/Index Terms, funnel Introduction, thematic Related Work with Table I, CLAIM-structured Methods with Table II, mathematical definition of consumed-mask pooling ($t=\sum p_jF_j/\sum p_j$), experimental setup (seeds, splits, AMP, hardware provenance in report), Results by RQ with Tables III–V and Figs 1–5, argument-structured Discussion with objection/rebuttal, consequential Limitations, Conclusion answering RQs + future directions, verified References.

## 6. research-validation-accuracy
- Recomputation evidence: `evidence/brats_full_recompute.json` (8/8 BraTS runs Dice/HD95 diff 0.0; ASSD computed), `evidence/brats_supplementary.json` (BRISC supplementary acc diff 0.0; red50/red25 mask Dice diff 0.0; dedup companions n=598).
- Tests: 36/36 pass after weighted-CE device fix (`losses/losses.py`).
- Claim trace: abstract numbers (402/1000, p=0.0013, ECE 0.63, BraTS 0.027 cost / +0.33 missing-modality) each trace to §IV tables/text.

## 7. journal-publication-expertise
- Journal choice (from prior verified comparison in project records): **Scientific Reports first choice** (soundness-oriented, fits evaluative contribution); IEEE TMI is a stretch (methodological-innovation bar; desk-reject risk documented in Phase 8/9 simulated review). *Gate before submission: re-verify current Scopus/WoS indexing and quartile on official lists — not re-checked live here.*
- Formatting: native IEEEtran LaTeX (this version) suits IEEE/TMI; for Scientific Reports, reformat to Springer nature template (sn-jnl) — content unchanged.
- Compliance remaining (owner): funding, competing interests, CRediT, AI-disclosure final wording, ethics confirmation, BraTS licence paperwork, corresponding-author marking, repository DOI.
- Cover letter draft: `COVER_LETTER_DRAFT_SCIREP.md` (same folder). Simulated peer review: Phase 8/9 report (labelled simulated; BraTS-pilot objections now largely resolved by full run).

## Submission-readiness verdict
After owner declarations are completed: ready to submit to Scientific Reports (reformatted to Springer template) or IEEE TMI (as-is, higher desk-reject risk). Acceptance never guaranteed.
