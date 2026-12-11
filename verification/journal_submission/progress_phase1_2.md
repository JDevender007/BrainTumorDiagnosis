# Progress — Phase 1 (audit) & Phase 2 (journals) — 2026-12-11

## Phase 1 evidence audit (completed)
- Paths verified: T-MI prep + manuscript md/docx exist; Desktop copies from prior phases NOT present at check (user-managed desktop; new copies made at Phase 8). Backup of TMI/final manuscripts → backup/journal_submission_prep/.
- Tests: 32 passed (global).
- Number-to-source verification script → verification/journal_submission/number_verification.json: BRISC s42 accs (reliability .989, concat .985, DenseNet-cls .975 — single-seed values; manuscript uses 3-seed means from metrics files), MRRS all 9 groups (robustness_seed42_val.mrrs: ConvNeXt .840 … EfficientNet .652), corruption ECE clean .0096 / Gaussian .6325 / temp .5871, DeLong (AUC 1.000 saturated; vs DenseNet-cls p=.4137), ASSD WT 6.99/TC 11.08/ET 4.20mm, BraTS STD aggregates, dedup overlap sum = 402. No discrepancies vs prior reports (single-seed vs mean±SD distinctions retained).
- Lockfile: requirements-lock.txt generated from clean venv (42 packages, torch 2.15.0+cpu).

## Phase 2 journal research (completed, official sources only)
- Scientific Reports: APC verified on nature.com/srep/open-access = £2,290/$2,850/€2,490; CC BY or CC BY-NC-ND; first-decision aim 45 days (official For-authors page). Abstract word limit page unreachable (redirect loop; browser disconnected) → kept abstract ≤200 words conservatively, flagged for owner live-check.
- IEEE JBHI: official EMBS authors page fetched — abstract ≤250 words (regular), double-column ≥11pt, ≥1in margins, IEEE numeral refs, EIC/AE novelty quick-review, IEEE Author Portal. Page limit/APC not on fetched page → UNVERIFIED.
- JIIM (Springer): submission guidelines fetched — informatics scope (PACS/DICOM/workflow/analytics); validation/implementation precedence over stand-alone algorithm evaluation; hybrid model. APC on separate fees page not fetched → UNVERIFIED.
- Computers in Biology and Medicine + Biomedical Signal Processing and Control (Elsevier): official pages BLOCKED (HTTP 400 ScienceDirect bot wall, 3 attempts incl. elsevier.com domain) → all specifics UNVERIFIED; no fees/limits invented.
Details + ranking: JOURNAL_COMPARISON.md / JOURNAL_SELECTION_RECOMMENDATION.md.
Not committed/pushed (owner rule). $0 spent.
