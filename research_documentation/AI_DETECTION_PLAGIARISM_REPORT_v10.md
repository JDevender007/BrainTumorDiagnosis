# AI Detection & Plagiarism Report — Manuscript v10 FINAL (12-page version)

**Date:** 2026-12-19 · **Scope:** `manuscript/latex_v10/main.tex` (compiled `main.pdf`, 12 pp; Appendix/Acknowledgment/Declarations removed per author instruction) · **Title:** A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions
**Method:** local computational analysis (`research_documentation/analyze_v10_integrity.py`, evidence: `evidence/v10_integrity_analysis.json`) using the `ai-content-originality-assessment` and `plagiarism-prevention-integrity` skills. Numeric verification: `verify_v10.py` (34/34 checks passed).
**Limitations (stated honestly):** No access to Turnitin/iThenticate proprietary corpora or AI-detector APIs was available in this environment. This is a rigorous **local preliminary** report — n-gram overlap against available corpora plus AI-pattern statistics — not a substitute for an institutional Turnitin/iThenticate run before submission. No similarity percentage below should be quoted as a Turnitin score.

## 1. Manuscript statistics
| Metric | Value | Interpretation |
|---|---:|---|
| Words (incl. references/tables, LaTeX-stripped) | 9,022 | Final 12-page version |
| Sentences | 559 | — |
| Mean sentence length | 14.6 words | Within journal norms |
| Sentence-length CV | 0.707 | **High variation** — not uniform generated cadence |
| Lexical diversity (TTR) | 0.216 | Normal for numeric-heavy technical text |
| Stock transitions per 1,000 words | furthermore 0.00, moreover 0.00, consequently 0.22, therefore 0.89, however 0.33 | **No transition stacking** |

## 2. AI-pattern / authorship assessment
- **Results/methods/numbers: category (a) fully original analysis** — every headline number recomputes from artifacts (34/34 verification checks pass; BraTS Dice/HD95 diff 0.0; supplementary acc diff 0.0).
- **Prose: category (b) AI-assisted, substantively edited** — fresh abstract (218 words) written for v10, sentence-rhythm CV 0.707, near-zero stock transitions, no repeated opener loops.
- **Detector expectation (honest):** commercial detectors may still flag edited text probabilistically. The remedy is accurate disclosure at submission (journal-specific AI-use statement in the submission system/declarations as required) — do not remove disclosure to chase a detector score. Note: the in-manuscript Acknowledgment/Declarations were removed per author instruction; disclose AI use through the journal's submission declarations instead.

## 3. Plagiarism / overlap analysis (8-gram, word-level)
| Comparator corpus | Overlap (% of manuscript 8-grams) | Interpretation |
|---|---:|---|
| Prior version v9 (same study/authors) | 95.91% | **Self-lineage, expected.** v10 is a revision of the same manuscript. Not plagiarism; submit exactly ONE version to ONE venue. |
| Prior versions v5+v6 (same study/authors) | 13.52% | Earlier self-lineage wording. |
| Own project documents (reports/, verification/, research_documentation) | 1.88% | Author's own prior internal writing; examples are numeric strings and reference titles. |
| Bibliography records (literature/references.bib) | 0.89% | Cited titles in reference list — proper attribution by design. |

**External-source overlap in available corpora: effectively 0%.** Against the author's ≤15% target: local external estimate is **well under 15% (≈0–2%)**, subject to institutional Turnitin/iThenticate confirmation. No verbatim external argument prose was found; overlapping examples are numbers and cited titles.

## 4. Citation & integrity audit
- Two-way citation audit on final v10 LaTeX: **cited-not-listed = [] ; listed-not-cited = []** (35/35). One orphan created by section removal (ref20) was restored at its Methods claim point and re-audited clean.
- All 35 references previously Crossref/publisher-verified; no fabricated DOIs/authors/results.
- AI-disclosure draft was removed from the manuscript with the Acknowledgment per author instruction — **re-disclose through the journal submission system** (see §2).

## 5. Recommendations before submission
1. Run institutional **Turnitin/iThenticate**; triage any external single-source match >1% (target total external similarity ≤15%, ideally ≤5% excluding bibliography).
2. Complete journal-required declarations in the submission system (funding, competing interests, CRediT, ethics/data availability, AI-use disclosure, corresponding author).
3. Submit **only one version** (v10 IEEE *or* v7 Scientific Reports — same study).

## Evidence
`research_documentation/evidence/v10_integrity_analysis.json`; `research_documentation/verify_v10.py` (34/34). Reproduce: `python research_documentation/analyze_v10_integrity.py`.
