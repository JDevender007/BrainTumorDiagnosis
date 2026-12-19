# AI Detection & Plagiarism Report — Manuscript v10 (final IEEE version)

**Date:** 2026-12-19 · **Scope:** `manuscript/latex_v10/main.tex` (compiled `main.pdf`, 13 pp) · **Title:** A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions
**Method:** local computational analysis (`research_documentation/analyze_v10_integrity.py`, evidence: `evidence/v10_integrity_analysis.json`) using the `ai-content-originality-assessment` and `plagiarism-prevention-integrity` skills. Numeric verification: `verify_v10.py` (34/34 checks passed against evidence JSONs).
**Limitations (stated honestly):** No access to Turnitin/iThenticate proprietary corpora or AI-detector APIs was available in this environment. This is a rigorous **local preliminary** report — n-gram overlap against available corpora plus AI-pattern statistics — not a substitute for an institutional Turnitin/iThenticate run before submission. No similarity percentage below should be quoted as a Turnitin score.

## 1. Manuscript statistics
| Metric | Value | Interpretation |
|---|---:|---|
| Words (incl. references/tables, LaTeX-stripped) | 9,444 | Expanded final version |
| Sentences | ~470 (derived) | — |
| Mean sentence length | 14.5 words | Within journal norms |
| Sentence-length CV | 0.701 | **High variation** — not uniform generated cadence |
| Lexical diversity (TTR) | 0.215 | Normal for numeric-heavy technical text |
| Stock transitions per 1,000 words | furthermore 0.00, moreover 0.00, consequently 0.21, therefore 0.85, however 0.32 | **No transition stacking** |

## 2. AI-pattern / authorship assessment
- **Results/methods/numbers: category (a) fully original analysis** — every headline number recomputes from artifacts (34/34 verification checks pass; BraTS Dice/HD95 diff 0.0; supplementary acc diff 0.0).
- **Prose: category (b) AI-assisted, substantively edited** — fresh abstract rewritten for v10 (218 words), sentence-rhythm CV 0.701, near-zero stock transitions, no repeated openers beyond ≤3 occurrences.
- **Detector expectation (honest):** commercial detectors may still flag edited text probabilistically. The remedy is the disclosure already drafted in the Acknowledgment (AI tools used for literature organization, language editing, code/manuscript preparation; experiments and verifications by the authors) — **authors must confirm journal-specific wording before submission**. Do not remove disclosure to chase a detector score.

## 3. Plagiarism / overlap analysis (8-gram, word-level)
| Comparator corpus | Overlap (% of manuscript 8-grams) | Interpretation |
|---|---:|---|
| Prior version v9 (same study/authors) | 96.17% | **Self-lineage, expected.** v10 is a revision of the same manuscript. Not plagiarism; submit exactly ONE version to ONE venue. |
| Prior versions v5+v6 (same study/authors) | 12.99% | Earlier self-lineage wording. |
| Own project documents (reports/, verification/, research_documentation) | 1.82% | Author's own prior internal writing; examples are numeric strings and reference titles. |
| Bibliography records (literature/references.bib) | 0.85% | Cited titles in reference list — proper attribution by design. |

**External-source overlap in available corpora: effectively 0%** (all measured overlap resolves to self-lineage, own documents, or cited bibliography records). Against the user's ≤15% target: local external estimate is **well under 15% (≈0–2%)**, subject to the institutional Turnitin/iThenticate confirmation recommended below. No verbatim external argument prose was found; examples are numbers/titles.

## 4. Citation & integrity audit
- Two-way citation audit on v10 LaTeX: **cited-not-listed = [] ; listed-not-cited = []** (35/35). Thirteen references initially orphaned during condensation were restored at their claim points (ref1, ref2, ref18, ref19, ref21, ref24–ref31) and re-audited clean.
- All 35 references previously Crossref/publisher-verified; no fabricated DOIs/authors/results.
- Alignment fixes in v10: Table I (duplicate audit) and wide tables refitted (`\resizebox`); main/supplementary tables fitted to column width (overfull \hbox eliminated except ≤3pt negligible); author spacing corrected.

## 5. Recommendations before submission
1. Run institutional **Turnitin/iThenticate**; triage any external single-source match >1% (target: keep total external similarity ≤15%, ideally ≤5% excluding bibliography/quotes).
2. Keep and finalize the **AI-use disclosure** per target-journal policy.
3. Submit **only one version** (v10 IEEE *or* v7 Scientific Reports — same study).
4. Complete owner declarations (funding, competing interests, CRediT, ethics/BraTS licence, corresponding author).

## Evidence
`research_documentation/evidence/v10_integrity_analysis.json`; `research_documentation/verify_v10.py` (34/34). Reproduce: `python research_documentation/analyze_v10_integrity.py`.
