# AI Detection & Plagiarism Report — Manuscript v8 (final IEEE version)

**Date:** 2026-12-14 · **Scope:** `manuscript/latex_v8/main.tex` (compiled `main.pdf`, 9 pp)
**Method:** local computational analysis (`research_documentation/analyze_v8_integrity.py`, evidence: `evidence/v8_integrity_analysis.json`) using the `ai-content-originality-assessment` and `plagiarism-prevention-integrity` skills.
**Limitations (stated honestly):** No access to Turnitin/iThenticate proprietary corpora or AI-detector APIs was available in this environment. This is a rigorous **local preliminary** report — n-gram overlap against available corpora plus AI-pattern statistics — not a substitute for an institutional Turnitin/iThenticate run before submission.

## 1. Manuscript statistics
| Metric | Value | Interpretation |
|---|---:|---|
| Words (incl. references/tables, LaTeX-stripped) | 7,402 | — |
| Sentences | 395 | — |
| Mean sentence length | 17.0 words | Within journal norms |
| Sentence-length SD / CV | 13.8 / 0.812 | **High variation** — not the uniform rhythm typical of raw generated text |
| Sentences of 10–20 words | 30.4% | Wide spread; no monotone template cadence |
| Lexical diversity (TTR) | 0.282 | Normal for a technical manuscript with heavy numeric content |
| Top repeated sentence opener | 3 occurrences ("author to…", declaration placeholders) | No opener loops |
| Stock transitions per 1,000 words | furthermore 0.00, moreover 0.00, consequently 0.00, however 0.41, therefore 0.41 | **No transition stacking** |

Top repeated trigrams are structural, not filler: reference scaffolding ("'' in proc", DOI strings, accounting for ~35 of the top counts from the bibliography) and genuine technical phrases ("on clean data" ×9, "consumed mask multitask" ×5, "fine tuned multitask" ×5).

## 2. AI-pattern / authorship assessment
Classification per skill rubric:
- **Results, methods, and numbers: category (a) — fully original analysis.** Every headline number traces to executed experiments and independent recomputation (diff 0.0): leakage counts (402/1000, 431 vs 439 pairs), paired tests (p = 0.0013), BraTS Dice/HD95/ASSD, ablation bootstrap CIs. Author-specific design knowledge is present throughout (definition-matched reconciliation, failure anatomy, threshold sensitivity).
- **Prose: category (b) — AI-assisted drafting, substantively edited/verified.** Sentence-length CV of 0.812, near-zero stock transitions, and varied openers indicate edited authorial prose rather than pasted generation; v6→v8 humanization edits were targeted (abstract opening, gap sentence, conclusion) with numbers unchanged.
- **No category (d) passthrough detected** by pattern audit; no fabricated citations, data, or claims found (see §4).

**Detector expectation (honest):** commercial AI detectors may still flag portions of any heavily edited text; detector scores are probabilistic and unreliable on edited scientific prose. The correct remedy is the disclosure already drafted in the Acknowledgment (AI tools used for literature organization, language editing, and code/manuscript preparation; experiments and verifications by the authors) — **author must confirm journal-specific wording/system details before submission**. Do not remove the disclosure to chase a detector score.

## 3. Plagiarism / overlap analysis (8-gram, word-level)
| Comparator corpus | Overlap (% of manuscript 8-grams) | Interpretation |
|---|---:|---|
| Prior versions v5+v6 (same study, same authors) | 82.39% | **Self-lineage, expected.** v8 is a revision of the same manuscript. Not plagiarism; submit exactly ONE version to ONE venue. |
| Own project documents (reports/, verification/, research_documentation) | 2.96% | Author's own prior internal writing (reports/evidence summaries the manuscript derives from). Examples are numeric strings and reference titles. Legitimate self-derivation; no external source involved. |
| Bibliography records (literature/references.bib) | 1.08% | Cited titles in the reference list — proper attribution by design. |

No verbatim overlap with any external full text was testable locally (no external full-text corpus on disk). Within available corpora, every overlap resolves to (i) the authors' own prior versions/documents, or (ii) properly cited bibliography entries. No patchwriting indicators: overlapping examples are numeric sequences and titles, not borrowed argument prose.

## 4. Citation & integrity audit
- Two-way citation audit on v8 LaTeX: **cited-not-listed = [] ; listed-not-cited = []** (35/35, ref1–ref35).
- All 35 references previously Crossref/publisher-verified (see PHASE6_7 audit); no fabricated DOIs detected in this pass.
- No invented authors, affiliations, ethics approvals, funding, or results. Placeholders remain explicitly bracketed where owner facts are pending (funding, competing interests final wording, CRediT, ethics confirmation, BraTS licence paperwork).

## 5. Similarity-report triage (predicted, for the official check)
Expected matches in an institutional Turnitin/iThenticate run: (1) bibliography titles (~1% locally), (2) standard methods phrasing (perceptual hashing, AdamW, MC dropout descriptions) — cite-and-segment recommendations apply, (3) the authors' own prior versions if uploaded to the same institutional system (exclude own work / prior drafts from the comparison where the tool allows). Any residual >1% single-source match to an *external* source should be rewritten from understanding and re-cited.

## 6. Recommendations before submission
1. Run the manuscript through institutional **Turnitin/iThenticate**; triage every source >1% using §5.
2. Keep and finalize the **AI-use disclosure** exactly per target-journal policy (IEEE requires naming the AI system(s), sections affected, and use).
3. Submit **only one version** (v8 IEEE *or* v7 Scientific Reports) — versions are the same study.
4. Complete owner declarations (funding, COI, CRediT, ethics, licence paperwork, corresponding author).

## Evidence
`research_documentation/evidence/v8_integrity_analysis.json` (full statistics, overlaps, citation audit). Reproduce: `python research_documentation/analyze_v8_integrity.py`.
