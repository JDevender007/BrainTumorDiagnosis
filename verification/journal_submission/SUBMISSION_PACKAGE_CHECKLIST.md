# Submission Package Checklist (Scientific Reports target)

| Item | Location | Status |
|---|---|---|
| Main manuscript (editable source) | SCIENTIFIC_REPORTS_MANUSCRIPT.md | READY (text) |
| Main manuscript DOCX | SCIENTIFIC_REPORTS_MANUSCRIPT.docx | BUILT (python-docx; visual check in QA) |
| Main manuscript PDF | SCIENTIFIC_REPORTS_MANUSCRIPT.pdf | BUILT (reportlab interim; production PDF from Word/LaTeX at submit) |
| Figures publication-ready | outputs/figures/*.pdf+png + FIGURE_TABLE_PLAN selection | READY (select per plan at upload) |
| Figure captions | FIGURE_TABLE_PLAN.md + manuscript text | READY (embed at production) |
| Tables | Manuscript Tables 1–3 + outputs/tables/*.md | READY |
| References (BibTeX) | references.bib (copy in this dir) | READY (30 verified; preprint status re-check at submit) |
| Formatted reference list | references_formatted.txt | GENERATED |
| Cover letter | cover_letter_draft.md | DRAFT — owner completes bracketed confirmations |
| Author information | AUTHOR_INFORMATION_TEMPLATE.md | OWNER-ACTION REQUIRED |
| Data availability | Manuscript §Data availability | DRAFT — BraTS clause pending owner licence ACTION |
| Code availability | Manuscript §Code availability | DRAFT — URL/DOI pending owner release decision |
| Ethics declaration | DATASET_AND_ETHICS_CHECKLIST.md draft wording | OWNER CONFIRM |
| Competing interests | Manuscript placeholder | OWNER CONFIRM |
| Funding statement | Manuscript Acknowledgements placeholder | OWNER CONFIRM |
| Dependency lockfile | requirements-lock.txt | READY (clean-venv freeze) |
| Dependency/reproduction docs | REPRODUCIBILITY_REPORT.md | READY |
| Journal requirements check | JOURNAL_COMPARISON.md | Sci Rep abstract-limit live-check pending (165w draft is conservative) |
| Tests | 32 passed | READY (see QA) |

Blockers to actual submission: author block/ORCID/institutional e-mail, BraTS licence clause, code URL decision, live Sci Rep guidelines re-check (abstract limit/APC current at acceptance date). None are scientific blockers.
