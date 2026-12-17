---
name: journal-paper-development
description: Complete journal paper development, section by section: title development, abstract writing, keywords selection, introduction writing, related work writing, literature review writing, research methodology writing, proposed method development, mathematical formulation, experimental setup documentation, results and discussion writing, comparative analysis, ablation study reporting, statistical analysis reporting, limitations writing, conclusion writing, future research directions, and references and bibliography. Use when drafting or rewriting any manuscript section end-to-end.
---

<!-- Generated 2026-12-14 as part of the journal-paper-writing skills pack.
     Ethics: original, verified content only; disclose AI assistance per journal policy. -->

# Journal Paper Development (Section by Section)

## When to use
- Drafting a complete manuscript from artifacts/results
- Rewriting weak sections to journal standard
- Structuring a paper for a named journal

## Section workflows
1. **Title development.** Specific, searchable, honest: phenomenon + method + dataset/domain. No unqualified "novel/first" claims. Test against target-journal titles.
2. **Abstract writing.** Written last. Problem → gap → method → design → 2-4 key numbers → conclusion/implication. Obey journal word limit (check: IEEE 150-250). Include only numbers reported in body.
3. **Keywords selection.** 4-6 terms: 2-3 from journal thesaurus/index terms, 2-3 specific to contribution. Mirror abstract vocabulary.
4. **Introduction writing.** Funnel: field stakes → state of art → specific gap → this study's answer/contribution → roadmap. End with explicit contributions list and research questions.
5. **Related work / literature review writing.** Thematic, critical, comparative (see journal-research-writing). Position delta vs closest prior work in the text, not only in a table.
6. **Research methodology writing.** Design, data (provenance, splits, sizes), measures with rationale, procedures reproducible from text alone. Name the reporting guideline structure followed (CLAIM, CONSORT, PRISMA as applicable).
7. **Proposed method development.** Pipeline figure + stepwise algorithm; inputs/outputs; complexity; assumptions. Separate "new" from "borrowed" components explicitly.
8. **Mathematical formulation.** Define symbols once; equations numbered and referenced; derivations complete but not padded. Consistent notation across text, figures, tables.
9. **Experimental setup documentation.** Hardware/software versions, hyperparameters with rationale, seeds, splits, training protocol, compute budget, stopping rules. Everything needed to reproduce.
10. **Results and discussion writing.** Results: faithful, ordered by research question, tables/figures carrying numbers, text interpreting patterns (not repeating tables). Discussion: argument-structured — claim, evidence, mechanism, objection+rebuttal, scope.
11. **Comparative analysis.** Like-for-like only: matched splits/metrics or explicit caveats. Never rank across incompatible evaluations without saying so.
12. **Ablation study reporting.** One factor at a time from a stated reference configuration; paired statistics; negative ablations reported as findings.
13. **Statistical analysis reporting.** Test named with assumptions, unit of analysis, resampling counts, multiplicity correction, effect sizes + CIs, exact p where journal requires.
14. **Limitations writing.** Specific and consequential: what each limitation does to which claim. No boilerplate; pair each with mitigation or scoping.
15. **Conclusion writing.** Answer the research questions in order; state the reusable takeaway; no new data or claims.
16. **Future research directions.** Only directions the limitations/results actually motivate, tied to named missing experiments.
17. **References and bibliography.** Verified entries only (DOI/arXiv/publisher record checked). Numbering by appearance for IEEE; author-year where journal requires. Two-way audit: cited ↔ listed perfect match.

## Quality gates
- Every number in abstract/conclusion appears identically in body/tables.
- Figures/tables numbered by first appearance; each cited in text before/at placement.
- No section claims beyond its evidence (exploratory labelled).

## Outputs
Complete manuscript draft (md/tex/docx per target), section-by-section checklist, verified bibliography.
