"""Generate the 7 journal-paper-writing skills (SKILL.md) into the global
OpenCode skills dir and a portable copy under skills/journal-paper-writing/."""
import pathlib, zipfile

GLOBAL = pathlib.Path.home() / ".config" / "opencode" / "skills"
PROJECT = pathlib.Path("skills/journal-paper-writing")

SKILLS = {}

SKILLS["journal-research-writing"] = ("""Research and academic writing foundations: scientific research writing, academic manuscript writing, original content development, research gap identification, research novelty identification, literature review development, critical literature analysis, research problem formulation, research objective development, hypothesis formulation, technical writing, scholarly language development, academic tone refinement, human-like academic writing, and authorial voice development. Use when starting a paper from scratch, framing the research problem/questions/objectives, identifying a defensible gap and novelty claim, or drafting in a natural scholarly voice.""", """# Journal Research Writing

## When to use
- Starting a new manuscript or a new research project write-up
- Framing problem, objectives, questions, hypotheses
- Identifying and justifying the research gap and novelty

## Core workflow
1. **Problem formulation.** State the practical/scientific problem in one paragraph: what is unknown or broken, for whom it matters, what happens if unsolved.
2. **Gap identification.** Search prior work systematically enough to support an existence claim. Classify the gap: evidence-quality, measurement, theory, method, or application. Apply four tests: existence (documented search), significance, answerability (data/methods available), non-triviality.
3. **Novelty identification.** Write the delta against the closest 2-4 prior works explicitly. Classify contribution type honestly (methodological, empirical, theoretical, confirmatory, negative-result). Never claim "first" unconditionally; bound every novelty claim to the searched set and date.
4. **Objectives and hypotheses.** Derive 3-5 objectives mapped to research questions; phrase falsifiable hypotheses with the test that would refute each.
5. **Literature review development.** Organize by theme/argument, not paper-by-paper summary. For each theme: claim, supporting evidence, contradictions, moderators that explain them, unresolved remainder (= your gap).
6. **Critical literature analysis.** Appraise design, sample, bias risk, and reproducibility of key studies. Note where conclusions are stronger than evidence.
7. **Scientific research writing / technical writing.** Draft from verified artifacts only: every number traced to a source file, figure, or recomputation. Write results before introduction when the study is complete.
8. **Scholarly language and tone.** Precise, hedged where evidence is weak, assertive where strong. Prefer active voice for contributions, passive sparingly. Define terms at first use; keep terminology consistent throughout.
9. **Human-like academic writing and authorial voice.** Vary sentence rhythm caused by argument structure, not decoration. Arguments should sound like a researcher reasoning: claim, evidence, warrant, caveat. Avoid template phrasing and uniform paragraph openers.
10. **Original content development.** Synthesize; do not paraphrase source text closely. Original analysis, tables, and figures are the manuscript's core value.

## Quality gates
- Gap passes all four tests and is documented (search basis recorded).
- Novelty statement names closest prior work and the exact delta.
- Every hypothesis has a named test and data source.
- No claim exceeds its evidence; exploratory vs confirmatory labelled.

## Outputs
Problem statement, gap justification (4-test), contribution/novelty classification, objectives + hypotheses table, themed literature synthesis.
""")

SKILLS["ai-content-originality-assessment"] = ("""AI content and originality assessment: AI content detection, AI-assisted content identification, AI writing pattern analysis, AI content reduction through original rewriting, independent academic content development, AI-generated text verification, human authorship assessment, originality analysis, and AI disclosure compliance. Use when auditing a draft for generic/AI-like patterns, strengthening original authorship legitimately by rewriting from sources and analysis, verifying what is genuinely the author's work, or preparing journal AI-use disclosures.""", """# AI Content & Originality Assessment

## Ethical frame (non-negotiable)
This skill exists to produce genuinely original scholarship and honest disclosure \u2014 not to disguise machine-generated text as human work. Rewrite from sources, data, and the author's own analysis; disclose AI assistance exactly as the target journal requires.

## When to use
- Auditing a draft that reads generic, templated, or machine-like
- Verifying which parts of a text are original analysis vs derived
- Preparing or checking an AI-use disclosure

## Workflow
1. **AI writing pattern analysis.** Flag surface tells: uniform sentence length/rhythm, list-heavy structure, generic transitions ("Furthermore", "Moreover" chains), triple parallelisms, vague filler ("in today's rapidly evolving landscape"), claims without evidence, hedging everywhere or nowhere.
2. **AI content detection / AI-assisted identification.** Score sections by pattern density. Distinguish: (a) fully original analysis, (b) AI-drafted then substantively rewritten, (c) lightly edited AI draft, (d) pasted AI output. Only (a)-(b) are publishable as authorial text without heavy rework.
3. **Human authorship assessment.** Check for author-specific knowledge: exact numbers from own experiments, design decisions with rationale, limitations only the author would know, consistent terminology choices. Absence of these = weak authorship signals.
4. **AI content reduction through original rewriting.** For flagged passages: return to primary sources/data, re-derive the argument, rewrite in the author's voice with concrete specifics. Never merely synonym-swap AI output.
5. **Independent academic content development.** Build new analysis, tables, figures, worked examples from artifacts. Original content is the strongest originality evidence there is.
6. **AI-generated text verification.** Cross-check every factual claim against source documents; AI drafts hallucinate citations and numbers \u2014 verify or delete.
7. **Originality analysis.** Compare draft against: the author's prior writing, source texts (verbatim overlap), and template corpora. Report overlap locations and nature.
8. **AI disclosure compliance.** Match the journal's current policy (IEEE, Elsevier, Springer, Wiley all require disclosure statements with system, purpose, sections affected). Draft the disclosure from the actual usage log; never claim "no AI used" if it was.

## Quality gates
- No passage retained that the author cannot explain and defend.
- Every number/citation verified against primary artifact.
- Disclosure statement matches actual usage and journal policy.

## Outputs
Pattern audit report (per-section classification), rewrite plan, verification log, disclosure draft.
""")

SKILLS["plagiarism-prevention-integrity"] = ("""Plagiarism prevention and research integrity: plagiarism detection, self-plagiarism detection, paraphrasing without plagiarism, source-based content synthesis, citation-based writing, similarity report analysis, duplicate content detection, proper attribution, copyright compliance, and research integrity verification. Use before submission to check overlap, fix attribution problems, analyze similarity reports, and verify integrity/compliance.""", """# Plagiarism Prevention & Research Integrity

## When to use
- Pre-submission integrity check of a manuscript
- Interpreting a Turnitin/iThenticate similarity report
- Fixing unattributed or over-close paraphrases

## Workflow
1. **Plagiarism detection.** Look for verbatim runs (\u2265\u00a07 consecutive words), patchwriting (source structure retained with word swaps), and translated plagiarism. Check methods boilerplate against publisher templates \u2014 standard phrasing still needs citation.
2. **Self-plagiarism detection.** Compare against the author's prior papers/preprints/theses. Reuse of own text requires citation and, for journal articles, must respect redundant-publication rules. Methods text reused verbatim still needs a pointer ("as described in [X]").
3. **Paraphrasing without plagiarism.** Rewrite from understanding: change structure, not just words; read source, close it, write the idea, then verify against source. Ideas, data, and arguments always need citation even when paraphrased perfectly.
4. **Source-based content synthesis.** Build paragraphs around your argument; sources are evidence cited at claim points, not a sentence-by-sentence parade. Quote sparingly and only when wording itself matters.
5. **Citation-based writing.** Every external claim, number, method, and figure borrowed needs a citation at the point of use. Verify each citation supports the exact claim (no citation padding, no miscitation).
6. **Similarity report analysis.** Triage by source: bibliography/methods boilerplate (usually benign), genuine overlap (fix), or salami/duplicate content (serious). Report similarity index with and without bibliography/quotes; justify every remaining match >1%.
7. **Duplicate content detection.** Check for redundant publication, salami slicing, and duplicate figures/tables across the author's record.
8. **Proper attribution.** Cite primary sources, not secondary summaries, where possible. Credit datasets, code, and figures with licences. Autoethnographic/tool outputs attributed correctly.
9. **Copyright compliance.** Figures/tables reproduced need permission or CC licence compliance; check licence terms per item. Text mining and reuse policies per publisher.
10. **Research integrity verification.** No fabricated/synthetic citations, data, authors, ethics approvals, or results. Disclose conflicts, funding, data provenance. Check author list against actual contributions.

## Quality gates
- Similarity report reviewed line-by-line for top sources; all genuine overlaps resolved.
- Two-way citation audit: every cited work listed, every listed work cited.
- No invented DOI, ethics number, or approval.

## Outputs
Integrity report, similarity triage table, attribution fixes list, compliance checklist.
""")

SKILLS["academic-humanization-editing"] = ("""Academic humanization and editing for clarity and natural scholarly prose: academic humanization, natural sentence restructuring, contextual paraphrasing, grammar and syntax refinement, vocabulary enhancement, sentence variation, readability optimization, repetitive phrase removal, clarity and coherence improvement, technical terminology consistency, academic proofreading, and scholarly style editing. Use when polishing a draft so it reads as clear, varied, authorial academic prose \u2014 legitimate editing of the author's own content, with disclosure where required.""", """# Academic Humanization & Editing

## Ethical frame
Humanization here means editing the author's own verified content into clear, natural scholarly prose \u2014 restructuring, precision, and voice. It never means disguising undisclosed machine-generated text. Keep the AI-use disclosure accurate (see ai-content-originality-assessment).

## When to use
- Draft reads stiff, repetitive, or template-like
- Final language polish before submission
- Readability/clarity pass after technical revision

## Workflow
1. **Scholarly style editing.** Apply journal register: precise verbs, defined terms, consistent tense (past for methods/results, present for conclusions), British/American spelling per journal.
2. **Natural sentence restructuring.** Break monotone SVO chains; merge fragments; move emphasis to sentence ends; vary openings (subject, prepositional, participial) driven by information flow, not gimmick.
3. **Contextual paraphrasing.** Rewrite for meaning and precision in context: replace vague nouns ("utilization of") with verbs ("use"); anchor claims to evidence ("X improved Y by 2.1 points (95% CI ...)").
4. **Grammar and syntax refinement.** Agreement, articles, prepositions, parallelism in lists, dangling modifiers, hedge placement ("suggests" vs "shows" vs "proves").
5. **Vocabulary enhancement.**domain-precise terms over near-synonyms; build a project glossary and enforce it. Avoid thesaurus-stacking and Latinate padding.
6. **Sentence variation.** Audit paragraph rhythm: lengths, openings, clause types. Staccato findings vs flowing reasoning where each belongs.
7. **Readability optimization.** Target journal norms: ~20-25 words/sentence average in methods, shorter in results. Abstracts scannable: problem, method, key numbers, conclusion.
8. **Repetitive phrase removal.** Find repeated n-grams and stock transitions; replace with specific linking (numbers, named mechanisms, contrasts).
9. **Clarity and coherence improvement.** One topic sentence per paragraph; explicit signposting of claim-evidence-caveat flow; define abbreviations once; numbers consistent (digits vs words per journal style).
10. **Technical terminology consistency.** One term per concept throughout (no metric/metric-score wandering); glossary check across abstract, text, tables, captions.
11. **Academic proofreading.** Final mechanical pass: spelling variant, punctuation (serial commas per journal), hyphenation of compound modifiers, figure/table callouts checked in order.

## Quality gates
- Read-aloud test: no sentence the author stumbles over unexplained.
- Glossary consistency verified by grep across manuscript.
- Meaning unchanged: every edit preserves claims/numbers exactly (diff check).

## Outputs
Edited manuscript (tracked or clean copy per instruction), style log of systematic changes, glossary.
""")

SKILLS["journal-paper-development"] = ("""Complete journal paper development, section by section: title development, abstract writing, keywords selection, introduction writing, related work writing, literature review writing, research methodology writing, proposed method development, mathematical formulation, experimental setup documentation, results and discussion writing, comparative analysis, ablation study reporting, statistical analysis reporting, limitations writing, conclusion writing, future research directions, and references and bibliography. Use when drafting or rewriting any manuscript section end-to-end.""", """# Journal Paper Development (Section by Section)

## When to use
- Drafting a complete manuscript from artifacts/results
- Rewriting weak sections to journal standard
- Structuring a paper for a named journal

## Section workflows
1. **Title development.** Specific, searchable, honest: phenomenon + method + dataset/domain. No unqualified "novel/first" claims. Test against target-journal titles.
2. **Abstract writing.** Written last. Problem \u2192 gap \u2192 method \u2192 design \u2192 2-4 key numbers \u2192 conclusion/implication. Obey journal word limit (check: IEEE 150-250). Include only numbers reported in body.
3. **Keywords selection.** 4-6 terms: 2-3 from journal thesaurus/index terms, 2-3 specific to contribution. Mirror abstract vocabulary.
4. **Introduction writing.** Funnel: field stakes \u2192 state of art \u2192 specific gap \u2192 this study's answer/contribution \u2192 roadmap. End with explicit contributions list and research questions.
5. **Related work / literature review writing.** Thematic, critical, comparative (see journal-research-writing). Position delta vs closest prior work in the text, not only in a table.
6. **Research methodology writing.** Design, data (provenance, splits, sizes), measures with rationale, procedures reproducible from text alone. Name the reporting guideline structure followed (CLAIM, CONSORT, PRISMA as applicable).
7. **Proposed method development.** Pipeline figure + stepwise algorithm; inputs/outputs; complexity; assumptions. Separate "new" from "borrowed" components explicitly.
8. **Mathematical formulation.** Define symbols once; equations numbered and referenced; derivations complete but not padded. Consistent notation across text, figures, tables.
9. **Experimental setup documentation.** Hardware/software versions, hyperparameters with rationale, seeds, splits, training protocol, compute budget, stopping rules. Everything needed to reproduce.
10. **Results and discussion writing.** Results: faithful, ordered by research question, tables/figures carrying numbers, text interpreting patterns (not repeating tables). Discussion: argument-structured \u2014 claim, evidence, mechanism, objection+rebuttal, scope.
11. **Comparative analysis.** Like-for-like only: matched splits/metrics or explicit caveats. Never rank across incompatible evaluations without saying so.
12. **Ablation study reporting.** One factor at a time from a stated reference configuration; paired statistics; negative ablations reported as findings.
13. **Statistical analysis reporting.** Test named with assumptions, unit of analysis, resampling counts, multiplicity correction, effect sizes + CIs, exact p where journal requires.
14. **Limitations writing.** Specific and consequential: what each limitation does to which claim. No boilerplate; pair each with mitigation or scoping.
15. **Conclusion writing.** Answer the research questions in order; state the reusable takeaway; no new data or claims.
16. **Future research directions.** Only directions the limitations/results actually motivate, tied to named missing experiments.
17. **References and bibliography.** Verified entries only (DOI/arXiv/publisher record checked). Numbering by appearance for IEEE; author-year where journal requires. Two-way audit: cited \u2194 listed perfect match.

## Quality gates
- Every number in abstract/conclusion appears identically in body/tables.
- Figures/tables numbered by first appearance; each cited in text before/at placement.
- No section claims beyond its evidence (exploratory labelled).

## Outputs
Complete manuscript draft (md/tex/docx per target), section-by-section checklist, verified bibliography.
""")

SKILLS["research-validation-accuracy"] = ("""Research validation and scientific accuracy: experimental reproducibility, dataset verification, data integrity assessment, statistical significance testing, baseline comparison, performance metric validation, error analysis, ablation analysis, result consistency verification, research claim verification, evidence-based writing, and research ethics compliance. Use when verifying that every reported result recomputes from artifacts and every claim is supported before writing or submitting.""", """# Research Validation & Scientific Accuracy

## When to use
- Pre-writing verification of results
- Auditing a draft's claims against artifacts
- Reproducibility/ethics sign-off before submission

## Workflow
1. **Experimental reproducibility.** Re-run or recompute from committed artifacts: configs, seeds, split manifests, checkpoints, stored predictions. Record environment (versions, hardware) and known non-determinism.
2. **Dataset verification.** Provenance, licence/access route, sizes, label definitions, split integrity (no leakage across partitions by construction: patient/cluster/group checks), dedup audit where applicable.
3. **Data integrity assessment.** Checksums/hashes where available; missing/corrupt file scan; label sanity (ranges, class balance); train/test contamination measurement with stated pool/threshold.
4. **Performance metric validation.** Recompute headline metrics from saved predictions/masks with independent code path; report diff vs stored aggregates (target 0.0). State empty-class/empty-mask conventions.
5. **Statistical significance testing.** Paired tests matched to design (McNemar/bootstrap/permutation), unit of analysis correct (image vs case vs patient), multiplicity correction, effect sizes and CIs alongside p-values.
6. **Baseline comparison.** Matched baselines under identical protocol; single-seed results labelled; no ranking claims on ties \u2014 check pairwise CIs first.
7. **Error analysis.** Failure cases classified (data, model, annotation, distribution shift); worst-case slices examined; metrics by subgroup/condition reported where they change conclusions.
8. **Ablation analysis.** Verify each ablation differs from reference in exactly one factor; paired comparisons; negative results preserved in report/manuscript.
9. **Result consistency verification.** Cross-check abstract vs results vs tables vs figures vs conclusion: identical numbers everywhere. Unit/rounding consistency.
10. **Research claim verification.** Claim-by-claim traceability matrix: each manuscript claim \u2192 artifact (file, table row, recomputation script). Unsupported claims are deleted or downgraded, never kept.
11. **Evidence-based writing.** Strength of language matched to evidence: "shows" only for direct measurement, "suggests" for inference, "may" for speculation. Exploratory analyses labelled.
12. **Research ethics compliance.** Secondary-data studies: licence terms, de-identification, IRB/exemption statement accurate (never invented). Human-subjects work: approval ID verified from documents. Conflicts/funding disclosed.

## Quality gates
- Recomputation diff = 0 (or explained rounding) for every headline number.
- Traceability matrix complete; zero unsupported claims.
- Leakage/contamination measured and disclosed with definitions.

## Outputs
Verification report (per-claim trace), recomputation evidence JSONs, integrity checklist sign-off.
""")

SKILLS["journal-publication-expertise"] = ("""Journal publication expertise: Scopus journal selection, Web of Science journal selection, SCI/SCIE journal selection, Q1/Q2 journal evaluation, IEEE manuscript formatting, Springer manuscript formatting, Elsevier manuscript formatting, Wiley manuscript formatting, journal guidelines compliance, manuscript submission preparation, cover letter writing, reviewer response writing, peer review simulation, and manuscript revision. Use when choosing a target journal, formatting for its template, preparing a submission package, or responding to reviews.""", """# Journal Publication Expertise

## When to use
- Choosing where to submit
- Formatting/reformatting a manuscript for a publisher template
- Building a submission package or responding to peer review

## Workflow
1. **Journal selection (Scopus / Web of Science / SCI-SCIE).** Verify current indexing from the official source (Scopus source list, WoS Master Journal List) \u2014 never from third-party aggregator claims alone. Check for delisting/hijacked-journal warnings.
2. **Q1/Q2 journal evaluation.** Compare quartile by the journal's primary category and year; weigh scope fit, article types, turnaround, APC, and audience over quartile alone. A Q1 desk-reject costs more than a Q2 acceptance.
3. **Scope-fit assessment.** Read the last 10-20 published articles: required novelty type (methodological vs applied vs evaluative), typical study design, length norms. Match contribution type honestly; document desk-rejection risks.
4. **IEEE manuscript formatting.** IEEEtran journal/conference class, two-column, 10pt Times, abstract 150-250 words, index terms, Roman-numeral headings, figure/table caption styles, reference format. Compile with the official class; check page limit.
5. **Springer manuscript formatting.** sn-jnl class (sn-mathphys-num for numbered refs), structured/unstructured abstract per journal, figure/table placement rules, supplementary file conventions.
6. **Elsevier manuscript formatting.** elsarticle class (1p/2p, twocolumn options), highlights (3-5 bullets where required), graphical abstract, author-year or numbered style per journal.
7. **Wiley manuscript formatting.** USG class or journal-specific template; author guidelines for abstract length, keywords, figure resolution (300 dpi min), reference style.
8. **Journal guidelines compliance.** Build a compliance checklist from the live author guidelines: word/page limits, abstract structure, reporting checklists (CLAIM/CONSORT/PRISMA), data/code availability statements, ethics statements, author contribution (CRediT), competing interests, funding, AI-use disclosure. Verify declarations from owner-provided facts only \u2014 never invent approvals, grants, or affiliations.
9. **Manuscript submission preparation.** Source files (.tex/.docx per journal), figures at required resolution/format, supplementary data/code archives, anonymity if double-blind (separate title page), file naming per portal.
10. **Cover letter writing.** One page: what was done, why it matters, why this journal, novelty delta vs closest work, declarations summary. No exaggerated claims; mention prior submission elsewhere = never.
11. **Reviewer response writing.** Point-by-point: quote each comment, respond specifically, state manuscript change + page/line. Agree where right, rebut with evidence where not; never argue tone. Track every promised change to actual edit.
12. **Peer review simulation.** Before submission: simulated editor + 2-3 reviewers (methodology, novelty/significance, presentation) with major/minor grading; label clearly as simulated. Fix majors before real submission.
13. **Manuscript revision.** Version-controlled revision: response letter \u2194 tracked changes \u2194 clean copy. Re-run citation/figure audits after any structural change; re-verify numbers touched by edits.

## Quality gates
- Indexing/quartile verified from official lists at decision date.
- Template compiles clean (no missing refs/figures); guidelines checklist 100% or explicit waiver noted.
- Submission package inventoried: every portal-required file present.

## Outputs
Journal comparison table with recommendation, formatted manuscript (source + PDF), submission checklist, cover letter draft, reviewer-response drafts.
""")

HEADER_NOTE = """<!-- Generated 2026-12-14 as part of the journal-paper-writing skills pack.
     Ethics: original, verified content only; disclose AI assistance per journal policy. -->
"""

for name, (desc, body) in SKILLS.items():
    content = f"---\nname: {name}\ndescription: {desc}\n---\n\n{HEADER_NOTE}\n{body}"
    for base in (GLOBAL, PROJECT):
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(content, encoding="utf-8")
    print("wrote", name)

# Coverage index + portable zip
items = {
 "journal-research-writing": ["Scientific Research Writing","Academic Manuscript Writing","Original Content Development","Research Gap Identification","Research Novelty Identification","Literature Review Development","Critical Literature Analysis","Research Problem Formulation","Research Objective Development","Hypothesis Formulation","Technical Writing","Scholarly Language Development","Academic Tone Refinement","Human-Like Academic Writing","Authorial Voice Development"],
 "ai-content-originality-assessment": ["AI Content Detection","AI-Assisted Content Identification","AI Writing Pattern Analysis","AI Content Reduction Through Original Rewriting","Independent Academic Content Development","AI-Generated Text Verification","Human Authorship Assessment","Originality Analysis","AI Disclosure Compliance"],
 "plagiarism-prevention-integrity": ["Plagiarism Detection","Self-Plagiarism Detection","Paraphrasing Without Plagiarism","Source-Based Content Synthesis","Citation-Based Writing","Similarity Report Analysis","Duplicate Content Detection","Proper Attribution","Copyright Compliance","Research Integrity Verification"],
 "academic-humanization-editing": ["Academic Humanization","Natural Sentence Restructuring","Contextual Paraphrasing","Grammar and Syntax Refinement","Vocabulary Enhancement","Sentence Variation","Readability Optimization","Repetitive Phrase Removal","Clarity and Coherence Improvement","Technical Terminology Consistency","Academic Proofreading","Scholarly Style Editing"],
 "journal-paper-development": ["Title Development","Abstract Writing","Keywords Selection","Introduction Writing","Related Work Writing","Literature Review Writing","Research Methodology Writing","Proposed Method Development","Mathematical Formulation","Experimental Setup Documentation","Results and Discussion Writing","Comparative Analysis","Ablation Study Reporting","Statistical Analysis Reporting","Limitations Writing","Conclusion Writing","Future Research Directions","References and Bibliography"],
 "research-validation-accuracy": ["Experimental Reproducibility","Dataset Verification","Data Integrity Assessment","Statistical Significance Testing","Baseline Comparison","Performance Metric Validation","Error Analysis","Ablation Analysis","Result Consistency Verification","Research Claim Verification","Evidence-Based Writing","Research Ethics Compliance"],
 "journal-publication-expertise": ["Scopus Journal Selection","Web of Science Journal Selection","SCI/SCIE Journal Selection","Q1/Q2 Journal Evaluation","IEEE Manuscript Formatting","Springer Manuscript Formatting","Elsevier Manuscript Formatting","Wiley Manuscript Formatting","Journal Guidelines Compliance","Manuscript Submission Preparation","Cover Letter Writing","Reviewer Response Writing","Peer Review Simulation","Manuscript Revision"],
}
total = sum(len(v) for v in items.values())
idx = ["# Journal Paper Writing Skills Pack \u2014 Coverage Index", "",
       f"Generated 2026-12-14. {total} requested capabilities mapped to 7 installable skills.",
       "Installed globally at ~/.config/opencode/skills/ and mirrored under skills/journal-paper-writing/ in this repo.", ""]
for skill, lst in items.items():
    idx.append(f"## {skill} ({len(lst)})")
    idx += [f"- {x}" for x in lst]
    idx.append("")
(PROJECT / "COVERAGE_INDEX.md").write_text("\n".join(idx), encoding="utf-8")

zip_path = pathlib.Path.home() / "Desktop" / "BTA" / "journal-paper-writing-skills.zip"
zip_path.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in PROJECT.rglob("*"):
        if f.is_file():
            z.write(f, arcname=str(pathlib.Path("journal-paper-writing-skills") / f.relative_to(PROJECT)))
print("zip:", zip_path, zip_path.stat().st_size, "bytes; total items:", total)
