import pathlib

p = pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v6.md")
t = p.read_text(encoding="utf-8")

subs = [
    # Humanized abstract opening (numbers unchanged)
    ("Reported accuracies near 99% on public paired brain-tumor benchmarks invite a question that modeling papers rarely ask: how much of that performance survives once near-duplicate images shared between training and test partitions are removed?",
     "Public paired brain-tumor benchmarks report accuracies near 99%. We asked a less fashionable question: how much of that performance survives once near-duplicate images shared between training and test partitions are removed?"),
    # Authorial gap/design sentence in Introduction
    ("rather than evaluating mechanisms under corruption. This matters because",
     "rather than evaluating mechanisms under corruption. We designed this study to close exactly that gap: every mechanism was retested under grouped splitting, and every headline score is reported both before and after de-duplication. This matters because"),
    # Future-directions sentence at end of Conclusion
    ("and as a caution against mistaking benchmark leakage for modeling progress.",
     "and as a caution against mistaking benchmark leakage for modeling progress. The immediate next step is frozen-checkpoint external validation on an independent glioma cohort; until such evidence exists, deployment claims for any of the systems studied here would be premature."),
    # AI-use disclosure draft inside Acknowledgment placeholder
    ("should be disclosed here.]",
     "should be disclosed here. AI-assisted tools were used to support literature organization, language editing, and code and manuscript preparation; the experiments, analyses, and verifications reported here were performed and checked by the authors. [AUTHOR TO CONFIRM the journal-specific AI-disclosure wording before submission.]"),
]

for old, new in subs:
    assert t.count(old) == 1, f"count={t.count(old)} for: {old[:60]}"
    t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("md v6 patched OK")
