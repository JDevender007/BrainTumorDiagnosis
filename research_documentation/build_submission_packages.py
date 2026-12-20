"""Generate per-journal submission packages (cover letter, checklist, declarations
fill-in) for the 8 prepared journal versions. Submitting to more than one journal
simultaneously is prohibited; packages are prepared so the next one is ready after
a rejection."""
import pathlib

J = [
 dict(slug="biomedical-signal-processing-and-control", name="Biomedical Signal Processing and Control", pub="Elsevier",
      system="Editorial Manager (https://www.editorialmanager.com/bspc/)", model="Hybrid (subscription publication free; open access optional)",
      focus="biomedical image processing, robustness, machine learning and evaluation"),
 dict(slug="computers-in-biology-and-medicine", name="Computers in Biology and Medicine", pub="Elsevier",
      system="Editorial Manager (journal page at https://www.sciencedirect.com/journal/computers-in-biology-and-medicine)", model="Hybrid",
      focus="computational medical imaging and biomedical AI"),
 dict(slug="computer-methods-and-programs-in-biomedicine", name="Computer Methods and Programs in Biomedicine", pub="Elsevier",
      system="Editorial Manager (journal page at https://www.sciencedirect.com/journal/computer-methods-and-programs-in-biomedicine)", model="Hybrid",
      focus="computational methods, reproducibility and medical image analysis"),
 dict(slug="scientific-reports", name="Scientific Reports", pub="Springer Nature",
      system="eJournalPress (submission.nature.com / journal page https://www.nature.com/srep)", model="Open access (APC applies)",
      focus="broad, carefully validated empirical research contributions"),
 dict(slug="bmc-medical-imaging", name="BMC Medical Imaging", pub="Springer Nature",
      system="Editorial Manager / Snapp (https://bmcmedimaging.biomedcentral.com/)", model="Open access (APC applies)",
      focus="MRI image analysis and evaluation methodology"),
 dict(slug="diagnostics", name="Diagnostics", pub="MDPI",
      system="MDPI Susy (https://susy.mdpi.com/)", model="Open access (APC applies)",
      focus="AI-based medical imaging, uncertainty and diagnostic-image evaluation"),
 dict(slug="journal-of-imaging", name="Journal of Imaging", pub="MDPI",
      system="MDPI Susy (https://susy.mdpi.com/)", model="Open access (APC applies)",
      focus="image processing, segmentation and image-analysis research"),
 dict(slug="journal-of-digital-imaging", name="Journal of Digital Imaging", pub="Springer",
      system="Editorial Manager (https://www.editorialmanager.com/jodi/)", model="Hybrid",
      focus="medical imaging informatics and AI-based image analysis"),
]

TITLE = "A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions"

COVER = """Dear Editors of {name},

We submit for your consideration our manuscript, "{title}", for publication as a research article.

Public paired brain-tumor benchmarks report accuracies near 99%, yet independent 2026 audits found hundreds of near-duplicate images shared across official train/test splits. Our study quantifies this leakage under definition-matched counting and asks which modeling conclusions survive decontamination. Under a reproducible cluster-grouped protocol, consumed-mask multitask learning significantly improves classification over classification-only training (paired p = 0.0013), while three widely assumed mechanisms -- reliability-gated fusion, presence-consistency loss, and disagreement-based abstention -- do not survive paired, corruption-conditional testing. Calibration collapses under strong noise beyond repair by temperature scaling, and conformal coverage is preserved only by inflating prediction sets. On patient-grouped BraTS 2024 (200 cases, four seeds per arm), modality-dropout training costs 0.027 mean Dice on complete inputs but gains up to 0.331 under missing sequences. The BraTS evaluation was executed at full scale and every reported number was independently recomputed from saved predictions and masks (zero aggregate difference).

We believe the work fits {name} because of its focus on {focus}. Its contribution is methodological and evaluative: a reusable duplicate-aware protocol, definition-matched reconciliation with concurrent audits, and degradation-conditional uncertainty measurements that prior benchmark studies do not report. Negative results are reported as findings, and no patient-level or clinical claims are made.

The manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the submission and declare no competing interests. [AUTHOR TO COMPLETE: funding statement, corresponding author, CRediT contributions, ethics statement, data/code availability, AI-use disclosure wording per journal policy.]

Thank you for your consideration.

Sincerely,
J. Devender and M. Vinoth
IFET College of Engineering, India
jdevender007@gmail.com; vinothifet1984@gmail.com
"""

CHECKLIST = """# Submission checklist --- {name} ({pub})

- Portal: {system}
- Article type to select: Research article (full paper)
- Publication model: {model}
- APC: verify the current fee on the journal's author page before submitting (prices change).

## Files to upload
| # | File | Path |
|---|---|---|
| 1 | Manuscript source | `manuscript/journals/{slug}/main.tex` |
| 2 | Compiled PDF | `manuscript/journals/{slug}/main.pdf` |
| 3 | Figures (PDF) | `outputs/figures/*.pdf` (embedded already; upload separately only if the portal asks) |
| 4 | Cover letter | `manuscript/journals/{slug}/COVER_LETTER.md` (paste into portal or upload as PDF) |
| 5 | Declarations text | `manuscript/journals/{slug}/DECLARATIONS.md` |

## Owner information required in the portal (not yet provided)
- [ ] Corresponding author designation
- [ ] Funding statement (grant names/numbers, or "no external funding")
- [ ] Competing-interests confirmation
- [ ] CRediT author-contribution roles
- [ ] Ethics/IRB determination reference (secondary public data)
- [ ] BraTS data-access/licence documentation
- [ ] AI-use disclosure wording per journal policy
- [ ] ORCID IDs (if required)
- [ ] Suggested/opposed reviewers (optional, some portals)

## Sequence
1. Create the author account / log in.
2. Start a new submission, choose the article type, upload the files above.
3. Fill in author/declaration metadata from `DECLARATIONS.md`.
4. Paste the cover letter; confirm originality declarations.
5. Build the PDF preview, confirm it renders, and submit.
6. Save the manuscript ID here: ________________________

## After submission
- Do not submit this manuscript to any other journal while it is under consideration.
- On rejection, move to the next journal on the ranked list and reuse this package structure.
"""

DECL = """# Declarations --- fill-in sheet for {name}

Paste these into the portal's metadata fields (and/or the manuscript where required).

Funding: [AUTHOR TO CONFIRM: no external funding / funder + grant number]

Competing interests: The authors declare no competing interests. [AUTHOR TO CONFIRM]

Author contributions (CRediT): [AUTHOR TO COMPLETE, e.g.:
J. Devender: Conceptualization, Methodology, Software, Investigation, Formal analysis,
Writing - original draft. M. Vinoth: Supervision, Validation, Writing - review & editing.]

Corresponding author: [AUTHOR TO DESIGNATE]

Ethics: This study is a retrospective secondary analysis of public, de-identified datasets
(BRISC 2025; BraTS 2024). No new human-participant data were collected.
[INSTITUTIONAL REVIEW/EXEMPTION REFERENCE IF REQUIRED]

Data availability: BRISC 2025 is publicly available under its dataset terms. BraTS 2024 is
distributed under challenge registration and data-use requirements. Derived split manifests
and result artifacts are retained with the project record; restricted imaging data are not
redistributed.

Code availability: https://github.com/JDevender007/BrainTumorDiagnosis

AI use: AI-assisted tools supported literature organization, language editing, and aspects
of code and manuscript preparation; the authors are responsible for experimental design,
execution, interpretation, and verification. [FINAL WORDING PER JOURNAL POLICY]

Originality: The manuscript is original and is not under consideration by any other journal.
All authors approved the submission.
"""

for e in J:
    d = pathlib.Path("manuscript/journals") / e["slug"]
    fmt = dict(name=e["name"], pub=e["pub"], system=e["system"], model=e["model"], focus=e["focus"], slug=e["slug"], title=TITLE)
    (d / "COVER_LETTER.md").write_text(COVER.format(**fmt), encoding="utf-8")
    (d / "SUBMISSION_CHECKLIST.md").write_text(CHECKLIST.format(**fmt), encoding="utf-8")
    (d / "DECLARATIONS.md").write_text(DECL.format(**fmt), encoding="utf-8")
    print("packaged", e["slug"])

print(f"{len(J)} submission packages created")
