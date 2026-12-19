"""Generate per-journal manuscript versions from final v10 (latex_v10/main.tex).
Publishers: Elsevier (elsarticle), Springer Nature (sn-jnl), MDPI (mdpi ACS).
Same verified body/results; only front matter + class + cross-ref numbering adapted.
Submit only ONE version to ONE journal (same study)."""
import pathlib, re, shutil

SRC = pathlib.Path("manuscript/latex_v10/main.tex").read_text(encoding="utf-8")
V7 = pathlib.Path("manuscript/latex_v7/main.tex").read_text(encoding="utf-8")
TITLE = "A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions"

def grab(pattern, s):
    m = re.search(pattern, s, flags=re.S)
    assert m, pattern[:60]
    return m.group(0)

abstract10 = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", SRC, flags=re.S).group(1).strip()
abstract7 = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", V7, flags=re.S).group(1).strip()
keywords = ("Brain tumor classification; MRI segmentation; data leakage; near-duplicate detection; "
            "multitask learning; calibration; selective prediction; robustness")
body = re.search(r"(\\section\{Introduction\}.*?)(?=\\begin\{thebibliography\})", SRC, flags=re.S).group(1).strip()
bib = grab(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", SRC)

# Arabic cross-references for non-IEEE classes
sec_map = [
    ("Section~IV-A", "Section~4.1"), ("Section~IV-B", "Section~4.2"),
    ("Section~IV-D", "Section~4.4"), ("Section~IV-E", "Section~4.5"),
    ("Section~IV-F", "Section~4.6"), ("Section~IV-G", "Section~4.7"),
    ("Section~IV-H", "Section~4.8"), ("Sections~IV-B--D", "Sections~4.2--4.4"),
    ("Section~III-B", "Section~3.2"), ("Section~III-D", "Section~3.4"),
    ("Section~III", "Section~3"), ("Section~IV", "Section~4"),
    ("Section~V", "Section~5"), ("Section~I", "Section~1"),
]
def arabic(s):
    for old, new in sec_map:
        s = s.replace(old, new)
    for r, a in [("I", "1"), ("II", "2"), ("III", "3"), ("IV", "4"), ("V", "5")]:
        s = s.replace(f"Table~{r}", f"Table~{a}")
    return s

body_ar = arabic(body)
FIG = "../../../outputs/figures"

def elsevier(journal, slug):
    kw = " \\sep ".join(k.strip() for k in keywords.split(";"))
    tex = rf"""\documentclass[preprint,12pt,numbers]{{elsarticle}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\journal{{{journal}}}
\begin{{document}}
\begin{{frontmatter}}
\title{{{TITLE}}}
\author[1]{{J. Devender}}\ead{{jdevender007@gmail.com}}
\author[2]{{M. Vinoth}}\ead{{vinothifet1984@gmail.com}}
\affiliation[1]{{organization={{B.E. Computer Science and Engineering, IFET College of Engineering}}, country={{India}}}}
\affiliation[2]{{organization={{Department of Chemistry, IFET College of Engineering}}, country={{India}}}}
\begin{{abstract}}
{abstract10}
\end{{abstract}}
\begin{{keyword}}
{kw}
\end{{keyword}}
\begin{{highlights}}
\item Duplicate-aware cluster-grouped evaluation is proposed for paired brain-tumor benchmarks.
\item Consumed-mask multitask learning significantly improves classification ($p=0.0013$).
\item Reliability gating, consistency, and disagreement abstention do not beat simple alternatives.
\item Calibration collapses under strong corruption; conformal coverage needs inflated sets.
\item Modality dropout trades complete-input Dice for large missing-modality gains.
\end{{highlights}}
\end{{frontmatter}}
{body_ar}
{bib}
\end{{document}}
"""
    return tex

def springer(abstract, slug):
    # sn-jnl single-column: drop \resizebox wrappers (they break grouping inside floats)
    body_sp = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{%\n(\\begin\{tabular\}.*?\\end\{tabular\})\}",
                     lambda m: m.group(1), body_ar, flags=re.S)
    tex = rf"""\documentclass[pdflatex,sn-nature]{{sn-jnl}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\begin{{document}}
\title[Systematic evaluation under duplication and corruptions]{{{TITLE}}}
\author[1]{{\fnm{{J.}} \sur{{Devender}}}}\email{{jdevender007@gmail.com}}
\author[2]{{\fnm{{M.}} \sur{{Vinoth}}}}\email{{vinothifet1984@gmail.com}}
\affil[1]{{\orgdiv{{B.E. Computer Science and Engineering}}, \orgname{{IFET College of Engineering}}, \orgaddress{{India}}}}
\affil[2]{{\orgdiv{{Department of Chemistry}}, \orgname{{IFET College of Engineering}}, \orgaddress{{India}}}}
\abstract{{{abstract}}}
\keywords{{Brain tumor classification, MRI segmentation, data leakage, near-duplicate detection, multitask learning, calibration, selective prediction, robustness}}
\maketitle
{body_sp}
{bib}
\end{{document}}
"""
    return tex

def mdpi(jcode, slug):
    kw = keywords.replace("; ", ", ")
    tex = rf"""\documentclass[{jcode},article,submit,moreauthors]{{Definitions/mdpi}}
\Title{{{TITLE}}}
\Author{{J. Devender \authormark{{1,*}}, and M. Vinoth \authormark{{2}}}}
\AuthorNames{{J. Devender and M. Vinoth}}
\address{{\affiliation{{1}}{{B.E. Computer Science and Engineering, IFET College of Engineering, India; jdevender007@gmail.com}} \affiliation{{2}}{{Department of Chemistry, IFET College of Engineering, India; vinothifet1984@gmail.com}}}}
\corres{{Correspondence: jdevender007@gmail.com}}
\abstract{{{abstract10}}}
\keyword{{{kw}}}
\begin{{document}}
{body_ar}
\authorcontributions{{Conceptualization, methodology, experiments, analysis and writing were carried out by the authors jointly; all authors reviewed the final manuscript.}}
\funding{{No external funding was received for this study.}}
\institutionalreview{{Retrospective secondary analysis of public, de-identified datasets; no new human-participant data were collected.}}
\informedconsent{{Not applicable.}}
\dataavailability{{BRISC 2025 is publicly available under its dataset terms. BraTS 2024 is distributed under challenge registration and data-use requirements. Derived split manifests and experimental artifacts are retained in the project record; original restricted imaging data will not be redistributed.}}
\acknowledgments{{The authors acknowledge the providers of the BRISC 2025 and BraTS 2024 datasets. AI-assisted tools were used to support literature organization, language editing, and aspects of code and manuscript preparation; the authors are responsible for the experimental design, execution, interpretation, and verification of the reported results.}}
\conflictsofinterest{{The authors declare no conflict of interest.}}
{bib}
\end{{document}}
"""
    return tex

JOURNALS = [
    ("biomedical-signal-processing-and-control", "Biomedical Signal Processing and Control", "Elsevier", lambda s: elsevier("Biomedical Signal Processing and Control", s)),
    ("computers-in-biology-and-medicine", "Computers in Biology and Medicine", "Elsevier", lambda s: elsevier("Computers in Biology and Medicine", s)),
    ("computer-methods-and-programs-in-biomedicine", "Computer Methods and Programs in Biomedicine", "Elsevier", lambda s: elsevier("Computer Methods and Programs in Biomedicine", s)),
    ("scientific-reports", "Scientific Reports", "Springer Nature", lambda s: springer(abstract7, s)),
    ("bmc-medical-imaging", "BMC Medical Imaging", "Springer Nature", lambda s: springer(abstract10, s)),
    ("diagnostics", "Diagnostics", "MDPI", lambda s: mdpi("diagnostics", s)),
    ("journal-of-imaging", "Journal of Imaging", "MDPI", lambda s: mdpi("jimaging", s)),
    ("journal-of-digital-imaging", "Journal of Digital Imaging", "Springer Nature", lambda s: springer(abstract10, s)),
]

base = pathlib.Path("manuscript/journals")
for slug, name, pub, gen in JOURNALS:
    d = base / slug
    d.mkdir(parents=True, exist_ok=True)
    tex = gen(slug)
    # figure paths are relative to manuscript/latex_v10 (=../../outputs); journals/<slug> needs ../../../outputs
    tex = tex.replace("../../outputs/figures", FIG)
    (d / "main.tex").write_text(tex, encoding="utf-8")
    if pub == "Elsevier":
        pass
    elif pub == "Springer Nature":
        shutil.copy("manuscript/latex_v7/sn-jnl.cls", d / "sn-jnl.cls")
        shutil.copy("manuscript/latex_v7/sn-nature.bst", d / "sn-nature.bst")
    elif pub == "MDPI":
        src_defs = pathlib.Path("manuscript/journals/_mdpi_template/Definitions")
        dst_defs = d / "Definitions"
        dst_defs.mkdir(exist_ok=True)
        for f in src_defs.iterdir():
            if f.is_file():
                shutil.copy(f, dst_defs / f.name)
    print("generated", slug)
print("done", len(JOURNALS), "journals")
