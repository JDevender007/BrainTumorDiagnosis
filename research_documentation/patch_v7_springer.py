import pathlib, re

p = pathlib.Path("manuscript/latex_v7/main.tex")
t = p.read_text(encoding="utf-8")

# --- 1. Class + preamble: IEEEtran -> Springer Nature sn-jnl ---
old_pre = r"""\documentclass[journal]{IEEEtran}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{cite}
\usepackage{array}"""
new_pre = r"""\documentclass[pdflatex,sn-nature]{sn-jnl}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}"""
assert t.count(old_pre) == 1
t = t.replace(old_pre, new_pre)

# --- 2. Title/author block -> Springer format ---
old_title = r"""\title{Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation in MRI: Cluster-Grouped Protocols, Fusion Ablations, and Corruption-Conditional Selective Prediction}

\author{J.~Devender%
\thanks{J. Devender is with the B.E. Computer Science and Engineering program, IFET College of Engineering (e-mail: jdevender007@gmail.com).}%
\and
M.~Vinoth%
\thanks{M. Vinoth is with the Department of Chemistry, IFET College of Engineering (e-mail: vinothifet1984@gmail.com).}}

\markboth{IEEE Transactions on Medical Imaging,~Vol.~XX, No.~XX, 2026}%
{Devender and Vinoth: Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation}

\maketitle"""
new_title = r"""\title[Duplicate-aware evaluation of joint brain tumor classification and segmentation]{Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation in MRI: Cluster-Grouped Protocols, Fusion Ablations, and Corruption-Conditional Selective Prediction}

\author[1]{\fnm{J.} \sur{Devender}}\email{jdevender007@gmail.com}
\author[2]{\fnm{M.} \sur{Vinoth}}\email{vinothifet1984@gmail.com}

\affil[1]{\orgdiv{B.E. Computer Science and Engineering}, \orgname{IFET College of Engineering}}
\affil[2]{\orgdiv{Department of Chemistry}, \orgname{IFET College of Engineering}}

\maketitle"""
assert t.count(old_title) == 1
t = t.replace(old_title, new_title)

# --- 3. Abstract: fresh <=200-word version (same verified numbers) ---
abs_m = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", t, flags=re.S)
assert abs_m
new_abs = r"""Public paired brain-tumor benchmarks report accuracies near 99\%, yet near-duplicate images shared across official train/test partitions may inflate them. We evaluated joint classification and segmentation on BRISC 2025 (6,000 slices) under a perceptual-hash cluster-grouped protocol (3,311 clusters, no cluster spanning partitions). Under matched definitions, 402 of 1,000 official-test images have a $\leq$6-Hamming neighbour in the cluster-training pool; 431 cross-split pairs at distance $\leq$4 closely match the 439 reported elsewhere. Consumed-mask multitask learning beat classification-only training (98.7\% vs.\ 97.7\%, paired $p=0.0013$), but reliability-gated fusion, presence-consistency loss, and disagreement-based abstention did not help. Calibration was accurate when clean (ECE $\approx$0.01) yet collapsed under strong Gaussian noise (0.63), beyond repair by temperature scaling; conformal coverage survived only through inflated prediction sets. In patient-grouped BraTS 2024 (200 cases, four seeds per arm), modality-dropout training cost 0.027 mean Dice on complete inputs but gained up to 0.33 under missing sequences. Cluster-grouped splitting with full and de-duplicated reporting should be a minimum standard for paired brain-tumor benchmarks, and uncertainty claims require corruption-conditional validation. No patient-level or clinical claims are made."""
t = t[:abs_m.start(1)] + new_abs + t[abs_m.end(1):]

# --- 4. Keywords block -> Springer \keywords ---
old_kw = r"""\begin{IEEEkeywords}
Brain tumor classification, segmentation, data leakage, near-duplicate detection, multitask learning, calibration, selective prediction, robustness.
\end{IEEEkeywords}"""
new_kw = r"""\keywords{Brain tumor classification, segmentation, data leakage, near-duplicate detection, multitask learning, calibration, selective prediction, robustness}"""
assert t.count(old_kw) == 1
t = t.replace(old_kw, new_kw)

# --- 5. Section cross-references IV/III roman -> Arabic (Springer) ---
sec_map = [
    ("Section~IV-A", "Section~4.1"), ("Section~IV-B", "Section~4.2"),
    ("Section~IV-D", "Section~4.4"), ("Section~IV-E", "Section~4.5"),
    ("Section~IV-F", "Section~4.6"), ("Section~IV-G", "Section~4.7"),
    ("Section~IV-H", "Section~4.8"), ("Sections~IV-B--D", "Sections~4.2--4.4"),
    ("Section~III-B", "Section~3.2"), ("Section~III-D", "Section~3.4"),
    ("Section~III", "Section~3"), ("Section~IV", "Section~4"),
    ("Section~V", "Section~5"), ("Section~I", "Section~1"),
]
for old, new in sec_map:
    t = t.replace(old, new)

# --- 6. Table roman numerals -> Arabic ---
for r, a in [("I", "1"), ("II", "2"), ("III", "3"), ("IV", "4"), ("V", "5")]:
    t = t.replace(f"Table~{r}", f"Table~{a}")
    t = t.replace(f"Table {r} ", f"Table {a} ")
    t = t.replace(f"(Table~{r})", f"(Table~{a})")

# --- 7. Appendix at end: Springer uses \appendix too; keep. Acknowledgements heading for Springer ---
t = t.replace(r"\section*{Acknowledgment}", r"\section*{Acknowledgements}")
t = t.replace(r"\section*{Declarations}", r"\section*{Declarations}")

p.write_text(t, encoding="utf-8")
print("v7 patched OK")

# word count of new abstract (strip latex commands roughly)
words = re.findall(r"[A-Za-z0-9]+(?:[.,][0-9]+)?", new_abs)
print("abstract approx words:", len(words))
