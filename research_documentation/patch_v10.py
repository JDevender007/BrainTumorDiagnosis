import pathlib, re

p = pathlib.Path("manuscript/latex_v10/main.tex")
t = p.read_text(encoding="utf-8")

# 1) Title rename + running head
old_title = r"\title{Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation in MRI: Cluster-Grouped Protocols, Fusion Ablations, and Corruption-Conditional Selective Prediction}"
new_title = r"\title{A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions}"
assert t.count(old_title) == 1
t = t.replace(old_title, new_title)

old_run = "{Devender and Vinoth: Duplicate-Aware Evaluation of Joint Brain Tumor Classification and Segmentation}"
new_run = "{Devender and Vinoth: Systematic Evaluation Under Data Duplication and Image Corruptions}"
assert t.count(old_run) == 1
t = t.replace(old_run, new_run)

# 2) Fresh abstract (same verified numbers, <=250 words)
abs_m = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", t, flags=re.S)
assert abs_m
new_abs = r"""\begin{abstract}
Brain-tumor models are only as trustworthy as the partitions used to evaluate them. Slice-based MRI benchmarks often place near-identical images on both sides of official train/test splits, so headline accuracy can reflect memorization rather than generalization to unseen scans. We audited BRISC 2025 (6,000 slices) by perceptual hashing and rebuilt the evaluation around duplicate clusters (3,311 clusters; no cluster spanning partitions). Under matched definitions, 402 of 1,000 official-test images have a $\leq$6-Hamming neighbour in the cluster-training pool (431 pairs at distance $\leq$4, vs.\ 439 reported elsewhere); 598 images remain after de-duplication. Consumed-mask multitask learning beat matched classification-only training ($98.73\pm0.32\%$ vs.\ $97.70\pm0.35\%$, paired $p=0.0013$), yet reliability gating, attention, presence consistency, and disagreement-based abstention gave no significant benefit over concatenation or entropy. Calibration was sound when clean (ECE $\approx$0.01) but collapsed under strong Gaussian noise (0.632); temperature scaling reached only 0.587. On patient-grouped BraTS 2024 (200 cases, four seeds per arm), modality dropout cost 0.027 mean Dice with complete inputs yet gained up to 0.331 when T2/FLAIR were missing. Duplicate-aware partitioning, de-duplicated reporting, and corruption-conditional uncertainty testing should be minimum practice for paired brain-tumor benchmarks. No patient-level or clinical claims are made.
\end{abstract}"""
t = t[:abs_m.start()] + new_abs + t[abs_m.end():]

# 3) Keywords trimmed to 8 terms
kw_m = re.search(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", t, flags=re.S)
assert kw_m
new_kw = ("\\begin{IEEEkeywords}\n"
          "Brain tumor classification, MRI segmentation, data leakage, near-duplicate detection, multitask learning, calibration, selective prediction, robustness.\n"
          "\\end{IEEEkeywords}")
t = t[:kw_m.start()] + new_kw + t[kw_m.end():]

# 4) Fit single-column tables (main results + supplementary) with resizebox
old = "\\begin{tabular}{@{}lccccc@{}}"
assert t.count(old) == 1
t = t.replace(old, "\\resizebox{\\columnwidth}{!}{%\n" + old)
old = "DenseNet-cls & $0.9770\\pm0.0035$ & 0.9785 & 0.0167 & 0.0386 & --- \\\\\n\\bottomrule\n\\end{tabular}"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, "DenseNet-cls & $0.9770\\pm0.0035$ & 0.9785 & 0.0167 & 0.0386 & --- \\\\\n\\bottomrule\n\\end{tabular}}")

old = "\\begin{tabular}{@{}lccc@{}}"
assert t.count(old) == 1
t = t.replace(old, "\\resizebox{\\columnwidth}{!}{%\n" + old)
old = "\\multicolumn{4}{@{}l}{\\footnotesize *Classification head receives no loss by construction.}\\\\\n\\end{tabular}"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, "\\multicolumn{4}{@{}l}{\\footnotesize *Classification head receives no loss by construction.}\\\\\n\\end{tabular}}")

p.write_text(t, encoding="utf-8")
words = len(re.findall(r"[A-Za-z0-9]+(?:[.,][0-9]+)?", new_abs))
print("v10 patched; abstract approx words:", words)
