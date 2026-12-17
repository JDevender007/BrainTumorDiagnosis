import pathlib

p = pathlib.Path("manuscript/latex_v7/main.tex")
t = p.read_text(encoding="utf-8")

# Table I: rescale p-widths to fit single-column textwidth (~15.5cm)
old = r"\begin{tabular}{@{}p{2.2cm}p{4.6cm}p{5.2cm}p{4.8cm}p{4.2cm}@{}}"
new = r"\begin{tabular}{@{}p{1.7cm}p{3.4cm}p{3.8cm}p{3.5cm}p{3.1cm}@{}}"
assert t.count(old) == 1
t = t.replace(old, new)

# Table IV (BraTS full): wrap tabular in resizebox
old = r"""\centering
\small
\begin{tabular}{@{}lcccccc@{}}"""
new = r"""\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}"""
assert t.count(old) == 1
t = t.replace(old, new)

old = "Mean & 0.7595 & 0.7322 & --- & --- & --- & --- \\\\\n\\bottomrule\n\\end{tabular}"
new = "Mean & 0.7595 & 0.7322 & --- & --- & --- & --- \\\\\n\\bottomrule\n\\end{tabular}}"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("table fixes patched")
