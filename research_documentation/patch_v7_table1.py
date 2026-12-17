import pathlib

p = pathlib.Path("manuscript/latex_v7/main.tex")
t = p.read_text(encoding="utf-8")

old = "\\centering\n\\small\n\\begin{tabular}{@{}p{1.7cm}p{3.4cm}p{3.8cm}p{3.5cm}p{3.1cm}@{}}"
new = "\\centering\n\\small\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}p{1.7cm}p{3.4cm}p{3.8cm}p{3.5cm}p{3.1cm}@{}}"
assert t.count(old) == 1, ("open", t.count(old))
t = t.replace(old, new)

old2 = "no external validation \\\\\n\\bottomrule\n\\end{tabular}"
new2 = "no external validation \\\\\n\\bottomrule\n\\end{tabular}}"
assert t.count(old2) == 1, ("close", t.count(old2))
t = t.replace(old2, new2)

p.write_text(t, encoding="utf-8")
print("table1 resizebox wrapped")
