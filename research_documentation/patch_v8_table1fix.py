import pathlib

p = pathlib.Path("manuscript/latex_v8/main.tex")
t = p.read_text(encoding="utf-8")

old = "\\begin{tabular}{@{}p{2.2cm}p{4.6cm}p{5.2cm}p{4.8cm}p{4.2cm}@{}}"
new = "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}p{2.2cm}p{4.6cm}p{5.2cm}p{4.8cm}p{4.2cm}@{}}"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, new)

old2 = "no external validation \\\\\n\\bottomrule\n\\end{tabular}"
new2 = "no external validation \\\\\n\\bottomrule\n\\end{tabular}}"
assert t.count(old2) == 1, t.count(old2)
t = t.replace(old2, new2)

p.write_text(t, encoding="utf-8")
print("table I resizebox applied")
