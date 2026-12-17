import pathlib

p = pathlib.Path("manuscript/latex_v8/main.tex")
t = p.read_text(encoding="utf-8")

# Suppress IEEE run-in headings, use normal centered headings inside the environments
old = "\\begin{document}"
new = ("\\def\\IEEEabstractname{}\n"
       "\\def\\IEEEkeywordsname{}\n"
       "\\begin{document}")
assert t.count(old) == 1
t = t.replace(old, new, 1)

old = "\\begin{abstract}"
new = "\\begin{abstract}\n\\begin{center}\\normalfont\\bfseries Abstract\\end{center}\n\\normalfont"
assert t.count(old) == 1
t = t.replace(old, new, 1)

old = "\\begin{IEEEkeywords}"
new = "\\begin{IEEEkeywords}\n\\begin{center}\\normalfont\\bfseries Index Terms\\end{center}\n\\normalfont"
assert t.count(old) == 1
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("v8 abstract/keywords restyle patched")
