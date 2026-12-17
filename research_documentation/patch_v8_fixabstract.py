import pathlib

p = pathlib.Path("manuscript/latex_v8/main.tex")
t = p.read_text(encoding="utf-8")

# Remove previous hack (empty names + inserted centers)
t = t.replace("\\def\\IEEEabstractname{}\n\\def\\IEEEkeywordsname{}\n", "")
t = t.replace("\\begin{abstract}\n\\begin{center}\\normalfont\\bfseries Abstract\\end{center}\n\\normalfont",
              "\\begin{abstract}")
t = t.replace("\\begin{IEEEkeywords}\n\\begin{center}\\normalfont\\bfseries Index Terms\\end{center}\n\\normalfont",
              "\\begin{IEEEkeywords}")

# Redefine both environments with normal centered headings (preamble, before \begin{document})
old = "\\begin{document}"
new = ("\\renewenvironment{abstract}{\\normalfont{\\centering\\normalfont\\bfseries Abstract\\par}\\small}{\\normalsize}\n"
       "\\renewenvironment{IEEEkeywords}{\\normalfont{\\centering\\normalfont\\bfseries Index Terms\\par}\\small}{\\normalsize}\n"
       "\\begin{document}")
assert t.count(old) == 1
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("v8 abstract env redefined")
