import pathlib

p = pathlib.Path("manuscript/latex_v8/main.tex")
t = p.read_text(encoding="utf-8")

# Force IEEEtran's centered-heading branches (class else-branch code), with paired ends.
old = "\\begin{document}"
new = r"""\makeatletter
\def\abstract{\normalfont\bgroup\par\addvspace{0.5\baselineskip}\centering\vspace{-1.78ex}\@IEEEabskeysecsize\textbf{\abstractname}\par\addvspace{0.5\baselineskip}\egroup\quotation\@IEEEabskeysecsize\@IEEEgobbleleadPARNLSP}
\def\endabstract{\relax\vspace{1.34ex}\par\endquotation\normalfont\normalsize}
\def\IEEEkeywords{\normalfont\bgroup\par\addvspace{0.5\baselineskip}\centering\@IEEEabskeysecsize\textbf{\IEEEkeywordsname}\par\addvspace{0.5\baselineskip}\egroup\quotation\@IEEEabskeysecsize\@IEEEgobbleleadPARNLSP}
\def\endIEEEkeywords{\relax\vspace{0.67ex}\par\endquotation\normalfont\normalsize}
\makeatother
\begin{document}"""
assert t.count(old) == 1
t = t.replace(old, new, 1)

# Author separator spacing (two authors were crammed together)
old_and = "\\and\nM.~Vinoth%"
assert t.count(old_and) == 1
t = t.replace(old_and, "\\quad\\and\nM.~Vinoth%")

p.write_text(t, encoding="utf-8")
print("v8 rebuilt with class-native centered headings")
