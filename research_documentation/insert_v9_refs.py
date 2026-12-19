import pathlib, re

src = pathlib.Path("manuscript/latex_v8/main.tex").read_text(encoding="utf-8")
m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", src, flags=re.S)
assert m, "bib block not found in v8"
bib = m.group(0)
print("bib chars:", len(bib), "entries:", bib.count("\\bibitem"))

dst = pathlib.Path("manuscript/latex_v9/main.tex")
t = dst.read_text(encoding="utf-8")
assert t.count("%REFS%") == 1
t = t.replace("%REFS%", bib)
dst.write_text(t, encoding="utf-8")
print("v9 bibliography inserted")
