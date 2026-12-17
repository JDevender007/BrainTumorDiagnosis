import pathlib, re, shutil

shutil.copy("manuscript/latex_v6/main.tex", "manuscript/latex_v8/main.tex")
p = pathlib.Path("manuscript/latex_v8/main.tex")
t = p.read_text(encoding="utf-8")

# Author spacing fix only
old_and = "\\and\nM.~Vinoth%"
assert t.count(old_and) == 1
t = t.replace(old_and, "\\quad\\and\nM.~Vinoth%")

# Wrap abstract+keywords in \IEEEtitleabstractindextext before \maketitle (proper IEEEtran usage)
m = re.search(r"\\begin\{abstract\}.*?\\end\{IEEEkeywords\}\n", t, flags=re.S)
assert m, "abstract block not found"
block = m.group(0)
t = t[:m.start()] + t[m.end():]
wrapped = "\\IEEEtitleabstractindextext{%\n" + block + "}\n"
assert t.count("\\maketitle") == 1
t = t.replace("\\maketitle", wrapped + "\\maketitle", 1)

p.write_text(t, encoding="utf-8")
print("v8 proper IEEE title-block wrap applied")
