"""Convert manuscript/latex_v10/main.tex to Word (.docx) via pandoc, with a
preprocessing pass that unwraps IEEEtran-specific constructs and swaps PDF
figures for their PNG twins (DOCX cannot embed vector PDF images)."""
import pathlib, re, subprocess, sys

SRC = pathlib.Path("manuscript/latex_v10/main.tex")
OUT = pathlib.Path("manuscript/latex_v10/v10_main.docx")
TMP = pathlib.Path("manuscript/latex_v10/v10_for_docx.tex")

t = SRC.read_text(encoding="utf-8")

title = re.search(r"\\title\{(.*?)\}\n", t, flags=re.S).group(1).strip()
title = re.sub(r"\s+", " ", title)

# body only: abstract .. end{document}
body = t[t.index("\\begin{abstract}"):]
body = body[: body.index("\\end{document}")]

body = body.replace("\\begin{abstract}", "\\section*{Abstract}")
body = body.replace("\\end{abstract}", "")
body = body.replace("\\begin{IEEEkeywords}", "\\noindent\\textbf{Index Terms}---")
body = body.replace("\\end{IEEEkeywords}", "")
body = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{%\n", "", body)
body = body.replace("\\end{tabular}}", "\\end{tabular}")
body = re.sub(r"(\\includegraphics\[[^\]]*\]\{[^}]*?)\.pdf\}", r"\1.png}", body)

TMP.write_text(body, encoding="utf-8")

cmd = [
    "pandoc", str(TMP.name), "-f", "latex", "-t", "docx",
    "-o", OUT.name,
    "--metadata", f"title={title}",
    "--metadata", "author=J. Devender; M. Vinoth",
    "--metadata", "lang=en",
]
r = subprocess.run(cmd, cwd=TMP.parent, capture_output=True, text=True)
print("pandoc rc:", r.returncode)
if r.stderr:
    print("stderr tail:", r.stderr[-800:])
if OUT.exists():
    print("wrote", OUT, OUT.stat().st_size, "bytes")
else:
    sys.exit("DOCX not produced")
