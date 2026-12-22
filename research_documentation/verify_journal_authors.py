import pathlib
import pymupdf

for d in sorted(pathlib.Path("manuscript/journals").iterdir()):
    pdf = d / "main.pdf"
    if not pdf.exists():
        continue
    doc = pymupdf.open(pdf)
    t = "".join(p.get_text() for p in doc).replace("\n", " ")
    has_name = "M. Ravichandran" in t
    has_mail = "mkjkravi@gmail.com" in t
    print(f"{d.name:45s} M.Ravichandran={has_name!s:5s} email={has_mail!s:5s} pages={len(doc)}")
