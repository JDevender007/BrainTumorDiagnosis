import pathlib
import pymupdf

for d in sorted(pathlib.Path("manuscript/journals").iterdir()):
    pdf = d / "main.pdf"
    if not pdf.exists():
        continue
    doc = pymupdf.open(pdf)
    t = "".join(p.get_text() for p in doc).replace("\n", " ")
    print(f"{d.name:45s} Ravichandran={('Ravichandran' in t)!s:5s} Devender={('Devender' in t)!s:5s} pages={len(doc)}")
