import pathlib, subprocess, re

base = pathlib.Path("manuscript/journals")
slugs = ["biomedical-signal-processing-and-control", "computers-in-biology-and-medicine",
         "computer-methods-and-programs-in-biomedicine", "scientific-reports",
         "bmc-medical-imaging", "diagnostics", "journal-of-imaging", "journal-of-digital-imaging"]
for slug in slugs:
    d = base / slug
    ok = True
    for run in (1, 2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=d,
                           capture_output=True, text=True, timeout=1200)
    pdf = d / "main.pdf"
    log = (d / "main.log").read_text(encoding="utf-8", errors="ignore") if (d / "main.log").exists() else ""
    errs = [ln for ln in log.splitlines() if ln.startswith("! ")][:3]
    pages = "?"
    if pdf.exists():
        import pymupdf
        pages = len(pymupdf.open(pdf))
    print(f"{slug}: pdf={'OK' if pdf.exists() else 'FAIL'} pages={pages} errors={errs if errs else 'none'}")
