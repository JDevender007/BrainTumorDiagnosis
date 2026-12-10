"""Build DOCX (and check PDF) from manuscript.md. Usage:
  python -m manuscript.build_docx --md manuscript/manuscript.md --out manuscript/manuscript.docx
PDF: if pandoc is available it is invoked; otherwise only DOCX is produced
and the pandoc command is printed.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def build(md_path: Path, out_path: Path):
    from docx import Document
    doc = Document()
    text = md_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            doc.add_heading(s[2:].strip(), level=0)
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
        elif s.startswith("- ") or s.startswith("* "):
            doc.add_paragraph(s[2:].strip(), style="List Bullet")
        elif re.match(r"^\d+\.\s", s):
            doc.add_paragraph(re.sub(r"^\d+\.\s", "", s), style="List Number")
        elif s.startswith("|"):
            doc.add_paragraph(s)
        else:
            # strip markdown emphasis/backticks crudely for body text
            clean = re.sub(r"[*_`]", "", s)
            doc.add_paragraph(clean)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"wrote {out_path}")
    if shutil.which("pandoc"):
        pdf = out_path.with_suffix(".pdf")
        subprocess.run(["pandoc", str(out_path), "-o", str(pdf)], check=False)
        print(f"pdf: {pdf} exists={pdf.exists()}")
    else:
        print("pandoc not found; PDF command: pandoc manuscript.docx -o manuscript.pdf (or LibreOffice convert)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="manuscript/manuscript.md")
    ap.add_argument("--out", default="manuscript/manuscript.docx")
    args = ap.parse_args()
    build(Path(args.md), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
