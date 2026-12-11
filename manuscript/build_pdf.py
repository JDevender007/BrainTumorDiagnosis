"""Build PDF from manuscript.md via reportlab (fallback when pandoc unavailable)."""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build(md_path: Path, pdf_path: Path):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                            leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Reliability-Aware Multi-Task Learning for Brain Tumor Classification and Segmentation")
    story = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            story.append(Spacer(1, 4))
            continue
        clean = re.sub(r"[*_`]", "", s)
        clean = clean.replace("&", "&amp;")
        if s.startswith("# "):
            story.append(Paragraph(clean[2:], styles["Title"]))
        elif s.startswith("## "):
            story.append(Paragraph(clean[3:], styles["Heading1"]))
            story.append(Spacer(1, 4))
        elif s.startswith("### "):
            story.append(Paragraph(clean[4:], styles["Heading2"]))
        elif s.startswith("- "):
            story.append(Paragraph(clean[2:], styles["Bullet"]))
        elif s.startswith("|"):
            story.append(Paragraph(clean, styles["Code"]))
        else:
            story.append(Paragraph(clean, styles["BodyText"]))
    doc.build(story)
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    build(Path("manuscript/manuscript.md"), Path("manuscript/manuscript.pdf"))
