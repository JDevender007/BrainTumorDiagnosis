"""Render AI_DETECTION_PLAGIARISM_REPORT_v10.md to a styled PDF via ReportLab."""
import pathlib, re
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, ListFlowable, ListItem)

SRC = pathlib.Path("research_documentation/AI_DETECTION_PLAGIARISM_REPORT_v10.md")
DST = pathlib.Path("research_documentation/AI_DETECTION_PLAGIARISM_REPORT_v10.pdf")

def inline(s):
    s = escape(s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    return s

styles = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=21, spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=12, spaceAfter=5),
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=9, leading=12),
    "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=colors.white),
}

def build():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    story, bullets, i = [], [], 0

    def flush_bullets():
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(inline(b), styles["body"])) for b in bullets],
                                      bulletType="bullet", leftIndent=14, bulletFontSize=8))
            bullets.clear()

    def flush_table(rows):
        if not rows:
            return
        data = []
        for ri, row in enumerate(rows):
            data.append([Paragraph(inline(c), styles["cellb"] if ri == 0 else styles["cell"]) for c in row])
        tbl = Table(data, repeatRows=1, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#305496")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#D9E2F3")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 8))

    rows = []
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if ln.startswith("|") and ln.endswith("|"):
            if re.match(r"^\|[\s:\-\|]+\|$", ln):
                continue
            rows.append([c.strip() for c in ln.strip("|").split("|")])
            continue
        if rows:
            flush_table(rows); rows = []
        if not ln:
            flush_bullets(); continue
        if ln.startswith("# "):
            flush_bullets(); story.append(Paragraph(inline(ln[2:]), styles["title"]))
        elif ln.startswith("## "):
            flush_bullets(); story.append(Paragraph(inline(ln[3:]), styles["h1"]))
        elif ln.startswith("### "):
            flush_bullets(); story.append(Paragraph(inline(ln[4:]), styles["h2"]))
        elif ln.startswith("- "):
            bullets.append(ln[2:])
        else:
            flush_bullets()
            story.append(Paragraph(inline(ln), styles["body"]))
    if rows:
        flush_table(rows)
    flush_bullets()

    doc = SimpleDocTemplate(str(DST), pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm,
                            title="AI Detection & Plagiarism Report — Manuscript v10",
                            author="J. Devender; M. Vinoth")
    doc.build(story)
    print("wrote", DST, DST.stat().st_size, "bytes")

if __name__ == "__main__":
    build()
