"""Build IEEE-format (two-column, US Letter) PDF from the TMI manuscript markdown.
No LaTeX/pandoc on this machine, so this renders IEEEtran-like layout directly:
full-width title/abstract block on page 1, then two justified Times columns,
roman-numeral centered headings, first-page affiliation footnote, page numbers."""
import pathlib, re

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph,
                                Spacer, NextPageTemplate, PageBreak, Table, TableStyle, KeepTogether)
from reportlab.lib import colors

import sys
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("BrainTumorDiagnosis_TMI_RefBased.md")
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).with_name("BrainTumorDiagnosis_TMI_IEEE.pdf")
PAGE_W, PAGE_H = LETTER
ML, MR, MT, MB = 0.65 * inch, 0.65 * inch, 0.7 * inch, 0.7 * inch
TEXT_W = PAGE_W - ML - MR
GAP = 0.25 * inch
COL_W = (TEXT_W - GAP) / 2

REPL = {"≤": "&lt;=", "≥": "&gt;=", "×": "x", "→": "-&gt;", "†": "", "α": "alpha", "τ": "tau", "λ": "lambda", "σ": "sigma", "∈": "in", "−": "-", "–": "-", "—": "---"}

def clean(t):
    # strip markdown emphasis markers (bold/italic rendered via styles instead)
    t = t.replace("**", "").replace("*", "")
    # escape XML first, then apply safe replacements incl. reportlab <super> markup
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    reps = {"≤": "&lt;=", "≥": "&gt;=", "×": "x", "→": "-&gt;", "†": "", "α": "alpha",
            "τ": "tau", "λ": "lambda", "σ": "sigma", "∈": "in", "−": "-", "–": "-",
            "—": "---", "⁻⁴": "<super>-4</super>", "³": "<super>3</super>"}
    for k, v in reps.items():
        t = t.replace(k, v)
    return t

def styles():
    return {
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=22, leading=26, alignment=TA_CENTER, spaceAfter=10),
        "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=12, leading=15, alignment=TA_CENTER, spaceAfter=12),
        "abstract": ParagraphStyle("abstract", fontName="Times-Italic", fontSize=9.5, leading=12.5, alignment=TA_JUSTIFY, spaceAfter=6),
        "index": ParagraphStyle("index", fontName="Times-Italic", fontSize=9.5, leading=12.5, alignment=TA_JUSTIFY, spaceAfter=10),
        "h1": ParagraphStyle("h1", fontName="Times-Bold", fontSize=10.5, leading=13, alignment=TA_CENTER, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("h2", fontName="Times-Bold", fontSize=10, leading=12.5, alignment=TA_LEFT, spaceBefore=9, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=12.5, alignment=TA_JUSTIFY, firstLineIndent=14, spaceAfter=3),
        "body0": ParagraphStyle("body0", fontName="Times-Roman", fontSize=10, leading=12.5, alignment=TA_JUSTIFY, spaceAfter=3),
        "tablecap": ParagraphStyle("tablecap", fontName="Times-Roman", fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceBefore=8, spaceAfter=2),
        "tabtitle": ParagraphStyle("tabtitle", fontName="Times-Roman", fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceAfter=4),
        "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=7.5, leading=9.5, alignment=TA_LEFT),
        "cellc": ParagraphStyle("cellc", fontName="Times-Roman", fontSize=7.5, leading=9.5, alignment=TA_CENTER),
        "cellh": ParagraphStyle("cellh", fontName="Times-Bold", fontSize=7.5, leading=9.5, alignment=TA_CENTER),
        "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=9, leading=11.5, alignment=TA_LEFT, leftIndent=16, firstLineIndent=-16, spaceAfter=2),
        "figcap": ParagraphStyle("figcap", fontName="Times-Italic", fontSize=8.5, leading=11, alignment=TA_JUSTIFY, spaceBefore=4, spaceAfter=8),
    }

def first_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.drawString(ML, 0.45 * inch, "Author affiliation/e-mail TO CONFIRM.")
    canvas.setFont("Times-Roman", 10)
    canvas.drawCentredString(PAGE_W / 2, 0.4 * inch, str(doc.page))
    canvas.restoreState()

def later_pages(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 10)
    canvas.drawCentredString(PAGE_W / 2, 0.4 * inch, str(doc.page))
    canvas.restoreState()

ROOT = pathlib.Path(__file__).resolve().parents[2]

def parse(md):
    lines = md.splitlines()
    blocks = []
    i = 0
    # title
    title = lines[0].lstrip("# ").strip()
    author = next(l for l in lines[1:6] if l.strip())
    text = "\n".join(lines)
    abs_m = re.search(r"## Abstract(.*?)(\*\*Index Terms)", text, re.S)
    abstract = " ".join(abs_m.group(1).split())
    idx_m = re.search(r"\*\*Index Terms\*\*(.*?)\n", text)
    index_terms = idx_m.group(1).strip() if idx_m else ""
    body = text.split("## I. Introduction", 1)[1]
    body = "## I. Introduction" + body
    blines = body.splitlines()
    j = 0
    while j < len(blines):
        line = blines[j].rstrip()
        if not line.strip():
            j += 1; continue
        if line.startswith("## "):
            blocks.append(("h1", line[3:].strip())); j += 1; continue
        if line.startswith("### "):
            blocks.append(("h2", line[4:].strip())); j += 1; continue
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                blocks.append(("fig", (m.group(2), m.group(1))))
            j += 1; continue
        if line.startswith("TABLE "):
            cap = line.strip()
            rows = []
            j += 1
            while j < len(blines) and not blines[j].strip().startswith("###"):
                s = blines[j].strip()
                if s.startswith("|") and "---" not in s:
                    rows.append([c.strip() for c in s.strip("|").split("|")])
                elif rows and not s:
                    break
                j += 1
            blocks.append(("table", (cap, rows))); continue
        # paragraph: join until blank or heading
        para = [line]
        j += 1
        while j < len(blines) and blines[j].strip() and not blines[j].startswith("#"):
            para.append(blines[j].strip()); j += 1
        blocks.append(("p", " ".join(para)))
    return title, author, abstract, index_terms, blocks

def main():
    md = SRC.read_text(encoding="utf-8")
    title, author, abstract, index_terms, blocks = parse(md)
    S = styles()
    doc = BaseDocTemplate(str(OUT), pagesize=LETTER, leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                          title="Brain Tumor Diagnosis — IEEE TMI Manuscript (Draft)", author="Devender J.")
    top_h = 3.35 * inch
    full_frame = Frame(ML, PAGE_H - MT - top_h, TEXT_W, top_h, id="full", leftPadding=6, rightPadding=6, topPadding=0, bottomPadding=0)
    col_h = PAGE_H - MT - MB - top_h - 0.12 * inch
    left1 = Frame(ML, MB, COL_W, col_h, id="l1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right1 = Frame(ML + COL_W + GAP, MB, COL_W, col_h, id="r1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    left2 = Frame(ML, MB, COL_W, PAGE_H - MT - MB, id="l2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right2 = Frame(ML + COL_W + GAP, MB, COL_W, PAGE_H - MT - MB, id="r2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([
        PageTemplate(id="First", frames=[full_frame, left1, right1], onPage=first_page),
        PageTemplate(id="Body", frames=[left2, right2], onPage=later_pages),
    ])
    story = []
    story.append(Paragraph(clean(title), S["title"]))
    story.append(Paragraph(clean(author.split("[")[0].strip()), S["author"]))
    story.append(Paragraph("<b>Abstract—</b>" + clean(abstract), S["abstract"]))
    story.append(Paragraph("<b>Index Terms—</b>" + clean(index_terms), S["index"]))
    story.append(NextPageTemplate("Body"))
    first_para = True
    refs_mode = False
    for kind, content in blocks:
        if kind == "h1":
            refs_mode = content.strip().lower().startswith("references")
            story.append(Paragraph(clean(content.upper()), S["h1"]))
            first_para = True
        elif kind == "h2":
            story.append(Paragraph(clean(content), S["h2"])); first_para = True
        elif kind == "fig":
            from reportlab.platypus import Image as RLImage
            from PIL import Image as PILImage
            rel, caption = content
            ipath = ROOT / rel
            if ipath.exists():
                with PILImage.open(ipath) as im:
                    aw, ah = im.size
                w = COL_W; h = w * ah / aw
                story.append(KeepTogether([RLImage(str(ipath), width=w, height=h),
                                           Paragraph(clean(caption), S["figcap"])]))
            first_para = False
        elif kind == "table":
            cap, rows = content
            if rows:
                header = [Paragraph(clean(c), S["cellh"]) for c in rows[0]]
                data = [header]
                for r in rows[1:]:
                    data.append([Paragraph(clean(r[0]), S["cell"])] + [Paragraph(clean(c), S["cellc"]) for c in r[1:]])
                widths = [COL_W * 0.30] + [COL_W * 0.70 / (len(rows[0]) - 1)] * (len(rows[0]) - 1)
                t = Table(data, colWidths=widths, hAlign="CENTER")
                t.setStyle(TableStyle([
                    ("LINEABOVE", (0, 0), (-1, 0), 0.7, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.7, colors.black),
                    ("LINEBELOW", (0, 1), (-1, 1), 0.4, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]))
                story.append(KeepTogether([Paragraph(clean(cap.split()[0] + " " + cap.split()[1]) if len(cap.split()) > 1 else clean(cap), S["tablecap"]),
                                           Paragraph(clean(" ".join(cap.split()[2:]).upper() or "RESULTS"), S["tabtitle"]), t]))
            first_para = False
        else:
            txt = content
            if txt.startswith("*Figures (production)"):
                story.append(Paragraph(clean(txt.strip("*")), S["figcap"])); continue
            if refs_mode:
                story.append(Paragraph(clean(txt), S["ref"]))
            else:
                story.append(Paragraph(clean(txt), S["body"] if not first_para else S["body0"]))
            first_para = False
    doc.build(story)
    print("built", OUT, OUT.stat().st_size)

if __name__ == "__main__":
    main()
