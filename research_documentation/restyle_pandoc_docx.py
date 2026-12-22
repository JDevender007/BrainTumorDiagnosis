"""Restyle the pandoc-converted v10 DOCX into an IEEE-like Word document while
keeping its native Word (OMML) equations.

Input : manuscript/latex_v10/v10_main.docx  (pandoc LaTeX->DOCX)
Output: manuscript/latex_v10/v10_main_word_final.docx
"""
import copy
import pathlib
import re

import docx
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

SRC = pathlib.Path("manuscript/latex_v10/v10_main.docx")
OUT = pathlib.Path("manuscript/latex_v10/v10_main_word_final.docx")
FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]

doc = docx.Document(SRC)

# ---------- page & base styles ----------
def set_page(section):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(1.0)
    section.left_margin = section.right_margin = Inches(0.617)

def set_cols(section, n, space_twips=360):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(space_twips))

for s in doc.sections:
    set_page(s)
    set_cols(s, 1)

normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(10)

def style_font(style_name, size=None, bold=None, italic=None, small_caps=None, align=None):
    st = doc.styles[style_name]
    st.font.name = FONT
    if size is not None: st.font.size = Pt(size)
    if bold is not None: st.font.bold = bold
    if italic is not None: st.font.italic = italic
    if small_caps is not None: st.font.small_caps = small_caps
    if align is not None: st.paragraph_format.alignment = align

style_font("Title", size=22, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
style_font("Author", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
style_font("Heading 1", size=10, bold=True, small_caps=True, align=WD_ALIGN_PARAGRAPH.CENTER)
style_font("Heading 2", size=10, italic=True)
style_font("Heading 3", size=10, italic=True)
for sname in ("Body Text", "First Paragraph"):
    style_font(sname, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

# paragraph spacing for headings
for sname, before, after in (("Heading 1", 10, 4), ("Heading 2", 8, 3), ("Heading 3", 6, 2)):
    pf = doc.styles[sname].paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after)

paras = doc.paragraphs

# ---------- author separator ----------
author = next(p for p in paras if p.style.name == "Author")
author.text = ""
for i, name in enumerate(("J. Devender", "M. Vinoth", "M. Ravichandran")):
    if i:
        author.add_run("\u2003\u2003")
    r = author.add_run(name); r.font.name = FONT; r.font.size = Pt(11)

# ---------- abstract run-in ----------
abs_head = next(p for p in paras if p.style.name == "Heading 1" and p.text.strip() == "Abstract")
abs_idx = list(paras).index(abs_head)
abs_body = paras[abs_idx + 1]
first_run = abs_body.runs[0] if abs_body.runs else None
lead = abs_body.insert_paragraph_before() if False else None
# prepend run-in into the abstract body paragraph itself
run = abs_body.runs[0] if abs_body.runs else abs_body.add_run("")
new_run = OxmlElement("w:r")
abs_head._element.addnext(abs_body._element)  # keep order, just remove heading below
newrun = abs_body.add_run("Abstract\u2014")
newrun.bold = True; newrun.italic = True; newrun.font.name = FONT; newrun.font.size = Pt(9)
abs_body._element.insert(0, newrun._element)  # move to front
abs_body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for rr in abs_body.runs:
    rr.font.size = Pt(9); rr.font.name = FONT
abs_head._element.getparent().remove(abs_head._element)

# ---------- index terms ----------
for p in doc.paragraphs:
    if p.text.strip().startswith("Index Terms"):
        p.text = ""
        r1 = p.add_run("Index Terms\u2014"); r1.bold = True; r1.italic = True
        r2 = p.add_run("Brain tumor classification, MRI segmentation, data leakage, near-duplicate detection, "
                       "multitask learning, calibration, selective prediction, robustness.")
        for rr in (r1, r2):
            rr.font.name = FONT; rr.font.size = Pt(9)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        break

# ---------- roman numerals for H1 (skip References/Abstract) ----------
k = 0
for p in doc.paragraphs:
    if p.style.name != "Heading 1":
        continue
    txt = p.text.strip()
    if txt.lower() == "references":
        continue
    if k < len(ROMAN):
        r = p.add_run(f" {ROMAN[k]}", hidden=False) if False else None
        p.text = ""
        run = p.add_run(f"{ROMAN[k]}. {txt.upper()}")
        run.font.name = FONT; run.font.size = Pt(10); run.bold = True; run.font.small_caps = True
        k += 1

# ---------- two-column section split before Introduction ----------
intro = next(p for p in doc.paragraphs if p.style.name == "Heading 1" and "INTRODUCTION" in p.text.upper())
sectPr = copy.deepcopy(doc.sections[0]._sectPr)
old_type = sectPr.find(qn("w:type"))
if old_type is not None:
    sectPr.remove(old_type)
type_el = OxmlElement("w:type")
type_el.set(qn("w:val"), "continuous")
sectPr.insert(0, type_el)
# attach the section break to the paragraph that ends the title block (Index Terms)
last_block_para = intro._element.getprevious()
while last_block_para is not None and last_block_para.tag != qn("w:p"):
    last_block_para = last_block_para.getprevious()
lpPr = last_block_para.find(qn("w:pPr"))
if lpPr is None:
    lpPr = OxmlElement("w:pPr")
    last_block_para.insert(0, lpPr)
lpPr.append(sectPr)
set_cols(doc.sections[-1], 2, 306)

# ---------- tables: IEEE booktabs-style rules, 8pt ----------
def set_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
        borders.append(e)
    for edge in ("left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "none")
        borders.append(e)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)
    # header row bottom rule
    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = OxmlElement("w:tcBorders")
            b = OxmlElement("w:bottom")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:color"), "000000")
            tcBorders.append(b)
            tcPr.append(tcBorders)

for tb in doc.tables:
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tb)
    for row in tb.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                for rr in p.runs:
                    rr.font.size = Pt(8); rr.font.name = FONT

# ---------- references 8pt hanging ----------
in_refs = False
for p in doc.paragraphs:
    if p.style.name == "Heading 1" and p.text.strip().lower() == "references":
        in_refs = True
        p.text = ""
        run = p.add_run("REFERENCES")
        run.font.name = FONT; run.font.size = Pt(9); run.bold = True; run.font.small_caps = True
        continue
    if in_refs and p.text.strip():
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for rr in p.runs:
            rr.font.size = Pt(8); rr.font.name = FONT

# ---------- rebuild the reference list (pandoc merged all 35 into one paragraph) ----------
tex_src = pathlib.Path("manuscript/latex_v10/main.tex").read_text(encoding="utf-8")
bib_entries = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex_src, flags=re.S)
print("bib entries in tex:", len(bib_entries))

def clean_latex(s):
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\x01", "%").replace("\x02", "&")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    return re.sub(r"\s+", " ", s).strip()

# remove the merged references paragraph(s)
for p in list(doc.paragraphs):
    if "Maier-Hein" in p.text and len(p.text) > 1000:
        p._element.getparent().remove(p._element)
        print("removed merged references paragraph")

head = doc.add_paragraph()
head.alignment = WD_ALIGN_PARAGRAPH.CENTER
head.paragraph_format.space_before = Pt(10)
head.paragraph_format.space_after = Pt(4)
rh = head.add_run("References")
rh.bold = True; rh.font.small_caps = True; rh.font.size = Pt(9); rh.font.name = FONT

for i, (key, raw) in enumerate(bib_entries, start=1):
    rp = doc.add_paragraph()
    rp.paragraph_format.left_indent = Inches(0.22)
    rp.paragraph_format.first_line_indent = Inches(-0.22)
    rp.paragraph_format.space_after = Pt(2)
    rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = rp.add_run(f"[{i}] " + clean_latex(raw))
    run.font.size = Pt(8); run.font.name = FONT

doc.save(OUT)
print("wrote", OUT, OUT.stat().st_size, "bytes")
