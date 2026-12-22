"""Rebuild v10 as a Word document that mirrors the IEEE PDF typography:
US Letter, IEEE margins, full-width title/abstract block, then two-column
body (Word-native columns), Times fonts, Roman-numeral section headings,
tables as Word tables, figures embedded as PNG, references numbered.

Parses manuscript/latex_v10/main.tex directly.
"""
import pathlib, re
from docx import Document
from docx.enum.section import WD_SECTION, WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, Cm, RGBColor

TEX = pathlib.Path("manuscript/latex_v10/main.tex")
OUT = pathlib.Path("manuscript/latex_v10/v10_main_word_ieee.docx")
FIGROOT = pathlib.Path("outputs/figures")

t = TEX.read_text(encoding="utf-8")

# ---------------- reference numbering ----------------
bib_keys = re.findall(r"\\bibitem\{([^}]*)\}", t)
num = {k: i + 1 for i, k in enumerate(bib_keys)}

# ---------------- inline LaTeX -> runs ----------------
MATH = {
    r"\pm": "\u00b1", r"\leq": "\u2264", r"\geq": "\u2265", r"\tau": "\u03c4",
    r"\times": "\u00d7", r"\approx": "\u2248", r"\sim": "\u223c", r"\rightarrow": "\u2192",
    r"\mu": "\u03bc", r"\sigma": "\u03c3", r"\epsilon": "\u03f5", r"\lambda": "\u03bb",
    r"\alpha": "\u03b1", r"\Delta": "\u0394", r"\mathcal{L}": "L", r"\mathbb{1}": "1",
    r"\bar{p}": "p\u0304", r"\hat{y}": "\u0177", r"\sum": "\u2211", r"\mid": "|",
}

def latex_to_runs(s):
    """Return list of (text, bold, italic) from an inline LaTeX string."""
    s = s.replace(r"\%", "\x01").replace(r"\&", "\x02")
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",") if k.strip() in num) + "]", s)
    s = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", lambda m: "\x03" + m.group(1) + "\x04", s)
    s = re.sub(r"\\textbf\{([^{}]*)\}", lambda m: "\x05" + m.group(1) + "\x06", s)
    s = re.sub(r"\$([^$]+)\$", lambda m: m.group(1), s)
    s = re.sub(r"\\ref\{[^}]*\}", "X", s)
    for k, v in MATH.items():
        s = s.replace(k, v)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\x01", "%").replace("\x02", "&")
    runs, bold, ital = [], False, False
    buf = ""
    for ch in s:
        if ch == "\x03": ital = True; continue
        if ch == "\x04": ital = False; continue
        if ch == "\x05": bold = True; continue
        if ch == "\x06": bold = False; continue
        buf += ch
        if not ital and not bold:
            pass
    # simple sequential parser instead
    out, i2, cur, b, it = [], 0, "", False, False
    def flush():
        nonlocal cur
        if cur.strip():
            out.append((cur, b, it))
        cur = ""
    while i2 < len(s):
        c = s[i2]
        if c == "\x03": flush(); it = True
        elif c == "\x04": flush(); it = False
        elif c == "\x05": flush(); b = True
        elif c == "\x06": flush(); b = False
        else: cur += c
        i2 += 1
    flush()
    return out or [(" ", False, False)]

FONT = "Times New Roman"

def add_runs(par, s, size=10, color=None):
    for txt, bold, ital in latex_to_runs(s):
        r = par.add_run(txt)
        r.font.name = FONT; r.font.size = Pt(size)
        r.bold = bold; r.italic = ital
    return par

def set_cols(section, n, space_twips=360):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sectPr.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(space_twips))

def tight(par, before=0, after=4, line=1.0):
    pf = par.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = line
    return par

# ---------------- document ----------------
doc = Document()
st = doc.styles["Normal"]
st.font.name = FONT; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(1.0)
sec.left_margin = sec.right_margin = Inches(0.617)
set_cols(sec, 1)

title = re.search(r"\\title\{(.*?)\}\n", t, flags=re.S).group(1).strip()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(p, 0, 10)
r = p.add_run(re.sub(r"\s+", " ", title)); r.font.name = FONT; r.font.size = Pt(22)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(p, 0, 12)
add_runs(p, "J. Devender\\hspace M. Vinoth".replace("\\hspace", "\u2003\u2003\u2003"), size=11)

m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, flags=re.S)
ab = doc.add_paragraph(); ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; tight(ab, 0, 6)
r = ab.add_run("Abstract\u2014"); r.bold = True; r.italic = True; r.font.name = FONT; r.font.size = Pt(9)
add_runs(ab, m.group(1).strip(), size=9)

m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", t, flags=re.S)
kw = doc.add_paragraph(); kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; tight(kw, 0, 10)
r = kw.add_run("Index Terms\u2014"); r.bold = True; r.italic = True; r.font.name = FONT; r.font.size = Pt(9)
add_runs(kw, m.group(1).strip(), size=9)

# --- two-column body section ---
sec2 = doc.add_section(WD_SECTION_START.CONTINUOUS)
sec2.page_width, sec2.page_height = Inches(8.5), Inches(11)
sec2.top_margin = Inches(0.75); sec2.bottom_margin = Inches(1.0)
sec2.left_margin = sec2.right_margin = Inches(0.617)
set_cols(sec2, 2, 306)

body = t[t.index("\\section{Introduction}"): t.index("\\begin{thebibliography}")]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
sec_idx = [0]
fig_idx = [0]

tokens = re.split(r"(\\begin\{table\*?\}.*?\\end\{table\*?\}|\\begin\{figure\}.*?\\end\{figure\})", body, flags=re.S)

for chunk in tokens:
    if not chunk.strip():
        continue
    if chunk.startswith("\\begin{table"):
        cap = re.search(r"\\caption\{(.*?)\}\n", chunk, flags=re.S)
        cap = cap.group(1).strip() if cap else ""
        cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(cp, 6, 2)
        add_runs(cp, "TABLE " + str(len(doc.tables) + 1) + ". " + cap.upper(), size=8)
        tab_m = re.search(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", chunk, flags=re.S)
        if tab_m:
            raw = tab_m.group(1)
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw
            raw = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", raw)
            rows = [r for r in raw.split("\\\\") if r.strip()]
            cells = [[c.strip() for c in row.split("&")] for row in rows]
            cells = [c for c in cells if len(c) > 1]
            if cells:
                tb = doc.add_table(rows=len(cells), cols=len(cells[0]))
                tb.alignment = WD_TABLE_ALIGNMENT.CENTER
                tb.style = "Table Grid"
                for ri, row in enumerate(cells):
                    for ci, val in enumerate(row[:len(cells[0])]):
                        cellp = tb.cell(ri, ci).paragraphs[0]
                        tight(cellp, 0, 0)
                        if ri == 0:
                            cellp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        add_runs(cellp, val, size=8)
        sp = doc.add_paragraph(); tight(sp, 0, 8)
        continue
    if chunk.startswith("\\begin{figure"):
        img = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", chunk)
        cap = re.search(r"\\caption\{(.*?)\}\n", chunk, flags=re.S)
        cap = cap.group(1).strip() if cap else ""
        if img:
            rel = img.group(1).replace("../../outputs/figures/", "")
            png = FIGROOT / (pathlib.Path(rel).stem + ".png")
            if png.exists():
                ip = doc.add_paragraph(); ip.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(ip, 4, 2)
                ip.add_run().add_picture(str(png), width=Inches(3.3))
        cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; tight(cp, 0, 8)
        fig_idx[0] += 1
        add_runs(cp, f"Fig. {fig_idx[0]}. " + cap, size=8)
        continue

    # headings and paragraphs
    for block in re.split(r"(\\section\{[^}]*\}|\\subsection\{[^}]*\}|\\subsubsection\{[^}]*\})", chunk):
        block = block.strip()
        if not block:
            continue
        h = re.match(r"\\(section|subsection|subsubsection)\{(.*)\}$", block, flags=re.S)
        if h:
            kind, text_h = h.group(1), re.sub(r"\s+", " ", h.group(2))
            if kind == "section":
                sec_idx[0] += 1
                hp = doc.add_paragraph(); hp.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(hp, 10, 4)
                r = hp.add_run(f"{ROMAN[min(sec_idx[0]-1, 7)]}. {text_h.upper()}")
                r.font.name = FONT; r.font.size = Pt(10); r.bold = True
                r.font.small_caps = True
            elif kind == "subsection":
                hp = doc.add_paragraph(); tight(hp, 8, 3)
                r = hp.add_run(text_h); r.font.name = FONT; r.font.size = Pt(10); r.italic = True
            else:
                hp = doc.add_paragraph(); tight(hp, 6, 2)
                r = hp.add_run(text_h + ":"); r.font.name = FONT; r.font.size = Pt(10); r.italic = True
            continue
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.first_line_indent = Inches(0.18)
        tight(para, 0, 4)
        add_runs(para, block, size=10)

# --- references ---
hp = doc.add_paragraph(); hp.alignment = WD_ALIGN_PARAGRAPH.CENTER; tight(hp, 10, 4)
r = hp.add_run("REFERENCES"); r.font.name = FONT; r.font.size = Pt(9); r.bold = True; r.font.small_caps = True
refs = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", t, flags=re.S)
for key, text_r in refs:
    rp = doc.add_paragraph(); tight(rp, 0, 2)
    rp.paragraph_format.left_indent = Inches(0.22)
    rp.paragraph_format.first_line_indent = Inches(-0.22)
    add_runs(rp, "[" + str(num[key]) + "] " + text_r.strip().replace("\n", " "), size=8)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print("wrote", OUT, OUT.stat().st_size, "bytes; tables:", len(doc.tables))
