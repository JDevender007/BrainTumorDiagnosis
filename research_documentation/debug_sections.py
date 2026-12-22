import docx
from docx.oxml.ns import qn

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
body = d.element.body
# list all sectPr occurrences in order with their type and cols
sects = body.findall(".//" + qn("w:sectPr"))
print("sectPr count:", len(sects))
for s in sects:
    t = s.find(qn("w:type"))
    c = s.find(qn("w:cols"))
    print("  type:", t.get(qn("w:val")) if t is not None else None,
          "cols:", c.get(qn("w:num")) if c is not None else None)

# paragraphs around Introduction
for p in d.paragraphs:
    if p.style.name == "Heading 1" and "INTRODUCTION" in p.text.upper():
        prev = p._p.getprevious()
        print("prev element tag:", prev.tag.split('}')[-1])
        pPr = prev.find(qn("w:pPr"))
        print("prev has sectPr:", pPr is not None and pPr.find(qn("w:sectPr")) is not None)
        hpPr = p._p.find(qn("w:pPr"))
        print("intro pPr:", hpPr.xml[:400] if hpPr is not None else None)
        break
print("Heading 1 style page_break_before:", d.styles["Heading 1"].paragraph_format.page_break_before)
