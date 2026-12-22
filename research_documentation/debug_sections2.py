import docx
from docx.oxml.ns import qn

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
for p in d.paragraphs:
    if p.style.name == "Heading 1" and "INTRODUCTION" in p.text.upper():
        prev = p._p.getprevious()
        xml = prev.xml
        print("EMPTY SECT PARA (has pageBreakBefore?):", "pageBreakBefore" in xml, "| w:br page?", 'w:type="page"' in xml)
        print(xml[:1500])
        print("---- INTRO pPr ----")
        hpPr = p._p.find(qn("w:pPr"))
        print("pageBreakBefore in intro:", hpPr is not None and hpPr.find(qn("w:pageBreakBefore")) is not None)
        break
