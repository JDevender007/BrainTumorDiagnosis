import docx

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
for i in range(208, 222):
    p = d.paragraphs[i]
    numpr = p._p.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr')
    print(i, repr(p.style.name), "numPr" if numpr is not None else "", repr(p.text[:150]))
print("...")
print(len(d.paragraphs))
for i in range(len(d.paragraphs) - 8, len(d.paragraphs)):
    p = d.paragraphs[i]
    print(i, repr(p.style.name), repr(p.text[:150]))
