import docx

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
for i, p in enumerate(d.paragraphs):
    if any(k in p.text for k in ("Maier-Hein", "Vajjhala", "Ritz adjoint")):
        print(i, repr(p.style.name), repr(p.text[:110]))
# find a heading-like 'ref' paragraph
for i, p in enumerate(d.paragraphs):
    if "ref" in p.text.lower()[:20]:
        print("HEAD?", i, repr(p.style.name), repr(p.text[:80]))
