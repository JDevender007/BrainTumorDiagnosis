import docx

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
p = d.paragraphs[215]
print("paragraph 215 length:", len(p.text))
print("runs:", len(p.runs))
print("doi count:", p.text.count("doi:"))
print("bibitem-ish count ('et al'):", p.text.count("et al"))
print("contains last ref:", "Maier-Hein" in p.text)
print(p.text[:300].encode("ascii", "replace").decode())
print("...")
print(p.text[-300:].encode("ascii", "replace").decode())
