import docx, pathlib

d = docx.Document("manuscript/latex_v10/v10_main.docx")
paras = [p for p in d.paragraphs if p.text.strip()]
tables = d.tables
images = len(d.inline_shapes)
text = "\n".join(p.text for p in d.paragraphs)
print("paragraphs (non-empty):", len(paras))
print("tables:", len(tables))
print("embedded images:", images)
for probe in ["A Systematic Evaluation of Joint Brain Tumor",
              "Abstract", "Index Terms", "Introduction",
              "Experiments and Results", "Conclusion",
              "Maier-Hein"]:
    print(f"{probe!r}:", probe in text)
headings = [p.text for p in d.paragraphs if p.style.name.startswith("Heading")][:14]
print("headings sample:", headings)
