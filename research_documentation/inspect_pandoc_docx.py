import docx

d = docx.Document("manuscript/latex_v10/v10_main.docx")
print("paragraphs:", len(d.paragraphs), "tables:", len(d.tables), "images:", len(d.inline_shapes))
for i, p in enumerate(d.paragraphs[:20]):
    print(i, repr(p.style.name), repr(p.text[:80]))
print("...")
# find headings
for i, p in enumerate(d.paragraphs):
    if p.style.name.lower().startswith("heading") or p.style.name in ("Title", "Author"):
        print(i, p.style.name, "|", p.text[:70])
