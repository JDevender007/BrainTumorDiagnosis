import pathlib, re

p = pathlib.Path("manuscript/latex_v10/main.tex")
t = p.read_text(encoding="utf-8")
m = re.search(r"\\appendix.*?\\begin\{thebibliography\}", t, flags=re.S)
assert m, "appendix..bibliography segment not found"
removed_chars = m.end() - m.start()
t = t[:m.start()] + "\\begin{thebibliography}" + t[m.end():]
p.write_text(t, encoding="utf-8")
print(f"removed {removed_chars} chars (appendix+acknowledgment+declarations)")
for probe in ["Additional Methodological Notes", "Acknowledgment", "Declarations", "AUTHOR CONFIRM"]:
    print(probe, "still present:", probe in t)
