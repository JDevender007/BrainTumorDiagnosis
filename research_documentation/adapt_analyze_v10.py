import pathlib

p = pathlib.Path("research_documentation/analyze_v10_integrity.py")
t = p.read_text(encoding="utf-8")
t = t.replace("manuscript/latex_v8/main.tex", "manuscript/latex_v10/main.tex")
t = t.replace("v8_integrity_analysis.json", "v10_integrity_analysis.json")
old = 'comparators["prior_versions_v5_v6_self"] = corpus_text(prior)'
new = old + '\ncomparators["prior_version_v9_self"] = corpus_text([pathlib.Path("manuscript/latex_v9/main.tex")])'
assert t.count(old) == 1
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("adapted OK")
