import re
import docx

d = docx.Document("manuscript/latex_v10/v10_main_word_final.docx")
refs = []
in_refs = False
for p in d.paragraphs:
    t = p.text.strip()
    if t.upper() == "REFERENCES":
        in_refs = True
        continue
    if in_refs and t:
        refs.append(t)

print("reference paragraphs:", len(refs))
nums = []
for r in refs:
    m = re.match(r"\[(\d+)\]", r)
    nums.append(int(m.group(1)) if m else None)
print("numbers:", nums)
print("sequential 1..35:", nums == list(range(1, 36)))
missing = [n for n in range(1, 36) if n not in nums]
print("missing numbers:", missing)

# Spot-check content against the LaTeX source entries
tex = open("manuscript/latex_v10/main.tex", encoding="utf-8").read()
probes = {"1": "Ritz adjoint", "8": "Vajjhala", "20": "BRISC", "22": "BraTS 2024", "35": "Metrics reloaded"}
for n, probe in probes.items():
    entry = next((r for r in refs if r.startswith(f"[{n}]")), "")
    print(f"[{n}] contains {probe!r}:", probe.lower() in entry.lower())

# First and last entries
print("\nfirst:", refs[0][:130])
print("last :", refs[-1][:130])
