import pathlib, re

t = pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v5.md").read_text(encoding="utf-8")
# reference list entries: lines starting with [n]
refs = re.findall(r"^\[(\d+)\]\s", t, flags=re.M)
ref_set = set(int(x) for x in refs)
# in-text citations: [n] or [n], [m] patterns (exclude reference-list lines themselves)
body_lines = [ln for ln in t.splitlines() if not re.match(r"^\[\d+\]\s", ln)]
body = "\n".join(body_lines)
cited = set()
for m in re.finditer(r"\[(\d+)(?:\s*,\s*\[?\d+\])*\]", body):
    for n in re.findall(r"\d+", m.group(0)):
        cited.add(int(n))
print("refs listed:", sorted(ref_set))
print("cited:", sorted(cited))
print("cited-not-listed:", sorted(cited - ref_set))
print("listed-not-cited:", sorted(ref_set - cited))
# abstract word count
abs_m = re.search(r"## Abstract\n(.+?)\n\n", t, flags=re.S)
if abs_m:
    words = len(re.findall(r"\S+", abs_m.group(1)))
    print("abstract words:", words)
