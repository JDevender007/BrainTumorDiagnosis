import pathlib, re, sys

path = sys.argv[1]
t = pathlib.Path(path).read_text(encoding="utf-8")
refs = set(int(x) for x in re.findall(r"^\[(\d+)\]\s", t, flags=re.M))
body = "\n".join(ln for ln in t.splitlines() if not re.match(r"^\[\d+\]\s", ln))
cited = set()
for m in re.finditer(r"\[(\d+)(?:\s*,\s*\[?\d+\])*\]", body):
    cited.update(int(n) for n in re.findall(r"\d+", m.group(0)))
print("cited-not-listed:", sorted(cited - refs))
print("listed-not-cited:", sorted(refs - cited))
abs_m = re.search(r"## Abstract\n(.+?)\n\n", t, flags=re.S)
print("abstract words:", len(re.findall(r"\S+", abs_m.group(1))) if abs_m else "n/a")
