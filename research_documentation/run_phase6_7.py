"""Phase 6 figure integrity + Phase 7 citation audit (read-only)."""
import json, pathlib, re
import pypdf
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "research_documentation/evidence"
res = {}

# Figures: every PDF in outputs/figures opens + pages; every PNG readable + size
figs = {}
for pdf in sorted((ROOT / "outputs/figures").glob("*.pdf")):
    try:
        r = pypdf.PdfReader(str(pdf))
        figs[pdf.name] = {"pdf_pages": len(r.pages), "pdf_ok": True}
    except Exception as e:
        figs[pdf.name] = {"pdf_ok": False, "error": str(e)[:120]}
    png = pdf.with_suffix(".png")
    if png.exists():
        try:
            with Image.open(png) as im:
                figs[pdf.name]["png_size"] = im.size
        except Exception as e:
            figs[pdf.name]["png_ok"] = False
res["figures"] = figs
res["figures_all_ok"] = all(v.get("pdf_ok") for v in figs.values())

# Citations: two-way match on v3 (base for v4), DOI presence + duplicate detection in bib
bib = (ROOT / "literature/references.bib").read_text(encoding="utf-8")
entries = re.findall(r"@(?:article|inproceedings|misc)\{([^,]+),(.*?)(?=\n@(?:article|inproceedings|misc)\{|\Z)", bib, re.S)
dois, titles = {}, {}
for key, body in entries:
    def f(name):
        m = re.search(name + r"\s*=\s*\{([^}]*)\}", body, re.S)
        return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    doi = f("doi").lower()
    if doi:
        dois.setdefault(doi, []).append(key.strip())
    t = re.sub(r"[^a-z0-9 ]", "", f("title").lower()).strip()
    if t:
        titles.setdefault(t, []).append(key.strip())
res["bib_entries"] = len(entries)
res["duplicate_dois"] = {k: v for k, v in dois.items() if len(v) > 1}
res["duplicate_titles"] = {k[:60]: v for k, v in titles.items() if len(v) > 1}
res["entries_without_doi"] = [k.strip() for k, b in entries
                              if not re.search(r"doi\s*=", b) and not re.search(r"eprint\s*=", b)]

for ver in ("BrainTumorDiagnosis_TMI_v3.md",):
    t = (ROOT / f"manuscript/tmi_refbased/{ver}").read_text(encoding="utf-8")
    head, refs = t.split("## References", 1)
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", head)})
    listed = sorted({int(x) for x in re.findall(r"^\[(\d+)\]", refs, re.M)})
    res[ver] = {"cited": cited, "listed": listed,
                "cited_not_listed": sorted(set(cited) - set(listed)),
                "listed_not_cited": sorted(set(listed) - set(cited))}

(OUT / "phase6_7_audit.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("figures ok:", res["figures_all_ok"], "n figs:", len(figs))
print("bib entries:", res["bib_entries"], "dup DOIs:", res["duplicate_dois"], "dup titles:", res["duplicate_titles"])
print("no-DOI/no-arXiv entries:", res["entries_without_doi"])
print("v3 orphans:", res["BrainTumorDiagnosis_TMI_v3.md"]["cited_not_listed"], res["BrainTumorDiagnosis_TMI_v3.md"]["listed_not_cited"])
