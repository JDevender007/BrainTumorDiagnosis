"""Local AI-pattern + plagiarism-overlap analysis for manuscript v8 (latex_v8/main.tex).
Comparators: prior versions (v5/v6 md), own project docs (reports/, verification/, research_documentation excl. manuscript).
No external Turnitin corpus is available locally; limitations are stated in the generated report.
Outputs: research_documentation/evidence/v10_integrity_analysis.json + AI_DETECTION_PLAGIARISM_REPORT_v8.md
"""
import json, pathlib, re, statistics
from collections import Counter

def strip_tex(t):
    t = re.sub(r"\\(section|subsection|subsubsection)\*?\{([^}]*)\}", r"\2. ", t)
    t = re.sub(r"\\(textbf|textit|emph|mathrm|text)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\cite\{[^}]*\}", " ", t)
    t = re.sub(r"\\(begin|end)\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", t)
    t = t.replace("{", " ").replace("}", " ").replace("\\", " ")
    return t

def words_of(text):
    return re.findall(r"[a-z0-9']+", text.lower())

def ngrams(ws, n):
    return set(tuple(ws[i:i+n]) for i in range(len(ws)-n+1))

tex = pathlib.Path("manuscript/latex_v10/main.tex").read_text(encoding="utf-8")
clean = strip_tex(tex)
ws = words_of(clean)
sentences = [s for s in re.split(r"[.!?]+", clean) if len(words_of(s)) >= 4]
sent_lens = [len(words_of(s)) for s in sentences]

stats = {
    "word_count": len(ws),
    "sentences": len(sent_lens),
    "sent_len_mean": round(statistics.mean(sent_lens), 1),
    "sent_len_sd": round(statistics.pstdev(sent_lens), 1),
    "sent_len_cv": round(statistics.pstdev(sent_lens)/statistics.mean(sent_lens), 3),
    "pct_sent_10_20_words": round(100*sum(1 for x in sent_lens if 10 <= x <= 20)/len(sent_lens), 1),
    "lexical_diversity_ttr": round(len(set(ws))/len(ws), 3),
}
transitions = ["furthermore", "moreover", "additionally", "notably", "consequently", "therefore", "however", "in contrast", "for example", "in particular", "specifically"]
stats["transition_per_1000w"] = {w: round(1000*len(re.findall(r"\b"+re.escape(w)+r"\b", clean.lower()))/len(ws), 2) for w in transitions}
openers = Counter(" ".join(words_of(s)[:2]) for s in sentences)
stats["top_sentence_openers"] = openers.most_common(8)
trigrams = Counter(tuple(ws[i:i+3]) for i in range(len(ws)-2))
stats["top_trigrams"] = [(" ".join(k), v) for k, v in trigrams.most_common(10) if v >= 5]

# --- Citation audit on tex ---
cite_keys = set()
for m in re.finditer(r"\\cite\{([^}]*)\}", tex):
    cite_keys.update(k.strip() for k in m.group(1).split(","))
bib_keys = set(re.findall(r"\\bibitem\{([^}]*)\}", tex))
stats["cite_keys"] = sorted(cite_keys)
stats["bib_keys"] = sorted(bib_keys)
stats["cited_not_listed"] = sorted(cite_keys - bib_keys)
stats["listed_not_cited"] = sorted(bib_keys - cite_keys)

# --- Overlap: 8-gram containment vs comparator corpora ---
N = 8
target_ngrams = ngrams(ws, N)

def corpus_text(paths):
    parts = []
    for p in paths:
        try:
            parts.append(strip_tex(p.read_text(encoding="utf-8", errors="ignore")) if p.suffix == ".tex" else p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    return " ".join(parts)

comparators = {}
prior = [pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v5.md"),
         pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v6.md")]
comparators["prior_versions_v5_v6_self"] = corpus_text(prior)
comparators["prior_version_v9_self"] = corpus_text([pathlib.Path("manuscript/latex_v9/main.tex")])
own_docs = list(pathlib.Path("reports").glob("*.md")) + list(pathlib.Path("verification").rglob("*.md")) + \
           [p for p in pathlib.Path("research_documentation").rglob("*.md") if "manuscript" not in str(p)]
comparators["own_project_docs"] = corpus_text(own_docs)
comparators["references_bib_titles"] = pathlib.Path("literature/references.bib").read_text(encoding="utf-8", errors="ignore")

overlap_results = {}
for name, ctext in comparators.items():
    cng = ngrams(words_of(ctext), N)
    inter = target_ngrams & cng
    examples = [" ".join(g) for g in list(inter)[:8]]
    overlap_results[name] = {
        "target_8grams": len(target_ngrams),
        "overlap_8grams": len(inter),
        "overlap_pct_of_target": round(100*len(inter)/max(1, len(target_ngrams)), 2),
        "example_overlaps": examples,
    }

out = {"stats": stats, "overlap": overlap_results}
dest = pathlib.Path("research_documentation/evidence/v10_integrity_analysis.json")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=2))
print(json.dumps(stats, indent=1)[:1500])
for k, v in overlap_results.items():
    print(k, v["overlap_pct_of_target"], "%  example:", v["example_overlaps"][:2])
print("wrote", dest)
