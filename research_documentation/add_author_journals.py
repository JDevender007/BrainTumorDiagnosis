"""Add third author Ravichandran M (Assistant Professor, CSE, IFET) to the 8
journal-formatted main.tex files (Elsevier / Springer Nature / MDPI)."""
import pathlib

base = pathlib.Path("manuscript/journals")
NAME = "Ravichandran M"
AFF = "Department of Computer Science and Engineering, IFET College of Engineering, India"

slugs = ["biomedical-signal-processing-and-control", "computers-in-biology-and-medicine",
         "computer-methods-and-programs-in-biomedicine", "scientific-reports",
         "bmc-medical-imaging", "diagnostics", "journal-of-imaging", "journal-of-digital-imaging"]

for slug in slugs:
    p = base / slug / "main.tex"
    t = p.read_text(encoding="utf-8")
    if "Ravichandran" in t:
        print("already patched", slug); continue
    if r"\documentclass" in t and "elsarticle" in t:
        old = "\\affiliation[2]{organization={Department of Chemistry, IFET College of Engineering}, country={India}}"
        assert t.count(old) == 1, slug
        t = t.replace(old, old + "\n\\author[3]{" + NAME + "}\n\\affiliation[3]{organization={" + AFF + "}, country={India}}")
    elif "sn-jnl" in t:
        old = "\\affil[2]{\\orgdiv{Department of Chemistry}, \\orgname{IFET College of Engineering}, \\orgaddress{India}}"
        assert t.count(old) == 1, slug
        t = t.replace(old, old + "\n\\author[3]{\\fnm{M.} \\sur{Ravichandran}}\n\\affil[3]{\\orgdiv{Department of Computer Science and Engineering}, \\orgname{IFET College of Engineering}, \\orgaddress{India}}")
    elif "mdpi" in t:
        old = "\\Author{J. Devender \\authormark{1,*}, and M. Vinoth \\authormark{2}}"
        assert t.count(old) == 1, slug
        t = t.replace(old, "\\Author{J. Devender \\authormark{1,*}, M. Vinoth \\authormark{2}, and Ravichandran M \\authormark{3}}")
        old2 = "\\affiliation{2}{Department of Chemistry, IFET College of Engineering, India; vinothifet1984@gmail.com}}"
        assert t.count(old2) == 1, slug
        t = t.replace(old2, "\\affiliation{2}{Department of Chemistry, IFET College of Engineering, India; vinothifet1984@gmail.com} \\affiliation{3}{" + AFF + "}}")
    p.write_text(t, encoding="utf-8")
    print("patched", slug)
