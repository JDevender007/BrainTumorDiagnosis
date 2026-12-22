"""Correct author 3 to 'M. Ravichandran' and add e-mail mkjkravi@gmail.com across
the 8 journal-formatted versions."""
import pathlib

base = pathlib.Path("manuscript/journals")
slugs = ["biomedical-signal-processing-and-control", "computers-in-biology-and-medicine",
         "computer-methods-and-programs-in-biomedicine", "scientific-reports",
         "bmc-medical-imaging", "diagnostics", "journal-of-imaging", "journal-of-digital-imaging"]

for slug in slugs:
    p = base / slug / "main.tex"
    t = p.read_text(encoding="utf-8")
    if "elsarticle" in t:
        old = "\\author[3]{Ravichandran M}"
        assert t.count(old) == 1, (slug, "els")
        t = t.replace(old, "\\author[3]{M. Ravichandran}\\ead{mkjkravi@gmail.com}")
    elif "sn-jnl" in t:
        old = "\\author[3]{\\fnm{M.} \\sur{Ravichandran}}"
        assert t.count(old) == 1, (slug, "sn")
        t = t.replace(old, old + "\\email{mkjkravi@gmail.com}")
    elif "mdpi" in t:
        old = "Ravichandran M \\authormark{3}"
        assert t.count(old) == 1, (slug, "mdpi-name")
        t = t.replace(old, "M. Ravichandran \\authormark{3}")
        old2 = "Department of Computer Science and Engineering, IFET College of Engineering, India}"
        assert t.count(old2) == 1, (slug, "mdpi-aff")
        t = t.replace(old2, "Department of Computer Science and Engineering, IFET College of Engineering, India; mkjkravi@gmail.com}")
    p.write_text(t, encoding="utf-8")
    print("updated", slug)
