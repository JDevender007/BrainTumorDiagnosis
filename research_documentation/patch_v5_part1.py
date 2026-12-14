import pathlib

p = pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v5.md")
t = p.read_text(encoding="utf-8")

subs = [
    # Abstract BraTS sentence
    ("A patient-grouped BraTS 2024 pilot (24 cases) suggests modality-dropout training is the safer choice when sequences may be missing.",
     "On patient-grouped BraTS 2024 (200 cases; 136/32/32 split, four seeds per arm), modality-dropout training costs 0.027 mean Dice on complete inputs but improves missing-sequence Dice by up to 0.33, making it the safer choice when sequences may be absent."),
    # Related-work delta phrase
    ("and a volumetric missing-modality pilot.",
     "and a volumetric missing-modality study at full scale (200 cases)."),
    # Table I row
    ("| This study | Fine-tuned multitask, 19 runs | Cluster-grouped + de-duplicated | Dedup acc. up to 0.985; gate falsified | No patient IDs (BRISC); BraTS pilot n=4 |",
     "| This study | Fine-tuned multitask (19 BRISC + 8 BraTS runs) | Cluster-grouped + de-duplicated | Dedup acc. up to 0.985; gate falsified | No patient IDs (BRISC); no external validation |"),
    # Methods sample sizes
    ("(BRISC test n=1,000, de-duplicated n=598; BraTS pilot test n=4 cases) rather than by power calculation \u2014 a limitation we carry into the strength of every BraTS claim.",
     "(BRISC test n=1,000, de-duplicated n=598; BraTS test n=32 cases) rather than by power calculation."),
    # Datasets paragraph
    ("Our local copy holds 200 cases from 39 patients (by case prefix); budget constrained executed experiments to a patient-disjoint 24-case subset (16 train / 4 validation / 4 test), with the full 200-case protocol specified identically.",
     "Our local copy holds 200 cases from 39 patients (by case prefix), split patient-disjointly into 136 train / 32 validation / 32 test cases for the full protocol reported here; an earlier 24-case subset pilot (16/4/4) is retained in the project record for provenance."),
    # Reproducibility paragraph: BraTS masks clause
    ("and BraTS droplet-evaluation masks regenerated locally at patch 64 with differences labelled rather than substituted.",
     "and BraTS droplet-evaluation masks (patch 96) pulled back from the training droplet and recomputed locally with zero aggregate difference (Section IV-F)."),
    # Limitations BraTS sentence
    ("The BraTS pilot has four test cases; its modality conclusions are hypothesis-grade.",
     "BraTS evidence, although full-scale within this dataset (32 test cases, four seeds), remains single-dataset and single-split; its modality conclusions describe this protocol, not clinical robustness in general."),
    # Appendix Q3
    ("**Q3. Is a 4-case BraTS test set publishable evidence?** As pilot evidence with explicit scoping, yes; as validation, no \u2014 which is why every BraTS number is labelled pilot-scale, no significance is claimed, and the full 200-case grouped protocol is specified as future work rather than implied by the subset result.",
     "**Q3. Is the BraTS evidence convincing?** The full patient-grouped run (200 cases, 32 test, four seeds per arm) with mask-level recomputation is publishable regional evidence for the modality-dropout trade-off; it is not external or clinical validation, and we claim neither. The earlier 4-case pilot that motivated the run is retained in the project record only for provenance."),
]

for old, new in subs:
    assert t.count(old) == 1, f"count={t.count(old)} for: {old[:70]}"
    t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("patched", len(subs), "items OK")
