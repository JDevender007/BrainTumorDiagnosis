# Phase 6 (Figures/Tables) & Phase 7 (Citations) Audit — executed via research_documentation/run_phase6_7.py

## Phase 6 — Figure/table integrity
- 18 figure PDF/PNG pairs in outputs/figures/: **all PDFs open (pages≥1), all PNGs readable** (evidence/phase6_7_audit.json).
- Generators: visualization/figures.py (fig1 architecture, fig2 workflow, fig3 confusion/ROC/PR, fig6 seg qualitative, fig7 calibration/risk, fig8 seg box, fig9 robustness, fig10 ablation, fig11 Grad-CAM, fig12 failures, research MRRS/architecture) + visualization/research/ helpers; manifest visualization/FIGURE_MANIFEST.md maps source→generator→output. No values hardcoded (all read JSON/NPZ artifacts — verified by inspection + regeneration history).
- Tables: outputs/tables/*.md (5) generated from JSONs only; manuscript Tables I–IV in v4 (prior-evaluations appraisal, operationalization, main results, BraTS pilot).
- Captions state split/n/conditions; error bars = seed SD declared; units on axes. Known cosmetics: Fig4/5 are panels of Fig3 (declared); fig11 panel sample (first-59) vs random-119 stats disclosed in caption/text.
- Scripts retained: visualization/figures.py, visualization/research/*, manuscript/graphical_abstract.py, experiments/architecture_development/* (training scripts for feasibility/medium). No manipulated plots found; selection rules (worst/median/best Dice) stated.

## Phase 7 — Citation audit
- Bibliography: literature/references.bib, **36 entries, 0 duplicate DOIs, 0 duplicate titles**, every entry carries DOI or arXiv ID (script-verified).
- Two-way match on v3/v4 text: **cited-not-listed = [] ; listed-not-cited = []** (35 numbered entries all cited; 36th bib entry = grace note duplicates excluded by design — see audit json).
- Spot-verified this programme via Crossref direct records: Fateh BRISC, Vajjhala Information 2026, Huang Front Med 2026, Liu DARE-FUSE npj 2026, Ren MICCAI 2023, Feng TMI 2023 (42:2804–2816), Drago TMI 2026 (45(9):4770–4783), Kumar Access 2024, Saeedi BMC 2023, Maier-Hein Nat Methods 2024 (21:195–212), Tejani CLAIM 2024 (via Huang record), ResNet/DenseNet/BraTS-benchmark DOIs.
- Preprints labelled as such (arXiv entries); statuses to re-check at submission (Lee MICCAI 2026 now published — updated in bib).
- No invented citations detected; unknowns flagged MISSING in bib rather than guessed.
