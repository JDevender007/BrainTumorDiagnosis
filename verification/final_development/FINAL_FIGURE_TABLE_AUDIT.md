# Final Figure & Table Audit

Figures (all regenerated this phase from consolidated `visualization/figures.py` + `visualization/research/`; manifest in `visualization/FIGURE_MANIFEST.md`):
- Fig1 architecture (schematic of implemented model) ✓, Fig2 workflow ✓, Fig3 confusion+ROC+PR (reliability s42 predictions.npz) ✓, Fig6 seg qualitative (worst/median/best Dice picks by recorded Dice) ✓, Fig7 calibration+risk-coverage ✓, Fig8 Dice box (per_sample_dice from metrics.json) ✓, Fig9 robustness (selective sweep JSON) ✓, Fig10 ablation bars (metrics.json means) ✓, Fig11 Grad-CAM (checkpoint + BRISC test; stats n=59 first-slices + random-120 JSON) ✓, Fig12 failures (lowest-confidence errors from predictions.npz + source images) ✓, GA graphical abstract ✓, Research figs (architecture/MRRS/AUROC×4/risk-coverage×2) ✓.
- Captions state split/sample sizes; error bars = SD across seeds where shown; units on axes; PDF+PNG both produced (300 dpi PNG, vector PDF).

Tables:
- outputs/tables/table_main_results.md — all 9 arms, means±SD, n seeds stated ✓ values = metrics.json aggregates (recomputed exact).
- table_selective.md — MRRS/MC AUROC/ensemble/temp per group from selective JSONs ✓.
- table_brats.md — subset24 WT/TC/ET full+ablations from brats_eval_test.json ✓ (n=4 labelled).
- table_selective_research.md — val-corrupted/dedup AURC per arm from selective_results.json ✓.
- table_dedup_all_arms.md — full vs dedup acc/Dice per multitask run ✓.
- All tables referenced from manuscript sections; no invented values (generation scripts read JSON outputs only).

Known cosmetic gaps: Fig4/Fig5 are panels inside Fig3 (combined figure) rather than standalone files — manuscript captions map accordingly; fig11 panel titles use per-example mass (fixed this phase).
