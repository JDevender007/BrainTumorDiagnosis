# Supplementary Material (draft)

- S1. BRISC cluster-split statistics (3,311 clusters; largest 103) and
  per-split class counts — from data/splits/brisc_cluster_split.json.
- S2. Full per-corruption accuracy tables (10 corruptions × 3 severities × arms).
- S3. Per-sample predictions (probs/labels/fg) for official-test evaluations.
- S4. Gate-signal distributions (entropy, fg-mass, disagreement, quality)
  and gate values by correctness: correct vs incorrect, clean vs corrupted.
- S5. BraTS per-case WT/TC/ET Dice + HD95 tables (full + modality-ablated).
- S6. Efficiency measurements (params, latency batch-1 warmed, peak GPU memory, checkpoint size).
- S7. Training histories for all runs (epoch-level losses/val-F1).
- S8. Grad-CAM faithfulness details (mass-in-mask per class, uniform baseline).
- S9. Statistical test details (bootstrap settings, McNemar discordant counts, Holm-adjusted p).
- S10. Environment: AMD MI300X droplet spec + local CUDA env, package versions.

All items generated from measured outputs; none are illustrative-only.
