# Future Experiment Proposal (NOT executed — owner approval required for downloads/spend)

Prioritized per brief §10. No dataset downloaded, nothing uploaded, $0 spent in preparing this proposal.

## E1 (P-high) BraTS licence resolution — prerequisite, no compute
Owner documents access route/date/DUA. Cost: $0, time only. Value: unblocks E2 + honest data-availability.

## E2 Full BraTS 200-case evaluation (STD + MDP, saved masks)
- RQ: Does modality-dropout trade-off hold at full scale? Hypothesis: clean mean Dice within 0.03 of STD; zero-modality Dice ≥ STD +0.10.
- Data: existing local 200-case copy (no download). Baselines: current checkpoints evaluated full-test (frozen) + retrain both arms protocol-identical.
- Metrics: WT/TC/ET Dice/HD95/ASSD per case (n=39 patients split 27/6/6 as manifested); paired case-level bootstrap.
- Compute: droplet-class GPU hours (owner-approved spend) or multi-day local RTX 3050 (4GB — patch/batch constrained, needs feasibility smoke first). Storage: masks ~29MB×200×2 ≈ 12GB local.
- Value: converts pilot (n=4) into publishable segmentation evidence.

## E3 Independent external validation (frozen checkpoints)
- RQ: Do BRISC/BraTS checkpoints transfer off-benchmark? Data: licensed external MRI set (requires download approval + licence review; candidates to be licence-screened first — none assumed available).
- Protocol: frozen best.pt, no fitting; dedup vs external pool checked; report failure modes by site/scanner if metadata exist.
- Cost: download (size TBD by dataset) + eval-only GPU hours. Value: only route to any generalization language (currently absent).

## E4 Conformal selective prediction comparator
- RQ: Does split-conformal abstention (Angelopoulos & Bates) beat entropy AURC at matched coverage on cluster-grouped validation? Data: existing signals (no new training). Compute: CPU minutes. Value: strengthens selective-prediction section cheaply.

## E5 Explainability faithfulness extension
- Insertion/deletion curves for GC/GC++/IG/occlusion (implemented) on random-119 set. Compute: local GPU ~1h. Value: converts smoke implementations into evaluated methods.

Approval needed before any of E2/E3 spend/download/upload. E1/E4/E5 are local/$0 but still sequenced after owner go-ahead for new work streams.
