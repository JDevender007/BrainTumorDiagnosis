# Section 22 — Required Research Deliverables (30-item inventory)

Status: PARTIAL (inventory complete; deliverables themselves carry documented limits).

| # | Deliverable | Actual | Status |
|---|---|---|---|
|1|Project audit|verification/ 14 reports + final_development/ + master_completion/|COMPLETE|
|2|Literature database|literature/ matrix 26 + bib 28 verified|COMPLETE (not systematic)|
|3|Novelty matrix|novelty_development/ + literature_matrix|COMPLETE|
|4|Research gap|docs/RESEARCH_DESIGN + manuscript §3|COMPLETE|
|5|Final research questions|section_05 this phase (9 RQs)|COMPLETE|
|6|Mathematical formulation|manuscript §5 + docs (gate/losses eqs)|COMPLETE|
|7|Model architecture|models/ code+probes|COMPLETE|
|8|Dataset documentation|section_06 + DATASET_* audits|PARTIAL (BraTS licence)|
|9|Leakage audit|BRISC_LEAKAGE_DISCLOSURE (402/1000)|COMPLETE|
|10|Training pipelines|training/ + configs|COMPLETE|
|11|Classification baselines|5 trained + ViT implemented-untrained|PARTIAL|
|12|Segmentation baselines|2D UNet-dec + 3D UNet trained; nnU-Net/UNETR absent|PARTIAL|
|13|Proposed model|ReliabilityGatedMultiTaskNet (falsified superiority)|COMPLETE-as-tested|
|14|Missing-modality experiments|BraTS ablations+MDP (subset)|PARTIAL (n=4)|
|15|Domain-generalization experiments|none (no external data)|BLOCKED-item|
|16|Robustness experiments|30-cell sweep|COMPLETE|
|17|Calibration experiments|ECE/temp + corruption collapse|COMPLETE|
|18|Selective prediction|full study incl. H-D falsified|COMPLETE|
|19|Ablations|fusion/cons/MDP/ensemble/temp|COMPLETE|
|20|Statistical analysis|bootstrap/McNemar/Holm/DeLong|COMPLETE|
|21|Explainability|GC/GC++/IG/occlusion impl; GC/GC++ faithfulness|PARTIAL|
|22|Failure analysis|fig12 + per-class/per-sample tails|COMPLETE|
|23|AMD performance report|section_12 (historical)|PARTIAL|
|24|Checkpoints|22 best.pt verified local|COMPLETE|
|25|Experiment logs|histories 11/19 + metrics 19/19|PARTIAL|
|26|Figures|consolidated generators PDF+PNG|COMPLETE|
|27|Manuscript|final/ md+docx+pdf|PARTIAL (template)|
|28|Supplementary material|supplementary.md + cover letter + GA|PARTIAL (author blk)|
|29|Reproduction instructions|reproducibility/ + clean-env PASS|COMPLETE|
|30|Publication-readiness audit|INDEPENDENT_REVIEW + checklists|COMPLETE|

Counts: COMPLETE 21 · PARTIAL 8 · BLOCKED-item 1 (within #15; section-level status PARTIAL).
