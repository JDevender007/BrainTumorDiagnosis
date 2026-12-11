# TMI Novelty→Evidence Matrix

TMI Regular-Paper bar (official): Novelty + Quality + Appropriateness + Impact ("more than an incremental advancement"); established-methods/lack-significant-methodological-innovation papers are out of scope.

| Candidate contribution | Type | Experimental support | TMI assessment |
|---|---|---|---|
| Reliability-gated fusion (gate from seg-entropy/mass/disagreement/quality) | Methodological (proposed) | **Falsified**: acc ties concat (ns), MRRS worst of multitask (.743 vs .761/.793), gate near-constant .53±.007 | NOT a novelty claimable for TMI |
| Tumor-presence consistency loss | Methodological | Neutral clean (p=1.0), worse corrupted (MRRS .713) | Not supportive |
| Cross-task disagreement selective signal | Methodological | Falsified: AURC worse all arms; dedup CI incl. 0 | Negative knowledge only |
| Consumed predicted-mask multitask vs cls-only | Empirical | Supported: p=0.0013 paired | Incremental (known multitask benefit; standard backbones/decoders) |
| Near-duplicate-cluster split + 40.2% overlap quantification + dedup reporting | **Evaluation/benchmark** | Strong, recomputed ×2, all arms | Most original element; still evaluation, not new imaging method |
| Corruption-conditional selective/calibration study (ECE collapse .010→.632) | Evaluation | Strong (30-cell grid exact) | Evaluation contribution |
| BraTS modality-dropout trade-off | Empirical (subset) | Pilot n=4 test | Underpowered for TMI |
| Ensembles+temperature+entropy abstention | Standard UQ stack | Supported clean; fails corrupted | Established methods, no innovation |

Verdict: The work's genuine novelty is **evaluative** (leakage quantification + pre-registered falsifications). It does not presently meet TMI's "novel approach / significant methodological innovation" criterion, and the surviving positive results use established components. Presenting standard architectures as novel methodology would misrepresent the evidence and violate instruction. Nearest TMI-compatible framing would require a genuinely new method (e.g., corruption-outcome-trained reliability estimator that demonstrably beats concat under pre-registered criteria) plus full-scale BraTS/external evidence — not present.
