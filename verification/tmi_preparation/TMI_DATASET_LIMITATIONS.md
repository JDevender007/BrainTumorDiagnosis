# TMI Dataset & Evaluation Limitations

| Limitation | Magnitude | Addressable locally? | Needs |
|---|---|---|---|
| BRISC official-test contamination | 402/1,000 near-duplicate (pHash≤6), 61 exact; dedup n=598; inflation ≤~1.1 acc pts after cluster training | Already mitigated by reporting both; cannot "fix" official test | None — disclose (done in TMI draft §IV/VII) |
| No BRISC patient identifiers | Image-level only; no patient independence/inference | No — identifiers do not exist | Dataset-level; never claim patient-level |
| BraTS subset scale | 24 cases (16/4/4); test n=4; full 200-case not run (44.6GB local) | Partially: local full run possible but 3D training on 4GB GPU impractical/slow | Owner approval + suitable GPU (cloud spend decision) |
| BraTS access/licence unresolved | Local copy inherited; DUA terms not in repo | No — owner records only | Owner paperwork (route/date/terms) before any BraTS submission claim |
| No external validation | No external-site/scanner dataset executed | No locally compliant set present | New licensed dataset download approval (or partner data) |
| Single-sequence 2D / synthetic corruption | T1 only; synthetic ≠ site shift | Synthetic only | External data for any generalization claim |
| MC raw passes (historical) | Aggregates verified; raw passes absent | Procedure added + demo; originals unrecoverable | Future runs only |
| Historical logs 8/19 droplet-only | best.pt+metrics local | Regenerable | None critical |

Editorial risk for TMI: reviewers will weigh (a) contaminated headline benchmark even with dedup mitigation, (b) n=4 BraTS test, (c) unresolved BraTS DUA, (d) no external validation — each independently weakens a TMI methodological claim.
