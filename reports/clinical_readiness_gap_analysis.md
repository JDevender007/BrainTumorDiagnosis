# Clinical Readiness Gap Analysis (Phase 7)

Readiness level: **1–2 of 5 — Research prototype / retrospectively evaluated research model.** No higher status is evidenced.

## Intended use (conservative, evidence-bounded)
Research-only software for retrospective benchmark evaluation of brain-tumor MRI classification/segmentation algorithms on public datasets. NOT for diagnosis, triage, treatment planning, or patient care; no clinician user; no patient population established; inputs limited to public-dataset formats (BRISC 2D T1 slices / BraTS-style 4-modality volumes); outputs are benchmark predictions with uncertainty estimates, for research comparison only. Any clinical intended-use statement beyond this would exceed evidence.

## Risk register (abridged; severity/likelihood are research-context estimates, reviewer = accountable clinician TBD)
| Hazard | Harm (if ever deployed) | Sev | Likelihood (research use) | Detection | Mitigation now | Residual |
|---|---|---|---|---|---|---|
| Misclassification (e.g. meningioma recall limits) | Wrong triage if misused | High | Medium | Per-class metrics, abstention | Research-only labelling; selective prediction exposed | High for clinical use |
| Missed tumor (FN) | Delayed care | High | Medium | Sensitivity per class; failure panels | No clinical deployment | High |
| Segmentation boundary error | Wrong measurements | Medium | High (Dice .79 pilot) | HD95/ASSD reported | Pilot-scale disclosure | High |
| Missing modality | Collapse (single-modality Dice ~.13) | Medium | Medium | Modality ablation | MDP variant identified | Medium |
| Corruption/shift | Accuracy/calibration collapse (ECE .632) | High | High under shift | Corruption grid | Abstention; no deployment claim | High |
| Automation bias | Over-trust in heatmaps | Medium | Medium | Grad-CAM faithfulness limits | Explicit non-interpretability statements | Medium |
| OOD inputs | Silent wrong outputs | High | Medium | Entropy/MC disagreement (partial) | Research-only; OOD detector NOT implemented as safeguard | High |

Technical safeguards present: uncertainty estimates, abstention scores, versioned checkpoints/configs, deterministic eval scripts. Absent: input-validation gate for clinical DICOM, OOD detector, error logging in product sense, human-factors testing. Safeguards do NOT establish safety.

## Explainability evidence (existing + limits)
Grad-CAM random-119 lift 3.56× (pituitary 0.94× — failure disclosed); Grad-CAM++ 2.05× < GC 3.01× (n=24); IG/occlusion implemented + smoke-tested only (full faithfulness/randomization studies NOT COMPLETED). Heatmaps do not prove radiologist-like reasoning.

## Regulatory (preliminary research assessment only — NOT legal determination, specifics UNVERIFIED this phase)
Likely frameworks if ever clinical: IMDRF SaMD, ISO 14971 (risk), ISO 13485 (QMS), IEC 62304 (software lifecycle), IEC 62366-1 (usability), IEC 82304-1 (health software); India CDSCO Medical Device Rules (software as medical device; diagnostic-support software commonly Class C/D — verify with regulatory counsel via CDSCO official sources before any claim). WHO AI-for-health ethics guidance applies to governance. No compliance/certification claimed or achievable without partners, audits, prospective evidence.

## Required before any clinical step
Clinical partners + IRB/institutional approvals; multi-institutional retrospective then prospective protocols; radiologist comparison + reader-assistance study; subgroup/failure analyses on clinical data; QMS + risk-management file. None exist → clinical readiness NOT VERIFIED.
