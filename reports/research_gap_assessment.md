# Research Gap Assessment — Phase 1 Repository & Evidence Audit (2026-12-11)

Status: PHASE 1 ONLY (per instructions §13: no model modification or training in this phase).
Branch: research/novelty-development @ ab2c323. Python 3.13.14. Tests: **32 passed** (full suite re-run this phase, 45s). $0 spent.

## 1. Repository inventory (verified on disk)
| Component | Exists | Notes |
|---|---|---|
| Python source | 75 .py files | datasets/, models/ (encoders, multitask, fusion, baselines+ViT impl, unet3d, research/), losses/, training/, metrics/, evaluation/ (+research subpkg), experiments/ (+research), visualization/, compute/ |
| Models | DenseNet121/ResNet50/EfficientNetV2-S/ConvNeXt-T/Swin-T encoders; ReliabilityGatedMultiTaskNet (reliability/concat/attention/consistency fusions); UNet3D; ViTClassifier (implemented, untrained) | TumorAwareMultiTaskNet = predecessor, archived/not reused |
| Training | training/trainer.py (AdamW/cosine/AMP/grad-accum fixed/clip/early-stop on val; resume) | configs: 7 YAML (protocol-identical arms) |
| Evaluation | classification_report full suite, seg 2D/3D (Dice/IoU/HD95/ASSD), calibration (ECE/Brier/temp), selective (AURC), robustness 30-cell, statistics (bootstrap/McNemar/Holm/DeLong), explainability (Grad-CAM/GC++/IG/occlusion) | All tested |
| Datasets/loaders | BRISC paired loader, BraTS NIfTI loader, corruptions (10 types), pHash utilities | data/ gitignored; manifests tracked |
| Checkpoints | 22 best.pt in outputs/runs/ (19 BRISC + 2 BraTS-subset + 1 smoke), hash-registered, strict-load verified | Results: metrics 19/19 recompute exact (prior audits) |
| Experiments | 22 run dirs; selective/corruption/BraTS artifacts; clean-venv verified (torch 2.15.0+cpu, 32 tests) | 8/19 histories droplet-only (checkpoints+metrics local) |
| Tests | 13 files, 32 tests passing (global CUDA + clean-venv CPU) | No test weakened |
| Documentation | README, docs/, reproducibility/, literature/ (30 verified refs), manuscript/ (final + TMI + SciRep drafts), verification/ (multi-audit trail) | scripts/ top-level MISSING (ops scripts live in compute/, reproducibility/) |
| Uncommitted | literature/references.bib modified (2 collision papers appended, verified DOIs); untracked: backup/, manuscript/scientific_reports/, verification/journal_submission/, verification/novelty_collision_audit/ | No commit/push without owner approval |

## 2. Dataset & metadata audit (patient identity — decisive findings)
**BRISC 2025:** local copy data/external/brisc2025/brisc2025/ (classification 5000 train/1000 test verified; segmentation 3,933 train + 860 test image/mask pairs). Bundled manifest.csv (15,586 rows) fields: relative_path, filename, task, split, index, tumor_code/label, plane_code/label, sequence, is_mask, linked_image, width, height, file_size_bytes, sha256. **No patient_id, study_id, series_id, volume_id, institution, or scanner fields exist.** Filenames encode index+class+plane only. The dataset paper likewise provides no patient identifiers. → Patient-level grouping for BRISC is **impossible from available metadata** (and must not be reconstructed by similarity guessing — pseudo-patient clusters are explicitly not patients).
**BraTS 2024 (local):** 200 case dirs on disk, 39 unique patient prefixes (BraTS-GLI-xxxxx; multiple cases/timepoints per patient, e.g. -100/-101/-102). Manifests carry patient_id = case prefix: full split brats_split.json (136/32/32 cases; patients disjoint — verified in prior audits, 0 violations), subset24 manifest (16/4/4 cases, test patients 02063/02066/02143/02609). → Patient-grouped evaluation **is** possible for BraTS (and already the protocol), but only subset24 was trained/evaluated (test n=4 cases). Licence/access route for local copy: **unresolved in repo** (owner paperwork).
**Duplicates (BRISC):** reconciled this project cycle (verification/novelty_collision_audit/): 402 unique test images τ≤6 vs cluster-train pool; 439 pairs τ≤4 vs official pool (matches published audits under matched definitions); byte-identical files only 7.

## 3. The four research gaps — evidence & severity
### Gap 1 — Novel architecture: NOT DEMONSTRATED
Reliability-gated fusion falsified (MRRS .743 < concat .761; gate near-constant .53±.007; acc differences ns after Holm). Presence consistency neutral (p=1.0). Disagreement selective signal falsified. Surviving positives use established components (multitask consumed-mask p=.0013 vs cls-only; ensembles/temperature; BraTS modality-dropout pilot). Two 2026 papers already occupy duplicate-aware BRISC benchmarking (Vajjhala; Huang). **Status: NOT VERIFIED (no novel mechanism demonstrated).** Needs: structured literature review 2022–now → ≥3 proposals with math → select only if differentiating mechanism survives comparison → implement + ablate (Phases 2–4). Candidate mechanisms must be learning-signal mechanisms (e.g., corruption-conditioned reliability supervision), not module stacking.
### Gap 2 — Patient-independent performance: UNVERIFIED for BRISC; PARTIAL for BraTS
BRISC: no identifiers → patient-independent performance **cannot be established**; correct label = duplicate-aware image-level evaluation (already our practice). BraTS: patient-grouped splits exist and are clean, but evidence is subset-only (test n=4). **Status: BRISC NOT VERIFIED (impossible with available metadata); BraTS PARTIALLY VERIFIED (protocol verified, scale insufficient).** Highest-value local action: full BraTS patient-grouped run (needs compute approval); BRISC patient claims must remain absent.
### Gap 3 — External validation: NOT COMPLETED
No independent external dataset evaluated; synthetic corruptions are not external validation (never claimed as such). Candidates (UCSF-PDGM, TCIA glioma collections, REMBRANDT) need licence/access verification and likely applications — none downloaded (correctly, per rules). **Status: NOT COMPLETED / ACCESS BLOCKED pending licence review + owner approval.** Frozen-checkpoint protocol is ready to apply once a licensed set exists (label-mapping constraints: BraTS-style sets validate segmentation, not BRISC 4-class typing).
### Gap 4 — Clinical readiness: NOT ESTABLISHED (research prototype)
Intended use undefined beyond research; no clinical evaluation, reader study, prospective data, or regulatory work exists. Current level: **Level 1–2 (research prototype / retrospectively evaluated research model)** on the brief's 5-level scale. Technical safeguards partially exist (uncertainty/abstention, input checks limited); risk register, subgroup/failure analyses exist only in research form. **Status: NOT VERIFIED for any clinical claim.** Needs clinical partners + IRB/institutional approvals + prospective protocol — outside current resources; this phase defines intended use conservatively and registers risks honestly.

## 4. What needs correction (existing) vs new implementation
**Corrections (before any new submission):** (a) "pre-registered" wording ×5 in SciRep draft → project-documented hypotheses (no registry); (b) cite both 2026 collision papers + reconciliation framing; (c) state dedup pool/τ definitions wherever 402/598 appear; (d) commits pending for bib/journal/novelty dirs (owner approval).
**New implementation (Phases 2–7):** literature_review.md; ≥3 architecture proposals + math spec; selected model impl + tests; controlled local training with ablations (new experiment IDs, versioned dirs); BraTS full patient-grouped run; external-dataset licence investigation (no download without approval); clinical risk register + intended-use statement; unified experiment registry (JSON) — currently run_info.json per run exists, registry aggregation is new glue, low cost.

## 5. Proposed execution plan (Phases 2–8) + resource estimates (RTX 3050 4GB local unless stated)
| Phase | Work | Compute/storage estimate | Approval needed |
|---|---|---|---|
|2|Literature review 2022–2026 (official sources only) + 3 proposals + novelty scoring|$0; ~1–2 days agent time|None (reading) — present selection before Phase 3|
|3|Math spec + implement selected architecture(s) + unit tests (models/research/ new module)|CPU smoke + short GPU fwd/bwd; <$0|None (code only)|
|4|Controlled training: proposed vs concat/DenseNet baselines, 2 seeds × ~4 configs ≈ 8 runs|Local ~1.5–3 h/run (224², batch-capped, AMP+accum) ≈ 12–24 GPU-h; ckpts ~0.8GB|Owner go-ahead for multi-hour local runs|
|5|Patient-independent: BraTS full 200-case grouped run (STD+MDP)|Local 4GB: patch-64 training multi-day (impractical) → likely needs cloud GPU (historical MI300X $1.99/h; est. 10–40 h → $20–80) OR reduced local protocol; storage ~12GB masks|EXPLICIT spend approval|
|6|External validation: licence screen UCSF-PDGM/TCIA/REMBRANDT → application → frozen eval|Download TBD (GBs); eval-only GPU minutes–hours|Licence review + download approval|
|7|Clinical readiness: intended-use, risk register, add'l explainability faithfulness (perturbation/randomization on existing ckpt)|CPU/GPU hours; $0|None for analysis; clinical partners later|
|8|Final assessment, tests, report regeneration|CPU|None|

## 6. Decisions required from owner (before Phase 2 proceeds)
1. Approve Phase 2 literature review scope (2022–2026, listed venues) — reading only, $0.
2. Architecture direction preference or delegate selection to evidence scoring (recommend delegate with kill criteria).
3. Local multi-hour training budget for Phase 4 (est. 12–24 GPU-h on RTX 3050) — yes/no.
4. BraTS full run: approve future cloud spend envelope (if any) or restrict to local reduced protocol.
5. External datasets: authorize licence/access investigation (no download yet) for UCSF-PDGM/TCIA/REMBRANDT.
6. Commit pending dirs (bib edits, journal_submission/, novelty_collision_audit/, manuscript/scientific_reports/, this report)?

## 7. Integrity statement for Phase 1
No results changed, no splits altered, no training launched, nothing deleted. BRISC patient-independence remains NOT VERIFIED by metadata impossibility; BraTS patient grouping VERIFIED as protocol but pilot-scale; external validation NOT COMPLETED; clinical readiness = research prototype only. Awaiting owner decisions above before Phase 2.
