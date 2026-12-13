# Phase 3 — Critical Literature Review & Research Gap Report

Scope note (honest): this is a focused critical review of the verified bibliography in literature/references.bib (36 entries, DOIs/arXiv IDs Crossref-verified in prior phases) plus the 4 folder papers read in full text this programme. It is **not** a systematic review: no PRISMA flow, database-wide screening counts, or dual independent screening were performed — selection was purposive around BRISC/multitask/uncertainty/leakage (searches: Crossref title/DOI queries + publisher pages for the 2026 BRISC audits, recorded in verification trail). Claims of absence below are therefore bounded to this searched set.

## Evidence table (key entries; full records in references.bib)
| Study | Design | n / data | Key finding | Limitations / bias risk | Relevance |
|---|---|---|---|---|---|
| Saeedi et al. BMC'23 [3] | CNN + classical ML detection | Brain MRI, 3 tumor types + healthy (abstract-level record) | CNN/ML separate tumor types | Image-level partitioning as reported; no dedup audit | Baseline lineage we extend with segmentation + dedup |
| Kumar et al. IEEE Access'24 [4] | Unsupervised AMSOM+FKM tissue seg | AD MRI (abstract-level) | Unsupervised tissue differentiation | Different task (AD vs tumor); no paired masks | Methods-mathematics exemplar; unsupervised contrast |
| Feng et al. TMI'23 [2] | Multimodal transformer reconstruction | Accelerated multi-modal MRI | Cross-attention beats CNN fusion | Reconstruction ≠ interpretation endpoints | Acquisition-side fusion precedent |
| Drago et al. TMI'26 [1] | Ritz-adjoint pulse optimization | High-field MRI (methods paper) | Basis-reduced exact gradients | Acquisition physics, not downstream AI | Chain-context; optimization rigor exemplar |
| Ren et al. MICCAI'23 [7] | Evidential UML joint cls+seg | Public datasets (abstract) | Uncertainty-informed mutual learning improves both | Different supervision (evidential); no leakage protocol | Closest mechanism collision for gating |
| Liu et al. npj'26 DARE-FUSE [5] | Domain-aligned evidence-guided joint learning | Brain tumor MRI (title/record) | Joint seg+cls with domain alignment | No dedup/corruption evaluation in record | Closest joint-task competitor |
| Vajjhala et al. Info'26 [8] | Frozen probes (ResNet/DINOv2) | BRISC filtered 5,477 | Filtered macro-F1 77.3%; val overstates by 10–14 pts | Frozen features only; different test construction | Direct overlap: audit + grouping |
| Huang et al. Front'26 [6] | MedNeXt-B joint, 5 seeds | BRISC screened 3,781 / frozen 995 | Contamination +0.026 acc (matched design) | Post hoc interventions; screen recall 5.8% | Direct overlap: leakage quantification |
| Yagis et al. SciRep'21 [9] | Leakage experiment (2D CNN) | Brain MRI | Slice splitting inflates accuracy | Pre-BRISC datasets | Foundational leakage evidence |
| Fateh et al. SciData'26 [20] | Dataset descriptor | BRISC 6,000 | Paired cls+seg release, CC BY | No patient IDs; curation left duplicates | Data source |
| Isensee/Ronneberger/He/Huang/Tan/Liu/Dosovitskiy [24]–[31] | Architectures | ImageNet/medical | Standard backbones/UNet/nnU-Net | Established components | Baselines (not contributions) |
| Gal/Lakshminarayanan/Guo/Geifman/Angelopoulos [13]–[17] | UQ stack | — | MC/ensembles/temp/selective/conformal | Clean-data validated mainly | Uncertainty methods we stress-test |

## Synthesis
**Convergence:** independent designs (frozen probes [8], matched contamination [6], slice-split experiments [9]) agree BRISC-family scores are leakage-inflated; multitask learning helps classification ([6] task-sharing analyses; ours p=0.0013); uncertainty rankings work on clean data.
**Contradiction explained by moderators:** gating/uncertainty-mediated exchange helps in UML [7] and DARE-FUSE [5] reports but fails in our consumed-mask setting — moderators: supervision signal (evidential vs IoU/entropy), task/data regime, and evaluation (clean vs corrupted). No study reconciles these under one protocol — that reconciliation is ours.
**Absence (bounded):** within the searched set, no BRISC study combines fine-tuned multitask ablation + corruption-conditional selective/calibration endpoints + de-duplicated reporting for every arm. BraTS missing-modality calibration is occupied [32], [33] at methods level; full-scale (200-case) modality-dropout evidence on our local copy remains unexecuted.

## Research gap (four-sentence form)
Established: slice-level leakage inflates brain-MRI benchmarks, and BRISC specifically retains hundreds of cross-split near-duplicates [6]–[9]. Unresolved: whether fine-tuned multitask rankings and their uncertainty mechanisms survive decontamination and degradation was unmeasured, because audits used frozen probes or training-side contrasts [6], [8]. It matters because deployment decisions (fusion choice, abstention thresholds) are currently made on leaked, clean-only benchmarks. This study answers by evaluating consumed-mask multitask systems under cluster-grouped, corruption-conditional, de-duplicated protocols (RQ1 leakage magnitude; RQ2 multitask benefit; RQ3 gating/consistency benefit; RQ4 uncertainty validity under degradation).
Gap type: evidence-quality gap (strongest) + measurement gap (degradation-conditional selective value). Four tests: Existence (documented search above), Significance (benchmark users + deployment choices), Answerability (existing data/checkpoints), Non-triviality (moderator = fine-tuned vs frozen + degradation regime).

## Missing experiments required by the gap (not yet done)
Full BraTS 200-case run (capacity-blocked); external frozen-checkpoint validation (UCSF-PDGM identified); group-bootstrap CIs (computed for primary comparison — done); conformal at publication scale (done exploratory on stored signals); CUGE full multi-seed protocol (medium result negative — deprioritized). See MISSING_EXPERIMENTS.md.
