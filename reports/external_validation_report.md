# External Validation Report (Phase 6) — NOT COMPLETED (investigation only, no download)

## Candidate verified this phase (official TCIA page fetched 2026-12-11)
**UCSF-PDGM** (Univ. of California San Francisco Preoperative Diffuse Glioma MRI), collection page www.cancerimagingarchive.net/collection/ucsf-pdgm/:
- 495 patients / 501 studies (6 follow-up studies relabelled in v3 — patient count is 495), 142 GB, NIfTI, **CC BY 4.0** (stated on page), DOI 10.7937/tcia.bdgf-8v37; data citation Calabrese et al. 2022; paper DOI 10.1148/ryai.220058.
- Single institution (UCSF), 3T GE Discovery 750, 2015–2021, preoperative diffuse gliomas WHO 2–4; sequences incl. T2/FLAIR/T1/T1c + DWI/perfusion; BraTS-2021-style multicompartment segmentations (ET/necrotic/non-enhancing/edema).
- **Critical independence caveat (from page):** collection includes BraTS ID mapping because UCSF-PDGM cases overlap BraTS 2021 — a BraTS-trained model MUST exclude mapped overlapping cases before any external claim, or the "external" test is contaminated.
- Access: TCIA NBIA/Aspera download (142 GB) — owner approval + storage required; NOT downloaded.
Suitability: valid external test for **volumetric segmentation only** (WT/TC/ET Dice/HD95/ASSD). It cannot validate the BRISC 4-class classifier (different label space/population: diffuse glioma grades vs glioma/meningioma/pituitary/no-tumor slices) — forcing a mapping would be invalid.

## Other candidates (NOT verified this phase — specifics UNVERIFIED)
REMBRANDT / TCGA-GBM via TCIA/NBIA: glioma collections with segmentations/clinical data; access/licence terms not fetched this phase → do not assume unrestricted use. UCSF-PDGM is the only candidate with licence verified from its official page in this phase.

## Locked-model protocol (ready to execute on approval)
Freeze checkpoint hashes (BraTS subset STD/MDP best.pt) + code commit + preprocessing version; exclude UCSF cases mapped to BraTS training patients; evaluate WT/TC/ET Dice/HD95/ASSD + calibration of seg probs; case-level bootstrap CIs; domain-shift analysis (single-site 3T vs BraTS multi-site; preoperative diffuse glioma vs BraTS post-treatment subset — population mismatch must be reported, likely degradation). No fine-tuning on external data (adaptation would be a separate experiment).

Status: External validation NOT COMPLETED; access path verified for UCSF-PDGM segmentation-only (ACCESS BLOCKED pending owner download/storage approval + BraTS-overlap exclusion).
