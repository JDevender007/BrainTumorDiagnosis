# Prioritized Action Plan (Part II format)

| ID | Pri | Problem | Affected files | Importance | Correction | Compute/storage | Depends | Approval |
|---|---|---|---|---|---|---|---|---|
|G1|P1|No external validation (§13-E)|data/, manuscript claims|External validity of all RQs|Acquire licensed external MRI set; frozen-checkpoint eval only|Download (size TBD); eval-only GPU hrs|Licence review|YES download+licence|
|G2|P1|BraTS subset only, n=4 test|configs/brats*.yaml, outputs/|Segmentation power|Full 200-case train/eval both arms|Chunked upload ~15GB; MI300X-class GPU ~hours–days; local 3050 3D impractical|G3 paperwork|YES spend|
|G3|P1|BraTS access/licence unrecorded|verification docs, manuscript DUA stmt|Legal/ethics for submission|Owner records route/date/DUA terms|None|—|Owner info|
|G4|P2|No journal template/author block|manuscript/final, cover_letter|Submission mechanics|Owner picks journal + supplies details → template pass|Local minutes|Journal choice|Owner choice|
|G5|P2|ASSD/DeLong not in manuscript|manuscript.md §9/§11|Completeness of metrics|Insert 2 traced sentences at G4|None|G4|With G4|
|G6|P3|DARE-FUSE/conformal refs; no lockfile|literature/, requirements|Coverage/repro polish|Verify+add refs; pip freeze snapshot|Minutes|Network|None (safe)|
|G7|P4|Boundary loss, 3D baselines, ViT train, gate v2|losses/, models/, configs|Future novelty|Scoped experiments w/ pre-registered hypotheses|GPU training|Budget|YES|

Completed this phase (safe P1/P2/P3 local): gap implementations + tests + 3 experiments (see MASTER_COMPLETION_REPORT). No P0 open. $0 spent.
