# Novel Architecture Report — CUGE (Counterfactual-Utility-Gated Exchange)

Status: IMPLEMENTED + tests pass + FEASIBILITY run only. Superiority NOT demonstrated (see §5). Novelty claim: narrow/incremental, pending full ablation protocol.

## 1. Three proposals considered (Phase 2 scoring)
| Proposal | Mechanism | Collision | Feasibility (4GB) | Verdict |
|---|---|---|---|---|
|P-A Uncertainty-conditioned exchange|Spatial entropy-gated seg→cls features|Ren MICCAI23 UML (evidential) occupies generic form|High|SELECT only in refined form P-A′ (below)|
|P-B Anatomically-constrained hierarchical interaction|Boundary/hierarchy consistency|DSI-Net TMI21, Kang MedIA22, boundary-loss crowded|Medium|REJECT (collision + weak differentiation)|
|P-C Modality-reliability adaptive fusion (BraTS)|Per-sequence calibrated gating|Zhao MICCAI22, Lee MICCAI26 occupied|Low (3D full run needs spend)|REJECT as primary; MDP baseline retained|

**P-A′ CUGE (selected):** keep spatial uncertainty-conditioned exchange, replace the supervision: exchange/utility head is trained against a counterfactual utility target — the measured downstream benefit of segmentation features — instead of evidential confidence (UML) or IoU-proxy (our falsified global gate).

## 2. Mathematical specification
Input x∈R^{3×224×224}. Encoder E: F=E_feat(x)∈R^{C×7×7} (DenseNet121), g0=E_pool(x). Decoder D: seg logits S=D(F,skips), p=σ(S), p↓ resized to F resolution. Pixel uncertainty u = H₂(p↓)∈[0,1] (binary entropy/ln2). Exchange weights a=σ(Conv1×1([u,p↓]))∈(0,1)^{7×7} (ablation: a≡1 ⇒ uniform; a=σ(Conv(p↓)) ⇒ no-uncertainty). Tumor representation t = Proj_t( Σ_{ij} a_{ij}F_{ij} / Σa ), global g=Proj_g(g0), fused=[g;t], cls logits z=Head(fused).
Utility head q=MLP([ū, p̄, H(z)/ln4])∈R. Counterfactual target (stop-grad, head-only passes):
  τ = σ( CE(Head([g;0]), y) − CE(Head([g;t]), y) ) ∈(0,1)
Loss: L = CE(z,y) + 0.5·(Dice+BCE)(S,mask) + λu·BCE(q,τ), λu=0.5.
Hypothesis H-CUGE: utility supervision (esp. when τ computed on corruption-augmented inputs in full protocol) makes exchange select seg features only when they reduce cls loss ⇒ MRRS and corrupted selective risk improve over concat, where entropy/IoU gates failed. Complexity: +1×1 conv (3 params×2ch) + utility MLP (~4k params) over concat backbone; FLOPs ≈ concat + <1%.

## 3. Implementation
models/research/cuge_model.py (CUGEModel, CUGEConfig with ablation switches use_exchange/use_uncertainty, counterfactual_utility_target, cuge_loss). Reuses BackboneEncoder/build_seg_decoder/ClsHead/DiceBCE — components standard, mechanism = utility supervision + spatial uncertainty conditioning. Dict contract matches multitask trainer outputs (logits/seg_logits/gate=mean exchange). Tests: tests/test_cuge_architecture.py (4 tests: shapes, all ablations, utility target range + finite grads, no-GT-input contract) — PASS.

## 4. Feasibility experiment (NOT a publication ablation)
Protocol (outputs/architecture_development/feasibility_2026-12-11/feasibility_results.json): subset train 1,200 / val 300 / test_local 400 (evenly spaced from cluster splits), random-init DenseNet121, 3 epochs, batch16, AdamW 3e-4 cosine, gaussian noise (σ=0.5 normalized-space) on 50% of train batches, seed42, RTX 3050 (~180–206 s/run). Results (val n=300): clean acc CUGE .667 vs concat .527; val-gaussian .397 vs .227; Dice ~.21 both (undertrained). INTERPRETATION LIMIT: single seed, subset, random init, 3 epochs — **no superiority claim**; only "trains stably end-to-end, utility loss finite, corruption-augmented supervision computable, local runtime measurable".

## 5. Medium protocol executed (2026-12-11) — H-CUGE NOT SUPPORTED
Full cluster-train, pretrained, 8 epochs, seed42, corruption-augmented (all arms): CUGE val .715 / test-local .732; no-exchange ablation val .823 / test-local .806; concat val .807 / test-local .819. The exchange mechanism underperforms its own ablation. Single-seed unstable training caveats apply; full detail in reports/medium_protocol_results.md. No superiority claim.

## 6. Required full protocol before any novelty/superiority claim (NOT COMPLETED)
Full cluster-train (3,499), pretrained encoders, ≤30 epochs early-stop on val, seeds 42–44, arms: CUGE-full / CUGE-no-exchange / CUGE-nouncertainty / concat / reliability-gate (existing) / cls-only; endpoints: official+dedup acc/Dice, MRRS, corrupted AURC, ECE; paired bootstrap+McNemar+Holm; params/FLOPs/latency/memory (feasibility: 17.05M params vs concat 18.24M — note CUGE tumor_proj smaller). Est: ~100 min/run full ⇒ 6 arms×3 seeds ≈ 30 GPU-h ≈ wait: 18 runs × ~1.7h ≈ 30h local. HYPOTHESIS NOT SUPPORTED until then.
