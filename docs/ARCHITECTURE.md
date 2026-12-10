# Architecture

See `research_audit/architecture_audit.md` for the audited description and
`models/multitask.py` for the implementation. Summary:

```
x [B,3,224,224]
 └─ BackboneEncoder ─► F [B,C,7,7], pooled g0, skips
 ├─ SegDecoderUNet(F, skips) ─► seg_logits [B,1,224,224] ─► fg_prob
 ├─ TumorPool(F, fg_prob) ─► t
 ├─ QualityEstimator(x) ─► [contrast, sharpness]
 ├─ signals = [seg_entropy, fg_mass, disagreement, quality*2]
 │     disagreement = | (1-p0[NoTumor]) − presence(fg_prob) |  (preliminary head)
 ├─ ReliabilityFusion: gate=sigmoid(MLP(signals)); z=LN(gate·t′+(1−gate)·g′)
 └─ ClsHead(z) ─► logits (+ MC-dropout head)
Loss (train): λcls·Lcls + λseg·(Dice+BCE) + λcons·Lpresence + λrel·Lreliability
BraTS: UNet3D [B,4,D,H,W] → [B,5,D,H,W], Dice+CE, regions WT/TC/ET.
```
