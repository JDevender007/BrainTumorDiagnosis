import pathlib

p = pathlib.Path("research_documentation/manuscript/CONSOLIDATED_MANUSCRIPT_v5.md")
t = p.read_text(encoding="utf-8")

old_f = """### F. Volumetric Pilot: Missing Modalities
On the BraTS subset (test n=4 cases), the standard 3D U-Net reaches WT/TC/ET Dice 0.844/0.724/0.813 (HD95 19.0/33.6/3.2 mm). Modality-dropout training surrenders 0.02 mean Dice on complete inputs (0.772) but transforms degraded-input behavior: with T2/FLAIR zeroed, mean Dice is 0.680 versus 0.529 for the standard model, and with T1n zeroed, 0.726 versus 0.556. The failure anatomy is clinically coherent \u2014 removing contrast-enhanced T1 destroys the enhancing-tumor estimate (ET Dice \u22480.5), removing T2/FLAIR destroys whole-tumor extent \u2014 which is precisely the pattern a missing-modality-robust system must survive. A patch-64 recomputation from saved masks reproduced same-run aggregates exactly (diff. 0.0; ASSD WT 6.99 / TC 11.08 / ET 4.20 mm), but with four test cases every number here is a pilot estimate, and the full 200-case patient-grouped run remains future work.

TABLE IV BRATS 24-CASE PILOT (TEST n=4, PATCH 96)
| Region | STD Dice | MDP Dice | STD HD95 (mm) |
|---|---|---|---|
| WT | 0.844 | 0.830 | 19.0 |
| TC | 0.724 | 0.705 | 33.6 |
| ET | 0.813 | 0.780 | 3.2 |
| Mean | 0.793 | 0.772 | \u2014 |"""

new_f = """### F. Volumetric Missing-Modality Study at Full Scale
The full patient-grouped BraTS protocol (200 cases; 136 train / 32 validation / 32 test; patch 96; four seeds per arm) confirms the pilot pattern at scale. On complete inputs the standard 3D U-Net reaches WT/TC/ET Dice 0.8848/0.7045/0.6893 (mean 0.7595 \u00b1 0.0261 across seeds; HD95 10.45/13.41/9.78 mm; ASSD 1.88/2.94/2.89 mm), while modality-dropout training (per-sequence zeroing with probability 0.3) reaches 0.8701/0.6756/0.6509 (mean 0.7322 \u00b1 0.0202; HD95 9.47/13.59/9.56 mm; ASSD 1.78/3.60/2.83 mm) \u2014 a small, consistent clean-input cost (case-level paired bootstrap MDP\u2212STD: WT \u22120.015 [95% CI \u22120.023, \u22120.008], TC \u22120.029 [\u22120.051, \u22120.009], ET \u22120.038 [\u22120.067, \u22120.014]). Under zeroed sequences the ordering reverses where it matters: removing T2/FLAIR raises MDP mean Dice by +0.331 over STD (CI [+0.284, +0.383]; WT alone +0.521), and removing T1n by +0.137 ([+0.085, +0.187]); removing T2w yields +0.034 (CI includes 0) and removing contrast-enhanced T1 only +0.015 (CI includes 0), with ET Dice under T1c/T2w removal slightly favouring STD \u2014 the failure anatomy remains.cli\u00adnically coherent: without T1c the enhancing-tumor estimate collapses for both arms, while without T2/FLAIR whole-tumor extent survives only under dropout training. Single-sequence inputs collapse for both arms (only-T1c mean Dice 0.101 STD / 0.123 MDP; only-T2/FLAIR 0.184/0.242). All aggregates recompute exactly from pulled-back saved masks (Dice and HD95 differences 0.0 for all eight runs). As a supplementary training-size check (seed 42 only), training on 50% of cases (68) reached mean Dice 0.7646 and on 25% (34 cases) 0.6836, versus 0.7246 for the full-data seed-42 standard run \u2014 seed variance dominates the 50% contrast, while the 25% degradation is unambiguous. An earlier 24-case pilot (test n=4) motivated this protocol and is retained in the project record only for provenance; no pilot numbers are reported here.

TABLE IV BRATS FULL PROTOCOL (TEST n=32, 4 SEEDS/ARM, PATCH 96; MEAN ACROSS SEEDS)
| Region | STD Dice | MDP Dice | STD HD95 (mm) | MDP HD95 (mm) | STD ASSD (mm) | MDP ASSD (mm) |
|---|---|---|---|---|---|---|
| WT | 0.8848 | 0.8701 | 10.45 | 9.47 | 1.88 | 1.78 |
| TC | 0.7045 | 0.6756 | 13.41 | 13.59 | 2.94 | 3.60 |
| ET | 0.6893 | 0.6509 | 9.78 | 9.56 | 2.89 | 2.83 |
| Mean | 0.7595 | 0.7322 | \u2014 | \u2014 | \u2014 | \u2014 |"""

assert t.count(old_f) == 1, t.count(old_f)
t = t.replace(old_f, new_f)
# fix soft-hyphen artefact if present
t = t.replace("remains.cli\u00adnically", "remains clinically").replace("remains.cli\u00adnically", "remains clinically")

old_disc = "![Fig. 5. Grad-CAM examples with ground-truth masks (top) and lowest-confidence failures (bottom). Pituitary localization fails; see text.](outputs/figures/fig11_gradcam.png)"
supp = old_disc + """

### H. Supplementary Configuration Ablations
A supplementary batch (same cluster-grouped protocol; single seed 42 unless stated) probes configurations the main design did not vary. Completing seeds 43\u201344 for the classification-only baselines gives three-seed official-test accuracies of 0.9837 \u00b1 0.0035 (ResNet50), 0.9827 \u00b1 0.0023 (ConvNeXt-Tiny), 0.9780 \u00b1 0.0070 (EfficientNetV2-S), and 0.9753 \u00b1 0.0093 (Swin-T) \u2014 all within the multitask band, reinforcing that backbone choice is not the differentiator on this benchmark. A classification-only ViT-B/16 (ImageNet-pretrained, seed 42) reaches only 0.8660 official-test accuracy (de-duplicated 0.8495), far below every convolutional baseline, and we report it as a capacity/optimization negative rather than a transformer verdict. Loss and training variants (Table V) all land within about one accuracy point of the concatenation reference on both official and de-duplicated tests: focal loss is nominally best (0.9850/0.9766, segmentation Dice 0.8650), class-weighted cross-entropy and uncertainty-weighted multitask loss are unremarkable, segmentation-weight changes (0.25/1.0) trade classification and Dice in opposite directions, and resolution (160), augmentation removal, batch size 16, and reliability-loss supervision are all neutral within noise. The segmentation-only run (classification weight zero) confirms the converse decomposition: segmentation Dice 0.8373 without any classification supervision, versus 0.845\u20130.865 across multitask variants \u2014 consumed-mask classification supervision is therefore not what makes the segmentation head work, just as segmentation supervision is what lifts classification (Section IV-B). These single-seed ablations are exploratory and are reported to close the configuration space, not to support ranking claims.

TABLE V SUPPLEMENTARY SINGLE-SEED CONFIGURATIONS (SEED 42; OFFICIAL TEST n=1,000, DE-DUPLICATED n=598)
| Variant | Acc. official | Acc. de-duplicated | Seg. Dice |
|---|---|---|---|
| Focal loss | 0.9850 | 0.9766 | 0.8650 |
| Weighted CE | 0.9780 | 0.9666 | 0.8595 |
| Uncertainty-weighted loss | 0.9770 | 0.9682 | 0.8336 |
| Seg. weight 0.25 | 0.9800 | 0.9766 | 0.8510 |
| Seg. weight 1.0 | 0.9750 | 0.9649 | 0.8466 |
| Reliability loss (w=0.5) | 0.9800 | 0.9749 | 0.8570 |
| Resolution 160 | 0.9800 | 0.9716 | 0.8451 |
| No augmentation | 0.9820 | 0.9749 | 0.8572 |
| Batch 16 | 0.9790 | 0.9699 | 0.8644 |
| Segmentation-only | 0.2470* | 0.2191* | 0.8373 |
| ViT-B/16 (cls-only) | 0.8660 | 0.8495 | \u2014 |

*Classification head receives no loss by construction; segmentation-only row is interpretable only through its Dice."""
assert t.count(old_disc) == 1
t = t.replace(old_disc, supp)
p.write_text(t, encoding="utf-8")
print("part2 patched OK")
