import json, pathlib

tex = pathlib.Path("manuscript/latex_v10/main.tex").read_text(encoding="utf-8")
full = json.load(open("research_documentation/evidence/brats_full_recompute.json"))
sup = json.load(open("research_documentation/evidence/brats_supplementary.json"))

checks = []
def chk(name, cond):
    checks.append((name, bool(cond)))

# Title + abstract numbers
chk("new title", "A Systematic Evaluation of Joint Brain Tumor Classification and Segmentation Under Data Duplication and Image Corruptions" in tex)
chk("402/1000", "402 of 1,000" in tex)
chk("431 vs 439", "431 pairs" in tex and "439" in tex)
chk("598 dedup", "598" in tex)
chk("p=0.0013", "0.0013" in tex)
chk("ECE 0.632", "0.632" in tex)
chk("temp 0.587", "0.587" in tex)
chk("concat 0.9873", "0.9873" in tex)
chk("cls 0.9770", "0.9770" in tex)

# BraTS arms vs recompute evidence (rounded 4dp strings)
for arm in ("STD", "MDP"):
    a = full["arms"][arm]
    for r in ("WT", "TC", "ET"):
        v = f"{a[r+'_dice_mean']['mean']:.4f}"
        chk(f"BraTS {arm} {r} dice {v}", v in tex)
    chk(f"BraTS {arm} overall", f"{a['overall_dice']['mean']:.4f}" in tex)

# Ablation diffs vs supplementary evidence
for cfg, exp in [("t2f", "+0.331"), ("t1n", "+0.137")]:
    d = sup["ablation_case_level"][cfg]["MEAN"]["mean_diff_mdp_minus_std"]
    chk(f"ablation {cfg} diff {d:+.3f}", exp in tex)

# Supplementary table values
for name in ("brisc_extra_focal_s42", "brisc_extra_segonly_s42", "brisc_baseline_cls-vit_b16_s42"):
    v = sup["brisc_supplementary"][name]
    chk(f"{name} acc", f"{v['acc_full_recomputed']:.4f}" in tex)
    chk(f"{name} dedup", f"{v['acc_dedup_598']:.4f}" in tex)

# Baselines 3-seed
for base, exp in [("resnet50", "0.9837"), ("convnext_tiny", "0.9827"), ("efficientnet_v2_s", "0.9780"), ("swin_t", "0.9753")]:
    chk(f"baseline {base} mean", exp in tex)

# Reduced data + recompute diffs
chk("red50 0.7646", "0.7646" in tex)
chk("red25 0.6836", "0.6836" in tex)
chk("red recompute diff", sup["brats_reduced"]["brats_red50_s42"]["max_abs_dice_diff"] == 0.0)
chk("full recompute dice diff 0", full["max_abs_dice_diff_vs_stored"] == 0.0)
chk("full recompute hd95 diff 0", full["max_abs_hd95_diff_vs_stored"] == 0.0)

fails = [n for n, ok in checks if not ok]
print(f"{sum(ok for _, ok in checks)}/{len(checks)} checks passed")
for n, ok in checks:
    if not ok:
        print("FAIL:", n)
