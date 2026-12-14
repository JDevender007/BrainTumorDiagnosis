import json, pathlib, statistics
import numpy as np

sup = json.load(open("research_documentation/evidence/brats_supplementary.json"))
overlap = np.load("outputs/research_selective/dedup_flags.npz")["overlap"]
keep = ~overlap

print("=== BRISC supplementary (official / dedup598 / segDice) ===")
for name, v in sup["brisc_supplementary"].items():
    seg = v["seg_dice_stored"]
    print("%-52s %.4f / %.4f  seg=%s" % (name, v["acc_full_recomputed"], v["acc_dedup_598"],
          ("%.4f" % seg) if seg else "-"))

print("\n=== s42 dedup for baselines (from original predictions.npz) ===")
for base in ["resnet50", "efficientnet_v2_s", "convnext_tiny", "swin_t"]:
    p = pathlib.Path(f"outputs/runs/brisc_baseline_cls-{base}_s42/eval_official_test/predictions.npz")
    if p.exists():
        d = np.load(p)
        ded = float((d["probs"].argmax(1)[keep] == d["labels"][keep]).mean())
        print(base, round(ded, 4))
    else:
        print(base, "no predictions.npz at", p)

print("\n=== Ablation MEAN (MDP-STD) + configs ===")
for cfg, regs in sup["ablation_case_level"].items():
    m = regs["MEAN"]
    print("%-12s diff=%+.4f CI[%+.4f,%+.4f]" % (cfg, m["mean_diff_mdp_minus_std"], m["bootstrap_95ci"][0], m["bootstrap_95ci"][1]))

print("\n=== Ablation per-region for key configs ===")
for cfg in ("t1n", "t2f", "t1c", "t2w"):
    parts = []
    for r in ("WT", "TC", "ET"):
        m = sup["ablation_case_level"][cfg][r]
        parts.append("%s %+.3f [%+.3f,%+.3f]" % (r, m["mean_diff_mdp_minus_std"], m["bootstrap_95ci"][0], m["bootstrap_95ci"][1]))
    print(cfg, " | ".join(parts))
