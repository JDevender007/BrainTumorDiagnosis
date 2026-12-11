import json, pathlib

base = pathlib.Path("/shared-docker/brain-tumor/outputs/runs")
ALL_RUNS = [
    "brisc_reliability_densenet121-reliability_s42", "brisc_reliability_densenet121-concat_s42",
    "brisc_reliability_densenet121-attention_s42", "brisc_reliability_densenet121-reliability_cons0.5_s42",
    "brisc_baseline_cls-densenet121_s42",
    "brisc_reliability_densenet121-reliability_s43", "brisc_reliability_densenet121-concat_s43",
    "brisc_reliability_densenet121-attention_s43", "brisc_reliability_densenet121-reliability_cons0.5_s43",
    "brisc_baseline_cls-densenet121_s43",
    "brisc_reliability_densenet121-reliability_s44", "brisc_reliability_densenet121-concat_s44",
    "brisc_reliability_densenet121-attention_s44", "brisc_reliability_densenet121-reliability_cons0.5_s44",
    "brisc_baseline_cls-densenet121_s44",
    "brisc_baseline_cls-resnet50_s42", "brisc_baseline_cls-efficientnet_v2_s_s42",
    "brisc_baseline_cls-convnext_tiny_s42", "brisc_baseline_cls-swin_t_s42",
]
done, partial = [], []
for name in ALL_RUNS:
    d = base / name
    if (d / "training_result.json").exists():
        done.append(name)
    elif (d / "progress.json").exists():
        try:
            p = json.loads((d / "progress.json").read_text())
            partial.append((name, p.get("epoch", 0), p.get("epochs_total", 30), p.get("status", "?")))
        except Exception:
            partial.append((name, -1, 30, "unreadable"))
    elif d.exists():
        partial.append((name, 0, 30, "created"))

total_epochs = 19 * 30
done_epochs = len(done) * 30 + sum(max(min(e, t), 0) for _, e, t, _ in partial)
pct_runs = 100.0 * len(done) / len(ALL_RUNS)
pct_epochs = 100.0 * done_epochs / total_epochs

def bar(pct, width=40):
    n = int(round(pct / 100 * width))
    return "[" + "#" * n + "-" * (width - n) + f"] {pct:.1f}%"

print("=" * 62)
print("BRAIN TUMOR - TRAINING PROGRESS (MI300X droplet)")
print("=" * 62)
print(f"Runs complete : {len(done)}/19")
print(f"By runs       : {bar(pct_runs)}")
print(f"By epochs     : {bar(pct_epochs)}")
print(f"Epochs done   : {done_epochs}/{total_epochs}")
print("-" * 62)
for name in done:
    print(f"  DONE       {name}")
for name, e, t, st in partial:
    print(f"  {st:<10} {name}  epoch {e}/{t}")
missing = [n for n in ALL_RUNS if n not in done and n not in [p[0] for p in partial]]
for name in missing:
    print(f"  QUEUED     {name}")
print("=" * 62)
