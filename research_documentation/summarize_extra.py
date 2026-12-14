import json, pathlib

root = pathlib.Path('outputs/brats_extra_pullback_dec14/outputs/runs')
rows = []
for d in sorted(root.iterdir()):
    mf = d / 'eval_official_test' / 'metrics.json'
    if mf.exists():
        m = json.load(open(mf))
        seg = m.get('segmentation', {})
        line = "%-52s acc=%.4f macroF1=%.4f ece=%.4f" % (
            d.name, m.get('accuracy', float('nan')), m.get('macro_f1', float('nan')), m.get('ece_15', float('nan')))
        if seg:
            line += " segDice=%.4f" % seg.get('dice_tumor_mean', float('nan'))
        rows.append(line)
    bj = d / 'brats_eval_fulltest.json'
    if bj.exists():
        a = json.load(open(bj))['full']['aggregate']
        rows.append("%-52s WT=%.4f TC=%.4f ET=%.4f mean=%.4f" % (
            d.name, a['WT']['dice_mean'], a['TC']['dice_mean'], a['ET']['dice_mean'], a['mean_wt_tc_et_dice']))
print("\n".join(rows))
