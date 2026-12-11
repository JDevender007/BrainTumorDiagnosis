"""Verify patient-group isolation in BraTS manifests; confirm BRISC has no patient fields."""
import csv, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
out = {}

def check_manifest(path, patient_key="patient_id"):
    m = json.loads(path.read_text(encoding="utf-8"))
    splits = m["splits"]
    per = {}
    for name, cases in splits.items():
        pats = [c.get(patient_key) or c["case_id"].rsplit("-", 1)[0] for c in cases]
        per[name] = {"n_cases": len(cases), "n_patients": len(set(pats))}
    names = list(per)
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = {c.get(patient_key) or c["case_id"].rsplit("-", 1)[0] for c in splits[names[i]]}
            b = {c.get(patient_key) or c["case_id"].rsplit("-", 1)[0] for c in splits[names[j]]}
            overlaps[f"{names[i]}-{names[j]}"] = len(a & b)
    return {"path": str(path.relative_to(ROOT)), "per_split": per, "patient_overlaps": overlaps}

out["brats_full"] = check_manifest(ROOT / "data/splits/brats_split.json")
out["brats_subset"] = check_manifest(ROOT / "data/splits/brats_subset_manifest.json")

mpath = ROOT / "data/external/brisc2025/brisc2025/manifest.csv"
with open(mpath, newline="") as f:
    header = next(csv.reader(f))
patient_terms = [h for h in header if any(k in h.lower() for k in ("patient", "study", "series", "volume", "subject", "institution", "scanner"))]
out["brisc_manifest_patient_fields"] = patient_terms
out["brisc_manifest_header"] = header

dest = ROOT / "verification/master_completion/evidence/patient_group_verification.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
