"""Build the BRISC cluster-grouped split manifest (immutable once written).

Usage:
    python -m datasets.manifest --brisc-root data/external/brisc2025/brisc2025 \
        --out data/splits/brisc_cluster_split.json

Protocol:
- Official BRISC *test* split is never touched here (final evaluation only).
- Official *train* pool (5,000) is cluster-grouped by pHash near-duplicates,
  then assigned whole-cluster to train/val/test_local (70/15/15, seed 42),
  approximately stratified by majority class. `test_local` is an internal
  sanity split; the exportable headline test remains the official test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from datasets.brisc import CLASS_NAMES, discover_brisc_samples
from datasets.phash import cluster_near_duplicates, phash64

RATIOS = {"train": 0.70, "val": 0.15, "test_local": 0.15}


def stratified_cluster_split(labels: list[str], clusters: list[int], seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    per_cluster: dict[int, Counter] = defaultdict(Counter)
    for lab, cid in zip(labels, clusters):
        per_cluster[cid][lab] += 1
    totals = Counter(labels)
    targets = {c: {sp: int(round(n * r)) for sp, r in RATIOS.items()} for c, n in totals.items()}
    order = list(per_cluster)
    rng.shuffle(order)
    order.sort(key=lambda c: sum(per_cluster[c].values()), reverse=True)
    assigned: dict[int, str] = {}
    running = {sp: Counter() for sp in RATIOS}
    for cid in order:
        counts = per_cluster[cid]
        stratum = counts.most_common(1)[0][0]
        best, best_deficit = None, -1e18
        for sp in ("train", "val", "test_local"):
            deficit = targets[stratum][sp] - running[sp][stratum] + {"train": 0.0, "val": 0.01, "test_local": 0.02}[sp]
            if deficit > best_deficit:
                best, best_deficit = sp, deficit
        assigned[cid] = best
        running[best].update(counts)
    return {str(cid): assigned[cid] for cid in set(clusters)}


def build_manifest(brisc_root: str | Path, seed: int = 42) -> dict:
    samples = discover_brisc_samples(brisc_root, split="train")
    print(f"BRISC train pool: {len(samples)} samples; hashing...")
    hashes = [phash64(s.image_path) for s in samples]
    print("clustering near-duplicates (pHash Hamming <= 6)...")
    clusters = cluster_near_duplicates(hashes, max_distance=6)
    labels = [s.class_name for s in samples]
    cluster_to_split = stratified_cluster_split(labels, clusters, seed)
    splits: dict[str, list[dict]] = {k: [] for k in RATIOS}
    for s, cid, h in zip(samples, clusters, hashes):
        entry = {
            "image_path": s.image_path.as_posix(),
            "mask_path": s.mask_path.as_posix() if s.mask_path else None,
            "class_name": s.class_name,
            "class_index": s.class_index,
            "cluster_id": int(cid),
            "phash": int(h),
        }
        splits[cluster_to_split[str(cid)]].append(entry)
    stats = {
        "n_samples": len(samples),
        "n_clusters": len(set(clusters)),
        "largest_cluster": max(Counter(clusters).values()),
        "per_split": {k: len(v) for k, v in splits.items()},
        "per_split_class": {k: dict(Counter(e["class_name"] for e in v)) for k, v in splits.items()},
    }
    # integrity: no cluster spans two splits
    seen: dict[int, str] = {}
    for sp, entries in splits.items():
        for e in entries:
            assert seen.get(e["cluster_id"], sp) == sp, "cluster spans splits!"
            seen[e["cluster_id"]] = sp
    return {
        "schema_version": 1,
        "dataset": "BRISC2025",
        "split_level": "near_duplicate_cluster (NOT patient-level; no patient IDs in BRISC)",
        "seed": seed,
        "ratios": RATIOS,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "statistics": stats,
        "splits": splits,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brisc-root", default="data/external/brisc2025/brisc2025")
    ap.add_argument("--out", default="data/splits/brisc_cluster_split.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    manifest = build_manifest(args.brisc_root, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=1)
    out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode()).hexdigest()
    print(f"wrote {out} sha256={digest}")
    print(json.dumps(manifest["statistics"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
