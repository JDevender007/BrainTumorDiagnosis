# Clean-Environment Reproducibility (Phase 9)

Date: 2026-12-11 · Location: `D:\bt_clean_env_test` (separate venv, outside repo; user Python untouched)

## Setup executed
```
py -3.13 -m venv D:\bt_clean_env_test
D:\bt_clean_env_test\Scripts\python.exe -m pip install --upgrade pip
D:\bt_clean_env_test\Scripts\python.exe -m pip install numpy scipy scikit-learn pandas matplotlib seaborn pillow tqdm PyYAML nibabel pytest python-docx reportlab
D:\bt_clean_env_test\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # torch 2.15.0+cpu
D:\bt_clean_env_test\Scripts\python.exe -m pip install torchvision --index-url https://download.pytorch.org/whl/cpu  # torchvision 0.29.2+cpu (initially missed; added after collection errors — recorded honestly)
```
Versions: Python 3.13 (venv), torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy/scipy/sklearn/pandas current wheels (see install log), nibabel, python-docx, reportlab. Hardware: CPU execution (no CUDA in venv by design).

## Tests executed in clean venv (all PASS)
1. Imports: torch/torchvision/sklearn/scipy/nibabel/docx/reportlab OK (after torchvision install; first attempt failed collection with ModuleNotFoundError: torchvision — documented, fixed by installing it).
2. Manifest loading: brisc_cluster_split.json parses (3,311 clusters; 3499/750/751) ✓.
3. Full suite: `python -m pytest tests -q -p no:cacheprovider` → **27 passed** (34 s, CPU) ✓.
4. Checkpoint load + forward: reliability_s42 best.pt strict-loads into fresh model on CPU, forward [1,4] ✓.
5. Manuscript generation: build_docx wrote outputs/clean_env_test_manuscript.docx ✓ (pandoc absent → PDF via reportlab builder).
6. Figure generation: architecture_diagram wrote fig1 ✓.

## Limitations
- CPU torch build here vs CUDA/ROCm builds used for headline results: bitwise reproducibility across devices not expected (documented); metric-level reproducibility verified on GPU/ROCm during build phase.
- pip resolved latest wheels at install time (requirements.txt deliberately unpinned for torch; other deps >= minimums) — exact versions in venv site-packages at test time; reinstalling later may pull newer wheels.
- Datasets/weights: local existing data only; no downloads beyond pip packages. Pretrained encoder weights NOT downloaded in clean test (pretrained=False probes/tests) — full training reproducibility requires torchvision weight download (network) on the target machine, documented in reproducibility/installation_commands.sh.

Verdict: clean-environment execution PASS (with torchvision-miss documented+fixed; CPU-only caveat noted).
