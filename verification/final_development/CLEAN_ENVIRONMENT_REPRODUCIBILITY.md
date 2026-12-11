# Clean-Environment Reproducibility (Phase 9 — executed 2026-12-11)

Environment: fresh venv `D:\bt_clean_env_test` (Python 3.13, separate from user global install — global untouched).
Install (exact commands):
```
py -3.13 -m venv D:\bt_clean_env_test
D:\bt_clean_env_test\Scripts\python.exe -m pip install --upgrade pip
D:\bt_clean_env_test\Scripts\python.exe -m pip install numpy scipy scikit-learn pandas matplotlib seaborn pillow tqdm PyYAML nibabel pytest python-docx reportlab
D:\bt_clean_env_test\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu        # torch 2.15.0+cpu
D:\bt_clean_env_test\Scripts\python.exe -m pip install torchvision --index-url https://download.pytorch.org/whl/cpu  # torchvision 0.29.2+cpu (added after first collection failure — see below)
```
Hardware: CPU execution in venv (torch CPU build); OS Windows; host GPU RTX 3050 not used by venv torch.

## Test outcomes in clean venv
| Step | Command | Outcome |
|---|---|---|
| Imports | import torch/torchvision/sklearn/scipy/nibabel/docx/reportlab | PASS (after torchvision install; first attempt failed ModuleNotFoundError: torchvision — documented, fixed by installing it) |
| Manifest load | parse data/splits/brisc_cluster_split.json | PASS (3,311 clusters; 3499/750/751) |
| Unit tests | `python -m pytest tests -q -p no:cacheprovider` | **27 passed, 1 warning** (34 s first venv run, 27 s rerun) |
| Checkpoint load + fwd | reliability_s42 best.pt strict-load (CPU) + forward [1,4] | PASS |
| Figure generation | architecture_diagram → outputs/clean_env_figs | PASS |
| Manuscript DOCX | build_docx → outputs/clean_env_test_manuscript.docx (pandoc absent note printed) | PASS |

## Limitations
- CPU torch in venv vs CUDA/ROCm builds for headline results: bitwise identity not expected (documented); metric-level reproducibility was verified on GPU/ROCm during build phase.
- pip resolved latest wheels at install time (requirements.txt unpinned for torch by design; other deps >= minimums) — reinstalling later may pull newer wheels; exact versions above are this test's.
- Pretrained ImageNet weights were NOT downloaded (tests/probes use pretrained=False); full training reproducibility requires network access for torchvision weights on the target machine (documented in reproducibility/installation_commands.sh).
- Datasets accessed from existing local paths only; no downloads.

Verdict: **PASS** (closes the previous PARTIAL clean-env item, with torchvision-miss documented and CPU-build caveat noted).
