#!/usr/bin/env bash
# AMD MI300X droplet (container 'rocm' already provides torch 2.15+rocm10.2)
docker exec rocm pip install scikit-learn scipy nibabel tqdm

# Local NVIDIA workstation (separate venv, CUDA torch — do not mix with ROCm):
#   python -m venv .venv && .venv\Scripts\activate   (Windows) / source .venv/bin/activate (Linux)
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#   pip install -r requirements.txt

# Datasets (expected layout, NOT in git):
#   data/external/brisc2025/brisc2025/{classification_task,segmentation_task,manifest.csv}
#   data/raw/BraTS2024/<case>/*.nii
# Build BRISC cluster-grouped split (deterministic, seed 42):
#   python -m datasets.manifest --brisc-root data/external/brisc2025/brisc2025 --out data/splits/brisc_cluster_split.json
# Build BraTS patient-level split:
#   python -m datasets.brats --build-manifest --root data/raw/BraTS2024 --out data/splits/brats_split.json
