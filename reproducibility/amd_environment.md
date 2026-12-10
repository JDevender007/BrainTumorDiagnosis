# AMD Developer Cloud Environment (verified 2026-12-10)

## Droplet
- Name/ID: `brain-tumor-research` / 628527192, region ATL1 (Atlanta)
- Plan: `gpu-mi300x1-192gb-devcloud` — 1× AMD Instinct MI300X (192 GB VRAM, gfx942),
  20 vCPU, 240 GB RAM, 720 GB boot NVMe (+5 TB scratch)
- Price: $1.99/GPU/hr (console "Total cost" + billing page). $100 credit ≈ 50 h.
- Image: PyTorch 2.15.0 (ROCm 10.2) on Ubuntu 24.04 — runs as Docker container
  `rocm` (image `rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0`),
  JupyterLab on :8888, project dir mounted at `/shared-docker/brain-tumor`.
- Host: Ubuntu kernel 6.8.0-149, `rocm-smi` sees "AMD Instinct MI300X VF".
- Container verified: python 3.14.4, torch 2.15.0+rocm10.2.0,
  `torch.cuda.is_available()=True` (HIP), fwd/bwd + AMP smoke OK, 191 GB VRAM reported.
- Extra pip packages installed in container: scikit-learn 1.10.0, scipy 1.18.1,
  nibabel 5.5.0, tqdm. (monai/timm/albumentations NOT installed and NOT required:
  backbones from torchvision, BraTS loader uses nibabel directly.)

## Access
- SSH key (ed25519, no passphrase): local private key at
  `C:\Users\ROG STRIX\.ssh\id_ed25519_amd_braintumor`
  (fingerprint SHA256:uJXEeH2MWJdWeIfSGXDWBvSYoDzzMMTPopfr+a3PCU4),
  public key registered in AMD console as `braintumor-devcloud-2026`.
  NEVER commit the private key (see .gitignore).
- Connect: `ssh -i ~/.ssh/id_ed25519_amd_braintumor root@134.199.194.49`
- Run code: `docker exec -w /shared-docker/brain-tumor rocm python3 -m experiments.run ...`
- Detached queue: `docker exec -d -w /shared-docker/brain-tumor rocm bash queue.sh`
  (log: `outputs/queue.log`)

## Credit governance
- Verified 2026-12-10: Available Credits $100.00, expiring ~2026-12-28.
- Credit covers GPU only; no payment method on file → droplet destroyed when
  credit is exhausted (provider notice). Shut down when idle/finished and
  pull results first. See compute/gpu_budget.json.

## ROCm-specific notes
- PyTorch HIP backend: `torch.cuda.*` APIs work unchanged (device type "cuda").
- MIOpen prints "Invalid config loaded from Perf Db" warnings on first kernels —
  harmless; subsequent epochs run at full speed.
- Do NOT `pip install torch` from the default (CUDA) index inside the container;
  the bundled ROCm build is correct. Extra deps via plain `pip install` is fine.
- Local (NVIDIA) reproduction uses the separate CUDA torch build; results may
  differ numerically at 1e-5 level across backends. Seeds/protocol identical.
