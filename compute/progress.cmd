@echo off
title BrainTumor - Training Progress (AMD MI300X)
echo Connecting to droplet 134.199.194.49 ...
ssh -i "%USERPROFILE%\.ssh\id_ed25519_amd_braintumor" -o BatchMode=yes -o ConnectTimeout=30 root@134.199.194.49 "rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'Total|Used'; python3 /shared-docker/brain-tumor/progress_remote.py"
echo.
echo (If SSH times out, the droplet is powered OFF - power it on in the AMD console first.)
pause
