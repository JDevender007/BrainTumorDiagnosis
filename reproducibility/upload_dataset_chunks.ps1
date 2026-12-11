# Chunked dataset upload to AMD droplet (proven path for BRISC, 2026-12-10).
# Splits a tar into 20 MB parts, uploads each with scp (survives restarts:
# already-uploaded parts are skipped on re-run), reassembles + extracts remotely.
# Usage:
#   .\upload_dataset_chunks.ps1 -TarPath C:\temp\brats_subset.tar -RemoteDir /shared-docker/brain-tumor/data/raw/BraTS2024
param(
  [Parameter(Mandatory=$true)][string]$TarPath,
  [Parameter(Mandatory=$true)][string]$RemoteDir,
  [string]$Droplet = "root@134.199.194.49",
  [string]$Key = "$env:USERPROFILE\.ssh\id_ed25519_amd_braintumor"
)
$ErrorActionPreference = "Stop"
$partsDir = Join-Path ([IO.Path]::GetTempPath()) "upload_parts"
New-Item -ItemType Directory -Force -Path $partsDir | Out-Null
Write-Host "Splitting $TarPath into 20MB parts..."
python -c "import pathlib,sys; src=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); data=src.read_bytes(); chunk=20*1024*1024; [ (out/f'part{i//chunk:02d}').write_bytes(data[i:i+chunk]) for i in range(0,len(data),chunk) ]; print('parts:', (len(data)+chunk-1)//chunk)" $TarPath $partsDir
ssh -i $Key -o BatchMode=yes $Droplet "mkdir -p /shared-docker/brain-tumor/parts $RemoteDir"
Get-ChildItem $partsDir | Sort-Object Name | ForEach-Object {
  $n = $_.Name
  $remoteSize = ssh -i $Key -o BatchMode=yes $Droplet "stat -c%s /shared-docker/brain-tumor/parts/$n 2>/dev/null"
  if ($null -ne $remoteSize -and $remoteSize.Trim() -eq "$($_.Length)") { Write-Host "skip $n (already complete)"; return }
  scp -i $Key -o BatchMode=yes $_.FullName "${Droplet}:/shared-docker/brain-tumor/parts/$n"
  Write-Host "uploaded $n"
}
ssh -i $Key -o BatchMode=yes $Droplet "cat /shared-docker/brain-tumor/parts/part* > /shared-docker/brain-tumor/upload.tar && cd $RemoteDir && tar -xf /shared-docker/brain-tumor/upload.tar && find . -type f | wc -l && rm -rf /shared-docker/brain-tumor/parts /shared-docker/brain-tumor/upload.tar"
Write-Host "Done. Verify file count locally vs remote above."
