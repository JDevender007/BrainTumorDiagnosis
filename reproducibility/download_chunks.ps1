# Chunked download from droplet: downloads parts (skips complete ones), reassembles, extracts.
# Usage:
#   .\download_chunks.ps1 -RemoteDir /shared-docker/brain-tumor/pullback/parts -TarName checkpoints.tar.gz -LocalDir outputs\pullback
param(
  [string]$RemoteDir = "/shared-docker/brain-tumor/pullback/parts",
  [string]$TarName = "checkpoints.tar.gz",
  [string]$LocalDir = "outputs\pullback",
  [string]$Droplet = "root@134.199.194.49",
  [string]$Key = "$env:USERPROFILE\.ssh\id_ed25519_amd_braintumor",
  [int]$StartIdx = 0,
  [int]$EndIdx = 1000000,
  [switch]$SkipAssemble
)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
$partsLocal = Join-Path $LocalDir "parts"
New-Item -ItemType Directory -Force -Path $partsLocal | Out-Null
$listing = ssh -i $Key -o BatchMode=yes -o ConnectTimeout=60 $Droplet "ls -la $RemoteDir"
$remoteParts = @()
foreach ($line in ($listing -split "`n")) {
  if ($line -match 'part_(\w+)$') {
    $name = $Matches[0]
    $size = [int64](($line -split '\s+')[4])
    $remoteParts += @{ Name = $name; Size = $size }
  }
}
Write-Host "remote parts: $($remoteParts.Count)"
$remoteParts = $remoteParts | Select-Object -Skip $StartIdx -First (($EndIdx - $StartIdx) + 1)
foreach ($p in $remoteParts) {
  $local = Join-Path $partsLocal $p.Name
  if ((Test-Path $local) -and ((Get-Item $local).Length -eq $p.Size)) {
    Write-Host "skip $($p.Name) (complete)"
    continue
  }
  Write-Host "downloading $($p.Name) ($([math]::Round($p.Size/1MB,1)) MB)..."
  scp -i $Key -o BatchMode=yes -o ConnectTimeout=60 "${Droplet}:$RemoteDir/$($p.Name)" $local
}
if ($SkipAssemble) { Write-Host "range done (skip assemble)"; return }
Write-Host "assembling..."
$tarLocal = Join-Path $LocalDir $TarName
if (Test-Path $tarLocal) { Remove-Item $tarLocal }
Get-ChildItem $partsLocal | Sort-Object Name | ForEach-Object {
  $bytes = [IO.File]::ReadAllBytes($_.FullName)
  $fs = [IO.File]::Open($tarLocal, 'Append')
  $fs.Write($bytes, 0, $bytes.Length)
  $fs.Close()
}
Write-Host "tar size: $((Get-Item $tarLocal).Length)"
Write-Host "extracting..."
python -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2]); print('extracted ok')" $tarLocal $LocalDir
Write-Host "DONE pullback -> $LocalDir"
