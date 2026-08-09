$ErrorActionPreference = "Stop"
$Root = Join-Path $PSScriptRoot "..\benchmark"
New-Item -ItemType Directory -Force -Path $Root | Out-Null

$ppc = Join-Path $Root "powerpc-laptop-mobo"
if (-not (Test-Path $ppc)) {
  Write-Host "Cloning PowerPC laptop motherboard..."
  git clone --depth 1 https://gitlab.com/power-progress-community/oshw-powerpc-notebook/powerpc-laptop-mobo.git $ppc
}

$ciaa = Join-Path $Root "ciaa-Hardware"
if (-not (Test-Path $ciaa)) {
  Write-Host "Cloning CIAA Hardware..."
  git clone --depth 1 https://github.com/ciaa/Hardware.git $ciaa
}

Write-Host "`nKiCad PCB files found:"
Get-ChildItem -Path $Root -Recurse -Filter *.kicad_pcb | ForEach-Object {
  Write-Host $_.FullName
}
