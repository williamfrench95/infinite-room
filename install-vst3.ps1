# Infinite Room VST3 - Install Script
# Copies the built VST3 bundle (with its bundled model + onnxruntime.dll) to the
# system VST3 folder. Run after building.

param(
    [string]$BuildDir = "$env:USERPROFILE\InfiniteRoom-build\cmake-build\InfiniteRoom_artefacts\Release\VST3",
    [string]$Vst3Dir  = "C:\Program Files\Common Files\VST3"
)

$ErrorActionPreference = "Stop"

Write-Host "==> Installing Infinite Room VST3" -ForegroundColor Cyan

if (-not (Test-Path $BuildDir)) {
    Write-Host "    ERROR: Build not found at $BuildDir" -ForegroundColor Red
    Write-Host "    Run build_windows.ps1 first (or pass -BuildDir)." -ForegroundColor Yellow
    exit 1
}

$vst3Folder = Get-ChildItem $BuildDir -Filter "*.vst3" -Directory | Select-Object -First 1
if (-not $vst3Folder) {
    Write-Host "    ERROR: No .vst3 folder found in $BuildDir" -ForegroundColor Red
    exit 1
}
Write-Host "    Found: $($vst3Folder.Name)"

# Verify the bundle actually carries the runtime pieces before installing.
$modelInBundle = Join-Path $vst3Folder.FullName "Contents\Resources\reverb_model_v7.onnx"
$dllInBundle   = Join-Path $vst3Folder.FullName "Contents\x86_64-win\onnxruntime.dll"
$missing = @()
if (-not (Test-Path $modelInBundle)) { $missing += "Contents\Resources\reverb_model_v7.onnx" }
if (-not (Test-Path $dllInBundle))   { $missing += "Contents\x86_64-win\onnxruntime.dll" }
if ($missing.Count -gt 0) {
    Write-Host "    ERROR: Incomplete bundle - missing:" -ForegroundColor Red
    foreach ($m in $missing) { Write-Host "        $m" -ForegroundColor Red }
    Write-Host "    Rebuild with build_windows.ps1 (the post-build step bundles these)." -ForegroundColor Yellow
    exit 1
}
Write-Host "    Bundle carries model + onnxruntime.dll" -ForegroundColor Green

$dest = Join-Path $Vst3Dir $vst3Folder.Name
Write-Host "    Copying to $dest ..."
try {
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest -ErrorAction Stop }
    if (-not (Test-Path $Vst3Dir)) { New-Item -ItemType Directory -Path $Vst3Dir -Force | Out-Null }
    Copy-Item $vst3Folder.FullName -Destination $Vst3Dir -Recurse -Force -ErrorAction Stop
}
catch {
    Write-Host "    WARN: Could not write to $Vst3Dir ($($_.Exception.Message))." -ForegroundColor Yellow
    Write-Host "    Run this from an elevated (Administrator) prompt to finish:" -ForegroundColor Yellow
    Write-Host "        robocopy `"$($vst3Folder.FullName)`" `"$dest`" /MIR /NFL /NDL /NJH /NJS" -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "==> DONE! Installed to: $dest" -ForegroundColor Green
Write-Host ""
Write-Host "Restart your DAW to see the plugin." -ForegroundColor Yellow
