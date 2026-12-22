#Requires -Version 5

param(
    [string]$BuildDir  = "$env:USERPROFILE\InfiniteRoom-build",
    [string]$SourceDir = $PSScriptRoot,
    [switch]$SkipInstall,
    [switch]$Incremental,
    [switch]$Run,
    [switch]$Sweep
)

$ErrorActionPreference = "Stop"

$OrtVersion     = "1.18.1"
$OrtUrl         = "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$OrtVersion"
$OrtZip         = "$BuildDir\onnxruntime-directml-$OrtVersion.zip"
$OrtDir         = "$BuildDir\onnxruntime-directml-$OrtVersion\runtimes\win-x64\native"
$OrtInclude     = "$BuildDir\onnxruntime-directml-$OrtVersion\build\native\include"

$Vst3Install    = "C:\Program Files\Common Files\VST3"
$DesktopInstall = "$env:USERPROFILE\Desktop\Infinite Room"
$CmakeBuildDir  = "$BuildDir\cmake-build"
$ModelFile      = "$SourceDir\Resources\reverb_model_v7.onnx"

# ThirdParty dependencies (both gitignored; fetched on demand when missing).
$JuceDir        = "$SourceDir\ThirdParty\JUCE"
$JuceTag        = "8.0.12"
$JuceUrl        = "https://github.com/juce-framework/JUCE"
$R8brainDir     = "$SourceDir\ThirdParty\r8brain"
$R8brainCommit  = "5c44bebe9c477d47b1dc7037fcaae2794ff2b4e1"   # R8B_VERSION "7.1"; the repo has no 7.x tags, so pin the commit
$R8brainUrl     = "https://github.com/avaneev/r8brain-free-src"

function Write-Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "    OK: $msg"    -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "    WARN: $msg"  -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "    ERROR: $msg" -ForegroundColor Red; exit 1 }

# Clone a gitignored ThirdParty dependency at a pinned tag when it is not already present.
function Ensure-Repo($path, $url, $tag, $sentinel, $name) {
    if (Test-Path (Join-Path $path $sentinel)) {
        Write-OK "$name present"
        return
    }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Err "$name missing at $path and git is not on PATH to fetch it. Install git, or clone $url ($tag) into $path manually."
    }
    Write-Step "Fetching $name ($tag)"
    New-Item -ItemType Directory -Force -Path (Split-Path $path -Parent) | Out-Null
    if ($tag.Length -eq 40) {
        # a commit hash: clone, then check it out
        git clone $url $path
        if ($LASTEXITCODE -ne 0) { Write-Err "Failed to fetch $name from $url" }
        git -C $path checkout --quiet $tag
        if ($LASTEXITCODE -ne 0) { Write-Err "Commit $tag not found in $url" }
    } else {
        git clone --depth 1 --branch $tag $url $path
        if ($LASTEXITCODE -ne 0) { Write-Err "Failed to fetch $name ($tag) from $url" }
    }
    Write-OK "$name fetched to $path"
}

# Copy a whole folder to a destination, tolerating a lack of rights by printing an elevated
# robocopy command instead of aborting the script. Returns $true on success.
function Install-Folder($src, $dest, $name) {
    try {
        if (Test-Path $dest) { Remove-Item -Recurse -Force $dest -ErrorAction Stop }
        New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
        Copy-Item $src -Destination $dest -Recurse -Force -ErrorAction Stop
        Write-OK "$name installed to $dest"
        return $true
    }
    catch {
        Write-Warn "Could not write $name to $dest ($($_.Exception.Message))."
        Write-Host "    Run this from an elevated (Administrator) prompt to finish:" -ForegroundColor Yellow
        Write-Host "        robocopy `"$src`" `"$dest`" /MIR /NFL /NDL /NJH /NJS" -ForegroundColor Yellow
        return $false
    }
}

# ── Kill running standalone to release file locks ────────────────────────────
$proc = Get-Process -Name "Infinite Room" -ErrorAction SilentlyContinue
if ($proc) {
    Write-Step "Stopping running Infinite Room standalone"
    Stop-Process -Name "Infinite Room" -Force
    Start-Sleep -Milliseconds 500
    Write-OK "Stopped"
}

# ── Loud warning if the model is absent (build still proceeds; fallback reverb) ─
if (-not (Test-Path $ModelFile)) {
    Write-Host ""
    Write-Host "  ***************************************************************" -ForegroundColor Yellow
    Write-Host "  *  MODEL NOT FOUND                                            *" -ForegroundColor Yellow
    Write-Host "  *  $ModelFile" -ForegroundColor Yellow
    Write-Host "  *  Binaries will be built WITHOUT the neural model and will   *" -ForegroundColor Yellow
    Write-Host "  *  run the fallback reverb. Place reverb_model_v7.onnx there  *" -ForegroundColor Yellow
    Write-Host "  *  and rebuild for the real engine.                           *" -ForegroundColor Yellow
    Write-Host "  ***************************************************************" -ForegroundColor Yellow
    Write-Host ""
}

Write-Step "Checking prerequisites"
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Write-Err "cmake not found" }
Write-OK "cmake found"

Write-Step "Setting up build directory: $BuildDir"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

Write-Step "Checking ThirdParty dependencies"
Ensure-Repo $JuceDir    $JuceUrl    $JuceTag    "CMakeLists.txt" "JUCE $JuceTag"
Ensure-Repo $R8brainDir $R8brainUrl $R8brainCommit "r8bbase.h"   "r8brain 7.1"

Write-Step "Downloading ONNX Runtime $OrtVersion"
if (-not (Test-Path $OrtDir)) {
    if (-not (Test-Path $OrtZip)) {
        Invoke-WebRequest -Uri $OrtUrl -OutFile $OrtZip
    }
    Expand-Archive -Path $OrtZip -DestinationPath "$BuildDir\onnxruntime-directml-$OrtVersion" -Force
}
Write-OK "ONNX Runtime ready"

# ── CMake configure (only when not incremental) ──────────────────────────────
if (-not $Incremental) {
    Write-Step "Configuring CMake"
    if (-not (Test-Path $CmakeBuildDir)) { New-Item -ItemType Directory -Force -Path $CmakeBuildDir | Out-Null }
    Push-Location $CmakeBuildDir
    try {
        cmake $SourceDir -DCMAKE_BUILD_TYPE=Release `
            -DINFINITE_ROOM_BUILD_TOOLS=ON `
            -DORT_DIR="$OrtDir" -DORT_INCLUDE_DIR="$OrtInclude"
        if ($LASTEXITCODE -ne 0) { Write-Err "CMake configuration failed" }
    }
    finally { Pop-Location }
    Write-OK "CMake configured"
} else {
    Write-Step "Incremental build - skipping CMake configure"
    if (-not (Test-Path $CmakeBuildDir)) { Write-Err "Build dir not found - run without -Incremental first" }
}

# ── Build ────────────────────────────────────────────────────────────────────
Write-Step "Building"
Push-Location $CmakeBuildDir
try {
    cmake --build . --config Release --parallel
    if ($LASTEXITCODE -ne 0) { Write-Err "Build failed" }
}
finally { Pop-Location }
Write-OK "Build complete"

$artefacts     = "$CmakeBuildDir\InfiniteRoom_artefacts\Release"
$standaloneDir = "$artefacts\Standalone"
$standaloneExe = Get-ChildItem "$standaloneDir\*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
$vst3Folder    = Get-ChildItem "$artefacts\VST3\*.vst3" -ErrorAction SilentlyContinue | Select-Object -First 1
$renderExe     = "$CmakeBuildDir\InfiniteRoomRender_artefacts\Release\InfiniteRoomRender.exe"

if ($standaloneExe) { Write-Host ""; Write-Host "Standalone: $($standaloneExe.FullName)" }
if ($vst3Folder)    { Write-Host "VST3: $($vst3Folder.FullName)" }

# ── Acceptance sweep ─────────────────────────────────────────────────────────
if ($Sweep) {
    Write-Step "Running acceptance sweep"
    if (-not (Test-Path $renderExe)) {
        Write-Err "Render tool not found at $renderExe (was it built with -DINFINITE_ROOM_BUILD_TOOLS=ON?)"
    }
    $sweepOut = "$BuildDir\sweep"
    New-Item -ItemType Directory -Force -Path $sweepOut | Out-Null
    & $renderExe --sweep --out-dir $sweepOut --json "$sweepOut\sweep.json"
    $sweepCode = $LASTEXITCODE
    if ($sweepCode -ne 0) { Write-Err "Acceptance sweep FAILED (exit $sweepCode). See $sweepOut\sweep.json" }
    Write-OK "Acceptance sweep passed"
}

# ── Install ──────────────────────────────────────────────────────────────────
if (-not $SkipInstall) {
    Write-Step "Installing"
    if ($vst3Folder) {
        # Whole bundle folder (Contents/Resources holds the model, Contents/x86_64-win holds the DLL).
        Install-Folder $vst3Folder.FullName "$Vst3Install\$($vst3Folder.Name)" "VST3 bundle" | Out-Null
    }
    if (Test-Path $standaloneDir) {
        # Whole Standalone folder: exe + onnxruntime.dll + model.
        Install-Folder $standaloneDir $DesktopInstall "Standalone" | Out-Null
    }
}

# ── Auto-launch standalone ───────────────────────────────────────────────────
if ($Run -and $standaloneExe) {
    Write-Step "Launching standalone"
    Start-Process -FilePath $standaloneExe.FullName -WorkingDirectory $standaloneExe.DirectoryName
    Write-OK "Running"
}

Write-Host ""
Write-Host "DONE! Artifacts in: $artefacts" -ForegroundColor Green
