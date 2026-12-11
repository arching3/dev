# RoadCls architecture videos: extract real structure -> set up Manim env -> render.
#
# Usage (repo root, PowerShell):
#   powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1                 # 1080p60, all scenes
#   powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1 -Quality l      # 480p15 draft
#   powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1 -Only vit_b16,swin_base -Png
#   powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1 -SkipExtract    # reuse arch/*.json
#
# Steps:
#   1. Training env (.venv, torch/timm/transformers/ultralytics) runs extract_arch.py over runs/*/best.pth
#      (-> visualizations/arch/*.json) and extract_activations.py, which passes one pothole and one normal
#      photo from images/ through every run (-> visualizations/activations/).  Skipped with -SkipExtract.
#   2. Creates .venv-manim (uv if available, else python -m venv) and installs requirements-manim.txt once.
#   3. Renders with visualizations/render.py -> media/roadcls/<quality>/<name>.mp4
param(
    [ValidateSet("l", "m", "h", "p", "k")][string]$Quality = "h",
    [string[]]$Only = @(),
    [switch]$Png,
    [switch]$SkipExtract,
    [string]$TrainPython = ".venv\Scripts\python.exe",
    [string]$BasePython = "python"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$ManimPy = Join-Path $Root ".venv-manim\Scripts\python.exe"

if (-not $SkipExtract) {
    if (-not (Test-Path $TrainPython)) { throw "Training python not found: $TrainPython (use -TrainPython or -SkipExtract)" }
    Write-Host "[1/3] Extracting structure JSON from runs/*/best.pth" -ForegroundColor Cyan
    & $TrainPython visualizations\extract_arch.py
    if ($LASTEXITCODE -ne 0) { throw "extract_arch.py failed (exit $LASTEXITCODE)" }
    Write-Host "      Passing the sample pothole/normal photos (images/) through every run" -ForegroundColor Cyan
    & $TrainPython visualizations\extract_activations.py
    if ($LASTEXITCODE -ne 0) { throw "extract_activations.py failed (exit $LASTEXITCODE)" }
} else {
    Write-Host "[1/3] Skipped extraction (using visualizations/arch/*.json)" -ForegroundColor Yellow
}

if (-not (Test-Path $ManimPy)) {
    Write-Host "[2/3] Creating .venv-manim" -ForegroundColor Cyan
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv-manim --python 3.12
        if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
        uv pip install --python $ManimPy -r visualizations\requirements-manim.txt
    } else {
        & $BasePython -m venv .venv-manim
        if ($LASTEXITCODE -ne 0) { throw "python -m venv failed" }
        & $ManimPy -m pip install -r visualizations\requirements-manim.txt
    }
    if ($LASTEXITCODE -ne 0) { throw "Installing manim failed" }
} else {
    Write-Host "[2/3] Using existing .venv-manim" -ForegroundColor Yellow
}

Write-Host "[3/3] Rendering (quality=$Quality)" -ForegroundColor Cyan
$renderArgs = @("visualizations\render.py", "-q", $Quality)
if ($Only.Count -gt 0) { $renderArgs += "--only"; $renderArgs += ($Only -join ",").Split(",") }
if ($Png) { $renderArgs += "--png" }
& $ManimPy @renderArgs
if ($LASTEXITCODE -ne 0) { throw "render.py reported failures (exit $LASTEXITCODE)" }
Write-Host "Done -> media\roadcls\" -ForegroundColor Green
