# Build ner_model.tflite on Windows for the Flutter app.
#
# TensorFlow needs Python 3.9–3.12 (not 3.13+ yet). If `python` is 3.13+,
# install Python 3.12 from python.org, then this script will try: py -3.12
#
# Run:
#   cd E:\card_scanner\appsales
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
#   .\setup_windows.ps1

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
Set-Location $here

function Test-WindowsVenv {
    return (Test-Path "venv\Scripts\python.exe")
}

function Test-LinuxVenvLayout {
    return (Test-Path "venv\bin") -and -not (Test-Path "venv\Scripts\python.exe")
}

function Get-PythonForVenv {
    # Prefer py launcher with 3.12, then 3.11
    $candidates = @(
        @{ Cmd = "py"; Args = @("-3.12") },
        @{ Cmd = "py"; Args = @("-3.11") },
        @{ Cmd = "python"; Args = @() }
    )
    foreach ($c in $candidates) {
        $exe = Get-Command $c.Cmd -ErrorAction SilentlyContinue
        if (-not $exe) { continue }
        try {
            if ($c.Args.Count -gt 0) {
                $ver = & $c.Cmd $c.Args[0] --version 2>&1
            } else {
                $ver = & $c.Cmd --version 2>&1
            }
            if ($ver -match "Python (\d+)\.(\d+)") {
                $maj = [int]$Matches[1]
                $min = [int]$Matches[2]
                if ($maj -eq 3 -and $min -ge 9 -and $min -le 12) {
                    return @{ Cmd = $c.Cmd; Args = $c.Args; Version = $ver }
                }
            }
        } catch { }
    }
    return $null
}

Write-Host "=== Appsales: Windows model build ===" -ForegroundColor Cyan

$chosen = Get-PythonForVenv
if (-not $chosen) {
    Write-Host "ERROR: Need Python 3.9–3.12 for TensorFlow." -ForegroundColor Red
    Write-Host "       Your default Python may be 3.13+. Install Python 3.12 from:" -ForegroundColor Yellow
    Write-Host "       https://www.python.org/downloads/release/python-3129/" -ForegroundColor Yellow
    Write-Host "       Enable 'Add to PATH' and also install the py launcher." -ForegroundColor Yellow
    Write-Host "       Then run:  py -3.12 --version" -ForegroundColor Yellow
    exit 1
}

Write-Host "Using: $($chosen.Version)  ($($chosen.Cmd) $($chosen.Args -join ' '))" -ForegroundColor Green

if (Test-LinuxVenvLayout) {
    Write-Host "Removing incompatible Linux venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "venv"
}

# Recreate venv if missing or wrong python
$needNewVenv = -not (Test-WindowsVenv)
if (Test-WindowsVenv) {
    $v = & "venv\Scripts\python.exe" --version 2>&1
    if ($v -notmatch "Python 3\.(9|1[0-2])\.") {
        Write-Host "Existing venv uses unsupported Python ($v). Recreating..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force "venv"
        $needNewVenv = $true
    }
}

if ($needNewVenv) {
    Write-Host "Creating Windows venv with supported Python..." -ForegroundColor Green
    if ($chosen.Args.Count -gt 0) {
        & $chosen.Cmd $chosen.Args[0] -m venv venv
    } else {
        & $chosen.Cmd -m venv venv
    }
}

$pythonExe = Join-Path $here "venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "ERROR: venv\Scripts\python.exe missing." -ForegroundColor Red
    exit 1
}

Write-Host "Upgrading pip and installing dependencies (may take several minutes)..." -ForegroundColor Green
& $pythonExe -m pip install --upgrade pip
& $pythonExe -m pip install tensorflow transformers scikit-learn pandas numpy

Write-Host "Running convert_model.py..." -ForegroundColor Green
& $pythonExe convert_model.py

$tflite = Join-Path $here "assets\ner_model.tflite"
if (-not (Test-Path $tflite)) {
    Write-Host "ERROR: assets\ner_model.tflite was not created." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "SUCCESS: $tflite" -ForegroundColor Green
Write-Host ""
Write-Host "Next: add to project root pubspec.yaml under flutter: assets:" -ForegroundColor Cyan
Write-Host "  - appsales/assets/ner_model.tflite" -ForegroundColor White
Write-Host "Then: flutter pub get  (and full app restart)" -ForegroundColor White
