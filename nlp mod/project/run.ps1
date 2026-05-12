Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

# Avoid OpenBLAS/MKL thread explosions on Windows
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
  Write-Host "Creating venv..." -ForegroundColor Cyan
  python -m venv .venv
}

Write-Host "Installing/updating dependencies..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install --upgrade pip | Out-Null
.\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "Starting server on http://127.0.0.1:8000" -ForegroundColor Green
.\.venv\Scripts\python.exe -m app.main

