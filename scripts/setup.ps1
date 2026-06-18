# DDR AI — one-time setup (Windows / PowerShell)
# Creates the virtualenv and installs all dependencies.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..." -ForegroundColor Cyan
    & "C:\Program Files\Python311\python.exe" -m venv .venv
}

Write-Host "Installing dependencies (this can take a few minutes) ..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host "Setup complete. Next: scripts\run_pipeline.ps1 then scripts\run_app.ps1" -ForegroundColor Green
