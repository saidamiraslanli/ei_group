# DDR AI — launch the Streamlit demo (Windows / PowerShell)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "src"

# Optional LLM for the QA tab: auto-detects a running Ollama model.
# Pin one explicitly (recommended) or set DDR_LLM=off for extractive-only QA.
if (-not $env:DDR_OLLAMA_MODEL) { $env:DDR_OLLAMA_MODEL = "gemma3:4b" }

Write-Host "Starting DDR AI on http://localhost:8501 (Ctrl+C to stop)" -ForegroundColor Green
& ".\.venv\Scripts\python.exe" -m streamlit run src/ddr/app/streamlit_app.py --server.port 8501
