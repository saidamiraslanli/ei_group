# DDR AI — build everything from the 1000 PDFs (Windows / PowerShell)
# Parses PDFs -> canonical JSON + DuckDB, builds vector index, trains models, evaluates.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "src"
$py = ".\.venv\Scripts\python.exe"

Write-Host "[1/6] Ingest + extract + classify + anomaly + time-series ..." -ForegroundColor Cyan
& $py -m ddr.pipeline

Write-Host "[2/6] Build RAG vector index ..." -ForegroundColor Cyan
& $py -m ddr.rag.index

Write-Host "[3/6] Summarization dataset (50-day held-out) ..." -ForegroundColor Cyan
& $py -m ddr.summarize.dataset

Write-Host "[4/6] Fine-tune FLAN-T5 LoRA summarizer ..." -ForegroundColor Cyan
& $py -m ddr.summarize.train --base google/flan-t5-small --epochs 8

Write-Host "[5/6] Fine-tune LayoutLMv3 section model ..." -ForegroundColor Cyan
& $py -m ddr.vision.train_layout --pages 50 --epochs 3

Write-Host "[6/6] Evaluate + metrics ..." -ForegroundColor Cyan
& $py -m ddr.summarize.evaluate
& $py -m ddr.summarize.evaluate --baseline
& $py -m ddr.summarize.evaluate --handwritten
& $py -m ddr.report_metrics

Write-Host "Done. Launch the demo with scripts\run_app.ps1" -ForegroundColor Green
