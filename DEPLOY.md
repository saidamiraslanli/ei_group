# Deploy - DDR AI (native, no Docker)

The system runs as a plain Python app: a Streamlit front-end over local artifacts
(DuckDB, Chroma index, the two fine-tuned models). No containers, no cloud services
required. An LLM is optional (local Ollama).

---

## 1. Prerequisites

- **Python 3.11**
- ~3 GB disk for model weights + index
- *(optional)* **Ollama** for LLM-phrased QA answers - without it, QA still works
  exactly via text-to-SQL + extractive retrieval

---

## 2. One-time setup

**Windows (PowerShell):**
```powershell
cd path\to\ei_group
.\scripts\setup.ps1            # creates .venv, installs requirements.txt
```

**Linux / macOS:**
```bash
cd /path/to/ei_group
python3.11 -m venv .venv
. .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
```

---

## 3. Build artifacts (once, ~70 min on CPU)

Parses the 1000 PDFs and trains both models. Skip steps you don't need.

**Windows:**
```powershell
.\scripts\run_pipeline.ps1
```

**Manual / Linux equivalent:**
```bash
export PYTHONPATH=src
python -m ddr.pipeline                 # PDFs -> data/processed/*.json + data/db/ddr.duckdb
python -m ddr.rag.index                # Chroma vector index
python -m ddr.summarize.dataset        # 50-day held-out split
python -m ddr.summarize.train --base google/flan-t5-small --epochs 8
python -m ddr.vision.train_layout --pages 50 --epochs 3
python -m ddr.summarize.evaluate ; python -m ddr.report_metrics
```

Produced artifacts:
```
data/db/ddr.duckdb            structured store (reports, operations, npt, timeseries)
data/db/chroma/               RAG vector index
models/flan_t5_lora/          summarizer LoRA adapter
models/layoutlmv3_sections/   fine-tuned layout model
reports/                      eval tables + metrics + UI screenshots
```

---

## 4. Run the demo

**Windows:**
```powershell
.\scripts\run_app.ps1
```
**Linux / macOS:**
```bash
./scripts/run_app.sh
```
Open **http://localhost:8501**. To expose on a LAN/server, the app already binds
`0.0.0.0:8501` in `run_app.sh`; put it behind nginx/Caddy for TLS if public.

---

## 5. LLM backend (optional)

```powershell
ollama pull gemma3:4b      # any instruct model; QA auto-detects the first healthy one
```
- Pin a model: `$env:DDR_OLLAMA_MODEL = "gemma3:4b"`
- Force extractive-only (no LLM): `$env:DDR_LLM = "off"`
- Remote Ollama: `$env:OLLAMA_HOST = "http://<host>:11434"`

The QA engine probes Ollama, skips any model whose runner crashes, and falls back to
deterministic text-to-SQL + extractive answers if no LLM is reachable - so the demo
never hard-fails on the LLM.

---

## 6. Run as a background service (optional)

**Windows** - run hidden at logon via Task Scheduler:
```powershell
schtasks /create /tn "DDR-AI" /tr "powershell -WindowStyle Hidden -File `"C:\path\to\ei_group\scripts\run_app.ps1`"" /sc onlogon
```

**Linux** - systemd unit `/etc/systemd/system/ddr-ai.service`:
```ini
[Unit]
Description=DDR AI Streamlit demo
After=network.target
[Service]
WorkingDirectory=/path/to/ei_group
ExecStart=/path/to/ei_group/scripts/run_app.sh
Restart=on-failure
[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl enable --now ddr-ai
```

---

## 7. Smoke test the deployment

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe tests\test_pipeline.py        # 3/3 should pass
.\.venv\Scripts\python.exe -m ddr.report_metrics         # prints corpus stats
```
