# DDR AI - Daily Drilling Report Intelligence

End-to-end system that **reads, understands, and summarizes** technical Daily Drilling
Reports (DDRs), detecting anomalies, patterns, and trends - combining document-level
layout/vision with domain-specific NLP, a time-series store, a RAG QA engine, and a
Streamlit demo.

Dataset: **1000 Volve field DDR PDFs** (14 wellbores, 1992–2016), digital text-layer PDFs.

## Results at a glance

| Capability | Result |
|---|---|
| Ingest / extraction | 1000/1000 PDFs, **0 errors**, 10,983 events |
| Event tagging (3-level) | 78% domain-tagged; ZMS-from-remark inference verified |
| Anomaly + NPT detection | 2,642 anomalies; NPT by cause |
| **Summary** (FLAN-T5 LoRA) | **ROUGE-L 0.897 · ROUGE-2 0.811 · BERTScore 0.982** (baseline 0.18 / 0.79); vs hand-written refs BERTScore 0.83 |
| **Vision** (LayoutLMv3 fine-tune) | section token-classification, **held-out token accuracy 94.7%** |
| Time-series | gas (C1 ppm) / mud / pore-pressure trends in DuckDB |
| RAG QA | aggregation + temporal + comparative (text-to-SQL) + descriptive (vector), LLM-synthesized via Ollama |
| Demo | Streamlit 3-tab app (screenshots in `reports/ui_*.png`) |
| Deploy | native (venv + Streamlit); scripts in `scripts/`, see `DEPLOY.md` |

---

## Architecture

```
PDF ─► ingest/ ─► schema (canonical) ─► classify/ ─► timeseries/ (DuckDB)
        │             │                    │              │
     layout       Pydantic            3-level tags    trends/anomaly
   (vision/)     extraction          + anomaly                │
                                                              ▼
                          summarize/ (FLAN-T5 LoRA)     rag/ (vector + text2SQL)
                                   │                          │
                                   └──────────► app/ (Streamlit demo) ◄──────────┘
```

| Module | Phase | Does |
|---|---|---|
| `ddr.ingest` | 1 | load PDF, clean text (de-double bold, fix encoding), `extract_tables`, parse → `Report` |
| `ddr.vision` | 1 | LayoutLMv3 page encoding + canonical **section segmentation** + annotated page image |
| `ddr.schema` | 2 | Pydantic canonical schema |
| `ddr.classify` | 3 | 3-level event tags (rule → embedding/zero-shot), anomaly + NPT detection |
| `ddr.summarize` | 4 | authored reference summaries, **FLAN-T5 + LoRA** fine-tune, ROUGE-L / BERTScore eval |
| `ddr.timeseries` | 5 | DuckDB store + parameter trend queries |
| `ddr.rag` | 6 | vector index (Chroma) + query router + **text-to-SQL** for aggregation/temporal/comparative |
| `ddr.app` | 7 | Streamlit: Report Browser, Well Dashboard, QA Chat |

---

## Setup

```powershell
# from repo root (Windows / PowerShell)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

`torch`, `transformers`, `chromadb`, `streamlit` are only needed for the phase that
uses them - the ingest/extract/DB pipeline runs on the light deps alone.

---

## Run the pipeline

```powershell
# Phase 1–3 + 5: parse all 1000 PDFs -> data/processed/*.json + data/db/ddr.duckdb
python -m ddr.pipeline                      # rules-only tagging (fast)
python -m ddr.pipeline --semantic embedding # + semantic tag fallback
python -m ddr.pipeline --limit 50           # quick subset

# Phase 4: summarization dataset + LoRA fine-tune + eval
python -m ddr.summarize.dataset             # build train/heldout (50-day held-out)
python -m ddr.summarize.train --base google/flan-t5-small --epochs 8
python -m ddr.summarize.evaluate              # ROUGE-L + BERTScore (model vs my refs)
python -m ddr.summarize.evaluate --baseline   # built-in PDF summary baseline
python -m ddr.summarize.evaluate --handwritten # model vs hand-written refs

# Phase 6: build the RAG vector index
python -m ddr.rag.index

# Phase 1 vision: segmentation demo + LayoutLMv3 encode
python -m ddr.vision.layout_model "Volve_DDRs/PDF_version_1000/15_9_F_12_2007_08_13.pdf" --annotate --layoutlmv3
# Phase 1 vision: FINE-TUNE LayoutLMv3 to label the canonical sections
python -m ddr.vision.train_layout --pages 50 --epochs 3   # -> models/layoutlmv3_sections/

# system metrics report
python -m ddr.report_metrics
```

## LLM for QA (optional but recommended)

The QA engine auto-detects a running **Ollama** model (first healthy model; skips ones
that crash). Tested with `gemma3:4b`:
```powershell
ollama pull gemma3:4b      # then just run the app - auto-detected
```
No LLM running → QA stays exact via text-to-SQL + extractive retrieval. Force off with
`$env:DDR_LLM="off"`; pin a model with `$env:DDR_OLLAMA_MODEL="gemma3:4b"`.

## Deploy (native - no Docker)

```powershell
.\scripts\setup.ps1          # one-time: venv + deps
.\scripts\run_pipeline.ps1   # build artifacts + train + eval (~70 min CPU, once)
.\scripts\run_app.ps1        # serve on http://localhost:8501
```
Linux/macOS: `scripts/run_app.sh` (binds `0.0.0.0:8501`). Full guide, incl. running as
a Windows Task / systemd service: **[DEPLOY.md](DEPLOY.md)**.

## Run the demo

```powershell
streamlit run src/ddr/app/streamlit_app.py
```

- **Report Browser** - select/upload a DDR; source PDF beside extracted sections; anomaly rows highlighted.
- **Well Dashboard** - depth-vs-day, fluid trends, C1 gas heatmap (depth × day), NPT pie by cause.
- **QA Chat** - multi-turn chat, source-citation panel, pin answers to a findings board.

---

## Event taxonomy (3 levels)

Level 1 (Main) and Level 2 (Sub) come from the DDR Operations table. Level 3
(`domain_tag`) is inferred from the free-text remark - see `configs/taxonomy.yaml`.
Example: `interruption – other` + remark *"Troubleshot ZMS / control system"* → `ZMS_fault`.

## QA query types

- **Aggregation** - *"total NPT hours on 15/9-F-12"*, *"how many meters drilled"*
- **Temporal** - *"what happened on 2007-08-13"*, *"depth over time for 15/9-F-14"*
- **Comparative** - *"which well had the most NPT"*, *"compare drilling progress across wells"*

Structured queries are answered exactly via text-to-SQL over DuckDB; descriptive
questions via vector retrieval. An LLM (Ollama, if running) phrases the final answer;
otherwise an extractive answer is returned. Set `DDR_LLM=off` to force extractive.

---

## Optional / pluggable

- **LLM**: Ollama at `localhost:11434` (`DDR_OLLAMA_MODEL`, default `mistral`). No LLM → extractive QA.
- **Semantic tagging**: `--semantic embedding|zero_shot`. Default rules-only.
- **Vision fine-tune**: section-labelled word/box tuples from `ddr.vision` are LayoutLMv3
  token-classification ready; rules already segment the uniform Volve template well, so
  fine-tuning is optional.
