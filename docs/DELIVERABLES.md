# Deliverables - task requirement → artifact map

| # | Task requirement | Where it lives | How to run / see it |
|---|---|---|---|
| 1 | **Vision model** - layout detection & section segmentation | `src/ddr/vision/` - **fine-tuned** LayoutLMv3 token-classification (`train_layout.py`, 94.7% token acc) + segmentation + annotated image | `python -m ddr.vision.train_layout` ; `predict_sections(pdf)` ; `--annotate` → `reports/layout_demo_*.png`, `reports/layout_eval.md` |
| 2 | **Table extraction & normalization → canonical schema** | `src/ddr/ingest/parse.py`, `src/ddr/schema/models.py` | `python -m ddr.pipeline` → `data/processed/*.json` |
| 3 | **Event classification** - 2-level (Main–Sub) + 3rd domain tag from remark | `src/ddr/classify/tagger.py`, `configs/taxonomy.yaml` | tags in `operations.domain_tag`; ZMS example verified |
| 4 | **Anomaly detection** | `src/ddr/classify/anomaly.py` | `operations.is_anomaly` + `npt` table |
| 5 | **Daily summary** - FLAN-T5 + LoRA, ROUGE-L + BERTScore on 50 held-out, self-written refs | `src/ddr/summarize/` | `train.py` → `evaluate.py` → `reports/summary_eval_*.md` |
| 6 | **Time-series DB + parameter trends** | `src/ddr/timeseries/` (DuckDB) | `data/db/ddr.duckdb`; `trends.py` queries |
| 7 | **RAG QA** - aggregation / temporal / comparative | `src/ddr/rag/` (Chroma + text2SQL router) | `index.py`; `QAEngine.ask(q)` |
| 8 | **Streamlit demo** - Report Browser / Well Dashboard / QA Chat + findings board | `src/ddr/app/streamlit_app.py` (screenshots `reports/ui_*.png`) | `streamlit run src/ddr/app/streamlit_app.py` |
| 9 | **Deploy** (native, no Docker) | `scripts/setup.ps1`, `run_pipeline.ps1`, `run_app.ps1`, `run_app.sh`, `DEPLOY.md` | `.\scripts\run_app.ps1` |
| 10 | **LLM-based QA** | `src/ddr/rag/llm.py` - Ollama auto-detect (gemma3:4b), extractive fallback | answers synthesized by LLM with citations |
| 11 | **Hand-written refs** ("yourself") | `data/summarization/handwritten_refs.jsonl` (10 authored) | `python -m ddr.summarize.evaluate --handwritten` |

## Canonical schema (extraction target)
`Report` → header + depths + `operations[]` (events) + `mud` + `gas` + `gas_peaks[]`
+ `pore_pressure` + `npt[]` + `raw_sections`. See `src/ddr/schema/models.py`.

## Three-level taxonomy
- L1 Main / L2 Sub: taken from the Operations table columns.
- L3 `domain_tag`: inferred from remark free-text via rules → embedding/zero-shot
  (`configs/taxonomy.yaml`). Worked example: `interruption – other` +
  *"Troubleshot ZMS / control system"* → **`ZMS_fault`** (verified in QA retrieval).

## QA query families (all verified against the DB)
- Aggregation - *total NPT hours on 15/9-F-12*, *meters drilled on 15/9-F-14*
- Comparative - *which well had the most NPT*, *compare drilling progress across wells*
- Temporal - *what happened on 2007-08-13*, *depth over time for 15/9-F-14*
- Descriptive - *ZMS/control faults*, *stuck pipe / fishing*, *cementing ops* (vector + citations)

## Reports produced
- `reports/SYSTEM_METRICS.md` - corpus stats, tag distribution, NPT, per-well table
- `reports/summary_eval_*.{json,md}` - ROUGE-L / BERTScore (model + baseline)
- `reports/layout_demo_*.png` - annotated section segmentation
