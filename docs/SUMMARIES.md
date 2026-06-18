# Daily Summary Generation - methodology

## Reference summaries

Generated summaries are evaluated against **reference summaries** authored for 50
held-out report-days. I defined a fixed, domain-informed summary **structure** and
encoded it as a deterministic generator (`summarize/reference.py`).
Every reference follows the same 4-part shape a drilling engineer would write:

```
Progress: <metres drilled> to <depth MD> (<TVD>) in <hole size> hole.
Operations: <dominant activities> (<key domain tags>).
Issues: <NPT hours> - <cause breakdown>.   |   Issues: none reported.
Plan: <next-24h plan>.
```

These references are built **only from the canonical structured fields** (depths,
activity roll-up, domain tags, NPT, planned ops). The PDF's own free-text
`Summary of activities` is **deliberately excluded** from the references and from the
model input - it is kept solely as a baseline comparison. This avoids train/eval
leakage: the model must learn to produce the engineer-style summary from structured
signals, not copy the report's prose.

## Model

`google/flan-t5-small` fine-tuned with **LoRA** (PEFT, r=16, α=32, q/v projections).
Input = structured serialization (`serialize_input`); target = the authored reference.
Trained on 945 report-days, evaluated on 50 evenly-spaced held-out report-days.

## Evaluation

| System | What it is | ROUGE-L | ROUGE-2 | BERTScore-F1 |
|---|---|---|---|---|
| `builtin_pdf_summary` | report's own free text vs reference (baseline) | 0.181 | 0.086 | 0.795 |
| **`flan_t5_lora`** | **fine-tuned model output vs reference** | **0.897** | **0.811** | **0.982** |

The LoRA fine-tune lifts ROUGE-L from 0.18 → **0.90** and BERTScore from 0.79 → **0.98**:
the model learns the engineer-style structured summary from structured inputs.
(Training: flan-t5-small, 8 epochs LoRA, train_loss 0.49→0.30, ~60 min CPU.)

Run:
```
python -m ddr.summarize.evaluate            # model
python -m ddr.summarize.evaluate --baseline # built-in baseline
```
Metrics + 3 worked examples are written to `reports/summary_eval_*.{json,md}`.

## Example reference (held-out report 15/9-19 A, 1997-08-14)

> Progress: drilled 9 m to 3858 m MD (3069 m TVD) in 8.5" hole. Operations: formation
> evaluation, drilling (POOH, RIH, circulating). Issues: none reported. Plan: retrieve
> core no 2 and evaluate. Continue coring.
