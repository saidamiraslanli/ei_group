"""Evaluate generated summaries vs references with ROUGE-L and BERTScore.

    python -m ddr.summarize.evaluate            # model vs reference on 50 held-out
    python -m ddr.summarize.evaluate --baseline # built-in PDF summary vs reference

Writes reports/summary_eval.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..common import ensure_dir, resolve


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(use_model: bool = True, baseline: bool = False, handwritten: bool = False):
    import evaluate as hf_evaluate

    from ..schema import Report
    from .infer import summarize

    data_dir = resolve("processed").parent / "summarization"

    if handwritten:
        # model output vs my hand-written references (literal "written by yourself")
        hw = _load_jsonl(data_dir / "handwritten_refs.jsonl")
        processed = resolve("processed")
        refs = [h["handwritten"] for h in hw]
        preds = []
        for h in hw:
            rpt = Report.model_validate_json(
                (processed / Path(h["source_file"]).with_suffix(".json").name).read_text(encoding="utf-8"))
            preds.append(summarize(rpt, use_model=use_model))
        system = "flan_t5_lora_vs_handwritten"
        rouge = hf_evaluate.load("rouge")
        rouge_res = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
        bertscore = hf_evaluate.load("bertscore")
        bs = bertscore.compute(predictions=preds, references=refs, lang="en",
                               model_type="distilbert-base-uncased")
        metrics = {"system": system, "n": len(refs),
                   "rougeL": round(float(rouge_res["rougeL"]), 4),
                   "rouge1": round(float(rouge_res["rouge1"]), 4),
                   "bertscore_f1": round(sum(bs["f1"]) / len(bs["f1"]), 4)}
        out = ensure_dir(resolve("reports"))
        (out / f"summary_eval_{system}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        for h, p in list(zip(hw, preds))[:3]:
            print("\n---", h["source_file"]); print("HAND:", h["handwritten"][:200]); print("PRED:", p[:200])
        return metrics

    heldout = _load_jsonl(data_dir / "heldout.jsonl")
    refs = [h["reference"] for h in heldout]

    if baseline:
        preds = [h["builtin_summary"] or "(none)" for h in heldout]
        system = "builtin_pdf_summary"
    else:
        processed = resolve("processed")
        preds = []
        for h in heldout:
            rpt = Report.model_validate_json(
                (processed / Path(h["source_file"]).with_suffix(".json").name).read_text(encoding="utf-8"))
            preds.append(summarize(rpt, use_model=use_model))
        system = "flan_t5_lora" if use_model else "template"

    rouge = hf_evaluate.load("rouge")
    rouge_res = rouge.compute(predictions=preds, references=refs, use_stemmer=True)

    bertscore = hf_evaluate.load("bertscore")
    bs = bertscore.compute(predictions=preds, references=refs, lang="en",
                           model_type="distilbert-base-uncased")
    bs_f1 = sum(bs["f1"]) / len(bs["f1"])

    metrics = {
        "system": system, "n": len(refs),
        "rougeL": round(float(rouge_res["rougeL"]), 4),
        "rouge1": round(float(rouge_res["rouge1"]), 4),
        "rouge2": round(float(rouge_res["rouge2"]), 4),
        "bertscore_f1": round(float(bs_f1), 4),
    }

    out = ensure_dir(resolve("reports"))
    (out / f"summary_eval_{system}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    md = (f"# Summary evaluation — {system}\n\n"
          f"Held-out reports: {metrics['n']}\n\n"
          f"| Metric | Score |\n|---|---|\n"
          f"| ROUGE-L | {metrics['rougeL']} |\n"
          f"| ROUGE-1 | {metrics['rouge1']} |\n"
          f"| ROUGE-2 | {metrics['rouge2']} |\n"
          f"| BERTScore F1 | {metrics['bertscore_f1']} |\n")
    (out / f"summary_eval_{system}.md").write_text(md, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    # show 3 examples
    for h, p in list(zip(heldout, preds))[:3]:
        print("\n---", h["source_file"])
        print("REF :", h["reference"][:200])
        print("PRED:", p[:200])
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="use template instead of LoRA model")
    ap.add_argument("--baseline", action="store_true", help="eval built-in PDF summary")
    ap.add_argument("--handwritten", action="store_true", help="eval model vs hand-written refs")
    args = ap.parse_args(argv)
    evaluate(use_model=not args.no_model, baseline=args.baseline, handwritten=args.handwritten)


if __name__ == "__main__":
    main()
