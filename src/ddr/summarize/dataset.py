"""Build the summarization dataset (input -> reference) and the 50-day held-out split."""
from __future__ import annotations

import json
from pathlib import Path

from ..common import ensure_dir, load_config, resolve
from ..schema import Report
from .reference import build_reference, serialize_input


def build_pairs(processed_dir: Path | None = None) -> list[dict]:
    d = processed_dir or resolve("processed")
    pairs = []
    for f in sorted(d.glob("*.json")):
        rpt = Report.model_validate_json(f.read_text(encoding="utf-8"))
        if not rpt.operations:           # skip empty reports
            continue
        pairs.append({
            "source_file": rpt.source_file,
            "wellbore_id": rpt.wellbore_id,
            "report_date": str(rpt.report_date),
            "input": serialize_input(rpt),
            "reference": build_reference(rpt),
            "builtin_summary": rpt.summary_activities or "",   # baseline comparison only
        })
    return pairs


def split(pairs: list[dict], held_out: int | None = None, seed: int = 13):
    """Deterministic split: `held_out` evenly-spaced reports as eval, rest as train."""
    n_eval = held_out or load_config()["summarizer"]["held_out_days"]
    pairs = sorted(pairs, key=lambda p: (p["wellbore_id"] or "", p["report_date"]))
    if len(pairs) <= n_eval:
        return pairs, pairs
    step = len(pairs) / n_eval
    eval_idx = {int(i * step) for i in range(n_eval)}
    train = [p for i, p in enumerate(pairs) if i not in eval_idx]
    evald = [p for i, p in enumerate(pairs) if i in eval_idx]
    return train, evald


def write_splits(out_dir: Path | None = None) -> dict:
    out = ensure_dir(out_dir or (resolve("processed").parent / "summarization"))
    pairs = build_pairs()
    train, evald = split(pairs)
    (out / "train.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in train), encoding="utf-8")
    (out / "heldout.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in evald), encoding="utf-8")
    print(f"train={len(train)} heldout={len(evald)} -> {out}")
    return {"train": len(train), "heldout": len(evald), "dir": str(out)}


if __name__ == "__main__":
    write_splits()
