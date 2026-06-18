"""End-to-end ingest pipeline: PDF -> canonical Report JSON + DuckDB store.

Run:
    python -m ddr.pipeline            # all PDFs
    python -m ddr.pipeline --limit 50 # quick subset
    python -m ddr.pipeline --semantic embedding  # enable semantic tag fallback
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from .classify import detect_anomalies
from .classify.tagger import EventTagger
from .common import ensure_dir, resolve
from .ingest import parse_report
from .schema import Report
from .timeseries.store import build_db


def process_one(pdf: Path, tagger: EventTagger) -> Report:
    rpt = parse_report(pdf)
    tagger.tag_report(rpt)
    detect_anomalies(rpt)
    return rpt


def run(limit: int | None = None, semantic: str | None = None) -> dict:
    raw = resolve("raw_pdfs")
    processed = ensure_dir(resolve("processed"))
    pdfs = sorted(raw.glob("*.pdf"))
    if limit:
        pdfs = pdfs[:limit]

    tagger = EventTagger(semantic=semantic)
    reports: list[Report] = []
    errors: list[tuple[str, str]] = []

    for i, pdf in enumerate(pdfs, 1):
        try:
            rpt = process_one(pdf, tagger)
            (processed / f"{pdf.stem}.json").write_text(
                rpt.model_dump_json(indent=2), encoding="utf-8")
            reports.append(rpt)
        except Exception as e:  # keep going; record failures
            errors.append((pdf.name, f"{type(e).__name__}: {e}"))
            if len(errors) <= 5:
                traceback.print_exc()
        if i % 100 == 0:
            print(f"  parsed {i}/{len(pdfs)} ...", flush=True)

    db = build_db(reports)

    n_ops = sum(len(r.operations) for r in reports)
    n_anom = sum(1 for r in reports for e in r.operations if e.is_anomaly)
    n_tagged = sum(1 for r in reports for e in r.operations if e.domain_tag)
    summary = {
        "pdfs": len(pdfs), "ok": len(reports), "errors": len(errors),
        "events": n_ops, "tagged": n_tagged, "anomalies": n_anom,
        "wellbores": len({r.wellbore_id for r in reports}),
        "db": str(db),
    }
    print("\n=== pipeline summary ===")
    for k, v in summary.items():
        print(f"{k:>10}: {v}")
    if errors:
        print(f"\nfirst errors:")
        for name, err in errors[:10]:
            print(f"  {name}: {err}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--semantic", choices=["embedding", "zero_shot"], default=None)
    args = ap.parse_args(argv)
    run(limit=args.limit, semantic=args.semantic)
    return 0


if __name__ == "__main__":
    sys.exit(main())
