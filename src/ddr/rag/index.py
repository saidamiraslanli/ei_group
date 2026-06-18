"""Vector index over DDR text chunks (Chroma + sentence-transformers).

Chunks: per-report daily summary, planned ops, and each operation remark.
Metadata carries wellbore_id, report_date, report_no, section, source_file so
answers can cite their source.
"""
from __future__ import annotations

from pathlib import Path

from ..common import load_config, resolve
from ..schema import Report

COLLECTION = "ddr_chunks"


def _chunks_from_report(rpt: Report) -> list[dict]:
    base = {
        "wellbore_id": rpt.wellbore_id or "",
        "report_date": str(rpt.report_date or ""),
        "report_no": rpt.report_no or -1,
        "source_file": rpt.source_file,
    }
    out = []
    if rpt.summary_activities:
        out.append({"id": f"{rpt.source_file}:summary", "text": rpt.summary_activities,
                    "meta": {**base, "section": "daily_summary"}})
    if rpt.next_ops:
        out.append({"id": f"{rpt.source_file}:plan", "text": rpt.next_ops,
                    "meta": {**base, "section": "planned_ops"}})
    for e in rpt.operations:
        if e.remark and len(e.remark) > 15:
            txt = f"[{e.main_activity}/{e.sub_activity}/{e.domain_tag}] {e.remark}"
            out.append({"id": f"{rpt.source_file}:op{e.seq}", "text": txt,
                        "meta": {**base, "section": "operation",
                                 "domain_tag": e.domain_tag or "",
                                 "is_anomaly": bool(e.is_anomaly)}})
    return out


def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(load_config()["models"]["embedding"])


def build_index(processed_dir: Path | None = None, limit: int | None = None) -> int:
    import chromadb

    d = processed_dir or resolve("processed")
    chroma_dir = resolve("chroma")
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    model = _embedder()
    files = sorted(d.glob("*.json"))
    if limit:
        files = files[:limit]

    ids, docs, metas = [], [], []
    for f in files:
        rpt = Report.model_validate_json(f.read_text(encoding="utf-8"))
        for ch in _chunks_from_report(rpt):
            ids.append(ch["id"]); docs.append(ch["text"]); metas.append(ch["meta"])

    if not docs:
        return 0
    # embed + add in batches
    B = 256
    for i in range(0, len(docs), B):
        emb = model.encode(docs[i:i + B], normalize_embeddings=True).tolist()
        col.add(ids=ids[i:i + B], documents=docs[i:i + B],
                metadatas=metas[i:i + B], embeddings=emb)
        print(f"  indexed {min(i + B, len(docs))}/{len(docs)}", flush=True)
    return len(docs)


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(resolve("chroma")))
    return client.get_collection(COLLECTION)


if __name__ == "__main__":
    n = build_index()
    print(f"indexed {n} chunks")
