"""RAG QA engine: route -> (SQL | vector retrieval) -> answer + citations.

Returns a structured result so the UI can render an answer plus a citation panel.
Generation uses an LLM if available (Ollama) else an extractive/templated answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import llm
from .query import build_route, run_sql


@dataclass
class Citation:
    source_file: str
    wellbore_id: str
    report_date: str
    section: str
    snippet: str


@dataclass
class QAResult:
    question: str
    answer: str
    kind: str
    citations: list[Citation] = field(default_factory=list)
    table: Any = None                 # pandas DataFrame for structured answers
    sql: str | None = None


class QAEngine:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self._col = None
        self._embed = None

    def _ensure_vector(self):
        if self._col is None:
            from ..common import load_config
            from sentence_transformers import SentenceTransformer
            from .index import get_collection
            self._col = get_collection()
            self._embed = SentenceTransformer(load_config()["models"]["embedding"])

    # -- structured branch ------------------------------------------------- #
    def _answer_structured(self, q: str, route) -> QAResult:
        df = run_sql(route)
        table_md = df.to_markdown(index=False) if not df.empty else "(no rows)"
        prompt = (f"Question: {q}\n\nQuery result:\n{table_md}\n\n"
                  f"Answer the question in one or two sentences using only the result above.")
        gen = llm.generate(prompt, system="You are a drilling-data analyst. Be precise and concise.")
        if gen is None:
            gen = self._extractive_structured(q, df, route)
        return QAResult(q, gen, route.kind, table=df, sql=route.sql)

    @staticmethod
    def _extractive_structured(q, df, route) -> str:
        if df.empty:
            return "No matching records found."
        if len(df) == 1 and df.shape[1] <= 3:
            kv = ", ".join(f"{c} = {df.iloc[0][c]}" for c in df.columns)
            return f"{route.note or 'Result'}: {kv}."
        head = df.head(8)
        return f"{route.note or 'Result'} ({len(df)} rows):\n\n" + head.to_markdown(index=False)

    # -- vector branch ----------------------------------------------------- #
    def _answer_descriptive(self, q: str) -> QAResult:
        self._ensure_vector()
        qe = self._embed.encode([q], normalize_embeddings=True).tolist()
        res = self._col.query(query_embeddings=qe, n_results=self.top_k,
                              include=["documents", "metadatas", "distances"])
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        cites = [Citation(
            source_file=m.get("source_file", ""), wellbore_id=m.get("wellbore_id", ""),
            report_date=m.get("report_date", ""), section=m.get("section", ""),
            snippet=d[:240]) for d, m in zip(docs, metas)]

        context = "\n".join(f"[{i+1}] ({m.get('wellbore_id')} {m.get('report_date')}) {d}"
                            for i, (d, m) in enumerate(zip(docs, metas)))
        prompt = (f"Use the drilling-report excerpts to answer the question. "
                  f"Cite sources as [n].\n\nExcerpts:\n{context}\n\nQuestion: {q}\nAnswer:")
        gen = llm.generate(prompt, system="You are a drilling-operations analyst. Cite [n] sources.")
        if gen is None:
            gen = ("Most relevant report excerpts:\n\n" +
                   "\n".join(f"[{i+1}] ({c.wellbore_id} {c.report_date}, {c.section}) {c.snippet}"
                             for i, c in enumerate(cites)))
        return QAResult(q, gen, "descriptive", citations=cites)

    # -- public ------------------------------------------------------------ #
    def ask(self, q: str) -> QAResult:
        route = build_route(q)
        if route.kind == "descriptive" or route.sql is None:
            return self._answer_descriptive(q)
        try:
            return self._answer_structured(q, route)
        except Exception:
            return self._answer_descriptive(q)


def answer(q: str) -> QAResult:
    return QAEngine().ask(q)
