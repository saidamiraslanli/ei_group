"""Third-level domain-tag inference for drilling events.

Pipeline per event:
  1. regex rules over (main, sub, remark)  -> tag  (method="rule")
  2. if unresolved and an embedding/zero-shot backend is enabled -> semantic match
The two-level (main, sub) taxonomy is already supplied by the DDR and is kept as-is.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from ..common import load_taxonomy
from ..schema import OperationEvent, Report


@lru_cache(maxsize=None)
def _compiled_rules() -> list[tuple[str, re.Pattern]]:
    tax = load_taxonomy()
    out = []
    for rule in tax.get("remark_rules", []):
        out.append((rule["tag"], re.compile(rule["pattern"], re.IGNORECASE)))
    return out


@lru_cache(maxsize=None)
def _generic_pairs() -> set[tuple[str, str]]:
    tax = load_taxonomy()
    return {(a.lower(), b.lower()) for a, b in tax.get("generic_pairs", [])}


def _rule_tag(text: str) -> Optional[str]:
    for tag, pat in _compiled_rules():
        if pat.search(text):
            return tag
    return None


class EventTagger:
    """Rule-first tagger with optional semantic fallback (embedding kNN or zero-shot)."""

    def __init__(self, semantic: str | None = None):
        # semantic in {None, "embedding", "zero_shot"}
        self.semantic = semantic
        self._labels = load_taxonomy()["domain_tags"]
        self._emb_model = None
        self._label_emb = None
        self._zs = None

    # -- lazy backends ----------------------------------------------------- #
    def _ensure_embedding(self):
        if self._emb_model is None:
            from sentence_transformers import SentenceTransformer

            from ..common import load_config
            self._emb_model = SentenceTransformer(load_config()["models"]["embedding"])
            self._label_emb = self._emb_model.encode(
                [l.replace("_", " ") for l in self._labels], normalize_embeddings=True
            )

    def _ensure_zero_shot(self):
        if self._zs is None:
            from transformers import pipeline

            from ..common import load_config
            self._zs = pipeline(
                "zero-shot-classification",
                model=load_config()["models"]["zero_shot"],
            )

    def _semantic_tag(self, text: str) -> tuple[Optional[str], str]:
        if not text.strip():
            return None, "none"
        if self.semantic == "embedding":
            self._ensure_embedding()
            import numpy as np
            q = self._emb_model.encode([text], normalize_embeddings=True)[0]
            sims = self._label_emb @ q
            i = int(sims.argmax())
            if sims[i] > 0.25:
                return self._labels[i], "embedding"
            return None, "embedding"
        if self.semantic == "zero_shot":
            self._ensure_zero_shot()
            res = self._zs(text, self._labels, multi_label=False)
            if res["scores"][0] > 0.4:
                return res["labels"][0], "zero_shot"
            return None, "zero_shot"
        return None, "none"

    # -- public ------------------------------------------------------------ #
    def tag_event(self, ev: OperationEvent) -> OperationEvent:
        blob = " ".join(filter(None, [ev.main_activity, ev.sub_activity, ev.remark]))
        tag = _rule_tag(blob)
        method = "rule"
        if tag is None and self.semantic:
            tag, method = self._semantic_tag(ev.remark or blob)
        if tag is None:
            # sensible default from main activity
            main = (ev.main_activity or "").lower()
            tag = "normal_ops" if main == "drilling" else None
            method = "default" if tag else None
        ev.domain_tag = tag
        ev.tag_method = method
        return ev

    def tag_report(self, rpt: Report) -> Report:
        for ev in rpt.operations:
            self.tag_event(ev)
        return rpt


def tag_report(rpt: Report, semantic: str | None = None) -> Report:
    return EventTagger(semantic=semantic).tag_report(rpt)
