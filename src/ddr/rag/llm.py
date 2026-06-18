"""Pluggable LLM backend for answer synthesis.

Priority: Ollama (local, if running) -> extractive fallback (no LLM).
Set env DDR_LLM=off to force extractive. DDR_OLLAMA_MODEL pins a model; if unset,
the first model Ollama reports is used automatically.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not _OLLAMA_URL.startswith("http"):
    _OLLAMA_URL = f"http://{_OLLAMA_URL}"


@lru_cache(maxsize=1)
def _available_models() -> tuple[str, ...]:
    if os.environ.get("DDR_LLM", "").lower() == "off":
        return ()
    try:
        import requests
        r = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=2.0)
        if r.status_code == 200:
            return tuple(m["name"] for m in r.json().get("models", []))
    except Exception:
        return ()
    return ()


# models known to crash this Ollama runner are remembered and skipped
_BAD: set[str] = set()
_WORKING: list[str] = []


def _candidates() -> list[str]:
    env = os.environ.get("DDR_OLLAMA_MODEL")
    if env:
        return [env]
    if _WORKING:
        return _WORKING + [m for m in _available_models() if m not in _WORKING]
    # prefer smaller/known-good families first, broken hf.co GGUFs last
    models = [m for m in _available_models() if m not in _BAD]
    models.sort(key=lambda m: ("hf.co" in m, "7b" in m.lower(), m))
    return models


def _pick_model() -> Optional[str]:
    c = _candidates()
    return c[0] if c else None


def _ollama_available() -> bool:
    return bool(_candidates())


def generate(prompt: str, system: str = "") -> Optional[str]:
    """Return LLM text, or None if no backend works (caller uses extractive mode)."""
    import requests
    for model in _candidates():
        try:
            r = requests.post(
                f"{_OLLAMA_URL}/api/generate",
                json={"model": model, "prompt": prompt, "system": system,
                      "stream": False, "options": {"temperature": 0.1}},
                timeout=300,
            )
            if r.status_code == 200:
                if model not in _WORKING:
                    _WORKING.insert(0, model)
                return r.json().get("response", "").strip()
            _BAD.add(model)            # e.g. 500 runner crash -> try next model
        except Exception:
            _BAD.add(model)
    return None


def has_llm() -> bool:
    return _ollama_available()


def active_model() -> Optional[str]:
    return _WORKING[0] if _WORKING else _pick_model()
