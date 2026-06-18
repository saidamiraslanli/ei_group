"""Shared utilities: config loading, path resolution, text cleanup."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Repo root = three levels up from this file (src/ddr/common.py -> repo root)
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


@lru_cache(maxsize=None)
def load_config(name: str = "config.yaml") -> dict[str, Any]:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=None)
def load_taxonomy() -> dict[str, Any]:
    return load_config("taxonomy.yaml")


def resolve(path_key: str) -> Path:
    """Resolve a path from config['paths'] against the repo root."""
    cfg = load_config()
    return (ROOT / cfg["paths"][path_key]).resolve()


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --- text cleanup ----------------------------------------------------------
# pdfplumber renders bold glyphs twice -> "WWeellllbboorree". Collapse runs where
# every character is immediately duplicated.
_DOUBLE_RUN = re.compile(r"((?:(.)\2){3,})")


def _dedupe_run(m: re.Match) -> str:
    s = m.group(1)
    return s[::2]  # take every other char


def collapse_doubled(text: str) -> str:
    """Collapse pdfplumber bold-doubling artifacts (3+ consecutive doubled chars)."""
    if not text:
        return text
    return _DOUBLE_RUN.sub(_dedupe_run, text)


# Mojibake from latin-1 / Windows-1252 misdecode (e.g. "MÆRSK" -> "M�RSK").
_MOJIBAKE = {
    "�": "AE",   # replacement char seen for Æ in MÆRSK
    "Ã†": "AE",
    "Ã˜": "O",
    "Ã¥": "a",
}


def fix_encoding(text: str) -> str:
    if not text:
        return text
    for bad, good in _MOJIBAKE.items():
        text = text.replace(bad, good)
    return text


def clean_text(text: str) -> str:
    """Full cleanup: encoding fix + doubled-char collapse, preserve line structure."""
    if not text:
        return ""
    out_lines = []
    for line in text.splitlines():
        line = fix_encoding(line)
        line = collapse_doubled(line)
        out_lines.append(line.rstrip())
    return "\n".join(out_lines)


def is_null_sentinel(value: float | int | None) -> bool:
    if value is None:
        return True
    try:
        return float(value) in set(load_config().get("null_sentinels", []))
    except (TypeError, ValueError):
        return False
