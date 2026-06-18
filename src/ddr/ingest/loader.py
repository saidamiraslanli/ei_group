"""PDF loader: open a DDR PDF, return cleaned text + cleaned tables per page."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

from ..common import clean_text


@dataclass
class PdfPage:
    index: int
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)


@dataclass
class PdfDoc:
    path: str
    pages: list[PdfPage]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    def all_tables(self) -> list[list[list[str]]]:
        out: list[list[list[str]]] = []
        for p in self.pages:
            out.extend(p.tables)
        return out


def _clean_cell(c: str | None) -> str:
    if c is None:
        return ""
    return clean_text(c).strip()


def _clean_table(tbl: list[list[str | None]]) -> list[list[str]]:
    return [[_clean_cell(c) for c in row] for row in tbl]


def load_pdf(path: str | Path) -> PdfDoc:
    path = str(path)
    pages: list[PdfPage] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = clean_text(page.extract_text() or "")
            try:
                raw_tables = page.extract_tables() or []
            except Exception:
                raw_tables = []
            tables = [_clean_table(t) for t in raw_tables if t]
            pages.append(PdfPage(index=i, text=text, tables=tables))
    return PdfDoc(path=path, pages=pages)
