"""Parse a loaded DDR PdfDoc into the canonical Report schema."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from dateutil import parser as dtparser

from ..common import load_config
from ..schema import (
    BitBHA,
    GasPeak,
    GasReadings,
    MudProperties,
    OperationEvent,
    PorePressure,
    Report,
)
from .loader import PdfDoc, load_pdf

_NULLS = set(load_config().get("null_sentinels", []))


# --------------------------------------------------------------------------- #
# normalization helpers
# --------------------------------------------------------------------------- #
def to_float(v: str | float | None) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return None if f in _NULLS else f
    s = str(v).strip().replace(",", "")
    if not s:
        return None
    m = re.search(r"-?(?:\d+\.\d+|\.\d+|\d+)", s)
    if not m:
        return None
    f = float(m.group(0))
    return None if f in _NULLS else f


def to_int(v: str | None) -> Optional[int]:
    f = to_float(v)
    return int(f) if f is not None else None


def to_date(v: str | None) -> Optional[date]:
    if not v:
        return None
    try:
        return dtparser.parse(str(v), fuzzy=True).date()
    except (ValueError, OverflowError):
        return None


def to_dt(v: str | None) -> Optional[datetime]:
    if not v:
        return None
    try:
        return dtparser.parse(str(v), fuzzy=True)
    except (ValueError, OverflowError):
        return None


def duration_hours(t_from: str | None, t_to: str | None) -> Optional[float]:
    """Duration in hours from 'HH:MM' to 'HH:MM' (handles midnight wrap)."""
    if not t_from or not t_to:
        return None
    try:
        h1, m1 = map(int, t_from.split(":"))
        h2, m2 = map(int, t_to.split(":"))
    except ValueError:
        return None
    start = h1 * 60 + m1
    end = h2 * 60 + m2
    if end <= start:
        end += 24 * 60  # crossed midnight
    return round((end - start) / 60.0, 3)


# --------------------------------------------------------------------------- #
# header key/value extraction
# --------------------------------------------------------------------------- #
HEADER_ALIASES = {
    "status": "status",
    "dist drilled (m)": "dist_drilled_m",
    "penetration rate (m/h)": "penetration_rate_mph",
    "report number": "report_no",
    "hole dia (in)": "hole_dia_in",
    "hole dia ()": "hole_dia_in",
    "depth mmd": "depth_md",
    "depth mtvd": "depth_tvd",
    "operator": "operator",
    "rig name": "rig_name",
    "drilling contractor": "drilling_contractor",
    "spud date": "spud_date",
    "formation strength (g/cm3)": "formation_strength_sg",
    "depth at last casing mmd": "depth_last_casing_md",
}


def _collect_kv(doc: PdfDoc) -> dict[str, str]:
    """Collect key:value pairs from all tables shaped like [key:, value, ...]."""
    kv: dict[str, str] = {}
    for tbl in doc.all_tables():
        for row in tbl:
            if not row:
                continue
            key = row[0].rstrip(":").strip().lower()
            if not key:
                continue
            val = ""
            for c in row[1:]:
                if c and c.strip():
                    val = c.strip()
                    break
            if key and key not in kv:
                kv[key] = val
    return kv


def _parse_header(doc: PdfDoc, rpt: Report) -> None:
    kv = _collect_kv(doc)
    for raw_key, field in HEADER_ALIASES.items():
        if raw_key not in kv:
            continue
        val = kv[raw_key]
        if field in ("report_no",):
            setattr(rpt, field, to_int(val))
        elif field in ("dist_drilled_m", "penetration_rate_mph", "hole_dia_in",
                       "depth_md", "depth_tvd", "depth_last_casing_md"):
            setattr(rpt, field, to_float(val))
        elif field == "spud_date":
            rpt.spud_date = to_date(val)
        elif field == "formation_strength_sg":
            pass  # handled into pore_pressure below
        else:
            setattr(rpt, field, val or None)

    fs = to_float(kv.get("formation strength (g/cm3)"))
    if fs is not None:
        rpt.pore_pressure = (rpt.pore_pressure or PorePressure())
        rpt.pore_pressure.formation_strength_sg = fs

    # Wellbore + Period come from the title text, not the kv tables.
    txt = doc.pages[0].text
    m = re.search(r"Wellbore:\s*([^\n]+?)\s+Period:\s*([0-9: \-]+)", txt)
    if m:
        rpt.wellbore_id = m.group(1).strip()
        period = m.group(2)
        pm = re.search(r"(\d{4}-\d{2}-\d{2}[ 0-9:]*)\s*-\s*(\d{4}-\d{2}-\d{2}[ 0-9:]*)", period)
        if pm:
            rpt.period_start = to_dt(pm.group(1))
            rpt.period_end = to_dt(pm.group(2))
            if rpt.period_end:
                rpt.report_date = rpt.period_end.date()
    else:
        wm = re.search(r"Wellbore:\s*([^\n]+)", txt)
        if wm:
            rpt.wellbore_id = wm.group(1).strip()

    # well_id = wellbore_id without trailing branch tokens (A/B/S/ST2/BT2/T2/letters)
    if rpt.wellbore_id:
        wid = rpt.wellbore_id.strip()
        base = re.match(r"(15/9-\d+|15/9-F-\d+)", wid)
        rpt.well_id = base.group(1) if base else wid


# --------------------------------------------------------------------------- #
# text sections
# --------------------------------------------------------------------------- #
def _between(text: str, start_marker: str, end_markers: list[str]) -> Optional[str]:
    i = text.find(start_marker)
    if i < 0:
        return None
    i += len(start_marker)
    end = len(text)
    for em in end_markers:
        j = text.find(em, i)
        if 0 <= j < end:
            end = j
    chunk = text[i:end].strip()
    return chunk or None


def _parse_sections(doc: PdfDoc, rpt: Report) -> None:
    txt = doc.full_text
    rpt.summary_activities = _between(
        txt, "Summary of activities (24 Hours)",
        ["Summary of planned activities (24 Hours)", "Operations"],
    )
    nxt = _between(
        txt, "Summary of planned activities (24 Hours)",
        ["Operations", "Time Breakdown", "Drilling Fluid"],
    )
    if nxt and nxt.lower() != "none":
        rpt.next_ops = nxt

    raw = {}
    if rpt.summary_activities:
        raw["summary_activities"] = rpt.summary_activities
    if rpt.next_ops:
        raw["next_ops"] = rpt.next_ops
    rpt.raw_sections = raw


# --------------------------------------------------------------------------- #
# table router
# --------------------------------------------------------------------------- #
def _header_sig(tbl: list[list[str]]) -> str:
    return " | ".join(c.lower() for c in tbl[0]) if tbl else ""


def _is_ops_table(tbl: list[list[str]]) -> bool:
    sig = _header_sig(tbl)
    return ("main" in sig and "sub" in sig and "remark" in sig)


def _is_mud_table(tbl: list[list[str]]) -> bool:
    labels = " ".join(r[0].lower() for r in tbl if r)
    return "fluid density" in labels or "funnel visc" in labels


def _is_porepressure_table(tbl: list[list[str]]) -> bool:
    sig = _header_sig(tbl)
    return "equ mud weight" in sig or ("depth" in sig and "reading" in sig)


def _is_gas_table(tbl: list[list[str]]) -> bool:
    sig = _header_sig(tbl)
    return ("highest gas" in sig or "lowest gas" in sig
            or "c1" in sig.replace(" ", "") or "cc11" in sig.replace(" ", ""))


def _parse_operations(tbl: list[list[str]]) -> list[OperationEvent]:
    events: list[OperationEvent] = []
    seq = 0
    for row in tbl[1:]:
        if not any(c.strip() for c in row):
            continue
        # columns: start, end, end_depth, "main -- sub", state, remark
        cells = (row + [""] * 6)[:6]
        t_from, t_to, depth, mainsub, state, remark = cells
        if not re.match(r"\d{1,2}:\d{2}", t_from.strip()):
            continue
        main, sub = None, None
        if mainsub:
            ms = re.sub(r"\s+", " ", mainsub.replace("\n", " ")).strip()
            parts = re.split(r"\s*--\s*", ms, maxsplit=1)
            main = parts[0].strip() or None
            sub = parts[1].strip() if len(parts) > 1 else None
        seq += 1
        ev = OperationEvent(
            seq=seq,
            time_from=t_from.strip() or None,
            time_to=t_to.strip() or None,
            duration_hr=duration_hours(t_from.strip(), t_to.strip()),
            depth_to_md=to_float(depth),
            main_activity=main,
            sub_activity=sub,
            state=(state.strip() or None),
            remark=re.sub(r"\s*\n\s*", " ", remark).strip(),
        )
        events.append(ev)
    # back-fill depth_from from previous depth_to
    prev = None
    for ev in events:
        ev.depth_from_md = prev
        prev = ev.depth_to_md if ev.depth_to_md is not None else prev
    return events


def _parse_mud(tbl: list[list[str]]) -> Optional[MudProperties]:
    """Mud table is transposed: col0 = property label, remaining cols = samples."""
    by_label: dict[str, list[str]] = {}
    for row in tbl:
        if not row:
            continue
        label = row[0].lower().strip()
        vals = [c for c in row[1:] if c.strip()]
        if label and vals:
            by_label[label] = vals

    def last(label_substr: str) -> Optional[float]:
        for lab, vals in by_label.items():
            if label_substr in lab:
                for v in reversed(vals):
                    f = to_float(v)
                    if f is not None:
                        return f
        return None

    mud = MudProperties(
        weight=last("fluid density"),
        funnel_visc=last("funnel visc"),
        pv=last("plastic visc") or last("pv"),
        yp=last("yield"),
        ph=last("ph"),
        chlorides=last("chloride"),
    )
    for lab, vals in by_label.items():
        if "fluid type" in lab and vals:
            mud.mud_type = vals[-1]
            break
    if any(v is not None for v in (mud.weight, mud.funnel_visc, mud.pv, mud.yp, mud.ph)):
        return mud
    return None


def _parse_porepressure(tbl: list[list[str]], rpt: Report) -> None:
    # rows: depth, (tvd), equ mud weight, reading-type
    vals = []
    for row in tbl[1:]:
        f = None
        for c in row:
            cand = to_float(c)
            if cand is not None and 0.3 < cand < 3.0:  # plausible sg
                f = cand
        if f is not None:
            vals.append(f)
    if vals:
        rpt.pore_pressure = rpt.pore_pressure or PorePressure()
        rpt.pore_pressure.pore_pressure_sg = max(vals)


def _parse_gas(tbl: list[list[str]]) -> tuple[list[GasPeak], Optional[GasReadings]]:
    """Parse the gas-peaks table (one row per gas reading at a depth interval).

    Columns: Time | Class | Depth Top/Bottom MD/TVD | Highest Gas (%) | Lowest Gas (%)
             | C1 (ppm) | C2 | C3 | IC4 | IC5   (component cols may be absent).
    """
    header = [h.lower() for h in tbl[0]]

    def col(pred) -> Optional[int]:
        for i, h in enumerate(header):
            if pred(h):
                return i
        return None

    hi_idx = col(lambda h: "highest gas" in h)
    lo_idx = col(lambda h: "lowest gas" in h)
    cls_idx = col(lambda h: h.strip() == "class" or "class" in h)
    depth_idx = col(lambda h: "top" in h and "tvd" not in h)  # Depth to Top mMD

    # component columns: everything after the lowest-gas column, in order
    comp_idx = [i for i in range(len(header)) if lo_idx is not None and i > lo_idx]
    comp_names = ["c1", "c2", "c3", "c4", "c5"]

    peaks: list[GasPeak] = []
    for row in tbl[1:]:
        if not any(c.strip() for c in row):
            continue
        depth = to_float(row[depth_idx]) if depth_idx is not None and depth_idx < len(row) else None
        gas_cls = re.sub(r"\s+", " ", row[cls_idx]).strip() if cls_idx is not None and cls_idx < len(row) else None
        hi = to_float(row[hi_idx]) if hi_idx is not None and hi_idx < len(row) else None
        peak = GasPeak(depth_md=depth, gas_class=gas_cls or None, highest_gas_pct=hi)
        for name, idx in zip(comp_names, comp_idx):
            if idx < len(row):
                setattr(peak, name, to_float(row[idx]))
        if any(v is not None for v in (peak.depth_md, peak.highest_gas_pct, peak.c1)):
            peaks.append(peak)

    if not peaks:
        return [], None

    # report-level aggregate (max across peaks)
    def mx(attr):
        vals = [getattr(p, attr) for p in peaks if getattr(p, attr) is not None]
        return max(vals) if vals else None
    agg = GasReadings(c1=mx("c1"), c2=mx("c2"), c3=mx("c3"), c4=mx("c4"), c5=mx("c5"),
                      total_gas=mx("highest_gas_pct"))
    return peaks, agg


def _parse_tables(doc: PdfDoc, rpt: Report) -> None:
    for tbl in doc.all_tables():
        if len(tbl) < 2:
            continue
        if _is_ops_table(tbl) and not rpt.operations:
            rpt.operations = _parse_operations(tbl)
        elif _is_gas_table(tbl) and not rpt.gas_peaks:
            rpt.gas_peaks, rpt.gas = _parse_gas(tbl)
        elif _is_mud_table(tbl) and rpt.mud is None:
            rpt.mud = _parse_mud(tbl)
        elif _is_porepressure_table(tbl):
            _parse_porepressure(tbl, rpt)


# --------------------------------------------------------------------------- #
# public entry
# --------------------------------------------------------------------------- #
def parse_report(source: str | Path | PdfDoc) -> Report:
    doc = source if isinstance(source, PdfDoc) else load_pdf(source)
    rpt = Report(source_file=Path(doc.path).name, page_count=doc.page_count)
    _parse_header(doc, rpt)
    _parse_sections(doc, rpt)
    _parse_tables(doc, rpt)
    return rpt
