"""DuckDB store: flatten canonical Reports into queryable tables.

Tables:
  reports     one row per DDR (header + depth + summary)
  operations  one row per drilling event (with domain_tag + anomaly flags)
  npt         one row per NPT event
  timeseries  long format: (wellbore_id, report_date, param_family, param, value, depth_md)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb

from ..common import ensure_dir, resolve
from ..schema import Report

REPORTS_DDL = """
CREATE TABLE reports (
    source_file TEXT PRIMARY KEY,
    well_id TEXT, wellbore_id TEXT, report_no INTEGER, report_date DATE,
    depth_md DOUBLE, depth_tvd DOUBLE, dist_drilled_m DOUBLE,
    penetration_rate_mph DOUBLE, hole_dia_in DOUBLE, depth_last_casing_md DOUBLE,
    status TEXT, operator TEXT, rig_name TEXT, drilling_contractor TEXT,
    spud_date DATE, n_events INTEGER, n_anomalies INTEGER,
    summary_activities TEXT, next_ops TEXT, generated_summary TEXT
);
"""
OPS_DDL = """
CREATE TABLE operations (
    source_file TEXT, wellbore_id TEXT, report_date DATE, seq INTEGER,
    time_from TEXT, time_to TEXT, duration_hr DOUBLE,
    depth_from_md DOUBLE, depth_to_md DOUBLE,
    main_activity TEXT, sub_activity TEXT, domain_tag TEXT, tag_method TEXT,
    state TEXT, remark TEXT, is_anomaly BOOLEAN, anomaly_reason TEXT
);
"""
NPT_DDL = """
CREATE TABLE npt (
    source_file TEXT, wellbore_id TEXT, report_date DATE,
    cause_category TEXT, duration_hr DOUBLE, description TEXT
);
"""
TS_DDL = """
CREATE TABLE timeseries (
    wellbore_id TEXT, report_date DATE, param_family TEXT,
    param TEXT, value DOUBLE, depth_md DOUBLE
);
"""


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    db = resolve("db")
    ensure_dir(db.parent)
    return duckdb.connect(str(db), read_only=read_only)


def _timeseries_rows(r: Report) -> list[tuple]:
    out = []
    wb, d, depth = r.wellbore_id, r.report_date, r.depth_md
    def add(fam, param, val):
        if val is not None:
            out.append((wb, d, fam, param, float(val), depth))
    add("depth", "depth_md", r.depth_md)
    add("depth", "depth_tvd", r.depth_tvd)
    add("depth", "dist_drilled_m", r.dist_drilled_m)
    add("depth", "rop_mph", r.penetration_rate_mph)
    # per-depth gas peaks (drive the depth x day heatmap)
    for gp in r.gas_peaks:
        gdepth = gp.depth_md if gp.depth_md is not None else depth
        for p in ("c1", "c2", "c3", "c4", "c5", "highest_gas_pct"):
            v = getattr(gp, p)
            if v is not None:
                out.append((wb, d, "gas", p, float(v), gdepth))
    if r.mud:
        for p in ("weight", "funnel_visc", "pv", "yp", "ph", "chlorides"):
            add("mud", p, getattr(r.mud, p))
    if r.pore_pressure:
        for p in ("pore_pressure_sg", "frac_gradient_sg", "ecd_sg", "formation_strength_sg"):
            add("pressure", p, getattr(r.pore_pressure, p))
    return out


def build_db(reports: Iterable[Report], db_path: str | Path | None = None) -> Path:
    db = Path(db_path) if db_path else resolve("db")
    ensure_dir(db.parent)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    con.execute(REPORTS_DDL); con.execute(OPS_DDL)
    con.execute(NPT_DDL); con.execute(TS_DDL)

    rep_rows, op_rows, npt_rows, ts_rows = [], [], [], []
    for r in reports:
        n_anom = sum(1 for e in r.operations if e.is_anomaly)
        rep_rows.append((
            r.source_file, r.well_id, r.wellbore_id, r.report_no, r.report_date,
            r.depth_md, r.depth_tvd, r.dist_drilled_m, r.penetration_rate_mph,
            r.hole_dia_in, r.depth_last_casing_md, r.status, r.operator, r.rig_name,
            r.drilling_contractor, r.spud_date, len(r.operations), n_anom,
            r.summary_activities, r.next_ops, r.generated_summary,
        ))
        for e in r.operations:
            op_rows.append((
                r.source_file, r.wellbore_id, r.report_date, e.seq,
                e.time_from, e.time_to, e.duration_hr, e.depth_from_md, e.depth_to_md,
                e.main_activity, e.sub_activity, e.domain_tag, e.tag_method,
                e.state, e.remark, e.is_anomaly, e.anomaly_reason,
            ))
        for n in r.npt:
            npt_rows.append((r.source_file, r.wellbore_id, r.report_date,
                             n.cause_category, n.duration_hr, n.description))
        ts_rows.extend(_timeseries_rows(r))

    if rep_rows:
        con.executemany(f"INSERT INTO reports VALUES ({','.join(['?']*len(rep_rows[0]))})", rep_rows)
    if op_rows:
        con.executemany(f"INSERT INTO operations VALUES ({','.join(['?']*len(op_rows[0]))})", op_rows)
    if npt_rows:
        con.executemany(f"INSERT INTO npt VALUES ({','.join(['?']*len(npt_rows[0]))})", npt_rows)
    if ts_rows:
        con.executemany(f"INSERT INTO timeseries VALUES ({','.join(['?']*len(ts_rows[0]))})", ts_rows)
    con.close()
    return db


def load_reports(json_dir: str | Path | None = None) -> list[Report]:
    d = Path(json_dir) if json_dir else resolve("processed")
    out = []
    for f in sorted(d.glob("*.json")):
        out.append(Report.model_validate_json(f.read_text(encoding="utf-8")))
    return out
