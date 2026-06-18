"""Parameter trend queries over the DuckDB store. All return pandas DataFrames."""
from __future__ import annotations

import pandas as pd

from .store import connect


def well_list() -> list[str]:
    with connect(read_only=True) as con:
        rows = con.execute(
            "SELECT DISTINCT wellbore_id FROM reports WHERE wellbore_id IS NOT NULL ORDER BY 1"
        ).fetchall()
    return [r[0] for r in rows]


def depth_vs_day(wellbore_id: str) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute(
            """
            SELECT report_date, depth_md, depth_tvd, dist_drilled_m
            FROM reports
            WHERE wellbore_id = ? AND report_date IS NOT NULL
            ORDER BY report_date
            """, [wellbore_id]).df()


def fluid_trends(wellbore_id: str) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute(
            """
            SELECT report_date, param, value
            FROM timeseries
            WHERE wellbore_id = ? AND param_family = 'mud'
            ORDER BY report_date
            """, [wellbore_id]).df()


def gas_heatmap(wellbore_id: str, param: str = "c1") -> pd.DataFrame:
    """Long frame (report_date, depth_md, value) for a gas param — depth x day heatmap."""
    with connect(read_only=True) as con:
        return con.execute(
            """
            SELECT report_date, depth_md, value
            FROM timeseries
            WHERE wellbore_id = ? AND param_family = 'gas' AND param = ?
              AND depth_md IS NOT NULL
            ORDER BY report_date, depth_md
            """, [wellbore_id, param]).df()


def npt_by_cause(wellbore_id: str | None = None) -> pd.DataFrame:
    where = "WHERE wellbore_id = ?" if wellbore_id else ""
    params = [wellbore_id] if wellbore_id else []
    with connect(read_only=True) as con:
        return con.execute(
            f"""
            SELECT cause_category, COUNT(*) AS n_events, SUM(duration_hr) AS total_hr
            FROM npt {where}
            GROUP BY cause_category
            ORDER BY total_hr DESC
            """, params).df()


def pressure_trends(wellbore_id: str) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute(
            """
            SELECT report_date, param, value, depth_md
            FROM timeseries
            WHERE wellbore_id = ? AND param_family = 'pressure'
            ORDER BY report_date
            """, [wellbore_id]).df()
