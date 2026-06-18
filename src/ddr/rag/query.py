"""Query router + structured (SQL) intent handlers.

Supports the three required complex query families deterministically over DuckDB:
  - aggregation  (totals, counts, averages, max/min)
  - temporal     (filter/trend by date or date range)
  - comparative  (group-by across wellbores, ranking)
Descriptive / free-text questions are routed to vector retrieval (see qa.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from ..timeseries.store import connect


@dataclass
class Route:
    kind: str                       # aggregation | temporal | comparative | descriptive
    sql: str | None = None
    params: list = field(default_factory=list)
    note: str = ""


# ---- lightweight intent detection ---------------------------------------- #
_AGG = re.compile(r"\b(total|sum|how many|count|average|avg|mean|max|maximum|min|minimum|most|least|deepest|how much)\b", re.I)
_CMP = re.compile(r"\b(compare|versus|vs\.?|which well|each well|per well|across wells|ranking|rank)\b", re.I)
_TMP = re.compile(r"\b(on (?:\d{4}-\d{2}-\d{2})|between|from .* to |over time|trend|by day|each day|when did|timeline)\b", re.I)

# Volve wellbore ids: 15/9-F-12, 15/9-F-11 B, 15/9-19 ST2, 15/9-19 A ...
# Branch suffix limited to real tokens so it can't swallow following words.
_WELL = re.compile(r"15/9-(?:F-\d+|\d+)(?:\s?(?:ST2|BT2|T2|[A-Z]))?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _well_in(q: str) -> str | None:
    m = _WELL.search(q)
    return m.group(0).strip() if m else None


def classify(q: str) -> str:
    if _CMP.search(q):
        return "comparative"
    if _AGG.search(q):
        return "aggregation"
    if _TMP.search(q) or _DATE.search(q):
        return "temporal"
    return "descriptive"


def build_route(q: str) -> Route:
    kind = classify(q)
    well = _well_in(q)
    dates = _DATE.findall(q)
    ql = q.lower()

    if kind == "comparative":
        # domain-tag-specific "which well" questions -> group by well on that tag
        TAG_KW = [
            ("zms", "ZMS_fault"), ("control system", "ZMS_fault"),
            ("equipment fail", "equipment_failure"), ("equipment failure", "equipment_failure"),
            ("mwd", "MWD"), ("wash", "wash_ream"), ("ream", "wash_ream"),
            ("cement", "cementing"), ("weather", "weather_delay"),
            ("wireline log", "wireline_log"), ("bridge plug", "bridge_plug_set"),
        ]
        for kw, tag in TAG_KW:
            if kw in ql:
                return Route("comparative",
                    "SELECT wellbore_id, COUNT(*) AS events, "
                    "SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END) AS anomalies "
                    "FROM operations WHERE domain_tag = ? GROUP BY 1 ORDER BY events DESC",
                    [tag], note=f"{tag} events per wellbore")
        if "npt" in ql:
            return Route("comparative",
                "SELECT wellbore_id, ROUND(SUM(duration_hr),1) AS npt_hours, COUNT(*) AS npt_events "
                "FROM npt GROUP BY wellbore_id ORDER BY npt_hours DESC", note="NPT per wellbore")
        if "depth" in ql or "deep" in ql or "drill" in ql or "progress" in ql:
            return Route("comparative",
                "SELECT wellbore_id, MAX(depth_md) AS max_depth_md, "
                "ROUND(SUM(dist_drilled_m),0) AS total_drilled_m, COUNT(*) AS report_days "
                "FROM reports GROUP BY wellbore_id ORDER BY max_depth_md DESC", note="depth per wellbore")
        return Route("comparative",
            "SELECT wellbore_id, COUNT(*) AS report_days, MAX(depth_md) AS max_depth_md, "
            "SUM(n_anomalies) AS anomalies FROM reports GROUP BY wellbore_id ORDER BY report_days DESC")

    if kind == "aggregation":
        w_clause, params = ("WHERE wellbore_id = ?", [well]) if well else ("", [])
        if "npt" in ql:
            return Route("aggregation",
                f"SELECT ROUND(SUM(duration_hr),1) AS npt_hours, COUNT(*) AS npt_events, "
                f"cause_category FROM npt {w_clause} GROUP BY cause_category ORDER BY npt_hours DESC",
                params, note=f"NPT totals{' for '+well if well else ''}")
        if "anomal" in ql:
            return Route("aggregation",
                f"SELECT COUNT(*) AS anomalies FROM operations {('WHERE wellbore_id = ? AND ' if well else 'WHERE ')}is_anomaly "
                .replace("WHERE is_anomaly", "WHERE is_anomaly = TRUE").replace("AND is_anomaly", "AND is_anomaly = TRUE"),
                params, note="anomaly count")
        if "drill" in ql or "meter" in ql or "depth" in ql:
            return Route("aggregation",
                f"SELECT ROUND(SUM(dist_drilled_m),0) AS total_drilled_m, MAX(depth_md) AS max_depth_md, "
                f"COUNT(*) AS report_days FROM reports {w_clause}", params, note="drilling totals")
        if "rop" in ql or "penetration" in ql:
            return Route("aggregation",
                f"SELECT ROUND(AVG(value),2) AS avg_rop_mph FROM timeseries "
                f"{('WHERE wellbore_id = ? AND ' if well else 'WHERE ')}param = 'rop_mph'", params)
        # generic count of report days
        return Route("aggregation",
            f"SELECT COUNT(*) AS report_days, MAX(depth_md) AS max_depth_md FROM reports {w_clause}", params)

    if kind == "temporal":
        if well and len(dates) == 1:
            return Route("temporal",
                "SELECT report_date, main_activity, sub_activity, domain_tag, "
                "ROUND(duration_hr,2) AS hr, remark FROM operations "
                "WHERE wellbore_id = ? AND report_date = ? ORDER BY seq",
                [well, dates[0]], note=f"events on {dates[0]}")
        if well and len(dates) >= 2:
            return Route("temporal",
                "SELECT report_date, depth_md, dist_drilled_m FROM reports "
                "WHERE wellbore_id = ? AND report_date BETWEEN ? AND ? ORDER BY report_date",
                [well, dates[0], dates[1]], note="depth over range")
        if well:
            return Route("temporal",
                "SELECT report_date, depth_md, dist_drilled_m FROM reports "
                "WHERE wellbore_id = ? ORDER BY report_date", [well], note="depth timeline")

    return Route("descriptive")


def run_sql(route: Route) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute(route.sql, route.params).df()
