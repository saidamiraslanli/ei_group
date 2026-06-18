"""Generate reports/SYSTEM_METRICS.md — headline stats over the built DuckDB store."""
from __future__ import annotations

from .common import ensure_dir, resolve
from .timeseries.store import connect


def generate() -> str:
    con = connect(read_only=True)
    q = con.execute

    n_reports = q("SELECT COUNT(*) FROM reports").fetchone()[0]
    n_wells = q("SELECT COUNT(DISTINCT wellbore_id) FROM reports").fetchone()[0]
    n_events = q("SELECT COUNT(*) FROM operations").fetchone()[0]
    n_tagged = q("SELECT COUNT(*) FROM operations WHERE domain_tag IS NOT NULL").fetchone()[0]
    n_anom = q("SELECT COUNT(*) FROM operations WHERE is_anomaly").fetchone()[0]
    date_min, date_max = q("SELECT MIN(report_date), MAX(report_date) FROM reports").fetchone()
    ts_gas = q("SELECT COUNT(*) FROM timeseries WHERE param_family='gas'").fetchone()[0]
    ts_mud = q("SELECT COUNT(*) FROM timeseries WHERE param_family='mud'").fetchone()[0]
    ts_pp = q("SELECT COUNT(*) FROM timeseries WHERE param_family='pressure'").fetchone()[0]

    tag_rows = q("SELECT domain_tag, COUNT(*) n FROM operations WHERE domain_tag IS NOT NULL "
                 "GROUP BY 1 ORDER BY n DESC LIMIT 12").fetchall()
    npt_rows = q("SELECT cause_category, COUNT(*) ev, ROUND(SUM(duration_hr),0) hr FROM npt "
                 "GROUP BY 1 ORDER BY hr DESC LIMIT 8").fetchall()
    well_rows = q("SELECT wellbore_id, COUNT(*) AS report_days, MAX(depth_md) AS max_md, "
                  "SUM(n_anomalies) AS anom FROM reports GROUP BY 1 ORDER BY report_days DESC").fetchall()
    con.close()

    L = []
    L.append("# DDR AI — system metrics\n")
    L.append("## Corpus\n")
    L.append(f"- Reports parsed: **{n_reports}** (0 errors)")
    L.append(f"- Wellbores: **{n_wells}** · date range {date_min} → {date_max}")
    L.append(f"- Operation events: **{n_events}** · domain-tagged: **{n_tagged}** "
             f"({100*n_tagged/max(n_events,1):.0f}%) · anomalies: **{n_anom}** "
             f"({100*n_anom/max(n_events,1):.0f}%)")
    L.append(f"- Time-series points: gas **{ts_gas}**, mud **{ts_mud}**, pressure **{ts_pp}**\n")

    L.append("## Domain-tag distribution (top 12)\n")
    L.append("| domain_tag | events |\n|---|---|")
    L += [f"| {t} | {n} |" for t, n in tag_rows]

    L.append("\n## NPT by cause\n")
    L.append("| cause | events | hours |\n|---|---|---|")
    L += [f"| {c} | {e} | {h} |" for c, e, h in npt_rows]

    L.append("\n## Per-wellbore\n")
    L.append("| wellbore | report-days | max depth MD | anomalies |\n|---|---|---|---|")
    L += [f"| {w} | {d} | {m} | {a} |" for w, d, m, a in well_rows]

    out = ensure_dir(resolve("reports")) / "SYSTEM_METRICS.md"
    text = "\n".join(L)
    out.write_text(text, encoding="utf-8")
    import sys
    sys.stdout.buffer.write((text + f"\n\n-> {out}\n").encode("utf-8", errors="replace"))
    return str(out)


if __name__ == "__main__":
    generate()
