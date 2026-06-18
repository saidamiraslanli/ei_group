"""DDR AI — Streamlit demo.

Run:  streamlit run src/ddr/app/streamlit_app.py
Tabs: Report Browser | Well Dashboard | QA Chat
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# make `ddr` importable when run via `streamlit run`
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ddr.classify import detect_anomalies
from ddr.classify.tagger import EventTagger
from ddr.common import resolve
from ddr.ingest import parse_report
from ddr.schema import Report
from ddr.summarize.infer import summarize
from ddr.timeseries import (
    depth_vs_day,
    fluid_trends,
    gas_heatmap,
    npt_by_cause,
    well_list,
)

st.set_page_config(page_title="DDR AI", layout="wide", page_icon="🛢️")


@st.cache_data(show_spinner=False)
def _processed_files() -> list[str]:
    d = resolve("processed")
    return [f.name for f in sorted(d.glob("*.json"))]


@st.cache_data(show_spinner=False)
def _load_report(name: str) -> dict:
    d = resolve("processed")
    return Report.model_validate_json((d / name).read_text(encoding="utf-8")).model_dump()


def _report_from_pdf(path: str) -> Report:
    rpt = parse_report(path)
    EventTagger().tag_report(rpt)
    detect_anomalies(rpt)
    return rpt


def _ops_df(rpt: Report) -> pd.DataFrame:
    rows = [{
        "seq": e.seq, "from": e.time_from, "to": e.time_to, "hr": e.duration_hr,
        "depth_md": e.depth_to_md, "main": e.main_activity, "sub": e.sub_activity,
        "domain_tag": e.domain_tag, "state": e.state,
        "anomaly": "⚠️" if e.is_anomaly else "", "reason": e.anomaly_reason or "",
        "remark": e.remark,
    } for e in rpt.operations]
    return pd.DataFrame(rows)


# ============================== Report Browser ============================= #
def tab_report_browser():
    st.subheader("Report Browser")
    col_src, col_view = st.columns([1, 2])

    with col_src:
        mode = st.radio("Source", ["Select processed", "Upload PDF"], horizontal=True)
        rpt = None
        pdf_path = None
        if mode == "Upload PDF":
            up = st.file_uploader("DDR PDF", type=["pdf"])
            if up:
                tmp = Path(tempfile.gettempdir()) / up.name
                tmp.write_bytes(up.getbuffer())
                pdf_path = str(tmp)
                rpt = _report_from_pdf(pdf_path)
        else:
            files = _processed_files()
            if files:
                name = st.selectbox("Processed report", files)
                rpt = Report.model_validate(_load_report(name))
                cand = resolve("raw_pdfs") / name.replace(".json", ".pdf")
                pdf_path = str(cand) if cand.exists() else None

    if rpt is None:
        st.info("Select a processed report or upload a DDR PDF.")
        return

    with col_src:
        st.markdown(f"**{rpt.wellbore_id}** · report #{rpt.report_no} · {rpt.report_date}")
        st.metric("Depth MD (m)", rpt.depth_md or "—")
        st.metric("Drilled (m)", rpt.dist_drilled_m or "—")
        st.metric("Anomalies", sum(e.is_anomaly for e in rpt.operations))
        if st.toggle("Generate AI summary"):
            with st.spinner("summarizing…"):
                st.success(summarize(rpt))

    with col_view:
        sub_pdf, sub_sec = st.columns(2)
        with sub_pdf:
            st.caption("Source PDF")
            if pdf_path and Path(pdf_path).exists():
                try:
                    from streamlit_pdf_viewer import pdf_viewer
                    pdf_viewer(pdf_path, height=420)
                except Exception:
                    st.write(Path(pdf_path).name)
            else:
                st.write("PDF not available for this report.")
        with sub_sec:
            st.caption("Extracted sections")
            st.markdown("**Daily summary**")
            st.write(rpt.summary_activities or "—")
            st.markdown("**Planned**")
            st.write(rpt.next_ops or "—")

    st.markdown("#### Operations (anomalies highlighted)")
    df = _ops_df(rpt)

    def _hl(row):
        return ["background-color: #5c1a1a" if row["anomaly"] else "" for _ in row]
    if not df.empty:
        st.dataframe(df.style.apply(_hl, axis=1), use_container_width=True, height=360)


# ============================== Well Dashboard ============================= #
def tab_dashboard():
    st.subheader("Well Dashboard")
    wells = well_list()
    if not wells:
        st.warning("No data in DB. Run `python -m ddr.pipeline` first.")
        return
    well = st.selectbox("Wellbore", wells)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Depth vs day")
        d = depth_vs_day(well)
        if not d.empty:
            fig = px.line(d, x="report_date", y="depth_md", markers=True)
            fig.update_yaxes(autorange="reversed", title="Depth MD (m)")
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.caption("Fluid property trends")
        f = fluid_trends(well)
        if not f.empty:
            fig = px.line(f, x="report_date", y="value", color="param", markers=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No fluid data.")

    c3, c4 = st.columns(2)
    with c3:
        st.caption("Gas heatmap (C1 ppm · depth × day)")
        g = gas_heatmap(well, "c1")
        if not g.empty:
            piv = g.pivot_table(index="depth_md", columns="report_date", values="value", aggfunc="max")
            fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns],
                                       y=piv.index, colorscale="Inferno", colorbar_title="C1 ppm"))
            fig.update_yaxes(autorange="reversed", title="Depth MD (m)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No gas data for this wellbore.")
    with c4:
        st.caption("NPT by cause")
        n = npt_by_cause(well)
        if not n.empty:
            fig = px.pie(n, names="cause_category", values="total_hr", hole=0.4)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No NPT recorded.")


# ============================== QA Chat =================================== #
def tab_qa():
    st.subheader("QA Chat")
    from ddr.rag.qa import QAEngine

    if "engine" not in st.session_state:
        try:
            st.session_state.engine = QAEngine()
        except Exception as e:
            st.error(f"QA engine unavailable (build index first: `python -m ddr.rag.index`). {e}")
            return
    if "history" not in st.session_state:
        st.session_state.history = []
    if "board" not in st.session_state:
        st.session_state.board = []

    chat_col, cite_col = st.columns([2, 1])

    with chat_col:
        for turn in st.session_state.history:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
        q = st.chat_input("Ask about the wells (aggregation / temporal / comparative / descriptive)…")
        if q:
            st.session_state.history.append({"role": "user", "content": q})
            with st.spinner("thinking…"):
                res = st.session_state.engine.ask(q)
            st.session_state.history.append({"role": "assistant", "content": res.answer})
            st.session_state.last = res
            st.rerun()

    with cite_col:
        st.caption("Sources / result")
        res = st.session_state.get("last")
        if res:
            st.write(f"**Route:** {res.kind}")
            if res.table is not None and not res.table.empty:
                st.dataframe(res.table, use_container_width=True, height=240)
            for i, c in enumerate(res.citations, 1):
                st.markdown(f"**[{i}]** {c.wellbore_id} · {c.report_date} · {c.section}")
                st.caption(c.snippet)
            if st.button("📌 Pin answer to findings board"):
                st.session_state.board.append({"q": res.question, "a": res.answer})

        st.divider()
        st.caption("📋 Findings board")
        for item in st.session_state.board:
            st.markdown(f"- **{item['q']}** → {item['a'][:160]}")


# ================================ main ==================================== #
st.title("🛢️ DDR AI — Daily Drilling Report Intelligence")
t1, t2, t3 = st.tabs(["Report Browser", "Well Dashboard", "QA Chat"])
with t1:
    tab_report_browser()
with t2:
    tab_dashboard()
with t3:
    tab_qa()
