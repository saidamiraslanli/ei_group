"""Reference daily summaries (authored template) + structured model input.

`build_reference` encodes the author's summary style: a fixed 4-part structure
(Progress / Operations / Issues / Plan) derived deterministically from the
canonical Report. These serve as the human reference targets for fine-tuning and
for ROUGE-L / BERTScore evaluation. The model's job is to learn to reproduce this
structured summary from the *structured input* (`serialize_input`), NOT by copying
the PDF's own free-text summary (which is held out to avoid leakage).
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from ..schema import Report


def _fmt_depth(v: Optional[float]) -> str:
    return f"{v:.0f} m" if v is not None else "n/a"


def _dominant_activities(rpt: Report, k: int = 3) -> list[str]:
    counts = Counter()
    for e in rpt.operations:
        if e.main_activity:
            counts[e.main_activity] += (e.duration_hr or 0.0)
    return [a for a, _ in counts.most_common(k)]


def _key_tags(rpt: Report, k: int = 4) -> list[str]:
    counts = Counter(e.domain_tag for e in rpt.operations if e.domain_tag and e.domain_tag != "normal_ops")
    return [t for t, _ in counts.most_common(k)]


def build_reference(rpt: Report) -> str:
    parts: list[str] = []

    # 1. Progress
    prog = []
    if rpt.dist_drilled_m:
        prog.append(f"drilled {rpt.dist_drilled_m:.0f} m")
    prog.append(f"to {_fmt_depth(rpt.depth_md)} MD")
    if rpt.depth_tvd:
        prog.append(f"({_fmt_depth(rpt.depth_tvd)} TVD)")
    if rpt.hole_dia_in:
        prog.append(f'in {rpt.hole_dia_in:g}" hole')
    parts.append("Progress: " + " ".join(prog) + ".")

    # 2. Operations
    acts = _dominant_activities(rpt)
    if acts:
        tags = _key_tags(rpt)
        op_line = "Operations: " + ", ".join(acts)
        if tags:
            op_line += " (" + ", ".join(t.replace("_", " ") for t in tags) + ")"
        parts.append(op_line + ".")

    # 3. Issues / NPT
    if rpt.npt:
        npt_hr = sum(n.duration_hr for n in rpt.npt)
        causes = Counter(n.cause_category for n in rpt.npt)
        cause_str = ", ".join(f"{c} ({n})" for c, n in causes.most_common(3))
        parts.append(f"Issues: {npt_hr:.1f} h NPT — {cause_str}.")
    else:
        parts.append("Issues: none reported.")

    # 4. Plan
    if rpt.next_ops:
        plan = rpt.next_ops.replace("\n", " ").strip()
        parts.append(f"Plan: {plan[:200]}")

    return " ".join(parts)


def serialize_input(rpt: Report) -> str:
    """Compact structured serialization fed to the summarizer (no free-text leakage)."""
    lines = ["summarize drilling report:"]
    lines.append(f"wellbore: {rpt.wellbore_id}; date: {rpt.report_date}; report_no: {rpt.report_no}")
    lines.append(
        f"depth_md: {rpt.depth_md}; depth_tvd: {rpt.depth_tvd}; "
        f"dist_drilled_m: {rpt.dist_drilled_m}; hole_dia_in: {rpt.hole_dia_in}; rop_mph: {rpt.penetration_rate_mph}")
    # event roll-up
    rows = []
    for e in rpt.operations:
        rows.append(f"{e.main_activity}/{e.sub_activity}/{e.domain_tag} {e.duration_hr or 0:g}h")
    lines.append("events: " + "; ".join(rows[:25]))
    if rpt.npt:
        npt = "; ".join(f"{n.cause_category} {n.duration_hr:g}h" for n in rpt.npt[:10])
        lines.append("npt: " + npt)
    if rpt.next_ops:
        lines.append("planned: " + rpt.next_ops.replace("\n", " ")[:200])
    return "\n".join(lines)
