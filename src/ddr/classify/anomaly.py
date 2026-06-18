"""Anomaly detection on operation events + numeric parameters.

Two signal families:
  - rule signals: NPT/interruption, long-duration events, zero progress while drilling,
    equipment/ZMS faults, weather delays.
  - statistical: rolling z-score on durations (per report) flags outlier events.
NPT events are also summarized into Report.npt with a cause category.
"""
from __future__ import annotations

import re
import statistics
from typing import Optional

from ..common import load_config
from ..schema import NPTEvent, OperationEvent, Report

_CFG = load_config()["anomaly"]

# map domain tag / sub-activity -> NPT cause category
NPT_CAUSE = {
    "ZMS_fault": "control_system",
    "equipment_failure": "equipment",
    "weather_delay": "weather",
    "waiting": "waiting",
}
_NPT_MAIN = {"interruption"}


def _is_npt(ev: OperationEvent) -> bool:
    main = (ev.main_activity or "").lower()
    if main in _NPT_MAIN:
        return True
    if ev.domain_tag in ("equipment_failure", "ZMS_fault", "weather_delay"):
        return True
    return False


def _cause_category(ev: OperationEvent) -> str:
    if ev.domain_tag in NPT_CAUSE:
        return NPT_CAUSE[ev.domain_tag]
    rem = (ev.remark or "").lower()
    if re.search(r"weather|wind|heave|w\.o\.w", rem):
        return "weather"
    if re.search(r"fail|repair|break|leak|malfunction", rem):
        return "equipment"
    if re.search(r"wait", rem):
        return "waiting"
    sub = (ev.sub_activity or "").lower()
    if sub:
        return sub.replace(" ", "_")
    return "other"


def detect_anomalies(rpt: Report) -> Report:
    ops = rpt.operations
    if not ops:
        return rpt

    durations = [e.duration_hr for e in ops if e.duration_hr is not None]
    mean = statistics.mean(durations) if durations else 0.0
    stdev = statistics.pstdev(durations) if len(durations) > 1 else 0.0
    z_thr = _CFG["zscore_threshold"]
    long_thr = _CFG["long_event_hours"]

    npt_events: list[NPTEvent] = []
    for ev in ops:
        reasons: list[str] = []

        if _is_npt(ev):
            cause = _cause_category(ev)
            reasons.append(f"NPT:{cause}")
            npt_events.append(NPTEvent(
                cause_category=cause,
                duration_hr=ev.duration_hr or 0.0,
                description=ev.remark[:200],
            ))

        if ev.domain_tag in ("ZMS_fault", "equipment_failure"):
            reasons.append(f"fault:{ev.domain_tag}")

        if ev.duration_hr is not None and ev.duration_hr >= long_thr:
            reasons.append(f"long_event:{ev.duration_hr}h")

        # backward / stalled progress on an actual drilling-ahead event.
        # Only "drill" sub-activity with valid non-zero depths; strict backward,
        # or genuinely stalled (zero delta) for a long stretch -> flag.
        if (ev.sub_activity or "").lower() == "drill":
            df, dt, dur = ev.depth_from_md, ev.depth_to_md, ev.duration_hr or 0.0
            if df and dt and df > 0 and dt > 0:
                delta = dt - df
                if delta < 0:
                    reasons.append(f"backward_progress:{delta:.0f}m")
                elif delta == 0 and dur >= 3.0:
                    reasons.append(f"stalled_drilling:{dur:g}h")

        # statistical outlier on duration
        if stdev > 0 and ev.duration_hr is not None:
            z = (ev.duration_hr - mean) / stdev
            if z >= z_thr:
                reasons.append(f"duration_outlier:z={z:.1f}")

        if reasons:
            ev.is_anomaly = True
            ev.anomaly_reason = "; ".join(reasons)

    rpt.npt = npt_events
    return rpt
