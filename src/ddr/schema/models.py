"""Canonical DDR schema (Pydantic v2)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class OperationEvent(BaseModel):
    """One row of the Operations table = one drilling event."""
    seq: int
    time_from: Optional[str] = None          # "HH:MM"
    time_to: Optional[str] = None
    duration_hr: Optional[float] = None
    depth_from_md: Optional[float] = None
    depth_to_md: Optional[float] = None
    main_activity: Optional[str] = None       # level 1 (from DDR)
    sub_activity: Optional[str] = None        # level 2 (from DDR)
    state: Optional[str] = None               # e.g. ok / npt
    remark: str = ""
    domain_tag: Optional[str] = None          # level 3 (inferred, NLP)
    tag_method: Optional[str] = None          # rule | zero_shot | embedding
    is_anomaly: bool = False
    anomaly_reason: Optional[str] = None


class GasReadings(BaseModel):
    total_gas: Optional[float] = None
    c1: Optional[float] = None
    c2: Optional[float] = None
    c3: Optional[float] = None
    c4: Optional[float] = None
    c5: Optional[float] = None
    background: Optional[float] = None
    connection: Optional[float] = None
    trip: Optional[float] = None


class GasPeak(BaseModel):
    """One row of the gas-peaks table: a gas reading at a depth interval."""
    depth_md: Optional[float] = None
    gas_class: Optional[str] = None        # connection gas / drilling gas peak / trip gas
    highest_gas_pct: Optional[float] = None
    c1: Optional[float] = None             # ppm
    c2: Optional[float] = None
    c3: Optional[float] = None
    c4: Optional[float] = None
    c5: Optional[float] = None


class MudProperties(BaseModel):
    weight: Optional[float] = None            # sg or ppg (normalized to sg)
    funnel_visc: Optional[float] = None
    pv: Optional[float] = None
    yp: Optional[float] = None
    ph: Optional[float] = None
    chlorides: Optional[float] = None
    fluid_loss: Optional[float] = None
    mud_type: Optional[str] = None


class BitBHA(BaseModel):
    bit_no: Optional[str] = None
    bit_type: Optional[str] = None
    bit_size_in: Optional[float] = None
    nozzles: Optional[str] = None
    component: Optional[str] = None


class PorePressure(BaseModel):
    pore_pressure_sg: Optional[float] = None
    frac_gradient_sg: Optional[float] = None
    ecd_sg: Optional[float] = None
    formation_strength_sg: Optional[float] = None


class NPTEvent(BaseModel):
    cause_category: str = "unknown"
    duration_hr: float = 0.0
    description: str = ""


class Report(BaseModel):
    # identity
    source_file: str
    well_id: Optional[str] = None             # e.g. "15/9-19"
    wellbore_id: Optional[str] = None         # e.g. "15/9-F-12"
    report_no: Optional[int] = None
    report_date: Optional[date] = None
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None
    page_count: int = 0

    # depths / progress
    depth_md: Optional[float] = None
    depth_tvd: Optional[float] = None
    dist_drilled_m: Optional[float] = None
    penetration_rate_mph: Optional[float] = None
    hole_dia_in: Optional[float] = None
    depth_last_casing_md: Optional[float] = None

    # context
    status: Optional[str] = None
    operator: Optional[str] = None
    rig_name: Optional[str] = None
    drilling_contractor: Optional[str] = None
    spud_date: Optional[date] = None

    # structured blocks
    operations: list[OperationEvent] = Field(default_factory=list)
    mud: Optional[MudProperties] = None
    gas: Optional[GasReadings] = None
    gas_peaks: list[GasPeak] = Field(default_factory=list)
    bit_bha: list[BitBHA] = Field(default_factory=list)
    pore_pressure: Optional[PorePressure] = None
    npt: list[NPTEvent] = Field(default_factory=list)

    # text
    summary_activities: Optional[str] = None      # built-in human summary (baseline only)
    next_ops: Optional[str] = None
    raw_sections: dict[str, str] = Field(default_factory=dict)

    # generated
    generated_summary: Optional[str] = None

    def has_anomaly(self) -> bool:
        return any(op.is_anomaly for op in self.operations)
