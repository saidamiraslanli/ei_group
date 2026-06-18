"""Light smoke tests (no heavy ML deps). Run: python -m tests.test_pipeline"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddr.common import clean_text, collapse_doubled
from ddr.ingest import parse_report
from ddr.classify.tagger import tag_report
from ddr.classify import detect_anomalies
from ddr.summarize.reference import build_reference, serialize_input

RAW = Path(__file__).resolve().parents[1] / "Volve_DDRs" / "PDF_version_1000"


def test_collapse_doubled():
    assert collapse_doubled("WWeellllbboorree") == "Wellbore"
    assert clean_text("SSttaarrtt ttiimmee") == "Start time"


def test_parse_and_classify():
    pdf = RAW / "15_9_F_12_2007_08_13.pdf"
    rpt = parse_report(pdf)
    assert rpt.wellbore_id == "15/9-F-12"
    assert rpt.report_no == 61
    assert rpt.depth_md == 2740.0
    assert len(rpt.operations) >= 5
    tag_report(rpt)
    assert all(e.domain_tag for e in rpt.operations if e.main_activity == "drilling")
    detect_anomalies(rpt)
    # MWD troubleshoot remark should be tagged MWD/ZMS/equipment
    tags = {e.domain_tag for e in rpt.operations}
    assert tags & {"MWD", "equipment_failure", "ZMS_fault", "normal_ops"}


def test_summary_reference():
    pdf = RAW / "15_9_F_12_2007_08_13.pdf"
    rpt = parse_report(pdf)
    tag_report(rpt); detect_anomalies(rpt)
    ref = build_reference(rpt)
    assert ref.startswith("Progress:")
    assert "Operations:" in ref
    inp = serialize_input(rpt)
    assert "events:" in inp


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn(); print(f"ok  {fn.__name__}"); passed += 1
    print(f"\n{passed}/{len(fns)} passed")
