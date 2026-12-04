from __future__ import annotations

from core.config import load_config
from utils.doctor import collect_report


def test_doctor_report_contains_key_sections():
    report = collect_report(load_config())
    assert "python" in report
    assert "onnxruntime" in report
    assert "yolo-omni" in report
    assert "capture" in report
