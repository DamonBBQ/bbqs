from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from core.config import DetectorConfig
from models.detector import OnnxDetector
from models.base import DetectorError
from tests.helpers import make_dummy_onnx


def detector_config(model: Path, **overrides) -> DetectorConfig:
    values = {
        "backend": "onnx",
        "model": str(model),
        "imgsz": 64,
        "conf": 0.5,
        "providers": ("CPUExecutionProvider",),
    }
    values.update(overrides)
    return DetectorConfig(**values)


def test_onnx_detector_runs_end_to_end(tmp_path):
    pytest.importorskip("onnx")
    model = make_dummy_onnx(tmp_path / "dummy.onnx", size=64)
    detector = OnnxDetector(detector_config(model))
    detector.load()
    assert detector.loaded
    assert detector.input_size == (64, 64)
    assert len(detector.class_names) == 80

    detections = detector.detect(np.zeros((80, 100, 3), dtype=np.uint8))
    assert len(detections) == 1
    detection = detections[0]
    assert detection.name == "person"
    assert detection.score == pytest.approx(0.9, abs=1e-5)
    assert detection.bbox == pytest.approx((40.0, 30.625, 60.0, 50.625), abs=1e-3)
    assert detector.info()["backend"] == "onnx"


def test_missing_model_raises(tmp_path):
    detector = OnnxDetector(detector_config(tmp_path / "missing.onnx"))
    with pytest.raises(DetectorError, match="model not found"):
        detector.load()


def test_detect_before_load_raises(tmp_path):
    detector = OnnxDetector(detector_config(tmp_path / "missing.onnx"))
    with pytest.raises(DetectorError, match="not loaded"):
        detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.skipif(
    not os.environ.get("BBQS_VISION_MODEL"),
    reason="set BBQS_VISION_MODEL (and optionally BBQS_VISION_IMAGE) for a real-model smoke test",
)
def test_real_model_smoke():
    model = Path(os.environ["BBQS_VISION_MODEL"])
    image_path = os.environ.get("BBQS_VISION_IMAGE")
    detector = OnnxDetector(
        DetectorConfig(
            backend="onnx",
            model=str(model),
            imgsz=640,
            conf=0.25,
            providers=("CPUExecutionProvider",),
        )
    )
    detector.load()
    if image_path:
        import cv2

        frame = cv2.imread(image_path)
        assert frame is not None
    else:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert isinstance(detections, list)
    for detection in detections:
        assert detection.width > 0 and detection.height > 0
        assert 0.0 <= detection.score <= 1.0
