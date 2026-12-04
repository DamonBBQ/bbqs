from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config import AppConfig, CaptureConfig, DetectorConfig, PreviewConfig
from core.runner import run_preview
from tests.helpers import make_dummy_onnx


def make_image(path: Path) -> Path:
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :, 1] = 80
    cv2.imwrite(str(path), image)
    return path


def test_run_preview_with_dummy_model(tmp_path):
    pytest.importorskip("onnx")
    model = make_dummy_onnx(tmp_path / "dummy.onnx", size=64)
    image = make_image(tmp_path / "frame.png")
    output = tmp_path / "out.mp4"
    config = AppConfig(
        capture=CaptureConfig(source="file", file=str(image), fps=30),
        detector=DetectorConfig(
            backend="onnx",
            model=str(model),
            imgsz=64,
            conf=0.5,
            providers=("CPUExecutionProvider",),
        ),
        preview=PreviewConfig(
            window_name="test-preview",
            draw_center=True,
            show_fps=False,
            record="",
        ),
    )
    stats = run_preview(
        config,
        show_window=False,
        record=str(output),
        max_frames=1,
    )
    assert stats.frames == 1
    assert stats.detections == 1
    assert stats.avg_fps > 0
    assert output.is_file() and output.stat().st_size > 0
