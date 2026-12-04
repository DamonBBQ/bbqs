"""Detector factory and public model API."""

from __future__ import annotations

from core.config import DetectorConfig

from .base import BaseDetector, DetectorError
from .detector import OnnxDetector
from .types import Detection


def create_detector(config: DetectorConfig) -> BaseDetector:
    if config.backend == "onnx":
        return OnnxDetector(config)
    if config.backend == "ultralytics":
        from .yolo_omni import UltralyticsDetector

        return UltralyticsDetector(config)
    raise DetectorError(f"unknown detector backend: {config.backend}")


__all__ = ["BaseDetector", "DetectorError", "Detection", "OnnxDetector", "create_detector"]
