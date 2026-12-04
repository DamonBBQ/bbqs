"""Detector interface shared by the ONNX and ultralytics backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from .types import Detection


class DetectorError(RuntimeError):
    """Raised when a detector cannot be loaded or used."""


class BaseDetector(ABC):
    def __init__(self, model_path: str, class_names: tuple[str, ...] = ()) -> None:
        self.model_path = Path(model_path)
        self.class_names = class_names
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def names(self) -> tuple[str, ...]:
        return self.class_names

    @abstractmethod
    def load(self) -> None:
        """Load the model. Must be idempotent."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a BGR uint8 frame and return detections."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return human-readable backend information for ``--info``/logs."""
