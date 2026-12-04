"""Shared detection data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    """A single object detection in original image coordinates."""

    bbox: tuple[float, float, float, float]
    score: float
    class_id: int
    name: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(value, 2) for value in self.bbox],
            "score": round(self.score, 4),
            "class_id": self.class_id,
            "name": self.name,
            "center": [round(value, 2) for value in self.center],
        }
