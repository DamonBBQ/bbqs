"""A small, input-free float/bobber motion monitor.

The reference project advertised an "auto fish" loop with SendInput mouse and
keyboard automation.  This module deliberately keeps only the *visual* part:
it tracks the brightest blob inside a region of interest and reports when that
blob moves down by more than a threshold (a classic "float dips" signal).  It
never synthesises input, so it cannot automate gameplay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FloatEvent:
    timestamp: float
    delta_y: float
    center: tuple[float, float]
    area: int


class FloatMonitor:
    def __init__(
        self,
        roi: tuple[int, int, int, int] = (0, 0, 0, 0),
        dip_threshold: float = 6.0,
        min_area: int = 16,
        max_area_ratio: float = 0.25,
        cooldown: float = 1.5,
        min_contrast: int = 20,
    ) -> None:
        self.roi = tuple(int(value) for value in roi)
        self.dip_threshold = float(dip_threshold)
        self.min_area = int(min_area)
        self.max_area_ratio = float(max_area_ratio)
        self.cooldown = float(cooldown)
        self.min_contrast = int(min_contrast)
        self._previous_center: tuple[float, float] | None = None
        self._last_event = float("-inf")

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        x, y, width, height = self.roi
        if width <= 0 or height <= 0:
            return frame
        frame_h, frame_w = frame.shape[:2]
        x2, y2 = min(frame_w, x + width), min(frame_h, y + height)
        return frame[max(0, y) : y2, max(0, x) : x2]

    def update(self, frame: np.ndarray, timestamp: float | None = None) -> FloatEvent | None:
        now = time.monotonic() if timestamp is None else float(timestamp)
        roi = self._crop(frame)
        if roi.size == 0:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if int(gray.max()) - int(gray.min()) < self.min_contrast:
            self._previous_center = None
            return None

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._previous_center = None
            return None
        contour = max(contours, key=cv2.contourArea)
        area = int(cv2.contourArea(contour))
        if area < self.min_area or area > self.max_area_ratio * gray.size:
            return None
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return None
        center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        event = None
        if self._previous_center is not None:
            delta_y = center[1] - self._previous_center[1]
            if delta_y >= self.dip_threshold and now - self._last_event >= self.cooldown:
                event = FloatEvent(
                    timestamp=now,
                    delta_y=float(delta_y),
                    center=(float(center[0]), float(center[1])),
                    area=area,
                )
                self._last_event = now
        self._previous_center = center
        return event

    def reset(self) -> None:
        self._previous_center = None
