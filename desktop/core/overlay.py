"""Drawing, preview window, recording and timing helpers."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from models.types import Detection

logger = logging.getLogger(__name__)

_PALETTE = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
)


def color_for(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[int(class_id) % len(_PALETTE)]


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    draw_center: bool = True,
    fps: float | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        color = color_for(detection.class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.name} {detection.score:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        label_y = max(text_h + 4, y1)
        cv2.rectangle(
            canvas,
            (x1, label_y - text_h - 4),
            (x1 + text_w + 4, label_y + baseline),
            color,
            thickness=-1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 2, label_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if draw_center:
            cx, cy = (int(round(value)) for value in detection.center)
            if 0 <= cx < width and 0 <= cy < height:
                cv2.circle(canvas, (cx, cy), 4, color, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx - 8, cy), (cx + 8, cy), color, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - 8), (cx, cy + 8), color, 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(
            canvas,
            f"{fps:.1f} FPS  det={len(detections)}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


class PreviewWindow:
    def __init__(self, name: str = "DeltaForce OBS Locker Preview") -> None:
        self.name = name
        try:
            cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise RuntimeError(
                "cannot create a preview window (no display?). Use --no-window or "
                "run with a desktop session."
            ) from exc

    def show(self, frame: np.ndarray) -> bool:
        try:
            cv2.imshow(self.name, frame)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error as exc:
            raise RuntimeError("preview window failed (display closed?)") from exc
        if key in (27, ord("q")):
            return False
        try:
            if cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        return True

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.name)
            cv2.waitKey(1)
        except cv2.error:
            pass


class VideoRecorder:
    """Write annotated frames to an MP4/MKV file (useful without OBS)."""

    def __init__(self, path: str | Path, fps: float) -> None:
        self.path = Path(path)
        self.fps = float(fps) if fps > 0 else 30.0
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None

    def write(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (width, height)
            )
            if not self._writer.isOpened():
                raise RuntimeError(
                    f"cannot open video writer for {self.path} "
                    "(try a .mp4 path with an available codec)"
                )
            self._size = (width, height)
            logger.info("recording to %s (%dx%d @ %.1f fps)", self.path, width, height, self.fps)
        elif self._size != (width, height):
            raise RuntimeError("frame size changed during recording")
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class FpsMeter:
    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = float(smoothing)
        self._last = time.perf_counter()
        self._fps: float | None = None
        self.frame_count = 0

    def tick(self) -> float:
        now = time.perf_counter()
        elapsed = now - self._last
        self._last = now
        self.frame_count += 1
        if elapsed > 0:
            instant = 1.0 / elapsed
            self._fps = instant if self._fps is None else (
                self.smoothing * self._fps + (1.0 - self.smoothing) * instant
            )
        return self._fps or 0.0

    @property
    def fps(self) -> float:
        return self._fps or 0.0


class FramePacer:
    def __init__(self, fps: float) -> None:
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self._next = time.perf_counter()

    def wait(self) -> None:
        if self.interval <= 0:
            return
        self._next += self.interval
        now = time.perf_counter()
        if self._next > now:
            time.sleep(self._next - now)
        elif now - self._next > self.interval * 2:
            self._next = now
