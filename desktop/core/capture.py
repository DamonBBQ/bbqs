"""Frame capture backends: OBS virtual camera, window, screen and files.

The reference project only described these sources in its README; no capture
code existed.  This module provides working implementations while keeping
optional dependencies (``mss``, ``PyGetWindow``) lazy so the detector can run
without them.
"""

from __future__ import annotations

import logging
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from core.config import CaptureConfig

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".bmp", ".dib", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class CaptureError(RuntimeError):
    """Raised when a capture source cannot be opened."""


def crop_frame(frame: np.ndarray, region: Sequence[int]) -> np.ndarray:
    x, y, width, height = (int(value) for value in region)
    if width <= 0 or height <= 0:
        return frame
    frame_h, frame_w = frame.shape[:2]
    x2 = min(frame_w, x + width)
    y2 = min(frame_h, y + height)
    x = max(0, min(x, frame_w))
    y = max(0, min(y, frame_h))
    if x2 <= x or y2 <= y:
        return frame
    return frame[y:y2, x:x2]


class FrameSource(ABC):
    def __init__(self, fps: float = 30.0, region: Sequence[int] = (0, 0, 0, 0)) -> None:
        self.fps = float(fps) if fps > 0 else 30.0
        self.region = tuple(int(value) for value in region)
        self.description = self.__class__.__name__

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or ``None`` when the source ends."""

    def close(self) -> None:
        """Release resources. Safe to call multiple times."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class ImageSource(FrameSource):
    def __init__(self, path: Path, fps: float = 30.0, region: Sequence[int] = (0, 0, 0, 0)) -> None:
        super().__init__(fps, region)
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise CaptureError(f"cannot read image: {path}")
        self._frame = frame
        self._used = False
        self.description = f"image:{path}"

    def read(self) -> np.ndarray | None:
        if self._used:
            return None
        self._used = True
        return crop_frame(self._frame.copy(), self.region)


class ArraySource(FrameSource):
    """Small in-memory source used by tests and offline demos."""

    def __init__(self, frames: Iterable[np.ndarray], fps: float = 30.0) -> None:
        super().__init__(fps, (0, 0, 0, 0))
        self._frames = [np.asarray(frame).copy() for frame in frames]
        self._index = 0
        self.description = f"array:{len(self._frames)} frames"

    def read(self) -> np.ndarray | None:
        if self._index >= len(self._frames):
            return None
        frame = self._frames[self._index]
        self._index += 1
        return frame


class _OpenCvSource(FrameSource):
    def __init__(
        self,
        capture: cv2.VideoCapture,
        description: str,
        fps: float,
        region: Sequence[int],
    ) -> None:
        super().__init__(fps, region)
        self._capture = capture
        self.description = description

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return crop_frame(frame, self.region)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None  # type: ignore[assignment]


class CameraSource(_OpenCvSource):
    def __init__(
        self,
        device_index: int,
        fps: float = 30.0,
        region: Sequence[int] = (0, 0, 0, 0),
        label: str = "camera",
    ) -> None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
        capture = (
            cv2.VideoCapture(device_index, backend)
            if backend
            else cv2.VideoCapture(device_index)
        )
        if not capture.isOpened():
            capture.release()
            raise CaptureError(
                f"cannot open {label} index {device_index}. On Windows install OBS "
                "and start 'Start Virtual Camera'; use --device-index to pick the "
                "right DirectShow device."
            )
        super().__init__(
            capture,
            f"{label}:{device_index}",
            fps=fps,
            region=region,
        )


class VideoFileSource(_OpenCvSource):
    def __init__(self, path: Path, fps: float = 30.0, region: Sequence[int] = (0, 0, 0, 0)) -> None:
        if not path.is_file():
            raise CaptureError(f"video file not found: {path}")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise CaptureError(f"cannot open video file: {path}")
        native_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        super().__init__(
            capture,
            f"file:{path}",
            fps=float(native_fps) if native_fps > 0 else fps,
            region=region,
        )


class ScreenSource(FrameSource):
    def __init__(self, fps: float = 30.0, region: Sequence[int] = (0, 0, 0, 0)) -> None:
        super().__init__(fps, region)
        try:
            import mss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CaptureError(
                "the screen source needs mss: pip install mss"
            ) from exc
        self._sct = mss.mss()
        monitors = self._sct.monitors
        if len(monitors) < 2:
            self._sct.close()
            raise CaptureError("no screen monitor detected")
        x, y, width, height = self.region
        self._bbox = (
            {"left": x, "top": y, "width": width, "height": height}
            if width > 0 and height > 0
            else dict(monitors[1])
        )
        self.description = (
            f"screen:{self._bbox['width']}x{self._bbox['height']}"
            f"+{self._bbox['left']}+{self._bbox['top']}"
        )

    def read(self) -> np.ndarray | None:
        shot = self._sct.grab(self._bbox)
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
        return np.ascontiguousarray(frame)

    def close(self) -> None:
        if getattr(self, "_sct", None) is not None:
            self._sct.close()
            self._sct = None


class WindowSource(FrameSource):
    """Windows-only capture of a window by title substring."""

    def __init__(
        self,
        title: str,
        fps: float = 30.0,
        region: Sequence[int] = (0, 0, 0, 0),
    ) -> None:
        super().__init__(fps, region)
        if sys.platform != "win32":
            raise CaptureError("window capture is implemented for Windows only")
        try:
            import mss  # type: ignore[import-not-found]
            import pygetwindow  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CaptureError(
                "window capture needs mss and PyGetWindow: pip install mss PyGetWindow"
            ) from exc
        windows = [
            window
            for window in pygetwindow.getWindowsWithTitle(title)
            if window.width > 0 and window.height > 0
        ]
        if not windows:
            raise CaptureError(f"no visible window containing {title!r}")
        self._sct = mss.mss()
        self._window = windows[0]
        self._last_bounds = (0, 0, 0, 0)
        self._last_refresh = 0.0
        self.description = f"window:{self._window.title}"

    def _bounds(self) -> tuple[int, int, int, int]:
        now = time.monotonic()
        if now - self._last_refresh > 1.0 or self._last_bounds[2] <= 0:
            window = self._window
            if window.isMinimized:
                raise CaptureError("target window is minimized")
            self._last_bounds = (
                int(window.left),
                int(window.top),
                int(window.width),
                int(window.height),
            )
            self._last_refresh = now
        return self._last_bounds

    def read(self) -> np.ndarray | None:
        left, top, width, height = self._bounds()
        bbox = {"left": left, "top": top, "width": width, "height": height}
        shot = self._sct.grab(bbox)
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
        frame = np.ascontiguousarray(frame)
        return crop_frame(frame, self.region)

    def close(self) -> None:
        if getattr(self, "_sct", None) is not None:
            self._sct.close()
            self._sct = None


def create_source(config: CaptureConfig) -> FrameSource:
    source = config.source
    if source == "file":
        if not config.file:
            raise CaptureError("capture.file is required for source 'file'")
        path = Path(config.file)
        if path.suffix.lower() in IMAGE_SUFFIXES:
            return ImageSource(path, fps=config.fps, region=config.region)
        return VideoFileSource(path, fps=config.fps, region=config.region)
    if source == "obs":
        return CameraSource(
            config.device_index,
            fps=config.fps,
            region=config.region,
            label="OBS virtual camera",
        )
    if source == "screen":
        return ScreenSource(fps=config.fps, region=config.region)
    if source == "window":
        return WindowSource(
            config.window_title,
            fps=config.fps,
            region=config.region,
        )
    raise CaptureError(f"unknown capture source: {source}")


def probe_cameras(max_index: int = 4, backend: int | None = None) -> list[str]:
    """Return ``index: WxH`` strings for cameras that can deliver a frame."""
    if backend is None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
    found: list[str] = []
    for index in range(max_index + 1):
        capture = (
            cv2.VideoCapture(index, backend)
            if backend
            else cv2.VideoCapture(index)
        )
        try:
            if not capture.isOpened():
                continue
            ok, frame = capture.read()
            if ok and frame is not None:
                found.append(f"{index}: {frame.shape[1]}x{frame.shape[0]}")
        finally:
            capture.release()
    return found
