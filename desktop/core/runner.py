"""The capture → detect → draw → (preview/record) loop."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.capture import create_source
from core.config import AppConfig
from core.overlay import FpsMeter, FramePacer, PreviewWindow, VideoRecorder, draw_detections
from models import create_detector
from models.types import Detection

logger = logging.getLogger(__name__)

FrameCallback = Callable[[int, list[Detection], float], None]
LogCallback = Callable[[str], None]


@dataclass
class RunStats:
    frames: int = 0
    detections: int = 0
    elapsed: float = 0.0
    source: str = ""
    model: str = ""
    recorded: str = ""

    @property
    def avg_fps(self) -> float:
        return self.frames / self.elapsed if self.elapsed > 0 else 0.0

    def summary(self) -> str:
        lines = [
            f"frames={self.frames} detections={self.detections} "
            f"elapsed={self.elapsed:.2f}s avg_fps={self.avg_fps:.2f}",
            f"source={self.source}",
            f"model={self.model}",
        ]
        if self.recorded:
            lines.append(f"recorded={self.recorded}")
        return "\n".join(lines)


def run_preview(
    config: AppConfig,
    *,
    show_window: bool = True,
    record: str | None = None,
    max_frames: int | None = None,
    stop_event: threading.Event | None = None,
    on_frame: FrameCallback | None = None,
    on_log: LogCallback | None = None,
) -> RunStats:
    source = create_source(config.capture)
    detector = create_detector(config.detector)
    detector.load()

    preview = PreviewWindow(config.preview.window_name) if show_window else None
    record_path = record if record is not None else config.preview.record
    recorder = VideoRecorder(record_path, source.fps) if record_path else None

    stats = RunStats(source=source.description, model=str(detector.model_path))
    meter = FpsMeter()
    pacer = FramePacer(source.fps)
    started = time.perf_counter()

    def log(message: str) -> None:
        logger.info(message)
        if on_log is not None:
            on_log(message)

    log(f"source: {source.description}")
    log(f"detector: {detector.info()}")
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                log("stop requested")
                break
            frame = source.read()
            if frame is None:
                break
            detections = detector.detect(frame)
            fps = meter.tick()
            annotated = draw_detections(
                frame,
                detections,
                draw_center=config.preview.draw_center,
                fps=fps if config.preview.show_fps else None,
            )
            if preview is not None and not preview.show(annotated):
                log("preview closed by user")
                break
            if recorder is not None:
                recorder.write(annotated)
            if on_frame is not None:
                on_frame(stats.frames, detections, fps)
            stats.frames += 1
            stats.detections += len(detections)
            if max_frames is not None and stats.frames >= max_frames:
                break
            if stats.frames % 30 == 0:
                log(f"frames={stats.frames} fps={fps:.1f} det={len(detections)}")
            pacer.wait()
    finally:
        stats.elapsed = time.perf_counter() - started
        source.close()
        if recorder is not None:
            recorder.close()
            stats.recorded = str(recorder.path)
        if preview is not None:
            preview.close()
    return stats


def image_detections(config: AppConfig, image_path: str | Path) -> list[Detection]:
    """Convenience helper for a single image (used by smoke tests/scripts)."""
    from core.capture import ImageSource

    detector = create_detector(config.detector)
    detector.load()
    source = ImageSource(Path(image_path), fps=config.capture.fps)
    try:
        frame = source.read()
        if frame is None:
            return []
        return detector.detect(frame)
    finally:
        source.close()
