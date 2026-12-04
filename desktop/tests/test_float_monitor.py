from __future__ import annotations

import numpy as np

from core.float_monitor import FloatMonitor


def frame_with_square(y: int, size: int = 100, square: int = 8) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[y : y + square, 46 : 46 + square] = 255
    return frame


def test_detects_downward_dip():
    monitor = FloatMonitor(dip_threshold=6.0, cooldown=1.5)
    assert monitor.update(frame_with_square(20), timestamp=1.0) is None
    assert monitor.update(frame_with_square(20), timestamp=1.1) is None
    event = monitor.update(frame_with_square(45), timestamp=1.2)
    assert event is not None
    assert event.delta_y == 25.0
    assert event.area >= 16


def test_cooldown_suppresses_repeated_events():
    monitor = FloatMonitor(dip_threshold=6.0, cooldown=5.0)
    monitor.update(frame_with_square(10), timestamp=1.0)
    assert monitor.update(frame_with_square(40), timestamp=1.1) is not None
    assert monitor.update(frame_with_square(70), timestamp=1.2) is None
    assert monitor.update(frame_with_square(90), timestamp=1.3) is None


def test_uniform_frame_resets_tracking():
    monitor = FloatMonitor(dip_threshold=6.0)
    monitor.update(frame_with_square(10), timestamp=1.0)
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert monitor.update(blank, timestamp=1.1) is None
    assert monitor.update(frame_with_square(50), timestamp=1.2) is None


def test_region_of_interest_ignores_outside_blob():
    monitor = FloatMonitor(roi=(40, 0, 20, 40), dip_threshold=3.0)
    outside = frame_with_square(80)
    assert monitor.update(outside, timestamp=1.0) is None
    assert monitor.update(outside, timestamp=1.1) is None
