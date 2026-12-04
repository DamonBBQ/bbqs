from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.capture import (
    ArraySource,
    CaptureError,
    ImageSource,
    VideoFileSource,
    create_source,
    crop_frame,
)
from core.config import CaptureConfig


def test_array_source():
    frames = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(2)]
    source = ArraySource(frames)
    assert source.read() is not None
    assert source.read() is not None
    assert source.read() is None


def test_crop_frame():
    frame = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    cropped = crop_frame(frame, (2, 1, 3, 2))
    assert cropped.shape == (2, 3, 3)
    assert np.array_equal(cropped, frame[1:3, 2:5])
    assert np.array_equal(crop_frame(frame, (0, 0, 0, 0)), frame)


def test_image_source(tmp_path):
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), np.full((32, 48, 3), 127, dtype=np.uint8))
    source = ImageSource(path)
    frame = source.read()
    assert frame is not None and frame.shape == (32, 48, 3)
    assert source.read() is None


def test_create_source_for_image(tmp_path):
    path = tmp_path / "frame.jpg"
    cv2.imwrite(str(path), np.zeros((20, 20, 3), dtype=np.uint8))
    source = create_source(CaptureConfig(source="file", file=str(path)))
    assert isinstance(source, ImageSource)


def test_missing_file_raises(tmp_path):
    with pytest.raises(CaptureError):
        create_source(CaptureConfig(source="file", file=str(tmp_path / "nope.mp4")))


def test_video_file_source(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
    )
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    for index in range(3):
        frame = np.full((48, 64, 3), index * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    source = VideoFileSource(path)
    frames = []
    while True:
        frame = source.read()
        if frame is None:
            break
        frames.append(frame)
    source.close()
    assert len(frames) == 3
    assert frames[0].shape == (48, 64, 3)
