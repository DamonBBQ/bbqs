from __future__ import annotations

import numpy as np
import pytest

from models.preprocess import Preprocessor


def test_letterbox_resizes_and_pads():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    blob, meta = Preprocessor((640, 640))(image)
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert meta.ratio == pytest.approx(1.0)
    assert meta.pad_x == pytest.approx(0.0)
    assert meta.pad_y == pytest.approx(80.0)


def test_letterbox_width_limited():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, meta = Preprocessor((640, 640)).letterbox(image)
    assert padded.shape == (640, 640, 3)
    assert meta.ratio == pytest.approx(3.2)
    assert meta.pad_y == pytest.approx(160.0)
    assert meta.pad_x == 0.0


def test_bgr_to_rgb_and_normalisation():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # pure blue in BGR
    blob, _ = Preprocessor((64, 64))(image)
    assert blob[0, 2].mean() == pytest.approx(1.0, abs=1e-6)
    assert blob[0, 0].mean() == pytest.approx(0.0, abs=1e-6)
    assert blob[0, 1].mean() == pytest.approx(0.0, abs=1e-6)


def test_invalid_image_rejected():
    with pytest.raises(ValueError):
        Preprocessor((64, 64))(np.zeros((10, 10), dtype=np.uint8))
