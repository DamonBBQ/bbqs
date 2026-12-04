"""Letterbox preprocessing for YOLO-family ONNX models.

The reference ``Preprocessor.letterbox`` padded the *original* image without
resizing it, so every non-640 input produced a wrong blob.  This version
resizes first, pads to the model input, and returns the ratio/padding needed to
map boxes back to the original frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxMeta:
    ratio: float
    pad_x: float
    pad_y: float


class Preprocessor:
    def __init__(self, input_size: tuple[int, int] = (640, 640), pad_value: int = 114) -> None:
        width, height = input_size
        if width <= 0 or height <= 0:
            raise ValueError("input_size must be positive")
        self.input_size = (int(width), int(height))
        self.pad_value = int(pad_value)

    def letterbox(self, image: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected a BGR HxWx3 image")
        height, width = image.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("empty image")

        target_w, target_h = self.input_size
        ratio = min(target_w / width, target_h / height)
        new_w = max(1, int(round(width * ratio)))
        new_h = max(1, int(round(height * ratio)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = target_w - new_w
        pad_h = target_h - new_h
        pad_x = pad_w // 2
        pad_y = pad_h // 2
        canvas = np.full((target_h, target_w, 3), self.pad_value, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, LetterboxMeta(ratio=ratio, pad_x=float(pad_x), pad_y=float(pad_y))

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        padded, meta = self.letterbox(image)
        blob = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None, ...])
        return blob, meta
