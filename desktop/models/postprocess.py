"""Decode raw YOLO outputs into :class:`Detection` objects.

Supported layouts:

* ``yolov8``  – ``(1, 4 + nc, anchors)`` as exported by Ultralytics YOLOv8/v11
  and YOLO-Omni (``cx, cy, w, h`` + per-class scores).
* ``yolov5``  – ``(1, 5 + nc, anchors)`` with an objectness column.
* ``decoded`` – ``(1, N, 6)`` rows of ``cx, cy, w, h, score, class``.
"""

from __future__ import annotations

import numpy as np

from .preprocess import LetterboxMeta
from .types import Detection
from .utils import clip_boxes, nms, xywh2xyxy


class PostprocessError(ValueError):
    pass


class Postprocessor:
    def __init__(
        self,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        class_names: tuple[str, ...] = (),
        layout: str = "auto",
    ) -> None:
        if layout not in ("auto", "yolov8", "yolov5", "decoded"):
            raise ValueError(f"unsupported layout: {layout}")
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        self.class_names = tuple(class_names)
        self.layout = layout

    def _guess_layout(self, array: np.ndarray) -> str:
        if array.shape[1] == 6 and array.shape[0] > 6:
            return "decoded"
        names = len(self.class_names)
        if names:
            for dimension in array.shape:
                if dimension == 4 + names:
                    return "yolov8"
                if dimension == 5 + names:
                    return "yolov5"
        if array.shape[0] < array.shape[1]:
            channels, anchors = array.shape
        else:
            anchors, channels = array.shape
        if channels == 6:
            return "decoded"
        if channels == 84:
            return "yolov8"
        if channels == 85:
            return "yolov5"
        if array.shape[0] < array.shape[1]:
            return "yolov8"
        if array.shape[1] == 6:
            return "decoded"
        raise PostprocessError(
            f"cannot infer output layout from shape {array.shape}; "
            "set detector.layout explicitly"
        )

    def _split(
        self, array: np.ndarray, layout: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if layout == "decoded":
            if array.shape[1] != 6:
                if array.shape[0] == 6 and array.shape[1] > 6:
                    array = array.T
                else:
                    raise PostprocessError(
                        f"decoded layout expects Nx6 rows, got {array.shape}"
                    )
            boxes = array[:, :4]
            scores = array[:, 4]
            class_ids = array[:, 5]
            return boxes, scores, class_ids

        expected_channels = (
            4 + len(self.class_names) if layout == "yolov8" else 5 + len(self.class_names)
        )
        if self.class_names and array.shape[0] == expected_channels and array.shape[1] != expected_channels:
            array = array.T
        elif not self.class_names and array.shape[0] < array.shape[1]:
            array = array.T
        if array.shape[1] < 5:
            raise PostprocessError(f"yolo layout needs at least 5 columns, got {array.shape}")
        boxes = array[:, :4]
        if layout == "yolov8":
            class_scores = array[:, 4:]
            scores = class_scores.max(axis=1)
            class_ids = class_scores.argmax(axis=1)
        else:
            objectness = array[:, 4]
            class_scores = array[:, 5:]
            scores = objectness * class_scores.max(axis=1)
            class_ids = class_scores.argmax(axis=1)
        return boxes, scores, class_ids

    def decode(
        self,
        predictions: np.ndarray,
        meta: LetterboxMeta,
        original_shape: tuple[int, int],
    ) -> list[Detection]:
        array = np.asarray(predictions, dtype=np.float32)
        if array.ndim == 3:
            if array.shape[0] != 1:
                raise PostprocessError(f"expected batch size 1, got {array.shape[0]}")
            array = array[0]
        if array.ndim != 2:
            raise PostprocessError(f"expected a 2-D output, got shape {array.shape}")

        layout = self.layout if self.layout != "auto" else self._guess_layout(array)
        boxes, scores, class_ids = self._split(array, layout)

        scores = np.asarray(scores, dtype=np.float32)
        class_ids = np.asarray(class_ids).astype(np.int32)
        finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
        keep_mask = finite & (scores >= self.conf_threshold)
        if not np.any(keep_mask):
            return []
        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        class_ids = class_ids[keep_mask]

        boxes = xywh2xyxy(boxes)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - meta.pad_x) / meta.ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - meta.pad_y) / meta.ratio

        height, width = original_shape
        boxes = clip_boxes(boxes, width, height)
        valid = (boxes[:, 2] - boxes[:, 0] > 1.0) & (boxes[:, 3] - boxes[:, 1] > 1.0)
        boxes = boxes[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]
        if not scores.size:
            return []

        kept: list[int] = []
        for class_id in np.unique(class_ids):
            indices = np.where(class_ids == class_id)[0]
            local = nms(boxes[indices], scores[indices], self.iou_threshold)
            kept.extend(indices[local].tolist())
        if len(kept) > self.max_detections:
            kept = sorted(kept, key=lambda index: scores[index], reverse=True)[
                : self.max_detections
            ]

        names = self.class_names
        results: list[Detection] = []
        for index in kept:
            class_id = int(class_ids[index])
            if names:
                name = names[class_id] if 0 <= class_id < len(names) else f"class_{class_id}"
            else:
                name = f"class_{class_id}"
            results.append(
                Detection(
                    bbox=tuple(float(value) for value in boxes[index]),  # type: ignore[arg-type]
                    score=float(scores[index]),
                    class_id=class_id,
                    name=name,
                )
            )
        results.sort(key=lambda detection: detection.score, reverse=True)
        return results
