"""ONNX Runtime detector for YOLO-family models.

This replaces the reference ``Detector`` that returned ``np.random.randn``
predictions: real inference, real postprocessing, configurable execution
providers and class metadata read from the ONNX file when available.
"""

from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np

from core.config import DetectorConfig

from .base import BaseDetector, DetectorError
from .classes import COCO_CLASSES
from .postprocess import Postprocessor
from .preprocess import Preprocessor
from .types import Detection

logger = logging.getLogger(__name__)


def _names_from_metadata(session: Any) -> tuple[str, ...]:
    try:
        metadata = session.get_modelmeta().custom_metadata_map
    except Exception:  # pragma: no cover - defensive for exotic providers
        return ()
    raw = metadata.get("names")
    if not raw:
        return ()
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return ()
    if isinstance(parsed, dict):
        return tuple(str(parsed[key]) for key in sorted(parsed, key=int))
    if isinstance(parsed, (list, tuple)):
        return tuple(str(item) for item in parsed)
    return ()


class OnnxDetector(BaseDetector):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config.model, config.class_names)
        self.config = config
        self.session: Any = None
        self.input_name = ""
        self.input_size = (config.imgsz, config.imgsz)
        self.providers: tuple[str, ...] = ()
        self._preprocessor = Preprocessor(self.input_size)
        self._postprocessor = Postprocessor(
            conf_threshold=config.conf,
            iou_threshold=config.iou,
            class_names=COCO_CLASSES,
            layout=config.layout,
        )

    def load(self) -> None:
        if self._loaded:
            return
        if not self.model_path.is_file():
            raise DetectorError(
                f"model not found: {self.model_path}\n"
                "Place an exported .onnx model there (see desktop/README.md) or "
                "pass --model."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DetectorError(
                "onnxruntime is required for the onnx backend: pip install onnxruntime"
            ) from exc

        available = set(ort.get_available_providers())
        requested = [provider for provider in self.config.providers if provider in available]
        missing = [provider for provider in self.config.providers if provider not in available]
        if missing:
            logger.warning("ONNX Runtime providers unavailable: %s", ", ".join(missing))
        if not requested:
            requested = ["CPUExecutionProvider"]
        if "CPUExecutionProvider" not in requested:
            requested.append("CPUExecutionProvider")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.config.intra_op_threads > 0:
            options.intra_op_num_threads = self.config.intra_op_threads

        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=requested
            )
        except Exception as exc:
            raise DetectorError(f"failed to load ONNX model {self.model_path}: {exc}") from exc

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_size = (int(shape[3]), int(shape[2]))
        else:
            self.input_size = (self.config.imgsz, self.config.imgsz)
        self._preprocessor = Preprocessor(self.input_size)

        metadata_names = _names_from_metadata(self.session)
        names = metadata_names or (self.config.class_names or COCO_CLASSES)
        self.class_names = tuple(names)
        self._postprocessor = Postprocessor(
            conf_threshold=self.config.conf,
            iou_threshold=self.config.iou,
            class_names=self.class_names,
            layout=self.config.layout,
        )
        self.providers = tuple(self.session.get_providers())
        self._loaded = True
        logger.info(
            "ONNX model loaded: %s (input %dx%d, %d classes, providers=%s)",
            self.model_path,
            self.input_size[0],
            self.input_size[1],
            len(self.class_names),
            ", ".join(self.providers),
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if not self._loaded or self.session is None:
            raise DetectorError("model not loaded; call load() first")
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise DetectorError("detect() expects a BGR HxWx3 frame")
        blob, meta = self._preprocessor(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        if not outputs:
            raise DetectorError("model returned no outputs")
        return self._postprocessor.decode(outputs[0], meta, frame.shape[:2])

    def info(self) -> dict[str, Any]:
        return {
            "backend": "onnx",
            "model": str(self.model_path),
            "loaded": self._loaded,
            "input_size": self.input_size,
            "classes": len(self.class_names),
            "providers": self.providers,
            "layout": self.config.layout,
        }
