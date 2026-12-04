"""Integration with the ``z637826/yolo-omni`` detector.

The reference repository declared yolo-omni as a git submodule in
``.gitmodules`` but never initialised or imported it.  Here the submodule is
pinned and the detector can either:

* consume an ONNX file exported from yolo-omni through the regular
  :class:`models.detector.OnnxDetector` (recommended, no PyTorch needed), or
* import the submodule's ``ultralytics`` package directly and run ``.pt``
  weights through :class:`UltralyticsDetector` (optional, requires torch).

yolo-omni is AGPL-3.0; see ``third_party/yolo-omni`` and the README.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from core.config import DetectorConfig

from .base import BaseDetector, DetectorError
from .types import Detection

YOLO_OMNI_URL = "https://github.com/z637826/yolo-omni"
SUBMODULE_RELATIVE_PATH = Path("third_party") / "yolo-omni"


def repo_root() -> Path:
    override = os.environ.get("OBS_LOCKER_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def submodule_path() -> Path:
    return repo_root() / SUBMODULE_RELATIVE_PATH


def _read_version(path: Path) -> str | None:
    init_file = path / "ultralytics" / "__init__.py"
    if not init_file.is_file():
        return None
    try:
        content = init_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
    return match.group(1) if match else None


def _read_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def status() -> dict[str, Any]:
    path = submodule_path()
    initialized = (path / "ultralytics" / "__init__.py").is_file()
    return {
        "url": YOLO_OMNI_URL,
        "path": str(path),
        "initialized": initialized,
        "version": _read_version(path) if initialized else None,
        "commit": _read_commit(path) if initialized else None,
    }


def import_ultralytics() -> Any:
    """Import ``ultralytics`` from the submodule (or an editable install)."""
    try:
        import ultralytics  # type: ignore[import-not-found]

        return ultralytics
    except ImportError:
        pass

    path = submodule_path()
    if not (path / "ultralytics" / "__init__.py").is_file():
        raise DetectorError(
            "yolo-omni submodule is not initialised.\n"
            "Run: git submodule update --init --recursive\n"
            f"or install it with: pip install -e {path}"
        )
    sys.path.insert(0, str(path))
    try:
        import ultralytics  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional deps
        raise DetectorError(
            "yolo-omni is present but its dependencies are missing. "
            f"Install them with: pip install -e {path}"
        ) from exc
    return ultralytics


class UltralyticsDetector(BaseDetector):
    """Optional backend that runs yolo-omni ``.pt`` weights via PyTorch."""

    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config.model, config.class_names)
        self.config = config
        self.model: Any = None
        self._version: str | None = None

    def load(self) -> None:
        if self._loaded:
            return
        if not self.model_path.is_file():
            raise DetectorError(f"weights not found: {self.model_path}")
        ultralytics = import_ultralytics()
        yolo_class = getattr(ultralytics, "YOLO", None)
        if yolo_class is None:
            raise DetectorError("imported ultralytics package does not expose YOLO")
        try:
            self.model = yolo_class(str(self.model_path))
        except Exception as exc:  # pragma: no cover - torch/model specific
            raise DetectorError(f"failed to load weights {self.model_path}: {exc}") from exc
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            self.class_names = tuple(str(names[key]) for key in sorted(names, key=int))
        elif isinstance(names, (list, tuple)):
            self.class_names = tuple(str(item) for item in names)
        elif not self.class_names:
            raise DetectorError("model did not provide class names; set detector.class_names")
        self._version = getattr(ultralytics, "__version__", None)
        self._loaded = True

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if not self._loaded or self.model is None:
            raise DetectorError("model not loaded; call load() first")
        results = self.model.predict(
            frame,
            conf=self.config.conf,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        detections: list[Detection] = []
        for index in range(len(scores)):
            class_id = int(class_ids[index])
            name = (
                self.class_names[class_id]
                if 0 <= class_id < len(self.class_names)
                else f"class_{class_id}"
            )
            detections.append(
                Detection(
                    bbox=tuple(float(value) for value in xyxy[index]),  # type: ignore[arg-type]
                    score=float(scores[index]),
                    class_id=class_id,
                    name=name,
                )
            )
        detections.sort(key=lambda detection: detection.score, reverse=True)
        return detections

    def info(self) -> dict[str, Any]:
        return {
            "backend": "ultralytics",
            "model": str(self.model_path),
            "loaded": self._loaded,
            "yolo_omni_version": self._version,
            "classes": len(self.class_names),
        }
