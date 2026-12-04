"""Typed configuration loading with validation.

The reference project shipped a YAML file whose keys did not match the code
(``target_game`` was missing while ``Downloader`` required it).  This module
keeps configuration in frozen dataclasses so mistakes surface at startup with a
clear message instead of a random ``KeyError`` deep inside a worker thread.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import yaml

CAPTURE_SOURCES = ("obs", "window", "screen", "file")
DETECTOR_BACKENDS = ("onnx", "ultralytics")
DETECTOR_LAYOUTS = ("auto", "yolov8", "yolov5", "decoded")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


class ConfigError(ValueError):
    """Raised when configuration values are missing or invalid."""


@dataclass(frozen=True)
class CaptureConfig:
    source: str = "obs"
    device_index: int = 1
    window_title: str = "DeltaForce"
    file: str = ""
    fps: int = 30
    region: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True)
class DetectorConfig:
    backend: str = "onnx"
    model: str = "models/weights/model.onnx"
    layout: str = "auto"
    conf: float = 0.35
    iou: float = 0.45
    imgsz: int = 640
    class_names: tuple[str, ...] = ()
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    intra_op_threads: int = 0


@dataclass(frozen=True)
class PreviewConfig:
    window_name: str = "DeltaForce OBS Locker Preview"
    draw_center: bool = True
    show_fps: bool = True
    record: str = ""


@dataclass(frozen=True)
class AppConfig:
    name: str = "DeltaForce OBS Locker (PC)"
    version: str = "6.0.0"
    log_level: str = "INFO"
    log_file: str = "logs/desktop.log"
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    official_url: str = "https://aqtw.qq.com/"
    project_url: str = "https://github.com/ace-trump-tech/DeltaForce-OBS-Locker"
    source_path: Path | None = field(default=None, compare=False)


_TOP_LEVEL_KEYS = {"app", "capture", "detector", "preview", "links"}


def _as_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _check_unknown(section: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"unknown {where} key(s): {', '.join(unknown)}")


def _require_int(value: Any, where: str, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigError(f"{where} must be {bound}, got {value}")
    return value


def _require_float(value: Any, where: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    number = float(value)
    if not low <= number <= high:
        raise ConfigError(f"{where} must be between {low} and {high}, got {number}")
    return number


def _require_str(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string, got {value!r}")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{where} must not be empty")
    return value


def _require_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be true or false, got {value!r}")
    return value


def _require_https_url(value: Any, where: str) -> str:
    url = _require_str(value, where)
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ConfigError(f"{where} must be an https:// URL, got {url!r}")
    return url


def _resolve_path(value: str, base_dir: Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _parse_capture(raw: Mapping[str, Any], base_dir: Path) -> CaptureConfig:
    _check_unknown(
        raw,
        {"source", "device_index", "window_title", "file", "fps", "region"},
        "capture",
    )
    source = _require_str(raw.get("source", "obs"), "capture.source").lower()
    if source not in CAPTURE_SOURCES:
        raise ConfigError(
            f"capture.source must be one of {CAPTURE_SOURCES}, got {source!r}"
        )
    region_raw = raw.get("region", [0, 0, 0, 0])
    if not isinstance(region_raw, (list, tuple)) or len(region_raw) != 4:
        raise ConfigError("capture.region must be a list of four integers [x, y, w, h]")
    region = tuple(
        _require_int(item, f"capture.region[{index}]", 0)
        for index, item in enumerate(region_raw)
    )
    file_value = _require_str(raw.get("file", ""), "capture.file", allow_empty=True)
    return CaptureConfig(
        source=source,
        device_index=_require_int(raw.get("device_index", 1), "capture.device_index", 0, 64),
        window_title=_require_str(
            raw.get("window_title", "DeltaForce"), "capture.window_title"
        ),
        file=_resolve_path(file_value, base_dir) if file_value else "",
        fps=_require_int(raw.get("fps", 30), "capture.fps", 1, 240),
        region=region,
    )


def _parse_detector(raw: Mapping[str, Any], base_dir: Path) -> DetectorConfig:
    _check_unknown(
        raw,
        {
            "backend",
            "model",
            "layout",
            "conf",
            "iou",
            "imgsz",
            "class_names",
            "providers",
            "intra_op_threads",
        },
        "detector",
    )
    backend = _require_str(raw.get("backend", "onnx"), "detector.backend").lower()
    if backend not in DETECTOR_BACKENDS:
        raise ConfigError(
            f"detector.backend must be one of {DETECTOR_BACKENDS}, got {backend!r}"
        )
    layout = _require_str(raw.get("layout", "auto"), "detector.layout").lower()
    if layout not in DETECTOR_LAYOUTS:
        raise ConfigError(
            f"detector.layout must be one of {DETECTOR_LAYOUTS}, got {layout!r}"
        )
    class_names_raw = raw.get("class_names", [])
    if not isinstance(class_names_raw, (list, tuple)) or not all(
        isinstance(item, str) and item for item in class_names_raw
    ):
        raise ConfigError("detector.class_names must be a list of non-empty strings")
    providers_raw = raw.get("providers", ["CPUExecutionProvider"])
    if not isinstance(providers_raw, (list, tuple)) or not all(
        isinstance(item, str) and item for item in providers_raw
    ):
        raise ConfigError("detector.providers must be a list of ONNX Runtime provider names")
    return DetectorConfig(
        backend=backend,
        model=_resolve_path(
            _require_str(raw.get("model", "models/weights/model.onnx"), "detector.model"),
            base_dir,
        ),
        layout=layout,
        conf=_require_float(raw.get("conf", 0.35), "detector.conf", 0.001, 1.0),
        iou=_require_float(raw.get("iou", 0.45), "detector.iou", 0.001, 1.0),
        imgsz=_require_int(raw.get("imgsz", 640), "detector.imgsz", 32, 4096),
        class_names=tuple(class_names_raw),
        providers=tuple(providers_raw),
        intra_op_threads=_require_int(
            raw.get("intra_op_threads", 0), "detector.intra_op_threads", 0, 64
        ),
    )


def _parse_preview(raw: Mapping[str, Any], base_dir: Path) -> PreviewConfig:
    _check_unknown(
        raw,
        {"window_name", "draw_center", "show_fps", "record"},
        "preview",
    )
    record = _require_str(raw.get("record", ""), "preview.record", allow_empty=True)
    return PreviewConfig(
        window_name=_require_str(
            raw.get("window_name", "DeltaForce OBS Locker Preview"),
            "preview.window_name",
        ),
        draw_center=_require_bool(raw.get("draw_center", True), "preview.draw_center"),
        show_fps=_require_bool(raw.get("show_fps", True), "preview.show_fps"),
        record=_resolve_path(record, base_dir) if record else "",
    )


def validate_config(config: AppConfig) -> None:
    """Validate an already-built config (used by the GUI before starting)."""
    _require_str(config.name, "app.name")
    _require_str(config.version, "app.version")
    level = config.log_level.upper()
    if level not in LOG_LEVELS:
        raise ConfigError(f"app.log_level must be one of {LOG_LEVELS}, got {config.log_level!r}")
    _require_str(config.log_file, "app.log_file")
    _require_https_url(config.official_url, "links.official_game")
    _require_https_url(config.project_url, "links.project")

    if config.capture.source not in CAPTURE_SOURCES:
        raise ConfigError(f"capture.source must be one of {CAPTURE_SOURCES}")
    _require_int(config.capture.device_index, "capture.device_index", 0, 64)
    _require_int(config.capture.fps, "capture.fps", 1, 240)
    if len(config.capture.region) != 4 or not all(
        isinstance(item, int) and item >= 0 for item in config.capture.region
    ):
        raise ConfigError("capture.region must be four non-negative integers")
    if config.capture.source == "file" and not config.capture.file:
        raise ConfigError("capture.file is required when capture.source is 'file'")

    if config.detector.backend not in DETECTOR_BACKENDS:
        raise ConfigError(f"detector.backend must be one of {DETECTOR_BACKENDS}")
    if config.detector.layout not in DETECTOR_LAYOUTS:
        raise ConfigError(f"detector.layout must be one of {DETECTOR_LAYOUTS}")
    _require_float(config.detector.conf, "detector.conf", 0.001, 1.0)
    _require_float(config.detector.iou, "detector.iou", 0.001, 1.0)
    _require_int(config.detector.imgsz, "detector.imgsz", 32, 4096)
    if config.detector.backend == "onnx" and not config.detector.model:
        raise ConfigError("detector.model is required for the onnx backend")


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path).expanduser().resolve() if path else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc

    raw = _as_mapping(raw, "config")
    _check_unknown(raw, _TOP_LEVEL_KEYS, "top-level")

    base_dir = config_path.parent
    app_raw = _as_mapping(raw.get("app"), "app")
    _check_unknown(app_raw, {"name", "version", "log_level", "log_file"}, "app")
    links_raw = _as_mapping(raw.get("links"), "links")
    _check_unknown(links_raw, {"official_game", "project"}, "links")

    log_file = _require_str(
        app_raw.get("log_file", "logs/desktop.log"), "app.log_file"
    )
    config = AppConfig(
        name=_require_str(app_raw.get("name", "DeltaForce OBS Locker (PC)"), "app.name"),
        version=_require_str(app_raw.get("version", "6.0.0"), "app.version"),
        log_level=_require_str(app_raw.get("log_level", "INFO"), "app.log_level").upper(),
        log_file=_resolve_path(log_file, base_dir),
        capture=_parse_capture(_as_mapping(raw.get("capture"), "capture"), base_dir),
        detector=_parse_detector(_as_mapping(raw.get("detector"), "detector"), base_dir),
        preview=_parse_preview(_as_mapping(raw.get("preview"), "preview"), base_dir),
        official_url=_require_https_url(
            links_raw.get("official_game", "https://aqtw.qq.com/"),
            "links.official_game",
        ),
        project_url=_require_https_url(
            links_raw.get(
                "project",
                "https://github.com/ace-trump-tech/DeltaForce-OBS-Locker",
            ),
            "links.project",
        ),
        source_path=config_path,
    )
    validate_config(config)
    return config


def override_config(config: AppConfig, **changes: Any) -> AppConfig:
    """Return a copy with nested capture/detector/preview fields replaced."""
    nested: dict[str, dict[str, Any]] = {"capture": {}, "detector": {}, "preview": {}}
    direct: dict[str, Any] = {}
    for key, value in changes.items():
        if value is None:
            continue
        if key in nested:
            nested[key] = value
        else:
            direct[key] = value
    updated = config
    for section, values in nested.items():
        if values:
            updated = replace(updated, **{section: replace(getattr(updated, section), **values)})
    if direct:
        updated = replace(updated, **direct)
    validate_config(updated)
    return updated


def log_level_value(name: str) -> int:
    return getattr(logging, name.upper(), logging.INFO)
