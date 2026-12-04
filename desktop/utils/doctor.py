"""Environment self-check used by ``main.py --info`` and the GUI."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path

from core.capture import IMAGE_SUFFIXES
from core.config import AppConfig
from models.yolo_omni import status as yolo_omni_status


def _module_version(name: str) -> str:
    if importlib.util.find_spec(name) is None:
        return "missing"
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "installed"))
    except Exception as exc:  # pragma: no cover - broken installs
        return f"error: {exc}"


def collect_report(config: AppConfig, *, probe_capture: bool = False) -> str:
    lines: list[str] = []
    lines.append(f"{config.name} {config.version}")
    lines.append(f"python      : {platform.python_version()} ({sys.executable})")
    lines.append(f"platform    : {platform.platform()}")
    lines.append(f"display     : {'yes' if os.environ.get('DISPLAY') or sys.platform == 'win32' else 'no'}")
    lines.append(f"numpy       : {_module_version('numpy')}")
    lines.append(f"opencv      : {_module_version('cv2')}")
    lines.append(f"pyyaml      : {_module_version('yaml')}")
    lines.append(f"onnxruntime : {_module_version('onnxruntime')}")
    lines.append(f"mss         : {_module_version('mss')}")
    lines.append(f"tkinter     : {'yes' if importlib.util.find_spec('tkinter') else 'missing'}")

    try:
        import onnxruntime as ort

        lines.append(f"providers   : {', '.join(ort.get_available_providers())}")
    except Exception:
        lines.append("providers   : unavailable")

    model = Path(config.detector.model)
    if model.is_file():
        size_mb = model.stat().st_size / (1024 * 1024)
        lines.append(f"model       : {model} ({size_mb:.1f} MiB)")
    else:
        lines.append(f"model       : missing -> {model}")

    omni = yolo_omni_status()
    state = "initialized" if omni["initialized"] else "not initialized"
    lines.append(f"yolo-omni   : {state} @ {omni['path']}")
    if omni["initialized"]:
        lines.append(
            f"              version={omni['version'] or '?'} commit={omni['commit'] or '?'}"
        )
    else:
        lines.append("              fix: git submodule update --init --recursive")

    source = config.capture.source
    if source == "file":
        path = Path(config.capture.file)
        suffix = path.suffix.lower()
        kind = "image" if suffix in IMAGE_SUFFIXES else "video"
        lines.append(
            f"capture     : file ({kind}) {path} -> {'ok' if path.is_file() else 'missing'}"
        )
    elif source == "obs":
        lines.append(
            f"capture     : OBS virtual camera index {config.capture.device_index}"
        )
        if probe_capture:
            from core.capture import probe_cameras

            try:
                cameras = probe_cameras(max(4, config.capture.device_index))
                lines.append(
                    f"              cameras: {', '.join(cameras) if cameras else 'none'}"
                )
            except Exception as exc:
                lines.append(f"              camera probe failed: {exc}")
    elif source == "screen":
        lines.append(
            "capture     : screen"
            + (
                f" region={config.capture.region}"
                if config.capture.region[2] > 0
                else ""
            )
        )
    else:
        lines.append(
            f"capture     : window {config.capture.window_title!r} "
            f"({'supported' if sys.platform == 'win32' else 'Windows only'})"
        )

    log_path = Path(config.log_file)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lines.append(f"log file    : {log_path} (writable)")
    except OSError:
        lines.append(f"log file    : {log_path} (not writable)")
    lines.append(f"config      : {config.source_path}")
    return "\n".join(lines)
