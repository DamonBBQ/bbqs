from __future__ import annotations

from dataclasses import replace

import pytest

from core.config import (
    AppConfig,
    ConfigError,
    load_config,
    override_config,
    validate_config,
)


def write_config(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_empty_config_uses_defaults(tmp_path):
    config = load_config(write_config(tmp_path, ""))
    assert config.capture.source == "obs"
    assert config.capture.device_index == 1
    assert config.detector.backend == "onnx"
    assert config.detector.conf == pytest.approx(0.35)
    assert config.detector.model == str(tmp_path / "models" / "weights" / "model.onnx")
    assert config.name == "BBQS Vision"
    assert config.project_url == "https://github.com/DamonBBQ/bbqs"


def test_relative_paths_resolve_against_config_dir(tmp_path):
    config = load_config(
        write_config(
            tmp_path,
            """
capture:
  source: file
  file: videos/demo.mp4
detector:
  model: weights/custom.onnx
""",
        )
    )
    assert config.capture.file == str(tmp_path / "videos" / "demo.mp4")
    assert config.detector.model == str(tmp_path / "weights" / "custom.onnx")


def test_file_source_requires_file(tmp_path):
    with pytest.raises(ConfigError, match="capture.file is required"):
        load_config(
            write_config(
                tmp_path,
                """
capture:
  source: file
""",
            )
        )


def test_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown capture key"):
        load_config(
            write_config(
                tmp_path,
                """
capture:
  sorce: obs
""",
            )
        )


@pytest.mark.parametrize(
    "body,message",
    [
        ("detector:\n  conf: 1.5\n", "detector.conf"),
        ("detector:\n  iou: 0\n", "detector.iou"),
        ("capture:\n  fps: 0\n", "capture.fps"),
        ("capture:\n  region: [-1, 0, 10, 10]\n", "capture.region"),
        ("links:\n  project: http://example.com/\n", "https"),
        ("detector:\n  backend: magic\n", "detector.backend"),
    ],
)
def test_invalid_values(tmp_path, body, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, body))


def test_override_config_nested():
    config = AppConfig()
    updated = override_config(
        config,
        capture={"source": "file", "file": "/tmp/demo.mp4"},
        detector={"conf": 0.6},
    )
    assert updated.capture.source == "file"
    assert updated.capture.file == "/tmp/demo.mp4"
    assert updated.detector.conf == pytest.approx(0.6)
    assert updated.capture.fps == config.capture.fps


def test_validate_requires_model_for_onnx():
    config = replace(AppConfig(), detector=replace(AppConfig().detector, model=""))
    with pytest.raises(ConfigError, match="detector.model"):
        validate_config(config)


def test_shipped_config_is_valid():
    config = load_config()
    assert config.capture.source == "obs"
    assert config.detector.imgsz == 640
    assert config.project_url.startswith("https://")
