#!/usr/bin/env python3
"""Command-line entry point for BBQS Vision.

Captures OBS virtual camera / window / screen / video input, runs a YOLO
detector, and shows the annotated result in a preview window or records it to
an MP4 file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.config import (
    CAPTURE_SOURCES,
    ConfigError,
    load_config,
    override_config,
)
from core.links import LinkError, open_url
from core.logger import setup_logging
from data.messages import ABOUT_TEXT

VERSION = "1.0.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BBQS Vision - OBS/窗口/屏幕/视频 → YOLO 标注预览与录制"
    )
    parser.add_argument("--config", type=Path, help="path to config.yaml")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    parser.add_argument(
        "--info",
        "--doctor",
        dest="info",
        action="store_true",
        help="print an environment/model self-check and exit",
    )
    parser.add_argument(
        "--probe-capture",
        action="store_true",
        help="with --info, also probe camera indices (can take a few seconds)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="run the capture -> detection -> preview/record loop",
    )
    parser.add_argument(
        "--source", choices=CAPTURE_SOURCES, help="override capture.source"
    )
    parser.add_argument("--file", help="video/image path for --source file")
    parser.add_argument("--device-index", type=int, help="camera index for source obs")
    parser.add_argument("--model", help="path to an ONNX or .pt model")
    parser.add_argument("--conf", type=float, help="confidence threshold (0-1)")
    parser.add_argument("--record", help="write annotated frames to this video file")
    parser.add_argument("--max-frames", type=int, help="stop after N frames")
    parser.add_argument("--no-window", action="store_true", help="no OpenCV preview window")
    parser.add_argument(
        "--open-project", action="store_true", help="open the project page and exit"
    )
    return parser


def _prepare(args: argparse.Namespace):
    config = load_config(args.config)
    capture_changes = {}
    if args.source:
        capture_changes["source"] = args.source
    if args.file:
        capture_changes["file"] = str(Path(args.file).expanduser().resolve())
        capture_changes.setdefault("source", "file")
    if args.device_index is not None:
        capture_changes["device_index"] = args.device_index
    detector_changes = {}
    if args.model:
        model_path = Path(args.model).expanduser().resolve()
        detector_changes["model"] = str(model_path)
        if model_path.suffix.lower() == ".pt":
            detector_changes["backend"] = "ultralytics"
        elif model_path.suffix.lower() == ".onnx":
            detector_changes["backend"] = "onnx"
    if args.conf is not None:
        detector_changes["conf"] = args.conf
    changes = {}
    if capture_changes:
        changes["capture"] = capture_changes
    if detector_changes:
        changes["detector"] = detector_changes
    if changes:
        config = override_config(config, **changes)
    return config


def _print_home(config) -> None:
    print(f"{config.name} {config.version}")
    print()
    print(ABOUT_TEXT)
    print()
    print("常用命令：")
    print("  python main.py --info                         环境自检")
    print("  python main.py --preview --source obs          OBS 虚拟摄像头预览")
    print("  python main.py --preview --source screen       屏幕预览")
    print("  python main.py --preview --source file --file demo.mp4 --record out.mp4")
    print("  python gui.py                                 图形界面")
    print("  python main.py --open-project                 打开项目主页")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _prepare(args)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(config.log_level, config.log_file)

    if args.info:
        from utils.doctor import collect_report

        print(collect_report(config, probe_capture=args.probe_capture))
        return 0

    if args.open_project:
        try:
            opened = open_url(config.project_url)
        except LinkError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if opened:
            print(f"已打开项目主页: {config.project_url}")
        else:
            print(f"无法自动打开浏览器，请访问: {config.project_url}")
        return 0

    if args.preview:
        from core.capture import CaptureError
        from core.runner import run_preview
        from models.base import DetectorError

        try:
            stats = run_preview(
                config,
                show_window=not args.no_window,
                record=args.record,
                max_frames=args.max_frames,
            )
        except (CaptureError, DetectorError, RuntimeError) as exc:
            print(f"preview failed: {exc}", file=sys.stderr)
            return 1
        print(stats.summary())
        return 0

    _print_home(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
