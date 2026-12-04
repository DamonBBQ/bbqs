"""User-facing text kept in one place."""

from __future__ import annotations

ABOUT_TITLE = "关于 BBQS Vision"

ABOUT_TEXT = (
    "BBQS Vision 是一个本地计算机视觉工作台：\n\n"
    "1. 采集 OBS 虚拟摄像头 / 窗口 / 屏幕 / 视频文件；\n"
    "2. 用 ONNX Runtime 或 yolo-omni 运行 YOLO 系列模型并绘制检测框；\n"
    "3. 预览窗口可被 OBS 以“窗口采集”使用，也可直接录制为 MP4。\n\n"
    "所有推理都在本机完成，画面不会上传。"
)

GUI_HINT = (
    "选择画面源与模型后点击“启动视觉预览”。\n"
    "预览窗口可被 OBS 以“窗口采集”捕获，也可在“录制输出”中指定 MP4 路径。"
)

PREVIEW_HINT = "预览窗口按 q 或 Esc 退出；OBS 可用“窗口采集”捕获该窗口。"
