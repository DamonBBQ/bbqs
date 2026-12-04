# BBQS Vision

**BBQS Vision** 是一个运行在电脑端的本地计算机视觉工作台：从 OBS 虚拟摄像头、窗口、
屏幕或视频文件采集画面，用 ONNX Runtime 运行 YOLO 系列模型，实时绘制检测框，并把结果
预览或录制为 MP4。

所有推理都在本机完成，画面不会上传；程序不需要管理员权限，也不包含任何安装器。

## 功能特性

- **四种画面源**：OBS 虚拟摄像头、按标题抓取窗口（Windows）、整屏/区域、视频或图片文件。
- **两种推理后端**：ONNX Runtime（推荐，无需 PyTorch）与 yolo-omni/Ultralytics `.pt`（可选，需 torch）。
- **多种输出布局**：自动识别 YOLOv8/v11/yolo-omni、YOLOv5 和已解码的 `N×6` 输出。
- **标注预览**：检测框、类别、置信度与 FPS 叠加；预览窗口可被 OBS 以“窗口采集”捕获。
- **MP4 录制**：不依赖 OBS 也能直接输出标注视频。
- **GUI + CLI**：Tkinter 控制面板与参数化命令行共用同一套配置和推理链路。
- **配置校验**：冻结 dataclass + 未知键/类型/范围/HTTPS 校验，启动即报错。
- **环境自检**：`--info` 汇总依赖、模型、yolo-omni submodule、采集源与日志路径。
- **工程化细节**：轮转日志、帧率节流、FPS/检测数统计、可选线程数与 provider。
- **测试覆盖**：39 个单元/集成测试，另有真实模型 smoke test 可选用。

## 如何获取本项目（电脑端）

请按照以下三步操作：

1. ⭐ **Star** —— 点击本仓库右上角的 Star 按钮，收藏项目并关注后续更新。
2. ⑂ **Fork** —— 点击 Fork 按钮，将本仓库复制到你自己的 GitHub 账号下，方便自行修改。
3. ⬇️ **Download** —— 在你自己 Fork 后的仓库页面，点击 **Code → Download ZIP** 下载压缩包。

> 也可以直接 `git clone --recurse-submodules https://github.com/DamonBBQ/bbqs.git`。
> 注意：Download ZIP 不包含 `third_party/yolo-omni` 子模块，使用 `.pt` 后端时需另行克隆；
> 仅使用 ONNX 模型则不受影响。

## 快速开始

```bash
git clone --recurse-submodules https://github.com/DamonBBQ/bbqs.git
cd bbqs/desktop
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

python main.py --info          # 环境自检
python gui.py                  # 图形界面
```

模型权重需要自行准备并放到 `desktop/models/weights/model.onnx`（或在配置/命令行中指定路径）。
任何标准 YOLOv5/v8/v11 ONNX 都可以直接使用；导出与布局说明见
[desktop/README.md](desktop/README.md#4-模型准备)。

## 项目结构

```
.
├── desktop/                  # 电脑端实现（Python 3.10–3.12）
│   ├── main.py               # CLI：环境自检 / 视觉预览 / 录制
│   ├── gui.py                # Tkinter 控制面板
│   ├── config.yaml           # 类型化配置
│   ├── core/                 # 采集、推理循环、绘制、日志
│   ├── models/               # ONNX / yolo-omni 推理后端
│   └── tests/                # 单元与集成测试
└── third_party/
    └── yolo-omni/            # git submodule，固定 commit 0b8610d（AGPL-3.0）
```

## 技术栈

- Python 3.10–3.12
- OpenCV（采集、绘制、视频编码）、NumPy
- ONNX Runtime（CPU 推理，可选其他 provider）
- PyYAML + dataclasses（带校验的配置）
- Tkinter（GUI）、mss（屏幕采集）、PyGetWindow（窗口采集，仅 Windows）
- yolo-omni（`third_party/yolo-omni`，固定 commit，AGPL-3.0）

## 与 yolo-omni 的集成

- `third_party/yolo-omni` 以 git submodule 固定到 commit `0b8610d`（`ultralytics 8.3.63`），
  保证可复现；
- 推荐把 yolo-omni 导出的 ONNX 交给 `OnnxDetector`，无需安装 torch；
- `detector.backend: ultralytics` 时可直接加载 `.pt`，从 submodule 导入其 `ultralytics` 包；
- `python main.py --info` 会显示 submodule 是否初始化、版本和 commit。

## 验证摘要（2026-12-04）

- `pytest -q`：**39 passed, 2 skipped**（跳过项为需要真实权重/可选 GUI 环境的用例）。
- 真实 `yolo11n.onnx` 对包含人物的游戏截屏推理：`person 0.88`；
  对 COCO `bus.jpg`：5 个检测（bus 0.94，person 0.90/0.85/0.83/0.40）。
- CLI 预览链路：5 帧、7 个检测、平均 6.95 FPS，成功写出标注 MP4。
- GUI 在 Xvfb 下可正常构造与关闭。

## 安全与合规

- 所有推理在本机完成，不上传画面；不请求管理员权限，不携带安装器。
- 不读写其他进程内存、不模拟键鼠输入、不注入进程。
- 请只采集你拥有处理权的画面，并遵守所在地法律法规及所使用平台/软件的服务条款。

## 许可

本仓库自有代码使用 MIT License。`third_party/yolo-omni` 为 AGPL-3.0 的 ultralytics
衍生项目，以 submodule 形式引用；若将二者作为组合作品分发，请遵守 AGPL-3.0。
