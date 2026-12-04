# BBQS Vision (Desktop)

**BBQS Vision** 的电脑端实现：**OBS / 窗口 / 屏幕 / 视频 → YOLO 推理 → 标注预览/MP4 录制**。

所有推理都在本机完成，画面不会上传；程序不需要管理员权限，也不包含任何安装器。

---

## 1. 功能

| 功能 | 状态 | 说明 |
|---|---|---|
| Tkinter 控制面板 | ✅ | 画面源、模型、置信度、录制路径、启动/停止、使用说明、环境自检 |
| OBS 虚拟摄像头采集 | ✅ | OpenCV + DirectShow（Windows），可配设备序号 |
| 窗口标题采集 | ✅ | Windows + `mss` + `PyGetWindow`，按标题关键词找窗口 |
| 屏幕 / 区域采集 | ✅ | `mss`，支持 `[x, y, w, h]` 裁剪 |
| 视频 / 图片文件采集 | ✅ | 用于离线处理、演示和测试 |
| ONNX Runtime 推理 | ✅ | CPU（可配 provider / 线程数），真实 YOLO 输出解码 |
| yolo-omni `.pt` 推理 | ✅ | 可选后端，从 submodule 导入 `ultralytics`，需要 torch |
| YOLOv5 / v8 / v11 / yolo-omni 输出 | ✅ | `5+nc`、`4+nc`、`N×6` 三种布局，自动识别或显式指定 |
| 标注预览窗口 | ✅ | 可被 OBS“窗口采集”捕获；按 `q`/`Esc` 退出 |
| 标注视频录制 | ✅ | 无需 OBS 即可输出 MP4 |
| FPS / 检测数统计 | ✅ | 预览叠加与退出摘要 |
| 环境自检 | ✅ | Python/依赖/模型/submodule/采集源/日志路径 |
| 运行时配置校验 | ✅ | 冻结 dataclass + 未知键检查 + 范围检查 |
| 测试 | ✅ | 39 个单元/集成测试，真实模型 smoke test 可选 |

**边界**：不读写其他进程内存、不模拟鼠标键盘、不注入进程、不加载驱动、不下载或执行
任意 exe。

---

## 2. 技术栈

- Python 3.10–3.12
- OpenCV（采集、绘制、视频编码）
- ONNX Runtime（CPU 推理；可选 CUDA/TensorRT provider）
- NumPy（letterbox、解码、NMS）
- PyYAML + dataclasses（带校验的配置）
- Tkinter（GUI，Windows 官方 Python 自带）
- mss / PyGetWindow（屏幕、窗口采集；后者仅 Windows）
- yolo-omni（`third_party/yolo-omni`，AGPL-3.0）

---

## 3. 安装

### Windows 10/11

```powershell
git clone --recurse-submodules https://github.com/DamonBBQ/bbqs.git
cd bbqs\desktop
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 `import cv2` 报缺少 DLL，请安装 Microsoft Visual C++ Redistributable；Tkinter 在
python.org 的 Windows 安装包中默认包含。

### Linux（演示/开发）

```bash
git clone --recurse-submodules https://github.com/DamonBBQ/bbqs.git
cd bbqs/desktop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 若 cv2 因缺少 libGL 无法导入：sudo apt install libgl1
# GUI 需要：sudo apt install python3-tk
```

Linux 没有 OBS 虚拟摄像头时，使用 `file` / `screen` 源即可；窗口采集仅 Windows 实现。

---

## 4. 模型准备

### 4.1 使用任意 YOLO ONNX（推荐，CPU 可跑）

```bash
# 示例：官方 YOLO11n（COCO 80 类，约 11 MB）
# 下载后放到 desktop/models/weights/model.onnx
# 或用 ultralytics 导出自己的权重：
yolo export model=your_weights.pt imgsz=640 format=onnx opset=12
```

把文件放到 `desktop/models/weights/model.onnx`，或修改 `config.yaml` 的
`detector.model`，或在命令行传 `--model path/to/model.onnx`。

支持的输出布局：

| 布局 | 形状 | 来源 |
|---|---|---|
| `yolov8` | `(1, 4+nc, anchors)`，`cx,cy,w,h + 每类分数` | YOLOv8/v11、yolo-omni |
| `yolov5` | `(1, 5+nc, anchors)`，多一个 objectness | YOLOv5 导出 |
| `decoded` | `(1, N, 6)`，`cx,cy,w,h,score,class` | 已做 NMS 的自定义导出 |

默认 `layout: auto`：优先按 `class_names` 数量匹配通道数，再按 84/85/6 等常见通道数判断；
自定义类别数导致歧义时，在 `config.yaml` 里显式设置 `layout`。

类别名优先级：ONNX 元数据 `names` → `detector.class_names` → COCO 80 类。

### 4.2 与 yolo-omni 的集成

- `third_party/yolo-omni` 是 **git submodule，固定到 commit `0b8610d`**
  （`ultralytics 8.3.63`），避免上游变动导致不可复现；
- 推荐路径：把 yolo-omni 导出的 **ONNX** 交给本项目的 `OnnxDetector`，无需安装 torch；
- 可选路径：`detector.backend: ultralytics` 时，`models/yolo_omni.py` 会从 submodule
  导入 `ultralytics` 并直接跑 `.pt`（需要安装 yolo-omni 的依赖/torch）；
- `python main.py --info` 会显示 submodule 是否初始化、版本和 commit；
- 如需从其他目录运行（例如测试），可用环境变量 `BBQS_VISION_REPO_ROOT` 指向仓库根目录。

> **权重现状**：截至 2026-12-04，yolo-omni README 标注官方预训练权重仍在“IN PROGRESS”，
> 仓库未提供可下载的 checkpoint。本项目**不伪造权重**：验证时使用官方 Ultralytics
> `yolo11n.onnx` 作为兼容模型，它和 yolo-omni 使用相同的 YOLO ONNX 输出布局。
> yolo-omni 权重发布后，按 4.1 导出即可替换。

### 4.3 使用 yolo-omni `.pt`（可选，需 torch）

```bash
git submodule update --init --recursive
python -m pip install -e third_party/yolo-omni   # 会安装 ultralytics/torch 等较重依赖
```

然后：

```yaml
detector:
  backend: "ultralytics"
  model: "models/weights/your_yolo_omni.pt"
```

此路径在本次 Linux 验证环境未安装 torch，**未做端到端运行验证**；ONNX 路径已完整验证。

---

## 5. 运行

### 5.1 环境自检

```bash
python main.py --info
python main.py --info --probe-capture   # 额外探测摄像头序号，可能耗时数秒
```

输出包括 Python/依赖版本、ONNX providers、模型文件、yolo-omni submodule、采集源和日志路径。

### 5.2 GUI

```bash
python gui.py
```

- 选择画面源（`obs` / `window` / `screen` / `file`）；
- 选择 ONNX 模型；
- 调整置信度；
- 可选录制路径；
- 点“启动视觉预览（可被 OBS 捕获）”；
- “使用说明”查看功能说明，“项目主页”打开仓库，“环境自检”输出诊断报告。

### 5.3 CLI

```bash
# 项目简介与常用命令
python main.py

# 打开项目主页
python main.py --open-project

# OBS 虚拟摄像头
python main.py --preview --source obs --device-index 1 --model models/weights/model.onnx

# 视频文件，录制标注结果，不显示窗口（适合服务器/批处理）
python main.py --preview --source file --file demo.mp4 \
  --model models/weights/model.onnx --record out.mp4 --no-window --max-frames 300

# 屏幕采集（区域在 config.yaml 的 capture.region 配置）
python main.py --preview --source screen
```

预览窗口按 `q` / `Esc` 退出；`Ctrl+C` 结束进程。模型不存在、摄像头打不开、没有显示环境
等错误会给出可操作的提示。

### 5.4 OBS 联动

有两种方向，按需选择：

**A. OBS 虚拟摄像头 → 本程序（输入）**

1. 安装 OBS Studio，添加游戏/窗口采集源；
2. 点击 OBS 的 **Start Virtual Camera**（启动虚拟摄像头）；
3. Windows 下 OBS 会注册一个 DirectShow 设备；运行
   `python main.py --info --probe-capture` 找到设备序号；
4. 设置 `capture.source: obs`、`capture.device_index: <序号>`，启动预览。

**B. 本程序预览窗口 → OBS（输出/合成）**

1. 运行 `python gui.py` 或 CLI 预览；
2. 在 OBS 添加 **窗口采集（Window Capture）**，选择标题 `BBQS Vision Preview`；
3. 即可把标注画面合成到 OBS 场景，再用 OBS 录制/推流。

> 说明：OBS 虚拟摄像头是普通的视频输入设备，本程序只读取它。游戏请使用窗口化/无边框
> 模式，独占全屏通常无法被窗口采集。

---

## 6. 配置说明（`config.yaml`）

| 键 | 默认 | 说明 |
|---|---|---|
| `app.name` / `app.version` | BBQS Vision / 1.0.0 | 显示名称/版本 |
| `app.log_level` | INFO | DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `app.log_file` | logs/desktop.log | 相对配置文件；2 MB × 3 轮转 |
| `capture.source` | obs | `obs` / `window` / `screen` / `file` |
| `capture.device_index` | 1 | OBS 虚拟摄像头/摄像头序号 |
| `capture.window_title` | OBS | 窗口标题关键词（仅 Windows，`source: window`） |
| `capture.file` | 空 | 视频/图片路径（`source: file` 时必填） |
| `capture.fps` | 30 | 预览/录制节流帧率，1–240 |
| `capture.region` | [0,0,0,0] | `[x,y,w,h]` 裁剪；w/h 为 0 表示不裁剪 |
| `detector.backend` | onnx | `onnx` / `ultralytics` |
| `detector.model` | models/weights/model.onnx | ONNX 或 `.pt` 路径 |
| `detector.layout` | auto | `auto` / `yolov8` / `yolov5` / `decoded` |
| `detector.conf` | 0.35 | 置信度阈值 0.001–1 |
| `detector.iou` | 0.45 | NMS IoU 阈值 |
| `detector.imgsz` | 640 | 动态输入模型的推理尺寸 |
| `detector.class_names` | [] | 空则读 ONNX 元数据/COCO |
| `detector.providers` | [CPUExecutionProvider] | 不可用的 provider 会告警并回退 CPU |
| `detector.intra_op_threads` | 0 | 0 = ONNX Runtime 默认 |
| `preview.window_name` | BBQS Vision Preview | OBS 窗口采集按此标题找 |
| `preview.show_fps` | true | 预览叠加 FPS/检测数 |
| `preview.record` | 空 | 默认录制路径；CLI `--record` 优先 |
| `links.project` | https://github.com/DamonBBQ/bbqs | 必须是 https |

校验规则：未知键、类型错误、越界值、非 https 链接、`source: file` 缺文件都会在启动时
抛出带字段名的 `ConfigError`，不会等到线程里才崩。

---

## 7. 目录结构

```text
desktop/
├── main.py                 # CLI 入口
├── gui.py                  # Tkinter 控制面板
├── config.yaml             # 默认配置
├── requirements.txt        # 运行依赖
├── requirements-dev.txt    # 测试依赖（pytest/onnx）
├── pytest.ini
├── core/
│   ├── config.py           # 冻结 dataclass + YAML 解析/校验
│   ├── capture.py          # OBS/窗口/屏幕/文件采集
│   ├── runner.py           # 采集→推理→绘制→预览/录制循环
│   ├── overlay.py          # 画框、预览窗、录制、FPS/节流
│   ├── links.py            # 仅 https 的链接打开
│   └── logger.py           # 轮转日志
├── models/
│   ├── detector.py         # ONNX Runtime 后端
│   ├── yolo_omni.py        # submodule 状态/导入/可选 .pt 后端
│   ├── preprocess.py       # letterbox + 归一化
│   ├── postprocess.py      # v5/v8/decoded 解码 + NMS
│   ├── utils.py            # 坐标变换/NMS
│   ├── types.py            # Detection
│   └── classes.py          # COCO 80 类
├── data/messages.py        # 界面文案
├── utils/doctor.py         # 环境自检
├── tests/                  # 39 个测试
└── models/weights/         # 放置 .onnx/.pt（默认被 .gitignore 忽略）
```

---

## 8. 处理流程与工程实现

```
采集源 → BGR 帧 → letterbox/归一化 → ONNX Runtime / Ultralytics
      → 输出解码 → 置信度过滤 → 逐类 NMS → 坐标还原
      → 画框/标签/FPS → 预览窗口和/或 MP4 录制
```

关键实现点：

- **letterbox**：先等比 `cv2.resize` 再 pad，保留 ratio/pad 用于坐标还原；
- **坐标还原**：分别按原图宽高裁剪，不会用高度误当宽度；
- **NMS**：标准连续坐标 IoU，空输入/单框稳定；
- **布局识别**：按 `4+nc` / `5+nc` / `N×6` 判断，支持 `auto` 或显式指定；
- **静态输入探测**：固定 shape 的模型按其尺寸推理，动态模型使用 `detector.imgsz`；
- **ORT 优化**：启用图优化，可选 `intra_op_threads`；不可用 provider 自动回退 CPU；
- **帧率控制**：`FramePacer` 按 `capture.fps` 节流，避免摄像头/视频空转；
- **类型化配置**：未知键、类型、范围、URL 在启动时一次性校验；
- **日志**：统一入口 + 2 MB × 3 轮转；
- **测试**：dummy ONNX 常量输出模型覆盖端到端预览和录制，无需真实权重。

---

## 9. 测试

```bash
cd desktop
pip install -r requirements-dev.txt
pytest -q
```

当前结果：**39 passed, 2 skipped**。跳过项：

1. `test_real_model_smoke`：未设置 `BBQS_VISION_MODEL`；
2. GUI 测试在无 tkinter 的解释器上跳过。

真实模型 smoke test：

```bash
BBQS_VISION_MODEL=/path/yolo11n.onnx \
BBQS_VISION_IMAGE=/path/sample.jpg \
pytest tests/test_onnx_detector.py -q
```

覆盖范围：配置校验/未知键、letterbox 比例与 padding、BGR→RGB、YOLOv8/v5/decoded 解码、
置信度过滤、逐类 NMS、坐标缩放/裁剪、图像/视频/数组采集、https 校验、环境自检、
dummy ONNX 端到端预览+录制。

---

## 10. 本次验证记录（2026-12-04）

环境：Linux x86_64，Python 3.12.16，numpy 2.5.4，opencv 5.0.0，onnxruntime 1.31.1。

| 项目 | 结果 |
|---|---|
| 单元/集成测试 | `39 passed, 2 skipped` |
| 真实模型推理（游戏截屏） | `person 0.88`，框 `[417.3, 44.7, 609.4, 538.8]` |
| 真实模型推理（`bus.jpg`） | 5 个检测：bus 0.939；person 0.902/0.849/0.833/0.399 |
| CLI 预览 + 录制 | 5 帧、7 个检测、平均 6.95 FPS，输出 `out.mp4`（83 KB） |
| GUI（Xvfb 1920×1080） | 820×560 窗口正常构造/关闭，中文界面显示正常 |
| submodule | `0b8610d`，`ultralytics 8.3.63` |
| OBS 虚拟摄像头 | 本 Linux 环境无 `/dev/video*`，未实机验证；Windows 路径按 OpenCV DirectShow 实现 |

复现命令要点：

```bash
# 真实模型
python main.py --preview --source file --file sample.jpg \
  --model models/weights/yolo11n.onnx --no-window --max-frames 1

# 完整录制
python main.py --preview --source file --file demo.mp4 \
  --model models/weights/yolo11n.onnx --record out.mp4 --no-window --max-frames 300
```

---

## 11. 已知限制

1. **OBS 虚拟摄像头**：需要安装 OBS 并启动虚拟摄像头；Windows 走 DirectShow，设备序号
   因机器而异，用 `--info --probe-capture` 探测。Linux 需存在 `/dev/video*` 设备。
2. **窗口采集**：仅 Windows（`pygetwindow`），且窗口不能最小化；独占全屏可能抓不到。
3. **模型**：yolo-omni 官方权重尚未发布；仓库不附带权重。ONNX 输出布局非常规时需手动
   设置 `layout`，否则可能报“cannot infer output layout”。
4. **`.pt` 后端**：需要 torch 和 yolo-omni 依赖，体积大；本次未做端到端验证。
5. **GUI**：Linux 需要 `python3-tk` 且与当前解释器匹配；无显示环境自动回退为控制台提示。
6. **性能**：CPU 推理速度取决于模型和分辨率；`yolo11n` 在测试机上约 7 FPS（含采集/绘制），
   可换更小模型、裁剪 ROI、降低 `imgsz`。

---

## 12. 许可与致谢

- 本目录自有代码：MIT License（见仓库根 `LICENSE`）。
- `third_party/yolo-omni`：AGPL-3.0，版权归其作者；仅以 submodule 引用。
  若将本项目与 yolo-omni 作为组合作品分发，请遵守 AGPL-3.0。
- 感谢 Ultralytics / YOLO-Omni 社区提供模型格式与工具链。
