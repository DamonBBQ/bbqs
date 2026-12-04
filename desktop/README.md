# DeltaForce OBS Locker (PC) · 安全重实现

一个可运行的 **OBS / 窗口 / 屏幕 / 视频 → YOLO 推理 → 标注预览/录制** 电脑端应用，
用于计算机视觉、OBS 采集链路和 Python 工程实践学习。

> **它不是外挂。** 不读取或修改游戏内存、不注入进程、不模拟鼠标键盘、不提供自动瞄准/
> 吸附/目标锁定/反检测规避，也不包含原参考项目中的 `Lockhead.exe` 或任何安装器。
> **请勿在任何在线对局中使用。** 开挂破坏公平，可能违反游戏服务条款并承担法律责任。

---

## 1. 与参考项目的关系

参考项目：[`ace-trump-tech/DeltaForce-OBS-Locker`](https://github.com/ace-trump-tech/DeltaForce-OBS-Locker)

通读其电脑端源码后可以确认：**仓库 README 宣传的“吸附/自动钓鱼/反检测”并没有真实实现**。
电脑端的实际行为是：

| 参考文件 | 实际行为 |
|---|---|
| `Desktop/gui.py` | 伪装成外挂参数面板（瞄准模式/平滑度/触发键）。点“应用并注入”后弹出反作弊警告，并把用户重定向到《暗区突围》官网。 |
| `Desktop/main.py` | 请求管理员权限（UAC），确认后运行同目录下 11 MB 的 `Lockhead.exe`（NSIS 安装器），然后显示从 `.bin` 文件里 base64 解码的提示。 |
| `Desktop/data/crypto.py` + `msg_ok.bin` / `msg_warn.bin` | 读取并 base64 解码提示文本；`msg_ok.bin` 解码后是“恭喜你学会了配置 python 环境，但是开挂是不对的……”。 |
| `Desktop/core/fake_plugin.py` | 明确不提供作弊能力，只打印警告，`get_target_position()` 永远返回 `None`。 |
| `Desktop/core/auto_fish.py`、`fish_detector.py`、`fish_input.py`、`fish_anti_detect.py` | 全部是“教学占位实现”：没有模型、没有输入模拟、没有反检测。 |
| `Desktop/models/*.py` | 未完成的 YOLO 前后处理骨架；`predict()` 返回 `np.random.randn`，`letterbox()` 只 pad 不 resize，`scale_coords()` 裁剪逻辑也有误。 |
| `Desktop/data/bin/Lockhead.exe` | 未开源的 Windows 安装器，清单要求 `requireAdministrator`；仓库没有说明其具体内容。 |
| `Mobile/*` | APK 下载脚本 + 演示视频/图片；与电脑端代码无调用关系。 |

因此本项目做两件事：

1. **对齐其真实电脑端行为**：保留“反作弊劝导”的交互（确认后打开官网、显示提示），
   但去掉 UAC 提权和未知 exe；
2. **把它宣称但没有实现的视觉链路补成真实、可验证、无作弊副作用的功能**：
   采集 → ONNX 推理 → 画框 → OBS 可捕获的预览/录制。

> 手机端（Android APK、演示媒体）不在本次范围内，电脑端也不依赖 `Mobile/` 下任何内容。

---

## 2. 功能

| 功能 | 状态 | 说明 |
|---|---|---|
| 反作弊声明 / 官方页跳转 | ✅ | `python main.py` 默认弹出；确认后仅打开 https 官网，不安装任何东西 |
| Tkinter 控制面板 | ✅ | 画面源、模型、置信度、录制路径、启动/停止、环境自检 |
| OBS 虚拟摄像头采集 | ✅ | OpenCV + DirectShow（Windows），可配设备序号 |
| 窗口标题采集 | ✅ | Windows + `mss` + `PyGetWindow`，按标题关键词找窗口 |
| 屏幕 / 区域采集 | ✅ | `mss`，支持 `[x, y, w, h]` 裁剪 |
| 视频 / 图片文件采集 | ✅ | 用于离线演示和测试 |
| ONNX Runtime 推理 | ✅ | CPU（可配 provider / 线程数），真实 YOLO 输出解码 |
| YOLOv5 / v8 / v11 / yolo-omni 输出 | ✅ | `5+nc`、`4+nc`、`N×6` 三种布局，支持自动识别或显式指定 |
| 标注预览窗口 | ✅ | 可被 OBS“窗口采集”捕获；按 `q`/`Esc` 退出 |
| 标注视频录制 | ✅ | 无需 OBS 即可输出 MP4 |
| FPS / 检测数统计 | ✅ | 预览叠加与退出摘要 |
| 浮漂下沉视觉检测（无输入） | ✅ | `core/float_monitor.py`，只做画面分析，不发送键鼠 |
| 环境自检 | ✅ | Python/依赖/模型/submodule/采集源/日志路径 |
| 运行时配置校验 | ✅ | 冻结 dataclass + 未知键检查 + 范围检查 |
| 测试 | ✅ | 44 个单元/集成测试，真实模型 smoke test 可选 |

**明确不包含**：鼠标/键盘模拟、目标锁定、自动瞄准、内存读写、进程注入、驱动加载、
动态路径隐藏、反作弊签名规避、注册表伪装、任意 exe 下载/执行。

---

## 3. 技术栈

- Python 3.10–3.12
- OpenCV（采集、绘制、视频编码）
- ONNX Runtime（CPU 推理；可选 CUDA/TensorRT provider）
- NumPy（letterbox、解码、NMS）
- PyYAML + dataclasses（带校验的配置）
- Tkinter（GUI，Windows 官方 Python 自带）
- mss / PyGetWindow（屏幕、窗口采集；后者仅 Windows）
- yolo-omni（可选 submodule；ONNX 模型来源之一，AGPL-3.0）

---

## 4. 安装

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

## 5. 模型准备

### 5.1 与 yolo-omni 的关系

参考项目的 `.gitmodules` 声明了：

```ini
[submodule "third_party/yolo-omni"]
	path = third_party/yolo-omni
	url = https://github.com/z637826/yolo-omni.git
	branch = main
```

但参考仓库里并没有 `third_party/yolo-omni` 目录（未初始化），代码也从未 import 它；
其 README 只是要求用户去 yolo-omni 仓库下载权重。

本仓库把关系落到可运行层面：

- `third_party/yolo-omni` 作为 **git submodule 固定到 commit `0b8610d`**（当前上游 main，
  `ultralytics` 版本 `8.3.63`），避免上游变动导致不可复现；
- 推荐路径：把 yolo-omni 导出的 **ONNX** 交给本项目的 `OnnxDetector`，无需安装 torch；
- 可选路径：`detector.backend: ultralytics` 时，`models/yolo_omni.py` 会从 submodule
  导入 `ultralytics` 并直接跑 `.pt`（需要安装 yolo-omni 的依赖/torch）；
- `python main.py --info` 会显示 submodule 是否初始化、版本和 commit。

> **权重现状**：截至 2026-12-04，yolo-omni README 标注官方预训练权重仍在“IN PROGRESS”，
> 仓库未提供可下载的 checkpoint。本项目**不伪造权重**：验证时使用官方 Ultralytics
> `yolo11n.onnx` 作为兼容模型，它和 yolo-omni 使用相同的 YOLO ONNX 输出布局。
> yolo-omni 权重发布后，按 5.2 导出即可替换。

### 5.2 使用任意 YOLO ONNX（推荐，CPU 可跑）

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

### 5.3 使用 yolo-omni `.pt`（可选，需 torch）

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

## 6. 运行

### 6.1 环境自检

```bash
python main.py --info
python main.py --info --probe-capture   # 额外探测摄像头序号，可能耗时数秒
```

输出包括 Python/依赖版本、ONNX providers、模型文件、yolo-omni submodule、采集源和日志路径。

### 6.2 GUI

```bash
python gui.py
```

- 选择画面源（`obs` / `window` / `screen` / `file`）；
- 选择 ONNX 模型；
- 调整置信度；
- 可选录制路径；
- 点“启动视觉预览（可被 OBS 捕获）”；
- “反作弊声明”保留原项目的劝导流程，“打开官网”只跳转 https 页面。

### 6.3 CLI

```bash
# 反作弊提示（默认行为，确认后只打开官网）
python main.py

# 直接打开官网
python main.py --open-site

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

### 6.4 OBS 联动

有两种方向，按需选择：

**A. OBS 虚拟摄像头 → 本程序（输入）**

1. 安装 OBS Studio，添加游戏/窗口采集源；
2. 点击 OBS 的 **Start Virtual Camera**（启动虚拟摄像头）；
3. Windows 下 OBS 会注册一个 DirectShow 设备；运行
   `python main.py --info --probe-capture` 找到设备序号；
4. 设置 `capture.source: obs`、`capture.device_index: <序号>`，启动预览。

**B. 本程序预览窗口 → OBS（输出/合成）**

1. 运行 `python gui.py` 或 CLI 预览；
2. 在 OBS 添加 **窗口采集（Window Capture）**，选择标题
   `DeltaForce OBS Locker Preview`；
3. 即可把标注画面合成到 OBS 场景，再用 OBS 录制/推流。

> 说明：OBS 虚拟摄像头是普通的视频输入设备，本程序只读取它；不向游戏注入任何东西。
> 游戏请使用窗口化/无边框模式，独占全屏通常无法被窗口采集。

---

## 7. 配置说明（`config.yaml`）

| 键 | 默认 | 说明 |
|---|---|---|
| `app.name` / `app.version` | DeltaForce OBS Locker (PC) / 6.0.0 | 显示名称/版本 |
| `app.log_level` | INFO | DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `app.log_file` | logs/desktop.log | 相对配置文件；2 MB × 3 轮转 |
| `capture.source` | obs | `obs` / `window` / `screen` / `file` |
| `capture.device_index` | 1 | OBS 虚拟摄像头/摄像头序号 |
| `capture.window_title` | DeltaForce | 窗口标题关键词（Windows） |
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
| `preview.window_name` | DeltaForce OBS Locker Preview | OBS 窗口采集按此标题找 |
| `preview.draw_center` | true | 画目标中心十字 |
| `preview.show_fps` | true | 预览叠加 FPS/检测数 |
| `preview.record` | 空 | 默认录制路径；CLI `--record` 优先 |
| `links.official_game` | https://aqtw.qq.com/ | 必须是 https |
| `links.project` | 参考项目 URL | 必须是 https |

校验规则：未知键、类型错误、越界值、非 https 链接、`source: file` 缺文件都会在启动时
抛出带字段名的 `ConfigError`，不会等到线程里才崩。

---

## 8. 目录结构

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
│   ├── float_monitor.py    # 无输入的浮漂下沉视觉检测
│   ├── links.py            # 仅 https 的官网打开
│   ├── notifier.py         # Tk 对话框 + 无显示回退
│   ├── fake_plugin.py      # 兼容原 FakeLockhead 的安全空实现
│   └── logger.py           # 轮转日志
├── models/
│   ├── detector.py         # ONNX Runtime 后端
│   ├── yolo_omni.py        # submodule 状态/导入/可选 .pt 后端
│   ├── preprocess.py       # 正确的 letterbox + 归一化
│   ├── postprocess.py      # v5/v8/decoded 解码 + NMS
│   ├── utils.py            # 坐标变换/NMS
│   ├── types.py            # Detection
│   └── classes.py          # COCO 80 类
├── data/messages.py        # 明文提示文本
├── utils/doctor.py         # 环境自检
├── tests/                  # 44 个测试
└── models/weights/         # 放置 .onnx/.pt（默认被 .gitignore 忽略）
```

---

## 9. 与参考项目的差异与优化清单

### 9.1 移除（安全/合规）

| 项 | 参考项目 | 本项目 | 原因 |
|---|---|---|---|
| UAC 提权 | `run_as_admin()` 请求管理员权限 | 移除 | 视觉演示不需要管理员权限 |
| 捆绑 exe | 运行 11 MB 的 `Lockhead.exe`（内容未说明） | 移除 | 不执行来源不明的二进制 |
| base64 隐藏消息 | `.bin` + base64 解码 | 明文 `data/messages.py` | 透明、可审计 |
| 反检测占位 | 动态路径、ACE 签名检查、指纹轮换 | 不实现 | 不提供任何规避能力 |
| 键鼠模拟 | `fish_input.py` 抛竿/收线/平滑移动 | 不实现 | 不自动化游戏操作 |
| 注册表伪装 | `utils/registry.py` 空函数 | 移除 | 无实际用途，避免误解 |
| 伪“注入”按钮 | “应用并注入” | “启动视觉预览” | 不误导用户认为存在注入 |
| APK 下载 | `Mobile/download_apk.py` | 未移植 | 本次范围仅 PC，且涉及来源校验问题 |

### 9.2 修复（原实现 bug）

| 问题 | 参考实现 | 本项目 |
|---|---|---|
| letterbox 不 resize | 只 `np.pad` 原图，非 640 输入全部错误 | 先 `cv2.resize` 再 pad，返回 ratio/pad 用于坐标还原 |
| `scale_coords` 越界 | `np.clip(..., max(dst_shape))` 用高度当宽度 | 分别按原图宽高裁剪 |
| NMS `+1` 偏差 | 面积/交并集都 `+1` | 标准连续坐标 IoU，空输入/单框稳定 |
| 配置键缺失 | `Downloader` 读 `target_game.download_page`，YAML 里没有 | 类型化配置，未知键/缺字段启动即报错 |
| 随机“推理” | `predict()` 返回 `np.random.randn` | 真实 ONNX Runtime 推理 |
| 重复 logger | `core/logger.py` 与 `utils/logger.py` 重复 | 单一 `setup_logging` + 轮转 |
| 依赖臃肿 | PyQt6、matplotlib、pandas、scikit-learn 等未使用 | 仅 numpy/opencv/yaml/onnxruntime/mss |

### 9.3 新增/优化

| 项 | 收益 |
|---|---|
| 真实 ONNX 推理 + 三种输出布局 | 可接 YOLOv5/v8/v11/yolo-omni，而不是空壳 |
| ONNX 元数据读类别名 | 自定义模型无需手写 80 类 |
| OBS 虚拟摄像头/窗口/屏幕/文件四种源 | 原 README 宣称但无代码；现在可运行 |
| `capture.region` 裁剪 | 只推理画面关注区域，降低延迟 |
| ORT 图优化 + 静态输入尺寸探测 + 可选线程数 | CPU 推理更稳，避免每帧重建 |
| FPS/检测数叠加 + 平均 FPS 摘要 | 性能可观测 |
| 标注 MP4 录制 | 无 OBS 也能产出结果 |
| 帧率节流（FramePacer） | 摄像头/视频回放不空转 |
| 类型化配置 + 未知键检查 | 早失败、可读错误 |
| 环境自检 `--info` | 一条命令定位模型/依赖/摄像头问题 |
| Tkinter 对话框无显示回退 | 服务器/CI 不会卡死 |
| 轮转日志 | 长时间运行不撑爆磁盘 |
| 44 个测试（含 dummy ONNX 端到端） | 证明管线可运行，回归有保障 |
| yolo-omni submodule 固定 commit + 状态检查 | 可复现的第三方关联 |
| README（本文件） | 安装、模型、OBS、配置、差异、限制齐全 |

---

## 10. yolo-omni 版本/接口差异处理

- **submodule 固定**：`third_party/yolo-omni` 固定到 `0b8610d`（`ultralytics 8.3.63`）。
  上游更新后用 `git submodule update --remote third_party/yolo-omni` 并重新跑测试即可。
- **接口差异**：本项目不依赖 yolo-omni 的 Python API 来跑 ONNX，只依赖其**标准 YOLO
  ONNX 输出布局**（`4+nc`）。因此 yolo-omni 的 Python 接口变化不会影响 ONNX 路径；
  只有 `backend: ultralytics` 的 `.pt` 路径才会 import 其 `YOLO` 类。
- **权重差异**：yolo-omni 官方权重未发布；可用任意同布局 ONNX 替代。类别名不同时，
  在 `detector.class_names` 填对应列表，或让 ONNX 元数据自带 `names`。
- **导出建议**：`opset=12`、`imgsz=640`。若 ONNX Runtime 报
  `Unsupported model IR version`，请降低导出 IR/opset 或升级 onnxruntime。
- **许可差异**：yolo-omni 是 AGPL-3.0（ultralytics 衍生）。本仓库自有代码 MIT；
  以 submodule 引用，若组合作品分发需遵守 AGPL-3.0。

---

## 11. 测试

```bash
cd desktop
pip install -r requirements-dev.txt
pytest -q
```

当前结果：**44 passed, 2 skipped**。跳过项：

1. `test_real_model_smoke`：未设置 `OBS_LOCKER_MODEL`；
2. GUI 测试在无 tkinter 的解释器上跳过。

真实模型 smoke test：

```bash
OBS_LOCKER_MODEL=/path/yolo11n.onnx \
OBS_LOCKER_IMAGE=/path/game.jpg \
pytest tests/test_onnx_detector.py -q
```

覆盖范围：配置校验/未知键、letterbox 比例与 padding、BGR→RGB、YOLOv8/v5/decoded 解码、
置信度过滤、逐类 NMS、坐标缩放/裁剪、浮漂检测、图像/视频/数组采集、https 校验、
FakeLockhead 空实现、环境自检、dummy ONNX 端到端预览+录制。

---

## 12. 本次验证记录（2026-12-04）

环境：Linux x86_64，Python 3.12.16，numpy 2.5.4，opencv 5.0.0，onnxruntime 1.31.1。

| 项目 | 结果 |
|---|---|
| 单元/集成测试 | `44 passed, 2 skipped` |
| 真实模型推理（参考仓库 `Protective_suit.jpg`） | `person 0.88`，框 `[417.3, 44.7, 609.4, 538.8]` |
| 真实模型推理（`bus.jpg`） | 5 个检测：bus 0.939；person 0.902/0.849/0.833/0.399 |
| CLI 预览 + 录制 | 5 帧、7 个检测、平均 6.95 FPS，输出 `out.mp4`（83 KB） |
| GUI（Xvfb 1920×1080） | 820×560 窗口正常构造/关闭，中文界面显示正常 |
| submodule | `0b8610d`，`ultralytics 8.3.63` |
| OBS 虚拟摄像头 | 本 Linux 环境无 `/dev/video*`，未实机验证；Windows 路径按 OpenCV DirectShow 实现 |

复现命令要点：

```bash
# 真实模型
python main.py --preview --source file --file game.jpg \
  --model models/weights/yolo11n.onnx --no-window --max-frames 1

# 完整录制
python main.py --preview --source file --file demo.mp4 \
  --model models/weights/yolo11n.onnx --record out.mp4 --no-window --max-frames 300
```

---

## 13. 已知限制

1. **仅电脑端**：手机端 APK/演示媒体未移植；电脑端不依赖手机端。
2. **OBS 虚拟摄像头**：需要安装 OBS 并启动虚拟摄像头；Windows 走 DirectShow，设备序号
   因机器而异，用 `--info --probe-capture` 探测。Linux 需存在 `/dev/video*` 设备。
3. **窗口采集**：仅 Windows（`pygetwindow`），且窗口不能最小化；独占全屏可能抓不到。
4. **模型**：yolo-omni 官方权重尚未发布；仓库不附带权重。ONNX 输出布局非常规时需手动
   设置 `layout`，否则可能报“cannot infer output layout”。
5. **`.pt` 后端**：需要 torch 和 yolo-omni 依赖，体积大；本次未做端到端验证。
6. **GUI**：Linux 需要 `python3-tk` 且与当前解释器匹配；无显示环境自动回退为控制台提示。
7. **性能**：CPU 推理速度取决于模型和分辨率；`yolo11n` 在测试机上约 7 FPS（含采集/绘制），
   可换更小模型、裁剪 ROI、降低 imgsz。
8. **合规**：仅用于学习/演示，禁止用于在线对局或任何破坏公平的用途。

---

## 14. 许可与致谢

- 本目录自有代码：MIT License（见仓库根 `LICENSE`）。
- `third_party/yolo-omni`：AGPL-3.0，版权归其作者；仅以 submodule 引用。
- 参考项目 `DeltaForce-OBS-Locker`：MIT（按其 README 声明）；本项目保留其反作弊劝导
  思路与彩蛋文字的精神，但未复制其二进制或作弊相关实现。
- 感谢 Ultralytics / YOLO-Omni 社区提供模型格式与工具链。
