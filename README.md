# bbqs

视觉艺术 / 计算机视觉实验仓库。

本仓库当前包含一个可运行的 **电脑端 OBS + YOLO 视觉演示**，是对
[`ace-trump-tech/DeltaForce-OBS-Locker`](https://github.com/ace-trump-tech/DeltaForce-OBS-Locker)
电脑端真实行为的重新实现与工程化整理。

> **它不是外挂。** 不读游戏内存、不注入进程、不模拟鼠标键盘、不提供自动瞄准/吸附/反检测规避，
> 也不包含原仓库中的 `Lockhead.exe` 或任何安装器。详见
> [desktop/README.md](desktop/README.md) 的“与参考项目的差异”。

## 如何获取本项目（电脑端）

请按照以下三步操作：

1. ⭐ **Star** —— 点击本仓库右上角的 Star 按钮，收藏项目并关注后续更新。
2. ⑂ **Fork** —— 点击 Fork 按钮，将本仓库复制到你自己的 GitHub 账号下，方便自行修改。
3. ⬇️ **Download** —— 在你自己 Fork 后的仓库页面，点击 **Code → Download ZIP** 下载压缩包。

> 也可以直接 `git clone --recurse-submodules https://github.com/DamonBBQ/bbqs.git`。
> 注意：Download ZIP 不包含 `third_party/yolo-omni` 子模块，使用 `.pt` 后端时需另行克隆；
> 仅使用 ONNX 模型则不受影响。

## 目录

```
.
├── desktop/                  # 电脑端实现（Python 3.10+）
│   ├── main.py               # CLI：反作弊提示 / 环境自检 / 视觉预览
│   ├── gui.py                # Tkinter 控制面板
│   ├── config.yaml           # 类型化配置
│   ├── core/                 # 采集、推理循环、绘制、日志
│   ├── models/               # ONNX / yolo-omni 推理后端
│   └── tests/                # 单元与集成测试（44 通过、2 跳过）
└── third_party/
    └── yolo-omni/            # git submodule，固定 commit 0b8610d（AGPL-3.0）
```

`offline-tracking-study` 分支上的离线目标跟踪研究保持原样，未做改动。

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

模型权重需要自行准备（yolo-omni 官方权重尚未发布，可使用任意 YOLOv5/v8/v11 ONNX）。
导出与放置方法见 [desktop/README.md](desktop/README.md#模型准备)。

## 参考项目与裁剪

参考仓库的电脑端代码实际上是“伪装成外挂配置的反作弊劝导程序”：GUI 的应用按钮会弹警告并打开
《暗区突围》官网，`main.py` 只是请求管理员权限后运行未知的 `Lockhead.exe`；`core/` 中的
吸附、自动钓鱼、反检测均为空壳，`models/` 只有未完成的 YOLO 前后处理骨架。手机端是 APK
下载脚本与演示视频。

因此本项目对齐其**真实电脑端行为**，并把号称但未实现的视觉链路做成可验证实现。手机端功能
不实现、也不需要：电脑端功能不依赖 `Mobile/` 下任何代码或资源。

## 验证摘要（2026-12-04）

- `pytest -q`：**44 passed, 2 skipped**（跳过项为需要真实权重/可选 GUI 环境的用例）。
- 真实 `yolo11n.onnx` 对参考仓库游戏截图推理：`person 0.88`；
  对 COCO `bus.jpg`：5 个检测（bus 0.94，person 0.90/0.85/0.83/0.40）。
- CLI 预览链路：5 帧、7 个检测、平均 6.95 FPS，成功写出标注 MP4。
- GUI 在 Xvfb 下可正常构造与关闭。

## 安全与合规

本项目仅用于计算机视觉、OBS 采集与工程实践学习。**请勿在任何在线对局中使用**；使用外挂
破坏游戏公平可能违反服务条款并承担法律责任。

## 许可

本仓库自有代码使用 MIT License。`third_party/yolo-omni` 为 AGPL-3.0 的 ultralytics
衍生项目，以 submodule 形式引用；若将二者作为组合作品分发，请遵守 AGPL-3.0。
