"""User-facing messages kept in one place.

The reference project stored base64 messages inside ``.bin`` files and decoded
them at runtime.  Transparency is a feature here: the notices are readable
source code, and the "yes" path opens the official game page instead of
executing a bundled installer.
"""

from __future__ import annotations

NOTICE_TITLE = "DeltaForce OBS Locker · 反作弊声明"

NOTICE_TEXT = (
    "这是 DeltaForce-OBS-Locker 的安全重实现（电脑端）。\n\n"
    "• 不读取或修改游戏内存，不注入进程；\n"
    "• 不模拟鼠标键盘，不提供自动瞄准、吸附或反检测规避；\n"
    "• 不携带任何 exe/安装包，不请求管理员权限。\n\n"
    "它保留了原项目的反作弊劝导流程，并把视觉检测做成了可验证的 OBS 演示。\n\n"
    "开挂违反游戏规则，也可能违法。是否打开《暗区突围》官方网站？"
)

OK_MESSAGE = (
    "恭喜你学会了配置 Python 环境，但开挂是不对的。\n"
    "已为你打开《暗区突围》官网——健康游戏，别把技术用在破坏公平上。\n"
    "（原项目同款彩蛋，文字有调整）"
)

WARN_MESSAGE = (
    "拒绝外挂，健康游戏。\n"
    "外挂会破坏对局公平，也可能导致封号、设备封禁甚至法律责任。\n"
    "如果你想学视觉检测，可以回到本项目运行 OBS 预览演示。"
)

GUI_NOTICE_TITLE = "关于本程序"
GUI_NOTICE_TEXT = (
    "本程序是电脑端视觉演示，不是外挂：\n\n"
    "1. 采集 OBS 虚拟摄像头 / 窗口 / 屏幕 / 视频文件；\n"
    "2. 用 ONNX Runtime 运行 YOLO 系列模型并画框；\n"
    "3. 预览窗口可被 OBS 作为“窗口采集”源使用。\n\n"
    "没有鼠标模拟、目标锁定、内存读写或反作弊规避。\n"
    "请勿在任何在线对局中使用。"
)

PREVIEW_HINT = "预览窗口按 q 或 Esc 退出；OBS 可用“窗口采集”捕获该窗口。"
