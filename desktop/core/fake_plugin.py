"""Compatibility shim for the reference project's ``FakeLockhead``.

The original class was already a fake plugin that printed a warning and never
returned a target.  Keeping the same surface documents the intent: this
project has no target-locking code path at all.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class FakeLockhead:
    def __init__(self) -> None:
        self.enabled = False
        logger.warning(
            "FakeLockhead: 本程序仅做视觉演示，不提供锁定/吸附/注入能力"
        )

    def enable(self) -> None:
        self.enabled = True
        logger.info("FakeLockhead enabled: 仅打印提示，不会移动鼠标或读取游戏内存")

    def disable(self) -> None:
        self.enabled = False

    def get_target_position(self) -> None:
        return None
