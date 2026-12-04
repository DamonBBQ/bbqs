from __future__ import annotations

import pytest

pytest.importorskip("tkinter")

import gui  # noqa: E402


def test_gui_module_imports():
    assert hasattr(gui, "BBQSVisionGUI")
    assert hasattr(gui, "main")
