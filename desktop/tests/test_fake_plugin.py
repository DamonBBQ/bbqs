from __future__ import annotations

from core.fake_plugin import FakeLockhead


def test_fake_plugin_never_returns_a_target():
    plugin = FakeLockhead()
    plugin.enable()
    assert plugin.enabled is True
    assert plugin.get_target_position() is None
    plugin.disable()
    assert plugin.enabled is False
