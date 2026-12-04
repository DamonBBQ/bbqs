from __future__ import annotations

import webbrowser

import pytest

from core.links import LinkError, open_url


def test_rejects_non_https():
    with pytest.raises(LinkError):
        open_url("http://example.com/")
    with pytest.raises(LinkError):
        open_url("file:///etc/passwd")


def test_opens_https(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: calls.append(url) or True)
    assert open_url("https://github.com/DamonBBQ/bbqs") is True
    assert calls == ["https://github.com/DamonBBQ/bbqs"]
