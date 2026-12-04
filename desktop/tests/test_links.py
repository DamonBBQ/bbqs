from __future__ import annotations

import webbrowser

import pytest

from core.links import LinkError, open_official_page


def test_rejects_non_https():
    with pytest.raises(LinkError):
        open_official_page("http://example.com/")
    with pytest.raises(LinkError):
        open_official_page("file:///etc/passwd")


def test_opens_https(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: calls.append(url) or True)
    assert open_official_page("https://aqtw.qq.com/") is True
    assert calls == ["https://aqtw.qq.com/"]
