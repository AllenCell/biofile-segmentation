"""The Data Viewer's native window must let downloads through (bfs2.ui.dashboard.launch).

pywebview cancels every download unless ``settings["ALLOW_DOWNLOADS"]`` is True
(WebView2's ``on_download_starting`` sets ``args.Cancel = True``), so every
dcc.Download in the window -- HTML/PNG/SVG, MP4, preset JSON -- and the
client-side table CSV silently did nothing.
"""

from __future__ import annotations

import logging
import sys
import types
from collections import UserDict

import pytest

pytest.importorskip("dash")

from bfs2.ui.dashboard import launch  # noqa: E402


class _NoNewKeys(UserDict):
    """Mimics pywebview's ``ImmutableDict``: existing keys may change, new keys raise."""

    def __init__(self, initial):
        self.data = dict(initial)

    def __setitem__(self, key, value):
        if key not in self.data:
            raise KeyError(f"Cannot add new key '{key}'.")
        super().__setitem__(key, value)


def _fake_webview(settings=None) -> types.ModuleType:
    """A ``webview`` module that records the settings in force when the window is created."""
    module = types.ModuleType("webview")
    if settings is not None:
        module.settings = settings  # type: ignore[attr-defined]
    module.created = []  # type: ignore[attr-defined]
    module.started = []  # type: ignore[attr-defined]

    def create_window(title, url, **kwargs):
        snapshot = dict(settings) if settings is not None else None
        module.created.append({"title": title, "url": url, "settings": snapshot, **kwargs})  # type: ignore[attr-defined]

    module.create_window = create_window  # type: ignore[attr-defined]
    module.start = lambda *a, **k: module.started.append(True)  # type: ignore[attr-defined]
    return module


@pytest.mark.unit
def test_enable_webview_downloads_turns_allow_downloads_on():
    """Test that the helper flips ALLOW_DOWNLOADS on a pywebview-style settings mapping."""
    settings = _NoNewKeys({"ALLOW_DOWNLOADS": False, "ALLOW_FILE_URLS": True})

    assert launch.enable_webview_downloads(_fake_webview(settings)) is True
    assert settings["ALLOW_DOWNLOADS"] is True
    assert settings["ALLOW_FILE_URLS"] is True


@pytest.mark.unit
def test_enable_webview_downloads_reports_false_on_pywebview_without_settings():
    """Test that a pywebview predating ``webview.settings`` is reported, not crashed on."""
    assert launch.enable_webview_downloads(types.SimpleNamespace()) is False


@pytest.mark.unit
def test_enable_webview_downloads_reports_false_when_the_key_is_unknown():
    """Test that a settings mapping without ALLOW_DOWNLOADS is left alone (ImmutableDict would raise)."""
    settings = _NoNewKeys({"ALLOW_FILE_URLS": True})

    assert launch.enable_webview_downloads(_fake_webview(settings)) is False
    assert dict(settings) == {"ALLOW_FILE_URLS": True}


@pytest.mark.unit
def test_enable_webview_downloads_ignores_a_non_mapping_settings_attribute():
    """Test that an unexpected ``settings`` object cannot take the window down."""
    assert launch.enable_webview_downloads(types.SimpleNamespace(settings="not a mapping")) is False


@pytest.mark.unit
def test_enable_webview_downloads_on_the_installed_pywebview(monkeypatch):
    """Test the real attribute name against the installed pywebview (absent in CI)."""
    webview = pytest.importorskip("webview")
    assert "ALLOW_DOWNLOADS" in webview.settings, "pywebview renamed ALLOW_DOWNLOADS; update launch.py"
    # monkeypatch restores the module-global setting after the test.
    monkeypatch.setitem(webview.settings, "ALLOW_DOWNLOADS", False)

    assert launch.enable_webview_downloads(webview) is True
    assert webview.settings["ALLOW_DOWNLOADS"] is True


@pytest.fixture
def headless_main(monkeypatch, tmp_path):
    """Stub everything in ``launch.main`` except the window, and return a runner for it."""

    class _App:
        def run(self, **kwargs):
            return None

    import bfs2.utils.logging_setup as logging_setup

    monkeypatch.delenv("BFS_DV_DEBUG", raising=False)
    monkeypatch.setattr(logging_setup, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(launch, "discover_sources", lambda root: None)
    monkeypatch.setattr(launch, "TrackDataStore", lambda sources: types.SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(launch, "build_dash_app", lambda proxy, cfg: _App())
    monkeypatch.setattr(launch, "_command_loop", lambda *args: None)
    monkeypatch.setattr(launch, "_stdin_toggle_loop", lambda *args: None)
    # _serve() quiets werkzeug's access log process-wide; put it back afterwards.
    werkzeug = logging.getLogger("werkzeug")
    monkeypatch.setattr(werkzeug, "level", werkzeug.level)

    def _run(webview_module) -> int:
        monkeypatch.setitem(sys.modules, "webview", webview_module)
        return launch.main(["--project-root", str(tmp_path), "--session-id", "s", "--port", "8130"])

    return _run


@pytest.mark.unit
def test_main_allows_downloads_before_creating_the_window(headless_main):
    """Test that main() enables downloads BEFORE create_window.

    Regression: the window was created with pywebview's default (False), so every
    export download in the native window was cancelled.
    """
    webview = _fake_webview(_NoNewKeys({"ALLOW_DOWNLOADS": False, "ALLOW_FILE_URLS": True}))

    assert headless_main(webview) == 0

    assert len(webview.created) == 1
    assert webview.created[0]["url"] == "http://127.0.0.1:8130"
    assert webview.created[0]["settings"]["ALLOW_DOWNLOADS"] is True
    assert webview.started == [True]


@pytest.mark.unit
def test_main_still_opens_the_window_on_a_pywebview_without_settings(headless_main, capsys):
    """Test that an old pywebview keeps its window (no headless fallback) and says why saving fails."""
    webview = _fake_webview(settings=None)

    assert headless_main(webview) == 0

    assert len(webview.created) == 1
    assert webview.started == [True]
    out = capsys.readouterr().out
    assert "ALLOW_DOWNLOADS" in out
    assert "serving headless" not in out
