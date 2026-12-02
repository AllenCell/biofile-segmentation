"""Installer GUI helpers: Python version labels, the 3.14t confirmation and the maximized window."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

# Mock tkinter only when it's actually unavailable (e.g., headless CI), so we
# don't replace a real tkinter and leak MagicMocks into unrelated tests.
try:
    import tkinter  # noqa: F401
except ImportError:
    for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
        if _tk_mod not in sys.modules:
            sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402


@pytest.mark.unit
def test_python_choice_label_every_offered_version_says_what_it_means():
    for version in inst_mod.PYTHON_VERSIONS:
        label = inst_mod._python_choice_label(version)
        assert label.startswith(version)
        assert inst_mod.PYTHON_VERSION_DESCRIPTIONS[version] in label


@pytest.mark.unit
def test_python_choice_label_marks_the_default_as_recommended():
    assert "Recommended" in inst_mod._python_choice_label(inst_mod.DEFAULT_PYTHON)


@pytest.mark.unit
def test_python_choice_label_unknown_version_is_left_bare():
    assert inst_mod._python_choice_label("3.99") == "3.99"


@pytest.mark.unit
def test_python_choice_warning_free_threaded_build_asks_for_confirmation():
    warning = inst_mod._python_choice_warning("3.14t")
    assert warning is not None
    assert "experimental" in warning
    assert "3.13 is recommended" in warning


@pytest.mark.unit
@pytest.mark.parametrize("version", ["3.13", "3.14"])
def test_python_choice_warning_regular_builds_need_no_confirmation(version):
    assert inst_mod._python_choice_warning(version) is None


class _FakeTclError(Exception):
    """Stands in for tkinter.TclError, which is a MagicMock where tkinter is absent."""


class _FakeRoot:
    """Records how the window was maximized; raises TclError where a platform would."""

    def __init__(self, state_error: bool, attribute_error: bool = False):
        self.state_error = state_error
        self.attribute_error = attribute_error
        self.calls: list[tuple] = []

    def state(self, value):
        self.calls.append(("state", value))
        if self.state_error:
            raise _FakeTclError('bad argument "zoomed"')

    def attributes(self, *args):
        self.calls.append(("attributes", *args))
        if self.attribute_error:
            raise _FakeTclError('bad attribute "-zoomed"')


@pytest.mark.unit
def test_maximize_window_uses_zoomed_state_where_supported(monkeypatch):
    monkeypatch.setattr(inst_mod, "tk", types.SimpleNamespace(TclError=_FakeTclError))
    root = _FakeRoot(state_error=False)
    inst_mod._maximize_window(root)
    assert root.calls == [("state", "zoomed")]


@pytest.mark.unit
def test_maximize_window_falls_back_to_the_x11_zoomed_attribute(monkeypatch):
    monkeypatch.setattr(inst_mod, "tk", types.SimpleNamespace(TclError=_FakeTclError))
    root = _FakeRoot(state_error=True)
    inst_mod._maximize_window(root)
    assert root.calls == [("state", "zoomed"), ("attributes", "-zoomed", True)]


@pytest.mark.unit
def test_maximize_window_leaves_the_window_alone_when_neither_works(monkeypatch):
    monkeypatch.setattr(inst_mod, "tk", types.SimpleNamespace(TclError=_FakeTclError))
    root = _FakeRoot(state_error=True, attribute_error=True)
    inst_mod._maximize_window(root)  # must not raise
    assert len(root.calls) == 2
