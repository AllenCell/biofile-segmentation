"""Unit tests for bfs2.utils.console_guard.

Covers both defenses against Windows console-freeze stalls:
  1. disable_windows_quick_edit — platform gating, Win32 bit-manipulation,
     no-console fallbacks (opt-in via BFS_DISABLE_QUICK_EDIT)
  2. install_nonblocking_stdio — TTY gating, and (critically) that writes
     do not block when the underlying sink is stuck
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

import bfs2.utils.console_guard as cg


@pytest.fixture(autouse=True)
def _reset_module_state():
    """Reset the one-shot install flags and opt-in env var between tests."""
    cg._quick_edit_disabled = False
    cg._nonblocking_installed = False
    os.environ.pop("BFS_DISABLE_QUICK_EDIT", None)
    yield
    cg._quick_edit_disabled = False
    cg._nonblocking_installed = False
    os.environ.pop("BFS_DISABLE_QUICK_EDIT", None)


@pytest.mark.unit
class TestDisableQuickEdit:
    def test_returns_false_on_non_windows(self):
        """On Linux/macOS, the function is a no-op."""
        with patch.object(cg.sys, "platform", "linux"):
            assert cg.disable_windows_quick_edit() is False

    def test_idempotent_returns_false_on_second_call(self):
        """Once flagged disabled, repeated calls return False without touching ctypes."""
        cg._quick_edit_disabled = True
        with patch.object(cg.sys, "platform", "win32"):
            assert cg.disable_windows_quick_edit() is False

    def test_clears_quick_edit_bit_and_sets_extended_flags(self):
        """On a real console, SetConsoleMode must be called with QE off and EF on."""
        fake_kernel32 = MagicMock()
        fake_kernel32.GetStdHandle.return_value = 0x123
        # Simulate GetConsoleMode writing mode=ENABLE_QUICK_EDIT|0x0003 into the DWORD
        starting_mode = cg._ENABLE_QUICK_EDIT | 0x0003

        def fake_get_console_mode(handle, mode_ptr):
            mode_ptr._obj.value = starting_mode
            return 1

        fake_kernel32.GetConsoleMode.side_effect = fake_get_console_mode
        fake_kernel32.SetConsoleMode.return_value = 1

        fake_windll = MagicMock()
        fake_windll.kernel32 = fake_kernel32
        fake_ctypes = MagicMock()
        fake_ctypes.windll = fake_windll
        # byref / DWORD behave enough for our shim above
        fake_ctypes.byref = lambda x: MagicMock(_obj=x)
        fake_wintypes = MagicMock()

        class _DWORD:
            def __init__(self):
                self.value = 0

        class _HANDLE:
            def __init__(self, v):
                self.value = v

        fake_wintypes.DWORD = _DWORD
        fake_wintypes.HANDLE = _HANDLE

        with (
            patch.object(cg.sys, "platform", "win32"),
            patch.dict(sys.modules, {"ctypes": fake_ctypes, "ctypes.wintypes": fake_wintypes}),
        ):
            result = cg.disable_windows_quick_edit()

        assert result is True
        fake_kernel32.SetConsoleMode.assert_called_once()
        _handle_arg, new_mode = fake_kernel32.SetConsoleMode.call_args.args
        expected = (starting_mode & ~cg._ENABLE_QUICK_EDIT) | cg._ENABLE_EXTENDED_FLAGS
        assert new_mode == expected

    def test_returns_false_when_not_a_console(self):
        """GetConsoleMode returns 0 for redirected/piped stdin — handle gracefully."""
        fake_kernel32 = MagicMock()
        fake_kernel32.GetStdHandle.return_value = 0x123
        fake_kernel32.GetConsoleMode.return_value = 0  # fail
        fake_windll = MagicMock()
        fake_windll.kernel32 = fake_kernel32
        fake_ctypes = MagicMock()
        fake_ctypes.windll = fake_windll
        fake_ctypes.byref = lambda x: x
        fake_wintypes = MagicMock()

        class _DWORD:
            def __init__(self):
                self.value = 0

        class _HANDLE:
            def __init__(self, v):
                self.value = v

        fake_wintypes.DWORD = _DWORD
        fake_wintypes.HANDLE = _HANDLE

        with (
            patch.object(cg.sys, "platform", "win32"),
            patch.dict(sys.modules, {"ctypes": fake_ctypes, "ctypes.wintypes": fake_wintypes}),
        ):
            assert cg.disable_windows_quick_edit() is False
        fake_kernel32.SetConsoleMode.assert_not_called()


@pytest.mark.unit
class TestNonBlockingWriter:
    def test_write_does_not_block_when_sink_is_stuck(self):
        """The whole point: a frozen sink must not freeze the caller."""

        class _BlockingSink(io.StringIO):
            def __init__(self):
                super().__init__()
                self.released = threading.Event()

            def write(self, s):
                self.released.wait(timeout=5.0)
                return super().write(s)

        sink = _BlockingSink()
        writer = cg._NonBlockingWriter(sink, max_queue=4)
        try:
            start = time.monotonic()
            for _ in range(4):
                writer.write("hello\n")
            elapsed = time.monotonic() - start
            assert elapsed < 0.5, f"writes blocked for {elapsed:.2f}s"
        finally:
            sink.released.set()
            writer.close()

    def test_drops_oldest_when_queue_full(self):
        """Full queue must drop old messages, not block, and count drops."""

        class _BlockingSink(io.StringIO):
            def __init__(self):
                super().__init__()
                self.released = threading.Event()

            def write(self, s):
                self.released.wait(timeout=5.0)
                return super().write(s)

        sink = _BlockingSink()
        writer = cg._NonBlockingWriter(sink, max_queue=2)
        try:
            for _ in range(20):
                writer.write("x")
            assert writer.dropped > 0
        finally:
            sink.released.set()
            writer.close()

    def test_content_reaches_sink_when_unblocked(self):
        """Once the sink can accept writes, queued output must arrive in order."""
        sink = io.StringIO()
        writer = cg._NonBlockingWriter(sink, max_queue=10)
        for chunk in ("a", "b", "c"):
            writer.write(chunk)
        writer.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if sink.getvalue() == "abc":
                break
            time.sleep(0.01)
        assert sink.getvalue() == "abc"

    def test_exposes_fileno_and_encoding_and_isatty(self):
        """Downstream code (logging, tqdm) reads these attributes — must pass through."""
        target = MagicMock()
        target.fileno.return_value = 7
        target.encoding = "utf-16"
        target.errors = "strict"
        target.isatty.return_value = True
        target.name = "stub"
        writer = cg._NonBlockingWriter(target)
        assert writer.fileno() == 7
        assert writer.encoding == "utf-16"
        assert writer.errors == "strict"
        assert writer.isatty() is True
        writer.close()


@pytest.mark.unit
class TestInstallNonBlockingStdio:
    def test_no_op_when_stdout_not_tty(self):
        """Redirected stdout (pytest captures) should not be wrapped."""
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        assert cg.install_nonblocking_stdio() is False
        assert sys.stdout is original_stdout
        assert sys.stderr is original_stderr

    def test_wraps_tty_stdout(self):
        """When stdout reports isatty, install a non-blocking wrapper."""
        fake_stdout = MagicMock()
        fake_stdout.isatty.return_value = True
        fake_stdout.encoding = "utf-8"
        fake_stdout.errors = None
        fake_stdout.name = "fake-stdout"
        fake_stderr = MagicMock()
        fake_stderr.isatty.return_value = False  # only wrap stdout
        fake_stderr.name = "fake-stderr"

        with patch.object(sys, "stdout", fake_stdout), patch.object(sys, "stderr", fake_stderr):
            ok = cg.install_nonblocking_stdio()
            assert ok is True
            assert isinstance(sys.stdout, cg._NonBlockingWriter)
            assert sys.stderr is fake_stderr  # unchanged

    def test_idempotent(self):
        """Second call must be a no-op to avoid wrapping twice."""
        fake_stdout = MagicMock()
        fake_stdout.isatty.return_value = True
        fake_stdout.encoding = "utf-8"
        fake_stdout.errors = None
        fake_stdout.name = "fake"
        with patch.object(sys, "stdout", fake_stdout):
            assert cg.install_nonblocking_stdio() is True
            first = sys.stdout
            assert cg.install_nonblocking_stdio() is False
            assert sys.stdout is first


@pytest.mark.unit
class TestInstallConsoleGuards:
    def test_reports_both_outcomes(self):
        """The combined helper returns a dict capturing both guard states."""
        result = cg.install_console_guards()
        assert set(result.keys()) == {"quick_edit_disabled", "nonblocking_stdio"}
        assert all(isinstance(v, bool) for v in result.values())

    def test_quick_edit_disabled_by_default_is_false(self):
        """Without the opt-in env var, Quick Edit must stay on so users can copy text."""
        with patch.object(cg, "disable_windows_quick_edit") as mock_disable:
            result = cg.install_console_guards()
        mock_disable.assert_not_called()
        assert result["quick_edit_disabled"] is False

    def test_quick_edit_opt_in_env_var_invokes_disable(self):
        """Setting BFS_DISABLE_QUICK_EDIT=1 restores the stronger guard."""
        os.environ["BFS_DISABLE_QUICK_EDIT"] = "1"
        with patch.object(cg, "disable_windows_quick_edit", return_value=True) as mock_disable:
            result = cg.install_console_guards()
        mock_disable.assert_called_once()
        assert result["quick_edit_disabled"] is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "", "off", "  "])
    def test_quick_edit_opt_in_rejects_falsey_values(self, value):
        """Only explicit truthy values enable the opt-in."""
        os.environ["BFS_DISABLE_QUICK_EDIT"] = value
        with patch.object(cg, "disable_windows_quick_edit") as mock_disable:
            cg.install_console_guards()
        mock_disable.assert_not_called()
