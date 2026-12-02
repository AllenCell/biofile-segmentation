"""Tests for the Streamlit launcher process-tree teardown (issue #242, Bug B).

The Windows Job Object / signal-handler paths cannot run on Linux CI, so we test
the platform-agnostic logic: command building, new-process-group spawn kwargs,
and that the launcher tears down the child on exit.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

import bfs2.ui.streamlit_launcher as launcher


@pytest.mark.unit
def test_build_command_runs_streamlit_entrypoint():
    """Issue #242: launcher builds a `streamlit run <entrypoint>` command."""
    cmd = launcher._build_command()
    assert cmd[0] == sys.executable
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4].endswith("streamlit_entrypoint.py")


@pytest.mark.unit
def test_build_env_pins_models_dir_to_install_root(monkeypatch, tmp_path):
    """Bundled models resolve from the install root, not the launch CWD."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert launcher._build_env()["BFS2_MODELS_DIR"] == str(models_dir)


@pytest.mark.unit
def test_build_env_preserves_explicit_models_dir(monkeypatch, tmp_path):
    """An explicit BFS2_MODELS_DIR (Docker/Beaker mount) is never overwritten."""
    monkeypatch.setenv("BFS2_MODELS_DIR", "/mounted/models")
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert launcher._build_env()["BFS2_MODELS_DIR"] == "/mounted/models"


@pytest.mark.unit
def test_build_env_omits_models_dir_when_absent(monkeypatch, tmp_path):
    """No models/ beside the venv (dev checkout) leaves the env untouched."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert "BFS2_MODELS_DIR" not in launcher._build_env()


@pytest.mark.unit
def test_spawn_in_new_group_passes_env_with_models_dir(monkeypatch, tmp_path):
    """The pinned models dir reaches the spawned Streamlit child."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(launcher.sys, "platform", "linux")

    with patch.object(launcher.subprocess, "Popen") as popen:
        launcher._spawn_in_new_group(["echo", "hi"])

    _, kwargs = popen.call_args
    assert kwargs["env"]["BFS2_MODELS_DIR"] == str(tmp_path / "models")


@pytest.mark.unit
def test_spawn_in_new_group_uses_new_session_on_posix(monkeypatch):
    """Issue #242: on POSIX the child starts in a new session/process group."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    with patch.object(launcher.subprocess, "Popen") as popen:
        launcher._spawn_in_new_group(["echo", "hi"])
    _, kwargs = popen.call_args
    assert kwargs.get("start_new_session") is True
    assert "creationflags" not in kwargs


@pytest.mark.unit
def test_terminate_tree_noop_when_already_exited():
    """Issue #242: a finished child is not signalled again."""
    proc = MagicMock()
    proc.poll.return_value = 0
    launcher._terminate_tree(proc)
    proc.terminate.assert_not_called()


@pytest.mark.unit
def test_terminate_tree_signals_group_on_posix(monkeypatch):
    """Issue #242: a live child's whole process group is terminated on POSIX."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    proc = MagicMock()
    proc.poll.return_value = None
    proc.pid = 4321
    killed: list[tuple[int, int]] = []

    import os

    # raising=False: os.killpg doesn't exist on Windows, but the launcher only
    # reaches it on the (here-forced) POSIX path, so inject a stand-in either way.
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)
    launcher._terminate_tree(proc)

    assert killed and killed[0][0] == 4321
    proc.wait.assert_called_once()


@pytest.mark.unit
def test_main_registers_teardown_and_propagates_returncode(monkeypatch):
    """Issue #242: main spawns, registers atexit teardown, returns child's code."""
    proc = MagicMock()
    proc.wait.return_value = 7
    proc.poll.return_value = 7

    monkeypatch.setattr(launcher, "_spawn_in_new_group", lambda cmd: proc)
    monkeypatch.setattr(launcher, "_assign_to_job_object", lambda p: None)
    registered: list = []
    monkeypatch.setattr(launcher.atexit, "register", lambda fn, *a: registered.append((fn, a)))
    monkeypatch.setattr(launcher.signal, "signal", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 7
    assert any(fn is launcher._terminate_tree for fn, _ in registered)


@pytest.mark.unit
def test_build_command_raises_the_disconnected_session_ttl():
    """A long run must survive a browser disconnect, whatever the launch CWD.

    Streamlit reaps a disconnected session after ``disconnectedSessionTTL``
    (120s by default) and stops the script -- which for BFS2 kills the pipeline
    run executing inside it. ``.streamlit/config.toml`` covers the launchers
    that ``cd`` to the install root first, but the ``bfs2-ui`` console script
    inherits the shortcut's CWD, so it has to pass the override explicitly.
    """
    cmd = launcher._build_command()

    assert "--server.disconnectedSessionTTL" in cmd, (
        "bfs2-ui no longer raises the session TTL; an overnight pipeline run would be "
        "reaped 2 minutes after the browser disconnects."
    )
    ttl = cmd[cmd.index("--server.disconnectedSessionTTL") + 1]
    assert int(ttl) == 86400, (
        f"expected the documented 24h TTL, got {ttl}s. The value is load-bearing: it is what\n"
        f"lets an overnight run outlast a browser disconnect, and .streamlit/config.toml is\n"
        f"pinned to the same number."
    )
    # The entrypoint must still come before any option, and user args after.
    assert cmd.index("--server.disconnectedSessionTTL") > 4


@pytest.mark.unit
def test_launcher_ttl_matches_the_shipped_config_toml():
    """The two mechanisms must agree, or the launch path silently changes behaviour."""
    import tomllib
    from pathlib import Path

    config_toml = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert config_toml.exists(), f"missing {config_toml}; CWD-based launchers lose the TTL override"

    # Parsed, not grepped: Streamlit reads the key from the [server] table, so the
    # same line under any other table would satisfy a regex and change nothing.
    config = tomllib.loads(config_toml.read_text())
    assert "disconnectedSessionTTL" in config.get("server", {}), (
        "disconnectedSessionTTL is not set under [server] in .streamlit/config.toml"
    )
    assert config["server"]["disconnectedSessionTTL"] == launcher._DISCONNECTED_SESSION_TTL_SECONDS, (
        "config.toml and streamlit_launcher disagree on the session TTL, so the two launch "
        "paths would behave differently for the same run."
    )


# ---------------------------------------------------------------------------
# App window (Edge first, then Chrome/Chromium, then the default browser)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_app_window_plan_runs_headless_on_a_known_port(monkeypatch):
    """By default Streamlit must not open its own tab, and the URL must name the port it binds."""
    monkeypatch.delenv("BFS2_UI_WINDOW", raising=False)
    monkeypatch.setattr(launcher, "_free_port", lambda: 8765)

    extra, url = launcher._app_window_plan([])

    assert extra == ["--server.headless", "true", "--server.port", "8765"]
    assert url == "http://localhost:8765"


@pytest.mark.unit
@pytest.mark.parametrize("argv", [["--server.port", "9000"], ["--server.port=9000"]])
def test_app_window_plan_uses_the_users_port(monkeypatch, argv):
    """An explicit --server.port is honoured, not overridden with a second one."""
    monkeypatch.delenv("BFS2_UI_WINDOW", raising=False)
    monkeypatch.setattr(launcher, "_port_is_free", lambda port: True)

    extra, url = launcher._app_window_plan(argv)

    assert "--server.port" not in extra
    assert url == "http://localhost:9000"


@pytest.mark.unit
def test_app_window_plan_opens_nothing_when_the_users_port_is_taken(monkeypatch):
    """Whatever holds a taken port may answer the health check, so no window may open on it."""
    import socket

    monkeypatch.delenv("BFS2_UI_WINDOW", raising=False)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]

        extra, url = launcher._app_window_plan(["--server.port", str(taken)])

    assert url is None
    # Still headless: Streamlit must not open a tab of its own either.
    assert extra == ["--server.headless", "true"]


@pytest.mark.unit
def test_app_window_plan_steps_aside_for_tab_mode_and_headless(monkeypatch):
    """BFS2_UI_WINDOW=tab and an explicit --server.headless both leave Streamlit alone."""
    monkeypatch.setenv("BFS2_UI_WINDOW", "tab")
    assert launcher._app_window_plan([]) == ([], None)

    monkeypatch.delenv("BFS2_UI_WINDOW")
    assert launcher._app_window_plan(["--server.headless", "true"]) == ([], None)


@pytest.mark.unit
def test_build_command_puts_user_args_after_the_app_window_options(monkeypatch):
    """The user's own options must win over the launcher's."""
    monkeypatch.setattr(launcher.sys, "argv", ["bfs2-ui", "--server.port", "9000"])

    cmd = launcher._build_command(["--server.headless", "true"])

    assert cmd.index("--server.headless") < cmd.index("--server.port")


@pytest.mark.unit
def test_free_port_prefers_the_default_and_moves_off_a_taken_one():
    """A second BFS2 window must not collide with the first one's port."""
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        other = launcher._free_port(taken)
        assert other != taken

    assert launcher._free_port(other) == other


@pytest.mark.unit
def test_find_app_browser_prefers_edge_over_chrome_on_windows(monkeypatch, tmp_path):
    """Edge ships with Windows, so it wins whenever both are installed."""
    # Built exactly as the launcher builds them, so this runs on Linux CI too
    # (where the backslashes are part of one file name) and on Windows.
    edge = tmp_path / r"Microsoft\Edge\Application\msedge.exe"
    chrome = tmp_path / r"Google\Chrome\Application\chrome.exe"
    for exe in (edge, chrome):
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"")
    monkeypatch.setattr(launcher.sys, "platform", "win32")
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(tmp_path))

    assert launcher._find_app_browser() == str(edge)

    edge.unlink()
    assert launcher._find_app_browser() == str(chrome)


@pytest.mark.unit
def test_find_app_browser_searches_path_then_gives_up(monkeypatch):
    """Off Windows the browsers are found on PATH; none installed means None."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None)
    assert launcher._find_app_browser() == "/usr/bin/chromium"

    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    assert launcher._find_app_browser() is None


@pytest.mark.unit
def test_open_app_window_uses_app_mode(monkeypatch):
    """A found browser is started with --app=<url>, so there are no tabs or address bar."""
    popen = MagicMock()
    monkeypatch.setattr(launcher, "_find_app_browser", lambda: "msedge.exe")
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    opened = MagicMock()
    monkeypatch.setattr(launcher.webbrowser, "open", opened)

    launcher._open_app_window("http://localhost:8501")

    assert popen.call_args.args[0] == ["msedge.exe", "--app=http://localhost:8501"]
    opened.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("browser_fails", [False, True])
def test_open_app_window_falls_back_to_the_default_browser(monkeypatch, browser_fails):
    """No Chromium browser, or one that will not start, still opens the app somewhere."""
    monkeypatch.setattr(launcher, "_find_app_browser", lambda: "msedge.exe" if browser_fails else None)
    monkeypatch.setattr(launcher.subprocess, "Popen", MagicMock(side_effect=OSError("blocked")))
    opened = MagicMock()
    monkeypatch.setattr(launcher.webbrowser, "open", opened)

    launcher._open_app_window("http://localhost:8501")

    opened.assert_called_once_with("http://localhost:8501")


@pytest.mark.unit
def test_wait_until_ready_polls_the_health_endpoint():
    """The window opens only once Streamlit answers /_stcore/health."""
    import http.server

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/_stcore/health" else 404)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    import threading

    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        proc = MagicMock()
        proc.poll.return_value = None
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert launcher._wait_until_ready(proc, url, timeout=5) is True
    finally:
        server.shutdown()


@pytest.mark.unit
def test_wait_until_ready_gives_up_when_the_server_dies_or_times_out():
    """A crashed server must not leave the launcher waiting, nor a stuck one forever."""
    port = launcher._free_port(0)
    dead = MagicMock()
    dead.poll.return_value = 1
    assert launcher._wait_until_ready(dead, f"http://127.0.0.1:{port}", timeout=5) is False

    alive = MagicMock()
    alive.poll.return_value = None
    assert launcher._wait_until_ready(alive, f"http://127.0.0.1:{port}", timeout=0.1) is False


@pytest.mark.unit
@pytest.mark.parametrize(("ready", "alive", "opens"), [(True, None, True), (False, None, True), (False, 1, False)])
def test_open_when_ready_skips_the_window_only_for_a_dead_server(monkeypatch, ready, alive, opens):
    """Ready or merely slow opens the window; a server that exited opens nothing."""
    proc = MagicMock()
    proc.poll.return_value = alive
    monkeypatch.setattr(launcher, "_wait_until_ready", lambda p, u: ready)
    opened = MagicMock()
    monkeypatch.setattr(launcher, "_open_app_window", opened)

    launcher._open_when_ready(proc, "http://localhost:8501")

    assert opened.called is opens


@pytest.mark.unit
def test_main_opens_the_app_window_in_the_background(monkeypatch):
    """main() hands the window to a thread so it still owns signals and teardown."""
    proc = MagicMock()
    proc.wait.return_value = 0
    proc.poll.return_value = 0
    monkeypatch.setattr(launcher, "_app_window_plan", lambda argv: (["--server.headless", "true"], "http://x"))
    spawned: list = []
    monkeypatch.setattr(launcher, "_spawn_in_new_group", lambda cmd: spawned.append(cmd) or proc)
    monkeypatch.setattr(launcher, "_assign_to_job_object", lambda p: None)
    monkeypatch.setattr(launcher.atexit, "register", lambda *a: None)
    monkeypatch.setattr(launcher.signal, "signal", lambda *a, **k: None)
    threads = MagicMock()
    monkeypatch.setattr(launcher.threading, "Thread", threads)

    with pytest.raises(SystemExit):
        launcher.main()

    assert "--server.headless" in spawned[0]
    assert threads.call_args.kwargs["target"] is launcher._open_when_ready
    assert threads.call_args.kwargs["args"] == (proc, "http://x")
    threads.return_value.start.assert_called_once_with()


@pytest.mark.unit
def test_app_icon_ships_with_the_package():
    """The app window's taskbar icon is the page favicon, so the PNG must be package data."""
    import tomllib
    from pathlib import Path

    icon = Path(launcher.__file__).resolve().parent / "streamlit_app" / "assets" / "bfs2_icon.png"
    assert icon.is_file()
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert "assets/*.png" in pyproject["tool"]["setuptools"]["package-data"]["bfs2.ui.streamlit_app"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("argv", "preset", "expected"),
    [
        ([], None, "1"),  # app window or tab on this machine
        (["--server.headless", "true"], None, None),  # remote or scripted
        (["--server.headless=true"], None, None),
        ([], "0", "0"),  # an explicit value wins
        (["--server.headless=false"], None, "1"),  # Streamlit opens a local browser itself
        (["--server.headless", "false"], None, "1"),
        (["--server.headless"], None, None),  # bare flag means true
    ],
)
def test_only_a_launch_for_this_machine_enables_native_dialogs(argv, preset, expected):
    from bfs2.ui.streamlit_app.native_dialog import NATIVE_DIALOGS_ENV
    from bfs2.ui.streamlit_launcher import _enable_native_dialogs

    env = {} if preset is None else {NATIVE_DIALOGS_ENV: preset}
    _enable_native_dialogs(argv, env)
    assert env.get(NATIVE_DIALOGS_ENV) == expected
