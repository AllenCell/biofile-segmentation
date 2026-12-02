"""Executable launcher for the BFS2 Streamlit UI.

Issue #242: closing the GUI window must tear down the whole launcher → streamlit
→ worker process tree instead of orphaning it. We start the child in its own
process group / Job Object and register termination handlers so that when this
launcher exits (window closed, Ctrl-C, SIGTERM) the entire tree dies with it.

The UI opens in its own app window (Edge, then Chrome/Chromium, ``--app=<url>``:
no tabs or address bar) rather than a browser tab, falling back to the default
browser. ``BFS2_UI_WINDOW=tab`` restores Streamlit's own tab.
"""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

# How long a disconnected browser session's *state* survives (Streamlit's
# default is 120s). It does NOT keep a running script alive -- Streamlit stops
# the script the moment the websocket closes, whatever this is set to -- so
# long stage loops run on a background job thread (background_jobs.py) and the
# TTL is what lets a reloaded page find the same session and re-attach to the
# job. Kept in sync with .streamlit/config.toml and bfs2/ui/.streamlit/config.toml
# (the latter, beside the entrypoint, also carries the theme and enables static
# font serving).
_DISCONNECTED_SESSION_TTL_SECONDS = 86400

_DEFAULT_PORT = 8501
# Streamlit answers this once the server is up, before any script run.
_HEALTH_PATH = "/_stcore/health"
# Cold start imports torch/cellpose on first page load, not before health, so
# the server itself is up in seconds; this only bounds a wedged start.
_READY_TIMEOUT_SECONDS = 180.0

# Chromium browsers that support --app, in preference order. Edge first: it
# ships with Windows 10/11, so it is the one that is always there.
_WINDOWS_APP_BROWSERS = (
    ("ProgramFiles(x86)", r"Microsoft\Edge\Application\msedge.exe"),
    ("ProgramFiles", r"Microsoft\Edge\Application\msedge.exe"),
    ("LOCALAPPDATA", r"Microsoft\Edge\Application\msedge.exe"),
    ("ProgramFiles", r"Google\Chrome\Application\chrome.exe"),
    ("ProgramFiles(x86)", r"Google\Chrome\Application\chrome.exe"),
    ("LOCALAPPDATA", r"Google\Chrome\Application\chrome.exe"),
)
_PATH_APP_BROWSERS = (
    "msedge",
    "microsoft-edge",
    "microsoft-edge-stable",
    "chrome",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)


def _free_port(preferred: int = _DEFAULT_PORT) -> int:
    """Return ``preferred`` if nothing is listening on it, else an OS-assigned port.

    The port has to be known up front to build the app window's URL, and an
    explicit ``--server.port`` that is taken makes Streamlit fail rather than
    move on -- so a second BFS2 window must not reuse the first one's port.
    """
    if _port_is_free(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_is_free(port: int) -> bool:
    """True if nothing is bound to ``port`` on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _user_port(argv: list[str]) -> int | None:
    """The ``--server.port`` the user passed, in either ``--k v`` or ``--k=v`` form."""
    for i, arg in enumerate(argv):
        if arg.startswith("--server.port="):
            return int(arg.split("=", 1)[1])
        if arg == "--server.port" and i + 1 < len(argv):
            return int(argv[i + 1])
    return None


def _app_window_plan(argv: list[str]) -> tuple[list[str], str | None]:
    """Decide whether to open our own app window.

    Returns the extra ``streamlit run`` options and the URL to open, or
    ``([], None)`` to leave Streamlit's own behaviour alone: when the user asked
    for a tab (``BFS2_UI_WINDOW=tab``) or passed ``--server.headless`` (a remote
    or scripted launch that wants no window at all).
    """
    if os.environ.get("BFS2_UI_WINDOW", "app").strip().lower() == "tab":
        return [], None
    if any(arg.startswith("--server.headless") for arg in argv):
        return [], None
    extra = ["--server.headless", "true"]  # we open the window; Streamlit must not open a tab too
    port = _user_port(argv)
    if port is None:
        port = _free_port()
        extra += ["--server.port", str(port)]
    elif not _port_is_free(port):
        # Streamlit will fail to bind, but whatever already holds the port may
        # answer the health check first -- often another BFS2 -- and the window
        # would open on that. Stay headless and open nothing.
        return extra, None
    return extra, f"http://localhost:{port}"


def _find_app_browser() -> str | None:
    """Path to Edge, else Chrome/Chromium, or None when neither is installed."""
    if sys.platform == "win32":
        for env_var, relative in _WINDOWS_APP_BROWSERS:
            base = os.environ.get(env_var)
            if base and (Path(base) / relative).is_file():
                return str(Path(base) / relative)
    for name in _PATH_APP_BROWSERS:
        found = shutil.which(name)
        if found:
            return found
    return None


def _wait_until_ready(proc: subprocess.Popen[Any], url: str, timeout: float = _READY_TIMEOUT_SECONDS) -> bool:
    """Poll Streamlit's health endpoint; False if the server died or never came up."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + _HEALTH_PATH, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def _open_app_window(url: str) -> None:
    """Open ``url`` as an app window, or in the default browser if no Chromium is found."""
    browser = _find_app_browser()
    if browser is not None:
        try:
            subprocess.Popen(
                [browser, f"--app={url}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def _open_when_ready(proc: subprocess.Popen[Any], url: str) -> None:
    """Open the window once the server answers; skip it if the server died."""
    if _wait_until_ready(proc, url) or proc.poll() is None:
        # Still running after the timeout: open anyway, a slow start beats no window.
        _open_app_window(url)


def _build_command(extra: list[str] | None = None) -> list[str]:
    """Build the ``streamlit run`` command for the packaged entrypoint.

    The TTL override is passed on the command line rather than left to
    ``.streamlit/config.toml``: Streamlit reads that file relative to the
    current working directory, and the ``bfs2-ui`` console script inherits
    whatever CWD the shortcut had (typically the user's home) -- the same
    CWD-independence problem ``BFS2_MODELS_DIR`` solves in :func:`_build_env`.
    ``extra`` (the app-window options) and a user-supplied value in
    ``sys.argv`` both come after it, and ``sys.argv`` last so the user wins.
    """
    entrypoint = Path(__file__).resolve().with_name("streamlit_entrypoint.py")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(entrypoint),
        "--server.disconnectedSessionTTL",
        str(_DISCONNECTED_SESSION_TTL_SECONDS),
        *(extra or []),
        *sys.argv[1:],
    ]


def _build_env() -> dict[str, str]:
    """Return the child environment with ``BFS2_MODELS_DIR`` pinned to the install.

    Model dirs are configured as paths relative to the install root
    (``models/segmentation_models``, ``models/labelfree``), and discovery
    resolves relatives against the *current working directory*. The generated
    ``.bat``/``.ps1`` launchers ``cd`` to the install root first, but the pip
    console-script ``bfs2-ui.exe`` cannot — so launching from a shortcut left
    CWD at the user's home directory and every bundled model silently
    disappeared from the selectors.

    Pinning ``BFS2_MODELS_DIR`` makes discovery CWD-independent for all three
    launchers: ``_resolve_models_root`` rebases any relative ``models/...``
    path onto it. ``sys.prefix`` is the venv (``<install>/BFS/.venv``), so its
    parent is the install root that holds ``models/``. An existing value is
    never overwritten — Docker/Beaker set it explicitly.
    """
    env = dict(os.environ)
    if env.get("BFS2_MODELS_DIR", "").strip():
        return env
    models_dir = Path(sys.prefix).parent / "models"
    if models_dir.is_dir():
        env["BFS2_MODELS_DIR"] = str(models_dir)
    return env


def _spawn_in_new_group(cmd: list[str]) -> subprocess.Popen[Any]:
    """Spawn the child so it can be killed as a whole tree on either platform.

    POSIX: ``start_new_session=True`` puts the child in a new process group so we
    can signal the entire group. Windows: ``CREATE_NEW_PROCESS_GROUP`` plus a Job
    Object (assigned below) ensures children die with the launcher.
    """
    popen_kwargs: dict[str, Any] = {"env": _build_env()}
    if sys.platform == "win32":  # pragma: no cover — Windows-only
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        popen_kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **popen_kwargs)


def _assign_to_job_object(proc: subprocess.Popen[Any]) -> Any | None:  # pragma: no cover — Windows-only
    """Assign ``proc`` to a Job Object that kills children when the job closes.

    Returns the job handle (which must be kept alive for the lifetime of the
    launcher) or ``None`` if Job Objects are unavailable. Import-guarded so this
    module imports cleanly on non-Windows platforms.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        JobObjectExtendedLimitInformation = 9

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(job)
            return None

        PROCESS_TERMINATE = 0x0001
        PROCESS_SET_QUOTA = 0x0100
        handle = kernel32.OpenProcess(PROCESS_TERMINATE | PROCESS_SET_QUOTA, False, proc.pid)
        if not handle:
            kernel32.CloseHandle(job)
            return None
        try:
            if not kernel32.AssignProcessToJobObject(job, handle):
                kernel32.CloseHandle(job)
                return None
        finally:
            kernel32.CloseHandle(handle)
        return job
    except Exception:
        # Any failure here just means we fall back to the process-group teardown.
        return None


def _terminate_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate the child process tree, escalating to kill if needed."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":  # pragma: no cover — Windows-only
            proc.terminate()
        else:
            import os

            # Signal the whole process group (negative pid) started via
            # start_new_session=True so streamlit's children die too.
            os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass

    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover — timing-dependent
        try:
            if sys.platform == "win32":
                proc.kill()
            else:
                import os

                os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _enable_native_dialogs(argv: list[str], env: dict[str, str] | os._Environ[str]) -> None:
    """Let the GUI open the system's folder/file dialogs unless this is a headless launch.

    A launch that is not headless serves a browser on this machine (the app window or a
    tab); ``--server.headless`` is a remote or scripted launch. An explicit value wins.
    """
    from bfs2.ui.streamlit_app.native_dialog import NATIVE_DIALOGS_ENV

    if not _headless_requested(argv):
        env.setdefault(NATIVE_DIALOGS_ENV, "1")


def _headless_requested(argv: list[str]) -> bool:
    """True when ``argv`` turns ``--server.headless`` on (``--k v`` or ``--k=v``; bare means true)."""
    headless = False
    for i, arg in enumerate(argv):
        if arg.startswith("--server.headless="):
            headless = arg.split("=", 1)[1].strip().lower() in ("true", "1", "yes", "on")
        elif arg == "--server.headless":
            value = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "true"
            headless = value.strip().lower() in ("true", "1", "yes", "on")
    return headless


def main() -> None:
    """Run the packaged Streamlit app and tear down the tree when we exit."""
    _enable_native_dialogs(sys.argv[1:], os.environ)
    extra, url = _app_window_plan(sys.argv[1:])
    proc = _spawn_in_new_group(_build_command(extra))
    if url is not None:
        threading.Thread(target=_open_when_ready, args=(proc, url), daemon=True).start()
    # Keep the Job Object handle bound for main()'s lifetime: dropping it would let
    # GC close the job and KILL_ON_JOB_CLOSE would terminate the children immediately.
    job = _assign_to_job_object(proc)  # noqa: F841 - intentionally kept alive

    atexit.register(_terminate_tree, proc)

    def _handle_signal(signum: int, _frame: Any) -> None:  # pragma: no cover — signal-driven
        _terminate_tree(proc)
        raise SystemExit(128 + signum)

    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(_sig, _handle_signal)
        except (ValueError, OSError):  # pragma: no cover — non-main-thread / unsupported
            pass

    try:
        returncode = proc.wait()
    finally:
        _terminate_tree(proc)
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
