"""Executable launcher for the BFS2 Streamlit UI.

Issue #242: closing the GUI window must tear down the whole launcher → streamlit
→ worker process tree instead of orphaning it. We start the child in its own
process group / Job Object and register termination handlers so that when this
launcher exits (window closed, Ctrl-C, SIGTERM) the entire tree dies with it.
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

# How long a disconnected browser session survives before Streamlit reaps it and
# stops the script (Streamlit's default is 120s). A pipeline run executes inside
# the script run, so reaping the session kills the run -- and it dies silently,
# because Streamlit signals the stop with StopException, which derives from
# BaseException and so slips past every `except Exception` in the pipeline. A
# 10h47m preprocess was lost this way: it finished cleanly, then the overnight
# disconnect meant segmentation and features never ran. Kept in sync with
# .streamlit/config.toml, which covers the CWD-based launchers.
_DISCONNECTED_SESSION_TTL_SECONDS = 86400


def _build_command() -> list[str]:
    """Build the ``streamlit run`` command for the packaged entrypoint.

    The TTL override is passed on the command line rather than left to
    ``.streamlit/config.toml``: Streamlit reads that file relative to the
    current working directory, and the ``bfs2-ui`` console script inherits
    whatever CWD the shortcut had (typically the user's home) -- the same
    CWD-independence problem ``BFS2_MODELS_DIR`` solves in :func:`_build_env`.
    A user-supplied value in ``sys.argv`` wins, since it is appended after.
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


def main() -> None:
    """Run the packaged Streamlit app and tear down the tree when we exit."""
    cmd = _build_command()
    proc = _spawn_in_new_group(cmd)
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
