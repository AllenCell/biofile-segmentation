"""Native folder and file dialogs that start in the project's own folders.

A browser's file dialog (``st.file_uploader``) cannot be told where to start, so picking a
project, a parameters CSV or a file list meant typing a path or clicking down from the
filesystem root. The desktop GUI runs on the user's own machine, so the server can open
the operating system's dialog instead, starting in the right folder.

The dialog runs in a short-lived child process: Tk created on Streamlit's script thread can
deadlock, and macOS only allows it on a process's main thread.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

# Set by the desktop launchers (bfs2-ui, the installer's .bat/.ps1/.sh), which start the GUI
# for a browser on this machine. Without it the GUI keeps only the upload widgets: a remote
# user reaching the server through a localhost port forward also looks local to Streamlit,
# and would get a dialog on the server's screen.
NATIVE_DIALOGS_ENV = "BFS2_NATIVE_DIALOGS"

# Seconds a dialog may stay open before the script run gives up on it. The session waits
# while the dialog is open, so a forgotten dialog must not hold it for long.
DIALOG_TIMEOUT_S = 300

_DIALOG_SCRIPT = r"""
import json
import sys
import tkinter as tk
from tkinter import filedialog

spec = json.loads(sys.argv[1])
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)  # in front of the app window, not behind it
root.update()
if spec["kind"] == "folder":
    path = filedialog.askdirectory(parent=root, initialdir=spec["initial"], title=spec["title"], mustexist=False)
else:
    path = filedialog.askopenfilename(
        parent=root, initialdir=spec["initial"], title=spec["title"], filetypes=[tuple(t) for t in spec["filetypes"]]
    )
root.destroy()
sys.stdout.write(json.dumps({"path": path or ""}))
"""


def native_dialogs_available(ip_address: str | None) -> bool:
    """True when a dialog opened by the server would appear in front of this user.

    Requires the desktop launcher's ``BFS2_NATIVE_DIALOGS=1``, a browser on this machine
    (``st.context.ip_address`` is None for one), Tk and a display. Anything else (a
    container, a remote session, a plain ``streamlit run``) keeps the upload widgets.
    """
    if os.environ.get(NATIVE_DIALOGS_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if ip_address is not None:
        return False
    if not _tk_loads():
        return False
    if sys.platform in ("win32", "darwin"):
        return True
    # Tk needs an X11 display; a Wayland session without XWayland has none to give it.
    return bool(os.environ.get("DISPLAY"))


@functools.cache
def _tk_loads() -> bool:
    """True when Tk's C extension imports: ``tkinter`` can be present while ``_tkinter`` or its Tcl/Tk libraries are not."""
    if importlib.util.find_spec("tkinter") is None:
        return False
    try:
        importlib.import_module("_tkinter")
    except ImportError:
        return False
    return True


def start_folder(*candidates: str | Path | None) -> Path:
    """The first candidate that exists, or its nearest existing parent; else the home folder."""
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        for folder in (path, *path.parents):
            if folder.is_dir():
                return folder
    return Path.home()


def _run_dialog(spec: dict) -> Path | None:
    cmd = [sys.executable, "-c", _DIALOG_SCRIPT, json.dumps(spec)]
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # no console flashing up
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=DIALOG_TIMEOUT_S,
            check=False,
            **kwargs,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Native %s dialog did not complete: %s", spec["kind"], exc)
        return None
    if proc.returncode != 0:
        logger.warning("Native %s dialog failed (exit %s): %s", spec["kind"], proc.returncode, proc.stderr.strip())
        return None
    try:
        chosen = json.loads(proc.stdout or "{}").get("path", "")
    except ValueError:
        logger.warning("Native %s dialog returned unreadable output: %r", spec["kind"], proc.stdout[:200])
        return None
    return Path(chosen) if chosen else None


def pick_folder(initial: str | Path, title: str) -> Path | None:
    """Ask for a folder, starting in ``initial``; None when cancelled."""
    return _run_dialog({"kind": "folder", "initial": str(initial), "title": title})


def pick_file(
    initial: str | Path, title: str, filetypes: Sequence[tuple[str, str]] = (("CSV files", "*.csv"),)
) -> Path | None:
    """Ask for an existing file, starting in ``initial``; None when cancelled."""
    return _run_dialog(
        {"kind": "file", "initial": str(initial), "title": title, "filetypes": [list(t) for t in filetypes]}
    )
