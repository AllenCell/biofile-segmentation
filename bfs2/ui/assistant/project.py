"""Choosing the project folder for the Claude assistant when BFS2 starts without one.

A fresh BFS2 opens the default project, ``<working directory>/project`` (the install
folder on Windows), which belongs to no dataset. The assistant can start there, but
before it writes outputs it moves the work into a real project folder: next to the
input data and named after it unless the user names one. Nothing here calls Streamlit;
the BFS tab opens the folder through the same path as the sidebar
(``streamlit_app.project_switch.open_project``).
"""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from bfs2.config.params_io import load_params_csv, update_params_in_csv

#: The folder a fresh session opens (``AppState.project_root``) and the sidebar's fallback name.
DEFAULT_PROJECT_DIRNAME = "project"
PARAMS_RELPATH = Path("configs") / "processing_parameters.csv"
#: Suffix of a project folder named after its data: ``D:/data/exp1.nd2`` -> ``D:/data/exp1_BFS``.
PROJECT_SUFFIX = "_BFS"
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def default_project_root() -> Path:
    """The folder a session without a chosen project uses (``AppState.project_root``)."""
    return Path.cwd() / DEFAULT_PROJECT_DIRNAME


def is_default_project_root(root: str | Path | None) -> bool:
    """True when no project was chosen: blank, the sidebar's fallback name, or the default folder."""
    text = str(root or "").strip()
    if text in ("", DEFAULT_PROJECT_DIRNAME):
        return True
    try:
        return Path(text).resolve() == default_project_root().resolve()
    except OSError:
        return False


def project_unchosen(root: str | Path | None) -> bool:
    """True while no project folder is chosen: BFS2's default folder that holds no pipeline outputs.

    A default folder that already holds outputs is a project the user works in (an install's
    ``project`` folder often is), so it counts as chosen and its outputs are not left behind.
    """
    if not is_default_project_root(root):
        return False
    from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

    return not [s for s in auto_detect_completed_stages(Path(str(root or "").strip() or ".")) if s != "load_data"]


def project_folder_for_data(data_path: str) -> Path:
    """A project folder next to the data, named after it: ``exp1.nd2`` -> ``exp1_BFS``.

    A TIFF is read as its folder, so ``plate3/a.ome.tif`` gives ``plate3_BFS`` beside ``plate3``.
    """
    if _URL_SCHEME.match(data_path):
        raise ValueError(
            f"{data_path} is a URL, so there is no folder next to it. Ask the user where the project should go."
        )
    data = Path(data_path)
    if data.name.lower().endswith((".tif", ".tiff")):
        # BFS2 reads a TIFF as its folder, so the project goes beside the folder, never inside it.
        data = data.parent
    name = data.name if data.is_dir() else data.name.split(".")[0]
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "data"
    return data.parent / f"{safe}{PROJECT_SUFFIX}"


def _input_of(params: dict[str, str]) -> str:
    if params.get("input_mode") == "CSV File of Paths":
        return str(params.get("file_list_csv") or params.get("raw") or "").strip()
    return str(params.get("raw") or "").strip()


@dataclass(frozen=True)
class FolderCheck:
    """What a candidate project folder holds: ``new`` (absent or empty), ``same`` (a project for
    this input), ``other_project`` (a project for other data) or ``not_a_project`` (other files)."""

    kind: str
    detail: str = ""


def check_project_folder(target: Path, params: dict[str, str]) -> FolderCheck:
    """Whether ``target`` can become this input's project without touching anyone else's work."""
    if not target.exists():
        return FolderCheck("new")
    if not target.is_dir():
        return FolderCheck("not_a_project", f"{target} is a file.")
    if not any(target.iterdir()):
        return FolderCheck("new")
    csv = target / PARAMS_RELPATH
    if not csv.is_file():
        return FolderCheck("not_a_project", f"{target} already holds other files.")
    theirs = _input_of(load_params_csv(csv))
    ours = _input_of(params)
    if theirs and ours and Path(theirs) == Path(ours):
        return FolderCheck("same", f"{target} is already the project for {ours}.")
    return FolderCheck("other_project", f"{target} is the project for {theirs or 'no input yet'}.")


#: Settings that describe where a project is, not how its data is processed: never offered for a merge.
_NOT_MERGED = frozenset({"project_root", "stages_completed", "csv_filepath"})


def prepared_differences(prepared: dict[str, str], existing: dict[str, str]) -> list[dict[str, str]]:
    """The settings prepared so far (those off their registry default) that an existing project's
    parameters file holds differently: ``[{name, folder, prepared}]``, in registry order."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    differing = []
    for row in DEFAULT_PARAMS:
        name = row["Parameter"]
        value = str(prepared.get(name, "")).strip()
        if name in _NOT_MERGED or name not in prepared or value == str(row["Value"]).strip():
            continue
        folder = str(existing.get(name, "")).strip()
        if folder != value:
            differing.append({"name": name, "folder": folder, "prepared": value})
    return differing


def create_project(target: Path, source_csv: Path) -> Path:
    """Make ``target`` a project holding the current settings; return its CSV.

    The settings file is copied, ``project_root`` is set, and a file list kept inside the old
    project (``paths_csv/``) moves with it. Never called on a folder that holds a project. The
    assistant's own state moves separately (``AssistantSession.relocate``).
    """
    csv = target / PARAMS_RELPATH
    csv.parent.mkdir(parents=True, exist_ok=True)
    if source_csv.is_file():
        shutil.copy2(source_csv, csv)
    updates = {"project_root": str(target)}
    if csv.is_file():
        listing = carry_file_list(
            str(load_params_csv(csv).get("file_list_csv") or ""), source_csv.parent.parent, target
        )
        if listing is not None:
            updates["file_list_csv"] = listing
    else:
        from bfs2.config.params_io import ensure_default_params

        ensure_default_params(csv)
    update_params_in_csv(csv, updates, stage_hint="io")
    return csv


def carry_file_list(listing: str, old_root: Path, target: Path) -> str | None:
    """Copy a file list kept inside the old project (``paths_csv/``) into ``target``; return its new path.

    None when ``listing`` is empty, missing, or lives outside the old project (it is then left where it is).
    """
    if not listing or not Path(listing).is_file() or not Path(listing).resolve().is_relative_to(old_root.resolve()):
        return None
    moved = target / Path(listing).resolve().relative_to(old_root.resolve())
    # Never over a list the target already keeps under that name (a merge into an existing project).
    n = 1
    while moved.exists():
        moved = moved.with_name(f"{Path(listing).stem}_{n}{Path(listing).suffix}")
        n += 1
    moved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(listing, moved)
    return str(moved)


def back_up_assistant_state(target: Path, state_dirname: str) -> Path | None:
    """Keep a copy of the assistant state an existing project folder holds; return it, or None.

    Moving a conversation into an existing project saves its own state over the folder's
    ``state.json`` (its earlier conversation, pending changes and Undo history), so that file
    is copied aside first. An earlier backup is never overwritten.
    """
    state = target / state_dirname / "state.json"
    if not state.is_file():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    index = 0
    while True:
        backup = state.with_name(f"state.{stamp}{f'_{index}' if index else ''}.json.bak")
        try:
            # Exclusive create: two sessions moving in at once can never pick the same copy.
            with open(backup, "xb") as out, open(state, "rb") as source:
                shutil.copyfileobj(source, out)
        except FileExistsError:
            index += 1
            continue
        return backup


__all__ = [
    "DEFAULT_PROJECT_DIRNAME",
    "PROJECT_SUFFIX",
    "FolderCheck",
    "back_up_assistant_state",
    "check_project_folder",
    "create_project",
    "default_project_root",
    "is_default_project_root",
    "prepared_differences",
    "project_folder_for_data",
    "project_unchosen",
]
