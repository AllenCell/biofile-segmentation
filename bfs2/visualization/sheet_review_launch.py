"""Build and spawn the contact-sheet reviewer command.

Three callers need it — the CLI, the napari annotator's button, and the
Streamlit Classify tab — and a command assembled three times drifts three ways:
a flag added for one caller silently missing from the others is invisible until
someone tries the feature from the wrong entry point.

The reviewer is a separate PROCESS on purpose. It has to run with no raw data
and no GPU, and a napari crash in the annotator must not take a half-finished
review with it. Separate process should not mean separate discovery, though,
which is what the callers here are for.

:func:`build_reviewer_command` is pure and testable; :func:`launch_reviewer`
is the thin spawn around it.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

INDEX_FILENAME = "contact_sheet_index.csv"


def build_reviewer_command(
    index_csv: str | Path,
    annotations_file: str | Path,
    *,
    reviewer: str = "",
    raw_dir: str | Path | None = None,
    mask_dir: str | Path | None = None,
    voxel_z: float = 0.5,
    voxel_xy: float = 0.16,
    project_root: str | Path | None = None,
    segmented_variant: str = "",
    params_csv: str | Path | None = None,
    seg_model: str = "",
    gpu_device: int | None = None,
) -> list[str]:
    """The argv for one reviewer session.

    Paths are resolved so the child does not inherit the caller's working
    directory — Streamlit, the annotator and a shell all start somewhere
    different, and a relative path that works from one fails from another.

    ``-u`` because redirected stdout is block-buffered and a hard crash would
    drop the last several KB of the log, which is exactly the part that says why.
    """
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "bfs2.scripts.launch_sheet_reviewer",
        "--index_csv",
        str(Path(index_csv).expanduser().resolve()),
        "--annotations_file",
        str(Path(annotations_file).expanduser().resolve()),
    ]
    if reviewer:
        cmd += ["--reviewer", reviewer]
    if raw_dir:
        cmd += ["--raw_dir", str(Path(raw_dir).expanduser().resolve())]
    if mask_dir:
        cmd += ["--mask_dir", str(Path(mask_dir).expanduser().resolve())]
    if raw_dir or mask_dir:
        # Only meaningful with a data source; anisotropy is derived from them.
        cmd += ["--voxel_z", str(voxel_z), "--voxel_xy", str(voxel_xy)]
    if project_root:
        cmd += ["--project_root", str(Path(project_root).expanduser().resolve())]
    if segmented_variant:
        cmd += ["--segmented_variant", segmented_variant]
    if params_csv:
        cmd += ["--params_csv", str(Path(params_csv).expanduser().resolve())]
    if seg_model:
        cmd += ["--seg_model", seg_model]
    if gpu_device is not None:
        cmd += ["--gpu_device", str(int(gpu_device))]
    return cmd


def find_index_csvs(root: str | Path) -> list[Path]:
    """Every exported sheet index under ``root``, newest first.

    Newest first because the export a reviewer just made is the one they want,
    and the repo picks annotation files the same way (mtime, descending) rather
    than by name — a stamped name sorts correctly but a hand-renamed one does not.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = list(root.rglob(INDEX_FILENAME))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


# How each export flavour is named in the picker. "Training set" rather than
# "annotations" because that is what a reviewer calls it, and it is what the
# corrections feed back into.
FLAVOUR_LABELS = {
    "annotations": "Training set",
    "predictions": "Predictions",
    "disagreements": "Disagreements",
}
# The class-folder entry that reaches the disagreement export from inside the
# training set. Disagreements ARE training-set objects -- the annotated ones the
# model got wrong -- so they belong in the training set's class list rather than
# only as a separate export a reviewer has to know to go and find.
DISAGREEMENT_CLASS_LABEL = "disagreement (off the confusion diagonal)"


@dataclass(frozen=True)
class SheetSet:
    """One exported set of contact sheets, as offered in the picker."""

    label: str
    path: Path
    flavour: str


def discover_sheet_sets(root: str | Path) -> list[SheetSet]:
    """Every exported sheet index under ``root``, labelled by flavour.

    Newest first, matching find_index_csvs: the export just made is the one
    wanted. An index that cannot be read is skipped rather than failing the
    picker -- one broken export must not hide the rest.
    """
    import pandas as pd

    from bfs2.visualization.sheet_review import detect_sheet_flavour

    sets: list[SheetSet] = []
    for path in find_index_csvs(root):
        try:
            frame = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001 - one unreadable export must not hide the others
            logger.warning(f"Skipping unreadable sheet index {path}: {exc}")
            continue
        flavour = detect_sheet_flavour(frame)
        # The export folder's own name, so two exports of the same flavour are
        # tellable apart by the annotation set they came from.
        version = path.parent.name
        sets.append(SheetSet(f"{FLAVOUR_LABELS.get(flavour, flavour)} — {version}", path, flavour))
    return sets


def class_options(session: Any, sets: list[SheetSet]) -> list[tuple[str, str]]:
    """``(label, value)`` class-folder choices for a session.

    Always leads with every class, because filtering is a way to focus and the
    default has to be "show me everything". For a training set the
    disagreement export is offered as one more folder: those objects are
    annotated training examples the model disagreed with, and relabelling them
    is the point of looking at them at all.
    """
    options = [("All classes", "")]
    options += [(name, name) for name in sorted({i.sheet_class for i in session.items if i.sheet_class})]
    if getattr(session, "flavour", "") == "annotations" and any(s.flavour == "disagreements" for s in sets):
        options.append((DISAGREEMENT_CLASS_LABEL, DISAGREEMENT_CLASS_VALUE))
    return options


#: Sentinel value for the disagreement entry in the class picker; not a real
#: folder, so it cannot collide with one.
DISAGREEMENT_CLASS_VALUE = "\x00disagreements"


def launch_reviewer(cmd: list[str], wait: bool = False, log_file=None) -> subprocess.Popen | int:
    """Spawn the reviewer. Returns the Popen, or the exit code when ``wait``.

    Its own console on Windows, so the window's log is readable rather than
    interleaved with whatever spawned it.
    """
    logger.info(f"Launching the sheet reviewer: {' '.join(cmd[3:])}")
    if wait:
        return subprocess.run(cmd, check=False).returncode
    creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    stdout = log_file if log_file is not None else None
    return subprocess.Popen(
        cmd,
        creationflags=creationflags,
        stdout=stdout,
        stderr=subprocess.STDOUT if stdout is not None else None,
    )
