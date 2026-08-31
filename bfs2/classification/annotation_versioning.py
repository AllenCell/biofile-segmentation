"""Datetime-stamped annotation files, so no save ever overwrites the last one.

An annotation set is a training set: overwriting it in place loses the only record
of what a model was trained on. Every save therefore writes a *new* file whose stem
carries the current timestamp, and the caller is repointed at it.

The stamp is *replaced*, not appended — ``annotations_20260817_120000.json`` saved
again becomes ``annotations_20260817_131500.json``, never
``annotations_20260817_120000_20260817_131500.json``. :func:`destamp_stem` is the
single definition of that, and anything that needs a name stable across saves (a
review sidecar, a worklist) must derive it from the destamped stem rather than from
whatever the file happens to be called right now.

Extracted from the napari annotator's Save button so the sheet-review GUI writes
byte-identical files through the same path.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from bfs2.classification.annotations import AnnotationTemplate

logger = logging.getLogger(__name__)

# The repo-wide versioned-filename convention: `{stem}_{%Y%m%d_%H%M%S}{suffix}`.
# Matched anchored at the end so a stem that merely contains digits is untouched.
STAMP_RE = re.compile(r"_\d{8}_\d{6}$")
STAMP_FORMAT = "%Y%m%d_%H%M%S"


def destamp_stem(stem: str) -> str:
    """Strip a trailing ``_YYYYMMDD_HHMMSS`` from a filename stem.

    Idempotent, so it is safe to call on a stem that was never stamped. This is
    what makes a sidecar filename survive its own save: derive the sidecar from
    ``destamp_stem(annotations_path.stem)`` and it stays put while the annotations
    file gains a new stamp on every write.
    """
    return STAMP_RE.sub("", str(stem))


def stamped_path(path: str | Path, when: datetime | None = None) -> Path:
    """``<parent>/<destamped stem>_<YYYYMMDD_HHMMSS><suffix>``, never an existing file.

    ``when`` is injectable so a test can assert an exact filename instead of
    racing the clock.

    A second-resolution stamp is an identifier only by luck: two saves inside the
    same tick produce the same name and the second would overwrite the first,
    losing exactly the version someone saved twice to keep. A counter is appended
    until the name is free, matching what open_new_log_file does for logs.
    """
    path = Path(path)
    stamp = (when or datetime.now()).strftime(STAMP_FORMAT)
    stem = destamp_stem(path.stem)
    candidate = path.parent / f"{stem}_{stamp}{path.suffix}"
    counter = 2
    while candidate.exists():
        candidate = path.parent / f"{stem}_{stamp}_{counter}{path.suffix}"
        counter += 1
    return candidate


def apply_class_colors(template: Any, colors: dict[str, str] | None) -> int:
    """Write ``{class_name: hex}`` onto a template's classes. Returns how many took.

    Colors live on ``AnnotationTemplate.classes[].color`` and reach the JSON only
    through ``template.to_dict()``. ``AnnotationManager`` has **no** ``class_colors``
    attribute, so the annotator's long-standing
    ``manager.class_colors = state._class_colors`` merely set a stray attribute on
    the instance and the edited colors were dropped on every save.
    """
    if not colors or template is None:
        return 0
    applied = 0
    for annotation_class in getattr(template, "classes", []) or []:
        new_color = colors.get(getattr(annotation_class, "name", ""))
        if new_color:
            annotation_class.color = new_color
            applied += 1
    return applied


def save_annotations_stamped(
    manager: Any,
    path: str | Path | None = None,
    *,
    when: datetime | None = None,
    write_csv: bool = True,
    class_colors: dict[str, str] | None = None,
    repoint: bool = True,
) -> tuple[Path, Path | None]:
    """Save ``manager`` to a fresh datetime-stamped sibling of ``path``.

    ``path`` defaults to ``manager.save_path``. A ``.csv`` is written beside the
    JSON by default — correcting labels in a spreadsheet against a contact sheet is
    much faster than re-clicking cells, and "Append from CSV" reads it back.

    Returns ``(json_path, csv_path or None)``. Raises ``ValueError`` when no path is
    available anywhere, rather than the silent ``[WARN] No save path configured``
    the inlined version printed while discarding the save.
    """
    target = Path(path) if path is not None else getattr(manager, "save_path", None)
    if not target:
        raise ValueError(
            "Cannot save annotations: no path given and the manager has no save_path. "
            "Pass path=<file>.json, or set manager.save_path first."
        )

    apply_class_colors(getattr(manager, "template", None), class_colors)

    json_path = stamped_path(target, when=when)
    manager.save(json_path)
    if repoint:
        # So the next save stamps from this file, and the UI reports the newest one.
        manager.save_path = json_path
    n_annotations = len(manager)
    logger.info(f"Saved {n_annotations} annotations to {json_path}")

    csv_path: Path | None = None
    if write_csv:
        try:
            csv_path = json_path.with_suffix(".csv")
            # AnnotationManager has no save_csv; to_dataframe is its supported
            # route to a table. Its class column is `label`, which annotation_csv
            # already accepts, so the round trip works unchanged.
            manager.to_dataframe().to_csv(csv_path, index=False)
            logger.info(f"Saved {n_annotations} annotations to {csv_path}")
        except Exception as exc:  # noqa: BLE001 - the JSON is saved; the CSV is a convenience
            logger.warning(f"Could not write the CSV alongside the JSON: {exc}")
            csv_path = None

    return json_path, csv_path


def template_from_annotations_json(path: str | Path) -> AnnotationTemplate | None:
    """The ``template`` block of an annotations JSON, or None.

    Read straight from the raw JSON because ``CellAnnotationManager.load`` drops the
    class -> shortcut mapping: without this second pass the shortcuts are
    regenerated at launch and drift whenever the class order in the file differs
    from the regeneration order.

    Returns None when the file is missing, unreadable, or carries no classes —
    every one of which means "fall back to the default template", not an error.
    """
    from bfs2.classification.annotations import AnnotationTemplate

    try:
        with open(path) as handle:
            raw = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug(f"Could not read a template block from {path}: {exc}")
        return None

    block = raw.get("template") if isinstance(raw, dict) else None
    if not isinstance(block, dict) or not block.get("classes"):
        return None
    try:
        return AnnotationTemplate.from_dict(block)
    except (TypeError, ValueError) as exc:
        logger.debug(f"Template block in {path} could not be parsed: {exc}")
        return None
