"""Read annotations back from a CSV, whichever tool produced it.

Correcting labels by editing a spreadsheet while looking at a contact sheet is
far faster than re-clicking cells in the napari GUI, and a classifier's own
``predictions.csv`` is the obvious seed for adapting a model to a new dataset.
Both are just tables of (scene, object, timepoint) -> class, but three
different producers spell the class column three different ways:

===========================  =====================  ==========================
Producer                     class column           confidence column
===========================  =====================  ==========================
``CellAnnotationManager``    ``class_label``        ``confidence``
contact-sheet index CSV      ``annotation_class``   ``probability``
classifier predictions CSV   ``predicted_class``    ``confidence``
===========================  =====================  ==========================

This module normalises any of them onto a canonical ``class_label`` column and
reports what it did, so the caller can tell the user how many rows were used
and why any were dropped — silently importing 12 of 400 rows would be worse
than failing.

Note the annotation tool's manager is
:class:`bfs2.classification.annotations.AnnotationManager`, which is a
*different* class from ``CellAnnotationManager`` in
:mod:`bfs2.classification.annotation_manager` and has neither ``merge`` nor
``from_dataframe``. Hence :func:`load_annotation_rows` hands back rows and
:func:`apply_rows_to_manager` applies them through ``add_annotation``, which
is already add-or-update.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Candidate class columns, most authoritative first. A contact-sheet CSV
# carries BOTH annotation_class and prediction_class; the human-edited
# annotation column has to win, or correcting a sheet would import the very
# predictions the user was correcting.
CLASS_COLUMNS: tuple[str, ...] = (
    "class_label",
    "annotation_class",
    "predicted_class",
    "label",
    "class",
    # Last on purpose. The contact sheet writes `prediction_class` (no "ed")
    # alongside `annotation_class`, so on an annotation or disagreement sheet the
    # human column still wins by ordering. This entry only decides sheets that
    # carry no annotation column at all — and note that a *predictions* sheet
    # does carry one, just empty, which is why ordering alone cannot fix that
    # case and `class_column=` exists.
    "prediction_class",
)

CONFIDENCE_COLUMNS: tuple[str, ...] = ("confidence", "probability")

# The classifier writes this for rows below its confidence threshold. It is a
# placeholder, not a class, and must never enter a training set.
UNCERTAIN_LABEL = "uncertain"


def detect_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Return the first candidate present in ``columns``, else None.

    Matching is case-insensitive so a spreadsheet round-trip that retitles
    ``Class_Label`` still lands.
    """
    lowered = {str(c).lower(): str(c) for c in columns}
    for candidate in candidates:
        # The candidate is lowered too: CLASS_COLUMNS happens to be lowercase,
        # but class_column= is user input and "Prediction_Class" would otherwise
        # miss a column that is plainly there.
        match = lowered.get(str(candidate).strip().lower())
        if match is not None:
            return match
    return None


def candidate_class_columns(df: pd.DataFrame) -> dict[str, int]:
    """``{column: n_non_blank}`` for every class-column candidate the frame has.

    Column *presence* is what :func:`detect_column` decides on, but presence and
    usefulness differ: a predictions contact sheet has an ``annotation_class``
    column in which every cell is empty. Counting the values is what lets the
    caller say which column actually carries the labels.
    """
    counts: dict[str, int] = {}
    for candidate in CLASS_COLUMNS:
        column = detect_column(df.columns, (candidate,))
        if column is None or column in counts:
            continue
        values = df[column].astype("string").str.strip()
        counts[column] = int((values.notna() & (values != "")).sum())
    return counts


def suggest_class_column(path: str | Path) -> tuple[str, int] | None:
    """``(column, n_values)`` most likely to hold this file's labels, or None.

    For offering a retry after an import was refused: the message names a column,
    and a GUI needs the same answer to put in front of the user. Deliberately the
    simple "most values" rule, which is safe *only* as a suggestion a human
    confirms — as automatic detection it would let a model's predictions
    overwrite a human's labels on a mostly-annotated sheet.
    """
    try:
        counts = candidate_class_columns(pd.read_csv(path))
    except (OSError, ValueError) as exc:
        logger.debug(f"Could not inspect class columns in {path}: {exc}")
        return None
    populated = {col: n for col, n in counts.items() if n}
    if not populated:
        return None
    best = max(populated, key=lambda col: populated[col])
    return best, populated[best]


def normalize_annotation_frame(
    df: pd.DataFrame,
    min_confidence: float | None = None,
    class_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return ``(frame_with_class_label, report)``.

    The returned frame carries a canonical ``class_label`` column and only the
    rows fit to import. ``report`` records which columns were used and how many
    rows each filter removed, so the caller can surface that rather than
    silently importing a fraction of the file.

    ``class_column`` overrides detection entirely — the escape hatch for a file
    whose intended column cannot be inferred, most importantly a predictions
    contact sheet (see below).

    Raises ValueError when no class column can be found — that is a wrong file,
    not an empty one, and guessing would import nothing while looking fine — and
    when the chosen column is blank on every row while another candidate has
    data, which is the same mistake one step later.
    """
    report: dict[str, Any] = {
        "n_rows": int(len(df)),
        "class_column": None,
        "confidence_column": None,
        "candidate_columns": candidate_class_columns(df),
        "n_dropped_blank": 0,
        "n_dropped_uncertain": 0,
        "n_dropped_low_confidence": 0,
        "n_imported": 0,
    }

    if class_column is not None:
        resolved = detect_column(df.columns, (class_column,))
        if resolved is None:
            raise ValueError(f"Class column {class_column!r} is not in the CSV. The file has {list(df.columns)}.")
        class_col = resolved
    else:
        class_col = detect_column(df.columns, CLASS_COLUMNS)
    if class_col is None:
        raise ValueError(
            f"No class column found in CSV. Looked for {list(CLASS_COLUMNS)}; "
            f"the file has {list(df.columns)}. Is this an annotations or predictions CSV?"
        )
    report["class_column"] = class_col

    out = df.copy()
    labels = out[class_col].astype("string").str.strip()

    blank = labels.isna() | (labels == "")
    report["n_dropped_blank"] = int(blank.sum())

    uncertain = labels.str.lower() == UNCERTAIN_LABEL
    report["n_dropped_uncertain"] = int((uncertain & ~blank).sum())

    keep = ~blank & ~uncertain

    conf_col = detect_column(df.columns, CONFIDENCE_COLUMNS)
    if conf_col is not None:
        report["confidence_column"] = conf_col
        if min_confidence is not None:
            confidence = pd.to_numeric(out[conf_col], errors="coerce")
            # A row with no parsable confidence is kept: an annotation CSV
            # hand-edited in a spreadsheet often has the column blank, and
            # dropping those would quietly discard the user's own corrections.
            too_low = confidence.notna() & (confidence < min_confidence)
            report["n_dropped_low_confidence"] = int((too_low & keep).sum())
            keep &= ~too_low

    out = out.loc[keep].copy()
    out["class_label"] = labels.loc[keep]
    # Expose the detected confidence under its canonical name so downstream
    # readers find a 'probability' column too, not just 'confidence'.
    if conf_col is not None and conf_col != "confidence":
        out["confidence"] = pd.to_numeric(out[conf_col], errors="coerce")
    report["n_imported"] = int(len(out))

    _raise_if_a_better_column_was_available(report)
    return out, report


def _raise_if_a_better_column_was_available(report: dict[str, Any]) -> None:
    """Refuse a zero-row import when a different candidate column has the labels.

    The case this exists for: ``export_predictions`` writes a contact sheet of
    the *least-confident, not-yet-annotated* objects, so its ``annotation_class``
    column is present but empty on every row while ``prediction_class`` holds all
    412 labels. Detection picks ``annotation_class`` — presence, not content — and
    the import silently yields nothing, which reaches the user as a button that
    does not appear to do anything.

    Ordering cannot fix that (the column *is* there), and a content heuristic must
    not: "whichever column has the most values" would let a model's predictions
    overwrite a human's labels on a mostly-annotated sheet, which is exactly what
    CLASS_COLUMNS' ordering exists to prevent. So we stop and name the column to
    use instead, in keeping with this module's premise that silently importing 12
    of 400 rows is worse than failing.
    """
    if report["n_imported"] or not report["n_rows"]:
        return
    chosen = report["class_column"]
    others = {col: n for col, n in report["candidate_columns"].items() if col != chosen and n}
    if not others:
        # Genuinely nothing to import — every candidate is blank, or every row was
        # dropped as 'uncertain'/low-confidence. The report already says which.
        return
    best = max(others, key=lambda col: others[col])
    raise ValueError(
        f"Imported 0 of {report['n_rows']} rows: the class column {chosen!r} is blank on "
        f"every row, but {best!r} has {others[best]} values. This looks like a predictions "
        f"contact sheet. Re-read it with class_column={best!r}, or fill in {chosen!r}."
    )


def _coerce_int(value: Any) -> int | None:
    """Best-effort int, tolerating the floats a spreadsheet round-trip leaves."""
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _coerce_str(value: Any) -> str:
    """Best-effort string, treating every pandas null as empty.

    Two traps this avoids. ``pd.NA or ""`` raises TypeError (the truth value of
    NA is ambiguous), so the obvious idiom crashes on a nullable column. And
    ``str(float("nan") or "")`` returns the string ``"nan"`` — a missing
    scene_id would become the literal scene "nan" and never match anything.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        # Array-likes raise here; they are not scalars we can blank out.
        pass
    return str(value).strip()


def load_annotation_rows(
    path: str | Path,
    min_confidence: float | None = None,
    class_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read any supported CSV and return ``(normalized_rows, report)``.

    Deliberately returns a frame rather than a manager: the annotation tool's
    manager is :class:`bfs2.classification.annotations.AnnotationManager`,
    which is a different class from ``CellAnnotationManager`` and exposes a
    different API. Handing back plain rows lets :func:`apply_rows_to_manager`
    target whichever one the caller holds.
    """
    path = Path(path)
    df = pd.read_csv(path)
    normalized, report = normalize_annotation_frame(df, min_confidence=min_confidence, class_column=class_column)
    report["path"] = str(path)
    logger.info(
        f"Read {report['n_imported']}/{report['n_rows']} rows from {path.name} "
        f"(class column {report['class_column']!r})"
    )
    return normalized, report


def _coerce_bool(value: Any) -> bool:
    """True/False from a spreadsheet round-trip's strings, blanks and floats.

    A CSV has no booleans: pandas hands back "True", "TRUE", 1.0 or NaN
    depending on how the file was written and read, and treating any non-empty
    string as True would make "False" mean True.
    """
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "t"}
    return bool(value)


def apply_rows_to_manager(
    manager: Any,
    rows: pd.DataFrame,
    add_missing_classes: bool = True,
    remove_excluded: bool = False,
) -> dict[str, Any]:
    """Add or update each row on ``manager``.

    ``AnnotationManager.add_annotation`` is add-or-update, so this is the merge:
    a row for an existing (scene, object, timepoint) replaces that label, which
    is the point when the CSV carries corrections.

    It also *validates the label against the manager's template* and raises for
    anything unknown. A classifier trained with different class names, or a
    template that simply predates them, would therefore import zero rows. With
    ``add_missing_classes`` the labels a CSV introduces are registered on the
    template first — and returned under ``new_classes`` so the caller can show
    them, because that list is also where a spreadsheet typo shows up.

    Rows missing an object id, timepoint or label are skipped and counted
    rather than raising — one malformed line must not cost the rest of the file.

    An ``exclude_from_training`` column marks rows a reviewer rejected -- a
    mask flagged as bad, a nucleus below the CNR floor. Those are **never
    applied as labels**, whatever else the row says: the class was read off a
    mask the reviewer did not trust. With ``remove_excluded`` they are also
    removed from the manager, which is what makes a corrections CSV able to
    prune a training set rather than only add to it. It is off by default, so
    an unrelated CSV cannot delete annotations by carrying that column.

    Returns ``{applied, skipped, removed, new_classes, rejected_labels}``.
    """
    applied = 0
    skipped = 0
    removed = 0
    new_classes: list[str] = []
    rejected: set[str] = set()

    # add_annotation auto-saves the ENTIRE set whenever save_path is set, so a
    # 400-row import would rewrite the JSON 400 times. Suspend that for the
    # bulk apply and write once at the end.
    autosave_path = getattr(manager, "save_path", None)
    if autosave_path is not None:
        try:
            manager.save_path = None
        except AttributeError:
            autosave_path = None

    try:
        if add_missing_classes and "class_label" in rows.columns:
            try:
                known = set(manager.class_names)
                incoming = {str(v).strip() for v in rows["class_label"].dropna().unique() if str(v).strip()}
                for name in sorted(incoming - known):
                    manager.template.add_class(name)
                    new_classes.append(name)
            except (AttributeError, TypeError, ValueError) as exc:
                # No template to extend: fall through and let add_annotation
                # reject what it will, which is still reported below.
                logger.debug(f"Could not register new classes: {exc}")

        for record in rows.to_dict(orient="records"):
            object_id = _coerce_int(record.get("object_id"))
            if object_id is None:
                object_id = _coerce_int(record.get("track_id"))
            timepoint = _coerce_int(record.get("timepoint"))
            label = _coerce_str(record.get("class_label"))
            if object_id is None or timepoint is None or not label:
                skipped += 1
                continue
            if _coerce_bool(record.get("exclude_from_training")):
                # Never applied as a label: the class was read off a mask the
                # reviewer rejected. Removed as well when asked, which is how a
                # corrections CSV prunes a set instead of only adding to it.
                if remove_excluded:
                    scene = _coerce_str(record.get("scene_id"))
                    dataset = _coerce_str(record.get("dataset_id"))
                    if manager.remove_annotation(
                        object_id=object_id,
                        timepoint=timepoint,
                        scene_id=scene or None,
                        dataset_id=dataset or None,
                    ):
                        removed += 1
                else:
                    skipped += 1
                continue
            confidence = record.get("confidence")
            try:
                confidence = None if confidence is None or pd.isna(confidence) else float(confidence)
            except (TypeError, ValueError):
                confidence = None
            try:
                manager.add_annotation(
                    object_id=object_id,
                    timepoint=timepoint,
                    label=label,
                    scene_id=_coerce_str(record.get("scene_id")),
                    # Carried through so a CSV exported from a pooled set
                    # keeps its plates apart on re-import; blank for the
                    # single-project CSVs that are the common case.
                    dataset_id=_coerce_str(record.get("dataset_id")),
                    track_id=_coerce_int(record.get("track_id")),
                    confidence=confidence,
                    annotator="csv-import",
                )
                applied += 1
            except ValueError as exc:
                # Most often an unknown label the template refused.
                rejected.add(label)
                logger.debug(f"Rejected row for object {object_id} t{timepoint}: {exc}")
                skipped += 1
            except (AttributeError, KeyError, TypeError) as exc:
                logger.debug(f"Could not apply row {record}: {exc}")
                skipped += 1

    finally:
        # Restore in a finally: if anything unexpected escapes the loop, a
        # suspended save_path would silently disable autosave for the rest of
        # the session.
        if autosave_path is not None:
            try:
                manager.save_path = autosave_path
            except AttributeError:
                pass

    if autosave_path is not None and applied:
        try:
            manager.save(autosave_path)
        except (OSError, TypeError, ValueError) as exc:
            # The in-memory set is still correct; the user can hit Save.
            logger.warning(f"Applied {applied} rows but could not write {autosave_path}: {exc}")

    return {
        "applied": applied,
        "skipped": skipped,
        "removed": removed,
        "new_classes": new_classes,
        "rejected_labels": sorted(rejected),
    }


def describe_import(report: dict[str, Any]) -> str:
    """One-line human summary of a load, for the UI and the log."""
    parts = [f"{report['n_imported']}/{report['n_rows']} rows imported from '{report['class_column']}'"]
    if report["n_dropped_blank"]:
        parts.append(f"{report['n_dropped_blank']} blank")
    if report["n_dropped_uncertain"]:
        parts.append(f"{report['n_dropped_uncertain']} uncertain")
    if report["n_dropped_low_confidence"]:
        parts.append(f"{report['n_dropped_low_confidence']} below confidence")
    # Which other columns held labels, so a zero or partial import is explainable
    # from the summary line alone rather than by opening the file.
    others = {
        col: n for col, n in (report.get("candidate_columns") or {}).items() if col != report["class_column"] and n
    }
    if others:
        parts.append("also available: " + ", ".join(f"{col} ({n})" for col, n in sorted(others.items())))
    return "; ".join(parts)
