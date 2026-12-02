"""
Napari annotation widget for interactive cell labeling.

Provides a MagicGUI-based widget for annotating objects with customizable
class labels from annotation templates. Integrates with the classification
module for training supervised classifiers.

Features:
- Customizable annotation classes via templates
- Keyboard shortcuts for rapid annotation
- Click-to-annotate on labels layer
- Annotation persistence and export
- Integration with classification training
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from magicgui import magicgui
from magicgui.widgets import CheckBox, Container, Label, PushButton, Table

from bfs2.visualization.napari_keys import single_shot

if TYPE_CHECKING:
    import napari

logger = logging.getLogger(__name__)

# Bumped whenever the row-click/selection behaviour changes. Printed when the
# annotation interface is created, because these fixes get tested by copying
# this file into an installed .venv and there was no way to tell from a log
# whether the running copy contained the fix being discussed.
ANNOTATION_WIDGET_BUILD = "sheet-review-launch-2026-08-19"


# Shared styling for the annotation-summary and predictions tables.
#
# napari ships with a dark theme whose default QTableView selection color is
# a muted blue that blends into the surrounding UI — when the mask-click sync
# handler highlights the matching row, the user could barely tell which row
# got selected. We paint the ENTIRE selected row in a bright saturated orange
# with bold dark text so it's unmistakable against both the dark theme and
# any lighter variant. Inactive selection (table lost focus) keeps a slightly
# desaturated variant so the highlight survives focus shifts to the viewer
# canvas, which is the common case after a mask click.
_SELECTED_ROW_STYLESHEET = """
QTableView, QTableWidget, QAbstractItemView {
    selection-background-color: #FF9000;
    selection-color: #000000;
    alternate-background-color: transparent;
}
QTableView::item:selected, QTableWidget::item:selected,
QAbstractItemView::item:selected {
    background-color: #FF9000;
    color: #000000;
    font-weight: bold;
}
QTableView::item:selected:!active, QTableWidget::item:selected:!active,
QAbstractItemView::item:selected:!active {
    background-color: #FFB74D;
    color: #000000;
    font-weight: bold;
}
"""

_SELECTION_BG_HEX = "#FF9000"
_SELECTION_BG_INACTIVE_HEX = "#FFB74D"
_SELECTION_FG_HEX = "#000000"


def _make_highlight_delegate():
    """Build a QStyledItemDelegate that paints selected rows in hot orange.

    A custom paint delegate is the most reliable way to guarantee the
    selection is visible. Stylesheets and palettes can be overridden by
    napari's dark theme or by widget-specific theming on a dock pane (this
    is why the predictions table was staying blue while the annotation
    summary went orange — same stylesheet, different parent theme). The
    delegate bypasses the stylesheet cascade entirely by drawing the fill
    itself.

    Returns a new delegate instance each call so a single delegate object
    isn't shared between two tables (Qt doesn't like that).
    """
    from qtpy.QtGui import QBrush, QColor, QFont, QPalette
    from qtpy.QtWidgets import QStyle, QStyledItemDelegate

    selection_active_bg = QColor(_SELECTION_BG_HEX)
    selection_inactive_bg = QColor(_SELECTION_BG_INACTIVE_HEX)
    selection_fg = QColor(_SELECTION_FG_HEX)

    class _HighlightRowDelegate(QStyledItemDelegate):
        def initStyleOption(self, option, index):  # type: ignore[override]
            super().initStyleOption(option, index)
            if option.state & QStyle.State_Selected:
                # Decide between focused/active (bright orange) and
                # unfocused/inactive (lighter orange) so the highlight
                # stays visible after focus jumps to the viewer canvas.
                active = bool(option.state & QStyle.State_Active)
                bg = selection_active_bg if active else selection_inactive_bg
                option.backgroundBrush = QBrush(bg)
                # Read-modify-write: `option.palette` may hand back a copy,
                # and the roles must be the scoped `QPalette.ColorRole.*`
                # names — PySide6 only forgives the unscoped aliases on the
                # class, not on a QPalette instance.
                palette = option.palette
                palette.setColor(QPalette.ColorRole.Highlight, bg)
                palette.setColor(QPalette.ColorRole.HighlightedText, selection_fg)
                option.palette = palette
                # Bold the text so the contrast is unmistakable.
                bold = QFont(option.font)
                bold.setBold(True)
                option.font = bold

        def paint(self, painter, option, index):  # type: ignore[override]
            # Override paint to force-fill the selected row's background
            # BEFORE Qt applies the stylesheet (which would otherwise
            # override our colors on themed docks).
            if option.state & QStyle.State_Selected:
                active = bool(option.state & QStyle.State_Active)
                bg = selection_active_bg if active else selection_inactive_bg
                painter.save()
                painter.fillRect(option.rect, bg)
                painter.restore()
                # Let the base class draw text/icons on top, but tell it
                # the state is NOT selected so Qt doesn't re-fill with the
                # stylesheet's selection color.
                option.state &= ~QStyle.State_Selected
                palette = option.palette
                palette.setColor(QPalette.ColorRole.Text, selection_fg)
                option.palette = palette
            super().paint(painter, option, index)

    return _HighlightRowDelegate()


def _apply_selected_row_highlight(native_table) -> None:
    """Apply the high-contrast selected-row styling to a QTableView/Widget.

    Layered defense — stylesheet + palette + custom paint delegate.
    Stylesheet/palette alone were getting overridden by napari's dock
    theme on the predictions pane while working fine on the annotation
    summary pane. The delegate is what guarantees we actually see the
    orange fill: it paints the selected row directly before Qt's theme
    gets a chance to repaint it. Best-effort; swallows exceptions so
    styling never blocks widget creation on odd Qt backends.
    """
    try:
        existing = native_table.styleSheet() or ""
        native_table.setStyleSheet(existing + _SELECTED_ROW_STYLESHEET)
    except Exception as exc:
        logger.debug(f"Could not apply selected-row stylesheet: {exc}")
    try:
        from qtpy.QtGui import QColor, QPalette

        active_bg = QColor(_SELECTION_BG_HEX)
        inactive_bg = QColor(_SELECTION_BG_INACTIVE_HEX)
        fg = QColor(_SELECTION_FG_HEX)

        def _set_highlight(palette):
            palette.setColor(QPalette.Active, QPalette.Highlight, active_bg)
            palette.setColor(QPalette.Active, QPalette.HighlightedText, fg)
            palette.setColor(QPalette.Inactive, QPalette.Highlight, inactive_bg)
            palette.setColor(QPalette.Inactive, QPalette.HighlightedText, fg)
            return palette

        native_table.setPalette(_set_highlight(native_table.palette()))
        try:
            viewport = native_table.viewport()
            if viewport is not None:
                viewport.setPalette(_set_highlight(viewport.palette()))
                viewport.setAutoFillBackground(True)
        except Exception as vp_err:
            logger.debug(f"Could not apply viewport palette: {vp_err}")

        try:
            style = native_table.style()
            if style is not None:
                style.unpolish(native_table)
                style.polish(native_table)
            native_table.update()
        except Exception as polish_err:
            logger.debug(f"Could not polish table style: {polish_err}")
    except Exception as exc:
        logger.debug(f"Could not apply selected-row palette: {exc}")

    # Install the custom delegate AFTER palette/stylesheet so it has the
    # final say on what actually gets painted for selected rows.
    try:
        delegate = _make_highlight_delegate()
        # Keep a reference on the widget so Python doesn't GC the delegate
        # out from under Qt's C++ side (Qt stores a raw pointer).
        native_table._bfs2_highlight_delegate = delegate
        native_table.setItemDelegate(delegate)
    except Exception as exc:
        logger.debug(f"Could not install selected-row delegate: {exc}")


# Cap on the largest label value for which per-label Z centres are
# pre-computed; see z_centers_for_all_labels.
MAX_Z_CENTER_LABELS = 1_000_000

# Fill for objects NOT in the current row selection, as RGBA floats.
#
# The primary (cell) layer keeps the original faint grey — big masks stay
# readable at alpha 0.3 and it puts all the emphasis on the selected class
# colour. Secondary layers (C1 / nuclei) need a more opaque grey: nuclei are
# small, so once every unselected label fell through to alpha 0.3 the whole
# layer read as having disappeared. C0 and C1 are harmonized to share object
# ids, so the selected object still gets its class colour on both. Cell masks
# can carry extra fragments that overlap no nucleus; those are numbered above
# the harmonized range and exist only in C0, so selecting one legitimately
# highlights nothing on C1 — hence this fill has to stay legible on its own.
_UNSELECTED_RGBA = (0.5, 0.5, 0.5, 0.3)
_UNSELECTED_RGBA_SECONDARY = (0.6, 0.6, 0.6, 0.75)


def header_label(model, column: int) -> str:
    """Header text for ``column``, or "" when it cannot be read.

    ``model.headerData(col, 1, 0)`` worked under PyQt5, which coerced ints to
    enums. PySide6 does not: it raises

        TypeError: headerData called with wrong argument types (int, int, int)

    Every prediction row click raised here before doing anything, so the View
    Predictions panel highlighted nothing and navigated nowhere — and the
    canvas->row sync raised on every mask click too. Same PySide6 scoped-enum
    trap as the QPalette crash: PyQt5 was permissive, PySide6 is not.

    Role stays an int (PySide6 accepts that); only the ORIENTATION must be the
    real enum.
    """
    from qtpy.QtCore import Qt

    try:
        value = model.headerData(int(column), Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole)
    except Exception as exc:  # noqa: BLE001 - a header we cannot read is not fatal
        logger.debug(f"Could not read header for column {column}: {exc}")
        return ""
    return "" if value is None else str(value)


def labels_z_axis(ndim: int) -> int | None:
    """Viewer axis holding Z for a labels layer of ``ndim`` dims, else None.

    Only ``(T, Z, Y, X)`` has an unambiguous Z, and that is what this app
    loads. A 3D layer cannot be resolved from shape alone — ``(T, Y, X)`` and
    ``(Z, Y, X)`` are indistinguishable — and guessing was actively wrong: the
    Z navigation treated the whole 3D array as one volume, so the "Z centre"
    it computed was really a timepoint index, and writing it to axis 1 moved
    the canvas along Y to an unrelated spatial position.

    Returning None makes the callers skip Z navigation, which is the correct
    outcome for a layer with no Z to navigate.
    """
    return 1 if ndim == 4 else None


def z_centers_for_all_labels(volume) -> dict[int, float]:
    """Z centre of every label in one pass, as ``{label: z}``.

    Scanning the volume per click costs ~200 ms on a (305, 1271, 1263) stack —
    measured, not estimated — and that is paid again for every row clicked at
    the same timepoint. ``find_objects`` returns each label's bounding box from
    a single pass, so the per-click cost afterwards is a dict lookup.

    The bounding-box midpoint is used rather than the intensity-weighted
    centroid: for navigation the difference is at most a slice or two, and it
    avoids a second full pass. Returns an empty dict when the labels cannot be
    scanned, which the caller treats as "fall back to the per-object scan".
    """
    import numpy as np

    volume = np.asarray(volume)
    if volume.ndim != 3 or not np.issubdtype(volume.dtype, np.integer):
        return {}
    try:
        from scipy.ndimage import find_objects
    except ImportError:
        return {}
    max_label = int(volume.max(initial=0))
    if max_label <= 0 or max_label > MAX_Z_CENTER_LABELS:
        # find_objects allocates one slot per label value up to the maximum,
        # so a sparse mask with huge ids would allocate proportionally.
        return {}
    centers: dict[int, float] = {}
    for label, slices in enumerate(find_objects(volume), start=1):
        if slices is None:
            continue
        z_slice = slices[0]
        centers[label] = (z_slice.start + z_slice.stop - 1) / 2.0
    return centers


def z_center_of_label(volume, label_id) -> float | None:
    """Return the Z centre of mass of ``label_id`` in a (Z, Y, X) volume.

    Equivalent to the Z component of ``scipy.ndimage.center_of_mass`` on the
    label's mask, but in a single reduction. The row-click handler used to run
    three separate full-volume passes (``==``, ``.any()``, ``center_of_mass``)
    on every click, which is expensive on a full Z-stack.

    Returns None when the label isn't present, so the caller leaves the
    current Z alone rather than jumping to slice 0.

    Plain numpy on purpose, not ``get_array_module_from_array``: this is CPU
    display code and the input is always a host array (the caller computes it
    off a Dask-backed napari layer), matching the rest of
    ``bfs2/visualization``. Reaching for the xp abstraction here would pull
    CuPy into the napari process for no benefit.
    """
    import numpy as np

    counts = (volume == label_id).sum(axis=(1, 2))
    total = counts.sum()
    if not total:
        return None
    return float((np.arange(counts.size) * counts).sum() / total)


# Fill for the mask the user just clicked when it has no annotation yet.
# Opaque mid-grey: it has to read as deliberate against the random label
# palette, which is saturated, so a translucent grey would just look like a
# dimmed cell.
_CLICKED_MASK_RGBA = (0.55, 0.55, 0.55, 1.0)


def build_click_feedback_colors(base_colormap, label_ids, clicked_id, clicked_rgba=_CLICKED_MASK_RGBA):
    """Colors that mark one mask grey and leave every other mask alone.

    Clicking an *unannotated* mask gave no visual feedback at all — the only
    sign anything happened was the object_id field changing in the widget, so
    there was no way to confirm the right cell had been picked. Annotated
    masks already answer this with their class color, which is why this only
    applies to unannotated ones.

    Every other label keeps the exact color it is showing now, read back out
    of ``base_colormap``. That is the whole point: a colormap listing only the
    clicked label would drop everything else to a single default and destroy
    the surrounding context.

    Returns a ``color_dict`` for ``DirectLabelColormap``, or None if the
    labels present could not be enumerated — better no feedback than
    flattening the view.
    """
    if label_ids is None:
        return None
    # Iterate rather than truth-test: `not label_ids` raises "truth value of an
    # array is ambiguous" on the numpy arrays this is called with.
    ids = [int(i) for i in label_ids if int(i) != 0]
    if not ids:
        return None

    import numpy as _np

    try:
        mapped = base_colormap.map(_np.asarray(ids, dtype=_np.int64))
    except Exception as exc:  # noqa: BLE001 - feedback is best-effort
        print(f"[DEBUG] Could not read current label colors: {exc}")
        return None

    colors: dict = {int(i): tuple(float(c) for c in rgba) for i, rgba in zip(ids, mapped, strict=False)}
    colors[int(clicked_id)] = tuple(float(c) for c in clicked_rgba)
    # Anything outside the volume's label set is background.
    colors[None] = (0.0, 0.0, 0.0, 0.0)
    return colors


def describe_clear_scope(annotations_to_clear) -> str:
    """One line describing what a Clear Annotation is about to delete.

    Spells out the scene count because that is the surprising part: the clear
    is NOT filtered to the loaded scene, unlike the highlight path, so a
    select-all reaches every scene in the file.
    """
    n = len(annotations_to_clear)
    scenes = sorted({str(scene or "") for _, _, scene in annotations_to_clear})
    named = [s for s in scenes if s]
    plural = "annotation" if n == 1 else "annotations"
    if len(named) > 1:
        return f"{n} {plural} across {len(named)} scenes"
    if named:
        return f"{n} {plural} in {named[0]}"
    return f"{n} {plural}"


def confirm_bulk_clear(annotations_to_clear) -> bool:
    """Ask before deleting more than one annotation. True means go ahead.

    The corner select-all handle selects every row in the table — 889 of them
    in a real session — and Clear Annotation applies to the whole selection,
    across every scene, then autosaves. A misplaced click was one keystroke
    from wiping a training set with only an ``[INFO] Cleared N annotation(s)``
    line to show for it.

    Single-row clears are never interrupted; that is the normal workflow.

    If no Qt binding or no running application is available we cannot ask, so
    we proceed and say so loudly. That path is tests only — the button exists
    solely inside a running GUI — and failing closed there would make Clear
    silently do nothing, which is its own trap.
    """
    if len(annotations_to_clear) <= 1:
        return True

    scope = describe_clear_scope(annotations_to_clear)
    try:
        from qtpy.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is None:
            raise RuntimeError("no running QApplication")
    except Exception as exc:  # noqa: BLE001 - never block the GUI on a dialog
        print(f"[WARN] Could not confirm bulk clear ({exc}); deleting {scope}")
        return True

    answer = QMessageBox.question(
        None,
        "Clear annotations?",
        f"Delete {scope}?\n\nThis cannot be undone and is saved immediately.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    confirmed = answer == QMessageBox.StandardButton.Yes
    print(f"[INFO] Bulk clear of {scope}: {'confirmed' if confirmed else 'cancelled'}")
    return confirmed


def make_paint_guard(state, syncing):
    """Build the context manager that holds canvas handlers off during writes.

    napari's ``Labels._set_colormap`` re-emits ``events.selected_label``, so
    assigning ``layer.colormap`` — not only ``selected_label`` — is read back
    as a user click by every panel subscribed to that event. On a secondary
    layer nobody clicked (C1, whose ``selected_label`` sits at its default 1)
    the handlers then act on the wrong object, and each repaint re-emits:
    object 20 selects object 1 selects object 20, forever, until the GUI
    watchdog dumps the stacks. Every layer write must therefore be wrapped.

    ``syncing`` alone is not enough: the predictions panel's canvas handler
    does not read it, which is how an annotation repaint escaped into that
    panel and came straight back. Prefer the predictions panel's own guard
    (``state._painting_layers`` — it holds BOTH flags) and fall back to
    ``syncing`` only when no predictions panel exists.

    Re-entrant: a nested acquisition releases nothing the outer one holds.
    """

    @contextmanager
    def _painting_labels_layers():
        hold_both = getattr(state, "_painting_layers", None)
        if hold_both is not None:
            with hold_both():
                yield
            return
        held = not syncing[0]
        if held:
            syncing[0] = True
        try:
            yield
        finally:
            if held:
                syncing[0] = False

    return _painting_labels_layers


def _row_selection_is_protected(state) -> bool:
    """True while a cross-scene row click owns the table selection.

    Loading a scene adds every Labels layer, and each one fires
    ``selected_label`` with its default of 1. On a secondary (nuclei) layer
    that label is almost never annotated, so the canvas->table handler treated
    it as "user clicked an unannotated cell": it cleared the table selection
    AND ran its colormap recovery, which strips the class-color highlight and
    leaves the cell grey. Both reported symptoms, one event.

    ``_pending_row_selection`` is what must be checked, not just
    ``_protected_row``. The order in a real run is:

        C0 selected_label=168   -> row selected
        C1 selected_label=1     -> THIS clear, and the highlight reset
        _select_summary_row     -> arms _protected_row (too late)

    ``_pending_row_selection`` is armed back in the scene-switch request,
    before any layer is added, so it is the flag that is actually set when the
    damaging event arrives. Checking only ``_protected_row`` is why the row
    still came back deselected — and why it was intermittent, since it
    depended on which fired first.
    """
    return (
        getattr(state, "_pending_row_selection", None) is not None or getattr(state, "_protected_row", None) is not None
    )


def apply_selected_label(layers, object_id) -> int:
    """Point EVERY Labels layer at the same object. Returns how many took it.

    Setting it on the primary layer alone is invisible in 2D — with "show
    selected" off, all masks render and the highlight colour is what marks the
    object — but it is glaring in 3D. There each layer draws ONLY its own
    ``selected_label``, so a nuclei layer left at its default of 1 renders
    cell 1's nucleus beside the selected cell: a nucleus apparently outside
    its cell. "Show selected" is not optional in 3D either, since the full
    field occludes the object under review.

    This used to be primary-only on purpose: assigning it on a secondary layer
    re-emits ``events.selected_label`` and the canvas handlers read that back
    as a click on a layer nobody touched. Callers must hold the paint guard,
    which is what makes those writes safe now — that is the whole reason it
    exists (see make_paint_guard).

    An id absent from a layer is not an error: a cell with no nucleus in the
    nuclei mask simply renders nothing there, which is the truth.
    """
    applied = 0
    for layer in layers:
        try:
            layer.selected_label = int(object_id)
            applied += 1
        except Exception as exc:  # noqa: BLE001 - one bad layer must not stop the rest
            logger.debug(f"Could not set selected_label on {getattr(layer, 'name', layer)!r}: {exc}")
    return applied


def show_selected_only_in_3d(ndisplay: int) -> bool:
    """Whether the selection highlight should isolate the selected label.

    3D only. napari draws the Labels layers without sorting the selected label
    to the front, so any mask in front of it occludes it whatever the opacity
    — the object under review is buried in the field. Isolating it is the only
    way to see it.

    In 2D the opposite is true, and it was a reported bug: isolating hid every
    other mask, so after clicking one cell the user had to turn "show selected"
    off by hand before they could find the next one. There, every mask stays
    visible and colour marks the selection.
    """
    return int(ndisplay) == 3


def apply_show_selected(layers, enabled: bool) -> int:
    """Set napari's "show selected label" on EVERY Labels layer.

    Both layers, always: isolating the cell but not its nucleus (or the other
    way round) leaves the canvas showing one of the pair against the full field
    of the other, which is the occlusion this exists to avoid.
    """
    applied = 0
    for layer in layers:
        try:
            if not hasattr(layer, "show_selected_label"):
                continue
            layer.show_selected_label = bool(enabled)
            applied += 1
        except Exception as exc:  # noqa: BLE001 - one bad layer must not stop the rest
            logger.debug(f"Could not set show_selected_label on {getattr(layer, 'name', layer)!r}: {exc}")
    return applied


def ordered_labels_layers(layers, primary=None) -> list:
    """Return ``layers`` with ``primary`` first, otherwise in viewer order.

    Row-click highlighting applies to every Labels layer (a session commonly
    has cell segmentation *and* nuclei loaded as separate sources), but the
    primary layer must be handled first because its original colormap is
    tracked separately from the secondaries'.
    """
    if primary is not None and any(layer is primary for layer in layers):
        return [primary] + [layer for layer in layers if layer is not primary]
    return list(layers)


# Delays (ms) at which the post-scene-switch row re-selection is attempted.
# Spread wide because the table can be repopulated by several independent
# paths after a scene loads, and the last one wins.
_RESELECT_RETRY_MS: tuple[int, ...] = (0, 150, 400, 900)


def resolve_visible_annotations(state) -> list:
    """The annotation list the summary table was populated from.

    Table row indices are indices into *this* list, so a caller must never
    substitute a different one — resolving a row against the wrong list picks
    a different cell, and in the clear path deletes a different record.

    ``None`` means ``update_summary`` has not run yet, so the full list is the
    best available. ``[]`` is a real answer, not a missing one: a filter is
    hiding every row. Falling back there would index the full list against a
    table showing nothing, which is the bug this helper exists to prevent
    recurring — the same conflation had drifted into four separate call sites.
    """
    visible = getattr(state, "_summary_visible_annotations", None)
    if visible is not None:
        return visible
    manager = getattr(state, "annotation_manager", None)
    if manager is None:
        return []
    return manager.get_all_annotations()


def find_summary_row(
    visible_annotations,
    object_id: int,
    storage_timepoint: int,
    scene_id: str,
) -> int | None:
    """Index of the summary row for one object, or None if it isn't visible.

    ``visible_annotations`` is the list the table was populated from, so the
    index returned is a *source-model* row. None means the object has no row
    on screen — usually an active filter hiding it — which the caller should
    report rather than treat as an error.
    """
    for row_idx, ann in enumerate(visible_annotations or []):
        if annotation_matches_mask_click(
            ann,
            selected_id=int(object_id),
            storage_t=int(storage_timepoint),
            current_scene=str(scene_id or ""),
        ):
            return row_idx
    return None


def annotation_matches_mask_click(
    ann: dict,
    selected_id: int,
    storage_t: int,
    current_scene: str,
) -> bool:
    """Return True iff an annotation's (scene_id, timepoint, object_id) exactly matches a mask click.

    This is the canonical predicate used by the annotation-summary
    canvas-click sync handler. Extracted so tests can exercise the real
    behaviour instead of a cloned implementation (CodeRabbit feedback on
    PR #161: duplicated predicates let the tests stay green while the
    production handler drifts). Strict equality on each key — no
    "empty falls through" wildcard — so an annotation saved with
    scene_id="" never matches a clicked mask in a loaded scene.
    """
    try:
        obj_id = int(ann.get("object_id", ann.get("track_id", 0)))
        t = int(ann.get("timepoint", 0))
    except (TypeError, ValueError):
        return False
    # Only None collapses to "". Falsey-but-not-None values (0, False)
    # preserve their string form so an integer scene_id of 0 doesn't
    # collide with the empty / legacy bucket.
    ann_scene_raw = ann.get("scene_id")
    ann_scene = "" if ann_scene_raw is None else str(ann_scene_raw)
    cur_scene = "" if current_scene is None else str(current_scene)
    if obj_id != int(selected_id) or t != storage_t:
        return False
    return ann_scene == cur_scene


def configure_predictions_table(native_table, on_header_clicked=None) -> None:
    """Set up the predictions table's selection, styling and header sorting.

    The order matters. Callers wrap this in a best-effort ``try/except``, so
    anything that raises before the selection calls leaves the table at Qt's
    defaults — single-cell selection, no visible highlight — and every symptom
    then looks like a broken selection handler rather than a skipped setup
    line. Installing a ``QSortFilterProxyModel`` here used to do exactly that:
    magicgui's ``Table`` is a ``QTableWidget``, whose ``setModel()`` is a
    private method that raises, and it took row selection, the selected-row
    highlight and the corner-button select-all down with it.
    """
    from qtpy.QtWidgets import QAbstractItemView, QSizePolicy

    native_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    native_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    # Same high-contrast selected-row styling as the annotation summary, so
    # mask-click sync lands on an obvious highlighted row here too.
    _apply_selected_row_highlight(native_table)
    # Top-left corner button selects every row (matches the summary table).
    native_table.setCornerButtonEnabled(True)
    # Qt's own sort stays off; header clicks re-sort the dataframe instead.
    native_table.setSortingEnabled(False)

    # Generous minimum height so many predictions are visible without requiring
    # manual resize. Safe because _apply_dock_features removes
    # FramelessWindowHint on floating docks, letting the OS handle drag/resize.
    native_table.setMinimumHeight(400)
    native_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    header = native_table.horizontalHeader()
    if header is not None:
        header.setStretchLastSection(True)
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        if on_header_clicked is not None:
            header.sectionClicked.connect(on_header_clicked)


def prediction_rows_for_objects(model, object_ids, storage_timepoint, scene_id) -> list[int]:
    """Row indices in the predictions table for the given object ids.

    Matched by (scene, object id, timepoint) read out of the model, never by
    position: the table is re-sorted on header clicks, so a row index is not
    an object id and the two drift apart the moment anything is sorted. The
    scene match is strict when the table carries a Scene ID column — the same
    (object_id, timepoint) exists in most scenes, and picking the wrong one
    highlights an unrelated cell.

    Returns rows in table order; ``[]`` when nothing matches.
    """
    if model is None or not object_ids or storage_timepoint is None:
        return []
    try:
        wanted = {int(o) for o in object_ids}
        want_t = int(storage_timepoint)
    except (TypeError, ValueError):
        return []
    if not wanted:
        return []
    columns = {header_label(model, c): c for c in range(model.columnCount())}
    obj_col = columns.get("Object ID")
    tp_col = columns.get("Timepoint")
    scene_col = columns.get("Scene ID")
    if obj_col is None or tp_col is None:
        return []

    rows: list[int] = []
    for row in range(model.rowCount()):
        try:
            row_obj = int(model.data(model.index(row, obj_col)))
            row_t = int(model.data(model.index(row, tp_col)))
        except (TypeError, ValueError):
            continue
        if row_obj not in wanted or row_t != want_t:
            continue
        if scene_col is not None:
            row_scene = str(model.data(model.index(row, scene_col)) or "")
            if row_scene != str(scene_id or ""):
                continue
        rows.append(row)
    return rows


# Predictions table header -> predictions dataframe column. Sorting happens on
# the dataframe (where Object ID / Timepoint / Confidence are already numeric)
# rather than on the table's DisplayRole strings, which would put "10" before
# "2". magicgui's Table is a QTableWidget, so a QSortFilterProxyModel is not an
# option: QTableWidget.setModel() is private and raises.
_PRED_COLUMN_TO_FRAME = {
    "Scene ID": "scene_id",
    "Object ID": "object_id",
    "Timepoint": "timepoint",
    "Predicted Class": "predicted_class",
    "Confidence": "confidence",
}


def create_annotation_summary_widget(state: AnnotationState, template: Any):
    """
    Create a summary widget showing annotations table and class totals.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with manager
    template : AnnotationTemplate
        Template with class definitions

    Returns
    -------
    container : Container
        Widget containing summary table and totals
    update_func : callable
        Function to call to refresh the display
    """
    # Create labels for totals
    totals_label = Label(value="Class Totals: (none)")
    count_label = Label(value="Total annotations: 0")

    # Filter state — mutated by the checkbox handlers below. Stored on state
    # so callers (e.g. scene/timepoint change handlers) can refresh the table
    # without rebuilding the widget.
    filter_state = {
        "current_scene_only": False,
        "current_timepoint_only": False,
        "selected_scene_only": "",  # scene_id string, "" means disabled
    }
    state._summary_filter_state = filter_state

    # Filter widgets
    current_scene_filter = CheckBox(value=False, text="Filter: current scene only")
    current_timepoint_filter = CheckBox(value=False, text="Filter: current timepoint only")
    reset_filters_btn = PushButton(text="Reset filters")
    filter_status_label = Label(value="")

    # Create table widget for annotations
    # Table columns: Scene ID, Object ID, Track ID, Timepoint, Training Class
    annotations_table = Table(
        value={"Scene ID": [], "Object ID": [], "Track ID": [], "Timepoint": [], "Training Class": []}
    )

    # Column index -> annotation field, and which columns sort numerically.
    # Order must match the table value dict below.
    _COL_FIELDS = {0: "scene_id", 1: "object_id", 2: "track_id", 3: "timepoint", 4: "label"}
    _NUMERIC_COLS = {1, 2, 3}
    # Header-click sort state. column=None means the default (scene, obj, tp)
    # grouping. We sort the underlying data and repopulate instead of relying
    # on a Qt proxy/model swap — magicgui's table backend does not reliably
    # accept one, which is why header clicks were falling back to lexicographic
    # order ("10" before "2").
    _sort_state = {"column": None, "ascending": True}

    def _table_has_selection() -> bool:
        """True if the table currently has at least one selected row."""
        try:
            selection_model = annotations_table.native.selectionModel()
            return selection_model is not None and bool(selection_model.selectedRows())
        except (AttributeError, RuntimeError):
            return False

    # Configure table to expand and show more rows
    try:
        native = annotations_table.native
        from qtpy.QtWidgets import QAbstractItemView, QSizePolicy

        # Give the table a generous minimum height (~15 rows) so the default
        # container sizeHint shows many annotations without forcing the user
        # to manually resize the dock. _apply_dock_features removes
        # FramelessWindowHint on floating, so the OS handles drag/resize and
        # a minimum height no longer locks floating panels. The Expanding
        # size policy + stretch factor below ensure the table still grows
        # beyond this minimum when the dock is made taller.
        native.setMinimumHeight(400)
        # Enable stretching to fill available space
        native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Let Qt's own sort stay off; we handle header clicks ourselves so the
        # numeric columns sort numerically regardless of table backend.
        native.setSortingEnabled(False)

        # Stretch last column to fill width
        header = native.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
            header.setSectionsClickable(True)
            header.setSortIndicatorShown(True)

            def _on_header_clicked(col_index):
                if _sort_state["column"] == col_index:
                    _sort_state["ascending"] = not _sort_state["ascending"]
                else:
                    _sort_state["column"] = col_index
                    _sort_state["ascending"] = True
                update_summary()

            header.sectionClicked.connect(_on_header_clicked)
        # Enable extended selection mode (Ctrl+click, Shift+click for multi-select)
        native.setSelectionMode(QAbstractItemView.ExtendedSelection)
        native.setSelectionBehavior(QAbstractItemView.SelectRows)
        # High-contrast selected-row styling so the mask-click sync target
        # row is obvious against napari's dark theme.
        _apply_selected_row_highlight(native)
    except Exception as e:
        logger.debug(f"Could not configure table size: {e}")

    def _get_current_viewer_state():
        """Return (current_scene_id, current_timepoint_1based) or ("", None)."""
        scene = str(getattr(state, "current_scene_id", "") or "")
        tp = None
        try:
            viewer = getattr(state, "viewer", None)
            if viewer is not None and viewer.dims.ndim >= 1:
                # 0-based viewer -> 1-based storage
                tp = int(viewer.dims.current_step[0]) + 1
        except Exception:
            tp = None
        return scene, tp

    def _annotation_passes_filter(ann: dict) -> bool:
        scene, tp = _get_current_viewer_state()
        if filter_state["current_scene_only"]:
            if scene and str(ann.get("scene_id", "")) != scene:
                return False
        if filter_state["current_timepoint_only"]:
            try:
                ann_tp = int(ann.get("timepoint", -1))
            except (TypeError, ValueError):
                return False
            if tp is not None and ann_tp != tp:
                return False
        sel_scene = filter_state.get("selected_scene_only", "")
        if sel_scene and str(ann.get("scene_id", "")) != sel_scene:
            return False
        return True

    def _filter_status_text(n_visible: int, n_total: int) -> str:
        active_parts = []
        if filter_state["current_scene_only"]:
            scene, _ = _get_current_viewer_state()
            active_parts.append(f"scene={scene or '?'}")
        if filter_state["current_timepoint_only"]:
            _, tp = _get_current_viewer_state()
            active_parts.append(f"t={tp if tp is not None else '?'}")
        if filter_state.get("selected_scene_only"):
            active_parts.append(f"selected scene={filter_state['selected_scene_only']}")
        if not active_parts:
            return ""
        return f"Showing {n_visible} of {n_total} annotations ({', '.join(active_parts)})"

    def update_summary():
        """Update the summary display with current annotations."""
        if state.annotation_manager is None:
            return

        # Get all annotations
        all_annotations = state.annotation_manager.get_all_annotations()
        n_total = len(all_annotations)

        # Apply active filters
        visible = [ann for ann in all_annotations if _annotation_passes_filter(ann)]

        # Pre-sort by (scene_id, object_id, timepoint). This makes the default
        # view group rows by scene (no column sort clicked) and, because Qt's
        # sort is stable, clicking the Scene ID header keeps within-scene rows
        # in (object_id, timepoint) order instead of annotation-insertion
        # order.
        def _sort_key(ann):
            try:
                obj_id = int(ann.get("object_id", ann.get("track_id", 0)) or 0)
            except (TypeError, ValueError):
                obj_id = 0
            try:
                tp = int(ann.get("timepoint", 0) or 0)
            except (TypeError, ValueError):
                tp = 0
            return (str(ann.get("scene_id", "")), obj_id, tp)

        # Stable base order, then (if a header was clicked) a stable sort by the
        # chosen column — numeric for Object ID / Track ID / Timepoint so "10"
        # sorts after "2", with (scene, object, timepoint) preserved as the tie
        # breaker.
        visible = sorted(visible, key=_sort_key)
        sort_col = _sort_state["column"]
        if sort_col is not None:
            field = _COL_FIELDS.get(sort_col, "scene_id")
            numeric = sort_col in _NUMERIC_COLS
            descending = not _sort_state["ascending"]

            if numeric:
                # Partition so missing/non-numeric rows always stay last,
                # regardless of sort direction; only the numeric values flip.
                # (A single sorted(..., reverse=True) would float the "missing"
                # rows to the top instead.) Both partitions keep the stable
                # (scene, object, timepoint) base order as the tie breaker.
                valid: list[tuple[float, dict]] = []
                missing: list[dict] = []
                for ann in visible:
                    try:
                        valid.append((float(ann.get(field)), ann))
                    except (TypeError, ValueError):
                        missing.append(ann)
                valid.sort(key=lambda item: item[0], reverse=descending)
                visible = [ann for _, ann in valid] + missing
            else:
                visible = sorted(visible, key=lambda ann: str(ann.get(field) or "").lower(), reverse=descending)

        # Build table data
        scene_ids = []
        object_ids = []
        track_ids = []
        timepoints = []
        classes = []

        for ann in visible:
            scene_ids.append(str(ann.get("scene_id", "")))
            object_ids.append(str(ann.get("object_id", "")))
            # Track ID may be None/missing in older annotations
            track_id = ann.get("track_id")
            track_ids.append(str(track_id) if track_id is not None else "")
            timepoints.append(str(ann.get("timepoint", "")))
            classes.append(ann.get("label", ""))

        # Cache the visible annotations in the order used to populate the
        # table, so the canvas->row sync handler can resolve a source-row
        # index without recomputing the same sort/filter.
        state._summary_visible_annotations = visible

        # Repopulate the table in the freshly sorted order, then reflect the
        # active sort column/direction in the header indicator.
        #
        # Hold the canvas<->table sync guard across the repopulate. Replacing
        # the table contents makes Qt emit itemSelectionChanged, and the
        # handler cannot tell that from a click: it read whatever row Qt was
        # left sitting on, highlighted THAT object and drove Z to it — so a
        # cross-scene click landed correctly and was then overwritten by a
        # phantom selection of an unrelated cell one line later in the log.
        _syncing = getattr(state, "_syncing", None)
        _guarding = _syncing is not None and not _syncing[0]
        if _guarding:
            _syncing[0] = True
        try:
            annotations_table.value = {
                "Scene ID": scene_ids,
                "Object ID": object_ids,
                "Track ID": track_ids,
                "Timepoint": timepoints,
                "Training Class": classes,
            }
            if sort_col is not None:
                from qtpy.QtCore import Qt

                hdr = annotations_table.native.horizontalHeader()
                if hdr is not None:
                    hdr.setSortIndicator(
                        sort_col, Qt.AscendingOrder if _sort_state["ascending"] else Qt.DescendingOrder
                    )
        except Exception as e:
            logger.debug(f"Could not update table: {e}")
        finally:
            if _guarding:
                _syncing[0] = False

        # Re-apply the row selection AFTER the repopulate, never before: the
        # repopulate above clears the selection, so selecting first meant the
        # row the user clicked came back unhighlighted every time.
        #   * `_pending_row_selection` — a cross-scene click still waiting for
        #     its scene to finish loading. This is the point at which the row
        #     is guaranteed to exist, which no timer can know.
        #   * `_protected_row` — a cross-scene click already applied by the
        #     retry timer. Restore the selection only (no second Z navigation)
        #     and only when the repopulate left the table with none, so an
        #     unrelated refresh never yanks a live selection away.
        _pending = getattr(state, "_pending_row_selection", None)
        _protected = getattr(state, "_protected_row", None)
        _reselect_fn = getattr(state, "_select_summary_row", None)
        if _reselect_fn is not None and (_pending or _protected):
            try:
                if _pending:
                    _reselect_fn(*_pending)
                elif not _table_has_selection():
                    _reselect_fn(*_protected, navigate=False)
            except Exception as exc:  # noqa: BLE001 - never break a table refresh
                print(f"[DEBUG] Could not re-apply the pending row selection: {exc}")

        # Get class distribution
        class_dist = state.annotation_manager.get_class_distribution()

        # Format totals string
        if class_dist:
            totals_parts = [f"{cls}: {count}" for cls, count in sorted(class_dist.items())]
            totals_str = " | ".join(totals_parts)
        else:
            totals_str = "(none)"

        totals_label.value = f"Class Totals: {totals_str}"
        count_label.value = f"Total annotations: {n_total}"
        filter_status_label.value = _filter_status_text(len(visible), n_total)

    # Filter callbacks — each flips a bit in filter_state and triggers a
    # re-render. Keep the handlers tiny so they're easy to follow.
    def _on_current_scene_filter_changed(value):
        filter_state["current_scene_only"] = bool(value)
        # Turning on "current scene" supersedes the (ad-hoc) "selected row
        # scene" filter — otherwise a stale selected scene could leak
        # confusing empty tables.
        if value:
            filter_state["selected_scene_only"] = ""
        update_summary()

    def _on_current_timepoint_filter_changed(value):
        filter_state["current_timepoint_only"] = bool(value)
        update_summary()

    def _on_reset_filters_clicked():
        filter_state["current_scene_only"] = False
        filter_state["current_timepoint_only"] = False
        filter_state["selected_scene_only"] = ""
        current_scene_filter.value = False
        current_timepoint_filter.value = False
        update_summary()

    current_scene_filter.changed.connect(_on_current_scene_filter_changed)
    current_timepoint_filter.changed.connect(_on_current_timepoint_filter_changed)
    reset_filters_btn.changed.connect(_on_reset_filters_clicked)

    # Expose the update function so outer handlers (scene loaded, timepoint
    # slider, selected row) can trigger a refresh when filters are active.
    state._summary_filter_refresh = update_summary

    # Export per-object contact sheets (xy/xz/yz projections) for ALL annotated
    # objects, grouped into <version>/<class>/ PNG sheets + an index CSV. Placed
    # after the table so the table stays at index 6 (other code indexes it there).
    annotation_export_btn = PushButton(text="Export contact sheets (annotations)")

    def _annotation_snapshot():
        # Read here, on the napari thread, so the export running on its own
        # thread never iterates the annotation set while it is being edited.
        manager = getattr(state, "annotation_manager", None)
        return manager.get_all_annotations() if manager is not None else None

    def _on_export_annotations():
        from bfs2.visualization import contact_sheet_app

        def done(summary):
            print(
                f"[INFO] Annotation contact sheets: {summary.get('n_objects', 0)} objects, "
                f"{summary.get('n_skipped', 0)} skipped -> {summary.get('version_dir')}"
            )
            state._last_sheet_index = summary.get("csv_path")

        print("[INFO] Building annotation contact sheets in the background (this may take a while)...")
        annotations = _annotation_snapshot()
        contact_sheet_app.start_export_worker(
            lambda: contact_sheet_app.export_annotations(state, annotations=annotations),
            annotation_export_btn,
            "Annotation contact-sheet",
            done,
        )

    annotation_export_btn.changed.connect(_on_export_annotations)

    # The same export restricted to the confusion matrix's off-diagonal: only
    # the annotations the loaded classifier disagreed with. That is the review
    # queue for the next training round, and it loads far fewer volumes than
    # the full set, so it is also much quicker.
    disagreement_export_btn = PushButton(text="Export contact sheets (disagreements)")

    def _on_export_disagreements():
        from bfs2.visualization import contact_sheet_app

        def done(summary):
            if not summary.get("n_objects"):
                # Two very different situations reach zero objects — no
                # predictions loaded, or genuine full agreement — and the log
                # line from the export says which.
                print("[INFO] No disagreement tiles were written; see the reason logged above")
                return
            print(
                f"[INFO] Disagreement contact sheets: {summary.get('n_objects', 0)} objects, "
                f"{summary.get('n_skipped', 0)} skipped -> {summary.get('version_dir')}"
            )
            state._last_sheet_index = summary.get("csv_path")
            print("[TIP] Click 'Review contact sheets' to step through them and correct the classes")

        print("[INFO] Building disagreement contact sheets (annotation != prediction) in the background...")
        annotations = _annotation_snapshot()
        contact_sheet_app.start_export_worker(
            lambda: contact_sheet_app.export_disagreements(state, annotations=annotations),
            disagreement_export_btn,
            "Disagreement contact-sheet",
            done,
        )

    disagreement_export_btn.changed.connect(_on_export_disagreements)

    # Opens the exported sheets in the review window: step through the tiles,
    # relabel with these same shortcuts, flag bad masks, and append the
    # corrections to a new stamped annotation file. A separate PROCESS on
    # purpose — it runs with no GPU and no raw data, and a crash here must not
    # take a half-finished review with it — but it should not need a terminal
    # to find, which is what this button is for.
    review_btn = PushButton(text="Review contact sheets...")

    def _on_review_sheets():
        from pathlib import Path as _Path

        from qtpy.QtWidgets import QFileDialog

        from bfs2.visualization.sheet_review_launch import (
            INDEX_FILENAME,
            build_reviewer_command,
            find_index_csvs,
            launch_reviewer,
        )

        save_path = getattr(state.annotation_manager, "save_path", None)
        if not save_path:
            print("[ERROR] Save the annotations first: the reviewer appends to a stamped copy of them")
            return

        # The export just made, else the newest under the usual output root,
        # else ask. Typing a path is the last resort, not the first.
        index_csv = getattr(state, "_last_sheet_index", None)
        if not index_csv or not _Path(index_csv).is_file():
            from bfs2.visualization import contact_sheet_app

            vis_state = getattr(state, "_visualization_state", None)
            try:
                found = find_index_csvs(contact_sheet_app.default_output_root(vis_state, state))
            except Exception as exc:  # noqa: BLE001 - fall through to the dialog
                print(f"[DEBUG] Could not scan for exported sheets: {exc}")
                found = []
            index_csv = found[0] if found else None
            if index_csv:
                print(f"[INFO] Using the most recent export: {index_csv}")

        if not index_csv:
            picked, _ = QFileDialog.getOpenFileName(
                None,
                f"Pick a {INDEX_FILENAME} to review",
                str(_Path(save_path).parent),
                f"{INDEX_FILENAME} (*.csv);;All files (*)",
            )
            if not picked:
                print("[INFO] Review cancelled")
                return
            index_csv = picked

        vis_state = getattr(state, "_visualization_state", None)
        voxel = getattr(vis_state, "voxel_size", (0.5, 0.16, 0.16)) or (0.5, 0.16, 0.16)
        cmd = build_reviewer_command(
            index_csv,
            save_path,
            # Passing the session's own directories is what enables the
            # reviewer's "open in napari" button; without them it is disabled
            # rather than broken.
            raw_dir=getattr(vis_state, "raw_dir", None),
            mask_dir=getattr(vis_state, "mask_dir", None),
            voxel_z=float(voxel[0]),
            voxel_xy=float(voxel[1]),
        )
        try:
            launch_reviewer(cmd)
        except Exception as exc:  # noqa: BLE001 - a failed spawn must not end the session
            print(f"[ERROR] Could not launch the reviewer: {exc}")
            return
        print(f"[INFO] Reviewing {index_csv}")
        print(f"[INFO] Corrections will be appended to a new stamped copy of {_Path(save_path).name}")

    review_btn.changed.connect(_on_review_sheets)

    # Re-segmenting a dataset renumbers every object, so a training set built
    # against the old masks silently stops matching (get_training_data joins on
    # object_id with an inner merge). This maps the annotations onto the new
    # masks by voxel overlap instead of re-annotating hundreds of cells by hand.
    transfer_btn = PushButton(text="Transfer annotations to a new segmentation...")

    def _on_transfer_annotations():
        from pathlib import Path as _Path

        from qtpy.QtWidgets import QFileDialog, QMessageBox

        try:
            from bfs2.classification.annotation_transfer import transfer_annotations, write_worklist
            from bfs2.classification.annotation_versioning import save_annotations_stamped
            from bfs2.visualization.transfer_masks import mask_pair_loader
        except Exception as exc:  # noqa: BLE001 - report rather than a dead button
            print(f"[ERROR] Annotation transfer is unavailable: {exc}")
            return

        old_mask_dir = getattr(getattr(state, "_visualization_state", None), "mask_dir", None)
        if not old_mask_dir:
            print("[ERROR] This session has no mask directory, so there is nothing to transfer FROM")
            return

        new_mask_dir = QFileDialog.getExistingDirectory(
            None, "Pick the NEW segmentation's mask directory", str(_Path(old_mask_dir).parent)
        )
        if not new_mask_dir:
            print("[INFO] Transfer cancelled")
            return

        save_path = getattr(state.annotation_manager, "save_path", None)
        if not save_path:
            print("[ERROR] Save the annotations first: the transfer writes a new stamped file beside them")
            return

        print(f"[INFO] Transferring annotations from {old_mask_dir} to {new_mask_dir}...")
        try:
            loader = mask_pair_loader(old_mask_dir, new_mask_dir)
            transferred, report = transfer_annotations(state.annotation_manager, loader)
        except Exception as exc:  # noqa: BLE001 - a failed transfer must not lose the loaded set
            print(f"[ERROR] Transfer failed: {exc}")
            import traceback

            traceback.print_exc()
            return

        print(f"[INFO] {report.summary()}")
        if report.transferred == 0:
            print("[WARN] Nothing transferred; the new masks may not correspond to these scenes")
            return

        json_path, _csv_path = save_annotations_stamped(transferred, save_path, repoint=False)
        worklist = write_worklist(report, _Path(save_path).parent / "transfer_worklist.csv")
        print(f"[INFO] New annotation set: {json_path}")
        if report.needs_review:
            print(f"[INFO] {report.needs_review} case(s) need review: {worklist}")
            print("[TIP] Open that worklist with 'bfs review-sheets --index_csv <worklist>'")
        QMessageBox.information(
            None,
            "Annotations transferred",
            f"{report.summary()}\n\nNew set: {json_path}\n"
            f"{'Worklist: ' + str(worklist) if report.needs_review else 'Nothing needs review.'}\n\n"
            "Re-extract features on the new masks before training: the join is on object_id.",
        )

    transfer_btn.changed.connect(_on_transfer_annotations)

    # Build container
    container = Container(
        widgets=[
            count_label,
            totals_label,
            current_scene_filter,
            current_timepoint_filter,
            reset_filters_btn,
            filter_status_label,
            annotations_table,
            annotation_export_btn,
            disagreement_export_btn,
            review_btn,
            transfer_btn,
        ],
        layout="vertical",
    )  # type: ignore[type-var]

    # Configure container to expand and fill available space
    try:
        from qtpy.QtWidgets import QSizePolicy

        # Set vertical-only Expanding policy so the container grows
        # with the dock / floating window while keeping horizontal as
        # Preferred (avoids forcing the QDockWidget horizontally, which
        # previously made floating panels un-draggable before
        # _apply_dock_features removed FramelessWindowHint on float).
        # Without this, the container stays at its sizeHint and the
        # table can't grow past ~12 rows even when the floating window
        # is resized taller.
        container.native.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        layout = container.native.layout()
        if layout is not None:
            # Table is the 7th widget (index 6) after adding filter controls;
            # give it the only stretch factor so it gobbles vertical space.
            layout.setStretch(6, 1)
            # Tighten margins so more rows fit
            layout.setContentsMargins(4, 4, 4, 4)
    except Exception as e:
        logger.debug(f"Could not configure container size: {e}")

    # Store update function reference
    container._update_summary = update_summary
    # Store table reference for click handling
    container._annotations_table = annotations_table

    return container, update_summary


class AnnotationState:
    """
    State manager for annotation widget.

    Tracks current annotation session state including selected object,
    current timepoint, position, and annotation manager.
    """

    def __init__(self):
        self.viewer: napari.Viewer | None = None
        self.labels_layer: Any = None  # napari.layers.Labels
        self.annotation_manager: Any = None  # AnnotationManager
        self.current_object_id: int | None = None
        self.current_track_id: int | None = None  # Track ID from tracked layer
        self.current_timepoint: int = 0
        self.current_scene_id: str = ""  # Scene identifier
        self.tracking_dir: Path | str | None = None  # Explicit Track ID LUT dir (GUI/CLI override)
        self.annotation_callback: Callable | None = None
        self.features_df: Any = None  # pandas DataFrame
        self._click_callback_connected: bool = False
        self.template: Any = None  # AnnotationTemplate
        # Object ID to Track ID lookup table (loaded from object_id_to_track_id.csv)
        # Format: {(scene_id, timepoint, object_id): track_id}
        self.object_id_to_track_id_lut: dict = {}
        # Reverse lookup: {(scene_id, timepoint, track_id): object_id}
        self.track_id_to_object_id_lut: dict = {}

    # ------------------------------------------------------------------
    # Attributes attached later by create_annotation_widgets() and friends.
    #
    # Declared here because they were not declared anywhere: 34 names bound
    # with `state.X = ...` scattered across ~4000 lines, invisible to the
    # reader and to the checker. That is how `_protected_row` and
    # `_pending_row_selection` -- two similarly-named guards with different
    # arming points -- got confused in #651, which took three round trips to
    # find. Types are what the assignments actually store.
    #
    # Callables and Qt/magicgui widgets are `Any`, matching the style of the
    # napari handles above; the data fields carry real types.
    # ------------------------------------------------------------------

    # Widgets and tables
    _annotation_widget: Any
    _annotations_table: Any
    _annotations_table_native: Any
    _predictions_table: Any
    _predictions_table_native: Any

    # Handlers and handler factories
    _annotation_layer_insert_handler: Any
    _apply_annotation_colors: Any
    _apply_prediction_colors: Any
    _forget_highlight: Any
    _make_sync_predictions_to_canvas_handler: Any
    _make_sync_table_to_canvas_handler: Any
    _make_update_object_id_handler: Any
    _nav_z_center: Any
    _on_predictions_scene_changed: Any
    _painting_layers: Any
    _predictions_selection_handler: Any
    _restore_secondary_label_colormaps: Any
    _select_prediction_rows: Any
    _select_summary_row: Any
    _summary_filter_refresh: Any
    _update_scene_id: Any
    _update_summary: Any

    # Data
    _annotation_coloring_active: bool
    _prediction_coloring_active: bool
    _class_colors: dict[Any, Any]
    _connected_labels_layers: list[Any]
    _nav_vol_cache: dict[str, Any]
    _predictions_df: Any  # pandas DataFrame
    _summary_filter_state: dict[str, Any]
    _visualization_state: Any  # VisualizationState

    #: One-element list used as a mutable re-entrancy flag in closures.
    _syncing: list[bool]

    #: Row-selection guards. NOT interchangeable: ``_pending_row_selection`` is
    #: armed at scene-switch REQUEST time and is what protects the table from a
    #: scene load's `selected_label` events; ``_protected_row`` is armed later,
    #: after `_select_summary_row` has run, which is why guarding on it alone
    #: made the #651 bug intermittent. Both are (scene, object_id, timepoint).
    _pending_row_selection: tuple[str, int, int] | None
    _protected_row: tuple[str, int, int] | None
    _row_selection_settled: bool


def discover_lut_path(mask_dir: Path, scene_id: str, tracking_dir: Path | str | None = None) -> Path | None:
    """Locate the object_id_to_track_id.csv LUT for a scene.

    Features are computed on segmentation masks, but tracking writes the LUT
    into its own output (tracked/{name}_tracked/{scene}/), so the annotator's
    mask_dir often does not contain it. Search, in priority order:

    1. An explicit tracking_dir (GUI/CLI override): tracking_dir/scene_id/...
    2. mask_dir/scene_id/... (works when mask_dir IS the tracked dir)
    3. Auto-discover: walk up from mask_dir to a project root containing a
       ``tracked/`` folder and match tracked/*/scene_id/object_id_to_track_id.csv.

    Returns the first existing path, or None.
    """
    fname = "object_id_to_track_id.csv"

    if tracking_dir:
        candidate = Path(tracking_dir) / scene_id / fname
        if candidate.exists():
            return candidate

    candidate = Path(mask_dir) / scene_id / fname
    if candidate.exists():
        return candidate

    # Auto-discover via a sibling/ancestor tracked/ folder.
    for parent in [Path(mask_dir), *Path(mask_dir).parents]:
        tracked_root = parent / "tracked"
        if tracked_root.is_dir():
            matches = sorted(tracked_root.glob(f"*/{scene_id}/{fname}"))
            if matches:
                return matches[0]
    return None


def load_object_id_track_id_lut(mask_dir: Path, scene_id: str, state: AnnotationState) -> bool:
    """
    Load the object_id_to_track_id.csv LUT for a scene.

    Parameters
    ----------
    mask_dir : Path
        Root directory containing tracked masks (e.g., tracked/{name}_tracked)
    scene_id : str
        Scene identifier (position name)
    state : AnnotationState
        Annotation state to store the LUT

    Returns
    -------
    bool
        True if LUT was loaded successfully, False otherwise
    """
    import csv

    # Clear existing LUT
    state.object_id_to_track_id_lut.clear()
    state.track_id_to_object_id_lut.clear()

    # Look for object_id_to_track_id.csv in the tracking output (auto-discovered
    # from the project's tracked/ folder, or an explicit state.tracking_dir).
    lut_path = discover_lut_path(mask_dir, scene_id, getattr(state, "tracking_dir", None))
    if lut_path is None:
        msg = (
            f"No {scene_id}/object_id_to_track_id.csv found in mask_dir, tracking_dir, "
            f"or any tracked/ folder under {mask_dir}; Track ID column will be empty."
        )
        logger.debug(msg)
        print(f"[DEBUG] {msg}")
        return False

    try:
        with open(lut_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # CSV columns: scene_id, timepoint, object_id, track_id, parent_id
                csv_scene_id = row.get("scene_id", scene_id)
                timepoint = int(row.get("timepoint", 0))
                object_id = int(row.get("object_id", 0))
                track_id = int(row.get("track_id", 0))

                # Build forward lookup: (scene_id, timepoint, object_id) -> track_id
                key = (csv_scene_id, timepoint, object_id)
                state.object_id_to_track_id_lut[key] = track_id

                # Build reverse lookup: (scene_id, timepoint, track_id) -> object_id
                # Note: multiple object_ids can map to same track_id (across timepoints)
                # This reverse lookup is for finding object_id from a tracked layer selection
                reverse_key = (csv_scene_id, timepoint, track_id)
                state.track_id_to_object_id_lut[reverse_key] = object_id

        n_entries = len(state.object_id_to_track_id_lut)
        print(f"[INFO] Loaded object_id_to_track_id LUT with {n_entries} entries from {lut_path}")
        return True

    except Exception as e:
        logger.warning(f"Failed to load object_id_to_track_id.csv: {e}")
        print(f"[WARN] Failed to load object_id_to_track_id.csv: {e}")
        return False


def lookup_track_id(state: AnnotationState, scene_id: str, timepoint: int, object_id: int) -> int | None:
    """
    Look up track_id from object_id using the LUT.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with loaded LUT
    scene_id : str
        Scene identifier
    timepoint : int
        Timepoint (1-based as stored in LUT)
    object_id : int
        Object ID (label from segmentation mask)

    Returns
    -------
    int or None
        Track ID if found, None otherwise
    """
    key = (scene_id, timepoint, object_id)
    return state.object_id_to_track_id_lut.get(key)


def lookup_object_id(state: AnnotationState, scene_id: str, timepoint: int, track_id: int) -> int | None:
    """
    Look up object_id from track_id using the reverse LUT.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with loaded LUT
    scene_id : str
        Scene identifier
    timepoint : int
        Timepoint (1-based as stored in LUT)
    track_id : int
        Track ID from tracked layer

    Returns
    -------
    int or None
        Object ID if found, None otherwise
    """
    key = (scene_id, timepoint, track_id)
    return state.track_id_to_object_id_lut.get(key)


def create_annotation_widgets(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    template: Any,  # AnnotationTemplate
    save_path: Path | None = None,
    on_annotation_change: Callable | None = None,
    update_summary_func: Callable | None = None,
    # Seven magicgui widgets (annotation, save, load, append_csv, clear,
    # bulk_assign, edit_class_color) then the shared AnnotationState.
) -> tuple[Any, Any, Any, Any, Any, Any, Any, AnnotationState]:
    """
    Create annotation widgets using @magicgui decorator pattern.

    This follows the working pattern from view_tracked_nuclei_feats_annotations2.py
    where @magicgui decorated functions are added directly as dock widgets.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer for annotation
    template : AnnotationTemplate
        Annotation template defining classes
    save_path : Path, optional
        Path for saving annotations
    on_annotation_change : callable, optional
        Callback when annotation is added/changed
    update_summary_func : callable, optional
        Function to update summary display after annotation changes

    Returns
    -------
    annotation_widget : magicgui widget
        Main annotation widget
    save_widget : magicgui widget
        Save annotations widget
    state : AnnotationState
        Annotation state manager

    Returns
    -------
    tuple
        ``(annotation_widget, save_widget, load_widget, append_csv_widget,
        clear_widget, bulk_assign_widget, edit_class_color_widget, state)`` —
        eight values, in that order, matching how callers unpack it.
    """
    from bfs2.classification.annotations import AnnotationManager

    # Create state
    state = AnnotationState()
    state.viewer = viewer
    state.labels_layer = labels_layer
    state.template = template

    # Create manager with save path. If save_path points to an existing
    # annotations file (e.g., "Continue existing annotation file" mode),
    # load the existing annotations so the summary table and training set
    # reflect prior work instead of starting empty.
    if save_path and Path(save_path).exists():
        try:
            state.annotation_manager = AnnotationManager.load(save_path)
            # Ensure subsequent saves go back to the same file
            state.annotation_manager.save_path = Path(save_path)
            n_existing = len(state.annotation_manager)
            print(f"[INFO] Loaded {n_existing} existing annotations from {save_path}")
            # Restore class colors into state so the UI reflects saved colors
            loaded_colors = getattr(state.annotation_manager, "class_colors", None) or getattr(
                state.annotation_manager, "colors", {}
            )
            if loaded_colors:
                existing_state_colors = getattr(state, "_class_colors", {}) or {}
                existing_state_colors.update(loaded_colors)
                state._class_colors = existing_state_colors
        except Exception as e:
            print(f"[WARN] Could not load existing annotations from {save_path}: {e}")
            state.annotation_manager = AnnotationManager(
                template=template,
                save_path=save_path,
            )
    else:
        state.annotation_manager = AnnotationManager(
            template=template,
            save_path=save_path,
        )

    # Get class choices for dropdown
    class_choices = [c.name for c in template.classes]
    default_class = class_choices[0] if class_choices else ""

    # Create the main annotation widget using @magicgui
    @magicgui(
        call_button="Apply Annotation",
        layout="vertical",
        object_id={"label": "Object ID"},
        track_id={"label": "Track ID", "enabled": False},
        timepoint={"label": "Timepoint"},
        scene_id={"label": "Scene ID", "enabled": False},
        selected_class={"widget_type": "ComboBox", "choices": class_choices, "label": "Class"},
        notes={"widget_type": "TextEdit", "label": "Notes"},
    )
    def annotation_widget(
        object_id: str = "",
        track_id: str = "",
        timepoint: int = 0,
        scene_id: str = "",
        selected_class: str = default_class,
        notes: str = "",
    ):
        """Record an annotation for the selected cell."""
        if not object_id:
            print("[WARN] No object selected - click on a cell first")
            return

        try:
            obj_id = int(object_id)
        except ValueError:
            print(f"[WARN] Invalid object ID: {object_id}")
            return

        # Add annotation with scene_id and track_id
        # Convert from 0-based napari timepoint to 1-based storage timepoint
        storage_timepoint = timepoint + 1
        print(f"[DEBUG] Timepoint conversion: viewer_t={timepoint} -> storage_t={storage_timepoint}")

        # Parse track_id if available
        trk_id = None
        if track_id:
            try:
                trk_id = int(track_id)
            except ValueError:
                trk_id = None
        # Fall back to the LUT if the (read-only) widget field is empty — e.g.
        # the user typed the object id or annotated without a mask click.
        if trk_id is None:
            trk_id = lookup_track_id(state, scene_id, storage_timepoint, obj_id)

        state.annotation_manager.add_annotation(
            object_id=obj_id,
            timepoint=storage_timepoint,
            label=selected_class,
            scene_id=scene_id,
            notes=notes,
            track_id=trk_id,
        )

        track_info = f", track={trk_id}" if trk_id is not None else ""
        print(
            f"[INFO] Annotated object {obj_id}{track_info} at t={storage_timepoint} (viewer t={timepoint}) scene={scene_id} as '{selected_class}'"
        )

        # Clear notes after recording
        annotation_widget.notes.value = ""

        # Update summary display
        if update_summary_func:
            update_summary_func()

        # Call callback if provided
        if on_annotation_change:
            on_annotation_change(obj_id, storage_timepoint, selected_class)

    # Create save widget
    @magicgui(call_button="Save Annotations")
    def save_widget():
        """Save all annotations to a new timestamped file.

        Each save creates a fresh file with the current timestamp so
        previous annotations are never overwritten.
        """
        from bfs2.classification.annotation_versioning import save_annotations_stamped

        try:
            json_path, csv_path = save_annotations_stamped(
                state.annotation_manager,
                # Edited colors reach the JSON only through the template; the
                # old `manager.class_colors = ...` set a stray attribute that
                # save() never read, so recoloured classes were lost.
                class_colors=getattr(state, "_class_colors", None),
            )
        except ValueError as exc:
            print(f"[WARN] {exc}")
            return
        n_annotations = len(state.annotation_manager)
        print(f"[INFO] Saved {n_annotations} annotations to {json_path}")
        if csv_path is not None:
            print(f"[INFO] Saved {n_annotations} annotations to {csv_path}")

    # Create load widget
    @magicgui(call_button="Load Annotations")
    def load_widget():
        """Load annotations from file via file dialog."""
        from qtpy.QtWidgets import QApplication, QFileDialog

        # Ensure Qt app is processing events
        app = QApplication.instance()
        if app:
            app.processEvents()

        # Determine starting directory for file dialog
        start_dir = ""
        if state.annotation_manager.save_path:
            start_dir = str(state.annotation_manager.save_path.parent)
        elif save_path:
            start_dir = str(Path(save_path).parent)

        print(f"[INFO] Opening file dialog from: {start_dir}")

        # Open file dialog - always let user choose
        file_path, _ = QFileDialog.getOpenFileName(
            None, "Load Annotations", start_dir, "JSON Files (*.json);;All Files (*)"
        )

        # User cancelled dialog
        if not file_path:
            print("[INFO] Load cancelled - no file selected")
            return

        load_path = Path(file_path)

        # Check file exists
        if not load_path.exists():
            print(f"[ERROR] File does not exist: {load_path}")
            return

        print(f"[INFO] Loading annotations from: {load_path}")

        # Load the new annotation manager
        try:
            new_manager = AnnotationManager.load(load_path)
        except Exception as e:
            print(f"[ERROR] Failed to load annotations: {e}")
            return

        # Replace the annotation manager
        state.annotation_manager = new_manager
        # Update save_path to the loaded file (so Save will save to the same file)
        state.annotation_manager.save_path = load_path

        n_annotations = len(state.annotation_manager)
        print(f"[INFO] Successfully loaded {n_annotations} annotations from {load_path}")

        # Class colors after load: PRESERVE whatever is already active.
        #
        # Rationale: the user often has a View Predictions pane open and
        # relies on mask colors to spot classifier errors. If loading an
        # annotation file quietly replaced the active class colors (or
        # changed a class like "metaphase" from orange to red), predictions
        # and the Edit Class Color buttons would drift out of sync with the
        # predictions overlay, and the user could end up assigning the
        # wrong class label because the color/shortcut mapping they
        # memorized changed underfoot.
        #
        # Policy: keep every existing state._class_colors entry as-is. Only
        # add colors for classes that are genuinely NEW (not already in
        # state._class_colors), so resuming in a fresh session still picks
        # up colors for classes the current template didn't define.
        loaded_colors = getattr(state.annotation_manager, "class_colors", None)
        if loaded_colors is None:
            loaded_colors = getattr(state.annotation_manager, "colors", {})
        if loaded_colors:
            existing_colors = getattr(state, "_class_colors", None) or {}
            added = []
            for class_name, hex_color in loaded_colors.items():
                if class_name not in existing_colors:
                    existing_colors[class_name] = hex_color
                    added.append(class_name)
            state._class_colors = existing_colors
            # Mirror additions into the loaded annotation_manager's color
            # map and the active template's classes so saves and lookups
            # stay consistent with the active palette.
            try:
                if hasattr(state.annotation_manager, "class_colors"):
                    merged = dict(state.annotation_manager.class_colors or {})
                    merged.update(existing_colors)
                    state.annotation_manager.class_colors = merged
            except Exception as exc:
                logger.debug(f"Could not sync loaded manager class_colors: {exc}")
            try:
                active_template = getattr(state, "template", None)
                if active_template is not None:
                    for cls in getattr(active_template, "classes", []) or []:
                        if cls.name in existing_colors:
                            cls.color = existing_colors[cls.name]
            except Exception as exc:
                logger.debug(f"Could not sync template colors after load: {exc}")
            if added:
                print(
                    f"[INFO] Preserved {len(existing_colors) - len(added)} existing class "
                    f"colors; added {len(added)} new class(es) from loaded file: {added}"
                )
            else:
                print(
                    f"[INFO] Preserved {len(existing_colors)} existing class colors "
                    "(loaded file had no new classes — predictions-view consistency kept)"
                )
        else:
            print("[INFO] No class colors found in loaded file")

        # Update class dropdown with loaded class names
        loaded_classes = [c for c in state.annotation_manager.class_names if c != "unlabeled"]
        if loaded_classes:
            try:
                annotation_widget.selected_class.choices = loaded_classes
                if annotation_widget.selected_class.value not in loaded_classes:
                    annotation_widget.selected_class.value = loaded_classes[0]
                print(f"[INFO] Updated class dropdown with: {loaded_classes}")
            except Exception as e:
                print(f"[WARN] Could not update class dropdown: {e}")

        # Update summary display
        summary_update = getattr(state, "_update_summary", None)
        if summary_update is None:
            summary_update = update_summary_func
        if summary_update:
            summary_update()

        print(f"[INFO] Annotation manager now has {len(state.annotation_manager)} annotations")

    # Create clear widget
    @magicgui(call_button="Append from CSV")
    def append_csv_widget():
        """Merge annotations from a CSV into the training set already loaded.

        Accepts the CSV written beside the JSON on save, a contact-sheet index
        CSV, or a classifier ``predictions.csv``. Correcting labels in a
        spreadsheet while looking at a contact sheet is far quicker than
        re-clicking cells here, and seeding from a classifier's own output is
        how a model gets adapted to a new dataset.

        Rows already present are OVERWRITTEN, because the whole point is that
        the CSV carries corrections.
        """
        from qtpy.QtWidgets import QApplication, QFileDialog

        from bfs2.classification.annotation_csv import (
            apply_rows_to_manager,
            describe_import,
            load_annotation_rows,
            suggest_class_column,
        )

        app = QApplication.instance()
        if app:
            app.processEvents()

        start_dir = ""
        try:
            existing = getattr(state.annotation_manager, "save_path", None)
            if existing:
                start_dir = str(Path(existing).parent)
        except Exception as exc:
            logger.debug(f"Could not derive a starting directory: {exc}")

        csv_path, _ = QFileDialog.getOpenFileName(
            None,
            "Append annotations from CSV (annotations, contact sheet, or predictions)",
            start_dir,
            "CSV files (*.csv);;All files (*)",
        )
        if not csv_path:
            print("[INFO] Append cancelled")
            return

        try:
            rows, report = load_annotation_rows(csv_path)
        except ValueError as exc:
            # A refused import names the column that actually holds the labels —
            # most often a predictions contact sheet, whose annotation_class
            # column is present but empty on every row. Offer the retry here,
            # because there is otherwise no way to act on that advice from the
            # GUI.
            print(f"[WARN] {exc}")
            suggestion = suggest_class_column(csv_path)
            if suggestion is None:
                return
            column, n_values = suggestion
            from qtpy.QtWidgets import QMessageBox

            answer = QMessageBox.question(
                None,
                "Read labels from a different column?",
                f"'{column}' has {n_values} label(s). Read the annotations from it?\n\n{exc}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                print("[INFO] Append cancelled")
                return
            try:
                rows, report = load_annotation_rows(csv_path, class_column=column)
            except Exception as retry_exc:  # noqa: BLE001 - surface the retry failure too
                print(f"[ERROR] Could not read {csv_path} using '{column}': {retry_exc}")
                return
        except Exception as exc:  # noqa: BLE001 - surface any parse failure to the user
            print(f"[ERROR] Could not read {csv_path}: {exc}")
            return

        print(f"[INFO] {describe_import(report)}")
        if report["n_imported"] == 0:
            print("[WARN] Nothing to append — every row was blank, uncertain, or filtered out")
            return

        before = len(state.annotation_manager)
        # A corrections CSV from the sheet reviewer marks the examples its
        # reviewer rejected. Honour that here too, or the same file prunes the
        # set through the review app's button and silently leaves the bad
        # examples in when imported through this one.
        remove_excluded = "exclude_from_training" in rows.columns
        try:
            counts = apply_rows_to_manager(state.annotation_manager, rows, remove_excluded=remove_excluded)
        except Exception as exc:  # noqa: BLE001 - a bad row must not lose the loaded set
            print(f"[ERROR] Could not append annotations: {exc}")
            return
        after = len(state.annotation_manager)
        print(
            f"[INFO] Appended from CSV: {counts['applied']} row(s) applied, "
            f"{counts['removed']} removed as QC-flagged, "
            f"{counts['skipped']} skipped, {before} -> {after} annotations"
        )
        if counts["new_classes"]:
            # Also where a spreadsheet typo shows up, so print it rather than
            # quietly widening the template.
            print(f"[INFO] Registered new class(es) from the CSV: {counts['new_classes']}")
        if counts["rejected_labels"]:
            print(f"[WARN] Labels the template rejected: {counts['rejected_labels']}")

        # Pick up any class the CSV introduced that the dropdown lacks.
        try:
            known = [c for c in state.annotation_manager.class_names if c != "unlabeled"]
            if known:
                annotation_widget.selected_class.choices = known
                if annotation_widget.selected_class.value not in known:
                    annotation_widget.selected_class.value = known[0]
        except Exception as exc:
            logger.debug(f"Could not refresh the class dropdown after append: {exc}")

        summary_update = getattr(state, "_update_summary", None)
        if summary_update is None:
            summary_update = update_summary_func
        if summary_update:
            summary_update()

    @magicgui(call_button="Clear Annotation")
    def clear_widget():
        """Clear annotations for ALL selected table rows OR the current object_id field."""
        # First, try to get selection from the annotation summary table
        # This is set up in create_full_annotation_interface
        native_table = getattr(state, "_annotations_table_native", None)

        annotations_to_clear = []  # List of (object_id, timepoint, scene_id) tuples

        # Try to get from table selection first (using annotation_manager directly)
        if native_table is not None:
            selection_model = native_table.selectionModel()
            if selection_model is not None:
                selected_indexes = selection_model.selectedRows()
                if selected_indexes:
                    # Resolve row indices against the same sorted/filtered list
                    # used to populate the table, not raw insertion order, or a
                    # clear could remove the wrong record.
                    #
                    # Only `None` (cache never populated) may fall back. `[]`
                    # means a filter is hiding every row, and falling back
                    # would index the FULL list against a table showing a
                    # different set — deleting whichever annotation happened to
                    # sit at that index.
                    visible_annotations = resolve_visible_annotations(state)
                    # Collect ALL selected rows
                    for idx in selected_indexes:
                        row_idx = idx.row()
                        if row_idx < len(visible_annotations):
                            ann = visible_annotations[row_idx]
                            obj_id = ann.get("object_id", ann.get("track_id"))
                            timepoint = ann.get("timepoint")
                            scene_id_val = str(ann.get("scene_id", "") or "")
                            if obj_id is not None and timepoint is not None:
                                annotations_to_clear.append((obj_id, timepoint, scene_id_val))

        # Fall back to annotation widget fields if no table selection
        if not annotations_to_clear:
            if not annotation_widget.object_id.value:
                print("[WARN] No object selected - select row(s) in the table or an object first")
                return

            try:
                obj_id = int(annotation_widget.object_id.value)
                # Convert 0-based viewer timepoint to 1-based storage timepoint
                storage_timepoint = int(annotation_widget.timepoint.value) + 1
                scene_id_widget = getattr(annotation_widget, "scene_id", None)
                scene_id_val = str(
                    scene_id_widget.value if scene_id_widget else getattr(state, "current_scene_id", "") or ""
                )
                annotations_to_clear.append((obj_id, storage_timepoint, scene_id_val))
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not parse object_id or timepoint: {e}")
                return

        # Confirm anything beyond a single row. The clear is not filtered to
        # the loaded scene, so a select-all reaches the whole file.
        if not confirm_bulk_clear(annotations_to_clear):
            return

        # Clear all selected annotations — always pass scene_id (empty string
        # included) so we do an exact (scene_id, object_id, timepoint) match
        # instead of falling back to "any scene with this (object_id,
        # timepoint)," which would remove unrelated annotations from other
        # scenes.
        cleared_count = 0
        for obj_id, timepoint, scene_id_val in annotations_to_clear:
            existing = state.annotation_manager.get_annotation(
                obj_id, timepoint, scene_id=scene_id_val if scene_id_val else ""
            )
            if existing is not None:
                state.annotation_manager.remove_annotation(
                    object_id=obj_id,
                    timepoint=timepoint,
                    scene_id=scene_id_val if scene_id_val else "",
                )
                cleared_count += 1

        if cleared_count > 0:
            print(f"[INFO] Cleared {cleared_count} annotation(s)")
        else:
            print("[WARN] No annotations found to clear")

        # Update summary display - use state._update_summary since update_summary_func may be None
        summary_update = getattr(state, "_update_summary", None)
        if summary_update is None:
            summary_update = update_summary_func
        if summary_update:
            summary_update()

    # Create bulk annotation widget - assign all objects in current timepoint to selected class
    @magicgui(call_button="Assign All to Selected Class")
    def bulk_assign_widget():
        """Assign all unannotated objects in current timepoint to the currently selected class."""
        import numpy as np

        try:
            # Get the currently selected class from the annotation widget dropdown
            selected_class = annotation_widget.selected_class.value
            if not selected_class:
                print("[WARN] No class selected - select a class first")
                return

            # Get current timepoint
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
            else:
                current_t = 0

            # Get current position
            vis_state = getattr(state, "_visualization_state", None)
            current_pos = ""
            if vis_state is not None:
                current_pos = getattr(vis_state, "current_scene_id", "")

            print(
                f"[DEBUG] bulk_assign_widget: current_t={current_t}, current_pos='{current_pos}', class='{selected_class}'"
            )

            # Get all unique label IDs from the current timepoint in labels_layer
            # Use state.labels_layer to get the current reference (survives scene changes)
            current_labels_layer = state.labels_layer
            if current_labels_layer is None:
                print("[WARN] No labels layer available")
                return

            # Get the data at current timepoint
            # labels_layer.data is typically 4D: (T, Z, Y, X)
            print(f"[DEBUG] labels_layer.data.ndim={current_labels_layer.data.ndim}")
            print(f"[DEBUG] labels_layer.data.shape={current_labels_layer.data.shape}")

            # For dask arrays, we need to compute the slice
            data = current_labels_layer.data
            if hasattr(data, "compute"):
                print("[DEBUG] Data is a dask array, will compute slice")

            if data.ndim == 4:
                # 4D data: T, Z, Y, X
                current_slice = data[current_t]
                if hasattr(current_slice, "compute"):
                    print("[DEBUG] Computing dask slice...")
                    current_slice = current_slice.compute()
            elif data.ndim == 3:
                # 3D data: Z, Y, X (no time dimension)
                current_slice = data
                if hasattr(current_slice, "compute"):
                    current_slice = current_slice.compute()
            else:
                print(f"[WARN] Unexpected labels data dimensions: {data.ndim}")
                return

            # Get unique labels (excluding 0 which is background)
            unique_labels = np.unique(current_slice)
            unique_labels = unique_labels[unique_labels > 0]  # Remove background

            print(f"[DEBUG] Found {len(unique_labels)} unique labels at t={current_t}")

            if len(unique_labels) == 0:
                print(f"[WARN] No objects found at timepoint {current_t}")
                return

            # Count how many are already annotated vs new
            already_annotated = 0
            newly_annotated = 0

            # Convert from 0-based napari timepoint to 1-based storage timepoint
            storage_t = current_t + 1

            for label_id in unique_labels:
                label_id_int = int(label_id)
                # Check if already annotated in THIS scene. Pass scene_id as
                # a string (including "") so get_annotation does an exact
                # scene match — the None fallback would match the same
                # (object_id, timepoint) in any scene and skip adding the
                # annotation here, silently under-counting.
                existing = state.annotation_manager.get_annotation(
                    label_id_int, storage_t, scene_id=current_pos if current_pos else ""
                )
                if existing is None:
                    # Add annotation with selected class, linking the track_id
                    # from the LUT so the Track ID column is populated.
                    state.annotation_manager.add_annotation(
                        object_id=label_id_int,
                        timepoint=storage_t,
                        label=selected_class,
                        scene_id=current_pos,
                        track_id=lookup_track_id(state, current_pos, storage_t, label_id_int),
                    )
                    newly_annotated += 1
                else:
                    already_annotated += 1

            print(
                f"[INFO] Bulk annotation at t={storage_t} (viewer t={current_t}): "
                f"assigned {newly_annotated} objects to '{selected_class}', "
                f"{already_annotated} already annotated (skipped)"
            )

            # Update summary display - use state._update_summary since update_summary_func may be None
            summary_update = getattr(state, "_update_summary", None)
            if summary_update is None:
                summary_update = update_summary_func
            if summary_update:
                summary_update()
            else:
                print("[WARN] No summary update function available")

        except Exception as e:
            print(f"[ERROR] Bulk annotation failed: {e}")
            import traceback

            traceback.print_exc()

    # Store custom class colors in state (initialized from template)
    state._class_colors = {}
    for cls in template.classes:
        hex_color = getattr(cls, "color", "#808080")
        state._class_colors[cls.name] = hex_color

    # Create class color editor widget showing all classes at once
    from magicgui.widgets import Container as MagicContainer
    from magicgui.widgets import PushButton

    def _is_light_color(hex_color):
        """Check if color is light (for text contrast)."""
        try:
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            return luminance > 128
        except Exception:
            return False

    def _style_color_button(btn, hex_color):
        """Apply background color styling to a button."""
        try:
            text_color = "#000000" if _is_light_color(hex_color) else "#FFFFFF"
            btn.native.setStyleSheet(
                f"background-color: {hex_color}; color: {text_color}; padding: 4px 8px; text-align: left;"
            )
        except Exception:
            pass

    def _make_color_picker(cls_name, btn):
        """Create a color picker callback for a specific class."""

        def _open_picker():
            from qtpy.QtGui import QColor
            from qtpy.QtWidgets import QColorDialog

            current_hex = state._class_colors.get(cls_name, "#808080")
            initial_color = QColor(current_hex)
            color = QColorDialog.getColor(initial_color, None, f"Select color for '{cls_name}'")

            if color.isValid():
                new_hex = color.name()
                state._class_colors[cls_name] = new_hex
                for cls in template.classes:
                    if cls.name == cls_name:
                        cls.color = new_hex
                        break
                _style_color_button(btn, new_hex)
                print(f"[INFO] Set color for '{cls_name}' to {new_hex}")

        return _open_picker

    # Build shortcut lookup from the template so each color button can
    # show the bound key next to the class name. This makes the mapping
    # obvious when the user wants to annotate by keyboard.
    _shortcut_by_class = {name: key for key, name in template.shortcuts.items()}

    def _button_text_for(cls_name: str) -> str:
        shortcut = _shortcut_by_class.get(cls_name, "")
        return f"[{shortcut}] {cls_name}" if shortcut else f"[ ] {cls_name}"

    class_color_buttons = []
    for cls in template.classes:
        hex_color = state._class_colors.get(cls.name, "#808080")
        btn = PushButton(text=_button_text_for(cls.name))
        _style_color_button(btn, hex_color)
        btn.changed.connect(_make_color_picker(cls.name, btn))
        class_color_buttons.append(btn)

    edit_class_color_widget = MagicContainer(
        widgets=class_color_buttons,
        layout="vertical",
    )

    # Connect to labels layer selected_label event to auto-populate object_id and track_id
    # Create a factory to make handlers for each labels layer (supports C0, C1, tracked, etc.)
    def make_update_object_id_handler(layer):
        """Create a handler for a specific labels layer."""

        def _update_object_id_on_select(event=None):
            """Update object_id and track_id fields when a label is selected in napari.

            For segmentation layers: selected_label = object_id, look up track_id
            For tracked layers: selected_label = track_id, look up object_id

            Note: Bidirectional table sync is handled separately in create_full_annotation_interface
            via the sync_table_to_canvas_selection handler connected to labels_layer.events.selected_label.
            This function only updates the annotation widget fields.
            """
            layer_name = getattr(layer, "name", "unknown")
            print(f"[DEBUG] _update_object_id_on_select called for layer: {layer_name}")

            # Check if we're syncing from table to avoid redundant updates
            syncing_flag = getattr(state, "_syncing", None)
            if syncing_flag is not None and syncing_flag[0]:
                print("[DEBUG] Returning early due to syncing flag")
                return

            try:
                selected_label = getattr(layer, "selected_label", None)
                print(f"[DEBUG] selected_label from layer {layer_name} = {selected_label}")
                if selected_label is not None and selected_label > 0:
                    selected_label_int = int(selected_label)

                    # Determine if this is a tracked layer
                    is_tracked_layer = "tracked" in layer_name.lower()

                    # Get current timepoint (0-based viewer, then convert to 1-based for LUT)
                    current_t = 0
                    if viewer.dims.ndim >= 1:
                        current_t = int(viewer.dims.current_step[0])
                        annotation_widget.timepoint.value = current_t
                    storage_timepoint = current_t + 1

                    # Update position from visualization state if available
                    vis_state = getattr(state, "_visualization_state", None)
                    current_pos = ""
                    if vis_state is not None:
                        current_pos = getattr(vis_state, "current_scene_id", "")
                        if hasattr(annotation_widget, "scene_id"):
                            annotation_widget.scene_id.value = current_pos
                        state.current_scene_id = current_pos

                    # Helper function to update track filter field
                    def update_track_filter_field(track_id_value):
                        """Update the track filter field to show the selected track_id."""
                        if vis_state is not None and track_id_value is not None:
                            vis_state.current_selected_track_id = track_id_value
                            # Also update the track filter widget field directly
                            track_filter = getattr(vis_state, "track_filter_widget", None)
                            if track_filter is not None:
                                available_ids = getattr(vis_state, "available_track_ids", [])
                                if track_id_value in available_ids:
                                    try:
                                        track_filter.track_id.value = str(track_id_value)
                                        print(f"[INFO] Updated track filter field to: {track_id_value}")
                                    except Exception as e:
                                        print(f"[DEBUG] Could not update track filter field: {e}")

                    # Update object_id and track_id based on layer type
                    if is_tracked_layer:
                        # Tracked layer: selected_label is track_id
                        track_id_val = selected_label_int
                        annotation_widget.track_id.value = str(track_id_val)
                        state.current_track_id = track_id_val

                        # Update track filter dropdown
                        update_track_filter_field(track_id_val)

                        # Look up corresponding object_id from LUT
                        object_id_val = lookup_object_id(state, current_pos, storage_timepoint, track_id_val)
                        if object_id_val is not None:
                            annotation_widget.object_id.value = str(object_id_val)
                            state.current_object_id = object_id_val
                            print(f"[INFO] Tracked layer: track_id={track_id_val} -> object_id={object_id_val}")
                        else:
                            annotation_widget.object_id.value = ""
                            state.current_object_id = None
                            print(f"[WARN] Tracked layer: track_id={track_id_val}, no object_id mapping found")
                    else:
                        # Segmentation layer: selected_label is object_id
                        object_id_val = selected_label_int
                        annotation_widget.object_id.value = str(object_id_val)
                        state.current_object_id = object_id_val

                        # Look up corresponding track_id from LUT
                        track_id_val = lookup_track_id(state, current_pos, storage_timepoint, object_id_val)
                        if track_id_val is not None:
                            annotation_widget.track_id.value = str(track_id_val)
                            state.current_track_id = track_id_val
                            # Update track filter dropdown
                            update_track_filter_field(track_id_val)
                            print(f"[INFO] Segmentation layer: object_id={object_id_val} -> track_id={track_id_val}")
                        else:
                            annotation_widget.track_id.value = ""
                            state.current_track_id = None
                            if vis_state is not None:
                                vis_state.current_selected_track_id = None
                            print(f"[DEBUG] Segmentation layer: object_id={object_id_val}, no track_id mapping found")

                    # NOTE: intentionally do NOT toggle layer.show_selected_label on
                    # click. Auto-enabling it isolated the clicked mask and hid every
                    # other one, so clicking an unannotated mask (the "no match" sync
                    # path never reset it) left the canvas showing a single label and
                    # the user had to manually toggle "show selected" off before they
                    # could see/pick the next mask. Masks now stay visible and
                    # selectable; isolation stays entirely user-driven.

                    # Check for existing annotation — strict (scene_id,
                    # object_id, timepoint) match. Pass scene_id="" (not
                    # None) so get_annotation takes the exact-key path; the
                    # None fallback would match any scene with the same
                    # (object_id, timepoint) and surface an annotation from
                    # the wrong scene as "this object is already annotated."
                    obj_id_for_lookup = state.current_object_id
                    if obj_id_for_lookup is not None:
                        existing = state.annotation_manager.get_annotation(
                            obj_id_for_lookup,
                            storage_timepoint,
                            scene_id=current_pos if current_pos else "",
                        )
                        if existing:
                            # Don't change selected_class - user controls it via shortcuts/dropdown
                            print(
                                f"[INFO] Selected object {obj_id_for_lookup} from {layer_name} (annotated: {existing})"
                            )
                        else:
                            print(f"[INFO] Selected object {obj_id_for_lookup} from {layer_name} (not annotated)")
            except Exception as e:
                print(f"[ERROR] Error in _update_object_id_on_select: {e}")
                import traceback

                traceback.print_exc()
                logger.debug(f"Error updating object_id: {e}")

        return _update_object_id_on_select

    # Connect to viewer dims to auto-update timepoint when slider changes
    def _update_timepoint_on_slider(event=None):
        """Update timepoint field when the time slider changes."""
        try:
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
                annotation_widget.timepoint.value = current_t
        except Exception as e:
            logger.debug(f"Error updating timepoint: {e}")

    # Try to connect the events to ALL labels layers in the viewer (supports C0, C1, etc.)
    # First, get all Labels layers from the viewer
    import napari

    connected_layers = []
    for layer in viewer.layers:
        if isinstance(layer, napari.layers.Labels):
            try:
                handler = make_update_object_id_handler(layer)
                layer.events.selected_label.connect(handler)
                connected_layers.append(layer.name)
                print(f"[INFO] Connected label selection handler for layer: {layer.name}")
            except Exception as e:
                logger.warning(f"Could not connect label selection handler for {layer.name}: {e}")

    # Store connected layer names in state for reference
    state._connected_labels_layers = connected_layers

    if not connected_layers:
        # Fallback: connect to the passed-in labels_layer
        try:
            handler = make_update_object_id_handler(labels_layer)
            labels_layer.events.selected_label.connect(handler)
            print(f"[INFO] Connected label selection handler (fallback) for: {labels_layer.name}")
        except Exception as e:
            logger.warning(f"Could not connect label selection handler: {e}")
    else:
        print(f"[INFO] Connected label selection handlers for {len(connected_layers)} layers: {connected_layers}")

    try:
        viewer.dims.events.current_step.connect(_update_timepoint_on_slider)
        print("[INFO] Connected timepoint slider handler")
    except Exception as e:
        logger.warning(f"Could not connect timepoint slider handler: {e}")

    # Store widget reference in state for keyboard shortcuts
    state._annotation_widget = annotation_widget

    # Store handler factory for reconnection after scene change
    state._make_update_object_id_handler = make_update_object_id_handler

    return (
        annotation_widget,
        save_widget,
        load_widget,
        append_csv_widget,
        clear_widget,
        bulk_assign_widget,
        edit_class_color_widget,
        state,
    )


def setup_keyboard_shortcuts(
    state: AnnotationState,
    update_summary_func: Callable | None = None,
):
    """
    Set up keyboard shortcuts for rapid annotation.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with viewer and template
    update_summary_func : callable, optional
        Function to update summary display after annotation changes
    """
    if state.viewer is None or state.template is None:
        return

    shortcuts = state.template.shortcuts
    annotation_widget = getattr(state, "_annotation_widget", None)

    for shortcut, class_name in shortcuts.items():
        # Create closure to capture class_name
        def make_handler(cn):
            def handler(viewer):
                if annotation_widget is None:
                    return

                # Always update the class selector dropdown when shortcut is pressed
                try:
                    annotation_widget.selected_class.value = cn
                except Exception as e:
                    logger.debug(f"Could not update class selector: {e}")

                # If an object is selected, also record the annotation
                if annotation_widget.object_id.value:
                    try:
                        obj_id = int(annotation_widget.object_id.value)
                        timepoint = annotation_widget.timepoint.value
                        # Convert from 0-based napari timepoint to 1-based storage timepoint
                        storage_timepoint = timepoint + 1
                        scene_id_widget = getattr(annotation_widget, "scene_id", None)
                        scene_id_value = scene_id_widget.value if scene_id_widget else state.current_scene_id
                        state.annotation_manager.add_annotation(
                            object_id=obj_id,
                            timepoint=storage_timepoint,
                            label=cn,
                            scene_id=scene_id_value,
                            track_id=lookup_track_id(state, scene_id_value, storage_timepoint, obj_id),
                        )
                        print(
                            f"[INFO] Quick annotated {obj_id} at t={storage_timepoint} scene={scene_id_value} as '{cn}'"
                        )
                        # Update summary display
                        if update_summary_func:
                            update_summary_func()
                    except ValueError:
                        pass
                else:
                    print(f"[INFO] Class set to '{cn}' (no object selected)")

            return handler

        try:
            state.viewer.bind_key(shortcut, single_shot(make_handler(class_name)), overwrite=True)
            logger.debug(f"Bound key '{shortcut}' to class '{class_name}'")
        except Exception as e:
            logger.warning(f"Could not bind key '{shortcut}': {e}")


def create_predictions_viewer_widget(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    predictions_df: Any,  # pandas DataFrame
    state: AnnotationState,
) -> Any:
    """
    Create a widget for viewing predicted cell classes with colors.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer to color
    predictions_df : DataFrame
        Predictions DataFrame with columns: object_id, timepoint, predicted_class
    state : AnnotationState
        Annotation state for accessing class colors

    Returns
    -------
    widget : Container
        Widget container with predictions controls
    """

    import numpy as np
    from magicgui.widgets import CheckBox, Container, FloatSpinBox, Label, LineEdit, PushButton, SpinBox, Table

    # Store predictions in state for later access
    state._predictions_df = predictions_df

    # Store initial labels_layer on state if not already set (survives scene changes)
    if not hasattr(state, "labels_layer") or state.labels_layer is None:
        state.labels_layer = labels_layer

    def _get_labels_layer():
        """Get current labels layer (survives scene changes via state)."""
        return getattr(state, "labels_layer", labels_layer)

    def _get_current_scene_id():
        """Get current scene_id from state."""
        return getattr(state, "current_scene_id", None) or ""

    # Get unique predicted classes
    pred_classes = predictions_df["predicted_class"].unique().tolist()
    n_predictions = len(predictions_df)

    # Create info label
    info_label = Label(value=f"Loaded {n_predictions} predictions, {len(pred_classes)} classes")

    # Create class distribution label
    class_dist = predictions_df["predicted_class"].value_counts().to_dict()
    dist_parts = [f"{cls}: {count}" for cls, count in sorted(class_dist.items())]
    dist_label = Label(value=f"Classes: {' | '.join(dist_parts)}")

    # Check if scene_id column exists
    has_scene_id = "scene_id" in predictions_df.columns

    # Pre-sort predictions so the default table order is (scene_id,
    # object_id, timepoint). Qt's stable sort then keeps within-scene rows in
    # object_id/timepoint order when the user clicks the Scene ID header.
    _presort_cols = []
    if has_scene_id:
        _presort_cols.append("scene_id")
    _presort_cols += [c for c in ("object_id", "timepoint") if c in predictions_df.columns]
    if _presort_cols:
        predictions_df = predictions_df.sort_values(_presort_cols, kind="stable").reset_index(drop=True)

    # Create predictions table - include scene_id if available
    table_data = {
        "Object ID": predictions_df["object_id"].astype(str).tolist(),
        "Timepoint": predictions_df["timepoint"].astype(str).tolist(),
        "Predicted Class": predictions_df["predicted_class"].tolist(),
        "Confidence": [f"{c:.2f}" for c in predictions_df["confidence"].tolist()],
    }
    if has_scene_id:
        table_data["Scene ID"] = predictions_df["scene_id"].astype(str).tolist()
        # Reorder to put Scene ID first
        table_data = {
            "Scene ID": table_data["Scene ID"],
            "Object ID": table_data["Object ID"],
            "Timepoint": table_data["Timepoint"],
            "Predicted Class": table_data["Predicted Class"],
            "Confidence": table_data["Confidence"],
        }
    pred_table = Table(value=table_data)

    # Sort state and the last frame handed to the table, so a header click can
    # re-sort the data and rebuild. See _on_pred_header_clicked.
    _pred_sort_state: dict[str, Any] = {"column": None, "ascending": True}
    # Seeded with the frame the table was just built from. Left empty, a header
    # click on a freshly opened panel — before any filter button has been
    # pressed — would find no view to re-sort and silently do nothing.
    _last_pred_view: list[Any] = [predictions_df, f"({n_predictions} total)"]

    def _on_pred_header_clicked(col_index: int) -> None:
        """Re-sort the predictions data on a header click.

        Data-side, exactly like the annotation summary table — see
        configure_predictions_table for why a proxy model is not an option.
        """
        try:
            name = header_label(pred_table.native.model(), col_index)
            if not name:
                return
            if _pred_sort_state["column"] == name:
                _pred_sort_state["ascending"] = not _pred_sort_state["ascending"]
            else:
                _pred_sort_state["column"] = name
                _pred_sort_state["ascending"] = True
            frame, label_text = _last_pred_view
            if frame is None:
                return
            _filter_predictions_to_table(frame, label_text)
            # Qt's own sorting is off, so nothing moves the header arrow for
            # us; without this it stays wherever it was last painted and
            # points at the wrong column.
            from qtpy.QtCore import Qt

            header = pred_table.native.horizontalHeader()
            if header is not None:
                header.setSortIndicator(
                    col_index,
                    Qt.SortOrder.AscendingOrder if _pred_sort_state["ascending"] else Qt.SortOrder.DescendingOrder,
                )
        except Exception as exc:
            logger.debug(f"Could not sort predictions table: {exc}")

    try:
        configure_predictions_table(pred_table.native, _on_pred_header_clicked)
    except Exception as e:
        logger.debug(f"Could not configure predictions table: {e}")

    # Create checkbox for enabling/disabling prediction coloring
    color_by_prediction_checkbox = CheckBox(value=False, text="Color cells by prediction")

    # Store reference to original colormap
    _original_colormap = [None]
    # Track whether we're showing selected rows only
    _showing_selected_rows = [False]

    def get_class_colors():
        """Get class-to-color mapping from state or defaults."""
        colors = {}

        def hex_to_rgba(hex_color):
            hex_color = hex_color.lstrip("#")
            try:
                r = int(hex_color[0:2], 16) / 255.0
                g = int(hex_color[2:4], 16) / 255.0
                b = int(hex_color[4:6], 16) / 255.0
                return (r, g, b, 1.0)
            except (ValueError, IndexError):
                return None

        # Use colors from state (same as annotation colors)
        state_colors = getattr(state, "_class_colors", {})
        for class_name, hex_color in state_colors.items():
            rgba = hex_to_rgba(hex_color)
            if rgba:
                colors[class_name] = rgba

        # Add default colors for any missing classes
        default_palette = [
            (1.0, 0.0, 0.0, 1.0),  # Red
            (0.0, 1.0, 0.0, 1.0),  # Green
            (0.0, 0.0, 1.0, 1.0),  # Blue
            (1.0, 1.0, 0.0, 1.0),  # Yellow
            (1.0, 0.0, 1.0, 1.0),  # Magenta
            (0.0, 1.0, 1.0, 1.0),  # Cyan
            (1.0, 0.5, 0.0, 1.0),  # Orange
            (0.5, 0.0, 1.0, 1.0),  # Purple
            (0.5, 0.5, 0.5, 1.0),  # Gray
        ]
        for i, cls in enumerate(pred_classes):
            if cls not in colors:
                colors[cls] = default_palette[i % len(default_palette)]

        return colors

    # Set while WE are writing to a Labels layer, so those writes are not read
    # back as a user click. See _painting_layers.
    _pred_syncing = [False]

    @contextmanager
    def _painting_layers():
        """Hold both panels' canvas handlers off while we write to a layer.

        Assigning ``layer.colormap`` and especially ``layer.selected_label``
        re-emits ``events.selected_label``, which BOTH panels listen to. Each
        then selects a table row, which re-runs that table's row handler, which
        paints again. The loop re-applied the colormap hundreds of times per
        click and kept re-asserting a stale object over the one actually
        clicked (object 589 in the reported log).

        The guard covers the writes only — not a whole handler — so a genuine
        mask click still reaches both panels.
        """
        held_pred = not _pred_syncing[0]
        guard = getattr(state, "_syncing", None)
        held_anno = guard is not None and not guard[0]
        if held_pred:
            _pred_syncing[0] = True
        if held_anno:
            guard[0] = True
        try:
            yield
        finally:
            if held_pred:
                _pred_syncing[0] = False
            if held_anno:
                guard[0] = False

    # Published so the annotation panel's layer writes hold BOTH flags too.
    # Its own `_syncing` does not reach this panel's canvas handler, so an
    # annotation repaint leaked in here as a click and came straight back.
    state._painting_layers = _painting_layers

    def _all_labels_layers():
        """Every Labels layer, primary first — cell AND nuclei, like the summary."""
        import napari as _napari

        found = [ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)]
        return ordered_labels_layers(found, _get_labels_layer())

    def _paint_labels_layers(color_map, secondary_default) -> bool:
        """Paint ``color_map`` on the primary layer and on every other Labels layer.

        Cell and nuclei masks share object ids, so the same per-label colours
        give each nucleus its cell's predicted class. Painting the primary
        alone left the nuclei layer at its own colours while the annotation
        summary coloured both. Secondaries get ``secondary_default`` for
        unlisted labels and stash their original on the layer
        (``_bfs2_original_colormap``), the convention the summary restores from.

        Returns True if the primary layer took the colormap.
        """
        from napari.utils.colormaps import DirectLabelColormap

        primary = _get_labels_layer()
        secondary_map = dict(color_map)
        secondary_map[None] = np.array(secondary_default, dtype=np.float32)
        primary_applied = False
        with _painting_layers():
            for layer in _all_labels_layers():
                is_primary = layer is primary
                if not is_primary and getattr(layer, "_bfs2_original_colormap", None) is None:
                    layer._bfs2_original_colormap = layer.colormap
                target_map = color_map if is_primary else secondary_map
                try:
                    new_colormap = DirectLabelColormap(color_dict=target_map)
                    # A fresh colormap starts with use_selection=False, and the
                    # layer's colormap setter does not carry show_selected_label
                    # over, so the 3D isolation set just before would be lost.
                    new_colormap.use_selection = bool(getattr(layer, "show_selected_label", False))
                    new_colormap.selection = int(getattr(layer, "selected_label", 0) or 0)
                    layer.colormap = new_colormap
                except Exception as cmap_err:
                    print(f"[DEBUG] DirectLabelColormap failed on {layer.name}: {cmap_err}")
                    # Fallback for older napari where DirectLabelColormap
                    # signature / acceptance differs — setting the .color
                    # property with the same dict still works.
                    try:
                        layer.color = target_map
                    except Exception as color_err:
                        print(f"[WARN] Prediction colour fallback failed on {layer.name}: {color_err}")
                        continue
                primary_applied = primary_applied or is_primary
                # Force a repaint so the colormap takes effect without a
                # manual canvas interaction.
                try:
                    layer.refresh()
                except Exception as refresh_err:
                    logger.debug(f"refresh() failed on {layer.name}: {refresh_err}")
        return primary_applied

    def apply_prediction_colors():
        """Apply prediction-based coloring to every labels layer."""
        current_ll = _get_labels_layer()
        if current_ll is None:
            return

        try:
            # Turn OFF napari's "show only selected label" mode. A previous
            # mask click may have left it on, which limits rendering to a
            # single object — making every other cell's prediction color
            # invisible no matter what the colormap says. We want ALL
            # predicted cells (and the opaque-gray unpredicted ones) to
            # render when the user asks for prediction coloring.
            try:
                # Colour-by-class shows the WHOLE field, so isolation must come
                # off everywhere. Only the primary was reset here, so after a 3D
                # row click (which isolates both layers) the nuclei layer stayed
                # isolated and the colour-all view was one nucleus.
                import napari as _napari

                _all_labels = [ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)]
                with _painting_layers():
                    apply_show_selected(_all_labels, False)
            except Exception as ssl_err:
                logger.debug(f"Could not disable show_selected_label: {ssl_err}")

            # Store original colormap if not already stored
            if _original_colormap[0] is None:
                _original_colormap[0] = current_ll.colormap

            # Get current timepoint
            current_t = 0
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
            # Convert to 1-based storage timepoint
            storage_t = current_t + 1

            # Get class colors
            class_colors = get_class_colors()

            # Build color map for all predictions at current timepoint and scene
            color_map = {}

            # Filter predictions for current timepoint
            filtered = predictions_df[predictions_df["timepoint"] == storage_t]

            # Also filter by scene_id if available
            current_scene = _get_current_scene_id()
            if has_scene_id and current_scene:
                scene_col = predictions_df["scene_id"].astype(str)
                filtered = filtered[scene_col.loc[filtered.index] == str(current_scene)]

            for _, row in filtered.iterrows():
                object_id = int(row["object_id"])
                pred_class = row["predicted_class"]
                color = class_colors.get(pred_class, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                color_map[object_id] = np.array(color, dtype=np.float32)

            # Default color for labels NOT in predictions_df. Previously this
            # was alpha 0.3 semi-transparent gray — which is nearly invisible
            # on napari's dark canvas, so unpredicted cells looked like they
            # were "missing." Use a flat opaque mid-gray so the user can
            # still see the mask outline of cells the classifier didn't
            # label (typically "uncertain" rows that were filtered out) and
            # distinguish them from classified cells at a glance.
            unpredicted = (0.45, 0.45, 0.45, 0.85)
            color_map[None] = np.array(unpredicted, dtype=np.float32)

            scene_info = f", scene={current_scene}" if has_scene_id and current_scene else ""
            print(
                f"[INFO] Applying prediction colors for {len(color_map) - 1} "
                f"classified objects at t={storage_t}{scene_info}"
            )

            if _paint_labels_layers(color_map, unpredicted):
                print(f"[INFO] Applied prediction coloring for {len(filtered)} cells at t={storage_t}{scene_info}")

        except Exception as e:
            print(f"[ERROR] Failed to apply prediction colors: {e}")
            import traceback

            traceback.print_exc()

    def restore_original_colors():
        """Restore the original colormaps, nuclei layer included."""
        try:
            current_ll = _get_labels_layer()
            if _original_colormap[0] is not None and current_ll is not None:
                with _painting_layers():
                    current_ll.colormap = _original_colormap[0]
                print("[INFO] Restored original colors")
            for layer in _all_labels_layers():
                original = getattr(layer, "_bfs2_original_colormap", None)
                if layer is current_ll or original is None:
                    continue
                with _painting_layers():
                    layer.colormap = original
                layer._bfs2_original_colormap = None
        except Exception as e:
            print(f"[WARN] Could not restore original colormap: {e}")

    def on_checkbox_changed(value):
        """Handle checkbox state change."""
        # Expose the active state so other widgets (notably the annotation
        # summary's canvas-click handler) can tell whether a prediction
        # colormap is currently painted on the layer — without this, its
        # "restore original colormap when a mask has no annotation" branch
        # was reverting the prediction colors the user just asked for.
        state._prediction_coloring_active = bool(value)
        if value:
            apply_prediction_colors()
        else:
            restore_original_colors()

    # Seed the state flag in case other code reads it before the checkbox
    # ever changes.
    state._prediction_coloring_active = bool(color_by_prediction_checkbox.value)
    # Also let outside callers re-apply prediction colors without having to
    # reach into this closure.
    state._apply_prediction_colors = apply_prediction_colors

    color_by_prediction_checkbox.changed.connect(on_checkbox_changed)

    # Update colors when timepoint changes (if checkbox is enabled).
    # dims.events.current_step fires for *every* axis change (T, Z, Y, X),
    # not just T. Re-running apply_prediction_colors on Z/Y/X changes both
    # wastes work and — because setting layer.colormap to a new
    # DirectLabelColormap can re-emit selected_label — kicks the annotation
    # summary sync handler, which selects the first annotation row and
    # yanks the user out of their Z review. Gate the callback to T-only.
    _last_t: list[int | None] = [None]
    try:
        if viewer.dims.ndim >= 1:
            _last_t[0] = int(viewer.dims.current_step[0])
    except Exception:
        pass

    def on_timepoint_changed(event=None):
        try:
            current_t = int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None
        except Exception:
            return
        if current_t == _last_t[0]:
            return  # Z/Y/X changed (or no change at all) — don't rebuild colormap
        _last_t[0] = current_t
        if color_by_prediction_checkbox.value:
            apply_prediction_colors()

    try:
        viewer.dims.events.current_step.connect(on_timepoint_changed)
    except Exception as e:
        logger.debug(f"Could not connect timepoint change handler: {e}")

    def _filter_predictions_to_table(filtered, label_text):
        """Update the predictions table with filtered data."""
        # Remember the unsorted frame so a header click can re-sort it.
        _last_pred_view[0] = filtered
        _last_pred_view[1] = label_text
        # Pre-sort so the default order groups by (scene_id, object_id,
        # timepoint). A stable user sort on top of this keeps within-group
        # rows in that order instead of arbitrary dataframe order.
        if len(filtered) > 0:
            sort_cols = []
            if has_scene_id and "scene_id" in filtered.columns:
                sort_cols.append("scene_id")
            sort_cols += [c for c in ("object_id", "timepoint") if c in filtered.columns]
            if sort_cols:
                filtered = filtered.sort_values(sort_cols, kind="stable")
            sort_column = _PRED_COLUMN_TO_FRAME.get(str(_pred_sort_state["column"] or ""))
            if sort_column and sort_column in filtered.columns:
                filtered = filtered.sort_values(
                    sort_column, ascending=bool(_pred_sort_state["ascending"]), kind="stable"
                )

        if len(filtered) == 0:
            info_label.value = f"No predictions {label_text}"
            empty_data = {
                "Object ID": [],
                "Timepoint": [],
                "Predicted Class": [],
                "Confidence": [],
            }
            if has_scene_id:
                empty_data = {"Scene ID": [], **empty_data}
            pred_table.value = empty_data
        else:
            info_label.value = f"{len(filtered)} predictions {label_text}"
            new_data = {
                "Object ID": filtered["object_id"].astype(str).tolist(),
                "Timepoint": filtered["timepoint"].astype(str).tolist(),
                "Predicted Class": filtered["predicted_class"].tolist(),
                "Confidence": [f"{c:.2f}" for c in filtered["confidence"].tolist()],
            }
            if has_scene_id:
                new_data = {"Scene ID": filtered["scene_id"].astype(str).tolist(), **new_data}
            pred_table.value = new_data
        # magicgui rebuilds the table items on every .value set; re-assert the
        # styling so the selected row stays visible after a filter update.
        _apply_selected_row_highlight(pred_table.native)

    # Create button to show all predictions at current timepoint
    show_current_btn = PushButton(text="Show Current Timepoint")

    def show_current_timepoint():
        """Filter table to show only predictions at current timepoint."""
        current_t = 0
        if viewer.dims.ndim >= 1:
            current_t = int(viewer.dims.current_step[0])
        storage_t = current_t + 1

        filtered = predictions_df[predictions_df["timepoint"] == storage_t]
        _filter_predictions_to_table(filtered, f"at t={storage_t}")

    show_current_btn.changed.connect(show_current_timepoint)

    # Create button to show all predictions at current scene
    show_current_scene_btn = PushButton(text="Show Current Scene")

    def show_current_scene():
        """Filter table to show only predictions at current scene."""
        current_scene = _get_current_scene_id()
        if not has_scene_id or not current_scene:
            info_label.value = "No scene_id column in predictions or no scene loaded"
            return

        scene_col = predictions_df["scene_id"].astype(str)
        filtered = predictions_df[scene_col == str(current_scene)]
        _filter_predictions_to_table(filtered, f"for scene={current_scene}")

    show_current_scene_btn.changed.connect(show_current_scene)

    def highlight_selected_predictions(selected_object_ids, class_labels):
        """Highlight selected predictions — a direct port of
        highlight_selected_objects from the annotation-summary side so both
        tables paint masks identically.
        """
        import numpy as np

        current_ll = _get_labels_layer()
        if current_ll is None or not selected_object_ids:
            print(
                f"[DEBUG] highlight_selected_predictions: skipping "
                f"(layer={current_ll}, n_ids={len(selected_object_ids)})"
            )
            return

        try:
            # napari's "show selected label only" mode hides every other
            # mask. If a previous mask click turned it on, nothing we do to
            # the colormap will be visible. Force it off so the full set of
            # masks renders.
            try:
                import napari as _napari

                _all_labels = [ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)]
                with _painting_layers():
                    apply_show_selected(_all_labels, show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", 2)))
            except Exception as ssl_err:
                logger.debug(f"Could not set show_selected_label: {ssl_err}")

            class_colors = get_class_colors()

            color_map = {}
            for obj_id, class_label in zip(selected_object_ids, class_labels, strict=False):
                color = class_colors.get(class_label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                color_map[int(obj_id)] = np.array(color, dtype=np.float32)
            color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

            if _original_colormap[0] is None:
                _original_colormap[0] = current_ll.colormap

            if _paint_labels_layers(color_map, _UNSELECTED_RGBA_SECONDARY):
                _showing_selected_rows[0] = True
                print(f"[INFO] Predictions: applied DirectLabelColormap with {len(color_map) - 1} colors + default")

            with _painting_layers():
                # Inside the guard: this is the write that re-emits
                # events.selected_label and drove the feedback loop. Applied to
                # EVERY Labels layer — in 3D each draws only its own selected
                # label, so leaving the nuclei layer at its default renders a
                # different cell's nucleus beside the selected one.
                if selected_object_ids:
                    import napari as _napari

                    _labels = [ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)]
                    apply_selected_label(ordered_labels_layers(_labels, current_ll), int(selected_object_ids[0]))

            # Force a refresh so the new colormap actually repaints. Without
            # this the layer sometimes holds the previous colormap on screen
            # until the user interacts with the canvas.
            try:
                current_ll.refresh()
            except Exception as refresh_err:
                logger.debug(f"labels_layer.refresh() failed: {refresh_err}")

        except Exception as e:
            print(f"[WARN] Could not highlight selected predictions: {e}")
            import traceback

            traceback.print_exc()

    def _switch_predictions_scene(
        target_scene: str,
        selected_object_ids: list,
        selected_class_labels: list,
        first_timepoint,
    ) -> bool:
        """Trigger a scene switch, then finish prediction navigation after load.

        Returns True if a scene switch was queued (caller should return), or
        False if no scene selector is registered on visualization_state.
        """
        vis_state = getattr(state, "_visualization_state", None)
        if vis_state is None:
            print("[WARN] Predictions: no visualization_state; cannot switch scene")
            return False
        selector = getattr(vis_state, "position_selector_widget", None)
        if selector is None:
            print("[WARN] Predictions: no position_selector_widget; cannot switch scene")
            return False

        def _finish(loaded_scene_id: str):
            if str(loaded_scene_id) != target_scene:
                return
            try:
                vis_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass
            # Set timepoint in new scene.
            try:
                if first_timepoint is not None and viewer.dims.ndim >= 1:
                    viewer.dims.set_current_step(axis=0, value=int(first_timepoint) - 1)
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Predictions: could not set timepoint after scene switch: {exc}")
            # Highlight selected objects on the new scene's labels layer.
            try:
                highlight_selected_predictions(selected_object_ids, selected_class_labels)
            except Exception as exc:
                print(f"[WARN] Predictions: could not highlight after scene switch: {exc}")
            # Mirror into the annotation summary here too. The caller returned
            # as soon as the switch was queued, so it never reached the
            # mirroring at the end of the row handler and the summary stayed
            # on whatever the previous scene had selected.
            _mirror = getattr(state, "_select_summary_row", None)
            if _mirror is not None and selected_object_ids:
                try:
                    with _painting_layers():
                        _mirror(target_scene, selected_object_ids[0], first_timepoint, navigate=False)
                except Exception as exc:
                    print(f"[WARN] Predictions: could not mirror into the summary after scene switch: {exc}")

        vis_state.on_scene_loaded_callbacks.append(_finish)
        try:
            selector(scene_id=target_scene)
            print(f"[INFO] Predictions: scene-switch requested to {target_scene}")
            return True
        except Exception as exc:
            print(f"[ERROR] Predictions: failed to trigger scene switch: {exc}")
            try:
                vis_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass
            return False

    # Set while another panel is mirroring its selection into this table.
    # Distinct from _painting_layers: the canvas sync's selectRow *should*
    # still run the row handler (that is what paints a mask click), but a
    # mirrored selection must not, or the two panels drive each other in a
    # loop and the second paint fights the first.
    _mirroring = [False]

    # Handle table row click to navigate to cell and highlight selected
    def on_table_selection_changed():
        """Navigate to selected prediction and highlight only selected objects."""
        if _mirroring[0]:
            return
        # No blanket stand-down of the annotation panel here. _painting_layers
        # guards the layer writes that used to leak into it, so a genuine mask
        # click still reaches BOTH panels and an object present in both tables
        # highlights in both.
        try:
            _on_table_selection_changed_inner()
        except Exception as e:
            print(f"[ERROR] Failed to handle prediction selection: {e}")
            import traceback

            traceback.print_exc()

    def _on_table_selection_changed_inner():
        native = pred_table.native
        selection_model = native.selectionModel()
        if selection_model is None:
            return

        # Get unique rows from all selected indexes (more reliable method)
        all_selected = selection_model.selectedIndexes()
        if all_selected:
            selected_rows = sorted({idx.row() for idx in all_selected})
        else:
            # No selection - if we were showing selected rows, restore based on checkbox state
            if _showing_selected_rows[0]:
                _showing_selected_rows[0] = False
                if color_by_prediction_checkbox.value:
                    apply_prediction_colors()
                else:
                    restore_original_colors()
            return

        # Read data from the view model (respects sort order via proxy model)
        # When sorting is active, visual row indices differ from source data indices
        model = native.model()

        # Find column indices by header name
        col_count = model.columnCount()
        col_names = {}
        for c in range(col_count):
            name = header_label(model, c)
            if name is not None:
                col_names[str(name)] = c

        obj_col = col_names.get("Object ID")
        tp_col = col_names.get("Timepoint")
        cls_col = col_names.get("Predicted Class")
        scene_col = col_names.get("Scene ID")

        if obj_col is None or tp_col is None or cls_col is None:
            # Fallback: assume standard column order
            obj_col, tp_col, cls_col = 0, 1, col_count - 2

        # Collect each selected row's full identity up front. The label
        # layer renders one (scene, timepoint) at a time, and the
        # DirectLabelColormap is a flat {label_value -> color} mapping —
        # so a select-all that spans multiple scenes or timepoints will
        # paint the current-scene's masks with the wrong class (the last
        # row with that object_id wins), and any current-scene object_id
        # that also exists in another scene may get silently replaced.
        # Keeping per-row (scene, timepoint) lets us filter below.
        row_records: list[tuple[int, int, str, str]] = []  # (obj, t, scene, class)
        for row_idx in selected_rows:
            try:
                object_id = int(model.data(model.index(row_idx, obj_col)))
                timepoint = int(model.data(model.index(row_idx, tp_col)))
                pred_class = str(model.data(model.index(row_idx, cls_col)))
                row_scene = ""
                if scene_col is not None:
                    row_scene = str(model.data(model.index(row_idx, scene_col)) or "")
                row_records.append((object_id, timepoint, row_scene, pred_class))
            except (ValueError, TypeError, IndexError):
                continue

        if not row_records:
            return

        current_scene = str(_get_current_scene_id() or "")

        # Decision table (mirrors the annotation-summary handler):
        # * Single row → navigation click; switch scene if needed.
        # * Multi-row → stay put, keep only rows that match
        #   (scene_id, timepoint, object_id) coherent with what the
        #   viewer is actually showing.
        is_single_selection = len(row_records) == 1

        if is_single_selection:
            relevant = row_records
            target_scene = row_records[0][2]
            if target_scene and current_scene and target_scene != current_scene:
                if _switch_predictions_scene(
                    target_scene=target_scene,
                    selected_object_ids=[row_records[0][0]],
                    selected_class_labels=[row_records[0][3]],
                    first_timepoint=row_records[0][1],
                ):
                    return
        else:
            # Multi-select: filter to rows whose scene matches the
            # currently-loaded scene (if a scene column exists). Do NOT
            # additionally filter by timepoint — the user wants to paint
            # every selected row's class color, and they can scroll the
            # T slider to see cells at other timepoints. Mirrors the
            # annotation-summary multi-select behavior.
            if scene_col is None:
                scene_filtered = row_records
            else:
                scene_filtered = [r for r in row_records if r[2] == current_scene]
            if not scene_filtered:
                print(
                    f"[INFO] Predictions select-all: {len(row_records)} rows selected, "
                    f"none match current scene={current_scene!r}; skipping highlight"
                )
                return
            relevant = scene_filtered
            dropped = len(row_records) - len(relevant)
            if dropped:
                print(
                    f"[INFO] Predictions select: coloring {len(relevant)} current-scene "
                    f"rows (dropped {dropped} from other scenes)"
                )

        selected_object_ids = [r[0] for r in relevant]
        selected_class_labels = [r[3] for r in relevant]
        first_timepoint = relevant[0][1]

        print(f"[INFO] Predictions: {len(selected_object_ids)} objects to highlight")

        # Navigate to first selected timepoint (convert 1-based to 0-based).
        # For multi-select we've already filtered to the current timepoint,
        # so this is effectively a no-op then; for single-select it's the
        # expected navigation.
        if first_timepoint is not None and viewer.dims.ndim >= 1:
            viewer_t = first_timepoint - 1
            # Guarded like the layer writes: a dims change fires
            # events.current_step, and the annotation panel recolours on it —
            # which would repaint over the prediction colours we are about to
            # apply. This is what the old whole-handler stand-down covered.
            with _painting_layers():
                viewer.dims.set_current_step(axis=0, value=viewer_t)

        # Navigate to Z plane of the selected object (best-effort).
        if selected_object_ids:
            try:
                data = _get_labels_layer().data
                viewer_t_z = first_timepoint - 1 if first_timepoint is not None else 0
                if labels_z_axis(getattr(data, "ndim", 0)) is None:
                    # Same trap as the annotation path: for (T, Y, X) the
                    # whole array was treated as a Z volume, so the
                    # "centre" was a timepoint index and writing it to
                    # axis 1 moved the canvas along Y.
                    raise ValueError(f"no Z axis in labels data with ndim={getattr(data, 'ndim', 0)}")
                # Use the annotation panel's cached per-volume lookup when
                # it is available: this used to recompute `vol == id` and a
                # center_of_mass over the whole volume on EVERY row click,
                # ~800 ms on a 305x1400x1400 mask. One find_objects pass
                # serves every object in the volume.
                _shared_z = getattr(state, "_nav_z_center", None)
                z_center = None
                if _shared_z is not None:
                    z_center = _shared_z(_get_labels_layer(), viewer_t_z, int(selected_object_ids[0]))
                if z_center is None:
                    vol = data[viewer_t_z]
                    if hasattr(vol, "compute"):
                        vol = vol.compute()
                    mask = vol == selected_object_ids[0]
                    if mask.any():
                        from scipy import ndimage

                        z_center = ndimage.center_of_mass(mask)[0]
                if z_center is not None:
                    with _painting_layers():
                        viewer.dims.set_current_step(axis=1, value=int(round(z_center)))
            except Exception:
                pass  # Z navigation is best-effort

        # Highlight only selected objects with class colors
        highlight_selected_predictions(selected_object_ids, selected_class_labels)

        # Mirror into the annotation summary. This direction never worked: the
        # annotation panel learned about a prediction click only through the
        # `selected_label` write, and that write is guarded now, so it has to
        # be explicit. navigate=False because Z was handled above.
        # Single-row only: the summary mirrors one object, and when that object
        # is annotated it highlights it and mirrors it straight back here —
        # clearing a select-all down to its first row and repainting over the
        # class colours just applied.
        _mirror = getattr(state, "_select_summary_row", None)
        if _mirror is not None and selected_object_ids and is_single_selection:
            try:
                with _painting_layers():
                    _mirror(current_scene, selected_object_ids[0], first_timepoint, navigate=False)
            except Exception as mirror_err:
                print(f"[WARN] Could not mirror selection into the annotation summary: {mirror_err}")
        elif not is_single_selection:
            # Clear the summary instead, as its own no-match path does, so it
            # does not keep showing an object outside this selection.
            _summary_native = getattr(state, "_annotations_table_native", None)
            if _summary_native is not None:
                state._pending_row_selection = None
                state._protected_row = None
                _forget = getattr(state, "_forget_highlight", None)
                if _forget is not None:
                    _forget()
                with _painting_layers():
                    _summary_native.clearSelection()

    # Store the selection handler in state so it can be connected after widget is docked
    # This mirrors how the annotation summary table works - connection happens in create_full_annotation_interface
    state._predictions_selection_handler = on_table_selection_changed
    state._predictions_table = pred_table

    def _select_prediction_rows(object_ids, storage_timepoint, scene_id) -> bool:
        """Mirror another panel's selection into this table.

        Explicit, not event-driven. The reverse direction used to work only
        because the annotation panel's `selected_label` write leaked through
        `events.selected_label` into this panel's canvas sync — the same
        leakage that produced the feedback storm, and it did not work at all
        the other way once those writes were guarded.

        The previous selection is cleared first, so the two tables cannot end
        up showing different objects (a stale row 471 highlighted next to the
        461 just clicked).
        """
        try:
            native = pred_table.native
            rows = prediction_rows_for_objects(native.model(), object_ids, storage_timepoint, scene_id)
            # Held so this selection does not re-run our own row handler,
            # which would re-paint and drive the other panel straight back.
            _mirroring[0] = True
            try:
                native.clearSelection()
                for row in rows:
                    native.selectRow(row)
                if rows:
                    native.scrollTo(native.model().index(rows[0], 0))
            finally:
                _mirroring[0] = False
            print(f"[INFO] Predictions table mirrored {len(rows)} row(s) for objects {sorted(set(object_ids))}")
            return bool(rows)
        except Exception as exc:
            print(f"[WARN] Could not mirror selection into the predictions table: {exc}")
            return False

    state._select_prediction_rows = _select_prediction_rows

    def _on_predictions_scene_changed():
        """Reset prediction coloring state after scene change."""
        _original_colormap[0] = None
        _showing_selected_rows[0] = False
        if color_by_prediction_checkbox.value:
            apply_prediction_colors()

    state._on_predictions_scene_changed = _on_predictions_scene_changed

    # --------------------------------------------------------------------
    # Canvas Selection (labels_layer.selected_label) -> Predictions Table Row
    # When the user clicks a mask, highlight the matching predictions row.
    # Must match on (scene_id, timepoint, object_id) so a click in scene B
    # doesn't select a row that belongs to a different scene with the same
    # (object_id, timepoint) pair.
    # --------------------------------------------------------------------
    def make_sync_predictions_to_canvas_handler(layer):
        """Create a canvas->predictions-row sync handler for a labels layer."""

        def sync_predictions_to_canvas_selection(event=None):
            if _pred_syncing[0]:
                return
            try:
                selected_id = layer.selected_label
                if selected_id is None or selected_id <= 0:
                    return

                native = pred_table.native
                model = native.model()
                if model is None:
                    return

                # Resolve column indices by header name (respects sort/filter
                # via the proxy model).
                col_count = model.columnCount()
                col_names = {}
                for c in range(col_count):
                    name = header_label(model, c)
                    if name is not None:
                        col_names[str(name)] = c

                obj_col = col_names.get("Object ID")
                tp_col = col_names.get("Timepoint")
                scene_col = col_names.get("Scene ID")
                if obj_col is None or tp_col is None:
                    return

                # Current viewer state to disambiguate rows.
                viewer_t = 0
                if viewer.dims.ndim >= 1:
                    viewer_t = int(viewer.dims.current_step[0])
                storage_t = viewer_t + 1
                current_scene = str(_get_current_scene_id() or "")

                target_row = None
                for row_idx in range(model.rowCount()):
                    try:
                        row_obj = int(model.data(model.index(row_idx, obj_col)))
                        row_t = int(model.data(model.index(row_idx, tp_col)))
                    except (TypeError, ValueError):
                        continue
                    if row_obj != int(selected_id) or row_t != storage_t:
                        continue
                    # STRICT scene match when the predictions carry a scene_id
                    # column. Without this, a prediction from scene B with
                    # the same (object_id, timepoint) as the clicked mask
                    # would get highlighted in scene A's canvas, showing the
                    # wrong predicted class on the user's mask.
                    if scene_col is not None:
                        row_scene = str(model.data(model.index(row_idx, scene_col)) or "")
                        if row_scene != current_scene:
                            continue
                    target_row = row_idx
                    break

                _pred_syncing[0] = True
                try:
                    if target_row is None:
                        # No prediction matches this (scene, t, object) — clear
                        # any stale selection rather than leaving a wrong row
                        # highlighted from a previous scene.
                        native.clearSelection()
                        return
                    native.selectRow(target_row)
                    native.scrollTo(model.index(target_row, 0))
                    print(
                        f"[INFO] Predictions canvas sync: row={target_row} "
                        f"(scene={current_scene}, object={int(selected_id)}, storage_t={storage_t})"
                    )
                finally:
                    _pred_syncing[0] = False
            except Exception as e:
                print(f"[WARN] predictions canvas sync failed: {e}")

        return sync_predictions_to_canvas_selection

    state._make_sync_predictions_to_canvas_handler = make_sync_predictions_to_canvas_handler

    # Create button to clear selection and restore colors
    clear_selection_btn = PushButton(text="Clear Selection")

    def clear_selection():
        """Clear table selection and restore colors based on checkbox state."""
        try:
            native = pred_table.native
            native.clearSelection()
            _showing_selected_rows[0] = False
            # A later 2D/3D switch must not re-isolate what was just cleared.
            _forget = getattr(state, "_forget_highlight", None)
            if _forget is not None:
                _forget()
            if color_by_prediction_checkbox.value:
                apply_prediction_colors()
            else:
                restore_original_colors()
            print("[INFO] Cleared selection")
        except Exception as e:
            print(f"[WARN] Could not clear selection: {e}")

    clear_selection_btn.changed.connect(clear_selection)

    # Build container
    # Export prediction contact sheets. Inputs let the user cap the object count
    # and restrict the predicted-probability range, so low-confidence objects can
    # be pulled out for review and added to the training set. Output subfolder is
    # named after the model. Placed after pred_table so it stays at index 6.
    _vis_state_for_export = getattr(state, "_visualization_state", None)
    try:
        from bfs2.visualization.contact_sheet_app import prediction_set_name

        _default_model = prediction_set_name(state, _vis_state_for_export)
    except Exception as exc:
        logger.debug(f"Could not derive the model name for export: {exc}")
        _default_model = "predictions"
    export_model_name = LineEdit(value=_default_model, label="Model name")
    export_max_count = SpinBox(value=100, min=0, max=1000000, label="Max objects per class")
    export_prob_min = FloatSpinBox(value=0.0, min=0.0, max=1.0, step=0.05, label="Prob min")
    export_prob_max = FloatSpinBox(value=1.0, min=0.0, max=1.0, step=0.05, label="Prob max")
    export_predictions_btn = PushButton(text="Export contact sheets (predictions)")

    def _on_export_predictions():
        from bfs2.visualization import contact_sheet_app

        def done(summary):
            print(
                f"[INFO] Prediction contact sheets: {summary.get('n_objects', 0)} objects, "
                f"{summary.get('n_skipped', 0)} skipped -> {summary.get('version_dir')}"
            )

        print("[INFO] Building prediction contact sheets in the background (this may take a while)...")
        # Widget values and the annotation set are read here, on the napari
        # thread; the export itself runs on its own.
        manager = getattr(state, "annotation_manager", None)
        annotations = manager.get_all_annotations() if manager is not None else None
        kwargs = {
            "prob_min": float(export_prob_min.value),
            "prob_max": float(export_prob_max.value),
            "max_count": int(export_max_count.value),
            "model_name": str(export_model_name.value) or None,
            "annotations": annotations,
        }
        contact_sheet_app.start_export_worker(
            lambda: contact_sheet_app.export_predictions(state, **kwargs),
            export_predictions_btn,
            "Prediction contact-sheet",
            done,
        )

    export_predictions_btn.changed.connect(_on_export_predictions)

    container = Container(
        widgets=[
            info_label,
            dist_label,
            color_by_prediction_checkbox,
            show_current_btn,
            show_current_scene_btn,
            clear_selection_btn,
            pred_table,
            export_model_name,
            export_max_count,
            export_prob_min,
            export_prob_max,
            export_predictions_btn,
        ],
        layout="vertical",
    )  # type: ignore[type-var]

    # Make the container grow vertically with its dock / floating window
    # and give the table a stretch factor so it consumes all remaining
    # vertical space. Without the Expanding vertical sizePolicy, the
    # container stays at its sizeHint and the table cannot grow past
    # ~12 rows no matter how large the user makes the floating panel.
    # We keep horizontal policy at Preferred so floating windows stay
    # draggable (the old Expanding, Expanding caused the QDockWidget to
    # resist user resize before _apply_dock_features was introduced).
    try:
        from qtpy.QtWidgets import QSizePolicy

        container.native.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        layout = container.native.layout()
        if layout is not None:
            # pred_table is the last widget (index 6)
            layout.setStretch(6, 1)
            layout.setContentsMargins(4, 4, 4, 4)
    except Exception as e:
        logger.debug(f"Could not configure predictions container stretch: {e}")

    return container


def create_full_annotation_interface(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    template: Any | None = None,  # AnnotationTemplate
    save_path: str | Path | None = None,
    features_df: Any | None = None,  # pandas DataFrame
    on_annotation_change: Callable | None = None,
    visualization_state: Any | None = None,  # VisualizationState for position tracking
    predictions_df: Any | None = None,  # pandas DataFrame with predictions
) -> tuple[Any, AnnotationState]:
    """
    Create complete annotation interface with viewer integration.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer for annotation
    template : AnnotationTemplate, optional
        Annotation template
    save_path : Path, optional
        Path for saving annotations
    features_df : DataFrame, optional
        Features DataFrame for training
    on_annotation_change : callable, optional
        Callback for annotation changes
    visualization_state : VisualizationState, optional
        Visualization state for tracking current position (scene_id)
    predictions_df : DataFrame, optional
        Predictions DataFrame with columns: object_id, timepoint, predicted_class
        Used for viewing predicted cell classes with class-specific colors

    Returns
    -------
    widget : magicgui widget
        Annotation widget
    state : AnnotationState
        Annotation state manager
    """
    from bfs2.classification.annotations import AnnotationTemplate

    # Use default template if needed
    if template is None:
        template = AnnotationTemplate()

    # Convert save_path to Path
    save_path_obj = Path(save_path) if save_path else None

    # Create widgets first (without summary update function - we'll add it after)
    (
        annotation_widget,
        save_widget,
        load_widget,
        append_csv_widget,
        clear_widget,
        bulk_assign_widget,
        edit_class_color_widget,
        state,
    ) = create_annotation_widgets(
        viewer=viewer,
        labels_layer=labels_layer,
        template=template,
        save_path=save_path_obj,
        on_annotation_change=on_annotation_change,
        update_summary_func=None,  # Will be set below
    )

    # Mutable reference to labels_layer so closures survive scene changes
    _labels_layer_ref = [labels_layer]

    # Store visualization_state reference for position tracking
    state._visualization_state = visualization_state

    summary_widget, _ = create_annotation_summary_widget(state, template)

    # Set up scene_id field update when scene changes in visualization state
    if visualization_state is not None:
        # Track last loaded scene to avoid redundant LUT reloads
        _last_loaded_scene = [None]

        def update_scene_id_field():
            """Update scene_id field from visualization state and load LUT."""
            try:
                current_scene = getattr(visualization_state, "current_scene_id", "")
                if hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = current_scene
                state.current_scene_id = current_scene

                # Load object_id_to_track_id LUT if scene changed. The LUT
                # populates track_id for NEW annotations (via lookup_track_id at
                # the bulk/single/shortcut call sites) AND is back-filled onto
                # existing/loaded annotations in this scene whose track_id is
                # still missing — auto-discovered whenever the record exists.
                if current_scene and current_scene != _last_loaded_scene[0]:
                    # Carry any explicit tracking dir (GUI/CLI override) onto the
                    # annotation state so discover_lut_path can use it.
                    state.tracking_dir = getattr(visualization_state, "tracking_dir", None)
                    mask_dir = getattr(visualization_state, "mask_dir", None)
                    if mask_dir and load_object_id_track_id_lut(Path(mask_dir), current_scene, state):
                        filled = state.annotation_manager.backfill_track_ids(state.object_id_to_track_id_lut)
                        if filled:
                            print(f"[INFO] Back-filled track_id for {filled} annotation(s) in {current_scene}")
                            refresh = getattr(state, "_update_summary", None)
                            if refresh is not None:
                                refresh()
                    _last_loaded_scene[0] = current_scene

                # Repaint annotation-class colors for the new scene if active.
                if getattr(state, "_annotation_coloring_active", False):
                    fn = getattr(state, "_apply_annotation_colors", None)
                    if fn is not None:
                        fn()
            except Exception as e:
                logger.debug(f"Could not update scene_id field or load LUT: {e}")

        # Initial scene_id update and LUT load
        update_scene_id_field()

        # Connect to viewer layer events to detect scene changes
        # The scene_id is updated after loading, so we can check on label selection
        for widget in annotation_widget:
            if hasattr(widget, "name") and widget.name == "object_id":
                # Found the object_id widget - scene updates are handled via state
                break

        # Store update function reference for later use
        state._update_scene_id = update_scene_id_field
    else:
        state._update_scene_id = None

    # Create update function that delegates to the filter-aware refresh set
    # up inside create_annotation_summary_widget. We keep this indirection so
    # every other call site that was wired to update_summary_with_state keeps
    # working (keyboard shortcuts, load/save/clear handlers) and automatically
    # picks up filter state, sorting, and proxy-model reinstallation.
    def update_summary_with_state():
        """Refresh the annotation summary, honoring any active filters."""
        refresh = getattr(state, "_summary_filter_refresh", None)
        if refresh is not None:
            refresh()
        # Repaint masks by annotation class after the table updates (e.g. a new
        # annotation/shortcut/load) so newly-labeled cells recolor immediately.
        if getattr(state, "_annotation_coloring_active", False):
            fn = getattr(state, "_apply_annotation_colors", None)
            if fn is not None:
                fn()

    # Store the update function for use by other widgets
    summary_widget._update_summary = update_summary_with_state
    state._update_summary = update_summary_with_state

    # Populate the summary table with any annotations that were loaded from
    # an existing file (e.g., "Continue existing annotation file" mode).
    # Without this initial call, the table stays empty until a new annotation
    # is added, which hides existing annotations from the user.
    try:
        update_summary_with_state()
    except Exception as e:
        logger.debug(f"Could not populate initial annotation summary: {e}")

    # Monkey-patch annotation_widget.__call__ to invoke update_summary after each action.
    original_annotation_call = annotation_widget.__call__

    def annotation_with_summary(*args, **kwargs):
        result = original_annotation_call(*args, **kwargs)
        update_summary_with_state()
        return result

    annotation_widget.__call__ = annotation_with_summary

    # Monkey-patch load_widget to update summary after loading
    original_load_call = load_widget.__call__

    def load_with_summary(*args, **kwargs):
        result = original_load_call(*args, **kwargs)
        # A loaded file may predate the LUT (or come from bulk-assign) and lack
        # track_ids — back-fill from the current scene's LUT so the Track ID
        # column auto-populates for existing records without re-annotating.
        try:
            lut = getattr(state, "object_id_to_track_id_lut", None)
            if lut and state.annotation_manager is not None:
                state.annotation_manager.backfill_track_ids(lut)
        except Exception as e:
            logger.debug(f"Could not back-fill track_ids after load: {e}")
        update_summary_with_state()
        return result

    load_widget.__call__ = load_with_summary

    # Monkey-patch clear_widget to update summary after clearing
    original_clear_call = clear_widget.__call__

    def clear_with_summary(*args, **kwargs):
        result = original_clear_call(*args, **kwargs)
        update_summary_with_state()
        return result

    clear_widget.__call__ = clear_with_summary

    # Store features if provided
    state.features_df = features_df

    # Setup keyboard shortcuts with the summary update function
    setup_keyboard_shortcuts(state, update_summary_func=update_summary_with_state)

    def _switch_scene_then_navigate(
        target_scene: str,
        selected_object_id,
        selected_timepoint,
    ) -> bool:
        """Trigger a scene switch, then finish navigation once the new scene loads.

        Returns True if a scene switch was queued (caller should return without
        doing any further navigation in the current scene), or False if no
        scene selector is available (caller falls back to local navigation).

        The final navigation (timepoint set + labels_layer.selected_label) is
        deferred to a one-shot callback because position_selector_widget
        rebuilds layers — calling .selected_label on the old layer would
        either be discarded or highlight the wrong cell.
        """
        selector = getattr(visualization_state, "position_selector_widget", None)
        if selector is None:
            print("[WARN] Cannot switch scenes: no position_selector_widget registered on state")
            return False

        def _finish(loaded_scene_id: str):
            # Ignore callbacks for scenes other than the one we requested so a
            # rapid double-click doesn't get its state crossed.
            if str(loaded_scene_id) != target_scene:
                return
            # Remove ourselves from the callback list (one-shot).
            try:
                visualization_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass

            # Set timepoint first so the labels volume for that t is ready.
            try:
                viewer_t = int(selected_timepoint) - 1
                if viewer.dims.ndim >= 1:
                    viewer.dims.set_current_step(axis=0, value=viewer_t)
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Could not set timepoint after scene switch: {exc}")

            # Update annotation widget fields (object_id, timepoint, scene_id).
            try:
                annotation_widget.object_id.value = str(selected_object_id)
            except Exception as exc:
                print(f"[WARN] Could not set object_id after scene switch: {exc}")
            try:
                viewer_timepoint = int(selected_timepoint) - 1
                annotation_widget.timepoint.value = viewer_timepoint
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Could not set timepoint field after scene switch: {exc}")
            try:
                if hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = target_scene
            except (AttributeError, TypeError) as exc:
                print(f"[WARN] Could not set scene_id field after scene switch: {exc}")

            # _labels_layer_ref[0] was updated by the _on_scene_loaded handler
            # registered with visualization_state — use it to highlight the
            # object in the freshly-loaded scene.
            try:
                object_id_int = int(selected_object_id)
                _ll = _labels_layer_ref[0]
                if _ll is not None:
                    _ll.selected_label = object_id_int
                    print(
                        f"[INFO] Scene-switched to {target_scene}, highlighted object {object_id_int} at t={selected_timepoint}"
                    )
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Could not highlight object after scene switch: {exc}")
                object_id_int = None

            # Navigate Z as well. The same-scene path does this in
            # sync_canvas_to_table_selection, but this callback only ever set
            # the timepoint — so a cross-scene click landed on the right cell
            # at the right T and the wrong Z, and the object was usually not
            # in the displayed slice at all.
            _z_ll = _labels_layer_ref[0]
            if object_id_int is not None and _z_ll is not None and viewer.dims.ndim >= 2:
                try:
                    _t_idx = max(0, int(selected_timepoint) - 1)
                    _z = _nav_z_center(_z_ll, _t_idx, object_id_int)
                    if _z is not None:
                        viewer.dims.set_current_step(axis=1, value=int(round(_z)))
                        print(f"[INFO] Scene-switched Z -> {int(round(_z))} for object {object_id_int}")
                except Exception as exc:  # noqa: BLE001 - Z nav is best-effort
                    print(f"[DEBUG] Could not navigate Z after scene switch: {exc}")

            # Re-select the row in the summary table. Without this the row the
            # user clicked comes back unhighlighted and has to be clicked
            # twice: once to load the scene, again to select the cell.
            #
            # Retried at increasing delays rather than scheduled once. The
            # exact point at which the table settles after a scene switch is
            # not something this callback can observe — repopulates can land
            # from the dims change, from annotation colouring, or from the
            # scene-loaded callbacks still running — and a single attempt that
            # lands before the last of them is silently undone. Re-selecting an
            # already-selected row is idempotent, so over-trying is cheap.
            # Record the intent, not just a timer. update_summary re-applies
            # this after every repopulate, which is the only deterministic
            # point — timers alone lose whenever a repopulate lands last.
            # Only arm when there is a real object to return to. Highlighting
            # can fail (bad id, layer gone), and a pending tuple carrying
            # object_id=None protected the table selection for the rest of the
            # session while every retry raised on int(None) — a latched guard
            # suppressing legitimate clears, from a navigation that never
            # happened.
            state._row_selection_settled = False
            # Coerced with the same guard object_id gets above: a blank or
            # non-numeric timepoint would raise here, inside a scene-loaded
            # callback, aborting the rest of the chain — the scene would load
            # and then nothing after this point would run.
            try:
                timepoint_int: int | None = int(selected_timepoint)
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Could not read the timepoint after scene switch: {exc}")
                timepoint_int = None
            if object_id_int is not None and timepoint_int is not None:
                state._pending_row_selection = (target_scene, object_id_int, timepoint_int)
                # Arm the protection now, not once the row is applied. The
                # secondary layer's default selected_label lands in between.
                state._protected_row = (target_scene, int(object_id_int), timepoint_int)
            else:
                state._pending_row_selection = None
                state._protected_row = None

            selector_fn = getattr(state, "_select_summary_row", None)
            if selector_fn is None:
                # Loud, because a missing hook here is invisible otherwise:
                # navigation still works and only the highlight goes missing.
                print("[WARN] No _select_summary_row hook on state; the clicked row will not be re-selected")
            elif object_id_int is not None and timepoint_int is not None:

                def _reselect() -> None:
                    # Keep re-asserting across the whole retry chain instead of
                    # stopping at the first success. Applying the row clears
                    # `_pending_row_selection`, so the old guard made the first
                    # attempt the only one — and that attempt lands while the
                    # scene is still settling. Anything that resets dims
                    # afterwards (the load path resets the camera and the
                    # timepoint slider) then silently undid the Z navigation,
                    # leaving the row selected on the wrong slice: exactly
                    # "the scene loads and the row highlights, but it does not
                    # zoom to Z".
                    #
                    # `_protected_row` survives the apply and is cleared by a
                    # genuine user selection, so it is the right stop
                    # condition: the retries stop the moment the user takes
                    # over, and re-selecting an already-selected row costs a
                    # cached Z lookup.
                    if not _row_selection_is_protected(state):
                        return
                    # Row already selected and Z already correct: a further
                    # re-assert costs a highlight repaint (~47 ms) and changes
                    # nothing. Four delays x that was ~190 ms of pure repaint
                    # on every scene switch.
                    if getattr(state, "_row_selection_settled", False):
                        return
                    selector_fn(target_scene, object_id_int, selected_timepoint)

                try:
                    from qtpy.QtCore import QTimer

                    for _delay in _RESELECT_RETRY_MS:
                        QTimer.singleShot(_delay, _reselect)
                except Exception as exc:  # noqa: BLE001 - fall back to selecting inline
                    print(f"[DEBUG] Could not defer row re-selection ({exc}); selecting now")
                    _reselect()

        # Register the follow-up callback BEFORE triggering the load so we
        # don't miss the load event for fast-loading scenes.
        visualization_state.on_scene_loaded_callbacks.append(_finish)
        try:
            selector(scene_id=target_scene)
            print(f"[INFO] Scene-switch requested: {target_scene}")
            return True
        except Exception as exc:
            print(f"[ERROR] Failed to trigger scene switch to {target_scene}: {exc}")
            try:
                visualization_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass
            return False

    # Setup table click handler to navigate to selected annotation
    def navigate_to_annotation(row: int):
        """Navigate viewer to annotation at the given row index."""
        print(f"[DEBUG] navigate_to_annotation called with row={row}")
        try:
            annotations_table = summary_widget[6]  # Table moved to index 6 after filter controls

            # Get the annotation data from that row
            table_data = annotations_table.value
            print(f"[DEBUG] Table data keys: {table_data.keys() if table_data else 'None'}")
            if not table_data or row < 0:
                print(f"[DEBUG] Early return: table_data={bool(table_data)}, row={row}")
                return

            scene_ids = table_data.get("Scene ID", [])
            object_ids = table_data.get("Object ID", [])
            timepoints = table_data.get("Timepoint", [])

            print(
                f"[DEBUG] Data lengths: scene_ids={len(scene_ids)}, object_ids={len(object_ids)}, timepoints={len(timepoints)}"
            )

            if row >= len(object_ids):
                print(f"[DEBUG] Row {row} >= len(object_ids) {len(object_ids)}, returning")
                return

            selected_scene_id = scene_ids[row] if row < len(scene_ids) else ""
            selected_object_id = object_ids[row]
            selected_timepoint = timepoints[row]

            print(
                f"[INFO] Navigating to annotation: scene_id={selected_scene_id}, object={selected_object_id}, t={selected_timepoint}"
            )

            # If the row belongs to a scene other than the one currently
            # displayed, we MUST load that scene first — otherwise setting
            # labels_layer.selected_label highlights the wrong cell (the
            # current scene's object N, not the clicked row's object N).
            # Scene load is async (layers get cleared + rebuilt), so we
            # register a one-shot callback to finish navigation once the
            # new scene's labels layer exists, then trigger the load.
            current_scene = str(getattr(state, "current_scene_id", "") or "")
            target_scene = str(selected_scene_id or "")
            if target_scene and current_scene and target_scene != current_scene:
                if not _switch_scene_then_navigate(
                    target_scene=target_scene,
                    selected_object_id=selected_object_id,
                    selected_timepoint=selected_timepoint,
                ):
                    # Scene switch not available — fall through and do a
                    # best-effort local navigation so the user at least sees
                    # the fields update.
                    pass
                else:
                    return

            # Update the annotation widget fields - Object ID
            try:
                annotation_widget.object_id.value = str(selected_object_id)
                print(f"[DEBUG] Set annotation_widget.object_id.value = {selected_object_id}")
            except Exception as e:
                print(f"[ERROR] Failed to set object_id: {e}")

            # Update timepoint field (convert 1-based storage to 0-based viewer)
            try:
                viewer_timepoint = int(selected_timepoint) - 1
                annotation_widget.timepoint.value = viewer_timepoint
                print(
                    f"[DEBUG] Set annotation_widget.timepoint.value = {viewer_timepoint} (storage t={selected_timepoint})"
                )
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Failed to set timepoint field: {e}")

            # Update scene_id field
            try:
                if hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = str(selected_scene_id)
                    print(f"[DEBUG] Set annotation_widget.scene_id.value = {selected_scene_id}")
            except (AttributeError, TypeError) as e:
                print(f"[ERROR] Failed to set scene_id field: {e}")

            # Update the timepoint slider in napari viewer using set_current_step
            # Convert 1-based storage timepoint to 0-based viewer timepoint
            try:
                viewer_t = int(selected_timepoint) - 1
                print(f"[DEBUG] viewer.dims.ndim = {viewer.dims.ndim}")
                print(f"[DEBUG] viewer.dims.current_step before = {viewer.dims.current_step}")
                if viewer.dims.ndim >= 1:
                    # Use set_current_step for the time axis (axis 0)
                    viewer.dims.set_current_step(axis=0, value=viewer_t)
                    print(f"[INFO] Set timepoint slider to {viewer_t} (storage t={selected_timepoint})")
                    print(f"[DEBUG] viewer.dims.current_step after = {viewer.dims.current_step}")
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not update timepoint slider: {e}")
                import traceback

                traceback.print_exc()

            # Set selected label on labels layer to highlight the object
            try:
                object_id_int = int(selected_object_id)
                _ll = _labels_layer_ref[0]
                print(f"[DEBUG] labels_layer = {_ll}, type = {type(_ll)}")
                if _ll is not None:
                    print(f"[DEBUG] labels_layer.selected_label before = {_ll.selected_label}")
                    _ll.selected_label = object_id_int
                    print(f"[INFO] Set labels_layer.selected_label = {object_id_int}")
                    print(f"[DEBUG] labels_layer.selected_label after = {_ll.selected_label}")
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not set selected label: {e}")
                import traceback

                traceback.print_exc()

        except Exception as e:
            print(f"[ERROR] Error navigating to annotation: {e}")
            import traceback

            traceback.print_exc()

    # ========================================================================
    # BIDIRECTIONAL SYNC: Table <-> Canvas
    # ========================================================================
    # Track whether we're currently syncing to avoid infinite loops
    _syncing = [False]  # Use list for mutability in closures
    _painting_labels_layers = make_paint_guard(state, _syncing)

    try:
        annotations_table = summary_widget[6]
        native_table = annotations_table.native
        print(f"[DEBUG] native_table type: {type(native_table)}")
        print(f"[DEBUG] native_table class name: {native_table.__class__.__name__}")

        # Store references in state
        state._annotations_table_native = native_table
        state._annotations_table = annotations_table
        state._syncing = _syncing

        # --------------------------------------------------------------------
        # SYNC 1: Table Row Selection -> Canvas (labels_layer.selected_label)
        # Supports multi-row selection with class-based coloring
        # --------------------------------------------------------------------
        # Store original colormap for restoration
        _original_colormap = [None]  # Use list for mutability in closure

        # One-entry cache for the materialized labels volume used by row-click
        # Z navigation. Layers are Dask-backed, so without this every row click
        # re-read the whole Z-stack for the timepoint off disk — the 2-4 s
        # pause between clicking a row and the canvas responding. Keyed by
        # (layer, timepoint); cleared on scene load, where the data changes.
        # Holds the layer itself, not id(layer): an id can be recycled after
        # the old layer is collected, which would serve a stale volume for a
        # replaced layer. Compared by identity, never ==, because a napari
        # layer's __eq__ would drag whole arrays into the comparison.
        _nav_vol_cache: dict[str, Any] = {"layer": None, "t_idx": None, "vol": None, "z_centers": None}
        state._nav_vol_cache = _nav_vol_cache

        def _nav_volume(layer, t_idx):
            """Return the 3D label volume at ``t_idx``, materialized once.

            Returns None if the data can't be indexed, since Z navigation is
            best-effort and must never block selection.
            """
            if _nav_vol_cache["layer"] is layer and _nav_vol_cache["t_idx"] == t_idx:
                return _nav_vol_cache["vol"]
            data = layer.data
            if labels_z_axis(getattr(data, "ndim", 0)) is None:
                # No resolvable Z axis. Returning None here is what stops all
                # three navigation sites at once — each already treats a None
                # centre as "leave Z alone".
                return None
            vol = data[t_idx]
            if hasattr(vol, "compute"):
                vol = vol.compute()
            _nav_vol_cache["layer"] = layer
            _nav_vol_cache["t_idx"] = t_idx
            _nav_vol_cache["vol"] = vol
            _nav_vol_cache["z_centers"] = None  # recomputed lazily for this volume
            return vol

        def _nav_z_center(layer, t_idx, object_id):
            """Z centre of one object, via a per-volume lookup built once.

            Scanning the volume per click measured ~214 ms on a real stack —
            paid again for every row clicked at the same timepoint. One
            find_objects pass yields every label's Z, so the first click at a
            timepoint pays for the pass and the rest are dict lookups.
            """
            vol = _nav_volume(layer, t_idx)
            if vol is None:
                return None
            centers = _nav_vol_cache.get("z_centers")
            if centers is None:
                centers = z_centers_for_all_labels(vol)
                _nav_vol_cache["z_centers"] = centers
                print(f"[DEBUG] Built Z-centre lookup for {len(centers)} objects at t_idx={t_idx}")
            if centers:
                return centers.get(int(object_id))
            # Empty lookup means the volume could not be scanned wholesale
            # (non-integer labels, or ids above the cap); fall back per object.
            return z_center_of_label(vol, int(object_id))

        def _mark_clicked_mask(layer, object_id: int, storage_timepoint: int) -> None:
            """Paint one unannotated mask grey, leaving every other mask as-is.

            Label ids come from the same per-volume lookup the Z navigation
            already builds and caches, so the first click in a scene pays one
            find_objects pass and the rest are free — no extra scan per click.
            """
            try:
                _t_idx = max(0, int(storage_timepoint) - 1)
                vol = _nav_volume(layer, _t_idx)
                if vol is None:
                    return
                centers = _nav_vol_cache.get("z_centers")
                if centers is None:
                    centers = z_centers_for_all_labels(vol)
                    _nav_vol_cache["z_centers"] = centers
                colors = build_click_feedback_colors(layer.colormap, list(centers), object_id)
                if colors is None:
                    print(f"[DEBUG] No click feedback for object {object_id}: labels could not be enumerated")
                    return
                from napari.utils.colormaps import DirectLabelColormap

                with _painting_labels_layers():
                    layer.colormap = DirectLabelColormap(color_dict=colors)
                print(f"[INFO] Marked unannotated object {object_id} grey on {layer.name!r}")
            except Exception as exc:  # noqa: BLE001 - feedback must never break selection
                print(f"[DEBUG] Could not mark the clicked mask: {exc}")

        # Define class colors for visualization (uses state colors set by edit widget)
        def get_class_colors():
            """Get class-to-color mapping from state (editable) or template fallback."""
            colors = {}

            def hex_to_rgba(hex_color):
                hex_color = hex_color.lstrip("#")
                try:
                    r = int(hex_color[0:2], 16) / 255.0
                    g = int(hex_color[2:4], 16) / 255.0
                    b = int(hex_color[4:6], 16) / 255.0
                    return (r, g, b, 1.0)
                except (ValueError, IndexError):
                    return None

            # Priority 1: Use colors from state (set by edit_class_color_widget)
            state_colors = getattr(state, "_class_colors", {})
            for class_name, hex_color in state_colors.items():
                rgba = hex_to_rgba(hex_color)
                if rgba:
                    colors[class_name] = rgba

            # Priority 2: Template colors (for any classes not in state)
            if template is not None and hasattr(template, "classes"):
                for cls in template.classes:
                    if cls.name not in colors:
                        hex_color = getattr(cls, "color", "#808080")
                        rgba = hex_to_rgba(hex_color)
                        if rgba:
                            colors[cls.name] = rgba

            # Priority 3: Default fallback colors
            default_colors = {
                "interphase": (0.5, 0.5, 0.5, 1.0),
                "prophase": (1.0, 0.84, 0.0, 1.0),
                "prometaphase": (1.0, 0.65, 0.0, 1.0),
                "metaphase": (1.0, 0.27, 0.0, 1.0),
                "anaphase": (1.0, 0.0, 0.0, 1.0),
                "telophase": (0.86, 0.08, 0.24, 1.0),
                "cytokinesis": (0.55, 0.0, 0.0, 1.0),
                "apoptosis": (0.29, 0.0, 0.51, 1.0),
                "apoptotic": (0.29, 0.0, 0.51, 1.0),
                "artifact": (0.0, 0.0, 0.0, 1.0),
            }
            for cls, color in default_colors.items():
                if cls not in colors:
                    colors[cls] = color
            return colors

        def _all_labels_layers():
            """Every Labels layer in the viewer, primary first.

            A session commonly has two — cell segmentation and nuclei — loaded
            as separate mask sources. ``_labels_layer_ref`` holds only the
            first one napari happens to list, so highlighting through it alone
            left the other layer completely unchanged: the clicked cell lit up
            while its nuclei stayed at full brightness.
            """
            import napari as _napari

            found = [ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)]
            return ordered_labels_layers(found, _labels_layer_ref[0])

        def _restore_secondary_label_colormaps():
            """Undo highlighting on the non-primary Labels layers.

            The primary layer's original is tracked by ``_original_colormap``,
            which several other paths also read; secondaries stash theirs on
            the layer so those paths keep working untouched.
            """
            for layer in _all_labels_layers():
                original = getattr(layer, "_bfs2_original_colormap", None)
                if original is None:
                    continue
                try:
                    with _painting_labels_layers():
                        layer.colormap = original
                    layer._bfs2_original_colormap = None
                except Exception as exc:
                    logger.debug(f"Could not restore colormap on {layer.name}: {exc}")

        state._restore_secondary_label_colormaps = _restore_secondary_label_colormaps

        def highlight_selected_objects(selected_object_ids, class_labels):
            """Highlight multiple objects with class-specific colors on labels layer.

            Uses napari's direct colormap (color dict) to set per-label colors.
            The color dict maps label values to RGBA colors. Applied to EVERY
            Labels layer so a nuclei layer dims in step with the cell layer.
            """
            import numpy as np
            from napari.utils.colormaps import DirectLabelColormap

            _ll = _labels_layer_ref[0]
            if _ll is None or not selected_object_ids:
                return

            try:
                # Disable "show selected label only" if a previous mask
                # click left it on. Otherwise only ONE of the selected rows
                # (the last-clicked label) would be visible on the canvas
                # and every other selected row's mask would look invisible.
                # A later single mask click (via _update_object_id_on_select)
                # will flip it back on.
                try:
                    _isolate = show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", 2))
                    with _painting_labels_layers():
                        apply_show_selected(_all_labels_layers(), _isolate)
                    if _isolate and len(selected_object_ids) > 1:
                        print(
                            f"[INFO] 3D shows one object at a time: displaying {selected_object_ids[0]} "
                            f"of {len(selected_object_ids)} selected"
                        )
                except Exception as ssl_err:
                    logger.debug(f"Could not set show_selected_label: {ssl_err}")

                # Get class colors
                class_colors = get_class_colors()

                # Build a custom color mapping for selected objects
                # Map label_id -> color based on class
                color_map = {}
                for obj_id, class_label in zip(selected_object_ids, class_labels, strict=False):
                    color = class_colors.get(class_label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                    # Ensure it's a numpy array for napari
                    color_map[obj_id] = np.array(color, dtype=np.float32)

                # Add default color for unlisted labels (key=None)
                # This prevents the warning about missing keys being transparent
                # Use a semi-transparent gray for non-selected objects
                color_map[None] = np.array(_UNSELECTED_RGBA, dtype=np.float32)

                # Secondary layers get the same per-label colours (C0 and C1
                # share object ids, so the matching nucleus lights up with its
                # cell) but a MORE OPAQUE default. Nuclei are small, and at the
                # primary's alpha 0.3 the whole C1 layer read as "disappeared"
                # once every unselected label fell through to this entry.
                secondary_color_map = dict(color_map)
                secondary_color_map[None] = np.array(_UNSELECTED_RGBA_SECONDARY, dtype=np.float32)

                print(f"[DEBUG] Color map for {len(selected_object_ids)} objects (+ default)")

                # Store original colormap if not already stored
                if _original_colormap[0] is None:
                    _original_colormap[0] = _ll.colormap

                # Apply to EVERY Labels layer, so a nuclei layer dims along
                # with the cell layer instead of staying fully lit.
                # The primary's original is tracked by _original_colormap
                # (several other paths read it); secondaries stash theirs on
                # the layer, restored by _restore_secondary_label_colormaps.
                # Guarded as one block: a colormap assignment re-emits
                # selected_label, so without this the writes below are read
                # back as clicks — by this panel AND the predictions panel —
                # and each click repaints. See _painting_labels_layers.
                with _painting_labels_layers():
                    for _target in _all_labels_layers():
                        if _target is not _ll and getattr(_target, "_bfs2_original_colormap", None) is None:
                            _target._bfs2_original_colormap = _target.colormap

                        _target_map = color_map if _target is _ll else secondary_color_map

                        # Create a DirectLabelColormap with the custom colors
                        # This maps specific label IDs to specific colors
                        try:
                            # Try using DirectLabelColormap (napari >= 0.4.18)
                            _target.colormap = DirectLabelColormap(color_dict=_target_map)
                        except Exception as cmap_err:
                            print(f"[DEBUG] DirectLabelColormap failed on {_target.name}: {cmap_err}")
                            # Fallback: try setting color property directly
                            # In newer napari, this should work with a dict
                            try:
                                _target.color = _target_map
                            except Exception as color_err:
                                print(f"[DEBUG] Direct color dict failed on {_target.name}: {color_err}")

                        # Force refresh of the labels layer to ensure colormap is applied
                        try:
                            _target.refresh()
                        except Exception as refresh_err:
                            logger.debug(f"refresh() failed on {_target.name}: {refresh_err}")

                    # Every layer, not just the primary: in 3D each one draws
                    # only its own selected_label, so a nuclei layer left at
                    # its default 1 shows another cell's nucleus next to the
                    # selected cell. Inside the guard, so these writes are not
                    # read back as clicks.
                    _n_sel = apply_selected_label(_all_labels_layers(), selected_object_ids[0])
                # Remembered for the 2D/3D switch below: Ctrl+Y changes which
                # display needs isolation, but it does not re-run the click.
                state._last_highlighted_ids = [int(o) for o in selected_object_ids]
                # Scene-stamped: object ids repeat across scenes, so re-asserting
                # a remembered id after a scene switch would isolate a DIFFERENT
                # cell — or nothing at all, leaving a blank canvas.
                state._last_highlighted_scene = str(getattr(state, "current_scene_id", "") or "")

                print(f"[DEBUG] Applied DirectLabelColormap to {len(_all_labels_layers())} labels layer(s)")
                print(f"[DEBUG] selected_label={selected_object_ids[0]} applied to {_n_sel} labels layer(s)")
                print(f"[INFO] Highlighted {len(selected_object_ids)} objects with class colors")

                # Mirror into the predictions table explicitly, and clear its
                # previous selection first. This used to happen only as a side
                # effect of the `selected_label` write above leaking into that
                # panel's canvas sync, which left a stale row selected next to
                # the new one — two tables showing different objects.
                _mirror_pred = getattr(state, "_select_prediction_rows", None)
                if _mirror_pred is not None:
                    try:
                        # What the viewer is showing decides which prediction
                        # rows correspond: the same (object_id, timepoint)
                        # exists in most scenes.
                        _mirror_scene = str(getattr(state, "current_scene_id", "") or "")
                        _mirror_t = int(viewer.dims.current_step[0]) + 1 if viewer.dims.ndim >= 1 else 1
                        _mirror_pred(selected_object_ids, _mirror_t, _mirror_scene)
                    except Exception as mirror_err:
                        logger.debug(f"Could not mirror selection into the predictions table: {mirror_err}")
                print(
                    f"[DEBUG] Color map sample: {[(k, list(v) if hasattr(v, '__iter__') else v) for k, v in list(color_map.items())[:3]]}"
                )

            except Exception as e:
                print(f"[WARN] Could not highlight objects with colors: {e}")
                import traceback

                traceback.print_exc()
                # Fallback: just select first object
                if selected_object_ids:
                    with _painting_labels_layers():
                        _labels_layer_ref[0].selected_label = selected_object_ids[0]

        def apply_annotation_colors():
            """Color every annotated mask at the current scene/timepoint by its class.

            The annotation analog of apply_prediction_colors: lets the user see
            at a glance which cells are labeled (and as what) before training,
            without clicking each one. Mirrors the prediction path so the two
            panes behave identically.
            """
            import numpy as np
            from napari.utils.colormaps import DirectLabelColormap

            _ll = _labels_layer_ref[0]
            if _ll is None or state.annotation_manager is None:
                return
            try:
                # Turn off "show only selected label" so ALL annotated cells
                # render, not just the last-clicked one.
                try:
                    # Same as the prediction colour-all path: this renders every
                    # annotated cell, so isolation must be off on BOTH layers.
                    with _painting_labels_layers():
                        apply_show_selected(_all_labels_layers(), False)
                except Exception as ssl_err:
                    logger.debug(f"Could not disable show_selected_label: {ssl_err}")

                # Capture the true original palette only once.
                if _original_colormap[0] is None:
                    _original_colormap[0] = _ll.colormap

                current_t = int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else 0
                storage_t = current_t + 1
                current_scene = getattr(state, "current_scene_id", "") or ""

                annotations = state.annotation_manager.get_annotations_for_scene_timepoint(current_scene, storage_t)
                class_colors = get_class_colors()

                color_map = {}
                for obj_id, label in annotations.items():
                    color = class_colors.get(label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                    color_map[int(obj_id)] = np.array(color, dtype=np.float32)
                # Opaque mid-gray for unannotated cells so their outlines stay visible.
                color_map[None] = np.array([0.45, 0.45, 0.45, 0.85], dtype=np.float32)

                with _painting_labels_layers():
                    try:
                        _ll.colormap = DirectLabelColormap(color_dict=color_map)
                    except Exception as cmap_err:
                        logger.debug(f"DirectLabelColormap failed, using color dict: {cmap_err}")
                        try:
                            _ll.color = color_map
                        except Exception as color_err:
                            print(f"[WARN] Annotation colormap fallback also failed: {color_err}")
                try:
                    _ll.refresh()
                except Exception as refresh_err:
                    logger.debug(f"labels_layer.refresh() failed: {refresh_err}")
                print(f"[INFO] Colored {len(color_map) - 1} annotated cells at t={storage_t}, scene={current_scene}")
            except Exception as e:
                print(f"[ERROR] Failed to apply annotation colors: {e}")

        def restore_annotation_colors():
            """Restore the original colormap (re-applying predictions if still on)."""
            _forget = getattr(state, "_forget_highlight", None)
            if _forget is not None:
                _forget()
            _ll = _labels_layer_ref[0]
            try:
                if _original_colormap[0] is not None and _ll is not None:
                    with _painting_labels_layers():
                        _ll.colormap = _original_colormap[0]
            except Exception as e:
                logger.debug(f"Could not restore colormap: {e}")
            # Highlighting now also dims the nuclei layer; undo that too, or it
            # stays greyed out after the primary has been restored.
            _restore_secondary_label_colormaps()
            if getattr(state, "_prediction_coloring_active", False):
                fn = getattr(state, "_apply_prediction_colors", None)
                if fn is not None:
                    fn()

        # Expose so update_summary_with_state / scene-change hooks can repaint.
        state._apply_annotation_colors = apply_annotation_colors

        # Toggle to color all annotated masks by their class. Appended to the
        # Annotation Summary dock (kept after the table so its stretch index
        # stays valid) — co-located with the list of what's labeled.
        #
        # The ENTIRE color-widget setup is wrapped in its own try/except: it
        # lives inside the broad "bidirectional sync" try block below, and a
        # failure constructing/wiring this widget must NOT propagate up and
        # skip connecting the row-click navigation handler. (That swallow was
        # how clicking annotation rows silently stopped navigating.)
        try:
            from magicgui.widgets import CheckBox as _CheckBox

            color_by_annotation_checkbox = _CheckBox(value=False, text="Color cells by annotation class")

            def on_annotation_color_toggle(value):
                state._annotation_coloring_active = bool(value)
                if value:
                    apply_annotation_colors()
                else:
                    restore_annotation_colors()

            color_by_annotation_checkbox.changed.connect(on_annotation_color_toggle)
            state._annotation_coloring_active = bool(color_by_annotation_checkbox.value)
            summary_widget.append(color_by_annotation_checkbox)

            # Recolor on timepoint scrub (gated to the T axis only — like the
            # prediction path — so Z/Y/X changes don't rebuild the colormap or
            # bounce the table selection).
            _last_t_anno = [int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None]

            def on_timepoint_changed_anno(event=None):
                try:
                    current_t = int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None
                except Exception:
                    return
                if current_t == _last_t_anno[0]:
                    return
                _last_t_anno[0] = current_t
                if color_by_annotation_checkbox.value:
                    apply_annotation_colors()

            viewer.dims.events.current_step.connect(on_timepoint_changed_anno)
        except Exception as e:
            print(f"[WARN] Could not set up annotation-class coloring widget: {e}")

        def _select_summary_row(scene_id_val, object_id_val, storage_timepoint, navigate: bool = True) -> bool:
            """Select the summary row for one object, and highlight its mask.

            Used after a cross-scene row click: switching scene rebuilds the
            table, which drops the selection, so the row the user clicked came
            back unhighlighted and had to be clicked a second time.

            ``navigate=False`` restores the selection without moving Z. That is
            for the repopulate path, where the click was already handled and
            only the selection was lost — re-running the Z navigation there
            would fight the user if they had since scrolled Z themselves.

            Returns True if a matching row was found and selected.
            """
            try:
                # `None` means the cache was never populated; `[]` means a
                # filter is hiding every row. Falling back on `[]` would index
                # into the full annotation list while the table shows a
                # different (empty) set, so the row index would not be the
                # row the user sees.
                visible = resolve_visible_annotations(state)
                if not visible:
                    return False

                matched_row = find_summary_row(
                    visible,
                    object_id=int(object_id_val),
                    storage_timepoint=int(storage_timepoint),
                    scene_id=str(scene_id_val or ""),
                )
                matched = visible[matched_row] if matched_row is not None else None
                if matched_row is None:
                    # Most predicted objects are simply not annotated (601
                    # objects per scene against ~5 annotations), so this is the
                    # common outcome when the predictions panel mirrors a click
                    # here. Leaving the PREVIOUS row selected is what makes the
                    # two tables disagree — the panel then reads as "it did not
                    # sync" when in truth there was nothing to sync to. Clear.
                    # NOT gated on _row_selection_is_protected. That guard
                    # exists for the canvas handler, whose clears are fired by
                    # scene-load noise (every Labels layer reports its default
                    # label 1 on load). Reaching HERE is always a deliberate
                    # request — a row click in either table, or a scene switch
                    # re-selecting a row — and the guard stays armed from the
                    # last successful call until someone clicks the annotation
                    # table, so honouring it here suppressed every clear after
                    # the first mirrored selection: the previous row simply
                    # stayed highlighted.
                    state._pending_row_selection = None
                    state._protected_row = None
                    _forget = getattr(state, "_forget_highlight", None)
                    if _forget is not None:
                        _forget()
                    _held_clear = not _syncing[0]
                    if _held_clear:
                        _syncing[0] = True
                    try:
                        native_table.clearSelection()
                    finally:
                        if _held_clear:
                            _syncing[0] = False
                    # Logged after the fact, so the message cannot claim a
                    # clear that an early return skipped.
                    print(
                        f"[INFO] Object {object_id_val} (t={storage_timepoint}, scene={scene_id_val!r}) "
                        f"has no annotation summary row — cleared the stale selection"
                    )
                    return False

                model = native_table.model()
                if hasattr(model, "mapFromSource") and hasattr(model, "sourceModel"):
                    src_index = model.sourceModel().index(matched_row, 0)
                    proxy_index = model.mapFromSource(src_index)
                    visible_row = proxy_index.row() if proxy_index.isValid() else matched_row
                else:
                    visible_row = matched_row

                # Re-select only if needed. This must NOT short-circuit the
                # rest: the user clicked this row, so it is *already* selected
                # (the summary lists every scene, so nothing repopulates the
                # selection away) — an early return here skipped the highlight
                # and the Z navigation entirely, which is exactly the reported
                # "row highlights but the cell does not".
                selection_model = native_table.selectionModel()
                already = set()
                if selection_model is not None:
                    already = {idx.row() for idx in selection_model.selectedRows()}
                if already != {visible_row}:
                    # Guard the sync handler: it would otherwise re-run the
                    # whole navigation for a row we just navigated to.
                    # Re-entrant: the predictions panel calls this from INSIDE
                    # its own guard, and an unconditional release here un-muted
                    # the annotation handlers for the rest of that click.
                    _held_select = not _syncing[0]
                    if _held_select:
                        _syncing[0] = True
                    try:
                        native_table.selectRow(visible_row)
                        if model is not None:
                            native_table.scrollTo(model.index(visible_row, 0))
                    finally:
                        if _held_select:
                            _syncing[0] = False

                class_label = matched.get("label", "") if matched else ""
                if class_label:
                    highlight_selected_objects([int(object_id_val)], [class_label])

                # Navigate Z here rather than only in the scene-switch
                # callback: this runs once the table and layers have settled,
                # and it re-resolves the labels layer instead of trusting a
                # reference captured before the new scene finished loading.
                _z_already_correct = False
                _z_layer = _labels_layer_ref[0]
                if _z_layer is None:
                    import napari as _napari

                    _z_layer = next(
                        (ly for ly in viewer.layers if isinstance(ly, _napari.layers.Labels)),
                        None,
                    )
                if navigate and _z_layer is not None and viewer.dims.ndim >= 2:
                    try:
                        _t_idx = max(0, int(storage_timepoint) - 1)
                        _z = _nav_z_center(_z_layer, _t_idx, int(object_id_val))
                        if _z is not None:
                            _want = int(round(_z))
                            viewer.dims.set_current_step(axis=1, value=_want)
                            # Read back rather than trusting the write. Z is
                            # set while the scene is still settling, and a
                            # later dims/camera reset silently reverts it —
                            # which looked identical in the log to never
                            # having navigated. Now the log distinguishes
                            # them, and the retry chain re-asserts.
                            _got = int(viewer.dims.current_step[1])
                            _z_already_correct = _got == _want
                            if _z_already_correct:
                                print(f"[INFO] Navigated Z -> {_want} for object {object_id_val}")
                            else:
                                print(
                                    f"[WARN] Z navigation did not stick for object {object_id_val}: "
                                    f"asked for {_want}, dims reports {_got} "
                                    f"(layer={_z_layer.name!r}, shape={getattr(_z_layer.data, 'shape', '?')})"
                                )
                        else:
                            print(
                                f"[DEBUG] Object {object_id_val} not present at t={storage_timepoint} "
                                f"in layer {_z_layer.name!r}; leaving Z alone"
                            )
                    except Exception as exc:  # noqa: BLE001 - Z nav is best-effort
                        print(f"[DEBUG] Could not navigate Z: {exc}")

                state._pending_row_selection = None
                # Protect this row: loading a scene fires selected_label on
                # every Labels layer, and a secondary layer reporting its
                # default label (1, usually unannotated) drives the
                # canvas->table handler straight into clearSelection() — which
                # wiped the row we just applied.
                state._protected_row = (str(scene_id_val or ""), int(object_id_val), int(storage_timepoint))
                # Settled == the row was already selected AND Z already reads
                # the target. Only then is another re-assert pure waste; the
                # chain otherwise keeps running, because a single early
                # attempt is what let a later dims reset undo the navigation.
                settled = (already == {visible_row}) and _z_already_correct
                state._row_selection_settled = settled
                print(
                    f"[INFO] Applied row {visible_row} (object {object_id_val}) after scene switch"
                    + (" — settled, stopping retries" if settled else "")
                )
                return True
            except Exception as exc:  # noqa: BLE001 - selection is best-effort
                print(f"[WARN] Could not re-select the summary row: {exc}")
                return False

        state._select_summary_row = _select_summary_row
        # Shared with the predictions panel, which otherwise re-scanned the
        # whole volume on every row click (~800 ms on a 305x1400x1400 mask).
        state._nav_z_center = _nav_z_center

        def sync_canvas_to_table_selection():
            """When user clicks rows in the table, update the canvas selection."""
            print(f"[DEBUG] sync_canvas_to_table_selection called, _syncing[0]={_syncing[0]}")
            if _syncing[0]:
                print("[DEBUG] Returning early due to _syncing flag")
                return

            # A genuine user selection supersedes any cross-scene click still
            # waiting for its row; without this a stale intent would yank the
            # selection back on the next repopulate.
            state._pending_row_selection = None
            # A genuine click also releases the protection guarding the row a
            # scene switch applied; otherwise a stale guard would keep
            # suppressing legitimate clears for the rest of the session.
            state._protected_row = None

            selection_model = native_table.selectionModel()
            if selection_model is None:
                print("[DEBUG] selection_model is None")
                return

            selected_indexes = selection_model.selectedRows()
            print(f"[DEBUG] selected_indexes count: {len(selected_indexes)}")
            if not selected_indexes:
                print("[DEBUG] No rows selected")
                return

            # Qt returns proxy-visible row indices when sorting/filtering is
            # active. Map each back to its source-model index so we can look
            # up the underlying annotation in our cached list (same order the
            # table was populated with, which respects the current filter).
            model = native_table.model()
            source_rows = []
            for idx in selected_indexes:
                try:
                    if hasattr(model, "mapToSource"):
                        source_rows.append(model.mapToSource(idx).row())
                    else:
                        source_rows.append(idx.row())
                except Exception:
                    source_rows.append(idx.row())

            # Use the cached visible annotations (set by update_summary) so
            # the row indices line up with what the user sees. Fall back to the
            # raw list ONLY when the cache was never populated (`None`); `[]`
            # means a filter is hiding every row, and falling back there would
            # resolve row indices against a different list than the table shows.
            visible_annotations = resolve_visible_annotations(state)
            if not visible_annotations:
                return

            # Collect all selected objects
            # Collect each selected row's full identity so we can split them
            # into "current scene" vs "other scene" groups below. Without the
            # per-row scene_id, a select-all that spans scenes would paint
            # scene-B class colors onto scene-A masks with the same object_id
            # (same label value in the labels layer, different biological
            # cell). That's the same-object-id-across-scenes bug the user
            # hit when clicking the corner "select all" handle.
            row_records: list[tuple[int, int, str, str]] = []  # (obj_id, t, scene, class)
            for row_idx in source_rows:
                if row_idx < 0 or row_idx >= len(visible_annotations):
                    continue
                ann = visible_annotations[row_idx]
                try:
                    obj_id = int(ann.get("object_id", ann.get("track_id", 0)))
                    timepoint = int(ann.get("timepoint", 0))
                    scene_id = str(ann.get("scene_id", "") or "")
                    class_label = ann.get("label", "")
                    row_records.append((obj_id, timepoint, scene_id, class_label))
                except (ValueError, TypeError):
                    continue

            if not row_records:
                return

            current_scene = str(getattr(state, "current_scene_id", "") or "")

            # Decide how to interpret the selection:
            # * Exactly one selected row → treat it as a navigation click.
            #   If that row's scene differs from the loaded scene, switch
            #   scenes so the user lands on the right cell.
            # * Multiple selected rows (e.g. select-all corner, shift-click
            #   range, Ctrl-click group) → stay in the current scene and
            #   only color/highlight masks whose annotations belong to it.
            #   Cross-scene rows get dropped from the highlight set; their
            #   colors would otherwise be painted onto unrelated cells in
            #   the currently-loaded labels layer.
            is_single_selection = len(row_records) == 1

            if is_single_selection:
                relevant = row_records
                target_scene = row_records[0][2]
                if target_scene and current_scene and target_scene != current_scene:
                    _syncing[0] = True
                    try:
                        queued = _switch_scene_then_navigate(
                            target_scene=target_scene,
                            selected_object_id=row_records[0][0],
                            selected_timepoint=row_records[0][1] or 1,
                        )
                    finally:
                        _syncing[0] = False
                    if queued:
                        return
            else:
                # Multi-select: keep only rows whose scene matches the
                # currently-loaded scene — the labels layer only renders
                # that scene's pixels. Do NOT also filter by timepoint;
                # coloring every selected annotation regardless of T lets
                # the user scroll T and see each cell's class color in
                # place. Same behavior as the predictions side.
                relevant = [r for r in row_records if r[2] == current_scene]
                if not relevant:
                    print(
                        f"[INFO] Table select-all: {len(row_records)} rows selected, "
                        f"none match current scene={current_scene!r}; skipping highlight"
                    )
                    return
                dropped_scene = len(row_records) - len(relevant)
                if dropped_scene:
                    print(
                        f"[INFO] Table select: coloring {len(relevant)} "
                        f"current-scene rows (dropped {dropped_scene} from other scenes)"
                    )

            selected_object_ids = [r[0] for r in relevant]
            selected_class_labels = [r[3] for r in relevant]
            first_timepoint = relevant[0][1]
            first_scene_id = relevant[0][2]

            print(f"[INFO] Table selection: {len(selected_object_ids)} objects selected")

            # Per-phase timing. A row click was reported at 2-4 s and the
            # obvious suspect (the Z-navigation volume read) turned out not to
            # be the whole story, so measure each phase instead of guessing:
            # the [TIMING] line below says which one actually costs.
            import time as _time

            _t0 = _time.perf_counter()
            _phase: dict[str, float] = {}
            _cache_hit = True  # bound before the try: the finally reads it

            _syncing[0] = True
            try:
                # Update annotation widget fields with first selection. These
                # are pulled from `relevant` (current-scene only for multi-
                # select), so pressing an annotation shortcut right after
                # select-all records into the scene the user is actually
                # looking at — not whichever scene happened to own the first
                # selected row.
                annotation_widget.object_id.value = str(selected_object_ids[0])
                # Convert 1-based storage timepoint to 0-based viewer timepoint
                # Ensure non-negative (handle both 0-based and 1-based storage)
                if first_timepoint is not None:
                    viewer_timepoint = max(0, first_timepoint - 1)
                    annotation_widget.timepoint.value = viewer_timepoint

                # Update scene_id field if available
                if first_scene_id and hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = first_scene_id

                # Update timepoint slider in napari viewer (navigate to first selected)
                # Convert 1-based storage timepoint to 0-based viewer timepoint
                # Ensure non-negative
                _phase["fields"] = _time.perf_counter() - _t0

                _t_mark = _time.perf_counter()
                if first_timepoint is not None and viewer.dims.ndim >= 1:
                    viewer_t = max(0, first_timepoint - 1)
                    viewer.dims.set_current_step(axis=0, value=viewer_t)
                _phase["set_timepoint"] = _time.perf_counter() - _t_mark

                # Navigate to the Z-plane of the first selected object so a row
                # click jumps to the slice where the cell actually is, not just
                # its timepoint — mirrors the predictions table. Best-effort:
                # any failure here must not block selection/highlighting.
                _t_mark = _time.perf_counter()
                _nav_ll = _labels_layer_ref[0]
                if selected_object_ids and _nav_ll is not None:
                    try:
                        _t_idx = max(0, first_timepoint - 1) if first_timepoint is not None else 0
                        _cache_hit = _nav_vol_cache["layer"] is _nav_ll and _nav_vol_cache["t_idx"] == _t_idx
                        _z_center = _nav_z_center(_nav_ll, _t_idx, selected_object_ids[0])
                        if viewer.dims.ndim >= 2 and _z_center is not None:
                            viewer.dims.set_current_step(axis=1, value=int(round(_z_center)))
                    except Exception:
                        pass  # Z navigation is best-effort
                _phase["z_nav"] = _time.perf_counter() - _t_mark

                # Highlight only the current-scene (relevant) objects with
                # class-specific colors.
                _t_mark = _time.perf_counter()
                highlight_selected_objects(selected_object_ids, selected_class_labels)
                _phase["highlight"] = _time.perf_counter() - _t_mark

                # Update class dropdown if first annotation exists
                _t_mark = _time.perf_counter()
                if selected_class_labels:
                    # The dropdown is built from the template, but a loaded
                    # annotation file can use classes the template never had
                    # (mitotic stages loaded against a healthy/apoptotic/...
                    # template). magicgui raises ValueError on an unknown
                    # choice, which aborted the handler on every such row.
                    # Widen the choices instead of failing.
                    _label = selected_class_labels[0]
                    try:
                        _choices = list(annotation_widget.selected_class.choices)
                        if _label not in _choices:
                            annotation_widget.selected_class.choices = [*_choices, _label]
                            print(f"[INFO] Added '{_label}' to the class dropdown (present in the annotations)")
                        annotation_widget.selected_class.value = _label
                    except Exception as exc:  # noqa: BLE001 - never abort the click
                        print(f"[WARN] Could not set the class dropdown to {_label!r}: {exc}")
                _phase["class_dropdown"] = _time.perf_counter() - _t_mark

            finally:
                _syncing[0] = False
                _phase["total"] = _time.perf_counter() - _t0
                print(
                    "[TIMING] row click: "
                    + " ".join(f"{k}={v * 1000:.0f}ms" for k, v in _phase.items())
                    + f" (z_nav cache {'HIT' if _cache_hit else 'MISS'})"
                )

        # Connect to itemSelectionChanged signal (fires when row selection changes)
        if hasattr(native_table, "itemSelectionChanged"):
            native_table.itemSelectionChanged.connect(sync_canvas_to_table_selection)
            print("[INFO] Connected table itemSelectionChanged handler (multi-select enabled)")
        else:
            print("[WARN] native_table does not have itemSelectionChanged signal")

        # --------------------------------------------------------------------
        # SYNC 2: Canvas Selection (labels_layer.selected_label) -> Table Row
        # Factory to create handlers for each labels layer (supports C0, C1, etc.)
        # --------------------------------------------------------------------
        def make_sync_table_to_canvas_handler(layer):
            """Create a sync handler for a specific labels layer."""

            def sync_table_to_canvas_selection(event=None):
                """When user selects a label on canvas (e.g., picker tool), highlight table row and apply class color."""
                layer_name = getattr(layer, "name", "unknown")
                print(
                    f"[DEBUG] sync_table_to_canvas_selection called for layer {layer_name}, _syncing[0]={_syncing[0]}"
                )
                if _syncing[0]:
                    print("[DEBUG] Returning early due to _syncing flag")
                    return  # Prevent recursion

                # Get selected label from the layer itself (napari events don't have .value)
                selected_id = layer.selected_label
                print(f"[DEBUG] sync_table_to_canvas ({layer_name}): selected_id={selected_id}")
                if selected_id is None or selected_id <= 0:
                    if _row_selection_is_protected(state):
                        print(f"[DEBUG] Background selected on {layer_name}; keeping the just-applied row")
                        return
                    # Background selected - optionally clear table selection
                    print(f"[DEBUG] Background selected (id <= 0) on {layer_name}, clearing table selection")
                    _forget_highlight()
                    native_table.clearSelection()
                    return

                # Get current timepoint (0-based from viewer)
                viewer_t = 0
                if viewer.dims.ndim >= 1:
                    viewer_t = int(viewer.dims.current_step[0])
                # Convert to 1-based storage timepoint
                storage_t = viewer_t + 1

                # Current scene is required to disambiguate (object_id, timepoint)
                # collisions across scenes. Without this check, clicking object 5
                # at t=1 in scene B could highlight the annotation from scene A.
                current_scene = str(getattr(state, "current_scene_id", "") or "")

                # Use the cached visible annotations — same list (and same
                # order) that populates the table, so source-row index i here
                # corresponds to table row i in the source model. Falls back to
                # the full list ONLY when the cache was never populated
                # (`None`); on `[]` a filter is hiding every row, so there is
                # genuinely no row to select and the full list would yield an
                # index into something the table is not showing.
                visible_annotations = resolve_visible_annotations(state)
                if not visible_annotations:
                    return

                _syncing[0] = True
                try:
                    # STRICT match on (scene_id, timepoint, object_id). All
                    # three must line up exactly — a previous version fell
                    # back to (timepoint, object_id) when either scene_id
                    # was empty, which let an annotation from scene B leak
                    # into scene A's class-label display when the user
                    # clicked the same object_id. The class label is a
                    # ground-truth tag; showing the wrong scene's label
                    # would mislead the user into re-annotating with a
                    # stale class.
                    source_model = native_table.model()
                    matched_source_row = None
                    matched_ann = None
                    # Use the shared predicate (module-level
                    # annotation_matches_mask_click) so the tests and the
                    # handler exercise the same matching logic.
                    for row_idx, ann in enumerate(visible_annotations):
                        if not annotation_matches_mask_click(
                            ann,
                            selected_id=int(selected_id),
                            storage_t=storage_t,
                            current_scene=current_scene,
                        ):
                            continue
                        matched_source_row = row_idx
                        matched_ann = ann
                        break

                    if matched_source_row is None:
                        # Not present in the current filter / not annotated —
                        # don't leave a stale selection pointing at someone
                        # else's row. If a filter is hiding the real match,
                        # hint that in the logs.
                        if filter_state := getattr(state, "_summary_filter_state", None):
                            if (
                                filter_state.get("current_scene_only")
                                or filter_state.get("current_timepoint_only")
                                or filter_state.get("selected_scene_only")
                            ):
                                print(
                                    f"[DEBUG] Canvas selection ({layer_name}): no visible "
                                    f"row for object={selected_id} storage_t={storage_t} "
                                    "— may be hidden by an active filter."
                                )
                        if _row_selection_is_protected(state):
                            print(
                                f"[DEBUG] {layer_name} reported unannotated object {selected_id}; "
                                "keeping the row just applied by the scene switch"
                            )
                            return
                        _forget_highlight()
                        native_table.clearSelection()
                        # Colormap recovery for unannotated-mask clicks. The
                        # previous annotated-mask highlight installed a
                        # DirectLabelColormap that leaves unlisted labels at
                        # alpha 0.3 (almost invisible). We need to restore a
                        # usable colormap so the newly-clicked mask is
                        # visible — but we must NOT stomp on the "Color
                        # cells by prediction" colormap if that's active, or
                        # the user's prediction overlay will silently vanish
                        # the first time they click an unannotated cell.
                        _ll_reset = _labels_layer_ref[0]
                        # The row-click highlight dims EVERY labels layer, so
                        # restoring only the primary brought the cell masks
                        # back while the C1/nuclei layer stayed hidden. Undo
                        # the secondaries first; all three branches below want
                        # them back at their original palette.
                        _restore_secondary = getattr(state, "_restore_secondary_label_colormaps", None)
                        if _restore_secondary is not None:
                            try:
                                _restore_secondary()
                            except Exception as sec_err:
                                print(f"[WARN] Could not restore secondary labels colormaps: {sec_err}")
                        if getattr(state, "_annotation_coloring_active", False):
                            # Color-by-annotation-class is on — keep the class
                            # palette painted rather than reverting to the raw
                            # original after clicking an unannotated mask.
                            _apply_anno = getattr(state, "_apply_annotation_colors", None)
                            if _apply_anno is not None:
                                try:
                                    _apply_anno()
                                except Exception as anno_err:
                                    print(f"[WARN] Could not re-apply annotation colors: {anno_err}")
                        elif getattr(state, "_prediction_coloring_active", False):
                            # Prediction coloring is on — ask it to repaint
                            # from scratch so the prediction map (not the
                            # stale annotation DirectLabelColormap) is what's
                            # visible. Independent of annotation-table
                            # interaction, per the user's expectation.
                            _apply_pred = getattr(state, "_apply_prediction_colors", None)
                            if _apply_pred is not None:
                                try:
                                    _apply_pred()
                                except Exception as pred_err:
                                    print(
                                        f"[WARN] Could not re-apply prediction colors "
                                        f"after unannotated-mask click: {pred_err}"
                                    )
                        elif _original_colormap[0] is not None and _ll_reset is not None:
                            try:
                                with _painting_labels_layers():
                                    _ll_reset.colormap = _original_colormap[0]
                            except Exception as cmap_reset_err:
                                print(
                                    f"[WARN] Could not restore labels colormap after "
                                    f"unannotated-mask click: {cmap_reset_err}"
                                )
                            # Drop the saved reference so the next annotated
                            # click re-captures a fresh "original" — otherwise
                            # we'd stash the DirectLabelColormap as the
                            # original and never get back to the real palette.
                            _original_colormap[0] = None

                        # Mark the clicked mask grey, on top of whatever
                        # palette the branches above just restored. Without
                        # this, clicking an unannotated cell changed nothing
                        # on screen and the only confirmation that the right
                        # cell was picked was the object_id field.
                        _mark_clicked_mask(layer, int(selected_id), storage_t)
                        return

                    # Map source row -> visible (proxy) row so selectRow hits
                    # the row the user actually sees when sorting is active.
                    if hasattr(source_model, "mapFromSource") and hasattr(source_model, "sourceModel"):
                        src_index = source_model.sourceModel().index(matched_source_row, 0)
                        proxy_index = source_model.mapFromSource(src_index)
                        visible_row = proxy_index.row() if proxy_index.isValid() else matched_source_row
                    else:
                        visible_row = matched_source_row

                    print(
                        f"[INFO] Canvas selection ({layer_name}): selecting table row "
                        f"visible={visible_row} source={matched_source_row} "
                        f"(scene={current_scene}, object={selected_id}, storage_t={storage_t})"
                    )
                    native_table.selectRow(visible_row)
                    if source_model is not None:
                        native_table.scrollTo(source_model.index(visible_row, 0))
                    class_label = matched_ann.get("label", "") if matched_ann else ""
                    if class_label:
                        highlight_selected_objects([int(selected_id)], [class_label])

                finally:
                    _syncing[0] = False

            return sync_table_to_canvas_selection

        # Connect to ALL labels layers in the viewer (supports C0, C1, etc.)
        import napari

        sync_connected_layers = []
        for layer in viewer.layers:
            if isinstance(layer, napari.layers.Labels):
                try:
                    handler = make_sync_table_to_canvas_handler(layer)
                    layer.events.selected_label.connect(handler)
                    sync_connected_layers.append(layer.name)
                except Exception as e:
                    print(f"[WARN] Could not connect sync handler for {layer.name}: {e}")

        if sync_connected_layers:
            print(
                f"[INFO] Connected canvas->table sync handlers for {len(sync_connected_layers)} layers: {sync_connected_layers}"
            )
        else:
            # Fallback: connect to the passed-in labels_layer
            _ll = _labels_layer_ref[0]
            handler = make_sync_table_to_canvas_handler(_ll)
            _ll.events.selected_label.connect(handler)
            print(f"[INFO] Connected canvas->table sync handler (fallback) for: {_ll.name}")

        # Store handler factory for reconnection after scene change
        state._make_sync_table_to_canvas_handler = make_sync_table_to_canvas_handler

    except Exception as e:
        print(f"[ERROR] Could not set up bidirectional sync: {e}")
        import traceback

        traceback.print_exc()

    # Auto-attach click handlers to any Labels layer inserted later.
    # The resolution scale widget replaces layers (remove + add_labels) when
    # switching 2D/3D or picking a pyramid level; without this listener, the
    # replacement layer has no selected_label handlers, so clicking a mask
    # stops updating the Object ID field (row-click sync still works because
    # it writes layer.selected_label directly). Also covers any future code
    # that adds labels layers after initial setup.
    try:
        import napari as _napari_insert

        _connected_layer_ids: set[int] = set()
        # Seed with currently-connected layers so we don't double-attach
        for _layer in viewer.layers:
            if isinstance(_layer, _napari_insert.layers.Labels):
                _connected_layer_ids.add(id(_layer))

        def _on_labels_layer_inserted(event):
            """Attach selected_label handlers to any new Labels layer."""
            layer = getattr(event, "value", None)
            if layer is None or not isinstance(layer, _napari_insert.layers.Labels):
                return
            if id(layer) in _connected_layer_ids:
                return
            _connected_layer_ids.add(id(layer))

            _handler_factory = getattr(state, "_make_update_object_id_handler", None)
            _sync_factory = getattr(state, "_make_sync_table_to_canvas_handler", None)
            _pred_sync_factory = getattr(state, "_make_sync_predictions_to_canvas_handler", None)
            try:
                if _handler_factory is not None:
                    layer.events.selected_label.connect(_handler_factory(layer))
                if _sync_factory is not None:
                    layer.events.selected_label.connect(_sync_factory(layer))
                if _pred_sync_factory is not None:
                    layer.events.selected_label.connect(_pred_sync_factory(layer))
                print(f"[INFO] Attached selected_label handlers to newly inserted Labels layer: {layer.name}")
            except Exception as exc:
                print(f"[WARN] Could not attach handlers to new layer {layer.name}: {exc}")

        viewer.layers.events.inserted.connect(_on_labels_layer_inserted)
        state._annotation_layer_insert_handler = _on_labels_layer_inserted
    except Exception as exc:
        print(f"[WARN] Could not set up labels-layer insertion listener: {exc}")

    # Register reconnection callback for scene changes
    if visualization_state is not None:

        def _on_scene_loaded(scene_id: str):
            """Reconnect annotation handlers after scene change."""
            import napari as _napari

            # Update labels_layer reference to first new labels layer
            # The cached Z-navigation volume belongs to the old scene's data.
            _nav_cache = getattr(state, "_nav_vol_cache", None)
            if isinstance(_nav_cache, dict):
                # Also drops the layer reference held for identity comparison.
                _nav_cache["layer"] = None
                _nav_cache["t_idx"] = None
                _nav_cache["vol"] = None

            for layer in viewer.layers:
                if isinstance(layer, _napari.layers.Labels):
                    _labels_layer_ref[0] = layer
                    state.labels_layer = layer
                    _original_colormap[0] = None
                    break

            # Reconnect selected_label handlers to ALL labels layers
            _handler_factory = getattr(state, "_make_update_object_id_handler", None)
            _sync_factory = getattr(state, "_make_sync_table_to_canvas_handler", None)
            _pred_sync_factory = getattr(state, "_make_sync_predictions_to_canvas_handler", None)
            for layer in viewer.layers:
                if isinstance(layer, _napari.layers.Labels):
                    if _handler_factory is not None:
                        handler = _handler_factory(layer)
                        layer.events.selected_label.connect(handler)
                    if _sync_factory is not None:
                        sync_handler = _sync_factory(layer)
                        layer.events.selected_label.connect(sync_handler)
                    if _pred_sync_factory is not None:
                        pred_sync_handler = _pred_sync_factory(layer)
                        layer.events.selected_label.connect(pred_sync_handler)

            # Update scene_id and LUT
            if state._update_scene_id is not None:
                state._update_scene_id()

            # Re-apply prediction colors for the new scene
            _pred_scene_cb = getattr(state, "_on_predictions_scene_changed", None)
            if _pred_scene_cb is not None:
                _pred_scene_cb()

            # Refresh the annotation summary so "current scene only" and the
            # scene-derived filter-status label reflect the newly-loaded scene.
            _refresh = getattr(state, "_summary_filter_refresh", None)
            if _refresh is not None:
                try:
                    _refresh()
                except Exception as exc:
                    logger.debug(f"Summary refresh after scene load failed: {exc}")

            print(f"[INFO] Reconnected annotation handlers after scene change to {scene_id}")

        visualization_state.on_scene_loaded_callbacks.append(_on_scene_loaded)

    # Refresh the summary when the time slider moves so "current timepoint
    # only" filtering stays in sync. Guarded on the filter being active to
    # avoid pointless rebuilds during normal Z/Y scrolling (the timepoint
    # filter is usually off).
    _last_summary_t: list[int | None] = [None]
    try:
        if viewer.dims.ndim >= 1:
            _last_summary_t[0] = int(viewer.dims.current_step[0])
    except Exception:
        pass

    def _on_timepoint_for_summary(event=None):
        try:
            current_t = int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None
        except Exception:
            return
        if current_t == _last_summary_t[0]:
            return
        _last_summary_t[0] = current_t
        fs = getattr(state, "_summary_filter_state", None)
        if fs is None or not fs.get("current_timepoint_only"):
            return
        _refresh = getattr(state, "_summary_filter_refresh", None)
        if _refresh is not None:
            try:
                _refresh()
            except Exception as exc:
                logger.debug(f"Summary refresh on timepoint change failed: {exc}")

    try:
        viewer.dims.events.current_step.connect(_on_timepoint_for_summary)
    except Exception as exc:
        logger.debug(f"Could not connect summary timepoint refresh: {exc}")

    def _forget_highlight():
        """Drop the remembered selection so a later 2D/3D switch cannot revive it.

        ``_on_ndisplay_changed`` re-isolates whatever is remembered. After the
        selection is cleared that object is no longer selected, and isolating it
        would hide every mask to show one the user had deselected.
        """
        state._last_highlighted_ids = []
        state._last_highlighted_scene = ""

    state._forget_highlight = _forget_highlight

    def _on_ndisplay_changed(event=None):
        """Re-apply isolation when the user switches 2D/3D (Ctrl+Y).

        The highlight is applied at click time, so without this a row selected
        in 2D stays buried when the view flips to 3D, and one selected in 3D
        stays isolated — hiding every other mask — after flipping back.
        """
        highlighted = getattr(state, "_last_highlighted_ids", None)
        if not highlighted:
            return
        remembered_scene = str(getattr(state, "_last_highlighted_scene", "") or "")
        if remembered_scene != str(getattr(state, "current_scene_id", "") or ""):
            # A scene switch invalidated it: the same object id in the new scene
            # is a different cell.
            _forget_highlight()
            return
        try:
            isolate = show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", 2))
            layers = _all_labels_layers()
            with _painting_labels_layers():
                apply_show_selected(layers, isolate)
                if isolate:
                    # Re-assert: a layer added since the click (or a scene load)
                    # sits at its default 1, and in 3D that draws another cell.
                    apply_selected_label(layers, highlighted[0])
            print(
                f"[INFO] Display switched to {'3D' if isolate else '2D'}: "
                f"show-selected {'on' if isolate else 'off'} for object {highlighted[0]}"
            )
        except Exception as exc:  # noqa: BLE001 - a view toggle must never raise
            print(f"[WARN] Could not re-apply the highlight for the new display mode: {exc}")

    try:
        viewer.dims.events.ndisplay.connect(_on_ndisplay_changed)
    except Exception as exc:
        logger.debug(f"Could not connect the 2D/3D display-mode handler: {exc}")

    # show_selected_label is no longer purely user-driven: 3D needs isolation
    # (napari does not draw the selected label last, so it is occluded), while
    # 2D must NOT isolate or picking the next mask becomes impossible. See
    # show_selected_only_in_3d.

    # Add widgets to viewer as separate dock widgets (following working example pattern)
    # Re-enable floating/movable on each dock widget so users can detach
    # and reposition panels away from the visualization viewport.
    def _add_floatable(widget, **kwargs):
        dw = viewer.window.add_dock_widget(widget, **kwargs)
        from bfs2.visualization.resolution_scale_widget import _apply_dock_features

        _apply_dock_features(dw)
        return dw

    _add_floatable(annotation_widget, area="right", name="Annotations")
    _add_floatable(summary_widget, area="right", name="Annotation Summary")
    _add_floatable(bulk_assign_widget, area="right", name="Bulk Assign")
    _add_floatable(edit_class_color_widget, area="right", name="Edit Class Colors")

    # Group Save / Load / Clear into a single dock panel so they don't
    # eat three separate dock slots in the right pane. The existing
    # magicgui @magicgui-decorated widgets still work correctly when
    # placed as children of a shared Container.
    from magicgui.widgets import Container as _ActionContainer

    save_load_clear_widget = _ActionContainer(
        widgets=[save_widget, load_widget, append_csv_widget, clear_widget],
        layout="vertical",
        labels=False,
    )
    _add_floatable(save_load_clear_widget, area="right", name="Save / Load / Clear")

    # Create predictions viewer widget if predictions_df is provided
    if predictions_df is None:
        # Loud, and at INFO. Absence used to show only as
        # "[DEBUG] predictions_df is None: True" hundreds of lines earlier,
        # so a log with no predictions activity at all was indistinguishable
        # from a broken View Predictions panel — and cost a round trip
        # diagnosing a panel that had never been created.
        print(
            "[INFO] View Predictions panel NOT created: no predictions loaded. "
            "Pass --predictions_file, or pick a predictions CSV in the Classify tab before launching."
        )
    if predictions_df is not None:
        predictions_widget = create_predictions_viewer_widget(
            viewer=viewer,
            labels_layer=_labels_layer_ref[0],
            predictions_df=predictions_df,
            state=state,
        )
        _add_floatable(predictions_widget, area="right", name="View Predictions")
        print(f"[INFO] Added predictions viewer with {len(predictions_df)} predictions")

        # Connect predictions table selection handler AFTER widget is added to dock
        try:
            # Find the table by type, not by position. `predictions_widget[6]`
            # was correct only for the current widget order, and this whole
            # block is wrapped in a `except Exception: print(WARN)` — so
            # inserting one widget above the table would silently disconnect
            # the row-click handler and the panel would just stop responding.
            from magicgui.widgets import Table as _Table

            pred_table = next((w for w in predictions_widget if isinstance(w, _Table)), None)
            if pred_table is None:
                raise RuntimeError("No Table in the predictions widget; the row-selection handler cannot be connected")
            native_pred_table = pred_table.native
            state._predictions_table_native = native_pred_table

            # Get the handler function from state (set by create_predictions_viewer_widget)
            on_table_selection_changed = getattr(state, "_predictions_selection_handler", None)
            if on_table_selection_changed is not None:
                if hasattr(native_pred_table, "itemSelectionChanged"):
                    native_pred_table.itemSelectionChanged.connect(on_table_selection_changed)

            # Connect canvas->predictions-row sync for every Labels layer so
            # clicking a mask highlights the matching prediction row (scene-,
            # timepoint-, and object-aware).
            _pred_sync_factory = getattr(state, "_make_sync_predictions_to_canvas_handler", None)
            if _pred_sync_factory is not None:
                import napari as _napari_pred

                for _layer in viewer.layers:
                    if isinstance(_layer, _napari_pred.layers.Labels):
                        try:
                            _layer.events.selected_label.connect(_pred_sync_factory(_layer))
                        except Exception as _exc:
                            print(f"[WARN] Could not connect predictions canvas sync for {_layer.name}: {_exc}")
        except Exception as e:
            # Loud: with this disconnected the View Predictions panel looks
            # normal and simply does nothing when a row is clicked, which is
            # indistinguishable from a logic bug in the handler itself.
            print(f"[ERROR] View Predictions row selection is DISCONNECTED: {e}")
            logger.error(f"Could not connect predictions table selection: {e}", exc_info=True)

    print(f"[INFO] Created annotation interface with {len(template.classes)} classes")
    print(f"[INFO] annotation_widget build: {ANNOTATION_WIDGET_BUILD}")
    print(f"[INFO] Keyboard shortcuts: {template.shortcuts}")
    print(f"[INFO] Default class for bulk annotation: '{template.class_names[0]}'")
    print("[INFO] Class colors can be edited in 'Edit Class Colors' panel")
    print("[TIP] To select objects: Press 'P' for picker tool, then click on a cell")
    print("[TIP] Or click a row in the Annotation Summary table to navigate to that cell")

    logger.info("Created annotation interface")

    return annotation_widget, state


def export_annotated_features(
    state: AnnotationState,
    output_path: str | Path | None = None,
) -> Any:  # pandas DataFrame
    """
    Export features with annotations for classifier training.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with manager and features
    output_path : Path, optional
        Output CSV path

    Returns
    -------
    df : DataFrame
        Features with annotation column
    """
    if state.features_df is None:
        raise ValueError("No features DataFrame available")

    if state.annotation_manager is None:
        raise ValueError("No annotation manager available")

    df = state.annotation_manager.merge_with_features(state.features_df)

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Exported annotated features to {output_path}")

    return df
