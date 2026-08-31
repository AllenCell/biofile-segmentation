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
from pathlib import Path
from typing import TYPE_CHECKING, Any

from magicgui import magicgui
from magicgui.widgets import CheckBox, Container, Label, PushButton, Table

if TYPE_CHECKING:
    import napari

logger = logging.getLogger(__name__)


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
    from qtpy.QtGui import QBrush, QColor, QFont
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
                option.palette.setColor(option.palette.Highlight, bg)
                option.palette.setColor(option.palette.HighlightedText, selection_fg)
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
                option.palette.setColor(option.palette.Text, selection_fg)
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


def _make_numeric_sort_proxy_model(numeric_columns: set[str]):
    """Factory: QSortFilterProxyModel subclass that sorts given columns numerically.

    Without this, Qt sorts DisplayRole strings lexicographically — "10" sorts
    before "2", which is wrong for Object ID / Track ID / Timepoint. Scene ID
    stays as a string sort (alphanumeric scene names like "Pos0", "Pos1",
    "plate1_A1_P0" should stay in natural string order).
    """
    from qtpy.QtCore import QSortFilterProxyModel

    class _NumericSortProxyModel(QSortFilterProxyModel):
        def lessThan(self, left, right):  # type: ignore[override]
            model = self.sourceModel()
            if model is None:
                return super().lessThan(left, right)
            try:
                header = model.headerData(left.column(), 1, 0)
                col_name = str(header) if header is not None else ""
            except Exception:
                col_name = ""
            left_val = left.data()
            right_val = right.data()
            if col_name in numeric_columns:
                try:
                    return float(left_val) < float(right_val)
                except (TypeError, ValueError):
                    pass
            # Fall back to string comparison (handles Scene ID, class names)
            return str(left_val or "") < str(right_val or "")

    return _NumericSortProxyModel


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

    def _on_export_annotations():
        try:
            from bfs2.visualization import contact_sheet_app

            print("[INFO] Building annotation contact sheets (this may take a while)...")
            summary = contact_sheet_app.export_annotations(state)
            print(
                f"[INFO] Annotation contact sheets: {summary.get('n_objects', 0)} objects, "
                f"{summary.get('n_skipped', 0)} skipped -> {summary.get('version_dir')}"
            )
        except Exception as exc:
            print(f"[ERROR] Annotation contact-sheet export failed: {exc}")
            import traceback

            traceback.print_exc()

    annotation_export_btn.changed.connect(_on_export_annotations)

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
) -> tuple[Any, Any, AnnotationState]:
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
        import re
        from datetime import datetime

        if state.annotation_manager.save_path:
            # Sync class colors from state to annotation_manager before saving
            state_colors = getattr(state, "_class_colors", {})
            if state_colors:
                state.annotation_manager.class_colors = state_colors.copy()

            # Build a new path with a fresh timestamp.  Strip any
            # existing ``_YYYYMMDD_HHMMSS`` suffix first so we don't
            # accumulate multiple timestamps.
            original = state.annotation_manager.save_path
            stem = original.stem
            stem = re.sub(r"_\d{8}_\d{6}$", "", stem)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_path = original.parent / f"{stem}_{timestamp}{original.suffix}"

            state.annotation_manager.save(new_path)
            # Update save_path so the UI reflects the latest file
            state.annotation_manager.save_path = new_path
            n_annotations = len(state.annotation_manager)
            print(f"[INFO] Saved {n_annotations} annotations to {new_path}")
        else:
            print("[WARN] No save path configured")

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
                    visible_annotations = getattr(state, "_summary_visible_annotations", None)
                    if not visible_annotations:
                        visible_annotations = state.annotation_manager.get_all_annotations()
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

    return annotation_widget, save_widget, load_widget, clear_widget, bulk_assign_widget, edit_class_color_widget, state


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
            state.viewer.bind_key(shortcut, make_handler(class_name), overwrite=True)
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

    # Configure table with sorting support
    _proxy_model = [None]  # Store proxy model for use in selection handler
    try:
        native = pred_table.native
        from qtpy.QtWidgets import QAbstractItemView, QSizePolicy

        # Generous minimum height so many predictions are visible without
        # requiring manual resize. Safe to use setMinimumHeight here because
        # _apply_dock_features removes FramelessWindowHint on floating docks,
        # letting the OS handle drag/resize via a native frame. The Expanding
        # size policy + stretch factor on the container ensure the table
        # still grows beyond this minimum when the dock is resized larger.
        native.setMinimumHeight(400)
        native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Enable sorting via a numeric-aware proxy model so clicking Object ID
        # / Timepoint / Confidence headers sorts numerically ("10" after "2"),
        # not as strings.
        proxy_cls = _make_numeric_sort_proxy_model({"Object ID", "Timepoint", "Confidence"})
        proxy_model = proxy_cls()
        proxy_model.setSourceModel(native.model())
        native.setModel(proxy_model)
        native.setSortingEnabled(True)

        header = native.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
            header.setSectionsClickable(True)
        native.setSelectionMode(QAbstractItemView.ExtendedSelection)
        native.setSelectionBehavior(QAbstractItemView.SelectRows)
        # Same high-contrast selected-row styling as the annotation summary
        # so mask-click sync lands on an obvious orange row here too.
        _apply_selected_row_highlight(native)
        _proxy_model[0] = proxy_model
    except Exception as e:
        logger.debug(f"Could not configure predictions table: {e}")

    def _reattach_pred_proxy():
        """Re-install the proxy model after a pred_table.value reassignment.

        magicgui's Table builds a new source model on every .value set, which
        detaches our proxy — sorting by column headers and our source/proxy
        row mapping silently stop working. Rebind after every filter update.
        """
        try:
            native = pred_table.native
            if _proxy_model[0] is None:
                return
            current = native.model()
            if current is _proxy_model[0]:
                return
            _proxy_model[0].setSourceModel(current)
            native.setModel(_proxy_model[0])
            native.setSortingEnabled(True)
            # setModel can reset/invalidate the view's current style delegates
            # on some Qt backends. Re-apply the selected-row stylesheet so
            # the high-contrast highlight survives every filter update.
            _apply_selected_row_highlight(native)
        except Exception as exc:
            logger.debug(f"Could not reattach predictions proxy model: {exc}")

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

    def apply_prediction_colors():
        """Apply prediction-based coloring to the labels layer."""
        from napari.utils.colormaps import DirectLabelColormap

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
                if hasattr(current_ll, "show_selected_label") and current_ll.show_selected_label:
                    current_ll.show_selected_label = False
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
            color_map[None] = np.array([0.45, 0.45, 0.45, 0.85], dtype=np.float32)

            scene_info = f", scene={current_scene}" if has_scene_id and current_scene else ""
            print(
                f"[INFO] Applying prediction colors for {len(color_map) - 1} "
                f"classified objects at t={storage_t}{scene_info}"
            )

            # Apply colormap — same two-step pattern as
            # highlight_selected_objects on the annotation-summary side so
            # the two panes behave identically.
            applied = False
            try:
                direct_cmap = DirectLabelColormap(color_dict=color_map)
                current_ll.colormap = direct_cmap
                applied = True
                print(f"[INFO] Applied prediction coloring for {len(filtered)} cells at t={storage_t}{scene_info}")
            except Exception as cmap_err:
                print(f"[DEBUG] DirectLabelColormap failed: {cmap_err}")
                # Fallback for older napari where DirectLabelColormap
                # signature / acceptance differs — setting the .color
                # property with the same dict still works.
                try:
                    current_ll.color = color_map
                    applied = True
                    print("[INFO] Applied prediction coloring via color dict fallback")
                except Exception as color_err:
                    print(f"[WARN] Prediction colormap fallback also failed: {color_err}")

            # Force a repaint so the colormap actually takes effect on
            # screen without needing a manual canvas interaction.
            if applied:
                try:
                    current_ll.refresh()
                except Exception as refresh_err:
                    logger.debug(f"labels_layer.refresh() failed: {refresh_err}")

        except Exception as e:
            print(f"[ERROR] Failed to apply prediction colors: {e}")
            import traceback

            traceback.print_exc()

    def restore_original_colors():
        """Restore the original colormap."""
        try:
            current_ll = _get_labels_layer()
            if _original_colormap[0] is not None and current_ll is not None:
                current_ll.colormap = _original_colormap[0]
                print("[INFO] Restored original colors")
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
    _last_t = [None]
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
        # Pre-sort so the default (unsorted) order groups by (scene_id,
        # object_id, timepoint). Combined with Qt's stable sort, clicking the
        # Scene ID header keeps within-scene rows in (object_id, timepoint)
        # order instead of arbitrary dataframe order.
        if len(filtered) > 0:
            sort_cols = []
            if has_scene_id and "scene_id" in filtered.columns:
                sort_cols.append("scene_id")
            sort_cols += [c for c in ("object_id", "timepoint") if c in filtered.columns]
            if sort_cols:
                filtered = filtered.sort_values(sort_cols, kind="stable")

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
        _reattach_pred_proxy()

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
        from napari.utils.colormaps import DirectLabelColormap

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
                if hasattr(current_ll, "show_selected_label") and current_ll.show_selected_label:
                    current_ll.show_selected_label = False
            except Exception as ssl_err:
                logger.debug(f"Could not disable show_selected_label: {ssl_err}")

            class_colors = get_class_colors()

            color_map = {}
            for obj_id, class_label in zip(selected_object_ids, class_labels, strict=False):
                color = class_colors.get(class_label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                color_map[int(obj_id)] = np.array(color, dtype=np.float32)
            color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

            if _original_colormap[0] is None:
                _original_colormap[0] = current_ll.colormap

            try:
                direct_cmap = DirectLabelColormap(color_dict=color_map)
                current_ll.colormap = direct_cmap
                _showing_selected_rows[0] = True
                print(f"[INFO] Predictions: applied DirectLabelColormap with {len(color_map) - 1} colors + default")
            except Exception as cmap_err:
                print(f"[DEBUG] DirectLabelColormap failed: {cmap_err}")
                # Fallback: set the color property directly (older napari)
                try:
                    current_ll.color = color_map
                    _showing_selected_rows[0] = True
                    print("[INFO] Predictions: applied color dict directly")
                except Exception as color_err:
                    print(f"[WARN] Predictions: color dict fallback failed: {color_err}")

            if selected_object_ids:
                current_ll.selected_label = int(selected_object_ids[0])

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

    # Handle table row click to navigate to cell and highlight selected
    def on_table_selection_changed():
        """Navigate to selected prediction and highlight only selected objects."""
        try:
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
                name = model.headerData(c, 1, 0)  # Qt.Horizontal=1, Qt.DisplayRole=0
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
                viewer.dims.set_current_step(axis=0, value=viewer_t)

            # Navigate to Z plane of the selected object (best-effort).
            if selected_object_ids:
                try:
                    data = _get_labels_layer().data
                    viewer_t_z = first_timepoint - 1 if first_timepoint is not None else 0
                    if data.ndim == 4:
                        vol = data[viewer_t_z]
                    else:
                        vol = data
                    if hasattr(vol, "compute"):
                        vol = vol.compute()
                    mask = vol == selected_object_ids[0]
                    if mask.any():
                        from scipy import ndimage

                        z_center = ndimage.center_of_mass(mask)[0]
                        viewer.dims.set_current_step(axis=1, value=int(round(z_center)))
                except Exception:
                    pass  # Z navigation is best-effort

            # Highlight only selected objects with class colors
            highlight_selected_predictions(selected_object_ids, selected_class_labels)

        except Exception as e:
            print(f"[ERROR] Failed to handle prediction selection: {e}")
            import traceback

            traceback.print_exc()

    # Store the selection handler in state so it can be connected after widget is docked
    # This mirrors how the annotation summary table works - connection happens in create_full_annotation_interface
    state._predictions_selection_handler = on_table_selection_changed
    state._predictions_table = pred_table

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
    _pred_syncing = [False]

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
                    name = model.headerData(c, 1, 0)  # Qt.Horizontal, Qt.DisplayRole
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
    _default_model = str(getattr(_vis_state_for_export, "model_name", None) or "predictions")
    export_model_name = LineEdit(value=_default_model, label="Model name")
    export_max_count = SpinBox(value=100, min=0, max=1000000, label="Max objects")
    export_prob_min = FloatSpinBox(value=0.0, min=0.0, max=1.0, step=0.05, label="Prob min")
    export_prob_max = FloatSpinBox(value=1.0, min=0.0, max=1.0, step=0.05, label="Prob max")
    export_predictions_btn = PushButton(text="Export contact sheets (predictions)")

    def _on_export_predictions():
        try:
            from bfs2.visualization import contact_sheet_app

            print("[INFO] Building prediction contact sheets (this may take a while)...")
            summary = contact_sheet_app.export_predictions(
                state,
                prob_min=float(export_prob_min.value),
                prob_max=float(export_prob_max.value),
                max_count=int(export_max_count.value),
                model_name=str(export_model_name.value) or None,
            )
            print(
                f"[INFO] Prediction contact sheets: {summary.get('n_objects', 0)} objects, "
                f"{summary.get('n_skipped', 0)} skipped -> {summary.get('version_dir')}"
            )
        except Exception as exc:
            print(f"[ERROR] Prediction contact-sheet export failed: {exc}")
            import traceback

            traceback.print_exc()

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
    annotation_widget, save_widget, load_widget, clear_widget, bulk_assign_widget, edit_class_color_widget, state = (
        create_annotation_widgets(
            viewer=viewer,
            labels_layer=labels_layer,
            template=template,
            save_path=save_path_obj,
            on_annotation_change=on_annotation_change,
            update_summary_func=None,  # Will be set below
        )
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

        def highlight_selected_objects(selected_object_ids, class_labels):
            """Highlight multiple objects with class-specific colors on labels layer.

            Uses napari's direct colormap (color dict) to set per-label colors.
            The color dict maps label values to RGBA colors.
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
                    if hasattr(_ll, "show_selected_label") and _ll.show_selected_label:
                        _ll.show_selected_label = False
                except Exception as ssl_err:
                    logger.debug(f"Could not disable show_selected_label: {ssl_err}")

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
                color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

                print(f"[DEBUG] Color map for {len(selected_object_ids)} objects (+ default)")

                # Store original colormap if not already stored
                if _original_colormap[0] is None:
                    _original_colormap[0] = _ll.colormap

                # Create a DirectLabelColormap with the custom colors
                # This maps specific label IDs to specific colors
                try:
                    # Try using DirectLabelColormap (napari >= 0.4.18)
                    direct_cmap = DirectLabelColormap(color_dict=color_map)
                    _ll.colormap = direct_cmap
                    print(f"[DEBUG] Applied DirectLabelColormap with {len(color_map) - 1} colors + default")
                except Exception as cmap_err:
                    print(f"[DEBUG] DirectLabelColormap failed: {cmap_err}")
                    # Fallback: try setting color property directly
                    # In newer napari, this should work with a dict
                    try:
                        _ll.color = color_map
                        print("[DEBUG] Applied color dict directly")
                    except Exception as color_err:
                        print(f"[DEBUG] Direct color dict failed: {color_err}")

                # Set first selected as the "active" one
                _ll.selected_label = selected_object_ids[0]

                # Force refresh of the labels layer to ensure colormap is applied
                try:
                    _ll.refresh()
                    print("[DEBUG] Forced labels_layer.refresh()")
                except Exception as refresh_err:
                    print(f"[DEBUG] labels_layer.refresh() failed: {refresh_err}")

                print(f"[INFO] Highlighted {len(selected_object_ids)} objects with class colors")
                print(
                    f"[DEBUG] Color map sample: {[(k, list(v) if hasattr(v, '__iter__') else v) for k, v in list(color_map.items())[:3]]}"
                )

            except Exception as e:
                print(f"[WARN] Could not highlight objects with colors: {e}")
                import traceback

                traceback.print_exc()
                # Fallback: just select first object
                if selected_object_ids:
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
                    if hasattr(_ll, "show_selected_label") and _ll.show_selected_label:
                        _ll.show_selected_label = False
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
            _ll = _labels_layer_ref[0]
            try:
                if _original_colormap[0] is not None and _ll is not None:
                    _ll.colormap = _original_colormap[0]
            except Exception as e:
                logger.debug(f"Could not restore colormap: {e}")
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

        def sync_canvas_to_table_selection():
            """When user clicks rows in the table, update the canvas selection."""
            print(f"[DEBUG] sync_canvas_to_table_selection called, _syncing[0]={_syncing[0]}")
            if _syncing[0]:
                print("[DEBUG] Returning early due to _syncing flag")
                return  # Prevent recursion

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
            # the row indices line up with what the user sees. Fall back to
            # the raw list if the cache hasn't been populated yet.
            visible_annotations = getattr(state, "_summary_visible_annotations", None)
            if not visible_annotations:
                visible_annotations = state.annotation_manager.get_all_annotations()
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
                if first_timepoint is not None and viewer.dims.ndim >= 1:
                    viewer_t = max(0, first_timepoint - 1)
                    viewer.dims.set_current_step(axis=0, value=viewer_t)

                # Navigate to the Z-plane of the first selected object so a row
                # click jumps to the slice where the cell actually is, not just
                # its timepoint — mirrors the predictions table. Best-effort:
                # any failure here must not block selection/highlighting.
                _nav_ll = _labels_layer_ref[0]
                if selected_object_ids and _nav_ll is not None:
                    try:
                        from scipy import ndimage

                        _data = _nav_ll.data
                        _t_idx = max(0, first_timepoint - 1) if first_timepoint is not None else 0
                        _vol = _data[_t_idx] if getattr(_data, "ndim", 0) == 4 else _data
                        if hasattr(_vol, "compute"):
                            _vol = _vol.compute()
                        _mask = _vol == selected_object_ids[0]
                        if _mask.any() and viewer.dims.ndim >= 2:
                            _z_center = ndimage.center_of_mass(_mask)[0]
                            viewer.dims.set_current_step(axis=1, value=int(round(_z_center)))
                    except Exception:
                        pass  # Z navigation is best-effort

                # Highlight only the current-scene (relevant) objects with
                # class-specific colors.
                highlight_selected_objects(selected_object_ids, selected_class_labels)

                # Update class dropdown if first annotation exists
                if selected_class_labels:
                    annotation_widget.selected_class.value = selected_class_labels[0]

            finally:
                _syncing[0] = False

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
                    # Background selected - optionally clear table selection
                    print(f"[DEBUG] Background selected (id <= 0) on {layer_name}, clearing table selection")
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
                # corresponds to table row i in the source model. Falls back
                # to the full list if the cache hasn't populated yet.
                visible_annotations = getattr(state, "_summary_visible_annotations", None)
                if not visible_annotations:
                    visible_annotations = state.annotation_manager.get_all_annotations()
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
    _last_summary_t = [None]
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

    # Note: show_selected_label is left entirely under user control — clicking a
    # mask no longer toggles it, so all masks stay visible/selectable while annotating.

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
        widgets=[save_widget, load_widget, clear_widget],
        layout="vertical",
        labels=False,
    )
    _add_floatable(save_load_clear_widget, area="right", name="Save / Load / Clear")

    # Create predictions viewer widget if predictions_df is provided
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
            # predictions_widget is a Container - table is at index 6
            # (info, dist, checkbox, show_timepoint, show_scene, clear, table)
            pred_table = predictions_widget[6]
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
            print(f"[WARN] Could not connect predictions table selection: {e}")

    print(f"[INFO] Created annotation interface with {len(template.classes)} classes")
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
