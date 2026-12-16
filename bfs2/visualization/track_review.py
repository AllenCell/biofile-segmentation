"""Napari dock that steps through a tracking-review CSV: one case, one tracker, one verdict at a time.

Generalized from the Fig 5 lattice curation viewer. Every row is shown in its own tracker's
masks and lineage (track IDs are only meaningful inside one tracker), the tracker's mask label
for the case is selected, and the verdict/class/notes fields write back to the CSV. Masks and
images are display-only.
"""

from __future__ import annotations

import textwrap
from typing import Any

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_data import (
    CLASSES,
    EDITABLE,
    AnnotationTable,
    case_tracker,
    display_label,
    timepoint,
)

xp = get_array_module("numpy")

SHORTCUTS = (
    "N / Alt+Right next | Alt+Left previous\n"
    "G good | X bad | C clear | Alt+U unsure\n"
    "Shift+S selected only | Alt+O context frame | Ctrl+S save"
)
OVERLAY_WIDTH = 90  # characters per line of a question written on the canvas
KEYS_SHORTCUTS = "N next  B back  G good  X bad  C clear  Alt+U unsure  Alt+O context frame"
_KEYS = {
    Qt.Key.Key_N: "N",
    Qt.Key.Key_B: "B",
    Qt.Key.Key_J: "J",
    Qt.Key.Key_K: "K",
    Qt.Key.Key_Y: "Y",
    Qt.Key.Key_G: "G",
    Qt.Key.Key_X: "X",
    Qt.Key.Key_C: "C",
    Qt.Key.Key_U: "U",
    Qt.Key.Key_S: "S",
    Qt.Key.Key_O: "O",
    Qt.Key.Key_Left: "Left",
    Qt.Key.Key_Right: "Right",
}
_MODIFIERS = (
    (Qt.KeyboardModifier.ControlModifier, "Ctrl+"),
    (Qt.KeyboardModifier.AltModifier, "Alt+"),
    (Qt.KeyboardModifier.ShiftModifier, "Shift+"),
)


def _plane(array: Any) -> Any:
    return array.compute() if hasattr(array, "compute") else xp.asarray(array)


class _Shortcuts(QObject):
    """App-wide filter so review keys win over napari's bindings, except while typing in a field."""

    def __init__(self, reviewer: Any):
        super().__init__(reviewer.window)
        self.reviewer = reviewer

    def eventFilter(self, obj, event):  # noqa: N802 - Qt override
        window = self.reviewer.window
        if obj is window and event.type() == QEvent.Type.Close:
            if not self.reviewer.save():
                event.ignore()
                return True
            QApplication.instance().removeEventFilter(self)
        if event.type() not in {QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride}:
            return False
        if not isinstance(obj, QWidget) or not (obj is window or window.isAncestorOf(obj)):
            return False
        prefix = "".join(name for mask, name in _MODIFIERS if event.modifiers() & mask)
        chord = prefix + _KEYS.get(event.key(), "")
        callback = self.reviewer.callbacks.get(chord)
        if callback is None:
            return False
        if prefix in ("", "Shift+"):  # plain and capital letters are what a field takes as text
            focus = obj
            while isinstance(focus, QWidget) and focus is not window:
                if (
                    isinstance(focus, (QLineEdit, QPlainTextEdit, QComboBox))
                    and not getattr(focus, "isReadOnly", lambda: False)()
                ):
                    return False  # letters typed into a field are text, not commands
                focus = focus.parentWidget()
        # A held key runs once (napari 0.10 delivers OS auto-repeat; see napari_keys.single_shot).
        if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
            callback()
        event.accept()
        return True


class TrackReviewer:
    """Review dock over already-added layers.

    ``tracker_layers`` and ``records`` are keyed by tracker name; ``records`` maps
    (timepoint, track_id) to that tracker's tracking_data.json record. With
    ``keys_only`` there is no dock: the question is written on the canvas, B goes
    back, the case's lineage is shown, and only the verdict is edited.
    """

    def __init__(
        self,
        viewer: Any,
        table: AnnotationTable,
        times: list[int],
        tracker_layers: dict[str, Any],
        records: dict[str, dict],
        *,
        scale: tuple[float, float, float, float],
        classes: tuple[str, ...] = CLASSES,
        segmentation: Any = None,
        lineage_layers: dict[str, Any] | None = None,
        ctc_origin: int = 0,
        keys_only: bool = False,
    ):
        self.viewer = viewer
        self.keys_only = keys_only
        self.window = viewer.window._qt_window
        self.table = table
        self.times = times
        self.origin = times[0]
        self.tracker_layers = tracker_layers
        self.records = records
        self.microns = xp.asarray(scale[1:])
        self.segmentation = segmentation
        self.lineage_layers = lineage_layers or {}
        self.ctc_origin = ctc_origin
        self.tracked = next(iter(tracker_layers.values()))
        self.index = 0
        self.shown = False  # nothing to save before the first case is on screen
        self.time = self.origin
        self.loading = False
        self.in_context = False
        self.dirty = False
        if segmentation is not None and "seg_label" not in table.frame:
            table.frame["seg_label"] = ""

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.row_selector = QSpinBox()
        self.row_selector.setRange(1, len(table.frame))
        layout.addWidget(self.row_selector)
        layout.addWidget(QLabel(SHORTCUTS))
        self.question = QPlainTextEdit()
        self.question.setReadOnly(True)
        self.question.setMaximumHeight(130)
        layout.addWidget(self.question)
        form = QFormLayout()
        self.fields: dict[str, Any] = {}
        for name in EDITABLE:
            if name in {"verdict", "annotation_class"}:
                field = QComboBox()
                field.setEditable(True)
                field.addItems(["", "good", "bad", "unsure"] if name == "verdict" else list(classes))
            elif name == "notes":
                field = QPlainTextEdit()
                field.setMaximumHeight(100)
            else:
                field = QLineEdit()
            self.fields[name] = field
            form.addRow(name.replace("_", " "), field)
        layout.addLayout(form)
        self.prior = QPlainTextEdit()
        self.prior.setReadOnly(True)
        self.prior.setMaximumHeight(150)
        layout.addWidget(QLabel("Previous human notes (context)"))
        layout.addWidget(self.prior)
        buttons = QHBoxLayout()
        self.callbacks = {
            "N": lambda: self.show(self.index + 1),
            "Alt+Right": lambda: self.show(self.index + 1),
            "Alt+Left": lambda: self.show(self.index - 1),
            "G": lambda: self.set_verdict("good"),
            "X": lambda: self.set_verdict("bad"),
            "C": lambda: self.set_verdict(""),
            "Alt+U": lambda: self.set_verdict("unsure"),
            "Shift+S": self.toggle_selected,
            "Alt+O": self.toggle_context,
            "Ctrl+S": self.save,
        }
        if self.keys_only:
            self.callbacks["B"] = self.callbacks["Alt+Left"]
        for label, chord in (
            ("Previous", "Alt+Left"),
            ("Next", "N"),
            ("Save", "Ctrl+S"),
            ("Context frame", "Alt+O"),
            ("Selected only", "Shift+S"),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _=False, c=chord: self.callbacks[c]())
            buttons.addWidget(button)
        layout.addLayout(buttons)

        points = xp.asarray([[t - self.origin, *p] for t, p in (table.position(i) for i in range(len(table.frame)))])
        labels = {}
        if self.keys_only and "track_ids" in table.frame:
            labels = {
                "features": {"track_ids": table.frame["track_ids"].to_numpy()},
                "text": {"string": "{track_ids}", "color": "magenta", "size": 9},
            }
        self.points = viewer.add_points(
            points,
            name="Review cases",
            scale=scale,
            size=7,
            face_color="transparent",
            border_color="magenta",
            projection_mode="rescale_spherical",
            **labels,
        )
        self.points.editable = False
        self.overlay = viewer.canvas.overlays.text
        self.overlay.visible = True
        self.shortcuts = _Shortcuts(self)  # parented to the window, so it lives as long as the viewer
        QApplication.instance().installEventFilter(self.shortcuts)
        self.row_selector.valueChanged.connect(lambda value: None if self.loading else self.show(value - 1))
        if not self.keys_only:
            viewer.window.add_dock_widget(self.widget, name="Track review", area="right")
        self.show(0)

    def _text(self, name: str) -> str:
        field = self.fields[name]
        if isinstance(field, QComboBox):
            return field.currentText()
        if isinstance(field, QPlainTextEdit):
            return field.toPlainText()
        return field.text()

    def _caption(self) -> str:
        row = self.table.frame.iloc[self.index]
        return (
            f"Case {self.index + 1}/{len(self.table.frame)} | {case_tracker(row, self.tracker_layers)} | T{self.time}"
        )

    def _write_overlay(self, detail: str) -> None:
        text = f"{self._caption()} | {detail}"
        if self.keys_only:  # the same three lines whatever happened last
            row = self.table.frame.iloc[self.index]
            question = textwrap.fill(f"{row.get('case_type', '')}  {row.get('question', '')}", OVERLAY_WIDTH)
            text = (
                f"{self._caption()} | tracks {row.get('track_ids', '')}"
                f"\n{question}"
                f"\nverdict: {self._text('verdict') or '-'}      ({KEYS_SHORTCUTS})"
            )
        self.overlay.text = text

    def save(self) -> bool:
        """Write pending edits. False when the sheet could not be written: the edits stay pending."""
        if not self.shown or self.loading:
            return True
        changes = {name: self._text(name) for name in self.fields}
        if any(self.table.frame.at[self.index, name] != value for name, value in changes.items()):
            for name, value in changes.items():
                self.table.frame.at[self.index, name] = value
            self.dirty = True
        if self.dirty:
            try:
                path = self.table.save()
            except OSError as error:
                # Reported here, not raised: an exception leaving a Qt key handler aborts the viewer.
                self.viewer.status = self.overlay.text = f"Annotations could not be saved: {error}"
                return False
            self.dirty = False
            self.viewer.status = f"Saved annotations to {path}"
        self._write_overlay(f"verdict: {self._text('verdict') or '-'}")
        return True

    def move_frame(self, t: int) -> None:
        if t not in self.times:
            self.viewer.status = f"T{t} is outside this run (T{self.times[0]}-T{self.times[-1]})"
            return
        row = self.table.frame.iloc[self.index]
        tag = case_tracker(row, self.tracker_layers)
        selected_only = self.tracked.show_selected_label
        self.tracked = self.tracker_layers[tag]
        self.tracked.show_selected_label = selected_only
        for name, layer in self.tracker_layers.items():
            layer.visible = name == tag
        for name, layer in self.lineage_layers.items():
            if name != tag:
                layer.visible = False
            elif self.keys_only:
                layer.visible = True
        _, coords = self.table.position(self.index)
        # z = 2.75 of 3 planes is inside the volume and rounds to 3: show the last plane.
        z = min(round(coords[0]), self.tracked.data.shape[1] - 1)
        self.viewer.dims.set_current_step(0, t - self.origin)
        self.viewer.dims.set_current_step(1, z)
        camera = self.viewer.scene.camera
        camera.center = tuple(coords * self.microns)
        camera.zoom = max(camera.zoom, 3)
        self.tracked.selected_label = display_label(row, self.records[tag], t)
        if self.segmentation is not None:
            # Segmentation IDs are not track IDs: select the label that overlaps the selected mask most.
            masks = _plane(self.tracked.data[t - self.origin, z])
            labels, counts = xp.unique(
                _plane(self.segmentation.data[t - self.origin, z])[masks == self.tracked.selected_label],
                return_counts=True,
            )
            valid = labels > 0
            self.segmentation.selected_label = int(labels[valid][xp.argmax(counts[valid])]) if valid.any() else 0
            if t == int(float(row["timepoint"])):
                self.table.frame.at[self.index, "seg_label"] = str(self.segmentation.selected_label)
        self.time = t
        self.viewer.layers.selection.active = self.tracked
        self._write_overlay(f"tracks {row.get('track_ids', '')} | mask label {self.tracked.selected_label}")

    def show(self, index: int) -> None:
        if not self.save():  # stay on the case whose edits could not be written
            self.loading = True
            self.row_selector.setValue(self.index + 1)  # the row box may already show the row asked for
            self.loading = False
            return
        self.loading = True
        self.index = index % len(self.table.frame)
        row = self.table.frame.iloc[self.index]
        self.row_selector.setValue(self.index + 1)
        for name, field in self.fields.items():
            if isinstance(field, QComboBox):
                field.setCurrentText(row[name])
            elif isinstance(field, QPlainTextEdit):
                field.setPlainText(row[name])
            else:
                field.setText(row[name])
        self.heading.setText(
            f"Case {self.index + 1}/{len(self.table.frame)}: {row.get('tracker', '')} {row.get('case_type', '')}\n{row.get('status', '')}"
        )
        self.question.setPlainText(f"{row.get('question', '')}\n{row.get('evidence', '')}")
        self.prior.setPlainText(row.get("prior_notes", ""))
        self.in_context = False
        self.points.selected_data = {self.index}
        self.shown = True
        self.loading = False
        self.move_frame(self.table.position(self.index)[0])

    def toggle_context(self) -> None:
        """Jump to the row's ``compare_with`` frame (else the previous frame) and back."""
        row = self.table.frame.iloc[self.index]
        self.in_context = not self.in_context
        t = self.table.position(self.index)[0]
        if self.in_context:
            target = row.get("compare_with", "")
            t = timepoint(target, self.ctc_origin) if target else t - 1
        self.move_frame(t)

    def toggle_selected(self) -> None:
        active = self.viewer.layers.selection.active
        layer = active if hasattr(active, "show_selected_label") else self.tracked
        layer.show_selected_label = not layer.show_selected_label

    def set_verdict(self, value: str) -> None:
        self.fields["verdict"].setCurrentText(value)
        self.save()
