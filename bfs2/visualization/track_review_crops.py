"""Cropped-box layout of ``bfs review-tracks``: each case is a short movie of a small box.

The frames around a case are read into memory as one box around the case position, so the
time and z sliders respond at once, which a full-size lazy volume does not. A verdict key
saves and opens the next case. Only ``verdict`` and ``notes`` are edited.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from qtpy.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review import _Shortcuts
from bfs2.visualization.track_review_data import TrackReviewData, display_label
from bfs2.visualization.track_review_page import case_frames, case_view, plane_reader

xp = get_array_module("numpy")

MAX_PLANES = 97  # planes read per frame; a deeper box skips planes
SHORTCUTS = (
    "G or Shift+Y good | X or Shift+N bad | U unsure\n"
    "(a verdict saves and opens the next case)\n"
    "C clear | N or Shift+J next | B or Shift+K previous"
)


class CropReviewer:
    """Review dock that replaces the viewer's layers with one case's box at a time."""

    def __init__(self, viewer: Any, data: TrackReviewData, row: int = 0):
        self.viewer = viewer
        self.window = viewer.window._qt_window
        self.data = data
        self.table = data.table
        self.index = 0
        self.frames: list[int] = []
        self.case_time = data.times[0]
        self.context_time: int | None = None
        self.shown = False  # nothing to save before the first case is on screen
        self.loading = False
        self.dirty = False

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(QLabel(SHORTCUTS))
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("notes (saved with the verdict)")
        layout.addWidget(self.notes)
        self.callbacks = {
            "G": lambda: self.set_verdict("good"),
            "Shift+Y": lambda: self.set_verdict("good"),
            "X": lambda: self.set_verdict("bad"),
            "Shift+N": lambda: self.set_verdict("bad"),
            "U": lambda: self.set_verdict("unsure"),
            "C": lambda: self.set_verdict(""),
            "N": lambda: self.show(self.index + 1),
            "Shift+J": lambda: self.show(self.index + 1),
            "B": lambda: self.show(self.index - 1),
            "Shift+K": lambda: self.show(self.index - 1),
            "Ctrl+S": self.save,
        }
        for label, chord in (("good", "G"), ("bad", "X"), ("unsure", "U"), ("Next", "N"), ("Previous", "B")):
            button = QPushButton(f"{label}  ({chord})")
            button.clicked.connect(lambda _=False, c=chord: self.callbacks[c]())
            layout.addWidget(button)
        layout.addStretch()
        self.overlay = viewer.canvas.overlays.text
        self.overlay.visible = True
        self.shortcuts = _Shortcuts(self)  # parented to the window, so it lives as long as the viewer
        QApplication.instance().installEventFilter(self.shortcuts)
        viewer.window.add_dock_widget(self.widget, name="Track review (crops)", area="right")
        viewer.dims.events.current_step.connect(lambda _event: self._write_text())
        # Resume at the first case that has no verdict yet, from ``row`` on.
        verdicts = self.table.frame["verdict"].tolist()
        self.show(next((i for i in range(row, len(verdicts)) if not verdicts[i]), row))

    def save(self) -> bool:
        """Write pending edits. False when the sheet could not be written: the edits stay pending."""
        if not self.shown or self.loading:
            return True
        if self.table.frame.at[self.index, "notes"] != self.notes.text():
            self.table.frame.at[self.index, "notes"] = self.notes.text()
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
        return True

    def _box(self, layer: Any, frame: int, window: Any) -> Any:
        with plane_reader(layer, self.data.times.index(frame)) as read:
            return window.read(read, self.data.shape, layer.dtype)

    def show(self, index: int) -> None:
        if not self.save():  # stay on the case whose edits could not be written
            return
        data, manifest = self.data, self.data.manifest
        index %= len(self.table.frame)
        row = self.table.frame.iloc[index]
        case = case_view(data, index)
        # The box is scrolled in z, so it holds more planes than a review-page picture does.
        step = max(1, math.ceil((2 * case.half_um / manifest.voxel_z_um + 1) / MAX_PLANES))
        half_z = max(1, round(case.half_um / (manifest.voxel_z_um * step)))
        window = replace(case.window, planes=half_z, step=step)
        scale = (1.0, manifest.voxel_z_um * step, manifest.voxel_xy_um, manifest.voxel_xy_um)
        frames = [frame for frame in case_frames(case.t, case.context_t, data.times) if frame in data.times]
        masks = data.masks[case.tracker]
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs = [
                    [pool.submit(self._box, layer, frame, window) for frame in frames] for layer in (data.image, masks)
                ]
                image, labels = (xp.stack([job.result() for job in layer_jobs]) for layer_jobs in jobs)
        except Exception as error:
            if not self.shown:  # no case on screen yet: the review cannot start
                raise
            # Reported here, not raised: an exception leaving a Qt key handler aborts the viewer.
            self.viewer.status = self.overlay.text = f"Case {index + 1} could not be read: {error}"
            return
        centre = (frames.index(case.t), half_z, window.half, window.half)
        low, high = (float(v) for v in xp.percentile(image[centre[0]], [1, 99.8]))
        if high <= low:  # a box that lies mostly outside a small volume is nearly all padding
            low, high = float(image[centre[0]].min()), float(image[centre[0]].max())

        # Only now: a frame that could not be read leaves the reviewer on the case it still shows.
        self.index, self.frames, self.case_time, self.context_time = index, frames, case.t, case.context_t
        self.loading = True  # the layers below move the sliders; the text is written once at the end
        viewer = self.viewer
        viewer.layers.clear()
        viewer.add_image(image, name=manifest.image_name, scale=scale, contrast_limits=(low, max(high, low + 1)))
        tracked = viewer.add_labels(labels, name=f"{case.tracker} tracked masks", scale=scale, opacity=0.4)
        tracked.editable = False
        tracked.selected_label = display_label(row, data.tracks[case.tracker][2])
        viewer.add_points(
            [centre],
            name="Case position",
            scale=scale,
            size=0.8 * window.half,
            face_color="transparent",
            border_color="white",
            border_width=0.04,
        ).editable = False
        viewer.dims.ndisplay = 2
        viewer.dims.set_current_step(0, centre[0])
        viewer.dims.set_current_step(1, centre[1])
        viewer.reset_view()
        viewer.layers.selection.active = tracked
        self.notes.setText(row["notes"])
        self.shown = True
        self.loading = False
        self._write_text()

    def _write_text(self) -> None:
        if self.loading or not self.frames:
            return
        row = self.table.frame.iloc[self.index]
        frame = self.frames[min(int(self.viewer.dims.current_step[0]), len(self.frames) - 1)]
        role = ""
        if frame == self.case_time:
            role = " (case frame)"
        elif frame == self.context_time:
            role = " (context frame)"
        done = int((self.table.frame["verdict"] != "").sum())
        head = (
            f"Case {self.index + 1}/{len(self.table.frame)} ({done} with a verdict) | "
            f"{row.get('tracker', '')} {row.get('case_type', '')} | T{frame}{role}"
        )
        tail = f"tracks {row.get('track_ids', '')} | verdict: {row['verdict'] or '-'}"
        self.overlay.text = f"{head}\n{tail}"  # the canvas is narrow beside the dock, which holds the rest
        self.status.setText(f"{head}\n{row.get('question', '')}\n{tail}\n{row.get('evidence', '')}")

    def set_verdict(self, value: str) -> None:
        if self.table.frame.at[self.index, "verdict"] != value:
            self.table.frame.at[self.index, "verdict"] = value
            self.dirty = True
        if value:
            self.show(self.index + 1)  # saves first
        elif self.save():
            self._write_text()
