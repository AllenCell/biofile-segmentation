"""Napari membrane reviewer: shared points and optional full-perimeter guides."""

from __future__ import annotations

from pathlib import Path

from bfs2.utils.xp import get_array_module
from bfs2.visualization.membrane_review_data import STATES, ReviewTable, load_manifest
from bfs2.visualization.napari_keys import single_shot

xp = get_array_module("numpy")


class MembraneReviewer:
    def __init__(self, viewer, manifest_path, csv_path):
        from qtpy.QtWidgets import (
            QComboBox,
            QHBoxLayout,
            QLabel,
            QMessageBox,
            QPushButton,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )

        self.viewer = viewer
        self.root = Path(manifest_path).parent
        self.manifest = load_manifest(manifest_path)
        self.cases = self.manifest["cases"]
        self.perimeter = self.manifest.get("review_geometry") == "perimeter"
        self.shared = self.manifest.get("annotation_mode") == "shared"
        self.table = ReviewTable(csv_path, self.cases, shared=self.shared)
        self.index = 0
        self.condition = "restored"
        self.model = "cpsam"
        self.outlines = False
        self.selected_only = True
        self.busy = True
        self.message_box = QMessageBox
        panel = QWidget()
        panel.setMinimumWidth(340)
        layout = QVBoxLayout(panel)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.selector = QComboBox()
        for c in self.cases:
            self.selector.addItem(f"{c['case_id']} | {c['depth_band']}")
        self.selector.currentIndexChanged.connect(self.show_case)
        layout.addWidget(self.selector)
        if self.perimeter:
            self.cell_starts = [i for i, c in enumerate(self.cases) if c["angle_deg"] == 0]
            self.cell_selector = QComboBox()
            for i in self.cell_starts:
                c = self.cases[i]
                self.cell_selector.addItem(f"{c['plane_id']} | {c['depth_band']}")
            self.cell_selector.currentIndexChanged.connect(lambda j: self.show_case(self.cell_starts[j]))
            layout.addWidget(self.cell_selector)
        instruction = QLabel(
            "Click around the membrane in the target XY plane. Each click selects the nearest "
            "15-degree guide and saves that point; other guides retain their points. "
            "A second click near that guide replaces its point. Points are never snapped. "
            "N / Shift+N: next / previous guide. Alt+N / Alt+Shift+N: next / previous cell. "
            "F2 swaps raw/restored; annotate the true boundary ONCE. "
            "F6/F7 mark the selected guide unclear; skip other guides if short of time."
            if self.perimeter
            else "Click the CENTRE of the membrane band where it crosses the cyan guide. "
            "Do not follow a model outline. A new click replaces the previous point.\n"
            + (
                "F2 swaps images; ONE point and verdict are shared. Use either image to locate it. "
                if self.shared
                else "F2 swaps raw/restored; annotate each separately, or mark unclear. "
            )
            + "Scroll Z / use F9 for orthogonal context. All changes save automatically."
        )
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        nav = QHBoxLayout()
        for text, callback in [
            ("Previous (Shift+N)", lambda: self.move(-1)),
            ("Next (N)", lambda: self.move(1)),
        ]:
            b = QPushButton(text)
            b.clicked.connect(callback)
            nav.addWidget(b)
        layout.addLayout(nav)
        for text, callback in [
            ("Raw / restored (F2)", self.toggle_image),
            ("Show / hide model outlines (F3)", self.toggle_outlines),
            ("CPSAM / cpdino outlines (F4)", self.toggle_model),
            ("Selected cell / neighbors (F5)", self.toggle_selected),
            ("Ambiguous boundary (F6)", lambda: self.set_verdict("ambiguous")),
            ("Cannot locate boundary (F7)", lambda: self.set_verdict("no_visible_boundary")),
            ("Return to target XY plane (F8)", self.target_plane),
            ("XY / XZ / YZ (F9)", self.cycle_plane),
            ("Clear current point (Alt+Delete)", self.clear_point),
        ]:
            b = QPushButton(text)
            b.clicked.connect(callback)
            layout.addWidget(b)
        self.verdict = QComboBox()
        self.verdict.addItems(STATES)
        self.verdict.currentTextChanged.connect(self.set_verdict)
        layout.addWidget(QLabel("Shared boundary verdict" if self.shared else "Current image verdict"))
        layout.addWidget(self.verdict)
        self.confidence = QComboBox()
        self.confidence.addItems(["", "high", "medium", "low"])
        self.confidence.currentTextChanged.connect(lambda _: self.save_current())
        layout.addWidget(QLabel("Confidence (optional)"))
        layout.addWidget(self.confidence)
        self.notes = QTextEdit()
        self.notes.setPlaceholderText("Optional notes: wrong cell, broad band, missing arc, etc.")
        self.notes.setMaximumHeight(90)
        self.notes.textChanged.connect(self.save_notes)
        layout.addWidget(self.notes)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Membrane annotations", area="right")
        self.panel = panel
        self.bindings = {
            "N": lambda: self.move(1),
            "Shift-N": lambda: self.move(-1),
            "F2": self.toggle_image,
            "F3": self.toggle_outlines,
            "F4": self.toggle_model,
            "F5": self.toggle_selected,
            "F6": lambda: self.set_verdict("ambiguous"),
            "F7": lambda: self.set_verdict("no_visible_boundary"),
            "F8": self.target_plane,
            "F9": self.cycle_plane,
            "Alt-Delete": self.clear_point,
        }
        if self.perimeter:
            self.bindings.update({"Alt-N": lambda: self.move_cell(1), "Alt-Shift-N": lambda: self.move_cell(-1)})
        self.busy = False
        first = next(
            (
                i
                for i, r in enumerate(self.table.rows)
                if any(r[f"{k}_status"] == "unreviewed" for k in self.table.conditions)
            ),
            0,
        )
        if not self.shared and self.table.rows[first]["restored_status"] != "unreviewed":
            self.condition = "raw"
        self.show_case(first)

    @property
    def annotation(self):
        return "shared" if self.shared else self.condition

    def bind_keys(self):
        # Layer bindings avoid a selected layer swallowing navigation keys.
        # Normal typing in the notes widget remains normal Qt text input.
        def handler(callback):
            def run(_viewer_or_layer):
                callback()

            return run

        for key, callback in self.bindings.items():
            self.viewer.bind_key(key, single_shot(handler(callback)), overwrite=True)
            for layer in self.viewer.layers:
                layer.bind_key(key, single_shot(handler(callback)), overwrite=True)

    def error(self, exc):
        self.feedback.setText(f"NOT SAVED: {exc}")
        self.message_box.critical(self.panel, "Annotation was not saved", str(exc))

    def show_case(self, index):
        if self.busy:
            return
        if (
            self.perimeter
            and hasattr(self, "case")
            and self.case["plane_id"] == self.cases[index]["plane_id"]
            and hasattr(self, "other_points")
        ):
            self.select_guide(index)
            return
        self.busy = True
        self.index = index
        self.case = self.cases[index]
        self.selector.setCurrentIndex(index)
        if self.perimeter:
            self.cell_selector.setCurrentIndex(max(j for j, i in enumerate(self.cell_starts) if i <= index))
        self.outlines = False
        self.viewer.layers.clear()
        asset = self.root / self.case["asset"]
        if getattr(self, "loaded_asset", None) != asset:
            with xp.load(asset) as archive:
                self.arrays = dict(archive)
            self.loaded_asset = asset
        self.spacing = xp.array(self.case["spacing_um"])
        self.origin = xp.array(self.case["origin_voxel"])
        self.layers = {}
        transform = {"scale": self.spacing, "translate": self.origin * self.spacing, "units": ("um", "um", "um")}
        for key in ["raw", "restored"]:
            a = self.arrays[key]
            lo, hi = xp.percentile(a, [1, 99.7])
            self.layers[key] = self.viewer.add_image(
                a,
                name=f"CAAX {key}",
                contrast_limits=(lo, max(hi, lo + 1)),
                visible=key == self.condition,
                **transform,
            )
        for key in ["cpsam_raw", "cpsam_restored", "cpdino_raw", "cpdino_restored"]:
            layer = self.viewer.add_labels(
                self.arrays[key],
                name=f"{key} prediction (model-derived)",
                visible=False,
                opacity=0.85,
                **transform,
            )
            layer.contour = 1
            layer.editable = False
            layer.selected_label = self.case["selected_labels"][key]
            layer.show_selected_label = self.selected_only
            self.layers[key] = layer
        anchor = xp.array(self.case["anchor_voxel"])
        direction = xp.array(self.case["direction_zyx"])
        line = anchor + xp.array([-4.0, 4.0])[:, None] * direction / self.spacing
        if self.perimeter:
            self.plane_indices = [i for i, c in enumerate(self.cases) if c["plane_id"] == self.case["plane_id"]]
            lines = [
                xp.array([self.cases[i]["centre_voxel"], self.cases[i]["ray_end_voxel"]]) for i in self.plane_indices
            ]
            guides = self.viewer.add_shapes(
                lines,
                shape_type="line",
                name="360-degree guides (navigation only)",
                edge_color=[0.2, 0.8, 0.9, 0.35],
                edge_width=0.5,
                **transform,
            )
            guides.editable = False
            line = xp.array([self.case["centre_voxel"], self.case["ray_end_voxel"]])
            others = [
                self.table.local_point(i, "shared")
                for i in self.plane_indices
                if i != index and self.table.rows[i]["shared_status"] == "located"
            ]
            others = [p for p in others if p is not None]
            previous = self.viewer.add_points(
                xp.array(others).reshape(-1, 3),
                ndim=3,
                name="Saved points on other edges",
                face_color="orange",
                border_color="white",
                size=4,
                **transform,
            )
            previous.editable = False
            self.other_points = previous
        self.guide = self.viewer.add_shapes(
            [line],
            shape_type="line",
            name="Review this membrane crossing",
            edge_color="cyan",
            edge_width=1.3,
            **transform,
        )
        self.guide.editable = False
        self.points = self.viewer.add_points(
            xp.empty((0, 3)),
            ndim=3,
            name="Your membrane centre (click to replace)",
            face_color="orange",
            border_color="white",
            size=4,
            **transform,
        )
        self.points.events.data.connect(self.point_changed)
        self.notes.setPlainText(self.table.rows[index]["notes"])
        self.busy = False
        self.refresh_annotation()
        self.target_plane()
        self.bind_keys()

    def select_guide(self, index):
        """Move within the same cell without reloading images or resetting the user's zoom."""
        self.busy = True
        self.index = index
        self.case = self.cases[index]
        self.selector.setCurrentIndex(index)
        self.guide.data = [xp.array([self.case["centre_voxel"], self.case["ray_end_voxel"]])]
        others = [
            self.table.local_point(i, "shared")
            for i in self.plane_indices
            if i != index and self.table.rows[i]["shared_status"] == "located"
        ]
        self.other_points.data = xp.array([p for p in others if p is not None]).reshape(-1, 3)
        self.notes.setPlainText(self.table.rows[index]["notes"])
        self.busy = False
        self.refresh_annotation()

    def refresh_annotation(self):
        self.busy = True
        point = self.table.local_point(self.index, self.annotation)
        self.points.data = xp.empty((0, 3)) if point is None else xp.array([point])
        row = self.table.rows[self.index]
        self.verdict.setCurrentText(row[f"{self.annotation}_status"])
        self.confidence.setCurrentText(row[f"{self.annotation}_confidence"])
        self.busy = False
        self.activate_points()
        self.update_summary()

    def activate_points(self):
        self.viewer.layers.selection.active = self.points
        self.points.mode = "add"

    def update_summary(self):
        row = self.table.rows[self.index]
        c = self.case
        plane_z = (c["anchor_voxel"][0] + c["origin_voxel"][0]) * c["spacing_um"][0]
        pending = sum(any(r[f"{k}_status"] == "unreviewed" for k in self.table.conditions) for r in self.table.rows)
        self.summary.setText(
            f"{self.index + 1}/{len(self.cases)}  {c['case_id']} | {pending} pending\n"
            f"Cell centroid z={c['cell_depth_um']:.1f} µm; "
            f"legacy cell CNR={c['local_raw_cnr']}\n"
            f"Requested XY plane z={plane_z:.1f} µm\n"
            f"Viewing {self.condition.upper()}; outlines "
            f"{self.model if self.outlines else 'HIDDEN'}\n"
            + (
                f"Shared boundary: {row['shared_status']}"
                if self.shared
                else f"Raw: {row['raw_status']} | Restored: {row['restored_status']}"
            )
            + (f"\nPrior single-edge note: {c['previous_note']}" if c.get("previous_note") else "")
        )
        off = row[f"{self.annotation}_off_guide_um"]
        warning = ""
        if off and float(off) > 0.5:
            warning = f" Point is {float(off):.2f} µm off the guide; confirm the intended crossing."
        self.feedback.setText(f"Saved to {self.table.path.name}.{warning}")
        if self.perimeter:
            from bfs2.visualization.membrane_review_geometry import membrane_line_cnr

            point = self.table.local_point(self.index, "shared")
            if point is not None and row["shared_status"] == "located":
                direction = (point - c["centre_voxel"]) * self.spacing
                direction[0] = 0.0  # point_changed tolerates 0.1 voxel of Z; the CNR direction must be lateral
                norm = xp.linalg.norm(direction)
                measure = (
                    membrane_line_cnr(self.arrays["raw"], point, direction / norm, self.spacing)
                    if norm > 0
                    else {"status": "invalid_ray", "membrane_line_cnr": float("nan")}
                )
                self.feedback.setText(
                    f"Saved. This edge: raw membrane CNR "
                    f"{measure['membrane_line_cnr']:.2f} ({measure['status']}).\n"
                    "Exploratory local measure; radial direction may be oblique to membrane."
                )
            self.summary.setText(
                self.summary.text() + f"\nGuide {c['angle_deg']:.0f}°; reference exits: {c['reference_ray_exits']}. "
                "Multiple exits / concave edges need notes; guides are not true boundaries."
            )

    def point_changed(self, _event=None):
        if self.busy:
            return
        # napari emits before and after mutation. Rebuilding layers on the pre-event
        # would discard a user's new click and re-save the previous point.
        if getattr(_event, "action", None) in ("changing", "adding", "removing"):
            return
        if self.perimeter and len(self.points.data):
            from bfs2.visualization.membrane_review_geometry import nearest_guide

            point = self.points.data[-1].copy()
            if tuple(self.viewer.dims.order) != (0, 1, 2) or abs(point[0] - self.case["centre_voxel"][0]) > 0.1:
                self.refresh_annotation()
                self.feedback.setText("Use F8 to return to the target XY plane before adding dots.")
                return
            nearby = [self.cases[i] for i in self.plane_indices]
            target = self.plane_indices[nearest_guide(point, nearby)]
            try:
                # Use that guide's own notes and exposure, never copy another edge's notes.
                prior = self.table.rows[target]
                self.table.record(
                    target,
                    "shared",
                    "located",
                    point,
                    prior["shared_confidence"],
                    prior["notes"],
                    self.outlines,
                )
            except (ValueError, RuntimeError, OSError) as exc:
                self.error(exc)
                return
            self.show_case(target)
            return
        if len(self.points.data) > 1:
            self.busy = True
            self.points.data = self.points.data[-1:]
            self.busy = False
        status = "located" if len(self.points.data) else "unreviewed"
        self.busy = True
        self.verdict.setCurrentText(status)
        self.busy = False
        self.save_current()

    def save_current(self):
        if self.busy:
            return
        point = self.points.data[-1] if len(self.points.data) else None
        try:
            self.table.record(
                self.index,
                self.annotation,
                self.verdict.currentText(),
                point,
                self.confidence.currentText(),
                self.notes.toPlainText(),
                self.outlines,
            )
            self.update_summary()
        except (ValueError, RuntimeError, OSError) as exc:
            self.error(exc)

    def save_notes(self):
        if self.busy:
            return
        self.table.rows[self.index]["notes"] = self.notes.toPlainText()
        try:
            self.table.save()
        except (OSError, RuntimeError) as exc:
            self.error(exc)

    def set_verdict(self, status):
        if self.busy:
            return
        if status == "located" and not len(self.points.data):
            self.feedback.setText("Click a membrane point before marking located.")
            self.busy = True
            self.verdict.setCurrentText(self.table.rows[self.index][f"{self.annotation}_status"])
            self.busy = False
            return
        self.busy = True
        self.verdict.setCurrentText(status)
        if status in ("no_visible_boundary", "unreviewed"):
            self.points.data = xp.empty((0, 3))
        self.busy = False
        self.save_current()
        self.activate_points()

    def clear_point(self):
        self.set_verdict("unreviewed")

    def move(self, delta):
        self.show_case(max(0, min(len(self.cases) - 1, self.index + delta)))

    def move_cell(self, delta):
        starts = [i for i, c in enumerate(self.cases) if c["angle_deg"] == 0]
        current = max(j for j, i in enumerate(starts) if i <= self.index)
        self.show_case(starts[max(0, min(len(starts) - 1, current + delta))])

    def toggle_image(self):
        self.condition = "raw" if self.condition == "restored" else "restored"
        self.apply_visibility()
        self.refresh_annotation()

    def apply_visibility(self):
        for key, layer in self.layers.items():
            layer.visible = (
                key == self.condition
                if key in ("raw", "restored")
                else (self.outlines and key == f"{self.model}_{self.condition}")
            )

    def toggle_outlines(self):
        self.outlines = not self.outlines
        if self.outlines:
            # Remember exposure for both annotations, including after the overlay is hidden.
            indices = self.plane_indices if self.perimeter else [self.index]
            for i in indices:
                for condition in self.table.conditions:
                    self.table.rows[i][f"{condition}_model_outline_seen"] = "yes"
            try:
                self.table.save()
            except (OSError, RuntimeError) as exc:
                self.error(exc)
        self.apply_visibility()
        self.activate_points()
        self.update_summary()

    def toggle_model(self):
        self.model = "cpdino" if self.model == "cpsam" else "cpsam"
        self.apply_visibility()
        self.update_summary()

    def toggle_selected(self):
        self.selected_only = not self.selected_only
        for key, layer in self.layers.items():
            if key not in ("raw", "restored"):
                layer.show_selected_label = self.selected_only

    def target_plane(self):
        self.viewer.dims.ndisplay = 2
        self.viewer.dims.order = (0, 1, 2)
        self.centre_target()

    def centre_target(self):
        world = (xp.array(self.case["anchor_voxel"]) + self.origin) * self.spacing
        for axis in range(3):
            self.viewer.dims.set_point(axis, world[axis])
        self.viewer.reset_view()
        self.activate_points()

    def cycle_plane(self):
        orders = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]
        self.viewer.dims.ndisplay = 2
        self.viewer.dims.order = orders[(orders.index(tuple(self.viewer.dims.order)) + 1) % 3]
        self.centre_target()
