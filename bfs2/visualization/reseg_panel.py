"""The re-segmentation settings panel and its worker thread.

Kept out of ``sheet_review_app`` because it is optional: a review session with
no project root never builds it, and the window must import cleanly without
CuPy or cellpose. Everything here is widget wiring; the decisions live in
:mod:`bfs2.segmentation.reseg_settings` and :mod:`bfs2.segmentation.reseg_review`.

qtpy only, scoped enums only.
"""

from __future__ import annotations

import logging
from typing import Any

from qtpy.QtCore import QObject, QThread, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bfs2.segmentation.reseg_settings import ResegSettings, RoleSettings

logger = logging.getLogger(__name__)


# The Segment page's own vocabulary, so a setting reads the same in both.
RELABEL_OPTIONS = {
    "cell_by_nuclei": "Relabel cells by nuclei (default)",
    "nuclei_by_cell": "Relabel nuclei by cell (merge fragments)",
    "nuclei_by_cell_expand": "Merge nuclei + expand cells",
    "none": "No relabeling",
}
BOUNDARY_OPTIONS = {
    "none": "No boundary adjustment",
    "shave": "Shave nuclei to cell bounds",
    "reassign": "Reassign to neighbors",
    "expand_cells": "Expand cells to contain nuclei",
}


def model_options(role: str, model_dir: str = "") -> list[tuple[str, str]]:
    """``(label, value)`` model choices for one compartment.

    Reuses the Segment page's discovery so the two windows offer the same
    models under the same labels -- ``built-in: <name>`` for a bare cellpose
    name and ``<role>: <file>`` for a bundled weights file, exactly as
    model_discovery documents. Imported lazily: that module pulls in Streamlit,
    which this panel must not require to be constructed.

    Falls back to the built-in names alone if discovery fails, because a
    reviewer with no bundle still needs to be able to pick cpsam.
    """
    try:
        from bfs2.ui.streamlit_app.model_discovery import add_builtin_model_options, list_cellpose_models

        return add_builtin_model_options(list_cellpose_models(role, model_dir or "."))
    except Exception as exc:  # noqa: BLE001 - a missing bundle must not cost the panel
        logger.info(f"Could not discover bundled {role} models ({exc}); offering the built-in names only")
        try:
            from bfs2.training.trainer import builtin_cellpose_model_names

            names = builtin_cellpose_model_names()
        except Exception:  # noqa: BLE001
            names = ["cpsam"]
        return [("(project default)", ""), *((f"built-in: {n}", n) for n in names)]


def set_combo_value(combo: Any, value: str) -> None:
    """Select the entry whose stored value is ``value``, or show it as typed."""
    for index in range(combo.count()):
        if combo.itemData(index) == value:
            combo.setCurrentIndex(index)
            return
    # A path that is not in the bundle is still a legitimate choice; show it
    # rather than silently selecting the first entry and changing the model.
    combo.setEditText(value)


def combo_value(combo: Any) -> str:
    """The stored value of the selected entry, or the typed text.

    itemData, not the label: the labels carry ``built-in:`` / ``<role>:``
    prefixes that are cosmetic, and passing one to cellpose would not resolve.
    """
    index = combo.currentIndex()
    text = str(combo.currentText()).strip()
    if index >= 0 and combo.itemText(index) == text:
        return str(combo.itemData(index) or "")
    return text


def _roles_label(roles: tuple[str, ...]) -> str:
    """The combo entry matching a roles tuple."""
    return "nuclei + cell" if len(roles) > 1 else ("cell" if roles and roles[0] == "cell" else "nuclei")


class _RoleForm(QGroupBox):
    """One compartment's eval settings.

    Split per compartment because nuclei and cells are segmented by different
    models with different thresholds, and a merged object is retried against
    whichever one produced it. Field names follow the orchestrator's
    ``seg_<role>_*`` keys so a value tuned here means the same thing there.
    """

    def __init__(self, role: str, settings: RoleSettings, model_dir: str = "", parent=None) -> None:
        super().__init__(f"{role.capitalize()} model settings", parent)
        self.role = role

        # A dropdown of the models the Segment page offers, discovered the same
        # way -- built-in cellpose names plus whatever is bundled under
        # cellpose_model_dir. Typing a name from memory was the only way to pick
        # one before, and a name cellpose does not recognise is substituted with
        # its default and only warned about, so a typo silently ran the wrong
        # model. Editable so a path outside the bundle can still be pasted.
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for label, value in model_options(role, model_dir):
            self.model.addItem(label, value)
        set_combo_value(self.model, settings.model)
        self.model.setToolTip(
            f"Cellpose model for the {role} compartment: a built-in name or a bundled weights file. "
            "The first entry uses the project's configured model."
        )

        self.cellprob = QDoubleSpinBox()
        self.cellprob.setRange(-12.0, 12.0)
        self.cellprob.setSingleStep(0.5)
        self.cellprob.setValue(settings.cellprob_threshold)
        self.cellprob.setToolTip("Lower splits more readily; the usual first thing to try")

        self.flow = QDoubleSpinBox()
        self.flow.setRange(0.0, 3.0)
        self.flow.setSingleStep(0.1)
        self.flow.setValue(settings.flow_threshold)
        self.flow.setToolTip("Flow error threshold; 0 accepts every flow")

        self.min_size = QSpinBox()
        self.min_size.setRange(1, 1_000_000)
        self.min_size.setValue(settings.min_size)
        self.min_size.setToolTip("Fragments below this many voxels are discarded")

        self.smooth_z = QDoubleSpinBox()
        self.smooth_z.setRange(0.0, 10.0)
        self.smooth_z.setSingleStep(0.25)
        self.smooth_z.setValue(settings.flow3d_smooth_z)
        self.smooth_z.setToolTip("Z sigma. Equal to XY means isotropic; differing means anisotropic [z, y, x]")

        self.smooth_xy = QDoubleSpinBox()
        self.smooth_xy.setRange(0.0, 10.0)
        self.smooth_xy.setSingleStep(0.25)
        self.smooth_xy.setValue(settings.flow3d_smooth_xy)
        self.smooth_xy.setToolTip("XY sigma. Lower preserves finer separations between touching objects")

        self.niter = QSpinBox()
        self.niter.setRange(0, 10_000)
        self.niter.setValue(settings.niter)
        self.niter.setToolTip("Dynamics iterations; 0 lets cellpose pick. Elongated objects often need more")

        self.normalize = QCheckBox("Normalise intensity")
        self.normalize.setChecked(settings.normalize)

        form = QFormLayout()
        # Named per compartment, not just "Model": with both forms on screen at
        # once two rows both reading "Model" say nothing about which is which.
        form.addRow(f"{role.capitalize()} model", self.model)
        form.addRow("Cell probability threshold", self.cellprob)
        form.addRow("Flow threshold", self.flow)
        form.addRow("Minimum fragment size", self.min_size)
        form.addRow("3D flow smoothing (Z)", self.smooth_z)
        form.addRow("3D flow smoothing (XY)", self.smooth_xy)
        form.addRow("Dynamics iterations", self.niter)
        form.addRow(self.normalize)
        self.setLayout(form)

    def values(self, base: RoleSettings) -> RoleSettings:
        """``base`` with this form's values applied."""
        from dataclasses import replace

        return replace(
            base,
            model=combo_value(self.model),
            cellprob_threshold=float(self.cellprob.value()),
            flow_threshold=float(self.flow.value()),
            min_size=int(self.min_size.value()),
            flow3d_smooth_z=float(self.smooth_z.value()),
            flow3d_smooth_xy=float(self.smooth_xy.value()),
            niter=int(self.niter.value()),
            normalize=bool(self.normalize.isChecked()),
        )


class ResegWorker(QObject):
    """Runs one re-segmentation off the GUI thread.

    A cellpose eval on a crop is seconds of GPU work. On the GUI thread the
    window stops repainting, which on Windows gets it reported as "not
    responding" and invites the user to kill a run that is working fine.
    """

    finished = Signal(object)  # ResegProposal
    failed = Signal(str)

    def __init__(
        self,
        target: Any,
        settings: ResegSettings,
        model: Any,
        anisotropy: float,
        gpu_device: int | None,
    ):
        super().__init__()
        self.target = target
        self.settings = settings
        self.model = model
        self.anisotropy = anisotropy
        self.gpu_device = gpu_device

    def run(self) -> None:
        from bfs2.segmentation.reseg_review import propose_resegmentation

        try:
            proposal = propose_resegmentation(
                self.target,
                self.settings,
                self.model,
                anisotropy=self.anisotropy,
                gpu_device=self.gpu_device,
            )
        except Exception as exc:  # noqa: BLE001 - the message is the whole point
            logger.exception("Re-segmentation failed")
            self.failed.emit(str(exc))
            return
        self.finished.emit(proposal)


class ResegSettingsPanel(QGroupBox):
    """Editable re-segmentation settings, plus Run / Approve / Discard.

    The four eval settings come first and are grouped alone: they are the ones
    that decide whether an object splits at all, and the crop settings below
    change how the crop is normalised rather than whether it separates.
    """

    def __init__(self, settings: ResegSettings, model_dir: str = "", parent=None) -> None:
        super().__init__("Re-segmentation", parent)
        self.model_dir = model_dir
        # Latched, so a later set_busy(False) cannot hand back a Run button that
        # nothing behind it can service.
        self._unavailable = False
        self._build(settings)

    def _build(self, settings: ResegSettings) -> None:
        outer = QVBoxLayout()

        # Which compartment(s) to retry. Both at once is what makes the
        # harmonisation below meaningful: it reconciles the new nuclei
        # fragments against the new cell fragments.
        self.roles = QComboBox()
        for label, value in (("nuclei", ("nuclei",)), ("cell", ("cell",)), ("nuclei + cell", ("nuclei", "cell"))):
            self.roles.addItem(label, value)
        self.roles.setCurrentIndex(["nuclei", "cell", "nuclei + cell"].index(_roles_label(settings.roles)))
        self.roles.setToolTip("Which compartment the merged object is re-segmented in")

        top = QFormLayout()
        top.addRow("Compartment", self.roles)
        # 3d_flows only: the merge-correction crop path calls
        # eval_3d_flows_for_resegmentation, and 2d_stitched is a different
        # function with its own arguments and its own reintegration rules.
        # Shown rather than omitted so the method in use is never a guess.
        method = QLabel("3d_flows")
        method.setToolTip("Merged-object re-segmentation runs 3D flows; the 2D-stitched path is not wired to it")
        top.addRow("Method", method)

        # Anisotropy. Resolved from the voxel size unless overridden, the same
        # rule the segment step follows -- and worth showing because a wrong
        # ratio distorts the 3D flows silently instead of failing.
        self.anisotropy_override = QCheckBox("Override anisotropy (Z/XY)")
        self.anisotropy_override.setChecked(settings.anisotropy_override)
        self.anisotropy_override.setToolTip(
            "Off: the ratio is computed from the voxel size. On: the value below is used, "
            "as seg_anisotropy_override does in the segment step."
        )
        self.anisotropy_value = QDoubleSpinBox()
        self.anisotropy_value.setRange(0.01, 100.0)
        self.anisotropy_value.setSingleStep(0.25)
        self.anisotropy_value.setDecimals(3)
        self.anisotropy_value.setValue(settings.anisotropy_override_value)
        self.anisotropy_value.setEnabled(settings.anisotropy_override)
        self.anisotropy_override.toggled.connect(self.anisotropy_value.setEnabled)
        top.addRow(self.anisotropy_override)
        top.addRow("Anisotropy ratio", self.anisotropy_value)
        outer.addLayout(top)

        self.role_forms: dict[str, _RoleForm] = {}
        for role in ("nuclei", "cell"):
            form = _RoleForm(role, settings.role(role), self.model_dir)
            self.role_forms[role] = form
            outer.addWidget(form)

        harmony = QGroupBox("Harmonisation")
        harmony_form = QFormLayout()
        self.harmonize = QCheckBox("Match the new fragments across compartments")
        self.harmonize.setChecked(settings.harmonize)
        self.harmonize.setToolTip(
            "Reconcile the split nuclei against the split cells inside the object's bounding box only. "
            "Never across the whole volume: that renumbers every object, and the annotations are keyed "
            "on object_id."
        )
        # Values and wording taken from the Segment page's own selectors, so a
        # setting means the same thing in both windows. "dilate"/"erode" are not
        # boundary modes at all -- the orchestrator only acts on BOUNDARY_MODES and
        # now rejects anything else; it used to skip it silently.
        self.relabel_mode = QComboBox()
        # mode_value/mode_label: `value` already holds a tuple[str, ...] in the
        # compartment loop above -- and note that loop unpacks (label, value),
        # the reverse of these.
        for mode_value, mode_label in RELABEL_OPTIONS.items():
            self.relabel_mode.addItem(mode_label, mode_value)
        set_combo_value(self.relabel_mode, settings.relabel_mode)
        self.boundary_mode = QComboBox()
        for mode_value, mode_label in BOUNDARY_OPTIONS.items():
            self.boundary_mode.addItem(mode_label, mode_value)
        set_combo_value(self.boundary_mode, settings.boundary_mode)
        self.keep_unmatched = QCheckBox("Keep unmatched cells")
        self.keep_unmatched.setChecked(settings.keep_unmatched)
        harmony_form.addRow(self.harmonize)
        harmony_form.addRow("Object ID alignment", self.relabel_mode)
        harmony_form.addRow("Nuclei boundary handling", self.boundary_mode)
        harmony_form.addRow(self.keep_unmatched)
        harmony.setLayout(harmony_form)
        outer.addWidget(harmony)

        crop = QGroupBox("Crop")
        crop_form = QFormLayout()

        # Crop padding, per axis. A mitotic object over-segmented into two
        # pieces often has one piece reaching just past the tight bounding box,
        # so a crop taken on the box alone cuts the fragment off and the retry
        # cannot put the object back together. Z first, matching seg_merged_padding.
        self.pad_z, self.pad_y, self.pad_x = QSpinBox(), QSpinBox(), QSpinBox()
        pad_row = QHBoxLayout()
        # Annotated: mypy widens a heterogeneous tuple-of-tuples into a union
        # and then cannot see that `value` is the int.
        axes: list[tuple[str, QSpinBox, int]] = [
            ("Z", self.pad_z, int(settings.padding[0])),
            ("Y", self.pad_y, int(settings.padding[1])),
            ("X", self.pad_x, int(settings.padding[2])),
        ]
        for axis, box, pad_value in axes:
            box.setRange(0, 512)
            box.setValue(pad_value)
            box.setToolTip(
                f"Voxels of context added on each side in {axis} before re-segmenting. "
                "Widen it when a fragment of the object sits just outside its bounding box."
            )
            pad_row.addWidget(QLabel(axis))
            pad_row.addWidget(box)
        pad_holder = QWidget()
        pad_holder.setLayout(pad_row)
        crop_form.addRow("Crop padding (voxels)", pad_holder)
        self.percentile_low = QDoubleSpinBox()
        self.percentile_low.setRange(0.0, 100.0)
        self.percentile_low.setValue(settings.crop_percentile_low)
        self.percentile_high = QDoubleSpinBox()
        self.percentile_high.setRange(0.0, 100.0)
        self.percentile_high.setValue(settings.crop_percentile_high)
        self.crop_enable = QCheckBox("Preprocess the crop")
        self.crop_enable.setChecked(settings.crop_enable)
        crop_form.addRow(self.crop_enable)
        crop_form.addRow("Crop percentile low", self.percentile_low)
        crop_form.addRow("Crop percentile high", self.percentile_high)
        crop.setLayout(crop_form)
        outer.addWidget(crop)

        self.run_button = QPushButton("Re-segment this object")
        self.approve_button = QPushButton("Approve and write")
        self.discard_button = QPushButton("Discard")
        # Nothing to approve until something has been proposed.
        self.approve_button.setEnabled(False)
        self.discard_button.setEnabled(False)

        self.status = QLabel("")
        self.status.setWordWrap(True)

        outer.addWidget(self.run_button)
        outer.addWidget(self.approve_button)
        outer.addWidget(self.discard_button)
        outer.addWidget(self.status)
        self.setLayout(outer)

    def set_unavailable(self, reason: str) -> None:
        """Say why re-segmentation cannot run, without greying out the reason.

        Disabling the whole group box was worse than useless: Qt does not
        deliver tooltips for disabled widgets, so the panel went grey with
        nothing anywhere on screen explaining it -- which is exactly how it was
        reported ("the whole re-segmentation box is greyed out and not
        working"). Only the actions are disabled now. The settings stay
        editable, because reading and adjusting them is useful even on a
        machine that cannot run the split, and the status label stays enabled
        so the reason is legible.
        """
        self._unavailable = True
        for button in (self.run_button, self.approve_button, self.discard_button):
            button.setEnabled(False)
            button.setToolTip(reason)
        self.status.setText(f"Unavailable: {reason}")
        self.setToolTip(reason)

    def current_settings(self, base: ResegSettings) -> ResegSettings:
        """``base`` with the panel's values applied."""
        return base.with_values(
            nuclei=self.role_forms["nuclei"].values(base.nuclei),
            cell=self.role_forms["cell"].values(base.cell),
            roles=tuple(self.roles.currentData()),
            harmonize=bool(self.harmonize.isChecked()),
            relabel_mode=combo_value(self.relabel_mode),
            boundary_mode=combo_value(self.boundary_mode),
            anisotropy_override=bool(self.anisotropy_override.isChecked()),
            anisotropy_override_value=float(self.anisotropy_value.value()),
            keep_unmatched=bool(self.keep_unmatched.isChecked()),
            padding=(int(self.pad_z.value()), int(self.pad_y.value()), int(self.pad_x.value())),
            crop_enable=bool(self.crop_enable.isChecked()),
            crop_percentile_low=float(self.percentile_low.value()),
            crop_percentile_high=float(self.percentile_high.value()),
        )

    def set_busy(self, busy: bool) -> None:
        """Block a second run while one is in flight."""
        self.run_button.setEnabled(not busy and not self._unavailable)
        if busy:
            self.approve_button.setEnabled(False)
            self.discard_button.setEnabled(False)

    def set_proposal_pending(self, pending: bool) -> None:
        enabled = pending and not self._unavailable
        self.approve_button.setEnabled(enabled)
        self.discard_button.setEnabled(enabled)


def start_reseg_pair(
    parent: Any,
    targets: dict[str, Any],
    settings: ResegSettings,
    models: dict[str, Any],
    anisotropy: float,
    gpu_device: int | None,
    on_finished: Any,
    on_failed: Any,
) -> tuple[QThread, ResegPairWorker]:
    """Run every requested compartment on one worker thread.

    One thread rather than one per role: the two runs share a GPU, and the
    harmonisation that follows needs both results in hand anyway.
    """
    thread = QThread(parent)
    worker = ResegPairWorker(targets, settings, models, anisotropy, gpu_device)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(on_finished)
    worker.failed.connect(on_failed)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.start()
    return thread, worker


class ResegPairWorker(QObject):
    """Runs one object's re-segmentation across the requested compartments."""

    finished = Signal(object)  # dict[str, ResegProposal]
    failed = Signal(str)

    def __init__(
        self,
        targets: dict[str, Any],
        settings: ResegSettings,
        models: dict[str, Any],
        anisotropy: float,
        gpu_device: int | None,
    ):
        super().__init__()
        self._targets, self._settings, self._models = targets, settings, models
        self._anisotropy, self._gpu_device = anisotropy, gpu_device

    def run(self) -> None:
        from bfs2.segmentation.reseg_review import propose_resegmentation_pair

        try:
            proposals = propose_resegmentation_pair(
                self._targets,
                self._settings,
                self._models,
                anisotropy=self._anisotropy,
                gpu_device=self._gpu_device,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            logger.exception("Re-segmentation failed")
            self.failed.emit(str(exc))
            return
        if not proposals:
            self.failed.emit(
                "Nothing was re-segmented: no compartment had both a resolved target and a loaded model. "
                "The log names which was missing."
            )
            return
        self.finished.emit(proposals)


def start_reseg(
    parent: Any,
    target: Any,
    settings: ResegSettings,
    model: Any,
    anisotropy: float,
    gpu_device: int | None,
    on_finished: Any,
    on_failed: Any,
) -> tuple[QThread, ResegWorker]:
    """Run a re-segmentation on a worker thread. Returns ``(thread, worker)``.

    The caller must keep both alive: a QThread garbage-collected while running
    takes the process down with it, and this returns them rather than hiding
    them precisely so that ownership is the caller's problem and visible.
    """
    thread = QThread(parent)
    worker = ResegWorker(target, settings, model, anisotropy, gpu_device)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(on_finished)
    worker.failed.connect(on_failed)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.start()
    return thread, worker
