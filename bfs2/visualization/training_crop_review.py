"""Review Cellpose fine-tuning candidate crops in napari: is every mask a correct, whole, single nucleus?

Opened by ``bfs review_train_crops <candidates dir>`` on a folder written by
``bfs make_train_crops``. One crop at a time: the image Cellpose is trained on, the optional
second channel, the labels, and what the contact-spur cleaning changed (orange = a spur given
to the neighbour it ran along, red = an interface sliver or stray bit that became background).
Accept only if every nucleus is one object that follows its own boundary: no two nuclei in one
mask, no nucleus split into pieces, no mask leaking into a neighbour or the background, no
missed nucleus. Masks cut by the crop edge are fine. A dividing nucleus is fine if each mask
holds one chromatin mass / daughter.

Per-nucleus tools (select it first with napari's picker on the masks layer):

  Shift-F  grow 1 voxel all round, into empty voxels only, closing notches (radius 3)
  Shift-Z  grow into the viewed z plane (or both ends by one plane on a covered plane)
  Shift-N  new nucleus from the last eyedropper click
  Shift-D  shrink 1 voxel all round, keeping the main body
  G        trim to the bright core: 30%, then 35 ... 80% from the pre-trim mask, then shrinks
  Shift-G  undo the selected nucleus's last edit (repeat to go further back)
  Shift-S  split in two along the 3-D intensity saddle (or from two 'split seeds' points)
  Shift-M  merge: first nucleus, Shift-M; second nucleus, Shift-M (or the merge box)
  Q        mark the selected nucleus bad

Crop keys: K accept, J reject, U unsure, N / H next / previous, W show/hide masks. napari 0.9's
own shortcuts use A B E F L M P R T V X Z, so every key here is free of them.

Saving: every change to the masks is written to ``<stem>_masks_edited.tif`` as soon as it is
made, on leaving the crop, every 20 s, and on close; reopening shows the edits. Verdicts go
to ``review.csv`` (one row per verdict, the last one counts) with the operations applied.
``bfs stage_train_crops`` uses the edited masks of accepted crops.

The editing logic (:class:`CropEditSession`) and the review log are pure and need no Qt;
only :func:`launch_crop_review` imports napari.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from bfs2.training.crop_ops import (
    TRIM_STEPS,
    VoxelSize,
    grow_mask,
    grow_z_mask,
    leak_suspects,
    new_mask,
    shrink_mask,
    split_mask,
    trim_mask,
)
from bfs2.visualization.napari_keys import single_shot

REVIEW_COLUMNS = ["candidate", "stem", "verdict", "comment", "edited", "trimmed", "ops", "bad_labels", "saved_at"]
AUTOSAVE_MS = 20_000
WEAK_SADDLE = 0.15  # a split whose saddle is shallower than this is flagged for checking
KEY_MAP = {
    "k": "accept",
    "j": "reject",
    "u": "unsure",
    "n": "next",
    "h": "previous",
    "w": "toggle_masks",
    "Shift-F": "grow",
    "Shift-D": "shrink",
    "Shift-Z": "grow_z",
    "Shift-N": "new_nucleus",
    "g": "trim",
    "Shift-G": "step_back",
    "Shift-M": "merge_key",
    "Shift-S": "split",
    "q": "mark_bad",
}
NAPARI_DEFAULT_KEYS = set("ABEFLMPRTVXZ")


def edited_path(candidates_dir: Path, stem: str) -> Path:
    """Where the reviewer writes a crop's edited masks."""
    return candidates_dir / f"{stem}_masks_edited.tif"


def load_review(review_csv: Path) -> pd.DataFrame:
    """review.csv as a frame with every REVIEW_COLUMNS column (empty when the file does not exist yet)."""
    review = (
        pd.read_csv(review_csv, keep_default_na=False) if review_csv.exists() else pd.DataFrame(columns=REVIEW_COLUMNS)
    )
    for col in REVIEW_COLUMNS:
        if col not in review.columns:
            review[col] = ""
    return review


def append_verdict(review: pd.DataFrame, entry: dict[str, Any], review_csv: Path) -> pd.DataFrame:
    """``review`` plus ``entry``, written atomically to ``review_csv``."""
    review = pd.concat([review, pd.DataFrame([entry])], ignore_index=True)
    tmp = review_csv.with_suffix(".tmp")
    review.to_csv(tmp, index=False)
    os.replace(tmp, review_csv)
    return review


def last_verdict(review: pd.DataFrame, stem: str) -> tuple[str, str]:
    """(verdict, comment) of the crop's last review row, or ("", "")."""
    r = review[review.stem == stem]
    return (str(r.iloc[-1].verdict), str(r.iloc[-1].comment)) if len(r) else ("", "")


def first_unjudged(stems: list[str], review: pd.DataFrame) -> int:
    """Index of the first crop with no verdict yet (0 when all are judged)."""
    judged = {str(s) for s in review.stem}
    return next((i for i, s in enumerate(stems) if s not in judged), 0)


def save_draft(labels: np.ndarray, orig: np.ndarray, path: Path) -> None:
    """Write ``labels`` to ``path`` if they differ from the cleaned ``orig``; drop the file if every edit was undone."""
    if np.array_equal(labels, orig):
        if path.exists():
            path.unlink()
        return
    tmp = path.with_name(path.name + ".tmp")
    tifffile.imwrite(tmp, labels.astype(np.uint16), compression="zstd")
    os.replace(tmp, path)


@dataclass
class EditOutcome:
    """The result of one edit: new labels (None = unchanged), a message, and a label to select (0 = keep)."""

    labels: np.ndarray | None
    message: str
    select: int = 0


@dataclass
class CropEditSession:
    """Per-crop edit state: undo history per nucleus, the running trim, the ops log, bad labels and a pending merge."""

    img: np.ndarray
    voxel_size: VoxelSize
    history: dict[int, list[tuple[np.ndarray, str]]] = field(default_factory=dict)
    trim_run: dict[int, dict[str, Any]] = field(default_factory=dict)
    ops: list[str] = field(default_factory=list)
    bad: set[int] = field(default_factory=set)
    merge_first: int = 0

    @staticmethod
    def _missing(lab: np.ndarray, k: int) -> EditOutcome | None:
        if k <= 0 or not (lab == k).any():
            return EditOutcome(None, f"<font color=orange>label {k} is not in this crop: select a nucleus first</font>")
        return None

    def _push(self, k: int, obj: np.ndarray, kind: str) -> None:
        self.history.setdefault(k, []).append((obj, kind))

    def _of_first(self, k: int, new: np.ndarray) -> str:
        first = int(self.history[k][0][0].sum())
        return f"{new.sum() / first:.0%}" if first else "new"

    @staticmethod
    def _with_nucleus(lab: np.ndarray, k: int, mask: np.ndarray) -> np.ndarray:
        out = lab.copy()
        out[out == k] = 0
        out[mask] = k
        return out

    def grow(self, lab: np.ndarray, k: int) -> EditOutcome:
        """Shift-F: grow nucleus ``k`` by one voxel all round, into empty voxels only."""
        if missing := self._missing(lab, k):
            return missing
        obj = lab == k
        self._push(k, obj, "grow")
        self.trim_run.pop(k, None)
        new = grow_mask(obj, lab == 0)
        self.ops.append(f"grow {k}")
        return EditOutcome(
            self._with_nucleus(lab, k, new),
            f"label {k}: grown ({self._of_first(k, new)} of its voxels before your first edit; Shift-G undoes)",
        )

    def grow_z(self, lab: np.ndarray, k: int, plane: int) -> EditOutcome:
        """Shift-Z: extend nucleus ``k`` into z-plane ``plane`` (or both ends when it already covers it)."""
        if missing := self._missing(lab, k):
            return missing
        obj = lab == k
        new = grow_z_mask(obj, lab == 0, plane)
        if new.sum() == obj.sum():
            return EditOutcome(
                None, f"label {k}: nothing to add in z here (plane {plane} is full, or outside the crop)"
            )
        self._push(k, obj, "grow_z")
        self.trim_run.pop(k, None)
        self.ops.append(f"grow_z {k}@{plane}")
        zs = np.nonzero(new.any(axis=(1, 2)))[0]
        return EditOutcome(
            self._with_nucleus(lab, k, new),
            f"label {k}: now spans planes {zs.min()}-{zs.max()} (+{new.sum() - obj.sum()} voxels; Shift-G undoes)",
        )

    def new_nucleus(self, lab: np.ndarray, seed: tuple[int, int, int] | None) -> EditOutcome:
        """Shift-N: a new label grown from ``seed`` (the last eyedropper click) over the bright empty voxels."""
        if seed is None:
            return EditOutcome(None, "click the unmasked nucleus with the eyedropper first, then press Shift-N")
        if not all(0 <= seed[d] < lab.shape[d] for d in range(3)):
            return EditOutcome(None, "the last click is outside the crop")
        if lab[seed]:
            return EditOutcome(
                None, f"the clicked voxel already belongs to label {lab[seed]}; click on the unmasked nucleus"
            )
        new = new_mask(self.img, lab == 0, seed, self.voxel_size)
        if not new.any():
            return EditOutcome(None, "no nucleus found at the click: click nearer its bright centre")
        k = int(lab.max()) + 1
        self._push(k, np.zeros_like(new), "new")
        self.ops.append(f"new {k}@{seed}")
        return EditOutcome(
            self._with_nucleus(lab, k, new),
            f"new nucleus: label {k}, {new.sum()} voxels. It is selected: shape it with Shift-F / Shift-Z / G / Shift-D.",
            select=k,
        )

    def shrink(self, lab: np.ndarray, k: int) -> EditOutcome:
        """Shift-D: shrink nucleus ``k`` by one voxel all round, keeping its main body."""
        if missing := self._missing(lab, k):
            return missing
        obj = lab == k
        new = shrink_mask(obj)
        if not new.any():
            return EditOutcome(
                None,
                f"label {k}: one more shrink would remove it entirely; not applied (erase it with napari's eraser)",
            )
        self._push(k, obj, "shrink")
        self.trim_run.pop(k, None)
        self.ops.append(f"shrink {k}")
        return EditOutcome(
            self._with_nucleus(lab, k, new),
            f"label {k}: shrunk ({self._of_first(k, new)} of its voxels before your first edit; Shift-G undoes)",
        )

    def trim(self, lab: np.ndarray, k: int) -> EditOutcome:
        """G: trim nucleus ``k`` to its bright core; repeated presses cut higher from the mask the trims started on,
        and past the highest step it shrinks."""
        if missing := self._missing(lab, k):
            return missing
        obj = lab == k
        run = self.trim_run.get(k)
        if run is None:
            run = self.trim_run[k] = {"base": obj, "step": -1}
        if run["step"] + 1 >= len(TRIM_STEPS):
            return self.shrink(lab, k)
        self._push(k, obj, "trim")
        run["step"] += 1
        frac = TRIM_STEPS[run["step"]]
        new = trim_mask(self.img, run["base"], (lab == 0) & ~run["base"], frac)
        self.ops.append(f"trim {k}@{frac:.0%}")
        return EditOutcome(
            self._with_nucleus(lab, k, new),
            f"label {k}: trimmed at {frac:.0%} ({self._of_first(k, new)} of its voxels before your first edit)",
        )

    def step_back(self, lab: np.ndarray, k: int) -> EditOutcome:
        """Shift-G: undo nucleus ``k``'s last edit (also reclaims voxels a split gave to a new label)."""
        hist = self.history.get(k)
        if not hist:
            return EditOutcome(None, f"label {k}: nothing to undo")
        obj, kind = hist.pop()
        run = self.trim_run.get(k)
        if kind == "trim" and run is not None:
            run["step"] -= 1
            if run["step"] < 0:
                del self.trim_run[k]
        self.ops.append(f"undo {k}")
        return EditOutcome(self._with_nucleus(lab, k, obj), f"label {k}: last {kind} undone ({len(hist)} more to undo)")

    def merge(self, lab: np.ndarray, first: int, second: int) -> EditOutcome:
        """Relabel ``second`` as ``first``; both start a new edit history."""
        if first == second or not (lab == first).any() or not (lab == second).any():
            return EditOutcome(
                None,
                f"<font color=orange>cannot merge {second} into {first}: both must be different labels in this crop</font>",
            )
        out = lab.copy()
        out[out == second] = first
        for k in (first, second):
            self.history.pop(k, None)
            self.trim_run.pop(k, None)
        self.ops.append(f"merge {second}->{first}")
        return EditOutcome(out, f"merged label {second} into {first}", select=first)

    def merge_key(self, lab: np.ndarray, k: int) -> EditOutcome:
        """Shift-M: the first press remembers ``k``, the second merges ``k`` into it."""
        if missing := self._missing(lab, k):
            return missing
        if not self.merge_first:
            self.merge_first = k
            return EditOutcome(None, f"merge: first nucleus {k}. Now select the second and press Shift-M again.")
        first, self.merge_first = self.merge_first, 0
        return self.merge(lab, first, k)

    def split(self, lab: np.ndarray, k: int, points: np.ndarray | None = None) -> EditOutcome:
        """Shift-S: split nucleus ``k`` along its 3-D intensity saddle, seeded by the ``points`` inside it when there
        are two or more, else by the two best interior peaks."""
        if missing := self._missing(lab, k):
            return missing
        obj = lab == k
        seeds = None
        if points is not None and len(points):
            pts = np.asarray(points).round().astype(int)
            inside = [p for p in pts if all(0 <= p[d] < obj.shape[d] for d in range(3)) and obj[tuple(p)]]
            if len(inside) >= 2:
                seeds = np.array(inside)
        result = split_mask(self.img, obj, self.voxel_size, seeds)
        if result is None:
            return EditOutcome(
                None,
                f"label {k}: no second nucleus found to split off. Click two points in the 'split seeds' layer inside it.",
            )
        second, depth = result
        new_label = int(lab.max()) + 1
        self._push(k, obj, "split")
        self.trim_run.pop(k, None)
        out = lab.copy()
        out[second] = new_label
        self.ops.append(f"split {k}->{k}+{new_label}")
        weak = " <font color=orange>(weak saddle: check the cut)</font>" if depth < WEAK_SADDLE else ""
        return EditOutcome(
            out,
            f"label {k} split: {second.sum()} voxels became label {new_label}, {(obj & ~second).sum()} stay {k}; "
            f"saddle depth {depth:.0%}{weak}. Shift-G on {k} undoes. Merge pieces with Shift-M.",
        )

    def mark_bad(self, lab: np.ndarray, k: int) -> EditOutcome:
        """Q: record nucleus ``k`` as bad (not fixed)."""
        if missing := self._missing(lab, k):
            return missing
        self.bad.add(k)
        return EditOutcome(None, f"marked label {k} bad")


@dataclass
class ReviewWindow:
    """The open reviewer: its viewer, the named actions every key and button calls, and the review state."""

    viewer: Any
    actions: dict[str, Any]
    state: dict[str, Any]
    timer: Any  # the autosave QTimer; held here so it lives as long as the window


def launch_crop_review(candidates_dir: str | Path, voxel_size: VoxelSize, *, run: bool = True) -> ReviewWindow:
    """Open the reviewer on ``candidates_dir``.

    ``run=False`` builds the viewer and shows the first unjudged crop without entering the Qt
    event loop (for tests).
    """
    os.environ.setdefault("NAPARI_ASYNC", "0")
    import napari
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

    folder = Path(candidates_dir)
    review_csv = folder / "review.csv"
    cands = pd.read_csv(folder / "candidates.csv", keep_default_na=False)
    stems = [str(s) for s in cands.stem]
    if not stems:
        raise ValueError(f"{folder / 'candidates.csv'} lists no crops.")
    state: dict[str, Any] = {"i": 0, "orig": None, "click": None, "review": load_review(review_csv)}
    session = CropEditSession(np.zeros((1, 1, 1)), voxel_size)

    viewer = napari.Viewer(title=f"Fine-tuning crop review: {folder.name}", show=run)
    panel = QWidget()
    layout = QVBoxLayout(panel)
    info, log = QLabel(), QLabel()
    info.setWordWrap(True)
    log.setWordWrap(True)
    comment = QLineEdit()
    comment.setPlaceholderText("comment (what is wrong, or which nucleus)")
    layout.addWidget(info)
    layout.addWidget(comment)

    def masks_layer() -> Any:
        return viewer.layers["masks"]

    def current() -> np.ndarray:
        return np.asarray(masks_layer().data)

    def draft() -> None:
        if state["orig"] is not None and "masks" in viewer.layers:
            save_draft(current(), state["orig"], edited_path(folder, stems[state["i"]]))

    def apply(outcome: EditOutcome) -> None:
        if outcome.labels is not None:
            masks_layer().data = outcome.labels
            draft()
        if outcome.select:
            masks_layer().selected_label = outcome.select
        log.setText(outcome.message)

    def selected() -> int:
        return int(masks_layer().selected_label)

    def show() -> None:
        nonlocal session
        row = cands.iloc[state["i"]]
        stem = stems[state["i"]]
        img = tifffile.imread(folder / f"{stem}.tif")
        orig = tifffile.imread(folder / f"{stem}_masks.tif")
        path = edited_path(folder, stem)
        lab = tifffile.imread(path) if path.exists() else orig.copy()
        session = CropEditSession(img, voxel_size)
        state.update(orig=orig, click=None)
        suspects = leak_suspects(img, orig)
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        second = folder / f"{stem}_c1.tif"
        if second.exists():
            viewer.add_image(
                tifffile.imread(second),
                name="second channel (C1)",
                scale=voxel_size,
                colormap="magenta",
                blending="additive",
                visible=False,
            )
        fg = img[lab > 0] if (lab > 0).any() else img
        viewer.add_image(
            img,
            name="nuclei",
            scale=voxel_size,
            colormap="gray",
            blending="additive",
            contrast_limits=(float(np.percentile(img, 1)), float(np.percentile(fg, 99.5))),
        )
        removed_path = folder / f"{stem}_masks_removed.tif"
        if removed_path.exists():
            changed = tifffile.imread(removed_path) > 0
            kind = np.where(changed & (orig > 0), 1, np.where(changed, 2, 0)).astype(np.uint8)
            viewer.add_labels(
                kind,
                name="cleaning: orange = given to neighbour, red = to background",
                scale=voxel_size,
                opacity=0.8,
                colormap={None: "transparent", 1: "orange", 2: "red"},
                visible=False,
            )
        viewer.add_points(np.empty((0, 3)), ndim=3, name="split seeds", scale=voxel_size, size=3, face_color="yellow")
        labels = viewer.add_labels(lab, name="masks", scale=voxel_size, opacity=0.45)
        labels.contour = 1
        viewer.layers.selection.active = labels
        labels.mode = "pick"  # open with the eyedropper: click a nucleus to select it

        def remember_click(layer: Any, event: Any) -> None:  # where the eyedropper last clicked, for Shift-N
            state["click"] = tuple(int(round(v)) for v in layer.world_to_data(event.position))

        labels.mouse_drag_callbacks.append(remember_click)
        viewer.dims.set_current_step(0, int(np.argmax([(lab[z] > 0).sum() for z in range(lab.shape[0])])))
        viewer.reset_view()
        review = state["review"]
        done = int((review.drop_duplicates("stem", keep="last").verdict != "").sum())
        verdict, saved_comment = last_verdict(review, stem)
        n_div = int(row.get("n_division_objects", 0) or 0)
        info.setText(
            f"<b>Crop {state['i'] + 1} / {len(cands)}</b>  ({done} judged)<br>T{int(row.t)}, {int(row.n_objects)} nuclei"
            f"{', ' + str(n_div) + ' in division' if n_div else ''}"
            f"{', whole frame' if str(row.get('whole_frame', '')) == 'True' else ''}<br>"
            f"Saved verdict: <b>{verdict or '-'}</b>{' (your edited masks are loaded)' if path.exists() else ''}<br>"
            f"Possible leaks into haze (labels): <b>{', '.join(map(str, suspects)) or 'none'}</b><br>"
            f"Label in 2 pieces after cleaning: <b>{str(row.get('split_labels', '')) or 'none'}</b><br>"
            f"Voxels changed by cleaning: {row.get('spur_voxels_removed', '-')} (orange = to neighbour, red = removed)<br>"
            "<br>Accept (K) only if EVERY mask is one whole nucleus with its own boundary. Edge-cut masks are fine.<br>"
            "Select a nucleus: Shift-F grows it 1 voxel (never into a neighbour), Shift-Z grows it into the plane you are "
            "on, Shift-N adds a mask where you clicked, Shift-D shrinks it 1 voxel, G trims, "
            "Shift-S splits at the intensity saddle, Shift-G undoes, Shift-M merges, Q marks it bad. "
            "Edits save automatically."
        )
        comment.setText(saved_comment)
        log.setText("")

    def move(step: int) -> None:
        draft()
        state["i"] = min(max(state["i"] + step, 0), len(cands) - 1)
        show()

    def save(verdict: str) -> None:
        draft()
        stem = stems[state["i"]]
        entry = {
            "candidate": int(cands.iloc[state["i"]].candidate),
            "stem": stem,
            "verdict": verdict,
            "comment": comment.text().strip(),
            "edited": "yes" if edited_path(folder, stem).exists() else "",
            "trimmed": " ".join(map(str, sorted(session.trim_run))),
            "ops": "; ".join(session.ops),
            "bad_labels": " ".join(map(str, sorted(session.bad))),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        state["review"] = append_verdict(state["review"], entry, review_csv)
        move(1)

    def split_points() -> np.ndarray | None:
        return np.asarray(viewer.layers["split seeds"].data) if "split seeds" in viewer.layers else None

    def do_split() -> None:
        outcome = session.split(current(), selected(), split_points())
        apply(outcome)
        if outcome.labels is not None and "split seeds" in viewer.layers:
            viewer.layers["split seeds"].data = np.empty((0, 3))

    def toggle_masks() -> None:
        masks_layer().visible = not masks_layer().visible

    actions = {
        "accept": lambda: save("accept"),
        "reject": lambda: save("reject"),
        "unsure": lambda: save("unsure"),
        "next": lambda: move(1),
        "previous": lambda: move(-1),
        "toggle_masks": toggle_masks,
        "grow": lambda: apply(session.grow(current(), selected())),
        "shrink": lambda: apply(session.shrink(current(), selected())),
        "grow_z": lambda: apply(session.grow_z(current(), selected(), int(viewer.dims.current_step[0]))),
        "new_nucleus": lambda: apply(session.new_nucleus(current(), state["click"])),
        "trim": lambda: apply(session.trim(current(), selected())),
        "step_back": lambda: apply(session.step_back(current(), selected())),
        "merge_key": lambda: apply(session.merge_key(current(), selected())),
        "split": do_split,
        "mark_bad": lambda: apply(session.mark_bad(current(), selected())),
    }
    for name, action in (
        ("Accept (K)", "accept"),
        ("Reject (J)", "reject"),
        ("Unsure (U)", "unsure"),
        ("Previous crop (H)", "previous"),
        ("Next crop (N)", "next"),
        ("Grow selected nucleus 1 voxel (Shift-F)", "grow"),
        ("Shrink selected nucleus 1 voxel (Shift-D)", "shrink"),
        ("Grow selected nucleus into this z plane (Shift-Z)", "grow_z"),
        ("New nucleus at the last click (Shift-N)", "new_nucleus"),
        ("Trim selected nucleus (G)", "trim"),
        ("Undo last grow / shrink / trim (Shift-G)", "step_back"),
        ("Split selected mask at its intensity saddle (Shift-S)", "split"),
        ("Merge: first, then second nucleus (Shift-M)", "merge_key"),
        ("Mark selected nucleus bad (Q)", "mark_bad"),
        ("Show / hide masks (W)", "toggle_masks"),
    ):
        button = QPushButton(name)
        button.clicked.connect(lambda _=False, a=actions[action]: a())
        layout.addWidget(button)

    row_merge = QHBoxLayout()
    merge_box = QLineEdit()
    merge_box.setPlaceholderText("labels to merge, e.g. 5 7  (7 becomes 5)")

    def merge_from_box() -> None:
        try:
            first, second = (int(v) for v in merge_box.text().replace(",", " ").split())
        except ValueError:
            log.setText("<font color=orange>type two label numbers, e.g. 5 7</font>")
            return
        apply(session.merge(current(), first, second))
        merge_box.clear()

    merge_btn = QPushButton("Merge")
    merge_btn.clicked.connect(lambda _=False: merge_from_box())
    row_merge.addWidget(merge_box)
    row_merge.addWidget(merge_btn)
    layout.addLayout(row_merge)
    layout.addWidget(log)
    layout.addStretch()
    viewer.window.add_dock_widget(panel, area="right", name="verdict")

    for key, action in KEY_MAP.items():
        viewer.bind_key(key, single_shot(lambda _v, a=actions[action]: a()), overwrite=True)

    timer = QTimer()
    timer.timeout.connect(draft)  # brush / eraser edits too
    timer.start(AUTOSAVE_MS)
    state["i"] = first_unjudged(stems, state["review"])
    show()
    window = ReviewWindow(viewer, actions, state, timer)
    if run:
        napari.run()
        draft()
    return window
