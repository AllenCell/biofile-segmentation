"""Export NucleusTracker results in Cell Tracking Challenge (CTC) format.

Writes one ``maskTTT.tif`` per frame (voxels labelled by CTC track id) and a
``res_track.txt`` lineage file (``L B E P`` per line), so BFS tracks can be
scored with the official CTC metrics and compared against other trackers.

CTC requires every track label to be present in every frame from B to E and
parents to end before their children begin. BFS tracks are therefore split
into CTC segments at divisions and at frame gaps (gap closing); the segment
after a gap becomes a child of the segment before it, as in CTC ground truth.
"""

import logging
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import tifffile

from bfs2.tracking.frame_stream import SparsePlanes, present_labels, write_tiff
from bfs2.tracking.ooc_frames import VolumeSource
from bfs2.tracking.sparse_labels import SparseLabels
from bfs2.utils.tiff_writer import needs_bigtiff

logger = logging.getLogger(__name__)

NodeKey = tuple[int, int]  # (timepoint, label_id in the input mask)
CTCTrack = tuple[int, int, int, int]  # (label, begin, end, parent)

#: Voxels per block when a frame is relabelled and its labels listed. bincount widens its input to
#: int64, so one call over a whole frame held 8 bytes a voxel: 14 GB for a 1.8 Gvoxel
#: Fluo-N3DL-TRIF mask, on top of the mask and its relabelled copy.
PRESENT_BLOCK_VOXELS = 1 << 24


def _relabel_frame(mask: np.ndarray, lut: np.ndarray) -> tuple[np.ndarray, set[int]]:
    """``(lut[mask], its non-zero values)``, a block at a time.

    A block with no label is left as the zeros it starts as, without being relabelled or counted:
    a Fluo-N3DL-TRIF marker frame is 0.001% foreground, and relabelling and counting its 1.8 G
    voxels took 6.4 of the export's 9.8 s a frame.
    """
    flat = mask.reshape(-1)
    out = np.zeros(flat.size, dtype=lut.dtype)
    counts = np.zeros(int(lut.max()) + 1, dtype=np.int64)
    for start in range(0, flat.size, PRESENT_BLOCK_VOXELS):
        block = flat[start : start + PRESENT_BLOCK_VOXELS]
        if lut[0] == 0 and not block.any():
            continue
        relabelled = out[start : start + block.size]
        np.take(lut, block, out=relabelled)
        counts += np.bincount(relabelled, minlength=counts.size)[: counts.size]
    return out.reshape(mask.shape), {int(v) for v in np.flatnonzero(counts)} - {0}


class _StreamedRelabel:
    """``lut[mask]`` of a mask file read a slab at a time, listing the values it writes.

    The frame's largest label is not known before it is read, so the LUT grows with zeros when a
    block holds a label past its end: a label without a CTC track is background either way, so the
    planes are those ``SparsePlanes(mask, lut)`` gives for the frame's foreground.
    """

    def __init__(self, source: VolumeSource, lut: np.ndarray) -> None:
        import threading

        self.source, self.lut = source, lut
        self.shape, self.dtype = tuple(source.shape), lut.dtype
        self.present: set[int] = set()
        self._lock = threading.Lock()
        self._whole: np.ndarray | None = None  # a file that is not a strip stack is read once

    def _read(self, z0: int, z1: int, y0: int, y1: int) -> np.ndarray:
        if self.source.stack is not None:
            return self.source.read_box(z0, z1, y0, y1, 0, self.source.view3[2], cache=False)
        with self._lock:
            if self._whole is None:
                self._whole = self.source.read(0, self.source.view3[0])
        return self._whole[z0:z1, y0:y1]

    def _relabel(self, block: np.ndarray) -> np.ndarray:
        top = int(block.max()) if block.size else 0
        lut = self.lut
        if top >= lut.size:
            lut = np.concatenate([lut, np.zeros(top + 1 - lut.size, dtype=lut.dtype)])
            with self._lock:
                if lut.size > self.lut.size:
                    self.lut = lut
        out = lut[block]
        values = present_labels(out.reshape(-1))
        with self._lock:
            self.present.update(int(v) for v in values)
        return out

    def block(self, first: int, last: int) -> np.ndarray:
        return self._relabel(self._read(first, last, 0, self.source.view3[1]))

    def rows(self, z: int, y0: int, y1: int) -> np.ndarray:
        return self._relabel(self._read(z, z + 1, y0, y1)[0])

    def dense(self) -> np.ndarray:
        return self._relabel(self._read(0, self.source.view3[0], 0, self.source.view3[1])).reshape(self.shape)


def build_ctc_lineage(tracks: dict[int, list]) -> tuple[dict[NodeKey, int], list[CTCTrack]]:
    """Convert BFS tracks into CTC segments.

    Parameters
    ----------
    tracks : dict[int, list[Nucleus]]
        ``NucleusTracker.tracks`` (track_id -> nuclei). Division children carry
        ``parent_id`` (the parent's track_id) on their first nucleus.

    Returns
    -------
    node_to_label : dict[(timepoint, label_id), int]
        CTC label for every tracked nucleus.
    ctc_tracks : list[(L, B, E, P)]
        Rows for ``res_track.txt``, sorted by label.
    """
    pred: dict[NodeKey, NodeKey] = {}
    n_successors: dict[NodeKey, int] = defaultdict(int)
    nodes: set[NodeKey] = set()

    def link(parent: NodeKey, child: NodeKey) -> None:
        if child in pred:
            logger.warning(f"Nucleus {child} already has predecessor {pred[child]}; ignoring link from {parent}")
            return
        pred[child] = parent
        n_successors[parent] += 1

    ordered_tracks: dict[int, list] = {}
    for track_id, nuclei in tracks.items():
        ordered = sorted(nuclei, key=lambda n: n.timepoint)
        timepoints = [n.timepoint for n in ordered]
        if len(set(timepoints)) != len(timepoints):
            raise ValueError(
                f"Track {track_id} has several nuclei in the same frame (timepoints {timepoints}). "
                f"CTC export requires at most one nucleus per track per frame."
            )
        ordered_tracks[track_id] = ordered
        nodes.update((n.timepoint, n.label_id) for n in ordered)

    for ordered in ordered_tracks.values():
        for a, b in pairwise(ordered):
            link((a.timepoint, a.label_id), (b.timepoint, b.label_id))

    for ordered in ordered_tracks.values():
        if not ordered:
            continue
        first = ordered[0]
        if first.parent_id is None or first.parent_id not in ordered_tracks:
            continue
        before = [n for n in ordered_tracks[first.parent_id] if n.timepoint < first.timepoint]
        if before:
            mother = before[-1]
            link((mother.timepoint, mother.label_id), (first.timepoint, first.label_id))

    node_to_label: dict[NodeKey, int] = {}
    begin: dict[int, int] = {}
    end: dict[int, int] = {}
    parent: dict[int, int] = {}
    next_label = 1

    for node in sorted(nodes):
        t = node[0]
        p = pred.get(node)
        if p is not None and n_successors[p] == 1 and t == p[0] + 1:
            label = node_to_label[p]
        else:
            label = next_label
            next_label += 1
            begin[label] = t
            parent[label] = node_to_label[p] if p is not None else 0
        node_to_label[node] = label
        end[label] = t

    ctc_tracks = [(lbl, begin[lbl], end[lbl], parent[lbl]) for lbl in sorted(begin)]
    return node_to_label, ctc_tracks


def validate_ctc_result(ctc_tracks: list[CTCTrack], present_by_frame: list[set[int]]) -> list[str]:
    """Check a CTC result against the rules the official scorer rejects it for.

    ``present_by_frame[t]`` holds the labels with pixels in ``maskT``. Every track must
    have pixels in every frame from B to E and none outside it, and a parent must end
    before its child begins. Returns one message per violation (empty when valid).
    """
    errors: list[str] = []
    span = {label: (b, e) for label, b, e, _ in ctc_tracks}
    for label, b, e, p in ctc_tracks:
        missing = [t for t in range(b, e + 1) if t >= len(present_by_frame) or label not in present_by_frame[t]]
        if missing:
            errors.append(f"track {label} ({b}-{e}) has no pixels in frame(s) {missing[:10]}")
        if p:
            if p not in span:
                errors.append(f"track {label} names parent {p}, which is not a track")
            elif span[p][1] >= b:
                errors.append(f"track {label} begins at {b} but its parent {p} ends at {span[p][1]}")
    for t, present in enumerate(present_by_frame):
        stray = sorted(label for label in present if label not in span or not span[label][0] <= t <= span[label][1])
        if stray:
            errors.append(f"frame {t} has pixels for label(s) {stray[:10]} outside their res_track span")
    return errors


def write_ctc_results(
    tracks: dict[int, list],
    load_mask: Callable[[int], np.ndarray | SparseLabels],
    n_frames: int,
    output_dir: str | Path,
) -> Path:
    """Write BFS tracks as a CTC result folder (``maskTTT.tif`` + ``res_track.txt``).

    Parameters
    ----------
    tracks : dict[int, list[Nucleus]]
        ``NucleusTracker.tracks``.
    load_mask : callable
        ``load_mask(t)`` returns the input label mask of frame ``t`` whose labels
        match ``Nucleus.label_id``, dense or as its foreground (``SparseLabels``), or its
        file (``ooc_frames.VolumeSource``), relabelled and written a slab at a time.
        Its shape is written unchanged, so pass masks in the same shape as the CTC
        ground truth.
    n_frames : int
        Number of frames; one mask is written per frame, including empty ones.
    output_dir : str or Path
        Destination folder (created if missing).

    Returns
    -------
    Path
        The output folder.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    node_to_label, ctc_tracks = build_ctc_lineage(tracks)
    dtype = np.uint16 if len(ctc_tracks) <= np.iinfo(np.uint16).max else np.uint32
    if dtype is np.uint32:
        logger.warning(
            f"{len(ctc_tracks)} CTC tracks exceed 65,535: writing uint32 masks. The result is NOT "
            "CTC-submittable (the CTC format requires 16-bit masks)."
        )

    labels_by_frame: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (t, label_id), ctc_label in node_to_label.items():
        labels_by_frame[t].append((label_id, ctc_label))

    # A stale res_track.txt next to freshly written masks would be scored as a result.
    res_track = output_dir / "res_track.txt"
    res_track.unlink(missing_ok=True)

    digits = max(3, len(str(n_frames - 1)))
    present_by_frame: list[set[int]] = []
    for t in range(n_frames):
        mask = load_mask(t)
        path = output_dir / f"mask{t:0{digits}d}.tif"
        if isinstance(mask, VolumeSource):
            # Out of core: the file is read and written a slab at a time, the present labels listed as it goes.
            known = [label_id for label_id, _ in labels_by_frame.get(t, [])]
            streamed = _StreamedRelabel(mask, np.zeros(max(known, default=0) + 1, dtype=dtype))
            for label_id, ctc_label in labels_by_frame.get(t, []):
                streamed.lut[label_id] = ctc_label
            write_tiff(path, streamed, compression="zlib")
            present_by_frame.append(streamed.present)
            continue
        lut = np.zeros(int(mask.max()) + 1, dtype=dtype)
        for label_id, ctc_label in labels_by_frame.get(t, []):
            if label_id < lut.size:
                lut[label_id] = ctc_label
        if isinstance(mask, SparseLabels):
            # The frame's foreground only: its labels are listed from it, and the file is written
            # a plane at a time -- the same bytes as the dense ``lut[mask]``.
            present_by_frame.append({int(v) for v in present_labels(lut[present_labels(mask.labels)])})
            write_tiff(path, SparsePlanes(mask, lut), compression="zlib")
            continue
        # bincount, not np.unique: one O(N) pass with no sort over a large 3-D frame.
        out, present = _relabel_frame(mask, lut)
        present_by_frame.append(present)
        tifffile.imwrite(path, out, compression="zlib", bigtiff=needs_bigtiff(out.nbytes))

    errors = validate_ctc_result(ctc_tracks, present_by_frame)
    if errors:
        shown = "\n  ".join(errors[:20])
        more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(
            f"CTC export to {output_dir} is invalid ({len(errors)} problem(s)); res_track.txt was not "
            f"written.\n  {shown}{more}\nThe lineage and the label masks disagree: every track "
            f"in the lineage must have pixels in its masks in every frame it spans."
        )

    with open(res_track, "w", encoding="utf-8", newline="\n") as f:
        for row in ctc_tracks:
            f.write(" ".join(str(v) for v in row) + "\n")

    logger.info(f"Wrote CTC results ({len(ctc_tracks)} tracks, {n_frames} frames) to {output_dir}")
    return output_dir
