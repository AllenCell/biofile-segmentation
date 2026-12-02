"""Tracking must not depend on how a segmentation happens to number its objects.

The Cell Tracking Challenge's ERR_SEG masks are its silver-truth masks voxel for voxel with
the labels permuted, and BFS tracked 5 of 32 sequences differently on them (Fluo-N2DH-SIM+ 02:
0.9960 -> 0.9873 CLB): every step that visited a frame's nuclei in turn, or broke a tie
between two, did so in label order. The same frames under any numbering must give the same
lineage, compared here by where each object is rather than by its label.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker
from bfs2.tracking.sparse_labels import SparseLabels


def _disk(mask: np.ndarray, y: int, x: int, r: int, label: int) -> None:
    yy, xx = np.ogrid[: mask.shape[1], : mask.shape[2]]
    mask[1:3][:, (yy - y) ** 2 + (xx - x) ** 2 <= r * r] = label


def _frames() -> list[np.ndarray]:
    """One nucleus for three frames, then two of its own size placed mirror-symmetrically on it.

    Each newcomer overlaps the nucleus exactly as much as the other and lies exactly as far
    away, and together they are twice its volume, so this is no division: one continues the
    track and the other starts one, and nothing but an order between them decides which.
    """
    frames = []
    for t in range(6):
        m = np.zeros((4, 48, 64), dtype=np.uint16)
        if t < 3:
            _disk(m, 24, 32, 6, 1)
        else:
            _disk(m, 24, 25, 6, 1)
            _disk(m, 24, 39, 6, 2)
        frames.append(m)
    return frames


def _lineage(frames: list[np.ndarray], tmp_path) -> set[tuple]:
    """Track ``frames``; return every link and division as (t, first voxel) -> (t', first voxel)."""
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    tmp_path.mkdir()
    file_list = []
    for t, m in enumerate(frames):
        path = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(path, m)
        file_list.append((str(path), t))
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": False,
        "search_radius": 30.0,
        "voxel_xy_um": "1.0",
        "voxel_z_um": "1.0",
        "tracking_method": "overlap",
    }
    out = tmp_path / "out"
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]

    def place(t: int, label: int) -> tuple[int, int]:
        return t, int(np.flatnonzero(frames[t].ravel() == label)[0])

    edges = set()
    ends = {}
    for tid, dets in tracks.items():
        dets = sorted(dets, key=lambda d: d["timepoint"])
        ends[int(tid)] = place(dets[-1]["timepoint"], dets[-1]["label_id"])
        for a, b in zip(dets, dets[1:], strict=False):
            edges.add((place(a["timepoint"], a["label_id"]), place(b["timepoint"], b["label_id"])))
    for dets in tracks.values():
        first = min(dets, key=lambda d: d["timepoint"])
        if first.get("parent_id"):
            edges.add((ends[int(first["parent_id"])], place(first["timepoint"], first["label_id"])))
    return edges


def _relabelled(frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Every frame's labels mapped through a random bijection onto random 16-bit values."""
    out = []
    for m in frames:
        labels = np.unique(m[m > 0])
        lut = np.zeros(int(m.max()) + 1, dtype=np.uint16)
        lut[labels] = rng.choice(np.arange(1, 65536), size=labels.size, replace=False)
        out.append(lut[m])
    return out


@pytest.mark.integration
def test_the_lineage_is_the_same_under_any_label_numbering(tmp_path):
    pytest.importorskip("tifffile")
    frames = _frames()
    reference = _lineage(frames, tmp_path / "given")
    assert len(reference) == 7, "the nucleus continues onto one newcomer, and both newcomers carry on"

    swapped = [np.where(m == 1, 2, np.where(m == 2, 1, m)).astype(np.uint16) for m in frames]
    assert _lineage(swapped, tmp_path / "swapped") == reference
    rng = np.random.default_rng(0)
    for k in range(4):
        assert _lineage(_relabelled(frames, rng), tmp_path / f"random{k}") == reference


def _nucleus(label: int, centroid: tuple[float, float, float], area: int) -> Nucleus:
    return Nucleus(label_id=label, mask=None, timepoint=0, centroid=centroid, area=area)


@pytest.mark.unit
def test_a_frames_nuclei_are_kept_in_the_order_they_lie_in_the_frame():
    tracker = NucleusTracker(search_radius=10.0)
    a, b, c = _nucleus(9, (0.0, 5.0, 1.0), 4), _nucleus(3, (0.0, 1.0, 7.0), 4), _nucleus(5, (0.0, 1.0, 2.0), 4)
    sparse = SparseLabels((1, 10, 10), np.array([12, 17, 51], dtype=np.int32), np.array([5, 3, 9], dtype=np.uint16))

    for given in ([a, b, c], [c, a, b], [b, c, a]):
        tracker.add_timepoint(0, given, sparse)
        assert tracker.timepoint_nuclei[0] == [c, b, a]


@pytest.mark.unit
def test_two_nuclei_with_the_same_centroid_and_size_are_ordered_by_their_first_voxel():
    """A plus and a diagonal cross of four pixels around one empty centre share both."""
    mask = np.zeros((1, 11, 11), dtype=np.uint16)
    for y, x in ((4, 5), (6, 5), (5, 4), (5, 6)):
        mask[0, y, x] = 7  # the plus
    for y, x in ((4, 4), (4, 6), (6, 4), (6, 6)):
        mask[0, y, x] = 3  # the cross: its first voxel, (4, 4), comes before the plus's (4, 5)
    plus, cross = _nucleus(7, (0.0, 5.0, 5.0), 4), _nucleus(3, (0.0, 5.0, 5.0), 4)
    tracker = NucleusTracker(search_radius=10.0)

    for given in ([plus, cross], [cross, plus]):
        tracker.add_timepoint(0, given, SparseLabels.from_dense(mask))
        assert tracker.timepoint_nuclei[0] == [cross, plus]
