"""Evidence for short tracks hidden by a terminal segmentation merge.

This preserves observations, not a reconstructed division or a mask inside a fused
object. Object/timepoint keys remain valid when track IDs are compacted later.
"""

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .file_utils import iter_plane_blocks, read_tiff_volume, strip_stack


def _paired_blocks(first, second):
    a, b = strip_stack(first), strip_stack(second)
    if a is not None and b is not None:
        if a.shape != b.shape:
            raise ValueError("Terminal-merge evidence requires equal mask grids")
        # Equal plane counts even when the two files use different integer dtypes.
        for (za, aa), (zb, bb) in zip(
            iter_plane_blocks(a, group_bytes=8 * a.plane_bytes, workers=2),
            iter_plane_blocks(b, group_bytes=8 * b.plane_bytes, workers=2),
            strict=True,
        ):
            if za != zb:
                raise ValueError("Unaligned terminal-merge mask blocks")
            yield aa, bb
    else:
        a, b = read_tiff_volume(first), read_tiff_volume(second)
        if a.shape != b.shape:
            raise ValueError("Terminal-merge evidence requires equal mask grids")
        yield a, b


def _overlap_counts(a, b) -> dict[tuple[int, int], int]:
    foreground = (a > 0) & (b > 0)
    x, y = a[foreground], b[foreground]
    if not x.size:
        return {}
    if int(x.max()) <= np.iinfo(np.uint32).max and int(y.max()) <= np.iinfo(np.uint32).max:
        # Sorting scalar keys avoids the much slower lexicographic row sort.
        keys = (x.astype(np.uint64) << np.uint64(32)) | y.astype(np.uint64)
        values, nums = np.unique(keys, return_counts=True)
        return {(int(v) >> 32, int(v) & 0xFFFFFFFF): int(n) for v, n in zip(values, nums, strict=True)}
    pairs, nums = np.unique(np.column_stack((x.astype(np.uint64), y.astype(np.uint64))), axis=0, return_counts=True)
    return {(int(pair[0]), int(pair[1])): int(n) for pair, n in zip(pairs, nums, strict=True)}


def find_terminal_merges(tracks: dict, file_list, min_length: int) -> dict[int, dict]:
    """Return conservative merge candidates exempt only from the minimum-length gate.

    Both the disappearing object and a continuing host must retain >50% of their
    voxels in the same next-frame object. Their sizes must be comparable (1:4 to
    4:1), and the fused volume must be 65-135% of their combined volume. These
    heuristic bounds are review criteria, not a biological apoptosis/division call.
    No interpolation, parent reassignment or next-frame label is created.
    """
    if min_length <= 1:
        return {}
    return _merge_evidence(tracks, file_list, {tid for tid, points in tracks.items() if 0 < len(points) < min_length})


def find_sister_refusions(tracks: dict, file_list, max_frames: int) -> dict[int, dict]:
    """Return daughters of 2..``max_frames`` detections whose end fuses into their own sister.

    The mother was cut in two and the pieces re-formed, so it never divided. The voxel
    evidence is the terminal-merge test with the host required to be a sister (a track with
    the same parent), and without the 1:4 size gate: a small piece re-joining the nucleus it
    was cut from is the plainest case (0.19 and 0.24 of the sister on the Liberali run).
    Fused into a neighbour, a daughter may be real and is left alone. One-frame daughters
    are not tested here: ``find_terminal_merges`` already covers them.
    """
    if max_frames < 2:
        return {}
    born = defaultdict(set)
    for tid, points in tracks.items():
        parent = getattr(min(points, key=lambda n: n.timepoint), "parent_id", None) if points else None
        if parent is not None:
            born[parent].add(tid)
    sisters = {d: kids - {d} for kids in born.values() if len(kids) > 1 for d in kids}
    candidates = {d for d in sisters if 2 <= len(tracks[d]) <= max_frames}
    evidence = _merge_evidence(tracks, file_list, candidates, comparable_sizes=False)
    return {
        tid: ev
        for tid, ev in evidence.items()
        if any(
            int(n.timepoint) == ev["observed_timepoint"] and int(n.label_id) == ev["host_previous_object_id"]
            for s in sisters[tid]
            for n in tracks[s]
        )
    }


def _merge_evidence(tracks: dict, file_list, candidate_ids: set, *, comparable_sizes: bool = True) -> dict[int, dict]:
    """Voxel-overlap evidence that each candidate's last object fuses into a continuing host."""
    paths = {int(tp): str(path) for path, tp in file_list}
    by_frame: dict[int, dict[int, tuple[int, Any]]] = defaultdict(dict)
    ends = defaultdict(list)
    for tid, points in tracks.items():
        for n in points:
            by_frame[int(n.timepoint)][int(n.label_id)] = (int(tid), n)
        if points and tid in candidate_ids:
            last = max(points, key=lambda n: n.timepoint)
            tp = int(last.timepoint)
            if tp in paths and tp + 1 in paths:
                ends[tp].append((int(tid), last))
    evidence = {}
    for tp, candidates in ends.items():
        counts_a: Counter[int] = Counter()
        counts_b: Counter[int] = Counter()
        overlaps: Counter[tuple[int, int]] = Counter()
        for a, b in _paired_blocks(paths[tp], paths[tp + 1]):
            for arr, counts in ((a, counts_a), (b, counts_b)):
                ids, nums = np.unique(arr[arr > 0], return_counts=True)
                counts.update(dict(zip(map(int, ids), map(int, nums), strict=True)))
            overlaps.update(_overlap_counts(a, b))
        successors = defaultdict(list)
        for (old, new), count in overlaps.items():
            if count > 0.5 * counts_a[old]:
                successors[old].append((new, count))
        for tid, last in candidates:
            label = int(last.label_id)
            volume = counts_a[label]
            # Corrective passes can replace a segmentation object. Do not infer
            # evidence from an old source mask for a different in-memory object.
            if volume <= 0 or volume != int(last.area):
                continue
            for next_label, overlap in successors[label]:
                target = by_frame[tp + 1].get(next_label)
                if target is None or target[0] == tid:
                    continue
                hosts = [(old, n) for old, (host_tid, n) in by_frame[tp].items() if host_tid == target[0]]
                if len(hosts) != 1:
                    continue
                host_label, host = hosts[0]
                host_volume = counts_a[host_label]
                if host_label == label or not host_volume or host_volume != int(host.area):
                    continue
                host_overlap = overlaps[host_label, next_label]
                ratio = counts_b[next_label] / (volume + host_volume)
                if (
                    host_overlap > 0.5 * host_volume
                    and (not comparable_sizes or 0.25 <= volume / host_volume <= 4.0)
                    and 0.65 <= ratio <= 1.35
                    and counts_b[next_label] == int(target[1].area)
                ):
                    evidence[tid] = {
                        "status": "segmentation_merge_candidate",
                        "observed_timepoint": tp,
                        "observed_object_id": label,
                        "merged_timepoint": tp + 1,
                        "merged_object_id": next_label,
                        "host_previous_object_id": host_label,
                        "observed_overlap_fraction": overlap / volume,
                        "host_overlap_fraction": host_overlap / host_volume,
                        "combined_volume_ratio": ratio,
                    }
    return evidence
