"""Frame-to-frame tracking of structure instances (Nellie organelles / branches).

Links the per-timepoint instance masks of one scene and channel over time by
voxel overlap, holding only two frames in memory at a time. Outputs follow the
nuclei tracking layout, ``tracked/<mask folder>_tracked/<scene>_C<ch>/``
(:func:`bfs2.segmentation.structure_segmentation.structure_tracked_dir`):

* ``<stem>_tracked.tif`` per timepoint — the instance mask's voxels labelled
  with their track id;
* ``object_id_to_track_id.csv`` — ``scene_id, timepoint, object_id, track_id,
  parent_id``, the same lookup table nuclei tracking writes, which is how tracks
  join feature rows measured on the instance masks (``object_id`` = the
  instance label). ``parent_id`` is the parent's track id on the row where a
  piece split off, 0 elsewhere — nuclei tracking sets it on a daughter in its
  division frame the same way. The trailing ``lineage_id`` (below) is
  structure tracking's own;
* ``track_events.csv`` — per object: event, predecessor, ``parent_track_id``,
  ``lineage_id``, gap, ``one_to_one``, merged tracks, centroid, and motility in µm/min (``displacement_um``,
  ``speed_um_per_min``, ``acceleration_um_per_min2``, ``directionality``).

It replaces Nellie's whole-series tracking, which held the entire series in
memory-mapped intermediates (>150 GB for 100 timepoints of 71x741x701) and
crashes on the GPU path in Nellie 1.0.4.

Every object in a frame has its own track id, so the tracked mask separates
instances exactly as the instance mask does. Mitochondria (and a per-frame
segmentation's cut lines) split and rejoin constantly: when an object splits,
the piece overlapping it most continues its track and every other piece starts a
new track whose ``parent_track_id`` is the parent's; when objects merge, the
merged object continues the track of its largest overlap and the others end
(listed in ``merged_track_ids``). Both can happen at once: when the merged
object's largest overlap continues in a bigger piece, the merged object is a
split piece of it (a new track) that still lists the tracks merged into it.

On Tom20 most split pieces rejoin within a couple of frames, so track ids are
short-lived. ``lineage_id`` — the track at the root of an object's chain of
splits — follows an organelle through that splitting and rejoining; it is the
id to group by for per-organelle time series.

Each object also records its own predecessor (``prev_structure_id`` at
``prev_timepoint``) and whether that step was ``one_to_one`` (neither object
overlapped anything else). Motility is measured only on one-to-one steps: across
a split or merge the centroid jumps by the pieces' offset, not by movement
(measured on Tom20: split pieces median 1.98 um/frame vs 0.24 for 1:1 steps).

Linking, per consecutive pair of frames. Every threshold is physical, so the
settings mean the same thing at any frame rate or voxel size:

* objects smaller than ``min_volume_um3`` are not tracked (per-frame
  segmentation flickers at that size and each speck would start a track);
* overlaps between every previous and current object are counted in one pass
  (sparse ``unique`` over encoded label pairs, on the GPU when available). An
  overlap counts only when it covers at least ``min_overlap_frac`` of the
  smaller of the two objects, so a sliver of contact cannot carry a track;
* each current object's predecessor is the previous object it overlaps most.
  Of the pieces sharing a predecessor, the largest overlap CONTINUES its track
  and the rest SPLIT off it (a new track, ``event="split"``);
* previous objects left without a piece of their own MERGED into their
  largest-overlap successor (their track ids in ``merged_track_ids``);
* objects that overlap nothing are matched (Hungarian) to previous objects with
  no successor, or to objects that vanished up to ``max_gap`` frames earlier
  (gap closing: per-frame segmentation drops small organelles for a frame or
  two). A candidate that last appeared ``k`` frames back may be at most
  ``max_speed_um_min * frame_interval_min * k`` away; within that, the cost is
  the distance as a fraction of the allowed distance, plus the frames skipped,
  so an adjacent-frame match always beats a gap. Otherwise a new track APPEARS.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment

from bfs2.tracking.iou_matching import compute_intersection_counts_sparse_cpu, compute_intersection_counts_sparse_gpu
from bfs2.utils.path_utils import win_safe_path
from bfs2.utils.tiff_writer import imwrite as tiff_imwrite
from bfs2.utils.tiff_writer import narrow_label_dtype

logger = logging.getLogger(__name__)

_TP_RE = re.compile(r"_T(\d+)")
DEFAULT_MIN_VOLUME_UM3 = 0.1
# 1 um per frame at Nellie's HuMomentTracking default, expressed per minute for a 4.2 s frame.
DEFAULT_MAX_SPEED_UM_MIN = 15.0
DEFAULT_MAX_GAP = 1
DEFAULT_MIN_OVERLAP_FRAC = 0.0


def _load_labels(path: Path) -> np.ndarray:
    arr = np.asarray(tifffile.imread(str(path)))
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _objects(
    labels: np.ndarray, spacing: tuple[float, ...], min_voxels: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(tracked ids, their centroids in µm, their voxel counts, keep-lut) for the objects of ``labels``.

    ``keep-lut[label]`` is the label itself for objects of at least ``min_voxels``
    and 0 for smaller ones, so ``keep_lut[labels]`` drops the specks.
    """
    flat = labels.ravel()
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, labels.ndim)), np.zeros(0, np.int64), np.zeros(1, np.int64)
    lab = flat[nz].astype(np.int64)
    n = int(lab.max()) + 1
    vox = np.bincount(lab, minlength=n)
    ids = np.flatnonzero(vox >= max(1, min_voxels))
    ids = ids[ids > 0]
    coords = np.unravel_index(nz, labels.shape)
    cent = np.stack(
        [np.bincount(lab, weights=c, minlength=n)[ids] / vox[ids] * s for c, s in zip(coords, spacing, strict=True)],
        axis=1,
    )
    keep = np.zeros(n, np.int64)
    keep[ids] = ids
    return ids, cent, vox[ids], keep


def _best(keys: np.ndarray, others: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each distinct ``keys`` value, the ``others`` value with the largest count (ties -> lowest)."""
    order = np.lexsort((others, -counts, keys))
    k = keys[order]
    first = np.concatenate(([0], np.flatnonzero(np.diff(k)) + 1)) if k.size else np.zeros(0, np.int64)
    return k[first], others[order][first]


@dataclass
class _Frame:
    """The tracked objects of one frame: ids, centroids (µm), voxel counts, track ids."""

    tp: int
    ids: np.ndarray
    xyz: np.ndarray
    vox: np.ndarray
    track: dict[int, int]


@dataclass
class _Dropouts:
    """Objects that vanished, kept as gap-closing candidates for up to ``max_gap`` frames."""

    tp: np.ndarray
    ids: np.ndarray
    xyz: np.ndarray
    track: np.ndarray
    gap: np.ndarray  # frames that will have been skipped if matched in the next frame

    @classmethod
    def empty(cls, ndim: int) -> _Dropouts:
        z = np.zeros(0, np.int64)
        return cls(z, z, np.zeros((0, ndim)), z, z)


def _link(
    prev: np.ndarray,
    curr: np.ndarray,
    prev_f: _Frame,
    curr_f: _Frame,
    next_id: int,
    dropouts: _Dropouts,
    *,
    max_step_um: float,
    min_overlap_frac: float,
) -> tuple[list[dict], int, np.ndarray, np.ndarray]:
    """Track id, predecessor and event for every tracked object of ``curr``.

    Fills ``curr_f.track``. Returns the events, the next free track id, the
    previous objects left without a successor, and a mask of the ``dropouts``
    matched here.
    """
    overlap = compute_intersection_counts_sparse_gpu(prev, curr) or compute_intersection_counts_sparse_cpu(prev, curr)
    if overlap is None:
        p = c = n = np.zeros(0, np.int64)
    else:
        p, c, n = (np.asarray(a, np.int64) for a in overlap)
    if p.size and min_overlap_frac > 0:
        smaller = np.minimum(prev_f.vox[np.searchsorted(prev_f.ids, p)], curr_f.vox[np.searchsorted(curr_f.ids, c)])
        keep = n >= min_overlap_frac * smaller
        p, c, n = p[keep], c[keep], n[keep]
    succ_p, succ_c = _best(p, c, n)  # each previous object's largest-overlap successor
    pred_c, pred_p = _best(c, p, n)  # each current object's largest-overlap predecessor
    best_succ = dict(zip(succ_p.tolist(), succ_c.tolist(), strict=True))
    best_pred = dict(zip(pred_c.tolist(), pred_p.tolist(), strict=True))

    # Overlap partners per object: a step is one-to-one only when neither side touches anything else.
    n_succ = dict(zip(*np.unique(p, return_counts=True), strict=True))
    n_pred = dict(zip(*np.unique(c, return_counts=True), strict=True))
    # Of the current objects whose predecessor is ``pid`` (its pieces), the one overlapping it most
    # continues its track; every other piece split off and starts a new track (one id per object).
    is_piece = np.fromiter(
        (best_pred.get(ci) == pi for pi, ci in zip(p.tolist(), c.tolist(), strict=True)), bool, p.size
    )
    cont_p, cont_c = _best(p[is_piece], c[is_piece], n[is_piece])
    continuer = dict(zip(cont_p.tolist(), cont_c.tolist(), strict=True))
    track = curr_f.track
    rows: dict[int, dict] = {}
    for cid, pid in best_pred.items():
        parent_track = prev_f.track[pid]
        if continuer[pid] == cid:
            track[cid], event, parent = parent_track, "continue", 0
        else:
            track[cid], event, parent = next_id, "split", parent_track
            next_id += 1
        rows[cid] = {
            "event": event,
            "prev_timepoint": prev_f.tp,
            "prev_structure_id": pid,
            "parent_track_id": parent,
            "gap": 0,
            "one_to_one": n_succ[pid] == 1 and n_pred[cid] == 1,
        }
    # A previous object with overlap but no piece of its own merged into its largest-overlap successor.
    merged: dict[int, set[int]] = {}
    for pid, cid in best_succ.items():
        if pid not in continuer:
            merged.setdefault(cid, set()).add(prev_f.track[pid])

    # No overlap: previous objects with no successor (gap 0), then earlier dropouts (gap >= 1).
    lone_curr = curr_f.ids[~np.isin(curr_f.ids, pred_c)]
    lone_prev = prev_f.ids[~np.isin(prev_f.ids, succ_p)]
    n_lone = lone_prev.size
    cand_xyz = np.concatenate([prev_f.xyz[np.searchsorted(prev_f.ids, lone_prev)], dropouts.xyz])
    cand_id = np.concatenate([lone_prev, dropouts.ids])
    cand_tp = np.concatenate([np.full(n_lone, prev_f.tp, np.int64), dropouts.tp])
    cand_track = np.concatenate([np.array([prev_f.track[i] for i in lone_prev.tolist()], np.int64), dropouts.track])
    cand_gap = np.concatenate([np.zeros(n_lone, np.int64), dropouts.gap])
    matched = np.zeros(cand_id.size, bool)
    if lone_curr.size and cand_id.size and max_step_um > 0:  # 0 = overlap-only linking
        cpos = np.searchsorted(curr_f.ids, lone_curr)
        dist = np.linalg.norm(cand_xyz[:, None, :] - curr_f.xyz[cpos][None, :, :], axis=2)
        allowed = max_step_um * (cand_gap + 1)[:, None]
        cost = np.where(dist <= allowed, dist / allowed + cand_gap[:, None], np.inf)
        finite = np.isfinite(cost)
        if finite.any():
            rr, cc = linear_sum_assignment(np.where(finite, cost, 1e12))
            for r, k in zip(rr.tolist(), cc.tolist(), strict=True):
                if finite[r, k]:
                    cid = int(lone_curr[k])
                    matched[r] = True
                    track[cid] = int(cand_track[r])
                    rows[cid] = {
                        "event": "continue",
                        "prev_timepoint": int(cand_tp[r]),
                        "prev_structure_id": int(cand_id[r]),
                        "parent_track_id": 0,
                        "gap": int(cand_gap[r]),
                        "one_to_one": True,
                    }
    for cid in curr_f.ids.tolist():
        if cid not in track:
            track[cid] = next_id
            rows[cid] = {
                "event": "appear",
                "prev_timepoint": 0,
                "prev_structure_id": 0,
                "parent_track_id": 0,
                "gap": 0,
                "one_to_one": False,
            }
            next_id += 1

    events = [
        {
            "structure_id": cid,
            "track_id": track[cid],
            **rows[cid],
            "merged_track_ids": ";".join(map(str, sorted(merged.get(cid, ())))),
        }
        for cid in curr_f.ids.tolist()
    ]
    vanished = lone_prev[~matched[:n_lone]]
    return events, next_id, vanished, matched[n_lone:]


def _lineage_ids(ev: pd.DataFrame) -> pd.Series:
    """Each row's lineage: the track id at the root of its chain of splits.

    A track split off another carries ``parent_track_id`` on its first row only;
    a parent track always has a lower id than its pieces, so resolving tracks in
    id order sees every parent first.
    """
    parent = ev.groupby("track_id")["parent_track_id"].max()
    root: dict[int, int] = {}
    for tid, par in zip(parent.index.tolist(), parent.tolist(), strict=True):
        root[tid] = root.get(par, par) if par else tid
    return ev["track_id"].map(root)


def _add_motility(ev: pd.DataFrame, frame_interval_min: float) -> pd.DataFrame:
    """Per-object motility against the object's own predecessor, in µm and minutes.

    Measured only on ``one_to_one`` steps: across a split or merge the centroid
    jumps by the pieces' offset rather than by movement. ``directionality`` is the
    cosine of the turn between the predecessor's step and this one (1 = straight
    on, -1 = reversal). Objects with no measurable step get NaN.
    """
    pos = ["centroid_z_um", "centroid_y_um", "centroid_x_um"]
    link = ["prev_timepoint", "prev_object_id"]
    prev_pos = ev[["timepoint", "object_id", *pos]].rename(
        columns={"timepoint": "prev_timepoint", "object_id": "prev_object_id", **{c: f"_p_{c}" for c in pos}}
    )
    d = ev[pos].to_numpy(float) - ev[link].merge(prev_pos, on=link, how="left")[[f"_p_{c}" for c in pos]].to_numpy(
        float
    )
    d[~ev["one_to_one"].astype(bool).to_numpy()] = np.nan
    dt = (ev["timepoint"].to_numpy(float) - ev["prev_timepoint"].to_numpy(float)) * float(frame_interval_min)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.linalg.norm(d, axis=1)
        speed = np.where(dt > 0, disp / dt, np.nan)
    steps = ev[["timepoint", "object_id"]].rename(
        columns={"timepoint": "prev_timepoint", "object_id": "prev_object_id"}
    )
    steps[["_s", "_dz", "_dy", "_dx"]] = np.column_stack([speed, d])
    prev_step = ev[link].merge(steps, on=link, how="left")[["_s", "_dz", "_dy", "_dx"]].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        norms = disp * np.linalg.norm(prev_step[:, 1:], axis=1)
        out = ev.copy()
        out["displacement_um"] = disp
        out["speed_um_per_min"] = speed
        out["acceleration_um_per_min2"] = np.where(dt > 0, (speed - prev_step[:, 0]) / dt, np.nan)
        out["directionality"] = np.where(norms > 0, np.einsum("ij,ij->i", d, prev_step[:, 1:]) / norms, np.nan)
    return out


def track_structure_series(
    mask_paths: Sequence[Path],
    out_dir: Path,
    *,
    scene_id: str,
    voxel_xy_um: float | None,
    voxel_z_um: float | None,
    frame_interval_min: float | None,
    max_speed_um_min: float = DEFAULT_MAX_SPEED_UM_MIN,
    max_gap: int = DEFAULT_MAX_GAP,
    min_overlap_frac: float = DEFAULT_MIN_OVERLAP_FRAC,
    min_volume_um3: float = DEFAULT_MIN_VOLUME_UM3,
) -> dict[str, list[Path]]:
    """Track the instances in ``mask_paths`` (one scene/channel, ordered by timepoint) into ``out_dir``.

    Writes a ``*_tracked.tif`` per mask, ``object_id_to_track_id.csv`` and
    ``track_events.csv`` (see the module docstring). Objects below
    ``min_volume_um3`` get track id 0 and no rows.

    Raises:
        ValueError: when the voxel size or the frame interval is unknown; the
            thresholds are in µm and µm/min and would silently mean something else.
    """
    paths = sorted((Path(p) for p in mask_paths), key=lambda p: int(m.group(1)) if (m := _TP_RE.search(p.stem)) else 0)
    if not paths:
        return {"tracks": [], "lut": [], "events": []}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (voxel_xy_um and voxel_z_um):
        raise ValueError(
            "Structure tracking needs voxel_xy_um and voxel_z_um: its volume and distance thresholds are in um. "
            "Load Data fills them from the raw file."
        )
    if not frame_interval_min or frame_interval_min <= 0:
        raise ValueError(
            "Structure tracking needs the frame interval (frame_interval_min): its speed limit is in um/min. "
            "Load Data fills it from the file metadata; set it by hand for files that carry none."
        )
    sxy, sz = float(voxel_xy_um), float(voxel_z_um)
    max_step_um = float(max_speed_um_min) * float(frame_interval_min)
    max_gap = max(0, int(max_gap))
    logger.info(
        "Tracking %s: max %.3g um/min x %.4g min/frame = %.3g um per frame, gap <= %d frame(s), "
        "min overlap %.0f%%, min volume %.3g um3",
        paths[0].parent,
        max_speed_um_min,
        frame_interval_min,
        max_step_um,
        max_gap,
        100 * min_overlap_frac,
        min_volume_um3,
    )

    track_paths: list[Path] = []
    all_events: list[dict] = []
    ndim = _load_labels(paths[0]).ndim
    dropouts = _Dropouts.empty(ndim)
    prev: np.ndarray | None = None
    prev_f: _Frame | None = None
    next_id = 1
    for i, path in enumerate(paths):
        raw = _load_labels(path)
        spacing = (sz, sxy, sxy)[-raw.ndim :]
        min_voxels = int(np.ceil(min_volume_um3 / float(np.prod(spacing)))) if min_volume_um3 > 0 else 1
        ids, xyz, vox, keep = _objects(raw, spacing, min_voxels)
        curr = keep[raw]  # specks removed: they neither start nor carry tracks
        tp = int(m.group(1)) if (m := _TP_RE.search(path.stem)) else i
        curr_f = _Frame(tp, ids, xyz, vox, {})
        if prev is None or prev_f is None or prev.shape != curr.shape:
            if prev is not None:
                logger.warning("Shape changed at %s; tracks restart", path.name)
            events = []
            for cid in ids.tolist():
                curr_f.track[cid] = next_id
                events.append(
                    {
                        "structure_id": cid,
                        "track_id": next_id,
                        "event": "start",
                        "prev_timepoint": 0,
                        "prev_structure_id": 0,
                        "parent_track_id": 0,
                        "gap": 0,
                        "one_to_one": False,
                        "merged_track_ids": "",
                    }
                )
                next_id += 1
            dropouts = _Dropouts.empty(ndim)
        else:
            events, next_id, vanished, used = _link(
                prev,
                curr,
                prev_f,
                curr_f,
                next_id,
                dropouts,
                max_step_um=max_step_um,
                min_overlap_frac=min_overlap_frac,
            )
            # Dropout candidates for the next frame: this frame's vanished objects (1 frame
            # skipped if they reappear next), plus older unmatched ones, one frame older.
            vpos = np.searchsorted(prev_f.ids, vanished)
            keep_old = ~used & (dropouts.gap + 1 <= max_gap)
            dropouts = _Dropouts(
                np.concatenate([np.full(vanished.size, prev_f.tp, np.int64), dropouts.tp[keep_old]]),
                np.concatenate([vanished, dropouts.ids[keep_old]]),
                np.concatenate([prev_f.xyz[vpos], dropouts.xyz[keep_old]]),
                np.concatenate(
                    [np.array([prev_f.track[v] for v in vanished.tolist()], np.int64), dropouts.track[keep_old]]
                ),
                np.concatenate([np.ones(vanished.size, np.int64), dropouts.gap[keep_old] + 1]),
            )
            if max_gap == 0:
                dropouts = _Dropouts.empty(ndim)

        lut = np.zeros(int(raw.max()) + 1, dtype=np.int64)
        if curr_f.track:
            lut[np.fromiter(curr_f.track.keys(), np.int64)] = np.fromiter(curr_f.track.values(), np.int64)
        out = out_dir / path.name.replace("_masks.tif", "_tracked.tif")
        tiff_imwrite(
            win_safe_path(out), narrow_label_dtype(lut[raw]), metadata={"axes": "ZYX" if raw.ndim == 3 else "YX"}
        )
        track_paths.append(out)
        pos = dict(zip(ids.tolist(), xyz.tolist(), strict=True))
        for e in events:
            zyx = pos[e["structure_id"]]
            e["centroid_z_um"], e["centroid_y_um"], e["centroid_x_um"] = ([0.0] * (3 - len(zyx))) + zyx
        all_events.extend({"timepoint": tp, **e} for e in events)
        prev, prev_f = curr, curr_f

    ev = pd.DataFrame(all_events).rename(columns={"structure_id": "object_id", "prev_structure_id": "prev_object_id"})
    columns = [
        "timepoint",
        "object_id",
        "track_id",
        "event",
        "prev_timepoint",
        "prev_object_id",
        "parent_track_id",
        "lineage_id",
        "gap",
        "one_to_one",
        "merged_track_ids",
        "centroid_z_um",
        "centroid_y_um",
        "centroid_x_um",
    ]
    if len(ev):
        ev["lineage_id"] = _lineage_ids(ev)
    ev = _add_motility(ev.reindex(columns=columns), frame_interval_min) if len(ev) else ev.reindex(columns=columns)
    ev.insert(0, "scene_id", scene_id)
    events_path = out_dir / "track_events.csv"
    ev.to_csv(win_safe_path(events_path), index=False, lineterminator="\n")
    lut = ev[["scene_id", "timepoint", "object_id", "track_id"]].assign(
        parent_id=ev["parent_track_id"], lineage_id=ev["lineage_id"]
    )
    lut_path = out_dir / "object_id_to_track_id.csv"
    lut.to_csv(win_safe_path(lut_path), index=False, lineterminator="\n")
    logger.info("Tracked %d timepoint(s) of %s: %d track(s) -> %s", len(paths), scene_id, next_id - 1, out_dir)
    return {"tracks": track_paths, "lut": [lut_path], "events": [events_path]}
