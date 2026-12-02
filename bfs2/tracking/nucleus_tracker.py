"""Main nucleus tracking class and Nucleus dataclass.

This module implements the core NucleusTracker class that orchestrates frame-to-frame
linking, mitosis detection, gap closing, and track management. It supports both GPU
and CPU processing, with multiple matching strategies.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 690-2090
"""

import importlib.util
import inspect
import json
import logging
import math
import pickle
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from bfs2.utils.path_utils import win_safe_path

if TYPE_CHECKING:
    from .diagnostics_dump import DiagnosticsCollector

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.utils.xp import HAS_CUPY as USE_GPU

logger = logging.getLogger(__name__)

#: Frames at least this large take the paths built for volumes: the image evidence's sums on
#: the GPU, and the background median off a histogram. Both give the same answer as the
#: plain path, which is faster on small frames, where a dozen kernel launches and device
#: syncs (or a 65536-bin histogram) cost more than the work: on BF-C2DL-HSC's 1 Mvoxel
#: frames the GPU footprint sums took 12 ms a frame against 1.4 ms on the CPU.
LARGE_FRAME_VOXELS = 1 << 25
#: Voxels of a volume sent to the GPU at a time by extract_nuclei_from_mask (64 MB of uint16).
EXTRACT_BLOCK_VOXELS = 1 << 25


# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None

# Optional OR-Tools for sliding window optimization
HAS_ORTOOLS = importlib.util.find_spec("ortools") is not None

# Import our tracking modules
from . import (
    cost_functions,
    gap_closing,
    iou_matching,
    learned_scorer,
    mitosis_detection,
    plausibility_gates,
    sparse_labels,
)
from .label_order import position_key
from .ooc_frames import FrameTables
from .sparse_labels import ResidentFrames, SparseLabels, as_sparse, index_dtype

# Neighbourhood, in search radii, over which _local_flow takes the median move. Measured by
# linking the GT marker centroids of Fluo-N3DL-DRO, Fluo-N3DL-TRIC and Fluo-C2DL-Huh7 (both
# sequences) with this tracker's cost and no-link rule (search radius 1.5 marker spacings):
# wrong + missed links (of 65,203) were 29 with no flow, 35 at 1 radius, 18 at 2, 2 at 3, 0
# at 4 and 6, and 24 for one flow over the whole frame (DRO 01 does not move as one piece).
LOCAL_FLOW_RADII = 4.0
# Upper bound on the flow refinements of _local_flow; it stops as soon as the links repeat.
LOCAL_FLOW_MAX_PASSES = 5
# Fewest neighbouring links whose median move counts as a flow. With fewer, the "flow" is a
# handful of other cells' own motion and carrying a nucleus by it adds noise, not drift: on
# CTC Fluo-C2DL-MSC 02 (t3 -> t4) five cells each move ~145 px on their own, 181 px apart,
# and the median of four of them carried one cell onto another's track (CLB 1.000 -> 0.934).
# Measured with this tracker's main assignment (overlap cost, no-link rule) on the
# detections of all 38 CTC development sequences against their GT links, wrong
# continuation links on the segmented sequences: 601 with no flow, 609 with a flow from
# any neighbour (BF-C2DL-MuSC 01, 4-20 cells, alone +24), 593 / 588 / 584 / 579 / 576 /
# 581 / 583 at a minimum of 2 / 3 / 4 / 5 / 6 / 8 / 10 neighbours; MSC 02 has its one
# wrong link at 4 and none from 5. The marker sequences need a flow from few neighbours at
# the edge of the tissue (Fluo-N3DL-DRO 01: 23 wrong with no flow, 0 at 1-4, 2 at 5, 12 at
# 6, 23 at 8), so 5 -- the fewest that no segmented sequence is hurt by -- is also the most
# that still fixes the markers. Gating instead on how well the neighbours' median explains
# the neighbours' own moves (median residual below 0.5-1.0x the median move) left MSC 02's
# link wrong at every threshold and lost the BF-C2DL-HSC 01 drift fix below 1.0.
LOCAL_FLOW_MIN_NEIGHBOURS = 5
# Shortest flow, in radii of the nucleus it would carry, that is applied to segmented nuclei
# (stamped markers keep every flow). A flow well inside a nucleus cannot pair it with a
# neighbour; all it does is shift near-tie costs by |flow| / search radius. On the lattice H2B
# spheroid the neighbours' median jitter is 0.11-0.13 radii (p99 0.26-0.37, three 12-frame
# windows) -- 0.07-0.17 of its small search radius -- and that shift flipped four mitotic
# decisions (T210, T212, T285, T171) that the flow-free tracker gets right. The drift the flow
# exists for is a nucleus radius or more: the links it changes on BF-C2DL-HSC 01 are carried
# 1.2-1.3 radii (field jump ~12 px, cells ~19 px apart), and at 0.5 HSC 01 keeps its full gain
# (0.9193 without flow, 0.9432 with). What the floor gives up are gains from flows far inside
# the cells, i.e. near-tie flips: PhC-C2DH-U373 02 (6 cells of radius 30 px drifting 1-4 px,
# search radius 184 px) 0.9305 -> 0.9271 and BF-C2DL-HSC 02 0.9703 -> 0.9641, the no-flow values.
# At 0.25 HSC 02 kept 0.9663 while the lattice's own tail (p99 0.37) still gets a flow.
LOCAL_FLOW_MIN_RADII = 0.5


class Nucleus:
    """Minimal nucleus representation for tracking.

    Stores only essential data: label_id, timepoint, centroid, and area. The
    per-voxel mask is optional to save memory.

    Original lines: 690-760

    Attributes
    ----------
    label_id : int
        Original Cellpose label ID within the frame.
    mask : Optional
        Per-voxel binary mask (optional, usually None to save memory).
    timepoint : int
        Time index of this nucleus.
    centroid : Tuple[float, float, float]
        (z, y, x) centroid coordinates.
    area : int
        Number of voxels in the nucleus.
    volume_um3 : float
        Volume in cubic micrometers (area * voxel_z * voxel_y * voxel_x).
    track_id : Optional[int]
        Assigned track ID (None if not yet tracked).
    parent_id : Optional[int]
        Track ID of parent nucleus (for mitosis).
    children_ids : List[int]
        List of track IDs for child nuclei (for mitosis).
    track_length : int
        Number of timepoints in this track.
    last_seen : int
        Last timepoint where this track was observed.
    """

    def __init__(
        self,
        label_id: int,
        mask,
        timepoint: int,
        centroid: tuple[float, float, float] | None = None,
        area: int | None = None,
        bbox=None,
    ):
        """Initialize a Nucleus object.

        Parameters
        ----------
        label_id : int
            Original label ID from segmentation mask.
        mask
            Per-voxel mask (can be None).
        timepoint : int
            Time index.
        centroid : Optional[Tuple[float, float, float]], optional
            Pre-computed centroid. If None and mask is provided, computed lazily.
        area : Optional[int], optional
            Pre-computed area. If None, computed from mask if available.
        bbox : optional
            Bounding box (not currently used).
        """
        self.label_id = label_id
        self.mask = mask
        self.timepoint = timepoint

        if centroid is None and mask is not None:
            centroid = self._calculate_centroid()
        self.centroid = centroid

        if area is None:
            if mask is not None:
                area = int(np.sum(mask > 0))
            else:
                area = 0
        self.area = area
        self.volume_um3: float = 0.0  # Set by extract_nuclei_from_mask with voxel_size

        self.bbox = bbox
        # Cut by the edge of the imaged volume: the measured area is then only a
        # lower bound on the nucleus, which the growth gate must not treat as real.
        self.touches_border = False
        # Evidence of a terminal segmentation fusion; never an inferred parent edge.
        self.terminal_merge: dict[str, Any] | None = None
        # Intensity statistics of the nucleus's voxels in the matching intensity image, set by
        # extract_nuclei_from_mask when one is supplied; the appearance cost term needs both.
        self.intensity_mean: float | None = None
        self.intensity_std: float | None = None
        # Median intensity of the frame's unsegmented voxels, so that
        # ``area * (intensity_mean - intensity_background)`` is the nucleus's signal above
        # background: its DNA content for a nuclear stain, which a division conserves.
        self.intensity_background: float | None = None
        # Segmented in a single plane (a 2D recording): ``area`` is then a pixel area,
        # and sizes derived from it are those of a disk, not a sphere.
        self.planar = False
        # First and last z-slice the nucleus occupies, so the z-step gate can tell motion
        # (both faces move) from a segmentation that kept more or less of the object.
        self.z_range: tuple[int, int] | None = None

        # Tracking metadata
        self.track_id: int | None = None
        self.parent_id: int | None = None  # Track ID of parent (for mitosis lineage)
        self.children_ids: list[int] = []
        self.track_length = 1
        self.last_seen = timepoint

        # Frame-to-frame parent linkage (CellProfiler compatible)
        self.parent_object_number: int | None = None  # label_id in previous frame
        self.parent_image_number: int | None = None  # timepoint of parent
        # Frames this nucleus spent inside a neighbour's merged label just before this
        # detection (set by rejoin_merge_hidden_tracks); the gap gate does not count them.
        self.hidden_before: int = 0

        # Per-frame trajectory (3D) - computed by GPU batch after tracking
        self.trajectory_x: float | None = None
        self.trajectory_y: float | None = None
        self.trajectory_z: float | None = None  # 3D extension
        self.distance_traveled: float | None = None

    def _calculate_centroid(self) -> tuple[float, float, float]:
        """Calculate centroid from mask (slow, avoid in normal path).

        Original lines: 721-738
        """
        if self.mask is None:
            return (0.0, 0.0, 0.0)

        try:
            if USE_GPU and isinstance(self.mask, cp.ndarray):
                coords = cp.where(self.mask > 0)
                if len(coords[0]) > 0:
                    return (float(cp.mean(coords[0])), float(cp.mean(coords[1])), float(cp.mean(coords[2])))
            else:
                coords = np.where(self.mask > 0)
                if len(coords[0]) > 0:
                    return (float(np.mean(coords[0])), float(np.mean(coords[1])), float(np.mean(coords[2])))
        except Exception:
            pass

        return (0.0, 0.0, 0.0)


def _changed_link_rows(n_prev: int, rows, cols, new_rows, new_cols) -> np.ndarray:
    """Previous nuclei whose link (or lack of one) differs between two assignments."""
    old = np.full(n_prev, -1, dtype=np.intp)
    old[rows] = cols
    new = np.full(n_prev, -1, dtype=np.intp)
    new[new_rows] = new_cols
    return np.flatnonzero(old != new)


#: Nuclei whose neighbourhood ``_neighbour_median_moves`` gathers at once (each has hundreds of links).
NEIGHBOUR_MEDIAN_CHUNK = 4096


def _neighbour_median_moves(prev, owners, starts, rows, moves, reach) -> tuple[np.ndarray, np.ndarray]:
    """``np.median(moves[near], axis=0)`` for each nucleus ``i`` in ``owners``, with ``near`` the links
    starting within ``reach`` of it (``starts`` is the KD-tree of the links' starts) other than its own.

    Returns ``(flows, measured)``: ``measured`` where at least ``LOCAL_FLOW_MIN_NEIGHBOURS`` links are
    near. Per-axis medians of the same values as numpy's: the middle value of an odd count, the mean
    of the two middle values ((a + b) / 2) of an even one, from one row sort per nucleus of a chunk;
    a nucleus at a time it was ~0.2 ms each.
    """
    flows = np.zeros((len(owners), moves.shape[1]))
    measured = np.zeros(len(owners), dtype=bool)
    for a in range(0, len(owners), NEIGHBOUR_MEDIAN_CHUNK):
        chunk = owners[a : a + NEIGHBOUR_MEDIAN_CHUNK]
        found = starts.query_ball_point(prev[chunk], reach)
        lengths = np.fromiter((len(f) for f in found), dtype=np.intp, count=len(chunk))
        if not lengths.sum():
            continue
        link = np.concatenate([np.asarray(f, dtype=np.intp) for f in found])
        who = np.repeat(np.arange(len(chunk)), lengths)
        keep = rows[link] != chunk[who]
        link, who = link[keep], who[keep]
        count = np.bincount(who, minlength=len(chunk))
        ok = count >= LOCAL_FLOW_MIN_NEIGHBOURS
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        slot = np.arange(len(link)) - first[who]  # position within its nucleus's row (who is grouped)
        rows_ok = np.flatnonzero(ok)
        lower, upper = (count[rows_ok] - 1) // 2, count[rows_ok] // 2
        odd = count[rows_ok] % 2 == 1
        width = int(count.max()) if len(count) else 0
        for axis in range(moves.shape[1]):
            padded = np.full((len(chunk), max(width, 1)), np.inf)  # +inf sorts past every real move
            padded[who, slot] = moves[link, axis]
            padded = np.sort(padded[rows_ok], axis=1)
            at = np.arange(len(rows_ok))
            lo, hi = padded[at, lower], padded[at, upper]
            # + 0.0: numpy's mean adds onto a zero, which turns a median of -0.0 into 0.0
            flows[a + rows_ok, axis] = np.where(odd, hi, (lo + hi) / 2) + 0.0
        measured[a : a + len(chunk)] = ok
    return flows, measured


def _nearest_distances(nuclei: list[Nucleus], which: list[int], others: list[Nucleus]) -> list[float]:
    """Distance (voxels, unscaled) from each ``nuclei[i]`` for ``i`` in ``which`` to its closest nucleus in ``others``; inf without any."""
    if not which:
        return []
    if not others:
        return [float("inf")] * len(which)
    tree = cKDTree(np.array([n.centroid for n in others], dtype=np.float64))
    dist, _ = tree.query(np.array([nuclei[i].centroid for i in which], dtype=np.float64))
    return [float(d) for d in dist]


def _in_position_order(nuclei: list[Nucleus], sparse: "SparseLabels | FrameTables") -> list[Nucleus]:
    """``nuclei`` ordered by where they are (``label_order.position_key``), never by label.

    Two objects share a centroid and a size only when their shapes interleave (one enclosing
    the other); those are ordered by their first voxel, which no two objects share.
    """
    ordered = sorted(nuclei, key=position_key)
    if len({position_key(n) for n in ordered}) == len(ordered):
        return ordered
    if isinstance(sparse, FrameTables):
        return sorted(ordered, key=lambda n: (position_key(n), int(sparse.first_voxel[n.label_id])))
    labels, first = np.unique(sparse.labels, return_index=True)
    first_voxel = dict(zip(labels.tolist(), sparse.idx[first].tolist(), strict=True))
    return sorted(ordered, key=lambda n: (position_key(n), first_voxel.get(n.label_id, -1)))


def _division_gates(nuclei: list[Nucleus]) -> dict[str, Any]:
    """Split-division gates measured on the dimensionality of these nuclei (see PLANAR_DIVISION_GATES)."""
    return dict(mitosis_detection.PLANAR_DIVISION_GATES) if nuclei and nuclei[0].planar else {}


def _gap_skip_targets(t_list: list[int], max_gap_length: int) -> list[int]:
    """Window timepoints reachable from ``t_list[0]`` by a gap of 2..``max_gap_length``.

    The bound is the real timepoint DISTANCE, not the index into the window. Those are
    identical on a contiguous series, which is why bounding the index went unnoticed --
    but a frame that failed to load leaves a hole, and then the window's k-th entry is
    more than k frames away, so an index bound let the gap quietly exceed the setting.
    """
    t0 = t_list[0]
    return [t for t in t_list[2:] if 2 <= t - t0 <= max_gap_length]


class NucleusTracker:
    """GPU-accelerated nucleus tracker with overlap-based Hungarian matching.

    Supports multiple matching strategies:
    - "overlap" (default): IoU + distance Hungarian assignment
    - "legacy": KD-tree + greedy matching

    Original lines: 762-2090

    Attributes
    ----------
    search_radius : float
        Maximum search distance for matching (pixels).
    cost_weights : List[float]
        Weights for [distance, area, ...] in legacy matcher.
    enable_mitosis : bool
        Enable mitosis detection and lineage tracking.
    enable_gap_closing : bool
        Enable track re-linking across missing frames.
    max_gap_length : int
        Maximum number of frames to close gaps across.
    matcher : str
        Matching strategy: "overlap" or "legacy".
    global_window : int
        Sliding window size for global optimization (0 = local matching).
    max_jump_factor : float
        Maximum displacement multiplier (× avg_diameter).
    max_z_step : Optional[float]
        Maximum absolute z-index change per frame.
    z_scale : float
        Weight for z-distance (anisotropy correction). Must be finite and > 0.
    dist_weight_in_cost : float
        Weight for distance term in cost = (1-IoU) + w*(d/R).
    """

    # Matchers we can actually run. "legacy" is accepted but only partially
    # implemented (its frame linking is a documented no-op fallback).
    _VALID_MATCHERS = {"overlap", "legacy"}
    # Documented external aliases that map onto an implemented matcher.
    _MATCHER_ALIASES = {"hungarian": "overlap", "hybrid": "overlap"}

    def __init__(
        self,
        search_radius: float = 20.0,
        cost_weights: list[float] | None = None,
        enable_mitosis: bool = True,
        enable_gap_closing: bool = True,
        max_gap_length: int = 3,
        matcher: str = "overlap",
        global_window: int = 0,
        max_jump_factor: float | None = None,
        max_z_step: float | None = None,
        z_scale: float | None = None,
        dist_weight_in_cost: float | None = None,
        min_overlap_fraction: float = 0.05,
        size_weight: float = 0.0,
        motion_weight: float = 0.0,
        mitosis_cost_threshold: float = 0.7,
        mitosis_volume_percentile: float = 25.0,
        daughter_max_distance_factor: float = 2.0,
        daughter_volume_ratio_max: float = 3.0,
        min_track_length_for_mitosis: int = 3,
        enable_division_splitting: bool = True,
        link_max_volume_ratio: float = 4.0,
        division_parent_volume_max_um3: float = mitosis_detection.DIVISION_PARENT_VOLUME_MAX_UM3,
        dump_diagnostics: bool = False,
        predictions_by_obj: dict[tuple[int, int], tuple[str, float]] | None = None,
        appearance_weight: float = 0.0,
        link_model: str | None = None,
    ):
        """Initialize NucleusTracker.

        Original lines: 767-811

        Parameters
        ----------
        search_radius : float, optional
            Maximum search distance (pixels), by default 20.0.
        cost_weights : Optional[List[float]], optional
            [distance_weight, area_weight, ...] for legacy matcher.
        enable_mitosis : bool, optional
            Enable mitosis detection, by default True.
        enable_gap_closing : bool, optional
            Enable gap closing, by default True.
        max_gap_length : int, optional
            Maximum gap length to close, by default 3.
        matcher : str, optional
            Matching strategy, by default "overlap".
        global_window : int, optional
            Sliding window size for global optimization, by default 0 (local).
        max_jump_factor : Optional[float], optional
            Maximum displacement multiplier, by default 1.8.
        max_z_step : Optional[float], optional
            Maximum z-index change per frame, by default None (disabled).
        z_scale : Optional[float], optional
            Z-distance weight for anisotropy, by default 3.125. Must be finite
            and greater than 0; 0 would erase the z component of every distance.
        dist_weight_in_cost : Optional[float], optional
            Distance weight in cost function, by default 0.03.
        appearance_weight : float, optional
            Weight of the intensity appearance term (see
            ``cost_functions.appearance_cost_matrix``). It only acts on nuclei that carry
            intensity statistics, so it is a no-op when no intensity image was supplied.
        link_model : str, optional
            The learned scorer that may veto a division the gates admitted
            (``learned_scorer.load_tracking_scorer``): ``"default"``, a model path, or
            None/``"none"`` for none, which leaves tracking unchanged.
        """
        if cost_weights is None:
            cost_weights = [0.7, 0.2, 0.1]

        self.search_radius = float(search_radius)
        self.cost_weights = cost_weights
        self.enable_mitosis = enable_mitosis
        self.enable_gap_closing = enable_gap_closing
        self.max_gap_length = max_gap_length

        self.tracks: dict[int, list[Nucleus]] = {}
        self.next_track_id = 1
        self.timepoint_nuclei: dict[int, list[Nucleus]] = {}
        # Each windowed frame's mask as its foreground voxels (see sparse_labels): the window is
        # a delay line of 7 frames, 25 GB of dense uint16 masks on Fluo-N3DL-TRIF.
        # All but the frames in use held run-length encoded once they are large (sparse_labels.ResidentFrames).
        self.timepoint_masks: dict[int, SparseLabels | FrameTables] = ResidentFrames()
        # The division image evidence (see _division_image_check) correlates each frame pair's
        # images over the earlier frame's footprints. Both halves are taken as the frames arrive,
        # so no raw image is kept: the latest frame's image on its own foreground, and each
        # pair's correlations, kept while the earlier frame's mask is.
        # (timepoint, mask, the image's values on that mask's foreground)
        self._footprint_frame: tuple[int, SparseLabels, np.ndarray] | None = None
        self._pair_footprint_r: dict[tuple[int, int], dict[int, float]] = {}
        # Out-of-core frames (ooc_frames.FrameTables) carry no voxels: each frame pair's overlap table
        # (prev label, curr label, shared voxels) is taken when the later frame is scanned.
        self._pair_overlaps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Footprint correlation of every continuation link so far (the image evidence's baseline).
        self._link_footprint_r: list[float] = []
        # This frame pair's footprint correlations, for the learned scorer's features.
        self._footprint_r: dict[int, float] = {}
        self.link_models = learned_scorer.load_tracking_scorer(link_model)

        self.prev_frame_shift = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.avg_diameter: float | None = None
        self.proximity_factor = 0.6
        # T4: only the "overlap" matcher actually links frames. The documented
        # CSV values "hungarian"/"hybrid" were not aliased, so selecting them
        # silently produced an unlinked result. Alias them to "overlap" and
        # reject anything we cannot honor at construction (i.e. at startup).
        matcher_normalized = self._MATCHER_ALIASES.get(matcher, matcher)
        if matcher_normalized not in self._VALID_MATCHERS:
            raise ValueError(
                f"Unknown tracking matcher {matcher!r}. "
                f"Valid values: {sorted(self._VALID_MATCHERS | set(self._MATCHER_ALIASES))}."
            )
        if matcher_normalized != matcher:
            logger.info("track_method=%r is an older name for the %r matcher, which runs.", matcher, matcher_normalized)
        self.matcher = matcher_normalized

        # Global window (K>0 uses sliding-window optimization)
        self.global_window = int(global_window) if global_window is not None else 0
        self.window_timepoints: deque[int] = deque()

        # Plausibility / distance gating
        self.max_jump_factor = float(max_jump_factor if max_jump_factor is not None else 1.8)
        self.max_z_step = float(max_z_step) if (max_z_step is not None) else None
        # z_scale multiplies every z displacement (cost functions, plausibility
        # gates, mitosis detection, outlier splitting). 0 erases the z component
        # entirely, so an axial teleport measures as no movement at all and is
        # never gated or split; a negative or non-finite value poisons every
        # distance. orchestrator accepts an explicit `z_scale` param verbatim, so
        # these values arrive straight from processing_parameters.csv -- including
        # unparsed text, which must report the same actionable error rather than a
        # bare "could not convert string to float".
        try:
            self.z_scale = float(z_scale if z_scale is not None else 3.125)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid z_scale={z_scale!r}. Set z_scale to a finite value greater than 0 "
                f"(= voxel_z_um / voxel_xy_um, e.g. 3.125; use 1.0 for isotropic voxels) "
                f"in processing_parameters.csv."
            ) from exc
        if not math.isfinite(self.z_scale) or self.z_scale <= 0:
            raise ValueError(
                f"Invalid z_scale={z_scale!r}. Set z_scale to a finite value greater than 0 "
                f"(= voxel_z_um / voxel_xy_um, e.g. 3.125; use 1.0 for isotropic voxels) "
                f"in processing_parameters.csv."
            )
        self.dist_weight_in_cost = float(dist_weight_in_cost if dist_weight_in_cost is not None else 0.03)
        self.min_overlap_fraction = float(min_overlap_fraction)
        self.size_weight = float(size_weight)
        self.motion_weight = float(motion_weight)
        self.appearance_weight = float(appearance_weight)
        if not math.isfinite(self.appearance_weight) or self.appearance_weight < 0:
            raise ValueError(
                f"Invalid appearance_weight={appearance_weight!r}. Set track_appearance_weight to a "
                f"finite value >= 0 (0 disables the intensity term) in processing_parameters.csv."
            )

        # Mitosis detection parameters
        self.mitosis_cost_threshold = float(mitosis_cost_threshold)
        self.mitosis_volume_percentile = float(mitosis_volume_percentile)
        self.daughter_max_distance_factor = float(daughter_max_distance_factor)
        self.daughter_volume_ratio_max = float(daughter_volume_ratio_max)
        self.min_track_length_for_mitosis = int(min_track_length_for_mitosis)
        # The sliding-window path (global_window > 0, the registry default) never sets
        # avg_diameter, so detect_mitosis_by_volume, the only reader of the four settings
        # below, never runs there: its divisions come from swap_if_better,
        # detect_division_by_splitting and the corrective passes, and its gates are based
        # on the search radius. Setting avg_diameter on that path was measured on the
        # Figure 5 lattice series (T100-T299) and regressed it from 106/106 confirmed
        # divisions with 1 false call to 83/106 with 4: the volume detector reads a
        # mother's prophase condensation as a division a frame or more early and takes an
        # established neighbour as the second daughter. So the path stays as it is and
        # says when a setting the caller changed will not apply.
        if self.global_window > 0 and self.enable_mitosis:
            defaults = inspect.signature(NucleusTracker.__init__).parameters
            ignored = [
                f"track_{name}={getattr(self, name)}"
                for name in (
                    "mitosis_volume_percentile",
                    "daughter_max_distance_factor",
                    "daughter_volume_ratio_max",
                    "min_track_length_for_mitosis",
                )
                if getattr(self, name) != defaults[name].default
            ]
            if ignored:
                logger.warning(
                    f"{', '.join(ignored)} will not apply: volume-based mitosis detection runs only "
                    f"with track_global_window 0, and this run uses the sliding-window tracker "
                    f"(track_global_window {self.global_window})."
                )
        self.enable_division_splitting = bool(enable_division_splitting)
        self.link_max_volume_ratio = float(link_max_volume_ratio)
        # s(t)/s(t-1) of every continuation linked so far: the acquisition's signal noise,
        # which bounds what two daughters may carry (see DIVISION_SIGNAL_CEILING_PERCENTILE).
        self._continuation_signal_ratios: list[float] = []
        # Every earlier frame link's size loss, cached per track (the quiet-frame noise floor).
        self._earlier_losses = mitosis_detection.EarlierLosses()
        self.division_parent_volume_max_um3 = float(division_parent_volume_max_um3)
        # Opt-in orthogonal phenotype validation of divisions (WS1 Tier 1). When set,
        # the parent's pre-division phenotype modulates the daughter volume gates.
        # None → detect_mitosis_by_volume uses its exact default gates.
        self.predictions_by_obj = predictions_by_obj or None

        # Optional per-link diagnostics dump (plan §5.3). Built lazily on first
        # frame transition only when enabled; None (and inert) by default.
        self.dump_diagnostics = bool(dump_diagnostics)
        self._diagnostics_collector: DiagnosticsCollector | None = None

        # (timepoint, label_id) -> the track id build_tracked_mask put on that nucleus. A
        # frame's tracked mask is written when the frame is committed, but a later link can
        # still rename the track it belongs to (release_prior_claim folds a gap-closed track
        # into the new one, reaching back into committed frames; outlier and mitosis
        # post-processing renumber too). tracked_mask_corrections() diffs this against the
        # final tracks so the written masks can be brought back in line.
        self.tracked_mask_labels: dict[tuple[int, int], int] = {}

        logger.info(
            f"Initialized NucleusTracker with search_radius={self.search_radius}, "
            f"matcher={self.matcher}, max_jump_factor={self.max_jump_factor}, "
            f"max_z_step={self.max_z_step}, z_scale={self.z_scale}, "
            f"dist_weight={self.dist_weight_in_cost}"
        )

    def _get_diagnostics_collector(self) -> "DiagnosticsCollector | None":
        """Return the per-link diagnostics collector, building it on first use.

        Returns ``None`` (and stays inert) unless ``dump_diagnostics`` is on, so
        no diagnostics machinery exists in the default path. The collector is
        seeded with this run's cost-function weights so the dump's recovered IoU
        / cost terms match exactly what the tracker solved.
        """
        if not self.dump_diagnostics:
            return None
        if self._diagnostics_collector is None:
            from .diagnostics_dump import DiagnosticsCollector

            self._diagnostics_collector = DiagnosticsCollector(
                search_radius=self.search_radius,
                dist_weight=self.dist_weight_in_cost,
                size_weight=self.size_weight,
                motion_weight=self.motion_weight,
                z_scale=self.z_scale,
            )
        return self._diagnostics_collector

    def write_diagnostics_dump(self, output_dir: str | Path) -> Path | None:
        """Write the accumulated per-link diagnostics to ``output_dir`` as parquet.

        No-op (returns ``None``) when diagnostics dumping is disabled or nothing
        was collected. Called by the orchestrator after a position's frames are
        tracked; failures are swallowed so a diagnostics write never breaks a run.
        """
        collector = self._diagnostics_collector
        if not self.dump_diagnostics or collector is None:
            return None
        return collector.write(output_dir)

    def add_timepoint(
        self,
        timepoint: int,
        nuclei_list: list[Nucleus],
        mask_np: "np.ndarray | SparseLabels | FrameTables",
        intensity: np.ndarray | None = None,
        frame: dict[str, Any] | None = None,
    ) -> None:
        """Store nuclei and mask for a timepoint.

        Original lines: 980-996

        Parameters
        ----------
        timepoint : int
            Time index.
        nuclei_list : List[Nucleus]
            List of Nucleus objects extracted from this frame.
        mask_np : np.ndarray or SparseLabels
            Full labeled mask (uint16, or uint32 once an id exceeds 65,535) for this frame. Only its
            foreground is kept.
        intensity : np.ndarray, optional
            The raw image the mask was segmented from; enables the division image evidence.
        frame : dict, optional
            ``extract_nuclei_from_mask``'s ``frame_out`` for this same mask and image: the
            mask's foreground (``"sparse"``) and the image on it (``"values"``), which are
            then not computed again. With ``"values"`` and no ``intensity``, the frame's image
            is known only on foreground: ``"at_prev"`` must then hold it on the foreground of
            ``footprint_timepoint``'s frame, when there is one.
        """
        frame = frame or {}
        sparse: SparseLabels | FrameTables | None = mask_np if isinstance(mask_np, FrameTables) else frame.get("sparse")
        if sparse is None:
            sparse = as_sparse(mask_np)
        # Every step that visits a frame's nuclei in turn, or breaks a tie between two, follows
        # this list's order, so it must not be the label numbering: the same masks relabelled
        # (Fluo-N2DH-SIM+ 02 ERR_SEG) changed a division and cost 0.009 CLB.
        self.timepoint_nuclei[timepoint] = _in_position_order(nuclei_list, sparse)
        self.timepoint_masks[timepoint] = sparse
        if isinstance(sparse, FrameTables):
            # Scanned with the frame added before it (ooc_frames.scan_frame): its pair tables come with it.
            self._footprint_frame = None
            prev_t = frame.get("prev_timepoint")
            if prev_t is not None:
                if frame.get("overlaps") is not None:
                    self._pair_overlaps[(prev_t, timepoint)] = frame["overlaps"]
                if frame.get("footprint_r") is not None:
                    self._pair_footprint_r[(prev_t, timepoint)] = frame["footprint_r"]
        else:
            self._record_footprints(timepoint, sparse, intensity, frame.get("values"), frame.get("at_prev"))
        logger.debug(f"Added {len(nuclei_list)} nuclei from timepoint {timepoint}")

        # Drop old masks to save memory -- but never a frame the window still
        # holds. Retention used to be bounded by ``max_gap_length`` alone, which
        # was safe only while the sliding window never actually grew: it commits
        # the OLDEST frame in the window, so with ``max_gap_length`` (e.g. 2 from
        # `gap_frames`) smaller than ``global_window`` (e.g. 6) the mask for that
        # frame had already been evicted and every commit raised `KeyError` on
        # `timepoint_masks[t0]`. Observed as 197 of 200 timepoints failing while
        # the run still reported success, because the window-commit path catches
        # the error per frame and advances.
        #
        # ``max_gap_length`` does NOT belong in this span. Gap closing reads
        # ``timepoint_nuclei`` -- centroids and areas -- and never touches a mask
        # (see ``close_gaps_across_skip``), so bounding mask retention by it only
        # inflates memory. Masks are needed by ``_track_overlap`` alone, i.e. for
        # the frames the window can still commit. On this series each mask is
        # 1.38 GB at 6.2% occupancy, so a max_gap of 6 against a window of 5 held
        # 8 masks (11 GB) where 7 would do.
        #
        # On the sliding-window path only frames older than the window's oldest are done
        # with: each was written right after its commit, and nothing reads it again. A
        # numeric span of global_window + 1 kept one of those too (3.6 GB a frame on
        # Fluo-N3DL-TRIF).
        keep_span = max(2, self.global_window if self.global_window else 0) + 1
        if self.enable_gap_closing and self.global_window and self.window_timepoints:
            oldest = min(self.window_timepoints)
            for old_t in [t for t in self.timepoint_masks if t < oldest]:
                self.timepoint_masks.pop(old_t, None)
        elif self.enable_gap_closing:
            # Timepoints can be sparse (T0, T10, T20...), so a numeric span alone can reach
            # a frame the window has not committed yet; never evict one of those.
            for old_t in list(self.timepoint_masks.keys()):
                if timepoint - old_t > keep_span and old_t not in self.window_timepoints:
                    self.timepoint_masks.pop(old_t, None)
        else:
            # T16-latent: overlap matching for the next frame still needs the
            # immediately preceding frame's mask (``_track_overlap`` reads
            # ``timepoint_masks[prev_timepoint]``), and sliding-window mode
            # commits the OLDEST two frames in the window. Resetting to only the
            # current frame dropped the previous mask and KeyError'd multi-frame
            # tracking whenever gap closing was disabled. Retain just the most
            # recent frames overlap can reference (2 for local matching, the
            # window size otherwise) — bounded, so it does not reintroduce the
            # unbounded gap-window retention gap closing avoided.
            keep_count = max(2, self.global_window)
            if len(self.timepoint_masks) > keep_count:
                for old_t in sorted(self.timepoint_masks.keys())[:-keep_count]:
                    if old_t not in self.window_timepoints:
                        self.timepoint_masks.pop(old_t, None)
        for pair in [pair for pair in self._pair_footprint_r if pair[0] not in self.timepoint_masks]:
            self._pair_footprint_r.pop(pair)
        for pair in [pair for pair in self._pair_overlaps if pair[0] not in self.timepoint_masks]:
            self._pair_overlaps.pop(pair)

    def release_frames(self) -> None:
        """Drop every retained mask and image footprint once the caller has committed every frame."""
        self.timepoint_masks.clear()
        self._footprint_frame = None
        self._pair_footprint_r.clear()
        self._pair_overlaps.clear()

    @property
    def footprint_timepoint(self) -> int | None:
        """The frame whose image footprints the next frame's image is correlated with, if any."""
        return None if self._footprint_frame is None else self._footprint_frame[0]

    @property
    def footprint_idx(self) -> np.ndarray | None:
        """That frame's foreground (flat indices), where the next frame's image is wanted."""
        return None if self._footprint_frame is None else self._footprint_frame[1].idx

    def forget_footprints(self) -> None:
        """Drop the retained footprints: the next frame's image evidence then has no previous frame."""
        self._footprint_frame = None

    def _record_footprints(
        self,
        timepoint: int,
        mask: SparseLabels,
        intensity: np.ndarray | None,
        values: np.ndarray | None = None,
        at_prev: np.ndarray | None = None,
    ) -> None:
        """Correlate the previous frame's footprints with this frame's image, then keep this frame's half.

        The pair (previous frame added, this one) is the pair ``_track_overlap`` links. A frame
        without an image has no evidence with either neighbour. On a GPU, for volumes, the sums
        are taken there when that is exact (``footprint_correlations_on_device``); the CPU
        computes them otherwise. The two give the same correlations. ``values``: the image on
        ``mask``'s foreground, when the caller already has it.
        """
        prev, self._footprint_frame = self._footprint_frame, None
        if intensity is None and values is None:
            return
        flat = None if intensity is None else np.asarray(intensity).reshape(-1)
        if prev is not None:
            prev_t, prev_mask, prev_values = prev
            if at_prev is not None:
                curr_values = at_prev
            elif flat is not None:
                curr_values = flat[prev_mask.idx]
            else:
                raise ValueError(
                    f"T{timepoint}: the image is known on this frame's foreground only; the image on "
                    f"T{prev_t}'s foreground (frame['at_prev']) is needed for the division evidence"
                )
            r = None
            if USE_GPU and mask.size >= LARGE_FRAME_VOXELS:
                try:
                    from bfs2.utils.xp import to_device_pinned

                    r = mitosis_detection.footprint_correlations_on_device(
                        prev_mask.labels,
                        np.asarray(prev_values),
                        np.asarray(curr_values),
                        cp,
                        upload=to_device_pinned,
                        block=sparse_labels.FOREGROUND_BLOCK_VOXELS,
                    )
                except Exception as exc:  # pragma: no cover - needs a GPU under memory pressure
                    logger.debug(f"T{timepoint}: footprint correlation on the GPU failed, using the CPU: {exc}")
            if r is None:
                r = mitosis_detection.footprint_correlations_from_values(prev_mask, prev_values, curr_values)
            self._pair_footprint_r[(prev_t, timepoint)] = r
        self._footprint_frame = (timepoint, mask, values if values is not None else flat[mask.idx])

    def _swap_by_appearance_history(self, cost_mat, prev_nuclei, curr_nuclei, plausibility_fn) -> None:
        """Re-decide near-tie pairings from the tracks' appearance history; off with the appearance term."""
        if self.appearance_weight > 0 and cost_mat is not None:
            cost_functions.swap_by_appearance_history(cost_mat, prev_nuclei, curr_nuclei, plausibility_fn, self.tracks)

    def _division_refuter(self, prev_timepoint: int, curr_timepoint: int, prev_nuclei: list[Nucleus], matched_prev):
        """``(parent, d1, d2) -> bool`` vetoing a division that a daughter entering the field or the image refutes.

        A daughter cut by the image border that covers none of the mother's previous footprint
        is a cell entering the field (``mitosis_detection.daughter_enters_field``); the image
        check is ``_division_image_check``.
        """
        image = self._division_image_check(prev_timepoint, curr_timepoint, prev_nuclei, matched_prev)
        prev_mask, curr_mask = self.timepoint_masks.get(prev_timepoint), self.timepoint_masks.get(curr_timepoint)
        if isinstance(curr_mask, FrameTables):
            return self._division_refuter_tables(prev_timepoint, curr_timepoint, curr_mask, image)

        lateral = None if curr_mask is None else mitosis_detection.LateralBorderVoxels(curr_mask)

        def refuted(parent: Nucleus, d1: Nucleus, d2: Nucleus) -> bool:
            if prev_mask is not None and curr_mask is not None:
                for d in (d1, d2):
                    if mitosis_detection.daughter_enters_field(parent, d, prev_mask, curr_mask, lateral):
                        logger.debug(
                            "T%s: division of track %s refused: daughter %s is cut by the image border and "
                            "covers none of the mother's footprint (a cell entering the field)",
                            d.timepoint,
                            parent.track_id,
                            d.label_id,
                        )
                        return True
            return image is not None and image(parent, d1, d2)

        return refuted

    def _division_refuter_tables(self, prev_timepoint: int, curr_timepoint: int, curr: FrameTables, image):
        """``_division_refuter`` for out-of-core frames: ``daughter_enters_field`` read off the frame's tables.

        A border-cut daughter's voxels are all of her label (``areas``), her mother's footprint under them
        is the pair's overlap of the two labels, and her being on the x/y border is ``curr.lateral``.
        """
        table = self._pair_overlaps.get((prev_timepoint, curr_timepoint))
        shared: dict[tuple[int, int], int] = {}
        if table is not None:
            shared = dict(zip(zip(table[0].tolist(), table[1].tolist(), strict=True), table[2].tolist(), strict=True))

        def refuted(parent: Nucleus, d1: Nucleus, d2: Nucleus) -> bool:
            if table is not None:
                for d in (d1, d2):
                    if not getattr(d, "touches_border", False) or not curr.has_lateral(d.label_id):
                        continue
                    size = int(curr.areas_[d.label_id])
                    inside = shared.get((int(parent.label_id), int(d.label_id)), 0)
                    if inside < mitosis_detection.DAUGHTER_ENTERING_OVERLAP_MAX * size:
                        logger.debug(
                            "T%s: division of track %s refused: daughter %s is cut by the image border and "
                            "covers none of the mother's footprint (a cell entering the field)",
                            d.timepoint,
                            parent.track_id,
                            d.label_id,
                        )
                        return True
            return image is not None and image(parent, d1, d2)

        return refuted

    def _division_image_check(self, prev_timepoint: int, curr_timepoint: int, prev_nuclei: list[Nucleus], matched_prev):
        """``(parent, d1, d2) -> bool`` vetoing a division the image says did not happen, or None without images.

        Records this frame pair's continuation links (``matched_prev``) in the series' baseline
        first; see ``mitosis_detection.image_refutes_division``.
        """
        r_by_label = self._pair_footprint_r.get((prev_timepoint, curr_timepoint))
        self._footprint_r = {}
        if r_by_label is None:
            return None
        self._footprint_r = r_by_label
        self._link_footprint_r.extend(
            r_by_label[prev_nuclei[i].label_id] for i in matched_prev if prev_nuclei[i].label_id in r_by_label
        )
        links = list(self._link_footprint_r)
        tracks = self.tracks
        threshold = (
            float(np.percentile(links, mitosis_detection.DIVISION_IMAGE_LINK_PERCENTILE))
            if len(links) >= mitosis_detection.DIVISION_IMAGE_MIN_LINKS
            else None
        )

        def refuted(parent: Nucleus, d1: Nucleus, d2: Nucleus) -> bool:
            return mitosis_detection.image_refutes_division(
                parent, (d1, d2), tracks, r_by_label, links, link_threshold=threshold
            )

        return refuted

    def _learned_refuters(
        self,
        refuted,
        prev_nuclei: list[Nucleus],
        curr_nuclei: list[Nucleus],
        cost_matrix: np.ndarray | None,
        row_to_curr: dict[int, int],
    ):
        """``(for swap_if_better, for the split detector)``: ``refuted`` plus the learned scorer's veto,
        then the swap vetoer's ``probability`` (``DivisionVetoer.probability``; None without a division model).

        Without a model (and no training recorder) both refuters are ``refuted`` itself.
        """

        def context() -> learned_scorer.DivisionContext:
            return learned_scorer.DivisionContext(
                prev_nuclei,
                curr_nuclei,
                cost_matrix,
                row_to_curr,
                self.tracks,
                self.z_scale,
                self._footprint_r,
                self._link_footprint_r,
            )

        def either(veto):
            if veto is None:
                return refuted
            if refuted is None:
                return veto
            return lambda p, a, b: refuted(p, a, b) or veto(p, a, b)

        swap = learned_scorer.division_vetoer(self.link_models, context, source_split=False)
        split = learned_scorer.division_vetoer(self.link_models, context, source_split=True)

        def probability(veto):
            return veto.probability if veto is not None and veto.model is not None else None

        return either(swap), either(split), probability(swap)

    def track_timepoint(self, timepoint: int) -> list[int]:
        """Track nuclei for a new timepoint.

        Returns a list of timepoints whose assignments are finalized in this call.
        In global-window mode, this is usually [previous_timepoint].
        In local mode, it is [timepoint].

        Original lines: 997-1336

        Parameters
        ----------
        timepoint : int
            Time index to track.

        Returns
        -------
        List[int]
            List of committed (finalized) timepoints.
        """
        if timepoint not in self.timepoint_nuclei:
            logger.warning(f"No nuclei found for timepoint {timepoint}")
            return []

        current_nuclei = self.timepoint_nuclei[timepoint]

        # --- Global window mode ------------------------------------------------
        if self.global_window and self.global_window > 0:
            return self._track_global_window(timepoint, current_nuclei)

        # --- First Timepoint: Direct Relabeling ---
        previous_timepoints = [t for t in self.timepoint_nuclei.keys() if t < timepoint]
        if not previous_timepoints:
            return self._track_first_timepoint(timepoint, current_nuclei)

        # --- Subsequent Timepoints: Matching ---
        prev_timepoint = max(previous_timepoints)
        prev_nuclei = self.timepoint_nuclei[prev_timepoint]

        if not prev_nuclei or not current_nuclei:
            # Handle empty frames
            for n in current_nuclei:
                n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [n]
                self.next_track_id += 1
            return [timepoint]

        if self.matcher == "overlap":
            self._track_overlap(prev_timepoint, timepoint, prev_nuclei, current_nuclei)
            # T1: gap closing previously only ran in the sliding-window path
            # (global_window > 0). With the default global_window=0 (local
            # matching) enable_gap_closing was a silent no-op. Run gap closing
            # here so tracks that ended on an earlier frame can be re-linked to
            # a nucleus that reappears at this timepoint after a short gap.
            if self.enable_gap_closing and self.max_gap_length >= 2:
                # skip == t - t_prev; a skip of 2 bridges one missing frame.
                for skip in range(2, self.max_gap_length + 1):
                    t_prev_gap = timepoint - skip
                    if t_prev_gap >= 0 and t_prev_gap in self.timepoint_nuclei:
                        self._gap_close_across_skip(t_prev_gap, timepoint)
            return [timepoint]
        else:
            # Legacy matcher (not fully implemented in this refactor)
            logger.warning("Legacy matcher not fully supported in refactored version")
            return [timepoint]

    def _track_first_timepoint(self, timepoint: int, current_nuclei: list[Nucleus]) -> list[int]:
        """Initialize tracks for the first timepoint.

        Original lines: 1031-1047

        Parameters
        ----------
        timepoint : int
            First time index.
        current_nuclei : List[Nucleus]
            Nuclei from first frame.

        Returns
        -------
        List[int]
            Empty list (no committed timepoints yet).
        """
        for n in current_nuclei:
            n.track_id = self.next_track_id
            self.tracks[self.next_track_id] = [n]
            self.next_track_id += 1

        # Estimate average diameter from first frame: the diameter of the sphere (or, for
        # a single-plane mask, the disk) with each nucleus's voxel count. Not from markers:
        # a stamp's diameter is not the cell's, and as the base of the jump limit it cut
        # every link longer than max_jump_factor stamps; without it the gates fall back to
        # the search radius, as they do on the sliding-window path.
        if current_nuclei and not plausibility_gates.detections_are_markers([n.area for n in current_nuclei]):
            self.avg_diameter = float(
                np.median([2.0 * plausibility_gates.equivalent_radius(n.area, n.planar) for n in current_nuclei])
            )

        logger.info(
            f"Assigned {len(current_nuclei)} new tracks for first timepoint "
            f"{timepoint} (avg_diameter={self.avg_diameter or float('nan'):.1f})"
        )

        # Warn if search_radius seems inappropriate for the nucleus size
        if self.avg_diameter is not None:
            recommended_min = self.avg_diameter * 0.5
            recommended_max = self.avg_diameter * 2.5
            if self.search_radius < recommended_min:
                logger.warning(
                    f"search_radius ({self.search_radius:.1f}px) is very small compared to "
                    f"avg_diameter ({self.avg_diameter:.1f}px). Recommended: {recommended_min:.0f}-{recommended_max:.0f}px. "
                    f"This may cause excessive track fragmentation."
                )
            elif self.search_radius > recommended_max:
                logger.warning(
                    f"search_radius ({self.search_radius:.1f}px) is very large compared to "
                    f"avg_diameter ({self.avg_diameter:.1f}px). Recommended: {recommended_min:.0f}-{recommended_max:.0f}px. "
                    f"This may cause incorrect cross-linking between distant nuclei."
                )

        # Return this timepoint as committed so it gets saved immediately
        # First timepoint is just 1:1 mapping of labels to track IDs
        return [timepoint]

    def _track_global_window(self, timepoint: int, current_nuclei: list[Nucleus]) -> list[int]:
        """Track using sliding window optimization.

        Original lines: 1010-1029

        Parameters
        ----------
        timepoint : int
            Current time index.
        current_nuclei : List[Nucleus]
            Nuclei from current frame.

        Returns
        -------
        List[int]
            List of committed timepoints.
        """
        self.window_timepoints.append(timepoint)

        # First frame in window. avg_diameter is deliberately left unset on this path
        # (see the measured regression noted in __init__).
        if len(self.window_timepoints) == 1:
            for n in current_nuclei:
                if n.track_id is None:
                    n.track_id = self.next_track_id
                    self.tracks[self.next_track_id] = [n]
                    self.next_track_id += 1
            return []

        # Commit ONLY once the window is full, so the window actually holds
        # ``global_window`` frames.
        #
        # This used to call ``_optimize_window_and_commit_first()`` unconditionally
        # first, which committed and popped the oldest frame on EVERY timepoint. The
        # window therefore oscillated 1 -> 2 -> 1 and the loop below never ran: the
        # sliding window was effectively size 2 no matter what ``global_window`` was
        # set to, and gap closing -- gated on ``len(window_timepoints) >= 3`` inside
        # ``_optimize_window_and_commit_first`` -- could never fire. Measured on a
        # real series: max window length ever reached was 2 with global_window=5, and
        # ``close_gaps_across_skip`` was called 0 times across 30 timepoints while
        # ``enable_gap_closing`` was True.
        #
        # The trailing frames left in the window at the end of a series are flushed
        # by the caller (see the global-window flush in tracking/orchestrator.py).
        committed: list[int] = []
        while len(self.window_timepoints) > max(2, self.global_window):
            committed += self._optimize_window_and_commit_first()

        return committed

    def _optimize_window_and_commit_first(self) -> list[int]:
        """Solve small ILP across current window and commit oldest frame.

        Original lines: 1341-1461

        Returns
        -------
        List[int]
            List of committed timepoints.
        """
        if len(self.window_timepoints) < 2:
            return []

        t_list = list(self.window_timepoints)
        t0 = t_list[0]
        t1 = t_list[1]

        # OR-Tools CP-SAT optimization is not implemented; the oldest frame pair
        # is always linked with local overlap matching.

        # A single frame's linking failure must never wedge the sliding window.
        # ``window_timepoints`` is only advanced by the ``popleft`` below, so if
        # ``_track_overlap`` raises (e.g. the cached mask for ``t0`` was pruned
        # after an earlier frame already failed and left the window unadvanced),
        # the frame would otherwise stay at the head forever and every subsequent
        # timepoint would re-fail with the same error — classically ``KeyError``
        # on ``timepoint_masks[t0]``. Commit ``t0`` regardless so the window
        # always moves forward; the next frame links normally.
        try:
            prev = self.timepoint_nuclei[t0]
            curr = self.timepoint_nuclei[t1]
            self._track_overlap(t0, t1, prev, curr)

            # Gap closing from t0 across every skip the window can see, up to
            # ``max_gap_length``. It used to try only ``t0 -> t2`` (a single missing
            # frame), so ``track_max_gap`` above 2 was meaningless on this path and a
            # nucleus that vanished for 3+ frames could never be re-linked however
            # high the setting was raised. The window bounds how far we can look.
            if len(self.window_timepoints) >= 3 and self.enable_gap_closing and self.max_gap_length >= 2:
                for t_next in _gap_skip_targets(t_list, self.max_gap_length):
                    self._gap_close_across_skip(t0, t_next)
        except Exception as exc:
            logger.warning(
                f"Tracking failed for window frame t={t0} "
                f"(committing without re-linking to keep the window advancing): "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            # Guarantee the committed frame is fully represented in the output.
            # A caught linking failure (or a previous nucleus that never matched
            # forward) can leave some of ``t0``'s nuclei with ``track_id is None``,
            # and ``build_tracked_mask`` maps those to background — so they would
            # silently vanish from the tracked mask. Degrade them to fresh
            # singleton tracks instead. This is a no-op in the normal path, where
            # ``t0``'s nuclei were already assigned when ``t0`` was the current
            # frame of the prior commit.
            for n in self.timepoint_nuclei.get(t0, []):
                if n.track_id is None:
                    n.track_id = self.next_track_id
                    self.tracks[self.next_track_id] = [n]
                    self.next_track_id += 1
            self.window_timepoints.popleft()

        return [t0]

    def _reappearance(self, prev_timepoint: int, curr_timepoint: int) -> dict[str, Any]:
        """``next_nuclei``/``reappears`` for detect_division_by_splitting, or {} when gap closing cannot relink.

        ``reappears(prev, next)`` is the test gap closing applies to a track that ended at
        ``prev_timepoint`` (see gap_closing.close_gaps_across_skip): within its proximity gate,
        area ratio and multi-frame plausibility. The frame after ``curr_timepoint`` is only
        loaded on the sliding-window path, which is where gap closing runs from the ended frame.
        """
        later = [t for t in self.timepoint_nuclei if t > curr_timepoint]
        if not later or not self.enable_gap_closing or not self.global_window:
            return {}
        t_next = min(later)
        frames = t_next - prev_timepoint
        if frames > self.max_gap_length or frames >= self.global_window:
            return {}
        gate = 0.6 * (self.avg_diameter if self.avg_diameter is not None else self.search_radius)

        def reappears(prev_n: Nucleus, next_n: Nucleus) -> bool:
            d = np.asarray(next_n.centroid, dtype=float) - np.asarray(prev_n.centroid, dtype=float)
            d[0] *= self.z_scale
            ratio = max(prev_n.area, next_n.area) / max(min(prev_n.area, next_n.area), 1.0)
            return (
                float(np.sqrt(np.dot(d, d))) <= gate
                and ratio <= gap_closing.GAP_MAX_VOLUME_RATIO
                and plausibility_gates.check_plausible_link_gap(
                    prev_n,
                    next_n,
                    self.avg_diameter,
                    self.search_radius,
                    self.max_jump_factor,
                    self.max_z_step,
                    self.z_scale,
                    frames,
                )
            )

        return {"next_nuclei": self.timepoint_nuclei[t_next], "reappears": reappears}

    def _gap_close_across_skip(self, t_prev: int, t_next: int) -> None:
        """Close gaps across a single missing frame.

        Original lines: 1463-1534 (wrapped from gap_closing module)

        Parameters
        ----------
        t_prev : int
            Previous timepoint.
        t_next : int
            Next timepoint (after gap).
        """

        def plausibility_fn(prev_n, next_n, frames):
            return plausibility_gates.check_plausible_link_gap(
                prev_n,
                next_n,
                self.avg_diameter,
                self.search_radius,
                self.max_jump_factor,
                self.max_z_step,
                self.z_scale,
                frames,
            )

        gap_closing.close_gaps_across_skip(
            t_prev,
            t_next,
            self.timepoint_nuclei,
            self.tracks,
            plausibility_fn,
            self.avg_diameter,
            self.search_radius,
            z_scale=self.z_scale,
        )

    def _start_tracks_for_unmatched(self, curr_nuclei: list[Nucleus], unmatched: set[int]) -> None:
        """Give each unmatched nucleus a new track -- unless gap closing already claimed it.

        On the sliding-window path gap closing runs when frame t0 is committed and can
        link a nucleus that reappears at t0+2 to the track that ended at t0. The later
        commit of t0+1 then matches t0+1 -> t0+2, finds no predecessor for that nucleus
        (it was missing at t0+1 -- that is what made it a gap), and used to give it a
        brand-new track unconditionally. The nucleus then sat in BOTH track lists: the
        gap-closed track kept a stale 2-detection link that the short-track filter
        deleted, and the break came back. Traced on the annotated lattice series
        (T210 -> T212, 1.2 um, 894 um3): linked by gap closing, split by this step,
        removed by the filter -- and the same double membership explains one object
        appearing under two track ids in tracking_data.json.

        A nucleus counts as claimed only if it is actually a member of the track its
        id names. A stale id (named track does not contain it) still gets a new track,
        so the nucleus is never left in no track at all.
        """
        for idx in sorted(unmatched):
            nucleus = curr_nuclei[idx]
            owner = self.tracks.get(nucleus.track_id) if nucleus.track_id is not None else None
            if owner is not None and any(member is nucleus for member in owner):
                continue
            nucleus.track_id = self.next_track_id
            self.tracks[self.next_track_id] = [nucleus]
            self.next_track_id += 1

    def _local_flow(self, prev_nuclei: list[Nucleus], curr_nuclei: list[Nucleus]) -> np.ndarray:
        """Displacement, in voxels, of the local flow at each previous nucleus.

        Nuclei in a moving tissue or a drifting field travel together, often by as much as the
        distance between them: on CTC Fluo-N3DL-DRO 01 (frames 44-48) a cluster of markers moved
        6-10 um a frame with neighbours 8-13 um apart, and on BF-C2DL-HSC 01 the whole field
        jumps ~12 px between the last two frames (1762 -> 1763) with cells ~19 px apart. Each
        nucleus then lands nearer a neighbour's old place than its own and the assignment swaps
        them. The flow at a nucleus is the median move of the links whose nucleus started within
        ``LOCAL_FLOW_RADII`` search radii of it, not counting its own, read off an assignment on
        distance alone -- and only when at least ``LOCAL_FLOW_MIN_NEIGHBOURS`` such links exist
        and, for segmented nuclei, the flow is at least ``LOCAL_FLOW_MIN_RADII`` of the nucleus's
        radius; any other nucleus keeps a zero offset. That assignment is then repeated from the
        flow-carried positions until its links stop changing: the first, flow-free one gets
        exactly the fast clusters wrong, and the flow read off it undershoots them.
        """
        scale = np.array([self.z_scale, 1.0, 1.0])
        prev = np.array([n.centroid for n in prev_nuclei], dtype=float) * scale
        curr = np.array([n.centroid for n in curr_nuclei], dtype=float) * scale
        radius = max(self.search_radius, 1e-6)

        curr_tree = cKDTree(curr)

        def links(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Only pairs closer than the search radius can link (cost dist / radius + weight,
            # else 2.0), so they are the only pairs built: a dense n_prev x n_curr matrix and
            # its augmented assignment cost minutes a frame at 7,000 nuclei. The tree's own
            # distance only nominates candidates (a hair beyond the radius); the cost is the
            # same numpy norm of the same difference the dense matrix held.
            moved = prev + offsets
            pairs = cKDTree(moved).sparse_distance_matrix(curr_tree, radius * (1 + 1e-9) + 1e-9, output_type="ndarray")
            i, j = pairs["i"].astype(np.intp), pairs["j"].astype(np.intp)
            dist = np.linalg.norm(moved[i] - curr[j], axis=1)
            near = dist < radius
            i, j = i[near], j[near]
            return cost_functions.assign_pairs_with_no_link_option(
                len(prev), len(curr), i, j, dist[near] / radius + self.dist_weight_in_cost, 1.0, points=(moved, curr)
            )

        # A flow shorter than LOCAL_FLOW_MIN_RADII of the nucleus's own radius is not applied.
        # Markers all have the stamp's size, which says nothing about how far apart they are.
        floor = np.zeros(len(prev_nuclei))
        if not plausibility_gates.detections_are_markers([n.area for n in prev_nuclei + curr_nuclei]):
            floor = LOCAL_FLOW_MIN_RADII * np.array(
                [
                    plausibility_gates.equivalent_radius(float(n.area), n.planar, max(self.z_scale, 1e-12))
                    for n in prev_nuclei
                ]
            )
        offsets = np.zeros_like(prev)
        rows, cols = links(offsets)
        # A nucleus's flow depends only on the links that start within LOCAL_FLOW_RADII search
        # radii of it, so after the first pass only nuclei near a link that changed are measured
        # again; every other one keeps the flow the full measurement would give it again.
        changed: np.ndarray | None = None
        prev_tree = cKDTree(prev)
        for _ in range(LOCAL_FLOW_MAX_PASSES):
            if len(rows) < LOCAL_FLOW_MIN_NEIGHBOURS:
                break  # no nucleus can have enough neighbouring links
            moves = curr[cols] - prev[rows]
            starts = cKDTree(prev[rows])
            if changed is None:
                owners = np.arange(len(prev))
            else:
                # (a hair wider: measuring a nucleus whose links did not change gives it the same flow)
                near_changed = prev_tree.query_ball_point(prev[changed], LOCAL_FLOW_RADII * radius * (1 + 1e-9) + 1e-9)
                owners = np.unique(np.concatenate([np.asarray(n, dtype=np.intp) for n in near_changed]))
            flows, measured = _neighbour_median_moves(prev, owners, starts, rows, moves, LOCAL_FLOW_RADII * radius)
            offsets[owners] = 0.0
            for k in np.flatnonzero(measured):  # the same norm, nucleus by nucleus, as each was measured before
                if np.linalg.norm(flows[k]) >= floor[owners[k]]:
                    offsets[owners[k]] = flows[k]
            new_rows, new_cols = links(offsets)
            if np.array_equal(new_rows, rows) and np.array_equal(new_cols, cols):
                break
            changed = _changed_link_rows(len(prev), rows, cols, new_rows, new_cols)
            rows, cols = new_rows, new_cols
        return offsets / scale

    def _track_overlap(
        self, prev_timepoint: int, curr_timepoint: int, prev_nuclei: list[Nucleus], curr_nuclei: list[Nucleus]
    ) -> None:
        """Overlap-first Hungarian matching.

        Original lines: 1761-2090

        Parameters
        ----------
        prev_timepoint : int
            Previous time index.
        curr_timepoint : int
            Current time index.
        prev_nuclei : List[Nucleus]
            Nuclei from previous frame.
        curr_nuclei : List[Nucleus]
            Nuclei from current frame.
        """
        prev_mask = self.timepoint_masks[prev_timepoint]
        curr_mask = self.timepoint_masks[curr_timepoint]
        # Out-of-core frames: the pair's overlap table, taken when the later frame was scanned.
        pair_table = None
        if isinstance(prev_mask, FrameTables) or isinstance(curr_mask, FrameTables):
            pair_table = self._pair_overlaps.get((prev_timepoint, curr_timepoint))
            if pair_table is None:
                raise ValueError(
                    f"T{prev_timepoint}->T{curr_timepoint}: out-of-core frames carry no voxels, and this pair "
                    f"was not scanned together"
                )

        n_prev = len(prev_nuclei)
        n_curr = len(curr_nuclei)
        DUMMY_COST = 2.0

        # The size each previous nucleus's track had over its last few frames: the growth
        # gate measures from it, so a nucleus that fragmented for a frame can return to
        # its own size (see check_plausible_link).
        recent_peak: dict[int, float] = {}
        for n in prev_nuclei:
            track = self.tracks.get(n.track_id, ()) if n.track_id is not None else ()
            recent_peak[id(n)] = max(
                (
                    float(m.area)
                    for m in track
                    if n.timepoint - plausibility_gates.GROWTH_REFERENCE_FRAMES < m.timepoint <= n.timepoint
                ),
                default=float(n.area),
            )

        # Plausibility check function
        def plausibility_fn(prev_n, curr_n):
            return plausibility_gates.check_plausible_link(
                prev_n,
                curr_n,
                self.avg_diameter,
                self.search_radius,
                self.max_jump_factor,
                self.max_z_step,
                self.z_scale,
                max_volume_ratio=self.link_max_volume_ratio,
                reference_area=recent_peak.get(id(prev_n)),
            )

        # Compute predicted positions from velocity (linear extrapolation)
        predicted_positions: dict[int, tuple] | None = None
        if self.motion_weight > 0:
            predicted_positions = {}
            for n in prev_nuclei:
                if n.track_id is not None and n.track_id in self.tracks:
                    track = self.tracks[n.track_id]
                    if len(track) >= 2:
                        prev_pos = np.array(track[-2].centroid)
                        curr_pos = np.array(track[-1].centroid)
                        velocity = curr_pos - prev_pos
                        predicted_positions[n.label_id] = tuple(curr_pos + velocity)

        appearance = cost_functions.appearance_cost_pairs(prev_nuclei, curr_nuclei, self.appearance_weight)

        # Link distances are measured from where the local flow carried each nucleus (see
        # _local_flow).
        prev_offsets = self._local_flow(prev_nuclei, curr_nuclei) if n_prev and n_curr else None

        # (prev label, curr label) -> shared voxels, for the voxel-support re-decision.
        overlaps: dict[tuple[int, int], int] = {}

        # Try GPU fast path for large problems
        if USE_GPU and hasattr(iou_matching, "GPU_HUNGARIAN_AVAILABLE") and iou_matching.GPU_HUNGARIAN_AVAILABLE:
            if (n_prev * n_curr) >= 4096:
                next_id_container = [self.next_track_id]
                try:
                    gpu_result = iou_matching.gpu_overlap_hungarian(
                        prev_mask,
                        curr_mask,
                        prev_nuclei,
                        curr_nuclei,
                        self.search_radius,
                        self.dist_weight_in_cost,
                        plausibility_fn,
                        self.tracks,
                        {},
                        next_id_container,
                        DUMMY_COST,
                        min_overlap_fraction=self.min_overlap_fraction,
                        size_weight=self.size_weight,
                        motion_weight=self.motion_weight,
                        predicted_positions=predicted_positions,
                        z_scale=self.z_scale,
                        appearance_costs=appearance,
                        prev_offsets=prev_offsets,
                        observe_costs=learned_scorer.link_candidate_observer(
                            prev_nuclei, curr_nuclei, self.tracks, self.z_scale
                        ),
                        overlaps_out=overlaps,
                        pair_table=pair_table,
                    )
                except Exception as e:
                    # Linked nothing yet (the matcher only assigns after every cost is built), so the
                    # CPU path below can link the pair from scratch. The matcher used to swallow its
                    # own failure and return no links, and every nucleus then started a new track.
                    logger.warning(
                        f"GPU overlap matching failed for T{prev_timepoint}->T{curr_timepoint} "
                        f"({type(e).__name__}: {e}); linking this frame pair on the CPU instead"
                    )
                    gpu_result = None
                if gpu_result is not None:
                    matched_prev, matched_curr, cost_mat_np, row_to_curr = gpu_result
                    self.next_track_id = next_id_container[0]
                    division_refuted, split_refuted, swap_probability = self._learned_refuters(
                        self._division_refuter(prev_timepoint, curr_timepoint, prev_nuclei, matched_prev),
                        prev_nuclei,
                        curr_nuclei,
                        cost_mat_np,
                        row_to_curr,
                    )

                    # Swap-if-better + mitosis detection (same as CPU path)
                    if cost_mat_np is not None:
                        cost_functions.swap_if_better(
                            cost_mat_np,
                            prev_nuclei,
                            curr_nuclei,
                            matched_prev,
                            matched_curr,
                            row_to_curr,
                            plausibility_fn,
                            self.tracks,
                            {},
                            next_id_container,
                            mitosis_cost_threshold=self.mitosis_cost_threshold,
                            max_daughter_parent_ratio=0.80,
                            min_daughter_volume_um3=0.0,
                            predictions_by_obj=self.predictions_by_obj,
                            division_refuted=division_refuted,
                            division_probability=swap_probability,
                        )
                        self.next_track_id = next_id_container[0]

                    # Distance rescue for unmatched nuclei
                    if self.avg_diameter is not None:
                        proximity_gate = 0.6 * self.avg_diameter
                    else:
                        proximity_gate = 0.6 * self.search_radius

                    min_volume_threshold = plausibility_gates.estimate_volume_threshold(prev_nuclei + curr_nuclei)

                    cost_functions.distance_rescue(
                        prev_nuclei,
                        curr_nuclei,
                        matched_prev,
                        matched_curr,
                        proximity_gate,
                        min_volume_threshold,
                        plausibility_fn,
                        self.tracks,
                        {},
                        next_id_container,
                        max_volume_ratio=5.0,
                        z_scale=self.z_scale,
                    )
                    self.next_track_id = next_id_container[0]

                    # Assign new tracks for unmatched
                    self._start_tracks_for_unmatched(curr_nuclei, set(range(n_curr)) - matched_curr)

                    # Volume-based mitosis detection
                    if self.enable_mitosis and self.avg_diameter is not None:
                        next_id_container = [self.next_track_id]
                        mitosis_detection.detect_mitosis_by_volume(
                            prev_nuclei,
                            curr_nuclei,
                            self.tracks,
                            {},
                            next_id_container,
                            self.avg_diameter,
                            z_scale=self.z_scale,
                            volume_percentile=self.mitosis_volume_percentile,
                            daughter_max_distance_factor=self.daughter_max_distance_factor,
                            daughter_volume_ratio_max=self.daughter_volume_ratio_max,
                            min_track_length=self.min_track_length_for_mitosis,
                            predictions_by_obj=self.predictions_by_obj,
                        )
                        self.next_track_id = next_id_container[0]

                    # A division the matcher already split into "continuation +
                    # new track" is invisible to the condensation-based detector
                    # above, which rejected all 42 hand-confirmed divisions on
                    # the annotated lattice series. This pass rewires those.
                    if self.enable_mitosis and self.enable_division_splitting:
                        next_id_container = [self.next_track_id]
                        mitosis_detection.detect_division_by_splitting(
                            prev_nuclei,
                            curr_nuclei,
                            self.tracks,
                            {},
                            next_id_container,
                            search_radius=self.search_radius,
                            z_scale=self.z_scale,
                            parent_volume_max_um3=self.division_parent_volume_max_um3,
                            link_cost=cost_functions.link_cost_lookup(
                                cost_mat_np, prev_nuclei, curr_nuclei, plausibility_fn
                            ),
                            division_refuted=split_refuted,
                            signal_ratios=self._continuation_signal_ratios,
                            earlier_losses=self._earlier_losses,
                            **self._reappearance(prev_timepoint, curr_timepoint),
                            **_division_gates(prev_nuclei),
                        )
                        self.next_track_id = next_id_container[0]

                    self._swap_by_appearance_history(cost_mat_np, prev_nuclei, curr_nuclei, plausibility_fn)
                    cost_functions.swap_by_voxel_support(
                        cost_mat_np, prev_nuclei, curr_nuclei, plausibility_fn, self.tracks, overlaps
                    )
                    cost_functions.swap_by_relative_motion(
                        cost_mat_np, prev_nuclei, curr_nuclei, plausibility_fn, self.tracks, prev_offsets, self.z_scale
                    )
                    self._record_diagnostics(curr_timepoint, prev_nuclei, curr_nuclei, cost_mat_np)

                    logger.info(
                        f"Timepoint {curr_timepoint}: {len(matched_curr)} matched, "
                        f"{n_curr - len(matched_curr)} new tracks (GPU path)"
                    )
                    return

        # CPU path: build cost matrix and solve
        if pair_table is not None:
            # The same areas and the same (prev, curr)-sorted triplet, read off the frames' tables.
            areas_prev, areas_curr = prev_mask.areas(), curr_mask.areas()
            sparse_intersections = pair_table if pair_table[0].size else None
        else:
            areas_prev = iou_matching.compute_areas_gpu(prev_mask)
            areas_curr = iou_matching.compute_areas_gpu(curr_mask)

            # Compute intersections
            # T17: use the sparse intersection triplet so we never allocate the dense
            # (max_prev+1)*(max_curr+1) array sized by the label-ID space. Costs are
            # identical to the dense path (same non-zero overlap entries/order).
            sparse_intersections = iou_matching.compute_intersection_counts_sparse_gpu(prev_mask, curr_mask)
            if sparse_intersections is None:
                sparse_intersections = iou_matching.compute_intersection_counts_sparse_cpu(prev_mask, curr_mask)

        # Build the link costs (candidate pairs only; see cost_functions.SparseCost)
        cost_mat = cost_functions.build_overlap_costs(
            prev_mask,
            curr_mask,
            prev_nuclei,
            curr_nuclei,
            areas_prev,
            areas_curr,
            self.search_radius,
            self.dist_weight_in_cost,
            None,
            DUMMY_COST,
            min_overlap_fraction=self.min_overlap_fraction,
            size_weight=self.size_weight,
            motion_weight=self.motion_weight,
            predicted_positions=predicted_positions,
            z_scale=self.z_scale,
            sparse_intersections=sparse_intersections,
            prev_offsets=prev_offsets,
        )
        cost_mat = cost_functions.add_appearance_cost(cost_mat, appearance, DUMMY_COST)

        # Solve assignment
        next_id_container = [self.next_track_id]
        matched_prev, matched_curr, row_to_curr = cost_functions.solve_assignment(
            cost_mat,
            prev_nuclei,
            curr_nuclei,
            plausibility_fn,
            self.tracks,
            {},
            next_id_container,
            cost_threshold=1.0,
            observe_costs=learned_scorer.link_candidate_observer(prev_nuclei, curr_nuclei, self.tracks, self.z_scale),
        )
        self.next_track_id = next_id_container[0]
        division_refuted, split_refuted, swap_probability = self._learned_refuters(
            self._division_refuter(prev_timepoint, curr_timepoint, prev_nuclei, matched_prev),
            prev_nuclei,
            curr_nuclei,
            cost_mat,
            row_to_curr,
        )

        # Swap-if-better + mitosis detection
        cost_functions.swap_if_better(
            cost_mat,
            prev_nuclei,
            curr_nuclei,
            matched_prev,
            matched_curr,
            row_to_curr,
            plausibility_fn,
            self.tracks,
            {},
            next_id_container,
            mitosis_cost_threshold=self.mitosis_cost_threshold,
            max_daughter_parent_ratio=0.80,
            min_daughter_volume_um3=0.0,
            predictions_by_obj=self.predictions_by_obj,
            division_refuted=division_refuted,
            division_probability=swap_probability,
        )
        self.next_track_id = next_id_container[0]

        # Distance rescue
        if self.avg_diameter is not None:
            proximity_gate = 0.6 * self.avg_diameter
        else:
            proximity_gate = 0.6 * self.search_radius

        min_volume_threshold = plausibility_gates.estimate_volume_threshold(prev_nuclei + curr_nuclei)

        cost_functions.distance_rescue(
            prev_nuclei,
            curr_nuclei,
            matched_prev,
            matched_curr,
            proximity_gate,
            min_volume_threshold,
            plausibility_fn,
            self.tracks,
            {},
            next_id_container,
            max_volume_ratio=5.0,
            z_scale=self.z_scale,
        )
        self.next_track_id = next_id_container[0]

        # Assign new tracks for any remaining unmatched current nuclei
        self._start_tracks_for_unmatched(curr_nuclei, set(range(n_curr)) - matched_curr)

        # Volume-based mitosis detection
        if self.enable_mitosis and self.avg_diameter is not None:
            next_id_container = [self.next_track_id]
            mitosis_detection.detect_mitosis_by_volume(
                prev_nuclei,
                curr_nuclei,
                self.tracks,
                {},
                next_id_container,
                self.avg_diameter,
                z_scale=self.z_scale,
                volume_percentile=self.mitosis_volume_percentile,
                daughter_max_distance_factor=self.daughter_max_distance_factor,
                daughter_volume_ratio_max=self.daughter_volume_ratio_max,
                min_track_length=self.min_track_length_for_mitosis,
                predictions_by_obj=self.predictions_by_obj,
            )
            self.next_track_id = next_id_container[0]

        # See the GPU path: rewires a division the matcher recorded as a
        # continuation plus an unexplained new track.
        if self.enable_mitosis and self.enable_division_splitting:
            next_id_container = [self.next_track_id]
            mitosis_detection.detect_division_by_splitting(
                prev_nuclei,
                curr_nuclei,
                self.tracks,
                {},
                next_id_container,
                search_radius=self.search_radius,
                z_scale=self.z_scale,
                parent_volume_max_um3=self.division_parent_volume_max_um3,
                link_cost=cost_functions.link_cost_lookup(cost_mat, prev_nuclei, curr_nuclei, plausibility_fn),
                division_refuted=split_refuted,
                signal_ratios=self._continuation_signal_ratios,
                earlier_losses=self._earlier_losses,
                **self._reappearance(prev_timepoint, curr_timepoint),
                **_division_gates(prev_nuclei),
            )
            self.next_track_id = next_id_container[0]

        self._swap_by_appearance_history(cost_mat, prev_nuclei, curr_nuclei, plausibility_fn)
        if sparse_intersections is not None:
            p_l, c_l, n_l = (np.asarray(a).tolist() for a in sparse_intersections)
            overlaps = dict(zip(zip(p_l, c_l, strict=True), n_l, strict=True))
        cost_functions.swap_by_voxel_support(cost_mat, prev_nuclei, curr_nuclei, plausibility_fn, self.tracks, overlaps)
        cost_functions.swap_by_relative_motion(
            cost_mat, prev_nuclei, curr_nuclei, plausibility_fn, self.tracks, prev_offsets, self.z_scale
        )

        # Calculate statistics about matches and losses
        n_matched = len(matched_curr)
        n_new = n_curr - n_matched
        n_lost = n_prev - len(matched_prev)

        # Log detailed tracking metrics when there are significant losses
        if n_new > 2 or n_lost > 2:
            # Get costs for matched pairs from cost matrix if available
            matched_costs = []
            if cost_mat is not None:
                for prev_idx in matched_prev:
                    # row_to_curr maps prev_idx to a single curr_idx (not a list)
                    matched_curr_idx = row_to_curr.get(prev_idx)
                    if matched_curr_idx is not None:
                        cost = cost_mat[prev_idx, matched_curr_idx]
                        if cost < DUMMY_COST:
                            matched_costs.append(cost)

            # Get info about unmatched nuclei: the distance to the closest nucleus of the other
            # frame, by KD-tree (a scan of the other frame per unmatched nucleus grew with the
            # square of the nuclei per frame).
            unmatched_curr = list(set(range(n_curr)) - matched_curr)
            curr_dist = _nearest_distances(curr_nuclei, unmatched_curr, prev_nuclei)
            unmatched_curr_info = [
                (curr_nuclei[i].label_id, d, curr_nuclei[i].volume_um3)
                for i, d in zip(unmatched_curr, curr_dist, strict=True)
            ]
            unmatched_prev = list(set(range(n_prev)) - matched_prev)
            prev_dist = _nearest_distances(prev_nuclei, unmatched_prev, curr_nuclei)
            unmatched_prev_info = [
                (prev_nuclei[i].label_id, d, prev_nuclei[i].volume_um3)
                for i, d in zip(unmatched_prev, prev_dist, strict=True)
            ]

            logger.info(
                f"Timepoint {curr_timepoint}: {n_matched} matched, {n_new} new tracks, {n_lost} lost | "
                f"search_radius={self.search_radius:.1f}px, avg_diameter={self.avg_diameter or float('nan'):.1f}px"
            )

            if matched_costs:
                logger.info(
                    f"  Matched costs: min={min(matched_costs):.3f}, max={max(matched_costs):.3f}, mean={np.mean(matched_costs):.3f}"
                )

            if unmatched_curr_info:
                logger.info(f"  New tracks (no match found): {len(unmatched_curr_info)}")
                for label_id, min_dist, vol in sorted(unmatched_curr_info, key=lambda x: x[1])[:3]:
                    logger.info(f"    label={label_id}, closest_prev_dist={min_dist:.1f}px, volume={vol:.0f}µm³")

            if unmatched_prev_info:
                logger.info(f"  Lost tracks (prev not matched): {len(unmatched_prev_info)}")
                for label_id, min_dist, vol in sorted(unmatched_prev_info, key=lambda x: x[1])[:3]:
                    logger.info(f"    label={label_id}, closest_curr_dist={min_dist:.1f}px, volume={vol:.0f}µm³")
        else:
            logger.info(f"Timepoint {curr_timepoint}: {n_matched} matched, {n_new} new tracks, {n_lost} lost")

        self._record_diagnostics(curr_timepoint, prev_nuclei, curr_nuclei, cost_mat)

    def _record_diagnostics(
        self,
        curr_timepoint: int,
        prev_nuclei: list[Nucleus],
        curr_nuclei: list[Nucleus],
        cost_matrix: np.ndarray | None,
    ) -> None:
        """Feed the optional per-link diagnostics collector for this transition.

        Inert (returns immediately) unless ``dump_diagnostics`` is on. Builds the
        FINAL committed ``prev_idx -> curr_idx`` assignment from each current
        nucleus's recorded parent linkage (``parent_object_number`` is the prev
        frame's ``label_id``) so swaps, rescues, and mitosis daughters are all
        captured — not just the initial Hungarian match. Reads only; never alters
        tracking state.
        """
        collector = self._get_diagnostics_collector()
        if collector is None:
            return
        prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
        # One parent may link to multiple current nuclei (mitosis), so map each
        # prev row to the LIST of linked curr indices — a single-index dict would
        # overwrite and silently drop a daughter link from the dump.
        row_to_curr: dict[int, list[int]] = {}
        for curr_idx, curr_n in enumerate(curr_nuclei):
            parent_label = getattr(curr_n, "parent_object_number", None)
            parent_tp = getattr(curr_n, "parent_image_number", None)
            if parent_label is None or parent_tp is None:
                continue
            # Only this transition's links (parent in the immediately prev frame).
            prev_idx = prev_label_to_idx.get(parent_label)
            if prev_idx is None:
                continue
            row_to_curr.setdefault(prev_idx, []).append(curr_idx)
        try:
            collector.record_frame(curr_timepoint, prev_nuclei, curr_nuclei, cost_matrix, row_to_curr)
        except Exception as exc:  # noqa: BLE001 - dump is best-effort, never fatal
            logger.debug(f"Diagnostics collector skipped frame {curr_timepoint}: {type(exc).__name__}: {exc}")

    def tracked_mask_lut(self, timepoint: int, original_mask: "np.ndarray | SparseLabels") -> np.ndarray | None:
        """``lut`` with ``lut[original_mask]`` the frame's tracked mask (track ids), or None if no nuclei.

        Records each written label's track id (``tracked_mask_labels``). The LUT is in the
        narrowest dtype that holds every track id written here, which is the dtype the frame is
        saved in: building it as uint32 and narrowing afterwards held a 4-byte and a 2-byte copy
        of the volume at once (7.2 + 3.6 GB on a Fluo-N3DL-TRIF frame).
        """
        if timepoint not in self.timepoint_nuclei:
            return None

        nuclei = self.timepoint_nuclei[timepoint]
        if not nuclei:
            return None

        max_label = int(original_mask.max())
        for n in nuclei:
            if n.track_id is not None:
                self.tracked_mask_labels[(timepoint, int(n.label_id))] = int(n.track_id)

        tids = [n.track_id for n in nuclei if n.track_id is not None]
        dtype = np.uint16 if max(tids, default=0) <= np.iinfo(np.uint16).max else np.uint32
        lut = np.zeros(max_label + 1, dtype=dtype)
        for n in nuclei:
            if n.track_id is not None:
                lut[n.label_id] = n.track_id
        return lut

    def build_tracked_mask(self, timepoint: int, original_mask: "np.ndarray | SparseLabels") -> np.ndarray | None:
        """Build tracked mask with track IDs.

        Original lines: 1550-1583

        Parameters
        ----------
        timepoint : int
            Time index.
        original_mask : np.ndarray or SparseLabels
            Original labeled mask. A sparse one is expanded on the CPU, which touches only
            the pages holding foreground (see ``SparseLabels.dense``).

        Returns
        -------
        Optional[np.ndarray]
            Relabeled mask where each voxel has its track_id, or None if no nuclei.
        """
        lut = self.tracked_mask_lut(timepoint, original_mask)
        if lut is None:
            return None
        if isinstance(original_mask, SparseLabels):
            return original_mask.dense(lut)
        if USE_GPU:
            try:
                from bfs2.utils.xp import to_device_pinned

                return cp.asnumpy(cp.asarray(lut)[to_device_pinned(np.asarray(original_mask))])
            except Exception:
                pass
        return lut[original_mask]

    def tracked_mask_corrections(self) -> dict[int, dict[int, int]]:
        """Per-frame ``{written label: current track id}`` for masks that went stale.

        Compares what ``build_tracked_mask`` wrote for each nucleus with the track that
        holds it now. A nucleus renamed after its frame was written must be relabelled, or
        ``tracking_data.json`` names a track in a frame whose mask does not contain it: on
        CTC BF-C2DL-MuSC 01 a fold in the T1137 -> T1138 match moved T1136's nucleus from
        track 39 into track 30 after T1136 had been written as 39, and the CTC export
        listed a track with no pixels in that frame.

        A nucleus that is no longer in any track keeps its written label (the quality
        filters drop tracks from the analysis tables, not from the masks), unless that
        label is now another nucleus's track id in the same frame; then it is cleared to 0
        so two objects never share one label. Frames that need no change are omitted.
        """
        current = {(n.timepoint, int(n.label_id)): int(tid) for tid, nuclei in self.tracks.items() for n in nuclei}
        by_frame: dict[int, list[tuple[int, int | None]]] = {}
        for (t, label_id), written in self.tracked_mask_labels.items():
            by_frame.setdefault(t, []).append((written, current.get((t, label_id))))
        corrections: dict[int, dict[int, int]] = {}
        for t, pairs in by_frame.items():
            taken = {now for _, now in pairs if now is not None}
            remap = {}
            for written, now in pairs:
                if now is None:
                    if written in taken:
                        remap[written] = 0
                elif now != written:
                    remap[written] = now
            if remap:
                corrections[t] = remap
        return corrections

    def get_tracking_statistics(self) -> dict:
        """Get statistics about tracking results.

        Original lines: 1748-1759

        Returns
        -------
        Dict
            Dictionary with keys: total_tracks, total_nuclei, avg_track_length,
            timepoints_processed.
        """
        total_tracks = len(self.tracks)
        total_nuclei = sum(len(nuclei_list) for nuclei_list in self.tracks.values())
        avg_track_length = total_nuclei / total_tracks if total_tracks > 0 else 0

        return {
            "total_tracks": total_tracks,
            "total_nuclei": total_nuclei,
            "avg_track_length": avg_track_length,
            "timepoints_processed": len(self.timepoint_nuclei),
        }

    def merge_continuation_relabels(
        self,
        *,
        max_gap: int = 2,
        ratio_lo: float = 0.7,
        ratio_hi: float = 1.4,
        max_dist_um: float = 15.0,
        voxel_um: float = 0.145,
        voxel_z_um: float | None = None,
    ) -> dict[int, int]:
        """Merge high-confidence continuation-relabel tracks in place; return the id remap.

        A continuation relabel is a single-child parent->child link the tracker created for a
        track that really just continues under a new id. Only clean relabels (small gap,
        volume ratio near 1, child close to the parent) are merged; ratio~0.5 half-divisions
        are left alone. Chains collapse to their earliest id. The returned ``{old_id: new_id}``
        remap lets the caller relabel the already-written tracked masks. Empty dict = no-op.
        """
        from .continuation_merge import CONTINUATION_RECOVERY_FRAMES, plan_continuation_merges

        graph: dict[int, list[int]] = {}
        spans: dict[int, tuple[int, int]] = {}
        first_vol: dict[int, float] = {}
        last_vol: dict[int, float] = {}
        # Largest volume over the child's opening frames. A nucleus that fragmented for one
        # frame is back to full size almost immediately; a half-division daughter is not.
        peak_vol: dict[int, float] = {}
        first_c: dict[int, tuple[float, float, float]] = {}
        last_c: dict[int, tuple[float, float, float]] = {}
        for tid, nuclei in self.tracks.items():
            if not nuclei:
                continue
            ns = sorted(nuclei, key=lambda n: n.timepoint)
            spans[tid] = (ns[0].timepoint, ns[-1].timepoint)
            first_vol[tid] = float(ns[0].volume_um3 or 0.0)
            last_vol[tid] = float(ns[-1].volume_um3 or 0.0)
            peak_vol[tid] = max(
                (float(n.volume_um3 or 0.0) for n in ns[:CONTINUATION_RECOVERY_FRAMES]),
                default=0.0,
            )
            # Indexed, not tuple(...): converting an iterable gives
            # tuple[float, ...] and these dicts hold (z, y, x) triples.
            if ns[0].centroid:
                c0 = ns[0].centroid
                first_c[tid] = (float(c0[0]), float(c0[1]), float(c0[2]))
            if ns[-1].centroid:
                c1 = ns[-1].centroid
                last_c[tid] = (float(c1[0]), float(c1[1]), float(c1[2]))
            parents = {int(n.parent_id) for n in nuclei if n.parent_id is not None}
            if parents:
                graph[tid] = sorted(parents)

        remap, stats = plan_continuation_merges(
            graph,
            spans,
            first_vol,
            last_vol,
            first_c,
            last_c,
            max_gap=max_gap,
            ratio_lo=ratio_lo,
            ratio_hi=ratio_hi,
            max_dist_um=max_dist_um,
            voxel_um=voxel_um,
            voxel_z_um=voxel_z_um,
            child_peak_volumes=peak_vol,
        )
        if not remap:
            self.last_continuation_timepoints = set()
            return {}

        # Timepoints touched by the merge, so the caller relabels only those
        # *_tracked.tif files instead of the whole series.
        #
        # ONLY the merged child's span. A relabel rewrites pixels carrying the child's OLD
        # id, and a track's label appears only in that track's own frames -- the root's
        # frames contain the root's id, which the remap maps to itself. Including the root
        # here defeated the whole optimization: roots are often movie-length, so nine merges
        # marked 200 of 200 timepoints where the children alone cover 106, and every one of
        # those 94 extra files was read and scanned only to hit the early-exit.
        affected_tps: set[int] = set()
        for old in remap:
            if old in spans:
                s, e = spans[old]
                affected_tps.update(range(s, e + 1))
        self.last_continuation_timepoints = affected_tps

        def rr(x: int | None) -> int | None:
            return remap.get(x, x) if x is not None else None

        for nuclei in self.tracks.values():
            for n in nuclei:
                n.track_id = rr(n.track_id)
                n.parent_id = rr(n.parent_id)
                if n.parent_id == n.track_id:  # a merged track can't be its own parent
                    n.parent_id = None
                    n.parent_object_number = None
                    n.parent_image_number = None
                n.children_ids = sorted({rr(c) for c in (n.children_ids or [])} - {n.track_id})

        merged: dict[int, list] = {}
        for tid, nuclei in self.tracks.items():
            merged.setdefault(rr(tid), []).extend(nuclei)
        for nuclei in merged.values():
            nuclei.sort(key=lambda n: n.timepoint)
        self.tracks = merged

        logger.info(
            "Continuation merge: %d links, merged %d relabel track(s) (rejected gap=%d ratio=%d dist=%d)",
            stats["continuation_links"],
            stats["merged"],
            stats["rejected_gap"],
            stats["rejected_ratio"],
            stats["rejected_dist"],
        )
        return remap

    def save_tracking_data(self, output_path: str, position_key: str) -> None:
        """Save tracking data to JSON and pickle files.

        Original lines: 1585-1646

        Parameters
        ----------
        output_path : str
            Output directory path.
        position_key : str
            Position identifier for subdirectory.
        """
        position_output_dir = Path(output_path) / position_key
        position_output_dir.mkdir(parents=True, exist_ok=True)

        # Build track data dictionary
        track_data: dict[str, Any] = {"tracks": {}, "next_track_id": self.next_track_id}

        for track_id, nuclei_list in self.tracks.items():
            track_data["tracks"][str(track_id)] = [
                {
                    **({"terminal_merge": n.terminal_merge} if getattr(n, "terminal_merge", None) else {}),
                    "timepoint": n.timepoint,
                    "object_id": n.label_id,  # Renamed from label_id for consistency with features
                    "label_id": n.label_id,  # Keep for backwards compatibility
                    "centroid": n.centroid,
                    "area": n.area,
                    "volume_um3": n.volume_um3,
                    "track_id": n.track_id,
                    "parent_id": n.parent_id,
                    "children_ids": n.children_ids,
                    # Parent linkage (only for daughter nuclei from mitosis)
                    "parent_object_number": n.parent_object_number if n.parent_id is not None else None,
                    "parent_image_number": n.parent_image_number if n.parent_id is not None else None,
                    # Trajectory (computed by GPU batch; 0.0 for first frame)
                    "trajectory_x": n.trajectory_x if n.trajectory_x is not None else 0.0,
                    "trajectory_y": n.trajectory_y if n.trajectory_y is not None else 0.0,
                    "trajectory_z": n.trajectory_z if n.trajectory_z is not None else 0.0,
                    "distance_traveled": n.distance_traveled if n.distance_traveled is not None else 0.0,
                }
                for n in nuclei_list
            ]

        # Save JSON
        json_path = position_output_dir / "tracking_data.json"
        with open(win_safe_path(json_path), "w") as f:
            json.dump(track_data, f, indent=2)
        logger.info(f"Saved tracking data to {json_path}")

        # Save pickle
        pkl_path = position_output_dir / "tracking_data.pkl"
        with open(win_safe_path(pkl_path), "wb") as f:
            pickle.dump(track_data, f)
        logger.info(f"Saved tracking data (pickle) to {pkl_path}")

        # Save object_id → track_id lookup table (LUT)
        # This allows features (indexed by object_id) to be mapped to tracks
        self._save_object_id_lut(position_output_dir, position_key)

    def _save_object_id_lut(self, output_dir: Path, position_key: str) -> None:
        """Save object_id to track_id lookup table.

        Creates a CSV file mapping (scene_id, timepoint, object_id) → track_id.
        This allows feature tables (which use object_id from masks) to be
        joined with tracking results without re-computing features when
        tracking parameters change.

        Parameters
        ----------
        output_dir : Path
            Output directory for the LUT file.
        position_key : str
            Position identifier (used as scene_id).
        """
        df = self.object_id_lut_dataframe(position_key)
        if not df.empty:
            lut_path = output_dir / "object_id_to_track_id.csv"
            df.to_csv(win_safe_path(lut_path), index=False)
            logger.info(f"Saved object_id->track_id LUT ({len(df)} rows) to {lut_path}")

    def object_id_lut_dataframe(self, scene_id: str | None = None):
        """Build the object_id to track_id lookup table from the current tracks.

        These are the rows :meth:`_save_object_id_lut` writes to
        ``object_id_to_track_id.csv``, so in-memory post-processing can resolve
        label_ids to track_ids without the file having been written yet.

        Parameters
        ----------
        scene_id : str, optional
            Position identifier written as ``scene_id``. Omitted from the table
            when None.

        Returns
        -------
        pd.DataFrame
            Table with ``timepoint``, ``object_id``, ``track_id``, ``parent_id``
            columns (plus ``scene_id`` when given).
        """
        import pandas as pd

        columns = ["timepoint", "object_id", "track_id", "parent_id"]
        if scene_id is not None:
            columns = ["scene_id", *columns]

        rows: list[dict[str, Any]] = []
        for track_id, nuclei_list in self.tracks.items():
            for nucleus in nuclei_list:
                row: dict[str, Any] = {} if scene_id is None else {"scene_id": scene_id}
                row.update(
                    {
                        "timepoint": nucleus.timepoint,
                        "object_id": nucleus.label_id,  # label_id from mask = object_id
                        "track_id": int(track_id),
                        "parent_id": nucleus.parent_id,
                    }
                )
                rows.append(row)

        df = pd.DataFrame(rows, columns=columns)
        # Sort for consistent output
        df.sort_values(["timepoint", "object_id"], inplace=True)
        return df

    def split_on_outlier_step(self, k_sigma: float = 4.0) -> int:
        """Split tracks at single-step outlier displacements.

        Identifies tracks with single extreme displacement steps ("teleports")
        and splits them into separate tracks at those points. This removes
        artifacts caused by incorrect linking or segmentation errors.

        Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
        Lines: 2667-2688

        Parameters
        ----------
        k_sigma : float, optional
            Outlier threshold in robust standard deviations, by default 4.0.
            Higher values are more conservative (fewer splits).
            Threshold = max(1.5 × avg_diameter, median + k_sigma × robust_sigma),
            where robust_sigma = max(1.4826 × MAD, 0.1 × median) — the floor keeps
            the threshold off the median when MAD collapses to 0 on a steady track.

        Returns
        -------
        int
            Number of new track segments created (a track split at two outlier
            steps becomes three segments and contributes 2).

        Notes
        -----
        Only tracks with length >= 3 are considered for splitting.
        Split segments are assigned new track IDs. Displacements are z-scaled by
        ``self.z_scale`` so deep jumps on anisotropic stacks are comparable with
        the lateral-pixel threshold.

        Examples
        --------
        >>> tracker = NucleusTracker(search_radius=50.0)
        >>> # ... add timepoints and track ...
        >>> num_splits = tracker.split_on_outlier_step(k_sigma=4.0)
        >>> print(f"Split {num_splits} tracks on outlier steps")
        """
        from .outlier_splitter import split_tracks_on_outlier_steps

        tracks_before = len(self.tracks)

        self.tracks, self.next_track_id = split_tracks_on_outlier_steps(
            tracks=self.tracks,
            next_track_id=self.next_track_id,
            k_sigma=k_sigma,
            avg_diameter=getattr(self, "avg_diameter", None),
            search_radius=self.search_radius,
            z_scale=self.z_scale,
        )

        tracks_after = len(self.tracks)
        num_splits = tracks_after - tracks_before

        return num_splits

    def split_on_phenotype(
        self,
        predictions_df,
        split_transitions: list[tuple[str, str]] | None = None,
        min_confidence: float = 0.5,
        scene_id: str | None = None,
    ) -> int:
        """Split tracks at phenotype transition points using classifier predictions.

        Thin wrapper around :func:`phenotype_splitter.split_tracks_on_phenotype_transition`
        that updates ``self.tracks`` and ``self.next_track_id`` in-place.

        Parameters
        ----------
        predictions_df : pd.DataFrame
            Classification predictions with columns:
            ``object_id``, ``timepoint``, ``predicted_class``, and optionally
            ``confidence``.
        split_transitions : list[tuple[str, str]], optional
            List of (from_phenotype, to_phenotype) tuples that should trigger splits.
            If None, splits on any phenotype change.
        min_confidence : float
            Minimum confidence threshold for predictions to be considered.
        scene_id : str, optional
            Position identifier the predictions are keyed by. Passed to the
            in-memory LUT so a multi-scene predictions file resolves against this
            position only.

        Returns
        -------
        int
            Number of new track segments created by splitting.
        """
        from .phenotype_splitter import split_tracks_on_phenotype_transition

        tracks_before = len(self.tracks)

        # Predictions are keyed by segmentation label_id, which is not the track_id;
        # resolve them through the same table _save_object_id_lut writes.
        self.tracks, self.next_track_id = split_tracks_on_phenotype_transition(
            tracks=self.tracks,
            predictions_df=predictions_df,
            next_track_id=self.next_track_id,
            split_transitions=split_transitions,
            min_confidence=min_confidence,
            lut_df=self.object_id_lut_dataframe(scene_id),
        )

        tracks_after = len(self.tracks)
        num_splits = tracks_after - tracks_before

        return num_splits


def _nuclei_from_label_stats(
    areas: np.ndarray,
    sum_z: np.ndarray,
    sum_y: np.ndarray,
    sum_x: np.ndarray,
    max_label: int,
    timepoint: int,
    voxel_vol: float,
    min_volume_um3: float,
    border_labels: set[int] | None = None,
    intensity_stats: tuple[np.ndarray, np.ndarray] | None = None,
    planar: bool = False,
    intensity_background: float | None = None,
    z_ranges: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[Nucleus], int]:
    """Build Nucleus objects from per-label bincount arrays (host numpy).

    Shared by the GPU and CPU extraction paths so both yield identical results.
    The GPU path (T13) transfers the four bincount arrays to the host exactly
    once before calling this, rather than syncing each label with a per-element
    ``.get()`` (thousands of tiny device->host transfers per timepoint).

    Each centroid divides a float32 sum by an int area; this is the same
    IEEE-float32 division used by the original per-label code on either backend,
    so the resulting centroids are bit-identical.
    """
    nuclei: list[Nucleus] = []
    skipped = 0
    for lbl in range(1, max_label + 1):
        area = int(areas[lbl])
        if area == 0:
            continue
        vol_um3 = area * voxel_vol
        if min_volume_um3 > 0 and vol_um3 < min_volume_um3:
            skipped += 1
            continue
        centroid = (
            float(sum_z[lbl] / area),
            float(sum_y[lbl] / area),
            float(sum_x[lbl] / area),
        )
        n = Nucleus(lbl, None, timepoint, centroid, area)
        n.volume_um3 = vol_um3
        n.touches_border = border_labels is not None and lbl in border_labels
        if intensity_stats is not None:
            n.intensity_mean = float(intensity_stats[0][lbl])
            n.intensity_std = float(intensity_stats[1][lbl])
            n.intensity_background = intensity_background
        n.planar = planar
        if z_ranges is not None:
            n.z_range = (int(z_ranges[0][lbl]), int(z_ranges[1][lbl]))
        nuclei.append(n)
    return nuclei, skipped


def _label_z_ranges(labels, z_idx, max_label: int, xp) -> tuple[np.ndarray, np.ndarray]:
    """Per-label (first, last) z-slice, as host arrays indexed by label."""
    z = z_idx.astype(xp.int32)
    zmin = xp.full(max_label + 1, np.iinfo(np.int32).max, dtype=xp.int32)
    zmax = xp.full(max_label + 1, -1, dtype=xp.int32)
    if xp is np:
        np.minimum.at(zmin, labels, z)
        np.maximum.at(zmax, labels, z)
        return zmin, zmax
    import cupyx  # pragma: no cover - GPU only

    cupyx.scatter_min(zmin, labels, z)  # pragma: no cover
    cupyx.scatter_max(zmax, labels, z)  # pragma: no cover
    return cp.asnumpy(zmin), cp.asnumpy(zmax)  # pragma: no cover


def _background_level(intensity, mask, segmented, xp, image_hist=None) -> float | None:
    """Median intensity of a frame's unsegmented voxels; None when the mask covers the frame.

    ``segmented`` holds the intensity of every voxel ``mask`` labels (in ``intensity``'s dtype).
    An 8- or 16-bit image is counted in a histogram -- the whole frame's minus the segmented
    voxels' -- and the median read off it, which is the value ``median`` returns (the middle
    value, or the mean of the two middle ones, exact in float32 for these integers) without
    copying the unsegmented voxels out and widening them to float32 (4 bytes a voxel of a
    1.8 Gvoxel frame, then a partition copy). ``image_hist``: that whole-frame histogram, when
    the caller counted it already.
    """
    n = int(intensity.size - segmented.size)
    if n <= 0:
        return None
    if _histogram_background(intensity):
        bins = 1 << (8 * intensity.dtype.itemsize)
        if image_hist is None:
            image_hist = xp.bincount(intensity.ravel(), minlength=bins)
        return _histogram_median(image_hist - xp.bincount(segmented.ravel(), minlength=bins), n)
    return float(xp.median(intensity[mask == 0].astype(xp.float32)))


def _histogram_median(counts, n: int) -> float:
    """The median of ``n`` integer values counted in ``counts`` (value -> count): ``median`` of them, in float32."""
    cum = np.cumsum(counts.get() if hasattr(counts, "get") else counts)
    hi = int(np.searchsorted(cum, n // 2, side="right"))
    if n % 2:
        return float(hi)
    return (int(np.searchsorted(cum, n // 2 - 1, side="right")) + hi) / 2


def sparse_background(
    idx: np.ndarray,
    values: np.ndarray,
    image_size: int,
    image_dtype,
    image_hist: np.ndarray | None = None,
    image: np.ndarray | None = None,
    values_hist: np.ndarray | None = None,
) -> float | None:
    """``_background_level`` of an image from the foreground it is known on.

    ``values`` is the image at the foreground's flat indices ``idx``. An 8- or 16-bit image's
    background comes off its histogram (``image_hist``, counted from ``image`` when not given),
    which is the median ``_background_level`` returns at any frame size: the middle value, or the
    mean of the two middle ones, both exact in float32 for these integers (``values_hist``: the
    histogram of ``values``, when already counted). Any other image needs ``image`` itself, and
    its unsegmented voxels' float32 median, as before.
    """
    n = int(image_size - values.size)
    if n <= 0:
        return None
    dtype = np.dtype(image_dtype)
    if dtype.kind == "u" and dtype.itemsize <= 2:
        bins = 1 << (8 * dtype.itemsize)
        if image_hist is None:
            image_hist = np.bincount(np.asarray(image).reshape(-1), minlength=bins)
        if values_hist is None:
            values_hist = np.bincount(values, minlength=bins)
        return _histogram_median(image_hist - values_hist, n)
    background = np.ones(int(image_size), dtype=bool)
    background[idx] = False
    return float(np.median(np.asarray(image).reshape(-1)[background].astype(np.float32)))


def _histogram_background(intensity) -> bool:
    """Whether ``_background_level`` reads ``intensity``'s background off a histogram."""
    return intensity.dtype.kind == "u" and intensity.dtype.itemsize <= 2 and intensity.size >= LARGE_FRAME_VOXELS


def _stream_foreground_to_device(mask: np.ndarray, intensity: np.ndarray | None):  # pragma: no cover - GPU only
    """Send ``mask`` (and ``intensity``) to the GPU a block of planes at a time, keeping the foreground.

    Returns device arrays ``(idx, labels, values, image_hist)`` and the host set of labels on
    the volume's faces: the flat index (int64), label and image value of every foreground voxel
    in C order, the image's histogram (``values``/``image_hist`` are None without an image),
    and what ``_border_labels`` returns for the whole mask. The device holds one block of each
    volume at a time: a 1.8 Gvoxel Fluo-N3DL-TRIF frame is 3.6 GB a volume, and uploading it
    whole (then the image) cost more device memory than a whole run of HOCT's tracker.
    """
    from bfs2.utils.xp import to_device_pinned

    depth, rows, cols = mask.shape
    plane = rows * cols
    step = max(1, EXTRACT_BLOCK_VOXELS // plane)
    bins = 1 << (8 * intensity.dtype.itemsize) if intensity is not None else 0
    image_hist = cp.zeros(bins, dtype=cp.int64) if intensity is not None else None
    idx_parts, label_parts, value_parts = [], [], []
    border: set[int] = set()
    for z0 in range(0, depth, step):
        block = to_device_pinned(mask[z0 : z0 + step])
        local = cp.flatnonzero(block)
        idx_parts.append(local + z0 * plane)
        label_parts.append(block.ravel()[local])
        faces = []
        if rows > 1:
            faces.append(block[:, [0, rows - 1], :].ravel())
        if cols > 1:
            faces.append(block[:, :, [0, cols - 1]].ravel())
        if depth > 1 and z0 == 0:
            faces.append(block[0].ravel())
        if depth > 1 and z0 + step >= depth:
            faces.append(block[-1].ravel())
        if faces:
            border.update(int(v) for v in cp.unique(cp.concatenate(faces)).get() if v)
        del block, faces
        if intensity is not None:
            image = to_device_pinned(intensity[z0 : z0 + step]).ravel()
            value_parts.append(image[local])
            image_hist += cp.bincount(image, minlength=bins)
            del image
    values = cp.concatenate(value_parts) if intensity is not None else None
    return cp.concatenate(idx_parts), cp.concatenate(label_parts), values, image_hist, border


def _label_intensity_stats(sums: np.ndarray, sums_sq: np.ndarray, areas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-label (mean, std) intensity from bincount sums; float64 so large objects keep precision."""
    count = np.maximum(areas, 1).astype(np.float64)
    mean = sums / count
    return mean, np.sqrt(np.maximum(sums_sq / count - mean * mean, 0.0))


def _border_labels(mask, xp) -> set[int]:
    """Labels touching a face of the imaged volume, on every axis longer than one plane.

    A single-plane axis is not a truncation: every object touches it, and its area is
    the whole measurement, not a clipped part of one.
    """
    faces = []
    for axis, size in enumerate(mask.shape):
        if size > 1:
            faces.append(xp.take(mask, [0, size - 1], axis=axis).ravel())
    if not faces:
        return set()
    labels = xp.unique(xp.concatenate(faces))
    labels = labels.get() if hasattr(labels, "get") else labels
    return {int(v) for v in labels if v}


def _flat_axis(idx, shape: tuple[int, int, int], axis: int, xp):
    """Coordinate ``axis`` (0 = z, 1 = y, 2 = x) of C-order flat indices into ``shape``: that array of ``nonzero``, as int64."""
    idx = idx.astype(xp.int64)
    if axis == 0:
        return idx // (shape[1] * shape[2])
    if axis == 1:
        return (idx // shape[2]) % shape[1]
    return idx % shape[2]


def _label_sums(
    idx: np.ndarray, labels: np.ndarray, values: np.ndarray | None, shape, max_label: int, block: int | None = None
) -> list:
    """Per-label voxel count, z/y/x coordinate sums, (first, last) z, and, with ``values``, intensity sum
    and sum of squares, as host arrays indexed by label.

    On a GPU a block of the foreground goes to the device at a time
    (``sparse_labels.FOREGROUND_BLOCK_VOXELS``): every sum is of integers and so exact in float64, and
    a block's minima and maxima combine exactly, so the blocks' totals are the whole frame's.
    """
    upload: Callable[..., Any]
    if USE_GPU:
        from bfs2.utils.xp import to_device_pinned

        xp, upload = cp, to_device_pinned
        block = block or sparse_labels.FOREGROUND_BLOCK_VOXELS
    else:
        xp, upload = np, np.asarray
        block = block or max(1, labels.size)

    def host(a):
        return cp.asnumpy(a) if xp is not np else a

    n = max_label + 1
    areas = xp.zeros(n, dtype=xp.int64)
    coord = [xp.zeros(n, dtype=xp.float64) for _ in range(3)]
    zmin = xp.full(n, np.iinfo(np.int32).max, dtype=xp.int32)
    zmax = xp.full(n, -1, dtype=xp.int32)
    totals = [xp.zeros(n, dtype=xp.float64), xp.zeros(n, dtype=xp.float64)] if values is not None else []
    for a in range(0, labels.size, block):
        lab = upload(labels[a : a + block])
        at = upload(idx[a : a + block])
        areas += xp.bincount(lab, minlength=n)
        for axis in range(3):
            c = _flat_axis(at, shape, axis, xp)
            coord[axis] += xp.bincount(lab, weights=c.astype(xp.float32), minlength=n)
            if axis == 0:
                lo, hi = _label_z_ranges(lab, c, max_label, xp)
                zmin, zmax = xp.minimum(zmin, xp.asarray(lo)), xp.maximum(zmax, xp.asarray(hi))
            del c
        del at
        if values is not None:
            weights = upload(values[a : a + block]).astype(xp.float64)
            totals[0] += xp.bincount(lab, weights=weights, minlength=n)
            xp.multiply(weights, weights, out=weights)
            totals[1] += xp.bincount(lab, weights=weights, minlength=n)
            del weights
        del lab
    return [host(areas), *(host(c) for c in coord), (host(zmin), host(zmax)), *(host(t) for t in totals)]


def extract_nuclei_from_sparse(
    sparse: SparseLabels,
    timepoint: int,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_um3: float = 0.0,
    *,
    values: np.ndarray | None = None,
    background: float | None = None,
    border: set[int] | None = None,
) -> list[Nucleus]:
    """``extract_nuclei_from_mask`` for a mask already reduced to its foreground.

    ``values``: the image at ``sparse.idx`` (None without an image); ``background``: the image's
    background level (``sparse_background``); ``border``: the labels on the volume's faces
    (``frame_stream.border_labels`` when not given). Every per-label sum is an integer sum, so
    the nuclei are the ones ``extract_nuclei_from_mask`` finds in the dense mask and image,
    wherever they are computed.
    """
    if not sparse.labels.size:
        logger.debug(f"No nuclei found in timepoint {timepoint} (empty mask)")
        return []
    if border is None:
        from .frame_stream import border_labels

        border = border_labels(sparse)
    shape = (
        (sparse.shape[0], sparse.shape[1], sparse.shape[2])
        if len(sparse.shape) == 3
        else (1, sparse.shape[-2], sparse.shape[-1])
    )
    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]
    max_label = int(sparse.labels.max())
    sums = _label_sums(sparse.idx, sparse.labels, values, shape, max_label)
    areas, coord_sums, z_ranges = sums[0], sums[1:4], sums[4]
    intensity_stats = None if values is None else _label_intensity_stats(sums[5], sums[6], areas)
    sum_z, sum_y, sum_x = coord_sums
    nuclei, skipped = _nuclei_from_label_stats(
        areas,
        sum_z,
        sum_y,
        sum_x,
        max_label,
        timepoint,
        voxel_vol,
        min_volume_um3,
        border_labels=border,
        intensity_stats=intensity_stats,
        planar=shape[0] == 1,
        intensity_background=background,
        z_ranges=z_ranges,
    )
    if skipped:
        logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
    logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (sparse)")
    return nuclei


def extract_nuclei_from_mask(
    mask: np.ndarray,
    timepoint: int,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_um3: float = 0.0,
    intensity: np.ndarray | None = None,
    frame_out: dict[str, Any] | None = None,
) -> list[Nucleus]:
    """Extract nuclei from labeled mask using GPU/CPU bincount.

    Single-pass extraction that computes area, centroid, and volume in µm³
    without creating per-nucleus boolean masks.

    Original lines: 2204-2270

    Parameters
    ----------
    mask : np.ndarray
        Labeled mask (uint16, or uint32 once an id exceeds 65,535).
    timepoint : int
        Time index.
    voxel_size : tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns. Used to compute volume_um3.
    min_volume_um3 : float
        Minimum volume in µm³. Nuclei below this threshold are skipped.
        Default 0.0 means no filtering (backward compatible).
    intensity : np.ndarray | None
        Intensity volume matching ``mask`` voxel for voxel. When given, each nucleus
        also gets the mean and standard deviation of its voxels' intensities, which the
        tracker's appearance term uses. A shape mismatch raises ValueError.
    frame_out : dict, optional
        Receives the mask's foreground as host arrays (``"sparse"``, a ``SparseLabels`` in
        ``mask``'s own shape) and the image on it (``"values"``, None without an image), for
        ``NucleusTracker.add_timepoint(frame=...)``, which then need not find them again.

    Returns
    -------
    List[Nucleus]
        List of extracted Nucleus objects with volume_um3 set.
    """
    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]
    shape = tuple(mask.shape)

    # Promote 2D mask to 3D for consistent (z, y, x) indexing
    if mask.ndim == 2:
        mask = mask[np.newaxis, :, :]
    if intensity is not None:
        intensity = np.asarray(intensity)
        if intensity.ndim == 2:
            intensity = intensity[np.newaxis, :, :]
        if intensity.shape != mask.shape:
            raise ValueError(
                f"Intensity image shape {intensity.shape} does not match mask shape {mask.shape} at "
                f"timepoint {timepoint}. track_intensity_image_folder must hold the images the masks "
                f"were segmented from."
            )

    if USE_GPU:
        # Stage through page-locked memory: a pageable numpy array transfers at
        # ~1 GB/s here, so a 1.38 GB mask cost 1.3 s -- roughly four times the
        # GPU work that follows it. Pinned staging lands the same volume in
        # 0.08 s. Values are unchanged.
        from bfs2.utils.xp import to_device_pinned

        # A volume whose image background comes off a histogram goes up a block at a time
        # (_stream_foreground_to_device); only its foreground stays on the device.
        streamed = mask.size >= LARGE_FRAME_VOXELS and (intensity is None or _histogram_background(intensity))
        if streamed:
            mask_gpu = None
            idx_gpu, labels_gpu, segmented, image_hist, border = _stream_foreground_to_device(mask, intensity)
        else:
            mask_gpu = to_device_pinned(mask)
            idx_gpu = cp.flatnonzero(mask_gpu)
            labels_gpu = mask_gpu.ravel()[idx_gpu]
            border = _border_labels(mask_gpu, cp)
        max_label = int(cp.max(labels_gpu).get()) if labels_gpu.size else 0

        if frame_out is not None:
            frame_out["sparse"] = SparseLabels(
                shape, cp.asnumpy(index_dtype(mask.size, idx_gpu)), cp.asnumpy(labels_gpu)
            )
            frame_out["values"] = None
        if not labels_gpu.size:
            logger.debug(f"No nuclei found in timepoint {timepoint} (GPU, empty mask)")
            return []

        # T13: each per-label array goes to the host ONCE, then the nuclei are built on the
        # host (per-label .get() calls were thousands of device->host round-trips a frame).
        # One coordinate at a time: the three int64 coordinate arrays and their float32
        # copies, alive together, were most of the device peak (2 GB at 56 M voxels).
        # The values are unchanged.
        areas_np = cp.asnumpy(cp.bincount(labels_gpu, minlength=max_label + 1))
        coord_sums = []
        z_ranges = None
        for axis in range(3):
            coord = _flat_axis(idx_gpu, mask.shape, axis, cp)
            coord_sums.append(
                cp.asnumpy(cp.bincount(labels_gpu, weights=coord.astype(cp.float32), minlength=max_label + 1))
            )
            if axis == 0:
                z_ranges = _label_z_ranges(labels_gpu, coord, max_label, cp)
            del coord
        sum_z_np, sum_y_np, sum_x_np = coord_sums
        intensity_stats = None
        background = None
        if intensity is not None:
            if streamed:
                background = _background_level(intensity, None, segmented, cp, image_hist)
            else:
                intensity_gpu = to_device_pinned(intensity)
                segmented = intensity_gpu.ravel()[idx_gpu]
                background = _background_level(intensity_gpu, mask_gpu, segmented, cp)
                del intensity_gpu
            if frame_out is not None:
                frame_out["values"] = cp.asnumpy(segmented)
            values = segmented.astype(cp.float64)
            del segmented
            sums = cp.asnumpy(cp.bincount(labels_gpu, weights=values, minlength=max_label + 1))
            cp.multiply(values, values, out=values)  # the same squares, without a second float64 array
            intensity_stats = _label_intensity_stats(
                sums, cp.asnumpy(cp.bincount(labels_gpu, weights=values, minlength=max_label + 1)), areas_np
            )
            del values

        nuclei, skipped = _nuclei_from_label_stats(
            areas_np,
            sum_z_np,
            sum_y_np,
            sum_x_np,
            max_label,
            timepoint,
            voxel_vol,
            min_volume_um3,
            border_labels=border,
            intensity_stats=intensity_stats,
            planar=mask.shape[0] == 1,
            intensity_background=background,
            z_ranges=z_ranges,
        )

        if skipped:
            logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
        logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (GPU)")
        return nuclei

    # CPU path
    idx = np.flatnonzero(mask)
    labels_np = mask.ravel()[idx]
    if frame_out is not None:
        frame_out["sparse"] = SparseLabels(shape, index_dtype(mask.size, idx), labels_np)
        frame_out["values"] = None if intensity is None else intensity.ravel()[idx]

    if labels_np.size == 0:
        return []

    z_idx, y_idx, x_idx = (_flat_axis(idx, mask.shape, axis, np) for axis in range(3))
    max_label = int(labels_np.max())

    areas = np.bincount(labels_np, minlength=max_label + 1)
    sum_z = np.bincount(labels_np, weights=z_idx.astype(np.float32), minlength=max_label + 1)
    sum_y = np.bincount(labels_np, weights=y_idx.astype(np.float32), minlength=max_label + 1)
    sum_x = np.bincount(labels_np, weights=x_idx.astype(np.float32), minlength=max_label + 1)
    intensity_stats = None
    background = None
    if intensity is not None:
        segmented = intensity.ravel()[idx] if frame_out is None else frame_out["values"]
        values = segmented.astype(np.float64)
        background = _background_level(intensity, mask, segmented, np)
        intensity_stats = _label_intensity_stats(
            np.bincount(labels_np, weights=values, minlength=max_label + 1),
            np.bincount(labels_np, weights=values * values, minlength=max_label + 1),
            areas,
        )

    nuclei, skipped = _nuclei_from_label_stats(
        areas,
        sum_z,
        sum_y,
        sum_x,
        max_label,
        timepoint,
        voxel_vol,
        min_volume_um3,
        border_labels=_border_labels(mask, np),
        intensity_stats=intensity_stats,
        planar=mask.shape[0] == 1,
        intensity_background=background,
        z_ranges=_label_z_ranges(labels_np, z_idx, max_label, np),
    )

    if skipped:
        logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
    logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (CPU)")
    return nuclei
