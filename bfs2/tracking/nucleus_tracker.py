"""Main nucleus tracking class and Nucleus dataclass.

This module implements the core NucleusTracker class that orchestrates frame-to-frame
linking, mitosis detection, gap closing, and track management. It supports both GPU
and CPU processing, with multiple matching strategies.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 690-2090
"""

import importlib.util
import json
import logging
import math
import pickle
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bfs2.utils.path_utils import win_safe_path

if TYPE_CHECKING:
    from .diagnostics_dump import DiagnosticsCollector

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.utils.xp import HAS_CUPY as USE_GPU

logger = logging.getLogger(__name__)


# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None

# Optional OR-Tools for sliding window optimization
HAS_ORTOOLS = importlib.util.find_spec("ortools") is not None

# Import our tracking modules
from . import cost_functions, gap_closing, iou_matching, mitosis_detection, plausibility_gates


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
        self.timepoint_masks: dict[int, np.ndarray] = {}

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

        # Mitosis detection parameters
        self.mitosis_cost_threshold = float(mitosis_cost_threshold)
        self.mitosis_volume_percentile = float(mitosis_volume_percentile)
        self.daughter_max_distance_factor = float(daughter_max_distance_factor)
        self.daughter_volume_ratio_max = float(daughter_volume_ratio_max)
        self.min_track_length_for_mitosis = int(min_track_length_for_mitosis)
        self.enable_division_splitting = bool(enable_division_splitting)
        self.link_max_volume_ratio = float(link_max_volume_ratio)
        self.division_parent_volume_max_um3 = float(division_parent_volume_max_um3)
        # Opt-in orthogonal phenotype validation of divisions (WS1 Tier 1). When set,
        # the parent's pre-division phenotype modulates the daughter volume gates.
        # None → detect_mitosis_by_volume uses its exact default gates.
        self.predictions_by_obj = predictions_by_obj or None

        # Optional per-link diagnostics dump (plan §5.3). Built lazily on first
        # frame transition only when enabled; None (and inert) by default.
        self.dump_diagnostics = bool(dump_diagnostics)
        self._diagnostics_collector: DiagnosticsCollector | None = None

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

    def add_timepoint(self, timepoint: int, nuclei_list: list[Nucleus], mask_np: np.ndarray) -> None:
        """Store nuclei and mask for a timepoint.

        Original lines: 980-996

        Parameters
        ----------
        timepoint : int
            Time index.
        nuclei_list : List[Nucleus]
            List of Nucleus objects extracted from this frame.
        mask_np : np.ndarray
            Full labeled mask (uint16) for this frame.
        """
        self.timepoint_nuclei[timepoint] = nuclei_list
        self.timepoint_masks[timepoint] = mask_np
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
        keep_span = max(2, self.global_window if self.global_window else 0) + 1
        if self.enable_gap_closing:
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

        # Estimate average diameter from first frame
        # Note: n.area is actually 3D volume (voxel count), so use 3D sphere formula
        if current_nuclei:
            volumes = np.array([n.area for n in current_nuclei], dtype=float)
            # 3D equivalent diameter: diameter of sphere with same volume
            # Volume = (4/3) * π * r³, so r = (3V / 4π)^(1/3), diameter = 2r
            equiv_diam_3d = 2.0 * np.cbrt(3.0 * volumes / (4.0 * np.pi))
            self.avg_diameter = float(np.median(equiv_diam_3d))

        logger.info(
            f"Assigned {len(current_nuclei)} new tracks for first timepoint "
            f"{timepoint} (avg_diameter={self.avg_diameter:.1f})"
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

        # First frame in window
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

        n_prev = len(prev_nuclei)
        n_curr = len(curr_nuclei)
        DUMMY_COST = 2.0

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

        # Try GPU fast path for large problems
        if USE_GPU and hasattr(iou_matching, "GPU_HUNGARIAN_AVAILABLE") and iou_matching.GPU_HUNGARIAN_AVAILABLE:
            if (n_prev * n_curr) >= 4096:
                try:
                    next_id_container = [self.next_track_id]
                    matched_prev, matched_curr, cost_mat_np, row_to_curr = iou_matching.gpu_overlap_hungarian(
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
                    )
                    self.next_track_id = next_id_container[0]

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
                        )
                        self.next_track_id = next_id_container[0]

                    self._record_diagnostics(curr_timepoint, prev_nuclei, curr_nuclei, cost_mat_np)

                    logger.info(
                        f"Timepoint {curr_timepoint}: {len(matched_curr)} matched, "
                        f"{n_curr - len(matched_curr)} new tracks (GPU path)"
                    )
                    return
                except Exception as e:
                    logger.warning(f"GPU overlap/Hungarian failed, falling back to CPU: {type(e).__name__}: {e}")

        # CPU path: build cost matrix and solve
        areas_prev = iou_matching.compute_areas_gpu(prev_mask)
        areas_curr = iou_matching.compute_areas_gpu(curr_mask)

        # Compute intersections
        # T17: use the sparse intersection triplet so we never allocate the dense
        # (max_prev+1)*(max_curr+1) array sized by the label-ID space. Costs are
        # identical to the dense path (same non-zero overlap entries/order).
        sparse_intersections = iou_matching.compute_intersection_counts_sparse_gpu(prev_mask, curr_mask)
        if sparse_intersections is None:
            sparse_intersections = iou_matching.compute_intersection_counts_sparse_cpu(prev_mask, curr_mask)

        # Build cost matrix
        cost_mat = cost_functions.build_overlap_cost_matrix(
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
        )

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
        )
        self.next_track_id = next_id_container[0]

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
            )
            self.next_track_id = next_id_container[0]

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

            # Get info about unmatched nuclei
            unmatched_curr_info = []
            for curr_idx in set(range(n_curr)) - matched_curr:
                curr_n = curr_nuclei[curr_idx]
                # Find closest previous nucleus
                min_dist = float("inf")
                for prev_n in prev_nuclei:
                    dist = np.sqrt(sum((c - p) ** 2 for c, p in zip(curr_n.centroid, prev_n.centroid, strict=False)))
                    min_dist = min(min_dist, dist)
                unmatched_curr_info.append((curr_n.label_id, min_dist, curr_n.volume_um3))

            unmatched_prev_info = []
            for prev_idx in set(range(n_prev)) - matched_prev:
                prev_n = prev_nuclei[prev_idx]
                # Find closest current nucleus
                min_dist = float("inf")
                for curr_n in curr_nuclei:
                    dist = np.sqrt(sum((c - p) ** 2 for c, p in zip(curr_n.centroid, prev_n.centroid, strict=False)))
                    min_dist = min(min_dist, dist)
                unmatched_prev_info.append((prev_n.label_id, min_dist, prev_n.volume_um3))

            logger.info(
                f"Timepoint {curr_timepoint}: {n_matched} matched, {n_new} new tracks, {n_lost} lost | "
                f"search_radius={self.search_radius:.1f}px, avg_diameter={self.avg_diameter:.1f}px"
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

    def build_tracked_mask(self, timepoint: int, original_mask: np.ndarray) -> np.ndarray | None:
        """Build tracked mask with track IDs.

        Original lines: 1550-1583

        Parameters
        ----------
        timepoint : int
            Time index.
        original_mask : np.ndarray
            Original labeled mask.

        Returns
        -------
        Optional[np.ndarray]
            Relabeled mask where each voxel has its track_id, or None if no nuclei.
        """
        if timepoint not in self.timepoint_nuclei:
            return None

        nuclei = self.timepoint_nuclei[timepoint]
        if not nuclei:
            return None

        max_label = int(original_mask.max())

        if USE_GPU:
            try:
                lut_gpu = cp.zeros(max_label + 1, dtype=cp.uint32)
                lbls = [n.label_id for n in nuclei if n.track_id is not None]
                tids = [n.track_id for n in nuclei if n.track_id is not None]
                if lbls:
                    lut_gpu[cp.asarray(lbls, dtype=cp.int32)] = cp.asarray(tids, dtype=cp.uint32)
                tracked_gpu = lut_gpu[cp.asarray(original_mask)]
                return cp.asnumpy(tracked_gpu)
            except Exception:
                pass

        # CPU fallback
        lut = np.zeros(max_label + 1, dtype=np.uint32)
        for n in nuclei:
            if n.track_id is not None:
                lut[n.label_id] = n.track_id

        return lut[original_mask]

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
        nuclei.append(n)
    return nuclei, skipped


def extract_nuclei_from_mask(
    mask: np.ndarray,
    timepoint: int,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_um3: float = 0.0,
) -> list[Nucleus]:
    """Extract nuclei from labeled mask using GPU/CPU bincount.

    Single-pass extraction that computes area, centroid, and volume in µm³
    without creating per-nucleus boolean masks.

    Original lines: 2204-2270

    Parameters
    ----------
    mask : np.ndarray
        Labeled mask (uint16).
    timepoint : int
        Time index.
    voxel_size : tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns. Used to compute volume_um3.
    min_volume_um3 : float
        Minimum volume in µm³. Nuclei below this threshold are skipped.
        Default 0.0 means no filtering (backward compatible).

    Returns
    -------
    List[Nucleus]
        List of extracted Nucleus objects with volume_um3 set.
    """
    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]

    # Promote 2D mask to 3D for consistent (z, y, x) indexing
    if mask.ndim == 2:
        mask = mask[np.newaxis, :, :]

    if USE_GPU:
        # Stage through page-locked memory: a pageable numpy array transfers at
        # ~1 GB/s here, so a 1.38 GB mask cost 1.3 s -- roughly four times the
        # GPU work that follows it. Pinned staging lands the same volume in
        # 0.08 s. Values are unchanged.
        from bfs2.utils.xp import to_device_pinned

        mask_gpu = to_device_pinned(mask)

        z_idx, y_idx, x_idx = cp.nonzero(mask_gpu)
        labels_gpu = mask_gpu[z_idx, y_idx, x_idx]

        max_label = int(cp.max(labels_gpu).get()) if labels_gpu.size else 0

        if not labels_gpu.size:
            logger.debug(f"No nuclei found in timepoint {timepoint} (GPU, empty mask)")
            return []

        areas_gpu = cp.bincount(labels_gpu, minlength=max_label + 1)
        sum_z_gpu = cp.bincount(labels_gpu, weights=z_idx.astype(cp.float32), minlength=max_label + 1)
        sum_y_gpu = cp.bincount(labels_gpu, weights=y_idx.astype(cp.float32), minlength=max_label + 1)
        sum_x_gpu = cp.bincount(labels_gpu, weights=x_idx.astype(cp.float32), minlength=max_label + 1)

        # T13: transfer the four bincount arrays to the host ONCE, then build the
        # nuclei on the host. The previous loop did `areas_gpu[lbl].get()` (plus
        # implicit per-element syncs on the centroid divisions) for every label
        # 1..max_label -> thousands of tiny device->host round-trips per
        # timepoint. The values are unchanged.
        areas_np = cp.asnumpy(areas_gpu)
        sum_z_np = cp.asnumpy(sum_z_gpu)
        sum_y_np = cp.asnumpy(sum_y_gpu)
        sum_x_np = cp.asnumpy(sum_x_gpu)

        nuclei, skipped = _nuclei_from_label_stats(
            areas_np, sum_z_np, sum_y_np, sum_x_np, max_label, timepoint, voxel_vol, min_volume_um3
        )

        if skipped:
            logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
        logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (GPU)")
        return nuclei

    # CPU path
    z_idx, y_idx, x_idx = np.nonzero(mask)
    labels_np = mask[z_idx, y_idx, x_idx]

    if labels_np.size == 0:
        return []

    max_label = int(labels_np.max())

    areas = np.bincount(labels_np, minlength=max_label + 1)
    sum_z = np.bincount(labels_np, weights=z_idx.astype(np.float32), minlength=max_label + 1)
    sum_y = np.bincount(labels_np, weights=y_idx.astype(np.float32), minlength=max_label + 1)
    sum_x = np.bincount(labels_np, weights=x_idx.astype(np.float32), minlength=max_label + 1)

    nuclei, skipped = _nuclei_from_label_stats(
        areas, sum_z, sum_y, sum_x, max_label, timepoint, voxel_vol, min_volume_um3
    )

    if skipped:
        logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
    logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (CPU)")
    return nuclei
