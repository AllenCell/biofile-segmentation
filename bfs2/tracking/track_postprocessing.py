"""Track post-processing and filtering.

This module implements quality-based filtering of tracking results:
- Removal of short/erratic tracks
- Filtering based on displacement and area stability
- GPU/CPU-accelerated batch metric computation

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 502-672
"""

import json
import logging

import numpy as np

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.utils.xp import HAS_CUPY as USE_GPU

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None


class TrackFilter:
    """GPU/CPU-accelerated track quality filter.

    Implements vectorized metrics computation and rule-based filtering to remove
    low-quality tracks (short, erratic, or unstable) from tracking results.

    Original lines: 513-633
    """

    def __init__(self, use_gpu: bool = True):
        """Initialize track filter.

        Parameters
        ----------
        use_gpu : bool, optional
            Use GPU acceleration if available, by default True.
        """
        self.use_gpu = bool(use_gpu and USE_GPU)
        self.xp = cp if self.use_gpu else np

    def _batch_metrics(self, tracks_dict: dict, batch_ids: list[str]) -> dict[str, dict]:
        """Compute metrics for a batch of tracks.

        Original lines: 524-593

        Parameters
        ----------
        tracks_dict : dict
            Dictionary mapping track_id (str) to list of nucleus data points.
        batch_ids : List[str]
            List of track IDs to process in this batch.

        Returns
        -------
        Dict[str, dict]
            Dictionary mapping track_id to metrics dict with keys:
            - valid: bool
            - start_timepoint: int
            - track_length: int
            - max_displacement: float (largest step, per elapsed frame)
            - mean_displacement: float (mean step, per elapsed frame)
            - displacement_cv: float (coefficient of variation)
            - total_displacement: float (start to end)
            - area_mean: float
            - area_cv: float
        """
        results: dict[str, dict] = {}
        all_positions: list[list[float]] = []
        all_areas: list[float] = []
        all_timepoints: list[int] = []
        boundaries: list[tuple[str, int, int, int, int]] = []
        idx = 0

        for tid in batch_ids:
            lst = tracks_dict.get(tid, [])
            if not lst:
                results[tid] = {"valid": False, "reason": "empty"}
                continue

            sorted_lst = sorted(lst, key=lambda x: x.get("timepoint", 0))
            positions = []
            areas = []
            tps = []

            for pt in sorted_lst:
                c = pt.get("centroid", None)
                a = pt.get("area", 0)
                if c and len(c) == 3 and a > 0:
                    positions.append(c)
                    areas.append(a)
                    tps.append(int(pt.get("timepoint", 0)))

            if not positions:
                results[tid] = {"valid": False, "reason": "no_valid_points"}
                continue

            start = idx
            end = idx + len(positions)
            boundaries.append((tid, start, end, int(tps[0]), int(len(positions))))
            all_positions.extend(positions)
            all_areas.extend(areas)
            all_timepoints.extend(tps)
            idx = end

        if not all_positions:
            return results

        # Vectorized computation on GPU/CPU
        xp = self.xp
        pos = xp.array(all_positions, dtype=xp.float32)
        areas = xp.array(all_areas, dtype=xp.float32)
        tps_arr = xp.array(all_timepoints, dtype=xp.float32)
        # Gap closing links observations across missing frames, so a step can span
        # several frames: divide by the elapsed frames before any per-frame rule.
        # A non-positive delta means duplicated timepoints in one track; count it
        # as a single frame rather than dividing by zero.
        elapsed_frames = xp.maximum(tps_arr[1:] - tps_arr[:-1], 1.0)
        disp = xp.linalg.norm(pos[1:] - pos[:-1], axis=1) / elapsed_frames

        for tid, start, end, start_tp, track_len in boundaries:
            try:
                tp_pos = pos[start:end]
                tp_areas = areas[start:end]

                if track_len > 1:
                    d = disp[start : end - 1]
                    max_d = float(xp.max(d))
                    mean_d = float(xp.mean(d))
                    std_d = float(xp.std(d))
                    # A stationary track has zero mean AND zero spread: no variation.
                    cv_d = (std_d / mean_d) if mean_d > 0 else 0.0
                    total_d = float(xp.linalg.norm(tp_pos[-1] - tp_pos[0]))
                else:
                    max_d = mean_d = cv_d = total_d = 0.0

                area_mean = float(xp.mean(tp_areas))
                area_std = float(xp.std(tp_areas)) if track_len > 1 else 0.0
                area_cv = (area_std / area_mean) if area_mean > 0 else 0.0

                results[tid] = {
                    "valid": True,
                    "start_timepoint": start_tp,
                    "track_length": track_len,
                    "max_displacement": max_d,
                    "mean_displacement": mean_d,
                    "displacement_cv": cv_d,
                    "total_displacement": total_d,
                    "area_mean": area_mean,
                    "area_cv": area_cv,
                }
            except Exception as e:
                results[tid] = {"valid": False, "reason": f"calc_error:{e}"}

        return results

    def compute_metrics(self, tracks_dict: dict, batch_size: int = 1000) -> dict[str, dict]:
        """Compute metrics for all tracks in batches.

        Original lines: 595-601

        Parameters
        ----------
        tracks_dict : dict
            Dictionary mapping track_id to list of nucleus data points.
        batch_size : int, optional
            Batch size for processing, by default 1000.

        Returns
        -------
        Dict[str, dict]
            Dictionary mapping track_id to metrics.
        """
        tids = list(tracks_dict.keys())
        out: dict[str, dict] = {}

        for start in range(0, len(tids), batch_size):
            batch = tids[start : start + batch_size]
            out.update(self._batch_metrics(tracks_dict, batch))

        return out

    @staticmethod
    def rule_filter(
        metrics: dict,
        min_track_length_later: int,
        early_timepoint_threshold: int,
        max_displacement_per_frame: float,
        max_total_displacement: float,
        max_area_cv: float,
        max_displacement_cv: float,
    ) -> tuple[bool, str]:
        """Apply rule-based filtering to a single track.

        Original lines: 603-633

        Parameters
        ----------
        metrics : dict
            Metrics dictionary for a single track.
        min_track_length_later : int
            Minimum length for tracks starting after early_timepoint_threshold.
        early_timepoint_threshold : int
            Timepoints <= this are considered "early" and get lenient filtering.
        max_displacement_per_frame : float
            Maximum allowed per-frame displacement (pixels).
        max_total_displacement : float
            Maximum allowed total displacement (pixels).
        max_area_cv : float
            Maximum allowed coefficient of variation of area.
        max_displacement_cv : float
            Maximum allowed coefficient of variation of displacements.

        Returns
        -------
        Tuple[bool, str]
            (should_remove, reason)
        """
        if not metrics.get("valid", False):
            return True, metrics.get("reason", "invalid")

        start_tp = int(metrics["start_timepoint"])
        length = int(metrics["track_length"])

        # Protect tracks starting at timepoint 1
        if start_tp == 1:
            return False, "tp1_protected"

        # Early timepoints: lenient filtering
        if start_tp <= early_timepoint_threshold:
            if length == 1:
                return True, f"single_point_early_t{start_tp}"
            if metrics["max_displacement"] > 2.0 * max_displacement_per_frame:
                return True, f"extreme_jump_early_{metrics['max_displacement']:.1f}"
            return False, "early_protected"

        # Later timepoints: strict filtering
        if length < min_track_length_later:
            return True, f"short_late_len{length}_t{start_tp}"

        if metrics["max_displacement"] > max_displacement_per_frame:
            return True, f"large_jump_{metrics['max_displacement']:.1f}"

        if metrics["total_displacement"] > max_total_displacement:
            return True, f"long_distance_{metrics['total_displacement']:.1f}"

        if metrics["area_cv"] > max_area_cv:
            return True, f"unstable_area_cv_{metrics['area_cv']:.2f}"

        if metrics["displacement_cv"] > max_displacement_cv and length > 3:
            return True, f"erratic_movement_cv_{metrics['displacement_cv']:.2f}"

        return False, "valid"


def run_post_filter(
    input_path: str,
    output_path: str,
    use_gpu: bool,
    batch_size: int,
    min_track_length_later: int,
    early_timepoint_threshold: int,
    max_displacement_per_frame: float,
    max_total_displacement: float,
    max_area_cv: float,
    max_displacement_cv: float,
) -> None:
    """Run post-filtering on tracking data JSON.

    Original lines: 635-672

    Parameters
    ----------
    input_path : str
        Path to input tracking_data.json.
    output_path : str
        Path to output tracking_data_filtered.json.
    use_gpu : bool
        Use GPU acceleration if available.
    batch_size : int
        Batch size for metrics computation.
    min_track_length_later : int
        Minimum track length for late timepoints.
    early_timepoint_threshold : int
        Timepoint threshold for lenient filtering.
    max_displacement_per_frame : float
        Maximum per-frame displacement (pixels).
    max_total_displacement : float
        Maximum total displacement (pixels).
    max_area_cv : float
        Maximum area coefficient of variation.
    max_displacement_cv : float
        Maximum displacement coefficient of variation.
    """
    with open(input_path) as f:
        data = json.load(f)

    tracks = data.get("tracks", {})
    filt = TrackFilter(use_gpu=use_gpu)
    metrics = filt.compute_metrics(tracks, batch_size=batch_size)

    kept = {}
    for tid, m in metrics.items():
        is_bad, _ = TrackFilter.rule_filter(
            m,
            min_track_length_later=min_track_length_later,
            early_timepoint_threshold=early_timepoint_threshold,
            max_displacement_per_frame=max_displacement_per_frame,
            max_total_displacement=max_total_displacement,
            max_area_cv=max_area_cv,
            max_displacement_cv=max_displacement_cv,
        )
        if not is_bad:
            kept[tid] = tracks[tid]

    data["tracks"] = kept

    # Update next_track_id
    if kept:
        try:
            max_tid = max(int(t) for t in kept.keys())
            data["next_track_id"] = max_tid + 1
        except Exception:
            pass

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    logger.info(
        f"Post-filter complete: kept {len(kept)}/{len(tracks)} tracks ({100 * len(kept) / max(len(tracks), 1):.1f}%)"
    )


def filter_tracks_by_rules(
    tracks: dict,
    *,
    image_shape: tuple,
    min_track_length: int,
    max_track_length: int,
    min_displacement: float,
    max_displacement: float,
    must_start_before: int,
    must_end_after: int,
    max_gap_fraction: float,
    remove_edge: bool,
    remove_incomplete: bool,
    remove_division_artifacts: bool,
    n_timepoints: int,
    edge_margin_vox: float = 0.0,
    series_bounds: tuple[int, int] | None = None,
    terminal_merge_candidates: set[int] | None = None,
) -> tuple[dict, dict]:
    """Quality-filter tracks in-memory. Returns ``(kept_tracks, removed_counts)``.

    Pure CPU/numpy filtering over the in-memory ``dict[int, list[Nucleus]]``.
    Each gate is a NO-OP at its DISABLED sentinel so the function is safe to call
    unconditionally:

    - ``min_track_length``          : ``<= 1``  -> disabled (keep all lengths)
    - ``max_track_length``          : ``<= 0``  -> disabled (no upper bound)
    - ``min_displacement``          : ``<= 0.0`` -> disabled
    - ``max_displacement``          : ``<= 0.0`` -> disabled
    - ``must_start_before``         : ``<= 0``  -> disabled
    - ``must_end_after``            : ``<= 0``  -> disabled
    - ``max_gap_fraction``          : ``>= 1.0`` (or ``< 0``) -> disabled; ``0.2`` = strict
    - ``remove_edge``               : ``False`` -> disabled
    - ``remove_incomplete``         : ``False`` -> disabled
    - ``remove_division_artifacts`` : ``False`` -> disabled

    ``Nucleus.bbox`` is never populated, so the edge gate uses the centroid
    ``(z, y, x)`` vs the image border with ``edge_margin_vox`` (default 0.0).

    This is distinct from :func:`run_post_filter` (the legacy JSON-on-disk filter
    keyed on ``post_filter_*`` params); the two do not share state.

    Parameters
    ----------
    tracks : dict
        Mapping of track_id -> list of ``Nucleus`` objects.
    image_shape : tuple
        Shape of one mask frame; 2D ``(Y, X)`` is promoted to ``(1, Y, X)``.
    n_timepoints : int
        Count of distinct frames in this group (for the incomplete gate).
    edge_margin_vox : float, optional
        Voxel band from any border that counts as edge, by default 0.0.
    series_bounds : tuple[int, int], optional
        First and last timepoint of the recording, for the boundary exemption of the
        length gate; by default the earliest and latest detection.

    terminal_merge_candidates : set[int], optional
        Tracks with voxel-overlap evidence of a terminal segmentation merge.
        Exempt only from length-based gates; all other quality gates still apply.

    Returns
    -------
    tuple[dict, dict]
        ``(kept_tracks, removed_counts)`` where ``removed_counts`` tags each
        removal reason.
    """
    counts = {
        "short": 0,
        "long": 0,
        "low_displacement": 0,
        "high_displacement": 0,
        "late_start": 0,
        "early_end": 0,
        "gappy": 0,
        "edge": 0,
        "incomplete": 0,
        "division_artifact": 0,
    }
    if not tracks:
        return tracks, counts

    shape = tuple(image_shape)
    if len(shape) >= 3:
        z_max, y_max, x_max = shape[0], shape[1], shape[2]
    elif len(shape) == 2:
        z_max, y_max, x_max = 1, shape[0], shape[1]  # promote 2D (Y, X) -> (1, Y, X)
    else:
        z_max = y_max = x_max = 1

    if series_bounds is not None:
        series_start, series_end = int(series_bounds[0]), int(series_bounds[1])
    else:
        all_tps = [int(n.timepoint) for ns in tracks.values() for n in ns]
        series_start, series_end = (min(all_tps), max(all_tps)) if all_tps else (0, 0)

    kept: dict = {}
    for tid, nuclei in tracks.items():
        if not nuclei:
            continue
        pts = sorted(nuclei, key=lambda n: n.timepoint)
        tps = [int(p.timepoint) for p in pts]
        start_tp, end_tp = tps[0], tps[-1]
        length = len(pts)  # observed (non-gap) frames
        span = end_tp - start_tp + 1  # frames covered including gaps
        # A division cut short by the series boundary: a parent already in mitosis when
        # the recording starts, or a daughter born in its last frames. It is short because
        # the acquisition is, and dropping it orphans the division's other half (AICS61:
        # 124 at T100 and 77 at T100-T101 divided into 139/140 and 141/142, and both
        # daughters became parentless tracks).
        truncated_lineage = (start_tp == series_start and any(getattr(p, "children_ids", None) for p in pts)) or (
            end_tp == series_end and getattr(pts[0], "parent_id", None)
        )

        # --- length gates ---
        if (
            min_track_length > 1
            and length < min_track_length
            and not truncated_lineage
            and tid not in (terminal_merge_candidates or set())
        ):
            counts["short"] += 1
            continue
        if max_track_length > 0 and length > max_track_length:
            counts["long"] += 1
            continue

        # --- displacement = net start->end euclidean dist of centroids (voxels) ---
        if min_displacement > 0.0 or max_displacement > 0.0:
            c0 = pts[0].centroid
            c1 = pts[-1].centroid
            if c0 is not None and c1 is not None:
                disp = float(np.linalg.norm(np.asarray(c1, float) - np.asarray(c0, float)))
                if min_displacement > 0.0 and disp < min_displacement:
                    counts["low_displacement"] += 1
                    continue
                if max_displacement > 0.0 and disp > max_displacement:
                    counts["high_displacement"] += 1
                    continue

        # --- temporal-window gates (frame indices) ---
        if must_start_before > 0 and start_tp > must_start_before:
            counts["late_start"] += 1
            continue
        if must_end_after > 0 and end_tp < must_end_after:
            counts["early_end"] += 1
            continue

        # --- gap fraction: (span - observed) / span ---
        if 0.0 <= max_gap_fraction < 1.0 and span > 0:
            # Frames a nucleus spent inside a neighbour's merged label are not gaps.
            hidden = sum(int(getattr(p, "hidden_before", 0) or 0) for p in pts)
            gap_frac = (span - length - hidden) / span
            if gap_frac > max_gap_fraction:
                counts["gappy"] += 1
                continue

        # --- incomplete: track must span every frame in the group, gapless ---
        if remove_incomplete and n_timepoints > 0:
            if span < n_timepoints or length < n_timepoints:
                counts["incomplete"] += 1
                continue

        # --- edge: ANY centroid within edge_margin_vox of an image border ---
        if remove_edge:
            on_edge = False
            for p in pts:
                c = p.centroid
                if c is None:
                    continue
                z, y, x = c
                # Only apply the z-edge check for true 3D volumes. For 2D
                # frames z_max==1, so (z_max-1)-margin == -margin and the
                # z>= test would be true for every centroid, wrongly flagging
                # all tracks as on-edge.
                z_is_edge = z_max > 1 and (z <= edge_margin_vox or z >= (z_max - 1) - edge_margin_vox)
                if (
                    z_is_edge
                    or y <= edge_margin_vox
                    or y >= (y_max - 1) - edge_margin_vox
                    or x <= edge_margin_vox
                    or x >= (x_max - 1) - edge_margin_vox
                ):
                    on_edge = True
                    break
            if on_edge:
                counts["edge"] += 1
                continue

        # --- division artifact: short daughter track (first nucleus has parent_id) ---
        if remove_division_artifacts:
            is_daughter = pts[0].parent_id is not None
            if is_daughter and length < max(2, min_track_length) and tid not in (terminal_merge_candidates or set()):
                counts["division_artifact"] += 1
                continue

        kept[tid] = nuclei

    # Deleting a track leaves every lineage pointer aimed at it dangling, and nothing
    # here pruned them: a filtered-out daughter stayed listed in its parent's
    # ``children_ids``, and a filtered-out parent stayed named by its daughter's
    # ``parent_id``. Ten such references survived into a real 389-track run, six of them
    # on cases a reviewer then had to explain by hand ("track 436 is missing").
    #
    # They are not inert. ``geff_export`` resolves a parent by looking its track up and
    # falls back to that track's last detection, and every lineage consumer assumes an id
    # it is handed exists. ``clean_mitotic_lineages`` and ``detect_mitosis_by_volume``
    # already prune after their own deletions; this was the one deletion path that did not.
    counts.setdefault("lineage_refs_pruned", 0)
    for nuclei in kept.values():
        for n in nuclei:
            children = getattr(n, "children_ids", None)
            if children:
                surviving = [c for c in children if c in kept]
                if len(surviving) != len(children):
                    counts["lineage_refs_pruned"] += len(children) - len(surviving)
                    n.children_ids = surviving
            parent = getattr(n, "parent_id", None)
            if parent is not None and parent not in kept:
                counts["lineage_refs_pruned"] += 1
                n.parent_id = None

    return kept, counts


def _merges_into_sister(evidence: dict | None, sisters: list[list]) -> bool:
    """True when a daughter's terminal-merge host is a sister's nucleus in the frame it was seen."""
    if not evidence:
        return False
    tp, host = evidence["observed_timepoint"], evidence["host_previous_object_id"]
    return any(n.timepoint == tp and n.label_id == host for track in sisters for n in track)


def clean_mitotic_lineages(
    tracks_dict: dict,
    min_daughter_track_length: int = 2,
    max_daughters_per_parent: int = 2,
    min_daughter_volume_um3: float = 0.0,
    drop_daughters_born_early: bool = False,
    terminal_merge_candidates: set[int] | None = None,
    sister_refusions: dict[int, dict] | None = None,
) -> dict[str, int]:
    """Remove spurious mitotic linkages from tracking results.

    Cleans up three categories of false-positive mitosis:
    1. Single-frame daughter tracks (transient segmentation artifacts), unless
       the daughter reaches the last frame of the series
    2. Multi-way splits (>2 daughters per parent, biology allows only 2)
    3. Daughters below minimum volume threshold

    With ``drop_daughters_born_early``, a multi-way split first loses the daughters born
    while their parent was still alive: a mother that goes on living did not divide into
    them. Keeping the longest daughters instead mixes two events into one: on the W1-P11
    mouse organoid the T3-T13 progenitor-block track held two daughters from T6, while it
    lived, and the two from its real T14 division, and kept one of each -- so founder 4's
    division, the root of its whole subtree, came out with a single daughter.

    Parameters
    ----------
    tracks_dict : dict[int, list]
        Track ID -> list of Nucleus objects. Modified in-place.
    min_daughter_track_length : int
        Minimum frames a daughter track must span. Default 2.
    max_daughters_per_parent : int
        Maximum daughters per parent. Keep best N by volume. Default 2.
    min_daughter_volume_um3 : float
        Minimum first-frame volume (µm³) for a daughter. Default 0 (no filter).
    drop_daughters_born_early : bool
        In a multi-way split, detach the daughters born on or before the parent's last
        frame before ranking the rest. Default False.

    terminal_merge_candidates : set[int], optional
        Tracks with voxel-overlap evidence of a terminal segmentation merge;
        exempt from short-daughter deletion, not from volume or multiway checks,
        and not when the merge host is the daughter's own sister.
    sister_refusions : dict[int, dict], optional
        Daughter track -> merge evidence (``find_sister_refusions``) that its end fuses
        into its own sister. Such a daughter is detached whatever its length: the mother
        was cut in two for those frames and re-formed.

    Returns
    -------
    dict[str, int]
        Counts of removed/cleaned items.
    """
    stats = {"removed_short": 0, "removed_multiway": 0, "removed_small": 0, "orphaned_refs_cleaned": 0}
    if sister_refusions:
        stats["removed_refused"] = 0
    if drop_daughters_born_early:
        stats["removed_born_early"] = 0

    # Build parent -> daughters index
    parent_to_daughters: dict[int, list[int]] = {}
    for tid, nuclei_list in tracks_dict.items():
        if nuclei_list and nuclei_list[0].parent_id is not None:
            parent_id = nuclei_list[0].parent_id
            parent_to_daughters.setdefault(parent_id, []).append(tid)

    tracks_to_remove: set[int] = set()
    # A daughter still alive in the series' last frame is short because the recording
    # ended, not because it is a transient artifact; its length says nothing. On CTC
    # Fluo-N3DH-SIM+ 02 the one division in the last frame was cut this way.
    last_timepoint = max((n.timepoint for nuclei_list in tracks_dict.values() for n in nuclei_list), default=None)

    # Pass 1: Flag short daughters and small daughters
    for _parent_tid, daughter_tids in parent_to_daughters.items():
        for dtid in daughter_tids:
            if dtid not in tracks_dict:
                continue
            d_track = tracks_dict[dtid]

            # Short daughter (single-frame or below minimum). Merge evidence spares it,
            # unless the merge host is its own sister: then the mother split for a frame
            # and re-formed, and the evidence keeps the observation but not the division.
            sisters = [tracks_dict[s] for s in daughter_tids if s != dtid and s in tracks_dict]
            if (
                len(d_track) < min_daughter_track_length
                and d_track[-1].timepoint != last_timepoint
                and (
                    dtid not in (terminal_merge_candidates or set())
                    or _merges_into_sister(getattr(d_track[-1], "terminal_merge", None), sisters)
                )
            ):
                tracks_to_remove.add(dtid)
                stats["removed_short"] += 1
                continue
            # The same re-formed mother, cut in two for several frames.
            if _merges_into_sister((sister_refusions or {}).get(dtid), sisters):
                tracks_to_remove.add(dtid)
                stats["removed_refused"] += 1
                continue

            # Small daughter volume
            if min_daughter_volume_um3 > 0 and d_track:
                d_vol = getattr(d_track[0], "volume_um3", 0.0)
                if d_vol > 0 and d_vol < min_daughter_volume_um3:
                    tracks_to_remove.add(dtid)
                    stats["removed_small"] += 1

    # Pass 2: Fix multi-way splits (keep best N daughters)
    for parent_tid, daughter_tids in parent_to_daughters.items():
        surviving = [d for d in daughter_tids if d not in tracks_to_remove and d in tracks_dict]
        if len(surviving) <= max_daughters_per_parent:
            continue

        parent_track = tracks_dict.get(parent_tid, [])
        if drop_daughters_born_early and parent_track:
            parent_end = parent_track[-1].timepoint
            early = [d for d in surviving if tracks_dict[d][0].timepoint <= parent_end]
            for dtid in early:
                tracks_to_remove.add(dtid)
                stats["removed_born_early"] += 1
            surviving = [d for d in surviving if d not in early]
            if len(surviving) <= max_daughters_per_parent:
                continue

        # Score daughters: prefer tracks with longer duration and volume closest to parent/2
        ref_vol = parent_track[-1].area if parent_track else 0

        def _make_score(pv):
            def _score(candidate_tid):
                d_track = tracks_dict.get(candidate_tid, [])
                d_len = len(d_track)
                d_vol = d_track[0].area if d_track else 0
                vol_diff = abs(d_vol - pv / 2) if pv > 0 else 0
                return (-d_len, vol_diff)

            return _score

        surviving.sort(key=_make_score(ref_vol))
        to_remove = surviving[max_daughters_per_parent:]
        for dtid in to_remove:
            tracks_to_remove.add(dtid)
            stats["removed_multiway"] += 1

    # Detach rejected daughters: the division link is spurious, the cell is not.
    for dtid in tracks_to_remove:
        for n in tracks_dict.get(dtid, []):
            n.parent_id = None
            for attr in ("parent_object_number", "parent_image_number"):
                if hasattr(n, attr):
                    setattr(n, attr, None)

    # Clean parent children_ids references
    for _tid, nuclei_list in tracks_dict.items():
        for n in nuclei_list:
            if n.children_ids:
                original_len = len(n.children_ids)
                n.children_ids = [c for c in n.children_ids if c in tracks_dict and c not in tracks_to_remove]
                removed = original_len - len(n.children_ids)
                if removed:
                    stats["orphaned_refs_cleaned"] += removed

    return stats
