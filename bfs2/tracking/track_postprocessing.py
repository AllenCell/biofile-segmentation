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

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp

    USE_GPU = True
except ImportError:
    USE_GPU = False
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
            - max_displacement: float
            - mean_displacement: float
            - displacement_cv: float (coefficient of variation)
            - total_displacement: float (start to end)
            - area_mean: float
            - area_cv: float
        """
        results: dict[str, dict] = {}
        all_positions: list[list[float]] = []
        all_areas: list[float] = []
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
            idx = end

        if not all_positions:
            return results

        # Vectorized computation on GPU/CPU
        xp = self.xp
        pos = xp.array(all_positions, dtype=xp.float32)
        areas = xp.array(all_areas, dtype=xp.float32)
        disp = xp.linalg.norm(pos[1:] - pos[:-1], axis=1)

        for tid, start, end, start_tp, track_len in boundaries:
            try:
                tp_pos = pos[start:end]
                tp_areas = areas[start:end]

                if track_len > 1:
                    d = disp[start : end - 1]
                    max_d = float(xp.max(d))
                    mean_d = float(xp.mean(d))
                    std_d = float(xp.std(d))
                    cv_d = (std_d / mean_d) if mean_d > 0 else float("inf")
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


def clean_mitotic_lineages(
    tracks_dict: dict,
    min_daughter_track_length: int = 2,
    max_daughters_per_parent: int = 2,
    min_daughter_volume_um3: float = 0.0,
) -> dict[str, int]:
    """Remove spurious mitotic linkages from tracking results.

    Cleans up three categories of false-positive mitosis:
    1. Single-frame daughter tracks (transient segmentation artifacts)
    2. Multi-way splits (>2 daughters per parent, biology allows only 2)
    3. Daughters below minimum volume threshold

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

    Returns
    -------
    dict[str, int]
        Counts of removed/cleaned items.
    """
    stats = {"removed_short": 0, "removed_multiway": 0, "removed_small": 0, "orphaned_refs_cleaned": 0}

    # Build parent -> daughters index
    parent_to_daughters: dict[int, list[int]] = {}
    for tid, nuclei_list in tracks_dict.items():
        if nuclei_list and nuclei_list[0].parent_id is not None:
            parent_id = nuclei_list[0].parent_id
            parent_to_daughters.setdefault(parent_id, []).append(tid)

    tracks_to_remove: set[int] = set()

    # Pass 1: Flag short daughters and small daughters
    for _parent_tid, daughter_tids in parent_to_daughters.items():
        for dtid in daughter_tids:
            if dtid not in tracks_dict:
                continue
            d_track = tracks_dict[dtid]

            # Short daughter (single-frame or below minimum)
            if len(d_track) < min_daughter_track_length:
                tracks_to_remove.add(dtid)
                stats["removed_short"] += 1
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

        # Score daughters: prefer tracks with longer duration and volume closest to parent/2
        parent_track = tracks_dict.get(parent_tid, [])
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

    # Apply removals
    for dtid in tracks_to_remove:
        if dtid in tracks_dict:
            del tracks_dict[dtid]

    # Clean parent children_ids references
    for _tid, nuclei_list in tracks_dict.items():
        for n in nuclei_list:
            if n.children_ids:
                original_len = len(n.children_ids)
                n.children_ids = [c for c in n.children_ids if c in tracks_dict]
                removed = original_len - len(n.children_ids)
                if removed:
                    stats["orphaned_refs_cleaned"] += removed

    return stats
