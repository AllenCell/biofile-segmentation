"""Auto-tuning system for tracking parameters.

This module provides automatic estimation of tracking parameters from empirical data
without requiring ground truth labels. Uses a two-phase approach:
1. Phase 1 (Static): Estimate from mask properties (~seconds)
2. Phase 2 (Dynamic): Run fast first-pass tracking for motion statistics (~30 seconds)

Classes
-------
AutoTrackingTuner
    Main orchestrator that coordinates parameter estimation.
MaskAnalyzer
    Extracts size/shape statistics from segmentation masks.
FirstPassTracker
    Runs fast preliminary tracking for motion statistics.
TrackQualityAnalyzer
    Computes quality metrics without ground truth.
TuningResult
    Results dataclass with parameters, confidence, and rationale.

Example
-------
>>> from bfs2.tracking.auto_tuner import AutoTrackingTuner
>>> tuner = AutoTrackingTuner(mask_dir="/path/to/masks")
>>> result = tuner.run(profile="auto", run_dynamic=True)
>>> print(result.parameters)
>>> print(result.quality_score)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from .file_utils import MaskStatistics, analyze_mask_population, find_mask_files

logger = logging.getLogger(__name__)


class Confidence(Enum):
    """Confidence level for parameter estimates."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# Tracking parameter values are restricted to JSON-friendly scalars
# (numeric, boolean, or string profile keys). Keeping this narrow makes the
# downstream ``get_params_dict`` -> CSV pipeline statically checked.
ParameterValue = bool | int | float | str


class TrackerStats(TypedDict):
    """Output of ``NucleusTracker.get_tracking_statistics()``."""

    total_tracks: int
    total_nuclei: int
    avg_track_length: float
    timepoints_processed: int


class FrameStats(TypedDict, total=False):
    """Per-frame tracking statistics consumed by ``_analyze_frame_stats``.

    All keys are optional because the producer may omit fields when no
    new/lost events occurred on a frame.
    """

    new_tracks: int
    lost_tracks: int
    matched: int
    new_track_distances: list[float]
    lost_track_distances: list[float]


@dataclass
class ParameterEstimate:
    """Single parameter estimate with confidence and rationale.

    Attributes
    ----------
    name : str
        Parameter name matching tracking parameter names.
    value : ParameterValue
        Estimated value for the parameter.
    confidence : Confidence
        Confidence level (HIGH, MEDIUM, LOW).
    rationale : str
        Human-readable explanation of how the value was estimated.
    source : str
        Source of estimate: "static" (from masks) or "dynamic" (from tracking).
    """

    name: str
    value: ParameterValue
    confidence: Confidence = Confidence.MEDIUM
    rationale: str = ""
    source: str = "static"


@dataclass
class TrackQualityMetrics:
    """Quality metrics computed without ground truth.

    These metrics indicate tracking quality based on internal consistency
    and expected biological behavior.

    Attributes
    ----------
    track_continuity : float
        Fraction of tracks without gaps (0-1).
    linked_fraction : float
        Fraction of objects successfully linked frame-to-frame (0-1).
    long_track_fraction : float
        Fraction of tracks longer than 10 frames (0-1).
    area_stability : float
        1 - median(area_cv) across tracks; higher = more stable sizes (0-1).
    displacement_consistency : float
        1 - CV of per-frame displacements; higher = more consistent motion (0-1).
    match_rate : float
        Objects matched / total objects (0-1).
    new_track_rate : float
        New tracks per frame / objects per frame (lower = better).
    lost_track_rate : float
        Lost tracks per frame / objects per frame (lower = better).
    """

    track_continuity: float = 0.0
    linked_fraction: float = 0.0
    long_track_fraction: float = 0.0
    area_stability: float = 0.0
    displacement_consistency: float = 0.0
    match_rate: float = 0.0
    new_track_rate: float = 0.0
    lost_track_rate: float = 0.0


@dataclass
class MotionStatistics:
    """Motion statistics from first-pass tracking.

    Attributes
    ----------
    median_displacement : float
        Median frame-to-frame displacement in pixels.
    mean_displacement : float
        Mean frame-to-frame displacement.
    std_displacement : float
        Standard deviation of displacements.
    displacement_cv : float
        Coefficient of variation of displacements.
    percentile_95_displacement : float
        95th percentile displacement.
    percentile_99_displacement : float
        99th percentile displacement.
    median_z_displacement : float
        Median Z displacement (absolute).
    percentile_99_z_displacement : float
        99th percentile Z displacement.
    has_directional_motion : bool
        Whether cells show consistent directional movement.
    mean_velocity_magnitude : float
        Mean velocity magnitude.
    """

    median_displacement: float = 0.0
    mean_displacement: float = 0.0
    std_displacement: float = 0.0
    displacement_cv: float = 0.0
    percentile_95_displacement: float = 0.0
    percentile_99_displacement: float = 0.0
    median_z_displacement: float = 0.0
    percentile_99_z_displacement: float = 0.0
    has_directional_motion: bool = False
    mean_velocity_magnitude: float = 0.0


@dataclass
class TuningResult:
    """Complete results from auto-tuning.

    Attributes
    ----------
    parameters : dict[str, ParameterEstimate]
        Dictionary of parameter estimates by name.
    mask_stats : MaskStatistics
        Statistics from mask analysis.
    motion_stats : MotionStatistics | None
        Motion statistics from first-pass tracking (if dynamic tuning ran).
    quality_metrics : TrackQualityMetrics | None
        Quality metrics from validation (if dynamic tuning ran).
    quality_score : float
        Composite quality score (0-1, higher = better).
    detected_profile : str
        Auto-detected data profile name.
    profile_confidence : Confidence
        Confidence in profile detection.
    processing_time_seconds : float
        Total processing time.
    warnings : list[str]
        Any warnings encountered during tuning.
    """

    parameters: dict[str, ParameterEstimate] = field(default_factory=dict)
    mask_stats: MaskStatistics = field(default_factory=MaskStatistics)
    motion_stats: MotionStatistics | None = None
    quality_metrics: TrackQualityMetrics | None = None
    quality_score: float = 0.0
    detected_profile: str = "auto"
    profile_confidence: Confidence = Confidence.MEDIUM
    processing_time_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def get_params_dict(self) -> dict[str, ParameterValue]:
        """Get parameters as a simple dict for applying to tracking."""
        return {name: est.value for name, est in self.parameters.items()}

    def get_high_confidence_params(self) -> dict[str, ParameterValue]:
        """Get only high-confidence parameters."""
        return {name: est.value for name, est in self.parameters.items() if est.confidence == Confidence.HIGH}


# =============================================================================
# Profile Definitions
# =============================================================================


class _ProfileEntry(TypedDict):
    """One tracking profile: a human-readable description and its overrides.

    A TypedDict, not ``dict[str, str | dict[str, ParameterValue]]``: that union
    made ``TRACKING_PROFILES[p]["settings"]`` a ``str | dict``, so every caller
    that iterated it was told ``.items()`` might not exist. All nine profiles
    carry exactly these two keys.
    """

    description: str
    settings: dict[str, ParameterValue]


TRACKING_PROFILES: dict[str, _ProfileEntry] = {
    "auto": {
        "description": "Auto-detect from data characteristics",
        "settings": {},  # Filled by auto-detection
    },
    "slow_moving": {
        "description": "Adherent cells, organoids, slow-migrating cells",
        "settings": {
            "track_max_jump_factor": 1.5,
            "track_dist_weight_in_cost": 0.03,
            "track_size_weight": 0.8,
        },
    },
    "fast_moving": {
        "description": "Suspension cells, rapidly migrating cells",
        "settings": {
            "track_max_jump_factor": 2.5,
            "track_dist_weight_in_cost": 0.10,
            "track_size_weight": 0.3,
        },
    },
    "dividing": {
        "description": "Proliferating cell populations",
        "settings": {
            "track_allow_division": True,
            "track_max_jump_factor": 2.0,
        },
    },
    "non_dividing": {
        "description": "Neurons, differentiated cells, non-proliferating",
        "settings": {
            "track_allow_division": False,
            "track_max_jump_factor": 1.5,
            "track_size_weight": 0.8,  # Size should be stable
        },
    },
    "dense": {
        "description": "High cell density, crowded fields",
        "settings": {
            "track_max_jump_factor": 1.2,
            "track_dist_weight_in_cost": 0.05,  # Prefer nearby matches
        },
    },
    "sparse": {
        "description": "Low cell density, isolated cells",
        "settings": {
            "track_max_jump_factor": 2.5,
            "track_dist_weight_in_cost": 0.03,
        },
    },
    "lattice": {
        "description": "Lattice lightsheet 3D, ~5-min interval, isotropic-after-deskew, oversampled Z (voxel_z ~0.14 um)",
        # The COMPLETE Figure 5 lattice configuration: every tracking value that run used
        # and the registry does not. Registry + these + the dataset's own rows (voxel
        # sizes, image folders, beads) rebuilds that run's TrackingRequest field for field
        # (test_the_lattice_profile_rebuilds_the_figure_5_request), so reproducing it no
        # longer leans on adapter/dataclass fallbacks -- which is where five of these
        # values came from until the fallbacks were aligned to the registry. Only values
        # that differ from the registry belong here; the registry itself stays the CTC
        # configuration (Fig 5 CTC panel, 38 sequences).
        #
        # Beads are NOT here: whether a sample carries fiducial beads is a property of the
        # dataset, so track_bead_filter / track_bead_min_intensity belong to the project
        # (the AICS61 recipe sets them on, 48000).
        #
        # Figure 5 run (AICS61 H2B, T100-299, 0.145 um isotropic, 5.16 min cadence):
        # 105/106 confirmed divisions, 17/17 tracking cases, 60/61 false divisions avoided.
        "settings": {
            # Radius in micrometres. Measured one factor at a time (divisions called):
            #   9.5 um -> 104   25 um -> 238   34 um -> 236   80 um -> 138
            # and below it real parent->daughter links break (7 um -> 57, 6 um -> 11),
            # so 9.5 um is an optimum bracketed on both sides.
            "track_physical_units": True,
            "track_search_radius_um": 9.5,
            # Gates on the ~150-nucleus, 0.145 um field: a 10 um z step and a 1.8x jump.
            "track_max_jump_factor": 1.8,
            "track_max_z_step": 10.0,
            "track_min_overlap_fraction": 0.05,
            # Cost weights. dist_weight 0.10 measured 82 divisions against 104 at 0.03.
            "track_dist_weight_in_cost": 0.03,
            "track_size_weight": 0.5,
            # Gap closing over the frames a mitotic figure goes missing in, and no
            # tracks shorter than 3 frames or more than 20% gap.
            "track_min_length": 3,
            "track_max_gap": 6,
            "track_max_gap_frac": 0.2,
            # The corrective passes and post-tracking repairs the figure ran with.
            "track_fragment_rejoin": True,
            "track_merge_split": True,
            "track_merge_continuations": True,
            "track_division_recovery": True,
            "track_output_format": "parquet",
        },
    },
    "mouse_organoid": {
        "description": "Mouse intestinal organoid H2B light-sheet, ~10 min interval, 2 um z steps",
        # The validated configuration of the W1-P11 roi00 organoid series (Liberali lab), scored
        # against a hand-verified T7-400 lineage: every value that run used and the registry does
        # not, plus the mitotic resplit. Applied only when chosen (track_profile =
        # mouse_organoid, or 'Apply Preset Only' on the Track page), never detected.
        "settings": {
            "track_fragment_correction": True,
            # Fragment limits sized to these nuclei, not the registry's (600 / 1600 um^3, made for
            # ~800 um^3 human nuclei). Established tracks here run 205 um^3 (5th percentile) to 323
            # (median), so a 600 um^3 "piece" admitted whole nuclei and a 1600 union let two of them
            # be glued into one (Liberali series T137, T138, T300). A piece stays below the smallest
            # interphase nucleus; piece + parent below ~1.5x the median nucleus.
            "track_fragment_max_um3": 150,
            "track_fragment_union_max_um3": 500,
            "track_fragment_rejoin": True,
            "track_link_model": "none",
            "track_merge_split": True,
            "track_max_z_step": 10.0,
            "track_mitosis_cost_threshold": 0.9,
            "track_daughter_max_distance_factor": 3.0,
            "track_min_volume_um3": 100,
            "track_merge_continuations": True,
            "track_division_recovery": True,
            # The continuation merge and the T1-T6 block leave mothers holding daughters from
            # two events here; see clean_mitotic_lineages(drop_daughters_born_early=...).
            "track_division_birth_order": True,
            # Cellpose hands a mitotic nucleus's condensed chromatin to its interphase
            # neighbour on this data; see bfs2.tracking.mitotic_resplit.
            "track_mitotic_resplit": True,
        },
    },
    "mouse_organoid_mitotic": {
        "description": "Mouse organoid masks made with the mitotic mask correction (seg_mitotic_correction)",
        # The same series segmented by the v5 fine-tune with seg_mitotic_correction, scored against
        # the hand-made gold divisions (T13-T400) and a curated T7-T300 lineage corrected by
        # review: 21/26 divisions found with 7 false (T13-T272) and 14/15 with 8 false held
        # out (T273-T400), founder lineage 21/27 at T300 (the mouse_organoid profile on these
        # masks: 14/15 with 29 false, 7/27). A one-factor sweep of 28 tracking settings around
        # it found none better on all three. The resplit and the fragment rejoin are off: the
        # mask correction already does their work, and the rejoin adds false divisions here.
        # Chosen only (never detected), like mouse_organoid; for its masks, not stock Cellpose.
        "settings": {
            # Measured values: Auto-Tune's estimates must not replace them (see _merge_profile).
            "_validated": True,
            "track_fragment_correction": True,
            # Named although they are the defaults, so choosing this preset after mouse_organoid
            # on the Track page turns them back off.
            "track_fragment_rejoin": False,
            "track_mitotic_resplit": False,
            "track_fragment_max_um3": 150.0,
            "track_fragment_union_max_um3": 500.0,
            "track_link_model": "none",
            "track_merge_split": True,
            # The validated run's merge split seeded from the next frame and cut cleanly, and it
            # wrote the corrected masks (segmented/<folder>_corrected) used for review and retraining.
            "track_merge_split_next_frame": True,
            "track_merge_split_clean_cut": True,
            "track_write_corrected_masks": True,
            # A newborn daughter fused into a neighbour is split out of it backward (gold T13-T272 20/26 with
            # 8 false -> 21/26 with 7 false; held out unchanged at 14/15 with 8 false).
            "track_merge_split_backward": True,
            "track_max_z_step": 10.0,
            "track_mitosis_cost_threshold": 0.9,
            "track_daughter_max_distance_factor": 3.0,
            "track_dist_weight_in_cost": 0.4,
            "track_size_weight": 0.15,
            "track_min_volume_um3": 100,
            "track_merge_continuations": True,
            "track_division_recovery": True,
            "track_division_birth_order": True,
            "track_sister_refusion_max_frames": 10,
            "track_reclaim_stolen_daughters": True,
            # The mother's drop a frame off her daughter's birth (gold T13-T272 21/27 found with 7
            # false -> 24/27 with 5: T217, T218, T229; held out 14/15 with 8 false -> 14/15 with 9).
            "track_reclaim_lag_frames": 1,
            "track_merge_hidden_max_frames": 10,
            "track_merge_hidden_newborn_daughters": True,
        },
    },
    "spinning_disk": {
        "description": "Spinning-disk confocal 3D, thicker Z slices, typical 2-5 min interval",
        "settings": {
            "track_max_jump_factor": 1.8,
            "track_dist_weight_in_cost": 0.05,
            "track_max_z_step": 3.0,
            "track_size_weight": 0.5,
            "track_global_window": 5,
            "track_min_overlap_fraction": 0.05,
            "track_split_on_outlier_step": True,
            "track_outlier_k_sigma": 3.0,
        },
    },
}


# =============================================================================
# MaskAnalyzer
# =============================================================================


class MaskAnalyzer:
    """Analyzes segmentation masks to extract statistics for parameter estimation.

    This class wraps the analyze_mask_population function and provides
    additional parameter estimation logic.

    Parameters
    ----------
    mask_files : list[str]
        List of mask file paths.
    anisotropy_ratio : float | None
        Z/XY anisotropy ratio. If None, will be estimated.
    sample_size : int
        Number of files to sample for analysis.
    """

    def __init__(
        self,
        mask_files: list[str],
        anisotropy_ratio: float | None = None,
        sample_size: int = 10,
    ):
        self.mask_files = mask_files
        self.anisotropy_ratio = anisotropy_ratio
        self.sample_size = sample_size
        self._stats: MaskStatistics | None = None

    def analyze(self) -> MaskStatistics:
        """Run mask analysis and return statistics."""
        if self._stats is None:
            self._stats = analyze_mask_population(
                self.mask_files,
                sample_size=self.sample_size,
                anisotropy_ratio=self.anisotropy_ratio,
            )
        return self._stats

    def estimate_static_parameters(self) -> list[ParameterEstimate]:
        """Estimate parameters from mask statistics alone.

        Returns
        -------
        list[ParameterEstimate]
            List of parameter estimates from static analysis.
        """
        stats = self.analyze()
        estimates = []

        # Search radius: 2.5 × effective diameter
        search_radius = stats.recommended_search_radius
        estimates.append(
            ParameterEstimate(
                name="track_search_radius",
                value=round(search_radius, 1),
                confidence=Confidence.HIGH,
                rationale=f"2.5 × effective diameter ({stats.effective_3d_diameter:.1f}px)",
                source="static",
            )
        )

        # Max gap distance: 2 × search radius
        max_gap_dist = stats.recommended_max_gap_distance
        estimates.append(
            ParameterEstimate(
                name="track_max_gap_dist",
                value=round(max_gap_dist, 1),
                confidence=Confidence.HIGH,
                rationale=f"2.0 × search radius ({search_radius:.1f}px)",
                source="static",
            )
        )

        # Density-based adjustments
        if stats.median_spacing > 0 and stats.effective_3d_diameter > 0:
            spacing_to_diameter = stats.median_spacing / stats.effective_3d_diameter
            if spacing_to_diameter < 2.0:
                # Dense: reduce search radius factor
                estimates.append(
                    ParameterEstimate(
                        name="_density_profile",
                        value="dense",
                        confidence=Confidence.MEDIUM,
                        rationale=f"Spacing/diameter ratio = {spacing_to_diameter:.2f} < 2.0",
                        source="static",
                    )
                )
            elif spacing_to_diameter > 5.0:
                # Sparse
                estimates.append(
                    ParameterEstimate(
                        name="_density_profile",
                        value="sparse",
                        confidence=Confidence.MEDIUM,
                        rationale=f"Spacing/diameter ratio = {spacing_to_diameter:.2f} > 5.0",
                        source="static",
                    )
                )

        return estimates


# =============================================================================
# FirstPassTracker
# =============================================================================


class FirstPassTracker:
    """Runs fast preliminary tracking to gather motion statistics.

    Uses simplified tracking (no gap closing, no division detection) on a
    subset of frames to quickly estimate motion characteristics.

    Parameters
    ----------
    mask_files : list[str]
        List of mask file paths sorted by timepoint.
    sample_fraction : float
        Fraction of frames to use (0.15 = 15%).
    anisotropy_ratio : float | None
        Z/XY anisotropy ratio for 3D distance calculations.
    """

    def __init__(
        self,
        mask_files: list[str],
        sample_fraction: float = 0.15,
        anisotropy_ratio: float | None = None,
    ):
        self.mask_files = mask_files
        self.sample_fraction = sample_fraction
        self.anisotropy_ratio = anisotropy_ratio or 1.0
        self._motion_stats: MotionStatistics | None = None
        self._track_lengths: list[int] = []
        self._area_cvs: list[float] = []
        self._gap_fractions: list[float] = []
        self._total_displacements: list[float] = []
        # S13: actual number of sampled timepoints processed by run(); used by
        # the tuner instead of an estimated sample count.
        self._timepoints_processed: int = 0

    def run(self, search_radius: float = 50.0) -> MotionStatistics:
        """Run first-pass tracking and compute motion statistics.

        Parameters
        ----------
        search_radius : float
            Initial search radius estimate (from static analysis).

        Returns
        -------
        MotionStatistics
            Motion statistics from the tracking pass.
        """
        if self._motion_stats is not None:
            return self._motion_stats

        # Import tracking components
        try:
            from .file_utils import load_single_mask
            from .nucleus_tracker import NucleusTracker, extract_nuclei_from_mask
        except ImportError as e:
            logger.warning(f"Could not import tracking components: {e}")
            return MotionStatistics()

        # Sample frames
        n_files = len(self.mask_files)
        n_sample = max(10, int(n_files * self.sample_fraction))
        if n_sample >= n_files:
            sample_indices = list(range(n_files))
        else:
            # Take every Nth frame
            step = n_files // n_sample
            sample_indices = list(range(0, n_files, step))[:n_sample]

        self._timepoints_processed = len(sample_indices)
        logger.info(f"First-pass tracking: using {len(sample_indices)}/{n_files} frames")

        # Initialize tracker with minimal settings
        tracker = NucleusTracker(
            search_radius=search_radius,
            enable_mitosis=False,  # Disable for speed
            enable_gap_closing=False,  # Disable for speed
            max_gap_length=0,
            matcher="overlap",
            global_window=0,
            max_jump_factor=3.0,  # Permissive for estimation
            z_scale=self.anisotropy_ratio,
        )

        # Collect displacements
        displacements = []
        z_displacements = []
        prev_centroids: dict[int, tuple] = {}

        for idx in sample_indices:
            try:
                file_path = self.mask_files[idx]
                mask = load_single_mask(file_path)
                if mask is None:
                    continue

                # T7: use the actual sampled frame index as the timepoint, not
                # the loop counter. The loop counter mislabeled sampled frames
                # as consecutive (0,1,2,...) when frames are sub-sampled.
                nuclei = extract_nuclei_from_mask(mask, timepoint=idx)
                tracker.add_timepoint(idx, nuclei, mask)
                tracker.track_timepoint(idx)

                # Calculate displacements for tracked nuclei
                current_centroids = {n.track_id: n.centroid for n in nuclei if n.track_id is not None}

                for track_id, centroid in current_centroids.items():
                    if track_id in prev_centroids:
                        prev = prev_centroids[track_id]
                        # 3D distance with anisotropy correction
                        dz = (centroid[0] - prev[0]) * self.anisotropy_ratio
                        dy = centroid[1] - prev[1]
                        dx = centroid[2] - prev[2]
                        dist = np.sqrt(dz**2 + dy**2 + dx**2)
                        displacements.append(dist)
                        # S12: report the anisotropy-scaled Z displacement so the
                        # derived max_z_step / jump factors match the scaled
                        # metric used by the tracker (raw |Δz| under-counted Z).
                        z_displacements.append(abs(dz))

                prev_centroids = current_centroids
                del mask

            except Exception as e:
                logger.debug(f"Error processing frame {idx}: {e}")
                continue

        # Collect track statistics for quality estimation BEFORE computing motion stats
        # This ensures we have track data even if displacements are empty
        logger.info(f"First-pass tracking: {len(tracker.tracks)} tracks created")

        for _track_id, track_nuclei in tracker.tracks.items():
            track_len = len(track_nuclei)
            self._track_lengths.append(track_len)
            if track_len > 1:
                areas = [n.area for n in track_nuclei]
                mean_area = np.mean(areas)
                area_cv = np.std(areas) / mean_area if mean_area > 0 else 0.0
                self._area_cvs.append(area_cv)

                # Calculate total displacement (S12: weight Z by anisotropy so
                # the metric matches the tracker's scaled distance). Centroids
                # are ordered (z, y, x).
                first = track_nuclei[0].centroid
                last = track_nuclei[-1].centroid
                axis_weights = (self.anisotropy_ratio, 1.0, 1.0)
                total_disp = np.sqrt(
                    sum((w * (a - b)) ** 2 for w, a, b in zip(axis_weights, first, last, strict=False))
                )
                self._total_displacements.append(total_disp)

        logger.info(
            f"Track statistics: {len(self._track_lengths)} tracks, "
            f"{len(self._area_cvs)} with area CV, "
            f"{len(self._total_displacements)} with displacement"
        )

        # Compute motion statistics
        if not displacements:
            logger.warning("No frame-to-frame displacements collected (tracks may be too short)")
            # Still create motion stats with zeros
            self._motion_stats = MotionStatistics()
            return self._motion_stats

        displacements = np.array(displacements)
        z_displacements = np.array(z_displacements)

        median_disp = float(np.median(displacements))
        mean_disp = float(np.mean(displacements))
        std_disp = float(np.std(displacements))
        cv_disp = std_disp / mean_disp if mean_disp > 0 else 0.0

        # Heuristic: low CV of displacement implies consistent (directional) motion.
        has_directional = cv_disp < 0.5

        self._motion_stats = MotionStatistics(
            median_displacement=median_disp,
            mean_displacement=mean_disp,
            std_displacement=std_disp,
            displacement_cv=cv_disp,
            percentile_95_displacement=float(np.percentile(displacements, 95)),
            percentile_99_displacement=float(np.percentile(displacements, 99)),
            median_z_displacement=float(np.median(z_displacements)) if len(z_displacements) > 0 else 0.0,
            percentile_99_z_displacement=float(np.percentile(z_displacements, 99)) if len(z_displacements) > 0 else 0.0,
            has_directional_motion=has_directional,
            mean_velocity_magnitude=mean_disp,
        )

        logger.info(
            f"First-pass motion stats: median_disp={median_disp:.2f}px, CV={cv_disp:.2f}, "
            f"{len(displacements)} displacement measurements"
        )
        return self._motion_stats

    def estimate_motion_parameters(self, mask_stats: MaskStatistics) -> list[ParameterEstimate]:
        """Estimate parameters from motion statistics.

        Parameters
        ----------
        mask_stats : MaskStatistics
            Static mask statistics for reference.

        Returns
        -------
        list[ParameterEstimate]
            List of motion-based parameter estimates.
        """
        motion = self._motion_stats
        if motion is None:
            return []

        estimates = []
        avg_diameter = mask_stats.effective_3d_diameter

        # max_jump_factor: 95th percentile displacement / avg_diameter, clamped [1.2, 3.0]
        if avg_diameter > 0 and motion.percentile_95_displacement > 0:
            jump_factor = motion.percentile_95_displacement / avg_diameter
            jump_factor = max(1.2, min(3.0, jump_factor))
            estimates.append(
                ParameterEstimate(
                    name="track_max_jump_factor",
                    value=round(jump_factor, 2),
                    confidence=Confidence.HIGH,
                    rationale=f"95th percentile displacement / diameter = {jump_factor:.2f}",
                    source="dynamic",
                )
            )

        # max_z_step: 99th percentile Z displacement + 1
        if motion.percentile_99_z_displacement > 0:
            max_z = int(motion.percentile_99_z_displacement + 1)
            max_z = max(2, min(20, max_z))
            estimates.append(
                ParameterEstimate(
                    name="track_max_z_step",
                    value=max_z,
                    confidence=Confidence.HIGH,
                    rationale=f"99th percentile Z displacement ({motion.percentile_99_z_displacement:.1f}) + 1",
                    source="dynamic",
                )
            )

        # Distance weight in overlap cost: (1 - IoU) + dist_weight * (d / R)
        # The IoU term produces values ~0.2-0.5, so dist_weight should be small
        # to keep distance as a tiebreaker rather than the dominant cost.
        if motion.displacement_cv < 0.3:
            overlap_dist_weight = 0.03
            confidence = Confidence.HIGH
            rationale = "Low displacement CV - consistent motion, distance as tiebreaker"
        elif motion.displacement_cv < 0.6:
            overlap_dist_weight = 0.05
            confidence = Confidence.MEDIUM
            rationale = "Moderate displacement CV - balanced distance weighting"
        else:
            overlap_dist_weight = 0.10
            confidence = Confidence.MEDIUM
            rationale = "High displacement CV - distance matters more"

        estimates.append(
            ParameterEstimate(
                name="track_dist_weight_in_cost",
                value=overlap_dist_weight,
                confidence=confidence,
                rationale=f"Overlap cost distance term (CV={motion.displacement_cv:.2f}). {rationale}",
                source="dynamic",
            )
        )

        # Motion prediction weight: enabled for directional, persistent motion
        if motion.has_directional_motion and motion.displacement_cv < 0.5:
            mw = 0.15
            mw_confidence = Confidence.MEDIUM
            mw_rationale = (
                "Directional motion detected with low variability — motion prediction helps distinguish crossing tracks"
            )
        elif motion.has_directional_motion:
            mw = 0.10
            mw_confidence = Confidence.LOW
            mw_rationale = "Directional motion detected but variable — light motion prediction as tiebreaker"
        else:
            mw = 0.0
            mw_confidence = Confidence.HIGH
            mw_rationale = "No directional motion — prediction disabled (harmful for Brownian motion)"

        estimates.append(
            ParameterEstimate(
                name="track_motion_weight",
                value=mw,
                confidence=mw_confidence,
                rationale=mw_rationale,
                source="dynamic",
            )
        )

        # Track quality thresholds from collected statistics
        if self._track_lengths:
            # min_track_length: 10th percentile of track lengths, minimum 2
            min_len = max(2, int(np.percentile(self._track_lengths, 10)))
            estimates.append(
                ParameterEstimate(
                    name="track_min_length",
                    value=min_len,
                    confidence=Confidence.MEDIUM,
                    rationale=f"10th percentile of track lengths = {min_len}",
                    source="dynamic",
                )
            )

        if self._area_cvs:
            # Estimate max_gap_frac from area CV (higher area variability suggests more gaps)
            max_area_cv = float(np.percentile(self._area_cvs, 90))
            max_gap_frac = min(0.4, max(0.1, max_area_cv * 0.5))
            estimates.append(
                ParameterEstimate(
                    name="track_max_gap_frac",
                    value=round(max_gap_frac, 2),
                    confidence=Confidence.LOW,
                    rationale=f"Based on area CV (90th percentile = {max_area_cv:.2f})",
                    source="dynamic",
                )
            )

        if self._total_displacements:
            # min_displacement: 5th percentile total displacement (for filtering stationary debris)
            min_disp = float(np.percentile(self._total_displacements, 5))
            if min_disp > 5.0:  # Only set if meaningful
                estimates.append(
                    ParameterEstimate(
                        name="track_min_displacement",
                        value=round(min_disp, 1),
                        confidence=Confidence.LOW,
                        rationale=f"5th percentile total displacement = {min_disp:.1f}px",
                        source="dynamic",
                    )
                )

        return estimates


# =============================================================================
# TrackQualityAnalyzer
# =============================================================================


class TrackQualityAnalyzer:
    """Computes tracking quality metrics without ground truth.

    Attributes
    ----------
    metrics : TrackQualityMetrics
        Computed quality metrics.
    """

    def __init__(self):
        self.metrics = TrackQualityMetrics()

    def compute_quality_score(
        self,
        tracker_stats: TrackerStats,
        motion_stats: MotionStatistics | None = None,
        track_lengths: list[int] | None = None,
        area_cvs: list[float] | None = None,
    ) -> float:
        """Compute composite quality score from tracking results.

        Parameters
        ----------
        tracker_stats : dict
            Statistics from NucleusTracker.get_tracking_statistics().
        motion_stats : MotionStatistics | None
            Motion statistics from first-pass tracking.
        track_lengths : list[int] | None
            List of track lengths.
        area_cvs : list[float] | None
            List of area CVs per track.

        Returns
        -------
        float
            Composite quality score (0-1, higher = better).
        """
        total_tracks = tracker_stats.get("total_tracks", 0)
        total_nuclei = tracker_stats.get("total_nuclei", 0)
        avg_track_length = tracker_stats.get("avg_track_length", 0)
        timepoints = tracker_stats.get("timepoints_processed", 1)

        logger.debug(
            f"Quality calc: tracks={total_tracks}, nuclei={total_nuclei}, "
            f"avg_len={avg_track_length:.1f}, timepoints={timepoints}"
        )

        # Handle edge case: no tracking data
        if total_tracks == 0:
            logger.warning("No tracks found - quality metrics will be 0")
            return 0.0

        # Track continuity: fraction of tracks without gaps (estimate)
        # Use avg_track_length / timepoints as proxy
        # Higher is better (tracks span more of the time series)
        continuity = min(1.0, avg_track_length / max(1, timepoints))
        self.metrics.track_continuity = continuity

        # Linked fraction: how well are objects linked across frames
        # total_nuclei = sum of all track lengths
        # If all tracks span all timepoints: total_nuclei = total_tracks * timepoints
        expected_nuclei = total_tracks * timepoints
        linked_frac = min(1.0, total_nuclei / max(1, expected_nuclei))
        self.metrics.linked_fraction = linked_frac

        # Long track fraction: what fraction of tracks are "long" (>= threshold)
        # For first-pass with limited frames, use a lower threshold
        long_threshold = max(3, min(10, timepoints // 2))  # Adaptive threshold
        if track_lengths and len(track_lengths) > 0:
            long_tracks = sum(1 for track_len in track_lengths if track_len >= long_threshold)
            long_frac = long_tracks / len(track_lengths)
        else:
            long_frac = min(1.0, avg_track_length / long_threshold)
        self.metrics.long_track_fraction = long_frac

        # Area stability: 1 - median(area_cv)
        # Lower area CV = more stable = better
        if area_cvs and len(area_cvs) > 0:
            median_cv = float(np.median(area_cvs))
            area_stability = max(0.0, 1.0 - median_cv)
        else:
            area_stability = 0.5  # Neutral if unknown
        self.metrics.area_stability = area_stability

        # Displacement consistency: 1 - displacement_cv
        # Lower displacement CV = more consistent motion = often better
        if motion_stats and motion_stats.displacement_cv > 0:
            # Cap CV at 2.0 to avoid negative scores
            capped_cv = min(2.0, motion_stats.displacement_cv)
            disp_consistency = max(0.0, 1.0 - capped_cv / 2.0)
        else:
            disp_consistency = 0.5
        self.metrics.displacement_consistency = disp_consistency

        # Match rate (estimate from linked fraction)
        match_rate = linked_frac
        self.metrics.match_rate = match_rate

        # New/lost track rates (lower = better)
        # Estimate from track length distribution
        if track_lengths and len(track_lengths) > 0 and timepoints > 1:
            short_tracks = sum(1 for track_len in track_lengths if track_len < 3)
            new_track_rate = short_tracks / len(track_lengths)
            lost_track_rate = new_track_rate  # Symmetric estimate
        else:
            # Fallback estimate
            new_track_rate = max(0.0, 1.0 - continuity)
            lost_track_rate = new_track_rate
        self.metrics.new_track_rate = new_track_rate
        self.metrics.lost_track_rate = lost_track_rate

        logger.debug(
            f"Quality components: cont={continuity:.2f}, linked={linked_frac:.2f}, "
            f"long={long_frac:.2f}, area_stab={area_stability:.2f}, "
            f"disp_cons={disp_consistency:.2f}"
        )

        # Composite score with weights from plan
        score = (
            0.30 * continuity
            + 0.25 * linked_frac
            + 0.20 * long_frac
            + 0.10 * area_stability
            + 0.05 * disp_consistency
            + 0.10 * match_rate
            - 0.5 * (new_track_rate + lost_track_rate)
        )

        return max(0.0, min(1.0, score))


# =============================================================================
# AutoTrackingTuner
# =============================================================================


def _merge_profile(parameters: dict[str, ParameterEstimate], profile: str) -> None:
    """Add a profile's settings to Auto-Tune's estimates.

    An estimate from the data normally wins over the profile. A profile marked ``_validated``
    holds values measured against ground truth for its data, so they replace the estimates.
    """
    settings = TRACKING_PROFILES[profile]["settings"]
    validated = bool(settings.get("_validated"))
    for param_name, value in settings.items():
        if param_name.startswith("_"):
            continue  # Skip internal settings
        if validated or param_name not in parameters:
            parameters[param_name] = ParameterEstimate(
                name=param_name,
                value=value,
                confidence=Confidence.HIGH if validated else Confidence.MEDIUM,
                rationale=f"From '{profile}' profile" + (" (validated values)" if validated else ""),
                source="profile",
            )


class AutoTrackingTuner:
    """Main orchestrator for automatic tracking parameter estimation.

    Coordinates mask analysis, first-pass tracking, and parameter estimation
    to automatically determine optimal tracking parameters.

    Parameters
    ----------
    mask_dir : Path | str
        Directory containing segmentation mask files.
    anisotropy_ratio : float | None
        Z/XY anisotropy ratio. If None, will be estimated.
    channel_filter : int | None
        Channel filter for mask files.

    Example
    -------
    >>> tuner = AutoTrackingTuner(mask_dir="segmented/masks")
    >>> result = tuner.run(profile="auto", run_dynamic=True)
    >>> params = result.get_params_dict()
    >>> print(f"Search radius: {params['track_search_radius']:.1f}px")
    """

    def __init__(
        self,
        mask_dir: Path | str,
        anisotropy_ratio: float | None = None,
        channel_filter: int | None = None,
    ):
        self.mask_dir = Path(mask_dir)
        self.anisotropy_ratio = anisotropy_ratio
        self.channel_filter = channel_filter
        self._mask_files: list[str] | None = None

    def _find_mask_files(self) -> list[str]:
        """Find and cache mask files."""
        if self._mask_files is None:
            mask_paths = find_mask_files(
                self.mask_dir,
                channel_filter=self.channel_filter,
            )
            self._mask_files = sorted([str(p) for p in mask_paths])
        return self._mask_files

    def run(
        self,
        profile: str = "auto",
        run_dynamic: bool = True,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> TuningResult:
        """Run auto-tuning to estimate tracking parameters.

        Parameters
        ----------
        profile : str
            Profile name: "auto", "slow_moving", "fast_moving", "dividing",
            "non_dividing", "dense", "sparse".
        run_dynamic : bool
            Whether to run dynamic (first-pass tracking) analysis.
        progress_callback : callable | None
            Progress callback: callback(current, total, message).

        Returns
        -------
        TuningResult
            Complete tuning results with parameters and quality metrics.
        """
        import time

        start_time = time.time()

        result = TuningResult()
        result.detected_profile = profile

        # Find mask files
        mask_files = self._find_mask_files()
        if not mask_files:
            result.warnings.append("No mask files found")
            return result

        # Phase 1: Static analysis
        if progress_callback:
            progress_callback(1, 3, "Analyzing mask statistics...")

        analyzer = MaskAnalyzer(
            mask_files,
            anisotropy_ratio=self.anisotropy_ratio,
            sample_size=10,
        )
        mask_stats = analyzer.analyze()
        result.mask_stats = mask_stats

        # Get static parameter estimates
        static_estimates = analyzer.estimate_static_parameters()
        for est in static_estimates:
            result.parameters[est.name] = est

        # Phase 2: Dynamic analysis (first-pass tracking)
        motion_stats = None
        motion_estimates = []

        if run_dynamic and len(mask_files) >= 5:
            if progress_callback:
                progress_callback(2, 3, "Running first-pass tracking...")

            search_radius = mask_stats.recommended_search_radius
            first_pass = FirstPassTracker(
                mask_files,
                sample_fraction=0.15,
                anisotropy_ratio=self.anisotropy_ratio,
            )
            motion_stats = first_pass.run(search_radius=search_radius)
            result.motion_stats = motion_stats

            motion_estimates = first_pass.estimate_motion_parameters(mask_stats)
            for est in motion_estimates:
                result.parameters[est.name] = est

            # Compute quality score
            quality_analyzer = TrackQualityAnalyzer()
            # Use first-pass tracker stats as proxy
            # TrackerStats, and avg_track_length coerced: np.mean returns a numpy
            # scalar, which is not the float the TypedDict declares.
            tracker_stats: TrackerStats = {
                "total_tracks": len(first_pass._track_lengths),
                "total_nuclei": sum(first_pass._track_lengths),
                "avg_track_length": float(np.mean(first_pass._track_lengths)) if first_pass._track_lengths else 0.0,
                # S13: use the actual number of sampled frames processed rather
                # than an estimate from sample_fraction (which under/over-counts).
                "timepoints_processed": first_pass._timepoints_processed,
            }
            result.quality_score = quality_analyzer.compute_quality_score(
                tracker_stats,
                motion_stats=motion_stats,
                track_lengths=first_pass._track_lengths,
                area_cvs=first_pass._area_cvs,
            )
            result.quality_metrics = quality_analyzer.metrics

        # Apply profile settings
        if progress_callback:
            progress_callback(3, 3, "Applying profile settings...")

        detected_profile = profile
        if profile == "auto":
            detected_profile = self._detect_profile(mask_stats, motion_stats)
            result.detected_profile = detected_profile
            result.profile_confidence = Confidence.MEDIUM

        if detected_profile in TRACKING_PROFILES:
            _merge_profile(result.parameters, detected_profile)

        result.processing_time_seconds = time.time() - start_time
        logger.info(f"Auto-tuning complete in {result.processing_time_seconds:.1f}s")

        return result

    def _detect_profile(
        self,
        mask_stats: MaskStatistics,
        motion_stats: MotionStatistics | None,
    ) -> str:
        """Auto-detect the best profile from data characteristics.

        Returns
        -------
        str
            Detected profile name.
        """
        # Start with movement speed detection
        if motion_stats:
            avg_diameter = mask_stats.effective_3d_diameter
            if avg_diameter > 0:
                speed_ratio = motion_stats.median_displacement / avg_diameter
                if speed_ratio < 0.2:
                    return "slow_moving"
                elif speed_ratio > 0.5:
                    return "fast_moving"

        # Check density
        if mask_stats.median_spacing > 0 and mask_stats.effective_3d_diameter > 0:
            spacing_ratio = mask_stats.median_spacing / mask_stats.effective_3d_diameter
            if spacing_ratio < 2.0:
                return "dense"
            elif spacing_ratio > 5.0:
                return "sparse"

        # Default to slow_moving for most microscopy data
        return "slow_moving"


def run_auto_tuning(
    mask_dir: Path | str,
    profile: str = "auto",
    run_dynamic: bool = True,
    anisotropy_ratio: float | None = None,
    channel_filter: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> TuningResult:
    """Convenience function to run auto-tuning.

    Parameters
    ----------
    mask_dir : Path | str
        Directory containing segmentation masks.
    profile : str
        Profile name or "auto".
    run_dynamic : bool
        Whether to run first-pass tracking.
    anisotropy_ratio : float | None
        Z/XY anisotropy ratio.
    channel_filter : int | None
        Channel filter for mask files.
    progress_callback : callable | None
        Progress callback.

    Returns
    -------
    TuningResult
        Tuning results.

    Example
    -------
    >>> result = run_auto_tuning("segmented/masks", profile="auto")
    >>> print(result.get_params_dict())
    """
    tuner = AutoTrackingTuner(
        mask_dir=mask_dir,
        anisotropy_ratio=anisotropy_ratio,
        channel_filter=channel_filter,
    )
    return tuner.run(profile=profile, run_dynamic=run_dynamic, progress_callback=progress_callback)


# =============================================================================
# Tracking Results Analyzer - Refine parameters from completed tracking
# =============================================================================


@dataclass
class RefinementSuggestion:
    """A single parameter refinement suggestion.

    Attributes
    ----------
    parameter : str
        Parameter name to adjust.
    current_value : ParameterValue | None
        Current value (if known).
    suggested_value : ParameterValue
        Suggested new value.
    reason : str
        Human-readable explanation of why this change is suggested.
    priority : str
        Priority level: "high", "medium", "low".
    expected_impact : str
        Expected impact on tracking quality.
    """

    parameter: str
    current_value: ParameterValue | None
    suggested_value: ParameterValue
    reason: str
    priority: str = "medium"
    expected_impact: str = ""


@dataclass
class RefinementResult:
    """Results from analyzing tracking output for parameter refinement.

    Attributes
    ----------
    suggestions : list[RefinementSuggestion]
        List of parameter refinement suggestions.
    diagnostics : dict[str, Any]
        Diagnostic statistics from the analysis.
    quality_assessment : str
        Overall assessment of tracking quality.
    estimated_improvement : float
        Estimated improvement in quality score (0-1 scale).
    """

    suggestions: list[RefinementSuggestion] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    quality_assessment: str = ""
    estimated_improvement: float = 0.0

    def get_refined_params(self, current_params: dict[str, ParameterValue] | None = None) -> dict[str, ParameterValue]:
        """Get a dict of refined parameters.

        Parameters
        ----------
        current_params : dict | None
            Current parameters to merge with. If None, returns only suggestions.

        Returns
        -------
        dict
            Parameters with refinements applied.
        """
        result = dict(current_params) if current_params else {}
        for suggestion in self.suggestions:
            result[suggestion.parameter] = suggestion.suggested_value
        return result


class TrackingResultsAnalyzer:
    """Analyzes completed tracking results to suggest parameter refinements.

    This class reads tracking output (JSON, logs, or statistics) and identifies
    patterns that indicate suboptimal parameters, then suggests refinements.

    Example
    -------
    >>> analyzer = TrackingResultsAnalyzer()
    >>> result = analyzer.analyze_from_json("/path/to/tracking_data.json")
    >>> for suggestion in result.suggestions:
    ...     print(f"{suggestion.parameter}: {suggestion.suggested_value}")
    ...     print(f"  Reason: {suggestion.reason}")
    """

    def __init__(self):
        self.diagnostics: dict[str, Any] = {}

    def analyze_from_json(
        self,
        tracking_json_path: Path | str,
        current_params: dict[str, ParameterValue] | None = None,
    ) -> RefinementResult:
        """Analyze tracking results from JSON file.

        Parameters
        ----------
        tracking_json_path : Path | str
            Path to tracking_data.json file.
        current_params : dict | None
            Current tracking parameters for comparison.

        Returns
        -------
        RefinementResult
            Analysis results with suggestions.
        """
        import json

        tracking_json_path = Path(tracking_json_path)
        if not tracking_json_path.exists():
            logger.warning(f"Tracking JSON not found: {tracking_json_path}")
            return RefinementResult(quality_assessment="No tracking data found")

        with open(tracking_json_path) as f:
            tracking_data = json.load(f)

        return self._analyze_tracking_data(tracking_data, current_params)

    def analyze_from_tracker_stats(
        self,
        tracker_stats: TrackerStats,
        frame_stats: list[FrameStats] | None = None,
        current_params: dict[str, ParameterValue] | None = None,
    ) -> RefinementResult:
        """Analyze tracking from NucleusTracker statistics.

        Parameters
        ----------
        tracker_stats : dict
            Statistics from NucleusTracker.get_tracking_statistics().
        frame_stats : list[dict] | None
            Per-frame statistics with new/lost track info.
        current_params : dict | None
            Current tracking parameters.

        Returns
        -------
        RefinementResult
            Analysis results with suggestions.
        """
        result = RefinementResult()
        suggestions = []

        total_tracks = tracker_stats.get("total_tracks", 0)
        total_nuclei = tracker_stats.get("total_nuclei", 0)
        timepoints = tracker_stats.get("timepoints_processed", 1)
        avg_track_length = tracker_stats.get("avg_track_length", 0)

        if total_tracks == 0:
            result.quality_assessment = "No tracks found - tracking may have failed"
            return result

        # Compute diagnostic metrics
        avg_objects_per_frame = total_nuclei / max(1, timepoints)
        track_fragmentation = total_tracks / avg_objects_per_frame if avg_objects_per_frame > 0 else 0
        coverage = avg_track_length / max(1, timepoints)

        result.diagnostics = {
            "total_tracks": total_tracks,
            "total_nuclei": total_nuclei,
            "timepoints": timepoints,
            "avg_track_length": avg_track_length,
            "avg_objects_per_frame": avg_objects_per_frame,
            "track_fragmentation": track_fragmentation,
            "coverage": coverage,
        }

        # Analyze frame statistics if available
        if frame_stats:
            suggestions.extend(self._analyze_frame_stats(frame_stats, current_params))

        # Check for high fragmentation
        if track_fragmentation > 3.0:
            suggestions.append(
                RefinementSuggestion(
                    parameter="track_dist_weight_in_cost",
                    current_value=current_params.get("track_dist_weight_in_cost", 0.10) if current_params else 0.10,
                    suggested_value=0.08,
                    reason=f"High track fragmentation ({track_fragmentation:.1f}x objects). "
                    "Increase distance weight to prefer nearby matches.",
                    priority="high",
                    expected_impact="Reduce track breaks by prioritizing spatial proximity",
                )
            )

        # Check for low coverage
        if coverage < 0.5:
            suggestions.append(
                RefinementSuggestion(
                    parameter="track_size_weight",
                    current_value=current_params.get("track_size_weight", 0.3) if current_params else 0.3,
                    suggested_value=0.3,
                    reason=f"Low track coverage ({coverage:.1%}). Reduce size weight to be "
                    "more tolerant of size changes between frames.",
                    priority="high",
                    expected_impact="Allow matches despite size variations",
                )
            )

        # Assess overall quality
        if track_fragmentation < 1.5 and coverage > 0.8:
            result.quality_assessment = "Good tracking quality"
        elif track_fragmentation < 2.5 and coverage > 0.5:
            result.quality_assessment = "Moderate tracking quality - refinement may help"
        else:
            result.quality_assessment = "Poor tracking quality - refinement recommended"

        result.suggestions = suggestions
        result.estimated_improvement = min(0.3, len(suggestions) * 0.1)

        return result

    def _analyze_tracking_data(
        self,
        tracking_data: dict[str, Any],
        current_params: dict[str, ParameterValue] | None,
    ) -> RefinementResult:
        """Analyze tracking data dictionary.

        Parameters
        ----------
        tracking_data : dict
            Loaded tracking_data.json contents.
        current_params : dict | None
            Current tracking parameters.

        Returns
        -------
        RefinementResult
            Analysis results with suggestions.
        """
        result = RefinementResult()
        suggestions = []

        tracks = tracking_data.get("tracks", {})
        tracking_data.get("metadata", {})

        if not tracks:
            result.quality_assessment = "No tracks in data"
            return result

        # Compute track statistics
        track_lengths = []
        displacements = []
        area_cvs = []

        for _track_id, nuclei_list in tracks.items():
            # nuclei_list is directly a list of nucleus dicts (not {"positions": [...]})
            # Each nucleus has: timepoint, object_id, label_id, centroid, area, track_id, parent_id, children_ids
            if not isinstance(nuclei_list, list):
                continue

            track_lengths.append(len(nuclei_list))

            # Compute frame-to-frame displacements
            if len(nuclei_list) >= 2:
                for i in range(1, len(nuclei_list)):
                    n1, n2 = nuclei_list[i - 1], nuclei_list[i]
                    if "centroid" in n1 and "centroid" in n2:
                        c1, c2 = n1["centroid"], n2["centroid"]
                        disp = np.sqrt(sum((c2[j] - c1[j]) ** 2 for j in range(len(c1))))
                        displacements.append(disp)

            # Compute area CV for track
            areas = [n.get("area", 0) for n in nuclei_list if "area" in n]
            if len(areas) >= 2:
                area_cv = np.std(areas) / max(1, np.mean(areas))
                area_cvs.append(area_cv)

        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        total_tracks = len(tracks)

        # Estimate total timepoints from the data (max timepoint seen + 1)
        # since metadata.timepoints isn't always available
        all_timepoints = set()
        for nuclei_list in tracks.values():
            if isinstance(nuclei_list, list):
                for n in nuclei_list:
                    if "timepoint" in n:
                        all_timepoints.add(n["timepoint"])
        total_timepoints = max(all_timepoints) if all_timepoints else max(track_lengths) if track_lengths else 1

        result.diagnostics = {
            "total_tracks": total_tracks,
            "avg_track_length": avg_track_length,
            "median_track_length": np.median(track_lengths) if track_lengths else 0,
            "median_displacement": np.median(displacements) if displacements else 0,
            "displacement_p95": np.percentile(displacements, 95) if displacements else 0,
            "median_area_cv": np.median(area_cvs) if area_cvs else 0,
            "timepoints": total_timepoints,
        }

        # Analyze patterns and suggest refinements

        # 1. High displacement variability → adjust cost weights
        if displacements:
            disp_cv = np.std(displacements) / max(1, np.mean(displacements))
            if disp_cv > 1.5:
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_max_jump_factor",
                        current_value=current_params.get("track_max_jump_factor", 1.5) if current_params else 1.5,
                        suggested_value=min(3.0, 1.5 + disp_cv),
                        reason=f"High displacement variability (CV={disp_cv:.2f}). "
                        "Increase max jump factor to accommodate occasional large moves.",
                        priority="medium",
                        expected_impact="Allow occasional large displacements without breaking tracks",
                    )
                )

        # 2. High area variability → reduce size weight
        if area_cvs:
            median_area_cv = np.median(area_cvs)
            if median_area_cv > 0.3:
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_size_weight",
                        current_value=current_params.get("track_size_weight", 0.3) if current_params else 0.3,
                        suggested_value=max(0.1, 0.5 - median_area_cv),
                        reason=f"High area variability in tracks (median CV={median_area_cv:.2f}). "
                        "Reduce size weight to tolerate size changes.",
                        priority="high",
                        expected_impact="Better matching despite cell size changes (division, growth)",
                    )
                )

        # 3. Short tracks → increase distance weight or adjust threshold
        if track_lengths:
            short_track_frac = sum(1 for track_len in track_lengths if track_len < 5) / len(track_lengths)
            if short_track_frac > 0.3:
                current_dist_weight = (
                    float(current_params.get("track_dist_weight_in_cost", 0.10)) if current_params else 0.10
                )
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_dist_weight_in_cost",
                        current_value=current_dist_weight,
                        suggested_value=min(0.15, current_dist_weight + 0.03),
                        reason=f"Many short tracks ({short_track_frac:.0%} < 5 frames). "
                        "Increase distance weight to prioritize nearby matches.",
                        priority="high",
                        expected_impact="Reduce track fragmentation by favoring spatial proximity",
                    )
                )

        # 4. Check search radius recommendation
        if displacements:
            p99_disp = np.percentile(displacements, 99)
            current_radius = float(current_params.get("track_search_radius", 0)) if current_params else 0.0
            if current_radius > 0 and current_radius > 5 * p99_disp:
                suggested_radius = 2.5 * p99_disp
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_search_radius",
                        current_value=current_radius,
                        suggested_value=round(suggested_radius, 1),
                        reason=f"Search radius ({current_radius:.1f}px) is much larger than "
                        f"99th percentile displacement ({p99_disp:.1f}px). "
                        "Reduce to avoid spurious distant matches.",
                        priority="medium",
                        expected_impact="Reduce incorrect matches between distant objects",
                    )
                )

        # Assess overall quality
        coverage = avg_track_length / max(1, total_timepoints)
        if coverage > 0.8 and len(suggestions) == 0:
            result.quality_assessment = "Good tracking quality"
        elif coverage > 0.5:
            result.quality_assessment = "Moderate tracking quality - refinement may help"
        else:
            result.quality_assessment = "Poor tracking quality - refinement recommended"

        result.suggestions = suggestions
        result.estimated_improvement = min(0.3, len(suggestions) * 0.1)

        return result

    def _analyze_frame_stats(
        self,
        frame_stats: list[FrameStats],
        current_params: dict[str, ParameterValue] | None,
    ) -> list[RefinementSuggestion]:
        """Analyze per-frame statistics for new/lost track patterns.

        Parameters
        ----------
        frame_stats : list[dict]
            Per-frame statistics with 'new_tracks', 'lost_tracks',
            'new_track_distances', 'lost_track_distances'.
        current_params : dict | None
            Current tracking parameters.

        Returns
        -------
        list[RefinementSuggestion]
            Suggestions based on frame-level patterns.
        """
        suggestions = []

        # Collect new/lost track distances
        all_new_distances = []
        all_lost_distances = []
        total_new = 0
        total_lost = 0
        total_matched = 0

        for frame in frame_stats:
            total_new += frame.get("new_tracks", 0)
            total_lost += frame.get("lost_tracks", 0)
            total_matched += frame.get("matched", 0)

            new_dists = frame.get("new_track_distances", [])
            lost_dists = frame.get("lost_track_distances", [])
            all_new_distances.extend(new_dists)
            all_lost_distances.extend(lost_dists)

        # Analyze: many new/lost tracks with small distances → cost function too strict
        if all_new_distances:
            close_new = sum(1 for d in all_new_distances if d < 20)
            if close_new > 0.3 * len(all_new_distances):
                current_size_weight = float(current_params.get("track_size_weight", 0.3)) if current_params else 0.3
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_size_weight",
                        current_value=current_size_weight,
                        suggested_value=max(0.1, current_size_weight - 0.2),
                        reason=f"{close_new} new tracks had nearby neighbors (<20px). "
                        "Size/shape differences may be causing rejections. "
                        "Reduce size weight.",
                        priority="high",
                        expected_impact="Match objects that are close but differ in size",
                    )
                )

        if all_lost_distances:
            close_lost = sum(1 for d in all_lost_distances if d < 20)
            if close_lost > 0.3 * len(all_lost_distances):
                current_dist_weight = (
                    float(current_params.get("track_dist_weight_in_cost", 0.10)) if current_params else 0.10
                )
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_dist_weight_in_cost",
                        current_value=current_dist_weight,
                        suggested_value=min(0.15, current_dist_weight + 0.03),
                        reason=f"{close_lost} lost tracks had nearby candidates (<20px). "
                        "Increase distance weight to prioritize spatial proximity.",
                        priority="high",
                        expected_impact="Prefer nearby matches over size/shape similarity",
                    )
                )

        # High new+lost rate overall
        total_frames = len(frame_stats)
        if total_frames > 0:
            new_rate = total_new / total_frames
            lost_rate = total_lost / total_frames

            if new_rate > 5 or lost_rate > 5:
                # T8: the rationale is to accept MORE matches, which requires a
                # LOWER minimum overlap fraction. The previous code suggested
                # 0.10 (a higher value than the 0.05 default), which rejected
                # more matches and contradicted its own reason string.
                current_min_overlap = (
                    float(current_params.get("track_min_overlap_fraction", 0.03)) if current_params else 0.03
                )
                suggestions.append(
                    RefinementSuggestion(
                        parameter="track_min_overlap_fraction",
                        current_value=current_min_overlap,
                        suggested_value=max(0.01, round(current_min_overlap - 0.02, 4)),
                        reason=f"High new ({new_rate:.1f}/frame) and lost ({lost_rate:.1f}/frame) rates. "
                        "Lower minimum overlap fraction to accept more matches.",
                        priority="medium",
                        expected_impact="Accept matches with lower overlap",
                    )
                )

        return suggestions


def refine_from_tracking_results(
    tracking_json_path: Path | str,
    current_params: dict[str, ParameterValue] | None = None,
) -> RefinementResult:
    """Convenience function to refine parameters from tracking results.

    Parameters
    ----------
    tracking_json_path : Path | str
        Path to tracking_data.json file.
    current_params : dict | None
        Current tracking parameters.

    Returns
    -------
    RefinementResult
        Analysis results with suggested refinements.

    Example
    -------
    >>> result = refine_from_tracking_results("tracks/tracking_data.json")
    >>> for s in result.suggestions:
    ...     print(f"{s.parameter}: {s.current_value} -> {s.suggested_value}")
    ...     print(f"  {s.reason}")
    """
    analyzer = TrackingResultsAnalyzer()
    return analyzer.analyze_from_json(tracking_json_path, current_params)
