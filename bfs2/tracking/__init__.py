"""BFS 2.0 Tracking Module.

GPU-accelerated 3D nucleus tracking for pre-segmented Cellpose masks.

This module provides:
- NucleusTracker: Main tracking class with overlap-based Hungarian matching
- Nucleus: Dataclass for nucleus representation
- GPU-accelerated IoU computation and cost matrix construction
- Plausibility gates for physically meaningful motion constraints
- Gap closing for temporary disappearances
- Track quality filtering

Example
-------
>>> from bfs2.tracking import NucleusTracker, extract_nuclei_from_mask
>>> import numpy as np
>>>
>>> # Load mask
>>> mask = np.load('mask_t001.npy')
>>>
>>> # Extract nuclei
>>> nuclei = extract_nuclei_from_mask(mask, timepoint=1)
>>>
>>> # Initialize tracker
>>> tracker = NucleusTracker(
...     search_radius=50.0,
...     enable_mitosis=True,
...     max_jump_factor=1.9,
...     z_scale=3.125
... )
>>>
>>> # Track
>>> tracker.add_timepoint(1, nuclei, mask)
>>> committed = tracker.track_timepoint(1)
>>>
>>> # Get tracked mask
>>> tracked_mask = tracker.build_tracked_mask(1, mask)
"""

from typing import TYPE_CHECKING

# Lazy import mapping: attribute name -> (module, attribute)
_LAZY_IMPORTS = {
    # File utilities
    "estimate_search_radius": (".file_utils", "estimate_search_radius"),
    "extract_timepoint_from_filename": (".file_utils", "extract_timepoint_from_filename"),
    "find_mask_files": (".file_utils", "find_mask_files"),
    "group_files_by_position_and_channel": (".file_utils", "group_files_by_position_and_channel"),
    "load_single_mask": (".file_utils", "load_single_mask"),
    "parse_filename": (".file_utils", "parse_filename"),
    "sort_files_by_timepoint": (".file_utils", "sort_files_by_timepoint"),
    # Interval optimization
    "evaluate_time_intervals": (".interval_optimization", "evaluate_time_intervals"),
    # Mitosis detection
    "detect_mitosis_by_volume": (".mitosis_detection", "detect_mitosis_by_volume"),
    # Nucleus tracker
    "Nucleus": (".nucleus_tracker", "Nucleus"),
    "NucleusTracker": (".nucleus_tracker", "NucleusTracker"),
    "extract_nuclei_from_mask": (".nucleus_tracker", "extract_nuclei_from_mask"),
    # Orchestrator
    "process_position_group": (".orchestrator", "process_position_group"),
    "run_tracking": (".orchestrator", "run_tracking"),
    # Outlier splitter
    "add_outlier_splitter_method": (".outlier_splitter", "add_outlier_splitter_method"),
    "split_tracks_on_outlier_steps": (".outlier_splitter", "split_tracks_on_outlier_steps"),
    # Phenotype splitter (classification-based track splitting)
    "split_tracks_on_phenotype_transition": (".phenotype_splitter", "split_tracks_on_phenotype_transition"),
    "analyze_track_phenotypes": (".phenotype_splitter", "analyze_track_phenotypes"),
    "MITOTIC_SPLIT_TRANSITIONS": (".phenotype_splitter", "MITOTIC_SPLIT_TRANSITIONS"),
    # Track post-processing
    "TrackFilter": (".track_postprocessing", "TrackFilter"),
    "run_post_filter": (".track_postprocessing", "run_post_filter"),
}

__all__ = [
    "Nucleus",
    "NucleusTracker",
    "extract_nuclei_from_mask",
    "TrackFilter",
    "run_post_filter",
    "split_tracks_on_outlier_steps",
    "add_outlier_splitter_method",
    "split_tracks_on_phenotype_transition",
    "analyze_track_phenotypes",
    "MITOTIC_SPLIT_TRANSITIONS",
    "detect_mitosis_by_volume",
    "evaluate_time_intervals",
    "parse_filename",
    "extract_timepoint_from_filename",
    "sort_files_by_timepoint",
    "group_files_by_position_and_channel",
    "load_single_mask",
    "estimate_search_radius",
    "find_mask_files",
    "process_position_group",
    "run_tracking",
]

__version__ = "2.0.0"


def __getattr__(name: str):
    """Lazy import handler for module attributes."""
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        import importlib

        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Return list of available attributes for autocompletion."""
    return __all__ + ["__version__"]


# Type checking imports for IDE support
if TYPE_CHECKING:
    from .file_utils import (
        estimate_search_radius,
        extract_timepoint_from_filename,
        find_mask_files,
        group_files_by_position_and_channel,
        load_single_mask,
        parse_filename,
        sort_files_by_timepoint,
    )
    from .interval_optimization import evaluate_time_intervals
    from .mitosis_detection import detect_mitosis_by_volume
    from .nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask
    from .orchestrator import process_position_group, run_tracking
    from .outlier_splitter import add_outlier_splitter_method, split_tracks_on_outlier_steps
    from .phenotype_splitter import (
        MITOTIC_SPLIT_TRANSITIONS,
        analyze_track_phenotypes,
        split_tracks_on_phenotype_transition,
    )
    from .track_postprocessing import TrackFilter, run_post_filter
