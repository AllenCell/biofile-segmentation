"""Time interval optimization for timelapse tracking.

This module evaluates tracking quality at different frame sampling intervals to
help users optimize acquisition parameters. It subsamples the timelapse at
different skip values and measures tracking quality metrics.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2941-3133
"""

import logging
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def evaluate_time_intervals(
    mask_files: list[Path],
    tracker_factory: Callable,
    output_dir: Path,
    base_interval_minutes: float = 1.0,
    max_skip: int = 5,
    quality_threshold: float = 0.95,
    progress_callback: Optional[Callable] = None
) -> dict:
    """Evaluate tracking quality across different time sampling intervals.

    Runs tracking at different skip levels (every frame, every 2nd frame, etc.)
    and computes quality metrics to find the optimal acquisition interval.

    Parameters
    ----------
    mask_files : List[Path]
        Sorted list of mask file paths (one per timepoint).
    tracker_factory : Callable
        Function that creates and returns a configured NucleusTracker instance.
        Should accept no arguments and return a tracker.
    output_dir : Path
        Directory for saving evaluation results (CSV, plots).
    base_interval_minutes : float, optional
        Physical time interval between consecutive frames (minutes), by default 1.0.
        Effective interval = base × (skip + 1).
    max_skip : int, optional
        Maximum skip value to test, by default 5.
        Tests skip=0,1,2,...,max_skip.
    quality_threshold : float, optional
        Minimum acceptable quality for continuity and linked_fraction, by default 0.95.
    progress_callback : Optional[Callable], optional
        Callback function(current, total, message) for progress updates.

    Returns
    -------
    Dict
        Results dictionary with keys:
        - 'results': List of per-skip metric dictionaries
        - 'optimal_skip': Recommended skip value
        - 'optimal_interval_minutes': Recommended interval (minutes)
        - 'csv_path': Path to results CSV
        - 'plot_path': Path to results plot (if matplotlib available)

    Notes
    -----
    Quality metrics computed for each skip value:
    - continuity: Fraction of possible links realized between adjacent frames
    - linked_fraction: Fraction of nuclei in tracks of length >= 2
    - fraction_long_tracks: Fraction of tracks spanning >=80% of frames
    - avg_track_length: Mean track length
    - median_track_length: Median track length

    The optimal skip is the maximum skip where both continuity and
    linked_fraction meet or exceed quality_threshold.

    Examples
    --------
    >>> from bfs2.tracking import NucleusTracker
    >>> mask_files = sorted(Path("masks").glob("*.tif"))
    >>> def make_tracker():
    ...     return NucleusTracker(search_radius=50.0, enable_mitosis=True)
    >>> results = evaluate_time_intervals(
    ...     mask_files=mask_files,
    ...     tracker_factory=make_tracker,
    ...     output_dir=Path("interval_eval"),
    ...     base_interval_minutes=1.0,
    ...     max_skip=10
    ... )
    >>> print(f"Optimal interval: {results['optimal_interval_minutes']:.1f} min")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_evaluations = max_skip + 1

    for skip in range(max_skip + 1):
        if progress_callback:
            progress_callback(skip, total_evaluations, f"Evaluating skip={skip}")

        # Subsample file list
        subsampled_files = mask_files[::skip + 1] if skip > 0 else mask_files

        if len(subsampled_files) < 2:
            logger.warning(f"Skip={skip}: Only {len(subsampled_files)} frames, skipping")
            continue

        logger.info(f"Evaluating skip={skip}: {len(subsampled_files)}/{len(mask_files)} frames")

        # Run tracking on subsampled data
        try:
            metrics = _evaluate_single_skip(
                mask_files=subsampled_files,
                tracker_factory=tracker_factory
            )

            # Compute effective interval
            effective_interval_min = base_interval_minutes * (skip + 1)

            result = {
                'skip': skip,
                'effective_interval_min': effective_interval_min,
                'num_frames': len(subsampled_files),
                **metrics
            }
            results.append(result)

            logger.info(
                f"  Skip={skip}: continuity={metrics['continuity']:.3f}, "
                f"linked_fraction={metrics['linked_fraction']:.3f}, "
                f"avg_track_len={metrics['avg_track_length']:.1f}"
            )

        except Exception as e:
            logger.warning(f"Evaluation failed for skip={skip}: {e}")
            continue

    if not results:
        raise RuntimeError("No successful evaluations")

    # Find optimal skip
    optimal_skip = 0
    for r in results:
        if (r['continuity'] >= quality_threshold and
            r['linked_fraction'] >= quality_threshold):
            if r['skip'] >= optimal_skip:
                optimal_skip = r['skip']

    optimal_interval_minutes = base_interval_minutes * (optimal_skip + 1)

    # Save results
    csv_path = output_dir / 'interval_evaluation.csv'
    _save_results_csv(results, csv_path, quality_threshold)

    # Generate plot if matplotlib available
    plot_path = output_dir / 'interval_evaluation.png'
    try:
        _generate_plot(results, plot_path, quality_threshold)
    except Exception as e:
        logger.warning(f"Could not generate plot: {e}")
        plot_path = None

    logger.info(
        f"Interval evaluation complete: optimal_skip={optimal_skip}, "
        f"optimal_interval={optimal_interval_minutes:.2f} min"
    )

    return {
        'results': results,
        'optimal_skip': optimal_skip,
        'optimal_interval_minutes': optimal_interval_minutes,
        'csv_path': str(csv_path),
        'plot_path': str(plot_path) if plot_path else None,
    }


def _evaluate_single_skip(
    mask_files: list[Path],
    tracker_factory: Callable
) -> dict:
    """Evaluate tracking quality for a single skip configuration.

    Parameters
    ----------
    mask_files : List[Path]
        Subsampled mask files for this skip level.
    tracker_factory : Callable
        Factory function to create tracker instance.

    Returns
    -------
    Dict
        Metrics dictionary with keys:
        - continuity: Links realized / links possible
        - linked_fraction: Nuclei in tracks >= 2 frames
        - fraction_long_tracks: Tracks >= 80% of total frames
        - avg_track_length: Mean track length
        - median_track_length: Median track length
        - total_tracks: Number of tracks
        - total_nuclei: Total nuclei across all frames
    """
    import tifffile

    from .nucleus_tracker import extract_nuclei_from_mask

    # Create tracker
    tracker = tracker_factory()

    # Process timepoints
    for t, mask_file in enumerate(mask_files):
        mask = tifffile.imread(str(mask_file))
        nuclei = extract_nuclei_from_mask(mask, timepoint=t)
        tracker.add_timepoint(t, nuclei, mask)
        tracker.track_timepoint(t)

    # Compute metrics
    stats = tracker.get_tracking_statistics()

    # Compute additional metrics
    all_track_lengths = []
    for track_nuclei in tracker.tracks.values():
        all_track_lengths.append(len(track_nuclei))

    num_frames = len(mask_files)
    long_track_threshold = int(0.8 * num_frames)
    num_long_tracks = sum(1 for length in all_track_lengths if length >= long_track_threshold)
    fraction_long_tracks = num_long_tracks / len(all_track_lengths) if all_track_lengths else 0.0

    return {
        'continuity': stats.get('continuity', 0.0),
        'linked_fraction': stats.get('linked_fraction', 0.0),
        'fraction_long_tracks': fraction_long_tracks,
        'avg_track_length': stats.get('avg_track_length', 0.0),
        'median_track_length': stats.get('median_track_length', 0.0),
        'total_tracks': stats.get('total_tracks', 0),
        'total_nuclei': stats.get('total_nuclei', 0),
    }


def _save_results_csv(results: list[dict], csv_path: Path, quality_threshold: float):
    """Save interval evaluation results to CSV with metric definitions."""
    try:
        import pandas as pd

        # Metric definitions
        definitions = [
            {'metric': 'skip', 'definition': 'Frame skip factor. 0=every frame; 1=every other frame'},
            {'metric': 'effective_interval_min', 'definition': 'Physical interval (min) = base × (skip+1)'},
            {'metric': 'continuity', 'definition': 'Fraction of possible links realized between adjacent frames'},
            {'metric': 'linked_fraction', 'definition': 'Fraction of nuclei in tracks with length ≥ 2'},
            {'metric': 'fraction_long_tracks', 'definition': 'Fraction of tracks spanning ≥80% of frames'},
            {'metric': 'avg_track_length', 'definition': 'Mean track length (frames)'},
            {'metric': 'median_track_length', 'definition': 'Median track length (frames)'},
            {'metric': 'num_frames', 'definition': 'Number of frames processed at this skip'},
            {'metric': 'quality_threshold', 'definition': f'{quality_threshold} (configured threshold)'},
        ]

        defs_df = pd.DataFrame(definitions)
        results_df = pd.DataFrame(results)
        sep_df = pd.DataFrame([{'metric': '', 'definition': ''}])

        combined_df = pd.concat([defs_df, sep_df, results_df], ignore_index=True)
        combined_df.to_csv(csv_path, index=False)

        logger.info(f"Saved interval evaluation to {csv_path}")

    except ImportError:
        # Fallback: write CSV manually
        with open(csv_path, 'w') as f:
            f.write('metric,definition\n')
            f.write('skip,Frame skip factor. 0=every frame; 1=every other frame\n')
            f.write('effective_interval_min,Physical interval (min) = base × (skip+1)\n')
            f.write('continuity,Fraction of possible links realized\n')
            f.write('linked_fraction,Fraction of nuclei in tracks ≥ 2 frames\n')
            f.write('\n')

            if results:
                headers = list(results[0].keys())
                f.write(','.join(headers) + '\n')
                for r in results:
                    f.write(','.join(str(r.get(h, '')) for h in headers) + '\n')

        logger.info(f"Saved interval evaluation (basic) to {csv_path}")


def _generate_plot(results: list[dict], plot_path: Path, quality_threshold: float):
    """Generate interval evaluation plot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = [r['effective_interval_min'] for r in results]
    y_continuity = [r['continuity'] for r in results]
    y_linked = [r['linked_fraction'] for r in results]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_continuity, '-o', label='Continuity', linewidth=2)
    plt.plot(x, y_linked, '-s', label='Linked Fraction', linewidth=2)
    plt.axhline(quality_threshold, color='r', linestyle='--', label=f'Threshold ({quality_threshold})')

    plt.xlabel('Effective Interval (minutes)', fontsize=12)
    plt.ylabel('Quality Metric', fontsize=12)
    plt.title('Tracking Quality vs. Time Interval', fontsize=14)
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    logger.info(f"Saved interval plot to {plot_path}")
