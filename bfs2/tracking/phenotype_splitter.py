"""Phenotype-based track splitter for tracking post-processing.

This module identifies and splits tracks at phenotype transition points where
a cell's classification changes between timepoints. This is useful for:
- Splitting tracks when a cell transitions between mitotic phases
- Separating mother/daughter cells after division
- Handling phenotype changes that indicate tracking errors

The module uses classification predictions to identify transition points
and can be configured with specific phenotype transitions that should
trigger track splits.

Usage:
    from bfs2.tracking.phenotype_splitter import split_tracks_on_phenotype_transition

    # Define which transitions should trigger splits
    split_transitions = [
        ("mitotic", "interphase"),  # Split after division completes
        ("prophase", "interphase"),  # Unexpected transition (likely error)
    ]

    new_tracks, new_id = split_tracks_on_phenotype_transition(
        tracks=tracks,
        predictions_df=predictions_df,
        next_track_id=next_track_id,
        split_transitions=split_transitions,
    )
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_predictions(predictions_path: str | Path) -> pd.DataFrame:
    """Load classification predictions from CSV.

    Parameters
    ----------
    predictions_path : str or Path
        Path to predictions CSV file

    Returns
    -------
    pd.DataFrame
        Predictions with columns: object_id, timepoint, predicted_class, confidence

    Raises
    ------
    ValueError
        If required columns are missing, DataFrame is empty, or data types are invalid
    FileNotFoundError
        If predictions file does not exist
    """
    predictions_path = Path(predictions_path)
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    df = pd.read_csv(predictions_path)

    # Check for empty DataFrame
    if df.empty:
        raise ValueError("Predictions file is empty")

    # Check required columns
    required_cols = ["object_id", "timepoint", "predicted_class"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in predictions: {missing}")

    # Validate data types - object_id and timepoint should be numeric
    for col in ["object_id", "timepoint"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_numeric(df[col], errors="raise")
            except (ValueError, TypeError) as e:
                raise ValueError(f"Column '{col}' must be numeric, got: {df[col].dtype}") from e

    # Check for NaN in critical columns
    nan_counts = df[required_cols].isna().sum()
    cols_with_nan = nan_counts[nan_counts > 0]
    if not cols_with_nan.empty:
        logger.warning(
            f"Found NaN values in critical columns: {cols_with_nan.to_dict()}. "
            "These rows will be excluded from phenotype analysis."
        )

    return df


def get_track_phenotype_sequence(
    track_id: int,
    predictions_df: pd.DataFrame,
    timepoints: list[int],
) -> list[str | None]:
    """Get the phenotype sequence for a track across timepoints.

    Parameters
    ----------
    track_id : int
        Track ID to look up
    predictions_df : pd.DataFrame
        Predictions DataFrame with object_id, timepoint, predicted_class
    timepoints : list[int]
        List of timepoints in the track

    Returns
    -------
    list[str | None]
        List of phenotype labels, None for missing predictions
    """
    track_preds = predictions_df[predictions_df["object_id"] == track_id]
    pred_by_time = dict(zip(track_preds["timepoint"], track_preds["predicted_class"]))

    return [pred_by_time.get(t) for t in timepoints]


def find_phenotype_transitions(
    phenotype_sequence: list[str | None],
    split_transitions: list[tuple[str, str]] | None = None,
) -> list[int]:
    """Find indices where phenotype transitions occur.

    Parameters
    ----------
    phenotype_sequence : list[str | None]
        Sequence of phenotype labels for each timepoint
    split_transitions : list[tuple[str, str]], optional
        List of (from_phenotype, to_phenotype) tuples that should trigger splits.
        If None, splits on any phenotype change.

    Returns
    -------
    list[int]
        Indices where splits should occur (after the transition)
    """
    split_indices = []

    for i in range(1, len(phenotype_sequence)):
        prev_pheno = phenotype_sequence[i - 1]
        curr_pheno = phenotype_sequence[i]

        # Skip if either is None (missing prediction)
        if prev_pheno is None or curr_pheno is None:
            continue

        # Skip if no change
        if prev_pheno == curr_pheno:
            continue

        # Check if this transition should trigger a split
        if split_transitions is None:
            # Split on any transition
            split_indices.append(i)
        else:
            # Only split on specified transitions
            if (prev_pheno, curr_pheno) in split_transitions:
                split_indices.append(i)

    return split_indices


def split_tracks_on_phenotype_transition(
    tracks: dict[int, list],
    predictions_df: pd.DataFrame,
    next_track_id: int,
    split_transitions: list[tuple[str, str]] | None = None,
    min_confidence: float = 0.5,
) -> tuple[dict[int, list], int]:
    """Split tracks at phenotype transition points.

    Parameters
    ----------
    tracks : dict[int, list]
        Dictionary mapping track_id to list of objects with timepoint attribute.
    predictions_df : pd.DataFrame
        Classification predictions with columns: object_id, timepoint, predicted_class
    next_track_id : int
        Next available track ID for new split segments.
    split_transitions : list[tuple[str, str]], optional
        List of (from_phenotype, to_phenotype) tuples that should trigger splits.
        If None, splits on any phenotype change.
    min_confidence : float
        Minimum confidence threshold for predictions to be considered.

    Returns
    -------
    tuple[dict[int, list], int]
        - Updated tracks dictionary with split tracks
        - Updated next_track_id

    Notes
    -----
    Each object in the track list must have a `timepoint` attribute.
    The predictions DataFrame must have `object_id`, `timepoint`, and
    `predicted_class` columns.

    Examples
    --------
    >>> # Split tracks when cells transition from mitotic to interphase
    >>> split_transitions = [("mitotic", "interphase")]
    >>> new_tracks, new_id = split_tracks_on_phenotype_transition(
    ...     tracks, predictions_df, next_id, split_transitions
    ... )
    """
    # Filter predictions by confidence
    if "confidence" in predictions_df.columns:
        high_conf_preds = predictions_df[predictions_df["confidence"] >= min_confidence]
    else:
        high_conf_preds = predictions_df

    new_tracks = {}
    split_count = 0

    for tid, obj_list in list(tracks.items()):
        # Get timepoints for this track
        timepoints = [obj.timepoint for obj in obj_list]

        # Get phenotype sequence
        phenotype_seq = get_track_phenotype_sequence(tid, high_conf_preds, timepoints)

        # Find split points
        split_indices = find_phenotype_transitions(phenotype_seq, split_transitions)

        if not split_indices:
            # No splits needed, keep original track
            new_tracks[tid] = obj_list
        else:
            # Split track at transition points
            split_points = [0] + split_indices + [len(obj_list)]

            for i in range(len(split_points) - 1):
                start_idx = split_points[i]
                end_idx = split_points[i + 1]
                segment = obj_list[start_idx:end_idx]

                if i == 0:
                    # First segment keeps original track ID
                    new_tracks[tid] = segment
                else:
                    # Subsequent segments get new track IDs
                    new_tracks[next_track_id] = segment

                    # Log the split
                    from_pheno = phenotype_seq[start_idx - 1] if start_idx > 0 else "?"
                    to_pheno = phenotype_seq[start_idx] if start_idx < len(phenotype_seq) else "?"
                    logger.info(
                        f"Split track {tid} at t={timepoints[start_idx]} "
                        f"({from_pheno} → {to_pheno}) → new track {next_track_id}"
                    )

                    next_track_id += 1
                    split_count += 1

    if split_count > 0:
        logger.info(f"Phenotype splitter: created {split_count} new track segments")

    return new_tracks, next_track_id


def analyze_track_phenotypes(
    tracks: dict[int, list],
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze phenotype patterns in tracks.

    Useful for understanding phenotype transitions before deciding on
    split configurations.

    Parameters
    ----------
    tracks : dict[int, list]
        Dictionary mapping track_id to list of objects with timepoint attribute.
    predictions_df : pd.DataFrame
        Classification predictions with columns: object_id, timepoint, predicted_class

    Returns
    -------
    pd.DataFrame
        Summary of track phenotype patterns with columns:
        - track_id: Track identifier
        - n_timepoints: Number of timepoints in track
        - n_transitions: Number of phenotype changes
        - dominant_phenotype: Most common phenotype
        - phenotype_sequence: String representation of phenotype sequence
    """
    rows = []

    for tid, obj_list in tracks.items():
        timepoints = [obj.timepoint for obj in obj_list]
        phenotype_seq = get_track_phenotype_sequence(tid, predictions_df, timepoints)

        # Count non-None phenotypes
        valid_phenos = [p for p in phenotype_seq if p is not None]

        # Count transitions
        transitions = 0
        for i in range(1, len(phenotype_seq)):
            if (phenotype_seq[i] is not None and
                phenotype_seq[i - 1] is not None and
                phenotype_seq[i] != phenotype_seq[i - 1]):
                transitions += 1

        # Find dominant phenotype
        if valid_phenos:
            from collections import Counter
            dominant = Counter(valid_phenos).most_common(1)[0][0]
        else:
            dominant = None

        rows.append({
            "track_id": tid,
            "n_timepoints": len(timepoints),
            "n_transitions": transitions,
            "dominant_phenotype": dominant,
            "phenotype_sequence": "→".join(str(p) for p in phenotype_seq[:10]),  # First 10
        })

    return pd.DataFrame(rows)


# Common mitotic phase transition configurations
MITOTIC_SPLIT_TRANSITIONS = [
    # Split when cell completes mitosis and becomes interphase
    ("late_anaphase", "interphase"),
    ("telophase", "interphase"),
    ("cytokinesis", "interphase"),
    # Split at any mitotic → interphase transition (generic)
    ("mitotic", "interphase"),
]

# Configuration for error detection (unusual transitions)
ERROR_DETECTION_TRANSITIONS = [
    # Backward transitions that likely indicate tracking errors
    ("metaphase", "prophase"),
    ("anaphase", "metaphase"),
    ("telophase", "anaphase"),
    ("interphase", "telophase"),  # Can't go backward
]
