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

import json
import logging
import pickle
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
    # Deterministically dedupe so duplicate timepoints don't make the result
    # depend on row order: keep the first prediction per timepoint.
    track_preds = track_preds.drop_duplicates(subset="timepoint", keep="first")
    pred_by_time = dict(zip(track_preds["timepoint"], track_preds["predicted_class"], strict=False))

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
            segment_ids = []  # (segment_track_id, segment_list) pairs

            for i in range(len(split_points) - 1):
                start_idx = split_points[i]
                end_idx = split_points[i + 1]
                segment = obj_list[start_idx:end_idx]

                if i == 0:
                    # First segment keeps original track ID
                    new_tracks[tid] = segment
                    segment_ids.append((tid, segment))
                else:
                    new_track_id = next_track_id
                    new_tracks[new_track_id] = segment
                    segment_ids.append((new_track_id, segment))

                    # Log the split
                    from_pheno = phenotype_seq[start_idx - 1] if start_idx > 0 else "?"
                    to_pheno = phenotype_seq[start_idx] if start_idx < len(phenotype_seq) else "?"
                    logger.info(
                        f"Split track {tid} at t={timepoints[start_idx]} "
                        f"({from_pheno} -> {to_pheno}) -> new track {new_track_id}"
                    )

                    next_track_id += 1
                    split_count += 1

            # Set lineage: each segment N's parent is segment N-1
            for seg_idx in range(1, len(segment_ids)):
                parent_seg_id, parent_seg = segment_ids[seg_idx - 1]
                daughter_seg_id, daughter_seg = segment_ids[seg_idx]

                # Parent segment's last nucleus gets children_ids
                if parent_seg:
                    last_parent = parent_seg[-1]
                    if daughter_seg_id not in last_parent.children_ids:
                        last_parent.children_ids.append(daughter_seg_id)

                # Daughter segment: set parent_id, track_id, and frame linkage
                if parent_seg and daughter_seg:
                    last_parent = parent_seg[-1]
                    for nuc in daughter_seg:
                        nuc.parent_id = parent_seg_id
                        nuc.track_id = daughter_seg_id
                    # First daughter nucleus gets frame-to-frame linkage
                    daughter_seg[0].parent_object_number = last_parent.label_id
                    daughter_seg[0].parent_image_number = last_parent.timepoint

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
            if (
                phenotype_seq[i] is not None
                and phenotype_seq[i - 1] is not None
                and phenotype_seq[i] != phenotype_seq[i - 1]
            ):
                transitions += 1

        # Find dominant phenotype
        if valid_phenos:
            from collections import Counter

            dominant = Counter(valid_phenos).most_common(1)[0][0]
        else:
            dominant = None

        rows.append(
            {
                "track_id": tid,
                "n_timepoints": len(timepoints),
                "n_transitions": transitions,
                "dominant_phenotype": dominant,
                "phenotype_sequence": "->".join(str(p) for p in phenotype_seq[:10]),  # First 10
            }
        )

    return pd.DataFrame(rows)


def _resolve_predictions_to_track_ids(
    predictions_df: pd.DataFrame,
    track_ids: set[int],
    lut_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Resolve prediction object_ids to track_ids if needed.

    Auto-detects whether predictions ``object_id`` column already contains
    track_ids or label_ids. If the predictions' object_ids don't match any
    track_ids in the tracking data, joins with the LUT on
    (timepoint, object_id) to add a ``track_id`` column.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Predictions with ``object_id`` and ``timepoint`` columns.
    track_ids : set[int]
        Set of track_ids present in the tracking data.
    lut_df : pd.DataFrame, optional
        object_id_to_track_id LUT with ``timepoint``, ``object_id``,
        ``track_id`` columns. Required if predictions use label_ids.

    Returns
    -------
    pd.DataFrame
        Predictions with an ``object_id`` column containing track_ids.
    """
    pred_ids = set(predictions_df["object_id"].dropna().astype(int).unique())
    overlap = pred_ids & track_ids

    # If there's meaningful overlap, predictions already use track_ids
    if overlap and len(overlap) / max(len(pred_ids), 1) > 0.1:
        logger.debug(f"Predictions object_ids overlap {len(overlap)}/{len(pred_ids)} track_ids - treating as track_ids")
        return predictions_df

    # Need LUT to resolve label_ids -> track_ids
    if lut_df is None:
        logger.warning(
            "Predictions object_ids don't match track_ids and no LUT provided. Predictions will be used as-is."
        )
        return predictions_df

    logger.info("Resolving prediction label_ids to track_ids via LUT")
    required_lut_cols = {"timepoint", "object_id", "track_id"}
    if not required_lut_cols.issubset(set(lut_df.columns)):
        logger.warning(f"LUT missing required columns {required_lut_cols - set(lut_df.columns)}")
        return predictions_df

    # Join predictions with LUT on (timepoint, object_id) to get track_id
    merged = predictions_df.merge(
        lut_df[["timepoint", "object_id", "track_id"]],
        on=["timepoint", "object_id"],
        how="left",
    )

    # Replace object_id with track_id where available
    resolved_mask = merged["track_id"].notna()
    n_resolved = resolved_mask.sum()
    n_total = len(merged)
    logger.info(f"Resolved {n_resolved}/{n_total} predictions to track_ids")

    if n_resolved > 0:
        merged.loc[resolved_mask, "object_id"] = merged.loc[resolved_mask, "track_id"].astype(int)
    merged = merged.drop(columns=["track_id"])

    return merged


def _regenerate_lut_from_json(tracking_data: dict, output_path: Path) -> None:
    """Rebuild object_id_to_track_id.csv from tracking_data dict.

    Parameters
    ----------
    tracking_data : dict
        Tracking data dict with ``tracks`` key mapping track_id strings to
        lists of nucleus dicts.
    output_path : Path
        Path to write the CSV file.
    """
    rows = []
    tracks = tracking_data.get("tracks", {})
    for track_id_str, nuclei_list in tracks.items():
        track_id = int(track_id_str)
        for nuc in nuclei_list:
            rows.append(
                {
                    "timepoint": nuc["timepoint"],
                    "object_id": nuc.get("object_id", nuc.get("label_id")),
                    "track_id": track_id,
                    "parent_id": nuc.get("parent_id"),
                }
            )

    if rows:
        df = pd.DataFrame(rows)
        df.sort_values(["timepoint", "object_id"], inplace=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Regenerated LUT ({len(df)} rows) to {output_path}")


def split_tracks_on_phenotype_transition_json(
    tracking_data: dict,
    predictions_df: pd.DataFrame,
    split_transitions: list[tuple[str, str]] | None = None,
    min_confidence: float = 0.5,
    lut_df: pd.DataFrame | None = None,
) -> tuple[dict, int]:
    """Split tracks at phenotype transitions, operating on JSON tracking data.

    This is the decoupled variant that operates on ``tracking_data.json``
    format (dict with string keys to list of dicts) rather than live
    Nucleus objects. Useful for post-processing from the UI without
    re-running the tracker.

    Parameters
    ----------
    tracking_data : dict
        Loaded tracking_data.json with ``tracks`` and ``next_track_id`` keys.
    predictions_df : pd.DataFrame
        Classification predictions with columns:
        ``object_id``, ``timepoint``, ``predicted_class``, and optionally
        ``confidence``.
    split_transitions : list[tuple[str, str]], optional
        List of (from_phenotype, to_phenotype) tuples that trigger splits.
        If None, splits on any phenotype change.
    min_confidence : float
        Minimum confidence threshold for predictions.
    lut_df : pd.DataFrame, optional
        object_id_to_track_id LUT for resolving label_ids to track_ids.

    Returns
    -------
    tuple[dict, int]
        - Updated tracking_data dict with split tracks and lineage set
        - Number of new splits created
    """
    tracks = tracking_data.get("tracks", {})
    next_track_id = tracking_data.get("next_track_id", 1)

    # Resolve predictions to track_ids if needed
    track_ids_set = {int(k) for k in tracks.keys()}
    resolved_preds = _resolve_predictions_to_track_ids(predictions_df, track_ids_set, lut_df)

    # Filter by confidence
    if "confidence" in resolved_preds.columns:
        high_conf_preds = resolved_preds[resolved_preds["confidence"] >= min_confidence]
    else:
        high_conf_preds = resolved_preds

    new_tracks = {}
    split_count = 0

    for tid_str, nuc_list in list(tracks.items()):
        tid = int(tid_str)
        timepoints = [n["timepoint"] for n in nuc_list]

        # Get phenotype sequence
        phenotype_seq = get_track_phenotype_sequence(tid, high_conf_preds, timepoints)

        # Find split points
        split_indices = find_phenotype_transitions(phenotype_seq, split_transitions)

        if not split_indices:
            new_tracks[tid_str] = nuc_list
        else:
            split_points = [0] + split_indices + [len(nuc_list)]
            segment_ids = []  # (track_id_int, segment_list) pairs

            for i in range(len(split_points) - 1):
                start_idx = split_points[i]
                end_idx = split_points[i + 1]
                segment = nuc_list[start_idx:end_idx]

                if i == 0:
                    new_tracks[tid_str] = segment
                    segment_ids.append((tid, segment))
                else:
                    new_tid = next_track_id
                    new_tracks[str(new_tid)] = segment
                    segment_ids.append((new_tid, segment))

                    from_pheno = phenotype_seq[start_idx - 1] if start_idx > 0 else "?"
                    to_pheno = phenotype_seq[start_idx] if start_idx < len(phenotype_seq) else "?"
                    logger.info(
                        f"Split track {tid} at t={timepoints[start_idx]} "
                        f"({from_pheno} -> {to_pheno}) -> new track {new_tid}"
                    )
                    next_track_id += 1
                    split_count += 1

            # Set lineage on JSON dicts
            for seg_idx in range(1, len(segment_ids)):
                parent_seg_id, parent_seg = segment_ids[seg_idx - 1]
                daughter_seg_id, daughter_seg = segment_ids[seg_idx]

                # Parent segment's last nucleus gets children_ids
                if parent_seg:
                    last_parent = parent_seg[-1]
                    children = last_parent.get("children_ids") or []
                    if daughter_seg_id not in children:
                        children.append(daughter_seg_id)
                    last_parent["children_ids"] = children

                # Daughter segment: set parent_id, track_id, and frame linkage
                if parent_seg and daughter_seg:
                    last_parent = parent_seg[-1]
                    for nuc in daughter_seg:
                        nuc["parent_id"] = parent_seg_id
                        nuc["track_id"] = daughter_seg_id
                    daughter_seg[0]["parent_object_number"] = last_parent.get("label_id", last_parent.get("object_id"))
                    daughter_seg[0]["parent_image_number"] = last_parent["timepoint"]

    if split_count > 0:
        logger.info(f"Phenotype splitter (JSON): created {split_count} new track segments")

    tracking_data["tracks"] = new_tracks
    tracking_data["next_track_id"] = next_track_id

    return tracking_data, split_count


def save_tracking_data_json(tracking_data: dict, output_dir: Path) -> None:
    """Save tracking data dict to JSON and pickle files.

    Parameters
    ----------
    tracking_data : dict
        Tracking data dict with ``tracks`` and ``next_track_id`` keys.
    output_dir : Path
        Directory to write the files to.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "tracking_data.json"
    with open(json_path, "w") as f:
        json.dump(tracking_data, f, indent=2)
    logger.info(f"Saved tracking data to {json_path}")

    pkl_path = output_dir / "tracking_data.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(tracking_data, f)
    logger.info(f"Saved tracking data (pickle) to {pkl_path}")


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
