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
        lut_df=lut_df,  # object_id_to_track_id table for label-space predictions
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

    Duplicate predictions for the same timepoint are resolved by highest
    ``confidence``. Equally confident predictions that disagree are
    contradictory and resolve to None (treated as missing), so the result never
    depends on the order the rows happen to arrive in. Identical duplicates are
    kept as that phenotype.

    Parameters
    ----------
    track_id : int
        Track ID to look up
    predictions_df : pd.DataFrame
        Predictions DataFrame with object_id, timepoint, predicted_class and
        optionally confidence
    timepoints : list[int]
        List of timepoints in the track

    Returns
    -------
    list[str | None]
        List of phenotype labels, None for missing or contradictory predictions
    """
    track_preds = predictions_df[predictions_df["object_id"] == track_id]
    phenotypes = track_preds["predicted_class"].tolist()
    pred_timepoints = track_preds["timepoint"].tolist()
    if "confidence" in track_preds.columns:
        # NaN confidence never wins against a real one, and ties with itself.
        confidences = [float("-inf") if pd.isna(c) else float(c) for c in track_preds["confidence"]]
    else:
        confidences = [0.0] * len(pred_timepoints)

    # timepoint -> (winning confidence, phenotype or None when contradictory)
    best: dict[int, tuple[float, str | None]] = {}
    for timepoint, phenotype, confidence in zip(pred_timepoints, phenotypes, confidences, strict=False):
        if pd.isna(phenotype):
            continue
        previous = best.get(timepoint)
        if previous is None or confidence > previous[0]:
            best[timepoint] = (confidence, phenotype)
        elif confidence == previous[0] and phenotype != previous[1]:
            logger.warning(
                f"Contradictory predictions for object {track_id} at t={timepoint} "
                f"({previous[1]} vs {phenotype}, both at confidence {confidence}). "
                "Treating this timepoint as missing; deduplicate the predictions "
                "or rerun classification so one prediction per (object_id, timepoint) remains."
            )
            best[timepoint] = (confidence, None)

    return [best[t][1] if t in best else None for t in timepoints]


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
    lut_df: pd.DataFrame | None = None,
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
    lut_df : pd.DataFrame, optional
        object_id_to_track_id LUT for resolving label_ids to track_ids. Required
        for label-space predictions, i.e. predictions with no ``track_id`` column.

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
    ...     tracks, predictions_df, next_id, split_transitions, lut_df=lut_df
    ... )
    """
    resolved_preds = _resolve_predictions_to_track_ids(predictions_df, {int(tid) for tid in tracks}, lut_df)

    # Filter predictions by confidence
    if "confidence" in resolved_preds.columns:
        high_conf_preds = resolved_preds[resolved_preds["confidence"] >= min_confidence]
    else:
        high_conf_preds = resolved_preds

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
    """Resolve prediction object_ids to track_ids.

    Predictions declare their ID namespace explicitly: a ``track_id`` column
    means the rows are already in track space and are used as they are, while
    an ``object_id`` alone is a segmentation label that must be resolved
    through the LUT. Numeric overlap between the two namespaces is never taken
    as evidence of identity - label_ids and track_ids both start at 1, so
    almost every dataset overlaps by coincidence.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Predictions with ``object_id`` and ``timepoint`` columns, and a
        ``track_id`` column when they are already in track space.
    track_ids : set[int]
        Set of track_ids present in the tracking data.
    lut_df : pd.DataFrame, optional
        object_id_to_track_id LUT with ``timepoint``, ``object_id``,
        ``track_id`` columns. Required for label-space predictions.

    Returns
    -------
    pd.DataFrame
        Predictions with an ``object_id`` column containing track_ids. Rows
        that no track claims are dropped.

    Raises
    ------
    ValueError
        If label-space predictions cannot be resolved because no usable LUT
        was supplied.
    """
    if "track_id" in predictions_df.columns:
        # Declared track-space predictions: the LUT does not apply to them.
        declared = predictions_df[predictions_df["track_id"].notna()].copy()
        n_dropped = len(predictions_df) - len(declared)
        if n_dropped:
            logger.warning(f"Dropped {n_dropped} predictions with no track_id value")
        declared["object_id"] = declared["track_id"].astype(int)
        declared = declared.drop(columns=["track_id"])
        _warn_on_unknown_track_ids(declared, track_ids)
        return declared

    if lut_df is None:
        raise ValueError(
            f"Predictions carry no track_id column, so their object_ids are segmentation "
            f"label_ids that need this tracking run's object_id_to_track_id.csv to resolve "
            f"against {len(track_ids)} tracks, but no LUT was supplied. Re-run tracking for "
            "this position so object_id_to_track_id.csv is written next to tracking_data.json, "
            "or use predictions that already carry a track_id column."
        )

    required_lut_cols = {"timepoint", "object_id", "track_id"}
    missing_lut_cols = required_lut_cols - set(lut_df.columns)
    if missing_lut_cols:
        raise ValueError(
            f"LUT is missing required columns {sorted(missing_lut_cols)}; it has "
            f"{sorted(lut_df.columns)}. Re-run tracking for this position so a complete "
            "object_id_to_track_id.csv is written, then run phenotype splitting again."
        )

    # A multi-scene predictions file (all_predictions.csv) repeats every
    # (timepoint, object_id) once per position, so the scene has to take part in the
    # join or the foreign scenes' rows land on this scene's tracks.
    merge_keys = ["timepoint", "object_id"]
    if "scene_id" in predictions_df.columns and "scene_id" not in lut_df.columns:
        raise ValueError(
            "Predictions carry a scene_id column but the LUT does not, so a prediction from "
            "another scene could resolve to one of this scene's tracks. Re-run tracking for this "
            "position so object_id_to_track_id.csv is written with scene_id, or pass the "
            "single-scene predictions file for this position."
        )
    if "scene_id" not in predictions_df.columns and "scene_id" in lut_df.columns:
        lut_scene_ids = lut_df["scene_id"]
        lut_scene_count = int(lut_scene_ids.nunique(dropna=False))
        if lut_scene_count > 1 or lut_scene_ids.isna().any():
            raise ValueError(
                f"Predictions carry no scene_id column but the LUT covers {lut_scene_count} scene value(s) "
                f"({sorted(str(v) for v in lut_scene_ids.unique())[:5]}), so one prediction could resolve to a "
                "track in more than one scene. Pass the single-scene LUT for the position the predictions "
                "belong to (every row carrying the same scene_id), or predictions that carry scene_id."
            )
    if "scene_id" in predictions_df.columns and "scene_id" in lut_df.columns:
        merge_keys = ["scene_id", *merge_keys]
        pred_scenes = set(predictions_df["scene_id"].dropna().unique())
        lut_scenes = set(lut_df["scene_id"].dropna().unique())
        if pred_scenes and lut_scenes and not (pred_scenes & lut_scenes):
            raise ValueError(
                f"No prediction scene_id matches this tracking run: predictions cover "
                f"{sorted(pred_scenes)[:5]} while the LUT covers {sorted(lut_scenes)}. "
                "Select the predictions produced for this position, or re-run classification "
                "on it."
            )
        foreign_scenes = pred_scenes - lut_scenes
        if foreign_scenes:
            logger.warning(
                f"Predictions cover {len(foreign_scenes)} scene(s) this tracking run does not "
                f"(e.g. {sorted(foreign_scenes)[:5]}); their rows are dropped."
            )

    logger.info(f"Resolving prediction label_ids to track_ids via LUT on {merge_keys}")
    merged = predictions_df.merge(
        lut_df[[*merge_keys, "track_id"]],
        on=merge_keys,
        how="left",
    )

    # An unresolved row belongs to no track; keeping its label_id would make it
    # masquerade as the track that happens to share the number.
    resolved_mask = merged["track_id"].notna()
    n_resolved = int(resolved_mask.sum())
    n_total = len(merged)
    logger.info(f"Resolved {n_resolved}/{n_total} predictions to track_ids")
    if n_total and not n_resolved:
        raise ValueError(
            f"None of the {n_total} predictions resolved to a track: no row matched the LUT "
            f"on {merge_keys}. Predictions cover timepoints "
            f"{predictions_df['timepoint'].min()}-{predictions_df['timepoint'].max()} and the "
            f"LUT {lut_df['timepoint'].min()}-{lut_df['timepoint'].max()}. Check that the "
            "predictions were classified from this tracking run's segmentation masks, and "
            "re-run classification on this position if they were not."
        )
    if n_resolved < n_total:
        logger.warning(f"Dropped {n_total - n_resolved} predictions whose {merge_keys} is not in the LUT")

    resolved = merged[resolved_mask].copy()
    resolved["object_id"] = resolved["track_id"].astype(int)
    resolved = resolved.drop(columns=["track_id"])
    _warn_on_unknown_track_ids(resolved, track_ids)

    return resolved


def _warn_on_unknown_track_ids(resolved_preds: pd.DataFrame, track_ids: set[int]) -> None:
    """Warn when resolved predictions reference track_ids the tracking data lacks."""
    unknown = set(resolved_preds["object_id"].astype(int).unique()) - track_ids
    if unknown:
        logger.warning(
            f"{len(unknown)} resolved track_ids are absent from the tracking data "
            f"(e.g. {sorted(unknown)[:5]}); those predictions cannot split any track. "
            "Check that the predictions and the LUT come from this tracking run."
        )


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
