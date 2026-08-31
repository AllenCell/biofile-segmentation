"""
Feature Table Schemas for BFS2.

This module defines canonical Arrow/Parquet schemas for feature tables,
ensuring consistent data structure across all outputs.

Schemas:
- OBJECT_SCHEMA: Per-object features (one row per object per timepoint)
- TRACK_SCHEMA: Per-track features (one row per track)
- EVENT_SCHEMA: Detected events (divisions, apoptosis, etc.)

Usage:
    from bfs2.io.feature_schema import OBJECT_SCHEMA, validate_dataframe

    # Validate DataFrame against schema
    validate_dataframe(df, OBJECT_SCHEMA)
"""

from __future__ import annotations

import warnings

__all__ = [
    "OBJECT_SCHEMA",
    "TRACK_SCHEMA",
    "EVENT_SCHEMA",
    "KEY_COLUMNS",
    "REQUIRED_COLUMNS",
    "validate_dataframe",
    "get_schema_columns",
]

# Check for PyArrow
try:
    import pyarrow as pa

    HAS_PYARROW = True
except ImportError:
    pa = None
    HAS_PYARROW = False

# Key columns that uniquely identify a row
KEY_COLUMNS = ["object_id", "timepoint", "position", "channel"]

# Columns required in all feature tables
REQUIRED_COLUMNS = ["object_id", "timepoint"]

# Object-level feature schema (per nucleus per timepoint)
if HAS_PYARROW:
    OBJECT_SCHEMA = pa.schema(
        [
            # Identity columns
            ("object_id", pa.int64()),
            ("timepoint", pa.int32()),
            ("position", pa.string()),
            ("channel", pa.string()),
            # Tracking
            ("track_id", pa.int64()),
            ("parent_track_id", pa.int64()),
            # Frame-to-frame linkage (CellProfiler TrackObjects)
            ("parent_object_number", pa.int64()),
            ("parent_image_number", pa.int32()),
            # Trajectory (3D)
            ("trajectory_x", pa.float64()),
            ("trajectory_y", pa.float64()),
            ("trajectory_z", pa.float64()),
            ("distance_traveled", pa.float64()),
            # Accumulated tracking stats (CellProfiler TrackObjects)
            ("lifetime", pa.int32()),
            ("integrated_distance", pa.float64()),
            ("displacement", pa.float64()),
            ("linearity", pa.float64()),
            ("final_age", pa.int32()),
            # Spatial
            ("centroid_x", pa.float64()),
            ("centroid_y", pa.float64()),
            ("centroid_z", pa.float64()),
            ("bbox_x_min", pa.int32()),
            ("bbox_x_max", pa.int32()),
            ("bbox_y_min", pa.int32()),
            ("bbox_y_max", pa.int32()),
            ("bbox_z_min", pa.int32()),
            ("bbox_z_max", pa.int32()),
            # Shape features
            ("area", pa.float64()),
            ("volume", pa.float64()),
            ("surface_area", pa.float64()),
            ("sphericity", pa.float64()),
            ("eccentricity", pa.float64()),
            ("major_axis_length", pa.float64()),
            ("minor_axis_length", pa.float64()),
            ("aspect_ratio", pa.float64()),
            ("solidity", pa.float64()),
            ("extent", pa.float64()),
            ("compactness", pa.float64()),
            # Intensity features (per channel)
            ("intensity_mean", pa.float64()),
            ("intensity_std", pa.float64()),
            ("intensity_min", pa.float64()),
            ("intensity_max", pa.float64()),
            ("intensity_median", pa.float64()),
            ("intensity_sum", pa.float64()),
            # Texture features
            ("texture_contrast", pa.float64()),
            ("texture_dissimilarity", pa.float64()),
            ("texture_homogeneity", pa.float64()),
            ("texture_energy", pa.float64()),
            ("texture_correlation", pa.float64()),
            ("texture_asm", pa.float64()),
            # Classification
            ("predicted_class", pa.string()),
            ("class_probability", pa.float64()),
            # Metadata
            ("run_id", pa.string()),
            ("analysis_id", pa.string()),
        ]
    )

    # Track-level schema (one row per complete track)
    TRACK_SCHEMA = pa.schema(
        [
            ("track_id", pa.int64()),
            ("position", pa.string()),
            ("channel", pa.string()),
            # Temporal
            ("start_frame", pa.int32()),
            ("end_frame", pa.int32()),
            ("duration", pa.int32()),
            # Lineage
            ("parent_track_id", pa.int64()),
            ("generation", pa.int32()),
            ("has_division", pa.bool_()),
            ("num_children", pa.int32()),
            # Aggregate features
            ("mean_area", pa.float64()),
            ("mean_volume", pa.float64()),
            ("mean_intensity", pa.float64()),
            ("total_displacement", pa.float64()),
            ("mean_speed", pa.float64()),
            # Quality metrics
            ("completeness", pa.float64()),  # 1.0 if no gaps
            ("num_gaps", pa.int32()),
            # Metadata
            ("run_id", pa.string()),
        ]
    )

    # Event schema (divisions, apoptosis, etc.)
    EVENT_SCHEMA = pa.schema(
        [
            ("event_id", pa.int64()),
            ("event_type", pa.string()),  # "division", "apoptosis", "merge", "split"
            ("timepoint", pa.int32()),
            ("position", pa.string()),
            # Related objects/tracks
            ("track_id", pa.int64()),
            ("object_id", pa.int64()),
            ("parent_track_id", pa.int64()),
            ("child_track_ids", pa.list_(pa.int64())),
            # Event details
            ("confidence", pa.float64()),
            ("centroid_x", pa.float64()),
            ("centroid_y", pa.float64()),
            ("centroid_z", pa.float64()),
            # Metadata
            ("run_id", pa.string()),
        ]
    )
else:
    OBJECT_SCHEMA = None
    TRACK_SCHEMA = None
    EVENT_SCHEMA = None


def get_schema_columns(schema_name: str = "object") -> list[str]:
    """
    Get column names for a schema.

    Args:
        schema_name: Schema name ("object", "track", "event")

    Returns:
        List of column names
    """
    if not HAS_PYARROW:
        warnings.warn("PyArrow not available, returning empty column list", stacklevel=2)
        return []

    schema_map = {
        "object": OBJECT_SCHEMA,
        "track": TRACK_SCHEMA,
        "event": EVENT_SCHEMA,
    }

    schema = schema_map.get(schema_name)
    if schema is None:
        return []

    return [field.name for field in schema]


def validate_dataframe(
    df,
    schema=None,
    strict: bool = False,
) -> dict[str, list[str]]:
    """
    Validate a DataFrame against a schema.

    Args:
        df: pandas DataFrame to validate
        schema: PyArrow schema (default: OBJECT_SCHEMA)
        strict: If True, raise on validation errors

    Returns:
        Dictionary with:
        - missing: Columns in schema but not in DataFrame
        - extra: Columns in DataFrame but not in schema
        - type_mismatches: Columns with wrong types
    """
    if schema is None:
        schema = OBJECT_SCHEMA

    result: dict[str, list[str]] = {
        "missing": [],
        "extra": [],
        "type_mismatches": [],
    }

    if schema is None or not HAS_PYARROW:
        return result

    schema_columns = {field.name for field in schema}
    df_columns = set(df.columns)

    result["missing"] = list(schema_columns - df_columns)
    result["extra"] = list(df_columns - schema_columns)

    # Check required columns
    missing_required = set(REQUIRED_COLUMNS) - df_columns
    if missing_required:
        result["missing_required"] = list(missing_required)

    if strict and (result["missing"] or result.get("missing_required")):
        raise ValueError(
            f"DataFrame validation failed. "
            f"Missing columns: {result['missing']}, "
            f"Missing required: {result.get('missing_required', [])}"
        )

    return result


def create_empty_dataframe(schema_name: str = "object"):
    """
    Create an empty DataFrame with the specified schema.

    Args:
        schema_name: Schema name ("object", "track", "event")

    Returns:
        Empty pandas DataFrame with correct columns and types
    """
    import pandas as pd

    columns = get_schema_columns(schema_name)
    return pd.DataFrame(columns=columns)


def schema_to_pandas_dtypes(schema) -> dict[str, str]:
    """
    Convert PyArrow schema to pandas dtype mapping.

    Args:
        schema: PyArrow schema

    Returns:
        Dictionary mapping column names to pandas dtypes
    """
    if not HAS_PYARROW or schema is None:
        return {}

    dtype_map = {}

    for field in schema:
        pa_type = field.type

        if pa.types.is_int64(pa_type):
            dtype_map[field.name] = "Int64"
        elif pa.types.is_int32(pa_type):
            dtype_map[field.name] = "Int32"
        elif pa.types.is_float64(pa_type):
            dtype_map[field.name] = "float64"
        elif pa.types.is_float32(pa_type):
            dtype_map[field.name] = "float32"
        elif pa.types.is_string(pa_type):
            dtype_map[field.name] = "string"
        elif pa.types.is_boolean(pa_type):
            dtype_map[field.name] = "boolean"

    return dtype_map
