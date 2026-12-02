"""
CSV serialization/deserialization for BFS2Configuration.
Handles conversion to/from the processing_parameters.csv format.
"""

import ast
import csv
import json
import types
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from .parameter_schema import BFS2Configuration


def _is_optional_type(field_type) -> tuple[bool, type | None]:
    """
    Check if a type is Optional (Union with None) and return the inner type.

    Handles both:
    - typing.Optional[X] which is Union[X, None]
    - Python 3.10+ syntax: X | None

    Returns
    -------
    tuple[bool, type | None]
        (is_optional, inner_type) where inner_type is the non-None type if optional
    """
    origin = get_origin(field_type)

    # Handle typing.Union and types.UnionType (Python 3.10+ `X | Y` syntax)
    if origin is Union or isinstance(field_type, types.UnionType):
        args = get_args(field_type)
        # Optional[X] is Union[X, None], so check if None is in args
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1 and type(None) in args:
            return True, non_none_args[0]
    return False, None


def _is_list_or_tuple_type(field_type) -> bool:
    """
    Check if a type is a list or tuple (including generic forms).

    Handles both:
    - typing.List[X], typing.Tuple[X, ...]
    - Python 3.9+ syntax: list[X], tuple[X, ...]
    """
    origin = get_origin(field_type)
    if origin is not None:
        return origin in (list, tuple)
    return field_type in (list, tuple)


def _convert_value(field_type, value_str: str) -> Any:
    """
    Convert a string value to the appropriate Python type.

    Handles:
    - Basic types: bool, int, float, str
    - Optional/Union types with None
    - List and tuple types (parsed as JSON)
    """
    # Check for Optional types first
    is_optional, inner_type = _is_optional_type(field_type)
    if is_optional:
        if value_str.lower() in ["none", ""]:
            return None
        # Use inner type for conversion
        field_type = inner_type

    # Handle basic types
    if field_type is bool or field_type == "bool":
        normalized = value_str.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
        raise ValueError(f"Invalid boolean value '{value_str}'. Use one of: true/false, 1/0, yes/no.")
    elif field_type is int or field_type == "int":
        return int(value_str)
    elif field_type is float or field_type == "float":
        return float(value_str)
    elif _is_list_or_tuple_type(field_type):
        try:
            return json.loads(value_str)
        except (json.JSONDecodeError, ValueError):
            # Fallback for Python literal syntax (e.g., tuples: (1, 2, 3))
            try:
                return ast.literal_eval(value_str)
            except (ValueError, SyntaxError) as e:
                raise ValueError(
                    f"Cannot parse '{value_str}' as list/tuple. "
                    f"Use JSON syntax [1, 2, 3] or Python literal (1, 2, 3). Error: {e}"
                ) from e
    else:
        # String or other type - return as-is
        return value_str


class ParameterManager:
    """
    Manage parameter CSV files for reproducible processing.

    Examples
    --------
    >>> config = BFS2Configuration.from_defaults()
    >>> manager = ParameterManager(config)
    >>> manager.save_csv("processing_parameters.csv")
    >>>
    >>> # Later, reload
    >>> loaded_config = ParameterManager.load_csv("processing_parameters.csv")
    """

    def __init__(self, config: BFS2Configuration):
        self.config = config

    def save_csv(self, path: str | Path, include_descriptions: bool = True):
        """
        Save configuration to CSV.

        Format:
        Parameter, Value, Stage, Description
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = []

        # Add header
        rows.append(["Parameter", "Value", "Stage", "Description"])

        def add_stage(stage_name: str, obj: Any, descriptions: dict[str, str] = None):
            if not is_dataclass(obj):
                return

            for field in fields(obj):
                field_name = field.name
                field_value = getattr(obj, field_name)

                # Skip nested dataclass fields - they have their own stage
                # This prevents saving "segmentation: SegmentationParameters(...)"
                # as a string in the metadata stage
                if is_dataclass(field_value):
                    continue

                # Convert to string
                if isinstance(field_value, (list, tuple)):
                    value_str = json.dumps(field_value)
                elif isinstance(field_value, dict):
                    value_str = json.dumps(field_value)
                else:
                    value_str = str(field_value)

                # Get description
                desc = ""
                if include_descriptions and descriptions and field_name in descriptions:
                    desc = descriptions[field_name]
                elif field.metadata and "description" in field.metadata:
                    desc = field.metadata["description"]
                elif hasattr(field.type, "__doc__") and field.type.__doc__:
                    # Try to extract from type hint
                    desc = str(field.type.__doc__).split("\n")[0][:100]

                rows.append([field_name, value_str, stage_name, desc])

        # Add metadata
        add_stage(
            "metadata",
            self.config,
            {
                "timestamp": "Processing timestamp",
                "bfs2_version": "BFS 2.0 version",
                "pipeline_stages_run": "List of completed pipeline stages",
                "user": "User who ran the pipeline",
                "notes": "Additional notes",
            },
        )

        # Add all stages
        stage_descriptions = self._get_stage_descriptions()
        for stage_name, stage_obj in [
            ("input", self.config.input),
            ("denoise", self.config.denoise),
            ("black_ref", self.config.black_ref),
            ("attenuation", self.config.attenuation),
            ("bleach", self.config.bleach),
            ("crop", self.config.crop),
            ("segmentation", self.config.segmentation),
            ("tracking", self.config.tracking),
            ("features", self.config.features),
            ("visualization", self.config.visualization),
            ("classification", self.config.classification),
            ("profiling", self.config.profiling),
            ("qc", self.config.qc),
            ("plugins", self.config.plugins),
            ("postprocess", self.config.postprocess),
            ("analytics", self.config.analytics),
        ]:
            add_stage(stage_name, stage_obj, stage_descriptions.get(stage_name, {}))

        # Write CSV
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print(f"Saved parameters to: {path}")
        print(f"  Total parameters: {len(rows) - 1}")

    @classmethod
    def load_csv(cls, path: str | Path) -> BFS2Configuration:
        """
        Load configuration from CSV.

        Parameters
        ----------
        path : str
            Path to processing_parameters.csv

        Returns
        -------
        BFS2Configuration
            Loaded configuration
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Parameter CSV not found: {path}")

        # Read CSV into dict by stage
        params_by_stage: dict[str, dict[str, str]] = {}

        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stage = row["Stage"]
                param = row["Parameter"]
                value = row["Value"]

                if stage not in params_by_stage:
                    params_by_stage[stage] = {}

                params_by_stage[stage][param] = value

        # Reconstruct config
        config = BFS2Configuration()

        def set_fields(obj: Any, param_dict: dict[str, str]):
            if not is_dataclass(obj):
                return

            # Use get_type_hints() to resolve stringified annotations
            # (from `from __future__ import annotations`)
            try:
                type_hints = get_type_hints(type(obj))
            except Exception:
                type_hints = {}

            for field in fields(obj):
                if field.name not in param_dict:
                    continue

                value_str = param_dict[field.name]

                # Get the resolved type (or fall back to field.type if not in hints)
                field_type = type_hints.get(field.name, field.type)

                # Type conversion using helper function
                try:
                    value = _convert_value(field_type, value_str)
                    setattr(obj, field.name, value)

                except Exception as e:
                    print(f"Warning: Could not set {field.name} = {value_str}: {e}")

        # Set all stages
        for stage_name, stage_obj in [
            ("metadata", config),
            ("input", config.input),
            ("denoise", config.denoise),
            ("black_ref", config.black_ref),
            ("attenuation", config.attenuation),
            ("bleach", config.bleach),
            ("crop", config.crop),
            ("segmentation", config.segmentation),
            ("tracking", config.tracking),
            ("features", config.features),
            ("visualization", config.visualization),
            ("classification", config.classification),
            ("profiling", config.profiling),
            ("qc", config.qc),
            ("plugins", config.plugins),
            ("postprocess", config.postprocess),
            ("analytics", config.analytics),
        ]:
            if stage_name in params_by_stage:
                set_fields(stage_obj, params_by_stage[stage_name])

        print(f"Loaded parameters from: {path}")
        return config

    def _get_stage_descriptions(self) -> dict[str, dict[str, str]]:
        """Get human-readable descriptions for parameters."""
        return {
            "input": {
                "input_path": "Path to raw data file or directory",
                "input_type": "File type (auto, tiff_folder, nd2, czi, ome_tiff, tiff, ome_zarr, zarr, lif, dv, sldy, bioformats)",
                "nd2_reader_mode": "ND2 reader mode (nd2_direct or auto)",
                "raw_pattern": "Filename pattern for TIFF directories",
                "tiff_scene_layout": "TIFF-folder scene layout (auto, single_scene, flat_multi_scene, subdir_per_scene)",
                "tiff_filename_regex": "Custom regex for TIFF filename parsing (empty = default preset)",
                "scene": "Scene/position name or index",
                "channels": "List of channel indices to process",
                "voxel_size_xy_um": "XY pixel size in micrometers",
                "voxel_size_z_um": "Z step size in micrometers",
            },
            "crop": {
                "crop_enabled": "Enable 3D bounding box crop (ROI detection)",
                "crop_percentage": "Percentage of detected ROI to keep",
                "crop_xy_only": "Only crop XY dimensions, keep full Z",
                "crop_use_gpu": "Use GPU for ROI detection",
                "crop_roi_channel": "Channel to use for ROI detection",
                "crop_threshold_mode": "Threshold mode (Auto, Percentile, Manual)",
                "crop_threshold_percentile": "Percentile for threshold (if mode=Percentile)",
                "crop_threshold_manual": "Manual threshold value (if mode=Manual)",
            },
            "segmentation": {
                "nuclei_seg_model": "Path to Cellpose model file",
                "diameter": "Expected nucleus diameter (auto if None)",
                "seg_method": "3d or 2d_stitch",
                "seg_enable_merged": "Enable merge detection and re-segmentation",
            },
            "tracking": {
                "search_radius": "Max search distance in pixels (auto = estimate)",
                "global_window": "Sliding window size (0 = local matching)",
                "max_jump_factor": "Max displacement per frame (× avg diameter)",
                "z_scale": "Z anisotropy weight for distance calculations",
            },
            "features": {
                "gpu_metrics": "List of metrics to compute on GPU",
                "norm": "Intensity normalization mode",
                "workers": "Number of parallel workers",
            },
            "analytics": {
                "analytics_catalog_dir": "Override location for the global feature catalog (default: ~/.bfs2/catalog)",
                "analytics_auto_register": "Auto-register feature runs to the catalog after run_features() completes",
                "analytics_default_union_mode": "DuckDB union mode for cross-run aggregation: all | by_name | intersect",
            },
        }

    @classmethod
    def from_file_with_metadata(
        cls, input_path: str, preset: str = "standard", scene: int | None = None
    ) -> "ParameterManager":
        """
        Create parameter manager with auto-detected metadata.

        Parameters
        ----------
        input_path : str
            Path to microscopy file (ND2, CZI, etc.)
        preset : str
            Configuration preset name
        scene : int, optional
            Scene index for multi-scene files

        Returns
        -------
        ParameterManager
            Manager with auto-populated configuration

        Examples
        --------
        >>> manager = ParameterManager.from_file_with_metadata(
        ...     "experiment.nd2",
        ...     preset="standard",
        ...     scene=2
        ... )
        >>> manager.config.input.voxel_size_xy_um
        0.163  # Auto-detected from file
        """
        from ..io import auto_populate_config_from_file
        from .parameter_schema import BFS2Configuration

        # Create config from preset
        config = BFS2Configuration.from_defaults(preset)

        # Auto-populate from file metadata
        auto_populate_config_from_file(config, input_path, scene)

        return cls(config)
