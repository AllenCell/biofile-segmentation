"""
CSV serialization/deserialization for BFS2Configuration.
Handles conversion to/from the processing_parameters.csv format.
"""
import csv
import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from .parameter_schema import BFS2Configuration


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

    def save_csv(self, path: str, include_descriptions: bool = True):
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

        # Helper to add rows from a dataclass
        def add_stage(stage_name: str, obj: Any, descriptions: dict[str, str] = None):
            if not is_dataclass(obj):
                return

            for field in fields(obj):
                field_name = field.name
                field_value = getattr(obj, field_name)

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
                elif field.metadata and 'description' in field.metadata:
                    desc = field.metadata['description']
                elif field.type.__doc__:
                    # Try to extract from type hint
                    desc = str(field.type.__doc__).split('\n')[0][:100]

                rows.append([field_name, value_str, stage_name, desc])

        # Add metadata
        add_stage("metadata", self.config, {
            "timestamp": "Processing timestamp",
            "bfs2_version": "BFS 2.0 version",
            "pipeline_stages_run": "List of completed pipeline stages",
            "user": "User who ran the pipeline",
            "notes": "Additional notes"
        })

        # Add all stages
        stage_descriptions = self._get_stage_descriptions()
        for stage_name, stage_obj in [
            ("input", self.config.input),
            ("denoise", self.config.denoise),
            ("black_ref", self.config.black_ref),
            ("attenuation", self.config.attenuation),
            ("bleach", self.config.bleach),
            ("segmentation", self.config.segmentation),
            ("tracking", self.config.tracking),
            ("features", self.config.features),
            ("visualization", self.config.visualization),
        ]:
            add_stage(stage_name, stage_obj, stage_descriptions.get(stage_name, {}))

        # Write CSV
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print(f"✓ Saved parameters to: {path}")
        print(f"  Total parameters: {len(rows) - 1}")

    @classmethod
    def load_csv(cls, path: str) -> BFS2Configuration:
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

        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                stage = row['Stage']
                param = row['Parameter']
                value = row['Value']

                if stage not in params_by_stage:
                    params_by_stage[stage] = {}

                params_by_stage[stage][param] = value

        # Reconstruct config
        config = BFS2Configuration()

        # Helper to set fields with type conversion
        def set_fields(obj: Any, param_dict: dict[str, str]):
            if not is_dataclass(obj):
                return

            for field in fields(obj):
                if field.name not in param_dict:
                    continue

                value_str = param_dict[field.name]

                # Type conversion
                try:
                    if field.type is bool or field.type == 'bool':
                        value = value_str.lower() in ['true', '1', 'yes']
                    elif field.type is int or field.type == 'int':
                        value = int(value_str)
                    elif field.type is float or field.type == 'float':
                        value = float(value_str)
                    elif 'Optional' in str(field.type):
                        # Handle Optional types
                        if value_str.lower() in ['none', '']:
                            value = None
                        else:
                            # Try to infer type
                            try:
                                value = json.loads(value_str)
                            except (json.JSONDecodeError, ValueError):
                                value = value_str
                    elif 'List' in str(field.type) or 'Tuple' in str(field.type):
                        # Parse JSON for lists/tuples
                        try:
                            value = json.loads(value_str)
                        except (json.JSONDecodeError, ValueError):
                            value = eval(value_str)  # Fallback (be careful)
                    else:
                        # String or literal
                        value = value_str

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
            ("segmentation", config.segmentation),
            ("tracking", config.tracking),
            ("features", config.features),
            ("visualization", config.visualization),
        ]:
            if stage_name in params_by_stage:
                set_fields(stage_obj, params_by_stage[stage_name])

        print(f"✓ Loaded parameters from: {path}")
        return config

    def _get_stage_descriptions(self) -> dict[str, dict[str, str]]:
        """Get human-readable descriptions for parameters."""
        return {
            "input": {
                "input_path": "Path to raw data file or directory",
                "input_type": "File type (nd2, czi, ome_tiff, tiff_folder, auto)",
                "raw_pattern": "Filename pattern for TIFF directories",
                "scene": "Scene/position name or index",
                "channels": "List of channel indices to process",
                "voxel_size_xy_um": "XY pixel size in micrometers",
                "voxel_size_z_um": "Z step size in micrometers",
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
        }

    @classmethod
    def from_file_with_metadata(cls,
                                input_path: str,
                                preset: str = "standard",
                                scene: int | None = None) -> "ParameterManager":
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
