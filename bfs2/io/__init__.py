"""
I/O utilities for BFS 2.0.

This package provides:
- Metadata extraction from microscopy files
- Run manifest generation for provenance
- Feature table I/O (Parquet/CSV)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# Lazy imports
_LAZY_IMPORTS = {
    # Supported input formats
    "NEVER_IMAGE_EXTENSIONS": (".formats", "NEVER_IMAGE_EXTENSIONS"),
    "SUPPORTED_EXTENSIONS": (".formats", "SUPPORTED_EXTENSIONS"),
    "DEFAULT_INPUT_PATTERNS": (".formats", "DEFAULT_INPUT_PATTERNS"),
    "detect_file_type": (".formats", "detect_file_type"),
    "is_supported_image_path": (".formats", "is_supported_image_path"),
    "is_directory_format": (".formats", "is_directory_format"),
    "missing_plugin_hint": (".formats", "missing_plugin_hint"),
    "describe_installed_plugins": (".formats", "describe_installed_plugins"),
    # Metadata
    "ImageMetadata": (".metadata_extractor", "ImageMetadata"),
    "extract_metadata": (".metadata_extractor", "extract_metadata"),
    "auto_populate_config_from_file": (".metadata_extractor", "auto_populate_config_from_file"),
    # CZI channel metadata (rich provenance for OME-Zarr)
    "CZIChannelMetadata": (".czi_channel_metadata", "CZIChannelMetadata"),
    "CZIAcquisitionMetadata": (".czi_channel_metadata", "CZIAcquisitionMetadata"),
    "parse_czi_xml_metadata": (".czi_channel_metadata", "parse_czi_xml_metadata"),
    "extract_czi_metadata": (".czi_channel_metadata", "extract_czi_metadata"),
    "merge_channel_metadata": (".czi_channel_metadata", "merge_channel_metadata"),
    # ND2 channel metadata (rich provenance for OME-Zarr)
    "ND2ChannelMetadata": (".nd2_channel_metadata", "ND2ChannelMetadata"),
    "ND2AcquisitionMetadata": (".nd2_channel_metadata", "ND2AcquisitionMetadata"),
    "extract_nd2_metadata": (".nd2_channel_metadata", "extract_nd2_metadata"),
    "merge_nd2_channel_metadata": (".nd2_channel_metadata", "merge_nd2_channel_metadata"),
    # Remote file utilities
    "get_remote_path_and_kwargs": (".remote_file_utils", "get_remote_path_and_kwargs"),
    "get_bioimage_kwargs": (".remote_file_utils", "get_bioimage_kwargs"),
    "get_file_extension": (".remote_file_utils", "get_file_extension"),
    "get_nd2_metadata_remote": (".remote_file_utils", "get_nd2_metadata_remote"),
    "RemoteND2Reader": (".remote_file_utils", "RemoteND2Reader"),
    # Manifest
    "RunManifest": (".manifest", "RunManifest"),
    "write_run_manifest": (".manifest", "write_run_manifest"),
    "load_run_manifest": (".manifest", "load_run_manifest"),
    "hash_config": (".manifest", "hash_config"),
    "get_git_info": (".manifest", "get_git_info"),
    "get_gpu_info": (".manifest", "get_gpu_info"),
    # Feature schemas
    "OBJECT_SCHEMA": (".feature_schema", "OBJECT_SCHEMA"),
    "TRACK_SCHEMA": (".feature_schema", "TRACK_SCHEMA"),
    "EVENT_SCHEMA": (".feature_schema", "EVENT_SCHEMA"),
    "KEY_COLUMNS": (".feature_schema", "KEY_COLUMNS"),
    "REQUIRED_COLUMNS": (".feature_schema", "REQUIRED_COLUMNS"),
    "validate_dataframe": (".feature_schema", "validate_dataframe"),
    "get_schema_columns": (".feature_schema", "get_schema_columns"),
    "create_empty_dataframe": (".feature_schema", "create_empty_dataframe"),
    "schema_to_pandas_dtypes": (".feature_schema", "schema_to_pandas_dtypes"),
    # Feature writers
    "FeatureTableWriter": (".feature_writer", "FeatureTableWriter"),
    "ParquetDatasetWriter": (".feature_writer", "ParquetDatasetWriter"),
    "CsvChunkWriter": (".feature_writer", "CsvChunkWriter"),
    "create_writer": (".feature_writer", "create_writer"),
    "export_parquet_to_csv": (".feature_writer", "export_parquet_to_csv"),
}

if TYPE_CHECKING:
    from .czi_channel_metadata import (
        CZIAcquisitionMetadata,
        CZIChannelMetadata,
        extract_czi_metadata,
        merge_channel_metadata,
        parse_czi_xml_metadata,
    )
    from .feature_schema import (
        EVENT_SCHEMA,
        KEY_COLUMNS,
        OBJECT_SCHEMA,
        REQUIRED_COLUMNS,
        TRACK_SCHEMA,
        create_empty_dataframe,
        get_schema_columns,
        schema_to_pandas_dtypes,
        validate_dataframe,
    )
    from .feature_writer import (
        CsvChunkWriter,
        FeatureTableWriter,
        ParquetDatasetWriter,
        create_writer,
        export_parquet_to_csv,
    )
    from .manifest import (
        RunManifest,
        get_git_info,
        get_gpu_info,
        hash_config,
        load_run_manifest,
        write_run_manifest,
    )
    from .metadata_extractor import (
        ImageMetadata,
        auto_populate_config_from_file,
        extract_metadata,
    )
    from .nd2_channel_metadata import (
        ND2AcquisitionMetadata,
        ND2ChannelMetadata,
        extract_nd2_metadata,
        merge_nd2_channel_metadata,
    )
    from .remote_file_utils import (
        RemoteND2Reader,
        get_bioimage_kwargs,
        get_file_extension,
        get_nd2_metadata_remote,
        get_remote_path_and_kwargs,
    )


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys())


__all__ = list(_LAZY_IMPORTS.keys())
