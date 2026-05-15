"""
BFS2 Postprocessing Module

Provides OME-Zarr conversion, network copy, and manifest generation utilities
for processed BFS data.

Components
----------
omezarr_converter : module
    Convert TIFF folders to OME-Zarr format
manifest_generator : module
    Generate YAML/CSV manifest files for converted data
"""

from .manifest_generator import (
    copy_to_network,
    generate_manifest,
)
from .omezarr_converter import (
    build_bfs_provenance,
    build_omero_channel,
    build_pyramid_metadata,
    convert_folder,
    convert_single_file,
    validate_ome_zarr_metadata,
    write_ome_metadata,
)
from .plugin_manifest import (
    discover_plugin_outputs,
    filter_nonraster_entries,
    filter_raster_entries,
    write_plugin_manifest,
)

__all__ = [
    "build_bfs_provenance",
    "build_omero_channel",
    "build_pyramid_metadata",
    "convert_folder",
    "convert_single_file",
    "copy_to_network",
    "discover_plugin_outputs",
    "filter_nonraster_entries",
    "filter_raster_entries",
    "generate_manifest",
    "validate_ome_zarr_metadata",
    "write_ome_metadata",
    "write_plugin_manifest",
]
