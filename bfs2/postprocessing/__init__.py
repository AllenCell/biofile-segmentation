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
    convert_folder,
    convert_single_file,
)

__all__ = [
    "convert_folder",
    "convert_single_file",
    "generate_manifest",
    "copy_to_network",
]
