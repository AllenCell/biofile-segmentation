"""
BFS 2.0: 3D Nuclei Segmentation, Tracking, and Feature Extraction Pipeline

A modular, well-documented pipeline for automated 3D cell analysis.
"""

__version__ = "2.0.0"

from .config import (
    BFS2Configuration,
    ParameterManager,
    get_config_40x_widefield_h2b,
)
from .io import (
    ImageMetadata,
    auto_populate_config_from_file,
    extract_metadata,
)

__all__ = [
    '__version__',
    'BFS2Configuration',
    'ParameterManager',
    'get_config_40x_widefield_h2b',
    'extract_metadata',
    'ImageMetadata',
    'auto_populate_config_from_file',
]
