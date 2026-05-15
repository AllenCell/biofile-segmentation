"""I/O utilities for BFS 2.0."""

from .metadata_extractor import (
    ImageMetadata,
    auto_populate_config_from_file,
    extract_metadata,
)

__all__ = [
    'extract_metadata',
    'ImageMetadata',
    'auto_populate_config_from_file',
]
