"""
GPU-accelerated measurement functions for cp_measure.

This module provides CuPy-based GPU acceleration for all measurement types.
Functions gracefully fall back to CPU (NumPy) implementations when GPU is unavailable.

Usage:
    from bfs2.features.cp_measure_gpu import get_intensity_gpu, get_sizeshape_gpu

    # Automatically uses GPU if available
    results = get_intensity_gpu(masks, pixels)

    # Force CPU mode
    results = get_intensity_gpu(masks, pixels, use_gpu=False)

Installation:
    pip install cupy-cuda13x>=14.0.0  # CuPy 14.x with CUDA 13.x
"""

from .backend import (
    GPU_AVAILABLE,
    GPUMemoryManager,
    ensure_numpy,
    get_array_module_from_array,
    to_cpu,
    to_gpu,
)
from .measurecolocalization import (
    get_correlation_costes_gpu,
    get_correlation_manders_fold_gpu,
    get_correlation_overlap_gpu,
    get_correlation_pearson_gpu,
    get_correlation_rwc_gpu,
)
from .measuregranularity import get_granularity_gpu

# Core measurements
from .measureobjectintensity import get_intensity_gpu
from .measureobjectintensitydistribution import (
    get_radial_distribution_gpu,
    get_radial_zernikes_gpu,
)
from .measureobjectsizeshape import (
    get_ferret_gpu,
    get_sizeshape_gpu,
    get_zernike_gpu,
)
from .measuretexture import get_texture_gpu

# Multimask measurements
from .multimask import (
    measureobjectneighbors_gpu,
    measureobjectoverlap_gpu,
)

__all__ = [
    # Backend utilities
    "GPU_AVAILABLE",
    "get_array_module_from_array",
    "to_gpu",
    "to_cpu",
    "ensure_numpy",
    "GPUMemoryManager",
    # Core measurements
    "get_intensity_gpu",
    "get_texture_gpu",
    "get_sizeshape_gpu",
    "get_zernike_gpu",
    "get_ferret_gpu",
    "get_granularity_gpu",
    "get_radial_distribution_gpu",
    "get_radial_zernikes_gpu",
    "get_correlation_pearson_gpu",
    "get_correlation_manders_fold_gpu",
    "get_correlation_rwc_gpu",
    "get_correlation_costes_gpu",
    "get_correlation_overlap_gpu",
    # Multimask
    "measureobjectneighbors_gpu",
    "measureobjectoverlap_gpu",
]
