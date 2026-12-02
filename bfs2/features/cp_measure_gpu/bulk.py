"""
Bulk GPU-accelerated measurement functions.

This module provides wrapper functions to fetch GPU-accelerated measurement
functions in bulk, similar to the CPU bulk.py module.
"""

from collections.abc import Callable


def get_core_measurements_gpu(use_gpu: bool | None = None) -> dict[str, Callable]:
    """
    Get dictionary of GPU-accelerated core measurement functions.

    Parameters
    ----------
    use_gpu : bool, optional
        If True, return GPU functions. If False, return CPU functions.
        If None, auto-detect GPU availability.

    Returns
    -------
    dict
        Dictionary mapping measurement names to callable functions
    """
    from . import (
        GPU_AVAILABLE,
        get_ferret_gpu,
        get_granularity_gpu,
        get_intensity_gpu,
        get_radial_distribution_gpu,
        get_radial_zernikes_gpu,
        get_sizeshape_gpu,
        get_texture_gpu,
        get_zernike_gpu,
    )

    # If GPU not available, fall back to CPU (with warning if explicitly requested)
    if use_gpu is False or not GPU_AVAILABLE:
        if use_gpu is True and not GPU_AVAILABLE:
            import warnings

            warnings.warn(
                "GPU requested but not available, falling back to CPU",
                stacklevel=2,
            )
        from cp_measure.bulk import get_core_measurements

        return get_core_measurements()

    return {
        "radial_distribution": get_radial_distribution_gpu,
        "radial_zernikes": get_radial_zernikes_gpu,
        "intensity": get_intensity_gpu,
        "sizeshape": get_sizeshape_gpu,
        "zernike": get_zernike_gpu,
        "ferret": get_ferret_gpu,
        "texture": get_texture_gpu,
        "granularity": get_granularity_gpu,
    }


def get_correlation_measurements_gpu(use_gpu: bool | None = None) -> dict[str, Callable]:
    """
    Get dictionary of GPU-accelerated correlation measurement functions.

    Parameters
    ----------
    use_gpu : bool, optional
        If True, return GPU functions. If False, return CPU functions.
        If None, auto-detect GPU availability.

    Returns
    -------
    dict
        Dictionary mapping measurement names to callable functions
    """
    from . import (
        GPU_AVAILABLE,
        get_correlation_costes_gpu,
        get_correlation_manders_fold_gpu,
        get_correlation_overlap_gpu,
        get_correlation_pearson_gpu,
        get_correlation_rwc_gpu,
    )

    # If GPU not available, fall back to CPU (with warning if explicitly requested)
    if use_gpu is False or not GPU_AVAILABLE:
        if use_gpu is True and not GPU_AVAILABLE:
            import warnings

            warnings.warn(
                "GPU requested but not available, falling back to CPU",
                stacklevel=2,
            )
        from cp_measure.bulk import get_correlation_measurements

        return get_correlation_measurements()

    return {
        "costes": get_correlation_costes_gpu,
        "pearson": get_correlation_pearson_gpu,
        "manders_fold": get_correlation_manders_fold_gpu,
        "rwc": get_correlation_rwc_gpu,
        # Not "overlap": that key is the two-mask object overlap in the multimask registry.
        "coloc_overlap": get_correlation_overlap_gpu,
    }


def get_multimask_measurements_gpu(use_gpu: bool | None = None) -> dict[str, Callable]:
    """
    Get dictionary of GPU-accelerated multimask measurement functions.

    Parameters
    ----------
    use_gpu : bool, optional
        If True, return GPU functions. If False, return CPU functions.
        If None, auto-detect GPU availability.

    Returns
    -------
    dict
        Dictionary mapping measurement names to callable functions
    """
    from . import (
        GPU_AVAILABLE,
        measureobjectneighbors_gpu,
        measureobjectoverlap_gpu,
    )

    # If GPU not available, fall back to CPU (with warning if explicitly requested)
    if use_gpu is False or not GPU_AVAILABLE:
        if use_gpu is True and not GPU_AVAILABLE:
            import warnings

            warnings.warn(
                "GPU requested but not available, falling back to CPU",
                stacklevel=2,
            )
        from cp_measure.bulk import get_multimask_measurements

        return get_multimask_measurements()

    return {
        "overlap": measureobjectoverlap_gpu,
        "neighbors": measureobjectneighbors_gpu,
    }


def get_all_measurements_gpu(use_gpu: bool | None = None) -> dict[str, Callable]:
    """
    Get all GPU-accelerated measurement functions.

    Parameters
    ----------
    use_gpu : bool, optional
        If True, return GPU functions. If False, return CPU functions.
        If None, auto-detect GPU availability.

    Returns
    -------
    dict
        Dictionary mapping measurement names to callable functions
    """
    measurements = {}
    measurements.update(get_core_measurements_gpu(use_gpu))
    measurements.update(get_correlation_measurements_gpu(use_gpu))
    measurements.update(get_multimask_measurements_gpu(use_gpu))
    return measurements
