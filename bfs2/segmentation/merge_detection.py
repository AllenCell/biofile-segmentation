"""
GPU-accelerated merged nuclei detection (CROWN JEWEL).

This module implements sophisticated multi-criteria detection of merged/touching nuclei
using volume analysis, Z-intensity profile peak detection, and shape features.

Algorithm:
1. Calculate per-object volumes using GPU bincount
2. Compute median volume for normalization
3. For each object exceeding volume threshold:
   a. Extract Z-intensity profile (mean intensity per slice within mask)
   b. Apply Gaussian smoothing (sigma=1.0)
   c. Find peaks with height/prominence/distance thresholds
   d. Calculate valley depths between peaks
   e. Compute shape features (Z-elongation, XY diameter)
   f. Calculate composite merge score
   g. Classify as merged if meets criteria

Classification Logic:
is_merged = (normalized_volume >= 2.0) AND (z_peak_count >= 2 OR merge_score >= 0.4)

Original source: lines 1996-2677
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def find_peaks_gpu(signal_gpu, height_ratio: float = 0.15, prominence_ratio: float = 0.1, distance: int = 4):
    """
    GPU-accelerated peak finding using CuPy.

    Parameters
    ----------
    signal_gpu : cupy.ndarray
        Input signal on GPU
    height_ratio : float, optional
        Minimum peak height as ratio of signal max (default: 0.15)
    prominence_ratio : float, optional
        Minimum prominence as ratio of signal max (default: 0.1)
    distance : int, optional
        Minimum distance between peaks in slices (default: 4)

    Returns
    -------
    peaks : cupy.ndarray
        Array of peak indices (int32)

    Notes
    -----
    Original implementation: lines 2029-2064

    Falls back to CPU scipy.signal.find_peaks if GPU fails.

    Examples
    --------
    >>> import cupy as cp
    >>> signal = cp.array([0, 1, 0, 2, 0, 3, 0], dtype=cp.float32)
    >>> peaks = find_peaks_gpu(signal, height_ratio=0.5, distance=2)
    >>> cp.asnumpy(peaks)
    array([5], dtype=int32)
    """
    try:
        import cupy as cp
        from cupyx.scipy.signal import find_peaks as cp_find_peaks

        signal_max = cp.max(signal_gpu)
        if signal_max == 0:
            return cp.array([], dtype=cp.int32)

        height = float(height_ratio) * float(signal_max)
        prominence = float(prominence_ratio) * float(signal_max)

        peaks, _ = cp_find_peaks(signal_gpu, height=height, distance=distance, prominence=prominence)
        return peaks.astype(cp.int32)

    except Exception as e:
        logger.warning(f"GPU peak finding failed: {e}, using fallback")
        # Fallback to SciPy (CPU)
        import cupy as cp

        signal_cpu = cp.asnumpy(signal_gpu)
        from scipy.signal import find_peaks

        peaks, _ = find_peaks(
            signal_cpu,
            height=height_ratio * np.max(signal_cpu),
            distance=distance,
            prominence=prominence_ratio * np.max(signal_cpu),
        )
        return cp.asarray(peaks)


def analyze_z_intensity_profile_gpu(
    volume_gpu,
    mask_gpu,
    obj_id: int,
    merged_smoothing_sigma: float = 1.0,
    merged_peak_height_ratio: float = 0.15,
    merged_peak_prominence_ratio: float = 0.1,
    merged_peak_distance: int = 4,
) -> dict[str, Any] | None:
    """
    GPU-accelerated Z-intensity profile analysis for a specific object.

    Parameters
    ----------
    volume_gpu : cupy.ndarray
        Input 3D volume on GPU (Z,Y,X)
    mask_gpu : cupy.ndarray
        Segmentation mask on GPU (Z,Y,X)
    obj_id : int
        Object ID to analyze
    merged_smoothing_sigma : float, optional
        Gaussian smoothing sigma for Z-profile (default: 1.0)
    merged_peak_height_ratio : float, optional
        Minimum peak height ratio (default: 0.15)
    merged_peak_prominence_ratio : float, optional
        Minimum peak prominence ratio (default: 0.1)
    merged_peak_distance : int, optional
        Minimum distance between peaks (default: 4)

    Returns
    -------
    z_stats : dict or None
        Dictionary with analysis results (CPU arrays for compatibility):
        - z_profile: Mean intensity per slice
        - z_profile_smooth: Smoothed profile
        - peaks: Peak indices
        - peak_count: Number of peaks
        - mean_peak_distance: Mean distance between peaks
        - max_valley_depth: Maximum valley depth between peaks
        - mean_valley_depth: Mean valley depth
        - z_min, z_max: Z range of object

    Notes
    -----
    Original implementation: lines 2066-2151

    Valley depth = (lower_peak - valley_min) / lower_peak

    Examples
    --------
    >>> import cupy as cp
    >>> vol = cp.random.randint(0, 10000, (50, 512, 512), dtype=cp.uint16)
    >>> mask = cp.random.randint(0, 100, (50, 512, 512), dtype=cp.uint16)
    >>> z_stats = analyze_z_intensity_profile_gpu(vol, mask, obj_id=42)
    >>> if z_stats is not None:
    ...     print(f"Peaks found: {z_stats['peak_count']}")
    """
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cp_ndimage

        # Extract object mask and z-range
        obj_mask = mask_gpu == obj_id
        z_indices = cp.where(obj_mask)[0]
        if z_indices.size == 0:
            return None

        z_min, z_max = int(z_indices.min()), int(z_indices.max())

        # Vectorized per-slice mean within mask
        # Sum over (y,x)
        masked = volume_gpu[z_min : z_max + 1] * obj_mask[z_min : z_max + 1]
        sum_xy = masked.sum(axis=(1, 2)).astype(cp.float32)
        cnt_xy = obj_mask[z_min : z_max + 1].sum(axis=(1, 2)).astype(cp.float32)

        # Safe division
        z_profile = cp.zeros_like(sum_xy, dtype=cp.float32)
        valid = cnt_xy > 0
        z_profile[valid] = sum_xy[valid] / cnt_xy[valid]

        if z_profile.size < 3:
            return None

        # Apply Gaussian smoothing on GPU
        z_profile_smooth = cp_ndimage.gaussian_filter1d(z_profile, sigma=merged_smoothing_sigma)

        # Find peaks using GPU implementation
        peaks = find_peaks_gpu(
            z_profile_smooth, merged_peak_height_ratio, merged_peak_prominence_ratio, merged_peak_distance
        )

        # Calculate peak statistics
        peak_count = len(peaks)
        mean_peak_distance = 0.0
        if peak_count > 1:
            peak_distances = cp.diff(peaks)
            mean_peak_distance = float(cp.mean(peak_distances))

        # Calculate valley depths
        valley_depths = []
        if peak_count > 1:
            for i in range(peak_count - 1):
                start_idx = int(peaks[i])
                end_idx = int(peaks[i + 1])
                valley_region = z_profile_smooth[start_idx : end_idx + 1]
                valley_min = float(cp.min(valley_region))

                peak_values = [float(z_profile_smooth[peaks[i]]), float(z_profile_smooth[peaks[i + 1]])]
                lower_peak = min(peak_values)
                if lower_peak > 0:
                    valley_depth = (lower_peak - valley_min) / lower_peak
                    valley_depths.append(valley_depth)

        max_valley_depth = max(valley_depths) if valley_depths else 0
        mean_valley_depth = np.mean(valley_depths) if valley_depths else 0

        # Transfer results to CPU for compatibility
        return {
            "z_profile": cp.asnumpy(z_profile),
            "z_profile_smooth": cp.asnumpy(z_profile_smooth),
            "peaks": cp.asnumpy(peaks),
            "peak_count": peak_count,
            "mean_peak_distance": mean_peak_distance,
            "max_valley_depth": max_valley_depth,
            "mean_valley_depth": mean_valley_depth,
            "z_min": z_min,
            "z_max": z_max,
        }

    except Exception as e:
        logger.warning(f"GPU Z-profile analysis failed: {e}")
        return None


def calculate_merge_score_gpu(volume_stats: dict[str, Any], z_stats: dict[str, Any], normalized_volume: float) -> float:
    """
    Calculate merge score indicating likelihood of merged nuclei.

    Merge Score Formula:
    - volume_component = max(0, (normalized_volume - 1.0) * 0.4)
    - peak_component = min(1.0, (peak_count - 1) * 0.5 + valley_depth * 5 + distance_ratio)
    - shape_component = min(0.5, (elongation_ratio - 1.2) * 0.5)
    - merge_score = volume_component + peak_component + shape_component

    Parameters
    ----------
    volume_stats : dict
        Dictionary with volume statistics:
        - area: Voxel count
        - bbox: Bounding box
        - xy_diameter: XY diameter
        - z_elongation_ratio: Z height / XY diameter
    z_stats : dict
        Dictionary with Z-profile analysis results:
        - peak_count: Number of Z-intensity peaks
        - mean_peak_distance: Mean distance between peaks
        - max_valley_depth: Maximum valley depth
    normalized_volume : float
        Volume normalized by median

    Returns
    -------
    merge_score : float
        Composite merge score (0-2+ scale, typical range 0-1.5)

    Notes
    -----
    Original implementation: lines 2275-2319

    Higher scores indicate higher likelihood of merged nuclei.

    Examples
    --------
    >>> volume_stats = {'z_elongation_ratio': 1.5, 'xy_diameter': 20}
    >>> z_stats = {'peak_count': 3, 'max_valley_depth': 0.4, 'mean_peak_distance': 8}
    >>> normalized_volume = 2.5
    >>> score = calculate_merge_score_gpu(volume_stats, z_stats, normalized_volume)
    >>> score > 0.4  # Likely merged
    True
    """
    if z_stats is None:
        return 0.0

    # Component 1: Volume-based score
    volume_component = max(0, (normalized_volume - 1.0) * 0.4)

    # Component 2: Z-peak analysis
    peak_component = 0.0
    peak_count = z_stats["peak_count"]

    if peak_count > 1:
        peak_component = min(1.0, (peak_count - 1) * 0.5)

        # Add valley depth contribution
        valley_depth = z_stats["max_valley_depth"]
        if valley_depth > 0:
            peak_component += min(0.5, valley_depth * 5)

        # Add peak distance contribution
        mean_peak_distance = z_stats["mean_peak_distance"]
        xy_diameter = volume_stats.get("xy_diameter", 1)
        if mean_peak_distance > 0 and xy_diameter > 0:
            distance_ratio = mean_peak_distance / xy_diameter
            peak_component += min(0.5, distance_ratio)

        peak_component = min(1.0, peak_component)

    # Component 3: Shape analysis
    shape_component = 0.0
    elongation_ratio = volume_stats.get("z_elongation_ratio", 1.0)
    if elongation_ratio > 1.2:
        shape_component = min(0.5, (elongation_ratio - 1.2) * 0.5)

    return volume_component + peak_component + shape_component


def _bbox_z_bounds_finite(z_min, z_max) -> bool:
    """Return True when both Z bbox bounds are finite.

    Empty-object labels keep their initialized sentinels (+inf for z_min,
    -inf for z_max). This check must run on the raw float bounds BEFORE any
    ``.astype(int)`` cast, because casting ±inf to int yields a garbage
    integer that silently passes an ``== inf`` comparison (S3).
    """
    return bool(np.isfinite(z_min) and np.isfinite(z_max))


def _compute_object_stats_vectorized(mask_gpu, volume_gpu):
    """
    Compute volumes and bounding boxes for ALL objects in a single pass.

    Uses vectorized bincount and minimum.at/maximum.at operations
    following the pattern from gpu_measurements.py.

    Parameters
    ----------
    mask_gpu : cupy.ndarray
        Segmentation mask on GPU (Z,Y,X)
    volume_gpu : cupy.ndarray
        Input volume on GPU (Z,Y,X)

    Returns
    -------
    tuple
        (volumes_all, z_min_all, z_max_all, y_min_all, y_max_all, x_min_all, x_max_all, max_label)
        All arrays indexed by label ID.
    """
    import cupy as cp

    Z, Y, X = mask_gpu.shape

    # Flatten and get coordinates
    mask_flat = mask_gpu.ravel().astype(cp.int32)

    # Find max label
    max_label = int(cp.max(mask_flat).get())
    if max_label == 0:
        return None

    # ALL volumes in one operation
    volumes_all = cp.bincount(mask_flat, minlength=max_label + 1)

    # Create coordinate arrays for non-zero voxels only (memory efficient)
    fg_indices = cp.nonzero(mask_flat)[0]
    if fg_indices.size == 0:
        return None

    labels_fg = mask_flat[fg_indices]

    # Compute z, y, x from flat indices
    z_fg = (fg_indices // (Y * X)).astype(cp.float32)
    y_fg = ((fg_indices % (Y * X)) // X).astype(cp.float32)
    x_fg = (fg_indices % X).astype(cp.float32)

    # Initialize bbox arrays with inf/-inf
    z_min_all = cp.full((max_label + 1,), cp.inf, dtype=cp.float32)
    z_max_all = cp.full((max_label + 1,), -cp.inf, dtype=cp.float32)
    y_min_all = cp.full((max_label + 1,), cp.inf, dtype=cp.float32)
    y_max_all = cp.full((max_label + 1,), -cp.inf, dtype=cp.float32)
    x_min_all = cp.full((max_label + 1,), cp.inf, dtype=cp.float32)
    x_max_all = cp.full((max_label + 1,), -cp.inf, dtype=cp.float32)

    # ALL bboxes in one operation each
    cp.minimum.at(z_min_all, labels_fg, z_fg)
    cp.maximum.at(z_max_all, labels_fg, z_fg)
    cp.minimum.at(y_min_all, labels_fg, y_fg)
    cp.maximum.at(y_max_all, labels_fg, y_fg)
    cp.minimum.at(x_min_all, labels_fg, x_fg)
    cp.maximum.at(x_max_all, labels_fg, x_fg)

    return (volumes_all, z_min_all, z_max_all, y_min_all, y_max_all, x_min_all, x_max_all, max_label)


def _batch_z_profiles(volume_gpu, mask_gpu, max_label):
    """
    Compute Z-intensity profiles for ALL objects simultaneously.

    Uses (label, z) pair encoding with bincount for efficient batch computation.

    Parameters
    ----------
    volume_gpu : cupy.ndarray
        Input volume on GPU (Z,Y,X)
    mask_gpu : cupy.ndarray
        Segmentation mask on GPU (Z,Y,X)
    max_label : int
        Maximum label ID in the mask

    Returns
    -------
    tuple
        (z_profiles, z_profiles_smooth) - both shape (max_label+1, n_z)
        Mean intensity per (label, z-slice) and Gaussian smoothed version.
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cp_ndimage

    Z, Y, X = volume_gpu.shape

    # Flatten arrays
    mask_flat = mask_gpu.ravel().astype(cp.int64)
    volume_flat = volume_gpu.ravel().astype(cp.float32)

    # Get foreground indices
    fg_indices = cp.nonzero(mask_flat)[0]
    if fg_indices.size == 0:
        return None, None

    labels_fg = mask_flat[fg_indices]
    intensities_fg = volume_flat[fg_indices]

    # Compute z-coordinates from flat indices
    z_fg = fg_indices // (Y * X)

    # Encode (label, z) pairs as single integer
    # pair = label * key_base + z. z_fg is in [0, Z-1] so stride Z matches the
    # (max_label+1, Z) reshape below (using Z+1 would over-allocate by one row's
    # worth and break the reshape).
    key_base = Z
    pairs = labels_fg * key_base + z_fg

    # Single bincount for ALL (label, z) intensity sums
    n_pairs = (max_label + 1) * key_base
    intensity_sums = cp.bincount(pairs, weights=intensities_fg, minlength=n_pairs)
    pixel_counts = cp.bincount(pairs, minlength=n_pairs)

    # Reshape to (max_label+1, n_z) matrices
    intensity_sums = intensity_sums.reshape((max_label + 1, Z))
    pixel_counts = pixel_counts.reshape((max_label + 1, Z))

    # Mean profiles with safe division
    z_profiles = cp.where(pixel_counts > 0, intensity_sums / pixel_counts.astype(cp.float32), cp.float32(0))

    # Batch Gaussian smoothing across all profiles (axis=1 is Z dimension)
    z_profiles_smooth = cp_ndimage.gaussian_filter1d(z_profiles.astype(cp.float32), sigma=1.0, axis=1)

    return z_profiles, z_profiles_smooth


def _batch_z_profiles_for_candidates(volume_gpu, mask_gpu, candidate_ids):
    """Compute smoothed Z-profiles for ONLY the candidate labels (S7/S11).

    ``_batch_z_profiles`` allocates a dense ``(max_label + 1, Z)`` matrix and
    transfers the whole thing to the host even though only ~10-50 candidate rows
    are ever analyzed. This builds a compact ``(n_candidates, Z)`` matrix by
    remapping candidate label IDs to contiguous rows, and transfers only those
    rows.

    Numerical parity: the per-``(label, z)`` intensity means come from the exact
    same bincount reduction, and ``gaussian_filter1d`` is applied along the Z
    axis independently per row, so each candidate's smoothed profile is
    bit-identical to the corresponding row of the dense matrix.

    Parameters
    ----------
    volume_gpu : cupy.ndarray
        Input volume on GPU (Z, Y, X).
    mask_gpu : cupy.ndarray
        Segmentation mask on GPU (Z, Y, X).
    candidate_ids : cupy.ndarray
        1D array of candidate label IDs to profile.

    Returns
    -------
    tuple
        (z_profiles_smooth_cpu, id_to_row) where ``z_profiles_smooth_cpu`` is a
        host ``(n_candidates, Z)`` float32 array and ``id_to_row`` maps a label
        ID to its row index. Returns ``(None, None)`` when there are no
        candidates.
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cp_ndimage

    Z, Y, X = volume_gpu.shape

    candidate_ids = cp.asarray(candidate_ids).astype(cp.int64)
    n_cand = int(candidate_ids.size)
    if n_cand == 0:
        return None, None

    max_label = int(mask_gpu.max())

    # label_id -> compact row index in [0, n_cand); -1 for non-candidate labels.
    remap = cp.full(max_label + 1, -1, dtype=cp.int64)
    remap[candidate_ids] = cp.arange(n_cand, dtype=cp.int64)

    mask_flat = mask_gpu.ravel().astype(cp.int64)
    volume_flat = volume_gpu.ravel().astype(cp.float32)

    fg_indices = cp.nonzero(mask_flat)[0]
    if fg_indices.size == 0:
        return None, None

    rows_all = remap[mask_flat[fg_indices]]
    keep = rows_all >= 0

    if not bool(keep.any()):
        # No candidate voxels at all -> all-zero profiles (smoothing preserves 0).
        z_profiles_smooth = cp.zeros((n_cand, Z), dtype=cp.float32)
    else:
        rows = rows_all[keep]
        kept_fg = fg_indices[keep]
        z_fg = kept_fg // (Y * X)
        intensities_fg = volume_flat[kept_fg]

        # pair = row * Z + z (same stride convention as the dense path).
        pairs = rows * Z + z_fg
        n_pairs = n_cand * Z
        intensity_sums = cp.bincount(pairs, weights=intensities_fg, minlength=n_pairs)
        pixel_counts = cp.bincount(pairs, minlength=n_pairs)

        intensity_sums = intensity_sums.reshape((n_cand, Z))
        pixel_counts = pixel_counts.reshape((n_cand, Z))

        z_profiles = cp.where(pixel_counts > 0, intensity_sums / pixel_counts.astype(cp.float32), cp.float32(0))
        z_profiles_smooth = cp_ndimage.gaussian_filter1d(z_profiles.astype(cp.float32), sigma=1.0, axis=1)

    z_profiles_smooth_cpu = cp.asnumpy(z_profiles_smooth)
    candidate_ids_cpu = cp.asnumpy(candidate_ids)
    id_to_row = {int(lbl): i for i, lbl in enumerate(candidate_ids_cpu)}
    return z_profiles_smooth_cpu, id_to_row


def _analyze_z_profile_batch(
    z_profile_smooth,
    z_min: int,
    z_max: int,
    merged_peak_height_ratio: float = 0.15,
    merged_peak_prominence_ratio: float = 0.1,
    merged_peak_distance: int = 4,
) -> dict[str, Any] | None:
    """
    Analyze a single Z-profile (CPU operation on small array).

    Parameters
    ----------
    z_profile_smooth : np.ndarray
        Smoothed Z-profile (1D array, CPU)
    z_min, z_max : int
        Z-range of the object
    merged_peak_height_ratio : float
        Minimum peak height ratio
    merged_peak_prominence_ratio : float
        Minimum peak prominence ratio
    merged_peak_distance : int
        Minimum distance between peaks

    Returns
    -------
    dict or None
        Z-profile analysis results
    """
    from scipy.signal import find_peaks

    # Extract the relevant Z-range
    profile = z_profile_smooth[z_min : z_max + 1]

    if len(profile) < 3:
        return None

    profile_max = np.max(profile)
    if profile_max == 0:
        return None

    # Find peaks using scipy (profile is small, ~50 values, CPU is fine)
    peaks, _ = find_peaks(
        profile,
        height=merged_peak_height_ratio * profile_max,
        distance=merged_peak_distance,
        prominence=merged_peak_prominence_ratio * profile_max,
    )

    peak_count = len(peaks)
    mean_peak_distance = 0.0
    if peak_count > 1:
        peak_distances = np.diff(peaks)
        mean_peak_distance = float(np.mean(peak_distances))

    # Calculate valley depths
    valley_depths = []
    if peak_count > 1:
        for i in range(peak_count - 1):
            start_idx = peaks[i]
            end_idx = peaks[i + 1]
            valley_region = profile[start_idx : end_idx + 1]
            valley_min = float(np.min(valley_region))

            peak_values = [float(profile[peaks[i]]), float(profile[peaks[i + 1]])]
            lower_peak = min(peak_values)
            if lower_peak > 0:
                valley_depth = (lower_peak - valley_min) / lower_peak
                valley_depths.append(valley_depth)

    max_valley_depth = max(valley_depths) if valley_depths else 0.0
    mean_valley_depth = float(np.mean(valley_depths)) if valley_depths else 0.0

    return {
        "z_profile": z_profile_smooth[z_min : z_max + 1],
        "z_profile_smooth": profile,
        "peaks": peaks,
        "peak_count": peak_count,
        "mean_peak_distance": mean_peak_distance,
        "max_valley_depth": max_valley_depth,
        "mean_valley_depth": mean_valley_depth,
        "z_min": z_min,
        "z_max": z_max,
    }


def detect_merged_nuclei_gpu(
    volume: np.ndarray,
    mask: np.ndarray,
    merged_volume_threshold: float = 2.0,
    merged_z_peak_threshold: int = 2,
    merged_score_threshold: float = 0.4,
    merged_smoothing_sigma: float = 1.0,
    merged_peak_height_ratio: float = 0.15,
    merged_peak_prominence_ratio: float = 0.1,
    merged_peak_distance: int = 4,
    report_all: bool = False,
) -> list[dict[str, Any]]:
    """
    GPU-accelerated detection of merged nuclei in a segmentation mask.

    This is the CROWN JEWEL algorithm combining volume, Z-intensity, and shape analysis.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (downsampled) (Z,Y,X)
    mask : np.ndarray
        Segmentation mask (downsampled) (Z,Y,X)
    merged_volume_threshold : float, optional
        Minimum volume ratio vs median (default: 2.0)
    merged_z_peak_threshold : int, optional
        Minimum Z-intensity peaks required (default: 2)
    merged_score_threshold : float, optional
        Minimum merge score (default: 0.4)
    merged_smoothing_sigma : float, optional
        Gaussian smoothing sigma for Z-profiles (default: 1.0)
    merged_peak_height_ratio : float, optional
        Peak height threshold (default: 0.15)
    merged_peak_prominence_ratio : float, optional
        Peak prominence threshold (default: 0.1)
    merged_peak_distance : int, optional
        Minimum distance between peaks (default: 4)
    report_all : bool, optional
        Return every scored candidate, not just the ones that cross the
        thresholds (default: False, the pipeline's behaviour). Each record
        carries ``is_merged``. A score is computed for every candidate either
        way and was simply discarded when it fell short, which left no way to
        see how close a *non*-detection came -- the number you need to tell a
        threshold that is too loose from one that is too tight.

    Returns
    -------
    merged_nuclei : list of dict
        List of dictionaries with merged nuclei information:
        - obj_id: Object ID
        - bbox: Bounding box (z_min, y_min, x_min, z_max, y_max, x_max)
        - volume: Voxel count
        - normalized_volume: Volume / median_volume
        - merge_score: Composite merge score
        - z_stats: Z-profile analysis results
        - volume_stats: Volume and shape statistics

    Notes
    -----
    Original implementation: lines 2153-2273

    Classification Logic:
    is_merged = (normalized_volume >= 2.0) AND (z_peak_count >= 2 OR merge_score >= 0.4)

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> mask = np.random.randint(0, 100, (50, 512, 512), dtype=np.uint16)
    >>> merged = detect_merged_nuclei_gpu(vol, mask)
    >>> len(merged)  # Number of merged nuclei detected
    """
    try:
        import cupy as cp

        logger.info("GPU-accelerated merged nuclei detection (vectorized)...")

        # Transfer to GPU
        volume_gpu = cp.asarray(volume)
        mask_gpu = cp.asarray(mask)

        # === VECTORIZED STEP 1: Compute all volumes and bboxes in single pass ===
        stats_result = _compute_object_stats_vectorized(mask_gpu, volume_gpu)
        if stats_result is None:
            logger.info("No objects found in mask")
            return []

        (volumes_all, z_min_all, z_max_all, y_min_all, y_max_all, x_min_all, x_max_all, max_label) = stats_result

        # Get valid object IDs (volumes > 0, excluding background)
        valid_mask = volumes_all > 0
        valid_mask[0] = False  # Exclude background
        unique_ids = cp.nonzero(valid_mask)[0]

        if len(unique_ids) == 0:
            logger.info("No objects found in mask")
            return []

        # Calculate median volume for normalization (only valid objects)
        valid_volumes = volumes_all[valid_mask]
        median_volume = float(cp.median(valid_volumes).get())

        logger.info(f"Found {len(unique_ids)} objects, median volume: {median_volume:.1f}")

        # === VECTORIZED STEP 2: Filter candidates by volume threshold ===
        normalized_volumes = volumes_all.astype(cp.float32) / max(median_volume, 1.0)
        candidate_mask = (normalized_volumes >= merged_volume_threshold) & valid_mask
        candidate_ids = cp.nonzero(candidate_mask)[0]

        if len(candidate_ids) == 0:
            logger.info("No candidates exceeding volume threshold")
            return []

        logger.info(f"Found {len(candidate_ids)} candidates exceeding volume threshold")

        # === VECTORIZED STEP 3: Batch compute Z-profiles for CANDIDATES only ===
        # S7/S11: build + transfer a compact (n_candidates, Z) matrix instead of
        # the dense (max_label+1, Z) one. Each candidate row is numerically
        # identical to its row in the dense matrix (see _batch_z_profiles_for_candidates).
        z_profiles_smooth_cpu, profile_row_by_id = _batch_z_profiles_for_candidates(volume_gpu, mask_gpu, candidate_ids)
        if z_profiles_smooth_cpu is None:
            logger.warning("Failed to compute Z-profiles")
            return []

        # Transfer to CPU for candidate analysis (single transfer)
        volumes_cpu = cp.asnumpy(volumes_all)
        # S3: keep the raw float bounds so finiteness can be checked BEFORE the
        # int cast. Casting ±inf to int yields garbage integers, so the later
        # `== inf` guard never fired and invalid bboxes slipped through.
        z_min_cpu_f = cp.asnumpy(z_min_all)
        z_max_cpu_f = cp.asnumpy(z_max_all)
        z_min_cpu = z_min_cpu_f.astype(int)
        z_max_cpu = z_max_cpu_f.astype(int)
        y_min_cpu = cp.asnumpy(y_min_all).astype(int)
        y_max_cpu = cp.asnumpy(y_max_all).astype(int)
        x_min_cpu = cp.asnumpy(x_min_all).astype(int)
        x_max_cpu = cp.asnumpy(x_max_all).astype(int)
        candidate_ids_cpu = cp.asnumpy(candidate_ids)

        # === STEP 4: Analyze only candidates (small loop over ~10-50 objects) ===
        merged_nuclei = []

        for obj_id in candidate_ids_cpu:
            obj_id = int(obj_id)
            volume_pixels = int(volumes_cpu[obj_id])
            z_min = z_min_cpu[obj_id]
            z_max = z_max_cpu[obj_id]
            y_min = y_min_cpu[obj_id]
            y_max = y_max_cpu[obj_id]
            x_min = x_min_cpu[obj_id]
            x_max = x_max_cpu[obj_id]

            # Check for valid bbox: test finiteness on the raw float bounds
            # before relying on the int-cast values (S3).
            if not _bbox_z_bounds_finite(z_min_cpu_f[obj_id], z_max_cpu_f[obj_id]):
                continue

            bbox = (z_min, y_min, x_min, z_max + 1, y_max + 1, x_max + 1)
            normalized_volume = volume_pixels / median_volume if median_volume > 0 else 1.0

            # Calculate shape statistics
            z_height = z_max - z_min + 1
            y_height = y_max - y_min + 1
            x_width = x_max - x_min + 1
            xy_diameter = np.sqrt((x_width**2 + y_height**2) / 2)
            z_elongation_ratio = z_height / xy_diameter if xy_diameter > 0 else 1.0

            volume_stats = {
                "area": volume_pixels,
                "bbox": bbox,
                "xy_diameter": xy_diameter,
                "z_elongation_ratio": z_elongation_ratio,
            }

            # Analyze Z-profile (already computed, extract relevant z-range).
            # Row is the compact candidate index; the profile spans full Z and
            # _analyze_z_profile_batch extracts [z_min:z_max+1].
            z_stats = _analyze_z_profile_batch(
                z_profiles_smooth_cpu[profile_row_by_id[obj_id]],
                z_min,  # Start of object's Z-range
                z_max,  # End of object's Z-range
                merged_peak_height_ratio=merged_peak_height_ratio,
                merged_peak_prominence_ratio=merged_peak_prominence_ratio,
                merged_peak_distance=merged_peak_distance,
            )

            if z_stats is None:
                continue

            # Update z_stats with actual z_min/z_max
            z_stats["z_min"] = z_min
            z_stats["z_max"] = z_max

            # Calculate merge score
            merge_score = calculate_merge_score_gpu(volume_stats, z_stats, normalized_volume)

            # Check if meets criteria for merged nucleus
            is_merged = (normalized_volume >= merged_volume_threshold) and (
                z_stats["peak_count"] >= merged_z_peak_threshold or merge_score >= merged_score_threshold
            )

            if is_merged:
                logger.info(
                    f"Detected merged nucleus: ID={obj_id}, volume={normalized_volume:.2f}x median, "
                    f"peaks={z_stats['peak_count']}, score={merge_score:.2f}"
                )

            if is_merged or report_all:
                merged_nuclei.append(
                    {
                        "obj_id": obj_id,
                        "bbox": bbox,
                        "volume": volume_pixels,
                        "normalized_volume": normalized_volume,
                        "merge_score": merge_score,
                        "z_stats": z_stats,
                        "volume_stats": volume_stats,
                        "is_merged": is_merged,
                    }
                )

        if report_all:
            n_flagged = sum(1 for m in merged_nuclei if m["is_merged"])
            logger.info(f"Scored {len(merged_nuclei)} candidates, {n_flagged} flagged as merged")
        else:
            logger.info(f"Found {len(merged_nuclei)} merged nuclei candidates")
        return merged_nuclei

    except Exception as e:
        logger.error(f"GPU merged nuclei detection failed: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return []


def save_merged_analysis(
    merged_nuclei: list[dict[str, Any]], output_path: str, base_name: str, save_merged_analysis: bool = True
) -> None:
    """
    Save analysis results of GPU-based merged nuclei detection to dedicated subfolder.

    Parameters
    ----------
    merged_nuclei : list of dict
        List of merged nuclei information dictionaries
    output_path : str
        Main output directory path
    base_name : str
        Original file base name (without extension)
    save_merged_analysis : bool, optional
        Whether to save analysis (default: True)

    Notes
    -----
    Original implementation: lines 2500-2540

    Creates MergedNucleiAnalysis/ subdirectory and saves CSV with columns:
    - obj_id, volume, normalized_volume, merge_score
    - z_peak_count, mean_peak_distance, max_valley_depth
    - z_elongation_ratio, xy_diameter
    - new_object_ids, split_success, split_count

    Examples
    --------
    >>> merged = [{'obj_id': 42, 'volume': 10000, ...}]
    >>> save_merged_analysis(merged, '/output', 'volume_001')
    # Creates /output/MergedNucleiAnalysis/volume_001_merged_analysis.csv
    """
    if not save_merged_analysis or not merged_nuclei:
        return

    try:
        import pandas as pd

        from bfs2.utils.path_utils import join_paths, safe_mkdir

        # Create MergedNucleiAnalysis subdirectory (cross-platform)
        analysis_dir = join_paths(output_path, "MergedNucleiAnalysis")
        safe_mkdir(analysis_dir)

        analysis_data = []
        for merged_info in merged_nuclei:
            # Get new object IDs (if re-segmentation was successful)
            new_ids = merged_info.get("new_object_ids", [])
            new_ids_str = ",".join(map(str, new_ids)) if new_ids else "failed"

            analysis_data.append(
                {
                    "obj_id": merged_info["obj_id"],
                    "volume": merged_info["volume"],
                    "normalized_volume": merged_info["normalized_volume"],
                    "merge_score": merged_info["merge_score"],
                    "z_peak_count": merged_info["z_stats"]["peak_count"],
                    "mean_peak_distance": merged_info["z_stats"]["mean_peak_distance"],
                    "max_valley_depth": merged_info["z_stats"]["max_valley_depth"],
                    "z_elongation_ratio": merged_info["volume_stats"]["z_elongation_ratio"],
                    "xy_diameter": merged_info["volume_stats"]["xy_diameter"],
                    "new_object_ids": new_ids_str,
                    "split_success": "yes" if new_ids else "no",
                    "split_count": len(new_ids),
                }
            )

        if analysis_data:
            df = pd.DataFrame(analysis_data)
            csv_filename = f"{base_name}_merged_analysis.csv"
            csv_path = join_paths(analysis_dir, csv_filename)
            df.to_csv(csv_path, index=False)
            logger.info(f"Saved merged nuclei analysis: {csv_filename}")

    except Exception as e:
        logger.warning(f"Could not save merged analysis: {e}")
