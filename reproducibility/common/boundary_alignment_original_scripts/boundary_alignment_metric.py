
"""
Gradient-Based Boundary Alignment Metric for 3D Segmentation Validation
=========================================================================

Comprehensive validation of 3D segmentation quality without ground truth annotations.
This script implements multiple boundary validation methods from the BFS 2.0 validation
framework, quantifying how well segmentation boundaries align with intensity gradients
and biological expectations.

PROCESSING STEPS
================

1. GRADIENT-BASED BOUNDARY ALIGNMENT (Core Metric)
   ------------------------------------------------
   Step 1: Compute 3D gradient field using Sobel filters
           ∇I = (Gx, Gy, Gz) where each component is computed via 3x3x3 Sobel convolution
   
   Step 2: Compute gradient magnitude
           |∇I| = √(Gx² + Gy² + Gz²)
           For anisotropic data, gradients are scaled by voxel spacing.
   
   Step 3: Extract boundary voxels
           For each labeled object, find the 1-voxel-thick surface using:
           boundary = mask XOR erosion(mask)
   
   Step 4: Sample gradient at boundaries
           Collect |∇I| values at all boundary voxels for each object.
   
   Step 5: Compute alignment score
           Alignment Score = mean(|∇I| at boundary) / mean(|∇I| across image)
           - Score > 1.0: boundaries at intensity edges (good segmentation)
           - Score ≈ 1.0: boundaries at random locations
           - Score < 1.0: boundaries avoiding edges (poor segmentation)
   
   Step 6: Compute percentile rank
           Position of mean boundary gradient within the distribution of all
           gradient values in the image. Higher is better.

2. CURVATURE ANALYSIS (Extended Metric)
   -------------------------------------
   Computes local surface curvature to detect noise contamination in boundaries.
   Real nuclear envelopes have smooth curvature; excessive high-frequency roughness
   suggests noise rather than true morphology.
   
   Metrics:
   - Mean curvature per object
   - Curvature standard deviation (high = rough/noisy boundaries)
   - High curvature fraction (% of boundary with excessive curvature)

3. INTENSITY PROFILE ANALYSIS (Extended Metric)
   ---------------------------------------------
   Samples radial intensity profiles from object centroid to boundary.
   
   Metrics:
   - Profile sharpness: steepness of intensity drop at boundary (higher = better)
   - Tail fraction: intensity extending beyond boundary (high = over-segmentation)
   - Truncation fraction: intensity drop before boundary (high = under-segmentation)
     NOTE: Uses dynamic threshold based on interior statistics (mean - 1*std) to
     adapt to preprocessed images with uniform intensity distributions.

4. SHAPE QUALITY METRICS (Extended Metric)
   ----------------------------------------
   3D morphological metrics for detecting poor segmentation quality.
   These are the most reliable indicators of over-segmentation or noise contamination.
   
   Metrics (all three together constitute "shape quality"):
   - Sphericity: 1.0 = perfect sphere, <0.5 = over-segmented/irregular
   - Solidity: 1.0 = convex, <0.8 = fragmented with concavities
   - SA/V ratio: sphere minimum ~4.84, >8 = excessive surface complexity
   
   POOR SEGMENTATION DETECTION:
   - SA/V ratio > 8 AND solidity < 0.8 strongly indicates poor 3D segmentation
   - Low sphericity + low solidity = fragmented or noisy boundaries
   - These metrics are more reliable than curvature for detecting issues
   
   Note: Mean curvature and curvature std are retained but are less diagnostic
   than shape quality metrics for identifying segmentation problems.

5. BOUNDARY REPRODUCIBILITY (Comparison Mode)
   -------------------------------------------
   Compares two segmentations of the same data with different parameters.
   
   Metrics:
   - Hausdorff distance: maximum distance between boundary points (lower = better)
   - Surface Dice: overlap of boundary voxels within tolerance (higher = better)


MATHEMATICAL FORMULAS
=====================

Alignment Score:
    AS = Ḡ_boundary / Ḡ_image voxels within mask only
    where Ḡ = mean gradient magnitude

Percentile Rank:
    PR = 100 × (# gradients ≤ Ḡ_boundary) / (total gradients)

Curvature (discrete approximation):
    κ ≈ |∂²S/∂u² + ∂²S/∂v²|
    where S is the surface parameterization

Profile Sharpness:
    PS = max(|dI/dr|) at boundary
    where r is radial distance from centroid

Surface Dice:
    SD = 2|A ∩ B| / (|A| + |B|)
    where A, B are boundary voxel sets within tolerance τ


Summary of Implementations
1. Non-symmetric Colormap (Fixed Quality Thresholds for Dilated Normalization)
Red for scores <= 0.5 (poor - boundaries not at edges)
Yellow for scores 0.5-1.0 (acceptable - boundaries at average positions)
Green gradient for scores > 1.0 (good/excellent - boundaries at edges)
Colormap dynamically adapts to data range while keeping threshold at 1.0
Updated quality tiers in compute_quality_tiers():
Poor (<=0.5), Acceptable (0.5-1), Good (1-1.5), Excellent (>1.5)
2. Save Individual Panels (--save-individual-panels)
New flag to save individual 4-panel views for each object
Panels saved as rank_0001_score_X.XX_id_N.png for easy sorting
Each panel shows: Raw image, Raw+boundary overlay, Gradient+boundary overlay, Gradient magnitude
Ranked from worst to best alignment score
3. Z-Depth Analysis Plot (plot_alignment_vs_z)
Scatter plot of alignment score vs Z-position with regression line
Binned mean with error bars showing depth trend
Object distribution histogram by Z-depth
Comprehensive summary panel with interpretation
4. Z-Attenuation Metrics
object_z_centroid: Z-position of each object's centroid
z_attenuation_slope: Slope of score vs Z regression (score/voxel)
z_attenuation_r2: R² fit quality
Added to BoundaryAlignmentResult dataclass and CSV output
Interpretation in summary output:
Negative slope = SNR degradation with depth
Near-zero slope = good depth uniformity
Positive slope = unusual depth-dependent score increase
5. Reproducibility Comparison Mode (--compare-mode)
New mode to compare two segmentations of the same data
Metrics:
- Hausdorff distance: maximum distance between boundary points (lower = better)
- Surface Dice: overlap of boundary voxels within tolerance (higher = better)
Interpretation in summary output:
Reproducible if Hausdorff distance is low and Surface Dice is high

6. Normalization Region Options (--normalization-region)
Controls how gradient normalization is computed for alignment scores:
- "all": Mean over all voxels (original behavior, can be biased by volume fraction)
- "masked": Mean within object masks only (object interiors)
- "dilated": Mean within dilated mask region (recommended, removes background bias)
The dilated region (default) removes bias from sparse vs dense volumes, enabling
fair comparison across samples with different cell densities.

7. Automatic Output Naming
When --output is not specified, output files are auto-generated based on mask folder/file name:
- {mask_dir_name}_alignment_results.csv
- {mask_dir_name}_plots/

8. GPU Acceleration (--gpu)
Full GPU acceleration using CuPy with automatic CPU fallback:
- GPU-accelerated operations:
  * 3D Sobel gradient computation (compute_3d_gradient_magnitude)
  * Laplacian of Gaussian edge detection
  * Binary erosion/dilation for boundary extraction
  * Array statistics (mean, median, std, percentile)
  * Normalization region dilation
- CPU-only operations (no GPU equivalent):
  * Meijering/Frangi ridge filters (skimage)
  * Intensity profile ray-tracing
- Performance: ~10x speedup for typical 3D volumes
- Memory: Automatic GPU memory cleanup after intensive operations
- Fallback: Graceful degradation to CPU when GPU unavailable
This enables easy comparison across preprocessing pipelines without manual renaming.


PREPROCESSING PIPELINE COMPARISON
=================================

To compare segmentation quality across preprocessing stages, run with different
input directories. The z-attenuation slope should improve (approach 0) with
better preprocessing:

# Raw z-stacks (expect steepest negative slope)
python boundary_alignment_metric.py \\
    --image-dir "path/to/raw" \\
    --mask-dir "path/to/raw_masks" \\
    --normalization-region dilated --extended --plot

# Black reference subtracted
python boundary_alignment_metric.py \\
    --image-dir "path/to/BR_subtracted" \\
    --mask-dir "path/to/BR_masks" \\
    --normalization-region dilated --extended --plot

# BR + Attenuation corrected
python boundary_alignment_metric.py \\
    --image-dir "path/to/BR_Attn" \\
    --mask-dir "path/to/BR_Attn_masks" \\
    --normalization-region dilated --extended --plot

# BR + Attenuation + Denoised (expect slope near 0)
python boundary_alignment_metric.py \\
    --image-dir "path/to/BR_Attn_Denoised" \\
    --mask-dir "path/to/BR_Attn_Denoised_masks" \\
    --normalization-region dilated --extended --plot

To keep y-axis (and relevant x-axis) scaling identical across raw vs denoised
runs, run the reference pipeline first, then pass its CSV to later runs:

# 1. Run reference (e.g. raw) and save CSV/plots
python boundary_alignment_metric.py --image-dir path/to/raw --mask-dir path/to/raw_masks --plot

# 2. Run denoised (or other pipeline) with same scaling using reference CSV
python boundary_alignment_metric.py --image-dir path/to/denoised --mask-dir path/to/denoised_masks --plot --reference-csv path/to/raw_plots/S1_C0_T0001_alignment_results.csv

Plots from the second run will use axis limits derived from the reference CSV.


USAGE EXAMPLES
==============

# Single file processing
python boundary_alignment_metric.py \\
    --image "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainpreprocessedBROffsetCorrected_AttenuationCorrected_Denoised_Crop\\3500008201_20251202_Nikon1_3.1_5.1_S1_C0_T0001.tif" \\
    --mask "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmentedBROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\\3500008201_20251202_Nikon1_3.1_5.1_S1_C0_T0001_cp_masks.tif"

# Batch process entire folders (auto-matches {name}.tif to {name}_cp_masks.tif)
python boundary_alignment_metric.py \\
    --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainpreprocessedBROffsetCorrected_AttenuationCorrected_Denoised_Crop" \\
    --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmentedBROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"

# With anisotropic voxel spacing (Z=2μm, Y=X=0.5μm)
python boundary_alignment_metric.py \\
    --image-dir "path/to/images" \\
    --mask-dir "path/to/masks" \\
    --spacing 2.0 0.5 0.5

# Export results to CSV and generate plots
python boundary_alignment_metric.py \\
    --image-dir "path/to/images" \\
    --mask-dir "path/to/masks" \\
    --output results.csv \\
    --plot --plot-dir ./figures

# Use reference CSV so raw and denoised plots share identical y/x-axis limits
python boundary_alignment_metric.py \\
    --image-dir "path/to/denoised" --mask-dir "path/to/denoised_masks" \\
    --plot --reference-csv "path/to/raw_plots/file_alignment_results.csv"

# Run extended analysis (curvature + intensity profiles)
python boundary_alignment_metric.py \\
    --image-dir "path/to/images" \\
    --mask-dir "path/to/masks" \\
    --extended

# Use membrane-optimized gradient method (meijering ridge filter)
python boundary_alignment_metric.py \\
    --image-dir "path/to/images" \\
    --mask-dir "path/to/masks" \\
    --gradient-method meijering \\
    --extended

# Available gradient methods:
#   sobel     - Standard Sobel edge detection (default, best for step edges)
#   meijering - Ridge/neurite filter (best for membrane lines)
#   frangi    - Vesselness filter (best for tubular structures)
#   log       - Laplacian of Gaussian (general blob/line detection)

Add a --normalization-region CLI argument with three options:

┌─────────────────────────────────────────────────────────────┐
│  Option       │  Region                 │  Use Case         │
├─────────────────────────────────────────────────────────────┤
│  "all"        │  All voxels             │  Current behavior │
│  "masked"     │  Voxels inside masks    │  Object interiors │
│  "dilated"    │  Dilated mask region    │  Recommended for sparse vs dense volumes │
└─────────────────────────────────────────────────────────────┘


# Compare two segmentation runs for reproducibility
python boundary_alignment_metric.py \\
    --mask "segmentation_run1.tif" \\
    --mask2 "segmentation_run2.tif" \\
    --compare-mode

python boundary_alignment_metric.py --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainpreprocessed_BROffsetCorrected_AttenuationCorrected_Denoised_Crop" --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows" --gradient-method sobel --normalization-region dilated --extended --gpu --spacing 1.0 0.1625 0.1625 --z-um-per-slice 1.0 --plot --save-individual-panels --save-score-map

python boundary_alignment_metric.py --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_Raw_Crop" --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_Raw_Crop_3d_flows" --gradient-method sobel --normalization-region dilated --extended --gpu --spacing 1.0 0.1625 0.1625 --z-um-per-slice 1.0 --plot --reference-csv "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_plots\\3500008201_20251202_Nikon1_3.1_5.1_S1_C1_T0001_alignment_results.csv" --save-individual-panels --save-score-map 


python boundary_alignment_metric.py --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\membrane\\3500008052_20251205_Nikon1_3.1_5.1_mainpreprocessed_BROffsetCorrected_AttenuationCorrected_Denoised_Crop" --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\membrane\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows" --gradient-method meijering --normalization-region dilated --extended --gpu --spacing 6.15 1.0 1.0 --z-um-per-slice 1.0 --plot --save-individual-panels --save-score-map

python boundary_alignment_metric.py --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\membrane\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_Raw_Crop" --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\membrane\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_Raw_Crop_3d_flows" --gradient-method meijering --normalization-region dilated --extended --gpu --spacing 1.0 0.1625 0.1625 --z-um-per-slice 1.0 --plot --save-individual-panels --save-score-map


python boundary_alignment_metric.py --mask "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_Raw_Crop_3d_flows\\3500008201_20251202_Nikon1_3.1_5.1_S1_C1_T0001_cp_masks.tif" --mask2 "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\fig2\\data_fig2\\nuclei\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmented_BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\\3500008201_20251202_Nikon1_3.1_5.1_S1_C1_T0001_cp_masks.tif" --compare-mode --output reproducibility_raw_vs_denoised.csv --plot --plot-dir ./raw_denoisedfigures



OUTPUT STRUCTURE
================

Per-object CSV columns:
    - label_id: unique object identifier
    - boundary_gradient_mean/median/std: gradient statistics at boundary
    - boundary_voxel_count: number of boundary voxels
    - alignment_score: normalized gradient score (>1 = good)
    - percentile_rank: position in gradient distribution (higher = better)
    - object_z_centroid: z-position of object centroid (for depth analysis)
    - mean_curvature: average surface curvature (extended mode)
    - curvature_std: curvature variation (extended mode)
    - high_curvature_fraction: % noisy boundary (extended mode)
    - profile_sharpness: edge sharpness (extended mode)
    - tail_fraction: over-segmentation indicator (extended mode)
    - truncation_fraction: under-segmentation indicator (extended mode)
    - normalization_region: region used for gradient normalization
    - normalization_gradient_mean: actual gradient mean used for normalization

Aggregate summary:
    - Global alignment score and percentile rank
    - Per-object statistics (mean ± std)
    - Quality assessment (Excellent/Good/Acceptable/Poor)
    - Z-attenuation slope and R² (depth-dependent quality metric)


FILE MATCHING
=============

When using --image-dir and --mask-dir, files are matched by name:
    Image: {base_name}.tif
    Mask:  {base_name}_cp_masks.tif

Example matching:
    Image: 3500008201_20251202_Nikon1_3.1_5.1_S1_C0_T0001.tif
    Mask:  3500008201_20251202_Nikon1_3.1_5.1_S1_C0_T0001_cp_masks.tif

"""

import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any
import warnings
import time
import sys

# Suppress matplotlib tight_layout warnings for figures with axis('off') axes
warnings.filterwarnings('ignore', message='.*tight_layout.*')

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
from scipy.ndimage import center_of_mass, distance_transform_edt
from skimage import io as skio
from skimage.morphology import binary_erosion, binary_dilation, ball
from skimage.measure import marching_cubes, mesh_surface_area, regionprops
from skimage.segmentation import find_boundaries
from joblib import Parallel, delayed
from skimage.filters import meijering, frangi
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap, BoundaryNorm
import matplotlib.patches as mpatches

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    from cupyx.scipy.ndimage import (
        sobel as cp_sobel,
        laplace as cp_laplace,
        gaussian_laplace as cp_gaussian_laplace,
        binary_erosion as cp_binary_erosion,
        binary_dilation as cp_binary_dilation,
    )
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = None
    cp_ndimage = None
    cp_sobel = None
    cp_laplace = None
    cp_gaussian_laplace = None
    cp_binary_erosion = None
    cp_binary_dilation = None

# Global flag to control GPU usage
USE_GPU = False

def set_gpu_mode(enabled: bool) -> bool:
    """Enable or disable GPU acceleration."""
    global USE_GPU
    if enabled and not CUPY_AVAILABLE:
        warnings.warn("CuPy not available. Install with: pip install cupy-cuda12x (adjust for your CUDA version)")
        USE_GPU = False
        return False
    USE_GPU = enabled
    if enabled:
        print(f"GPU acceleration enabled. Device: {cp.cuda.Device().id}")
    return enabled

def get_array_module():
    """Get the appropriate array module (cupy or numpy)."""
    if USE_GPU and CUPY_AVAILABLE:
        return cp
    return np

def to_gpu(arr):
    """Transfer array to GPU if GPU mode is enabled."""
    if USE_GPU and CUPY_AVAILABLE:
        return cp.asarray(arr)
    return arr

def to_cpu(arr):
    """Transfer array back to CPU."""
    if USE_GPU and CUPY_AVAILABLE and hasattr(arr, 'get'):
        return arr.get()
    return arr


def free_gpu_memory():
    """Free all GPU memory pools. Call after intensive GPU operations."""
    if CUPY_AVAILABLE:
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass  # Ignore errors if GPU not available


def get_gpu_memory_info() -> Optional[Dict[str, int]]:
    """Get current GPU memory usage information."""
    if not CUPY_AVAILABLE:
        return None
    try:
        mempool = cp.get_default_memory_pool()
        return {
            'used_bytes': mempool.used_bytes(),
            'total_bytes': mempool.total_bytes(),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-object bounding boxes
# ---------------------------------------------------------------------------
# Every per-object metric used to evaluate ``mask == label_id`` over the whole
# volume, i.e. O(n_objects x n_voxels) per metric. These helpers find every
# object's bounding box in one pass so each metric works on a crop. Where a
# morphological neighbourhood is evaluated the crop is grown by 1 voxel; at the
# volume edge the crop edge IS the volume edge, so the border handling of the
# previous full-volume call is reproduced exactly.

def object_slices(mask: NDArray) -> Dict[int, Tuple[slice, ...]]:
    """Map label -> bounding-box slices (single pass over the volume)."""
    return {
        i + 1: sl for i, sl in enumerate(ndimage.find_objects(mask)) if sl is not None
    }


def expand_slices(sl: Tuple[slice, ...], shape: Tuple[int, ...], margin: int) -> Tuple[slice, ...]:
    """Grow a bounding box by ``margin`` voxels, clipped to the volume."""
    return tuple(
        slice(max(0, s.start - margin), min(n, s.stop + margin)) for s, n in zip(sl, shape)
    )


def present_labels(mask: NDArray) -> NDArray:
    """Sorted non-zero labels in ``mask`` (np.unique minus 0, without the sort)."""
    labels = np.flatnonzero(np.bincount(mask.ravel()))
    return labels[labels != 0].astype(mask.dtype)


def label_value_map(mask: NDArray, label_ids, values, dtype=np.float32) -> NDArray:
    """Paint each object with its value; NaN values and unlisted labels stay 0."""
    label_ids = np.asarray(label_ids, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    size = int(max(mask.max(), label_ids.max() if label_ids.size else 0)) + 1
    lut = np.zeros(size, dtype=dtype)
    keep = ~np.isnan(values)
    lut[label_ids[keep]] = values[keep]
    lut[0] = 0
    return lut[mask]


_BBOX_CACHE: Dict[str, Any] = {}


def bbox_extent_coords(mask: NDArray, label_id: int):
    """Stand-in for ``np.where(mask == label_id)`` where only min()/max() are used.

    Returns per-axis arrays [first, last] of the object's bounding box (empty
    arrays when the label is absent). Bounding boxes are cached per mask array.
    """
    import weakref

    ref = _BBOX_CACHE.get("ref")
    if ref is None or ref() is not mask:
        _BBOX_CACHE["ref"] = weakref.ref(mask)
        _BBOX_CACHE["slices"] = object_slices(mask)
    sl = _BBOX_CACHE["slices"].get(int(label_id))
    if sl is None:
        return tuple(np.array([], dtype=np.int64) for _ in range(mask.ndim))
    return tuple(np.array([s.start, s.stop - 1], dtype=np.int64) for s in sl)


def count_less_than(data_flat, values: NDArray, xp=np, chunk: int = 64_000_000) -> NDArray:
    """For each v in ``values``: #{x in data_flat : x < v}.

    Equal to ``searchsorted(sort(data_flat), v)`` (side='left'), which the
    previous version computed by sorting every gradient voxel; this is
    O(n log k) with no full-volume sort.
    """
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    v_sorted = xp.asarray(values[order])
    hist = xp.zeros(len(values) + 1, dtype=xp.int64)
    for start in range(0, data_flat.size, chunk):
        j = xp.searchsorted(v_sorted, data_flat[start:start + chunk], side="right")
        hist += xp.bincount(j, minlength=len(values) + 1)
    counts_sorted = to_cpu(xp.cumsum(hist))[: len(values)]
    out = np.empty(len(values), dtype=np.int64)
    out[order] = counts_sorted
    return out


# ---------------------------------------------------------------------------
# GPU Meijering ridge filter
# ---------------------------------------------------------------------------
# Port of skimage.filters.meijering (skimage 0.26, black_ridges=False):
# _hessian_matrix_with_gaussian (sigma/sqrt(2) applied twice; truncate 8 when
# sigma > 1, else 100), eigenvalues in decreasing order, circulant alpha
# mixing, largest-|.| selection, clip at 0, per-sigma max normalisation and a
# pixel-wise max over sigmas. On the fig2 membrane stack it matches skimage to
# 1e-15 (float64). The 3x3 eigenvalues use a closed form instead of LAPACK
# (batched eigvalsh was >90% of the runtime).

if CUPY_AVAILABLE:
    _EIG3_SRC = """
    // Closed-form eigenvalues of [[a,d,f],[d,b,e],[f,e,c]] (Smith 1961), decreasing.
    double p1 = d*d + f*f + e*e;
    double q = (a + b + c) / 3.0;
    double aq = a - q, bq = b - q, cq = c - q;
    double p = sqrt((aq*aq + bq*bq + cq*cq + 2.0 * p1) / 6.0);
    if (p1 == 0.0 || !(p > 0.0) || !isfinite(1.0 / p)) {
        double x = a, y = b, z = c, t;
        if (x < y) { t = x; x = y; y = t; }
        if (y < z) { t = y; y = z; z = t; }
        if (x < y) { t = x; x = y; y = t; }
        l0 = x; l1 = y; l2 = z;
    } else {
        double B00 = aq / p, B11 = bq / p, B22 = cq / p;
        double B01 = d / p, B02 = f / p, B12 = e / p;
        double r = 0.5 * (B00 * (B11*B22 - B12*B12) - B01 * (B01*B22 - B12*B02)
                          + B02 * (B01*B12 - B11*B02));
        double phi;
        if (r <= -1.0) phi = M_PI / 3.0;
        else if (r >= 1.0) phi = 0.0;
        else phi = acos(r) / 3.0;
        l0 = q + 2.0 * p * cos(phi);
        l2 = q + 2.0 * p * cos(phi + 2.0 * M_PI / 3.0);
        l1 = 3.0 * q - l0 - l2;
    }
    """
    _EIG3_F64 = cp.ElementwiseKernel(
        "float64 a, float64 d, float64 f, float64 b, float64 e, float64 c",
        "float64 l0, float64 l1, float64 l2", _EIG3_SRC, "bam_eig3_f64")
    _EIG3_F32 = cp.ElementwiseKernel(
        "float32 a_, float32 d_, float32 f_, float32 b_, float32 e_, float32 c_",
        "float32 l0, float32 l1, float32 l2",
        "double a=a_, d=d_, f=f_, b=b_, e=e_, c=c_;\n" + _EIG3_SRC, "bam_eig3_f32")


def _meijering_sigma_block(block, sigma: float, mtx, mode: str):
    """Un-normalised Meijering response of one sigma for a (sub)volume on GPU."""
    import math
    from itertools import combinations_with_replacement

    ndim = block.ndim
    truncate = 8 if sigma > 1 else 100
    kw = dict(sigma=(sigma / math.sqrt(2),) * ndim, mode=mode, truncate=truncate)
    orders = tuple(tuple([0] * d + [1] + [0] * (ndim - d - 1)) for d in range(ndim))
    grads = [cp_ndimage.gaussian_filter(block, order=orders[d], **kw) for d in range(ndim)]
    h = [cp_ndimage.gaussian_filter(grads[a0], order=orders[a1], **kw)
         for a0, a1 in combinations_with_replacement(range(ndim), 2)]
    del grads
    eig = cp.empty((3,) + block.shape, dtype=block.dtype)
    kernel = _EIG3_F32 if block.dtype == cp.float32 else _EIG3_F64
    kernel(h[0], h[1], h[2], h[3], h[4], h[5], eig[0], eig[1], eig[2])  # H00 H01 H02 H11 H12 H22
    del h
    vals = cp.tensordot(mtx, eig, 1)
    del eig
    vals = cp.take_along_axis(vals, cp.abs(vals).argmax(0)[None], 0).squeeze(0)
    return cp.maximum(vals, 0)


def meijering_gpu(image, sigmas=range(1, 4), mode: str = "reflect", dtype=np.float64,
                  max_block_voxels: Optional[int] = None):
    """skimage.filters.meijering(image, sigmas, black_ridges=False, mode) on GPU.

    Volumes too large for GPU memory are processed in Y-slabs whose halo covers
    both Gaussian passes, so each output voxel sees exactly the input it would
    in one full-volume call; the per-sigma max normalisation stays global.
    """
    import math

    image = -cp.asarray(image, dtype=dtype)  # black_ridges=False
    alpha = 1 / (image.ndim + 1)
    mtx = cp.asarray([[1, alpha, alpha], [alpha, 1, alpha], [alpha, alpha, 1]], dtype=image.dtype)
    if max_block_voxels is None:
        free_gpu_memory()
        free, _ = cp.cuda.Device().mem_info
        # image + filtered_max + vals are full size; a block needs ~14 temporaries
        free -= 3 * image.nbytes
        max_block_voxels = max(1, int(0.8 * free / (14 * image.itemsize)))
    nz, ny, nx = image.shape
    filtered_max = cp.zeros_like(image)
    for sigma in sigmas:
        truncate = 8 if sigma > 1 else 100
        halo = 2 * int(truncate * sigma / math.sqrt(2) + 0.5)
        if image.size <= max_block_voxels:
            vals = _meijering_sigma_block(image, sigma, mtx, mode)
        else:
            core = max_block_voxels // (nz * nx) - 2 * halo
            if core < 16:
                raise MemoryError(
                    f"GPU Meijering: not enough free GPU memory for a Y-slab with a {halo}-voxel "
                    "halo. Free GPU memory, use --gradient-dtype float32, or run without --gpu.")
            vals = cp.empty_like(image)
            for y0 in range(0, ny, core):
                y1 = min(ny, y0 + core)
                a, b = max(0, y0 - halo), min(ny, y1 + halo)
                blk = _meijering_sigma_block(image[:, a:b], sigma, mtx, mode)
                vals[:, y0:y1] = blk[:, y0 - a:y1 - a]
                del blk
                free_gpu_memory()
        mx = vals.max()
        if float(mx) > 0:
            vals /= mx
        cp.maximum(filtered_max, vals, out=filtered_max)
        del vals
        free_gpu_memory()
    return filtered_max


def classify_cell_state(
    volumes: NDArray,
    intensities: NDArray,
    sphericities: Optional[NDArray] = None,
    use_gpu: bool = False,
) -> Tuple[NDArray, NDArray[np.float64], NDArray[np.bool_]]:
    """
    Classify cells as interphase/apoptotic/mitotic using combined features.
    
    Uses multi-dimensional feature space for robust classification based on
    biological characteristics:
    - Apoptotic: Small volume + high intensity (condensed/fragmented chromatin)
    - Late Mitotic (meta/ana/telophase): Low sphericity + intermediate-large volume
    - Early Mitotic (pro/prometaphase): Large volume + high intensity
    - Interphase: Normal volume + normal intensity + high sphericity (G1/S/G2 phases)
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    
    Parameters
    ----------
    volumes : NDArray
        Array of object volumes (voxel counts).
    intensities : NDArray
        Array of object mean intensities.
    sphericities : NDArray, optional
        Array of object sphericity values (0-1). If provided, uses shape-based
        classification to better detect metaphase/anaphase nuclei.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
        
    Returns
    -------
    class_labels : NDArray
        String array with values "interphase", "apoptotic", "mitotic", or "interphase_fragment".
    outlier_probability : NDArray[np.float64]
        Probability estimate (0-1) of being non-interphase. Higher = more likely outlier.
    is_outlier : NDArray[np.bool_]
        Boolean mask (True for apoptotic, mitotic, or fragment; False for interphase).
        
    Notes
    -----
    Classification uses IQR-normalized metrics for robustness:
    - norm_vol = (volume - median_volume) / IQR_volume
    - norm_int = (intensity - median_intensity) / IQR_intensity
    
    Classification rules:
    1. Small volume + High intensity -> APOPTOTIC (small + bright)
    2. Large volume + elevated intensity -> MITOTIC (early mitotic or merged nuclei)
    3. Low sphericity + intermediate-to-large volume -> MITOTIC (metaphase/anaphase)
    4. Very high intensity + small volume -> APOPTOTIC (bright even if not extreme volume)
    5. Everything else -> INTERPHASE
    """
    # Determine compute backend
    gpu_mode = use_gpu and CUPY_AVAILABLE
    if gpu_mode:
        xp = cp
        volumes_arr = cp.asarray(volumes, dtype=cp.float64)
        intensities_arr = cp.asarray(intensities, dtype=cp.float64)
    else:
        xp = np
        volumes_arr = np.asarray(volumes, dtype=np.float64)
        intensities_arr = np.asarray(intensities, dtype=np.float64)
    
    n = len(volumes_arr)
    
    if n < 4:
        # Not enough data for robust statistics
        class_labels = np.array(["interphase"] * n, dtype=object)
        return class_labels, np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)
    
    # Compute robust statistics (median and IQR) for both metrics
    vol_q1 = float(xp.percentile(volumes_arr, 25))
    vol_q3 = float(xp.percentile(volumes_arr, 75))
    vol_median = float(xp.percentile(volumes_arr, 50))
    vol_iqr = vol_q3 - vol_q1
    
    int_q1 = float(xp.percentile(intensities_arr, 25))
    int_q3 = float(xp.percentile(intensities_arr, 75))
    int_median = float(xp.percentile(intensities_arr, 50))
    int_iqr = int_q3 - int_q1
    
    # Handle edge cases of zero IQR (all same values)
    if vol_iqr < 1e-10:
        vol_iqr = 1.0  # Fallback to prevent division by zero
    if int_iqr < 1e-10:
        int_iqr = 1.0  # Fallback to prevent division by zero
    
    # Normalize metrics using IQR (vectorized)
    norm_vol = (volumes_arr - vol_median) / vol_iqr
    norm_int = (intensities_arr - int_median) / int_iqr
    
    # Classification rules based on 2D position in (volume, intensity) space
    # CONSERVATIVE thresholds to reduce false positives
    
    # Rule 0: VERY small volume = INTERPHASE FRAGMENT (segmentation artifact)
    # These are tiny objects likely from over-segmentation, regardless of intensity
    # Using volume < 25% of median OR norm_vol < -2.5 (extreme small outlier)
    fragment_threshold = 0.25 * vol_median
    fragment_mask = (volumes_arr < fragment_threshold) | (norm_vol < -2.5)
    
    # Rule 1: Small volume + VERY High intensity = APOPTOTIC (condensed + fragmented)
    # Raised intensity threshold from 1.0 to 1.5 to avoid catching metaphase
    # Exclude fragments from apoptotic classification
    apoptotic_mask_1 = (norm_vol < -1.0) & (norm_int > 1.5) & ~fragment_mask
    
    # Rule 2: Large volume + elevated intensity = MITOTIC (prophase/prometaphase)
    # Added intensity requirement to avoid catching large interphase nuclei
    # Large interphase nuclei have normal intensity, early mitotic have condensed chromatin
    early_mitotic_mask = (norm_vol > 2.0) & (norm_int > 0.5)
    
    # Rule 3: Low sphericity + intermediate-to-large volume = MITOTIC (metaphase/anaphase)
    # Metaphase nuclei have condensed chromosomes with LOW sphericity (elongated shape)
    # but volume similar to or slightly larger than interphase
    if sphericities is not None:
        if gpu_mode:
            sphericities_arr = cp.asarray(sphericities, dtype=cp.float64)
        else:
            sphericities_arr = np.asarray(sphericities, dtype=np.float64)
        
        # Metaphase/anaphase: Low sphericity (<0.5) + not tiny volume (norm_vol > -0.5)
        # This helps distinguish from apoptotic (which are small AND fragmented)
        low_sphericity_mask = sphericities_arr < 0.5
        mitotic_by_shape = low_sphericity_mask & (norm_vol > -0.5) & ~fragment_mask
        
        # Very low sphericity (<0.4) with intermediate volume is strong mitotic indicator
        very_low_sphericity_mask = sphericities_arr < 0.4
        mitotic_by_shape_strong = very_low_sphericity_mask & (norm_vol > -1.0) & ~fragment_mask
        
        late_mitotic_mask = mitotic_by_shape | mitotic_by_shape_strong
    else:
        late_mitotic_mask = xp.zeros(n, dtype=bool)  # Disabled without sphericity
    
    # Rule 4: Extremely bright + small volume = APOPTOTIC
    # Requires very high intensity (norm_int > 2.0) to be confident
    # Exclude fragments and mitotic from apoptotic classification
    apoptotic_mask_2 = (norm_int > 2.0) & (norm_vol < 0.0) & ~early_mitotic_mask & ~fragment_mask & ~late_mitotic_mask
    
    # Combined masks
    apoptotic_mask = apoptotic_mask_1 | apoptotic_mask_2
    mitotic_mask = early_mitotic_mask | late_mitotic_mask
    is_outlier = fragment_mask | apoptotic_mask | mitotic_mask
    
    # Compute probability based on distance from interphase centroid (0, 0)
    # Using Euclidean distance in normalized space
    distance = xp.sqrt(norm_vol**2 + norm_int**2)
    outlier_probability = xp.clip(distance / 2.0, 0.0, 1.0)
    
    # Non-outliers have probability 0
    outlier_probability = xp.where(is_outlier, outlier_probability, 0.0)
    
    # Transfer back to CPU for class label assignment
    if gpu_mode:
        fragment_mask = fragment_mask.get()
        apoptotic_mask = apoptotic_mask.get()
        mitotic_mask = mitotic_mask.get()
        is_outlier = is_outlier.get()
        outlier_probability = outlier_probability.get()
    
    # Create class labels (always on CPU as strings)
    # Priority: fragment > apoptotic > mitotic > interphase
    class_labels = np.array(["interphase"] * n, dtype=object)
    class_labels[mitotic_mask] = "mitotic"
    class_labels[apoptotic_mask] = "apoptotic"
    class_labels[fragment_mask] = "interphase_fragment"
    
    return class_labels, outlier_probability.astype(np.float64), is_outlier.astype(bool)


def detect_volume_outliers(
    volumes: NDArray,
    intensities: Optional[NDArray] = None,
    sphericities: Optional[NDArray] = None,
    iqr_multiplier: float = 1.5,
    use_gpu: bool = False,
) -> Tuple[NDArray[np.bool_], NDArray[np.float64], NDArray]:
    """
    Detect volume outliers using IQR method, with optional intensity/sphericity classification.
    
    When intensities are provided, uses combined feature space via
    classify_cell_state() for more robust classification. When sphericities
    are also provided, uses shape-based rules to better detect mitotic cells.
    Otherwise, falls back to volume-only IQR detection.
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    Uses fully vectorized operations for high performance.
    
    Parameters
    ----------
    volumes : NDArray
        Array of object volumes (voxel counts).
    intensities : NDArray, optional
        Array of object mean intensities. If provided, uses combined
        intensity + volume classification for better accuracy.
    sphericities : NDArray, optional
        Array of object sphericity values (0-1). If provided along with
        intensities, uses shape-based rules to detect metaphase/anaphase nuclei.
    iqr_multiplier : float
        Multiplier for IQR to define outlier thresholds. Default 1.5.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
        
    Returns
    -------
    is_outlier : NDArray[np.bool_]
        Boolean mask indicating outlier status (always on CPU).
    outlier_probability : NDArray[np.float64]
        Probability estimate (0-1) of being mitotic/apoptotic (always on CPU).
        Higher values = more likely outlier.
    class_labels : NDArray
        String array with values "interphase", "apoptotic", "mitotic", or "interphase_fragment".
        
    Notes
    -----
    When intensities are provided:
        Uses classify_cell_state() with 2D/3D feature space (volume, intensity, sphericity).
        - Apoptotic: Small volume + high intensity
        - Mitotic: Large volume + elevated intensity OR low sphericity + intermediate volume
        - Interphase: Normal range in all metrics
    
    When intensities are NOT provided (volume-only fallback):
        - Fragment fence = Q1 - 2.5 * IQR (tiny fragments from over-segmentation)
        - Lower fence = Q1 - iqr_multiplier * IQR (small: apoptotic/late mitotic)
        - Upper fence = Q3 + iqr_multiplier * IQR (merged or early mitotic)
        - Tiny outliers (<fragment fence) labeled as "interphase_fragment"
        - Small outliers labeled as "apoptotic", large as "mitotic"
    """
    # If intensities provided, use combined classification
    if intensities is not None:
        class_labels, outlier_probability, is_outlier = classify_cell_state(
            volumes, intensities, sphericities=sphericities, use_gpu=use_gpu
        )
        return is_outlier, outlier_probability, class_labels
    
    # Volume-only fallback
    # Determine compute backend
    gpu_mode = use_gpu and CUPY_AVAILABLE
    if gpu_mode:
        xp = cp
        volumes_arr = cp.asarray(volumes, dtype=cp.float64)
    else:
        xp = np
        volumes_arr = np.asarray(volumes, dtype=np.float64)
    
    n = len(volumes_arr)
    
    if n < 4:
        # Not enough data for IQR computation
        class_labels = np.array(["interphase"] * n, dtype=object)
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64), class_labels
    
    # Compute quartiles and IQR (vectorized)
    q1 = float(xp.percentile(volumes_arr, 25))
    q3 = float(xp.percentile(volumes_arr, 75))
    iqr = q3 - q1
    
    # Handle edge case of zero IQR (all same volume)
    if iqr < 1e-10:
        class_labels = np.array(["interphase"] * n, dtype=object)
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64), class_labels
    
    # Define fences (scalar operations)
    # Fragment fence is more stringent - catches tiny segmentation artifacts
    fragment_fence = q1 - 2.5 * iqr  # Very small objects (likely over-segmentation)
    lower_fence = q1 - iqr_multiplier * iqr
    upper_fence = q3 + iqr_multiplier * iqr
    
    # Also compute median for fragment detection fallback
    median_vol = float(xp.median(volumes_arr))
    # Fragments are also those < 25% of median volume (catches cases with tight IQR)
    fragment_threshold_median = 0.25 * median_vol
    
    # Identify outliers (vectorized boolean operations)
    is_fragment = (volumes_arr < fragment_fence) | (volumes_arr < fragment_threshold_median)
    is_small_outlier = (volumes_arr < lower_fence) & ~is_fragment  # Small but not fragment
    is_large_outlier = volumes_arr > upper_fence
    is_outlier = is_fragment | is_small_outlier | is_large_outlier
    
    # Compute outlier probability (fully vectorized)
    # For fragments (very small - likely segmentation artifacts)
    fragment_distance = xp.maximum(0, fragment_fence - volumes_arr)
    # For small outliers (likely apoptotic or late mitotic)
    small_distance = xp.maximum(0, lower_fence - volumes_arr)
    # For large outliers (likely merged or early mitotic)
    large_distance = xp.maximum(0, volumes_arr - upper_fence)
    
    # Normalize by IQR and clip to [0, 1]
    # Objects at the fence have prob ~0.5, objects far beyond have prob ~1.0
    distance = xp.maximum(xp.maximum(small_distance, large_distance), fragment_distance)
    outlier_probability = xp.clip(0.5 + 0.5 * distance / iqr, 0.0, 1.0)
    
    # Non-outliers have probability 0 (vectorized)
    outlier_probability = xp.where(is_outlier, outlier_probability, 0.0)
    
    # Transfer back to CPU for return (always return CPU arrays)
    if gpu_mode:
        is_fragment = is_fragment.get()
        is_small_outlier = is_small_outlier.get()
        is_large_outlier = is_large_outlier.get()
        is_outlier = is_outlier.get()
        outlier_probability = outlier_probability.get()
    
    # Create class labels based on volume-only detection
    class_labels = np.array(["interphase"] * n, dtype=object)
    class_labels[is_fragment] = "interphase_fragment"  # Tiny fragments (segmentation artifacts)
    class_labels[is_small_outlier] = "apoptotic"  # Small outliers (biological)
    class_labels[is_large_outlier] = "mitotic"    # Large outliers
    
    return is_outlier.astype(bool), outlier_probability.astype(np.float64), class_labels


@dataclass
class BoundaryAlignmentResult:
    """Container for boundary alignment analysis results."""
    
    # Per-object metrics
    label_ids: NDArray[np.int32]
    boundary_gradient_mean: NDArray[np.float64]
    boundary_gradient_median: NDArray[np.float64]
    boundary_gradient_std: NDArray[np.float64]
    boundary_voxel_count: NDArray[np.int32]
    alignment_score: NDArray[np.float64]  # normalized by image mean
    percentile_rank: NDArray[np.float64]  # boundary gradient percentile in image
    
    # Aggregate metrics
    global_alignment_score: float
    global_percentile_rank: float
    image_gradient_mean: float
    image_gradient_std: float
    
    # Extended metrics (optional, None if not computed)
    mean_curvature: Optional[NDArray[np.float64]] = None
    curvature_std: Optional[NDArray[np.float64]] = None
    high_curvature_fraction: Optional[NDArray[np.float64]] = None
    profile_sharpness: Optional[NDArray[np.float64]] = None
    tail_fraction: Optional[NDArray[np.float64]] = None
    truncation_fraction: Optional[NDArray[np.float64]] = None
    
    # Z-depth metrics (for attenuation analysis)
    object_z_centroid: Optional[NDArray[np.float64]] = None  # Z-position of each object centroid
    z_attenuation_slope: Optional[float] = None  # Slope of score vs Z regression
    z_attenuation_r2: Optional[float] = None  # R² of score vs Z regression
    
    # Local SNR/CNR metrics (per-object, z-plane-based)
    local_snr: Optional[NDArray[np.float64]] = None  # mean_object / std_background at z
    local_cnr: Optional[NDArray[np.float64]] = None  # (mean_object - mean_background) / std_background
    object_mean_intensity: Optional[NDArray[np.float64]] = None  # Mean intensity inside mask
    background_median_at_z: Optional[NDArray[np.float64]] = None  # Median background at object's z-centroid
    background_mean_at_z: Optional[NDArray[np.float64]] = None  # Mean background at object's z-centroid
    background_std_at_z: Optional[NDArray[np.float64]] = None  # Std background at object's z-centroid
    
    # FOV-level aggregated SNR/CNR (for plots and per-FOV analysis)
    fov_snr: Optional[float] = None  # mean(all object voxels) / mean(background std per z)
    fov_cnr: Optional[float] = None  # (mean(all object voxels) - mean(bg)) / mean(bg std)
    fov_object_mean: Optional[float] = None  # Mean intensity of all object voxels in FOV
    fov_background_mean: Optional[float] = None  # Mean of per-z background mean values
    fov_background_std: Optional[float] = None  # Mean of per-z background std values
    
    # Object volume (for outlier detection of mitotic/apoptotic cells)
    object_volume: Optional[NDArray[np.int32]] = None  # Total voxels per object
    
    # Intensity offset (centroid_seg - centroid_int magnitude in um)
    intensity_offset_um: Optional[NDArray[np.float64]] = None
    
    # Cell state classification (computed from intensity + volume)
    object_class_label: Optional[NDArray] = None  # "interphase", "apoptotic", "mitotic", or "interphase_fragment"
    
    # Shape metrics (replace curvature-based roughness for over-segmentation detection)
    sphericity: Optional[NDArray[np.float64]] = None  # 1.0 = sphere, <0.5 = over-segmented
    solidity: Optional[NDArray[np.float64]] = None  # 1.0 = convex, <0.7 = fragmented
    sa_volume_ratio: Optional[NDArray[np.float64]] = None  # Higher = more complex surface
    surface_area_um2: Optional[NDArray[np.float64]] = None  # Surface area in physical units
    
    # Source file info (for batch processing)
    source_image: Optional[str] = None
    source_mask: Optional[str] = None
    
    # Normalization metadata (for reproducibility)
    normalization_region: str = "all"  # Region used for gradient normalization
    normalization_gradient_mean: Optional[float] = None  # Actual mean gradient used for normalization
    
    def to_dataframe(self, voxel_spacing: Tuple[float, float, float] = (1.0, 0.1625, 0.1625)) -> pd.DataFrame:
        """
        Convert per-object results to DataFrame.
        
        Parameters
        ----------
        voxel_spacing : Tuple[float, float, float]
            Voxel spacing in (Z, Y, X) order in micrometers. Default (1.0, 0.1625, 0.1625).
            Used to convert volume from voxels to um³.
        """
        # Compute voxel volume in um³
        voxel_volume_um3 = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
        
        data = {
            'label_id': self.label_ids,
            'boundary_gradient_mean': self.boundary_gradient_mean,
            'boundary_gradient_median': self.boundary_gradient_median,
            'boundary_gradient_std': self.boundary_gradient_std,
            'boundary_voxel_count': self.boundary_voxel_count,
            'alignment_score': self.alignment_score,
            'percentile_rank': self.percentile_rank,
        }
        
        # Add extended metrics if available
        if self.mean_curvature is not None:
            data['mean_curvature'] = self.mean_curvature
        if self.curvature_std is not None:
            data['curvature_std'] = self.curvature_std
        if self.high_curvature_fraction is not None:
            data['high_curvature_fraction'] = self.high_curvature_fraction
            # Add quality tier for high curvature fraction
            hcf_pct = self.high_curvature_fraction * 100
            hcf_quality = np.where(hcf_pct < 10, 'good',
                          np.where(hcf_pct < 30, 'acceptable',
                          np.where(hcf_pct < 50, 'warning', 'poor')))
            data['high_curvature_quality'] = hcf_quality
        if self.profile_sharpness is not None:
            data['profile_sharpness'] = self.profile_sharpness
        if self.tail_fraction is not None:
            data['tail_fraction'] = self.tail_fraction
            # Add quality tier for tail fraction (over-segmentation indicator)
            tf_pct = self.tail_fraction * 100
            tf_quality = np.where(tf_pct < 10, 'good',
                         np.where(tf_pct < 20, 'acceptable',
                         np.where(tf_pct < 40, 'warning', 'poor')))
            data['tail_fraction_quality'] = tf_quality
        if self.truncation_fraction is not None:
            data['truncation_fraction'] = self.truncation_fraction
            # Add quality tier for truncation fraction (under-segmentation indicator)
            trf_pct = self.truncation_fraction * 100
            trf_quality = np.where(trf_pct < 10, 'good',
                          np.where(trf_pct < 20, 'acceptable',
                          np.where(trf_pct < 40, 'warning', 'poor')))
            data['truncation_fraction_quality'] = trf_quality
        
        # Add shape metrics if available
        if self.sphericity is not None:
            data['sphericity'] = self.sphericity
            # Add quality tier for sphericity: Excellent >0.6, Poor ≤0.6
            sph_quality = np.where(self.sphericity > 0.6, 'excellent', 'poor')
            data['sphericity_quality'] = sph_quality
        if self.solidity is not None:
            data['solidity'] = self.solidity
            # Add quality tier for solidity: Exc ≥0.85, Acc 0.75-<0.85, Poor <0.75
            sol_quality = np.where(self.solidity >= 0.85, 'excellent',
                          np.where(self.solidity >= 0.75, 'acceptable', 'poor'))
            data['solidity_quality'] = sol_quality
        if self.sa_volume_ratio is not None:
            data['sa_volume_ratio'] = self.sa_volume_ratio
        if self.surface_area_um2 is not None:
            data['surface_area_um2'] = self.surface_area_um2
        
        # Add Z-depth metrics if available
        if self.object_z_centroid is not None:
            data['object_z_centroid'] = self.object_z_centroid
        
        # Add local SNR/CNR metrics if available
        if self.local_snr is not None:
            data['local_snr'] = self.local_snr
        if self.local_cnr is not None:
            data['local_cnr'] = self.local_cnr
        if self.object_mean_intensity is not None:
            data['object_mean_intensity'] = self.object_mean_intensity
        if self.background_median_at_z is not None:
            data['background_median_at_z'] = self.background_median_at_z
        if self.background_mean_at_z is not None:
            data['background_mean_at_z'] = self.background_mean_at_z
        if self.background_std_at_z is not None:
            data['background_std_at_z'] = self.background_std_at_z
        
        # Add FOV-level aggregated SNR/CNR (same value for all rows in this FOV)
        if self.fov_snr is not None:
            data['fov_snr'] = [self.fov_snr] * len(self.label_ids)
        if self.fov_cnr is not None:
            data['fov_cnr'] = [self.fov_cnr] * len(self.label_ids)
        if self.fov_object_mean is not None:
            data['fov_object_mean'] = [self.fov_object_mean] * len(self.label_ids)
        if self.fov_background_mean is not None:
            data['fov_background_mean'] = [self.fov_background_mean] * len(self.label_ids)
        if self.fov_background_std is not None:
            data['fov_background_std'] = [self.fov_background_std] * len(self.label_ids)
        
        # Add object volume and cell state classification if available
        if self.object_volume is not None:
            data['object_volume_voxels'] = self.object_volume
            data['object_volume_um3'] = self.object_volume * voxel_volume_um3
            # Use combined intensity + volume + sphericity classification
            intensities = self.object_mean_intensity if self.object_mean_intensity is not None else None
            sphericities = self.sphericity if self.sphericity is not None else None
            is_outlier, outlier_prob, class_labels = detect_volume_outliers(
                self.object_volume, intensities=intensities, sphericities=sphericities
            )
            data['is_outlier'] = is_outlier
            data['outlier_probability'] = outlier_prob
            data['object_class_label'] = class_labels
        
        # Add intensity offset (centroid_seg - centroid_int magnitude in um)
        if self.intensity_offset_um is not None:
            data['intensity_offset_um'] = self.intensity_offset_um
        
        # Add source file info if available
        if self.source_image is not None:
            data['source_image'] = [self.source_image] * len(self.label_ids)
        if self.source_mask is not None:
            data['source_mask'] = [self.source_mask] * len(self.label_ids)
        
        # Add normalization metadata (same for all rows, for reproducibility)
        data['normalization_region'] = [self.normalization_region] * len(self.label_ids)
        if self.normalization_gradient_mean is not None:
            data['normalization_gradient_mean'] = [self.normalization_gradient_mean] * len(self.label_ids)
            
        df = pd.DataFrame(data)
        extra = getattr(self, 'extra_columns', None)
        if extra is not None and len(extra):
            df = df.merge(extra, on='label_id', how='left')
        return df
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "=" * 60,
            "GRADIENT-BASED BOUNDARY ALIGNMENT ANALYSIS",
            "=" * 60,
            "",
            "INTERPRETATION:",
            "  - Alignment Score > 1.0: boundaries at edges (good)",
            "  - Alignment Score ~ 1.0: boundaries at random locations",
            "  - Alignment Score < 1.0: boundaries avoiding edges (bad)",
            "  - Percentile Rank: higher = boundaries at stronger gradients",
            "",
            "-" * 60,
            "AGGREGATE RESULTS:",
            f"  Global Alignment Score:  {self.global_alignment_score:.3f}",
            f"  Global Percentile Rank:  {self.global_percentile_rank:.1f}%",
            f"  Image Gradient Mean:     {self.image_gradient_mean:.3f}",
            f"  Image Gradient Std:      {self.image_gradient_std:.3f}",
            f"  Number of Objects:       {len(self.label_ids)}",
            "",
            "-" * 60,
            "NORMALIZATION:",
            f"  Region:                  {self.normalization_region}",
            f"  Normalization Mean:      {self.normalization_gradient_mean:.3f}" if self.normalization_gradient_mean else "  Normalization Mean:      N/A",
            "",
            "-" * 60,
            "PER-OBJECT STATISTICS:",
            f"  Alignment Score:  {np.mean(self.alignment_score):.3f} ± {np.std(self.alignment_score):.3f}",
            f"  Percentile Rank:  {np.mean(self.percentile_rank):.1f} ± {np.std(self.percentile_rank):.1f}%",
            f"  Min/Max Score:    {np.min(self.alignment_score):.3f} / {np.max(self.alignment_score):.3f}",
        ]
        
        # Add extended metrics if available
        if self.mean_curvature is not None:
            # Compute quality tier fractions for high curvature
            hcf_pct = self.high_curvature_fraction * 100
            n_total = len(hcf_pct)
            hcf_good = np.sum(hcf_pct < 10) / n_total * 100
            hcf_acceptable = np.sum((hcf_pct >= 10) & (hcf_pct < 30)) / n_total * 100
            hcf_warning = np.sum((hcf_pct >= 30) & (hcf_pct < 50)) / n_total * 100
            hcf_poor = np.sum(hcf_pct >= 50) / n_total * 100
            
            lines.extend([
                "",
                "-" * 60,
                "CURVATURE ANALYSIS:",
                f"  Mean Curvature:          {np.mean(self.mean_curvature):.4f} ± {np.std(self.mean_curvature):.4f}",
                f"  Curvature Std:           {np.mean(self.curvature_std):.4f} ± {np.std(self.curvature_std):.4f}",
                f"  High Curvature Fraction: {np.mean(self.high_curvature_fraction)*100:.1f}% ± {np.std(self.high_curvature_fraction)*100:.1f}%",
                "",
                "  High Curvature Quality Distribution:",
                f"    Good (<10%):           {hcf_good:.1f}% of objects",
                f"    Acceptable (10-30%):   {hcf_acceptable:.1f}% of objects",
                f"    Warning (30-50%):      {hcf_warning:.1f}% of objects",
                f"    Poor (>50%):           {hcf_poor:.1f}% of objects",
            ])
        
        if self.profile_sharpness is not None:
            # Compute quality tier fractions for tail and truncation
            tf_pct = self.tail_fraction * 100
            trf_pct = self.truncation_fraction * 100
            n_total = len(tf_pct)
            
            tf_good = np.sum(tf_pct < 10) / n_total * 100
            tf_acceptable = np.sum((tf_pct >= 10) & (tf_pct < 20)) / n_total * 100
            tf_warning = np.sum((tf_pct >= 20) & (tf_pct < 40)) / n_total * 100
            tf_poor = np.sum(tf_pct >= 40) / n_total * 100
            
            trf_good = np.sum(trf_pct < 10) / n_total * 100
            trf_acceptable = np.sum((trf_pct >= 10) & (trf_pct < 20)) / n_total * 100
            trf_warning = np.sum((trf_pct >= 20) & (trf_pct < 40)) / n_total * 100
            trf_poor = np.sum(trf_pct >= 40) / n_total * 100
            
            lines.extend([
                "",
                "-" * 60,
                "INTENSITY PROFILE ANALYSIS:",
                f"  Profile Sharpness:       {np.mean(self.profile_sharpness):.3f} ± {np.std(self.profile_sharpness):.3f}",
                f"  Tail Fraction:           {np.mean(self.tail_fraction)*100:.1f}% ± {np.std(self.tail_fraction)*100:.1f}%",
                f"  Truncation Fraction:     {np.mean(self.truncation_fraction)*100:.1f}% ± {np.std(self.truncation_fraction)*100:.1f}%",
                "",
                "  Tail Fraction (Over-segmentation) Quality:",
                f"    Good (<10%):           {tf_good:.1f}% of objects",
                f"    Acceptable (10-20%):   {tf_acceptable:.1f}% of objects",
                f"    Warning (20-40%):      {tf_warning:.1f}% of objects",
                f"    Poor (>40%):           {tf_poor:.1f}% of objects",
                "",
                "  Truncation Fraction (Under-segmentation) Quality:",
                f"    Good (<10%):           {trf_good:.1f}% of objects",
                f"    Acceptable (10-20%):   {trf_acceptable:.1f}% of objects",
                f"    Warning (20-40%):      {trf_warning:.1f}% of objects",
                f"    Poor (>40%):           {trf_poor:.1f}% of objects",
            ])
        
        # Add shape metrics summary if available
        if self.sphericity is not None:
            n_total = len(self.sphericity)
            sph_excellent = np.sum(self.sphericity > 0.6) / n_total * 100
            sph_poor = np.sum(self.sphericity <= 0.6) / n_total * 100
            
            lines.extend([
                "",
                "-" * 60,
                "SHAPE METRICS ANALYSIS:",
                f"  Sphericity (1.0 = sphere, ≤0.6 = poor):",
                f"    Mean:                  {np.mean(self.sphericity):.3f} ± {np.std(self.sphericity):.3f}",
                f"    Range:                 [{np.min(self.sphericity):.3f}, {np.max(self.sphericity):.3f}]",
                f"    Excellent (>0.6):      {sph_excellent:.1f}% of objects",
                f"    Poor (≤0.6):           {sph_poor:.1f}% of objects",
            ])
            
            if self.solidity is not None:
                sol_excellent = np.sum(self.solidity >= 0.85) / n_total * 100
                sol_acceptable = np.sum((self.solidity >= 0.75) & (self.solidity < 0.85)) / n_total * 100
                sol_poor = np.sum(self.solidity < 0.75) / n_total * 100
                
                lines.extend([
                    "",
                    f"  Solidity (1.0 = convex, <0.75 = poor):",
                    f"    Mean:                  {np.mean(self.solidity):.3f} ± {np.std(self.solidity):.3f}",
                    f"    Range:                 [{np.min(self.solidity):.3f}, {np.max(self.solidity):.3f}]",
                    f"    Excellent (≥0.85):     {sol_excellent:.1f}% of objects",
                    f"    Acceptable (0.75-<0.85): {sol_acceptable:.1f}% of objects",
                    f"    Poor (<0.75):          {sol_poor:.1f}% of objects",
                ])
            
            if self.sa_volume_ratio is not None:
                lines.extend([
                    "",
                    f"  SA/Volume Ratio (lower = smoother, sphere min ≈ 4.84):",
                    f"    Mean:                  {np.mean(self.sa_volume_ratio):.2f} ± {np.std(self.sa_volume_ratio):.2f}",
                    f"    Range:                 [{np.min(self.sa_volume_ratio):.2f}, {np.max(self.sa_volume_ratio):.2f}]",
                ])
            
            if self.surface_area_um2 is not None:
                lines.extend([
                    "",
                    f"  Surface Area (μm²):",
                    f"    Mean:                  {np.mean(self.surface_area_um2):.1f} ± {np.std(self.surface_area_um2):.1f}",
                    f"    Range:                 [{np.min(self.surface_area_um2):.1f}, {np.max(self.surface_area_um2):.1f}]",
                ])
        
        # Add Z-attenuation metrics if available
        if self.z_attenuation_slope is not None:
            lines.extend([
                "",
                "-" * 60,
                "Z-DEPTH ATTENUATION ANALYSIS:",
                f"  Z-Attenuation Slope:     {self.z_attenuation_slope:.4f} (score/voxel)",
                f"  R² (fit quality):        {self.z_attenuation_r2:.3f}",
            ])
            # Add interpretation
            if self.z_attenuation_slope < -0.01:
                lines.append("  Assessment:              Depth-dependent SNR degradation detected")
            elif self.z_attenuation_slope < 0.01:
                lines.append("  Assessment:              Good depth uniformity")
            else:
                lines.append("  Assessment:              Scores increase with depth (unusual)")
        
        # Add local SNR metrics if available
        if self.local_snr is not None:
            lines.extend([
                "",
                "-" * 60,
                "LOCAL SNR ANALYSIS (mean_object / std_background):",
                f"  Mean Local SNR:          {np.mean(self.local_snr):.2f} ± {np.std(self.local_snr):.2f}",
                f"  SNR Range:               {np.min(self.local_snr):.2f} - {np.max(self.local_snr):.2f}",
                f"  Median Local SNR:        {np.median(self.local_snr):.2f}",
            ])
            # Compute correlation between SNR and alignment score if available
            if len(self.local_snr) >= 3:
                from scipy import stats
                valid_mask = ~(np.isnan(self.local_snr) | np.isnan(self.alignment_score))
                if np.sum(valid_mask) >= 3:
                    corr, p_val = stats.pearsonr(
                        self.local_snr[valid_mask], 
                        self.alignment_score[valid_mask]
                    )
                    lines.append(f"  SNR-Score Correlation:   {corr:.3f} (p={p_val:.4f})")
        
        # Add local CNR metrics if available
        if self.local_cnr is not None:
            lines.extend([
                "",
                "-" * 60,
                "LOCAL CNR ANALYSIS ((mean_object - mean_bg) / std_bg):",
                f"  Mean Local CNR:          {np.mean(self.local_cnr):.2f} ± {np.std(self.local_cnr):.2f}",
                f"  CNR Range:               {np.min(self.local_cnr):.2f} - {np.max(self.local_cnr):.2f}",
                f"  Median Local CNR:        {np.median(self.local_cnr):.2f}",
            ])
            # Compute correlation between CNR and alignment score if available
            if len(self.local_cnr) >= 3:
                from scipy import stats
                valid_mask = ~(np.isnan(self.local_cnr) | np.isnan(self.alignment_score))
                if np.sum(valid_mask) >= 3:
                    corr, p_val = stats.pearsonr(
                        self.local_cnr[valid_mask], 
                        self.alignment_score[valid_mask]
                    )
                    lines.append(f"  CNR-Score Correlation:   {corr:.3f} (p={p_val:.4f})")
        
        # Add FOV-level SNR/CNR metrics if available
        if self.fov_snr is not None or self.fov_cnr is not None:
            lines.extend([
                "",
                "-" * 60,
                "FOV-LEVEL SNR/CNR (aggregated across all objects):",
            ])
            if self.fov_snr is not None:
                lines.append(f"  FOV SNR:                 {self.fov_snr:.2f}")
            if self.fov_cnr is not None:
                lines.append(f"  FOV CNR:                 {self.fov_cnr:.2f}")
            if self.fov_object_mean is not None:
                lines.append(f"  FOV Object Mean:         {self.fov_object_mean:.2f}")
            if self.fov_background_mean is not None:
                lines.append(f"  FOV Background Mean:     {self.fov_background_mean:.2f}")
            if self.fov_background_std is not None:
                lines.append(f"  FOV Background Std:      {self.fov_background_std:.2f}")
        
        # Add cell state classification analysis if available
        if self.object_volume is not None:
            # Use combined intensity + volume + sphericity classification
            intensities = self.object_mean_intensity if self.object_mean_intensity is not None else None
            sphericities = self.sphericity if self.sphericity is not None else None
            is_outlier, outlier_prob, class_labels = detect_volume_outliers(
                self.object_volume, intensities=intensities, sphericities=sphericities
            )
            
            # Count by class
            n_total = len(self.object_volume)
            n_interphase = int(np.sum(class_labels == "interphase"))
            n_fragment = int(np.sum(class_labels == "interphase_fragment"))
            n_apoptotic = int(np.sum(class_labels == "apoptotic"))
            n_mitotic = int(np.sum(class_labels == "mitotic"))
            
            # Determine classification method used
            method = "Intensity + Volume" if intensities is not None else "Volume Only"
            
            lines.extend([
                "",
                "-" * 60,
                f"CELL STATE CLASSIFICATION ({method}):",
                f"  Total Objects:           {n_total}",
                f"  Interphase:              {n_interphase} ({100.0 * n_interphase / n_total:.1f}%)",
                f"  Interphase Fragments:    {n_fragment} ({100.0 * n_fragment / n_total:.1f}%) - tiny segmentation artifacts",
                f"  Apoptotic:               {n_apoptotic} ({100.0 * n_apoptotic / n_total:.1f}%) - small + bright",
                f"  Mitotic:                 {n_mitotic} ({100.0 * n_mitotic / n_total:.1f}%) - various stages",
            ])
            
            if n_apoptotic + n_mitotic + n_fragment > 0:
                # Compute volume statistics by class
                interphase_mask = class_labels == "interphase"
                if np.sum(interphase_mask) > 0:
                    lines.append(f"  Interphase Volume:       {np.median(self.object_volume[interphase_mask]):.0f} voxels (median)")
                if n_fragment > 0:
                    fragment_mask = class_labels == "interphase_fragment"
                    lines.append(f"  Fragment Volume:         {np.median(self.object_volume[fragment_mask]):.0f} voxels (median)")
                if n_apoptotic > 0:
                    apoptotic_mask = class_labels == "apoptotic"
                    lines.append(f"  Apoptotic Volume:        {np.median(self.object_volume[apoptotic_mask]):.0f} voxels (median)")
                if n_mitotic > 0:
                    mitotic_mask = class_labels == "mitotic"
                    lines.append(f"  Mitotic Volume:          {np.median(self.object_volume[mitotic_mask]):.0f} voxels (median)")
            
            if intensities is not None:
                lines.extend([
                    "",
                    "  Classification uses combined intensity + volume metrics:",
                    "  - Interphase Fragment: Very small volume (<25% median) - segmentation artifacts",
                    "  - Apoptotic: Small volume + high intensity (condensed chromatin)",
                    "  - Mitotic: Large volume OR intermediate volume + intensity",
                    "  - Interphase: Normal range in both metrics (G1/S/G2)",
                ])
            else:
                lines.extend([
                    "",
                    "  Classification uses volume-only IQR method (intensity not available):",
                    "  - Interphase Fragment: Very small (< Q1 - 2.5*IQR or <25% median)",
                    "  - Apoptotic: Small volume outliers (< Q1 - 1.5*IQR)",
                    "  - Mitotic: Large volume outliers (> Q3 + 1.5*IQR)",
                ])
        
        lines.extend([
            "",
            "=" * 60,
        ])
        return "\n".join(lines)


@dataclass
class ReproducibilityResult:
    """Container for boundary reproducibility comparison results."""
    
    # Per-object metrics
    label_ids_mask1: NDArray[np.int32]
    label_ids_mask2: NDArray[np.int32]
    hausdorff_distance: NDArray[np.float64]
    surface_dice: NDArray[np.float64]
    
    # Aggregate metrics
    mean_hausdorff: float
    mean_surface_dice: float
    distance_unit: str
    surface_dice_tolerance: float
    surface_dice_tolerance_unit: str
    matched_objects: int
    eligible_mask1: int
    eligible_mask2: int
    match_rate_mask1: float
    match_rate_mask2: float
    object_count_delta: int
    object_count_delta_pct: float
    unmatched_mask1: int
    unmatched_mask2: int
    unmatched_mask1_volumes_voxels: NDArray[np.float64]
    unmatched_mask2_volumes_voxels: NDArray[np.float64]
    unmatched_mask1_volume_mean_vox: float
    unmatched_mask1_volume_median_vox: float
    unmatched_mask1_volume_total_vox: float
    unmatched_mask2_volume_mean_vox: float
    unmatched_mask2_volume_median_vox: float
    unmatched_mask2_volume_total_vox: float
    voxel_volume_um3: Optional[float]
    unmatched_mask1_volume_mean_um3: Optional[float]
    unmatched_mask1_volume_median_um3: Optional[float]
    unmatched_mask1_volume_total_um3: Optional[float]
    unmatched_mask2_volume_mean_um3: Optional[float]
    unmatched_mask2_volume_median_um3: Optional[float]
    unmatched_mask2_volume_total_um3: Optional[float]
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame."""
        return pd.DataFrame({
            'label_id_mask1': self.label_ids_mask1,
            'label_id_mask2': self.label_ids_mask2,
            'hausdorff_distance': self.hausdorff_distance,
            'surface_dice': self.surface_dice,
        })
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "=" * 60,
            "BOUNDARY REPRODUCIBILITY ANALYSIS",
            "=" * 60,
            "",
            "INTERPRETATION:",
            "  - Lower Hausdorff distance = more reproducible boundaries",
            "  - Higher Surface Dice = better boundary overlap",
            "",
            "-" * 60,
            "AGGREGATE RESULTS:",
            f"  Mean Hausdorff Distance: {self.mean_hausdorff:.3f} {self.distance_unit}",
            f"  Mean Surface Dice:       {self.mean_surface_dice:.3f}",
            f"  Surface Dice Tolerance:  {self.surface_dice_tolerance:.3f} {self.surface_dice_tolerance_unit}",
            f"  Matched Objects:         {self.matched_objects}",
            f"  Eligible (Mask 1):       {self.eligible_mask1}",
            f"  Eligible (Mask 2):       {self.eligible_mask2}",
            f"  Match Rate (Mask 1):     {self.match_rate_mask1:.1f}%",
            f"  Match Rate (Mask 2):     {self.match_rate_mask2:.1f}%",
            f"  Object Count Delta:      {self.object_count_delta} ({self.object_count_delta_pct:.1f}%)",
            f"  Unmatched in Mask 1:     {self.unmatched_mask1}",
            f"  Unmatched in Mask 2:     {self.unmatched_mask2}",
            f"  Unmatched Vol (M1):      mean {self.unmatched_mask1_volume_mean_vox:.1f} vox, "
            f"median {self.unmatched_mask1_volume_median_vox:.1f}, total {self.unmatched_mask1_volume_total_vox:.1f}",
            f"  Unmatched Vol (M2):      mean {self.unmatched_mask2_volume_mean_vox:.1f} vox, "
            f"median {self.unmatched_mask2_volume_median_vox:.1f}, total {self.unmatched_mask2_volume_total_vox:.1f}",
        ]
        if self.voxel_volume_um3 is not None:
            lines.extend([
                f"  Unmatched Vol (M1):      mean {self.unmatched_mask1_volume_mean_um3:.3f} µm³, "
                f"median {self.unmatched_mask1_volume_median_um3:.3f}, total {self.unmatched_mask1_volume_total_um3:.3f}",
                f"  Unmatched Vol (M2):      mean {self.unmatched_mask2_volume_mean_um3:.3f} µm³, "
                f"median {self.unmatched_mask2_volume_median_um3:.3f}, total {self.unmatched_mask2_volume_total_um3:.3f}",
            ])
        lines.extend([
            "",
            "=" * 60,
        ])
        return "\n".join(lines)


def extract_filename_prefix_with_channel(filename: str) -> str:
    """
    Extract filename prefix up to and including channel and timepoint.
    
    For a filename like '3500008201_20251202_Nikon1_3.1_5.1_S1_C1_T0001_cp_masks.tif',
    returns '3500008201_20251202_Nikon1_3.1_5.1_S1_C1_T0001' so that alignment_results.csv
    is written per channel and timepoint (e.g., ..._T0001_alignment_results.csv).
    
    Parameters
    ----------
    filename : str
        Filename to extract prefix from.
        
    Returns
    -------
    str
        Filename prefix up to and including channel and timepoint (e.g.,
        'sample_S1_C0_T0001'). If no timepoint pattern is found, returns prefix
        up to channel only. Falls back to stem without common suffixes if
        channel pattern not found.
    """
    import re
    from pathlib import Path
    
    # Remove extension first
    stem = Path(filename).stem
    
    # Try channel + timepoint first (e.g., _C1_T0001) so CSV is per channel and TP
    channel_timepoint_match = re.match(r'(.+_C\d+_T\d+)', stem)
    if channel_timepoint_match:
        return channel_timepoint_match.group(1)
    
    # Fallback: prefix up to and including channel only (backward compatibility)
    channel_match = re.match(r'(.+_C\d+)', stem)
    if channel_match:
        return channel_match.group(1)
    
    # Fallback: return the stem without common suffixes
    # Remove common mask suffixes like _cp_masks, _masks, etc.
    for suffix in ['_cp_masks', '_masks', '_labels', '_seg']:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    
    return stem


@dataclass
class PlotLimits:
    """
    Optional y- and x-axis limits for plots, derived from a reference run CSV.
    All fields are optional; None means use matplotlib auto-scaling.
    """

    alignment_score_ylim: Optional[Tuple[float, float]] = None
    alignment_score_xlim: Optional[Tuple[float, float]] = None
    percentile_rank_xlim: Optional[Tuple[float, float]] = None
    sa_volume_ratio_xlim: Optional[Tuple[float, float]] = None
    local_cnr_xlim: Optional[Tuple[float, float]] = None
    local_snr_xlim: Optional[Tuple[float, float]] = None
    object_count_ylim: Optional[Tuple[float, float]] = None
    cnr_normalized_ylim: Optional[Tuple[float, float]] = None
    z_depth_xlim: Optional[Tuple[float, float]] = None


def _pad_limits(
    lo: float, hi: float, padding_fraction: float = 0.05
) -> Tuple[float, float]:
    """Expand range by padding_fraction on each side; avoid zero span."""
    span = max(hi - lo, 1e-9)
    pad = span * padding_fraction
    return (lo - pad, hi + pad)


def compute_plot_limits_from_reference_csv(
    path: Path,
    padding_fraction: float = 0.05,
    z_um_per_slice: float = 1.0,
) -> Optional[PlotLimits]:
    """
    Compute plot axis limits from a reference run's per-object CSV.

    Reads the CSV produced by this script and derives min/max (with padding)
    for alignment_score, percentile_rank, local_cnr, local_snr, sa_volume_ratio,
    object count by Z-bin, normalized CNR (%), and Z-depth. Used to keep
    raw vs denoised panels on the same scale.

    Parameters
    ----------
    path : Path
        Path to the reference CSV file.
    padding_fraction : float
        Fraction of data range to add as padding (default 0.05).
    z_um_per_slice : float
        Physical distance (um) per Z-slice for Z-depth and CNR normalization.

    Returns
    -------
    Optional[PlotLimits]
        PlotLimits instance, or None if the CSV could not be read or is empty.
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None

    limits = PlotLimits()

    if "alignment_score" in df.columns:
        col = pd.to_numeric(df["alignment_score"], errors="coerce").dropna()
        if len(col) > 0:
            lo, hi = col.min(), col.max()
            limits.alignment_score_ylim = _pad_limits(lo, hi, padding_fraction)
            limits.alignment_score_xlim = _pad_limits(lo, hi, padding_fraction)

    if "percentile_rank" in df.columns:
        col = pd.to_numeric(df["percentile_rank"], errors="coerce").dropna()
        if len(col) > 0:
            lo, hi = col.min(), col.max()
            limits.percentile_rank_xlim = _pad_limits(lo, hi, padding_fraction)
            # Clamp to [0, 100] for percentile
            limits.percentile_rank_xlim = (
                max(0, limits.percentile_rank_xlim[0]),
                min(100, limits.percentile_rank_xlim[1]),
            )

    if "sa_volume_ratio" in df.columns:
        col = pd.to_numeric(df["sa_volume_ratio"], errors="coerce").dropna()
        if len(col) > 0:
            lo, hi = col.min(), col.max()
            limits.sa_volume_ratio_xlim = _pad_limits(lo, hi, padding_fraction)

    if "local_cnr" in df.columns:
        col = pd.to_numeric(df["local_cnr"], errors="coerce").dropna()
        if len(col) > 0:
            lo, hi = col.min(), col.max()
            limits.local_cnr_xlim = _pad_limits(lo, hi, padding_fraction)

    if "local_snr" in df.columns:
        col = pd.to_numeric(df["local_snr"], errors="coerce").dropna()
        if len(col) > 0:
            lo, hi = col.min(), col.max()
            limits.local_snr_xlim = _pad_limits(lo, hi, padding_fraction)

    if "object_z_centroid" in df.columns:
        z_slice = pd.to_numeric(df["object_z_centroid"], errors="coerce").dropna()
        if len(z_slice) > 0:
            z_physical = z_slice * z_um_per_slice
            lo, hi = z_physical.min(), z_physical.max()
            limits.z_depth_xlim = _pad_limits(lo, hi, padding_fraction)
            # Object count by Z-bin: bin and get max count
            n_bins = min(10, len(z_physical) // 5)
            n_bins = max(3, n_bins)
            z_bins = np.linspace(z_physical.min(), z_physical.max(), n_bins + 1)
            counts, _ = np.histogram(z_physical, bins=z_bins)
            max_count = int(np.max(counts)) if len(counts) > 0 else 0
            limits.object_count_ylim = (
                0,
                max_count + max(1, int(max_count * padding_fraction)),
            )

    if "local_cnr" in df.columns and "object_z_centroid" in df.columns:
        cnr = pd.to_numeric(df["local_cnr"], errors="coerce")
        z_slice = pd.to_numeric(df["object_z_centroid"], errors="coerce")
        valid = cnr.notna() & z_slice.notna()
        if valid.sum() > 0:
            cnr = cnr[valid].values
            z_slice = z_slice[valid].values
            z_physical = z_slice * z_um_per_slice
            z_p10 = np.percentile(z_physical, 10)
            initial_mask = z_physical <= z_p10
            if np.sum(initial_mask) > 0:
                cnr_initial = np.median(cnr[initial_mask])
                if cnr_initial > 0:
                    cnr_normalized = (cnr / cnr_initial) * 100
                    lo, hi = np.min(cnr_normalized), np.max(cnr_normalized)
                    limits.cnr_normalized_ylim = _pad_limits(
                        lo, hi, padding_fraction
                    )

    return limits


def match_images_to_masks(
    image_dir: Path,
    mask_dir: Path,
    mask_suffix: str = "_cp_masks",
) -> List[Tuple[Path, Path]]:
    """
    Match images to masks based on naming convention.
    
    Parameters
    ----------
    image_dir : Path
        Directory containing intensity images.
    mask_dir : Path
        Directory containing segmentation masks.
    mask_suffix : str
        Suffix added to image name to form mask name.
        Default: "_cp_masks" (e.g., image.tif -> image_cp_masks.tif)
    
    Returns
    -------
    List[Tuple[Path, Path]]
        List of (image_path, mask_path) tuples.
    
    Examples
    --------
    >>> pairs = match_images_to_masks(
    ...     Path("path/to/images"),
    ...     Path("path/to/masks")
    ... )
    >>> # Matches: image.tif -> image_cp_masks.tif
    """
    pairs = []
    
    # Get all TIFF files in image directory
    image_files = list(image_dir.glob("*.tif")) + list(image_dir.glob("*.tiff"))
    
    for image_path in sorted(image_files):
        # Skip if this looks like a mask file
        if mask_suffix in image_path.stem:
            continue
            
        # Construct expected mask filename
        mask_name = f"{image_path.stem}{mask_suffix}{image_path.suffix}"
        mask_path = mask_dir / mask_name
        
        if mask_path.exists():
            pairs.append((image_path, mask_path))
        else:
            print(f"Warning: No matching mask found for {image_path.name}")
            print(f"  Expected: {mask_name}")
    
    print(f"\nMatched {len(pairs)} image-mask pairs")
    return pairs


def compute_curvature_analysis(
    mask: NDArray[np.int32],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    curvature_threshold: float = 2.5,
    min_object_voxels: int = 100,
    use_gpu: bool = False,
    all_boundaries: Optional[NDArray[np.bool_]] = None,
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Compute local surface curvature statistics for each labeled object.
    
    Uses discrete curvature estimation based on surface normal variation.
    Real nuclear envelopes have smooth curvature; excessive high-frequency
    roughness suggests noise contamination rather than true morphology.
    
    Parameters
    ----------
    mask : NDArray[np.int32]
        3D label image with integer labels. Background should be 0.
    spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order.
    curvature_threshold : float
        Threshold for "high curvature" classification. Voxels with
        curvature above this are considered potentially noisy.
    min_object_voxels : int
        Minimum object size to analyze.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
    
    Returns
    -------
    Dict[int, Dict[str, float]]
        Dictionary mapping label_id to curvature metrics:
        - mean_curvature: average curvature magnitude
        - curvature_std: standard deviation of curvature
        - high_curvature_fraction: fraction of boundary with high curvature
    
    Notes
    -----
    Curvature is estimated using the Laplacian of the distance transform,
    which approximates mean curvature at the boundary.
    
    Optimized version: computes boundary and Laplacian once for all objects.
    """
    results = {}
    if objects is None:
        objects = object_slices(mask)
    labels = np.array(sorted(objects), dtype=mask.dtype)

    if len(labels) == 0:
        return results

    # Optimized: compute boundaries for all objects at once
    if all_boundaries is None:
        all_boundaries = find_boundaries(mask, mode='inner')
    
    # Compute global distance transform from background (faster than per-object)
    # For curvature, we use a different approach: gradient-based curvature estimation
    start_time = time.time()
    
    # Convert label mask to binary mask for Laplacian computation
    # This ensures consistent curvature values regardless of label IDs
    binary_mask_global = (mask > 0).astype(np.float32)
    
    # Use GPU if available and requested
    if use_gpu and CUPY_AVAILABLE:
        mask_gpu = cp.asarray(binary_mask_global)
        
        # Compute gradient-based curvature estimation on GPU
        # Using Sobel filters for gradient computation
        
        # Laplacian approximation (sum of second derivatives)
        laplacian = cp_ndimage.laplace(mask_gpu)
        laplacian_cpu = cp.asnumpy(laplacian)
        
        del mask_gpu, laplacian
        free_gpu_memory()
    else:
        # CPU version - compute Laplacian of binary mask edges
        # Use a faster approximation based on gradient magnitude
        laplacian_cpu = ndimage.laplace(binary_mask_global)
    
    # Process each label using pre-computed data
    total_labels = len(labels)
    for i, label_id in enumerate(labels):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"      Curvature: processing object {i+1}/{total_labels}   ", end='\r', flush=True)
        sl = objects[int(label_id)]
        binary_mask = (mask[sl] == label_id)
        
        # Skip small objects
        obj_size = np.sum(binary_mask)
        if obj_size < min_object_voxels:
            continue
        
        try:
            # Get boundary for this object from pre-computed boundaries
            boundary = all_boundaries[sl] & binary_mask
            
            if np.sum(boundary) < 10:
                continue
            
            # Sample curvature at boundary using Laplacian magnitude
            boundary_curvature = np.abs(laplacian_cpu[sl][boundary])
            
            # Compute statistics
            mean_curv = float(np.mean(boundary_curvature))
            std_curv = float(np.std(boundary_curvature))
            high_curv_frac = float(np.mean(boundary_curvature > curvature_threshold))
            
            results[label_id] = {
                'mean_curvature': mean_curv,
                'curvature_std': std_curv,
                'high_curvature_fraction': high_curv_frac,
            }
        except Exception as e:
            warnings.warn(f"Curvature computation failed for label {label_id}: {e}")
            continue
    
    print(" " * 60, end='\r')  # Clear progress line
    elapsed = time.time() - start_time
    print(f"    Curvature analysis completed in {elapsed:.1f}s for {len(results)} objects")
    
    return results


@dataclass
class ShapeMetricsResult:
    """
    Results from shape-based surface analysis.
    
    Shape quality is assessed using three complementary metrics:
    - Sphericity: How close to a sphere (1.0 = perfect sphere)
    - Solidity: How convex the object is (1.0 = fully convex)
    - SA/V ratio: Surface complexity (sphere minimum ~4.84)
    
    POOR SEGMENTATION INDICATORS:
    - SA/V ratio > 8 AND solidity < 0.8: Strong indicator of poor 3D segmentation
    - Sphericity < 0.5: May indicate over-segmentation or irregular shapes
    - Low sphericity + low solidity together = fragmented/noisy boundaries
    
    These metrics are more reliable than curvature for detecting segmentation issues.
    """
    label_ids: NDArray[np.int32]
    volumes: NDArray[np.float64]  # in voxels
    surface_areas: NDArray[np.float64]  # in physical units (um^2)
    
    # Core shape quality metrics (all three together = "shape quality")
    sphericity: NDArray[np.float64]  # 1.0 = sphere, <0.5 = over-segmented
    solidity: NDArray[np.float64]  # 1.0 = convex, <0.8 = fragmented
    sa_volume_ratio: NDArray[np.float64]  # sphere min ~4.84, >8 = poor segmentation
    
    # Per-FOV percentile ranks (0-100)
    sphericity_percentile: NDArray[np.float64]
    solidity_percentile: NDArray[np.float64]
    sa_volume_ratio_percentile: NDArray[np.float64]
    
    def to_dict(self) -> Dict[str, NDArray]:
        """Return dictionary for DataFrame construction."""
        return {
            'label_id': self.label_ids,
            'volume_voxels': self.volumes,
            'surface_area_um2': self.surface_areas,
            'sphericity': self.sphericity,
            'solidity': self.solidity,
            'sa_volume_ratio': self.sa_volume_ratio,
            'sphericity_pctl': self.sphericity_percentile,
            'solidity_pctl': self.solidity_percentile,
            'sa_volume_ratio_pctl': self.sa_volume_ratio_percentile,
        }


def compute_percentile_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Compute percentile rank for each value within the array.
    
    Returns the percentage of values that are <= each value.
    """
    n = len(values)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([50.0])
    
    # Rank-based percentile (handles ties by averaging)
    sorted_indices = np.argsort(values)
    ranks = np.empty_like(sorted_indices, dtype=np.float64)
    ranks[sorted_indices] = np.arange(n)
    
    # Convert to percentile (0-100 scale)
    percentiles = 100.0 * (ranks + 0.5) / n
    return percentiles


def compute_surface_area_marching_cubes(
    binary_mask: NDArray[np.bool_],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Compute surface area using marching cubes algorithm.
    
    More accurate than voxel counting for smooth surfaces.
    Falls back to boundary voxel count if marching cubes fails.
    
    Parameters
    ----------
    binary_mask : NDArray[np.bool_]
        3D binary mask for a single object.
    spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order in physical units.
    
    Returns
    -------
    float
        Surface area in physical units squared (e.g., um^2).
    """
    try:
        # Pad to ensure closed surface
        padded = np.pad(binary_mask, pad_width=1, mode='constant', constant_values=0)
        
        # Marching cubes to extract isosurface
        verts, faces, _, _ = marching_cubes(
            padded.astype(np.float32), 
            level=0.5,
            spacing=spacing
        )
        
        # Compute mesh surface area
        area = mesh_surface_area(verts, faces)
        return float(area)
        
    except Exception:
        # Fallback: count boundary voxels (less accurate but robust)
        eroded = ndimage.binary_erosion(binary_mask)
        boundary = binary_mask & ~eroded
        # Approximate area assuming cubic voxels
        voxel_face_area = spacing[1] * spacing[2]  # Assuming similar XY spacing
        return float(np.sum(boundary) * voxel_face_area)


def compute_convex_hull_volume(
    binary_mask: NDArray[np.bool_],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Compute volume of convex hull enclosing the object.
    
    Returns object volume if convex hull computation fails.
    
    Parameters
    ----------
    binary_mask : NDArray[np.bool_]
        3D binary mask for a single object.
    spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order in physical units.
    
    Returns
    -------
    float
        Convex hull volume in physical units cubed (e.g., um^3).
    """
    # Hull vertices are always surface voxels (a voxel whose 6 neighbours are all
    # inside is the midpoint of two object voxels), so the hull of the surface
    # voxels is the hull of the object, from far fewer points.
    surface = binary_mask & ~ndimage.binary_erosion(binary_mask)
    coords = np.array(np.where(surface)).T  # Shape: (N, 3)
    
    if len(coords) < 4:
        # Need at least 4 points for 3D convex hull
        return float(np.sum(binary_mask) * np.prod(spacing))
    
    # Scale by spacing
    coords_scaled = coords * np.array(spacing)
    
    try:
        hull = ConvexHull(coords_scaled)
        return float(hull.volume)
    except Exception:
        # Fallback: return object volume (solidity = 1.0)
        return float(np.sum(binary_mask) * np.prod(spacing))


def _process_single_object_shape(
    label_id: int,
    volume_voxels: int,
    binary_crop: NDArray[np.bool_],
    spacing: Tuple[float, float, float],
    voxel_volume: float,
) -> Optional[Tuple[int, float, float, float, float, float]]:
    """
    Process a single object to compute shape metrics.

    Used for parallel processing with joblib. ``binary_crop`` is the object's
    bounding box grown by 2 voxels (clipped to the volume), as before.

    Returns
    -------
    Tuple or None
        (label_id, volume_voxels, surface_area, sphericity, solidity, sa_v_ratio)
        or None if computation fails.
    """
    try:
        # Volume in physical units
        volume = float(volume_voxels) * voxel_volume

        # Surface area via marching cubes on cropped region
        surface_area = compute_surface_area_marching_cubes(binary_crop, spacing)

        # Sphericity: ψ = π^(1/3) * (6V)^(2/3) / A
        sphericity = (np.pi ** (1/3)) * ((6 * volume) ** (2/3)) / surface_area
        sphericity = min(sphericity, 1.0)  # Cap at 1.0

        # Solidity: V / V_convex (on cropped region)
        convex_volume = compute_convex_hull_volume(binary_crop, spacing)
        solidity = volume / convex_volume if convex_volume > 0 else 1.0
        solidity = min(solidity, 1.0)  # Cap at 1.0

        # SA/V ratio (normalized for scale independence)
        sa_v_ratio = surface_area / (volume ** (2/3))

        return (label_id, volume_voxels, surface_area, sphericity, solidity, sa_v_ratio)

    except Exception:
        return None


def compute_shape_metrics(
    mask: NDArray[np.int32],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_object_voxels: int = 100,
    use_gpu: bool = False,
    n_jobs: int = -1,
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
) -> ShapeMetricsResult:
    """
    Compute shape-based surface metrics for all labeled objects.
    
    Optimized with regionprops for efficient property extraction, bounding box
    cropping to reduce array sizes, and parallel processing via joblib.
    
    Parameters
    ----------
    mask : NDArray[np.int32]
        3D label image with integer labels. Background should be 0.
    spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order in physical units (e.g., micrometers).
    min_object_voxels : int
        Minimum object size to analyze.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration for volume counting.
    n_jobs : int
        Number of parallel jobs for shape metric computation. -1 uses all CPUs.
        
    Returns
    -------
    ShapeMetricsResult
        Dataclass containing all shape metrics and percentile ranks.
        
    Notes
    -----
    These three metrics together constitute "shape quality" and are the most
    reliable indicators of poor 3D segmentation (more so than curvature metrics).
    
    Sphericity: ψ = π^(1/3) * (6V)^(2/3) / A
        - 1.0 for perfect sphere
        - Lower values indicate more complex/rough surfaces
        - Over-segmented objects typically have ψ < 0.5
        
    Solidity: S = V / V_convex
        - 1.0 for convex objects
        - Lower values indicate concavities/fragmentation
        - Poor segmentation typically has S < 0.8
        
    SA/V Ratio: ρ = A / V^(2/3)
        - Normalized to be scale-independent
        - Higher values indicate more surface complexity
        - Minimum value for sphere: (36π)^(1/3) ≈ 4.836
        - Poor segmentation typically has ρ > 8
        
    POOR SEGMENTATION DETECTION:
        SA/V ratio > 8 AND solidity < 0.8 is a strong indicator of poor 3D
        segmentation. This combination is more reliable than sphericity alone.
    """
    start_time = time.time()
    
    # Bounding boxes and voxel counts in one pass each
    print(f"    Computing region properties...")
    if objects is None:
        objects = object_slices(mask)
    counts = np.bincount(mask.ravel())

    # Filter by minimum size
    valid_objects = [(lid, sl) for lid, sl in sorted(objects.items()) if counts[lid] >= min_object_voxels]
    total_objects = len(valid_objects)
    
    if total_objects == 0:
        print(f"    No objects with >= {min_object_voxels} voxels found")
        return ShapeMetricsResult(
            label_ids=np.array([], dtype=np.int32),
            volumes=np.array([], dtype=np.float64),
            surface_areas=np.array([], dtype=np.float64),
            sphericity=np.array([], dtype=np.float64),
            solidity=np.array([], dtype=np.float64),
            sa_volume_ratio=np.array([], dtype=np.float64),
            sphericity_percentile=np.array([], dtype=np.float64),
            solidity_percentile=np.array([], dtype=np.float64),
            sa_volume_ratio_percentile=np.array([], dtype=np.float64),
        )
    
    # Compute voxel volume for physical units
    voxel_volume = np.prod(spacing)
    
    print(f"    Computing shape metrics for {total_objects} objects (parallel, n_jobs={n_jobs})...")
    
    # Parallel processing using joblib with bounding box optimization
    # Workers get the object's own crop (bbox + 2 voxels, as before), never the full mask
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_process_single_object_shape)(
            lid, int(counts[lid]), mask[expand_slices(sl, mask.shape, 2)] == lid, spacing, voxel_volume
        )
        for lid, sl in valid_objects
    )
    
    # Filter out failed results and unpack
    valid_results = [r for r in results if r is not None]
    
    if len(valid_results) == 0:
        print(f"    Shape metrics: all computations failed")
        return ShapeMetricsResult(
            label_ids=np.array([], dtype=np.int32),
            volumes=np.array([], dtype=np.float64),
            surface_areas=np.array([], dtype=np.float64),
            sphericity=np.array([], dtype=np.float64),
            solidity=np.array([], dtype=np.float64),
            sa_volume_ratio=np.array([], dtype=np.float64),
            sphericity_percentile=np.array([], dtype=np.float64),
            solidity_percentile=np.array([], dtype=np.float64),
            sa_volume_ratio_percentile=np.array([], dtype=np.float64),
        )
    
    # Unpack results
    valid_labels = [r[0] for r in valid_results]
    volumes = [r[1] for r in valid_results]
    surface_areas = [r[2] for r in valid_results]
    sphericities = [r[3] for r in valid_results]
    solidities = [r[4] for r in valid_results]
    sa_v_ratios = [r[5] for r in valid_results]
    
    elapsed = time.time() - start_time
    print(f"    Shape metrics computed for {len(valid_labels)} objects in {elapsed:.1f}s")
    
    # Convert to arrays
    label_arr = np.array(valid_labels, dtype=np.int32)
    volume_arr = np.array(volumes, dtype=np.float64)
    sa_arr = np.array(surface_areas, dtype=np.float64)
    sphericity_arr = np.array(sphericities, dtype=np.float64)
    solidity_arr = np.array(solidities, dtype=np.float64)
    sa_v_arr = np.array(sa_v_ratios, dtype=np.float64)
    
    # Compute percentile ranks
    # Note: For sphericity and solidity, higher is better (so high percentile = good)
    # For SA/V ratio, lower is better (so high percentile = potentially bad)
    sphericity_pctl = compute_percentile_ranks(sphericity_arr)
    solidity_pctl = compute_percentile_ranks(solidity_arr)
    sa_v_pctl = compute_percentile_ranks(sa_v_arr)
    
    return ShapeMetricsResult(
        label_ids=label_arr,
        volumes=volume_arr,
        surface_areas=sa_arr,
        sphericity=sphericity_arr,
        solidity=solidity_arr,
        sa_volume_ratio=sa_v_arr,
        sphericity_percentile=sphericity_pctl,
        solidity_percentile=solidity_pctl,
        sa_volume_ratio_percentile=sa_v_pctl,
    )


def print_shape_metrics_summary(result: ShapeMetricsResult) -> str:
    """Generate summary string for shape metrics."""
    if len(result.label_ids) == 0:
        return "SHAPE METRICS SUMMARY\n" + "=" * 40 + "\nNo objects analyzed."
    
    lines = [
        "SHAPE METRICS SUMMARY",
        "=" * 40,
        f"Objects analyzed: {len(result.label_ids)}",
        "",
        "Sphericity (1.0 = perfect sphere; >0.6 = excellent, ≤0.6 = poor):",
        f"  Mean: {np.mean(result.sphericity):.3f} ± {np.std(result.sphericity):.3f}",
        f"  Range: [{np.min(result.sphericity):.3f}, {np.max(result.sphericity):.3f}]",
        f"  Objects with sphericity ≤ 0.6 (poor): {np.sum(result.sphericity <= 0.6)} ({100*np.mean(result.sphericity <= 0.6):.1f}%)",
        "",
        "Solidity (1.0 = convex; Exc ≥0.85, Acc 0.75-<0.85, Poor <0.75):",
        f"  Mean: {np.mean(result.solidity):.3f} ± {np.std(result.solidity):.3f}",
        f"  Range: [{np.min(result.solidity):.3f}, {np.max(result.solidity):.3f}]",
        f"  Objects with solidity < 0.75 (poor): {np.sum(result.solidity < 0.75)} ({100*np.mean(result.solidity < 0.75):.1f}%)",
        "",
        "SA/Volume Ratio (lower = smoother, sphere minimum ≈ 4.84):",
        f"  Mean: {np.mean(result.sa_volume_ratio):.2f} ± {np.std(result.sa_volume_ratio):.2f}",
        f"  Range: [{np.min(result.sa_volume_ratio):.2f}, {np.max(result.sa_volume_ratio):.2f}]",
    ]
    return "\n".join(lines)


def compute_intensity_profile_analysis(
    image: NDArray,
    mask: NDArray[np.int32],
    n_rays: int = 20,  # Reduced default for speed
    extension_fraction: float = 0.3,
    min_object_voxels: int = 100,
    use_gpu: bool = False,
    all_boundaries: Optional[NDArray[np.bool_]] = None,
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Analyze radial intensity profiles from object centroid to boundary.
    
    Samples intensity along rays from centroid outward, computing metrics
    that indicate boundary detection quality:
    - Sharp drop at boundary = good detection
    - Gradual tail beyond boundary = over-segmentation
    - Drop before boundary = under-segmentation
    
    Note: The ray-tracing algorithm is inherently serial, so GPU acceleration
    is limited to boundary computation and array statistics. The per-ray
    sampling remains CPU-based.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image.
    mask : NDArray[np.int32]
        3D label image with integer labels.
    n_rays : int
        Number of rays to sample per object (reduced for speed).
    extension_fraction : float
        How far beyond boundary to sample (as fraction of object radius).
    min_object_voxels : int
        Minimum object size to analyze.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration where possible.
    
    Returns
    -------
    Dict[int, Dict[str, float]]
        Dictionary mapping label_id to profile metrics:
        - profile_sharpness: max gradient at boundary (higher = better)
        - tail_fraction: intensity fraction beyond boundary (high = over-seg)
        - truncation_fraction: intensity drop before boundary (high = under-seg)
    """
    # Determine if we can use GPU for some operations
    gpu_mode = use_gpu and CUPY_AVAILABLE
    
    results = {}
    
    # Ensure we're working with numpy arrays for this function (ray-tracing is CPU)
    if gpu_mode and isinstance(mask, cp.ndarray):
        mask_cpu = mask.get()
    else:
        mask_cpu = np.asarray(mask)
    
    if gpu_mode and isinstance(image, cp.ndarray):
        image_cpu = image.get()
    else:
        image_cpu = np.asarray(image)
    
    if objects is None:
        objects = object_slices(mask_cpu)
    labels = np.array(sorted(objects), dtype=mask_cpu.dtype)
    
    if len(labels) == 0:
        return results
    
    start_time = time.time()
    image_float = image_cpu.astype(np.float64)
    
    # Pre-compute all boundaries at once for efficiency
    if all_boundaries is None:
        all_boundaries = find_boundaries(mask_cpu, mode='inner')
    
    # Use regionprops for efficient centroid computation
    from skimage.measure import regionprops
    props = regionprops(mask_cpu)
    centroids = {p.label: p.centroid for p in props}
    
    total_labels = len(labels)
    for i, label_id in enumerate(labels):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"      Profiles: processing object {i+1}/{total_labels}   ", end='\r', flush=True)
        if label_id not in centroids:
            continue
            
        sl = objects[int(label_id)]
        binary_mask = (mask_cpu[sl] == label_id)
        
        # Skip small objects
        obj_size = np.sum(binary_mask)
        if obj_size < min_object_voxels:
            continue
        
        try:
            centroid = centroids[label_id]
            if any(np.isnan(centroid)):
                continue
            
            # Get boundary voxels for this object
            boundary = all_boundaries[sl] & binary_mask
            boundary_coords = np.array(np.where(boundary)).T + np.array([s.start for s in sl])
            
            if len(boundary_coords) < 10:
                continue
            
            # Sample fewer rays for speed
            n_samples = min(n_rays, len(boundary_coords))
            ray_indices = np.random.choice(len(boundary_coords), n_samples, replace=False)
            
            sharpness_values = []
            tail_fractions = []
            truncation_fractions = []
            
            # Compute dynamic truncation threshold based on interior statistics
            # This adapts to preprocessed images with lower/uniform intensity
            interior_mask = binary_mask & ~boundary
            interior_values = image_float[sl][interior_mask]
            if len(interior_values) > 10:
                interior_mean = np.mean(interior_values)
                interior_std = np.std(interior_values)
                # Dynamic threshold: intensity significantly below interior mean
                # Normalized to max intensity scale (will be compared after normalization)
                if interior_mean > 0:
                    truncation_threshold = (interior_mean - interior_std) / interior_mean
                    truncation_threshold = max(0.3, min(0.9, truncation_threshold))
                else:
                    truncation_threshold = 0.5  # Fallback
            else:
                truncation_threshold = 0.5  # Fallback for small objects
            
            centroid = np.array(centroid)
            shape_limits = np.array([s-1 for s in image.shape])
            
            for idx in ray_indices:
                boundary_point = boundary_coords[idx].astype(np.float64)
                
                # Create ray from centroid through boundary point
                direction = boundary_point - centroid
                distance = np.linalg.norm(direction)
                if distance < 1:
                    continue
                direction = direction / distance
                
                # Sample along ray (inside + extension beyond boundary)
                n_points = int(distance * (1 + extension_fraction))
                if n_points < 5:
                    continue
                
                # Vectorized ray sampling
                t_values = np.arange(n_points)
                points = centroid + np.outer(t_values, direction)
                points = np.clip(points.astype(int), 0, shape_limits)
                
                ray_intensities = image_float[points[:, 0], points[:, 1], points[:, 2]]
                
                if len(ray_intensities) < 3:
                    continue
                
                boundary_idx = int(distance)
                
                # Compute gradient along ray
                ray_gradient = np.gradient(ray_intensities)
                
                # Profile sharpness: max negative gradient near boundary
                start_idx = max(0, boundary_idx-2)
                end_idx = min(len(ray_gradient), boundary_idx+3)
                if end_idx > start_idx:
                    sharpness = np.max(np.abs(ray_gradient[start_idx:end_idx]))
                    sharpness_values.append(sharpness)
                
                # Normalize intensities
                if boundary_idx > 0:
                    max_int = np.max(ray_intensities[:boundary_idx+1])
                else:
                    max_int = 1
                    
                if max_int > 0:
                    normalized = ray_intensities / max_int
                    
                    # Tail fraction: mean intensity beyond boundary
                    if boundary_idx < len(normalized) - 1:
                        tail_fractions.append(np.mean(normalized[boundary_idx+1:]))
                    
                    # Truncation: check if intensity drops before boundary
                    # Uses dynamic threshold based on interior statistics
                    if boundary_idx > 2:
                        pre_boundary = normalized[boundary_idx-2:boundary_idx]
                        pre_boundary_mean = np.mean(pre_boundary)
                        if pre_boundary_mean < truncation_threshold:
                            # Intensity dropped before reaching boundary (under-segmentation)
                            truncation_fractions.append(truncation_threshold - pre_boundary_mean)
                        else:
                            truncation_fractions.append(0.0)
            
            if sharpness_values:
                results[label_id] = {
                    'profile_sharpness': float(np.mean(sharpness_values)),
                    'tail_fraction': float(np.mean(tail_fractions)) if tail_fractions else 0.0,
                    'truncation_fraction': float(np.mean(truncation_fractions)) if truncation_fractions else 0.0,
                }
        except Exception as e:
            warnings.warn(f"Profile analysis failed for label {label_id}: {e}")
            continue
    
    print(" " * 60, end='\r')  # Clear progress line
    elapsed = time.time() - start_time
    print(f"    Profile analysis completed in {elapsed:.1f}s for {len(results)} objects")
    
    return results


def _min_distances_to_set(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    batch_size: int = 2000,
    use_gpu: bool = False,
) -> NDArray[np.float64]:
    """
    For each point in A, return the minimum distance to any point in B.

    GPU path uses batched cdist (or batched broadcast fallback); CPU path
    uses scipy.spatial.cKDTree for O(N log M) complexity.

    Parameters
    ----------
    A : NDArray[np.float64]
        Query points, shape (N, 3).
    B : NDArray[np.float64]
        Reference points, shape (M, 3).
    batch_size : int
        Chunk size for GPU batched computation (only when use_gpu is True).
    use_gpu : bool
        If True and CuPy available, use GPU; otherwise use CPU cKDTree.

    Returns
    -------
    NDArray[np.float64]
        One-dimensional array of length N: min distance from A[i] to B.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.size == 0:
        return np.array([], dtype=np.float64)
    if B.size == 0:
        return np.full(len(A), np.inf, dtype=np.float64)

    if use_gpu and CUPY_AVAILABLE:
        try:
            from cupyx.scipy.spatial.distance import cdist as cp_cdist
        except ImportError:
            cp_cdist = None

        xp = cp
        A_g = cp.asarray(A)
        B_g = cp.asarray(B)
        n_a = len(A)
        min_dists_list = []
        for start in range(0, n_a, batch_size):
            end = min(start + batch_size, n_a)
            chunk = A_g[start:end]
            if cp_cdist is not None:
                d = cp_cdist(chunk, B_g, metric='euclidean')
            else:
                # Fallback: batched broadcast (chunk (batch,3), B (M,3))
                diff = chunk[:, None, :] - B_g[None, :, :]
                d = cp.sqrt((diff ** 2).sum(axis=2))
            min_dists_list.append(cp.min(d, axis=1))
        min_dists_g = cp.concatenate(min_dists_list)
        return cp.asnumpy(min_dists_g).astype(np.float64, copy=False)

    tree = cKDTree(B)
    dists, _ = tree.query(A, k=1)
    return np.asarray(dists, dtype=np.float64).ravel()


def compute_boundary_reproducibility(
    mask1: NDArray[np.int32],
    mask2: NDArray[np.int32],
    tolerance: float = 2.0,
    min_object_voxels: int = 100,
    use_gpu: bool = False,
    spacing: Optional[Tuple[float, float, float]] = None,
    max_boundary_points: Optional[int] = 10000,
    batch_size: int = 2000,
) -> ReproducibilityResult:
    """
    Compute boundary reproducibility between two segmentations.

    Compares segmentations of the same data with different parameters
    to assess how stable the detected boundaries are.

    Parameters
    ----------
    mask1 : NDArray[np.int32]
        First segmentation mask.
    mask2 : NDArray[np.int32]
        Second segmentation mask.
    tolerance : float
        Tolerance in voxels for surface Dice computation. When spacing is
        provided, this is converted to physical units using mean spacing.
    min_object_voxels : int
        Minimum object size to analyze.
    use_gpu : bool
        If True and CuPy available, use GPU for distance computations.
    spacing : Optional[Tuple[float, float, float]]
        Z, Y, X voxel spacing. If provided, distances are computed in
        physical units (µm).
    max_boundary_points : Optional[int]
        If set, subsample boundaries to this many points per object to bound
        memory and time (default 10000). None disables subsampling.
    batch_size : int
        Chunk size for GPU batched cdist (only when use_gpu is True).

    Returns
    -------
    ReproducibilityResult
        Dataclass containing per-object and aggregate reproducibility metrics.

    Notes
    -----
    Objects are matched based on centroid proximity. Hausdorff distance
    is the max of min-distances (symmetric). Surface Dice is the fraction
    of boundary points within tolerance of the other boundary.
    """
    # Get labels from both masks
    labels1 = np.unique(mask1)
    labels1 = labels1[labels1 != 0]
    labels2 = np.unique(mask2)
    labels2 = labels2[labels2 != 0]

    spacing_arr = np.array(spacing, dtype=np.float64) if spacing is not None else None
    if spacing_arr is not None:
        distance_unit = "µm"
        spacing_mean = float(np.mean(spacing_arr))
        tolerance_value = tolerance * spacing_mean
        surface_dice_tolerance_unit = "µm"
        match_threshold = 20.0 * spacing_mean
        voxel_volume_um3 = float(np.prod(spacing_arr))
    else:
        distance_unit = "voxels"
        tolerance_value = tolerance
        surface_dice_tolerance_unit = "voxels"
        match_threshold = 20.0
        voxel_volume_um3 = None
    
    # Compute centroids for matching (per-object crops)
    objects1 = object_slices(mask1)
    objects2 = object_slices(mask2)
    counts1_all = np.bincount(mask1.ravel())
    counts2_all = np.bincount(mask2.ravel())

    def _centroids(mask, objects, counts):
        out = {}
        for label_id, sl in sorted(objects.items()):
            if counts[label_id] >= min_object_voxels:
                local = center_of_mass(mask[sl] == label_id)
                out[label_id] = tuple(c + s.start for c, s in zip(local, sl))
        return out

    centroids1 = _centroids(mask1, objects1, counts1_all)
    centroids2 = _centroids(mask2, objects2, counts2_all)

    # Match objects by closest centroids: greedy in label order, each label2
    # used once, first minimum wins (same result as the previous nested loop)
    matched_pairs = []
    used_labels2 = set()
    keys2 = list(centroids2.keys())
    if centroids1 and keys2:
        c1 = np.array(list(centroids1.values()), dtype=np.float64)
        c2 = np.array([centroids2[k] for k in keys2], dtype=np.float64)
        if spacing_arr is not None:
            c1 = c1 * spacing_arr
            c2 = c2 * spacing_arr
        dist = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=2)
        used = np.zeros(len(keys2), dtype=bool)
        for i, label1 in enumerate(centroids1):
            row = np.where(used, np.inf, dist[i])
            j = int(np.argmin(row))
            if row[j] < match_threshold:
                matched_pairs.append((label1, keys2[j]))
                used_labels2.add(keys2[j])
                used[j] = True
    
    # Compute metrics for matched pairs
    label_ids1 = []
    label_ids2 = []
    hausdorff_distances = []
    surface_dices = []
    
    for label1, label2 in matched_pairs:
        try:
            # Extract boundaries on the union of both bounding boxes (+1 voxel)
            box = tuple(
                slice(min(a.start, b.start), max(a.stop, b.stop))
                for a, b in zip(objects1[label1], objects2[label2])
            )
            box = expand_slices(box, mask1.shape, 1)
            offset = np.array([s.start for s in box], dtype=np.float64)
            binary1 = (mask1[box] == label1)
            binary2 = (mask2[box] == label2)
            
            eroded1 = binary_erosion(binary1, ball(1))
            eroded2 = binary_erosion(binary2, ball(1))
            
            boundary1 = binary1 ^ eroded1
            boundary2 = binary2 ^ eroded2
            
            coords1 = np.array(np.where(boundary1)).T.astype(np.float64) + offset
            coords2 = np.array(np.where(boundary2)).T.astype(np.float64) + offset

            if len(coords1) < 5 or len(coords2) < 5:
                continue

            # Optional subsampling to bound memory and time
            if max_boundary_points is not None and len(coords1) > max_boundary_points:
                step = len(coords1) / max_boundary_points
                idx = (np.arange(max_boundary_points) * step).astype(np.intp)
                coords1 = coords1[idx]
            if max_boundary_points is not None and len(coords2) > max_boundary_points:
                step = len(coords2) / max_boundary_points
                idx = (np.arange(max_boundary_points) * step).astype(np.intp)
                coords2 = coords2[idx]

            if spacing_arr is not None:
                coords1_dist = coords1 * spacing_arr
                coords2_dist = coords2 * spacing_arr
            else:
                coords1_dist = coords1
                coords2_dist = coords2

            # Min distance from each point in A to set B (vectorized / GPU)
            min_dists_1_to_2 = _min_distances_to_set(
                coords1_dist, coords2_dist, batch_size=batch_size, use_gpu=use_gpu
            )
            min_dists_2_to_1 = _min_distances_to_set(
                coords2_dist, coords1_dist, batch_size=batch_size, use_gpu=use_gpu
            )

            # Hausdorff = max of min-distances (symmetric)
            hausdorff = float(max(np.max(min_dists_1_to_2), np.max(min_dists_2_to_1)))

            # Surface Dice: fraction of boundary points within tolerance
            within_tol_1 = np.sum(min_dists_1_to_2 <= tolerance_value)
            within_tol_2 = np.sum(min_dists_2_to_1 <= tolerance_value)
            surface_dice = (within_tol_1 + within_tol_2) / (len(coords1) + len(coords2))
            
            label_ids1.append(label1)
            label_ids2.append(label2)
            hausdorff_distances.append(hausdorff)
            surface_dices.append(surface_dice)
            
        except Exception as e:
            warnings.warn(f"Reproducibility computation failed for pair ({label1}, {label2}): {e}")
            continue

    eligible_mask1 = len(centroids1)
    eligible_mask2 = len(centroids2)
    matched_objects = len(matched_pairs)
    match_rate_mask1 = (matched_objects / eligible_mask1 * 100) if eligible_mask1 > 0 else 0.0
    match_rate_mask2 = (matched_objects / eligible_mask2 * 100) if eligible_mask2 > 0 else 0.0
    object_count_delta = eligible_mask2 - eligible_mask1
    object_count_delta_pct = (object_count_delta / eligible_mask1 * 100) if eligible_mask1 > 0 else 0.0

    matched_labels1 = {label1 for label1, _ in matched_pairs}
    matched_labels2 = set(used_labels2)
    unmatched_labels1 = sorted(set(centroids1.keys()) - matched_labels1)
    unmatched_labels2 = sorted(set(centroids2.keys()) - matched_labels2)

    def _volume_stats(volumes: NDArray[np.float64]) -> Tuple[float, float, float]:
        if volumes.size == 0:
            return 0.0, 0.0, 0.0
        return float(np.mean(volumes)), float(np.median(volumes)), float(np.sum(volumes))

    counts1 = counts1_all
    counts2 = counts2_all
    unmatched_mask1_volumes = counts1[unmatched_labels1] if unmatched_labels1 else np.array([], dtype=np.int64)
    unmatched_mask2_volumes = counts2[unmatched_labels2] if unmatched_labels2 else np.array([], dtype=np.int64)
    unmatched_mask1_volumes = unmatched_mask1_volumes.astype(np.float64, copy=False)
    unmatched_mask2_volumes = unmatched_mask2_volumes.astype(np.float64, copy=False)
    um1_mean_vox, um1_median_vox, um1_total_vox = _volume_stats(unmatched_mask1_volumes)
    um2_mean_vox, um2_median_vox, um2_total_vox = _volume_stats(unmatched_mask2_volumes)

    if voxel_volume_um3 is not None:
        um1_mean_um3 = um1_mean_vox * voxel_volume_um3
        um1_median_um3 = um1_median_vox * voxel_volume_um3
        um1_total_um3 = um1_total_vox * voxel_volume_um3
        um2_mean_um3 = um2_mean_vox * voxel_volume_um3
        um2_median_um3 = um2_median_vox * voxel_volume_um3
        um2_total_um3 = um2_total_vox * voxel_volume_um3
    else:
        um1_mean_um3 = None
        um1_median_um3 = None
        um1_total_um3 = None
        um2_mean_um3 = None
        um2_median_um3 = None
        um2_total_um3 = None
    
    # Convert to arrays
    label_ids1 = np.array(label_ids1, dtype=np.int32)
    label_ids2 = np.array(label_ids2, dtype=np.int32)
    hausdorff_distances = np.array(hausdorff_distances, dtype=np.float64)
    surface_dices = np.array(surface_dices, dtype=np.float64)
    
    return ReproducibilityResult(
        label_ids_mask1=label_ids1,
        label_ids_mask2=label_ids2,
        hausdorff_distance=hausdorff_distances,
        surface_dice=surface_dices,
        mean_hausdorff=float(np.mean(hausdorff_distances)) if len(hausdorff_distances) > 0 else 0.0,
        mean_surface_dice=float(np.mean(surface_dices)) if len(surface_dices) > 0 else 0.0,
        distance_unit=distance_unit,
        surface_dice_tolerance=tolerance_value,
        surface_dice_tolerance_unit=surface_dice_tolerance_unit,
        matched_objects=matched_objects,
        eligible_mask1=eligible_mask1,
        eligible_mask2=eligible_mask2,
        match_rate_mask1=match_rate_mask1,
        match_rate_mask2=match_rate_mask2,
        object_count_delta=object_count_delta,
        object_count_delta_pct=object_count_delta_pct,
        unmatched_mask1=len(unmatched_labels1),
        unmatched_mask2=len(unmatched_labels2),
        unmatched_mask1_volumes_voxels=unmatched_mask1_volumes,
        unmatched_mask2_volumes_voxels=unmatched_mask2_volumes,
        unmatched_mask1_volume_mean_vox=um1_mean_vox,
        unmatched_mask1_volume_median_vox=um1_median_vox,
        unmatched_mask1_volume_total_vox=um1_total_vox,
        unmatched_mask2_volume_mean_vox=um2_mean_vox,
        unmatched_mask2_volume_median_vox=um2_median_vox,
        unmatched_mask2_volume_total_vox=um2_total_vox,
        voxel_volume_um3=voxel_volume_um3,
        unmatched_mask1_volume_mean_um3=um1_mean_um3,
        unmatched_mask1_volume_median_um3=um1_median_um3,
        unmatched_mask1_volume_total_um3=um1_total_um3,
        unmatched_mask2_volume_mean_um3=um2_mean_um3,
        unmatched_mask2_volume_median_um3=um2_median_um3,
        unmatched_mask2_volume_total_um3=um2_total_um3,
    )


def compute_quality_tiers(scores: NDArray) -> Dict[str, Tuple[float, float, str, int]]:
    """
    Compute quality tiers using meaningful thresholds for segmentation quality.
    
    Thresholds are calibrated for dilated normalization region:
    - Score <= 0.5: Poor (boundaries not at edges)
    - Score 0.5-1.0: Acceptable (boundaries at average positions)
    - Score 1.0-1.5: Good (boundaries preferentially at edges)
    - Score > 1.5: Excellent (boundaries strongly aligned with edges)
    
    Parameters
    ----------
    scores : NDArray
        Array of alignment scores.
    
    Returns
    -------
    Dict[str, Tuple[float, float, str, int]]
        Dictionary mapping tier name to (min_threshold, max_threshold, color, count).
    """
    score_min = float(np.min(scores))
    score_max = float(np.max(scores))
    
    # Count objects in each tier (thresholds for dilated normalization)
    poor_count = np.sum(scores <= 0.5)
    acceptable_count = np.sum((scores > 0.5) & (scores <= 1.0))
    good_count = np.sum((scores > 1.0) & (scores <= 1.5))
    excellent_count = np.sum(scores > 1.5)
    
    return {
        "Poor (<=0.5)": (score_min, 0.5, "red", int(poor_count)),
        "Acceptable (0.5-1)": (0.5, 1.0, "orange", int(acceptable_count)),
        "Good (1-1.5)": (1.0, 1.5, "yellowgreen", int(good_count)),
        "Excellent (>1.5)": (1.5, score_max, "green", int(excellent_count)),
    }


def plot_alignment_summary(
    result: BoundaryAlignmentResult,
    output_path: Optional[Path] = None,
    figsize: tuple[float, float] = (12, 8),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Generate summary visualization of boundary alignment results.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment().
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y/x limits for consistent scaling.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Gradient-Based Boundary Alignment Analysis', fontsize=14, fontweight='bold')
    
    # 1. Histogram of alignment scores with quartile-based baseline
    ax1 = axes[0, 0]
    ax1.hist(result.alignment_score, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    
    # Use quartile-based baseline from the actual distribution
    score_q25, score_q50, score_q75 = np.percentile(result.alignment_score, [25, 50, 75])
    ax1.axvspan(score_q25, score_q75, alpha=0.15, color='gray', label=f'IQR [{score_q25:.2f}-{score_q75:.2f}]')
    ax1.axvline(score_q50, color='red', linestyle='--', linewidth=2, label=f'Median ({score_q50:.2f})')
    ax1.axvline(result.global_alignment_score, color='green', linestyle='-', linewidth=2, 
                label=f'Global mean: {result.global_alignment_score:.2f}')
    ax1.set_xlabel('Alignment Score')
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution of Alignment Scores')
    ax1.legend(fontsize=8, loc='upper right')
    if plot_limits is not None and plot_limits.alignment_score_xlim is not None:
        ax1.set_xlim(plot_limits.alignment_score_xlim)
    
    # 2. Histogram of percentile ranks with colored bins based on quality
    ax2 = axes[0, 1]
    
    # Create colored histogram - bins below 90% are warning/poor
    # Use data-based range with finer bins for better visualization
    pctl_values = result.percentile_rank
    pctl_min = np.floor(pctl_values.min())
    pctl_max = np.ceil(pctl_values.max())
    # Use 2% bin width for finer resolution
    bins = np.arange(pctl_min, pctl_max + 2, 2)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_width = bins[1] - bins[0]
    counts, _ = np.histogram(pctl_values, bins=bins)
    
    # Color bins based on thresholds: <80% = red, 80-90% = orange, >90% = green
    for i, (center, count) in enumerate(zip(bin_centers, counts)):
        if center < 80:
            color = 'red'  # Poor
        elif center < 90:
            color = 'orange'  # Warning
        else:
            color = 'green'  # Good
        ax2.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.7)
    
    # Set xlim to data range with small padding
    ax2.set_xlim(pctl_min - 2, min(100, pctl_max + 2))
    
    # Compute and report fraction below 90%
    frac_below_90 = np.mean(pctl_values < 90) * 100
    
    # Add threshold line and text
    ax2.axvline(90, color='green', linestyle='--', linewidth=2, label=f'90% threshold')
    ax2.axvline(result.global_percentile_rank, color='blue', linestyle='-', linewidth=2,
                label=f'Global: {result.global_percentile_rank:.1f}%')
    ax2.text(0.05, 0.95, f'{frac_below_90:.1f}% below 90%', transform=ax2.transAxes,
            fontsize=9, verticalalignment='top', fontweight='bold',
            color='red' if frac_below_90 > 30 else 'orange' if frac_below_90 > 10 else 'green')
    
    ax2.set_xlabel('Percentile Rank (%)')
    ax2.set_ylabel('Count')
    ax2.set_title('Distribution of Gradient Percentile Ranks')
    ax2.set_xlim(0, 100)
    if plot_limits is not None and plot_limits.percentile_rank_xlim is not None:
        ax2.set_xlim(plot_limits.percentile_rank_xlim)
    ax2.legend(fontsize=8, loc='lower left')
    
    # 3. SA/V ratio vs Alignment Score scatter with combined quality coloring
    ax3 = axes[1, 0]
    if result.sa_volume_ratio is not None and len(result.sa_volume_ratio) > 0:
        # Get cell state classification
        class_labels = None
        if result.object_volume is not None:
            intensities = result.object_mean_intensity if result.object_mean_intensity is not None else None
            sphericities = result.sphericity if result.sphericity is not None else None
            _, _, class_labels = detect_volume_outliers(
                result.object_volume, intensities=intensities, sphericities=sphericities
            )
        
        n_obj = len(result.sa_volume_ratio)
        interphase_mask = (class_labels == "interphase") if class_labels is not None else np.ones(n_obj, dtype=bool)
        apoptotic_mask = (class_labels == "apoptotic") if class_labels is not None else np.zeros(n_obj, dtype=bool)
        mitotic_mask = (class_labels == "mitotic") if class_labels is not None else np.zeros(n_obj, dtype=bool)
        
        # Quality by SA/V ratio: Excellent ≤8, Poor >8
        combined_colors = []
        for i, (sav, score) in enumerate(zip(result.sa_volume_ratio, result.alignment_score)):
            if not interphase_mask[i]:
                combined_colors.append('gray')
            elif np.isnan(sav) or sav > 8:
                combined_colors.append('red')  # Poor
            else:
                combined_colors.append('green')  # Excellent (SA/V ≤ 8)
        
        interphase_idx = np.where(interphase_mask)[0]
        ax3.scatter(result.sa_volume_ratio[interphase_mask], result.alignment_score[interphase_mask],
                    c=[combined_colors[i] for i in interphase_idx], alpha=0.6, s=25,
                    edgecolors='black', linewidths=0.3)
        
        if np.any(apoptotic_mask):
            ax3.scatter(result.sa_volume_ratio[apoptotic_mask], result.alignment_score[apoptotic_mask],
                       c='magenta', marker='v', s=40, alpha=0.8, edgecolors='black', linewidths=0.5,
                       label=f'Apoptotic ({np.sum(apoptotic_mask)})')
        if np.any(mitotic_mask):
            ax3.scatter(result.sa_volume_ratio[mitotic_mask], result.alignment_score[mitotic_mask],
                       c='purple', marker='^', s=40, alpha=0.8, edgecolors='black', linewidths=0.5,
                       label=f'Mitotic ({np.sum(mitotic_mask)})')
        
        ax3.axhline(0.5, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax3.axhline(1.0, color='orange', linestyle='--', linewidth=1, alpha=0.5)
        ax3.axhline(1.5, color='green', linestyle='--', linewidth=1, alpha=0.5)
        ax3.axvline(8, color='green', linestyle='--', linewidth=1, alpha=0.5)
        
        ax3.set_xlabel('SA/Volume Ratio')
        ax3.set_ylabel('Alignment Score')
        ax3.set_title('SA/Volume Ratio vs Alignment Score\n(Excellent ≤8, Poor >8; interphase only)')
        ax3.set_xlim(0, min(15, np.nanmax(result.sa_volume_ratio) * 1.05) if np.any(~np.isnan(result.sa_volume_ratio)) else 15)
        if plot_limits is not None:
            if plot_limits.sa_volume_ratio_xlim is not None:
                ax3.set_xlim(plot_limits.sa_volume_ratio_xlim)
            if plot_limits.alignment_score_ylim is not None:
                ax3.set_ylim(plot_limits.alignment_score_ylim)
        
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label='Excellent (≤8)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Poor (>8)'),
            Line2D([0], [0], marker='v', color='w', markerfacecolor='magenta', markersize=8, label='Apoptotic'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='purple', markersize=8, label='Mitotic'),
        ]
        ax3.legend(handles=legend_elements, loc='lower right', fontsize=6)
    else:
        # Fallback when SA/V ratio not available
        if result.surface_area_um2 is not None and len(result.surface_area_um2) > 0:
            x_data = result.surface_area_um2
            x_label = 'Surface Area (μm²)'
        else:
            x_data = result.boundary_voxel_count
            x_label = 'Boundary Voxel Count'
        
        scatter = ax3.scatter(x_data, result.alignment_score,
                              c=result.percentile_rank, cmap='viridis', alpha=0.6, s=20)
        ax3.axhline(1.0, color='red', linestyle='--', linewidth=1, alpha=0.7)
        ax3.set_xlabel(x_label)
        ax3.set_ylabel('Alignment Score')
        ax3.set_title('Alignment Score vs Object Size')
        if plot_limits is not None and plot_limits.alignment_score_ylim is not None:
            ax3.set_ylim(plot_limits.alignment_score_ylim)
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('Percentile Rank (%)')
    
    # 4. Summary statistics as text
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Get cell state classification to exclude non-interphase from quality distribution
    n_interphase = len(result.label_ids)
    n_apoptotic = 0
    n_mitotic = 0
    n_fragments = 0
    interphase_scores = result.alignment_score
    
    if result.object_volume is not None:
        intensities = result.object_mean_intensity if result.object_mean_intensity is not None else None
        sphericities = result.sphericity if result.sphericity is not None else None
        _, _, class_labels = detect_volume_outliers(
            result.object_volume, intensities=intensities, sphericities=sphericities
        )
        interphase_mask = class_labels == "interphase"
        n_interphase = int(np.sum(interphase_mask))
        n_apoptotic = int(np.sum(class_labels == "apoptotic"))
        n_mitotic = int(np.sum(class_labels == "mitotic"))
        n_fragments = int(np.sum(class_labels == "interphase_fragment"))
        interphase_scores = result.alignment_score[interphase_mask]
    
    # Compute quality tiers for INTERPHASE ONLY
    quality_tiers = compute_quality_tiers(interphase_scores) if len(interphase_scores) > 0 else {}
    
    # Compute combined quality assessment based on all three metrics
    # 1. Alignment score tier
    global_score = result.global_alignment_score
    if global_score <= 0.5:
        align_tier = 0  # Poor
    elif global_score <= 1.0:
        align_tier = 1  # Acceptable
    elif global_score <= 1.5:
        align_tier = 2  # Good
    else:
        align_tier = 3  # Excellent
    
    # 2. SA/V ratio tier (if available) - fraction of objects with SA/V ≤ 8
    if result.sa_volume_ratio is not None and len(result.sa_volume_ratio) > 0:
        if result.object_volume is not None and class_labels is not None:
            interphase_sav = result.sa_volume_ratio[class_labels == "interphase"]
        else:
            interphase_sav = result.sa_volume_ratio
        interphase_sav = interphase_sav[~np.isnan(interphase_sav)]
        n_sav = len(interphase_sav)
        frac_below_8 = (np.sum(interphase_sav <= 8) / n_sav * 100) if n_sav > 0 else 0
        if frac_below_8 >= 90:
            sav_tier = 3  # Excellent
        elif frac_below_8 >= 70:
            sav_tier = 2  # Good
        elif frac_below_8 >= 50:
            sav_tier = 1  # Acceptable
        else:
            sav_tier = 0  # Poor
    else:
        sav_tier = align_tier
    
    # 3. Percentile rank tier - stricter thresholds
    # If >10% are below 90th percentile, quality is Poor
    pctl_below_90 = np.mean(result.percentile_rank < 90) * 100
    if pctl_below_90 > 10:
        pctl_tier = 0  # Poor - more than 10% below 90th percentile
    elif pctl_below_90 > 5:
        pctl_tier = 1  # Acceptable - 5-10% below 90th
    elif pctl_below_90 > 2:
        pctl_tier = 2  # Good - 2-5% below 90th
    else:
        pctl_tier = 3  # Excellent - almost all above 90%
    
    # Combined quality uses weakest link approach
    combined_tier = min(align_tier, sav_tier, pctl_tier)
    tier_names = ["Poor", "Acceptable", "Good", "Excellent"]
    tier_colors = ["red", "orange", "yellowgreen", "green"]
    
    quality = tier_names[combined_tier]
    quality_color = tier_colors[combined_tier]
    
    # Build detailed assessment text
    tier_details = f"Align:{tier_names[align_tier]}, SAV:{tier_names[sav_tier]}, Pctl:{tier_names[pctl_tier]}"
    
    # Build quality tier legend with counts (interphase only)
    tier_legend = "\n    QUALITY DISTRIBUTION (Interphase)\n    ──────────────────────────────────────\n"
    for tier_name, (tier_min, tier_max, color, count) in quality_tiers.items():
        pct = (count / n_interphase * 100) if n_interphase > 0 else 0
        tier_legend += f"    {tier_name}: {count} objects ({pct:.1f}%)\n"
    
    # Add excluded objects info
    tier_legend += f"\n    Excluded: {n_apoptotic} apoptotic, {n_mitotic} mitotic, {n_fragments} fragments\n"
    
    # Compute interphase-only statistics
    interphase_mean = np.mean(interphase_scores) if len(interphase_scores) > 0 else 0
    interphase_std = np.std(interphase_scores) if len(interphase_scores) > 0 else 0
    if result.sa_volume_ratio is not None and len(result.sa_volume_ratio) > 0:
        interphase_sav = result.sa_volume_ratio[class_labels == "interphase"] if result.object_volume is not None and class_labels is not None else result.sa_volume_ratio
        interphase_sav = interphase_sav[~np.isnan(interphase_sav)]
        mean_sav_str = f"{np.mean(interphase_sav):.2f}" if len(interphase_sav) > 0 else "N/A"
    else:
        mean_sav_str = "N/A"
    
    summary_text = f"""
    SUMMARY STATISTICS
    ══════════════════════════════════════
    
    Alignment Score:    {result.global_alignment_score:.3f}
    Percentile Rank:    {result.global_percentile_rank:.1f}%
    Mean SA/V Ratio:    {mean_sav_str}
    Pctl below 90%:     {pctl_below_90:.1f}%
    
    Interphase Alignment:  {interphase_mean:.3f} ± {interphase_std:.3f}
    Interphase Objects:    {n_interphase}
    {tier_legend}
    ══════════════════════════════════════
    
    COMBINED QUALITY ASSESSMENT
    ──────────────────────────────────────
    {tier_details}
    
    Overall: {quality} (weakest link)
    """
    
    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Add quality badge
    badge = mpatches.FancyBboxPatch((0.65, 0.02), 0.32, 0.10, 
                                     boxstyle="round,pad=0.02",
                                     facecolor=quality_color, alpha=0.3,
                                     transform=ax4.transAxes)
    ax4.add_patch(badge)
    ax4.text(0.81, 0.07, quality, transform=ax4.transAxes, fontsize=11,
             ha='center', va='center', fontweight='bold', color=quality_color)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Summary plot saved to: {output_path}")
    
    return fig


def plot_slice_overlay(
    image: NDArray,
    mask: NDArray[np.int32],
    gradient_mag: NDArray[np.float64],
    result: BoundaryAlignmentResult,
    z_slice: Optional[int] = None,
    output_path: Optional[Path] = None,
    figsize: tuple[float, float] = (16, 12),
) -> plt.Figure:
    """
    Visualize three Z-slices (bottom 10%, middle, top 10%) with boundary overlay.
    
    Shows depth variation in boundary alignment quality across the sample.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image.
    mask : NDArray[np.int32]
        3D label mask.
    gradient_mag : NDArray[np.float64]
        3D gradient magnitude (from compute_3d_gradient_magnitude).
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment().
    z_slice : int, optional
        Ignored. Kept for backward compatibility.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from skimage.segmentation import find_boundaries
    
    # Compute three z-slices: bottom 10%, middle, top 20%
    # Top 20% shows cells with most laser scattering (worst segmentation quality)
    z_depth = mask.shape[0]
    z_bottom = int(z_depth * 0.1)   # 10th percentile
    z_middle = z_depth // 2          # 50th percentile
    z_top = int(z_depth * 0.8)       # 80th percentile (top 20%)
    
    # Ensure valid indices
    z_bottom = max(0, min(z_bottom, z_depth - 1))
    z_middle = max(0, min(z_middle, z_depth - 1))
    z_top = max(0, min(z_top, z_depth - 1))
    
    z_slices = [
        (z_bottom, f'Bottom 10% (Z={z_bottom})'),
        (z_middle, f'Middle (Z={z_middle})'),
        (z_top, f'Top 20% (Z={z_top})')
    ]
    
    # Create figure with 3 rows (z-levels) x 4 columns (panels)
    fig, axes = plt.subplots(3, 4, figsize=figsize)
    fig.suptitle('Boundary Alignment Visualization - Depth Comparison', fontsize=14, fontweight='bold')
    
    # Prepare colormap for score visualization using percentile-based range
    scores = result.alignment_score
    
    # Use percentiles for robust min/max to avoid outlier effects
    score_p10 = np.percentile(scores, 10)
    score_p95 = np.percentile(scores, 95)
    
    # Thresholds for quality tiers
    poor_thresh = 0.7   # Below 0.7 = red/orange (poor)
    good_thresh = 1.0   # Above 1.0 = green (good)
    
    # Set vmin/vmax based on percentiles
    vmin = min(score_p10, 0.3)  # Ensure we show red for poor scores
    vmax = max(score_p95, 1.5)  # Ensure we show green for good scores
    
    # Create custom colormap: red < 0.7 < yellow < 1.0 < green
    # Calculate positions in [0, 1] range for colormap
    poor_pos = max(0.0, min(1.0, (poor_thresh - vmin) / (vmax - vmin)))
    good_pos = max(poor_pos + 0.01, min(1.0, (good_thresh - vmin) / (vmax - vmin)))
    
    colors = [
        (0.0, 'darkred'),
        (poor_pos * 0.5, 'red'),
        (poor_pos, 'orange'),
        ((poor_pos + good_pos) / 2, 'yellow'),
        (good_pos, 'yellowgreen'),
        (1.0, 'darkgreen')
    ]
    cmap_score = LinearSegmentedColormap.from_list('alignment_cmap', 
        [(pos, color) for pos, color in colors])
    norm_score = Normalize(vmin=vmin, vmax=vmax)
    
    for row, (z_idx, z_label) in enumerate(z_slices):
        # Extract slice data
        img_slice = image[z_idx]
        mask_slice = mask[z_idx]
        grad_slice = gradient_mag[z_idx]
        
        # Create boundary mask
        boundaries = find_boundaries(mask_slice, mode='inner')
        
        # 1. Raw image
        ax1 = axes[row, 0]
        im1 = ax1.imshow(img_slice, cmap='gray')
        if row == 0:
            ax1.set_title('Raw Image', fontsize=10)
        ax1.set_ylabel(z_label, fontsize=9, fontweight='bold')
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        # 2. Gradient magnitude
        ax2 = axes[row, 1]
        ax2.imshow(grad_slice, cmap='magma')
        if row == 0:
            ax2.set_title('Gradient Magnitude', fontsize=10)
        ax2.axis('off')
        
        # 3. Gradient with boundary overlay
        ax3 = axes[row, 2]
        ax3.imshow(grad_slice, cmap='magma')
        boundary_overlay = np.zeros((*grad_slice.shape, 4))
        boundary_overlay[boundaries] = [0, 1, 1, 1]  # Cyan
        ax3.imshow(boundary_overlay)
        if row == 0:
            ax3.set_title('Boundaries on Gradient', fontsize=10)
        ax3.axis('off')
        
        # 4. Segmentation colored by alignment score
        ax4 = axes[row, 3]
        score_image = label_value_map(mask_slice, result.label_ids, result.alignment_score, dtype=np.float64)
        score_image_masked = np.ma.masked_where(mask_slice == 0, score_image)
        
        im4 = ax4.imshow(score_image_masked, cmap=cmap_score, norm=norm_score)
        if row == 0:
            ax4.set_title('Objects by Score', fontsize=10)
        ax4.axis('off')
        
    # Add colorbar in dedicated space on the right - avoid overlapping panels
    # Create colorbar axes explicitly positioned to the right of the figure
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
    cbar = fig.colorbar(im4, cax=cbar_ax)
    cbar.set_label('Alignment Score', fontsize=10)
    # Add threshold markers
    cbar.ax.axhline(y=0.7, color='white', linestyle='--', linewidth=1)
    cbar.ax.axhline(y=1.0, color='white', linestyle='-', linewidth=1.5)
    
    # Use rect to leave space for the colorbar on the right
    plt.tight_layout(rect=[0, 0, 0.90, 1])
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Slice overlay saved to: {output_path}")
    
    return fig


def plot_worst_best_objects(
    image: NDArray,
    mask: NDArray[np.int32],
    gradient_mag: NDArray[np.float64],
    result: BoundaryAlignmentResult,
    n_examples: int = 5,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Visualize the best and worst aligned objects for quality control.
    
    Shows cropped views of objects with highest and lowest alignment scores
    to help identify systematic segmentation issues.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image.
    mask : NDArray[np.int32]
        3D label mask.
    gradient_mag : NDArray[np.float64]
        3D gradient magnitude.
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment().
    n_examples : int
        Number of best/worst examples to show.
    output_path : Path, optional
        If provided, save figure to this path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from skimage.segmentation import find_boundaries
    
    # Filter out fragment objects before selecting examples
    # Get class labels if available
    valid_mask = np.ones(len(result.label_ids), dtype=bool)
    if result.object_volume is not None:
        intensities = result.object_mean_intensity if result.object_mean_intensity is not None else None
        sphericities = result.sphericity if result.sphericity is not None else None
        _, _, class_labels = detect_volume_outliers(
            result.object_volume, intensities=intensities, sphericities=sphericities
        )
        # Exclude fragments
        valid_mask = class_labels != "interphase_fragment"
    
    # Get valid indices and their scores
    valid_indices = np.where(valid_mask)[0]
    valid_scores = result.alignment_score[valid_mask]
    
    # Sort valid objects by alignment score
    sort_order = np.argsort(valid_scores)
    worst_idx = valid_indices[sort_order[:n_examples]]
    best_idx = valid_indices[sort_order[-n_examples:][::-1]]
    
    fig, axes = plt.subplots(2, n_examples, figsize=(3 * n_examples, 6))
    fig.suptitle('Best vs Worst Aligned Objects', fontsize=12, fontweight='bold')
    
    def get_object_crop(label_id, padding=5):
        """Extract cropped region around object."""
        coords = bbox_extent_coords(mask, label_id)
        
        # Get actual object bounds (before padding)
        obj_z_min, obj_z_max = coords[0].min(), coords[0].max()
        obj_y_min, obj_y_max = coords[1].min(), coords[1].max()
        obj_x_min, obj_x_max = coords[2].min(), coords[2].max()
        
        # Calculate z_mid from ACTUAL object bounds (not padded)
        z_mid = (obj_z_min + obj_z_max) // 2
        
        # Add padding for crop region
        y_min = max(0, obj_y_min - padding)
        y_max = min(mask.shape[1], obj_y_max + padding + 1)
        x_min = max(0, obj_x_min - padding)
        x_max = min(mask.shape[2], obj_x_max + padding + 1)
        
        return (
            image[z_mid, y_min:y_max, x_min:x_max],
            mask[z_mid, y_min:y_max, x_min:x_max] == label_id,
            gradient_mag[z_mid, y_min:y_max, x_min:x_max],
        )
    
    for col, idx in enumerate(worst_idx):
        label_id = result.label_ids[idx]
        score = result.alignment_score[idx]
        
        try:
            img_crop, mask_crop, grad_crop = get_object_crop(label_id)
            boundary = find_boundaries(mask_crop.astype(int), mode='inner')
            
            ax = axes[0, col]
            ax.imshow(grad_crop, cmap='magma')
            boundary_overlay = np.zeros((*grad_crop.shape, 4))
            boundary_overlay[boundary] = [0, 1, 1, 1]
            ax.imshow(boundary_overlay)
            ax.set_title(f'Score: {score:.2f}\nID: {label_id}', fontsize=9)
            ax.axis('off')
            
            if col == 0:
                ax.set_ylabel('WORST', fontsize=11, fontweight='bold', color='red')
        except Exception:
            axes[0, col].axis('off')
    
    for col, idx in enumerate(best_idx):
        label_id = result.label_ids[idx]
        score = result.alignment_score[idx]
        
        try:
            img_crop, mask_crop, grad_crop = get_object_crop(label_id)
            boundary = find_boundaries(mask_crop.astype(int), mode='inner')
            
            ax = axes[1, col]
            ax.imshow(grad_crop, cmap='magma')
            boundary_overlay = np.zeros((*grad_crop.shape, 4))
            boundary_overlay[boundary] = [0, 1, 1, 1]
            ax.imshow(boundary_overlay)
            ax.set_title(f'Score: {score:.2f}\nID: {label_id}', fontsize=9)
            ax.axis('off')
            
            if col == 0:
                ax.set_ylabel('BEST', fontsize=11, fontweight='bold', color='green')
        except Exception:
            axes[1, col].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Best/worst comparison saved to: {output_path}")
    
    return fig


def plot_quartile_examples(
    image: NDArray,
    mask: NDArray[np.int32],
    gradient_mag: NDArray[np.float64],
    result: BoundaryAlignmentResult,
    n_per_quartile: int = 3,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Visualize representative objects from each quartile of alignment scores.
    
    Shows the distribution of segmentation quality across the score range,
    which is more informative than just best/worst when all scores are high.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image.
    mask : NDArray[np.int32]
        3D label mask.
    gradient_mag : NDArray[np.float64]
        3D gradient magnitude.
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment().
    n_per_quartile : int
        Number of examples to show per quartile (default: 3).
    output_path : Path, optional
        If provided, save figure to this path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from skimage.segmentation import find_boundaries
    
    # Filter out fragment objects before selecting examples
    valid_mask = np.ones(len(result.label_ids), dtype=bool)
    if result.object_volume is not None:
        intensities = result.object_mean_intensity if result.object_mean_intensity is not None else None
        sphericities = result.sphericity if result.sphericity is not None else None
        _, _, class_labels = detect_volume_outliers(
            result.object_volume, intensities=intensities, sphericities=sphericities
        )
        # Exclude fragments from examples
        valid_mask = class_labels != "interphase_fragment"
    
    # Get valid indices and filter data
    valid_indices = np.where(valid_mask)[0]
    all_scores = result.alignment_score
    valid_scores = all_scores[valid_mask]
    valid_label_ids = np.array(result.label_ids)[valid_mask]
    
    # Compute quartile boundaries using valid (non-fragment) scores
    q25, q50, q75 = np.percentile(valid_scores, [25, 50, 75])
    
    # Define quartile ranges and labels (using valid_scores for mask computation)
    quartiles = [
        ("Q1 (Bottom 25%)", valid_scores <= q25, "red"),
        ("Q2 (25-50%)", (valid_scores > q25) & (valid_scores <= q50), "orange"),
        ("Q3 (50-75%)", (valid_scores > q50) & (valid_scores <= q75), "yellowgreen"),
        ("Q4 (Top 25%)", valid_scores > q75, "green"),
    ]
    
    # Create figure: 4 rows (quartiles) x n_per_quartile columns
    fig, axes = plt.subplots(4, n_per_quartile, figsize=(3.5 * n_per_quartile, 12))
    fig.suptitle('Alignment Score Distribution by Quartile', fontsize=14, fontweight='bold')
    
    def get_object_crop(label_id, padding=5):
        """Extract cropped region around object."""
        coords = bbox_extent_coords(mask, label_id)
        if len(coords[0]) == 0:
            return None, None, None
        
        # Get actual object bounds (before padding)
        obj_z_min, obj_z_max = coords[0].min(), coords[0].max()
        obj_y_min, obj_y_max = coords[1].min(), coords[1].max()
        obj_x_min, obj_x_max = coords[2].min(), coords[2].max()
        
        # Calculate z_mid from ACTUAL object bounds (not padded)
        z_mid = (obj_z_min + obj_z_max) // 2
        
        # Add padding for crop region
        y_min = max(0, obj_y_min - padding)
        y_max = min(mask.shape[1], obj_y_max + padding + 1)
        x_min = max(0, obj_x_min - padding)
        x_max = min(mask.shape[2], obj_x_max + padding + 1)
        
        return (
            image[z_mid, y_min:y_max, x_min:x_max],
            mask[z_mid, y_min:y_max, x_min:x_max] == label_id,
            gradient_mag[z_mid, y_min:y_max, x_min:x_max],
        )
    
    for row, (label, mask_q, color) in enumerate(quartiles):
        # Get indices of objects in this quartile (indices into valid arrays)
        q_indices = np.where(mask_q)[0]
        
        # Get score range for this quartile
        if len(q_indices) > 0:
            q_scores = valid_scores[q_indices]
            score_range = f"[{q_scores.min():.2f} - {q_scores.max():.2f}]"
        else:
            score_range = "[N/A]"
        
        # Sample objects from this quartile (evenly distributed)
        if len(q_indices) >= n_per_quartile:
            # Take evenly spaced samples across the quartile
            sample_indices = q_indices[np.linspace(0, len(q_indices)-1, n_per_quartile, dtype=int)]
        else:
            sample_indices = q_indices
        
        for col in range(n_per_quartile):
            ax = axes[row, col]
            
            if col < len(sample_indices):
                idx = sample_indices[col]
                label_id = valid_label_ids[idx]
                score = valid_scores[idx]
                
                try:
                    img_crop, mask_crop, grad_crop = get_object_crop(label_id)
                    if img_crop is not None:
                        boundary = find_boundaries(mask_crop.astype(int), mode='inner')
                        
                        ax.imshow(grad_crop, cmap='magma')
                        boundary_overlay = np.zeros((*grad_crop.shape, 4))
                        boundary_overlay[boundary] = [0, 1, 1, 1]
                        ax.imshow(boundary_overlay)
                        ax.set_title(f'Score: {score:.2f}\nID: {label_id}', fontsize=9)
                    else:
                        ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
                except Exception:
                    ax.text(0.5, 0.5, 'Error', ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
            
            ax.axis('off')
            
            # Add row label on first column
            if col == 0:
                ax.set_ylabel(f'{label}\n{score_range}', fontsize=10, fontweight='bold', 
                             color=color, rotation=0, ha='right', va='center', labelpad=60)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Quartile examples saved to: {output_path}")
    
    return fig


def save_individual_panels(
    image: NDArray,
    mask: NDArray[np.int32],
    gradient_mag: NDArray[np.float64],
    result: BoundaryAlignmentResult,
    output_dir: Path,
    padding: int = 10,
    voxel_spacing: Tuple[float, float, float] = (1.0, 0.1625, 0.1625),
    n_jobs: int = -1,
) -> None:
    """
    Save individual panels for all objects, ranked from worst to best alignment score.
    
    Each saved image has 4 panels: Raw, Raw+boundary overlay, Gradient+boundary overlay,
    Gradient magnitude. Named with rank and score for easy sorting and review.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image.
    mask : NDArray[np.int32]
        3D label mask.
    gradient_mag : NDArray[np.float64]
        3D gradient magnitude.
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment().
    output_dir : Path
        Directory to save individual panel images.
    padding : int
        Padding around object crops in voxels.
    voxel_spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order in micrometers. Default (1.0, 0.1625, 0.1625).
        Used to convert volume from voxels to um³.
    """
    # Compute voxel volume in um³
    voxel_volume_um3 = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
    from skimage.segmentation import find_boundaries
    import platform
    
    output_dir = Path(output_dir)
    
    # Handle Windows long path limitation (260 char limit)
    # Convert to extended-length path if needed
    if platform.system() == 'Windows':
        output_dir_str = str(output_dir.resolve())
        if len(output_dir_str) > 200 and not output_dir_str.startswith('\\\\?\\'):
            output_dir = Path('\\\\?\\' + output_dir_str)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Sort by alignment score (worst to best)
    sort_idx = np.argsort(result.alignment_score)
    n_objects = len(sort_idx)
    
    # Pre-compute cell state classification if data available
    has_classification = (result.object_volume is not None)
    if has_classification:
        intensities = result.object_mean_intensity if result.object_mean_intensity is not None else None
        sphericities = result.sphericity if result.sphericity is not None else None
        _, outlier_probs, class_labels = detect_volume_outliers(
            result.object_volume, intensities=intensities, sphericities=sphericities
        )
    else:
        class_labels = None
        outlier_probs = None
    
    print(f"Saving {n_objects} individual object panels to {output_dir}")
    
    def get_object_crop(label_id):
        """Extract cropped region around object."""
        coords = bbox_extent_coords(mask, label_id)
        if len(coords[0]) == 0:
            return None, None, None, None
        
        # Get actual object bounds (before padding)
        obj_z_min, obj_z_max = coords[0].min(), coords[0].max()
        obj_y_min, obj_y_max = coords[1].min(), coords[1].max()
        obj_x_min, obj_x_max = coords[2].min(), coords[2].max()
        
        # Calculate z_mid from ACTUAL object bounds (not padded)
        z_mid = (obj_z_min + obj_z_max) // 2
        
        # Add padding for crop region
        z_min = max(0, obj_z_min - padding)
        z_max = min(mask.shape[0], obj_z_max + padding + 1)
        y_min = max(0, obj_y_min - padding)
        y_max = min(mask.shape[1], obj_y_max + padding + 1)
        x_min = max(0, obj_x_min - padding)
        x_max = min(mask.shape[2], obj_x_max + padding + 1)
        
        return (
            image[z_mid, y_min:y_max, x_min:x_max],
            mask[z_mid, y_min:y_max, x_min:x_max] == label_id,
            gradient_mag[z_mid, y_min:y_max, x_min:x_max],
            z_mid,
        )
    
    # Build one small task per object (2-D crops + title text), then render the
    # figures in worker processes; matplotlib text layout dominated this step.
    tasks = []
    for rank, idx in enumerate(sort_idx):
        label_id = result.label_ids[idx]
        score = result.alignment_score[idx]
        img_crop, mask_crop, grad_crop, z_mid = get_object_crop(label_id)
        if img_crop is None:
            continue

        # Determine quality color (thresholds for dilated normalization)
        if score <= 0.5:
            quality_color = 'red'
            quality = 'Poor'
        elif score <= 1.0:
            quality_color = 'orange'
            quality = 'Acceptable'
        elif score <= 1.5:
            quality_color = 'yellowgreen'
            quality = 'Good'
        else:
            quality_color = 'green'
            quality = 'Excellent'

        # Build title with classification info if available
        title_line1 = f'Rank {rank+1}/{n_objects} | ID: {label_id} | Z: {z_mid} | Score: {score:.2f} ({quality})'
        title_line2 = None

        if has_classification:
            # Get classification info for this object
            obj_volume_vox = result.object_volume[idx]
            obj_volume_um3 = obj_volume_vox * voxel_volume_um3
            obj_intensity = result.object_mean_intensity[idx] if result.object_mean_intensity is not None else None
            obj_class = class_labels[idx]
            obj_prob = outlier_probs[idx]

            # Convert probability to confidence display
            # Interphase: prob=0 means 100% confidence it's interphase
            # Apoptotic/Mitotic: prob=X means X*100% confidence it's that class
            if obj_class == "interphase":
                conf_str = "conf=100%"
            else:
                conf_pct = obj_prob * 100
                conf_str = f"conf={conf_pct:.0f}%"

            # Build title line 2 with volume and classification
            if obj_intensity is not None:
                title_line2 = f'Vol: {obj_volume_um3:.0f} um³ | Int: {obj_intensity:.0f} | Class: {obj_class.upper()} ({conf_str})'
            else:
                title_line2 = f'Vol: {obj_volume_um3:.0f} um³ | Class: {obj_class.upper()} ({conf_str})'

            # Add shape metrics if available (sphericity and solidity)
            if result.sphericity is not None and not np.isnan(result.sphericity[idx]):
                sphericity = result.sphericity[idx]
                title_line2 += f' | Sph: {sphericity:.2f}'
            if result.solidity is not None and not np.isnan(result.solidity[idx]):
                solidity = result.solidity[idx]
                title_line2 += f' | Sol: {solidity:.2f}'

            filename = f"r{rank+1:04d}_s{score:.2f}_{obj_class}_id{label_id}.png"
        else:
            filename = f"r{rank+1:04d}_s{score:.2f}_id{label_id}.png"
        save_path = output_dir / filename

        # Ensure path uses extended format on Windows for long paths
        if platform.system() == 'Windows':
            save_path_str = str(save_path.resolve())
            if len(save_path_str) > 250 and not save_path_str.startswith('\\\\?\\'):
                save_path = Path('\\\\?\\' + save_path_str)

        tasks.append((img_crop, mask_crop, grad_crop, title_line1, title_line2,
                      quality_color, str(save_path), int(label_id)))

    if n_jobs == 1 or len(tasks) < 8:
        outcomes = [_render_object_panel(*t) for t in tasks]
    else:
        outcomes = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_render_object_panel)(*t) for t in tasks)
    for msg in outcomes:
        if msg:
            print(msg)

    print(f"  Completed: saved {n_objects} panels to {output_dir}")


def _render_object_panel(img_crop, mask_crop, grad_crop, title_line1, title_line2,
                         quality_color, save_path, label_id) -> Optional[str]:
    """Draw and save one 4-panel object figure (runs in a worker process)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    try:
        boundary = find_boundaries(mask_crop.astype(int), mode='inner')

        # Create figure for this object: 4 panels (Raw, Raw+boundary, Grad+boundary, Gradient)
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))

        # 1. Raw image crop
        ax1 = axes[0]
        ax1.imshow(img_crop, cmap='gray')
        ax1.set_title('Raw Image')
        ax1.axis('off')

        # 2. Raw with mask boundary overlay
        ax2 = axes[1]
        ax2.imshow(img_crop, cmap='gray')
        raw_boundary_overlay = np.zeros((*img_crop.shape, 4))
        raw_boundary_overlay[boundary] = [0, 1, 1, 1]
        ax2.imshow(raw_boundary_overlay)
        ax2.set_title('Boundary on Raw')
        ax2.axis('off')

        # 3. Gradient with boundary overlay
        ax3 = axes[2]
        ax3.imshow(grad_crop, cmap='magma')
        boundary_overlay = np.zeros((*grad_crop.shape, 4))
        boundary_overlay[boundary] = [0, 1, 1, 1]
        ax3.imshow(boundary_overlay)
        ax3.set_title('Boundary on Gradient')
        ax3.axis('off')

        # 4. Gradient magnitude
        ax4 = axes[3]
        ax4.imshow(grad_crop, cmap='magma')
        ax4.set_title('Gradient Magnitude')
        ax4.axis('off')

        if title_line2 is not None:
            fig.suptitle(f'{title_line1}\n{title_line2}',
                        fontsize=10, fontweight='bold', color=quality_color)
        else:
            fig.suptitle(title_line1, fontsize=11, fontweight='bold', color=quality_color)

        plt.tight_layout()
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        return None
    except Exception as e:
        return f"  Warning: Failed to save panel for label {label_id}: {e}"


def save_score_map(
    mask: NDArray[np.int32],
    result: BoundaryAlignmentResult,
    output_path: Path,
) -> None:
    """
    Save 3D TIFF with label IDs replaced by alignment scores.
    
    Creates a score map where each labeled object is filled with its
    alignment score value instead of the label ID. Useful for visualization
    in external tools like ImageJ/FIJI.
    
    Parameters
    ----------
    mask : NDArray[np.int32]
        3D label mask (Z, Y, X).
    result : BoundaryAlignmentResult
        Results containing label_ids and alignment_score arrays.
    output_path : Path
        Output path for the score map TIFF.
    """
    import tifffile
    
    # Score map (float32): each label painted with its alignment score
    score_map = label_value_map(mask, result.label_ids, result.alignment_score)
    
    # Save as 32-bit float TIFF with compression
    output_path = Path(output_path)
    tifffile.imwrite(str(output_path), score_map, compression='zlib')
    print(f"Score map saved to: {output_path}")


def save_metric_map(
    mask: NDArray[np.int32],
    label_ids: NDArray[np.int32],
    values: NDArray[np.float64],
    output_path: Path,
    metric_name: str = "metric",
) -> None:
    """
    Save 3D TIFF with label IDs replaced by metric values.
    
    Generic helper function for saving any per-object metric as a 3D map
    where each labeled object is filled with its metric value.
    
    Parameters
    ----------
    mask : NDArray[np.int32]
        3D label mask (Z, Y, X).
    label_ids : NDArray[np.int32]
        Array of label IDs corresponding to values.
    values : NDArray[np.float64]
        Array of metric values for each label.
    output_path : Path
        Output path for the metric map TIFF.
    metric_name : str
        Name of the metric for logging purposes.
    """
    import tifffile
    
    # Metric map (float32): each label painted with its value (NaN -> 0)
    metric_map = label_value_map(mask, label_ids, values)
    
    # Save as 32-bit float TIFF with compression
    output_path = Path(output_path)
    tifffile.imwrite(str(output_path), metric_map, compression='zlib')
    print(f"{metric_name} map saved to: {output_path}")


def plot_alignment_vs_z(
    result: BoundaryAlignmentResult,
    z_um_per_slice: float = 1.0,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 8),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Plot alignment score as a function of Z-depth (object centroid position).

    This visualization shows how alignment quality varies with depth in the sample,
    which can reveal:
    - SNR degradation with depth (laser attenuation)
    - Effectiveness of preprocessing (attenuation correction, denoising)
    - Depth-dependent segmentation quality

    Volume outliers (mitotic/apoptotic nuclei with condensed chromatin) are
    detected using combined intensity+volume classification, colored with
    distinct markers, and excluded from regression to avoid biasing the slope.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment() with object_z_centroid computed.
    z_um_per_slice : float
        Physical distance (in um) between z-slices. Default 1.0 (slice = um).
        This is used to convert z-slice index to physical depth.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y/x limits for consistent scaling.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from scipy import stats
    from matplotlib.ticker import MultipleLocator
    
    if result.object_z_centroid is None:
        raise ValueError("Z-centroid data not available in result")
    
    z_values = np.array(result.object_z_centroid)  # Z in slice units
    scores = np.array(result.alignment_score)
    
    # Get object volumes for outlier detection
    if result.object_volume is not None:
        volumes = np.array(result.object_volume)
    else:
        volumes = None
    
    # Get intensities for combined classification if available
    if result.object_mean_intensity is not None:
        intensities = np.array(result.object_mean_intensity)
    else:
        intensities = None
    
    # Convert Z-slice index to physical depth (um)
    z_physical = z_values * z_um_per_slice
    
    # Get sphericity for improved classification if available
    sphericities = None
    if result.sphericity is not None:
        sphericities = np.array(result.sphericity)
    
    # Classify cell states using combined intensity + volume + sphericity when available
    if volumes is not None:
        is_outlier, outlier_prob, class_labels = detect_volume_outliers(
            volumes, intensities=intensities, sphericities=sphericities
        )
        n_interphase = int(np.sum(class_labels == "interphase"))
        n_apoptotic = int(np.sum(class_labels == "apoptotic"))
        n_mitotic = int(np.sum(class_labels == "mitotic"))
        n_fragments = int(np.sum(class_labels == "interphase_fragment"))
    else:
        is_outlier = np.zeros(len(scores), dtype=bool)
        outlier_prob = np.zeros(len(scores), dtype=np.float64)
        class_labels = np.array(["interphase"] * len(scores), dtype=object)
        n_interphase = len(scores)
        n_apoptotic = 0
        n_mitotic = 0
        n_fragments = 0
    
    # Separate data by class
    interphase_mask = class_labels == "interphase"
    apoptotic_mask = class_labels == "apoptotic"
    mitotic_mask = class_labels == "mitotic"
    fragment_mask = class_labels == "interphase_fragment"
    
    z_interphase = z_physical[interphase_mask]
    scores_interphase = scores[interphase_mask]
    z_apoptotic = z_physical[apoptotic_mask]
    scores_apoptotic = scores[apoptotic_mask]
    z_mitotic = z_physical[mitotic_mask]
    scores_mitotic = scores[mitotic_mask]
    z_fragments = z_physical[fragment_mask]
    scores_fragments = scores[fragment_mask]
    
    # Use 3x2 layout to include separate CNR plot
    fig, axes = plt.subplots(3, 2, figsize=(figsize[0], figsize[1] * 1.5))
    fig.suptitle('Alignment Score vs Z-Depth Analysis', fontsize=14, fontweight='bold')
    
    # 1. Scatter plot with regression line
    ax1 = axes[0, 0]
    
    # Color interphase points by quality tier
    colors_interphase = []
    for score in scores_interphase:
        if score <= 0.5:
            colors_interphase.append('red')
        elif score <= 1.0:
            colors_interphase.append('orange')
        elif score <= 1.5:
            colors_interphase.append('yellowgreen')
        else:
            colors_interphase.append('green')
    
    # Plot interphase points with quality-tier colors
    ax1.scatter(z_interphase, scores_interphase, c=colors_interphase, 
                alpha=0.6, s=30, edgecolors='black', linewidths=0.5,
                label=f'Interphase (n={n_interphase})')
    
    # Plot apoptotic as magenta down-triangles
    if n_apoptotic > 0:
        ax1.scatter(z_apoptotic, scores_apoptotic, c='magenta', 
                    marker='v', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Apoptotic (n={n_apoptotic})')
    
    # Plot mitotic as purple up-triangles
    if n_mitotic > 0:
        ax1.scatter(z_mitotic, scores_mitotic, c='purple', 
                    marker='^', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Mitotic (n={n_mitotic})')
    
    # Note: Fragments are excluded from scatter plot to avoid y-axis compression
    # They are still counted in the summary statistics
    
    # Regression line (interphase only)
    if len(z_interphase) >= 3:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            z_interphase, scores_interphase
        )
        z_line = np.linspace(z_interphase.min(), z_interphase.max(), 100)
        score_line = slope * z_line + intercept
        ax1.plot(z_line, score_line, 'b-', linewidth=2, 
                label=f'Regression (interphase): slope={slope:.4f}/um, R²={r_value**2:.3f}')
    else:
        slope, intercept, r_value, p_value, std_err = 0, 0, 0, 1, 0
    
    ax1.legend(loc='upper right', fontsize=7)
    
    # Threshold lines
    ax1.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax1.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax1.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Z-Depth (um)')
    ax1.set_ylabel('Alignment Score')
    ax1.set_title('Alignment Score vs Z-Depth')
    if plot_limits is not None:
        if plot_limits.z_depth_xlim is not None:
            ax1.set_xlim(plot_limits.z_depth_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax1.set_ylim(plot_limits.alignment_score_ylim)
    
    # Get CNR data for separate plot
    cnr_values = None
    cnr_interphase = None
    if result.local_cnr is not None:
        cnr_values = np.array(result.local_cnr)
        cnr_interphase = cnr_values[interphase_mask]
    
    # 2. Binned mean with error bars (interphase only)
    ax2 = axes[0, 1]
    
    # Create Z-bins using interphase data
    n_bins = min(10, len(z_interphase) // 5)
    n_bins = max(3, n_bins)
    z_bins = np.linspace(z_interphase.min(), z_interphase.max(), n_bins + 1)
    bin_centers = (z_bins[:-1] + z_bins[1:]) / 2
    bin_means = []
    bin_stds = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (z_interphase >= z_bins[i]) & (z_interphase < z_bins[i+1])
        if i == n_bins - 1:  # Include right edge in last bin
            mask = (z_interphase >= z_bins[i]) & (z_interphase <= z_bins[i+1])
        
        bin_scores = scores_interphase[mask]
        if len(bin_scores) > 0:
            bin_means.append(np.mean(bin_scores))
            bin_stds.append(np.std(bin_scores))
            bin_counts.append(len(bin_scores))
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)
            bin_counts.append(0)
    
    bin_means = np.array(bin_means)
    bin_stds = np.array(bin_stds)
    
    ax2.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-', capsize=4, 
                 color='steelblue', markersize=8, linewidth=2)
    ax2.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax2.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    
    # Find z-depth where mean score drops below 1.0 and draw vertical line
    z_threshold_below_1 = None
    for i, (center, mean_score) in enumerate(zip(bin_centers, bin_means)):
        if not np.isnan(mean_score) and mean_score < 1.0:
            z_threshold_below_1 = center
            ax2.axvline(z_threshold_below_1, color='red', linestyle='--', linewidth=2, 
                       label=f'Score drops < 1.0 at Z={z_threshold_below_1:.1f} um')
            ax2.legend(fontsize=7, loc='lower left')
            break
    
    ax2.set_xlabel('Z-Depth (um)')
    ax2.set_ylabel('Mean Alignment Score ± Std')
    ax2.set_title('Binned Mean Score vs Z-Depth (Interphase Only)')
    if plot_limits is not None:
        if plot_limits.z_depth_xlim is not None:
            ax2.set_xlim(plot_limits.z_depth_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax2.set_ylim(plot_limits.alignment_score_ylim)
    
    # 3. Object count per Z-bin (histogram) - show all classes
    ax3 = axes[1, 0]
    
    # Compute bin edges from full data range
    all_z = z_physical
    z_bin_edges = np.linspace(all_z.min(), all_z.max(), n_bins + 1)
    bin_width = (z_bin_edges[1] - z_bin_edges[0]) * 0.8
    
    # Count per class per bin
    interphase_counts = np.histogram(z_interphase, bins=z_bin_edges)[0]
    apoptotic_counts = np.histogram(z_apoptotic, bins=z_bin_edges)[0] if n_apoptotic > 0 else np.zeros(n_bins)
    mitotic_counts = np.histogram(z_mitotic, bins=z_bin_edges)[0] if n_mitotic > 0 else np.zeros(n_bins)
    
    bin_centers_hist = (z_bin_edges[:-1] + z_bin_edges[1:]) / 2
    
    ax3.bar(bin_centers_hist, interphase_counts, width=bin_width, 
            color='coral', edgecolor='black', alpha=0.7, label=f'Interphase ({n_interphase})')
    if n_apoptotic > 0:
        ax3.bar(bin_centers_hist, apoptotic_counts, width=bin_width, bottom=interphase_counts,
                color='magenta', edgecolor='black', alpha=0.7, label=f'Apoptotic ({n_apoptotic})')
    if n_mitotic > 0:
        bottom = interphase_counts + apoptotic_counts
        ax3.bar(bin_centers_hist, mitotic_counts, width=bin_width, bottom=bottom,
                color='purple', edgecolor='black', alpha=0.7, label=f'Mitotic ({n_mitotic})')
    
    ax3.set_xlabel('Z-Depth (um)')
    ax3.set_ylabel('Number of Objects')
    ax3.set_title('Object Distribution by Z-Depth')
    ax3.legend(fontsize=7, loc='upper right')
    if plot_limits is not None:
        if plot_limits.z_depth_xlim is not None:
            ax3.set_xlim(plot_limits.z_depth_xlim)
        if plot_limits.object_count_ylim is not None:
            ax3.set_ylim(plot_limits.object_count_ylim)
    
    # 4. Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Compute attenuation statistics in physical units (interphase only)
    slope_per_um = slope if len(z_interphase) >= 3 else 0
    r2 = r_value**2 if len(z_interphase) >= 3 else 0
    
    # Compute fraction with score < 1.0 in top 30% of z-range (deep regions)
    if len(z_interphase) > 0:
        z_threshold_70 = np.percentile(z_interphase, 70)
        top_30_mask = z_interphase > z_threshold_70
        if np.sum(top_30_mask) > 0:
            frac_below_1_deep = np.mean(scores_interphase[top_30_mask] < 1.0)
        else:
            frac_below_1_deep = 0.0
        frac_below_1_all = np.mean(scores_interphase < 1.0)
    else:
        frac_below_1_deep = 0.0
        frac_below_1_all = 0.0
    
    # Interpretation of attenuation - consider both slope AND fraction below 1.0
    if frac_below_1_deep > 0.5:
        attenuation_assessment = "SIGNIFICANT - majority of deep objects have score < 1.0"
    elif frac_below_1_deep > 0.3:
        attenuation_assessment = "MODERATE - significant fraction of deep objects have score < 1.0"
    elif slope_per_um < -0.05:
        attenuation_assessment = "SIGNIFICANT - scores decrease with depth"
    elif slope_per_um < -0.01 or frac_below_1_all > 0.4:
        attenuation_assessment = "MODERATE - some depth dependence"
    elif frac_below_1_all < 0.2:
        attenuation_assessment = "MINIMAL - good depth uniformity"
    else:
        attenuation_assessment = "ACCEPTABLE - mixed quality across depth"
    
    # Determine classification method used
    class_method = "Intensity + Volume" if intensities is not None else "Volume Only"
    
    # Format z_threshold info for summary
    z_threshold_text = f"{z_threshold_below_1:.1f} um" if z_threshold_below_1 is not None else "N/A (score stays >= 1.0)"
    
    summary_text = f"""Z-ATTENUATION (INTERPHASE)
══════════════════════════
Slope: {slope_per_um:.4f}/um  R²: {r2:.3f}
Z: {z_interphase.min():.1f}-{z_interphase.max():.1f} um

QUALITY BY DEPTH
──────────────────────────
<1.0 (all):  {frac_below_1_all*100:.1f}%
<1.0 (deep): {frac_below_1_deep*100:.1f}%
Z threshold: {z_threshold_text}

CLASSIFICATION ({class_method})
──────────────────────────
Total: {len(scores)} | Interphase: {n_interphase}
Fragments: {n_fragments} | Apop: {n_apoptotic} | Mit: {n_mitotic}

ASSESSMENT: {attenuation_assessment}
"""
    
    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes, fontsize=8,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # 5. CNR vs Z-Depth (separate plot instead of dual y-axis)
    # Use normalized CNR (percent of initial) for better visual comparison
    ax5 = axes[2, 0]
    cnr_slope_robust = None
    cnr_abs_change = None
    cnr_pct_change = None
    cnr_initial = None
    
    if cnr_interphase is not None and len(cnr_interphase) > 0:
        # Compute initial CNR (median of bottom 10% z-values)
        z_p10 = np.percentile(z_interphase, 10)
        initial_mask = z_interphase <= z_p10
        if np.sum(initial_mask) > 0:
            cnr_initial = np.median(cnr_interphase[initial_mask])
        else:
            cnr_initial = cnr_interphase[np.argmin(z_interphase)]
        
        # Compute normalized CNR (percent of initial)
        cnr_normalized = (cnr_interphase / cnr_initial) * 100
        
        # Color by alignment score quality
        cnr_colors = []
        for score in scores_interphase:
            if score <= 0.5:
                cnr_colors.append('red')
            elif score <= 1.0:
                cnr_colors.append('orange')
            elif score <= 1.5:
                cnr_colors.append('yellowgreen')
            else:
                cnr_colors.append('green')
        
        # Plot normalized CNR
        ax5.scatter(z_interphase, cnr_normalized, c=cnr_colors, alpha=0.6, s=25,
                   edgecolors='black', linewidths=0.3)
        
        # Add horizontal reference line at 100%
        ax5.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Initial CNR (100%)')
        
        # Add robust regression (Theil-Sen estimator - resistant to outliers)
        if len(z_interphase) >= 3:
            from scipy.stats import theilslopes
            # Robust regression on normalized CNR
            cnr_slope_robust, cnr_intercept_robust, _, _ = theilslopes(cnr_normalized, z_interphase)
            z_line = np.linspace(z_interphase.min(), z_interphase.max(), 100)
            cnr_line_robust = cnr_slope_robust * z_line + cnr_intercept_robust
            
            # Also compute standard regression for comparison
            cnr_slope_std, cnr_intercept_std, cnr_r, _, _ = stats.linregress(z_interphase, cnr_normalized)
            cnr_line_std = cnr_slope_std * z_line + cnr_intercept_std
            
            # Compute absolute and percent change over z-range
            z_range = z_interphase.max() - z_interphase.min()
            cnr_abs_change = cnr_slope_robust * z_range * cnr_initial / 100  # Convert back to absolute
            cnr_pct_change = cnr_slope_robust * z_range  # Percent change
            
            ax5.plot(z_line, cnr_line_robust, 'b-', linewidth=2, 
                    label=f'Robust (Theil-Sen): {cnr_slope_robust:.2f}%/um')
            ax5.plot(z_line, cnr_line_std, 'r--', linewidth=1, alpha=0.5,
                    label=f'OLS: {cnr_slope_std:.2f}%/um, R²={cnr_r**2:.2f}')
            ax5.legend(fontsize=6, loc='upper right')
        
        ax5.set_xlabel('Z-Depth (um)')
        ax5.set_ylabel('Normalized CNR (% of initial)')
        ax5.set_title('CNR vs Z-Depth (normalized for comparison)')
        if plot_limits is not None:
            if plot_limits.z_depth_xlim is not None:
                ax5.set_xlim(plot_limits.z_depth_xlim)
            if plot_limits.cnr_normalized_ylim is not None:
                ax5.set_ylim(plot_limits.cnr_normalized_ylim)
    else:
        ax5.text(0.5, 0.5, 'CNR data not available', ha='center', va='center', 
                transform=ax5.transAxes, fontsize=12)
        ax5.axis('off')
    
    # 6. CNR summary panel
    ax6 = axes[2, 1]
    ax6.axis('off')
    
    if cnr_interphase is not None and len(cnr_interphase) > 0:
        # Format change values
        abs_change_str = f"{cnr_abs_change:.2f}" if cnr_abs_change is not None else "N/A"
        pct_change_str = f"{cnr_pct_change:.1f}%" if cnr_pct_change is not None else "N/A"
        slope_str = f"{cnr_slope_robust:.2f}%/um" if cnr_slope_robust is not None else "N/A"
        
        cnr_summary = f"""CNR vs Z-DEPTH (NORMALIZED)
══════════════════════════
Initial CNR (z<10%): {cnr_initial:.2f}
Range: {cnr_interphase.min():.2f} - {cnr_interphase.max():.2f}

ATTENUATION OVER Z-RANGE
──────────────────────────
Robust slope: {slope_str}
Absolute change: {abs_change_str}
Percent change: {pct_change_str}

COLOR = ALIGNMENT QUALITY
──────────────────────────
Red: <=0.5 | Orange: 0.5-1
Green: 1-1.5 | DkGreen: >1.5
"""
        ax6.text(0.02, 0.98, cnr_summary, transform=ax6.transAxes, fontsize=8,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Z-depth analysis plot saved to: {output_path}")
    
    return fig


def plot_alignment_vs_snr(
    result: BoundaryAlignmentResult,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 8),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Plot alignment score as a function of local SNR.

    This visualization shows how alignment quality correlates with local
    image contrast (SNR), which can reveal:
    - SNR-dependent segmentation quality degradation
    - Whether low-contrast regions produce poorer boundary detection
    - Effectiveness of preprocessing on maintaining SNR

    Volume outliers (mitotic/apoptotic nuclei with condensed chromatin) are
    detected using combined intensity+volume classification, colored with
    distinct markers, and excluded from regression to avoid biasing the slope.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment() with local_snr computed.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y/x limits for consistent scaling.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from scipy import stats
    from matplotlib.ticker import MultipleLocator
    
    if result.local_snr is None:
        raise ValueError("Local SNR data not available in result")
    
    snr_values = np.array(result.local_snr)
    scores = np.array(result.alignment_score)
    
    # Get object volumes for outlier detection
    if result.object_volume is not None:
        volumes = np.array(result.object_volume)
    else:
        volumes = None
    
    # Filter out any invalid values
    valid_mask = ~(np.isnan(snr_values) | np.isnan(scores) | np.isinf(snr_values))
    snr_values = snr_values[valid_mask]
    scores = scores[valid_mask]
    if volumes is not None:
        volumes = volumes[valid_mask]
    
    if len(snr_values) < 3:
        raise ValueError("Not enough valid data points for SNR analysis")
    
    # Get intensities and sphericities for combined classification if available
    if result.object_mean_intensity is not None:
        intensities = np.array(result.object_mean_intensity)[valid_mask]
    else:
        intensities = None
    
    if result.sphericity is not None:
        sphericities = np.array(result.sphericity)[valid_mask]
    else:
        sphericities = None
    
    # Classify cell states using combined intensity + volume + sphericity when available
    if volumes is not None:
        is_outlier, outlier_prob, class_labels = detect_volume_outliers(
            volumes, intensities=intensities, sphericities=sphericities
        )
        n_interphase = int(np.sum(class_labels == "interphase"))
        n_apoptotic = int(np.sum(class_labels == "apoptotic"))
        n_mitotic = int(np.sum(class_labels == "mitotic"))
        n_fragments = int(np.sum(class_labels == "interphase_fragment"))
    else:
        is_outlier = np.zeros(len(scores), dtype=bool)
        outlier_prob = np.zeros(len(scores), dtype=np.float64)
        class_labels = np.array(["interphase"] * len(scores), dtype=object)
        n_interphase = len(scores)
        n_apoptotic = 0
        n_mitotic = 0
        n_fragments = 0
    
    # Separate data by class
    interphase_mask = class_labels == "interphase"
    apoptotic_mask = class_labels == "apoptotic"
    mitotic_mask = class_labels == "mitotic"
    
    snr_interphase = snr_values[interphase_mask]
    scores_interphase = scores[interphase_mask]
    snr_apoptotic = snr_values[apoptotic_mask]
    scores_apoptotic = scores[apoptotic_mask]
    snr_mitotic = snr_values[mitotic_mask]
    scores_mitotic = scores[mitotic_mask]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Alignment Score vs Local SNR Analysis', fontsize=14, fontweight='bold')
    
    # 1. Scatter plot with regression line
    ax1 = axes[0, 0]
    
    # Color interphase points by quality tier
    colors_interphase = []
    for score in scores_interphase:
        if score <= 0.5:
            colors_interphase.append('red')
        elif score <= 1.0:
            colors_interphase.append('orange')
        elif score <= 1.5:
            colors_interphase.append('yellowgreen')
        else:
            colors_interphase.append('green')
    
    # Plot interphase points with quality-tier colors
    ax1.scatter(snr_interphase, scores_interphase, c=colors_interphase, 
                alpha=0.6, s=30, edgecolors='black', linewidths=0.5,
                label=f'Interphase (n={n_interphase})')
    
    # Plot apoptotic as magenta down-triangles
    if n_apoptotic > 0:
        ax1.scatter(snr_apoptotic, scores_apoptotic, c='magenta', 
                    marker='v', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Apoptotic (n={n_apoptotic})')
    
    # Plot mitotic as purple up-triangles
    if n_mitotic > 0:
        ax1.scatter(snr_mitotic, scores_mitotic, c='purple', 
                    marker='^', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Mitotic (n={n_mitotic})')
    
    # Regression line (interphase only)
    if len(snr_interphase) >= 3:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            snr_interphase, scores_interphase
        )
        snr_line = np.linspace(snr_interphase.min(), snr_interphase.max(), 100)
        score_line = slope * snr_line + intercept
        ax1.plot(snr_line, score_line, 'b-', linewidth=2, 
                label=f'Regression (interphase): slope={slope:.4f}, R²={r_value**2:.3f}')
    else:
        slope, intercept, r_value, p_value, std_err = 0, 0, 0, 1, 0
    
    ax1.legend(loc='upper left', fontsize=8)
    
    # Threshold lines
    ax1.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax1.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax1.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Local SNR (object mean / background std)')
    ax1.set_ylabel('Alignment Score')
    ax1.set_title('Alignment Score vs Local SNR')
    if plot_limits is not None:
        if plot_limits.local_snr_xlim is not None:
            ax1.set_xlim(plot_limits.local_snr_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax1.set_ylim(plot_limits.alignment_score_ylim)
    # Let matplotlib auto-scale, just rotate labels
    ax1.tick_params(axis='x', rotation=45, labelsize=8)
    
    # 2. Binned mean with error bars (interphase only)
    ax2 = axes[0, 1]
    
    # Create SNR bins using interphase data
    n_bins = min(10, len(snr_interphase) // 5)
    n_bins = max(3, n_bins)
    snr_bins = np.linspace(snr_interphase.min(), snr_interphase.max(), n_bins + 1)
    bin_centers = (snr_bins[:-1] + snr_bins[1:]) / 2
    bin_means = []
    bin_stds = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (snr_interphase >= snr_bins[i]) & (snr_interphase < snr_bins[i+1])
        if i == n_bins - 1:  # Include right edge in last bin
            mask = (snr_interphase >= snr_bins[i]) & (snr_interphase <= snr_bins[i+1])
        
        bin_scores = scores_interphase[mask]
        if len(bin_scores) > 0:
            bin_means.append(np.mean(bin_scores))
            bin_stds.append(np.std(bin_scores))
            bin_counts.append(len(bin_scores))
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)
            bin_counts.append(0)
    
    bin_means = np.array(bin_means)
    bin_stds = np.array(bin_stds)
    bin_counts = np.array(bin_counts)
    
    ax2.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-', capsize=4, 
                 color='steelblue', markersize=8, linewidth=2)
    ax2.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax2.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Local SNR')
    ax2.set_ylabel('Mean Alignment Score ± Std')
    ax2.set_title('Binned Mean Score vs SNR (Interphase Only)')
    if plot_limits is not None:
        if plot_limits.local_snr_xlim is not None:
            ax2.set_xlim(plot_limits.local_snr_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax2.set_ylim(plot_limits.alignment_score_ylim)
    ax2.tick_params(axis='x', rotation=45, labelsize=8)
    
    # 3. SNR distribution histogram with consistent bin edges
    ax3 = axes[1, 0]
    
    # Compute bin edges from full data range - use reasonable number of bins
    all_snr = snr_values  # Use all values for bin edge calculation
    snr_range = all_snr.max() - all_snr.min()
    # Use ~30 bins max, or width of 1 if range is small enough
    n_bins = min(30, max(10, int(snr_range)))
    bin_edges = np.linspace(all_snr.min(), all_snr.max(), n_bins + 1)
    
    ax3.hist(snr_interphase, bins=bin_edges, color='coral', edgecolor='black', alpha=0.7,
             label=f'Interphase (n={n_interphase})')
    if n_apoptotic > 0:
        ax3.hist(snr_apoptotic, bins=bin_edges, color='magenta', edgecolor='black', alpha=0.7,
                 label=f'Apoptotic (n={n_apoptotic})')
    if n_mitotic > 0:
        ax3.hist(snr_mitotic, bins=bin_edges, color='purple', edgecolor='black', alpha=0.7,
                 label=f'Mitotic (n={n_mitotic})')
    ax3.axvline(np.median(snr_interphase), color='darkred', linestyle='--', linewidth=2, 
                label=f'Median: {np.median(snr_interphase):.2f}')
    ax3.set_xlabel('Local SNR')
    ax3.set_ylabel('Number of Objects')
    ax3.set_title('Local SNR Distribution')
    ax3.legend(fontsize=8, loc='upper right')
    if plot_limits is not None and plot_limits.local_snr_xlim is not None:
        ax3.set_xlim(plot_limits.local_snr_xlim)
    ax3.tick_params(axis='x', rotation=45, labelsize=8)
    
    # 4. Summary statistics panel
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Compute correlation (interphase only)
    corr_coef = r_value
    
    # Interpretation
    if slope > 0.05 and r_value**2 > 0.1:
        snr_assessment = "POSITIVE - higher SNR improves alignment"
    elif slope < -0.05 and r_value**2 > 0.1:
        snr_assessment = "NEGATIVE - unusual inverse relationship"
    else:
        snr_assessment = "WEAK - SNR has minimal effect on alignment"
    
    # Determine classification method used
    class_method = "Intensity + Volume" if intensities is not None else "Volume Only"
    
    summary_text = f"""
    LOCAL SNR ANALYSIS (INTERPHASE ONLY)
    ══════════════════════════════════════════
    
    Regression slope:     {slope:.4f} score/SNR
    Correlation (R):      {corr_coef:.3f}
    R² (variance explained): {r_value**2:.3f}
    
    SNR range:            {snr_interphase.min():.2f} - {snr_interphase.max():.2f}
    SNR median:           {np.median(snr_interphase):.2f}
    Score range:          {scores_interphase.min():.2f} - {scores_interphase.max():.2f}
    
    ══════════════════════════════════════════
    
    CELL STATE CLASSIFICATION ({class_method})
    ──────────────────────────────────────────
    Total objects:        {len(scores)}
    Interphase:           {n_interphase}
    Fragments:            {n_fragments}
    Apoptotic:            {n_apoptotic} (small + bright)
    Mitotic:              {n_mitotic} (various stages)
    
    ══════════════════════════════════════════
    
    INTERPRETATION
    ──────────────────────────────────────────
    Assessment: {snr_assessment}
    
    Regression uses interphase nuclei only to
    avoid bias from condensed chromatin.
    
    ══════════════════════════════════════════
    
    LOCAL SNR DEFINITION
    ──────────────────────────────────────────
    SNR = mean(object intensity) /
          std(background at z-plane)
    
    Background is defined as mask == 0 pixels
    at the object's z-centroid slice.
    """
    
    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # Reserve extra space at bottom for rotated x-axis labels
    plt.tight_layout(rect=[0, 0.02, 1, 0.98])
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"SNR analysis plot saved to: {output_path}")
    
    return fig


def plot_alignment_vs_cnr(
    result: BoundaryAlignmentResult,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 8),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Plot alignment score as a function of local CNR (contrast-to-noise ratio).

    CNR = (mean_object - mean_background) / std_background

    This visualization shows how alignment quality correlates with local
    contrast-to-noise ratio, which captures how distinguishable the object
    is from background noise.

    Volume outliers (mitotic/apoptotic nuclei with condensed chromatin) are
    detected using IQR method, colored magenta, and excluded from regression
    to avoid biasing the slope.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment() with local_cnr computed.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y/x limits for consistent scaling.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    from scipy import stats
    from matplotlib.ticker import MultipleLocator
    
    if result.local_cnr is None:
        raise ValueError("Local CNR data not available in result")
    
    cnr_values = np.array(result.local_cnr)
    scores = np.array(result.alignment_score)
    
    # Get object volumes for outlier detection
    if result.object_volume is not None:
        volumes = np.array(result.object_volume)
    else:
        # Fallback: no outlier detection if volumes not available
        volumes = None
    
    # Filter out any invalid values
    valid_mask = ~(np.isnan(cnr_values) | np.isnan(scores) | np.isinf(cnr_values))
    cnr_values = cnr_values[valid_mask]
    scores = scores[valid_mask]
    if volumes is not None:
        volumes = volumes[valid_mask]
    
    if len(cnr_values) < 3:
        raise ValueError("Not enough valid data points for CNR analysis")
    
    # Get intensities and sphericities for combined classification if available
    if result.object_mean_intensity is not None:
        intensities = np.array(result.object_mean_intensity)[valid_mask]
    else:
        intensities = None
    
    if result.sphericity is not None:
        sphericities = np.array(result.sphericity)[valid_mask]
    else:
        sphericities = None
    
    # Classify cell states using combined intensity + volume + sphericity when available
    if volumes is not None:
        is_outlier, outlier_prob, class_labels = detect_volume_outliers(
            volumes, intensities=intensities, sphericities=sphericities
        )
        n_interphase = int(np.sum(class_labels == "interphase"))
        n_apoptotic = int(np.sum(class_labels == "apoptotic"))
        n_mitotic = int(np.sum(class_labels == "mitotic"))
        n_fragments = int(np.sum(class_labels == "interphase_fragment"))
    else:
        is_outlier = np.zeros(len(scores), dtype=bool)
        outlier_prob = np.zeros(len(scores), dtype=np.float64)
        class_labels = np.array(["interphase"] * len(scores), dtype=object)
        n_interphase = len(scores)
        n_apoptotic = 0
        n_mitotic = 0
        n_fragments = 0
    
    # Separate data by class
    interphase_mask = class_labels == "interphase"
    apoptotic_mask = class_labels == "apoptotic"
    mitotic_mask = class_labels == "mitotic"
    
    cnr_interphase = cnr_values[interphase_mask]
    scores_interphase = scores[interphase_mask]
    cnr_apoptotic = cnr_values[apoptotic_mask]
    scores_apoptotic = scores[apoptotic_mask]
    cnr_mitotic = cnr_values[mitotic_mask]
    scores_mitotic = scores[mitotic_mask]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Alignment Score vs Local CNR Analysis', fontsize=14, fontweight='bold')
    
    # 1. Scatter plot with regression line
    ax1 = axes[0, 0]
    
    # Color interphase points by quality tier
    colors_interphase = []
    for score in scores_interphase:
        if score <= 0.5:
            colors_interphase.append('red')
        elif score <= 1.0:
            colors_interphase.append('orange')
        elif score <= 1.5:
            colors_interphase.append('yellowgreen')
        else:
            colors_interphase.append('green')
    
    # Plot interphase points with quality-tier colors
    ax1.scatter(cnr_interphase, scores_interphase, c=colors_interphase, 
                alpha=0.6, s=30, edgecolors='black', linewidths=0.5,
                label=f'Interphase (n={n_interphase})')
    
    # Plot apoptotic as magenta down-triangles
    if n_apoptotic > 0:
        ax1.scatter(cnr_apoptotic, scores_apoptotic, c='magenta', 
                    marker='v', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Apoptotic (n={n_apoptotic})')
    
    # Plot mitotic as purple up-triangles
    if n_mitotic > 0:
        ax1.scatter(cnr_mitotic, scores_mitotic, c='purple', 
                    marker='^', s=50, alpha=0.8, edgecolors='black', linewidths=0.5,
                    label=f'Mitotic (n={n_mitotic})')
    
    # Regression line (interphase only)
    if len(cnr_interphase) >= 3:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            cnr_interphase, scores_interphase
        )
        cnr_line = np.linspace(cnr_interphase.min(), cnr_interphase.max(), 100)
        score_line = slope * cnr_line + intercept
        ax1.plot(cnr_line, score_line, 'b-', linewidth=2, 
                label=f'Regression (interphase): slope={slope:.4f}, R²={r_value**2:.3f}')
    else:
        slope, intercept, r_value, p_value, std_err = 0, 0, 0, 1, 0
    
    ax1.legend(loc='upper left', fontsize=8)
    
    # Threshold lines
    ax1.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax1.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax1.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Local CNR ((mean_obj - mean_bg) / std_bg)')
    ax1.set_ylabel('Alignment Score')
    ax1.set_title('Alignment Score vs Local CNR')
    if plot_limits is not None:
        if plot_limits.local_cnr_xlim is not None:
            ax1.set_xlim(plot_limits.local_cnr_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax1.set_ylim(plot_limits.alignment_score_ylim)
    ax1.tick_params(axis='x', rotation=45)  # Rotate labels to prevent overlap
    
    # 2. Binned mean with error bars (interphase only)
    ax2 = axes[0, 1]
    
    # Create CNR bins using interphase data
    n_bins = min(10, len(cnr_interphase) // 5)
    n_bins = max(3, n_bins)
    cnr_bins = np.linspace(cnr_interphase.min(), cnr_interphase.max(), n_bins + 1)
    bin_centers = (cnr_bins[:-1] + cnr_bins[1:]) / 2
    bin_means = []
    bin_stds = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (cnr_interphase >= cnr_bins[i]) & (cnr_interphase < cnr_bins[i+1])
        if i == n_bins - 1:  # Include right edge in last bin
            mask = (cnr_interphase >= cnr_bins[i]) & (cnr_interphase <= cnr_bins[i+1])
        
        bin_scores = scores_interphase[mask]
        if len(bin_scores) > 0:
            bin_means.append(np.mean(bin_scores))
            bin_stds.append(np.std(bin_scores))
            bin_counts.append(len(bin_scores))
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)
            bin_counts.append(0)
    
    bin_means = np.array(bin_means)
    bin_stds = np.array(bin_stds)
    bin_counts = np.array(bin_counts)
    
    # Find CNR where mean alignment score drops below 1.0
    # Search from high CNR to low CNR to find where quality becomes acceptable
    cnr_threshold_below_1 = None
    for i in range(len(bin_means) - 1, -1, -1):
        if not np.isnan(bin_means[i]) and bin_means[i] < 1.0:
            cnr_threshold_below_1 = bin_centers[i]
            break
    
    ax2.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-', capsize=4, 
                 color='steelblue', markersize=8, linewidth=2)
    ax2.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(1.0, color='orange', linestyle='--', alpha=0.5)
    ax2.axhline(1.5, color='green', linestyle='--', alpha=0.5)
    
    # Mark CNR threshold where score drops below 1.0
    if cnr_threshold_below_1 is not None:
        ax2.axvline(cnr_threshold_below_1, color='red', linestyle=':', linewidth=2,
                   label=f'Score < 1.0 at CNR={cnr_threshold_below_1:.2f}')
        ax2.legend(fontsize=7, loc='lower left')
    
    ax2.set_xlabel('Local CNR')
    ax2.set_ylabel('Mean Alignment Score ± Std')
    ax2.set_title('Binned Mean Score vs CNR (Interphase Only)')
    if plot_limits is not None:
        if plot_limits.local_cnr_xlim is not None:
            ax2.set_xlim(plot_limits.local_cnr_xlim)
        if plot_limits.alignment_score_ylim is not None:
            ax2.set_ylim(plot_limits.alignment_score_ylim)
    ax2.tick_params(axis='x', rotation=45)  # Rotate labels to prevent overlap
    
    # 3. CNR distribution histogram with consistent bin edges
    ax3 = axes[1, 0]
    
    # Compute bin edges from full data range - use reasonable number of bins
    all_cnr = cnr_values  # Use all values for bin edge calculation
    cnr_range = all_cnr.max() - all_cnr.min()
    # Use ~30 bins max, or width of 0.5 if range is small enough
    n_bins = min(30, max(10, int(cnr_range * 2)))  # 2x for width of 0.5
    bin_edges = np.linspace(all_cnr.min(), all_cnr.max(), n_bins + 1)
    
    ax3.hist(cnr_interphase, bins=bin_edges, color='coral', edgecolor='black', alpha=0.7,
             label=f'Interphase (n={n_interphase})')
    if n_apoptotic > 0:
        ax3.hist(cnr_apoptotic, bins=bin_edges, color='magenta', edgecolor='black', alpha=0.7,
                 label=f'Apoptotic (n={n_apoptotic})')
    if n_mitotic > 0:
        ax3.hist(cnr_mitotic, bins=bin_edges, color='purple', edgecolor='black', alpha=0.7,
                 label=f'Mitotic (n={n_mitotic})')
    ax3.axvline(np.median(cnr_interphase), color='darkred', linestyle='--', linewidth=2, 
                label=f'Median: {np.median(cnr_interphase):.2f}')
    ax3.set_xlabel('Local CNR')
    ax3.set_ylabel('Number of Objects')
    ax3.set_title('Local CNR Distribution')
    ax3.legend(fontsize=8, loc='upper right')
    if plot_limits is not None and plot_limits.local_cnr_xlim is not None:
        ax3.set_xlim(plot_limits.local_cnr_xlim)
    ax3.tick_params(axis='x', rotation=45)  # Rotate labels to prevent overlap
    
    # 4. Summary statistics panel
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Compute correlation (interphase only)
    corr_coef = r_value
    
    # Interpretation
    if slope > 0.01 and r_value**2 > 0.1:
        cnr_assessment = "POSITIVE - higher CNR improves alignment"
    elif slope < -0.01 and r_value**2 > 0.1:
        cnr_assessment = "NEGATIVE - unusual inverse relationship"
    else:
        cnr_assessment = "WEAK - CNR has minimal effect on alignment"
    
    # Determine classification method used
    class_method = "Intensity + Volume" if intensities is not None else "Volume Only"
    
    # Format CNR threshold info
    cnr_threshold_text = f"{cnr_threshold_below_1:.2f}" if cnr_threshold_below_1 is not None else "N/A (score stays >= 1.0)"
    
    summary_text = f"""
    LOCAL CNR ANALYSIS (INTERPHASE ONLY)
    ══════════════════════════════════════════
    
    Regression slope:     {slope:.4f} score/CNR
    Correlation (R):      {corr_coef:.3f}
    R² (variance explained): {r_value**2:.3f}
    
    CNR range:            {cnr_interphase.min():.2f} - {cnr_interphase.max():.2f}
    CNR median:           {np.median(cnr_interphase):.2f}
    Score range:          {scores_interphase.min():.2f} - {scores_interphase.max():.2f}
    
    CNR THRESHOLD
    ──────────────────────────────────────────
    CNR where score < 1.0: {cnr_threshold_text}
    
    ══════════════════════════════════════════
    
    CELL STATE CLASSIFICATION ({class_method})
    ──────────────────────────────────────────
    Total objects:        {len(scores)}
    Interphase:           {n_interphase}
    Fragments:            {n_fragments}
    Apoptotic:            {n_apoptotic} (small + bright)
    Mitotic:              {n_mitotic} (various stages)
    
    ══════════════════════════════════════════
    
    INTERPRETATION
    ──────────────────────────────────────────
    Assessment: {cnr_assessment}
    
    Regression uses interphase nuclei only to
    avoid bias from condensed chromatin.
    """
    
    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"CNR analysis plot saved to: {output_path}")
    
    return fig


def plot_intensity_offset(
    result: BoundaryAlignmentResult,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 5),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Plot intensity offset metric for segmentation mask validation.

    Intensity offset = |centroid_seg - centroid_int| in um. Low offset indicates
    good alignment between mask geometry and intensity mass; high offset
    suggests the mask may not capture the brightest part of the object
    (Gallean et al. eLife 2025). Does not rely on gradients.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results from compute_boundary_alignment() with intensity_offset_um.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y limits (e.g. alignment_score_ylim).

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    if result.intensity_offset_um is None:
        raise ValueError("Intensity offset data not available in result")

    offset = np.array(result.intensity_offset_um)
    scores = np.array(result.alignment_score)
    valid = ~np.isnan(offset) & np.isfinite(offset)
    if np.sum(valid) == 0:
        raise ValueError("No valid intensity offset values to plot")

    offset_valid = offset[valid]
    scores_valid = scores[valid]

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(
        "Intensity Offset (centroid_seg - centroid_int) for Segmentation Validation",
        fontsize=12,
        fontweight="bold",
    )

    # 1. Histogram of intensity offset (um)
    ax1 = axes[0]
    ax1.hist(
        offset_valid,
        bins=min(30, max(10, len(offset_valid) // 5)),
        color="steelblue",
        edgecolor="black",
        alpha=0.7,
    )
    ax1.axvline(np.median(offset_valid), color="darkred", linestyle="--", linewidth=2,
                label=f"Median: {np.median(offset_valid):.2f} um")
    ax1.set_xlabel("Intensity offset (um)")
    ax1.set_ylabel("Number of objects")
    ax1.set_title("Intensity Offset Distribution")
    ax1.legend()

    # 2. Scatter: alignment score vs intensity offset
    ax2 = axes[1]
    ax2.scatter(offset_valid, scores_valid, alpha=0.6, s=30, edgecolors="black",
                linewidths=0.5)
    ax2.axhline(0.5, color="red", linestyle="--", alpha=0.5)
    ax2.axhline(1.0, color="orange", linestyle="--", alpha=0.5)
    ax2.axhline(1.5, color="green", linestyle="--", alpha=0.5)
    ax2.set_xlabel("Intensity offset (um)")
    ax2.set_ylabel("Alignment Score")
    ax2.set_title("Alignment Score vs Intensity Offset")
    if plot_limits is not None and plot_limits.alignment_score_ylim is not None:
        ax2.set_ylim(plot_limits.alignment_score_ylim)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Intensity offset plot saved to: {output_path}")

    return fig


def compute_local_snr_per_object(
    image: NDArray,
    mask: NDArray[np.int32],
    label_ids: NDArray[np.int32],
    object_z_centroids: NDArray[np.float64],
    use_gpu: bool = False,
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """
    Compute local SNR and CNR for each object based on z-plane background.
    
    For each object, computes:
    - SNR = mean_object / std_background (signal quality relative to noise)
    - CNR = (mean_object - mean_background) / std_background (contrast-to-noise)
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image (Z, Y, X).
    mask : NDArray[np.int32]
        3D label image with integer labels. Background should be 0.
    label_ids : NDArray[np.int32]
        Array of label IDs to process (already filtered for valid objects).
    object_z_centroids : NDArray[np.float64]
        Z-centroid position for each object (same order as label_ids).
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
    
    Returns
    -------
    dict with keys:
        'local_snr': Local SNR for each object (mean_object / std_background)
        'local_cnr': Local CNR for each object ((mean_obj - mean_bg) / std_bg)
        'object_mean_intensity': Mean intensity inside each object mask
        'background_median_at_z': Median background at object's z-centroid
        'background_mean_at_z': Mean background at object's z-centroid
        'background_std_at_z': Std background at object's z-centroid
    
    Notes
    -----
    - Background is defined as pixels where mask == 0 at each z-slice
    - Z-centroid is rounded to nearest integer for slice selection
    - Uses 0.1 as fallback when median or std is 0 (noted in output)
    - Caches z-slice background stats for performance
    """
    gpu_mode = use_gpu and CUPY_AVAILABLE
    n_objects = len(label_ids)
    
    # Fallback value when background median or std is 0
    FALLBACK_VALUE = 0.1
    
    if n_objects == 0:
        return {
            'local_snr': np.array([]),
            'local_cnr': np.array([]),
            'object_mean_intensity': np.array([]),
            'background_median_at_z': np.array([]),
            'background_mean_at_z': np.array([]),
            'background_std_at_z': np.array([]),
        }
    
    if gpu_mode:
        xp = cp
        image_arr = cp.asarray(image, dtype=cp.float64)
        mask_arr = cp.asarray(mask)
    else:
        xp = np
        image_arr = image.astype(np.float64)
        mask_arr = mask
    
    if objects is None:
        objects = object_slices(np.asarray(mask))

    # Get unique z-slices that contain object centroids
    z_indices = np.round(object_z_centroids).astype(np.int32)
    z_indices = np.clip(z_indices, 0, image.shape[0] - 1)
    unique_z_slices = np.unique(z_indices)
    
    # Precompute background stats (median, mean, std) for each relevant z-slice
    z_stats_cache = {}  # z -> {'median': float, 'mean': float, 'std': float}
    
    for z in unique_z_slices:
        if gpu_mode:
            z_slice_image = image_arr[z]
            z_slice_mask = mask_arr[z]
            background_pixels = z_slice_image[z_slice_mask == 0]
            if len(background_pixels) > 0:
                bg_median = float(cp.median(background_pixels))
                bg_mean = float(cp.mean(background_pixels))
                bg_std = float(cp.std(background_pixels))
            else:
                # No background pixels, use fallback
                bg_median = FALLBACK_VALUE
                bg_mean = FALLBACK_VALUE
                bg_std = FALLBACK_VALUE
        else:
            z_slice_image = image_arr[z]
            z_slice_mask = mask_arr[z]
            background_pixels = z_slice_image[z_slice_mask == 0]
            if len(background_pixels) > 0:
                bg_median = float(np.median(background_pixels))
                bg_mean = float(np.mean(background_pixels))
                bg_std = float(np.std(background_pixels))
            else:
                bg_median = FALLBACK_VALUE
                bg_mean = FALLBACK_VALUE
                bg_std = FALLBACK_VALUE
        
        # Apply fallback for zero values
        if bg_median == 0 or bg_median < FALLBACK_VALUE:
            bg_median = FALLBACK_VALUE
        if bg_std == 0 or bg_std < FALLBACK_VALUE:
            bg_std = FALLBACK_VALUE
        
        z_stats_cache[z] = {'median': bg_median, 'mean': bg_mean, 'std': bg_std}
    
    # Compute per-object metrics
    local_snr = np.zeros(n_objects, dtype=np.float64)
    local_cnr = np.zeros(n_objects, dtype=np.float64)
    object_mean_intensity = np.zeros(n_objects, dtype=np.float64)
    background_median_at_z = np.zeros(n_objects, dtype=np.float64)
    background_mean_at_z = np.zeros(n_objects, dtype=np.float64)
    background_std_at_z = np.zeros(n_objects, dtype=np.float64)
    
    for i, (label_id, z_idx) in enumerate(zip(label_ids, z_indices)):
        # Get object pixels from the object's bounding box
        sl = objects.get(int(label_id))
        if sl is not None:
            object_pixels = np.asarray(image[sl][np.asarray(mask[sl]) == label_id], dtype=np.float64)
            obj_mean = float(np.mean(object_pixels)) if len(object_pixels) > 0 else 0.0
        else:
            obj_mean = 0.0
        
        # Get cached background stats for this z-slice
        stats = z_stats_cache.get(z_idx, {
            'median': FALLBACK_VALUE, 
            'mean': FALLBACK_VALUE, 
            'std': FALLBACK_VALUE
        })
        bg_median = stats['median']
        bg_mean = stats['mean']
        bg_std = stats['std']
        
        # Compute SNR (signal quality: mean object / background noise)
        snr = obj_mean / bg_std
        
        # Compute CNR (contrast-to-noise ratio)
        cnr = (obj_mean - bg_mean) / bg_std
        
        local_snr[i] = snr
        local_cnr[i] = cnr
        object_mean_intensity[i] = obj_mean
        background_median_at_z[i] = bg_median
        background_mean_at_z[i] = bg_mean
        background_std_at_z[i] = bg_std
    
    # Free GPU memory
    if gpu_mode:
        del image_arr, mask_arr
        free_gpu_memory()
    
    return {
        'local_snr': local_snr,
        'local_cnr': local_cnr,
        'object_mean_intensity': object_mean_intensity,
        'background_median_at_z': background_median_at_z,
        'background_mean_at_z': background_mean_at_z,
        'background_std_at_z': background_std_at_z,
    }


def compute_fov_snr_cnr(
    image: NDArray,
    mask: NDArray[np.int32],
    use_gpu: bool = False,
) -> Dict[str, float]:
    """
    Compute FOV-level SNR and CNR aggregated across all objects.
    
    Computes aggregate metrics for the entire field of view:
    - SNR = mean(all object voxels) / mean(background std per z-slice)
    - CNR = (mean(all object voxels) - mean(background)) / mean(background std)
    
    This provides a single SNR/CNR value per FOV for use in plots and
    FOV-level comparisons.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image (Z, Y, X).
    mask : NDArray[np.int32]
        3D label image with integer labels. Background should be 0.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
    
    Returns
    -------
    dict with keys:
        'fov_snr': FOV-level SNR (mean of all object voxels / mean bg std)
        'fov_cnr': FOV-level CNR ((mean objects - mean bg) / mean bg std)
        'fov_object_mean': Mean intensity of all object voxels in FOV
        'fov_background_mean': Mean of per-z background mean values
        'fov_background_std': Mean of per-z background std values
    
    Notes
    -----
    - Background stats are computed per z-slice then averaged
    - Only z-slices containing foreground objects are considered
    - Uses 0.1 as fallback when std is 0 to avoid division by zero
    """
    gpu_mode = use_gpu and CUPY_AVAILABLE
    FALLBACK_VALUE = 0.1
    
    if gpu_mode:
        xp = cp
        image_arr = cp.asarray(image, dtype=cp.float64)
        mask_arr = cp.asarray(mask)
    else:
        xp = np
        image_arr = image.astype(np.float64)
        mask_arr = mask
    
    # Get all object voxels (mask > 0)
    object_mask = mask_arr > 0
    object_pixels = image_arr[object_mask]
    
    if len(object_pixels) == 0:
        return {
            'fov_snr': 0.0,
            'fov_cnr': 0.0,
            'fov_object_mean': 0.0,
            'fov_background_mean': 0.0,
            'fov_background_std': FALLBACK_VALUE,
        }
    
    # Compute mean of all object voxels
    if gpu_mode:
        fov_object_mean = float(cp.mean(object_pixels))
    else:
        fov_object_mean = float(np.mean(object_pixels))
    
    # Find z-slices that contain objects
    if gpu_mode:
        object_z_presence = cp.any(object_mask, axis=(1, 2))
        z_slices_with_objects = cp.where(object_z_presence)[0].get()
    else:
        object_z_presence = np.any(object_mask, axis=(1, 2))
        z_slices_with_objects = np.where(object_z_presence)[0]
    
    # Compute background stats for each z-slice with objects
    bg_means = []
    bg_stds = []
    
    for z in z_slices_with_objects:
        if gpu_mode:
            z_slice_image = image_arr[z]
            z_slice_mask = mask_arr[z]
            background_pixels = z_slice_image[z_slice_mask == 0]
            if len(background_pixels) > 0:
                bg_mean = float(cp.mean(background_pixels))
                bg_std = float(cp.std(background_pixels))
            else:
                bg_mean = 0.0
                bg_std = FALLBACK_VALUE
        else:
            z_slice_image = image_arr[z]
            z_slice_mask = mask_arr[z]
            background_pixels = z_slice_image[z_slice_mask == 0]
            if len(background_pixels) > 0:
                bg_mean = float(np.mean(background_pixels))
                bg_std = float(np.std(background_pixels))
            else:
                bg_mean = 0.0
                bg_std = FALLBACK_VALUE
        
        # Apply fallback for zero std
        if bg_std == 0 or bg_std < FALLBACK_VALUE:
            bg_std = FALLBACK_VALUE
        
        bg_means.append(bg_mean)
        bg_stds.append(bg_std)
    
    # Average background stats across z-slices
    if len(bg_means) > 0:
        fov_background_mean = float(np.mean(bg_means))
        fov_background_std = float(np.mean(bg_stds))
    else:
        fov_background_mean = 0.0
        fov_background_std = FALLBACK_VALUE
    
    # Ensure std is not zero for division
    if fov_background_std < FALLBACK_VALUE:
        fov_background_std = FALLBACK_VALUE
    
    # Compute FOV-level SNR and CNR
    fov_snr = fov_object_mean / fov_background_std
    fov_cnr = (fov_object_mean - fov_background_mean) / fov_background_std
    
    # Free GPU memory
    if gpu_mode:
        del image_arr, mask_arr, object_pixels
        free_gpu_memory()
    
    return {
        'fov_snr': fov_snr,
        'fov_cnr': fov_cnr,
        'fov_object_mean': fov_object_mean,
        'fov_background_mean': fov_background_mean,
        'fov_background_std': fov_background_std,
    }


def compute_3d_gradient_magnitude(
    image,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    method: str = "sobel",
    use_gpu: bool = False,
    dtype=np.float64,
):
    """
    Compute 3D gradient/edge magnitude using various filter methods.
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    
    Parameters
    ----------
    image : NDArray or CuPy array
        3D image array (Z, Y, X). Can be numpy or cupy array.
    spacing : tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order. Used to weight gradients
        appropriately for anisotropic data.
    method : str
        Edge detection method. Options:
        - "sobel": Standard Sobel gradient (best for step edges) - GPU accelerated
        - "meijering": Ridge/neurite filter (best for membrane lines) - CPU only
        - "frangi": Vesselness filter (best for tubular structures) - CPU only
        - "log": Laplacian of Gaussian (best for blob/line detection) - GPU accelerated
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
    
    Returns
    -------
    NDArray or CuPy array
        Gradient/edge magnitude at each voxel. Returns on same device as computation.
    
    Notes
    -----
    For anisotropic data (e.g., confocal with large Z-step), the spacing
    parameter ensures gradients are computed in physical units rather
    than voxel units.
    
    Method selection guide:
    - Sobel: Detects step edges (intensity transitions). Good for filled objects.
    - Meijering: Detects ridge-like structures. Ideal for membrane/line detection.
    - Frangi: Detects vessel-like tubular structures. Good for 3D membranes.
    - LoG: Detects blobs and lines via Laplacian. General-purpose edge enhancement.
    """
    # Determine if we're using GPU
    gpu_mode = use_gpu and CUPY_AVAILABLE
    
    if gpu_mode:
        xp = cp
        # Ensure image is on GPU
        if not isinstance(image, cp.ndarray):
            image_arr = cp.asarray(image, dtype=cp.float64)
        else:
            image_arr = image.astype(cp.float64) if image.dtype != cp.float64 else image
    else:
        xp = np
        # Ensure image is numpy array
        if CUPY_AVAILABLE and isinstance(image, cp.ndarray):
            image_arr = image.get().astype(np.float64)
        else:
            image_arr = np.asarray(image, dtype=np.float64)
    
    if method == "sobel":
        if gpu_mode:
            # GPU-accelerated Sobel using CuPy
            gz = cp_ndimage.sobel(image_arr, axis=0) / spacing[0]
            gy = cp_ndimage.sobel(image_arr, axis=1) / spacing[1]
            gx = cp_ndimage.sobel(image_arr, axis=2) / spacing[2]
            gradient_magnitude = xp.sqrt(gz**2 + gy**2 + gx**2)
            # Clean up intermediate arrays
            del gz, gy, gx
        else:
            # CPU Sobel using scipy
            gz = ndimage.sobel(image_arr, axis=0) / spacing[0]
            gy = ndimage.sobel(image_arr, axis=1) / spacing[1]
            gx = ndimage.sobel(image_arr, axis=2) / spacing[2]
            gradient_magnitude = np.sqrt(gz**2 + gy**2 + gx**2)
        
    elif method == "meijering" and gpu_mode:
        # GPU port of skimage's meijering (see meijering_gpu); dtype float32 is
        # optional, float64 reproduces skimage to ~1e-15.
        gradient_magnitude = meijering_gpu(image_arr, sigmas=range(1, 4), mode='reflect', dtype=dtype)

    elif method == "meijering":
        # Meijering neuriteness/ridge filter on CPU (skimage)
        image_cpu = image_arr.astype(dtype, copy=False)
        
        gradient_magnitude_cpu = meijering(
            image_cpu, 
            sigmas=range(1, 4),  # Multi-scale detection
            black_ridges=False,
            mode='reflect'
        )
        
        # Transfer back to GPU if needed
        if gpu_mode:
            gradient_magnitude = cp.asarray(gradient_magnitude_cpu)
        else:
            gradient_magnitude = gradient_magnitude_cpu
        
    elif method == "frangi":
        # Frangi vesselness filter - CPU only (no CuPy equivalent)
        # Transfer to CPU if needed
        if gpu_mode:
            image_cpu = image_arr.get()
        else:
            image_cpu = image_arr
        
        gradient_magnitude_cpu = frangi(
            image_cpu,
            sigmas=range(1, 4),  # Multi-scale detection
            black_ridges=False,
            mode='reflect'
        )
        
        # Transfer back to GPU if needed
        if gpu_mode:
            gradient_magnitude = cp.asarray(gradient_magnitude_cpu)
        else:
            gradient_magnitude = gradient_magnitude_cpu
        
    elif method == "log":
        # Laplacian of Gaussian - GPU accelerated
        sigma = 1.5
        if gpu_mode:
            # GPU-accelerated LoG using CuPy
            gradient_magnitude = xp.abs(cp_ndimage.gaussian_laplace(image_arr, sigma=sigma))
        else:
            # CPU LoG using scipy
            gradient_magnitude = np.abs(ndimage.gaussian_laplace(image_arr, sigma=sigma))
        
    else:
        raise ValueError(f"Unknown gradient method: {method}. "
                        f"Choose from: sobel, meijering, frangi, log")
    
    return gradient_magnitude


def extract_boundary_voxels(
    mask,
    label_id: int,
    connectivity: int = 1,
    use_gpu: bool = False,
):
    """
    Extract 1-voxel-thick boundary of a labeled object.
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    
    Parameters
    ----------
    mask : NDArray or CuPy array
        3D label image.
    label_id : int
        Label ID to extract boundary for.
    connectivity : int
        Connectivity for erosion. 1 = 6-connected, 2 = 18-connected, 3 = 26-connected.
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration.
    
    Returns
    -------
    NDArray or CuPy array (bool)
        Boolean mask of boundary voxels. Returns on same device as input.
    """
    # Determine if we're using GPU
    gpu_mode = use_gpu and CUPY_AVAILABLE
    
    # Create structuring element (always on CPU first, then transfer if needed)
    if connectivity == 1:
        selem_cpu = ball(1)  # 6-connected
    else:
        selem_cpu = ball(connectivity)
    
    if gpu_mode:
        xp = cp
        # Ensure mask is on GPU
        if not isinstance(mask, cp.ndarray):
            mask_arr = cp.asarray(mask)
        else:
            mask_arr = mask
        
        binary_mask = mask_arr == label_id
        selem_gpu = cp.asarray(selem_cpu)
        
        # GPU-accelerated erosion
        eroded = cp_binary_erosion(binary_mask, structure=selem_gpu)
        boundary = binary_mask ^ eroded
    else:
        xp = np
        # Ensure mask is numpy array
        if CUPY_AVAILABLE and isinstance(mask, cp.ndarray):
            mask_arr = mask.get()
        else:
            mask_arr = np.asarray(mask)
        
        binary_mask = mask_arr == label_id
        
        # CPU erosion using skimage
        eroded = binary_erosion(binary_mask, selem_cpu)
        boundary = binary_mask ^ eroded
    
    return boundary


def compute_intensity_offset_per_object(
    image: NDArray,
    mask: NDArray[np.int32],
    label_ids: NDArray[np.int32],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
) -> NDArray[np.float64]:
    """
    Compute intensity offset magnitude per object (centroid_seg - centroid_int).

    Quantifies alignment between the segmentation mask geometric center and the
    intensity-weighted center of mass inside the mask. Low offset indicates good
    segmentation; high offset suggests the mask may not capture the brightest
    part of the object (Gallean et al. eLife 2025).

    centroid_seg = geometric centroid of mask voxels
    centroid_int = (sum(I_k*x_k)/sum(I_k), sum(I_k*y_k)/sum(I_k), sum(I_k*z_k)/sum(I_k))
    intensity_offset = centroid_seg - centroid_int; magnitude returned in um.

    Parameters
    ----------
    image : NDArray
        3D intensity image (Z, Y, X). Will be converted to float64.
    mask : NDArray[np.int32]
        3D label image. Background should be 0.
    label_ids : NDArray[np.int32]
        Label IDs to compute (same order as in alignment results).
    spacing : Tuple[float, float, float]
        Voxel spacing (Z, Y, X) in um for physical magnitude.

    Returns
    -------
    NDArray[np.float64]
        Intensity offset magnitude in um, one value per label_id. NaN when
        sum(I)==0 inside mask.
    """
    spacing_arr = np.array(spacing, dtype=np.float64)
    if objects is None:
        objects = object_slices(mask)
    out = []
    for label_id in label_ids:
        sl = objects.get(int(label_id))
        if sl is None:
            out.append(np.nan)
            continue
        binary = mask[sl] == label_id
        # global (z, y, x) coordinates, identical to np.where on the full volume
        coords = tuple(c + s.start for c, s in zip(np.where(binary), sl))
        intensities = np.asarray(image[sl][binary], dtype=np.float64)
        n = intensities.size
        if n == 0:
            out.append(np.nan)
            continue
        centroid_seg = np.array(
            [np.mean(coords[0]), np.mean(coords[1]), np.mean(coords[2])],
            dtype=np.float64,
        )
        sum_i = np.sum(intensities)
        if sum_i == 0:
            out.append(np.nan)
            continue
        centroid_int = np.array(
            [
                np.sum(intensities * coords[0]) / sum_i,
                np.sum(intensities * coords[1]) / sum_i,
                np.sum(intensities * coords[2]) / sum_i,
            ],
            dtype=np.float64,
        )
        offset_voxel = centroid_seg - centroid_int
        offset_um = offset_voxel * spacing_arr
        mag = np.linalg.norm(offset_um)
        out.append(float(mag))
    return np.array(out, dtype=np.float64)


def compute_boundary_alignment(
    image: NDArray,
    mask: NDArray[np.int32],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_boundary_voxels: int = 10,
    extended: bool = False,
    use_gpu: bool = False,
    source_image: Optional[str] = None,
    source_mask: Optional[str] = None,
    gradient_method: str = "sobel",
    normalization_region: str = "dilated",
    gradient_mag: Optional[NDArray] = None,
    gradient_dtype=np.float64,
) -> BoundaryAlignmentResult:
    """
    Compute gradient-based boundary alignment metric for all objects.
    
    GPU-accelerated when use_gpu=True and CuPy is available.
    
    Parameters
    ----------
    image : NDArray
        3D intensity image (Z, Y, X). Will be converted to float64.
    mask : NDArray[np.int32]
        3D label image with integer labels. Background should be 0.
    spacing : Tuple[float, float, float]
        Voxel spacing in (Z, Y, X) order for anisotropic correction.
    min_boundary_voxels : int
        Minimum boundary voxels required to include object in analysis.
        Objects with fewer boundary voxels are skipped.
    extended : bool
        If True, compute extended metrics (curvature, intensity profiles).
    use_gpu : bool
        If True and CuPy is available, use GPU acceleration for all operations.
    source_image : str, optional
        Path to source image file (for tracking in batch mode).
    source_mask : str, optional
        Path to source mask file (for tracking in batch mode).
    gradient_method : str
        Edge detection method: "sobel", "meijering", "frangi", or "log".
    normalization_region : str
        Region for computing gradient normalization mean. Options:
        - "all": Mean over all voxels (original behavior, biased by volume fraction)
        - "masked": Mean within object masks only
        - "dilated": Mean within dilated mask region (recommended, removes background bias)
    
    Returns
    -------
    BoundaryAlignmentResult
        Dataclass containing per-object and aggregate metrics.
    
    Notes
    -----
    The alignment score is defined as:
    
        score = mean(gradient at boundary) / mean(gradient in normalization region)
    
    A score > 1 indicates boundaries preferentially sit at intensity edges.
    The percentile rank gives the position of mean boundary gradient within
    the distribution of all gradient values in the image.
    
    The normalization_region parameter affects cross-sample comparability:
    - "all": Can inflate scores for sparse volumes (few cells, mostly background)
    - "dilated": Recommended for comparing samples with different cell densities
    """
    # Determine if we're using GPU
    gpu_mode = use_gpu and CUPY_AVAILABLE
    
    if gpu_mode:
        xp = cp
        # Transfer data to GPU once at start (lazy transfer pattern)
        # float64 image only needed when the gradient is computed here
        image_arr = cp.asarray(image, dtype=cp.float64) if gradient_mag is None else None
        mask_arr = cp.asarray(mask)
        print("  Using GPU acceleration for boundary alignment computation")
    else:
        xp = np
        image_arr = image.astype(np.float64) if gradient_mag is None else None
        mask_arr = mask
    
    # Compute gradient magnitude (GPU-accelerated if enabled) unless the caller
    # already has it (process_single_pair reuses it for the plots)
    if gradient_mag is None:
        gradient_mag = compute_3d_gradient_magnitude(
            image_arr, spacing, method=gradient_method, use_gpu=gpu_mode, dtype=gradient_dtype
        )
    else:
        gradient_mag = xp.asarray(gradient_mag)
    
    # Region-based gradient normalization (GPU-accelerated if enabled)
    if normalization_region == "all":
        # Original behavior: mean over all voxels (can be biased by volume fraction)
        normalization_gradient_mean = float(xp.mean(gradient_mag))
    elif normalization_region == "masked":
        # Mean within object masks only
        object_region = mask_arr > 0
        if xp.any(object_region):
            normalization_gradient_mean = float(xp.mean(gradient_mag[object_region]))
        else:
            normalization_gradient_mean = float(xp.mean(gradient_mag))  # Fallback
    elif normalization_region == "dilated":
        # Mean within dilated mask region (recommended: removes background bias)
        if gpu_mode:
            # GPU-accelerated dilation
            object_region = mask_arr > 0
            selem_gpu = cp.asarray(ball(3))
            dilated_region = cp_binary_dilation(object_region, structure=selem_gpu)
            if xp.any(dilated_region):
                normalization_gradient_mean = float(xp.mean(gradient_mag[dilated_region]))
            else:
                normalization_gradient_mean = float(xp.mean(gradient_mag))  # Fallback
        else:
            # CPU dilation
            object_region = mask_arr > 0
            dilated_region = binary_dilation(object_region, ball(3))
            if np.any(dilated_region):
                normalization_gradient_mean = float(np.mean(gradient_mag[dilated_region]))
            else:
                normalization_gradient_mean = float(np.mean(gradient_mag))  # Fallback
    else:
        raise ValueError(f"Unknown normalization_region: {normalization_region}. "
                        f"Choose from: 'all', 'masked', 'dilated'")
    
    # Store for backward compatibility (image_gradient_mean is still computed over all voxels)
    image_gradient_mean = float(xp.mean(gradient_mag))
    image_gradient_std = float(xp.std(gradient_mag))
    
    # Per-object boundary statistics on bounding-box crops (CPU). Erosion border
    # handling follows the previous code path: cupyx binary_erosion (GPU path)
    # uses border_value=0, skimage binary_erosion (CPU path) border_value=True.
    # They only differ for objects touching the volume edge.
    border_value = 0 if gpu_mode else 1
    mask_cpu = np.asarray(mask)
    gradient_cpu = to_cpu(gradient_mag)
    objects = object_slices(mask_cpu)
    labels = np.array(sorted(objects), dtype=mask_cpu.dtype)

    # Storage for per-object metrics (CPU lists, will convert at end)
    results = {
        'label_ids': [],
        'boundary_gradient_mean': [],
        'boundary_gradient_median': [],
        'boundary_gradient_std': [],
        'boundary_voxel_count': [],
        'alignment_score': [],
        'percentile_rank': [],
        'object_z_centroid': [],  # Z-depth for attenuation analysis
        'object_volume': [],  # Total voxels per object (for outlier detection)
    }

    # Collect all boundary gradients for global statistics
    all_boundary_gradients = []
    selem = ball(1)

    for label_id in labels:
        sl = expand_slices(objects[int(label_id)], mask_cpu.shape, 1)
        binary_mask = mask_cpu[sl] == label_id
        eroded = ndimage.binary_erosion(binary_mask, structure=selem, border_value=border_value)
        boundary = binary_mask ^ eroded
        n_boundary = int(np.sum(boundary))

        # Skip small objects
        if n_boundary < min_boundary_voxels:
            continue

        boundary_gradients = gradient_cpu[sl][boundary]
        all_boundary_gradients.append(boundary_gradients)

        mean_grad = float(np.mean(boundary_gradients))
        median_grad = float(np.median(boundary_gradients))
        std_grad = float(np.std(boundary_gradients))

        # Alignment score (normalized by region-based gradient mean)
        alignment = mean_grad / normalization_gradient_mean if normalization_gradient_mean > 0 else 0.0

        # Z-centroid and volume (global z coordinates of the object's voxels)
        z_coords = np.nonzero(binary_mask)[0] + sl[0].start
        z_centroid = float(np.mean(z_coords)) if len(z_coords) > 0 else 0.0
        object_vol = int(len(z_coords))

        results['label_ids'].append(int(label_id))
        results['boundary_gradient_mean'].append(mean_grad)
        results['boundary_gradient_median'].append(median_grad)
        results['boundary_gradient_std'].append(std_grad)
        results['boundary_voxel_count'].append(n_boundary)
        results['alignment_score'].append(alignment)
        results['object_z_centroid'].append(z_centroid)
        results['object_volume'].append(object_vol)

    # Convert to numpy arrays (always CPU for final results)
    for key in results:
        results[key] = np.array(results[key])

    # Global metrics
    all_boundary_gradients = (
        np.concatenate(all_boundary_gradients) if all_boundary_gradients else np.array([])
    )
    global_mean = float(np.mean(all_boundary_gradients)) if len(all_boundary_gradients) > 0 else 0.0
    global_alignment = global_mean / normalization_gradient_mean if normalization_gradient_mean > 0 else 0.0

    # Percentile rank = 100 * #{gradient voxels < mean} / #voxels, for every
    # object and the global mean in one pass (no full-volume sort)
    gradient_flat = gradient_mag.ravel()
    n_total = gradient_flat.size
    below = count_less_than(
        gradient_flat, np.append(results['boundary_gradient_mean'].astype(np.float64), global_mean), xp=xp
    )
    results['percentile_rank'] = 100.0 * below[:-1].astype(np.float64) / n_total
    global_percentile = 100.0 * float(below[-1]) / n_total

    # Free GPU memory before extended analysis
    if gpu_mode:
        del image_arr, mask_arr, gradient_mag, gradient_flat
        free_gpu_memory()
    del gradient_cpu

    # Inner boundaries of all objects, shared by curvature and profile analysis
    all_boundaries = find_boundaries(mask_cpu, mode='inner') if extended and len(results['label_ids']) > 0 else None
    
    # Intensity offset (centroid_seg - centroid_int magnitude in um)
    intensity_offset_um = None
    if len(results['label_ids']) > 0:
        intensity_offset_um = compute_intensity_offset_per_object(
            image, mask, results['label_ids'], spacing, objects=objects
        )
    
    # Extended metrics (curvature and intensity profiles)
    mean_curvature = None
    curvature_std = None
    high_curvature_fraction = None
    profile_sharpness = None
    tail_fraction = None
    truncation_fraction = None
    
    if extended and len(results['label_ids']) > 0:
        n_objects = len(results['label_ids'])
        print(f"  Computing curvature analysis for {n_objects} objects...")
        curvature_results = compute_curvature_analysis(
            mask, spacing, use_gpu=use_gpu, all_boundaries=all_boundaries, objects=objects
        )
        print(f"    Done: {len(curvature_results)} objects analyzed")
        
        print(f"  Computing intensity profile analysis for {n_objects} objects...")
        profile_results = compute_intensity_profile_analysis(
            image, mask, use_gpu=use_gpu, all_boundaries=all_boundaries, objects=objects
        )
        print(f"    Done: {len(profile_results)} objects analyzed")
        
        # Map extended results to label order
        mean_curvature = []
        curvature_std_list = []
        high_curvature_fraction_list = []
        profile_sharpness_list = []
        tail_fraction_list = []
        truncation_fraction_list = []
        
        for label_id in results['label_ids']:
            # Curvature metrics
            if label_id in curvature_results:
                mean_curvature.append(curvature_results[label_id]['mean_curvature'])
                curvature_std_list.append(curvature_results[label_id]['curvature_std'])
                high_curvature_fraction_list.append(curvature_results[label_id]['high_curvature_fraction'])
            else:
                mean_curvature.append(np.nan)
                curvature_std_list.append(np.nan)
                high_curvature_fraction_list.append(np.nan)
            
            # Profile metrics
            if label_id in profile_results:
                profile_sharpness_list.append(profile_results[label_id]['profile_sharpness'])
                tail_fraction_list.append(profile_results[label_id]['tail_fraction'])
                truncation_fraction_list.append(profile_results[label_id]['truncation_fraction'])
            else:
                profile_sharpness_list.append(np.nan)
                tail_fraction_list.append(np.nan)
                truncation_fraction_list.append(np.nan)
        
        mean_curvature = np.array(mean_curvature)
        curvature_std = np.array(curvature_std_list)
        high_curvature_fraction = np.array(high_curvature_fraction_list)
        profile_sharpness = np.array(profile_sharpness_list)
        tail_fraction = np.array(tail_fraction_list)
        truncation_fraction = np.array(truncation_fraction_list)
    
    # Compute Z-attenuation metrics (slope and R² of alignment score vs Z-depth)
    z_attenuation_slope = None
    z_attenuation_r2 = None
    
    if len(results['object_z_centroid']) >= 3:  # Need at least 3 points for regression
        from scipy import stats
        z_values = results['object_z_centroid']
        score_values = results['alignment_score']
        
        # Linear regression: score = slope * z + intercept
        slope, intercept, r_value, p_value, std_err = stats.linregress(z_values, score_values)
        z_attenuation_slope = float(slope)
        z_attenuation_r2 = float(r_value ** 2)
    
    # Compute local SNR/CNR metrics
    local_snr = None
    local_cnr = None
    object_mean_intensity = None
    background_median_at_z = None
    background_mean_at_z = None
    background_std_at_z = None
    
    if len(results['label_ids']) > 0:
        print(f"  Computing local SNR/CNR for {len(results['label_ids'])} objects...")
        snr_results = compute_local_snr_per_object(
            image=image,
            mask=mask,
            label_ids=results['label_ids'],
            object_z_centroids=results['object_z_centroid'],
            # CPU: per-slice background stats are cheap; uploading a float64
            # copy of the image cost 5-10x more than the GPU saved
            use_gpu=False,
            objects=objects,
        )
        local_snr = snr_results['local_snr']
        local_cnr = snr_results['local_cnr']
        object_mean_intensity = snr_results['object_mean_intensity']
        background_median_at_z = snr_results['background_median_at_z']
        background_mean_at_z = snr_results['background_mean_at_z']
        background_std_at_z = snr_results['background_std_at_z']
        print(f"    Done: mean SNR = {np.mean(local_snr):.2f}, mean CNR = {np.mean(local_cnr):.2f}")
    
    # Compute FOV-level aggregated SNR/CNR
    fov_snr = None
    fov_cnr = None
    fov_object_mean = None
    fov_background_mean = None
    fov_background_std = None
    
    print(f"  Computing FOV-level SNR/CNR...")
    fov_metrics = compute_fov_snr_cnr(
        image=image,
        mask=mask,
        use_gpu=False,  # CPU is faster here (see local SNR above)
    )
    fov_snr = fov_metrics['fov_snr']
    fov_cnr = fov_metrics['fov_cnr']
    fov_object_mean = fov_metrics['fov_object_mean']
    fov_background_mean = fov_metrics['fov_background_mean']
    fov_background_std = fov_metrics['fov_background_std']
    print(f"    Done: FOV SNR = {fov_snr:.2f}, FOV CNR = {fov_cnr:.2f}")
    
    # Compute shape metrics (sphericity, solidity, SA/V ratio) for over-segmentation detection
    sphericity = None
    solidity = None
    sa_volume_ratio = None
    surface_area_um2 = None
    
    if extended and len(results['label_ids']) > 0:
        print(f"  Computing shape metrics for {len(results['label_ids'])} objects...")
        shape_results = compute_shape_metrics(mask, spacing, use_gpu=use_gpu, objects=objects)
        
        # Map shape results to label order (matching the label_ids order)
        label_to_idx = {lid: i for i, lid in enumerate(shape_results.label_ids)}
        
        sphericity_list = []
        solidity_list = []
        sa_volume_ratio_list = []
        surface_area_list = []
        
        for label_id in results['label_ids']:
            if label_id in label_to_idx:
                idx = label_to_idx[label_id]
                sphericity_list.append(shape_results.sphericity[idx])
                solidity_list.append(shape_results.solidity[idx])
                sa_volume_ratio_list.append(shape_results.sa_volume_ratio[idx])
                surface_area_list.append(shape_results.surface_areas[idx])
            else:
                sphericity_list.append(np.nan)
                solidity_list.append(np.nan)
                sa_volume_ratio_list.append(np.nan)
                surface_area_list.append(np.nan)
        
        sphericity = np.array(sphericity_list, dtype=np.float64)
        solidity = np.array(solidity_list, dtype=np.float64)
        sa_volume_ratio = np.array(sa_volume_ratio_list, dtype=np.float64)
        surface_area_um2 = np.array(surface_area_list, dtype=np.float64)
        
        # Print shape metrics summary
        valid_sph = ~np.isnan(sphericity)
        if np.any(valid_sph):
            print(f"    Done: mean sphericity = {np.mean(sphericity[valid_sph]):.3f}, "
                  f"mean solidity = {np.mean(solidity[valid_sph]):.3f}")
    
    return BoundaryAlignmentResult(
        label_ids=results['label_ids'],
        boundary_gradient_mean=results['boundary_gradient_mean'],
        boundary_gradient_median=results['boundary_gradient_median'],
        boundary_gradient_std=results['boundary_gradient_std'],
        boundary_voxel_count=results['boundary_voxel_count'],
        alignment_score=results['alignment_score'],
        percentile_rank=results['percentile_rank'],
        global_alignment_score=global_alignment,
        global_percentile_rank=global_percentile,
        image_gradient_mean=image_gradient_mean,
        image_gradient_std=image_gradient_std,
        mean_curvature=mean_curvature,
        curvature_std=curvature_std,
        high_curvature_fraction=high_curvature_fraction,
        profile_sharpness=profile_sharpness,
        tail_fraction=tail_fraction,
        truncation_fraction=truncation_fraction,
        object_z_centroid=results['object_z_centroid'],
        z_attenuation_slope=z_attenuation_slope,
        z_attenuation_r2=z_attenuation_r2,
        local_snr=local_snr,
        local_cnr=local_cnr,
        object_mean_intensity=object_mean_intensity,
        background_median_at_z=background_median_at_z,
        background_mean_at_z=background_mean_at_z,
        background_std_at_z=background_std_at_z,
        fov_snr=fov_snr,
        fov_cnr=fov_cnr,
        fov_object_mean=fov_object_mean,
        fov_background_mean=fov_background_mean,
        fov_background_std=fov_background_std,
        object_volume=results['object_volume'],
        intensity_offset_um=intensity_offset_um,
        sphericity=sphericity,
        solidity=solidity,
        sa_volume_ratio=sa_volume_ratio,
        surface_area_um2=surface_area_um2,
        source_image=source_image,
        source_mask=source_mask,
        normalization_region=normalization_region,
        normalization_gradient_mean=normalization_gradient_mean,
    )



# ---------------------------------------------------------------------------
# Normal-offset boundary localisation (contrast-independent)
# ---------------------------------------------------------------------------
# The alignment score divides boundary gradient by a field-of-view mean, so a
# correctly placed boundary on a dim, deep object scores low: it mixes WHERE
# the boundary is with HOW STRONG the edge is. The metrics below only ask
# where the nearest edge is. For each sampled boundary voxel the gradient is
# profiled along the outward surface normal (physical units, so anisotropy is
# handled) and the mask surface (0.5 crossing of the interpolated mask) is
# compared with the gradient peak:
#   offset_um      = t_edge - t_surface  (> 0: image edge lies outside the mask)
#   ridge_fraction = gradient at the surface / peak gradient on the profile
# A sample is RESOLVABLE when the peak rises >= k_sigma x the local gradient
# noise above the profile minimum and does not sit at the end of the search
# window; elsewhere the data cannot localise an edge, so it is not scored.
# For small offsets IoU against the edge-defined object is ~ 1 - (A/V) E|offset|
# (A from the smoothed mask surface),
# reported as iou_ceiling (the best IoU any mask this far from the edges could
# reach against a boundary on those edges).

def estimate_gradient_noise_per_z(
    gradient: NDArray,
    mask: NDArray,
    spacing: Tuple[float, float, float],
    exclusion_um: float = 2.0,
    min_voxels: int = 1000,
) -> NDArray[np.float64]:
    """Robust gradient noise (1.4826 x MAD) per z-plane, from background voxels
    outside a box of half-width ``exclusion_um`` around every object voxel.
    Planes with too few such voxels use the value pooled over the whole stack.
    (A separable max filter: an exact distance transform took >7 min on 0.85 G voxels.)"""
    half = [max(1, int(round(exclusion_um / s))) for s in spacing]
    near = ndimage.maximum_filter(mask > 0, size=[2 * h + 1 for h in half])
    far = ~near
    sig = np.full(gradient.shape[0], np.nan)
    pooled = []
    for z in range(gradient.shape[0]):
        v = gradient[z][far[z]]
        if v.size >= min_voxels:
            v = v.astype(np.float64)
            sig[z] = 1.4826 * np.median(np.abs(v - np.median(v)))
            pooled.append(v[:: max(1, v.size // 20000)])
    if pooled:
        v = np.concatenate(pooled)
        fallback = 1.4826 * np.median(np.abs(v - np.median(v)))
    else:
        g = gradient.ravel()[:: max(1, gradient.size // 2_000_000)].astype(np.float64)
        fallback = 1.4826 * np.median(np.abs(g - np.median(g)))
    sig[np.isnan(sig)] = fallback
    return sig


def _first_crossing_near_zero(values: NDArray, t: NDArray, level: float) -> NDArray:
    """Per row: position of the ``level`` crossing closest to t=0 (NaN if none)."""
    s = values - level
    change = (s[:, :-1] >= 0) != (s[:, 1:] >= 0)
    frac = s[:, :-1] / np.where(change, s[:, :-1] - s[:, 1:], 1.0)
    pos = t[:-1][None, :] + frac * (t[1] - t[0])
    pos = np.where(change, pos, np.nan)
    with np.errstate(invalid="ignore"):
        best = np.nanargmin(np.where(np.isnan(pos), np.inf, np.abs(pos)), axis=1)
    out = pos[np.arange(len(pos)), best]
    out[~change.any(axis=1)] = np.nan
    return out


def compute_normal_offset_metrics(
    gradient: NDArray,
    mask: NDArray,
    spacing: Tuple[float, float, float],
    noise_sigma_z: Optional[NDArray] = None,
    search_um: float = 1.5,
    step_um: float = 0.05,
    k_sigma: float = 3.0,
    max_samples: int = 2000,
    min_boundary_voxels: int = 10,
    seed: int = 0,
    objects: Optional[Dict[int, Tuple[slice, ...]]] = None,
    return_samples: bool = False,
):
    """Per-object boundary offset to the nearest image edge along the surface normal.

    Parameters
    ----------
    gradient : 3-D gradient / ridge response (the same map the alignment score uses).
    mask : 3-D label image.
    spacing : (z, y, x) voxel size in um.
    noise_sigma_z : gradient noise per z-plane (see estimate_gradient_noise_per_z);
        estimated from ``mask`` when omitted.
    search_um, step_um : half-length and step of the normal profile (um).
    k_sigma : resolvability threshold in units of local gradient noise.
    max_samples : boundary voxels sampled per object (seeded, uniform).

    Returns
    -------
    pandas.DataFrame, one row per object (and the per-sample table when
    ``return_samples``).
    """
    from scipy.ndimage import map_coordinates

    spacing_arr = np.asarray(spacing, dtype=np.float64)
    if objects is None:
        objects = object_slices(mask)
    if noise_sigma_z is None:
        noise_sigma_z = estimate_gradient_noise_per_z(gradient, mask, spacing)
    margins = np.ceil(search_um / spacing_arr).astype(int) + 4
    t = np.arange(-search_um, search_um + step_um / 2, step_um)
    rng = np.random.default_rng(seed)
    selem = ball(1)
    rows, sample_tables = [], []

    for label_id, bb in sorted(objects.items()):
        sl = tuple(
            slice(max(0, s.start - m), min(n, s.stop + m)) for s, m, n in zip(bb, margins, mask.shape)
        )
        labels_crop = mask[sl]
        binary = labels_crop == label_id
        boundary = binary & ~ndimage.binary_erosion(binary, structure=selem, border_value=0)
        idx = np.argwhere(boundary)
        if len(idx) < min_boundary_voxels:
            continue
        if len(idx) > max_samples:
            idx = idx[np.sort(rng.choice(len(idx), max_samples, replace=False))]

        # outward unit normal (physical) from the smoothed indicator
        smooth = ndimage.gaussian_filter(binary.astype(np.float32), sigma=1.0)
        gz, gy, gx = np.gradient(smooth, *spacing_arr)
        n = -np.stack([gz[tuple(idx.T)], gy[tuple(idx.T)], gx[tuple(idx.T)]], axis=1)
        norm = np.linalg.norm(n, axis=1)
        ok = norm > 0
        idx, n = idx[ok], n[ok] / norm[ok, None]
        if len(idx) < min_boundary_voxels:
            continue

        # sample points: voxel centre + t * n (physical -> voxel units)
        pts = idx[:, None, :] + t[None, :, None] * (n / spacing_arr)[:, None, :]
        flat = pts.reshape(-1, 3).T
        g = map_coordinates(np.asarray(gradient[sl], dtype=np.float64), flat, order=1, mode="nearest")
        g = g.reshape(len(idx), len(t))
        m = map_coordinates(binary.astype(np.float32), flat, order=1, mode="nearest").reshape(len(idx), len(t))

        t_surface = _first_crossing_near_zero(m, t, 0.5)
        z_global = idx[:, 0] + sl[0].start
        sigma = noise_sigma_z[np.clip(z_global, 0, len(noise_sigma_z) - 1)]
        # The boundary's own edge is the NEAREST significant local maximum of the
        # profile to the mask surface: an interior local maximum rising >= k_sigma x
        # the local gradient noise above the profile minimum. (Taking the strongest
        # peak in the window instead picks neighbouring membranes, chromatin or the
        # next nucleus, and made the offset depend on the window length.)
        ridx = np.arange(len(g))
        is_max = np.zeros_like(g, dtype=bool)
        is_max[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] > g[:, 2:])
        # significant = rises k_sigma x local gradient noise above the profile minimum
        significant = is_max & ((g - g.min(axis=1)[:, None]) >= (k_sigma * sigma)[:, None])
        dist = np.where(significant, np.abs(t[None, :] - t_surface[:, None]), np.inf)
        j = np.argmin(dist, axis=1)
        t_edge = t[j]
        g_peak = g[ridx, j]
        g_surface = np.array([np.interp(ts, t, row) if np.isfinite(ts) else np.nan for ts, row in zip(t_surface, g)])
        resolvable = np.isfinite(dist[ridx, j]) & np.isfinite(t_surface)
        offset = t_edge - t_surface
        ridge = np.where(g_peak > 0, g_surface / g_peak, np.nan)
        axial = np.abs(n[:, 0])
        # what lies across the boundary 0.4 um outward: another object (shared wall) or background
        across_pt = np.clip(np.rint(idx + 0.4 * n / spacing_arr), 0, np.array(binary.shape) - 1).astype(int)
        across = labels_crop[tuple(across_pt.T)]
        shared = (across != label_id) & (across > 0)
        exterior = across == 0

        r = resolvable
        a = np.abs(offset[r])
        volume_um3 = float(binary.sum()) * float(np.prod(spacing_arr))
        # area of the smoothed surface: marching cubes on the raw voxel staircase
        # over-estimates area (~1.5x on a 4 um sphere at 0.5/0.16 um voxels)
        try:
            verts, faces, _, _ = marching_cubes(np.pad(smooth, 1), level=0.5, spacing=tuple(spacing_arr))
            area_um2 = float(mesh_surface_area(verts, faces))
        except Exception:
            area_um2 = compute_surface_area_marching_cubes(binary, tuple(spacing_arr))
        mean_abs = float(np.mean(a)) if a.size else np.nan
        rows.append({
            "label_id": int(label_id),
            "no_samples": int(len(idx)),
            "no_resolvable_fraction": float(np.mean(r)),
            "no_offset_median_um": float(np.median(offset[r])) if r.any() else np.nan,
            "no_abs_offset_median_um": float(np.median(a)) if a.size else np.nan,
            "no_abs_offset_mean_um": mean_abs,
            "no_abs_offset_p90_um": float(np.percentile(a, 90)) if a.size else np.nan,
            "no_abs_offset_lateral_median_um": (
                float(np.median(np.abs(offset[r & (axial < 0.5)]))) if (r & (axial < 0.5)).any() else np.nan),
            "no_abs_offset_axial_median_um": (
                float(np.median(np.abs(offset[r & (axial > 0.866)]))) if (r & (axial > 0.866)).any() else np.nan),
            "no_ridge_fraction_median": float(np.median(ridge[r])) if r.any() else np.nan,
            "no_within_1px_fraction": float(np.mean(a <= spacing_arr[1])) if a.size else np.nan,
            "no_shared_fraction": float(np.mean(shared[r])) if r.any() else np.nan,
            "no_abs_offset_shared_median_um": (
                float(np.median(np.abs(offset[r & shared]))) if (r & shared).any() else np.nan),
            "no_offset_shared_median_um": float(np.median(offset[r & shared])) if (r & shared).any() else np.nan,
            "no_abs_offset_exterior_median_um": (
                float(np.median(np.abs(offset[r & exterior]))) if (r & exterior).any() else np.nan),
            "no_offset_exterior_median_um": (
                float(np.median(offset[r & exterior])) if (r & exterior).any() else np.nan),
            "no_iou_ceiling": (
                float(max(0.0, 1.0 - area_um2 / volume_um3 * mean_abs)) if a.size and volume_um3 > 0 else np.nan),
        })
        if return_samples:
            sample_tables.append(pd.DataFrame({
                "label_id": int(label_id), "z": z_global, "offset_um": offset,
                "ridge_fraction": ridge, "resolvable": resolvable, "axial_cos": axial,
                "across_label": across,
            }))

    table = pd.DataFrame(rows)
    if return_samples:
        return table, (pd.concat(sample_tables, ignore_index=True) if sample_tables else pd.DataFrame())
    return table


def load_image(path: Path) -> NDArray:
    """Load 3D image from file."""
    image = skio.imread(path)
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image, got {image.ndim}D array from {path}")
    return image


def process_single_pair(
    image_path: Path,
    mask_path: Path,
    spacing: Tuple[float, float, float],
    min_boundary: int,
    extended: bool,
    use_gpu: bool,
    plot: bool,
    plot_dir: Optional[Path],
    z_slice: Optional[int],
    n_examples: int,
    gradient_method: str = "sobel",
    save_panels: bool = False,
    save_score_map_flag: bool = False,
    z_um_per_slice: float = 1.0,
    normalization_region: str = "dilated",
    plot_limits: Optional[PlotLimits] = None,
    gradient_dtype=np.float64,
    panel_jobs: int = -1,
    normal_offset: bool = False,
) -> BoundaryAlignmentResult:
    """Process a single image-mask pair."""
    print(f"\n{'='*60}")
    print(f"Processing: {image_path.name}")
    print(f"{'='*60}")
    
    # Load data
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    print(f"  Shape: {image.shape}, dtype: {image.dtype}")
    
    print(f"Loading mask: {mask_path}")
    mask = load_image(mask_path).astype(np.int32)
    print(f"  Shape: {mask.shape}, dtype: {mask.dtype}")
    print(f"  Labels: {len(present_labels(mask))} objects (excluding background)")
    
    # Validate shape match
    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch: image {image.shape} vs mask {mask.shape}")
    
    # Compute alignment
    print(f"\nComputing boundary alignment (spacing: {spacing}, method: {gradient_method})...")
    if extended:
        print("Extended analysis enabled (curvature + intensity profiles)")
    
    # Gradient once (GPU when enabled); the same array feeds the metric and the plots
    t_grad = time.time()
    gradient_mag = to_cpu(compute_3d_gradient_magnitude(
        image, spacing, method=gradient_method, use_gpu=use_gpu, dtype=gradient_dtype
    ))
    free_gpu_memory()
    print(f"  Gradient ({gradient_method}) computed in {time.time() - t_grad:.1f}s")

    result = compute_boundary_alignment(
        image=image,
        mask=mask,
        spacing=spacing,
        min_boundary_voxels=min_boundary,
        extended=extended,
        use_gpu=use_gpu,
        source_image=str(image_path.name),
        source_mask=str(mask_path.name),
        gradient_method=gradient_method,
        normalization_region=normalization_region,
        gradient_mag=gradient_mag,
    )
    
    if normal_offset:
        t_no = time.time()
        result.extra_columns = compute_normal_offset_metrics(gradient_mag, mask, spacing)
        print(f"  Normal-offset metrics for {len(result.extra_columns)} objects in {time.time() - t_no:.1f}s")

    # Print summary
    print(result.summary())
    
    # Generate plots if requested
    if plot and plot_dir:
        file_prefix = image_path.stem
        
        # Compute gradient for visualization
        print("\nGenerating visualizations...")
        
        # Summary plot
        plot_alignment_summary(
            result,
            output_path=plot_dir / f"{file_prefix}_alignment_summary.png",
            plot_limits=plot_limits,
        )
        
        # Slice overlay
        plot_slice_overlay(
            image=image,
            mask=mask,
            gradient_mag=gradient_mag,
            result=result,
            z_slice=z_slice,
            output_path=plot_dir / f"{file_prefix}_slice_overlay.png"
        )
        
        # Quartile-based examples (shows distribution across score range)
        if len(result.label_ids) >= 4:  # Need at least 4 objects for quartiles
            plot_quartile_examples(
                image=image,
                mask=mask,
                gradient_mag=gradient_mag,
                result=result,
                n_per_quartile=min(n_examples, len(result.label_ids) // 4),
                output_path=plot_dir / f"{file_prefix}_quartile_examples.png"
            )
        
        # Also keep best/worst comparison for backward compatibility
        if len(result.label_ids) >= n_examples:
            plot_worst_best_objects(
                image=image,
                mask=mask,
                gradient_mag=gradient_mag,
                result=result,
                n_examples=n_examples,
                output_path=plot_dir / f"{file_prefix}_best_worst.png"
            )
        
        # Extended visualizations
        if extended and result.mean_curvature is not None:
            plot_extended_metrics(
                result=result,
                output_path=plot_dir / f"{file_prefix}_extended_metrics.png",
                plot_limits=plot_limits,
            )
        
        # Z-depth analysis (alignment score vs Z position)
        if result.object_z_centroid is not None and len(result.object_z_centroid) >= 3:
            plot_alignment_vs_z(
                result=result,
                z_um_per_slice=z_um_per_slice,  # Physical um per z-slice
                output_path=plot_dir / f"{file_prefix}_z_depth_analysis.png",
                plot_limits=plot_limits,
            )
        
        # Local SNR analysis (alignment score vs local object SNR)
        if result.local_snr is not None and len(result.local_snr) >= 3:
            plot_alignment_vs_snr(
                result=result,
                output_path=plot_dir / f"{file_prefix}_snr_analysis.png",
                plot_limits=plot_limits,
            )
        
        # Local CNR analysis (alignment score vs contrast-to-noise ratio)
        if result.local_cnr is not None and len(result.local_cnr) >= 3:
            plot_alignment_vs_cnr(
                result=result,
                output_path=plot_dir / f"{file_prefix}_cnr_analysis.png",
                plot_limits=plot_limits,
            )
        
        # Intensity offset (centroid_seg - centroid_int) for segmentation validation
        if result.intensity_offset_um is not None and np.sum(
            ~np.isnan(result.intensity_offset_um) & np.isfinite(result.intensity_offset_um)
        ) >= 1:
            plot_intensity_offset(
                result=result,
                output_path=plot_dir / f"{file_prefix}_intensity_offset.png",
                plot_limits=plot_limits,
            )
        
        # Save individual panels for all objects (ranked worst to best)
        if save_panels:
            # Use shorter directory name to avoid Windows 260-char path limit
            panels_dir = plot_dir / f"{file_prefix}_panels"
            save_individual_panels(
                image=image,
                mask=mask,
                gradient_mag=gradient_mag,
                result=result,
                output_dir=panels_dir,
                n_jobs=panel_jobs,
            )
        
        # Save score map TIFF (label IDs replaced with alignment scores)
        if save_score_map_flag:
            score_map_path = plot_dir / f"{file_prefix}_score_map.tif"
            save_score_map(mask, result, score_map_path)
            
            # Save shape quality metric maps (sphericity, solidity, SA/V ratio)
            # These are critical for detecting poor 3D segmentation:
            # - SA/V ratio > 8 AND solidity < 0.8 strongly indicates over-segmentation
            # - Low sphericity + low solidity = fragmented or noisy boundaries
            if result.sphericity is not None:
                save_metric_map(
                    mask, result.label_ids, result.sphericity,
                    plot_dir / f"{file_prefix}_sphericity_map.tif",
                    metric_name="Sphericity"
                )
            if result.solidity is not None:
                save_metric_map(
                    mask, result.label_ids, result.solidity,
                    plot_dir / f"{file_prefix}_solidity_map.tif",
                    metric_name="Solidity"
                )
            if result.sa_volume_ratio is not None:
                save_metric_map(
                    mask, result.label_ids, result.sa_volume_ratio,
                    plot_dir / f"{file_prefix}_sa_v_ratio_map.tif",
                    metric_name="SA/V ratio"
                )
            
            # Save local SNR/CNR metric maps
            # These encode per-object signal quality for visualization
            if result.local_snr is not None:
                save_metric_map(
                    mask, result.label_ids, result.local_snr,
                    plot_dir / f"{file_prefix}_local_snr_map.tif",
                    metric_name="Local SNR"
                )
            if result.local_cnr is not None:
                save_metric_map(
                    mask, result.label_ids, result.local_cnr,
                    plot_dir / f"{file_prefix}_local_cnr_map.tif",
                    metric_name="Local CNR"
                )
    
    return result


def plot_extended_metrics(
    result: BoundaryAlignmentResult,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (16, 12),
    plot_limits: Optional[PlotLimits] = None,
) -> plt.Figure:
    """
    Generate visualization of extended metrics (shape and intensity profiles).

    Includes an interpretation guide panel explaining what each metric means
    and what values indicate good vs. problematic segmentation.

    Parameters
    ----------
    result : BoundaryAlignmentResult
        Results with extended metrics computed.
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    plot_limits : PlotLimits, optional
        If provided, apply reference y/x limits for consistent scaling.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    # Create figure with 4x3 grid for additional shape metric plots
    fig = plt.figure(figsize=(figsize[0], figsize[1] + 3))  # Taller figure
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
    
    fig.suptitle('Extended Boundary Analysis Metrics', fontsize=14, fontweight='bold')
    
    # Filter out NaN values for plotting
    valid_prof = ~np.isnan(result.profile_sharpness) if result.profile_sharpness is not None else np.array([])
    
    # 1. Solidity distribution with colored bins (top row): Exc ≥0.85, Acc 0.75-<0.85, Poor <0.75
    ax1 = fig.add_subplot(gs[0, 0])
    valid_sol = ~np.isnan(result.solidity) if result.solidity is not None else np.array([])
    if result.solidity is not None and np.any(valid_sol):
        sol_values = result.solidity[valid_sol]
        bins = np.linspace(0, 1, 21)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        counts, _ = np.histogram(sol_values, bins=bins)
        for i, (center, count) in enumerate(zip(bin_centers, counts)):
            if center < 0.75:
                color = 'red'
            elif center < 0.85:
                color = 'orange'
            else:
                color = 'green'
            ax1.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.8)
        n_total = len(sol_values)
        excellent_frac = np.sum(sol_values >= 0.85) / n_total * 100
        acceptable_frac = np.sum((sol_values >= 0.75) & (sol_values < 0.85)) / n_total * 100
        poor_frac = np.sum(sol_values < 0.75) / n_total * 100
        ax1.text(0.05, 0.95, f'Excellent (≥0.85): {excellent_frac:.0f}%\nAcceptable (0.75-<0.85): {acceptable_frac:.0f}%\nPoor (<0.75): {poor_frac:.0f}%',
                 transform=ax1.transAxes, verticalalignment='top', horizontalalignment='left', fontsize=7,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax1.axvline(0.75, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
        ax1.axvline(0.85, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.set_xlabel('Solidity (V/V_convex)')
    ax1.set_ylabel('Count')
    ax1.set_title('Solidity (Convexity Indicator)')
    ax1.set_xlim(0, 1)
    
    # 2. SA/V Ratio distribution (top row) - Excellent ≤8, Poor >8 (two tiers)
    ax2 = fig.add_subplot(gs[0, 1])
    valid_sav = ~np.isnan(result.sa_volume_ratio) if result.sa_volume_ratio is not None else np.array([])
    if result.sa_volume_ratio is not None and np.any(valid_sav):
        sav_values = result.sa_volume_ratio[valid_sav]
        min_val = max(4, np.min(sav_values) - 0.5)
        max_val = min(15, np.max(sav_values) + 0.5)
        bins = np.linspace(min_val, max_val, 21)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        counts, _ = np.histogram(sav_values, bins=bins)
        for i, (center, count) in enumerate(zip(bin_centers, counts)):
            if center <= 8:
                color = 'green'
            else:
                color = 'red'
            ax2.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.8)
        n_total = len(sav_values)
        excellent_frac = np.sum(sav_values <= 8) / n_total * 100
        poor_frac = np.sum(sav_values > 8) / n_total * 100
        ax2.text(0.95, 0.95, f'Excellent (≤8): {excellent_frac:.0f}%\nPoor (>8): {poor_frac:.0f}%',
                 transform=ax2.transAxes, verticalalignment='top', horizontalalignment='right', fontsize=7,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax2.axvline(8, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.set_xlabel('SA/Volume Ratio (sphere min ≈ 4.84)')
    ax2.set_ylabel('Count')
    ax2.set_title('Surface Complexity (SA/V Ratio)')
    if plot_limits is not None and plot_limits.sa_volume_ratio_xlim is not None:
        ax2.set_xlim(plot_limits.sa_volume_ratio_xlim)
    
    # 3. Sphericity distribution with colored bins: Excellent >0.6, Poor ≤0.6 (two tiers)
    ax3 = fig.add_subplot(gs[0, 2])
    valid_sph = ~np.isnan(result.sphericity) if result.sphericity is not None else np.array([])
    if result.sphericity is not None and np.any(valid_sph):
        sph_values = result.sphericity[valid_sph]
        
        bins = np.linspace(0, 1, 21)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        counts, _ = np.histogram(sph_values, bins=bins)
        
        for i, (center, count) in enumerate(zip(bin_centers, counts)):
            if center <= 0.6:
                color = 'red'
            else:
                color = 'green'
            ax3.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.8)
        
        n_total = len(sph_values)
        excellent_frac = np.sum(sph_values > 0.6) / n_total * 100
        poor_frac = np.sum(sph_values <= 0.6) / n_total * 100
        
        ax3.text(0.05, 0.95, f'Excellent (>0.6): {excellent_frac:.0f}%\nPoor (≤0.6): {poor_frac:.0f}%',
                 transform=ax3.transAxes, verticalalignment='top', horizontalalignment='left', fontsize=7,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax3.axvline(0.6, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.set_xlabel('Sphericity')
    ax3.set_ylabel('Count')
    ax3.set_title('Sphericity (ψ = π^(1/3) × (6V)^(2/3) / A)')
    ax3.set_xlim(0, 1)
    
    # 4. Profile sharpness
    ax4 = fig.add_subplot(gs[1, 0])
    if result.profile_sharpness is not None and np.any(valid_prof):
        ax4.hist(result.profile_sharpness[valid_prof], bins=30, edgecolor='black', alpha=0.7, color='purple')
    ax4.set_xlabel('Profile Sharpness')
    ax4.set_ylabel('Count')
    ax4.set_title('Boundary Edge Sharpness')
    
    # 5. Tail fraction (over-segmentation indicator) with colored bins
    ax5 = fig.add_subplot(gs[1, 1])
    if result.tail_fraction is not None and np.any(valid_prof):
        tail_values = result.tail_fraction[valid_prof] * 100
        
        # Create colored histogram with bins colored by threshold range
        # Tail fraction: <10% = good, 10-20% = acceptable, 20-40% = warning, >40% = poor
        max_val = min(100, np.max(tail_values) + 5) if len(tail_values) > 0 else 100
        bins = np.linspace(0, max_val, 21)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        
        # Compute histogram
        counts, _ = np.histogram(tail_values, bins=bins)
        
        # Plot bars with colors based on bin center value (higher = worse)
        for i, (center, count) in enumerate(zip(bin_centers, counts)):
            if center < 10:
                color = 'green'  # Good
            elif center < 20:
                color = 'yellowgreen'  # Acceptable
            elif center < 40:
                color = 'orange'  # Warning
            else:
                color = 'red'  # Poor
            ax5.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.8)
        
        # Compute fractions in each range
        n_total = len(tail_values)
        good_frac = np.sum(tail_values < 10) / n_total * 100
        acceptable_frac = np.sum((tail_values >= 10) & (tail_values < 20)) / n_total * 100
        warning_frac = np.sum((tail_values >= 20) & (tail_values < 40)) / n_total * 100
        poor_frac = np.sum(tail_values >= 40) / n_total * 100
        
        # Add text annotation
        ax5.text(0.95, 0.95, f'Good (<10%): {good_frac:.0f}%\nAcceptable (10-20%): {acceptable_frac:.0f}%\nWarning (20-40%): {warning_frac:.0f}%\nPoor (>40%): {poor_frac:.0f}%',
                 transform=ax5.transAxes, verticalalignment='top', horizontalalignment='right', fontsize=7,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Add threshold lines
        ax5.axvline(10, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
        ax5.axvline(20, color='yellowgreen', linestyle='--', linewidth=1.5, alpha=0.7)
        ax5.axvline(40, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
    ax5.set_xlabel('Tail Fraction (%)')
    ax5.set_ylabel('Count')
    ax5.set_title('Over-segmentation Indicator')
    
    # 6. Truncation fraction (under-segmentation indicator) with colored bins
    ax6 = fig.add_subplot(gs[1, 2])
    if result.truncation_fraction is not None and np.any(valid_prof):
        trunc_values = result.truncation_fraction[valid_prof] * 100
        
        # Create colored histogram with bins colored by threshold range
        # Truncation fraction: <10% = good, 10-20% = acceptable, 20-40% = warning, >40% = poor
        max_val = min(100, np.max(trunc_values) + 5) if len(trunc_values) > 0 else 100
        bins = np.linspace(0, max_val, 21)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        
        # Compute histogram
        counts, _ = np.histogram(trunc_values, bins=bins)
        
        # Plot bars with colors based on bin center value (higher = worse)
        for i, (center, count) in enumerate(zip(bin_centers, counts)):
            if center < 10:
                color = 'green'  # Good
            elif center < 20:
                color = 'yellowgreen'  # Acceptable
            elif center < 40:
                color = 'orange'  # Warning
            else:
                color = 'red'  # Poor
            ax6.bar(center, count, width=bin_width * 0.9, color=color, edgecolor='black', alpha=0.8)
        
        # Compute fractions in each range
        n_total = len(trunc_values)
        good_frac = np.sum(trunc_values < 10) / n_total * 100
        acceptable_frac = np.sum((trunc_values >= 10) & (trunc_values < 20)) / n_total * 100
        warning_frac = np.sum((trunc_values >= 20) & (trunc_values < 40)) / n_total * 100
        poor_frac = np.sum(trunc_values >= 40) / n_total * 100
        
        # Add text annotation
        ax6.text(0.95, 0.95, f'Good (<10%): {good_frac:.0f}%\nAcceptable (10-20%): {acceptable_frac:.0f}%\nWarning (20-40%): {warning_frac:.0f}%\nPoor (>40%): {poor_frac:.0f}%',
                 transform=ax6.transAxes, verticalalignment='top', horizontalalignment='right', fontsize=7,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Add threshold lines
        ax6.axvline(10, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
        ax6.axvline(20, color='yellowgreen', linestyle='--', linewidth=1.5, alpha=0.7)
        ax6.axvline(40, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
    ax6.set_xlabel('Truncation Fraction (%)')
    ax6.set_ylabel('Count')
    ax6.set_title('Under-segmentation Indicator')
    
    # 7. Empty panels at row 2 (solidity and SA/V moved to top row)
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.axis('off')
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.axis('off')
    # 8. Info panel at gs[2, 2]
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    ax9.text(0.5, 0.5, 'Shape Metrics\n\nSphericity & Solidity detect\nover-segmentation and noise.\n\nLower values indicate\nfragmented or rough\nboundaries.', 
             transform=ax9.transAxes, ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 10. Interpretation Guide (spans bottom row)
    ax_guide = fig.add_subplot(gs[3, :])
    ax_guide.axis('off')
    
    guide_text = """
    EXTENDED METRICS INTERPRETATION GUIDE
    ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

    SHAPE METRICS (Over-segmentation Detection)
    ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    Solidity: V/V_convex. Exc:≥0.85, Acc:0.75-<0.85, Poor:<0.75
    SA/V Ratio: Sphere min~4.84. Excellent:≤8, Poor:>8
    Sphericity: 1.0=sphere. Exc:>0.6, Poor:≤0.6

    INTENSITY PROFILE METRICS (Boundary Quality)
    ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    Profile Sharpness: Higher = cleaner edge.  Tail Fraction: >40% = OVER-SEG.  Truncation Fraction: >40% = UNDER-SEG.

    ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
    NOTE: Low sphericity/solidity + high SA/V ratio strongly indicates over-segmentation or noise contamination.
    """
    
    ax_guide.text(0.02, 0.98, guide_text, transform=ax_guide.transAxes, fontsize=9,
                  verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='gray'))
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Extended metrics plot saved to: {output_path}")
    
    return fig


def plot_reproducibility_summary(
    result: ReproducibilityResult,
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> plt.Figure:
    """
    Generate visualization of reproducibility comparison results.
    
    Parameters
    ----------
    result : ReproducibilityResult
        Results from compute_boundary_reproducibility().
    output_path : Path, optional
        If provided, save figure to this path.
    figsize : tuple
        Figure size in inches.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle('Boundary Reproducibility Analysis', fontsize=14, fontweight='bold')
    
    # 1. Hausdorff distance distribution
    ax1 = axes[0]
    ax1.hist(result.hausdorff_distance, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(result.mean_hausdorff, color='green', linestyle='-', linewidth=2,
                label=f'Mean: {result.mean_hausdorff:.2f}')
    ax1.set_xlabel('Hausdorff Distance (voxels)')
    ax1.set_ylabel('Count')
    ax1.set_title('Boundary Deviation')
    ax1.legend(loc='upper right')
    
    # 2. Surface Dice distribution
    ax2 = axes[1]
    ax2.hist(result.surface_dice, bins=30, edgecolor='black', alpha=0.7, color='coral')
    ax2.axvline(result.mean_surface_dice, color='green', linestyle='-', linewidth=2,
                label=f'Mean: {result.mean_surface_dice:.3f}')
    ax2.set_xlabel('Surface Dice')
    ax2.set_ylabel('Count')
    ax2.set_title('Boundary Overlap')
    ax2.legend(loc='upper right')
    
    # 3. Summary text
    ax3 = axes[2]
    ax3.axis('off')
    
    summary_text = f"""
    REPRODUCIBILITY SUMMARY
    ══════════════════════════════════════
    
    Mean Hausdorff Distance:  {result.mean_hausdorff:.3f} voxels
    Mean Surface Dice:        {result.mean_surface_dice:.3f}
    
    Matched Objects:          {result.matched_objects}
    Unmatched (Mask 1):       {result.unmatched_mask1}
    Unmatched (Mask 2):       {result.unmatched_mask2}
    
    ══════════════════════════════════════
    
    INTERPRETATION
    ──────────────────────────────────────
    Lower Hausdorff = more stable boundaries
    Higher Surface Dice = better overlap
    """
    
    ax3.text(0.05, 0.95, summary_text, transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Reproducibility plot saved to: {output_path}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Compute gradient-based boundary alignment metric for 3D segmentation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Single file processing
    python boundary_alignment_metric.py \\
        --image "path/to/image.tif" \\
        --mask "path/to/mask.tif"

    # Batch process folders (auto-matches {name}.tif to {name}_cp_masks.tif)
    python boundary_alignment_metric.py \\
        --image-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainpreprocessedBROffsetCorrected_AttenuationCorrected_Denoised_Crop" \\
        --mask-dir "C:\\Users\\derek\\OneDrive\\Desktop\\BFS_data\\code_figs\\data_fig2\\3500008052_20251205_Nikon1_3.1_5.1_mainsegmentedBROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
    
    # With anisotropic voxel spacing (Z=2um, Y=X=0.5um)
    python boundary_alignment_metric.py \\
        --image-dir "path/to/images" \\
        --mask-dir "path/to/masks" \\
        --spacing 2.0 0.5 0.5
    
    # Run extended analysis (curvature + intensity profiles)
    python boundary_alignment_metric.py \\
        --image-dir "path/to/images" \\
        --mask-dir "path/to/masks" \\
        --extended
    
    # Compare two segmentation runs for reproducibility
    python boundary_alignment_metric.py \\
        --mask "segmentation_run1.tif" \\
        --mask2 "segmentation_run2.tif" \\
        --compare-mode
        """,
    )
    
    # Input modes (mutually exclusive groups)
    single_group = parser.add_argument_group('Single file mode')
    single_group.add_argument(
        "--image", "-i",
        type=Path,
        default=None,
        help="Path to 3D intensity image (TIFF).",
    )
    single_group.add_argument(
        "--mask", "-m",
        type=Path,
        default=None,
        help="Path to 3D label mask (TIFF). Background=0, objects=1,2,3,...",
    )
    
    batch_group = parser.add_argument_group('Batch mode')
    batch_group.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Directory containing 3D intensity images (TIFF).",
    )
    batch_group.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="Directory containing 3D label masks (TIFF).",
    )
    batch_group.add_argument(
        "--mask-suffix",
        type=str,
        default="_cp_masks",
        help="Suffix added to image name to form mask name (default: _cp_masks).",
    )
    
    compare_group = parser.add_argument_group('Compare mode')
    compare_group.add_argument(
        "--mask2",
        type=Path,
        default=None,
        help="Second mask for reproducibility comparison.",
    )
    compare_group.add_argument(
        "--compare-mode",
        action="store_true",
        help="Enable reproducibility comparison mode.",
    )
    
    # Common options
    parser.add_argument(
        "--spacing", "-s",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        metavar=("Z", "Y", "X"),
        help="Voxel anisotropy ratio in Z Y X order for gradient computation. "
             "E.g., for 1um z-slices and 0.160um xy pixels, use 6.15 1.0 1.0 "
             "(ratio = z_um/xy_um = 1.0/0.160 ≈ 6.15). Default: 1.0 1.0 1.0.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Path to save per-object results as CSV.",
    )
    parser.add_argument(
        "--min-boundary",
        type=int,
        default=10,
        help="Minimum boundary voxels to include object (default: 10).",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Compute extended metrics (curvature, intensity profiles).",
    )
    parser.add_argument(
        "--gradient-method",
        type=str,
        choices=["sobel", "meijering", "frangi", "log"],
        default="sobel",
        help="Edge detection method: sobel (step edges), meijering (membrane/ridge), "
             "frangi (tubular/vessel), log (Laplacian of Gaussian). Default: sobel.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU acceleration (requires CuPy: pip install cupy-cuda12x).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate visualization plots.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Directory to save plots (default: same as output CSV or current dir).",
    )
    parser.add_argument(
        "--z-slice",
        type=int,
        default=None,
        help="Specific Z-slice for overlay visualization (default: auto-select).",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=5,
        help="Number of best/worst examples to show (default: 5).",
    )
    parser.add_argument(
        "--save-individual-panels",
        action="store_true",
        help="Save individual panels for each object ranked worst to best.",
    )
    parser.add_argument(
        "--save-score-map",
        action="store_true",
        help="Save 3D TIFF with label IDs replaced by alignment scores for visualization.",
    )
    parser.add_argument(
        "--z-um-per-slice",
        type=float,
        default=1.0,
        help="Physical distance (um) between z-slices for Z-depth analysis. "
             "Default: 1.0 (z-slice index = depth in um). "
             "Note: This is separate from --spacing which is used for gradient anisotropy.",
    )
    parser.add_argument(
        "--normalization-region",
        type=str,
        choices=["all", "masked", "dilated"],
        default="dilated",
        help="Region for gradient normalization to compute alignment score. "
             "'all': mean over all voxels (original behavior, biased by volume fraction). "
             "'masked': mean within object masks only. "
             "'dilated': mean within dilated mask region (recommended, removes background bias). "
             "Default: dilated.",
    )
    parser.add_argument(
        "--gradient-dtype",
        choices=["float64", "float32"],
        default="float64",
        help="Float precision of the gradient/ridge filter. float64 (default) reproduces "
             "earlier results; float32 halves memory and is ~3x faster for GPU Meijering.",
    )
    parser.add_argument(
        "--panel-jobs",
        type=int,
        default=-1,
        help="Worker processes for --save-individual-panels (-1 = all CPUs, 1 = serial).",
    )
    parser.add_argument(
        "--normal-offset",
        action="store_true",
        help="Also compute contrast-independent boundary localisation along surface "
             "normals (no_* columns: offset to nearest edge in um, ridge fraction, "
             "resolvable fraction, implied IoU ceiling).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed numpy's RNG (intensity-profile rays are randomly sampled). "
             "Default: unseeded, as before.",
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=None,
        help="Path to a reference run's per-object CSV. If provided, y-axis (and "
             "relevant x-axis) limits from this run are applied to all plots so "
             "raw vs denoised runs share identical scaling.",
    )
    
    args = parser.parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
    
    # Validate reference CSV if provided and compute plot limits once
    plot_limits: Optional[PlotLimits] = None
    if args.reference_csv is not None:
        if not args.reference_csv.exists():
            raise FileNotFoundError(
                f"Reference CSV not found: {args.reference_csv}\n"
                "Alignment CSVs are saved in a '*_plots' folder (e.g. "
                "'..._3d_flows_plots'), not inside the mask directory."
            )
        if not args.reference_csv.is_file():
            raise ValueError(
                f"Reference CSV is not a file: {args.reference_csv}"
            )
        plot_limits = compute_plot_limits_from_reference_csv(
            args.reference_csv,
            padding_fraction=0.05,
            z_um_per_slice=args.z_um_per_slice,
        )
        if plot_limits is not None:
            print(f"Using y/x-axis limits from reference: {args.reference_csv}")
        else:
            print(
                f"Warning: Could not load limits from {args.reference_csv}, "
                "using auto-scaling."
            )
    
    # Initialize GPU mode if requested
    if args.gpu:
        if set_gpu_mode(True):
            print("GPU acceleration enabled")
        else:
            print("GPU acceleration not available, falling back to CPU")
            args.gpu = False
    
    # Determine mode and validate inputs
    if args.compare_mode:
        # Compare mode: compare two segmentations
        if not args.mask or not args.mask2:
            parser.error("Compare mode requires --mask and --mask2")
        if not args.mask.exists():
            raise FileNotFoundError(f"Mask file not found: {args.mask}")
        if not args.mask2.exists():
            raise FileNotFoundError(f"Mask2 file not found: {args.mask2}")
        
        print(f"Loading mask 1: {args.mask}")
        mask1 = load_image(args.mask).astype(np.int32)
        print(f"  Shape: {mask1.shape}, Labels: {np.unique(mask1).size - 1}")
        
        print(f"Loading mask 2: {args.mask2}")
        mask2 = load_image(args.mask2).astype(np.int32)
        print(f"  Shape: {mask2.shape}, Labels: {np.unique(mask2).size - 1}")
        
        if mask1.shape != mask2.shape:
            raise ValueError(f"Shape mismatch: mask1 {mask1.shape} vs mask2 {mask2.shape}")
        
        print("\nComputing boundary reproducibility...")
        result = compute_boundary_reproducibility(
            mask1,
            mask2,
            use_gpu=args.gpu,
            spacing=tuple(args.spacing),
        )
        print(result.summary())
        
        # Save CSV if requested
        if args.output:
            df = result.to_dataframe()
            df.to_csv(args.output, index=False)
            print(f"\nReproducibility results saved to: {args.output}")
            summary_path = args.output.with_name(f"{args.output.stem}_compare_summary.txt")
            summary_path.write_text(result.summary(), encoding="utf-8")
            print(f"Compare summary saved to: {summary_path}")
        
        # Generate plots if requested
        if args.plot:
            plot_dir = args.plot_dir or (args.output.parent if args.output else Path("."))
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_reproducibility_summary(result, output_path=plot_dir / "reproducibility_summary.png")
            plt.close('all')
        
    elif args.image_dir and args.mask_dir:
        # Batch mode: process all matched pairs in directories
        if not args.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
        if not args.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {args.mask_dir}")
        
        # Match files
        pairs = match_images_to_masks(args.image_dir, args.mask_dir, args.mask_suffix)
        
        if not pairs:
            print("No image-mask pairs found!")
            return
        
        # Auto-generate output paths based on mask folder name if not specified
        mask_dir_name = args.mask_dir.name
        
        # Determine plot directory first (so CSV can go in same parent)
        plot_dir = None
        if args.plot:
            if args.plot_dir:
                plot_dir = args.plot_dir
            else:
                # Auto-generate plot directory based on mask folder name
                plot_dir = Path(f"{mask_dir_name}_plots")
            plot_dir.mkdir(parents=True, exist_ok=True)
            print(f"Plots will be saved to: {plot_dir}")
        
        # Process each pair and save individual CSVs with per-file naming
        # CSV naming: {prefix_up_to_channel}_alignment_results.csv
        all_results = []
        saved_csvs = []
        
        for image_path, mask_path in pairs:
            try:
                result = process_single_pair(
                    image_path=image_path,
                    mask_path=mask_path,
                    spacing=tuple(args.spacing),
                    min_boundary=args.min_boundary,
                    extended=args.extended,
                    use_gpu=args.gpu,
                    plot=args.plot,
                    plot_dir=plot_dir,
                    z_slice=args.z_slice,
                    n_examples=args.n_examples,
                    gradient_method=args.gradient_method,
                    save_panels=args.save_individual_panels,
                    save_score_map_flag=args.save_score_map,
                    z_um_per_slice=args.z_um_per_slice,
                    normalization_region=args.normalization_region,
                    plot_limits=plot_limits,
                    gradient_dtype=np.dtype(args.gradient_dtype),
                    panel_jobs=args.panel_jobs,
                    normal_offset=args.normal_offset,
                )
                all_results.append(result)
                
                # Save individual CSV for this file
                # Extract prefix up to channel from mask filename
                file_prefix = extract_filename_prefix_with_channel(mask_path.name)
                if args.output is None:
                    if plot_dir:
                        csv_path = plot_dir / f"{file_prefix}_alignment_results.csv"
                    else:
                        csv_path = Path(f"{file_prefix}_alignment_results.csv")
                else:
                    # If user specified output, append file prefix
                    csv_path = args.output.parent / f"{file_prefix}_alignment_results.csv"
                
                df = result.to_dataframe()
                df.to_csv(csv_path, index=False)
                saved_csvs.append(csv_path)
                print(f"  Saved: {csv_path}")
                
            except Exception as e:
                print(f"Error processing {image_path.name}: {e}")
                continue
            finally:
                plt.close('all')  # Free memory
        
        # Summary
        if all_results:
            print(f"\n{'='*60}")
            print(f"Files processed: {len(all_results)}")
            print(f"CSVs saved: {len(saved_csvs)}")
            for csv_path in saved_csvs:
                print(f"  - {csv_path}")
            total_objects = sum(len(r.label_ids) for r in all_results)
            print(f"Total objects analyzed: {total_objects}")
            
            # Print aggregate statistics across all results
            all_scores = np.concatenate([r.alignment_score for r in all_results])
            all_pctls = np.concatenate([r.percentile_rank for r in all_results])
            print(f"\nAGGREGATE STATISTICS ACROSS ALL FILES:")
            print(f"  Mean Alignment Score: {np.mean(all_scores):.3f} ± {np.std(all_scores):.3f}")
            print(f"  Mean Percentile Rank: {np.mean(all_pctls):.1f}% ± {np.std(all_pctls):.1f}%")
        
        if args.plot and plot_dir:
            print(f"\nAll plots saved to: {plot_dir}")
    
    elif args.image and args.mask:
        # Single file mode
        if not args.image.exists():
            raise FileNotFoundError(f"Image file not found: {args.image}")
        if not args.mask.exists():
            raise FileNotFoundError(f"Mask file not found: {args.mask}")
        
        # Auto-generate output path based on mask filename if not specified
        mask_stem = args.mask.stem
        
        # Extract filename prefix up to and including channel index
        # e.g., '3500008201_20251202_Nikon1_3.1_5.1_S1_C1' from full filename
        file_prefix = extract_filename_prefix_with_channel(args.mask.name)
        
        # Determine plot directory first (so CSV can go in same parent)
        plot_dir = None
        if args.plot:
            if args.plot_dir:
                plot_dir = args.plot_dir
            else:
                # Auto-generate plot directory based on mask filename
                plot_dir = Path(f"{mask_stem}_plots")
            plot_dir.mkdir(parents=True, exist_ok=True)
            print(f"Plots will be saved to: {plot_dir}")
        
        # Set CSV output path with filename prefix including channel
        # e.g., '3500008201_20251202_Nikon1_3.1_5.1_S1_C1_alignment_results.csv'
        if args.output is None:
            if plot_dir:
                auto_output = plot_dir / f"{file_prefix}_alignment_results.csv"
            else:
                auto_output = Path(f"{file_prefix}_alignment_results.csv")
            print(f"Auto-generated output path: {auto_output}")
        else:
            auto_output = args.output
        
        result = process_single_pair(
            image_path=args.image,
            mask_path=args.mask,
            spacing=tuple(args.spacing),
            min_boundary=args.min_boundary,
            extended=args.extended,
            use_gpu=args.gpu,
            plot=args.plot,
            plot_dir=plot_dir,
            z_slice=args.z_slice,
            n_examples=args.n_examples,
            gradient_method=args.gradient_method,
            save_panels=args.save_individual_panels,
            save_score_map_flag=args.save_score_map,
            z_um_per_slice=args.z_um_per_slice,
            normalization_region=args.normalization_region,
            plot_limits=plot_limits,
            gradient_dtype=np.dtype(args.gradient_dtype),
            panel_jobs=args.panel_jobs,
            normal_offset=args.normal_offset,
        )
        
        # Save CSV results (always save with auto-generated name if not specified)
        df = result.to_dataframe()
        df.to_csv(auto_output, index=False)
        print(f"\nPer-object results saved to: {auto_output}")
        
        if args.plot and plot_dir:
            print(f"\nAll plots saved to: {plot_dir}")
        
        plt.close('all')
    
    else:
        parser.error("Must specify either --image/--mask, --image-dir/--mask-dir, or --mask/--mask2 with --compare-mode")


if __name__ == "__main__":
    main()
