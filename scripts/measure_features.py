#!/usr/bin/env python
"""
GPU-centric, memory-aware multi-channel 3D measurements for Cellpose masks.

Highlights
----------
- Raw intensities are **not normalized by default** (`--norm none`).
- Works with single ND2/CZI/OME-TIFF files or folders of TIFF stacks (raw and/or masks).
- Preserves mask labels exactly (e.g., track IDs). Internally builds a sequential view for fast reducers.
- Streams results to CSV with minimal RAM/VRAM; shows a tqdm progress bar.
- **Metric gating**: only allocates GPU buffers required by requested `--gpu-metrics`
  (no Z/Y/X coords unless `centroid`/`bbox`; no `sums2` unless `int_std`; no min/max unless requested).
- **GPU concurrency cap** via `--gpu-slots` (independent of CPU `--workers`).
- Optional `--free-gpu-between-tp` to return memory to the driver between timepoints.

Supported inputs
----------------
Raw:
  * Single file: ND2 / CZI / OME-TIFF (select T and C via BioImage axes).
  * Directory of TIFFs:
      - **OME-TIFF files**: BioImage selects C axis within the file.
      - **Plain TIFF stacks**: use `--raw-pattern` with `{t}` and optionally `{c}`.
        If `{c}` is omitted, the set is assumed **single-channel**; extra requested channels are ignored.

Masks:
  * Directory (TIFF/OME-TIFF), with `--mask-pattern` using `{t}` (or a glob).
  * Mask arrays may arrive as (Z,Y,X) or (1,1,Z,Y,X). Leading singleton dims are auto-squeezed.

GPU metrics (choose with `--gpu-metrics`)
-----------------------------------------
- `voxels`     → `gpu_voxels`
- `int_mean`   → `gpu_int_mean`
- `int_std`    → `gpu_int_std`
- `min`        → `gpu_int_min`
- `max`        → `gpu_int_max`
- `centroid`   → `gpu_centroid_{z,y,x}` (intensity-weighted)
- `bbox`       → `gpu_bbox_{z,y,x}{min,max}`

Examples
--------
1) **Plain TIFF stacks** (single-channel raw & mask folders):

    python measure_features.py ^
      --raw "D:/Nikon_TrackingDemo/raw" ^
      --raw-pattern "3500006851_B4_P1_C2_T{t:03d}.tif" ^
      --masks "D:/Nikon_TrackingDemo/.../3500006851_B4_P1" ^
      --mask-pattern "3500006851_B4_P1_C2_T{t:03d}_tracked.tif" ^
      --channels 0 ^
      --t-start 1 --t-stop 800 ^
      --gpu auto --require-gpu ^
      --gpu-metrics voxels,int_mean ^
      --workers 4 --gpu-slots 1 --channels-threads 1 ^
      --norm none --free-gpu-between-tp ^
      --out "D:/Nikon_TrackingDemo/features_gpu.csv"

2) **Single ND2 raw** with TIFF masks (two channels from ND2):

    python measure_features.py \
      --raw "/data/exp.nd2" \
      --masks "/data/masks" \
      --mask-pattern "mask_T{t:03d}.tif" \
      --channels 0,1 \
      --t-start 0 --t-stop 300 \
      --gpu auto --gpu-metrics voxels,int_mean,centroid \
      --workers 6 --gpu-slots 2 \
      --norm none \
      --out "/data/features.csv"

Install
-------
  # bfs2 already depends on bioio, bioio-nd2 and bioio-ome-tiff (TIFF, ND2, OME-TIFF).
  # A single .czi passed as --raw is read through BioImage, which needs the
  # opt-in, GPL-3.0 bioio-czi plugin (the `czi` extra; see docs/installation.md,
  # "Optional: Zeiss CZI plugin support"). TIFF and ND2 input do not need it.
  uv pip install tqdm psutil
  uv pip install "bioio-czi>=2.6"   # only for a single-file .czi --raw
  # GPU (CUDA 13.x — driver R580+ required):
  pip install cupy-cuda13x>=14.0.0

Example:

python measure_features.py --raw "D:/Nikon_TrackingDemo/raw" --raw-pattern "3500006851_B4_P1_C2_T{t:03d}.tif" --masks "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_v18_Rerun_tracked/3500006851_B4_P1" --mask-pattern "3500006851_B4_P1_C2_T{t:03d}_tracked.tif" --channels 0 --t-start 1 --t-stop 800 --gpu auto --require-gpu --gpu-metrics voxels,int_mean --voxel-xy-um 0.16 --voxel-z-um 0.5 --workers 8 --gpu-slots 4 --prefetch=16 --channels-threads 1 --norm none --out "D:/Nikon_TrackingDemo/features_gpu_um3_sorted_w8_g4_p16.csv"
"""

from __future__ import annotations

import os

# Prevent numpy from using multiple threads (we use multiprocessing instead)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse

from bfs2.features import run_feature_extraction


def main():
    """Parse command-line arguments and run feature extraction."""
    ap = argparse.ArgumentParser(
        description="GPU-centric async 3D measurements with memory-aware scheduling."
    )

    # Input/output paths
    ap.add_argument(
        "--raw",
        required=True,
        help="Path to raw image (single ND2/CZI/OME-TIFF) or directory"
    )
    ap.add_argument(
        "--raw-pattern",
        default=None,
        help="If --raw is a directory, filename pattern with {t} and optional {c}"
    )
    ap.add_argument(
        "--masks",
        required=True,
        help="Directory of mask files"
    )
    ap.add_argument(
        "--mask-pattern",
        required=True,
        help="Mask filename pattern with {t} (or a glob)"
    )
    ap.add_argument(
        "--channels",
        type=str,
        required=True,
        help="'0' or '0,1,3' or '0-2,5'"
    )
    ap.add_argument(
        "--out",
        default="features.csv",
        help="Output CSV file path"
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="Append to existing CSV instead of overwriting"
    )

    # Timepoint range
    ap.add_argument(
        "--t-start",
        type=int,
        default=0,
        help="First timepoint to process (inclusive)"
    )
    ap.add_argument(
        "--t-stop",
        type=int,
        default=None,
        help="Last timepoint to process (inclusive, None = auto-detect)"
    )

    # Normalization
    ap.add_argument(
        "--norm",
        choices=["none", "percentile", "minmax"],
        default="none",
        help="Intensity normalization mode"
    )
    ap.add_argument(
        "--p-low",
        type=float,
        default=1.0,
        help="Low percentile for 'percentile' normalization"
    )
    ap.add_argument(
        "--p-high",
        type=float,
        default=99.0,
        help="High percentile for 'percentile' normalization"
    )

    # GPU settings
    ap.add_argument(
        "--gpu",
        choices=["auto", "off"],
        default="auto",
        help="GPU usage mode"
    )
    ap.add_argument(
        "--require-gpu",
        action="store_true",
        help="Exit if GPU is not available"
    )
    ap.add_argument(
        "--gpu-metrics",
        type=str,
        default="voxels,int_mean",
        help="Comma list: voxels,int_mean,int_std,min,max,centroid,bbox"
    )
    ap.add_argument(
        "--gpu-slots",
        type=int,
        default=1,
        help="Cap concurrent timepoints using the GPU"
    )
    ap.add_argument(
        "--free-gpu-between-tp",
        action="store_true",
        help="Free GPU memory between timepoints"
    )

    # Parallelism
    ap.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 8) // 2),
        help="Number of parallel worker processes"
    )
    ap.add_argument(
        "--channels-threads",
        type=int,
        default=1,
        help="Threads per process for parallel channel loading"
    )
    ap.add_argument(
        "--prefetch",
        type=int,
        default=None,
        help="Max in-flight tasks (overrides memory-based calculation)"
    )

    # Memory management
    ap.add_argument(
        "--mem-budget-gb",
        type=float,
        default=None,
        help="RAM budget in GB (overrides auto-detection)"
    )

    # Physical calibration
    ap.add_argument(
        "--voxel-xy-um",
        type=float,
        default=0.16,
        help="XY pixel size in micrometers (default: 0.16 for 40x)"
    )
    ap.add_argument(
        "--voxel-z-um",
        type=float,
        default=0.5,
        help="Z step size in micrometers (default: 0.5 for 40x)"
    )

    args = ap.parse_args()

    # Run feature extraction
    run_feature_extraction(args)


if __name__ == "__main__":
    main()
