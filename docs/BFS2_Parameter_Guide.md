# BFS2 Parameter Guide
## Comprehensive Reference for Image Processing Parameters

**Version:** 2.1.0
**Last Updated:** 2026-03-08
**Author:** Derek Thirstrup

---

## Table of Contents

1. [Introduction & Quick Start](#1-introduction-quick-start)
2. [Load Data & Input Parameters](#2-load-data-input-parameters)
3. [Test Cropping Parameters](#3-test-cropping-parameters)
4. [Black Reference Subtraction](#4-black-reference-subtraction)
5. [Z-Attenuation & Photobleaching Correction](#5-z-attenuation-photobleaching-correction)
6. [Cellpose 3 Denoising](#6-cellpose-3-denoising)
7. [Segmentation Parameters](#7-segmentation-parameters)
8. [Tracking Parameters](#8-tracking-parameters)
9. [Feature Extraction Parameters](#9-feature-extraction-parameters)
10. [Postprocessing Parameters](#10-postprocessing-parameters)
11. [Parameter Tuning Guide](#11-parameter-tuning-guide)
12. [Common Issues & Solutions](#12-common-issues-solutions)
13. [Appendices](#13-appendices)

---

## 1. Introduction & Quick Start

### 1.1 Overview

BFS2 (Bioimage Feature Suite 2) is a comprehensive pipeline for processing 3D+time microscopy data, performing segmentation, tracking, and feature extraction. The pipeline consists of several sequential stages:

```
Raw Data
    ↓
[Load Data] ← Channel selection, scene/timepoint filtering
    ↓
[Test Cropping] ← OPTIONAL: Crop for faster testing
    ↓
[Black Reference] ← OPTIONAL: Camera fixed pattern noise removal
    ↓
[Z-Attenuation] ← OPTIONAL: Depth-dependent signal correction
    ↓
[Denoising] ← OPTIONAL: CP3 deep learning denoising
    ↓
[Segmentation] ← Cellpose 4 instance segmentation
    ↓
[Tracking] ← Frame-to-frame cell tracking
    ↓
[Features] ← Morphology, intensity, texture measurements
    ↓
[Visualization] ← Napari viewer, plots, exports
```

### 1.2 Parameter Organization

Parameters are organized by processing stage and saved to `processing_parameters.csv` in your project root. This CSV serves as a **persistent configuration file** that can be version-controlled and shared across runs.

### 1.3 Most Important Parameters to Tune

**For impatient users**, here are the top 10 parameters that have the biggest impact:

| Parameter | Stage | Importance | Typical Range |
|-----------|-------|------------|---------------|
| `crop_enabled` & `crop_percentage` | Load Data | High | 20-50% for testing |
| `nuclei_channel_index` & `cyto_channel_index` | Load Data | High | Match your channels |
| `anisotropy_ratio` | Segment | Critical | 1.5-5.0 (measure this!) |
| `voxel_size_xy_um` & `voxel_size_z_um` | Load Data | Critical | Critical for features |
| `seg_nuclei_flow_threshold` | Segment | High | 0.2-0.6 (tune for quality) |
| `seg_nuclei_cellprob_threshold` | Segment | High | -4 to 2 (tune for quality) |
| `blackref_enabled` | Preprocessing | Medium | True if camera noise visible |
| `zatt_enabled` & `zatt_time_model` | Preprocessing | Medium | True for deep/long imaging |
| `track_search_radius` | Track | High | auto or scale with cell speed |
| `seg_roi_enable` | Segment | High | True for embryos/organoids |

### 1.4 How to Read This Guide

**Parameter format:**
- **Parameter name** (`csv_key_name`)
- **Default:** The recommended starting value
- **Range:** Valid or typical range of values
- **Purpose:** What this parameter does
- **When to adjust:** Situations requiring tuning
- **Example:** Practical use case

**Conventions:**
- `True`/`False` = Boolean values (checkboxes in UI)
- Integer = Whole numbers (workers, sizes)
- Float = Decimal numbers (thresholds, percentiles)
- String = Text values (paths, modes)

> **Note:** Parameter names in this guide match the CSV keys used in `processing_parameters.csv` and the Streamlit UI. The Python API uses slightly different names via typed dataclasses in `bfs2/config/parameter_schema.py`.

---

## 2. Load Data & Input Parameters

### 2.1 Input Path Specification

#### `raw` (str)
- **Default:** `""`
- **Purpose:** Path to raw image file or directory
- **Supported formats:**
  - **ND2** (Nikon NIS-Elements)
  - **CZI** (Zeiss)
  - **OME-TIFF** (Open Microscopy Environment)
  - **Multi-page TIFF**
  - **S3 URLs** (e.g., `s3://bucket/path/to/file.nd2`)
- **Examples:**
  - Local file: `C:/Data/embryo_timelapse.nd2`
  - Network path: `\\server\microscopy\sample01.czi`
  - S3 bucket: `s3://imaging-data/2024/experiment01.nd2`

#### `project_root` (str)
- **Default:** `project/` (in current working directory)
- **Purpose:** Root directory for all outputs
- **Structure created:**
  ```
  project_root/
  ├── Raw/                     # Raw data copy
  ├── BlackRefSubtracted/      # BR-corrected (if enabled)
  ├── Raw_Denoised/            # Denoised only
  ├── segment/                 # Segmentation masks
  ├── TRACK/                   # Tracking results
  ├── features/                # Feature tables
  ├── QC_Diagnostics/          # Quality control outputs
  └── logs/                    # Processing logs
  ```

### 2.2 Scene & Timepoint Selection

#### `scene` (str)
- **Default:** `""` (all scenes)
- **Purpose:** Select specific scene(s) from multi-scene acquisitions
- **Options:**
  - `""` or `"all"` - Process all scenes
  - `"0"` - First scene (0-indexed)
  - `"SceneName"` - Scene by name
  - `"0-2"` - Scene range (0, 1, 2)
- **Example:** Multi-position timelapse with 6 positions → `scene="0"` to test position 1

#### `tp_range` (str)
- **Default:** `""` (all timepoints)
- **Purpose:** Select timepoint range for processing
- **Options:**
  - `""` - All timepoints
  - `"1-10"` - First 10 timepoints (1-indexed, inclusive)
  - `"5"` - Single timepoint (frame 5)
- **Indexing:** **1-based** (1 = first timepoint, 120 = last for a 120-frame dataset)
- **When to use:**
  - Testing: `"1-5"` (process first 5 frames quickly)
  - Specific interval: `"100-200"` (frames 100-200 inclusive)
  - Production: `""` (all frames)

### 2.3 Channel Specification

#### `nuclei_channel_index` (int)
- **Default:** `0`
- **Range:** 0-10
- **Purpose:** Channel index for nuclear stain (DAPI, Hoechst, H2B-mCherry, etc.)
- **Important:** 0-indexed! First channel = 0, second = 1, etc.
- **Used in:** Segmentation (required), tracking, features

#### `cyto_channel_index` (int)
- **Default:** `1`
- **Range:** 0-10
- **Purpose:** Channel index for cytoplasm marker (GFP, mCherry, etc.)
- **Used in:** Cytoplasm segmentation (optional), features

**Example channel configurations:**
| Experiment | Nuclei Index | Cyto Index | Notes |
|------------|--------------|------------|-------|
| DAPI + GFP | 0 | 1 | Standard 2-channel |
| Hoechst + mCherry + BF | 0 | 1 | Ignore brightfield (ch 2) |
| H2B-GFP only | 0 | 0 | Single channel (both same) |

### 2.4 Pixel Size Calibration

#### `voxel_size_xy_um` (float)
- **Default:** Auto-detected from metadata
- **Range:** 0.1-5.0 µm (typical)
- **Purpose:** XY pixel size in microns
- **Critical for:** Accurate volume, area, distance measurements
- **How to find:** Microscope metadata or calibration standard

#### `voxel_size_z_um` (float)
- **Default:** Auto-detected from metadata
- **Range:** 0.5-10.0 µm (typical)
- **Purpose:** Z-step size in microns
- **Critical for:** 3D measurements, anisotropy calculation

#### `anisotropy_ratio` (float)
- **Default:** `voxel_size_z_um / voxel_size_xy_um`
- **Range:** 1.0-10.0 (typical: 1.5-5.0)
- **Purpose:** Z/XY scaling ratio for Cellpose
- **Formula:** `anisotropy_ratio = Z_step / XY_pixel`
- **Example:** 0.5 µm XY, 2.0 µm Z → anisotropy = 4.0
- **Impact:** Incorrect anisotropy → distorted segmentation!

### 2.5 Worker Configuration

#### `io_workers` (int)
- **Default:** `8`
- **Range:** 1-32
- **Purpose:** I/O workers for downloads/file operations

#### `cpu_workers` (int)
- **Default:** `4`
- **Range:** 1-16
- **Purpose:** CPU workers for black reference/z-attenuation processing

#### `gpu_workers` (int)
- **Default:** `2`
- **Range:** 1-8
- **Purpose:** GPU workers for denoising
- **Note:** Each GPU worker uses significant VRAM

#### `denoise_save_raw` (bool)
- **Default:** `True`
- **Purpose:** Save raw image data to `project/Raw` before preprocessing
- **When to disable:** Storage-limited, re-processing previously saved data

---

## 3. Test Cropping Parameters

**NEW FEATURE** (v2.0): Speed up testing by cropping to a small ROI.

### 3.1 Overview

Test cropping uses GPU-accelerated bounding box detection to find cell-containing regions, then crops to a percentage of that ROI. This dramatically reduces processing time for testing workflows.

**Performance gains:**
- **Tall spheroid** (2048×2048×300, 20% XY crop):
  - Original: 1.26 GB, 3 min segmentation
  - Cropped: 10 MB, ~15 sec segmentation
  - **125× smaller, 12× faster**

- **Flat sample** (2048×2048×30, 20% all-dims crop):
  - Original: 126 MB, 3 min segmentation
  - Cropped: 240 KB, ~5 sec segmentation
  - **500× smaller, 36× faster**

### 3.2 Parameters

#### `crop_enabled` (bool)
- **Default:** `False`
- **Purpose:** Enable test cropping
- **When to use:**
  - Development/testing phase
  - Parameter tuning (iterate quickly)
  - Large datasets (>1 GB per timepoint)
- **When NOT to use:**
  - Final production runs
  - When you need full FOV measurements
  - Edge effects are important

#### `crop_percentage` (int)
- **Default:** `20`
- **Range:** 10-50%
- **Purpose:** Percentage of ROI to keep
- **Recommendations:**
  - **10%**: Fastest, minimal cells (quick tests)
  - **20%**: Good balance (default)
  - **30-50%**: More cells, still faster than full

#### `crop_xy_only` (bool)
- **Default:** `True`
- **Purpose:** Crop XY dimensions only, keep full Z-range
- **When to use `True` (default):**
  - **Tall z-stacks** (100+ planes)
  - Spheroids, organoids, embryos
  - Need full depth information
- **When to use `False`:**
  - Flat monolayers (<30 planes)
  - Don't need full Z-range for testing

#### `crop_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU acceleration for ROI detection during crop calculation
- **Keep `True`:** Much faster for large volumes

#### `crop_roi_channel` (int)
- **Default:** `0`
- **Purpose:** Which channel to use for ROI detection
- **Set to:** Channel with strongest signal (usually nuclear)

#### `crop_min_component_pct` (float)
- **Default:** `5.0`
- **Range:** 1.0-20.0
- **Purpose:** Minimum component size as percentage of image to consider as ROI
- **Lower:** Detect smaller tissue regions
- **Higher:** Ignore small debris

#### `crop_remove_zero_padding` (bool)
- **Default:** `False`
- **Purpose:** Remove zero-padded borders from the image
- **Set to `True`:** Images with artificial zero-padding (e.g., tiled acquisitions)

#### `crop_use_specific_timepoint` (bool)
- **Default:** `False`
- **Purpose:** Use a specific timepoint for ROI detection instead of first frame

#### `crop_timepoint` (int)
- **Default:** `0`
- **Purpose:** Which timepoint to use for ROI detection (if `crop_use_specific_timepoint=True`)

#### `crop_threshold_mode` (str)
- **Default:** `"Auto (robust)"`
- **Options:** `"Auto (robust)"` | `"Percentile"` | `"Manual"`
- **Purpose:** Method for thresholding during ROI detection
- **Auto (robust):** Automatic Otsu-like thresholding (recommended)
- **Percentile:** Use a percentile value (tune with `crop_threshold_percentile`)
- **Manual:** Fixed threshold value (tune with `crop_threshold_manual`)

#### `crop_threshold_percentile` (float)
- **Default:** `97.0`
- **Range:** 90.0-99.9
- **Purpose:** Percentile threshold (only when `crop_threshold_mode="Percentile"`)

#### `crop_threshold_manual` (float)
- **Default:** `150.0`
- **Purpose:** Manual intensity threshold (only when `crop_threshold_mode="Manual"`)

### 3.3 Crop Coordinates (calculated automatically)

After clicking "Calculate Crop Coordinates" in UI, these are auto-populated:

- `crop_z_min`, `crop_z_max`: Z-range of crop
- `crop_y_min`, `crop_y_max`: Y-range of crop
- `crop_x_min`, `crop_x_max`: X-range of crop

**Workflow:**
1. Enable crop, set percentage, choose XY-only mode
2. Click "Calculate Crop Coordinates"
3. System loads first timepoint, detects ROI, computes crop
4. Displays dimensions: `2048×2048×300 → 200×200×250`
5. All downstream steps automatically use cropped volumes

### 3.4 Output Folder Naming

Cropped outputs append `_Crop` suffix:
```
project_root/
├── Raw_Denoised/              # Full FOV
├── Raw_Denoised_Crop/         # Cropped (20%)
├── BlackRefSubtracted/        # Full FOV
├── BlackRefSubtracted_Crop/   # Cropped
├── segment/                   # Full FOV masks
└── segment_Crop/              # Cropped masks
```

**Advantage:** Full FOV and cropped outputs coexist (no overwriting).

### 3.5 Bandwidth Optimization for Remote Files

**NEW FEATURE** (v2.0): When reading ND2 files from remote URLs (S3, HTTPS), the `RemoteND2Reader` can use crop coordinates to minimize network I/O.

**How it works:**
- When crop coordinates exist in the dataset CSV, the reader uses them automatically
- **Z-dimension**: Only fetches Z-slices within `[z_min, z_max)` range - no data transfer for slices outside the crop
- **Y/X dimensions**: Crops after decode (still fetches full frames due to ND2 compression format)

**Bandwidth savings example:**
```
Full volume: 100 Z-slices × 2048×2048 × 2 bytes = 838 MB per timepoint
Cropped (Z[10:80], Y[400:1200], X[500:1400]):
  - Z savings: 70/100 = 70% of slices fetched (saves 30%)
  - Memory: 70 × 800 × 900 × 2 = 100 MB output array
```

**Usage in Python API:**
```python
from bfs2.io.remote_file_utils import RemoteND2Reader

reader = RemoteND2Reader("https://s3.../file.nd2")

# Without crop - fetches all Z slices
vol_full = reader.read_zstack(t=0, c=0, s=0)

# With crop - skips Z slices outside range
crop = (10, 80, 400, 1200, 500, 1400)  # z_min, z_max, y_min, y_max, x_min, x_max
vol_cropped = reader.read_zstack(t=0, c=0, s=0, crop=crop)
```

**Note:** X/Y cropping cannot reduce network bandwidth due to the ND2 format storing each Z-slice as a compressed chunk. The entire frame must be decompressed before spatial cropping can be applied.

---

## 4. Black Reference Subtraction

### 4.1 Overview

Black Reference (BR) subtraction removes **camera fixed pattern noise** - the unique pixel-wise offset pattern of each camera sensor. This pattern:
- Changes with detector aging
- Varies by channel (different cameras)
- Is stable over short term (days-weeks)
- Must be removed before gain corrections (z-attenuation)

**When BR subtraction is essential:**
- Deep tissue imaging (signal close to noise floor)
- Quantitative intensity measurements
- Before z-attenuation correction
- Aged cameras with visible hot pixels

**When BR can be skipped:**
- High SNR images (signal >> noise)
- No camera artifacts visible
- Old datasets without BR files
- Non-quantitative analysis

### 4.2 Core Parameters

#### `blackref_enabled` (bool)
- **Default:** `False`
- **Purpose:** Enable black reference subtraction
- **Set to `True` if:**
  - BR files were acquired (recommended workflow)
  - Fixed pattern noise visible in raw images
  - Using z-attenuation correction
  - Need quantitative intensity

#### `blackref_auto_detect` (bool)
- **Default:** `True`
- **Purpose:** Automatically find BR files by suffix pattern
- **How it works:**
  - Searches for files matching `*_BR*` pattern
  - Matches BR to raw files by channel index
  - Supports ND2, CZI, TIFF formats
- **Set to `False` for:** Manual BR file specification per channel

### 4.3 Auto-Detection Parameters

#### `blackref_nd2_pattern` (str)
- **Default:** `"*_BR*"`
- **Purpose:** Glob pattern for auto-detecting BR files
- **Examples:**
  - `"*_BR*"` - Any file with "_BR" substring
  - `"*_black*"` - Files with "_black"
  - `"BR_*.nd2"` - BR prefix pattern

#### `blackref_glob` (str)
- **Default:** `"*.tif*"`
- **Purpose:** Glob pattern for finding raw TIFF files to process
- **Examples:**
  - `"*.tif*"` - All TIFF files (including .tiff)
  - `"*_T*.tif"` - Only timepoint TIFFs
  - `"C0_*.tif"` - Specific channel

### 4.4 Manual Mode Parameters

When `blackref_auto_detect=False`, specify BR files per channel:

#### `blackref_manual_ch0` (str)
#### `blackref_manual_ch1` (str)
#### `blackref_manual_ch2` (str)
- **Default:** `""`
- **Purpose:** Path to BR file for channel C0, C1, C2
- **Example:**
  ```
  blackref_manual_ch0 = "C:/BR_files/DAPI_BR_2024-10-15.nd2"
  blackref_manual_ch1 = "C:/BR_files/GFP_BR_2024-10-15.nd2"
  ```

### 4.5 Processing Parameters

#### `blackref_workers` (int)
- **Default:** `8`
- **Range:** 1-32
- **Purpose:** Number of parallel workers for BR subtraction
- **Recommendations:**
  - Desktop: 4-8 (match CPU cores)
  - Server: 16-32
  - Memory-limited: Reduce to 2-4

#### `blackref_save_projections` (bool)
- **Default:** `True`
- **Purpose:** Save median-projected BR images for QC
- **Output:** `QC_Diagnostics/BR_projections/`
- **Why:** Visual inspection of BR patterns

#### `blackref_overwrite` (bool)
- **Default:** `False`
- **Purpose:** Overwrite existing BR-subtracted files
- **Set to `True`:** Re-run after parameter changes

### 4.6 File Format Parameters

#### `blackref_bigtiff` (bool)
- **Default:** `True`
- **Purpose:** Use BigTIFF format for large files (>4 GB)
- **Keep `True` for:** Most modern microscopy data

#### `blackref_compression` (str)
- **Default:** `"zlib"`
- **Options:** `"zlib"` | `"lzw"` | `"none"`
- **Recommendations:**
  - `"zlib"`: Best compression, slower write
  - `"lzw"`: Fast, moderate compression
  - `"none"`: Fastest write, largest files

#### `blackref_compresslevel` (int)
- **Default:** `6`
- **Range:** 1-9 (for zlib)
- **Trade-off:** Higher = smaller files, slower writes

---

## 5. Z-Attenuation & Photobleaching Correction

### 5.1 Overview

This is the **most complex preprocessing step**, performing **two corrections simultaneously**:

1. **Z-attenuation correction**: Signal loss with imaging depth (tissue absorption, scattering)
2. **Photobleaching correction**: Signal decay over time (fluorophore degradation)

**Why combined?** These corrections interact - must model both to avoid artifacts.

**Critical rules:**
- Must run AFTER Black Reference subtraction (if used)
- Fixed pattern noise must be removed before applying gain
- Otherwise, noise amplifies with gain → artifacts

### 5.2 Core Parameters

#### `zatt_enabled` (bool)
- **Default:** `False`
- **Purpose:** Enable z-attenuation & photobleaching correction
- **When to enable:**
  - Deep tissue imaging (>50 µm depth)
  - Long timelapses (>50 frames)
  - Visible signal loss with depth/time
  - Quantitative intensity comparisons
- **When to skip:**
  - Shallow samples (<20 µm)
  - Short timelapses (<10 frames)
  - Only need segmentation (not intensity)

#### `zatt_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU acceleration (CuPy)
- **Requirements:** CUDA-capable GPU, CuPy installed
- **Performance:** 10-50× faster than CPU

#### `zatt_apply_gain` (bool)
- **Default:** `True`
- **Purpose:** Apply calculated gain corrections to images
- **Set to `False`:** Calculate gains only (diagnostics), don't correct

### 5.3 Z-Attenuation Model

#### `zatt_z_model` (str)
- **Default:** `"exp"`
- **Options:** `"exp"` | `"ma"` | `"none"`
- **Purpose:** Model for Z-dependent signal loss
- **Model descriptions:**
  - **`"exp"`** (Exponential): Assumes Beer-Lambert absorption law
    - Formula: `gain(z) = exp(α × z)`
    - Best for: Uniform tissue, predictable absorption
    - Example: Spheroids, brain tissue slices

  - **`"ma"`** (Moving Average): Non-parametric smoothing
    - Formula: Robust moving median across Z
    - Best for: Non-uniform samples, unpredictable attenuation
    - Example: Embryos with cavities, heterogeneous organoids

  - **`"none"`**: Skip Z-correction (only do photobleaching)
    - Use when: Shallow imaging, uniform Z-profile

**Choosing the right model:**
| Sample Type | Recommended Model | Rationale |
|-------------|------------------|-----------|
| Spheroids | `exp` | Uniform tissue, Beer-Lambert applies |
| Embryos | `ma` | Heterogeneous (yolk, cavities) |
| Monolayers | `none` | No depth attenuation |
| Brain slices | `exp` | Uniform thickness |

#### `zatt_z_fit_auto` (str)
- **Default:** `"max_hi"`
- **Options:** `"none"` | `"max_hi"` | `"max_stat"`
- **Purpose:** Auto-detect Z-range for fit (where cells start)
- **Options explained:**
  - **`"max_hi"`**: Start fit at slice with max high-percentile signal
  - **`"max_stat"`**: Start at slice with max statistics (robust)
  - **`"none"`**: Fit from Z=0 (use if cells start at top)

**When to use:**
- Embryos with dark exterior → `"max_hi"` (find tissue)
- Spheroid in chamber → `"max_hi"` (skip empty space)
- Monolayer at Z=0 → `"none"` (cells at start)

#### `zatt_z_boost_min_auto` (str)
- **Default:** `"fit_start"`
- **Options:** `"none"` | `"max_hi"` | `"max_stat"` | `"fit_start"`
- **Purpose:** Define Z-range where boost (not attenuation) is applied
- **Best practice:** `"fit_start"` (boost starts where fit starts)

### 5.4 Photobleaching Model

#### `zatt_time_model` (str)
- **Default:** `"auto"`
- **Options:** `"auto"` | `"exp"` | `"ma"` | `"none"`
- **Purpose:** Model for time-dependent photobleaching
- **Model descriptions:**
  - **`"auto"`**: Try both exp & MA, pick best fit (RECOMMENDED)
  - **`"exp"`**: Force exponential decay model
  - **`"ma"`**: Force moving average smoothing
  - **`"none"`**: Skip photobleaching correction

**When to use each:**
- **`"auto"`**: Default - let algorithm choose
- **`"exp"`**: Smooth photobleaching curve
- **`"ma"`**: Abrupt intensity changes, photoactivation
- **`"none"`**: Short timelapses (<10 frames)

#### `zatt_time_window` (int)
- **Default:** `7`
- **Range:** 3-15
- **Purpose:** Window size for moving average time smoothing
- **Larger window:** Smoother, less sensitive to noise
- **Smaller window:** Tracks abrupt changes better

#### `zatt_time_edge_trim` (int)
- **Default:** `3`
- **Range:** 0-10
- **Purpose:** Frames to trim from start/end for robust fitting
- **Why:** First/last frames often have artifacts
- **Example:** 100-frame timelapse → fit on frames 3-97

#### `zatt_time_auto_exp_margin` (float)
- **Default:** `0.98`
- **Range:** 0.90-1.00
- **Purpose:** Auto-selection margin (exp must be X% better than MA to win)
- **Example:** `0.98` = exponential must be 2% better to be chosen
- **Lower value:** Prefer exponential (smoother)
- **Higher value:** Prefer MA (more flexible)

### 5.5 Gain Limiting

#### `zatt_max_gain` (float)
- **Default:** `10.0`
- **Range:** 2.0-20.0
- **Purpose:** Maximum allowed gain factor
- **Why limit gain?**
  - High gain amplifies noise exponentially
  - Artifacts in deep/late images if uncapped
  - Plateau effect: Signal truly gone, not just attenuated
- **Recommendations:**
  - Standard: `10.0` (default)
  - Conservative: `5.0-6.0` (less noise amplification)
  - Aggressive: `15.0-20.0` (only if SNR still good)

**Diagnostic:** Check `QC_Diagnostics/z_time_gains.csv` - if many values hit max_gain, signal may be too low.

#### `zatt_boost_only_z` (bool)
- **Default:** `True`
- **Purpose:** Only boost (gain ≥ 1), never attenuate (gain < 1) along Z
- **Why `True`:** Usually we want to boost deep signal, not dim surface
- **Set to `False`:** Rare cases where surface is overexposed

#### `zatt_boost_only_t` (bool)
- **Default:** `True`
- **Purpose:** Only boost over time (correct fade), never dim early frames
- **Why `True`:** Photobleaching causes fade, not brightening

#### `zatt_target_percentile` (float)
- **Default:** `60.0`
- **Range:** 50.0-90.0
- **Purpose:** Target percentile for normalization (what intensity to boost to)
- **Higher value:** Boost to brighter target (more aggressive)
- **Lower value:** Conservative boost

### 5.6 Performance Parameters

#### `zatt_workers` (int)
- **Default:** `2`
- **Range:** 1-8
- **Purpose:** Parallel workers for multi-file processing
- **Note:** Each worker uses significant GPU memory
- **Recommendations:**
  - Single GPU: 1-2
  - Multi-GPU: Match GPU count

#### `zatt_z_chunk` (int)
- **Default:** `32`
- **Range:** 16-64
- **Purpose:** Process Z-stacks in chunks (memory efficiency)
- **Larger chunks:** Faster, more memory
- **Smaller chunks:** Slower, less memory

#### `zatt_prepass_fast` (bool)
- **Default:** `True`
- **Purpose:** Use fast prepass with spatial subsampling
- **How it works:** Calculate gains on downsampled volume (faster), apply to full resolution
- **Set to `False`:** Use full resolution for gain calc (slower, marginally more accurate)

#### `zatt_xy_stride` (int)
- **Default:** `16`
- **Range:** 8-32
- **Purpose:** XY subsampling stride for prepass
- **Example:** `16` = use every 16th pixel (256× fewer pixels)
- **Higher stride:** Faster, less accurate

### 5.7 Diagnostic Outputs

#### `zatt_save_plots` (bool)
- **Default:** `True`
- **Purpose:** Save diagnostic plots to `QC_Diagnostics/Normalization_QC.pdf`
- **Plots include:**
  - Z-profile: Signal vs depth + fitted curve
  - Time-profile: Signal vs time + fitted curve
  - Gain maps: Applied gain factors
  - QC metrics: Fit quality, residuals

#### `zatt_save_fits` (bool)
- **Default:** `True`
- **Purpose:** Save time fit parameters to CSVs
- **Files:**
  - `time_model_params.csv`: Fit coefficients
  - `time_model_series.csv`: Per-frame gains

#### `zatt_save_z_fits` (bool)
- **Default:** `True`
- **Purpose:** Save Z fit parameters to CSV
- **File:** `z_fit_params.csv`: Per-slice gains

**Best practice:** Keep all diagnostics enabled for QC review after run.

---

## 6. Cellpose 3 Denoising

### 6.1 Overview

Cellpose 3 (CP3) denoising uses a deep learning model trained on microscopy data to suppress noise while preserving cellular structures. This is **optional** but recommended for:
- Low SNR images
- High-background fluorescence
- Challenging segmentation cases

**Trade-offs:**
- **Pros:** Better segmentation, cleaner features
- **Cons:** Slower processing, requires CP3 environment

### 6.2 Core Parameters

#### `denoise_enabled` (bool)
- **Default:** `True`
- **Purpose:** Run CP3 denoising
- **When to enable:**
  - Low SNR (signal barely visible)
  - Segmentation struggling with noise
  - High autofluorescence background
- **When to disable:**
  - High SNR images
  - Very fast testing (skip denoising)
  - Already preprocessed data

#### `denoise_method` (str)
- **Default:** `"Dynamic Rescaling"`
- **Options:** `"Dynamic Rescaling"` | `"Constant Rescaling"`
- **Purpose:** How to normalize intensities for CP3
- **Dynamic:** Calculate rescaling per-image (recommended)
- **Constant:** Use fixed rescaling values (reproducible, manual control)

#### `denoise_skip_if_exists` (bool)
- **Default:** `False`
- **Purpose:** Skip denoising if output already exists
- **Set to `True`:** Speed up re-runs (don't re-denoise)

### 6.3 Normalization Parameters

#### `denoise_norm` (str)
- **Default:** `"percentile"`
- **Options:** `"none"` | `"minmax"` | `"percentile"`
- **Purpose:** Intensity normalization method
- **Options explained:**
  - **`"percentile"`**: Use percentile-based clipping (recommended)
  - **`"minmax"`**: Linear min-max stretch
  - **`"none"`**: No normalization (not recommended)

#### `denoise_p_low` (float)
- **Default:** `1.0`
- **Range:** 0.1-5.0
- **Purpose:** Lower percentile for clipping
- **Lower value:** Keep more dim pixels (preserve low signal)
- **Higher value:** Clip dim pixels aggressively (suppress background)

#### `denoise_p_high` (float)
- **Default:** `99.0`
- **Range:** 95.0-99.9
- **Purpose:** Upper percentile for clipping
- **Lower value:** Clip bright pixels (compress dynamic range)
- **Higher value:** Keep more bright pixels

**Tuning guide:**
| Image Type | p_low | p_high | Rationale |
|------------|-------|--------|-----------|
| Low SNR | 1.0 | 99.0 | Keep all signal |
| High SNR | 2.0 | 98.0 | Clip outliers |
| High background | 5.0 | 99.0 | Suppress background |
| Dim sample | 0.5 | 99.5 | Preserve dim signal |

#### `denoise_black_offset` (int)
- **Default:** `100`
- **Range:** 0-500
- **Purpose:** Camera black level (pixel offset)
- **Auto-set to 0 when BR enabled** (BR removes offset)
- **Manual values:**
  - **1×1 binning, no BR:** 100
  - **2×2 binning, no BR:** 400
  - **BR enabled:** 0 (automatic)

### 6.4 Performance Parameters

#### `denoise_max_workers` (int)
- **Default:** `4`
- **Range:** 1-16
- **Purpose:** Max parallel workers for denoising
- **Recommendations:**
  - GPU: 1-2 (GPU saturates quickly)
  - CPU: 4-8 (match cores)
  - Memory-limited: Reduce to 2

#### `denoise_file_workers` (int)
- **Default:** `2`
- **Range:** 1-4
- **Purpose:** Workers for file I/O
- **Keep low:** I/O is usually not bottleneck

#### `denoise_eval_mode` (str)
- **Default:** `"slice"`
- **Options:** `"slice"` | `"3d"`
- **Purpose:** Process 2D slices or 3D volumes
- **Recommendations:**
  - **`"slice"`**: Default, faster, good quality
  - **`"3d"`**: Slower, slightly better Z-continuity

### 6.5 Channel Selection

#### `denoise_channels` (str)
- **Default:** `"0"`
- **Options:** Single channel (`"0"`), multiple (`"0,1"`), or all (`"all"`)
- **Purpose:** Which channels to denoise
- **Examples:**
  - Denoise nuclei only: `"0"`
  - Denoise nuclei + cyto: `"0,1"`
  - Denoise all channels: `"all"`
- **Note:** More channels = slower processing

### 6.6 Constant Rescaling Parameters

Only used when `denoise_method="Constant Rescaling"`:

#### `const_raw_max` (int)
- **Default:** `2000`
- **Purpose:** Maximum raw intensity value to clip to

#### `const_p99` (int)
- **Default:** `8000`
- **Purpose:** 99th percentile value for rescaling

#### `const_out_min` (int)
- **Default:** `0`
- **Purpose:** Output minimum intensity

#### `const_out_max` (int)
- **Default:** `65535`
- **Purpose:** Output maximum intensity (16-bit)

### 6.7 CP3 Environment Setup

#### `cp3_env_type` (str)
- **Default:** `"uv"`
- **Options:** `"conda"` | `"uv"` | `"venv"` | `"direct"`
- **Purpose:** Type of Python environment hosting Cellpose 3
- **Options explained:**
  - **`"uv"`**: UV-managed virtual environment (recommended, fastest)
  - **`"conda"`**: Conda environment (use `cp3_env_name`)
  - **`"venv"`**: Standard Python venv (use `cp3_env_path`)
  - **`"direct"`**: Direct Python executable path (use `cp3_python`)

#### `cp3_env_name` (str)
- **Default:** `"bfs2-cp3"`
- **Purpose:** Conda environment name for CP3 (if `cp3_env_type=conda`)

#### `cp3_env_path` (str)
- **Default:** `".venv-cp3"`
- **Purpose:** Path to venv/uv environment (if `cp3_env_type=uv` or `venv`)

#### `cp3_python` (str)
- **Default:** `""` (auto-detect)
- **Purpose:** Path to CP3 Python executable (if `cp3_env_type=direct`)
- **Example:** `C:/Anaconda3/envs/cellpose3/python.exe`

---

## 7. Segmentation Parameters

**This is the largest section** (~60 parameters) organized into logical subsections.

### 7.1 Input Selection

#### `seg_input_source` (str)
- **Default:** `"Raw Denoised"`
- **Options:**
  - `"Raw (no preprocessing)"` - Use raw files directly
  - `"Raw Denoised"` - Denoised only
  - `"Black Ref Subtracted"` - BR only
  - `"Black Ref Subtracted Denoised"` - BR + denoise
  - `"Black Ref + Attenuation Corrected"` - BR + attenuation
  - `"Black Ref + Attenuation + Denoised"` - Full chain
- **Purpose:** Select which preprocessed images to segment (for ablation testing)

#### `seg_use_cropped` (bool)
- **Default:** `False`
- **Purpose:** Use cropped volumes (*_Crop folders) for segmentation
- **Only works if:** Crop was enabled and calculated in Load Data tab

### 7.2 Core Settings

#### `seg_model_nuc` (str)
- **Default:** `""`
- **Purpose:** Path to Cellpose nuclei segmentation model
- **Built-in options:**
  - `""` - Use Cellpose 4 default `cpsam` generalist model (recommended)
  - `"cpsam"` - Explicit CP-SAM generalist model (Cellpose 4)
  - `"nuclei"` - Legacy Cellpose 2 nuclei model
  - `"cyto2"` - Legacy Cellpose 2 cyto model (for nuclei with cytoplasm)
  - Path to custom model: `C:/Models/my_nuclei_model.pt`
- **Note:** Cellpose 4 uses the new CP-SAM (Segment Anything Model) generalist that works for both nuclei and cytoplasm
- **Training custom models:** See Cellpose documentation

#### `seg_model_cyto` (str)
- **Default:** `""`
- **Purpose:** Path to Cellpose cytoplasm segmentation model
- **Built-in options:**
  - `""` - Use Cellpose 4 default `cpsam` generalist model (recommended)
  - `"cpsam"` - Explicit CP-SAM generalist model (Cellpose 4)
  - `"cyto2"` - Legacy Cellpose 2 cyto model
- **Note:** The cpsam model works for both nuclei and cytoplasm segmentation

#### `seg_method` (str)
- **Default:** `"2d_stitched"`
- **Options:** `"2d_stitched"` | `"3d_flows"` | `"both"`
- **Methods explained:**
  - **`"2d_stitched"`**: Segment each Z-slice in 2D, stitch to 3D
    - Pros: Fast, good for thin samples, standard workflow
    - Cons: Can split cells across Z
    - Best for: Monolayers, <50 µm thickness

  - **`"3d_flows"`**: True 3D segmentation with flow fields
    - Pros: Better Z-continuity, no splitting artifacts
    - Cons: Slower, more memory
    - Best for: Thick samples (>50 µm), spheroids

  - **`"both"`**: Run both, merge results
    - Pros: Most robust, handles edge cases
    - Cons: Slowest, most complex
    - Best for: Challenging samples, publication-quality

**Choosing segmentation method:**
| Sample Type | Recommended Method | Rationale |
|-------------|--------------------|-----------|
| Monolayer (10-20 µm) | `2d_stitched` | Fast, sufficient |
| Spheroid (100+ µm) | `3d_flows` | True 3D needed |
| Organoid (50-150 µm) | `both` | Complex shapes |
| Embryo (200+ µm) | `3d_flows` or `both` | Thick, continuous |

#### `seg_nuclei_method` (str)
- **Default:** `"3d_flows"`
- **Options:** `"2d_stitched"` | `"3d_flows"`
- **Purpose:** Segmentation method specifically for nuclei channel
- **Note:** Allows choosing different methods per object type (nuclei vs cytoplasm)

#### `seg_cell_method` (str)
- **Default:** `"2d_stitched"`
- **Options:** `"2d_stitched"` | `"3d_flows"`
- **Purpose:** Segmentation method specifically for cytoplasm/cell channel

#### `seg_workers` (int)
- **Default:** `4`
- **Range:** 1-32
- **Purpose:** Max parallel workers for segmentation

#### `seg_batch_size` (int)
- **Default:** `32`
- **Range:** 1-64
- **Purpose:** Number of slices/crops processed together on GPU
- **Larger batch:** Faster, more memory
- **Smaller batch:** Slower, less memory
- **OOM errors:** Reduce batch_size

#### `seg_batch_workers` (int)
- **Default:** `2`
- **Range:** 1-8
- **Purpose:** Number of worker threads for batch data loading

#### `seg_downsample` (int)
- **Default:** `2`
- **Range:** 1, 2, 4
- **Purpose:** Downsample factor for segmentation
- **Options:**
  - `1`: Full resolution (slowest, most detail)
  - `2`: 2× downsample (default, good balance)
  - `4`: 4× downsample (fastest, less detail)
- **When to use 1×:** High magnification, small cells
- **When to use 4×:** Large cells, fast testing

### 7.3 Cellpose Parameters (Nuclei)

These parameters control Cellpose behavior for the nuclei channel. Equivalent parameters exist for cell/cytoplasm segmentation (prefix `seg_cell_` instead of `seg_nuclei_`).

#### `seg_nuclei_flow_threshold` (float)
- **Default:** `0.4`
- **Range:** 0.0-1.0
- **Purpose:** Flow error threshold for nuclei boundary detection
- **Effect:**
  - **Lower (0.2-0.3):** More permissive, more cells merged
  - **Higher (0.5-0.6):** Stricter, more cells split
- **Tuning:**
  - Over-segmentation → Increase flow_threshold
  - Under-segmentation → Decrease flow_threshold

#### `seg_nuclei_cellprob_threshold` (float)
- **Default:** `0.0`
- **Range:** -6.0 to 6.0
- **Purpose:** Cell probability threshold (what's considered "cell")
- **Effect:**
  - **Lower (-4 to -2):** More permissive, detect dim cells
  - **Higher (1 to 4):** Stricter, only bright cells
- **Tuning:**
  - Missing dim cells → Decrease cellprob_threshold
  - Too many false positives → Increase cellprob_threshold

**Joint tuning strategy:**
```
Problem               → flow_threshold  cellprob_threshold
----------------------------------------------------------
Over-segmentation     → Increase        Keep same
Under-segmentation    → Decrease        Keep same
Missing dim cells     → Keep same       Decrease
False positives       → Keep same       Increase
```

#### `seg_nuclei_flow3d_smooth_z` (float)
- **Default:** `2.0`
- **Range:** 0.0-5.0
- **Purpose:** Smoothing of 3D flow fields along Z axis
- **When to increase:** Noisy flows, Z-discontinuities

#### `seg_nuclei_flow3d_smooth_xy` (float)
- **Default:** `0.0`
- **Range:** 0.0-5.0
- **Purpose:** Smoothing of 3D flow fields in XY plane

#### `seg_nuclei_min_size` (int)
- **Default:** `200`
- **Range:** 50-5000
- **Purpose:** Minimum object size (pixels) to keep
- **Small cells:** 100-500
- **Large cells:** 1000-5000
- **Removes:** Small debris, noise

#### `seg_nuclei_stitch_threshold` (float)
- **Default:** `0.3`
- **Range:** 0.0-1.0
- **Purpose:** IoU threshold for stitching 2D slices to 3D (only for `2d_stitched` method)
- **Higher:** More conservative stitching (fewer false merges)
- **Lower:** More aggressive stitching (fewer false splits)

#### `seg_nuclei_normalize` (bool)
- **Default:** `True`
- **Purpose:** Enable Cellpose internal normalization for nuclei

#### `seg_nuclei_niter` (int)
- **Default:** `0` (auto)
- **Range:** 0-400
- **Purpose:** Number of flow integration iterations (0 = auto-detect based on image size)

### 7.3b Cellpose Parameters (Cell/Cytoplasm)

Equivalent parameters for cytoplasm segmentation:

#### `seg_cell_flow_threshold` (float) — Default: `0.4`
#### `seg_cell_cellprob_threshold` (float) — Default: `0.0`
#### `seg_cell_flow3d_smooth_z` (float) — Default: `2.0`
#### `seg_cell_flow3d_smooth_xy` (float) — Default: `0.0`
#### `seg_cell_min_size` (int) — Default: `200`
#### `seg_cell_stitch_threshold` (float) — Default: `0.3`
#### `seg_cell_normalize` (bool) — Default: `True`
#### `seg_cell_niter` (int) — Default: `0`

Same purpose as nuclei equivalents but independently tunable for the cell channel.

### 7.3c Anisotropy

#### `anisotropy_ratio` (float)
- **Default:** Auto-calculated from voxel sizes
- **Range:** 1.0-10.0
- **Purpose:** Z/XY scaling ratio (CRITICAL!)
- **Formula:** `anisotropy = voxel_size_z / voxel_size_xy`
- **Example:** 0.5 µm XY, 2.0 µm Z → anisotropy = 4.0
- **Impact:** Wrong anisotropy → squashed/stretched cells!

#### `seg_anisotropy_override` (bool)
- **Default:** `False`
- **Purpose:** Override auto-calculated anisotropy ratio
- **Set to `True`:** When metadata is incorrect or missing

#### `seg_anisotropy_override_value` (float)
- **Default:** `3.125`
- **Purpose:** Explicit anisotropy ratio value when override enabled

### 7.4 Segmentation Modes

#### `seg_run_nuclei` (bool)
- **Default:** `True`
- **Purpose:** Run nuclei segmentation
- **Always `True`:** Nuclei are primary objects

#### `seg_run_cyto` (bool)
- **Default:** `False`
- **Purpose:** Run cytoplasm segmentation
- **Set to `True` when:**
  - Need cytoplasm masks
  - Have cytoplasm channel
  - Measuring cytoplasm features

#### `seg_filter_cyto_by_nuclei` (bool)
- **Default:** `True`
- **Purpose:** Filter cytoplasm masks to only those containing nuclei
- **Why:** Cytoplasm segmentation can produce artifacts without nuclei
- **Keep `True`:** Standard workflow

### 7.4b GPU & Model Configuration

#### `seg_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU for Cellpose segmentation
- **Keep `True`:** 10-50× faster than CPU

#### `seg_gpu_device` (int)
- **Default:** `0`
- **Purpose:** Primary GPU device ID
- **Multi-GPU:** Set to specific GPU index

#### `seg_gpu_devices` (str)
- **Default:** `"0"`
- **Purpose:** Comma-separated GPU device IDs for multi-GPU processing
- **Example:** `"0,1"` for two GPUs, `"0,1,2,3"` for four

#### `seg_gpu_slots_per_device` (int)
- **Default:** `2`
- **Range:** 1-4
- **Purpose:** Number of concurrent jobs per GPU device
- **Higher:** Better GPU utilization, more memory needed

#### `seg_gpu_auto_tune` (bool)
- **Default:** `True`
- **Purpose:** Automatically tune GPU slots based on available VRAM

#### `seg_use_tensorrt` (bool)
- **Default:** `False`
- **Purpose:** Enable TensorRT optimization for Cellpose inference
- **Speedup:** ~1.5-2× faster inference
- **Requirements:** `tensorrt` package installed (`pip install "bfs2[tensorrt]"`)
- **Note:** First run compiles the model (slow), subsequent runs are fast

#### `seg_compile_model` (bool)
- **Default:** `False`
- **Purpose:** Use `torch.compile` with max-autotune mode
- **Speedup:** ~1.5× faster, no extra dependencies
- **Note:** Compilation overhead on first run

#### `seg_use_bfloat16` (bool)
- **Default:** `True`
- **Purpose:** Use bfloat16 model weights (matches Cellpose 4 default)
- **Benefit:** ~5× TFLOPS vs fp32 on modern GPUs (Ampere+)
- **Keep `True`:** Unless seeing numerical issues

#### `seg_generate_performance_report` (bool)
- **Default:** `False`
- **Purpose:** Generate a timing report CSV after segmentation
- **Output:** Detailed per-timepoint timing breakdown
- **Use for:** Benchmarking, identifying bottlenecks

#### `seg_skip_existing` (bool)
- **Default:** `False`
- **Purpose:** Skip segmentation if output masks already exist
- **Set to `True`:** Resume interrupted runs

### 7.5 ROI Detection

ROI (Region of Interest) detection automatically finds tissue/cell regions, ignoring background. Useful for:
- Embryos with dark exterior
- Organoids in media
- Samples with large empty regions

#### `seg_roi_source` (str)
- **Default:** `"channel"`
- **Options:** `"channel"` | `"composite"` | `"mip"`
- **Purpose:** What image data to use for ROI detection
- **channel:** Use a specific channel (set by `seg_roi_source_channel_index`)
- **composite:** Use a composite of multiple channels

#### `seg_roi_source_channel_index` (int)
- **Default:** `0`
- **Purpose:** Which channel to use for ROI detection (when `seg_roi_source="channel"`)

#### `seg_roi_enable` (bool)
- **Default:** `True`
- **Purpose:** Enable automatic ROI detection
- **When to enable:**
  - Embryo imaging (dark exterior)
  - Organoid in chamber
  - Large FOV with small tissue region
- **When to disable:**
  - Monolayers filling FOV
  - Cells throughout image
  - Fast testing (skip ROI)

#### `seg_gpu_roi` (bool)
- **Default:** `True`
- **Purpose:** Use GPU for ROI detection (faster)
- **Keep `True` if:** GPU available

#### `seg_roi_timeout` (int)
- **Default:** `15`
- **Range:** 5-60 seconds
- **Purpose:** Max time allowed for ROI detection per timepoint
- **Skip slow ROIs:** Prevents hanging on difficult frames

#### `seg_roi_min_size` (int)
- **Default:** `5000`
- **Range:** 1000-50000 voxels
- **Purpose:** Minimum ROI size to consider
- **Smaller:** Detect small tissue regions
- **Larger:** Ignore small artifacts

#### `seg_roi_threshold_method` (str)
- **Default:** `"percentile"`
- **Options:** `"percentile"` | `"otsu"` | `"triangle"`
- **Purpose:** Method for intensity thresholding
- **Percentile:** Use high percentile value (robust, recommended)

#### `seg_roi_percentile_value` (float)
- **Default:** `95.0`
- **Range:** 90.0-99.0
- **Purpose:** Percentile value for thresholding (if method=percentile)
- **Higher (97-99):** Only brightest regions (tight ROI)
- **Lower (90-93):** Include dimmer regions (loose ROI)

#### `seg_roi_padding` (str)
- **Default:** `"1,10,10"`
- **Format:** `"Z,Y,X"` (voxels)
- **Purpose:** Padding around detected ROI
- **Example:** `"1,10,10"` = 1 voxel Z, 10 voxels Y/X padding

#### `seg_roi_skip_first` (bool)
- **Default:** `True`
- **Purpose:** Skip ROI detection on first timepoint (use full FOV)
- **Why:** First frame often has artifacts

#### `seg_roi_top_z_include_margin` (int)
- **Default:** `2`
- **Range:** 0-10
- **Purpose:** Extra Z-slices to include at top of ROI
- **Prevents:** Cutting off cells at ROI boundary

#### `seg_save_roi_visualization` (bool)
- **Default:** `True`
- **Purpose:** Save ROI overlay images for QC
- **Output:** `QC_Diagnostics/ROI_visualizations/`

#### `seg_save_roi_binary_mask` (bool)
- **Default:** `True`
- **Purpose:** Save binary ROI masks

#### `seg_roi_viz_every_n` (int)
- **Default:** `1`
- **Range:** 1-50
- **Purpose:** Save ROI visualization every N timepoints
- **Example:** `10` = save every 10th frame (reduce storage)

#### `seg_skip_roi_if_slow` (bool)
- **Default:** `False`
- **Purpose:** Skip ROI if timeout exceeded (proceed with full FOV)
- **Set to `True`:** Robustness over speed

### 7.6 Multi-ROI Handling

For samples with multiple disconnected regions (e.g., multiple organoids):

#### `seg_multi_roi_enable` (bool)
- **Default:** `True`
- **Purpose:** Detect and process multiple ROIs per frame
- **When:** Multiple organoids, separate tissue regions

#### `seg_multi_roi_max_components` (int)
- **Default:** `6`
- **Range:** 2-20
- **Purpose:** Max number of separate ROIs to process

#### `seg_multi_roi_min_gap_vox` (int)
- **Default:** `0`
- **Purpose:** Minimum gap between ROIs (voxels)

#### `seg_multi_roi_open_radius` (int)
- **Default:** `1`
- **Purpose:** Morphological opening radius for ROI cleanup

### 7.7 ROI Temporal Smoothing

#### `seg_roi_temporal_smoothing` (bool)
- **Default:** `True`
- **Purpose:** Smooth ROI boundaries across time
- **Why:** Prevents ROI jitter between frames

#### `seg_roi_smoothing_window` (int)
- **Default:** `5`
- **Range:** 3-15
- **Purpose:** Window size for temporal smoothing (frames)

### 7.8 Preprocessing - 2D Stitched Mode

These parameters control image preprocessing for the 2D stitched segmentation method:

#### `seg_stitch_enable_percentile_stretch` (bool)
- **Default:** `True`
- **Purpose:** Apply percentile-based contrast stretching
- **Recommended:** `True` for most cases

#### `seg_stitch_percentile_low` (float)
- **Default:** `1.0`
- **Range:** 0.1-5.0
- **Purpose:** Lower percentile for clipping

#### `seg_stitch_percentile_high` (float)
- **Default:** `90.0`
- **Range:** 85.0-99.0
- **Purpose:** Upper percentile for clipping
- **Lower than denoise:** Cellpose prefers compressed dynamic range

#### `seg_stitch_norm3d` (bool)
- **Default:** `True`
- **Purpose:** Normalize entire 3D volume together (vs per-slice)
- **`True`:** Consistent normalization across Z
- **`False`:** Per-slice normalization (can cause discontinuities)

#### `seg_stitch_invert` (bool)
- **Default:** `False`
- **Purpose:** Invert image intensities (dark cells on bright background)
- **Set to `True` for:** Brightfield, phase contrast

#### `seg_stitch_smooth_radius` (int)
- **Default:** `0`
- **Range:** 0-5
- **Purpose:** Gaussian smoothing radius (reduce noise)
- **Example:** `1-2` for noisy images

#### `seg_stitch_sharpen_radius` (int)
- **Default:** `0`
- **Range:** 0-3
- **Purpose:** Unsharp mask radius (enhance edges)
- **Rarely needed:** CP3 already enhances edges

#### `seg_stitch_stretch_method` (str)
- **Default:** `"percentile"`
- **Options:** `"percentile"` | `"minmax"` | `"none"`
- **Purpose:** Contrast stretch method for 2D stitched preprocessing

#### `seg_stitch_tile_norm_blocksize` (int)
- **Default:** `0`
- **Range:** 0, 64, 128, 256
- **Purpose:** Block size for tile-based normalization
- **Use when:** Uneven illumination across FOV
- **`0`:** Disabled (no tiling)

#### `seg_stitch_tile_norm_smooth3d` (int)
- **Default:** `0`
- **Purpose:** Smoothing for tile normalization boundaries

#### `seg_stitch_noise_floor_enable` (bool)
- **Default:** `False`
- **Purpose:** Enable noise floor subtraction for 2D stitched mode
- **When to use:** Camera with significant dark current

#### `seg_stitch_noise_floor_value` (float)
- **Default:** `100.0`
- **Purpose:** Noise floor intensity value to subtract

### 7.9 Preprocessing - 3D Flows Mode

Similar parameters for 3D flows method (separate tuning):

#### `seg_flow_enable_percentile_stretch` (bool) — Default: `True`
#### `seg_flow_percentile_low` (float) — Default: `1.0`
#### `seg_flow_percentile_high` (float) — Default: `90.0`
#### `seg_flow_norm3d` (bool) — Default: `True`
#### `seg_flow_invert` (bool) — Default: `False`
#### `seg_flow_smooth_radius` (int) — Default: `0`
#### `seg_flow_sharpen_radius` (int) — Default: `0`
#### `seg_flow_stretch_method` (str) — Default: `"percentile"`
#### `seg_flow_tile_norm_blocksize` (int) — Default: `0`
#### `seg_flow_tile_norm_smooth3d` (int) — Default: `0`
#### `seg_flow_noise_floor_enable` (bool) — Default: `False`
#### `seg_flow_noise_floor_value` (float) — Default: `100.0`

**Same purposes as 2D stitched equivalents.** Tune independently for each method.

#### `seg_flow3d_smooth` (float)
- **Default:** `2.0`
- **Range:** 0.0-5.0
- **Purpose:** Global 3D flow smoothing factor (applied during flow integration)
- **When to increase:** Noisy flows, Z-discontinuities

### 7.9b Per-Model Preprocessing

When running both nuclei and cell segmentation, each can have independent preprocessing. The parameters follow the pattern `seg_{nuclei|cell}_{2d|3d}_{param}`:

**Nuclei 2D preprocessing:**
- `seg_nuclei_2d_stretch_method` (str) — Default: `"percentile"`
- `seg_nuclei_2d_enable_percentile_stretch` (bool) — Default: `True`
- `seg_nuclei_2d_percentile_low` (float) — Default: `1.0`
- `seg_nuclei_2d_percentile_high` (float) — Default: `90.0`
- `seg_nuclei_2d_norm3d` (bool) — Default: `True`
- `seg_nuclei_2d_invert` (bool) — Default: `False`

**Nuclei 3D preprocessing:**
- `seg_nuclei_3d_stretch_method` (str) — Default: `"percentile"`
- `seg_nuclei_3d_enable_percentile_stretch` (bool) — Default: `True`
- `seg_nuclei_3d_percentile_low` (float) — Default: `1.0`
- `seg_nuclei_3d_percentile_high` (float) — Default: `90.0`
- `seg_nuclei_3d_norm3d` (bool) — Default: `True`
- `seg_nuclei_3d_invert` (bool) — Default: `False`

**Cell/Cytoplasm 2D preprocessing:** Same parameters with `seg_cell_2d_` prefix.
**Cell/Cytoplasm 3D preprocessing:** Same parameters with `seg_cell_3d_` prefix.

These override the global `seg_stitch_*` and `seg_flow_*` parameters when per-model settings are configured.

### 7.10 Merged Nuclei Detection

Detects and re-segments cells that were incorrectly merged by initial segmentation (dividing cells, touching nuclei).

#### `seg_enable_merged` (bool)
- **Default:** `True`
- **Purpose:** Enable merged nuclei detection and re-segmentation
- **When to enable:**
  - Dividing cells visible
  - High cell density
  - Frequent touching nuclei
- **Trade-off:** Slower, but more accurate cell counts

#### `seg_merged_threshold` (float)
- **Default:** `0.5`
- **Range:** 0.1-1.0
- **Purpose:** Overall merge detection score threshold

#### `seg_merged_min_volume` (int)
- **Default:** `500`
- **Purpose:** Minimum volume (voxels) to consider for merge detection

#### `seg_merged_max_volume` (int)
- **Default:** `100000`
- **Purpose:** Maximum volume (voxels) for merge detection (skip very large objects)

#### `seg_merged_reseg_method` (str)
- **Default:** `"3d_flows"`
- **Options:** `"3d_flows"` | `"2d_stitched"`
- **Purpose:** Segmentation method to use for re-segmenting merged nuclei

#### `seg_merged_volume_threshold` (float)
- **Default:** `2.0`
- **Range:** 1.5-4.0
- **Purpose:** Detect cells larger than threshold × median volume
- **Higher:** Only flag very large cells (fewer re-segments)

#### `seg_merged_z_peak_threshold` (int)
- **Default:** `2`
- **Range:** 2-5
- **Purpose:** Minimum number of Z-peaks to consider merged
- **Why:** Multiple peaks = likely multiple cells

#### `seg_merged_score_threshold` (float)
- **Default:** `0.4`
- **Range:** 0.1-0.9
- **Purpose:** Minimum score for considering a cell "merged"
- **Higher:** Stricter criteria (fewer re-segments)

#### `seg_merged_smoothing_sigma` (float)
- **Default:** `1.0`
- **Range:** 0.5-2.0
- **Purpose:** Gaussian smoothing for intensity profile

#### `seg_merged_peak_height_ratio` (float)
- **Default:** `0.15`
- **Purpose:** Minimum peak height relative to max

#### `seg_merged_peak_prominence_ratio` (float)
- **Default:** `0.1`
- **Purpose:** Minimum peak prominence for detection

#### `seg_merged_peak_distance` (int)
- **Default:** `4`
- **Range:** 2-10
- **Purpose:** Minimum distance between peaks (voxels)

#### `seg_merged_padding` (str)
- **Default:** `"1,1,1"`
- **Format:** `"Z,Y,X"` (voxels)
- **Purpose:** Padding around merged nucleus crop for re-segmentation

#### `seg_merged_min_overlap_ratio` (float)
- **Default:** `0.5`
- **Range:** 0.3-0.8
- **Purpose:** Minimum overlap to consider re-segmented cells valid

#### `seg_save_merged_analysis` (bool)
- **Default:** `True`
- **Purpose:** Save merged detection diagnostic plots
- **Output:** `QC_Diagnostics/merged_analysis/`

#### `seg_save_merged_crops` (bool)
- **Default:** `True`
- **Purpose:** Save cropped images of merged nuclei for QC

#### `seg_reseg_batch_size` (int)
- **Default:** `16`
- **Range:** 4-32
- **Purpose:** Batch size for re-segmenting merged crops

### 7.11 Merged Nuclei Crop Preprocessing

#### `seg_enable_crop_preprocessing` (bool)
- **Default:** `True`
- **Purpose:** Apply preprocessing to merged nucleus crops before re-segmentation

#### `seg_crop_normalize` (bool)
- **Default:** `True`

#### `seg_crop_norm3d` (bool)
- **Default:** `True`

#### `seg_crop_invert` (bool)
- **Default:** `False`

#### `seg_crop_percentile_low` (float)
- **Default:** `1.0`

#### `seg_crop_percentile_high` (float)
- **Default:** `90.0`

#### `seg_crop_sharpen_radius` (int)
- **Default:** `0`

#### `seg_crop_smooth_radius` (int)
- **Default:** `0`

#### `seg_crop_tile_norm_blocksize` (int)
- **Default:** `0`

#### `seg_crop_tile_norm_smooth3d` (int)
- **Default:** `0`

**Same preprocessing as main segmentation, applied to crops.**

### 7.12 Object Filtering

Post-segmentation filters to remove artifacts:

#### `seg_obj_filtering` (bool)
- **Default:** `True`
- **Purpose:** Enable object filtering
- **Removes:** Edge objects, too-small objects

#### `seg_min_z_slices` (int)
- **Default:** `4`
- **Range:** 2-10
- **Purpose:** Minimum Z-slices a cell must span
- **Removes:** Flat artifacts, noise

#### `seg_min_object_volume` (int)
- **Default:** `5000`
- **Range:** 1000-50000 voxels
- **Purpose:** Minimum 3D volume to keep
- **Cell-size dependent:** Tune based on expected cell size

#### `seg_use_gpu_filtering` (bool)
- **Default:** `True`
- **Purpose:** Use GPU for object filtering (faster)

#### `seg_relabel_mode` (str)
- **Default:** `"sequential"`
- **Options:** `"sequential"` | `"none"`
- **Purpose:** How to relabel objects after filtering
- **sequential:** Renumber labels 1, 2, 3, ... (clean output)
- **none:** Keep original label IDs

#### `seg_boundary_mode` (str)
- **Default:** `"none"`
- **Options:** `"none"` | `"erode"` | `"dilate"`
- **Purpose:** Post-processing of object boundaries
- **erode:** Shrink objects slightly (separate touching)
- **dilate:** Expand objects slightly (fill holes)

#### `seg_keep_unmatched` (bool)
- **Default:** `True`
- **Purpose:** Keep objects that don't match between methods (when using `both` seg method)

#### `seg_ensure_sequential` (bool)
- **Default:** `True`
- **Purpose:** Ensure all label IDs are sequential with no gaps

### 7.13 I/O Settings

#### `seg_resize_method` (str)
- **Default:** `"nearest"`
- **Options:** `"nearest"` | `"bilinear"`
- **Purpose:** Interpolation for upsampling masks (if downsampled)
- **Keep `nearest`:** Preserve integer labels

#### `seg_save_individual_slices` (bool)
- **Default:** `False`
- **Purpose:** Save individual 2D mask slices (in addition to 3D)
- **Rarely needed:** 3D masks are standard

#### `seg_save_3d_masks` (bool)
- **Default:** `True`
- **Purpose:** Save 3D segmentation masks
- **Keep `True`:** Required for tracking

#### `seg_write_async` (bool)
- **Default:** `True`
- **Purpose:** Use async I/O for writing masks (faster)

#### `seg_io_max_workers` (int)
- **Default:** `2`
- **Range:** 1-4
- **Purpose:** Workers for async I/O

#### `seg_save_preprocess_crops` (bool)
- **Default:** `False`
- **Purpose:** Save preprocessed crop images for debugging
- **Use for:** Verifying preprocessing is working correctly

#### `seg_save_preprocess_seg_crops` (bool)
- **Default:** `False`
- **Purpose:** Save segmentation results on crops for debugging

#### `seg_output_folder` (str)
- **Default:** `""` (auto-generated)
- **Purpose:** Custom output folder name for segmentation results

### 7.14 Multi-Channel Input

#### `seg_multichannel_input` (bool)
- **Default:** `False`
- **Purpose:** Enable multi-channel input for segmentation

#### `seg_input_channel_handling` (str)
- **Default:** `"select"`
- **Options:** `"select"` | `"composite"`
- **Purpose:** How to handle multiple channels for segmentation input

#### `seg_input_channel_axis` (int)
- **Default:** `1`
- **Purpose:** Axis index for channel dimension in input array

#### `seg_input_channel_index` (int)
- **Default:** `1`
- **Purpose:** Which channel index to use for segmentation (when `handling=select`)

#### `seg_composite_channel_axis` (int)
- **Default:** `1`
- **Purpose:** Channel axis for composite mode

#### `seg_nuclei_channel_index` (int)
- **Default:** `1`
- **Purpose:** Channel index for nuclei in the segmentation input

#### `seg_cyto_channel_index` (int)
- **Default:** `0`
- **Purpose:** Channel index for cytoplasm in the segmentation input

### 7.15 Debug & Logging

#### `seg_verbose_logging` (bool)
- **Default:** `True`
- **Purpose:** Detailed logging output
- **Useful for:** Debugging, monitoring progress

#### `seg_debug_mode` (bool)
- **Default:** `False`
- **Purpose:** Enable extra debugging outputs
- **Set to `True`:** Troubleshooting only (slows down)

---

## 8. Tracking Parameters

### 8.1 Overview

Tracking links segmented cells across timepoints using IoU-based bipartite matching with optional global optimization, gap closing, and cell division detection.

**Algorithm:** BFS2 uses overlap-based tracking with CP-SAT global optimization, which considers multiple frames simultaneously for more robust assignments than simple frame-to-frame matching.

### 8.2 Core Parameters

#### `track_method` (str)
- **Default:** `"hybrid"`
- **Options:** `"overlap"` | `"hungarian"` | `"hybrid"`
- **Purpose:** Tracking algorithm
- **overlap:** IoU-based overlap matching (fast, good for high frame rate)
- **hungarian:** Hungarian algorithm with cost matrix (classic)
- **hybrid:** Combine overlap with global optimization (recommended)

#### `track_search_radius` (str or float)
- **Default:** `"auto"`
- **Options:** `"auto"` or numeric value (pixels)
- **Purpose:** Maximum search distance for linking cells between frames
- **auto:** Automatically calculated from average cell diameter
- **Manual:** Set in pixels (e.g., `30.0`)

#### `track_physical_units` (bool)
- **Default:** `False`
- **Purpose:** Use physical units (µm) instead of pixels for distance parameters

#### `track_search_radius_um` (float)
- **Default:** `10.0`
- **Purpose:** Search radius in µm (when `track_physical_units=True`)

### 8.3 Cost Function

#### `track_dist_weight_in_cost` (float)
- **Default:** `0.03`
- **Range:** 0.0-1.0
- **Purpose:** Weight of distance term in the IoU cost function
- **Higher:** Penalize distant matches more

#### `track_size_weight` (float)
- **Default:** `0.2`
- **Range:** 0.0-1.0
- **Purpose:** Weight of size similarity in cost function

#### `track_motion_weight` (float)
- **Default:** `0.0`
- **Range:** 0.0-1.0
- **Purpose:** Weight of motion prediction in cost function
- **Higher:** Favor matches consistent with predicted motion

#### `track_min_overlap_fraction` (float)
- **Default:** `0.1`
- **Range:** 0.0-1.0
- **Purpose:** Minimum IoU overlap fraction to consider a match

#### `track_max_jump_factor` (float)
- **Default:** `1.8`
- **Range:** 1.0-5.0
- **Purpose:** Maximum displacement per frame as multiple of average cell diameter
- **Higher:** Allow larger jumps (fast-moving cells)

#### `track_max_z_step` (float)
- **Default:** `6.0`
- **Purpose:** Maximum Z-index change per frame (in slices)
- **Set higher:** Fast Z-movement
- **Set to `0`:** Disable Z constraint

### 8.4 Anisotropy

#### `track_anisotropy` (bool)
- **Default:** `True`
- **Purpose:** Enable anisotropy correction for 3D distance calculations
- **Uses:** Z-scale derived from `voxel_z_um / voxel_xy_um`

### 8.5 Gap Closing

#### `track_gap_closing` (bool)
- **Default:** `True`
- **Purpose:** Enable gap closing (bridge temporary disappearances)

#### `track_gap_frames` (int)
- **Default:** `2`
- **Range:** 0-10
- **Purpose:** Max frames a cell can disappear and still be re-linked
- **Example:** `2` = cell can disappear for 2 frames, still linked

#### `track_max_gap_distance` (float)
- **Default:** `50.0`
- **Purpose:** Max distance for gap closing (pixels)
- **Typically:** 1.5-2× the search radius

#### `track_max_gap_dist_um` (float)
- **Default:** `15.0`
- **Purpose:** Max gap closing distance in µm (when `track_physical_units=True`)

### 8.6 Cell Division (Mitosis)

#### `track_allow_division` (bool)
- **Default:** `False`
- **Purpose:** Enable cell division detection
- **Set to `True` when:**
  - Imaging dividing cells
  - Need lineage information
  - Cell proliferation analysis

#### `track_save_lineage` (bool)
- **Default:** `False`
- **Purpose:** Save lineage tree data (parent-child relationships)

### 8.7 Track Filtering

#### `track_min_length` (int)
- **Default:** `3`
- **Range:** 2-20
- **Purpose:** Minimum frames a track must span to keep
- **Larger value:** Remove transient false detections

#### `track_max_length` (int)
- **Default:** `0` (unlimited)
- **Purpose:** Maximum track length (0 = no limit)

#### `track_min_displacement` (float)
- **Default:** `0.0`
- **Purpose:** Minimum total displacement (pixels) to keep a track
- **Set higher:** Remove stationary objects (debris)

#### `track_max_displacement` (float)
- **Default:** `0.0` (unlimited)
- **Purpose:** Maximum total displacement (0 = no limit)
- **Set:** To remove erroneously large jumps

#### `track_start_before` (int)
- **Default:** `0`
- **Purpose:** Track must start before this frame to be kept (0 = no constraint)

#### `track_end_after` (int)
- **Default:** `0`
- **Purpose:** Track must end after this frame to be kept (0 = no constraint)

#### `track_max_gap_frac` (float)
- **Default:** `0.5`
- **Range:** 0.0-1.0
- **Purpose:** Maximum fraction of track that can be gaps
- **Lower:** Require more continuous tracks

#### `track_remove_edge` (bool)
- **Default:** `False`
- **Purpose:** Remove tracks that touch the image edge

#### `track_remove_incomplete` (bool)
- **Default:** `False`
- **Purpose:** Remove tracks that don't span the full timeseries

#### `track_remove_div_artifacts` (bool)
- **Default:** `False`
- **Purpose:** Remove division artifacts (tracks that appear to divide incorrectly)

### 8.8 GPU Configuration

#### `track_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU for tracking computations

#### `track_gpu_devices` (str)
- **Default:** `"0"`
- **Purpose:** Comma-separated GPU device IDs

#### `track_gpu_device` (int)
- **Default:** `0`
- **Purpose:** Primary GPU device ID

#### `track_gpu_slots_per_device` (int)
- **Default:** `2`
- **Purpose:** Number of concurrent GPU slots per device

#### `track_gpu_auto_tune` (bool)
- **Default:** `True`
- **Purpose:** Automatically tune GPU slots based on available VRAM

### 8.9 Parallel Processing

#### `track_use_features` (bool)
- **Default:** `False`
- **Purpose:** Use pre-computed features for tracking cost calculation

#### `track_workers` (int)
- **Default:** `4`
- **Range:** 1-16
- **Purpose:** Worker threads for parallel position processing

#### `track_chunk_frames` (int)
- **Default:** `10`
- **Purpose:** Number of frames per processing chunk

#### `track_prefetch` (int)
- **Default:** `2`
- **Purpose:** Prefetch factor for data loading

### 8.10 Output

#### `track_output_format` (str)
- **Default:** `"csv"`
- **Options:** `"csv"` | `"parquet"`
- **Purpose:** Output file format for tracking results

#### `track_save_costs` (bool)
- **Default:** `False`
- **Purpose:** Save cost matrices for debugging
- **Warning:** Can produce large files

#### `track_skip_existing` (bool)
- **Default:** `False`
- **Purpose:** Skip tracking if output already exists

#### `track_debug` (bool)
- **Default:** `False`
- **Purpose:** Enable debug mode with extra logging and diagnostics

---

## 9. Feature Extraction Parameters

### 9.1 Pixel Size (CRITICAL!)

#### `voxel_xy_um` (float)
#### `voxel_z_um` (float)
- **Must match:** Load Data calibration
- **Purpose:** Convert voxel counts to physical units
- **Impact:** All volume, area, distance features!

#### `feat_physical_units` (bool)
- **Default:** `False`
- **Purpose:** Convert measurements to physical units (µm, µm², µm³)
- **When `True`:** Uses voxel sizes to convert voxel counts to real dimensions
- **When `False`:** Report in voxel/pixel units

### 9.2 Input & Mask Selection

#### `feat_input_source` (str)
- **Default:** Based on preprocessing pipeline
- **Purpose:** Select which preprocessed images to measure features from
- **Options vary** based on which preprocessing steps were run

#### `feat_masks_selected` (list)
- **Purpose:** Which mask sets to measure (e.g., nuclei, cytoplasm, tracked)
- **Default:** All available masks
- **Widget:** Multi-select in UI

### 9.3 GPU Basic Measurements

#### `feat_gpu_basic_enabled` (bool)
- **Default:** `True`
- **Purpose:** Enable fast GPU-accelerated basic measurements

#### `feat_basic_metrics` (list)
- **Default:** `["voxels", "int_mean"]`
- **Options:** `"voxels"`, `"int_mean"`, `"int_std"`, `"min"`, `"max"`, `"centroid"`, `"bbox"`
- **Purpose:** Which basic intensity statistics to compute
- **Widget:** Multi-select in UI

#### `feat_position_metrics` (list)
- **Default:** `["centroid"]`
- **Options:** `"centroid"`, `"bbox"`
- **Purpose:** Which position metrics to compute

### 9.4 CellProfiler Measurements

BFS2 integrates CellProfiler-compatible measurements via `cp_measure`. These provide publication-standard morphological and texture features.

#### `feat_cp_enabled` (bool)
- **Default:** `False`
- **Purpose:** Enable CellProfiler-compatible measurements
- **Note:** Slower than GPU basic measurements, but provides standardized features

#### `cp_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU acceleration (CuPy) for CellProfiler measurements

### 9.4a Core CellProfiler Measurements

#### `cp_enable_intensity` (bool)
- **Default:** `False`
- **Features:** Mean, median, std, min, max, integrated intensity per object

#### `cp_enable_sizeshape` (bool)
- **Default:** `False`
- **Features:** Area, volume, perimeter, eccentricity, solidity, extent, Euler number

#### `cp_enable_texture` (bool)
- **Default:** `False`
- **Features:** Haralick GLCM texture features (contrast, correlation, energy, homogeneity, etc.)
- **Note:** Computationally expensive

#### `cp_enable_granularity` (bool)
- **Default:** `False`
- **Features:** Granular spectrum (size distribution of bright structures)

#### `cp_enable_radial_distribution` (bool)
- **Default:** `False`
- **Features:** Radial intensity distribution from center to edge

#### `cp_enable_radial_zernikes` (bool)
- **Default:** `False`
- **Features:** Zernike polynomial-based radial intensity distribution

#### `cp_enable_zernike` (bool)
- **Default:** `False`
- **Features:** Zernike shape descriptors (rotation-invariant shape representation)

#### `cp_enable_ferret` (bool)
- **Default:** `False`
- **Features:** Feret diameter (caliper diameter in all orientations)

### 9.4b Colocalization Measurements

Require two channels. Set `cp_intensity_channel` and `cp_second_channel`.

#### `cp_enable_pearson` (bool) — Pearson correlation coefficient
#### `cp_enable_manders` (bool) — Manders M1/M2 colocalization coefficients
#### `cp_enable_costes` (bool) — Costes automatic threshold colocalization
#### `cp_enable_rwc` (bool) — Rank-weighted colocalization

### 9.4c Multi-Mask Measurements

#### `cp_enable_overlap` (bool)
- **Default:** `False`
- **Features:** Object overlap metrics between mask sets

#### `cp_enable_neighbors` (bool)
- **Default:** `False`
- **Features:** Neighbor relationships (touching objects, distances)

#### `cp_neighbor_mask` (str)
- **Default:** `"tracked"`
- **Purpose:** Which mask to use for neighbor detection

#### `cp_neighbor_distance_method` (str)
- **Default:** `"centroid"`
- **Options:** `"centroid"` | `"border"`
- **Purpose:** How to measure distance between neighbors

#### `cp_neighbor_distance` (float)
- **Default:** `50.0`
- **Purpose:** Maximum distance (pixels) to consider as neighbor

### 9.5 CellProfiler Channel Configuration

#### `cp_intensity_channel` (int)
- **Default:** `0`
- **Purpose:** Primary channel for intensity measurements

#### `cp_second_channel` (int)
- **Default:** `1`
- **Purpose:** Second channel for colocalization measurements

### 9.6 CellProfiler Advanced Parameters

#### `cp_texture_scales` (str)
- **Default:** `"3"`
- **Purpose:** Distance scales for texture computation (comma-separated)
- **Example:** `"3,5,10"` for multi-scale texture

#### `cp_texture_gray_levels` (int)
- **Default:** `256`
- **Purpose:** Gray level quantization for GLCM

#### `cp_granularity_subsample` (float)
- **Default:** `0.25`
- **Range:** 0.1-1.0
- **Purpose:** Subsampling factor for granularity computation (faster at lower values)

#### `cp_granularity_element_size` (int)
- **Default:** `10`
- **Purpose:** Structuring element radius for granularity

#### `cp_granularity_spectrum_length` (int)
- **Default:** `16`
- **Purpose:** Number of bins in granularity spectrum

#### `cp_zernike_degree` (int)
- **Default:** `9`
- **Range:** 1-20
- **Purpose:** Maximum Zernike polynomial degree

#### `cp_radial_bin_count` (int)
- **Default:** `4`
- **Range:** 2-10
- **Purpose:** Number of radial bins for distribution

#### `cp_radial_scaled` (bool)
- **Default:** `True`
- **Purpose:** Scale bins to object size (True) or use fixed pixel radius (False)

#### `cp_sizeshape_advanced` (bool)
- **Default:** `True`
- **Purpose:** Calculate advanced moment-based shape features

#### `cp_sizeshape_new_features` (bool)
- **Default:** `True`
- **Purpose:** Include non-standard features from cp_measure

#### `cp_coloc_threshold` (int)
- **Default:** `15`
- **Purpose:** Threshold percentile for colocalization analysis

### 9.7 Channel Configuration

#### `feat_channels` (str)
- **Default:** `"0"`
- **Purpose:** Channels to measure features from
- **Example:** `"0"` for single channel, `"0,1"` for two channels

#### `feat_all_channels` (bool)
- **Default:** `False`
- **Purpose:** Extract features from all available channels

#### `feat_normalize_channel` (bool)
- **Default:** `False`
- **Purpose:** Normalize intensity per channel before measurement

#### `feat_channel_prefix` (bool)
- **Default:** `True`
- **Purpose:** Include channel name prefix in feature column names

### 9.8 Timepoint Configuration

#### `feat_all_timepoints` (bool)
- **Default:** `True`
- **Purpose:** Process all timepoints

#### `feat_start_tp` (int)
- **Default:** `1`
- **Purpose:** Start timepoint (when `feat_all_timepoints=False`)

#### `feat_end_tp` (int)
- **Default:** `1`
- **Purpose:** End timepoint (when `feat_all_timepoints=False`)

#### `feat_tp_step` (int)
- **Default:** `1`
- **Purpose:** Timepoint step size (e.g., `2` = every other frame)

### 9.9 Output Configuration

#### `feat_output_format` (str)
- **Default:** `"csv"`
- **Options:** `"csv"` | `"parquet"`
- **Purpose:** Output file format

#### `feat_output_csv_compression` (str)
- **Default:** `"none"`
- **Options:** `"none"` | `"gzip"` | `"bz2"`
- **Purpose:** Compression for CSV output

#### `feat_split_tp` (bool)
- **Default:** `False`
- **Purpose:** Write separate output file per timepoint

#### `feat_include_meta` (bool)
- **Default:** `True`
- **Purpose:** Include metadata columns (timepoint, scene, etc.)

#### `feat_output_add_timestamp` (bool)
- **Default:** `False`
- **Purpose:** Add timestamp to output filename (prevents overwriting)

### 9.10 GPU Configuration

#### `feature_use_gpu` (bool)
- **Default:** `True`
- **Purpose:** Use GPU for feature computation

#### `feat_gpu_device` (list)
- **Default:** `[0]`
- **Purpose:** GPU device IDs to use (multi-select in UI)

#### `feat_gpu_batch_size` (int)
- **Default:** `1000`
- **Purpose:** Number of objects per GPU batch

#### `feat_clear_cache` (bool)
- **Default:** `False`
- **Purpose:** Clear GPU cache between timepoints (reduces OOM risk)

#### `feat_gpu_slots` (int)
- **Default:** `4`
- **Purpose:** Max concurrent GPU operations per device

#### `feat_gpu_auto_tune` (bool)
- **Default:** `True`
- **Purpose:** Automatically tune GPU slots based on available VRAM

### 9.11 Parallel Processing & Memory

#### `feat_io_workers` (int)
- **Default:** `4`
- **Range:** 1-16
- **Purpose:** I/O worker threads for loading images and masks

#### `feat_compute_workers` (int)
- **Default:** `4`
- **Range:** 1-16
- **Purpose:** Compute worker threads

#### `feat_chunk_size` (int)
- **Default:** `500`
- **Purpose:** Number of objects to process per chunk

#### `feat_prefetch` (int)
- **Default:** `2`
- **Purpose:** Prefetch queue size for data loading

#### `feat_memory_limit` (float)
- **Default:** `0.0` (auto-detect)
- **Range:** 0-256 GB
- **Purpose:** Maximum memory usage in GB (0 = auto-detect based on system)

### 9.12 Compartment Encoding

#### `feat_compartment_encoding` (str)
- **Default:** `"label"`
- **Options:** `"label"` | `"binary"`
- **Purpose:** How to encode compartment (mask) information in features

### 9.13 Control Flags

#### `feat_skip_existing` (bool)
- **Default:** `False`
- **Purpose:** Skip feature extraction if output already exists

#### `feat_debug` (bool)
- **Default:** `False`
- **Purpose:** Enable debug mode with extra logging

---

## 10. Postprocessing Parameters

### 10.1 Overview

Postprocessing converts TIFF outputs to OME-Zarr format and optionally copies results to network storage with manifest files. This stage is useful for:
- Converting to cloud-friendly chunked format (OME-Zarr)
- Copying results to shared network drives
- Generating manifest files for downstream analysis tools

### 10.2 OME-Zarr Conversion

#### `pp_enabled` (bool)
- **Default:** `False`
- **Purpose:** Enable postprocessing stage

#### `post_xy_chunk` (int)
- **Default:** `1024`
- **Range:** 256-2048
- **Purpose:** XY chunk size for Zarr output
- **Larger:** Better for sequential reads, fewer chunks
- **Smaller:** Better for random access

#### `post_z_chunk` (int)
- **Default:** `64`
- **Range:** 16-128
- **Purpose:** Z chunk size for Zarr output

#### `post_clevel` (int)
- **Default:** `1`
- **Range:** 1-9
- **Purpose:** Compression level (higher = smaller files, slower writes)

#### `post_threads` (int)
- **Default:** `8`
- **Range:** 1-16
- **Purpose:** Threads per worker for compression

#### `post_workers` (int)
- **Default:** `8`
- **Range:** 1-16
- **Purpose:** Parallel workers for conversion

#### `post_zarr_format` (str)
- **Default:** `"ome-zarr"`
- **Options:** `"ome-zarr"` | `"zarr"`
- **Purpose:** Output Zarr format variant

#### `post_output_dir_name` (str)
- **Default:** `"ZarrOut"`
- **Purpose:** Output directory name within project

#### `post_overwrite` (bool)
- **Default:** `False`
- **Purpose:** Overwrite existing Zarr outputs

### 10.3 Folder Selection

#### `pp_include_images` (bool)
- **Default:** `True`
- **Purpose:** Include image TIFF folders in conversion

#### `pp_include_masks` (bool)
- **Default:** `True`
- **Purpose:** Include mask TIFF folders in conversion

#### `pp_channel_pattern` (str)
- **Default:** `"_C(\\d+)_"`
- **Purpose:** Regex pattern to extract channel index from TIFF filenames

#### `pp_time_pattern` (str)
- **Default:** `"_T(\\d+)"`
- **Purpose:** Regex pattern to extract timepoint from TIFF filenames

### 10.4 Network Destination

#### `post_network_base` (str)
- **Default:** `""` (disabled)
- **Purpose:** Network base path for copying Zarr files (UNC path)
- **Example:** `\\\\server\\share\\microscopy\\`

#### `post_manifest_output` (str)
- **Default:** `""`
- **Purpose:** Path for manifest file output

#### `post_copy_workers` (int)
- **Default:** `8`
- **Range:** 1-16
- **Purpose:** Parallel workers for network copy

#### `post_manifest_format` (str)
- **Default:** `"yaml"`
- **Options:** `"yaml"` | `"csv"`
- **Purpose:** Manifest file format

#### `post_manifest_name` (str)
- **Default:** `""`
- **Purpose:** Short descriptor for the manifest (included in filename)

---

## 11. Parameter Tuning Guide

### 11.1 By Sample Type

#### Tall Spheroids (300+ Z-planes)

**Key parameters:**
```yaml
# Fast testing
crop_enabled: True
crop_percentage: 20
crop_xy_only: True             # Keep Z-range!

# Segmentation
anisotropy_ratio: 3.5           # Measure carefully
seg_method: "3d_flows"          # True 3D needed
seg_roi_enable: True            # Focus on spheroid
seg_roi_percentile_value: 95

# Attenuation
zatt_enabled: True
zatt_z_model: "exp"             # Uniform tissue
zatt_max_gain: 10.0
```

#### Flat Monolayers (20-30 Z-planes)

**Key parameters:**
```yaml
# Testing
crop_enabled: True              # Optional
crop_xy_only: False             # Can crop Z too

# Segmentation
anisotropy_ratio: 2.0           # Lower Z-step
seg_method: "2d_stitched"       # Fast, sufficient
seg_roi_enable: False           # Cells fill FOV

# Attenuation
zatt_enabled: False             # No depth effect
```

#### Embryos with Autofluorescence

**Key parameters:**
```yaml
# Preprocessing
blackref_enabled: True          # Essential
denoise_enabled: True
denoise_p_low: 1.0
denoise_p_high: 99.0            # Keep all signal

# Segmentation
seg_roi_enable: True
seg_roi_percentile_value: 97    # High - only tissue
seg_cellprob_threshold: -2.0    # Lower - detect dim cells
```

### 11.2 By Imaging Quality

#### Low SNR

**Key parameters:**
```yaml
# Preprocessing
denoise_enabled: True
denoise_p_low: 1.0
denoise_p_high: 99.0

# Segmentation
seg_roi_percentile_value: 90    # Lower - looser ROI
seg_flow_threshold: 0.3         # Lower - more merging
seg_cellprob_threshold: -2.0    # Lower - detect dim cells
seg_stitch_percentile_high: 90  # Compress dynamic range
```

#### High SNR

**Key parameters:**
```yaml
# Preprocessing
denoise_enabled: False          # Optional

# Segmentation
seg_roi_percentile_value: 98    # Higher - tight ROI
seg_flow_threshold: 0.5         # Higher - less merging
seg_cellprob_threshold: 0.0     # Standard
```

### 11.3 By Performance Needs

#### Fast Testing

**Key parameters:**
```yaml
# Crop
crop_enabled: True
crop_percentage: 20

# Preprocessing
denoise_enabled: False          # Skip for speed
zatt_enabled: False

# Segmentation
seg_workers: 4
seg_batch_size: 16
seg_downsample: 4               # Fastest
seg_roi_enable: False           # Skip
seg_enable_merged: False        # Skip
```

#### Production Quality

**Key parameters:**
```yaml
# No crop
crop_enabled: False

# Full preprocessing
denoise_enabled: True
zatt_enabled: True
zatt_save_plots: True           # QC everything

# Segmentation
seg_downsample: 1               # Full resolution
seg_enable_merged: True         # Catch divisions
seg_save_roi_visualization: True
seg_verbose_logging: True
```

---

## 12. Common Issues & Solutions

### Over-segmentation (too many cells)

**Symptoms:** Single cells split into multiple objects

**Solutions:**
- Increase `seg_flow_threshold` (0.4 → 0.5 → 0.6)
- Check anisotropy_ratio (wrong value causes artifacts)
- If using 2d_stitched: Try 3d_flows
- Increase `seg_min_size` (filter small fragments)

### Under-segmentation (cells merged)

**Symptoms:** Multiple cells labeled as one

**Solutions:**
- Decrease `seg_flow_threshold` (0.4 → 0.3 → 0.2)
- Enable merged detection: `seg_enable_merged: True`
- Check image quality (maybe denoise needed)
- Try different segmentation method (2d vs 3d)

### Missing dim cells

**Symptoms:** Faint cells not detected

**Solutions:**
- Decrease `seg_cellprob_threshold` (0.0 → -2.0 → -4.0)
- Enable denoising if not already
- Adjust preprocessing percentiles (lower p_high)
- Check ROI detection (may be excluding cells)

### False positives (background noise labeled)

**Symptoms:** Non-cell objects segmented

**Solutions:**
- Increase `seg_cellprob_threshold` (0.0 → 1.0 → 2.0)
- Increase `seg_min_size` (remove small objects)
- Increase `seg_min_z_slices` (require Z-continuity)
- Enable object filtering: `seg_obj_filtering: True`

### Attenuation artifacts

**Symptoms:** Weird intensity patterns after z-correction

**Solutions:**
- Check max_gain not exceeded: Review `z_time_gains.csv`
- Reduce `zatt_max_gain` (10.0 → 6.0)
- Try moving average: `zatt_z_model: "ma"`
- Ensure BR subtraction ran first
- Check raw data quality (maybe signal truly gone)

### Memory errors / OOM

**Symptoms:** Out-of-memory crashes

**Solutions:**
- Reduce `seg_batch_size` (8 → 4 → 2)
- Reduce `seg_workers` (6 → 2 → 1)
- Increase `zatt_z_chunk` (32 → 16)
- Enable cropping for testing
- Use CPU instead of GPU (last resort)

### Slow processing

**Symptoms:** Takes too long

**Solutions:**
- Enable cropping: `crop_enabled: True, crop_percentage: 20`
- Increase downsample: `seg_downsample: 4`
- Reduce workers (paradoxically can help if memory-bound)
- Skip optional steps (merged detection, ROI, denoising)
- Use GPU if available
- Process fewer timepoints for testing

---

## 13. Appendices

### 13.A Parameter Quick Reference

**Load Data (11 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `raw` | `""` | File path |
| `project_root` | `"project/"` | Directory path |
| `scene` | `""` | `""`, `"0"`, `"all"`, `"0-2"` |
| `tp_range` | `""` | `""`, `"0-10"`, `"5"` |
| `nuclei_channel_index` | `0` | 0-10 |
| `cyto_channel_index` | `1` | 0-10 |
| `voxel_size_xy_um`, `voxel_size_z_um` | Auto | 0.1-10.0 µm |
| `io_workers` | `8` | 1-32 |
| `cpu_workers` | `4` | 1-16 |
| `gpu_workers` | `2` | 1-8 |
| `denoise_save_raw` | `True` | Boolean |

**Crop (14 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `crop_enabled` | `False` | Boolean |
| `crop_percentage` | `20` | 10-50% |
| `crop_xy_only` | `True` | Boolean |
| `crop_use_gpu` | `True` | Boolean |
| `crop_roi_channel` | `0` | 0-10 |
| `crop_min_component_pct` | `5.0` | 1.0-20.0 |
| `crop_threshold_mode` | `"Auto (robust)"` | `Auto`, `Percentile`, `Manual` |
| `crop_[z/y/x]_min/max` | Auto | Calculated |

**Black Reference (13 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `blackref_enabled` | `False` | Boolean |
| `blackref_auto_detect` | `True` | Boolean |
| `blackref_nd2_pattern` | `"*_BR*"` | Glob pattern |
| `blackref_manual_ch[0-2]` | `""` | File paths |
| `blackref_workers` | `8` | 1-32 |
| `blackref_save_projections` | `True` | Boolean |
| `blackref_compression` | `"zlib"` | `zlib`, `lzw`, `none` |

**Z-Attenuation (20 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `zatt_enabled` | `False` | Boolean |
| `zatt_use_gpu` | `True` | Boolean |
| `zatt_z_model` | `"exp"` | `exp`, `ma`, `none` |
| `zatt_time_model` | `"auto"` | `auto`, `exp`, `ma`, `none` |
| `zatt_max_gain` | `10.0` | 2.0-20.0 |
| `zatt_boost_only_z` | `True` | Boolean |
| `zatt_boost_only_t` | `True` | Boolean |
| `zatt_target_percentile` | `60.0` | 50.0-90.0 |

**Denoise (19 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `denoise_enabled` | `True` | Boolean |
| `denoise_method` | `"Dynamic Rescaling"` | `Dynamic`, `Constant` |
| `denoise_norm` | `"percentile"` | `none`, `minmax`, `percentile` |
| `denoise_p_low` | `1.0` | 0.1-5.0 |
| `denoise_p_high` | `99.0` | 95.0-99.9 |
| `denoise_black_offset` | `100` | 0-500 (auto 0 if BR) |
| `denoise_max_workers` | `4` | 1-16 |
| `denoise_channels` | `"0"` | `"0"`, `"0,1"`, `"all"` |
| `cp3_env_type` | `"uv"` | `conda`, `uv`, `venv`, `direct` |
| `cp3_env_name` | `"bfs2-cp3"` | Conda env name |
| `cp3_env_path` | `".venv-cp3"` | venv/uv path |

**Segmentation (100+ parameters - see Section 7)**

**Tracking (35+ parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `track_method` | `"hybrid"` | `overlap`, `hungarian`, `hybrid` |
| `track_search_radius` | `"auto"` | `auto` or numeric |
| `track_dist_weight_in_cost` | `0.03` | 0.0-1.0 |
| `track_max_jump_factor` | `1.8` | 1.0-5.0 |
| `track_gap_frames` | `2` | 0-10 |
| `track_allow_division` | `False` | Boolean |
| `track_min_length` | `3` | 2-20 |
| `track_workers` | `4` | 1-16 |
| `track_output_format` | `"csv"` | `csv`, `parquet` |

**Feature Extraction (45+ parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `feat_gpu_basic_enabled` | `True` | Boolean |
| `feat_cp_enabled` | `False` | Boolean |
| `cp_enable_intensity` | `False` | Boolean |
| `cp_enable_sizeshape` | `False` | Boolean |
| `cp_enable_texture` | `False` | Boolean |
| `feat_output_format` | `"csv"` | `csv`, `parquet` |
| `feat_io_workers` | `4` | 1-16 |
| `feat_compute_workers` | `4` | 1-16 |

**Postprocessing (17 parameters)**
| Parameter | Default | Range/Options |
|-----------|---------|---------------|
| `pp_enabled` | `False` | Boolean |
| `post_xy_chunk` | `1024` | 256-2048 |
| `post_z_chunk` | `64` | 16-128 |
| `post_clevel` | `1` | 1-9 |
| `post_workers` | `8` | 1-16 |
| `post_zarr_format` | `"ome-zarr"` | `ome-zarr`, `zarr` |
| `post_network_base` | `""` | UNC path |
| `post_manifest_format` | `"yaml"` | `yaml`, `csv` |

### 13.B File Format Specifications

**Supported input formats:**
- **ND2** (Nikon): Multi-scene, multi-channel, timeseries
- **CZI** (Zeiss): Full metadata support
- **OME-TIFF**: Open standard, multi-dimensional
- **TIFF**: Multi-page, 3D+time stacks

**Output formats:**
- Segmentation masks: 16-bit TIFF (labels as integers)
- Features: CSV or Parquet tables
- Tracking: CSV or Parquet with track IDs
- QC plots: PDF
- Postprocessing: OME-Zarr (chunked, compressed)
- Manifests: YAML or CSV

### 13.C Computational Requirements

**Minimum:**
- CPU: 4 cores, 16 GB RAM
- GPU: Optional (10×+ speedup)
- Storage: 2× input size for outputs

**Recommended:**
- CPU: 8+ cores, 64 GB RAM
- GPU: NVIDIA 8+ GB VRAM (RTX 3070 or better)
- Storage: 5× input size (with QC outputs)

**Performance estimates (2048×2048×100, 100 timepoints):**
| Step | CPU Time | GPU Time |
|------|----------|----------|
| Denoise | 30 min | 5 min |
| Segment | 2 hr | 15 min |
| Track | 10 min | 10 min |
| Features | 20 min | 20 min |

### 13.D Glossary

- **Anisotropy:** Ratio of Z-step to XY pixel size
- **Black Reference (BR):** Camera fixed pattern noise image
- **Cellpose:** Deep learning segmentation algorithm (BFS2 uses Cellpose 4)
- **CP-SAM (cpsam):** Cellpose 4 generalist model based on Segment Anything Model - works for both nuclei and cytoplasm
- **Flow threshold:** Cellpose parameter controlling cell boundaries
- **IoU:** Intersection over Union - overlap metric for tracking
- **OME-Zarr:** Open Microscopy Environment chunked array format for cloud-friendly storage
- **Photobleaching:** Fluorophore degradation over time
- **ROI:** Region of Interest (tissue-containing region)
- **Z-attenuation:** Depth-dependent signal loss
- **Voxel:** 3D pixel

---

## Document Information

**Version:** 2.1.0
**Document Date:** 2026-03-08
**Software:** BFS2 (Bioimage Feature Suite 2)
**Contact:** See repository documentation for support

**Citation:** If you use BFS2 in your research, please cite [publication details].

**License:** [License information]

---

**End of BFS2 Parameter Guide**
