# BFS2: Bioimage Feature Suite 2

[![Tests](https://github.com/AllenCell/biofile-segmentation/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/AllenCell/biofile-segmentation/actions/workflows/test.yml)
[![Coverage](https://codecov.io/gh/AllenCell/biofile-segmentation/branch/main/graph/badge.svg)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Documentation](https://github.com/AllenCell/biofile-segmentation/workflows/Deploy%20Documentation/badge.svg)](https://allencell.github.io/biofile-segmentation/)
[![Python](https://img.shields.io/badge/python-3.13--3.14-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ghcr.io-blue?logo=docker)](https://github.com/AllenCell/biofile-segmentation/pkgs/container/bfs2-gpu)

**BFS2** is a comprehensive pipeline for 3D bioimage analysis, specializing in nuclei and cell segmentation, tracking, and feature extraction from microscopy data.

---

## Key Features

- **Advanced Segmentation from Organelle to Tissue Scales**: Cellpose 4 with TensorRT acceleration for nuclei/cell segmentation, translation-equivariant tiling on by default (`seg_tile_grid=anchored`), and Nellie (discrete instance mask), MegaSeg or SubCellSeg (semantic binary mask) for 2D/3D structure segmentation, feature extractions, classification, and capable of tracking discrete organelles over timelapses. Custom Cellpose weights load from a folder or from an `https://` or `s3://` URL, verified and cached
- **Claude Assistant in the GUI**: describe your data in plain language and Claude, run through your local Claude Code, inspects your data through BFS2's own tools, sets up each page with reasons and evidence, tests settings on a subset and runs the pipeline by pressing the app's own buttons while you watch. Every run is logged to memory so Claude reuses what worked, shipped recipes carry their authors' reviewed guidance, `bfs memory export/merge` moves that memory between workstations, and every change can be undone ([setup](docs/claude-assistant.md))
- **Label-Free Prediction**: Brightfield-to-fluorescence virtual staining using CytoDL DynUNet models with PyTorch and TensorRT backends; the input is resampled to the model's z spacing (`lf_model_voxel_z_um`), and models trained with neighbouring timepoints as context are supported (`lf_temporal_context`)
- **Intelligent Denoising**: Cellpose 3 denoising in an isolated environment, with denoise normalisation matched across projects so plates denoised separately stay comparable
- **GPU-Accelerated Processing**: Dual-GPU support with per-stage device selection, CUDA-optimized tracking and feature extraction
- **GUI + Headless Parity**: Optimize parameters interactively in the Streamlit GUI, then run identical settings headlessly on large batches via CLI
- **Comprehensive Tracking**: Nucleus tracking with mitosis detection, gap closing, a learned division veto, and optional corrective passes (fragment rejoin, merge-split, mitotic resplit, bead filtering with stage-drift fiducials); tracking profiles detected from the acquisition (lattice light sheet) or picked by hand (`mouse_organoid`); a curated lineage CSV can override the tracker's result; scales to a million nuclei per frame
- **Large Volumes**: out-of-core 3-D segmentation, measured on a 1.06-teravoxel volume on one GPU, and out-of-core tracking of 1-teravoxel frames; preprocessing, features, classification and OME-Zarr conversion stream 100+ gigavoxel volumes with bounded memory. Segmentation and tracking need their out-of-core settings turned on ([large-volume setup](docs/docker-beaker.md#volumes-larger-than-memory))
- **Rich Feature Extraction**: 50+ morphological, intensity, and texture features with CellProfiler measure integration, plus optional self-supervised image embeddings (DINOv2 per field of view or object, CellDINO-3D per 3-D object)
- **Cell Painting Plates and Profiling**: multi-well plates of 2-D or z-stack images run through every stage with plate, well and perturbation columns on each object; `bfs profile` builds well-level profiles and scores perturbation retrieval ([guide](docs/workflows/cell-painting-plates.md))
- **OME-Zarr Postprocessing**: Auto-discovery and conversion of all output folders (preprocessed, segmented, tracked, label-free) to OME-Zarr with manifest generation
- **Multi-Format Support**: ND2, CZI, OME-TIFF, standard TIFF, TIFF folders, Zeiss LSM, OME-Zarr and DeltaVision (`.dv`/`.r3d`) out of the box; Leica LIF, 3i Slidebook and ~32 more via opt-in extras (`bfs formats` lists what your install reads)
- **Scalable Batch Processing**: CSV-driven file lists with per-file scene/timepoint overrides, automatic timepoint clamping for heterogeneous datasets
- **Measured Performance**: 35–40× faster segmentation than the Cellpose default configuration, with peak VRAM down from 15.6 GB to 8.8–10.7 GB — reproducible via `scripts/benchmark_performance.py` ([results](docs/performance-benchmark.md))
- **Custom Model Training**: Fine-tune Cellpose segmentation and label-free (brightfield-to-fluorescence) models from the CLI, with sweeps and checkpoint selection; cut, review in napari and stage clean fine-tuning crops (`bfs make_train_crops` / `review_train_crops` / `stage_train_crops`)
- **Annotation in napari**: a cell-phenotype annotator for classifier training, a shared membrane-boundary annotator for comparing raw and restored masks (`bfs review-membranes`), and a case-by-case tracking reviewer for divisions and identity breaks across one or more trackers (`bfs review-tracks`)
- **Recipes and Example Datasets**: every training recipe has a runnable synthetic example (`bfs examples`), and `bfs recipes` lists, checks, prepares and exports recipes bound to their example datasets (<!-- stat:recipes -->10<!-- /stat --> recipes ship with BFS2, each bound to its example data: <!-- stat:recipes_validated -->4<!-- /stat --> validated by full runs on that data and <!-- stat:recipes_draft -->6<!-- /stat --> drafts awaiting their authors' validation)
- **Background Jobs**: GUI stage runs continue on a server-side job, so reloading or closing the browser tab no longer stops them
- **Well-Documented**: <!-- stat:params -->900+<!-- /stat --> parameters with detailed guides and examples (auto-generated from the canonical schema)
- **Reproducible Publication**: `reproducibility/` holds one guide per figure group of the BFS paper, from raw data to the published display item ([start here](reproducibility/QUICKSTART.md))
- **Thoroughly Tested**: <!-- stat:test_functions -->17,000+<!-- /stat --> test functions across unit, integration, GUI, and self-hosted GPU suites

---

## Quick Start

### Installation

Download the BFS2 installer — no Python, Git, or command line experience needed:

| Platform | Download |
|----------|----------|
| **Windows** | [BFS2-Installer.exe](https://github.com/AllenCell/biofile-segmentation/releases/latest/download/BFS2-Installer.exe) |
| **Linux** | [BFS2-Installer](https://github.com/AllenCell/biofile-segmentation/releases/latest/download/BFS2-Installer) |

#### Windows Installation

1. **Download** `BFS2-Installer.exe` from the link above
2. **Unblock it if the build is unsigned** — Windows tags every download with mark-of-the-web, and for an unsigned binary SmartScreen blocks the launch. Double-clicking a blocked file does **nothing at all** (no window, no error), so check and unblock first:
   ```powershell
   # Signed? Status "Valid" means you can skip the next step.
   Get-AuthenticodeSignature "$HOME\Downloads\BFS2-Installer.exe" | Select-Object Status, SignerCertificate
   ```
   ```powershell
   Unblock-File "$HOME\Downloads\BFS2-Installer.exe"
   ```
   or right-click → **Properties** → tick **Unblock** → **OK**. While builds are unsigned this is needed for every new download, since mark-of-the-web travels with the file. See [docs/code-signing.md](docs/code-signing.md).
3. **Double-click** `BFS2-Installer.exe` to launch the graphical installer
   - If SmartScreen still warns, click **"More info"** then **"Run anyway"**
4. **Configure your options** in the installer window:
   - **Install directory**: Where BFS2 will be installed (default: `C:\Users\<you>\BFS2`)
   - **Python version**: 3.13 (recommended)
   - **GPU support**: Check if you have an NVIDIA GPU with CUDA (6GB+ VRAM recommended)
   - **CP3 denoising**: Check to install the Cellpose 3 denoising environment (optional)
   - **Dev tools**: Check if you plan to develop/contribute to BFS2
5. **Click "Install"** and wait for the process to complete (5-15 minutes depending on options)
6. **Launch BFS2** from the Start Menu or the **BFS2** Desktop shortcut. It opens in its own window (Microsoft Edge, or Chrome if Edge is missing), with the server running in a minimized console -- close that console to quit. Set `BFS2_UI_WINDOW=tab` to get a normal browser tab instead
7. **Uninstall** from **Settings > Apps > BFS2**; it removes only the install folder, its shortcuts and the Settings entry

**CLI mode** (for automated/headless installs):
```powershell
# Download and run with default settings
.\BFS2-Installer.exe --no-gui

# Custom options
.\BFS2-Installer.exe --no-gui --install-dir D:\BFS2 --no-gpu --no-cp3
```

#### Linux Installation

1. **Download** the `BFS2-Installer` binary from the link above
2. **Make it executable** and run:
   ```bash
   chmod +x BFS2-Installer
   ./BFS2-Installer
   ```
   - If a display is available, the graphical installer will launch
   - On headless servers, it automatically falls back to CLI mode
3. **Configure your options** (same as Windows above):
   - Install directory (default: `~/BFS2`)
   - Python version: 3.13 (recommended) or 3.14
   - GPU support, CP3 denoising, dev tools
4. **Click "Install"** (GUI) or follow the prompts (CLI) — 5-15 minutes
5. **Launch BFS2**:
   ```bash
   ./bfs2-ui.sh
   ```

**CLI mode** (recommended for servers without a display):
```bash
# Default settings (GPU + CP3 denoising)
./BFS2-Installer --no-gui

# CPU-only, skip denoising
./BFS2-Installer --no-gui --install-dir /opt/bfs2 --no-gpu --no-cp3

# Custom Python version with dev tools
./BFS2-Installer --no-gui --python 3.14 --dev
```

#### What the Installer Does

The installer automates the entire setup process:
1. Downloads and installs the `uv` package manager (fast, Rust-based)
2. Clones the BFS2 repository (or uses bundled source for offline installs)
3. Creates a Python virtual environment with the selected version
4. Installs all BFS2 dependencies (including GPU packages if selected)
5. Optionally creates a separate Cellpose 3 environment for denoising
6. Generates launch scripts (`bfs2-ui.bat`/`bfs2-ui.sh` for GUI, `bfs2-cli.bat`/`bfs2-cli.sh` for headless)

#### After Installation

| Task | Windows | Linux |
|------|---------|-------|
| **Launch GUI** | Start Menu or Desktop > **BFS2** (or `bfs2-ui.exe`) | `./bfs2-ui.sh` |
| **Run headless** | `bfs2-cli.bat batch params.csv files.csv` | `./bfs2-cli.sh batch params.csv files.csv` |
| **Update BFS2** | Re-run the installer in the same directory | Re-run the installer in the same directory |

> **Other install methods** (install scripts, manual uv, conda): See the **[Installation Guide](docs/installation.md)** for all options.

### Step-by-Step Workflows

End-to-end walkthroughs of every primary BFS2 workflow — pick one and follow it click-by-click or copy-paste. Each ships as both Markdown (which GitHub renders inline below) and a styled HTML page (served from the GitHub Pages site so you can preview the design-system version without cloning).

**Generic pipelines**

| Workflow | Markdown | Rendered HTML |
|---|---|---|
| Workflows overview | [view](docs/workflows/index.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/home.html) |
| GUI to Headless Batch | [view](docs/workflows/gui-to-batch.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/gui-to-batch.html) |
| Single-File Pipeline | [view](docs/workflows/single-file-pipeline.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/single-file-pipeline.html) |
| Individual Stages and Resume | [view](docs/workflows/individual-stages-resume.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/individual-stages-resume.html) |
| Direct CLI (no CSV) | [view](docs/workflows/direct-cli.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/direct-cli.html) |
| Python API and FastAPI Service | [view](docs/workflows/python-api-and-service.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/python-api-and-service.html) |
| Analytics (cross-run feature catalog) | [view](docs/workflows/analytics.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/analytics.html) |

**Modality-specific training recipes**

All <!-- stat:recipes -->10<!-- /stat --> recipes include portable synthetic datasets, ready-to-use file lists and parameter CSVs. Run `bfs examples prepare bfs-examples`, then `bfs examples dry-run bfs-examples` to execute and verify their CPU exercises. See the [example instructions](docs/workflows/training/index.md#run-the-follow-along-examples) for expected outputs and model stages that are not run.

| Recipe | Markdown | Rendered HTML |
|---|---|---|
| Training overview and progress board | [view](docs/workflows/training/index.md) | [progress board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) |
| 40x 3D spinning-disk confocal — segmentation and tracking | [view](docs/workflows/training/40x-spinning-disk-seg-track.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/40x-spinning-disk-seg-track.html) |
| Cell mitotic classification | [view](docs/workflows/training/mitotic-classification.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/mitotic-classification.html) |
| Zeiss 20x label-free — segmentation, cell count, axial epithelium thickness | [view](docs/workflows/training/zeiss-20x-labelfree-epithelium.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/zeiss-20x-labelfree-epithelium.html) |
| Label-free fine-tune — nuclei | [view](docs/workflows/training/labelfree-finetune-nuclei.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-nuclei.html) |
| Label-free fine-tune — cell / membrane | [view](docs/workflows/training/labelfree-finetune-cell.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-cell.html) |
| Lattice light sheet — segmentation and tracking | [view](docs/workflows/training/lls-seg-track.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/lls-seg-track.html) |
| 3D fixed-cell immunostain analysis | [view](docs/workflows/training/fixed-cell-immunostain.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/fixed-cell-immunostain.html) |
| 3D segmentation and Cell Sorting Kinetics | [view](docs/workflows/training/seg-cell-sorting-plugin.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/seg-cell-sorting-plugin.html) |
| 3D spheroid thickness pipeline with VAST export | [view](docs/workflows/training/3d-spheroid-thickness-pipeline.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/3d-spheroid-thickness-pipeline.html) |
| Pipeline tuning — a reproducible segmentation parameter sweep | [view](docs/workflows/training/tune-grid-search.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/tune-grid-search.html) |

**Model fine-tuning**

Fine-tune a custom Cellpose model on your own 3D masks — 3D→2D slicing, class-aware sampling, slice/volumetric evaluation, and a learning-curve sweep — then use it in `bfs segment`. Label-free (brightfield-to-fluorescence) models are fine-tuned separately with `bfs train_labelfree`.

| Guide | Markdown | Rendered HTML |
|---|---|---|
| Fine-Tuning Cellpose Models | [view](docs/cellpose-finetuning.md) | [view](https://allencell.github.io/biofile-segmentation/latest/cellpose-finetuning/) |
| Fine-Tuning Label-free Models — nuclei | [view](docs/workflows/training/labelfree-finetune-nuclei.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-nuclei.html) |
| Fine-Tuning Label-free Models — cell / membrane | [view](docs/workflows/training/labelfree-finetune-cell.md) | [view](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-cell.html) |

> **Why two columns.** GitHub's web UI shows committed `.html` files as raw source code, not rendered pages. The "Rendered HTML" links point at the GitHub Pages site at <https://allencell.github.io/biofile-segmentation/> — `latest` is an alias for whichever release is current (and tracks `dev` between releases). The Pages site is deployed by `.github/workflows/docs.yml` on every push to `main`, with frozen per-release snapshots from `release-please.yml`'s `build-versioned-docs` job on each tag. The Pages site is publicly viewable; the source repo remains private. Click "Suggest an edit" or "Report a problem" on any rendered page to propose changes — the docs evolve with the codebase.

### Quick Python API Example

```python
from pathlib import Path

from bfs2.api import run_segmentation
from bfs2.types.requests import SegmentationRequest

request = SegmentationRequest(
    # A folder holding one scene's preprocessed TIFFs directly
    input_path=Path("/path/to/project/preprocessed/Raw_Crop/experiment_001_S0"),
    output_dir=Path("/path/to/project"),  # absolute; masks are written straight here
    channel="H2B",
    model_nuc="cpsam",
    nuclei_method="3d_flows",
    use_gpu=True,
)
result = run_segmentation(request)
if result.success:
    print(f"Segmented {result.num_objects} objects")
```

Choose 2-D or 3-D segmentation with `nuclei_method`: `"2d_stitched"` (the default) or
`"3d_flows"`. Settings are per compartment: `model_nuc`, `nuclei_method` and the other
`nuclei_*` fields for nuclei, and their `cell_*` twins for whole cells (with `run_cyto=True`).
`use_3d=True` is an alternative to `nuclei_method="3d_flows"`; passing `use_3d=False` with
`nuclei_method="3d_flows"` is an error.
More examples, including tracking and the REST service:
[Python API and FastAPI Service](docs/workflows/python-api-and-service.md).

---

## System Requirements

### Minimum Requirements
- **OS**: Windows 10+, Ubuntu 20.04+
- **Python**: 3.13, 3.14, or 3.14t (installer downloads automatically)
- **RAM**: 32GB minimum 64-128GB+ for large datasets
- **Storage**: 10GB+ for software and models

### Supported Python Versions

| Version | Status | Notes |
|---------|--------|-------|
| 3.13 | Recommended | Best balance of features and stability; the only version CI tests against |
| 3.14 | Supported | Latest Python features |
| 3.14t | Experimental | Free-threading (GIL disabled). Torch 2.15.0 and `cupy-cuda13x` 14.2+ ship `cp314t` wheels on PyPI. Where PyPI has no `cp314t` wheel, the installer pre-installs a prebuilt, SHA256-pinned one instead of source-building. On **Windows and Linux (x86-64)**: `pylibCZIrw`, `opencv-python-headless`, `centrosome`, `zstandard`, `duckdb`, `google-crc32c`, the TensorRT 11.4 Python bindings, and PySide6 6.12.0 for the napari viewer (`shiboken6` + `PySide6_Essentials`, source-built for `cp314t`, since Qt for Python publishes only abi3 wheels). **Windows only**: `pywin32`, `mahotas`, `triton-windows` 3.9. On other architectures the napari GUI layer and TensorRT are unavailable on 3.14t, so use 3.13 there. Some of these packages have not declared free-threading safety yet, so CPython re-enables the GIL when they are imported. |

### GPU Requirements (Recommended)
- **GPU**: NVIDIA GPU with 6GB+ VRAM (compute capability >= 6.0)
- **CUDA**: PyTorch 2.15.0 CUDA 13.4 wheels (`cu134`), the only GPU build
- **Drivers**:
  - **R580+ is the minimum.** CUDA 13.x minor version compatibility lets any R580+ driver run the CUDA 13.4 build, including R580 drivers that report CUDA 13.0 (such as the Beaker H200 nodes' 580.105.08)
  - CUDA 12.x drivers (below R580) are not supported. Update before installing — download the latest NVIDIA driver at <https://www.nvidia.com/Download/index.aspx>
- **Driver detection**: the installer runs `nvidia-smi --query-gpu=driver_version` at install time and stops with an upgrade message on a driver below R580.

### No Pre-installed Python Required
The installer uses `uv` which automatically downloads and manages Python versions.

---

## Features Overview

### Preprocessing Pipeline

**Denoising** (Cellpose 3)
- Self-calibrated intensity recast by default (`denoise_method=selfcal`: measured once per position and held across timepoints; `selfcal_reference_tp` pins the timepoint it is measured on), or dynamic or constant rescaling, with an optional dynamic baseline that follows drift from a reference timepoint
- Cross-project normalisation: `bfs denoise_profile` samples a file list, a scene range or several project roots and matches the denoise constants across them (`denoise_profile_*` parameters)
- TensorRT inference (`denoise_use_tensorrt`, default on), and an optional GPU tiler (`denoise_gpu_tiler`, default off) that moves Cellpose's tiling and averaging off the CPU
- Multi-channel support
- Parallel processing across timepoints

**Black Reference Subtraction**
- Auto-detection of dark frame files
- Camera-specific noise removal
- Multi-channel support

**Z-Attenuation Correction**
- Depth-dependent signal recovery
- Photobleaching correction
- GPU-accelerated computation

**3D Bounding Box Cropping**
- Automatic ROI detection with configurable channel selection
- Tunable padding (Z, Y, X) and percentile thresholds
- Shared crop coordinates across all preprocessing steps
- Bandwidth optimization for network-mounted data

**Label-Free Prediction**
- Brightfield-to-fluorescence virtual staining (nuclei and cell membrane)
- CytoDL-trained MONAI DynUNet models
- TensorRT (`label_free_backend=tensorrt`, the default) and PyTorch inference backends. An engine is used only after it matches PyTorch in a verification pass
- Per-channel rescaling with configurable min/max
- Input resampled along z to the spacing the model was trained at (`lf_model_voxel_z_um`), and the prediction resampled back
- Temporal context (`lf_temporal_context`): the model takes the brightfield frames on each side of a timepoint as extra input channels; it must match the checkpoint (`bfs train_labelfree --temporal-context`)
- Virtual channels (C2: nuclei, C3: cell) available throughout pipeline

### Segmentation

**Cellpose 4 Integration**
- 2D stitched and 3D flow methods
- Translation-equivariant segmentation (`seg_tile_grid=anchored`, the default): tiles sit on a fixed lattice in absolute coordinates, so a nucleus segments the same way wherever the ROI crop places it. `seg_tile_grid=cellpose` restores Cellpose's own tiling
- Bounded-memory 3-D segmentation, with an out-of-core path for volumes larger than RAM (`seg_ooc_dir`; the RAM budget `seg_ooc_ram_gb` defaults to a quarter of the available RAM, at least 16 GiB; under a cgroup memory limit, such as a container, the available RAM is capped at the cgroup's headroom and the floor at half of it. The budget changes only buffer sizes, never the masks)
- The Cellpose batch (`seg_batch_size`) is fitted to the GPU: a card that cannot hold it runs the largest power of two that fits, with a warning
- Mask TIFFs past 4 GiB are written as BigTIFF
- ROI detection time limit (`seg_roi_timeout`, `seg_skip_roi_if_slow`) in both the in-RAM and out-of-core paths; `seg_roi_extend_dim_edges` reproduces the ROI of runs made before 2.37.2
- Nucleus/cell boundary harmonization (`seg_boundary_mode`: `none`, `shave`, `reassign`, or `expand_cells`, which grows each cell to contain its matched nucleus; out-of-core runs support `none` and `expand_cells`)
- Custom model support with TensorRT compilation; `seg_model_nuc` and `seg_model_cyto` also take an `https://`, `http://` or `s3://` URL of a weights file, downloaded once, checked against an optional `#sha256=` and cached
- TensorRT engines that match PyTorch: reduced-precision engines keep norms, softmax and GELU in fp32, and `seg_tensorrt_exact` (default off) builds the dino models as an fp32 engine with fp16 attention, whose object counts match PyTorch fp32 on dim raw stacks (about +69% segmentation time for cpdino, +23% for cpdino-vitb). `seg_use_bfloat16` defaults off so PyTorch inference matches TensorRT
- ROI detection with configurable channel selection (including label-free channels)
- Brightfield-excluded max projection for ROI bounding box
- Merged nuclei detection and re-segmentation
- Fragment merge for over-segmented nuclei (`seg_merge_fragments`), streamed over z-slabs so it also runs out of core; `bfs merge_fragments` applies it to saved masks
- Opt-in mitotic mask correction for strongly anisotropic data (`seg_mitotic_correction`): joins a mitotic figure's pieces, returns flow-bleed plane pieces, joins a cut nucleus and splits stacked nuclei before tracking
- Multi-colony (multi-ROI) support
- Dual-GPU support with per-stage device selection

**Structure Segmentation (Nellie, MegaSeg, SubCellSeg)**
- Runs alongside Cellpose nuclei/cell segmentation (not instead of); engine chosen by `seg_structure_model` (`nellie`, `megaseg` or `subcellseg`)
- [SubCellSeg](https://github.com/AllenCell/SubCellSeg), MegaSeg's successor, is one 3D model trained on 13 tagged structures; its released weights download into `subcellseg_model_path` on first use, and with `seg_structure_debris_filter` set to `none` its masks match `subcellseg predict` (paper inference settings); the default `cell` filter drops predicted objects that touch no cell
- Masks are written per input and engine (`segmented/<input>_<engine>/`), and features include a per-structure-object table
- Optional organelle and branch tracking over time (`seg_nellie_track`)
- Multi-scale Frangi filtering for organelle detection
- Adaptive thresholding for organelle instance labels
- Skeletonization for branch-level sub-organelle labels
- Configurable label level: organelle instances or branch segments
- Enable via `seg_structure_enable` parameter

### Tracking

**Frame Linking**
- Hungarian assignment on an overlap + distance cost (`track_method=overlap`; `hungarian` and `hybrid` are older names for the same matcher)
- Physical-unit distance metrics (micrometers)

**Advanced Capabilities**
- Mitosis detection, with a learned division veto
- Gap closing (missing detections)
- Track length filtering
- Cost function customization
- Corrective passes, each off by default and all planned from the first tracking pass, then applied in one re-track: `track_fragment_correction`, `track_fragment_rejoin`, `track_merge_split`, and `track_bead_filter` (which keeps the best fiducial beads as stage-drift references)
- Mitotic resplit (`track_mitotic_resplit`): gives a mitotic nucleus back the chromatin segmentation handed to a touching neighbour, then tracks again
- Division cleanup: divisions whose daughter re-fuses into its sister are dropped and stolen daughters returned; `track_division_birth_order` resolves a mother with more than two daughters by birth order
- Tracking profiles (`track_profile`): `auto` applies the `lattice` profile to Zeiss lattice light-sheet data, changing only settings still at their defaults; `mouse_organoid` (H2B light-sheet organoids, includes the mitotic resplit) is applied only when you choose it
- Curated lineage override (`track_lineage_override_csv`): a reviewed `object_id_to_track_id.csv` replaces the tracker's assignments and parents in every output, tracked masks included
- Scales to a million nuclei per frame and to frames larger than memory
- Output format: CSV (default), Parquet, or HDF5; geff export for luxar (`bfs luxar_tracks`, with `bfs luxar_qc` to check splat fits per nucleus)
- Cell Tracking Challenge export and a BFS vs HOCT benchmark (`scripts/benchmark_ctc_tracking.py`)

### Feature Extraction

**50+ Measurements per Nucleus**
- Morphology: volume, surface area, sphericity, elongation
- Intensity: mean, median, std, percentiles (per channel)
- Texture: Haralick features, contrast, correlation
- Position: centroid (X, Y, Z)
- Track properties: track ID, parent/children

**CellProfiler Measurements (cp_measure)**
- Full integration with cp_measure package
- Type 1: Intensity, Size/Shape, Texture, Granularity, Radial Distribution, Zernike
- Type 2: Colocalization (Pearson, Manders, Costes, RWC); Costes refuses a float source image, so leave `cp_enable_costes` off for float sources
- Type 3: Multi-mask (Neighbors, Overlap)

**Image Embeddings and Plate Columns**
- Self-supervised embeddings as extra feature columns (`emb_enabled`): DINOv2 per field of view or per object, and CellDINO-3D per segmented 3-D object (`celldino3d` extra); `bfs models fetch-embedding <name>` downloads a model
- Cell Painting plates: `feat_plate_metadata_csv` adds `Metadata_Source/Batch/Plate/Well/Site` and perturbation columns to every object row

**GPU Acceleration**
- CuPy 14.2+ (`cupy-cuda13x`) with CUDA 13.x optimized measurements
- Custom CUDA kernels for GLCM texture computation
- 5-50x speedup on texture, granularity, and colocalization
- Enable via "GPU Acceleration" checkbox in GUI

### Classification (Cell Phenotyping)

**Annotate → Train → Predict**
- Annotate cells in the napari annotator against a class template
- Train on extracted features: scikit-learn models (RF, SVM, gradient boosting)
  on CPU, cuML RandomForest on Linux GPUs, or a CuPy-backed Ridge classifier
  (scikit-learn 1.8+ Array API) on Windows and Linux
- Cross-validation grouped by scene, per-class diagnostics, a ranked feature-importance CSV, and HTML training reports
- `bfs classifier-benchmark` scores feature sets (GPU features, CellProfiler, embeddings, or unions of them) head to head on the same annotations, with train-fraction subsampling for label-efficiency curves ([mitotic benchmark](docs/workflows/mitotic-classifier-benchmark.md))
- Batch prediction writes `classification/predictions.csv`, which the `classify`
  stage runs before tracking so phenotypes are available for track splitting —
  and which `bfs train` can read for class-aware training-slice sampling

### Profiling (Cell Painting Plates)

- `bfs profile`, or the `profiling` stage of `bfs batch`, turns a plate project's feature table into well-level profiles and scores perturbation retrieval (mean average precision across batches, well positions and shared targets)
- Sphering, MAD and Harmony corrections, UMAP/t-SNE maps of the profiles; needs the `profiling` extra (Harmony is in the separate `harmony` extra because harmonypy is GPL-3.0)
- See [Cell Painting Plates](docs/workflows/cell-painting-plates.md)

### Postprocessing

**OME-Zarr Conversion**
- Auto-discovers all output folders (preprocessed, segmented, tracked, label-free)
- Configurable chunking (XY, Z), compression, and Zarr format (v2/v3)
- nvCOMP GPU compression support
- Network copy to shared storage with parallel workers

**Manifest Generation**
- YAML or CSV manifests cataloguing all pipeline outputs
- Includes zarr files, feature parquets, classification outputs, and tracking CSVs
- Network path rewriting for shared storage access

### Data Viewer (Interactive Analysis)

Interactive, general-purpose exploration of tracking/feature/classification results,
fused with the image data in napari. Open it from the **Visualize** page by ticking
**"Data Viewer (interactive analysis window)"**. It needs the `analytics` extra, which the
installer includes by default (for a manual install: `uv pip install -e ".[analytics]"`).

- Runs as a **Plotly Dash app in its own native window** (via pywebview), beside napari
- Graph **any** numeric feature (e.g. object volume) vs time, color-coded by **any**
  categorical column (e.g. `predicted_class`); overlay, **trellis** small-multiples,
  histogram/box/violin/bar, and **stacked-area** class-proportion charts
- Click / box / lasso-select tracks → **Visualize in napari** filters the **same**
  persistent viewer to the selection (no relaunch)
- Lineage panel with a **Parent → daughters** or **Full tree** view: a click selects the
  whole lineage tree, cross-filters every panel and highlights the ancestry back to the founder
- Projects without tracking (e.g. fixed single-timepoint plates with segmentation, features
  and classifications) open on a feature-vs-feature scatter and an object table, and charts
  draw the filtered objects instead of tracks
- **DuckDB** backend merges `features` + `tracked` + `classification` tables (parquet,
  CSV, or a mix); works for both legacy **TIF** and **OME-Zarr** projects
- Chart types include 3-D scatter; saved views (presets) and QC filters
- Export an **interactive HTML** chart, PNG/SVG, outlier CSVs, or a **per-track MP4** (cropped orthogonal movie
  following the track, with a synced feature-vs-time playhead)

See the **[Data Viewer guide](docs/data-viewer.md)** for the walkthrough: data-type modes, filters, curve fits, plate maps, embeddings, Batch QC, exports and Ask Claude.

---

## Documentation

- **[Full Documentation](https://allencell.github.io/biofile-segmentation/)** - Complete guides and API reference
- **[Installation Guide](docs/installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](docs/quickstart.md)** - 5-minute walkthrough
- **[Ask Claude (GUI assistant)](docs/claude-assistant.md)** - Set up and use the Claude assistant in the GUI
- **[Code Signing and SmartScreen](docs/code-signing.md)** - Why Windows may block the installer, and how to unblock it
- **[Troubleshooting](docs/troubleshooting.md)** - Common install and runtime problems
- **[CLI Reference](docs/cli.md)** - Every command, and every CSV key callable from direct CLI
- **[Parameter Guide](docs/BFS2_Parameter_Guide.md)** - All <!-- stat:params -->900+<!-- /stat --> parameters explained (auto-generated)
- **[Pipeline Tuning](docs/pipeline-tuning.md)** - Grid-search tuning with `bfs tune`
- **[Performance Benchmark](docs/performance-benchmark.md)** - Measured speed/VRAM vs the Cellpose default config
- **[Docker & Beaker Guide](docs/docker-beaker.md)** - Run on local Docker or AI2 Beaker H100 clusters
- **[Fine-Tuning Cellpose Models](docs/cellpose-finetuning.md)** - Train custom segmentation models with `bfs train`
- **[Curating Fine-Tuning Crops](docs/finetune-crop-review.md)** - Cut, review and stage clean training crops
- **[Fine-Tuning Label-free Models (Nuclei)](docs/workflows/training/labelfree-finetune-nuclei.md)** and **[(Cell)](docs/workflows/training/labelfree-finetune-cell.md)** - Train brightfield-to-fluorescence models with `bfs train_labelfree`
- **[Membrane Boundary Annotation](docs/membrane-boundary-review.md)** - Shared raw/restored membrane-point review in napari
- **[Nellie Structure Tuning](docs/nellie_structure_tuning.md)** - Detailed guidance for improving structure segmentation quality and runtime
- **[Plugin System](docs/PLUGINS.md)** - Write custom postprocessing plugins (<!-- stat:plugins -->7<!-- /stat --> built-in plugins)
- **[Training Recipes](docs/workflows/training/index.md)** - Modality-specific recipes with runnable example datasets
- **[Data Viewer Guide](docs/data-viewer.md)** - Interactive track analysis + napari fusion dashboard
- **[Analytics](docs/workflows/analytics.md)** - Cross-run feature catalog and training-set export
- **[Cell Painting Plates](docs/workflows/cell-painting-plates.md)** - Plate schema, 2-D and z-stack plate loaders, embeddings and profiling
- **[CellDINO-3D Embeddings](docs/workflows/celldino3d-embeddings.md)** - One embedding vector per segmented 3-D object
- **[Mitotic Classifier Benchmark](docs/workflows/mitotic-classifier-benchmark.md)** - Feature sets compared head to head on mitotic annotations
- **[Reproducing the BFS Paper](reproducibility/QUICKSTART.md)** - Every figure and table, from raw data to the published item
- **[Changelog](docs/CHANGELOG.md)** - What changed in each release
- **[Testing Guide](docs/TESTING.md)** - For contributors and developers
- **[Environment Setup](docs/environment-setup.md)** - Dual environment configuration

---

## Usage

### Streamlit GUI

```bash
# If installed via the standalone installer:
#   Windows: Start Menu or Desktop > BFS2 (opens in its own app window)
./bfs2-ui.sh          # Linux

# Or manually:
source .venv/bin/activate   # Linux/WSL
streamlit run BFS.py
```

**Features:**
- Interactive parameter configuration
- Real-time processing feedback
- Napari visualization integration
- Parameter presets and CSV import/export
- Stage runs go to background jobs: reload or close the tab and the job keeps running; the sidebar lists running jobs with a link back to their page

### Claude Assistant (GUI)

Describe your images and what you want to measure, and Claude inspects the data, sets up
each page, tests settings on a small subset and, when you ask, runs the pipeline. You see
every widget it changes, with the old value, the new value, the reason and the evidence,
and can undo any of them.

**Setup** (once per computer, about five minutes, no WSL or programming needed; you need a
paid Claude plan or an Anthropic Console account). On Windows:

1. Click **Start**, type `PowerShell`, open **Windows PowerShell**, paste this line and
   press **Enter**. It installs Claude Code, the `claude` command BFS2 runs. Install it
   even if you already use the Claude desktop app.
   ```powershell
   irm https://claude.ai/install.ps1 | iex
   ```
2. Close PowerShell, open a new one, and check the install with `claude --version`.
3. Sign in with `claude auth login`: your browser opens a Claude sign-in page.
4. Restart BFS2 (close its window and its minimized console), open a project folder, and
   on **Home** press **Check sign-in**. Then pick a **Model** and **Effort** and press
   **Open Claude window**.

On macOS or Linux, step 1 is `curl -fsSL https://claude.ai/install.sh | bash` in
Terminal. Step-by-step instructions, what you should see at each step, other sign-in
options and troubleshooting:
**[Ask Claude to set up your analysis](docs/claude-assistant.md#setup)**.

By default Claude **drives the app**: it runs stages by pressing their buttons on the pages,
so the BFS2 tab follows it and you watch each run where you would start it yourself. Switch
**Runs** to **Run in the background** to let it start `bfs batch` runs of its own as well.

Claude can use BFS2's own tools only. It cannot run shell commands, read other files or
browse the web. `bfs assistant_mcp` serves the same tools over stdio, so a Claude Code
session on the workstation can use them too. Its memory (run logs, recipes, notes) moves
between workstations with `bfs memory export` and `bfs memory merge`.

### Python API

Run the whole pipeline from the same parameters CSV the GUI and `bfs batch` use:

```python
from pathlib import Path

from bfs2.adapters import params_to_pipeline_request
from bfs2.api import load_params_csv, run_pipeline

params = load_params_csv("/path/to/project/configs/processing_parameters.csv")
request = params_to_pipeline_request(
    params,
    input_path=Path("/data/experiment_001.nd2"),
    output_dir=Path("/path/to/project"),
)
# Stages come from the CSV's pipeline_run_* rows; the nested requests
# (request.segmentation, request.tracking, ...) can be inspected or overridden.
result = run_pipeline(request)
```

A `PipelineRequest` runs only the stages that have a nested request, so build it with
`params_to_pipeline_request` (or fill in each stage's request yourself) rather than passing
a bare `config_path`. The adapter builds requests for `preprocess`, `segment`, `features` and
`track` only: `classify`, `plugins` and `postprocess` rows in the CSV add the stage name but no
request, so `run_pipeline` skips them. Use `bfs batch` to run those stages.

### GUI-to-Headless Workflow

BFS2 is designed for a **tune-then-batch** workflow: optimize parameters interactively on a small subset using the GUI, then run identical settings headlessly on your full dataset. Every parameter you configure in the GUI is saved to `processing_parameters.csv`, and the headless CLI reads that same file — no manual translation needed.

#### Step 1: Optimize in the GUI

```bash
bfs2-ui
```

1. **Load Data** — Select your microscopy file (ND2, CZI, TIFF), set timepoint range, configure 3D bounding box crop
2. **Preprocess** — Enable black reference subtraction, Z-attenuation correction, denoising, label-free prediction. Tune parameters on 1-2 timepoints
3. **Segment** — Choose Cellpose model, adjust flow/cellprob thresholds, configure ROI detection channel. Run on a few timepoints to verify masks
4. **Features** — Select masks to measure, choose channels and metrics
5. **Track** — Configure tracking method, search radius, gap closing. Verify tracks on the test subset
6. **Postprocess** — Configure OME-Zarr conversion, manifest generation, network copy paths
7. **Save** — Click "Save" in the sidebar. All settings are written to `{project}/configs/processing_parameters.csv`

#### Step 2: Prepare the File List

Create a CSV file listing all files to process:

```csv
path,scene,tp_start,tp_end
\\server\data\experiment_01.czi,0,1,120
\\server\data\experiment_02.czi,0,1,48
\\server\data\experiment_03.nd2,0,1,200
```

The `tp_start`/`tp_end` columns are optional — if omitted, BFS2 uses the global `tp_range` from the parameters CSV. If a file has fewer timepoints than specified, BFS2 automatically clamps `tp_end` to the file's actual count.

#### Step 3: Run Headless

```bash
# Activate the environment
source .venv/bin/activate   # Linux/WSL
# or: .venv\Scripts\activate  # Windows

# Run the batch pipeline
bfs batch project/configs/processing_parameters.csv file_list.csv \
  --output-dir project/ \
  --stages preprocess,segment,features,classify,track,postprocess \
  --gpu
```

**What happens:**
- Each file in the CSV is processed through all stages sequentially
- GPU devices, model paths, ROI settings, and all other parameters match exactly what you configured in the GUI
- Preprocessing outputs go to `project/preprocessed/`, segmentation to `project/segmented/`, etc.
- Postprocessing auto-discovers all output folders and converts to OME-Zarr
- Postprocessing manifests are generated in `project/manifests/`; per-stage provenance goes to `project/performance_reports/provenance_run/`
- If a file fails, the other files continue and the failed file is skipped in later stages
- Each completed (file, stage) is checkpointed, so re-running the same command resumes where it stopped; `--force` clears the checkpoints for the selected stages

#### Headless CLI Reference

```bash
# Run specific stages only
bfs batch params.csv files.csv --output-dir out/ --stages preprocess,segment

# Run without GPU
bfs batch params.csv files.csv --output-dir out/ --stages preprocess --nogpu

# Run a single file (no CSV needed)
bfs pipeline input.nd2 --output-dir out/ --stages preprocess,segment,features,track

# Build the file list from one multi-scene file and run batch in one step
# (--selected picks scenes by name or 0-based index; --dry-run writes the file lists and stops)
bfs run --path movie.czi --selected "0,2" --params-csv params.csv --output-dir out/

# Show system info / version
bfs info
bfs version

# List the input formats this install can read (and what an unreadable one needs)
bfs formats

# Look up parameter names and defaults without opening the CSV
bfs params --stage segment --search cellprob

# Measure the ACTUAL timelapse interval from acquisition timestamps
# (the nominal interval in file metadata overstates it whenever a run fell behind)
bfs profile-timing file_list.csv

# Fine-tune a custom Cellpose model on your own 3D masks
bfs train --dataset-dirs /data/finetune/exp_a --compartment nuclei \
  --base-model cpsam --model-name H2B_3D_v1 --output-dir /analysis/finetune --gpu

# Curate fine-tuning crops: cut candidates, review them in napari, stage the accepted ones
bfs make_train_crops images/ tracked_masks/ finetune/candidates --project . --t-first 7 --t-last 300
bfs review_train_crops finetune/candidates
bfs stage_train_crops finetune/candidates finetune/train_v1

# Merge over-segmented nuclei in saved masks (writes <stem>_merged.tif beside each input without --output)
bfs merge_fragments project/segmented/Raw_Crop_3d_flows/exp_S0 --audit-csv --compression zstd

# Move the Claude assistant's memory to another workstation
bfs memory export my_bfs_memory.zip
bfs memory merge my_bfs_memory.zip

# Profile denoise statistics across projects and match their normalisation
bfs denoise_profile --help

# Recipes and runnable example datasets
bfs recipes list
bfs examples prepare bfs-examples

# Export tracks to geff for luxar, and check splat fits per nucleus
bfs luxar_tracks path/to/tracking_data.json tracks.geff --voxel-xy-um 0.145 --voxel-z-um 0.145
bfs luxar_qc --help

# Cell Painting plates: well-level profiles and retrieval scores from a project's feature table
bfs profile /analysis/plate_001

# Compare feature sets head to head on one set of annotations
bfs classifier-benchmark --help

# Batch-effect QC report across scenes or projects, and the interactive Data Viewer
bfs qc_report --help
bfs data_viewer --help

# Query project outputs (tables are named by run id)
bfs query project/ --sql "SELECT * FROM run_001 LIMIT 10"
```

Full command list, including every CSV key callable as a direct CLI flag: [CLI Reference](docs/cli.md).

### Tune Parameters & Run Tuned Pipelines (`bfs tune` + Claude skills)

Beyond the GUI, BFS2 ships a grid-search tuning engine and two Claude Code skills that
cover the whole lifecycle — **build → tune → validate → run on new data** — all driven by
the same `processing_parameters.csv`. Full guide: [docs/pipeline-tuning.md](docs/pipeline-tuning.md).

**1. Tune a config (find good parameter values).** Sweep *any* parameter(s) across a stage,
score by a quality metric read from the outputs, and write the winning values back:

```bash
bfs tune grid configs/processing_parameters.csv file_list.csv --stage segment \
  --grid "seg_nuclei_cellprob_threshold=-2,0,2; seg_nuclei_min_size=50,150" \
  --metric num_objects --reuse-preprocess project/preprocessed \
  --out tune_segment.csv --write-best configs/processing_parameters.csv
```

**2. Validate a config** against your data before a real run (catches missing required
values, anisotropy/channel mismatches, and — with `--project-root` — empty/zero-object outputs):

```bash
bfs tune analyze configs/processing_parameters.csv file_list.csv \
  --stages preprocess,segment,features,track,postprocess --project-root project/
```

**3. Run a *tuned* config on new data** — exactly the GUI/`bfs batch` command above; the tuned
CSV is portable across the GUI, `bfs batch`, and Beaker.

**From Claude Code (conversational):**

| Skill | Use it to |
|-------|-----------|
| **`/tune-pipeline`** | Set up a brand-new dataset (metadata-seeded config) and grid-search-tune it. Modes: `new`, `tune`, `analyze`. |
| **`/run-pipeline`** | Run an **already-tuned** `processing_parameters.csv` on a **new** filelist — validates, then runs local / Beaker / GUI. Use this for routine batches. |

`/tune-pipeline` builds and optimizes a config; `/run-pipeline` runs a proven one on new
data. Both wrap the same `bfs tune` / `bfs batch` / `bfs beaker` commands shown above.

See [CLI Reference](docs/cli.md) for the full CLI reference.

### Plugins (Custom Postprocessing)

BFS2 includes a plugin system for custom postprocessing analyses that integrate
into the Streamlit GUI and CLI. Plugins are auto-discovered Python files that
define parameters as GUI widgets and persist settings to CSV.

**Quick start:**

1. Create a `plugins/` folder inside your project directory
2. Copy any `plugin_*.py` from `bfs2/plugins/` as a starting point
3. Open the Streamlit app &rarr; **Plugins** page

**Built-in plugins** (discovered automatically; copy one into your project's `plugins/` folder to customise it, and the project copy overrides the built-in of the same name):

| Plugin | Description |
|--------|-------------|
| **Threshold Filter** | Global or Otsu thresholding to binary masks (widget-API example) |
| **Mask Overlay Export** | Composite images with segmentation contour overlays (widget-API example) |
| **Cell Sorting Kinetics** | Sorting index, cluster metrics, Moran's I for cell sorting |
| **Epithelium Thickness** | Z-directed tissue thickness with clipped/gapped-column QC |
| **Spheroid Fluidization Metrics** | MSD, velocity correlation, polarization, T1 rates, glassy dynamics |
| **Spheroid Thickness Metrics** | Spheroid geometry, thickness maps, asymmetry, cell-based predictions |
| **Spheroid Migration Null Model** | Active-Brownian-particle simulation on a sphere, as a null model for measured migration |

See **[Plugin System Documentation](docs/PLUGINS.md)** for the full API reference
and guide to writing your own plugins.

---

## Example Workflows

### Batch Processing via CLI

The recommended way to batch process is with the `bfs batch` command and CSV configuration:

```bash
# Prepare file list CSV and parameters CSV from the GUI
bfs batch params.csv dataset.csv \
  --stages preprocess,segment,features,track \
  --output-dir output/ --gpu
```

For Python examples, see [Quick Python API Example](#quick-python-api-example),
[Python API](#python-api) and the
[Python API and FastAPI Service](docs/workflows/python-api-and-service.md) guide.

---

## Docker & Cloud Processing

BFS2 provides a GPU-accelerated Docker image for running batch processing on local workstations and AI2 Beaker H100 clusters. Images are published to [**GHCR**](https://github.com/AllenCell/biofile-segmentation/pkgs/container/bfs2-gpu) on every release. See the **[Docker & Beaker Guide](docs/docker-beaker.md)** for full details.

| Image | Contents | Built by |
|-------|----------|----------|
| `ghcr.io/allencell/bfs2-gpu` | Code + both Python environments (CP3 + CP4), the models bundle (fine-tuned Cellpose, label-free and classifiers) at `/app/models`, and Cellpose's `cpsam`, `cpsam_v2`, `cpdino`, `cpdino-vitb` and `denoise_cyto3` at `/app/cellpose_cache` (22.7 GB for 2.37.2) | `docker.yml`, automatically on every release, or `scripts/docker_build.sh --models-dir <models>` locally |

Both Python environments in the image include TensorRT, so `seg_use_tensorrt` and
`denoise_use_tensorrt` can run on TensorRT inside the container, and the label-free TensorRT
backend has the packages it needs. Files the two environments share are stored once. Engines are built on first use (20-30 s
each) and saved in `/var/cache/bfs2/trt`. **Mount a volume there** (`-v
bfs2-trt-cache:/var/cache/bfs2/trt`, as below) or every new container rebuilds them; see
[TensorRT in the image](docs/docker-beaker.md#tensorrt-in-the-image), which also covers Beaker.
The built-in Cellpose models are baked in outside `/app/models`, so segmentation works offline
even with a read-only models mount.

`bfs2-gpu` is self-contained, so it is the one image to use, locally and on Beaker.
Mount a bundle at `/app/models` only to try different weights without rebuilding.

### Quick Start (Docker)

```bash
# Pull the latest image
docker pull ghcr.io/allencell/bfs2-gpu:latest

# Run batch processing with all GPUs
docker run --rm --gpus all \
  -v ./config:/config:ro -v ./output:/output \
  -v bfs2-trt-cache:/var/cache/bfs2/trt \
  ghcr.io/allencell/bfs2-gpu:latest \
  batch /config/params.csv /config/dataset.csv \
    --stages preprocess,segment,features,track --output-dir /output
```

### Quick Start (Beaker, AI Hub `ai1` clusters)

This ran end to end on `ai1/octo-hub-aws-l40s` from the workspace
`ai1/aihub-cell-bioimage-suite2`. A 10-timepoint lattice series (segment + track, one L40S)
took about 23 minutes, and its masks matched a local run of the same parameters: identical
object counts on every frame and a foreground Dice of 0.9998.

1. **Token and smoke test.** Put your token in `~/.beaker/config.yml` (`user_token: <token>`),
   then run `bfs beaker hello --cluster ai1/octo-hub-aws-l40s --budget ai1/<ws> --workspace ai1/<ws>`.
2. **Storage credentials.** Write the workspace's `WS_FOLDER_*` secrets into an AWS CLI profile.
   The workspace folder is `s3://octo.hub.workspaces/workspaces/<ws>/`, and jobs see it as
   `/workspacedata/<ws>`. Anyone at the institute can read it, so use it only as a temporary buffer.
3. **Image.** Beaker cannot pull the private ghcr packages, so jobs run from a copy uploaded into
   Beaker (`derekt/bfs2-gpu-v2-37-2-classifiers` is there now).
4. **Inputs.** Upload the parameters, filelist and images to `<ws>/<run>/`, with every path in the
   CSVs rewritten to its in-container form (`/data/<run>/...`).
5. **Submit.** Write a spec that mounts the folder at `/data` and runs `bfs batch` with
   `--output-dir /data/<run>`, then run `bfs beaker submit <run>.yaml --workspace ai1/<ws>`.
6. **Results.** Run `bfs beaker status <id> --workspace ai1/<ws>`, then `aws s3 sync` the run folder
   back and delete it from the workspace.

The **[step-by-step AI Hub walkthrough](docs/docker-beaker.md#step-by-step-run-bfs-on-ai-hub-ai1-yourself)**
has every command for these steps, including the spec, ready to copy and paste.

#### Available clusters (`ai1/`)

Pass one of these to `--cluster` on `bfs beaker hello` / `bfs beaker spec`.
GPU type is inferred from the cluster name; run `beaker cluster list ai1` for
live free-slot counts.

| Cluster | GPU | Max task timeout | Notes |
|---------|-----|------------------|-------|
| `ai1/octo-hub-aws-h200` | H200 | — | 4 nodes |
| `ai1/octo-hub-onprem-h200` | H200 | — | on-prem, 2 nodes |
| `ai1/octo.hub-gcp-h200` | H200 | — | GCP, 1 node |
| `ai1/aibpd-aws-h100` | H100 (8/node) | — | 192 CPU / 2 TiB RAM per node |
| `ai1/octo.ai-aws-p5en` | H100 (p5en) | — | 3 nodes |
| `ai1/octo-hub-aws-l40s` | L40S | 24h | 2 nodes — good for smoke tests |
| `ai1/octo-hub-aws-l40s-dev` | L40S | 24h | dev |
| `ai1/octo.ai-aws-g6e` | L40S (g6e) | — | 2 nodes |
| `ai1/dev-g6` | L4 (g6) | — | dev |
| `ai1/aihub-dev-aws` | T4 (1 GPU) | — | dev |
| `ai1/siti-aws-t4-dev` | T4 | — | dev |

For a real run, target a cluster with **free slots** and request only the GPUs
you need (`--gpu-count 1` for a smoke test) so the job runs instead of queuing.
AI Hub workspaces can use the clusters with `hub` in the name. An `octo-hub-aws-l40s`
node has 4 L40S GPUs, 48 CPUs and 400 GB of RAM, so ask for at most 12 CPUs and about
90 GiB per GPU. The workspace FSx mount exists only on the AWS clusters.

**Key features:**
- Same `bfs batch` pipeline runs locally and in containers
- Automatic dataset sharding across multi-node Beaker jobs
- Preemption-safe checkpoint system — killed jobs resume where they left off
- S3/cloud paths work natively (fsspec built-in)
- Docker image auto-built on every release via GitHub Actions

---

## Performance

BFS2's GPU settings are benchmarked against the Cellpose default configuration
(PyTorch fp32, no ROI cropping, no downsampling) by `scripts/benchmark_performance.py`.
The point of the exercise: cut wall time *and* peak VRAM enough that large 3D volumes
segment on desktop consumer hardware.

Reference run — one 197×810×803 z-stack, RTX PRO 5000 Blackwell, driver 610.47:

| Metric | vs Cellpose default | Notes |
|--------|--------------------|-------|
| Wall, dual-GPU batch | **35.5×** (780.0 → 22.0 s) | both sides measured on 2 GPUs |
| Wall, single-GPU batch | **39.7×** (1538.5 → 38.8 s) | steady-state per timepoint |
| Inference only, single GPU | 44.3× | isolates the model speedup |
| Peak VRAM | 15.6 GB → **10.7 GB** | 8.8 GB at `seg_batch_size=8` |
| CP3 denoise (TensorRT vs warm PyTorch) | 2.1× | 61.7 → 29.1 s, engine cached |

TensorRT and PyTorch agree on the output: identical object counts and foreground
IoU 0.999+ at matched settings. Two findings worth knowing before you tune:
`seg_batch_size` buys memory, not speed (wall time is flat from 8 to 128 while VRAM
doubles), and `seg_gpu_slots_per_device` only helps when there are many timepoints to
pipeline — the auto-tuned default of 1 is right for per-stack work.

Numbers are only comparable within one (GPU, driver) pair. Re-run the harness on your
own hardware; it records the device name, driver, and CUDA version alongside the
results. Full methodology, the variant matrix, and the phase-level breakdown:
**[Performance Benchmark](docs/performance-benchmark.md)**.

---

## Project Structure

```
BFS/
├── bfs2/                      # Main package
│   ├── cli.py                # Headless CLI (bfs batch, bfs beaker, bfs recipes, ...)
│   ├── api.py                # Python API entry points
│   ├── adapters/             # I/O adapters (plugin pattern for new formats)
│   ├── analytics/            # Feature catalog, run registry, DuckDB queries
│   ├── beaker/               # Beaker experiment spec generator
│   ├── classification/       # Cell classification models, training, inference
│   ├── config/               # Configuration management, parameter schema
│   ├── features/             # Feature extraction (CPU + GPU backends)
│   ├── io/                   # File I/O, CZI/ND2 readers, metadata
│   ├── plugins/              # Plugin system (auto-discovered postprocessing)
│   ├── recipe_library/       # Recipes shipped with BFS2, bound to example datasets
│   ├── postprocessing/       # OME-Zarr conversion, manifest generation
│   ├── preprocessing/        # Denoise, black ref, z-atten, label-free prediction
│   ├── profiling/            # Cell Painting profiles and retrieval scoring (bfs profile)
│   ├── segmentation/         # Cellpose 4, out-of-core 3-D, Nellie/MegaSeg/SubCellSeg structure, ROI detection
│   ├── service/              # FastAPI REST service layer (optional)
│   ├── tools/                # Workflow tools (file lists from issues, channel alignment, label-free training wrappers)
│   ├── tracking/             # Nucleus tracking (overlap + distance Hungarian matcher), corrective passes
│   ├── training/             # Cellpose + label-free model fine-tuning
│   ├── tuning/               # Grid-search parameter tuning (bfs tune)
│   ├── types/                # Typed request/result dataclasses
│   ├── ui/assistant/         # Claude assistant (session, bfs_* MCP tools, CLI router)
│   ├── ui/dashboard/         # Data Viewer (Plotly Dash)
│   ├── ui/streamlit_app/     # Streamlit GUI (multi-page app)
│   ├── utils/                # GPU scheduler, checkpoints, logging
│   └── visualization/        # Napari integration, luxar/geff track export
├── tests/                     # Test suite (unit, integration, GUI, GPU)
├── docs/                      # MkDocs documentation (auto-generated param guide)
├── reproducibility/           # Guides and scripts that reproduce the BFS paper's figures and tables
├── install/                   # Installer source, install scripts, environment and requirements files
├── scripts/                   # Dev utilities (sync_deps.py, gen_param_docs.py, ...)
├── Dockerfile                 # GPU Docker image with the models bundle baked in (multi-stage, CUDA 13.x)
├── docker-compose.yml         # Local multi-GPU batch processing
├── .github/workflows/         # CI/CD: tests, releases, Docker builds, AllenCell sync
├── BFS.py                    # GUI entry point
└── pyproject.toml            # Package configuration (Python >=3.13)
```

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](docs/contributing.md) for guidelines.

**Quick Contribution Workflow:**
1. Fork the repository
2. Create a branch named `<type>/<short-description>`: `git checkout -b feat/amazing-feature`
3. Make your changes with tests
4. Run tests: `pytest tests/ --cov=bfs2`
5. Submit a pull request

**Development Setup:**
```bash
# Clone repository
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Run installer with dev dependencies
./install/install.sh --dev              # Linux/WSL
# or
.\install\install.ps1 -Dev              # Windows

# Activate environment
source .venv/bin/activate       # Linux/WSL
# or
.\.venv\Scripts\Activate.ps1    # Windows

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v
```

---

## Testing

BFS2 has comprehensive test coverage:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bfs2 --cov-report=html

# Run specific test types
pytest -m unit          # Fast unit tests
pytest -m integration   # Integration tests
pytest -m gui           # GUI tests
```

**Test Statistics:**
- **Total Tests**: <!-- stat:test_functions -->17,000+<!-- /stat --> test functions across <!-- stat:test_files -->800+<!-- /stat --> files
- **Test Markers**: `unit`, `integration`, `gpu`, `slow`, `gui`, `requires_cellpose`, `requires_data`
- **CI/CD**: Multi-OS (Ubuntu, Windows), Python 3.13; `ruff` and a **blocking** `mypy` gate
- **GPU tests**: the `gpu` / `requires_cellpose` suites are deselected on GitHub-hosted runners (no NVIDIA GPU) and run on optional self-hosted runners via `.github/workflows/gpu-tests.yml` — a signal, not a required check
- **Covers**: CLI batch pipeline, state persistence, ROI detection, postprocessing, manifest generation, AllenCell mirror sync

See [TESTING.md](docs/TESTING.md) for detailed testing documentation.

---

## Citation

If you use BFS2 in your research, please cite:

<!-- x-release-please-start-version -->
```bibtex
@software{bfs2,
  author = {Thirstrup, Derek},
  title = {BFS2: Bioimage Feature Suite 2},
  year = {2026},
  version = {2.49.2},
  url = {https://github.com/AllenCell/biofile-segmentation}
}
```
<!-- x-release-please-end -->

**Cellpose Citations:**

This software uses Cellpose 3 (denoising) and Cellpose 4 / Cellpose-SAM
(segmentation). Please cite the corresponding Cellpose papers — see the
[Cellpose repository](https://github.com/MouseLand/cellpose#citation) for the
current references.

---

## License

BFS2 is licensed under the **BSD 3-Clause License**. See [LICENSE](LICENSE) for details.

**Dependencies:**
- Cellpose: BSD 3-Clause License
- Nellie: Creative Commons Attribution 4.0 International (CC BY 4.0)
- NumPy, SciPy, pandas: BSD licenses
- Streamlit: Apache 2.0 License
- PySide6 (napari's Qt binding): LGPL-3.0 — deliberately chosen over GPL-3.0-only PyQt6, which is kept out of the resolve by `[tool.uv] override-dependencies`

Reader plugins with copyleft anywhere in their dependency chain are **opt-in
extras**, excluded from `bfs2[all]` and from every generated environment:
`czi` (bioio-czi + aicspylibczi, GPL-3.0), `lif` (bioio-lif is MIT but requires
GPL-3.0 readlif), and `bioformats` (Bio-Formats). A default install carries no
GPL code, and CZI still works out of the box: BFS2's own reader uses LGPL
pylibCZIrw directly for reading, metadata, `s3://` and `http(s)` URLs, and OME-Zarr
conversion. The `czi` extra is needed only for remote schemes libCZI cannot stream
(`gs://`, `az://`).

---

## Support

- **Issues**: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- **Documentation**: [Full Docs](https://allencell.github.io/biofile-segmentation/)

---

## Troubleshooting

### Napari OME-Zarr Viewing Issues

If you experience issues viewing OME-Zarr files in napari with the `napari-ome-zarr` plugin:

**Black images or IndexError when switching to 3D view:**
- Go to napari **Settings** (gear icon) → **Experimental** → Enable **"Render Images Asynchronously"**
- This resolves a known napari bug with 2D/3D view switching for chunked data

**Images appear black with all pixel values showing 0:**
- This was caused by a `dimension_separator` mismatch between zarr writers and ome-zarr reader
- Fixed in BFS2 v2.0.0+ - regenerate your zarr files if they were created with an older version

---

## Acknowledgments

- **Cellpose Team**: For the excellent segmentation and denoising models
- **Napari Team**: For the powerful visualization framework
- **Streamlit**: For the intuitive GUI framework
- **Allen Institute for Cell Science**: Original BFS v1 development
- **Contributors**: All contributors to this project

---

## Roadmap

### Current Version (v2.49.2) <!-- x-release-please-version -->

Highlights across the v2.x line. See [`docs/CHANGELOG.md`](docs/CHANGELOG.md) for the history of each release.

**Architecture and contracts**
- Typed request/result pattern throughout
- GUI-to-headless parity: every GUI setting is saved to `processing_parameters.csv` and read back by the CLI, and GUI stages run from the Pipeline page read the saved parameters
- <!-- stat:params -->900+<!-- /stat --> registered parameters, with the parameter guide auto-generated from the canonical schema
- Blocking `mypy` gate in CI with no per-module overrides; 16 of 18 error codes enabled (only `annotation-unchecked` and `import-untyped` stay off)

**GUI and assistant**
- Claude assistant in the GUI that inspects data, sets up and tunes each page, and runs the pipeline, with per-setting Undo (v2.35); it drives the app by pressing the pages' own buttons, checks a run's setup before starting it, and names the model that answered (v2.37)
- The assistant sets page widgets and presses most buttons (v2.40), counts tracks, reads plugin output tables and applies any tracking profile by name (v2.42)
- Shipped recipes carry reviewed assistant guidance, and `bfs memory export/merge` moves the assistant's memory between workstations (v2.38)
- Data Viewer: full lineage tree view (v2.38), objects for projects without tracking (v2.39), and view modes by data type, curve fits, plate maps, batch-effect QC and assistant analysis (v2.42)
- Embedding parameters, a feature-family picker and the classifier benchmark in the GUI (v2.40)
- Native Browse dialogs that start in the project folders; segment jobs survive leaving the page (v2.37.2)
- Brand theme, shared UI kit and redesigned pages; Home actions and workflow-guide discovery; an Examples page for the example packs (v2.34-v2.35)
- Stage runs as background jobs that survive a page reload or a closed tab, with sidebar job notices (v2.33)
- Branded Windows installer: app window, Start Menu and Desktop shortcuts, uninstall from Settings > Apps, populated version resource and optional code signing (v2.33-v2.35)

**Processing**
- Dual environment support (CP3 for denoising + CP4 for segmentation)
- Translation-equivariant Cellpose segmentation, on by default (`seg_tile_grid=anchored`, v2.36)
- Cross-project denoise normalisation (`bfs denoise_profile`, matched constants, dynamic baseline) (v2.35); `selfcal_reference_tp` pins the timepoint the self-calibrated recast is measured on (v2.41)
- Label-free prediction (brightfield-to-fluorescence) with PyTorch and TensorRT backends; input resampled to the model's z spacing and temporal context from neighbouring timepoints (`lf_temporal_context`) (v2.43)
- Structure segmentation with Nellie, MegaSeg or SubCellSeg (v2.44), masks per input and engine, per-object structure features, and Nellie organelle tracking (v2.35)
- `expand_cells` boundary mode for nucleus/cell harmonization (v2.35)
- Tracking: learned division veto, seeded merge-split, fragment rejoin and bead filtering with stage-drift fiducials, all planned from one pass and applied in one re-track (v2.35)
- Tracking profiles: the lattice profile applied automatically to lattice light-sheet data (v2.37), also for remote CZI, OME-TIFF and OME-Zarr inputs (v2.42), and a `mouse_organoid` profile with mitotic resplit and a curated lineage override (v2.38)
- Segmentation: Cellpose batch fitted to GPU memory, out-of-core RAM budget sized from available RAM, fragment merge streamed over z-slabs and out of core, opt-in mitotic mask correction for strongly anisotropic nuclei, BigTIFF masks past 4 GiB (v2.38)
- TensorRT engine builds that fit 8 GB GPUs, and a replayed timing cache so a rebuilt engine reproduces its output (v2.37-v2.38)
- TensorRT segmentation engines that match PyTorch, with an exact mode for the dino models (`seg_tensorrt_exact`); `seg_use_bfloat16` defaults off (v2.39)
- Custom Cellpose weights from a URL, verified and cached (v2.42)
- Dual-GPU support with per-stage device selection and concurrent nuclei/cell inference
- ROI detection with configurable channel selection (including label-free channels)
- Feature extraction with cp_measure integration and CUDA kernels for texture/granularity; exact 3D GPU ConvexArea, Solidity and FilledArea (v2.40); GPU Costes colocalization agrees with cp_measure 0.3 (the dependency stays below 0.3 for now) and refuses float source images with an actionable message (v2.39)
- Cell Painting plates: plate schema on every object row, 2-D images through every stage, DINOv2 embedding features and a profiling stage (`bfs profile`) (v2.40)
- CellDINO-3D embeddings per 3-D object, and a classifier benchmark with scene-grouped cross-validation, a ranked importance CSV (v2.40) and train-fraction subsampling for label-efficiency curves (v2.41)

**Running at scale**
- Streaming preprocessing, features, classification and OME-Zarr conversion for 100+ gigavoxel volumes; out-of-core 3-D segmentation (1.06 Tvox measured on one H200) and tracking (1 Tvox frames, a million nuclei per frame) (v2.35)
- Headless batch processing with per-file timepoint clamping; `bfs run` builds the file list and runs the batch in one step
- Preemption-safe checkpoint system for fault-tolerant batch processing
- One self-contained Docker GPU image (`bfs2-gpu`) with TensorRT in both environments, a persistent engine cache, and the models, dinov3 and classifiers baked in (v2.37-v2.38); runs on AI Hub `ai1` Beaker clusters and on R580-series driver hosts (v2.38)
- Every host-RAM budget sized from the container's memory limit (v2.40)
- S3/cloud storage support via fsspec (ND2, CZI, OME-Zarr); `s3://` and `http(s)` CZI reads need no GPL extra (v2.35)
- OME-Zarr postprocessing with auto-discovery of all output folders, chunks sized for reading, plus YAML/CSV manifests
- Grid-search parameter tuning (`bfs tune`) and config validation before a real run
- PyTorch 2.15.0 (`cu134`, the only GPU build; R580+ drivers) and TensorRT 11.4 (v2.39). torch-tensorrt is not installed until a release supports torch 2.15; label-free TensorRT builds its engines with BFS2's own ONNX/TensorRT builder
- One prebuilt `cp314t` wheel set for free-threaded Python 3.14t, including the TensorRT 11.4 bindings (v2.40)

**Models and data**
- Cellpose fine-tuning (`bfs train`) with class-aware sampling, slice/volumetric evaluation, and learning-curve sweeps; sparse slices, staged crops and a `--planes` list, and flow targets that no longer leak across touching nuclei (v2.38)
- Fine-tuning crop curation: cut, review in napari and stage accepted crops (`bfs make_train_crops`, `review_train_crops`, `stage_train_crops`) (v2.38)
- Shared membrane-boundary annotation in napari (`bfs review-membranes`) (v2.38)
- Label-free model training and checkpoint selection (`bfs train_labelfree`, `bfs train_labelfree_select`)
- Training recipes with runnable example datasets (`bfs examples`) and recipes bound to their example data (`bfs recipes`) (v2.34-v2.35)
- Recipe library: <!-- stat:recipes -->10<!-- /stat --> recipes bound to public example datasets, <!-- stat:recipes_validated -->4<!-- /stat --> validated by full runs on that data and <!-- stat:recipes_draft -->6<!-- /stat --> drafts; recipes carry the `plugins` stage and each plugin's own settings (v2.39), a full file list, named examples and assistant guidance to run them (v2.42)
- Broad microscope-format coverage through the bioio plugin ecosystem; see `bfs formats`
- Per-plane acquisition-time profiling (`bfs profile-timing`): the measured interval, not the nominal one
- Track export to geff for luxar, with a per-nucleus splat-fit check (v2.35)
- DuckDB-backed analytics: cross-run feature queries, training-set export
- Interactive Data Viewer (Plotly Dash + napari fusion)

**Project**
- Plugin system for custom postprocessing analyses (<!-- stat:plugins -->7<!-- /stat --> built-ins); Cell Sorting Kinetics assigns populations from channel intensities and reads BFS feature tables (v2.42)
- Reproducibility guides for the BFS paper: main Figures 1-7 and every supplementary figure and table, from raw data to the published item (`reproducibility/`, v2.44)
- Reproducible GPU performance benchmark harness with published reference results, and a BFS vs HOCT tracking benchmark on Cell Tracking Challenge data
- Third-party licence notices shipped with every install, kept in step with the Windows lock automatically
- Bidirectional AllenCell mirror; see [AllenCell Mirror](docs/allencell-mirror.md)
- <!-- stat:test_functions -->17,000+<!-- /stat --> test functions with CI on Linux and Windows (Python 3.13), plus optional self-hosted GPU runs; gitleaks secret scanning (v2.37)

### Planned Features
- PyPI publishing
- Benchmark sweeps on a second device generation (RTX 4090) and the CUDA 13.3 driver

---

<!-- Screenshots section: uncomment when images are added to docs/images/
## Screenshots

### Streamlit GUI
![Streamlit Interface](docs/images/streamlit_gui.png)
*Interactive parameter configuration and pipeline execution*

### Napari Visualization
![Napari Viewer](docs/images/napari_viewer.png)
*3D segmentation and tracking visualization*

### Results Dashboard
![Results Dashboard](docs/images/results_dashboard.png)
*Feature extraction and analysis results*
-->

---

**Ready to get started?** → [Installation Guide](docs/installation.md)

**Questions?** → [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

**Found a bug?** → [Report an Issue](https://github.com/AllenCell/biofile-segmentation/issues/new/choose)
