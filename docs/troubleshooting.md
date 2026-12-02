# Troubleshooting Guide

Solutions to common issues when using BFS2.

## Table of Contents

- [Installation Issues](#installation-issues)
- [Environment Issues](#environment-issues)
- [Import Errors](#import-errors)
- [GPU Issues](#gpu-issues)
- [File I/O Issues](#file-io-issues)
- [Segmentation Issues](#segmentation-issues)
- [Memory Issues](#memory-issues)
- [Performance Issues](#performance-issues)
- [GUI Issues](#gui-issues)
- [Testing Issues](#testing-issues)

---

## Installation Issues

### Conda Environment Creation Fails

**Symptom:**
```
ResolvePackageNotFound: Package not found
CondaError: Downloaded bytes did not match Content-Length
```

**Solution 1: Update Conda**
```bash
conda update -n base conda
conda clean --all
conda env create -f install/environments/environment-bfs2.yml
```

**Solution 2: Use Mamba (Faster Solver)**
```bash
conda install mamba -n base -c conda-forge
mamba env create -f install/environments/environment-bfs2.yml
```

**Solution 3: Try Different Channels**
```bash
# Edit environment file to prioritize conda-forge
channels:
  - conda-forge
  - defaults
```

### Dependency Conflicts

**Symptom:**
```
The following packages are incompatible:
  cellpose ==4.0.7 with cellpose ==3.0.11
```

**Solution:**
This is expected! BFS2 requires **two separate environments**:
- `bfs2-cp3` (conda) or `.venv-cp3` (installer) for Cellpose 3 (denoising only)
- `bfs2` / `bfs2-gpu` (conda) or `.venv` (installer) for Cellpose 4 (main pipeline)

Never try to install both versions in one environment.

```bash
# Correct setup
conda env create -f install/environments/environment-cp3.yml  # CP3 environment
conda env create -f install/environments/environment-bfs2.yml  # CP4 environment
```

### pip Installation Fails

**Symptom:**
```
ERROR: Could not find a version that satisfies the requirement
```

**Solution 1: Update pip**
```bash
conda activate bfs2
pip install --upgrade pip setuptools wheel
```

**Solution 2: Install Build Tools**

**Windows:**
- Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/)
- Check "Desktop development with C++"

**Linux:**
```bash
sudo apt-get install build-essential python3-dev
```

**macOS:**
```bash
xcode-select --install
```

---

### "Microsoft Visual C++ 14.0 or greater is required" (Windows, Python 3.13 / 3.14)

**Symptom:**
```text
error: Microsoft Visual C++ 14.0 or greater is required.
hint: ... `mahotas` was included because `cp-measure` depends on `mahotas`
```

> **Note:** This error typically appears only with **manual** or **conda** installs.
> The **standalone installer** (recommended) pre-installs prebuilt `mahotas` wheels for
> Python 3.13/3.14 automatically, so it avoids this entirely — reinstalling via the
> standalone installer is an alternative to the steps below.

On Python 3.13/3.14, `mahotas` (pulled in by `cp_measure`) has no prebuilt wheel and must
be compiled from C source, which needs the MSVC compiler. It works on machines that already
have the C++ Build Tools and fails on machines that don't.

**If you already installed the Build Tools and it STILL fails**, work through these in order —
each is a real, separate cause:

1. **The C++ workload wasn't actually selected.** Running the Build Tools bootstrapper
   installs nothing by default. Re-open the **Visual Studio Installer**, click **Modify**, and
   confirm **"Desktop development with C++"** is checked (it must include **MSVC v14.x build
   tools** and a **Windows 10/11 SDK**). The standalone C++ compiler alone is not enough
   without the SDK.

2. **Restart the terminal (or reboot).** `setuptools`/`distutils` locates the compiler via
   `vswhere.exe`. A shell opened before the install won't see it. Close every terminal — and
   any running installer — and start fresh. A reboot guarantees registration.

3. **Clear the uv build cache.** uv caches build state under the project's `.uv-cache\`
   (you'll see paths like `.uv-cache\builds-v0\.tmpXXXX` in the error). A reinstall can reuse
   that stale state and refuse to rebuild. Clear it before retrying:
   ```powershell
   # From the BFS install directory
   uv cache clean
   # If the installer used a project-local cache, also remove it:
   rmdir /s /q .uv-cache
   ```
   Then run the installer / install script again.

4. **Verify the compiler is visible to Python:**
   ```powershell
   # Lists installed VS/Build Tools instances (should show your install)
   & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -products * -property displayName
   ```
   If this prints nothing, the toolchain isn't installed where setuptools expects — reinstall
   the Build Tools.

**Quickest workaround:** use the standalone installer, which pre-installs prebuilt wheels for
these dependencies and needs no compiler at all. (Python 3.12 is no longer an option for the
main environment: `requires-python` is `>=3.13`.)

---

## Environment Issues

### Wrong Environment Activated

**Symptom:**
```python
import cellpose
print(cellpose.__version__)
# Output: 3.0.11  (but you expected 4.x.x)
```

**Solution:**
```bash
# Check current environment
conda info --envs

# Activate correct environment
conda activate bfs2      # main pipeline (or bfs2-gpu)
# OR
conda activate bfs2-cp3  # Cellpose 3 denoising environment only
```

### Environment Not Found

**Symptom:**
```
EnvironmentLocationNotFound: Not a conda environment: bfs2
```

**Solution:**
```bash
# List all environments
conda env list

# Create missing environment
conda env create -f install/environments/environment-bfs2.yml
```

### Switching Between Environments

You do not switch environments by hand. Run everything from the main environment;
denoising starts the Cellpose 3 environment as a subprocess. BFS2 finds it from
`cp3_python` (an explicit interpreter path, which takes priority), otherwise from
`cp3_env_type` (`venv` by default, or `conda`/`uv`) with `cp3_env_path` or
`cp3_env_name` (`bfs2-cp3`). If denoising cannot start, set `cp3_python` to the
CP3 interpreter (e.g. `.venv-cp3/bin/python` or
`.venv-cp3\Scripts\python.exe` in an installer-based install).

```bash
conda activate bfs2   # or the installer's .venv
bfs pipeline input.nd2 --stages preprocess,segment,track,features
```

---

## Import Errors

### ModuleNotFoundError: No module named 'bfs2'

**Symptom:**
```python
import bfs2
# ModuleNotFoundError: No module named 'bfs2'
```

**Solution 1: Install in Editable Mode**
```bash
conda activate bfs2
cd /path/to/BFS
uv pip install --system -e .
```

**Solution 2: Check Python Path**
```python
import sys
print(sys.path)
# Ensure /path/to/BFS is in the path
```

**Solution 3: Add to PYTHONPATH**
```bash
export PYTHONPATH="/path/to/BFS:$PYTHONPATH"
```

### ImportError: DLL load failed (Windows)

**Symptom:**
```
ImportError: DLL load failed while importing _multiarray_umath
```

**Solution 1: Reinstall NumPy**
```bash
pip uninstall numpy
pip install numpy
```

**Solution 2: Install Visual C++ Redistributable**
- Download from [Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- Install both x86 and x64 versions

### ImportError: cannot import name 'CellposeModel'

**Symptom:**
```python
from cellpose.models import CellposeModel
# ImportError: cannot import name 'CellposeModel'
```

**Solution:**
```bash
# Check Cellpose version
python -c "import cellpose; print(cellpose.__version__)"

# Reinstall correct version
pip uninstall cellpose
pip install "cellpose>=4.2.1.1,<5"  # main environment
# OR
pip install "cellpose>=3.1,<4.0"    # bfs2-cp3 environment
```

---

## GPU Issues

### GPU Not Detected

**Symptom:**
```python
import torch
print(torch.cuda.is_available())
# False
```

**Solution 1: Check NVIDIA Drivers**
```bash
nvidia-smi
# Should show GPU information
# If not, install/update NVIDIA drivers
```

**Solution 2: Check CUDA Installation**
```bash
nvcc --version
# Should show CUDA version

# Verify CUDA path
echo $CUDA_PATH  # Linux/macOS
echo %CUDA_PATH%  # Windows
```

**Solution 3: Reinstall PyTorch with CUDA**
```bash
conda activate bfs2-gpu   # or activate the installer's .venv

# Uninstall existing PyTorch
pip uninstall torch torchvision

# Install with CUDA 13.4 (needs NVIDIA driver R580+)
pip3 install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134

# Verify
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### CUDA Version Mismatch

**Symptom:**
```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**Solution:**
Check driver version (this is what actually matters — the CUDA toolkit ships with the wheel):
```bash
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# R580+ → cu134 (an R580 driver that reports CUDA 13.0 runs it via minor version compatibility)
pip3 install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
```

**Supported CUDA / Driver Matrix:**

| NVIDIA Driver | CUDA Wheel | PyTorch Install | Notes |
|---|---|---|---|
| ≥ R580 | cu134 | `pip3 install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134` | The only GPU build. R580–R594 drivers report CUDA 13.0 and run it through CUDA 13.x minor version compatibility |
| < R580 | — | upgrade driver to R580+ | CUDA 12.x drivers are not supported; torch 2.15 publishes no cu130 wheels either |

### CuPy Installation Issues

**Symptom:**
```python
import cupy
# ModuleNotFoundError: No module named 'cupy'
```

**Solution:**
```bash
# Install CuPy for CUDA 13.x
pip install cupy-cuda13x

# Verify
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

### Out of GPU Memory

**Symptom:**
```
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**Solutions:**

**1. Reduce Batch Size**

`seg_batch_size` (default 32) is the segmentation memory dial; 8 fits a 12 GB card
(see [Performance Benchmark](performance-benchmark.md#batch-size-seg_batch_size-the-memory-dial)).
When a model loads, BFS2 measures what one tile costs on that GPU and, if the batch does not fit,
runs the largest power of two that does, logging `seg_batch_size=32 does not fit cuda:0 (...);
running batch 16`. Measured network peaks on a 702x970x1014 lattice volume: cpsam 3.9 GB at
batch 8, 5.6 GB at 16, 8.4 GB at 32; cpdino 3.3 GB at 8, 6.3 GB at 32. The batch changes the
network's rounding slightly, so set one batch that fits every machine when masks must match
across machines.

**2. Reduce Concurrent GPU Tasks**

Keep `seg_gpu_slots_per_device=1` (default). Each extra slot holds another model and
batch on the same card.

**3. Bound GPU memory for large volumes**

`seg_memfix=upsample` upsamples the downsampled masks to full resolution in z-slabs
sized from the GPU's free memory, and `alloc` releases the torch cache and CuPy pool
between stages. Neither changes the masks. See [Volumes too large for memory](#system-runs-out-of-ram).

**4. Use CPU Mode**

A CPU-only environment (`bfs2` instead of `bfs2-gpu`) runs on system RAM, much more
slowly.

**5. Clear GPU Cache**
```python
import torch
torch.cuda.empty_cache()
```

---

## File I/O Issues

### Unsupported / unreadable microscope format

**Symptom:**
```text
ImportError: No installed bioio reader supports '.oir' files.
Install one with: pip install 'bfs2[bioformats]'
```
or, in the Load Data page, a file that appears in the scan but reports
"Cannot read ... No installed bioio reader supports ...".

**Solution:**

**1. Ask what this install can read**
```bash
bfs formats
```
It lists native formats, plugin-backed formats split by installed / not
installed, and the exact `pip install` command for each missing one.

**2. Install the extra it names**
```bash
pip install "bfs2[bioformats]"   # Olympus, Imaris, MetaMorph, Gatan, ...
pip install "bfs2[lif]"          # Leica LIF (.lif)
pip install "bfs2[sldy]"         # 3i Slidebook (.sldy) — needs git on PATH
```
All three are opt-in. `bfs2[bioformats]` is GPL-licensed and downloads a Java
runtime on first use; `bfs2[lif]` is GPL-bearing too — `bioio-lif` is MIT but
requires GPLv3 `readlif`; `bfs2[sldy]` is permissive but installs from a git
commit. See [Installation](installation.md#optional-bio-formats-plugin-support).

**3. A file was skipped entirely by a directory scan**

BFS2 only treats known image extensions as inputs. Data and config files
(`.csv`, `.txt`, `.xml`, `.cfg`, `.dat`, `.json`, `.parquet`) are never scanned
as images, even though Bio-Formats nominally claims some of them — this is
deliberate, so pointing a scan at an output folder does not pick up BFS2's own
`processing_parameters.csv` or feature tables. If your image genuinely uses one
of those extensions, point BFS2 at the file directly and set the matching
`input_type`. Do not rename it: bioio selects a reader by extension, so a
renamed file is handed to the wrong reader and fails differently.

### File Not Found

**Symptom:**
```
FileNotFoundError: [Errno 2] No such file or directory: '/path/to/data.nd2'
```

**Solution:**

**1. Check Path**
```python
from pathlib import Path
p = Path("/path/to/data.nd2")
print(f"Exists: {p.exists()}")
print(f"Absolute: {p.absolute()}")
```

**2. Use Raw Strings (Windows)**
```python
# Wrong (escapes interpreted)
path = "C:\Users\data\file.nd2"

# Correct
path = r"C:\Users\data\file.nd2"
# OR
path = "C:/Users/data/file.nd2"
```

### Cannot Read ND2/CZI Files

**Symptom:**
```
ValueError: Could not read file: unsupported format
```

**Solution 1: Check which formats your install can read**
```bash
bfs formats
```
ND2, CZI and OME-TIFF are read out of the box; `bfs formats` prints the exact
`pip install` command for any plugin-backed format that is missing. Loading,
extracting and converting a CZI do not need `bioio-czi`: BFS2 reads CZI through
pylibczirw. The GPL `czi` extra is needed only where a `.czi` is still opened
through BioIO: a `gs://`/`az://` URL, a `.czi` given directly as feature-extraction
raw input (`scripts/measure_features.py --raw`), a `.czi` bead image for channel
alignment, and `run_pixel_offset_subtraction` on raw `.czi` files (see
[Optional: Zeiss CZI plugin support](installation.md#optional-zeiss-czi-plugin-support)).

**Solution 2: Check File Integrity**
```bash
# Try opening with bioio
python << EOF
from bioio import BioImage
img = BioImage("data.nd2")
print(img.shape)
print(img.dims)
EOF
```

**Solution 3: Convert to OME-TIFF**
```python
from bioio import BioImage

# Read original
img = BioImage("data.nd2")

# Save as OME-TIFF
img.save("data.ome.tiff")
```

### Permission Denied

**Symptom:**
```
PermissionError: [Errno 13] Permission denied: '/path/to/output.tif'
```

**Solutions:**

**1. Check File Permissions**
```bash
# Linux/macOS
ls -l /path/to/output.tif
chmod 644 /path/to/output.tif

# Windows
# Right-click file → Properties → Security
```

**2. Close Other Programs**
- Ensure file is not open in another program
- Close ImageJ, Napari, or other viewers

**3. Run as Administrator (Windows)**
- Right-click Anaconda Prompt → "Run as administrator"

### Large File Handling

**Symptom:**
```
MemoryError: Unable to allocate array
```

**Solution 1: Use Dask for Lazy Loading**
```python
from bioio import BioImage

# Lazy loading (doesn't load full array into memory)
img = BioImage("large_file.nd2")
data = img.get_image_dask_data("ZYX")  # Dask array

# Process chunks
for z in range(data.shape[0]):
    slice_data = data[z].compute()
    # Process slice
```

**Solution 2: Use the bounded-memory paths**

For a single volume too large for RAM, see
[Volumes too large for memory](#system-runs-out-of-ram) (`seg_memfix`, `track_ooc`).

---

## Segmentation Issues

### Poor Segmentation Quality

**Symptom:**
- Cells under-segmented (multiple cells as one)
- Cells over-segmented (one cell split)
- Many false positives/negatives

**Solutions:**

**1. Check voxel size and anisotropy**

`voxel_xy_um`, `voxel_z_um` and the derived `anisotropy_ratio` must match the data;
a wrong anisotropy distorts 3-D segmentation. Check them on the Load Data page.

**2. Adjust Flow Threshold**

`seg_nuclei_flow_threshold` (default 0.0); the cell compartment has its own
`seg_cell_*` keys.

**3. Adjust Cell Probability Threshold**

`seg_nuclei_cellprob_threshold` (default 0.0). Lower finds more objects (more false
positives); higher finds fewer.

**4. Try Different Segmentation Method**

`seg_nuclei_method`: `3d_flows` (default) or `2d_stitched` (per-plane, stitched with
`seg_nuclei_stitch_threshold`).

**5. Denoise First**

`denoise_enabled=True`, `denoise_channels=0` (the channel to segment).

### Segmentation Crashes

**Symptom:**
```
Killed
# Or process terminates without error
```

**Solution 1: Out of Memory**

Lower `seg_batch_size` (e.g. 8) and keep `seg_gpu_slots_per_device=1`. To test on a
subset first, set `tp_range` (e.g. `1-5`). For one volume too large for RAM, see
[Volumes too large for memory](#system-runs-out-of-ram).

**Solution 2: Stack Overflow (Windows)**
```bash
# Increase stack size
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Cellpose Model Not Found

**Symptom:**
```
FileNotFoundError: Model file not found: cyto3
```

**Solution:**
```python
# Download models manually
from cellpose import models

# This will download models
model = models.Cellpose(model_type='cyto3')
```

### Masks Differ From an Earlier BFS Version

**Symptom:** the same project and parameters give slightly different nuclei than an earlier BFS version did, and
the log says `processing_parameters.csv has no seg_tile_grid row: segmentation now uses the anchored tile grid`.

**Cause:** the Cellpose segmentation frame (`seg_tile_grid`) now defaults to `anchored`, which is
translation-equivariant: content that moves with its crop gets the same masks. Earlier versions used Cellpose's own
tile grid (`cellpose`), so a project CSV written before the change has no `seg_tile_grid` row and picks up the new
default. On the Figure 2 benchmark the two agree on about 99 % of nuclei, with the same accuracy.

**Solution:** set `seg_tile_grid` to `cellpose` in the project's `processing_parameters.csv` (the row is added with
`anchored` when the CSV is first migrated) to reproduce masks segmented by an earlier version. To reproduce the published paper masks, use `seg_tile_grid=cellpose` with the
paper's pinned parameter files (the `*_cellpose.csv` sets); with those, current BFS reproduces the published
Figure 2, 3 and 5 masks bit for bit on the original platform and engine. `seg_tile_grid_halo=true` (anchored only)
also makes the masks independent of where the ROI crop is cut, at about 3x the network time.

---

## Memory Issues

### System Runs Out of RAM

**Symptom:**
- System becomes unresponsive
- Process killed by OS
- "MemoryError" or "Killed"

**Solutions:**

**1. Monitor Memory Usage**
```python
import psutil
print(f"RAM: {psutil.virtual_memory().percent}%")
```

**2. Reduce Parallel Workers**

Set these in the project's `processing_parameters.csv` (or on the matching GUI page):

```text
cpu_workers,4            # black reference / z-attenuation (default 8)
gpu_slots_per_device,1   # concurrent preprocessing GPU tasks per device
seg_gpu_slots_per_device,1
feat_compute_workers,4   # feature extraction (default 8)
feat_memory_limit,16     # feature-extraction memory budget in GB (default 32)
track_workers,4          # tracking (default 8)
```

**3. Volumes too large for memory (100+ Gvox)**

- **Segmentation:** `seg_memfix` turns on the bounded-memory Cellpose 3-D path. It is
  a comma-separated list of tokens (empty = off); every token leaves the masks bitwise
  unchanged. `ooc` runs 3-D flows segmentation out of core on a scratch disk, with host
  RAM bounded by `seg_ooc_ram_gb` (empty = a quarter of the available RAM, at least
  16 GiB) and scratch at `seg_ooc_dir` (empty = a local disk with room; about 21 bytes
  per downsampled voxel). `band` bounds a regular
  in-memory run by `seg_band_ram_gb`. The full token list is in
  `bfs2/segmentation/memfix.py`; the `BFS_SEG_MEMFIX` environment variable overrides the
  CSV value.
- **Tracking:** `track_ooc=True` reads each frame a z-slab at a time, so memory follows
  the number of objects, not voxels; `track_ooc_ram_gb` (default 8) bounds the slabs.
  Tracks, lineage and tracked masks are the same as without it.
- **OME-Zarr conversion** streams each volume in z-slabs under one process-wide RAM
  budget, so a large volume lowers parallelism instead of running out of memory. No
  setting is needed.
- **In a container** (Docker, Beaker), every budget follows the container's memory
  limit, not the host's free RAM. Releases up to 2.39.0 read the host's free RAM everywhere
  except out-of-core segmentation, so a large volume could be killed by the container limit.
  For a planned large-volume run, set it up before submitting:
  [Volumes larger than memory](docker-beaker.md#volumes-larger-than-memory).

**4. Use Lazy Loading**
```python
from bioio import BioImage

img = BioImage("large.nd2")
data = img.get_image_dask_data("ZYX")  # Dask array (lazy)
# Only loaded when .compute() called
```

**5. Increase System Swap**

**Linux:**
```bash
sudo fallocate -l 32G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

**Windows:**
- System Properties → Advanced → Performance Settings → Advanced → Virtual Memory

### Memory Leak

**Symptom:**
- Memory usage continuously increases
- Process eventually crashes

**Solutions:**

**1. Force Garbage Collection**
```python
import gc

for t in range(n_timepoints):
    process_timepoint(t)
    gc.collect()  # Force garbage collection
```

**2. Clear Unused Variables**
```python
# After processing
del large_array
gc.collect()
```

**3. Restart Kernel Between Batches**
```python
# In scripts, process files individually
for file in files:
    subprocess.run(["python", "process_single.py", file])
    # New process each time = fresh memory
```

---

## Performance Issues

### Slow Processing

**Symptom:**
- Processing takes hours for small datasets
- Slower than expected

**Solutions:**

**1. Use the GPU and TensorRT**

Check `python -c "import torch; print(torch.cuda.is_available())"` in the main
environment. `seg_use_tensorrt` (default `True`), `seg_roi_enable` (default `True`) and
`seg_downsample` (default `2`) are the largest segmentation levers; for denoise,
`denoise_use_tensorrt` (default `True`); for label-free prediction, `label_free_backend`
(default `tensorrt`). See [Performance Benchmark](performance-benchmark.md) for
measured speedups.

**2. Denoise GPUs sit near idle**

Cellpose 3's tiling and tile averaging run in NumPy on the CPU, so more GPU slots barely
help on one device. `denoise_gpu_tiler=True` runs that work on the GPU instead (default
`False`). The output matches Cellpose's to float32 rounding, not bit for bit, so do not
switch it on partway through a time-lapse.

**3. Use Simpler Segmentation Method**

`seg_nuclei_method`: `2d_stitched` (faster) or `3d_flows` (default, slower, true 3-D).

**4. Skip Unnecessary Steps**

Preprocessing steps are off unless enabled: `crop_enabled`, `blackref_enabled`,
`zatt_enabled`, `denoise_enabled` (all default `False`).

**5. Profile Code**
```bash
# Find bottlenecks
python -m cProfile -o profile.stats your_script.py
python -m pstats profile.stats
```

### Slow Startup

**Symptom:**
- Long delay before processing starts

**Solution:**
```python
# Pre-import heavy modules
import cellpose
import numpy as np
import torch

# Then run processing
# Subsequent imports will be cached
```

---

## GUI Issues

### Streamlit Won't Start

**Symptom:**
```
streamlit: command not found
```

**Solution:**
```bash
conda activate bfs2
pip install "streamlit>=1.64"
streamlit run BFS.py
```

### Streamlit Shows Wrong Data

**Symptom:**
- Parameters not updating
- Old data displayed

**Solution:**
```bash
# Clear Streamlit cache
rm -rf ~/.streamlit/cache  # Linux/macOS
del %USERPROFILE%\.streamlit\cache  # Windows

# Or in app
# Settings → Clear Cache
```

### GUI Freezes

**Symptom:**
- Interface becomes unresponsive
- Spinners never stop

**Solution 1: Run in Separate Terminal**
```bash
# Terminal 1: Start Streamlit
streamlit run BFS.py

# Terminal 2: Run heavy processing headless
bfs batch configs/processing_parameters.csv paths_csv/file_list.csv
```

**Solution 2: Restart Streamlit**
```bash
# Ctrl+C to stop
# Restart
streamlit run BFS.py
```

### Napari Crashes

**Symptom:**
```
Qt platform plugin error
```

**Solution:**

**Linux (Headless Server):**
```bash
export QT_QPA_PLATFORM=offscreen
```

**macOS:**
```bash
pip install pyqt5
```

**Windows:**
```bash
pip uninstall napari
pip install napari[all]
```

### Multiple Reader Error Opening Zarr Files

**Symptom:**
```
MultipleReaderError: Multiple plugins found capable of reading *.zarr.
Select plugin from {'napari': 'napari builtins', 'napari-ome-zarr': 'napari-ome-zarr'}
```

**Cause:**
Both napari builtins and `napari-ome-zarr` can read `.zarr` files. Napari doesn't know which to use.

**Solution 1: Set Default Reader (Recommended)**

Run once in the napari console (`Plugins → napari console`):
```python
from napari.settings import get_settings
settings = get_settings()
settings.plugins.extension2reader[".zarr"] = "napari-ome-zarr"
settings.save()
```
This persists across sessions.

**Solution 2: Upgrade napari-ome-zarr**
```bash
uv pip install --upgrade napari-ome-zarr
```
Newer versions handle the reader conflict more gracefully.

### Napari Zarr Version Mismatch Warning

**Symptom:**
```
WARNING: version mismatch: detected: FormatV04, requested: FormatV05
```

**Cause:**
The zarr file uses OME-NGFF v0.4 metadata (Zarr v2 format) but `napari-ome-zarr` prefers v0.5. This is a **non-fatal warning** — the data loads and displays correctly. NGFF v0.5 requires Zarr v3 format which is a larger migration.

**Solution:**
This warning is safe to ignore. The data will load correctly. Upgrading `napari-ome-zarr` to the latest version may reduce or suppress the warning.

### IndexError in Napari Volumetric (3D) Mode

**Symptom:**
```
IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed
```
Error occurs in `ScalarFieldBase._get_value_ray` when moving the mouse in volumetric/3D mode with OME-Zarr files that have `coordinateTransformations` (voxel scale metadata).

**Cause:**
This is a napari async slicing race condition. When switching to 3D mode with multi-timepoint data, napari's async slicer needs to reload the data as a 3D subvolume. If the mouse moves before loading completes, the ray-caster tries to index a stale 2D slice with 3D coordinates.

Additionally, `napari-ome-zarr`'s `transform_scale` function uses `.pop()` which mutates the cached `coordinateTransformations` metadata in-place, potentially corrupting scale values for subsequent reads.

**Solution:**
Call the BFS2 monkey-patch after creating the napari viewer:
```python
import napari
viewer = napari.Viewer()

from bfs2.visualization.napari_viewer import patch_napari_3d_value_error
patch_napari_3d_value_error(viewer)
```

This applies three fixes:
1. **IndexError** — catches and returns `None` during async 2D→3D transitions
2. **`.pop()` mutation** — deep-copies metadata before `transform_scale` modifies it
3. **Additive blending** — hooks into layer insertion events to set `blending = "additive"` on all Image layers (napari-ome-zarr does not read blending from OMERO metadata)

Layers created through BFS2's `add_image_layer` / `add_labels_layer` are already patched automatically for the IndexError.

---

## Testing Issues

### Tests Fail to Run

**Symptom:**
```
pytest: command not found
```

**Solution:**
```bash
conda activate bfs2
uv pip install --system -r install/requirements/requirements-dev.txt
pytest
```

### Tests Fail with Import Errors

**Symptom:**
```
ImportError: cannot import name 'run_crop'
```

**Solution:**
```bash
# Install BFS2 in editable mode
uv pip install --system -e .

# Verify
python -c "import bfs2; print(bfs2.__file__)"   # must point at your checkout
```

### GPU Tests Fail on CPU-Only System

**Symptom:**
```
CUDA driver version is insufficient for CUDA runtime version
```

**Solution:**
```bash
# Skip GPU tests
pytest -m "not gpu"

# Or configure pytest to always skip
# pytest.ini:
# [pytest]
# markers =
#     gpu: skip by default
```

### Tests Take Too Long

**Solution:**
```bash
# Run only fast tests
pytest -m "unit and not slow"

# Use parallel execution
pytest -n auto
```

---

## Getting Help

If you're still stuck:

1. **Search Existing Issues:**
   - [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
   - Look for similar problems

2. **Check Documentation:**
   - [Installation Guide](installation.md)
   - [Parameter Guide](BFS2_Parameter_Guide.md)
   - [Testing Docs](testing/index.md)

3. **Create New Issue:**
   - Include error messages
   - Provide system info (OS, Python version, GPU)
   - Share minimal reproducible example

4. **Join Discussions:**
   - [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
   - Ask questions, share experiences

5. **Contact Developers:**
   - Email: [your-email@example.com]
   - Include "BFS2" in subject line

---

## System Information Collection

When reporting issues, include this information:

```bash
# System info script
python << EOF
import sys
import platform
import cellpose
import torch
import numpy as np

print(f"OS: {platform.system()} {platform.release()}")
print(f"Python: {sys.version}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Cellpose: {cellpose.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Conda environment
import subprocess
result = subprocess.run(["conda", "list"], capture_output=True, text=True)
print("\nConda packages:")
print(result.stdout)
EOF
```

Save output and include in issue reports.
