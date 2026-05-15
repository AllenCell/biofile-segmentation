# Quick Start Guide

Get started with BFS2 in minutes! This guide walks you through your first analysis.

## Prerequisites

- BFS2 installed ([installation.md](installation.md))
- Both environments created (bfs2 and bfs2-cp3)
- Sample microscopy data (ND2, CZI, or OME-TIFF format)

---

## 5-Minute Quickstart

### 1. Activate Environment

```bash
conda activate bfs2
```

### 2. Launch GUI

```bash
cd BFS
streamlit run BFS.py
```

The GUI will open in your browser at `http://localhost:8501`

### 3. Configure Parameters

In the GUI:

1. **Input Data:**
   - Set `raw_path` to your microscopy file (e.g., `/path/to/data.nd2`)
   - Set `project_path` to output directory

2. **Enable Pipeline Steps:**
   - Check boxes for desired steps (Crop, Denoise, etc.)

3. **Set Basic Parameters:**
   - `seg_method`: "2d_stitched" (for 3D data) or "3d"
   - `seg_workers`: 4-8 (based on your CPU cores)
   - `denoise_channels`: Channels to denoise (e.g., "0,1")

4. **Save Parameters:**
   - Click "Save Parameters to CSV"
   - File saved to `project_path/parameters.csv`

### 4. Run Pipeline

```bash
# Still in bfs2 environment
python -m bfs2.workflows.run_pipeline --params_csv /path/to/parameters.csv
```

### 5. View Results

```bash
# Results are in project_path/
ls project_path/
# SEG/          - Segmentation masks
# TRACK/        - Tracking results
# FEATURES/     - Extracted features
# QC/           - Quality control outputs
```

---

## Detailed Walkthrough

### Example: Complete 3D Cell Segmentation

Let's segment cells in a 3D time-lapse ND2 file.

#### Step 1: Prepare Data

```bash
# Example data structure
/data/
  └── experiment_001.nd2  # 4D data: (T=10, Z=40, Y=512, X=512, C=2)
```

#### Step 2: Create Parameters File

**Option A: Using GUI (Recommended)**

```bash
conda activate bfs2
streamlit run BFS.py
```

Configure in GUI:
- `raw_path`: `/data/experiment_001.nd2`
- `project_path`: `/data/experiment_001_output`
- `crop_enabled`: True
- `crop_mode`: "xy_only"
- `denoise_enabled`: True
- `denoise_channels`: "0,1"
- `denoise_method`: "Dynamic"
- `seg_enabled`: True
- `seg_method`: "2d_stitched"
- `seg_channels`: "0"
- `seg_diameter`: 30.0
- `track_enabled`: True

**Option B: Using CSV Template**

```bash
# Copy template
cp docs/examples/parameters_template.csv my_parameters.csv

# Edit with your values
nano my_parameters.csv
```

#### Step 3: Run Preprocessing Steps

**3.1 Crop (Optional but Recommended)**

```bash
conda activate bfs2
python << EOF
from bfs2.preprocessing.crop import run_crop
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_crop(params)
EOF
```

Output: `project_path/Cropped/experiment_001_cropped.ome.tiff`

**3.2 Denoise with Cellpose 3**

```bash
# Switch to CP3 environment!
conda activate bfs2-cp3

python << EOF
from bfs2.preprocessing.denoise import run_denoise
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_denoise(params)
EOF
```

Output: `project_path/Denoised/experiment_001_denoised.ome.tiff`

**3.3 Black Reference Subtraction (if needed)**

```bash
conda activate bfs2  # Switch back to main environment

python << EOF
from bfs2.preprocessing.black_reference import run_black_reference
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_black_reference(params)
EOF
```

#### Step 4: Run Segmentation

```bash
conda activate bfs2

python << EOF
from bfs2.segmentation.segment import run_segmentation
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_segmentation(params)
EOF
```

Output: `project_path/SEG/experiment_001_seg.tiff`

#### Step 5: Run Tracking

```bash
python << EOF
from bfs2.tracking.track import run_tracking
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_tracking(params)
EOF
```

Output: `project_path/TRACK/experiment_001_tracked.tiff`

#### Step 6: Extract Features

```bash
python << EOF
from bfs2.features.extract import run_feature_extraction
from bfs2.utils.io import load_parameters

params = load_parameters("my_parameters.csv")
run_feature_extraction(params)
EOF
```

Output: `project_path/FEATURES/experiment_001_features.csv`

#### Step 7: Visualize Results

```bash
# Launch Napari viewer
python << EOF
from bfs2.visualization.viewer import view_results
from bioio import BioImage

# Load data
raw = BioImage("project_path/Cropped/experiment_001_cropped.ome.tiff")
seg = BioImage("project_path/SEG/experiment_001_seg.tiff")
tracked = BioImage("project_path/TRACK/experiment_001_tracked.tiff")

# View in Napari
view_results(raw, seg, tracked)
EOF
```

---

## Common Workflows

### Workflow 1: Simple 2D Segmentation

For 2D data or z-projected data:

```python
from bfs2.utils.io import load_parameters
from bfs2.segmentation.segment import run_segmentation

# Minimal parameters
params = {
    "raw_path": "/data/2d_image.tif",
    "project_path": "/data/output",
    "seg_enabled": "True",
    "seg_method": "2d",
    "seg_channels": "0",
    "seg_diameter": 25.0,
}

run_segmentation(params)
```

### Workflow 2: 3D Volume Segmentation (No Time)

For single 3D volumes:

```python
params = {
    "raw_path": "/data/3d_volume.nd2",
    "project_path": "/data/output",
    "seg_enabled": "True",
    "seg_method": "3d",  # True 3D segmentation
    "seg_channels": "0",
    "seg_diameter": 30.0,
    "seg_anisotropy": 2.0,  # Z anisotropy
}

run_segmentation(params)
```

### Workflow 3: Time-Lapse with Tracking

For 4D data (T, Z, Y, X):

```python
params = {
    "raw_path": "/data/timelapse.nd2",
    "project_path": "/data/output",
    "seg_enabled": "True",
    "seg_method": "2d_stitched",
    "seg_channels": "0",
    "seg_diameter": 28.0,
    "track_enabled": "True",
    "track_max_distance": 50.0,
    "track_max_gap": 2,
}

from bfs2.workflows.run_pipeline import main
main(params_csv="my_params.csv")
```

### Workflow 4: Multi-Channel Feature Extraction

Extract features from multiple channels:

```python
params = {
    "raw_path": "/data/multichannel.nd2",
    "project_path": "/data/output",
    "seg_channels": "0",  # Segment on nuclear channel
    "feature_channels": "0,1,2",  # Extract from all channels
    "feature_morphology": "True",
    "feature_intensity": "True",
}

from bfs2.features.extract import run_feature_extraction
run_feature_extraction(params)
```

---

## Using the Command Line

### BFS CLI Commands

BFS2 provides a unified `bfs` CLI entry point:

```bash
# Full pipeline
bfs pipeline input.nd2 --stages preprocess,segment,track,features --output-dir output/

# Individual stages
bfs preprocess input.nd2 --output-dir output/
bfs segment output/ --channel 0
bfs track output/ --max-distance 50

# Batch processing with CSV configuration
bfs batch params.csv dataset.csv --stages preprocess,segment,track,features --output-dir output/
```

### Legacy Module Commands

The pipeline modules can also be run directly:

```bash
# Crop only
python -m bfs2.preprocessing.crop --params_csv parameters.csv

# Denoise only (requires bfs2-cp3 environment!)
conda activate bfs2-cp3
python -m bfs2.preprocessing.denoise --params_csv parameters.csv
conda activate bfs2  # Switch back

# Segment only
python -m bfs2.segmentation.segment --params_csv parameters.csv

# Track only
python -m bfs2.tracking.track --params_csv parameters.csv

# Extract features only
python -m bfs2.features.extract --params_csv parameters.csv
```

### Remote File Support (S3/HTTPS)

BFS2 supports streaming ND2/CZI files directly from remote URLs:

```bash
# Process file from S3 (no download required)
bfs pipeline "s3://bucket/data.nd2" --stages preprocess,segment --output-dir output/

# Process file from HTTPS
bfs pipeline "https://server.com/data.nd2" --stages segment --output-dir output/
```

**Bandwidth Optimization:** When using 3D bounding box cropping with remote files, BFS2 automatically minimizes network I/O by only fetching Z-slices within the crop region (see [Parameter Guide - Bandwidth Optimization](BFS2_Parameter_Guide.md#35-bandwidth-optimization-for-remote-files)).

---

## GPU Acceleration

### Enable GPU for Segmentation

```bash
# Use GPU environment
conda activate bfs2-gpu

# GPU will be auto-detected by Cellpose
python -m bfs2.segmentation.segment --params_csv parameters.csv
```

### Verify GPU Usage

```python
import torch
from cellpose import core

print(f"PyTorch GPU: {torch.cuda.is_available()}")
print(f"Cellpose GPU: {core.use_gpu()}")

# Expected output:
# PyTorch GPU: True
# Cellpose GPU: True
```

### GPU vs CPU Performance

| Dataset Size | CPU Time | GPU Time | Speedup |
|--------------|----------|----------|---------|
| Small (512² × 10 slices) | 45s | 8s | 5.6x |
| Medium (1024² × 40 slices) | 8m | 1.2m | 6.7x |
| Large (2048² × 100 slices) | 45m | 6m | 7.5x |

---

## Batch Processing

### Process Multiple Files

```python
from pathlib import Path
from bfs2.workflows.run_pipeline import main

# Find all ND2 files
data_dir = Path("/data/experiment/")
nd2_files = list(data_dir.glob("*.nd2"))

for nd2_file in nd2_files:
    print(f"Processing {nd2_file.name}...")

    # Create output directory
    output_dir = data_dir / f"{nd2_file.stem}_output"
    output_dir.mkdir(exist_ok=True)

    # Update parameters
    params = {
        "raw_path": str(nd2_file),
        "project_path": str(output_dir),
        # ... other params ...
    }

    # Run pipeline
    main(params_dict=params)
```

### Parallel Batch Processing

```bash
# Use GNU Parallel (Linux/macOS)
find /data/ -name "*.nd2" | parallel -j 4 \
    python -m bfs2.workflows.run_pipeline --raw_path {} --project_path {.}_output

# Or use Python multiprocessing
python << EOF
from multiprocessing import Pool
from pathlib import Path
from bfs2.workflows.run_pipeline import main

def process_file(nd2_path):
    main(raw_path=str(nd2_path), project_path=f"{nd2_path.stem}_output")

nd2_files = list(Path("/data").glob("*.nd2"))
with Pool(4) as p:
    p.map(process_file, nd2_files)
EOF
```

---

## Tips and Tricks

### 1. Start Small

Test on a subset before processing full dataset:

```python
# Process only first 5 timepoints
params["seg_timepoints"] = "0-4"
```

### 2. Monitor Progress

BFS2 shows progress bars for long operations:

```
Processing timepoint 5/100: 100%|████████| 512/512 [00:23<00:00, 21.5 slices/s]
```

### 3. Check Outputs Incrementally

Visualize intermediate results:

```python
# After cropping
from bioio import BioImage
import napari

img = BioImage("project_path/Cropped/data_cropped.ome.tiff")
viewer = napari.view_image(img.data)
```

### 4. Save Quality Control Outputs

Enable QC diagnostics:

```python
params["qc_enabled"] = "True"
# Creates project_path/QC/ with diagnostic plots
```

### 5. Optimize Parameters Iteratively

Use GUI to test parameter combinations:

1. Load data in Streamlit
2. Adjust parameters
3. Run segmentation
4. View results
5. Iterate until satisfied

---

## Example Datasets

### Download Test Data

```bash
# Small test dataset (50MB)
wget https://example.com/bfs2_test_small.nd2

# Medium dataset (500MB)
wget https://example.com/bfs2_test_medium.nd2
```

### Provided Examples

The repository includes example data in `tests/data/`:

```bash
tests/data/
├── small_3d.tif          # 10 × 128 × 128 (Z, Y, X)
├── small_4d.tif          # 5 × 10 × 128 × 128 (T, Z, Y, X)
├── multichannel.nd2      # 2 channels
└── parameters_template.csv
```

Run examples:

```bash
pytest tests/test_integration/test_pipeline_e2e.py -v -s
```

---

## Next Steps

Now that you've run your first analysis:

1. **Learn Parameters:** Read [BFS2_Parameter_Guide.md](BFS2_Parameter_Guide.md)
2. **Optimize Settings:** Experiment with segmentation parameters
3. **Batch Process:** Scale up to multiple datasets
4. **Extract Features:** Analyze feature outputs in Python/R
5. **Contribute:** See [CONTRIBUTING.md](https://github.com/AllenCell/biofile-segmentation/blob/main/CONTRIBUTING.md)

---

## Common Issues

### "Module not found: bfs2"

```bash
# Install in editable mode
conda activate bfs2
uv pip install --system -e .
```

### "Cellpose version conflict"

```bash
# Ensure correct environment for each step:
# Denoising → bfs2-cp3
# Everything else → bfs2
```

### "Out of memory"

```python
# Reduce workers or batch size
params["seg_workers"] = 2  # Instead of 8
params["seg_batch_size"] = 8  # Instead of 32
```

For more troubleshooting, see [troubleshooting.md](troubleshooting.md).

---

## Support

- Documentation: [https://allencell.github.io/biofile-segmentation/](https://allencell.github.io/biofile-segmentation/)
- Issues: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Discussions: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
