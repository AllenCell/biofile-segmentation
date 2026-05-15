# Quick Start Guide

Get started with BFS2 in minutes! This guide walks you through your first analysis.

## Prerequisites

- BFS2 installed ([installation.md](installation.md))
- Sample microscopy data (ND2, CZI, or OME-TIFF format)

---

## 5-Minute Quickstart

### 1. Launch the GUI

```bash
# If installed via the standalone installer:
./bfs2-ui.sh          # Linux
# bfs2-ui.bat          # Windows

# Or manually with a virtual environment:
source .venv/bin/activate   # Linux/WSL
# .venv\Scripts\activate    # Windows
streamlit run BFS.py
```

The GUI will open in your browser at `http://localhost:8501`

### 2. Configure Parameters

In the GUI:

1. **Load Data:**
   - Select your microscopy file (ND2, CZI, TIFF)
   - Set timepoint range and scene selection
   - Configure 3D bounding box crop (optional, speeds up testing)

2. **Preprocess:**
   - Enable black reference subtraction, Z-attenuation correction, denoising as needed

3. **Segment:**
   - Choose Cellpose model (default: `cpsam` generalist)
   - Adjust flow/cellprob thresholds
   - Configure ROI detection channel

4. **Features & Track:**
   - Select feature channels and metrics
   - Configure tracking method and search radius

5. **Save Parameters:**
   - Click "Save" in the sidebar
   - Settings are written to `{project}/configs/processing_parameters.csv`

### 3. Run Pipeline (Headless)

```bash
source .venv/bin/activate   # Linux/WSL

# Run the batch pipeline with the saved parameters
bfs batch configs/processing_parameters.csv data/file_list.csv \
  --stages preprocess,segment,features,track \
  --output-dir project/ --gpu
```

### 4. View Results

```bash
# Results are in your project directory
ls project/
# preprocessed/    - Preprocessed images
# segmented/       - Segmentation masks
# tracked/         - Tracking results
# features/        - Extracted features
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

#### Step 2: Configure via GUI (Recommended)

```bash
source .venv/bin/activate
streamlit run BFS.py
```

In the GUI:
- **Load Data**: Select your ND2 file, set timepoint range
- **Preprocess**: Enable denoising and any corrections needed
- **Segment**: Choose model, tune flow/cellprob thresholds on 1-2 timepoints
- **Track**: Configure search radius and gap closing
- **Features**: Select channels and metrics
- **Save**: Click "Save" to export all settings to `processing_parameters.csv`

#### Step 3: Run via Python API

```python
from bfs2.api import run_segmentation, run_features, run_tracking
from bfs2.types.requests import SegmentationRequest, FeatureRequest, TrackingRequest
from pathlib import Path

# Segment nuclei
seg_request = SegmentationRequest(
    input_path=Path("data/experiment_001.nd2"),
    channel="DAPI",
    output_dir=Path("output/segmentation"),
    use_gpu=True,
)
seg_result = run_segmentation(seg_request)

if seg_result.success:
    print(f"Segmented {seg_result.num_objects} objects")

# Extract features (before tracking)
feat_request = FeatureRequest(
    masks_dir=Path("output/segmentation"),
    raw_dir=Path("data/experiment_001"),
    channels=["DAPI"],
    output_dir=Path("output/features"),
)
feat_result = run_features(feat_request)

# Track nuclei over time
track_request = TrackingRequest(
    masks_dir=Path("output/segmentation"),
    output_dir=Path("output/tracking"),
)
track_result = run_tracking(track_request)
```

#### Step 4: Or Run via CLI

```bash
# Full pipeline on a single file
bfs pipeline \
  --input-path data/experiment_001.nd2 \
  --stages preprocess,segment,features,track \
  --output-dir output/

# Or batch process multiple files
bfs batch configs/processing_parameters.csv configs/file_list.csv \
  --stages preprocess,segment,features,track \
  --output-dir output/ --gpu
```

---

## Common Workflows

### Workflow 1: GUI-to-Headless (Recommended)

Optimize parameters interactively, then run headlessly on full dataset:

1. **Tune in GUI** on a few timepoints
2. **Save parameters** to CSV
3. **Create file list** CSV with all files to process
4. **Run headless**: `bfs batch params.csv files.csv --stages preprocess,segment,features,track`

### Workflow 2: Single File Processing

```bash
# Individual stages
bfs preprocess data/image.nd2 --output-dir project/
bfs segment --input-path data/image.nd2 --channel DAPI --model cpsam --use-3d
bfs track --masks-dir project/masks/DAPI
bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
```

### Workflow 3: Multi-Channel Feature Extraction

```python
from bfs2.api import run_features
from bfs2.types.requests import FeatureRequest
from pathlib import Path

feat_request = FeatureRequest(
    masks_dir=Path("project/segmented/DAPI"),
    raw_dir=Path("project/raw"),
    channels=["DAPI", "GFP", "mCherry"],
    output_dir=Path("project/features"),
)
result = run_features(feat_request)
```

---

## Using the Command Line

### BFS CLI Commands

BFS2 provides a unified `bfs` CLI entry point:

```bash
# Full pipeline
bfs pipeline input.nd2 --stages preprocess,segment,features,track --output-dir output/

# Individual stages
bfs preprocess input.nd2 --output-dir output/
bfs segment --input-path output/ --channel DAPI
bfs track --masks-dir output/masks/DAPI

# Batch processing with CSV configuration
bfs batch params.csv dataset.csv --stages preprocess,segment,features,track --output-dir output/

# System info and querying
bfs info
bfs version
bfs query project/ --sql "SELECT * FROM features LIMIT 10"
```

See [CLI Reference](cli.md) for the full CLI documentation.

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

### Verify GPU Setup

```python
import torch
from cellpose import core

print(f"PyTorch GPU: {torch.cuda.is_available()}")
print(f"Cellpose GPU: {core.use_gpu()}")
```

### GPU vs CPU Performance

| Dataset Size | CPU Time | GPU Time | Speedup |
|--------------|----------|----------|---------|
| Small (512² × 10 slices) | 45s | 8s | 5.6x |
| Medium (1024² × 40 slices) | 8m | 1.2m | 6.7x |
| Large (2048² × 100 slices) | 45m | 6m | 7.5x |

---

## Tips and Tricks

### 1. Start Small

Use 3D bounding box cropping or limit timepoints for fast testing:
- Enable crop in the GUI Load Data page
- Or set timepoint range to `"1-5"` for quick iteration

### 2. Check Outputs Incrementally

Visualize intermediate results in the GUI before running the full pipeline.

### 3. Save Quality Control Outputs

Enable diagnostic plots in preprocessing and segmentation settings to verify corrections and ROI detection.

### 4. Optimize Parameters Iteratively

1. Load data in the Streamlit GUI
2. Adjust parameters
3. Run on 1-2 timepoints
4. Verify results
5. Iterate until satisfied, then run headless on full dataset

---

## Common Issues

### "Module not found: bfs2"

```bash
# Install in editable mode
source .venv/bin/activate
uv pip install --system -e .
```

### "Cellpose version conflict"

BFS2 uses separate environments for Cellpose 3 (denoising) and Cellpose 4 (segmentation). The main environment handles CP4; CP3 denoising is called as a subprocess automatically.

### "Out of memory"

```bash
# Reduce batch size or workers in parameters CSV
# Or use 3D bounding box cropping for testing
```

For more troubleshooting, see [troubleshooting.md](troubleshooting.md).

---

## Next Steps

1. **Learn Parameters:** Read the [Parameter Guide](BFS2_Parameter_Guide.md)
2. **CLI Reference:** See [CLI Usage](cli.md) for headless workflows
3. **Plugins:** Write custom postprocessing with the [Plugin System](PLUGINS.md)
4. **Contribute:** See [Contributing](contributing.md)

---

## Support

- Documentation: [https://allencell.github.io/biofile-segmentation/](https://allencell.github.io/biofile-segmentation/)
- Issues: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Discussions: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
