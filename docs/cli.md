# BFS 2.0 CLI - Headless Pipeline Execution

## Overview

BFS 2.0 supports headless command-line execution for automated pipeline processing. This allows you to run pipeline stages (preprocessing, segmentation, tracking, feature extraction, classification, and postprocessing) without the Streamlit GUI.

## Quick Start

```bash
# Modern CLI (recommended) - default stages: preprocess,segment,track,features
bfs batch configs/processing_parameters.csv data/dataset_paths.csv

# Include classification and postprocessing
bfs batch params.csv dataset.csv --stages preprocess,segment,track,features,classify,postprocess

# With specific stages
bfs batch params.csv dataset.csv --stages preprocess,segment,track,features

# Individual commands
bfs segment --input-path data/image.nd2 --channel DAPI
bfs track --masks-dir project/masks/DAPI
bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
bfs postprocess --project-dir project/

# Full pipeline
bfs pipeline --input-path data/image.nd2 --stages preprocess,segment,track,features

# Show help
bfs --help
bfs batch --help
bfs postprocess --help
```

> **Note**: The `bfs` command is the only supported CLI entry point. It is installed automatically when BFS2 is installed via `pip install -e .` or the standalone installer.

## Commands

### `bfs batch` - Batch Processing from CSV

The main entry point for headless batch processing. Reads parameters from a `processing_parameters.csv` and processes multiple files listed in a dataset CSV.

```bash
bfs batch <params_csv> <dataset_csv> [options]
```

**Arguments**:
- `params_csv`: Path to processing parameters CSV (exported from GUI)
- `dataset_csv`: Path to CSV with file paths (`scene_path` or `path` column)

**Options**:
- `--stages`: Comma-separated stages (default: `preprocess,segment,track,features`)
- `--output-dir`: Base output directory (default: `project`)
- `--gpu`: Use GPU acceleration (default: True)
- `--verbose`: Show detailed output

**Supported stages**: `preprocess`, `segment`, `track`, `features`, `classify`, `postprocess`, `plugins`

### `bfs segment` - Segmentation

```bash
bfs segment --input-path data/image.nd2 --channel DAPI [options]
```

### `bfs track` - Tracking

```bash
bfs track --masks-dir project/masks/DAPI [options]
```

### `bfs features` - Feature Extraction

```bash
bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
```

### `bfs classify` - Classification

```bash
bfs classify --features-path project/FEATURES/features.parquet [options]
```

### `bfs postprocess` - OME-Zarr Conversion & Manifest

Convert TIFF folders to OME-Zarr, optionally copy to network and generate manifests.

```bash
bfs postprocess --project-dir project/ [options]
```

**Options**:
- `--output-dir-name`: Zarr output subdirectory (default: `ZarrOut`)
- `--xy-chunk`: XY chunk size (default: 1024)
- `--z-chunk`: Z chunk size (default: 64)
- `--clevel`: Compression level 0-5 (default: 1)
- `--threads`: Threads per worker (default: 8)
- `--workers`: Parallel workers (default: 4)
- `--zarr-format`: Zarr format version 2 or 3 (default: 2)
- `--network-base`: Network path for copy (empty = skip)
- `--copy-workers`: Threads for network copy (default: 8)
- `--manifest-format`: `yaml` or `csv` (default: yaml)
- `--manifest-name`: Short manifest name

### `bfs pipeline` - Pipeline Execution

Run pipeline stages on a single input file:

```bash
bfs pipeline --input-path data/image.nd2 --stages preprocess,segment,track,features,classify,postprocess
```

### `bfs query` - Query Feature Data

Query feature data using SQL via DuckDB:

```bash
bfs query project/ --sql "SELECT * FROM features WHERE area > 100" --limit 50
bfs query project/ --output csv
```

**Options**:
- `--sql`: SQL query to run (optional, defaults to SELECT *)
- `--run-id`: Filter by specific run ID
- `--output`: Output format: `table`, `csv`, or `json` (default: table)
- `--limit`: Max rows to return

**Note**: Requires optional `duckdb` dependency (`pip install duckdb`).

### `bfs service` - REST API Server

Start a FastAPI REST API server:

```bash
bfs service --host 0.0.0.0 --port 8000 --workers 4
```

**Options**:
- `--host`: Bind address (default: 0.0.0.0)
- `--port`: Port number (default: 8000)
- `--reload`: Enable auto-reload for development
- `--workers`: Number of worker processes

**Note**: Requires optional `fastapi` dependency.

### `bfs info` / `bfs version`

```bash
bfs info      # System info, GPU status, CUDA version
bfs version   # Version number
```

## File Formats

### Processing Parameters CSV

This file contains all pipeline settings and is automatically created/managed by the GUI. Each GUI page has its own "Save Parameters" button — click it on each page to export that page's settings to the shared CSV file.

**Format**: `Parameter,Value,Stage,Description`

> **Note**: The CSV `Stage` column uses descriptive names (e.g., `"preprocessing"`, `"classification"`) while `--stages` uses short codes (e.g., `preprocess`, `classify`). Mapping: `preprocessing` → `preprocess`, `segmentation` → `segment`, `tracking` → `track`, `classification` → `classify`, `postprocessing` → `postprocess`.

**Key Parameters by Stage**:

| Stage | Key Parameters |
|-------|---------------|
| **Preprocessing** | `enable_black_ref`, `enable_z_correction`, `enable_time_correction`, `enable_denoise`, `denoise_mode`, `max_gain` |
| **Segmentation** | `nuclei_seg_model`, `seg_method`, `flow_threshold`, `cellprob_threshold`, `diameter`, `seg_channel`, `seg_gpu` |
| **Tracking** | `tracking_method`, `search_radius`, `max_gap_length`, `enable_mitosis`, `enable_gap_closing`, `post_filter_min_track_len` |
| **Features** | `gpu_metrics`, `measure_channels`, `norm`, `cp_enable_intensity`, `cp_enable_texture`, `features_output_file` |
| **Classification** | `cls_model_type`, `cls_model_file`, `cls_annotations_file`, `cls_min_confidence`, `cls_normalize` |
| **Postprocessing** | `post_xy_chunk`, `post_z_chunk`, `post_clevel`, `post_workers`, `post_zarr_format`, `post_output_dir_name`, `post_network_base`, `post_manifest_format` |

**Example**:
```csv
Parameter,Value,Stage,Description
enable_black_ref,True,preprocessing,Enable black reference correction
enable_denoise,True,denoise,Run CP3 denoising
nuclei_seg_model,cpsam,segment,Cellpose nuclei model
seg_method,3d,segment,Segmentation method
search_radius,50.0,tracking,Max search distance
post_xy_chunk,1024,postprocessing,XY chunk size for zarr
classify_type,random_forest,classification,Classifier type
output_base_dir,/projects/my_experiment,io,Root folder for outputs
```

### Dataset Paths CSV

Lists all files to process with optional per-file configurations.

**Required Columns**:
- `path` (or `scene_path`, `file_path`, `input_path`): Path to input file
- `selected`: Boolean indicating if file should be processed

**Optional Columns**:
- `scenes`: Scene selection (e.g., "0", "0,1,2", "all")
- `tp_start`: Start timepoint (1-based)
- `tp_end`: End timepoint
- `channels`: Channels to process

**Example**:
```csv
path,selected,scenes,tp_start,tp_end,channels,status
C:/data/exp1/sample1.nd2,True,0,1,50,0,pending
C:/data/exp1/sample2.nd2,True,0,1,50,0,pending
C:/data/exp1/control.nd2,False,0,1,50,0,skip
```

## Integration with GUI

The CLI and GUI share the same parameter CSV format, ensuring results from GUI mode can be replicated headlessly:

1. **Configure in GUI**: Use the Streamlit interface to set all parameters
2. **Save Parameters**: Click "Save Parameters" on each page (parameters are saved to `configs/processing_parameters.csv`)
3. **Save Dataset**: Save file list CSV from the Load Data page
4. **Run Headlessly**:
   ```bash
   bfs batch configs/processing_parameters.csv configs/dataset_paths.csv \
     --stages preprocess,segment,track,features,classify,postprocess
   ```

## Workflow Examples

### Example 1: Full Pipeline

```bash
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages preprocess,segment,track,features,classify,postprocess --verbose
```

### Example 2: Segmentation + Tracking Only

```bash
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages segment,track
```

### Example 3: Postprocessing Only

```bash
# Using batch mode
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages postprocess

# Or standalone command (no dataset CSV needed)
bfs postprocess --project-dir /path/to/project \
  --xy-chunk 1024 --z-chunk 64 --zarr-format 2
```

### Example 4: Classification After Features

```bash
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages classify
```

### Example 5: Standalone Commands

```bash
# Segment a single file
bfs segment --input-path data/sample.nd2 --channel DAPI --model cyto3

# Track from masks
bfs track --masks-dir project/masks/DAPI --search-radius 50

# Extract features
bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP

# Convert to OME-Zarr
bfs postprocess --project-dir project/ --zarr-format 2

# Classify cells
bfs classify --features-path project/FEATURES/features.parquet
```

## Exit Codes

- **0**: Pipeline completed successfully
- **1**: General error (invalid inputs, pipeline failure, etc.)
- **130**: Interrupted by user (Ctrl+C)

## Troubleshooting

### CLI Not Found

```bash
# Ensure bfs2 is installed
pip install -e ".[dev]"

# Verify CLI is available
bfs --help
```

### Parameters Not Loading

```bash
# Regenerate parameters using GUI
streamlit run BFS.py
# Configure settings on each page
# Click "Save Parameters" on each page
```

### Files Not Processing

```bash
# Check path column exists in dataset CSV
head -1 data/my_dataset.csv

# Ensure selected=True for files you want to process
```

## Support

For issues, questions, or feature requests:
- Main documentation: [README.md](https://github.com/AllenCell/biofile-segmentation/blob/main/README.md)
- GitHub issues: [https://github.com/AllenCell/biofile-segmentation/issues](https://github.com/AllenCell/biofile-segmentation/issues)
