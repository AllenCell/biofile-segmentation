# BFS 2.0 CLI - Headless Pipeline Execution

## Overview

BFS 2.0 supports headless command-line execution for automated pipeline processing. This allows you to run pipeline stages (preprocessing, segmentation, feature extraction, classification, tracking, and postprocessing) without the Streamlit GUI.

## Quick Start

```bash
# Batch processing (recommended) - default stages: preprocess,segment,features,classify,track
bfs batch configs/processing_parameters.csv data/dataset_paths.csv

# With specific stages
bfs batch params.csv dataset.csv --stages preprocess,segment,features,track

# Include postprocessing
bfs batch params.csv dataset.csv --stages preprocess,segment,features,classify,track,postprocess

# Individual commands
bfs preprocess input.nd2 --output-dir output/
bfs segment --input-path data/image.nd2 --channel DAPI
bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
bfs classify --features-path project/FEATURES/features.parquet
bfs track --masks-dir project/masks/DAPI
bfs postprocess --project-dir project/

# Full pipeline (single file)
bfs pipeline --input-path data/image.nd2 --stages preprocess,segment,features,classify,track

# Beaker (AI2 cluster) distributed processing
bfs beaker spec params.csv dataset.csv --gpu-count 8 --num-nodes 4
bfs beaker submit beaker-spec.yaml
bfs beaker status 01HXYZ123

# System info
bfs info
bfs version
bfs --help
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
- `--stages`: Comma-separated stages (default: `preprocess,segment,features,classify,track`)
- `--output-dir`: Base output directory (default: `project`)
- `--gpu`: Use GPU acceleration (default: True)
- `--verbose`: Show detailed output
- `--shard-index`: Process only shard N of the dataset (0-based). Auto-detected from `BEAKER_REPLICA_RANK` env var if not set
- `--num-shards`: Total number of shards to split dataset into. Auto-detected from `BEAKER_REPLICA_COUNT` env var if not set

**Supported stages**: `preprocess`, `segment`, `features`, `classify`, `track`, `postprocess`, `plugins`

**Stage order**: preprocess → segment → features → classify → track → postprocess. Classification runs before tracking so that phenotype predictions are available for phenotype-based track splitting.

**Examples**:
```bash
# Full pipeline
bfs batch params.csv dataset.csv --stages preprocess,segment,features,classify,track,postprocess --verbose

# Segmentation only
bfs batch params.csv dataset.csv --stages segment

# Distributed processing across 4 nodes
bfs batch params.csv dataset.csv --shard-index 0 --num-shards 4

# Windows paths
bfs batch F:\Project\configs\processing_parameters.csv F:\Project\paths_csv\file_list.csv --stages preprocess,segment,features,classify,track,postprocess --output-dir F:\Project --gpu
```

### `bfs preprocess` - Preprocessing

Run preprocessing (denoising, black reference subtraction, z-attenuation correction) on input files.

```bash
bfs preprocess <input_path> [options]
```

**Arguments**:
- `input_path`: Path to input file (ND2, CZI, TIFF)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--channels`: Comma-separated list of channels to process
- `--denoise`: Enable Cellpose 3 denoising (default: True)
- `--black-reference`: Enable black reference subtraction (default: True)
- `--z-attenuation`: Enable z-attenuation correction (default: True)
- `--gpu-device`: GPU device index (default: 0)
- `--gpu-devices`: Comma-separated GPU device IDs for multi-GPU
- `--gpu-slots-per-device`: Concurrent tasks per GPU (default: 1)
- `--gpu-auto-tune`: Auto-tune GPU scheduling (default: True)
- `--verbose`: Show detailed output

### `bfs segment` - Segmentation

Run 3D cell segmentation using Cellpose.

```bash
bfs segment --input-path <path> --channel <channel> [options]
```

**Arguments**:
- `--input-path`: Path to input file or preprocessed directory (required)
- `--channel`: Channel name for segmentation (required)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--model`: Cellpose model type, e.g. `cpsam`, `cyto3`, or path to custom model (default: `cpsam`)
- `--diameter`: Expected nucleus diameter in pixels (default: auto-detect)
- `--flow-threshold`: Flow error threshold, 0-1 (default: 0.4)
- `--cellprob-threshold`: Cell probability threshold, -6 to 6 (default: 0.0)
- `--min-size`: Minimum object size in voxels (default: 100)
- `--gpu`: Use GPU acceleration (default: True)
- `--gpu-device`: GPU device index (default: 0)
- `--gpu-devices`: Comma-separated GPU device IDs for multi-GPU
- `--gpu-slots-per-device`: Concurrent tasks per GPU (default: 1)
- `--gpu-auto-tune`: Auto-tune GPU scheduling (default: True)
- `--use-3d`: Use 3D segmentation vs 2D stitched (default: True)
- `--verbose`: Show detailed output

**Example**:
```bash
bfs segment --input-path data/sample.nd2 --channel DAPI --model cyto3 --diameter 30
```

### `bfs features` - Feature Extraction

Extract morphology, intensity, and texture features from segmentation masks and raw images.

```bash
bfs features --masks-dir <path> --raw-dir <path> --channels <channels> [options]
```

**Arguments**:
- `--masks-dir`: Directory containing segmentation masks (required)
- `--raw-dir`: Directory containing raw images (required)
- `--channels`: Comma-separated list of channel names (required)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--measurements`: Comma-separated list of measurements (default: `intensity,shape,texture`)
- `--gpu`: Use GPU acceleration (default: True)
- `--output-format`: Output format: `parquet`, `csv`, or `hdf5` (default: `parquet`)
- `--verbose`: Show detailed output

**Example**:
```bash
bfs features --masks-dir project/segmented/DAPI --raw-dir project/raw --channels DAPI,GFP --output-format parquet
```

### `bfs classify` - Classification

Classify cells based on extracted features using supervised machine learning.

```bash
bfs classify --features-path <path> [options]
```

**Arguments**:
- `--features-path`: Path to features file, Parquet or CSV (required)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--model-path`: Path to trained model file (default: train new model)
- `--annotations-path`: Path to annotations JSON for training
- `--classifier-type`: Classifier type: `random_forest`, `gradient_boost`, `svm`, `ridge`, or `logistic` (default: `random_forest`)
- `--gpu`: Use GPU acceleration (default: True)
- `--verbose`: Show detailed output

**Example**:
```bash
# Classify with existing model
bfs classify --features-path project/FEATURES/features.parquet --model-path models/classifier.pkl

# Train and classify
bfs classify --features-path project/FEATURES/features.parquet --annotations-path annotations.json
```

### `bfs track` - Tracking

Run cell tracking on segmentation masks to link objects across timepoints.

```bash
bfs track --masks-dir <path> [options]
```

**Arguments**:
- `--masks-dir`: Directory containing segmentation masks (required)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--channel`: Channel name for filtering
- `--search-radius`: Maximum search radius for linking in pixels (default: 50.0)
- `--gap-frames`: Maximum gap for gap closing (default: 2)
- `--min-track-length`: Minimum track length to keep (default: 3)
- `--gpu`: Use GPU acceleration (default: True)
- `--gpu-device`: GPU device index (default: 0)
- `--gpu-devices`: Comma-separated GPU device IDs for multi-GPU
- `--gpu-slots-per-device`: Concurrent tasks per GPU (default: 1)
- `--gpu-auto-tune`: Auto-tune GPU scheduling (default: True)
- `--verbose`: Show detailed output

**Example**:
```bash
bfs track --masks-dir project/segmented/DAPI --search-radius 50 --gap-frames 3
```

### `bfs postprocess` - OME-Zarr Conversion & Manifest

Convert TIFF folders to OME-Zarr, optionally copy to network and generate manifests.

```bash
bfs postprocess --project-dir <path> [options]
```

**Arguments**:
- `--project-dir`: Project directory containing TIFF folders (required)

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

**Example**:
```bash
bfs postprocess --project-dir /path/to/project --xy-chunk 1024 --z-chunk 64 --zarr-format 2
```

### `bfs pipeline` - Pipeline Execution

Run pipeline stages on a single input file (for quick single-file processing without CSV setup).

```bash
bfs pipeline --input-path <path> [options]
```

**Arguments**:
- `--input-path`: Path to input file (required)

**Options**:
- `--output-dir`: Output directory (default: `project`)
- `--stages`: Comma-separated list of stages (default: `preprocess,segment,features,track`)
- `--channel`: Channel for segmentation
- `--channels`: Channels for feature extraction (comma-separated)
- `--model`: Cellpose model type (default: `cpsam`)
- `--gpu`: Use GPU acceleration (default: True)
- `--verbose`: Show detailed output

**Example**:
```bash
bfs pipeline --input-path data/image.nd2 --stages preprocess,segment,features,classify,track --channel DAPI --model cpsam
```

### `bfs query` - Query Feature Data

Query feature data using SQL via DuckDB.

```bash
bfs query <project_dir> [options]
```

**Arguments**:
- `project_dir`: Project directory containing feature catalog

**Options**:
- `--sql`: SQL query to run (optional, defaults to catalog summary)
- `--run-id`: Filter by specific run ID
- `--output`: Output format: `table`, `csv`, or `json` (default: `table`)
- `--limit`: Max rows to return (default: 100)

**Examples**:
```bash
# Show catalog summary
bfs query project/

# SQL query
bfs query project/ --sql "SELECT * FROM run_001 WHERE area > 100"

# Export as CSV
bfs query project/ --run-id run_001 --output csv --limit 50
```

> **Note**: Requires optional `duckdb` dependency (`pip install duckdb`).

### `bfs service` - REST API Server

Start a FastAPI REST API server for programmatic access.

```bash
bfs service [options]
```

**Options**:
- `--host`: Bind address (default: `0.0.0.0`)
- `--port`: Port number (default: 8000)
- `--reload`: Enable auto-reload for development (default: False)
- `--workers`: Number of worker processes (default: 1)

**Example**:
```bash
bfs service --host 0.0.0.0 --port 8000 --workers 4
```

> **Note**: Requires optional `fastapi` dependency (`pip install bfs2[fastapi]`).

### `bfs beaker` - AI2 Beaker Cluster Commands

Run BFS2 pipelines on AI2 Beaker clusters with automatic multi-node dataset sharding.

#### `bfs beaker spec` - Generate Experiment Spec

Generate a Beaker experiment YAML spec file.

```bash
bfs beaker spec [options]
```

**Options**:
- `--params-csv`: Beaker dataset ID or host path containing params CSV
- `--dataset-csv`: Beaker dataset ID or host path containing dataset CSV
- `--docker-image`: Docker image tag (default: `ghcr.io/allencell/bfs2-gpu:latest`)
- `--cluster`: Beaker cluster name (e.g. `ai2/jupiter-cirrascale-2`)
- `--budget`: Beaker budget account
- `--gpu-count`: GPUs per node (default: 8)
- `--gpu-type`: GPU type: `h100`, `a100`, etc. (default: `h100`)
- `--memory`: Memory per node (default: `64GiB`)
- `--shared-memory`: Shared memory per node (default: `16GiB`)
- `--cpu-count`: CPUs per node (default: 32.0)
- `--num-nodes`: Number of parallel nodes, dataset auto-sharded (default: 1)
- `--stages`: Pipeline stages to run (default: `preprocess,segment,features,track`)
- `--output`: Output YAML file path (default: `beaker-spec.yaml`)
- `--input-data`: Beaker dataset ID, Weka bucket (`weka://...`), or host path for raw data
- `--input-mount`: Mount point for input data (default: `/input`)
- `--priority`: Task priority: `normal`, `high`, `urgent`, `low`, `preemptible` (default: `normal`)
- `--preemptible`: Whether the job can be preempted (default: False)
- `--description`: Experiment description
- `--timeout-hours`: Max runtime per node in hours, 0 = no limit (default: 0)
- `--max-retries`: Auto-retries on preemption/failure, 0-10 (default: 3)

**Example**:
```bash
bfs beaker spec params.csv dataset.csv \
  --cluster ai2/jupiter-cirrascale-2 \
  --gpu-count 8 --gpu-type h100 \
  --num-nodes 4 \
  --stages preprocess,segment,features,track
```

#### `bfs beaker submit` - Submit Experiment

Submit a Beaker experiment from a YAML spec.

```bash
bfs beaker submit <spec_yaml> [options]
```

**Arguments**:
- `spec_yaml`: Path to the Beaker experiment YAML spec

**Options**:
- `--workspace`: Beaker workspace (overrides default)
- `--dry-run`: Print the command without executing (default: False)

**Example**:
```bash
bfs beaker submit beaker-spec.yaml --workspace ai2/bfs2
```

#### `bfs beaker status` - Check Experiment Status

Check the status of a running or completed Beaker experiment.

```bash
bfs beaker status <experiment_id>
```

**Arguments**:
- `experiment_id`: Beaker experiment ID

**Example**:
```bash
bfs beaker status 01HXYZ123
```

### `bfs info` / `bfs version`

```bash
bfs info      # System info: Python version, platform, GPU status, CUDA version
bfs version   # Version number only
```

## GPU Options

Most commands that support GPU acceleration share a common set of GPU options for multi-GPU scheduling:

| Option | Default | Description |
|--------|---------|-------------|
| `--gpu` | True | Enable GPU acceleration |
| `--gpu-device` | 0 | Primary GPU device index |
| `--gpu-devices` | "" | Comma-separated GPU device IDs (e.g. `0,1,2`) for multi-GPU |
| `--gpu-slots-per-device` | 1 | Concurrent tasks per GPU |
| `--gpu-auto-tune` | True | Auto-tune GPU scheduling based on available memory |

These options are available on: `preprocess`, `segment`, `track`.
The `features`, `classify`, and `pipeline` commands accept `--gpu` as a boolean flag.

## File Formats

### Processing Parameters CSV

This file contains all pipeline settings and is automatically created/managed by the GUI. Each GUI page has its own "Save Parameters" button -- click it on each page to export that page's settings to the shared CSV file.

**Format**: `Parameter,Value,Stage,Description`

> **Note**: The CSV `Stage` column uses descriptive names (e.g., `"preprocessing"`, `"classification"`) while `--stages` uses short codes (e.g., `preprocess`, `classify`). Mapping: `preprocessing` -> `preprocess`, `segmentation` -> `segment`, `tracking` -> `track`, `classification` -> `classify`, `postprocessing` -> `postprocess`.

**Key Parameters by Stage**:

| Stage | Key Parameters |
|-------|---------------|
| **Preprocessing** | `enable_black_ref`, `enable_z_correction`, `enable_time_correction`, `enable_denoise`, `denoise_mode`, `max_gain` |
| **Segmentation** | `nuclei_seg_model`, `seg_method`, `flow_threshold`, `cellprob_threshold`, `diameter`, `seg_channel`, `seg_gpu` |
| **Features** | `gpu_metrics`, `measure_channels`, `norm`, `cp_enable_intensity`, `cp_enable_texture`, `features_output_file` |
| **Classification** | `cls_model_type`, `cls_model_file`, `cls_annotations_file`, `cls_min_confidence`, `cls_normalize` |
| **Tracking** | `tracking_method`, `search_radius`, `max_gap_length`, `enable_mitosis`, `enable_gap_closing`, `post_filter_min_track_len` |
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
     --stages preprocess,segment,features,classify,track,postprocess
   ```

## Workflow Examples

### Example 1: Full Pipeline

```bash
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages preprocess,segment,features,classify,track,postprocess --verbose
```

### Example 2: Segmentation + Features + Tracking

```bash
bfs batch configs/processing_parameters.csv data/my_dataset.csv \
  --stages segment,features,track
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
# Preprocess a file
bfs preprocess data/sample.nd2 --output-dir output/

# Segment a single file
bfs segment --input-path data/sample.nd2 --channel DAPI --model cyto3

# Extract features
bfs features --masks-dir project/segmented/DAPI --raw-dir project/raw --channels DAPI,GFP

# Classify cells
bfs classify --features-path project/FEATURES/features.parquet

# Track from masks
bfs track --masks-dir project/segmented/DAPI --search-radius 50

# Convert to OME-Zarr
bfs postprocess --project-dir project/ --zarr-format 2
```

### Example 6: Distributed Processing with Beaker

```bash
# Generate spec for 4-node run
bfs beaker spec params.csv dataset.csv \
  --cluster ai2/jupiter-cirrascale-2 \
  --gpu-count 8 --num-nodes 4 \
  --stages preprocess,segment,features,track

# Submit
bfs beaker submit beaker-spec.yaml --workspace ai2/bfs2

# Monitor
bfs beaker status 01HXYZ123
```

### Example 7: Manual Sharding (without Beaker)

```bash
# Split a dataset across 4 machines manually
bfs batch params.csv dataset.csv --shard-index 0 --num-shards 4  # machine 1
bfs batch params.csv dataset.csv --shard-index 1 --num-shards 4  # machine 2
bfs batch params.csv dataset.csv --shard-index 2 --num-shards 4  # machine 3
bfs batch params.csv dataset.csv --shard-index 3 --num-shards 4  # machine 4
```

## Exit Codes

- **0**: Pipeline completed successfully
- **1**: General error (invalid inputs, pipeline failure, etc.)
- **130**: Interrupted by user (Ctrl+C)

Graceful shutdown: first Ctrl+C finishes the current task then exits. Second Ctrl+C forces immediate exit.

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
