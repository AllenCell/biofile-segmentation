# BFS2 CLI - Headless Pipeline Execution

## Overview

BFS2 supports headless command-line execution for automated pipeline processing. This allows you to run the entire pipeline (preprocessing, segmentation, tracking, feature extraction) without the Streamlit GUI.

## Quick Start

### Python Fire CLI (recommended)

```bash
# Run segmentation
bfs segment --input-path data/image.nd2 --channel DAPI

# Run tracking
bfs track --masks-dir project/masks/DAPI

# Run full pipeline
bfs pipeline --input-path data/image.nd2 --stages segment,track,features

# Get help
bfs --help
bfs segment --help
```

### Legacy CSV-based CLI

```bash
# Using BFS_cli.py with CSV configuration files
python BFS_cli.py processing_parameters.csv data/dataset_paths.csv

# With custom log file
python BFS_cli.py processing_parameters.csv data/dataset_paths.csv --log-file my_pipeline.log
```

## Arguments

### Required

1. **params_csv**: Path to processing parameters CSV file
   - Contains all pipeline settings (stage flags, model paths, worker counts, etc.)
   - Can be created/exported from the GUI

2. **paths_csv**: Path to dataset paths CSV file
   - Lists all files to process with metadata (scenes, timepoints, channels)
   - Only files with `selected=True` are processed

### Optional

- `--log-file <path>`: Custom log file path (default: auto-generated timestamp-based name)
- `--verbose`: Enable verbose console output (default: True)
- `--quiet`: Suppress console output, log to file only

## File Formats

### Processing Parameters CSV

This file contains all pipeline settings and is automatically created/managed by the GUI.

**Key Parameters**:

- `pipeline_run_preprocess`: Enable/disable preprocessing chain
- `pipeline_run_segment`: Enable/disable segmentation
- `pipeline_run_track`: Enable/disable tracking
- `pipeline_run_features`: Enable/disable feature extraction
- `pipeline_run_visualize`: Enable/disable visualization (launches Napari)
- `blackref_enabled`: Enable black reference subtraction
- `zatt_enabled`: Enable z-attenuation correction
- `denoise_enabled`: Enable Cellpose 3 denoising
- `seg_model_nuc`: Path to nuclei segmentation model
- All other stage-specific parameters...

**Example**:

```csv
Parameter,Value,Stage,Description
pipeline_run_preprocess,True,pipeline,Run preprocessing chain
pipeline_run_segment,True,pipeline,Run segmentation
pipeline_run_track,True,pipeline,Run tracking
blackref_enabled,True,preprocessing,Enable black reference correction
denoise_enabled,True,denoise,Run CP3 denoising
seg_model_nuc,C:/models/nuclei_model.pth,segment,Cellpose nuclei model path
project_root,C:/projects/my_experiment,io,Root folder for outputs
```

### Dataset Paths CSV

This file lists all files to process with optional per-file configurations.

**Required Columns**:

- `path`: Full path to input file (ND2, CZI, TIFF, OME-ZARR, or URL)
- `selected`: Boolean (True/False) indicating if file should be processed

**Optional Columns**:

- `scenes`: Scene selection (e.g., "0", "0,1,2", "all")
- `tp_start`: Start timepoint (1-based)
- `tp_end`: End timepoint
- `channels`: Channels to process (e.g., "0", "0,1")
- `status`: Processing status (for tracking progress)
- `crop_z_min`, `crop_z_max`, `crop_y_min`, `crop_y_max`, `crop_x_min`, `crop_x_max`: 3D crop coordinates (optional, detected via "Apply to All Files")

**Example**:

```csv
path,selected,scenes,tp_start,tp_end,channels,status
C:/data/exp1/sample1.nd2,True,0,1,50,0,pending
C:/data/exp1/sample2.nd2,True,0,1,50,0,pending
C:/data/exp1/control.nd2,False,0,1,50,0,skip
https://example.com/data.zarr,True,all,1,100,0,1,pending
```

## Features

### Batch Preprocessing

The CLI supports batch preprocessing (Black Reference -> Attenuation -> Denoise) for multiple files:

```bash
# Enable preprocessing in params CSV
pipeline_run_preprocess,True,pipeline,Run preprocessing chain
blackref_enabled,True,preprocessing,Enable black reference
zatt_enabled,True,preprocessing,Enable z-attenuation
denoise_enabled,True,denoise,Enable denoising

# Run batch processing
python BFS_cli.py params.csv paths_with_multiple_files.csv
```

### Stage Selection

Control which pipeline stages run via the parameters CSV:

```csv
pipeline_run_preprocess,False,pipeline,Skip preprocessing
pipeline_run_segment,True,pipeline,Run segmentation
pipeline_run_track,True,pipeline,Run tracking
pipeline_run_features,False,pipeline,Skip features
pipeline_run_visualize,False,pipeline,Skip visualization
```

### 3D Crop Support

When crop coordinates are stored in the dataset CSV (from "Apply to All Files" crop detection), the reader will:

1. **Skip Z slices outside the crop range** - reduces I/O bandwidth significantly
2. **Crop Y/X dimensions after decode** - reduces memory usage

This is particularly beneficial for remote files (S3/HTTP) where network bandwidth is the bottleneck.

### Progress Tracking

The CLI provides detailed progress updates:

```
[Stage 1/3] Preprocessing...
Processing 1/5: sample1.nd2
  - Black Reference: sample1.nd2
  - Z-Attenuation: sample1.nd2
  - Denoise: sample1.nd2
  Complete: C:/project/BROffsetCorrected_AttenuationCorrected_Denoised/sample1

[Stage 2/3] Segmenting...
Segmenting 1/5: sample1.nd2
...

Pipeline Complete!
Duration: 0:45:32
```

### Logging

All pipeline execution is logged to both console and file:

- **Console**: High-level progress and status updates
- **Log File**: Detailed debug information, timestamps, error tracebacks

```bash
# View log file
cat bfs_pipeline_20250101_120000.log

# Or with custom name
python BFS_cli.py params.csv paths.csv --log-file my_run.log
cat my_run.log
```

### Error Handling

Robust error handling with detailed messages:

- Input validation (missing files, invalid CSVs)
- Per-file error tracking (continues with other files on failure)
- Clear error messages with tracebacks in log file
- Proper exit codes (0 = success, non-zero = failure)

## Integration with GUI

The CLI and GUI share the same underlying pipeline function (`run_pipeline_headless()`), ensuring consistent behavior:

1. **Create/Edit Parameters in GUI**:
   - Use Streamlit interface to configure all settings
   - Export parameters CSV via "Export Parameters CSV" button

2. **Prepare Dataset in GUI**:
   - Load files in "Load Data" tab
   - Select files, configure scenes/timepoints
   - Use "Apply to All Files" to detect crop regions
   - Save dataset CSV

3. **Run Headlessly**:
   ```bash
   python BFS_cli.py configs/processing_parameters.csv configs/dataset_paths.csv
   ```

## Workflow Examples

### Example 1: Full Pipeline with Preprocessing

```bash
# 1. Prepare parameters (or use GUI to create)
# Ensure these are set in processing_parameters.csv:
#   - pipeline_run_preprocess = True
#   - blackref_enabled = True
#   - zatt_enabled = True
#   - denoise_enabled = True
#   - pipeline_run_segment = True
#   - pipeline_run_track = True
#   - pipeline_run_features = True

# 2. Run pipeline
python BFS_cli.py configs/processing_parameters.csv data/my_dataset.csv --log-file full_pipeline.log

# 3. Check outputs
ls project/BROffsetCorrected_AttenuationCorrected_Denoised/
ls project/segment/
ls project/segment_tracked/
ls project/FEATURES/
```

### Example 2: Segmentation and Tracking Only

```bash
# 1. Disable preprocessing in parameters
#   - pipeline_run_preprocess = False
#   - pipeline_run_segment = True
#   - pipeline_run_track = True
#   - pipeline_run_features = False

# 2. Run pipeline (assumes raw/denoised data already exists)
python BFS_cli.py configs/processing_parameters.csv data/my_dataset.csv

# 3. Check tracking outputs
ls project/segment_tracked/
```

### Example 3: Batch Preprocessing Only

```bash
# 1. Enable only preprocessing
#   - pipeline_run_preprocess = True
#   - pipeline_run_segment = False
#   - pipeline_run_track = False
#   - pipeline_run_features = False

# 2. Run preprocessing for all files
python BFS_cli.py configs/processing_parameters.csv data/large_batch.csv

# 3. Preprocessed data ready for downstream analysis
ls project/BROffsetCorrected_AttenuationCorrected_Denoised/
```

## Exit Codes

- **0**: Pipeline completed successfully
- **1**: General error (invalid inputs, pipeline failure, etc.)
- **130**: Interrupted by user (Ctrl+C)

## Troubleshooting

### CLI Not Working

```bash
# Check that both files exist
ls BFS.py BFS_cli.py

# Check Python version (requires 3.12+)
python --version

# Check dependencies
pip list | grep streamlit
pip list | grep pandas
```

### Parameters Not Loading

```bash
# Regenerate parameters using GUI
streamlit run BFS.py
# In GUI: Click "Create/Load Default Parameters"
# Export via "Export Parameters CSV"
```

### Files Not Processing

```bash
# Check selected column in paths CSV
cat data/my_dataset.csv | grep selected

# Ensure at least one file has selected=True
```

## Advanced Usage

### Using URLs (OME-ZARR and ND2)

The CLI supports processing data from URLs:

```csv
path,selected,scenes,tp_start,tp_end,channels,status
https://example.com/dataset.zarr,True,0,1,100,0,1,pending
s3://bucket/data.zarr,True,0,1,100,0,1,pending
https://s3.amazonaws.com/bucket/file.nd2,True,0,1,50,0,pending
```

For ND2 files over HTTP/S3, the `RemoteND2Reader` uses byte-range requests to stream data without downloading the entire file.

### Custom Output Directories

Set `project_root` in parameters CSV:

```csv
Parameter,Value,Stage,Description
project_root,/mnt/storage/experiment_results,io,Root folder for outputs
```

### Parallel Processing

Control worker counts via parameters:

```csv
Parameter,Value,Stage,Description
blackref_workers,8,preprocessing,Black reference workers
denoise_batch_workers,2,denoise,Files to denoise in parallel
seg_workers,6,segment,Segmentation workers
track_max_workers,4,track,Tracking workers
feat_workers,2,features,Feature extraction workers
```

## Support

For issues, questions, or feature requests:

- [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
