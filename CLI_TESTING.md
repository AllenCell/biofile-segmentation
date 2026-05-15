# BFS 2.0 CLI Testing Guide

## Overview

This guide provides instructions for testing the newly implemented CLI functionality for headless pipeline execution.

## Prerequisites

1. **Processing Parameters CSV**: Create or use existing `processing_parameters.csv` with all pipeline settings
2. **Paths CSV**: Create a CSV file with dataset paths containing columns:
   - `path`: Full path to input file
   - `selected`: Boolean (True/False) to indicate if file should be processed
   - `scenes`: Scene selection (optional, e.g., "0" or "0,1,2" or "all")
   - `tp_start`: Start timepoint (optional)
   - `tp_end`: End timepoint (optional)
   - `channels`: Channels to process (optional)
   - `status`: Processing status (optional, for tracking)

## Test Scenarios

### Test 1: Basic CLI Invocation

Test that the CLI can be invoked and validates inputs correctly.

```bash
# Should show help
python BFS_cli.py --help

# Should fail with missing arguments
python BFS_cli.py

# Should fail with non-existent files
python BFS_cli.py fake_params.csv fake_paths.csv
```

**Expected Result**: Help message displays correctly, appropriate error messages for invalid inputs.

---

### Test 2: Parameter Loading

Test that parameters are loaded correctly from CSV.

```bash
# Create minimal test parameters
python BFS_cli.py configs/processing_parameters.csv data/test_paths.csv --log-file test1.log
```

**Expected Result**: 
- Log file shows parameters loaded successfully
- Pipeline stage flags are read from parameters
- All enabled stages are listed

---

### Test 3: Single File Mode (via CLI alternative)

Test running a single file through the pipeline (requires creating a CSV with one file).

**Setup**:
1. Create `test_single_file.csv` with one entry:
```csv
path,selected,scenes,tp_start,tp_end,channels,status
/path/to/your/test.nd2,True,0,1,10,0,pending
```

2. Ensure `processing_parameters.csv` has:
```csv
Parameter,Value,Stage,Description
pipeline_run_preprocess,True,pipeline,Run preprocessing chain
pipeline_run_segment,True,pipeline,Run segmentation
pipeline_run_track,False,pipeline,Run tracking
pipeline_run_features,False,pipeline,Run feature extraction
pipeline_run_visualize,False,pipeline,Run visualization
... (other parameters)
```

**Run**:
```bash
python BFS_cli.py configs/processing_parameters.csv test_single_file.csv --log-file single_file_test.log
```

**Expected Result**:
- Preprocessing runs (if enabled)
- Segmentation runs (if enabled)
- Output directories created in project root
- Log file contains detailed progress
- Exit code 0 on success

---

### Test 4: Batch Mode (Multiple Files)

Test running multiple files through the pipeline.

**Setup**:
Create `test_batch.csv` with multiple entries:
```csv
path,selected,scenes,tp_start,tp_end,channels,status
/path/to/file1.nd2,True,0,1,10,0,pending
/path/to/file2.nd2,True,0,1,10,0,pending
/path/to/file3.nd2,False,0,1,10,0,pending
```

**Run**:
```bash
python BFS_cli.py configs/processing_parameters.csv test_batch.csv --log-file batch_test.log
```

**Expected Result**:
- Only files with `selected=True` are processed
- Progress updates show "Processing X/Y"
- Batch processing log is created
- All selected files are processed
- Exit code 0 if all succeed

---

### Test 5: Stage Selection

Test that pipeline stages can be controlled via parameters.

**Setup**:
Modify `processing_parameters.csv` to enable only specific stages:
```csv
Parameter,Value,Stage,Description
pipeline_run_preprocess,False,pipeline,Run preprocessing chain
pipeline_run_segment,True,pipeline,Run segmentation
pipeline_run_track,True,pipeline,Run tracking
pipeline_run_features,False,pipeline,Run feature extraction
```

**Run**:
```bash
python BFS_cli.py configs/processing_parameters.csv test_paths.csv --log-file stage_test.log
```

**Expected Result**:
- Only Segment and Track stages run
- Preprocessing is skipped
- Log shows which stages are enabled/disabled

---

### Test 6: Error Handling

Test that errors are caught and reported properly.

**Setup**:
Create invalid configuration (e.g., missing required model path):
```csv
Parameter,Value,Stage,Description
seg_model_nuc,,segment,Cellpose nuclei model path (EMPTY!)
pipeline_run_segment,True,pipeline,Run segmentation
```

**Run**:
```bash
python BFS_cli.py configs/bad_params.csv test_paths.csv --log-file error_test.log
```

**Expected Result**:
- Error is caught and logged
- Clear error message displayed
- Exit code non-zero (failure)
- Partial outputs may exist

---

### Test 7: GUI Compatibility

Test that GUI still works after refactoring.

**Run**:
```bash
streamlit run BFS.py
```

**Expected Result**:
- GUI loads successfully
- All tabs are functional
- Pipeline tab shows checkboxes reading from parameters
- Checkbox changes are saved to parameters CSV
- Running pipeline uses shared `run_pipeline_headless()` function
- Progress and status updates display correctly

---

### Test 8: CLI via BFS.py Entry Point

Test the alternative CLI invocation method.

**Run**:
```bash
python BFS.py configs/processing_parameters.csv test_paths.csv --log-file alt_test.log
```

**Expected Result**:
- Same behavior as `python BFS_cli.py ...`
- CLI is correctly detected and delegated
- All functionality works identically

---

## Validation Checklist

- [ ] CLI help message displays correctly
- [ ] Input validation catches missing/invalid files
- [ ] Parameters load from CSV successfully
- [ ] Pipeline stages read from parameters
- [ ] Single file processing works
- [ ] Batch processing works (multiple files)
- [ ] Only selected files are processed
- [ ] Stage selection via parameters works
- [ ] Progress updates display in console
- [ ] Log file is created and contains details
- [ ] Errors are caught and reported
- [ ] Exit codes are correct (0=success, non-zero=failure)
- [ ] GUI still works after refactoring
- [ ] GUI checkboxes sync with parameters
- [ ] Both CLI entry points work (BFS_cli.py and BFS.py)

## Example Files

### Minimal processing_parameters.csv

```csv
Parameter,Value,Stage,Description
raw,,io,Path to raw image file or directory
input_mode,Single Path,io,Input mode: 'Single Path' or 'CSV File of Paths'
project_root,C:/path/to/project,io,Root folder for outputs
pipeline_run_preprocess,True,pipeline,Run preprocessing chain
pipeline_run_segment,True,pipeline,Run segmentation
pipeline_run_track,True,pipeline,Run tracking
pipeline_run_features,True,pipeline,Run feature extraction
pipeline_run_visualize,False,pipeline,Run visualization
blackref_enabled,False,preprocessing,Enable black reference correction
zatt_enabled,False,preprocessing,Enable z-attenuation correction
denoise_enabled,True,denoise,Run CP3 denoising
seg_model_nuc,C:/models/nuclei_model,segment,Cellpose nuclei model path
```

### Example paths.csv

```csv
path,selected,scenes,tp_start,tp_end,channels,status
C:/data/experiment1/sample1.nd2,True,0,1,20,0,pending
C:/data/experiment1/sample2.nd2,True,0,1,20,0,pending
C:/data/experiment1/control.nd2,False,0,1,20,0,skip
```

## Troubleshooting

### Issue: "BFS_cli.py not found"
**Solution**: Ensure `BFS_cli.py` is in the same directory as `BFS.py`

### Issue: "Parameters CSV missing required columns"
**Solution**: Regenerate parameters using the GUI ("Create/Load Default Parameters" button)

### Issue: "No files selected for processing"
**Solution**: Check that `selected` column in paths CSV has `True` values

### Issue: "Pipeline stages not found in parameters"
**Solution**: The new pipeline stage parameters may not exist in old CSV files. Delete and regenerate the parameters CSV, or manually add the 5 pipeline stage parameters:
- `pipeline_run_preprocess`
- `pipeline_run_segment`
- `pipeline_run_track`
- `pipeline_run_features`
- `pipeline_run_visualize`

## Success Criteria

The implementation is successful if:

1. [x]CLI accepts two arguments (params CSV and paths CSV)
2. [x]All GUI options are read from processing parameters CSV
3. [x]Pipeline stage checkboxes are recorded in parameters CSV
4. [x]Batch preprocessing (BR → Atten → Denoise) works for multiple files
5. [x]Both CLI entry points work (BFS_cli.py and BFS.py)
6. [x]GUI remains fully functional after refactoring
7. [x]Progress and errors are properly logged
8. [x]Exit codes indicate success/failure correctly

