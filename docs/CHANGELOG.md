# Changelog

All notable changes to the BFS2 project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking Changes

#### Predictions CSV Column Rename: `track_id` → `object_id`

**Affected files:** `bfs2/classification/batch_classifier.py`

The `BatchClassifier.predict()` method now outputs predictions with a generic `object_id` column instead of `track_id`. This change improves consistency when working with both tracked and non-tracked data.

**Before (v2.0.0):**
```csv
scene_id,track_id,timepoint,predicted_class,confidence
pos_001,1,0,mitotic,0.95
pos_001,2,0,interphase,0.87
```

**After (v2.1.0):**
```csv
scene_id,object_id,timepoint,predicted_class,confidence
pos_001,1,0,mitotic,0.95
pos_001,2,0,interphase,0.87
```

**Migration:**

If your downstream scripts or tools expect `track_id`, update them to use `object_id`:

```python
# Before
track_ids = predictions_df["track_id"]

# After
object_ids = predictions_df["object_id"]

# Or for backward compatibility:
id_col = "object_id" if "object_id" in df.columns else "track_id"
ids = df[id_col]
```

**Note:** The original ID column source is preserved in DataFrame attrs:
```python
# Check what the original ID column was
original_col = predictions_df.attrs.get("id_column_source", "object_id")
# Returns: "track_id", "object_id", or "label_id" depending on input data
```

### Added

#### Pipeline & GPU
- TensorRT optimization, multi-GPU scheduling, and performance tracking (#52)
- Refactored GPU detection with improved exception handling and dual-GPU support (#105)
- GPU memory cleanup helpers: `cleanup_gpu_resources()` and `get_memory_usage()` in `bfs2.features.cp_measure_gpu.backend`

#### Tracking
- Mitosis linkage with volume gates, merge detection thresholds, and debug mask output
- `volume_um3` field on Nucleus dataclass with `min_volume_um3` pre-tracking filter
- Centroid columns (`centroid_x`, `centroid_y`, `centroid_z`) in tracking CSV output
- GPU solver fallback when OR-Tools CUDA solver is unavailable

#### Visualization
- Lineage tree widget for napari with track filter improvements and arboretum integration
- Unique napari layer names for multi-scene workflows

#### Preprocessing
- Label-free prediction pipeline (brightfield-to-fluorescence) using CytoDL DynUNet models (#85)
- Per-scene black reference QC outputs with parallel_scenes slider
- Early exit checks for `skip_if_exists` and increased `max_gain` limit

#### OME-Zarr Postprocessing
- Configurable GPU batch size widget with full parameter passthrough
- Streaming read-compress-write pipeline to prevent OOM on large volumes
- Parallel writer threads to saturate NVMe write bandwidth
- Per-FOV manifests and recursive OME-Zarr conversion (#77)
- Zarr v3 chunk key paths and ZstdCodec compatibility

#### CLI
- Complete headless mode with postprocessing and classification support (#76)

#### Installer
- Standalone PyInstaller-based installer builder for Windows and Linux (#80)
- Group policy fallback for uv-managed Python installations (#106)
- Dependency sync script (`scripts/sync_deps.py`) for auto-generating environment files from `pyproject.toml`

#### Classification & Features
- Comprehensive validation in `load_predictions()` for phenotype splitter (empty DataFrame checks, data type validation, NaN warnings)

### Fixed

#### Tracking
- GPU solver fallback with `max_z_step` in physical µm units and plausibility gate fix
- Volume printed in µm³ units in console logs
- Debug mask generation and orchestrator logging improvements
- Nuclei assignment to primary cell in `nuclei_by_cell_expand` mode

#### Segmentation
- Dual-GPU parallel processing with thread safety and restructured logging
- Filters disabled by default; fixed composite TIF corruption

#### OME-Zarr
- GPU memory freed before compression to prevent OOM
- Switched ProcessPoolExecutor to ThreadPoolExecutor for GPU device passthrough
- All GPU device IDs correctly passed to multi-worker position converter
- NVComp batch encode failure now logs actual error message

#### UI
- Multiselect widgets no longer revert user selections on param sync
- CZI scene index resolution and scene naming corrected
- Replaced `st.multiselect` with `st.selectbox` for channel selectors (#100)
- Black reference path persistence and CSV state management

#### Postprocessing
- NGFF version reverted to 0.4 (v0.5 requires Zarr v3 which broke downstream)
- Widget state fully persisted to CSV; NVMe chunk reshape fix
- Duplicate `preproc_base_dir` logic block removed in `batch_features.py`
- Silent measurement failures in `cp_measure_wrapper.py` now log warnings

#### Installer & CI
- Install root detection for pip-installed packages in venv (#99)
- Codecov integration and coverage badge (#95)
- Environment file sync with `pyproject.toml` in CI

### Changed
- Reorganized install files into `install/environments/` and `install/requirements/` (#102)
- Simplified I/O worker threading model for Z-stack extraction (#101)
- Removed ~5,500 lines of dead code across 10+ modules

### Performance
- Parallel writer threads for OME-Zarr to saturate NVMe write bandwidth
- Skip metadata load when outputs already exist
- Streaming pipeline prevents OOM on large volumes

### Documentation
- Fixed broken API examples, added missing parameter sections (#103)
- Simplified README install section, promoted standalone installer (#92)
- Fixed broken documentation links throughout (#83, #96)

### Testing
- Expanded test suite from 700 to 1,400+ tests
- Added coverage for hash helpers, compartment labels, IOU matching, run_logger, timer, cellpose_wrapper, measurement_pipeline

## [2.0.0] - 2025-12-02

### Added
- Complete refactored codebase with modular architecture
- Comprehensive testing infrastructure with 151 tests achieving 92% coverage
- Streamlit GUI for interactive parameter configuration
- Dual environment setup (Cellpose 3 for denoising, Cellpose 4 for segmentation)
- Hybrid GUI testing support (Streamlit AppTest + Selenium)
- MkDocs documentation with comprehensive testing guides
- CI/CD pipeline with GitHub Actions
- Support for ND2, CZI, and OME-TIFF file formats via bioio
- GPU acceleration support with CuPy
- Parallel processing capabilities with pytest-xdist
- Code quality tools (Ruff, Black, mypy)
- Coverage reporting with Codecov integration
- **CLI interface for headless batch processing** (BFS_cli.py)
- **OME-Zarr support from S3 and HTTPS URLs**
- **Image preview feature** in GUI for single path and CSV modes
- **Checkbox selection** for CSV loaded images
- **Lazy loading** with dask for efficient 4D volume handling
- **Merged nuclei detection and re-segmentation**
- **GPU-accelerated tracking** with CuPy
- **Debug output options** for saving preprocessed crops and segmentation masks (`seg_save_preprocess_crops`, `seg_save_preprocess_seg_crops`)
- **Pre-loaded model support** for batch processing efficiency (avoids reloading Cellpose models per file)
- **ROI minimum component size filtering** (`seg_roi_min_component_size` parameter)

### Changed
- Raw extraction now uses **zstd compression** (level 3) for faster I/O with similar compression ratio
- Raw extraction switched from ThreadPoolExecutor to **ProcessPoolExecutor** for better thread-safety with ND2 readers
- Default raw extraction workers increased from 8 to 16
- Preprocessing now applied **before ROI crop** to avoid edge artifacts at crop boundaries
- Project root in GUI now properly syncs with session state and CSV parameters
- Migrated from Cellpose 2 to Cellpose 4 for segmentation
- Refactored preprocessing pipeline into modular components
- Improved parameter management with CSV-based configuration
- Enhanced error handling and validation throughout pipeline
- Updated dependencies to latest stable versions

### Fixed
- Memory leaks in black reference subtraction
- Channel metadata reading from various file formats
- Parameter type conversion in Streamlit interface
- Crop coordinate calculation edge cases
- ROI-relative crop coordinate conversion for mid-slice mode
- Invalid `detect_roi_gpu()` parameters in crop.py
- Auto-calculation of crop coordinates in CSV preview mode
- Channel name extraction with NotImplementedError handling
- Performance regression with lazy dask array loading for preview

## [2.0.0-alpha] - 2025-01-XX

### Initial Alpha Release

This is the first alpha release of BFS2, a complete refactor of the BFS (Biophysical Fluorescence Segmentation) pipeline.

#### Core Features
- **Preprocessing Pipeline:**
  - Crop: XY-only and all-dimensions cropping modes
  - Denoise: Cellpose 3 integration with Dynamic/Constant rescaling
  - Black Reference Subtraction: Automatic BR file detection and median projection
  - Z-Attenuation Correction: Wrapper for external z-attenuation script

- **Segmentation:**
  - Cellpose 4 integration for 2D/3D segmentation
  - Multiple segmentation modes (2d_stitched, 2d_to_3d, 3d)
  - GPU acceleration support
  - Batch processing capabilities

- **Tracking:**
  - Cell tracking with OR-Tools
  - Temporal consistency enforcement
  - Track visualization and export

- **Feature Extraction:**
  - Morphological features (volume, surface area, sphericity)
  - Intensity features (mean, median, integrated intensity)
  - Spatial features (centroid, bounding box)
  - Per-channel feature extraction

- **Visualization:**
  - Napari integration for 3D visualization
  - Streamlit GUI for parameter configuration
  - Interactive plotting with Plotly
  - QC diagnostic outputs

#### Testing Infrastructure
- 151 comprehensive tests across 4 categories:
  - 83 unit tests (fast, isolated)
  - 43 integration tests (multi-component)
  - 20 GUI tests (Streamlit + Selenium)
  - 5 GPU tests (require CUDA)
- 92% overall code coverage
- Automated CI/CD with GitHub Actions
- Test fixtures for synthetic and real data

#### Documentation
- Complete parameter guide (BFS2_Parameter_Guide.md)
- Comprehensive testing documentation (11 pages)
- Installation and setup guides
- API reference documentation
- Example notebooks and workflows

#### Known Limitations
- Cellpose 3 denoising requires separate environment
- GPU features require CUDA 13.x
- Large 3D volumes (>2048^3) may require memory optimization
- Some file formats require specific bioio plugins

#### System Requirements
- Python 3.12
- 16GB RAM minimum (32GB recommended for large datasets)
- GPU with 6GB+ VRAM recommended for GPU acceleration
- Windows 10/11, macOS 10.14+, or Linux (Ubuntu 20.04+)

## [1.0.0] - Legacy

Previous BFS version (pre-refactor). See original repository for history:
https://github.com/AllenCell/EMT_image_analysis/tree/instance_segmentation_workflow_gui/H2B_and_EOMES_instance_segmentation

### Previous Features
- Cellpose 2 integration
- Basic preprocessing pipeline
- Manual parameter configuration
- Limited testing infrastructure

---

## Version History Summary

- **2.0.0** (Current) - Complete refactor with modern architecture
- **1.0.0** (Legacy) - Original BFS implementation

## Migration Guide

### From BFS v1 to v2

**Breaking Changes:**
1. Parameter file format changed from Python dict to CSV
2. Cellpose version updated (2.x → 4.x for segmentation)
3. Directory structure reorganized
4. API signatures updated

**Migration Steps:**
1. Convert parameter files using provided migration script
2. Update Cellpose models to v4
3. Review and update custom scripts using new API
4. Test on small dataset before full migration

See `docs/migration.md` (coming soon) for detailed migration guide.

## Contributing

See [CONTRIBUTING.md](contributing.md) for guidelines on contributing to BFS2.

## Support

- Report bugs: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Ask questions: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- Documentation: [GitHub Pages](https://allencell.github.io/biofile-segmentation/)
