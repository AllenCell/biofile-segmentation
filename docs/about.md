# About BFS2

## Overview

BFS2 (Bioimage Feature Suite 2) is a comprehensive pipeline for processing 3D+time microscopy data, specializing in nuclei and cell segmentation, tracking, and feature extraction.

## Features

### Preprocessing
- **Black Reference Subtraction**: Remove camera fixed pattern noise
- **Z-Attenuation Correction**: Correct depth-dependent signal loss
- **Photobleaching Correction**: Correct time-dependent signal decay
- **Cellpose 3 Denoising**: Deep learning-based noise suppression (separate environment), with TensorRT on by default, an optional GPU tiler, and cross-project normalisation so plates from different days share one intensity scale
- **3D Bounding Box Cropping**: GPU-accelerated ROI detection for fast testing
- **Label-Free Prediction**: Brightfield-to-fluorescence virtual staining using CytoDL DynUNet models

### Segmentation
- **Cellpose 4**: State-of-the-art instance segmentation with CP-SAM generalist model
- **Structure Segmentation**: Nellie (multi-scale Frangi filtering for organelle/branch-level labels, with optional organelle tracking), MegaSeg or SubCellSeg (semantic masks), per input and channel, with per-object structure features
- **Translation-equivariant tiling**: `seg_tile_grid=anchored` (default) gives the same masks for the same content wherever the ROI crop places it
- **Out-of-core 3-D segmentation**: bounded host memory for volumes larger than RAM (`seg_memfix`)
- **3D Methods**: 2D-stitched and true 3D flow-based segmentation
- **ROI Detection**: Automatic tissue region detection with multi-ROI support
- **Merged Detection**: Re-segment touching/dividing cells
- **Dual-GPU Support**: Per-stage device selection

### Tracking
- **Overlap-based Tracking**: IoU + distance Hungarian assignment
- **Global Optimization**: Sliding window CP-SAT solver
- **Gap Closing**: Handle temporary disappearances across frames
- **Mitosis Detection**: Track cell divisions and lineages
- **Physical Units**: Distance metrics in micrometers
- **Post-filtering**: Outlier detection, track length filtering
- **Out-of-core tracking**: frames larger than memory are read in z-slabs (`track_ooc`); intensity images, when supplied, must be 8- or 16-bit, and every axis must be under 2^24 voxels, or the out-of-core run fails

### Feature Extraction
- **50+ Measurements**: Morphology, intensity, texture per nucleus
- **CellProfiler Integration**: Intensity, size/shape, texture, granularity, radial distribution, Zernike
- **3D Zernike Moments**: Full Canterakis (1999) implementation with multi-plane projections
- **Colocalization**: Pearson, Manders, Costes, RWC metrics
- **GPU Acceleration**: CuPy-based computation with custom CUDA kernels
- **Image Embeddings**: optional DINOv2 (per field of view or object) and CellDINO-3D (per 3-D object) feature columns
- **Cell Painting Plates**: plate, well and perturbation columns on every object, and a profiling stage (`bfs profile`)

### Classification
- **Multiple Classifiers**: Random forest, gradient boost, SVM, ridge, and logistic regression
- **Classifier Benchmark**: feature sets (GPU, CellProfiler, embeddings) compared on identical scene-grouped folds (`bfs classifier-benchmark`)
- **Annotation Tools**: GUI-based Napari annotation widget for interactive cell labeling
- **Template System**: Predefined classification templates (e.g., mitotic stages)

### Postprocessing
- **OME-Zarr Conversion**: Auto-discovery and conversion of all output folders, streamed in z-slabs, chunked for fast reading (~16 MB chunks by default)
- **Manifest Generation**: YAML/CSV cataloguing of pipeline outputs
- **Network Copy**: Parallel copy to shared storage
- **Plugin System**: Custom postprocessing analyses with GUI and CLI integration

## Supported Formats

- **ND2** (Nikon NIS-Elements)
- **CZI** (Zeiss)
- **OME-TIFF** (Open Microscopy Environment)
- **Multi-page TIFF** and folders of TIFFs
- **Zeiss LSM**, **OME-Zarr/Zarr**, **DeltaVision** (`.dv`/`.r3d`)
- **S3/HTTPS URLs** (cloud storage, streamed via byte-range requests)
- More formats through optional bioio plugins; `bfs formats` lists what an install can read

## System Requirements

### Minimum
- **OS**: Windows 10+, Ubuntu 20.04+
- **Python**: 3.13 - 3.14
- **RAM**: 32GB minimum
- **Storage**: 10GB+ for software and models

### Recommended
- **RAM**: 64-128GB (for large 3D datasets)
- **GPU**: NVIDIA 6GB+ VRAM (RTX 3070+, compute capability >= 6.0)
- **CUDA**: 13.x drivers
- **Storage**: 50GB+ (with data and outputs)

## Version History

For the per-release changelog see [`docs/CHANGELOG.md`](CHANGELOG.md).

### v2.44.x highlights
- PyTorch 2.15.0 (CUDA 13.4, `cu134`, the only GPU build; R580+ drivers), TensorRT 11.4, napari 0.10; torch-tensorrt is not installed until a release supports torch 2.15
- SubCellSeg as a third structure segmentation engine (v2.44)
- Reproducibility guides for the BFS paper's figures and tables (`reproducibility/`, v2.44)
- Label-free input resampled to the model's z spacing, and temporal context (`lf_temporal_context`) (v2.43)
- Custom Cellpose weights from a URL; Data Viewer view modes, curve fits and batch-effect QC; recipes with full file lists and named examples (v2.42)
- Cell Painting plates, 2-D images through every stage, DINOv2 and CellDINO-3D embeddings, a profiling stage and a classifier benchmark (v2.40-v2.41)
- TensorRT segmentation engines that match PyTorch, with `seg_tensorrt_exact` for the dino models (v2.39)
- Tracking profiles (`lattice`, `mouse_organoid`), mitotic resplit and a curated lineage override (v2.37-v2.38)
- Claude assistant in the GUI that sets up, tests and runs the pipeline, with Undo for every change (v2.35-v2.40)
- <!-- stat:test_functions -->17,000+<!-- /stat --> test functions across <!-- stat:test_files -->800+<!-- /stat --> files, CI on Ubuntu and Windows (Python 3.13)
- Parameter guide auto-generated from `bfs2/config/_default_params.py` (<!-- stat:params -->900+<!-- /stat --> parameters)

### v2.36.x highlights
- PyTorch 2.14.1 (CUDA 13.2, or 13.0 fallback), TensorRT 11.1, torch-tensorrt 2.14, napari 0.9
- Translation-equivariant Cellpose segmentation, on by default (`seg_tile_grid=anchored`)
- Out-of-core Cellpose 3-D segmentation and tracking for volumes and frames larger than memory;
  streaming preprocessing, features, classification and OME-Zarr conversion for 100+ Gvox volumes
- Cross-project denoise normalisation; optional GPU tiler for Cellpose 3 denoise
- Structure masks per input and engine, per-object structure features, Nellie organelle tracking
- `expand_cells` boundary mode
- CZI from `s3://` without the GPL extra; 2-D CZI; single-plane ND2 without z spacing
- Branded Windows installer: Start Menu and Desktop shortcuts, own app window, uninstall from Settings > Apps
- btrack dropped; `seg_compile_model` removed
- About 12,200 test functions across 648 files; 808 parameters in the auto-generated guide

### v2.31.x highlights
- Blocking `mypy` gate in CI — 454 findings cleared, no per-module overrides
- Reproducible GPU performance benchmark harness — see [Performance Benchmark](performance-benchmark.md)
- Broadened microscope-format coverage via the bioio plugin ecosystem (`bfs formats`)
- Measured timelapse intervals from ND2/CZI acquisition times (`bfs profile-timing`)
- Parameter registry audit: every pipeline- and UI-read key registered, dead keys removed

### v2.13.x highlights
- Multi-minute stall fix in feature `Neighbors` at large "Expand by pixels" distances
- Bidirectional AllenCell mirror sync — see [AllenCell Mirror](allencell-mirror.md)
- Python minimum raised to 3.13; 3.14 supported, 3.14t experimental

### v2.2.x – v2.12.x highlights
- Docker containerization and AI2 Beaker cluster support for distributed processing
- Full 3D Zernike moments (Canterakis 1999) with multi-plane projections
- Atomic checkpoint system for preemption-safe batch resume
- Pipeline stage reorder: segment → features → classify → track (classification before tracking for phenotype splitting)
- Phenotype-based track splitting support
- GPU-accelerated relabel_masks and optimized Zernike computation
- DuckDB-backed analytics for cross-run feature queries and training-set export

### v2.0.0 baseline
- Refactored architecture with typed request/result pattern
- Dual environment support (CP3 for denoising + CP4 for segmentation)
- Label-free prediction (brightfield-to-fluorescence) with TensorRT acceleration
- Nellie structure segmentation (organelle/branch-level labels)
- GUI-to-headless parity — all GUI settings saved to CSV and read by CLI
- Headless batch processing with per-file timepoint clamping
- OME-Zarr postprocessing with auto-discovery of all output folders
- Plugin system for custom postprocessing analyses
- Dual-GPU support with per-stage device selection

## License

BFS2 is licensed under the BSD 3-Clause License. See [LICENSE](https://github.com/AllenCell/biofile-segmentation/blob/main/LICENSE) for details.

## Citation

If you use BFS2 in your research, please cite:

<!-- x-release-please-start-version -->
```bibtex
@software{bfs2,
  author = {Thirstrup, Derek},
  title = {BFS2: Bioimage Feature Suite 2},
  year = {2026},
  version = {2.45.1},
  url = {https://github.com/AllenCell/biofile-segmentation}
}
```
<!-- x-release-please-end -->

## Contributors

Derek Thirstrup (sole developer).

## Contact

See [GitHub repository](https://github.com/AllenCell/biofile-segmentation) for support and contributions.
