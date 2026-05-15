# About BFS2

## Overview

BFS2 (Bioimage Feature Suite 2) is a comprehensive pipeline for processing 3D+time microscopy data, specializing in nuclei and cell segmentation, tracking, and feature extraction.

## Features

### Preprocessing
- **Black Reference Subtraction**: Remove camera fixed pattern noise
- **Z-Attenuation Correction**: Correct depth-dependent signal loss
- **Photobleaching Correction**: Correct time-dependent signal decay
- **Cellpose 3 Denoising**: Deep learning-based noise suppression (separate environment)
- **3D Bounding Box Cropping**: GPU-accelerated ROI detection for fast testing
- **Label-Free Prediction**: Brightfield-to-fluorescence virtual staining using CytoDL DynUNet models

### Segmentation
- **Cellpose 4**: State-of-the-art instance segmentation with CP-SAM generalist model
- **Nellie Structure Segmentation**: Multi-scale Frangi filtering for organelle/branch-level labels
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

### Feature Extraction
- **50+ Measurements**: Morphology, intensity, texture per nucleus
- **CellProfiler Integration**: Intensity, size/shape, texture, granularity, radial distribution, Zernike
- **3D Zernike Moments**: Full Canterakis (1999) implementation with multi-plane projections
- **Colocalization**: Pearson, Manders, Costes, RWC metrics
- **GPU Acceleration**: CuPy-based computation with custom CUDA kernels

### Classification
- **Multiple Classifiers**: Random forest, gradient boost, SVM, ridge, and logistic regression
- **Annotation Tools**: GUI-based Napari annotation widget for interactive cell labeling
- **Template System**: Predefined classification templates (e.g., mitotic stages)

### Postprocessing
- **OME-Zarr Conversion**: Auto-discovery and conversion of all output folders
- **Manifest Generation**: YAML/CSV cataloguing of pipeline outputs
- **Network Copy**: Parallel copy to shared storage
- **Plugin System**: Custom postprocessing analyses with GUI and CLI integration

## Supported Formats

- **ND2** (Nikon NIS-Elements)
- **CZI** (Zeiss)
- **OME-TIFF** (Open Microscopy Environment)
- **Multi-page TIFF**
- **S3/HTTPS URLs** (cloud storage, streamed via byte-range requests)

## System Requirements

### Minimum
- **OS**: Windows 10+, Ubuntu 20.04+
- **Python**: 3.12 - 3.14
- **RAM**: 32GB minimum
- **Storage**: 10GB+ for software and models

### Recommended
- **RAM**: 64-128GB (for large 3D datasets)
- **GPU**: NVIDIA 6GB+ VRAM (RTX 3070+, compute capability >= 6.0)
- **CUDA**: 13.x drivers
- **Storage**: 50GB+ (with data and outputs)

## Version History

### v2.2.0 (Current)
- Docker containerization and AI2 Beaker cluster support for distributed processing
- Full 3D Zernike moments (Canterakis 1999) with multi-plane projections
- Atomic checkpoint system for preemption-safe batch resume
- Pipeline stage reorder: segment → features → classify → track (classification before tracking for phenotype splitting)
- Phenotype-based track splitting support
- 3D Zernike mode selector in GUI

### v2.1.x
- GPU-accelerated relabel_masks and optimized Zernike computation
- CellProfiler surface area/sphericity unit suffixes (`_um2`, `_unitless`, `_voxel`)
- Distance-based scene clustering for ND2 metadata
- Phantom ND2 scene filtering
- Black reference median image disk caching
- Auto-updated versioned installer download links

### v2.0.0
- Complete refactored architecture with typed request/result pattern
- Dual environment support (CP3 for denoising + CP4 for segmentation)
- Label-free prediction (brightfield-to-fluorescence) with TensorRT acceleration
- Nellie structure segmentation (organelle/branch-level labels)
- GUI-to-headless parity — all GUI settings saved to CSV and read by CLI
- Headless batch processing with per-file timepoint clamping
- OME-Zarr postprocessing with auto-discovery of all output folders
- Plugin system for custom postprocessing analyses
- Dual-GPU support with per-stage device selection
- 1,400+ tests with CI on Linux and Windows

## License

BFS2 is licensed under the BSD 3-Clause License. See [LICENSE](https://github.com/AllenCell/biofile-segmentation/blob/main/LICENSE) for details.

## Citation

If you use BFS2 in your research, please cite:

```bibtex
@software{bfs2_2025,
  author = {Thirstrup, Derek},
  title = {BFS2: Bioimage Feature Suite 2},
  year = {2025},
  url = {https://github.com/AllenCell/biofile-segmentation}
}
```

## Contributors

BFS2 Development Team

## Contact

See [GitHub repository](https://github.com/AllenCell/biofile-segmentation) for support and contributions.
