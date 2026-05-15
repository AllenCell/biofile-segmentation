# BFS2 Documentation

Welcome to the **BFS2 (Bioimage Feature Suite 2)** documentation.

## Quick Links

- **[Installation Guide](installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](quickstart.md)** - 5-minute walkthrough
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - Comprehensive reference for all 190+ parameters
- **[CLI Usage](cli.md)** - Headless batch processing
- **[GitHub Repository](https://github.com/AllenCell/biofile-segmentation)** - Source code

## What is BFS2?

BFS2 is a comprehensive pipeline for processing 3D+time microscopy data, performing:

- **Preprocessing**: Black reference subtraction, z-attenuation correction, photobleaching correction, denoising, label-free prediction
- **Segmentation**: Cellpose 4 instance segmentation (nuclei & cytoplasm), Nellie structure/organelle segmentation
- **Tracking**: Frame-to-frame cell tracking with mitosis detection and gap closing
- **Feature Extraction**: Morphology, intensity, and texture measurements with CellProfiler integration
- **Classification**: Random forest cell classification with annotation tools
- **Postprocessing**: OME-Zarr conversion, manifest generation, network copy
- **Remote Data Support**: Stream ND2/CZI files from S3/HTTPS without downloading
- **Plugin System**: Custom postprocessing analyses with GUI integration

## Pipeline Overview

```
Raw Data -> Load Data -> [Crop] -> [Black Ref] -> [Z-Atten] -> [Denoise]
         -> Segment -> Features -> [Classify] -> Track -> Visualization
```

## Key Features

- **Dual Interface**: Streamlit GUI for interactive use + CLI/Python API for automation
- **GPU Acceleration**: CUDA-optimized processing with dual-GPU support
- **Remote File Support**: Stream data from S3/HTTPS URLs using byte-range requests
- **Batch Processing**: Process multiple files with CLI or CSV-driven workflows
- **Comprehensive Testing**: 1,400+ tests across unit, integration, and GUI suites

## Getting Started

1. **[Installation](installation.md)**: Clone the repository and install dependencies
2. **[Quick Start](quickstart.md)**: Run your first analysis in 5 minutes
3. **Configure parameters**: See the [Parameter Guide](BFS2_Parameter_Guide.md)
4. **Run the pipeline**: Use GUI (`bfs2-ui`) or [CLI](cli.md) (`bfs pipeline`)
5. **Analyze results**: Extract features, visualize tracks

## Documentation

### User Guide

- **[Installation Guide](installation.md)** - Windows, Linux, macOS, WSL setup
- **[Quick Start](quickstart.md)** - 5-minute walkthrough
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - All 190+ parameters explained
- **[CLI Usage](cli.md)** - Headless batch processing
- **[Troubleshooting](troubleshooting.md)** - Common issues and solutions

### Developer Guide

- **[Testing Guide](testing/index.md)** - Running and writing tests
- **[Environment Setup](environment-setup.md)** - Dual environment configuration
- **[Contributing](contributing.md)** - Guidelines for contributors

### Parameter Reference

The comprehensive parameter guide covers:

- **190+ parameters** organized by processing stage
- **Default values** and recommended ranges
- **Tuning guidance** for different sample types
- **30+ practical examples** for common use cases

**Quick Parameter Reference:**

- [Load Data & Input](BFS2_Parameter_Guide.md#2-load-data-input-parameters) (14 params)
- [3D Bounding Box Cropping](BFS2_Parameter_Guide.md#3-test-cropping-parameters) (11 params) - with bandwidth optimization
- [Black Reference](BFS2_Parameter_Guide.md#4-black-reference-subtraction) (11 params)
- [Z-Attenuation](BFS2_Parameter_Guide.md#5-z-attenuation-photobleaching-correction) (20+ params)
- [Denoising](BFS2_Parameter_Guide.md#6-cellpose-3-denoising) (16 params)
- [Segmentation](BFS2_Parameter_Guide.md#7-segmentation-parameters) (60+ params)
- [Tracking](BFS2_Parameter_Guide.md#8-tracking-parameters) (30+ params)
- [Features](BFS2_Parameter_Guide.md#9-feature-extraction-parameters) (40+ params)
- [Classification](BFS2_Parameter_Guide.md#10-classification-parameters) (15 params)
- [Postprocessing](BFS2_Parameter_Guide.md#11-postprocessing-parameters) (20+ params)
- [Visualization](BFS2_Parameter_Guide.md#12-visualization-parameters) (10 params)

## Support

- **Issues**: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

## Version

**Current Version**: 2.0.0
**Last Updated**: 2026-04-01
