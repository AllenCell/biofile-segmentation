# BFS2 Documentation

Welcome to the **BFS2 (Bioimage Feature Suite 2)** documentation.

## Quick Links

- **[Installation Guide](installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](quickstart.md)** - 5-minute walkthrough
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - Comprehensive reference for all 150+ parameters
- **[CLI Usage](cli.md)** - Headless batch processing
- **[GitHub Repository](https://github.com/AllenCell/biofile-segmentation)** - Source code

## What is BFS2?

BFS2 is a comprehensive pipeline for processing 3D+time microscopy data, performing:

- **Preprocessing**: Black reference subtraction, z-attenuation correction, denoising
- **Segmentation**: Cellpose 4 instance segmentation (nuclei & cytoplasm)
- **Tracking**: Frame-to-frame cell tracking with division detection
- **Feature Extraction**: Morphology, intensity, and texture measurements
- **Remote Data Support**: Stream ND2/CZI files from S3/HTTPS without downloading

## Pipeline Overview

```
Raw Data -> Load Data -> [Crop] -> [Black Ref] -> [Z-Atten] -> [Denoise]
         -> Segment -> Track -> Features -> Visualization
```

## Key Features

- **Dual Interface**: Streamlit GUI for interactive use + Python API for automation
- **GPU Acceleration**: CUDA-optimized processing for tracking and features
- **Remote File Support**: Stream data from S3/HTTPS URLs using byte-range requests
- **Batch Processing**: Process multiple files with CLI or CSV-driven workflows
- **Comprehensive Testing**: 150+ tests with 92% coverage

## Getting Started

1. **[Installation](installation.md)**: Clone the repository and install dependencies
2. **[Quick Start](quickstart.md)**: Run your first analysis in 5 minutes
3. **Configure parameters**: See the [Parameter Guide](BFS2_Parameter_Guide.md)
4. **Run the pipeline**: Use GUI (`bfs-ui`) or [CLI](cli.md) (`python BFS_cli.py`)
5. **Analyze results**: Extract features, visualize tracks

## Documentation

### User Guide

- **[Installation Guide](installation.md)** - Windows, Linux, macOS, WSL setup
- **[Quick Start](quickstart.md)** - 5-minute walkthrough
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - All 150+ parameters explained
- **[CLI Usage](cli.md)** - Headless batch processing
- **[Troubleshooting](troubleshooting.md)** - Common issues and solutions

### Developer Guide

- **[Testing Guide](testing/index.md)** - Running and writing tests
- **[Environment Setup](environment-setup.md)** - Dual environment configuration
- **[Contributing](contributing.md)** - Guidelines for contributors

### Parameter Reference

The comprehensive parameter guide covers:

- **150+ parameters** organized by processing stage
- **Default values** and recommended ranges
- **Tuning guidance** for different sample types
- **30+ practical examples** for common use cases

**Quick Parameter Reference:**

- [Load Data & Input](BFS2_Parameter_Guide.md#2-load-data-input-parameters) (7 params)
- [3D Bounding Box Cropping](BFS2_Parameter_Guide.md#3-test-cropping-parameters) (9 params) - with bandwidth optimization
- [Black Reference](BFS2_Parameter_Guide.md#4-black-reference-subtraction) (13 params)
- [Z-Attenuation](BFS2_Parameter_Guide.md#5-z-attenuation-photobleaching-correction) (20 params)
- [Denoising](BFS2_Parameter_Guide.md#6-cellpose-3-denoising) (16 params)
- [Segmentation](BFS2_Parameter_Guide.md#7-segmentation-parameters) (60+ params)
- [Tracking](BFS2_Parameter_Guide.md#8-tracking-parameters) (10 params)
- [Features](BFS2_Parameter_Guide.md#9-feature-extraction-parameters) (5 params)

## Support

- **Issues**: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

## Version

**Current Version**: 2.0.0
**Last Updated**: 2026-01-18
