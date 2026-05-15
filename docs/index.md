# BFS2 Documentation

Welcome to the **BFS2 (Bioimage Feature Suite 2)** documentation.

## Quick Links

- **[Parameter Guide](BFS2_Parameter_Guide.md)** - Comprehensive reference for all ~150+ parameters
- **[GitHub Repository](https://github.com/your-username/bfs2_refactor)** - Source code

## What is BFS2?

BFS2 is a comprehensive pipeline for processing 3D+time microscopy data, performing:
- **Preprocessing**: Black reference subtraction, z-attenuation correction, denoising
- **Segmentation**: Cellpose 4 instance segmentation (nuclei & cytoplasm)
- **Tracking**: Frame-to-frame cell tracking with division detection
- **Feature Extraction**: Morphology, intensity, and texture measurements

## Pipeline Overview

```
Raw Data → Load Data → [Crop] → [Black Ref] → [Z-Atten] → [Denoise]
         → Segment → Track → Features → Visualization
```

## Getting Started

1. **Installation**: Clone the repository and install dependencies
2. **Load your data**: Use the Streamlit UI or Python API
3. **Configure parameters**: See the [Parameter Guide](BFS2_Parameter_Guide.md)
4. **Run the pipeline**: Process your microscopy data
5. **Analyze results**: Extract features, visualize tracks

## Documentation

### [BFS2 Parameter Guide](BFS2_Parameter_Guide.md)

The comprehensive parameter guide covers:
- **150+ parameters** organized by processing stage
- **Default values** and recommended ranges
- **Tuning guidance** for different sample types
- **30+ practical examples** for common use cases
- **Troubleshooting** common issues

**Quick Parameter Reference:**
- [Load Data & Input](BFS2_Parameter_Guide.md#2-load-data-input-parameters) (7 params)
- [Test Cropping](BFS2_Parameter_Guide.md#3-test-cropping-parameters) (9 params) - NEW in v2.0
- [Black Reference](BFS2_Parameter_Guide.md#4-black-reference-subtraction) (13 params)
- [Z-Attenuation](BFS2_Parameter_Guide.md#5-z-attenuation-photobleaching-correction) (20 params)
- [Denoising](BFS2_Parameter_Guide.md#6-cellpose-3-denoising) (16 params)
- [Segmentation](BFS2_Parameter_Guide.md#7-segmentation-parameters) (60+ params)
- [Tracking](BFS2_Parameter_Guide.md#8-tracking-parameters) (10 params)
- [Features](BFS2_Parameter_Guide.md#9-feature-extraction-parameters) (5 params)

## Support

- **Issues**: [GitHub Issues](https://github.com/your-username/bfs2_refactor/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/bfs2_refactor/discussions)

## Version

**Current Version**: 2.0.0
**Last Updated**: 2025-11-01
