# About BFS2

## Overview

BFS2 (Bioimage Feature Suite 2) is a comprehensive pipeline for processing 3D+time microscopy data.

## Features

### Preprocessing
- **Black Reference Subtraction**: Remove camera fixed pattern noise
- **Z-Attenuation Correction**: Correct depth-dependent signal loss
- **Photobleaching Correction**: Correct time-dependent signal decay
- **Cellpose 3 Denoising**: Deep learning-based noise suppression

### Segmentation
- **Cellpose 4**: State-of-the-art instance segmentation with CP-SAM generalist model
- **3D Methods**: 2D-stitched and true 3D flow-based segmentation
- **ROI Detection**: Automatic tissue region detection
- **Merged Detection**: Re-segment touching/dividing cells

### Tracking
- **Distance-based**: Hungarian algorithm for optimal assignment
- **Gap Closing**: Handle temporary disappearances
- **Division Detection**: Track cell divisions and lineages

### Feature Extraction
- **Morphology**: Volume, surface area, sphericity, orientation
- **Intensity**: Mean, median, std per channel
- **Texture**: Haralick features (optional)

## Supported Formats

- **ND2** (Nikon NIS-Elements)
- **CZI** (Zeiss)
- **OME-TIFF** (Open Microscopy Environment)
- **Multi-page TIFF**
- **S3 URLs** (cloud storage)

## System Requirements

### Minimum
- CPU: 4 cores, 16 GB RAM
- GPU: Optional (10×+ speedup)
- Storage: 2× input size

### Recommended
- CPU: 8+ cores, 64 GB RAM
- GPU: NVIDIA 8+ GB VRAM (RTX 3070+)
- Storage: 5× input size (with QC outputs)

## Version History

### v2.0.0 (2025-11-01)
- **NEW**: 3D bounding box cropping for faster development
- **NEW**: Comprehensive parameter documentation
- Refactored codebase into modular structure
- Streamlit UI for interactive processing
- Batch CSV processing support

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
