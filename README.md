# BFS2: Bioimage Feature Suite 2

[![Tests](https://github.com/YOUR-USERNAME/bfs2/workflows/Tests/badge.svg)](https://github.com/YOUR-USERNAME/bfs2/actions)
[![Coverage](https://codecov.io/gh/YOUR-USERNAME/bfs2/branch/main/graph/badge.svg)](https://codecov.io/gh/YOUR-USERNAME/bfs2)
[![Documentation](https://github.com/YOUR-USERNAME/bfs2/workflows/Deploy%20Documentation/badge.svg)](https://YOUR-USERNAME.github.io/bfs2/)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

**BFS2** is a comprehensive pipeline for 3D bioimage analysis, specializing in nuclei segmentation, tracking, and feature extraction from microscopy data.

---

## ✨ Key Features

- 🔬 **Advanced Segmentation**: Cellpose 4 integration for state-of-the-art 3D nuclei segmentation
- 🎯 **Intelligent Denoising**: Cellpose 3 denoising in isolated environment for optimal results
- 📊 **GPU-Accelerated Processing**: CUDA-optimized tracking and feature extraction
- 🖥️ **Dual Interface**: Streamlit GUI for interactive use + Python API for automation
- 📈 **Comprehensive Tracking**: Nucleus tracking with mitosis detection and gap closing
- 🧪 **Rich Feature Extraction**: 50+ morphological, intensity, and texture features
- 🌐 **Multi-Format Support**: ND2, CZI, OME-TIFF, and standard TIFF files
- ⚡ **Scalable**: Batch processing with parallel execution support
- 📝 **Well-Documented**: 150+ parameters with detailed guides and examples
- ✅ **Thoroughly Tested**: 151 tests with 92% coverage

---

## 🎯 Quick Start

### Installation (Recommended: Conda)

BFS2 requires **two separate conda environments** for optimal performance:

**1. Create Cellpose 3 environment (for denoising):**
```bash
conda env create -f environment-cp3.yml
```

**2. Create BFS2 main environment:**
```bash
# For CPU-only
conda env create -f environment-bfs2.yml

# For GPU support (recommended)
conda env create -f environment-bfs2-gpu.yml
```

**3. Launch the GUI:**
```bash
conda activate bfs2
streamlit run BFS.py
```

📖 **See [Installation Guide](docs/installation.md) for detailed setup instructions**

### Quick Python API Example

```python
from bfs2.preprocessing import denoise_cp3
from bfs2.segmentation import segment_nuclei_3d
from bfs2.tracking import NucleusTracker

# Denoise raw data (uses CP3 environment)
denoise_cp3(
    raw_path="data/experiment.nd2",
    output_dir="output/denoised",
    params={"denoise_channels": "0,1"}
)

# Segment nuclei (uses CP4)
segment_nuclei_3d(
    input_dir="output/denoised",
    output_dir="output/segmentation",
    model_path="models/nuclei_model.pth"
)

# Track nuclei over time
tracker = NucleusTracker()
tracks = tracker.track(
    masks_dir="output/segmentation",
    method="hybrid"
)
```

---

## 📋 System Requirements

### Minimum Requirements
- **OS**: Windows 10+, Ubuntu 20.04+, or macOS 11+
- **Python**: 3.9, 3.10, or 3.11
- **RAM**: 16GB (32GB recommended for large datasets)
- **Storage**: 10GB+ for software and models

### GPU Requirements (Recommended)
- **GPU**: NVIDIA GPU with 6GB+ VRAM
- **CUDA**: 11.8 or 12.x
- **Drivers**: Latest NVIDIA drivers

### Conda/Miniforge
- **Anaconda** or **Miniforge** (recommended for arm64 macOS)

---

## 🚀 Features Overview

### Preprocessing Pipeline

**Denoising** (Cellpose 3)
- Dynamic or constant intensity rescaling
- Multi-channel support
- Parallel processing across timepoints

**Black Reference Subtraction**
- Auto-detection of dark frame files
- Camera-specific noise removal
- Multi-channel support

**Z-Attenuation Correction**
- Depth-dependent signal recovery
- Photobleaching correction
- GPU-accelerated computation

**Test Cropping**
- Fast iteration during development
- XY-only or full 3D cropping
- ROI-based region selection

### Segmentation

**Cellpose 4 Integration**
- 2D stitched and 3D flow methods
- Custom model support
- ROI detection with temporal smoothing
- Merged nuclei detection and re-segmentation
- Multi-colony (multi-ROI) support

**Advanced Features**
- Percentile-based normalization
- 3D anisotropy handling
- Object filtering by size and Z-span
- Async I/O for performance

### Tracking

**Multi-Method Tracking**
- Overlap-based tracking
- Hungarian algorithm matching
- Hybrid approach (recommended)

**Advanced Capabilities**
- Mitosis detection
- Gap closing (missing detections)
- Track length filtering
- Cost function customization

**Visualization**
- Track lineage graphs
- Temporal color coding
- Export to CSV, JSON, and Pickle

### Feature Extraction

**50+ Measurements per Nucleus**
- Morphology: volume, surface area, sphericity, elongation
- Intensity: mean, median, std, percentiles (per channel)
- Texture: Haralick features, contrast, correlation
- Position: centroid (X, Y, Z)
- Track properties: track ID, parent/children

**GPU Acceleration**
- CuPy-optimized measurements
- 10-50x speedup on large datasets

---

## 📚 Documentation

- **[Full Documentation](https://YOUR-USERNAME.github.io/bfs2/)** - Complete guides and API reference
- **[Parameter Guide](docs/BFS2_Parameter_Guide.md)** - All 150+ parameters explained
- **[Installation Guide](docs/installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](docs/quickstart.md)** - 5-minute walkthrough
- **[Testing Guide](TESTING.md)** - For contributors and developers
- **[Environment Setup](ENVIRONMENT_SETUP.md)** - Dual environment configuration

---

## 🔧 Usage

### Streamlit GUI

```bash
conda activate bfs2
streamlit run BFS.py
```

**Features:**
- Interactive parameter configuration
- Real-time processing feedback
- Napari visualization integration
- Parameter presets and CSV import/export

### Python API

```python
from bfs2.workflows import full_pipeline

# Run complete pipeline
results = full_pipeline(
    raw_path="data/experiment.nd2",
    output_root="output/",
    params_csv="parameters.csv"
)
```

### Command-Line Interface (Coming Soon)

```bash
bfs2 segment --input data/ --output results/ --model nuclei_model.pth
bfs2 track --masks results/masks/ --method hybrid
bfs2 features --tracks results/tracks.json --output features.csv
```

---

## 🧪 Example Workflows

### Basic Segmentation

```python
from bfs2.segmentation import segment_nuclei_3d

segment_nuclei_3d(
    input_dir="denoised_images/",
    output_dir="segmentation/",
    model_path="models/nuclei_model.pth",
    params={
        "seg_method": "2d_stitched",
        "seg_workers": 6,
        "seg_roi_enable": True
    }
)
```

### Batch Processing from CSV

```python
import pandas as pd
from bfs2.preprocessing import denoise_batch_from_csv

# Load dataset paths
dataset_paths = pd.read_csv("datasets.csv")

# Batch denoise
denoise_batch_from_csv(
    dataset_paths=dataset_paths,
    output_base_dir="batch_output/denoised",
    params={"denoise_channels": "0"}
)
```

### Complete Pipeline with Tracking

```python
from bfs2.workflows import run_full_analysis

# End-to-end analysis
results = run_full_analysis(
    raw_path="experiment.nd2",
    output_root="analysis/",
    denoise_enabled=True,
    segment_enabled=True,
    track_enabled=True,
    features_enabled=True,
    params_csv="my_params.csv"
)

print(f"Analyzed {results['num_tracks']} nuclei across {results['num_timepoints']} timepoints")
```

---

## 🏗️ Project Structure

```
bfs2_refactor/
├── bfs2/                      # Main package
│   ├── config/               # Configuration management
│   ├── features/             # Feature extraction
│   ├── io/                   # File I/O utilities
│   ├── preprocessing/        # Denoise, black ref, z-atten
│   ├── segmentation/         # Cellpose 4 wrappers
│   ├── tracking/             # Nucleus tracking
│   ├── utils/                # Helper functions
│   ├── visualization/        # Napari integration
│   └── workflows/            # End-to-end pipelines
├── tests/                     # Test suite (151 tests)
├── docs/                      # MkDocs documentation
├── scripts/                   # Utility scripts
├── .github/workflows/         # CI/CD pipelines
├── BFS.py                    # GUI entry point
├── environment-cp3.yml       # Cellpose 3 environment
├── environment-bfs2.yml      # BFS2 main environment
├── environment-bfs2-gpu.yml  # BFS2 with GPU support
└── pyproject.toml            # Package configuration
```

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Quick Contribution Workflow:**
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes with tests
4. Run tests: `pytest tests/ --cov=bfs2`
5. Submit a pull request

**Development Setup:**
```bash
# Clone repository
git clone https://github.com/YOUR-USERNAME/bfs2.git
cd bfs2

# Create development environment
conda env create -f environment-bfs2-gpu.yml
conda activate bfs2

# Install in editable mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v
```

---

## 📊 Testing

BFS2 has comprehensive test coverage:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bfs2 --cov-report=html

# Run specific test types
pytest -m unit          # Fast unit tests
pytest -m integration   # Integration tests
pytest -m gui           # GUI tests
```

**Test Statistics:**
- **Total Tests**: 151
- **Coverage**: 92%
- **Test Types**: Unit, Integration, GUI (AppTest + Selenium)
- **CI/CD**: Multi-OS (Ubuntu, Windows, macOS), Multi-Python (3.9-3.11)

See [TESTING.md](TESTING.md) for detailed testing documentation.

---

## 📄 Citation

If you use BFS2 in your research, please cite:

```bibtex
@software{bfs2_2025,
  author = {BFS2 Development Team},
  title = {BFS2: Bioimage Feature Suite 2},
  year = {2025},
  url = {https://github.com/YOUR-USERNAME/bfs2}
}
```

**Cellpose Citations:**

This software uses Cellpose 3 and 4. Please cite:

- Cellpose 3 (denoising): Pachitariu & Stringer (2022) Nature Methods
- Cellpose 4 (segmentation): Latest Cellpose version

---

## 📜 License

BFS2 is licensed under the **BSD 3-Clause License**. See [LICENSE](LICENSE) for details.

**Dependencies:**
- Cellpose: BSD 3-Clause License
- NumPy, SciPy, pandas: BSD licenses
- Streamlit: Apache 2.0 License

---

## 🆘 Support

- **Issues**: [GitHub Issues](https://github.com/YOUR-USERNAME/bfs2/issues)
- **Discussions**: [GitHub Discussions](https://github.com/YOUR-USERNAME/bfs2/discussions)
- **Documentation**: [Full Docs](https://YOUR-USERNAME.github.io/bfs2/)
- **Contact**: [Your contact information]

---

## 🙏 Acknowledgments

- **Cellpose Team**: For the excellent segmentation and denoising models
- **Napari Team**: For the powerful visualization framework
- **Streamlit**: For the intuitive GUI framework
- **Allen Institute for Cell Science**: Original BFS v1 development
- **Contributors**: All contributors to this project

---

## 🗺️ Roadmap

### Current Version (v2.0.0)
- ✅ Complete refactored architecture
- ✅ Dual environment support (CP3 + CP4)
- ✅ Comprehensive testing (92% coverage)
- ✅ Full documentation

### Planned Features (v2.1.0)
- 🔄 CLI interface
- 🔄 PyPI publishing
- 🔄 Docker containers
- 🔄 OME-Zarr native support
- 🔄 Cloud processing integration

### Future Enhancements (v2.2.0+)
- 📋 Multi-object segmentation (nuclei + cytoplasm)
- 📋 Advanced visualization (3D rendering)
- 📋 Machine learning model training UI
- 📋 Integration with OMERO

---

## 📸 Screenshots

### Streamlit GUI
![Streamlit Interface](docs/images/streamlit_gui.png)
*Interactive parameter configuration and pipeline execution*

### Napari Visualization
![Napari Viewer](docs/images/napari_viewer.png)
*3D segmentation and tracking visualization*

### Results Dashboard
![Results Dashboard](docs/images/results_dashboard.png)
*Feature extraction and analysis results*

---

**Ready to get started?** → [Installation Guide](docs/installation.md)

**Questions?** → [GitHub Discussions](https://github.com/YOUR-USERNAME/bfs2/discussions)

**Found a bug?** → [Report an Issue](https://github.com/YOUR-USERNAME/bfs2/issues/new/choose)
