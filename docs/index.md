# BFS2 Documentation

Welcome to the **BFS2 (Bioimage Feature Suite 2)** documentation.

BFS2 is a GPU-accelerated bioimage analysis pipeline for 3D+time microscopy data. It supports interactive Streamlit configuration, CSV-backed headless batch execution, and direct Python/CLI workflows for preprocessing, segmentation, feature extraction, classification, tracking, and OME-Zarr postprocessing.

## Quick Links

- **[Installation Guide](installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](quickstart.md)** - GUI-to-headless workflow
- **[Ask Claude (GUI assistant)](claude-assistant.md)** - Describe your data in plain language and let Claude set up, test and run the pipeline in the GUI
- **[Step-by-Step Workflows](workflows/index.md)** - End-to-end walkthroughs of the five primary workflows
- **[CLI Usage](cli.md)** - Batch mode, CSV-backed standalone parity mode, and direct CLI commands
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - Parameter reference and tuning notes
- **[Troubleshooting](troubleshooting.md)** - Common issues and fixes
- **[GitHub Repository](https://github.com/AllenCell/biofile-segmentation)** - Source code

## What BFS2 Does

- **Preprocessing**: raw extraction, black-reference correction, z-attenuation / photobleaching correction, denoising (self-calibrated recast by default; constant or dynamic recasts and cross-project normalisation when several projects must share one intensity scale), label-free prediction, and cropping
- **Segmentation**: Cellpose 4 nuclei/cell segmentation with translation-equivariant tiling (`seg_tile_grid=anchored`, the default), optional structure segmentation (Nellie, MegaSeg or SubCellSeg) with Nellie organelle tracking, ROI detection, merged-object handling, and mask harmonization (including `expand_cells` boundary mode)
- **Feature extraction**: morphology, intensity, texture, CellProfiler/cp_measure features, GPU-accelerated measurements, and optional image embeddings (DINOv2, CellDINO-3D)
- **Classification**: model-driven cell-state prediction from extracted features
- **Tracking**: frame-to-frame object linking, gap closing, mitosis handling with a learned division veto, physical-unit distance constraints, phenotype-aware splitting, and corrective passes (bead filter with drift fiducials, fragment rejoin, merge-split)
- **Profiling**: well-level profiles and perturbation-retrieval scores for [Cell Painting plates](workflows/cell-painting-plates.md) (`bfs profile`)
- **Postprocessing**: OME-Zarr conversion, manifest generation, network copy, and plugin execution
- **Review**: napari viewer, Quick Preview, export and publication figures, and the interactive [Data Viewer](data-viewer.md) for per-track features
- **Guided setup**: the [Claude assistant](claude-assistant.md) inspects your data, sets each page's parameters with an Undo for every change, tests on a small subset and runs the pipeline; recipes keep settings that worked for reuse

## The GUI

The Streamlit GUI groups its pages in the sidebar:

| Group | Pages |
|---|---|
| Get started | **Home** (current project, Claude assistant, shortcuts to Load Data, examples and Visualize), **Learn & Examples** (workflow guides and their example packs) |
| Analyze | **Load Data**, **Preprocess**, **Segment**, **Features**, **Classify**, **Track**, **Plugins**, **Postprocess** |
| Review & automate | **Visualize**, **Pipeline** (input selection, steps, presets, run and progress), **Settings** |

Long stage runs execute as background jobs: they keep running if you reload the page or close the tab, and the sidebar lists them under *Background jobs* with a button to the page that shows them. A Pipeline run interrupted by a reload resumes its remaining stages from the Pipeline page. Every stage runs with the parameters saved in the project's `configs/processing_parameters.csv` (a stage page saves its widgets first).

## Pipeline Overview

```text
Raw Data
  -> [Preprocess]
  -> [Segment]
  -> [Features]
  -> [Classify]
  -> [Track]
  -> [Plugins]
  -> [Postprocess]
```

## Recommended Workflow

The supported reproducible workflow is:

1. Launch the GUI: the **BFS2** Start Menu or Desktop shortcut (Windows installer), `bfs2-ui`, or `streamlit run BFS.py` from a checkout.
2. Configure and test parameters interactively on a small subset.
3. Save the project configuration to `{project}/configs/processing_parameters.csv`.
4. Create or save a file-list CSV for full-dataset processing.
5. Run headlessly with `bfs batch`.

```bash
bfs batch \
  /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,classify,track,plugins,postprocess \
  --gpu
```

For a single file using the same GUI-saved parameters:

```bash
bfs pipeline \
  --params-csv /path/to/project/configs/processing_parameters.csv \
  --input-path /path/to/input.nd2 \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track \
  --gpu
```

## CLI Mode Distinction

BFS2 now distinguishes two command-line modes:

| Mode | Use case | Parameter source |
|---|---|---|
| `bfs batch params.csv file_list.csv` | production multi-file headless runs | GUI-saved CSV |
| `bfs <stage> --params-csv params.csv ...` | single-file or single-stage GUI-parity runs | GUI-saved CSV |
| `bfs <stage> --explicit-flags ...` | quick debugging / ad hoc processing | command-line flags only |

When GUI parity matters, use `bfs batch` or pass `--params-csv`. Direct standalone flags are intentionally a smaller convenience interface and should not be treated as a complete substitute for `processing_parameters.csv`.

## Documentation Map

### User Guide

- **[Installation Guide](installation.md)** - Windows, Linux, macOS, WSL setup (Python 3.13+)
- **[Quick Start](quickstart.md)** - GUI setup and headless execution
- **[Ask Claude (GUI assistant)](claude-assistant.md)** - Setup, controls, tools, recipes and presets
- **[Step-by-Step Workflows](workflows/index.md)** - Five end-to-end workflows plus [training and example guides](workflows/training/index.md)
- **[Data Viewer](data-viewer.md)** - Interactive per-track analysis linked to napari
- **[Cell Painting Plates](workflows/cell-painting-plates.md)** - Plate schema, plate loaders, embeddings and profiling
- **[CLI Usage](cli.md)** - Complete command-line reference and parity notes
- **[Parameter Guide](BFS2_Parameter_Guide.md)** - Auto-generated reference for all <!-- stat:params -->900+<!-- /stat --> parameters
- **[Nellie Structure Tuning](nellie_structure_tuning.md)** - Structure/organelle segmentation tuning
- **[Plugin System](PLUGINS.md)** - Custom postprocessing plugins
- **[Troubleshooting](troubleshooting.md)** - Common issues and solutions

### Developer Guide

- **[Testing Guide](testing/index.md)** - Running and writing tests (<!-- stat:test_functions -->17,000+<!-- /stat --> test functions)
- **[Environment Setup](environment-setup.md)** - Dual environment configuration
- **[Contributing](contributing.md)** - Contributor workflow
- **[AllenCell Mirror](allencell-mirror.md)** - Bidirectional sync with `AllenCell/biofile-segmentation`

## Support

- **Issues**: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

## Version

The package version is defined in `pyproject.toml` and should be treated as the source of truth for releases.
