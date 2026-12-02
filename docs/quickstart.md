# Quick Start Guide

This guide shows the recommended BFS2 workflow: configure interactively in the GUI, save `processing_parameters.csv`, then run the same configuration headlessly with `bfs batch` or `bfs pipeline --params-csv`.

## Prerequisites

- BFS2 installed ([installation.md](installation.md))
- Sample microscopy data: ND2, CZI, OME-TIFF, or TIFF
- NVIDIA GPU recommended for production 3D datasets

---

## 5-Minute Quickstart

### 1. Launch the GUI

- **Windows installer:** open **BFS2** from the Start Menu or the Desktop shortcut the
  installer creates.
- **Installed launcher:** run `bfs2-ui`.
- **Manual checkout:** run `streamlit run BFS.py`.

`bfs2-ui` (and the shortcuts, which start it) opens BFS2 in its own app window, using
Microsoft Edge or else Chrome/Chromium, and falls back to your default browser when
neither is installed. It serves on `http://localhost:8501`, or on a free port when 8501
is taken. Set `BFS2_UI_WINDOW=tab` to get an ordinary browser tab instead. The Windows
shortcuts also start a minimized console window; closing it stops the app.
`streamlit run BFS.py` opens a browser tab at `http://localhost:8501`.

### 2. Configure and save parameters

Start by choosing a **Project Root** in the sidebar (*Change project*): every page reads
and writes `{project}/configs/processing_parameters.csv` there. **Home** then shows the
current project and links to **Load Data**, **Learn & Examples** and **Visualize**.

Prefer to describe your data in plain language? The **Ask Claude** panel on Home sets up
the pages for you and tests the settings on a small subset; see
[Ask Claude to set up your analysis](claude-assistant.md).

The sidebar lists the pages in order:

1. **Load Data** — choose the raw file (or a CSV of paths), scene(s), timepoint range, channels, voxel sizes and optional crop; **Save & Mark Complete** when done.
2. **Preprocess** — black reference subtraction, z-attenuation / photobleaching correction, denoising, and label-free prediction as needed.
3. **Segment** — Cellpose/Nellie options, ROI detection, nuclei/cell targets, merged-object handling, and mask output options.
4. **Features / Classify / Track** — feature channels and measurement sets, classifier training and prediction, and tracking constraints and corrective passes.
5. **Plugins / Postprocess** — workflow-specific plugins, OME-Zarr conversion, manifests and network copy.
6. **Visualize** — napari viewer, Quick Preview, exports, publication figures and the [Data Viewer](data-viewer.md).
7. **Pipeline** — choose the input and the steps to run (or a preset), then **Save & Run Pipeline**; the *Progress* tab shows stage status.

Each stage page can also run its stage directly. Runs execute as background jobs: they
survive a page reload or a closed tab, and the sidebar's *Background jobs* list names
each one with an **Open <page>** button to the page that shows it. Every stage runs with the parameters saved in the project
CSV.

**Save Parameters** — the sidebar's *Parameters* section has **Save** (and **Load**,
**Export**, and *Import Parameters CSV*); the Pipeline page has **Save Parameters**. Both
write the configuration to:

```text
{project}/configs/processing_parameters.csv
```

This CSV is the easiest way to archive and replay a GUI-tuned workflow.

### 3. Create or save a file-list CSV

For production batch runs, create a file list such as:

```csv
path,scene,tp_start,tp_end,br_path
/data/experiment_001.nd2,0,1,120,/data/experiment_001_BR.nd2
/data/experiment_002.nd2,0,1,120,/data/experiment_002_BR.nd2
```

Accepted path columns include `path`, `scene_path`, `file_path`, or `input_path`. Optional columns such as `scene`, `tp_start`, `tp_end`, `channels`, `br_path`, and crop bounds override the global CSV settings for that row.

### 4. Run the saved configuration headlessly

```bash
bfs batch \
  /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,classify,track,plugins,postprocess \
  --gpu
```

For a single input file using the same saved GUI settings:

```bash
bfs pipeline \
  --params-csv /path/to/project/configs/processing_parameters.csv \
  --input-path /path/to/experiment_001.nd2 \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track \
  --gpu
```

### 5. View results

```bash
ls /path/to/project
# preprocessed/        image outputs from preprocessing
# segmented/           masks and segmentation QC outputs
# features/            feature tables
# classification/      predictions and model outputs
# tracked/             tracking outputs
# ZarrOut/             OME-Zarr outputs, if postprocessing was enabled
# performance_reports/ processing logs and timing summaries
```

---

## CLI Modes: Use the Right One

| Goal | Recommended command |
|---|---|
| Full production batch | `bfs batch params.csv file_list.csv ...` |
| Single file using GUI settings | `bfs pipeline --params-csv params.csv --input-path input.nd2 ...` |
| One stage using GUI settings | `bfs segment --params-csv params.csv ...` etc. |
| CSV-free scripted run | `bfs pipeline --input-path input.nd2 --seg-model-nuc ...` |
| Quick manual debug | direct stage flags, for example `bfs segment --input-path ... --channel ...` |

CSV-backed mode is still the simplest reproducibility path because it archives the full GUI configuration in one file. Direct CLI mode is also first-class: it accepts canonical `processing_parameters.csv` keys as flags, and you can discover them with `bfs params` or export an argument-built run with `--save-params-csv`.

---

## Direct Standalone Examples

Use these for quick tests, scripted runs, or CI. For the full parameter surface, see [CLI Usage](cli.md) or run `bfs params`.

```bash
# Preprocess one file with explicit flags
bfs preprocess /data/sample.nd2 --output-dir /tmp/bfs-test --channels 0,1

# Segment a prepared folder with explicit flags or a fine-tuned Cellpose model
bfs segment \
  --input-path /tmp/bfs-test/preprocessed/Raw_Crop/sample_S0 \
  --channel H2B \
  --model /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --gpu

# Track from an existing mask folder
bfs track --masks-dir /tmp/bfs-test/segmented/Raw_Crop_3d_flows

# Convert outputs to OME-Zarr directly
bfs postprocess --project-dir /tmp/bfs-test --zarr-format 2
```

---

## Python API Example

The Python API remains useful for programmatic integration and tests. For full GUI parity, prefer CLI CSV-backed mode unless your code constructs complete request objects.

```python
from pathlib import Path

from bfs2.api import run_segmentation
from bfs2.types.requests import SegmentationRequest

request = SegmentationRequest(
    input_path=Path("/project/preprocessed/Raw_Crop/sample_S0"),
    channel="H2B",
    output_dir=Path("/project/segmented/Raw_Crop_3d_flows"),
    model_type="cpsam",
    use_gpu=True,
)

result = run_segmentation(request)
if not result.success:
    raise RuntimeError(result.error_message)
print(f"Segmented {result.num_objects} objects")
```

---

## Remote File Support

BFS2 supports S3/HTTPS paths where the configured readers support remote byte-range reads.

```bash
bfs pipeline \
  --params-csv /project/configs/processing_parameters.csv \
  --input-path s3://bucket/data/experiment.nd2 \
  --output-dir /project \
  --stages preprocess,segment \
  --gpu
```

When crop bounds are available, remote ND2 reads can skip Z-slices outside the crop to reduce network I/O.

---

## GPU Check

```python
import torch
from cellpose import core

print(f"PyTorch GPU: {torch.cuda.is_available()}")
print(f"Cellpose GPU: {core.use_gpu()}")
```

---

## Tips

- Tune on a small timepoint range or cropped ROI first.
- Save parameters before running headless when you want GUI replayability.
- Use absolute `--output-dir` paths for production runs.
- Use `bfs batch` or `--params-csv` whenever you need the same settings as the GUI.
- Use `bfs params --stage <stage>` to discover callable direct-CLI flags.
- Keep preprocessing and segmentation QC outputs enabled during method development.

---

## Troubleshooting

### `bfs` not found

```bash
uv pip install -e .
bfs --help
```

### Settings do not match the GUI

Use `--params-csv` or `bfs batch` to replay a saved GUI configuration. For direct CLI runs, use canonical parameter names and optionally export the final params with `--save-params-csv`.

### File list not picked up

Pass it positionally to `bfs batch`:

```bash
bfs batch /project/configs/processing_parameters.csv /project/paths_csv/file_list.csv --output-dir /project
```

or ensure the saved config contains `input_mode=CSV File of Paths` and `file_list_csv=/path/to/file_list.csv`.

### Out of memory

Reduce crop size, timepoint range, workers, batch size, or concurrent GPU slots in the GUI and re-save `processing_parameters.csv`.

---

## Next Steps

1. Read [Step-by-Step Workflows](workflows/index.md) for concrete end-to-end walkthroughs (GUI-to-batch, single-file, resume, direct CLI, Python API / service).
2. Read [CLI Usage](cli.md) for all batch, CSV-backed, and direct argument-driven commands.
3. Read [Parameter Guide](BFS2_Parameter_Guide.md) for parameter tuning.
4. Read [Plugin System](PLUGINS.md) for custom postprocessing.
5. Try a [training and example guide](workflows/training/index.md): the GUI's **Learn & Examples** page lists them, and `bfs examples prepare <folder> --recipe <guide>` writes a small synthetic example project for each.
6. Read [Ask Claude to set up your analysis](claude-assistant.md) to let the GUI assistant inspect your data and set up the pages.
