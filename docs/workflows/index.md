# Step-by-Step Workflows

<!-- bfs:md-only-banner-start -->
> 🌐 **Two formats per workflow.** Each guide ships as both Markdown (this view, on GitHub) and a styled HTML page. View the [overview rendered](https://allencell.github.io/biofile-segmentation/latest/workflows/home.html) — every workflow link below has a sibling `*.html` next to its `*.md`. The live [docs site](https://allencell.github.io/biofile-segmentation/) deploys after each merge to `main`.
<!-- bfs:md-only-banner-end -->

Concrete, end-to-end walkthroughs of the five primary BFS2 workflows. Each guide has two parallel tracks — a click-by-click **GUI track** for bench scientists and a copy-paste **CLI track** for computational users. Pick the workflow that matches your goal, follow it once, and you have a reproducible recipe.

If you are looking for a single-page overview, start with [Quick Start](../quickstart.md). If you are looking for a complete reference of every flag and parameter, see [CLI Usage](../cli.md) and the [Parameter Guide](../BFS2_Parameter_Guide.md).

---

## Which workflow do I need?

| Goal | Workflow |
|---|---|
| Tune parameters interactively, then process a whole dataset on the headless box / cluster | [GUI to Headless Batch](gui-to-batch.md) |
| Re-run a single new file with the same configuration as a previous GUI session | [Single-File Pipeline](single-file-pipeline.md) |
| Re-run only one stage, debug an intermediate output, or resume after a failure | [Individual Stages and Resume](individual-stages-resume.md) |
| Script a run from CI or a notebook with no interactive step | [Direct CLI (no CSV)](direct-cli.md) |
| Embed BFS2 in another Python program or call it over HTTP | [Python API and FastAPI Service](python-api-and-service.md) |
| Follow a worked scientific example (segment and track, label-free, classification, spheroids, ...) | [Training and example guides](training/index.md) |
| Let Claude inspect your data and set up the GUI pages for you | [Ask Claude to set up your analysis](../claude-assistant.md) |

Each workflow produces the same output layout under your project directory:

```text
{project}/
  configs/processing_parameters.csv   # configuration archive
  preprocessed/                        # cropped / denoised / corrected images
  segmented/                           # masks and segmentation QC
  features/                            # feature tables (parquet / csv)
  classification/                      # classifier predictions
  tracked/                             # tracks and lineage
  ZarrOut/                             # OME-Zarr (if postprocessing enabled)
  manifests/                           # provenance: paths, hashes, parameters
  performance_reports/                 # timing and resource logs
```

---

## Glossary

`processing_parameters.csv`
:   The single source of truth for a BFS2 run. Saved by the GUI, consumed by every CLI mode, and archived inside `manifests/` for provenance. Format: `Parameter, Value, Stage, Description`. Edit in Excel or any text editor.

`file_list.csv`
:   A multi-row CSV that lists the input files for a batch run. Required columns include `path`; optional columns (`scene`, `tp_start`, `tp_end`, `channels`, `br_path`, crop bounds) override the global settings on a per-file basis. Used by `bfs batch`.

manifest
:   YAML/JSON record written under `manifests/` after each stage. Captures inputs, outputs, parameter hashes, git commit, and timing. Used to verify provenance and to detect what stage failed when you need to resume.

project root
:   The single output directory for one analysis. All stages read from and write into subdirectories of the project root. Pass it as `--output-dir` (CLI) or set it in the GUI sidebar.

stage
:   One of `preprocess`, `segment`, `features`, `classify`, `track`, `plugins`, `postprocess`. You can run all of them via `bfs pipeline` / `bfs batch`, or any subset via `--stages preprocess,segment` etc.

---

## Prerequisites for every workflow

- BFS2 installed — see [Installation](../installation.md). The GUI tracks start it from the **BFS2** Start Menu shortcut (Windows installer), `bfs2-ui`, or `streamlit run BFS.py`; see [Quick Start](../quickstart.md#1-launch-the-gui).
- A microscopy file in a supported format: ND2, CZI, OME-TIFF, or TIFF.
- (Recommended) An NVIDIA GPU. CPU works for small volumes and tests.
- Optional: a saved `processing_parameters.csv` from a prior GUI session. The GUI can produce one in five minutes; see [GUI to Headless Batch](gui-to-batch.md).

> **Note:** All five workflows share the same configuration schema. You can switch between them at any time — for example, tune in the GUI, archive the CSV, then run via the API in production.

---

## Optional: try it with a sample dataset

Each workflow doc ends with a "Try it with sample data" appendix. The bundled sample is a small synthetic 3D volume that exercises every stage end-to-end and finishes on a CPU in under a minute.

> **Note:** No canonical sample dataset is published for these five workflows yet. The appendices use the placeholder path `/data/bfs_sample/sample.nd2` — replace it with any small ND2/CZI/OME-TIFF/TIFF file you have on hand and the steps run unchanged.

The [training and example guides](training/index.md) do come with example packs. `bfs examples prepare <folder>` writes a small synthetic project for every guide (add `--recipe <guide>` for one), and `bfs examples dry-run <folder>` runs its CPU stages and checks the results. The packs do not run neural segmentation or label-free inference and say nothing about accuracy on your own microscope. The GUI's **Learn & Examples** page lists the same guides.

---

## Next steps

- Read [GUI to Headless Batch](gui-to-batch.md) — the recommended starting point.
- Browse the [Parameter Guide](../BFS2_Parameter_Guide.md) once you know which parameters you want to tune.
- For deployment, see [Docker and Beaker](../docker-beaker.md) and [Deployment](../DEPLOY.md).
