# GUI to Headless Batch

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/gui-to-batch.html). The live [docs site](https://allencell.github.io/biofile-segmentation/workflows/gui-to-batch/) deploys after each merge to `main`. All five workflows ship as both Markdown and HTML — see the [workflows overview](index.md).
<!-- bfs:md-only-banner-end -->

Tune parameters interactively in the Streamlit UI on a small ROI, save the configuration to `processing_parameters.csv`, then process a whole dataset on a headless workstation or cluster with `bfs batch`. This is the dominant production workflow.

> **Use a different doc if…** you are processing a single file with already-tuned parameters (see [Single-File Pipeline](single-file-pipeline.md)), or you want to script a run with no interactive step (see [Direct CLI](direct-cli.md)).

---

## When to use this

- You have a new microscopy modality, channel layout, or sample type and need to find good parameters.
- You have a dataset of dozens-to-thousands of files that should all be processed with the same configuration.
- You need a reproducibility artifact (the saved CSV) you can attach to a paper, share with a collaborator, or replay six months later.

---

## Inputs at a glance

| Input | Required | Notes |
|---|---|---|
| Raw microscopy file (ND2, CZI, OME-TIFF, TIFF) | yes | Used during GUI tuning |
| Project output directory | yes | Holds configs, intermediate stages, manifests |
| Black-reference file | optional | Same modality as raw; per-file in `file_list.csv` if it varies |
| `file_list.csv` | yes (for batch) | Lists every input file plus optional per-row overrides |
| Custom Cellpose model `.pth` | optional | Auto-discovered under `models/segmentation_models/` |

---

## Walkthrough

=== "GUI track"

    Launch the UI:

    ```bash
    bfs2-ui
    # or, from a checkout:
    streamlit run BFS.py
    ```

    The UI opens at `http://localhost:8501`. Use the left sidebar to navigate the pipeline pages in order.

    1. **Project Root (sidebar)** — set the absolute path of the project output directory. Every page reads and writes inside it. Example: `/data/projects/2026_05_my_assay`.
    2. **Load Data** — select the raw file. Set scenes, timepoint range, channel count, channel names (e.g. `H2B`, `Membrane`, `BF`), nuclei channel index, and voxel sizes (`voxel_xy_um`, `voxel_z_um`). Optionally enable a 3D crop to tune on a small ROI first.
    3. **Preprocess** — toggle black reference subtraction (and pick the BR file if not in the file list), z-attenuation / photobleaching correction, denoising (Cellpose 3 in the `bfs2-cp3` env), and label-free prediction. Run the page once and inspect the `preprocessed/` output.
    4. **Segment** — pick the segmentation target (nuclei / cells / structure), the model (`cpsam` or a custom `.pth`), diameter, flow and cellprob thresholds, ROI detection, and merged-object handling. Run on the cropped ROI and check the masks.
    5. **Features** — choose the feature channels and which measurement sets to compute (intensity, shape, texture, CellProfiler-derived). Pick `parquet` for large runs, `csv` for spreadsheet inspection.
    6. **Classify** — optional. Configure classifier inputs and models if used.
    7. **Track** — pick the tracking method (overlap, Hungarian, hybrid), search radius, gap closing, and mitosis handling.
    8. **Plugins** — enable any postprocessing plugins (see [Plugin System](../PLUGINS.md)).
    9. **Postprocess** — enable OME-Zarr conversion, manifest generation, and network copy.
    10. **Save Parameters** — use the sidebar **Export CSV** button to write the configuration to:

        ```text
        {project}/configs/processing_parameters.csv
        ```

    Once you are happy with the parameters, switch to the CLI track to run the whole dataset.

=== "CLI track"

    The CLI track assumes you already saved a CSV from the GUI track above. If you have not, jump back to the GUI track step 10.

    1. **Create the file list.** Save this as `{project}/paths_csv/file_list.csv`:

        ```csv
        path,scene,tp_start,tp_end,br_path
        /data/experiment_001.nd2,0,1,120,/data/experiment_001_BR.nd2
        /data/experiment_002.nd2,0,1,120,/data/experiment_002_BR.nd2
        /data/experiment_003.nd2,0,1,120,/data/experiment_003_BR.nd2
        ```

        Required column: `path` (aliases: `scene_path`, `file_path`, `input_path`). Optional columns override the global CSV settings for that row: `scene`, `tp_start`, `tp_end`, `channels`, `br_path`, plus crop bounds (`crop_z_min`, `crop_z_max`, `crop_y_min`, `crop_y_max`, `crop_x_min`, `crop_x_max`).

    2. **Verify the configuration.** Open the CSV and confirm key parameters:

        ```bash
        head -20 /path/to/project/configs/processing_parameters.csv
        ```

    3. **Run batch.** From any host with BFS2 installed and access to the data:

        ```bash
        bfs batch \
          /path/to/project/configs/processing_parameters.csv \
          /path/to/project/paths_csv/file_list.csv \
          --output-dir /path/to/project \
          --stages preprocess,segment,features,classify,track,plugins,postprocess \
          --gpu
        ```

    4. **(Optional) Run a subset of stages.** Drop stages you do not need, e.g. preprocessing only:

        ```bash
        bfs batch \
          /path/to/project/configs/processing_parameters.csv \
          /path/to/project/paths_csv/file_list.csv \
          --output-dir /path/to/project \
          --stages preprocess \
          --gpu
        ```

    5. **Watch progress.** `bfs batch` prints stage progress per file and records each finished file and stage under `.checkpoints/`, so re-running the same command after an interruption resumes where it stopped (`--force` re-runs the selected stages). See [Individual Stages and Resume](individual-stages-resume.md#resume-after-a-failure).

---

## Outputs

```text
/path/to/project/
  configs/
    processing_parameters.csv            # archived configuration
  paths_csv/
    file_list.csv                        # the input list you supplied
  preprocessed/Raw_Crop/
    experiment_001_S0/                   # per-scene preprocessed TIFFs (folder named after the corrections run)
  segmented/Raw_Crop_3d_flows/
    experiment_001_S0/                   # per-timepoint *_cp_masks.tif label masks
  features/
    Raw_Crop_features.parquet            # one row per object per timepoint (named after the input source)
  classification/
    predictions.csv
  tracked/Raw_Crop_3d_flows_tracked/     # <scene>_C<ch>/: tracked masks, tracking_data.json
  plugin_output/<plugin_id>/
  ZarrOut/                               # OME-Zarr stores (postprocess)
  manifests/                             # postprocess manifests (yaml or csv)
  performance_reports/
    provenance_run/<scene>/              # provenance_<stage>_*.json per stage, with config_hash
  .checkpoints/<stage>/                  # bfs batch resume markers
```

---

## Verify it worked

1. **Provenance exists for every scene.** Each stage writes `provenance_<stage>_*.json` under `performance_reports/provenance_run/<scene>/`, recording the input, outputs and `config_hash`.

    ```bash
    ls /path/to/project/performance_reports/provenance_run/
    ```

2. **Mask sanity check.** Open one mask in napari or inspect the object count:

    ```bash
    python -c "import glob, tifffile, numpy as np; \
      f = sorted(glob.glob('/path/to/project/segmented/Raw_Crop_3d_flows/experiment_001_S0/*_cp_masks.tif'))[0]; \
      print(f, 'objects:', len(np.unique(tifffile.imread(f))) - 1)"
    ```

3. **Feature table is non-empty.** The table is Parquet or CSV, per `feature_output_format`:

    ```bash
    python -c "import glob, pandas as pd; \
      f = sorted(glob.glob('/path/to/project/features/*_features*.*'))[0]; \
      df = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f); \
      print(f, df.shape)"
    ```

4. **Performance report.** Confirm no stage took unexpectedly long; very long stages usually indicate a misconfigured crop or the wrong GPU device.

---

## Troubleshooting

**`bfs: command not found`**
:   Reinstall in editable mode and re-source your shell: `uv pip install --system -e .` then `bfs --help`.

**Settings do not match what I had in the GUI**
:   You likely ran a direct-CLI command without the saved GUI parameters. For `bfs batch`, pass the saved params CSV positionally (`bfs batch params.csv file_list.csv ...`). For single-file runs, use `--params-csv` with `bfs pipeline` or any stage subcommand.

**File list not picked up**
:   Pass it positionally — `bfs batch params.csv file_list.csv ...`. Alternatively, set `input_mode=CSV File of Paths` and `file_list_csv=/abs/path/to/file_list.csv` in the saved CSV.

**Out of memory mid-run**
:   Reduce the crop, the timepoint range, the worker count, the segmentation batch size, or the concurrent GPU slots in the GUI; re-save the CSV; re-run.

**`InvalidOptionValue` when reopening the GUI**
:   Stale session state from a previous file. Click **Reset State** in the sidebar, or delete `~/.streamlit/cache_storage` and reload.

---

## Try it with sample data

> **Note:** Replace `/data/bfs_sample/sample.nd2` below with any small ND2/CZI/OME-TIFF/TIFF file you have on hand. The exact path is a placeholder; the steps run unchanged.

```bash
bfs2-ui
# In the GUI, set:
#   Project Root: /tmp/bfs_sample_project
#   Load Data > raw file: /data/bfs_sample/sample.nd2
#   Preprocess > defaults
#   Segment   > model: cpsam, channel: nuclei
#   Save Parameters
```

```bash
mkdir -p /tmp/bfs_sample_project/paths_csv
echo "path
/data/bfs_sample/sample.nd2" > /tmp/bfs_sample_project/paths_csv/file_list.csv

bfs batch \
  /tmp/bfs_sample_project/configs/processing_parameters.csv \
  /tmp/bfs_sample_project/paths_csv/file_list.csv \
  --output-dir /tmp/bfs_sample_project \
  --stages preprocess,segment,features,track \
  --gpu
```

---

## Next steps

- Re-run a different new file with the same parameters: [Single-File Pipeline](single-file-pipeline.md).
- Resume after a failure or re-run a single stage: [Individual Stages and Resume](individual-stages-resume.md).
- Tune deeper: [Parameter Guide](../BFS2_Parameter_Guide.md).
- Run on a cluster: [Docker and Beaker](../docker-beaker.md).
