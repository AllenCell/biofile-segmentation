# Individual Stages and Resume

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/individual-stages-resume.html). The live [docs site](https://allencell.github.io/biofile-segmentation/workflows/individual-stages-resume/) deploys after each merge to `main`.
<!-- bfs:md-only-banner-end -->

Run one stage at a time, debug an intermediate output, or pick up after a failure mid-pipeline. Each stage is a first-class CLI subcommand that reads from the previous stage's output directory.

> **Use a different doc if…** you want one command that runs everything (use [Single-File Pipeline](single-file-pipeline.md) or [GUI to Headless Batch](gui-to-batch.md)).

---

## When to use this

- A long batch failed at stage 4 of 6 and you want to skip the work you already did.
- You are iterating on segmentation parameters without re-running preprocessing every time.
- You want to inspect or visualize the output of one stage before moving on.
- You are mixing tools — for example, BFS2 preprocessing, your own segmentation, BFS2 features.

---

## The stage chain

```text
raw file ──> preprocess ──> segment ──> features ──> classify ──> track ──> plugins ──> postprocess
              │              │            │            │           │           │           │
              v              v            v            v           v           v           v
        preprocessed/  segmented/    features/   classification/ tracked/   plugin_output/ ZarrOut/
                                                                                          manifests/
```

Each stage's output directory is the next stage's input directory. `bfs batch` records every finished file and stage under `<project>/.checkpoints/`, so re-running it skips completed work.

---

## Inputs at a glance

| Stage | Subcommand | Reads from | Writes to |
|---|---|---|---|
| Preprocess | `bfs preprocess` | raw input file | `preprocessed/Raw_Crop/<stem>_S<n>/` |
| Segment | `bfs segment` | `preprocessed/Raw_Crop/<stem>_S<n>/` | `segmented/Raw_Crop_3d_flows/<stem>_S<n>/` |
| Features | `bfs features` | `segmented/...` + raw channels | `features/` |
| Classify | `bfs classify` | `features/` | `classification/` |
| Track | `bfs track` | `segmented/Raw_Crop_3d_flows/` | `tracked/Raw_Crop_3d_flows_tracked/` |
| Plugins | `bfs pipeline --stages plugins` | stage outputs in the project root | `plugin_output/<plugin_id>/` |
| Postprocess | `bfs postprocess` | the project root | `ZarrOut/`, `manifests/` |

---

## Walkthrough

=== "GUI track"

    Each pipeline page in the GUI runs only its own stage when you click its **Run** button. To work stage by stage:

    1. Open the GUI: `bfs2-ui`.
    2. **Sidebar > Import Parameters CSV** — load the saved configuration.
    3. Click the page for the stage you want to run (e.g. **Segment**).
    4. Click **Run**. The other stages stay untouched.
    5. Inspect the output (the page shows previews when available; for full inspection use the **Visualize** page in the GUI or open the file in napari).
    6. Tweak parameters and re-run the same stage as needed.
    7. When happy, switch to the next page and repeat.

    To resume a failed batch from the GUI, run the failing stage on the offending file from its page, then re-run the remaining stages.

=== "CLI track"

    Stage-by-stage examples below assume a saved `processing_parameters.csv`. You can also pass each parameter as a flag — see [Direct CLI](direct-cli.md).

    1. **Preprocess only.**

        ```bash
        bfs preprocess \
          /data/experiment_001.nd2 \
          --output-dir /path/to/project \
          --channels 0,1
        ```

    2. **Segment a preprocessed folder.** The input is the per-file folder produced by preprocessing:

        ```bash
        bfs segment \
          --input-path /path/to/project/preprocessed/Raw_Crop/experiment_001_S0 \
          --channel 1 \
          --model /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
          --output-dir /path/to/project \
          --gpu
        ```

    3. **Extract features from existing masks.**

        ```bash
        bfs features \
          --masks-dir /path/to/project/segmented/Raw_Crop_3d_flows \
          --raw-dir /path/to/project/preprocessed/Raw_Crop/experiment_001_S0 \
          --channels 0,1 \
          --output-dir /path/to/project \
          --gpu
        ```

    4. **Track from a mask folder.** Useful when masks come from elsewhere or after re-segmenting:

        ```bash
        bfs track \
          --masks-dir /path/to/project/segmented/Raw_Crop_3d_flows \
          --output-dir /path/to/project
        ```

    5. **Classify pre-extracted features.**

        ```bash
        bfs classify \
          --params-csv /path/to/project/configs/processing_parameters.csv \
          --output-dir /path/to/project
        ```

        The stage reads `cls_features_file` from the CSV, or the newest main features table in `<output-dir>/features/` when that row is empty.

    6. **Run plugins.** Plugins are not a standalone subcommand; run them as a stage of `bfs pipeline`. The plugins to run come from the `plugin_selected` row of the CSV (comma-separated for multiple). See [Plugins](../PLUGINS.md) for authoring and configuration:

        ```bash
        bfs pipeline \
          --params-csv /path/to/project/configs/processing_parameters.csv \
          --input-path /data/experiment_001.nd2 \
          --output-dir /path/to/project \
          --stages plugins
        ```

    7. **Postprocess the whole project.** Convert outputs to OME-Zarr and write final manifests:

        ```bash
        bfs postprocess \
          --project-dir /path/to/project \
          --zarr-format 2
        ```

---

## Resume after a failure

When `bfs batch` fails or is interrupted partway through, you do not need to start over.

1. **Re-run the same command.** `bfs batch` writes a marker under `<output-dir>/.checkpoints/<stage>/` for every file and stage it finishes. On a re-run with the same `--output-dir` it prints `Resuming from checkpoints` with a count per stage and skips the finished work:

    ```bash
    bfs batch \
      /path/to/project/configs/processing_parameters.csv \
      /path/to/project/paths_csv/file_list.csv \
      --output-dir /path/to/project \
      --stages preprocess,segment,features,classify,track,plugins,postprocess \
      --gpu
    ```

2. **Parameter edits re-run only the stage that reads them.** Each marker stores a hash of the parameters its stage reads. If you change, say, a tracking value and re-run, tracking runs again while finished preprocessing and segmentation are still skipped. Two cases need `--force` (below):
    - **Downstream stages.** Changing a preprocessing or segmentation parameter re-runs that stage only; later stages that read its output keep their markers and are skipped. Force every downstream stage that should see the new output.
    - **Markers written before this check existed.** A marker with no recorded hash is always honoured, so edits made after upgrading do not invalidate it. Force the affected stages when resuming such a run.

3. **Force a re-run** of stages whose parameters did not change with `--force`, which clears the checkpoints of the selected stages first:

    ```bash
    bfs batch params.csv file_list.csv --output-dir /path/to/project --stages segment --force
    ```

4. **`bfs pipeline` and the single-stage commands do not checkpoint.** After a failed `bfs pipeline` run, pass only the stages that still need to run:

    ```bash
    bfs pipeline \
      --params-csv /path/to/project/configs/processing_parameters.csv \
      --input-path /data/experiment_001.nd2 \
      --output-dir /path/to/project \
      --stages features,classify,track,plugins,postprocess \
      --gpu
    ```

    Each stage writes `performance_reports/provenance_run/<scene>/provenance_<stage>_*.json` when it completes, which shows how far the run got.

---

## Outputs

Each stage writes only its own output directory plus a provenance JSON under `performance_reports/provenance_run/`. See [GUI to Headless Batch](gui-to-batch.md#outputs) for the full layout.

---

## Verify each stage

| Stage | Check |
|---|---|
| Preprocess | Per-file folder exists under `preprocessed/Raw_Crop/`; expected channel TIFFs are present. |
| Segment | `*_cp_masks.tif` files in `segmented/Raw_Crop_3d_flows/<stem>_S<n>/`; open in napari; `np.unique(mask).size > 1`. |
| Features | Parquet/CSV in `features/` with one row per object per timepoint. |
| Classify | `classification/predictions.csv` exists; its classes match the model's. |
| Track | `tracked/<masks>_tracked/<scene>_C<ch>/` holds the tracked masks and `tracking_data.json`; the track count looks reasonable. |
| Plugins | Each selected plugin wrote a folder under `plugin_output/<plugin_id>/`; expected artifacts (CSV / TIFF / Zarr) are present and a plugin entry appears in the manifest. |
| Postprocess | OME-Zarr opens in napari-ome-zarr; manifest yaml validates. |

---

## Troubleshooting

**Stage cannot find its input directory**
:   The previous stage either did not run or wrote to a different `--output-dir`. Confirm with `ls /path/to/project/<expected-subdir>` and re-run with consistent absolute paths.

**Stage runs but produces empty output**
:   Almost always a channel name or index mismatch. Confirm channel names with `bfs params --search channel` against the CSV, and inspect the raw file's metadata.

**Re-running segment writes alongside old masks**
:   Move or delete the previous `segmented/Raw_Crop_3d_flows/` contents first, or pass a different `--output-dir` to keep both.

**Tracking complains about missing masks**
:   `--masks-dir` must point to the directory containing the per-timepoint masks, not the parent. The default location is `segmented/Raw_Crop_3d_flows`.

---

## Try it with sample data

> **Note:** Substitute any small ND2/CZI/OME-TIFF/TIFF file you have on hand for `/data/bfs_sample/sample.nd2`.

```bash
# 1. Preprocess
bfs preprocess /data/bfs_sample/sample.nd2 --output-dir /tmp/bfs_sample_project --channels 0

# 2. Segment
bfs segment \
  --input-path /tmp/bfs_sample_project/preprocessed/Raw_Crop/sample_S0 \
  --channel 0 \
  --output-dir /tmp/bfs_sample_project \
  --gpu

# 3. Track
bfs track \
  --masks-dir /tmp/bfs_sample_project/segmented/Raw_Crop_3d_flows \
  --output-dir /tmp/bfs_sample_project
```

---

## Next steps

- Re-run a different new file with the same parameters: [Single-File Pipeline](single-file-pipeline.md).
- Script the same flow with no CSV: [Direct CLI](direct-cli.md).
- Inspect intermediate outputs: see the **Visualize** page in the GUI or open masks in napari.
