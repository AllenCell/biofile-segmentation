# Single-File Pipeline

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/single-file-pipeline.html). The live [docs site](https://allencell.github.io/biofile-segmentation/workflows/single-file-pipeline/) deploys after each merge to `main`.
<!-- bfs:md-only-banner-end -->

Run the full BFS2 pipeline on **one** input file using a previously saved `processing_parameters.csv`. Same configuration as your GUI session, just pointed at a different file.

> **Use a different doc if…** you have many files (use [GUI to Headless Batch](gui-to-batch.md)), you do not yet have a saved CSV (start in the GUI: [GUI to Headless Batch](gui-to-batch.md) steps 1-10), or you want to override individual parameters from the CLI (use [Direct CLI](direct-cli.md)).

---

## When to use this

- You tuned parameters once in the GUI and now want to re-run a fresh acquisition with the same settings.
- You want to "spot check" a new file before scaling up to a batch.
- You are running interactive analysis from a notebook or a small driver script.

---

## Inputs at a glance

| Input | Required | Notes |
|---|---|---|
| Saved `processing_parameters.csv` | yes | From a prior GUI session, version-controlled, or shared by a colleague |
| Single input file (ND2, CZI, OME-TIFF, TIFF) | yes | Path passed via `--input-path` |
| Project output directory | yes | Outputs will land here |

---

## Walkthrough

=== "GUI track"

    The GUI is not strictly needed for this workflow — its role is to **produce** the CSV in the first place. If you already have the CSV, skip to the CLI track.

    1. Open the GUI: `bfs2-ui`.
    2. Sidebar > **Import Parameters CSV** — load the saved CSV.
    3. **Load Data** — set only the input file path (and scene / timepoint range if different).
    4. Sidebar > **Run Pipeline** (or open the **Pipeline** page) and start the run.

    The GUI runs the same code path as `bfs pipeline --params-csv` under the hood. For headless reproducibility, prefer the CLI track.

=== "CLI track"

    1. **Confirm the CSV.**

        ```bash
        head -10 /path/to/project/configs/processing_parameters.csv
        ```

    2. **Run the pipeline on a new file.**

        ```bash
        bfs pipeline \
          --params-csv /path/to/project/configs/processing_parameters.csv \
          --input-path /data/experiment_017.nd2 \
          --output-dir /path/to/project \
          --stages preprocess,segment,features,track \
          --gpu
        ```

        The CSV provides every parameter; `--input-path` overrides the file. Add or drop stages with `--stages`.

    3. **(Optional) Change one parameter for one run.** With `--params-csv`, the CSV is the only parameter source: other flags (such as `--seg-model-nuc`) and `--save-params-csv` are ignored. Copy the CSV, edit the copy, and point `--params-csv` at it:

        ```bash
        cp /path/to/project/configs/processing_parameters.csv /path/to/project/configs/experiment_017.csv
        # edit the seg_model_nuc row of experiment_017.csv, then:
        bfs pipeline \
          --params-csv /path/to/project/configs/experiment_017.csv \
          --input-path /data/experiment_017.nd2 \
          --output-dir /path/to/project \
          --gpu
        ```

        To drive every value from flags instead, drop `--params-csv` and use [Direct CLI](direct-cli.md), where `--save-params-csv` records what ran.

    4. **(Optional) Keep a record of the configuration.** The CSV you passed is the configuration; keep the edited copy next to the outputs. Each stage also writes a provenance JSON with its `config_hash` (see below).

    5. **Remote inputs (S3 / HTTPS).** Where supported by the reader, point `--input-path` at a remote URL:

        ```bash
        bfs pipeline \
          --params-csv /path/to/project/configs/processing_parameters.csv \
          --input-path s3://my-bucket/experiments/experiment_017.nd2 \
          --output-dir /path/to/project \
          --stages preprocess,segment \
          --gpu
        ```

---

## Outputs

Same layout as [GUI to Headless Batch](gui-to-batch.md#outputs), but for a single file. Per-scene folders are named after the input file's stem and scene:

```text
/path/to/project/
  preprocessed/Raw_Crop/experiment_017_S0/
  segmented/Raw_Crop_3d_flows/experiment_017_S0/
  features/Raw_Crop_features.parquet
  tracked/Raw_Crop_3d_flows_tracked/
  performance_reports/provenance_run/experiment_017_S0/
```

The preprocessing folder name (`Raw_Crop` here) follows the corrections that ran, and the features table is named after the features input source.

---

## Verify it worked

1. **Provenance written.** New `provenance_<stage>_*.json` files appear under `performance_reports/provenance_run/<stem>_S<n>/`.
2. **Same config hash as before** — compare each file's `config_hash` with the one from the last run with this CSV. If they differ, the CSV was edited.
3. **Object counts within expected range** — compare the parquet row count to a reference run on a similar file.

---

## Troubleshooting

**`Parameter file not found`**
:   The path passed to `--params-csv` is wrong or the CSV moved. Use absolute paths.

**Outputs landing somewhere unexpected**
:   `--output-dir` was omitted, so BFS2 used the default `project/` in the current working directory. Always pass an absolute `--output-dir`.

**CLI flag does not seem to override the CSV**
:   It does not: with `--params-csv`, only `--input-path`, `--dataset-csv`, `--output-dir`, `--stages`, `--gpu` and `--verbose` are honoured. Edit a copy of the CSV (step 3), or run without `--params-csv` as in [Direct CLI](direct-cli.md).

**Reader fails on remote path**
:   Not every reader supports remote byte-range reads. Download the file locally and retry, or open an issue with the file format.

---

## Try it with sample data

> **Note:** Replace `/data/bfs_sample/sample.nd2` with any small ND2/CZI/OME-TIFF/TIFF file you have on hand.

```bash
bfs pipeline \
  --params-csv /tmp/bfs_sample_project/configs/processing_parameters.csv \
  --input-path /data/bfs_sample/sample.nd2 \
  --output-dir /tmp/bfs_sample_project \
  --stages preprocess,segment,features,track \
  --gpu
```

---

## Next steps

- Re-run only one stage of a previous run: [Individual Stages and Resume](individual-stages-resume.md).
- Run without a CSV: [Direct CLI](direct-cli.md).
- Embed in another program: [Python API and FastAPI Service](python-api-and-service.md).
