# Direct CLI (no CSV)

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/direct-cli.html). The live [docs site](https://allencell.github.io/biofile-segmentation/workflows/direct-cli/) deploys after each merge to `main`.
<!-- bfs:md-only-banner-end -->

Script BFS2 with no GUI step and no `processing_parameters.csv`. Every parameter is a command-line flag, discoverable with `bfs params`. Useful for CI, notebooks, and one-off automation.

> **Use a different doc if…** you want GUI parity without re-typing parameters (use [Single-File Pipeline](single-file-pipeline.md)) or you are processing a whole dataset (use [GUI to Headless Batch](gui-to-batch.md)).

---

## When to use this

- You are building a CI job or scheduled task and do not want to maintain a CSV.
- You are running a quick experiment from a notebook and want every parameter visible in the cell.
- You need to override one or two values vs. a baseline run and prefer flags over CSV editing.
- You are demonstrating BFS2 in a tutorial where readers should see exactly what is being passed.

---

## Inputs at a glance

| Input | Required | Notes |
|---|---|---|
| Single input file | yes | Path to ND2/CZI/OME-TIFF/TIFF (local or remote) |
| Project output directory | yes | All stages write here |
| Parameter flags | as needed | One CLI flag per CSV parameter; defaults apply otherwise |

---

## Discover the parameter surface

The CLI exposes every CSV parameter as a kebab-case flag. Use `bfs params` to list them:

```bash
# List all parameters
bfs params

# Filter by stage
bfs params --stage segment

# Search by keyword
bfs params --search cellpose
bfs params --search gpu
```

Mapping between CSV and CLI:

| CSV (snake_case) | CLI flag (kebab-case) |
|---|---|
| `seg_model_nuc` | `--seg-model-nuc` |
| `track_search_radius` | `--track-search-radius` |
| `cp_enable_intensity` | `--cp-enable-intensity` |
| `nuclei_channel_index` | `--nuclei-channel-index` |

---

## Walkthrough

=== "GUI track"

    The GUI track does not apply to this workflow — the whole point is to skip the GUI. If you have already tuned in the GUI and want a CSV-free record of the run, see step 4 of the CLI track to capture parameters with `--save-params-csv`.

=== "CLI track"

    1. **Preprocess one file.**

        ```bash
        bfs preprocess /data/experiment_001.nd2 \
          --output-dir /path/to/project \
          --channels 0,1 \
          --denoise true \
          --black-reference true \
          --z-attenuation true \
          --gpu-device 0
        ```

    2. **Segment a preprocessed folder.**

        ```bash
        bfs segment \
          --input-path /path/to/project/preprocessed/Raw_Crop/experiment_001_S0 \
          --channel 1 \
          --model /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
          --diameter 30 \
          --flow-threshold 0.4 \
          --cellprob-threshold 0.0 \
          --min-size 100 \
          --seg-nuclei-method 3d_flows \
          --output-dir /path/to/project \
          --gpu
        ```

    3. **Run the full pipeline with explicit flags.** No CSV; every value is on the command line:

        ```bash
        bfs pipeline \
          --input-path /data/experiment_001.nd2 \
          --output-dir /path/to/project \
          --channels 0,1,2 \
          --nuclei-channel-index 0 \
          --voxel-xy-um 0.27 \
          --voxel-z-um 0.5 \
          --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
          --track-method hybrid \
          --track-search-radius 50 \
          --stages preprocess,segment,features,track \
          --gpu
        ```

    4. **Capture the run as a CSV for later replay.** This produces a `processing_parameters.csv` that records exactly what you passed, ready to feed back into [Single-File Pipeline](single-file-pipeline.md):

        ```bash
        bfs pipeline \
          --input-path /data/experiment_001.nd2 \
          --output-dir /path/to/project \
          --channels 0,1,2 \
          --nuclei-channel-index 0 \
          --seg-model-nuc /models/.../H2B_3D_best.pth \
          --save-params-csv /path/to/project/configs/captured.csv \
          --gpu
        ```

    5. **Track from a mask folder.** Standalone tracking with explicit flags:

        ```bash
        bfs track \
          --masks-dir /path/to/project/segmented/Raw_Crop_3d_flows \
          --search-radius 50 \
          --gap-frames 2 \
          --min-track-length 3 \
          --output-dir /path/to/project \
          --gpu
        ```

    6. **Postprocess to OME-Zarr.**

        ```bash
        bfs postprocess \
          --project-dir /path/to/project \
          --zarr-format 2 \
          --xy-chunk 256
        ```

---

## Use it from a script or CI

Wrap the same commands in a bash script or invoke from `subprocess` in Python. A minimal CI fragment:

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT=/tmp/bfs_ci_run
INPUT=/data/ci/sample.nd2

bfs pipeline \
  --input-path "$INPUT" \
  --output-dir "$PROJECT" \
  --channels 0 \
  --nuclei-channel-index 0 \
  --seg-model-nuc /models/H2B_3D_best.pth \
  --stages preprocess,segment,features \
  --gpu

# Smoke test (handles zero, one, or many .parquet outputs).
compgen -G "$PROJECT/features/*.parquet" > /dev/null
```

---

## Outputs

Same layout as the other workflows. See [GUI to Headless Batch](gui-to-batch.md#outputs).

---

## Verify it worked

1. **Exit code is 0.** Check `$?` after each `bfs` command.
2. **Capture file present** if you used `--save-params-csv` — open it and confirm the values are what you intended to pass.
3. **Provenance written.** Each stage writes `performance_reports/provenance_run/<scene>/provenance_<stage>_*.json`, which records the stage's `config_hash`.

---

## Troubleshooting

**`bfs params` cannot find the flag I want**
:   The parameter may be stage-scoped. Try `bfs params --stage <stage>` or `bfs params --search <substring>`. CLI flags are kebab-case versions of the CSV `snake_case` keys. A flag that matches no parameter is accepted without an error and read by nothing, so a typo silently does nothing; check the `--save-params-csv` capture.

**`--channel H2B` says the name matches no channel**
:   `--channel` takes an index or a name. A name is looked up, ignoring case, in the `ch<i>_name` parameters and then in the channel names the input file reports. A TIFF folder without embedded channel names reports none, and direct mode leaves `ch<i>_name` blank, so either pass the index (`--channel 1`, as in the examples) or name the channel on the same command (`--ch1-name H2B --channel H2B`). `--channels` and `--nuclei-channel-index` take indices only.

**Boolean flags not behaving as expected**
:   For parameter keys (anything `bfs params` lists), pass the value explicitly: `--seg-roi-enable true` / `--seg-roi-enable false`. For a command's own switches (`--gpu`, `--dry-run`, `--verbose`), a bare `--flag` means true and `--noflag` or `--flag=False` means false. `--no-gpu` does not work, and `--gpu false` passes the string `"false"`, not `False`.

**Long argument list is unreadable**
:   Either capture to a CSV with `--save-params-csv` and switch to [Single-File Pipeline](single-file-pipeline.md), or split the arguments across lines with backslashes (as in the examples above) and check the script into version control.

**Different result than the GUI run**
:   You are missing a parameter that has a non-default value in the GUI. Use `--params-csv` plus selective overrides instead, or compare the captured CSV to the GUI-saved CSV to find the diff.

---

## Try it with sample data

> **Note:** Replace `/data/bfs_sample/sample.nd2` with any small ND2/CZI/OME-TIFF/TIFF file you have on hand.

```bash
bfs pipeline \
  --input-path /data/bfs_sample/sample.nd2 \
  --output-dir /tmp/bfs_sample_direct \
  --channels 0 \
  --nuclei-channel-index 0 \
  --stages preprocess,segment,features \
  --save-params-csv /tmp/bfs_sample_direct/configs/captured.csv \
  --gpu
```

---

## Next steps

- Round-trip the captured CSV: feed `/tmp/.../captured.csv` to [Single-File Pipeline](single-file-pipeline.md) on a new file.
- Hook BFS2 into another Python program: [Python API and FastAPI Service](python-api-and-service.md).
- Full flag reference: [CLI Usage](../cli.md).
