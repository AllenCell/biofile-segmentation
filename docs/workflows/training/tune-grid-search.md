---
modality: any (parameter tuning)
magnification: any
dimensions: any
channels:
- any (tunes an existing config)
sample_type: any
expected_runtime: M
gpu_required: true
outcome: Run a reproducible segmentation sweep, inspect real per-combination masks
  and count-based rankings, and validate selected settings on held-out data.
---

# Pipeline tuning — a reproducible segmentation parameter sweep

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A working segmentation sweep with isolated per-combination outputs, a ranked CSV/Parquet report, and a candidate configuration to inspect in the GUI. The exercise tunes nuclear minimum size and cell-probability threshold on a small, fixed dataset.

The built-in metrics count objects, masks, or feature columns. They are useful for checking output and ranking a proxy; **maximizing object count does not maximize segmentation accuracy**. Selecting a biological operating point requires reviewing masks and, preferably, comparison with independent reference annotations.

## Run the published example

The example dataset is `s3://production.files.allencell.org/643/9cb/7ac/168/b52/9f8/64e/c91/a26/bb3/f9/3500008161_20251118_Nikon1_25.23_40.6.nd2`: a 25-scene lumenoid plate with one timepoint per scene, 4 channels (488 = membrane, 640 = H2B nuclei, Dummy, TL), 305 × 2048 × 2048 voxels at 0.1625 × 0.1625 × 0.5 µm. The recipe binds scene 0 and produces the baseline run the sweep starts from. It becomes publicly readable when the paper is published; until then it needs AWS credentials (at validation time, October 2026, the bucket already answered anonymous reads from the Allen Institute network).

```bash
bfs recipes prepare tune-grid-search my-tune-grid-search
# first one scene, to test the settings:
bfs batch my-tune-grid-search/configs/processing_parameters.csv my-tune-grid-search/paths_csv/file_list.csv \
  --output-dir my-tune-grid-search --stages preprocess,segment --gpu=True
# then the full example, all 25 scenes:
bfs batch my-tune-grid-search/configs/processing_parameters.csv my-tune-grid-search/paths_csv/file_list_full.csv \
  --output-dir my-tune-grid-search --stages preprocess,segment --gpu=True
```

In the GUI, open `my-tune-grid-search` as the project; in the Claude window, ask to use recipe `tune-grid-search`. Expected results (validated 2026-10-29 on BFS2 2.38.0 with Cellpose 4.2.1.1 on two RTX PRO 5000 GPUs; about 6 minutes): one nuclear mask with 338 nuclei in the spheroid wall, segmented at 2× downsample with 1-voxel 3D flow smoothing. Without the smoothing 23 of 344 nuclei came out as concentric shells with unlabelled gaps, at half their true volume, which is exactly the kind of defect a sweep ranked on object count does not see. Use this project's saved CSV and `preprocessed/` tree as the baseline for the sweep below.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe tune-grid-search
bfs examples dry-run bfs-examples --recipe tune-grid-search
```

The generated `bfs-examples/tune-grid-search/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four nuclei in a calibrated test volume. The check measures the reference objects, expands a 3 × 3 segmentation grid and writes nine complete candidate CSVs under tuning/. It validates the candidate parameters without running nine neural segmentations. The candidates.csv score column remains empty; no winner or biological accuracy is claimed.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Start from an effective project CSV that already completes segmentation on the selected files. Use one scene or a small fixed file list with representative sparse, dense, bright, and dim regions. Reserve a separate scene/specimen for final validation.

Required inputs are the saved parameter CSV, exported dataset/file-list CSV, and existing `preprocessed/` tree containing the exact source selected in Segment. Use a new scratch directory for the sweep. The runner uses directory symlinks; on Windows enable the required symlink support or run the sweep in an environment where those links are available.

The tuner supports `segment` and `features` stages. This exercise covers segmentation because it has a complete upstream-reuse path. Feature sweeps need their own accessible mask inputs; reusing only preprocessing does not supply segmentation masks.

## Starter configuration

Download the [starter CSV](configs/tune-grid-search.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.nd2` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

Finish a successful baseline run first and preserve its saved CSV. For this 3D exercise, keep `seg_nuclei_method=3d_flows` and the same model/channel/source for every combination. Sweep:

- `seg_nuclei_min_size=50,100,200` (voxels).
- `seg_nuclei_cellprob_threshold=-1,0,1`.

This makes nine combinations. These are exploration values, not recommendations for every sample. Do not sweep settings that the selected stage/method ignores. In particular, a syntactically accepted parameter is not proof that it affects the selected segmentation method.

## GUI walkthrough

1. **Load Data / Preprocess:** import the starter, load and calibrate the representative scene, select the fixed ROI/timepoints, and produce the intended preprocessing source.
2. **Segment:** run the baseline successfully and save masks and overlays. Record the visible error types you want to improve before choosing the sweep dimensions.
3. **Save:** export the effective CSV and exact file list. Keep a copy of the baseline. The GUI configures and inspects this exercise; the sweep itself is launched with the CLI below.
4. **Run the sweep:** use a fresh output/scratch location and inspect the command's combination count and stage name. Investigate failures before trusting the ranked report.
5. **Visualize candidate outputs:** open the per-combination masks from the scratch directory against the same raw image. Inspect missed nuclei, merged neighbors, fragments, and border artifacts. Compare several candidates, not just the highest count.
6. **Select a candidate:** copy the corresponding scratch configuration (or edit the baseline with that combination) into a new project. The `--write-best` file contains the metric winner and is only a candidate for review.
7. **Held-out validation:** import the selected settings, then load a separate held-out scene and regenerate the required sources/masks. Review it using the same error categories and acceptance criteria.
8. **Promote settings:** save the reviewed configuration, selected grid values, report, overlays, and held-out results. Continue the full pipeline only after the held-out scene passes.

## CLI alternative

Check the saved baseline:

```bash
bfs tune analyze /path/to/project/configs/processing_parameters.csv \
  --dataset-csv /path/to/project/paths_csv/file_list.csv --stages segment
```

Run the nine-combination sweep:

```bash
bfs tune grid /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --stage segment \
  --grid "seg_nuclei_min_size=50,100,200;seg_nuclei_cellprob_threshold=-1,0,1" \
  --metric num_objects --maximize=True \
  --reuse-preprocess /path/to/project/preprocessed \
  --scratch /path/to/project/tuning/segment_trial_01 \
  --out /path/to/project/tuning/segment_trial_01.csv \
  --write-best /path/to/project/configs/count_winner_candidate.csv \
  --max-combos 9 --gpu=True
```

| Flag | Effect |
|---|---|
| `--grid` | Semicolon-separated parameter assignments; comma-separated values form a Cartesian product |
| `--metric num_objects` | Ranks the segmentation object-count proxy |
| `--maximize=False` | Reverses ranking; does not change what the metric measures |
| `--reuse-preprocess` | Links existing preprocessing into each scratch project |
| `--scratch` | Per-combination output root; use a new name to preserve previous trials |
| `--max-combos` | Cap on executed combinations; extra combinations are logged as skipped |
| `--timeout` | Optional seconds per combination |
| `--write-best` | Writes the metric winner to a separate CSV for review |

Each combination runs only the requested stage. Omitting `--reuse-preprocess` does **not** run preprocessing for you. Failed or unscorable combinations remain in the report; the command succeeds when at least one combination is scorable, so inspect the success count.

After visual/held-out selection, run the approved settings with the normal [GUI-to-batch workflow](../gui-to-batch.md). Do not overwrite the baseline with the count winner before review.

## Verification checklist

- [ ] The baseline completes with the exact source and dataset used by the sweep.
- [ ] The printed combination count is nine and the cap does not omit intended values.
- [ ] The report records each executed combination, its status, metric, and any error.
- [ ] Successful combinations have actual masks in their separate scratch outputs.
- [ ] Several ranked candidates are reviewed against identical images; more labels are not automatically judged better.
- [ ] The selected CSV contains the intended changed values and preserves calibration/model/source choices.
- [ ] A separate held-out scene meets the predeclared segmentation criteria.
- [ ] Baseline, grid, report, selected configuration, reviewed overlays, and runtime are saved.

## Common pitfalls

| Symptom | Action |
|---|---|
| Every combination fails to find images | Check `--reuse-preprocess` and the configured source folder |
| Feature sweep cannot find masks | Supply accessible mask inputs; preprocessing reuse alone is insufficient |
| Counts are identical | Check whether the parameter affects this method and whether the masks actually changed |
| Highest score is badly fragmented | The metric rewards count; select using reviewed errors/reference masks |
| Fewer rows than expected | Check the Cartesian product, `--max-combos`, and failed runs |
| Windows symlink error | Enable supported symlink permissions or use a compatible runner |
| Earlier trial outputs vanished | Use a fresh scratch root for each experiment |

## Next steps

Read [Pipeline Tuning](../../pipeline-tuning.md) for the engine and supported metrics. Extend the grid only after identifying a specific remaining error; keep the holdout fixed for comparisons. Submit the selected settings and validation evidence, not just the ranked report.
