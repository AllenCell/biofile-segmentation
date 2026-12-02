---
modality: spinning-disk confocal
magnification: 40x
dimensions: 3D + time
channels:
- H2B (nuclei)
- Membrane (optional)
sample_type: live cells
expected_runtime: M
gpu_required: true
outcome: 'Segment nuclei in a 40x spinning-disk confocal time series and produce per-track
  feature tables ready for downstream analysis.

  '
---

# 40x 3D spinning-disk confocal — segmentation and tracking

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A reproducible live-nucleus workflow from a calibrated 3D time series to instance masks, per-object measurements, and linked trajectories. The first exercise uses a short contiguous sequence containing isolated cells, crowded cells, and a division if one is present.

| Deliverable | Where to inspect it |
|---|---|
| Extracted/corrected channel volumes | `preprocessed/<source>/<scene>/` |
| Integer instance masks | `segmented/`, in the source/method/scene folder |
| Feature table | The output path reported by Features (`features/` or legacy `FEATURES/`) |
| Tracks and lineage graph | The selected tracking output folder; CSV and `tracking_graph.geff` when enabled |
| Review evidence | Raw/mask overlays and a list of reviewed links and errors |

Object labels identify instances within a frame. Track IDs link observations across frames; a count of mask labels is not a count of trajectories.

## Run the published example

The example dataset is `s3://production.files.allencell.org/ea0/9d0/c0e/a07/45a/ed9/041/7a9/14b/d6c/07/3500008201_20251202_Nikon1_6.3_10.2.nd2`: a Nikon spinning-disk time series of 4 scenes × 120 timepoints every 360 s, 4 channels (488, 640 = H2B nuclei, Dummy, TL), 153 × 1952 × 1952 voxels at 0.1625 × 0.1625 × 1.0 µm. The recipe binds scene 0, timepoints 1–30. It is publicly readable: BFS reads it anonymously when no AWS credentials are set.

```bash
bfs recipes prepare 40x-spinning-disk-seg-track my-40x-spinning-disk-seg-track
# first one scene, to test the settings:
bfs batch my-40x-spinning-disk-seg-track/configs/processing_parameters.csv my-40x-spinning-disk-seg-track/paths_csv/file_list.csv \
  --output-dir my-40x-spinning-disk-seg-track --stages preprocess,segment,features,track --gpu=True
# then the full example, all 4 scenes × 120 timepoints:
bfs batch my-40x-spinning-disk-seg-track/configs/processing_parameters.csv my-40x-spinning-disk-seg-track/paths_csv/file_list_full.csv \
  --output-dir my-40x-spinning-disk-seg-track --stages preprocess,segment,features,track --gpu=True
```

In the GUI, open `my-40x-spinning-disk-seg-track` as the project; in the Claude window, ask to use recipe `40x-spinning-disk-seg-track`. Expected results (validated 2026-10-29 on BFS2 2.38.0 with Cellpose 4.2.1.1 on two RTX PRO 5000 GPUs; about 1 h 45 min: 9 min to extract the 30 frames, then 1 h 33 min for segmentation, features and tracking): 30 nuclear masks under `segmented/Raw_3d_flows/` with 316–359 nuclei per frame (mean 341); `features/features.parquet` with 10,238 rows; `tracked/Raw_3d_flows_tracked/<scene>/tracking_data.json` with 641 tracks, 202 of them spanning all 30 frames and 132 with a recorded parent. Segmentation runs at 2× downsample with 1-voxel 3D flow smoothing (`seg_nuclei_flow3d_smooth_xy/z=1.0`); without it about 7% of the nuclei come out as concentric shells with unlabelled gaps between them. The brightest condensed nuclei are not segmented, and 138 tracks last two frames or fewer, so review divisions and short tracks as the checklist asks.

### Laser-power and biliverdin examples

`bfs recipes prepare` also writes each of the examples below as its own project under `my-40x-spinning-disk-seg-track/examples/<name>/` and prints its `bfs batch` command. The laser-power series shows phototoxicity at too-high laser power; each file name carries the 488/640 nm laser powers in percent. The examples whose calibration, channel order or lasers differ from the recipe's example carry overrides, so run each from its own project. None of them has been run to a validated result yet: compare their nuclear counts and track lengths with the recipe's own example before drawing conclusions from them.

Each example was checked on its first row, frames 1–5, on BFS2 2.41: `laser-power` gave 317–336 nuclei per frame and 360 tracks, `laser-power-12p6-20p3` 42–50 and 75, `laser-power-nikon0` 122–128 and 132, and `biliverdin-titration` 603–620 and 765. `laser-power-0-5` finds no nuclei, which is expected: its 640 nm signal is at camera noise.

| Example | Files | What differs |
|---|---|---|
| `laser-power` | 6 files, 24 scenes: 6.3/10.2 (two plates), 6.2/10.1, 3.1/5.1 and 3/5 (two plates) | Nothing: the recipe's own settings |
| `laser-power-12p6-20p3` | 1 file, 3 stage positions × 102 complete frames (a 103rd stack stopped one plane short and is dropped), configured every 3 min but acquired every 221 s (median): the highest powers | 0.196 × 0.5 µm voxels. Needs PR #923: without it BFS reads the file as 2 scenes that mix the three positions |
| `laser-power-nikon0` | 1 file, 2 scenes × 240 frames every 3 min, Nikon0, with the 488/640 nm lasers recorded at 50/100% and 11 ms exposures (40 ms on Nikon1) | Channels in the order dummy, TL, 488, 640 (nuclei on channel 3), 0.5 µm Z steps |
| `laser-power-0-5` | 1 file, 2 scenes × 240 frames: 488 nm off, 640 nm at 5% | Segmentation ROI found on the nuclear channel |
| `laser-power-off` | 1 file, 4 scenes × 240 frames: both lasers off | Bright-field only; preprocessing only, as the unexposed control |
| `biliverdin-titration` | 1 file, 32 scenes × 37 frames every 30 min: 2D colonies (3D stacks) used to choose the biliverdin concentration for live-cell timelapses | 488 and 640 only, 0.5 µm Z steps; only the 640 nm laser was on (50%), so the segmentation ROI is found on the nuclear channel |

The `laser-power` powers are those in the file names; the files themselves record 6.3/10.2 for the 6.2/10.1 plate and 3.1/5.1 for both 3/5 plates. The second 6.3/10.2 plate (`3500008052_20251205_6.3_10.2.nd2`) runs every 6 min for its first 68 frames; frame 69 follows a 14–50 min gap (by scene) and frames 70–72 follow gaps of about 99 min each.

`bfs recipes check 40x-spinning-disk-seg-track --example <name>` reads each file's metadata first. The files are 1 to 4.5 TB each, so start with one scene by setting `selected` to `False` on the other rows of the example's `paths_csv/file_list.csv`.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe 40x-spinning-disk-seg-track
bfs examples dry-run bfs-examples --recipe 40x-spinning-disk-seg-track
```

The generated `bfs-examples/40x-spinning-disk-seg-track/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four moving nuclei over five frames. The check requires four continuous tracks, twenty object observations and no identity switches.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use a supported ND2, CZI, or OME-TIFF with identifiable nuclear fluorescence, known Z sampling, and ordered acquisition times. Membrane-only data needs an appropriate cell segmentation workflow and cannot use nuclear channel assignments unchanged.

| Record before running | Why it matters |
|---|---|
| Nuclear channel index and channel name | Prevents segmenting a marker or transmitted light |
| XY and Z spacing; reconstruction/resampling history | Determines anisotropy and physical measurements |
| Acquisition interval and missing frames | Sets the meaning of motion and gap limits |
| Scene identity and ROI bounds | Prevents links between independent fields |
| GPU/model versions and model file | Makes the segmentation reproducible |

Begin with 5–10 consecutive timepoints as a practical training subset, extending it if that misses the event of interest. Runtime depends on stack size, model, hardware, and correction choices; time this subset before estimating a full run.

## Starter configuration

Download the [starter CSV](configs/40x-spinning-disk-seg-track.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.nd2` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

| Setting | Starting choice | Adjustment |
|---|---|---|
| `seg_run_nuclei` / `seg_run_cyto` | True / False | Start with one reviewed compartment |
| `seg_model_nuc` | `cpsam` | Use a verified custom model when appropriate |
| `seg_nuclei_min_size` | 100 voxels | Inspect small true nuclei before increasing |
| `track_method` | `overlap` | The one implemented matcher: overlap + distance cost, Hungarian assignment |
| `track_search_radius` | `auto` | Compare estimated range with observed frame-to-frame motion |
| `track_gap_frames` | 2 | Reduce when missing detections are rare |
| `track_min_length` | 1 | Keep short tracks during QC; filter only after reviewing |

`track_anisotropy=True` uses calibrated spacing. An explicit numeric search radius is in pixels unless physical-units mode is enabled; in that mode use the corresponding `_um` controls.

## GUI walkthrough

1. **Load Data:** import the preset, then choose the file and project, identify the nuclear channel, and check XY/XZ/YZ views. Select the short time range and ROI without cutting off the cells being evaluated.
2. **Preprocess:** save raw channels. Inspect the extracted first and last frames. If using a real black reference, select it and confirm channel matching; if using a fixed offset, record that choice. Compare corrections against raw before enabling them for all frames.
3. **Segment:** select the source you actually produced, choose the nuclear model and **3D Flows**, and run the training subset. Inspect central, shallow, and deep slices. Correct merged or fragmented objects before tuning tracking.
4. **Features:** select the nuclear mask set and the matching image source and channels. Enable intensity and size/shape; leave texture off for this exercise. Save a CSV for inspection if desired, then Parquet for larger runs. Check that a known mask label has a corresponding feature row.
5. **Track:** select exactly that nuclear mask source and scene, enable anisotropy, and start with the preset's overlap/auto-radius settings. Inspect the elapsed acquisition time separately from frame index. Enable division handling for dividing samples; use segmentation evidence to judge candidate parent/daughter links.
6. **Visualize:** overlay masks and trajectories on raw signal. Follow several isolated and crowded cells from the first to last selected frame, including apparent losses, jumps, and divisions. Record each failure category before changing a setting.
7. **Pipeline:** save parameters and the selected file list. Choose `preprocess,segment,features,track` for the full run after the short sequence passes. Classification and plugins are separate exercises.

## CLI alternative

Use BFS from the same environment and source version as the GUI. In Bash, the backslashes below continue a command; in PowerShell, paste each command on one line.

```bash
bfs tune analyze /path/to/project/configs/processing_parameters.csv \
  --dataset-csv /path/to/project/paths_csv/file_list.csv \
  --stages preprocess,segment,features,track

bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track --gpu=True
```

Resolve reported errors first; read conditional warnings against the stages you enabled. The analyzer checks configuration and selected outputs, not biological accuracy. A successful exit must still be followed by the checklist below. After changing a completed stage, use a fresh output project, or rerun that stage **and every stage downstream of it** with `--force=True` (for example `--stages segment,features,track --force=True` after changing segmentation). `--force` clears checkpoints only for the stages named in `--stages`, so forcing the changed stage alone leaves the downstream checkpoints in place and a normal batch run resumes them — mixing new masks with stale features and tracks.

## Verification checklist

- [ ] Every selected scene/timepoint has the expected channel volume and a nonempty mask where cells are visible.
- [ ] Masks agree with raw nuclear boundaries in XY and XZ/YZ, including the deepest reviewed plane.
- [ ] The feature table preserves object/frame identity and contains finite positions and plausible volumes.
- [ ] Reviewed cells retain identity through the selected sequence; suspected jumps, merges, and splits are logged.
- [ ] Parent/daughter links correspond to visible divisions; short tracks remain available for inspection.
- [ ] Timepoint numbering and acquisition interval are documented before computing speeds or durations.
- [ ] Saved CSV, file list, model identity, BFS version, elapsed time, and annotated overlays accompany the training record.

Report errors as a fraction of the links or objects actually reviewed. Set an acceptance threshold for the experiment before scaling up; there is no universal track-coverage percentage that proves correctness.

## Common pitfalls

| Symptom | Check and correction |
|---|---|
| Empty masks | Verify selected input source/channel and model before lowering probability or size thresholds |
| Two nuclei form one object | Review segmentation; a larger tracking radius cannot separate a merged mask |
| Frequent identity swaps | Inspect crowded regions and radius/gap limits; reduce permissive linking after fixing masks |
| Motion appears too large in Z | Verify calibration and anisotropy on the actual reconstructed grid |
| Short tracks disappear | Restore `track_min_length=1` during QC and review filtering choices |
| Stage seems unchanged after editing | Check resume checkpoints and rerun only affected stages deliberately |
| Global drift dominates movement | Correct registration upstream with a documented method, then regenerate masks and tracking |

## Next steps

Add [mitotic classification](mitotic-classification.md) when phases are needed, or use [grid tuning](tune-grid-search.md) for a controlled segmentation comparison. Submit the saved configuration, reviewed subset, failure counts, and representative overlays through the training board. Completion means the checklist has been checked against your outputs.
