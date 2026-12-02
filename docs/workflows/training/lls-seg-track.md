---
modality: lattice light sheet
magnification: detection objective varies (typ. 25x or 40x)
dimensions: 3D + time
channels:
- H2B / SiR-DNA (nuclei)
- Optional second fluorescent channel
sample_type: live cells, often anisotropic in Z
expected_runtime: L
gpu_required: true
outcome: 'Segment nuclei in deskewed lattice-light-sheet volumes and track them across
  rapid timepoints with anisotropy-aware parameters.

  '
---

# Lattice light sheet — segmentation and tracking

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A complete workflow for **reconstructed, deskewed** LLS time series: calibrated volumes, 3D nuclear instance masks, a feature table, and trajectories with reviewed lineage links. The recipe starts after reconstruction; it does not deskew raw camera planes.

The training result includes a reconstruction/calibration record and overlays in three orthogonal views. These matter because a geometrically incorrect volume can still produce plausible-looking XY masks.

## Run the published example

The example dataset is `s3://production.files.allencell.org/064/a0d/912/7b0/14f/92b/740/036/c9d/e1d/66/20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399.czi`: a deskewed, isotropically resampled lattice light-sheet series of 300 timepoints every 5 min, 2 channels (LLS1_TL, LLS2_EGFP = H2B nuclei), 996 × 1000 × 2105 voxels at 0.145 µm. The recipe binds scene 0, timepoints 1–30. It is publicly readable: BFS reads it anonymously when no AWS credentials are set.

```bash
bfs recipes prepare lls-seg-track my-lls-seg-track
# first timepoints 1-30 of the one scene, to test the settings:
bfs batch my-lls-seg-track/configs/processing_parameters.csv my-lls-seg-track/paths_csv/file_list.csv \
  --output-dir my-lls-seg-track --stages preprocess,segment,features,track --gpu=True
# then the full example, all 300 timepoints of the same scene:
bfs batch my-lls-seg-track/configs/processing_parameters.csv my-lls-seg-track/paths_csv/file_list_full.csv \
  --output-dir my-lls-seg-track --stages preprocess,segment,features,track --gpu=True --force=True
```

`--force=True` on the full run is required: the features and track checkpoints are keyed on the file and scene, not the timepoint range, so without it those two stages report `SKIPPED (checkpointed)` and keep the 30-frame results. The test run wrote 66 GB of preprocessed images (both channels, 30 timepoints); the full list has ten times as many timepoints.

In the GUI, open `my-lls-seg-track` as the project; in the Claude window, ask to use recipe `lls-seg-track`. Expected results (validated 2026-10-29 on BFS2 2.38.0 with Cellpose 4.2.1.1 on two RTX PRO 5000 GPUs; about 40 minutes): 30 nuclear masks with 148–187 nuclei per frame (mean 165); `features/features.parquet` with 4,963 rows of GPU basic features; 393 tracks, 105 spanning all 30 frames, 65 with a recorded parent and 157 lasting two frames or fewer. Two settings travel with the recipe (the starter preset carries them too): ROI detection reads the nuclei channel (`seg_roi_source_channel_index=1`), because channel 0 of these files is empty and the default ROI covered nothing; and CellProfiler measurements are off (`feat_cp_enabled=False`, one GPU feature slot), because the measurement path cannot hold a 2-gigavoxel frame on a 48 GB GPU and runs several at once in host RAM. Enable `feat_cp_enabled` only on a cropped region or a smaller volume. The file metadata carries no acquisition interval; the 5 min cadence comes from the filename and is set as `frame_interval_min=5`.

That run tracked with the recipe's own settings (`track_method=overlap`, `track_search_radius=auto`, `track_min_length=1`), not the lattice tracking profile. `track_profile=auto` applies the profile only when BFS reads the instrument from the file header, and it does not read the header of an `s3://` input. The header of this CZI names `Lattice Lightsheet` as its microscope, so a run on a downloaded copy gets the lattice profile (see [Starter configuration](#starter-configuration)) and will not reproduce these counts; set `track_profile=none` before tracking a local copy to reproduce them.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe lls-seg-track
bfs examples dry-run bfs-examples --recipe lls-seg-track
```

The generated `bfs-examples/lls-seg-track/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four moving nuclei over five frames, with calibrated anisotropic Z sampling. The check requires four continuous tracks and correct intensity/volume measurements. These synthetic images are already Cartesian; they do not test microscope deskewing or reconstruction.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use a reconstructed 3D time series readable by BFS: a deskewed Zeiss CZI, which BFS reads directly (the published example is one), or OME-TIFF with explicit axes and sampling. Convert other reconstruction containers using your reconstruction software before importing; verify the conversion preserves scenes, channels, and acquisition times.

| Required information | How to verify |
|---|---|
| Reconstructed axis order | Check the importer and orthogonal previews |
| Output XY and Z sampling | Use reconstruction metadata, not camera-pixel or scan-step values |
| Nuclear channel and model | Inspect signal at several depths |
| Time interval and missing volumes | Compare metadata with the experiment log |
| Reconstruction operations | Record deskew, deconvolution, resampling, and registration |

LLS is not necessarily anisotropic. An isotropically resampled volume should use its actual equal voxel sizes, while an anisotropic volume needs its measured ratio. Start with a single scene and 5–10 consecutive volumes; use enough Z margin to keep reviewed cells inside the crop.

## Starter configuration

Download the [starter CSV](configs/lls-seg-track.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001_reconstructed.ome.tif` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

The preset uses `seg_nuclei_method=3d_flows`, `seg_nuclei_min_size=100`, overlap tracking (`track_method=overlap`; `hybrid` and `hungarian` are older names for the same matcher), an automatic search radius, and one gap frame. These are starting settings to evaluate, not microscope calibration. There is no tuple-valued `seg_diameter` or numeric `track_anisotropy` multiplier in this recipe.

Keep `anisotropy_ratio` blank until metadata is verified or explicitly enter Z/XY from the **reconstructed** grid. BFS can derive it from positive voxel sizes. Start with `track_min_length=1` so failed links remain visible.

**Lattice tracking profile.** The preset leaves `track_profile=auto`. When BFS reads a local Zeiss Lattice Lightsheet file (CZI `Microscope = Lattice Lightsheet` or `AcquisitionMode = LatticeLightsheet`, also carried into stitched OME-TIFFs) or the project sets `dataset_modality=lattice_lightsheet`, setting up tracking applies the **lattice** profile, the Figure 5 lattice settings, to every tracking setting still at its default: a 9.5 µm search radius in physical units, 1.8x jump, 10 µm Z step, minimum overlap 0.05, size weight 0.5, distance weight 0.03, gap closing over 6 frames, `track_min_length=3`, maximum gap fraction 0.2, fragment rejoin, merge split, continuation merge, division recovery and parquet output. The preset's `track_min_length=1`, automatic radius and CSV output are registry defaults, so the profile replaces them; `track_gap_frames=1` is kept. `bfs batch` prints the settings it applied. Untick **Use the lattice tracking profile** on the Track page (`track_profile=none`) to keep the preset's tracking values. BFS does not read the header of an `s3://` input, so a project reading its data from S3 is not detected and keeps them.

## GUI walkthrough

1. **Load Data:** import the preset into a new project, load the reconstructed stack, and verify channel, time, and scene axes. A single timepoint with an unexpectedly huge Z count may indicate incorrect dimension interpretation.
2. **Load Data preview:** compare XY, XZ, and YZ cell shape and an identifiable landmark with the reconstruction viewer. Correct the input conversion if axes, orientation, or physical scale differ.
3. **Preprocess:** extract raw channels first. Do not apply deconvolution or denoising again simply because it is available. If testing additional denoising, keep an unmodified branch of the data and review boundary changes.
4. **Segment:** select the extracted/reviewed image source and the nuclear channel, use **3D Flows**, and run one representative volume before the sequence. Inspect touching nuclei and dim cells near both Z boundaries. Then run the selected sequence with those settings.
5. **Features:** select the same masks and measured fluorescence channels; enable intensity and size/shape measurements. Check positions and calibrated volume against identifiable objects. Save the output path.
6. **Track:** choose the same scene and mask source. Start with overlap linking, auto radius, anisotropy enabled, and one gap frame, or with the lattice tracking profile when BFS applies it to your lattice data (see Starter configuration). Compare proposed links to observed motion over the actual frame interval. Inspect divisions and any abrupt changes near gaps.
7. **Visualize:** inspect trajectories in 3D and review the first/last volume and a crowded interval. Cells entering or leaving the image should not be relinked to unrelated neighbors.
8. **Pipeline:** save the effective configuration and file list, then execute `preprocess,segment,features,track` on the full scene only after the subset passes.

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

- [ ] The reconstruction viewer and BFS show the same axis order, dimensions, sampling, and timepoint count.
- [ ] Output covers all selected volumes with no accidental repeated or omitted timepoints.
- [ ] Nuclear boundaries are acceptable in XY, XZ, and YZ; dim and crowded regions are included in the review.
- [ ] Feature positions and volumes use the reconstructed calibration.
- [ ] Reviewed tracks retain identity, gaps correspond to missing detections, and divisions have visible evidence.
- [ ] Border exits are distinguished from segmentation failures and true divisions.
- [ ] Reconstruction settings, effective CSV, file list, model version, runtime, and reviewed overlays are saved.

If reconstruction, resampling, or preprocessing settings change, rerun `preprocess` as well and regenerate the dependent masks, features, and tracks: the preprocessed images are themselves derived from the reconstruction, so reusing them puts the new masks on the old grid. If only calibration metadata changes, confirm the image grid and preprocessed sources are unchanged before reusing them. Do not combine results generated on different grids.

## Common pitfalls

| Symptom | Action |
|---|---|
| Slanted or stretched cells in orthogonal views | Verify deskew and axis interpretation before changing segmentation |
| Excessive Z linking | Correct reconstructed spacing and review the Z-motion limit |
| Flickering object count after deconvolution | Review reconstruction artifacts and compare raw/reconstructed signal |
| Long gap links cross unrelated cells | Reduce gap allowance/radius and inspect the intermediate volumes |
| GPU memory exhaustion | Reduce the training ROI, concurrency, or supported tiling settings; retain reviewed cell boundaries |
| Unsupported container | Export a supported multidimensional format and validate metadata after conversion |

## Next steps

Use [mitotic classification](mitotic-classification.md) for phase labels or the [spinning-disk tracking exercise](40x-spinning-disk-seg-track.md) for more tracking QC detail. Keep the reconstruction record with the training submission so another workstation can reproduce the geometry.
