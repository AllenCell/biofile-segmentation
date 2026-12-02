---
modality: 3D fluorescence (confocal / lightsheet)
magnification: 20x–40x
dimensions: 3D (optionally 3D + time)
channels:
  - H2B tagged channel (nuclei)
  - Optional CAAX membrane or Cyto-FP cytoplasm channel 
  - Protein tagged channel
sample_type: 3D spheroids and organoids — hollow shell with optional lumen
expected_runtime: M
gpu_required: true
outcome: |
  Per-spheroid wall-thickness metrics (mean / std / min / max), shell vs lumen
  volumes, principal-axis diameters, and per-cell monolayer-vs-multilayer
  classification — exported as a CSV alongside an OME-Zarr volume copied to a
  VAST network share for downstream analysis.
---

# 3D spheroid thickness pipeline with VAST export

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/training/3d-spheroid-thickness-pipeline.html) · [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/3d-spheroid-thickness-pipeline/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A full pipeline for 3D spheroid and organoid imaging: segment nuclei and cell compartments, extract nuclei and cell features, run the [`spheroid_thickness_metrics`](../../plugins/spheroid_thickness_metrics.md) postprocess plugin to compute shell-vs-lumen geometry and per-cell monolayer/multilayer classification, then convert the volume to OME-Zarr and copy the result to a VAST network share for downstream analysis.

## Narrated walkthrough

<video controls preload="metadata" width="960" style="max-width:100%;height:auto;border-radius:8px" poster="assets/3d-spheroid-thickness-pipeline/1.png">
  <source src="assets/3d-spheroid-thickness-pipeline/3d-spheroid-thickness-pipeline_narrated.mp4" type="video/mp4">
  Your browser can't play embedded video — <a href="assets/3d-spheroid-thickness-pipeline/3d-spheroid-thickness-pipeline_narrated.mp4">download the MP4</a>.
</video>

An 8-minute voice-over walkthrough of this recipe in the BFS2 GUI, page by page, calling out only the settings this recipe changes from a fresh install. Prefer to skim? The annotated screenshots for every step are inlined below.

## What this recipe gives you

- A per-spheroid metrics CSV (`<scene>_spheroid_metrics.csv`) with the columns documented in the [spheroid_thickness_metrics column reference](../../plugins/spheroid_thickness_metrics.md): solid / lumen / shell volumes, equivalent-sphere diameters, principal-axis diameters, and surface-normal thickness statistics.
- A 3D classification volume (`<scene>_classification.tif`) labelling exterior (1), lumen (2) and shell (3..n) so a reviewer can drop the result straight into napari and validate the geometry.
- A per-colony `frac_both` fraction of classified cells touching both apical and basal interfaces, plus per-cell interface classifications when enabled. Interpret these with the actual contact definitions and reviewed cell masks; there is no universal fraction cutoff for monolayering.
- An OME-Zarr export of the preprocessed volume copied to your VAST share, with a manifest YAML alongside it for provenance.

## Run the published example

The example dataset is `s3://production.files.allencell.org/643/9cb/7ac/168/b52/9f8/64e/c91/a26/bb3/f9/3500008161_20251118_Nikon1_25.23_40.6.nd2`: a 25-scene lumenoid plate with one timepoint per scene, 4 channels (488 = CAAX membrane, 640 = H2B nuclei, Dummy, TL), 305 × 2048 × 2048 voxels at 0.1625 × 0.1625 × 0.5 µm. The recipe binds scene 0 and runs every stage of this guide: cells on the 488 channel and nuclei on 640 with `3d_flows`, features, the **Spheroid Thickness Metrics** plugin, then a local OME-Zarr export with manifests (`post_network_base` is blank; set your VAST path to copy it out). It is publicly readable: BFS reads it anonymously when no AWS credentials are set.

```bash
bfs recipes prepare 3d-spheroid-thickness-pipeline my-3d-spheroid-thickness-pipeline
# first one scene, to test the settings:
bfs batch my-3d-spheroid-thickness-pipeline/configs/processing_parameters.csv my-3d-spheroid-thickness-pipeline/paths_csv/file_list.csv \
  --output-dir my-3d-spheroid-thickness-pipeline --stages preprocess,segment,features,plugins,postprocess --gpu=True
# then the full example, all 25 scenes:
bfs batch my-3d-spheroid-thickness-pipeline/configs/processing_parameters.csv my-3d-spheroid-thickness-pipeline/paths_csv/file_list_full.csv \
  --output-dir my-3d-spheroid-thickness-pipeline --stages preprocess,segment,features,plugins,postprocess --gpu=True
```

In the GUI, open `my-3d-spheroid-thickness-pipeline` as the project; in the Claude window, ask to use recipe `3d-spheroid-thickness-pipeline`. Expected results (validated 2026-10-29 on BFS2 2.38.0 with Cellpose 4.2.1.1 on two RTX PRO 5000 GPUs; about 11 minutes): a cell mask with 325 cells and a nuclear mask with about 340 nuclei under `segmented/Raw_3d_flows/`; `plugin_output/spheroid_thickness/tables/spheroid_metrics_all.csv` with one colony of 307 classified cells, outer equivalent diameter 104 µm, filled-solid volume 5.97 × 10⁵ µm³ and `frac_basal_only` 0.95; the classification volume under `labels/classification/`; the OME-Zarr stores under `ZarrOut/`; and five YAML manifests under `manifests/`. Read the lumen columns with care on this scene: the plugin finds the lumen by hole-filling the cell mask, and this spheroid's cell layer is not closed in the mask (hole-filling finds no cavity even after a 1–2 µm morphological closing), so `lumen_fraction` is 0.0005 and the thickness and interface fractions describe a filled solid rather than a shell around a lumen. Pick a scene whose shell is closed, or a filled tissue mask, when the lumen geometry is the result you need; the per-cell and outer-geometry columns do not depend on it.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe 3d-spheroid-thickness-pipeline
bfs examples dry-run bfs-examples --recipe 3d-spheroid-thickness-pipeline
```

The generated `bfs-examples/3d-spheroid-thickness-pipeline/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

A closed synthetic shell with an inner radius of 6 µm and an outer radius of 9.5 µm. The check measures shell/lumen geometry, requires the shell volume to match the reference voxels, and checks mean wall thickness within one Z voxel of 3.5 µm. It also exports OME-Zarr, reopens the result and compares all four channels and physical spacing with the original extracted images.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2, CZI, or OME-TIFF |
| Voxel size | Read and verify acquisition metadata; the illustrated 40x example uses 0.1625 µm XY, but other acquisitions differ |
| Channels | Nuclear marker plus a signal/model that supports filled cell or tissue masks for shell geometry |
| Sample geometry | Closed 3D shell with optional lumen (organoid, spheroid, cyst) |
| Mounting | Z-range must capture the full polar extent of the sphere |

## Starter configuration

Import the [starter CSV](configs/3d-spheroid-thickness-pipeline.csv) into a new project **before Load Data**, then assign real channels and verify voxel sizes. The preset enables nuclei and cell segmentation with `3d_flows`, selects **Spheroid Thickness Metrics** using `plugin_selected`, and uses correctly namespaced `plugin_spheroid_thickness_metrics_*` settings.

The starter saves raw volumes and leaves correction stages off until their inputs have been checked. The illustrated walkthrough below adds the black-reference, attenuation, and denoising chain used for its example. Save those choices in your project's effective CSV before running the CLI. Its screenshots document one acquisition and software revision; tab layout, resource counts, and numerical settings may differ on your workstation.

Choose the actual filled cell/tissue label source in Plugins, confirm `spacing` in Z,Y,X micrometers, and inspect how the plugin groups cells into colony shells. A nuclear-only mask is not a substitute for a tissue shell. `theta_bins=181` and `phi_bins=360` are an angular-map starting resolution, not physical calibration.

Leave `post_network_base` blank for a local export. For VAST, enter your existing writable destination in Postprocess and save it in the CSV. The preset does not contain a sample network address. Save the complete project parameters to `/path/to/project/configs/processing_parameters.csv` and the selected file list to `/path/to/project/paths_csv/file_list.csv`.

## GUI walkthrough

The screenshots and values in this walkthrough come from the illustrated acquisition, not from the shipped recipe. A project made by `bfs recipes prepare 3d-spheroid-thickness-pipeline` already holds the validated settings, which differ from them. In the shipped settings, black-reference, attenuation and denoising correction are off, and so is the Load Data crop. Both compartments segment `Raw (no preprocessing)`. Nuclei and cell minimum size are both 100 voxels, and the cell probability threshold is 0.0 for both. 3D flow smoothing is 1.0 (XY and Z) for nuclei and 0 for cells. There is no anisotropy override. CellProfiler measures intensity and size/shape, with Haralick texture and neighbors off. Keep these values when you run the published example, and use the walkthrough to find the pages and controls.

1. **Set Project Root Path** — point at the project directory; import the bundled CSV explicitly, then save the effective parameters to `configs/processing_parameters.csv`. Enter the name of the project root which will be the output path for the BFS processing steps.
**Load Data** — pick a spheroid file path from the list of files that need to be processed, copy the path to the black reference image into the path widget below the input path, set voxel sizes (auto-detected from ND2, CZI, OME-ZARR, and OME-TIFF when metadata tags are present; override `voxel_xy_um` / `voxel_z_um` if metadata is missing), and set the nuclear and/or cell wavelength channels. Also set the timepoint range and channels to process. Check Enable 3D Bounding Box Cropping. Set Crop % to 115 and Min Component Size to 30. Set ROI Detection Channel to the cell channel and Z Detection Channel to both the cell and nuclei channels. Check Use Specific Timepoint and set it to the last timepoint to determine the 3D bounding box crop regions from that frame. Click Calculate All Scenes; once it finishes click Save & Mark Complete. Also click the Save CSV button so the file list (now including the detected 3D bounding box crop region per scene) is written out.

   ![Load Data page — 25 scenes calculated, 488/640 channels selected, 3D bounding box cropping enabled, spheroid preview rendered](assets/3d-spheroid-thickness-pipeline/1.png)

2. **Preprocess** — apply black-reference subtraction, z-attenuation correction, and Cellpose 3 denoising. Leave Save Raw TIFFs, Skip if exists, and Debug Mode checked at the top of the page. Configure the Black Reference, Z-Attenuation, Denoise, and Performance controls relevant to this fluorescence example. Configure each in order, then click Save Parameters at the bottom.

**Black Reference tab.** Check Enable Black Reference Correction and set Correction Mode = Image Subtraction (`blackref_enabled = True`). Under Channels to Correct check only the fluorescence channels (488 and 640 here; leave Dummy and TL unchecked). The Black Reference path itself comes from the Load Data page — the panel links back there if it isn't set. Check Save BR Projections (QC) so you get diagnostic projections per scene.

![Preprocess → Black Reference tab — Image Subtraction mode, 488 and 640 selected for correction](assets/3d-spheroid-thickness-pipeline/2a.png)

**Z-Attenuation tab.** Check Enable Z-Attenuation Correction. Set Input Source = Black Ref Subtracted so it consumes the previous step's output (`auto` also works if the chain is well-defined). Channels to Correct: the fluorescence channels (488, 640). Under Z-Axis Correction set Z Model = `exp`, Z Boost Min Auto = `fit_start`, Z Fit Auto = `max_hi`, Target Percentile = 99.00. Under Time-Axis Correction (Photobleaching) set Time Model = `auto`, Max Gain = 50.00, Time Window = 7, and check Boost Only (no attenuation). In Advanced Settings keep Apply Gain Correction, Boost Only Z, and Boost Only Time checked; leave Z Chunk Size = 32, XY Stride = 16, and Fast Prepass on. Under Diagnostics & Output keep Save Diagnostic Plots, Save Time Fit Data, Save Z Fit Data, and Use GPU all checked.

![Preprocess → Z-Attenuation tab — exp model, target percentile 99, max gain 50, photobleaching boost-only mode](assets/3d-spheroid-thickness-pipeline/2b.png)

**Denoise tab.** Check Enable Denoising. Set Denoise Model = `denoise_cyto3`, Rescaling Method = Dynamic Rescaling, and Input Source = Black Ref + Attenuation (consumes the z-attenuation output). Channels to Denoise: the fluorescence channels (488, 640). Leave the Advanced Denoise Settings and Cellpose 3 Environment sections at defaults unless you have a specialized denoise model.

![Preprocess → Denoise tab — Cellpose 3 denoise_cyto3 model, Dynamic Rescaling, consumes Black Ref + Attenuation](assets/3d-spheroid-thickness-pipeline/2c.png)

**Performance tab.** Under Thread Pools set I/O Workers in the 8–16 range, CPU Workers = 16, GPU Workers = 8 (slider range 1–64). Under Multi-GPU Scheduler select only available GPUs. Start with one slot per device and a small ROI, then increase concurrency after observing memory use; leave Auto-Tune GPU Slots checked. The screenshot shows the original workstation, not required capacity. Under Stage Parallelism set Parallel Scenes to 1–4. Click Save Parameters to persist the widget settings to the parameter CSV.

![Preprocess → Performance tab — I/O 16 workers, CPU 16, GPU 8, 2 GPU devices × 8 slots, 4 parallel scenes](assets/3d-spheroid-thickness-pipeline/2d.png)

3. **Segment** — segment nuclei and cell compartments with Cellpose. Leave Debug Mode and Skip if Exists checked at the top of the page. Use the Input & Model, ROI Detection, Preprocessing, and Performance controls shown in this example.

**Input & Model tab.** Set both Nuclei Input Source and Cell Input Source to the same preprocess output — typically `Black Ref + Attenuation + Denoised` when all three preprocess stages are enabled; the Load Data 3D bounding box crop is honored automatically via the `*_Crop` folders. Check Run nuclei segmentation and Run cell segmentation.

*Model selection.* Set Nuclei Model and Cell Model — point at your fine-tuned models if you have them under `models/cellpose/nuclei` and `models/cellpose/cell`, otherwise the default built-in Cellpose 4 `cpsam` (shown as `(built-in nuclei: cpsam)` / `(built-in cell: cpsam)`) is a sensible starting point. Set Nuclei Segmentation Method and Cell Segmentation Method to `3d_flows` for both compartments.

*Nuclei Cellpose parameters.* Set Nuclei Flow Threshold = 0.0, Nuclei Cell Probability Threshold = 0.0, Nuclei Flow 3D Smooth Z = 2.0, Nuclei Flow 3D Smooth XY = 0.0, Nuclei Min Size (voxels) = 1000, Nuclei Stitch Threshold = 0, Nuclei niter = 0, and check Nuclei Cellpose Normalize.

*Cell Cellpose parameters.* Set Cell Flow Threshold = 0.0, Cell Probability Threshold = -3.0, Cell Flow 3D Smooth Z = 2.0, Cell Flow 3D Smooth XY = 0.0, Cell Min Size (voxels) = 2000, Cell Stitch Threshold = 0, Cell niter = 0, and check Cell Cellpose Normalize.

*Mask harmonization.* In Nuclei/Cell Mask Harmonization leave Object ID Alignment at "Relabel cells by nuclei (default)", Nuclei Boundary Handling at "No boundary adjustment", and Ensure Sequential Labels checked; leave Load from Saved Masks (Skip Cellpose) and Keep Unmatched Cells unchecked.

*Disconnected fragment fixing.* Leave both "Fix before harmonization" and "Fix after harmonization" unchecked for typical spheroid acquisitions — bump them on with Fragment max % = 10 only if QC overlays show fragmented cells from Cellpose flow artifacts.

*Shared settings (anisotropy, workers, batch size).* The Anisotropy Ratio (Z/XY) field is read-only and auto-detected from the file (3.077 here); check Override anisotropy and set Explicit Anisotropy Value = 1.0 — Cellpose otherwise generates synthetic Z slices whenever anisotropy > 1, which slows processing for minimal downstream segmentation benefit. Set Parallel Workers = 1, Batch Size = 32, and Downsample Factor = 2; leave ROI Detection and GPU ROI Detection checked. The UI flags potential double-cropping because Load Data 3D bbox cropping is already on, but the per-timepoint ROI detected here is meaningfully tighter than the static Load Data bbox and worth keeping. Leave Merged Nuclei Detection unchecked.

![Segment → Input & Model tab — both compartments use cpsam + 3d_flows, mask harmonization defaults, anisotropy overridden to 1.0](assets/3d-spheroid-thickness-pipeline/3a.png)

**ROI Detection tab.** Set ROI Detection Channel to the cell channel (`C0: 488` in this dataset), ROI Threshold Method = `robust`, Top Z Include Margin = 5, ROI Viz Every N = 10, ROI Timeout (s) = 300, ROI Padding (z,y,x) = `5,8,8`, ROI Min Size = 1000, ROI Percentile Value = 85.00 (works well for AICS193; for other lines start at 80–90% and adjust based on the ROI overlay), and check Skip ROI if Slow. Check Save ROI Visualization while you are tuning the ROI bounding box crop; uncheck it once stable.

![Segment → ROI Detection tab — channel C0:488, robust threshold, padding 5,8,8, percentile 85](assets/3d-spheroid-thickness-pipeline/3b.png)

**Preprocessing tab.** For both Nuclei Preprocessing (3D Flows) and Cell Preprocessing (3D Flows) set Contrast Stretch Method = Percentile Stretch, Percentile Low = 1.00, Percentile High = 99.00, check Norm 3D, leave Auto Noise Floor and Invert unchecked, and leave Smooth Radius, Sharpen Radius, Tile Norm Blocksize, and Tile Norm Smooth 3D at 0.

![Segment → Preprocessing tab — Percentile Stretch 1.00/99.00 with Norm 3D for both nuclei and cell compartments](assets/3d-spheroid-thickness-pipeline/3c.png)

**Performance tab.** Check Use GPU for Segmentation, select 1 or 2 GPU devices (both GPU 0 and GPU 1 on dual-GPU workstations), set GPU Slots Per Device = 2, and check all tuning options below: Auto-Tune GPU Slots, Use BFloat16 Model Weights, Use TensorRT Optimization, Compile Model (`torch.compile`), and Generate Performance Report. Set Resize Method = `nearest` and I/O Max Workers = 4. Check Save 3D Masks and Async Write; leave Save Individual Slices unchecked. Click Save Parameters. Then run on a single timepoint and a few scenes (set the Load Data timepoint range to one frame, click Save & Mark Complete, then Save & Run Segmentation) to verify segmentation quality before scaling to the full dataset.

![Segment → Performance tab — 2 GPU devices, 2 slots each, BFloat16 + TensorRT + torch.compile all enabled](assets/3d-spheroid-thickness-pipeline/3d.png)

4. **Features** — extract per-object metrics from the segmentation masks. The page shows a warning until segmentation has run; click **Scan Project for Existing Data** if you already have masks from a prior run. The page has five tabs: Measurements, Channels, Timepoint Range, Output Settings, Performance.

**Measurements tab.** Check Enable GPU Basic Measurements and accept the defaults (Intensity Statistics: `voxels`, `int_mean`, `int_std`; Position Metrics: `centroid`, `bbox`). Check Enable CellProfiler Measurements and Use GPU Acceleration (CuPy).

*CellProfiler measurement categories.* Under Intensity Measurements check Intensity Statistics (leave Radial Distribution off). Under Size & Shape Measurements check Size & Shape (leave Zernike Moments, Feret Diameter, and Radial Zernikes off). Under Texture Measurements check Haralick Texture (GLCM) (leave Granularity Spectrum off).

*Neighbors & spatial measurements.* Check Neighbors (Touching), set Neighbor Detection Mask = Cell and Neighbor Distance Method = Adjacent (touching); leave Object Overlap off.

*Colocalization metrics.* Leave all colocalization metrics (Pearson, Manders M1/M2, Costes, RWC) unchecked unless you specifically need cross-channel correlation.

*Advanced CP parameters.* Set Texture Scales (comma-separated) = `3`, Gray Levels = 256, and check both Calculate Advanced Moments and Include cp_measure New Features.

![Features → Measurements tab — GPU basic measures + CellProfiler intensity/shape/Haralick/neighbors; advanced CP texture scales=3, gray levels=256](assets/3d-spheroid-thickness-pipeline/4a.png)

**Channels tab.** Set Feature Extraction Input Source to one of the preprocessing outputs (typically `Black Ref + Attenuation + Denoised`). If you select multiple feature extraction input sources they save out as separate feature tables — useful for comparing the effect of denoising vs. raw input on downstream metrics. Set Segmentation Masks to Measure to both the nuclei masks and cell masks produced in Segment. Set Channel Selection to the two fluorescence channels (488 and 640). Uncheck Normalize per Channel.

![Features → Channels tab — input source set, both nuclei and cell masks selected, 488/640 channels checked, normalize-per-channel off](assets/3d-spheroid-thickness-pipeline/4b.png)

**Timepoint Range tab.** Only appears for timelapse data; set the range you want features computed over.

![Features → Timepoint Range tab — single-timepoint dataset, no range selection needed](assets/3d-spheroid-thickness-pipeline/4c.png)

**Output Settings tab.** Choose CSV initially so you can spot-check the features in Excel for a new dataset type; switch to Parquet for the full production run.

![Features → Output Settings tab — output format, multi-compartment output options, physical calibration](assets/3d-spheroid-thickness-pipeline/4d.png)

**Performance tab.** Set GPU Devices to the number of GPUs available on the workstation; the remaining settings can stay at defaults.

![Features → Performance tab — GPU 0 + GPU 1, 2 slots per device, batch size 10000, 4 I/O workers, 8 compute workers](assets/3d-spheroid-thickness-pipeline/4e.png)

5. **Classify** — omit this stage unless using a validated classifier. To include it, select the actual `cls_model_file` and matching features in Classify, save the settings, and include `classify` in the selected pipeline stages.
6. **Track** — omit this stage for single-timepoint acquisitions. For 3D + time, configure Track and include `track` in the selected stages; consult the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md) for tracking parameters.
7. **Plugins** — select **Spheroid Thickness Metrics** and explicitly choose the reviewed cell/tissue label file or directory. Confirm the auto-detected voxel spacing in the plugin sidebar matches your file. Leave the angular-bin defaults unless your samples need very high curvature resolution.

   ![Plugins page — spheroid_thickness enabled with voxel-aware geometry settings, theta/phi bins, advanced binning options](assets/3d-spheroid-thickness-pipeline/7.png)

8. **Postprocess** — set `post_network_base` to your VAST UNC (e.g. `\\vast.example.com\share\zarr_outputs`). The postprocess stage runs OME-Zarr conversion locally, then `copy_to_network()` mirrors the result to the share with a manifest YAML.

   ![Postprocess page — OME-Zarr conversion settings + Network Copy & Manifest Generation panel with VAST destination path](assets/3d-spheroid-thickness-pipeline/8.png)

9. **Save Parameters** and run the rest of the dataset via `bfs batch`.

## CLI alternative

Use the saved **project** CSV after configuring the full source chain, label input, export targets, and optional network destination:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,plugins,postprocess --gpu=True
```

`bfs batch` reads `post_network_base` from the CSV; it does not accept a `--network-base` flag. For a local-only run, leave that CSV value blank. Inspect the local export before copying a large project to a share. In PowerShell, paste the command on one line instead of using Bash continuation characters.

## Verification checklist

- [ ] Selected scenes/timepoints, crop bounds, channels, and voxel sizes match the acquisition. The full shell lies inside the analyzed volume.
- [ ] Nuclei and filled cell masks are reviewed separately in XY, XZ, and YZ; neither compartment is silently skipped.
- [ ] The plugin reads the intended cell/tissue source and its manifest identifies the actual inputs and spacing.
- [ ] Metrics exist under `plugin_output/spheroid_thickness/tables/spheroid_metrics/` (including scene subfolders), with nonzero volume for valid colonies.
- [ ] `lumen_fraction` and thickness are checked against visible cavities. A missing lumen or excluded colony is investigated instead of being assigned an arbitrary acceptable range.
- [ ] Classification TIFFs under `plugin_output/spheroid_thickness/labels/classification/` align with raw images: 1 exterior, 2 lumen, and 3+ colony shells when those regions exist.
- [ ] Per-cell interface classifications and aggregate `frac_both` are inspected against visible apical/basal contacts when enabled.
- [ ] The local `ZarrOut/` export (or configured output directory) reopens with matching scale and layers. If network copy is enabled, verify the destination and generated manifest reported by Postprocess.
- [ ] Effective CSV, selected file list, model identity, plugin settings, reviewed overlays, and export location are saved with the training record.

## Common pitfalls

| Symptom | Check and correction |
|---|---|
| No lumen detected | Inspect open/cropped shells, true solid colonies, and cell-mask continuity before changing plugin hole/gap controls |
| Thickness looks plausible but scale is wrong | Recheck XY/Z metadata and the plugin's Z,Y,X spacing |
| Nuclear-only masks were analyzed | Select filled cell/tissue labels and rerun; nuclei do not define the shell |
| Missing/fragmented shell | Review model and cell boundaries; increasing minimum object size only removes objects |
| Network share unavailable | Verify the runner can access it or leave `post_network_base` blank for local export |
| OOM with screenshot settings | Reduce concurrency and validate the ROI; the screenshot's workstation capacity is not a prerequisite |
| Plugin changes seem ignored | Save plugin settings and deliberately rerun the completed plugin stage, preserving prior results |

## Next steps

- See the [`spheroid_thickness_metrics` column reference](../../plugins/spheroid_thickness_metrics.md) for the full output schema, including the surface-normal thickness statistics not summarised here.
- Authoring a custom postprocess plugin is documented in the [Plugin System](../../PLUGINS.md) guide.
- For an alternative live-cell tracking flow without the spheroid plugin, see the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md).
