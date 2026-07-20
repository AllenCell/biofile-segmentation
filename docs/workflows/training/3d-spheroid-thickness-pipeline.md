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

- A per-spheroid metrics CSV (`<scene>_spheroid_metrics.csv`) with the ~40 columns documented in the [spheroid_thickness_metrics column reference](../../plugins/spheroid_thickness_metrics.md): solid / lumen / shell volumes, equivalent-sphere diameters, principal-axis diameters, and surface-normal thickness statistics.
- A 3D classification volume (`<scene>_classification.tif`) labelling exterior (1), lumen (2) and shell (3..n) so a reviewer can drop the result straight into napari and validate the geometry.
- A per-cell `frac_both` metric distinguishing monolayer cells (touching a single bounding surface) from multilayer cells (between two surfaces) — useful for characterising shell maturation across timepoints.
- An OME-Zarr export of the preprocessed volume copied to your VAST share, with a manifest YAML alongside it for provenance.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2, CZI, or OME-TIFF |
| Voxel size | 0.1625 µm XY (40x WI) × 0.5-1.0 µm Z typical (auto-detected from ND2,CZI, or OME metadata) |
| Channels | At least one nuclear marker; membrane / protein channels optional |
| Sample geometry | Closed 3D shell with optional lumen (organoid, spheroid, cyst) |
| Mounting | Z-range must capture the full polar extent of the sphere |

## Starter configuration

`configs/3d-spheroid-thickness-pipeline.csv` enables:

- `pp_plugins = spheroid_thickness` and the plugin's tuned defaults (`theta_bins = 181`, `phi_bins = 360`, `min_cell_contact_voxels = 3`).
- `seg_diameter = 28` — typical for 40x spinning-disk; bump to 18–22 for 20x air.
- `seg_min_size = 150` — lifts background out of the shell once the nuclei are dense.
- `post_network_base = \\vast.example.com\share\zarr_outputs` — the VAST UNC the postprocess stage copies the OME-Zarr to. Replace with your share, or leave blank to skip the network copy.

Open the CSV in a spreadsheet to tune `theta_bins` / `phi_bins` for higher angular resolution (cost: longer runtime and larger PNG outputs), or `min_cell_contact_voxels` to change how aggressive the monolayer / multilayer classifier is.

## GUI walkthrough

1. **Set Project Root Path** — point at the project directory; the GUI seeds `configs/processing_parameters.csv` from the bundled CSV. Enter the name of the project root which will be the output path for the BFS processing steps.
**Load Data** — pick a spheroid file path from the list of files that need to be processed, copy the path to the black reference image into the path widget below the input path, set voxel sizes (auto-detected from ND2, CZI, OME-ZARR, and OME-TIFF when metadata tags are present; override `voxel_xy_um` / `voxel_z_um` if metadata is missing), and set the nuclear and/or cell wavelength channels. Also set the timepoint range and channels to process. Check Enable 3D Bounding Box Cropping. Set Crop % to 115 and Min Component Size to 30. Set ROI Detection Channel to the cell channel and Z Detection Channel to both the cell and nuclei channels. Check Use Specific Timepoint and set it to the last timepoint to determine the 3D bounding box crop regions from that frame. Click Calculate All Scenes; once it finishes click Save & Mark Complete. Also click the Save CSV button so the file list (now including the detected 3D bounding box crop region per scene) is written out.

   ![Load Data page — 25 scenes calculated, 488/640 channels selected, 3D bounding box cropping enabled, spheroid preview rendered](assets/3d-spheroid-thickness-pipeline/1.png)

2. **Preprocess** — apply black-reference subtraction, z-attenuation correction, and Cellpose 3 denoising. Leave Save Raw TIFFs, Skip if exists, and Debug Mode checked at the top of the page. The page has four tabs: Black Reference, Z-Attenuation, Denoise, Performance. Configure each in order, then click Save Parameters at the bottom.

**Black Reference tab.** Check Enable Black Reference Correction and set Correction Mode = Image Subtraction (`blackref_enabled = True`). Under Channels to Correct check only the fluorescence channels (488 and 640 here; leave Dummy and TL unchecked). The Black Reference path itself comes from the Load Data page — the panel links back there if it isn't set. Check Save BR Projections (QC) so you get diagnostic projections per scene.

![Preprocess → Black Reference tab — Image Subtraction mode, 488 and 640 selected for correction](assets/3d-spheroid-thickness-pipeline/2a.png)

**Z-Attenuation tab.** Check Enable Z-Attenuation Correction. Set Input Source = Black Ref Subtracted so it consumes the previous step's output (`auto` also works if the chain is well-defined). Channels to Correct: the fluorescence channels (488, 640). Under Z-Axis Correction set Z Model = `exp`, Z Boost Min Auto = `fit_start`, Z Fit Auto = `max_hi`, Target Percentile = 99.00. Under Time-Axis Correction (Photobleaching) set Time Model = `auto`, Max Gain = 50.00, Time Window = 7, and check Boost Only (no attenuation). In Advanced Settings keep Apply Gain Correction, Boost Only Z, and Boost Only Time checked; leave Z Chunk Size = 32, XY Stride = 16, and Fast Prepass on. Under Diagnostics & Output keep Save Diagnostic Plots, Save Time Fit Data, Save Z Fit Data, and Use GPU all checked.

![Preprocess → Z-Attenuation tab — exp model, target percentile 99, max gain 50, photobleaching boost-only mode](assets/3d-spheroid-thickness-pipeline/2b.png)

**Denoise tab.** Check Enable Denoising. Set Denoise Model = `denoise_cyto3`, Rescaling Method = Dynamic Rescaling, and Input Source = Black Ref + Attenuation (consumes the z-attenuation output). Channels to Denoise: the fluorescence channels (488, 640). Leave the Advanced Denoise Settings and Cellpose 3 Environment sections at defaults unless you have a specialized denoise model.

![Preprocess → Denoise tab — Cellpose 3 denoise_cyto3 model, Dynamic Rescaling, consumes Black Ref + Attenuation](assets/3d-spheroid-thickness-pipeline/2c.png)

**Performance tab.** Under Thread Pools set I/O Workers in the 8–16 range, CPU Workers = 16, GPU Workers = 8 (slider range 1–64). Under Multi-GPU Scheduler select the available GPUs (GPU 0 and GPU 1 on dual-GPU workstations) and set GPU Slots Per Device to 7–8 depending on stack size and workstation resources; leave Auto-Tune GPU Slots checked. Under Stage Parallelism set Parallel Scenes to 1–4. Click Save Parameters to persist the widget settings to the parameter CSV.

![Preprocess → Performance tab — I/O 16 workers, CPU 16, GPU 8, 2 GPU devices × 8 slots, 4 parallel scenes](assets/3d-spheroid-thickness-pipeline/2d.png)

3. **Segment** — segment nuclei and cell compartments with Cellpose. Leave Debug Mode and Skip if Exists checked at the top of the page. The page has four tabs: Input & Model, ROI Detection, Preprocessing, Performance.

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

5. **Classify** — skip unless you have a trained classifier; the bundled CSV ships with `class_enabled = False`. To enable, set `class_enabled = True` and point `class_model` at your model.
6. **Track** — skip for single-timepoint acquisitions. For 3D + time, set `track_enabled = True` and consult the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md) for tracking parameters.
7. **Plugins** — enable `spheroid_thickness`. Confirm the auto-detected voxel spacing in the plugin sidebar matches your file. Leave the angular-bin defaults unless your samples need very high curvature resolution.

   ![Plugins page — spheroid_thickness enabled with voxel-aware geometry settings, theta/phi bins, advanced binning options](assets/3d-spheroid-thickness-pipeline/7.png)

8. **Postprocess** — set `post_network_base` to your VAST UNC (e.g. `\\vast.example.com\share\zarr_outputs`). The postprocess stage runs OME-Zarr conversion locally, then `copy_to_network()` mirrors the result to the share with a manifest YAML.

   ![Postprocess page — OME-Zarr conversion settings + Network Copy & Manifest Generation panel with VAST destination path](assets/3d-spheroid-thickness-pipeline/8.png)

9. **Save Parameters** and run the rest of the dataset via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/3d-spheroid-thickness-pipeline.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --network-base '\\vast.example.com\share\zarr_outputs' \
  --stages preprocess,segment,features,plugins,postprocess \
  --gpu
```

The `--network-base` flag overrides the CSV's `post_network_base` for ad-hoc runs (e.g. when copying to a scratch share for one-off validation).

## Verification checklist

- [ ] `plugin_outputs/spheroid_thickness/<scene>_spheroid_metrics.csv` exists with one row per spheroid label and non-zero `solid_volume_um3`.
- [ ] `lumen_fraction` is populated (non-NaN) for every spheroid where you expect a lumen by eye in the raw data.
- [ ] `<scene>_classification.tif` opens in napari and shows three label values (1 = exterior, 2 = lumen, 3+ = shell).
- [ ] `frac_both` per cell is plausible for the sample — typically 0.05–0.30 for an early-stage shell, climbing toward 0.5 as the wall thickens to multilayer.
- [ ] The VAST share contains a new `<scene>.zarr` directory plus `manifests/<scene>.yaml`. The manifest's `network_base_path` field matches your `post_network_base`.

## Common pitfalls

- **No lumen detected.** The shell is so thin that `binary_fill_holes` returns the same voxel set — `lumen_fraction` is 0. Bump `seg_min_size` to 250+ to drop dim shell fragments, or fall back to a manual XY hull fill before the plugin runs.
- **Voxel size wrong.** Spheroid metrics are physical-units-aware; if `voxel_xy_um` / `voxel_z_um` are stale from an earlier file, you'll see plausible-but-shifted diameters. Always re-run **Load Data** when switching files unless OME metadata is present.
- **VAST share unmounted on the runner.** `copy_to_network` raises a clear error if the UNC isn't reachable. Either map / SMB-mount the share on the GPU host first, or set `post_network_base` blank and skip the network copy (the local OME-Zarr still gets written under `<output-dir>/zarr/`).
- **Spherical-bin grid too coarse.** For very high-curvature samples (small spheroids with deep invaginations), bump `theta_bins` to 361 and `phi_bins` to 721. Runtime scales linearly with the bin count; PNG output sizes grow as well.

## Next steps

- See the [`spheroid_thickness_metrics` column reference](../../plugins/spheroid_thickness_metrics.md) for the full output schema, including the surface-normal thickness statistics not summarised here.
- Authoring a custom postprocess plugin is documented in the [Plugin System](../../PLUGINS.md) guide.
- For an alternative live-cell tracking flow without the spheroid plugin, see the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md).
