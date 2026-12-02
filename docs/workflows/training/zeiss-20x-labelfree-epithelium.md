---
modality: label-free brightfield / DIC
magnification: 20x
dimensions: 3D
channels:
- Brightfield (label-free input)
- Predicted nuclei (label-free output)
- Predicted cell bodies (label-free output for tissue masks)
sample_type: epithelial monolayer / multilayer
expected_runtime: M
gpu_required: true
outcome: Predict and segment nuclei and cells with a validated label-free model, count
  nuclear instances, and measure Z-directed epithelial thickness from reviewed filled
  tissue masks with explicit coverage QC.
---

# Zeiss 20x label-free — segmentation, cell count, axial epithelium thickness

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A label-free inference and segmentation workflow with two distinct outputs: nuclear instance counts and an **axial epithelial thickness map** from filled tissue/cell-body masks. The bundled **Epithelium Thickness** plugin measures along Z for a sheet approximately aligned with XY.

The implementation measures each continuous foreground column between voxel faces: `thickness_um = occupied_voxels × voxel_z_um`. It excludes background, columns touching either Z boundary, and columns with internal gaps. These appear as NaN in the thickness map and are identified in a separate QC map. It does not measure the surface-normal thickness of a tilted or folded sheet.

| Output under `plugin_output/epithelium_thickness/` | Meaning |
|---|---|
| `tables/epithelium_thickness.csv` | One row per input volume, calibration, thickness statistics, volume, and coverage counts |
| `arrays/*_axial_thickness_um.tif` | YX float thickness map in micrometers; excluded pixels are NaN |
| `labels/*_thickness_qc.tif` | 0 background; 1 measured; 2 Z-clipped; 3 discontinuous; 4 both |

Nuclear masks count nuclear instances. They do **not** define the epithelial boundary. Thickness requires reviewed filled tissue/cell masks, not sparse nuclei or membrane outlines.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe zeiss-20x-labelfree-epithelium
bfs examples dry-run bfs-examples --recipe zeiss-20x-labelfree-epithelium
```

The generated `bfs-examples/zeiss-20x-labelfree-epithelium/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

A filled four-part epithelial sheet with a known axial thickness of 8 µm. The plugin must recover that thickness across 2,304 XY columns. Reference tissue masks let you practice thickness measurement without first downloading a label-free model.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use a supported CZI or OME-TIFF with a true transmitted-light Z stack, known XY/Z sampling, and sufficient Z margin above and below the epithelial sheet. Inspect whether the acquisition is brightfield or DIC and whether it matches the trained predictor's input domain.

You need a compatible, validated label-free model directory containing the required nuclei and cell checkpoints/configuration. BFS does not ship a universal `labelfree_zeiss20x_v2` model. Select an existing model validated for your objective/contrast/sampling, or train one with paired transmitted-light and fluorescence data using the [nuclei](labelfree-finetune-nuclei.md) and [cell](labelfree-finetune-cell.md) exercises.

For validation, retain paired fluorescence or independently reviewed reference masks from held-out scenes. Brightfield intensity is not a direct density measurement, and predicted fluorescence should not be reported as measured molecular abundance. Runtime includes prediction and segmentation; benchmark one representative ROI first.

## Starter configuration

Download the [starter CSV](configs/zeiss-20x-labelfree-epithelium.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.czi` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

| Setting | Required action |
|---|---|
| `label_free_enabled=True`, `lf_models_to_run=both` | Run the validated nuclei and cell predictors |
| `label_free_model_dir`, `lf_model_variant` | Select the actual compatible model directory/variant in Preprocess |
| `bf_channel_index` | Assign the actual transmitted-light channel |
| `seg_nuclei_input_source`, `seg_cell_input_source` | Both are `Label-Free` |
| `lf_nuclei_channel_index`, `lf_cell_channel_index` | Let preprocessing assign virtual output channels; inspect and save them |
| `plugin_selected` | `Epithelium Thickness` |
| Plugin labels path and XY/Z sampling | Select the reviewed **cell/tissue** mask source and enter its positive calibration |

The plugin's CSV keys use the prefix `plugin_epithelium_thickness_`. Its zero-valued starter calibration deliberately prevents a run until real values are supplied. Changing prediction models or resampling requires rechecking both segmentation and plugin calibration.

## GUI walkthrough

1. **Load Data:** import the preset into a new project, load one scene, assign the transmitted-light channel, and verify sampling and orientation in XY/XZ/YZ. Include empty Z margin around the sheet.
2. **Preprocess → Label-Free:** select the validated model directory/variant and both compartments. Confirm the model's required contrast, sampling, and patch configuration. Run a small ROI and inspect the output channels under the selected `LabelFree` source (possibly with a crop suffix).
3. **Preprocess output review:** compare nuclear and cell predictions with held-out fluorescence/reference masks at multiple depths. Check for missing cells, hallucinated structures, seams, and flattening of weak signal. Label-free inference does not automatically justify black-reference or attenuation correction; configure those separately when appropriate.
4. **Segment:** select **Label-Free** for both nuclei and cells, enable both compartments, and choose suitable instance segmentation models. Check the assigned virtual channels instead of assuming output channel 0 is nuclei. Run and review the nuclei and filled cell masks separately.
5. **Features:** measure nuclear masks for counts and cell masks for cell geometry. Keep the compartments distinguishable in the output table. Record prediction-source/model identity with any intensity-derived features.
6. **Plugins:** select **Epithelium Thickness**. Set **Filled tissue / cell labels file or folder** to one reviewed ZYX TIFF or a folder containing one matching mask source. Set the nonrecursive filename pattern if needed. Enter XY and Z voxel sizes for that exact mask grid.
7. **Run plugin:** inspect the CSV and open both the thickness and QC maps. Compare measured columns with manual Z extents at several locations. Inspect clipped/gapped coverage as well as the mean; zero measurable columns is a failed training outcome even when artifact generation succeeds.
8. **Pipeline:** save the effective parameters after prediction has assigned its channels and after plugin paths/calibration are set. Run the full selected dataset. The plugin processes the explicitly selected mask files; ensure its folder/pattern includes the intended new masks only.
9. **Optional Postprocess:** select the image/mask layers to package. Keep the plugin's 2D thickness map and QC legend with the tables; do not assume it is a 3D instance-label volume.

## CLI alternative

Use BFS from the same environment and source version as the GUI. In Bash, the backslashes below continue a command; in PowerShell, paste each command on one line.

```bash
bfs tune analyze /path/to/project/configs/processing_parameters.csv \
  --dataset-csv /path/to/project/paths_csv/file_list.csv \
  --stages preprocess,segment,features,plugins

bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,plugins --gpu=True
```

Resolve reported errors first; read conditional warnings against the stages you enabled. The analyzer checks configuration and selected outputs, not biological accuracy. A successful exit must still be followed by the checklist below. After changing a completed stage, use a fresh output project, or rerun that stage **and every stage downstream of it** with `--force=True` (for example `--stages segment,features,track --force=True` after changing segmentation). `--force` clears checkpoints only for the stages named in `--stages`, so forcing the changed stage alone leaves the downstream checkpoints in place and a normal batch run resumes them — mixing new masks with stale features and tracks.

To repeat only thickness measurement after choosing a different reviewed mask source:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project --stages plugins --gpu=False --force=True
```

The plugin itself runs on CPU. The prediction/segmentation pipeline may still need the GPU environment and installed models. Running the plugin alone does not generate missing cell masks.

## Verification checklist

- [ ] Input contrast, axes, sampling, model identity, and model validation data are recorded.
- [ ] Both predicted compartments align with the input and reference data, including weak/deep regions.
- [ ] Nuclear counts are checked against manually reviewed objects and reported as nuclear instances.
- [ ] Thickness uses filled cell/tissue masks with real Z margin, never the nuclear mask folder.
- [ ] Plugin calibration matches the segmentation grid; manual column measurements agree within a predeclared tolerance.
- [ ] The CSV has one row per intended volume and nonzero `measured_columns` for valid sheets.
- [ ] NaN regions are explained by the QC map; `clipped_columns` and `discontinuous_columns` are reported.
- [ ] Tilt/curvature and incomplete tissue masks are documented as limits on Z-directed thickness.
- [ ] Saved configuration, file list, model identity, reference overlays, maps, and QC table accompany the submission.

## Common pitfalls

| Symptom | Action |
|---|---|
| Model directory is empty/incompatible | Select a real validated checkpoint/configuration; a model name in a CSV is insufficient |
| Nuclear predictions look good but thickness is sparse | Check the cell predictor and filled tissue mask, not the nuclear count |
| All thickness values are NaN | Inspect Z clipping and internal gaps; expand acquisition/crop or improve segmentation |
| Two separated sheets are reported as discontinuous | Analyze each sheet separately; do not bridge them and call the span tissue thickness |
| Thickness increases when the sheet tilts | This is axial extent; reorient with validated resampling or use an appropriate surface-normal method |
| Unphysical values after resampling | Update both processing and plugin voxel calibration |

## Next steps

For a closed shell, use [spheroid thickness](3d-spheroid-thickness-pipeline.md). For a new objective or contrast modality, finish the two label-free model-training exercises and validate held-out predictions before measuring biological specimens. The plugin's analytic tests establish its measurement convention; they do not validate a model on Zeiss data.
