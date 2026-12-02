---
modality: phenotype-driven sorting
magnification: 40x typical
dimensions: 3D
channels:
- DAPI or H2B (nuclei)
- 1-3 phenotype markers
sample_type: live time series (a single timepoint gives a spatial snapshot only)
expected_runtime: M
gpu_required: false
outcome: Measure spatial mixing of two validated cell classes with the existing Cell
  Sorting Kinetics plugin, using matched per-object predictions and calibrated centroids.
---

# 3D segmentation and Cell Sorting Kinetics

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A working analysis of spatial mixing between **two already classified cell populations**. BFS's **Cell Sorting Kinetics** plugin builds a centroid-neighbor graph for each timepoint and writes sorting index, class counts, cluster summaries, and Moran's I, with optional plots.

This is spatial organization analysis. It does not gate fluorescence with a JSON expression, physically sort cells, or create phenotype masks. Class assignment comes from reviewed annotations or a validated classifier.

The training output is `plugin_output/cell_sorting_kinetics/tables/sorting_kinetics.csv` and optional figures under `plots/`, together with evidence that the classifications, centroids, and neighbor scale are appropriate.

## Run the published example

The example dataset is `s3://production.files.allencell.org/145/55b/27a/90a/d13/42a/248/75a/bb5/a8c/81/20260126_96well_glass_001_40x_WI_timelapse_B5_2026-01-29.nd2`: one well of a 96-well glass plate at 40x water immersion, 24 hourly timepoints, 4 channels (EGFP = nuclei, miRFP670nano3, mCherry, TL), 52 × 256 × 256 voxels at 0.65 × 0.65 × 2.0 µm. The recipe binds all 24 frames of scene 0 and covers preprocess, segment and features; the classify stage and the plugin itself still need a trained classifier and its predictions CSV (see Sample expectations). It becomes publicly readable when the paper is published; until then it needs AWS credentials (at validation time, October 2026, the bucket already answered anonymous reads from the Allen Institute network).

```bash
bfs recipes prepare seg-cell-sorting-plugin my-seg-cell-sorting-plugin
# first one scene, to test the settings:
bfs batch my-seg-cell-sorting-plugin/configs/processing_parameters.csv my-seg-cell-sorting-plugin/paths_csv/file_list.csv \
  --output-dir my-seg-cell-sorting-plugin --stages preprocess,segment,features --gpu=True
# then the full example, the same scene and 24 frames: this file holds one scene:
bfs batch my-seg-cell-sorting-plugin/configs/processing_parameters.csv my-seg-cell-sorting-plugin/paths_csv/file_list_full.csv \
  --output-dir my-seg-cell-sorting-plugin --stages preprocess,segment,features --gpu=True
```

In the GUI, open `my-seg-cell-sorting-plugin` as the project; in the Claude window, ask to use recipe `seg-cell-sorting-plugin`. Expected results (validated 2026-10-29 on BFS2 2.38.0 with Cellpose 4.2.1.1 on two RTX PRO 5000 GPUs; about 4 minutes): 24 nuclear masks with 32–92 nuclei per frame as the colony grows (mean 58); `features/features.parquet` with 1,389 rows including the `gpu_centroid_*_um` triplet the plugin reads. Segmentation runs at full resolution (`seg_downsample=1`): with 0.65 µm pixels the default 2× downsample gave boxy masks and missed nuclei.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe seg-cell-sorting-plugin
bfs examples dry-run bfs-examples --recipe seg-cell-sorting-plugin
```

The generated `bfs-examples/seg-cell-sorting-plugin/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four moving nuclei over five frames with two marker classes. A real classifier supplies predictions. The runner explicitly selects nuclear-channel centroids in micrometers, writes dry_run/sorting_centroids.csv and configs/sorting_parameters.csv, and runs the sorting plugin. Each frame must contain two cells of each class and a nonempty neighbor graph. Import sorting_parameters.csv to repeat the plugin step in the GUI after the dry run.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use one scene/field of view and one mask compartment per run. Prepare reviewed segmentation and features using the [fixed-cell](fixed-cell-immunostain.md) or [live-cell](40x-spinning-disk-seg-track.md) exercise. Classify the two populations using marker-supported annotations and the [classification workflow](mitotic-classification.md), changing the classes to your experiment's definitions.

| Table | Required columns |
|---|---|
| Predictions CSV | `object_id`, `timepoint`, `predicted_class`; include `confidence` for confidence filtering |
| Feature CSV/Parquet | `object_id`, `timepoint`, and a complete centroid Z/Y/X triplet |

Preferred centroid columns are `gpu_centroid_z_um`, `gpu_centroid_y_um`, `gpu_centroid_x_um`. Otherwise the plugin accepts a complete `gpu_centroid_*` or `centroid_*` triplet in voxel coordinates. It never mixes physical and voxel columns. Use calibrated physical coordinates for anisotropic data.

Each table must have unique object/time keys. Export the same scene and mask compartment from both tables if the project contains several. Do not rename track IDs to object IDs or concatenate unrelated scenes. A time series is required for kinetics; one timepoint gives a spatial snapshot.

## Starter configuration

Download the [starter CSV](configs/seg-cell-sorting-plugin.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.nd2` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

Select **Cell Sorting Kinetics** in Plugins. Its settings are stored as `plugin_cell_sorting_kinetics_<key>`:

| Widget key | Starting value / required choice |
|---|---|
| `classification_file` | Actual predictions CSV, restricted to one scene/compartment |
| `features_file` | Matching centroid table |
| `class_a`, `class_b` | `type_A`, `type_B`; replace with exact validated class names |
| `neighbor_distance` | 30 coordinate units; choose from observed cell spacing |
| `min_probability` | 0.5; evaluate against held-out classification |
| `n_permutations` | 100; increase for more stable shuffle estimates after checking cost |

`neighbor_distance` is in micrometers when the complete physical centroid triplet is selected, otherwise voxel-coordinate units. The result table records `coordinate_units` and `neighbor_distance`. A numeric radius copied across microscopes is not automatically equivalent.

## GUI walkthrough

1. **Load Data / Preprocess / Segment:** prepare one reviewed scene. Segment the compartment used to define one observation per cell. Check dense regions because merged masks change both class counts and spatial relationships.
2. **Features:** extract positions plus relevant marker intensity and shape features from the same masks. Select physical calibration and verify the centroid column names in the exported table.
3. **Classify:** define the two experimental populations, annotate representative cells, train/evaluate a classifier, and predict the scene. Inspect each class in raw marker images. If using a manual predictions table, preserve the required object/time keys and document the assignment rule.
4. **Prepare plugin tables:** select/export the same single scene and compartment from both outputs. Check that every classified object has exactly one matching feature row. Additional unclassified feature rows are permitted; unmatched predictions and duplicate keys are rejected.
5. **Plugins:** select **Cell Sorting Kinetics**, choose the two files, and enter the exact class names. Set the confidence threshold and radius based on classification validation and actual centroid distances. Choose **CSV + Graphs** for the training run.
6. **Run plugin:** inspect class counts and `n_edges` at each timepoint before interpreting any sorting score. A frame with no neighbors contains no evidence of mixing at the chosen radius, even if a numerical metric is present.
7. **Visualize/review:** compare two timepoints or regions with visibly different organization. Check that the graph scale represents the biological neighborhood of interest; record sensitivity to a smaller and larger radius using separate output projects.
8. **Save and repeat:** save plugin parameters and file paths. Retain the original classification table, filtered class counts, radius, coordinate units, and permutation setting with the result. Use separate projects/results for independent scenes to avoid overwriting the fixed output filename.

## CLI alternative

Run preprocessing, segmentation, and features with the saved configuration, then complete classifier training/prediction and save the two plugin input paths as described above. Run the configured plugin headlessly:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project --stages plugins --gpu=False
```

The plugin's own **Use GPU** setting is saved independently; set it False in Plugins for a CPU-only exercise. After correcting inputs or changing radius, rerun deliberately with `--force=True` and save the previous result first. `bfs batch` does not automatically invent a classifier or select a single scene from a pooled feature table.

## Verification checklist

- [ ] Two distinct validated classes are present after confidence filtering.
- [ ] Predictions and features use the same scene, mask compartment, object IDs, and timepoints.
- [ ] Join keys are unique and all classified objects have matching features.
- [ ] The selected centroid triplet has consistent units and finite values; anisotropic data uses physical coordinates.
- [ ] Output `coordinate_units` and `neighbor_distance` match the intended neighborhood scale.
- [ ] Per-frame class counts and `n_edges` are inspected; frames with no useful graph are excluded from interpretation.
- [ ] Sorting and cluster patterns agree with reviewed overlays, and radius sensitivity is documented.
- [ ] Timepoint indices are mapped to actual acquisition times before reporting rates.
- [ ] Tables, plots, classification evidence, and saved settings accompany the training record.

The sorting index compares observed cross-class neighbors with shuffled class assignments. A high value describes segregation relative to that reference; it does not establish a molecular mechanism. Inspect class imbalance, missing cells, boundaries, and confidence exclusions.

## Common pitfalls

| Symptom | Action |
|---|---|
| Unknown `cell_sorting` plugin | Select the actual display name **Cell Sorting Kinetics** |
| Duplicate-key or multiple-scene error | Export one scene and one compartment per table |
| Unmatched prediction error | Use features from the exact masks that were classified |
| Inconsistent coordinate error | Supply one complete calibrated centroid triplet |
| One class disappears | Check exact spelling, classifier performance, and confidence threshold |
| No neighbors | Check coordinates and radius before interpreting a zero score |
| Graph connects almost every cell | Reduce radius to a justified neighborhood scale |
| Counts differ after tracking | Use frame-local object IDs consistently; track IDs are a different identity system |

## Next steps

Compare independent biological replicates with the same class definitions and a physically comparable neighborhood scale. Use [spheroid geometry](3d-spheroid-thickness-pipeline.md) when shell/lumen measurements are also required. Keep those geometric measurements distinct from phenotype segregation.
