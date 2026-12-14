---
modality: time-lapse with classifier
magnification: 40x or 60x
dimensions: 3D + time
channels:
- H2B (nuclei)
- PCNA or Cyclin (optional cell-cycle marker)
sample_type: live cells with mitotic events
expected_runtime: L
gpu_required: true
outcome: 'Identify mitotic events frame-by-frame from a tracked nuclei timecourse,
  producing per-cell mitosis labels and divided-pair metadata.

  '
---

# Cell mitotic classification

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A trained feature-based classifier, held-out evaluation, and per-object phase predictions that can be inspected alongside nuclear masks and trajectories. This recipe includes annotation and training; no universal pretrained `mitotic_v3` classifier is bundled.

Predictions describe objects at individual timepoints. Phase order and event duration require a separately reviewed trajectory. Classification confidence is a model score, not proof that a prediction is correct.

## Run the Figure 7 example data

The shipped recipe is a **draft** bound to the Figure 7 training set: plate 3500008816, imaged on a Nikon Ti2 with a 40x water-immersion objective (NA 1.25). It is 199 annotated positions in 37 wells, each a single-scene ND2 with one timepoint, about 0.8 TB in all. Every position has four channels, 488 (C0, the cell channel), 640 (C1, H2B nuclei), EM B525/50 (C2) and TL (C3, transmitted light), voxels of 0.161888 µm in XY and 0.5 µm in Z, and 305 planes of 1400 × 1400 (83 positions) or 1192 × 1192 (116 positions). Between them they carry the 1,945 Figure 7 labels. `paths_csv/file_list.csv` holds one position, 291 of well F3 (`291_3500008816_20260624_F3_291.nd2`), where all five mitotic phases are annotated; `paths_csv/file_list_full.csv` holds all 199 positions with the per-position crop boxes and the black reference (`br_20260622.nd2`) of the Figure 7 run. They are publicly readable: BFS reads them anonymously when no AWS credentials are set.

```bash
bfs recipes prepare mitotic-classification my-mitotic-classification
# first one position, to test the settings:
bfs batch my-mitotic-classification/configs/processing_parameters.csv my-mitotic-classification/paths_csv/file_list.csv \
  --output-dir my-mitotic-classification --stages preprocess,segment,features --gpu=True
# then the full example, all 199 annotated positions:
bfs batch my-mitotic-classification/configs/processing_parameters.csv my-mitotic-classification/paths_csv/file_list_full.csv \
  --output-dir my-mitotic-classification --stages preprocess,segment,features --gpu=True
```

Denoising runs in the separate Cellpose 3 environment: BFS looks in its install folder for a venv named `bfs2-cp3` (`cp3_env_name`) or `.venv-cp3`. If it is elsewhere, set `cp3_python` or `cp3_env_path` in the project's settings; the Claude window's setup check reports it as an error until then.

The settings are those of the Figure 7 runs. Preprocessing (black-reference image, z attenuation, denoising) comes from the label-free project's `preprocessing_processing_parameters_20260808_213726.csv`, segmentation from the July project's `segmentation_processing_parameters_20260729_085206.csv`, and features from `features_denoised_nuclei_cell_20261028_131525.csv`. Four settings that BFS added after those runs are set so that it runs as it did then: `seg_tile_grid=cellpose`, `seg_roi_extend_dim_edges=False`, `zatt_debris_clamp_fit_end=False`, and a blank `zatt_debris_area_max_um2`, which keeps the 60-pixel debris mask of `zatt_debris_area_max`.

The Figure 7 masks came from two custom Cellpose models: `H2B_3D_compare_cpdino` for nuclei and `cpsam_20250930_083829` for cells. The recipe names both by their public URLs in the paper's data release, pinned by sha256 (`https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/H2B_3D_compare_cpdino#sha256=614022963be86e765802c14bf13aedb3dc6130b074edec87c409f80284027acc` and `https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/cpsam_20250930_083829#sha256=f9807c3daf11569c11baff58d281073fb17328558292048e20e452e3f453af34`); segmentation downloads each once into the Cellpose model cache.

`bfs batch` measures the denoised stage only, with the nuclei and cell masks. The Figure 7 tables of the raw, black-reference and z-attenuation stages come from the Features page. Figure 7's classifiers are random forests that the figure scripts train with cross-validation over scenes, from those tables and 1,945 phase labels. The labels are public in the data release (`s3://allencell/aics/bfs2_segmentation_tracking_datasets/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations/mitotic_annotations_20261110_150913.csv`), but no classifier ships with this recipe. Annotate your own segmentation as the GUI walkthrough below describes.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe mitotic-classification
bfs examples dry-run bfs-examples --recipe mitotic-classification
```

The generated `bfs-examples/mitotic-classification/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four moving nuclei over five frames plus two synthetic marker classes. The check actually trains the classifier, predicts all twenty objects and checks the tracks. These teaching labels are type_A/type_B, not genuine mitotic annotations; follow the real-data annotation and held-out validation steps below to build a mitosis classifier.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Start with reviewed nuclear segmentation and features from 3D fluorescence images: single timepoints, as in the Figure 7 example, or a time series. Use [spinning-disk](40x-spinning-disk-seg-track.md) or [LLS](lls-seg-track.md) preparation first. Include multiple cells in each intended phase, difficult negatives, and representative image depths.

| Input | Required consistency |
|---|---|
| Raw nuclear signal and masks | Same scene, timepoints, and ROI |
| Feature table | Same mask IDs and extraction settings used for annotation |
| Annotations | Class labels joined to the matching object/frame identity |
| Holdout | Separate scenes/specimens or trajectories, not nearby frames of a training cell |

Agree on annotation rules before labeling. Start with classes you can identify reliably; do not force ambiguous observations into a phase. The built-in mitotic template is a starting vocabulary and can be edited for the experiment.

## Starter configuration

Download the [starter CSV](configs/mitotic-classification.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.nd2` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

The preset enables nuclear intensity, size/shape, and texture features and chooses `cls_model_type=random_forest`. `cls_min_confidence=0.5` is a starting filter to evaluate. Set `cls_features_file`, `cls_annotations_file`, and, after training, `cls_model_file` to the actual saved files.

Tracking begins with geometry-based divisions. `track_mitosis_phenotype_validation` starts **False**. Only enable the supported phenotype-assisted controls after validating predictions and setting their predictions input in Track; there is no `track_split_on_mitosis` setting.

## GUI walkthrough

1. **Load Data / Preprocess / Segment:** create the reviewed training subset using the upstream recipe. Save the exact sources and masks. Re-segmenting later changes object IDs and can invalidate annotations.
2. **Features:** extract nuclear intensity, size/shape, and texture from a fixed source and channel selection. Record the output path and inspect object identities. Texture can increase cost; test on the subset first.
3. **Classify → Annotation Template:** select **Mitotic Stages (Default)** and inspect the class definitions. Edit them if your imaging cannot distinguish all phases; record the final definitions with examples.
4. **Launch Annotator:** choose the same raw/image source and nuclear masks, launch the napari annotator, label representative cells, and save the annotation file. Include interphase, true mitotic examples, difficult negatives, and ambiguous cases according to your rules.
5. **Training Data:** load the feature and annotation files. Inspect class counts and whether annotated objects joined successfully. Resolve unmatched IDs or missing phases before training.
6. **Train Model:** train the random forest, inspect per-class precision/recall and the confusion matrix, and examine misclassified objects in raw images. Internal cross-validation is a development check; it does not replace a held-out specimen or trajectory evaluation.
7. **Model Management:** save/export the classifier and its preprocessing/feature metadata. Keep the feature schema, class definitions, and annotation version with the model.
8. **Predict:** select the saved model and matching feature table, run **Predict All Cells**, and inspect the saved predictions path. Check low-confidence objects and each class on the held-out scene before accepting the model.
9. **Track / Visualize:** run tracking on the same masks and inspect predictions along individual trajectories. Optionally enable supported phenotype-assisted division validation with the correct predictions input, then compare links with raw evidence. Predictions must exist before that tracking run.
10. **Pipeline:** save the effective configuration. Reuse a validated model on the full dataset with `preprocess,segment,features,classify,track`. Retain the held-out evaluation and reviewed failures.

## CLI alternative

First prepare the data using the saved project configuration:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project --stages preprocess,segment,features --gpu=True
```

Use the actual feature and annotation paths saved by the GUI; the names below are explicit placeholders for those files:

```bash
bfs classify /path/to/project/features/nuclei_features.parquet \
  --annotations-path /path/to/project/annotations/mitosis.csv \
  --output-dir /path/to/project --classifier-type random_forest --gpu=False

bfs classify /path/to/heldout/features/nuclei_features.parquet \
  --model-path /path/to/saved/classifier.pkl \
  --output-dir /path/to/heldout --gpu=False
```

Use the model path printed by training, not an assumed filename. The CPU flag avoids requiring a GPU classifier backend for this exercise. After setting `cls_model_file` and `cls_features_file` in the saved CSV, batch prediction/tracking is:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project --stages classify,track --gpu=True
```

Do not carry a features path from another project into that run. Re-extract and revalidate if feature channels, normalization, or mask compartments change.

## Verification checklist

- [ ] Every training annotation joins to its intended mask object and frame.
- [ ] Class counts, annotation rules, ambiguous-case handling, and train/holdout membership are recorded.
- [ ] A saved model reloads and predicts the held-out feature table with the expected class names.
- [ ] Per-class performance and a confusion matrix are saved; rare phases are reviewed individually.
- [ ] Predictions preserve object/time identity and can be overlaid on the correct raw images.
- [ ] Low-confidence and surprising predictions are reviewed instead of silently discarded.
- [ ] Any phenotype-assisted tracking improvement is checked against visible divisions and false links.
- [ ] Annotation/model versions and effective CSV accompany the results.

Report metrics per scene/specimen as well as overall; repeated observations of the same cell should not silently dominate the evaluation.

## Common pitfalls

| Symptom | Action |
|---|---|
| High validation score but poor new-scene predictions | Check train/holdout leakage and acquisition differences |
| One phase is never predicted | Inspect class support and annotation consistency |
| Model rejects features | Restore the training feature schema/source/normalization or retrain |
| Annotation join loses rows | Verify masks were not regenerated and object/time keys match |
| Phase sequence jumps unexpectedly | Inspect raw images, confidence, and trajectory identity separately |
| No classifier-informed divisions | Check the supported tracking controls and predictions input; classifying alone does not enable them |

## Next steps

Use [Cell Sorting Kinetics](seg-cell-sorting-plugin.md) for spatial relationships between two validated phenotypes. For label-free model training, keep fluorescent annotations/targets separate from predictions; see [nuclei fine-tuning](labelfree-finetune-nuclei.md).
