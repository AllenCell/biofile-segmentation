---
modality: fixed-cell immunofluorescence
magnification: 20x
dimensions: 3D
channels:
- H2B-mEGFP (nuclei)
- bright-field
- 1-2 antibody channels
sample_type: fixed coverslips / 96-well plates
expected_runtime: S
gpu_required: true
outcome: 'Segment nuclei in a fixed-cell IF stack and produce intensity statistics
  per nucleus across every antibody channel — no time, no tracking.

  '
---

# 3D fixed-cell immunostain analysis

[Training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html) · [All recipes](index.md)

## What this recipe gives you

A fixed-sample workflow producing 3D nuclear instance masks and per-nucleus intensity and morphology measurements across selected antibody channels. An optional cell-mask extension measures whole-cell compartments when a suitable cell boundary signal exists.

| Output | Interpretation |
|---|---|
| Nuclear masks in `segmented/` | Each positive label is an object in one scene |
| Feature CSV/Parquet at the reported Features path | Intensities are measured inside the selected mask compartment |
| Raw/mask/channel overlays | Evidence for segmentation and marker assignment |
| Optional OME-Zarr in `ZarrOut/` | Shareable image/mask layers after Postprocess |

A nuclear mask supports nuclear measurements. It does not define a whole-cell boundary, and a texture feature is not a punctum count.

## Run the EMT example data

The shipped recipe is a **draft** bound to the fixed immunofluorescence images of the hiPS cell EMT study ([Hookway et al., *Nature Methods* 2026](https://www.nature.com/articles/s41592-026-03096-9)), which are public on S3 ([release on Quilt](https://open.quiltdata.com/b/allencell/tree/aics/emt_timelapse_dataset/)): 2,648 single-scene OME-Zarr stores, about 1.2 TB, imaged with a 20x/0.8 objective on a spinning disk at 0.271 × 0.271 × 2.88 µm (the six basement-membrane stores hold 60 planes and record 1.0 µm planes in the store, while the release's manifest gives 2.88 µm for them as for every other fixed image; the recipe applies 2.88 µm to all). The nuclei are the endogenous H2B-mEGFP on channel 1, not a DAPI stain, and channel 0 is bright-field. The antibodies are on channels 2 and 3 (one antibody, on channel 2, in the Twist1, Vimentin and basement-membrane stores), and each row of the file lists names the channels its store has. `paths_csv/file_list.csv` holds one store, plate 3500007017 well E2 position 10, stained for Eomes and Brachyury; `paths_csv/file_list_full.csv` holds every store; the `plate-3500007017` example holds that whole plate, 99 stores with no-antibody and secondary-only controls for background.

```bash
bfs recipes prepare fixed-cell-immunostain my-fixed-cell-immunostain
# first one store, to test the settings:
bfs batch my-fixed-cell-immunostain/configs/processing_parameters.csv my-fixed-cell-immunostain/paths_csv/file_list.csv \
  --output-dir my-fixed-cell-immunostain --stages preprocess,segment,features --gpu=True
# then the full example, all 2,648 stores:
bfs batch my-fixed-cell-immunostain/configs/processing_parameters.csv my-fixed-cell-immunostain/paths_csv/file_list_full.csv \
  --output-dir my-fixed-cell-immunostain --stages preprocess,segment,features --gpu=True
# or one whole plate with its controls, 99 stores, from the example's own project:
bfs batch my-fixed-cell-immunostain/examples/plate-3500007017/configs/processing_parameters.csv my-fixed-cell-immunostain/examples/plate-3500007017/paths_csv/file_list.csv \
  --output-dir my-fixed-cell-immunostain/examples/plate-3500007017 --stages preprocess,segment,features --gpu=True
```

`bfs recipes check fixed-cell-immunostain --example plate-3500007017` reads the plate's stores first, and `--full` reads every store.

The project names channels 2 and 3 `antibody C2` and `antibody C3` because the antibody differs between stores: each store's own channel labels, and the manifest's `Content Of Channel 2` and `Content Of Channel 3` columns, name it. A setup check that reads one store proposes that store's antibody names; do not apply them to a list of many stores.

The voxels are about 10.6 times deeper than wide, so check the nuclear masks in Z before trusting volumes. The two cameras are not registered in these files: the release's manifest gives each image a camera-alignment matrix (six distinct ones, by microscope and staining set, shifting by up to 1.8 px in X and 2.5 px in Y; about 1 px in X and 1.75 px in Y on plate 3500007017; none for the six basement-membrane stores) that this recipe does not apply, which shifts per-nucleus intensities slightly at nuclear edges.

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe fixed-cell-immunostain
bfs examples dry-run bfs-examples --recipe fixed-cell-immunostain
```

The generated `bfs-examples/fixed-cell-immunostain/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four nuclei in a fixed volume with an alternating strong/weak marker signal. The check compares every object’s measured mean in all four channels and its physical volume directly with the source voxels.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use a supported ND2, CZI, or OME-TIFF with a nuclear stain and one or more antibody channels. Start with one field containing negative, positive, and touching cells if available. Include appropriate experiment controls in a separate review subset.

Record the nuclear channel, each marker's channel name/index, XY/Z calibration, exposure or laser settings, bit depth, and staining batch. Inspect saturation and background before interpreting intensities. Fixed data may still be a deep Z stack: whether attenuation correction is appropriate depends on depth and signal, not the absence of timepoints.

## Starter configuration

Download the [starter CSV](configs/fixed-cell-immunostain.csv) and import it into a **new training project** using the sidebar parameter import. It is a set of processing overrides; BFS supplies the remaining registered defaults. Import it **before** loading your acquisition, because channel and calibration cells intentionally start blank.

In **Load Data**, select `/data/experiment_001.nd2` (or your supported file), assign the actual channel indices, inspect the scene list, and verify XY and Z sampling in micrometers. Magnification alone does not determine pixel size. Start with one scene and a bounded ROI; use a separate output project for the full run. Save the selected file list to `/path/to/project/paths_csv/file_list.csv` and the effective parameters to `/path/to/project/configs/processing_parameters.csv`.

The commands below use that **saved project CSV**, which includes your acquisition, source-folder, and model choices. Do not run directly from the repository preset. Preserve the file list's scene/timepoint selections and inspect the exported rows before starting a batch.

The starting preset saves raw channels and disables black-reference correction, attenuation correction, denoising, and intensity normalization. Enable a correction only after checking its inputs and effect, then select its resulting source explicitly in Segment and Features. `3d_flows` is the canonical 3D segmentation method; minimum size is in voxels and needs calibration on your images.

The preset segments nuclei only and enables all-channel feature extraction with `cp_enable_intensity=True`, `cp_enable_sizeshape=True`, and `feat_normalize_channel=False`. Select the actual marker channels in the GUI; exclude unrelated transmitted light or unused channels from the final assay table.

To measure cells, additionally set `seg_run_cyto=True`, select an appropriate cell model/channel and its source, and select both mask sets in Features. Review their alignment and compartment naming before combining tables.

## GUI walkthrough

1. **Load Data:** import the preset and choose one field. Assign the nuclear and optional cell channel. Preview every marker; record saturated regions, debris, and background. Verify sampling rather than copying another microscope's values.
2. **Preprocess:** save raw channels. Test black-reference/fixed-offset correction only with a justified reference or offset. For quantitative fluorescence, compare corrected and raw intensities and document any normalization or attenuation correction.
3. **Segment:** select the nuclear source/model and **3D Flows**. Review isolated and touching nuclei through Z. Lowering a size cutoff may recover small objects, while raising it removes objects; neither operation by itself separates a merged nucleus.
4. **Optional cell segmentation:** use a cell-body/membrane signal and a suitable model, then inspect filled cell masks in orthogonal views. Confirm one biological compartment is being measured and document exclusions at the field boundary.
5. **Features → Channels:** choose the matching source and mask set(s). Select the nuclear and antibody channels, keep normalization off for the starting intensity assay, and enable intensity and size/shape measurements. Enable texture only for a defined texture question.
6. **Features → Output Settings:** write CSV for the first field and inspect several mask IDs in a spreadsheet. Check units and channel prefixes; look for duplicate rows caused by mixing masks/sources. Choose Parquet when the dataset grows.
7. **Visualize:** overlay masks on both the nuclear stain and marker images. Review positive and negative controls using the same processing settings and record background/saturation concerns.
8. **Pipeline:** save parameters and file list. Run `preprocess,segment,features`; omit tracking for single-timepoint data. If sharing image layers, configure **Postprocess**, select the actual targets, and run it after checking the measurements.

## CLI alternative

Use BFS from the same environment and source version as the GUI. In Bash, the backslashes below continue a command; in PowerShell, paste each command on one line.

```bash
bfs tune analyze /path/to/project/configs/processing_parameters.csv \
  --dataset-csv /path/to/project/paths_csv/file_list.csv \
  --stages preprocess,segment,features

bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features --gpu=True
```

Resolve reported errors first; read conditional warnings against the stages you enabled. The analyzer checks configuration and selected outputs, not biological accuracy. A successful exit must still be followed by the checklist below. After changing a completed stage, use a fresh output project, or rerun that stage **and every stage downstream of it** with `--force=True` (for example `--stages segment,features,track --force=True` after changing segmentation). `--force` clears checkpoints only for the stages named in `--stages`, so forcing the changed stage alone leaves the downstream checkpoints in place and a normal batch run resumes them — mixing new masks with stale features and tracks.

After selecting export targets and saving Postprocess settings, export with:

```bash
bfs batch /path/to/project/configs/processing_parameters.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project --stages postprocess --gpu=True
```

Inspect `ZarrOut/` (or the configured `post_output_dir_name`) and open the resulting image/mask layers before sharing.

## Verification checklist

- [ ] Raw images include the expected nuclear and marker channels with correct calibration.
- [ ] Reviewed masks identify nuclei separately in dense and sparse regions without systematically dropping small true objects.
- [ ] Each feature row can be traced to a scene, object, mask compartment, and image source.
- [ ] Known positive/negative controls behave as expected under the same settings; saturated values are recorded.
- [ ] Nuclear measurements are labeled as nuclear; whole-cell measurements use reviewed cell masks.
- [ ] Units, channel names, background treatment, and normalization choices accompany exported tables.
- [ ] Optional Zarr layers reopen with matching dimensions, scale, and mask alignment.

Set assay-specific acceptance criteria using the controls. Do not interpret generic feature presence or table row count as assay validation.

## Common pitfalls

| Symptom | Action |
|---|---|
| Marker table looks unexpectedly uniform | Check saturation and per-channel normalization |
| Cytoplasmic marker appears absent | Check whether the selected compartment is nuclei only |
| Many tiny labels | Inspect debris and model suitability before increasing minimum size |
| Dense regions have too few nuclei | Review merges and segmentation settings, not just size filtering |
| Different batches have shifted intensities | Compare controls, acquisition settings, and staining before pooling |
| Requested puncta count is missing | Use a separately validated spot-detection analysis; Haralick texture is not a spot count |

## Next steps

For a phenotype classifier, follow [mitotic classification](mitotic-classification.md) with experiment-specific classes. For spatial organization of two validated classes, continue to [Cell Sorting Kinetics](seg-cell-sorting-plugin.md). Include controls and representative overlays in the training submission.
