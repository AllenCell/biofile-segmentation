# BFS2 CLI - Batch, CSV-Backed, and Argument-Driven Modes

## Entry points

BFS2 installs three console scripts, defined in `pyproject.toml` `[project.scripts]`:

| Command | Target | Use for |
|---|---|---|
| `bfs` | `bfs2.cli:main` | All headless / scripted pipeline work — the focus of this doc |
| `bfs2-cli` | `bfs2.cli_launcher:main` | Same as `bfs`, but launches with a guaranteed environment activation (used by the standalone installer's `bfs2-cli.bat` / `bfs2-cli.sh`) |
| `bfs2-ui` | `bfs2.ui.streamlit_launcher:main` | Launch the Streamlit GUI |

`bfs` covers everything below. `bfs --help` lists the top-level subcommands and `bfs <command> --help` prints one command's flags. Command names are accepted with dashes or underscores (`bfs profile-timing` and `bfs profile_timing` are the same command).

### Command index

| Group | Commands |
|---|---|
| Pipeline stages | `preprocess`, `segment`, `features`, `classify`, `track`, `postprocess`, `pipeline` (several stages on one input), `batch` (a params CSV plus a file list), `run` (build the file list from a file, then run `batch`), `profile` (Cell Painting plate profiles; the `profiling` stage of `batch`) |
| Parameters and recipes | `params` (alias `parameters`), `presets`, `recipes list/check/prepare/draft/export`, `memory where/export/merge` (the Claude assistant's memory), `tune grid/analyze` |
| Post-segmentation and QC | `merge_fragments`, `review_sheets`, `make_review_cases` and `review_tracks` ([tracking case review](track-review.md) in napari or a browser), `align` (bead camera/channel alignment), `classify_multi` (one classifier pooled across projects), `classifier-benchmark` (feature sets head to head on annotations) |
| Training | `train`, `train_sweep` (Cellpose), `make_train_crops`, `review_train_crops`, `stage_train_crops` (curate fine-tuning crops), `make_labelfree_project`, `train_labelfree`, `train_labelfree_select` (label-free), `examples prepare/dry_run` |
| Acquisition and intensity checks | `profile_timing`, `denoise_profile` |
| Batch effects across projects | `qc_report` (graded batch-QC report), `batch_correct` (a corrected copy of the features for the viewer), `data_viewer` (the interactive Data Viewer on one project or several compared; see [Data Viewer](data-viewer.md#comparing-projects)) |
| luxar (Gaussian splats) | `luxar_tracks`, `luxar_qc` |
| Feature catalog | `analytics list/register/unregister/tag/untag/tags/export_training_set`, `query` (per-project SQL) |
| Cluster | `beaker spec/train_spec/hello/submit/status` |
| System | `info`, `version`, `formats` (readable microscope formats), `service` (REST API), `tools_path` (workflow wrapper scripts), `assistant_mcp` (the Claude assistant's tools over stdio), `models fetch_embedding` (install an embedding model) |

Each is described below or in the page it links to.

## Portable training examples

```bash
bfs examples prepare bfs-examples
bfs examples dry-run bfs-examples
```

These commands generate ten synthetic training projects with OME-TIFF inputs,
reference masks, annotations, complete parameter CSVs and file lists containing
local paths. Add `--recipe fixed-cell-immunostain` (or another recipe identifier)
to both commands to run one example. Preparation requires fresh project folders.
Dry runs execute real CPU stages and check known outputs, writing JSON/CSV reports
and exact command logs. Neural segmentation, label-free inference and neural model
fitting are explicitly not run. See [all example checks and GUI instructions](workflows/training/index.md#run-the-follow-along-examples).

## Execution styles

The pipeline supports three execution styles, all converging on the same engine:

1. **Headless batch mode** — `bfs batch params.csv file_list.csv`; CSV-first production processing for many files.
2. **CSV-backed single-run mode** — `bfs pipeline --params-csv params.csv --input-path input.nd2`; reuse GUI-saved settings for one file or one stage.
3. **Argument-driven direct CLI mode** — `bfs pipeline --input-path input.nd2 --seg-model-nuc /models/.../weights.pth ...`; build the same internal parameter dictionary from CLI flags without requiring a CSV.

`processing_parameters.csv` is a supported serialization format, not the only way to define a run.

---

## Parameter rule: every CSV key is callable from direct CLI

Direct CLI accepts canonical keys from `processing_parameters.csv` as command-line flags. Replace underscores with dashes for shell readability:

```bash
--seg_model_nuc /models/nuclei/best_model.pth
--seg-model-nuc /models/nuclei/best_model.pth
```

These are equivalent. Canonical keys are preferred for scripts and reproducibility because they match the GUI CSV exactly.

To list every callable parameter from the installed package:

```bash
# All parameters, grouped by stage
bfs params

# Parameters for one stage
bfs params --stage segment
bfs params --stage preprocessing
bfs params --stage track
bfs params --stage postprocess

# Search across all stages
bfs params --search cellpose
bfs params --search model
bfs params --search roi
bfs params --search radius

# Machine-readable export
bfs params --stage segment --format csv > segment_cli_parameters.csv
```

`bfs parameters` is an alias for `bfs params`.

Common aliases are also supported for readability:

| Alias | Canonical parameter |
|---|---|
| `--model` | `seg_model_nuc` |
| `--cyto-model` | `seg_model_cyto` |
| `--black-reference` | `blackref_enabled` |
| `--z-attenuation` | `zatt_enabled` |
| `--denoise` | `denoise_enabled` |
| `--method` | `seg_nuclei_method` |
| `--search-radius` | `track_search_radius` |
| `--masks-dir` | `track_masks_folder` |
| `--features-path` | `cls_features_file` |
| `--model-path` | `cls_model_file` |
| `--annotations-path` | `cls_annotations_file` |
| `--classifier-type` | `cls_model_type` |
| `--xy-chunk` | `post_xy_chunk` |
| `--z-chunk` | `post_z_chunk` |

A flag that matches no registered parameter is not rejected: it is stored under its own name and nothing reads it. Check unfamiliar names with `bfs params --search <name>` before relying on them, and confirm the run with `--save-params-csv`.

`--channel` takes a channel index (`--channel 1`) or a channel name (`--channel H2B`). A name is
matched case-insensitively against the `ch<i>_name` parameters, then against the channel names
the input file reports; the matching index fills `nuclei_channel_index`,
`seg_nuclei_channel_index`, `seg_input_channel_index`, `seg_roi_source_channel_index` and
`track_mask_channel_index`. Direct mode leaves `ch<i>_name` blank unless you pass it
(`--ch1-name H2B`), so for an input that reports no names, such as a TIFF folder without embedded names,
pass the index or a `--ch<i>-name`. A name that matches nothing is an error that lists the known
names. With `--params-csv`, `--channel` is ignored like other direct flags.

An explicit `--nuclei-channel-index` (or its older spellings `--seg-nuclei-channel-index` and
`--seg-input-channel-index`) beats `--channel` and fills the same five keys, so segmentation,
which reads `nuclei_channel_index`, and tracking's mask channel both use it:
`--channel 1 --nuclei-channel-index 2` segments and tracks channel 2. Pass
`--track-mask-channel-index` or `--seg-roi-source-channel-index` to set those two apart; they are
applied last. Two nuclei-channel spellings that name different channels are an error.

---

## Custom Cellpose models from CLI

BFS2 supports fine-tuned Cellpose model files. The GUI auto-discovers them with the same model-discovery convention used for label-free models.

### Supported model folder layouts

Recommended variant layout for multiple training runs:

```text
models/segmentation_models/
  Nikon_40x_WI/
    nuclei/
      H2B_3D_best/
        H2B_3D_best.pth
    cell/
      CAAX_3D_best/
        CAAX_3D_best.pth
  CSUW1_40x_WI/
    nuclei/
      H2B_round2/
        H2B_round2.pth
    cell/
      CAAX_round2/
        CAAX_round2.pth
```

Flat layout for a single training run:

```text
models/segmentation_models/
  nuclei/
    H2B_3D_best/
      H2B_3D_best.pth
  cell/
    CAAX_3D_best/
      CAAX_3D_best.pth
```

The GUI discovers these folders and stores the resolved weights-file path in `seg_model_nuc` or `seg_model_cyto`. Direct CLI can call the same model file explicitly.

### Safest direct CLI pattern: pass the resolved weights file

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-nuclei-method 3d_flows \
  --seg-nuclei-flow-threshold 0.0 \
  --seg-nuclei-cellprob-threshold 0.0 \
  --seg-nuclei-flow3d-smooth-z 3.0 \
  --seg-nuclei-flow3d-smooth-xy 0.0 \
  --seg-roi-enable true \
  --seg-enable-merged true \
  --gpu
```

For dual nuclei/cell segmentation with separate fine-tuned models:

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --seg-run-nuclei true \
  --seg-run-cyto true \
  --nuclei-channel-index 1 \
  --cyto-channel-index 0 \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-model-cyto /models/segmentation_models/Nikon_40x_WI/cell/CAAX_3D_best/CAAX_3D_best.pth \
  --seg-nuclei-method 3d_flows \
  --seg-cell-method 3d_flows \
  --seg-filter-cyto-by-nuclei true \
  --gpu
```

### Record the discovery context too

When you are using bundled/auto-discovered model folders, include the model root and variant in the CLI run for provenance. The actual model used should still be `seg_model_nuc` / `seg_model_cyto`.

```bash
bfs pipeline \
  --input-path /data/experiment_001.nd2 \
  --output-dir /analysis/experiment_001 \
  --stages preprocess,segment,features,track \
  --channel 1 \
  --channels 0,1 \
  --cellpose-model-dir /models/segmentation_models \
  --cellpose-variant Nikon_40x_WI \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-model-cyto /models/segmentation_models/Nikon_40x_WI/cell/CAAX_3D_best/CAAX_3D_best.pth \
  --seg-run-nuclei true \
  --seg-run-cyto true \
  --save-params-csv /analysis/experiment_001/configs/processing_parameters.csv
```

In Docker/Beaker, if `BFS2_MODELS_DIR` is set and a model directory starts with `models/`, the model-discovery helpers rebase relative `models/...` paths onto that mounted model root. For fully reproducible CLI scripts, absolute model-weight paths remain the least ambiguous option.

### Weights from a URL

`seg_model_nuc` and `seg_model_cyto` also take an `https://`, `http://` or `s3://` URL of a weights file (a presigned https URL works too). This is how a shipped recipe names custom weights: `--seg-model-nuc "https://example-bucket.s3.amazonaws.com/models/H2B_3D_best#sha256=<64 hex digits>"`. On first use BFS2 downloads the file once into the Cellpose model cache (`$CELLPOSE_LOCAL_MODELS_PATH`, else `~/.cellpose/models`), under `bfs2_url_models/<12 hex of the URL>/<file name>`. It writes to a temporary name and renames the file only when the download is complete. Later runs reuse that copy without the network. The optional `#sha256=` fragment pins the file: if a download, or a cached copy whose size or modification time changed, does not match it, BFS2 refuses it and uses nothing. Without the fragment, the log records the sha256 of the file that was loaded. An `s3://` URL uses your AWS credentials when you have them and reads anonymously otherwise. The segmentation checks (and `bfs_check_setup`) refuse a malformed URL, or one that is neither cached nor reachable, before any work starts. `bfs train --base-model` does not download: pass it the cached file.

---

## Fine-tuning custom models with bfs train

`bfs train` fine-tunes a Cellpose model from your own 3D masks; `bfs train_sweep` runs a learning-curve sweep across training-set sizes. See the [Fine-Tuning Cellpose Models](cellpose-finetuning.md) guide for the full walkthrough — this is the flag reference.

Pairs are discovered from the filesystem: a mask `<stem>_masks.tif` pairs with image `<stem>.tif` (nuclei) or `<stem>_nuclei.tif` + `<stem>_cell.tif` (cell). The saved weights land at `<output-dir>/training/<model-name>/models/<model-name>` — pass that to `bfs segment --seg-model-nuc` / `--seg-model-cyto`.

```bash
bfs train \
  --dataset-dirs /data/finetune/exp_a,/data/finetune/exp_b \
  --compartment nuclei \
  --base-model cpsam \
  --model-name H2B_3D_v1 \
  --anisotropy 3 \
  --total-slices 800 --frac-xy 0.5 --frac-yz 0.25 --frac-xz 0.25 \
  --min-objects-per-slice 3 --max-objects-per-slice 60 \
  --eval-mode both \
  --n-epochs 100 \
  --output-dir /analysis/finetune \
  --gpu
```

| Flag | Purpose |
|------|---------|
| `--dataset-dirs` | Comma-separated directories of paired image/mask TIFFs (pooled). |
| `--masks-dir` | Separate ground-truth mask tree in the BFS layout (e.g. `.../segmented/<variant>_3d_flows`); each image is found in a dataset dir at the same scene subpath and stem. Empty = masks sit next to the images. |
| `--channel` | Keep only files whose name carries `_C<n>_`. `-1` (default) reads `nuclei_channel_index` (or `cyto_channel_index` for `cell`) from each dataset dir's project. |
| `--compartment` | `nuclei` (single image) or `cell` (nuclei+cell composited). |
| `--base-model` | Built-in (`cpsam`, `cpsam_v2`, `cpdino`, `cpdino-vitb`) or a custom model path. |
| `--base-models` | Compare several base models on the same staged set (comma-separated, or `all`); writes `model_sweep_results.csv`. |
| `--model-name` | Name for the saved fine-tuned model. |
| `--anisotropy` | Z/XY spacing ratio; governs YZ/XZ plane resampling. |
| `--planes` | Planes to slice (default `YX,YZ,XZ`). |
| `--min-objects-per-slice` / `--max-objects-per-slice` | Drop slices outside the object-count range (max `0` = no upper bound). |
| `--total-slices` | Global cap on staged slices across all FOVs (`0` = keep all). |
| `--frac-xy` / `--frac-yz` / `--frac-xz` | Target plane composition of the selection. |
| `--skip-class` / `--boost-class` | Class rules (e.g. `"apoptosis>3"`, `"metaphase>=2"`) using `classification/predictions.csv`; boost = prioritized sampling. |
| `--frac-class` | Target fraction containing a class, e.g. `"metaphase>=1:0.3"`. |
| `--classification-csv` / `--class-min-confidence` | Explicit predictions CSV and confidence gate. |
| `--test-split` | Fraction of source volumes held out for evaluation. |
| `--eval-mode` | `slice` (2D AP), `volume` (3D `do_3D` AP, with per-object depth/CNR breakdown), or `both`. |
| `--n-epochs` / `--learning-rate` / `--weight-decay` / `--batch-size` | Training hyperparameters. |
| `--gpu` / `--training-gpu-device` | Use GPU; device index for the training step. |
| `--eval-gpu-devices` | Comma-separated GPU ids to spread evaluation (and `--base-models` runs) across; empty = the training device. |
| `--reuse-staged` | Reuse slices already staged under `--output-dir` instead of re-slicing. |
| `--dry-run` | Stage the dataset and write `training_set.csv` without training. |

Learning-curve sweep (single-GPU training; independent per-size runs spread across `--gpu-devices`):

```bash
bfs train_sweep \
  --dataset-dirs /data/finetune/exp_a,/data/finetune/exp_b \
  --sizes 0.1,0.25,0.5,1.0 \
  --base-model cpsam \
  --model-name H2B_3D \
  --eval-mode volume \
  --gpu-devices 0,1,2,3 \
  --output-dir /analysis/finetune
```

### Label-free models (`bfs train_labelfree`, `bfs train_labelfree_select`, `bfs make_labelfree_project`)

`bfs train_labelfree` trains or fine-tunes a brightfield-to-fluorescence model. In project mode
(`--project-dirs` and/or `--training-csv`) the brightfield input and the `--compartment` target
(`nuclei` or `cell`) are read from each project's `processing_parameters.csv`; `--fl-source` picks the
`raw` or `preprocessed` target channel. `--init <ckpt>` fine-tunes from a checkpoint and
`--init scratch` starts the default DynUNet from random weights. The output model directory
(`<model_name>_epoch<NNN>.ckpt` plus `config.yaml`) is what label-free preprocessing loads.

`--temporal-context k` trains a model that predicts timepoint t from the brightfield frames t-k..t+k
of the same scene (the edge frame repeats at the first and last timepoint). Every stem needs its
neighbouring timepoints in its brightfield folder, and a single-frame `--init` checkpoint is widened
with zero weights on the new frames, so training starts from exactly the single-frame model. The
checkpoint records k, and preprocessing refuses to run it unless `lf_temporal_context` is the same k.
On the one time-lapse plate where it was measured, k = 1 gave no gain over k = 0
([result](workflows/training/labelfree-finetune-nuclei.md#temporal-context-result)); the default is 0.

`bfs make_labelfree_project <source_project> <output_project>` writes a training project from one position
of a preprocessed time-lapse project. `--model-voxel-z-um` resamples the brightfield and the target along z
to the spacing the model was trained at (predict with `lf_model_voxel_z_um` set to the same value).
`--tracks-dir` (the position's tracked folder) turns the tracked masks into gold masks and every division into
rows of `classifier_predictions/track_divisions/predictions.csv`, which `--oversample-fraction` and
`--mitotic-centered-fraction` read. `--dim-to-mean` with `--camera offset,gain,read_noise` writes a copy
whose brightfield is dimmed with a camera model.

Three options follow from it. All are off by default.

| Option | What it does |
|---|---|
| `--noise-aug True` | Dims each training tile with probability `--noise-aug-prob` by a factor drawn log-uniformly from `--noise-aug-f-range`, on the recorded camera counts. Needs `--noise-aug-camera offset,gain,read_noise` (measured on your camera; there is no default) and `--noise-aug-native-dirs` (the folders holding each training frame's recorded brightfield, checked against the training input). Tile sampling and temporal context 0 only. |
| `--holdout-copy-dirs a,b` | Selects the checkpoint on the mean of the held-out loss and the loss on each copy of the held-out frames (for example dimmed copies from `make_labelfree_project`). Writes `holdout_copies_loss.csv`. |
| `--ema-decay d` | Keeps an exponential moving average of the weights, updated after every optimizer step. The held-out loss, the checkpoint selection, the epoch snapshots and the saved checkpoint use the averaged weights; the raw weights' held-out loss is written beside it in `ema_heldout_loss.csv`. |

At prediction, the `lf_tta` setting (`none` or `d4_xy`) averages the prediction over the 8 flips and
90-degree rotations of the Y/X plane, at 8 times the prediction time.

`bfs train_labelfree_select` fine-tunes each checkpoint in `--ckpts` (plus a from-scratch model unless
`--include-scratch=False`) on the same data and split, spreads the runs over `--gpu-devices`, and ranks
them by held-out quality (`--criterion`, default `pearson`) in
`<output_dir>/training/<model_name>_selection/model_selection.csv`.

```bash
bfs train_labelfree --project-dirs /data/plates/P1,/data/plates/P2 --compartment nuclei \
  --init /zoo/nuclei/anm.ckpt --output-dir /analysis/lf --model-name lf_nuclei
bfs make_labelfree_project /data/plates/P3 /analysis/lf_p3_s1 --scene P3_S1 --model-voxel-z-um 0.5 \
  --tracks-dir /data/plates/P3/tracked/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/P3_S1
bfs train_labelfree_select --project-dirs /data/plates/P1 --compartment cell \
  --ckpts /zoo/cell/acm_v2.ckpt,/zoo/cell/acm_v3.ckpt --gpu-devices 0,1 --output-dir /analysis/lf
```

Both commands take many more flags (loss, augmentation, sampling, evaluation); `bfs train_labelfree --help`
lists them, and [Label-free fine-tuning (nuclei)](workflows/training/labelfree-finetune-nuclei.md) walks
through a full run, including a [time-lapse plate](workflows/training/labelfree-finetune-nuclei.md#fine-tuning-to-a-time-lapse-plate-the-2026-11-models).

---

## Full single-file pipeline from CLI args

```bash
bfs pipeline \
  --input-path /data/experiment_001.nd2 \
  --output-dir /analysis/experiment_001 \
  --stages preprocess,segment,features,track \
  --scene 0 \
  --tp-range 1-50 \
  --channel 1 \
  --channels 0,1 \
  --ch0-name CAAX \
  --ch1-name H2B \
  --blackref-enabled true \
  --blackref-mode image \
  --br-path /data/experiment_001_BR.nd2 \
  --zatt-enabled true \
  --zatt-z-model exp \
  --zatt-time-model auto \
  --denoise-enabled true \
  --denoise-model denoise_cyto3 \
  --seg-run-nuclei true \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-nuclei-method 3d_flows \
  --seg-roi-enable true \
  --seg-enable-merged true \
  --feat-channels 0,1 \
  --feature-output-format parquet \
  --track-method overlap \
  --track-search-radius auto \
  --track-physical-units true \
  --track-search-radius-um 25.0 \
  --voxel-xy-um 0.16 \
  --voxel-z-um 0.5 \
  --gpu \
  --save-params-csv /analysis/experiment_001/configs/processing_parameters.csv
```

---

## Stage-specific direct command examples

Each stage accepts canonical keys for that stage, plus shared IO/runtime keys such as `raw`, `project_root`, `scene`, `tp_range`, `channel_count`, channel names, voxel sizes, GPU controls, and skip/debug options.

### 1. IO / load-data / project setup keys

These are typically used with `bfs pipeline` or exported to CSV. They define the input and metadata context for downstream stages.

```bash
bfs pipeline \
  --input-path /data/experiment_001.nd2 \
  --output-dir /analysis/experiment_001 \
  --stages preprocess \
  --input-mode "Single Path" \
  --scene 0 \
  --tp-range 1-50 \
  --channel-count 2 \
  --ch0-name CAAX \
  --ch1-name H2B \
  --nuclei-channel-index 1 \
  --cyto-channel-index 0 \
  --voxel-xy-um 0.16 \
  --voxel-z-um 0.5
```

List all IO/load-data keys:

```bash
bfs params --stage io
bfs params --stage load_data
bfs params --stage metadata
```

### 2. Preprocessing

```bash
bfs preprocess \
  --input-path /data/experiment_001.nd2 \
  --output-dir /analysis/experiment_001 \
  --channels 0,1 \
  --scene 0 \
  --tp-range 1-50 \
  --black-reference true \
  --blackref-mode image \
  --br-path /data/experiment_001_BR.nd2 \
  --blackref-channels all \
  --z-attenuation true \
  --zatt-z-model exp \
  --zatt-time-model auto \
  --zatt-max-gain 10.0 \
  --denoise true \
  --denoise-model denoise_cyto3 \
  --denoise-eval-mode 3d \
  --denoise-norm percentile \
  --denoise-p-low 1.0 \
  --denoise-p-high 99.0 \
  --save-raw true \
  --gpu
```

List preprocessing and denoising keys:

```bash
bfs params --stage preprocessing
bfs params --stage denoise
bfs params --search zatt
bfs params --search blackref
bfs params --search label_free
```

### 3. Segmentation: nuclei-only

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --seg-run-nuclei true \
  --seg-run-cyto false \
  --seg-nuclei-input-source "Raw Denoised" \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-nuclei-method 3d_flows \
  --seg-nuclei-flow-threshold 0.0 \
  --seg-nuclei-cellprob-threshold 0.0 \
  --seg-nuclei-min-size 1000 \
  --seg-nuclei-flow3d-smooth-z 3.0 \
  --seg-nuclei-flow3d-smooth-xy 0.0 \
  --seg-flow-enable-percentile-stretch true \
  --seg-flow-percentile-low 1.0 \
  --seg-flow-percentile-high 90.0 \
  --seg-roi-enable true \
  --seg-roi-threshold-method percentile \
  --seg-roi-percentile-value 95.0 \
  --seg-roi-padding 1,10,10 \
  --seg-enable-merged true \
  --seg-merged-volume-threshold 2.0 \
  --seg-merged-score-threshold 0.4 \
  --seg-skip-if-exists false \
  --gpu
```

Two segmentation keys change which masks come out for the same model and thresholds:

- `seg_tile_grid` (default `anchored`) lays Cellpose tiles on a fixed lattice at absolute coordinates, so content that moves with its crop gets the same masks. `cellpose` restores Cellpose's own tiling over the ROI crop, which reproduces the masks of BFS releases from before `anchored` became the default. `--seg-tile-grid-halo true` (anchored only) also makes the masks independent of where the ROI is cut, at about 3x the network time.
- `seg_boundary_mode` (default `none`) decides how nuclei and cell masks are reconciled: `shave` nuclei, `reassign` nuclei, `expand_cells` to contain their matched nuclei, or `none`.

Use `--seg-nuclei-method 3d_flows` or `2d_stitched` to choose the method (default `3d_flows`).
`--use-3d true` / `--use-3d false` and `--method` set the same key. Without `--use-3d` the
method comes from `--seg-nuclei-method`; passing both with different methods is an error.

### 4. Segmentation: nuclei + cell

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --seg-run-nuclei true \
  --seg-run-cyto true \
  --nuclei-channel-index 1 \
  --cyto-channel-index 0 \
  --seg-nuclei-input-source "Raw Denoised" \
  --seg-cell-input-source "Fixed Offset Corrected" \
  --seg-model-nuc /models/segmentation_models/Nikon_40x_WI/nuclei/H2B_3D_best/H2B_3D_best.pth \
  --seg-model-cyto /models/segmentation_models/Nikon_40x_WI/cell/CAAX_3D_best/CAAX_3D_best.pth \
  --seg-nuclei-method 3d_flows \
  --seg-cell-method 3d_flows \
  --seg-cell-flow-threshold 0.0 \
  --seg-cell-cellprob-threshold 0.0 \
  --seg-cell-min-size 2000 \
  --seg-filter-cyto-by-nuclei true \
  --gpu
```

### 5. Segmentation: Nellie structure segmentation

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --seg-run-nuclei false \
  --seg-structure-enable true \
  --seg-structure-input-source "Raw (no preprocessing)" \
  --seg-structure-channel-index 0 \
  --seg-structure-model nellie \
  --seg-nellie-device auto \
  --seg-nellie-low-memory false \
  --seg-nellie-filter-min-radius-um 0.25 \
  --seg-nellie-filter-max-radius-um 1.0 \
  --voxel-xy-um 0.16 \
  --voxel-z-um 0.5
```

List all segmentation keys:

```bash
bfs params --stage segment
bfs params --search cellpose
bfs params --search nuclei
bfs params --search cyto
bfs params --search nellie
bfs params --search merged
bfs params --search roi
```

### 6. Feature extraction

```bash
bfs features \
  --masks-dir /analysis/experiment_001/segmented/Raw_Crop_3d_flows \
  --raw-dir /analysis/experiment_001/preprocessed/Raw_Crop \
  --channels 0,1 \
  --output-dir /analysis/experiment_001 \
  --feat-channels 0,1 \
  --feature-output-format parquet \
  --measurements intensity,shape,texture \
  --voxel-xy-um 0.16 \
  --voxel-z-um 0.5 \
  --gpu
```

List feature keys:

```bash
bfs params --stage features
bfs params --search feature
bfs params --search cp_
```

### 7. Classification

```bash
bfs classify \
  --features-path /analysis/experiment_001/features/Raw_Crop_features.parquet \
  --model-path /models/classification/EMT_classifier/classifier.pkl \
  --classifier-type random_forest \
  --output-dir /analysis/experiment_001 \
  --gpu
```

The classify flags set the `cls_*` keys the stage reads:

| Flag | Parameter |
|---|---|
| `--features-path` | `cls_features_file` |
| `--model-path` | `cls_model_file` |
| `--annotations-path` | `cls_annotations_file` |
| `--classifier-type` | `cls_model_type` |

`--features-path` (or `--cls-features-file`) is required in direct mode. `--classifier-type` takes a
classifier the trainer has registered (`random_forest`, `gradient_boosting`, `logistic_regression`,
`svm`, ... and `xgboost` / `lightgbm` when installed) or one of the request names `gradient_boost`,
`logistic`, `ridge`; anything else is rejected before the run. Predictions are written to
`classification/predictions.csv`.

The GUI discovers classifier models as top-level `.pkl` files and one-level nested `name/classifier.pkl`
layouts under `classification_model_dir`; on the command line pass the resolved file.

To train one classifier pooled across several projects, see `bfs classify_multi` under
[More commands](#more-commands).

List classification keys:

```bash
bfs params --stage classification
bfs params --search classification
bfs params --search classifier
```

### 8. Tracking

```bash
bfs track \
  --masks-dir /analysis/experiment_001/segmented/Raw_Crop_3d_flows \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --track-method overlap \
  --track-search-radius auto \
  --track-search-radius-um 25.0 \
  --track-physical-units true \
  --track-gap-closing true \
  --track-gap-frames 2 \
  --track-max-gap 3 \
  --track-min-length 3 \
  --track-mitosis-detection true \
  --track-allow-division true \
  --track-output-format csv \
  --voxel-xy-um 0.16 \
  --voxel-z-um 0.5 \
  --gpu
```

List tracking keys:

```bash
bfs params --stage track
bfs params --search radius
bfs params --search gap
bfs params --search mitosis
```

### 9. Postprocessing / OME-Zarr / manifests

```bash
bfs postprocess \
  --project-dir /analysis/experiment_001 \
  --output-dir-name ZarrOut \
  --post-chunk-mode fixed \
  --xy-chunk 1024 \
  --z-chunk 64 \
  --clevel 1 \
  --threads 8 \
  --workers 8 \
  --zarr-format 2 \
  --post-include-image-folders true \
  --post-include-mask-folders true \
  --manifest-format yaml \
  --manifest-name experiment_001 \
  --network-base '\\server\share\zarr_outputs' \
  --copy-workers 8
```

The named flags write the `post_*` keys the stage reads (`--output-dir-name` is
`post_output_dir_name`, `--xy-chunk` is `post_xy_chunk`, and so on); any other `post_*` key can be
passed by its own name, as `--post-chunk-mode` and `--post-include-*` are above.
`post_chunk_mode` defaults to `auto` (about 16 MB per chunk), in which case `--xy-chunk` / `--z-chunk`
are not the chunk shape; set `fixed` to use them. `--enable-sharding` and `--shard-z-blocks` need
`--zarr-format 3`. `--overwrite` replaces existing stores. With `--params-csv` the saved CSV supplies
all of these and the flags are ignored.

List postprocessing keys:

```bash
bfs params --stage postprocess
bfs params --search post_
bfs params --search zarr
bfs params --search manifest
```

### 10. Plugins

Plugin parameters are also round-tripped through the same parameter dictionary. Plugin keys follow the convention written by each plugin widget, usually:

```text
plugin_<plugin_id>_<parameter_key>
```

Example pattern:

```bash
bfs pipeline \
  --input-path /data/experiment_001.nd2 \
  --output-dir /analysis/experiment_001 \
  --stages plugins \
  --plugin-selected myplugin \
  --plugin-myplugin-threshold 0.5
```

`plugin_selected` (comma-separated plugin names) decides which plugins the stage runs; the
`plugin_<plugin_id>_*` keys are not registered, so `bfs params` does not list them. Each plugin's
own documentation names its keys.

List plugin-related keys present in the installed parameter schema:

```bash
bfs params --search plugin
```

---

## CSV-backed single-file/stage mode

For a single input file using a GUI-saved CSV, use `bfs pipeline --params-csv`. This keeps the CSV as the source of truth but overrides the input file for that run.

```bash
bfs pipeline \
  --params-csv /path/to/project/configs/processing_parameters.csv \
  --input-path /path/to/input.nd2 \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track \
  --gpu
```

Stage-specific commands also accept `--params-csv`:

```bash
bfs preprocess --params-csv /path/to/project/configs/processing_parameters.csv --input-path /path/to/input.nd2
bfs segment --params-csv /path/to/project/configs/processing_parameters.csv --input-path /path/to/input.nd2
bfs features --params-csv /path/to/project/configs/processing_parameters.csv
bfs classify --params-csv /path/to/project/configs/processing_parameters.csv
bfs track --params-csv /path/to/project/configs/processing_parameters.csv
bfs postprocess --params-csv /path/to/project/configs/processing_parameters.csv
```

When `--params-csv` is supplied, the saved CSV is the parameter source. Direct CLI flags are ignored except for runtime routing arguments such as `--input-path`, `--dataset-csv`, `--output-dir`, `--stages`, `--gpu`, and `--verbose`; `--save-params-csv` is ignored too. To change one value for one run, copy the CSV and edit the copy.

### 11. Profiling (Cell Painting plates)

`bfs profile` turns a plate project's feature table into well-level profiles and scores the
retrieval tasks of Abdelmoula et al. (Nature Methods 2026): PNSB (a compound retrieves itself in
other batches), PNSBW (and at other well positions) and NSCB (other compounds with the same
target). It needs the plate columns from the features stage (`feat_plate_metadata_csv`) and the
`profiling` extra (`pip install 'bfs2[profiling]'`: copairs, pycytominer, umap-learn). Harmony is
in the separate `harmony` extra because harmonypy is GPL-3.0.

```bash
# the project's prof_* rows, outputs in <project>/profiling/
bfs profile /analysis/plate_001

# override rows for one run: SSL embeddings with the paper's full correction recipe
bfs profile /analysis/plate_001 --prof_feature_families=emb --prof_corrections=sphering,mad,harmony

# inside a batch run, after features
bfs batch --params_csv plate_params.csv --dataset_csv plate_sites.csv --stages segment,features,profiling --output_dir /analysis/plate_001
```

Key rows: `prof_feature_families` (`cp`, `gpu`, `emb` or `all`), `prof_aggregation_level`
(`well`/`site`), `prof_corrections` (any of `sphering,mad,harmony`, always run in the paper's
order; `none` for none), `prof_perturbation_column` (comma-separated, first non-empty wins),
`prof_batch_column`, `prof_control_column`/`prof_control_label` (control wells fit the sphering
and are never retrieved), `prof_annotation_column` (NSCB target), `prof_tasks`. `bfs params
--search prof_` lists them all. Outputs: `profiles.parquet`, `metrics_summary.csv`,
`map_<task>.csv`, `ap_<task>.parquet`, `PNSB_by_batch_count.csv`, `embedding_<umap|tsne>.csv`
and `profiling_manifest.json`.

### Precedence rules in CSV-backed mode

- Explicit `--dataset-csv` forces true batch mode.
- Explicit `--input-path` overrides a saved `file_list_csv` for one-off single-file runs.
- If no `--input-path` is supplied and the saved config contains `file_list_csv`, the command delegates to `bfs batch`.
- If `--output-dir` is left as `project`, BFS2 uses `project_root` from the saved CSV when available.

---

## `processing_parameters.csv`

The GUI writes parameters to:

```text
{project}/configs/processing_parameters.csv
```

The file format is:

```csv
Parameter,Value,Stage,Description
```

Examples of current parameter key families:

| Stage | Current key prefixes / examples |
|---|---|
| IO / project | `raw`, `input_mode`, `project_root`, `scene`, `tp_range`, `file_list_csv` |
| Channels / metadata | `channel_count`, `ch0_name`, `nuclei_channel_index`, `voxel_xy_um`, `voxel_z_um`, `anisotropy_ratio` |
| Preprocessing | `blackref_enabled`, `blackref_mode`, `br_path`, `zatt_enabled`, `zatt_z_model`, `denoise_enabled`, `label_free_enabled` |
| Segmentation | `seg_run_nuclei`, `seg_run_cyto`, `seg_model_nuc`, `seg_model_cyto`, `cellpose_model_dir`, `cellpose_variant`, `seg_nuclei_method`, `seg_cell_method`, `seg_tile_grid`, `seg_boundary_mode`, `seg_roi_enable`, `seg_structure_enable`, `seg_structure_model`, `seg_nellie_*`, `seg_enable_merged` |
| Features | `feat_channels`, `feature_output_format`, `feat_cp_enabled`, `cp_enable_intensity`, `cp_enable_texture`, `feat_gpu_basic_enabled` |
| Classification | `cls_model_type`, `cls_model_file`, `cls_features_file`, `cls_annotations_file`, `classify_use_gpu`, `classification_model_dir` (GUI model discovery) |
| Tracking | `track_method`, `track_search_radius`, `track_physical_units`, `track_masks_folder`, `track_gap_frames`, `track_output_format`, `track_skip_existing` |
| Postprocessing | `post_zarr_export`, `post_output_dir_name`, `post_chunk_mode`, `post_xy_chunk`, `post_z_chunk`, `post_zarr_format`, `post_network_base`, `post_manifest_format` |

Direct CLI can export the effective parameter set:

```bash
bfs pipeline ... --save-params-csv /analysis/experiment_001/configs/processing_parameters.csv
```

---

## Dataset/file-list CSV

`bfs batch` accepts a dataset CSV with one row per input file or scene.

Required path column: one of `scene_path`, `path`, `file_path`, or `input_path`.

Common optional per-row override columns:

```csv
path,scene,tp_start,tp_end,channels,br_path,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max
/data/exp1/sample1.nd2,0,1,50,0,/data/br/sample1_BR.nd2,10,80,300,1500,400,1600
/data/exp1/sample2.nd2,0,1,50,0,/data/br/sample2_BR.nd2,,,,,,
```

Per-row values override the matching global parameter for that file.

---

## Batch options

```bash
bfs batch <params_csv> <dataset_csv> [options]
```

Common options:

| Option | Meaning |
|---|---|
| `--output-dir` | Project output root. Prefer an absolute path. |
| `--stages` | Comma-separated stages, run in the order preprocess, segment, features, classify, track, plugins, postprocess. Default `preprocess,segment,features,classify,track`. |
| `--gpu` / `--nogpu` | Enable or disable GPU execution where supported (`--gpu=False` also works; `--no-gpu` does not). |
| `--verbose` | Print more detailed console output. |
| `--shard-index` | Process one shard of the dataset, 0-based. Read from `BEAKER_REPLICA_RANK` when not set. |
| `--num-shards` | Total number of dataset shards. Read from `BEAKER_REPLICA_COUNT` when not set. |
| `--force` | Clear the completion checkpoints of the selected stages first, so they re-run instead of resuming. |

`bfs batch` resumes on its own. Each finished file and stage writes a marker under
`<output-dir>/.checkpoints/<stage>/`, and a re-run with the same output directory skips those, printing
`Resuming from checkpoints` with a count per stage. A marker carries a hash of the parameters its stage
reads, so editing one stage's own parameters re-runs that stage without discarding the others. `bfs pipeline` and the
single-stage commands do not checkpoint.

Manual sharding example:

```bash
bfs batch params.csv dataset.csv --shard-index 0 --num-shards 4 --output-dir /project
bfs batch params.csv dataset.csv --shard-index 1 --num-shards 4 --output-dir /project
bfs batch params.csv dataset.csv --shard-index 2 --num-shards 4 --output-dir /project
bfs batch params.csv dataset.csv --shard-index 3 --num-shards 4 --output-dir /project
```

---

## Docker and Beaker usage

The Docker and Beaker workflows use the same `bfs batch` command internally:

```bash
bfs beaker spec params.csv dataset.csv \
  --gpu-count 8 \
  --num-nodes 4 \
  --stages preprocess,segment,features,track

bfs beaker submit beaker-spec.yaml
bfs beaker status <experiment_id>
```

`bfs beaker hello --cluster <cluster> --budget <budget>` submits a hello-world job to check Beaker
auth, workspace and cluster access before a real run. `bfs beaker submit --dry-run` validates a spec
without submitting it. `bfs beaker train-spec "<bfs subcommand and flags>" --projects-source <dataset>
--zoo-source <dataset>` writes a spec that runs a training command (for example `train_labelfree_select`)
in the container instead of `bfs batch`. See [Docker and Beaker](docker-beaker.md).

For local Docker:

```bash
docker run --gpus all \
  -v /path/to/project:/project \
  -v /path/to/data:/data:ro \
  -v /path/to/models:/models:ro \
  -e BFS2_MODELS_DIR=/models \
  ghcr.io/allencell/bfs2-gpu:latest \
  batch /project/configs/processing_parameters.csv /project/paths_csv/file_list.csv \
  --output-dir /project \
  --stages preprocess,segment,features,track
```

---

## Output expectations

All CLI modes are designed to use the same effective parameter model and standard output layout. Do not expect byte-for-byte identical files across runs because timestamps, run IDs, logging, GPU nondeterminism, and skip-existing behavior can differ.

Expected reproducibility target:

- same effective parameters
- same stage selection
- same input files/scenes/timepoints
- same output folder layout
- comparable masks, features, tracks, zarrs, and manifests

---

## Analytics (cross-run feature catalog)

The `bfs analytics` subcommands manage the global feature catalog that pools
runs from multiple `output_dir`s into a shared store for ML training and
cross-run queries. See `workflows/analytics.md` for full details.

```bash
bfs analytics list                                 # all registered runs
bfs analytics list --tag cohort:hela               # filter by tag
bfs analytics register run_001 /path/to/features   # manual registration
bfs analytics tag run_001 cohort:hela,batch:may    # add tags (--replace to overwrite)
bfs analytics untag run_001 batch:may              # remove tags
bfs analytics tags                                 # every tag and its runs
bfs analytics unregister run_001                   # drop from the catalog (files are kept)
bfs analytics export-training-set \
    --tag cohort:hela --output train.parquet \
    --union-mode by_name
```

By default the catalog lives at `~/.bfs2/catalog`. Resolution precedence
(highest to lowest):

1. `--catalog-dir` CLI flag
2. `analytics_catalog_dir` in `processing_parameters.csv`
3. `BFS2_CATALOG_DIR` environment variable
4. `~/.bfs2/catalog` (default)

The legacy per-project `bfs query` command remains available for ad-hoc SQL
on a single project's features directory:

```bash
bfs query project/ --sql "SELECT * FROM run_001 WHERE area > 100"
bfs query project/ --run-id run_001 --limit 50 --output csv     # table (default), csv or json
```

---

## Presets (validated recipes)

A *recipe* is the processing settings of a successful run, saved by the Claude assistant and
validated by you in its Claude window. Once a validated recipe has run cleanly again (at
least two runs ok and no failures by default, set under `preset` in the store's
`config.json`), it becomes a *preset* you can run without the assistant:

```bash
bfs presets                                                         # list them
bfs presets --apply lumenoid_40x --params-csv project/configs/processing_parameters.csv
bfs batch project/configs/processing_parameters.csv project/paths_csv/file_list.csv --output-dir project
```

`--apply` writes the preset's processing settings and `recipe_id` into the CSV (with a
backup). The input, channel roles, calibration and crop box stay as they are, so set those
for your data first. The OME-Zarr outputs of the run record the recipe, the settings changed
since it was applied, and a digest of the parameters, under `bfs.run` in their metadata.
The store is `~/.bfs/memory` unless `BFS_MEMORY_DIR` names another folder; see
[the Claude assistant](claude-assistant.md#recipes-settings-reused-across-sessions).

## Shipped recipes (training-guide examples)

A shipped recipe binds a [training guide](workflows/training/index.md)'s settings to its example
dataset (`s3://` inputs) through two file lists: `file_list.csv` holds one scene to test the
settings on, and `file_list_full.csv` every scene and timepoint of the example files. The library
in `bfs2/recipe_library/` holds ten, some with named extra examples, listed in [the training guides](workflows/training/index.md#shipped-recipes-bound-to-real-example-data).
`bfs recipes` lists, checks and prepares them:

```bash
bfs recipes list                                              # status, evidence, example data
bfs recipes check 40x-spinning-disk-seg-track                 # read each one-scene input's metadata; exit 1 if one fails
bfs recipes check 40x-spinning-disk-seg-track --full          # the same for every file of the full list
bfs recipes check 40x-spinning-disk-seg-track --example laser-power   # a named example's files
bfs recipes prepare 40x-spinning-disk-seg-track my-40x        # project + both file lists + examples/<name>/; prints a bfs batch command for each
```

Guide authors also use `bfs recipes draft <guide> --uris s3://...` (start a draft from the
guide's starter preset) and `bfs recipes export <recipe> --as-id <guide>` (ship a recipe
they validated, with its evidence; `--notes-from <project>` adds that project's notes to the
guidance the assistant follows). Both write into the `bfs2/recipe_library` of the
checkout that is imported. `bfs assistant_mcp --project <folder>` serves the Claude
window's tools over stdio for a Claude Code session. See
[the Claude assistant](claude-assistant.md#recipes-shipped-with-bfs2).

## Assistant memory (moving it to another workstation)

The Claude assistant's memory store (`BFS_MEMORY_DIR`, default `~/.bfs/memory`) holds its notes
for all projects, the recipes, the run logs they are validated by, and known-bad settings:

```bash
bfs memory where                       # where the store is and what it holds
bfs memory export my_bfs_memory.zip    # one zip with everything above
bfs memory merge my_bfs_memory.zip     # on the new workstation: merge, never overwrite
```

`merge` skips what is already there, keeps a file that differs from the bundle and names it,
and replaces a recipe only with a newer state of the same recipe. A project's own notes stay in
its folder. To keep one store in step across workstations instead, point `BFS_MEMORY_DIR` at a
synced folder, a network share or a private git clone; see
[Moving memory between your workstations](claude-assistant.md#moving-memory-between-your-workstations).

## Timelapse interval profiling (ND2 and CZI)

The interval a file reports in its metadata (ND2 `TimeLoop.dPeriod`, shown in the
UI as the time interval; CZI `Interval/Increment`) is the interval the
acquisition was *configured* with. When a stack takes longer to acquire than that
period, the acquisition software starts the next timepoint late and keeps
advertising the configured period, so the nominal interval overstates the
temporal resolution of the data.

`bfs profile-timing` reads the acquisition times the microscope actually
recorded — from the ND2 `CustomData|AcqTimesCache!` chunk, or from CZI subblock
metadata — and reports what the run did:

| Format | Timing record | Cost |
|---|---|---|
| ND2 | the `AcqTimesCache!` chunk — one float64 elapsed ms per frame | one small chunk read per file |
| CZI | the `TimeStamps` (`CZTIMS`) attachment — a bare array of seconds | two small reads, whatever the file's size |
| CZI (fallback) | `METADATA/Tags/AcquisitionTime` — a wall-clock stamp in each subblock's own metadata, sampled from the first subblock of each timepoint | the subblock directory, plus one read per timepoint of the profiled scene |

The report names which record it used (`Measured from:`), and the CSV carries it
in a `source` column.

```bash
bfs profile-timing experiment.nd2                       # scene 0
bfs profile-timing experiment.czi --scene all
bfs profile-timing D:\Timelapses --scene 0 --output-csv timing.csv
bfs profile-timing file_list.csv --output-csv timing.csv        # a BFS file list
bfs profile-timing manifest.csv --path-column "File Path (Local VAST)"
```

A `.csv` input is read as a file list or FMS manifest. **Each row is read from the
fastest source it has**, in this order:

1. the VAST mount path — `File Path (Local VAST)` or `local_path`
2. `scene_path`, `path`, `file_path`, `input_path` (the order `bfs batch` uses)
3. `cloud_path`

The fallback is per row, not per file, because FMS leaves the local path empty
for files whose content-store leaf never materialized on `/allen` — so one
manifest can read most files off the share and stream the rest. A `/allen/...`
path is converted to the UNC form (`\\allen\...`) on Windows, which is the form
that mounts there. `--path-column` pins the run to a single column instead.

The `selected` column is honored if present, and repeated paths are profiled
once, so a per-scene file list does not re-read the same file per row. The run
reports where its paths came from:

```text
manifest.csv: 580 file(s) to profile (454 from 'File Path (Local VAST)', 126 from 'file_path')
```

```text
20260101_timelapse.nd2  [scene 0 of 4]
  Dimensions:       30T x 2C x 41Z
  Measured from:    AcqTimesCache
  Nominal interval: 600.00 s  (from metadata)
  Measured:         median 656.00 s | min 600.00 | max 712.00 | first 600.00 | last 712.00
  Median vs nominal: +9.3% (+56.00 s per timepoint)
  Interval drift:   +4.000 s per timepoint (least-squares slope)
  Stack duration:   median 87.25 s | first 80.00 | last 94.50
  Total elapsed:    5.28 h over 30 timepoints
  vs nominal total: 4.83 h  (+9.3%)
```

- **Interval drift** is the number to watch: positive means each timepoint waits
  longer than the one before it.
- **Stack duration** is how long one Z-stack took to acquire; growth here points
  at the acquisition itself (autofocus, stage settling, storage) rather than at
  a scheduling delay between timepoints.
- `--output-csv` writes one row per timepoint (`file, format, source, scene,
  timepoint, start_s, interval_s, stack_duration_s, nominal_interval_s`) — the
  `format` column is what lets one CSV pool Nikon and Zeiss runs for comparison.
- `--report-html` renders those rows as plots; see below.

A directory is swept for both formats, so a mixed folder profiles in one pass.
Profiling is metadata-only — no pixel data is read — and works on local, UNC, and
`https://`/`s3://` paths. A file that carries no per-plane timing at all (some
JOBS-generated ND2s; a CZI with neither subblock stamps nor a usable `TimeStamps`
attachment) is reported as such and skipped.

### HTML report

`--report-html` writes a standalone report of the run — interval over time with
each file normalised by its own median, the distribution of drift across the
cohort, measured median against declared interval, and a per-file table sorted by
drift. ND2 and CZI are coloured apart, so one report answers whether a drift is a
Zeiss trait or a timelapse trait.

```bash
bfs profile-timing manifest.csv --output-csv timing.csv --report-html timing.html
bfs profile-timing timing.csv --report-html timing.html    # re-render, no re-reading
```

Passing a CSV that `--output-csv` wrote re-renders from the saved rows instead of
profiling the files again — the profiling is a network round-trip per file, which
over a share or S3 is the whole cost of the run. A file list and a saved rows CSV
are told apart by their columns, never by their name.

The plots are inline SVG, so the report needs neither matplotlib nor plotly and
opens anywhere, including on an acquisition workstation.

The same measurement is available in Python:

```python
from bfs2.io.timelapse_timing import profile_timing

profile = profile_timing("experiment.czi", scene=0)   # .nd2 or .czi
print(profile.drift_s_per_timepoint, profile.intervals_s)
```

**CZI caveats:**

- ZEN writes the per-subblock timestamps, but `pylibczirw` (the CZI reader BFS2
  uses elsewhere) exposes subblock *coordinates* only, so
  `bfs2/io/czi_timing.py` walks the ZISRAW segment structure directly to reach
  subblock metadata.
- **The attachment is read first because reading a stamp per subblock does not
  scale.** A 929 GB lattice time-lapse holds 398,898 of them, and reading all of
  them had not finished a single file after 11 minutes over S3. The attachment is
  one read, ~0.6 s at any file size; the fallback now samples the first subblock
  of each timepoint, which brought that same file down to 7.7 s. Where a file carries both in
  full they have been measured to agree exactly (0.0000 s maximum difference
  across 149 and 36 intervals), and `profile.source` always names which record
  produced the numbers.
- The attachment carries no coordinates — just an array of seconds — so it is
  used only when the count says unambiguously what each entry is: one stamp per
  subblock (mapped in file order, which is acquisition order; full timing
  including stack durations), or one stamp per timepoint in a
  single-scene file (intervals only, durations reported as zero and the stack
  duration line omitted). Any other count sends the file to the per-subblock
  sampling rather than being guessed at, since a wrong mapping yields plausible
  intervals attributed to the wrong timepoints. Only a per-subblock attachment
  mapping carries stack durations; both per-timepoint paths report zero, so
  check the `source` column before comparing durations across files.
- **Sampling assumes a file stamps all of its subblocks or none**, which is what
  the LLS7 cohort shows (4650/4650 and 7400/7400 stamped; the two largest
  unstamped files return nothing from a random 800-subblock sample). A partially
  stamped file would report `cannot profile` where reading every subblock would
  have found the stamps.

---

## Cross-project denoise normalisation

Self-calibrated denoising (`denoise_method=selfcal`) fits a recast per scene, so two plates imaged on
different scopes, or on different days, come out on different intensity scales. `bfs denoise_profile`
puts them on one scale:

```bash
# Every scene in this project's file list, first timepoint (the denoise_profile_* rows supply the defaults)
bfs denoise_profile /data/plates/P1

# One plate per project, 3 timepoints spread across each time-lapse, matched to the median plate
bfs denoise_profile /data/plates/P1 --scope projects --project-roots "/data/plates/P1;/data/plates/P2" \
    --timepoints 3 --reference median

# Profile and write the report, but leave every processing CSV unchanged
bfs denoise_profile /data/plates/P1 --dry-run
```

Each plate's sampled volumes are denoised with Cellpose 3. The command measures the selfcal background
(mode + k·σ) and a bright-foreground anchor (a percentile of the debris-masked foreground, or of
`denoise_profile_control_scenes` with `--anchor control`). It then writes
`const_ch{N}_raw_max/out_min/out_max` into every plate's `configs/processing_parameters.csv`, so each
plate's background maps to 0 and its anchor to the same output level as the reference plate's.

Run denoising in `constant` mode to use those rows. `dynamic` mode with `denoise_dynamic_baseline=constant`
starts from them and follows drift within each time-lapse, bounded by `denoise_dynamic_max_adjust` and
smoothed by `denoise_dynamic_smoothing`. Each adjustment is logged in the scene's
`dynamic_adjustments.json`.

One shared JSON (`--shared-json`, default `configs/denoise_profile.json` in the first project) records:
- every plate's statistics, the reference and the sampled scenes and timepoints;
- the code version;
- per plate, the fraction of foreground voxels that its matched constants push above 65535.

The command warns about:
- any plate whose clipped fraction is above 0.1%;
- a designated reference whose anchor leaves under 20% headroom (it suggests `--reference median`);
- outlier plates, robust z > 3.5 on raw_max or signal span.

The same run is available as `run_denoise_profile` in `bfs2.api`, as `POST /api/v1/denoise/profile`, and
on the Preprocess page under **Cross-project normalisation**.

---

## Batch-effect QC across projects

`bfs qc_report` measures how much the features of several projects (or the scenes of one project) differ
by batch, and says what to do about it:

```bash
# One project: per-scene QC
bfs qc_report /data/plates/P1

# The same plate imaged at four laser powers, read on one preprocessing chain, report outside the projects
bfs qc_report /data/plates/P1 --project_roots "/data/plates/P1;/data/plates/P2;/data/plates/P3;/data/plates/P4" \
    --qc_chain BROffsetCorrected_Crop --output_dir /data/reports

# Batches defined by a column instead (here: one batch per project)
bfs qc_report /data/plates/P1 --project_roots "/data/plates/P1;/data/plates/P2" --qc_batch_columns dataset_id
```

Settings come from the first project's `qc_*` rows, and any `--qc_<name>=<value>` flag overrides one for
this run. The settings:

- **Batch** (`qc_batch_columns`). `auto` uses the harvested instrument and acquisition date when every
  scene has both and they differ. Otherwise each project is one batch, and a single project has one
  batch per scene. You can also name columns (several are combined) or give `qc_batch_map`, a
  `project,batch` CSV.
- **Biology** (`qc_biology_columns`). `auto` checks treatment-like columns and `predicted_class` when
  they have values in every batch. A biology column that goes with the batch makes a correction unsafe,
  and the report says so.
- **Bridges** (`qc_bridge_column`, default `Metadata_Well`). A well imaged in two batches is the only
  evidence that separates a technical shift from a difference between the samples.
- **Grades** (`qc_eps2_thresholds`, `qc_unit_omega2_thresholds`, `qc_classifier_skill_thresholds`). Each
  is three cut-offs for mild, moderate and severe. The report prints every grade next to its number and
  cut-off.
- **Corrections** (`qc_candidate_corrections`). These are tried on a seeded sample and measured again
  before one is recommended.

The report folder `<output_dir>/qc_report_<label>_<timestamp>/` (default `<first project>/qc_reports`)
holds:
- `report.html`, which opens offline and prints to PDF from the browser;
- `report.json`, `provenance.json` (BFS version, git state, input hashes) and `request.json`;
- `per_feature.csv`, `groups.csv`, `completeness.csv` and `corrections.csv`.

The command prints the overall grade and the top recommendation. It never changes a project's input
tables. Parquet copies of CSV feature tables, and the header cache, go to
`~/.bfs2/cache/data_viewer/batch_qc`. The only thing written into a project is the report folder
under the default `output_dir`; pass an `--output_dir` outside the projects to leave them untouched.

A recommended correction comes with its command:

```bash
bfs batch_correct "/data/plates/P1;/data/plates/P2" --method quantile --group intensity:C0 \
    --chain BROffsetCorrected_Crop --batch_column dataset_id
```

`bfs batch_correct` writes `<output_dir>/<timestamp>_<method>/features_corrected.parquet` with a
`provenance.json` beside it. The provenance records the inputs with size and mtime, the fitted
parameters per batch, and the batch-effect metrics before and after. The default `output_dir` is
`~/.bfs2/data_viewer/workspaces/<workspace>/batch_corrected`, and an output inside a project's
`features/` folder is refused. `--group` limits the correction to one QC feature group; every other
column is copied unchanged. The methods are `robust_z`, `control_robust_z`, `ratio_median`,
`ratio_control`, `quantile`, `combat` (the in-house ComBat, with `--covariates` protected), `sphering`
and `harmony`. Harmony is GPL and needs `bfs2[harmony]`.

The same runs are available as `run_qc_report` and `run_batch_correct` in `bfs2.api`, and the report as
`POST /api/v1/qc-report`.

---

## Viewing results in luxar (Gaussian splats)

[luxar](https://github.com/royerlab/luxar) turns volumes into Gaussian splats that
stream in a browser. It runs in its own environment (Python 3.12+, its own torch),
so BFS never imports it: luxar fits and renders, and BFS supplies the tracks and
checks the fits. Splats are for looking, not measuring — keep segmentation,
tracking and features on the voxels.

`bfs luxar-tracks` writes a `tracking_data.json` as a geff store laid out for a
luxar time-lapse. A luxar stack numbers frames from 0 in the order it was fitted,
while BFS reads timepoints from file names (`_T0100` is t=100), so node `t` is the
frame index and the source timepoint is kept as the `timepoint` property.
`--space voxel` (the default) keeps voxel coordinates and records the voxel size
as each axis' scale, matching luxar's default voxel-space fits; `--space physical`
writes micrometers, matching `batch-fit --physical`.

```bash
bfs luxar-tracks tracking/tracking_data.json tracks.geff --voxel-xy-um 0.145 --voxel-z-um 0.4
bfs luxar-tracks tracking_data.json tracks.geff --timepoints 100-149   # only the fitted frames
```

`bfs luxar-qc` flags nuclei a fit reproduced too faintly or dropped — luxar's
documented failure mode on dim objects. It compares, per BFS mask label, the mean
of `luxar gsplat render` output with the volume the fit was made from. A luxar fit
never adds back the background floor it subtracted, so the source is scored on
that same basis, using the `image_min` each `*.gsplats.zarr` records; a nucleus
entirely below the floor is reported as `below_floor`. Files are matched by the
`_T<n>` in their names. Always render with `--shape` equal to the source volume,
or luxar sizes the render from the splats' bounding box.

```bash
luxar gsplat fit denoised/X_T0100.tif fits/X_T0100.gsplats.zarr --seeds 200000
luxar gsplat render fits/X_T0100.gsplats.zarr rendered/X_T0100.tif --shape 702,970,1014
bfs luxar-qc denoised/ rendered/ masks/ luxar_qc.csv --gsplats-dir fits/ --min-retention 0.8
```

luxar chooses a splat count by blind-spot cross-validation (`luxar gsplat cal`),
which assumes noise is independent between voxels. On denoised input that
assumption fails, and the held-out curve may never turn down. Pick the count by
size or fidelity instead, and let `bfs luxar-qc` show whether dim nuclei survived.

## More commands

### `bfs run` - file list and batch in one step

`bfs run` takes one multi-scene file (`--path`) or a skeleton CSV with a `path` column (`--paths-csv`),
writes a fully populated file list (one row per scene, with 3D crop coordinates when cropping is on) to
`<output-dir>/paths_csv/file_list_<timestamp>.csv` plus a `__filtered` copy holding only the scenes
picked by `--selected` (comma-separated scene names or 0-based indices; all scenes when omitted), and
runs `bfs batch` on that copy. `--stages` defaults to the `bfs batch` default. Cropping follows
`crop_enabled` from the params CSV; `--crop` or `--nocrop` overrides it. `--dry-run` writes the file
lists and stops.

```bash
bfs run --path movie.czi --selected "0,2" --params-csv params.csv --output-dir out/
bfs run --paths-csv skeleton.csv --params-csv params.csv --output-dir out/ --crop
bfs run --path movie.czi --params-csv params.csv --dry-run
```

### `bfs merge_fragments` - merge over-segmented nuclei in saved masks

Works on label masks only (no Cellpose, no raw image). Input is one mask TIFF or a directory
(`--glob`, default `*.tif`). With no `--output`, each result is written beside its input as
`<stem>_merged.tif`; with an output directory, the original file names are kept there. The merge rules
are tuned with `--relative-volume-pct`, `--contact-fraction-min`, `--sphericity-min`,
`--cross-contact-*` and `--union-volume-max`; `--min-volume-abs` / `--min-volume-rel` drop small labels
after merging. `--audit-csv` writes a per-pair audit table, `--workers` and `--gpu-devices` parallelise
directory inputs, and `--compression zstd` compresses the output.

```bash
bfs merge_fragments /analysis/exp/segmented/Raw_Crop_3d_flows/exp_S0 \
  --output /analysis/exp/segmented/Raw_Crop_3d_flows_merged/exp_S0 --audit-csv --compression zstd
```

`bfs merge_fragments --help` lists every rule threshold with its rationale.

### `bfs review_sheets` - review exported contact sheets

Opens the contact-sheet review window for a `contact_sheet_index.csv` from an export. Corrections are
appended to a new datetime-stamped annotation file; the annotations file you pass is never modified.
`--raw-dir` and `--mask-dir` enable the "open in napari" button; `--wait` blocks until the window
closes.

```bash
bfs review_sheets exports/contact_sheet_index.csv annotations.json --reviewer jdoe
```

### `bfs make_train_crops`, `bfs review_train_crops`, `bfs stage_train_crops` - curate fine-tuning crops

Cut candidate 3-D crops from images and label masks (with a per-track volume screen for tracked
masks and contact-spur cleaning), review and fix them in napari, then stage only the accepted crops
for `bfs train`. The full workflow and key table are in
[Curating Fine-Tuning Crops](finetune-crop-review.md).

```bash
bfs make_train_crops images/ tracked_masks/ finetune/candidates --project . --t-first 7 --t-last 300
bfs review_train_crops finetune/candidates
bfs stage_train_crops finetune/candidates finetune/train_v1
```

### `bfs align` - bead camera/channel alignment

Fits a transform (`--transform affine` by default, or `translation`) from a bead image that maps each
channel onto the reference camera, applies it to the denoised TIFFs, and crops every preprocessing
output to the common valid field of view. Channel roles come from image metadata; set
`--ref-camera-channels` / `--ref-channel` when they are not recognised.

```bash
bfs align --project-root /data/plates
bfs align --project-root /data/plates --barcodes 3500008771 --dry-run
bfs align --project-root /data/plates --transform translation --no-qc
```

### `bfs classify_multi` - one classifier across several projects

Checks prerequisites, assembles the pooled training set, measures leave-one-plate-out accuracy, and
applies per-batch normalisation only when that measurement calls for it (`--batch-normalize auto`).
`--measure-only` reports the measurement without saving the model.

```bash
bfs classify_multi --measure-only --projects "/proj/3500008816,/proj/3500008817"
bfs classify_multi --projects "/proj/a,/proj/b" --output /models/pooled.pkl
```

### `bfs classifier-benchmark` - feature sets head to head on annotations

Scores named feature sets on the SAME scene-grouped folds (`StratifiedGroupKFold` on `scene_id`,
`--repeats` x `--folds`, so a scene is never split between train and test) with three read-outs per
set: `--model-type` through `ClassifierTrainer` (the gold model's hyperparameters when
`--gold-model` is given), a logistic-regression linear probe, and a kNN (k=10, cosine). Median
imputation and standardisation are fitted on each training fold.

Sets: `gpu`, `cp`, `emb` (every `emb_*` column), `emb:<model>` (one model's `emb_<model>_<i>`),
`all`, `gold` (exactly the `feature_names` of `--gold-model`), and `a+b` unions. `--extra-tables`
joins CSV/parquet tables keyed `(scene_id, timepoint, object_id)` onto the feature table, which is
how embeddings computed outside BFS enter the comparison; an object a set cannot describe is dropped
from every set. `--merge-classes default` scores interphase / mitotic / apoptotic instead of the
annotated stages (or pass `class=coarse,...`).

Outputs under `--output-dir`: `summary.csv` (set x model x metric: mean, sd, corrected resampled-t
95% CI over folds, plus `bootstrap_ci_*` for reference; accuracy, balanced accuracy, macro F1,
per-class precision and recall), `folds.csv`, `pairwise.csv` (paired per-fold differences with the
corrected-t CI and `p_corrected_t`, bootstrap CIs for reference, exact McNemar `mcnemar_p` on the
held-out predictions), `predictions.parquet`, `confusion_<set>.png` and `report.md`. The PNGs need matplotlib
(`bfs2[benchmark]`) and the parquet file pyarrow (`bfs2[analytics]`); the command checks both before
any fold runs. The mitotic baseline is in
[Mitotic classifier benchmark](workflows/mitotic-classifier-benchmark.md).

`--train-fractions 0.1,0.25,0.5,1.0` draws a label-efficiency curve. Each training fold is subsampled
by whole scenes (`round(fraction x scenes)`, kept to the fold's class mix, and every class the fold
holds keeps at least one scene even when that takes more scenes than the fraction allows), while the
test folds stay untouched, so scores at different fractions are paired on the same objects and
smaller subsamples nest in larger ones. `summary.csv`, `folds.csv`, `pairwise.csv` and
`predictions.parquet` then gain a `train_fraction` column, and `folds.csv` the realised
`train_nucleus_fraction` and `train_scene_fraction`. `pairwise.csv` compares sets within each fraction
and, when 1.0 is among the fractions, each set against its own full-training run (`train_fraction_b`).
`report.md` gets one section per fraction. The default, 1.0, writes exactly what a run without the
option wrote.

```bash
bfs classifier-benchmark annotations/mitotic_annotations.json features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv \
  --feature-sets gold,gpu,cp,gpu+cp,all --gold-model models/random_forest_classifier.pkl --output-dir reports/benchmark
bfs classifier-benchmark annotations/mitotic_annotations.json features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv \
  --feature-sets gpu+cp,emb:celldino3d_mitotic_v1,emb:celldino3d_random,all \
  --extra-tables embeddings_trained.parquet,embeddings_random.parquet --merge-classes default
bfs classifier-benchmark annotations/mitotic_annotations.json features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv \
  --feature-sets gpu+cp,emb:celldino3d_mitotic_v1 --extra-tables embeddings_trained.parquet \
  --train-fractions 0.1,0.25,0.5,1.0
```

### `bfs tune` - parameter sweeps and checks

`bfs tune grid <params_csv> <dataset_csv> --stage segment --grid "param_a=1,2; param_b=3,4"` sweeps one
stage (`segment` or `features`) and ranks the combinations; `bfs tune analyze <params_csv>` reports
missing headless-required values, metadata mismatches and empty outputs, and exits 1 on any error.
See [Pipeline tuning](pipeline-tuning.md).

### System commands

| Command | What it does |
|---|---|
| `bfs info` | Print the BFS2 version and system information. |
| `bfs version` | Print the BFS2 version. |
| `bfs formats` | List the microscope formats this install can read. |
| `bfs service --host 127.0.0.1 --port 8000` | Start the REST API (`--workers`, `--reload`). Binding anything other than loopback requires `BFS_API_KEY`, which clients send as the `X-API-Key` header. |
| `bfs tools-path [--platform windows]` | Print where the numbered workflow wrapper scripts (`.bat` / `.sh`) live in this install. |
| `bfs models fetch-embedding <name> --accept-license` | Install an embedding model (for example `dinov2_vitb16_jump`) into `models/embeddings/<name>/`, the folder `emb_model_dir` names. It prints the weights' licence first and installs only with `--accept-license`. `--source` takes a local weights file, a folder or a URL instead of the catalogue URL; `--model-dir` changes the folder; `--force` re-downloads. |
| `bfs assistant_mcp --project <folder>` | Serve the Claude assistant's tools over stdio for a Claude Code session (see [Shipped recipes](#shipped-recipes-training-guide-examples)). |

---

## Troubleshooting

### I do not know the parameter name

Use the parameter lister:

```bash
bfs params --stage segment
bfs params --search model
bfs params --search cellpose
```

### Direct CLI is not applying a parameter

Use the canonical CSV parameter key as the flag name, for example `--seg-roi-enable true` or `--track-search-radius auto`. Then use `--save-params-csv` to inspect the final effective parameter set.

### My custom Cellpose model is not being used

Pass the resolved weights-file path to `--seg-model-nuc` or `--seg-model-cyto`. Avoid passing a model folder if it contains multiple files, because ambiguous custom model directories should fail instead of silently choosing the wrong sidecar file.

### I want to reproduce exactly what I tuned in the GUI

Use `bfs batch` or `--params-csv`.

### Relative output paths fail or resolve somewhere unexpected

Prefer absolute `--output-dir` paths. CSV-backed mode defaults to `project_root` from the saved CSV when `--output-dir` is left as `project`.

### My file list is ignored

Check that either:

```text
file_list_csv=/path/to/file_list.csv
input_mode=CSV File of Paths
```

is saved in `processing_parameters.csv`, or pass the file list positionally to `bfs batch`.

### Which command should I use?

| Goal | Command |
|---|---|
| Full production batch from GUI config | `bfs batch params.csv file_list.csv ...` |
| One file using GUI config | `bfs pipeline --params-csv params.csv --input-path input.nd2 ...` |
| One stage using GUI config | `bfs segment --params-csv params.csv ...` etc. |
| CSV-free scripted run | `bfs pipeline --input-path input.nd2 --seg-model-nuc /models/.../weights.pth ...` |
| Debug one stage from explicit args | `bfs segment --input-path ... --channel ... --seg-roi-enable true` |

### Membrane boundary annotation

`bfs review-membranes manifest.json --annotations-file ANNOTATE_PERIMETERS.csv`
opens a shared raw/restored membrane-point review in napari. Use `--validate`
to verify crops and initialize the sheet without Qt. See
[the membrane review guide](membrane-boundary-review.md) for the portable package
format, tutorial example, keyboard navigation and atomic CSV saving.

### Tracking case review

`bfs make-review-cases <tracked masks folder> <image folder> <output folder> --voxel-z-um Z --voxel-xy-um XY`
sets up the review of one BFS tracking run. It writes the case sheet (`cases.csv`: every
division, single-child link, parentless start and track end, flagged ones first), the
manifest (`review.json`) and a browser review page (`cases.html` with `cases_img/`). The
result is checked as a review before anything is written, and an existing sheet is never
overwritten. `--segmentation <folder>` adds the input segmentation masks; `--html false`
skips the page.

The cases can then be reviewed in either of two ways, which edit the same columns:

- `bfs review-tracks review.json --annotations-file mine.csv` steps through the cases in
  napari. Each case is shown in its own tracker's masks and lineage, and its verdict,
  class and notes are saved to the CSV. `--layout keys` shows the question on the canvas
  with no dock, and `--layout crops` shows each case as a small box held in memory.
- `cases.html` opens in any browser, without BFS. Each case is a picture of the frames
  around it with one-key verdicts, and **Export CSV** downloads the reviewed sheet.
  `bfs review-tracks review.json --html` writes the page for any manifest.

For a hand-written manifest, which names the case sheet, each tracker's masks and
`tracking_data.json`, the image and the voxel size, use `--validate` to check every case
and layer without Qt, and `--build-cases` to write the case sheet from the run's lineage.
[The tracking review guide](track-review.md#step-by-step-from-the-first-tracking-run-to-a-reviewed-sheet)
goes through all of it step by step, starting from the tracking run.
