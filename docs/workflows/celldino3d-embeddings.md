# CellDINO-3D embeddings in BFS

This page shows how to add one CellDINO-3D vector per segmented 3-D object to a BFS feature
table, how to prove those vectors are right, and how to score them against the other feature sets.
Every command below has been run on Nikon 40x plate 3500008816 (fixed cells, one timepoint, 263
scenes, 107,964 nuclei). The paths are the ones on the workstation that ran them.

[Cell Painting plates](cell-painting-plates.md#3-d-embeddings-with-celldino-3d) has a one-screen
summary. This page is the full guide.

## 1. Two repositories, one boundary

| | BFS (`derekthirstrup/BFS`) | CellDINO-3D (`derekthirstrup/CellDINO-3D`, branch `feat/train-40x-h2b`) |
|---|---|---|
| Owns | Preprocessed intensity folders, Cellpose masks, voxel sizes (`voxel_z_um`, `voxel_xy_um`), the features-stage loop, the `emb_*` parameters and the `emb_<name>_<i>` columns | Training (`celldino3d train`), the crop, normalise and embed code in `celldino3d.inference.api`, and `write_bfs_model_dir` |
| Reads from the other | A model directory (`config.yaml` + `checkpoint.pt`) and the four `celldino3d.inference.api` functions | A BFS project's `preprocessed/` and `segmented/` folders and its `processing_parameters.csv` |
| Code | `bfs2/features/embeddings.py` (config, settings, scheduling), `bfs2/features/embedding_backends/celldino3d.py` (the backend) | `celldino3d/inference/api.py` |

The backend has no copy of the CellDINO-3D maths. For each (scene, timepoint) it calls:

1. `load_backbone(weights or None, <config.yaml as a dict>, seed=<seed>)`, once per worker.
2. `normalize_volume(image, mask, percentiles)`: clips to the percentiles over segmented voxels
   and scales to [0, 1].
3. `prepare_object_volumes(image, mask, labels, voxel_size_um, canonical_size,
   target_spacing_um, bbox_margin, zero_outside_mask, mask_channel=...)`, `emb_batch_size`
   labels at a time.
4. `embed_volumes(model, crops, emb_batch_size, device, precision=...)`, which returns the
   L2-normalised CLS token.

`celldino3d extract` runs the same functions. That is why a BFS vector equals `extract`'s vector
for the same object (section 6).

**BFS never calls GitHub at runtime.** The dependency is a pip extra, `bfs2[celldino3d]`,
pinned to one CellDINO-3D commit in `pyproject.toml`:

```toml
celldino3d = [
    "celldino3d @ git+https://github.com/derekthirstrup/CellDINO-3D.git@25661cbe1fabf483f25cb72f06a0e67b39912d3b",
]
```

- **Lazy import.** `celldino3d` is imported only when a model directory's `config.yaml` says
  `backend: celldino3d`.
- **Without the extra**, everything else in BFS works, including the DeepCellMorpho and
  DINOv2 embeddings. A celldino3d model then fails with `ImportError: The celldino3d embedding
  backend needs the celldino3d package: pip install bfs2[celldino3d].`
- **Not in `all`.** The extra is kept out of `bfs2[all]`, like `embeddings`, because it is a
  VCS source.
- **Private repo.** CellDINO-3D is private today, and anyone without access to it cannot
  resolve `bfs2[celldino3d]`. The pin is an **HTTPS** URL, so an SSH key alone is not enough:
  git has to authenticate over HTTPS. There are two ways to do that:
  - **A credential helper with a token.** Git for Windows ships Git Credential Manager
    (`credential.helper = manager`), which asks for a GitHub sign-in or a personal access token
    the first time and stores it. On other systems, configure a helper that holds a PAT with
    read access to the repository.
  - **An SSH rewrite.** To use an SSH key, tell git to rewrite GitHub HTTPS URLs to SSH:

    ```bash
    git config --global url."git@github.com:".insteadOf "https://github.com/"
    ```

    This applies to every GitHub URL that git fetches, not only this one.

  Either way, check access before installing. The command must print the branch head, not an
  authentication error:

  ```bash
  git ls-remote https://github.com/derekthirstrup/CellDINO-3D.git feat/train-40x-h2b
  ```
- **Weights are in neither repository.** They live in the training run's directory on the
  workstation that trained them (here `D:\BFS_celldino3d_models\plate_3500008816_v1\`). They
  reach BFS as a model directory you copy or point at (section 3).

## 2. Install

Users install BFS only: pip brings CellDINO-3D and its dependencies with it. Clone CellDINO-3D
only to train or to work on its code.

### BFS from a clone (conda env or venv)

In the environment BFS runs in (the `bfs2` conda env, or an installer's `.venv`), from the BFS
checkout:

```bash
uv pip install -e ".[celldino3d]"
```

CellDINO-3D declares `torch>=2.4`, so an environment that already has a CUDA torch keeps it.
Install the extra after the CUDA torch, never before: in an empty env pip would pick PyPI's
default torch, which is CPU-only on Windows. Below is a dry run of the pinned package against
the 2.38.0 Windows install (`torch 2.14.1+cu132`). It would add 15 packages and leave torch,
numpy and the rest unchanged:

```bash
uv pip install --dry-run --python C:/dev/BFS2_2.38.0_3.13/BFS/.venv/Scripts/python.exe \
  "celldino3d @ git+https://github.com/derekthirstrup/CellDINO-3D.git@25661cbe1fabf483f25cb72f06a0e67b39912d3b"
# Would install 15 packages
#  + celldino3d @ git+https://github.com/derekthirstrup/CellDINO-3D.git@25661cbe...
#  + seaborn==0.13.2, wandb==0.31.0, opentelemetry-*, ...
```

### CellDINO-3D from a clone

To train, or to run BFS against an unreleased CellDINO-3D commit, clone it and install it into
the same environment as BFS:

```bash
git clone -b feat/train-40x-h2b https://github.com/derekthirstrup/CellDINO-3D.git C:/dev/CellDINO-3D
uv pip install -e C:/dev/CellDINO-3D
```

The CellDINO-3D
[README](https://github.com/derekthirstrup/CellDINO-3D/blob/feat/train-40x-h2b/README.md) covers
a standalone venv for training (its runs used `torch 2.15.0+cu134`).

To test a pinned commit without touching an environment, install it into a scratch folder and
put that folder on `PYTHONPATH`. That is how every acceptance run on this page was made:

```bash
uv pip install --target C:/scratch/cd3d_pin --no-deps --no-cache \
  "celldino3d @ git+https://github.com/derekthirstrup/CellDINO-3D.git@25661cbe1fabf483f25cb72f06a0e67b39912d3b"
```

### Check it

```bash
python -c "import celldino3d.inference.api as a; print(a.__file__)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.14.1+cu132 True
```

A `ModuleNotFoundError: No module named 'celldino3d'` from the first line means the extra is
not installed in the interpreter you ran. BFS installs are often editable and can resolve to a
different checkout, so also print `python -c "import bfs2; print(bfs2.__file__)"` and check that
it is the tree you expect.

### Moving the pin

When CellDINO-3D changes in a way BFS needs (new crop rules, a new checkpoint format):

1. **Edit the SHA.** Change it in `pyproject.toml`'s `celldino3d` extra and update the comment
   above it, which records why that commit is needed. Pin a full SHA, never a branch.
2. **Check the derived files:** `python scripts/sync_deps.py --check --skip-locks`.
3. **Install the new pin cleanly** into a scratch folder (the `--target` command above, with
   `--no-cache`).
4. **Run the embedding tests** against that folder, from the BFS root. At 25661cb all 55 pass,
   including the real-backbone `gpu` test, which skips when `celldino3d` is not importable:

   ```bash
   PYTHONPATH=".;C:/scratch/cd3d_pin" python -m pytest tests/test_features/test_embeddings.py tests/test_features/test_embeddings_celldino3d.py -q
   ```

5. **Re-run the acceptance** in section 6 and check the vectors still match `extract`.

Past pins: 37aaa7c did not build (setuptools found `configs/`), 1924a6c fixed packaging, 76a0d08
fixed a random-init `cls_token` that made every random vector the same (mean pairwise cosine
0.99999997), and 25661cb centres each crop on the object's largest connected component,
zero-padded past the volume edge.

## 3. Getting a model

**Use a model directory someone hands you.** Copy the whole `<name>/` folder (`config.yaml` and
`checkpoint.pt`) under a folder of your choice and point `emb_model_dir` at that folder. For the
plate, the parent is `D:\BFS_celldino3d_models\plate_3500008816_v1\bfs_model_dir` and the model
is `celldino3d_mitotic_v1`.

**Or train one with CellDINO-3D.** Its docs cover the objectives, the config and the signals to
watch:

- [training](https://github.com/derekthirstrup/CellDINO-3D/blob/feat/train-40x-h2b/docs/training.md)
- [BFS data contract](https://github.com/derekthirstrup/CellDINO-3D/blob/feat/train-40x-h2b/docs/bfs-data-contract.md)
- [the plate recipe as run](https://github.com/derekthirstrup/CellDINO-3D/blob/feat/train-40x-h2b/docs/plate-recipe-3500008816.md)

Training needs two BFS outputs, plus the voxel sizes:

| BFS output | On plate 3500008816 |
|---|---|
| The preprocessed chain folder the masks were segmented from | `E:\bfs_projects\3500008816\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\<scene>\<scene>_C1_T0001.tif` |
| The Cellpose masks | `E:\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\<scene>\<scene>_C1_T0001_cp_masks.tif` |
| Voxel sizes | `voxel_z_um` 0.5, `voxel_xy_um` 0.161888442968421, from `D:\classifier annotations_8816_nikon_mitotic\configs\processing_parameters.csv` |

The plate project's own `configs/` holds only timestamped copies, which is why the parameters
file is passed explicitly. Each mask folder also holds stray `_C0_` masks next to the `_C1_`
nuclei masks, so pass the channel as well. The plate index, run as recorded in the CellDINO-3D
README (6 min with 16 workers, 107,964 nuclei):

```bash
celldino3d prepare-dataset --project E:/bfs_projects/3500008816 --mask-source segmented \
    --seg-folder BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows \
    --intensity-folder BROffsetCorrected_AttenuationCorrected_Denoised_Crop \
    --channel 1 --mask-channel 1 \
    --params-csv "D:/classifier annotations_8816_nikon_mitotic/configs/processing_parameters.csv" \
    --target-spacing 0.5 0.25 0.25 --canonical-size 48 80 80 --percentiles 1 99 \
    --no-mask-channel --workers 16 \
    --output-index D:/BFS_celldino3d_models/plate_3500008816_v1/cells_index.parquet
celldino3d train --config configs/mitotic_plate_3500008816.yaml \
    --data-index D:/BFS_celldino3d_models/plate_3500008816_v1/cells_index.parquet \
    --output-dir D:/BFS_celldino3d_models/plate_3500008816_v1 \
    --volume-cache D:/BFS_celldino3d_models/plate_3500008816_v1/cells_volumes.npy --device cuda:0
```

When training ends, `celldino3d.inference.api.write_bfs_model_dir(model_dir, checkpoint, name,
data_config)` writes the BFS model directory from a training checkpoint. It takes the protocol
keys from the index the model was trained on, so BFS reproduces the training crops.

## 4. The model-directory contract

BFS reads `<emb_model_dir>/<name>/config.yaml`. A `config.yaml` without a `backend` key is a
DeepCellMorpho (2-D) model.

| key | meaning | default when absent |
|---|---|---|
| `name` | Model name; the column prefix | the folder name |
| `backend` | `celldino3d` for this backend | `deepcellmorpho` |
| `weights` | Checkpoint file, relative to the folder | none: a randomly initialised backbone, seeded by `seed` |
| `seed` | Torch seed of the random init (only used without `weights`) | `0` |
| `embed_dim` | Width of the CLS token; the number of `emb_<name>_<i>` columns (`embedding_dim` is accepted too) | required |
| `canonical_size` | Crop size in voxels, (Z, Y, X) at `target_spacing_um` | required |
| `target_spacing_um` | Spacing each crop is resampled to, (Z, Y, X) µm | required |
| `bbox_margin` | Fraction the object's box is grown by on every side before resampling | `0.25` |
| `zero_outside_mask` | Zero the intensity outside the object's own label | `true` |
| `normalization.percentiles` | Low and high percentiles over segmented voxels of each (scene, timepoint) | `[1.0, 99.8]` |
| `channels` | Model input channels: `1` = intensity, `2` = intensity + object mask. BFS reads one image channel either way. | required |
| `precision` | `fp32` or `bf16` (CUDA autocast) for the forward pass | `bf16` |
| `license` | Recorded only | none |

The other `config.yaml` keys reach `load_backbone` unchanged. A model with a checkpoint takes
its architecture from the checkpoint. A random init is ViT-S/8³ with `pos_embed: none`, which is
what `extract --random-init` builds. A config is refused at load when:

- `channels` is missing or not 1 or 2;
- a required key is missing;
- `weights` names a file that does not exist.

This is the file W8 staged for the plate model,
`D:\BFS_celldino3d_models\plate_3500008816_v1\bfs_model_dir\celldino3d_mitotic_v1\config.yaml`,
copied as written:

```yaml
name: celldino3d_mitotic_v1
backend: celldino3d
weights: checkpoint.pt
embed_dim: 384
canonical_size:
- 48
- 80
- 80
target_spacing_um:
- 0.5
- 0.25
- 0.25
bbox_margin: 0.25
zero_outside_mask: true
normalization:
  percentiles:
  - 1.0
  - 99.0
channels: 1
precision: fp32
license: internal
```

As of 2026-11-06 the folder holds only this file. Its `checkpoint.pt` is written from
`checkpoint_epoch0099.pt` when the 100-epoch run finishes. Until then, BFS refuses the model at
load because the `weights` file is missing.

The random-init control used in section 6 has the same protocol with no weights:

```yaml
# D:\bfs_recipes\w11-plate-4scene\models\embeddings\celldino3d_plate_random\config.yaml
name: celldino3d_plate_random
backend: celldino3d
embed_dim: 384
canonical_size: [48, 80, 80]
target_spacing_um: [0.5, 0.25, 0.25]
bbox_margin: 0.25
zero_outside_mask: true
normalization:
  percentiles: [1.0, 99.0]
channels: 1
seed: 0
precision: fp32
license: internal
```

## 5. Running

### Parameters

These rows go in the project's `processing_parameters.csv`, in the `Parameter,Value,Stage,Description`
format. The values shown are the plate's.

| row | plate value | meaning |
|---|---|---|
| `emb_enabled,TRUE,features,` | `TRUE` | Add the embedding phase to the features stage (default `False`) |
| `emb_model_dir,D:/BFS_celldino3d_models/plate_3500008816_v1/bfs_model_dir,features,` | the model's parent folder | Where `<name>/config.yaml` lives. A relative path is searched under the working directory, the project and the install (default `models/embeddings`). |
| `emb_models,celldino3d_mitotic_v1,features,` | the model name | Comma-separated models to run. Empty means every model in `emb_model_dir`, and 2-D and 3-D models cannot be mixed in one run. |
| `emb_level,object,features,` | `object` | **Must be `object`.** The default `fov` is refused for 3-D models. |
| `emb_batch_size,32,features,` | `32` | Objects per forward pass, and per crop chunk (default 64). Use 32 to match `extract` (section 6). |
| `emb_channel_order,,features,` | empty | Empty means the channel the primary mask was segmented on, read from its filename (`_C1_` -> C1). Set an index to embed another channel. |
| `emb_crop_size,0,features,` | `0` | 2-D models only; ignored here (`canonical_size` sets the crop). |

The rows the features stage already uses decide which images and masks are read:

| row | plate value |
|---|---|
| `feat_input_source` | `preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop` (the intensity folder; must be the chain the model was trained on) |
| `feat_mask_sets` | `[{"dir": "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows", "pattern": "*_C1_*_cp_masks*.tif", "label": "nuclei"}]`. The first set is the primary compartment, whose objects are embedded. The `_C1_` pattern is what keeps the stray `_C0_` masks out. |
| `voxel_z_um`, `voxel_xy_um` | `0.5`, `0.161888442968421` |

### Headless: `bfs batch --stages features`

This is the 4-scene acceptance run. It used copies of scenes 284, 285, 286 and 287 in
`D:\bfs_recipes\w11-plate-4scene`. Its parameters file is the plate's
`processing_parameters.csv` with the `emb_*` rows above (`emb_models=celldino3d_plate_random`)
and `feat_cp_enabled=False`. Run it from the BFS root:

```bash
CUDA_VISIBLE_DEVICES=1 python -m bfs2.cli batch \
  --params_csv D:/bfs_recipes/w11-plate-4scene/configs/w11_plate_params.csv \
  --dataset_csv D:/bfs_recipes/w11-plate-4scene/dataset_4scene.csv \
  --stages features --output_dir D:/bfs_recipes/w11-plate-4scene --force
```

- **Whole project.** The features stage processes every scene in the project folder. The
  dataset CSV is only checked for a `path` column (here one row, `plate_3500008816_4scene,True`).
  To embed a subset, use a project folder that holds only that subset.
- **The real plate.** Point `--params_csv` at the plate's parameters file with the `emb_*` rows
  and `--output_dir` at `E:/bfs_projects/3500008816`.
- **`CUDA_VISIBLE_DEVICES`** keeps the run off a GPU another job holds; W8's training owned
  GPU 0. Without it the run used both GPUs (`devices=[0, 1]`) even with `feat_gpu_device=1` in
  the parameters file.

The log reports the phase:

```text
[info] Embeddings (object): 4 job(s), models ['celldino3d_plate_random'], devices ['cuda:0'], workers 2
[timing] Embeddings total: 87.16s
  Features complete: 2140 objects, 24 features
```

Measured run times for the embedding phase (fp32, batch 32, random init; a trained model costs
the same):

| run | objects | GPUs | embedding phase | per scene |
|---|---:|---:|---:|---:|
| plate, 4 scenes (305 x 1400 x 1400 voxels each) | 2,140 | 2 | 38.5 s | 9.6 s |
| plate, 4 scenes, `CUDA_VISIBLE_DEVICES=1` | 2,140 | 1 | 87.2 s | 21.8 s |
| 40x spinning disk, 2 scenes x 2 timepoints (canonical 48 x 64 x 64 at 0.5 µm) | 1,268 | 2 | 11.7 s | 2.9 s per scene-timepoint |

Extrapolated from these rates, the 263-scene plate takes about 42 min on two GPUs and about
95 min on one, on top of the GPU basic features. The whole single-GPU 4-scene run took 3 min.

### GUI

The same rows are drawn on the **Features** page's **Embeddings** tab, and a project needs no
hand-edited CSV:

1. Load the project (sidebar **Project Root**), then open **Features > Embeddings**.
2. **Model folder** is `emb_model_dir`. Type the model's parent folder (`D:/BFS_celldino3d_models/
   plate_3500008816_v1/bfs_model_dir` for the plate). The tab lists every `<name>/config.yaml`
   it finds there with its `backend`, `embed_dim`, `canonical_size` (with the target spacing) and
   whether it has weights or runs from a random initialisation; a config that does not load is
   listed with its error instead of being hidden.
3. **Models** (`emb_models`) picks from that list; empty runs every model in the folder.
4. **Level** (`emb_level`) must be `object` for a `celldino3d` model. The tab runs the features
   stage's own settings check and prints what it would refuse (the `fov` level for a 3-D model, a
   2-D/3-D mix, a shared column prefix, missing voxel sizes) under the controls, as an error once
   **Enable embeddings** is ticked.
5. **Batch size**, **Crop size** and **Channel order** are `emb_batch_size`, `emb_crop_size` and
   `emb_channel_order`; the help text on each says what empty or 0 means.
6. Tick **Enable embeddings** (`emb_enabled`), choose the input source and mask set on the
   **Channels** tab as for any feature run, and press **Save & Run Features**.

Every control writes its row to `processing_parameters.csv` as it changes, and the run action
builds its request with the same `params_to_feature_request` that `bfs batch` uses, so the GUI
and the headless run read identical rows. Two differences remain: the GUI honours the scene
selection made on Load Data, and it runs once per selected input source.

On the **Classify** page:

- **Train Model > Feature families** (`cls_feature_families`) restricts a classifier to a union
  of column families: `gpu`, `cp`, `emb`, or one model's `emb:<model>` (the picker lists each
  embedding model with columns in the selected features file). Empty trains on every feature
  column, which sweeps `emb_*` in with `gpu_*` and `cp_*`. The same row drives `bfs batch` and
  `bfs classify --feature-families`, and a family with no column in the table is refused.
- **Benchmark** runs `bfs classifier-benchmark` as a background job on the annotations and
  features chosen on **Training Data**: **Feature sets** (`gpu+cp,gpu,emb:<model>,gold`, ...),
  **Extra tables** (comma- or semicolon-separated embedding parquets keyed `scene_id, timepoint,
  object_id`), **Gold model pickle** (the project's `models/**/*.pkl`), the primary model, folds,
  repeats, seed, **Merge classes** and the output folder. Each run writes a timestamped folder
  under `reports/classifier_benchmark/`; the tab then shows balanced accuracy (and accuracy and
  macro F1) per set and model, the paired differences from `pairwise.csv`, the confusion plots
  and `report.md`. Run on the 8816 plate with `gold,gpu+cp,gpu,cp`, it reproduced the headless
  numbers of the Mitotic Classifier Benchmark page (random-forest balanced accuracy 0.664 ±
  0.041 for `gpu+cp`, 0.686 ± 0.049 for `gold`, 7 stages).

### Output

The feature table, `features/<input source>_features.csv` (here
`BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv`), gains one column per CLS
dimension next to the usual key and measurements:

```text
scene_id, timepoint, object_id, gpu_int_mean_C0_nuclei_..., ..., emb_celldino3d_plate_random_0, ..., emb_celldino3d_plate_random_383
```

The vectors are unit-norm. Every object in the feature table gets one. 3-D models write no
`embeddings/*_fov_embeddings.parquet` sidecar, because they embed objects only.

## 6. Verifying

### BFS against `celldino3d extract`

A BFS vector equals `extract`'s for the same object when three things hold:

1. **Same intensity folder.** The features stage's input folder (`feat_input_source`) is the
   preprocessing chain `prepare-dataset` indexed.
2. **Same precision.** Both sides use fp32, or both use bf16.
3. **Same batch size under bf16.** bf16 output depends a little on batch composition, so
   `emb_batch_size` must equal `extract --batch-size` (W8 measured 1.6e-3 between batches 32
   and 64, and up to 1.5e-2 between bf16 and fp32). fp32 removes this dependence.

The recipe, on the 4-scene project above (random init, seed 0, fp32, batch 32):

```bash
# 1. index the same scenes, channel and protocol as the model directory
celldino3d prepare-dataset --project D:/bfs_recipes/w11-plate-4scene \
    --seg-folder BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows \
    --intensity-folder BROffsetCorrected_AttenuationCorrected_Denoised_Crop \
    --mask-source segmented --channel 1 --mask-channel 1 \
    --params-csv D:/bfs_recipes/w11-plate-4scene/configs/w11_plate_params.csv \
    --target-spacing 0.5 0.25 0.25 --canonical-size 48 80 80 --percentiles 1 99 \
    --no-mask-channel --min-voxels 1 --workers 4 \
    --output-index D:/bfs_recipes/w11-plate-4scene/extract/cells_index.parquet
# 2. embed it
celldino3d extract --index D:/bfs_recipes/w11-plate-4scene/extract/cells_index.parquet \
    --random-init --seed 0 --precision fp32 --batch-size 32 --device cuda:1 \
    --name celldino3d_plate_random \
    --output D:/bfs_recipes/w11-plate-4scene/extract/embeddings_random_fp32.parquet
```

Then join the two tables on `(scene_id, timepoint, object_id)` and compare the columns:

```python
import numpy as np, pandas as pd

key = ["scene_id", "timepoint", "object_id"]
bfs = pd.read_csv("D:/bfs_recipes/w11-plate-4scene/features/"
                  "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv")
ref = pd.read_parquet("D:/bfs_recipes/w11-plate-4scene/extract/embeddings_random_fp32.parquet")
cols = [c for c in ref.columns if c.startswith("emb_") and c[-1].isdigit()]
m = bfs[key + cols].merge(ref[key + cols], on=key, suffixes=("", "_ref"))
delta = np.abs(m[cols].to_numpy() - m[[c + "_ref" for c in cols]].to_numpy())
print(len(m), delta.max(), (delta.max(axis=1) > 1e-4).sum())
```

Results:

- **4-scene run:** 2,140 objects on both sides and none unmatched; **max |delta| 7.4e-9**, no
  row above 1e-4. The 3-8e-9 floor is the text precision of the BFS CSV.
- **Against W8's whole-plate `embeddings_random.parquet`:** that is an independent `extract`
  over all 263 scenes with `min_voxels` 50. The 4 scenes agree on 2,132 shared objects to
  1.2e-7.
- **Channel check:** scene 287 has 88 C1 labels and 94 C0 labels, and BFS wrote 88 objects.
  Exact equality also rules out the C0 masks or the C0 intensity.

`prepare-dataset` was run with `--min-voxels 1` above. Its default (50) skips small fragments
that BFS embeds (section 7), so with the default, compare on the intersection.

### Scoring with `bfs classifier-benchmark`

When the embeddings are in the same feature table as the gold features, name the set directly:
`--feature-sets gpu+cp,emb:<name>`. When they come from another run (a second BFS feature run,
or `extract`), pass them with `--extra-tables`. Give it an **embeddings-only** table: an extra
table's other columns join the feature sets too. Passing the 4-scene BFS feature CSV whole
turned `gpu+cp` from 657 into 681 columns, because its own `gpu_*` columns came along. Cut the
key and the `emb_*` columns out first:

```python
import pandas as pd

f = pd.read_csv("D:/bfs_recipes/w11-plate-4scene/features/"
                "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv")
cols = ["scene_id", "timepoint", "object_id"] + [c for c in f.columns if c.startswith("emb_")]
f[cols].to_parquet("D:/bfs_recipes/w11-plate-4scene/features/embeddings_bfs_celldino3d_plate_random.parquet", index=False)
```

```bash
bfs classifier-benchmark \
  "D:/classifier annotations_8816_nikon_mitotic/annotations/mitotic_annotations_20261104_094115.json" \
  "D:/classifier annotations_8816_nikon_mitotic/features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv" \
  --feature-sets gpu+cp,emb:celldino3d_plate_random \
  --extra-tables D:/bfs_recipes/w11-plate-4scene/features/embeddings_bfs_celldino3d_plate_random.parquet \
  --merge-classes default --folds 4 --repeats 1 --seed 0 \
  --output-dir D:/bfs_recipes/w11-plate-4scene/reports/benchmark_4scene
# 515 objects over 4 scenes, 2 feature sets -> ...\benchmark_4scene\report.md
```

That run only checks the plumbing. Four scenes leave 515 annotated objects, so the intervals
span the whole range. The comparison that counts uses every annotated scene, with the
benchmark's 5 folds x 5 repeats.

- **Full-plate result (2026-11-06):** the trained `celldino3d_mitotic_v1` (100 epochs on the
  plate's own 107,964 nuclei) reaches 7-stage random-forest balanced accuracy 0.705 [0.649, 0.761]
  against 0.663 [0.619, 0.708] for `gpu+cp` (+0.042, p 0.15) and 0.674 for `gold` (+0.031,
  p 0.35), neither difference significant on these labels; it wins the kNN
  read-out by +0.21 (p 1e-7), and concatenated onto `gpu+cp` gives 0.725, the only set that beats
  `gpu+cp` significantly (p 0.033). Random init scores 0.456. On three classes the embedding alone
  loses on apoptotic recall (0.62 vs 0.79); the concatenation recovers it. Tables, per-class recall
  and every paired interval are in the
  [results section](mitotic-classifier-benchmark.md#results-trained-celldino-3d-against-the-hand-crafted-features-2026-11-06)
  of the benchmark page; the reports are in
  `D:\classifier annotations_8816_nikon_mitotic\reports\classifier_benchmark\celldino3d_7class\`
  and `celldino3d_merged\`.
- **Where the protocol lives:** `bfs classifier-benchmark` and the baseline a trained model
  must beat are on the [Mitotic Classifier Benchmark](mitotic-classifier-benchmark.md) page.
  The **Classify > Benchmark** tab runs the same engine from the GUI (section 5).

## 7. Troubleshooting and limits

| symptom | cause and fix |
|---|---|
| `Embedding model(s) [...] (backend celldino3d) embed 3-D objects only: set emb_level=object.` | `emb_level` is `fov`, the default. Set `emb_level=object`. The run stops before anything is measured. |
| `Embedding model(s) [...] resample each object to physical units. Pixel sampling is undefined. ...` | `voxel_z_um` or `voxel_xy_um` is blank, non-numeric, non-positive or infinite. Set both. They are resolved the same way as for every other stage, aliases and `anisotropy_ratio` included. |
| `Mask <file> names no _C<n>_ channel, so the channel segmentation ran on is unknown. Name it in emb_channel_order.` | The primary mask's filename carries no channel token. Set `emb_channel_order` to the channel index. |
| Vectors disagree with `extract` | Check the three conditions in section 6. Then check the channel: `emb_channel_order` set to something other than the segmented channel, or a `feat_mask_sets` pattern that also matches the `_C0_` masks, gives different crops. Exact equality is the test: if the channel, folder and precision match, the vectors match to about 1e-8. |
| `ImportError: ... pip install bfs2[celldino3d]` | The extra is not installed in this interpreter (section 2). |
| `emb_models [...] mix 2-D and 3-D models` | Run DeepCellMorpho or DINOv2 models and CellDINO-3D models in separate feature runs. |
| `emb_models [...] share a column_prefix` | Two models with the same `name` would write the same columns. Rename one. |
| BFS has a few more rows than `extract` | `extract` skips objects under `min_voxels` (default 50, about 0.66 µm³ here). BFS embeds every object in the feature table. On the 4 scenes that was 8 of 2,140 objects; on the whole plate, 331 of 108,295. |
| bf16 runs differ in the third decimal | bf16 depends on batch composition (section 6). Use `precision: fp32` for comparisons. It costs little at this size (0.67 GiB GPU peak at batch 32). |
| A run competes with training for a GPU | Prefix `bfs batch` with `CUDA_VISIBLE_DEVICES=<free GPU>`. |

Memory, measured on a plate scene (305 x 1400 x 1400 voxels, uint16):

- **GPU.** Model and activations peak at 0.67 GiB at batch 32 and 1.21 GiB at batch 64 in
  fp32 (0.54 and 0.88 GiB in bf16), so GPU memory is not the constraint.
- **Host.** Each in-flight job holds the scene's intensity and mask (1.1 GiB each as uint16)
  and the normalised float32 volume (2.2 GiB). That is about 4.5 GiB per job, plus the crop
  chunk (32 x 48 x 80 x 80 float32 = 39 MiB). BFS runs two jobs per GPU, so budget about
  9 GiB per GPU on top of the GPU basic features.
- **Large scenes.** Crops are built and embedded `emb_batch_size` objects at a time, so the
  crop memory does not grow with the number of objects in a scene. Only the volumes do.

Limits:

- **Objects only.** There is no field-of-view embedding for 3-D volumes.
- **3-D only.** The backend resamples z-stacks to `target_spacing_um`. Nothing refuses a
  single-plane image, but its crops would be one plane padded to 48, which is not what the model
  was trained on. For 2-D Cell Painting plates use the DeepCellMorpho or DINOv2 models in
  [Cell Painting plates](cell-painting-plates.md).
- **One channel.** It embeds one image channel, plus the object mask when `channels: 2`.
- **The training box sets the crop.** Objects larger than `canonical_size` are centre-cropped.
  On the plate that is 1.2% in z and 0.7-0.8% in y and x at 48 x 80 x 80. Use the same box the
  model was trained on; never change `canonical_size` or `target_spacing_um` for a trained model.
- **No GUI widgets** for the `emb_*` rows yet (section 5).
