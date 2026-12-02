# Mitotic classifier benchmark

This page holds the baseline that any new feature set, such as CellDINO-3D embeddings, has to
meet or beat on the human-annotated mitotic stages of plate 3500008816 (Nikon spinning disk, 40x,
fixed cells, one timepoint). The scores come from `bfs classifier-benchmark`
([CLI reference](../cli.md#more-commands)),
which runs every feature set on the same scene-grouped folds. The differences between two sets
are therefore paired, and each one is reported with a confidence interval.

## Data

| | |
|---|---|
| Annotations | `annotations/mitotic_annotations_20261104_094115.json`: 1,921 nuclei, 198 scenes, 7 classes |
| Features | `features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv`: 108,295 objects, 24 `gpu_*` and 633 numeric `cp_*` columns |
| Gold model | `models/BROffsetCorrected_AttenuationCorrected_Crop/random_forest_classifier_20261103_095448.pkl`: random forest, 100 trees, `class_weight=balanced`, `max_features=sqrt`, 100 features (87 `cp_*` and 13 `gpu_*`) |

**1,904** annotations join a feature row on `(scene_id, timepoint, object_id)`. The other 17 are
all **apoptotic**, spread over 10 scenes. Their object ids lie inside each scene's id range but
are missing from the table, so the feature stage dropped them. The scored class counts are
interphase 1,375, telophase 142, metaphase 140, apoptotic 98, prometaphase 73, anaphase 60 and
prophase 16.

The `gpu` and `cp` families are all there is in this table, so `gpu+cp` and `all` contain the same
657 columns. Two `cp_NeighborLabelIDs_*` columns hold lists of neighbour ids. `FeatureLoader`
excludes them as text, which is correct.

## Protocol

- 5 folds x 5 repeats from `StratifiedGroupKFold` on `scene_id`. A scene is never split between
  train and test. Repeat `r` reshuffles with seed `r`, and all sets and models share the same 25
  folds.
- Each training fold gets its own median imputation and per-dimension `StandardScaler`, applied
  before all three read-outs. Embeddings need this for the cosine kNN: random-init CellDINO-3D
  vectors are nearly collinear (mean pairwise cosine 0.99999997), and centring each dimension
  removes the shared direction.
- There are three read-outs per set:
  - `random_forest` runs through `ClassifierTrainer` with the gold model's hyperparameters.
  - `linear_probe` is a logistic regression with `class_weight=balanced`.
  - `knn` uses k=10 and a cosine metric.
- Each cell below is the mean ± sd over the 25 folds, followed in brackets by the 95% CI of that
  mean from the corrected resampled t-test (Nadeau & Bengio 2003). Repeats re-split the same
  objects, so the 25 fold scores are correlated. A plain bootstrap over them gives intervals
  two to three times too narrow. `summary.csv` and `pairwise.csv` keep that bootstrap interval
  in `bootstrap_ci_*` for reference only.
- A class absent from a fold's test half is left out of that fold's per-class metrics and macro
  F1, not scored 0. On this plate every class reaches every test fold, so this changes no number
  below.

```bash
bfs classifier-benchmark "<project>/annotations/mitotic_annotations_20261104_094115.json" \
  "<project>/features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv" \
  --feature-sets gold,gpu,cp,gpu+cp,all \
  --gold-model "<project>/models/BROffsetCorrected_AttenuationCorrected_Crop/random_forest_classifier_20261103_095448.pkl" \
  --output-dir "<project>/reports/classifier_benchmark/baseline_7class" --folds 5 --repeats 5 --seed 0
# the same command with --merge-classes default --output-dir .../baseline_merged
```

Each run takes about 2 minutes on the workstation's CPU. The full tables, folds, predictions and
confusion plots are under `D:\classifier annotations_8816_nikon_mitotic\reports\classifier_benchmark\`.

## Seven stages

| set | n | RF accuracy | RF balanced accuracy | RF macro F1 | probe balanced accuracy | kNN balanced accuracy |
|---|---:|---|---|---|---|---|
| gold | 100 | 0.907 ± 0.025 [0.879, 0.935] | 0.686 ± 0.049 [0.631, 0.741] | 0.679 ± 0.046 | 0.722 ± 0.056 [0.659, 0.784] | 0.587 ± 0.030 [0.554, 0.620] |
| gpu | 24 | 0.895 ± 0.020 [0.873, 0.918] | 0.628 ± 0.045 [0.578, 0.679] | 0.622 ± 0.043 | 0.724 ± 0.040 [0.680, 0.768] | 0.423 ± 0.045 [0.373, 0.473] |
| cp | 633 | 0.910 ± 0.020 [0.888, 0.932] | 0.664 ± 0.039 [0.621, 0.707] | 0.659 ± 0.047 | 0.614 ± 0.049 [0.559, 0.668] | 0.422 ± 0.045 [0.372, 0.472] |
| **gpu+cp** | 657 | **0.910 ± 0.020 [0.888, 0.932]** | **0.664 ± 0.041 [0.619, 0.710]** | **0.661 ± 0.049** | **0.618 ± 0.044 [0.569, 0.668]** | **0.414 ± 0.041 [0.369, 0.459]** |
| all | 657 | 0.910 ± 0.020 | 0.664 ± 0.041 | 0.661 ± 0.049 | 0.618 ± 0.044 | 0.414 ± 0.041 |

Per-class recall (random forest):

| set | interphase | prophase | prometaphase | metaphase | anaphase | telophase | apoptotic |
|---|---:|---:|---:|---:|---:|---:|---:|
| gold | 0.963 | 0.157 | 0.662 | 0.886 | 0.493 | 0.859 | 0.781 |
| gpu | 0.973 | 0.073 | 0.612 | 0.814 | 0.377 | 0.740 | 0.808 |
| cp | 0.968 | 0.020 | 0.658 | 0.893 | 0.453 | 0.878 | 0.777 |
| gpu+cp | 0.970 | 0.040 | 0.644 | 0.884 | 0.457 | 0.868 | 0.788 |

Paired differences in balanced accuracy, (a - b) [95% CI, corrected resampled t], with that test's p:

| read-out | gold - gpu+cp | gpu - gpu+cp | cp - gpu+cp |
|---|---|---|---|
| random forest | +0.022 [-0.016, +0.059], p 0.25 | -0.036 [-0.079, +0.007], p 0.09 | -0.000 [-0.040, +0.039], p 0.99 |
| linear probe | +0.103 [+0.063, +0.144], p 2e-5 | +0.106 [+0.042, +0.169], p 0.002 | -0.005 [-0.022, +0.012], p 0.56 |
| kNN | +0.173 [+0.113, +0.233], p 4e-6 | +0.009 [-0.057, +0.074], p 0.79 | +0.008 [-0.012, +0.027], p 0.41 |

For the random forest, no set differs from `gpu+cp` at this sample size.

## Three classes (`--merge-classes default`)

The coarse scheme has interphase 1,375, mitotic 431 (every stage from prophase to telophase) and
apoptotic 98. It exists because 16 prophase labels are too few to score: in the 7-stage table,
prophase recall is under 0.16 for every set.

| set | n | RF accuracy | RF balanced accuracy | RF macro F1 | probe balanced accuracy | kNN balanced accuracy |
|---|---:|---|---|---|---|---|
| gold | 100 | 0.959 ± 0.015 [0.942, 0.976] | 0.904 ± 0.043 [0.856, 0.952] | 0.910 ± 0.035 | 0.915 ± 0.037 [0.874, 0.955] | 0.829 ± 0.039 [0.786, 0.872] |
| gpu | 24 | 0.956 ± 0.014 [0.941, 0.972] | 0.898 ± 0.035 [0.859, 0.936] | 0.909 ± 0.027 | 0.914 ± 0.027 [0.883, 0.944] | 0.715 ± 0.032 [0.680, 0.751] |
| cp | 633 | 0.955 ± 0.014 [0.940, 0.970] | 0.890 ± 0.037 [0.849, 0.931] | 0.903 ± 0.028 | 0.876 ± 0.046 [0.825, 0.927] | 0.672 ± 0.044 [0.623, 0.721] |
| **gpu+cp** | 657 | **0.957 ± 0.013 [0.943, 0.971]** | **0.899 ± 0.030 [0.866, 0.932]** | **0.910 ± 0.022** | **0.876 ± 0.046 [0.825, 0.927]** | **0.679 ± 0.044 [0.630, 0.728]** |
| all | 657 | 0.957 ± 0.013 | 0.899 ± 0.030 | 0.910 ± 0.022 | 0.876 ± 0.046 | 0.679 ± 0.044 |

Per-class recall (random forest):

| set | interphase | mitotic | apoptotic |
|---|---:|---:|---:|
| gold | 0.979 | 0.934 | 0.801 |
| gpu | 0.979 | 0.921 | 0.792 |
| cp | 0.976 | 0.932 | 0.761 |
| gpu+cp | 0.976 | 0.935 | 0.786 |

On three classes the random-forest sets cannot be told apart. The paired balanced-accuracy
differences against `gpu+cp` are:
- gold +0.005 [-0.039, +0.049], p 0.81
- gpu -0.002 [-0.038, +0.035], p 0.93
- cp -0.009 [-0.031, +0.012], p 0.39

For the linear probe, gold scores +0.039 [+0.010, +0.067] (p 0.01) and gpu +0.038
[-0.005, +0.080] (p 0.08).

## The gold model's 0.946

| | accuracy | balanced accuracy |
|---|---:|---:|
| pickle `training_result` (1,392 labels from the 2026-08-19 file; 5-fold CV that ignores scenes) | 0.946 | 0.665 |
| gold features, current 1,904 labels, 5-fold CV that ignores scenes | 0.914 | 0.688 |
| gold features, current labels, scene-grouped (this benchmark) | 0.907 ± 0.025 [0.879, 0.935] | 0.686 ± 0.049 [0.631, 0.741] |

Scene grouping is not what lowers the number. On the same labels it costs 0.007 accuracy and
nothing measurable in balanced accuracy, so neighbouring cells in one field leak very little here.
The gap from 0.946 comes from the **label set**:
- The pickle was scored on an older file of 1,392 labels, 86% of them interphase.
- The current file is 72% interphase.
- Accuracy is dominated by interphase. Reweighting the grouped per-class recalls to the old class
  mix gives 0.927, so prevalence explains half of the gap.
- The rest is interphase recall: 0.963 here against 0.990 in the pickle.

Balanced accuracy does not depend on prevalence. It matches the stored 0.665 within one fold sd.

The gold model's 100 features were selected by importance on labels that overlap these test
folds. Against `gpu+cp` its RF edge (+0.022) is not significant. Its linear-probe edge (+0.10,
p 2e-5) is real, but some of it may be selection leakage. **The clean baseline is `gpu+cp`**: every column, no selection. `gold` is
the reference for what a tuned, hand-picked set reaches.

## What CellDINO-3D has to beat

With scene-grouped folds and the same 1,904 objects:

| read-out | 7 stages, balanced accuracy | 3 classes, balanced accuracy |
|---|---|---|
| random forest | `gpu+cp` 0.664 [0.619, 0.710]; `gold` 0.686 | `gpu+cp` 0.899 [0.866, 0.932]; `gold` 0.904 |
| linear probe | `gpu+cp` 0.618 [0.569, 0.668]; `gpu` 0.724 | `gpu+cp` 0.876 [0.825, 0.927]; `gpu` 0.914 |
| kNN (k=10, cosine) | `gpu+cp` 0.414 [0.369, 0.459]; `gold` 0.587 | `gpu+cp` 0.679 [0.630, 0.728]; `gold` 0.829 |

The corrected intervals are about ±0.045 on 7-stage balanced accuracy. On these 1,904 labels, an
embedding needs a paired gain of roughly +0.04 over `gpu+cp` (RF) before `pairwise.csv` calls
it significant. Judge it on the paired difference, not on overlapping marginal CIs.

Three observations bear on how to read the comparison:

- **The kNN and the linear probe are the read-outs that test an embedding.** On the 657 raw
  columns the kNN does poorly. Cosine distance over hundreds of standardised, partly redundant
  measurements is dominated by features that do not separate the stages. The kNN also has no class
  weighting, so with 72% interphase it collapses toward interphase: it calls 100% of prophase and
  44% of apoptotic objects interphase (`confusion_gpu+cp.png`). A self-supervised embedding is
  expected to win there first.
- **The 24 `gpu_*` features are the strongest linear-probe set.** On 7 stages they score 0.724
  against 0.618 for all 657 columns. A logistic regression over 657 columns with ~1,500 training
  rows overfits, and the 24 volume, intensity and shape features carry most of the linear signal.
  Report an embedding's linear probe against `gpu` as well as `gpu+cp`.
- Per class, prophase (16 labels) and anaphase (60) are where every set fails. A gain confined to
  those classes moves 7-stage balanced accuracy a lot and the 3-class number hardly at all.

Score the embeddings the same way, adding the parquet files as extra tables:

```bash
bfs classifier-benchmark ... --feature-sets gpu+cp,emb:celldino3d_mitotic_v1,emb:celldino3d_random,all \
  --extra-tables embeddings_trained.parquet,embeddings_random.parquet --gold-model ...
```

`pairwise.csv` then gives each embedding's paired difference against `gpu+cp`. The random-init
control `emb:celldino3d_random` measures what the architecture and crop alone contribute.

## Results: trained CellDINO-3D against the hand-crafted features (2026-11-06)

`celldino3d_mitotic_v1` is a CellDINO-3D model pretrained on this plate's own nuclei: 107,964
objects, labels never read, 100 epochs, 26.3 GPU hours on one GPU, 384 dimensions, the teacher
backbone of the last epoch. `celldino3d_random` is the same architecture with random weights.
Both were extracted in fp32 and joined on `(scene_id, timepoint, object_id)` as embeddings-only
parquet tables. The model dir and both tables are under
`D:\BFS_celldino3d_models\plate_3500008816_v1\`; the reports are in
`reports\classifier_benchmark\celldino3d_7class\` and `celldino3d_merged\` next to the baseline.

The embeddings cover 107,964 of the 108,295 feature-table objects. The 331 missing are under
0.63 µm³, below CellDINO-3D's `min_voxels`, and two of them are annotated. The scored set is
therefore **1,902** objects (apoptotic 96, every other count as above), and the baseline rows
were re-run on those 1,902 so every pair is on the same folds. `gpu+cp` moves from 0.664 to
0.663 on the two fewer objects.

```bash
bfs classifier-benchmark "<project>/annotations/mitotic_annotations_20261104_094115.json" \
  "<project>/features/BROffsetCorrected_AttenuationCorrected_Crop_features.csv" \
  --feature-sets gold,gpu+cp,emb:celldino3d_mitotic_v1,emb:celldino3d_random,gpu+cp+emb:celldino3d_mitotic_v1,all \
  --gold-model "<project>/models/BROffsetCorrected_AttenuationCorrected_Crop/random_forest_classifier_20261103_095448.pkl" \
  --extra-tables "<project>/reports/classifier_benchmark/_staged/emb_trained.parquet,<project>/reports/classifier_benchmark/_staged/emb_random.parquet" \
  --output-dir "<project>/reports/classifier_benchmark/celldino3d_7class" --folds 5 --repeats 5 --seed 0
# the same command with --merge-classes default --output-dir .../celldino3d_merged
```

The two staged tables are the model's `embeddings_trained.parquet` and `embeddings_random.parquet`
cut to the key and the `emb_*` columns, as the
[embeddings guide](celldino3d-embeddings.md#scoring-with-bfs-classifier-benchmark) describes:
an extra table's other columns (`track_id`, `n_voxels`, centroids) would otherwise join every
feature set.

### Seven stages

Balanced accuracy, mean ± sd over the 25 folds [95% CI, corrected resampled t]:

| set | n | random forest | linear probe | kNN (k=10, cosine) |
|---|---:|---|---|---|
| gold | 100 | 0.674 ± 0.058 [0.609, 0.739] | 0.723 ± 0.051 [0.666, 0.780] | 0.595 ± 0.035 [0.555, 0.634] |
| gpu+cp | 657 | 0.663 ± 0.040 [0.619, 0.708] | 0.615 ± 0.048 [0.562, 0.668] | 0.418 ± 0.036 [0.378, 0.458] |
| **emb:celldino3d_mitotic_v1** | 384 | **0.705 ± 0.050 [0.649, 0.761]** | 0.678 ± 0.046 [0.627, 0.729] | **0.628 ± 0.029 [0.596, 0.660]** |
| emb:celldino3d_random | 384 | 0.456 ± 0.025 [0.428, 0.484] | 0.375 ± 0.025 [0.347, 0.403] | 0.369 ± 0.017 [0.350, 0.387] |
| **gpu+cp+emb:celldino3d_mitotic_v1** | 1041 | **0.725 ± 0.050 [0.669, 0.782]** | 0.698 ± 0.045 [0.648, 0.749] | 0.594 ± 0.034 [0.555, 0.632] |
| all | 1425 | 0.704 ± 0.047 [0.651, 0.756] | 0.695 ± 0.038 [0.652, 0.737] | 0.612 ± 0.042 [0.566, 0.658] |

Accuracy is 0.904 to 0.912 for every set but the random control (0.810), so the sets differ only
on the rare classes. Per-class recall (random forest):

| set | interphase | prophase | prometaphase | metaphase | anaphase | telophase | apoptotic |
|---|---:|---:|---:|---:|---:|---:|---:|
| gold | 0.963 | 0.127 | 0.652 | 0.883 | 0.483 | 0.850 | 0.762 |
| gpu+cp | 0.969 | 0.040 | 0.660 | 0.889 | 0.453 | 0.864 | 0.768 |
| emb:celldino3d_mitotic_v1 | 0.960 | 0.333 | 0.732 | 0.903 | 0.450 | 0.838 | 0.718 |
| emb:celldino3d_random | 0.914 | 0.000 | 0.151 | 0.730 | 0.027 | 0.797 | 0.573 |
| gpu+cp+emb:celldino3d_mitotic_v1 | 0.957 | 0.257 | 0.743 | 0.907 | 0.537 | 0.890 | 0.787 |
| all | 0.958 | 0.143 | 0.735 | 0.906 | 0.517 | 0.901 | 0.767 |

Paired differences in balanced accuracy against `gpu+cp`, (set - gpu+cp) [95% CI], with the
corrected resampled t-test's p:

| set | random forest | linear probe | kNN |
|---|---|---|---|
| gold | +0.011 [-0.036, +0.058], p 0.64 | +0.108 [+0.062, +0.155], p 6e-5 | +0.177 [+0.111, +0.242], p 1e-5 |
| emb:celldino3d_mitotic_v1 | +0.042 [-0.017, +0.100], p 0.15 | +0.063 [+0.001, +0.126], p 0.047 | +0.210 [+0.151, +0.269], p 1e-7 |
| emb:celldino3d_random | -0.207 [-0.251, -0.163], p 9e-10 | -0.240 [-0.291, -0.189], p 1e-9 | -0.049 [-0.095, -0.003], p 0.036 |
| gpu+cp+emb:celldino3d_mitotic_v1 | +0.062 [+0.005, +0.118], p 0.033 | +0.084 [+0.042, +0.125], p 4e-4 | +0.175 [+0.136, +0.215], p 3e-9 |
| all | +0.040 [-0.003, +0.084], p 0.067 | +0.080 [+0.037, +0.123], p 7e-4 | +0.194 [+0.134, +0.253], p 6e-7 |

Two more pairs matter. Trained against random init, the pretraining itself:
+0.249 [+0.190, +0.308] (RF, p 6e-9), +0.303 (probe), +0.259 (kNN). Trained against `gold`:
+0.031 [-0.036, +0.098] (RF, p 0.35), -0.045 (probe, p 0.08), +0.033 (kNN, p 0.09).

### Three classes (`--merge-classes default`)

Interphase 1,375, mitotic 431, apoptotic 96.

| set | n | random forest | linear probe | kNN |
|---|---:|---|---|---|
| gold | 100 | 0.903 ± 0.033 [0.866, 0.940] | 0.916 ± 0.036 [0.876, 0.955] | 0.828 ± 0.040 [0.783, 0.872] |
| gpu+cp | 657 | 0.899 ± 0.023 [0.874, 0.924] | 0.877 ± 0.044 [0.827, 0.926] | 0.665 ± 0.050 [0.610, 0.721] |
| emb:celldino3d_mitotic_v1 | 384 | 0.841 ± 0.052 [0.783, 0.899] | 0.881 ± 0.042 [0.835, 0.928] | 0.857 ± 0.054 [0.797, 0.916] |
| emb:celldino3d_random | 384 | 0.764 ± 0.051 [0.707, 0.822] | 0.710 ± 0.032 [0.674, 0.745] | 0.749 ± 0.029 [0.717, 0.782] |
| gpu+cp+emb:celldino3d_mitotic_v1 | 1041 | 0.907 ± 0.023 [0.881, 0.933] | 0.914 ± 0.030 [0.880, 0.948] | 0.788 ± 0.062 [0.719, 0.857] |
| all | 1425 | 0.880 ± 0.027 [0.850, 0.909] | 0.904 ± 0.037 [0.863, 0.945] | 0.861 ± 0.031 [0.826, 0.895] |

Per-class recall (random forest): `gpu+cp` 0.977 / 0.931 / 0.788, `emb:celldino3d_mitotic_v1`
0.979 / 0.923 / **0.620**, the concatenation 0.981 / 0.942 / 0.799 (interphase / mitotic /
apoptotic). Against `gpu+cp`, the embedding alone is -0.058 [-0.118, +0.002] (RF, p 0.059) and
`gold` beats it by +0.062 [+0.026, +0.098] (p 0.002); the concatenation is +0.009 (p 0.31), the
probe +0.037 [+0.000, +0.074] (p 0.049), the kNN +0.192 [+0.111, +0.273] (p 6e-5) for the
embedding alone.

### Reading the result

- **On the production read-out the seven-stage comparison is inconclusive.** The embedding alone
  scores +0.042 [-0.017, +0.100] against `gpu+cp` (p 0.15) and +0.031 [-0.036, +0.098] against
  `gold` (p 0.35) with the random forest. Both intervals admit a deficit as well as a gain, so
  these 1,902 labels neither show the embedding beating the hand-crafted features nor rule it
  out. The point estimate sits at the ~+0.04 the baseline named, but the embedding's larger
  fold-to-fold spread (sd 0.050 against 0.040) widens its interval. On three classes `gold` is
  significantly better than the embedding alone (+0.062, p 0.002; see the apoptotic point below).
- **Concatenating the embedding onto `gpu+cp` is the only set that beats `gpu+cp` significantly
  with the random forest** (+0.062, p 0.033). The two families carry different information: the
  embedding lifts prophase recall from 0.04 to 0.33 and prometaphase from 0.66 to 0.73, the
  hand-crafted features hold apoptotic and telophase, and the union gets the best of each
  (anaphase 0.54, the only set above 0.5).
- **As a metric space and under a linear probe the embedding beats `gpu+cp` clearly.** kNN
  balanced accuracy is +0.21 over `gpu+cp` on seven stages and +0.19 on three (both p < 1e-4),
  and the linear probe is +0.063 (p 0.047). Against `gold` the picture is mixed: the kNN
  difference is +0.033 (p 0.09) and the gold linear probe is higher (0.723 against 0.678,
  p 0.08). The kNN is the read-out the baseline predicted an embedding would win first, and it
  is where a self-supervised representation is used in practice (retrieval, clustering,
  profiling).
- **Pretraining is the largest effect in the table.** Trained against random init is +0.25 (RF),
  +0.30 (probe) and +0.26 (kNN); the random control is below `gpu+cp` on every read-out but the
  3-class kNN.
- **The embedding alone loses on apoptotic nuclei.** On three classes its random-forest apoptotic
  recall is 0.62 against 0.79 for `gpu+cp`, which drives the one significant deficit in the table
  (`gold` +0.062, p 0.002). Nothing in the pretraining objective asks the model to separate dying
  nuclei, and 19 of the 115 annotated apoptotic nuclei have no segmented object at all. The
  concatenation recovers the class (0.80).
- `all` (1,425 columns) adds the 384 random-init columns to `gpu+cp+emb:celldino3d_mitotic_v1`
  (1,041). It is lower on the random forest (0.704 against 0.725; 0.880 against 0.907 on three
  classes) and level on the linear probe, and higher only on the kNN (0.612 against 0.594;
  0.861 against 0.788 on three classes).

These numbers come from the model's own `extract` output passed through `--extra-tables`.
Running the same model through the BFS feature stage (`emb_enabled`, backend `celldino3d`,
see [CellDINO-3D embeddings](celldino3d-embeddings.md)) is the publishable path; the two must
agree to 1e-4 per vector, and that check has not been run on the full plate yet.
