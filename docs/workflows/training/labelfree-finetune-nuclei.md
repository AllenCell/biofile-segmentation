---
modality: label-free fluorescence prediction (nuclei)
magnification: any
dimensions: 3D
channels:
  - Brightfield / DIC (model input)
  - Fluorescent nuclei (regression target)
sample_type: any BFS project with a fluorescent nuclear channel
expected_runtime: L
gpu_required: true
outcome: |
  Fine-tune the Allen nuclei label-free model (ANM) from your own BFS project so the predictor reproduces your microscope's fluorescent nuclei from brightfield. Exhaustive recipe: data requirements, the raw-vs-preprocessed experiment, how to choose the loss function (with hard-won stability lessons), how to sharpen boundaries for tracking/instance segmentation, and how to adapt it to a brand-new microscope dataset.
---

# Label-free fine-tune — nuclei (ANM)

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-nuclei.html) · [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/labelfree-finetune-nuclei/> after the next deploy.
<!-- bfs:md-only-banner-end -->

This recipe fine-tunes the bundled **Allen Nuclei Model (ANM)** label-free predictor on your own data. The trainer pairs the brightfield channel (model input) with the fluorescent nuclear channel (regression target) from an existing BFS project, fine-tunes the DynUNet backbone, and emits a drop-in `<model_name>_epoch<NNN>.ckpt` for the label-free preprocessing path.

It is written to be **exhaustive**: by the end you should be able to take a microscope you've never trained on before, point the trainer at it, pick the right loss, avoid the training-stability traps we hit, and ship a model whose predicted nuclei are tight enough for **tracking and instance segmentation**. For the cell/membrane equivalent, see [`labelfree-finetune-cell`](labelfree-finetune-cell.md).

## The one mental model to hold: this is virtual staining, not segmentation

The label-free model is a **3D image-to-image regression** (DynUNet, 1 input channel → 1 output channel). It predicts a *fluorescence-like intensity image* from brightfield — it does **not** output probabilities or a segmentation. Downstream, **Cellpose segments the predicted fluorescence** to get nuclei instances.

Two consequences that drive every decision below:

1. **The default L1/MSE loss optimizes toward the per-voxel conditional median.** Under the ambiguous brightfield→fluorescence mapping, that renders each nucleus edge as a smooth intensity *ramp* rather than a sharp step. Cellpose follows intensity gradients, so a ramped edge makes its flows overshoot → **masks inflate / boundaries sit outside the true nucleus**. In our experiments, matched-object IoU plateaued around **0.70** (AP@0.5 ≈ 0.42) even with a well-fit model — detection was fine, *boundary conformance* was the ceiling.
2. **The float prediction is contrast-stretched to uint16 before Cellpose.** Where the white-point lands controls how much of the nucleus-core intensity gradient survives (see [Sharpen boundaries without retraining](#sharpen-boundaries-without-retraining-the-out_max_percentile-lever)).

So "make the boundaries tighter" is mostly a question of **edge-aware loss** + **the seg-eval contrast stretch**, not network capacity.

## What this recipe gives you

- A fine-tuned nuclei predictor at `<output_dir>/training/<model_name>/<model_name>_epoch<NNN>.ckpt` (the epoch is the best-test-loss one, e.g. `n_finetune_epoch090.ckpt`).
- The exact training config (`config.yaml`), regression metrics (`eval_metrics.csv`), a loss curve, the per-epoch loss table + a frozen copy of the recipe (`recipe.md`/`recipe.txt`).
- With `--seg-eval`, an **instance-level** accuracy report on the held-out volumes (`accuracy_vs_iou.csv`, depth/CNR) — the numbers that actually predict tracking/segmentation quality.
- A head-to-head **raw vs preprocessed** comparison telling you whether z-attenuation is a training-data or a preprocessing-pipeline property for your scope.

## Run the published example

The example dataset is the 19 paired wells that the published nuclei model `n_l1gb_nogate` was trained (15) and held out (4) on: plates 3500008807, 3500008811, 3500008816 and 3500008817, one timepoint each, 4 channels (488 = CAAX membrane, 640 = H2B nuclei, EM B525/50, TL = brightfield), 305 planes at 0.162 × 0.162 × 0.5 µm (1192 × 1192 px; 1450 × 1450 for plate 3500008807). That model is `Nikon_40x_WI_l1grad_boundary/nuclei/n_l1gb_nogate_epoch090.ckpt` (sha256 `0c02e196e8fc499e24a04f1a4405773a7992f02f7dc81326150edaa49d85bf5d`), the label-free nuclei model of Figure S1 and of the Figure 1 label-free channels. The one-scene test is the held-out well `s3://allencell/aics/bfs2_segmentation_tracking_datasets/raw_nd2/3500008816/3500008816_20260624_B2_1.nd2`. The images and both black references are publicly readable: BFS reads them anonymously when no AWS credentials are set.

> **Draft.** These settings were re-authored on 2026-11-17 from the published run records and have not been run with current BFS yet. The shipped settings name the two Cellpose models of the gold masks by their public URLs (table below), so the segment stage uses the models that made the published masks.

The recipe reproduces the processing that made the training inputs:

| Step | What ran | Record |
|---|---|---|
| Crop | each well's object-count 3D bounding box (115 %), carried per row in both file lists | the published file list `file_list_20260718_214824.csv` (project `no_batch_norm_trainingset`); every box was checked pixel-exact against the public raw |
| Black reference | image mode, 100 ADU offset, channels 0 and 1; `Br_20260616.nd2` for plate 3500008807 and `br_20260622.nd2` for the other plates, per row | the same file list |
| Z attenuation | `exp` on channels 0 and 1, trusting the crop's Z extent, 60 px debris mask | the four plate runs of 2026-07-16 (`bfs batch`, bfs2 2.26.1 on source commit `04a51265a`): each config snapshot equals its logged CSV block |
| Denoise | Cellpose 3 `denoise_cyto3` of channels 0 and 1 on the black-reference + attenuation output, constant recast per plate (`const_ch0/1_raw_max`, `out_min`, `out_max`, per row) | the same snapshots; they differ only in the recast |
| Gold masks | `3d_flows` on the denoised crops: nuclei (C1) with `H2B_3D_compare_cpdino`, cells (C0) with `cpsam_20250930_083829`, flow threshold 0, cellprob 0, minimum size 1000 and 2000, `nuclei_by_cell` | `processing_parameters_20260718_221900.csv` (BFS2 2.27.0), equal to its logged block |

`bfs2.tools.batch_norm` measured each plate's recast: `raw_max` 5.87 × (cyto) and 3.13 × (nuclei) the median per-slice p99, `out_min` the output mode, `out_max` the output P99.99. Plates 3500008807 and 3500008816 were then re-recast to a uniform 5000 black point by a script outside BFS, and their rows carry the resulting `out_min`, which reproduces those files to within uint16 requantization. Plates 3500008811 and 3500008817 were re-run that afternoon and never re-recast: their targets have 2–35 % zero voxels, against 58–80 % on the other two plates (12 sampled planes of each plate's first well). `seg_roi_min_size` is 10000, the value the 2026-07-18 run used: BFS 2.27.0 never mapped the CSV's 1000 onto the segmentation request, whose default then overrode it. Settings BFS added after these runs are set so that the code runs as it did then: `seg_tile_grid=cellpose`, `seg_roi_extend_dim_edges=False`, `zatt_debris_clamp_fit_end=False`, and a blank `zatt_debris_area_max_um2`, so the debris mask uses `zatt_debris_area_max=60` px. Code changes that have no setting remain, so compare a run with the archived stages before relying on it.

```bash
bfs recipes prepare labelfree-finetune-nuclei my-labelfree-finetune-nuclei
# first one scene, to test the settings:
bfs batch my-labelfree-finetune-nuclei/configs/processing_parameters.csv my-labelfree-finetune-nuclei/paths_csv/file_list.csv \
  --output-dir my-labelfree-finetune-nuclei --stages preprocess,segment --gpu=True
# then all 19 wells:
bfs batch my-labelfree-finetune-nuclei/configs/processing_parameters.csv my-labelfree-finetune-nuclei/paths_csv/file_list_full.csv \
  --output-dir my-labelfree-finetune-nuclei --stages preprocess,segment --gpu=True
```

Run the full list with `bfs batch`: it applies each row's black reference, crop box and recast. Denoising needs the Cellpose 3 environment (`cp3_python` or `cp3_env_path` in the project's settings). The recipe sets the gold-mask models below by their public URLs in the paper's data release; segmentation downloads each once into the Cellpose model cache and refuses a file whose sha256 differs:

| Setting | Model | Public URL (pinned by sha256) |
|---|---|---|
| `seg_model_nuc` | `H2B_3D_compare_cpdino` | `https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/H2B_3D_compare_cpdino#sha256=614022963be86e765802c14bf13aedb3dc6130b074edec87c409f80284027acc` |
| `seg_model_cyto` | `cpsam_20250930_083829` | `https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/cpsam_20250930_083829#sha256=f9807c3daf11569c11baff58d281073fb17328558292048e20e452e3f453af34` |

In the GUI, open `my-labelfree-finetune-nuclei` as the project; in the Claude window, ask to use recipe `labelfree-finetune-nuclei`. Expected results, from the published run on the test scene: `preprocessed/Raw_Crop/3500008816_20260624_B2_1_S0/` (C0, C1, C3) and `preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/3500008816_20260624_B2_1_S0/` (C0, C1), each 222 × 823 × 793 voxels, and gold masks with 188 nuclei (C1) and 255 cells (C0). The published gold-mask run failed on `001_3500008817_20260622_B2_1` (`No cyto model for device 1`), so that training stack had no masks; a rerun writes them.

<a id="train-the-published-model"></a>

### Train the published model

Training is a command, not a pipeline stage. This is the command the published run executed (the first line of its log, and its `provenance_run` record), with this project's paths. The `Reproduce this run` line of that run's `recipe.txt` is not it: it omits `--holdout-stems` and `--cnr-gate False`.

```bash
bfs train_labelfree \
  --project-dirs my-labelfree-finetune-nuclei \
  --init /path/to/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt \
  --compartment nuclei --fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop --use-aligned auto \
  --input-suffix _input.tif --target-suffix _target.tif \
  --output-dir my-labelfree-finetune-nuclei/training_out --model-name n_l1gb_nogate \
  --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0 \
  --gpu-resident-stacks True --prefetch True \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True --aug-noise-std 0.0 \
  --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 --grad-accum-steps 1 \
  --n-epochs 100 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 \
  --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 \
  --holdout-stems 002_3500008807_20260616_B2-2_S0_T0001,002_3500008817_20260622_B2_2_S0_T0001,004_3500008811_20260623_B2_4_S0_T0001,3500008816_20260624_B2_1_S0_T0001 \
  --eval-every-n-epochs 2 --early-stop-patience 10 --early-stop-min-delta 1e-4 --snapshot-every-n-epochs 10 \
  --cnr-gate False --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.3 --cnr-gate-fl-source raw \
  --oversample-fraction 0.3 --predictions-csv /path/to/classification/predictions.csv \
  --recursive True --gpu True --seed 0 \
  --seg-eval True --seg-eval-out-max-percentile 99.5
```

The published run also passed `--gpu-device 0`, a choice of machine. The 15/4 split is the pinned `--holdout-stems` list: when it is set, `--test-split` and `--seed` do not choose the held-out stacks, and the run's `training_set.csv` lists the 15 that trained. `--seg-eval` segments the predictions with the project's `seg_model_nuc`, so set it as above. Two inputs are not public yet:

- `--init`: the released base checkpoint `Nikon_40x_WI_case1/nuclei/epoch_590.ckpt` (sha256 `d427fdf2ece707352c9c425af338e8ce36b53ad004abe6307bfbfb37d5dff90e`).
- `--predictions-csv`: the project's random-forest phase predictions, which `--oversample-fraction 0.3` uses to over-sample non-interphase tiles. The run read `classification/predictions.csv`, written on 2026-08-23 by `random_forest_classifier_20260814_084058.pkl` from the project's features; that file was overwritten on 2026-08-25. Without it, drop both flags: the model still trains, without the boost, and its numbers will differ.

The published run (BFS2 2.31.0, 2026-08-23) trained 15 stacks at 3,014 crops per epoch, kept epoch 90 of 100 (best test loss 0.32748; 301,400 crops in all) and scored the 4 held-out stacks at AP@0.5 0.7286, AP@0.75 0.4879 and mAP 0.4693 (`training_report.json`, `accuracy_vs_iou.csv`).

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe labelfree-finetune-nuclei
bfs examples dry-run bfs-examples --recipe labelfree-finetune-nuclei
```

The generated `bfs-examples/labelfree-finetune-nuclei/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four paired brightfield/nuclear fluorescence volumes. The existing training command discovers channel 2 inputs and channel 0 targets, writes three training pairs, holds out example_03 and exports its reproducible recipe. It uses --init scratch with --dry-run=True to avoid requiring weights during staging; this is not a completed fine-tune.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use paired transmitted-light and nuclear fluorescence volumes from the same scene, timepoint, and grid. Keep independent scenes/specimens for evaluation and retain the raw fluorescence reference. The detailed data requirements and measured experiments below explain how to choose sampling, training support, and holdouts; their measured results are evidence for those datasets, not a guarantee for a new microscope.

## Starter configuration

The [starter CSV](configs/labelfree-finetune-nuclei.csv) is a **processing-parameter preset for preparing a BFS project**, not a trainer argument file. Import it into a new project before Load Data, assign the actual brightfield, nuclei, and cell channels, verify XY/Z sampling, and save the effective project configuration. It enables raw extraction and preparation of both mask compartments for evaluation. Choose suitable segmentation models and verify the resulting masks.

Training options such as `--init`, `--compartment`, `--loss`, and `--n-epochs` belong on `bfs train_labelfree`, as shown in the complete commands below. The old CSV rows named `base_model` and `use_amp` were not supported processing controls. Do not import training hyperparameters as if they configured the GUI pipeline.

## GUI walkthrough

1. **Load Data:** import the preparation preset, select a representative paired acquisition, assign brightfield and fluorescence channels, and check axes, spacing, and alignment. Save the file list and effective parameters.
2. **Preprocess:** save the raw reference and prepare the target source you intend to train against. If comparing raw and corrected targets, preserve both and document the exact correction chain.
3. **Segment:** generate and review the fluorescent reference masks with the appropriate nuclei/cell models. These are evaluation references, separate from the label-free predictions being assessed.
4. **Visualize:** inspect paired brightfield, fluorescence, and masks at multiple depths. Exclude or separately record misaligned, clipped, saturated, or unusable examples according to a rule fixed before the comparison.
5. **Prepare the split:** record the actual surviving scene stems used for training and holdout. Keep related observations together; do not split nearby frames of the same specimen across train and evaluation.
6. **Train from the CLI:** run the preflight and the full training command below in the model-training environment. The GUI preparation CSV does not launch label-free training.
7. **Deploy for inspection:** select the resulting model directory/configuration in **Preprocess → Label-Free**, run a separate held-out project, and compare predictions and resulting instance masks against its fluorescent reference. Retain the checkpoint, config, metrics, and split record.

## CLI alternative

First run a trainer preflight with an actual compatible initialization checkpoint and prepared project:

```bash
bfs train_labelfree --project-dirs /path/to/project \
  --init /path/to/models/nuclei/model.ckpt --compartment nuclei \
  --fl-source preprocessed --output-dir /path/to/training-output \
  --model-name nuclei_training_trial --dry-run=True --gpu=True
```

Use the detailed **Quick start** and **exact recipe** commands below for a full run, replacing their checkpoint/project paths and holdout stems with your own. Copy the chosen command to the training record, including all loss, gate, evaluation, and stopping options. Preflight success checks data discovery; it does not complete training or validate predictions. If using class-aware oversampling, supply the matching predictions CSV and verify object identities as described below.

The checkpoint determines the model architecture and default ROI when `--roi-size` is omitted. Do not pass the literal string `from-checkpoint` as a size. Confirm GPU memory use on the first training run before increasing batch size or concurrency.

<a id="best-result"></a>

## Best result — `n_l1gb_nogate`

> **Which recipe for which data.** "Best" here means the best arm of the 2026-08 loss sweep, on single-timepoint stacks. Later sections add recipes for other cases (mitotic nuclei, another plate, a time-lapse plate); [Which recipe to start from](#which-recipe-to-start-from) lists them.

The winning nuclei arm of the 2026-08 sweep. Every number below is from its own
`training_report.json` / `accuracy_vs_iou.csv`, scored on a **pinned 4-volume holdout** at
`--seg-eval-out-max-percentile 99.5`.

| AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU | Pearson | SSIM | PSNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **0.7286** | **0.4879** | **0.4693** | 79.6% | 0.6578 | **0.8426** | 0.7085 | 27.36 |

15 training stacks · 301,400 crops total (271,260 at plateau) · best test loss at **epoch 90 of
100** · 3.7 h on one GPU.

> ⚠️ Those are **holdout aggregates, and one hard specimen supplies 64% of the objects**. On the
> three representative stacks the same model reaches **R@0.5 0.886 / R@0.75 0.709 / mean IoU
> 0.7299** — see [read every aggregate per-stack](#read-every-aggregate-on-this-page-per-stack-one-specimen-supplies-64-of-the-holdout).

<a id="read-every-aggregate-on-this-page-per-stack-one-specimen-supplies-64-of-the-holdout"></a>

### ⚠️ Read every aggregate on this page per-stack — one specimen supplies 64% of the holdout

The four pinned holdout volumes are wildly unequal in object count, and the largest is also the
hardest. `002_3500008807_20260616_B2-2_S0` contributes **657 of 1,025 objects (64%)**, so it
outvotes the other three combined 2:1 and effectively *is* the benchmark.

Per-stack recall for the best arm (`n_l1gb_nogate`):

| holdout stack | n | % of eval | R@0.5 | R@0.75 | mean IoU | median z | max z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `002_3500008807_B2-2` | **657** | **64.1%** | 0.746 | **0.382** | 0.6174 | 61.2 µm | 127.2 µm |
| `3500008816_B2_1` | 188 | 18.3% | 0.846 | 0.617 | 0.6936 | 49.9 µm | 103.2 µm |
| `004_3500008811_B2_4` | 95 | 9.3% | **0.968** | **0.821** | **0.7775** | 36.9 µm | 69.7 µm |
| `002_3500008817_B2_2` | 85 | 8.3% | 0.882 | 0.788 | 0.7570 | 31.0 µm | 66.0 µm |

**The aggregate understates the model by a wide margin:**

| | n | R@0.5 | R@0.75 | mean IoU |
| --- | --- | --- | --- | --- |
| all four *(what the tables on this page report)* | 1,025 | 0.796 | **0.500** | 0.6578 |
| **excluding `8807_B2-2`** | 368 | 0.886 | **0.709** | 0.7299 |
| `8807_B2-2` alone | 657 | 0.746 | 0.382 | 0.6174 |

On the three clean stacks the same model reaches **R@0.75 0.709** against the published 0.500 —
**42% higher** — and on `8811_B2_4` it reaches **R@0.5 0.968 / R@0.75 0.821 / mean IoU 0.778**.

**That volume is a multi-layered lumenoid**, and the three things that make it hard are confounded
with each other: the stacked layers scatter heavily toward the top of the stack, it is the deepest
sample (median object at 61 µm against 31–37 µm for the easy pair, reaching 127 µm), and its gold
masks fragment worst past 80 µm — so an unknown part of its low score is the
[reference degrading](#the-roll-off-past-80-m-is-largely-a-ground-truth-artefact-do-not-quote-it-as-model-accuracy)
rather than the model failing.

**The training set carries the same bias.** The `3500008807` lumenoids are 4 of 15 training stacks
(27%) but **40% of the tiles actually trained on** (1,168 of 2,952), because a multi-layered sample
is taller and yields more crops. So the model spends a disproportionate share of its budget fitting
the hardest, most-scattered material — which is defensible for robustness, but means both the training
mix and the eval mix are skewed toward the tallest, most-scattering specimens. Every stack in
this dataset is a 3D spheroid/lumenoid culture — there are no monolayers — so "representative"
here means the shallower spheroids (objects to ~70 µm), not a flat culture.

**What this does and does not change.** The shift is nearly uniform — every arm gains **+0.20 to
+0.22** R@0.75 when the stack is dropped — so the **rankings and every A/B conclusion on this page
still hold**. What changes is the absolute level: quote 0.709, not 0.500, as this model's recall on
representative material, and always say which stacks a number covers. Full per-stack numbers for
every arm are in `PER_STACK_RESULTS.csv`.

> **For your own sweeps:** pin the holdout by *object count*, not by volume count. Four volumes
> sounds balanced and was not — a 657-object specimen and an 85-object one carry the same nominal
> weight while differing 8x in influence. Report per-stack alongside the aggregate, or one hard
> specimen silently becomes your benchmark.

![AP against IoU threshold for the best nuclei and best cell runs; nuclei holds 0.729 at IoU 0.5 and 0.488 at 0.75, cell drops from 0.679 to 0.208](assets/labelfree-sweep-2026-08/ap-vs-iou-best.png)

The gap between the two curves *is* the compartment difference: both find their objects (AP@0.5
0.729 vs 0.679), but nuclei holds its boundaries far better as the threshold tightens. Cell's
weakness is edge placement, which is why the boundary-weighted loss pays off much more there.

![Train and held-out test loss over 100 epochs; test loss bottoms at epoch 90, which is the checkpoint that gets saved](assets/labelfree-sweep-2026-08/convergence-nuclei-best.png)

Test loss is still creeping down at epoch 90, which is why this page says set epochs high and let
early stopping choose. The saved checkpoint is the **best-test-loss restore**, not the last epoch —
so overshooting costs wall-clock, not quality.

![Two panels against object z-centroid. Left, accuracy: nuclei starts at 0.94, holds near 0.85 to 60 um, then falls to 0.08 by 120 um, while cell stays flat near 0.80. Right, matched-only mean IoU: nuclei declines gently from 0.82 to 0.56 and cell is flat near 0.70](assets/labelfree-sweep-2026-08/iou-vs-depth.png)

**Depth costs you detection, not delineation** — and past ~80 µm most of that apparent cost is the
*reference* failing, not the model. Accuracy here is the fraction of reference objects matched at
IoU 0.5, the same quantity the fluorescence-validation figures plot. Nuclei detection holds to
~60 µm (0.94 → 0.85) then falls to **0.08 by 120 µm**, while matched-only IoU declines only
**0.82 → 0.56**. Cell is flat on both axes (~0.80, ~0.70).

<a id="the-roll-off-past-80-m-is-largely-a-ground-truth-artefact-do-not-quote-it-as-model-accuracy"></a>

### ⚠️ The roll-off past 80 µm is largely a ground-truth artefact — do not quote it as model accuracy

The FL-derived gold masks **fragment with depth**. Cellpose is segmenting an attenuated
fluorescence channel, and past ~80 µm it returns shrinking partial objects — which then fail to
reach IoU 0.5 against label-free predictions that are the *correct* size.

![Predicted volume as a percentage of the matched gold object, against depth, with matched-object counts as background bars. The curve rises from 94% in the shallowest bin to 116% at 110 um, crossing 100% near 50 um](assets/labelfree-sweep-2026-08/volume-vs-depth.png)

Constructed the way the fluorescence-validation diagnostics construct it — **per matched object**
(predicted volume over its own gold object, only where IoU ≥ 0.5, the rule AP uses), binned by
z-centroid, median per bin, with matched-object counts as background bars. Read it against the FL
figures directly.

Two readings, and they are not in conflict:

- **Where the gold is sound, volume is conserved.** Among matched objects the prediction runs 94%
  of gold in the shallowest bin and 116% at 110 µm — a mild, monotonic over-prediction, not a
  collapse. The CAAX version of this figure *falls* (raw imaging shrinks the cells it still
  detects); ours rises, because here it is the reference that loses volume.
- **The objects that fragment never reach this figure**, because they fail IoU ≥ 0.5 and are
  excluded by construction. That population is what the table below counts, and it is where the
  apparent accuracy roll-off comes from.

| z band (µm) | gold median (vox) | prediction median (vox) | gold / pred |
| --- | --- | --- | --- |
| 0–20 | 73,600 | 66,209 | 1.11 |
| 40–60 | 59,938 | 59,442 | 1.01 |
| 60–80 | 57,237 | 61,158 | 0.94 |
| 80–100 | 47,920 | 59,122 | 0.81 |
| 100–120 | 29,966 | 59,212 | **0.51** |
| 120–140 | 14,380 | 48,689 | **0.30** |

Those are medians over **all** objects, matched or not, which is why they diverge from the figure.
The gold median falls to **20% of its shallow value** by 120–140 µm (73,600 → 14,380 vox); the
prediction median keeps **74%** (66,209 → 48,689). The counts move the same way — in the deepest band the gold has 12 objects where the
prediction has 55. Note the FL source is already `AttenuationCorrected`: the correction does not
rescue the masks at these depths.

The crops make it concrete. Green is the FL gold outline, magenta the label-free prediction:

![Six deep objects, each shown on the FL target and on the label-free prediction. In several rows the magenta prediction outline traces a complete nucleus while the green gold outline is a small fragment inside it, scoring IoU near zero](assets/labelfree-sweep-2026-08/deep-object-crops.png)

Read the bottom two rows: the magenta prediction traces a complete, plausible nucleus while the
green gold outline is a **speck inside it**, scoring IoU 0.02 — recorded as a miss against a model
that was right. Elsewhere the gold marks one nucleus and the prediction correctly segments its
neighbour, which also scores zero.

**Two consequences.**

1. **Depth-stratified accuracy is only trustworthy to ~80 µm** on this data. Beyond that the metric
   is measuring FL segmentation quality as much as label-free quality, and the model is better than
   the number suggests. The headline AP figures are unaffected — they are dominated by the
   shallow bulk where the reference is sound.
2. **The deep bins are also one volume.** `002_3500008807_20260616_B2-2` supplies **208 of the 232**
   objects past 80 µm (and 657 of 1,025 objects overall); two of the four holdout volumes contain
   **no** objects that deep at all. So the far-right points are one specimen's behaviour, not a
   population trend.

If you need trustworthy deep numbers, fix the reference rather than the model: segment the FL
channel per-z-block with depth-adaptive normalisation, or hand-correct gold masks below the depth
where fragmentation starts, and re-derive the depth curves from that.

> ⚠️ **Do not read the `mean_iou` column of `accuracy_vs_zcentroid.csv` as boundary quality.** It
> averages over *unmatched* objects, scoring them 0, so it drops as detection fails and looks like
> a boundary collapse: on this arm it falls 0.78 → 0.22 across depth while matched-only IoU only
> goes 0.82 → 0.56 (same bins as the figure above). Use `accuracy` for detection and recompute IoU over `matched == True` rows of
> `volumetric_object_eval.csv` for delineation. Two gaps in that table to know about: its
> `z_centroid_um` column ships **empty** (seg-eval derives it in memory and never writes it back),
> so bin on `z_centroid` and scale by `voxel_z_um`. The scene *is* recoverable — the `volume`
> column holds the full stem — so always group by it before reading a depth curve, or a
> single-volume effect like the one above stays invisible.

### The exact recipe

The command `n_l1gb_nogate` executed is in [Train the published model](#train-the-published-model), with this recipe's project in place of `no_batch_norm_trainingset`. It pins the holdout with `--holdout-stems` and reads `--predictions-csv` for the oversampling; the short form that stood here left both out.

The four choices that actually earned their place, each measured against an otherwise identical
arm: **`--tile-overlap 0`** (crop budget — the highest-leverage flag), **`--cnr-gate False`**
(+0.034 AP@0.75; the whole-stack gate is a net loss for nuclei), **`l1grad_boundary`** (~1% mAP over
plain `l1` — real but small), and **a pinned holdout**, without which none of the comparisons above
would mean anything. Use `--holdout-stems` rather than `--test-split` for any run you intend to
compare.

> The single biggest lever is not on this command line: **start from a pretrained checkpoint.**
> Same architecture from scratch scores mAP 0.1534 against 0.4693, and finds only 48% of the
> objects.

## Data requirements (what we learned actually works)

| Question | Practical answer (from our runs) |
|---|---|
| How many volumes? | A valid, baseline-quality model came from **~23 single-timepoint 3D scenes**. Fewer works for a quick test; more (independent scenes/timepoints) mainly helps **recall at depth**, not the boundary ceiling. |
| How many epochs? | **100 with early stopping** at `--tile-overlap 0`, then read your own curve. The 2026-08 nuclei arms that ran the full 100 epochs bottomed at **88–90** and crept up 2–3% by 100, so 100 bracketed the minimum. Arms that see fewer crops per epoch converge sooner in epoch terms — the per-tile-gated arm bottomed at 28 and early-stopped at 48, on 1,578 crops/epoch against the ungated 3,014. Earlier runs bottomed at ~15 (23 scenes, overfit +20% by 20) or were still descending at 30 — the right number is dataset-dependent, which is why you set it high and let early stopping decide. The saved checkpoint is the best-test-loss restore **when a holdout exists**, so overshooting costs time, not quality; with no held-out set there is nothing to select on and you get the final epoch instead (the run report's `Weights:` line says which case you are in). Pair `--eval-every-n-epochs 2` with `--early-stop-patience 10`. |
| How many **crops**? | Budget in **passes over unique voxels**, not raw crop count — see [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag). The 2026-08 sweep trained well on 270k crops at `--tile-overlap 0` (100 passes over unique data); an earlier 37k-crop run was badly undertrained at 30 passes. |
| Crop size? | `roi 64×160×160` is ample — nuclei are ~50–75 px in XY, so a 160-px tile has plenty of context. Don't shrink it chasing speed. |
| Single vs multi timepoint? | Single timepoint per scene is fine for a first model. Correlated timepoints reduce variance/overfitting but won't fix a systematic edge offset. |
| Gold masks needed? | Only for `--seg-eval` (instance metrics), `--oversample-fraction`, `l1_boundary`/`l1grad_boundary`, and `--tversky-gate mask`. The model itself trains from the fluorescence target alone. |

## Project layout the trainer autodiscovers

The trainer reads `processing_parameters.csv` from each `--project-dirs` entry, then walks the per-scene `preprocessed/` folders:

```text
/path/to/project/
├── processing_parameters.csv          # nuclei_channel_index, cyto_channel_index, bf_channel_index, voxel_z_um, cellpose model paths
├── preprocessed/
│   ├── Raw_Crop/                       # --fl-source raw  → cropped-but-otherwise-raw fluorescence (Raw/ when not cropped)
│   │   ├── <stem>_S0/  <stem>_S0_C0_T0001.tif  <stem>_S0_C1_T0001.tif  …
│   │   └── <stem>_S1/  …
│   └── BROffsetCorrected_AttenuationCorrected_Denoised_Crop/   # --fl-source preprocessed
│       ├── S0/  …
│       └── S1/  …
└── segmented/                          # gold masks: --seg-eval / oversample / l1(grad)_boundary / tversky-gate
    └── <correction>_3d_flows/<scene>/<stem>_cp_masks.tif
```

- **Input** channel = `bf_channel_index` (brightfield/DIC). **Target** channel = `nuclei_channel_index` (fluorescent nuclei).
- `--fl-source raw` pulls the target from `Raw_Crop/` (`Raw/` in an uncropped project); `--fl-source preprocessed` pulls it from `BROffsetCorrected_AttenuationCorrected_Denoised_Crop/`. An arbitrary folder name is also accepted.
- Multiple `--project-dirs` are pooled, then split by `--test-split` (`--seed` makes the held-out set deterministic).

## Quick start — the recommended recipe

<a id="which-recipe-to-start-from"></a>

**Which recipe to start from.** The command below is a starting configuration for single-timepoint stacks of a dataset you do not know yet, with the CNR gate and early stopping on. None of the models in this table was trained with it:

| Your data | Recipe | `--init` |
| --- | --- | --- |
| Single-timepoint stacks, a first run on an unknown dataset | the command below | a base checkpoint |
| Single-timepoint stacks, to repeat the published model `n_l1gb_nogate` | [Train the published model](#train-the-published-model) | the base checkpoint `epoch_590.ckpt` |
| Single-timepoint stacks where mitotic nuclei have to be drawn well | `mc_c50`, mitotic-centred crops: [the exact recipes](#mitotic-sweep-exact-recipes) | the base checkpoint `epoch_590.ckpt` |
| Another plate of single timepoints | `pad_mit50`, the same with padded centred crops: [Lever 1b](#lever-1b-padding-and-shallow-centring-the-caax-plate) | `mc_c50` |
| A time-lapse plate with one H2B-labelled, tracked position | [Fine-tuning to a time-lapse plate](#fine-tuning-to-a-time-lapse-plate-the-2026-11-models): 20 or 100 frames of that position, the checkpoint chosen on a second position | `pad_mit50` |

The time-lapse recipe turns the CNR gate, the segmentation evaluation and early stopping off and selects the checkpoint on held-out frames of another position, so do not carry the flags of the command below over to it.

This is the configuration we converged on (stable, reproduces baseline quality). It writes train + an instance-level seg-eval in one run:

```bash
bfs train_labelfree \
  --project-dirs "/path/to/project" \
  --compartment nuclei --fl-source preprocessed \
  --init /path/to/anm.ckpt \
  --model-name lf_nuclei_prep \
  --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 \
  --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 \
  --dice-foreground-pctl 70.0 --tversky-gate mask \
  --n-epochs 100 --batch-size 8 \
  --learning-rate 0.0001 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --patch-sampling tile --tile-overlap 0 --overlap 0.25 --sw-batch-size 4 \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True \
  --oversample-fraction 0.3 --predictions-csv /path/to/classifier_predictions/.../predictions.csv \
  --seg-eval True --seg-eval-out-max-percentile 99.5 \
  --eval-every-n-epochs 2 --early-stop-patience 10 --snapshot-every-n-epochs 10 \
  --cnr-gate True --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.3 --cnr-gate-fl-source raw \
  --holdout-stems "scene_a,scene_b,scene_c" \
  --seed 0 --gpu True --gpu-device 0
```

`--seg-eval-out-max-percentile 99.5` is the measured nuclei optimum; cell's is 97.

> ⚠️ **`--cnr-gate True … 0.3` is the shipped default, and this page measures it as a small net loss for nuclei.** Against an otherwise identical arm it gave up **AP@0.75 0.034 (−7.4%)** and mAP 0.006, winning only AP@0.5 and mean IoU by ~0.002 (noise) — see [the sweep, (c)](#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time). It is left on here because the one stack it rejected is a genuinely attenuated volume and the gate is the cheap safety net on an unknown dataset; the lesson is not that attenuation is harmless but that discarding a whole volume to remove its attenuated top is a bad trade. If every stack in your set is known-good, run `--cnr-gate False`, or prefer the per-tile gate.
>
> ⚠️ **`--early-stop-patience` counts *evaluated* epochs, not epochs.** `_should_early_stop` drops the epochs that `--eval-every-n-epochs` skipped before counting, so the real patience in epochs is `patience × eval-every`. With the default `--eval-every-n-epochs 5`, an innocent-looking `--early-stop-patience 12` means **60 epochs** without improvement — early stopping can never fire inside a 60-epoch run, and you get no protection at all. Pick the pair together: `--eval-every-n-epochs 2 --early-stop-patience 10` above stops after 20 epochs of no improvement, with the minimum located to within 2 epochs.

`--oversample-fraction 0.3` boosts rare (e.g. mitotic) tiles using `--predictions-csv`. It needs **both** a phenotype classifier and gold masks on disk; drop both flags if you're missing either — the model still trains, just without the boost. **Check what it is actually boosting**: the flag fires on any *non-interphase* object, so on a set where apoptotic cells are common almost every tile qualifies and the mitotic enrichment is nil. Use `--class-fraction-rules` to name the phases when that is what you want — though see the per-class section: neither reached mitotic delineation.

Three flags in that block differ from what earlier versions of this recipe recommended, each for a measured reason:

- **`--tile-overlap 0`** (was `0.5`) — see [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag). Overlapping tiles re-show voxels already seen this epoch; spending the budget on epochs instead reached ~100 passes over unique data at a third of the wall-clock.
- **`--holdout-stems`** (replaces `--test-split 0.1`) — see [Pin the holdout](#pin-the-holdout-or-your-sweep-is-uninterpretable). A random split silently re-rolls when the dataset changes and will destroy a multi-run comparison.
- **`--n-epochs 100`** with early stopping (was a flat `15`) — at overlap 0 the full-length 2026-08 arms bottomed at epoch 88–90; nothing in the older 30-epoch sweep had converged.

## Choosing the loss function (read this before anything fancy)

`--loss` is the single most consequential knob, and we learned its trade-offs the hard way. Summary first, then the why:

| `--loss` | What it does | Stability | When to use |
|---|---|---|---|
| **`l1`** (default) | MAE; matches the cyto-dl convention | **Rock solid** | Always start here. Reproduces baseline quality. |
| `mse` | Mean squared error | Solid | Rarely better than L1 for this task. |
| **`l1_grad`** | `L1 + grad_weight·\|∇pred − ∇target\|` (z/y/x finite diffs) | **Stable** | The recommended **edge-aware** option — sharpens edges via gradients with none of the SSIM fragility. Start `--grad-weight 0.2`, sweep up to ~0.4. Pair with `--grad-clip-norm 1.0`. |
| **`l1_boundary`** | `Σ(w·\|pred−target\|)/Σ(w)`, `w` heavy on nucleus rims, derived from the FL **instance masks** | **Stable** | Edge-aware via the gold masks (no SSIM). Needs gold masks on disk. `--boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0`. |
| **`l1grad_boundary`** | Rim-weighted **`L1 + gradient`** — the `l1_boundary` weight `w` steers *both* the L1 term and the `l1_grad` gradient term | **Stable** | The strongest edge-aware loss we've measured for nuclei. Needs gold masks. `--grad-weight 0.5 --grad-z-weight 0.5 --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0`. With a uniform weight it reduces exactly to `l1_grad`. |
| `l1_msssim` | `L1 + msssim_weight·(1 − SSIM)` | **Unstable — caution** | Only with a *tiny* weight (≤0.05), a low LR, and weight warmup. See the warning below. |

### The soft-Tversky footprint term (`--dice-weight`) — orthogonal to `--loss`

`--dice-weight > 0` adds `dice_weight · (1 − Tversky(pred, target))` **on top of whatever `--loss` you picked**. It is not a `--loss` value and does not replace one. It pulls training toward the *downstream segmentation objective* — matching the binary footprint Cellpose will end up segmenting — rather than pure intensity reconstruction.

| Flag | Meaning |
|---|---|
| `--dice-weight` | Weight on the `(1 − Tversky)` term. `0` (default) disables it. `0.3` is what we swept. |
| `--tversky-alpha` / `--tversky-beta` | FP / FN penalty. `0.3 / 0.7` penalizes **false negatives** ~2.3× harder — i.e. pushes against the under-filling that plain L1 produces at rims. |
| `--tversky-gate` | How the target footprint is derived: `mask` (binary gold instance masks — **needs gold masks on disk**) or `intensity` (threshold the FL target at `--dice-foreground-pctl`). |
| `--dice-foreground-pctl` | Percentile defining foreground for the `intensity` gate (default `70.0`). |

In our nuclei sweep, `l1grad_boundary` **+** `--dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 --tversky-gate mask` was the best-performing recipe on a matched split. See below.

<a id="experiment-1-the-single-term-losses-a-cautionary-result-dont-assume-edge-aware-wins"></a>

<a id="experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time"></a>

### The 2026-08 sweep — converged, pinned, one flag at a time

Experiment 2's two generations differed in training data, holdout *and* tile overlap, so its
loss ranking and its checkpoint ranking disagreed and neither was clean. This sweep fixes that:
**one pinned 4-volume / 1025-object holdout shared by every row**, 100 epochs to a real minimum,
`--tile-overlap 0`, and exactly one flag changed at a time. Full parameters in
[Reproducing this](#reproducing-this-the-exact-run-parameters).

Every arm table below carries a **wall-clock** column: `total_runtime_s` from the run's
`training_report.json` — the training loop plus its in-loop held-out and regression evals, on one GPU.
It excludes the post-run Cellpose seg-eval (another 40–100 min per arm; see
[Wall-clock](#wall-clock-40-of-an-arm-is-not-training)). Arms that shared a GPU with a concurrent
job read longer than the recipe alone would cost, so compare the column within a table, not across sweeps.

Every arm table also carries **crops @ plateau** — `crops_seen_at_plateau` from the same report, i.e. what the **saved** checkpoint actually trained on — for the validation-selected runs on this page. The trainer restores best-test-loss weights when a holdout exists, so this sits below `crops_seen_total`, and two arms with the same total can differ here purely because their best epochs differ. **With no held-out set** there is no plateau to select on: the saved checkpoint is the final epoch and the report computes this field as `crops_per_epoch × (plateau_epoch or 0)` = **0**, so read `crops_seen_total` instead. The run report's `Weights:` line says which case you are in; every arm tabulated here is validation-selected. Compare arms on crops, not epochs: `--roi-size`, `--tile-overlap` and the CNR gates all change crops per epoch silently.

**(a) The loss ranking replicates — and is about three times smaller than Experiment 2 reported.**

| loss | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU | Pearson | crops @ plateau | wall-clock |
|---|---|---|---|---|---|---| --- |---|
| `l1` | 0.7251 | 0.4585 | 0.4582 | 79.71% | 0.6549 | 0.8362 | 243,360 | 3.10 h |
| `l1grad_boundary` | **0.7308** | 0.4543 | **0.4633** | 79.80% | 0.6587 | 0.8396 | 243,360 | 3.52 h |
| `l1grad_boundary` + dice 0.3 | 0.7177 | **0.4682** | 0.4629 | **80.29%** | **0.6613** | **0.8411** | 243,360 | 3.48 h |

Mean IoU, detection rate, Pearson and AP@0.75 all improve monotonically `l1` → `l1gb` →
`+dice` — the same ordering Experiment 2 found, and four independent metrics agreeing on it is
not chance. But the **magnitude** is much smaller than the earlier "+0.015 mean IoU and +5 pts
AP@0.75" figure: it is **+0.006 mean IoU**, and the whole three-arm mAP spread is **1.1%**.
Experiment 2 measured its ordering in the data-starved Gen-2 regime, which inflated it.

**Practical read for nuclei: take `l1grad_boundary + dice` if you are choosing, but do not
expect it to matter.** Contrast [cell](labelfree-finetune-cell.md#what-we-measured-for-cell-final_loss_sweep),
where the identical recipe is worth **+61% mAP and 3.7× AP@0.75** — because cell's failure mode
*is* boundary placement (AP@0.75 0.049) while nuclei already starts at 0.459. The loss helps
where there is boundary error to fix.

**(b) Pretrained weights are worth far more than the loss — 3× mAP, and detection collapses
without them.** Identical architecture, patch, gate, holdout, loss and 270,400-crop budget;
only the initial weights differ (`--from-scratch True --init <ckpt>` keeps the architecture and
randomises the weights):

| init | AP@0.5 | AP@0.75 | mAP | **detected** | mean IoU | Pearson | best test loss | crops @ plateau | wall-clock |
|---|---|---|---|---|---|---|---| --- |---|
| fine-tuned from `epoch_590` | **0.7308** | **0.4543** | **0.4633** | **79.8%** | **0.6587** | 0.8396 | 0.33124 | 243,360 | 3.52 h |
| from scratch, same arch | 0.3999 | 0.0474 | 0.1534 | **48.0%** | 0.4556 | 0.7583 | 0.37432 | 237,952 | 3.20 h |

Pretraining is worth **3.0× mAP** and **9.6× AP@0.75**, and from-scratch finds **only 48% of
the nuclei** at all. This dwarfs every loss effect on this page by two orders of magnitude:
**the checkpoint is the single most important input to a label-free fine-tune.** If you are
weighing effort, get the right base checkpoint before you touch `--loss`.

Two details worth carrying:

*The failure modes differ by compartment.* From-scratch **cell** reached 94% of the fine-tuned
AP@0.5 while collapsing at AP@0.75 — it found cells and misplaced edges. From-scratch **nuclei**
fails at *detection* (48% vs 80%). The likely reason is budget: the nuclei arm saw 270k crops on
14 stacks against cell's 483k on 21. From-scratch is data-hungry, and nuclei's budget was 56% of
cell's. Treat both numbers as "the cost of skipping pretraining **at this budget**", not an
asymptote.

*Regression loss again fails to predict segmentation.* From-scratch is only **13% worse** on
held-out loss (0.374 vs 0.331) while being **3× worse** on mAP. See
[Regression loss does not predict segmentation quality](labelfree-finetune-cell.md#regression-loss-does-not-predict-segmentation-quality).

**(c) The CNR gate cost accuracy here.** One flag against an otherwise identical arm:

| `l1grad_boundary` | train stacks | AP@0.5 | AP@0.75 | mAP | mean IoU | Pearson | crops @ plateau | wall-clock |
|---|---|---|---|---|---|---| --- |---|
| `--cnr-gate` on (0.30) | 14 | **0.7308** | 0.4543 | 0.4633 | **0.6587** | 0.8396 | 243,360 | 3.52 h |
| `--cnr-gate False` | **15** | 0.7286 | **0.4879** | **0.4693** | 0.6578 | **0.8426** | 271,260 | 3.65 h |

Gate-off takes AP@0.75 by **+0.034 (+7.4%)**, mAP by +0.006 and Pearson by +0.003; gate-on wins
AP@0.5 and mean IoU by ~0.002, i.e. noise. This is the *cleaner* of the two gate tests — it is a
**one-volume** data difference (15 vs 14), where the cell equivalent confounds the gate with 1.9×
the data. The single stack the 0.30 threshold rejects (`3500008816_B2_3`, `good_z_fraction`
0.2802) was still worth training on.

The conclusion that generalises is not "attenuation is harmless" but **"discarding a whole
volume to remove its attenuated top is a bad trade"** — which is the argument for the per-tile
gate, not against gating. See [Two CNR gates](labelfree-finetune-cell.md#two-cnr-gates-whole-stack-and-per-tile).

<a id="the-per-tile-cnr-gate-is-neutral-for-nuclei-and-the-threshold-is-what-matters"></a>

## The per-tile CNR gate is neutral for nuclei — and the threshold is what matters

The same flag that gains **+15.9% AP@0.75** on cell is roughly a no-op for nuclei, and an
aggressive threshold is actively harmful:

| arm | retention | AP@0.5 | AP@0.75 | mAP | mean IoU | crops @ plateau | best/run | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `n_l1gb_nogate` (no gating) ⭐ | 100% | **0.7286** | **0.4879** | **0.4693** | 0.6578 | 271,260 | 90/100 | 3.65 h |
| `n_l1gb_tilegate_min2` | 92.4% | 0.7189 | 0.4752 | 0.4627 | **0.6600** | 270,720 | 96/100 | 3.25 h |
| `n_l1gb_tilegate` (`min 4`) | 52.2% | 0.6925 | 0.3434 | 0.4010 | 0.6119 | 44,184 | 28/48 | 1.01 h |
| `n_l1gb_tilegate_matched` (`min 4`, 191 ep) | 52.2% | 0.7217 | 0.4059 | 0.4310 | 0.6254 | 31,560 | 20/191 | 3.99 h |

**At `--tile-cnr-min 2` the comparison is clean and the gate is neutral.** It rejects only 193 of
2,543 measurable tiles, so crops-at-plateau land at **270,720 against the baseline's 271,260 — a
99.8% match** with no epoch forcing and no LR-schedule confound. The result: −0.0127 AP@0.75,
−0.0066 mAP, **+0.0022 mean IoU**. Neither a win nor a real loss.

**At `--tile-cnr-min 4` the loss is mostly starvation, not gating.** That threshold rejects 1,328
of 2,543 tiles (~52% retention) and the model plateaus at epoch 20–28 instead of 90. Going from
52% to 92% retention shrinks the AP@0.75 loss from **−0.1445 to −0.0127** — about one eleventh —
so ~90% of the apparent damage was the missing crops.

> ⚠️ **A matched TOTAL crop budget does not match crops AT PLATEAU.** The `_matched` arm was given
> 191 epochs (191 x 1,578 = 301,398 crops, a 99.999% match on the baseline's total) with early
> stopping off — and its best test loss landed at **epoch 20**, so it saw 31,560 crops at plateau,
> **11.6%** of the baseline and worse than the un-matched arm. A model with half the unique voxels
> saturates early no matter how many epochs you grant it, and raising `n_epochs` also stretches the
> cosine LR schedule, so that arm differs from its sibling in two variables rather than one (which
> is why it scored *higher* despite fewer crops: LR schedule, not budget). The way to match a
> budget is a threshold that barely reduces the data — not more epochs.

**The rule that transfers is retention, and then the compartment:**

| | retention at `min=2` | AP@0.75 |
| --- | --- | --- |
| **cell** | ~80% | **+15.9%** |
| **nuclei** | 92.4% | −2.6% (neutral) |

The same threshold yields different retention because the signals differ: nuclei are compact and
bright, so few crops lack a usable edge and there is little to gain by dropping them. Cell membrane
is thin and spread over a large surface with many genuinely edge-less crops, which is where the gate
pays. **Dry-run `--tile-cnr-min 0`** (report-only, writes `tile_cnr_gate.csv`) and read your own
retention before choosing — do not copy a threshold number across compartments or microscopes.

<a id="how-many-stacks-do-you-actually-need"></a>

## How many stacks do you actually need? The knee is ~16

> **Different dataset — do not compare these absolute numbers with the rest of this page.** This
> study ran on plate `3500008816` (2026-06-24, 379 single-scene wells, `..._Denoised_Crop` as the
> FL source) with its own 4-volume holdout, *not* on the `no_batch_norm` set every other experiment
> here uses. Rankings within the table are meaningful; the AP values are not comparable to
> [the 2026-08 sweep](#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time).

Eight arms, `N ∈ {4, 16, 64, 200}` training stacks x {fine-tune from `epoch_590`, from scratch},
`--loss l1`, one fixed holdout for all eight. **Crops were held constant, not epochs** — epochs
were set per arm (112 / 28 / 7 / 2) so every arm saw ~100k crops. Without that, "more stacks"
silently also means "more crops" and the result says nothing about diversity.

| leg | N | crops | AP@0.5 | AP@0.6 | AP@0.7 | AP@0.75 | AP@0.8 | mAP | det% | mean IoU | Pearson | SSIM | PSNR | MAE | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finetune | 4 | 116,480 | 0.4846 | 0.4195 | 0.3391 | 0.2593 | 0.1475 | 0.2830 | 60.5 | 0.5026 | 0.7052 | 0.6839 | 27.55 | 0.3094 | 1.42 h |
| finetune | 16 | 99,764 | **0.5369** | 0.4751 | 0.4094 | 0.3239 | 0.2060 | 0.3312 | 62.3 | 0.5259 | 0.7183 | 0.6857 | 27.76 | 0.3079 | 1.06 h |
| finetune | 64 | 103,782 | 0.5097 | 0.4771 | 0.4052 | 0.3318 | 0.2173 | 0.3300 | 62.0 | 0.5322 | 0.7177 | 0.6745 | **27.94** | 0.2952 | 1.08 h |
| finetune | 200 | 88,342 | 0.5314 | **0.4892** | **0.4161** | **0.3437** | **0.2174** | **0.3390** | **62.7** | **0.5329** | **0.7238** | **0.6872** | 27.93 | **0.2926** | 1.05 h |
| scratch | 4 | 116,480 | 0.1337 | 0.0757 | 0.0187 | 0.0073 | 0.0014 | 0.0430 | 21.4 | 0.2484 | 0.5134 | 0.6279 | 25.90 | 0.3785 | 1.42 h |
| scratch | 16 | 99,764 | 0.0970 | 0.0382 | 0.0155 | 0.0045 | 0.0000 | 0.0278 | 16.1 | 0.2260 | 0.4971 | 0.6290 | 25.71 | 0.3809 | 1.06 h |
| scratch | 64 | 103,782 | 0.2137 | 0.1196 | 0.0256 | 0.0086 | 0.0000 | 0.0674 | 32.5 | 0.3112 | 0.5720 | 0.6218 | 26.48 | 0.3558 | 1.09 h |
| scratch | 200 | 88,342 | **0.2362** | **0.1416** | **0.0511** | **0.0140** | 0.0061 | **0.0826** | **34.2** | **0.3200** | **0.5815** | **0.6418** | 26.48 | **0.3469** | 1.05 h |

![AP@0.75 against training-stack count on a log axis; fine-tuning rises steeply from 0.259 at N=4 to 0.324 at N=16 then flattens to 0.344 at N=200, while the scratch leg stays near zero throughout](assets/labelfree-sweep-2026-08/stack-count-curve.png)

> ⚠️ **These absolute values are holdout aggregates too.** That study's four volumes are better
> balanced than the loss sweep's (largest is 42% of objects, not 64%) but still span **R@0.75 0.31
> to 0.71** between the easiest and hardest. Because every point shares one pinned holdout, the
> **shape of the curve and the location of the knee are unaffected** — but read the absolute AP as
> "on this specimen mix", not as the model's accuracy on representative material.

**16 stacks buys 94% of what 200 buys.** AP@0.75 runs 0.2593 → 0.3239 → 0.3318 → 0.3437: a
**+0.0646 jump from 4 to 16**, then +0.0078 and +0.0119 for the next two 4x increases. As a slope
per decade of `N` that is 0.107, then 0.013, then 0.024 — an eightfold collapse after 16. Mean IoU
saturates harder still (0.5259 → 0.5329 across 16 → 200) and Pearson is flat.

**Stacks are not substitutable by crops.** The N=200 arm saw the **fewest** crops of any arm
(88,342 vs N=4's 116,480, 24% fewer) and still won every metric; N=4 saw the most and lost every
metric. Diversity, not budget, produced that gap.

**Do not read the 16 → 200 residual as a real trend.** It is inside this holdout's noise: AP@0.5 is
non-monotonic (N=16's 0.5369 beats N=64's 0.5097), SSIM likewise, and AP@0.8 is flat 64 → 200,
while the total 16 → 200 AP@0.75 gain is only +0.0198. Four holdout volumes cannot separate slow
log-linear growth from a plateau plus noise. Every arm is also **undertrained** at ~100k crops
(Experiment 3's arms plateaued near 271k), and an undertrained model cannot fully exploit extra
diversity — so the converged curve may well keep climbing past 200.

**From scratch is not rescued by more stacks.** It does improve with `N` — AP@0.75 doubles 4 → 200,
mAP 0.043 → 0.083, detection 21% → 34% — and the pretraining advantage narrows from 36x to 25x. But
it starts near zero and 200 stacks does not close it. Note the scratch leg here kept the
**fine-tuning LR** (2e-4 peak, 4% warmup); a proper from-scratch schedule was not tested, so treat
these as a lower bound. The bottleneck is compute, not stacks.

### What to acquire

- **~16–20 positions is the floor; 32–64 is comfortable.** Past 64 you pay 4x the acquisition for
  ~3%. Pair it with the crop budget below — ~16–32 positions trained to **~600k crops** is the
  combination both studies point at.
- **Always fine-tune.** At any budget resembling this, pretraining is worth 25–70x in AP@0.75.
- **Prefer more positions over longer imaging of fewer** — diversity beat budget at every point.

⚠️ All 379 scenes are **one plate, one day**, so this measures well-to-well diversity only. Treat
~16 as a *lower bound* for cross-plate or cross-day work, where the biological and instrument
variation is larger.

### The crop axis: the knee is ~600k crops

The stack study froze crops to isolate `N`, so it says nothing about crop scaling — and the loss
sweep cannot settle it either. The tempting comparison, `n_l1gb_tilegate` (44,184 crops @ plateau,
AP@0.75 0.3434) against `n_l1gb_nogate` (271,260, 0.4879), **confounds crops with unique voxels**:
the tile-gated arm also retained only 52% of tiles, so its deficit is part budget and part data.

So the axis was measured directly: **one N=64 arm trained to ~1.0M crops, snapshotted every ~103k
and scored at each point**. Retention, stack count, holdout and every flag are identical across the
whole curve, so the only variable is budget.

![Average precision against crops seen at fixed N=64. AP@0.5, AP@0.75 and mAP all rise steeply to about 600k crops and then flatten, with a dashed line marking the knee](assets/labelfree-sweep-2026-08/crop-budget-curve.png)

| crops | AP@0.5 | AP@0.75 | mAP | det% | mean IoU | Pearson | cum. wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 103,040 | 0.5162 | 0.2972 | 0.3124 | 61.4 | 0.5128 | 0.7028 | 1.0 h |
| 206,080 | 0.5401 | 0.3125 | 0.3340 | 62.0 | 0.5243 | 0.7063 | 2.1 h |
| 309,120 | 0.5417 | 0.3254 | 0.3426 | 63.6 | 0.5345 | 0.7217 | 3.1 h |
| 412,160 | 0.5572 | 0.3619 | 0.3581 | 62.9 | 0.5378 | 0.7262 | 4.1 h |
| 515,200 | 0.5548 | 0.3530 | 0.3545 | 64.0 | 0.5410 | 0.7321 | 5.2 h |
| **618,240** | 0.5780 | **0.3734** | 0.3735 | 64.5 | 0.5459 | 0.7343 | 6.2 h |
| 721,280 | **0.5783** | 0.3612 | **0.3768** | 64.5 | 0.5489 | 0.7345 | 7.3 h |
| 824,320 | 0.5603 | 0.3563 | 0.3653 | **64.7** | **0.5521** | 0.7384 | 8.3 h |
| 927,360 | 0.5653 | 0.3644 | 0.3677 | 64.5 | 0.5500 | 0.7348 | 9.3 h |
| 1,008,168 *(final, annealed)* | 0.5750 | 0.3593 | 0.3670 | 63.8 | 0.5412 | **0.7384** | 10.1 h |

The rows are snapshots of one run (`total_runtime_s` 36,524 s = 10.1 h), so `cum. wall-clock` is
that figure scaled by crops seen — an estimate, since the report records only the run's total.

> ⚠️ **These absolute values are holdout aggregates too.** That study's four volumes are better
> balanced than the loss sweep's (largest is 42% of objects, not 64%) but still span **R@0.75 0.31
> to 0.71** between the easiest and hardest. Because every point shares one pinned holdout, the
> **shape of the curve and the location of the knee are unaffected** — but read the absolute AP as
> "on this specimen mix", not as the model's accuracy on representative material.

**Everything gains steeply to ~600k, then stops.** AP@0.75 runs 0.2972 → 0.3734 (**+26%**) over the
first 6x, mAP +20%, mean IoU +6.4%. After 618k the last five points scatter 0.3563–0.3734 on
AP@0.75 with no trend, and AP@0.5 wanders 0.5603–0.5783 — noise around a plateau, on the same
±0.01–0.03 holdout noise the stack study showed.

**The trainer agrees, by a criterion that never looks at AP.** Best held-out loss landed at **epoch
38 of 68 = 563,388 crops**, and the run spent another 445k crops without improving it. A
metric-based knee and a loss-based knee in the same place is about as much confirmation as a
single run can give.

**Reading the curve.** Only the final point completed its cosine schedule; the snapshots sit
mid-anneal and read low by a measurable amount — the epoch-7 snapshot scores **0.2972** at 103,040
crops where the dedicated 7-epoch arm (`n_N64_finetune`, fully annealed at 103,782) scores
**0.3318**. So subtract roughly **0.035 AP@0.75** when comparing a snapshot against a completed
run. The plateau location is unaffected.

### Crops or stacks? Both, to their own knee

| axis | scaling | AP@0.75 | costs |
| --- | --- | --- | --- |
| crops, `N=64` fixed | 103k → 618k (**6x**) | 0.2972 → 0.3734 (+26%) | GPU hours |
| stacks, ~100k crops fixed | 4 → 200 (**50x**) | 0.2593 → 0.3437 (+33%) | microscope time |

Similar totals, but crops reach theirs with **6x** scaling where stacks needed **50x** — and crops
cost only compute. That makes the recipe concrete: **acquire ~16–32 positions and train to ~600k
crops.** Past either knee you are paying for nothing.

> ⚠️ The two axes were measured on different datasets (both on plate 3500008816 for the stack and
> crop studies, versus `no_batch_norm` for the loss sweep), so read the cross-axis comparison as
> indicative rather than exact. Both knees are single-run, single-holdout results.

### Report macro, not micro — object-pooling lets one specimen set the number

Every metric on this page is **micro-averaged**: objects from all four holdout volumes are pooled,
so a 657-object specimen counts 8x a 85-object one. Averaging **per stack** instead — each volume
counting once — is the standard fix, needs no retraining, and is recomputable from the saved
`volumetric_object_eval.csv` because it carries the `volume` column.

| arm | micro R@0.75 *(as published)* | macro R@0.75 | per-stack SD |
| --- | --- | --- | --- |
| `g_grad30` | 0.520 | **0.662** | 0.165 |
| `g_grad15` | 0.508 | 0.656 | 0.171 |
| `n_l1gb_nogate` | 0.499 | 0.652 | 0.174 |

**The shift is +0.1424 on average across 32 arms** — near-uniform, so every ranking and A/B
conclusion survives, but the absolute level was understated by ~28% relative.

**The per-stack standard deviation of 0.17 is the more important number.** It says the four
volumes are so heterogeneous that no single pooled figure describes the model: the same checkpoint
scores 0.38 on the multi-layered lumenoid and 0.82 on the shallowest spheroid (objects to ~70 µm). Quote macro with its
spread, or quote per-stack — a lone micro number is the one form that misleads.

Neither average is "correct" in the abstract: micro answers *what fraction of all objects in this
population are well segmented*, macro answers *how well does this model do on a typical stack*.
For a capability claim, macro is the defensible one, because micro can be moved by the specimen
mix alone. Full numbers for every arm: `BALANCED_RESULTS.csv`.

### Per-phenotype recall — the model is an interphase model

Class-blind AP hides which cells the model actually gets. On the best arm (`n_l1gb_nogate`), split
by the phenotype classifier:

| class | n | recall @ IoU 0.5 | recall @ IoU 0.75 |
| --- | --- | --- | --- |
| interphase | 821 | **0.924** | **0.619** |
| mitotic *(all phases)* | 57 | 0.351 | 0.070 |
| telophase | 32 | 0.312 | 0.062 |
| apoptotic | 147 | 0.252 | **0.000** |

**Interphase is excellent and everything else is poor.** Mitotic nuclei are found less than half as
often as interphase and essentially never delineated well (R@0.75 0.070); apoptotic nuclei reach
IoU 0.75 **zero** times out of 147. If your assay depends on mitotic morphology or apoptotic
counts, these are the numbers that matter, not the 0.7286 AP@0.5.

**Why: the predicted image, not the mask.** For a mitotic cell the label-free prediction renders
condensed chromatin as a smooth, interphase-shaped blob — median predicted/gold volume **1.75**,
worst case 32x. L1 optimises toward the conditional median, and at a mitotic cell (~6% of objects)
that median *is* an interphase nucleus. Cellpose then faithfully segments the blob it was handed.

**A Tversky sweep does not fix it.** `--dice-weight 0.3` with alpha/beta at 0.3/0.7, 0.5/0.5 and
0.7/0.3, plus explicit `--class-fraction-rules` for every mitotic phase, moved mitotic R@0.75 to
0.070 / 0.053 / 0.053 and the volume ratio to 1.56 / 1.86 / 1.50 — no direction, all inside the
noise. Raising alpha to penalise false positives did **not** tighten the footprint. That is the
expected result once you look at the crops: a mask-space loss cannot add structure the regression
never drew. The lever has to act on the predicted image.

> ⚠️ **Re-derive per-class numbers before trusting any that predate 2.31.x.** The phenotype join
> keyed on the scene NUMBER, which collapses when every scene is named `S0` (one scene per file).
> Re-deriving these tables from the saved `volumetric_object_eval.csv` agreed with the stored
> labels only **40.6%** of the time on the affected arms, and the stored version claimed apoptotic
> was 53% of the holdout — against 14% once fixed, with interphase rising 38% → 80%. The old labels
> flattered exactly the rare classes: they reported mitotic R@0.75 **0.363** where the truth is
> **0.070**, and apoptotic **0.512** against **0.000**. Class-blind AP/IoU/Pearson are unaffected.
> The fix needs no retraining — it is a pure offline join on `(scene_id, object_id)`.
>
> Not every arm is affected; agreement is per-run (100% on some, 40.6% on others) depending on
> which build scored it, so check rather than assume.

<a id="mitotic-sweep-2026-09"></a>

<a id="making-the-mitotic-cell-visible-the-2026-09-sweep"></a>

## Making the mitotic cell visible — the 2026-09 sweep

The section above ends on the finding that no mask-space term can fix mitotic rendering, because
the lever has to act on the *predicted image*. This section is the sweep that followed: 30-odd
arms across two datasets, testing every lever that does act on the image. The short version:
**changing what a gradient step *sees* (crops centred on mitotic objects) moved mitotic shape;
changing what the loss *rewards* (voxel weights, high-pass, perceptual, adversarial) did not; and
the ceiling is the number of condensed-chromatin examples in the training set, not the loss.**

### Measure shape, not IoU — the metrics this sweep ranks on

IoU is size-biased (interphase R@0.75 doubles from the smallest size quintile to the largest), and
mitotic nuclei are about half interphase volume, so ~95% of the apparent "mitotic problem" in a
recall table is object size. These four numbers are what the sweep actually ranks on; every
seg-eval now writes the first two automatically.

| metric | file | what it answers |
| --- | --- | --- |
| **elongation recovery** | `shape_metrics.csv` (`elongation_recovery_pct`; `shape_metrics_fast.csv` when rescored on the recipe-matched masks) | Where the *predicted* mitotic elongation sits between gold-interphase (0%) and gold-mitotic (100%). A model drawing an interphase blob in a mitotic cell's place scores ≤0%. Elongation is `sqrt(largest/smallest inertia eigenvalue)` in micrometres, so anisotropic voxels cannot fake it. |
| **MSD** (mean symmetric surface distance, µm) | `shape_metrics.csv` (`surface_distance_um`), per population | Boundary error that does not punish a small object for the same absolute miss. Interphase MSD is the **regression guard**: an arm that drifts >10% above the baseline (0.386 µm on the Nikon set) is disqualified whatever it does for mitosis. |
| per-class recall | `recall_vs_iou_by_class.csv` (`_fast` variant on the recipe-matched masks) | Which phenotypes are found at all (see the table above). Read `n_objects` before the recall — the metaphase column is 7–13 objects. |
| RF transfer AUC | `TEXTURE_RESULTS.csv` (sweep-side `caax_texture_score.py`) | The deployment question: a random forest fitted on **real** fluorescence features (mean, CV, p90/p50, p95/median peak, high-pass std, bright fraction; leave-one-scene-out) applied unchanged to the *synthetic* channel. 0.5 = the synthetic channel carries none of the classifier's signal. |

`shape_per_object.csv` has every object; `shape_by_class.png` is the summary plot.

The in-training seg-eval segments with the training-time Cellpose settings; a deployed run uses the
project recipe (2× downsample, `cellprob_threshold -3`, `flow_threshold 0`). Sweep-side
`rescore_fast.py --reuse-masks` re-derives every per-object number from the recipe-matched masks
(`*_pred_nuclei_masks_fast.tif`) and writes them next to the originals as `accuracy_vs_iou_fast.csv`,
`recall_vs_iou_by_class_fast.csv`, `shape_metrics_fast.csv`, `shape_per_object_fast.csv` and
`volumetric_object_eval_fast.csv`. **Every AP, recall and shape number in the CAAX tables below is
from the `_fast` files**, so the arms are comparable to each other and to the deployment table.

### Lever 1 — centre the crop on the mitotic object (`--mitotic-centered-fraction`)

Oversampling reorders tiles but cannot change what is inside one: a mitotic nucleus is ~1.9% of a
64×160×160 tile either way, so every gradient step stays interphase-dominated. Centring a fraction
of each epoch's crops on a mitotic object (±`--mitotic-center-jitter` voxels so repeat visits
differ) changes the *composition* of the step. On the Nikon set (`no_batch_norm_trainingset`,
pinned 4-stack holdout, 100 epochs, `l1grad_boundary` grad 1.5, cosine 2e-4, no early stop):

| arm | change vs baseline | AP@0.5 | AP@0.75 | elongation recovery | mitotic MSD | interphase MSD | crops @ plateau | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `g_grad15` (baseline) | — | 0.7507 | 0.4969 | −62.7% | 0.832 | 0.386 | 266,552 | 3.68 h |
| **`mc_c50`** | centred 0.5 | 0.7578 | 0.4966 | **−26.6%** | 0.769 | 0.393 | 296,842 | 3.89 h |
| `mc_seed1` | centred 0.5, seed 1 | 0.7430 | 0.4761 | −29.9% | 0.709 | 0.386 | 266,552 | 5.48 h |
| `mc_c75` | centred 0.75 | 0.7442 | 0.4799 | −43.5% | 0.708 | 0.394 | 260,494 | 5.13 h |
| `mc_combo` | centred 0.5 + perceptual 0.3 | 0.7520 | 0.4929 | −41.6% | 0.673 | 0.392 | 296,842 | 4.93 h |
| `mc_warm` | centred 0.5, warm-started | 0.7426 | 0.4607 | −58.1% | 0.782 | 0.397 | 213,240 | 3.39 h |

Centring at 0.5 moved recovery **−62.7% → −26.6%**, the seed replicate lands at −29.9%, and
interphase MSD is untouched (0.386 → 0.393). Class-blind AP does not move at all — which is the
point of ranking on shape. 0.75 is *worse* than 0.5 (the step becomes mitotic-dominated and the
interphase majority under-trains), and adding the ungated perceptual term on top of centring gave
back half the gain. Per-class recall tells the same story at lower resolution: mitotic R@0.5
0.386 → 0.421 (seed 1: 0.509), on n=57.

**Verdict:** `--mitotic-centered-fraction 0.5 --mitotic-center-jitter 8` is the one lever in this
sweep that changed mitotic rendering, and it is free — same data, same loss, same wall-clock.

<a id="lever-1b-padding-and-shallow-centring-the-caax-plate"></a>

### Lever 1b — padding and shallow centring (the CAAX plate)

`mc_c50` does not transfer to a different plate: zero-shot on the CAAX H2B plate
(`3500008161_20251118_Nikon1`, same microscope) it scores AP@0.5 **0.03** and RF AUC **0.48** —
chance. The CAAX arms therefore fine-tune from the `mc_c50` checkpoint on 18 CAAX stacks with a
pinned 7-scene holdout (S2, S3, S5, S10, S11, S14, S23), same recipe otherwise.

Two centring refinements were tested there. `--mitotic-center-pad True` (now the default) lets a
centred crop overhang the volume with replicated edges, so a mitotic cell near the coverslip is
not silently pushed off-centre; `--shallow-centered-fraction 0.25` additionally centres a quarter
of crops on *any* object within half an ROI of the coverslip, where the gold masks are best.

| arm (100 epochs) | AP@0.5 | AP@0.75 | mitotic R@0.5 (n=142) | metaphase R@0.5 (n=13) | elongation recovery | mit / int MSD | RF AUC 0–30 µm / <80 µm | crops @ plateau | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`pad_mit50`** | **0.608** | 0.222 | 0.331 | 0.08 | **−27.7%** | 0.758 / 0.410 | **0.853** / 0.687 | 334,880 | 5.83 h |
| `pad_mit50_sh25` | 0.603 | **0.230** | 0.331 | 0.08 | −53.5% | 0.770 / 0.398 | 0.826 / 0.711 | 320,320 | 5.87 h |

Padding holds the Nikon gain on a new plate (−27.7%); shallow centring does not help shape and is
not recommended. Interphase R@0.5 is 0.86 on this plate against 0.94 on the Nikon set — CAAX is the
harder holdout throughout, and its numbers are not comparable to the tables above.

### Lever 2 — make the loss reward texture (`--hf-weight`, `--mitotic-weight`, `--adv-weight`, `--perceptual-weight`)

Four terms that act on the image rather than the mask, each default-off and byte-identical to the
base recipe when unset:

| flag | term | why it might work |
| --- | --- | --- |
| `--mitotic-weight W` | per-**voxel** multiplier on the boundary losses inside mitotic objects | Tile oversampling cannot reach this: mitotic nuclei are ~4% of objects but ~2.4% of foreground voxels. |
| `--hf-weight W --hf-sigma S` | L1 on the high-pass residual (σ lateral, σ/2 axial) | Nearly all of a nucleus's L1 mass sits below the cutoff, so the base loss cannot see chromosome-scale detail. |
| `--adv-weight W --adv-gate mitotic --adv-lr LR` | conditional 3D PatchGAN hinge critic | The only term that can *escape* the conditional-median blur: a smooth blob is separable from any real condensed nucleus, so the average stops being the cheapest answer. `mitotic` gates the game to tiles containing mitotic voxels. |
| `--perceptual-weight W --perceptual-gate mitotic` | L1 between frozen-encoder features of prediction and target (the `--init` checkpoint's own DynUNet encoder, no new deps) | Gradient loss is the first-order case of this. Ungated it was diluted by the interphase tiles exactly as voxel weighting was (`mc_combo` above); the gate removes the cross-tile share. |

All texture arms are 30-epoch fine-tunes on the CAAX plate from the same `mc_c50` init and the
`pad_mit50` recipe, with `--seg-eval-save-float32 True` so the texture score can be taken on the
unclipped output. `tex_ctrl` is the 30-epoch control; compare the texture arms to it, not to the
100-epoch `pad_mit50`.

| arm (30 epochs) | flags | AP@0.5 | AP@0.75 | mitotic R@0.5 | metaphase R@0.5 | elongation recovery | mit hf ratio 0–30 µm | mit hf_corr | RF AUC 0–30 / <80 µm | crops @ plateau | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tex_ctrl` | — | 0.586 | 0.213 | 0.317 | 0.00 | −41.1% | 0.30 | 0.06 | 0.849 / 0.679 | 87,360 | 2.13 h |
| `tex_hf1` | `--hf-weight 1.0 --hf-sigma 2.0` | 0.587 | 0.212 | 0.296 | 0.08 | −57.7% | 0.30 | 0.07 | 0.832 / 0.700 | 87,360 | 1.83 h |
| `tex_mw3` | `--mitotic-weight 3.0` | 0.582 | 0.201 | 0.310 | 0.00 | −67.6% | 0.28 | 0.06 | 0.769 / 0.671 | 87,360 | 2.01 h |
| `tex_adv` | `--adv-weight 0.2 --adv-gate mitotic` | 0.559 | 0.201 | 0.275 | 0.08 | −31.8% | 0.77 | 0.04 | 0.742 / 0.671 | 87,360 | 3.14 h |
| `tex_adv_hf` † | adv + hf | 0.529 | 0.137 | 0.197 | 0.08 | −30.1% | 0.50 | 0.03 | 0.836 / 0.642 | 10,920 | 2.57 h |
| `tex_adv_hf_ep30` | adv + hf, epoch-30 snapshot | 0.575 | 0.192 | 0.254 | 0.00 | −52.5% | 0.72 | 0.02 | 0.791 / 0.646 | 87,360 (ep30) | (same run) |
| `tex_mw3_hf1` | `--mitotic-weight 3.0 --hf-weight 1.0 --hf-sigma 2.0` | 0.578 | 0.203 | 0.331 | 0.08 | −55.4% | 0.29 | 0.06 | 0.783 / 0.685 | 87,360 | 3.03 h |
| `tex_pcgate` | `--perceptual-weight 0.3 --perceptual-gate mitotic` | 0.584 | 0.216 | 0.296 | 0.00 | −69.9% | 0.29 | 0.06 | 0.843 / 0.677 | 87,360 | 2.75 h |

† The trainer restores the best-test-loss weights as the final model, and for `tex_adv_hf` that was
**epoch 3** (test loss 0.5815 vs 0.5841 at epoch 24) — so this row scores a model that had barely
left `mc_c50`, not 30 epochs of adv + hf. `tex_adv_hf_ep30` is the epoch-30 snapshot of the same
run, scored through the identical chain, and it tells the same story as `tex_adv`: the discriminator
draws 0.72 of the real high-pass energy at mitotic sites, `hf_corr` falls to 0.02, and the RF AUC
(0.791) and shape (−52.5%) are both worse than the control. Adding the high-pass term to the
adversarial arm does not turn its texture into the right texture.

The 30-epoch control lands exactly where the texture arms do: `tex_ctrl` ties `tex_hf1` on AP
(0.586 vs 0.587), matches `pad_mit50` on classifier transfer (0.849 vs 0.853) and has the best
shape of the three (−41.1% vs −57.7% and −67.6%). Neither the high-pass term nor voxel weighting
improved shape, recall or the classifier's transfer, and `mit hf ratio` (predicted / real high-pass texture at mitotic sites)
sits at ~0.3 for every L1-family arm — the model reproduces about a third of the real chromatin
texture, and `hf_corr` ≈ 0.06 says that what it does draw is not the *right* texture (interphase
hf_corr is 0.25). The adversarial arm is the exception that proves it: `tex_adv` draws 0.77 of the
real high-pass energy at mitotic sites — the discriminator does force texture onto the output — but
`hf_corr` *falls* to 0.04, the RF AUC drops to 0.742, mitotic recall to 0.275 and AP to 0.559. The
texture it adds is hallucinated, and it costs segmentation. The **AP@0.9 column is ≈0 for every
arm** on this plate; do not read it.

**The sweep is a negative result.** Seven loss variants, and the mitotic high-pass ratio is 0.28–0.30
for every one that is not adversarial — the mitotic-gated perceptual term (`tex_pcgate`, the best
test loss of the family at 0.533) lands at 0.29 with the control's RF AUC (0.843 vs 0.849) and the
worst shape of the L1 arms. `tex_mw3_hf1` buys the best mitotic recall of the 30-epoch arms (0.331,
tying the 100-epoch `pad_mit50`) at the cost of shape and shallow-band transfer. Nothing here beats `pad_mit50`, and no loss term
changes *what* the model draws at a condensed nucleus. The deployment table below says where the
mitotic recall actually goes: segmentation, then the forest's operating point — not the rendering.

### Deployment — the fluorescence forest on the rescored masks

The RF AUC in the two tables above is measured inside the **gold** masks, on purpose: it asks whether
the synthetic channel carries the classifier's signal, independent of whether Cellpose found the
object. A user gets neither number in isolation — they get the forest run on features extracted
inside the *predicted* masks. `caax_deploy_score.py` (sweep-side) measures that chain on the
recipe-matched masks (`*_pred_nuclei_masks_fast.tif`, 2× downsample + the project's Cellpose
thresholds): each predicted object is labelled by the gold object it overlaps at IoU ≥ 0.5, and the
forest — fitted on real H2B features inside gold masks, leave-one-scene-out, same six features — is
applied unchanged to the synthetic features of those predicted objects.

| column | definition |
| --- | --- |
| **det R** | detection recall: fraction of gold *mitotic* objects with a predicted object at IoU ≥ 0.5. Segmentation only — the forest is not involved. |
| **AUC (matched)** | ROC AUC of the forest's mitotic probability over the *matched* predicted objects (gold-labelled mitotic vs interphase). Rendering quality *given* detection: does the synthetic channel rank a found mitotic cell above a found interphase cell? Ranking only — it does not depend on the threshold. |
| **e2e recall** | end-to-end: fraction of gold mitotic objects that were detected **and** scored above the forest's operating point. This is the number a user sees. It is ≤ det R by construction. |
| **int FPR** | fraction of matched gold-*interphase* predicted objects the forest calls mitotic at that operating point — the false-positive rate of the deployed chain. |
| **real FPR** | the same forest and threshold applied to the **real** fluorescence of the held-out scene. This is the control for the operating point: it must sit near the 0.10 designed in, or the table is measuring the threshold rather than the synthetic channel. |

The operating point is the threshold giving 90% specificity on the forest's *own* training scenes,
taken from **out-of-bag** probabilities. That detail matters: a 500-tree forest is near-perfect on its
training rows, so an in-sample quantile sits about half as high (0.09 vs 0.16) and inflated every
FPR in the first pass of this table — the real held-out FPR came back 0.16–0.28 instead of 0.10,
which is what flagged it. The `real FPR` column exists so that cannot happen silently again.

| arm | band | gold mit | det R | AUC (matched) | e2e recall | int FPR | real FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`pad_mit50`** | 0–30 µm | 43 | **0.465** | **0.764** | **0.372** | 0.707 | 0.126 |
| | <80 µm | 122 | 0.311 | **0.860** | **0.180** | 0.058 | 0.131 |
| `pad_mit50_sh25` | 0–30 µm | 43 | 0.442 | 0.735 | 0.326 | 0.724 | 0.126 |
| | <80 µm | 122 | 0.328 | 0.747 | 0.139 | 0.048 | 0.131 |
| `tex_ctrl` | 0–30 µm | 43 | 0.395 | 0.666 | 0.279 | 0.698 | 0.126 |
| | <80 µm | 122 | 0.303 | 0.848 | 0.156 | 0.056 | 0.131 |
| `tex_hf1` | 0–30 µm | 43 | 0.372 | 0.666 | 0.256 | 0.709 | 0.126 |
| | <80 µm | 122 | 0.279 | 0.821 | 0.131 | 0.060 | 0.131 |
| `tex_mw3` | 0–30 µm | 43 | 0.465 | 0.692 | 0.349 | 0.681 | 0.126 |
| | <80 µm | 122 | 0.295 | 0.840 | 0.139 | 0.067 | 0.131 |
| `tex_adv` | 0–30 µm | 43 | 0.395 | 0.667 | 0.256 | 0.617 | 0.126 |
| | <80 µm | 122 | 0.271 | 0.776 | 0.107 | 0.092 | 0.131 |
| `tex_adv_hf` † | 0–30 µm | 43 | 0.279 | 0.543 | 0.163 | 0.630 | 0.126 |
| | <80 µm | 122 | 0.205 | 0.600 | 0.057 | 0.067 | 0.131 |
| `tex_adv_hf_ep30` | 0–30 µm | 43 | 0.395 | 0.710 | 0.233 | 0.531 | 0.126 |
| | <80 µm | 122 | 0.254 | 0.769 | 0.131 | 0.116 | 0.131 |
| `tex_mw3_hf1` | 0–30 µm | 43 | 0.442 | 0.665 | 0.326 | 0.692 | 0.126 |
| | <80 µm | 122 | 0.311 | 0.784 | 0.123 | 0.070 | 0.131 |
| `tex_pcgate` | 0–30 µm | 43 | 0.395 | 0.569 | 0.233 | 0.713 | 0.126 |
| | <80 µm | 122 | 0.287 | 0.864 | 0.164 | 0.061 | 0.131 |

Three things to take from it:

- **End-to-end, the deployed chain finds ~18% of mitotic cells** (`pad_mit50`, <80 µm), and the
  loss is almost all segmentation: det R 0.31 → e2e 0.18. The forest ranks what *is* found well
  (AUC 0.86), so the rendering is not where the recall goes.
- **The forest's absolute thresholds do not transfer — in either direction.** In the shallow band
  the synthetic channel calls ~70% of interphase cells mitotic (real FPR 0.13); pooled to 80 µm it
  calls ~6%, *under* the 10% designed in. The cause is intensity calibration, not texture: shallow
  synthetic interphase nuclei have a median normalised intensity of 0.73 against 0.60 for real
  interphase and 0.87 for real mitotic, so a forest split learned on real fluorescence lands
  most shallow synthetic interphase cells on the mitotic side; deeper the synthetic and real means
  agree (0.44 vs 0.39) and the split is conservative instead. A forest splits on absolute values,
  so this is invisible to AUC and to any scaled model. **The FL-trained classifier cannot be
  deployed unchanged on the synthetic channel**: it needs re-thresholding or refitting on synthetic
  features, and that holds for every arm here.
- `real FPR` reads 0.13, not 0.10, because scene S11 is broken on *real* fluorescence too (FPR 0.86
  on n=22) — the same scene every arm over-splits. Treat S11 as a ground-truth problem.

### The seg-eval must segment the way the segment stage does — or the AP is not the AP

Every number in the two CAAX tables comes from the *recipe-matched* seg-eval that this sweep added:
`SegEvalConfig` now reads the project CSV's `seg_downsample`, `seg_use_bfloat16`, `seg_use_tensorrt`
and the per-compartment Cellpose kwargs (`cellprob_threshold`, `flow_threshold`, `flow3d_smooth`,
`niter`, `min_size`, `batch_size`, …), and the log states what it used:

```text
Seg-eval Cellpose recipe (from /mnt/f/CAAX_FineTuning): downsample=2x bf16=False tensorrt=False {'cellprob_threshold': -3.0, 'flow_threshold': 0.0, 'niter': 1000, ...}
```

Before this, seg-eval segmented at full resolution with Cellpose defaults regardless of what the
project was configured to do. Rescoring the four finished CAAX arms with the project recipe lifted
**every** arm by ~+0.03 AP@0.5 / +0.04 AP@0.75 and left the ranking unchanged — so an
`accuracy_vs_iou.csv` written by an older build is *internally* consistent but **not comparable**
to one written now. Check the log line before comparing across builds. Object counts now track
gold (S11 still over-splits: 74–80 predicted vs 58 gold in every arm).

Segmenting the 7 CAAX holdout crops takes ~4 min per arm on one RTX PRO 5000 at `seg_downsample=2`;
these crops (305×791×826) get no ROI benefit, so the 30–60 s figures in
[`performance-benchmark`](../../performance-benchmark.md) (ROI + 2× + TensorRT on 99-plane
volumes) do not apply here.

### Where the ceiling is: ~50 condensed-chromatin examples

Every loss-side lever failed for the same reason, and it is worth stating plainly because it
decides what to do next. L1 (and every variant of it) optimises toward the per-voxel *conditional
median* of P(FL | BF); an adversarial or feature-space term can only escape that median where the
brightfield actually carries the information. Whether it does cannot be learned from this many
examples:

| class | CAAX train (18 stacks) | CAAX holdout (7 stacks) | best R@0.5 (any arm) |
| --- | --- | --- | --- |
| interphase | 4592 | 1522 | 0.85 |
| apoptotic | 863 | 282 | 0.21 |
| telophase | 247 | 111 | 0.39 |
| anaphase | 97 | 24 | 0.18 |
| **metaphase** | **28** | 13 | **0.08** (1 of 13) |
| **prometaphase** | **17** | 4 | 0.25 (1 of 4) |
| prophase | 4 | 5 | 1.00 (round; looks interphase) |

Telophase, the one mitotic phase with hundreds of training examples, is also the one the model
finds a third of the time. Metaphase and prometaphase — the condensed, plate-shaped chromatin the
classifier needs — have **45 training objects between them**, and the model finds 2 of 17 at
IoU 0.5. No reweighting of 45 examples teaches a texture; centring raises their share of the
gradient and that is exactly the lever that moved.

**What to do next, in order:**

1. **Get condensed-chromatin examples, not more stacks.** Pool the mitotic-rich stacks and
   timelapse frames from every plate on this microscope; a target of several hundred
   metaphase + prometaphase objects is the first thing that changes the problem. The phenotype CSV
   (`classification/predictions.csv`) already identifies them.
2. Re-run the **`pad_mit50` recipe** on that pool — centring is what makes those examples count.
3. Only then revisit the adversarial term (`--adv-weight 0.2 --adv-gate mitotic`), which needs
   the information to be present before it can reward it.

<a id="mitotic-sweep-exact-recipes"></a>

### The exact recipes

The one that moved (Nikon set, `mc_c50`). `--holdout-stems` pins the 4-stack test set;
`--cnr-gate False --early-stop-patience 0` are **required** — both default on, and the trainer's
own `recipe.md` omitted them (and every mitotic flag) until this sweep, so a `recipe.md` written by
an older build replays a *different* run. `--mitotic-center-pad False` is required for the same
reason: `mc_c50` was trained on 2026-08-31, the day before padded centred crops existed, when a
centred crop that would overhang the volume was clamped back inside it. Padding has been the
default since ([Lever 1b](#lever-1b-padding-and-shallow-centring-the-caax-plate)), so without the
flag a current build pads those crops and trains a different run:

```bash
bfs train_labelfree \
  --project-dirs /mnt/f/no_batch_norm_trainingset \
  --init models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt \
  --compartment nuclei --fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop --use-aligned auto \
  --input-suffix _input.tif --target-suffix _target.tif \
  --output-dir out --model-name mc_c50 \
  --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0 \
  --gpu-resident-stacks True --prefetch True \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True --aug-noise-std 0.0 \
  --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --n-epochs 100 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 \
  --loss l1grad_boundary --grad-weight 1.5 --grad-z-weight 1.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 --grad-clip-norm 1.0 \
  --oversample-fraction 0.3 --predictions-csv /mnt/f/no_batch_norm_trainingset/classification/predictions.csv \
  --mitotic-centered-fraction 0.5 --mitotic-center-jitter 8 --mitotic-center-pad False \
  --holdout-stems "002_3500008807_20260616_B2-2_S0_T0001,002_3500008817_20260622_B2_2_S0_T0001,004_3500008811_20260623_B2_4_S0_T0001,3500008816_20260624_B2_1_S0_T0001" \
  --cnr-gate False --tile-cnr-gate False --early-stop-patience 0 \
  --snapshot-every-n-epochs 20 --eval-every-n-epochs 2 \
  --recursive True --gpu True --gpu-device 0 --seed 0 \
  --seg-eval True --seg-eval-out-max-percentile 99.5
```

The CAAX arms differ only in these lines (`pad_mit50`; the texture arms append their flag from the
table and use `--n-epochs 30 --snapshot-every-n-epochs 10 --eval-every-n-epochs 3 --seg-eval-save-float32 True`):

```bash
  --project-dirs /mnt/f/CAAX_FineTuning \
  --init out/training/mc_c50/wrapped/mc_c50_wrapped_epoch098.ckpt \
  --mitotic-centered-fraction 0.5 --mitotic-center-jitter 8 --mitotic-center-pad True \
  --predictions-csv /mnt/f/CAAX_FineTuning/classification/predictions.csv \
  --holdout-stems "$(python -c 'import json;print(",".join(json.load(open("caax_holdout.json"))))')" \
  # pad_mit50_sh25 adds:  --shallow-centered-fraction 0.25
```

> ⚠️ **Every arm in this sweep trained on a cosine schedule that wrapped.** The step estimate fed
> to `CosineAnnealingLR` counted the raw tile grid (~379 steps/epoch) while `--oversample-fraction
> 0.3` duplicates phenotype tiles into ~455, and the scheduler is periodic — so the LR hit its floor
> at epoch 24 of 30 and climbed back to 1.86e-5 by epoch 30 (1e-6 intended), which is why every arm's
> best test loss is epoch 24. The 100-epoch pad arms ended at 1.9e-5 the same way. Fixed in 2.32:
> steps/epoch is now taken from the same per-stack training order the report counts, and the cosine
> is clamped at `min_lr_ratio` past its estimated total (`cosine_lr_factor`), so an under-estimate
> costs an early floor and never a re-warm. The arms above were all affected equally and were not
> re-run; the comparison between them stands, their absolute numbers are a 24-epoch model's.

<a id="fine-tuning-to-a-time-lapse-plate-the-2026-11-models"></a>

## Fine-tuning to a time-lapse plate — the 2026-11 models

Every model above was trained on single timepoints. A time-lapse plate asks for two more things. Its z spacing may
not be the model's (1.0 µm here, against the 0.5 µm `pad_mit50` was trained at), and what matters downstream is
tracking, which breaks where two daughters are drawn as one nucleus. This section is the recipe that adapted
`pad_mit50` to one such plate from a single H2B-labelled position, the learning curve over how many frames of that
position are used, and three options trained or run on top of it: simulated dim transmitted light, an average of the
weights, and test-time augmentation.

The plate is 3500008245 (Nikon 40x, three positions, 100 timepoints used, 0.1625 × 0.1625 × 1.0 µm, H2B nuclei in
channel 1, brightfield in channel 3). Position S1 trains, six frames of S0 are held out to select the checkpoint, and
S2 is the test position.

| Model | What it is | Checkpoint | sha256 |
| --- | --- | --- | --- |
| `pad_mit50` | the base ([above](#lever-1b-padding-and-shallow-centring-the-caax-plate)) | `pad_mit50_epoch092.ckpt` | `906be37b2f26cdda41d278235527b6d63f6e0b86a25fab6d88525a2c70d54e09` |
| `pad_mit50_tc0` | `pad_mit50` fine-tuned on 20 frames of S1 | `pad_mit50_tc0_epoch052.ckpt` | `c55ab91a292cd264ae90deb0b47b29ea85600bd89d3270b95e21ef1a41e1c4ef` |
| **`pad_mit50_r2_e1a`** | `pad_mit50` fine-tuned on all 100 frames of S1 | `pad_mit50_r2_e1a_epoch012.ckpt` | `72c54293c02679754132198261d446fbac48500fa648d74b30423f2377749afe` |
| `pad_mit50_na` | the 20-frame fine-tune with simulated dim light | `pad_mit50_na_epoch050.ckpt` | `b8dbd270decac91adf4e08baeceb50317588edfd18bb80bd19aaeaf6b8e6da11` |
| `nae` | `mc_c50`'s recipe with simulated dim light and averaged weights | `nae_epoch100.ckpt` | `485a5244b9296f4883372996e1a43924b0a586f1782aa5f082ffcc88a85efaf0` |

None of these checkpoints has a public URL yet.

### Step 1 — process and track the labelled position

Run the ordinary pipeline on the labelled positions (preprocess, segment, track on the H2B channel). The training
project is built from three of its outputs: the brightfield stacks in `preprocessed/Raw_Crop`, the denoised H2B
stacks, and the position's tracked folder (`tracking_data.json` and `*_tracked.tif`).

### Step 2 — build the training projects (`bfs make_labelfree_project`)

```bash
FL=BROffsetCorrected_AttenuationCorrected_Denoised_Crop
S1=3500008245_20251212_Nikon1_6.2_10.1_S1
S0=3500008245_20251212_Nikon1_6.2_10.1_S0

# The training position: all 100 frames (pad_mit50_r2_e1a) ...
bfs make_labelfree_project plate_8245 train_s1 --scene $S1 --timepoints 1-100 \
  --model-voxel-z-um 0.5 --fl-source $FL --tracks-dir plate_8245/tracked/${FL}_3d_flows_tracked/$S1
# ... or the 20 frames pad_mit50_tc0 and pad_mit50_na trained on:
#   --timepoints 5,13,14,15,23,24,31,32,39,45,46,47,50,58,66,72,79,86,87,96

# Six frames of another position, held out to select the checkpoint. No masks are needed.
bfs make_labelfree_project plate_8245 heldout_s0 --scene $S0 --timepoints 4,22,59,70,82,92 \
  --model-voxel-z-um 0.5 --fl-source $FL
```

What the command does, and why:

- **`--model-voxel-z-um 0.5` puts the stacks on the model's z grid.** The model learns the brightfield defocus
  pattern plane by plane, so it has to be trained on the grid it will predict on. Brightfield and target are
  resampled along z with the linear resampling prediction itself uses, the masks by nearest neighbour, and the
  written project's `voxel_z_um` becomes 0.5. Predict with `lf_model_voxel_z_um` set to the same value (step 4).
- **`--tracks-dir` supplies gold masks and the mitotic objects without a phase classifier.** The tracked masks
  become the gold masks that `l1grad_boundary` takes its rim weights from. Every division in the lineage is written
  to `classifier_predictions/track_divisions/predictions.csv`: the mother in her last four frames as `metaphase`,
  each daughter in her first three as `telophase`. That table is what `--oversample-fraction` and
  `--mitotic-centered-fraction` read. The 20 frames above hold 340 such objects.
- **Which frames.** The 20 frames were picked to cover divisions: repeatedly take the frame within three frames of
  the most division events not yet covered, then the frames with the most dividing nuclei. With all 100 frames
  there is nothing to pick.
- The output folder must be new, and a build that fails removes what it wrote. `labelfree_project.json` in it
  records what was built. Its settings file is the source project's with `voxel_z_um` set to the new spacing and
  `anisotropy_ratio` recomputed from it.

`bfs train_labelfree` reads a project that has already run label-free prediction correctly from this release on:
earlier releases took the `LabelFree_Crop` output folder for the brightfield folder and found no training pairs.

### Step 3 — train

This is the command of the 20-frame run (`pad_mit50_tc0`), with this section's project names. The run passed
`--gpu-device 1`, a choice of machine.

```bash
bfs train_labelfree \
  --project-dirs train_s1,heldout_s0 --holdout-stems _S0_T \
  --init /path/to/pad_mit50_epoch092.ckpt \
  --compartment nuclei --fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop --use-aligned auto \
  --output-dir lf_out --model-name pad_mit50_tc0 --temporal-context 0 \
  --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0 \
  --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --n-epochs 60 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 \
  --loss l1grad_boundary --grad-weight 1.5 --grad-z-weight 1.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 --grad-clip-norm 1.0 \
  --oversample-fraction 0.3 --mitotic-centered-fraction 0.5 --mitotic-center-jitter 8 --mitotic-center-pad True \
  --cnr-gate False --seg-eval False --early-stop-patience 0 \
  --eval-every-n-epochs 2 --snapshot-every-n-epochs 20 --cache-normalized-stacks False \
  --gpu True --gpu-device 0 --seed 0
```

`--holdout-stems _S0_T` holds out every frame of position S0, so the checkpoint is the epoch with the lowest loss
on a position the model never trains on. The 100-frame run (`pad_mit50_r2_e1a`) differs in three flags:

```bash
  --model-name pad_mit50_r2_e1a --n-epochs 12 --eval-every-n-epochs 1 --snapshot-every-n-epochs 4
```

The epoch count keeps the number of crops seen the same, not the number of epochs:

| Model | S1 frames | Crops per epoch | Epochs | Crops seen | Kept epoch | Held-out loss | Hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5-frame point | 5 | 1,247 | 240 | 299,280 | 32 | 0.38140 | 6.1 |
| `pad_mit50_tc0` | 20 | 5,121 | 60 | 307,260 | 52 | 0.36761 | 9.0 |
| `pad_mit50_r2_e1a` | 100 | 26,098 | 12 | 313,176 | 12 | 0.35782 | 6.8 |

### Step 4 — deploy

Put the checkpoint and its `config.yaml` in `<label_free_model_dir>/<variant>/nuclei/` and set, in the project
that will be predicted:

| Setting | Value |
| --- | --- |
| `label_free_enabled` | `True` |
| `lf_model_variant` | the variant folder's name |
| `lf_models_to_run` | `nuclei` |
| `lf_model_voxel_z_um` | `0.5` |
| `lf_temporal_context` | `0` |
| `seg_nuclei_input_source` | `Label Free` |

The held-out plate below was run this way with `bfs batch`.

### What the frames buy

On the plate's test position S2 (100 frames, scored against the H2B tracks of the same position):

| Model | S1 frames | TRA | LNK | IDF1 | AP@0.5 |
| --- | --- | --- | --- | --- | --- |
| 5-frame point | 5 | 0.9199 | 0.8349 | 0.7090 | 0.7025 |
| `pad_mit50_tc0` | 20 | 0.9433 | 0.8750 | 0.7439 | 0.7296 |
| `pad_mit50_r2_e1a` | 100 | 0.9495 | 0.8886 | 0.7555 | 0.7430 |

`pad_mit50` itself, not fine-tuned, has TRA 0.8694 there. The 100-frame model is ahead of the 20-frame model by
TRA +0.0061 [+0.0042, +0.0081] (paired lineage bootstrap). S2 was scored for many models while these were developed,
so treat the table as a learning curve, not as a test result.

On a plate neither model saw, 3500008295 (two positions, 132 and 112 frames), the TRA difference from `pad_mit50` is
+0.0743 [+0.0651, +0.0836] for `pad_mit50_tc0` and +0.0924 [+0.0814, +0.1033] for `pad_mit50_r2_e1a`. Read it with
two cautions. That plate's transmitted light is about 25 times dimmer than the training plate's (mid-plane mean 517
against 13,103 counts at the first timepoint), and every model's absolute TRA is low there (pooled 0.3017 for
`pad_mit50`, 0.3760, 0.3941). And the fraction of daughters merged just after a division was higher than
`pad_mit50`'s on that plate, by 0.0420 and 0.0611.

<a id="temporal-context-result"></a>

### Neighbouring frames as input — `--temporal-context 1` did not help

`--temporal-context 1` gives the model the brightfield frames before and after a timepoint as two more input
channels. The 20-frame recipe was trained both ways: `pad_mit50_tc1` is the `pad_mit50_tc0` run with
`--temporal-context 1`, from the same base, frames, seed and epochs. On test position S2 neither model is ahead:

| Model | `--temporal-context` | Kept epoch | Held-out loss | TRA | LNK | IDF1 | Daughters merged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pad_mit50_tc0` | 0 | 52 of 60 | 0.36761 | 0.9433 | 0.8750 | 0.7439 | 0.387 |
| `pad_mit50_tc1` | 1 | 52 of 60 | 0.36762 | 0.9432 | 0.8729 | 0.7332 | 0.378 |

"Daughters merged" is the fraction of daughters merged in their first three frames after a division. Its
difference, context 1 minus context 0, is −0.010 [−0.033, +0.014], and the difference in the daughters' median IoU
is +0.008 [−0.004, +0.024] (bootstrap over the 110 division events). The gain over `pad_mit50` (TRA 0.8694) comes
from fine-tuning on the plate, not from the neighbouring frames, so every model in this section uses context 0.

Context 1 also has a cost: each timepoint needs its neighbours at training and at prediction, and `--noise-aug`
does not work with it. This is one plate, one recipe and k = 1; it says nothing about a larger k or another frame
interval.

### Dim transmitted light — `--noise-aug` and `--holdout-copy-dirs`

A model fine-tuned on a bright plate collapses when the transmitted light is dim, and plates differ: the held-out
plate above is 25 times dimmer than this one. Simulated on ten frames of S2 by dimming the recorded brightfield with
a camera model, detection (DET) fell as follows:

| Brightfield mid-plane mean (counts) | `pad_mit50` | `pad_mit50_tc0` | `pad_mit50_na` |
| --- | --- | --- | --- |
| about 15,700 (as recorded) | 0.890 | 0.950 | 0.943 |
| 1,904.5 | 0.868 | 0.731 | 0.909 |
| 517 | 0.648 | 0.161 | 0.849 |

`pad_mit50_na` is the 20-frame recipe with one change: half of the training tiles are dimmed by a random factor
before they are normalised. It costs a little at full light (DET −0.008 [−0.014, −0.002] against `pad_mit50_tc0`)
and removes the collapse.

**The camera model.** A tile's recorded counts x become
`offset + gain × Poisson(max(x − offset, 0) × f / gain) + Normal(0, read_noise²)`: the light is scaled by f and the
photon noise that level would have is drawn anew. The three camera values are measurements, and BFS has no default
for them:

| Value | This camera | How it was measured |
| --- | --- | --- |
| `offset` (dark level, counts) | 101.54 | mean of a dark reference of the same camera (its two channels read 101.99 and 101.10) |
| `gain` (counts per electron) | 4.41 | photon-transfer fit: temporal variance against mean over flat background patches of the brightfield; median of 10 runs, range 4.16 to 4.49 |
| `read_noise` (counts) | 2.12 | spatial standard deviation of single dark frames (2.46 and 1.78); an upper bound |

**Held-out copies.** With dimmed tiles in training, the plain held-out loss no longer says which epoch is best at
the light levels that matter. The checkpoint was therefore selected on the mean of the held-out loss and the loss
on two dimmed copies of the same six frames, built with the same command:

```bash
CAM=101.54258019832538,4.41,2.119325148565795
bfs make_labelfree_project plate_8245 heldout_s0_D1 --scene $S0 --timepoints 4,22,59,70,82,92 \
  --model-voxel-z-um 0.5 --fl-source $FL --dim-to-mean 1904.5 --camera $CAM --dim-seed 20261130,1
bfs make_labelfree_project plate_8245 heldout_s0_D2 --scene $S0 --timepoints 4,22,59,70,82,92 \
  --model-voxel-z-um 0.5 --fl-source $FL --dim-to-mean 517 --camera $CAM --dim-seed 20261130,2
```

`--dim-to-mean` is the mid-plane mean each frame is brought to; choose the levels of the plates the model has to
work on. The dimming is applied to the recorded stack, before the z resampling.

Training adds these flags to the 20-frame command (and the run saved a snapshot every 2 epochs):

```bash
  --model-name pad_mit50_na \
  --noise-aug True --noise-aug-prob 0.5 --noise-aug-f-range 0.025,1.0 --noise-aug-camera $CAM \
  --noise-aug-native-dirs plate_8245/preprocessed/Raw_Crop/$S1 \
  --holdout-copy-dirs heldout_s0_D1,heldout_s0_D2 --snapshot-every-n-epochs 2
```

`--noise-aug-native-dirs` names the folder that holds each training frame's brightfield as recorded, under the
same file name. The trainer checks that every training input is exactly that stack resampled, and dims the
recorded planes under each tile before resampling them, so the added noise has the plane-to-plane correlation a
real dim stack has after resampling. It needs tile sampling and temporal context 0.

The run kept epoch 50 of 60: mean loss 0.39071 (as recorded 0.37093, dimmed copies 0.38938 and 0.41183). The
per-epoch table is `holdout_copies_loss.csv`.

Two limits. The table above tests the model on the noise model it was trained with, so it shows the augmentation
does what it is meant to. On the real dim plate 3500008295 the pooled TRA of `pad_mit50_na` was 0.3637, between
`pad_mit50` (0.3017) and `pad_mit50_tc0` (0.3760): there it did not beat the plain 20-frame fine-tune.

### Averaged weights — `--ema-decay`

`--ema-decay d` keeps a second copy of the model that follows the trained weights slowly
(`average ← d × average + (1 − d) × weights` after every optimizer step). The held-out loss, the checkpoint
selection, the epoch snapshots and the saved checkpoint all use the average; the trained weights' own held-out loss
is written beside it in `ema_heldout_loss.csv`.

`nae` is [`mc_c50`'s command](#mitotic-sweep-exact-recipes) with simulated dim light and this average added. `mc_c50` was
trained before padded centred crops existed, hence `--mitotic-center-pad False`:

```bash
  --model-name nae --mitotic-center-pad False \
  --include-stems "<the 15 training stems>;<the 4 held-out stems>" \
  --noise-aug True --noise-aug-prob 0.5 --noise-aug-f-range 0.025,1.0 --noise-aug-camera $CAM \
  --noise-aug-native-dirs "<the Raw_Crop folder of each of the 19 stacks, comma-separated>" \
  --ema-decay 0.9994456359721023
```

The decay is 0.5^(8/10000): a half-life of 10,000 training crops, 1,250 steps at batch 8. The run kept epoch 100 of
100 (averaged-weight held-out loss 0.60632, trained weights 0.60631).

On 16 positions of plate 3500008847 that no model had seen, `nae` scored **below** `mc_c50`: AP@0.5 difference
−0.034 [−0.059, −0.009]. Nothing measured so far favours the average for this model; the flag is here so the run
can be repeated, and for training runs whose held-out loss is noisy from epoch to epoch.

### Test-time augmentation — `lf_tta`

Setting `lf_tta` to `d4_xy` (Preprocessing → Label-Free → Test-time augmentation in the app) predicts each stack
under the 8 flips and 90-degree rotations of the Y/X plane, maps each prediction back and averages them. z is never
flipped. It costs 8 predictions per stack, and needs a patch that is square in Y and X (64 × 160 × 160, the patch of
every model here, is). As with any label-free setting, a prediction that already exists is reused: remove it to
predict again after changing the mode.

On the same 16 positions it lowered AP@0.5 for `mc_c50` (−0.025 [−0.043, −0.008]) and did not change it for `nae`
(+0.006 [−0.019, +0.036]). The default is `none`.

### Longer training and pooled plates did not help

Two more runs that did not beat the model they were meant to improve on:

- **Training longer.** The published single-timepoint recipe (`n_l1gb_nogate`, 100 epochs) was run again for up to
  300 epochs, with the cosine schedule stretched over them, an evaluation every epoch and early stopping after 20
  evaluations without improvement (`conv_bfs`). It stopped at epoch 190 and kept epoch 170, after 11.7 hours against
  3.7. On 14 test stacks (the 4 held-out stacks of the published example, which also chose each run's epoch, and
  10 wells of plate 3500008847 that no model had seen) its AP@0.5 was 0.688 against 0.705 for the 100-epoch model:
  −0.017 [−0.056, +0.022].
- **Pooling the plate's frames with the base model's own stacks.** One run continued `pad_mit50` on its 18 training
  stacks together with the same 20 frames of S1, for 50 epochs (`fix3_lfdiv`: 38 stacks, 8,761 crops per epoch, 16.9
  hours). It kept epoch 40 with a held-out loss of 0.37127 on the same six frames of S0 (`pad_mit50_tc0`: 0.36761),
  and on S2 it scored TRA 0.9374, LNK 0.8450 and IDF1 0.6937, against 0.9433, 0.8750 and 0.7439. No interval was
  computed for these differences. The run does not isolate pooling: it also used an augmentation set that is not in
  the release, and it saw 438,050 crops in 50 epochs against 307,260 in 60.

### What was re-run with the released code

The models above were trained on the code these options were developed in, before release 2.45.0 added
`bfs make_labelfree_project`, `--noise-aug`, `--holdout-copy-dirs`, `--ema-decay` and `lf_tta`. One of the four
trainings, `pad_mit50_tc0`, has since been repeated twice with the released code. `pad_mit50_r2_e1a`, `pad_mit50_na`
and `nae` have not been repeated.

| Run of the `pad_mit50_tc0` command | Training inputs | Kept epoch | Lowest held-out loss |
| --- | --- | --- | --- |
| The original (the model in the table at the top of this section) | the original two projects | 52 of 60 | 0.36761 |
| Repeat 1: the code released as 2.45.0 | the original two projects, unchanged | 52 of 60 | 0.36733 |
| Repeat 2: release 2.45.0, from the raw file | position S1 preprocessed again from its raw file, then both projects rebuilt with `bfs make_labelfree_project` | 52 of 60 | 0.36779 |

Both repeats meet the criterion that was fixed before they ran (lowest held-out loss within 0.003 of the
original's), and the five lowest evaluations are the same five epochs in all three runs. Neither checkpoint is
bit-identical to the original. No prediction, segmentation or tracking was run with the repeats' checkpoints: every
score in this section is the original model's.

Repeat 2 also checks the path from the raw file to the training inputs. All 100 brightfield crops of S1 that it
rebuilt are byte-identical to the copies kept from the earlier runs, as are the 40 training stacks (20 brightfield,
20 target) and the 12 held-out stacks at 0.5 µm. The gold masks hold the same voxels in every frame under different
numbers (the original masks came from an export of the tracks that renumbers them; the command writes the track
ids), and the division table lists the same 340 objects. The six held-out frames of S0 were rebuilt from the
original processed project, not from the raw file.

Before the release, the new commands had been checked against the development code and the original data in short
runs:

| Check | Result |
| --- | --- |
| The held-out project (six frames), rebuilt with `bfs make_labelfree_project` | all 24 stacks byte-identical to the original; the settings file differs in one row, the recomputed `anisotropy_ratio` |
| The two dimmed held-out copies | all 12 dimmed stacks byte-identical |
| Gold masks and division table of the 20 training frames, rebuilt from the tracked folder | the same voxels in every frame, up to how nuclei are numbered (336 to 393 nuclei a frame), and the same 340 division objects |
| The four recorded command lines | each builds the same training request, field for field |
| Two epochs on one training frame with noise augmentation and held-out copies, and with noise augmentation and averaged weights | saved checkpoint bit-identical to the original code's |
| Two epochs on three training frames with every new option off | bit-identical to the release before |
| One stack predicted with `n_l1gb_nogate`, with `lf_tta` `none` and `d4_xy` | both bit-identical to the original outputs |

One deliberate difference: with `--ema-decay`, epoch snapshots now hold the averaged weights (in the original runs
they held the trained weights; no result above used a snapshot).

Two fixes after 2.45.0 touch the trainer. Neither changes a replay of the commands in this section:

- **2.45.1, the `l1_msssim` warm-up.** With `--msssim-warmup-epochs`, held-out batches no longer count as warm-up
  steps (they ended the ramp early, and a held-out loss inside the warm-up was scored with a part-ramped weight), a
  deep-supervision model no longer moves the ramp on once per output head, and the warm-up is applied when
  `--dice-weight` wraps the loss. Only runs that set `--msssim-warmup-epochs` change; the models here train with
  `l1grad_boundary`.
- **The release after 2.45.1, `--seed`.** The weights a run creates itself now follow the seed
  ([below](#repeating-a-run-what-to-expect)). A fine-tune that loads all of its weights from `--init`, as every
  model here does, starts from the same weights as before.

<a id="repeating-a-run-what-to-expect"></a>

### Repeating a run: what to expect

- **How close a repeat lands.** The two repeats above ended 0.00028 below and 0.00017 above the original's lowest
  held-out loss, 0.00046 apart from each other, all three at epoch 52. From epoch 16 on, each repeat's held-out loss
  was within 0.0012 of the original's at every evaluation (23 of them); in the first epochs the runs differ more, by
  up to 0.0055 at epoch 4. Read a difference of this size between two trainings as the spread between runs, not as
  the effect of what was changed between them.
- **A repeat is not bit-identical.** Neither repeat reproduces the original checkpoint's bytes. The two repeats ran
  the same trainer code and still differ from each other late in training by about as much as each differs from the
  original.
- **What `--seed` fixes.** The held-out split when `--test-split` draws it, the order of the crops, the augmentation
  and, from the release after 2.45.1, the starting values of the weights the run creates itself: the heads of a
  `--deep-supervision` fine-tune, every weight of a model started from scratch, and the critic of an `--adv-weight`
  run. Up to 2.45.1 those weights were different on every launch, so two such runs could not be compared with each
  other or with a control. None of the models in this section uses those options.
- **The crop draw depends on how the gold masks number their nuclei.** The mitotic-centred crops (half of each
  epoch's with `--mitotic-centered-fraction 0.5`) are drawn by position in a list of the frame's division objects,
  and that list is in mask-label order. Two sets of masks that hold the same nuclei under different numbers
  therefore offer the same crops in a different order, and the same seed draws a different sequence from them.
  Repeat 2 shows the size of it. Its masks carry the track ids where the original's carried the labels of an export,
  the list was in a different order in 11 of the 20 frames, and its training loss differed from the original's by up
  to 0.0034 at an epoch, against 0.0008 for repeat 1, which read the original masks. The held-out loss ended inside
  the same spread.
- **Replay from the command, not from an older `run.sh`.** A `run.sh` written by release 2.45.1 or earlier leaves
  out `--eval-every-n-epochs` when it is 1 and `--snapshot-every-n-epochs` when it is 0. Replayed, both fall back to
  their default of 5, and a run evaluated every 5 epochs can keep a different epoch. The 100-frame run
  (`--eval-every-n-epochs 1`) is such a case; its command in step 3 is complete. Before replaying a `run.sh`, check
  that it carries both flags.

## Mask size vs volumetric accuracy: `cellprob_threshold`

Cellpose's `cellprob_threshold` is a clean, monotonic size dial on the predicted masks — higher
shrinks, lower grows. Swept on the best nuclei model, re-segmenting the SAME saved uint16
predictions so nothing but the threshold changes:

| `cellprob` | AP@0.5 | AP@0.75 | mAP | mean IoU | volume (pred/gold) |
| --- | --- | --- | --- | --- | --- |
| −2 | 0.7281 | 0.4746 | 0.4670 | **0.7144** | **1.003** |
| −1 | 0.7245 | 0.4815 | 0.4669 | 0.7133 | 0.985 |
| **0** (default) | 0.7286 | **0.4879** | **0.4693** | 0.7114 | 0.969 |
| 1 | 0.7328 | 0.4765 | 0.4643 | 0.7084 | 0.950 |
| 2 | 0.7344 | 0.4670 | 0.4590 | 0.7044 | 0.931 |
| 3 | 0.7408 | 0.4444 | 0.4505 | 0.6995 | 0.915 |
| **4** | **0.7452** | 0.4275 | 0.4429 | 0.6937 | 0.897 |
| 5 | 0.7370 | 0.3969 | 0.4322 | 0.6876 | 0.879 |
| 6 | 0.7390 | 0.3599 | 0.4215 | 0.6807 | 0.862 |

**Predicted nuclei are slightly UNDER-segmented, not over.** At the default the median predicted
volume is **0.969x** gold — a 3.1% systematic under-volume that no AP table surfaces, and which
propagates silently into every volume-derived feature. It is also small in linear terms: measured
per object, the in-plane radius differs by a median of only **+0.34 px** (mean +1.25, so a
right-skewed tail of genuinely oversized objects exists) and the z-extent by **0 planes**.

**Three goals, three settings** — pick by what you are measuring:

| goal | setting | why |
| --- | --- | --- |
| **volumetric features** | `cellprob_threshold −2` | volume ratio 1.003, best mean IoU; removes the 3% bias |
| **boundary / overall AP** | `0` (default) | best AP@0.75 and mAP |
| **detection count** | `4` | best AP@0.5 (+0.017); shrinking separates touching nuclei |

Raising it above 0 is a dead end for accuracy: mean IoU, AP@0.75, mAP and volume agreement all fall
monotonically, reaching 14% under-volume by `6`. Only AP@0.5 improves, because smaller masks merge
less often.

## Reproducing this: the exact run parameters

Every table below is generated from the run artifacts (`training_report.json`, `config.yaml`,
`accuracy_vs_iou.csv`, `volumetric_object_eval.csv`, `crop_cnr_gate.csv`), not transcribed.
Rows within a compartment share one pinned holdout and differ in exactly one flag.

**Shared recipe for every arm of the 2026-08 sweep**

| | value |
|---|---|
| base checkpoints | `Nikon_40x_WI_case1/{nuclei/epoch_590, cell/epoch_707}.ckpt` |
| fl source | `BROffsetCorrected_AttenuationCorrected_Denoised_Crop` |
| projects | nuclei: `no_batch_norm_trainingset`; cell: that **+ `CAAX_FineTuning`** (43 volumes pooled) |
| patch sampling | `tile`, `--tile-overlap 0` |
| batch / LR | 8, cosine, `--lr-peak 2e-4 --warmup-frac 0.04 --min-lr-ratio 0.005`, wd 1e-4 |
| epochs | 100, `--eval-every-n-epochs 2 --early-stop-patience 10` (= 20 epochs of no improvement) |
| augmentation | gamma 0.9–1.5, flip, rot90, no added noise |
| oversampling | `--oversample-fraction 0.3` against the project's classifier predictions |
| seg-eval | on, `--seg-eval-out-max-percentile 99.5` |
| holdout | 4 volumes, pinned with `--holdout-stems`, identical across every arm of a compartment |

**`--tile-overlap 0`, deliberately.** Overlapping training tiles re-show voxels already seen
this epoch; at `0.5` each voxel appears ~8× per epoch, which is closer to "8× the epochs" than
"8× the data". Running at `0` and spending the budget on epochs instead gave ~100 passes over
*unique* voxels at a third of the wall-clock. See [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag).
### Throughput — patch geometry sets the crop rate

| run | roi (Z,Y,X) | Mvox/crop | crops/epoch | Mvox/epoch | sec/epoch (median) | crops/min | crops/sec | Mvox/s |
|---|---|---|---|---|---|---|---|---|
| `n_l1` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 111.3 | 1,457 | 24.3 | 46 |
| `n_l1gb` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 116.4 | 1,394 | 23.2 | 44 |
| `n_l1gb_nogate` | 64×160×160 | 1.64 | 3,014 | 4.94 G | 128.5 | 1,408 | 23.5 | 44 |
| `n_l1gbdice` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 123.9 | 1,309 | 21.8 | 41 |
| `c_l1` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 117.5 | 2,465 | 41.1 | 47 |
| `c_l1gb` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 125.0 | 2,316 | 38.6 | 44 |
| `c_l1gbdice` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 134.8 | 2,148 | 35.8 | 41 |
| `c_l1gbdice_nogate` | 16×256×256 | 1.05 | 10,731 | 11.25 G | 290.3 | 2,218 | 37.0 | 40 |
| `c_l1gbdice_roi64` | 64×160×160 | 1.64 | 2,878 | 4.72 G | 125.9 | 1,372 | 22.9 | 41 |
| `c_l1gbdice_roi64m` | 64×160×160 | 1.64 | 2,878 | 4.72 G | 125.5 | 1,376 | 22.9 | 42 |
| `c_scratch` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 132.0 | 2,193 | 36.6 | 41 |

`crops/min` is the duty-cycle metric; `Mvox/s` is the invariant one — a smaller patch
raises crops/min without doing more work. Both GPUs sustain ~46–47 Mvox/s regardless of patch.

<a id="wall-clock-40-of-an-arm-is-not-training"></a>

### Wall-clock — ~40% of an arm is not training

| run | training | held-out eval | regression eval | Cellpose seg-eval | total | duty cycle |
|---|---|---|---|---|---|---|
| `n_l1` | 160 min | 16 min | 10 min | 75 min | 4.37 h | 61% |
| `n_l1gb` | 168 min | 38 min | 5 min | 39 min | 4.18 h | 67% |
| `n_l1gb_nogate` | 188 min | 18 min | 12 min | 39 min | 4.31 h | 73% |
| `n_l1gbdice` | 181 min | 16 min | 11 min | 39 min | 4.14 h | 73% |
| `c_l1` | 178 min | 17 min | 6 min | 101 min | 5.06 h | 59% |
| `c_l1gb` | 191 min | 14 min | 3 min | 46 min | 4.26 h | 75% |
| `c_l1gbdice` | 207 min | 21 min | 2 min | 46 min | 4.63 h | 75% |
| `c_l1gbdice_nogate` | 463 min | 46 min | 3 min | 69 min | 9.71 h | 80% |
| `c_l1gbdice_roi64` | 175 min | 12 min | 4 min | 46 min | 3.98 h | 73% |
| `c_l1gbdice_roi64m` | 317 min | 26 min | 2 min | 46 min | 6.52 h | 81% |
| `c_scratch` | 203 min | 11 min | 3 min | 46 min | 4.42 h | 77% |

"Duty cycle" = pure gradient-step time / wall-clock. `--seg-eval` dominates the remainder.
The `total` here is the only figure that includes the Cellpose seg-eval. Every other table in this
document reports `total_runtime_s` per arm — training + in-loop evals only — so its wall-clock is the
first three columns of this table, not the total.

### Convergence

| run | epochs run | best epoch | early-stopped | best test loss | final test loss | overfit after best |
|---|---|---|---|---|---|---|
| `n_l1` | 100 | 90 | no | 0.26112 | 0.27017 | +3.5% |
| `n_l1gb` | 100 | 90 | no | 0.33124 | 0.34147 | +3.1% |
| `n_l1gb_nogate` | 100 | 90 | no | 0.32748 | 0.33868 | +3.4% |
| `n_l1gbdice` | 100 | 90 | no | 0.46991 | 0.48087 | +2.3% |
| `c_l1` | 100 | 90 | no | 0.40306 | 0.40766 | +1.1% |
| `c_l1gb` | 100 | 82 | no | 0.51763 | 0.52120 | +0.7% |
| `c_l1gbdice` | 100 | 92 | no | 0.65642 | 0.65739 | +0.1% |
| `c_l1gbdice_nogate` | 100 | 92 | no | 0.65439 | 0.65571 | +0.2% |
| `c_l1gbdice_roi64` | 92 | 72 | yes | 0.65899 | 0.66017 | +0.2% |
| `c_l1gbdice_roi64m` | 168 | 126 | no | 0.64492 | 0.64962 | +0.7% |
| `c_scratch` | 100 | 98 | no | 0.69709 | 0.69713 | +0.0% |

Test loss is comparable only WITHIN a loss function — the objectives differ in scale.
the saved checkpoint is the best-epoch restore, so a late rise costs nothing.

### Appendix — dataset manifest (every stack, with its gate decision)

The 18 evaluable nuclei volumes with the CNR-gate measurement that decided each one's
fate and its train/test assignment. `n/a` = unevaluable (no resolvable gold mask): kept
by policy, since the gate never drops what it could not judge.


The gate is a **stack-level** filter: one row per (brightfield, fluorescence) volume pair.
`good_z_fraction` is the fraction of that stack's mask-bearing z-slices whose CNR clears
`--cnr-gate-min`; the stack is dropped when it falls under `--cnr-gate-min-good-fraction`.

**nuclei** — `--cnr-gate-min 5 --cnr-gate-min-good-fraction 0.3`, measured on `raw`: 18 of 19 stacks kept.

| stack | good_z_fraction | mask z-slices | deepest good z | min CNR | kept | split |
|---|---|---|---|---|---|---|
| `001_3500008817_20260622_B2_1_S0_T0001` | n/a | 0 | -1 | n/a | ✅ | train |
| `3500008816_20260624_B2_3_S0_T0001` | 0.2802 | 257 | 81 | 1.288 | ❌ | — |
| `002_3500008807_20260616_B2-2_S0_T0001` | 0.3080 | 263 | 88 | 1.042 | ✅ | — |
| `001_3500008807_20260616_B2-1_S0_T0001` | 0.3214 | 280 | 94 | 0.575 | ✅ | train |
| `3500008816_20260624_B2_5_S0_T0001` | 0.3625 | 160 | 67 | 0.796 | ✅ | train |
| `003_3500008811_20260623_B2_3_S0_T0001` | 0.3992 | 253 | 108 | 1.449 | ✅ | train |
| `005_3500008811_20260623_B2_5_S0_T0001` | 0.4201 | 288 | 129 | 1.542 | ✅ | train |
| `3500008816_20260624_B2_4_S0_T0001` | 0.4581 | 179 | 90 | 0.967 | ✅ | train |
| `005_3500008807_20260616_B2-5_S0_T0001` | 0.4615 | 247 | 119 | 1.454 | ✅ | train |
| `003_3500008807_20260616_B2--3_S0_T0001` | 0.4745 | 274 | 136 | 1.764 | ✅ | train |
| `001_3500008811_20260623_B2_1_S0_T0001` | 0.5178 | 197 | 109 | 1.442 | ✅ | train |
| `3500008816_20260624_B2_2_S0_T0001` | 0.5294 | 170 | 107 | 1.413 | ✅ | train |
| `3500008816_20260624_B2_1_S0_T0001` | 0.5302 | 215 | 119 | 1.184 | ✅ | — |
| `003_3500008817_20260622_B2_3_S0_T0001` | 0.5493 | 142 | 84 | 1.493 | ✅ | train |
| `002_3500008811_20260623_B2_2_S0_T0001` | 0.6347 | 167 | 111 | 2.734 | ✅ | train |
| `004_3500008817_20260622_B2_4_S0_T0001` | 0.6458 | 144 | 100 | 2.326 | ✅ | train |
| `004_3500008811_20260623_B2_4_S0_T0001` | 0.6781 | 146 | 106 | 3.328 | ✅ | — |
| `004_3500008807_20260616_B2-4_S0_T0001` | 0.7333 | 135 | 102 | 1.914 | ✅ | train |
| `002_3500008817_20260622_B2_2_S0_T0001` | 0.7609 | 138 | 121 | 2.385 | ✅ | — |

<a id="crop-budget-tile-overlap-is-the-highest-leverage-flag"></a>

### Crop budget: `--tile-overlap` is the highest-leverage flag

First, two flags that are easy to conflate — they are unrelated:

| flag | what it controls |
|---|---|
| `--tile-overlap` | the **training** tiler's stride. Its only uses are over the training pairs, so it never touches evaluation. |
| `--overlap` | the **sliding-window inference** overlap used by the held-out eval, `--seg-eval`, and prediction — i.e. edge blending at tile seams. Leave it at `0.25`. |

Raising `--overlap` improves stitching at inference. Raising `--tile-overlap` does something quite different: it re-shows the model voxels it has already seen this epoch.

`--tile-overlap` sets the stride of the training tiler. In 3D, going from `0` to `0.5` is roughly **8× the crops per stack** (2× per axis):

| `--tile-overlap` | stacks | crops/epoch | crops/stack | crops seen @30 epochs |
|---|---|---|---|---|
| `0` | 10 | 1,221 | 122 | ~37k |
| `0.5` | 15 | 13,851 | 923 | ~416k |

The two rows come from **different generations with different stack counts**, so the headline 11×
is not an overlap effect alone: it factors as **7.6× more crops per stack** (the overlap, close to
the 8× the 2×-per-axis geometry predicts) **× 1.5× more stacks**. Compare per-stack, not per-epoch.

> ⚠️ **"Crops" is not the same as information, and the 11× figure is confounded.** Overlapping training tiles are *redundant voxels*, not new data — at `0.5` every voxel is presented ~8× per epoch, which is closer to "8× the epochs" than "8× the dataset". Whatever genuine benefit overlap has comes from **translation augmentation** (an object is seen centred *and* split across a seam, which `--aug-flip`/`--aug-rot90` cannot provide), not from crop count.
>
> The two generations that produced the 37k-vs-416k gap also differed in **stack count** (37k ran on 10 stacks, 416k on 15), **`--cnr-gate`** (off vs on), and **holdout volumes**. So the sweep shows that *something* in the data path outweighed the loss choice — it does not isolate `--tile-overlap` as the cause. Treat "max the crop budget" as a plausible lead, not a measured result, until you have run the one-flag comparison on your own data.

**What the 2026-08 sweep actually did: `--tile-overlap 0`, 100 epochs.** Every arm on this page
ran at overlap 0 and trained well — 270,400 crops for nuclei, i.e. ~100 passes over *unique*
voxels, against the earlier 416k-crop run's ~30 passes over 8×-redundant ones. By the measure
that counts it saw more than 3× the data, at roughly a third of the wall-clock:

| | `--tile-overlap 0` (2026-08) | `--tile-overlap 0.5` (Gen-1) |
|---|---|---|
| crops/epoch, ~15 stacks | ~2.7k | ~14k |
| epochs | 100 | 30 |
| crops seen | 270k | 416k |
| **passes over unique voxels** | **~100** | ~30 |
| wall-clock per arm | **~4.3 h** | ~25 h (extrapolated) |

**Recommendation: leave `--tile-overlap 0` and spend the budget on epochs.** It is ~8× cheaper
per pass and reaches more passes over real data. Raise it only if you are epoch-limited rather
than time-limited, or if you specifically want the translation augmentation overlapping tiles
provide.

**This is not a measured one-flag result.** No arm in the 2026-08 sweep varied `--tile-overlap`
alone — overlap 0 was held constant so the loss/gate/geometry comparisons stayed clean. What
changed is the *interpretation*: the old "8× the crops" framing counted redundant presentations
as data, and the generations behind it also differed in stack count, CNR gate and holdout. If
overlap matters for your data, run the one-flag comparison — and match on **crops seen**, since
changing overlap changes crops/epoch (the same trap that nearly produced a false patch-geometry
result in [cell](labelfree-finetune-cell.md#what-we-measured-for-cell-final_loss_sweep)).

### Pin the holdout, or your sweep is uninterpretable

`--test-split 0.2` draws a *random* split. `--seed` makes it reproducible **only for a fixed input set** — add or remove one stack and the split re-rolls, silently. That is exactly what happened between the two generations above: the held-out volumes changed, and each generation's holdout volumes were in the *other* generation's training set, so no direct comparison was possible in either direction.

For any multi-run comparison, name the holdout explicitly:

```bash
--holdout-stems "004_..._B2_4_S0_T0001,3500008816_..._B2_1_S0_T0001"
```

Every run in the sweep then reports on the same volumes and the numbers mean something. `training_set.csv` in each output dir records the split that was actually used — **diff it across runs before you trust a comparison table.**

### The low-CNR crop gate (`--cnr-gate`) — now on by default

`--cnr-gate` drops training volumes whose fluorescence contrast-to-noise ratio is too low — deep, heavily attenuated stacks where the top of the target carries little real signal, so the model does not learn to hallucinate structure out of noise.

It is **on by default** as of 2.31.0, with different defaults than the values this recipe previously recommended:

| flag | default | what it means |
|---|---|---|
| `--cnr-gate` | `True` | on unless you turn it off |
| `--cnr-gate-min` | `5` | per-slice CNR a mask-bearing slice must clear to count as "good" |
| `--cnr-gate-min-good-fraction` | `0.3` | min fraction of a volume's mask-bearing slices that must be "good" to keep it |
| `--cnr-gate-fl-source` | `raw` | which fluorescence the gate *measures* (not what you train on) |
| `--cnr-gate-require-both` | `False` | also gate on the *other* compartment's mask (the cell mask fades first) |

**In project mode the unit is a whole volume, not a sub-tile.** One "crop" in the log line and in `crop_cnr_gate.csv` is one (input, target) pair, so a rejection removes an entire stack from training. Read the count accordingly: `kept 18, rejected 1, unevaluable 1 of 19 crop(s)` means one stack was dropped.

A volume the gate cannot measure (no resolvable gold mask) is **kept** and counted as `unevaluable` — the gate never drops what it could not judge.

#### Measure on `raw` — the corrected source is *stricter*, not looser

The natural assumption is that measuring on the attenuation-corrected, denoised folder would let more volumes through, since correction brightens deep slices. It does the opposite. Measured on the same 42-volume cell set at `--cnr-gate-min 5`:

| `--cnr-gate-fl-source` | volumes kept at good-fraction 0.3 |
|---|---|
| `raw` (default) | **16 / 42** |
| `BROffsetCorrected_AttenuationCorrected_Denoised_Crop` | 4 / 42 |

Attenuation correction amplifies the deep slices' *noise* along with their signal, which inflates the background σ that CNR divides by. So the corrected source scores *worse* on the very slices the gate exists to judge. Leave it on `raw`: it is intrinsic, condition-invariant, and can't be gamed by an upstream correction.

#### The default threshold is calibrated for nuclei — check yours before trusting it

`good_z_fraction` (the column in `crop_cnr_gate.csv` the threshold is compared against) is a **compartment property**, and the two barely overlap. Measured on `raw` at `--cnr-gate-min 5`:

| compartment | n | min | median | max | kept at the 0.3 default |
|---|---|---|---|---|---|
| **H2B / nuclei** | 18 | 0.280 | 0.496 | 0.761 | **17 / 18** — a near no-op |
| **CAAX / cell** | 42 | 0.003 | 0.261 | 0.492 | **16 / 42** — drops 62% |

H2B's *worst* volume (0.280) still beats 26 of the 42 CAAX volumes. Nuclear signal is compact and bright; membrane signal is thin, spread over a large surface, and falls off far faster with depth. **A threshold that is a no-op for nuclei silently decimates a cell run.**

`good_z_fraction` tracks stack depth almost monotonically — the rejected cell volumes carry 255–296 mask-bearing z-slices, the kept ones 122–228. That is the gate working as intended: those *are* the deep, attenuated stacks. It just means the cutoff has to be set per compartment.

For nuclei the `0.3` default is right: it drops exactly one genuinely attenuated volume of 18. See the [cell recipe](labelfree-finetune-cell.md#the-low-cnr-crop-gate-cnr-gate-retune-it-for-membrane) for the cell threshold.

#### Dry-run it, and pick your holdout from the survivors

`crop_cnr_gate.csv` is written on every run, and `--cnr-gate-min-good-fraction 0` rejects nothing — a **report-only dry run** that gives you the whole `good_z_fraction` distribution so you can put the cutoff in a real gap rather than through the middle of a cluster.

> ⚠️ **The gate runs *before* the split and silently overrides `--holdout-stems`.** A pinned holdout volume that the gate rejects is simply absent from the test set — no error, no warning, just a smaller number in `Staged N train / M test`. We asked for a 4-volume cell holdout and got 3 before noticing. Dry-run the gate first, then choose holdout stems from the volumes that survive it, and check the `Staged` line matches what you asked for.

### Why `l1_grad` / `l1_boundary` exist (the boundary problem)

Plain L1 tolerates a blurred edge (it's the median of the ambiguous mapping). Both edge-aware losses penalize that blur:

- **`l1_grad`** matches the *gradient field* — it directly discourages ramped edges. In our runs it trained cleanly (loss descended monotonically) where SSIM blew up.
- **`l1_boundary`** spends L1 capacity on the **rim voxels** (weight `= 1 + α·gaussian_blur(boundary)` from the instance masks), leaving interiors lightly supervised. It's the most targeted attack on the inflation, and stable because it's still just weighted L1.

### ⚠️ Why `l1_msssim` is dangerous here

We tried hard to make an SSIM term work and it **diverged at essentially every setting**: weights 0.25/0.5 blew up immediately; weight 0.05 looked stable for ~8 epochs then **diverged late** (Pearson collapsed 0.78→0.47, AP@0.5→0.0); lowering the LR, turning off oversampling, gradient clipping, and a 0→target **weight warmup** each only *delayed* the blow-up. The instability is real: the SSIM gradient destabilizes the optimizer as the LR warms up, and oversampled high-contrast tiles make it worse. **Default to `l1_grad` for an edge-aware loss.** If you must use `l1_msssim`, use `--msssim-weight 0.05 --msssim-warmup-epochs 1.0`, a reduced `--lr-peak` (~6e-5), `--grad-clip-norm 1.0`, and **watch the per-epoch loss like a hawk** — kill it the moment `train_loss` climbs two epochs in a row.

## Train it — raw vs preprocessed

Run two fine-tunes from the same ANM checkpoint, one per fluorescence source, on separate GPUs:

```bash
# (A) Target = raw fluorescence — the model must learn z-attenuation itself
bfs train_labelfree --project-dirs "/path/to/project" --compartment nuclei \
  --fl-source raw --init /path/to/anm.ckpt --model-name lf_nuclei_raw --gpu-device 0

# (B) Target = preprocessed fluorescence — z-attenuation already corrected upstream
bfs train_labelfree --project-dirs "/path/to/project" --compartment nuclei \
  --fl-source preprocessed --init /path/to/anm.ckpt --model-name lf_nuclei_prep --gpu-device 1
```

**Why two runs?** Fluorescent nuclei dim with depth (z-attenuation). Run (A) asks the predictor to reproduce that falloff directly from brightfield — an end-to-end model. Run (B) trains against fluorescence whose attenuation was already corrected by preprocessing, so the predictor learns a flat-in-z target and the correction stays a preprocessing concern. Comparing the two `eval_metrics.csv` tables tells you **whether z-attenuation is a training-data property or a preprocessing-pipeline property** for your microscope.

**From scratch** (ignore ANM, random init) — only with a large dataset; a ~20-volume fine-tune from `--init scratch` underfits badly:

```bash
bfs train_labelfree --project-dirs "/path/to/project" --compartment nuclei \
  --fl-source raw --init scratch --model-name lf_nuclei_scratch --gpu-device 0
```

## Training stability & avoiding divergence

The per-epoch line `epoch N/M train_loss=… test_loss=… lr=…` is streamed live — **watch it**.

- **Healthy:** `train_loss` descends smoothly. Plain L1 starts ~0.36 and settles ~0.28.
- **Diverging:** `train_loss` *climbs* as the cosine LR ramps toward its peak. This is the classic edge-aware-loss failure (we saw it climb 0.7→1.8→4+). If it climbs for two epochs, stop and lower the loss weight and/or `--lr-peak`.
- `--grad-clip-norm 1.0` clips the global grad-norm before each step — cheap insurance for any sharp loss. Off by default (plain L1 doesn't need it).
- `--msssim-warmup-epochs N` ramps the SSIM weight 0→target over the first N epochs so it doesn't fight the LR warmup (only relevant to `l1_msssim`). The ramp counts training batches only. The held-out loss is always scored at the target weight, so an epoch inside the warm-up compares with a later one when the checkpoint is selected.

## Sharpen boundaries without retraining: the `out_max_percentile` lever

Before Cellpose, the float prediction is contrast-stretched to uint16: values below the modal noise floor → 0, **values at/above the `out_max_percentile`-th percentile → 65535**. With the default `99`, the brightest **top 1%** of voxels saturate to max — i.e. the nucleus cores flatten and their internal intensity gradient is thrown away. (Confirmed empirically: exactly 1.00% of voxels sit at 65535.)

Because the **boundary** is set by the falloff between the floor and the white-point, raising the white-point keeps more of that gradient:

```bash
# re-run only the seg-eval at a higher white-point (no retraining)
--seg-eval-out-max-percentile 99.5   # only top 0.5% saturate
--seg-eval-out-max-percentile 99.9   # only top 0.1% saturate
```

This is a **free, no-retrain knob** — sweep it on your held-out volumes before reaching for a fancier loss.

**Measured on nuclei** (`n_l1gb_nogate_epoch090`, the [best result](#best-result), re-scored with
`--n-epochs 0` on the same pinned holdout so nothing but the white-point changes; the `n_rescore_p*`
arms on F:):

| `out_max_percentile` | AP@0.5 | AP@0.75 | mAP | mitotic R@0.5 (n=50) |
| --- | --- | --- | --- | --- |
| 95 | 0.7149 | 0.4460 | 0.4553 | 0.320 |
| 97 | 0.7158 | 0.4568 | 0.4590 | 0.340 |
| 98 | 0.7255 | 0.4683 | 0.4635 | 0.340 |
| 99 (default) | 0.7262 | 0.4868 | 0.4682 | 0.340 |
| **99.5** | **0.7286** | **0.4879** | **0.4693** | 0.360 |
| 99.9 | 0.7268 | 0.4847 | 0.4679 | 0.360 |
| 99.99 | 0.7268 | 0.4847 | 0.4679 | 0.360 |

The nuclei optimum is **99.5**, and the curve is flat within ±0.003 mAP from 99 upward — the
opposite of cell, where 97 wins by +7.9% AP@0.75 and everything above it falls. Two things follow.
The white-point is *not* a mitotic lever: mitotic recall is 0.34–0.36 across the whole range, so the
condensed-chromatin peak that the uint16 export clips (a mitotic peak/median of 2.0 on the float
output against 1.5 after the stretch — the real fluorescence sits at 1.5) costs no segmentation.
And the texture scores are what Cellpose and the forest actually see: the RF AUC columns in the
[sweep tables](#mitotic-sweep-2026-09) are taken on the uint16 export,
and re-scoring on the float32 output (`caax_texture_objects_f32.csv`, from
`--seg-eval-save-float32 True`) moves them in *both* directions — `tex_ctrl` 0.849 → 0.884,
`tex_adv_hf` 0.837 → 0.697 — so the clipping is a scoring detail, not a hidden loss. Keep 99.5.

## Outputs

Each run writes to `<output_dir>/training/<model_name>/`:

| File | Purpose |
|---|---|
| `<model_name>_epoch<NNN>.ckpt` | Fine-tuned checkpoint (e.g. `n_finetune_epoch090.ckpt`) — drop into the label-free preprocessing path. The epoch in the name is the **best-test-loss** epoch, not the last one, so the filename alone tells you which weights you have. |
| `config.yaml` | Inference/backbone config saved with the trained checkpoint. |
| `training_set.csv` | Frozen record of the staged train/test split. |
| `eval_metrics.csv` | **Image** regression metrics on the held-out pairs (psnr, pearson, mse, ssim, mae). |
| `accuracy_vs_iou.csv` | **Instance** AP at IoU thresholds 0.5–0.9 (with `--seg-eval`). The real quality signal. |
| `recall_vs_iou_by_class.csv` | Per-phenotype recall at each IoU (with `--seg-eval` and `--predictions-csv`). Read `n_objects` before the recall. |
| `shape_metrics.csv`, `shape_per_object.csv`, `shape_by_class.png` | Elongation recovery and mean symmetric surface distance per population — the metrics the mitotic sweep ranks on. `*_fast.csv` siblings (also `accuracy_vs_iou_fast.csv`, `recall_vs_iou_by_class_fast.csv`, `volumetric_object_eval_fast.csv`) are the same tables rescored on the recipe-matched Cellpose masks (see [Making the mitotic cell visible](#making-the-mitotic-cell-visible-the-2026-09-sweep)). |
| `accuracy_vs_depth_and_cnr.csv`, `z_profile.*` | Accuracy vs depth (µm) and CNR — surfaces z-attenuation failure. |
| `crop_cnr_gate.csv` | Per-STACK gate decisions with each volume's `good_z_fraction` (written whenever `--cnr-gate` runs, including the `--cnr-gate-min-good-fraction 0` dry run). |
| `tile_cnr_gate.csv` | Per-TILE local CNR and keep/reject per crop (written whenever `--tile-cnr-gate` runs, including the report-only `--tile-cnr-min 0` pass). Use it to pick a threshold by RETENTION rather than by the threshold number. |
| `loss_curve.png` + `training_report.md/json` | Train/test loss per epoch, convergence/overfit, oversample stats. |
| `snapshots/` | Periodic epoch checkpoints (`--snapshot-every-n-epochs`) — for inspecting the trajectory. The stamped root checkpoint is already the best-test-loss epoch, so you rarely need to deploy one of these. Note the snapshot cadence rarely lands on the best epoch. A snapshot holds the weights only: to predict with one, put it in a model folder of its own, with no other `.ckpt` file, together with this run's `config.yaml`. |
| `recipe.md` / `recipe.txt` | Generated recipe (resolved request + exact CLI) written *before* training. |
| `predictions/` | Predicted nuclei stacks (`<stem>_pred_<compartment>.tif`, uint16; plus `<stem>_pred_<compartment>_float32.tif` with `--seg-eval-save-float32`, for texture scoring on the unclipped output) and their Cellpose masks, all zlib-compressed. Masks are mostly-zero label runs and shrink ~250x; the uint16 prediction only ~1.6x, so budget roughly 160 MB per held-out stack. |

## Eval and model selection

Rank candidates by **instance** quality first, image metrics second:

0. **Confirm the runs share a holdout** — `diff` the `training_set.csv` files first. If the held-out stems differ, the AP columns are not comparable and no amount of ranking will fix it. See [Pin the holdout](#pin-the-holdout-or-your-sweep-is-uninterpretable).
1. **AP@0.5 and median matched IoU** from `accuracy_vs_iou.csv` / `volumetric_object_eval.csv` — does the predicted-then-segmented nucleus actually overlap the truth? This is what predicts tracking/segmentation success. (Different losses are *not* train-loss-comparable; compare on AP/IoU.)
2. **Pearson** (image) — structural agreement; catches a model that gets brightness right but localization wrong. A collapse here (e.g. 0.78→0.47) means the run degraded — discard it.
3. **PSNR / SSIM** (image) — reconstruction fidelity; tie-breakers.

**Always include the un-fine-tuned `--init` checkpoint as a candidate.** Score it on the same holdout with the same seg-eval settings. It costs one eval pass and it is the only thing that tells you fine-tuning helped at all — in the sweep above, three fine-tuned models scored *below* the base checkpoint on matched volumes, which the table alone would never have revealed.

If a run's holdout is small, sanity-check per-volume: `volumetric_object_eval.csv` grouped by `volume` shows whether an aggregate number is being carried by one easy scene.

For the raw-vs-preprocessed choice: pick the source that wins on AP@0.5 **and** Pearson, and deploy that model against the matching input source.

## Adapting this to your own microscope dataset

1. **Set the channel indices** in `processing_parameters.csv`: `bf_channel_index` (input) and `nuclei_channel_index` (target). Swapping them trains the model backwards.
2. **Set `voxel_z_um`**, the anisotropy (`anisotropy_ratio`, or `seg_anisotropy_override_value` with `seg_anisotropy_override` on) and the Cellpose nuclei weights path in `seg_model_nuc` in the project config — `--seg-eval` reads these for z-centroids, anisotropy and segmentation.
3. **Provide gold masks** under `segmented/<correction>_3d_flows/<scene>/<stem>_cp_masks.tif` if you want instance metrics, oversampling, `l1_boundary`/`l1grad_boundary` (both take their rim weights from the masks), or `--tversky-gate mask`. No masks → image metrics only.
4. **Pin the holdout** with `--holdout-stems` before you run anything you intend to compare.
5. **Get the right base checkpoint** — it outweighs every other choice here: pretraining is worth **3× mAP** and **9.6× AP@0.75**, and from-scratch finds only 48% of the nuclei. Then budget epochs over unique voxels (`--tile-overlap 0`, `--n-epochs 100`) rather than chasing overlap.
6. **Pick the loss:** start `--loss l1`. If boundaries are too loose for tracking and you have gold masks, the measured best for nuclei is `--loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 --tversky-gate mask`. No masks → `--loss l1_grad --grad-weight 0.2 --grad-clip-norm 1.0`.
7. **Run the raw-vs-preprocessed pair** to decide where z-attenuation lives for *your* optics.
8. **Re-score `--seg-eval-out-max-percentile` on your own holdout.** On cell the measured optimum is 97 (+7.9% AP@0.75 vs 99.5) and the curve falls monotonically above it; on nuclei it is 99.5 and the curve is flat from 99 up ([table](#sharpen-boundaries-without-retraining-the-out_max_percentile-lever)). The two compartments disagree, so a new plate needs its own re-score — it is free.
9. **Deploy** the winner (next section), then validate on a fresh scene.
10. **A time-lapse plate** with a labelled position: build the training project from its tracks and fine-tune on it ([the 2026-11 models](#fine-tuning-to-a-time-lapse-plate-the-2026-11-models)).

## Deploy

Point the label-free preprocessing step at the winning checkpoint (set the label-free model path to `<output_dir>/training/<model_name>/<model_name>_epoch<NNN>.ckpt`). The checkpoint embeds its own architecture (`hyper_parameters.backbone`), so it loads **without** the sibling `config.yaml` — you can copy the single `.ckpt` elsewhere and it still works. For an older checkpoint lacking it, the **inference** path derives the architecture from weight shapes (which cannot recover `strides`, so keep the `config.yaml` alongside), while **fine-tuning** from it (`--init <ckpt>`) refuses outright — `read_checkpoint_arch` raises, there is no derivation there. The fine-tuned model predicts nuclei from brightfield exactly like the bundled ANM, feeding straight into segmentation. See [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md) for a downstream label-free segmentation recipe.

## Verification checklist

- [ ] The run reports non-zero staged train/test volumes (autodiscovery found pairs).
- [ ] `train_loss` **descends** over epochs in `training_report.md` (no climbing/divergence).
- [ ] `eval_metrics.csv` Pearson is healthy (≳0.7) — a low Pearson means the run degraded.
- [ ] With `--seg-eval`, `accuracy_vs_iou.csv` AP@0.5 is meaningfully above zero.
- [ ] The chosen `<model_name>_epoch<NNN>.ckpt` loads in the label-free preprocessing path without an architecture mismatch (it should load standalone; a missing-weights error means the architecture does not match those weights).

## Common pitfalls

- **Comparing runs that don't share a holdout** — the most expensive mistake in this doc. A random `--test-split` re-rolls whenever the dataset changes, and the resulting table will confidently rank a *worse* model first. `diff` the `training_set.csv` files. Use `--holdout-stems`.
- **Tuning the loss before the crop budget** — `--tile-overlap 0` vs `0.5` was an 11× difference in crops seen and swamped every loss-function effect we measured. Fix the data path first.
- **Comparing `train_loss` across losses** — `l1`, `l1grad_boundary` and `+dice` have different objectives, so their absolute values are meaningless against each other (0.20 vs 0.30 vs 0.50 in the same sweep). Only the *trajectory within one run* is informative; rank on AP/IoU.
- **Assuming 30 epochs is enough** — the earlier 30-epoch runs were all still improving when they stopped, which is exactly why their loss comparisons were uninterpretable; the 2026-08 arms needed 88–90. Check the last few test-loss values in `training_report.md` before believing a result: still falling means undertrained, while a shallow rise past the minimum means you bracketed it.
- **Reaching for `l1_msssim` first** — it diverges here. Use `l1_grad` (or `l1grad_boundary` with masks) for an edge-aware loss. (See the warning above.)
- **Not watching the per-epoch loss** — edge-aware losses diverge *late*; a run can look fine for 8 epochs then collapse. Watch `train_loss`.
- **Wrong channel indices** — swapped `bf_channel_index`/`nuclei_channel_index` trains the model to predict brightfield from fluorescence.
- **Mixing fluorescence sources** — evaluate each model on the same source (raw/preprocessed) it was trained on.
- **Assuming the checkpoint is the final epoch** — it isn't, and the filename says so: `<model_name>_epoch<NNN>.ckpt` carries the epoch the weights actually came from (the best-test-loss one), so deploy the stamped root checkpoint rather than hand-picking a snapshot. (This holds only when a holdout exists; with no test set there is no best epoch to restore and you do get the last one — the report's `Weights:` line states which case you are in.)
- **Saturated cores ≠ network problem** — the flat-topped nuclei in `predictions/` are the uint16 contrast stretch, not the model; tune `--seg-eval-out-max-percentile`.

## Lessons learned (one-paragraph summary)

Start with `--loss l1`, `roi 64×160×160`, batch 8, cosine LR — the recipe above. The hard ceiling is **boundary conformance** because L1 blurs the brightfield→fluorescence edge that Cellpose then over-segments. On the pinned, converged [2026-08 sweep](#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time) the loss ordering `l1` → `l1grad_boundary` → `+dice` is real but small (**+0.006** mean IoU, ~1% mAP), and the dominant factor is neither the loss nor the crop budget but the **base checkpoint** — 3× mAP and 9.6× AP@0.75 over from-scratch. Stack *diversity* is the next lever: the [knee sits near 16 stacks](#how-many-stacks-do-you-actually-need), and stacks are not substitutable by crops. So the order of operations is: **start from a good checkpoint → acquire ≥16 positions → pin the holdout (`--holdout-stems`) → train past convergence at `--tile-overlap 0` with early stopping → re-score the white point (free, no retrain; nuclei's optimum is 99.5, cell's 97) → then reach for `l1grad_boundary + dice`, expecting ~1%.** Always score the un-fine-tuned `--init` checkpoint on the same holdout as a control.

## Next steps

- Train the membrane/cell predictor with [`labelfree-finetune-cell`](labelfree-finetune-cell.md).
- Compare against the cyto-dl baseline in [`labelfree-finetune-vs-cytodl`](labelfree-finetune-vs-cytodl.md).
- Deploy the winning model in a full label-free pipeline via [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md).
