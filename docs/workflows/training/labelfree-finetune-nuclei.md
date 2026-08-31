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
│   ├── Raw_Crop/                       # --fl-source raw  → cropped-but-otherwise-raw fluorescence
│   │   ├── S0/  S0_C0.tif  S0_C1.tif  …
│   │   └── S1/  …
│   └── BROffsetCorrected_AttenuationCorrected_Denoised_Crop/   # --fl-source preprocessed
│       ├── S0/  …
│       └── S1/  …
└── segmented/                          # gold masks: --seg-eval / oversample / l1(grad)_boundary / tversky-gate
    └── <correction>_3d_flows/<scene>/<stem>_cp_masks.tif
```

- **Input** channel = `bf_channel_index` (brightfield/DIC). **Target** channel = `nuclei_channel_index` (fluorescent nuclei).
- `--fl-source raw` pulls the target from `Raw_Crop/`; `--fl-source preprocessed` pulls it from `BROffsetCorrected_AttenuationCorrected_Denoised_Crop/`. An arbitrary folder name is also accepted.
- Multiple `--project-dirs` are pooled, then split by `--test-split` (`--seed` makes the held-out set deterministic).

## Quick start — the recommended recipe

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
  --augment True --aug-gamma "'0.9,1.5'" --aug-flip True --aug-rot90 True \
  --oversample-fraction 0.3 --predictions-csv /path/to/classifier_predictions/.../predictions.csv \
  --seg-eval True --seg-eval-out-max-percentile 99.5 \   # untested for nuclei; cell's optimum is 97
  --eval-every-n-epochs 2 --early-stop-patience 10 --snapshot-every-n-epochs 10 \
  --cnr-gate True --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.3 --cnr-gate-fl-source raw \
  --holdout-stems "scene_a,scene_b,scene_c" \
  --seed 0 --gpu True --gpu-device 0
```

> ⚠️ **Pass `--aug-gamma "'0.9,1.5'"` with the literal inner quotes.** Python Fire parses a bare `0.9,1.5` into a tuple, which the parser rejects; the inner single-quotes force it to a string.
>
> ⚠️ **`--cnr-gate True … 0.3` is the shipped default, and this page measures it as a small net loss for nuclei.** Against an otherwise identical arm it gave up **AP@0.75 0.034 (−7.4%)** and mAP 0.006, winning only AP@0.5 and mean IoU by ~0.002 (noise) — see [Experiment 3(c)](#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time). It is left on here because the one stack it rejected is a genuinely attenuated volume and the gate is the cheap safety net on an unknown dataset; the lesson is not that attenuation is harmless but that discarding a whole volume to remove its attenuated top is a bad trade. If every stack in your set is known-good, run `--cnr-gate False`, or prefer the per-tile gate.
>
> ⚠️ **`--early-stop-patience` counts *evaluated* epochs, not epochs.** `_should_early_stop` drops the epochs that `--eval-every-n-epochs` skipped before counting, so the real patience in epochs is `patience × eval-every`. With the default `--eval-every-n-epochs 5`, an innocent-looking `--early-stop-patience 12` means **60 epochs** without improvement — early stopping can never fire inside a 60-epoch run, and you get no protection at all. Pick the pair together: `--eval-every-n-epochs 2 --early-stop-patience 10` above stops after 20 epochs of no improvement, with the minimum located to within 2 epochs.

`--oversample-fraction 0.3` boosts rare (e.g. mitotic) tiles using `--predictions-csv`. It needs **both** a phenotype classifier and gold masks on disk; drop both flags if you're missing either — the model still trains, just without the boost.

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

### Experiment 1 — the single-term losses (a cautionary result: don't assume edge-aware wins)

We ran the full sweep on our test microscope (15-epoch fine-tunes, held-out volumes, identical seg-eval) to try to break the boundary-conformance ceiling. **No edge-aware loss beat plain `l1` at AP@0.5:**

| loss / knob | AP@0.5 | AP@0.7 | Pearson | SSIM |
|---|---|---|---|---|
| **`l1` @ out_max 99.0 (baseline)** | **0.429** | 0.162 | 0.776 | 0.651 |
| `l1_grad` (0.2) | 0.395 | 0.154 | 0.778 | 0.646 |
| `l1_grad` (0.4) | 0.415 | 0.166 | 0.783 | 0.652 |
| `l1_boundary` (α=3) | 0.397 | 0.159 | 0.778 | 0.647 |
| `l1_msssim` (0.05 / 0.5) | 0.000 | 0.000 | 0.47 / 0.01 | **diverged** |
| **`l1`, seg-eval @ out_max 99.5** ⭐ | 0.432 | **0.168** | *(same model, no retrain)* | |
| `l1`, seg-eval @ out_max 99.9 | 0.433 | 0.164 | | |

**Takeaways:** (1) `l1_boundary` slightly *hurt*; `l1_msssim` diverged at every weight; `l1_grad(0.4)` was the best edge-aware variant but still below baseline at AP@0.5. (2) The **only** thing that beat the baseline was the free `--seg-eval-out-max-percentile` knob (best AP@0.7, tied-best AP@0.5, zero retraining) — though the 2026-08 cell sweep later found the optimum is **97**, not 99.5, and that raising it above the optimum loses monotonically. (3) **Bottom line for this data: stay on `l1` and re-score the white point** before reaching for an edge-aware loss. Your microscope may differ — but measure before you trust the fancy loss.

<a id="experiment-2-the-combined-loss-sweep-final_loss_sweep-no-batch-norm-training-set"></a>

### Experiment 2 — the combined-loss sweep (`final_loss_sweep`, no-batch-norm training set)

A later sweep tested the **combined** losses that Experiment 1 predates: `l1grad_boundary` (rim-weighted L1+gradient) and `l1grad_boundary + dice`. 30-epoch fine-tunes from `Nikon_40x_WI_case1/nuclei/epoch_590.ckpt`, `--fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop`.

**This sweep produced two findings that disagree unless you read the split carefully. Both are real.**

The runs came in two generations with **different training data and different held-out volumes**:

| | Gen-1 | Gen-2 (`_o0`) |
|---|---|---|
| `--tile-overlap` | 0.5 | 0 |
| train stacks | 15 | 10 |
| `--cnr-gate` | off | on (min 5, good-frac 0.7) |
| **crops seen** | **416k** | **37k** |

**(a) Loss ranking — clean, within Gen-2 (identical split and data, only the loss differs):**

| loss | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | match rate | mean IoU |
|---|---|---|---|---|---|
| `l1` | 0.833 | 0.493 | 0.514 | 89.5% | 0.715 |
| `l1grad_boundary` | 0.802 | 0.502 | 0.510 | 88.6% | 0.724 |
| **`l1grad_boundary` + dice 0.3** ⭐ | **0.838** | **0.541** | **0.530** | **90.5%** | **0.730** |

`l1grad_boundary + dice` wins at **every** IoU threshold and **every** depth quartile. So — unlike Experiment 1's single-term losses — a properly combined edge-aware loss **does** beat plain `l1` for nuclei, by ~+0.015 mean IoU and +5 pts AP@0.75.

**(b) Checkpoint ranking — on the two volumes held out by *both* generations (283 objects):**

| run | R@0.5 | R@0.75 | mean IoU |
|---|---|---|---|
| **Gen-1 `l1`, 416k crops** | **0.908** | **0.721** | **0.729** |
| *base ckpt, not fine-tuned* | 0.887 | 0.693 | 0.723 |
| Gen-2 `l1grad_boundary`+dice, 37k crops | 0.887 | 0.647 | 0.714 |
| Gen-2 `l1grad_boundary`, 37k crops | 0.866 | 0.633 | 0.707 |
| Gen-2 `l1`, 37k crops | 0.876 | 0.604 | 0.699 |

On its own holdout the Gen-2 dice model looks dominant (mAP 0.530 vs 0.485). On **matched** volumes it lands *below the un-fine-tuned base checkpoint*. The Gen-2 holdout had simply swapped a hard volume (mean IoU ≈0.62) for an easy one (≈0.75).

> ⚠️ **The lesson that generalizes:** a model's headline AP is only as meaningful as its holdout. Two runs on different splits are not comparable, no matter how tempting the table looks. Pin the split with `--holdout-stems`.

**(c) Per-class recall — fine-tuning barely moves it for nuclei.** Recall@0.75 over the full 940-object Gen-1 holdout, recomputed after the phenotype-LUT fix below:

| class | n | base ckpt | fine-tuned `l1` | delta |
|---|---|---|---|---|
| interphase | 727 | 0.553 | 0.619 | +0.066 |
| mitotic *(all phases)* | 43 | 0.256 | 0.256 | **+0.000** |
| apoptotic | 68 | 0.000 | 0.015 | +0.015 |
| uncertain | 102 | 0.059 | 0.069 | +0.010 |

The whole gain is on interphase nuclei. Mitotic recall does not budge, and apoptotic nuclei are essentially never recovered at IoU 0.75 — worth knowing before you spend `--oversample-fraction` on a phenotype the model cannot reconstruct at that threshold. Contrast this with [cell](labelfree-finetune-cell.md#what-we-measured-for-cell-final_loss_sweep), where mitotic recall rose 0.014→0.239: nuclei start from a much better base, so there is less to win.

> ⚠️ **Phenotype labels before 2.31.x were joined on the scene NUMBER, which collapses on one-scene-per-file datasets.** `load_object_class_lut` keyed `(S<n>, object_id)`; when every scene in a project is named `S0` — each well its own file — all of them collided and the last row won, leaving **85% of an 8368-row predictions table unreachable** and 57–70% of objects carrying another scene's class. Every `*_by_class` output was affected. The class-blind AP/IoU/Pearson numbers were **not**, and neither was training-side `--oversample-fraction`, which joins on the full `scene_id`. Per-class results from an earlier run can be re-derived without retraining: `volumetric_object_eval.csv` stores the classifier-independent `best_iou`/`matched`/`cnr`/`pearson`, so re-annotating `gt_class` and rebuilding the `*_by_class` tables is a pure offline join.

**Bottom line:** the best *loss* is `l1grad_boundary + dice`; the best *checkpoint we have* is the plain-`l1` one that saw 11× the crops. Those are compatible — data volume dominated the loss choice by a wide margin. The combination (dice loss **at** the Gen-1 crop budget) has not been run yet and is the obvious next experiment.

<a id="experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time"></a>

### Experiment 3 — the 2026-08 sweep (converged, pinned, one flag at a time)

Experiment 2's two generations differed in training data, holdout *and* tile overlap, so its
loss ranking and its checkpoint ranking disagreed and neither was clean. This sweep fixes that:
**one pinned 4-volume / 1025-object holdout shared by every row**, 100 epochs to a real minimum,
`--tile-overlap 0`, and exactly one flag changed at a time. Full parameters in
[Reproducing this](#reproducing-this-the-exact-run-parameters).

**(a) The loss ranking replicates — and is about three times smaller than Experiment 2 reported.**

| loss | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU | Pearson |
|---|---|---|---|---|---|---|
| `l1` | 0.7251 | 0.4585 | 0.4582 | 79.71% | 0.6549 | 0.8362 |
| `l1grad_boundary` | **0.7308** | 0.4543 | **0.4633** | 79.80% | 0.6587 | 0.8396 |
| `l1grad_boundary` + dice 0.3 | 0.7177 | **0.4682** | 0.4629 | **80.29%** | **0.6613** | **0.8411** |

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

| init | AP@0.5 | AP@0.75 | mAP | **detected** | mean IoU | Pearson | best test loss |
|---|---|---|---|---|---|---|---|
| fine-tuned from `epoch_590` | **0.7308** | **0.4543** | **0.4633** | **79.8%** | **0.6587** | 0.8396 | 0.33124 |
| from scratch, same arch | 0.3999 | 0.0474 | 0.1534 | **48.0%** | 0.4556 | 0.7583 | 0.37432 |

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

| `l1grad_boundary` | train stacks | AP@0.5 | AP@0.75 | mAP | mean IoU | Pearson |
|---|---|---|---|---|---|---|
| `--cnr-gate` on (0.30) | 14 | **0.7308** | 0.4543 | 0.4633 | **0.6587** | 0.8396 |
| `--cnr-gate False` | **15** | 0.7286 | **0.4879** | **0.4693** | 0.6578 | **0.8426** |

Gate-off takes AP@0.75 by **+0.034 (+7.4%)**, mAP by +0.006 and Pearson by +0.003; gate-on wins
AP@0.5 and mean IoU by ~0.002, i.e. noise. This is the *cleaner* of the two gate tests — it is a
**one-volume** data difference (15 vs 14), where the cell equivalent confounds the gate with 1.9×
the data. The single stack the 0.30 threshold rejects (`3500008816_B2_3`, `good_z_fraction`
0.2802) was still worth training on.

The conclusion that generalises is not "attenuation is harmless" but **"discarding a whole
volume to remove its attenuated top is a bad trade"** — which is the argument for the per-tile
gate, not against gating. See [Two CNR gates](labelfree-finetune-cell.md#two-cnr-gates-whole-stack-and-per-tile).

## The per-tile CNR gate LOSES for nuclei at `min=4` — and longer training does not fix it

The same flag that gains 15.9% AP@0.75 on cell costs nuclei 16.8%:

| arm | AP@0.5 | AP@0.75 | mAP | mean IoU | crops/epoch | crops @ plateau | best/run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `n_l1gb_nogate` (no gating) ⭐ | **0.7286** | **0.4879** | **0.4693** | **0.6578** | 3,014 | 271,260 | 90/100 |
| `n_l1gb_tilegate_matched` | 0.7217 | 0.4059 | 0.4310 | 0.6254 | 1,578 | 31,560 | 20/191 |
| `n_l1gb_tilegate` | 0.6925 | 0.3434 | 0.4010 | 0.6119 | 1,578 | 44,184 | 28/48 |

At `--tile-cnr-min 4` the gate rejects 1,328 of 2,543 measurable tiles — **~52% retention** against
cell's ~80% — and the resulting model plateaus at epoch 20–28 instead of 90.

**The matched-budget arm did not settle it, and the reason is instructive.** It was given 191 epochs
(191 x 1,578 = 301,398 crops, a 99.999% match on the baseline's TOTAL) with early stopping off. But
its best test loss landed at **epoch 20**, so crops seen *at plateau* were 31,560 — **11.6%** of the
baseline, worse than the un-matched arm. Matching total crops does not match crops-at-plateau when
the gated model has ~half the unique voxels and therefore saturates early; and raising `n_epochs`
also stretches the cosine LR schedule, so the two gated arms differ in two variables, not one.
That is why `_matched` scored *higher* than `_tilegate` (0.4059 vs 0.3434) despite seeing fewer
crops: LR schedule, not budget.

**What this does support:** at ~52% retention the gate removes enough data that the model cannot be
rescued by training longer. **What it does not support:** "the per-tile gate is bad for nuclei" — that
has not been tested at cell-like retention. The open experiment is nuclei at `--tile-cnr-min 2`
(matching cell's retention rather than its threshold number).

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
- `--msssim-warmup-epochs N` ramps the SSIM weight 0→target over the first N epochs so it doesn't fight the LR warmup (only relevant to `l1_msssim`).

## Sharpen boundaries without retraining: the `out_max_percentile` lever

Before Cellpose, the float prediction is contrast-stretched to uint16: values below the modal noise floor → 0, **values at/above the `out_max_percentile`-th percentile → 65535**. With the default `99`, the brightest **top 1%** of voxels saturate to max — i.e. the nucleus cores flatten and their internal intensity gradient is thrown away. (Confirmed empirically: exactly 1.00% of voxels sit at 65535.)

Because the **boundary** is set by the falloff between the floor and the white-point, raising the white-point keeps more of that gradient:

```bash
# re-run only the seg-eval at a higher white-point (no retraining)
--seg-eval-out-max-percentile 99.5   # only top 0.5% saturate
--seg-eval-out-max-percentile 99.9   # only top 0.1% saturate
```

This is a **free, no-retrain knob** — sweep it on your held-out volumes before reaching for a fancier loss.

## Outputs

Each run writes to `<output_dir>/training/<model_name>/`:

| File | Purpose |
|---|---|
| `<model_name>_epoch<NNN>.ckpt` | Fine-tuned checkpoint (e.g. `n_finetune_epoch090.ckpt`) — drop into the label-free preprocessing path. The epoch in the name is the **best-test-loss** epoch, not the last one, so the filename alone tells you which weights you have. |
| `config.yaml` | Inference/backbone config saved with the trained checkpoint. |
| `training_set.csv` | Frozen record of the staged train/test split. |
| `eval_metrics.csv` | **Image** regression metrics on the held-out pairs (psnr, pearson, mse, ssim, mae). |
| `accuracy_vs_iou.csv` | **Instance** AP at IoU thresholds 0.5–0.9 (with `--seg-eval`). The real quality signal. |
| `accuracy_vs_depth_and_cnr.csv`, `z_profile.*` | Accuracy vs depth (µm) and CNR — surfaces z-attenuation failure. |
| `loss_curve.png` + `training_report.md/json` | Train/test loss per epoch, convergence/overfit, oversample stats. |
| `snapshots/` | Periodic epoch checkpoints (`--snapshot-every-n-epochs`) — for inspecting the trajectory. The stamped root checkpoint is already the best-test-loss epoch, so you rarely need to deploy one of these. Note the snapshot cadence rarely lands on the best epoch. |
| `recipe.md` / `recipe.txt` | Generated recipe (resolved request + exact CLI) written *before* training. |
| `predictions/` | Predicted nuclei stacks (uint16; float32 with `--seg-eval-save-float32`) and their Cellpose masks, all zlib-compressed. Masks are mostly-zero label runs and shrink ~250x; the uint16 prediction only ~1.6x, so budget roughly 160 MB per held-out stack. |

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
2. **Set `voxel_z_um`** and the Cellpose `nuclei_model` path in the project config — `--seg-eval` reads these for anisotropy and segmentation.
3. **Provide gold masks** under `segmented/<correction>_3d_flows/<scene>/<stem>_cp_masks.tif` if you want instance metrics, oversampling, `l1_boundary`/`l1grad_boundary` (both take their rim weights from the masks), or `--tversky-gate mask`. No masks → image metrics only.
4. **Pin the holdout** with `--holdout-stems` before you run anything you intend to compare.
5. **Get the right base checkpoint** — it outweighs every other choice here: pretraining is worth **3× mAP** and **9.6× AP@0.75**, and from-scratch finds only 48% of the nuclei. Then budget epochs over unique voxels (`--tile-overlap 0`, `--n-epochs 100`) rather than chasing overlap.
6. **Pick the loss:** start `--loss l1`. If boundaries are too loose for tracking and you have gold masks, the measured best for nuclei is `--loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 --tversky-gate mask`. No masks → `--loss l1_grad --grad-weight 0.2 --grad-clip-norm 1.0`.
7. **Run the raw-vs-preprocessed pair** to decide where z-attenuation lives for *your* optics.
8. **Re-score `--seg-eval-out-max-percentile` on your own holdout.** On cell the measured optimum is 97 (+7.9% AP@0.75 vs 99.5) and the curve falls monotonically above it; that sweep has not been repeated for nuclei, so treat 99.5 here as untested rather than optimal.
9. **Deploy** the winner (next section), then validate on a fresh scene.

## Deploy

Point the label-free preprocessing step at the winning checkpoint (set the label-free model path to `<output_dir>/training/<model_name>/<model_name>_epoch<NNN>.ckpt`). The fine-tuned model predicts nuclei from brightfield exactly like the bundled ANM, feeding straight into segmentation. See [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md) for a downstream label-free segmentation recipe.

## Verification checklist

- [ ] The run reports non-zero staged train/test volumes (autodiscovery found pairs).
- [ ] `train_loss` **descends** over epochs in `training_report.md` (no climbing/divergence).
- [ ] `eval_metrics.csv` Pearson is healthy (≳0.7) — a low Pearson means the run degraded.
- [ ] With `--seg-eval`, `accuracy_vs_iou.csv` AP@0.5 is meaningfully above zero.
- [ ] The chosen `<model_name>_epoch<NNN>.ckpt` loads in the label-free preprocessing path without an architecture mismatch.

## Common pitfalls

- **Comparing runs that don't share a holdout** — the most expensive mistake in this doc. A random `--test-split` re-rolls whenever the dataset changes, and the resulting table will confidently rank a *worse* model first. `diff` the `training_set.csv` files. Use `--holdout-stems`.
- **Tuning the loss before the crop budget** — `--tile-overlap 0` vs `0.5` was an 11× difference in crops seen and swamped every loss-function effect we measured. Fix the data path first.
- **Comparing `train_loss` across losses** — `l1`, `l1grad_boundary` and `+dice` have different objectives, so their absolute values are meaningless against each other (0.20 vs 0.30 vs 0.50 in the same sweep). Only the *trajectory within one run* is informative; rank on AP/IoU.
- **Assuming 30 epochs is enough** — the earlier 30-epoch runs were all still improving when they stopped, which is exactly why their loss comparisons were uninterpretable; the 2026-08 arms needed 88–90. Check the last few test-loss values in `training_report.md` before believing a result: still falling means undertrained, while a shallow rise past the minimum means you bracketed it.
- **Reaching for `l1_msssim` first** — it diverges here. Use `l1_grad` (or `l1grad_boundary` with masks) for an edge-aware loss. (See the warning above.)
- **Not watching the per-epoch loss** — edge-aware losses diverge *late*; a run can look fine for 8 epochs then collapse. Watch `train_loss`.
- **`--aug-gamma 0.9,1.5` unquoted** — Fire turns it into a tuple and the parser rejects it. Use `--aug-gamma "'0.9,1.5'"`.
- **Wrong channel indices** — swapped `bf_channel_index`/`nuclei_channel_index` trains the model to predict brightfield from fluorescence.
- **Mixing fluorescence sources** — evaluate each model on the same source (raw/preprocessed) it was trained on.
- **Assuming the checkpoint is the final epoch** — it isn't, and the filename says so: `<model_name>_epoch<NNN>.ckpt` carries the epoch the weights actually came from (the best-test-loss one), so deploy the stamped root checkpoint rather than hand-picking a snapshot. (This holds only when a holdout exists; with no test set there is no best epoch to restore and you do get the last one — the report's `Weights:` line states which case you are in.)
- **Saturated cores ≠ network problem** — the flat-topped nuclei in `predictions/` are the uint16 contrast stretch, not the model; tune `--seg-eval-out-max-percentile`.

## Lessons learned (one-paragraph summary)

Start with `--loss l1`, `roi 64×160×160`, batch 8, cosine LR — the recipe above. (The earlier sweeps' AP@0.5 ≈ 0.43 / Pearson ≈ 0.78 came from a different dataset and an unpinned split, so do not read them against Experiment 3's numbers below; on its pinned holdout the same starting point scores AP@0.5 ≈ 0.73.) The hard ceiling is **boundary conformance** (median IoU ~0.70) because L1 blurs the brightfield→fluorescence edge that Cellpose then over-segments. The **single-term** edge-aware losses did not break it ([Experiment 1](#experiment-1-the-single-term-losses-a-cautionary-result-dont-assume-edge-aware-wins)): `l1_grad`/`l1_boundary` matched or slightly underperformed `l1`, and `l1_msssim` diverged. The **combined** loss did ([Experiment 2](#experiment-2-the-combined-loss-sweep-final_loss_sweep-no-batch-norm-training-set)): `l1grad_boundary` + `--dice-weight 0.3` (Tversky α 0.3 / β 0.7, mask gate) beat plain `l1` at every IoU threshold and every depth quartile on a matched split. But the same sweep delivered a bigger lesson: **data path beats loss choice**. An 11× difference in crops seen (`--tile-overlap 0` vs `0.5`) outweighed every loss effect, and a re-rolled random split made three fine-tuned models *look* better than a base checkpoint they were actually worse than. [Experiment 3](#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time) then re-ran this converged and pinned, and rescaled two of those conclusions: the loss ordering replicates but is ~3× smaller than Experiment 2 reported (**+0.006** mean IoU, not +0.015), and the dominant factor is neither the loss nor the crop budget but the **base checkpoint** — 3× mAP and 9.6× AP@0.75 over from-scratch. So the practical order of operations is: **start from a good checkpoint → pin the holdout (`--holdout-stems`) → train past convergence at `--tile-overlap 0` with early stopping → re-score the white point (free, no retrain; cell's optimum is 97) → then reach for `l1grad_boundary + dice`, expecting ~1%.** Always score the un-fine-tuned `--init` checkpoint on the same holdout as a control.

## Next steps

- Train the membrane/cell predictor with [`labelfree-finetune-cell`](labelfree-finetune-cell.md).
- Compare against the cyto-dl baseline in [`labelfree-finetune-vs-cytodl`](labelfree-finetune-vs-cytodl.md).
- Deploy the winning model in a full label-free pipeline via [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md).
