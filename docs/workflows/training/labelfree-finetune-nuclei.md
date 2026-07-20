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

This recipe fine-tunes the bundled **Allen Nuclei Model (ANM)** label-free predictor on your own data. The trainer pairs the brightfield channel (model input) with the fluorescent nuclear channel (regression target) from an existing BFS project, fine-tunes the DynUNet backbone, and emits a drop-in `model.ckpt` for the label-free preprocessing path.

It is written to be **exhaustive**: by the end you should be able to take a microscope you've never trained on before, point the trainer at it, pick the right loss, avoid the training-stability traps we hit, and ship a model whose predicted nuclei are tight enough for **tracking and instance segmentation**. For the cell/membrane equivalent, see [`labelfree-finetune-cell`](labelfree-finetune-cell.md).

## The one mental model to hold: this is virtual staining, not segmentation

The label-free model is a **3D image-to-image regression** (DynUNet, 1 input channel → 1 output channel). It predicts a *fluorescence-like intensity image* from brightfield — it does **not** output probabilities or a segmentation. Downstream, **Cellpose segments the predicted fluorescence** to get nuclei instances.

Two consequences that drive every decision below:

1. **The default L1/MSE loss optimizes toward the per-voxel conditional median.** Under the ambiguous brightfield→fluorescence mapping, that renders each nucleus edge as a smooth intensity *ramp* rather than a sharp step. Cellpose follows intensity gradients, so a ramped edge makes its flows overshoot → **masks inflate / boundaries sit outside the true nucleus**. In our experiments, matched-object IoU plateaued around **0.70** (AP@0.5 ≈ 0.42) even with a well-fit model — detection was fine, *boundary conformance* was the ceiling.
2. **The float prediction is contrast-stretched to uint16 before Cellpose.** Where the white-point lands controls how much of the nucleus-core intensity gradient survives (see [Sharpen boundaries without retraining](#sharpen-boundaries-without-retraining-the-out_max_percentile-lever)).

So "make the boundaries tighter" is mostly a question of **edge-aware loss** + **the seg-eval contrast stretch**, not network capacity.

## What this recipe gives you

- A fine-tuned nuclei predictor at `<output_dir>/training/<model_name>/model.ckpt`.
- The exact training config (`config.yaml`), regression metrics (`eval_metrics.csv`), a loss curve, the per-epoch loss table + a frozen copy of the recipe (`recipe.md`/`recipe.txt`).
- With `--seg-eval`, an **instance-level** accuracy report on the held-out volumes (`accuracy_vs_iou.csv`, depth/CNR) — the numbers that actually predict tracking/segmentation quality.
- A head-to-head **raw vs preprocessed** comparison telling you whether z-attenuation is a training-data or a preprocessing-pipeline property for your scope.

## Data requirements (what we learned actually works)

| Question | Practical answer (from our runs) |
|---|---|
| How many volumes? | A valid, baseline-quality model came from **~23 single-timepoint 3D scenes**. Fewer works for a quick test; more (independent scenes/timepoints) mainly helps **recall at depth**, not the boundary ceiling. |
| How many epochs? | **~15** for a fine-tune. Test loss bottomed at ~epoch 15 then **overfit** (rose ~20% by epoch 20). Prefer 15 + the epoch snapshots, or `--early-stop-patience`. |
| Crop size? | `roi 64×160×160` is ample — nuclei are ~50–75 px in XY, so a 160-px tile has plenty of context. Don't shrink it chasing speed. |
| Single vs multi timepoint? | Single timepoint per scene is fine for a first model. Correlated timepoints reduce variance/overfitting but won't fix a systematic edge offset. |
| Gold masks needed? | Only for `--seg-eval` (instance metrics) and for `--oversample-fraction` / `l1_boundary`. The model itself trains from the fluorescence target alone. |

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
└── segmented/                          # gold masks for --seg-eval / oversample / l1_boundary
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
  --loss l1 \
  --n-epochs 15 --batch-size 16 \
  --learning-rate 0.0001 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --patch-sampling tile --tile-overlap 0 --overlap 0.25 --sw-batch-size 4 \
  --augment True --aug-gamma "'0.9,1.5'" --aug-flip True --aug-rot90 True \
  --oversample-fraction 0.3 --predictions-csv /path/to/classifier_predictions/.../predictions.csv \
  --seg-eval True --seg-eval-out-max-percentile 99.0 \
  --snapshot-every-n-epochs 5 \
  --test-split 0.1 --seed 0 --gpu True --gpu-device 0
```

> ⚠️ **Pass `--aug-gamma "'0.9,1.5'"` with the literal inner quotes.** Python Fire parses a bare `0.9,1.5` into a tuple, which the parser rejects; the inner single-quotes force it to a string.

`--oversample-fraction 0.3` boosts rare (e.g. mitotic) tiles using `--predictions-csv`; drop both if you don't have a phenotype classifier — the model still trains, just without the boost.

## Choosing the loss function (read this before anything fancy)

`--loss` is the single most consequential knob, and we learned its trade-offs the hard way. Summary first, then the why:

| `--loss` | What it does | Stability | When to use |
|---|---|---|---|
| **`l1`** (default) | MAE; matches the cyto-dl convention | **Rock solid** | Always start here. Reproduces baseline quality. |
| `mse` | Mean squared error | Solid | Rarely better than L1 for this task. |
| **`l1_grad`** | `L1 + grad_weight·\|∇pred − ∇target\|` (z/y/x finite diffs) | **Stable** | The recommended **edge-aware** option — sharpens edges via gradients with none of the SSIM fragility. Start `--grad-weight 0.2`, sweep up to ~0.4. Pair with `--grad-clip-norm 1.0`. |
| **`l1_boundary`** | `Σ(w·\|pred−target\|)/Σ(w)`, `w` heavy on nucleus rims, derived from the FL **instance masks** | **Stable** | Edge-aware via the gold masks (no SSIM). Needs gold masks on disk. `--boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0`. |
| `l1_msssim` | `L1 + msssim_weight·(1 − SSIM)` | **Unstable — caution** | Only with a *tiny* weight (≤0.05), a low LR, and weight warmup. See the warning below. |

### What we actually measured (a cautionary result — don't assume edge-aware wins)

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

**Takeaways:** (1) `l1_boundary` slightly *hurt*; `l1_msssim` diverged at every weight; `l1_grad(0.4)` was the best edge-aware variant but still below baseline at AP@0.5. (2) The **only** thing that beat the baseline was the free [`--seg-eval-out-max-percentile 99.5`](#sharpen-boundaries-without-retraining-the-out_max_percentile-lever) knob (best AP@0.7, tied-best AP@0.5, zero retraining). (3) **Bottom line for this data: stay on `l1` and set `out_max_percentile = 99.5`** before reaching for an edge-aware loss. Your microscope may differ — but measure before you trust the fancy loss.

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
| `model.ckpt` | Fine-tuned checkpoint — drop into the label-free preprocessing path. |
| `config.yaml` | Inference/backbone config saved with the trained checkpoint. |
| `training_set.csv` | Frozen record of the staged train/test split. |
| `eval_metrics.csv` | **Image** regression metrics on the held-out pairs (psnr, pearson, mse, ssim, mae). |
| `accuracy_vs_iou.csv` | **Instance** AP at IoU thresholds 0.5–0.9 (with `--seg-eval`). The real quality signal. |
| `accuracy_vs_depth_and_cnr.csv`, `z_profile.*` | Accuracy vs depth (µm) and CNR — surfaces z-attenuation failure. |
| `loss_curve.png` + `training_report.md/json` | Train/test loss per epoch, convergence/overfit, oversample stats. |
| `snapshots/` | Periodic epoch checkpoints (`--snapshot-every-n-epochs`) — deploy an earlier one if the final epoch overfit. |
| `recipe.md` / `recipe.txt` | Generated recipe (resolved request + exact CLI) written *before* training. |
| `predictions/` | Predicted nuclei stacks (uint16; float32 with `--seg-eval-save-float32`). |

## Eval and model selection

Rank candidates by **instance** quality first, image metrics second:

1. **AP@0.5 and median matched IoU** from `accuracy_vs_iou.csv` / `volumetric_object_eval.csv` — does the predicted-then-segmented nucleus actually overlap the truth? This is what predicts tracking/segmentation success. (Different losses are *not* train-loss-comparable; compare on AP/IoU.)
2. **Pearson** (image) — structural agreement; catches a model that gets brightness right but localization wrong. A collapse here (e.g. 0.78→0.47) means the run degraded — discard it.
3. **PSNR / SSIM** (image) — reconstruction fidelity; tie-breakers.

For the raw-vs-preprocessed choice: pick the source that wins on AP@0.5 **and** Pearson, and deploy that model against the matching input source.

## Adapting this to your own microscope dataset

1. **Set the channel indices** in `processing_parameters.csv`: `bf_channel_index` (input) and `nuclei_channel_index` (target). Swapping them trains the model backwards.
2. **Set `voxel_z_um`** and the Cellpose `nuclei_model` path in the project config — `--seg-eval` reads these for anisotropy and segmentation.
3. **Provide gold masks** under `segmented/<correction>_3d_flows/<scene>/<stem>_cp_masks.tif` if you want instance metrics, oversampling, or `l1_boundary`. No masks → image metrics only.
4. **Pick the loss:** start `--loss l1`; if boundaries are too loose for tracking, try `--loss l1_grad --grad-weight 0.2 --grad-clip-norm 1.0`.
5. **Run the raw-vs-preprocessed pair** to decide where z-attenuation lives for *your* optics.
6. **Sweep `--seg-eval-out-max-percentile`** (99 / 99.5 / 99.9) on the held-out volumes — often the cheapest boundary win.
7. **Deploy** the winner (next section), then validate on a fresh scene.

## Deploy

Point the label-free preprocessing step at the winning checkpoint (set the label-free model path to `<output_dir>/training/<model_name>/model.ckpt`). The fine-tuned model predicts nuclei from brightfield exactly like the bundled ANM, feeding straight into segmentation. See [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md) for a downstream label-free segmentation recipe.

## Verification checklist

- [ ] The run reports non-zero staged train/test volumes (autodiscovery found pairs).
- [ ] `train_loss` **descends** over epochs in `training_report.md` (no climbing/divergence).
- [ ] `eval_metrics.csv` Pearson is healthy (≳0.7) — a low Pearson means the run degraded.
- [ ] With `--seg-eval`, `accuracy_vs_iou.csv` AP@0.5 is meaningfully above zero.
- [ ] The chosen `model.ckpt` loads in the label-free preprocessing path without an architecture mismatch.

## Common pitfalls

- **Reaching for `l1_msssim` first** — it diverges here. Use `l1_grad` for an edge-aware loss. (See the warning above.)
- **Not watching the per-epoch loss** — edge-aware losses diverge *late*; a run can look fine for 8 epochs then collapse. Watch `train_loss`.
- **`--aug-gamma 0.9,1.5` unquoted** — Fire turns it into a tuple and the parser rejects it. Use `--aug-gamma "'0.9,1.5'"`.
- **Wrong channel indices** — swapped `bf_channel_index`/`nuclei_channel_index` trains the model to predict brightfield from fluorescence.
- **Mixing fluorescence sources** — evaluate each model on the same source (raw/preprocessed) it was trained on.
- **Deploying the final epoch blindly** — if test loss bottomed earlier, deploy that snapshot instead.
- **Saturated cores ≠ network problem** — the flat-topped nuclei in `predictions/` are the uint16 contrast stretch, not the model; tune `--seg-eval-out-max-percentile`.

## Lessons learned (one-paragraph summary)

Start with `--loss l1`, 15 epochs, `roi 64×160×160`, batch 16, cosine LR; it reproduces baseline quality (AP@0.5 ≈ 0.43, Pearson ≈ 0.78). The hard ceiling is **boundary conformance** (median IoU ~0.70) because L1 blurs the brightfield→fluorescence edge that Cellpose then over-segments. We tried to break it and — on our test microscope — **the edge-aware losses did not win**: `l1_grad`/`l1_boundary` matched or slightly underperformed `l1` at AP@0.5, and `l1_msssim` diverged ([see the measured table](#what-we-actually-measured-a-cautionary-result--dont-assume-edge-aware-wins)). The one cheap win was the **white-point lever**: `--seg-eval-out-max-percentile 99.5` (free, no retrain) gave the best AP@0.7. So the practical recipe is: **`l1` + `out_max_percentile 99.5`**, deploy the non-overfit epoch snapshot, and watch the live per-epoch `train_loss` for divergence. Reach for an edge-aware loss only if *your* data shows it helps — measure first.

## Next steps

- Train the membrane/cell predictor with [`labelfree-finetune-cell`](labelfree-finetune-cell.md).
- Compare against the cyto-dl baseline in [`labelfree-finetune-vs-cytodl`](labelfree-finetune-vs-cytodl.md).
- Deploy the winning model in a full label-free pipeline via [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md).
