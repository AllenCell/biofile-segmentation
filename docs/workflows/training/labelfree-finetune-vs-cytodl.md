# Label-Free Fine-Tuning in BFS2 vs. cyto-dl Training

A report on how BFS2's label-free (brightfield → fluorescence) fine-tuning differs from the
upstream **cyto-dl** training that produced the base checkpoints (`acm_v2`, `anm`,
`Nikon_40x_WI_case*`), why the differences matter, and the results on the Nikon 40× water-
immersion H2B dataset. Sources for cyto-dl behavior: `/mnt/c/dev/CytoDL-Mini/CytoDL-Mini`
(`configs/model/segmentation_dynunet_uint8.yaml`, `configs/experiment/train/dynunet_megaseg.yaml`,
`configs/data/segmentation*.yaml`, `cyto_dl/nn/head/base_head.py`).

## 1. Training strategy — BFS2 vs cyto-dl

| | cyto-dl (base-model training) | BFS2 label-free fine-tune (this work) |
|---|---|---|
| Epochs | **700** | **20** |
| Wall time | days (from-scratch, large corpus) | **~2.3 h** (one GPU) |
| Batch size | 32 | 16 |
| Patch sampling | `patch_per_image: 1` random crop, resampled every epoch | **full-coverage tiling** of each stack (every ROI tile, overlap 0) |
| Patch (ROI) size | dataset-set (e.g. 32×128×128) | **fixed by the checkpoint** (64×160×160 for case1) — never changed |
| Optimizer / LR | Adam, `ExponentialLR γ=0.995` (per-epoch) | **AdamW(fused)**, **cosine + linear warmup** (per-step) |
| Loss | per-head configurable (`BaseHead._calculate_loss`); im2im uses MAE | **L1 (MAE)** default (matches cyto-dl), `mse`/`l1_msssim` selectable |
| Precision | AMP | **bf16 autocast** (Blackwell), no GradScaler |
| Augmentation | gamma `[0.9,1.5]` + flips (MONAI, CPU) | flips/rot90 + gamma/noise, **on-GPU**, vectorized |
| Data movement | per-patch host→device via DataLoader | **GPU-resident stack**, tiles sliced on-device; background prefetch |
| Normalization | `NormalizeIntensityd(channel_wise)` | per-volume z-score (input **and** target), identical idea |

**Why fine-tuning converges in 20 epochs, not 700.** cyto-dl trains a generalist base model
from scratch over a large multi-dataset corpus, so it needs hundreds of epochs. BFS2 *fine-tunes*
that base on one project's stacks with **full-coverage tiling** — every epoch the model sees the
*entire* volume (hundreds of ROI tiles/stack), not one random crop. That is orders of magnitude
more gradient signal per epoch, so convergence is reached in ~20 epochs / a couple hours instead
of 700 epochs / days. (The earlier BFS2 trainer drew only 4 random crops/volume and froze them
for all epochs — a regression that made fine-tuning barely move; full tiling fixed it.)

## 2. Why preprocessing the fluorescence target matters (the key scientific point)

The label-free model is an image-to-image regressor: it learns to map brightfield to **whatever
fluorescence target it is shown**. If trained on **raw** fluorescence z-stacks, those targets
carry two confounds:

- **Z-attenuation** — signal falls off with depth (light scattering/absorption), so the same
  nucleus is dimmer deeper in the stack.
- **Pixel/camera noise** — shot noise, camera offset, detector noise.

A model trained on raw FL **learns to reproduce these artifacts** — it predicts a depth-dependent
intensity falloff and a noise floor, because that is what the target taught it. Downstream
segmentation then inherits the z-attenuation (deep nuclei dim → missed) and the noise.

BFS2 trains against the **preprocessed** target (`fl_source=preprocessed`:
black-reference + **z-attenuation correction** + **denoising**, cropped). The targets are clean
and depth-flat, so the model learns the **true nuclei signal and shape**, not the microscope's
attenuation curve or the camera's noise. Concretely:

- The model does **not** bake in z-attenuation → predicted nuclei stay bright with depth, so
  Cellpose finds them deeper (the accuracy-vs-depth curve degrades far more gently — see §4).
- The model does **not** learn the pixel-noise texture → cleaner predictions, fewer spurious
  objects, higher CNR.

This is why BFS2 exposes `fl_source` (`raw` vs `preprocessed`) and emits a **z-profile** and an
**accuracy-vs-z-centroid** curve per run: they are the diagnostic for whether the model absorbed
the attenuation pattern. Training a raw-target model and a preprocessed-target model and comparing
their accuracy-vs-depth curves is the direct test that preprocessing "fixes" the label-free model.

## 3. What BFS2 adds on top of the cyto-dl recipe

- **GPU-resident full-coverage tiling** (sample-efficiency; the convergence win).
- **On-GPU augmentation** (faster than cyto-dl's CPU MONAI transforms; intensity augs applied to
  input only so the regression target stays clean).
- **Cosine LR + warmup** tuned for fine-tuning (modest 2e-4 peak — does not wreck the pretrained
  features), vs cyto-dl's per-epoch ExponentialLR tuned for 700-epoch from-scratch runs.
- **Held-out segmentation eval**: predict → segment with the project's Cellpose model → match vs
  gold masks → **AP vs IoU, accuracy vs depth (µm), accuracy vs CNR** — the same axes used to
  benchmark the fine-tuned Cellpose models, so label-free and Cellpose curves overlay.
- **Reproducible recipe** (`recipe.md`/`recipe.txt`/`run.sh`) written before training.
- *(In progress, see the implementation spec)* per-stack slice/crop accounting, mitotic
  oversampling via the classifier, plateau reporting, periodic model snapshots, optional
  early-stop.

## 4. Results — Nikon 40× WI H2B nuclei (case1 init, preprocessed target)

Init selection swept all four Nikon base models (held-out AP@0.5): case0 0.013, **case1 0.175**,
case2 0.017, case3 0.012 → case1.

Fine-tune (20 epochs, tile/overlap 0, batch 16, L1, cosine→2e-4): test loss 0.412 → 0.281, clean
convergence (no overfit). Regression: **Pearson 0.67→0.81**, PSNR 22.6→24.3, SSIM 0.65→0.70 vs the
prior (broken) fine-tune.

Segmentation accuracy (predict → Cellpose `cpsam_20250926_160202` → vs gold masks):

| | AP@0.5 |
|---|---|
| case1 base (no fine-tune) | 0.175 |
| old case0-init fine-tune (4 random crops, MSE) | 0.088 |
| **case1 tiled-L1 fine-tune — 2-volume held-out** | **0.553** |
| **case1 tiled-L1 fine-tune — full 25-stack dataset** | **0.480** |

Full dataset: 8,266 gold nuclei, **71.7% matched at IoU 0.5**, mean IoU 0.586.

**Accuracy vs depth (z-centroid, µm)** — the preprocessing payoff:
`0.89 (10µm) → 0.84 → 0.81 → 0.75 → 0.68 → 0.62 → 0.55 → 0.51 (84µm) → 0.54 → 0.57`.
A gentle, recoverable falloff rather than a collapse — the model is not reproducing a steep
attenuation curve because the preprocessed target removed it.

**Accuracy vs CNR**: `0.25 (dim) → 0.78 (CNR 8–12)` — contrast-limited at the dim end, as expected.

Context: the real-fluorescence Cellpose model benchmarks ~0.79–0.81 AP@0.5; **0.48–0.55 from
brightfield alone** is a strong label-free result, with the gap expected (predicting FL from BF is
harder than segmenting real FL).
