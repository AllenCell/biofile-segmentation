# Spec: High-Performance Tiled Label-Free Fine-Tuning

Implementation spec for the next PR on `feat/labelfree-training-cli`. Drives a parallel
implementation workflow. Goal: replace the static 4-random-patch pool with **GPU-resident,
full-coverage z-stack tiling** + performant on-GPU augmentation + a step-based LR schedule +
an L1 default loss, so fine-tuning converges in far fewer epochs without a CPU→GPU bottleneck.

## Background (why)
- Today `finetune_labelfree` (`bfs2/training/labelfree_trainer.py`) builds a patch pool **once**
  before the epoch loop (`_extract_patches`, lines ~332-350): `patches_per_volume=4` random crops
  per volume, frozen for all epochs. With `batch_size=1` this trains on <1% of each stack, repeated
  identically every epoch — the confirmed reason 200-epoch fine-tuning barely moved AP.
- Stacks are FEW but large → the tile pool per stack is LARGE. Tiling each stack to full coverage
  and training on batches of its tiles is far more sample-efficient.
- cyto-dl (`/mnt/c/dev/CytoDL-Mini/CytoDL-Mini`) trains DynUNet with batch 32, per-epoch resampling,
  gamma/flip augmentation, Adam+ExponentialLR — confirming batch=1/no-aug/no-schedule is the problem.
- Patch ROI size (Z,Y,X) is FIXED by the base checkpoint (`resolve_roi_size`) — DO NOT change it.

## Design (data flow)
Per epoch, shuffle stack order. For each stack:
1. **One** host→device transfer: load TIFF → z-score → tensor → `pin_memory().to(dev, non_blocking=True)`.
   The whole stack stays GPU-resident (a 226×1035×926 fp16 stack ≈ 0.4 GB; ≤2 resident at a time).
2. Compute integer tile-start coords via the shared `tile_starts(shape, roi, overlap)`. Shuffle them.
3. Iterate coords in batches of `batch_size` → slice tiles **directly from the GPU tensor** (zero
   per-patch host→device copies — the key performance win) → stack to `(B,1,Z,Y,X)`.
4. Apply on-GPU augmentation to the batch.
5. Forward/backward under AMP (bf16 on Blackwell; no GradScaler needed for bf16).
6. `del` the stack before the next.

**Prefetch:** a background thread loads the *next* stack's TIFFs into pinned host memory while the
GPU trains on the current stack, hiding disk latency (the only remaining per-stack cost).

**Memory bound:** ≤2 GPU-resident stacks + `B` tiles of activations. Log `max_memory_allocated`/epoch.

## Work items (disjoint files — implementable in parallel)

### WI-1 — Shared tiling coordinates  (`bfs2/preprocessing/label_free_prediction.py`)
Factor the existing per-dim start logic out of `_sliding_window_inference` (~lines 560-581) into a
pure, importable helper. NO behavior change to inference (rebuild its slices from this helper).
```python
def tile_starts(spatial_shape: tuple[int, ...], roi: tuple[int, ...], overlap: float) -> list[tuple[int, ...]]:
    """Deterministic per-dim tile start coords covering the volume (same step/end-cover rule as
    sliding-window inference). step = max(1, int(r*(1-overlap))); always appends max(0, d-r) so the
    far edge is covered. Returns the itertools.product of per-dim starts."""
```
Tests (`@pytest.mark.unit`): full coverage (every voxel in ≥1 tile), overlap step spacing,
dim-smaller-than-roi → single 0 start.

### WI-2 — On-GPU augmentation  (NEW `bfs2/training/labelfree_augment.py`)
Vectorized torch ops on a `(B,1,Z,Y,X)` tensor. Spatial augs apply IDENTICALLY to input+target;
intensity augs apply to INPUT ONLY (target is the clean GT). Deterministic via a passed
`torch.Generator`.
```python
def augment_batch(x: Tensor, y: Tensor, *, gen: torch.Generator, flip: bool = True,
                  rot90: bool = True, gamma: tuple[float, float] | None = (0.9, 1.5),
                  noise_std: float = 0.0, intensity_shift: float = 0.0) -> tuple[Tensor, Tensor]:
    """Random flips (torch.flip over Z/Y/X) + in-plane rot90 (torch.rot90 on Y,X) applied to BOTH
    x and y; gamma / gaussian-noise / intensity-shift applied to x ONLY. All on-device, no host copy."""
```
Gamma on z-scored (signed) data: apply as sign-preserving `sign(x)*|x|**g` or shift-to-positive
before exponent — document the choice. Tests (`@pytest.mark.unit`, CPU tensors, fixed Generator):
shapes preserved; flips applied to both; intensity aug leaves `y` unchanged; identity when all off.

### WI-3 — Request fields + CLI + recipe  (`bfs2/types/requests.py`, `bfs2/cli.py`, `bfs2/training/labelfree_recipe.py`)
Add to `LabelFreeTrainingRequest` (validate in `__post_init__`):
```python
patch_sampling: Literal["tile", "random"] = "tile"     # "random" preserves legacy per-epoch resample
tile_overlap: float = 0.5                               # 0 <= x < 1
gpu_resident_stacks: bool = True                        # keep whole stack on GPU, slice tiles there
prefetch: bool = True                                   # background-load next stack
augment: bool = True
aug_gamma: tuple[float, float] | None = (0.9, 1.5)
aug_flip: bool = True
aug_rot90: bool = True
aug_noise_std: float = 0.0
lr_schedule: Literal["cosine", "plateau", "constant", "exponential"] = "cosine"
warmup_frac: float = 0.04                               # fraction of total steps (cosine warmup)
lr_peak: float = 2e-4                                   # cosine/exponential peak; constant uses learning_rate
min_lr_ratio: float = 0.005                             # cosine floor = lr_peak*min_lr_ratio
exponential_gamma: float = 0.995                        # cyto-dl style, per-epoch (when schedule="exponential")
grad_accum_steps: int = 1
```
Change `loss` default: `loss: Literal["l1", "mse", "l1_msssim"] = "l1"` (was "mse"; L1/MAE matches
cyto-dl label-free convention). Wire ALL new fields through `train_labelfree` (+`train_labelfree_select`)
CLI params + request build + docstrings, and emit them in `build_train_labelfree_command`
(`labelfree_recipe.py`) so runs stay reproducible. Tests: request validation (bad overlap, bad
warmup_frac, schedule enum), recipe command contains the new flags.

### WI-4 — Trainer rewrite  (`bfs2/training/labelfree_trainer.py`)  [integration; depends on WI-1/2/3]
Replace the static-pool path with the GPU-resident tiled loop above. Concrete pieces:
- `_stack_to_device(path, device) -> Tensor`: load → `zscore` → `(1,Z,Y,X)` → bf16/fp32 → pinned →
  non_blocking transfer. Free host array.
- `_iter_stack_tiles(stack_t, roi, overlap, batch_size, gen)`: `tile_starts` → shuffle → yield
  `(B,1,Z,Y,X)` GPU slices (contiguous via `.clone()` only when needed for augmentation in-place).
- `_StackPrefetcher`: a small double-buffer (thread + queue, depth 1) that reads the next stack's
  TIFFs to pinned host memory while the current trains; `prefetch=False` disables it.
- Build loss via `_build_loss(request)` (l1 → `nn.L1Loss`; mse → `nn.MSELoss`; l1_msssim → L1 +
  0.1·(1-MS_SSIM), MS-SSIM from monai if available else fall back to L1 with a warning).
- Build LR scheduler via `_build_scheduler(optimizer, request, steps_per_epoch, n_epochs)` stepped
  **per optimizer step** for cosine (LinearLR warmup → CosineAnnealingLR), **per epoch** for
  exponential/plateau; constant = no scheduler. Use `AdamW(..., fused=True)` when on CUDA.
- AMP: prefer bf16 autocast on CUDA (no GradScaler); keep fp16+GradScaler path if bf16 unsupported.
- Grad accumulation honoring `grad_accum_steps` (scale loss, step every N, flush trailing partial).
- `del` tiles/stack each step/stack; `torch.cuda.reset_peak_memory_stats` at epoch start, log
  `max_memory_allocated()/2**30` + current LR on the epoch line; `empty_cache()` at most once/epoch.
- `patch_sampling="random"` keeps a (now per-epoch resampled) random-crop path for A/B comparison.
- Keep `finetune_labelfree`'s return contract (`LFTrainOutcome`) and the existing eval call unchanged.
GPU loop stays `# pragma: no cover`; extract any pure helpers (loss/scheduler factories, batch
chunking of coords) and unit-test those on CPU.

### WI-5 — Verify
`ruff check bfs2/`, `mypy` on changed modules, and `pytest -m "not slow and not gpu" tests/training tests/test_cli*` must pass. Report results.

## Conventions (hard requirements)
- Typed `LabelFreeTrainingRequest` dataclass for all new params (no dicts); validate in `__post_init__`.
- Torch model/array code stays raw-torch (the `xp = get_array_module()` rule is for the cupy/numpy
  backend, not torch); match the file's existing direct-numpy host ops.
- LF line endings only. Every NEW pure function gets a `@pytest.mark.unit` test (Codecov gate).
- Explicit GPU memory release (`del` graph tensors; bounded resident stacks). torch caching allocator —
  do NOT call cupy `free_all_blocks` in this torch-only path.
- No over-engineering, no backwards-compat shims; `patch_sampling="random"` is the only legacy path.

## Recommended defaults for the next run
`patch_sampling=tile`, `tile_overlap=0.5`, `batch_size=8` (raise toward VRAM; `grad_accum_steps` if
OOM), `augment=true` (gamma 0.9-1.5, flip, rot90), `loss=l1`, `lr_schedule=cosine`, `lr_peak=2e-4`,
`warmup_frac=0.04`, `min_lr_ratio=0.005`, `n_epochs` likely far below 200. Init from the
best-AP base model from the Nikon eval sweep (case1 leading at AP@0.5≈0.175; pending case2/case3).
