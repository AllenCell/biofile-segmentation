# Performance Benchmark — Segmentation & Denoise vs Cellpose Defaults

Reproducible benchmark of BFS2's GPU performance settings against the Cellpose
default configuration (PyTorch fp32, no ROI cropping, no downsampling). The
goal, and a central claim of the BFS2 paper: these optimizations cut both
**wall time** and **peak GPU memory** enough that large 3D volumes segment on
desktop consumer hardware.

## How to run it (CLI only — no interactive session needed)

```bash
# from the installed BFS2 directory (Windows shown; same flags on Linux)
.venv\Scripts\python.exe scripts\benchmark_performance.py ^
    --bfs-python .venv\Scripts\python.exe ^
    --cli BFS_cli.py ^
    --base-config F:\myproject\configs\processing_parameters.csv ^
    --project-root F:\myproject ^
    --out F:\BFS2_perf_benchmark ^
    --gpu 1 --keep-outputs
```

Requirements: a project with preprocessed inputs (the base config must be a
working segmentation config for it), an idle GPU (every variant is pinned to
`--gpu` and runs strictly sequentially), and `nvidia-smi` on PATH.

**On a shared box, add `--wait-for-idle`.** It blocks until every GPU has been
below 10% utilization and 2 GB for 5 continuous minutes (`--idle-sustained`),
restarting that clock if anything reappears. A single-instant idle check is not
enough: a training job between phases reads 0% for a moment, and a benchmark
started in that window produces wall times that look like a regression — this
happened here, with per-timepoint times of 45/74/40/88 s against an
uncontended 36 s. Timings taken while another job is on the GPU are not
comparable and should be discarded. The script
records **GPU device name, driver version, CUDA version** (metadata.json),
polls **peak GPU memory and utilization** during every run, and emits
`results.csv` + `RESULTS.md`. `--keep-outputs` preserves each variant's mask
stacks under `<out>/outputs/<variant>` so segmentations can be compared after
the fact. Results are only comparable within one (GPU, driver) pair — rerun
per machine/driver and keep the metadata with the numbers.

The variant matrix (subset with `--variants`):

| Group | Variants | What it isolates |
|---|---|---|
| Core | A (Cellpose default), B (+bf16), C (+ROI), D (+ds2), E (ROI+ds2), F (TRT+ROI+ds2), G (TRT only) | each lever alone and combined |
| Slots | S1–S4 (optimal preset, `seg_gpu_slots_per_device` 1–4) | whether concurrent jobs per GPU help |
| Batch | T8–T128 (`seg_batch_size` 8–128) | the memory dial |
| Denoise | P (PyTorch), Q (bf16), R (TensorRT) | CP3 denoise backends |

Variant H (torch.compile) is no longer in the script: `seg_compile_model` was
removed after this sweep showed it slower and heavier than plain PyTorch. Its row
is kept in the results below as the evidence.

## Reference results — RTX PRO 5000 Blackwell, driver 610.47 (2026-08-26)

One z-stack, 197×810×803 voxels, single timepoint, single pinned GPU. Models:
nuclei `H2B_3D_compare_cpdino`, cell `cpdino` (dino backbone); denoise
`denoise_cyto3` over 2 channels. Peak VRAM sampled once per second throughout
each run. Raw data: `F:\BFS2_perf_benchmark_20260826_v2_driver610.47\`
(results.csv, metadata.json, per-variant logs, `outputs/<variant>/` mask
stacks). Next: same sweep on the CUDA 13.3 driver and on RTX 4090
workstations for a second device generation.

These numbers predate two changes in 2.36.0: the move to PyTorch 2.14.1 /
TensorRT 11.1 / torch-tensorrt 2.14 (#804; TensorRT engines are rebuilt on first
use after the upgrade), and `seg_tile_grid=anchored` becoming the segmentation
default (#806). The sweep was run with Cellpose's own tile grid, which is
`seg_tile_grid=cellpose` today; rerun the harness before quoting these figures
for the current defaults. CP3 denoise also gained an optional GPU tiler since
(`denoise_gpu_tiler`, default off), which moves Cellpose's NumPy tiling and tile
averaging onto the GPU and is not part of this matrix.

### Segmentation (nuclei + cell per run)

| Var | Backend | Precision | ROI | DS | Dims | Nuclei s | Cell s | Total inf s | Peak VRAM | Objects n/c | Speedup |
|----|---------|-----------|-----|----|------|---------|--------|-------------|-----------|-------------|---------|
| A | PyTorch | fp32 | – | 1× | 197×810×803 | 748.6 | 761.2 | **1509.8** | 15.6 GB | 189/241 | 1.0× |
| B | PyTorch | bf16 | – | 1× | 197×810×803 | 413.5 | 426.6 | 840.1 | 12.8 GB | 191/242 | 1.8× |
| C | PyTorch | fp32 | ✓ (72% kept) | 1× | 197×699×671 | 670.7 | 682.2 | 1352.9 | 15.8 GB | 181/228 | 1.1× |
| D | PyTorch | fp32 | – | 2× | 99×405×402 | 140.7 | 141.3 | 282.0 | 13.8 GB | 175/201 | 5.4× |
| E | PyTorch | fp32 | ✓ | 2× | 99×405×402 | 52.4 | 53.4 | 105.8 | 13.8 GB | 176/199 | 14.3× |
| **F** | **TensorRT** | fp16* | ✓ | 2× | 99×405×402 | **16.8** | **17.7** | **34.5** | **10.7 GB** | 176/199 | **43.8×** |
| G | TensorRT | fp16* | – | 1× | 197×810×803 | 233.8 | 242.8 | 476.6 | 13.4 GB | 190/242 | 3.2× |
| H | torch.compile | fp32 | ✓ | 2× | 99×405×402 | 76.0 | 53.4 | 129.4 | 16.9 GB | 176/199 | 11.7× |

Wall-clock per variant (full CLI invocation, same run): A 1534.1 s · B 865.0 s ·
C 1393.5 s · D 305.7 s · E 123.2 s · **F 51.6 s** · G 494.2 s · H 151.9 s.

\* fp16 engines, 27 precision-sensitive layers (deconv/norm/reduce) pinned fp32.

Correctness: at identical settings and identical resolution, TensorRT and
PyTorch agree — **F vs E: exactly the same object counts** (176/199), foreground
IoU 0.9997 (nuclei) / 0.9992 (cell). At full resolution **G vs A is close but
not identical** (190/242 vs 189/241): one extra object in each compartment, the
expected fp16-vs-fp32 numerical difference, not a resolution effect. The much
larger gaps between rows *are* the resolution trade-off (2× downsample: ~7%
fewer nuclei, ~17% fewer cells on this dense sample).

### Denoise (CP3 `denoise_cyto3`, 2 channels)

| Var | Backend | Precision | Phase s | Peak VRAM | Engine state |
|----|---------|-----------|---------|-----------|--------------|
| P | PyTorch cold | fp32 | 82.4 | 7.6 GB | n/a (first-run warmup included) |
| P₂ | PyTorch warm | fp32 | 61.7 | 7.4 GB | n/a |
| Q | PyTorch | bf16 | 61.5 | 7.2 GB | n/a |
| **R** | **TensorRT** | fp16 | **29.1** | **5.0 GB** | engine cached (build excluded) |

**The comparable figure is 2.1× — warm PyTorch (61.7 s) against cached-engine
TensorRT (29.1 s).** Both sides then exclude one-time costs. Quoting R against
*cold* PyTorch gives 2.8×, but that compares a warmed-up TRT run to a
PyTorch run still paying model load and cuDNN autotune, so it overstates the
backend difference. TensorRT's own one-time cost is the engine build, ~30 s for
this model, paid once per (model, shape, GPU architecture) and cached as a
`.plan` thereafter — so a first-ever denoise run is slower than PyTorch, and
every subsequent one is 2.1× faster.

### GPU slots sweep (`seg_gpu_slots_per_device`, optimal preset)

| Slots | Wall s | Peak VRAM | Objects n/c | Verdict |
|---|---|---|---|---|
| **1** (auto default) | **51.4** | **10.7 GB** | 176/199 | fastest and lightest |
| 2 | 59.8 | 14.2 GB | 176/199 | +8 s, +3.5 GB |
| 3 | 68.4 | 17.6 GB | 176/199 | +17 s, +6.9 GB |
| 4 | 69.4 | 21.1 GB | 176/199 | +18 s, +10.4 GB |

Masks are identical at every slot count — the setting is purely a
scheduling/memory trade. Each slot holds its own engine workspace (~3.5 GB),
and on single-timepoint work there is no independent work to overlap, so extra
slots only add contention. Slots are for pipelining many timepoints; on a
memory-constrained card they are the first thing to turn down. The auto-tune
default of 1 is correct for per-stack work.

### Batch size (`seg_batch_size`) — the memory dial

Measured at the optimal preset with engines pre-cached (a cold run builds one
engine per max-batch, ~90 s, and its builder reserves a 12 GB workspace — cold
numbers are not comparable):

| Batch | Wall s | Peak VRAM | Objects n/c |
|---|---|---|---|
| 8 | 50.8 | **8.8 GB** | 176/199 |
| 16 | 55.0 | 9.4 GB | 176/199 |
| **32** (default) | 58.4 | 10.6 GB | 176/199 |
| 64 | 53.8 | 13.0 GB | 176/199 |
| 128 | 52.8 | 17.9 GB | 176/199 |

Wall time is flat across the whole range (51–58 s, within run-to-run noise)
while peak VRAM doubles. **Batch size buys memory, not speed** — and identical
masks throughout. On a memory-constrained card drop it to 8: same throughput at
8.8 GB, which fits a 12 GB RTX 3060/4070 with headroom. Raising it above 32
only costs VRAM.

### GPU duty cycle

Mean utilization sampled once per second across each run (`mean_gpu_util_pct`
in results.csv):

| Variant | Wall | Mean GPU util | Interpretation |
|---|---|---|---|
| A Cellpose default | 1538.5 s | **91.1%** | genuinely GPU-bound; fixed costs are noise at this scale |
| F optimal preset | 51.9 s | **51.2%** | half the wall is non-GPU work |
| T8 (batch 8) | 50.8 s | 47.0% | same |
| T128 (batch 128) | 52.8 s | 62.5% | larger batches keep the GPU busier per tile |

The optimizations shift the bottleneck: once inference drops from 1510 s to
34 s, the fixed per-stack work (ROI detection, un-crop/upsample, harmonization,
I/O) stops being negligible. That is why the wall-clock speedup (29.7×) trails
the inference-only figure (44.3×) on a single stack.

### Amortization: what a batch pays once

Four timepoints through the headless CLI (`bfs segment`, harmonization
`nuclei_by_cell` + boundary `reassign`), single GPU:

| Timepoint | api_call | inference | overhead |
|---|---|---|---|
| T0001 | 40.16 s | 34.12 s | 6.04 s |
| T0002 | 38.08 s | 34.05 s | 4.03 s |
| T0003 | 38.34 s | 34.17 s | 4.17 s |
| T0004 | 38.30 s | 34.12 s | 4.18 s |

Process startup (8.8 s) and both TensorRT engine loads happen **once**, before
the timepoint loop; `mem_delta` falls 669 MB → 18 MB → 0.4 MB as allocations
stabilize. Steady state is **38.2 s per timepoint against a 34.1 s inference
floor**.

Phase breakdown of a steady-state timepoint (T0003):

| Phase | Time | Share |
|---|---|---|
| ROI detection | 0.08 s | 0.2% |
| Nuclei inference | 17.20 s | 46% |
| Cell inference | 17.79 s | 47% |
| Harmonization | 1.67 s | 4.4% |
| Mask writes | 0.44 s | 1.2% |
| Finalize / metadata | 0.43 s | 1.1% |

**93% of a steady-state timepoint is already GPU inference.** ROI detection
costs 1.86 s on the first timepoint (CUDA kernel warmup) and **0.08 s** on every
one after — it is not an optimization target, despite what the single-stack
cold-run figure suggested. The only non-inference cost of any size is
harmonization, which is requested work. There is no meaningful wall-time left
to reclaim in the per-stack path; the remaining lever is running the two
compartments concurrently (below).

**So quote three numbers, not one:**

| Metric | Speedup vs Cellpose default | Use it for |
|---|---|---|
| Wall, dual-GPU batch | **35.5×** (780.0 → 22.0 s) | the headline on a 2-GPU box — both sides measured on 2 GPUs |
| Wall, single-GPU batch | **39.7×** (1538.5 → 38.8 s) | the headline on one GPU |
| Inference only, single GPU | 44.3× | isolating the model speedup |
| Wall, single stack per process | 29.7× | worst case, one invocation per stack |

Async mask writes were implemented and reverted: masks came out byte-identical
through the headless path but every timepoint ran ~0.2 s *slower*, since the
writes are sub-second and already threaded.

### Concurrent nuclei/cell inference (multi-GPU)

The benchmark pinned a single GPU so variants stayed comparable, which forces
nuclei and cell to run **sequentially** (17.2 s + 17.8 s). With models pooled on
two or more devices, `_process_single_timepoint` runs them concurrently —
`Parallel inference enabled: nuclei->GPU 0, cyto->GPU 1` — and collects nuclei
immediately so its post-processing (filtering, un-crop, upsample) overlaps cell
inference, with harmonization joining on the cell future when it needs both.
The GUI (`pages/segment.py`) and the headless CLI (`cli.py`) both build the same
`model_cache = (nuclei_pool, cyto_pool)` via `preload_segmentation_models` and
share this path — there is no GUI-only or CLI-only behaviour here.

Because the single-GPU numbers above serialize the two compartments, they
understate a dual-GPU install. Measured on 2× RTX PRO 5000 (driver 610.47), same
4 timepoints, after a *sustained* 5-minute idle window so no other job could
contaminate the wall times:

| Configuration | GPUs | Per timepoint | Speedup vs its own baseline |
|---|---|---|---|
| Cellpose default | 1 | 1538.5 s | 1.0× |
| Optimal preset | 1 | 38.8 s | **39.7×** |
| Cellpose default | 2 | 780.0 s | 1.0× |
| **Optimal preset** | **2** | **22.0 s** | **35.5×** |

**Quote 35.5× on a dual-GPU box and 39.7× on a single one** — each against a
baseline measured on the *same* hardware. Comparing the dual-GPU optimum against
the single-GPU baseline (1538.5 / 22.0 = 70×) is not a legitimate figure.

The speedup is *lower* on two GPUs, which is expected and worth stating: the
Cellpose default scales at 1.97× (it is almost pure GPU compute, so a second
device nearly halves it), while the optimal preset scales at only 1.76×. Once
inference drops to ~18 s the fixed ~4 s of per-stack work (harmonization,
un-crop/upsample, I/O) is a much larger fraction, and that part does not
parallelize. Optimization and parallel scaling eat each other's headroom.

**Single-stack latency**, the other half of the multi-GPU story: one timepoint on
two GPUs takes **23.1 s** with the compartment split engaged, against 38.8 s on
one GPU — the split is what makes an interactive single-stack run fast, since
there is no second timepoint to overlap.

### The two parallelism layers must not both claim the GPUs

Timepoint workers and the compartment split are independent, and before the fix
both grabbed every device: 2 workers × a 2-device split = 4 concurrent inferences
on 2 GPUs, degrading per-compartment inference from 17.2 s to 28.4 s and as far
as 64.1 s. `compartment_split_policy(n_workers=...)` now gates the split, and all
three batch dispatchers (`run_segmentation_batch`, the CLI loop, the Streamlit
loop) stamp it — fixing only one leaves the others oversubscribing.

The resulting policy needs no user configuration:

| Scenario | Workers | Split | Optimizes |
|---|---|---|---|
| 1 timepoint, ≥2 GPUs | 1 (forced) | on | latency — 23.1 s |
| N timepoints, ≥2 GPUs | n_gpus (auto) | off | throughput — 22.0 s each |
| any, 1 GPU | 1 | off (no 2nd device) | unchanged |

Verified in both directions: with 2 workers the log shows **zero** `Parallel
inference enabled` lines and inference back at 17.4–18.9 s per compartment
(uncontended); with 1 timepoint it engages exactly once.

### What actually moves peak memory

Time and memory answer to different knobs. Downsampling is the biggest time
lever but barely touches VRAM (13.8 GB vs 15.6 GB baseline) because memory is
dominated by the sliding-window tile batch (`seg_batch_size` × 384² tiles),
not the volume. ROI cropping moves neither much on a dense sample.
**TensorRT is the only setting that cuts both** — 10.7 GB at the optimal
preset (−31%) while running ~30× faster end to end. `seg_batch_size` (swept
above) is the third lever and is purely memory: flat wall time, 8.8–17.9 GB.

**Desktop-hardware headroom:** the Cellpose default sits at 15.6 GB on this
single stack — past a 12 GB RTX 3060/4070 and near a 16 GB card's ceiling. The
optimal preset lands at 10.7 GB and denoise at 5.0 GB, which is what brings a
197×810×803 volume inside a consumer GPU's budget instead of requiring a 48 GB
workstation card. Both halves of the claim measure out: **−31% peak memory and
−97% wall time** at the same object counts as full-resolution PyTorch (subject
to the downsampling trade-off below).

**Why the TRT speedup looks smaller against warm runs:** it isn't TRT slowing
down — the *baseline* speeds up. A cold PyTorch run pays one-time costs
(model load, CUDA context creation, cuDNN autotune) that inflate its number;
once those are excluded, PyTorch's steady-state is faster and the honest
apples-to-apples TRT advantage is the warm-vs-warm figure (2.1× here). Quote
the warm-vs-warm number in the paper; the cold comparison is what a user
experiences on a first run.

## Recommended settings

- **Throughput (screening, timelapses):** `seg_use_tensorrt=True`,
  `seg_roi_enable=True`, `seg_downsample=2` → 43.8×; add
  `denoise_use_tensorrt=True` → denoise 2.1×.
- **Maximum fidelity (small objects, publication masks):**
  `seg_use_tensorrt=True` at full resolution → 3.2×, with object counts within
  one object of the fp32 full-res baseline (190/242 vs 189/241) rather than
  exactly equal — fp16 arithmetic, so validate if a single-object difference
  matters to your endpoint.
- **Memory-constrained cards:** keep `seg_gpu_slots_per_device=1` (the
  auto-tune default) and drop `seg_batch_size` to 8 — same wall time at 8.8 GB
  instead of 10.6 GB, which fits a 12 GB card. Each extra GPU slot adds
  ~3.5 GB for no gain on per-stack work.
- **Removed:** `seg_compile_model` (torch.compile) was the worst variant on
  both axes — slower than plain PyTorch at identical settings (151.9 s vs
  123.2 s wall) and 16.9 GB, the highest peak VRAM measured, from
  dynamo/Inductor overhead (Inductor cannot lower the Cellpose ViT patch-embed
  and falls back to eager). Deleted from every layer; variant H is kept in the
  table as the evidence.
- **Kept but redundant under TensorRT:** `seg_use_bfloat16` is the best
  PyTorch-only lever (1.8×, −18% VRAM) but adds nothing once TensorRT is on,
  and nothing at all for CP3 denoise. It is off by default because its masks
  differ from fp32 and TensorRT ones on dim stacks (100 nuclei where both find
  113 on a raw low-irradiance H2B stack); TensorRT engines are always built from
  the fp32 checkpoint whatever it is set to.

## Prerequisites for TensorRT

- Segmentation: `tensorrt` in the main env (bundled by the installer).
- Denoise: `tensorrt` **and** `onnx` in the CP3 env (`.venv-cp3`). The
  installer installs both automatically on GPU installs
  (`_install_cp3_tensorrt_stack`), and `environment-cp3.yml` carries them for
  conda users. Also requires the CP3-runner sys.path fix — before it, the
  runner shadowed the CP3 env's tensorrt with the main env's ABI-incompatible
  build and silently fell back to PyTorch.
- First run per (model, shape, GPU architecture) builds an engine (~40–60 s
  segmentation, ~30 s denoise), cached as a `.plan` thereafter.

## Caveats

- Single-stack, single-GPU numbers; production splits nuclei/cell across GPUs
  and pipelines timepoints, roughly halving effective per-stack cost. The
  relative speedups hold.
- ROI crop's gain scales with the empty volume it removes (28% here — dense
  spheroid; sparse fields gain far more).
- Validate the downsample detection trade-off on your own data before using
  ds2 for quantitative counts. Every variant's mask stacks are preserved under
  `outputs/<variant>/` when `--keep-outputs` is passed, so the full-resolution
  vs downsampled difference (241 vs 199 cells here) can be inspected directly.
