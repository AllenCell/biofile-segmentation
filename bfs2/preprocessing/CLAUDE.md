# Preprocessing lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Cellpose 3 denoise is CPU/GIL-bound, not GPU-bound — `tile=False` is ignored (CRITICAL)
Only visible on a real volume with a GPU, so nothing in CI sees it. The tell in a live run is
`nvidia-smi` reporting near-idle GPUs (0-6%) while `avg_eval_s` sits around 45 s per timepoint.
- **`DenoiseModel.eval(tile=False)` does nothing.** The `tile` argument is accepted, documented,
  and never read: `_eval` unconditionally calls `cellpose.core.run_net`, which always tiles. BFS2
  passes `tile=False` at both eval sites and has always been tiled anyway.
- **`batch_size` does nothing either** — `eval` never forwards it to `run_net`, which keeps its own
  default of 8. Measured 61.6 vs 61.1 ms/plane across `batch_size` 8..32; do not "fix" performance
  by raising it. Passing it to `run_net` directly is possible but was measured *slower*
  (58.6 ms/plane at 8, 75.3 at 72, 83.3 at 576) — the cost is not launch overhead.
- **Where the time actually goes** (cProfile of the shipping TensorRT+bf16 path, 970x1014 planes,
  36 tiles each): `Stream.synchronize` 0.577 s (GPU), `average_tiles` 0.177 s, `reshape`/`resize`/
  `make_tiles`/`pad` ~0.15 s — i.e. **~43% is NumPy on the CPU**, holding the GIL.
- **That GIL time is why `gpu_slots` barely scales on one device.** Per 702-plane volume, aggregate:
  eager 1 slot 42.2 s, 4 slots on one device 39.8 s (**1.06x**); TensorRT 1 slot 28.2 s, 4 slots on
  one device 19.2 s, 2 devices x 2 slots 15.1 s, 2 devices x 4 slots 12.0 s, 2 devices x 4+4 slots
  10.6 s. Eight slots DO get most of the way there by brute force -- they just do it by holding
  8 volumes in host RAM (the runner sat at 83.8 GB RSS with 12 in-flight).
- **The GPU tiler saturates at 2 slots, where Cellpose needs 8.** Same volume, TensorRT both sides:
  1 slot 18.2 s (1.55x over Cellpose's 28.2), and 9.3 s from 2 slots on 2 devices -- unchanged at
  4 and 8 slots, i.e. genuinely GPU-bound at last. Against Cellpose's *best* 8-slot 10.6 s the gap
  is only 1.14x, so quote the single-slot or the end-to-end figure, not the 8-slot one.
- **End-to-end through the production path it is 1.30x** -- 16 real timepoints, project CSV settings,
  2 GPUs x 4 slots: **30.9 s/tp off vs 23.8 s/tp on**. The off-case matches the real 99-timepoint
  gap-fill run (28.3 s/tp), so ~2/3 of production denoise time is NOT denoise compute (the compute
  ceiling is 10.6 s/volume). Whatever that remainder is -- read, rescale, stats, save -- it is the
  next thing to profile, and no amount of inference tuning will touch it.
- **Precision knobs are worth less than they look on the tiled path**: bf16 autocast is 58.2 ->
  54.4 ms/plane (1.07x) because the net is not the bottleneck; TensorRT is the real win
  (58.2 -> 38.4). `cudnn.benchmark` and `channels_last` changed nothing measurable.
- **Fix**: `bfs2/preprocessing/denoise_tiled_gpu.run_net_tiled_gpu` reimplements `run_net`'s tiling,
  taper mask and averaging in torch on the device — same geometry, same arithmetic, one upload and
  one download per chunk of planes. Enabled by `denoise_gpu_tiler` (default **off**). Output matches
  `core.run_net` to ~6e-5 absolute (3e-4 relative), which is the same order as Cellpose's own
  batch-to-batch cuDNN variation — but it is **not bit-identical, so do not switch it on partway
  through a timelapse.** Its batch must not exceed the TRT engine's dynamic profile `[1,
  trt_batch_size]`, so `denoise_trt_batch_size` feeds both.
- **Untiled full-plane inference is NOT a drop-in speedup.** It is 2.5x faster (58.2 -> 23.2 ms/plane
  with bf16) and removes the 1.8x tile-overlap redundancy, but the style vector is a global average
  pool, so computing it per-plane instead of per-tile changes the result materially: corr 0.992,
  max |delta| 0.90 on a 4.75 range. Do not "honor `tile=False`" by running the whole plane.
