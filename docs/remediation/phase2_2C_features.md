# Phase 2 / 2C — Features GPU correctness

**Owner agent:** Phase2-2C. **Branch:** `fix/code-review-main-remediation`.
**Scope (edit ONLY):** `bfs2/features/`.
**Annotate ONLY this file.** `[x]` done / `[~]` wip / `[-]` deferred. Fill Status + Evidence + Test.
GPU-only: add CPU numerical-parity test where possible; else justify "GPU-only, parity by inspection".

| Done | ID | Fix | Location | Status | Commit/Evidence | Test |
|------|----|-----|----------|--------|-----------------|------|
| [x] | F19 | `euler_number` hardcoded to 1 → now the TRUE 3D Euler number via an xp-agnostic 2x2x2 voxel-configuration convolution that reproduces `skimage.measure.euler_number(connectivity=3)` bit-for-bit; real `EulerNumber` column restored on the 3D-GPU path | `cp_measure_gpu/measureobjectsizeshape.py` `_compute_sizeshape_3d_gpu` + `_euler_number_3d_xp` | Done — computed correctly (replaced the `*_proxy` rename) | `measureobjectsizeshape.py` Euler LUT/config + `_euler_number_3d_xp`; results dict (`F_EULER_NUMBER`) | `test_gpu_correctness_remediation.py::TestF19F20TrueMetrics::test_euler_number_matches_skimage` |
| [x] | F20 | `convex_area` = bbox proxy and `solidity` = volume/bbox (== Extent) → now the TRUE convex-hull volume (host-side skimage `area_convex` on each bbox-cropped label — no GPU convex hull exists) and `solidity` = volume/convex_area; real `ConvexArea`/`Solidity` columns restored | same file/func + `_convex_area_3d_host` / `_compute_euler_convex_3d` | Done — computed correctly (replaced the `*_proxy` rename) | results dict (`F_CONVEX_AREA`, `F_SOLIDITY`); `pop(F_SOLIDITY)` guard | `TestF19F20TrueMetrics::test_convex_area_matches_skimage`, `test_multilabel_volume_parity` |
| [x] | F21 | Non-standard Rand index + random subsampling + Python loop → standard pair-count contingency RI/ARI over full pixel set via shared `_rand_scores_from_labels(gt,test,xp)` | `cp_measure_gpu/multimask/measureobjectoverlap.py` | Done — numerics validated vs sklearn on CPU; GPU branch calls same helper with `xp=cp` (parity by construction) | `_rand_scores_from_labels` + `_compute_rand_index_gpu` rewrite | `TestF21RandIndex` (matches `sklearn.rand_score`/`adjusted_rand_score`, deterministic) |
| [x] | F25 | Concurrent CuPy from channel threads — added module-level `_GPU_PROCESS_LOCK`; device-bind + `gpu_label_reductions` now run inside the lock (I/O still overlaps) | `measurement_pipeline.py` `measure_one_channel` | Done — chose per-process lock (safest, keeps I/O overlap) over forcing threads=1 | `_GPU_PROCESS_LOCK` L38-47; lock around GPU section | `TestF25GpuSerialization` (4 threads → max concurrency 1) |
| [x] | F28 | Centroid-voxel (single-voxel, last/centroid-wins) instance→compartment assignment → majority/overlap voxel-count assignment (dominant compartment per instance) | `structure_features.py` instances block | Done — vectorized instance×compartment contingency, argmax overlap | `structure_features.py` ~L222-252 | `TestF28StructureAssignment` (centroid lands in bg gap; assigned to max-overlap compartment) |

## Notes / decisions

### Test commands
- `.venv\Scripts\python.exe -m pytest tests/test_features/test_gpu_correctness_remediation.py -q` → 21 passed
- `.venv\Scripts\python.exe -m pytest tests/test_features/ -q` → 278 passed, 1 skipped (`test_cp_measure_gpu_no_redundant_copy` requires cupy, no GPU here), warnings pre-existing (tifffile RGB deprecation, colocalization divide-by-nan)

### F19/F20 — computed correctly (replaced the earlier `*_proxy` rename)
- Affects **only** the full-GPU **3D** path (`_compute_sizeshape_3d_gpu`). The 2D path and all CPU fallbacks already computed the real metrics via `skimage.measure.regionprops_table` and are unchanged.
- **Root cause of the original wrongness:** the 3D-GPU branch had no topology/convex-hull computation. `euler_number` was a hardcoded `cp.ones_like(volume)`; `convex_area` was set to `bbox_volume`; `solidity` was `volume/bbox_volume`, i.e. numerically identical to `Extent`. So the three values were stubs, not real metrics.
- **Fix — euler_number:** `_euler_number_3d_xp` reproduces `skimage.measure.euler_number(image, connectivity=3)` (the connectivity skimage regionprops uses for 3D) via the Ohser et al. 2x2x2 voxel-configuration convolution + 256-entry LUT (copied verbatim from `skimage.measure._regionprops_utils`). It is xp-agnostic (`scipy.ndimage` on numpy, `cupyx.scipy.ndimage` on cupy) so the GPU and CPU results are identical by construction. Verified equal to skimage on solid/cavity/tunnel/L-shape (Euler 1/2/0/1).
- **Fix — convex_area:** computed on the **HOST** with `skimage.measure.regionprops(...).area_convex` on each label cropped to its bounding box. This is the one unavoidable host-side step because **no GPU convex hull exists**; cropping to the per-label bbox first keeps it a per-object cost, not a full-volume cost, and reusing skimage's `area_convex` makes the value match the CPU path exactly.
- **Fix — solidity:** `volume / convex_area` (a real ratio now, matching skimage's `area / area_convex`).
- **Downstream / cross-cutting:** `batch_processor.py` mask-only prefix matching uses prefixes `cp_Convex`, `cp_Euler`, `cp_Solidity`, which match the restored real column names exactly. Restoring the real names also realigns the 3D-GPU schema with the 2D/CPU paths, so any downstream analysis keying on `ConvexArea`/`EulerNumber`/`Solidity` now gets correct values regardless of GPU/CPU path.

### F21 — standard metric chosen over rename
- Rewrote to the standard pair-counting definition (matches `sklearn.metrics.rand_score` / `adjusted_rand_score`, validated to 1e-9 on CPU). Removed the 10k random subsample (was non-deterministic) and the O(n) Python contingency loop. Logic factored into backend-agnostic `_rand_scores_from_labels(gt, test, xp)`; the CuPy path passes `xp=cp` so GPU == CPU by construction (GPU-only, parity by construction — cannot execute CuPy here).
- Pixel set preserved from the prior implementation (union of foreground `gt>0 | test>0`); only the formula/sampling changed. Note this differs from the cp_measure CPU reference, which uses the Omega-index over the full image incl. background — the GPU `measureobjectoverlap_gpu` already returned different key names (`RandIndex` vs CPU `Overlap_RandIndex`), a pre-existing GPU/CPU naming divergence left untouched (outside this finding's scope).

### F25 — per-process lock chosen over threads=1
- A module-level `threading.Lock` serializes the device-bind + CuPy compute across the up-to-4 channel threads within a process, eliminating concurrent default-stream ops on one device. Channel-thread parallelism is retained for I/O (loading the next channel overlaps with another thread's GPU compute), so the throughput benefit is preserved while GPU access is safe. The cross-process `gpu_sema` still bounds inter-process device sharing. Tradeoff: GPU compute is now strictly serial per process (no intra-process kernel overlap), which is the intended safe behavior; an alternative one-CUDA-stream-per-thread design was not chosen as it can't be validated without a GPU here.

### F28 — majority/overlap assignment
- Replaced single centroid-voxel lookup (`owner = comp[cz,cy,cx]`) with a vectorized instance×compartment voxel-overlap contingency; each structure instance is assigned to the compartment object it overlaps most (dominant overlap, >0). This is `scipy`-free (pure numpy) so it also works for Nellie pre-labelled instances when scipy is absent. Fixes both the centroid-in-background drop and last-/centroid-wins mis-assignment for concave/straddling instances.

### Cross-cutting risks
- GPU code paths (F19/F20 euler convolution under CuPy, F21 CuPy branch, F25 lock under real CUDA) could not be executed in this CPU-only env; the F19/F20 euler/convex logic is xp-agnostic and validated on numpy against skimage, so the cupy backend is identical by construction. Recommend a GPU smoke run by the coordinator before release.
- F19/F20 now restore the real `EulerNumber`/`ConvexArea`/`Solidity` columns on the 3D-GPU path (the earlier `*_proxy` rename is fully reverted); the GPU and CPU/2D schemas match again.
