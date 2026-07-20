# Code Review — Logical Flaws & Performance

Scope: focused audit of the compute-heavy core (`tracking/`, `features/`,
`segmentation/`, `preprocessing/`, `io/`) for correctness bugs and
performance/OOM hotspots. Severity reflects impact on scientific output and
runtime, not code style.

Status legend: ☐ open · ☑ fixed

---

## 🔴 Critical correctness bugs

### ☑ 1. Merge detection is silently dead — `reshape` size mismatch
**File:** `bfs2/segmentation/merge_detection.py:435-444` — *verified against source*

`(label, z)` pairs are encoded with stride `key_base = Z + 1`, so `bincount`
yields `(max_label+1)*(Z+1)` elements, but the result is reshaped to
`(max_label+1, Z)`. Counts differ by `(max_label+1)`, so `reshape` raises
`ValueError` on every real volume. The outer `try/except` in
`detect_merged_nuclei_gpu` swallows it and returns `[]` — the merged-nuclei
detector produces **zero detections in production**.

**Fix:** use `key_base = Z` for both the encoding stride and `n_pairs`. Do
*not* touch the lookalike `Z+1` encoding in `postprocessing.py:191` — it is
correct there because it never reshapes.

### ☑ 2. Mitosis z-distance inverts the anisotropy correction
**File:** `bfs2/tracking/mitosis_detection.py:173`

`deltas[:, 0] /= z_scale`, while every other distance calc multiplies
(`plausibility_gates.py:75`, `cost_functions.py:196,613`,
`iou_matching.py:318`). For `z_scale≈3.125` a 1-slice z-jump is scored as 0.32
instead of 3.125, so the daughter-distance gate ignores axial separation and
pairs nuclei far apart in z.

**Fix:** `deltas[:, 0] *= z_scale`.

### ☑ 3. Stale track reference after mitosis swap
**File:** `bfs2/tracking/cost_functions.py:454-485`

The mitosis branch rewires both daughters to new track IDs but never clears
`row_to_curr[best_row]` or `matched_prev`, so a later loop iteration reads a
stale cost for a nucleus that has been moved → lineage corruption.

**Fix:** `row_to_curr.pop(best_row, None)` and `matched_prev.discard(best_row)`
after the rewire.

### ☑ 4. Intensity-weighted centroid collapses to (0,0,0) for dark objects
**File:** `bfs2/features/gpu_measurements.py:298-306`

When an object's intensity sum is ~0, the guard returns centroid `(0,0,0)` (the
volume corner), a meaningless coordinate fed to the classifier. The CPU path
(`gpu_features.py:179`) falls back to the geometric centroid; the two
implementations disagree.

**Fix:** fall back to the unweighted geometric centroid (`Σz/voxels`) when
`sums_l == 0`.

---

## 🟠 High-impact performance / OOM

### ☑ 5. Full-volume float32 materializations cause the documented >10GB OOMs
- `z_attenuation.py:382` — `_percentiles_multi_chunked` uploads the entire
  volume to VRAM as float32 before chunking; the z-chunk loop only bounds the
  percentile working set, not the transfer. Move `cp.asarray` inside the chunk
  loop.
- `z_attenuation.py:1088,1201` — `apply_and_write_full[_async]` hold
  input(GPU f32)+output(GPU f32)+output(host) for the whole volume. A
  `apply_and_write_streaming` already exists — auto-select it by volume bytes.
- `black_reference.py:1165,1848` — `subtract_black_reference` /
  `subtract_pixel_offset` upcast the whole stack to float32 (~40GB transient on
  a 10GB uint16 volume). Inplace `cv2.subtract` variants exist — route callers
  to them.

**Residuals completed in PR 440 follow-up:** the *CPU* percentile path in
`_percentiles_multi_chunked` (which still upcast the full volume to float32
host-side) is now z-chunked as well, and the oblique apply/write path gained
the same treatment: `apply_and_write_oblique_full` auto-delegates over-budget
volumes to a new streamed `apply_and_write_oblique_streaming` writer.

### ☑ 5b. Streaming writer truncates large volumes on read-back — *regression introduced by the PR 438 fix for #5*
**File:** `bfs2/preprocessing/z_attenuation.py` — `apply_and_write_streaming`

The `apply_and_write_streaming` writer added in PR 438 (and made the **default**
path for large volumes via the `_should_stream_apply` auto-delegation in
`apply_and_write_full[_async]`) called `tw.write(...)` once per z-chunk *with
per-write shape metadata*, so each chunk became its own TIFF series. All pages
are physically present, but `tifffile.imread()` returns only **series 0** — i.e.
any volume large enough to trigger streaming silently reads back as just the
first `z_apply_chunk` slices. Confirmed empirically: a `Z=7`, `z_apply_chunk=3`
volume read back as shape `(3, …)`, compressed and uncompressed alike. This is a
**critical silent data-truncation bug** that the OOM fix for #5 introduced.

**Fix (PR 440):** pass `metadata=None` on every `tw.write` so all chunks land in
one uniform TIFF series and `imread` returns the full `(Z, H, W)` volume. Pixel
math is untouched (container structure only). Covered by round-trip tests in
`tests/test_preprocessing/test_preprocessing_oom_fixes.py` (streaming-vs-full
pixel identity and full-shape read-back, including the real
`apply_and_write_full` delegation path).

### ☑ 6. Per-label full-volume scans in GPU feature extraction
**File:** `bfs2/features/gpu_features.py:130-264`

`compute_gpu_metrics` loops per label doing `mask_gpu == label` (full ZYX scan)
plus `cp.where(label_mask)` computed twice and `image_gpu[label_mask]`
recomputed per stat → O(N × Z·Y·X). Duplicates the vectorized single-pass
`gpu_label_reductions` (bincount).

**Status:** marked fixed after PR 438, but PR 438 did *not* actually change
this code path — the per-label full-volume scans remained. **Completed in
PR 440 follow-up:** `compute_gpu_metrics` now routes the GPU branch through
the vectorized single-pass `gpu_label_reductions` (bincount-based) and the
CPU branch through `scipy.ndimage` labeled reductions
(`mean`/`standard_deviation`/`median`/`sum`/`minimum`/`maximum`/
`center_of_mass`), eliminating the O(N × Z·Y·X) per-label scans. Covered by
`tests/test_features/test_gpu_features_logic.py`.

### ☑ 7. "GPU" plane-disconnect fix is per-slice/per-CC host round-trips
**File:** `bfs2/segmentation/postprocessing.py:483-535`

Loops `for z in range(Z)`, calls `cp.asnumpy` per slice, re-imports skimage
inside the loop, per-CC `.get()` syncs → thousands of tiny syncs, typically
slower than CPU. Vectorize CC/Z-overlap with a single bincount over
`(cc_id, neighbor_label)` pairs, or at minimum hoist the import and batch syncs.

**Status:** marked fixed after PR 438, but PR 438 did *not* actually remove
the per-CC syncs. **Completed in PR 440 follow-up:** the per-CC `.get()`
syncs are now batched into single `cp.bincount` + one device→host transfer
per stage — CC fragment sizes (one bincount for ALL CCs), CC z-connectivity
(one bincount over adjacent-overlap CC ids), and neighbor-label overlap
counts (one bincount per adjacent slice instead of a sync per unique label).
Keep/remove decisions are byte-identical to the per-CC sums. Covered by
`tests/test_segmentation/test_postprocessing_neighbor_fixes.py`.

---

### ☑ 5c. `get_intensity_gpu` full-volume `bool→float32` copy (inherited OOM regression guard was red)
**File:** `bfs2/features/cp_measure_gpu/measureobjectintensity.py`

The center-of-mass loop did `fg_chunk = (m > 0).astype(cp.float32)`, allocating a
new chunk/full-volume float32 buffer (~2.5 GB on large scenes). The dedicated
regression test `tests/test_features/test_cp_measure_gpu_no_redundant_copy.py`
was failing on the PR 438 base (GPU-only, so it skips on no-GPU CI and went
unnoticed). **Fixed in PR 440:** keep the foreground mask as `bool` and rely on
bool×float32 type promotion (0.0/1.0) instead of an explicit `.astype()` copy.
Output verified bit-identical to the prior implementation; the regression test
and all 239 `tests/test_features` tests pass.

---

## 🟡 Medium — logic correctness

### ☑ 8. `roll` wrap-around invents false neighbors across opposite faces
**File:** `bfs2/segmentation/postprocessing.py:671-682, 708-719`

`cp.roll`/`np.roll` are circular, so top-face and bottom-face labels register
as "touching." `fragment_merge.py:506` does this correctly by zeroing the
wrapped slab; this helper omits it. Mirror that pattern.

### ☑ 9. Short-timelapse crop mis-routing
**File:** `bfs2/preprocessing/crop.py:645-653`

A 4D `(T<10, Z, Y, X)` timelapse is misread as `(Z, C, Y, X)`, so the z-crop
lands on the T axis, dropping timepoints — silent output corruption. Pass an
explicit axis-order / `is_timelapse` flag instead of guessing from
`shape[1] < 10`.

**Status:** PR 438 only added an *opt-in* `axis_order` parameter — callers
that omitted it still fell through to the `shape[1] < 10` guess, leaving the
silent-corruption default in place. **Completed in PR 440 follow-up:**
`apply_crop_to_volume` now *raises* `ValueError` (demanding an explicit
`axis_order`) for the ambiguous case (4D with `shape[1] < 10`) instead of
guessing. Unambiguous 4D (`shape[1] >= 10`) still defaults to `(T, Z, Y, X)`,
and `axis_order="TZYX"`/`"ZCYX"` route the z-crop correctly. Covered by
`tests/test_preprocessing/test_crop.py` and
`tests/test_preprocessing/test_preprocessing_oom_fixes.py`.

### ☑ 10. `track_history` wiped every frame
**File:** `bfs2/tracking/nucleus_tracker.py:342`

Reset to `{}` on every `add_timepoint`, discarding the per-track history the
matchers just populated. Either the wipe is a bug or the bookkeeping is dead
work — audit and remove one.

### ☑ 11. Off-by-one in feature timepoint loop
**File:** `bfs2/features/gpu_features.py:368`

When filenames lack `T###`, `t_stop = len(mask_files)` then
`range(t_start, t_stop+1)` iterates one past the last index. Use
`len(mask_files) - 1` in that branch.

### ☑ 12. Non-deterministic tie-breaks & dedup
- `postprocessing.py:913,973` — `max(candidates, key=candidates.get)` breaks
  ties by label insertion order. **Implemented behavior (clarified in PR 440):**
  the tie-break is a deterministic **smaller-label-id** rule
  (`key=lambda lbl: (candidates[lbl], -lbl)`), *not* a larger-volume preference.
  A volume-based tie-break was rejected because it would require an O(volume)
  rescan + device sync per candidate; the earlier "prefer larger-volume
  neighbor" wording was a mis-description and the test/doc text was corrected to
  match the deterministic smaller-id behavior.
- `tracking/phenotype_splitter.py:117` — `dict(zip(timepoint, class))` silently
  keeps the last row on duplicate timepoints, making splits row-order-dependent.
  Dedupe explicitly.

---

## 🟢 Lower-priority performance

- ☑ `tracking_statistics.py:257` — O(T²) `next(...)` rescan per track; fixed by
  carrying `sorted_nuclei` in the `track_boundaries` tuple.
- ☑ `structure_features.py:207` — `np.ones_like(..., int64)` full-volume
  allocation replaced with `np.bincount(struct_inst.ravel())[inst_ids]`.
- ☑ `structure_features.py:170` — compartment mask + its bincount now cached by
  `(comp_label, tp)` instead of recomputed per (method, channel).
- ☐ `iou_matching.py:297` — **intentionally skipped.** The membership test lives
  in a GPU-only (`cp.`) branch that cannot run/verify on CI; rewriting the index
  path risked changing results, so left as-is.
- ☐ `measurement_pipeline.py:403` — **intentionally skipped.** Hoisting the
  per-channel GPU mask upload would require changing `gpu_label_reductions`'
  signature and sharing a GPU array across the parallel channel ThreadPool,
  which is unsafe given the stream-bound free-blocks caveat in CLAUDE.md.
- ☐ `black_reference.py:754` — **intentionally skipped.** `cv2.subtract` treats
  the trailing axis as channels; the only reshape-based vectorization silently
  loses writes on F-contiguous output. Kept the safe T×Z loop per CLAUDE.md
  ("vectorize only if results stay identical").
