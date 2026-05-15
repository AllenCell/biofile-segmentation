# Nellie Structure Segmentation Tuning

This guide explains how to tune BFS2's Nellie-backed structure segmentation for better quality and better runtime behavior.

Use this guide when:

- structure masks are too noisy
- real structures are being missed
- branch outputs are fragmented or over-connected
- large Z-stacks are running out of memory or running too slowly

## Mental Model

Nellie in BFS2 runs three major stages:

1. Frangi filtering
   - Enhances curvilinear or network-like structures across a radius range.
2. Labelling
   - Converts the filtered image into organelle instance labels.
3. Networking
   - Skeletonizes and assigns branch labels.

If the final output is poor, start by fixing the earliest stage that looks wrong:

- bad filter response -> tune filter radius / sensitivity
- good filter response but noisy masks -> tune labelling
- good organelle masks but bad branch topology -> tune networking

## Before Tuning Parameters

Do these first:

1. Pick the correct structure input source.
   - Try `Fixed Offset Corrected`, `Label Free`, or denoised variants depending on which image best isolates the structure.
2. Pick the correct structure channel.
   - BFS2 now supports a dedicated structure channel selector. Use the channel that actually contains the target structure.
3. Verify voxel sizes.
   - `voxel_xy_um` and `voxel_z_um` must be correct. Nellie uses physical radii in um, not raw pixels.
4. Decide whether you care about `organelle` labels or `branch` labels.
   - `branch` quality depends on `organelle` quality. Do not tune networking first if the organelle masks are already poor.

## Recommended Tuning Workflow

Tune in this order:

1. `seg_nellie_filter_min_radius_um`
2. `seg_nellie_filter_max_radius_um`
3. `seg_nellie_label_min_radius_um`
4. `seg_nellie_label_threshold` or `seg_nellie_label_otsu_thresh_intensity`
5. `seg_nellie_network_min_radius_um`
6. `seg_nellie_network_max_radius_um`
7. Performance settings only after quality is acceptable

Change one parameter group at a time.

## Quality Tuning

### Frangi Filter

These control what Nellie considers "structure-like" before thresholding.

#### `seg_nellie_filter_min_radius_um`

- Smaller values make Nellie more sensitive to fine structures.
- Larger values suppress small speckle and thin false positives.

Use it when:

- Too much tiny noise is segmented: increase it.
- Fine real structures are missing: decrease it.

#### `seg_nellie_filter_max_radius_um`

- Larger values allow thicker structures to be enhanced.
- Smaller values bias the filter toward finer structures only.

Use it when:

- Thick organelles are weak or broken: increase it.
- Broad background texture is being enhanced: decrease it.

#### `seg_nellie_filter_alpha_sq`

- Adjusts Frangi sensitivity to blob-like responses.

Use it when:

- Structures are too aggressively accepted even when they look rounded or ambiguous: decrease it.
- The filter is too selective and missing valid structures: increase it slightly.

#### `seg_nellie_filter_beta_sq`

- Adjusts Frangi sensitivity to plate-like responses.

Use it when:

- Sheet-like or planar structures are being missed: increase it.
- Planar background texture is leaking into the mask: decrease it.

#### `seg_nellie_filter_frob_thresh`

- Manual override for the Frobenius threshold.
- Leave blank unless you know the auto-threshold is unstable on your data.

Use it when:

- Auto-thresholding produces very inconsistent filter responses across similar timepoints.

#### `seg_nellie_filter_frob_thresh_division`

- Scales Nellie's auto-estimated Frobenius threshold.

Use it when:

- Weak background is passing through: decrease it.
- Real structures are too faint after filtering: increase it.

#### `seg_nellie_filter_remove_edges`

- Suppresses edge artifacts at crop borders.

Use it when:

- Structures are being falsely detected along crop boundaries.

### Labelling

These parameters decide which filtered responses become organelle instances.

#### `seg_nellie_label_min_radius_um`

- Removes tiny connected components after thresholding.

Use it when:

- You see many tiny false organelles: increase it.
- Small true organelles disappear: decrease it.

#### `seg_nellie_label_threshold`

- Fixed threshold override.
- Leave blank to use Nellie's default threshold behavior.

Use it when:

- Auto-thresholding is unstable or obviously too permissive / too conservative.

#### `seg_nellie_label_otsu_thresh_intensity`

- Switches labelling toward Otsu-style intensity thresholding.

Use it when:

- Default labelling floods the image with background.
- Or the opposite: default labelling is missing obvious structure.

Try it as a toggle before hard-coding a manual threshold.

#### `seg_nellie_label_chunk_z`

- Processes labelling in Z chunks.

Use it when:

- Large stacks cause memory pressure.
- You need lower peak RAM/VRAM usage.

Do not start here for quality tuning.

#### `seg_nellie_label_histogram_nbins`

- Controls threshold histogram granularity.

Use it when:

- Threshold estimates are unstable on complex intensity distributions.

#### `seg_nellie_label_threshold_sampling_pixels`

- Limits how many pixels are sampled when estimating thresholds.

Use it when:

- Threshold estimation is too slow: decrease it.
- Threshold estimation looks unstable on heterogeneous volumes: increase it.

### Networking / Branch Labels

These only matter if organelle masks are already reasonable.

#### `seg_nellie_network_min_radius_um`

- Minimum radius assumed during branch analysis.

Use it when:

- Branch output is too noisy or over-fragmented: increase it.
- Fine valid branches disappear: decrease it.

#### `seg_nellie_network_max_radius_um`

- Maximum radius assumed during branch analysis.

Use it when:

- Thick branches are split apart or under-connected: increase it.
- Broad blobs are treated like branches: decrease it.

## Performance Tuning

### `seg_nellie_device`

- `auto`: recommended default
- `cpu`: useful for debugging or when GPU backend is unstable
- `gpu`: force GPU backend

### `seg_nellie_low_memory`

- Reduces peak memory use.
- Usually slower.

Use it when:

- GPU or RAM usage is too high
- large cropped volumes are failing due to memory pressure

### `seg_nellie_max_chunk_voxels`

- Lower values reduce memory pressure.
- Higher values reduce chunk overhead.

Use it when:

- out-of-memory or allocation failures happen: decrease it
- low-memory mode is too slow and memory is available: increase it

### `seg_nellie_filter_max_threshold_samples`

- Performance knob for filter threshold estimation.

Use it when:

- filter threshold estimation is expensive on very large volumes

### `seg_nellie_label_flush_interval`

- Controls how often Nellie flushes label memmaps to disk.

Use it when:

- disk I/O is dominating runtime: increase slightly
- long-running jobs hold too much dirty data in memory: decrease it

## Symptom -> First Parameters To Try

### Too many tiny false positives

Try:

1. Increase `seg_nellie_filter_min_radius_um`
2. Increase `seg_nellie_label_min_radius_um`
3. Decrease `seg_nellie_filter_frob_thresh_division`
4. Try `seg_nellie_label_otsu_thresh_intensity=true`

### Missing fine real structures

Try:

1. Decrease `seg_nellie_filter_min_radius_um`
2. Increase `seg_nellie_filter_frob_thresh_division`
3. Decrease `seg_nellie_label_min_radius_um`
4. If needed, set a lower `seg_nellie_label_threshold`

### Thick structures are weak or broken

Try:

1. Increase `seg_nellie_filter_max_radius_um`
2. Increase `seg_nellie_network_max_radius_um`

### Border artifacts at crop edges

Try:

1. Enable `seg_nellie_filter_remove_edges`

### Branch labels are messy but organelle masks look good

Try:

1. Increase `seg_nellie_network_min_radius_um`
2. Increase or decrease `seg_nellie_network_max_radius_um` depending on whether branches are fragmenting or over-connecting

### Memory or runtime problems

Try:

1. Enable `seg_nellie_low_memory`
2. Decrease `seg_nellie_max_chunk_voxels`
3. Set `seg_nellie_device=cpu` if GPU backend is unstable
4. Decrease `seg_nellie_label_threshold_sampling_pixels`
5. Decrease `seg_nellie_filter_max_threshold_samples`

## Practical Starting Points

### Small puncta-like structures

- lower `seg_nellie_filter_min_radius_um`
- lower `seg_nellie_label_min_radius_um`
- keep `seg_nellie_filter_max_radius_um` modest

### Tubular / reticular structures

- widen the filter radius range
- focus on `seg_nellie_filter_max_radius_um`
- then tune network min/max radius

### Noisy brightfield-like input

- choose the cleanest input source first
- increase `seg_nellie_filter_min_radius_um`
- increase `seg_nellie_label_min_radius_um`
- test `seg_nellie_label_otsu_thresh_intensity`

## Notes

- BFS2 exposes these settings to the API, params CSV, and Streamlit structure-segmentation UI.
- For headless runs, edit `processing_parameters.csv` using the `seg_nellie_*` keys.
- Start from defaults and change only a few parameters at a time.
