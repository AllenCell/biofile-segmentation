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

Organelle labels are saved to `segmented/<input folder>_nellie_organelle/<scene>/` and branch
labels to `segmented/<input folder>_nellie_branch/<scene>/`, both zstd-compressed; the features
step measures both.

Two optional steps, both off by default, match the napari plugin's full pipeline:

- **Track organelles over time** (`seg_nellie_track`) links each scene's per-timepoint
  organelle and branch masks by voxel overlap. Every object in a frame gets its own track id, so
  the tracked masks separate instances exactly as the instance masks do. When an object splits,
  the piece overlapping it most continues its track and each other piece starts a new track whose
  `parent_id` is the parent's (on the row where it split off, as nuclei tracking records a
  division); when objects merge, the merged object continues its largest overlap's track and the
  others end, listed in `merged_track_ids`. Both can happen at once: when the merged object's
  largest overlap continues in a bigger piece, the merged object is a split piece of it (a new
  track) that still lists the tracks merged into it. Split pieces mostly rejoin within a couple of
  frames (on Tom20 the median organelle track is 2 frames long), so to follow one organelle over
  time group by `lineage_id`: the track at the root of its chain of splits. Objects that overlap nothing
  link by nearest centroid, including across dropouts of up to `seg_nellie_track_max_gap` frames
  (1). The allowed distance is `seg_nellie_track_max_speed_um_min` (15 um/min) times the frame
  interval times the frames spanned, so it means the same thing at any frame rate; tracking needs
  `frame_interval_min` (Load Data reads it from the file metadata) and the voxel sizes, and is
  skipped with a warning without them. An overlap links only when it covers at least
  `seg_nellie_track_min_overlap_frac` of the smaller object (0 = any contact). Objects under
  `seg_nellie_track_min_volume_um3` (0.1 um3) are not tracked.
  Outputs follow the nuclei tracking layout, `tracked/<masks>_tracked/<scene>_C<ch>/`:
  `*_tracked.tif` per timepoint, `object_id_to_track_id.csv` (`scene_id, timepoint, object_id,
  track_id, parent_id` — the same lookup table nuclei tracking writes — plus `lineage_id`), and
  `track_events.csv` with each object's event, predecessor (`prev_timepoint` / `prev_object_id`),
  `parent_track_id`, `lineage_id`, `gap`,
  `one_to_one`, `merged_track_ids`, centroid and motility in um/min (`displacement_um`,
  `speed_um_per_min`, `acceleration_um_per_min2`, `directionality`). Motility is reported only
  for one-to-one steps: across a split or merge the centroid jumps by the pieces' offset rather
  than by movement.

  Structure features are measured on the instance masks, before tracking, like nuclei
  features: the features step writes `<features>_structure_<engine>_C<ch>.csv` (e.g.
  `..._structure_nellie_organelle_C1.csv`), one row per structure object keyed
  `scene_id, timepoint, object_id`, with `parent_nuclei_id` / `parent_cell_id` naming the
  enclosing nucleus and cell. The Nellie tables also carry `track_id` and `lineage_id` from
  `object_id_to_track_id.csv`, whichever step runs last: the features step joins the tracks it
  finds, and a tracking run rewrites those two columns in the tables already written, so
  re-tracking relinks features without re-measuring them. A table measured on other masks than
  the tracks (segmentation re-run without features) is left unlinked, with a warning to re-run
  features. Parents join the main nuclei/cell table on `object_id`, and every one of these tables
  — main, structure, Nellie — can be selected as a classification input.

  On 100 timepoints of Tom20 (71x741x701, 4.23 s per frame), 79% of the organelles in the last
  frame share a lineage with one in the first with the defaults (4% share a track), at ~0.55 s
  per timepoint. Raising the speed limit or the gap links more (30 um/min: 82%; gap 2: 81%); a
  minimum overlap of 0.1 or a speed limit of 8 um/min links fewer (75%, 78%).
- **Export Nellie features** (`seg_nellie_features`) runs Nellie's hierarchical feature
  extraction on each timepoint. The features step collects its organelle, branch and image
  tables into `features_nellie_organelles.csv`, `features_nellie_branches.csv` and
  `features_nellie_image.csv`.

BFS2 does not use Nellie's own tracking (marking, Hu-moment tracking, voxel reassignment): it
runs the whole series at once through memory-mapped intermediates, which on 100 timepoints of
71x741x701 grew past 150 GB, and in Nellie 1.0.4 its GPU path raises in `hu_tracking.py`.
Nellie's motility features depend on it, so they are replaced by the per-track motility above.

If the final output is poor, start by fixing the earliest stage that looks wrong:

- bad filter response -> tune filter radius / sensitivity
- good filter response but noisy masks -> tune labelling
- good organelle masks but bad branch topology -> tune networking

## Before Tuning Parameters

Do these first:

1. Pick the correct structure input source.
   - Try `Fixed Offset Corrected`, `Label Free`, or denoised variants depending on which image best isolates the structure.
2. Pick the correct structure channel(s).
   - `seg_structure_channels` selects one or more fluorescence channels; each selected channel gets its own masks (`<scene>_C<ch>_T<tp>_...`). Use the channel that actually contains the target structure.
   - Masks are written per input and engine, `segmented/<input folder>_<engine>/<scene>/`, so Nellie, MegaSeg and SubCellSeg (`seg_structure_model`) runs on different inputs sit side by side instead of overwriting each other.
3. Verify voxel sizes.
   - `voxel_xy_um` and `voxel_z_um` must be correct. Nellie uses physical radii in um, not raw pixels.
4. Tune `organelle` labels before `branch` labels.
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

- Removes connected components smaller than a sphere of this radius (0.25 um -> 0.065 um3).
- It runs *before* Nellie's final 3-voxel boundary smoothing, which shrinks objects, so objects
  below it survive: on Tom20 T1 the defaults keep 157 objects under 0.05 um3, and lowering this
  to 0.15 um changed nothing. `seg_nellie_min_volume_um3` (below) is the working speck filter.

Use it when:

- You see many tiny false organelles: increase it.
- Small true organelles disappear: decrease it.

#### `seg_nellie_min_volume_um3`

- For 3-D images, drops organelle and branch objects smaller than this volume (default 0.1 um3)
  before the masks are saved, so masks, tracks and BFS2 feature tables all leave them out. 0 keeps
  every speck. A 2-D (YX) image is not filtered: it has no Z thickness, and an area is not a volume.
- The default equals `seg_nellie_track_min_volume_um3`, so every saved object can be tracked.
- On Tom20 at the tuned defaults, 0.1 removes 10-13% of organelle objects (99-145 per frame) and
  ~0.1% of the volume; 0.05 would remove 6-9%, 0.2 would remove 17-22%.
- It runs on the organelles right after Nellie labels them, before Nellie's network and feature
  steps, so branches, skeletons and every Nellie feature come from the kept organelles only (the kept
  labels are renumbered 1..N; Nellie's feature step fails on label gaps). A branch of a kept organelle
  that is itself under the floor leaves the saved branch mask and Nellie's branch table.

#### `seg_nellie_label_threshold`

- Despite the name, an **intensity pre-mask**, not the instance threshold: voxels below this raw
  intensity are zeroed in the Frangi image before Nellie picks its cutoff (see "How Nellie picks
  the instance threshold" below).
- It can only remove voxels. Lowering it never recovers dim structure.

Use it when:

- Bright background texture is being segmented and a raw-intensity floor would exclude it.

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

### Where the time goes (Tom20, 71x741x701, one timepoint)

| Step | Seconds |
|---|---|
| Frangi filter + labelling | ~1.7 |
| Network, floor + debris filter, saving masks | ~4.1 |
| Nellie features (`seg_nellie_features`): branch, organelle, image | ~12.5 |
| **Total with Nellie features / without** | **~18 / ~6** |

Nellie's organelle solidity builds a 3-D convex hull per organelle, and skimage then tests every voxel
of its bounding box against every hull facet in a Python loop. At the tuned max radius (larger
objects) that loop was ~20 s of a ~33 s timepoint. BFS2 swaps it, during Nellie's feature step only,
for the same test as chunked matrix products, on the GPU when available: ~50x faster (3.6 ms against
~180 ms per organelle), with identical results (same hull masks; every organelle column equal).

Nellie's own features are the expensive part and are off by default: BFS2's per-object and
per-nucleus/cell structure features do not need them.

### `seg_nellie_workers`

Timepoints Nellie segments at once, each in its own process (`1` by default, a number, or `auto`).
On a GPU it does not help: the GPU steps queue across processes, and 8 workers took 153 s for 8
Tom20 timepoints against 156 s for one. Raise it when Nellie runs on the CPU (`seg_nellie_device=cpu`),
where each worker gets its share of the cores (without that cap, 8 workers ran slower than one).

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

### Dim stretches split mitochondria into pieces

Try, in this order (measured on Tom20, see "Tuning study" below):

1. Increase `seg_nellie_filter_max_radius_um` (1.75 by default; 2.0 fragments less, merges more)
2. Then `seg_nellie_filter_frob_thresh_division` (4 by default; 8-16 adds mostly halo)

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

## Removing debris outside the cells: `seg_structure_debris_filter`

`cell` (default), `nuclei` or `none`. Structure objects, MegaSeg and Nellie alike, that touch no
object of that compartment's Cellpose masks are dropped before the masks are saved, together with
the volume floors, so they never reach tracking, BFS2 features or Nellie's tables. Objects partly
inside a cell are kept: label-free cell masks are imperfect at the edges, and ~7% of Tom20 objects
straddle one. Use `nuclei` for datasets segmented without cells.

The masks are the project's own Cellpose masks for the scene (`segmented/<folder>/<scene>/`,
`*_C<ch>_*_cp_masks*.tif`, with `lf_nuclei_channel_index` / `lf_cell_channel_index` for a label-free
folder). The filter needs exactly one folder holding them and a mask per timepoint; with none, or
several segmentation runs side by side, it is skipped with a warning rather than guessing. Run
Cellpose segmentation before structure segmentation (Run Segmentation does this).

On Tom20 T1, `cell` plus the 0.1 um3 floor keeps 907 of 1,150 Nellie organelles (243 dropped: 145
specks and ~98 objects outside every cell). Over the previous run's tables, objects outside cells and
nuclei were 8.4% of Nellie organelles (3.5% of the volume, median 0.34 um3 against 0.70 inside) and
41.7% of MegaSeg objects (1.3% of the volume, nearly all specks).

## How Nellie picks the instance threshold

Read from Nellie 1.0.4 (`nellie/segmentation/filtering.py`, `labelling.py`):

1. **Filter.** At several smoothing scales from `seg_nellie_filter_min_radius_um` to
   `seg_nellie_filter_max_radius_um`, Nellie computes the Hessian and scores each voxel's
   tubeness (Frangi vesselness). Voxels whose Hessian Frobenius norm is below an automatic cutoff
   (triangle/Otsu, divided by `seg_nellie_filter_frob_thresh_division`) score 0. A dim segment of a
   tubule has weak local contrast, so it scores low or 0.
2. **Label.** The instance threshold is applied to that tubeness image, never to intensity:
   `min(triangle, Otsu)` of the log10 non-zero scores, recomputed for every frame. No setting in
   Nellie, its napari plugin or BFS2 changes this cutoff directly.
3. Holes are filled, voxels are connected in 3-D (26-connectivity), objects below the
   `seg_nellie_label_min_radius_um` sphere are dropped, then the mask is smoothed (3-voxel mean,
   > 0.5) and relabelled. The smoothing cuts necks 1-2 voxels thick, so a dim, thin stretch between
   two brighter parts splits one mitochondrion into two objects.

So fragmentation is tuned indirectly: a larger max radius smooths across dim necks before the
threshold, and a larger divisor lets weak voxels keep a score.

## Tuning study: Tom20 mitochondria (lattice, 71x741x701, 0.1625 x 0.1625 x 0.3 um)

The defaults `seg_nellie_filter_max_radius_um = 1.75` and `seg_nellie_filter_frob_thresh_division = 4`
come from this study. The Nellie plugin's own defaults (1.0 and 2) captured only 39% of the Tom20
signal that MegaSeg segments and split about a fifth of the mitochondria. **The final choice is a
human judgement:** the numbers below frame the trade-off between splitting and merging, and a
person has to look at the masks over the intensity to decide which errors matter for the analysis.

### Method

Each setting is one Nellie run on a single timepoint (6-8 s), scored three ways:

- **Groups split**: pieces lying within about one voxel of each other (xy) are grouped; the share of
  groups holding two or more instances. Needs no reference.
- **Against MegaSeg** (threshold 0.5, connected components as objects), an independent segmentation:
  - *split*: share of MegaSeg objects of at least 0.2 um3 that Nellie breaks into two or more pieces;
  - *merged*: share of Nellie objects spanning two or more MegaSeg objects;
  - *outside*: share of Nellie voxels where MegaSeg sees background (halo, or structure MegaSeg misses);
  - *covers*: share of MegaSeg's volume Nellie captures.
- **By eye in napari**: every variant as a labels layer over the intensity, hovering an object to read
  its volume, toggling variants on the same mitochondria.

MegaSeg is a reference, not ground truth. Its largest connected object held 66% of its volume at
T1 (the touching network fuses), so *merged* undercounts merges inside that network.

### Coarse grid (T1)

| Variant | Objects | Total um3 | Median um3 | Groups split | Covers MegaSeg |
|---|---|---|---|---|---|
| plugin defaults (1.0, div 2) | 1,927 | 2,984 | 0.63 | 20.7% | 38% |
| div 4 | 1,884 | 3,414 | 0.72 | 20.8% | 44% |
| div 8 | 1,898 | 3,629 | 0.77 | 21.1% | 47% |
| div 0 (Frobenius cutoff off) | 2,334 | 3,868 | 0.56 | 18.0% | 50% |
| max radius 1.5 | 1,366 | 4,534 | 0.80 | 16.5% | 59% |
| max radius 1.5, div 8 | 1,346 | 5,764 | 1.34 | 17.8% | 75% |
| min object radius 0.15 | 1,928 | 2,984 | 0.63 | 20.6% | 39% |

Max radius does most of the work. The divisor alone adds volume without joining pieces.

### Fine grid around max radius 1.5 / div 8 (T1)

| Max radius | Div | Objects | Covers | Split | Merged | Outside |
|---|---|---|---|---|---|---|
| 1.0 (plugin) | 2 | 1,927 | 38% | 22.1% | 0.3% | 1% |
| 1.25 | 4 / 8 / 16 | 1,488-1,569 | 56-58% | 16.3-16.5% | 1.8-2.1% | 6-10% |
| 1.5 | 4 | 1,323 | 62% | 15.5% | 2.5% | 9% |
| 1.5 | 8 | 1,346 | 65% | 14.7% | 3.6% | 14% |
| **1.75** | **4** | **1,150** | **67%** | **13.1%** | **3.5%** | **13%** |
| 1.75 | 8 | 1,154 | 70% | 11.8% | 5.4% | 18% |
| 2.0 | 4 | 1,045 | 70% | 11.6% | 4.8% | 17% |
| 2.0 | 16 | 1,080 | 74% | 9.8% | 7.8% | 26% |

At a fixed radius, raising the divisor from 4 to 16 buys little splitting improvement and adds
halo (*outside* up 4-9 points). 1.75 / 4 beats 1.5 / 8 on every column.

### Other timepoints

| Variant | T50 split / merged / outside | T100 split / merged / outside |
|---|---|---|
| plugin defaults | 24.0 / 0.1 / 0.5% | 20.4 / 0.2 / 0.6% |
| max radius 1.5 | 21.5 / 0.2 / 3.3% | 15.9 / 1.2 / 3.4% |
| max radius 1.5, div 8 | 18.6 / 1.1 / 6.0% | 13.0 / 2.4 / 11.2% |
| **max radius 1.75, div 4** | **19.3 / 0.8 / 7.0%** | **12.6 / 1.8 / 9.0%** |
| max radius 2.0, div 4 | 18.3 / 1.4 / 9.7% | 11.6 / 2.3 / 11.6% |

The ranking holds across the movie; merging stays lower later on than at T1.

### The judgement calls

- **Max radius 1.5 (div 2) versus max radius 1.5, div 8** was the hardest by eye: 1,366 objects,
  16.5% groups split, median 0.80 um3, against 1,346 objects, 17.8%, median 1.34 um3. Div 8 makes each
  mitochondrion fuller (larger median, more coverage) at the cost of halo and slightly more merging;
  div 2 keeps tighter outlines. Neither was clearly right, which is why neither is the default.
- **Max radius 2.0, div 4** looked best at keeping mitochondria whole (11.6% split at T1) and is the
  setting to try when fragmentation matters more than separating touching mitochondria, for example
  per-organelle volume or length. It merges more (4.8%) and bleeds further (17% outside).
- **Max radius 1.75, div 4** was chosen as the default: fewer splits than 1.5 / 8 with the same
  merging and less halo, and between the two judgement cases above.

### MegaSeg

- `megaseg_threshold` barely matters: MegaSeg's probabilities sit near 0 and 1, so 0.3-0.6 changes
  total volume by only 7,535-8,012 um3 at T1. Keep 0.5.
- `megaseg_min_volume_um3` (default **0.1**) removes MegaSeg's specks, connected objects of 1-25
  voxels, before the mask is saved:

  | Floor | T1 removed (of 724) | Volume | T50 (of 650) | T100 (of 1,141) |
  |---|---|---|---|---|
  | 0.05 um3 | 128 | 0.04% | | |
  | **0.1 um3** | **167 (23%)** | **0.07%** | **206 (32%), 0.09%** | **618 (54%), 0.24%** |
  | 0.2 um3 | 226 (31%) | 0.19% | | |
  | 0.5 um3 | 341 (47%) | 0.72% | | |

  0.1 was chosen by eye: the objects it removes are specks, not mitochondria. It needs `voxel_xy_um`
  and `voxel_z_um`, and is skipped with a warning without them.
- Nellie got the same floor, `seg_nellie_min_volume_um3` = 0.1 (see its entry above): its own
  minimum radius does not remove specks.
- MegaSeg fragments less than Nellie (7.6% of groups split at T1) but fuses touching mitochondria:
  one object held two thirds of its volume. Its per-object features describe that network more than
  single mitochondria.

### Repeating the study on new data

1. Pick one representative timepoint and run Nellie on it with each candidate setting (one run is
   seconds; a 3 x 4 grid is under two minutes), writing each variant to its own folder.
2. Run MegaSeg on the same timepoint once, and label its mask into connected objects as a reference.
3. Score each variant with the metrics above, and put every variant in napari as a labels layer
   over the intensity, with each object's volume attached so hovering shows it.
4. Look at the same mitochondria across variants. Decide which errors matter for your question
   (split pieces inflate counts and shrink per-object volume; merges hide individual organelles).
5. Check the chosen setting on two more timepoints before running the series.

## Notes

- BFS2 exposes these settings to the API, params CSV, and Streamlit structure-segmentation UI.
- For headless runs, edit `processing_parameters.csv` using the `seg_nellie_*` keys.
- Start from defaults and change only a few parameters at a time.
- BFS2's `seg_nellie_filter_max_radius_um` (1.75) and `seg_nellie_filter_frob_thresh_division` (4)
  defaults differ from the Nellie napari plugin's (1.0 and 2); see "Tuning study" above. Projects
  whose CSV already carries the old values keep them.
