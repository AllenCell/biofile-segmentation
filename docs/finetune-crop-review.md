# Curating Crops for Cellpose Fine-Tuning

`bfs train` learns whatever its masks show it. A mask that holds two nuclei teaches the model to
merge, a nucleus cut into pieces teaches it to split, and a mask that leaks a thin strip along its
neighbour teaches it to leak. Masks with merges, splits or leaks must not be trained on. PR #833
stopped Cellpose's flow targets leaking across touching nuclei at training time, but it cannot fix
a mask that is itself wrong.

Three commands turn a segmented, ideally tracked, timelapse into a small set of verified training
crops:

| Step | Command | What it does |
|---|---|---|
| 1 | `bfs make_train_crops` | Cuts candidate 3-D crops from images + label masks, screens out likely merges/fragments, cleans contact spurs |
| 2 | `bfs review_train_crops` | Opens each crop in napari to accept, reject or fix it; every edit autosaves |
| 3 | `bfs stage_train_crops` | Copies only the **accepted** crops, with your edited masks, into a folder `bfs train` reads |

The tool was built for, and every number on this page was measured on, the Liberali mouse intestinal
organoid timelapse (voxel 2.0 x 0.26 x 0.26 um, denoised H2B nuclei, curated lineage ground truth).

## Step 1 — Cut candidate crops

```bash
bfs make_train_crops \
  /project/preprocessed/FixedOffsetCorrected_Denoised_Crop/fused.ome_S0 \
  /project/tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0 \
  /project/finetune/candidates \
  --project /project --channel 0 \
  --t-first 7 --t-last 300 \
  --lineage-csv /project/lineage_edits/final/lineage.csv \
  --extra-channel-dir /project/preprocessed/FixedOffsetCorrected_Crop/fused.ome_S0 --extra-channel 1
```

- **Images and masks** are per-timepoint TIFFs paired by their `_T<n>` token. Pass the image the
  model will segment (for example the denoised nuclear channel). `--channel` keeps only `_C<n>_`
  files when a folder holds several channels.
- **Frame range** (`--t-first`/`--t-last`, inclusive). Keep the frames you will test the fine-tuned
  model on outside it. The Liberali set trained on T7–T300 and held out T301–T600.
- **Voxel size** comes from `--voxel-z-um`/`--voxel-xy-um`, or from the project's
  `processing_parameters.csv` (`voxel_z_um`, `voxel_xy_um`) with `--project`. It is recorded in
  `candidates.csv`, so the later commands do not need it again.
- **Tracked masks** (labels consistent across frames; detected automatically when every mask
  filename contains `_tracked`, or force with `--tracked`/`--notracked`) enable the volume screen: a
  crop is skipped when any whole nucleus in it is outside 0.55–1.6x its own track's median volume
  over the frame range, which is usually a merge or a fragment. A dividing mother (its last two
  frames) or new daughter (its first two) is exempt. Untracked masks skip the screen; the reviewer
  catches those cases instead.
- **`--lineage-csv`** (columns `track_id`, `parent_id` and either `first`/`last` per track or a
  `timepoint` per detection, which is the tracker's per-object table) marks dividing nuclei. The pick
  then takes 8 division crops first and spreads the rest evenly over time (`--n`, default 48).
- **Crop shape.** Frames up to `--whole-frame-until` are one crop of every object (the Liberali set
  used 60, while the organoid was small). Later frames are split into spatial groups of at most
  `--max-objects` nuclei (default 6), halving along the wider of y and x, boxed with a 2 x 16 x 16
  voxel margin. The box also holds neighbours, so a crop typically has about twice that many masks.
  Labels are renumbered 1..n per crop.
- **The extra channel** (for example a membrane marker) is written as `<stem>_c1.tif` for the
  reviewer only. It is never trained on.

### Contact-spur cleaning

Cellpose's flow following can hand a nucleus a 1–2 voxel strip along its neighbour's border. Every
crop is cleaned before you see it (`--noclean` turns this off). In each z plane, each mask is opened
with a radius-2 disk. A piece the opening removes is a spur when it touches another nucleus. It goes
to the neighbour it shares the most border with in that plane when it fits that neighbour's shape
(at least half of it survives the same opening of the neighbour plus the piece). Otherwise it is an
interface sliver and becomes background. Pieces that touch only background are kept, so ordinary
rough edges do not shrink. The pass repeats until nothing changes, at most 4 times. On the 48
Liberali crops the passes changed 13567, 812, 177, 170 and then 0 voxels. Finally a detached 3-D piece
smaller than 10% of its nucleus's largest piece goes to the neighbour it touches most, or to
background.

Output per crop: `<stem>.tif`, `<stem>_masks.tif` (cleaned), `<stem>_masks_removed.tif` (every
moved voxel, labelled with the nucleus it came from), optional `<stem>_c1.tif`. The folder also
gets `candidates.csv` (frame, box, nuclei, division objects, `split_labels` = labels still in two
pieces, spur voxels, voxel size) and `cleaning.csv` (per nucleus).

## Step 2 — Review

```bash
bfs review_train_crops /project/finetune/candidates
```

The reviewer opens at the first crop without a verdict, on the z plane with the most mask, with
the masks layer in pick mode (the eyedropper). It shows the image, the extra channel (hidden), the
cleaning layer (hidden; orange = given to a neighbour, red = sent to background), a `split seeds`
points layer and the masks. The side panel lists labels the 30% trim would shrink by more than 15%
(possible leaks into haze, nuclei of at least 500 voxels) and labels left in two pieces by cleaning.

**Judge the whole crop.** Accept only if every nucleus is one object that follows its own boundary:
no two nuclei in one mask, no nucleus split into pieces, no mask leaking into a neighbour or the
background, and no missed nucleus. Masks cut by the crop edge are fine. A dividing nucleus is fine if
each mask holds one chromatin mass (one daughter). Fix what you can, then accept; reject what you
cannot fix.

A typical pass over one crop:

1. Step through z. Check the possible-leak and two-piece lists in the panel first.
2. Pick a bad nucleus with the eyedropper, then fix it with the keys below. Each edit saves at once.
3. If a nucleus has no mask, click it with the eyedropper and press Shift-N.
4. Press K (accept), J (reject) or U (unsure). Add a comment if it helps. The reviewer moves to the
   next crop.

| Key | Action |
|---|---|
| K / J / U | Accept / reject / unsure, then next crop |
| N / H | Next / previous crop |
| W | Show / hide the masks |
| Shift-F | **Grow** the selected nucleus by one voxel all round in every plane, into empty voxels only (never another nucleus's), closed with a radius-3 disk so a notch fills in. Press again to grow more |
| Shift-Z | **Grow in z**: on the empty plane just above or below the nucleus, fill it with the nearest plane's footprint shrunk by one voxel. On a plane the nucleus already covers, both ends grow by one plane |
| Shift-N | **New nucleus** at the last eyedropper click: empty voxels connected to the click, brighter than 35% of the way from background to the local peak, within 8 um, smoothed. The new label is selected so you can shape it |
| Shift-D | **Shrink** by one voxel all round in every plane, keeping the main body. A strand reaching into a neighbour falls away once its neck is eroded through. Then grow the neighbour into the freed voxels with Shift-F |
| G | **Trim** to the bright core: keep voxels above 30% of the nucleus's own brightness on a strongly smoothed image. Dips narrower than about 6 voxels are not cut in, so a notch filled by Shift-F stays filled. Press again to cut at 35, 40 … 80%, always from the mask you started trimming. After 80%, each press is a one-voxel shrink |
| Shift-G | **Undo** the selected nucleus's last grow, shrink, trim or split (repeat to go further back) |
| Shift-S | **Split** the selected mask in two along its intensity saddle in 3-D. The seeds are the two thickest, brightest bodies at least 2.5 um apart. To choose them yourself, add two points to `split seeds` inside the mask first. The second part gets a new label. A saddle shallower than 15% is flagged for checking |
| Shift-M | **Merge**: select the first nucleus and press Shift-M, then select the second and press Shift-M. The second becomes the first. The merge box in the panel does the same from two typed label numbers |
| Q | Mark the selected nucleus **bad** (recorded in `bad_labels`) |

napari's own paint and eraser tools also edit the masks layer. Every key also has a button. The keys
avoid napari 0.9's defaults (A B E F L M P R T V X Z).

**Saving.** Every change to the masks is written to `<stem>_masks_edited.tif` when you make it, when
you leave the crop, every 20 s (brush and eraser edits too) and when the window closes, whatever the
verdict. If every edit is undone, the file is removed. Reopening a crop loads your edits. Verdicts
are appended to `review.csv` (`verdict`, `comment`, `edited`, `ops` = the operations applied,
`bad_labels`, `saved_at`). Each verdict adds a row, and the last row for a crop is the one that counts.

### Measured behaviour (Liberali organoid)

- **Trim at 30%** leaves a normal nucleus with a median 98% of its voxels, so G removes haze, not
  nucleus. The smoothing (in-plane sigma 2) makes the cut follow the brightness falloff rather than
  local dips.
- **Grow's radius-3 closing** refills a notch about 3 voxels deep in one press 76 times out of 116.
  A radius-2 closing managed 37.
- **Split seeds** scored by distance-to-edge x brightness split 160 of 209 joined touching pairs
  correctly. Brightness alone split 111.
- **New nucleus at 35%** of the background-to-peak range was the best threshold measured.
- The in-plane radii (grow, shrink, trim, spur cleaning) are in voxels and were tuned at 0.26 um
  xy. The split separation and the new-nucleus radius are in micrometres and use your voxel size.

## Step 3 — Stage and train

```bash
bfs stage_train_crops /project/finetune/candidates /project/finetune/train_v1
```

For every crop whose **last** verdict is `accept`, this copies `<stem>.tif` and `<stem>_masks.tif`.
The mask is your `<stem>_masks_edited.tif` when it exists, else the cleaned mask. Rejected, unsure
and unreviewed crops are left out. `manifest.csv` records stem, frame, nuclei, mask source and the
sha256 of both files, so a model traces back to the exact masks it learned from. The output folder
must be new or empty, so an earlier training set is never overwritten.

Then train on all three planes with the anisotropy of your voxels. The command prints the value to
use:

```bash
bfs train \
  --dataset-dirs /project/finetune/train_v1 \
  --planes YX,YZ,XZ \
  --anisotropy 7.6923 \
  --min-objects-per-slice 1 \
  --base-model cpsam --model-name organoid_nuclei_v1 \
  --output-dir /project/finetune --gpu
```

- `--anisotropy` is `voxel_z_um / voxel_xy_um` (2.0 / 0.26 = 7.69 for the Liberali data). It governs
  how the YZ/XZ slices are resampled.
- `--min-objects-per-slice 1`: crops are small and sparse, and the default of 2 drops many valid
  edge slices.

See [Fine-Tuning Cellpose Models](cellpose-finetuning.md) for the rest of `bfs train` (evaluation,
slice selection, using the model).
