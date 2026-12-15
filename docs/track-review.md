# Tracking case review in napari

`bfs review-tracks` steps through a CSV of tracking cases, such as proposed divisions,
tracks that start without a parent, or identity breaks. Each case is shown in napari at
its own frame and position, with the tracker's mask for that case selected. You record a
verdict, a class and notes, and they are written back to the CSV. Images, masks and
`tracking_data.json` are read lazily and are never modified.

This command generalizes the viewer used to curate the Figure 5 lattice tracking
reference. In that curation the BFS and HOCT proposals were reviewed case by case, and
mixed sheets held cases from both trackers. Here the dataset, voxel size, trackers and
case sheet all come from a manifest, so the same review works for any BFS (or CTC-format)
tracking run.

```bash
bfs review-tracks review.json --build-cases                     # write the case sheet from the run
bfs review-tracks review.json --validate                        # check everything, no Qt
bfs review-tracks review.json                                   # edit the case sheet in place
bfs review-tracks review.json --annotations-file mine.csv       # keep your verdicts in a copy
bfs review-tracks review.json --row 12                          # start at case 13
```

`--validate` loads every layer's file list, reads the header of every frame's file,
checks that each case lies inside the run's frames and volume, reads each tracker's
lineage and creates the working CSV. Napari is only needed to open the viewer.

The viewer runs from a native Windows install, so WSL is not needed. Under WSL, BFS tells
Mesa to render with the GPU (`GALLIUM_DRIVER=d3d12`); without it napari falls back to
software OpenGL and a full-size volume is very slow. Set `GALLIUM_DRIVER` yourself to
override.

## From a BFS project to a review

`bfs make-review-cases` writes the case sheet and the manifest for one tracked scene, so
you can start a review without writing either file by hand.

**1. Find the three inputs in the project folder.**

| Input | Where it is |
| --- | --- |
| Tracked masks | The scene's folder under `<project>/tracked/`. It holds the `*_tracked.tif` masks and `tracking_data.json`. |
| Image | The scene's folder under `<project>/preprocessed/`, with the per-timepoint TIFFs that were segmented. An OME-Zarr store also works. |
| Voxel size | The `voxel_z_um` and `voxel_xy_um` rows of `<project>/configs/processing_parameters.csv`. |

The image must have the same `Z,Y,X` shape as the masks. If the project cropped the
volume, use the cropped image, not the original.

**2. Write the case sheet and the manifest.** Give the masks folder, the image folder and
an output folder, in that order:

```bash
bfs make-review-cases \
  "<project>/tracked/<preprocessing>/<scene>" \
  "<project>/preprocessed/<preprocessing>/<scene>" \
  "<project>/track_review/<scene>" \
  --voxel-z-um 0.29 --voxel-xy-um 0.108 \
  --image-pattern "*_C1_T*.tif"
```

On Windows, type the command on one line, without the backslashes. `--image-pattern`
picks one channel when the image folder holds several. Without it every `*_T*.tif*` file
is taken, and a folder with two channels is refused with `Two files for T...`.

The command writes `cases.csv` and `review.json` to the output folder and prints the
number of cases. It then checks them the way `bfs review-tracks --validate` does. If that
check fails, for example because the image has another shape than the masks, it reports
why and leaves no files behind. It never overwrites a `cases.csv` or `review.json` that is
already there, because that sheet may hold verdicts. Use a new output folder instead.

The sheet has one row for each of these:

| `case_type` | What it is | Where the case is shown |
| --- | --- | --- |
| `division_candidate` | A division the run recorded: a track with daughters. | On the mother, in her last frame before the daughters appear. Alt+O jumps to the daughters' first frame. |
| `new_id_without_parent` | A track that starts after the first frame and has no parent. It can be a division the tracker did not link, a nucleus whose track broke and got a new ID, a nucleus that entered the field, or a fragment. | On the track's first frame. Alt+O shows the frame before. |

This sheet leaves out single-child links and track ends, and it does not rank the cases.
`bfs review-tracks review.json --build-cases` writes the full, ranked sheet for the same
manifest; see [Building the case sheet](#building-the-case-sheet).

The sheet lists only what the run recorded. An error that leaves no such record, such as
two nuclei that swap IDs, is not in it. Add a row for it by hand (see
[Case CSV](#case-csv)); only `timepoint` and the position are required.

**3. Review.**

```bash
bfs review-tracks "<project>/track_review/<scene>/review.json"
```

To keep the generated sheet unchanged, for example when several people review the same
cases, give each reviewer their own file with `--annotations-file`.

**4. If the data moves.** `review.json` holds the full paths of the masks and the image.
After moving them, or to review on another computer, edit those two paths (see the note on
Windows paths in the [example](#example-the-figure-5-lattice-review)). `cases.csv` can stay as it is.

## Manifest

A JSON file. Relative paths are relative to the manifest.

```json
{
  "cases": "ANNOTATE_DIVISIONS.csv",
  "voxel_z_um": 0.145,
  "voxel_xy_um": 0.145,
  "image": {"path": "preprocessed/stitched_with_metadata_S0", "pattern": "*_C1_T*.tif", "name": "H2B denoised"},
  "trackers": {
    "BFS": {"masks": "tracked/stitched_with_metadata_S0"},
    "HOCT": {"masks": "hoct/stitched_with_metadata_S0", "tracking_json": "hoct/stitched_with_metadata_S0/tracking_data.json"}
  },
  "segmentation": {"path": "segmented/ruleE_bridgefix_merged", "pattern": "*_cp_masks.tif*"},
  "compare": {"masks": "testing/OTHER_RUN"},
  "ctc_origin": 100,
  "classes": ["real_division", "missing_parent_link", "segmentation_fragment", "unsure"]
}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `cases` | yes | The case CSV (see below). |
| `voxel_z_um`, `voxel_xy_um` | yes | Voxel size in microns. Anisotropic voxels are fine. |
| `image.path` | yes | A folder of per-timepoint `Z,Y,X` TIFFs (`..._T0123...`), or an OME-Zarr store. |
| `image.pattern` | | Glob for the TIFFs (default `*_T*.tif*`). Use it to pick one channel, e.g. `*_C1_T*.tif`. |
| `image.channel`, `image.first_timepoint` | | OME-Zarr only: the channel index (default 0), and the timepoint of the store's first frame (default: the masks' first frame). |
| `trackers` | yes | One or more trackers. `masks` is a folder of BFS `*_tracked.tif` masks, or CTC `mask###.tif` (in `RES/` when present). `tracking_json` defaults to `<masks>/tracking_data.json`. |
| `segmentation` | | The input segmentation. The viewer selects the label that overlaps the case's mask most, and records it in `seg_label` the next time the sheet is saved. |
| `compare` | | Another run's masks, as a hidden layer. |
| `ctc_origin` | | Timepoint of CTC `mask000.tif` (default 0). Not used for `_T` file names. |
| `classes` | | Choices for `annotation_class` (default: the Figure 5 classes). A blank choice is always first. |

Every layer must cover every mask frame, and every layer must have the same volume shape
as the masks. If any layer doesn't, validation names it. A typical case is an image
that was cropped differently from the masks. Point at the image the masks were made from.
The shape is checked on every frame, so a single frame of another shape is named with
its file. The frames of a layer may differ in pixel type: BFS tracked masks are 16-bit
until a track ID passes 65535, and the layer is then shown in the wider type.
The first tracker's masks must not skip a frame.

## Building the case sheet

`--build-cases` writes the CSV named by `cases` from each tracker's `tracking_data.json`.
It validates the rows against every layer first, so a manifest error leaves no sheet
behind. It refuses when the sheet, its `_autosave.csv`, or the `--annotations-file` (or
its autosave) already exists, because those may hold verdicts and the review would open
them instead of the new sheet. The run's first and last frames come from the tracker's
masks.

A manifest written by `bfs make-review-cases` already has its `cases.csv`. To build the
full sheet for it, first set `cases` in `review.json` to a new file name, for example
`cases_full.csv`.

Every lineage event becomes one row, so a reviewed sheet covers the whole run:

| `case_type` | Event | Row's frame |
| --- | --- | --- |
| `division_candidate` | A track with two or more children. | The mother's last frame. |
| `continuation_relabel` | A track with exactly one child, usually one nucleus split across ids. | The parent's last frame. |
| `new_id_without_parent` | A track that starts after the first frame with no parent. | Its first frame. |
| `track_end` | A track that ends before the last frame with no children. | Its last frame. |

Flags raise a case to `priority` 1 and are listed in `flags`; they never remove a case.

- **Divisions** are flagged when the daughters' volume is outside 0.85–1.15× the
  mother's, when there are more than two daughters, when the daughters do not appear in
  the frame right after the mother's last one, or when a daughter lasts under 3 frames.
- **Single-child links** are flagged when the child does not appear in the frame right
  after the parent's last one, or when it holds under 0.7× the parent's volume, which
  suggests a division that lost a daughter.
- **Merges**, where a track has more than one parent, are flagged on each parent's row.
- **Parentless starts** are flagged when a track ended within 1.5 nucleus diameters in
  the 3 frames before, which suggests a dropout or relabel, and when the new track lasts
  under 3 frames.
- **Track ends** are flagged when a new track starts nearby within the next 3 frames,
  and when a track that started after the first frame lasts under 3 frames.

Unflagged divisions, links and starts are `priority` 2; unflagged ends are `priority` 3.
Rows are sorted by priority, then frame. `compare_with` names the frame Alt+O shows:
the daughters' or the child's first frame, or the frame after a track ends.

On the Figure 5 lattice run, the sheet holds 151 cases. That covers all 76 cases of the
published BFS review and every BFS event in its `coverage_audit.csv`, with the same case
IDs and frames.

## Case CSV

One row per case. Only these columns are read:

| Column | Meaning |
| --- | --- |
| `timepoint` | Acquisition timepoint (the `_T` number, or `ctc_origin` + CTC index). |
| `z`, `y`, `x` | Position in voxels, or `z_um`, `y_um`, `x_um` in microns. |
| `tracker` | Which tracker the row belongs to. Required when the manifest lists more than one. Track IDs and mask labels are only compared within that tracker. |
| `track_ids` | Space- or comma-separated track IDs. The first one found at the shown frame picks the mask label. |
| `mask_label` | The mask label at the case's own frame, if it differs from the track ID. |
| `compare_with` | A mask file name whose timepoint is the context frame for Alt+O. Without it, Alt+O shows the previous frame. |
| `open_mask` | The mask file the case was found in. If any of these paths names a different run folder than the manifest's masks, validation warns and lists those folders. Track IDs differ between runs, so those rows would select unrelated labels. |
| `question`, `evidence`, `status`, `case_type`, `prior_notes` | Shown read-only in the dock. |

These columns are editable. Any that are missing are added: `verdict`, `notes`,
`annotation_class`, `confirmed_parent_track_id`, `confirmed_daughter_track_ids`,
`previous_identity_track_id` and `actual_division_timepoint`. Other columns are kept
as they are.

## Shortcuts

| Shortcut | Action |
| --- | --- |
| N / Alt+Right | Next case |
| Alt+Left | Previous case |
| G / X / C / Alt+U | Verdict good / bad / clear / unsure (saves) |
| Alt+O | Context frame and back |
| Shift+S | Show only the selected label |
| Ctrl+S | Save |

Letters typed into a text field stay text, capitals included. A held key runs its action once.

## Saving

The sheet is saved when you move to another case, set a verdict, press Ctrl+S, or close
the window. Looking at cases without changing a field does not write the sheet. Each save
writes a temporary file and then replaces the sheet. Before the first save, the original
is copied once to `<sheet>.before-review.bak`.

If the sheet is locked, as Excel locks an open CSV on Windows, the save goes to
`<sheet stem>_autosave.csv`. That file is reopened from then on, so no verdicts are lost.
If that file is locked as well, the save fails and no other file is written: close it in
the other program and save again.

When a save fails, the reason is shown in the status bar and on the canvas. The reviewer
stays on that case and the window stays open. The changes are kept and are written by the
next save that succeeds.

With `--annotations-file`, that file is seeded from `cases` the first time and edited
from then on. The case sheet itself is never touched.

## Example: the Figure 5 lattice review

The Figure 5 sheets are in the BFS repository under `reproducibility/fig5_lattice/`.
The per-tracker review sheets, which have a `tracker` column, are in `review/bfs/`,
`review/hoct/` and `review/remaining/`. The curator sheets are in
`truth/annotations/ANNOTATE_*.csv`. Each sheet belongs to the run named in its
`open_mask` column. `review/bfs/annotations.csv` was made from the BFS run `pr777_lattice`
(200 frames, T100–T299). `review/review_run.json` records the sha256 of that run's
`tracking_data.json`. `truth/annotations/ANNOTATE_REVIEW_CORRECT.csv` was made from a
different run (`CORRECT_FULL`).

The run and its image are on the paper's VAST archive, under two different roots. `<mount>`
stands for the folder where that archive is mounted: the value of `$BFS_REPRO_VAST_MOUNT`,
or `\\allen\aics\bfs` on Windows. The manifest does not expand variables or `<mount>`, so
write that folder out in both paths:

| Layer | Folder under `<mount>` |
| --- | --- |
| BFS masks and `tracking_data.json` | `BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0` |
| Image, the denoised crop (`*_C1_T*.tif`) | `BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0` |

The voxel size is 0.14499 µm on every axis. Take the masks from `BFS_paper_2026_not_released`:
the folder of the same name under `BFS_paper_2026/CTC_Tracking_Data/` holds 62 of the 200
masks and no `tracking_data.json`, so it is not a run that can be reviewed.

In the manifest, a Windows path needs each backslash doubled (`"\\\\allen\\aics\\bfs\\..."`),
because a single backslash starts a JSON escape. Forward slashes also work
(`"//allen/aics/bfs/..."`).

```json
{
  "cases": "BFS/reproducibility/fig5_lattice/review/bfs/annotations.csv",
  "voxel_z_um": 0.14499219272808386,
  "voxel_xy_um": 0.14499219272808386,
  "image": {"path": "<mount>/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0", "pattern": "*_C1_T*.tif", "name": "H2B denoised"},
  "trackers": {"BFS": {"masks": "<mount>/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0"}},
  "ctc_origin": 100
}
```

`bfs make-review-cases` on this run writes 130 cases: 112 recorded divisions and 18 tracks
that start without a parent. They include all 76 cases of `review/bfs/annotations.csv`, at
the same frames and positions.

The Figure 5 OME-Zarr deposit (`Lattice_20260626_AICS61_H2B_stitched_TP100-299.ome.zarr`)
is the full stitched volume, not the crop the masks were made from. Validation therefore
refuses it as the image for these masks.
