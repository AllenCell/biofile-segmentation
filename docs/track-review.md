# Tracking case review

After a tracking run, a person should check the events the tracker recorded: the
divisions, the tracks that start without a parent, the single-child links and the tracks
that end early. BFS lists those events as a **case sheet** (a CSV, one row per case), and
gives two ways to go through it:

| | napari reviewer | Browser review page |
| --- | --- | --- |
| Command | `bfs review-tracks review.json` | open `cases.html` (written by `bfs make-review-cases`) |
| What you see | The full 3D volume and masks at the case's frame. You can scroll z and time, turn layers on and off, and look at the lineage. | One picture per case: six frames around the case, four views of each. Nothing to load. |
| Speed | Each case loads its frame from disk. | Quick for many cases: one key per verdict, and nothing to load. |
| Needs | BFS with napari on the computer that has the data. | Any browser. The folder can be copied to a computer without BFS. |
| Verdicts go to | The case sheet, saved as you go. | The browser, as you go; **Export CSV** downloads the sheet. |

Both edit the same columns, so you can do a first pass in the browser and open the
unclear cases in napari, or the other way round. Images, masks and `tracking_data.json`
are never modified.

```bash
bfs make-review-cases <tracked masks> <image> <output folder> --voxel-z-um Z --voxel-xy-um XY
                                                                # case sheet, manifest and page for one run
bfs review-tracks review.json                                   # review in napari, editing the sheet in place
bfs review-tracks review.json --annotations-file mine.csv       # keep your verdicts in a copy
bfs review-tracks review.json --html                            # (re)write the browser page for the sheet
bfs review-tracks review.json --validate                        # check everything, no Qt
bfs review-tracks review.json --build-cases                     # write the case sheet of a hand-written manifest
bfs review-tracks review.json --row 12                          # start napari at case 13
bfs review-tracks review.json --layout crops                    # napari layout: dock, keys or crops
```

`bfs review-tracks` generalizes the viewer used to curate the Figure 5 lattice tracking
reference, where the BFS and HOCT proposals were reviewed case by case and mixed sheets
held cases from both trackers. The dataset, voxel size, trackers and case sheet all come
from a manifest, so the same review works for any BFS (or CTC-format) tracking run.

## Step by step: from the first tracking run to a reviewed sheet

This walks through one scene of a BFS project, from the tracking run to a sheet with a
verdict on every case. `<project>` is the project's output folder.

### Step 1. Run tracking

Run tracking once, the way you normally do. Either works:

- **GUI**: open the project, go to the **Track** page, set the parameters and press
  **Save & Run Tracking**.
- **Command line**: `bfs track --params-csv "<project>/configs/processing_parameters.csv"`,
  or `bfs batch` with the tracking stage.

When it finishes, each tracked scene has a folder under `<project>/tracked/`, for example
`<project>/tracked/Denoised_Crop_3d_flows_tracked/P1_S0`. Check that it holds:

- one `*_tracked.tif` mask per timepoint, in which a nucleus keeps its track ID as its
  label, and
- `tracking_data.json`, the lineage: every track, its parent and its daughters.

The review reads these two things. It does not re-run or change the tracking.

### Step 2. Open the BFS command line

The rest is typed commands. No GPU is used.

- **Windows installer**: open **BFS2 Command Line** from the Start Menu. It opens a
  window in which `bfs` is ready to use.
- **Linux installer**: use `./bfs2-cli.sh` in place of `bfs` in the commands below.
- **From a checkout**: activate the environment BFS is installed in.

Type `bfs make-review-cases -- --help` to confirm the command is there (BFS 2.47.0 or
later).

### Step 3. Find the three inputs

| Input | Where it is |
| --- | --- |
| Tracked masks | The scene's folder under `<project>/tracked/` from step 1: the one that holds `tracking_data.json`. |
| Image | The scene's folder under `<project>/preprocessed/`, with the per-timepoint TIFFs that were segmented. An OME-Zarr store also works. |
| Voxel size | The `voxel_z_um` and `voxel_xy_um` rows of `<project>/configs/processing_parameters.csv`. |

The image must have the same `Z,Y,X` shape as the masks. If the project cropped the
volume, use the cropped image, not the original.

### Step 4. Make the case list

Give the masks folder, the image folder and a new output folder, in that order:

```bash
bfs make-review-cases \
  "<project>/tracked/<run folder>/<scene>" \
  "<project>/preprocessed/<preprocessing>/<scene>" \
  "<project>/track_review/<scene>" \
  --voxel-z-um 0.29 --voxel-xy-um 0.108 \
  --image-pattern "*_C1_T*.tif"
```

On Windows, type the command on one line, without the backslashes, and keep the quotes
around paths. `--image-pattern` picks one channel when the image folder holds several.
Without it every `*_T*.tif*` file is taken, and a folder with two channels is refused
with `Two files for T...`.

Optional:

- `--segmentation "<project>/segmented/<run folder>/<scene>"` adds the input segmentation
  masks (`*_cp_masks.tif`) as a layer in napari. The sheet's `seg_label` column is filled
  from the tracking run when the sheet is built; with this layer, the napari viewer
  replaces it with the segmentation label that overlaps the case's mask most, the next
  time the sheet is saved.
- `--html false` skips the browser page. Write it later with
  `bfs review-tracks review.json --html`.
- `--tracker NAME` sets the name written in the sheet's `tracker` column (default `BFS`).

The command prints the number of cases of each type and the two ways to review them. The
output folder then holds:

| File | What it is |
| --- | --- |
| `cases.csv` | The case sheet: one row per case, flagged cases first. Your verdicts go into this file (napari) or into a copy of it (browser). |
| `review.json` | The manifest: where the masks and the image are, and the voxel size. `bfs review-tracks` takes this file. |
| `cases.html`, `cases_img/` | The browser review page and its pictures, one JPEG per case. Keep them together. |

Drawing the pictures is the slow part, because every case reads six frames. On the
Figure 5 lattice run (151 cases, 702×970×1014 voxels per frame) the whole command takes about a minute and
a half with the data on local disks; the sheet and the manifest are written in the first seconds. The
pictures take about 0.2 MB per case (29 MB for that run).

Before writing anything the command checks the result the way
`bfs review-tracks --validate` does. If that check fails, for example because the image
has another shape than the masks, it reports why and leaves no files behind. It never
overwrites a `cases.csv` or `review.json` that is already there, because that sheet may
hold verdicts. Use a new output folder instead.

The sheet lists every lineage event of the run, as described in
[Building the case sheet](#building-the-case-sheet):

| `case_type` | What it is | Where the case is shown |
| --- | --- | --- |
| `division_candidate` | A division the run recorded: a track with two or more daughters. | On the mother, in her last frame. The context frame is the daughters' first frame. |
| `continuation_relabel` | A track with exactly one daughter. Usually one nucleus whose track broke and continued under a new ID. | On the parent's last frame. The context frame is the child's first frame. |
| `new_id_without_parent` | A track that starts after the first frame and has no parent. It can be a division the tracker did not link, a nucleus whose track broke and got a new ID, a nucleus that entered the field, or a fragment. | On the track's first frame. |
| `track_end` | A track that ends before the last frame and has no daughters. | On the track's last frame. The context frame is the one after. |

Cases with a `flags` entry are `priority` 1 and come first: those are the ones most
likely to be wrong. If you do not have time for the whole sheet, review priority 1, then
2, and say so when you report the result.

The sheet lists only what the run recorded. An error that leaves no such record, such as
two nuclei that swap IDs, is not in it. Add a row for it by hand (see
[Case CSV](#case-csv)); only `timepoint` and the position are required. After adding rows,
run `bfs review-tracks review.json --html` to redraw the page.

### Step 5. Review

Pick one of the two, or use both.

#### Option A: in the browser

1. Open `cases.html` from the output folder: double-click it, or drag it into a browser
   window. No server and no internet connection are needed.
2. Each case is one card. The picture shows six frames, t-2 to t+3; at the start or the
   end of the run they shift so that all six are inside it. The case frame has a yellow
   heading and the context frame is marked. A context frame outside those six, such as
   the first frame of a child that appears five frames later, takes the place of the
   outermost one. Each frame is drawn as four views
   centred on the case position (red cross): XY at the case's z, XZ, YZ, and an XY
   maximum projection over ±3 µm. Every nucleus is outlined in one colour that it keeps
   across frames. The case's own tracks have a thicker outline, and their track IDs are
   written on the projection.
3. Under the picture are the question, the flags and the evidence, then the answer row.
   Give a verdict with a key: **G** good (the tracker is right), **X** bad, **U** unsure.
   The page then moves to the next case. **C** clears the verdict. **N** / **P** (or
   **J** / **K**, or the arrow keys) move without answering.
4. For a case that is wrong, record what is right: pick a **class**, and fill in the
   parent ID, daughter IDs, previous ID or division frame where they apply, and a note.
   Tab reaches these boxes; Esc leaves a box so that the keys work again.
5. The header shows how many cases have a verdict. Use the case-type list and
   **only cases without a verdict** to see what is left; with that box ticked, a case
   leaves the list when it gets a verdict.
6. Press **Export CSV**. The browser downloads `cases_reviewed.csv`: the whole sheet,
   every column, with your answers filled in. Move it into the output folder.

Answers are kept in the browser on that computer as you enter them, so you can close the
page and continue later in the same browser. They are not in any file until you export.
Clearing the browser's site data, a private window, or another browser or computer
starts without them, so export when you stop for the day.

#### Option B: in napari

```bash
bfs review-tracks "<project>/track_review/<scene>/review.json"
```

1. A napari window opens on the first case, at its frame and position, with the case's
   mask selected. The dock on the right shows the question and the evidence, and holds
   the same fields as the browser page.
2. Look at the case: scroll z with the slider or the mouse wheel, press **Alt+O** to
   jump to the context frame and back, and **Shift+S** to show only the case's mask.
3. Give a verdict: **G** good, **X** bad, **Alt+U** unsure, **C** clear. Fill in the
   class, IDs and notes in the dock when the tracker is wrong.
4. **N** (or Alt+Right) goes to the next case, Alt+Left to the previous one.
5. The sheet is saved when you move to another case, set a verdict, press Ctrl+S or
   close the window. To stop, close the window. To continue, run the same command; add
   `--row 40` to start at case 41.

To keep the generated sheet unchanged, for example when several people review the same
cases, give each reviewer their own file with `--annotations-file`:

```bash
bfs review-tracks review.json --annotations-file reviewer_a.csv
```

All shortcuts are listed under [Shortcuts](#shortcuts), and how saving works under
[Saving](#saving).

**Three napari layouts.** The steps above describe the default. `--layout` picks another
way of showing the same cases, and all three write the same sheet:

| `--layout` | What you get | What it edits |
| --- | --- | --- |
| `dock` (default) | The whole volume, read from disk as you scroll, and a dock with the question, the evidence and every field. | Verdict, class, IDs, notes |
| `keys` | The whole volume and no dock. The question and the verdict are written on the canvas, the tracker's lineage is shown, and each case marker carries its track IDs. **N** next, **B** back, **G** / **X** / **C** verdict. | Verdict |
| `crops` | Each case as a short movie of a small box around it: the same six frames as the browser page, held in memory, so the time and z sliders respond at once. A white ring marks the case in its frame. A verdict key saves and opens the next case, and the review starts at the first case without a verdict. | Verdict, notes |

```bash
bfs review-tracks review.json --layout keys
bfs review-tracks review.json --layout crops
```

`crops` reads each case when it opens (about 1.5 s per case on the Figure 5 lattice run)
and keeps its six boxes in memory until the next case opens. How much of the data it
reads depends on how the data is stored:

- OME-Zarr, and TIFFs with one page per z plane stored in strips (how BFS writes them):
  only the chunks or strips that hold the box. It never loads a whole frame, so it is the
  layout to use when the data is on a slow or network disk.
- TIFFs with one tiled page per z plane: the whole plane, for each plane of the box.
- TIFFs that hold a whole volume in one page: the whole frame for every box, one frame at
  a time, which is slow and needs memory for one frame.

A box deeper than 97 planes skips planes in z. If the frames of a case cannot
be read, the viewer says so and stays on the case it shows. To look outside the box, or
to edit the class and ID fields, open the case in the `dock` layout with `--row`.

#### Using both

A sheet exported from the browser opens in napari, with its answers, as an annotations
file:

```bash
bfs review-tracks review.json --annotations-file cases_reviewed.csv
```

Napari then saves into `cases_reviewed.csv`. For example, filter the sheet to
`verdict = unsure` in a spreadsheet to find the row numbers, and open them with `--row`.

A sheet reviewed in napari can be shown in the browser with its answers by redrawing the
page:

```bash
bfs review-tracks review.json --html                                 # page for cases.csv
bfs review-tracks review.json --annotations-file reviewer_a.csv --html   # reviewer_a.html
```

The page starts from the answers in the sheet, and an answer you enter in the page
replaces the sheet's answer for that case. If the sheet's answers changed after you
entered answers in the browser (it was reviewed in napari in between), the redrawn page
shows the sheet's answers and a notice with two buttons: **Use this browser's answers**
puts the browser's earlier answers over the sheet's, and **Keep the sheet's answers**
discards them. Adding rows to the sheet does not trigger the notice, and neither does
replacing the sheet with the CSV exported from this browser, because the two then agree.

Redrawing removes the old page first, then draws the pictures, then writes the new page.
If it stops part-way, run it again.

### Step 6. Use the result

The reviewed sheet is a CSV with one row per case. `verdict` is `good`, `bad`, `unsure`
or empty; `annotation_class` says what a wrong case really is; the ID columns record the
correct parent, daughters or previous identity. Count verdicts per `case_type` for an
error rate of the run, or read the `bad` rows to see which tracking parameter to change.
After changing parameters and tracking again, make a new case list in a new output folder:
the track IDs of a new run differ, so a sheet belongs to the run it was made from.

### If the data moves

`review.json` holds the full paths of the masks and the image. After moving them, or to
review in napari on another computer, edit those two paths (see the note on Windows paths
in the [example](#example-the-figure-5-lattice-review)). `cases.csv` can stay as it is.
The browser page needs neither: copy `cases.html` and `cases_img/` together.

### If something goes wrong

| Message or symptom | What to do |
| --- | --- |
| `No tracking_data.json in ...` | The first argument is not a tracked scene folder. Use the folder under `<project>/tracked/` that holds `tracking_data.json`. |
| `Two files for T...` | The image folder holds more than one channel. Add `--image-pattern`, e.g. `"*_C1_T*.tif"`. |
| `... image is (Z, Y, X) ...` with another shape than the masks | The image is not the one the masks were made from, usually an uncropped one. Point at the cropped image. |
| `... already exists and may hold review verdicts` | The output folder already has a sheet. Use a new output folder. |
| `No lineage events in ...` | The run recorded no division, link, late start or early end, so there is nothing to review. |
| The page shows broken pictures | `cases_img/` is not beside `cases.html`. Copy both, or redraw with `--html`. |
| Answers are missing in the browser page | They are stored per browser and computer. Open the page in the browser you reviewed in, or load the exported sheet with `--annotations-file ... --html`. |
| napari is very slow under WSL | See the note below. |

`--validate` loads every layer's file list, reads the header of every frame's file,
checks that each case lies inside the run's frames and volume, reads each tracker's
lineage and creates the working CSV. Napari is only needed to open the viewer.

The viewer runs from a native Windows install, so WSL is not needed. Under WSL, BFS tells
Mesa to render with the GPU (`GALLIUM_DRIVER=d3d12`); without it napari falls back to
software OpenGL and a full-size volume is very slow. Set `GALLIUM_DRIVER` yourself to
override.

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

`bfs make-review-cases` writes its `cases.csv` this way, so a manifest it wrote needs no
`--build-cases`. Use the flag for a manifest you wrote by hand, for example one with two
trackers.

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

These are the keys of the napari reviewer's default `dock` layout. The browser page lists
its own in its header.

| Shortcut | Action |
| --- | --- |
| N / Alt+Right | Next case |
| Alt+Left | Previous case |
| G / X / C / Alt+U | Verdict good / bad / clear / unsure (saves) |
| Alt+O | Context frame and back |
| Shift+S | Show only the selected label |
| Ctrl+S | Save |

Letters typed into a text field stay text, capitals included. A held key runs its action once.

`--layout keys` uses the same keys and adds **B** for the previous case.

`--layout crops`:

| Shortcut | Action |
| --- | --- |
| G or Shift+Y | Verdict good, then the next case |
| X or Shift+N | Verdict bad, then the next case |
| U | Verdict unsure, then the next case |
| C | Clear the verdict |
| N or Shift+J | Next case |
| B or Shift+K | Previous case |
| Ctrl+S | Save |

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

`bfs make-review-cases` on this run writes 151 cases: 106 divisions, 6 single-child
links, 18 tracks that start without a parent and 21 tracks that end early. They include
all 76 cases of `review/bfs/annotations.csv`, at the same frames and positions.

The Figure 5 OME-Zarr deposit (`Lattice_20260626_AICS61_H2B_stitched_TP100-299.ome.zarr`)
is the full stitched volume, not the crop the masks were made from. Validation therefore
refuses it as the image for these masks.
