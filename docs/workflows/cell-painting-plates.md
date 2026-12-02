# Cell Painting plates

BFS can measure multi-well Cell Painting plates (one 2-D TIFF per channel per imaged
site) and label every object with its plate position and perturbation. The feature
table keeps its usual `(scene_id, timepoint, object_id)` key; each site is one
scene, and the plate columns are added next to that key.

## The plate schema

Every object row of a plate run carries these columns (text, never numbers, so a
barcode such as `110000293081` joins exactly):

| Column | Meaning | Existing BFS name it maps from |
|---|---|---|
| `Metadata_Source` | Data source / site, e.g. `source_6` | - |
| `Metadata_Batch` | Imaging batch | - |
| `Metadata_Plate` | Plate barcode | FMS `Plate Barcode` / the issue-title barcode |
| `Metadata_Well` | Well, normalized to `A01` | FMS `well_label`, `estimated_well_ids` (`A1` -> `A01`) |
| `Metadata_Site` | Field of view within the well | FMS position number |

A perturbation table adds one column per annotation (compound id, gene target,
`pert_type`, ...). Every added column starts with `Metadata_`; a column in the
annotation file without that prefix gets it. Anything else in the table is a
feature, which is how profiling tells them apart.

These names are the CellProfiler / pycytominer / JUMP convention, so a BFS table
aggregates and joins with JUMP profiles without renaming.

## 1. Lay the plate out as BFS scenes

`bfs2.io.cellpainting_plates` reads two layouts:

- **LoadData CSV** (the cpg0016 / JUMP layout): one row per site, with
  `FileName_Orig<Ch>` + `PathName_Orig<Ch>` or `URL_Orig<Ch>` per channel.
  Gallery URLs (`s3://cellpainting-gallery/<project>/<rest>`) map onto a local
  mirror holding `<rest>` under `image_root`.
- **A folder** of per-channel TIFFs whose names carry well, site and channel,
  matched by a regex. Presets: `jump_cpg0016`
  (`110000293081_A01_T0001F001L01A01Z01C01.tif`) and `harmony`
  (`r01c01f01p01-ch1sk1fk1fl1.tiff`); any regex with `site`, `channel` and either
  `well` or `row` + `col` groups works.

The channels default to the five stains in JUMP order, `DNA, ER, RNA, AGP, Mito`,
so channel 0 is the nuclear stain. Brightfield planes are left out unless you name
them.

```python
from bfs2.io.cellpainting_plates import read_load_data_csv, write_plate_scenes

sites = read_load_data_csv(
    r"E:\cellpainting\cpg0016\source_6\workspace\load_data_csv\p210824CPU2OS48hw384exp022JUMP\110000293081\load_data.csv",
    image_root=r"E:\cellpainting\cpg0016",
)
sites = sites.select(wells=["A01", "A02", "A05", "A06"])  # optional: a few wells
write_plate_scenes(sites, r"E:\projects\plate_110000293081\preprocessed\Raw")
```

`write_plate_scenes` writes one folder per site,
`<scene_id>/<scene_id>_C<i>_T0001.tif` with `scene_id = <plate>_<well>_site<site>_S0`,
which is the layout preprocessing produces and every stage reads. Images are
copied. `link=True` hard-links them instead where the filesystem allows it (NTFS,
same volume; not exFAT). That saves the copy but shares the source files with a
stage output folder, so anything that later rewrites `preprocessed/Raw` in place
would rewrite the source images.

It also writes `plate_sites.csv`, which is both the plate's filelist and its site
table: one row per site with `path` (`<raw_dir>/<plate>_<well>_site<site>`, the stem
its scene folder is named from), `scene_index` 0, `selected`, `scene_id`, the plate
columns and `channel_names`.

`load_site_image(sites, i)` returns one site as a `(C, Z, Y, X)` array: `Z` is 1 for a
2-D plate (each channel a single-plane volume, as every 2-D image is in BFS) and the
number of planes for a z-stack. A z-stack stored as one TIFF per plane lists its planes
in z order inside the channel's `FileName_Orig<Ch>` cell, joined by `|`
(`cellpainting_plates.PLANE_SEPARATOR`); `write_plate_scenes` then writes each
multi-plane channel as one `(Z, Y, X)` TIFF instead of copying a file.

## 2. Segment and measure

A 2-D image is a z-stack with one slice, and every stage treats it that way (see
[2-D images](#2-d-images)). Run the stages with `bfs batch`, the plate's filelist and
a params CSV. Preprocessing is skipped: the scenes are already laid out.

```bash
bfs batch --params_csv plate_params.csv --dataset_csv <project>/preprocessed/Raw/plate_sites.csv \
  --stages segment,features --output_dir <project>
```

`bfs segment` and `bfs features` take the same `--params_csv` / `--dataset_csv` pair
and run one stage. A stage that already finished is skipped on resume; clear its
checkpoint (`bfs batch ... --force`) to measure again.

`plate_params.csv` needs, besides the usual segmentation settings:

- `seg_nuclei_input_source` = `Raw (no preprocessing)`, `nuclei_channel_index` = `0` (DNA)
- for cells too: `seg_run_cyto` = `True`, `cyto_channel_index` = `3` (AGP),
  `seg_cell_input_source` = `Raw (no preprocessing)`
- `voxel_xy_um` (see [Pixel size](#pixel-size))
- `feat_plate_metadata_csv` = `<project>/preprocessed/Raw/plate_sites.csv`
- `feat_plate_annotations` = the per-well perturbation table, e.g.
  `E:/cellpainting/metadata/target2_wells.parquet`

Masks land in `segmented/Raw_2d_stitched/<scene_id>/`, and the features stage
finds the images from that folder's name (`Raw_2d_stitched` -> `preprocessed/Raw`).

| Parameter | Default | Meaning |
|---|---|---|
| `feat_plate_metadata_csv` | empty (off) | Site table: `plate_sites.csv`, or a BFS filelist with `path`, `scene_index` and `Metadata_*` columns (scene ids derived as `{scene_stem(path)}_S{scene_index}`) |
| `feat_plate_annotations` | empty (off) | Per-well perturbation table (CSV or Parquet) keyed by `Metadata_Plate` + `Metadata_Well`; `Metadata_Source` / `Metadata_Batch` join too when both tables carry them |
| `feat_plate_annotation_columns` | empty (all) | Comma-separated annotation columns to carry |

The tables are read, and checked against the scenes to measure, before any scene
is measured, so a wrong path, a malformed table or a table for another plate fails
in seconds. The join itself runs on the finished feature table, after the
CellProfiler merge, so every writer path ends with the same columns. It rewrites
the table in chunks (a plate is millions of rows) and owns the `Metadata_` prefix:
re-running replaces every previously attached column. The run fails when no scene
matches the site table or no well matches the annotations; partial matches are
logged with examples and leave the unmatched rows blank. Two different
annotation rows for one well fail; exact duplicates are dropped.

Every plate column is text, in Parquet and when BFS reads a feature CSV
(`plate_metadata.metadata_csv_dtypes`), so a barcode such as `0012345` keeps its
zeros. BFS's classifiers and the Data Viewer never use a `Metadata_*` column as a
feature.

The plate columns are added to the main feature table (Parquet or CSV). The
`split_by_scene` files and the per-compartment sidecar tables keep only the id
columns; join them to `plate_sites.csv` on `scene_id`.

### 3-D embeddings with CellDINO-3D

For z-stacks, the embedding family can write one CellDINO-3D vector per segmented 3-D
object. Install the package with `pip install bfs2[celldino3d]` (it brings torch), then
put the model directory CellDINO-3D writes (`celldino3d.inference.api.write_bfs_model_dir`)
under `emb_model_dir`:

```yaml
# <emb_model_dir>/celldino3d_mitotic_v1/config.yaml
name: celldino3d_mitotic_v1
backend: celldino3d            # a config without backend is a DeepCellMorpho one
weights: checkpoint.pt         # leave out for a randomly initialised backbone (seed: 0)
embed_dim: 384
canonical_size: [48, 64, 64]   # Z, Y, X voxels at target_spacing_um
target_spacing_um: [0.5, 0.5, 0.5]
bbox_margin: 0.25
zero_outside_mask: true
normalization:
  percentiles: [1.0, 99.0]
channels: 1                    # model inputs: 1 = intensity, 2 = intensity + object mask
```

Set `emb_enabled` = `TRUE`, `emb_models` = `celldino3d_mitotic_v1` and `emb_level` = `object`.
CellDINO-3D embeds objects only, so `emb_level` = `fov` (the default) is refused before
anything is measured.

For each scene and timepoint, BFS reads the mask of the primary compartment and the
channel that compartment was segmented on. The mask's filename records that channel
(`<scene>_C1_T0001_cp_masks.tif` means C1, merged and label-free channels included),
and `emb_channel_order` can name another channel instead. The image comes from the
features stage's input folder (`feat_input_source`). BFS clips
the channel to the configured percentiles over the segmented voxels and scales it
to [0, 1]. It then cuts each object's box, grown by `bbox_margin`, and resamples it
from `voxel_z_um` / `voxel_xy_um` to `target_spacing_um`. Both voxel sizes must be
set. The box is padded or cropped to `canonical_size`, and the intensity outside the
object is zeroed. The CLS token, L2-normalised, becomes the `emb_<name>_<i>` columns.

The normalisation, the crop and the embedding all come from
`celldino3d.inference.api`, the same code `celldino3d extract` runs. A BFS vector
matches extract's vector for the same object when three things hold. Both read the
same intensity folder: the features stage's input folder must be the preprocessing
chain `prepare-dataset` used. Both embed in the same precision. Under bf16 the result
also depends a little on batch composition, so set `emb_batch_size` to extract's
batch size, or run both in fp32 (`precision: fp32`). Extract skips objects smaller
than its `min_voxels`; BFS embeds every object in the feature table.

[CellDINO-3D embeddings](celldino3d-embeddings.md) is the full guide: how the two repositories fit
together, installing, the model-directory contract, running, verifying against `extract`, and
troubleshooting.

## 3. Profile the plate

`bfs profile <project>` (or `--stages ...,profiling` in `bfs batch`, or the Profile page)
aggregates objects to sites and wells, corrects batch effects and scores PNSB / PNSBW / NSCB; see
[the CLI reference](../cli.md#11-profiling-cell-painting-plates). Feature families are chosen by
prefix, so `emb_<model>_<i>` columns from the embedding family are picked up with
`prof_feature_families=emb` (or `all`) without further configuration.

Published well-level embeddings can be scored the same way:
`python scripts/import_published_embeddings.py <jump_cp_source6.pkl> <project>/features/features.parquet`
writes a DeepCellMorpho pickle as a BFS feature table (`emb_dinov2_<i>` columns, `Metadata_Batch`,
`Metadata_paper_target`, ...).

## Filelists

The filelist schema (`bfs2/io/filelist_generator.py:CSV_COLUMN_ORDER`) carries the
five plate columns, blank outside plate screens. A skeleton CSV's plate, source and
batch cells are copied onto every scene row of that file (in `bfs` and on the GUI's
Load Data page). A well or site cell on a file holding several scenes is refused:
each scene needs its own row. The FMS barcode tool
(`bfs2.tools.fms_barcode_filelist`) fills `Metadata_Plate` from the barcode,
`Metadata_Well` from the FMS well label and `Metadata_Site` from the position
number. Such a filelist can be passed straight to `feat_plate_metadata_csv`.

## 2-D images

A single-plane image (a plate site, a 2-D time-lapse, any file whose Z is 1) runs
through the same stages as a z-stack:

- **Segmentation method.** Both `seg_nuclei_method` and `seg_cell_method` switch to
  `2d_stitched` for a single-plane input, whatever the CSV says. Cellpose's 3-D flows
  on one plane return an empty mask without an error. Load Data sets them when the
  loaded file has one Z plane, and `bfs` checks each scene's input, so a project left
  at the `3d_flows` default, or one that mixes 2-D and 3-D files, segments each file
  correctly.
- **Z step.** A 2-D file reports none, and none is needed: segmentation and tracking
  have no Z neighbours to scale on one plane, so `voxel_z_um` can stay blank.
- **Object size.** With no Z step, the feature table reports `gpu_area_um2_C*` (pixels
  x `voxel_xy_um`^2) instead of `gpu_volume_um3_C*`, and Z positions are blank. The Data
  Viewer uses the area as the object size. Set `voxel_z_um` only to report a volume of
  that thickness.
- **OME-Zarr** keeps the XY scale and writes a Z scale of 1.

## Pixel size

JUMP's TIFFs carry no pixel size (only a 96 dpi default tag). BFS refuses to guess
one: pass `voxel_xy_um` from the microscope's records. When the pixel size is not
known, run with `--feat_physical_units False` so the feature table stays in pixel units.

## 3-D example: S-BIAD2254 spheroids

BioImage Archive [S-BIAD2254](https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD2254) (Ringers
et al., Nat Commun 2026, CC0) is the public raw 3-D Cell Painting set: HCT-116 and HT-29 colorectal
spheroids, one site per well, a z-stack of five channels stored as one 1024x1024 uint16 OME-TIFF per
plane and channel. Three scripts mirror it and put it on the plate schema:

```bash
python scripts/fetch_sbiad2254.py                                  # dry run: totals, free space
python scripts/fetch_sbiad2254.py --download --workers 128         # mirror to E:\cellpainting\sbiad2254
python scripts/build_sbiad2254_metadata.py                         # wells parquet + site table
python scripts/verify_sbiad2254_plate.py --plates PB000137         # one plate end to end
```

`fetch_sbiad2254.py` reads the study's BioStudies file lists
(`Files/spher_colo52-FileList.json`, `...-Annotations.json` under
`https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/254/S-BIAD2254/`), is resumable and size-checks every file
against the listing (the archive publishes no checksums). The local tree mirrors the archive:
`spher-colo52/<barcode>_spher-colo52_<cell line>_<layout>/Well-<well>-z<z>-<CHANNEL>.ome.tiff`,
`results/<barcode>/featICF_{cells,cytoplasm,nuclei}.parquet` (CellProfiler tables) and
`results/<barcode>/segmentation/{cell,nuclei}_segmented_<well>_<z>.npy` (Cellpose masks). The 10 GB
`detection_example_dataset/` is skipped unless `--what ...,detection_example`.

`build_sbiad2254_metadata.py` writes two tables to `E:\cellpainting\metadata\`:

- `sbiad2254_wells.parquet`: one row per plate + well with `Metadata_Plate` (barcode), `Metadata_Well`,
  `Metadata_cmpdname`, `Metadata_cmpd_conc_um`, `Metadata_target`, `Metadata_cell_line`,
  `Metadata_solvent`, `Metadata_is_control` (the archive's `target == control`: DMSO and water
  vehicle wells) and pathway / PubChem / InChIKey / Selleck ids. Pass it as `feat_plate_annotations`.
- `sbiad2254_plate_sites.csv`: one row per site in the LoadData layout `read_load_data_csv` reads
  (`Metadata_Source` = `sbiad2254`, `Metadata_Batch` = `<cell line>_<layout>`, `Metadata_Site` = `1`,
  `FileName_Orig<Ch>` with the 16 planes joined by `|`, `PathName_Orig<Ch>`). The archive's channels map
  HOECHST -> DNA, CONC -> ER, SYTO -> RNA, PHAandWGA -> AGP, MITO -> Mito, so channel 0 is the nuclear stain.

```python
from bfs2.io.cellpainting_plates import read_load_data_csv, write_plate_scenes

sites = read_load_data_csv(r"E:\cellpainting\metadata\sbiad2254_plate_sites.csv", verify=False)
sites = sites.select(wells=["B02", "B04"])
write_plate_scenes(sites, r"E:\projects\sbiad2254\preprocessed\Raw")  # (16, 1024, 1024) per channel
```

### What the mirror holds (2026-11-04)

| | |
|---|---|
| Plates | 6 (PB000137-PB000142): HCT-116 x2, HCT-116 + HT-29 x2, HT-29 x2 |
| Wells | 1,616 (287 / 287 / 264 / 264 / 254 / 260 per plate), 840 HCT-116 and 776 HT-29 |
| Sites per well | 1 (one z-stack) |
| Images | 16 z-planes x 5 channels per well = 80 files, 129,280 in all, 302.8 GB; 1024x1024 uint16, one page each |
| Pixel size | 0.225312 um in the OME header (20x, NA 0.8); the header carries no z step (`SizeZ=1` per file), so `voxel_z_um` must come from the paper's protocol |
| Feature tables | 18 Parquet files (cells, cytoplasm, nuclei per plate), 16.6 GB, about 385k rows x 705 columns per table for PB000137 |
| Masks | 51,712 `.npy` (cell and nuclei, per well and plane), 54.2 GB |
| Mirror | 181,053 files, 374.24 GB, on `E:\cellpainting\sbiad2254\` |
| Download | 145.9 min for the first pass at 41.9 MB/s average (128 workers), then 1,690 refused requests re-fetched in two short passes |

PB000137 verified end to end (`verify_sbiad2254_plate.py`): all 32,147 listed files present at the listed
size, all 22,960 images decode as 1024x1024 uint16, every one of its 287 wells holds 16 planes x 5
channels, and the site table resolves every plane file and loads a sampled site as `(5, 16, 1024, 1024)`.

### Where the archive differs from the paper and its description

- **1,616 wells, not 1,607**, and **56 compounds** plus two vehicle controls (DMSO in 114 wells, water in 16),
  not 52 drugs. Names carry CSV-style quotes (`"Olaparib (AZD2281, Ku-0059436)"`), which the builder strips.
- **16 z-planes per well**, not 12 (the `12planes` profile slices in `processed_profiles/` are a subset).
- **1024x1024** images, not 1048x1048.
- **Masks are binary** (`bool`, foreground vs background), not label images: they cannot be used as instance
  masks without re-labelling, and BFS's own segmentation is the way to get objects.
- Total is **374 GB** for what the fetch script selects (385 GB with the detection example), above the roughly 300 GB
  estimated from the file count. The listing has no zipped copies of the plate folders; the two
  `feature_extraction/CP_*` files have equal size but different content (`--dedupe-report`), so both are kept.
- With 128 workers the archive server refused new connections for about 1% of requests (WinError 10061, and
  still while a second small run shared the machine); the same files fetched without trouble once the big run
  ended. A refused file stays missing, so re-run the same command until it reports nothing left to fetch.

### Running PB000137 through BFS (2026-11-04)

The whole plate (287 wells, HCT-116) went through `write_plate_scenes` -> `bfs batch --stages segment,features`
-> `bfs profile` under `E:\cellpainting\projects\sbiad2254_PB000137_full\`; the settings were chosen on
eight wells first (`..._PB000137*` sibling projects hold every variant). Everything below the defaults in
`processing_parameters.csv`:

| Parameter | Value | Why |
|---|---|---|
| `voxel_xy_um` / `voxel_z_um` | `0.225312` / `5.0` | OME header / the paper's protocol; anisotropy 22.2 |
| `nuclei_channel_index` | `0` | DNA = HOECHST (`FileName_OrigDNA` in the site table) |
| `seg_nuclei_input_source` | `Raw (no preprocessing)` | the scenes are already laid out |
| `seg_model_nuc` | `cpsam` | |
| `seg_nuclei_method` | `2d_stitched` | 3-D flows fail on this data, see below |
| `seg_nuclei_stitch_threshold` | `0.25` | 5 um planes: consecutive sections of one nucleus overlap less than Cellpose's default 0.5 |
| `seg_roi_enable` | `False` | the ROI box clipped nuclei at the spheroid edge (E16: 366 -> 614 objects, D12: 975 -> 1059) |
| `seg_downsample` | `1` | the default 2 also halves Z (16 -> 8 planes of 10 um) |
| `seg_min_object_volume` / `seg_min_z_slices` | `200` / `1` | not applied (`seg_obj_filtering` is off); the defaults 5000 voxels / 4 planes would remove every nucleus at 0.25 um3 per voxel |
| `feat_cp_enabled` | `True` | CellProfiler intensity + size/shape on all five channels (channels come from the `C0..C4` filenames) |
| `feat_plate_metadata_csv` / `feat_plate_annotations` | the project's `plate_sites.csv` / `sbiad2254_wells.parquet` | |
| `prof_*` | `well`, `mad`, control `Metadata_is_control == True`, perturbation `Metadata_cmpdname`, annotation `Metadata_target`, tasks `PNSB,NSCB` | |

**The data.** Every plane's OME header names an **air** 20x/0.8 objective (`PLAN APO 20x OFN25 DIC N2`,
`Immersion="Air"`, `RefractiveIndex="1"`) on a Nikon Ti2 with an X-Light spinning disk (50 um pinhole,
1.5x zoom, Prime BSI camera). Imaging 80 um into an aqueous spheroid through air optics gives the
spherical aberration visible in every XZ view: bright, sharp nuclei in the top three or four planes,
then streaked, dim ones. Whatever segments the top of a spheroid will under-segment its bottom; the
archive's own per-plane CellProfiler tables show the same fall-off (B06: 36 nuclei at plane 5, 3 at plane 15).

**Segmentation (8 wells: DMSO B22 C05 D12 E16; Vorinostat B06, Nutlin-3 B14, 5-FU F05, Adavosertib J07).**
The archive's 2-D CellProfiler table holds 331 / 709 / 1464 / 2930 / 2862 / 2284 / 1559 / 390 per-plane
nuclei for B06 / B14 / B22 / C05 / D12 / E16 / F05 / J07; a nucleus spans two to three 5 um planes, so
about 40% of those numbers is what a 3-D count should come to. Objects per well, median volume in um3
and the fraction of objects confined to one plane:

| Setting | B06 | B14 | B22 | C05 | D12 | E16 | F05 | J07 | median um3 (D12) | 1-plane (D12) | s / well |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `3d_flows`, cpsam, anisotropy 22.2 | 69 | 218 | 286 | 1098 | 1949 | 225 | 472 | 47 | 89 | 0.05 | 183-338 |
| `3d_flows`, `seg_anisotropy_override_value=1.0` | 158 | 303 | 335 | 701 | 942 | 318 | 481 | 165 | 229 | 0.18 | 64-110 |
| `2d_stitched`, stitch 0.5 (Cellpose default) | 364 | 330 | 529 | 1351 | 1849 | 528 | 765 | 255 | 565 | 0.58 | 3.5-6.6 |
| `2d_stitched`, stitch 0.25 | 309 | 232 | 372 | 793 | 975 | 366 | 529 | 220 | 805 | 0.35 | 3-7 |
| `2d_stitched`, stitch 0.25, ROI off (**used**) | 400 | 313 | 439 | 951 | 1059 | 614 | 553 | 205 | 825 | 0.37 | 3-8 |
| `2d_stitched`, stitch 0.10 | 283 | 204 | 337 | 674 | 806 | 327 | 477 | 207 | 969 | 0.30 | 3-7 |

- **3-D flows at the true anisotropy segment only the top of the spheroid.** Cellpose resamples the 16
  planes to 355 before the three orthogonal passes; on B06 it found 69 objects, 45 of them in plane 2
  and 8 in plane 8, where the image shows well over a hundred nuclei, and the median object was 89-111
  um3 (a 10-12 um nucleus is 500-900). Three to six minutes per well. With the anisotropy forced to 1.0
  it runs in about a minute and finds more, still fragments (median 229 um3 on D12). `seg_flow_norm3d=False`
  changes nothing: Cellpose 4.2.1.1 normalises a 3-D array as one block whatever `norm3D` says, and the
  orchestrator logs that warning.
- **2D+stitching works, and the stitch threshold is what matters.** At Cellpose's default 0.5 more than
  half the objects were single 5 um slabs (a nucleus cut into two or three objects of about 500 um3
  each); at 0.25 the per-plane outlines are clean through plane 9, objects span two to three planes and
  the D12 median is 805 um3, which is a sphere of 11.5 um. 0.10 starts to chain neighbours (p90 4272
  um3). The deep planes stay under-segmented at every setting; that is the optics, not the method.
- **`seg_nuclei_stitch_threshold` did not reach Cellpose until this run.** The orchestrator hardcoded
  `stitch_threshold=0.5` at all four `eval_2d_stitched` calls, so the registered row, the CLI's
  `require_param_float("seg_nuclei_stitch_threshold")` and the Segment page widget all changed nothing:
  the 0.25 run logged `stitch_threshold=0.5` and produced the default's masks to the object. Fixed in
  `bfs2/segmentation/orchestrator.py` (nuclei and cell thresholds), pinned by
  `tests/test_segmentation/test_stitch_threshold_param.py`, which fails on the old tree.
- The ROI box is a bounding box of the bright core, so it cut off nuclei at the spheroid edge and the
  satellite cells next to it; with 2D+stitching the whole 16 x 1024 x 1024 stack costs the same few
  seconds, so the ROI is off.

**Features.** `bfs batch --stages features` on the eight wells' stitch-0.5 masks (the `..._2dstitched` project,
run before the threshold fix; the 5,971 objects are that row's total, not the 4,534 of the setting used for
the plate): 5,971 objects x 309
columns in 67 s (8 GPU `gpu_*` columns per channel plus 45 CellProfiler intensity / size-shape columns
per channel, all five channels), every row carrying the five plate columns and the thirteen
`Metadata_*` annotation columns (`Metadata_cmpdname`, `Metadata_cmpd_conc_um`, `Metadata_target`,
`Metadata_cell_line`, `Metadata_is_control`, ...). `cp_Volume_um3` equals `gpu_volume_um3` equals
voxels x 0.2538, `cp_Center_Z_um` runs 0-75 um, and no column is all-NaN. Two things to know when
reading the table: `cp_EquivalentDiameter`, `cp_MajorAxisLength` and the other CellProfiler lengths are
in **voxels** (CellProfiler's convention) and a voxel here is 0.225 x 0.225 x 5 um, so they are not
physical lengths; and the CLI's `Features complete: N objects, 60 features` counts only the `gpu_*`
columns (`batch_processor` builds `feature_names` from that prefix), not the 291 feature columns written.

**Profiling** ran on that eight-well stitch-0.5 table in 18 s (156 features, MAD, pycytominer feature selection, which
keeps 8 of 156 with 8 profiles) and on the plate as below. With one plate, `prof_batch_column =
Metadata_Plate` gives PNSB nothing to retrieve: positives must differ in the batch column, so every
compound has zero positive pairs and the task is reported `not scored: no query profile has a positive
pair` (the stage does not fail). On a single plate the batch column has to be something that separates
replicate wells of one compound, which here is the well itself (`prof_batch_column=Metadata_Well`:
PNSB then asks whether a compound's wells retrieve each other across its concentrations).

**The whole plate.** `write_plate_scenes` for 287 wells took 16 min (32 GB copied to the project); `bfs batch
--stages segment,features` took 42 min on one RTX PRO 5000 (segmentation 33 min, 6.9 s per well; features 8.6 min),
287 / 287 wells succeeded. 176,411 nuclei, 632 per well at the median (p10 327, p90 890; DMSO wells 669, compound
wells 630), median volume 735 um3, 23% of objects under 150 um3. Two wells are near-empty in the raw data too: N23
(0 objects; the archive's own table has no row for it either) and L02 (3). `features.parquet` is 250 MB, 309
columns, every row annotated. `bfs profile` took 24 s per run on 286 well profiles (19 controls) and 156
features, of which pycytominer's selection kept 15:

| `prof_batch_column` | task | groups | mAP | mAP >= 0.75 | mAP >= 0.5 | retrieved (BH 0.05) |
|---|---|---|---|---|---|---|
| `Metadata_Plate` (one batch) | PNSB, NSCB | - | not scored: no positive pair | - | - | - |
| `Metadata_Well` | PNSB = PNSBW | 38 compounds | 0.079 | 0 | 0 | 1 (Gemcitabine, 0.37) |
| `Metadata_Well` | NSCB | 6 targets | 0.070 | 0 | 0 | 0 |

Next after Gemcitabine: PD0325901 0.23, BMS-754807 0.21, AZD8055 0.18, Vemurafenib 0.16. So the pipeline
runs end to end, and the answer it gives is that with 15 surviving hand-crafted nuclear features a compound's
wells, which span 0.003 to 10 uM, do not retrieve each other on this plate. Before reading that as a biology
result: the positives mix every concentration, the features are nuclei-only morphology and intensity from
the top half of each spheroid, and PB000137 carries 39 of the 56 compounds (38 with more than one well)
and only 6 targets shared by two or more compounds. Outputs: `profiling/` (well batch) and `profiling_batch_plate/` (plate batch).

**Known gaps after this run.**

- No setting recovers the nuclei below plane 9 or 10; a depth-dependent intensity correction
  (`zatt_enabled`, which was not tried) or per-plane normalisation in Cellpose would be the next thing
  to test, and 3-D flows would need both before they are worth another look.
- Objects are nuclei only; cell segmentation (`seg_run_cyto`, AGP channel 3) was not run on the
  spheroids.
- `seg_obj_filtering` stays off, so single-plane fragments (35% of objects at stitch 0.25) go into the
  feature table. `cp_Volume_um3` below about 150 is a fragment or a nucleus cut by the top or bottom
  plane; filter on it when profiling.
- The 2-D per-plane counts of the archive's CellProfiler run are the only reference; nobody has
  annotated 3-D nuclei in this data, so the counts above are plausibility checks, not accuracy.
