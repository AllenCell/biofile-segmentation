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
