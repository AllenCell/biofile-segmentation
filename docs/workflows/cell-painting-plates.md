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

`load_site_image(sites, i)` returns one site as a `(C, 1, Y, X)` array: each
channel is a single-plane volume, as every 2-D image is in BFS.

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
