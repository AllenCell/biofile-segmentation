# Figure 5 (lattice): BFS vs HOCT, reproducible workflow and scoring

Dataset: AICS61 H2B lattice light-sheet, 26 June 2026, T100–T299 (200 frames, 5 min/frame),
isotropic 0.14499 µm voxels. Raw input: 200 stitched OME-TIFFs (770 GB), public since 2026-12-09 at
`s3://allencell/aics/bfs2_segmentation_tracking_datasets/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata/`
(`public_data_manifest.csv` source `lls_3500008842_stitched_tp100_299`), with the same frames as one OME-Zarr store
(`lls_3500008842_stitched_tp100_299_omezarr`). Every run read the
workstation copy `F:\Lattice_20260626_AICS61_H2B_2.34_3.13\stitched_with_metadata` (769,887,723,878 B). A second
internal copy,
`\\allen\aics\lumenoid\assay_optimization\data\3500008842_LLS_20260626\2026-06-26_17-01-54\deskewed\100-299\stitched\`,
is not the same bytes: its OME-XML was re-embedded on 2026-11-06, and each file differs from the F: copy by about
250 B (769,887,773,478 B in all, measured 2026-11-17; pixel identity not checked). The stitched files were made from
the public deskewed tile CZIs of plate 3500008842 (`lls_3500008842_TP*_deskewed`) by an external stitcher that the
records do not identify. Their preprocessed crop is on VAST:
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed`.
Figure code: `src/bfs_figures/workflows/figures/figure_5.py` in the figures repository (the v33 version this guide
first described was bfs-paper-figures `feat/performance-scaling-supplements`, commit 050cdcf5c).

> **Which Figure 5.** The section directly below documents Figure 5 as it stands in bfs-paper-figures
> PR #8 (branch `docs/manuscript-review-sync`, head `958e372ae`). Its BFS arm is a **different run** from
> the one the rest of this README describes. Everything after it documents the v33 figure (pr777 run on the
> published ruleE masks): the HOCT arm, curator truth, reviews and published masks it describes are still
> what PR #8 uses. Evidence for every claim is in `EVIDENCE.md`.
>
> **Update 2026-11-12.** PR #8 is merged (`915f840`). On figures main `b9e05d5`, `figures/figure_5.pdf` is the
> PR #8 build described below (`6ffbf9fb…`), and `figures/table_S3.csv` is `ae60efee…`. How Figure 5 and Table S3
> stand on BFS main `1f79d49aa` is in the next section. Where a later section calls `df2b8ce56`, `f30b1d277` or
> `d41ef7154` "current main", that was main on the date it gives.

## Regenerate: three tiers

- **Figures repository:** [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
  `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` (`FIGREPO_COMMIT`). Tier-1 commands run in `$FIGREPO` as
  `uv run --frozen --extra images bfs-figures <target>` ([setup](../QUICKSTART.md#1-set-up-once)).
- **Inputs:** under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`); raw acquisitions from their S3/FMS URLs
  ([`fetch_raw.py`](../fetch_raw.py)). [QUICKSTART.md](../QUICKSTART.md#3-every-display-item-three-tiers) has the same
  rows for every display item.
- **How to read the rest of this guide.** It was written on the workstation. The folders it names are given at
  their VAST location; a path that still begins with a drive letter is a workstation folder that was not archived,
  and no tier reads it. `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/<folder>` stands for a folder split across the figure group's kinds of subfolder.
  Commits of the earlier figures repository (`958e372`, `4955410`, `b9e05d5`, `3cc50a8` and others) and hashes of
  published files given for dates before 2026-11-16 record past checks; they are not instructions. Recorded outputs
  are cited at their VAST path under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. Sections that call the
  route from raw data "tier 2" use the earlier two-tier split; in the table below that route spans tiers 2 and 3.

| Item | Tier 1: committed tables (CPU) | Tier 2: processed outputs on VAST | Tier 3: full reprocessing |
|---|---|---|---|
| Figure 5 | `bfs-figures figure-5`, 15 s; with the comparison: `verification/pr8/tier1.sh` | `verification/pr8/rescore.sh` (CPU, about 1 min). The `figure_5` stager on the main `1f79d49aa` run: records and `handoff.csv` in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5`; its masks and tracks are byte-identical in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3` (figures #30 staged this run from the workstation copy; page unchanged). A track-only rerun reads `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed` and the published masks | From raw: the 200 stitched OME-TIFFs on `\\allen\aics\lumenoid` (not public, not on VAST), about 1,030 GiB peak workspace, not run on Beaker. A window of timepoints is not the same run |
| Table S3, Figure 1C tracking | from this run ([tables guide](../tables/README.md#regenerate-three-tiers)) | the rejoin-fix row and the Figure 1C division through the `figure_5` stager | Beaker `tableS3_rejoin_fix`, `tableS3_cases` |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_5.pdf` = `.ai` | `6ffbf9fbdf95ec8e56350d1f08a81289ccee582b6d711543ac51428ccc39be33` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figure 5 and Table S3: `tableS3_rejoin_fix` and `tableS3_cases` were collected on 2026-11-10 as described below; both post steps of `tableS3_cases` exited 1. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa`: v2.41.0 plus one docs-only commit. This section covers Figure 5 and Table S3. Evidence is
in `EVIDENCE.md`, last section.

**`D:\BFS_tracking_figure` has moved.** On 2026-11-09 the folder went to the VAST archive,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`, and D: no longer has it.

- **Old paths.** The `/mnt/d/BFS_tracking_figure` and `D:\BFS_tracking_figure` paths of this guide are now given at
  that VAST folder. The recorded receipts and logs still name the D: path.
- **Local copies.** The 2026-11-11 runs read copies made from the archive with robocopy
  (`D:\BFS_repro_main_20261111\_inputs\fetch.sh`): the 2.37.2 masks, configs and file lists, the four tracking JSONs
  and `paper_params\training`.
- **Frozen copies.** The figures repo holds the three run files the v33 check reads. Stage them like this:

```bash
FD=<figrepo>/data/lattice_tracking_2026-10-06 W=<new scratch dir>
mkdir -p $W/pr777/stitched_with_metadata_S0 $W/hoct/stitched_with_metadata_S0
gunzip -c $FD/tracking_data.json.gz > $W/pr777/stitched_with_metadata_S0/tracking_data.json      # e89811f9…
cp $FD/fiducials.csv $W/pr777/stitched_with_metadata_S0/                                          # 999974c8…
gunzip -c $FD/hoct_tracking_data.json.gz > $W/hoct/stitched_with_metadata_S0/tracking_data.json  # 6a761e3c…
BFS_RUN=$W/pr777 HOCT_RUN=$W/hoct bash <repro>/fig5_lattice/verification/pr8/v33_rerun.sh <new empty folder>
```

These are the sha256 values that `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/published/inputs.json` records for the D: files. `map_review.py`
in overlap mode also reads the reviewed run's `*_tracked.tif`, and those exist only on the archive. Copy
`exp\pr777_lattice\stitched_with_metadata_S0` back before scoring a re-segmented run.

### What the published items were built from

| Item | Published file (figures main `b9e05d5`) | Built from |
|---|---|---|
| Figure 5 | `figure_5.pdf` `6ffbf9fb…`, unchanged since 2026-10-22 | **BFS arm:** the rejoin-fix tracking at `8ec5ffe75` (`f662bd0d…`) of the BFS 2.37.2 re-segmentation. **HOCT arm:** the published bead-filtered HOCT run on the rule E masks (`6a761e3c…`). **Reviews:** the frozen ones. See the next section |
| Table S3 | `table_S3.csv` `ae60efee…` | Five rows: BFS original (`96dde40f8`, published masks), HOCT, BFS rerun (2.37.2), BFS merge fix (`14a93ff8b`) and BFS rejoin fix (`8ec5ffe75`). See the [tables guide](../tables/README.md#table-s3-five-tracker-rows-on-the-aics61-lattice-series) |

Figures #30 was open, stacked on #29, when this was checked; it merged on 2026-11-12 as `3fb4b1f`, cut down to the Figure 5 BFS arm (Figure 1 and Figure 5 PDFs byte-identical, Table S3 36,992 → 36,990). It restages the rejoin-fix arm from the `1f79d49aa` run
below. On its head `5895d72`:

- `figure_5.pdf` is unchanged (`6ffbf9fb…`);
- the archived candidate JSON becomes `912eaaa7…`;
- `table_S3.csv` becomes `82f09b98…`, where only the rejoin-fix row's `object_frame_observations` changes
  (36,992 → 36,990).

The merge-fix, rerun and original rows stay as published, because their review verdicts are keyed to those runs.

### The reruns on main (2026-11-11)

The runs are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5`. There are five cases, run by `bin\run_job.sh` →
`bin\track_worker.py`, as in [`../regen_main/tables3/`](../regen_main/tables3/).

- **Setup.** GPU 0, `/home/derekt/envs/bfs2-t114` (torch 2.15.0+cu134, TensorRT 11.4), and a clean checkout of
  `1f79d49aa` (`RUN_INFO.json`).
- **Input checks.** Each case checks the tree, the commit and every input. The 200 2.37.2 masks match the
  archived receipt (200/200 equal). The 200 published preprocessed images hash to the same list as in the
  2026-10-31 run (200/200 equal, compared here). The original runs recorded only that folder's path.
- **The comparison** is `compare\summary.md`, written with the figures repo's own code. Its self-test passes:
  `table_s3()` rebuilds the published table byte for byte, and the Figure 5 chain gives 44/44 on the archived run.

| Case | Masks | Route | `tracking_data.json` | Result |
|---|---|---|---|---|
| `T3_1_rejoin_fix_main` | 2.37.2 re-segmentation | Script: the calls of `run_tracking.py` (`params_to_tracking_request` → `bfs2.api.run_tracking`), with the step 3 CSV and its overrides | `912eaaa7…` (published `f662bd0d…`) | **44/44 Figure 5 legend numbers equal**, through the figure's table chain and through the guard-free path. **Object graph:** 2 detections removed (2 changed in geometry), links +2/−4, one division swapped (+1/−1). **Table S3** "BFS rejoin fix": 1 column differs, `object_frame_observations` 36,992 → 36,990. No review items |
| `T3_2_merge_fix_main` | same | The same request (a determinism repeat) | `912eaaa7…` | Stands for "BFS merge fix" (`14a93ff8b`). On main the case resolves to the Figure 5 request. 4 columns differ; 2 review items |
| `T3_3_rerun_track_main` | same | `python -m bfs2.cli batch … --stages track` with the 2.37.2 CSV | `912eaaa7…` | The `bfs batch` route gives the script route's JSON. "BFS rerun": 11 columns differ; 7 review items |
| `T3_4_original_pubmasks_main` | Published rule E masks | `bfs batch --stages track` with `lattice_training_cellpose.csv` | `e18c98ab…` (v33 `e89811f9…`) | **"BFS original":** 11 columns differ. TP 105 → 106, FN 1 → 0, predicted divisions 106 → 107, F1 0.991 → 0.995, later parentless starts 2 → 4, ends without children 6 → 9, track ids 351 → 352. 7 review items. **The v33 scoring chain on this JSON:** 72/92 in frozen mode, strict CTC 38/39, 5 cases to review, and figure mode refuses (`T120:parent110`, `T210:parent133`) |
| `T3_5_ctl_rejoin_fix_8ec5ffe75` | 2.37.2 re-segmentation | As T3_1, on `git archive 8ec5ffe75` | `f662bd0d…`, equal to the published one | Control: the environment changes nothing, so every difference above comes from the code |

- **The same as on `df2b8ce56`.** All five JSONs are byte-identical to the 2026-10-31 run on `df2b8ce56`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/tables3`; sha256 compared 2026-11-12). So nothing merged since then
  changes this tracking. The only tracking commit, #903 (`f75a19f2c`), adds `track_reclaim_lag_frames` with default
  0, which keeps the earlier behaviour.
- **Where the 72/92 comes from.** The v33 chain (`../regen/jobs/fig1_5_s7/fig5_pubmasks_score.sh`) ran twice: on
  the `df2b8ce56` T3_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig1_5_s7/dryrun/fig5_pubmasks_score_local_T3_4.out`) and on Beaker's T3_4
  (post `post_fig5_pubmasks`). All three T3_4 JSONs are the same file.
- **Main no longer gives the v33 lineage on the published masks.** It did at `d41ef7154` (`pubmasks_main_d41`) and
  no longer does at `df2b8ce56`. The commit that changed it was not isolated. The plotted Figure 5
  arm is the rejoin fix on the 2.37.2 masks, which keeps all 44 legend numbers on main.
- **Review items.** The comparison lists 16 advisory items for the three older rows (2 + 7 + 7): new parentless
  starts, new ends without children, and a reviewed non-cell observation now absent. A human must look at them
  before any of those rows is republished from main. Until then the rows stay on their archived runs.
- **The same cases on Beaker.** The regen queue ran them on image `derekt/bfs2-gpu-v2-40-0` (v2.40.0,
  `af631657c`, 2026-11-10):
  - `tableS3_cases` ran the five cases and gave the same five JSONs (`912eaaa7…` ×3, `e18c98ab…`, `f662bd0d…`)
    and the same comparison (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_tableS3_cases_v2.40.0`).
  - `tableS3_rejoin_fix` ran the rejoin-fix request through `bfs batch` and gave `912eaaa7…`
    (`…\2026-11-08_tableS3_rejoin_fix_v2.40.0`).
  - The queue lists "post 1 exited 1; post 2 exited 1". Both posts are comparisons, and they exit 1 when they find
    the differences above.

### A run from raw on main

No run from raw was made on `1f79d49aa`. The closest is run 2, `fig5_from_raw_v2` (2026-11-09), on tree
`cf593eaf4` = `f0dec5b6e` + #900 + #902. `git diff cf593eaf4 1f79d49aa -- bfs2/` shows how far it is from main:

- **Segmentation:** no file changes.
- **Preprocessing:** only how `selfcal_reference_tp` is parsed (`102` reads the same).
- **Tracking:** only #903, which changes nothing here (above).

Run 2's result therefore stands for main from raw: 68/92 in frozen mode and division checks 106/106 ("fig5_from_raw_v2
in detail"). A repeat is not bitwise, because eager bf16 denoise with `cudnn.benchmark` on is not repeatable.

**The pinned CSV as it is no longer matches the published denoise.** Two of its rows now do something else:

- `selfcal_reference_tp` is blank, so the recast is measured on the run's first timepoint, T100. The published run
  measured it on T102.
- `denoise_use_tensorrt=true` builds a TensorRT plan. The published run denoised eager, because its plan failed to
  load.

To come closest to the published images, add `selfcal_reference_tp=102` and `denoise_use_tensorrt=false`, as run 2
did.

**Commits since `df2b8ce56` that can change a run from raw:**

- #900 (`10021906b`): the z-attenuation debris clamp. With it, run 2's attenuation stage is voxel-identical to the
  published one.
- #902 (`c19af91cd`): the new `selfcal_reference_tp` row (above).
- #880 (`b7631c8e3`): a headless TIFF input with a blank crop box now gets its box computed during staging, by the
  same detector the GUI uses. The pinned CSV leaves the box blank. Run 2 contains #880, and its `Raw_Crop` is
  voxel-identical to the published one on all six timepoints compared.
- #872 (`fe77caf1f`) only places the Cellpose 3 denoise on the parent's physical GPU, and #873 (`a591df14a`) only
  sizes memory budgets.
- #879 and #882 affect 2-D and 2D+stitched images only; every pin here is `3d_flows`.
- #893, #894 and #897 touch features, the installer and the classifier, none of which these stages use.

### From the stitched series on VAST: OME-TIFF folder or OME-Zarr store

The published Figure 5 run's input, the 200 stitched OME-TIFFs (TP100-TP299, 769.9 GB), and the OME-Zarr store BFS
wrote from them (804.3 GB) are both archived:

| Input | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/…` |
| --- | --- |
| 200 stitched OME-TIFFs | `inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata/` (sha256 of every file in `00_index/SHA256SUMS`) |
| OME-Zarr store | `inputs/BFS_fig5_omezarr_20261117/Lattice_20260626_AICS61_H2B_stitched_TP100-299.ome.zarr` |
| Both inputs run through the full pipeline on main `51c3a5e59` (2026-11-17) | `regen_run_outputs/BFS_fig5_omezarr_ab_20261117/{tiff_main,zarr_main}`, compared by `compare_ab.py` (`compare/summary.json`) |

`from_stitched/make_project.py` makes a project with the published run's settings (Table S3 T3_1, the rejoin fix,
read from its archived copy) and a file list naming one of the two inputs:

```bash
python3 -I reproducibility/fig5_lattice/from_stitched/make_project.py <proj> --input tiff   # or --input zarr
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages preprocess,segment,track --output-dir <proj> --gpu=True
```

On `51c3a5e59` the two inputs gave bit-identical results at every stage (all four preprocessed chains, the masks and
the tracked masks, 200 of 200 timepoints) and identical tracking: 377 tracks, 107 divisions, the same parent links.
Against the published tracks (`T3_1_rejoin_fix_main`, main `1f79d49aa`) both give 377 tracks against 374, the same
107 divisions, and a mean best mask IoU of 0.982 (192.25 against 192.15 nuclei per frame). That difference comes
from segmentation changes on main since publication; it is the same for both inputs. The Figure 5 scoring against the
annotations (tier 2 b) has not been rerun on these outputs. A run needs about 300 GB of disk and one GPU.

The same project runs three ways:

- **Headless.** The `bfs batch` command above (run on `51c3a5e59` for both inputs, 2026-11-17).
- **GUI.** Start BFS (`streamlit run BFS.py`). Under **Change project** set **Project Root** to `<proj>` and press
  **Create Project Dir**. Drop `<proj>/configs/processing_parameters.csv` on **Import Parameters CSV**. On
  **Load Data** choose **CSV File of Paths**, upload `<proj>/paths_csv/file_list.csv` and press **Save & Mark
  Complete**. On the Pipeline page tick the preprocessing, segmentation and tracking stages, tick **Force Rerun All**, and press **Save &
  Run Pipeline**. The pages call the same adapters as `bfs batch` ([QUICKSTART](../QUICKSTART.md#three-routes-one-csv-and-one-file-list));
  no GUI session has run this project.
- **Beaker.** `--upload-from-filelist` uploads the input the file list names from the VAST mount, and the plan
  rewrites the project paths, `cp3_python` (the image's `/app/.venv-cp3/bin/python`) and the GPU rows:

  ```bash
  B="python reproducibility/common/beaker_run.py"
  $B plan <stage>/fig5_stitched --run fig5_stitched --stages preprocess,segment,track --batch-arg=--gpu \
      --upload-from-filelist --params <proj>/configs/processing_parameters.csv \
      --filelist <proj>/paths_csv/file_list.csv
  $B go <stage>/fig5_stitched
  ```

  Planned (dry run) on 2026-12-01 with `--input tiff` and the v2.41.0 image: one upload of 769.89 GB, 10 values
  rewritten, the outputs on node scratch. Not run. The workspace storage then holds the 770 GB input plus about
  311 GiB of stage outputs at the collect, so check its free space first (`aws s3 ls --recursive --summarize`, as
  `regen.py` does before each route). For Beaker use the TIFF folder: the Zarr store is 95,205 files, and the plan
  lists every one; over this workstation's WSL mount of the share (drvfs) the Zarr plan had not finished after
  25 minutes. The two inputs gave bit-identical outputs on `51c3a5e59`, so the choice does not change the result.

### Parameter pins and commands on main

`paper_params/check_pins_main.py` ran on a clean `1f79d49aa` checkout on 2026-11-12 (CPU, seconds;
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/check_pins_1f79d49aa.out`). It covers the six pins here and the three Table S3 tracking pins in
`../tables/paper_params/tracking/`. Each pin was copied, then:

- **Columns and migration.** Every pin has the four columns, and `migrate_params_csv` + `load_params_csv` load it.
- **`tune analyze`.** `analyze_params` (what `bfs tune analyze` runs) finds 0 errors. With `/mnt/f/` paths, the
  metadata check reads the 200-file folder.
- **Enum values.** The request builders accept every value: `denoise_cyto3`, `3d_flows`, `seg_tile_grid=cellpose`,
  `hybrid`, `max_gap` 6 and `csv`.
- **Unregistered rows: four in the training, PR #8 and Table S3 pins.** They are `num_timepoints`,
  `preproc_output_folder`, `tp_start` and `tp_end`, written by Load Data. `bfs batch` reads `tp_start`/`tp_end` as
  the preprocessing range (1–200 here); only the GUI reads the other two.
- **Unregistered rows: 41–42 in the 2.34-era published-masks pins.** They are the same four plus retired 2.34 rows,
  such as `zatt_boost_only` and `seg_compile_model`. Main keeps these in the CSV but no code reads them.
- **The 2.34 preprocessing snapshot has no `seg_tile_grid` row.** Main warns that segmentation would use the
  anchored grid. That does not matter for its preprocess-only stage.
- **Pin hashes.** All 9 pins equal `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/SOURCES.out`. Their sources:
  - the two on F: re-hash equal;
  - the training and step 2 files re-hash equal from the local copies;
  - the two `fig5` CSVs and the step 3 CSV are now only on the archive.

`bfs batch` (with `--stages`, `--output-dir`, `--gpu` and `--force`) and `bfs tune analyze` are defined on the
console class at `1f79d49aa` (`dir(BFS2Console())`), so Fire routes them. For `masks/merge_check.py` on main, pass
the pinned copy of the rule E CSV, `MERGE_CSV=<repro>/fig5_lattice/paper_params/published_masks/lattice_20260626_ruleE_bridgefix_merged.csv`
(same bytes, `87604657…`). The script's default path is the moved D: folder. Since `df2b8ce56`,
`fragment_merge.py` has changed only in where the host-RAM budget comes from (#873).

### Route status (2026-11-12)

| Route | Tier | Status on `1f79d49aa` | Evidence |
|---|---|---|---|
| Figure 5 build from frozen data (`bfs-figures figure-5`, `verification/pr8/tier1.sh`) | 1 | valid_static | Byte-identical on 2026-10-27 (`tier1.out`). Figures main still carries that PDF. Not rebuilt here: no rebuilds while a figure freeze is considered |
| v33 numbers from frozen data (`verification/pr8/v33_rerun.sh`) | 1 | fixed | Its D: inputs moved. `BFS_RUN`/`HOCT_RUN` now take the staged copies (above). Re-run 2026-11-12: byte-identical, 92/92 in both modes (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-11-12.out`) |
| PR #8 re-score (`verification/pr8/rescore.sh`) | 1 | valid_static | Runs `uv run` in a figures checkout. Not run under the freeze. The `1f79d49aa` comparison re-scored the archived run with the same scorer (self-test above) |
| Hash chain (`verification/pr8/hash_chain.py <figrepo>`) | 1 | valid_static | Reads `CTC_Tracking_Data/BFS_tracking_figure` on VAST by default (2026-11-25). The BFS candidate is checked against its run of record, the 2026-11-11 rerun on main `1f79d49aa` (`republish_v5/tables3/T3_1_rejoin_fix_main`), which the figures repo was restaged from. The 200 masks are checked by every case's receipt |
| Plotted tracking, script route (`run_tracking.py`, command c) | 2 | verified_on_main | T3_1: 44/44 legend numbers; the JSON differs slightly (above) |
| Plotted tracking, `bfs batch --stages track` | 2 | verified_on_main | T3_3 gives T3_1's JSON. So does Beaker `tableS3_rejoin_fix` (v2.40.0) |
| Plotted tracking, GUI Track page | 2 | valid_static | `pages/track.py` changed since `df2b8ce56` in two ways only: three auto-tune buttons gained keys the assistant can press, and `run_tracking_action` passes `n_planes` to `resolve_track_z_scale`, as the adapter already did. The parity test gained one row (#903). It was not re-run on `1f79d49aa` (no pytest during the S10 benchmark) |
| Beaker `tableS3_cases`, `tableS3_rejoin_fix` | 2 | verified_on_main | Ran 2026-11-10 on image v2.40.0, and its outputs are byte-identical to the `1f79d49aa` workstation run. Its `RERUN` input (`/mnt/d/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu`) moved; both routes now read every input from VAST and plan cleanly on 2026-11-17 ([`regen_plan_all_2026-11-17.out`](../verification_2026-11-16/regen_plan_all_2026-11-17.out)) |
| Published-masks arm (v33 tracking, T3_4) | 2 | verified_on_main | It runs, and it gives a different lineage: 72/92 (above). The archived run stays the record |
| Published masks, preprocessing + rule E segmentation (`bfs batch`) | 2 | valid_static | The pins pass on `1f79d49aa`. Never run as one pass. `merge_check.py` gave 198/200 on main `d41ef7154`/`f30b1d277` |
| From raw, headless (`bfs batch --stages preprocess,segment,track`) | 2 | valid_static | Run 2 on `cf593eaf4` stands for main: 68/92, 106/106 (above). Not repeated on `1f79d49aa` |
| From raw, GUI | 2 | valid_static | No GUI session was run |
| From raw, Beaker | 2 | not_available | ~1,030 GiB of workspace storage at the peak ([why](../regen_main/beaker/README.md#routes-not-run)) |
| From the stitched series on VAST (TIFF folder or OME-Zarr), headless | 2 | verified_on_main (`51c3a5e59`, 2026-11-17) | Both inputs bit-identical at every stage; 377 tracks against the published 374 ([above](#from-the-stitched-series-on-vast-ome-tiff-folder-or-ome-zarr-store)) |
| From the stitched series, GUI | 2 | valid_static | Same project and pages as the GUI steps above; no GUI session was run |
| From the stitched series, Beaker | 2 | planned (2026-12-01, TIFF input, image v2.41.0) | Not run: 770 GB upload plus ~311 GiB of outputs on the workspace storage. The Zarr plan is impractical over a drvfs mount (95,205 files) |
| HOCT arm (Step 2 below) | 2 | valid_static | The scripts exist. HOCT does not depend on BFS. Not rerun; the published HOCT run is the record |
| Staging a run folder for the figure (figures #29 `scripts/stage_fig5_from_run.py`) | build | verified_on_main | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/handoff.csv` names T3_1 and T3_2. #30 staged the run, and `figure_5.pdf` came out unchanged (commit `5895d72`; the PR is open) |

**What remains.**

- **Republishing.** Republishing Figure 5 and Table S3 from main is figures #30. It waits on the decision about a
  figure freeze.
- **The three older Table S3 rows.** Their 16 review items need a human. Until then they stay on their archived
  runs (`14a93ff8b`, 2.37.2, `96dde40f8`).
- **Not run on `1f79d49aa`.** A run from raw, the Track-page parity test, the tier 1 rebuild and `rescore.sh`.
- **Beaker plans.** `tableS3_cases` and `tableS3_rejoin_fix` read every input from VAST and plan cleanly
  (2026-11-17); the from-stitched project plans from VAST too (2026-12-01, above).
- **Not isolated.** Why main's lineage on the published masks changed between `d41ef7154` and `df2b8ce56`.

## Figure 5 in bfs-paper-figures PR #8 (current)

**What changed from v33.** HOCT, the curator truth and the reviews are unchanged. The BFS arm is now a
full tracking rerun at BFS `8ec5ffe75` (PR #842, merged to main as `2f8bea617`; the commit itself is on GitHub as
branch `archive/fig5-tableS3-8ec5ffe75`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`). That rerun tracked a
**BFS 2.37.2 re-segmentation** of the preprocessed images, not the published `ruleE_bridgefix_merged` masks.
It is scored against an amended reference, 106 positive and 89 negative windows, in which one reviewed
division moved from T210 to T211 (`review_update_2026-10-21/`). The figure's numbers therefore differ from
v33 (BFS 106/106 instead of 105/106, 354 IDs instead of 351). `compute_fig5_numbers.py` and
`map_review.py` in this folder compute the **v33** numbers only. The PR #8 numbers come from the figures
repo's own library (`lattice_rejoin_figure.current_tables`), and the commands below re-check them.

### Tier 1: rebuild from the frozen data (CPU, about 45 s, no acquisition drive)

```bash
git clone "$FIGREPO_URL" "$FIGREPO" && git -C "$FIGREPO" checkout --detach "$FIGREPO_COMMIT"   # once
cd "$FIGREPO"
uv sync --frozen --extra images
uv run --frozen --extra images bfs-figures figure-5   # -> results/<today>/figure_5/figure_5.{pdf,ai,svg} + plotting tables
# or, with this folder: compare with the published files, normalise the SVG, check every printed number
bash <BFS checkout>/reproducibility/fig5_lattice/verification/pr8/tier1.sh "$FIGREPO" "$FIGREPO"/figures
```

- **Why `--extra images`.** Figure 5 itself does not need scikit-image, and it builds the same bytes either way: the
  groups built it after a plain `uv sync --frozen`, and the 2026-10-27 re-run used `--extra images`. A plain sync
  *uninstalls* scikit-image, however, and Figures 1–4, S2–S6 and the graphical abstract then fail in the same
  checkout (`../README.md`, "Before you start").
- **The checks' interpreter.** `tier1.sh` runs its checks with `<figrepo>/.venv/bin/python`, the figures repo's own
  environment, which has the pandas that `check_pr8_numbers.py` needs. A third argument names another interpreter.
  The earlier "`<python with pandas>`" placeholder named none.

| Output | Expected | Result 2026-10-27 |
|---|---|---|
| `figure_5.pdf`, `figure_5.ai` (same bytes) | sha256 `6ffbf9fbdf95ec8e56350d1f08a81289ccee582b6d711543ac51428ccc39be33` | **byte-identical** to `figures/figure_5.pdf` at `958e372ae` |
| `figure_5.svg` | differs in `<dc:date>` and in matplotlib's random element ids only | identical after `verification/pr8/compare_svg.py` normalises those (120 ids) |
| printed numbers | `verification/pr8/expected_pr8_numbers.csv` (44 values, each with its legend source) | **44/44** (`check_pr8_numbers.py`) |

Byte identity was shown in WSL with uv 0.12.1, Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3
(`uv.lock` sha256 `fa624b00…`). It was shown again in a clean shell, where uv chose Python 3.13.14
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/tier1.out`). The style registers Arial from `/mnt/c/Windows/Fonts` (`settings/style.py`),
and the PDF embeds subsets of it. A machine with other Arial files, or no Arial, can give different PDF bytes
for the same drawing. That case was not tested here.

The build refuses to plot unless all of these hold (`lattice_rejoin_figure.current_tables`):

- the run receipt says `complete`;
- the decompressed candidate JSON hashes to the comparison receipt's `candidate_sha256`;
- the three frozen reference files hash to the receipt;
- no exclusion changes geometry;
- the reviewed T210 parent→daughter links are correct;
- every predicted division of both trackers falls in a reviewed window.

### Tiers 2 and 3: raw data to the frozen data

All paths are Windows paths; `D:\` is `/mnt/d` and `F:\` is `/mnt/f` in WSL. `L\` is
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Lattice_20260626_AICS61_H2B_2.34_3.13/`.

| Step | When, where, code | Inputs and settings | Output (frozen copy in the figures repo) |
|---|---|---|---|
| 1. Preprocessing | The v33 run, unchanged: see "The published masks", step 1 below | `L\stitched_with_metadata` | `L\preprocessed\FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop\stitched_with_metadata_S0\` |
| 2. Segmentation + first tracking | 2026-10-21 11:39:36–13:42:36 PDT (7,380 s wall, both stages). A headless batch run (log header "Batch Processing Configuration … Stages: segment, track") inside a container (paths `/app`, `/data`; hostname `c77de4e59f1f`) on a WSL2 host (kernel `6.18.40.1-microsoft-standard-WSL2`, as on DT100426), both GPUs. BFS **2.37.2** (tag `v2.37.2` = `3775e399a`; the provenance records the version but `git_commit: None`). Python 3.13.13, torch 2.14.1+cu132, cellpose 4.2.1.1, CUDA 13.2. Built-in `cpdino` from `/app/cellpose_cache/cpdino`, with a TensorRT FP16 engine `cpdino_c1_b32_384x384_fp16_v4.plan` built fresh at the start of the run | `/data/lattice_aics61_full/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0`, a local copy (see Gaps). CSV `D:\BFS_tracking_figure\exp\rerun_2.37.2_dualgpu\configs\processing_parameters.csv` (sha256 `d37e9915…`) is `D:\BFS_tracking_figure\paper_params\training\lattice_training_cellpose.csv` (`afbb9a6f…`) with the project paths changed. It also has six rows the pinned CSV lacks: `seg_roi_manual_threshold=""`, `track_division_birth_order=False`, `track_lineage_override_csv=""`, `track_mitotic_resplit=false`, `track_mitotic_resplit_image_folder=""` and `track_profile=auto`. The file list is the pinned `lattice_filelist_full.csv` with `tp_start,tp_end` = `100,299` instead of `1,200`. Flow smoothing ZYX [2, 2, 2]; the fragment merge ran in the segmentation pass | `D:\BFS_tracking_figure\exp\rerun_2.37.2_dualgpu\` (a copy of the local project): 200 masks in `segmented\FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\stitched_with_metadata_S0\`, and its own tracking, 373 tracks, `tracking_data.json` sha256 `1f05b908…` (= `review_update_2026-10-21/rerun_tracking_data.json.gz`, the "v2.37.2 rerun") |
| 3. Tracking (the plotted BFS run) | 2026-10-22 09:01:49–09:30:22 (1,713 s), WSL conda Python 3.13.13, GPU 0. BFS `8ec5ffe75`, branch `fix/tracked-mask-lineage-consistency`, clean, checkout `/home/derekt/bfs_wt/track_consistency`. Script `run_tracking.py` (sha256 `321b95dc…`, archived as `rejoin_fix_full_2026-10-22/run_tracking.py.txt`) | The step 2 masks, copied and hash-checked (200 hashes in `run_receipt.json`). The step 2 CSV, with six overrides: `track_bead_image_folder` and `track_intensity_image_folder` set to the F: published preprocessed folder, and `track_gpu_devices=0`, `track_gpu_device=0`, `track_gpu_slots_per_device=1`, `track_gpu_auto_tune=False`. Written as the run's `configs\processing_parameters.csv` (`a82b024f…`). The request is built by `params_to_tracking_request` and saved as `resolved_request.json` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2/tracked/stitched_with_metadata_S0/tracking_data.json`, sha256 `f662bd0d…`, 374 raw IDs. Frozen as `rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz` |
| 4. HOCT | Unchanged from v33: see "2. HOCT" below (published ruleE masks, SCIP) | — | `hoct_tracking_data.json.gz` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/beadfilt/hoct/…/tracking_data.json` (`6a761e3c…`) |
| 5. Review inputs | Derek Thirstrup's napari comparison of 2026-10-21 (three cases), added to the v33 reviews | `review_update_2026-10-21/annotations.csv`, `comparison_exclusions.csv` (the reviewed noncells, keyed to the step 2 run), `corrected_reference_windows.csv` (106 positive, 89 negative), and `rejoin_fix_full_2026-10-22/followup_reference.csv` (the 17 follow-up queries extracted from the original scorer) | in the figures repo |
| 6. Scoring | `scripts/compare_tracking_merge_fix.py` (figures repo). The build repeats the same calculation | Steps 3–5. Exclusions are carried over from the step 2 run by unchanged segmentation observation, not by track id | `rejoin_fix_full_2026-10-22/{comparison_metrics,candidate_census,…}.csv` |

**Commands.**

```bash
# a. check the chain on this workstation: run folders vs archive, 200 input-mask hashes (~1 min, read-only)
python3 -I <BFS checkout>/reproducibility/fig5_lattice/verification/pr8/hash_chain.py <figrepo>   # standard library only
#    (reads the moved tracking folder from VAST by default; its candidate check is against the 2026-11-11 run of record)
# b. re-score the archived run (~1 min): every table equals rejoin_fix_full_2026-10-22/
bash <BFS checkout>/reproducibility/fig5_lattice/verification/pr8/rescore.sh <figrepo> <new scratch dir>
# c. re-run step 3 (needs a GPU; ~29 min on one RTX PRO 5000): check out BFS 8ec5ffe75 (GitHub branch
#    archive/fig5-tableS3-8ec5ffe75), or main at 2f8bea617, copy rejoin_fix_full_2026-10-22/run_tracking.py.txt,
#    change ROOT/SOURCE/IMAGES and the two asserts (bfs2 checkout path, commit), and run it from the BFS
#    checkout root. Expect tracking_data.json f662bd0d…
```

Command c was **not run here**, because GPUs were reserved for other jobs. (It has run since: on `df2b8ce56` on
2026-10-31 and on `1f79d49aa` on 2026-11-11, as Table S3 case `T3_1`, together with a control at `8ec5ffe75` that
reproduces `f662bd0d…`; see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).) Main at `2f8bea617` differs from
`8ec5ffe75` in `bfs2/tracking/` only in `orchestrator.py`:

- an all-zero mask is written for a frame with no nuclei;
- terminal-merge detection and repair failures are caught and logged;
- `min_daughter_track_length` is parsed with `_flt_int`.

The manifest says this run reaches neither of the first two paths. That claim was checked only by reading
the diff, not by re-running. Step 2 cannot be repeated bit for bit: TensorRT engines and platforms differ
(see "Determinism").

### Expected numbers (PR #8 legend)

| Panel | BFS | HOCT |
|---|---|---|
| A | 374 raw − 20 noncell = **354 IDs**, 233 final cells | 516 − 39 = **477 IDs**, 234 final cells |
| budgets | 131 + 2×106 = 343 IDs; 131 + 106 = 237 cells; 237 − 2 = 235 viable | same |
| B | division 106/106, follow-up 17/17, false-division 88/89 | 75/106, 6/17, 7/89 |
| C | 107 calls, 1 false positive (T278), 106/106 matched | 75/106 |
| E | TP/FN/FP/TN 106/0/1/88; P/R/F1 0.9907/1.0000/0.9953 | 75/31/82/7; 0.4777/0.7075/0.5703 |
| F | 131 + 107 + 6 − 11 = 233 | 131 + 157 + 32 − 86 = 234 |

HOCT's follow-up score is 6/17 here but 7/17 in v33. The 17 checks are now replayed after the noncell
exclusions, and the one HOCT pass followed track 369, which is excluded as a noncell
(`docs/figure5-evaluation-methods.md`).

### What is bit-exact

| Check | Status | Evidence |
|---|---|---|
| Figure PDF/AI from frozen data | **Byte-identical** (this workstation's fonts) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/tier1.out` |
| SVG | Identical after removing timestamp and random ids | `tier1.out` |
| Scoring tables from the archived JSON | **Byte-identical**, 11/11 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/rescore.out` |
| Archive vs run folders, 200 input masks | **Hash-identical** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/hash_chain.out` |
| v33 numbers (PR #841 check) | Re-run on 2026-10-27 with `verification/pr8/v33_rerun.sh` (command under "Verification"): 92/92 in both modes, CSV byte-identical | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-10-27.out` |
| Step 3 tracking re-run | **Not run here** (2026-10-27). For identical masks and settings, tracking was byte-identical across runs and devices in v33 (see "Determinism"). Since then: `8ec5ffe75` reproduces `f662bd0d…` in today's environment, and main gives `912eaaa7…` with all 44 legend numbers equal ([Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)) | — |
| Step 2 segmentation | **Not expected to be bitwise.** The Windows 2.36.0 re-segmentation matched 38,907/38,908 objects at IoU > 0.5 | see below |

### Gaps (PR #8 version)

- **The step 2 input is not archived.** The container read
  `/data/lattice_aics61_full/preprocessed/...`. Per `review_update_2026-10-21/rerun_source.json`, the project
  lived at `/home/derekt/bfs_local/lattice_aics61_full`, which no longer exists. The D: copy has no
  `preprocessed/` folder. That these images equal the F: published preprocessed folder is **not recorded**,
  and was not verified. The step 3 tracking read its bead and intensity images from the F: folder.
- **The step 2 launch is not recorded.** That covers the container image, its tag and digest, the mount
  layout and the exact command line. The log shows only `bfs batch`-style output (`Stages: segment, track`),
  `bfs2_version 2.37.2` and `git_commit None`. The six extra CSV rows are probably added by 2.37.2's CSV
  migration. Five of them are not in the v2.37.2 `bfs2/config/_default_params.py`, so where they come from
  was not traced.
- **The step 3 Python environment is recorded only as "conda-forge Python 3.13.13".**
- The reference windows and follow-up queries are development annotations, as for v33 (see "Gaps" at the end).

This folder holds three things:

- every input Figure 5 needs that a rerun does not produce: the curator truth and the completed reviews;
- the scorers, ported so that every path is an argument;
- a tool that carries the track-ID-keyed review over to a new tracking output.

These tools score any tracking output against the frozen reviews, a run from raw on main included. The published
Figure 5 is not such a run: it tracks the reviewed 2.37.2 re-segmentation (above). The published-masks (v33) arm is
kept as a comparison.

```
truth/       curator CSVs, frozen curated checks, 39-event partial CTC GT, frozen joint reference, published numbers
review/      completed BFS / HOCT / terminal reviews, keyed by track id of the reviewed runs (README: sha256, meaning)
score/       g_score.py, h_score.py, fig5_lib.py, partial_ctc_eval.py, build_partial_gt.py, compact_ctc.py,
             ctc_partial_eval.py, bead_measure.py, bead_filter.py, ctc_to_json.py, filt_to_ctc.py,
             stage_hoct.py, hoct_cuda_first.py, freeze_truth.py
map_review.py            transfer review verdicts onto a new tracking output (exact or voxel-overlap)
compute_fig5_numbers.py  every number the figure prints -> fig5_numbers.csv (+ tables/, inputs.json)
verify_numbers.py        compare a fig5_numbers.csv with truth/published_fig5_numbers.csv
verification/            numbers computed for the runs listed under "Verification"
```

Run every Python command from the BFS repo root, or anywhere, since the scripts put the
enclosing checkout first on `sys.path`. Each script prints `bfs2.__file__`; check it, because the
editable install in the `bfs2` conda env points at another checkout. CPU only: no scoring step
uses a GPU.

## Where every Figure 5 number comes from

The tracker outputs are BFS **pr777_lattice**
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0/tracking_data.json`,
sha256 `e89811f9…`, code 96dde40f8, two-pass, on the published masks) and HOCT bead-filtered
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/beadfilt/hoct/…/tracking_data.json`, `6a761e3c…`). Both
were run on the published masks `F:\…\testing\ruleE_bridgefix_merged`.

| Panel | Numbers (BFS / HOCT) | Computed from | Code (port) |
|---|---|---|---|
| A | Raw output IDs are 372 / 516. BFS excludes 5 fiducials (IDs 1–4, 20) and 16 reviewed noncells (11 bead, 5 apoptotic debris). HOCT excludes 39 reviewed noncells (20 bead, 19 debris); 3 more candidates are retained because they have descendants or a mixed history. Final cumulative IDs are 351 / 477; final cells 233 / 234. The budget is N0 = 131, D = 106, A = 2: expected IDs 343, expected cells 237, viable 235. Differences from the viable budget: −0.85% / −0.43%. | Run `fiducials.csv`; `review/bfs/annotations.csv` (later starts, class bead/apoptotic_debris); `review/hoct/*` + `deduplication.csv`; positive windows (D); `review/remaining` terminals BFS218/219 (A) | `fig5_lib.derive_census`, `bfs_noncell_exclusions`, `hoct_noncell_candidates`, `validate_remaining` |
| B | Division checks 105/106 and 75/106; follow-up 17/17 and 7/17; false-division checks 88/89 and 7/89 | Joint reference: 106 positives (BFS division audit + HOCT T120) and 89 negatives (13 literal FALSE + BFS T278 + 75 HOCT-rejected calls). Follow-up from `g_score` | `fig5_lib.joint_events`, `score_windows`, `event_window_recall` (8 µm, birth window); `g_score.followup_checks` |
| C | 106 recorded BFS binary calls (1 author-rejected, T278 parent347); matched confirmed events 105/106 (99.06%) and 75/106 (70.75%). Legend: 39-event strict CTC 37/39 and 24/39; event rule 39/39 and 27/39 | Same windows. `truth/partial_ctc` + marker overlaps of the tracked masks / HOCT RES | `score_windows`; `partial_ctc_eval.py` + `fig5_lib.division_scores` (cross-checked with py-ctcmetrics `raw_division_metrics`) |
| D | BFS: 131 initial, 212 daughters, 6 continuations, 2 later parentless. HOCT: 131, 314, 0, 32. Expected: 131 + 212 | The review-filtered graphs of A | `derive_census` (origins) |
| E | BFS TP/FN/FP/TN 105/1/1/88, P = R = F1 = 0.990566. HOCT 75/31/82/7, P 0.477707, R 0.707547, F1 0.570342. HOCT's 157 predictions: 75 author-rejected, 7 in literal negative windows, 74 matched to confirmed events, 1 directly confirmed | B's check table | `review_check_metrics`; HOCT prediction audit (`compute_fig5_numbers.figure_mode`) |
| F | BFS 131 + 106 + 2 − 6 = 233; HOCT 131 + 157 + 32 − 86 = 234 | Graphs of A/D | `population_balance` |
| pre-review | 52/52, 17/17, 13/13 vs 34/52, 7/17, 7/13 | `truth/curated_checks.json` | `g_score.py` / `h_score.py` |

`truth/published_fig5_numbers.csv` lists all 92 published values with their legend source. The
figure library additionally checks each of these, and so does the port in `--mode figure`:

- every BFS and HOCT binary prediction has a verdict, or an accepted prior confirmation, or a window;
- each prediction is credited once;
- prior confirmations equal the g_score FOUND events.

## Who made the manual inputs

Every curator verdict in `truth/` and every review in `review/` was made by Derek Thirstrup. This comes from
the author; the CSVs themselves have no reviewer column. HOCT ran with the SCIP solver because no Gurobi
licence was available. `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/hoct/run.log` records "Solver failed with
Gurobi … Gurobi license is not available. trying Scip." (PySCIPOpt 6.2.1, `env/hoct.pip.txt`). A rerun on a
machine with a Gurobi licence would take the other solver and can give different links.

## The published masks: raw to `testing\ruleE_bridgefix_merged`

Both trackers in Figure 5 ran on `F:\Lattice_20260626_AICS61_H2B_2.34_3.13\testing\ruleE_bridgefix_merged`
(200 `stitched_with_metadata_S0_C1_T0100..T0299_cp_masks.tif`, uint16, written 2026-09-15 14:55–15:23).
The archive does not hold that folder under its name; the same 200 files (same names, sha256-identical, 2026-11-17)
are the masks of the republish's T3_4 case, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3/T3_4_original_pubmasks_main/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0`, and `repro_settings.py` maps the workstation folder there.
The paper keeps these masks as published; do not regenerate them. They were made in three steps, each
on a different checkout. All paths are under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Lattice_20260626_AICS61_H2B_2.34_3.13/` (`L\`).

| Step | When / where / code | Inputs and settings | Output |
|---|---|---|---|
| 1. Preprocessing | 2026-09-11 13:53:13–16:24:07 (9054 s), GUI, native Windows (`DT100426`, 2x RTX PRO 5000 Blackwell, CUDA 13.2, Python 3.13.12), BFS 2.34.0, branch `feat/tiff-folder-lattice-pipeline`. The provenance records `0b6b6401a`, clean; see the note below. | `L\paths_csv\file_list_20260910_144250.csv` (sha256 `97a48a81…`, the 200 stitched OME-TIFFs), channel 1, timepoints 1–200. Fixed-offset black reference 100, z-attenuation `exp`, Cellpose 3 `denoise_cyto3`, crop 115% on channel 1 (ROI from timepoint 199). Full request: the provenance file. Settings snapshot: `L\configs\processing_parameters_20260911_135313.csv` (sha256 `2c4e5fcd…`) | `L\preprocessed\FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop\stitched_with_metadata_S0\` (200 `*_C1_T*.tif`) |
| 2. Segmentation | 2026-09-12, masks written up to 17:56, headless, WSL, `L\lineage_qc\analysis_20260912\full_run.py` step 1 (sha256 `c82c3fa1…`), checkout `C:\dev\BFS2_NoGPL3_BranchTest\BFS` at `4b8f01e6` (its reflog shows HEAD there from 2026-09-11 17:35 to 2026-09-12 20:44) | `run_segmentation_batch` on step 1's output, base `L\configs\processing_parameters.csv` as it was then, plus the script's overrides: `seg_model_nuc=cpdino`, `seg_nuclei_cellprob_threshold=0.0`, `seg_nuclei_flow3d_smooth_z=2.0`, `seg_nuclei_flow3d_smooth_xy=2.0`, `seg_nuclei_min_size=1000`, `seg_skip_if_exists=True`, `seg_gpu_devices=0,1`, `seg_gpu_slots_per_device=1`, `seg_gpu_auto_tune=False`. TensorRT FP16 engine `cpdino_c1_b32_384x384_fp16.plan` (sha256 `5af8baf5…`, `testing\full_smooth2\.trt_cache\`) | `L\testing\full_smooth2\_S0\*_cp_masks.tif` (200). `L\segmented\stitched_with_metadata_S0\` holds the same files (T0100 identical, sha256 `59be8c5d…`) |
| 3. Fragment merge (rule E + bridge fix) | 2026-09-15 14:55–15:23, WSL, worktree `C:\dev\BFS2_NoGPL3_BranchTest\wt-merge-bridge` at `8902adbf` (branch `fix/merge-rule-bridging`, committed 14:55:03, 42 s before the first output file). The code reached main squashed in #764 (`23abf21e9`). | `merge_oversegmented_nuclei` with `seg_merge_min_volume_um3=150`, `seg_merge_union_max_um3=1000`, `seg_merge_rounds=1` | `L\testing\ruleE_bridgefix_merged\` |

`full_run.py` also has a step 2 (`fragmerge_gpu.merge_fragments_gpu`, guard 1600 µm³, into
`full_smooth2\merged_masks`) and a step 3 (tracking). **Neither produced the published masks.** The
published merge is step 3 of the table, run three days later.

**The pinned CSVs.**

- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig5/lattice_20260626_cellpose.csv` (sha256 `2eba8847…`) reproduces
  step 2. It is the base CSV with full_run.py's overrides written in, except `seg_gpu_devices`, which only
  places work on devices.
- `lattice_20260626_ruleE_bridgefix_merged.csv` (sha256 `87604657…`) is the same CSV plus
  `seg_merge_fragments=True`, `seg_merge_min_volume_um3=150`, `seg_merge_union_max_um3=1000`,
  `seg_merge_rounds=1` and `seg_reject_hot_specks=False`. A segmentation run with it does steps 2 and 3 in
  one pass, because `apply_fragment_merge` runs before the mask is written (`bfs2/segmentation/orchestrator.py`).
- `lattice_20260626_anchored.csv` is for new work only.

**INDEX.json hashes are of LF-normalised text.** Every `source_sha256` in `paper_params\INDEX.json`
(Figs 2, 3 and 5) is the sha256 of the source CSV **after CR removal**, not of the bytes on disk. The GUI
writes these snapshots with CRLF endings. Verify with
`tr -d '\r' < <csv> | sha256sum`. For example, `configs\processing_parameters_20260912_190814.csv` is
`a1188625…` on disk and `567e8fcb…` (the INDEX value) normalised. The later `20260911_163553` snapshot
is written LF and hashes to `567e8fcb…` directly, because its keys and values are identical (779 rows).

**Preprocessing commit.** The run started at 13:53:13, when the checkout's HEAD was `ffa45530`
(committed 13:51:06). `0b6b6401a` was committed at 14:04:09, during the run. The provenance file
records `0b6b6401a`, not dirty, so its git fields were read after that commit. The code that ran is
therefore `ffa45530` plus possibly the working-tree edit that became `0b6b6401a`. That edit only
changes the worker count of the fixed-offset black-reference stage (`black_reference.py`,
`preprocessing/orchestrator.py`, +114/−8 with a test). Preprocessing has not been re-run to check it.

### What reproduces bit for bit

| Step | Check | Result | Evidence |
|---|---|---|---|
| 2. Segmentation | Main `b223645cc` + `lattice_20260626_cellpose.csv` (with smoothing 2/2), WSL, the original engine `5af8baf5…`, T0100 and T0250. Repeat runs. The publication code `4b8f01e6` itself. | **Voxel-identical** on 2/2 frames (148 and 235 objects), repeats identical, `4b8f01e6` identical. **Not** identical with the pre-fix CSV (smoothing 0/0): 149 objects, 8 identical. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test/REPORT.md`, `cmp\summary.csv` rows whose key starts `fig5` (T0100, T0250) |
| 3. Fragment merge, publication code | `wt-merge-bridge` at `8902adbf`, `apply_fragment_merge(masks, params)` with `lattice_20260626_ruleE_bridgefix_merged.csv` on `full_smooth2\_S0`, GPU, all 200 frames (2026-10-16) | **Voxel-identical on 200/200** | `masks/merge_check.py`, output `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/masks/merge_check_8902adbf_gpu_200.txt` |
| 3. Fragment merge, current main | Main `d41ef7154`, same call and CSV, CPU, all 200 frames; T0139/T0165/T0205 also on GPU | **198/200 voxel-identical.** T0165 and T0205 differ, the same on CPU and GPU. In each, one published label is over the 1000 µm³ union ceiling: 1,076 µm³ (T0165 label 93) and 1,400 µm³ (T0205 label 181). Main keeps each as two labels (842 + 234 and 910 + 490 µm³); no other voxel differs. The cause is `5ed933869` "apply the Rule D volume ceiling to the merged component" (2026-09-25, in #764): `8902adbf` checked the ceiling per pair, so a chain A-B then B-C could pass while A-B-C exceeded it. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/masks/merge_check_main_d41_cpu_200.txt`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/masks/split_map.txt` |
| 1. Preprocessing | — | **Not re-run.** Denoise is not bit-identical across platforms or engines. | — |

A full re-segmentation from raw on another platform or engine is **not** expected to be bitwise. The
Windows 2.36.0 run matched 38 907/38 908 objects at IoU > 0.5; see "Determinism" and the
`win236_resegmented` arm. That is why the figure keeps the published masks.

**So the published masks are one rule-D fix behind main.** Two of their 38,908 objects (200 frames) are merges that
current BFS would refuse. The figure keeps them as published. A new run on main gives the two extra labels.

Re-run step 3 on the published segmentation from the root of the BFS checkout under test. The script prints
`bfs2.__file__` and asserts that it lies inside the current directory, so the checkout you `cd` into is the code
that runs. GPU takes about 3 s per frame and CPU about 13 s, and the two give identical labels. Main has no
`reproducibility/` folder, so both commands read the script from a checkout of this PR (`<BFS checkout>`, branch
`feat/reproducibility-workflow`).

```bash
# bitwise: the publication code (worktree of C:\dev\BFS2_NoGPL3_BranchTest\BFS at 8902adbf, branch fix/merge-rule-bridging)
cd /mnt/c/dev/BFS2_NoGPL3_BranchTest/wt-merge-bridge && python - gpu all < <BFS checkout>/reproducibility/fig5_lattice/masks/merge_check.py
# current main: 198/200, T0165 and T0205 differ as described. Interpreter: the bfs2-trt11 env (step 0).
# Since 2026-11-09 the script's default MERGE_CSV (on D:) is gone: pass the pinned copy, same bytes (87604657…).
cd <BFS main checkout> && MERGE_CSV=<repro>/fig5_lattice/paper_params/published_masks/lattice_20260626_ruleE_bridgefix_merged.csv \
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 ~/miniforge3/envs/bfs2-trt11/bin/python - cpu all \
    < <BFS checkout>/reproducibility/fig5_lattice/masks/merge_check.py
```

The second command is the one the 2026-10-27 clean-shell re-check ran on main `f30b1d277`. It gave 198/200, with T0165
and T0205 differing exactly as in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/masks/merge_check_main_d41_cpu_200.txt`
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/fig5_merge_check_main.out`, 51 min on CPU). The interpreter of the 2026-10-16 GPU run
on `8902adbf` was not recorded.

On `8902adbf`, use the GPU path. Its NumPy fallback only triggers on `ImportError`, so on a host where CuPy
imports but has no device it raises `cudaErrorNoDevice` instead of falling back.

## Run it yourself: GUI and headless

`<repro>` below is this `reproducibility/` folder, from the BFS branch `feat/reproducibility-workflow` (PR #841).
Main does not contain it yet (still true on `1f79d49aa`, 2026-11-12).

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31 (from raw: 2026-11-07)

The commands below were written for BFS main `df2b8ce56`, current main on 2026-10-31. On `1f79d49aa` they run
unchanged; what ran there, and the route status on 2026-11-12, is in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). Each cell says what had actually
been done with that route by 2026-11-09.

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Published masks, step 1 (preprocess) | CPU-checked only (the CSV: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | CPU-checked only (same check) | not available (not planned on its own; see "A new run from raw") |
| Published masks, steps 2–3 (segment, rule E) | CPU-checked only (the CSV, as above) | CPU-checked only (same check). The published route is two scripts, `full_run.py` and `apply_fragment_merge`, not `bfs batch` | not available (not planned) |
| PR #8 step 2, track stage (Table S3 "BFS rerun") | CPU-checked only (Track-page parity test, below) | **executed on GPU** (2026-10-31, `df2b8ce56`: `bfs batch --stages track` on the 2.37.2 masks; `republish_v5\tables3\T3_3_rerun_track_main`, compared in `tables3\compare\summary.md`) | not available (not planned) |
| PR #8 step 3 (plotted) | CPU-checked only (Track-page parity test) | not available (the published route is the script `run_tracking.py`; it was **executed on GPU** 2026-10-31 on `df2b8ce56` as `T3_1_rejoin_fix_main`) | **executed on GPU** (2026-10-31, image of `df2b8ce56`, `tableS3_rejoin_fix`, tables guide): `tracking_data.json` byte-identical to `T3_1_rejoin_fix_main` |
| Tracking of the published masks (the `pubmasks` arm; Table S3 "BFS original") | CPU-checked only (Track-page parity test) | **executed on GPU** (2026-10-31, `df2b8ce56`: `T3_4_original_pubmasks_main`) | not available (not planned) |
| A new run from raw | CPU-checked only (the CSV) | **executed on GPU** (2026-11-07, `df2b8ce56`, workstation, both GPUs; `verification/fig5_from_raw_main/`): 382 tracks; 61/92 v33 numbers in frozen mode, division checks 101/106, 59 cases queued for review. One resume after the output drive filled (see "fig5_from_raw_main in detail"). Run 2 (2026-11-09, with #900 and #902; `verification/fig5_from_raw_v2/`): 375 tracks, **68/92**, division checks 106/106 (see "fig5_from_raw_v2 in detail") | planned only (Beaker dry run `fig5_from_raw`). Not run on Beaker: with its stage outputs it needs ~1,030 GiB of workspace storage at the peak, against 825 GiB free on 2026-11-01 ([why](../regen_main/beaker/README.md#routes-not-run)). It ran headless on the workstation instead |

- **The tracking reruns.** They were run by `republish_v5\tables3\bin\run_job.sh <case>`
  ([`../regen_main/tables3/`](../regen_main/tables3/)), which calls `track_worker.py`. The worker's `batch` route runs
  `python -m bfs2.cli batch <case>/configs/processing_parameters.csv <case>/paths_csv/file_list.csv --stages track
  --output-dir <case>`, on a copy of the run's CSV and the 200 hash-checked masks.
  The `script` route is the archived `run_tracking.py` with only its root and commit asserts changed. On main, all 44
  Figure 5 legend numbers are equal to the published ones
  ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-5-and-table-s3)).
- **Until 2026-11-07 no segmentation or preprocessing stage of Figure 5 had run on a GPU on main.** The run from
  raw that day is the first (row "A new run from raw").
- **The check.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/tune_analyze_df2b8ce56.out` has the same findings as the 2026-10-27 run on `f30b1d277`;
  only the header line differs.
- **The Track-page parity test** (`tests/test_ui/test_track_page_request_parity.py`) was re-run on `df2b8ce56` on
  2026-10-31 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_df2b8ce56.out`).
- **Raw inputs.** The 200-file stitched lattice TIFF folder the runs read is on the local F: drive
  (`F:\Lattice_20260626_AICS61_H2B_2.34_3.13\stitched_with_metadata`, 770 GB, `../datasets.csv`). It has no public
  copy and is not on VAST. The `\\allen\aics\lumenoid` copy named at the top of this guide differs from it by about
  250 B per file (OME-XML re-embedded on 2026-11-06), so it is not a byte copy of the run input.

Every BFS stage behind Figure 5, with the CSV to run it again. The CSVs and file lists are pinned in
`paper_params/`, with carriage returns removed (the repo stores `*.csv` with LF endings). `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/SOURCES.out`
lists each source and both sha256; Run from this folder, `python3 ../common/pin_params.py paper_params/SOURCES.tsv --check` re-checks them.
The two PR #8 tracking CSVs are also pinned, with the same bytes, in `../tables/paper_params/tracking/`.

| Data | Stage(s) | How it actually ran | Pinned CSV | File list |
|---|---|---|---|---|
| Published masks, step 1 | preprocess | GUI, BFS 2.34.0, 2026-09-11 | `paper_params/published_masks/processing_parameters_20260911_135313.csv` (the settings snapshot of step 1; `2c4e5fcd…` on disk) | `paper_params/published_masks/file_list_20260910_144250.csv` (`97a48a81…` on disk) |
| Published masks, step 2 | segment | **Script**, not `bfs batch`: `full_run.py` step 1 (`run_segmentation_batch`) at `4b8f01e6` | `paper_params/published_masks/lattice_20260626_cellpose.csv` (`2eba8847…`; the base CSV with `full_run.py`'s overrides) | same list |
| Published masks, step 3 | segment | **Script**: `apply_fragment_merge` in `wt-merge-bridge` at `8902adbf` | `paper_params/published_masks/lattice_20260626_ruleE_bridgefix_merged.csv` (`87604657…`). It does steps 2 and 3 in one segmentation pass | same list |
| v33 BFS arm (`pr777_lattice`) | track | **Harness** `work/combined/m_run.py` (the `cmd` in `exp/pr777_lattice/monrun.json`), with a hand-built parameter dict (`params_used.json`). Do not reuse it on main (step 1 below). Its `bfs batch` equivalent is `pubmasks_main_d41`, whose JSON is byte-identical to `fig5_main` | `paper_params/training/lattice_training_cellpose.csv` (`afbb9a6f…`) | `paper_params/training/lattice_filelist_full.csv` |
| PR #8 step 2 | segment, track | `bfs batch`, BFS 2.37.2, in a container | `paper_params/pr8/step2_processing_parameters.csv` (`d37e9915…`) | `paper_params/pr8/step2_lattice_filelist_full.csv` (`tp_start,tp_end` = 100, 299) |
| PR #8 step 3 (plotted) | track | **Script** `run_tracking.py` (command c above). It builds its request with `params_to_tracking_request`, the `bfs batch` adapter | `paper_params/pr8/step3_processing_parameters.csv` (`a82b024f…` on disk, CRLF) | none |
| A new run from raw on main | preprocess, segment, track | GUI or `bfs batch` (step 1 below) | `paper_params/training/lattice_training_cellpose.csv` | `paper_params/training/lattice_filelist_full.csv` |

**Validation.** Each row was checked with `bfs tune analyze --stages <stages>`, CPU: on main `f30b1d277` on
2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/tune_analyze.out`) and on `df2b8ce56` on 2026-10-31 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/tune_analyze_df2b8ce56.out`,
same findings). The command is in `../fig1_platform/README.md`, "Run it yourself". Every row had
0 errors. With the file list's `F:\` path rewritten to `/mnt/f/`, the metadata check read the 200-file stitched TIFF
folder and found no anisotropy or channel-index problem.

**Headless, on current main.** Run from the root of the BFS checkout. Copy the CSV first: `bfs batch` migrates the
CSV it is given in place.

```bash
cd <BFS main checkout> && python -c "import bfs2; print(bfs2.__file__)"   # must be inside this checkout
mkdir -p <proj>/configs <proj>/paths_csv
cp <repro>/fig5_lattice/paper_params/training/lattice_training_cellpose.csv <proj>/configs/processing_parameters.csv
cp <repro>/fig5_lattice/paper_params/training/lattice_filelist_full.csv <proj>/paths_csv/file_list.csv
# edit as described in step 1 below; point the file list's folder at the 200 stitched OME-TIFFs, archived since
# 2026-11-25 at $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata
# (the same bytes as the workstation copy the runs read; the \\allen\aics\lumenoid\...\deskewed\100-299\stitched\
# copy differs by about 250 B per file, see the top of this guide). from_stitched/make_project.py does all of this.
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages preprocess,segment,track --output-dir <proj> --gpu
```

The other rows work the same way, each with its own CSV and stages:

- the published-masks chain: `--stages preprocess` with the step 1 snapshot, then `--stages segment` with the rule E
  CSV;
- PR #8 step 2: `--stages segment,track` with its CSV and list.

**GUI, on current main.** Follow step 1 below:

1. Change project, then Create Project Dir.
2. Import Parameters CSV.
3. Load Data, timepoints 1–200.
4. Preprocessing, Segment and Track, each with "Skip if exists" unticked. Alternatively, use the Pipeline page with
   "Force Rerun All".

On main, the Track page builds the same `TrackingRequest` as `bfs batch`.
`tests/test_ui/test_track_page_request_parity.py` passed 12/12 on `f30b1d277` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`).
The Figure 6 work ran one CSV through a real GUI session and through `bfs batch`, and got byte-identical
preprocessing, segmentation and tracking. It is recorded with the Figure 6 guide, in
[`../fig6_liberali/`](../fig6_liberali/), which is written separately; it was not re-checked here.

**Script steps in the GUI.** The two script steps of the published masks (`full_run.py` and `apply_fragment_merge`)
correspond to one Segment-page run with the rule E CSV, because `apply_fragment_merge` runs before the mask is
written. Each step was reproduced only on its own and only outside the GUI:

- step 2 with the regen harness, on main `b223645cc` with the cellpose CSV, for T0100 and T0250;
- step 3 with `merge_check.py` (table "What reproduces bit for bit").

A single pass with the rule E CSV was not run, either in the GUI or headless.

For the plotted PR #8 step 3, the GUI equivalent is the Track page with the pinned step 3 CSV, in a project whose
`segmented/` holds the step 2 masks. `run_tracking.py` writes its six overrides into that CSV, builds the request
with `params_to_tracking_request(params, masks_dir=…, output_dir=…, channel='C1')` and calls
`bfs2.api.run_tracking`. The Track page builds its request with the same adapter (parity test above). No such GUI
run was made.

**None of these GUI runs was repeated here.** The headless run from raw was, on 2026-11-07 (route status above).
The tracking determinism and mask non-determinism under "Determinism" apply.

### Beaker

(2026-10-31. On 2026-11-10 the regen queue ran the Figure 5 tracking routes on the v2.40.0 image; see
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).) The same CSVs and file lists as the headless route, run by `bfs batch` inside the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`; `beaker_run.py` now defaults to the latest release's image, so pass
`--image derekt/bfs2-gpu-main-df2b8ce56` to repeat these runs exactly) through [`../common/beaker_run.py`](../common/BEAKER.md).
`plan` is a dry run. `go` (or `run`, `status`, `collect`) follows it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The commands below were planned on the image of `568fced4e` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.out`)
and have not run on Beaker; why is in the route status above. The routes that did run are in
[`../regen_main/beaker/`](../regen_main/beaker/README.md).

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/fig5_lattice/paper_params
D={project}/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0
$B plan <stage>/fig5_from_raw --run fig5_from_raw --stages preprocess,segment,track --batch-arg=--gpu \
    --upload-from-filelist --params $PP/training/lattice_training_cellpose.csv \
    --filelist $PP/training/lattice_filelist_full.csv \
    --set "track_bead_image_folder=$D" --set "track_intensity_image_folder=$D"
```

`{project}` is the project folder on `/data`, so the two image-folder rows point at the project as step 1 below
asks. The plan uploads the whole stitched folder, about 770 GB (718 GiB), and the run writes about 311 GiB of stage
outputs beside it (the published run's folders: Raw_Crop 100, FixedOffsetCorrected_Crop 82, + attenuation 75,
denoised 48, segmented 2, tracked 4). That peak, ~1,030 GiB, is more than the workspace storage had free on
2026-11-01 (825 GiB). This route was planned only. The helper uploads a folder whole, so a shorter frame range in
the file list does not shrink the upload, and splitting the run by timepoint would not be the same run: the
z-attenuation time model (`zatt_time_model=auto`) is fitted across all 200 timepoints.

## Step by step

### 0. Environments

`reproducibility/env/*.pip.txt` records the paper environments. Check yours with
`<python> reproducibility/env/check_env.py <name>`. The environments are:

- `bfs2-trt11`: current main on 2026-10-27, used for timings and real runs. The 2026-11-11 runs on `1f79d49aa`
  used `/home/derekt/envs/bfs2-t114` (torch 2.15.0+cu134, TensorRT 11.4; `../env/bfs2-t114.pip.txt`) and its
  Cellpose 3 twin `bfs2-cp3-t114`;
- `bfs2-cp3`: the Cellpose 3 denoise environment;
- `hoct`: hoct 0.2.0, default model `general_v1`.

py-ctcmetrics 1.3.3, used for the official cross-check, is in `bfs2`.

### 1. BFS from raw on current main (GUI or `bfs batch`)

Settings: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/training/lattice_training_cellpose.csv`, pinned here as
`paper_params/training/lattice_training_cellpose.csv` (same bytes), with the old Cellpose tile grid that the
published masks used (`lattice_training_anchored.csv` is the 2.36+ default). Read `TRAINING_GUIDE.md` there: it covers what each setting is for, the 300 GB of
disk a run needs, and the expected numbers. Copy the CSV into a new project folder as
`<proj>/configs/processing_parameters.csv`. Point `project_root`, `file_list_csv`/`raw`/`csv_filepath`,
`track_bead_image_folder` and `track_intensity_image_folder` at the project, and set
`cp3_python` to the bfs2-cp3 interpreter. With the image folders unset the bead filter is skipped,
and the only sign is a warning in the log.

**GUI:** follow TRAINING_GUIDE "Running it in the GUI" steps 1–6 (Change project → Import
Parameters CSV → Load Data 1–200 → Preprocessing → Segment → Track, with "Skip if exists" off).
**The guide's step 6/7 caveat is fixed on main.** The guide says the Track page ignores
`track_max_gap` (gap 3 instead of 6, 395 tracks, 16/17). That held for 2.36.0. Since #815
(4cafb14f7), `pages/track.py` builds its request with the same adapter as `bfs batch`:
`dataclasses.replace(params_to_tracking_request(params, …))` (track.py L2993 at d41ef7154, L2994 at f30b1d277).
`params_adapter.py` L913 (L917 at f30b1d277) maps `track_max_gap` → `TrackingRequest.max_gap_length`, and
`tests/test_ui/test_track_page_request_parity.py` pins the parity (12 passed on d41ef7154, and again on
f30b1d277: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`). On
main, a GUI Track run and a `bfs batch` Track run are the same request, so the extra
`--stages track --force` re-run is no longer needed to get gap 6. It is still needed on 2.36.0.

**Headless:** run from the checkout under test (`python -m bfs2.cli` at the repo root; the
`bfs` console script resolves to whichever checkout is installed):

```bash
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages preprocess,segment,track --output-dir <proj> --gpu
```

The output lands in
`<proj>/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0/`
(`tracking_data.json`, `fiducials.csv`, `*_tracked.tif`).

**Published-masks comparison arm** (tracking only):

1. Symlink the published masks (`F:\…\testing\ruleE_bridgefix_merged\*_cp_masks.tif`; on VAST, the T3_4 copy named in
   the section above) into
   `<proj>/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/`.
2. Symlink the published `preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0`
   into `<proj>/preprocessed/…`.
3. Run `--stages track`. This is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/BFS_repro_runs/lattice_pubmasks`.

**Do not use `work/combined/m_run.py`** (or `lat_cpu.sh`) to run BFS tracking. It passes a hand-built
params dict without `track_size_weight` / `track_dist_weight_in_cost` / `track_output_format` /
`track_method`. #815 unified the adapter defaults to the registry values (0.3 / 0.1, against the
figure's 0.5 / 0.03), so on current main that harness tracks with different weights. The result is
375 tracks and 15/17 follow-up (`repro_main_d41/lattice_main_cpu`), and it is not a valid comparison.
Always run the full CSV.

### 2. HOCT (on the same masks as the BFS arm it is compared with)

```bash
python score/stage_hoct.py --images <proj>/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0 \
    --masks <masks dir> --out <hoct>/stage
CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/hoct/bin/python score/hoct_cuda_first.py track <hoct>/stage/images <hoct>/stage/masks \
    -o <hoct>/RES -f ctc --overwrite -d cuda --scale 1 --scale 0.14499219272808386 --scale 0.14499219272808386 --scale 0.14499219272808386
python score/ctc_to_json.py <hoct>/RES <hoct>/conv --workers 3                                  # 543 tracks (published)
python score/bead_measure.py --run <hoct>/conv --kind hoct --masks <hoct>/RES --images <Denoised_Crop dir> --out <hoct>/beads/hoct_p99.json
python score/bead_filter.py --run <hoct>/conv --kind hoct --p99 <hoct>/beads/hoct_p99.json --out <hoct>/beadfilt   # 543 -> 516
```

`hoct_cuda_first.py` only initializes CUDA before importing hoct (a WSL2/Blackwell driver quirk).
The `--scale` arguments are time then z, y, x. The bead filter applies one rule to every arm:

- A: BFS's own fiducial test;
- B: the 19 curated bead points;
- C: bead fragments.

It detaches beads and never deletes a cell. Optional full CTC cross-check:
`filt_to_ctc.py`, then `compact_ctc.py`, then `ctc_partial_eval.py` (HOCT 24/39 in
`partial_ctc_metrics.json`).

### 3. Score

```bash
python score/build_partial_gt.py --out <gt>                 # once; from truth/partial_ctc/events.json (~10 min)
python score/partial_ctc_eval.py --gt <gt> --bfs-run <bfs run>/stitched_with_metadata_S0 --out <o>/partial_bfs --official
python score/partial_ctc_eval.py --gt <gt> --ctc-res <hoct>/beadfilt/RES-or-RES --out <o>/partial_hoct --official
# the reviewed runs are read from the VAST archive (D:\BFS_tracking_figure moved there on 2026-11-09)
python map_review.py --tracker BFS --reviewed-run $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0 \
    --new-run <bfs run>/stitched_with_metadata_S0 --review review --out <o>/review
# only if HOCT was re-run:
python map_review.py --tracker HOCT --reviewed-run $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/beadfilt/hoct \
    --old-masks $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/hoct/RES --new-run <hoct>/beadfilt --new-masks <hoct>/RES \
    --review <o>/review --out <o>/review
python compute_fig5_numbers.py --arm <name> --bfs-run <bfs run> --hoct-run <hoct>/beadfilt/hoct --review <o>/review \
    --bfs-partial-ctc <o>/partial_bfs --hoct-partial-ctc <o>/partial_hoct --out-dir <o>/numbers
python verify_numbers.py <o>/numbers/fig5_numbers.csv --mode frozen     # diff against the published values
```

`compute_fig5_numbers.py --mode both` (the default) writes two sets of rows:

- **figure**: the exact v33 computation. It raises if any prediction or later start of the run has no
  verdict, which is the right outcome for a re-segmented run until its re-review queue is done.
- **frozen**: scores against `truth/joint_reference_windows.csv` and `truth/apoptosis_events.csv`, and
  lists everything unreviewed in `tables/needs_review.csv` instead of failing.

`--hoct-run` is the directory that holds the bead-filtered `stitched_with_metadata_S0/tracking_data.json`
(`bead_filter.py --out <hoct>/beadfilt` writes it under `beadfilt/hoct/`). Passing `beadfilt` itself is refused,
because the review is bound to that JSON's path and sha256.

For a new run, report the frozen numbers. Report the figure numbers only once `needs_review` is
empty and the new verdicts have been added to the review files.

### 4. map_review.py: exact vs overlap

- **Detections.**
  - *Exact*: same timepoint, same input-segmentation label and same centroid; or same timepoint and
    same centroid, because merge/split steps renumber labels of identical objects. fig5_main had
    2 such detections.
  - *Overlap*: otherwise, the best voxel IoU ≥ 0.5 between the two runs' label masks (BFS
    `*_tracked.tif` hold track ids; HOCT `RES/mask*.tif` hold CTC labels). This takes about 10 s per
    frame, so a fully re-segmented run took 33 min for the BFS review (win236).
  - `--mode exact` never reads masks. `--mode overlap` IoU-matches everything. `--mode auto` (the
    default) uses exact where it holds and IoU for the rest.
- **Tracks.** Each track gets the majority new track. Its status is one of `exact`,
  `one_to_one_overlap`, `partial` (the new track gained or lost detections), `unmapped`, or
  `+shared_new_track` (two old tracks landed on one new track).
- **Cases.** A case is transferred only if the event still exists in the new run. A division needs the
  same mother → the same two daughters at the same birth frame. A parentless case needs the same start
  frame and no parent. A terminal case needs the same last frame and no children. Rows that fail are
  dropped from both annotations and template.
- **Coverage.** `coverage_audit.csv` is rebuilt from the new run. Every new division or later start
  that is not the image of a reviewed case becomes `needs_review`.
- **Reports**, in `map_report/`:
  - `track_map_*.csv`
  - `detection_map_nonexact_*.csv`
  - `case_map_*.csv` (every reviewed case → new id or reason)
  - `needs_review_*.csv`: the re-review queue. Open those cases in napari with the same template columns.
  - `summary_*.json`
- **Binding.** `review_run.json` binds the rewritten review to the new run's sha256.
  `compute_fig5_numbers.py` refuses a review keyed to another run.

**What needs human re-review when the masks change.** These are the rows of `needs_review_*.csv`
plus `tables/needs_review.csv`:

1. New binary divisions that land in no reviewed window. They would change E's precision.
2. New later parentless starts. Each could be a bead or debris to exclude in A/D/F, or a real
   fragment to keep.
3. Reviewed cases whose event no longer exists, which are reported with the reason: a reviewed
   noncell now has a parent or children, a terminal track no longer ends at the reviewed frame
   (this affects the apoptosis budget), or a division is split differently.
4. Windows with more than one candidate prediction, or a prediction that claims two windows.

Divisions that move by up to one frame, or by a few µm, inside a reviewed window need **no**
re-review. The frozen windows use the figure's event rule: birth within the window, mother or
daughter within 8 µm.

## Verification

All on CPU. The results are under `verification/<arm>/` (`fig5_numbers.csv`, `inputs.json` with
the sha256 of every input read, `needs_review.csv`, `map_summary_*.json`).

| Arm | Inputs | Result |
|---|---|---|
| published | `exp/pr777_lattice` + HOCT beadfilt + `review/` + `verification/published/partial_ctc_{bfs,hoct}/` | **92/92** published numbers reproduced in figure mode and in frozen mode. Every derived table equals the v33 library output: joint_reference_windows, event matches, curated checks, review metrics (sha `6bc8b9b9…` = receipt), census, accounting, population balance, BFS/HOCT division audits, noncell exclusions, terminal outcomes. `score/g_score.py` reproduces `score.json` and `hoct_score.json` exactly. `partial_ctc_eval.py` reproduces `latest_partial_ctc/` byte-identically (37/39) and gives HOCT 24/39, both confirmed by py-ctcmetrics. `ctc_to_json.py` reproduces `hoct/conv/tracking_data.json` (`bf5766d7…`, 543 tracks) and `bead_filter.py` reproduces `beadfilt/hoct/tracking_data.json` (543 → 516), both byte-identically. |
| fig5_main/lattice_main_cpu | identical masks, main 2026-10-06, 107 of 372 track ids renumbered | `map_review.py`: 38 130 exact + 2 exact-centroid detections, 372/372 tracks exact one-to-one, 82/82 cases transferred, 0 needs review. **92/92** in figure mode (every figure validation passes on the mapped review) and in frozen mode. With the *unmapped* review, figure mode raises `Reviewed division differs from archived lineage: T104:parent29…`. That is the guard working: id-keyed review cannot be reused. |
| pubmasks_main_d41 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/BFS_repro_runs/lattice_pubmasks`: `bfs batch --stages track` on **current main d41ef7154**, full `lattice_training_cellpose.csv`, published masks, CPU (3478 s) | 372 tracks. `tracking_data.json` is **byte-identical to fig5_main** (`c0a2b125…`), and the fiducial ids are renumbered too. map_review: 372/372 exact, 82/82 cases, 0 needs review. **92/92** in figure and frozen mode. Strict CTC 37/39 (py-ctcmetrics agrees). |
| win236_resegmented | `D:\BFS_training\Lattice_AICS61_repro_cellpose`: Windows 2.36.0 **re-segmentation** of the published preprocessed images (TRT 11 engine; no bit-identical frame), then `bfs batch` track | **84/92** in frozen mode: B, C and E are exact, and A, D and F differ by two tracks. Figure mode refuses, as it should. See below. |
| fig5_from_raw_main | `D:\BFS_repro_main_20261027\republish_v5\fig5_from_raw`: `bfs batch --stages preprocess,segment,track --gpu` **from raw** on main `df2b8ce56`, 2026-11-07, both GPUs | **61/92** in frozen mode. HOCT is exact. BFS: division checks 101/106, follow-up 11/17, false-division 88/89, F1 0.971, strict CTC 35/39. A, D and F wait on 59 queued cases. Figure mode refuses, as it should. See below. |
| fig5_from_raw_v2 | `D:\BFS_repro_main_20261027\republish_v5\fig5_from_raw_v2`: the same command **from raw** on main `f0dec5b6e` + #900 + #902 (tree `cf593eaf4`), 2026-11-09, both GPUs, `selfcal_reference_tp=102`, eager bf16 denoise as published | **68/92** in frozen mode. HOCT is exact. BFS: division checks 106/106, recall 1.000, F1 0.995, follow-up 16/17; A, D and F differ by a handful of lineage events (7 later parentless starts and 12 ends without children, against 2 and 6). See below |

**win236_resegmented in detail.**

- **Mapping.** map_review auto took 33 min: 57 exact and 38 075 IoU-matched detections; 368 one-to-one tracks, 3 partial, 1 unmapped. 80 of 82 reviewed cases transferred.
- **Exact numbers.** Frozen mode reproduces 105/106, 17/17 and 88/89, F1 0.990566 and strict CTC 37/39. HOCT is unchanged.
- **Numbers that differ.** IDs are 353 (cells still 233). 14 noncells are excluded instead of 16. There are 4 later parentless starts and 8 ends without children, instead of 2 and 6.
- **Figure mode** refuses and names the unreviewed `T210:parent334` prediction.
- **`needs_review.csv` holds the 5 cases that explain the difference:**
  - T151:unlinked204 (debris) has no IoU ≥ 0.5 image.
  - The T202 bead's image (track 334) is now the mother of a new T210:parent334 division. This is the different-mother T210 difference that TRAINING_GUIDE reports.
  - The old T210:parent136 event no longer exists.
  - T227:unlinked407 is a new later start.

This is the intended behaviour for changed masks. Every verdict that still applies is used exactly, and the rest are queued for a human.

**fig5_from_raw_main in detail** (files in `verification/fig5_from_raw_main/`, scripts in its `run/`).

- **Run.** The pinned `paper_params/training/lattice_training_cellpose.csv` and `lattice_filelist_full.csv`, changed
  only as step 1 below says: the project paths, the two image folders, `cp3_python`, and the file list's folder as
  `/mnt/f/…`. `bfs batch` then added main's newer rows with their defaults. One of them is
  `seg_roi_extend_dim_edges=True` (#825), which the published masks predate. Environment `bfs2-t114` (Python
  3.13.16), denoise in `bfs2-cp3-t114`, both GPUs. The job went through a local queue (`run/gpu_queue.sh`) that
  starts a job only after both GPUs have been idle for 5 minutes.
- **Attempt 1 failed, attempt 2 resumed it.** The output drive (D:) ran out of space at 13:02, during denoise.
  67 of the 200 denoise timepoints failed, and 4 were left as truncated TIFFs. Segmentation's TensorRT build hit
  the same I/O error and fell back to PyTorch, and the batch went on to segment and track the 129 frames it had
  (rc=1). Everything written after the disk filled was moved aside to `fig5_from_raw\_attempt1_20261107_diskfull\`,
  and the 129 complete denoised frames were decoded in full and kept. `run/fig5_resume.sh` then ran the same
  command: skip-if-exists redid only the 71 missing denoise frames, and segmentation (TensorRT, engine rebuilt) and
  tracking ran over all 200. Result: rc=0, 1/1 succeeded.
- **Time.** Preprocessing took 3 h 09 min in attempt 1: three stages × 200 frames plus 133 denoised frames.
  Attempt 2 took 38 min for the 71 missing denoise frames, about 104 min for segmentation (both GPUs, ~1 min per
  frame on each) and 28 min for tracking.
- **D: space, not explained.** During attempt 2's 26 minutes of denoise, D: free space fell from 229 to 47 GB
  (`run/disk_free_d.csv`), although the whole run wrote only 17 GB of files. No visible file held the space, and it came
  back (212.7 GB free) right after the batch exited at 18:09. The denoise runner writes a 2.8 GB float32 scratch
  file per timepoint beside its output and deletes it after use, so the size fits. But the runner itself exited at
  15:55. Attempt 1 lost about 230 GB in the same unexplained way (10:09–13:06). Keep well over 200 GB free on the
  output drive.
- **Preprocessing against the published (2.34) images**, six timepoints (`stage_compare.csv`):
  - **Raw_Crop and FixedOffsetCorrected_Crop** are voxel-identical on all six.
  - **FixedOffsetCorrected_AttenuationCorrected_Crop** differs from T100 to T250 and is voxel-identical at T299. The
    difference shrinks over time: mean intensity 42.4 against 27.0 at T100 and 22.0 against 20.5 at T250; r goes
    from 0.978 to 0.999. The attenuation settings have the same values (the 2.34 rows main lacks are retired or
    renamed, e.g. `zatt_boost_only` → `zatt_boost_only_t`/`_z`), so the difference comes from code changes since
    2.34.
  - **The denoised images** differ everywhere (r 0.904–0.995), including at T299, where their input is identical.
    The likely reason is the selfcal recast: it is fixed at T100, whose input differs.
- **Tracking** (`track_summary.csv`). This run: 382 tracks, 38,186 detections, 107 divisions. The plotted PR #8
  run: 374, 38,145 and 107. v33: 372, 38,132 and 106.
- **Mapping** (`run/score.sh`, CPU, 14 min). map_review auto IoU-matched 38,025 detections and left 107 unmatched.
  Tracks: 313 one-to-one, 40 partial, 12 partial onto a shared new track, 7 unmapped. 49 reviewed cases
  transferred and 55 did not (29 events not reproduced, 14 tracks unmapped, 12 partial).
- **Frozen mode, 61/92.** Every HOCT number is equal. For BFS:
  - division checks 101/106 (v33 105, PR #8 106); follow-up 11/17 (17/17); false-division 88/89 (unchanged);
  - precision 0.990, recall 0.953, F1 0.971 (v33: 0.991 each);
  - strict CTC 35/39 and event-window 37/39 (37 and 39).

  The five confirmed divisions with no BFS call in their window are T120 (proposed by HOCT), T143, T157, T193 and
  T290. Strict CTC misses T142, T166, T199 and T289, and finds T181 and T228, which the published run missed.
- **A, D and F are not comparable yet.** They differ mostly because the review did not carry over: 4 of the 16
  noncells are excluded, and there are 23 later parentless starts and 27 ends without children (against 2 and 6).
  59 cases are queued in `needs_review.csv`: 35 parentless starts, 19 division candidates (5 in no reviewed
  window) and 5 terminal tracks. Figure mode refuses, naming 10 unreviewed division predictions.
- **BFS behaviour this run found** (not fixed here):
  - the preprocess checkpoint was written `success: true` while denoise reported `Partial: 133/200 files created`,
    so a plain rerun would have skipped the missing frames;
  - the batch segmented and tracked the partial series and reported the failure only in its final summary;
  - a TensorRT build that hits an I/O error falls back to PyTorch with a warning only.

**fig5_from_raw_v2 in detail** (files in `verification/fig5_from_raw_v2/`, scripts as run in its `run/`).

- **Run.** `run/fig5_from_raw_v2.sh`: run 1's command and CSV on main `f0dec5b6e` plus #900 (the z-attenuation
  debris clamp without the occupancy floor) and #902 (`selfcal_reference_tp`), in a detached worktree at
  `cf593eaf4`; both have since merged. Two CSV rows were set to what the published run actually executed:
  `selfcal_reference_tp=102` (its recast came from T102, the first timepoint to finish) and
  `denoise_use_tensorrt=false` (its TensorRT plan failed to load, so it ran eager bf16). The production route and
  Beaker denoise with TensorRT, which moves the recast (below). Segmentation built a fresh TensorRT FP16 engine.
  Wall time 8 h 23 min, 4.5 h of it eager denoise.
- **Preprocessing against the published images** (`stage_compare.csv`, six timepoints T100–T299). Raw_Crop,
  FixedOffsetCorrected_Crop and FixedOffsetCorrected_AttenuationCorrected_Crop are now voxel-identical on all six:
  run 1's z-attenuation difference was #764's occupancy floor. The denoised images differ by 1.5 counts on average
  (13.9% of voxels, r 0.999997).
- **Frozen mode, 68/92** (`verify_frozen.log`, `fig5_numbers.csv`). Every HOCT number is equal. BFS: division
  checks 106/106 (published 105), recall 1.000 and F1 0.995 (0.991), follow-up 16/17; 375 tracks, 38,148
  detections and 107 divisions (372, 38,132, 106); 7 later parentless starts, 12 ends without children and 355
  cumulative ids (2, 6, 351); 15 noncells excluded (16).
- **Why the denoise differs** (`determinism/report.txt`: T102 alone, each run in its own process, byte-identical
  input, run by `run/fig5_denoise_determinism.sh`). Eager bf16 with `cudnn.benchmark` on, as this run and the
  published run used, is not repeatable: two runs differ by 1.0–1.5 counts on average, GPU 0 against GPU 1 the
  same. With autotuning off, two runs are bit-identical; TensorRT reusing one plan is bit-identical; a rebuilt plan
  differs by 0.34 counts on average (max 82). The selfcal black point, a background histogram mode on T102, sits at
  a bin edge: the published run, this run and two autotuned repeats gave 0.00566, the others 0.00543
  (`determinism/selfcal_recast_*.json`), and one bin moves every voxel of the movie by 12.7 counts on average.
  TensorRT denoise gives a mode of 0.0002 and differs from eager by 26 counts on average.
- **What changes the lineage** (`segtest/report.txt`, run by `run/fig5_seg_engine_test.sh` with v2's exact segment
  stage, CSV and engine plan). On nine event frames v2's masks differ from the published merged masks
  (`testing\ruleE_bridgefix_merged`) by 0.03–0.08% of foreground voxels (0.4% at T175 and T209), every v2 object
  matched at IoU >= 0.9. The control (v2's own denoised T120, T175, T210) reproduced v2's masks voxel for voxel. The
  published denoised images segmented with v2's engine land within 0.02–0.06% of the published masks; against v2's
  masks the difference is 0.02–0.04%, and 0.4% at T175 and T209, where v2's denoise is the cause. At T209, v2's denoise merges a bead into the dividing
  nucleus (1083 -> 1088 um3, one object fewer), while the published denoise with v2's engine keeps them apart as
  published. That merge makes the bead the mother of v2's T210 division, which accounts for the fragment daughter, a
  parentless start and track 133's end. The other v2-only events (T120, T175, T289) sit on objects present
  identically in all three mask sets: the tracker turns sub-percent mask differences into different decisions at
  its gates. At T210, for example, v2 re-joins a split nucleus whose published piece measures 497 um3, above the
  439 um3 piece ceiling. Given the published masks, main's tracker reproduces the published lineage byte for byte
  (pubmasks_main_d41, main `d41ef7154`). **That no longer holds on `df2b8ce56` or `1f79d49aa`**: there the
  published masks give `e18c98ab…` and 72/92 in frozen mode ([Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)).
- **So the exact Figure 5 route is the frozen one:** the published denoised images with the archived engine give
  voxel-identical masks (regen test), and the published masks with the tracker of `d41ef7154` (and with the archived
  code) give the published lineage. A run
  from raw is approximate. With autotuned eager denoise or a rebuilt engine, expect a handful of borderline objects
  and lineage events to differ, as here: 68/92 numbers equal and division checks 106/106.
- The segmentation test ran under the WSL CUDA workaround described in the Figure 6 guide ("WSL on the analysis
  workstation"); its control shows the workaround changes nothing.

**Re-run on 2026-10-16** (CPU, `compute_fig5_numbers.py --arm published` with the inputs above, main d41ef7154
tree): 92/92 in figure and frozen mode, and `fig5_numbers.csv` is **byte-identical** to
`verification/published/fig5_numbers.csv`. The two partial-CTC inputs had existed only in a temporary session
folder; they are now archived in `verification/published/partial_ctc_bfs/` and `partial_ctc_hoct/`. All six of
their files have the sha256 that `inputs.json` records (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/inputs_json_normalised.out`).

**Re-run on 2026-10-27**, one exact command, from any directory (CPU, about 1 min):

```bash
bash <BFS checkout>/reproducibility/fig5_lattice/verification/pr8/v33_rerun.sh <new empty folder>   # [python], default ~/miniforge3/envs/bfs2/bin/python
```

It writes `<folder>/numbers/fig5_numbers.csv`, compares it with `verification/published/fig5_numbers.csv` byte for
byte, and runs `verify_numbers.py` in both modes. The result was BYTE_IDENTICAL and 92/92 twice
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-10-27.out`). The earlier record of this check gave `--out-dir <scratch>` in its
header, while its body wrote `<scratch>/numbers/` and compared `<scratch>/fig5_numbers.csv`, so it could not be
followed as written. The script replaces it.

**Re-run on 2026-11-12.** `D:\BFS_tracking_figure` had moved to the VAST archive, so the script now takes the two
runs as `BFS_RUN` and `HOCT_RUN`. With copies staged from the figures repo, the result was BYTE_IDENTICAL and 92/92
in both modes (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-11-12.out`). The staging commands are in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

**The `inputs.json` files name their inputs by placeholder.** In `verification/*/inputs.json` the paths of the
original runs began with a WSL temporary folder and a per-agent checkout. On 2026-10-27 those prefixes were replaced
by `<session scratch>` and `<BFS checkout>`, and nothing else changed (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/inputs_json_normalised.out`).
The files under `<session scratch>` no longer exist; only the published arm's six are archived (above). For the
`fig5_main`, `pubmasks_main_d41` and `win236_resegmented` arms, the partial-CTC outputs and mapped reviews they read
survive only as the sha256 recorded there.

## Runtime and resources

| Step | Wall / peak RAM / GPU | Source |
|---|---|---|
| BFS tracking, 2 passes + gates, published masks (Fig 5) | **1450 s / 22.9 GB / 5.9 GB** | `exp/combined_r6_lattice/monrun.json` (GPU 1). Its `tracking_data.json` is identical to pr777's (`e89811f9…`); pr777's own run took 3383 s on a shared GPU |
| HOCT tracking | **5374 s / 53.1 GB / 9.1 GB** device (torch allocated 0.07 GB) | `lattice_hoct/hoct/resources.json` |
| BFS preprocessing / segmentation (published run) | 151 min / about 103 min on 2 GPUs | TRAINING_GUIDE "Timing" |
| BFS tracking on CPU (main) | 4627 s, 11.8 GB (fig5_main, shared machine, not a timing) | `fig5_main/lattice_main_cpu/runtime.json` |
| Scoring (CPU) | g_score about 10 s per arm; partial_ctc_eval a few minutes per arm (62 marker frames, marker planes only); map_review exact about 3 s, auto on a re-segmented run 33 min (about 10 s/frame); compute_fig5_numbers about 1 min | measured here |

## Determinism

- **Tracking is deterministic given identical masks and settings.**
  - pr777 (96dde40f8, GPU) and combined_r6 produced the same `tracking_data.json` byte for byte.
  - fig5_main (main, CPU) produced the same detections, tracks and divisions with 107 ids renumbered.
  - The training CSV run through the `bfs batch` request builder on the published masks (main,
    2026-10-08) gave a JSON byte-identical to fig5_main (TRAINING_GUIDE).
  - Renumbering is why the review must be mapped, never reused by id.
- **Masks are not bitwise across TensorRT engines or platforms.**
  - The Windows 2.36.0 re-segmentation from the published preprocessed images matched 38 907/38 908
    objects at IoU > 0.5. 364/372 tracks had identical detections.
  - A fresh run from raw also re-runs preprocessing and denoise, and is not expected to be bitwise:
    eager bf16 denoise with `cudnn.benchmark` on differs between processes, and its selfcal black point can flip a
    histogram bin ("fig5_from_raw_v2 in detail"). Autotuning off, or one reused TensorRT plan, repeats bit for bit
    on the same GPU model.
  - The same TensorRT segmentation plan reproduces its masks voxel for voxel (regen test; the fig5_from_raw_v2
    control). A rebuilt plan does not.
  - Use `map_review.py --mode auto` and re-review its queue.
- **The scores are deterministic functions of their inputs.** `inputs.json` records the sha256 of
  everything read.

## Gaps

- **What the positive reference covers.** It is BFS-prediction-selected plus HOCT-only confirmed
  proposals, so a division missed by both trackers is invisible. The scores are division-event
  metrics on a curated development set, not whole-movie TRA/DET or held-out accuracy.
- **Frozen windows for a new run.** A new run's prediction can fall in a window it was not
  reviewed for. Frozen mode credits it by the event rule, and this rule assumes the
  window is the event.
- **Apoptosis.** `truth/apoptosis_events.csv` fixes A(t_f) = 2 at T176/T179. A re-segmented run
  in which those cells end elsewhere is flagged, but the budget is not changed.
- **HOCT on new masks.** It has not been run here (no GPU use allowed). Its review transfer by
  overlap is implemented but has not been exercised on a real HOCT re-run.
- **Panel C historical CTC on a new run.** `partial_ctc_eval.py` needs the new run's
  `*_tracked.tif`. The 39-event GT markers were placed from historical runs' centroids and
  checked against the published masks only.
- **The full `build_partial_gt.py --from-annotations` path** (about 1 h, F: read) was not re-run here.
  The default path, which rebuilds the GT from the frozen `events.json`, was verified two ways:
  - the label table is identical and frames 000–011 are voxel-identical;
  - re-scoring pr777 against the rebuilt 200-frame GT gives byte-identical `marker_overlaps.csv`
    (37/39).
