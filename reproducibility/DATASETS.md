# Datasets behind the paper's display items

For the raw sources, use [`public_data_manifest.csv`](public_data_manifest.csv), the authoritative list (one row per
object with its public URL, size and S3 version; [README](public_data_manifest_README.md)), and
[`raw_data_manifest.csv`](raw_data_manifest.csv), which says how each display item uses them
([QUICKSTART.md](QUICKSTART.md#the-raw-files)). This page lists the processed data, runs and records.

## Where the data are now: the VAST archive

The copy this page planned has been made. Every folder the display items read that is not a public download is
on VAST, under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`), in one
folder per figure group ([QUICKSTART.md](QUICKSTART.md#the-vast-archive), [README](README.md#data-the-vast-archive)).
The archive's own index is the place to look a file up:

| File under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/00_index/` | What it gives |
|---|---|
| `path_map.tsv` | one row per archived file: its archive path, the workstation path it was copied from, its size, the figures that read it and its category |
| `SHA256SUMS` | the sha256 of every archived file; `sha256sum -c 00_index/SHA256SUMS` from `BFS_paper_2026` checks the copy |
| `external_sources.tsv` | the raw files that were not copied, because FMS (S3) or `\\allen` keeps them, with their URLs |
| `left_out_datasets.tsv` | every `datasets.csv` row that was not copied, with the reason (superseded runs, test runs, public CTC data, old installs, TensorRT plans of superseded runs) |
| `not_copied.tsv` | public downloads left out (CTC data, Cellpose models) |
| `datasets.csv` | the table below, as it stood when the archive was built |

The archive was built from this table on 2026-11-08 to 11-10. On 2026-11-16 a second pass copied the 21 items the
figures still read from workstation-only folders that the first pass had not covered: the S7 run of record
(`D:\BFS_s7_main_20261111`), the 2026-11-11 reruns on main (`D:\BFS_repro_main_20261111`), the October S10
benchmark (`F:\BFS2_perf_benchmark_20261022`), the Figure 1 source files (`F:\Tom20_str`,
`F:\bfs_3.14t_ProcessingTest` and others), the Figure 6 v23 arms and build, the graphical abstract's four renders,
the HOCT environment and the earlier Figure 7 feature tables. Every copied file was read back by sha256. Their rows
are appended to `00_index/path_map.tsv` and `00_index/SHA256SUMS`. A recorded workstation path is resolved to its
archive path with `python3 -I reproducibility/common/repro_settings.py vast '<path>'`.

The records this folder's checks wrote (the drive listings in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/filelists/`,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/coverage.md` and the recorded `*.out` files) are on VAST too, at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/`.

**The second pass in `datasets.csv`.** On 2026-11-16, 14 rows were added to [`datasets.csv`](datasets.csv) by hand,
with ids that begin `vast2_`: one per copied folder or file that had no row (the S7 run of record, the 2026-11-11
reruns `fig5`, `s7` and `s1`/`s10`/`s10c`, the October S10 benchmark, the abstract's renders, the Figure 6 v23 and
v22 arms and builds, the v23 PDF, the S1 workstation checks, the two post-step folders and `hoct_env.tar`), and
`vast2_reproduction_guide_records_pr841` for the records moved out of this folder. Their `size_bytes` and
`file_count` are the copy's, not a drive walk (for the partial copies, only the files not already on VAST by
sha256), their `status` is `archived on VAST 2026-11-16 (sha256-verified)`, and their `notes` give the VAST path.
Six existing rows whose folders were partly copied (`proj_tom20`, `F_bfs314t_processing_test`,
`proj_caax_high_training`, `proj_h2b_low`, `proj_lattice_20260626`, `D_classifier_annotations_8816`) gained a
dated sentence in `notes` naming what went where. Both are in
[`datasets_verification/datasets_spec.py`](datasets_verification/datasets_spec.py) since 2026-11-17: the 14 rows as
`kind="vast"` rows (their size, count, status and paths are stated there, from the copy), the six sentences as
`dated_notes`. The same pass brought four cells of the table up to the spec, which had changed after the table was
built (the `notes` of `fig6_goldmask_fix8` and `fig6_gold_v6_divisions`, the `copy_reason` of
`fig6_regen_hoct_ft_dn` and `fig6_regen_hoct_ft_raw`), and gave `E_bfs_projects_3500008816` its blank `wsl_path` in
the spec. The spec now builds the committed table byte for byte; the proof takes the measured cells (sizes, counts,
link counts, hashes and statuses of the drive walks) from the table itself, because the drives have changed since
they were walked:

```bash
cd reproducibility/datasets_verification
python3 build_datasets.py --replay ../datasets.csv --out /tmp/datasets_replay.csv && cmp ../datasets.csv /tmp/datasets_replay.csv
```

(206 rows since the third pass below, sha256 `b54d487ea08e38bfb19897ae586e6c1ee4f235898f971b69eb7579e6896d271c`, identical on
2026-11-17; 203 rows, `ce0f602a…`, before it.)
[`raw_data_manifest.csv`](raw_data_manifest.csv) names the VAST copy first in `other_location` in the seven rows
whose local copy is on VAST (TRIC for S7, TRIF for S8, the lattice preprocessed stack for S9 and S14, and the Liberali
OME-Zarr for Figure 6, S10 C and Table S4).

**The third pass (2026-11-17).** A third pass completed the folders that the guide's routes and stagers still read
only in part, and copied the training data of the paper's models. That is 29,321 files (130.25 GB), each read back
by sha256 twice, once through the mount and once unbuffered from the share, and appended to `00_index` (186,935
files). In [`datasets.csv`](datasets.csv), 22 rows gained a dated 2026-11-17 sentence in `notes` naming what went
where, and three rows were added with ids that begin `vast3_`: `train_v5`, `no_batch_norm_trainingset`, and the Figure 6
`v9` build, which the 2026-11-16 pass had copied in part without a row. These are `DATED_NOTES_3` and the `vast3`
rows in the spec. Completed folders:
- the Figure 6 arms `fig6_ft_dn` and `fig6_ft_raw`, now equal to the workstation folders;
- `window_headless`, `hoct_ft_{dn,raw}`, `v9`, `main_trt11` and `lattice_pubmasks`;
- the F2-L `Raw_Crop`;
- the 2.37.2 rerun masks in its record folder;
- the Figure 4 audit, the S3/S5 debris folders, `irradiance`, `ctc_review_v2_2026-09-29`, `final_pass.log`;
- the August S10 benchmark `F:\BFS2_perf_benchmark_20260826`;
- the CAAX parameter snapshot.

Symbolic links were not copied: the 201 in `lattice_pubmasks` and the 1,200 in each HOCT arm's `stage/`, which the
Figure 6 scripts rebuild.

### Training data of the models (2026-11-17)

| Model (display items) | Training data on VAST | What is there | Left out, or not recorded |
|---|---|---|---|
| `H2B_3D_compare_{cpsam,cpsam_v2,cpdino,cpdino-vitb}` (Figs 2–4, Tables S1–S2) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/model_training_data/H2B_3D_compare/Project_3.13_single tp_25%_488_40.6%_640/Training/` | The 25 label masks `BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train/*_cp_masks.tif` (3500008161 S0–S24); the 200-epoch run's `_full/` (`training_set.csv`: 23 training scenes, S4 and S13 held out, 6,573 objects; 400 train and 8,356 test derived slices) and its sweep results and loss curves | The 25 training images are under `…/inputs/Project_3.13_single tp_25%_488_40.6%_640/Training/`. How the masks were made is not recorded, and the 200-epoch run has no `training_command.txt` |
| `CAAX_cell_3D_compare_{cpsam,cpsam_v2,cpdino,cpdino-vitb}` (Figs 3–4, S4) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/model_training_data/CAAX_cell_3D_compare/CAAX_FineTuning/` | The 25 cell labels `segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/S*/*_C0_T0001_cp_masks.tif`; each run's `training_command.txt`, `training_set.csv`, `eval_metrics.csv` and loss curves (19 files) | The derived 2-D slices (train 4,000 and test 5,814 files per run, 61 GB for the three runs; the three `training_set.csv` are byte-identical) can be re-derived from the archived volumes and labels. The labels are outputs of `cpsam_20250930_083829`, which has no training record |
| `liberali_cpsam_v5_epoch_0070` (Fig 6, S11) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/model_training_data/liberali_cpsam_v5/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/train_v5` | The whole folder: 18 hand-corrected whole frames with their masks and `manifest.csv` (T100 held out); 37 files | nothing |
| `Nikon_40x_WI_l1grad_boundary`, `mc_c50` and the label-free recipe sweep (S1) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/model_training_data/Nikon_40x_WI_l1grad_boundary/no_batch_norm_trainingset` | 5,257 of 7,338 files (81.76 GB): every run's recipe, `run.sh`, `training_set.csv` split, report and evaluation; the configs, file lists, logs, QC, annotations, features and the phase classifier; the gold masks; the training targets (C0, C1) and inputs (Raw_Crop C3); the other preprocessing stages; the final checkpoint of every run | 2,081 files (503.5 GB), each listed with its reason in `no_batch_norm_trainingset_NOT_COPIED.tsv` beside the folder: predictions, snapshot checkpoints and the per-run caches `bfs train_labelfree` recomputes. Paths inside the recipes still name `/mnt/f/no_batch_norm_trainingset`. The cell runs' 3500008161 scenes are the CAAX rows' |
| `random_forest_classifier_20260814_084058` (Fig 1C) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations/` | `mitotic_annotations_20260814_083239.{csv,json}` (1,409 objects, 18 scenes 284–301 of plate 3500008816; already on VAST) and, since 2026-11-17, its contact-sheet review folder `contact_sheets/mitotic_annotations_20260814_083239/` (39 files) | The feature table the classifier was fitted on was not traced. The public manifest's row `annot_8816_mitotic_20260814_083239` still says "not located" |
| `cpsam_20250926_160202`, `cpsam_20250930_083829`, `anm_v2`, `acm_v3`, `Nikon_40x_WI_cytodl_v2_beta` | none | Weights only. Full filename listings of `D:`, `F:` and `C:\dev` (2026-11-17) found weight files and no training record for any of them | everything |

## The copy manifest (`datasets.csv`, 2026-10-27)

[`datasets.csv`](datasets.csv) lists every folder and file that the figures, tables and their reproduction
guides depended on, with its size, its hash or file list, the record that names it, and whether it had to be
copied to VAST. It had 189 rows when it was built, 203 after the 2026-11-16 second pass and 206 after the 2026-11-17 third pass. How each value was obtained is in
[`datasets_verification/EVIDENCE.md`](datasets_verification/EVIDENCE.md), and the check that every path in every
record and guide maps to a row is
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/coverage.md`.
Its `windows_path` and `wsl_path` columns name the workstation folders; `00_index/path_map.tsv` maps them to the
archive.

**Figure 7's six rows were added on 2026-11-07**, after `coverage.md` was generated, so it does not count them.
Four were added with `refresh_rows.py`. `E_bfs_projects_3500008816` was sized from a Windows Python walk
([`fig7_mitotic/verification/walk_fig7_roots.py`](fig7_mitotic/verification/walk_fig7_roots.py)), because WSL does
not mount E: here, so it has no inode listing. `raw_nd2_plate_3500008816_20260624` covers 379 network files, and
its size is the sum from
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/nd2_stat.out`.

Sizes were taken on 2026-10-27. Rows whose `status` begins "in progress" were still being written by other
workflows then (the Figure 6 regenerated runs and `D:\BFS_repro_main_20261027`).

## Moved since the table was built (2026-11-12)

The table was not rebuilt for these changes; the archive's index covers them.

1. **`D:\BFS_tracking_figure` moved to VAST on 2026-11-09.** The whole tree is now
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`, and `/mnt/d/BFS_tracking_figure` no
   longer exists. On 2026-11-12 a Windows `Test-Path` found its `paper_params\`, `regen_test\`, `exp\`, `CTC\`,
   `scaling2`, `segscale`, `segooc`, `fresh_2026-10-22` and `lattice_hoct` there. The guides re-hashed only
   selected files at the new location, and each status section says which. 28 rows still give the D: path with
   `status = present`:

   `D_tracking_figure`, `D_paper_params`, `D_regen_test`, `D_regen_test_engines`, `D_ctc_data`,
   `D_exp_combined_r6`, `D_exp_combined_r6_logs`, `D_exp_r5_model`, `D_exp_r5_base`, `D_exp_labelfix_final`,
   `D_exp_combined_r6_lattice`, `D_exp_pr777_lattice`, `D_exp_rerun_2372_dualgpu`, `D_exp_rejoin_fix_v2`,
   `D_exp_rejoin_fix_v1`, `D_exp_terminal_merge_fix`, `D_lattice_hoct`, `D_trif_compact`, `D_final_trif`,
   `D_final_trif_merged`, `D_supp7_validation`, `D_repro_main_d41`, `D_scaling2`, `D_fresh_2026_10_22`,
   `D_segscale`, `D_segooc`, `D_work`, `D_fig5_main_lattice_main_cpu`.

   Their sizes and file lists were taken on D: and were not re-checked at the new location.
2. **The E: drive failed in November 2026.** Row `E_bfs_projects_3500008816` (Figure 7) is no longer readable there.
   The 526 masks Figure 7 needs are on VAST at
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/bfs_projects`, copied from the backup on
   `\\allen\aics\lumenoid\bfs_workflow_outputs\3500008816_nikon_mitotic_classifier`, each checked against
   `fig7_mitotic` `mask_manifest.tsv` ([Figure 7 status](fig7_mitotic/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)).
3. **Figure 6 v23 (published 2026-11-12) has no rows.** Its inputs are on VAST since 2026-11-16: the arms
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen_main_lag1`,
   the build `…/scripts_and_settings/BFS2_Projects/Project_Liberali_Organoid/figure_preprocessing_ablation/v9_main_lag1`,
   the previous version's `regen_lag1` and `v9_lag1` (under `…/regen_run_outputs/`), the v5 model
   `…/models/BFS_repro_main_20261027/republish_v5/s11/models/liberali_cpsam_v5_epoch_0070` (`776da4af…`), its v5 TensorRT plan
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/BFS_repro_main_20261027/republish_v5/engines/liberali_cpsam_v5_epoch_0070/`
   (`2a1535d2…`) and the published PDF
   `…/scripts_and_settings/fig6/figure_6_11_11_final_v23.pdf`. The three project scripts the figure pipeline calls
   (`analysis/verify_override_run.py`, `sweeps/divfix/score_div.py`, `sweeps/ablation/ctc_to_json.py`) are under
   `…/scripts_and_settings/BFS2_Projects/Project_Liberali_Organoid/` and in the figures repository's
   `scripts/fig6_reference/` ([Figure 6 status](fig6_liberali/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)).
4. **Run folders made after 2026-10-27 have no rows.** Where each is now:
   - `D:\BFS_repro_main_20261111`, the reruns on main `1f79d49aa`:
     `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/{fig5,s7}`
     and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/{s1,s10,s10c}`
     (files byte-identical to another archived copy were not repeated);
   - `D:\BFS_regen_beaker_20261108`, the regen queue's state and staging: not archived; its deliveries and its
     status page are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs`;
   - `D:\BFS_regen_inputs_20261108` and `D:\BFS_regen_inputs_20261111`, the queue's input copies: not archived (each
     is a copy of archived inputs); the HOCT environment `hoct_env.tar` from the first is in
     `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/hoct_env`;
   - `D:\BFS_regen_checks_20261108`, which held the S1 Beaker comparison whose first copy failed with robocopy exit
     16: since 2026-11-16 in
     `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_s1_megaseg_v2.40.0/workstation_checks/`.

## How the copy was driven (record)

These were the rules for the copy; the archive followed them, in its per-figure-group layout rather than a
mirror of each drive.

1. **Copy every row with `copy_root = yes`, as one unit, to the same relative place on VAST.** Mirror the
   source layout (for example `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` to `<vast>\F\CAAX_FineTuning`). Rows nest: a row whose
   `parent_dataset_id` is a copied row is already inside that copy, and `copy_root = no` says so. Keeping the
   layout matters because receipts, parameter CSVs and symlinks inside the data name absolute `F:\`/`D:\`
   paths.
2. **Keep hard links**, or check the space first. 13 copy roots on D: and F: hold hard-linked files
   (`hardlinked_files`). A copy that does not keep hard links (robocopy, Explorer, plain `cp -r`) writes
   `size_bytes`; `rsync -aH` writes about `unique_bytes`. Several roots share inodes with each other, so run
   one `rsync -aH` per drive over all of its roots. On D: the difference is 9.12 TB against
   2.60 TB.
3. **Symlinks are WSL symlinks with absolute `/mnt/d/...` targets** (count in `symlinks`). The Figure 6 run
   folders reach five other folders only through them; those folders are rows of their own and are copied too
   (coverage.md, "Symlink targets" (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/coverage.md`)). On VAST the links
   will not resolve unless the same mount layout is recreated, so either keep them and recreate the layout,
   or copy with `rsync -aL` (dereference), which turns each link into a full copy of its target.
4. **Rows with `copy_needed = no`** are already safe: on `\\allen` or in Allen FMS S3, already on VAST
   (`\\allen\aics\lumenoid\bfs_models`), or in a git repository on GitHub. `copy_reason` says which.
5. **Rows with `copy_needed = decide` need an author decision** (below). Nothing in them is copied by step 1
   except their sub-rows that are copy roots.
6. **Verify each copy** against its file list: `sha256_or_manifest` names a sha256, an existing hash manifest,
   or `datasets_verification/filelists/<dataset_id>.tsv.gz` (relative path, type, size, mtime, link target of
   every entry). A child row points into its ancestor's list.

## Bytes to copy (rows with `copy_root = yes`)

| Host | Copy roots | Plain copy (TB) | Hard links once (TB) |
|---|---:|---:|---:|
| C: (local drive) | 10 | 0.005 | 0.005 |
| D: (local drive) | 62 | 9.16 | 2.63 |
| E: (local drive) | 1 | 0.13 | 0.13 |
| F: (local drive) | 24 | 4.24 | 3.92 |
| WSL /home (Ubuntu ext4 virtual disk) | 1 | 0.010 | 0.010 |
| **all** | 98 | 13.54 | 6.70 |

Network and cloud rows (`copy_needed = no`) are not in these totals. TB = 10^12 bytes; exact bytes are in
[`totals.tsv`](datasets_verification/totals.tsv) (coverage.md (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/coverage.md`)
has the totals from before the Figure 7 rows).

"Hard links once" counts each hard-linked inode once across all copy roots of a drive, using the inode
listings (`datasets_verification/totals.tsv`). Roots that were not listed with inodes are counted at
`size_bytes`; sampling their 300 largest files found no hard link (EVIDENCE.md, check 3).

The largest copy roots:

| dataset_id | Plain (TB) | Hard links once (TB) | Figures |
|---|---:|---:|---|
| `D_scaling2` | 6.05 | 1.38 | S8 (A-I); Table S4 |
| `proj_lattice_20260626` | 1.46 | (no inode listing) | Fig 5; Fig 1 (C, tracking crops); S9 (s1 source); Table S3 |
| `F_labelfree_8816_3d_boundingbox` | 1.20 | 1.20 | Fig 7 |
| `D_final_trif_merged` | 0.74 | 0.37 | S7 (TRIF BFS run, BFS dd9e9218) |
| `D_final_trif` | 0.70 | 0.38 | S7 (TRIF HOCT run) |
| `D_ctc_data` | 0.44 | 0.44 | S7 (TRIC held-out, TRIF); S8 (TRIF ladder source) |
| `proj_h2b_high` | 0.44 | (no inode listing) | Fig 2; S2; S3; Fig 4; Fig 4G/H companion; S6 (F2-H stages); checkpoints also used by Fig 1, Fig 3; Fig 3E/F companion; S4, S9, S10 |
| `F_tracking_figure` | 0.40 | 0.14 | S7; S8 (CE source); Table S4 |
| `D_repro_main_20261027` | 0.28 | 0.28 | Fig 2; Fig 3; Fig 4 (masks regenerated on main `defadd9e6`) |
| `proj_h2b_low` | 0.24 | 0.19 | Fig 1 (B); Fig 2; S2; S3; Fig 4; Fig 4G/H companion; S6 (F2-L stages) |

## Decisions for the authors (`copy_needed = decide`)

| dataset_id | Size | Why it is left to you |
|---|---:|---|
| `br_nikon0_20260622_opticalcontrol` | n/a | Not found at the recorded path on 2026-10-27; an FMS file of the same name exists (br_nikon0_20260622_fms) |
| `proj_h2b_high_origin` | 237.7 GB | Duplicate: its preprocessed images were copied byte for byte into proj_h2b_high (checked for S24 only); the records the guides cite are its configs/, paths_csv/ and performance_reports/ (rows below) |
| `F_membrane_boundary_review` | 0.3 GB | Superseded: only an older S5 provenance version cites it; the current S5 does not read it |
| `F_lattice_20260220` | 3,432.0 GB | Superseded: only older provenance versions cite it; no current figure or guide reads it |
| `F_bfs_figure3_cnr` | 0.5 GB | Superseded: no current figure reads it |
| `F_irradiance` | 0.3 GB | Cited only through a superseded manifest; no guide names it. Whether the current legends' mW/cm2 values come from it was not traced |
| `D_tracking_figure` | 20,890.0 GB | Development workspace; the subfolders the figures read are listed as their own rows (copy_root=yes). The rest is development work no record cites |
| `D_reproducibility_bundle` | 0.6 GB | Uncited |
| `D_liberali_project` | 323.0 GB | Development project; the folders Fig 6 and S10 C read are listed as their own rows (copy_root=yes). The rest is exploratory sweeps |
| `cellpose_model_cache` | 6.6 GB | Only two files in it are cited (rows model_cellpose_cpdino, model_cellpose_denoise_cyto3); the rest are other built-in models and TensorRT caches |
| `install_bfs2_2301` | 34.0 GB | Installer environment (BFS 2.30.1, git_commit not recorded); kept only as a record of what ran |
| `install_bfs2_2312` | 36.8 GB | Installer environment; its patched bfs2 package is copied separately (install_bfs2_2312_bfs2_pkg) |
| `install_bfs2_2340` | 39.2 GB | Installer environment (the code that ran Fig 2-4 came from the ef0a2c2 checkout); its patched bfs2 package is copied separately |
| `install_bfs2_280` | 14.9 GB | Installer environment (BFS 2.8.0, git commit not recorded); kept only as a record of what ran |
| `code_bfs_s7_175cfb187_dd9e9218` | n/a | Not on GitHub (gh api: HTTP 422 for both on 2026-10-27); only in this local clone. Push archive branches (or a git bundle) rather than copying the clone |
| `code_figures_4011961` | n/a | Not on GitHub (gh api: HTTP 422 on 2026-10-27); the only branch holding it is a local backup branch. Push it (or a bundle) to keep it |

`D_tracking_figure`'s size counts every hard link in full; it is larger than the whole D: drive's used space.

## Problems found while building the table

These need action before or during the move. They are reported here, not fixed in any guide or in the
figures repository.

1. **Raw data that is not where the records say.**
   - The two Nikon1 2025-11-18 ND2s (`…_25.23_40.6.nd2`, Figures 2, 3, 4, S2–S5; `…_3.15_40.6.nd2`, Figures 3,
     4, S4, S5, graphical abstract) are gone from their `\\allen\programs\allencell\data\proj0\…` paths. The
     Allen FMS S3 objects for the same keys exist (255,885,279,232 B each, replication `COMPLETED`), so they
     are safe in FMS, but every guide and receipt names the `\\allen` path.
   - **All four black references were not found**: `br_20251118_Nikon1.nd2` (F2-H, F3-H), `br_20251119_Nikon1.nd2`
     (F3-L), `br_20260428.nd2` (F2-L) and `Nikon0\br_20260622.nd2` (S1). Their `OpticalControl\BlackReference\Nikon1`
     and `Nikon0` folders list no entries from this workstation, and no `.nd2` file is in any walked folder.
     An FMS file with the S1 name (`proj0\28e\…\br_20260622.nd2`) exists; that it is the same file is
     assumed from the name only. **Resolved 2026-11-01 for the other three:** an FMS File Name search found each
     of them, with a public S3 copy (HEAD 200, replication `COMPLETED`; URLs in their rows' `notes`). Their rows
     are now `copy_needed = no`. The F2-L and F3-L preprocessing reruns of 2026-11-01 read the F2-L and F3-L
     copies and reproduced the published black-reference images byte for byte, so those two are the files the
     published runs used. `br_20251118_Nikon1.nd2` was not run.
2. **Code that is only on this workstation.**
   - BFS `175cfb187` (S7's published 38-sequence column, branch `exp/combined-r6`) and `dd9e9218` (S7's TRIF
     column, `exp/fixes-on-780`) are **not on GitHub** (HTTP 422). The CTC guide names them, and since 2026-10-27
     the index's commit table lists them as local only.
   - bfs-paper-figures `4011961`, which the Fig 2 guide calls the source of record of the S3/S5 reduction, is
     not on GitHub either; only the local branch `backup/boundary-alignment-v2-prerebase` of
     `C:\dev\bfs-paper-figures` holds it. The F: checkout the guide named "at 4011961"
     (`F:\seg_boundary_alignment_score\bfs-paper-figures-boundary-alignment`) is now at `e55b851`
     (`feat/boundary-alignment-v2`), of which `4011961` is not an ancestor. The guide says so since 2026-10-27.
   - Pushing archive branches (as was done for `ef0a2c2b` and the S9 and Figure 5 commits) keeps these; copying
     the clones does not make them public.
3. **Stale statements in the guides.** Both were corrected on 2026-10-27:
   - The index's commit table and the performance guide said `fb976f7e7`, `7285986cf` and `e29bda9bc` were not on
     GitHub. They are, as `archive/s9-ooc-*`; `8ec5ffe75` and `14a93ff8b` are `archive/fig5-tableS3-*`.
   - The Fig 2 guide called the F: checkout "the clean checkout at 4011961" (item 2).
4. **Git worktrees inside data folders.** The six `bfs-paper-figures-*` folders in
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/seg_boundary_alignment_score` (about 15 GB) are worktrees of `C:\dev\bfs-paper-figures`: their `.git`
   file points at that clone, so on VAST they are plain folders, not checkouts.
5. **Data that no longer exists.** `/home/derekt/bfs_local/lattice_aics61_full`, the input of Figure 5 step 2
   (the 2.37.2 re-segmentation), is gone (row `lattice_aics61_full_local`), as the Fig 5 guide says.
6. **Originals that are in no repository.** The reviewer's lattice sheets
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/annotations/Users/derekt/Documents/GitHub/bfs-paper-figures/reviews/lattice-annotations-2026-10-06/user_annotations`)
   are git-ignored by the figures repo, and the blank Figure 2/3 review packages
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS/review`) are git-ignored in that checkout. Both are copy roots.
7. **WSL home data.** `/home/derekt/ooctrack_dev` (S8 J–L) lives inside the WSL virtual disk, not on a
   Windows drive; copy it from WSL.
8. **Links that will dangle anyway.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/fresh_2026-10-22/job2` (cited by no guide) links
   into `/home/derekt/million_dev` (37 GB in WSL home, not listed); `job4/tvox/big` and three
   `ooctrack_dev/ladder/z*/big` targets were deleted after their runs, as the performance guide says; and
   `D_work` and `F_seg_boundary_alignment` hold virtual-environment links into `/home/derekt/miniforge3` and
   the uv Python install (coverage.md, "Symlink targets" (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/coverage.md`)).

## Columns

| Column | Meaning |
|---|---|
| `dataset_id` | Stable id; the file list is `datasets_verification/filelists/<dataset_id>.tsv.gz`. |
| `figures` | Figures, panels and tables that read it ("superseded" = only older provenance versions). |
| `role` | `raw_acquisition`, `black_reference`, `preprocessed`, `bfs_run_output`, `frozen_figure_input`, `model_weights`, `trt_engine`, `human_annotation`, `benchmark_output` or `code_archive`. |
| `windows_path`, `wsl_path` | The path in both forms. A `*` pattern means only the matching files directly in that folder. |
| `host` | Local drive letter, WSL `/home`, `\\allen`, Allen FMS S3, VAST, or a git repository. |
| `size_bytes`, `file_count` | Regular files only, hard links counted in full (what a plain copy writes). |
| `sha256_or_manifest` | sha256 of a single file; otherwise an existing hash manifest or the file list written here. |
| `source_of_record` | The guide section, provenance record, manifest or receipt that names it. |
| `copy_needed` | `yes`, `no` or `decide`; the reason is in `copy_reason`. |
| `notes` | What a person copying it must know. |
| `parent_dataset_id` | The nearest row whose folder contains this one. |
| `copy_root` | `yes` for a `copy_needed = yes` row that no other copied row contains: the list to copy. |
| `copy_reason` | Why `copy_needed` has its value. |
| `status` | `present`, `missing`, `not found` (network), `in progress`, or the network/S3 state. |
| `symlinks` | Symlinks inside the row (not followed). |
| `unique_bytes`, `hardlinked_files` | With an inode listing: bytes with each hard-linked inode counted once, and the number of files with more than one link. Empty without one. |

## Rebuilding the table

From `datasets_verification/`, read-only on every drive:

```bash
bash walk_all.sh <new listing folder>                      # hours on D:; writes <folder>/index.tsv
python3 sample_links.py <new listing folder>/index.tsv > sample_links.out
bash network_check.sh <new folder>                         # \\allen via PowerShell, S3 via curl -I; diffs the record
python3 build_datasets.py --walks <new listing folder>/index.tsv --hashes sha256/single_files.sha256 \
    --network <new folder>/network_stat.tsv --out ../datasets.csv --filelists filelists
python3 extract_paths.py .. <bfs-paper-figures checkout> path_occurrences.tsv
python3 coverage.py --csv ../datasets.csv --occurrences path_occurrences.tsv --symlinks symlinks.tsv \
    --figrepo <bfs-paper-figures checkout> --out coverage.md
```

Rows are defined in `datasets_verification/datasets_spec.py`; add a dataset there, not in the CSV.

To re-size only rows whose folders were written after the table was built, without new drive listings, run
`python3 refresh_rows.py <dataset_id> …` from `datasets_verification/`. It walks those folders, rewrites their file
lists and rows, and adjusts `totals.tsv` by each copy root's size change. A plain local folder added to the spec
since the table was built gets a new row, with the same parent and copy-root rules as `build_datasets.py`.
