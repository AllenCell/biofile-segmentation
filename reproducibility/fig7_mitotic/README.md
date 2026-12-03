# Figure 7: per-stage mitotic-phase classifiers on plate 3500008816

Figure 7 trains one random forest per cumulative preprocessing stage (raw, + black reference, + z attenuation,
+ denoising) on the same annotated nuclei. It then compares how reliably each stage detects mitosis, pooled and by
depth. This guide takes it from the plate's ND2 files to the figure PDF.

| File | What it is | sha256 at `FIGREPO_COMMIT` | Build command |
|---|---|---|---|
| `figures/figure_7.pdf` | Main Figure 7, panels A–H (full width × 258 mm), headline data version `leaf3_sisters_reviewed` | `c21613f13c841375e531ecb4906e6c24ffc6f5cc3e5f108a08fa99d56d12c3ce` | `uv run --frozen bfs-figures figure-7`, then `bfs-figures publish-figures figure-7` |
| `results/<date>/figure_7/<version>/figure_7.pdf` | The same figure for each of the 18 data versions, the headline's included | in [`verification/tier1/expected.sha256`](verification/tier1/expected.sha256) | `uv run --frozen bfs-figures figure-7` |

The headline's bytes did not change in the move to AllenCell/bfs2-paper-figures: all 19 lines of
`expected.sha256` were rebuilt three times from `FIGREPO_COMMIT` on 2026-11-16 with the same result.

Each `.ai` file is a byte copy of its `.pdf`.

**Figure 7 is on the figures repo's main (since 2026-11-11).** bfs-paper-figures **PR #13** (branch
`feat/figure7-denoising-classifier`) was checked at head **`338bd72`**, which publishes the headline as
`figures/figure_7.pdf` with its legend in `figures/LEGENDS.md` and its record in `figures/provenance/figure_7.json`
(BFS `978553873`, v2.39.0, and the six tables it read). The other versions are not published; their reference is
the set of hashes recorded here, and a build from a fresh clone reproduces all of them ([step 6](#6-figure-tier-1)).
- **Until 2026-11-11** this paragraph read "published on the PR #13 branch, not yet on main".
- **PR #13 was merged on 2026-11-11 as `29ccf43`**, a merge commit, so `338bd72`, `944577e` and `ab80d2a`, the
  commits this guide checks out, stay reachable from main.
- **PR #26 (`0287ef5`, the same day) republished it.** It corrected the legend's wording, added the data manifest
  `mitotic_phase_ablation` and a scene-level bootstrap (`scripts/scene_bootstrap_mitotic.py`). `figure_7.pdf`
  and `.ai` stayed byte-identical (`c21613f1…`); provenance version 2 records the manifest.
- **PR #29 (`3cc50a8`, 2026-11-12) adds a route from a plain BFS run folder**
  ([step 6](#from-a-bfs-run-folder-figures-29)).
- Where this version stands on BFS main `1f79d49aa`:
  [Status on BFS main](#status-on-bfs-main-1f79d49aa-2026-11-12).

**What changed on 2026-11-10: the sister review.** The 67 sister candidates and their 67 annotated sisters were
reviewed by eye, on sheets showing each pair's nucleus and cell outlines in three projections. Of the 134 rows, 123
were called. `merge_sister_review.py` applies the calls to a new export ([step 5](#5-classifiers-and-statistics)):
- **What the calls did.**
  - 19 objects with bad masks were removed (11 candidates, 8 sisters).
  - 5 candidates left uncalled were removed, so no propagated label survives.
  - 22 labels changed. Candidates: anaphase → telophase 4, anaphase → apoptotic 2, telophase → interphase 4,
    telophase → apoptotic 3, telophase → metaphase 1. Sisters: anaphase → telophase 4, telophase → interphase 2,
    telophase → apoptotic 2.
  - 37 candidates were confirmed.
- **Data versions.** The headline is now `leaf3_sisters_reviewed`, which scores 1,890 nuclei: 1,335 annotated by
  hand, 504 proposed and reviewed, and 51 sisters. `leaf3_sisters` (the 67, unreviewed) and every earlier version
  are kept, unchanged.
- **The effect.** Compared with `leaf3_sisters`, with intensity and texture features:
  - 502 mitotic nuclei instead of 539;
  - pooled misses at 2% false positives: raw 20.9% (was 26.2%), + black reference 20.9% (26.4%), + z attenuation
    21.3% (20.4%), + denoising 8.0% (10.2%). + z attenuation no longer misses fewer than raw; without the sisters
    it did (16.1% against 20.8%);
  - + denoising AUROC 0.988 (was 0.979), and its 7-class macro-F1 0.622 (was 0.640);
  - in panel E, every comparison with + denoising is significant except at 0–20 µm (29 mitotic nuclei,
    Holm-adjusted p = 0.375);
  - in panel H, prophase at ≥40 µm is "ns" again (Holm-adjusted p 0.0625; it was 0.031). Prometa/metaphase is
    significant at both depths (<40 µm 0.022, ≥40 µm 0.0018), and so is ana/telophase (0.0016, 0.0005).

**What changed on 2026-11-08/09: the 67 sisters.** The training set gained 67 unannotated nuclei, each the sister of
an annotated anaphase or telophase cell, labelled with its sister's class: 57 telophase and 10 anaphase. A sister
is the mutual nearest similar nucleus: within three equivalent diameters, with a volume ratio of at least 0.5 and
a mean-H2B ratio of at least 0.6. `merge_sister_candidates.py` adds them to a new export
([step 5](#5-classifiers-and-statistics)).
- **Data versions.** The headline became `leaf3_sisters`, which scores 1,914 nuclei instead of 1,847. Every
  earlier version is kept, unchanged; `leaf3_features_rerun` is the same set without the 67.
- **The labels were not reviewed** at the time; the 2026-11-10 review (above) replaced them (open issue 5).
- **The effect.** Compared with `leaf3_features_rerun`, with intensity and texture features:
  - there are 539 mitotic nuclei instead of 472;
  - every stage misses more mitoses at 2% false positives: raw 26.2% (was 20.8%), + black reference 26.4%
    (21.2%), + z attenuation 20.4% (16.1%), + denoising 10.2% (7.4%);
  - AUROC falls by 0.005–0.009 at every stage, e.g. + denoising 0.979 (was 0.988);
  - in panel E, + denoising misses fewer than every other stage in every depth bin. Every comparison with it is
    significant except at 0–20 µm, where 30 mitotic nuclei give Holm-adjusted p = 0.19;
  - in panel H, two comparisons become significant: prophase at ≥40 µm (Holm-adjusted p 0.094 → 0.031) and
    prometa/metaphase at <40 µm (0.105 → 0.0039). Prometa/metaphase at ≥40 µm stays significant (0.045 → 0.0021).
    The prometa/metaphase nuclei are the same; the retrained forests call them differently.

**What changed on 2026-11-06/07.** Every feature table was re-extracted with BFS main `978553873` (v2.39.0),
which contains BFS #893.
- **The shape fix.** Before #893, the 3D GPU size-and-shape path wrote `Solidity` = `Extent`, `ConvexArea` =
  bounding-box volume and `FilledArea` = volume. #893 computes the exact 3D convex hull and filled volume, and
  matches scikit-image.
- **The black reference.** The new tables subtract the black-reference image in all 263 scenes. The earlier tables
  had none in 57 of them ([step 3](#3-features)).
- **Data versions.** The headline became `leaf3_features_rerun`. `leaf3_rerun_july_denoise` keeps the earlier
  denoise and is described in open issue 2. Every earlier version is kept, unchanged, beside them.
- **The effect.** Compared with the previous headline, `leaf3_second_pass`:
  - with intensity and texture features, + black reference misses 21.2% of mitoses at 2% false positives,
    against 23.1%, and its 7-class macro-F1 is 0.423, against 0.392;
  - + z attenuation misses 16.1%, against 16.5%;
  - raw (20.8%) and + denoising (7.4%) are unchanged;
  - every AUROC moves by at most 0.002;
  - panel H changes only through the denoise (open issue 2).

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
| Figure 7 | `bfs-figures figure-7`, 4.5 min (all 18 data versions); with the comparison: `verification/tier1/run.sh` | Steps 4 and 5 below (`verification/tier2/classifiers.sh`, CPU, 25–40 min) from the four feature tables in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_run_outputs/classifier annotations_8816_nikon_mitotic/features` and the annotations in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic`; or the `figure_7` stager ([From a BFS run folder](#from-a-bfs-run-folder-figures-29); `--extra membrane-review`) | Step 3 below: features on GPU with `verification/run_features_8816.py` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/Labelfree_8816_3D_BoundingBox` (stacks) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/bfs_projects` (masks); Beaker `fig7_feat_raw`, `_br`, `_zatt`, `_den` (v2.40.0-cpfix, all collected by 2026-11-16, not yet compared here). Preprocessing and segmentation from the 379 ND2s were never scripted |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_7.pdf` = `.ai` | `c21613f13c841375e531ecb4906e6c24ffc6f5cc3e5f108a08fa99d56d12c3ce` |

## Datasets

| Item | Value |
|---|---|
| Plate | 3500008816, acquired 2026-06-24, one ND2 per scene (379 scenes in the file list) |
| Channels | C0 = 488 nm (CAAX, cell membrane), C1 = 640 nm (H2B, nuclei); C3 is not used |
| Voxel (z / xy) | 0.5 / 0.161888 µm |
| Raw ND2s | `\\allen\programs\allencell\data\proj0\…\<scene>.nd2`, one path per row of [`paper_params/file_lists/file_list_20260808_213231.csv`](paper_params/file_lists/file_list_20260808_213231.csv) |
| Black reference | `br_20260622.nd2`, the same file as Figure S1's. It is public at `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/28e/25e/983/159/08c/488/045/965/dde/313/4d/br_20260622.nd2`, sha256 `6af3118e…` ([S1 guide](../supp_s1_labelfree/README.md#open-issues)) |
| Scenes in the figure | 263: every scene with a segmentation. The other 116 were preprocessed later and never segmented |
| Annotations | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations/mitotic_annotations_20261110_150913.csv` (1,945 rows) and `mitotic_annotations_review.csv` (bad-mask flags). The export is `mitotic_annotations_20261108_230541.csv` (1,969 rows: `mitotic_annotations_20261106_130659.csv`, the export of the versions before the sisters, plus the 67 rows of `sister_candidates_20261106_143310.csv`) with the review calls of `sister_review_20261109\sister_calls_reviewed_20261109_070504.csv` applied. 1,890 nuclei in 199 scenes are scored. The other 55 rows are 39 objects marked `bad_mask` and 16 apoptotic cells with no nucleus object ([step 5](#5-classifiers-and-statistics)) |

The data come from **two projects**:

| Data | Project | Written | Where it is now |
|---|---|---|---|
| `Raw_Crop`, `BROffsetCorrected_Crop`, `BROffsetCorrected_AttenuationCorrected_Crop`, `BROffsetCorrected_AttenuationCorrected_Denoised_Crop`: the four stages the features measure | The label-free project, 2026-08-08/09 | 2026-08-08 21:37 – 08-09 08:25 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Labelfree_8816_3D_BoundingBox/preprocessed/`; C0 and C1 of the 263 scenes are also in the VAST archive (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/`) |
| `segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows`: C0 cell and C1 nuclear masks | The July segmentation project, `D:\Users\<redacted>\BFS_outputs\8816\3500008816` on another workstation | 2026-07-29 08:57 – 08-06 00:21 | The VAST archive (`...\Fig7_mitotic_phase_classifier\inputs\bfs_projects\3500008816\segmented\`) and the backup `\\allen\aics\lumenoid\bfs_workflow_outputs\3500008816_nikon_mitotic_classifier\3500008816\segmented\`. The working copy was on E:, which failed in November 2026 |
| The July project's own denoised stage, which the masks were made from | the same | 2026-07-28 13:47 – 08-05 17:09 | The same lumenoid backup, `...\3500008816\preprocessed\` (was also on E:) |

These ranges are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/stage_dates.out`. Every stage has both
channels for all 263 scenes, and every stack has its mask's shape, 155–305 planes
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/stack_inventory.out`). The same holds for the F: denoised stage
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/shape_check_F_denoised.out`).

## The chain, step by step

### 1. Preprocessing

Each stack is cropped to its detected bounding box. The black-reference image is subtracted, z attenuation is
corrected, and the stack is denoised with Cellpose 3 `denoise_cyto3`. Both projects ran with
`blackref_mode=image` and `br_20260622.nd2`:
[`paper_params/preprocessing_processing_parameters_20260808_213726.csv`](paper_params/preprocessing_processing_parameters_20260808_213726.csv)
for the label-free project, and the July project's
[`paper_params/segmentation_processing_parameters_20260729_085206.csv`](paper_params/segmentation_processing_parameters_20260729_085206.csv).

**The label-free project subtracts the image, not a constant.** Raw minus `BROffsetCorrected` varies per pixel
(85–154, mean 100.3) and is the same in every z plane of a given pixel. That is a 2D dark-frame subtraction. It holds in
an offset scene too (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/br_pixels.out`), and every scene's `BR_info.txt` names
`br_20260622.nd2` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/br_info.out`).

### 2. Segmentation

Cellpose `3d_flows` was run for nuclei (C1) and cells (C0) on the July project's denoised stacks. The parameter
CSV closest in time to the masks is `paper_params/segmentation_processing_parameters_20260729_085206.csv`. The BFS
version that ran it is not recorded (open issue 1).
[`verification/runs/mask_manifest.tsv`](verification/runs/mask_manifest.tsv) hashes every mask file.

### 3. Features

Use BFS `978553873`, which was main on 2026-11-06, with the two parameter CSVs the published tables were first
made with. BFS main `1f79d49aa` builds the same requests from them
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)):

- `paper_params/features_denoised_nuclei_cell_20261028_131525.csv`: the denoised stage, nuclei and cell masks;
- `paper_params/features_three_stages_nuclei_20261031_113555.csv`: raw, + black reference and + z attenuation,
  nuclei masks only.

Every stage is measured inside the July segmentation's masks. Both CSVs use the CellProfiler intensity,
size-shape, texture, Zernike, Feret and neighbour modules, on channels 488 and 640, on the GPU.

**`bfs batch` cannot run this step**, on `978553873` or on main `1f79d49aa`. It measures only the preprocessing
stage that matches the mask folder (`_resolve_features_raw_dir` in `bfs2/cli.py`), so it never measures raw or
black-reference pixels under the denoised masks. `bfs features --raw_dir=…` does not help: it writes
`feat_raw_dir` into the parameters and runs the same batch engine, which never reads that key. The GUI's Features
page can.
- It loops over the selected input sources.
- For each source it calls `params_to_feature_request(..., input_source=src, compartments=...)` and then
  `bfs2.api.run_features`.

[`verification/run_features_8816.py`](verification/run_features_8816.py) makes the same calls headlessly. It is a
file, not a stdin script, because the feature workers are spawned processes that re-import it.

```bat
:: Windows. RUN_ROOT holds directory junctions to the data:
::   preprocessed\<stage>                                              -> F:\Labelfree_8816_3D_BoundingBox\preprocessed\<stage>
::   segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows -> E:\bfs_projects\3500008816\segmented\...
::   configs\params_denoised_nuclei_cell.csv, configs\params_three_stages_nuclei.csv  (from paper_params\)
set PYTHONPATH=C:\dev\BFS2_feat_8816_rerun         :: a BFS checkout at 978553873
set BFS_CHECKOUT=C:\dev\BFS2_feat_8816_rerun       :: the script stops if bfs2 is imported from anywhere else
set RUN_ROOT=D:\8816_features_rerun_20261106
set CUDA_VISIBLE_DEVICES=1
python run_features_8816.py three out_three        :: raw, + black reference, + z attenuation
set RUN_ROOT=D:\8816_features_rerun_20261107_Fdenoised
set CUDA_VISIBLE_DEVICES=0
python run_features_8816.py denoised out_denoised  :: + denoising
```

That is the block as it ran on 2026-11-06/07. Two of its paths are gone (checked 2026-11-12):
- **The masks.** The `segmented\` junction pointed at E:, which failed in November 2026. Point it at a copy of the
  526 July masks instead. The VAST archive holds one
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/bfs_projects/3500008816/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/`),
  and `D:\BFS_regen_inputs_20261108\fig7\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\`
  is a local copy of it. That copy matches [`mask_manifest.tsv`](verification/runs/mask_manifest.tsv), 526 of 526
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/main_status_checks_20261112.out`, section 5).
- **The checkout.** `C:\dev\BFS2_feat_8816_rerun` has been removed. Use any checkout at `978553873`, or at main
  `1f79d49aa`, and set both `PYTHONPATH` and `BFS_CHECKOUT` to it.

To run it now, read the stacks and masks from the VAST archive and write into a new local `RUN_ROOT` (the run writes
`features\` and its logs there; never point it at VAST). The two finished runs' records are on VAST at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_reports/8816_features_rerun_20261106` and
`…/8816_features_rerun_20261107_Fdenoised`, and their tables at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_run_outputs/classifier annotations_8816_nikon_mitotic/features`.

```bat
:: Windows. RUN_ROOT is a new local folder holding links (mklink /D) to the archived data:
::   preprocessed\<stage>  -> \\allen\aics\bfs\BFS_paper_2026\Fig7_mitotic_phase_classifier\inputs\Labelfree_8816_3D_BoundingBox\preprocessed\<stage>
::   segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
::      -> \\allen\aics\bfs\BFS_paper_2026\Fig7_mitotic_phase_classifier\inputs\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
::   configs\params_denoised_nuclei_cell.csv, configs\params_three_stages_nuclei.csv  (from paper_params\)
set PYTHONPATH=<BFS checkout at 978553873 or 1f79d49aa>
set BFS_CHECKOUT=<the same checkout>
set RUN_ROOT=<new local folder>
python run_features_8816.py three out_three        :: raw, + black reference, + z attenuation
python run_features_8816.py denoised out_denoised  :: + denoising (same RUN_ROOT or a second new folder)
```

This form has not been run: the 2026-11-06/07 runs read the workstation drives, and the Beaker routes
`fig7_feat_*` upload the same archived inputs to the workspace storage instead.

What the 2026-11-06/07 runs showed:
- **Give each call its own output folder.** Two concurrent `run_features` calls into one folder share
  `features/_scene_tmp_NNNN.csv` and `_feature_parts/`. The first attempt failed on exactly that.
- **Runtimes.** The three stages took 7,276 + 6,529 + 4,962 s (108,295 objects each) while another run shared
  the GPU. The denoised stage took 8,748 s (117,288 objects), alone on its GPU, on 2026-11-07
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/features_run_three.out`,
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/features_run_denoised_F.out`; full logs `.log.gz`).
- **Why the denoised table has 8,993 more rows.** The denoised stage measures the nuclei and the cell masks and
  joins them on object id, so every cell with no nucleus of its id has a row in which all 659 nuclei columns are
  empty. The other three stages measure the nuclei mask only and have no such rows. Every one of their 108,295
  rows is in the denoised table, where a nucleus and a cell sharing an id have centres a median 1.8 µm apart
  ([`no_nucleus_rows.py`](verification/no_nucleus_rows.py) →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/no_nucleus_rows.out`).
- **The `processing_parameters_*.csv` that BFS copies into each `features/` folder is not the run's CSV.**
  `batch_processor` walks up from the *resolved* mask folder to the first `configs/`, and copies the newest
  timestamped CSV it finds there. Here that was the E: project's CSV. The CSVs that actually ran are the two
  above.
- **Run it in an environment where `cp_measure` imports.** Without it, `features` warns and writes only the 48 GPU
  columns, and the run still reports success. The v2.40.0 Docker image did exactly that: its cleanup deleted
  `mahotas/tests`, which `import mahotas` needs (BFS #904). #904 was merged on 2026-11-11 as `9bd6ef4cc` and
  released in v2.41.0, so an image built from v2.41.0 or later keeps `mahotas/tests`; the v2.40.0 image still
  computes no CellProfiler features. The main env here (`bfs2-t114`) imports `cp_measure.bulk` and has
  `HAS_CP_MEASURE` True on both `978553873` and `1f79d49aa`. These tables were made with the Windows venv above. Each
  has every CellProfiler column, none of them empty: 635 `cp_` columns in the three nuclei-only tables, 1,270 in
  the denoised one, including the Haralick texture columns that mahotas computes
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/cp_columns.out`).

The tables are in `D:\classifier annotations_8816_nikon_mitotic\features\`. The superseded ones were moved into
subfolders of it:
- `old_20261106\`: the 2026-10-28/31 tables;
- `denoised_july_20261106\`: the 2026-11-06 rerun of the denoised stage on the July denoise.

#### What changed against the 2026-10-28/31 tables

[`verification/compare_features.py`](verification/compare_features.py) compares every row and column, and
[`check_neighbors_zernike.py`](verification/check_neighbors_zernike.py) checks the two column families it flags
that are not real changes.

| Table | Rows × columns | What changed |
|---|---|---|
| Raw | 108,295 × 662, same keys | only `ConvexArea`, `Solidity` and `FilledArea`, in all 263 scenes |
| + black reference | 108,295 × 662 | the same three columns in 206 scenes; in **57 scenes**, every intensity and texture column as well |
| + z attenuation | 108,295 × 662 | as + black reference, in the same 57 scenes; intensity differs by a median 0.2% (at most 3.6%) |
| Denoised, July denoise (`denoised_july_20261106`) | 117,288 × 1,321, same keys | only the same three columns |
| Denoised, August denoise (in use) | 117,288 × 1,321, same keys | the three shape columns, and intensity and texture by a little in most scenes (below) |

- **Shape.** Old `Solidity` equalled `Extent` in 92–100% of rows; the new values do so in 0–0.1%. The new median
  is 0.821 for nuclei and 0.692 for cells. On scene 284, all 569 nuclei equal scikit-image `regionprops` for all
  three columns, in every table.
- **Changes that are not real.** `NeighborLabelIDs` differ only where both values are empty (NaN ≠ NaN). As sets,
  they are equal. Zernike moments differ by at most 8.2e-15.
- **The 57 offset scenes.** In the old black-reference table their intensities equal the raw table exactly
  (raw − old BR = 0.00), while every other scene sits 100.3 below raw. So the images that run read had never been
  black-reference subtracted in those scenes. The new table subtracts the image in all 263
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/raw_minus_br.out`, [`scene_diffs.py`](verification/scene_diffs.py)). All 57
  are scenes named without a leading number (`3500008816_20260624_<well>_<n>_S0`).
- **The August denoise against the July one.** Both tables use the same masks, so they differ only where the two
  denoised stacks do (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/compare_denoised_F_vs_july_denoise.out`,
  [`denoise_F_vs_july.py`](verification/denoise_F_vs_july.py)). Per scene, take the ratio new/old of an object's mean
  intensity and its interquartile range over the scene's objects:
  - in the 206 other scenes the median IQR is 0.01% in both channels;
  - in the 57 offset scenes it is 0.5% (C1 nuclei) to 1.1% (C0 nuclei), the black-reference correction of open
    issue 2;
  - 27 other scenes pass 1% in at least one column checked: intensity by at most 2.8%, texture (angular second
    moment) by at most 9%;
  - in B2_1 and B2_2 the C0 (membrane) channel moves by 14%, and its texture several-fold, while C1 does not move.
    The July C0 denoise of those two scenes was evidently made differently; the record does not say how.

### 4. Intensity-and-texture tables

```bash
# figures repo: main (PR #13 was merged as 29ccf43 on 2026-11-11), or 338bd72
uv run --frozen python scripts/filter_classifier_features.py "$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_run_outputs/classifier annotations_8816_nikon_mitotic/features"
```

The filter on main is not the one at `338bd72`: PR #13's last two commits (`9976b36`, `eb337b4`) read the join keys
as text, refuse an output folder that would overwrite an input, and name the texture families explicitly. Their
commit messages report that it still reproduces all four tables and `feature_verdicts.csv` byte for byte. That
was not rerun here; the Beaker post (`fig7_classifiers.sh`) runs the `338bd72` copy.

This writes `features/intensity_texture/<stem>_features.csv` and `feature_verdicts.csv`. Each non-denoised table
keeps 3 key, 20 intensity and 338 texture columns out of 662; the denoised table keeps twice as many, because it
has cell columns too. The classifier script applies the same `classify_feature` rule to the full tables, so its
`filtered` feature set is the nuclei columns of these tables.

### 5. Classifiers and statistics

```bash
# figures repo at $FIGREPO_COMMIT, in an environment with scikit-learn (the ablation venv here); ROOT holds features/
# and annotations/. On VAST the two are in different kinds of subfolder, and the merges below write new exports into
# annotations/, so work in a local copy (9.8 GB of feature tables, 12 MB of annotations); never write into VAST.
V7="$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier"
ROOT=<new local folder>; mkdir -p "$ROOT"
cp -r "$V7/regen_run_outputs/classifier annotations_8816_nikon_mitotic/features" "$ROOT/features"
cp -r "$V7/annotations/classifier annotations_8816_nikon_mitotic/annotations" "$ROOT/annotations"
PY=$BFS_REPRO_ENV_ABLATION/bin/python
# the 67 sisters: the earlier export plus the candidate sheet, written as a new stamped export beside it
"$PY" scripts/merge_sister_candidates.py "$ROOT/annotations/mitotic_annotations_20261106_130659.csv" \
  "$ROOT/annotations/sister_candidates_20261106_143310.csv"
SIS="$ROOT/annotations/mitotic_annotations_20261108_230541.csv"   # the export that merge wrote on 2026-11-08
# the review of the 67 and their sisters, applied to that export
"$PY" scripts/merge_sister_review.py "$SIS" \
  "$ROOT/annotations/sister_review_20261109/sister_calls_reviewed_20261109_070504.csv"
ANN="$ROOT/annotations/mitotic_annotations_20261110_150913.csv"   # the export that merge wrote on 2026-11-10
PY="$PY" bash scripts/build_figure7_data.sh "$ROOT" "$ANN" sisters_reviewed 2026-11-10
# the 67 unreviewed, and the version without them
PY="$PY" bash scripts/build_figure7_data.sh "$ROOT" "$SIS" sisters 2026-11-08
PY="$PY" bash scripts/build_figure7_data.sh "$ROOT" "$ROOT/annotations/mitotic_annotations_20261106_130659.csv" features_rerun 2026-11-07
```

`merge_sister_candidates.py` refuses the whole sheet if any candidate is already annotated, is marked `bad_mask`,
is labelled other than anaphase or telophase, or has a sister that is not annotated with the same class. All 67
pass. It names its output by the time it runs, so a rerun writes a new export instead of overwriting one. Its CSV
equals `mitotic_annotations_20261108_230541.csv` byte for byte; only the JSON's `saved_at` differs
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/merge_sister_candidates.out`).

`merge_sister_review.py` reads the review page's export, one row per candidate and per sister, and applies it:
- a `bad_mask` call removes the row;
- a blank call removes a candidate, whose label was only propagated, and leaves a sister as it was;
- any other call becomes the label, tagged `SISTER_REVIEW_RELABELLED from=<old>` when it changes;
- every candidate that was called is marked annotator `sister_review`.

It refuses a sheet that misses a propagated row, names an object the export does not hold, or makes a call that
is neither a template class nor `bad_mask`, and it too never overwrites an export. A rerun on copies matches
`mitotic_annotations_20261110_150913.csv` in every column but `timestamp`. The script stamps the time of the merge
on the 59 rows it marks, so those differ
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/merge_sister_review.out`).

`build_figure7_data.sh` writes `data/mitotic_ablation_leaf{3,1}_<name>_<date>/` (about 30 min each):
- the per-stage forests, cross-validated over scene-grouped folds (`compare_mitotic_ablation.py`);
- the depth bins (`plot_mitotic_depth_stability.py`);
- the miss-rate and per-phase McNemar tests (`test_mitotic_miss_rate.py`, `test_phase_recall.py`);
- the learning curve, in the leaf3 folder (`learning_curve_mitotic.py`).

On figures main since PR #26 (`0287ef5`), the script also runs `scene_bootstrap_mitotic.py` in each leaf folder.
That step resamples whole scenes (2,000 resamples, seed 0) and writes `scene_bootstrap.csv`. Figure 7 does not
read it. Of the committed versions, only the two `sisters_reviewed` folders hold it. A rebuild at main writes
it for every version, and `tier2/classifiers.sh` then compares it for `sisters_reviewed`; that comparison has not
been run.

The `sisters_reviewed` build scores 1,890 of its export's 1,945 objects, the `sisters` build 1,914 of 1,969, and
the `features_rerun` build 1,847 of 1,902. Each drops the same 55: the 39 marked `bad_mask` in
`mitotic_annotations_review.csv`, and 16 apoptotic cells with no nucleus object. Those 16 are ids of the cell mask
only, so in the denoised table every nuclei column is empty and the other three tables have no row for them. In 16
of the 17 such annotations (one is a bad mask), no nucleus centre lies inside the cell's bounding box
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/no_nucleus_rows.out`). The build log reports them as
`16 gold objects have no nucleus in any feature table`. Since `ab80d2a` the classifier script drops rows with no
nuclei values when it loads a table. Before that, the join over the four stages dropped the same 16 and reported
them as "not in every variant" of the denoised stage, so the tables are the same.

Every random step is seeded: the folds use `random_state` = repeat, the forests 0 and the bootstraps 0.
[`verification/tier2/classifiers.sh`](verification/tier2/classifiers.sh) rebuilds a version from the committed
scripts in a scratch folder and compares every table with the committed one:
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/tier2_sisters_reviewed.out`, rebuilt from a fresh clone of
  `338bd72` on 2026-11-10 (38 min, beside tier 1);
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/tier2_sisters.out`, rebuilt from a fresh clone of `944577e` on
  2026-11-09 (31 min);
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/tier2_features_rerun.out` and
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/tier2_rerun_july_denoise.out`, rebuilt from a fresh clone of
  `ab80d2a` on 2026-11-08 (31 min each, side by side).

The earlier three stand at `338bd72`: no build script changed since they ran, and neither did the one
`bfs_figures` module those scripts import (`classifier_features`).

The forest's threaded `predict_proba` sums its trees in varying order, so a probability can move by an ulp or two.
Where a table's bytes differ, the script therefore compares it value by value: labels equal, numbers within 1e-12.
Every other table matches byte for byte. Only leaf-3 tables differ in their bytes:
- the out-of-fold probabilities of all four versions, by at most 4.4e-16;
- `mitotic_fnr_vs_z.csv` in `sisters` and `rerun_july_denoise` (eight values each, by at most 1.1e-16; it is
  computed from the probabilities);
- `learning_curve.csv`, which predicts with forests of its own: in `rerun_july_denoise` one value, by 1.0e-16; in
  `sisters` two standard deviations, in the 17th significant digit (about 3e-18).

Every label, count, score and test matches exactly.

`leaf{3,1}_rerun_july_denoise_2026-11-07` were built the same way, with the July denoise's table
(`denoised_july_20261106\`) in place of the denoised table.

### 6. Figure (tier 1)

```bash
git clone "$FIGREPO_URL" "$FIGREPO" && git -C "$FIGREPO" checkout --detach "$FIGREPO_COMMIT"   # once
cd "$FIGREPO"
uv sync --frozen --extra images
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures figure-7    # every data version
```

Or run `FIGREPO=<that checkout> bash <BFS checkout>/reproducibility/fig7_mitotic/verification/tier1/run.sh`. It
syncs the environment, builds the figure, and compares every version's PDF and `.ai` with
`verification/tier1/expected.sha256`. Those hashes are a record of the build at bfs-paper-figures `338bd72`
(2026-11-10); at `FIGREPO_COMMIT` compare the headline with `figures/figure_7.pdf` as well.

The hashes in `expected.sha256` come from a build in the PR #13 worktree. A fresh clone of `338bd72` from GitHub
rebuilt all 18 versions and the headline byte for byte, in 461 s
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/tier1/run.out`). The 16 versions that predate the review have the
same hashes as at `944577e`. The headline equals the published `figures/figure_7.pdf` on that branch. It also
equals the one on figures main: on 2026-11-12, `figure_7.pdf` and `.ai` at `29ccf43`, `0287ef5`, `b9e05d5` and
`db44e24` (PR #29's head, merged as `3cc50a8`) are all `c21613f1…`
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/main_status_checks_20261112.out`, section 4).

**At figures main.** `338bd72` stays the checkout above, and it is reachable from main. A build at main
(`0287ef5` or later) has been checked for the headline only:
- PR #26 rebuilt it from `5b05302` and got the same `c21613f1…`.
- PR #29's combined run-folder check rebuilt it byte-identical.

The other 17 versions have been rebuilt only at `338bd72`. PR #26 changed `figure_7.py` only in its docstring,
which becomes the legend, and none of their data, so they are expected to be unchanged.
`tier1/run.sh` with `FIGREPO` at main checks this.
`bfs-figures check-figure-layout` reports no text collisions on that build. That check compares text with text
only. Panel E's p values ran into the bracket above them until `9f3f165`.
[`verification/panel_e_brackets.py`](verification/panel_e_brackets.py) checks every label against every bracket
line and finds no overlap in any of the 18 versions; on the `f00e4a1` build it found 10 of 15 labels overlapping
in each.

**Publishing.** `uv run --frozen bfs-figures publish-figures figure-7` copies the headline from the newest
`results/<date>/` into `figures/`. It also writes the preview and the legend, and adds a version to
`figures/provenance/figure_7.json` only when the PDF changed. `338bd72` built it from a clean tree, then
re-recorded `figures/BUILD.json` the way `scripts/rebuild.py` does.

#### From a BFS run folder (figures #29)

bfs-paper-figures PR #29, merged on 2026-11-12 as `3cc50a8`, adds `scripts/stage_fig7_from_run.py`.
- **What it does.** It takes the four feature tables from a run folder of BFS projects and runs the leaf-3 half
  of `build_figure7_data.sh`: forests, depth bins, miss-rate and phase-recall tests, and the learning curve. It
  writes `mitotic_ablation_leaf3_sisters_reviewed_2026-11-10/`.
- **The labels.** It does not read them from D:. It reads the reviewed export and the bad-mask review that #29
  committed in `data/mitotic_annotations_8816_2026-11-10/`, both pinned by sha256. Those are the hashes in
  [`input_hashes.tsv`](verification/runs/input_hashes.tsv) (`a2cb73c7…`, `ad33b3c4…`).
- **The record.** PR #29's combined check staged Figure 7 this way, from a run folder of links to the real BFS
  outputs, and rebuilt it byte-identical (its PR description, "Verdict (combined run)").
- **What it leaves out.** It writes neither the leaf-1 version nor `scene_bootstrap.csv`; Figure 7 reads neither.

The run folder names one `features` row per stage. A project named by one row only must have
`configs/processing_parameters.csv`, and its `feat_input_source` must name that stage. The driver's output
folders have no `configs/`, so give the denoised one a copy of its CSV. For the published tables:

```text
<run>/handoff.csv
    role,cohort,model,input,project
    features,F7,,raw,three
    features,F7,,br,three
    features,F7,,br_atten,three
    features,F7,,restored,denoised
<run>/three/                               link to $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_reports/8816_features_rerun_20261106/out_three (features\ holds the three tables)
<run>/denoised/features/                   link to $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_reports/8816_features_rerun_20261107_Fdenoised/out_denoised/features
<run>/denoised/configs/processing_parameters.csv   a copy of paper_params/features_denoised_nuclei_cell_20261028_131525.csv
```

```bash
# figures repo main (3cc50a8 or later)
uv run --frozen --extra images --extra membrane-review python scripts/stage_from_run.py <run> --figure figure_7 --work <empty folder>
uv run --frozen python scripts/rebuild_from_run.py <run> --new-dataset --figures figure_7
```

A Beaker feature route delivers one project per stage, each with its `configs/processing_parameters.csv`, so
there each row names its own project. The stager has not been run here, on these tables or on any others.

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figure 7: `fig7_feat_raw` (attempt 3), `fig7_feat_br`, `fig7_feat_zatt` and `fig7_feat_den` were collected on the `-cpfix` image; `fig7_feat_den`'s second post step, which runs steps 4–5 at bfs-paper-figures `338bd72`, exited 1. Those results have not been compared in this guide yet.

This section covers one display item, Figure 7.

**What the published version was built from.**
- **The figure.** `figures/figure_7.pdf` (`c21613f1…`) has been on the figures repo's main since PR #13 (`29ccf43`,
  2026-11-11). PR #26 (`0287ef5`) republished it unchanged.
- **Its data.** The data version is `leaf3_sisters_reviewed_2026-11-10`. It was built at `338bd72` from the four
  feature tables and the reviewed export `mitotic_annotations_20261110_150913.csv`.
- **The tables.** BFS `978553873` (v2.39.0) measured them on 2026-11-06/07, with the driver, in the Windows venv
  ([step 3](#3-features)).
- **What the tables measure.** The four preprocessed stages of the August label-free project, inside the July
  masks. The July masks have no recorded BFS version and were never regenerated (open issues 1–2).

**Reruns on main: none.** No feature run, classifier build or figure build has run on `1f79d49aa`; a timed GPU
benchmark held the workstation. These CPU checks ran instead
([`verification/main_status_checks.sh`](verification/main_status_checks.sh) →
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/main_status_checks_20261112.out`):
1. **No feature code changed.** Nothing under `bfs2/features`, `bfs2/io` or the Features page changed between
   `978553873` and `1f79d49aa`. In the adapter, `api.py` and `types/requests.py`, the only change is the tracking
   key `track_reclaim_lag_frames` (#903).
2. **The two feature CSVs load on main.** Both have the four columns. In each, 828 rows are registered in main's
   `DEFAULT_PARAMS`. The other 9 are `plugin_spheroid_thickness_metrics_*` rows: plugin-owned keys
   (`plugin_<id>_<key>`, `bfs2/plugins/base.py`), which are never registered. No row is unknown, and building the
   requests from them (check 3) raises nothing.
3. **Main builds the same requests.** On both trees, the driver's four `FeatureRequest`s were built from those CSVs
   ([`request_parity.py`](verification/request_parity.py), which stops before `run_features`). They are identical
   in all 115 fields. `HAS_CP_MEASURE` is True on both.
4. **The published PDF.** `figure_7.pdf` is `c21613f1…` at every figures ref checked (step 6).
5. **The masks.** The local copy of the July masks matches the mask manifest, 526 of 526.
6. **The small recorded inputs.** 16 of 17 still match their sha256. The 17th is the segmentation CSV on E:, which
   failed; its copy in `paper_params/` has the recorded hash.

A features run on main is therefore expected to reproduce the `978553873` tables, up to platform noise. The size
of that noise comes from the Beaker local test: scene 284 at `f0dec5b6e` on Linux, against the Windows tables. The
Zernike moments differed by at most 3.9e-15 absolute, and every other value by at most 3.1e-16 relative. That
expectation has not been tested by a run.

**Commits since `df2b8ce56`.** None of them changes the published Figure 7. One of them, #900, would change a
preprocessing rerun, which no route does.

| Commit | Effect on Figure 7 |
|---|---|
| #893 `398230989` (exact 3D ConvexArea, Solidity, FilledArea), #873 `a591df14a` (host-RAM budgets) | Both precede `978553873`, so the published tables already carry them. #893 is why they were re-measured |
| #872 `fe77caf1f` (CP3 denoise GPU pin), #880 `b7631c8e3` (blank crop box, TIFF inputs) | Preprocessing only. The stages are the archived August ones, and the inputs are ND2s |
| #900 `10021906b` (z-attenuation debris clamp) | Would change + z attenuation and + denoising in a rerun from the ND2s. The August CSV trusts the crop extent (`zatt_trust_crop_extent=True` with `crop_z_obj_count=True`), and that is the extent the clamp cuts. The clamp itself came after August (#764, 2026-09-26); the CSV has no `zatt_debris_clamp_*` rows, so main would apply its default, on |
| #902 `c19af91cd` (`selfcal_reference_tp`) | The August denoise is `selfcal`, but blank means each position's first timepoint, and every scene here has one |
| #879 / #882 (2-D and 2D+stitched segmentation) | The masks are `3d_flows` and are not regenerated |
| #894 `978553873` | The commit that measured the tables |
| #897 `3de5d04b2` (train-fraction subsampling) | Only BFS's `bfs classifier-benchmark`. Figure 7's forests are the figures repo's scripts |
| #903 `f75a19f2c` (tracking) | No tracking in Figure 7 |
| #904 `9bd6ef4cc` (keep `mahotas/tests` in the image) | Images. One built from v2.41.0 or later computes the CellProfiler features, so the Beaker routes would not need the `cpfix` image |

**Routes.**

| Route | Status on `1f79d49aa` | Why |
|---|---|---|
| Tier 1: `bfs-figures figure-7` and `publish-figures` ([step 6](#6-figure-tier-1), `tier1/run.sh`) | valid (no BFS in it) | At `338bd72`, a fresh clone rebuilt all 18 versions and the headline byte for byte (2026-11-10). At figures main, only the headline has been rebuilt (#26, #29) |
| Step 3, the driver `run_features_8816.py` | fixed, not run on main | Main builds the same four requests. The documented run root linked to E:, which failed, and to a removed checkout. Step 3 now names the verified mask copy |
| Step 3, the GUI Features page | valid, not run | On main the page still makes the same calls per source (`params_to_feature_request` with `input_source` and the compartments, then `run_features`), and it has not changed since `978553873` |
| Step 3, `bfs batch` or `bfs features` | not available | The batch engine measures the mask folder's own stage, so it measures only the denoised one, and it ignores `feat_raw_dir` |
| Steps 4–5, filter and `build_figure7_data.sh` (`tier2/classifiers.sh`) | valid (no BFS in it) | At `338bd72`, `944577e` and `ab80d2a` the rebuilds equal the committed tables, in bytes or within 1e-12 (2026-11-08 to 11-10). At main the filter has two more commits, reported byte-identical, and the build also writes `scene_bootstrap.csv`. Neither has been run at main |
| Beaker `fig7_feat_raw` (image `bfs2-gpu-v2-40-0-cpfix`) | open: blocked on storage | Two attempts (2026-11-11 and 11-12) stopped at the job's storage guard before measuring anything. The guard needs 212 GB free on `/data`, which had 157 GB and then 124 GB. The image is v2.40.0's `f0dec5b6e` with `mahotas/tests` kept (`86cb6100e`). Its feature code is main's, but it is not main |
| Beaker `fig7_feat_br`, `_zatt`, `_den` (the last one's post runs steps 4–5 at `338bd72`) | valid, pending | They queue behind `fig7_feat_raw`. `plan-all` passed for 5 of 5 routes on v2.40.0 (2026-11-08). The local job test on scene 284 was equal within tolerance ([`fig7_s1.md`](../regen/routes/fig7_s1.md)) |
| Figures #29 stager, `stage_fig7_from_run.py` ([step 6](#from-a-bfs-run-folder-figures-29)) | valid, not run here | PR #29's combined check staged Figure 7 and rebuilt it byte-identical. No table measured on main exists to stage |
| Step 1, preprocessing from the ND2s | not available | There is no route. Main's z attenuation is not August's (#764, #900), and the stages are kept as inputs |
| Step 2, segmentation | not available | Re-segmenting would renumber the objects the annotations name. The BFS version of the masks is not recorded |

**What remains.**
- **A features run on main.** Run the driver at `1f79d49aa` on all four stages into four new folders. At the
  2026-11-06/07 rates that is about 7.6 GPU hours. Compare each table with the published one using
  `../regen/jobs/fig7_s1/compare_tables.py`, then run `tier2/classifiers.sh` at figures main on the four tables.
  This waits for the benchmark.
- **The Beaker routes.** They need about 212 GB free on `/data` before `fig7_feat_raw` can start. Even then they
  would run v2.40.0 code, whose feature path is main's. An image of v2.41.0 or later would run main's code and
  holds #904 itself, so it would need no `cpfix` image.
- **`tier1/run.sh` at figures main,** to rebuild the other 17 versions there.
- **Re-hash the large tables.** The four feature tables (6.2 GB) and the four filtered tables (3.6 GB) have not
  been checked against [`input_hashes.tsv`](verification/runs/input_hashes.tsv) since 2026-11-07. Only
  `feature_verdicts.csv` was re-hashed today.
- **What no route can do.** It cannot regenerate the masks or recover their BFS version. It cannot reproduce the
  August stages from the ND2s on main. The annotations are human labels. These stay inputs.

## Open issues

1. **The BFS version of the masks and of the July denoise is not recorded.** The July project ran on another
   workstation (`D:\Users\<redacted>\BFS_outputs\8816\3500008816`). Only its denoised stacks, masks and parameter
   CSVs were copied to `E:\bfs_projects\3500008816`, on 2026-11-05. Its raw, black-reference and attenuation stacks
   were not.
2. **The masks of the 57 offset scenes were segmented on a denoise of non-subtracted input.** Per nucleus, the July
   and August denoised stacks agree with correlation 0.99999999 in other scenes. In the offset scenes they agree
   only to 0.9999, and their ratio spreads by 0.3–1.2% (IQR)
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/denoise_groups.out`), so the July project also skipped the subtraction
   there before denoising.
   - **What was fixed.** The headline measures the denoised stage on the August denoise.
   - **What was kept.** The masks are kept, because re-segmenting would renumber the objects that the annotations
     name. A mask boundary in those 57 scenes may therefore differ slightly from one segmented on subtracted input.
   - **The effect.** `leaf3_rerun_july_denoise` is the same model on the July denoise, so it and
     `leaf3_features_rerun` (neither has the sisters) differ only in the denoised stage's table. With intensity
     and texture features, + Denoise keeps its AUROC (0.988) and pooled miss rate (7.4%). Its 7-class macro-F1
     goes from 0.654 to 0.646 on the August denoise. In panel H it calls one fewer prophase right at ≥40 µm (6 of
     14 instead of 7): that bracket's Holm-adjusted p goes from 0.047 to 0.094, and it is now "ns". The other three
     stages are unchanged.
3. **The annotations are not in git.** The annotation CSVs are on D:.
   [`verification/runs/input_hashes.tsv`](verification/runs/input_hashes.tsv) hashes them. The scored labels are also
   in every version's `out_of_fold_probabilities.csv.gz`. The VAST archive holds
   `mitotic_annotations_20261106_130659` and the bad-mask review. Since 2026-11-10 it also holds the later files,
   beside them in `Fig7_mitotic_phase_classifier\annotations\classifier annotations_8816_nikon_mitotic\annotations\`:
   `mitotic_annotations_20261108_230541`, the candidate sheet, `mitotic_annotations_20261110_150913`, and the whole
   `sister_review_20261109\` folder with the review calls. Each was hashed on D: and on VAST after the copy
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig7_mitotic/verification/runs/vast_annotations_copy.out`), and their rows are in the
   archive's `00_index\path_map.tsv` and `SHA256SUMS`. Since then the regen route rebuilds the headline,
   `sisters_reviewed` at `338bd72`, from that export on VAST ([`../regen/routes/fig7_s1.md`](../regen/routes/fig7_s1.md)).
   Its feature stages run on the `bfs2-gpu-v2-40-0-cpfix` image: the v2.40.0 release image computes no CellProfiler
   features (BFS #904; step 3).
   - **Partly resolved on 2026-11-12.** Figures PR #29 (`3cc50a8`) committed the headline's export
     (`mitotic_annotations_20261110_150913.csv`) and the bad-mask review in the figures repo, in
     `data/mitotic_annotations_8816_2026-11-10/`. Both have the sha256 recorded here. The earlier exports, the
     candidate sheet and the sister review are still only on D: and VAST.
   - **The regen route has not run.** On 2026-11-12, `fig7_feat_raw` had failed twice at its job's storage guard
     and the three routes after it were pending ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).
4. **There is no `bfs batch` route for the features** (step 3). Use the GUI or the driver script. This is still
   true on BFS main `1f79d49aa`.
5. **Resolved on 2026-11-10: the 67 sister labels were unreviewed.** Each took its annotated sister's class
   unchecked, and two things suggested some were wrong:
   - **The anaphase pairs.** The masks are nuclei-by-cell, so a nucleus id is its cell's id. Every sister pair is
     therefore two cell masks. By the anaphase definition used in the review (two nuclei in one cell), the 10
     anaphase pairs are telophase, unless the cell masks split one cell.
   - **The classifiers disagreed with 18 of the 57 telophase labels.** The model that proposed the candidates
     (2026-11-06) called those 18 interphase (8), apoptotic (7) or metaphase (3). The out-of-fold call of
     `leaf3_sisters` (+ denoising, all features) disagreed with 12 of the same 18. Both models called 7 of the 10
     anaphase candidates telophase.

   The review confirmed both. 4 of the 10 anaphase candidates, and 4 of their sisters, became telophase. Of the 18
   disputed telophase candidates, 1 stayed telophase; the rest were relabelled, marked bad masks, or left uncalled.
   The headline `leaf3_sisters_reviewed` carries the reviewed labels. The sheets and the calls are in
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations/sister_review_20261109/` (`sister_review.pdf`,
   `review.html`, `sister_calls_20261109_070504.csv`, `sister_calls_reviewed_20261109_070504.csv`), made by the
   `render_sister_review.py` copy beside them.
