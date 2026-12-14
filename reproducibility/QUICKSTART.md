# Start here: regenerating the paper's display items

This page is the entry point. It covers every display item of the paper: Figures 1–7, Figures S1–S14, Tables
S1–S5, the graphical abstract and Video S1. Each item can be regenerated at three depths, called tiers here:

| Tier | Starts from | Needs | Typical time |
|---|---|---|---|
| **1** | the data tables committed in the figures repository | a CPU, the figures repository and its `uv` environment | seconds to minutes per item |
| **2** | processed BFS outputs (masks, tracks, feature tables, harness records) archived on VAST | a CPU (a GPU only where the table says so), the VAST share mounted, this folder's scripts or the figures repository's stagers | minutes to about 40 min per item |
| **3** | raw acquisitions (S3/FMS, `\\allen`, the Cell Tracking Challenge) | a GPU, BFS, and for Beaker an AI Hub account | hours to days per item |

[Section 3](#3-every-display-item-three-tiers) has one row per item with the command of each tier. The per-figure
guides ([index](README.md#figure-index)) hold the full commands and the evidence behind every number. Read them
only when this page sends you there.

## 1. Set up once

### The two repositories

| What | Where |
|---|---|
| Raw-data manifest, parameter CSVs, file lists, BFS commands, tier-2 scripts, Beaker routes | this folder, on BFS main since v2.44.0 (PR #841, branch `feat/reproducibility-workflow`) |
| Figure code, committed figure data tables, annotation records, Table S5, the published figure files, the stagers that turn a BFS run into figure data | [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at commit `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` |

The figures repository started with two commits. The root commit, `6ecee6540bef611c496cc23df5cb119e4e1c86b0`, holds the code, the data tables and the
annotations, and the build commit, `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`, adds every display item rebuilt from it on one workstation with
Arial. Every figures step in these guides uses one commit, `FIGREPO_COMMIT` = `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18`: main after
AllenCell/bfs2-paper-figures#2 (2026-12-01). That merge changed the release inventories (only what the final
figures use, every file of them on VAST) and added `scripts/vast_assets.py`. The published display items are
byte-identical to the build commit's; only `supplementary_tables.xlsx` differs, in its document date. The guides were
first checked against the earlier repository `derekthirstrup/bfs-paper-figures`. Where a guide names one of its
commits (`958e372`, `3cc50a8`, `a792b44` and others), the sentence records a past check. It is not an instruction.

```bash
. reproducibility/common/repro_settings.sh            # from the BFS checkout root: FIGREPO_URL, FIGREPO_COMMIT, FIGREPO
repro_need FIGREPO                                   # set FIGREPO (where to clone) in $BFS_REPRO_SETTINGS or the environment
git clone "$FIGREPO_URL" "$FIGREPO"
git -C "$FIGREPO" checkout --detach "$FIGREPO_COMMIT"
cd "$FIGREPO" && uv sync --frozen --extra images     # uv 0.12.1; Figure 7's stager also needs --extra membrane-review
```

Keep `$FIGREPO` on a Linux file system (for example ext4 under WSL), not on `/mnt/c`. The figure build records
`git status` in each provenance file with a 15 s timeout. On `/mnt/c` under load that call can time out, and the
checkout is then recorded as clean without being checked.

**BFS.** Run BFS steps from a BFS checkout. For a run on BFS main, `cd` into a main checkout and call this folder's
scripts by path. Main has had the `reproducibility/` folder since v2.44.0 (PR #841, merged 2026-12-02). Before you trust a run, check that
`python -c "import bfs2; print(bfs2.__file__)"` points into the checkout you mean. An editable install can point at
another clone.

### Settings

Every setting the guide uses, with its default, is in [`common/repro_settings.env`](common/repro_settings.env).
`python3 -I reproducibility/common/repro_settings.py show` prints each value and where it came from. Bash scripts
read the same values through `common/repro_settings.sh`. Put your own values in a file of the same `NAME=value`
format and name it in `BFS_REPRO_SETTINGS`, or set them in the environment.

| Setting | What it is |
|---|---|
| `BFS_REPRO_VAST_MOUNT` | where `\\allen\aics\bfs` is mounted. Default `/allen/aics/bfs`. Native Windows Python uses the UNC spelling `\\allen\aics\bfs` |
| `BFS_REPRO_VAST_ROOT` | where `--dest vast` deliveries go, as a Windows path for robocopy (default `\\allen\aics\bfs\BFS_paper_2026_not_released\reproduction_runs`) |
| `BFS_REPRO_LOCAL_ROOT` | local work folder: staging copies, the Beaker queue's state, `--dest local` runs |
| `FIGREPO_URL`, `FIGREPO_COMMIT`, `FIGREPO` | the figures repository, the commit every figures step uses, and your local clone |
| `BFS_REPRO_ENV_*` | the Python environments (`BASE`, `BFS2`, `BFS2_T114`, `BFS2_TRT11`, `BFS2_CP3`, `BFS2_CP3_T114`, `HOCT`, `ABLATION`); [README](README.md#environments-fonts-and-gpu) |

### The VAST archive

Every input that is not a public download is on the Allen VAST share, under
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`). On Linux or WSL, mount it
once:

```bash
sudo mkdir -p /allen/aics/bfs && sudo mount -t drvfs '\\allen\aics\bfs' /allen/aics/bfs   # WSL
mountpoint -q /allen/aics/bfs && ls /allen/aics/bfs/BFS_paper_2026                         # README.md 00_index Fig1_... Fig2-4_... Fig6_... Fig7_... CTC_Tracking_Data
ls /allen/aics/bfs/BFS_paper_2026_not_released                                             # README.md CTC_Tracking_Data Fig1_... reproduction_runs ...
```

Since 2026-12-02 the archive is two folders on the same share. `BFS_paper_2026` holds only the files released
with the paper (`00_index/staging_files.csv` lists them), so it can be copied whole to the release bucket.
`BFS_paper_2026_not_released` holds everything else, at the same relative paths: the run records and outputs no
released item uses, `reproduction_runs`, `reproduction_guide_records`, `Zebrahub`, the public CTC data and the rest
of the tracking workspace. The tracking workspace (`CTC_Tracking_Data/BFS_tracking_figure`) and
`published_run_records/BFS2_perf_benchmark_20261022` are complete in `BFS_paper_2026_not_released` (their released
files are in both folders), so the guides read them there. Scripts get both roots from `repro_settings.sh`
(`$VAST_ARCHIVE`, `$VAST_NOT_RELEASED`), and `repro_settings.py vast` looks in `BFS_paper_2026` first, then at the
same path in `BFS_paper_2026_not_released`. In `00_index/path_map.tsv` and `SHA256SUMS` a file that is not released
is listed as `../BFS_paper_2026_not_released/<path>`.

The guides give current locations. The records written before the split (`*/EVIDENCE.md`, `regen_main/**/RESULTS.md`,
`regen_main/MAIN_2_39_RERUNS.md`, `verification_all/SUMMARY*.md` and the recorded `*.out` files) keep the paths
they used: a path they give under `BFS_paper_2026` that is no longer there is at the same relative path under
`BFS_paper_2026_not_released` (`00_index/split_20261202_moves.tsv` lists every folder and file moved).

The archive has one folder per figure group. Each has the subfolders `inputs`, `models`, `annotations`,
`regen_run_outputs`, `regen_reports`, `published_run_records` and `scripts_and_settings`, used only where the group
needs them. Below a subfolder, every file keeps its workstation path minus the drive letter. So
`D:\BFS_repro_main_20261027\republish_v5\fig2\...` is at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2/...`.

| Folder under `BFS_paper_2026/` (or `BFS_paper_2026_not_released/`) | Holds |
|---|---|
| `00_index/` | `path_map.tsv` (archive path, workstation path, size and figures for each file), `SHA256SUMS`, `external_sources.tsv` (raw files kept by FMS and `\\allen`), `left_out_datasets.tsv`, `not_copied.tsv`, `datasets.csv` |
| `Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/` | the lattice inputs and tracking runs, the CTC runs of S7, the Figure 1 source files, the S10 benchmark run |
| `Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/` | the Nikon preprocessed stacks, fine-tuned checkpoints, the Figure 2–4 regeneration (`republish_v5`), the perimeter annotations, the abstract's renders |
| `Fig6_S1_S8-S11_TableS4_organoid_and_scaling/` | the Liberali OME-Zarr, the Figure 6 arms, build and gold annotation, the S1 runs, the S8/S9 scaling harness records |
| `Fig7_mitotic_phase_classifier/` | the plate 3500008816 stacks and masks, feature tables and annotations |
| `CTC_Tracking_Data/BFS_tracking_figure/` | the whole former `D:\BFS_tracking_figure` (moved on 2026-11-09; complete in `BFS_paper_2026_not_released`, only the files the figures use in `BFS_paper_2026`): pinned parameter CSVs (`paper_params/`), the Figure 5 and CTC experiment runs, the scaling harnesses |
| `reproduction_runs/` (not released) | runs delivered with `--dest vast`: the Beaker regen queue (v2.40.0, 2026-11-09 to 11-12) and its status page `2026-11-08_regen_queue/REGEN_QUEUE.md` |
| `reproduction_guide_records/BFS_PR841_4074fbfcf/` (not released) | the recorded run logs, outputs and past runner scripts of this folder, moved out of git ([section 6](#6-records-moved-to-vast)) |

The recorded CSVs, receipts and logs still name the workstation paths the runs used (`F:\…`, `/mnt/d/…`). To find
one on VAST, run `python3 -I reproducibility/common/repro_settings.py vast '<path>'`, or look it up in
`00_index/path_map.tsv`. In these guides, a path that still begins with a drive letter is a workstation folder that
was not archived: a superseded run, a test run or a code checkout. No tier below reads one.

**Raw acquisitions are not on VAST.** Since 2026-12-09 the paper's data release is public at
`s3://allencell/aics/bfs2_segmentation_tracking_datasets/` (us-east-1; anonymous access): the Nikon ND2s and their black references
(`raw_nd2/`), the CZIs (`raw_czi/`), the Figure 5 lattice series (200 stitched OME-TIFFs, 770 GB, and its OME-Zarr
store) and the released figure data, in the archive's layout. The ND2s and CZIs were public before on the Allen file
management system's bucket (FMS); those URLs still answer and resolve to the new ones. The CTC benchmarks are public at
celltrackingchallenge.net. [`public_data_manifest.csv`](public_data_manifest.csv) lists every raw
source, [`raw_data_manifest.csv`](raw_data_manifest.csv) says which display item uses which, and
[`fetch_raw.py`](fetch_raw.py) fetches them ([section 4](#the-raw-files)).

### Figures environment and fonts

Run `uv sync --frozen --extra images` once in `$FIGREPO`. Figures 1–4, the companions, S2–S6, the graphical
abstract and the perimeter review import scikit-image, and a plain `uv sync --frozen` removes it. The build
registers Arial from `/mnt/c/Windows/Fonts` (WSL) or the system font folder. Byte identity with the published files
was shown only with the Windows Arial files the [README](README.md#environments-fonts-and-gpu) lists. Another sans
font gives different bytes.

## 2. The tiers in practice

**Tier 1** runs in `$FIGREPO`: `uv run --frozen --extra images bfs-figures <target>`. It writes
`results/<date>/<item>/` and compares nothing by itself. `uv run bfs-figures check-figure-spec` checks the artwork
rules. Each guide's tier-1 script (`verification/tier1/…`) also compares the result with `$FIGREPO/figures/` at
`FIGREPO_COMMIT`. Every display item has a tier 1. One check covers them all:
[`common/figrepo_published.sha256`](common/figrepo_published.sha256) lists the sha256 of every byte-reproducible
published file (146: PDF, AI, SVG, TIF, preview PNG, the table CSVs, `supplementary_tables.md` and `.xlsx`) at
`FIGREPO_COMMIT`:

```bash
cd "$FIGREPO" && uv run --frozen python scripts/rebuild.py      # rewrites figures/ (about 14 min)
sha256sum -c <BFS checkout>/reproducibility/common/figrepo_published.sha256     # 146 x OK
```

Since the 2026-11-17 build the SVGs and `supplementary_tables.xlsx` also rebuild byte for byte, so they are listed;
the provenance records, `PROVENANCE.md` and `BUILD.json` are build records and are not. The
PDF, AI and TIF bytes hold only with the Windows Arial 7.05 files the
[README](README.md#environments-fonts-and-gpu) lists; another Arial build or another sans font (CI runners use
Liberation Sans) gives the same content in different bytes.

**Tier 2** has two forms:

- **A stager of the figures repository.** `scripts/stage_from_run.py <run folder> --figure <stager>` reads a plain
  BFS run folder plus a `handoff.csv` naming its projects, and writes `<run>/figures_stage/`. Then
  `scripts/rebuild_from_run.py <run folder>` rebuilds the figures those inputs feed, keeps every unstaged input as
  published, and writes a report and a page diff ([`regen/README.md`](https://github.com/AllenCell/bfs2-paper-figures/blob/fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18/regen/README.md)
  in the figures repository). There are 11 stagers: `figure_2` … `figure_7`, `supp_figure_1`, `supp_figure_5`,
  `supp_figure_7`, `supp_figure_8` and `supp_figure_10`.
- **This folder's CPU scripts.** These rescore, re-reduce or re-stage the archived outputs and compare each result
  with the committed tables. They are named in the table below and in each guide.

**Tier 3** runs BFS on raw data, on a workstation GPU (GUI or `bfs batch`) or on Beaker. A Beaker route reads its
inputs from the VAST mount or a public URL and uploads them to the workspace storage on S3 before the job starts
([`common/BEAKER.md`](common/BEAKER.md)). [Section 4](#4-tier-3-run-bfs-from-raw-data) gives the common steps.

## 3. Every display item, three tiers

Tier-1 times are wall times of one build on the workstation (2026-11-16, CPU). The tier-2 runs most guides record
read the workstation copies of the same files. On 2026-11-16 a first set was run against the VAST mount itself;
[section 7](#7-current-verification-records) says which passed.

| Item | Guide | Tier 1: committed tables (CPU) | Tier 2: processed outputs on VAST | Tier 3: full reprocessing |
|---|---|---|---|---|
| Figure 1 | [fig1_platform](fig1_platform/README.md) | `bfs-figures figure-1`, 59 s | **No stager for panels B and C** (restoration volumes, meshes, phenotypes). Use the guide's CPU scripts `verification/tier2/t2_reextract.py`, `t2_meshes.py` and `t2_classifier_replay.py` on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/single_tp_3500008568_20260501_25_5` (panel B), `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640` (panel C) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/{CAAX_FineTuning,Tom20_str,bfs_3.14t_ProcessingTest,single_tp_3500008568_20260501_25_5}`. Panel C tracking: the `figure_5` stager (Figure 5 row). Panel D (the October 22 run): S10's row | Beaker routes `fig1_panel_b`, `fig1c_segment`, `fig1c_classify` and `tableS3_cases`; ND2s from S3. Main cannot reproduce the published panel C phenotypes (#893) |
| Figure 2 | [fig2_h2b](fig2_h2b/README.md) | `bfs-figures figure-2`, 17 s | In `$FIGREPO` at `FIGREPO_COMMIT`: `uv run python scripts/rebuild_from_vast.py` (`--list` names its nine tables and VAST sources) covers no Figure 2 table: `data/figure2_matched` and `data/figure2_reference_options_2026-09-23` come from the BFS runs (tier 3); the archived `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2` feeds its `boundary_alignment` (S3, S5) and `figure4_overlays` (Figure 4, S6) tables. Then `uv run python scripts/rebuild.py`. The `figure_2` stager needs 16 segment projects and 1 preprocess project per cohort with a `handoff.csv`; the archived masks are in the job runner's layout, so no stager run from VAST exists yet. `regen_main/fig2/republish/assemble.sh` is the historical record of the first assembly (it needs the earlier private figures repository at `958e372`), not a route | `bfs batch` or Beaker: `fig2_F2L_pre`, `fig2_cpsam_raw`, `fig2_rep_H_sam`, `fig2_rep_L_sam`, `fig2_rep_dino`; checkpoints from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/` |
| Figure 3 | [fig3_caax](fig3_caax/README.md) | `bfs-figures figure-3`, 20 s | In `$FIGREPO` at `FIGREPO_COMMIT`: `uv run python scripts/rebuild_from_vast.py` covers no Figure 3 table: `data/figure3_matched_review` and `data/figure3_reference_options_2026-09-23` come from the BFS runs (tier 3); the archived `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3` feeds its `boundary_alignment` and `figure4_overlays` tables, as for Figure 2. Then `uv run python scripts/rebuild.py`. The section re-extraction `verification/sections/reextract.py` (CPU) reads `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning` and `…/inputs/Project_3.13_single tp_3.15%_488_40.7%_640`. Stager `figure_3`: as Figure 2. `regen/jobs/fig2_4/v5/fig3/assemble.sh` is the historical record of the first assembly (it needs the earlier private figures repository at `958e372`), not a route | `fig3_F3L_pre`, `fig3_cpsam_raw`, `fig3_rep_H`, `fig3_rep_L_cpsam`, `fig3_rep_L_dino`. `fig3_F3L_pre` and both `fig3_rep_L_cpsam` attempts failed |
| Figure 4 | [fig4_ablation](fig4_ablation/README.md) | `bfs-figures figure-4`, 18 s | In `$FIGREPO` at `FIGREPO_COMMIT`: `uv run python scripts/rebuild_from_vast.py --only figure4_overlays` re-derives `data/figure4_overlays` (Figure 4 and S6) from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{fig2,fig3}`; `data/figure4_ablation_2026-09-23` is not covered (tier 3). Then `uv run python scripts/rebuild.py`. `verification/rescore.py` and `verification/tier1/restage_overlays.sh` (CPU) check the earlier data. Stager `figure_4` (32 segment and 4 preprocess projects): as Figure 2. `regen/jobs/fig2_4/v5/fig4/bin/build_figures.sh` is the historical record of the first assembly (it needs the earlier private figures repository at `958e372`), not a route | `fig4_F3L_cpsam_br_atten`, `fig4_rep_F2`, `fig4_rep_F3_dino`, `fig4_rep_F3_sam_br`, `fig4_rep_F3_sam_atten` |
| Figure 5 | [fig5_lattice](fig5_lattice/README.md) | `bfs-figures figure-5`, 15 s | Rescore `verification/pr8/rescore.sh` (CPU, about 1 min). The `figure_5` stager on the main `1f79d49aa` run: records and `handoff.csv` in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5`; its masks and tracks are byte-identical in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3`. Figures #30 staged this run from the workstation copy (page unchanged). Track-only rerun from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed` and the published masks (GPU or CPU) | From the stitched series on VAST: `fig5_lattice/from_stitched/make_project.py --input tiff` (the 200 stitched OME-TIFFs, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata`) or `--input zarr` (the OME-Zarr store BFS wrote from them, `.../inputs/BFS_fig5_omezarr_20261117/`), then `bfs batch --stages preprocess,segment,track` (both run on `51c3a5e59`, bit-identical), the GUI Pipeline page, or Beaker (planned, not run: 770 GB upload). A subset is not the same run (the z-attenuation model is fitted over all 200 timepoints) |
| Figure 6 | [fig6_liberali](fig6_liberali/README.md) | `bfs-figures figure-6`, 18 s (checks the frozen snapshot's `receipt.json`, then draws) | **No stager path for v23**: the `figure_6` stager needs the run records `run/run_arm.sh` has written since 2026-11-12, and the v23 arms predate them. Use the guide's figure pipeline `figure_pipeline/run_all.py` (CPU, about 30 min) on the four arms in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen_main_lag1` (masks also in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s11`), then `stage_snapshot.py` | Raw OME-Zarr `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/W1-P11` (not public). `run/run_arm.sh` (headless) or Beaker `fig6_window`, `fig6_ft_dn`, `fig6_ft_raw`, `fig6_hoct`. These routes reproduce the 2026-10-31 rerun, not v23 (no `track_reclaim_lag_frames`) |
| Figure 7 | [fig7_mitotic](fig7_mitotic/README.md) | `bfs-figures figure-7`, 4.5 min (all 18 data versions) | Steps 4–5 of the guide (`verification/tier2/classifiers.sh`, CPU, 25–40 min) from the four feature tables in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/regen_run_outputs/classifier annotations_8816_nikon_mitotic/features` and the annotations in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic`; or the `figure_7` stager (`--extra membrane-review`) | Features on GPU with `verification/run_features_8816.py` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/inputs/{Labelfree_8816_3D_BoundingBox,bfs_projects}`; Beaker `fig7_feat_raw`, `_br`, `_zatt`, `_den` (all collected by 2026-11-16). Preprocessing and segmentation from the 379 ND2s were never scripted |
| Figure S1 | [supp_s1_labelfree](supp_s1_labelfree/README.md) | `bfs-figures supp-figure-1`, 26 s | `verification/s1_restage.py` (CPU, 18 npz) and the `supp_figure_1` stager, from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1` (complete rerun, with the Nellie label), `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1` (the `1f79d49aa` rerun; files equal elsewhere on VAST are not repeated) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` (the published panels' sources) | `bfs batch` or Beaker `s1_run1`, `s1_run3`, `s1_segment`, `s1_megaseg`; ND2 and black reference from S3 |
| Figure S2 | [fig2_h2b](fig2_h2b/README.md#figure-s2-nuclear-segmentation-montage) | `bfs-figures supp-figure-2`, 36 s | `verification/s2/restage.py` (CPU) on the Figure 2 masks; stager `figure_2` | as Figure 2 |
| Figure S3 | [fig2_h2b](fig2_h2b/README.md#figure-s3-image-edge-validation-of-nuclear-boundaries) | `bfs-figures supp-figure-3`, 15 s | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only boundary_alignment` re-derives `data/boundary_alignment_2026-10-15` (its `figure2/` tables are S3's) from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{s3s5,fig2,fig3}` and compares it with the committed copy. CPU re-reduction `verification/s3/rereduce.py` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5`. The edge metric itself needs a GPU (`supp_figure_5` stager) | `fig2_rep_dino` runs the 16 edge-metric jobs (and `s3_f2h05_h200` the two F2-H-S05 items); the CPU half is in `fig3_rep_s5`'s post step, which exited 1 |
| Figure S4 | [fig3_caax](fig3_caax/README.md#figure-3ef-enlarged-companion-and-figure-s4) | `bfs-figures supp-figure-4`, 94 s | `verification/sections/reextract.py` (CPU) for the 6 alternative-model npz; stager `figure_3` | as Figure 3 |
| Figure S5 | [supp_s5_cell_boundary](supp_s5_cell_boundary/README.md) | `bfs-figures supp-figure-5`, 26 s | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only boundary_alignment perimeter_human` re-derives `data/boundary_alignment_2026-10-15` (its `figure3/` tables) and `data/perimeter_human_2026-10-23` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{s3s5,s5_perimeter,fig2,fig3}` and compares them with the committed copies. **No stager input from BFS**: BFS writes no pre-harmonization cell mask, which the `supp_figure_5` stager needs. Use the guide's CPU reductions `verification/tier2_population.py`, `tier2_replay.py` and `tier2_membrane_cnr.sh` on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{s3s5,s5_perimeter}` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_{review,round2}_20261023` | GPU edge metrics: Beaker `fig3_rep_s5`, and `s5_s18_h200` for the three F3-L-S18 items (both collected; `fig3_rep_s5`'s post step exited 1, and `s5_s18_h200` is only in the queue session's tree) |
| Figure S6 | [fig4_ablation](fig4_ablation/README.md) | `bfs-figures supp-figure-6`, 19 s | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only figure4_overlays` (as Figure 4); `verification/tier1/restage_overlays.sh` (CPU); stager `figure_4` | as Figure 4 |
| Figure S7 | [ctc](ctc/README.md) | `bfs-figures supp-figure-7`, 14 s | `verification/s7/tier2_checks.sh` (CPU, about 3 min) and the `supp_figure_7` stager on the main `1f79d49aa` harness run `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7` (with `handoff.csv`). Its CTC image and mask hard links were not copied: they are the public CTC data. Figures #30 staged this run from the workstation copy, and #33 made the stager write the dataset the figure reads | Harness `ctc/run_bfs.sh ctc` (CPU by design) on the public CTC data; Beaker `s7_ctc`. All 38 sequences are needed |
| Figure S8 | [performance](performance/README.md) | `bfs-figures supp-figure-8`, 32 s | `verification/run_all.sh` (CPU) and the `supp_figure_8` stager from the harness records `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/BFS_tracking_figure/{scaling2,segscale,segooc,fresh_2026-10-22}` (full trees in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/`) | The benchmark harnesses (no `bfs batch` route). By the user's decision of 2026-11-12, the spot checks stand and the archived runs are the record |
| Figure S9 | [performance](performance/README.md) | `bfs-figures supp-figure-9`, 19 s | as S8 (`supp_figure_8` stages S8 and S9) | as S8; the 1.06-Tvox H200 point is the record |
| Figure S10 | [performance](performance/README.md) | `bfs-figures supp-figure-10`, 8 s | **No usable stager input**: `supp_figure_10` needs the S10 C arms, which have no run on main, and the Beaker deliveries have no `handoff.csv`. The October benchmark the published S10 and Figure 1D read is archived with its own comparison script, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022/compare_s10.py` (it writes `results/` and `COMPARISONS.md` beside itself, so run it on a local copy; not run from VAST yet), with the S10 C rerun in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s10`. `verification/rederive_s10.py` (CPU) re-derives only the historical August table (`data/performance/results_august_2026.csv`) from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` (archived 2026-11-17); on the October folder it stops (no `logs/`) | `scripts/benchmark_performance.py` sweep in BFS (GPU); Beaker `s10a_F`, `s10ab_sweep`, `s10c_denoise`, `s10c_segment` |
| Figure S11 | [README](README.md#figure-index) (no guide) | `bfs-figures supp-figure-11`, 11 s | **None**: screenshots of one recorded assistant session; no BFS processing and no measurement | A new session is a new recording, not a reproduction (BFS `4b66ae47c`, Playwright with Chromium 148) |
| Figure S12 | [supp_s12_s14](supp_s12_s14/README.md#figure-s12-the-data-viewer) | `bfs-figures supp-figure-12`, 8 s | **No stager**. Re-capture the screenshots: `scripts/build_data_viewer_project.py`, then `scripts/capture_data_viewer.py` (BFS `1f79d49aa`, Playwright), from the tracks committed in the figures repository | The tracks are Figure 5's run (Figure 5, tier 3) |
| Figure S13 | [supp_s12_s14](supp_s12_s14/README.md#figure-s13-depth-attenuation-fits) | `bfs-figures supp-figure-13`, 10 s | Panels A and B only: scene S21's saved fit `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/single_tp_3500008568_20260501_25_5/preprocessed/BROffsetCorrected_AttenuationCorrected_Crop/3500008568_20260501_25_5_S21/QC_Diagnostics/z_fit_params.csv`. The other 49 scenes' `z_fit_params.csv` are not on VAST, so C and D stay on the committed `data/workstation_audit/attenuation_fits.csv` | Preprocessing of both Nikon acquisitions from the ND2s (Figure 2 and 3 preprocessing routes) writes a new `z_fit_params.csv` per scene |
| Figure S14 | [supp_s12_s14](supp_s12_s14/README.md#figure-s14-capacity-at-a-glance) | `bfs-figures supp-figure-14`, 6 s | as S8 and S9 (it reads the same scaling datasets) | as S8 and S9 |
| Table S1 | [tables](tables/README.md) | `bfs-figures build-supp-tables`, 1 s (all five tables) | rebuilt by `rebuild_from_run.py` when it rebuilds Figures 2 and 3 | from Figures 2 and 3 |
| Table S2 | [tables](tables/README.md) | as Table S1 | from Figures 2–4 | from Figures 2–4 |
| Table S3 | [tables](tables/README.md) | as Table S1 | `verification/s3_rescore.sh` (CPU); the rejoin-fix row through the `figure_5` stager (Figure 5 row) | from Figure 5 |
| Table S4 | [performance](performance/README.md) | as Table S1 | from S8–S10 | from S8–S10 |
| Table S5 | [tables](tables/README.md#table-s5-capabilities) | as Table S1 | **None: a curated table.** Its source, `data/table_s5/capabilities.csv`, is committed in the figures repository and transcribed from the manuscript | none |
| Graphical abstract | [graphical_abstract](graphical_abstract/README.md) | `bfs-figures graphical-abstract`, 3 s | Re-cut the nine tiles from the four renders: `BFS_ABSTRACT_RENDERS=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/bfs_movies bfs-figures extract-abstract-tiles` (needs `ffmpeg`) | The renders were made from BFS outputs by scripts that are recorded nowhere |
| Video S1 | [README](README.md#figure-index) (no guide) | the committed file `data/assistant_screenshots_2026-10-27/video_s1.mp4` (no build step) | none | as S11 |

Three companions are built as well, though they are not display items of the paper: the Figure 3E/F montage
(`bfs-figures figure-3-montage`, 28 s), the Figure 4G/H montage (`figure-4-montage`, 18 s) and the membrane
perimeter review (`membrane-perimeter-review`, 15 s; tier 2 as S5, with **no stager** for the human comparison).

## 4. Tier 3: run BFS from raw data

### The raw files

Two tables, kept in agreement by [`common/check_manifests.py`](common/check_manifests.py):

- [`public_data_manifest.csv`](public_data_manifest.csv) is the **authoritative list of raw sources**: 741 raw-source rows (and 125 figure-asset rows, role `figure_asset`, on VAST; 78 of them also public),
  one per object, keyed by `source_id`, each with its public URL, size, S3 ETag and version id, the display items it
  serves and its public status (711 on the public Allen Cell S3 bucket, 23 at external public sites, 7 not public).
  An S3 `public_url` ending in `/` is a folder (an OME-Zarr store, a folder of TIFFs). It is a byte copy of the manifest published on the archive; its README,
  [`public_data_manifest_README.md`](public_data_manifest_README.md), explains the columns, how every URL was checked
  (anonymous HEAD, 2026-11-17), the sources not yet public and which source serves which display item.
- [`raw_data_manifest.csv`](raw_data_manifest.csv) says **how each display item uses those sources**: 543 rows, one
  per display item, raw source and route, each naming one `source_id`. Its `public_url`, `size_bytes`,
  `public_url_check` and `sha256` are those of the source. The Figure 7 plate is one row per ND2 (379, plus the
  black reference).

`raw_data_manifest.csv` columns:

| Column | Meaning |
|---|---|
| `source_id` | the row of `public_data_manifest.csv` this file is |
| `figure`, `panels`, `dataset_code` | where the file is used: a display item as the manuscript numbers it, or one of three companion pages (the Figure 3E/F and 4G/H montages and the membrane perimeter review). `dataset_code` is the guides' cohort code, e.g. `F2-L` = Figure 2 low irradiance |
| `role` | `raw_acquisition`, `black_reference` or `public_benchmark` |
| `in_figure` | Figure 7 only: `yes` for the 263 scenes that enter the figure, `no` for the 116 that were never segmented (the public manifest's `(plate container only)`) |
| `raw_file_name`, `scenes_used`, `timepoints_used`, `channels_used` | the file and the part of it the item uses |
| `public_url`, `public_url_check` | the source's public download and its HEAD result; empty when the source is not public yet |
| `other_location` | where a source with no public copy is held, or a second location |
| `size_bytes`, `sha256` | the source's size, and its sha256 where one was recorded |
| `black_reference_file` | the black reference that file was processed with |
| `params_csv`, `filelist` | the pinned parameter CSV(s) and file list(s) to give `bfs batch` or the GUI, repo-relative |
| `bfs_stages` | the BFS stages (and any non-BFS step) between this file and the item |
| `guide`, `datasets_csv_id` | the guide section, and the matching row of [`datasets.csv`](datasets.csv) |

```bash
python3 -I reproducibility/common/check_manifests.py --vast   # the two tables agree; --vast also compares with the archive copy
```

It exits 1 on any disagreement: an unknown `source_id`, a URL, size or hash that differs, a display item the source
does not list, or a raw source the public manifest names for a display item with no row here. One error in the
published manifest is printed as a known gap: it does not list `nikon_3500008161_20251118_hi` for Table S4, which
carries that file's S9 segmentation rows.

[`fetch_raw.py`](fetch_raw.py) (standard library only) reads both tables. `--figure` takes a display item as the
manuscript names it and selects the sources whose `used_by_figures` names it; `--source` takes a `source_id`, `--role`
a role token (`raw_acquisition`, `black_reference`, `external_public_dataset`, `ground_truth_annotation`,
`training_data`, `evaluation_data`, `recipe_example`), `--file` a file name:

```bash
R=reproducibility
python3 -I $R/fetch_raw.py list --figure "Figure 2"                      # the sources Figure 2 needs, sizes, URLs
python3 -I $R/fetch_raw.py list --role ground_truth_annotation           # the annotation sets and their status
python3 -I $R/fetch_raw.py check --figure "Figure 7" --in-figure          # HEAD every URL, compare sizes
python3 -I $R/fetch_raw.py download /data/bfs_raw --file 3500008568_20260501_25_5.nd2   # + its black reference
python3 -I $R/fetch_raw.py download /data/bfs_raw --source br_nikon1_20251119
# A file list with only the rows you want, every \\allen path rewritten to its public URL (BFS reads it directly)
# or, with --local, to the folder you downloaded into:
python3 -I $R/fetch_raw.py filelist $R/fig2_h2b/paper_params/file_lists/F2-L_file_list_20260624_163324.csv \
    my_list.csv --scenes 21 --local /data/bfs_raw
python3 -I $R/fetch_raw.py filelist $R/fig7_mitotic/paper_params/file_lists/file_list_20260808_213231.csv \
    one_well.csv --file 3500008816_20260624_B2_2.nd2
```

`download` prints the total before it starts. Use that is only `(indirect)` (the label-free training plates behind
Figure 1, S1 and S10) is left out unless `--indirect` is given, and `--in-figure` leaves out Figure 7's 116
never-segmented scenes.

**Deposited 2026-12-09.** Every ND2, CZI and black reference is in the public release, and the CTC benchmarks are
public at celltrackingchallenge.net. The raw inputs that had no public copy before are public too, each as one
folder or file of the release (`public_status` `public_s3`):

- `lls_3500008842_stitched_tp100_299`, the Figure 5 lattice series (200 stitched OME-TIFFs, 770 GB), also used by
  Table S3, Figure 1C tracking, S9, S11, S12, S14, Video S1 and the graphical abstract, and
  `lls_3500008842_stitched_tp100_299_omezarr`, the same 200 frames as one OME-Zarr store (804 GB, 95,205 objects).
  Their parents are public as well: the 1,600 tile CZIs (raw and deskewed) and the concatenated CZI
  (`lls_3500008842_*`, about 3 TB; `fetch_raw.py --figure "Figure 5"` selects them). The stitcher is not identified
  in the records, so the stitched files cannot be remade from the CZIs here;
- `liberali_w1p11_roi00_fused_omezarr`, the Figure 6 / S10 C Liberali OME-Zarr (8,246 objects, 32 GB), deposited
  with the agreement of the Liberali laboratory, which owns it;
- `calib_argolight_slpm115_nikon1_20250923`, the power-meter export behind the irradiance values of Figures 2 to 4
  and Table S1;
- `rec_s11_video_s1_screen_recording` and `rec_s12_data_viewer_screenshots`, the screen captures behind S11, Video S1
  and S12;
- the annotations and reference labels of Figures 2 to 7 (`ann_*`, `labels_*`; the README lists them).

`fetch_raw.py download DIR --source <id>` fetches a folder source into `DIR/<folder name>/`, skipping objects already
complete there; for the two OME-Zarr stores `aws s3 sync --no-sign-request <public_url as s3://> DIR/<name>` is faster.
Seven sources stay unpublished: three annotation sets that are spread over several release folders
(`ann_s5_membrane_perimeter_rounds`, `ref_fig2_fig3_restored_cpdino`, `syn_tracking_ladder_50k_1m`; their files are
in the release) and four annotation sets the release does not hold
([README](public_data_manifest_README.md#sources-not-yet-public-not_public_yet)).

The black-reference path the S1 run originally named was not found later; its row maps to the public copy
`br_nikon0_20260622`, which is taken to be the same file.

### Three routes, one CSV and one file list

Every route takes the same two inputs: a parameter CSV and a file list (the manifest's `params_csv` and `filelist`,
or a cut made with `fetch_raw.py filelist`). The worked example is the Figure 2 low-irradiance preprocessing
(F2-L, also Figure 1B) on one scene. Replace the CSV, list and stages with the row of the item you want. Each
guide's "Run it yourself" section lists the exact CSVs, any `set_params.py` / `four_columns.py` conversion and the
stages for its item.

```bash
cd <BFS checkout>                                   # this branch, or a BFS main checkout for a run on main
python -c "import bfs2; print(bfs2.__file__)"       # must point inside this checkout
R=<this branch's checkout>/reproducibility          # $PWD/reproducibility when you are on this branch
G=$R/fig2_h2b; T=$G/verification/run_it_yourself; PP=$G/paper_params
P=<new project folder>; mkdir -p "$P/configs" "$P/paths_csv"
python3 -I $R/fetch_raw.py filelist $PP/file_lists/F2-L_file_list_20260624_163324.csv \
    "$P/paths_csv/file_list.csv" --scenes 21              # drop --scenes for all 25 scenes
python3 -I $T/set_params.py $PP/preprocessing/F2-L_all_stages_run_20260624_163345.csv \
    "$P/configs/processing_parameters.csv" project_root="$P" cp3_python=<Cellpose 3 env python>
```

Preprocessing needs a GPU and the `bfs2-cp3` environment for the Cellpose 3 denoise. On main, the original F2-L pin
gains #900's z-attenuation rows, so its z-attenuation can differ from the published stacks. For the published
z-attenuation on main use `reproducibility/regen_main/preprocessing/pins/F2-L_main.csv`
([Figure 2 guide](fig2_h2b/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)). That pin also runs the denoise
eager, without TensorRT, which is an open author decision. Segmentation pins are two-column CSVs that `bfs batch`
refuses. Convert them with `$T/four_columns.py` as the item's guide shows.

**GUI.**

1. `streamlit run BFS.py` from the checkout, or start an installed build.
2. Sidebar **Change project**: set **Project Root** to `$P`, then press **Create Project Dir**.
3. Sidebar **Parameters**: drop `$P/configs/processing_parameters.csv` on **Import Parameters CSV**.
4. **Load Data**: set Input Mode to **CSV File of Paths**, upload `$P/paths_csv/file_list.csv`, then press **Save & Mark Complete**.
5. Either run the stage pages or use the Pipeline page:
   - **Stage pages.** On **Preprocessing**, untick **Skip if exists** and press **Save & Run Preprocessing**. For a
     segmentation pin, use **Segment** and set **Segmentation Input Source** as the guide says.
   - **Pipeline page.** Tick the stages, tick **Force Rerun All**, then press **Save & Run Pipeline**.

**Headless (`bfs batch`).**

```bash
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" "$P/paths_csv/file_list.csv" \
    --stages preprocess --output-dir "$P"
# -> $P/preprocessed/<stage folders>/<scene>/...
```

**Beaker (AI Hub cluster, image of the latest BFS release).** The cluster cannot read the public S3 URLs (HTTP 403),
so `--upload-url` streams each file from your machine into the workspace storage, and `--upload` does the same for
a file on the VAST mount. Prerequisites (account, `aws` profile) are in [`common/BEAKER.md`](common/BEAKER.md#what-you-need).

```bash
B="python $R/common/beaker_run.py"        # a Python with beaker-py ($BFS_REPRO_ENV_BASE)
python3 -I $R/fetch_raw.py list --file 3500008568_20260501_25_5.nd2 --file br_20260428.nd2   # the two URLs
$B plan <stage>/f2l_s21 --run f2l_s21 --stages preprocess \
    --params "$P/configs/processing_parameters.csv" --filelist "$P/paths_csv/file_list.csv" \
    --upload-url <ND2 URL> --upload-url <black reference URL> --dest local    # dry run: read the plan
$B go <stage>/f2l_s21                     # upload, submit, wait, deliver to --dest, verify, clean the workspace
```

To repeat a paper run exactly, use its queue route rather than a hand plan: `python $R/regen/regen.py list`, then
`run --only <route>`. The routes are in [`regen/routes/`](regen/README.md), one `.md` per group.

### Which routes each display item has

The GUI and headless columns name the guide section with the CSVs and steps. Each guide's "Run it yourself" table
(written 2026-10-31) says which of them were run. Where its Beaker column says "not available (no `bfs batch`
step)", the regen routes have run the same harness on Beaker since 2026-11-08. Every route reads its inputs from the
VAST mount or a public URL. Routes without an `image:` take the latest release's image, which
`python $R/common/beaker_run.py image` must upload once per release ([`common/BEAKER.md`](common/BEAKER.md)).

| Item | GUI | Headless | Beaker routes | No route, and why |
|---|---|---|---|---|
| Figure 1 B, C | [pins and pages](fig1_platform/README.md#run-it-yourself-gui-and-headless) | `bfs batch` with the same pins | `fig1_panel_b`, `fig1c_segment`, `fig1c_classify`; C tracking: `tableS3_cases` | Main does not reproduce the published C phenotypes (#893). D is S10's run |
| Figures 2, S2, S3 | [preprocessing pins](fig2_h2b/README.md#run-it-yourself-gui-and-headless) | `bfs batch`; segmentation pins through `four_columns.py` | `fig2_F2L_pre`, `fig2_cpsam_raw`, `fig2_rep_H_sam`, `fig2_rep_L_sam`, `fig2_rep_dino`, `s3_f2h05_h200` (H200) | The published masks came from a job runner; the `fig2_rep_*` routes run that runner's harness |
| Figures 3, S4, S5, the perimeter review, the graphical abstract's masks | [Figure 3](fig3_caax/README.md#run-it-yourself-gui-and-headless) | as Figure 2 | `fig3_F3L_pre`, `fig3_cpsam_raw`, `fig3_rep_H`, `fig3_rep_L_cpsam`, `fig3_rep_L_cpsam_v2`, `fig3_rep_L_dino`, `fig3_rep_s5`, `s5_s18_h200` (H200; runs the S3/S5 post) | S5's edge metrics and the human perimeter points are scripts and a napari viewer outside BFS ([S5 guide](supp_s5_cell_boundary/README.md#run-it-yourself-gui-and-headless)) |
| Figures 4, S6, Tables S1, S2 | [Figure 4](fig4_ablation/README.md#run-it-yourself-gui-and-headless) | as Figure 2 | `fig4_F3L_cpsam_br_atten`, `fig4_rep_F2`, `fig4_rep_F3_dino`, `fig4_rep_F3_sam_br`, `fig4_rep_F3_sam_atten` (posts `fig4`, `final`) | |
| Figure 5, Table S3 | [Track page; from the stitched series, the Pipeline page](fig5_lattice/README.md#from-the-stitched-series-on-vast-ome-tiff-folder-or-ome-zarr-store) | `bfs batch --stages track`; from the stitched series `--stages preprocess,segment,track` (`from_stitched/make_project.py`, TIFF or Zarr) | `tableS3_cases`, `tableS3_rejoin_fix`; from the stitched series a hand plan (planned, not run: 770 GB upload) | The published masks' rule E step is a script; the older Table S3 rows stay on their archived runs |
| Figure 6 | [Step 2](fig6_liberali/README.md#step-2-run-bfs-headless-or-gui-identical-outputs) | `run/run_arm.sh` | `fig6_window`, `fig6_ft_dn`, `fig6_ft_raw`, `fig6_hoct` | The routes repeat the 2026-10-31 rerun, not v23 (no `track_reclaim_lag_frames`) |
| Figure 7 | [Features page](fig7_mitotic/README.md#3-features) | the driver `verification/run_features_8816.py`; **no `bfs batch` route**: the batch engine measures only the mask folder's stage | `fig7_feat_raw`, `fig7_feat_br`, `fig7_feat_zatt`, `fig7_feat_den` (image `-cpfix`) | Preprocessing and segmentation of the 379 ND2s were never scripted |
| Figure S1 | [S1 guide](supp_s1_labelfree/README.md#run-it-yourself-gui-and-headless) | `bfs batch` | `s1_run1`, `s1_run3`, `s1_segment`, `s1_megaseg` | MegaSeg runs through a figures-repo script, not a BFS page |
| Figure S7 | none: no CTC mode in the app ([why](ctc/README.md#no-gui-path)) | the harness `ctc/run_bfs.sh` (CPU) | `s7_ctc` (`--var DATA_ROOT=<public CTC data>`) | |
| Figures S8, S9, S14 | none | the benchmark harnesses ([performance guide](performance/README.md#run-it-yourself-gui-and-headless)) | none | By the user's decision of 2026-11-12 the archived runs are the record; S8's generated 1 Tvox and synthetic inputs were deleted |
| Figure S10, Table S4 | [the pinned CSVs](performance/README.md#run-it-yourself-gui-and-headless) | `scripts/benchmark_performance.py` | `s10a_F`, `s10ab_sweep`, `s10c_denoise`, `s10c_segment` | |
| Figure S12 | the Data Viewer, captured by `scripts/capture_data_viewer.py` (figures repository) | | | The tracks are Figure 5's run |
| Figure S13 | the F2-H and F2-L preprocessing ([Figure 2](fig2_h2b/README.md#run-it-yourself-gui-and-headless)): each scene writes `z_fit_params.csv` | `bfs batch`, as Figure 2 | `fig2_F2L_pre`, `fig1_panel_b` (low irradiance only) | F2-H's preprocessing has no Beaker route. 49 of the 50 scenes' saved fits are not on VAST |
| Figure S11, Video S1, Table S5, the graphical abstract's renders | | | | Recordings, a curated table and renders made by unrecorded scripts: no BFS run makes them |

### Running one file or a subset

- **Scenes of a multi-scene ND2** (Figures 1–4, S2–S6). Use `fetch_raw.py filelist --scenes 0,8`. `bfs batch` and
  the GUI process only the rows the list keeps. Preprocessing and segmentation work per scene. The guides have not
  tested whether a one-scene run matches the same scene of the 25-scene run.
- **One ND2 of a plate** (Figure 7). Use `fetch_raw.py filelist --file <name>.nd2`. The old `select_scenes.py`
  cannot do this, because every Figure 7 row has scene index 0.
- **A timepoint window** (Figure 6). Use `run/prepare_project.py --frames 95-115`, or `--zarr-timepoints 95-115` on
  Beaker ([Figure 6 guide](fig6_liberali/README.md)).
- **Where a subset cannot be used.** Figure 5's z-attenuation time model is fitted over all 200 timepoints, so a
  window is not the same run ([Figure 5 guide](fig5_lattice/README.md)).
- **A subset runs BFS but does not rebuild most figures**: the figure code checks exact counts ([section 5](#5-what-stops-a-figure-going-all-the-way-today)).

## 5. What stops a figure going all the way today

These are the open items on 2026-11-16. Each needs a decision or new code.

1. **Most stagers have not been fed by a plain BFS run.** Figures PR #29 added a stager per figure, and its combined
   check rebuilt the published figures from the real outputs laid out as BFS projects. Only Figure 5 / Table S3
   and S7 (figures #30, with #33 for S7) have been staged from a run on BFS main. The remaining gaps:
   - S5 needs pre-harmonization cell masks, which BFS does not write;
   - the perimeter review's human comparison is not staged;
   - the S10 stager needs the S10 C arms, which have no run on main;
   - Figure 1's restoration volumes and Nikon panels have no stager;
   - the Figure 6 v23 arms lack the run records the `figure_6` stager reads.
2. **`bfs batch` and GUI outputs have not yet fed the Figures 2–4 stagers.** They read plain projects (Figures 2 and
   3: 16 segment projects and one preprocess project per cohort; Figure 4: 32 and 4). Until someone runs them on a
   `bfs batch` run, these figures rebuild from the job-runner chain, which starts from the archived preprocessed
   stacks.
3. **Figure code refuses partial data.** It requires exact counts: 400, 400 and 800 rows for Figures 2–4, 38
   sequences for S7, T1–T600 for Figure 6, and all annotated scenes for Figure 7. A subset can be rebuilt only if
   those checks accept "published for the rest". `rebuild_from_run.py` already keeps unstaged files as published.
4. **Inputs that were on VAST only are public since 2026-12-09:** the Liberali OME-Zarr (Figure 6, S10C), the six
   fine-tuned Figure 2/3 checkpoints, the Figure 6 project and its gold annotation, the S1 Nellie labels, the Figure 7
   annotations and the lattice series (Figure 5, Table S3, S9) are in the release at `s3://allencell/aics/bfs2_segmentation_tracking_datasets/`, at
   their archive paths (`BFS_paper_2026/<path>` on VAST is `<path>` there).
5. **Some figures start from intermediates:**
   - Figure 7's preprocessing and segmentation from the ND2s were never scripted;
   - S10 A/B starts from a label-free crop of unrecorded origin;
   - S9 starts from preprocessed crops;
   - the plotted Figure 5 arm starts from 2.37.2 masks;
   - the graphical abstract's four renders have no recorded scripts.
6. **Decisions open:**
   - whether reruns of the paper's preprocessing keep the published eager denoise (the `*_main.csv` pins) or use
     TensorRT (the 2026-11-09 rule);
   - whether S1's label-free output must be bitwise repeatable, which needs the TensorRT engines kept with the run;
   - how to reproduce Figure 1C's phenotypes on main after #893 (a pre-#893 BFS or a retrained classifier);
   - whether this folder's internal share and S3 paths may go to the public AllenCell mirror when PR #841 merges.
7. **Tier 2 from the VAST mount is only partly checked** ([section 7](#7-current-verification-records)). The
   figures repository's run-folder route (`stage_from_run.py`, `rebuild_from_run.py`) cannot yet be followed from
   VAST for any figure: no delivered run has a `handoff.csv`, and the three run folders that do are incomplete
   (`tier2_from_vast.out`, part A). Several of this folder's CPU checks still read the September F: folders that
   were not archived, or the earlier figures repository's file layout (open issues of PR #841).

The guides record the full evidence under "Open issues", "Gaps" and their status sections.

## 6. Records moved to VAST

The recorded outputs of the guides' checks (`*.out`, `*.log`, `*.diff`), the drive listings of
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/filelists/`, the clean-shell re-run logs of `verification_all/` and the past runner scripts
of `regen_main/` were moved out of git on 2026-11-16. They are at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/`, at the same paths they had
in this repository at commit `4074fbfcf` (`…/reproducibility/fig2_h2b/verification/…` and so on), with a
`SHA256SUMS` and a `README.md`. The guides cite them by that VAST path. Records that kept scripts still read (the
comparison baselines, pins, manifests and expected-hash files) stayed in git.

## 7. Current verification records

The records of the checks run against the clean figures repository and the VAST archive on 2026-11-16 and 2026-11-17
are in [`verification_2026-11-16/`](verification_2026-11-16/). The figures repository was regenerated on 2026-11-17
(new root and build commits; among the published PDF, AI, TIF, PNG and CSV files only the PDF Creator string of
`supp_figure_8_page1.pdf` and `supp_figure_9.pdf`/`.ai` changed, and the SVGs and `supplementary_tables.xlsx` became
byte-reproducible). `guide_tier1_scripts.out` and the performance bundle's tier-1 and re-export records were re-made at
the new `FIGREPO_COMMIT`; the other records that use the figures repository were taken at the build commit it
replaced, which each record names. They replace, as the current records, the 2026-10-27
clean-shell passes of [`verification_all/`](verification_all/SUMMARY.md), which ran against the earlier figures
repository and the workstation drives.

| Record | What it shows |
|---|---|
| [`tier1_fresh_clone.out`](verification_2026-11-16/tier1_fresh_clone.out) | 2026-11-16, at the previous build commit: a fresh clone of AllenCell/bfs2-paper-figures, every workstation drive and VAST blocked: the README rebuild (836 s) gives every PDF, AI, TIF, PNG, CSV and MD byte-identical, SVGs equal after normalisation and the XLSX cell-identical; ruff, pytest (513 passed, 4 skipped), the layout and spec checks, the provenance table and `verify_crm_reproduction.py` pass; so does each CI job |
| [`guide_tier1_scripts.out`](verification_2026-11-16/guide_tier1_scripts.out) | 2026-11-17, at `FIGREPO_COMMIT`: every guide's tier-1 script against a fresh clone, all exit 0, every rebuilt PDF, AI, TIF, CSV, SVG and XLSX byte-identical (Figure 7: 19/19 data versions; Figure 4: 3/3 against its expected set); the performance bundle; then `scripts/rebuild.py` in the same clone (all 176 files under `figures/` rewritten byte-identical) and `common/figrepo_published.sha256` 146/146 OK |
| [`rebuild_from_vast_2026-11-17.out`](verification_2026-11-16/rebuild_from_vast_2026-11-17.out) | 2026-11-17, at `FIGREPO_COMMIT`: the figures repository's `scripts/rebuild_from_vast.py` in a fresh clone, reading only the VAST archive (drives blocked): all nine covered tables identical to the committed copies |
| [`tier2_from_vast.out`](verification_2026-11-16/tier2_from_vast.out) | 2026-11-16, at the previous build commit: the figures repository's tier-2 routes against the VAST mount: the run-folder route fails for every figure (A); the TRT, OOC and fresh-queue stagers and the perimeter stager (with its manifest's arguments) reproduce their committed tables, and S8, S9, S10, S14, S5, the perimeter review, the abstract and Tables S1–S5 rebuild byte-identical from them (B, C); five stagers still fail on paths the archive lacks |
| [`guide_tier2_vast.out`](verification_2026-11-16/guide_tier2_vast.out) | 2026-11-16, at the previous build commit: this folder's tier-2 CPU checks against the VAST mount: which pass (Figure 1 `t2_params.py`, S3 `inputs.py`, S7 `tier2_checks.sh`, the S8–S10 bundle's tier-1 and re-export steps) and which still fail and why |
| [`regen_plan_all.out`](verification_2026-11-16/regen_plan_all.out) | `regen.py plan-all` (dry run: nothing uploaded or submitted) of every Beaker route against the VAST mount: 35 of 39 routes plan. `tableS3_cases` lacks the unarchived lattice masks `testing/ruleE_bridgefix_merged`, `s7_ctc` needs `DATA_ROOT` (the public CTC training data), and `fig6_hoct` and `s1_megaseg` read the delivered copy of an earlier route, which a fresh state folder does not have |
| [`regen_plan_all_2026-11-17.out`](verification_2026-11-16/regen_plan_all_2026-11-17.out) | The same dry run after the third VAST pass (2026-11-17), with `vast_paths.tsv` rebuilt from `00_index`: **39 of 39 routes plan**. `tableS3_cases` reads the rule E masks from the archived T3_4 case; `s7_ctc` plans once `DATA_ROOT` names the public CTC download; `fig6_hoct` and `s1_megaseg` plan with the stand-ins their route documents give for an earlier route's delivered copy (`--var S11DN/S11RAW/S1RUN`) |
| [`workstation_path_exceptions.tsv`](verification_2026-11-16/workstation_path_exceptions.tsv) | Every line of an executable file here that still names a workstation drive path, `/home/derekt`, `derekthirstrup/bfs-paper-figures` or an earlier figures commit (822 in 244 files on 2026-11-16; 871 on 2026-11-17, after the new inventory rows of the second and third VAST passes), with the reason it stays: past-check records, comments, the dataset inventory, archived and vendored copies, resolver keys, defaults for unarchived inputs (3 since 2026-11-17: `testing/full_smooth2` of the lattice project, in two scripts, and `F:\BFS_tracking_figure`'s public CTC data; since 2026-11-25 `full_smooth2` is archived and both scripts read it from VAST, which leaves the public CTC download; S7's `tier2_checks.sh` reads `ctc_review_v2_2026-09-29` from VAST since the third pass and passes there, `verification_2026-11-16/s7_tier2_checks_2026-11-17.out`); 3 are not converted |

The performance bundle's re-baselined records are in [`performance/verification/`](performance/verification/)
(`tier1_build.out`, `tier1_compare.out` and `reexport.out` re-made on 2026-11-17 at `FIGREPO_COMMIT`; `rederive_s10.out`
and `legend_numbers.out` from 2026-11-16, and equal to that day's run).
