# Reproducing the BFS paper's display items

> **New here? Start with [QUICKSTART.md](QUICKSTART.md).** It has one table with three regeneration tiers for
> every display item (Figures 1–7, S1–S14, Tables S1–S5, the graphical abstract and Video S1), the settings, the
> VAST archive and the route from raw data. This page is the evidence index behind it.

This folder holds one guide per figure group. Each guide takes its items from raw data to the published file. A
guide has `README.md` (the steps), `EVIDENCE.md` (the check behind every claim) and `verification/` (the scripts).
The recorded outputs of those scripts, and the past runner scripts of [`regen_main/`](regen_main/README.md), are
on VAST (below). This page indexes the guides.

The three tiers, as [QUICKSTART.md](QUICKSTART.md#3-every-display-item-three-tiers) defines them:

- **Tier 1** rebuilds an item from the data tables committed in the figures repository. It needs no GPU and no
  archive.
- **Tier 2** goes from the processed BFS outputs archived on VAST (masks, tracks, feature tables, harness records)
  to those tables, with a figures-repository stager or this folder's CPU scripts.
- **Tier 3** goes from raw data through BFS runs, on a workstation GPU or on Beaker. Separate runs did this:
  - the Figure 2–4 masks on main ([`regen_main/`](regen_main/README.md));
  - Figure 6 from its raw data ([`fig6_liberali/`](fig6_liberali/README.md));
  - every other figure and table on main `df2b8ce56` (current main on 2026-10-31), as a rerun or a spot check
    ([`regen_main/MAIN_2_39_RERUNS.md`](regen_main/MAIN_2_39_RERUNS.md));
  - Figure 5, Table S3, S1 and S7 again on main `1f79d49aa` on 2026-11-11
    ([update](regen_main/MAIN_2_39_RERUNS.md#update-2026-11-12-reruns-on-bfs-main-1f79d49aa));
  - the Beaker regen queue on the v2.40.0 image, 2026-11-09 to 11-16 ([below](#the-beaker-regen-queue-v2400-2026-11-09-to-11-16)).

**BFS main on 2026-11-12 is `1f79d49aa`.** It is release v2.41.0 (`b41d11e6e`) plus a dependency sync (`825ef3e21`)
and a docs commit, and neither touches `bfs2/`. Each guide has a section "Status on BFS main 1f79d49aa (2026-11-12)",
linked from the [index](#figure-index). It gives what the published version was built from, the reruns on main,
each route's status on that date and what remained. Main has had the `reproducibility/` folder since v2.44.0
(PR #841, merged 2026-12-02). To run on main, use a main checkout and call this folder's scripts by path.

**Three ways to run a BFS step.** Each guide's "Run it yourself" section gives the GUI and headless (`bfs batch`)
routes. Where the guide has a `bfs batch` step it also gives a Beaker route: the same CSV and file list, run by `bfs
batch` on an AI Hub cluster inside the image of the latest BFS release ([`common/BEAKER.md`](common/BEAKER.md#the-image),
helper `common/beaker_run.py`). Every route can write to the workstation or to VAST
([below](#where-a-run-writes-the-workstation-or-vast)). Guides whose outputs came from job runners or harnesses
(CTC, graphical abstract, S5, `regen_main/`) say so. The queue ([`regen/`](regen/README.md)) has a route per Beaker
run of the paper, including the Figure 2–4 republish chain (`fig2_rep_*`, `fig3_rep_*`, `fig3_rep_s5`,
`fig4_rep_*`) and S7 (`s7_ctc`). On 2026-10-31/11-01 every route whose inputs could be uploaded ran end to end on
the `df2b8ce56` image, on L40S GPUs ([`regen_main/beaker/`](regen_main/beaker/README.md)). CPU stages are byte- or
voxel-identical to the workstation runs and tracking is byte-identical. GPU stages differ slightly, because the
cluster builds its own TensorRT engines. Where two workstation runs were compared, they differ by about as much.
Not run: Figure 5 from raw, which needs about 1,030 GiB of workspace storage at its peak.

Every check a guide lists as passing was re-run from a clean shell on 2026-10-27
([`verification_all/SUMMARY.md`](verification_all/SUMMARY.md); a second pass of 119 commands later that day is
[`verification_all/SUMMARY2.md`](verification_all/SUMMARY2.md)). Those passes ran against the earlier figures
repository and the workstation drives; their logs are on VAST with the other records. The current records, made on
2026-11-16 and 2026-11-17 against AllenCell/bfs2-paper-figures and the VAST mount (the guide tier-1 scripts at
`FIGREPO_COMMIT`, the others at the build commit it replaced), are in
[`verification_2026-11-16/`](verification_2026-11-16/) ([QUICKSTART.md](QUICKSTART.md#7-current-verification-records)).

## Before you start

### Repositories

- **BFS.** This folder is on BFS main since v2.44.0 (PR #841, from branch `feat/reproducibility-workflow`).
- **Figures.** [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
  `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` (`FIGREPO_COMMIT`, main after its PR #2, 2026-12-01). Its history starts with one root commit,
  `6ecee6540bef611c496cc23df5cb119e4e1c86b0` (the code, the committed data tables, the annotation records and Table S5), and one build
  commit, `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`, which adds every display item rebuilt from the root commit on one workstation with
  Arial. PRs #1 and #2 changed only the release inventories, `scripts/vast_assets.py` and the build records; the
  published display items are byte-identical to the build commit's (the workbook differs in its date only). Every
  figures step in these guides uses `FIGREPO_COMMIT`. Clone it as [QUICKSTART.md](QUICKSTART.md#the-two-repositories) shows.
- **Where the figures repository came from (record).** It was made from `derekthirstrup/bfs-paper-figures` main
  `a792b44` (figures PR #36, 2026-11-16), keeping only what the display items need. The guides' checks were made in
  that earlier repository, and their commits appear in the guides as records of those checks: PR #8's head
  `958e372ae92762d2ba15a16d0a063737fad42f5e` (the 2026-10-27 clean-shell re-run), `4955410` (#17, the Figure 2–4
  republish), `b9e05d5` (#28, Figure 6 v23), `3cc50a8` (#29, the stagers) and `3fb4b1f` (#30, the Figure 5 arm and
  Table S3 restaged from BFS `1f79d49aa`). Figures #31–#36 then changed the release manifests (#31), redrew the
  graphical abstract as a three-modality grid (#32), fixed the S7 stager (#33), added S12–S14 and the final figures
  (#34, 2026-11-13), showed the chained 28.4-fold inference gain in Figure 1D (#35) and restored the Figure 7
  tests and edited the S7 and S9 legends (#36, 2026-11-16). Hashes of
  published files that a guide gives for a date before #31 describe that date's file, not the file at
  `FIGREPO_COMMIT`; the current hashes are in the figures repository's `figures/BUILD.json` and provenance records.
- **Manuscript.** The regenerated numbers are in bfs-paper PR #11, merged as `3f1532a`. The Figure 6 v23 numbers
  are in bfs-paper PR #19, merged on 2026-11-12 as `2e3bcb9`. In that manuscript the organoid figure is Figure 6,
  and Figure S11 is the assistant session.

### Settings

All settings and their defaults are in [`common/repro_settings.env`](common/repro_settings.env), and
`python3 -I reproducibility/common/repro_settings.py show` prints them with their sources
([QUICKSTART.md](QUICKSTART.md#settings)). The ones every guide uses are `BFS_REPRO_VAST_MOUNT` (where
`\\allen\aics\bfs` is mounted), `BFS_REPRO_LOCAL_ROOT` (the local work folder), `FIGREPO` (your figures clone),
`FIGREPO_URL` and `FIGREPO_COMMIT`.

### Environments, fonts and GPU

**Figures-repository environment.**

- Use uv 0.12.1 and the committed `uv.lock`.
- Run **`uv sync --frozen --extra images`** once. Figures 1–4, the two companions, S2–S6, the graphical abstract
  and the membrane perimeter review import scikit-image. With a plain `uv sync --frozen` they stop with
  `ModuleNotFoundError: No module named 'skimage'`, and a plain `uv sync --frozen` you run yourself **removes** it.
  Figure 7's stager also needs `--extra membrane-review` (scikit-learn).
- uv chooses the interpreter. With conda's base environment active (`CONDA_PREFIX` set), `uv python find` returned
  conda-forge Python 3.13.12 on the workstation; in a clean shell it picked its own Python 3.13.14. Every journal file
  reproduced under 3.13.14 exactly as under 3.13.12.

**Fonts.** The build registers Arial from `/mnt/c/Windows/Fonts` (`arial.ttf` sha256 `5f9f2d81…`, `arialbd.ttf`
`3680a1bb…`, `ariali.ttf` `c30c71d6…`, `arialbi.ttf` `77a0b63c…`). Byte identity was shown only with these files.
A machine without them falls back to another sans font and will produce different bytes.

**BFS environments for tier 2 and tier 3.** Each is a setting naming the environment's folder:

| Setting | Environment on the workstation | Used for |
|---|---|---|
| `BFS_REPRO_ENV_BFS2` | `~/miniforge3/envs/bfs2` (Python 3.13.13) | scoring and most `a*.py`-style checks |
| `BFS_REPRO_ENV_BFS2_T114` | `bfs2-t114`: a venv over `bfs2-trt11` (`python -m venv --system-site-packages`) plus `torch==2.15.0` / `torchvision==0.29.2` from `https://download.pytorch.org/whl/cu134` and `tensorrt-cu13==11.4.0.106` | BFS main from #864 on, `defadd9e6` to `1f79d49aa`: the Figures 2–4 republish and every 2026-11-11 run |
| `BFS_REPRO_ENV_BFS2_TRT11` | `bfs2-trt11` (torch 2.14.1, TensorRT 11.1) | BFS main before #864 |
| `BFS_REPRO_ENV_BFS2_CP3`, `BFS_REPRO_ENV_BFS2_CP3_T114` | `bfs2-cp3`; `bfs2-cp3-t114` (Python 3.12.15, torch 2.15.0+cu134, TensorRT 11.4.0.106) | the Cellpose 3 denoise |
| `BFS_REPRO_ENV_HOCT` | `hoct` | HOCT |
| `BFS_REPRO_ENV_BASE` | a Python with beaker-py and the `aws` CLI | `regen.py`, `beaker_run.py` |

`env/*.pip.txt` records them, and `<python> env/check_env.py <name>` compares an environment with its record. `env/`
records `bfs2-t114` but not `bfs2-cp3-t114`. `bfs2-t114` finds `platformdirs` only in `~/.local`, so `python -I`
cannot import it there (checked 2026-11-12), and a check that imports BFS's segmentation adapter must run without
`-I` in that environment. When a script imports BFS, run it from the BFS checkout root and check that
`bfs2.__file__` points into that checkout. The editable install can point at another clone.

**GPU.** No tier-1 or tier-2 check uses a GPU unless the QUICKSTART table says so. Set `CUDA_VISIBLE_DEVICES=""`.

**Shell scripts.** Every `*.sh` in this folder is committed executable (mode `100755`), so `./run_bfs.sh` and
`verification/run.sh …` run on a fresh clone. `bash <script>` works as well.

### Data: the VAST archive

Every input that is not a public download is on VAST, under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
`\\allen\aics\bfs\BFS_paper_2026`). Its layout, and how a workstation path maps into it, are in
[QUICKSTART.md](QUICKSTART.md#the-vast-archive). The guides were written on the workstation, where these folders
were on the `D:` and `F:` drives. They now give each folder at its archive location. A path that still begins with
a drive letter names a workstation folder that was not archived (a superseded run, a test run or a code checkout),
and `00_index/left_out_datasets.tsv` gives the reason. Where an archived folder was split across two kinds of
subfolder (for example a run's outputs in `regen_run_outputs` and its logs in `regen_reports`), the guides write
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/<folder>`: the first `*` is the figure group, the second the kind.

The main folders, with the workstation folder each one was:

| Data | On VAST | Workstation folder (record) |
|---|---|---|
| Figure 2–4 segmentation job records | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921` (figure files only; `jobs/` and `engines/` were left out, superseded by the republish) | `F:\BFS_final_figures_20260921` |
| Figure 2, 3 and 4 tables | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure{2,3}_reference_options_20260923`, `…/inputs/BFS_figure4_ablation_20260923` | `F:\BFS_figure{2,3}_reference_options_20260923`, `F:\BFS_figure4_ablation_20260923` |
| Nikon preprocessed stacks (F2-H, F2-L, F3-H, F3-L) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/{Project_3.13_single tp_25%_488_40.6%_640, single_tp_3500008568_20260501_25_5, CAAX_FineTuning, Project_3.13_single tp_3.15%_488_40.7%_640}` | the same names on `F:` |
| Figures 2–4, S2–S6 regeneration on main `defadd9e6` (`republish_v5`) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{fig2,fig3,fig4,s3s5,s5_perimeter}`; logs in `…/regen_reports/…`; engines in `…/models/…` | `D:\BFS_repro_main_20261027\republish_v5` |
| Figure 3 low-irradiance z-smoothing study | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_CAAX_z_smoothing_20260919` holds its 16 `result.json` (the original source of 16 published Figure 3 masks; the republish names it only for comparison). The eight original reference masks `rescore_perimeter_human_masks.py` (Figure S5) matches its reviewed cells in are archived (2026-11-25): two in this folder, six under `…/inputs/BFS_final_figures_20260921/jobs/F3_cpdino_restored_*` | `F:\BFS_CAAX_z_smoothing_20260919` |
| Figure 5, CTC and scaling runs; pinned parameter CSVs (`paper_params/`) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure` (the whole folder, moved 2026-11-09); the files the figures read also in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/BFS_tracking_figure` | `D:\BFS_tracking_figure` |
| Figure 5 lattice inputs | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/{stitched_with_metadata,preprocessed,testing/full_smooth2}`: the 200 stitched OME-TIFFs the published run read (2026-11-25, sha256-checked), the denoised crop, and the published segmentation the mask checks read (`fig5_lattice/masks/`) | `F:\Lattice_20260626_AICS61_H2B_2.34_3.13` |
| Figure 5 from the OME-Zarr (2026-11-17) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/BFS_fig5_omezarr_20261117` (the store BFS wrote from the 200 OME-TIFFs) and `…/regen_run_outputs/BFS_fig5_omezarr_ab_20261117` (the full pipeline from both inputs, bit-identical; [fig5_lattice](fig5_lattice/README.md#from-the-stitched-series-on-vast-ome-tiff-folder-or-ome-zarr-store)) | `D:\BFS_fig5_omezarr_20261117`, `D:\BFS_fig5_omezarr_ab_20261117` |
| Zebrahub ZSNS001 (not a display item) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Zebrahub` (the downloaded inputs, `BFS_tracking_figure/zebrahub_ctc` the CTC comparison with the published Ultrack tracks, `Zebrahub_division_review`); the BFS run: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/beaker_workspace_archive_2026-11-09/zebrahub_zsns001_A_deblur_cpdino_ds2_cp2` | `D:\Zebrahub`, `F:\BFS_tracking_figure\zebrahub_ctc`, `D:\Zebrahub_division_review` |
| Reruns on main `1f79d49aa` (2026-11-11) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/{fig5,s7}`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/{s1,s10,s10c}` (files byte-identical to another archived copy are not repeated; `00_index/SHA256SUMS` finds them) | `D:\BFS_repro_main_20261111` |
| S7 run of record | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111` (without the CTC hard links) | `D:\BFS_s7_main_20261111` |
| Figure 1 source files | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/{Tom20_str, bfs_3.14t_ProcessingTest, CAAX_FineTuning, single_tp_3500008568_20260501_25_5}` | the same names on `F:` |
| S1 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1`; the published panels' source files in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` | `F:\Tom20_str`, `D:\BFS_repro_main_20261027\republish_v5\s1` |
| S3 and S5 boundary metrics | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/seg_boundary_alignment_score`; the debris review folders `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/seg_boundary_alignment_score/{apoptotic_debris,f3_reference_debris}` (2026-11-17); regenerated in `…/republish_v5/s3s5` | `F:\seg_boundary_alignment_score` |
| Perimeter review | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_{review,round2}_20261023` | `F:\BFS_membrane_perimeter_review_20261023`, `F:\BFS_membrane_perimeter_round2_20261023` |
| Figure 1D and S10 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022` (the October run S10 and Figure 1D plot) | `F:\BFS2_perf_benchmark_20261022`; the August run `F:\BFS2_perf_benchmark_20260826`, archived on 2026-11-17 at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` |
| Figure 6 | raw OME-Zarr `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets`; v23 arms `…/regen_run_outputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen_main_lag1`; v23 build `…/scripts_and_settings/BFS2_Projects/Project_Liberali_Organoid/figure_preprocessing_ablation/v9_main_lag1`; gold annotation `…/annotations/BFS2_Projects/Project_Liberali_Organoid`; published PDF `…/scripts_and_settings/fig6/figure_6_11_11_final_v23.pdf`; HOCT environment `…/scripts_and_settings/hoct_env/hoct_env.tar` | `F:\liberali_datasets`, `D:\BFS2_Projects\Project_Liberali_Organoid`, `D:\fig6` |
| Figure 7 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/{inputs,annotations,regen_run_outputs,regen_reports,scripts_and_settings}` | `F:\Labelfree_8816_3D_BoundingBox`, `D:\classifier annotations_8816_nikon_mitotic`, `D:\8816_features_rerun_*`; the masks were on `E:` (failed) and came from `\\allen\aics\lumenoid` |
| Graphical abstract renders | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/bfs_movies` (the four renders the tiles are cut from) | `D:\bfs_movies` |
| Training data of the models (2026-11-17) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/model_training_data/{H2B_3D_compare,CAAX_cell_3D_compare}`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/model_training_data/{liberali_cpsam_v5,Nikon_40x_WI_l1grad_boundary}`; per model, what is there and what was left out: [DATASETS.md](DATASETS.md#training-data-of-the-models-2026-11-17) | `F:\Project_3.13_single tp_25%_488_40.6%_640\Training`, `F:\CAAX_FineTuning`, `D:\BFS2_Projects\Project_Liberali_Organoid\sweeps\finetune\train_v5`, `F:\no_batch_norm_trainingset` |
| Beaker regen queue deliveries | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_<route>_v2.40.0…`; status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md` | queue state `D:\BFS_regen_beaker_20261108` (not archived) |
| Records of this folder (logs, outputs, drive listings, past runner scripts) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/…` | this repository at `4074fbfcf` |

The raw acquisitions are not on VAST. [`public_data_manifest.csv`](public_data_manifest.csv) is the authoritative
list of raw sources (741 raw sources with their public URL, size and S3 version, and 125 figure assets on VAST, 78 of them also public as one file or folder; byte
copy of the archive's `00_index/public_data_manifest_20261211.csv`, explained in [`public_data_manifest_README.md`](public_data_manifest_README.md)),
and [`raw_data_manifest.csv`](raw_data_manifest.csv) says which display item uses which source and how;
`common/check_manifests.py` keeps them in agreement. The Nikon ND2s, black references and CZIs are public on S3, since
2026-12-09 in the paper's release `s3://allencell/aics/bfs2_segmentation_tracking_datasets/` (before on FMS, whose URLs still resolve); so are the
Figure 5 stitched lattice series and its OME-Zarr store, and the tile CZIs it was stitched from; the CTC data are
public at celltrackingchallenge.net ([QUICKSTART.md](QUICKSTART.md#the-raw-files)).

<a id="raw-urls"></a>**Raw URLs live in one place.** `public_data_manifest.csv` is the only place a raw source's URL
is kept. The route files name a raw source as `${RAW:<source_id>}`; file lists and settings written earlier still
name the URL they had then, and `beaker_run.py plan` maps each one to the source's current `public_url`
([`common/raw_urls.py`](common/raw_urls.py); every change is listed in the plan's `rewrites.tsv`); `fetch_raw.py`
reads `public_url` directly. On 2026-12-09 the FMS URLs were replaced by the paper's public release. For such a move, write the
`source_id<TAB>new_url` list from the new bucket's listing, never from FMS metadata (four plate-3500008054 ND2s carry
plate 3500008044 in FMS):
`python3 -I reproducibility/common/moves_from_listing.py <bucket> <release>/raw_nd2/ <release>/raw_czi/` finds each
FMS source by file name and size, fails on a source it cannot find or finds twice, and writes `moves.tsv`. Then run
`python3 -I reproducibility/common/move_public_urls.py <moves.tsv>`: it sets `public_url` (in `raw_data_manifest.csv`
too) and keeps the old URL in a `previous_urls` column, so every route, file list and guide follows without an edit. Publish the changed manifest as a
dated copy in the archive's `00_index` and update `common/check_manifests.py`'s `PUBLIC_SHA256`, as for any manifest
change, and run `fetch_raw.py check`. `common/selftest_raw_urls.py` checks the mapping,
`common/selftest_moves_from_listing.py` the listing match and `common/selftest_fetch_raw.py` the folder sources
(an S3 `public_url` ending in `/`). This was done on 2026-12-09, when the release became public at
`s3://allencell/aics/bfs2_segmentation_tracking_datasets/`: the moves.tsv also carried each new object's
`public_status`, `s3_etag`, `s3_last_modified`, `s3_version_id` and `public_url_check` (further columns of the
header row, which `move_public_urls.py` sets), and `--recipes` pointed the training recipes at the release. The inputs that were only
on VAST are in the release too: the bfs2-paper-figures release inventories carry each file's public copy
(`destination_s3_uri`) next to its VAST path.

<a id="the-moved-tracking-folder"></a>**`D:\BFS_tracking_figure` moved to VAST on 2026-11-09.** The whole folder is
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure` (created 2026-11-09 07:21). On
2026-11-12 a Windows `Test-Path` found its `paper_params\`, `regen_test\`, `exp\rerun_2.37.2_dualgpu`, `CTC\heldout`,
`scaling2`, `segscale`, `segooc`, `fresh_2026-10-22` and `lattice_hoct` there. Commands in the guides that named
`/mnt/d/BFS_tracking_figure` now name that VAST folder. The recorded CSVs and logs of past runs still name the
D: path; `common/repro_settings.py vast` resolves the subfolders that `00_index/path_map.tsv` covers
(`exp/rerun_2.37.2_dualgpu`, `scaling2`, `segscale`, `segooc`, `fresh_2026-10-22` and others), and the rest is under
the whole-folder copy above. The 28 `datasets.csv` rows under that folder still say `present` on D:
([DATASETS.md](DATASETS.md#moved-since-the-table-was-built-2026-11-12)).

## Where a run writes: the workstation or VAST

Every route can deliver its outputs to one of two places, chosen per run with `--dest`:

| `--dest` | Folder | Use |
|---|---|---|
| `local` (default) | `$BFS_REPRO_LOCAL_ROOT/<name>` | Working runs on this machine |
| `vast` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/<name>` (`$BFS_REPRO_VAST_ROOT`, as a Windows path for robocopy) | Runs to keep with the paper's data |

**Headless and verification commands** that take an output folder (`WORK=<new folder>`, `OUT=<new folder>`,
`<work>`, `<out>`) run through [`common/repro_out.py`](common/repro_out.py), which sets `OUT` and `WORK` and replaces
`{out}` in the command:

```bash
R=reproducibility/common
python $R/repro_out.py path --dest vast fig2/check_v2.40.0                 # where it would go
python $R/repro_out.py run  --dest vast --name fig2/check_v2.40.0 -- \
    env BFS=<BFS checkout> PY=<its python> bash reproducibility/fig2_h2b/verification/run_it_yourself/check.sh
python $R/repro_out.py run  --dest local --name fig4/prep -- bash reproducibility/fig4_ablation/verification/prep_checks.sh
```

With `--dest vast` the command writes to fast local storage (`$BFS_REPRO_LOCAL_ROOT/_staging/<name>`). When it
exits 0 the folder gets a `SHA256SUMS`, is copied to the share and is checked file by file (`--verify-hash` also
re-reads every copied file). **The local copy is kept.** Once the author agrees, `python repro_out.py remove-local
--dest vast --name <name>` checks the VAST copy against it again and only then deletes it. A failed command
delivers nothing and keeps its folder. The copy uses `rsync -aH` when the share is mounted at
`$BFS_REPRO_VAST_MOUNT`, and Windows `robocopy` otherwise. robocopy writes every hard link as a full file, so a
folder that holds hard links (the CTC benchmark trees) is refused on that path unless the share is mounted or
`--expand-hardlinks` is given.

**Beaker routes** take the same `--dest` and `--dest-name` at `plan`. The job writes on the node's own disk, and
`go` (or `collect` after the job) delivers the finished outputs with a `REGEN_REPORT.md` that links the Beaker
workload and job, and then deletes the run from the shared workspace storage, so no run is left filling it
([BEAKER.md](common/BEAKER.md#where-the-outputs-go)). The local copy a VAST delivery passes through is kept, as above.

Names are relative folders; `<figure>/<what>_<release>` (for example `fig6/window_v2.40.0`) keeps the share
readable. A destination that already holds files is never written into.

## Figure index

The three tiers of every item, with their commands, are in [QUICKSTART.md](QUICKSTART.md#3-every-display-item-three-tiers).
This index links each item's guide and says where its regeneration stands. The published files are in the figures
repository's `figures/` at `FIGREPO_COMMIT`, and each guide's tier-1 script compares a rebuild with them. The
per-item record of the earlier checks (published hashes at `958e372`, `4955410` and `3cc50a8`, and the rebuild
results of 2026-10-27) is in each guide's EVIDENCE and status sections, and in this file's git history before
2026-11-16.

| Item | Guide | Where its regeneration stands (BFS main `1f79d49aa`, 2026-11-12; Beaker queue to 2026-11-16) | Open issues (details in the guide) |
|---|---|---|---|
| Figure 1 | [fig1_platform/](fig1_platform/README.md) | **Partly rerun.** Figure 1 v65 (panel D from the October 22 control); figures #30 rebuilt it byte-identical on the `1f79d49aa` Figure 5 tracking. On v2.40.0, panel B's raw, black-reference and z-attenuation stacks are byte-identical (denoised differs), and panel C's masks and phenotypes agree within tolerance (98.2–98.8% same class; #893 changes 8 classifier inputs). Figures #35 redrew panel D ([status](fig1_platform/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Panel D code cannot be recovered (the 2.31.2 install was patched and later modified). Provenance of the cell model `cpsam_20250930_083829`. No stager for panels B and C |
| Figure 2 | [fig2_h2b/](fig2_h2b/README.md) | **Current on main.** No commit since `df2b8ce56` changes a Figure 2 mask, and a Beaker rerun of all 400 cases on v2.40.0 (the same segmentation code) is within 0.0013 of every published mean. The published F2-H stacks cannot be remade on main (#111) ([status](fig2_h2b/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | High-power preprocessing version and settings are not recorded. Training-mask provenance and the legend's "23 volumes" |
| Figure 3 | [fig3_caax/](fig3_caax/README.md) | **Regenerated** on main `defadd9e6` (no later commit changes a 3d_flows mask). All 400 scored masks re-hash equal. The v2.40.0 Beaker chain is within 3 cells per stack; `fig3_rep_L_cpsam` (both attempts) and `fig3_F3L_pre` failed ([status](fig3_caax/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Preprocessing settings cannot be recovered. The reference is model-derived. Stale receipts in the figures repository |
| Figure 3E/F companion | [fig3_caax/](fig3_caax/README.md#figure-3ef-enlarged-companion-and-figure-s4) | **Regenerated** with Figure 3. Its section assets equal the run of record's staging | `metadata.json` `scoring_reference` text is stale |
| Figure 4 | [fig4_ablation/](fig4_ablation/README.md) | **Republished** from masks regenerated on main `defadd9e6` (figures #17), redrawn in #20. Nothing on `1f79d49aa` changes a Figure 4 mask (static check). The v2.40.0 Beaker chain was collected by 2026-11-16 (its post steps exited 1) ([status](fig4_ablation/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | F2-H preprocessing BFS version is unrecorded. F3-H/F3-L ran installer builds with `git_commit` null |
| Figure 4G/H companion | [fig4_ablation/](fig4_ablation/README.md) | **Regenerated** with Figure 4 | as Figure 4 |
| Figure 5 | [fig5_lattice/](fig5_lattice/README.md) | **Rerun on main `1f79d49aa`** (2026-11-11): all 44 legend numbers are equal; the tracking JSON (`912eaaa7…`) is the one `df2b8ce56` gave, and the `8ec5ffe75` control still reproduces the published JSON. Figures #30 restaged the arm with an identical page ([status](fig5_lattice/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | The 2.37.2 re-segmentation input copy was deleted. Container image and command are unrecorded. From raw: about 1,030 GiB peak, not run on Beaker |
| Figure 6 | [fig6_liberali/](fig6_liberali/README.md) | **Published as v23** (figures #28): masks segmented on main `df2b8ce56`, tracked on main `f75a19f2c` (#903); BFS denoised TRA 0.991 and BC(2) 0.79 against the gold lineage. v23's outputs re-hash equal (2026-11-12) ([status](fig6_liberali/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | The Beaker routes reproduce the 2026-10-31 rerun, not v23. The BFS matcher ignores `track_use_gpu=False`. The GEFF `.zattrs` property order varies between runs |
| Figure 7 | [fig7_mitotic/](fig7_mitotic/README.md) | **Not rerun on main.** Nothing feature extraction uses has changed since `978553873`, which measured the tables. The four Beaker feature routes (v2.40.0-cpfix) were collected by 2026-11-16; their comparison with the published tables is not in the guide ([status](fig7_mitotic/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | 57 scenes had no black-reference subtraction in the earlier tables. The masks' BFS version is not recorded. No `bfs batch` route for features of several stages under one mask set |
| Membrane perimeter review | [supp_s5_cell_boundary/](supp_s5_cell_boundary/README.md) | **Not rerun on main**: the `defadd9e6` rescore stands, and its counts and its 245 / 281 nm medians re-check equal (2026-11-12) ([status](supp_s5_cell_boundary/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Annotator not recorded. No stager for the human comparison |
| Graphical abstract | [graphical_abstract/](graphical_abstract/README.md) | **Redrawn** in figures #32 as a three-modality grid cut from four BFS renders (`data/abstract_modalities`); the guide's earlier section-based chain is the record of the version before #32 ([status](graphical_abstract/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | The renders' scripts and inputs are recorded nowhere |
| Figure S1 | [supp_s1_labelfree/](supp_s1_labelfree/README.md) | **Rerun on main `1f79d49aa`** (2026-11-11), not republished. T0001 keeps its 42 / 59 objects, all matched; T0004 cells reach F1 0.948 ([status](supp_s1_labelfree/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Raw ND2 not hashed. Nellie run unrecorded. Bitwise-repeatable label-free output needs the TensorRT engines kept with the run |
| Figure S2 | [fig2_h2b/](fig2_h2b/README.md#figure-s2-nuclear-segmentation-montage) | **Current on main.** Its 12 masks are Figure 2's | The legend says eligibility rules are retained, but no display filter is applied |
| Figure S3 | [fig2_h2b/](fig2_h2b/README.md#figure-s3-image-edge-validation-of-nuclear-boundaries) | **Current on main.** Its masks are Figure 2's, and the figures repository's tables reproduce every legend number on CPU. The Beaker rerun's CPU half did not finish ([status](fig2_h2b/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | GPU environment unrecorded. Edge ceiling uses 0.1625 µm xy for high irradiance |
| Figure S4 | [fig3_caax/](fig3_caax/README.md#figure-3ef-enlarged-companion-and-figure-s4) | **Regenerated** with Figure 3; its 12 masks re-hash equal (2026-11-12) | `supp_figure_4.csv` manifest omits the high-power inputs |
| Figure S5 | [supp_s5_cell_boundary/](supp_s5_cell_boundary/README.md) | **Not rerun on main**: the `defadd9e6` regeneration stands, and its tables and legend numbers re-check equal (2026-11-12). The Beaker routes `fig3_rep_s5` and `s5_s18_h200` were collected; the post step that reduces them exited 1 | BFS writes no pre-harmonization mask, so no stager input. The automatic edge selector failed its own gates (the legend says "review draft") |
| Figure S6 | [fig4_ablation/](fig4_ablation/README.md) | **Regenerated** with Figure 4 | No isolated-tree check covers S6 |
| Figure S7 | [ctc/](ctc/README.md) | **Republished on main `1f79d49aa`** (figures #27): 34/38 sequences are byte-identical and 4 lose 1–2 daughters; mean CLB goes 0.9357057 → 0.9357010, and CLB W/T/L stays 19/13/6 ([status](ctc/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Panels C/D checked against transcriptions only |
| Figure S8 | [performance/](performance/README.md) | **Spot check stands** (user decision, 2026-11-12): the `df2b8ce56` CE x9 spot check (527 / 319 against 526 / 318 tracks / links per tile); the archived runs remain the record ([status](performance/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Run harnesses exist only as archived copies. LF-normalised CSVs |
| Figure S9 | [performance/](performance/README.md) | **Spot check stands**: 1,607 against 1,606 nuclei on `df2b8ce56`; the 1.06-Tvox H200 point is the record | OOC commits `fb976f7e7`, `7285986cf` and `e29bda9bc` are not on main (GitHub branches `archive/s9-ooc-<sha>`). `expand_cells` had no effect |
| Figure S10 | [performance/](performance/README.md) | A/B: `df2b8ce56` passed 79/79 exact checks; the `1f79d49aa` rerun (attempt 4) was running on 2026-11-12 and Beaker `s10ab_sweep` passed 60/79 (the other 19 are a workstation path check). C: Beaker v2.40.0 changed 0 voxels in all 18 exact comparisons. Figures #35 redrew Figure 1D, which plots S10's table | The P2 log is missing. The S10C commit is unrecorded. No usable stager input for C |
| Figure S11, Video S1 | none (no BFS processing) | Screenshots and a video of a recorded assistant session (figures #12, 2026-10-28), taken at BFS `4b66ae47c` (2.37.2). No BFS processing and no measurements, so nothing to rerun. (`regen_main/s11/` is the Figure 6 rerun, named after a draft numbering.) | none |
| Figures S12–S14 | [supp_s12_s14/](supp_s12_s14/README.md) | Added in figures #34 (2026-11-13), after the guides' status sections were written. S12 is screenshots of the Data Viewer on Figure 5's tracks; S13 plots the saved depth-attenuation fits; S14 summarises the S8/S9 capacity runs | S13 C/D: 49 of the 50 scenes' saved fits are not on VAST |
| Table S1 | [tables/](tables/README.md) | Built from the Figure 2/3 scores regenerated on `defadd9e6`, which recompute it exactly ([status](tables/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | none |
| Table S2 | [tables/](tables/README.md) | Built from the regenerated Figure 2–4 scores and equal to their concatenation | none |
| Table S3 | [tables/](tables/README.md) | **Tracking rerun on main `1f79d49aa`**: every JSON is byte-identical to the `df2b8ce56` run. The rejoin-fix row differs in one column (36,992 → 36,990) and was restaged in figures #30. The merge-fix, rerun and original rows stay on their archived runs, for a human to confirm | The Figure 5 / S3 code `8ec5ffe75` and the merge fix `14a93ff8b` are not on main (GitHub branches `archive/fig5-tableS3-<sha>`) |
| Table S4 | [performance/](performance/README.md) | Rows follow S8–S10 | Inherits S8–S10 |
| Table S5 | [tables/](tables/README.md#table-s5-capabilities) | A curated capability table; its source `data/table_s5/capabilities.csv` is committed in the figures repository | none |
| `supplementary_tables.md` / `.xlsx` | [tables/](tables/README.md) | Rebuilt with the tables. The `.xlsx` differs from a rebuild only in openpyxl timestamps | none |

## The Beaker regen queue (v2.40.0, 2026-11-09 to 11-16)

`regen/regen.py` ran the queue's routes on the image of release v2.40.0 (`derekt/bfs2-gpu-v2-40-0`, `af631657c`; the
Figure 7 feature routes and the `fig1c_classify` retry use its `-cpfix` variant). `bfs2/segmentation` is identical
at v2.40.0 and `1f79d49aa`, and between them `bfs2/` changed only in #897, #900, #902 and #903. The queue's status
page is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`, with one row
per route, its Beaker workload and its delivered run folder. Each run folder has its own `REGEN_REPORT.md`.

On 2026-11-16 (the page's last update, 09:20 UTC) the queue had 42 routes:

- **39 collected** and delivered to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_<route>_v2.40.0…`, each checked
  file by file against the job's `SHA256SUMS`. For seven of them a post step on the workstation exited 1:
  `tableS3_cases` (posts 1 and 2), `s7_ctc`, `fig1c_classify`, `fig3_rep_s5`, `fig4_rep_F3_sam_atten` (posts 1 and 2),
  `fig7_feat_den` (post 2) and `s1_megaseg`. Their comparisons are therefore incomplete.
- **3 failed**: `fig3_F3L_pre` (attempt 2; the FSx restore of the 256 GB ND2) and `fig3_rep_L_cpsam` and
  `fig3_rep_L_cpsam_v2` (the two overwrote each other's `SHA256SUMS`, so neither passed its delivery check).
- Three of the 42 routes, `fig4_rep_F3_dino_fix`, `s5_s18_h200` and `s3_f2h05_h200`, were written in the queue
  session's tree. Since 2026-12-01 this branch has the two H200 follow-ups (`regen/routes/followups.yaml`: S3 A/B on
  F2-H-S05 and S5 A/B/C on F3-L-S18 run out of GPU memory on the L40S every time), the chains' `after:` ordering,
  and the queue's `post.py` fixes (checksum columns read as text, which ends the pandas segfault in the Figure 3
  assembly; the TensorRT version the release image's receipts report; `--followup`). `fig4_rep_F3_dino_fix` is not
  ported: it repaired one line that a full shared filesystem stopped (`OSError [Errno 61]` during the S3-to-FSx
  restore), and a rerun of `fig4_rep_F3_dino` runs that line again (each line skips itself once DONE). The queue's
  v2.40.0 image pins are not ported either: routes run the latest release's image unless a route pins one
  ([`common/BEAKER.md`](common/BEAKER.md)).

Each guide's status section gives its own routes' results as they stood on 2026-11-12. The routes collected after
that date (the Figure 4 chain, Figure 6's raw and HOCT arms, the Figure 7 features, `s1_megaseg`, `s5_s18_h200` and
`s3_f2h05_h200`) have not been compared in the guides yet.

## Route status on BFS main `1f79d49aa` (2026-11-12)

This section is the record of 2026-11-12. The Beaker queue's later results are [above](#the-beaker-regen-queue-v2400-2026-11-09-to-11-16).

On 2026-11-12 each guide's status section re-checked its routes against `1f79d49aa` (v2.41.0). A timed GPU
benchmark (S10, attempt 4) had the workstation that day, so no `bfs` command, `bfs tune analyze` or pytest ran.
Commands and CSVs were checked from `1f79d49aa`'s source. This is the summary, one line per item. Every cell is one
of these kinds:

- **executed**, on GPU unless it says CPU, with the date, the commit (for Beaker, the image) and the result;
- **running** or **pending** in the regen queue or on the workstation;
- **static on `1f79d49aa`**: checked from source on 2026-11-12. The command exists and routes
  (`CSVParityBFS2CLI` defines it) and its flags exist. Its CSVs have 4 columns, or the guide converts them, every
  key is registered in `DEFAULT_PARAMS` or is a migrate alias, and every enum value is valid;
- **fixed**: the guide's command was wrong for main and was corrected on 2026-11-12, then checked statically;
- **broken**: the route exists but cannot run or finish as written, with the reason;
- **not available**, with the reason.

A Beaker run on the v2.40.0 image (`af631657c`) stands for `1f79d49aa` where no commit between the two reaches the
route; each guide gives the reasoning. The last column lists runs made outside the three routes. The table as it
stood on 2026-10-31 [follows it](#route-status-on-2026-10-31-df2b8ce56-beaker-2026-10-3111-01).

| Item | GUI | Headless (`bfs` CLI) | Beaker | Ran outside these routes |
|---|---|---|---|---|
| Figure 1 | static on `1f79d49aa` | Panel B **fixed**: use `regen_main/preprocessing/pins/F2-L_main.csv`, because on main the paper pin gains #900's z-attenuation rows (executed with the paper pin on `df2b8ce56`, 2026-11-01). Panel C segmentation static; features and classify **fixed** (two missing steps), but main cannot reproduce the published phenotypes (#893). Panel C tracking **executed** on `1f79d49aa` as Figure 5's rejoin fix, 2026-11-11 | **executed** on v2.40.0: `fig1_panel_b` (6/8 stage TIFFs byte-identical, the two denoised differ), `fig1c_segment` and `fig1c_classify` (98.2–98.8% same class), `tableS3_cases` (panel C tracking identical) | Panel D is S10's. Figures #30 rebuilt Figure 1 byte-identical on the `1f79d49aa` tracking |
| Figure 2, S2 | static on `1f79d49aa` | Preprocessing: F2-L **fixed** to `F2-L_main.csv` (executed with the paper pin on `df2b8ce56`, 2026-11-01). The published F2-H stacks cannot be remade on main (#111). Segmentation static on `1f79d49aa` (24 `four_columns.py` copies pass); not run on GPU | **executed** on v2.40.0: `fig2_rep_H_sam`, `fig2_rep_L_sam` and `fig2_rep_dino`, all 400 cases, every mean within 0.0013 of the published run (2026-11-10/11); `fig2_F2L_pre` and `fig2_cpsam_raw` delivered 2026-11-09 and not compared | Job runner: the 400 published masks, 2026-10-29, `defadd9e6` |
| Figure S3 | not available (scripts outside BFS) | not available (scripts outside BFS) | **broken**: `fig2_rep_dino` ran the 16 edge-metric jobs on v2.40.0, but the CPU half, in `fig3_rep_s5`'s post step, exited 139 (a segfault in the Figure 3 assembly) | Edge metric on the `defadd9e6` masks, 2026-10-30; legend numbers recomputed on CPU from figures main, 2026-11-12 |
| Figure 3, 3E/F companion, S4 | static on `1f79d49aa` | Segmentation static on `1f79d49aa` (16/16 `four_columns.py` copies). F3-L preprocessing executed on `df2b8ce56`, 2026-11-01; it does not reproduce the published z-attenuation, and #900 can change it with the paper pins (`F3-L_main.csv` and `F3-H_main.csv` are unaffected). Republish runner **fixed** (a respelled `cases.jsonl`; it runs on `defadd9e6` only) | v2.40.0: `fig3_cpsam_raw` delivered 2026-11-09 and not compared (11,288 of 11,289 cells on the `df2b8ce56` image). Chain `fig3_rep_*` **broken**: all 400 cases are within 3 cells per stack, but `fig3_rep_L_cpsam` and `_v2` failed their delivery check and the post's assembly exited 139. `fig3_F3L_pre` failed (FSx restore of the 256 GB ND2) | Job runner: the 400 published masks, 2026-10-29/30, `defadd9e6`, re-hashed equal 2026-11-12 |
| Figure 4, 4G/H companion, S6 | static on `1f79d49aa` | static on `1f79d49aa` (40 `four_columns.py` copies); not run on GPU | v2.40.0: `fig4_F3L_cpsam_br_atten` delivered 2026-11-09 and not compared (11,331 of 11,336 cells on the `df2b8ce56` image). Chain `fig4_rep_*`: F2 and F3_dino collected, F3_sam_br **running**, F3_dino_fix and F3_sam_atten **pending**. F3_dino_fix is only in the queue session's uncommitted routes, and the post's final step waits on the Figure 3 assembly | Job runner: 404 masks, 800 cases scored, 2026-10-29/30, `defadd9e6` |
| Figure 5 | static on `1f79d49aa` (the Track-page parity test last ran on `df2b8ce56`) | **executed** on `1f79d49aa`, 2026-11-11: `bfs batch --stages track` (case T3_3) gives the plotted run's JSON `912eaaa7…`; the published-masks arm (T3_4) is 72/92 in frozen mode. From raw: the 2026-11-09 run on `cf593eaf4` (68/92, 106/106) stands; not rerun on main | **executed** on v2.40.0, 2026-11-10: `tableS3_rejoin_fix` and `tableS3_cases`, byte-identical to `1f79d49aa`. A re-plan is **broken** (its input moved with `D:\BFS_tracking_figure`). From raw: not available (~1,030 GiB peak) | `run_tracking.py` (the plotted run) on `1f79d49aa`, 2026-11-11: 44/44 legend numbers; the control at `8ec5ffe75` reproduces the published JSON |
| Figure 6 | static on `1f79d49aa` (last executed on `172e3ef74`, window T95–T115, 2026-10-27) | **fixed**: `run_arm.sh` now writes the run records that the figure pipeline and the #29 stager read (tested with a stubbed batch call); static on `1f79d49aa`. v23 itself: segmentation on `df2b8ce56` (2026-10-30/31), tracking on `f75a19f2c` (#903), which is main's tracking code | **broken** for v23: `fig6_window` and `fig6_ft_dn` collected on v2.40.0 (raw crop 1,200/1,200 identical; denoised and masks differ, with fresh engines); `fig6_ft_raw` and `fig6_hoct` pending. These routes feed CSVs without `track_reclaim_lag_frames`, compare with the 2026-10-31 rerun, not v23, and deliver no run records | v23's BFS tracking on CPU, `f75a19f2c`, 2026-11-11, and HOCT on the same masks; v23's outputs re-hashed equal, 2026-11-12 |
| Figure 7 (features) | static on `1f79d49aa` (the Features page makes the driver's `run_features` calls and is unchanged since `978553873`); not run as a session | not available through `bfs batch` (it measures only the mask folder's own stage). The driver `run_features_8816.py` is **fixed** (its masks were on the failed E: drive; they are now on VAST and `D:\BFS_regen_inputs_20261108`), and its four requests are identical on `978553873` and `1f79d49aa`; not run on main | **broken**: `fig7_feat_raw` (v2.40.0-cpfix) stopped twice at its storage guard (it needs 212 GB free on `/data`); `fig7_feat_br`, `_zatt` and `_den` pending | The driver on GPU, 2026-11-06/07, `978553873` (the published tables) |
| Figure S1 | static on `1f79d49aa` | **executed** on `1f79d49aa`, 2026-11-11 (compat rows, label-free move, `--force`, `S1_SCHED_GPUS` unset): T0001 42 / 59 objects, all matched; the label-free channels differ from the `df2b8ce56` run (likely fresh TensorRT engines) | **executed** on v2.40.0, 2026-11-10/11: `s1_run1`, `s1_run3`, `s1_segment` and `s1_megaseg` (OK 71 / DIFF 139; T0001 42 / 59 matched). The comparison is filed on D: only | MegaSeg runner with `1f79d49aa`'s `bfs2`, 2026-11-11: mask identical to 2026-10-31's |
| Figure S5, perimeter review | not available (scripts outside BFS) | not available: no BFS route computes the metrics, and BFS writes no pre-harmonization mask for the #29 S5 stager | **broken**: `fig3_rep_s5` on v2.40.0 ran 30 of 33 items. F3-L-S18 A/B/C ran out of GPU memory on the L40S and are **running** again as `s5_s18_h200` (a route only in the queue session's tree). The post exited 139, so nothing was reduced or rescored | Edge-metric scripts on the `defadd9e6` masks, 2026-10-30; tables and legend numbers re-checked on CPU, 2026-11-12 |
| Figure S7 | not available (no CTC mode in the app) | not available as `bfs batch`. The harness `run_bfs.sh ctc` was **executed** on CPU on `1f79d49aa` twice, 2026-11-11, and is what figures #27 publishes | **executed** on v2.40.0, 2026-11-10 (`s7_ctc`): the same four changed sequences. A re-plan is **broken** (`CTCD` moved with `D:\BFS_tracking_figure`) | Earlier: the harness on `df2b8ce56`, 2026-10-30 |
| Figures S8, S9 | not available (benchmark harness) | not available (benchmark harness). **User decision, 2026-11-12:** the spot checks stand, and the archived runs remain the record | not available | Spot checks on `df2b8ce56`, 2026-10-30. Their scripts are now **broken** (inputs moved with `D:\BFS_tracking_figure`), and the decision does not need them |
| Figure S10 A/B | static on `1f79d49aa` | **running** on `1f79d49aa` (attempt 4 on GPU 0, started 2026-11-12 09:52 workstation time); executed on `df2b8ce56`, 2026-10-30 (79/79 exact checks) | **executed** on v2.40.0: `s10a_F` (2026-11-10, no comparison step) and `s10ab_sweep` (2026-11-11: 60/79; the other 19 check a workstation path) | — |
| Figure S10 C | static (its pins: 4 columns, every key registered) | not available on `1f79d49aa`: no local driver makes panel C | **executed** on v2.40.0, 2026-11-11 (`s10c_denoise`, `s10c_segment`): all 18 exact comparisons change 0 voxels, as published | — |
| Tables S1, S2 | from Figures 2–4 | from Figures 2–4 | from Figures 2–4 | Figures #30's rebuild (BFS checkout `1f79d49aa`) leaves both byte-identical |
| Table S3 | as Figure 5 | as Figure 5: all five cases on `1f79d49aa` are byte-identical to `df2b8ce56`'s | as Figure 5 | as Figure 5 |
| Table S4 | from S8–S10 | from S8–S10 | from S8–S10 | The TRIF x1 spot check on `df2b8ce56`, 2026-10-30, stands |
| Graphical abstract | as Figure 3 | static on `1f79d49aa`: `bfs batch` of the F3-L cpsam restored arm, then the #29 Figure 3 stager (on 2026-10-31 this route was not available) | **broken**: the case is in the `fig3_rep` chain (681 cells against 682), but the post's rebuild waits on the Figure 3 assembly (exit 139) and on the `fig4_rep` chain | Job runner, through the Figure 3 regeneration (`defadd9e6`) |
| Figure S11, Video S1 | not applicable: screenshots and a video of an assistant session, with no BFS processing | not applicable | not applicable | — |

**Four things a reader on main needs to know.**

- **The Figure 2–4 segmentation pins need converting.** They are two-column CSVs, and `bfs batch`'s first step
  refuses them (`missing columns ['Stage', 'Description']`); the same check exists at `f30b1d277`.
  `fig2_h2b/verification/run_it_yourself/four_columns.py` converts them. On `df2b8ce56` the converted copies pass the
  migration and `tune analyze` (`four_columns_check_df2b8ce56.out`), and every four-column pin here passes the
  migration as it is (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/migrate_pins_df2b8ce56.out`). On `1f79d49aa` the
  converted copies pass the static checks (Figure 2: 24 copies, Figure 3: 16, Figure 4: 40; each guide's
  `verification/` holds the record). `bfs tune analyze` was not rerun on `1f79d49aa`.
- **The Beaker image is the latest release's.** Since 2026-11-07 `beaker_run.py` resolves the newest BFS release
  and uses its image (`image` uploads it once per release; [BEAKER.md](common/BEAKER.md#the-image)). The runs
  recorded on 2026-10-31/11-01 used main `df2b8ce56` (`--image derekt/bfs2-gpu-main-df2b8ce56` repeats them
  exactly). The first image, `568fced4e`, predates #864, so its TensorRT fp16 export is the one #864 replaced. The
  regen queue pins v2.40.0 (`derekt/bfs2-gpu-v2-40-0`, and its `-cpfix` variant for the Figure 7 feature routes).
  On 2026-11-12 the newest release is v2.41.0 (`b41d11e6e`), whose `bfs2/` equals `1f79d49aa`'s and which holds
  #904, so CellProfiler features need no `-cpfix` image on it. Whether Beaker holds a v2.41.0 image was not checked.
- **#900 changes z-attenuation for the paper's own preprocessing pins.** Where a pin has no `zatt_debris_mask`,
  `zatt_debris_clamp_fit_end` or `zatt_trust_crop_extent` row, main's migration fills it with True. A rerun of the
  Figure 1B, 2 or 3 preprocessing with the original pins can therefore differ in z-attenuation on main. The
  `regen_main/preprocessing/pins/*_main.csv` pins and the S1 compat CSVs set the clamp off. Those main pins also set
  `denoise_use_tensorrt=False` (eager fp32, as the published runs), against the 2026-11-09 rule that reruns keep
  TensorRT. That choice is open for the authors.
- **`D:\BFS_tracking_figure` moved to VAST on 2026-11-09** ([above](#the-moved-tracking-folder)). The guides'
  commands now read it from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`.

### Route status on 2026-10-31 (`df2b8ce56`; Beaker 2026-10-31/11-01)

This is the table as it stood on 2026-10-31, kept as the record of that date. Row labels are as they were then: the
draft manuscript of that date numbered Figure 6 as S11.

Each guide's "Run it yourself" section now targets BFS main `df2b8ce56` (v2.39.0) and opens with a route-status
table. This is its summary, one line per figure. Every cell is one of four kinds:

- **executed on GPU**, with the date, commit (for Beaker, the image's commit) and outputs;
- **CPU-checked only**: `bfs tune analyze` and the CSV checks, repeated on `df2b8ce56` on 2026-10-31 with the same
  findings as on `f30b1d277`;
- **planned only**: a Beaker dry run, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.out`;
- **not available**, with the reason.

The last column lists GPU runs made outside the three routes, by the job runner, a script or a harness.

| Item | GUI | Headless (`bfs` CLI) | Beaker | Ran on GPU outside these routes |
|---|---|---|---|---|
| Figure 1 | CPU-checked only | **executed on GPU** (panel B preprocessing, as Figure 2's F2-L route, 2026-11-01, `df2b8ce56`) | **executed on GPU** (panel B preprocessing, as Figure 2's F2-L route, 2026-11-01, image `df2b8ce56`) | Panel C's tracking and panel D are the Figure 5 and S10 reruns below |
| Figure 2, S2 | CPU-checked only | **executed on GPU** (F2-L preprocessing, 2026-11-01, `df2b8ce56`); segmentation CPU-checked only, and its pins must be converted with `four_columns.py` | **executed on GPU** (segmentation, one group, 2026-10-31, image `df2b8ce56`: 478 of 479 nuclei matched against the job runner; F2-L preprocessing, 2026-11-01: raw crop, black reference and z-attenuation byte-identical to the workstation run, [run](regen_main/beaker/README.md)) | Job runner: all 400 masks, 2026-10-29, main `defadd9e6` ([regen_main](regen_main/README.md#results-of-the-republish-run)) |
| Figure 3, 3E/F companion, S4 | CPU-checked only | **executed on GPU** (F3-L preprocessing, 2026-11-01, `df2b8ce56`); segmentation CPU-checked only, `four_columns.py` as for Figure 2 | **executed on GPU** (segmentation, one group plus S14/S24, 2026-10-31/11-01: 11,288 of 11,289 cells matched; F3-L preprocessing, 2026-11-01, the ND2 uploaded from the workstation: raw crop, black reference and z-attenuation byte-identical to the workstation run, [run](regen_main/beaker/README.md)) | Job runner: all 400 masks, 2026-10-29/30, `defadd9e6` |
| Figure 4, 4G/H companion, S6 | CPU-checked only | CPU-checked only; `four_columns.py` as for Figure 2 | **executed on GPU** (one arm plus S14/S24, 2026-10-31/11-01: 11,331 of 11,336 cells matched, [run](regen_main/beaker/README.md)) | Job runner: 404 masks, 800 cases scored, 2026-10-29/30, `defadd9e6` |
| Figure 5 | CPU-checked only (Track-page parity test on `df2b8ce56`) | **executed on GPU**, track stage: 2026-10-31, `df2b8ce56`, Table S3 cases `T3_3` and `T3_4` | **executed on GPU** (the plotted tracking, as Table S3's rejoin fix, 2026-10-31, image `df2b8ce56`); from raw not run: it needs ~1,030 GiB of workspace storage at its peak, against 825 GiB free ([why](regen_main/beaker/README.md#routes-not-run)) | Script `run_tracking.py` (the plotted run): 2026-10-31, `df2b8ce56`; 44/44 legend numbers equal |
| Figure 6 (manuscript S11) | **executed on GPU** (window T95–T115, 2026-10-27, `172e3ef74`) | **executed on GPU** (both arms, 2026-10-27/28, `172e3ef74`; segment and track again 2026-10-30/31, `df2b8ce56`) | **executed on GPU** (window, 2026-10-28 on image `568fced4e` and 2026-10-31 on `df2b8ce56`; full denoised arm, 2026-11-01 on `df2b8ce56`: 25,815 of 25,836 masks matched, 384 tracks against 382, [run](regen_main/beaker/README.md)) | HOCT on the `df2b8ce56` masks, 2026-10-31 |
| Figure 7 (features) | not run as a GUI session. The Features page makes the same `run_features` calls as the driver | not available: `bfs batch` measures only the mask folder's own stage. The same API calls ran headlessly on GPU through `fig7_mitotic/verification/run_features_8816.py`, 2026-11-06/07, `978553873` | not available (no `bfs batch` step) | — |
| Figure S1 | CPU-checked only | **executed on GPU** (2026-10-31, `df2b8ce56`, with the compat rows, the label-free move and `--force`) | **executed on GPU** (all three runs, 2026-10-31, image `df2b8ce56`, the ND2 copied into the workspace; CPU stages voxel-identical, [run](regen_main/beaker/README.md)) | MegaSeg runner, 2026-10-31 |
| Figure S3 | not available (scripts outside BFS) | not available (scripts outside BFS) | not available | Edge-metric scripts on the regenerated masks, 2026-10-30 |
| Figure S5, perimeter review | not available (scripts outside BFS) | not available (scripts outside BFS) | not available | Edge-metric scripts, 2026-10-30 (F3-L-S18 with `BA_GPU_CAP_GB=32`); page 3 rescored on CPU |
| Figure S7 | not available (no CTC mode in the app) | not available (benchmark harness) | not available | Harness rerun of all 38 sequences, **on CPU** by design, 2026-10-30, `df2b8ce56` |
| Figures S8, S9 | not available (benchmark harness) | not available (benchmark harness) | not available | Spot checks with the archived harnesses, 2026-10-30, `df2b8ce56` |
| Figure S10 A/B | CPU-checked only | **executed on GPU** (the October sweep, `scripts/benchmark_performance.py` → `bfs segment`/`bfs preprocess`, 2026-10-30, `df2b8ce56`) | **executed on GPU** (variant F, 2026-10-31, image `df2b8ce56`: 181/181 nuclei and 198/198 cells matched, [run](regen_main/beaker/README.md)) | — |
| Figure S10 C | CPU-checked only | CPU-checked only (not rerun) | not available (not planned) | — |
| Tables S1, S2 | from Figures 2–4 | from Figures 2–4 | from Figures 2–4 | from Figures 2–4 |
| Table S3 | as Figure 5 | as Figure 5 | **executed on GPU** (rejoin fix, 2026-10-31, image `df2b8ce56`: `tracking_data.json` byte-identical, [run](regen_main/beaker/README.md)) | as Figure 5 |
| Table S4 | from S8–S10 | from S8–S10 | from S8–S10 | TRIF x1 spot check, 2026-10-30 |
| Graphical abstract | not available (job runner) | not available (job runner) | not available | Job runner, through the Figure 3 regeneration |

## Raw inputs and producing code

**Raw inputs that are public, and those on local drives only.**

- **Public on S3.** The FMS acquisitions:
  - F2-H (`643/…`), which is also Figure 1 panel C and F3-H;
  - F3-L (`886/…`);
  - the S1 TOM20 ND2 and its black reference `br_20260622.nd2`;
  - the S10 ND2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/s3_head_2026-10-31.out`);
  - the F2-L ND2 (Figure 1 panel B, Figure 2, Figure 4) and the black references `br_20251118_Nikon1.nd2`,
    `br_20251119_Nikon1.nd2` and `br_20260428.nd2`, found by an FMS File Name search on 2026-11-01 (URLs in
    [`datasets.csv`](datasets.csv) and the Figure 2 and 3 guides).

  The cluster gets HTTP 403 from these URLs, so a Beaker run uploads copies from a workstation.
- **Public elsewhere.** The CTC data, at celltrackingchallenge.net.
- **Public since 2026-12-09.** The paper's data release, `s3://allencell/aics/bfs2_segmentation_tracking_datasets/`: the raw files above, the Figure 5
  lattice series (200 stitched OME-TIFFs, 770 GB, and its OME-Zarr store), the Figure 6 OME-Zarr and the processed
  inputs the tiers read, at their archive paths (`BFS_paper_2026/<path>` on VAST is `<path>` there). The 7 sources
  that are still not public are listed in
  [`public_data_manifest_README.md`](public_data_manifest_README.md#sources-not-yet-public-not_public_yet).
- **On VAST only.** What the release leaves out (`BFS_paper_2026_not_released`; [above](#data-the-vast-archive)). Since 2026-11-09 the Figure 5 tracking inputs that were under
  `D:\BFS_tracking_figure` are on VAST as well ([above](#the-moved-tracking-folder)).

**Where the producing code is.** I checked each commit on 2026-10-27 with `gh api repos/derekthirstrup/BFS/commits/<sha>`
and with `git merge-base --is-ancestor <sha> origin/main`. The archive branches are recorded in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`, and the local-only commits in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/github_commits.out`.

| Commit | Used for | On GitHub | On main |
|---|---|---|---|
| `ef0a2c2b37f9` | Fig 2–4, S2–S4 masks | **yes**, branch `archive/fig2-4-ef0a2c2b`, pushed 2026-10-27. The Fig 2, 3, 4, GA and S5 guides say so. | no |
| `8ec5ffe75`, `14a93ff8b` | Fig 5 / Table S3 tracking | **yes**, branches `archive/fig5-tableS3-8ec5ffe75` and `archive/fig5-tableS3-14a93ff8b`. Both are also in PR #842's history (its branch `fix/tracked-mask-lineage-consistency` is deleted). | no (`2f8bea617` is the squash) |
| `fb976f7e7`, `7285986cf`, `e29bda9bc` | S9 out-of-core runs | **yes**, branches `archive/s9-ooc-fb976f7e7`, `archive/s9-ooc-7285986cf` and `archive/s9-ooc-e29bda9bc`. Earlier on 2026-10-27, before they were pushed, the commits API answered HTTP 422. | no |
| BFS `175cfb187`, `dd9e9218` | S7's BFS columns until 2026-11-11 (38 sequences; TRIF) and the September CTC tables. Since figures #27 the published S7 BFS column is main `1f79d49aa`'s | **no: local only, not on GitHub (author decision pending).** HTTP 422. They are on local branches of `C:\dev\BFS_main_local_github_runners\BFS` (`exp/combined-r6`, `exp/fixes-on-780` and others). | no |
| figures `4011961` | S3/S5 boundary-alignment reduction (source of record) | **no: local only, not on GitHub (author decision pending).** HTTP 422. Only the local branch `backup/boundary-alignment-v2-prerebase` of `C:\dev\bfs-paper-figures` holds it. | no (figures `origin/main`) |
| `11d392c0e`, `91bb54089`, `dff9f7f9d` | S8 runs (A–I ladders; J–L 1 Tvox job) | yes | no |
| `ba24b6827` | two files patched into the S1 2.34.0 venv | yes | no |
| `c5351fe12`, `2f8bea617`, `3775e399a` | F2-L preprocessing; Fig 5 PR #842 merge; v2.37.2 | yes | yes |
| `978553873` | Fig 7 feature tables (checked 2026-11-07) | yes | yes |
| figures `338bd72` | Fig 7, its classifier tables and its publication in `figures/` (checked 2026-11-10) | yes, PR #13 branch `feat/figure7-denoising-classifier` | no (PR open) on 2026-11-10; **yes** since 2026-11-11, on figures main via #13 (merge commit `29ccf43`) |
| `defadd9e6`, `df2b8ce56`, `f75a19f2c`, `1f79d49aa` | Fig 2–4, S2–S6 masks; Fig 6 v23 masks; Fig 6 v23 tracking (#903); S7 and the 2026-11-11 reruns (checked 2026-11-12) | yes | yes |
| `4b66ae47c` | S9's 1.06-Tvox H200 point; the S11 screenshots | yes | yes |
| `cf593eaf4` | Fig 5 from raw, run 2 (2026-11-09; `f0dec5b6e` + #900 + #902) | no: HTTP 404 on 2026-11-12; only in the local clones | no; #900 and #902 reached main as `10021906b` and `c19af91cd` |
| `d41ef7154` to `a16db1a7d` | The seven Fig 6 stock-model tracking runs (the curated lineage's inputs and the stock-model arms): the main commits whose tracker re-makes their tracked masks and lineage byte for byte. From #848 (`60d807851`) they differ by design ([fig6_liberali](fig6_liberali/README.md#the-stock-model-tracking-runs-which-bfs-re-makes-them); checked 2026-12-05) | yes | yes |

The CTC benchmark tables behind S7 have their own reproduction in [ctc/](ctc/README.md).
[`regen_main/`](regen_main/README.md) explains why main's Figure 2–4 masks differ from the published ones. It also
documents the republish run that regenerates them on BFS main `defadd9e6`, which contains #857 (the published ROI
box) and #864 (TensorRT engines that match PyTorch; the published raw-stack cpsam, cpsam_v2 and cpdino-vitb masks
came from an fp16 overflow in the published engines).

- **The republish is complete.** Its results are in bfs-paper-figures PR #17, merged as `4955410`.
- **What the Figure 2–4 guides describe.** The published data. The S3 and S5 regeneration is added to the
  [Figure 2](fig2_h2b/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30) and
  [S5](supp_s5_cell_boundary/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30) guides.
- **The other figures and tables** were rerun on main `df2b8ce56`, current main on 2026-10-31, and Figure 5,
  Table S3, S1 and S7 again on `1f79d49aa` on 2026-11-11
  ([`regen_main/MAIN_2_39_RERUNS.md`](regen_main/MAIN_2_39_RERUNS.md)).

## Packaging

The guides cite environment records (`env/`) and copies of the original scripts that the repository's ignore
rules exclude: `*.log`, `build/`, `lib/`, `ENV/` (which matches `env/` under `core.ignorecase=true`) and
`original_scripts/`. [`.gitignore`](.gitignore) in this folder re-includes them, so a clone has every file a guide
cites in git. Only `__pycache__` stays out. [`.gitattributes`](.gitattributes) stores the recorded CSV, TSV and
`.out` files that stayed in git byte for byte, because the checks compare against those bytes and many of them are
CRLF.

**Records moved to VAST (2026-11-16).** The recorded run outputs (`*.out`, `*.log`, `*.diff`, evidence images), the
drive listings of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/filelists/`, the clean-shell re-run logs of `verification_all/` and the
past runner and compare scripts of `regen_main/` were moved out of git: 1,433 files, 35.4 MB. They are at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/`, at the same paths they had
in this repository at commit `4074fbfcf`, with a `SHA256SUMS` and a `README.md`; every file was copied from its git
blob and read back by sha256. The guides cite each by that VAST path. Records that kept scripts read (comparison
baselines, pins, manifests, expected-hash files and the archived tool copies `tool_copies.py` checks) stayed in git.
The 2026-10-27 audits that found the gaps are in [`verification_all/SUMMARY.md`](verification_all/SUMMARY.md)
("Completeness") and [`verification_all/SUMMARY2.md`](verification_all/SUMMARY2.md).
