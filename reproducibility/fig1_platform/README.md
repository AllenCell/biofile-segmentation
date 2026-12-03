# Figure 1 (platform): workflow, restoration stages, segmentation/classification/tracking examples, throughput

**What the figure is.** Four panels, built by `bfs-figures figure-1`
(`src/bfs_figures/workflows/figures/figure_1.py`; today in AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`, earlier in bfs-paper-figures):

| Panel | What is drawn | Committed input (figures repo) | Where it came from |
|---|---|---|---|
| A | Workflow schematic: Read → Restore → Segment → Measure → Classify → Track → Plugins → Export | none (constants `STAGES` in `library/visualize/platform_panels.py`) | Stage order matches `bfs2/config/stages.py::PIPELINE_STAGES` (preprocess, segment, features, classify, track, plugins, postprocess) |
| B | Oblique 3D maximum projections of one field through four saved preprocessing stages, H2B (C1, upper) and CAAX (C0, lower) | `data/platform_examples/restoration_{,caax_}{raw,blackref,depth,denoised}_volume.npz` (8) + `metadata.json` | Low-irradiance Figure 2 scene **F2-L-S21** (`3500008568_20260501_25_5_S21`, T0001), stage TIFFs in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/single_tp_3500008568_20260501_25_5/preprocessed/` |
| C, fluorescence | Native XY plane z = 100 (50 µm) and 3D views: H2B + CAAX, nuclear and cell instances | `nikon_platform_xy.npz`, `nikon_{h2b,caax}_volume.npz`, `nikon_{nuclei,cells}_3d.npz`, `nikon_platform.json` | High-irradiance Figure 2 acquisition, scene S0 (`3500008161_20251118_Nikon1_25.23_40.6_S0`), project `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` |
| C, classification | Native XY plane z = 76 (38 µm) and 3D nuclei coloured by predicted phenotype | `nikon_classifier_xy.npz`, `nikon_classifier_h2b_volume.npz`, `nikon_classifier_nuclei_3d.npz`, `nikon_classifier_phenotypes.csv`, `nikon_classifier.json` | Same acquisition, scene S8; random-forest predictions in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/CAAX_FineTuning/classification/predictions.csv` |
| C, tracking | Lineage forest neighbourhood of the Figure 5 BFS run, family of track 11, division 11 → 147/148 at T104/T105 and three native-plane crops | `data/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/{candidate_tracking_data.json.gz,exclusion_transfer.csv}`, `platform_division.{npz,json}` | The plotted Figure 5 tracking run (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2`), documented in `../fig5_lattice/README.md` step 3 |
| D | Nuclei + cell inference speedup of 8 configurations over variant A (v53) | `data/performance/results.csv` (12 rows; the 8 `segment` rows are drawn) | Single-stack benchmark, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` (2026-08-26). Since figures #15 (2026-10-30) panel D draws the October 22 control instead: 7 configurations, 11 rows ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)) |

The checks below were made against the earlier private figures repository, `derekthirstrup/bfs-paper-figures`, PR #8,
branch `docs/manuscript-review-sync`, head **958e372ae92762d2ba15a16d0a063737fad42f5e** (2026-10-27); today's figures
repository is AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`. In the earlier repository the published artwork was provenance version 53 of
`figure_1` (built 2026-10-27 21:02 UTC at `995c91b`). The PDF bytes were last changed in `1e8265a` (2026-10-23); the
v53 rebuild produced the same bytes.

**This figure contains no accuracy claim.** The masks, class colours and lineages in C are model outputs shown as
examples. Panel D is a timing comparison; the legend says so.

> **Note (2026-11-12).** The figures-repo paragraph above, the tier 1 result and the panel D sections describe v53 at
> `958e372` (2026-10-27). The page published on bfs-paper-figures main (`b9e05d5`) is now provenance version 65,
> `figure_1.pdf` `8dec0673…`: since figures #15 (`a07d6f8`) panel D reads the October 22 throughput control, and
> nothing else changed. The status of every panel and route on BFS main `1f79d49aa` is in
> [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12) below.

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
| Figure 1 | `bfs-figures figure-1`, 59 s; with the comparison: `FIGREPO=… bash verification/tier1/run.sh` | **No stager for panels B and C** (restoration volumes, meshes, phenotypes). CPU scripts `verification/tier2/t2_reextract.py`, `t2_meshes.py`, `t2_classifier_replay.py`, `t2_params.py` and `t2_sources.py` on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/single_tp_3500008568_20260501_25_5` (panel B, F2-L-S21), `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640` (panel C, S0 and S8) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/{CAAX_FineTuning,Tom20_str,bfs_3.14t_ProcessingTest,single_tp_3500008568_20260501_25_5}` (the files `data/platform_examples/metadata.json` names). Panel C tracking: the `figure_5` stager ([Figure 5 guide](../fig5_lattice/README.md#regenerate-three-tiers)). Panel D plots the October 22 run: S10's row ([performance guide](../performance/README.md#regenerate-three-tiers)). `verification/tier2/t2_perf_logs.py` re-derives the August run that the earlier versions plotted, which was not archived | Beaker `fig1_panel_b` (panel B), `fig1c_segment` and `fig1c_classify` (panel C), `tableS3_cases` (panel C tracking); headless as in [Run it yourself](#run-it-yourself-gui-and-headless). ND2s from S3. Main cannot reproduce the published panel C phenotypes (#893) |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_1.pdf` = `.ai` | `908e571c6b0aacab509c721691612d62fbbd756322bb5e6268e1af138697cabb` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figure 1: `fig1_panel_b` and `fig1c_segment` were collected, `fig1c_classify` was collected but its post step exited 1, `tableS3_cases` (panel C tracking) was collected but both its post steps exited 1, and the S10 routes behind panel D were collected. The `1f79d49aa` S10 A/B workstation rerun's result is not recorded here. Those results have not been compared in this guide yet.

Current BFS main is `1f79d49aa` (v2.41.0). The rest of this guide was written against figures PR #8 `958e372`
(2026-10-27) and BFS main `df2b8ce56` (2026-10-31). Where they disagree, this section is current. Its checks are in
[`verification/main_1f79d49aa/`](verification/main_1f79d49aa/). They ran on the CPU, ran no BFS stage, and built,
staged or published no figure.

**What is published.** bfs-paper-figures main `b9e05d5` has `figures/figure_1.pdf` sha256
`8dec067363b0c49c965c2371473f59e9d579f531b227d27530e102c39460e9c1`. This is provenance version 65, built
2026-10-30 22:21 UTC at `5526b2c`.

- **What changed since v53 (`595f5056…`).** Only `data/performance/results.csv` (`0fa215a0…` → `4282e4f6…`),
  from figures #15 (`a07d6f8`, 2026-10-30). The other 24 inputs are byte-identical.
- **Panel D now** draws the seven segmentation configurations A–G of the October 22 control:
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022`, BFS `2f8bea617`, native Windows. The legend's folds are 28.4 (A/F), 3.18 (E/F
  inference) and 2.46 (E/F wall). Variant H is gone, because `seg_compile_model` was removed.
- **Other builds.** Versions 58–65, built at eight figures commits (`c7eb03e` to `5526b2c`), all wrote
  `8dec0673…`. So did version 66 in figures #30 (2026-11-12 02:38 UTC, `a7faaed`), built on the Figure 5 tracking
  from `1f79d49aa`.

| Panel | Published version built from | Reruns on main, and what they gave | What remains |
|---|---|---|---|
| A | Constants `STAGES` in `platform_panels.py` | Nothing to run | Main now has an eighth stage, `profiling`, between classify and track (#877, `4019cf7cf`). Panel A does not show it. This is figure content, for the authors |
| B | The 8 S21 stage TIFFs of `run_20260624_163345_98844736`. The run's provenance record names BFS 2.22.3 @ `c5351fe1` ([Figure 2 guide](../fig2_h2b/README.md)) | Beaker `fig1_panel_b`, image `bfs2-gpu-v2-40-0` (v2.40.0), 2026-11-09, pin `F2-L_main.csv`. **6 of 8 byte-identical**: raw, black reference and z-attenuation in both channels. Both denoised files differ. Figure 2's `fig2_F2L_pre` gave the same 8 hashes (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/beaker_v2.40.0_panel_b.out`). Not run on `1f79d49aa` | The denoise backend needs a decision (below). Re-staging from a rerun is refused (below) |
| C, fluorescence and classification | S0/S8 crops of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning`, masks from BFS 2.30.1 (2026-08-09), features and classification from 2.31.0 (2026-08-25) | Beaker `fig1c_segment` then `fig1c_classify` (attempt 2) on v2.40.0. Masks, published → rerun: S0 nuclei 310 → 303 (300 matched, mean IoU 0.966), S0 cells 332 → 329 (323, 0.950), S8 nuclei 354 → 353 (350, 0.980), S8 cells 385 → 386 (383, 0.973). Same predicted class on 319 of 323 matched S0 cells (98.8%) and 376 of 383 S8 cells (98.2%) (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/beaker_v2.40.0_panel_c.out`) | On main the published phenotypes cannot be reproduced even on identical masks, because of #893 (below) |
| C, tracking | The Figure 5 run of 2026-10-22 (`8ec5ffe75`) | Three runs write the same `candidate_tracking_data.json.gz`, `920d2ed8…` (published `166c8b40…`): `1f79d49aa` (2026-11-11, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/T3_1_rejoin_fix_main`), `df2b8ce56` (10-30) and Beaker v2.40.0 (11-10). `exclusion_transfer.csv` is identical in all three. **The division example is unchanged.** The selection replays to 11 → 147/148 with the same frames, planes, crops and centroids, and the run's T0104/T0105 tracked masks are byte-identical to the ones the crops were cut from (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/division_replay.out`). Figures #30 restages this tracking and rebuilds Figure 1 with the same PDF | Merging #30 is a publication decision (a figure freeze is under discussion) |
| D | The October 22 control on `2f8bea617` | **`df2b8ce56`** (10-30): all 79 exact checks pass, every inference time is 3–23% shorter, B's speedup goes from 1.72 to 2.16, and the other speedups move by ≤ 2.3% ([S10 rerun](../regen_main/MAIN_2_39_RERUNS.md#figure-s10-ab)). **Beaker v2.40.0** `s10ab_sweep` (L40S, 11-11): inference 8.6–13.9% slower for A–G, and S10 panel A's order is the same (`D:\BFS_regen_beaker_20261108\posts\s10ab_sweep_1.out`). Its 19 failed checks are all the per-step check "ran bfs2 from main_now", which names the workstation tree and cannot pass in the image. **`1f79d49aa`**: attempt 4 of the A/B rerun is running on the workstation now | The `1f79d49aa` result. Re-staging needs the S10C arms (below) |

**Commits since `df2b8ce56`, and whether they can change a Figure 1 route.** Between v2.40.0 (`af631657c`, the
Beaker image) and `1f79d49aa`, `bfs2/` changed only in #897, #900, #902 and #903.

| Commit | Can it change Figure 1? | Why |
|---|---|---|
| #893 `398230989`, exact 3-D GPU ConvexArea/Solidity/FilledArea | **Yes: panel C phenotypes** | The published feature table has the pre-#893 values: `cp_Solidity` equals `cp_Extent` for 7,253 of 7,253 nuclei and 7,809 of 7,809 cells. 8 of the classifier's 300 inputs are columns #893 corrected, and no row restores the old values (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/features_893_check.out`). v2.40.0 contains #893, so the Beaker phenotype agreement above includes it. `df2b8ce56` predates it |
| #900 `10021906b`, z-attenuation debris clamp | Panel B, but only with the paper pin | The clamp runs only when `zatt_debris_mask` and `zatt_debris_clamp_fit_end` are both on. `F2-L_main.csv` sets both off. The paper pin has neither row, so `bfs batch` migrates in the registry defaults (`True`, `True`), and that route can change again |
| #902 `c19af91cd`, `selfcal_reference_tp` | No | Its default is blank, and it only applies to `denoise_method=selfcal`. Panel B uses `constant` |
| #903 `f75a19f2c`, `track_reclaim_lag_frames` | No | Its default is 0. The Figure 1C tracking is the same on v2.40.0 and on `1f79d49aa` |
| #879 `983639877`, #882 `b1f202f0a`, 2-D images | No | Panel C uses `3d_flows`, and its request builds with `use_3d=True` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/route_check.out`) |
| #877 `4019cf7cf`, profiling stage, embeddings | Panel A content only | `emb_enabled` defaults to `False`. Every route passes `--stages` explicitly |
| #872 `fe77caf1f`, CP3 GPU pinning; #873 `a591df14a`, RAM budgets; #880 `b7631c8e3`, TIFF crop box; #894 `978553873`, 3.14t guard; #897 `3de5d04b2`, classifier benchmark | Not expected to | They change device choice, scheduling, TIFF-folder inputs (panel B reads an ND2 and panel C reads existing crops), 3.14t installs, or a command no route calls. v2.40.0 contains all but #897 |

**Parameter keys on `1f79d49aa`** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/route_check.out`).

- **Format.** All four CSVs the routes feed to `bfs batch` (the two panel B pins and the two panel C CSVs) have the
  four columns in every row, so none needs `four_columns.py`.
- **Rows the registry lacks.** The CSVs have 58, 58, 59 and 12 such rows. `migrate_params_csv` removes 48 of each of
  the first three as legacy rows.
- **The rows left over** do no harm:
  - `seg_compile_model`, `seg_nellie_label_level`, `denoise_black_offset`, `track_async_io`, `track_io_workers`,
    `track_use_features` and the `plugin_spheroid_*` rows are named nowhere in `bfs2/`;
  - `seg_workers` is only written, by `api.py`;
  - `preproc_output_folder` is read only by the Visualize page;
  - `tp_start`/`tp_end`/`num_timepoints` (panel B pins only) are the run's own `1`/`1`/`1`. `bfs batch` reads
    `tp_start`/`tp_end`, and the file list says the same.
- **Registry.** Main added 43 rows since `df2b8ce56`, changed no default and removed none. Every request builds, so
  every enumerated value the requests validate is valid.

**Routes.**

| Route | Tier | Status on `1f79d49aa` | Evidence |
|---|---|---|---|
| Rebuild from the frozen figures data at figures main `b9e05d5`; expect `8dec0673…` (Tier 1 below, same commands) | 1 | valid_static. The commands and the `images` extra exist at `b9e05d5`. Not rebuilt here (the figure freeze, and the benchmark running). Versions 58–66 all wrote `8dec0673…` | `figures/provenance/figure_1.json` at `b9e05d5` and in #30 |
| Rebuild on the `1f79d49aa` Figure 5 tracking (figures #30) | 1 | verified_on_main: v66 = `8dec0673…` | #30 provenance; `division_replay.out` |
| Panel B, `bfs batch --stages preprocess` with `F2-L_main.csv` (Run it yourself) | 2 | fixed: the command had named the paper pin, which main migrates to the debris clamp. Valid_static on `1f79d49aa`: 4 columns, preprocess request builds, and #900/#902 are not reached | `route_check.out`; `beaker_v2.40.0_panel_b.out` |
| Panel B, GUI | 2 | valid_static. Every label exists; no GUI session was run | `route_check.out` |
| Panel B, Beaker `fig1_panel_b` | 2 | Ran on v2.40.0, not on a `1f79d49aa` image: 6/8 byte-identical | queue row in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md` |
| Panel B, re-stage the 8 volumes from a rerun | stager | not_available. `scripts/stage_figure1_restoration.py` refuses any source whose sha256 differs from the approved recipe (`b700db30…`), and both denoised sources change on every rerun. No figures #29 stager covers these entries: `stage_s1_from_run.py` keeps them as published | figures repo scripts |
| Panel C, `bfs batch --stages segment` / GUI | 2 | valid_static: the CSV loads and builds a `3d_flows` request. Add `seg_tile_grid,cellpose` | `route_check.out` |
| Panel C, `--stages features,classify` / GUI | 2 | valid_static, but it does not reproduce the published phenotypes on main (#893) | `features_893_check.out` |
| Panel C, Beaker `fig1c_segment` → `fig1c_classify` | 2 | Ran on v2.40.0, with the results in the panel table above. Its post step exits 1 because it reports "DIFFERS"; it did not crash | `beaker_v2.40.0_panel_c.out` |
| Panel C, re-stage the `nikon_*` files | stager | not_available. `scripts/stage_nikon_platform_volumes.py` has `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` fixed in its code, and it asserts that the classifier replays the published `predictions.csv` exactly. No #29 stager exists for it | figures repo `origin/main` |
| Panel C tracking, the Figure 5 route on `1f79d49aa` | 2 | verified_on_main | `D:\BFS_repro_main_20261111\fig5\compare\summary.md`; `division_replay.out` |
| Panel C tracking, Beaker `tableS3_cases` | 2 | Ran on v2.40.0 with the same JSON. broken_open for a new plan: its inputs under `D:\BFS_tracking_figure` have moved (below) | `beaker_v2.40.0_panel_c.out`; `sources_exist.out` |
| Panel C tracking, #29 `stage_fig5_from_run.py` | stager | It writes both tracking inputs, and #30 used it | figures #30 |
| Panel C division crops (`scripts/stage_platform_division.py`) | stager | Not needed on `1f79d49aa`: the selection and both masks are unchanged. The script reads the 10-22 masks at their old `D:` path | `division_replay.out` |
| Panel D, the S10 A sweep ([performance guide](../performance/README.md)) | 2 | valid_static. The `1f79d49aa` run is in progress | performance guide |
| Panel D, #29 `stage_s10_from_run.py` | stager | broken_open for a `1f79d49aa` run folder. The stager also requires the seven S10C denoise arms and four segmentation arms, which have never been rerun on main (they ran on Beaker v2.40.0 only) | #29 `scripts/stage_s10_from_run.py` |
| The 6 `metadata.json` entries no figure draws: `fluorescence_channels`, `nuclei`, `cells`, `label_free_brightfield`, `label_free_nuclei`, `label_free_cells` | — | not_available. Figure 1 reads `metadata.json` but draws only its 8 `restoration_*` entries. These 6 are drawn only by the review script `scripts/review_figure1_dual_channel.py` (`multiscale_detail`). `scripts/stage_figure1_examples.py` builds them from two named run receipts, `provenance_run_20260809_184915_ed95be99.json` (S0 at z = 30, with the cell mask from a training evaluation folder) and `provenance_run_20260828_070953_ec97a823.json` (the S10 scene's label-free virtual channels), and it refuses any other input. `stage_s1_from_run.py` keeps all 14 non-S1 entries (these 6 and the 8 `restoration_*`) as published | figures repo `origin/main` |

**Moved data.** `D:\BFS_tracking_figure` is no longer on D:. It was moved to
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure` (`D:\BFS_repro_main_20261111\_inputs\fetch.sh`).
`platform_division.json` and this guide name the 10-22 run's masks at the old path. Both masks are at the new path
with their recorded sha256 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/sources_exist.out`). Every other source
of Figure 1's staging metadata is where it was recorded.

**Also learned since 2026-10-31.**

- **Panel B's code is recorded.** The Figure 2 guide found it in the run's provenance record: BFS 2.22.3 @ `c5351fe1`.
- **Panel C's crops are traced.** They are the Figure 3 high-power cohort F3-H: BFS v2.30.1 (`5c3108eeb`), pin
  `F3-H_logged_block_v2.30.1.csv`. On main, `F3-H_main.csv` reproduces raw, black reference and z-attenuation byte for
  byte on S00/S01/S10, and the denoised stage within tolerance
  ([preprocessing results](../regen_main/preprocessing/RESULTS.md), §B–C). S08 was not among the compared scenes.
- **Discrepancy 4 is explained.** `predictions.csv` has one row per cell label, and the published cell masks hold 332
  (S0) and 385 (S8) labels. Under `nuclei_by_cell` a nucleus takes its cell's id, so 22 S0 cells and 31 S8 cells have
  no nucleus (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig1_5_s7/dryrun/fig1c_compare_selfcheck.out`).

**What remains, and who decides.**

1. **The panel B denoise backend.** `F2-L_main.csv` denoises in eager fp32 (`denoise_use_tensorrt=False`). The
   preprocessing work chose that because main cannot build the fp32 TensorRT engine the published run used. On the
   F2-L scenes, S21 included, main's fp16 TensorRT engine gives a mean |Δ| of 9.3–11.3 against the published
   denoised stacks, and eager fp32 gives 1.9–2.4 ([RESULTS.md §4.4](../regen_main/preprocessing/RESULTS.md)). On
   2026-11-09 the authors asked that reruns keep `denoise_use_tensorrt=true`. To follow that, set the row back to
   `true` in the project copy of `F2-L_main.csv`; this is the paper pin's value. The authors must choose, and the
   Beaker route and the commands below still carry the eager pin.
2. **Panel C phenotypes on main.** A like-for-like rerun needs a BFS before #893, such as `df2b8ce56`, or a classifier
   retrained on the corrected features. Either is a human decision, and neither has been run.
3. **Panel A and the `profiling` stage**, for the authors.
4. **Panel D.** The `1f79d49aa` S10 A/B result is still pending. Re-staging Figure 1D from a main run folder needs S10
   C on main, or a stager that does not require it.
5. **Route files outside this folder** named `/mnt/d/BFS_tracking_figure` on 2026-11-12 (`regen/routes/fig1_5_s7.yaml`
   `RERUN`, `regen/routes/validation.yaml` `tableS3_rejoin_fix`). They now read the VAST archive (2026-11-16).
6. **Not done here:** a tier 1 rebuild at `b9e05d5`, and `tune_analyze_pins.sh` on `1f79d49aa`. Both wait for the
   benchmark to finish.
7. **No rerun route exists** for the 6 undrawn `metadata.json` entries or for re-staging panels B and C (table above).
   The published volumes and meshes stay the record.

## Tier 1: rebuild from the frozen figures-repo data

The commands below are the same for the current page. Check out bfs-paper-figures main (`b9e05d5` or later)
instead of `958e372`, and expect `8dec067363b0c49c965c2371473f59e9d579f531b227d27530e102c39460e9c1` (v65). The
result table is for v53; this guide has not yet rebuilt v65 itself (see the status section above).

Run in WSL on the workstation (no GPU, no acquisition drive needed):

```bash
cd "$FIGREPO"                            # AllenCell/bfs2-paper-figures at $FIGREPO_COMMIT
uv sync --frozen --extra images          # --extra images is required (scikit-image, tifffile)
uv run --frozen --extra images bfs-figures figure-1      # -> results/<date>/figure_1/figure_1.{pdf,ai,svg}
sha256sum results/<date>/figure_1/figure_1.pdf figures/figure_1.pdf   # compare with the file published at FIGREPO_COMMIT
```

`bash <BFS checkout>/reproducibility/fig1_platform/verification/tier1/run.sh` (with `FIGREPO`, `PUBLISHED` and `OUT`
set; see `EVIDENCE.md`) does this, then compares every output with the published copy
(`compare_builds.py`) and runs the figures repo's own isolated check (`scripts/verify_crm_reproduction.py`), which
copies only `src/` and the recorded data inputs to a temporary folder and rebuilds with F:/D: opens forbidden.

**Result (2026-10-27, this workstation; a past check against bfs-paper-figures `958e372`, before the v65 Figure 1):**

| Output | Published sha256 | Rebuilt | Status |
|---|---|---|---|
| `figure_1.pdf` | `595f5056d1422931be82d588a732cba2897988da046ac9a3921a8e3a0fdf9abd` | same | **byte-identical**; pages pixel-identical at 144 and 288 dpi |
| `figure_1.ai` | same bytes as the PDF | same | **byte-identical** |
| `preview/figure_1.png` | `4b1df7b5…` | rendered from the rebuilt PDF with `publish_figures._render_preview` | **pixel-identical** (1400 × 2245) |
| `figure_1.svg` | `c8dbdcd8…` | `5a12cb2a…` (differs every build) | identical after removing `<dc:date>` and renumbering matplotlib's random `p…`/`m…`/`image…` ids. The SVG is not a journal file. |
| isolated rebuild (`verify_crm_reproduction.py`) | — | `595f5056…` | **byte-identical**, F:/D: reads blocked |

Build time 83–107 s wall, peak RSS 3.7 GB (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/build.log`).

**What byte identity depends on.** The fonts are the Windows Arial files that `bfs_figures.settings.style`
registers from `/mnt/c/Windows/Fonts` (arial/arialbd/ariali/arialbi.ttf, sha256 `5f9f2d81…`, `3680a1bb…`,
`c30c71d6…`, `77a0b63c…`; the same hashes as in `docs/crm-reproduction-verification.json`). The runtime was the
uv venv from `uv.lock` (`fa624b00…`): Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3, scipy 1.18.1,
scikit-image 0.26.0, tifffile 2026.8.23, pypdf 6.16.2, pypdfium2 5.13.0, pillow 12.3.0. The earlier receipt in the
figures repo used Python 3.13.14 and uv.lock `33724792…`. Another font or matplotlib version can change text layout;
it was not tested.

The figure's provenance record has a `bfs` field (2.32.0, `458e2bfe`). It is read from whatever BFS checkout the
build machine has (`library/provenance.py::_bfs_version`), not from the producer of the data. No Figure 1 drawing
module imports `bfs2`.

## Tiers 2 and 3: raw data → BFS runs → the frozen data

Nothing here was re-segmented or re-denoised. Every frozen display asset was rebuilt on the CPU from its archived
source and compared array-for-array (`verification/tier2/`), and every archived source was re-hashed.

### Panel B: restoration stages (F2-L-S21)

1. **Acquisition.** `\\allen\aics\lumenoid\assay_optimization\data\3500008568_Nikon1_20260501\3500008568_20260501_25_5.nd2`,
   black reference `br_20260428.nd2`. These are the low-power Figure 2 inputs; see `../fig2_h2b/README.md`. The ND2
   files were not opened here.
2. **Preprocessing.** One BFS run, `run_20260624_163345_98844736`, log
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/single_tp_3500008568_20260501_25_5/logs/bfs2_20260624_163344.jsonl` (sha256 `b4fbb18c…`). It logs the S21
   stages `save_raw`, `black_reference` (with the per-scene BR projections) and `z_attenuation`. All eight C0/C1 stage
   TIFFs of S21 are dated 2026-06-24 16:35–16:44, inside that run. The log does not record the BFS version or
   commit (as in the Figure 2 guide). The run's provenance record does: BFS 2.22.3 @ `c5351fe1`. The Figure 2 guide
   found it after this section was written.
   - `Raw_Crop` → `BROffsetCorrected_Crop` → `BROffsetCorrected_AttenuationCorrected_Crop` →
     `BROffsetCorrected_AttenuationCorrected_Denoised_Crop`, each `<scene>\<scene>_C{0,1}_T0001.tif`.
   - Native shape 221 × 807 × 917, spacing 0.5 / 0.1625 / 0.1625 µm.
   - The raw and denoised C1 files (`85c9f2eb…`, `0087138b…`) are the same files Figure 2 scores for F2-L-S21
     (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/a12.out`).
   - The staging metadata also hashes `configs\processing_parameters.csv` (`8c8c0f2e…`). That file was modified
     after the run (Figure 2 guide), so it is not proof of the run's settings.
3. **Staging.** `scripts/stage_figure1_restoration.py` (figures repo) reads the approved recipe
   `reviews/figure1-dual-channel/2026-09-23/provenance.json` (sha256 `b700db30…`), refuses any source whose sha256
   changed, and keeps every second voxel in z, y and x (`pages[0::2][::2, ::2]`, no averaging) →
   111 × 404 × 459 uint16, spacing 1.0 / 0.325 / 0.325 µm.
4. **Display** (recorded in `metadata.json`, drawn unchanged): camera elevation/azimuth/roll 8/−65/0°, orthographic
   maximum projection, ray step 0.325 µm. Windows: raw H2B 90–180 and CAAX 90–716 (gamma 0.5); black-reference and
   axial stages H2B 18–80 and CAAX 16–616 (gamma 1.5); denoised H2B 0–60089 and CAAX 0–35660.66 (gamma 1).

**Re-checked:** all 8 source TIFFs, both BR projections and the two z-attenuation QC files (`z_fit_params.csv`,
`z_time_gains.csv`) match their recorded sha256, and
`stage_restoration` run into a temporary folder rebuilt all 8 volumes **array-identical** to the committed npz
(`t2_reextract.out`).

### Panel C: fluorescence (S0) and classification (S8)

**Inputs.** Preprocessed crops of the high-irradiance Figure 2 acquisition
(`3500008161_20251118_Nikon1_25.23_40.6.nd2`), project `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning`,
`preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\<scene>\<scene>_C{0,1}_T0001.tif`
(C1 H2B, C0 CAAX). S0 is 305 × 994 × 916 and S8 211 × 969 × 1033, spacing 0.5 / 0.161888 / 0.161888 µm. How these
crops were preprocessed was not re-traced here; the Figure 3 guide starts from the same project crops
(`../fig3_caax/README.md`). They have since been traced as the F3-H cohort (BFS v2.30.1; see the status section).

**Segmentation** (masks in `segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\<scene>\`).
Two BFS runs on 2026-08-09, each with a receipt in `performance_reports\provenance_run\<scene>\`:

| Scene | Run | Written | Receipt facts |
|---|---|---|---|
| S0 | `run_20260809_184915_ed95be99` | masks 18:53:06; run ended 18:53:07 | success; BFS **2.30.1** installer (`git_commit` null), Windows 11, Python 3.13.13, RTX PRO 5000 Blackwell, CUDA 13.2 |
| S8 | `run_20260809_164000_ae134cf7` | masks 17:00:32; run ended 17:00:33 | same |

Both requests:
- `3d_flows`, downsample 2, anisotropy 3.0885, `use_tensorrt=false`, ROI on (robust), `boundary_mode=reassign`;
- nuclei `C:\dev\BFS2_2.30.1_3.13\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino`, sha256
  `614022963be8…`, which is the Figure 2 fine-tuned cpdino checkpoint (`61402296…` in `../fig2_h2b/README.md`).
  CP −3, flow smoothing z/xy 1/0;
- cells `…\cell\cpsam_20250930_083829`, sha256 `f9807c3daf11…`. CP −4, smoothing 1/0.

The receipts store no output checksums. The mask hashes recorded at staging (`074e0903…`, `49be1e5f…`, `977a4a78…`)
still match.

**Features and classification.** Feature run `run_20260825_073725_bee206bd` (BFS 2.31.0, `FeatureRequest`) wrote
`features\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv`. Classification run
`run_20260825_075550_1a932f34` (BFS 2.31.0) applied `models\random_forest_classifier_20260814_084058.pkl` and wrote
`classification\predictions.csv` (07:55:54). Classes: interphase, telophase, apoptotic, prophase, metaphase,
prometaphase, anaphase.

**What the classifier was trained on.** The pickle names its training annotations (read from its bytes, without
loading it): `C:\dev\BFS_Projects\3500008816\annotations\mitotic_annotations_20260814_083239.csv`, a folder that
no longer exists. The file is on VAST at
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations/mitotic_annotations_20260814_083239.csv`
(sha256 `aab97b92…`, 1,409 objects; copied from `D:\classifier annotations_8816_nikon_mitotic\annotations\`), with
its `.json` export beside it and, since 2026-11-17, its contact-sheet review folder
`contact_sheets/mitotic_annotations_20260814_083239/` (39 files). It covers plate **3500008816**, not the 3500008161
scenes the classifier labels here: 18 scenes, `284_3500008816_20260624_F3_284_S0` to `301_3500008816_20260624_F5_301_S0`
(wells F3–F5); interphase 1,191, apoptotic 70, telophase 50, prometaphase 31, metaphase 28, anaphase 24, prophase 15.
The public data manifest of 2026-11-17 still calls this file "not located" with an unknown scene list
(`annot_8816_mitotic_20260814_083239`); that row is out of date.

**Staging** (`scripts/stage_nikon_platform_volumes.py`, `refresh_platform_examples.py`, with
`uv run --extra images --with scikit-learn==1.9.0`):
- S0 plane 100 for H2B, CAAX, nuclei and cells;
- S0/S8 volumes at every second voxel;
- marching-cubes surfaces at level 0.5, step 2, every label kept;
- S8 plane 76;
- the S8 rows of `predictions.csv` for labels present in the mask (354 of 385).

The plane choices are visual (recorded in the JSON `selection` text).

**Re-checked on CPU** (`t2_reextract.out`, `t2_meshes.out`, `t2_classifier_replay.out`):
- **Array-identical**: all 4 S0 planes, both S0 volumes, and the recorded display limits (0–30260 H2B, 0–29246
  CAAX).
- **Array-identical**: both S8 arrays, the S8 volume and the phenotype CSV (354 rows).
- **Array-identical**: all three meshes (310, 332 and 354 labels), rebuilt with the repo's own
  `stage_instance_surfaces`.
- Visible-class counts at z = 76 for sections ≥ 150 px are interphase 30, telophase 6, metaphase 3, prophase 1,
  equal to `nikon_classifier.json`.
- **Classifier replay** with scikit-learn 1.9.0: class ids are identical and probabilities are exactly equal (max
  difference 0) for S8 (385 objects) and S0 (332). The GPU volume feature equals the mask voxel count × voxel volume
  to < 0.0005 µm³.

### Panel C: tracking and division

The lineage forest and the division example read the frozen Figure 5 run (`candidate_tracking_data.json.gz`,
sha256 `166c8b40…`; `exclusion_transfer.csv`, `dc5ded76…`). Their raw-to-frozen chain is in `../fig5_lattice/README.md`,
step 3.

`scripts/stage_platform_division.py` drops the reviewed exclusions and takes the earliest-ending parent with exactly
two daughters, each with ≥ 5 observations. That is parent 11 → 147/148, the parent's last frame is T104, and 101
divisions qualify. It then crops 256 × 256 px around the three centroids from:
- the lattice images
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0/…_C1_T010{4,5}.tif`;
- the run's tracked masks `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2/tracked/stitched_with_metadata_S0/…_T010{4,5}_tracked.tif`.
  `D:\BFS_tracking_figure` has since moved to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`.
  Both masks are there with their recorded sha256 (checked 2026-11-12).

The planes are z 103, 94 and 103.

**Re-checked:** the selection replays to 11 → [147, 148]. All six crops are array-identical, and each track id is
present in its crop.

### Panel D: throughput benchmark

> **Note (2026-11-12).** This section describes the August run that v53 drew. The published panel D (v58 and
> later) draws the October 22 control (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022`, BFS `2f8bea617`). Its record and checks are
> in the [performance guide](../performance/README.md) and
> [`regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-s10-ab).

**Run.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` (`F:\BFS2_perf_benchmark_20260826`), 2026-08-26 07:57–09:34, native Windows:

- BFS2 **2.31.2** installer, Python 3.14t (free-threaded), venv `C:\dev\BFS2_2.31.2_3.14t\BFS\.venv`;
- torch 2.12.1+cu132, cellpose 4.2.1.1, tensorrt 10.16.1.11, numpy 2.5.2;
- one RTX PRO 5000 Blackwell (GPU 1; `seg_gpu_device(s)=1`);
- `RESULTS.md` records driver 610.47 and CUDA runtime 13.2, and that GPU 0 carried an unrelated job.
  The 22 `gpu_snapshots/*_{before,after}.txt` show GPU 1 at 0–6 % and GPU 0 at 92–100 % in all but one (0 %).

**Input.** Scene `3500008816_20260624_B2_1_S0`, T0001, **label-free predicted channels**:
- nuclei C4 and cells C5, from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/bfs_3.14t_ProcessingTest/preprocessed/LabelFree_Crop/3500008816_20260624_B2_1_S0/…_C{4,5}_T0001.tif`;
- sha256 `57914aa8…`, `fd68346a…`;
- 197 × 810 × 803 voxels.

This is a different acquisition from Figures 2/3.

**Models.**
- Nuclei: `C:\dev\BFS2_2.31.2_3.14t\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino` (sha256
  `614022963be8…`, the Figure 2 cpdino checkpoint).
- Cells: built-in `cpdino` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/Users/derekt/.cellpose/models/cpdino`, `fad0dda2…`).

**Parameters.** One CSV per variant in `configs\seg_<V>_*.csv` (`F:\bfs_3.14t_ProcessingTest\configs\bench\` at run
time). After CRLF→LF each differs from variant A only in the keys its name says (`t2_perf_logs.out`):

| Variant | Changed vs A |
|---|---|
| B | `seg_use_bfloat16=True` |
| C | `seg_roi_enable=True` |
| D | `seg_downsample=2` |
| E | `seg_downsample=2`, `seg_roi_enable=True` |
| F | `seg_downsample=2`, `seg_roi_enable=True`, `seg_use_tensorrt=True` |
| G | `seg_use_tensorrt=True` |
| H | `seg_compile_model=True`, `seg_downsample=2`, `seg_roi_enable=True` |

**What variant A ("Cellpose default") is.** It is BFS's own pipeline with PyTorch fp32, full resolution and no ROI,
on the same models and settings as the other rows:
- `3d_flows`, anisotropy 3.0885, flow smoothing sigma [2, 0, 0] (logged);
- percentile stretch 1–90, batch 32;
- `nuclei_by_cell` harmonization.

It is not the Cellpose package's default settings.

**Numbers.** `t2_perf_logs.py` re-derives every segment row from the logs. For all 8 variants it reproduces the
`nuclei_cellpose_inference` / `cyto_cellpose_inference` timers, totals, speedups and object counts in the frozen
CSV. The frozen CSV equals the archived `results.csv` after CRLF→LF (archived sha256 `a2e38cd5…`, frozen
`0fa215a0…`).

| Variant | Total inference (s) | Speedup | Nuclei / cells |
|---|---|---|---|
| A | 1509.8 | 1.0× | 189 / 241 |
| B | 840.1 | 1.8× | 191 / 242 |
| C | 1352.9 | 1.1× | 181 / 228 |
| D | 282.0 | 5.4× | 175 / 201 |
| E | 105.8 | 14.3× | 176 / 199 |
| F | 34.5 | 43.8× | 176 / 199 |
| G | 476.6 | 3.2× | 190 / 242 |
| H | 129.4 | 11.7× | 176 / 199 |

The legend's 43.8-fold is A/F = 1509.8/34.5 = 43.76. The 3.07-fold is E/F = 105.8/34.5 = 3.067. Each variant ran
once. TensorRT engine builds are excluded from inference time: in F the nuclei engine was loaded from cache, and the
cell engine build is logged separately (`model_compilation completed in 56.39s`).

**Code identity: not recoverable exactly.** See Gaps.

## Run it yourself: GUI and headless

`<repro>` below is this `reproducibility/` folder, from the BFS branch `feat/reproducibility-workflow` (PR #841).
Current main does not contain it yet.

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

> **Superseded (2026-11-12).** This table is the state on 2026-10-31, when `df2b8ce56` was main. For main
> `1f79d49aa`, see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). Since then panel C has
> run on Beaker v2.40.0 (`fig1c_segment`, `fig1c_classify`). The commands below were checked against `1f79d49aa` on
> 2026-11-12 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/main_1f79d49aa/route_check.out`). The panel B command now uses the main pin
> `F2-L_main.csv`.

The commands below target current BFS main `df2b8ce56`. Each cell says what has actually been done with that route.

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| B: preprocess | CPU-checked only (the CSV: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | **executed on GPU** (2026-11-01, workstation, as the Figure 2 F2-L route: the same CSV and file list, which there keep their CRLF line endings; 25/25 scenes) | **executed on GPU** (2026-11-01, image of `df2b8ce56`, the same route, workload `01M6C1DQGDH1F5402ATV7JCH43`). Against the workstation run: raw crop, black reference and z-attenuation byte-identical, denoised correlation ≥ 0.9999975 ([record](../regen_main/beaker/README.md)) |
| C: segment | CPU-checked only (the CSV, as above) | CPU-checked only (same check) | not available (not planned) |
| C: features, classify | CPU-checked only (the CSV, as above) | CPU-checked only (same check) | not available (not planned) |
| C: tracking | see the [Figure 5 guide](../fig5_lattice/README.md#run-it-yourself-gui-and-headless) | see Figure 5 | see Figure 5 |
| D: segment (the S10 sweep) | see the [performance guide](../performance/README.md#run-it-yourself-gui-and-headless) | see S10 | see S10 |

- **Panel B's preprocessing ran on a GPU on 2026-11-01**, headless and on Beaker (above). Against the published
  images it gives the raw crop and black reference byte for byte; z-attenuation and the denoised image differ, because
  the pin predates rows main added later. The [Figure 2 guide](../fig2_h2b/README.md#route-status-on-bfs-main-df2b8ce56-v2390-2026-10-31)
  gives the numbers and the `F2-L_main.csv` pin that sets those rows back.
- **Nothing of panel C ran on a GPU this week.** Panel C's tracking example comes from the Figure 5 run, which
  was rerun on `df2b8ce56`. Panel D draws the S10 sweep, also rerun there
  ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#summary)).
- **The check.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/tune_analyze_df2b8ce56.out` has the same findings as the 2026-10-27 run on `f30b1d277`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/tune_analyze.out`); only the header line differs.
- **Raw inputs.**
  - Panel C: the Figure 2 high-power ND2 is public on S3, and the pinned list names it there.
  - Panel D: the S10 ND2 `3500008816_20260624_B2_1.nd2` is public on S3 too
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/s3_head_2026-10-31.out`).
  - Panel B: its ND2 (`\\allen\aics\lumenoid\…`) and black reference `br_20260428.nd2` are FMS files with public
    S3 copies too, found by an FMS file-name search on 2026-11-01; the URLs are in the
    [Figure 2 guide](../fig2_h2b/README.md#route-status-on-bfs-main-df2b8ce56-v2390-2026-10-31) (Raw inputs). The
    2026-11-01 run downloaded both.

Every BFS stage that produced Figure 1 data, with the parameter CSV to run it again on current main. The CSVs and
file lists are pinned in `paper_params/`, with carriage returns removed (the repo stores `*.csv` with LF endings,
and BFS reads both). `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/SOURCES.out` gives each file's source path, the sha256 of the source bytes and
the sha256 of the pinned copy. Run from this folder, `python3 ../common/pin_params.py paper_params/SOURCES.tsv --check` re-checks them
against F:.

| Panel | BFS stage(s) | Pinned CSV | File list | What the CSV is |
|---|---|---|---|---|
| B | preprocess | `paper_params/panel_b/processing_parameters_20260624_163345.csv` | `paper_params/panel_b/file_list_20260624_163324.csv` | The snapshot BFS wrote at 16:33:45 on 2026-06-24, the second `run_20260624_163345_98844736` started. It agrees with every setting the run's log prints: the file list, GPU devices `0,1` with 4 slots, 4 parallel scenes, the four stages, the `exp`/`auto` z and time models, the image-mode black reference `br_20260428.nd2`, and the denoise input `br_attenuationcorrected` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier2/t2_params.out`). The log does not print the denoise model, TensorRT, bf16, percentiles or crop percentage, so those rows are not checked. |
| C, fluorescence and classification | segment | `paper_params/panel_c/processing_parameters_backup_pre_segmeasure_175354.csv` | `paper_params/panel_c/file_list_20260325_181524_cloud_nd2path.csv` | **Not the runs' own CSV: none was written at either segmentation run.** The closest is this backup, written at 17:53:54, between the S8 run (16:40–17:00) and the S0 run (18:49–18:53). 92 of the 97 request fields that have a same-named row agree with the receipts. The other 5 are `project_root`, `gpu_devices` (`0,1` against the list `[0, 1]`), `seg_fragment_max_pct` (10 against the fraction 0.1), `seg_nuclei_niter` (1000 against 0) and `gpu_slots_per_device` (8 against 2). The backup taken at 16:37:10, before the model paths were changed, agrees on only 90 (`t2_params.out`). The CSV's own `file_list_csv` names another project (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Labelfree_8816_3D_BoundingBox/…`). The pinned list is the project's own 25-scene list, last modified 2026-08-09 10:34. Which list the runs loaded is not recorded. |
| C | features, classify | `paper_params/panel_c/processing_parameters_20260825_073725.csv` | same list | The snapshot written at 07:37:25 on 2026-08-25, the second the feature run started. Its channels (`488,640`) and input source equal the `FeatureRequest` receipt. |
| C, tracking | track | see [`../fig5_lattice/README.md`, "Run it yourself"](../fig5_lattice/README.md#run-it-yourself-gui-and-headless) | | The Figure 5 run. |
| D | segment | `../performance/paper_params/s10/seg_<V>_*.csv` | `../performance/paper_params/s10/file_list_20260825_115904.csv` | Figure 1D draws the S10A rows. Each variant was one `bfs batch --stages segment` run. See [`../performance/README.md`](../performance/README.md#run-it-yourself-gui-and-headless). |

**Validation.** Each CSV and file list was checked with `bfs tune analyze --stages <stages>`, on CPU: against main
`f30b1d277` on 2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/tune_analyze.out`), and again against `df2b8ce56` on 2026-10-31
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/tune_analyze_df2b8ce56.out`, same findings):

```bash
cd <BFS main checkout>      # bfs2 must import from here; the script refuses otherwise
PY=~/miniforge3/envs/bfs2-trt11/bin/python bash <repro>/common/tune_analyze_pins.sh \
    <repro>/fig1_platform/paper_params/PINS.tsv
```

There were 0 errors on every row. The only finding is that the panel B ND2 on `\\allen` cannot be read from WSL
here. For panel C, the metadata check read the S3 copy of the ND2 the file list names and found nothing to report.

**Headless, on current main.** Run from the root of a BFS checkout. Check that `bfs2` imports from there, because
the editable install can point at another clone. Copy the CSV into the project rather than passing the pinned
file: `bfs batch` migrates the CSV it is given in place (`migrate_params_csv(params_path)` in `BFS2CLI.batch`,
`bfs2/cli.py`), adding every registry row the file lacks.

**Panel B uses the main pin, not the paper pin (changed 2026-11-12).**

- **Why the paper pin fails on main.** `processing_parameters_20260624_163345.csv` is the record of the run. Main
  added five z-attenuation rows after that run, and the paper pin has none of them, so `bfs batch` migrates in their
  registry defaults, `zatt_debris_mask=True` and `zatt_debris_clamp_fit_end=True` among them. The z-attenuation image
  then differs, as the 2026-11-01 run found, and #900 can change it again (`route_check.out`).
- **What the main pin is.** `../regen_main/preprocessing/pins/F2-L_main.csv` (sha256 `c86ddbb7…`) is the paper pin
  with those five rows set back and four denoise rows set to eager fp32 with cuDNN autotuning off
  ([RESULTS.md §B](../regen_main/preprocessing/RESULTS.md)).
- **What it gives.** On v2.40.0 it reproduced raw, black reference and z-attenuation of S21 byte for byte.
- **Denoise.** Read "What remains" item 1 in the status section before using its denoise rows.

```bash
cd <BFS main checkout> && python -c "import bfs2; print(bfs2.__file__)"   # must be inside this checkout
mkdir -p <proj>/configs <proj>/paths_csv
cp <repro>/regen_main/preprocessing/pins/F2-L_main.csv <proj>/configs/processing_parameters.csv
cp <repro>/fig1_platform/paper_params/panel_b/file_list_20260624_163324.csv <proj>/paths_csv/file_list.csv
# edit <proj>/configs/processing_parameters.csv: project_root, raw and file_list_csv -> <proj>;
#   cp3_python -> the bfs2-cp3 interpreter; br_path and the file list's ND2 paths -> where \\allen is mounted,
#   or downloaded copies (Raw inputs, above)
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages preprocess --output-dir <proj>
```

Panel C works the same way, with these differences:

- Use the segment CSV with `--stages segment`, then the features CSV with `--stages features,classify`.
- Both read the existing crops in `<proj>/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/<scene>/`.
  Copy them from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning/preprocessed/`; how they were made was not traced. (2026-11-12: they have
  since been traced as the F3-H cohort; see the status section.)
- Point `seg_model_nuc` and `seg_model_cyto` at the two checkpoints (sha256 `614022963be8…` and `f9807c3daf11…`).
  The CSV names the 2.30.1 install's copies.
- The classifier is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/models/CAAX_FineTuning/models/random_forest_classifier_20260814_084058.pkl`. Set
  `cls_model_file` to it: the features CSV names another project's model.
- **Blank `cls_features_file`** (added 2026-11-12). The features CSV names the table bare
  (`BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv`). The GUI finds that under `features/`, but
  `bfs batch` opens it relative to its working folder. The Beaker route failed on 2026-11-10 with "Features not
  found" until the row was blanked; blank, `bfs batch` classifies the table its own features stage wrote
  (`../regen/routes/fig1_5_s7.yaml`, `fig1c_classify`).
- **On a Docker image, CellProfiler features need #904** (`9bd6ef4cc`, 2026-11-10, in v2.41.0). Without it the
  image drops `mahotas/tests`, and `features` silently writes only the GPU columns. The classifier needs 291 `cp_`
  inputs. The v2.40.0 Beaker run used the patched image `bfs2-gpu-v2-40-0-cpfix`.
- **Add `seg_tile_grid,cellpose`.** Neither panel C CSV has a `seg_tile_grid` row: the key arrived with #806, after
  2.30.1. On main a missing row is filled with the registry default `anchored`, and the CSV migration warns that
  this changes the masks (`CHANGED_DEFAULTS` in `bfs2/config/params_io.py`). `cellpose` is the tiling of earlier
  releases.

**GUI, on current main.**

1. In the sidebar, open **Change project**, set the Project Root to `<proj>`, and click **Create Project Dir**.
2. Under **Parameters**, use **Import Parameters CSV** with the pinned CSV. It is copied to
   `<proj>/configs/processing_parameters.csv` and loaded.
3. On **Load Data**, choose the CSV File of Paths, then check the scenes and the timepoint range.
4. Run the stage page and untick its "Skip if exists" box first:
   - panel B: **Preprocessing**;
   - panel C: **Segment** ("Skip if Exists"), then **Features** and **Classification**.

   Alternatively, on the **Pipeline** page, tick the same stages and use "Force Rerun All".

**Why the GUI and `bfs batch` give the same result.**

- **Tracking.** `tests/test_ui/test_track_page_request_parity.py` drives the Track page and requires every
  `TrackingRequest` field to equal the `bfs batch` adapter's. It passed 12/12 on main `f30b1d277`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`).
- **Preprocessing, segmentation and tracking.** The Figure 6 work ran one CSV through a real GUI session and through
  `bfs batch`, and the outputs were byte-identical. It is recorded with the Figure 6 guide, in
  [`../fig6_liberali/`](../fig6_liberali/), which is written separately; it was not re-checked here.

**What a rerun on main will not reproduce.**

- The code is different. Panel B ran an unrecorded June 2026 build, panel C ran the 2.30.1 (segmentation) and
  2.31.0 (features, classification) installers, and panel D ran a patched 2.31.2 venv.
- Denoised images and masks from another build, TensorRT engine or platform are not expected to be bitwise equal.
  Panel B's preprocessing was rerun on 2026-11-01 (route status above); panel C was not rerun.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside a BFS image through
[`../common/beaker_run.py`](../common/BEAKER.md). On 2026-10-31 that image was BFS main `df2b8ce56`'s
(`derekt/bfs2-gpu-main-df2b8ce56`). Since then the default has been `--image latest`, the newest release's image:
`bfs2-gpu-v2-41-0` for v2.41.0, whose code is main `1f79d49aa`. Whether Beaker already holds that image was not checked
here; `plan` stops if it does not. The routes that ran on 2026-11-09/10 used `bfs2-gpu-v2-40-0`
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).
`plan` is a dry run. `run`, `status`, `fetch` and `clean` follow it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The panel B command ran on 2026-11-01 as the Figure 2 F2-L route, whose CSV and file list have the same content
(workload `01M6C1DQGDH1F5402ATV7JCH43`, 16 min; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/commands.sh`)).
Panel C had not run on Beaker by then; it ran on v2.40.0 on 2026-11-10/11 (status section). The routes that ran up to
2026-11-01 are in [`../regen_main/beaker/`](../regen_main/beaker/README.md); the later ones are in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`.

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/fig1_platform/paper_params
# Panel B, preprocessing from the ND2 and black reference. <mount> holds both at their \\allen paths; the run used a
# tree of symlinks to copies downloaded from the public URLs (Raw inputs, above):
$B plan <stage>/fig1_panel_b --run fig1_panel_b --stages preprocess --upload-from-filelist --alias '\\allen=<mount>' \
    --params reproducibility/regen_main/preprocessing/pins/F2-L_main.csv --filelist $PP/panel_b/file_list_20260624_163324.csv
$B run <stage>/fig1_panel_b
```

This is the regen route `fig1_panel_b` (`../regen/routes/validation.yaml`). Until 2026-11-12 the command here named
the paper pin, which ran on 2026-11-01 (workload `01M6C1DQGDH1F5402ATV7JCH43`).

Panel C follows the same pattern with its two CSVs (`--stages segment`, then `--stages features,classify` with
`--upload-row cls_model_file`). Its regen routes are `fig1c_segment` and `fig1c_classify`
(`../regen/routes/fig1_5_s7.yaml`), and they ran on v2.40.0 on 2026-11-10/11. Panel D is Figure S10 A (performance
guide).

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| Figure PDF/AI from frozen data | **Byte-identical** (`595f5056…`), also in an isolated copy with F:/D: blocked | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/compare.out`, `crm_report.json` |
| SVG | Differs every build (date, random ids); identical after normalisation | `compare.out` |
| Panel B volumes from stage TIFFs | **Array-identical**, 8/8 | `tier2/t2_reextract.out` |
| Panel C planes, volumes, meshes, phenotype rows | **Array-identical** | `t2_reextract.out`, `t2_meshes.out` |
| Classifier predictions from features | **Exact** (ids equal, probabilities max difference 0) with scikit-learn 1.9.0 | `t2_classifier_replay.out` |
| Division selection and crops | **Exact** | `t2_reextract.out` |
| Panel D table from run logs | **Equal at the CSV's 0.1 s rounding** for all 8 segment rows; object counts exact | `t2_perf_logs.out` |
| Masks (S0, S8, perf run), preprocessing stages, lattice run | **Not regenerated** (GPU work excluded). Panel C masks: no regeneration test exists. Lattice masks: see `../fig5_lattice` | — |
| Timings | **Not reproducible bit-for-bit by nature**; single measurement per variant | `logs/seg_*.log` |

Added 2026-11-12 (the rows above are the 2026-10-27 checks of v53):

| Step | Status | Evidence |
|---|---|---|
| Panel B stage TIFFs, rerun on Beaker v2.40.0 with `F2-L_main.csv` | **Byte-identical** for raw, black reference and z-attenuation (6/8). Denoised differs (2/8) | `main_1f79d49aa/beaker_v2.40.0_panel_b.out` |
| Panel C masks and phenotypes, rerun on Beaker v2.40.0 | **Tolerance only**: 96.8–99.5% of the published objects matched at IoU > 0.5, mean matched IoU 0.950–0.980, and 98.2–98.8% of matched cells get the same class | `main_1f79d49aa/beaker_v2.40.0_panel_c.out` |
| Panel C tracking inputs on `df2b8ce56`, v2.40.0 and `1f79d49aa` | **Byte-identical** to each other (`920d2ed8…`), not to the published run (`166c8b40…`) | same file |
| Division selection, planes and crop masks on the `1f79d49aa` tracking | **Exact** | `main_1f79d49aa/division_replay.out` |
| Figure PDF on the `1f79d49aa` tracking (figures #30, v66) | **Byte-identical** to the published `8dec0673…` | figures #30 `figures/provenance/figure_1.json` |

## Discrepancies between records and files

1. **The manifest's `produced_by: python scripts/benchmark_performance.py` is not what produced the table.** That
   script was added to BFS in `c7a9e5de9` (#717) on 2026-08-27 13:41, the day after the run. `RESULTS.md` says the
   sweep "is now" that script. The archived run was a sequence of `bfs` CLI invocations; the exact command lines were
   not archived. The logs show only `Loading parameters from …\configs\bench\seg_<V>.csv` and the file list
   `paths_csv\file_list_20260825_115904.csv`.
2. **`dims_processed` notes** ("71.7% kept") and `wall_s` were not re-derived. The wall time is not in the logs.
3. **Denoise rows P–R** are not drawn in Figure 1. Their values (82.4 / 61.7 / 61.5 / 29.1 s) do not appear in
   `den_*.log`; the only phase timer logged there is `preprocessing_total` (85.6 / 62.7 / 30.3 s for P/Q/R). P2 has
   no log.
4. **Classification table vs masks.** `predictions.csv` has 385 S8 and 332 S0 objects; the current masks have 354
   and 310 labels. 31 (S8) and 22 (S0) prediction ids have no voxels in the mask (S0's list is in
   `nikon_platform.json`). The figure shows only labels present in the mask. Why the feature run saw extra ids is not
   recorded. Since explained (2026-11-12, status section): the predictions are per cell, the cell masks hold 332 and
   385 labels, and those cells have no nucleus.
5. **Panel C cell model.** The cell masks came from `cpsam_20250930_083829` (`f9807c3d…`, 609 MB), not the
   Figure 3 fine-tuned CPSAM `CAAX_cell_3D_compare_cpsam` (`8ffcbad4…`, 1.22 GB, dated 2026-08-10, after the masks). The legend does not name the model, and how that checkpoint was trained is not
   recorded here.

6. **`scripts/verify_figure1_reproduction.py` (figures repo) is stale.** It copies only `data/platform_examples` and
   `data/performance/results.csv` into its isolated folder, but the current Figure 1 also reads the Figure 5 tracking
   tables. It therefore fails with `FileNotFoundError: …/candidate_tracking_data.json.gz`
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/verify_figure1_reproduction.out`). Its comparison target is also the 2026-09-23 review
   layout, not the current page. The figures README's other check, `scripts/verify_crm_reproduction.py`, copies
   every recorded input and passes. Use that one.

## Gaps

- **Throughput code version.** The 2.31.2 venv's `bfs2/segmentation/orchestrator.py` and `trt_compile.py` differ from
  tag `v2.31.2` (`4f85f357f`); their current contents equal BFS `c7a9e5de9`. 13 `bfs2` files are newer than the
  install's metadata: 4 dated 2026-08-25 (before the run) and 9 dated 2026-08-27 (after it, including those two), so
  the code that ran on 2026-08-26 cannot be re-hashed. The cpdino
  TensorRT support it used was merged in `d2ac68632` (#714) at 2026-08-26 10:47, after the run. Its engine-cache path
  shows the working directory was `C:\dev\BFS_main_build_opencv5\BFS`. The denoise logs show `bfs2` imported from the
  2.31.2 venv's site-packages.
- **The benchmark is one run per variant** on one stack. It was measured before the TensorRT timing-cache repair
  (manifest note). Rerunning it needs both GPUs idle, so it was not attempted.
- **Panel C mask runs** record BFS 2.30.1 but no commit and no output checksum. The masks were never regenerated.
- **Panel B and C preprocessing settings.** For panel B, the snapshot pinned in `paper_params/panel_b/` agrees
  with every setting the run log prints, but the log carries no BFS version and does not print the denoise model,
  precision or crop settings. Panel C's crops have no recorded preprocessing at all. The input TIFFs themselves are
  hash-pinned. (2026-11-12: both have since been traced. Panel B is BFS 2.22.3 @ `c5351fe1`, and panel C's crops are
  the F3-H cohort; see the status section.)
- **No CSV was saved by the panel C segmentation runs.** The pinned backup is the closest match (92 of 97 fields),
  not a record (see "Run it yourself").
- **Fonts.** Byte identity was shown only with the workstation's Windows Arial files and the uv-locked runtime.
