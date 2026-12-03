# Figures S8, S9, S10 and Table S4: runtime, memory and throughput

**What these figures are.** They are timing and resource measurements, not accuracy results.

- **S8** covers tracking runtime and memory:
  - A–I: BFS and HOCT on tiled CTC movies;
  - J–L: masks-only CPU out-of-core tracking, up to one teravoxel per frame;
  - M–P: a GPU ladder of 50,000 to 1,000,000 synthetic nuclei per frame, with exact CTC scores.
- **S9** covers segmentation runtime and memory: C0 against out-of-core, WSL and native Windows, up to 353.522 input Gvox.
- **S10** covers single-stack throughput:
  - A/B: segmentation and denoising timings;
  - C: TensorRT engine-rebuild reproducibility on saved arrays.
- **Table S4** concatenates the source tables of all three.

**How far a rebuild reproduces them.** Everything in the figures repo rebuilds bit-exactly from frozen tables. Every frozen table traces to receipts that were still on D:, F: and `/home/derekt` on 2026-10-27 (the D: tree has since moved to VAST; see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)), and they hash to the recorded digests, apart from the line-ending and post-freeze edits listed in [Discrepancies](#discrepancies-between-notes-and-files). The measurements themselves (seconds, GiB) are single runs on one workstation, and none was repeated. A rerun can therefore match counts, volumes and scores exactly, but timings only approximately (see [What a rerun must match](#what-a-rerun-must-match)).

**Figure repo.** On 2026-10-27 the figures were built by bfs-paper-figures PR #8, branch `docs/manuscript-review-sync`, head `958e372ae92762d2ba15a16d0a063737fad42f5e`, which has since merged. This table and the tier-1 hashes below record that state. S8 page 3, S9, S10 and Table S4 have changed on figures main since; the current files are in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

| Output | Workflow | Renderer | Data folders read |
|---|---|---|---|
| `figures/supp_figure_8.pdf` (3 pages) | `src/bfs_figures/workflows/figures/supp_figure_8.py` | `library/related_supplements.render(8)`, which draws page 1 with `library/visualize/scaling_panels.tracking_scaling` and appends pages 2 and 3 with `library/visualize/tracking_ooc.append_cpu_page` | `performance_scaling_2026-10-05/raw/tracking/`, `tracking_ooc_2026-10-22/points.csv`, `tracking_fresh_2026-10-24/{points,ladder,fits}.csv` |
| `figures/supp_figure_9.pdf` | `supp_figure_9.py` | `scaling_panels.segmentation_scaling`, copied to `supp_figure_9.*` | `performance_scaling_2026-10-05/raw/segmentation/`, `segmentation_scaling_2026-10-06_corrected/`, `segmentation_scaling_2026-10-06_windows/`, `segmentation_scaling_2026-10-08_windows/` |
| `figures/supp_figure_10.pdf` | `supp_figure_10.py` (draws its own panels) | — | `performance/results.csv`, `trt_reproducibility_2026-10-22/comparisons.csv` |
| `figures/table_S4.csv`, sheet `S4` of `supplementary_tables.xlsx` | `src/bfs_figures/workflows/production/build_supp_tables.py::table_s4` | — | all of the above, via `performance_scaling.tracking_points()` / `segmentation_points()` |

The provenance records `figures/provenance/supp_figure_{8,9,10}.json` say v10, v5 and v3, all built on 2026-10-27 at figure-repo `995c91b`. They list 42, 76 and 2 input files. (That is `958e372ae`. On figures main `3cc50a801` they are at v21, v20 and v15; see the next section.)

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
| Figure S8 | `bfs-figures supp-figure-8`, 32 s; with the comparison: `verification/run_all.sh` | `verification/run_all.sh` (CPU) and the `supp_figure_8` stager, from the harness records `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/BFS_tracking_figure/{scaling2,segscale,segooc,fresh_2026-10-22}` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/WSL_home/ooctrack_dev` (full trees in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/`) | The benchmark harnesses below (no `bfs batch` route). By the user's decision of 2026-11-12 the spot checks stand and the archived runs are the record |
| Figure S9 | `bfs-figures supp-figure-9`, 19 s | as S8 (`supp_figure_8` stages S8 and S9) | as S8; the 1.06-Tvox H200 point is the record |
| Figure S10 | `bfs-figures supp-figure-10`, 8 s | **No usable stager input**: `supp_figure_10` needs the S10 C arms, which have no run on main, and the Beaker deliveries have no `handoff.csv`. The October benchmark the published S10 and Figure 1D read is archived with its own comparison script, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022/compare_s10.py` (it writes `results/` and `COMPARISONS.md` beside itself, so run it on a local copy; not run from VAST yet), with the S10 C rerun in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s10`. `verification/rederive_s10.py` (CPU) re-derives only the historical August table (`data/performance/results_august_2026.csv`) from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` (archived 2026-11-17); on the October folder it stops (no `logs/`) | BFS's `scripts/benchmark_performance.py` sweep (GPU); Beaker `s10a_F`, `s10ab_sweep`, `s10c_denoise`, `s10c_segment` |
| Table S4 | `bfs-figures build-supp-tables`, 1 s | from S8–S10 | from S8–S10 |
| Figure S14 | see [supp_s12_s14](../supp_s12_s14/README.md#figure-s14-capacity-at-a-glance): it reads the S8/S9 tables | | |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/supp_figure_8.pdf` = `.ai` | `2701ed48bfc6aef1c134642b3f92adf9b69085eb0e5af909601afcbc439ca993` |
| `figures/supp_figure_8_page1.pdf` | `c01d692596cc38f35570d6fb5cecf03f65d1a6c0758457ff70eb15ce9724d048` |
| `figures/supp_figure_8_page2.pdf` | `e5668877ae0370cef67dc3ba17cd26f606496d33e6e60a831ecbf65b0c37e26a` |
| `figures/supp_figure_8_page3.pdf` | `10418a63c1e15888a94c85113a6136be618102215872f74d47b5f9ee3ef8c881` |
| `figures/supp_figure_9.pdf` = `.ai` | `cebb7f8bccffc73eb1b4c1d6aba63245a734fe1a03ca0a2ed33e17dd99774eed` |
| `figures/supp_figure_10.pdf` = `.ai` | `25c5fe1c358afd194866f680b69a928aff39a65aac048e4ce6293386feb8ea7e` |
| `figures/table_S4.csv` | `0da2eb1297402a09eb65cc1501e516b8a60331e70cdc802b489091a2555a1c12` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For S8–S10: `s10a_F`, `s10ab_sweep`, `s10c_denoise` and `s10c_segment` were collected, as described below. The `1f79d49aa` S10 A/B workstation rerun's result is not recorded here. Those results have not been compared in this guide yet.

This section supersedes the "current main" claims further down. Those describe `f30b1d277` (2026-10-27) or
`df2b8ce56` (2026-10-31) and are kept as the record of those dates.

**What is current.**

- **BFS main** is `1f79d49aa`: release v2.41.0 (`b41d11e6e`) plus a dependency-sync commit and a docs commit.
  Neither touches `bfs2/` or `scripts/`. Main still has no `reproducibility/` folder.
- **bfs-paper-figures main** is `3cc50a801` (figures #29, merged 2026-11-12 17:56 UTC). Its S8, S9, S10 and Table S4
  files are the same blobs as at `b9e05d5`.
- **User decision, 2026-11-12: S8 and S9 stand as spot checks.** The archived runs remain the record, and neither
  figure is rerun on main.
- **`D:\BFS_tracking_figure` has moved.** The whole tree is now at
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`. That is the move target named in
  `D:\BFS_repro_main_20261111\_inputs\fetch.sh` (2026-11-11), and `dir D:\BFS_tracking_figure` found nothing on 2026-11-12.
  - The paths in this guide that started `/mnt/d/BFS_tracking_figure` or `D:\BFS_tracking_figure` are given at that
    folder now. A WSL route reads them from the VAST mount (`$BFS_REPRO_VAST_MOUNT`); the `1f79d49aa` S7 and Figure 5
    runs, made before the share was mounted, read local copies.
  - The 120 harness scripts recorded there still hash to `verification/run_scripts.sha256`, and so do the 2 on F:
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/harness_relocation_2026-11-12.out`).
  - The receipts and scripts have a second copy under
    `BFS_paper_2026\Fig6_S1_S8-S11_TableS4_organoid_and_scaling\` (the paper archive index of 2026-11-10). The S9
    job specs, tiled volumes and models, and the S8 tiled CTC/TRIF inputs, are only in the moved tree.

### Published versions

| Item | File on figures main | sha256 | Last changed |
|---|---|---|---|
| S8 | `supp_figure_8.pdf` | `2701ed48…` | figures #16 (`a84b4f1`, 2026-10-30) names the GPU exponent as BFS's own allocation. Page 2 is unchanged since `958e372ae`; page 3 is now `10418a63…`, and page 1 is now `c01d6925…` (it was `4bbe8611…` in the earlier repository; the AllenCell/bfs2-paper-figures build changed only its PDF Creator string, `bfs-paper-figures` → `bfs2-paper-figures`, and the xref offset after it). Provenance v21 |
| S9 | `supp_figure_9.pdf` | `cebb7f8b…` | figures #18 (`8915153`, 2026-11-08) keeps the ROI-off H200 count off the count axes. It was `fa869fff…` after #14 and `283371c7…` after #18 in the earlier repository; the AllenCell/bfs2-paper-figures build changed only its PDF Creator string (`bfs-paper-figures` → `bfs2-paper-figures`) and the xref offset after it. Provenance v20 |
| S10 | `supp_figure_10.pdf` | `25c5fe1c…` | figures #15 (`a07d6f8`, 2026-10-30): A/B plot the October 22 run. Provenance v15 |
| Table S4 | `table_S4.csv`, 238 rows | `0da2eb12…` | figures #18 adds `count_comparable` for the H200 row. It was `bbaac128…` after #14–#16 |

What each was built from:

- **S8.** The archived harness runs under Tier 2, at `11d392c0e`, `91bb54089`, `3ec5138dc`, `d961bb597`,
  `dff9f7f9d` and `2f8bea617`.
- **S9.** C0 at `71fa5d368`, out of core at `fb976f7e7` (WSL) and `7285986cf` (Windows), the control at
  `e29bda9bc`, and the 1.06-Tvox H200 point on Beaker at `4b66ae47c` (#851, on main).
- **S10 A/B.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022`: BFS `2f8bea617`, native Windows, the BFS2 2.37.0 venv on
  Python 3.13.
- **S10 C.** The 2026-10-13 arms (`trt_reproducibility_2026-10-22`). Their code commit is not recorded.
- **Table S4.** The S8–S10 tables.

The frozen S8/S9 snapshots and `trt_reproducibility_2026-10-22` are unchanged since `958e372ae`. Two things moved
on figures main: `data/performance/results.csv` is now the October table (the August one is kept as
`results_august_2026.csv`), and `segmentation_scaling_2026-10-29_beaker` was added for the H200 point.

### Reruns on BFS main

| Item | Run | Code | Result |
|---|---|---|---|
| S8 | CE x9 spot check, 2026-10-30 | `df2b8ce56` | 527 / 319 tracks / parent links per tile, against 526 / 318. Objects per frame identical. Wall time ×0.922 ([record](../regen_main/MAIN_2_39_RERUNS.md#figures-s8-s9-table-s4-spot-checks)) |
| S9 | `lat_T0200_xy8` out-of-core spot check, 2026-10-30 | `df2b8ce56` | 1,607 against 1,606 nuclei, mean matched IoU 0.99920. Wall 385.6 against 388.1 s |
| Table S4 | TRIF x1 spot check, 2026-10-30 | `df2b8ce56` | `res_track.txt` byte-identical in RAM and out of core, as in all four archived runs |
| S8, S9, Table S4 | none | `1f79d49aa` | Not rerun, by the 2026-11-12 decision |
| S10 A/B | the October sweep replayed in WSL, 2026-10-30 | `df2b8ce56` | 79/79 exact checks. Every inference time 3–23% shorter ([record](../regen_main/MAIN_2_39_RERUNS.md#figure-s10-ab)). Not republished |
| S10 A | Beaker `s10a_F`, 2026-11-10, workload `01M728KJBVAY5M86FW6D0JP2XH` | image `bfs2-gpu-v2-40-0` | Succeeded and delivered. The route has no comparison step |
| S10 A/B | Beaker `s10ab_sweep`, 2026-11-11, one L40S, 159.8 min, workload `01M759N137C1F38EBRDDD81YHK` | `bfs2-gpu-v2-40-0` | 60/79 exact checks; see below |
| S10 A/B | the October sweep, attempt 4 | `1f79d49aa` | **Running** on GPU 0 since 2026-11-12 09:52. No result yet |
| S10 C | Beaker `s10c_denoise` + `s10c_segment`, 2026-11-11, L40S | `bfs2-gpu-v2-40-0` | All 18 exact comparisons 0 voxels, as published; see below |
| S10 C | none | `1f79d49aa` | No local driver produces it |

- **`s10ab_sweep`** (`D:\BFS_regen_beaker_20261108\posts\s10ab_sweep_1.out`).
  - **Exact checks.** 60/79 pass. The other 19 are all "ran bfs2 from main_now", a check that bfs2 was imported from
    a workstation path, which cannot hold inside the image.
  - **Labels.** A goes from 193 / 238 nuclei / cells to 192 / 237, B's cells from 237 to 238, and the rest are
    equal.
  - **Timings.** Inference is 4.6–23.4% slower than published. This is a cluster GPU, so the timings are not
    comparable. Panel A's order is unchanged.
- **The `1f79d49aa` sweep.** The driver is `/home/derekt/s10_driver_1f79d49aa/run_s10.sh`, writing to
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s10`. Attempts 1–3 (2026-11-11) never passed the idle gate, or died in it, and ran no
  timed step (that folder's `launch_notes.txt`).
- **S10 C on Beaker** (`D:\BFS_regen_beaker_20261108\posts\s10c_segment_1.out`).
  - Same saved engine, timing-cache replay and strict replay change 0 voxels in all 18 comparisons, as published.
  - A fresh engine changes 7.11–7.39 M denoised voxels per frame (published 7.92–8.15 M) and 2–12 segmentation label
    voxels (published 1–3). Those counts depend on the GPU and TensorRT's kernel timing, and are reported, not
    required.
  - 0/33 arrays are byte-identical to the published arms. That is expected on another GPU and TensorRT build.
- **No local S10 C.** The S10 driver runs A/B only. `D:\BFS_repro_main_20261111\write_handoffs.py s10` notes that
  the `S10C` stager rows are missing.

### Can a commit since df2b8ce56 change these outputs?

The v2.40.0 image (`af631657c`) already has #872, #873, #879, #880, #882, #893 and #894. It lacks #897, #900, #902
and #903. None of the four can reach the S10 routes, so the Beaker v2.40.0 results stand for `1f79d49aa`'s code.

- **#903, `track_reclaim_lag_frames`.** The default 0 is the earlier behaviour exactly, and only the
  `mouse_organoid_mitotic` profile sets 1. The S8 and Table S4 runs use the defaults, so nothing changes.
- **#900, the z-attenuation clamp.** Nothing changes:
  - S10 B's z-attenuated input is staged and skipped (`zatt_skip_if_exists` is True in the October `base.csv`),
    outside every timed span.
  - The S10 C arms have `zatt_enabled` False.
  - S8 and S9 do not preprocess.
- **#902, `selfcal_reference_tp`.** Blank by default, which keeps the earlier behaviour. S10 B is one timepoint, and
  S10 C uses `denoise_method=constant`.
- **#872, CP3 denoise GPU pinning.** It moves the child only when the parent's `CUDA_VISIBLE_DEVICES` renumbers
  GPUs. The local runs set `CUDA_VISIBLE_DEVICES=0` with `gpu_device` 0, which is the same GPU before and after. In
  a container the child now follows the job's GPU.
- **#880, the blank TIFF crop box.** S10 reads an ND2 list and an OME-Zarr list with the box filled, so nothing
  changes.
- **#882 and #879, 2-D and 2D+stitched segmentation.** Every S9 and S10 pin uses `3d_flows`, so nothing changes.
- **#873, host-RAM budgets from a cgroup limit.** WSL here has none (`memory.max` is `max`), so local runs plan the
  same. On Beaker it can change slab and worker planning, which is not expected to change outputs (not tested).
  The out-of-core segmentation budget was already capped (#858).
- **#893 (features) and #897 (classifier).** Not used by these items.
- **#894, the TensorRT guard on 3.14t.** On a free-threaded 3.14t interpreter, main refuses NVIDIA's TensorRT
  bindings, so variants F, G and R and every S10 C arm cannot run there. The August run used 3.14t (2.31.2). The
  October run and every main rerun used Python 3.13, and so should a rerun.
- **The parameter registry.** `1f79d49aa` adds 43 keys to `df2b8ce56`'s, and removes or changes none.

### Routes on 1f79d49aa

| Item | Route | Status |
|---|---|---|
| S8, S9, S10, Table S4 | Tier 1: `bfs-figures supp-figure-8`, `-9`, `-10`, `build-supp-tables` at figures main | valid_static |
| S8, S9 | `stage_from_run.py --figure supp_figure_8`, then `rebuild_from_run.py --new-dataset` (figures #29) | valid_static |
| S10 | `stage_from_run.py --figure supp_figure_10`, then `rebuild_from_run.py --new-dataset` (figures #29) | valid_static |
| S8 A–P, S9 | the benchmark harnesses of Tier 2 | not_available |
| S8, S9, Table S4 | the 2026-10-30 spot-check scripts, `../regen_main/spot/bin/run_s{8,9,4}.sh` | broken_open |
| S8, S9 | GUI, `bfs batch`, Beaker | not_available |
| S10 A/B | the scripted sweep, `scripts/benchmark_performance.py` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s10/run_s10.sh`) | valid_static; verified on `df2b8ce56`, running on `1f79d49aa` |
| S10 A, B | `bfs batch` with the pinned August CSVs; the GUI steps | valid_static |
| S10 A variant H | any | not_available |
| S10 A/B | Beaker `s10a_F`, `s10ab_sweep` | valid_static; executed on v2.40.0 |
| S10 C | Beaker `s10c_denoise`, `s10c_segment` | valid_static; executed on v2.40.0 |
| S10 C | a local rerun | not_available |
| Table S4 | `build-supp-tables`; `rebuild_from_run.py` rebuilds Tables S1–S4 | valid_static |
| all | `verification/run_all.sh`, `verify_sources.py` | fixed |

Why each status:

- **Tier 1.** The four workflows are on figures main `3cc50a801`. Figures #29's combined check (its PR body) rebuilt
  S8, S9 and S10 byte-identical, and Tables S1–S4 identical, from staged run folders. They were not rebuilt here,
  because of the figure freeze and the running benchmark. The recorded tier 1 at `958e372ae` (below) reproduces the
  2026-10-27 files only.
- **The S8/S9 stager.** It needs six `benchmark` rows, `S8,{tracking_ladder,cpu_ooc,gpu_queue}` and
  `S9,{in_memory,out_of_core,beaker}`. Each is a harness folder that is now on VAST only, so it must be copied first.
- **The S10 stager.** It needs `benchmark,S10AB,<step>` rows, which `write_handoffs.py s10` writes for the
  `1f79d49aa` run folder. It also needs `preprocess,S10C,{a..g}` and `segment,S10C,{s1..s4}`, which no `1f79d49aa`
  run provides. The Beaker S10 C deliveries hold those projects and their `run.log`, but no `handoff.csv`.
- **The harnesses.** They are not a `bfs` route, and they are not rerun, by the decision.
  - Their scripts are verified on VAST.
  - `scripts/benchmark_ctc_tracking.py` is byte-identical at `2f8bea617`, `df2b8ce56` and `1f79d49aa`.
  - The job 4 and 5 inputs are deleted.
  - The S9 OOC code is on `archive/s9-ooc-{fb976f7e7,7285986cf,e29bda9bc}`; all three branches were still on
    GitHub on 2026-11-12, and none is on main.
- **The spot-check scripts.** They read `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/` (`scaling2/CTC`, `scaling2/TRIF`,
  `segscale/volumes`, `segscale/models`, `segooc/specs`, `work/`), which has moved. They need those folders copied
  back, or their paths rewritten. The 2026-11-12 decision does not need them.
- **The scripted S10 sweep.**
  - The script is byte-identical from `2f8bea617` to `1f79d49aa`.
  - Its parser has every flag the guide uses: `--bfs-python`, `--cli`, `--base-config`, `--project-root`, `--out`,
    `--gpu`, `--variants`, `--keep-outputs`, `--timeout` and `--allow-destructive-cleanup`.
  - `CSVParityBFS2CLI` defines `preprocess` and `segment` with `params_csv`.
  - The October `base.csv` (`f002d1ed…`) has 4 columns and no bad enum value.
- **`bfs batch` with the August CSVs.** `CSVParityBFS2CLI.batch` passes through to
  `BFS2CLI.batch(params_csv, dataset_csv, stages, output_dir, gpu, …)`, so the command under "S10 A/B headless"
  routes.
  - Every pinned CSV has 4 columns, no bad enum value and no duplicate row
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/pins_registry_1f79d49aa.out`).
  - The S10 A/B CSVs and the October `base.csv` carry 40 rows that main does not register and that are not
    migration aliases. None is read from the CSV by `bfs batch` on `1f79d49aa` or on `2f8bea617`, so they are inert.
  - The S10 C CSVs have every key registered.
  - The pinned copies still equal their sources
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/SOURCES_check_2026-11-12.out`).
  - Add `seg_tile_grid,cellpose` as before. S10 B needs `cp3_python`, and its ND2s are on `\\allen`; hashed copies
    are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s10/inputs/nd2`.
  - No GUI run was made.
- **Variant H.** `seg_compile_model` is read nowhere on main.
- **Beaker.** Both routes were collected on 2026-11-10/11, and no commit after v2.40.0 reaches their paths. A run
  on `1f79d49aa`'s own code needs the v2.41.0 image (`beaker_run.py --image latest`). Whether Beaker holds that
  image was not checked.
- **A local S10 C rerun.** It would be `../regen/jobs/fig6_s10_s11/s10c_trt.sh` run outside Beaker, and that has not
  been written.
- **`verification/run_all.sh`.** It now takes `TRACKING_FIGURE=<a copy of the moved tree>`, and `verify_sources.py`
  takes `--map /mnt/d/BFS_tracking_figure=<copy>`.
  - A missing source now fails. Before this change it was printed but still ended in PASS
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/verify_sources_relocation_2026-11-12.out`).
  - The `tracking_fresh` re-export still needs the tree at its old path, because `stage_fresh_queue_tracking.py`
    hard-codes it at `958e372ae`.

### Checked here on 2026-11-12 (CPU only, no BFS process)

- **Pinned copies.** `../common/pin_params.py paper_params/SOURCES.tsv --check`: 0 mismatches, every row equal to
  `SOURCES.out`.
- **Registry.** `verification/check_pins_registry.py` against `1f79d49aa`: PASS.
- **August S10 table.** `verification/rederive_s10.py` on `F:\BFS2_perf_benchmark_20260826` (now `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826`) against the August table
  (`results_august_2026.csv` on figures main, equal to `958e372ae`'s `results.csv`): equal to `rederive_s10.out`.
- **Harness scripts.** The 122 harness hashes: 120 on the moved tree and 2 on F:, all equal.
- **`verify_sources.py`.** Without and with `--map`, on a `git archive` of `958e372ae`'s snapshots.

### What remains

- **S10 A/B on `1f79d49aa`.** When attempt 4 finishes, compare its results with
  `../regen_main/s10/compare.py --rerun-dir $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s10/results --out-dir <new folder>`.
  - That script's 19 "ran bfs2 from main_now" checks expect `/home/derekt/bfs_wt/main_now/bfs2/__init__.py`
    (`WT_BFS2`, line 62). They will fail for a run from `/mnt/c/dev/bfs_wt_main_1f79d49` unless that path is changed,
    as they did on Beaker.
  - Republishing S10 and Figure 1D from it waits for the figure-freeze decision.
- **S10 C on `1f79d49aa`.** It needs a human decision. The Beaker v2.40.0 run already shows every exact condition
  at 0 voxels on code equivalent for these paths. A `1f79d49aa` record would need a v2.41.0 Beaker run or a local
  driver.
- **The pins on `1f79d49aa`.** Run `bfs tune analyze` on them (`../common/tune_analyze_pins.sh`), and route
  `bfs batch --help` through the console, after the benchmark.
- **Tier 1 at figures main.** Rebuild it and compare with the hashes above, after the benchmark and the freeze
  decision.
- **S8 and S9.** Nothing, by decision. To rerun a spot check, copy its inputs back from VAST first.

## Where every panel comes from

| Panel | What is plotted | Frozen table | Producing runs |
|---|---|---|---|
| S8 A–I | Wall time, host memory and GPU allocation against input Gvox/frame, with calibrated objects/frame on the top axis. There are three rows: CE 10 frames, CE 40 frames and TRIF 20 frames. 33 of 46 source attempts are drawn: 27 complete, 2 timeout incumbents and 4 limit attempts. | `performance_scaling_2026-10-05/raw/tracking/scaling_limits.csv`, plus `object_counts.json`, `receipts/<arm>/point.json`, `scaling_fits.csv` and `per_tile.csv` | The scaling2 ladder, plotted runs started 2026-09-30 to 10-01, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/scaling2/runs/<arm>` |
| S8 J, K | Masks-only CPU tracking, in RAM against out-of-core: runtime and peak RSS of five-frame tiled sequences at 2,400–2,464 objects/frame | `tracking_ooc_2026-10-22/points.csv`, rows `series=fixed_objects` | The ooctrack ladder, 2026-10-06, `/home/derekt/ooctrack_dev/ladder_runs/zoom{1..8}_{ram,ooc}` |
| S8 L | Two three-frame demonstrations: 155.3 Gvox/frame on 4 CPU threads, and 1,001.1 Gvox/frame with GPU linking and a 16 GiB slab budget | `tracking_ooc_2026-10-22/points.csv` row `big155_ooc`; `tracking_fresh_2026-10-24/points.csv` row `tvox_ooc` | `ooctrack_dev/ladder_runs/big155_ooc` (10-06); `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/fresh_2026-10-22/job4/runs/tvox_ooc` (10-24) |
| S8 M–O | GPU tracking of synthetic ten-frame series against objects/frame: wall time/frame, peak host RAM and whole-device GPU. Power-law fits use the five BFS points. There is one control (`ctl1000k_r7`) and one HOCT limit point. | `tracking_fresh_2026-10-24/ladder.csv`, `fits.csv` | `fresh_2026-10-22\job5\runs\<arm>` (10-23/24) |
| S8 P | Exact CTC scores (TRA, LNK, BIO(0), OP_CLB(0)) of every completed ladder point | `ladder.csv` | Job 5's `score_point.sh` on the compacted CTC output |
| S9 | Wall time, host memory and whole-device GPU against input Gvox, in three rows: `s1_ds2`, `s1_ds1` and `s3`. Only the variants C0, OOC (WSL) and OOC (Windows) are drawn: 29 points, of which C0 has 6 complete and 5 limit, OOC (WSL) 14 and OOC (Windows) 4. 78 audited attempts in total: 58 plot-eligible, 20 excluded. | `segmentation_scaling_2026-10-06_corrected/raw/segmentation/points.csv`. Each plotted WSL row is checked against `performance_scaling_2026-10-05/raw/segmentation/receipts/.../point.json`, and each Windows row against `segmentation_scaling_2026-10-0{6,8}_windows/raw/windows/<arm>/result.json` | segscale (C0, started 10-02/03) and segooc (OOC, 10-03/04) in WSL; native Windows OOC started 10-05/06 |
| S10 A | Total nuclear + cell inference time per stack for variants A–H, log axis | `performance/results.csv`, rows `stage=segment` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826` (2026-08-26) |
| S10 B | Cellpose 3 denoise phase time for P, P2, Q and R | same file, rows `stage=denoise` | same folder |
| S10 C | Fraction of denoised voxels changed, and changed segmentation-label voxels, for a saved engine, a fresh engine, cache replay and strict replay | `trt_reproducibility_2026-10-22/comparisons.csv` | `D:\BFS2_Projects\Project_Liberali_Organoid\sweeps\repro_{dntest,segtest}\<arm>` (2026-10-13) |
| Table S4 | 238 rows: `performance/results.csv`, the audited `tracking_points()` and `segmentation_points()`, `tracking_ooc_2026-10-22/points.csv`, `tracking_fresh_2026-10-24/{ladder,points,identity_gate}.csv` and `trt_reproducibility_2026-10-22/comparisons.csv` | — | as above |

**The figure build re-verifies its inputs.** It refuses changed inputs and cross-checks every plotted row against its own receipt:

- `performance_scaling.frozen_path` rejects any snapshot file whose sha256 differs from its `source_index.json`.
- `tracking_points()` raises unless, for every plotted point, the table's per-frame counts, volume and wall time equal the receipt's.
- `segmentation_points()` raises unless every plotted WSL row's input volume, time and commit equal its receipt. For Windows rows it checks that the table values equal the receipt, plus the receipt's completion state, mask shape, label-dtype capacity, commit and RAM caps.

A passing tier-1 build therefore also re-checks all of these.

## Tier 1: rebuild from the frozen data (exact)

On Linux or WSL with uv, from a checkout of the figures repository at `FIGREPO_COMMIT` (the records below were made
at PR #8's head `958e372ae92762d2ba15a16d0a063737fad42f5e`):

```bash
cd "$FIGREPO" && git checkout --detach "$FIGREPO_COMMIT"
uv sync --frozen --extra images
CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images bfs-figures supp-figure-8      # -> results/<today>/supp_figure_8/
CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images bfs-figures supp-figure-9      # -> results/<today>/supp_figure_9/
CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images bfs-figures supp-figure-10     # -> results/<today>/supp_figure_10/
CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images bfs-figures build-supp-tables  # -> results/supp_tables/
```

**Why `--extra images`.** These figures do not need scikit-image, and they build the same bytes with or without it.
The first builds used a plain `uv sync --frozen`; the 2026-10-27 re-run of `run_all.sh` used the extra
(`verification/tier1_compare.out`). A plain sync, however, *uninstalls* scikit-image, after which Figures 1–4, S2–S6
and the graphical abstract fail in the same checkout. The earlier version of this guide said "no extras needed",
which is true for these builds but not for the checkout.

No GPU, D:/F: drive or model is needed. Measured here: S8 49–72 s, S9 30–54 s, S10 13–23 s and the tables 1–2 s. The environment resolved to Python 3.13.12 (conda base active) or 3.13.14 (clean shell), matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3 and scipy 1.18.1. Both gave the same bytes. `publish-figures` (which copies into `figures/` and writes the preview PNGs) was not run.

**Expected output at `FIGREPO_COMMIT`:** the sha256 under "Published bytes at `FIGREPO_COMMIT`" in
[Regenerate: three tiers](#regenerate-three-tiers). The table below is the past check against `figures/` at
`958e372ae` (2026-10-27); `supp_figure_8.pdf`, its pages 1 and 3, S9, S10 and `table_S4.csv` have changed bytes since:

| File | Published sha256 | Rebuilt here |
|---|---|---|
| `supp_figure_8.pdf` (= `.ai`) | `591980470b85e36d029fc69bde409ca55d52d438f362b89828df82b1bad91501` | **identical**, in two builds |
| `supp_figure_8_page1.pdf` | `4bbe8611abbe2a53ec4f0acf431cd9bc20d8230dfe5346223f3e58e372c89d97` | **identical** |
| `supp_figure_8_page2.pdf` | `e5668877ae0370cef67dc3ba17cd26f606496d33e6e60a831ecbf65b0c37e26a` | **identical** |
| `supp_figure_8_page3.pdf` | `92c0ca53fed97e480eff7552fc1f1f5d3885e8ecb048c6b771d5ac4321173d9f` | **identical** |
| `supp_figure_9.pdf` (= `.ai`) | `bd590be1e0455633896c4bd7f2071b52f6cd5b9c16b6c90e59f46647bde17258` | **identical** |
| `supp_figure_10.pdf` (= `.ai`) | `a7b2edd9ad710d0ef8d4d47e86af084b07f330bd68ffa847e1ba27dd9ffefc1a` | **identical** |
| `table_S4.csv` | `c8769ca5da327d9ac614094df3b02783641a2dc2cef6d08184dccfac5f39f665` | **identical** (238 rows) |
| `supplementary_tables.md` | `520c6b083713b43df00fd033aca48af96d57cb878fa67b92cf05dd1a9370f68f` | **identical** |
| `supplementary_tables.xlsx` | `432d62de6e1505d795daeb3a7b410d581c23941dc9abda14f243c746faa08041` | bytes differ; all four sheets are cell-identical. The only differing member is `docProps/core.xml`, which holds openpyxl's created/modified time. |
| `supp_figure_{8,9,10}.svg`, `supp_figure_8_page{2,3}.svg` | `2063eb66…`, `d1cfd6f0…`, `0ed7f338…`, `32ea1637…`, `335b0539…` | bytes differ on every build; identical after normalisation. matplotlib gives each marker and clip path a random id (`m` or `p` plus 10 hex digits), and the page-2/3 SVGs carry a `<dc:date>` save time. |

`verification/compare_outputs.py` makes the comparison, including the SVG normalisation and the xlsx cell comparison. `verification/run_all.sh` runs every check in this guide and compares each output with the recorded one (see `EVIDENCE.md`):

```bash
FIGREPO=<figures checkout> SCRATCH=<new empty folder> bash <BFS checkout>/reproducibility/performance/verification/run_all.sh
```

It writes its outputs to `$SCRATCH/out/`, never beside itself. The earlier version overwrote the recorded `*.out` files it was meant to be checked against.

## Tiers 2 and 3: raw inputs → runs → frozen data

> **Note (2026-11-12).** Every `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/…` path below is now under
> `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/…`, because the tree was moved off D:.
> See [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

For the 2026-10-27 checks none of these measurements was rerun (no GPU was available, and timing reruns need an idle machine). What was checked:

- every frozen file was re-hashed against its index and against the source still on D:/F:/home;
- the three staging scripts were re-run from those sources into scratch, and their output was compared with the committed folders;
- the S10 table was re-derived from its run logs;
- every legend number was recomputed from the tables.

### Hardware and protocol shared by the GPU runs

- **Workstation.** 2× NVIDIA RTX PRO 5000 Blackwell (47.8 GiB, sm_120), with a Windows host and WSL2 for the Linux runs.
- **One run at a time on one GPU.** The tracking and segmentation ladders used GPU 1 (`GPU-3f190142-…`); the 2026-10-22/24 queue used GPU 0 (`GPU-f59eb010-…`), both by UUID.
- **Idle gate before each run.** The target GPU had to hold no more than 1–2 GiB for 60 s, with no foreign CUDA, tracking or benchmark processes, load below 4, D: below 50 MB/s and Windows CPU below 10%. The thresholds of each run are written in its receipt (`gate`).
- **Caps.** The allocator was capped at 90% (CuPy `CUPY_GPU_MEMORY_LIMIT=90%`, torch fraction 0.9). Host RAM was killed at 150 GiB tree RSS or below 30 GiB available. A run that hit a cap is recorded as a limit, not a crash.
- **Contamination checks.** A run flagged `contaminated` (foreign GPU jobs, shared-memory spill) is excluded. One S9 point is excluded this way: `s3 / F3-H-S00_xy16` C0, which has `timing_valid: false`.

### Environments

The versions below are what the environments hold **today**, read from dist-info names; the receipts do not record package versions, so these are not proof of the versions at run time. The exceptions are the S10 log (PyTorch 2.12.1+cu132, CUDA 13.2) and the S10C log (PyTorch 2.14.1+cu132).

| Runs | Environment | Python / key packages (today) |
|---|---|---|
| S8 A–I (BFS and harness), S8 P scoring | WSL conda `~/miniforge3/envs/bfs2` | Python 3.13.13 · torch 2.12.1+cu132 · cupy-cuda13x 14.2.0 · tensorrt 10.16.1.11 · cellpose 4.2.1.1 · numpy 2.4.6 · pandas 2.3.3 · py-ctcmetrics 1.3.3 |
| S8 A–I and M–O HOCT | WSL conda `~/miniforge3/envs/hoct`, launched through `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/BFS_tracking_figure/tools/hoct_cuda_first.py` (sha256 `64603576…`) and the cap copy `hoct_cuda_first_cap.py` | Python 3.12.14 · hoct 0.2.0 · torch 2.11.0+cu128 · pyscipopt 6.2.1 · gurobipy 12.0.3 **without a licence**, so every HOCT run fell back to SCIP |
| S8 L (1 Tvox), S8 M–P, and the Table S4 rows of the 10-22/24 queue (jobs 2–6) | WSL conda `~/miniforge3/envs/bfs2-trt11` (`JOBS.md`) | Python 3.13.16 · torch 2.14.1+cu132 · tensorrt 11.1.0.106 · cupy-cuda13x 14.2.0 · cellpose 4.2.1.1 · numpy 2.5.4 · pandas 3.0.6 |
| S8 J/K and L (big155), 10-06 CPU ladder | Not recorded in `runtime.json` or in the provenance receipts read here. | — |
| S9 WSL C0 and OOC | WSL; the job specs name the trees (`/home/derekt/bfs_wt/segscale_base`, `/home/derekt/bfs_wt/segooc`). The python is not recorded in the receipts. | — |
| S9 Windows OOC | `C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe` (`win_queue.json`), running the `bfs2/` copy `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/work/segooc/windows/code/ooc_7285986cf` first on `sys.path` | Python 3.13.13 · bfs2 2.34.0 (not the code that ran) · torch 2.12.1+cu132 · tensorrt 10.16.1.11 · cellpose 4.2.1.1 |
| S10 A/B | BFS2 2.31.2 installer venv `C:\dev\BFS2_2.31.2_3.14t\BFS\.venv` (paths in the logs) | Python 3.14.5 (free-threaded build per `RESULTS.md`) · bfs2 2.31.2 · torch 2.12.1+cu132 · tensorrt 10.16.1.11 · cellpose 4.2.1.1 |
| S10 C | WSL. The log records PyTorch 2.14.1+cu132; the code commit is not recorded in `run.log`. | — |

### Code commits

| Runs | Commit | Where it can be obtained |
|---|---|---|
| S8 A–I BFS, at points whose ids fit in uint16 | `11d392c0e` (PR #777 head; #777 squash-merged as `fe69ff6c1`) | GitHub has the commit. Local branch `perf/segmentation-memory`; worktree `/home/derekt/bfs_wt/scaling_final` (clean) |
| S8 A–I BFS, `*_u32` arms (CE x100, x144 and the f10 x144–x576 points) | `91bb54089` = #777 + #780's orphan adoption + a uint32-label fix (`scaling2/README.md`) | GitHub has the commit. Local branch `fix/tracking-uint32-labels`; worktree `/home/derekt/bfs_wt/u32_measure` (clean) |
| S8 A–I harness | `scripts/benchmark_ctc_tracking.py` of those trees; receipt `harness_sha256` = `8ddad759…` / `53b4ed60…`, equal to the files there | as above |
| S8 J/K zoom1–4 | `3ec5138dc` | PR #803 commit (squash-merged as `5960ac428`); on GitHub and a remote ref |
| S8 J/K zoom6, zoom8; S8 L big155 | `d961bb597` | PR #803 commit; on GitHub and a remote ref |
| S8 L 1 Tvox, Table S4 TRIF t32/t64 (job 3) | `dff9f7f9d` (PR #847 head; squash-merged as `60d2bcb7c`) | GitHub; remote ref; worktree `/home/derekt/bfs_wt/scaling3_fix847` (clean) |
| S8 M–P, Table S4 identity gate (job 2) and zoom-4 rows (job 6) | `2f8bea617` (#842, on main) | main |
| S9 C0 (WSL) | `71fa5d368` (receipt `code_sha` of every plotted C0 row that records one) | GitHub has the commit. Local branch `fix/tracking-uint32-labels`; worktree `/home/derekt/bfs_wt/segscale_base` (clean) |
| S9 OOC (WSL) | `fb976f7e7` | GitHub branch **`archive/s9-ooc-fb976f7e7`** (present on 2026-10-27; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`). It had answered HTTP 422 earlier that day. Also the local branch `perf/segmentation-out-of-core` and `D:\…\segooc\windows\code\ooc_fb976f7e7` |
| S9 OOC (Windows), all 4 points incl. 353.522 Gvox | `7285986cf` | GitHub branch **`archive/s9-ooc-7285986cf`** (2026-10-27). Also the local branch `perf/segmentation-out-of-core` (worktree `/home/derekt/bfs_wt/segooc`, clean) and the copy `ooc_7285986cf` on D:. That copy's 372 non-cache files equal `git show 7285986cf:<path>`: 361 byte for byte, and 11 `.bat` files after CRLF→LF. |
| S9 small-mask control (C0 Windows) | reused from `e29bda9bc` (`REUSED.txt`, `source_index.json`) | GitHub branch **`archive/s9-ooc-e29bda9bc`** (2026-10-27). Also the local branch `perf/segmentation-out-of-core` |
| S10 A/B | BFS2 2.31.2 installer (`RESULTS.md`, log paths) | release 2.31.2 |
| S10 C | not recorded. `source_audit.json` cites BFS PR #834 (timing-cache replay, merged as `f1d747833` on 2026-10-20). | — |

### S8 A–I: tiled CTC tracking ladder (scaling2)

**Inputs** are generated under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/scaling2/{CTC,TRIF}\`. `CTC\` alone is 482 GB, and all 19 datasets the plotted receipts name are still present:

- **CE.** `make_scaled_ce2.py <n> <frames> [--suffix -f10]` tiles CTC training `Fluo-N3DH-CE` sequence 01 (`F:\BFS_tracking_figure\CTC\training\Fluo-N3DH-CE`) n×n. That gives `Fluo-N3DH-CE-x<n²>[-f10]`. Tile k adds k·(max label+1), labels become uint32 past 65,535, and the detections are the silver-truth masks (`--detections st`).
- **TRIF.** `make_trif_ladder.py c8 c4 c2 x1 t2 t4 t8` crops or tiles `Fluo-N3DL-TRIF` sequence 02, frames T060–T079, from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/CTC/dev/Fluo-N3DL-TRIF`. The detections are the GT TRA markers (`--detections tra`).
- **Object counts.** Exact per-frame counts are in `object_counts.json`, and the build checks the table against them.

**Commands.** Each receipt records its command (`point.json` `cmd`). For example, BFS CE x16 at 40 frames:

```bash
~/miniforge3/envs/bfs2/bin/python - run --ctc-root /mnt/d/BFS_tracking_figure/scaling2/CTC \
  --out /mnt/d/BFS_tracking_figure/scaling2/runs/bfs_ce16 --datasets Fluo-N3DH-CE-x16 \
  --sequences 01 --detections st --scale 1.0 0.09 0.09 --overwrite --methods bfs
#   stdin = work/scaling2/bench_mon2.py, which runpy-runs the worktree's scripts/benchmark_ctc_tracking.py
#   and records CuPy pool use; launched by work/scaling2/runpoint.py, queued by ladder.py
# TRIF: --ctc-root .../scaling2/TRIF --datasets Fluo-N3DL-TRIF-<pt> --sequences 02 --detections tra --scale 0.38 0.38 0.38
# HOCT: python scripts/benchmark_ctc_tracking.py run ... --methods hoct --hoct-cmd <hoct env python> <hoct_cuda_first_cap.py>
```

**Scripts.** The queue, gate, launcher and monitor (`ladder.py`, `gate2.py`, `runpoint.py`, `bench_mon2.py`) and the tables (`analyze.py`, `per_tile.py`, `build_readme.py`) are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/work/scaling2/`. They are in no repository; their sha256 are in `verification/run_scripts.sha256`. `analyze.py` writes `scaling_limits.csv` and `scaling_fits.csv`, and `per_tile.py` writes `per_tile.csv`. These were frozen on 10-05 into `performance_scaling_2026-10-05/raw/tracking/` together with all 51 receipts, 33 of which are plotted.

**Expected numbers** (`scaling2/README.md`, rechecked in `verification/legend_numbers.out`):

- largest completed BFS point: CE 10 f x400, 5.075 Gvox/frame and 143,840 objects/frame, in 1,287 s;
- TRIF t8, 14.196 Gvox/frame (283.92 Gvox per movie), in 1,856.34 s at 4.44 GiB;
- HOCT completes TRIF t4 and hits the 150 GiB host-RAM cap at t8. On CE, SCIP hits HOCT's 7,200 s ILP limit, which gives incumbents at CE40 x36 and CE10 x144, and no usable solution at x64 and x225.

### S8 J–L: masks-only CPU out-of-core tracking, and the 1 Tvox demonstration

**J/K, 10-06.** The inputs were five frames of a synthetic nuclei tile zoomed k-fold, at fixed object counts, under `/home/derekt/ooctrack_dev/ladder/z<k>/` (`JOBS.md` gives `z4/{big/t000-t004.tif, tiles.json}`).

- Only `z3`, `z4` and `z8` are still present; the other zoom levels' inputs are gone.
- `stage_ooc_tracking_scaling.py` reconstructs the other shapes from z3 / 3 · k, and checks the three that exist.
- The runner is `ooc_run.py` on 4 CPU threads, with the RAM arm `track_ooc` off and the OOC arm `track_ooc=True`.
- The CTC export is timed separately and is not in `wall_s`.
- The frozen data are `tracking_ooc_2026-10-22/points.csv` plus the 28 runtime receipts, provenance receipts and tile files it was built from.

**L, CPU point.** `big155_ooc` (10-06, `d961bb597`): 155.325 Gvox/frame, 153,600–155,648 objects/frame, 1,757.0 s tracking and 3.77 GiB peak RSS. It gives 308 tracks and 8 parent links per tile, equal to the single tile `big155x1_{ram,ooc}`.

**L, GPU point.** Job 4 of the 2026-10-22 queue, `jobs/60_job4_tvox.sh`, rerun on 10-24 at `dff9f7f9d`:

- **Input.** The frames are synthetic `tile_r6` (`/home/derekt/ooctrack_dev/synth/tile_r6`), padded (2,16,16), zoomed 3 and tiled 33×10×10 over 3 frames. That is 1,001.119 Gvox/frame and 990,000–1,003,200 objects/frame.
- **Settings.** It ran with `track_ooc=True` and `track_ooc_ram_gb=16`.
- **Numbers.**
  - 14,423.7 s tracking plus 8,135.2 s CTC export;
  - 43.37 GiB peak RSS;
  - a whole-device GPU peak of 1,956 MiB against a 383 MiB idle baseline;
  - 1,016,400 tracks;
  - 308 / 8 per tile, matching the single-tile reference `tvox_ref_ooc`.
- **Generated frames are gone.** They were deleted after the run; only `tvox/tiles.json` and the reference remain.

### S8 M–P: 50k–1M objects/frame GPU ladder (job 5)

- **Generation.** `work/million2/gen_ladder.sh` with `gen_synth.py` generated ten-frame synthetic series `syn{50k,100k,250k,500k,1000k}` (nuclei radius 3.5 µm; `--div-rate 0.045` division attempts, of which 0.70–0.79% per object and frame were realised, see Discrepancies) and the control `ctl1000k_r7` (125,000 nuclei of twice the radius in the same 4.27414276 Gvox).
  - Each run's `synth.json` and `01_GT/TRA/man_track.txt` are kept in `fresh_2026-10-22/job5/CTC/<ds>/`.
  - The images and masks were deleted after scoring.
- **Runs.** `ladder_m.py` and `runpoint_m.py` ran on GPU 0 at `2f8bea617` under the 90% cap.
- **HOCT.** It was run at 50k (`45_job5_hoct_rerun.sh`) and hit `GPU limit (90% cap): torch OutOfMemoryError`. The uncapped validation `hoct_syn50k_nocap` reached 47.29 GiB on the device and died with `CUDA error: out of memory` (its `run.log`). It is outside the fits.
- **Scoring.** `score_point.sh` used the `bfs2` env's py-ctcmetrics on compacted CTC output.
- **Fits.** `analyze_m.py` wrote `ladder.csv` and `fits.csv` (its lines 81 and 121), which `stage_fresh_queue_tracking.py` copied verbatim.

**Fitted exponents** (`fits.csv`, n = 5):

| Metric | Exponent | 95% CI half-width | R² |
|---|---|---|---|
| s/frame | 1.110 | 0.020 | 0.9997 |
| peak RAM | 0.961 | 0.053 | 0.996 |
| GPU allocated | 0.320 | 0.345 | 0.713 |

Scores for BFS syn1000k: TRA 0.99999, LNK 0.99988, BIO(0) 0.9460, OP_CLB(0) 0.9729.

### S9: segmentation scaling ladder

**Inputs.** The ladders tile real stacks with `make_stacked.py` ("plain translation copies of the source crop, C order over (z, y, x) tiles"). The output is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/segscale/volumes/<name>.tif` (and `segooc\volumes\` for xy128–xy512), each with a `<name>.json` that records source, tiling, shape and voxels:

- **`s1_ds1`, `s1_ds2`.** The source is lattice T0200: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0/stitched_with_metadata_S0_C1_T0200.tif`, 702×970×1014 uint16. For example, `lat_T0200_xy8` tiles it (1,2,4), giving 702×1940×4056 = 5.524 Gvox.
- **`s3`.** The source is F3-H-S00 `h2b` + `caax`, tiled x1…xy32. The `h2b` volume's source (`F3-H-S00_h2b_x4.json`) is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/3500008161_20251118_Nikon1_25.23_40.6_S0/…_S0_C1_T0001.tif`.

**Models.**

- **WSL.** Model key `h2b_cpdino_wsl` (and `caax_cpdino_wsl` for s3), from `D:\…\segscale\models\`. `manifest.json` has no hashes for these two keys, so they were hashed here (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/models.out`):
  - the H2B weights are `61402296…`, the same checkpoint as Figure 2's cpdino;
  - the CAAX weights are `b287c73d…`;
  - the two WSL-built fp16 engines are 617,422,564 B (`cb86ba64…`) and 617,943,756 B (`824a13a8…`), hashed on 2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/engine_hashes.out`). The same file re-hashes the `h2b_cpdino_f2` engine: `4a54a844…`, equal to `manifest.json`.
- **Windows.** `h2b_cpdino_f2` = `H2B_3D_compare_cpdino`, weights sha256 `61402296…`, engine `4a54a844…`, the same weights and engine as Figure 2 (`manifest.json`).

**Parameters** (job spec `params`, 780–781 keys, in `segscale/specs/*.json` and `segooc/specs/*.json`):

- `seg_nuclei_method=3d_flows`;
- `seg_use_tensorrt=true`, `seg_roi_enable=True`;
- `seg_downsample=2`;
- s1 uses anisotropy 1.0 with voxels 0.14499 µm (checked on the `s1_ds2` specs);
- s3 uses anisotropy 3.09 with `seg_boundary_mode=expand_cells`. **At both run commits `expand_cells` has no effect**; see Discrepancies.

**Runners.**

| Runs | Runner | Protocol copy frozen in the figures repo |
|---|---|---|
| WSL | `work/segscale/ladder.py` and `runseg.py` (C0); `work/segooc/ooc_queue.py` and `runseg.py` (OOC) | `performance_scaling_2026-10-05/raw/protocols/` |
| Windows | `win_queue.py plan` then `run`, which calls `win_ooc.py <win_queue.json> <arm>` | `segmentation_scaling_2026-10-06_windows/raw/protocols/` |

**Tables.**

- `work/segooc/analyze_ooc.py` wrote `segooc/analysis/points.csv`, `fits.csv` and `stages.csv`, frozen on 10-06 into `segmentation_scaling_2026-10-06_corrected`.
- The 353.522 Gvox endpoint was imported on 10-08 by `scripts/stage_windows_scaling_addendum.py`, which is committed in the figures repo.

**Masks.** The saved Windows masks are hashed in the snapshot indexes and were re-hashed here in full:

| Point | Mask | sha256 |
|---|---|---|
| xy8 | 24.7 MB | `dff46517…` |
| xy64 | 192.7 MB | `92cbf777…` |
| xy256 | 752.3 MB | `90c3eca9…` |
| xy512 (353.522 Gvox) | 1,874,756,496 B, uint32, (702, 15520, 32448) | `1bf5a97c…` |

The xy8 OOC mask equals the reused C0 control (`dff46517…`).

**Expected numbers.**

- **Largest point, Windows OOC xy512.** 353.522 Gvox input and 103,044 nuclei, in 38,719.5 s including mask saving. Peaks: 34.70 GiB private committed, 41.36 GiB working set, 8.87 GiB GPU and 928.46 GiB scratch.
- **Largest WSL point, OOC xy64.** 44.190 Gvox and 12,857 nuclei, in 3,290.3 s. Peaks: 23.29 GiB anonymous RSS, 113.93 GiB tree RSS and 103.95 GiB scratch.
- **Exactness.** Mask exactness covers only the small controls: 149 comparisons over 46 distinct masks are byte-identical (`compare.csv`), plus the xy8 Windows control.

### S10 A/B: single-stack throughput (2026-08-26)

> **Note (2026-10-31).** This section and its checks describe the August run, which the figures repo plotted at
> `958e372`. Since bfs-paper-figures #15 (`a07d6f8`), S10 A/B, Table S4's throughput block and Figure 1D plot the
> **October 22 run** instead.
>
> - **The October run.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022`, BFS `2f8bea617`, native Windows. It is archived in the
>   figures repo as `data/performance/october_2026/`, and the August table stays there as `results_august_2026.csv`.
> - **Its rerun on BFS main `df2b8ce56`.** The October run was rerun on main in WSL on 2026-10-30, with the same
>   steps. Every inference time came out 3–23% shorter, and all 79 exact checks pass
>   ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-s10-ab)).
> - **The raw ND2.** That rerun staged the file list's raw ND2 and hashed it: `3500008816_20260624_B2_1.nd2`,
>   3,469,488,128 bytes, sha256 `1d62ff83ecdc2276d9903031188af698e1555f38d1ea2a4463f262ace0d2e210`.

- **Input.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/bfs_3.14t_ProcessingTest/preprocessed/LabelFree_Crop/3500008816_20260624_B2_1_S0`, label-free predictions with nuclei C4 and cell C5, 197×810×803.
- **Models.** Nuclei use `H2B_3D_compare_cpdino`; cells use the built-in `cpdino`. Denoise is Cellpose 3 `denoise_cyto3` on 2 channels.
- **Runs.** One variant at a time on idle GPU 1. The parameter CSV of each variant is in `configs/seg_<V>_*.csv` / `den_<V>_*.csv`, the log in `logs/`, and the GPU state before and after each run in `gpu_snapshots/`.
- **The table.** `results.csv` was copied into `data/performance/results.csv`, which equals it after CRLF→LF.
- **Reproducing it.** `RESULTS.md` says the sweep was later scripted as `scripts/benchmark_performance.py`. That script is on BFS main: it was added by #717 (`c7a9e5de9`, 2026-08-27, the day after the archived run) and last changed by #721. To rerun it, see the example in its docstring: `--bfs-python`, `--cli BFS_cli.py`, `--base-config`, `--project-root`, `--out`, `--gpu`, `--keep-outputs`.
  - It has no variant H, because `seg_compile_model` was removed.
  - Results are comparable only within one GPU/driver pair (its docstring).
  - The archived run itself was manual. Its per-variant parameter CSVs in `configs/` are the authoritative settings, and they were not diffed against the script's `VARIANTS` here.

**Re-derived here.** All 8 segmentation rows' nuclear and cell inference times and object counts equal the `*_cellpose_inference` timer lines and the "Found N objects" lines of the logs. Each denoise value equals the span from the first channel line to the end of `preprocessing_total`:

| Variant | Re-derived | Table |
|---|---|---|
| P | 82.42 s | 82.4 |
| Q | 61.49 s | 61.5 |
| R | 29.11 s | 29.1 |

**P2 (warm PyTorch, 61.7 s) has no log in `logs/`.**

### S10 C: TensorRT rebuild reproducibility (2026-10-13)

- **Arms.** There are 7 denoise arms, `repro_dntest/{a…g}`, and 4 segmentation arms, `repro_segtest/{s1…s4}`. Each arm produced three early Liberali frames: `fused.ome_S0_C0_T000{1,2,3}.tif` in the denoise arms, and `…_cp_masks.tif` in the segmentation arms.
- **Comparisons.** `scripts/stage_trt_reproducibility.py` compares the saved arrays voxel by voxel. The arms s3 and s4 must log `saved TensorRT timing cache`.
- **Expected.** Same saved engine, cache replay and strict replay give 0 changed voxels in all 18 comparisons. A fresh engine changes 7.92–8.15 M denoised voxels per frame and 1–3 segmentation label voxels, and the segmentation frames hold 1, 1 and 3 instances.

### Table S4

`build_supp_tables.table_s4()` concatenates the eight tables listed above, with an `experiment` column. It adds no computation, so it is exact whenever its inputs are.

### Pending, not in any figure

A teravoxel real-image segmentation run on Beaker (experiment `01M5T0H4KAS76VEY67RFHJ915M`) is still running. It is not in S9 or in any table, and was not queried here. S9's largest point remains the 353.522 Gvox Windows run.

> **Update (2026-10-31).** That ROI-on run found 309,175 nuclei, but its mask failed to save (S9 legend).
>
> - **What S9 plots now.** bfs-paper-figures #14 (`f4c1dd9`) added a 1.06-Tvox point to S9 and Table S4: one
>   out-of-core run with ROI detection off, on one H200 on Beaker, BFS `4b66ae47c` (#851). It processes 1,060.567
>   input Gvox and saves 300,945 nuclei.
> - **No rerun.** The authors keep that run as the record and it was not rerun. The spot checks of S8, S9 and
>   Table S4 on BFS main `df2b8ce56` are in
>   [`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figures-s8-s9-table-s4-spot-checks).

## Run it yourself: GUI and headless

`<repro>` below is this `reproducibility/` folder, from the BFS branch `feat/reproducibility-workflow` (PR #841).
Current main does not contain it yet. That was still true of `1f79d49aa` on 2026-11-12.

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

The commands below targeted BFS main `df2b8ce56`, which was current on 2026-10-31. Each cell says what had been done with that route by then. The status on `1f79d49aa` is in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

| Part | GUI | Headless (`bfs` CLI) | Beaker |
|---|---|---|---|
| S8 A–I | not available (benchmark harness) | not available (benchmark harness; its spot rerun is below) | not available (no `bfs batch` step) |
| S8 J–L, M–P | not available (benchmark harness) | not available (benchmark harness; not rerun, and the generated 1 Tvox and synthetic inputs were deleted) | not available (no `bfs batch` step) |
| S9 | not available (benchmark harness; the OOC and monitor paths are the measurement) | not available (benchmark harness; its spot rerun is below) | not available (no `bfs batch` step) |
| S10 A (segment) | CPU-checked only (the August CSVs: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | **executed on GPU** (2026-10-30, `df2b8ce56`: the October sweep, `scripts/benchmark_performance.py` → `bfs segment --params_csv` per variant; `republish_v5\s10\compare\`). The `bfs batch` form below with the August CSVs is CPU-checked only. | **executed on GPU** (2026-10-31, image of `df2b8ce56`, variant F only, `s10a_F`). Masks against the headless rerun: nuclei 181/181, cells 198/198 matched ([record](../regen_main/beaker/README.md)). Cluster timings are not comparable |
| S10 B (denoise) | CPU-checked only (the August CSVs, as above) | **executed on GPU** (same run: `bfs preprocess --params_csv` for P, P2, Q, R) | not available (not planned) |
| S10 C | CPU-checked only (the arms' CSVs, as above) | CPU-checked only (not rerun) | not available (not planned) |
| Table S4 | follows S8–S10 | follows S8–S10; the TRIF x1 rows' harness was spot-rerun (below) | follows S8–S10 |

**What ran on GPU this week**, all on `df2b8ce56` with `/home/derekt/envs/bfs2-t114`. The comparison with the
archived runs is in
[`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figures-s8-s9-table-s4-spot-checks), and the
scripts are archived in [`../regen_main/s10/`](../regen_main/s10/) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/spot/`.

- **S10 A/B, the October sweep replayed.** `run_s10.sh`, which stages the October project with only its Windows
  paths rewritten (`prepare_project.py`). It then runs, behind a 120 s idle gate per step, warm-up, run 1 (A–G),
  run 2 (A, E, F, G), P cold, P warm, Q, the R engine build, R and R2. Each step is:

  ```bash
  python scripts/benchmark_performance.py --bfs-python <bfs2-t114 python> --cli republish_v5/s10/bench_cli.py \
      --base-config <work>/project/configs/base.csv --project-root <work>/project --out <work>/results/<step> \
      --gpu <n> --keep-outputs --allow-destructive-cleanup --timeout 10800 --variants <variants>
  ```

  The October `base.csv` has no `seg_tile_grid` row and leaves `seg_roi_extend_dim_edges` at its default. October's
  `2f8bea617` already filled the anchored grid and had #825, so neither row is added, unlike for the August CSVs below.
- **S8 spot check.** `spot/bin/run_s8.sh`: CE x9, sequence 01, 40 frames, two repeats. It runs the tree's
  `scripts/benchmark_ctc_tracking.py run … --methods bfs` through scaling2's `bench_mon2.py`, as the plotted point did.
- **S9 spot check.** `spot/bin/run_s9.sh`: `lat_T0200_xy8` out of core, WSL. It builds the engine (untimed), then runs
  two timed repeats of `spot/bin/s9_seg_job.py`, with the archived spec's parameters.
- **Table S4 spot check.** `spot/bin/run_s4.sh`: TRIF x1, sequence 02, first 10 frames, `track_ooc` off and on,
  through job 3's `prof_run.py`.

**Raw inputs.**

- **S10.** The ND2 `3500008816_20260624_B2_1.nd2` and its black reference `br_20260622.nd2` are FMS files, and both
  are public on S3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/s3_head_2026-10-31.out`). The rerun staged them
  from `\\allen` and hashed them (`1d62ff83…`, `6af3118e…`). The runs read only their metadata, because the
  stage images already exist.
- **S8 and Table S4.** The public CTC training data (`../ctc/README.md`, step 1), tiled locally on D:.
- **S9.** Tiled copies of one AICS61 lattice frame, on the local D: and F: drives.

Only S10 came from `bfs batch` runs, so only S10 has parameter CSVs to pin. S8 and S9 came from benchmark
harnesses, whose resource monitor, idle gate and caps are not part of BFS.

| Part | Produced by | How to run it again |
|---|---|---|
| S8 A–I | **Harness.** `scripts/benchmark_ctc_tracking.py run …` from the run's BFS tree, through `work/scaling2/runpoint.py` and `bench_mon2.py` | Each receipt's `point.json` `cmd` holds the full command (the example under "S8 A–I"). For one sequence's tracking, see the CTC guide's "Run it yourself" (`../ctc/README.md`). |
| S8 J–L | **Harness.** `ooc_run.py` for J/K and big155. Its docstring gives the invocation: `MASKS=<dir> ARM=<name> [EXTRA='{json}'] python - < ooc_run.py`, from a worktree root. Job 4 for the 1 Tvox point: `jobs/60_job4_tvox.sh` | The 10-06 copy, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/work/ooctrack/ooc_run.py`, is byte-identical to the 10-22 queue's `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/work/fresh_queue/lib/ooc_run.py` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/ooc_run_hashes.out`). The other scripts' sha256 are in `verification/run_scripts.sha256`. Job 4's generated inputs are deleted. |
| S8 M–P | **Harness.** Job 5: `work/million2/ladder_m.py`, `runpoint_m.py`, `score_point.sh` | As above. The synthetic images were deleted after scoring. The generator `gen_synth.py` and the kept `synth_<ds>.json` files describe them; regenerating them was not tried. |
| S9 | **Harness.** `python work/segscale/runseg.py --arm NAME --spec SPEC.json --wt TREE [...]` (its usage line) for C0 and OOC in WSL; `win_queue.py plan` / `run`, then `win_ooc.py <win_queue.json> <arm>`, on Windows | The parameters are the job specs' `params` (780–781 keys, JSON), not CSVs: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/segscale/specs/`, `segooc\specs\`. No GUI equivalent exists, because the OOC and monitor paths are the measurement. |
| S10 A (= Figure 1D) | `bfs batch <seg_V csv> <file list> --stages segment`, one variant at a time (log header: "Batch Processing Configuration … Stages: segment") | `paper_params/s10/seg_{A..H}_*.csv` with `paper_params/s10/file_list_20260825_115904.csv`. The list keeps 1 of its 379 rows (`selected=True`). |
| S10 B | `bfs batch <den_V csv> <file list> --stages preprocess` | `paper_params/s10/den_{P,Q,R}_*.csv`, same list. These are the files in `F:\bfs_3.14t_ProcessingTest\configs\bench\` that the runs loaded (mtime 09:20, before the 09:21–09:34 runs). The archived `configs\den_*.csv` copies differ from them in one row, `denoise_skip_if_exists` (False there, True here). |
| S10 C | `bfs batch --stages preprocess` (arms `repro_dntest/a…g`) and `--stages segment` (`repro_segtest/s1…s4`), 2026-10-13 | `paper_params/s10c/{dntest,segtest}_<arm>_{processing_parameters,file_list}.csv`. These are the arms' own `configs/` and `paths_csv/` files. Each CSV's mtime is 0–2 s before its run's first log line, as expected when `bfs batch` migrates the CSV as it loads it. |

The pinned files have carriage returns removed (the repo stores `*.csv` with LF). `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/SOURCES.out` lists
every source and both sha256. Run from this folder, `python3 ../common/pin_params.py paper_params/SOURCES.tsv --check`
re-checks them against D: and F:. Every row passes `bfs tune analyze --stages <stages>` with 0 errors, on main
`f30b1d277` (2026-10-27, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/tune_analyze.out`) and on `df2b8ce56` (2026-10-31,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/tune_analyze_df2b8ce56.out`, same findings). The command is in `../fig1_platform/README.md`, "Run it
yourself". The
S10 file list's ND2 is on `\\allen` and cannot be read from WSL here, so that metadata check is reported as
unreadable. The S10C lists point at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/…` and were read.

**S10 A/B headless, on BFS main.** These steps were written for `df2b8ce56`; on `1f79d49aa` the command and the pinned CSVs were checked statically (see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)). Run from the root of the BFS checkout. Copy the CSV, because `bfs batch`
rewrites the CSV it is given.

```bash
cd <BFS main checkout> && python -c "import bfs2; print(bfs2.__file__)"   # must be inside this checkout
mkdir -p <proj>/configs <proj>/paths_csv <proj>/preprocessed/LabelFree_Crop
cp <repro>/performance/paper_params/s10/seg_F_trt_roi_ds2.csv <proj>/configs/processing_parameters.csv
cp <repro>/performance/paper_params/s10/file_list_20260825_115904.csv <proj>/paths_csv/file_list.csv
cp -r $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/bfs_3.14t_ProcessingTest/preprocessed/LabelFree_Crop/3500008816_20260624_B2_1_S0 <proj>/preprocessed/LabelFree_Crop/
# edit the CSV: project_root, raw, file_list_csv -> <proj>; seg_model_nuc -> the H2B_3D_compare_cpdino checkpoint
#   (sha256 614022963be8...); seg_gpu_device(s) -> an idle GPU; add seg_tile_grid,cellpose (see below)
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages segment --output-dir <proj> --gpu
```

S10 B is the same with a `den_*.csv`, `--stages preprocess` and `cp3_python` set to the bfs2-cp3 interpreter. Its
file list's ND2 and black reference are on `\\allen`.

Things that differ on BFS main. They were checked on `f30b1d277` and `df2b8ce56`, and all four still hold on `1f79d49aa`:

- **Tile grid.** None of the S10 CSVs has a `seg_tile_grid` row, and main fills it with `anchored`, which changes
  the masks (`CHANGED_DEFAULTS`, `bfs2/config/params_io.py`). Add `seg_tile_grid,cellpose` to keep the tiling these
  runs used.
- **Variant H** sets `seg_compile_model=True`. Main has no such parameter (no match under `bfs2/` at `f30b1d277` or
  at `df2b8ce56`), so H cannot be rerun as such.
- **Engines.** Main's `pyproject.toml` at `f30b1d277` required `tensorrt>=11.1,<11.2` (the 2026-10-30 rerun loaded
  TensorRT 11.4.0.106 on `df2b8ce56`; `1f79d49aa` pins `tensorrt==11.4.0.106`), and the 2026-08-26 runs used TensorRT 10.16.1.11. Engine plans do not cross TensorRT versions, so every engine is rebuilt, and a rebuilt engine changes
  denoised voxels (S10 C) as well as the timings.
- **The scripted sweep.** `scripts/benchmark_performance.py` reruns this sweep headless (see "S10 A/B").

**S10 GUI, on BFS main.** These steps were written for `df2b8ce56` and not re-run on `1f79d49aa`.

1. Change project, then Create Project Dir.
2. Import Parameters CSV with one variant's CSV.
3. Load Data with the file list (it selects the one `selected=True` row).
4. Run the Segment page (untick "Skip if Exists") or the Preprocessing page (untick "Skip if exists").

The published numbers are the `*_cellpose_inference` and `preprocessing_total` timer lines of the `bfs batch`
logs. A GUI run's log was not compared with them, and timing comparisons hold only for one GPU/driver pair under the
idle-gate protocol (below).

**Why the GUI and `bfs batch` agree.** For tracking, `tests/test_ui/test_track_page_request_parity.py` passed 12/12
on main (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`). For preprocessing, segmentation and tracking, the Figure 6 GUI and
headless runs of one CSV gave byte-identical outputs. That record is kept with the Figure 6 guide, in
[`../fig6_liberali/`](../fig6_liberali/), which is written separately; it was not re-checked here.

**No measurement was rerun for the 2026-10-27 checks.** The 2026-10-30/31 reruns are listed under "Route status"
above.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside a BFS image through [`../common/beaker_run.py`](../common/BEAKER.md).
On 2026-10-31 that was the image of BFS main `df2b8ce56` (`derekt/bfs2-gpu-main-df2b8ce56`), which was then
`beaker_run.py`'s default. Its default is now `--image latest`, the newest release's image. The 2026-11-08 regen
queue ran these routes on `derekt/bfs2-gpu-v2-40-0` (v2.40.0, `af631657c`); see
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).
`plan` is a dry run. `run`, `status`, `fetch` and `clean` follow it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/performance/paper_params
L=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/bfs_3.14t_ProcessingTest/preprocessed/LabelFree_Crop/3500008816_20260624_B2_1_S0
$B plan <stage>/s10a_F --run s10a_F --stages segment --batch-arg=--gpu --allow-local \
    --params $PP/s10/seg_F_trt_roi_ds2.csv --filelist $PP/s10/file_list_20260825_115904.csv \
    --project-dir "$L=preprocessed/LabelFree_Crop/3500008816_20260624_B2_1_S0" \
    --set seg_model_nuc=/app/models/segmentation_models/nuclei/H2B_3D_compare_cpdino --add seg_tile_grid=cellpose \
    --set br_path= --set label_free_model_dir=models/labelfree
$B run <stage>/s10a_F
```

`label_free_model_dir` must name a folder: the CSV has `label_free_enabled` true, and main refuses an empty row before
it segments ("Label-free enabled but label_free_model_dir is empty"), even though a segment-only run never loads the
model. `models/labelfree` is the image's copy (the job runs from `/app`). The first Beaker attempt, with the row
emptied as these commands used to do, failed that way.

Variant F ran on 2026-10-31 (workload `01M69B26BYCYRPWQPMKDXQ4PD6`, 2 min on an L40S;
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s10a_F/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s10a_F/commands.sh`)). For comparison with the headless rerun,
which replayed the October sweep with no tile-grid row, it used `--add seg_tile_grid=anchored` (main's default)
instead of `cellpose`, and wrote `seg_roi_extend_dim_edges=True` out. Its inputs hash equal to the published S10
inputs. Its masks match the headless rerun's: nuclei 181/181 matched (mean IoU 0.9989) and cells 198/198 (0.9991),
with 3,736 and 20,468 voxels assigned to a different object. For scale, the headless rerun against the October 22
run differs by 2,128 and 8,800 such voxels.

The S10 checkpoint is baked into the image with the same sha256 (`614022963be8…`). The other S10 A variants use
the same command with their `seg_*` CSV. S10 B uses a `den_*` CSV, `--stages preprocess` and
`--upload-from-filelist`. **Timings from a cluster GPU are not comparable with the published ones**, which were
measured on the workstation's GPUs. The route reproduces the masks, not S10's numbers. S8 and S9 came from
benchmark harnesses, not `bfs batch`, so they have no Beaker route.

## What a rerun must match

| Quantity | Status | Evidence |
|---|---|---|
| S8–S10 PDFs, Table S4, `supplementary_tables.md` | **Bit-exact** from the frozen data, in this environment | `verification/tier1_compare.out` |
| SVG, xlsx | Equal after removing random ids and save timestamps | same |
| Frozen tables vs their sources on D:/F:/home | 948/948 snapshot files equal their index. Of the 914 source files behind the 10-05 snapshot, 908 are unchanged; the 6 that changed are explained in Discrepancies. All 155 audit sources match, and all 5 saved masks match. | `verification/verify_sources.out` |
| Staging re-export | `tracking_ooc_2026-10-22` and `trt_reproducibility_2026-10-22` are **byte-identical**. `tracking_fresh_2026-10-24` has 80/84 byte-identical; the other 4 are equal after CRLF→LF. | `verification/reexport.out` |
| Object counts, voxel counts, tracks and links per tile, label counts | Should reproduce exactly on the recorded commit and inputs. **Not demonstrated by a rerun here.** | Related evidence only: the in-RAM and OOC arms gave byte-identical outputs over 10 sets (job 2), and the 149 segmentation exactness comparisons are byte-identical |
| CTC scores (S8 P), TRT array checks (S10 C) | Should reproduce exactly on the same commit, engine and inputs (not rerun here). The S10C comparisons were recomputed here from the saved arrays, byte-identically. S10C's "fresh engine" rows are by design **not** reproducible: a rebuilt engine without the timing cache does not reproduce its output, which is what #834 addresses. | `comparisons.csv` |
| Wall time, RSS, GPU memory | **Tolerance-equal at best, and the archive holds no repeat of any identical configuration**, so the run-to-run spread is not measured. See below. | — |

**Timing spread found in the archive.** None of these comparisons is a pure repeat:

- **Same datasets, later code.** CE x9, x36 and x64 (40 f) and TRIF x1 (20 f) were tracked again on 10-22/23 (job 2 `base` arm, `2f8bea617`, `bfs2-trt11`, through job 2's runners in `JOBS.md` rather than the scaling2 harness). They took:

  | Point | Job 2 | Published | Change |
  |---|---|---|---|
  | CE x9 | 73 s | 83.44 s | −12.5% |
  | CE x36 | 245 s | 313.33 s | −21.8% |
  | CE x64 | 452 s | 583.25 s | −22.5% |
  | TRIF x1 | 305 s | 316.01 s | −3.5% |

  The published points used `11d392c0e` and `bfs2`.
- **Run state.** In S10B the cold and warm PyTorch denoise runs took 82.4 s and 61.7 s (P and P2).
- **Overlap.** `JOBS.md` notes that `trif_t32_on` (Table S4 only) overlapped other CPU work and may be perturbed by a few percent.

**A rerun of the published timings needs:**

- the recorded commit (table above);
- the recorded environment;
- the same GPU model and driver class;
- the idle-gate protocol.

The archive gives no basis for a per-point tolerance tighter than the spreads above, which run from 3.5% to 22.5% between code versions. The fitted exponents (`scaling_fits.csv`, `segmentation_source_fits.csv`, `fits.csv`) are the quantities to compare, against their published 95% intervals. That is a recommendation drawn from the numbers above, not a measured tolerance. On current main, timings are expected to move: they already did between `11d392c0e` and `2f8bea617`.

## Discrepancies between notes and files

1. **`tracking_fresh_2026-10-24` lost its CRLF bytes in git.** Job 5's `ladder.csv` and `fits.csv` on D: are CRLF; `source_audit.json` records sha256 `50d2b3e8…` and `c69a9e09…` of those CRLF bytes. The figures repo's `.gitattributes` marks the other frozen snapshots `-text` but not this folder, so git stored them as LF:
   - affected files: `ladder.csv`, `fits.csv`, `job5/ladder.csv` and `job5/fits.csv`;
   - committed sha256: `f3fa4dfd…` and `4b298e11…`;
   - the content is identical after CRLF→LF.

   Either add `/data/tracking_fresh_2026-10-24/** -text` and re-commit the originals, or record the LF digests.
   This is still open on figures main `3cc50a801` (2026-11-12): its `.gitattributes` has no line for this folder.
2. **`data/performance/results.csv` is the LF form of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20260826/results.csv`.** That file is 1,678 B with CRLF line endings, against 1,665 B for the LF copy. The manifest's `sha256` field is `null`.
3. **Six source files of the 10-05 snapshot changed on D: after it was frozen.** They are `segooc/analysis/{points,fits}.csv`, `windows_runs/…xy64__OOC/result.json`, `work/segooc/analyze_ooc.py`, `work/segscale/PLAN.md` and `work/segooc/PROGRESS.md`. The first four are frozen again, at their current bytes, in the 10-06 snapshots that the figure actually reads. `PLAN.md` and `PROGRESS.md` are notes that no later snapshot holds. The 10-05 copies are unchanged in the repo and equal their index.
4. **`scripts/verify_segmentation_scaling_reproduction.py` fails on PR #8's head.** It compares a fresh `segmentation-scaling` build with `reviews/performance-scaling-2026-10-05/segmentation_scaling.pdf`, which dates from 10-08. `scaling_panels.py` changed on 10-21/22, and the current page (= `supp_figure_9.pdf`, `bd590be1…`) no longer draws the F3/F5 development variants. The audited table and the Windows table are still byte-identical to the review copies, and the exponents table equals the review table minus its F3/F5 rows. The receipt `docs/segmentation-scaling-reproduction.json` (10-08) is therefore stale. Retarget the script at `figures/supp_figure_9.pdf`, or refresh the review copy.
5. **The S9 two-compartment rows (`s3`) were run with `seg_boundary_mode=expand_cells` in their spec CSVs, but the mode has no effect at either run commit.** At `71fa5d368` and `fb976f7e7` the orchestrator reads the key, but harmonization has no branch for it. `fb976f7e7:bfs2/segmentation/ooc.py` says so ("`expand_cells` is one of them only because the harmonisation has no branch for it here"). `expand_cells` landed on main later, in #796 (`740fc74c7`, 2026-10-05). The s3 timings are therefore the cost of segmentation with `none`-equivalent harmonization, not of Figure 3's `expand_cells` configuration.
6. **The 1.9 GiB "device memory" in the S8 L legend** is the whole-device `nvidia-smi` peak (1,956 MiB), including the 383 MiB idle baseline. It is not the run's own allocation.
7. **The S8 M–O legend's "4.5% dividing per frame" is the generator's attempted rate, not the realised one.** `gen_synth.py --div-rate 0.045` is documented as "division attempts per object and frame (crowded ones are cancelled; the realised rate is in synth.json)". The kept `synth_<ds>.json` files record a realised rate of 0.70–0.79% per object and frame on average (0.66–0.88% per frame) in all six series; for syn50k that is 7,312 divisions over ten frames. The legend (and any manuscript text that copies it) should say "0.7–0.8% dividing per frame (4.5% attempted)" or similar. See `verification/legend_numbers.out`, which reports this as 6 FAIL lines. The figures repo fixed the legend in `3590b76` (2026-10-28): it now reads "0.70–0.79% of nuclei divide per frame in each series, of 4.5% attempted". `legend_numbers.out` checks the legend at `958e372ae`, so its 6 FAIL lines stay.
8. **`ladder.csv` files the uncapped HOCT validation run as a crash.** `hoct_syn50k_nocap` has `status` "crash (rc=1): … CalledProcessError …". Job 5's own `summary.md` classifies it as "GPU limit (device): torch OutOfMemoryError", and its `run.log` on D: contains `RuntimeError: CUDA error: out of memory`. So the legend's "exceeded … the 47.8 GiB device" is supported by the log, but not by the table the figure reads. The run is outside the fits and is not plotted as a BFS or HOCT point.

## Gaps

- **The S9 OOC code is on archive branches, not on main.** `fb976f7e7`, `7285986cf` and `e29bda9bc` are the heads of GitHub branches `archive/s9-ooc-<sha>`, checked on 2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`). Earlier that day the commits API answered HTTP 422 for all three. None of them is an ancestor of `origin/main`.
- **The run harnesses are in no repository.** That covers `work/scaling2`, `work/segscale`, `work/segooc`, `work/fresh_queue/{jobs,lib}` and `work/million2` on D:, and the HOCT launcher on F:. Their sha256 are recorded in `verification/run_scripts.sha256`, and the figures repo holds copies of only a few of them (`raw/protocols/`, `JOBS.md`). Reproducing tier 2 means copying them from D:. Since November 2026 that means copying them from the moved tree on VAST, where all 122 still hash to the record (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/harness_relocation_2026-11-12.out`).
- **`D:\BFS_tracking_figure` moved to VAST (November 2026).** Every S8/S9 source, receipt, spec, model and tiled input on D: is now under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`, which WSL did not mount on 2026-11-12. `verify_sources.py --map` and `run_all.sh TRACKING_FIGURE=` read it from the VAST mount. The `tracking_fresh_2026-10-24` re-export and the 2026-10-30 spot-check scripts still name the D: path.
- **Generated inputs deleted.** Job 4's 1 Tvox frames and job 5's synthetic images and masks are gone; only the generator metadata survives. Regeneration needs the generator scripts and roughly 26 GB (job 4) and 150 GB (job 5) of disk, per `JOBS.md`. The scaling2 CTC/TRIF inputs and the segscale/segooc volumes are still on D:.
- **No package versions were recorded at run time** for the WSL runs. The table above gives today's versions.
- **No timing was repeated,** so the run-to-run spread is unknown.
- **S10.**
  - P2 has no archived log.
  - The `wall_s` column ("full CLI invocation") cannot be re-derived from the logs.
  - The table predates the timing-cache repair (#834), as its legend says.
  - The two input TIFFs are now hashed: C4 `57914aa8…` and C5 `fd68346a…` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/s10_inputs.out`), the values the Figure 1 guide records. Both are dated 2026-08-26 06:11, before the run. The raw ND2 they were cropped from was not hashed here. The 2026-10-30 rerun on main staged and hashed it (`1d62ff83…`, see the note at the top of S10 A/B).
- **S10C.** The code commit of the 10-13 runs is not recorded.
- **Not reproduced.** No GPU measurement was rerun for the 2026-10-27 version of this guide. The reruns since then, on `df2b8ce56`, on Beaker v2.40.0 and on `1f79d49aa`, are listed in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).
