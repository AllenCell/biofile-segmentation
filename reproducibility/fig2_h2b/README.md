# Figure 2 (H2B nuclei), with Figures S2 and S3: matched four-model benchmark, raw vs restored, two irradiances

This guide covers main **Figure 2** (nuclear segmentation agreement), **Figure S2** (nuclear segmentation montage, all four models) and **Figure S3** (image-edge validation of nuclear boundaries). All three are built from the same 400 saved masks. Figure S2 is described [below](#figure-s2-nuclear-segmentation-montage) and Figure S3 [after it](#figure-s3-image-edge-validation-of-nuclear-boundaries).

The current state of every route on BFS main `1f79d49aa` is in the [next section](#status-on-bfs-main-1f79d49aa-2026-11-12). The
sections after it are records of their own dates. Where they say "current main" they mean the commit named there
(`df2b8ce56` on 2026-10-31 or earlier).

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
| Figure 2 | `bfs-figures figure-2`, 17 s; with the comparison: `verification/tier1/run.sh` | In `$FIGREPO` (AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`): `uv run python scripts/rebuild_from_vast.py` re-derives into `results/from_vast/` the nine committed tables that are computed from processed outputs on VAST and reports each as identical or DIFFERENT (`--list` names them and their VAST sources). None of them is a Figure 2 table: Figure 2 and S2 read `data/figure2_matched` and `data/figure2_reference_options_2026-09-23`, which come from the BFS runs (tier 3). The Figure 2 republish outputs (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2`) feed two covered tables of other items: `boundary_alignment` (`data/boundary_alignment_2026-10-15`, Figures S3 and S5) and `figure4_overlays` (`data/figure4_overlays`, Figure 4 and S6). `uv run python scripts/rebuild.py` then builds the figures from the committed tables. Step 4 below scores the original published run instead, whose `jobs/` masks were not archived. The `figure_2` stager (16 segment projects and 1 preprocess project per cohort, with a `handoff.csv`) has not been fed from VAST: the archived masks are in the job runner's layout. [`../regen_main/fig2/republish/assemble.sh`](../regen_main/fig2/republish/README.md) is the historical record of how the published Figure 2 data were first assembled: it needs the earlier private figures repository at `958e372` and workstation folders, so it is not a route | Preprocessing F2-L/F2-H and segmentation from the ND2s (headless or Beaker `fig2_F2L_pre`, `fig2_cpsam_raw`, `fig2_rep_H_sam`, `fig2_rep_L_sam`, `fig2_rep_dino`); checkpoints from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/` |
| Figure S2 | `bfs-figures supp-figure-2`, 36 s | `verification/s2/restage.py` (CPU) on the Figure 2 masks; stager `figure_2` | as Figure 2 |
| Figure S3 | `bfs-figures supp-figure-3`, 15 s | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only boundary_alignment` re-derives `data/boundary_alignment_2026-10-15` (its `figure2/` tables are S3's) from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{s3s5,fig2,fig3}` and compares it with the committed copy. CPU re-reduction `verification/s3/rereduce.py` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5`; the edge metric itself needs a GPU (`supp_figure_5` stager) | `fig2_rep_dino` runs the 16 edge-metric jobs (`s3_f2h05_h200` the two F2-H-S05 items); the CPU half is `fig3_rep_s5`'s post step, which exited 1 |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_2.pdf` = `.ai` | `e0bb4edbff35a8b1372f4e7cfc5ad70843f53a509661bd240fbfb480d7270d1a` |
| `figures/supp_figure_2.pdf` = `.ai` | `ec38d2e37c0eb54921e14f7b9c6c0421792c8c1f80a6cbd4ae41cc2ca418a59f` |
| `figures/supp_figure_2_page1.pdf` | `7ff4e7f577b1119322bfd5c168df4ecb50769e0b24fd4bd0958925c4e779816b` |
| `figures/supp_figure_2_page2.pdf` | `b21e3a7d9dc3408e31ff28287ba3e5f427723ad0540f2624b4586377e137d4f5` |
| `figures/supp_figure_2_page3.pdf` | `460c021945ad6d603fa1ddb37853a59d5eba17d8b885219b7ff1b8b190150f8f` |
| `figures/supp_figure_2_page4.pdf` | `102dc1dd0fe2eb81b9367aa303c5ad4f592616729fefd7d64fb648f3b34f3c0e` |
| `figures/supp_figure_3.pdf` = `.ai` | `849a29feafa1fbcabaf47cbb86e3815bc5f6a3d4e40fdcc601b28ee51f951cd5` |
| `figures/supp_figure_3_page1.pdf` | `23ff6a66756a4775a8d5e2a2b148aa0997c86e51724a68c2084858138c6f35ec` |
| `figures/supp_figure_3_page2.pdf` | `38ea37b79126d559237729f884030bab8ef6d32435ad2544df8d72b67d489d85` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figures 2, S2 and S3: every `fig2_*` route was collected, and so was `s3_f2h05_h200` (the two F2-H-S05 S3 items, a route only in the queue session's tree). The S3 reduction runs in `fig3_rep_s5`'s post step, which exited 1. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0). Nothing in this section ran on a GPU on 2026-11-12, because a timed benchmark
held the workstation's GPUs. Every check below is CPU only. The GPU results quoted come from the Beaker
regeneration queue (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`, routes in
[`../regen/routes/fig2_4.yaml`](../regen/routes/fig2_4.yaml) and [`validation.yaml`](../regen/routes/validation.yaml)).

### What the published items were built from

| Item | Published file (bfs-paper-figures main `b9e05d5`) | Built from |
|---|---|---|
| Figure 2 | `figures/figure_2.pdf` `71038588…`: provenance v36, built 2026-11-04, committed in `f3e7b1e` (figures #20, 2026-11-08: contour keys and AP labels, no data change). It replaced #17's `2e240964…`. | The 400 masks regenerated on BFS main `defadd9e6` on 2026-10-29 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2/`). They were made with the job runner's `orchestrator.run_segmentation` call and TensorRT 11.4 plans built on this workstation, then scored with the figures repo's scorer. The data commit is `0c2fdc5` (figures #17, merged as `4955410`). Preprocessing was not rerun: the inputs are the published stacks ([step 1](#1-preprocessing-upstream-of-the-job-runner)). |
| S2 | `figures/supp_figure_2.pdf` `ec38d2e3…`: v33, built 2026-10-30, committed in `0d0079f` (#17) | 12 of the same masks |
| S3 | `figures/supp_figure_3.pdf` `849a29fe…`: v32, built 2026-10-30, committed in `4171c71` (#17) | The edge metric, re-run on GPU on 2026-10-30 on the 64 regenerated masks of its 8 stacks ([below](#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30)). Tables `3f026606…`, `90ecd246…`, `e1256547…`. |

### Reruns on main and what they gave

- **No commit since `df2b8ce56` changes a Figure 2 mask.** The `defadd9e6` masks are therefore also main's. This
  was checked by reading `git diff df2b8ce56 1f79d49aa -- bfs2/segmentation bfs2/config bfs2/utils`, not by a run on
  `1f79d49aa`:
  - #879 `983639877` and #882 `b1f202f0a` change single-plane inputs and 2D+stitching only.
    `single_plane_method_updates` switches the method only for a one-plane TIFF. The stitch threshold reaches only
    `eval_2d_stitched`. `_trt_in_channels` still builds a 1-channel nuclei engine. Every Figure 2 case is a
    multi-plane `3d_flows` stack.
  - #873 `a591df14a` sizes the host-RAM budgets of the band, out-of-core and fragment-merge paths. Figure 2
    segments in core with `seg_tile_grid=cellpose`, and out of core is opt-in.
  - #894 `978553873` changes only how TensorRT is imported (a guard for 3.14t). #893, #897 and #903 change
    features, classification and tracking.
- **All 400 cases on Beaker, image of v2.40.0.** The queue ran the republish harness as routes `fig2_rep_H_sam`,
  `fig2_rep_L_sam` and `fig2_rep_dino` on 2026-11-10/11 (image `derekt/bfs2-gpu-v2-40-0`, release `af631657c`,
  one L40S; workloads `01M730ZGV01N52MTGBCTE0389D`, `01M73QPPG6E0Z8PMZ8428PSJ7V`, `01M742SN60K86J8VE52M2TG5EA`;
  388, 180 and 272 min). `git diff af631657c 1f79d49aa -- bfs2/segmentation` is empty, so this is main's
  segmentation code. The queue's CPU step (`post.py fig2`: assembly, the figures-repo scorer on all 50 scenes,
  staging) exited 0. Against the published run (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/beaker_v2.40.0/compare.out`):
  - 1 of the 400 mask files is identical (F2-L-S01 cpsam raw, which has no objects), and 325 have the same object
    count: 86,612 objects against 86,602. Every TensorRT plan differs, because each machine builds its own
    (an L40S against the RTX PRO 5000), so bit identity is not expected.
  - Every mean in `model_summary.csv` agrees within 0.0013: AP50 ≤ 0.0011, recall@0.5 ≤ 0.0013 and mean best
    IoU ≤ 0.0013. Retained references per scene are 309.68 against 309.76 (high) and 187.08 against 186.92 (low).
  - The records are `D:\BFS_regen_beaker_20261108\post_work\fig2_4\republish_v5\fig2\` (`assembly\collected.csv`,
    `stage\`, `change_report.csv`) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_fig2_rep_dino_v2.40.0__assembly/compare.md`.
    The deliveries are `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_fig2_rep_{H_sam,L_sam,dino}_v2.40.0`.
- **S3 on Beaker is unfinished.** `fig2_rep_dino` also ran the 16 S3 edge-metric jobs (A: restored image; B: raw
  masks on the raw image), and they were collected. The CPU half (shape table, H2B edge ceiling, reduction,
  legend numbers) runs in the `post.py fig3` step of route `fig3_rep_s5`. That step stopped on 2026-11-11 with exit
  139, a segmentation fault in the Figure 3 assembly before the S3 chain
  (`D:\BFS_regen_beaker_20261108\post_work\fig2_4\logs\fig3_assembly.log`). S3 therefore has no Beaker result.
- **The `bfs batch` routes on v2.40.0 ran, and were not compared.** `fig2_F2L_pre` (F2-L preprocessing with
  [`../regen_main/preprocessing/pins/F2-L_main.csv`](../regen_main/preprocessing/pins/F2-L_main.csv), workload
  `01M6ZPPT9P31JYT4K2DVFQT2DT`, 25.5 min) and `fig2_cpsam_raw` (workload `01M6ZS7HJV0ZMHMQ99B5RZSHP4`, 41.6 min) ran on
  2026-11-09. Both were delivered to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_fig2_{F2L_pre,cpsam_raw}_v2.40.0`
  with every sha256 checked. Neither route has a comparison step, and the local copies were removed after delivery.
  The comparisons of the same commands on `df2b8ce56` (2026-10-31/11-01) are in [Beaker](#beaker), below.
- **Preprocessing commits after `df2b8ce56`.** Read from the diffs:
  - #900 `10021906b` (after v2.40.0) changes z-attenuation where `zatt_debris_mask` and `zatt_debris_clamp_fit_end`
    are on and the fit extent is authoritative, for example a trusted object-count Z crop (`zatt_trust_crop_extent`).
    The four original F2 pins have none of those three rows, so main fills its defaults (all `True`). A rerun with
    an original pin can therefore differ from the 2026-11-01 `df2b8ce56` run in z-attenuation and denoising.
    `F2-L_main.csv` and `F2-H_main.csv` set all three `False`, so #900 does not change them.
  - #902 `c19af91cd` (after v2.40.0) acts only with `denoise_method=selfcal`; every F2 pin uses `constant`.
  - #880 `b7631c8e3` acts only when the file list leaves the crop box blank; both lists fill all 150 crop cells.
  - #872 `fe77caf1f` pins the Cellpose 3 subprocess to the parent's GPU, and #892 `ee68bc4ec` touches only dynamic
    rescaling.
- The 2026-11-11 runs on `1f79d49aa` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261111`) did not include Figure 2, S2 or S3.

### CPU checks on `1f79d49aa`, 2026-11-12

All of these are in `verification/run_it_yourself/` unless named otherwise.

- **`check_1f79d49aa.py`** (from the `1f79d49aa` checkout with `/home/derekt/envs/bfs2-t114/bin/python -B -I`,
  11 s) wrote `check_1f79d49aa.out`, with 0 failures:
  - All 8 segmentation pins are refused by `migrate_params_csv` as they are. `four_columns.py` wrote 24 copies: the
    raw or restored arm of each pin, each plain and with the F2-H and the F2-L-S23 replacement rows. All 24 pass
    `migrate_params_csv` and `load_params_csv` with every row as set, and with `seg_nuclei_method=3d_flows`,
    `seg_tile_grid=cellpose`, `seg_tile_grid_halo=False` and `seg_anisotropy_override_value=3.09`.
  - Every key of every pin is registered, removed by the migration (aliases and obsolete rows), or kept
    unregistered. A kept row is passed through by `bfs batch` and dropped by a GUI save. The pins keep 39
    (segmentation), 28–30 (the F2-H preprocessing pins and `F2-H_main.csv`) and 10 (the F2-L preprocessing pin and
    `F2-L_main.csv`). Nine of the 39 are
    the spheroid-thickness plugin's rows, which that plugin reads by a built name (`plugin_<id>_<key>`) when it runs.
    For the rest, a name search of `bfs2/` at `1f79d49aa` finds a reader for only six: per-row or session values
    (`tp_start`, `tp_end`, `num_timepoints`, `preproc_output_folder`), `seg_workers` and
    `_seg_allow_compartment_split`.
  - Every enumerated value is valid: methods, tile grid, boundary mode, input sources, black-reference mode
    (`image`), denoise model (`denoise_cyto3`) and method (`constant`).
  - The migration changes one pinned value: `raw_skip_if_exists` `false` → `True` in the F2-H raw pin. That is
    harmless in a new project, and the GUI steps untick it.
  - `set_params.py` copies of the 4 preprocessing pins and of [`../regen_main/preprocessing/pins/F2-L_main.csv`](../regen_main/preprocessing/pins/F2-L_main.csv)
    and [`F2-H_main.csv`](../regen_main/preprocessing/pins/F2-H_main.csv) load with `project_root` and `cp3_python` as
    set. The two `_main` pins load with `zatt_debris_mask`, `zatt_debris_clamp_fit_end` and `zatt_trust_crop_extent`
    `False`.
  - The registry has 43 rows that `df2b8ce56` did not have, and no default changed. The new rows are the classifier
    benchmark, embedding, profiling and plate-metadata rows, `selfcal_reference_tp` and `track_reclaim_lag_frames`.
    None of them is read by a constant-rescale preprocessing run or by segmentation. The defaults are still
    `seg_tile_grid=anchored` and `seg_roi_extend_dim_edges=True`, so the segmentation commands still need the pins'
    `seg_tile_grid=cellpose` and the added `seg_roi_extend_dim_edges=False`.
  - The archived Beaker copy, `../regen_main/beaker/fig2_cpsam_raw/params/F2_cpsam_raw_cellpose_4col.csv` (made on
    `df2b8ce56`), has the same 678 `Parameter,Value` rows as a conversion made on `1f79d49aa`, and both load to the
    same values.
  - Both file lists have 25 rows, every crop cell filled, and one ND2 each. `select_scenes.py` selects 4 rows
    (F2-H) and 1 row (F2-L).
- **`gui_labels.sh`** wrote `gui_labels_1f79d49aa.out`: every GUI label and code anchor the GUI and headless steps
  name was found, 0 missing. One pattern was loosened, because `_SESSION_OWNED_PARAMS` now also lists
  `stages_completed`; `project_root` is still session-owned.
- **`pin_vs_job.py`** wrote `pin_vs_job_2026-11-12.out`. All 8 segmentation pins are their F: job-00 source
  (`F:\BFS_final_figures_20260921\jobs\F2_<group>_00\runs\F2-H-S00\processing_parameters.csv`) plus the two tile-grid
  rows, and each source's LF hash equals `INDEX_fig2.json`.
- **`pin_sources.py`** wrote `pin_sources_2026-11-12.out`. The 4 preprocessing pins and 2 file lists equal their F:
  sources. **`D:\BFS_tracking_figure` has moved** to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`
  (the move is named in `D:\BFS_repro_main_20261111\_inputs\fetch.sh`), so the 8 D: paths in `paper_params/SOURCES.tsv`
  no longer resolve. Hashed from Windows on that tree, the 8 segmentation pins equal their copies here, and
  `INDEX.json` is still `3d1b6caf…`. `regen_test` (with `tools\run_one.sh`, `REPORT.md`, `engines`, `runs\fig2` and
  `cmp\fig2`) is there too (`pin_sources_vast_2026-11-12.out`). WSL does not mount `\\allen` here.
- **`tool_copies.py`** wrote `tool_copies_2026-11-12.out`. The archived regeneration tools match their manifests
  (`../regen_main/fig2/republish/` 6/6, `../regen_main/s3s5/` 14/14 copies and originals, `../regen/jobs/fig2_4/v5/`
  98/98), `regen_case.py` equals the copy the run of record used, and the two S3 edge-metric scripts in
  `../common/boundary_alignment_original_scripts/` equal the F: originals (`414be59f…`, `e5be6d84…`).
- **`verification/s3/legend_numbers.py`** wrote `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/s3/legend_numbers_figures_main_b9e05d5.out`, run on
  figures main's four `data/boundary_alignment_2026-10-15/figure2/` files. The three tables have the regenerated
  hashes, and they reproduce the published legend: 1,415 / 642 paired nuclei, −0.25 and +0.24 µm, −0.16 to +0.05 µm,
  SA:V 1.46 against 1.10, lateral |offset| 0.33 against 0.22 µm, 97% / 98% (restored) and 97% / 89% (raw). The 89% is
  the pooled median (0.893). The median of the four models' medians is 0.898, which rounds to 90%. Before the
  regeneration the two definitions agreed (0.903 and 0.905, both 90%).

### Route status

| Route | Tier | Status on `1f79d49aa` | Evidence or reason |
|---|---|---|---|
| `verification/tier1/run.sh` and `run_all.sh` at figures `958e372ae9` (the original publication) | 1 | valid_static | `958e372` is on figures main. Rebuilt byte-identical on 2026-10-27. No BFS code runs. Not rerun now. |
| `verification/tier1/run.sh` with `FIGREPO` at figures main `b9e05d5` (the current publication) | 1 | valid_static | It compares with `$FIGREPO/figures`, so it applies unchanged. It should give `71038588…`, `ec38d2e3…` and `849a29fe…`. Not run: no figure is rebuilt while a submission freeze is discussed. |
| Preprocessing GUI, F2-H and F2-L | 2 | valid_static | Labels found and pins load (above). Never run in a GUI session. With an original pin, #900 can change z-attenuation. |
| Preprocessing `bfs batch`, F2-L, original pin ([Headless](#headless-bfs-batch)) | 2 | valid_static | `batch` is defined on `CSVParityBFS2CLI`, with `--stages` and `--output-dir`. Ran on `df2b8ce56` on 2026-11-01, 25/25 scenes: raw crop and black reference byte-identical to the published stacks, z-attenuation not. #900 can change it further. |
| Preprocessing `bfs batch` and Beaker, F2-L, `F2-L_main.csv` | 2 | fixed | The guide now names this pin for the published z-attenuation ([Headless](#headless-bfs-batch), [Beaker](#beaker)). On 3 scenes on `b93568b15` (PR #857 head, whose preprocessing code is main `f30b1d277`'s) the raw, black-reference and z-attenuation stages were byte-identical to the published ones, and denoising differed by 1.9–2.3 ADU ([`RESULTS.md` §C](../regen_main/preprocessing/RESULTS.md#c-byte-comparison-final-pins-on-the-republish-tree-chained-from-the-raw-nd2)). It ran on all 25 scenes on Beaker v2.40.0 (`fig2_F2L_pre`, 2026-11-09), not compared. #900 and #902 do not change it. |
| Preprocessing, F2-H, reproducing the published stacks (any route) | 2 | not_available | No main setting reproduces the published F2-H black reference. Those stacks subtract only frame 0 of the black-reference stack, a reader bug that #111 (`51cf1ed2d`) fixed ([`RESULTS.md` §4.3](../regen_main/preprocessing/RESULTS.md#43-f2-h-black-reference-f2-h-only-br-and-everything-after-it)). The route itself runs: [`F2-H_main.csv`](../regen_main/preprocessing/pins/F2-H_main.csv) on 3 scenes on `b93568b15` gave a byte-identical raw crop, a black reference within 47–53 ADU, and differences in every later stage. The published stacks are therefore frozen inputs by design. The three original pins and `F2-H_main.csv` load on `1f79d49aa`. |
| Segmentation, the republish harness ([`../regen_main/fig2/republish/regen_case.py`](../regen_main/fig2/republish/regen_case.py), the published masks' route) | 2 | verified_on_main | All 400 on `defadd9e6` (published) and on v2.40.0 on Beaker (segmentation code identical to `1f79d49aa`): every mean within 0.0013. |
| Beaker regen routes `fig2_rep_H_sam`, `fig2_rep_L_sam`, `fig2_rep_dino` (Figure 2, S2) | 2 | verified_on_main | Collected on 2026-11-10/11, `post.py fig2` exited 0. The same comparison as the row above. |
| Segmentation `bfs batch` with `four_columns.py` ([Headless](#headless-bfs-batch)) | 2 | valid_static | 24 converted copies load on `1f79d49aa`. Run only for cpsam raw F2-L, on Beaker: 478 of 479 nuclei matched on `df2b8ce56`; delivered, not compared, on v2.40.0. The other 15 groups and the 40 replacement cases never ran. |
| Segmentation GUI | 2 | valid_static | Labels found. Convert a pin with `four_columns.py` before importing it. Not run. |
| Beaker `fig2_cpsam_raw` ([Beaker](#beaker)) | 2 | valid_static | 478 of 479 nuclei matched on `df2b8ce56`. Ran again on v2.40.0, not compared. |
| `regen_test` harness (`run_one.sh`, `regen.py`; [step 2](#2-segmentation-job-runner-published-masks-are-kept)) | 2 | not_available | It reproduces the superseded original masks, not main's, and needs the 2.34.0 venv and the TensorRT 10 plans. It moved with `D:\BFS_tracking_figure` to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test`, and its commands still name the D: paths. |
| Original runner `run_final_benchmark.py` at `ef0a2c2b37f9` | 2 | not_available | The publication code of the superseded masks, on branch `archive/fig2-4-ef0a2c2b`, not main. |
| Scoring: the figures repo's `score_figure2_reference_options.py` (in the republish `assemble.sh`) | 2 | verified_on_main | It scored the 400 Beaker masks in `post.py fig2` (rc 0, 2026-11-10). It is figures-repo code; no BFS code runs. |
| S2 staging: `verification/s2/restage.py` (original masks) and the republish `assemble.sh` stage step | 2 | verified_on_main | `post.py fig2` staged all 21 Figure 2 and S2 data files from the Beaker masks, the six alternative-model section files among them. |
| S3 GPU edge metric: [`../regen_main/s3s5/`](../regen_main/s3s5/) with the F: metric scripts (outside BFS; CuPy, GPU) | 2 | valid_static | Ran on 2026-10-30 on the `defadd9e6` masks, which are main's (the published S3). The scripts are unchanged. |
| S3 on Beaker: `fig2_rep_dino` (16 metric jobs), then `post.py fig3` of `fig3_rep_s5` | 2 | broken_open | The GPU jobs were collected. The post step exited 139 before the S3 reduction. Rerun `post.py fig3` once the Figure 3 assembly runs. |
| S3 reduction (`verification/s3/rereduce.py`, `../regen_main/s3s5/reduce.py`) and legend numbers | 2 | valid_static | CPU. Ran on 2026-10-27 and 2026-10-30. The legend numbers were recomputed from figures main on 2026-11-12 (above). |
| Figures #29 stagers (branch `feat/stage-all-figures`, head `db44e24`; not merged when checked, merged into figures main on 2026-11-12 as `3cc50a8`) | build | valid_static | `stage_figure2_from_run.py` (`--figure figure_2`) stages Figure 2 and S2 from a plain BFS run folder plus `handoff.csv`. It needs 16 segment projects, one preprocess project per cohort, and the replacement scenes as extra segment rows. `stage_boundary_from_run.py` (`--figure supp_figure_5`) stages S3 and S5 together. It needs the Figure 3 projects too, a CuPy interpreter (`BFS_FIGURES_EDGE_PYTHON`) and GPUs. Neither was run here. The published figures were not made through them. |
| Figure build `bfs-figures figure-2`, `supp-figure-2`, `supp-figure-3` | build | valid_static | Present on figures main. Not run (freeze). |

### What remains

- Run tier 1 at figures main `b9e05d5` (CPU, about 3 min) after the benchmark and any freeze.
- The published F2-H stacks cannot be remade on main (the black-reference bug fixed by #111), so they stay frozen
  inputs; no main setting can change that. F2-H preprocessing has run on 3 scenes only. `F2-L_main.csv` ran on all
  25 scenes only on Beaker v2.40.0, and that output was never compared with the published stacks.
- Compare the v2.40.0 deliveries `fig2_F2L_pre` and `fig2_cpsam_raw` with the published stacks and masks.
- S3 on Beaker: rerun `post.py fig3` after the Figure 3 assembly's segmentation fault is fixed.
- `bfs batch` segmentation has run for one group of 16 (cpsam raw, F2-L) and for none of the 40 replacement cases.
  The published masks come from the republish harness, not `bfs batch`. On the one group tested the two agree
  closely (478 of 479 nuclei).
- The GUI route has never run.
- Needs a human: the S3 legend's raw/low 89% is the pooled median; the median of the four models gives 90%. The
  legend should name the definition. The older S3 items stay open: the exclusion reviewer is unrecorded, and the
  edge ceiling keeps 0.1625 µm XY spacing for high irradiance.

## Status at a glance (re-checked 2026-10-27)

Every check below ran on CPU against the earlier private figures repository, bfs-paper-figures **PR #8**, branch `docs/manuscript-review-sync`, head **`958e372ae92762d2ba15a16d0a063737fad42f5e`** (2026-10-27). Today's figures repository is AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT` ([tiers](#regenerate-three-tiers)). (2026-11-12: PR #8 is merged, and `958e372` is an ancestor of figures main `b9e05d5`. The published Figure 2, S2 and S3 are now the regenerated ones in the [section above](#status-on-bfs-main-1f79d49aa-2026-11-12).)

| Figure | Tier 1: rebuild from the frozen data in the figures repo | Tier 2: raw data → BFS → frozen data |
|---|---|---|
| 2 | `figure_2.pdf` rebuilt **byte-identical** (`9241bcd2…`) | All 400 masks and 50 references match their recorded sha256. Two scenes were re-scored and all 50 re-exported, and the tables came out byte-identical. The E/F sections re-extract exactly from the F: volumes. Masks were regenerated bitwise only for cpdino/restored, on 3 scenes ([step 2](#2-segmentation-job-runner-published-masks-are-kept)). |
| S2 | `supp_figure_2.pdf` (4 pages) rebuilt **byte-identical** (`2dfbf7df…`) | S2 uses 12 of Figure 2's masks. All six section files were re-staged from them **byte-identical**. |
| S3 | `supp_figure_3.pdf` (2 pages) rebuilt **byte-identical** (`1b5cadaa…`) | The three frozen tables were re-reduced from the per-object metric CSVs on F:, **byte-identical**, and every legend number was recomputed. The GPU metric step that wrote those CSVs was **not** re-run. |

**Since then: regenerated on BFS main (2026-10-30).**

- **What was regenerated.** All 400 Figure 2 masks, including the 50 references, were regenerated on BFS main
  `defadd9e6` with TensorRT engines that match PyTorch fp32 (#864). Figure 2, S2 and S3 were rebuilt from them and
  published in bfs-paper-figures PR #17, merged as `4955410`.
  [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run) has every changed number.
  The S3 regeneration, which re-ran its GPU metric step, is
  [below](#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30). (2026-11-12: figures #20, `f3e7b1e`,
  later redrew `figure_2.pdf` with new contour keys and AP labels, `71038588…`; its data did not change.)
- **What this guide describes.** The rest of this guide describes the originally published run and its checks at
  `958e372`.

**Tier 1, in one command.** Use a clean checkout of AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT` (`fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18`). The checks recorded here (a past check) used a detached copy of bfs-paper-figures `958e372ae9` with `git status` empty. (2026-11-12: `958e372ae9` rebuilds the originally published files. For the files published now, run the same commands at figures main `b9e05d5`; `tier1/run.sh` compares with that checkout's own `figures/`. That run has not been made.)

```bash
cd "$FIGREPO"                       # at $FIGREPO_COMMIT
uv sync --frozen --extra images      # --extra images is required: without it every build stops on "No module named 'skimage'"
uv run --frozen --extra images bfs-figures figure-2        # -> results/<YYYY-MM-DD>/figure_2/figure_2.{pdf,ai,svg}
uv run --frozen --extra images bfs-figures supp-figure-2   # -> results/<YYYY-MM-DD>/supp_figure_2/supp_figure_2{,_page1..4}.pdf, .ai, .svg
uv run --frozen --extra images bfs-figures supp-figure-3   # -> results/<YYYY-MM-DD>/supp_figure_3/supp_figure_3{,_page1,_page2}.pdf, .ai, .svg
# or build all three and compare them with figures/ in one step:
FIGREPO=$PWD bash <BFS checkout>/reproducibility/fig2_h2b/verification/tier1/run.sh
```

The scripts are called with `bash` because a fresh clone of the BFS repo does not keep the executable bit
(`core.filemode=false`; see the [index](../README.md#before-you-start)).

Inside the checkout, the builds write only `.venv/` and `results/`, and `git status` stays clean. They need no GPU and no acquisition drive. `publish-figures` (which overwrites `figures/`) is not needed for the comparison.

**Every check, in one command** (CPU only; 366–580 s on 2026-10-27 on a shared machine; reads F: and D: read-only):

```bash
FIGREPO=<figures checkout at FIGREPO_COMMIT> WORKSPACE=<new empty folder> \
    bash <BFS checkout>/reproducibility/fig2_h2b/verification/run_all.sh
```

`run_all.sh` runs `uv sync --frozen --extra images` in FIGREPO itself. The `images` extra (scikit-image) is needed by
the S2 and tier-1 steps, and a plain `uv sync --frozen` would remove it.

For each check that has a recorded output, `run_all.sh` prints whether the new output equals it. Wall times, scratch paths and gzip-header hashes are ignored in that comparison. On 2026-10-27, on a fresh WORKSPACE, all 20 checks that have a recorded output equalled it and tier 1 passed, before and again after `g1.out` was re-recorded (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_all.out` is the later run). See [EVIDENCE.md](EVIDENCE.md) for what each check proves.


**Datasets.** There are two Nikon1 spinning-disk acquisitions of H2B (640 nm, channel C1). Each power has 25 scenes at one timepoint (T0001). The two acquisitions are different specimens.

| Power | Irradiance | Acquisition (original container) | Black reference | Record ids | Voxel (z, y, x) µm |
|---|---|---|---|---|---|
| high | 1,820 mW/cm² | `\\allen\programs\allencell\data\proj0\643\9cb\7ac\168\b52\9f8\64e\c91\a26\bb3\f9\3500008161_20251118_Nikon1_25.23_40.6.nd2` | `...\BlackReference\Nikon1\br_20251118\br_20251118_Nikon1.nd2` | F2-H-S00 … F2-H-S24 | 0.5, 0.161888, 0.161888 |
| low | 224 mW/cm² | `\\allen\aics\lumenoid\assay_optimization\data\3500008568_Nikon1_20260501\3500008568_20260501_25_5.nd2` | `...\BlackReference\Nikon1\br_20260428\br_20260428.nd2` | F2-L-S00 … F2-L-S24 | 0.5, 0.1625, 0.1625 |

**Inputs the benchmark actually reads.** These are cropped TIFFs. Paths are in Windows form; `F:\` is `/mnt/f/` in WSL.

- **High power.**
  - Raw: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640/Training/Raw_Crop_nuclei_train/<scene>_C1_T0001.tif`
  - Restored: `...\Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train\<scene>_C1_T0001.tif`
  - These are byte copies of the project's `preprocessed\Raw_Crop\…` and `preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\…` files. This was checked for S24.
- **Low power.**
  - Raw: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/single_tp_3500008568_20260501_25_5/preprocessed/Raw_Crop/<scene>/<scene>_C1_T0001.tif`
  - Restored: `...\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\<scene>\<scene>_C1_T0001.tif`

**Study (job runner).** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`. `study.json` (sha256 `8ed45d0b…`) holds:

- the 50 records with input paths, sizes and mtimes;
- the four checkpoints with their sha256;
- the fixed settings;
- `validated_replacements`.

**Figure.** The figure was built by bfs-paper-figures PR #8 (head `958e372ae9`, the earlier private repository); today by AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`:

- Workflow: `src/bfs_figures/workflows/figures/figure_2.py`, last changed in b7f36a3 (2026-10-21). That change was legend text: the legend now cites Figures S2 and S3.
- Renderer: `src/bfs_figures/library/visualize/matched_reference.py` (last changed in 9e99b9a, 2026-10-22) and `nuclear_orthogonal.py` (b7f36a3).
- Published artwork: `figures/figure_2.pdf`, sha256 `9241bcd2250e860b9cb4eb733434185d93ba92762cd9ded5062ed0cd48decb26`, committed in 9e99b9a on 2026-10-22. Provenance versions 22 (c92c3ba), 23 (9e99b9a) and 24 (995c91b, built 2026-10-27) all record these same bytes.
- **Change from the previous guide.** The previous version of this guide reproduced provenance v19 (`11cbbaad…`, committed in 79ab220 on 2026-09-24). Between that version and v24, the Figure 2 tables and section files are unchanged: every file in `data/figure2_reference_options_2026-09-23/matched_cpdino/` and the three files of `data/figure2_matched/` that Figure 2 reads have the same git blob at 1ad05aa78 and at 958e372ae9. The only drawn change is panel D, low irradiance. Its CNR axis now runs 0–5 instead of 0–6 (`CNR_LIMITS` in `matched_reference.py`, added in 9e99b9a). Rendering both PDFs at 150 dpi, every differing pixel lies in that panel (x 97–171 mm, y 146–206 mm), and the curves are the same data stretched over the shorter axis (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/tier1/page_diff_v19_v24.out`).

**What the figure measures.** It measures model agreement, not accuracy against ground truth. In each scene, the restored fine-tuned cpdino prediction is the fixed reference for all 8 model × input cases. Restored cpdino therefore scores 1 by construction: there are 50 self-comparisons. No human-annotated reference enters any Figure 2 number (see step 3).

## Where every number comes from

All tables are in `data/figure2_reference_options_2026-09-23/matched_cpdino/` in the figures repo, with the same blobs at 1ad05aa78 and 958e372ae9. They are byte-identical to `F:\BFS_figure2_reference_options_20260923\tables\`.

| Panel | What is plotted | Data file | Code |
|---|---|---|---|
| A (high), B (low) | Mean whole-volume AP versus IoU threshold 0.50–0.95. Each scene's AP is TP/(TP+FP+FN) after one-to-one Hungarian matching, and the curve is the mean over 25 scenes. The grey dotted line is the constant 0.743 (`INTER_ANNOTATOR_AP` in `finetune_panels.py`), taken from a separate 2D benchmark. | `figure_2_nuclei_ap.csv` (160 rows), the mean of `ap_per_stack.csv` (4,000 rows) | `score_matched_benchmark.ap_scores`, then `render_matched_benchmark.panel_tables`, then `finetune_panels.ap_vs_iou` |
| C | Reference recall at best-overlap IoU ≥ 0.5, and mean best-overlap IoU (misses count as 0), against reference z-centroid. Bins are 10 µm wide, with centres at 5–105 µm. Only bins with n ≥ 30 are shown. | `figure_2_nuclei_depth_and_cnr.csv`, rows `accuracy_vs_z_centroid_um` and `mean_iou_vs_z_centroid_um` | `score_figure2_reference_options.compare`, then `panel_tables`, then `metric_vs_x_by_power` |
| D | The same two metrics against local intrinsic CNR on the raw image, in 1-unit bins over [0, 20) with n ≥ 30. The axes run 0–13 (high) and 0–5 (low); before 9e99b9a the low axis ran 0–6. The plotted bin centres span 1.5–12.5 (high) and 0.5–4.5 (low). | same file, rows `*_vs_local_cnr` | CNR is computed in `score_matched_benchmark.reference_info`: the object mean minus the background mean, divided by the background SD. The background is the unlabelled voxels over the object's z-span, widened until it holds 20,000 voxels. |
| E (high, S24), F (low, S21) | Native XY/XZ/YZ single-plane sections at z = 25 and 85 µm. Magenta is the restored cpdino reference; yellow is fine-tuned CPSAM on each input. | `data/figure2_matched/{high,low}_sections.npz` + `metadata.json` | `nuclear_orthogonal.load_views` / `compact_panel`. `verify_image_identity` asserts that the reference and both CPSAM mask sha256 equal the rows of `stack_scores.csv`. |
| header strip and caption | CP 0, anisotropy 3.09, 2× downsampling, Z/XY smoothing 2/0, no harmonization | constants in `matched_reference.py` | `reference_strip`, `caption_lines` |

`load_scores` refuses to render unless `stack_scores.csv` has exactly 400 rows: 25 scenes per power × model × input, one reference sha per scene, and 50 self-comparisons scoring 1.

## Step by step

### 0. Environments

| Use | Platform | Environment |
|---|---|---|
| Published inference | Native Windows 11, 2× NVIDIA RTX PRO 5000 Blackwell (sm_120), one worker per GPU | Python venv `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`: Python 3.13.13, torch 2.12.1+cu132, cellpose 4.2.1.1, tensorrt 10.16.1.11, numpy 2.5.2, tifffile 2026.9.9, scipy 1.18.1, dinov3 0.0.1. The code came from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS` at **ef0a2c2b37f9** (`feat/cell-fragment-harmonization`, `v2.33.0-40-gef0a2c2`, clean). That commit is **not on main**, but it is public: branch **`archive/fig2-4-ef0a2c2b`** of `derekthirstrup/BFS` (pushed 2026-10-27) has it as its head (`git fetch origin archive/fig2-4-ef0a2c2b`). The local clone `C:\dev\BFS_gui_workstation_handoff\BFS`, of which that checkout is a worktree, is an alternate source (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`). The runner asserts `scripts/caax_parameter_sweep.py`, `bfs2/segmentation/orchestrator.py` and `bfs2/segmentation/trt_compile.py` against `provenance/source_hashes.json`, and they match. |
| Scoring and table export | WSL Ubuntu | Archived run: not recorded beyond the script sha256 `a0936909…` in `study_provenance.json`. Re-checked here with `~/miniforge3/envs/bfs2`: Python 3.13.13, numpy 2.4.6, pandas 2.3.3, scipy 1.18.0, tifffile 2026.8.16, scikit-image 0.26.0. |
| Figure build | WSL Ubuntu | The figures repo's own uv environment, from `uv sync --frozen --extra images` with uv 0.12.1 and uv.lock sha256 `fa624b00…` at 958e372ae9. The 2026-10-27 re-check resolved Python 3.13.12 (conda-forge), matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3, scipy 1.18.1, scikit-image 0.26.0, tifffile 2026.8.23 and pypdf 6.16.2. **Fonts:** `use_crm_style` registers Arial from `/mnt/c/Windows/Fonts` (arial.ttf `5f9f2d81…`, arialbd.ttf `3680a1bb…`, ariali.ttf `c30c71d6…`, arialbi.ttf `77a0b63c…`). The PDFs embed ArialMT and Arial-BoldMT subsets, so byte identity depends on these font files. A machine without Arial falls back to Liberation Sans, Helvetica or Nimbus Sans; that was not tested, and different bytes are expected there. The earlier v19 check used `C:\dev\bfs-paper-figures\.venv` (Python 3.13.13). |

### 1. Preprocessing (upstream of the job runner)

The job runner does no preprocessing. It reads the TIFFs listed in `study.json`. "Restored" is the BFS chain `BROffsetCorrected_AttenuationCorrected_Denoised_Crop`:

1. image-mode black-reference subtraction (`blackref_mode=image`, with the BR ND2 above);
2. Z-attenuation correction;
3. Cellpose 3 `denoise_cyto3` (constant rescale, 1–99 percentile);
4. Load Data auto-crop.

"Raw" is `Raw_Crop`, the same crop with no correction.

Crop boxes:

- **Low power.** The `crop_*` columns of `paths_csv\file_list_20260624_183009.csv` reproduce the stack shapes. For example, S0 gives 0–192 / 118–896 / 215–1014, which is the recorded shape 192 × 778 × 799.
- **High power.** `file_list_20260420_132929.csv` matches the stack shape for S0: 0–226 / 371–1406 / 508–1434 is 226 × 1035 × 926. That list is dated after the March preprocessing, and the later lists (for example `file_list_20260423_144052.csv`, z 0–305) do not match. Only S0 was checked.

- **Low power.** The restored stacks were written by run `run_20260624_163345_98844736`, from 2026-06-24 16:33 to 16:44. The log is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/single_tp_3500008568_20260501_25_5/logs/bfs2_20260624_163344.jsonl`, and its stages are save_raw, black_reference, z_attenuation and denoise over 25 scenes. The log does not record the BFS version or commit, but the run's provenance record does: `performance_reports\provenance_run\file_list_20260624_163324\provenance_run_20260624_163345_98844736.json` (sha256 `2aca943f…`) names **BFS 2.22.3 @ `c5351fe1`**, a commit on BFS main. The config `configs\processing_parameters.csv` (sha256 `8c8c0f2e…`) was last modified on 2026-06-29, after the run, so it is not proof of the run's settings. The run's own snapshot, `configs\processing_parameters_20260624_163345.csv`, equals its logged parameter block (639 values, 0 differ; [Figure 4 guide](../fig4_ablation/README.md#1-preprocessing-the-four-stage-images)) and is pinned in `paper_params/preprocessing/`.
- **High power.** The preprocessed stacks are dated 2026-03-28/29. That is earlier than the project folder (created 2026-04-20) and earlier than any log in it. They were written in another project, `F:\Project_3.13_WinInstaller_allscenes_gui`, and copied with the same bytes and mtime (S24 checked in all four stages). Three GUI runs there wrote them, and their parameter snapshots are pinned in `paper_params/preprocessing/` (the [Figure 4 guide](../fig4_ablation/README.md#1-preprocessing-the-four-stage-images) shows how each image was tied to its run). **The BFS version of those runs is not recorded**, and the black-reference/z-attenuation run is tied to its images by time only. (2026-11-12: [`../regen_main/preprocessing/RESULTS.md`](../regen_main/preprocessing/RESULTS.md) §1b later identified the code from the dev checkout's byte-code times and reflog, on branch `origin/claude/refactor-state-management-I4Dt5`: `c8c7989` (raw), `342a93c` (black reference and z-attenuation) and `2005f29` (restored). Re-run there, they reproduced S24's raw, black-reference and z-attenuation stages byte for byte (§1c). The published black reference subtracts only frame 0 of the black-reference stack, a reader bug that #111 later fixed on main (§4.3).) The project CSV `configs\processing_parameters.csv` (sha256 `8013ce82…`, last modified 2026-07-04) is the *segmentation* base CSV of the benchmark, not a record of that preprocessing.
- **Input identity.** All 100 input files (50 raw + 50 restored) still have the size and mtime that `study.json` recorded. All four models' receipts record the same `input_sha256` for each scene and input. Full sha256 was recomputed and matched for F2-H-S24 and F2-L-S21 (raw and restored) here, and for all 100 files by the integrator's clean-shell re-run (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_4.log`: 100 OK, 0 mismatch).

### 2. Segmentation (job runner; published masks are kept)

The runner is `run_final_benchmark.py` (supervise / schedule / worker). It feeds `run_nuclear_benchmark.run`, and runs **not** `bfs batch`. For each job:

- It loads the checkpoint through `CellposeModel(pretrained_model=…)` and asserts that the loaded model is the requested one.
- It compiles or loads a TensorRT FP16 engine, batch 32, with tiles of 256 for cpsam/cpsam_v2 and 384 for the dino models. It refuses a silent fallback to PyTorch.
- It calls `orchestrator.run_segmentation(nuclei_input_override=<TIFF>, nuclei_cp_model=<wrapper>)`.
- It writes `runs/<record>/{nuclei.tif, processing_parameters.csv, result.json}`.

**Jobs.** There are 80 jobs, `jobs\F2_<model>_<input>_{00,05,…,45}`, each covering 5 records. They give 360 of the 400 published masks. The other 40 come from `validated_replacements` (below). All 400 receipts record:

- exactly one `eval` call, with identical kwargs: `anisotropy 3.09, batch_size 32, cellprob_threshold 0.0, do_3D, flow3D_smooth [2,0,0], flow_threshold 0.0, min_size 1000, niter 0, normalize True, z_axis 0`;
- the `TRTEngineModule` engine;
- the checkpoint sha equal to `study.json`'s.

**Checkpoints.** All four were fine-tuned on restored input, and the same checkpoint is used for both inputs and both powers. The weights are `F:\Project_3.13_single tp_25%_488_40.6%_640\Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_FineTunedModel\training\H2B_3D_compare_models_200_epoch\model_<m>\models\models\H2B_3D_compare_<m>`:

| Model | Checkpoint sha256 |
|---|---|
| cpsam | `c5a5f0b2…` |
| cpsam_v2 | `9351f5aa…` |
| cpdino | `61402296…` |
| cpdino-vitb | `7374a854…` |

**Engines.** The plans are in `F:\BFS_final_figures_20260921\engines\H2B_<m>\trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120\`, all built on 2026-09-21:

| Model | Plan sha256 | Copy in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test/engines/` |
|---|---|---|
| cpdino | `4a54a844…` | yes |
| cpsam | `9cb2eb1a…` | no |
| cpsam_v2 | `2c750137…` | no |
| cpdino-vitb | `249137c0…` | no |

**Pinned parameter CSVs** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig2/`, LF line endings; on 2026-11-12 that folder
is at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig2/`, and its files still
equal the copies in `paper_params/segmentation/`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/pin_sources_vast_2026-11-12.out`):

| Group | `*_cellpose.csv` sha256 | Source job CSV (INDEX `source_sha256`) |
|---|---|---|
| cpsam raw | `62106fdada15aaef0306b0dbbc035206535cab50be60102b8e27556eaa9012d0` | `885a98772c888eda…` |
| cpsam restored | `4596d5232e6cbd3c3e7c5021af0897e3cd39b1d0c083392929bf11d26593174b` | `e0d51e90cbc40d37…` |
| cpsam_v2 raw | `91334b69e4e9492f86e0608da54acd07bdea6ef9ef1322a26bed26afb6c264b5` | `93da71be77fd1e4f…` |
| cpsam_v2 restored | `37c3cb91e3430fa7517ac9ba108c7a6c2ac55dd588423e5a52a649ecbba23de5` | `9d5278079b921c4a…` |
| cpdino raw | `adaf8698b8bcc318e89fff03c34a23c7ad9bb10587c8d0632a337ec1ccc0bee2` | `c9053b8c24c7b949…` |
| cpdino restored | `04809af8bac31564afe7a75ea773230f54123201e640fa7e9ec65db7664fc48d` | `67e5b5fb447bd257…` |
| cpdino-vitb raw | `819c0e7f1addff933d17f2b0ed0d531f2670cebacd3ef2ea6753c3d30f0436ac` | `7574726886e06428…` |
| cpdino-vitb restored | `fedd0a5ab85ea1f2f356e0a860f1577b8ff73c57e9efd51e259fc3fc14780edb` | `4d46adac17a2f401…` |

What was checked on these CSVs:

- **Source hash.** Each source is `jobs\F2_<group>_00\runs\F2-H-S00\processing_parameters.csv`. INDEX's `source_sha256` is the hash of that file **after CRLF→LF normalisation**. The file on disk is CRLF, so a plain `sha256sum` does not match INDEX, while the LF-normalised hash matches for all 8.
- **Pinned CSV vs its source.** The only differences are two added rows, `seg_tile_grid=cellpose` and `seg_tile_grid_halo=False`. `project_root` (`…\jobs\F2_<group>_00`) and `seg_gpu_device(s)` keep the job-00 values.
- **Within a group.** All 50 record CSVs (10 jobs × 5) differ from the source only in `project_root` (45/50) and `seg_gpu_device`/`seg_gpu_devices` (5–35/50, depending on group). This was checked for all 8 groups.
- **Older BFS.** ef0a2c2b3 and b223645cc have no `seg_tile_grid` key at all; it arrived with #806. On those trees the two added rows are ignored.

**Validated replacements: 40 of the 400 masks are not job outputs.** The scored and plotted mask for these cases is `diagnostics\D_F2_*\runs\<record>\nuclei.tif`. Each was rerun for all 4 models × 2 inputs of the scene, and the references were taken from the same diagnostic run.

| Scene | Diagnostic dir | Parameter change vs the group CSV | Reason (study.json) |
|---|---|---|---|
| F2-H-S21 | `D_F2_<m>_<i>_cellpose_normalization` | `seg_roi_enable=false`, `seg_flow_enable_percentile_stretch=false` | Empty prediction; the ROI excluded the nuclei |
| F2-H-S11, F2-H-S12 | `D_F2_S11_S12_<m>_<i>_input_repair` | same two | The restored ROI excludes ≥ 95% of reference centroids |
| F2-H-S15 | `D_F2_S15_<m>_<i>_input_repair` | same two | The ROI excludes ≥ 90% of reference centroids |
| F2-L-S23 | `D_F2_LS23_<m>_<i>_no_extra_stretch` | `seg_flow_enable_percentile_stretch=false` only | Zero-output normalisation failure, with the ROI retained |

The table also includes the GPU index where it differs. **These configurations are not in any pinned CSV.** To reproduce them, add the change with `--set` (below).

**Reproducing a mask.** (2026-11-12: `D:\BFS_tracking_figure\regen_test` has moved to
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test`; copy it back to that D: path, or
change the paths below, to run it. It reproduces the superseded original masks. To regenerate main's masks, use the
republish harness in the [status section](#status-on-bfs-main-1f79d49aa-2026-11-12).) Use regen_test's harness, which mirrors `run_nuclear_benchmark`. Run it on native Windows with the 2.34.0 venv and the ORIGINAL engine, from WSL:

```bash
R=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test; P=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params
# cpdino (engine copy exists in $R/engines):
$R/tools/run_one.sh win <BFS tree, WSL path> <out dir> --figure 2 --record F2-H-S22 \
    --params $P/fig2/F2_cpdino_restored_cellpose.csv --model cpdino --input restored
# other models: copy F:\BFS_final_figures_20260921\engines\H2B_<m> into an engines dir you own and call
#   regen.py ... --engines <that dir> --model <m> --input <raw|restored> --params $P/fig2/F2_<m>_<input>_cellpose.csv
# replacement scenes: append  --set seg_roi_enable=false --set seg_flow_enable_percentile_stretch=false
#   (H-S11/S12/S15/S21)  or  --set seg_flow_enable_percentile_stretch=false  (L-S23)
```

`run_one.sh` pins GPU 1 by UUID and runs `regen.py` with `PYTHONPATH=<tree>`. `regen.py` asserts `bfs2.__file__` and refuses an engine rebuild. Only the cpdino/restored command was run. The other-model and `--set` lines are untested. The original runner (`python run_final_benchmark.py supervise --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`) writes into `--root`. Never run it on the archive.

### 3. Reference masks

**The published reference is the restored fine-tuned cpdino prediction of each scene:**

- `jobs\F2_cpdino_restored_<NN>\runs\<record>\nuclei.tif` for 45 scenes;
- `diagnostics\D_F2*_cpdino_restored_*\runs\<record>\nuclei.tif` for the 5 replacement scenes.

Each scene's path and sha256 are in `stack_scores.csv` (`reference_path`, `reference_sha256`) and `source_masks.json`. All 50 reference files and all 400 prediction files were re-hashed, with 0 mismatches.

The reference is model-derived and was not annotated or corrected by anyone. `study.json` says "Original fixed model-assisted reference; no new gold standard chosen". `EVALUATION_REUSE_AUDIT.md` says the cpdino references "are model-derived references, not independent manual ground truth".

The checkpoints were trained on `…\Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train\*_cp_masks.tif` (dated 2026-03-29). How those training masks were made (model output, manual correction or consensus) is **not recorded** in the archive and was not verified. The scene split is recorded: `…\Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_FineTunedModel\training\H2B_3D_compare_models_200_epoch\_full\training_set.csv` (sha256 `3729394f…`) lists the 200 training slices, 6,573 objects, from 23 high-power scenes, and `_full\test\` holds the slices of the two held-out scenes, S4 and S13 (read on the workstation 2026-11-17). That agrees with the legend's 23 training volumes. Since 2026-11-17 the split table, `_full\` and the 25 training masks are on VAST under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/model_training_data/H2B_3D_compare/Project_3.13_single tp_25%_488_40.6%_640/Training/` ([DATASETS.md](../DATASETS.md#training-data-of-the-models-2026-11-17)).

The older historical references are not used by Figure 2. They were the training masks for high power and the `cpsam_20250926_160202`-derived masks for low power, and are kept in `data/matched_benchmark_complete_2026-09-22`.

**Scoring filters.** Both references and predictions keep only labels with ≥ 2,000 native voxels and none within 8 px of an XY border (`keep_ids`). This retains 7,743 high-power and 4,675 low-power reference nuclei.

### 4. Scoring (CPU, existing masks only)

This scores the original published run (the record was made at bfs-paper-figures `958e372ae9`, whose `score_figure2_reference_options.py` sha256 `a0936909…` is the one recorded in `study_provenance.json`). Run it from a figures checkout, with `scripts/` as the working directory and `src/` on `PYTHONPATH`. The original run's `jobs/` masks were not archived, so from VAST this step reads only the archived figure files; for the regenerated masks use the republish's `assemble.sh` ([tier 2](#regenerate-three-tiers)):

```bash
cd <figrepo>/scripts
PYTHONPATH=<figrepo>/src python score_figure2_reference_options.py \
    --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921 --output <new dir> --workers 8
# compare <new dir>/tables/* with data/figure2_reference_options_2026-09-23/matched_cpdino/*
# (*.csv.gz: compare the decompressed bytes; the gzip header carries a timestamp)
```

The script reads `--root` without writing to it and writes everything under `--output`. Each case's mask path and expected prediction count come from `F:\…\analysis\cases\<id>\<model>\<input>\nuclei\complete.json`. These receipts were written by `score_matched_benchmark.py`, and that is where the 40 replacements are wired in. Scoring *new* masks would mean running `score_matched_benchmark.py --root` on a **copy** of the study, because that script writes into `--root`. That path was not exercised here.

### 5. Figure build

```bash
uv sync --frozen --extra images
uv run --frozen --extra images bfs-figures figure-2   # -> results/<date>/figure_2/figure_2.{pdf,ai,svg}
uv run bfs-figures publish-figures figure-2           # promotes into figures/ (only when intended; not needed to compare)
```

`verification/tier1/run.sh` builds Figure 2, S2 and S3 and compares them with `figures/`. The `.pdf` and `.ai` files must be byte-identical (`.ai` is a copy of the PDF). The `.svg` files differ on every build: matplotlib writes the build time into `<dc:date>` and draws clip-path and marker ids from a random salt, because `svg.hashsalt` is not set. `verification/tier1/svg_normalize.py` drops the date and renumbers the ids in order of definition, and after that all seven SVGs are identical. As a negative control, changing one path coordinate in the last decimal place is detected (`svg_negative_control.out`).

## Expected outputs and numbers

These are means over 25 scenes, read from `model_summary.csv`. They were recomputed from `stack_scores.csv` and agree to ≤ 1.1e-16. Values are AP@0.5 / recall@0.5 / mean best IoU, and cpdino restored is the self-reference.

| Power | Model | Raw | Restored |
|---|---|---|---|
| high | cpsam | 0.7274 / 0.8154 / 0.6720 | 0.9602 / 0.9694 / 0.9179 |
| high | cpsam_v2 | 0.8112 / 0.8791 / 0.7691 | 0.9670 / 0.9748 / 0.9254 |
| high | cpdino | 0.8229 / 0.8781 / 0.7875 | 1 / 1 / 1 |
| high | cpdino-vitb | 0.8332 / 0.8865 / 0.7958 | 0.9620 / 0.9732 / 0.9203 |
| low | cpsam | 0.1709 / 0.2309 / 0.2339 | 0.9496 / 0.9642 / 0.8840 |
| low | cpsam_v2 | 0.4186 / 0.5296 / 0.4481 | 0.9587 / 0.9700 / 0.9117 |
| low | cpdino | 0.1628 / 0.2085 / 0.2258 | 1 / 1 / 1 |
| low | cpdino-vitb | 0.5480 / 0.6367 / 0.5448 | 0.9694 / 0.9802 / 0.9155 |

There are 309.72 retained references per high-power scene and 187.0 per low-power scene.

AP at IoU 0.75 and 0.90, restored / raw, from `figure_2_nuclei_ap.csv`:

| Power | Model | AP@0.75 | AP@0.90 |
|---|---|---|---|
| high | cpsam | 0.9143 / 0.3399 | 0.7968 / 0.0873 |
| low | cpsam | 0.8521 / 0.0088 | 0.5679 / 0.0000 |

**Table hashes (figures repo = F:):**

| File | sha256 |
|---|---|
| `stack_scores.csv` | `93fa47e2…` |
| `ap_per_stack.csv` | `7b22e338…` |
| `figure_2_nuclei_ap.csv` | `a6d367dd…` |
| `figure_2_nuclei_depth_and_cnr.csv` | `02a4af2d…` |
| `figure_2_nuclei_cnr_depth_facets.csv` | `9ec16938…` |
| `model_summary.csv` | `5f0f9c80…` |
| `reference_object_scores.csv.gz` | `3cc30bd8…` |
| `figure2_matched/high_sections.npz` | `e66b09bd…` |
| `figure2_matched/low_sections.npz` | `655a28b1…` |
| `figure2_matched/metadata.json` | `0131355c…` |
| `figures/figure_2.pdf` (v22–v24) | `9241bcd2250e860b9cb4eb733434185d93ba92762cd9ded5062ed0cd48decb26` |
| `figures/figure_2.pdf` (v19, previous guide) | `11cbbaad6e6cdea5e4ed23704a1f7962cf092864bad66b06612ea0360019e50a` |

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| Masks, cpdino restored, F2-H-S22 / F2-H-S23 / F2-L-S08 | **Bitwise (voxel sha256 and file sha256)** in three trees: publication code ef0a2c2b3, BFS main **b223645cc** (2026-10-06), and a repeat run. All ran on native Windows with the 2.34.0 venv and the original cpdino engine `4a54a844…`, through `regen.py`. Re-verified here by hashing the published and regenerated `nuclei.tif` files. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test/runs/fig2/*/*/result.json`, `cmp\fig2\`, `REPORT.md` |
| The regen's params CSV | It used an *earlier* version of the pinned cpdino_restored CSV (sha `f46c024d…`). The current pinned file (`04809af8…`, mtime 2026-10-07 12:42, after the 11:42–12:00 runs) adds only `seg_tile_grid_halo=False`. **The current file itself was not re-run.** | `regen_test/runs/fig2/*/main_b223645cc/result.json` |
| Masks, the other 3 models, raw input, and the 40 replacement cases | **Not tested.** There is no engine copy for cpsam / cpsam_v2 / cpdino-vitb in regen_test. | — |
| Masks on current main d41ef7154 (current on 2026-10-27; for `1f79d49aa` see the [status section](#status-on-bfs-main-1f79d49aa-2026-11-12)) | **Not tested.** It is 44 commits after b223645cc and includes TensorRT 11.1 / torch 2.14 (#804; plans do not cross TRT versions), the anchored-tile default (#806) and ROI changes (#825, #829). Bitwise identity is not expected and was not checked. | `git log b223645cc..d41ef7154 -- bfs2/segmentation/` |
| Anchored grid (`*_anchored.csv`, d64ddee06) | Not exact: 0 identical objects, 98–99% at IoU ≥ 0.9, AP50 equal or higher on the 3 stacks. For new work only. | `regen_test/REPORT.md` |
| Scene scoring | Re-run for F2-L-S08 (standard) and F2-H-S21 (replacement), first for the previous guide and again on 2026-10-27 from the PR #8 code. Both times `stack_scores.csv` and `ap.csv` are **byte-identical**. `objects.csv.gz` is identical after decompression; only the gzip header differs. The other 48 scenes were not re-scored. | `rescore/run.out`, `rerun_2026-10-27/rescore.out` |
| Table export | `export()` was re-run on the 50 archived scene folders (again on 2026-10-27), and all figure tables are **byte-identical**. `reference_object_scores.csv.gz` matches after decompression. `provenance.json` differs in that file's hash and in the order of its keys, which follows the directory listing. | `export/run.out`, `rerun_2026-10-27/export.out` |
| Figure PDF | **Byte-identical** to the PR #8 `figures/figure_2.pdf` (`9241bcd2…`), and to the read-only published copy. Rebuilt on 2026-10-27 with `uv run --frozen --extra images bfs-figures figure-2` at 958e372ae9 (environment in step 0). SVG is identical after normalization. The earlier v19 rebuild (`11cbbaad…`, `build/run.sh`) was also byte-identical. Other runtimes and fonts are not asserted. | `tier1/run.out` |
| E/F native sections | All 30 arrays per irradiance were re-extracted from the 5 source volumes on F: with the repo's own `read_sections()`. They are **equal** to `high_sections.npz` / `low_sections.npz`, and the sources match their recorded sha256. | `s2/sections.out` |
| S2 artwork | `supp_figure_2.pdf` and its four page PDFs are **byte-identical**; the SVGs are identical after normalization. | `tier1/run.out` |
| S2 section files | All six `*_sections.npz` were re-staged from the F: masks **byte-identical** (sha256 equal to `alternative_models.json`). | `s2/restage.out` |
| S3 artwork | `supp_figure_3.pdf` and both page PDFs are **byte-identical**; the SVGs are identical after normalization. | `tier1/run.out` |
| S3 tables | `curves.csv`, `summary.csv` and `reference_objects.csv.gz` were re-reduced from the archived per-object CSVs and came out **byte-identical** (raw and decompressed). | `s3/rereduce.out` |
| S3 per-object metrics, shape table, edge-ceiling shifts | **Not re-run.** The metric run used `--gpu --dtype float32` (CuPy), and none of the three steps recorded its environment. They are archived files: their counts were checked, and so was the metric script's hash. | `s3/inputs.out` |

## Runtime and resources

| Step | Time | Source |
|---|---|---|
| Inference, all 400 cases | Sum of per-case `seconds` is 27,141 s (7.5 GPU-h) across 2 GPUs. Medians per case: high cpsam/cpsam_v2 ≈ 100–108 s, cpdino ≈ 53 s, cpdino-vitb ≈ 28 s; low 10–48 s. | `runs/*/result.json` |
| Scoring, 50 scenes, 8 workers | Sum of scene times is 2,429 s. Here: F2-L-S08 took 12 s and F2-H-S21 took 72 s. | `F:\BFS_figure2_reference_options_20260923\scenes\*\complete.json` |
| Figure build | 36 s wall (Figure 2), 86 s (S2), 28 s (S3); peak RSS 316 MB / 391 MB / 210 MB | `tier1/run.out`; `/usr/bin/time -v` on the first builds |
| Regen, cpdino restored | 14–50 s per stack (cellpose grid). The anchored grid took 95–192 s. | `regen_test/REPORT.md`, `result.json` |

## Run it yourself: GUI and headless

This section says how to run each BFS stage behind Figure 2 (and S2/S3, which use the same masks) with the
GUI or `bfs batch` on BFS main `df2b8ce56` (v2.39.0, current main on 2026-10-31). The commands are unchanged on
`1f79d49aa`, and its checks are in the [status section](#status-on-bfs-main-1f79d49aa-2026-11-12). The route status below says which ran on a GPU
(F2-L preprocessing headless and on Beaker, one segmentation group on Beaker) and which were checked on the CPU only. Every CSV and file list below was checked with `bfs tune analyze` (CPU), on
main `f30b1d277` on 2026-10-27 (`verification/run_it_yourself/check.sh` → `check.out`) and again on `df2b8ce56` on
2026-10-31 (`check_df2b8ce56.out`, the same findings). Every pinned file was compared with its source.

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Preprocessing, F2-H and F2-L | CPU-checked only (the CSVs: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | **F2-L executed on GPU** (2026-11-01, workstation, the command below, 25/25 scenes; the baseline for the Beaker run). F2-H: CPU-checked only | **F2-L executed on GPU** (2026-11-01, image of `df2b8ce56`, workload `01M6C1DQGDH1F5402ATV7JCH43`, 25/25 scenes). Against the workstation run: raw crop, black reference and z-attenuation byte-identical, denoised correlation ≥ 0.9999975 ([record](../regen_main/beaker/README.md)). Against the published images: see the next list. F2-H: not run |
| Segmentation, 4 models × raw/restored | CPU-checked only (the converted CSVs, as above) | CPU-checked only (`four_columns.py` copies through `bfs batch`'s migration and `tune analyze` on `df2b8ce56`; not run) | **executed on GPU** (2026-10-31, image of `df2b8ce56`, one group: `fig2_cpsam_raw` with a `four_columns.py` copy). Against the job runner's masks on the same commit, 24 stacks: 478 of 479 nuclei matched, Dice median 0.994. F2-L-S23 needs its replacement row ([record](../regen_main/beaker/README.md)) |

- **What ran on GPU: the job runner, not these routes.** All 400 Figure 2 masks, including the 50 references, were
  regenerated on GPU on 2026-10-29 on main `defadd9e6`. They used the published runner's call,
  `orchestrator.run_segmentation` with the input as `nuclei_input_override`, and TensorRT 11.4 engines
  (`republish_v5\fig2\`). Nothing that makes a mask changed between `defadd9e6` and `df2b8ce56`. One case, as
  `jobs\fig2.jobs` ran it:

  ```bash
  cd /home/derekt/bfs_wt/main_v5 && PYTHONPATH=$PWD /home/derekt/envs/bfs2-t114/bin/python \
      $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2/scripts/regen_case.py --tree $PWD \
      --cases $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2/cases.csv --case-id F2-H-S24_cpsam_restored \
      --out <case dir> --engines $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/BFS_repro_main_20261027/republish_v5/engines --set seg_roi_extend_dim_edges=False
  ```

  - The runner is archived as [`../regen_main/fig2/republish/regen_case.py`](../regen_main/fig2/republish/regen_case.py);
    the v5 copy is byte-identical.
  - The results are in [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run).
  - The preprocessing was not rerun: the published stacks are its frozen inputs.
- **Rows current main needs.** The segmentation pins already carry `seg_tile_grid=cellpose`. On `df2b8ce56` they also
  need `seg_roi_extend_dim_edges=False`, or #825 grows the ROI through dim edge tissue (36 of the 400 cases). The
  pins are also two-column CSVs that `bfs batch` refuses as they are. The commands below convert them with
  `four_columns.py` and add that row (Headless, below).
- **The Beaker image is now main `df2b8ce56`** (on 2026-10-31; the 2026-11-09/11 queue used v2.40.0), which includes #864. The first image, main `568fced4e`, predates
  #864; on raw input its cpsam, cpsam_v2 and cpdino-vitb masks are not expected to match the regenerated ones.
- **Raw inputs.** Both ND2s and both black references are FMS files with public S3 copies, so none needs `\\allen`.
  An FMS file-name search found the F2-L ND2 and the black references on 2026-11-01 (HTTP 200 from a workstation;
  the `\\allen` folders the black-reference paths name are now empty):
  - F2-H ND2: Validation, below.
  - F2-L ND2: `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/5cb/6a2/f05/303/ac3/da9/64b/937/816/6a8/b8/3500008568_20260501_25_5.nd2`
    (103,129,694,208 bytes, the size of the `\\allen\aics\lumenoid\…` copy).
  - F2-L black reference: `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/74a/cf7/11a/7d0/32d/a98/741/eeb/b60/2c5/29/br_20260428.nd2` (2,332,753,920 bytes).
  - F2-H black reference: `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/906/09b/9b5/7c6/abe/688/b4d/9d7/93d/ffb/28/br_20251118_Nikon1.nd2`
    (5,118,652,416 bytes).

  The URLs return HTTP 403 inside the Beaker cluster, so a Beaker run uploads copies downloaded to the workstation
  (Beaker, below).
- **The F2-L pin on main does not reproduce the published z-attenuation.** The pin predates rows main added later,
  and main fills those rows with its newer defaults. The 2026-11-01 run, on the workstation and on Beaker alike,
  gave the published raw crop and black reference byte for byte (75/75 each). Z-attenuation differs: max |diff| 1,629
  and mean 7.06 in C0. The denoised stage differs with it.
  [`../regen_main/preprocessing/pins/F2-L_main.csv`](../regen_main/preprocessing/pins/F2-L_main.csv) is the published
  run's settings with those rows set back. On 3 scenes it gave byte-identical z-attenuation
  ([`../regen_main/preprocessing/RESULTS.md`](../regen_main/preprocessing/RESULTS.md), §B and §C). It has not been run
  on all 25 scenes or on Beaker. Denoised output differs either way: it is GPU arithmetic (mean |diff| 1.9–2.2 ADU on
  those scenes).

| BFS stage | How the published data was made | Parameter CSV (`paper_params/`) | File list (`paper_params/file_lists/`) |
|---|---|---|---|
| Preprocessing, high power (F2-H) | Three GUI runs in `F:\Project_3.13_WinInstaller_allscenes_gui`, BFS build not recorded: raw `run_20260328_232002`, black reference + z attenuation `run_20260329_094350` (tied by time only), denoise `run_20260329_114406` (step 1) | `preprocessing/F2-H_raw_run_20260328_232002.csv`, `F2-H_br_br_atten_run_20260329_094350.csv`, `F2-H_restored_run_20260329_114406.csv` | `F2-H_file_list_20260325_181524.csv` |
| Preprocessing, low power (F2-L) | One GUI run, `run_20260624_163345`, BFS 2.22.3 | `preprocessing/F2-L_all_stages_run_20260624_163345.csv` | `F2-L_file_list_20260624_163324.csv` |
| Segmentation, 4 models × raw/restored | **Not `bfs batch` and not the GUI.** The job runner `run_final_benchmark.py` called `orchestrator.run_segmentation` from ef0a2c2, with the input TIFF passed as `nuclei_input_override` and a TensorRT 10 FP16 engine built on 2026-09-21. The runner command, and the regen harness that mirrors it per stack, are in step 2 | `segmentation/F2_<model>_<input>_cellpose.csv` | the same two lists |

- **The pins.** The preprocessing CSVs are byte copies of the runs' own snapshots (CRLF, kept byte-exact by
  `paper_params/preprocessing/.gitattributes`). The segmentation CSVs are byte copies of the pins in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig2/` (step 2). `segmentation/INDEX_fig2.json` holds their 8 entries of
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/INDEX.json` (sha256 `3d1b6caf…`), extracted with Python's `json`: the same
  values, not the same bytes. The file lists are the projects' lists with CRLF converted to LF.
  `paper_params/SOURCES.tsv` names every source, and all 14 files equal them.
- **The F2-H file list.** The raw run read `file_list_20260325_181524.csv`. The other two runs name
  `file_paths_20260328_214841.csv`, which no longer exists. The crop boxes of the first reproduce the shape of
  all four stage images of all 25 scenes, in both the study project and the project that wrote them, so it stands
  in for both.
- **The input is a CSV value in `bfs batch` and the GUI.** The job runner chose raw or restored input by
  override, so the raw and restored pins differ only in `project_root` and the GPU, and both name
  `seg_nuclei_input_source = Black Ref + Attenuation + Denoised`. With `bfs batch` or the GUI, the restored
  arm uses the pin as it is. The raw arm needs `seg_nuclei_input_source = Raw (no preprocessing)`, which reads
  `preprocessed/Raw_Crop` (the label-to-folder map is `_source_to_folder` in `bfs2/cli.py`).
- **The 40 validated replacements** also need `seg_roi_enable=false` and `seg_flow_enable_percentile_stretch=false`
  (F2-H S11, S12, S15 and S21), or only the stretch change (F2-L S23). Run them on those scenes only.
- **Machine-specific rows.** The pins name Windows paths: the checkpoints (`seg_model_nuc`, step 2 lists them) and
  the Cellpose 3 environment. Run on native Windows with those drives, or change the rows. Set `cp3_python` to a
  Cellpose 3 interpreter before preprocessing.
- **Raw data without `\\allen`.** The F2-H ND2 is an FMS file that is also public on S3 (`nd2_s3.out`).
  `python3 -I verification/run_it_yourself/nd2_s3.py <file list> <new list>` writes a copy of a file list that names
  it by URL, which BFS reads directly. The F2-L ND2 and both black references are not named by FMS paths, so
  download them from the URLs in Raw inputs (above) and name the copies in the file list's `path` and `br_path`
  columns, as the 2026-11-01 run did (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/params/local_file_list.csv`).
- **What to expect.** Main is not the code that made the published data. It uses TensorRT 11 and builds its own
  engines, and its ROI step changed after the published runs (#825, #829). The preprocessing ran older builds.
  Bit-identical output is therefore not expected, and none was compared here. Tier 2 above lists what was
  regenerated and how.

**Why the GUI and `bfs batch` give the same run.** Both read the same project CSV. For tracking, a test
enforces that they build the same request: `tests/test_ui/test_track_page_request_parity.py` compares every
`TrackingRequest` field the two build from one CSV (12 passed on main `f30b1d277`,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/track_parity_pytest.out`, and 12 on `df2b8ce56`,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_df2b8ce56.out`). For segmentation, `tests/test_cli_gui_input_resolution_parity.py`
requires the CLI, the GUI and the orchestrator to resolve a stage's input folder the same way (16 passed, same
file); no test found by name compares whole preprocessing or segmentation requests. The Figure 6 guide in [`../fig6_liberali/`](../fig6_liberali/)
records a real GUI run and a headless run of one CSV that gave byte-identical preprocessing, segmentation and
tracking. That guide is being written separately and was not checked here.

### Headless (`bfs batch`)

Run from the root of a BFS checkout, and check that Python imports that checkout. The editable install can point
at another clone. `bfs batch` rewrites its parameter CSV in place when its migration changes anything
(`migrate_params_csv`, `bfs2/cli.py` line 4753 at `f30b1d277`, line 4891 at `1f79d49aa`), so always give it a copy in the project, never the pin itself.
`set_params.py` writes that copy, changes only the rows named, and refuses to overwrite its input.

**The segmentation pins need `four_columns.py` instead.** They are the job runner's params dict as two columns
(`Parameter,Value`), and `bfs batch`'s first step, `migrate_params_csv`, refuses them with `missing columns
['Stage', 'Description']`. This was found on 2026-10-31 on `df2b8ce56`, and the check is the same at `f30b1d277`:
`bfs tune analyze`, which the 2026-10-27 validation used, does not migrate and accepts them.
`verification/run_it_yourself/four_columns.py` writes a `Parameter,Value,Stage,Description` copy, with `Stage` and
`Description` from the registry of the checkout it runs in. It sets the rows named, and appends a row the pin lacks,
here `seg_roi_extend_dim_edges=False`. Run it from the BFS checkout with its Python.
`four_columns_check_df2b8ce56.out` shows, on `df2b8ce56`, that:
- all 26 Figure 2–4 segmentation pins are refused as they are;
- all 56 converted arm copies pass `migrate_params_csv` and `load_params_csv`, with the input source,
  `seg_roi_extend_dim_edges=False` and `seg_tile_grid=cellpose` as set;
- they pass `bfs tune analyze`.

No `bfs batch` segmentation was run with them. The 52 four-column pins in this folder all pass the migration
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/migrate_pins_df2b8ce56.out`).

```bash
cd <BFS checkout>
python -c "import bfs2; print(bfs2.__file__)"        # must print a path inside this checkout
G=$PWD/reproducibility/fig2_h2b; T=$G/verification/run_it_yourself; PP=$G/paper_params
P=<new project folder>; mkdir -p "$P/configs"

# Preprocessing, F2-L (a GPU and a Cellpose 3 environment; the file list names the ND2 and black reference on
# \\allen, or a copy of it names downloaded copies, Raw inputs above). Ran 2026-11-01 on df2b8ce56, 25/25 scenes:
python3 -I $T/set_params.py $PP/preprocessing/F2-L_all_stages_run_20260624_163345.csv \
    "$P/configs/processing_parameters.csv" project_root="$P" cp3_python=<Cellpose 3 python>
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/F2-L_file_list_20260624_163324.csv \
    --stages preprocess --output-dir "$P"
# For the published z-attenuation (added 2026-11-12), give set_params.py $G/../regen_main/preprocessing/pins/F2-L_main.csv
# instead of the original pin. It holds the published run's settings, with the rows main added later set back; its
# zatt_debris_mask, zatt_debris_clamp_fit_end and zatt_trust_crop_extent are False, so #900 does not change it.
# For F2-H, $G/../regen_main/preprocessing/pins/F2-H_main.csv runs all four stages in one pass. Its black reference
# still differs from the published one, which carries a reader bug that #111 fixed (status section).
# F2-H: the same two commands for each of the three F2-H pins in turn (raw, br_br_atten, restored), in one
# project and with F2-H_file_list_20260325_181524.csv, as the three GUI runs were made.

# Segmentation of one group, here cpsam on raw input at low power, from existing stage images
# (your own preprocessing output, or a link to the archived folder, which is only read):
mkdir -p "$P/preprocessed"
ln -s $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/single_tp_3500008568_20260501_25_5/preprocessed/Raw_Crop "$P/preprocessed/Raw_Crop"
python -I $T/four_columns.py $PP/segmentation/F2_cpsam_raw_cellpose.csv "$P/configs/processing_parameters.csv" \
    project_root="$P" "seg_nuclei_input_source=Raw (no preprocessing)" seg_roi_extend_dim_edges=False
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/F2-L_file_list_20260624_163324.csv \
    --stages segment --output-dir "$P"
# -> $P/segmented/Raw_Crop_3d_flows/<scene>/<scene>_C1_T0001_cp_masks.tif
# Restored arm: link .../preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop instead, and pass only
# project_root="$P" seg_roi_extend_dim_edges=False. High power: link the folders of $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640/preprocessed
# and use F2-H_file_list_20260325_181524.csv.

# Validated replacements (F2-H S11, S12, S15, S21), in a separate project:
mkdir -p "$P/paths_csv"
python3 -I $T/select_scenes.py $PP/file_lists/F2-H_file_list_20260325_181524.csv "$P/paths_csv/replacements.csv" 11,12,15,21
python -I $T/four_columns.py $PP/segmentation/F2_cpsam_raw_cellpose.csv "$P/configs/processing_parameters.csv" \
    project_root="$P" "seg_nuclei_input_source=Raw (no preprocessing)" \
    seg_roi_enable=false seg_flow_enable_percentile_stretch=false seg_roi_extend_dim_edges=False
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" "$P/paths_csv/replacements.csv" \
    --stages segment --output-dir "$P"
# F2-L S23: select scene 23 of the F2-L list and change only seg_flow_enable_percentile_stretch=false.
```

`bfs batch` processes only the rows whose `selected` column is true, which is what `select_scenes.py` sets.

### GUI

1. Start BFS from the same checkout (`streamlit run BFS.py`) or from an installed build.
2. In the sidebar, open **Change project**, set **Project Root** to a new folder, and press **Create Project Dir**.
3. In the sidebar **Parameters** section, drop the CSV made above on **Import Parameters CSV** (or use **Import
   CSV…**): the `set_params.py` copy for preprocessing, the `four_columns.py` copy for segmentation. The GUI keeps
   its own project root, and the CSV's `project_root` row is only a record (`_SESSION_OWNED_PARAMS` in
   `bfs2/ui/streamlit_app/state.py`), so a four-column preprocessing pin can also be imported as it is. A two-column
   segmentation pin should not be. `bfs batch` loads its CSV through the loader the GUI uses (`bfs2/cli.py`), and its
   migration refuses two columns; an import in the GUI was not tried.
4. On **Load Data**, choose Input Mode **CSV File of Paths**, give the file list under **Upload CSV with file
   paths**, and press **Save & Mark Complete**.
5. Either run the stage pages:
   - **Preprocessing**: untick **Skip if exists** on each enabled stage, then **Save & Run Preprocessing**.
   - **Segment**: check **Segmentation Input Source** (`Raw (no preprocessing)` or `Black Ref + Attenuation +
     Denoised`), untick **Skip if Exists**, then **Save & Run Segmentation**.

   Or use **Pipeline**: on **Pipeline Steps** tick only **Preprocessing** and/or **Segmentation**, then on
   **Run Pipeline** tick **Force Rerun All** (it overrides every stage's skip-if-exists for that run) and press
   **Save & Run Pipeline**.

For the replacement scenes, untick the other scenes in the Load Data file table, or upload the list that
`select_scenes.py` wrote.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`; `beaker_run.py` now defaults to the latest release's image, so pass
`--image derekt/bfs2-gpu-main-df2b8ce56` to repeat these runs exactly) through [`../common/beaker_run.py`](../common/BEAKER.md).
`plan` is a dry run. `go` (or `run`, `status`, `collect`) follows it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The segmentation commands below ran on 2026-10-31 (workload `01M69BN3Y1JCRHRMA1EBDQWV1M`, 38 min on an L40S). Over 24
stacks the masks match the job runner's on the same commit: 478 of 479 nuclei matched, Dice median 0.994
(`../regen_main/beaker/fig2_cpsam_raw/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_cpsam_raw/commands.sh`) has the exact commands and
the comparison). F2-L-S23 came back empty, as the single pin does without its replacement row (below). The
preprocessing command ran on 2026-11-01 (workload `01M6C1DQGDH1F5402ATV7JCH43`, 16 min). Against the workstation run of
the same pin on the same commit, 25 scenes: raw crop 75/75, black reference 79/79 and z-attenuation 50/50 files
byte-identical, and the same crop boxes; denoised 82.3% of voxels differ, max 1,803, correlation ≥ 0.9999975,
because each machine builds its own TensorRT fp16 engine (the pin sets `denoise_use_tensorrt=true`)
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/commands.sh`)). Uploading the ND2 and
black reference (105 GB) took 6 min and fetching the 44 GB of outputs 7 min. The same run is Figure 1 panel B's.

**Since then (2026-11-12).** The regeneration queue ran both commands again on 2026-11-09 on the v2.40.0 image, as
routes `fig2_cpsam_raw` and `fig2_F2L_pre` of [`../regen/routes/validation.yaml`](../regen/routes/validation.yaml).
Neither was compared ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)). The queue's preprocessing route passes
`../regen_main/preprocessing/pins/F2-L_main.csv`, not the original pin below; use that pin for the published
z-attenuation. `--image latest` now resolves v2.41.0, whose `bfs2/` is that of main `1f79d49aa`. Whether its Beaker
image has been uploaded was not checked. The four-column conversion gives the same rows from any main checkout:
the `df2b8ce56` copy equals a `1f79d49aa` conversion (`check_1f79d49aa.out`).

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/fig2_h2b/paper_params
T=reproducibility/fig2_h2b/verification/run_it_yourself
# Preprocessing, F2-L. <mount> is a folder that holds the ND2 and black reference at their \\allen paths (the run
# used a tree of symlinks to the copies downloaded from the URLs in Raw inputs, above); `run` uploads them:
$B plan <stage>/fig2_F2L_pre --run fig2_F2L --stages preprocess --upload-from-filelist --alias '\\allen=<mount>' \
    --params $PP/preprocessing/F2-L_all_stages_run_20260624_163345.csv \
    --filelist $PP/file_lists/F2-L_file_list_20260624_163324.csv
# Segmentation of one group, cpsam on raw input at low power, from the archived stage images (14.5 GB uploaded).
# bfs batch refuses the two-column pin, so convert it first (from a df2b8ce56 checkout, which supplies Stage/Description):
python -I $T/four_columns.py $PP/segmentation/F2_cpsam_raw_cellpose.csv <work>/F2_cpsam_raw_cellpose_4col.csv \
    seg_roi_extend_dim_edges=False
$B plan <stage>/fig2_cpsam_raw --run fig2_cpsam_raw --stages segment --allow-local \
    --params <work>/F2_cpsam_raw_cellpose_4col.csv --filelist $PP/file_lists/F2-L_file_list_20260624_163324.csv \
    --project-dir "$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/single_tp_3500008568_20260501_25_5/preprocessed/Raw_Crop=preprocessed/Raw_Crop" \
    --set "seg_nuclei_input_source=Raw (no preprocessing)" --upload-row seg_model_nuc \
    --set seg_model_cyto=/app/models/segmentation_models/cell/cpsam_20250930_083829 --set br_path=
$B run <stage>/fig2_cpsam_raw
# F2-L-S23, its replacement: a select_scenes.py list of scene 23 (Headless, above), and the converted copy with
# seg_flow_enable_percentile_stretch=false added. Not run on Beaker.
```

`--upload-row seg_model_nuc` uploads the fine-tuned nuclear weights the pin names. The cell model it names is
byte-identical to the image's copy (`f9807c3daf11…`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_image_check.out`).
The file list keeps its `\\allen` ND2 paths, because a segment-only run uses them only for the file name.
`br_path`, which segmentation never reads, is cleared. F2-H and the other groups use the same commands with the
pins and lists the headless route uses.

### Validation (2026-10-27, repeated on `df2b8ce56` 2026-10-31)

The 2026-11-12 checks on `1f79d49aa` used `check_1f79d49aa.py` instead, because `bfs tune analyze` could not be run
beside the GPU benchmark ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).

On 2026-10-31 the same script against a clean checkout of `df2b8ce56` with `/home/derekt/envs/bfs2-t114/bin/python`
gave the same findings (`check_df2b8ce56.out`; only timestamps and paths differ). `four_columns_check.py` then
checked the converted segmentation copies (`four_columns_check_df2b8ce56.out`, Headless above).

`BFS=<BFS main checkout> PY=~/miniforge3/envs/bfs2-trt11/bin/python WORK=<new folder> bash
verification/run_it_yourself/check.sh` gave (`check.out`, 199 s, exit 0):

- 14/14 pinned files equal their sources.
- The F2-H list's crop boxes reproduce all 25 stage shapes in both F2-H projects, and the F2-L list's all 25 in
  its project. In every scene the four stage images have one shape.
- **44 `tune analyze` runs, 0 errors**: the 4 preprocessing pins (`--stages preprocess`); the 8 segmentation
  pins, the raw ones with the raw input source set, against both file lists (`--stages segment`); each of those 8
  with the F2-H and the F2-L replacement changes, against its own cohort's list; and the 8 again against a list
  that names the F2-H ND2 by its public S3 URL.
  - The F2-H ND2 is an FMS file, also served at
    `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/643/…` (HTTP 200, 255,885,279,232 bytes;
    `nd2_s3.out`). The Figure 3 high-power list names it there, with the same scene labels in all 25 rows
    (`f2_facts.out`). In those 8 runs `tune analyze` read the file's metadata and reported `[OK] No issues found`,
    so the pins' anisotropy and nuclear channel index agree with the file.
  - Every other run reports only `INFO [metadata] Could not read metadata` for the ND2 on `\\allen`, which this
    workstation cannot reach. The F2-L ND2 (`\\allen\aics\lumenoid\…`) is not an FMS file and has no S3 copy, so
    its pins were checked for missing values only. (Correction, 2026-11-01: it is an FMS file with a public S3
    copy; see Raw inputs, above.)

## Figure S2: nuclear segmentation montage

**What it shows.** S2 has four pages, one per fine-tuned model, in the order CPSAM, CPSAM v2, cpdino and cpdino-ViT-B (`MODELS` in `alternative_model_montages.py`). Each page has panel A (high irradiance, F2-H-S24) and panel B (low irradiance, F2-L-S21). Both use the native XY/XZ/YZ sections of Figure 2 E/F, at z = 50 and 170 (25 and 85 µm), with raw and restored inputs. The reference is the restored fine-tuned cpdino mask (magenta), and the page's model is in yellow. On the cpdino page the restored row compares the reference with itself.

**Code** (PR #8):

- `bfs-figures supp-figure-2` → `related_supplements.render(2)` → `alternative_model_montages.render(2, …)`, last changed in 88b746d (2026-10-23).
- Each panel is `nuclear_orthogonal.compact_panel(display_scale=1.9)`. pypdf merges the four pages into `supp_figure_2.pdf`. `supp_figure_2.svg` is page 1, and pages 2–4 have their own SVGs.

**Frozen inputs** (`data/figure2_matched/` in the figures repo):

| File | sha256 | Content |
|---|---|---|
| `alternative_models.json` | `4045f1b27bd1dfbc…` | The score table and its sha256 (`93fa47e2…`, Figure 2's `stack_scores.csv`). For each model and irradiance: the asset, its sha256, and the source mask path and sha256. |
| `cpsam_v2_high_sections.npz` / `_low_` | `c1242628…` / `cecca0e2…` | Raw- and restored-input masks, 2 sections × XY/XZ/YZ |
| `cpdino_high_sections.npz` / `_low_` | `8f893dc4…` / `8d149784…` | same |
| `cpdino-vitb_high_sections.npz` / `_low_` | `47e0d714…` / `b739578a…` | same |
| `high_sections.npz`, `low_sections.npz`, `metadata.json` | `e66b09bd…`, `655a28b1…`, `0131355c…` | The CPSAM page, the images and the reference. These are Figure 2's own files. |

The renderer refuses to draw in any of these cases:

- `stack_scores.csv` no longer has the recorded sha256;
- an asset's sha256 differs from the manifest;
- a source mask's sha256 differs from that model and input's `stack_scores.csv` row.

The CPSAM page also runs Figure 2's `verify_image_identity`.

**Tier 2.** The S2 masks are 12 of Figure 2's 400 job outputs: `jobs/F2_<model>_<input>_00/runs/{F2-H-S24,F2-L-S21}/nuclei.tif`. Neither scene is one of the validated replacements, so steps 0–3 above apply to these masks unchanged. `scripts/stage_alternative_model_sections.py` (added in c92c3ba, 2026-10-22) froze the sections:

- It checks each mask against `stack_scores.csv`.
- It reads the sections with `read_sections()` at the `metadata.json` coordinates.
- It applies no label filter for Figure 2; only Figure 3's masks go through `keep_ids`.
- It writes `np.savez_compressed` files and the manifest.

**Do not run that script in a checkout you care about.** It takes no arguments and rewrites `data/figure2_matched/` **and** `data/figure3_matched_review/` in place. `verification/s2/restage.py` repeats its Figure 2 half into a separate folder:

```bash
cd <bfs-paper-figures checkout>
uv run --frozen --extra images python -I <BFS>/reproducibility/fig2_h2b/verification/s2/restage.py $PWD <new folder>
```

All six section files came out **byte-identical** to the frozen ones (`s2/restage.out`, 2026-10-27). `np.savez_compressed` output was confirmed deterministic first, by writing the same array twice 2 s apart. `verification/s2/sections.py` also re-extracts all 22 sources of Figure 2 E/F and S2 (images, reference and the 16 masks) and compares the arrays. The result was 22/22 equal, and every source matched its recorded sha256 (`s2/sections.out`, 74 s).

| S2 output | sha256 (published = rebuilt) |
|---|---|
| `supp_figure_2.pdf` (= `.ai`), 4 pages | `2dfbf7df8baea0dc34f17a8c7845e1743418d1cdb29617d1cf63d3fa20f72ed7` |
| `supp_figure_2_page1.pdf` … `_page4.pdf` | `72127a51…`, `acb4f93e…`, `f990c0ce…`, `9c4ff714…` |
| `supp_figure_2.svg`, `_page2..4.svg` | differ on every build; identical after `svg_normalize.py` |

The committed PDF has not changed since e6349fc (2026-10-23). Provenance versions 21 (88b746d) and 22 (995c91b) record the same bytes.

## Figure S3: image-edge validation of nuclear boundaries

**What it shows.** S3 covers 8 stacks: high F2-H-S00, S05, S17, S24 and low F2-L-S05, S11, S14, S21. In each stack, all 8 saved masks (4 models × raw/restored input) are scored against **one** edge map computed on the restored image (`scoring == "restored_image"`). Only paired objects are plotted: reference nuclei that both inputs of the model detected.

- Page 1: A (alignment and lateral |offset| vs depth), B (the same vs local raw-image CNR) and C (signed offset vs CNR).
- Page 2: D (alignment vs SA:V ratio) and E (per-object violins of lateral and axial |offset| and SA:V).

The renderer is `boundary_alignment_panels.render_v2(2, panel_d="offset")`, the "v2 option 1" layout.

**Code** (PR #8): `bfs-figures supp-figure-3` → `related_supplements.render(3)` → `render_v2`. `supp_figure_3.py` was last changed in b6b4583 (2026-10-26, legend only) and `boundary_alignment_panels.py` in ce243f1 (2026-10-26). The committed PDF has not changed since 9e99b9a (2026-10-22). Provenance versions 19 (c92c3ba), 20 (9e99b9a) and 21 (995c91b) all record the same bytes.

**Frozen inputs** (the only files the S3 provenance record lists as read):

| File | sha256 |
|---|---|
| `data/boundary_alignment_2026-10-15/figure2/curves.csv` | `934ca8aee7adca52385745279ded048f4de8d9a01c18e66472ed945a822bb3c8` |
| `data/boundary_alignment_2026-10-15/figure2/reference_objects.csv.gz` | `48b39dc4ad4ec0e1a9c3c423db7fa4f14a95618e2001b8ea59ffecdbf0a841e6` |
| `data/boundary_alignment_2026-09-28/figure2/provenance.json` (PSF lines only) | `5e09adb07a19a276c46fd8b4546b4dfba353bc656630244fc0a333ca1ef5cd16` |

Also frozen beside them, though not read by the renderer:

- `figure2/summary.csv` (`d6b98e19…`);
- `figure2/provenance.json` (`5166e918…`);
- `excluded_objects.csv` (`de7f8efd…`);
- the `edge_ceiling_*.csv` tables.

**Tier 2: raw data → per-object metrics → frozen tables.** Paths are on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/seg_boundary_alignment_score/` (`/mnt/f/...` in WSL) unless noted.

1. **Inputs.** `optimized/manifest.json` (sha256 `9fc12705…`) lists, per stack, the raw and restored images, the reference and the 8 predictions. For the 8 S3 stacks:
   - all 64 prediction paths are Figure 2's scored paths, and all 64 files still have the sha256 in `stack_scores.csv`;
   - the 8 references equal `stack_scores.csv`'s `reference_path`;
   - the 16 image paths equal the `study.json` record layers.

   None of the 8 stacks is a validated replacement. Check: `verification/s3/inputs.py`.
2. **Per-object metrics** (GPU, CuPy, float32; **not re-run here**):
   - The code is `optimized/run_matched_benchmark.py` (sha256 `e5be6d84…`) with `optimized/boundary_alignment_metric.py` (sha256 `414be59f…`, equal to the frozen provenance's `metric_script_sha256`).
   - The drivers are `optimized/run_workers.sh`, `run_jobs_v3.sh` and `run_offsets_v4.sh`, all dated 2026-09-28. The last of them recomputed the normal offsets with the nearest-significant-edge rule at ±1.5 µm and moved the earlier offsets aside. Its logs are `matched_benchmark_logs/v4_*_gpu{0,1}.log`, ending 21:34–22:14.
   - The outputs are `matched_benchmark_results/<stack>/<model>_<input>{,_normal_offset}.csv` (restored-image scoring: 128/128 files for the 8 stacks, newest 2026-09-28 21:14) and `matched_benchmark_results_raw_image/…` (raw masks on the raw image: 64/64, newest 21:43).
   - `matched_benchmark_results_offsets_v1/`, `_v2/` and `_offsets_v3_strongest_peak/` hold superseded offsets and are not read.
   - The Python environment of these runs is **not recorded**: the scripts call `python` from `PATH`, and the logs print no versions.
3. **Shape table.** `bfs-figures boundary-alignment-shape` wrote `matched_benchmark_tables/figure2_shape.csv.gz` (sha256 `170a4f0d…`, 2026-10-15 13:32) from the saved masks. Not re-run.
4. **Edge ceiling.** `python scripts/boundary_alignment_shift_ceiling.py <stacks>`, from the figures repo, grows and shrinks every saved mask by ±1/±2 px in XY and rescores it. It writes `matched_benchmark_results_shifts/<stack>/<model>_<input>_shift{-2,-1,1,2}.csv`: 256 files for the 8 stacks, logs `shift_h2b_{a,b}.log`, 2026-10-15. The copy at 4011961 differs from PR #8's only by a ruff reformat of one list. Not re-run. **The script uses xy spacing 0.1625 µm for every stack**, while the main metric run uses 0.161888 µm for high irradiance (`SPACING` in both scripts; see Discrepancies).
5. **Hand-reviewed exclusions.** `excluded_objects.csv` is byte-identical to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/seg_boundary_alignment_score/apoptotic_debris/hand_reviewed_exclusions.csv` (`de7f8efd…`).
   - It lists 161 Figure 2 nuclei: 155 debris and 6 halves of a split nucleus. Their `reviewed_in` values are `round1_blinded` (79), `round2_blinded` (73) and `pass3_figure2` (9).
   - 26 of them are in the 8 S3 stacks, all debris, and all 26 are applied.
   - The file does not name the reviewer.
6. **Reduction.** `bfs-figures boundary-alignment-reviewed` writes `data/boundary_alignment_2026-10-15/figure{2,3}/`. The source of record is commit **4011961** (`docs/current-manuscript-supplements.md`). The F: checkout `F:\seg_boundary_alignment_score\bfs-paper-figures-boundary-alignment` is no longer at that commit. It is a worktree of `C:\dev\bfs-paper-figures`, and on 2026-10-27 it is at `e55b851` (branch `feat/boundary-alignment-v2`, after a rebase). Its tracked files are unmodified, and 4011961 is not an ancestor of its HEAD. 4011961 is not on GitHub (HTTP 422). It survives only as the local branch `backup/boundary-alignment-v2-prerebase` of `C:\dev\bfs-paper-figures` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/github_commits.out`). Read its files with `git -C <that checkout> show 4011961:<path>`.
   - At 4011961 its three tables are byte-identical to PR #8's.
   - `provenance.json` differs only because b6b4583 (2026-10-26) replaced `n_in_figure` with `n_listed_for_figure` + `n_applied`.
   - **The workflow also writes the full tables back into `F:\seg_boundary_alignment_score\matched_benchmark_tables\`**, so do not run it against the archive. Instead, `verification/s3/rereduce.py` calls the same functions, writes only to a folder you name, and compares the result with the frozen tables:

     ```bash
     cd <bfs-paper-figures checkout>
     uv run --frozen python -I <BFS>/reproducibility/fig2_h2b/verification/s3/rereduce.py $PWD <new folder>
     ```

     On 2026-10-27 all three tables came out **byte-identical**, with 26 of 161 exclusions applied, 39,200 rows, in 25 s (`s3/rereduce.out`).
   - It emits a pandas `FutureWarning` (NaN assigned into a bool column in `join_to_references`). Pandas 3 will raise there, and the figures repo pins `pandas<3`.
7. **Render**: tier 1 above.

**Every number in the S3 legend**, recomputed from the frozen tables (`verification/s3/legend_numbers.py`, output `s3/legend_numbers.out`):

| Legend | Recomputed | Definition that reproduces it |
|---|---|---|
| 4 + 4 stacks; 1,468 and 749 paired nuclei | 4 + 4; 1,468 and 749 | Distinct reference nuclei paired for at least one model |
| −0.25 µm at CNR 10.5 (high, restored) | −0.250 | Median over the four models of the binned signed-offset medians |
| +0.25 µm at CNR 2.5 (high, raw) | +0.250 | same |
| low irradiance between −0.15 and +0.06 µm | −0.149 to +0.063 | same, all low bins and both inputs |
| SA:V ratio 1.33 against 1.10 (low, raw vs restored) | 1.328 vs 1.103 | Pooled median over all four models' paired objects. The median of the four per-model medians gives 1.358, so "(medians of the four models)" does not apply here. |
| lateral \|offset\| 0.31 against 0.22 µm (low) | 0.309 vs 0.216 | Pooled median, as above. The median of models gives 0.308 vs 0.214. |
| 97% / 98% of the ceiling (restored, high / low) | 0.971 / 0.983 (median of models); 0.973 / 0.982 (pooled) | either |
| 97% / 90% (raw, high / low) | 0.966 / 0.905; 0.967 / 0.903 | either |
| 26 debris nuclei excluded | 26 applied of 161 listed | `provenance.json` |
| PSF widths | 0.286 µm lateral, 1.192 µm axial | `provenance.json` |
| bins hold at least 30 objects | minimum n = 30 | `curves.csv`, excluding the ceiling rows |

| S3 output | sha256 (published = rebuilt) |
|---|---|
| `supp_figure_3.pdf` (= `.ai`), 2 pages | `1b5cadaa8b8da7fab40fafbd1f12ef2f73e9caed4036e4b9e4754af8740ace60` |
| `supp_figure_3_page1.pdf`, `_page2.pdf` | `7648e68d…`, `4676cadf…` |
| `supp_figure_3.svg`, `_page2.svg` | differ on every build; identical after `svg_normalize.py` |

### Regeneration on the masks from BFS main defadd9e6 (2026-10-30)

**Scope.** Everything above in this S3 section describes the originally published S3, built on the published
masks, and stays as that run's record. S3 scores Figure 2's masks, so it was regenerated when they were
([`../regen_main/`](../regen_main/README.md#results-of-the-republish-run)). The regenerated S3 is in bfs-paper-figures
PR #17: data `0229359`, rebuild `4171c71`, merged as `4955410`. That merge's `supp_figure_3.pdf` has sha256
`849a29fe…`.

**Tools.** They are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5/` and archived byte for byte in
[`../regen_main/s3s5/`](../regen_main/s3s5/) with a `SHA256SUMS`. The metric is the archived F: script, unchanged
(`boundary_alignment_metric.py`, `414be59f…`;
[`../common/boundary_alignment_original_scripts/`](../common/boundary_alignment_original_scripts/README.md)), run
from its F: location. The figures-repo steps run from a checkout of the PR #17 branch with their module roots
repointed to the `s3s5` folder, so nothing is written to F: or into the repo.

| Step | Tool | What ran | Result |
|---|---|---|---|
| 1. Inputs | `prepare_s3s5.py` (CPU) | Writes `optimized/manifest.json` and `manifest_preharmonization.json`: the published manifests with every reference and prediction repointed to `republish_v5\fig2\<case>\nuclei.tif`, and the images unchanged | 152 mask path checks against the regenerated `source_masks.json` pass. The 64 S5 pre-harmonization masks are not listed there. |
| 2. Per-object metrics (GPU) | `jobs\s3s5.jobs`, rows `S3_A_<stack>` and `S3_B_<stack>`, after the smoke row in `s3smoke.jobs` | `run_matched_benchmark.py <manifest> <out> --gpu --dtype float32 --min-free-gb 60 --search-um 1.5`. The A rows score against the restored image (`matched_benchmark_results\`); the B rows score raw masks on the raw image, with `--image raw --inputs raw` (`matched_benchmark_results_raw_image\`). | 16 jobs, 2026-10-30 10:24–10:46. Each log starts with its environment: `~/miniforge3/envs/bfs2`, Python 3.13.13, numpy 2.4.6, scipy 1.18.0, scikit-image 0.26.0, CuPy 14.2.0 (`s3s5\logs\S3_*.log`). |
| 3. Shape table | `cpu_steps.sh` | `bfs-figures boundary-alignment-shape` code, with `MANIFEST` and `FULL_TABLES` repointed | rc 0 (`logs\shape.log`) |
| 4. Edge ceiling | `cpu_steps.sh` | `scripts/boundary_alignment_shift_ceiling.py` on the CPU, as published, with `ROOT` and `OUT_ROOT` repointed. `SPACING` stays (0.5, 0.1625, 0.1625), as in the published method (discrepancy 11). | 256 runs, rc 0 (`logs\shift_h2b_{a,b}.log`) |
| 5. Exclusions | `prepare_s3s5.py` writes `exclusion_remap_candidates.csv`: for each hand-reviewed exclusion, the new reference label that best overlaps it in both directions | All 26 S3 exclusions are mutual best matches **with the same label id** (IoU 0.993–1.000), and all are retained. The figures repo's `excluded_objects.csv` therefore applies unchanged, and no author decision was needed. |
| 6. Reduction | `reduce.py 2`, from the figures checkout | `boundary_alignment.main(…, ceiling=True, figures=(2,))` with its roots repointed | The three tables in PR #17 are this output byte for byte: `curves.csv` `3f026606…`, `summary.csv` `90ecd246…`, `reference_objects.csv.gz` `e1256547…`. The D: copy's `provenance.json` names `excluded_objects_new_labels.csv` (26 rows for these stacks) instead of the repo's list; both apply the same 26 exclusions. |
| 7. Legend numbers | `legend_numbers.py <figure2 folder>` | The definitions that reproduce every published legend number from the published tables (above) | below |

| Legend statement | Published | Regenerated |
|---|---|---|
| Paired nuclei, high / low | 1,468 / 749 | **1,415 / 642** |
| Signed offset, restored, high, CNR 10.5 | −0.25 µm | −0.25 µm |
| Signed offset, raw, high, CNR 2.5 | +0.25 µm | **+0.24 µm** |
| Low-irradiance range | −0.15 to +0.06 µm | **−0.16 to +0.05 µm** |
| SA:V ratio, low, raw against restored | 1.33 against 1.10 | **1.46** against 1.10 |
| Lateral \|offset\|, low, raw against restored | 0.31 against 0.22 µm | **0.33** against 0.22 µm |
| Share of the edge ceiling, restored, high / low | 97% / 98% | 97% / 98% |
| Share of the edge ceiling, raw, high / low | 97% / 90% | 97% / **89%** |
| Debris nuclei excluded | 26 | 26 |

The figures repo's strict xfail on `test_s3_lists_figure_2s_scored_masks` was removed in `0229359`. S3 now lists the
64 masks Figure 2 scores.

**What remains open.**

- **The edge-ceiling spacing.** The ceiling keeps the published 0.1625 µm XY spacing (discrepancy 11).
- **The exclusion reviewer.** The exclusions were carried over, not reviewed again, so the reviewer stays unrecorded.
- **The metric environment.** Only the regenerated run records its environment; the published run's is still
  unknown.

## Discrepancies between notes and archived files

1. **INDEX.json's note is wrong about the replacements.** It says "S21 records were replaced by validated no-ROI, no-stretch repairs". The archive shows otherwise:
   - 40 cases across 5 scenes were replaced: H-S11, H-S12, H-S15 and H-S21 with no ROI and no stretch, and L-S23 with no stretch only;
   - L-S21 was not replaced.

   regen_test/REPORT.md lists them correctly.
2. **INDEX.json's `source_sha256` is the hash of the LF-normalised CSV.** The files on disk are CRLF.
3. **INDEX "use"** says "main reproduces them bit for bit". That was tested only on main b223645cc, for cpdino/restored, on 3 stacks, via `regen.py` (not `bfs batch`), with an earlier version of the pinned CSV.
4. **The pinned CSV differs from its source only by `seg_tile_grid` and `seg_tile_grid_halo`.** `project_root` and the GPU differ only between jobs, not between pinned and source.
5. **`docs/figure2-3-submission-verification.json` describes an older PDF.** It records the "standard build byte-identical" PDF as `994381c9…`, which is provenance v18. The previous version of this guide reproduced v19 (`11cbbaad…`). PR #8 commits v22–v24 (`9241bcd2…`), which differs from v19 only in panel D's low-irradiance axis.
6. **`render_matched_benchmark.py` differs between F: and the figures repo.** On F: its sha256 is `c236c987…`; in the figures repo it is `d839ee15…` (re-hashed at 958e372ae9 on 2026-10-27). The `panel_tables` function the figure tables use is identical in both. `score_matched_benchmark.py` is identical (`6a028f7e…`).
7. **The high-power project has five file lists with different crop boxes.** Only `file_list_20260420_132929.csv` matches the stacks (S0 checked), and the newest one does not. A coauthor must not take the latest list.
8. **High-power xy voxel size has two values.** It is 0.161888 µm in `study.json` and the figure, but `voxel_xy_um=0.1625` in the project CSV and pinned CSVs.
9. **`figure_2.py`'s own panel table is stale.** It still describes panel D as "high 0–13, low 0–6". The code (`CNR_LIMITS`, since 9e99b9a) draws the low axis 0–5. The legend text does not give the axis range.
10. **The S2 legend's "the main-figure eligibility rules are retained" does not mean the scoring filter.** Neither Figure 2 E/F nor S2 filters labels for display. Re-extracting every section with no filter reproduces both sets of files exactly, and the renderers and the staging script call no `keep_ids` for Figure 2. The ≥ 2,000-voxel, 8-px-border rule applies to scoring only, so the contours shown include labels the scores exclude. The legend may need rewording.
11. **The S3 edge ceiling uses a different high-irradiance xy spacing from the metric it normalises.**
    - `scripts/boundary_alignment_shift_ceiling.py` sets `SPACING = (0.5, 0.1625, 0.1625)` for every stack.
    - `optimized/run_matched_benchmark.py` uses 0.161888 µm for the F2-H stacks.
    - The ceiling's shift-0 term is the main run's own file, but the ±1/±2-px terms for high irradiance were scored at 0.1625 µm, a 0.4% larger pixel.
    - The effect on the published 97% figures was not measured. It does not affect tier-1 or table reproducibility.
12. **The S3 release manifest is mostly Figure 3 material.** `release/manifests/by-figure/supp_figure_3.csv` has 1,331 rows. About 1,246 of them name CAAX or Figure 3 sources, and 321 are `pending_full_hash`. S3 reads only Figure 2 masks and images (step 1 of the S3 section). The rows come from the shared `boundary_alignment` manifest.
13. **"(medians of the four models)" in the S3 legend applies to the signed offsets only.** The SA:V (1.33 vs 1.10) and lateral |offset| (0.31 vs 0.22 µm) numbers reproduce only as pooled medians over all four models' paired objects. The median of per-model medians gives 1.36 and 0.31 vs 0.21.
14. **The earlier `export/run.sh` could not run on a fresh WORKSPACE.** `export()` reads `<destination>/scenes/<id>/`, and the runner never created that folder, so it stopped with `FileNotFoundError`. The runner now links the folder to the archived, read-only scene folders. EVIDENCE's earlier remark that `provenance.json` "differs only in the gz hash" left out the key order.
15. **After the regeneration, two definitions of the S3 raw/low edge-ceiling share disagree** (found 2026-11-12).
    The pooled median over the four models' paired objects is 0.893, which the legend gives as 89%. The median of
    the four models' medians is 0.898, which rounds to 90%. On the published tables they agreed (item 13 and the
    legend table). The legend says "medians of the four models" only for the signed offsets.
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/s3/legend_numbers_figures_main_b9e05d5.out`)

## Gaps

- **The reference is a model prediction.** The curves are agreement with restored cpdino, not accuracy. Restored cpdino is a self-comparison.
- **High-power preprocessing has no recorded BFS version.** Its three run snapshots are pinned, but one run (black reference + z attenuation) is tied to its images by time only, and the file list two of the runs name (`file_paths_20260328_214841.csv`) no longer exists. Low-power preprocessing ran BFS 2.22.3 @ `c5351fe1`. Neither was re-run, so a run from the ND2 files has not been shown to reproduce the input TIFFs. The original ND2 containers are on network shares and were not hashed (`release/manifests/by-figure/figure_2.csv` marks them `unavailable_in_this_environment`). (2026-11-12: the F2-H code has since been identified and re-run on 3 scenes, and main cannot reproduce the published F2-H black reference; see step 1 and the [status section](#status-on-bfs-main-1f79d49aa-2026-11-12).)
- **Mask regeneration is limited.** It was demonstrated only for cpdino/restored on 3 of 50 scenes, on Windows with the original engine, on code before #806. The other 3 engines, raw input and the 40 repair configurations were never re-run. Current main was never re-run. (This was the state on 2026-10-27. All 400 masks were regenerated on BFS main `defadd9e6` on 2026-10-29/30: [`../regen_main/`](../regen_main/README.md#results-of-the-republish-run).)
- **The ROI step ran (`seg_roi_enable=True`) for 360 of the 400 cases.** Later ROI changes on main (#825, #829) alter that step.
- **The training-mask provenance of the checkpoints is unknown.** That covers who made them, how, and whether they were corrected. The scene split itself is recorded: `…\H2B_3D_compare_models_200_epoch\_full\training_set.csv` lists 200 training slices (6,573 objects) from 23 high-irradiance scenes, with S4 and S13 held out in `_full\test\` ([step 3](#3-reference-masks)), so the legend's "23 high-irradiance volumes supplied training slices" holds. Figure 2 scores all 25 high-irradiance scenes, so 23 of them were seen in training. All 25 have a `*_cp_masks.tif` in `…\Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train\`. The split table, `_full\` and the masks are on VAST since 2026-11-17 (`…/model_training_data/H2B_3D_compare/`).
- **The publication code for the masks is not on main.** Earlier on 2026-10-27 it was on no remote at all (`GET repos/derekthirstrup/BFS/commits/ef0a2c2b37f9…` returned 422). It has since been pushed, and it is now the head of branch `archive/fig2-4-ef0a2c2b` on GitHub, which diverges from main at `aa987f199` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`). The local clone `C:\dev\BFS_gui_workstation_handoff\BFS` is an alternate source.
- **S3's GPU metric step was not re-run, and its environment is not recorded.** The per-object CSVs (step 2 of the S3 section), the shift-ceiling CSVs (step 4) and the shape table (step 3) are archived outputs. Only the reduction from them to the frozen tables was re-executed. The runs' Python, NumPy and CuPy versions appear nowhere in the logs. (This is the published run. The 2026-10-30 regeneration re-ran all three steps on the regenerated masks and logged its versions: [above](#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30).)
- **The S3 exclusion review is anonymous in the archive.** `excluded_objects.csv` records review rounds (`round1_blinded`, `round2_blinded`, `pass3_figure2`) but not who reviewed.
- **Byte identity of the artwork depends on the Arial files.** It was shown only with the four Windows Arial files listed in step 0, on WSL.
- **`D:\BFS_tracking_figure` has moved (2026-11-12)** to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`.
  It holds `regen_test` (the harness, its cpdino engine copy, its runs and `REPORT.md`) and the `paper_params` folder
  (the D: copies of the segmentation pins and `INDEX.json`). Every D: path this guide names for them now needs that
  prefix. The pins there still equal the copies in `paper_params/segmentation/`.
- **What is open on current main** is listed at the end of the [status section](#status-on-bfs-main-1f79d49aa-2026-11-12).
