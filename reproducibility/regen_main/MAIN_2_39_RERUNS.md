# Every figure and table on BFS main: `df2b8ce56` (v2.39.0), 2026-10-29 to 10-31, and `1f79d49aa` (v2.41.0), 2026-11-11/12

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

On 2026-10-30 the authors decided that every supplementary figure and table must be reproduced on current BFS main,
not only described. S8, S9 and Table S4 were to be spot checks beside their archived records, and the 1.06-Tvox H200
run stays the record for S9 and Table S4 with no rerun. This page lists, for every item:

- what was rerun, and with which tools;
- the result against the published run, with the numbers taken from each run's comparison output;
- what would change if the item were replotted from the rerun.

**Two groups.**

- **Figures 2–4 and S2–S6.** Their masks were regenerated on main `defadd9e6` (#864) and republished
  ([README.md](README.md#results-of-the-republish-run)). No file under `bfs2/segmentation`, `bfs2/preprocessing`,
  `bfs2/tracking`, `bfs2/io`, `bfs2/utils` or `bfs2/config` changed between `defadd9e6` and `df2b8ce56`
  (`git diff --stat defadd9e6 df2b8ce56 -- <those folders>` is empty), so those masks were current main's on
  2026-10-31. For `1f79d49aa`, see the [update](#update-2026-11-12-reruns-on-bfs-main-1f79d49aa).
- **Everything else.** It was rerun on `df2b8ce56` and compared with the run the published figure plots.

`df2b8ce56` was current main from 2026-10-29 to 10-31, and this page's sections below are the record of those runs.
The [update](#update-2026-11-12-reruns-on-bfs-main-1f79d49aa) gives what changed on main `1f79d49aa`.

## Update 2026-11-12: reruns on BFS main 1f79d49aa

**Main.** BFS main is `1f79d49aa`: release v2.41.0 (`b41d11e6e`) plus a dependency sync (`825ef3e21`) and a docs
regeneration. Neither touches `bfs2/`, `scripts/` or `pyproject.toml`. (The runs' `RUN_INFO.json` files call it
"v2.41.0 + one docs-only commit"; there are two such commits.) The commits since `df2b8ce56` that touch processing
are #872, #873, #877, #879, #880, #882, #893, #894, #897, #900, #902 and #903. `defadd9e6..df2b8ce56` changed
nothing in segmentation, preprocessing or tracking.

**What ran.** On 2026-11-11 four items were rerun on a clean checkout of `1f79d49aa`
(`/mnt/c/dev/bfs_wt_main_1f79d49`; envs `/home/derekt/envs/bfs2-t114` and `bfs2-cp3-t114`) into
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261111`. On 2026-11-12 every guide re-checked its routes against `1f79d49aa` without running
BFS, because a timed benchmark had the machine. The results are in each guide's section "Status on BFS main 1f79d49aa
(2026-11-12)" ([index](../README.md#figure-index)).

| Item | Run on `1f79d49aa` | Result against the published run | Published |
|---|---|---|---|
| S7 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111` (the published run) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7` (a second run, all 38 scored fresh), 2026-11-11, CPU | 34/38 sequences byte-identical to `2f8bea617`. HeLa 02, CE 01, PSC 01 and PSC 02 lose 1–2 daughters each, as on `df2b8ce56`, and the outputs equal the `df2b8ce56` rerun's except the 38 `bfs_params.json`. Mean CLB 0.9357057 → 0.9357010; CLB W/T/L stays 19/13/6. The tables re-derive exactly from the run's scores ([CTC status](../ctc/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | **Republished** in figures #27 (`a503df4`, merged 2026-11-11): `supp_figure_7.pdf` `dca4a478…` |
| Figure 5, Table S3 | `fig5`, cases T3_1–T3_5 as [below](#figure-5-and-table-s3) | Every tracking JSON is byte-identical to the `df2b8ce56` run's: T3_1–T3_3 `912eaaa7…`, T3_4 `e18c98ab…`, and the T3_5 control at `8ec5ffe75` = the published `f662bd0d…`. All 44 Figure 5 numbers are equal. Table S3's rejoin-fix row changes in one column, 36,990 observations against 36,992; the merge-fix (4 columns), rerun (11) and original (11) rows differ, with 16 review items ([Figure 5 status](../fig5_lattice/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | **Republished.** Figures #30 (merged 2026-11-12 as `3fb4b1f`) restages the BFS arm. `figure_5.pdf` is unchanged, and Table S3 changes in that one cell. The other three rows stay on their archived runs, for a human to review |
| S1 | `s1` (compat CSVs, the label-free move, `--force`, `S1_SCHED_GPUS` unset) | Preprocessing is byte-identical to the 2026-10-31 run except `LabelFree_Crop`. The label-free images and masks differ, likely because the fp16 TensorRT label-free engines were built again (plans 35.4 / 35.8 MB against 39.5 / 42.3 MB; same TensorRT, torch, GPU and engine version). That is not proven. T0001 keeps 42/42 nuclei and 59/59 cells (mIoU 0.9952 / 0.9935), but T0004's cells reach F1 0.948. The MegaSeg mask is identical to 2026-10-31's ([S1 status](../supp_s1_labelfree/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | Not republished: S1 stays the 2.34.0 run |
| S10 A/B | `s10`, the October sweep replayed | Attempt 4 is **running** on GPU 0 (started 2026-11-12 09:52 workstation time). Attempts 1–3 (2026-11-11) ran no timed step | — |
| S10 C | not rerun; no local driver makes panel C | On Beaker v2.40.0 (2026-11-11) all 18 exact comparisons change 0 voxels, as published ([performance status](../performance/README.md#status-on-bfs-main-1f79d49aa-2026-11-12)) | — |

**The other items on `1f79d49aa`** (no run on that commit):

- **Figures 2–4, S2–S6, the perimeter review, the graphical abstract, Tables S1–S2.** The `defadd9e6` masks stand
  for main: no commit since `df2b8ce56` changes a `3d_flows` mask, by reading the diffs
  ([README.md](README.md#results-of-the-republish-run)). On the v2.40.0 Beaker image, whose `bfs2/segmentation`
  equals `1f79d49aa`'s, the regen chain reproduced all 400 Figure 2 cases within 0.0013 of every mean and all 400
  Figure 3 cases within 3 cells per stack. Its Figure 4 chain was still running on 2026-11-12.
- **Figure 6.** Published as v23 on 2026-11-12 (figures #28): the masks of the S11 rerun below (`df2b8ce56`),
  tracked on main `f75a19f2c` (#903, `track_reclaim_lag_frames=1`). BFS denoised has TRA 0.991 and BC(2) 0.79
  against the same gold lineage. The 0.73 in the [Figure 6 section](#figure-6--s11-the-organoid-figure) is the
  2026-10-31 rerun, tracked before #903 existed (lag 0). `bfs2/tracking` has no commit after `f75a19f2c`.
- **Figure 1.** Figures #30 rebuilds it byte-identical on the `1f79d49aa` Figure 5 tracking; the division example
  and both of its masks are unchanged. Panels B and C ran on Beaker v2.40.0. Main cannot reproduce panel C's
  published phenotypes, because #893 changes 8 of the classifier's 300 inputs.
- **Figure 7.** Not rerun. No file under `bfs2/features`, `bfs2/io` or the Features page changed between
  `978553873`, which measured the tables, and `1f79d49aa`.
- **S8, S9.** **User decision, 2026-11-12:** S8 and S9 stand as spot checks, and the archived runs remain the
  record. Neither is rerun on main. The spot checks below stand.
- **Table S4.** It follows S8–S10.

**Open on 2026-11-12.**

1. **Republication during the figure freeze.** Figures #30 (Figure 5 / Table S3 from `1f79d49aa`) merged 2026-11-12 as `3fb4b1f`; figures main is frozen for submission. Republishing S1, S10 and Table S4 from `1f79d49aa` is the user's decision.
2. **Table S3's three older rows.** Main gives them other numbers, and their 16 review items need a human before
   any of them is republished.
3. **S1's label-free output.** Two fresh TensorRT builds gave different label-free channels. Bitwise-repeatable
   reruns need the run's TensorRT cache kept with it; the alternative is label-free without TensorRT. The user
   decides.
4. **S10.** Attempt 4's result is pending. S10 C has no route on main; it needs a v2.41.0 Beaker run or a local
   driver. [`s10/compare.py`](s10/compare.py) hard-codes `WT_BFS2 = /home/derekt/bfs_wt/main_now/bfs2/__init__.py`,
   so its 19 "ran bfs2 from main_now" checks fail for any other tree. They failed on Beaker, and they will fail for
   the `1f79d49aa` run unless the path is set.
5. **S7's four changed sequences.** Their cause is not isolated. This page names #849
   (`track_sister_refusion_max_frames`); figures #30's commit message names #848's gap-closing fix (`60d807851`).
   No run separates them. **Closed 2026-12-05:** main without the gap-closing fix, #849 still included, writes the
   `2f8bea617` outputs of the four sequences, so the changes need the fix. #849 was not varied by itself
   ([`../ctc/README.md`](../ctc/README.md#status-on-bfs-main-1f79d49aa-2026-11-12), "Cause").
6. **The published-masks arm of Figure 5.** It matched v33 at `d41ef7154` and has not matched it since
   `df2b8ce56` (T3_4: 72/92 in frozen mode). The commit was not isolated.
7. **Moved inputs.** `D:\BFS_tracking_figure` moved to VAST on 2026-11-09
   ([README](../README.md#the-moved-tracking-folder)). `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/tables3/bin/track_worker.py`,
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s7/run_s7.py` and `spot/bin/*.sh` name the old path. The 2026-11-11 runs used local copies
   under `D:\BFS_repro_main_20261111\_inputs`.
8. **The denoise backend of preprocessing reruns.** The `preprocessing/pins/*_main.csv` pins run the Cellpose 3
   denoise eager (`denoise_use_tensorrt=False`, as the published runs), against the 2026-11-09 rule that reruns
   keep TensorRT. An author decision.

## Shared setup

- **Code.** `/home/derekt/bfs_wt/main_now`, detached at `df2b8ce56` (`git describe --tags`: `v2.39.0-2-gdf2b8ce56`;
  the two commits after the release tag are a dependency sync and a docs regeneration). Every runner checks
  HEAD and a clean tree, and asserts that `bfs2.__file__` is inside that tree before it runs anything.
- **Environments.**
  - BFS: `/home/derekt/envs/bfs2-t114` (Python 3.13.16, torch 2.15.0+cu134, TensorRT 11.4.0.106;
    [`../env/bfs2-t114.pip.txt`](../env/bfs2-t114.pip.txt)).
  - Cellpose 3: `/home/derekt/envs/bfs2-cp3-t114`.
  - CTC scoring and the S3/S5 edge metric: `~/miniforge3/envs/bfs2` (Python 3.13.13).
  - Comparisons that use the figures repo's code: its checkout `/home/derekt/bfs_wt/figures-review`, read only.
- **Machine.** Workstation DT100426, WSL2, AMD Ryzen Threadripper 9970X, 204 GB RAM, 2× NVIDIA RTX PRO 5000
  Blackwell (48 GB), driver 616.92 (`s10/receipt/env.txt`).
- **Scheduling.** All GPU jobs ran through `republish_v5\sched.py`, the Figure 2–4 republish's scheduler. The lists were held in
  `jobs\hold.txt` and released in a chain: S10 alone on the machine (its `S10_zz_queue_hold` row holds the queue
  until `s10\released` exists), then the spot checks, then S11, Figure 5/Table S3 and S1 overnight. S7 ran on the
  CPU beside them. Start and end times are in `republish_v5\sched_log.tsv`.
- **Outputs.** Every run writes only under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/<name>/`. The one exception is
  S9's out-of-core scratch, on WSL ext4, which is deleted after each repeat. Published data, the CTC package and the
  figures repo are read only.
- **Comparisons.** Each `<name>` folder has a `compare.py`, run on the CPU, that reads the published values from
  their frozen files and writes the comparison next to the run.
- **Archived copies.** The scripts, job lists, parameter files and comparison outputs are archived in this repo
  under `regen_main/<name>/`. Each folder's `SHA256SUMS` maps every copy to its original path on D:.

## Summary

| Item | Rerun on main | Tools (this repo) | Result against the published run | If replotted from the rerun |
|---|---|---|---|---|
| Figure 1 | Not as a figure. Panel C's tracking example uses the Figure 5 run, and panel D the S10 table; both were rerun (rows below). Panels B and C (fluorescence, classification) were not rerun. | — | Panel C's tracking input `candidate_tracking_data.json.gz` differs on main (`166c8b40…` → `920d2ed8…`), and `exclusion_transfer.csv` is identical. Panel D draws the S10 segmentation speedups over variant A. In the rerun, B goes from 1.72 to 2.16 and the others move by at most 2.3%. | Panel C's division crops must be re-staged from the rerun JSON before Figure 1 is rebuilt. Whether family 11's division at T104/T105 is unchanged was not checked. Panel D: B's bar grows from 1.72 to 2.16. |
| Figures 2–4, S2, S4, S6, Tables S1–S2, graphical abstract | Regenerated on `defadd9e6` and republished | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/republish_v5/`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish_v5/`, [`fig2/republish/`](fig2/republish/) | Published in figures PR #17 (merge `4955410`) | Already replotted ([README.md](README.md#results-of-the-republish-run)) |
| S3 | Regenerated on the new Figure 2 masks and republished | [`s3s5/`](s3s5/) | Paired nuclei 1,468 / 749 → 1,415 / 642. Raw high-irradiance offset at CNR 2.5: +0.25 → +0.24 µm. Low-irradiance range −0.15..+0.06 → −0.16..+0.05 µm. SA:V 1.33 → 1.46. Lateral \|offset\| 0.31 → 0.33 µm. Raw low share of the ceiling 90% → 89%. | Already replotted ([Figure 2 guide](../fig2_h2b/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30)) |
| S5 and the perimeter review | Regenerated on the new Figure 3 masks and republished; page 3 rescored | [`s3s5/`](s3s5/) | Paired cells 1,739 / 2,921 → 1,734 / 2,851. Shell/whole-cell CNR 1.24–1.39× → 1.25–1.39×. Low roughness −0.010..−0.013 → −0.0095..−0.0115. Human comparison 190–280 → 250–280 nm. | Already replotted ([S5 guide](../supp_s5_cell_boundary/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30)) |
| Figure 5, Table S3 | The four BFS tracking rows, plus a control at the Figure 5 commit | [`tables3/`](tables3/) | Control at `8ec5ffe75` in today's env = the published Figure 5 JSON. On main all 44 Figure 5 legend numbers are equal. The tracking JSON differs (2 detections, links +2/−4, one division swapped). Table S3's "BFS rejoin fix" row differs in 1 column (observations 36,992 → 36,990). | Figure 5 is unchanged. Table S3: the rejoin-fix row changes in one column. The merge-fix, rerun and original rows were made by older code. On main the merge-fix and rerun cases give the rejoin-fix result, and the original row changes in 11 columns (below). |
| Figure 6 (the organoid figure; on 2026-10-31 the draft manuscript moved it to S11, and the merged manuscript keeps it as Figure 6) | Both BFS arms re-segmented and re-tracked; HOCT re-tracked on the new masks | [`s11/`](s11/) | Masks: Dice 0.9994 (raw) and 0.9993 (denoised); objects ≥ 100 µm³ 25,530 → 25,533 and 25,459 → 25,455. BFS on denoised input still has TRA 0.991 and BC(2) 0.73 (`track_reclaim_lag_frames` 0; v23, with #903, gives 0.79). Other headline numbers move by at most 0.03, and the founder counts by up to 6 of 30. | One Results paragraph changes, listed in [Figure 6 / S11](#figure-6--s11-the-organoid-figure) |
| S1 | Preprocessing, label-free prediction, label-free segmentation and MegaSeg, from the raw ND2 | [`s1/`](s1/) | Crop, black-reference medians, raw and black-reference stacks identical. T0001 instance counts identical (42 nuclei, 59 cells); Dice 0.99975 and 0.99973. MegaSeg Dice 0.9966. | Display limits and surfaces shift slightly. One cell label fewer in the drawn plane (41 → 40). |
| S7 | BFS tracking of all 38 CTC sequences | [`s7/`](s7/) | 34/38 sequences byte-identical. HeLa 02, CE 01, PSC 01 and PSC 02 lose 1–2 daughters each. Aggregates move by at most 3.2e-4. | 4 sequences' CLB change in the 4th decimal; BIO W/T/L 17/15/6 → 18/14/6 (2D 7/8/5 → 8/7/5) |
| S8 | Spot check: CE x9, 40 frames, 2 repeats | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/spot/` | Objects per frame identical. Tracks / parent links per tile 527 / 319 against 526 / 318. 15/40 CTC masks identical. Peak RAM and whole-device GPU within tolerance; wall time 7.8% shorter; CuPy pool peak 0.425 against 0.397 GB. | The CE x9 point's tracks and its timing move slightly; the archived S8 stays the record |
| S9 | Spot check: `s1_ds2` / `lat_T0200_xy8` out of core, 2 repeats | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/spot/` | ROI box, stretch, tile count, scratch identical. 1,607 nuclei against 1,606 (mean matched IoU 0.99920). Wall time, RAM and scratch within tolerance. Whole-device GPU 3.79 against 4.49 GB. | Not replotted. S9 stays the archived record, with the 1.06-Tvox H200 point. |
| S10 A/B | The October 22 sweep (A–G, P, P2, Q, R), same steps and order | [`s10/`](s10/) | All 79 exact checks pass; panel A order same. Every inference time is 3–23% shorter. Label counts equal except B cells (237 → 238). | Bars shorten. Legend: E/F 3.18 → 3.26-fold inference and 2.46 → 2.68-fold wall; P2/R 2.29 → 2.27 and 2.10 → 2.11. |
| S10 C | Not rerun | — | — | — |
| Table S4 | Spot check: TRIF x1, 10 frames, in RAM and out of core | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/spot/` | Tracks and CTC masks byte-identical; in RAM = out of core; 272 tracks, 0 parent links. Timing and RSS of the in-RAM run outside tolerance. | Its S8–S10 rows follow those items; the TRIF rows are unchanged except for timings |

## Figure 5 and Table S3

**Run.** Five cases, `jobs\tables3.jobs` (2026-10-31 03:13–04:27). `tables3\bin\run_job.sh <case>` runs
`tables3\bin\track_worker.py` in the case folder. The worker checks the tree, the commit and every input mask's
sha256 against the original run's.

| Case | Masks | Request | Stands for |
|---|---|---|---|
| `T3_1_rejoin_fix_main` | the 2.37.2 re-segmentation | the Figure 5 run's | Figure 5's BFS arm and Table S3 "BFS rejoin fix" |
| `T3_2_merge_fix_main` | same | same as case 1 (a determinism repeat) | "BFS merge fix" |
| `T3_3_rerun_track_main` | same | `bfs batch --stages track` | "BFS rerun" (its tracking half) |
| `T3_4_original_pubmasks_main` | the published (rule E) masks | `bfs batch --stages track` | "BFS original" |
| `T3_5_ctl_rejoin_fix_8ec5ffe75` | the 2.37.2 re-segmentation | the Figure 5 run's, on a `git archive` of `8ec5ffe75` | control: the Figure 5 commit in today's env |

**Comparison.** `tables3\compare.py`, run with the figures checkout's Python, uses only the figures repo's own
code. It writes `tables3\compare\summary.md`, `differences.csv` and `table_S3_main.csv`. Its self-test passes:
`table_s3()` rebuilds the published `table_S3.csv` byte for byte, the scorer reproduces the four published BFS rows
from the archived JSON, and the Figure 5 chain gives 44/44.

**Results** (`summary.md`):

- **The control equals the published run.** `8ec5ffe75` in `bfs2-t114` writes the published Figure 5
  `tracking_data.json` exactly (`f662bd0d…`). So the environment (torch 2.15, TensorRT 11.4, pandas 3.0.6) changes
  nothing here, and every difference below comes from the code.
- **Main gives one answer for the three requests.** Cases 1–3 give one identical JSON (`912eaaa7…`).
- **The Figure 5 run on main.** Against the published JSON, the object graph differs by 2 detections removed
  (2 changed in geometry), links +2/−4 and one division swapped (+1/−1). All 44 Figure 5 legend numbers are equal,
  through the figure's own table chain and through the guard-free path (44/44 each). Table S3's "BFS rejoin fix"
  row differs in one column: `object_frame_observations` 36,992 → 36,990.
- **The older rows.** "BFS merge fix" (4 columns), "BFS rerun" (11 columns) and "BFS original" (11 columns) were
  made by older code. On main each case resolves to the Figure 5 run's request. The "BFS original" row on the
  published masks becomes TP 105 → 106, FN 1 → 0, predicted divisions 106 → 107, recall 0.991 → 1.000, F1 0.991 →
  0.995, later parentless starts 2 → 4, ends without children 6 → 9, track ids 351 → 352.
- **Review items.** The comparison lists 16 advisory items: new parentless starts, new ends without children and
  a reviewed non-cell observation now absent. They must be looked at before any of these rows is republished.
- **Figure 1 panel C** reads the rejoin-fix `candidate_tracking_data.json.gz`, which differs (`166c8b40…` →
  `920d2ed8…`). `exclusion_transfer.csv` is identical. The panel must be re-staged before Figure 1 is rebuilt.

## Figure 6 / S11 (the organoid figure)

**Run.** `jobs\s11.jobs`, 21 jobs, 2026-10-30 22:40 to 10-31 03:26.

- **Why it was rerun.** The published arms (BFS `172e3ef74`, [`../fig6_liberali/`](../fig6_liberali/README.md)) used
  a TensorRT v4 fp16 plan of `liberali_cpsam_v5_epoch_0070`. #864 changed how that plan is made, so both BFS arms
  are re-segmented (including the mitotic correction) and re-tracked, and HOCT re-tracks the new masks.
- **Engine.** One job builds the v5 plan: `2a1535d2…`, 45 s, TensorRT 11.4.0.106.
- **Segmentation.** 16 jobs segment 600 frames per arm.
- **Inputs.** Preprocessing is not rerun. Each job copies the published segmentation inputs and refuses any whose
  sha256 differs from `../fig6_liberali/expected/ft_{raw,denoised}_crop_T0001-0600.sha256`.
- **Runner.** `s11\bin\run_job.sh` → `s11\bin\s11_job.py`.

**Comparison.** `s11\compare.py` (`s11\compare_out\summary.md`, `manuscript_text.diff`):

- **Provenance.** Every receipt names `df2b8ce56`, the same plan and the published inputs.
- **Masks.**
  - Raw: all 600 frames regenerated, none pixel-identical. Objects ≥ 100 µm³ 25,530 → 25,533; 27 published
    and 25 new objects have no partner at IoU > 0.5; mean foreground Dice 0.9994. The count changed on 22 frames
    (largest T125 12 → 10).
  - Denoised: 25,459 → 25,455 objects; 32 and 34 without a partner; Dice 0.9993; the count changed on 24 frames.
  - The ROI box is unchanged on every frame of both arms.
- **Tracking.**
  - BFS raw: tracks 438 → 428, divisions 152 → 148.
  - BFS denoised: tracks 377 → 382, divisions 132 → 133.
  - HOCT raw: tracks 689 → 696, divisions 143 → 146.
  - HOCT denoised: tracks 615 → 617, divisions 121 → 122.
- **Figure.** The published v9 figure pipeline was re-run on the regenerated arms. Of its scored CSVs, 36 are
  identical, 42 changed and 3 differ only in bookkeeping (paths, input hashes, code manifest). The changed data
  feeds panels b–f, the legend and Results text, the supplementary comparison table and the founders table.

Headline numbers, published → regenerated (unchanged values are given once):

| Arm | Detection F1 T12–262 | TRA / BC(2) | Division F1 T13–272 (found/gold, false) | Held-out division F1 T273–400 | Founders T262 / T300 |
|---|---|---|---|---|---|
| BFS denoised | 0.995 | 0.991 / 0.73 | 0.76 (21/27, 7) | 0.76 (14/15, 8) → **0.74 (14/15, 9)** | 23/30 / 20/27 |
| BFS raw | 0.989 | 0.986 / 0.61 → **0.985 / 0.60** | 0.66 (19/27, 12) → **0.64 (19/27, 13)** | 0.59 (13/15, 16) → **0.60 (13/15, 15)** | 13/30 / 13/27 → **10/30 / 11/27** |
| HOCT denoised | 0.992 | 0.986 / 0.51 → **0.986 / 0.54** | 0.67 (19/27, 11) | 0.40 (7/15, 13) → **0.39 (7/15, 14)** | 14/30 / 9/27 → **10/30 / 9/27** |
| HOCT raw | 0.985 | 0.979 / 0.37 → **0.979 / 0.38** | 0.42 (15/27, 30) → **0.43 (15/27, 28)** | 0.32 (6/15, 17) → **0.35 (7/15, 18)** | 16/30 / 12/27 → **10/30 / 8/27** |

**Results text.** One paragraph of the Results text changes (`manuscript_text.diff`):

- the other arms' BC(2) range: 0.37–0.61 → 0.38–0.60;
- division F1: BFS raw 0.66 → 0.64, HOCT raw 0.42 → 0.43;
- held-out division F1: 0.76, 0.59, 0.40, 0.32 → 0.74, 0.60, 0.39, 0.35;
- founders at T262: BFS raw 13 → 10, HOCT 14 and 16 → 10 and 10.

The sentence "BFS on denoised input led every CTC metric (TRA 0.991, BC(2) 0.73 …)" is unchanged. (2026-11-12: the
published v23 reads BC(2) 0.79 in that sentence. Its masks are these, but its tracking ran with #903's
`track_reclaim_lag_frames=1`; this rerun used 0. See [the update](#update-2026-11-12-reruns-on-bfs-main-1f79d49aa).)

**The rebuild stopped at its last step.** `11_revision_deliverables.py` failed: the regenerated arms have no
`code_base_preprocess_segment.txt`, so it raised `FileNotFoundError`. Every earlier step ran, and the figure was
built (`s11\compare_out\v9\figure\fig.pdf`). The diff above covers what the pipeline wrote.

**Published as Figure 6 v23 (2026-11-11).** These masks became the final figure after re-tracking on main `f75a19f2c`
(#903) with v22's `track_reclaim_lag_frames=1`. The tracking ran on the CPU as v22 did; on v22's masks the same code
gives v22's tracks exactly. The v23 build (`v9_main_lag1`) runs every step, including `11_revision_deliverables.py`.
Its numbers are in [`../fig6_liberali/README.md`](../fig6_liberali/README.md) ("Update 2026-11-11").

## Figure S1

**Run.** One job, `S1_tom20_labelfree_rerun`, run by `s1\bin\run_s1.sh` in five steps. It needed two retries,
`s1retry.jobs` and `s1retry2.jobs`; the last ran 2026-10-31 04:28–05:13.

1. Preprocessing, as run 1. The raw ND2 is read from its public S3 URL.
2. Preprocessing, as run 3.
3. Label-free segmentation of T1–T100 (`bfs batch --stages segment`).
4. MegaSeg with the figures repo's runner (a byte copy, `800ed2ad…`). It reads the rerun's denoised C1 T0001, in a
   project of its own, with the published Nellie labels its shape check needs.
5. `s1\compare.py`.

**Parameters.** `s1\bin\make_params.py` writes two sets from the guide's pinned CSVs. Every pinned line is kept byte
for byte except the rows listed, with a reason, in `s1\params\CHANGED_ROWS.tsv`.

- **`params\guide_literal\`** changes only machine paths and the guide's `seg_structure_enable=false`.
- **`params\compat\`**, the set that ran, also restores BFS 2.34.0 behaviour on main, as the Figure 2–4 pins do:
  - `denoise_use_tensorrt=False`: the published Cellpose 3 venv had no TensorRT, so denoise ran eager;
  - `denoise_cudnn_benchmark=false`;
  - `crop_z_scatter_fallback=False` (#788);
  - `zatt_debris_clamp_fit_end=False`, `zatt_debris_area_max_um2=0` and `zatt_time_hi_pct=99.5` (#764);
  - `seg_tile_grid=cellpose` (#806);
  - `seg_roi_extend_dim_edges=False` (#825/#857).

`s1\params\INPUTS.sha256` pins every input, and `s1\bin\receipt.py` checks them before any step runs.

**Inputs.**

- **Black reference.** `br_20260622.nd2` is public at
  `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/28e/25e/983/159/08c/488/045/965/dde/313/4d/br_20260622.nd2`:
  5,118,656,512 bytes, sha256 `6af3118e15267e1734896e199b7d004374255faffbec9ac5090960e0e453812b`. Its per-channel
  median over Z equals the published `br_median_br_20260622_480ae6da.npz` exactly
  (`s1\receipts\prep_dryrun_20261030\input_checks.out`).
- **Raw ND2.** Read from its S3 URL and **not hashed**. `HEAD` gives 75,098,226,688 bytes and ETag
  `"3f387185f8ad3c96a817698d749ebec9-8953"`, as the guide records. Its T0001 C0 stack, cut to the published crop,
  equals the published `Raw_Crop` C0 T0001 (`np.array_equal`; `input_checks.out`).

**Two steps the published run did not record.** The first two attempts found them.

1. **Run 1's label-free outputs had to be removed.** BFS skips label-free prediction when its outputs exist; this
   is unconditional since #85 and was so in 2.34.0. Run 3 therefore can only have rewritten run 1's `LabelFree_Crop`
   C2/C3 after they were removed, and that removal is not recorded. The first attempt's run 3 rewrote 0 files and
   exited 5. `run_s1.sh` now moves run 1's C2/C3 to `LabelFree_Crop_run1/` (it never deletes).
2. **A repeated run 3 needs `--force`.** `bfs batch` keeps per-stage completion checkpoints keyed on the params, so
   the second attempt reported "Stage: preprocess (0 remaining, 1 checkpointed)" and again rewrote 0 files.
   `--force` clears only that checkpoint, and every stage keeps its own skip-if-exists. With it, run 3 rewrote all
   100 C2 and 100 C3 files (`s1\logs\run_compat.log`).

**Found while preparing it.**

- **BFS issue #869 (open on 2026-10-31; closed that day, fixed on main by #872, `fe77caf1f`).** The Cellpose 3 denoise subprocess gets `CUDA_VISIBLE_DEVICES` set to the parent's
  *logical* device index. Under a scheduler or container that restricts the parent's devices, the child therefore
  runs on the wrong GPU. `s1\bin\cp3_python` is a shim that maps the index back onto the scheduler's GPU.
- **Missing packages.** `monai` and `hydra-core` (with `omegaconf` and `antlr4`) are not in `bfs2-t114`. They were
  installed into `s1\pydeps`, which `run_s1.sh` puts on `PYTHONPATH`. `receipt.py` asserts that they import from
  there.

**Result** (`s1\compare_compat\compare.out`: 71 OK, 118 DIFF, 0 MISSING, 27 INFO). 51 of the DIFF lines are receipt
fields: paths, run ids, the S3 URL, the GPU list, the compat rows, and two values main's migration rewrites
(`crop_threshold_mode`, `scene`). The other 67 are the data differences below.

- **Identical.** The crop box (`[0, 71, 31, 772, 42, 743]`), both black-reference medians, and every `Raw_Crop` and
  `BROffsetCorrected_Crop` stack of T1–T6 (file-identical).
- **Z-attenuation.** T0001 is file-identical. T2–T6 differ in up to 0.67% of voxels by at most 3 counts. The
  z-fit and time-model QC tables differ.
- **Denoised C1.** 14–15% of voxels differ (max |Δ| 8,263–12,889 counts; Pearson r ≥ 0.99991).
- **Label-free C2/C3.** 13–18% of voxels differ (mean |Δ| 2.7–5.1; r ≥ 0.999998).
- **Masks, T0001** (the figure's timepoint). Nuclei 42/42, foreground Dice 0.99975, all matched at IoU 0.5 (mean
  0.9986). Cells 59/59, Dice 0.99973 (mean IoU 0.9941).
- **Masks, T2–T6.** Dice 0.9996–0.99977. Cells differ by one object at T3 (52 → 53) and T5 (60 → 59).
- **MegaSeg.** Dice 0.9966 (972,216 against 970,853 voxels). Overview voxels 949,836 → 950,910; detail 14,584 →
  14,583.
- **If replotted.**
  - The brightfield plane is identical.
  - Display limits shift slightly: nuclei 54,262 → 54,258, cells 51,098 → 51,110, TOM20 29,507 → 29,575.
  - Instance counts are equal.
  - Label-free surface vertex counts change by less than 0.02%, MegaSeg's by up to 0.06%.
  - In the drawn plane (z = 45) the cell labels go from 41 to 40.
  - Nellie was not rerun; its published labels are reused.

## Figure S7

**Run.** `s7\run_s7.py all`, on the CPU (`CUDA_VISIBLE_DEVICES=''`), finished 2026-10-30 23:41. It runs four stages:

1. Preflight: pinned hashes of the tree, harness, link models, CTC package and the published S7 references, and
   every input file of the 38 sequences against the package's `data_manifest.sha256`.
2. The 38 tracking commands that `run_bfs.sh --dry-run ctc` prints (PAR=4). Each runs through `s7\guard.py`, which
   asserts `bfs2.__file__` in the process that tracks.
3. Scoring: the package's four `score.sh` commands, py-ctcmetrics 1.3.3.
4. `s7\compare.py report`.

HOCT is not rerun; S7's HOCT column is the published runs.

**Result** (`s7\compare\report.txt`):

- **Outputs.** 34/38 sequences are byte-identical to the S7 run (BFS `2f8bea617`). The other four keep their track
  counts and lose daughters: Fluo-N2DL-HeLa 02 440 → 439, Fluo-N3DH-CE 01 692 → 691, PhC-C2DL-PSC 01 1,326 → 1,324,
  PhC-C2DL-PSC 02 859 → 857.
- **Inputs and models.** All 18,910 input files as fed to the tracker match the manifest, and all 38 link-model
  hashes match.
- **Settings.** The settings hash differs for all 38: main adds 15 parameters and changes the default of
  `seg_use_bfloat16` (True → False). The new tracking ones include
  #849's `track_sister_refusion_max_frames` (absent → 1) and `track_reclaim_stolen_daughters` (False). #849 drops
  divisions whose daughter re-fuses into its sister. It is the likely cause of the four changes, but no run with it
  off isolates that. (Update 2026-12-05: with #848's gap-closing fix taken out of main and #849 left in, the
  four changes are gone: [`../ctc/README.md`](../ctc/README.md#status-on-bfs-main-1f79d49aa-2026-11-12),
  "Cause".)
- **Control.** The original S7 scores rebuild the figures-repo tables with 0 differing cells.
- **Tables from the rerun.** 68 cells differ, in 4 of 38 sequences:

  | Sequence | OP_CLB(0) |
  |---|---|
  | HeLa 02 | 0.962926 → 0.962310 |
  | CE 01 | 0.964615 → 0.964987 |
  | PSC 01 | 0.922166 → 0.922846 |
  | PSC 02 | 0.956634 → 0.956023 |

- **Aggregates.** The BFS means move by at most 3.2e-4 (BC(0): 3D +3.18e-4, 2D −3.16e-4).
- **Win/tie/loss at four decimals.** BIO changes from 17/15/6 to 18/14/6 over all 38 sequences, and from 7/8/5 to
  8/7/5 over the 2D ones. Every other W/T/L is unchanged.
- **Timing** (information only). Tracking summed over the sequences: 2,065 s → 2,195 s.

## Figures S8, S9, Table S4 (spot checks)

**Run.** `jobs\spot.jobs`, 2026-10-30 22:06–22:39.

- **How they run.** `spot\bin\run_s8.sh`, `run_s9.sh` and `run_s4.sh` run each point with the archived harness
  scripts, read only from D:. Their sha256 are pinned in `spot\bin\common.sh` and equal
  `../performance/verification/run_scripts.sha256`.
- **Gates.** An idle gate runs before every timed repeat, and `guard.py` samples the whole-device GPU every 200 ms.
- **Comparison.** `spot\compare.py` writes `spot\compare\compare.md` and `compare.json`: PASS 29, FAIL 12,
  INVALID 3, INFO 2.
- **Tolerances.** Each is the spread of the archived same-code repeats of that point, shown beside the verdict. A
  timed row is INVALID when the machine's mean load1 was 4 or more.

**S8 (A–I: CE x9, sequence 01, 40 frames; plotted point `scaling2/runs/bfs_ce9`, `11d392c0e`).**

- **Exact checks that differ.**
  - Tracks / parent links per tile: 527 / 319 against 526 / 318.
  - `res_track.txt` differs (4,743 against 4,734 lines). The archived file is byte-identical in all three archived
    runs of this point, including `2f8bea617`.
  - 15 of 40 CTC masks are array-identical.
- **Exact checks that pass.** Objects per frame are identical (sum 108,243), and the two reruns are byte-identical
  to each other.
- **Timing and memory.**
  - Wall time 76.94 s against 83.44 s (×0.922): outside ±5.1%.
  - Peak RAM 2.89 against 2.83 GB: within tolerance.
  - CuPy pool peak 0.425 against 0.397 GB: outside tolerance. The archived value is deterministic for one code
    path.
  - Whole-device GPU over idle 1.54 = 1.54 GB.
- **Cause.** Main's tracking defaults changed after `2f8bea617`. The spot run records the app defaults: 53 new, 1
  gone, 8 changed against `11d392c0e`, and #849 is among the new tracking code. The cause of the extra track was not
  isolated.

**S9 (row `s1_ds2`, `lat_T0200_xy8`, out of core in WSL; plotted point `ooc__s1_ds2__lat_T0200_xy8__OOC__trt16`,
`fb976f7e7`).**

- **Identical.** The input volume (535,674,131 bytes), the nuclear weights (`614022963be8…`), the ROI box
  (`0, 351, 22, 951, 38, 2018`), the intensity stretch (0–6746), the network tile count (19,814) and BFS's scratch
  allocation (12.11 GB). The two reruns' masks are identical to each other.
- **Nuclei.** 1,607 against 1,606. All 15 archived runs of this volume give 1,606.
- **Agreement with the archived mask.** All 1,606 archived labels are matched both ways, with mean matched IoU
  0.99920. The archive's own agreement between its WSL-built and Windows-built engines is 0.99928, so this check is
  marked FAIL.
- **Within tolerance.** Wall time 385.6 against 388.1 s, peak RAM 16.49 against 16.41 GB, scratch 12.50 GB.
- **GPU.** Whole-device GPU over idle 3.79 against 4.49 GB: outside tolerance. It depends on the engine; the
  TensorRT static memory is 1.128 GB archived and 1.004 GB now.

S9's 1.06-Tvox H200 point (Beaker, BFS `4b66ae47c`, #851, on main before #864) is the record and was not rerun.

**Table S4 (TRIF x1, sequence 02, first 10 frames, `trif_x1n10_off` / `_on`; archived `dff9f7f9d` and
`2f8bea617`).**

- **Exact, and all pass.** `res_track.txt` is byte-identical (`4fd4cdd6f196`) both in RAM and out of core, as in all
  four archived runs. 272 tracks and 0 parent links; 10/10 CTC masks identical; in RAM = out of core.
- **In-RAM run.** Wall time 143.42 against 163.05 s (×0.880) and peak tree RSS 2.52 against 2.11 GiB (×1.194):
  both outside tolerance. GPU 0.75 = 0.75 GB.
- **Out-of-core run.** INVALID: the machine's mean load was 4.3. It would pass: 225.77 against 224.40 s, 3.34
  against 3.29 GiB, 0.42 = 0.42 GB.

Table S4's other rows are S8–S10's source tables and follow those items.

## Figure S10 A/B

**Run.** `s10\run_s10.sh`, one job (`jobs\s10.jobs`), 2026-10-30 19:33–22:06, alone on the machine (GPU 0).

**What the published S10 plots.** Since figures PR #15 (`a07d6f8`, merged before PR #17), S10 A/B and Figure 1D plot
the **October 22 run**:

- folder `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022`, BFS `2f8bea617`, native Windows;
- archived in the figures repo as `data/performance/october_2026/`;
- the August 2.31.2 table is kept as `results_august_2026.csv`.

On 2026-10-31 the [performance guide](../performance/README.md#s10-ab-single-stack-throughput-2026-08-26) still
described the August run. Its 2026-11-12 status section names the October run as the published one. This rerun replays the October one: the same `driver.sh` steps in the same order, the same variants,
the same `scripts/benchmark_performance.py` (byte-identical between `2f8bea617` and `df2b8ce56`), the same base
parameters and inputs, one GPU, one step at a time, and the same 120 s idle gate before every step.

**What is different, and recorded in `s10\receipt\`.**

- **Code.** `df2b8ce56` instead of `2f8bea617`.
- **Platform.** WSL2 and `bfs2-t114` (torch 2.15.0, TensorRT 11.4) instead of native Windows (torch 2.14.1,
  TensorRT 11.1).
- **Paths.** Windows paths in the base CSV and file list are rewritten (`base_rewrites.tsv`).
- **Working disk.** The project is on WSL ext4.
- **Engine cache.** A fresh TensorRT cache, so the warm-up and R-build steps really build.
- **ND2 files.** The raw and black-reference ND2s were staged from `\\allen` to D: and hashed
  (`s10\inputs\nd2.sha256`):
  - `3500008816_20260624_B2_1.nd2`: 3,469,488,128 bytes, sha256 `1d62ff83ecdc2276d9903031188af698e1555f38d1ea2a4463f262ace0d2e210`;
  - `br_20260622.nd2`: `6af3118e…`, the same file as S1's black reference.

  They are opened only for metadata: the raw, black-reference and z-attenuation outputs exist and are skipped,
  outside every timed span, as in October.
- **Inputs.** The C4/C5 inputs have the hashes the guides record (`57914aa8…`, `fd68346a…`).

**Result** (`s10\compare\compare.out`, `verdict.json`).

- **Tolerance.** The tolerance for a quantity is the largest relative difference between the published run's two
  repeats of any configuration: segmentation inference 1.24%, denoise inference 1.44%.

| Variant | Inference s, published → rerun | Change | Labels nuclei / cells |
|---|---|---|---|
| A (Cellpose default) | 1,542.16 → 1,486.13 | −3.6% | 193 / 238 equal |
| B (bf16) | 897.59 → 687.10 | −23.5% | 193 equal / 237 → 238 |
| C (ROI) | 1,382.24 → 1,332.07 | −3.6% | equal |
| D (2× downsample) | 282.15 → 272.45 | −3.4% | equal |
| E (ROI + 2×) | 172.48 → 166.78 | −3.3% | 181 / 198 equal |
| F (TensorRT, ROI + 2×) | 54.30 → 51.15 | −5.8% | 181 / 198 equal |
| G (TensorRT only) | 495.65 → 469.61 | −5.3% | equal |
| P denoise, cold PyTorch | 74.82 → 59.38 | −20.6% | — |
| P2, warm PyTorch | 69.51 → 57.22 | −17.7% | — |
| Q, bf16 | 62.02 → 58.46 | −5.7% | — |
| R, TensorRT (mean of R, R2) | 30.34 → 25.20 | −16.9% | — |

- **Exact checks.** All 79 pass: every row succeeded with the intended backend, and repeats and engine-build runs
  are array-identical. Panel A's order, slowest first, is the same: A, C, B, G, D, E, F.
- **Timings.** Every inference time is shorter than published and outside the 1.24% / 1.44% repeat tolerance. The
  wall times of A and C–G are within the wall tolerance, which is wider (13.7%, from F's repeats); B and the
  denoise wall times are outside it.
- **Legend ratios.**

  | Ratio | Published | Rerun | Verdict |
  |---|---|---|---|
  | E/F inference | 3.18 | 3.26 | +2.7%, outside the 2.48% band |
  | E/F wall | 2.46 | 2.68 | within |
  | P2/R inference | 2.29 | 2.27 | within |
  | P2/R wall | 2.10 | 2.11 | within |

- **Speedups over A.** B 1.72 → 2.16; Q 1.21 → 1.02; R 2.47 → 2.36.
- **Masks against October's run 1.** A, C, D and E are array-identical. B, F and G are not, with F1 1.0, except B
  cells 0.9937 (237 against 238).
- **Denoised outputs.** R is identical. P and Q differ (Pearson r ≥ 0.99999).

S10 C (the 10-13 TensorRT rebuild checks) was not rerun.

## The same routes on Beaker (2026-10-31 to 11-01)

The guides' Beaker routes ran on the image of `df2b8ce56` and were compared with the workstation runs on this page:
Figure 2, 3 and 4 segmentation (one group each, plus F3-L-S14/S24), S10 A variant F, all three S1 runs, Table S3's
rejoin fix, and Figure 6 (the window and the full denoised arm). The results, the failed attempts and every row
changed from the guides' commands are in [`beaker/README.md`](beaker/README.md). In short:

- CPU stages are voxel-identical: crop, black reference, z-attenuation, raw extraction.
- Tracking is byte-identical: Table S3's `tracking_data.json` and all 200 tracked masks.
- GPU stages differ slightly, because the L40S builds its own TensorRT engines, by about as much as two workstation
  runs differ. Examples: Figure 3, 11,288 of 11,289 cells matched; Figure 6, 25,815 of 25,836 masks and 99.36% of
  matched objects on their track's majority mapping, against 98.12% between the published and the workstation run.

## Commands

All from the folder named, on the workstation. Each run checks its own preconditions and refuses to start
otherwise.

```bash
R=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5
# GPU jobs: add the list to the scheduler (or run a row's command with one GPU visible)
cd $R && python sched.py                  # runs jobs/*.jobs in priority order; lists named in jobs/hold.txt wait
# comparisons (CPU)
cd $R/tables3 && /home/derekt/bfs_wt/figures-review/.venv/bin/python -B compare.py
cd $R/s11     && python compare.py
cd $R/s1      && /home/derekt/envs/bfs2-t114/bin/python compare.py --rerun $R/s1/project \
                   --megaseg $R/s1/megaseg_project --out $R/s1/compare_compat --timepoints 1-6
cd $R/s7      && ~/miniforge3/envs/bfs2/bin/python -I run_s7.py all      # track + score + report
cd $R/spot    && /home/derekt/envs/bfs2-t114/bin/python compare.py
cd $R/s10     && python -I compare.py                                     # --selftest: reduce October itself
```
