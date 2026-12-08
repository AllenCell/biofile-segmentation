# BFS vs HOCT on the Cell Tracking Challenge: how to reproduce the benchmark

This folder rebuilds the paper's CTC linking benchmark from the downloaded data: 38 CTC training
sequences (19 datasets × 01/02) in the paired table, plus the held-out Fluo-N3DL-TRIF 01/02. Both
trackers link **the same detections**: the CTC silver-truth segmentation (`ST`), or the GT tracking
markers (`TRA`) for datasets that ship no ST. Their results are scored with py-ctcmetrics 1.3.3.

| Step | Script | Published equivalent (copies in `original_scripts/`) |
|---|---|---|
| 1. data | `datasets.csv`, `data_manifest.sha256` | `CTC/download*.sh` |
| 2. BFS | `run_bfs.sh [ctc\|trif]` | `work/regress.sh <tree> combined_r6 0 exp/r5_model/lodo` and `final_trif_merged/run.sh` |
| 3. HOCT | `run_hoct.sh [ctc\|trif]` | `tools/final_pass.sh`, `dev2d/chain.sh`, `tools/hoct_final_heldout.sh` and `final_trif/run_hoct.sh` |
| 4. scores | `score.sh bfs\|hoct [ctc\|trif]` | the score loop in `regress.sh`, `tools/score_heldout.sh` and `work/score_trif_compact.sh` |
| 5. tables | `build_tables.py` | sections 2–3 of `ctc_review_v2_2026-09-29/build_tracking_benchmark.py` |

The benchmark runs headless only. See [Run it yourself](#run-it-yourself-gui-and-headless) and
[No GUI path](#no-gui-path) for why.

The drivers are shell scripts. Call them as `bash <script>` from this folder: a fresh clone of the BFS repo
(`core.filemode=false`) does not keep their executable bit.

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
| Figure S7 | `bfs-figures supp-figure-7`, 14 s; with the comparison: `verification/s7/tier1.sh` | `verification/s7/tier2_checks.sh` (CPU, about 3 min) and the `supp_figure_7` stager on the main `1f79d49aa` harness run `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7` (with `handoff.csv`; its CTC image and mask hard links were not copied, they are the public CTC data). The S7 run of record is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111`. Figures #30 staged it from the workstation copy, and #33 made the stager write the dataset the figure reads | Harness `run_bfs.sh ctc` (CPU by design) on the public CTC data (`original_scripts/data__CTC_download*.sh`); HOCT with `run_hoct.sh`; Beaker `s7_ctc`. All 38 sequences are needed |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/supp_figure_7.pdf` = `.ai` | `dca4a4783286f9dbe04ed72c04fa3ec94987d5c8b47970bebb964ca07182758b` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For S7: `s7_ctc` was collected on 2026-11-10 as described below; its post step exited 1. Those results have not been compared in this guide yet.

> **Update 2026-12-05.** The cause of the four changed sequences is now known: #848's gap-closing fix (without it, main writes the `2f8bea617` outputs). The "Cause" bullet and the first item of "What remains" below were rewritten on that date; the rest of the section stands as written on 2026-11-12.

BFS main is `1f79d49aa`: v2.41.0 plus one docs-only commit. This section covers Figure S7. Evidence is in
`EVIDENCE.md`, last section. Where a later section calls `df2b8ce56`, `f30b1d277` or `d41ef7154` "current main",
that was main on the date it gives.

### What S7 is built from now

Figures #27 (merged as `a503df4`, 2026-11-11) republished S7 on BFS main. On figures main `b9e05d5`:

- **The file.** `figures/supp_figure_7.pdf` is `dca4a478…`.
- **The BFS column.** It is a run of this package's `run_bfs.sh ctc` at BFS main `1f79d49aa`: 2026-11-11, CPU,
  `PAR=4`, `~/miniforge3/envs/bfs2`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111`. Its tables and `run.sh` are in
  `data/ctc_review_2026-11-11_main/` there.
- **The HOCT column, and panels C and D,** are unchanged: the published HOCT runs and the transcribed hidden-test
  scores.
- **The previous S7.** "Figure S7 (bfs-paper-figures PR #8)" below describes it: BFS `2f8bea617`, `9e30fe8c…`.

**How the run differs from `2f8bea617`.**

- **Outputs.** 34 of 38 sequences export byte-identical masks and lineage. Their scores were reused after the
  ground truth was checked against `data_manifest.sha256`.
- **The four that changed** were scored fresh with py-ctcmetrics 1.3.3. They keep their track counts and lose
  daughters: Fluo-N2DL-HeLa 02 440 → 439, Fluo-N3DH-CE 01 692 → 691, PhC-C2DL-PSC 01 1,326 → 1,324 and PhC-C2DL-PSC
  02 859 → 857.
- **Cause.** #848's gap-closing fix: gap closing no longer extends a track past its own division. It is on main as
  `60d807851` (2026-10-28, first released in v2.38.0; `4cb622581` on the PR's branch). CPU runs of 2026-12-05
  isolate it:
  - Main `8a67368df` writes the same CTC export, `tracking_data.json` and tracked masks as the `1f79d49aa` run, on
    38/38 sequences.
  - Main `8a67368df` with `bfs2/tracking/gap_closing.py` put back to its content before #848, and nothing else
    changed, writes the `2f8bea617` CTC export of all four sequences byte for byte: `res_track.txt` and every
    `mask*.tif` (92 in Fluo-N2DL-HeLa 02, 195 in Fluo-N3DH-CE 01 and 300 in each PhC-C2DL-PSC sequence). Only the
    two settings records in each result folder, `bfs_params.json` and `run_config.json`, differ.
  - Between those two, the fix removes 3 lineage edges and adds 2 in Fluo-N2DL-HeLa 02 and in Fluo-N3DH-CE 01,
    removes 12 and adds 10 in PhC-C2DL-PSC 01, and removes 6 and adds 4 in PhC-C2DL-PSC 02. With the fix, 37 of
    the 92 masks, 170 of the 195, 237 of the 300 and 281 of the 300 keep the `2f8bea617` bytes, in that order.

  The run without the gap-closing fix still has #849 (`track_sister_refusion_max_frames` at its default, 1) and
  every other change made since `2f8bea617`, and it reproduces `2f8bea617`: together those changes leave the four
  sequences as they were, and the difference needs the gap-closing fix. No run varied #849 by itself, with or
  without the fix. The 2026-10-30 record
  ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-s7)) and figures #27's data README
  had called #849 the likely cause; figures #30's commit message named the gap-closing fix.
- **Settings.** Main's defaults differ from `2f8bea617`'s by 59 settings, the same in every sequence: 58 added rows,
  and `seg_use_bfloat16` True → False, which tracking does not read.

| Group | n | BFS CLB (`2f8bea617` → `1f79d49aa`) | HOCT CLB | CLB W/T/L |
|---|---:|---:|---:|---:|
| All | 38 | 0.9357056575 → 0.9357010460 | 0.9320196083 | 19/13/6 (unchanged) |
| 3D | 18 | 0.9515667911 → 0.9515874674 | 0.9448240886 | 10/7/1 |
| 2D | 20 | 0.9214306373 → 0.9214032667 | 0.9204955759 | 9/6/5 |

- **Other metrics.** BIO W/T/L goes 17/15/6 → 18/14/6 over all 38 sequences, and 7/8/5 → 8/7/5 over the 2D ones.
  The BFS means move by at most 3.2e-4.
- **Panel E.** Only the three BC(0) BFS means change at four decimals.
- **PSC 01.** CLB is now 0.922846.

### The reruns on main, and what changed since `df2b8ce56`

- **A second run on `1f79d49aa`** is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7`, `run_s7.py all`, 2026-11-11. It used the same
  harness through `guard.py`, tracking in `/home/derekt/envs/bfs2-t114`, and all 38 sequences scored fresh with
  `~/miniforge3/envs/bfs2`.
  - **Against the `df2b8ce56` rerun of 2026-10-30:** 9,531 of 9,569 output files are byte-identical. The other 38
    are each sequence's `bfs_params.json`, which holds the rows main added.
  - **Against the published S7:** its tables equal the published S7 tables value for value.
- **Commits since `df2b8ce56`.** The only tracking commit is #903 (`f75a19f2c`). It adds `track_reclaim_lag_frames`
  with default 0, the earlier behaviour. The harness `scripts/benchmark_ctc_tracking.py` is unchanged
  (`e8d1c047…` on main), and so are `scripts/train_tracking_scorer.py` and the shipped
  `bfs2/tracking/models/tracking_scorer.json` (`7c8158a6…`).
- **Beaker.** The regen queue's `s7_ctc` ran on image v2.40.0 (`af631657c`, 2026-11-10): the same four changes and
  the same aggregates (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_s7_ctc_v2.40.0/post_s7_score_r2`).
  Its first post stopped on a link-model path that the report could not resolve. The second post
  (`post_s7_score_r2`) exited 0.

### `D:\BFS_tracking_figure` has moved

On 2026-11-09 the folder went to the VAST archive, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`,
and D: no longer has it. The `/mnt/d/BFS_tracking_figure` paths of this guide are now given at that folder; the
recorded tables still name the D: path. For this package that affects four things:

- **TRIC.** The two Fluo-N3DL-TRIC rows of `datasets.csv` record `ctc_root_published` as
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/CTC/heldout`, which is where they were run, and it stays that way. Set `TRIC_ROOT` to
  a copy instead: `D:\BFS_regen_inputs_20261111\CTC\heldout` and
  `D:\BFS_repro_main_20261111\_inputs\BFS_tracking_figure\CTC\heldout` hold one each, every file equal to
  `data_manifest.sha256`. Or download Fluo-N3DL-TRIC again (step 1). A scorer that reads `ctc_root_published`, such
  as the figures repo's `scripts/score_ctc_reusing_identical.py`, needs that column rewritten, as figures
  `data/ctc_review_2026-11-11_main/run.sh` does with `sed`.
- **The published BFS run and the TRIF scores.** `exp/combined_r6` (the published BFS run) and `trif_compact/` (the
  TRIF scores) are on the archive. A copy of `trif_compact/out/*/scores.csv` is under
  `D:\BFS_repro_main_20261111\_inputs\BFS_tracking_figure\trif_compact`.
- **The 2026-10-22 S7 run.** `supp7_validation_20261022` is copied to
  `D:\BFS_regen_inputs_20261111\supp7_validation_20261022` (its score files equal `source_audit.json`).
- **Scripts with D: defaults.** `verification/s7/tier2_checks.sh`, `verification/s7/reuse_vs_previous.py` (which
  takes the two folders as arguments) and `verification/check_dryrun.sh` default to the old D: paths. The new
  `verification/s7/tier2_main.sh` defaults to the local copies.

### Checks run here (2026-11-12, CPU)

- **`verification/s7/tier2_main.sh`.** It checks the S7 now published against its run
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier2_main_1f79d49aa.out`):
  - the four source score files equal the figures repo copies and `source_audit.json`;
  - `build_tables.py` on them, with the published HOCT and TRIF scores, reproduces `paired_scores.csv` exactly and
    `metric_summary.csv` to 3e-16;
  - the negative control fails as it should: the 2026-10-22 scores differ in 42 summary cells.

  The second `1f79d49aa` run gives the same table values. Its score files differ in bytes, because all 38 were
  scored fresh.
- **Model and script hashes.** `models/SHA256SUMS` gives 13/13 OK. The shipped `tracking_scorer.json` on main is
  `7c8158a6…`, and the 18 `original_scripts/` copies are all OK.

### Route status (2026-11-12)

| Route | Tier | Status on `1f79d49aa` | Evidence |
|---|---|---|---|
| S7 build from frozen tables (`bfs-figures supp-figure-7`, `verification/s7/tier1.sh <figrepo> <figrepo>/figures`) at figures `a503df4` or later | 1 | valid_static | Expected `dca4a478…`, the #27 build record (built at `ba49365` from a clean tree). Not rebuilt here: no rebuilds while a figure freeze is considered. At `958e372ae` the same script gives the previous S7, `9e30fe8c…` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier1.out`) |
| Tables from the run's scores (`verification/s7/tier2_main.sh`) | 1 | verified_on_main | PASS, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier2_main_1f79d49aa.out` |
| BFS tracking + scoring (`run_bfs.sh ctc`, `score.sh bfs ctc`, `build_tables.py`) | 2 (harness) | verified_on_main | Two runs on 2026-11-11 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111`, the published one; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7`). Both give the published tables. Set `TRIC_ROOT` to a copy (above) |
| Beaker `s7_ctc` | 2 | verified_on_main | Ran 2026-11-10 on image v2.40.0, with the same four changes and the same aggregates as main. A new plan fails: its `CTCD` input (`/mnt/d/BFS_tracking_figure/CTC/heldout`) moved |
| HOCT column (`run_hoct.sh`, `score.sh hoct`) | 2 | valid_static | Not rerun; the published HOCT runs stay the record. HOCT does not depend on BFS |
| LODO models (`train_tracking_scorer.py label`, `train`) | 2 | valid_static | `train` was byte-identical on 2026-10-27, and the script is unchanged on main. `SHA256SUMS` 13/13 |
| GUI | 2 | not_available | No CTC mode in the app ([No GUI path](#no-gui-path)) |
| `bfs batch` / Beaker `bfs batch` step | 2 | not_available | Every CTC number comes from the harness |
| Staging a run folder for the figure (figures #29 `scripts/stage_s7_from_run.py`) | build | verified_on_main | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7/handoff.csv` names the 38 projects. #30 staged that run, and its `supp_figure_7.pdf` is main's `dca4a478…` (`5895d72`; the PR is open) |

**What remains.**

- **The four changed sequences.** Closed on 2026-12-05: the changes disappear when #848's gap-closing fix is
  taken out of main, with #849 left in ("Cause", above). #849 was not varied by itself. The fix has no setting,
  so a BFS from `60d807851` on cannot write the `2f8bea617` outputs of these four sequences. To re-make the
  previous S7, check out its own commit, `2f8bea617`.
- **Tier 1 for the current S7** was not re-run here.
- **The Beaker plan** names a moved TRIC path (`../regen/`).
- **HOCT** was not rerun.
- **The commits behind the September tables.** `175cfb187` and `dd9e9218`, behind the published September CTC
  tables, are still local only.

## Figure S7 (bfs-paper-figures PR #8)

**This section describes S7 as published until 2026-11-11** (BFS `2f8bea617`, `9e30fe8c…`). Since figures #27,
figures main carries S7 on BFS main `1f79d49aa` (`dca4a478…`); see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

Figure S7 ("Local CTC tracking comparison and published context", related to Figure 5) is this
benchmark's 38-sequence paired table. It is built by bfs-paper-figures PR #8 (head `958e372ae`),
`src/bfs_figures/library/visualize/ctc_detail.py`, from three inputs:

| Panels | Data in the figures repo | Where it comes from |
|---|---|---|
| A, B (per-sequence CLB), E (nine-metric means) | `data/ctc_review_2026-10-22_current/paired_scores.csv`, `metric_summary.csv`, `source_audit.json` | The BFS column is a run of this package at BFS **`2f8bea617`** (main, PR #842), 2026-10-22. The HOCT column is the published HOCT runs, unchanged |
| C, D (published hidden-test CLB) | `data/related_supplements/published_panel_scores.csv` (sha256 `4b43b011…`) | Transcribed from the CTC public workbook (Trackastra, ByoTrack, 2025-01-31) and HOCT preprint Table 6 (arXiv 2607.11754). It is byte-identical to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure/ctc_review_v2_2026-09-29/published_panel_scores.csv`. Sources: `…\inputs\published_ctc_all_dataset_scores_2025-01-31.csv` (`a606cbd3…`) and `published_hoct_dataset_scores_2026-07-13.csv` (`c8d80783…`) |

**Tier 1** (CPU, about 30 s, no CTC data):

```bash
cd "$FIGREPO" && git checkout --detach "$FIGREPO_COMMIT" && uv sync --frozen --extra images && uv run --frozen --extra images bfs-figures supp-figure-7
bash <BFS checkout>/reproducibility/ctc/verification/s7/tier1.sh "$FIGREPO" "$FIGREPO"/figures     # compare with the published files
```

S7 does not need scikit-image, and it builds the same bytes either way. A plain `uv sync --frozen` would
uninstall scikit-image, which the Figure 1–4, S2–S6 and abstract builds in the same checkout need, so the extra is
synced here too. `tier1.sh` does the same, and runs its SVG check with `<figrepo>/.venv/bin/python`.

Expected at `FIGREPO_COMMIT`: `supp_figure_7.pdf` and `.ai` have sha256
`dca4a4783286f9dbe04ed72c04fa3ec94987d5c8b47970bebb964ca07182758b` (the S7 published since figures #27). The S7 this
section describes was `9e30fe8cbe21caca2329148aa28a932f9250e8910bdf52d135bfaf870c7f5d98` (a past check).
The SVG differs only in its timestamp and matplotlib's random ids (293). Result 2026-10-27:
**byte-identical**, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier1.out` (re-recorded after the `--extra images` change, with the
checkout path written as `<figrepo>`; uv chose Python 3.13.14). The same font caveat as Figure 5 applies
(`../fig5_lattice/README.md`, Tier 1). The build refuses to plot unless `source_audit.json` records
38 completed sequences, `success` and `settings_match_previous`.

**Tier 2: the 2026-10-22 BFS run.** It was the step 3 command of this README, run with `run_bfs.sh ctc`
from this folder, through
`data/ctc_review_2026-10-22_current/run.sh` in the figures repo:

- BFS tree: a clean detached checkout of `2f8bea617`. `run.sh` names the local checkout
  `/home/derekt/bfs_wt/ctc_s7_20261022`; any clean checkout of that commit is equivalent.
- Python: `~/miniforge3/envs/bfs2`.
- Settings: `CUDA_VISIBLE_DEVICES=''`, `PAR=4`, `TIMEOUT=21600`, `THREADS=3`.
- Data: `DATA_ROOT=/mnt/f/BFS_tracking_figure/CTC` and `TRIC_ROOT=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/CTC/heldout`.
- Output: `OUT=/mnt/d/BFS_tracking_figure/supp7_validation_20261022`.
- Driver: `run_bfs.sh` was last changed in `872929ce1` (2026-10-22 11:04), before the run's logs (14:15–14:31).
  Whether the working tree held uncommitted edits at run time is not recorded.

Nothing upstream of tracking was rerun: the detections (ST, or TRA markers), the images and the LODO
models are those of the published benchmark. The harness `scripts/benchmark_ctc_tracking.py` has
sha256 `e8d1c047…`, the value `source_audit.json` records.

Scoring then went through the figures repo's `scripts/score_ctc_reusing_identical.py`, against the previous
run `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu` (main `d41ef7154`):

- A sequence whose result masks and `res_track.txt` were byte-identical to the previous run, and whose GT
  matched `data_manifest.sha256`, reused its score. That was 37 sequences.
- PSC 01 changed, and was scored fresh with py-ctcmetrics 1.3.3.

`run.sh` calls that script from a temporary worktree that no longer exists, so the file that ran cannot be
checked, and no receipt records its sha256. The figures repo's copy, `scripts/score_ctc_reusing_identical.py` (sha256
`3d950ed6…`), was committed in `d64eef6` at 14:34:43, about three minutes after the score files were written
(14:31:31). That it is the same file is **not known**. What the script was meant to produce was checked instead:

- the 37 reused rows equal the previous run's rows exactly, once the scorer's own pandas round trip is applied
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/reuse_vs_previous.out`);
- PSC 01, the one fresh score, re-scores exactly (check 3 below).

`scripts/audit_ctc_validation.py` and `scripts/stage_current_ctc_review.py` then wrote the frozen tables.

To reproduce the BFS column from scratch, run this README's steps 3 and 5 with `BFS_TREE` at `2f8bea617` (for
the S7 published since 2026-11-11, at `1f79d49aa`, with `TRIC_ROOT` set as [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12) says).
Scoring all 38 takes about 48 min on CPU. `build_tables.py` then gives the S7 values, but in its own
layout: `sequence` is `01` there and `1` in the figures repo, and `metric_summary.csv` has three extra
columns. Compare the two with `verification/s7/compare_s7_tables.py`.

**Checks run 2026-10-27** (`PY=<bfs2 python> bash <BFS checkout>/reproducibility/ctc/verification/s7/tier2_checks.sh <figrepo> <new dir>`,
output `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier2_checks.out`, about 3 min, CPU; and
`<bfs2 python> -I <BFS checkout>/reproducibility/ctc/verification/s7/reuse_vs_previous.py`, output
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/reuse_vs_previous.out`, seconds):

1. The four S7 source score CSVs on D: equal the figures repo copies and `source_audit.json`.
2. `build_tables.py` on those scores plus the published HOCT and TRIF scores reproduces S7's
   `paired_scores.csv` exactly (38 × 23 values) and `metric_summary.csv` to ≤ 3.8e-16. The two writers
   compute `delta_mean` in different orders. The published `175cfb187` BFS scores do **not** match
   (negative control, 36 values differ).
3. PSC 01 was re-scored from its 301 result files, which match the run's receipt, with py-ctcmetrics 1.3.3.
   Every metric equals the archived score after the same pandas CSV round trip the run used. Without the
   round trip, DET and LNK differ by 1 ulp. Wall time was 34 s.
4. All 48 C/D values (16 each for Trackastra, ByoTrack and HOCT) equal their transcribed source rows.
5. The package's own checks pass: `check_dryrun.sh`, `build_tables.py --reference` on the published runs
   (IDENTICAL), and `models/SHA256SUMS`. Their failure paths exit 1: a broken driver, a missing
   reference, and a TRIF `method` mismatch.
6. Every row of the four S7 score files equals the previous run's row (`repro_main_d41/ctc_lodo_cpu`) as text, in all
   44 columns, after the scorer's round trip (`pd.read_csv(..., dtype={"sequence": str})`, then `to_csv`). The one
   exception is PhC-C2DL-PSC 01. Without the round trip, 28 of the 37 reused rows differ in the last digits of some floats: the
   same 1-ulp pandas effect as in check 3.

**Expected S7 numbers** (`metric_summary.csv`, CLB):

| Group | n | BFS | HOCT | W/T/L |
|---|---:|---:|---:|---:|
| All | 38 | 0.9357056575 | 0.9320196083 | 19/13/6 |
| 3D | 18 | 0.9515667911 | 0.9448240886 | 10/7/1 |
| 2D | 20 | 0.9214306373 | 0.9204955759 | 9/6/5 |

PSC 01 CLB is 0.9221656506 at `2f8bea617`. It was 0.922232 at `175cfb187` (the September tables) and
0.921821 at `d41ef7154`. That is the only sequence whose output changed between `d41ef7154` and
`2f8bea617` (`changes_vs_previous.csv`). The figures repo reports the 37 others as byte-identical
outputs. That comparison was not re-run here; see `score_reuse_audit.csv` and `hash_receipts.json.gz`
there.

**Gaps (S7).**

- HOCT was not rerun for S7; its column is the published HOCT scores.
- TRIF is not part of S7.
- The C/D values were checked against the archive's transcriptions, not against the original workbook or
  preprint.
- The 37 reused scores rest on the run's own hash comparison of the result files, which was not repeated here.
  Check 6 shows that the rows the scorer reused are the previous run's rows.
- The scoring script that ran is not archived. See above.

## What was verified (2026-10-13)

- **`build_tables.py` reproduces the published tables byte for byte.** Built from the published
  run folders, `ctc_paired_scores.csv`, `ctc_metric_summary.csv` and `trif_heldout_scores.csv` are
  byte-identical to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure/ctc_review_v2_2026-09-29/`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/published_rebuild.txt`).
- **The drivers issue the commands the published runs executed.** `verification/check_dryrun.sh`
  compares two things. First, the 38 BFS CTC commands from `run_bfs.sh --dry-run`, pointed at the
  published locations, against the published `regress.sh` with its job body printed instead of run:
  they are identical. Second, the 40 HOCT CLI calls the harness will make against the `Running:`
  lines in the original HOCT logs: they are identical character for character. The only difference
  at the harness level is that the published 3D-training HOCT launch also passed `--overwrite`, and
  that has no effect on an empty output folder.
- **`score.sh` reproduces the published score files byte for byte.** It was run on the published
  BFS result folders (linked, not copied), and the four CTC `scores_*.csv` files and the
  compact-scored TRIF `scores.csv` came out byte-identical (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/score_sh_end_to_end.txt`).
- **The LODO models are rebuilt byte-identically.** Starting from the archived harvested
  candidates, `train_tracking_scorer.py label` reproduces `models/div.parquet`. From that table,
  `train` reproduces all 10 `lodo_<dataset>.json` files, `lodo_division.csv` and the shipped
  `bfs2/tracking/models/tracking_scorer.json` (sha256 `7c8158a6…`). See [Link models](#link-models-models).
- **Current main** (d41ef7154, CPU, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu`). Its
  `res_track.txt` equals the GPU run `exp/labelfix_final` on 38/38 sequences, and every score
  matches. Against the published table, only PhC-C2DL-PSC 01 and 02 move. That is the intended
  label-order fix from #777 (a0f0147e6 and 7fb7d3412), merged after the figure was built. See
  [Expected numbers](#expected-numbers).

## 1. Data

Download the CTC **training** datasets (`https://data.celltrackingchallenge.net/training-datasets/<dataset>.zip`)
and unzip each one into the folder that the `split_folder` column of `datasets.csv` names:

```
$DATA_ROOT/training/  Fluo-C3DH-A549 Fluo-C3DL-MDA231 Fluo-N3DH-CE Fluo-N3DH-CHO Fluo-N3DH-SIM+
$DATA_ROOT/dev/       BF-C2DL-HSC Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC  Fluo-N3DL-TRIF
$DATA_ROOT/heldout/   BF-C2DL-MuSC DIC-C2DH-HeLa Fluo-C2DL-Huh7 Fluo-C2DL-MSC Fluo-C3DH-A549-SIM Fluo-C3DH-H157
                      Fluo-N2DH-GOWT1 Fluo-N3DL-DRO  Fluo-N3DL-TRIC
```

```bash
get() { mkdir -p "$DATA_ROOT/$1" && cd "$DATA_ROOT/$1" && curl -fSL --retry 10 -C - -o "$2.zip" \
  "https://data.celltrackingchallenge.net/training-datasets/$2.zip" && unzip -q -o "$2.zip" && rm "$2.zip"; }
awk -F, 'NR>1 && $2=="01" {print $4, $1}' datasets.csv | while read f d; do get "$f" "$d"; done
```

Sizes on disk: TRIF 371 GB, TRIC 24 GB, H157 8.4 GB, DRO 7.1 GB, CE 4.1 GB, SIM+ 3D 3.8 GB, HSC 2.1 GB,
MuSC 1.7 GB, and under 0.5 GB each for the rest. On the original workstation, TRIC and TRIF sat on
another disk, so the scripts take `TRIC_ROOT` and `TRIF_ROOT`. They default to `$DATA_ROOT/heldout`
and `$DATA_ROOT/dev`. That disk's folder (`D:\BFS_tracking_figure`) moved to the VAST archive on 2026-11-09; the
local copies of TRIC are listed in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

**Checksums.** `data_manifest.sha256` holds a per-file sha256 of every file in the 20 dataset folders
as used, with paths written as `<split_folder>/<dataset>/...`. To check a download:

```bash
cd "$DATA_ROOT" && sha256sum -c --quiet /path/to/reproducibility/ctc/data_manifest.sha256
```

The CTC zips themselves were deleted after extraction, so no zip-level checksums exist. The folder
names `training/dev/heldout` record how the datasets were used during development, as set out in
`DATASET_SPLIT.json` (summarised in the `split_role` column). On 2026-09-26 the split was amended:
every dataset except TRIF became a development dataset. TRIF is the only data BFS was never tuned on.

## 2. Environments

| Env | Used for | Lock |
|---|---|---|
| `bfs2` | BFS tracking, the harness, py-ctcmetrics 1.3.3, pandas 2.3.3, numpy 2.4.6 | `../env/bfs2.pip.txt` |
| `hoct` | HOCT 0.2.0 (PyPI), torch 2.11.0+cu128, ilpy 0.6.0, PySCIPOpt 6.2.1, gurobipy 12.0.3 | `../env/hoct.pip.txt` |

Check an env with `<env python> ../env/check_env.py bfs2` (or `hoct`). HOCT downloads its model
`general_v1` on first use to `~/.cache/hoct/general_v1.pt` (sha256
`5bd836dfcb15ad796ea79a9595841a3e73b650a71c4acba3fc66aac65d745b33`, 25.5 MB).

`build_tables.py` reads the score CSVs with pandas' default float parser, and that parser does not
round-trip exactly. Byte-identical tables therefore need the same pandas. With another version,
cells can differ in the last digit.

## 3. Run BFS

```bash
cd <BFS checkout>/reproducibility/ctc
export DATA_ROOT=/data/CTC OUT=/results/ctc BFS_TREE=/src/BFS PY=/envs/bfs2/bin/python
bash run_bfs.sh --dry-run          # print every command first
CUDA_VISIBLE_DEVICES= PAR=4 TIMEOUT=21600 bash run_bfs.sh ctc    # 38 sequences -> $OUT/bfs_ctc
CUDA_VISIBLE_DEVICES= TRIF_TIMEOUT=43200 bash run_bfs.sh trif    # TRIF 01, 02 -> $OUT/bfs_trif
```

Each sequence runs in a fresh process:

```
benchmark_ctc_tracking.py run --ctc-root <root> --out <out> --methods bfs --datasets <D> --sequences <S> \
    [--scale 1 1 1 (TRIC only)] --bfs-param track_link_model=<models/lodo/lodo_D.json | default>
```

- **Parameters.** The app's default `processing_parameters.csv` for a new project, plus exactly one
  override, `track_link_model`. Each result folder records the full set in
  `<seq>_RES/bfs_params.json` and the configuration in `run_config.json`. TRIF passes no
  `--bfs-param` at all, so it uses the shipped model, which is the same thing as `default`.
- **Detections.** The default `--detections st` falls back to the GT `TRA` markers where a sequence
  has no ST. That happens for N2DH-SIM+, N3DH-SIM+, Huh7, A549-SIM, DRO, TRIC and TRIF
  (`datasets.csv`, column `detections`).
- **Images.** The raw CTC images are linked in as the intensity images, so BFS's appearance term
  sees what HOCT sees (`bfs_images: true`).
- **Voxel sizes.** The harness takes them from its tables (`DATASET_SCALES` / `SEQUENCE_SCALES`,
  from celltrackingchallenge.net). Only TRIC and TRIF pass `--scale`; see
  [Voxel sizes](#voxel-sizes-tric-vs-trif).
- **Device.** BFS's CPU path writes byte-identical results to its GPU path. Current main on CPU
  equals `labelfix_final` on GPU for 38/38 `res_track.txt` and every score. The published run used
  GPU 0 with `PAR=2`, so `CUDA_VISIBLE_DEVICES=` reproduces it.
- **Code.** The published 38-sequence column of the September tables is BFS `175cfb187` (branch
  `exp/combined-r6`). The published TRIF column is `dd9e9218` (`exp/fixes-on-780`). Neither commit is on
  `origin/main`. (S7's BFS column has been BFS main `1f79d49aa` since 2026-11-11; [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).)
  Main reproduces both except for two intended fixes: the label-order fix (#777, on main as `fe69ff6c1`, first
  released in v2.35.0) and, from `60d807851` (first released in v2.38.0) on, #848's gap-closing fix (see
  [Expected numbers](#expected-numbers)).

## 4. Run HOCT

```bash
export HOCT_PY=/envs/hoct/bin/python
bash run_hoct.sh --dry-run         # prints the harness call and the HOCT CLI call ('# hoct:') per sequence
CUDA_VISIBLE_DEVICES=0 bash run_hoct.sh ctc     # -> $OUT/hoct_ctc   (one sequence at a time, whole GPU)
CUDA_VISIBLE_DEVICES=0 bash run_hoct.sh trif    # -> $OUT/hoct_trif
```

The harness calls the unmodified HOCT CLI through `../common/hoct_cuda_first.py`:

```
hoct track <images> <detections> -o <res> -f ctc --overwrite -d cuda --scale 1.0 --scale <z> --scale <y> --scale <x>
```

It uses the default solver configuration (`timeout=7200`, `tracklet_solver=True`) and model
`general_v1`. The wrapper only creates the CUDA context before `import hoct`. That works around a
WSL2 driver problem where a later model load failed with "CUDA driver error: unknown error". It
also prints PyTorch's peak GPU memory.

**Solver: SCIP, and how to make sure.** HOCT (through `tracksdata`) first tries Gurobi
(`Preference.Gurobi`), which requires a **full** Gurobi licence, and falls back to SCIP when that
fails. The pip `gurobipy` ships only a size-limited licence. In every published run, Gurobi
failed and SCIP solved the problem: every HOCT log contains `WARNING Solver failed with Gurobi,
trying Scip`. If a Gurobi licence is visible (a `GRB_LICENSE_FILE` variable, `~/gurobi.lic`,
`/opt/gurobi/gurobi.lic`, or a licence server), HOCT **silently switches to Gurobi** and can return a
different optimum.

- **To force SCIP**, run with `env -u GRB_LICENSE_FILE` on a machine that has no licence file, or
  `pip uninstall gurobipy` in the hoct env.
- **To detect it**, `grep -c "Solver failed with Gurobi" $OUT/hoct_ctc.*.log`. Every sequence must
  show the line. `run_hoct.sh` prints these counts at the end. In the published logs, 32 of the 40
  sequences show it twice (`tracklet_solver` solves two ILPs) and 8 show it once; none show it zero
  times.

## 5. Score

```bash
bash score.sh bfs all      # -> $OUT/bfs_ctc/scores_{training,dev,heldout,tric}.csv and $OUT/bfs_trif/compact/out/bfs/scores.csv
bash score.sh hoct all     # the same for HOCT
```

- **CTC.** `benchmark_ctc_tracking.py score --threads 3`, one call per data root, as published.
  The worker count does not change any score. The dataset list is passed explicitly, so TRIF is
  never scored the full way.
- **TRIF.** Full py-ctcmetrics scoring of TRIF needs about 30 GB of RAM per worker and once
  crashed WSL. `score.sh` first runs `../common/compact_ctc.py`, which keeps, per frame, exactly the
  voxels where GT or RES is non-zero. That keeps every quantity DET/TRA/LNK/BIO depend on: marker
  coverage, object sizes and both lineage files. It then scores the compact copy. It was validated
  bit-identical to full scoring on CE 01, HeLa 2D 02 and DRO 01 for both trackers
  (`../common/validate_compact.py`, logs end `ALL_IDENTICAL`).

## 6. Tables

```bash
python build_tables.py --bfs-dir $OUT/bfs_ctc --hoct-dir $OUT/hoct_ctc \
  --trif-bfs $OUT/bfs_trif/compact/out/bfs/scores.csv --trif-hoct $OUT/hoct_trif/compact/out/hoct/scores.csv \
  --out tables/ --reference /path/to/ctc_review_v2_2026-09-29     # optional: cell-by-cell diff, exit 1 if any differ
```

It writes these files:

- `ctc_paired_scores.csv`: 38 rows, all nine metrics for both trackers, ΔCLB, and the CLB winner.
- `ctc_metric_summary.csv`: All/3D/2D × nine metrics, with means and BFS wins/ties/HOCT wins.
- `ctc_clb_headline.csv`: the figure's headline CLB rows.
- `trif_heldout_scores.csv`.

A tie means the two values agree at the four displayed decimals. The `*_full_precision` columns use
1e-9 instead. CLB is `OP_CLB(0)` = (LNK + BIO(0)) / 2. BC and CCA are undefined (empty) when the GT
has no division or no complete cell cycle, and in those cases they are empty for both trackers.
The definitions are in `ctc_review_v2_2026-09-29/METRICS.md`.

To rebuild the published tables from the published run folders:

```bash
F=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure D=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure   # the former F:\BFS_tracking_figure and D:\BFS_tracking_figure
python build_tables.py --bfs-dir $D/exp/combined_r6 --hoct-dir $F/final/hoct $F/dev2d/hoct $F/final_heldout/hoct_clean \
  --trif-bfs $D/trif_compact/out/bfs/scores.csv --trif-hoct $D/trif_compact/out/hoct/scores.csv \
  --out <new dir> --reference $F/ctc_review_v2_2026-09-29          # -> REFERENCE: IDENTICAL
```

## Expected numbers

Published (BFS `175cfb187`, TRIF BFS `dd9e9218`, HOCT 0.2.0 general_v1 with SCIP):

| Group | n | BFS CLB | HOCT CLB | W/T/L | BFS ≥ HOCT |
|---|---:|---:|---:|---:|---:|
| All | 38 | 0.9357 | 0.9320 | 19/13/6 | 32 |
| 3D | 18 | 0.9516 | 0.9448 | 10/7/1 | 17 |
| 2D | 20 | 0.9214 | 0.9205 | 9/6/5 | 15 |

TRIF CLB, BFS against HOCT: 01 is 0.7818 vs 0.7386, and 02 is 0.9974 vs 0.9336.

Main as of 2026-10-13 (d41ef7154) moves only PSC (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/main_d41ef7154_vs_published.txt`). On main
`1f79d49aa` four sequences change; see [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

- **PSC 01:** CLB 0.922232 → 0.921821. Against HOCT's 0.9218 it becomes a four-decimal tie, but BFS
  is still ahead at full precision. BIO goes 0.859318 → 0.858460 and CCA 0.95363 → 0.94990.
- **PSC 02:** CLB 0.956586 → 0.956634.
- **Summary:** All, 3D and 2D CLB means are unchanged at four decimals (All 0.935706 → 0.935697).
  CLB W/T/L goes All 19/13/6 → 18/14/6 and 2D 9/6/5 → 8/7/5. BFS ≥ HOCT stays at 32/38. The BIO
  and CT counts drop by one each.
- **TRIF:** not re-run on d41. On f67d99673, 02 is identical and 01 moves by one link: CLB 0.781800 → 0.781697 and
  AOGM 524 → 526.5 (12 of its lineage edges differ from the published run).
- **TRIF on main `8a67368df` (2026-12-05, CPU):** 02 has the published lineage and every published score. 01
  moves again, from `60d807851` (#848) on. Against the published run, 17 of its lineage edges differ (11 only in
  the published run, 6 only on main), all between frames 48 and 57, and most scores rise slightly: CLB 0.781800 →
  0.785130, LNK 0.968237 → 0.968449, BIO(0) 0.595363 → 0.601812, BC(0) 0.518519 → 0.538462 (false divisions
  22 → 20), TF 0.921281 → 0.921295, TRA 0.995915 → 0.995943 and AOGM 524 → 520.5. CT goes 0.346290 → 0.345679:
  main exports 350 tracks where the published run has 349. BFS is still ahead of HOCT on CLB, LNK and BIO in both
  sequences.
- **TRIF bytes on main.** Every exported mask and `res_track.txt` of both sequences differs in bytes from the
  published run, 02 included, because the tracks are numbered in a different order. In 02 the 407 tracks have the
  published first and last frames, and only 14 of the 407 `res_track.txt` rows are unchanged. That was already so
  at f67d99673, where none of 01's 61 exported files has the published bytes, so it predates the gap-closing fix;
  the label-order fix changes the order in which each frame's nuclei are tracked. Compare lineages and scores,
  not bytes. The published bytes need the published commit: `dd9e9218` on the CPU wrote the published 01
  `res_track.txt` again on 2026-12-05.

Two intended fixes account for these changes. The PSC changes and the f67d99673 TRIF change come from the
label-order fix (bisected in `work/fig5_parity/PROGRESS.md`). The later TRIF 01 change comes from #848's
gap-closing fix, the fix behind S7's four changed sequences
([Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)): main `8a67368df` with
`bfs2/tracking/gap_closing.py` put back to its content before #848 writes f67d99673's 01 export byte for byte,
`res_track.txt` and all 60 masks. The 2026-12-05 runs and comparisons are in the workstation folder
`D:\BFS_tracking_fix_paper_check_20261205\trif_drift` (`compare\score_table.md`, `compare\run_matrix.md`,
`compare\edges_pub_vs_main.txt`, `compare\f67d99673_01_RES.sha256`), which is not archived.

## Runtime and RAM (single measurements, the workstation's 2× RTX PRO 5000 / 204 GB)

| Run | Wall | Peak RAM |
|---|---|---|
| BFS, 38 seq, CPU, PAR=4 (main) | ~30 min (43 min summed over sequences) | ≤ 1.3 GB per sequence |
| BFS, 38 seq, GPU 0, PAR=2 (published) | 29 min | ≤ 2.2 GB |
| BFS, TRIF, CPU (main f67d99673) | 34 + 36 min | 2.8 GB |
| BFS, TRIF, GPU (published dd9e9218) | 44 + 75 min | 48 GB (older memory path) |
| HOCT, 38 seq, GPU | 3.1 h summed (PSC 01 alone 41 min) | ≤ 10.3 GB |
| HOCT, TRIF, GPU | 2.3 h + 2.8 h | 23–24 GB, ~7 GB GPU |
| Scoring, 38 seq, `--threads 3` | 48 min per tracker (CPU) | a few GB |
| Scoring, TRIF compact, 2 seq | 26 min per tracker | not measured |

## Link models (`models/`)

`models/lodo/lodo_<D>.json` holds the leave-one-dataset-out division-veto model for dataset D,
trained on every other dataset's candidates. The 10 datasets that contributed division candidates
each have one. The other 9 (A549, CHO, U373, A549-SIM, DRO, Huh7, MSC, GOWT1, TRIC) run `default`,
the shipped model. They contributed no training rows, so the shipped model never saw them. Each
file is about 120 KB; the sha256 values are in `models/SHA256SUMS` and `datasets.csv`. Check the
copies with `cd models && sha256sum -c SHA256SUMS`. Two files the list cannot check are not in it:

| File | sha256 | Where |
|---|---|---|
| `links.parquet` | `25bddde8565b129c1fe50ce09889e7b7467d0343347ac0bd6e24003df4bad0f6` | not copied (183 MB): `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/r5_model/links.parquet` |
| `tracking_scorer.json` (`default`) | `7c8158a6aea9c17c52d857f48a99c65ba3165e86f8b17e08bab897e925ea6ac6` | in the BFS tree: `bfs2/tracking/models/tracking_scorer.json` |

**How the models were made** (2026-09-27, `exp/r5_base` → `exp/r5_model`):

1. **harvest.** Every sequence was tracked once with the veto off, and every admitted division
   candidate was recorded: `train_tracking_scorer.py harvest --candidates exp/r5_base/candidates -- run ...`.
2. **label.** Candidates were labelled against GT TRA → `div.parquet` (2570 rows, 10 datasets) and
   `links.parquet`.
3. **train.** `train_tracking_scorer.py train --table div.parquet --out-dir lodo --ship tracking_scorer.json`.

Steps 2 and 3 rebuild everything byte for byte. Both were checked on 2026-10-13, and `train` again on 2026-10-27
with `~/miniforge3/envs/bfs2/bin/python` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/ctc_lodo_train.out`). **Run the commands
below from the root of a checkout of this PR (branch `feat/reproducibility-workflow`), not from main.** `train`'s
`--table reproducibility/ctc/models/div.parquet` exists only on this branch. `scripts/train_tracking_scorer.py`
itself is the same file here and on main (`git diff origin/main -- scripts/train_tracking_scorer.py` is empty on
2026-10-27). It puts its own checkout first on `sys.path`, so it imports that checkout's `bfs2`.

- **label.** Run on the archived candidates and the archived r5_base run, it reproduces
  `div.parquet` exactly (sha256 `157911d6…`).
- **train.** It is deterministic (`HistGradientBoostingClassifier(random_state=0)`). On
  `models/div.parquet` it reproduces all 10 LODO files, `lodo_division.csv` and the shipped model.

```bash
python scripts/train_tracking_scorer.py label --candidates $D/exp/r5_base/candidates --bench-out $D/exp/r5_base \
  --ctc-root $F/CTC/training --ctc-root $F/CTC/dev --ctc-root $F/CTC/heldout --ctc-root $D/CTC/heldout \
  --table <new dir>/div.parquet --link-table <new dir>/links.parquet --workers 3
python scripts/train_tracking_scorer.py train --table reproducibility/ctc/models/div.parquet --out-dir <new dir>/lodo --ship <new dir>/ship.json
```

Step 1 is **not** reproducible from main. The harvest ran on a 2026-09-27 development build whose
SHA was not recorded. Its `run_config.json` shows the app defaults with no override. The tracking
code has changed since then, so a new harvest yields different candidates. The archived candidates
(`exp/r5_base/candidates`, 19 datasets) are therefore the true starting point. `links.parquet`
(183 MB) is not copied here; its sha256 is in the table above. `models/lodo_eval.log` is the
training log (division and near-tie link metrics). The link model was evaluated but not shipped.

## Voxel sizes: TRIC vs TRIF

The two datasets were run with different scales, but this is not an inconsistency. They are
different kinds of data.

- **TRIF** (whole *Tribolium* embryo, 3D) was run with `--scale 0.38 0.38 0.38`. The CTC page lists
  0.38 × 0.38 × 0.38 µm. The TIFFs agree: `XResolution` 4294967295/163724 px/cm works out to
  0.381 µm per pixel.
- **TRIC** is a *cartographic projection* of the same kind of embryo (13 × 2454 × 1693 per frame):
  the embryo surface unrolled into a few layers. Its axes are map coordinates, not physical
  lengths, so no voxel size applies. The TIFFs carry no resolution tags, and the harness tables have
  no entry for TRIC. Both trackers ran it with unit voxels, `--scale 1 1 1`. Any physical scale
  would be a guess, and both trackers saw the same one.

The scale for every other sequence is listed in `datasets.csv`, column `voxel_scale_um` (z y x, or
y x for 2D). These are the harness defaults from celltrackingchallenge.net. Fluo-C2DL-MSC 02 uses
0.3977 µm, its own pixel size. HOCT received the same scale with a leading time step of 1.0.

## Determinism

- **BFS is bitwise reproducible.** Nothing in the CTC path is random, and the comparisons on record
  agree byte for byte:
  - `175cfb187` on CPU and on GPU (MDA231 01, every file).
  - Main f67d99673 on CPU against `labelfix_final` on GPU: every `mask*.tif` and `res_track.txt` on
    38/38 sequences.
  - Main d41ef7154 on CPU against the same GPU run: `res_track.txt` on 38/38.
  - The TRIF 01 bisect: dd9e9218 GPU = dd9e9218 CPU = 175cfb187, 61/61 masks.
- **HOCT is deterministic only to the extent its ILP is.** SCIP gives the same answer when it
  proves optimality within the 7200 s `timeout`. A solve that stops at the time limit returns the
  incumbent at that moment, and that can vary run to run. No published solve reached the limit.
  Every CTC HOCT run finished within 41 min of total wall time, and the TRIF solves took about 20 s
  per pass, according to the log timestamps. HOCT's GPU feature inference (cuDNN) is not
  guaranteed bitwise either. A different solver (Gurobi, see above) can change the result. HOCT
  reruns have not been compared bitwise here.
- py-ctcmetrics scoring is exact and independent of `--threads`.

## Run it yourself: GUI and headless

**Every CTC number came from a benchmark harness, not from `bfs batch` or the GUI.** That holds for the published
tables and for S7.

**Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31.** For `1f79d49aa` (2026-11-12) see
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

| Stage | GUI | Headless (`bfs` CLI) | Beaker |
|---|---|---|---|
| BFS tracking of a sequence | not available (no CTC mode in the app; the Track page builds the same request, but no such run was made) | not available (benchmark harness `scripts/benchmark_ctc_tracking.py`; its rerun is below) | not available (no `bfs batch` step) |
| CTC export, py-ctcmetrics scoring, HOCT | not available (not in the app) | not available (harness, scorer and HOCT CLI) | not available (no `bfs batch` step) |

- **What ran this week.** The harness route ran on `df2b8ce56` on 2026-10-30: `republish_v5\s7\run_s7.py all`. It
  issues this package's `run_bfs.sh --dry-run ctc` commands (PAR=4) and its four `score.sh` commands, each through
  `guard.py`. It ran **on the CPU** (`CUDA_VISIBLE_DEVICES=''`), as step 3 runs it; BFS's CPU path writes the same
  results as its GPU path (Device, step 3).
  - 34 of 38 sequences are byte-identical to the S7 run at `2f8bea617`.
  - The rerun and its comparison:
    [`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-s7) and
    [`../regen_main/s7/`](../regen_main/s7/).
  - TRIF and HOCT were not rerun.
- **The request on `df2b8ce56`.** `run_bfs` in `scripts/benchmark_ctc_tracking.py` still builds its request with
  `params_to_tracking_request`. The Track-page parity test passed on `df2b8ce56` too
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_df2b8ce56.out`).
- **Raw inputs.** The CTC training datasets are public at `https://data.celltrackingchallenge.net/training-datasets/`
  (step 1). Nothing here needs `\\allen`.

- **Runner.** `scripts/benchmark_ctc_tracking.py run --ctc-root <root> --out <out> --methods bfs --datasets <D>
  --sequences <S> [--scale ...] --bfs-param track_link_model=<model>`, in the BFS tree under test, one fresh process
  per sequence. `bash run_bfs.sh ctc|trif` (step 3) issues these calls; `bash run_bfs.sh --dry-run` prints them.
  Then come `bash score.sh` (step 5) and `build_tables.py` (step 6).
- **Parameters.** There is no CSV to pin. The harness starts from the app's default parameters for a new project
  (`app_default_params()`, which calls `ensure_default_params`) of the BFS tree under test. It then sets:
  - the voxel sizes, when `--scale` is given;
  - `track_intensity_image_folder`, pointing at the linked images;
  - each `--bfs-param` row.

  Each result folder records the full set in `<seq>_RES/bfs_params.json`.
- **Per-sequence GUI equivalent: same request, not run.** The harness's tracking step is
  `params_to_tracking_request(params, masks_dir=…, output_dir=…)` followed by `bfs2.api.run_tracking`
  (`run_bfs` in `scripts/benchmark_ctc_tracking.py`, main `f30b1d277`). The Track page builds its request with the
  same adapter, and `tests/test_ui/test_track_page_request_parity.py` passed 12/12 on that commit
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`). Consider a Track-page run on a project with these two things:
  - `segmented/` holding the hard-linked masks, named `ctc_S0_C0_T####_cp_masks.tif` as the harness names them;
  - a CSV with the defaults plus the rows above.

  It would therefore build the same request. No such run was made. The CTC export, the py-ctcmetrics scoring and
  HOCT have no GUI path at all (below).

**Beaker.** Every CTC number came from a benchmark harness, so there is no `bfs batch` step to run on Beaker. The
tier-1 figure build needs no GPU and runs wherever the figures repo's environment does.

## No GUI path

The Streamlit app has no CTC benchmark mode, and none is planned. The benchmark is headless only:

- **The inputs are not a BFS project.** The harness hard-links CTC ST/TRA masks and raw frames under
  BFS's mask naming (`ctc_S0_C0_T####_cp_masks.tif`). It then calls `bfs2.api.run_tracking` directly
  with the default parameter CSV. Segmentation is skipped on purpose, because both trackers must
  link identical detections.
- **Three steps are not in the app:** the CTC export (`bfs2.tracking.ctc_export.write_ctc_results`),
  the py-ctcmetrics scoring, and the HOCT run. HOCT runs in its own environment.
- **The comparison needs a clean per-sequence process.** Each sequence gets one fresh process, the
  default CSV plus a single per-dataset override (the LODO model), and a resource monitor. A GUI
  session carries project state and saved widget values, so it cannot guarantee "app defaults plus
  exactly one override".

The app's Track page builds its tracking request with the same adapter as the harness (see
[Run it yourself](#run-it-yourself-gui-and-headless)). A Track-page run on a sequence's masks was not compared with
the harness, and the export and scoring would still need the harness.

## Files

- `datasets.csv`: one row per sequence. Columns: dataset, seq, dim, split folder and role, whether
  the sequence is in the 38-row table, the published root, detections, voxel size, `--scale` argument,
  BFS link model and its sha256, and whether HOCT trained on the dataset. HOCT's training sets come
  from preprint 2607.11754, Sec. 4.1 and App. A.
- `run_bfs.sh`, `run_hoct.sh`, `score.sh`: the drivers. Each takes `--dry-run`. Run them with `bash`.
- `build_tables.py`: the table builder (with `--reference`).
- `data_manifest.sha256`: per-file input checksums.
- `models/`: the LODO models, the training table, the training log and `SHA256SUMS`.
- `original_scripts/`: read-only copies of every script that produced a published number, with
  their original paths and sha256 (`SHA256SUMS`). They are verbatim, so the local and temporary paths inside them
  (the session worktrees they ran from) are left as they were. Also the CPU re-run drivers used for the main
  checks, the original table builder and `compare_all.py`. `sha256sum -c SHA256SUMS` cannot use that file. Each line
  ends with a `<-  <original path>` column, which it reads as part of the file name, so all 18 fail to open. Check the 18 copies with
  `cd original_scripts && grep -v '^#' SHA256SUMS | awk '{print $1 "  " $2}' | sha256sum -c` (18 `OK`). The
  clean-shell re-check also hashed each original at its recorded path, and all 18 matched
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/ctc_original_scripts.out`, which shows the command).
- `verification/`: the published rebuild, the current-main diff and its tables, the dry-run outputs,
  `check_dryrun.sh` with its result, and the expanded original commands.
- `verification/s7/`: the Figure S7 checks (`tier1.sh`, `tier2_checks.sh` and the scripts they call) and
  their outputs. `tier2_main.sh` checks the S7 published since 2026-11-11 (`tier2_main_1f79d49aa.out`). `EVIDENCE.md` names the check behind each S7 claim.
- `../common/`: byte-identical copies of `hoct_cuda_first.py`, `compact_ctc.py` and
  `validate_compact.py` (`PROVENANCE_ctc.txt`).

`scripts/CTC_BENCHMARK_HANDOFF.md` in the repo is out of date; use this README.
