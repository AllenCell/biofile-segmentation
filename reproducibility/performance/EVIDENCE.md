# Figures S8, S9, S10 and Table S4: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** `verification/run_all.sh` runs every scripted check below. It needs `FIGREPO` (a
figures checkout at `FIGREPO_COMMIT`; the records below were made at bfs-paper-figures PR #8 head `958e372ae`, a
past check, and S8–S10 were updated since by figures #14–#16 and #18) and `SCRATCH` (an empty folder you own). `PUBLISHED`, the
folder of published `figures/` files, defaults to `$FIGREPO/figures`.

**Re-baselined again on 2026-11-17 at `FIGREPO_COMMIT`** (the regenerated build `8f7b993`). `tier1_build.out` and
`tier1_compare.out` were re-made: every S8, S9, S10 PDF/AI, `table_S4.csv` and `supplementary_tables.md` is
identical to the published files, and so, since this build, are the five SVGs and `supplementary_tables.xlsx` byte
for byte. `supp_figure_8_page1.pdf` and `supp_figure_9.pdf` have new published hashes: the build changed only their
PDF Creator string. `reexport.out` was re-made after `reexport.py` learned to run a stager whose `main()` parses its
own `--out`/`--audit` (the clean repository's `stage_trt_reproducibility.py`; the first 2026-11-17 run stopped there
with argparse's "unrecognized arguments") and to send each stager's audit files to `$SCRATCH/<folder>_audit`: all
three re-exports are byte-identical, 84/84, 1/1 and 1/1. `legend_numbers.out` and `rederive_s10.out` were equal to
their records; `verify_sources.out` and `existing_checks.out` still differ, for the reason below. The run's summary
is in [`../verification_2026-11-16/guide_tier1_scripts.out`](../verification_2026-11-16/guide_tier1_scripts.out)
(section "performance bundle"); its outputs replaced the three records.

**Re-baselined on 2026-11-16 at the previous build commit.** `run_all.sh` now reads `TRACKING_FIGURE` and, since
2026-11-17, `S10_BENCH` (the August benchmark) from their VAST copies by default. That run re-baselined five of its
records: `tier1_build.out`, `tier1_compare.out` (every S8, S9, S10 PDF/AI and `table_S4.csv`
identical to the published files), `reexport.out`, `rederive_s10.out` (now paired with
`data/performance/results_august_2026.csv`; the published `results.csv` is the October benchmark's) and
`legend_numbers.out` (Figure 1D's expected folds are now the manuscript's 28.4 and 3.18; 33/40 confirmed: the six
S8 division-rate lines as before, and the S9 count, 79 / 59 attempts at the build commit against the 78 / 58 this
guide records). `verify_sources.out` and `existing_checks.out` are still the 2026-10-27 records: at
`FIGREPO_COMMIT` both differ, because they check `data/performance_scaling_2026-10-05/`,
`reviews/performance-scaling-2026-10-05/` and `scripts/verify_segmentation_scaling_reproduction.py`, which the clean
repository does not carry. The run is in
[`../verification_2026-11-16/guide_tier2_vast.out`](../verification_2026-11-16/guide_tier2_vast.out).

```bash
FIGREPO=<figures checkout> SCRATCH=<new empty folder> bash <BFS checkout>/reproducibility/performance/verification/run_all.sh
```

It uses no GPU. When the records below were made it read D:, F: and `/home/derekt/ooctrack_dev`; those are now
archived on VAST (`/home/derekt/ooctrack_dev` is
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/WSL_home/ooctrack_dev`).
It writes only `results/` inside `FIGREPO` and `SCRATCH`. Since `D:\BFS_tracking_figure` moved to VAST (November
2026), also set `TRACKING_FIGURE=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure`. See
[Checks on 2026-11-12](#checks-on-2026-11-12-bfs-main-1f79d49aa).

- **Where it writes.** Every output goes to `$SCRATCH/out/<step>.out`, with local paths written as `<FIGREPO>`,
  `<PUBLISHED>` and `<SCRATCH>`. It then diffs each output against the recorded `*.out` beside the script and prints
  "equal" or the number of differing lines (diff in `$SCRATCH/out/<step>.diff`).
- **Why this changed.** The earlier version wrote its outputs beside itself, so a run in place overwrote the evidence
  it was meant to be checked against. The integrator had to run a copy.
- **The figures environment** is synced with `--extra images`. See README, Tier 1.

**Re-run on 2026-10-27** from a clean shell (`env -i`), with the revised script:

- `legend_numbers`, `verify_sources`, `reexport` and `rederive_s10` were equal to their records.
- `tier1_build`, `tier1_compare` and `existing_checks` differed only in these lines:
  - wall times;
  - the uv-chosen Python, 3.13.14 against 3.13.12;
  - the package count of the `images` sync, 48 against 42;
  - new random SVG ids and xlsx timestamps;
  - the pytest time;
  - the per-agent checkout path in a traceback, now `<FIGREPO>`.
- Every PDF, `table_S4.csv` and `supplementary_tables.md` hash was unchanged. Those three records were replaced by
  the new outputs.
- The run exited 1, as expected: `legend_numbers.out` has 6 FAIL lines for the division-rate wording (README
  Discrepancy 7).
- `docs/segmentation-scaling-reproduction.json` in the figures checkout was unchanged after the run, by `cmp`, which
  the script now does itself.
- The first records came from the run of 2026-10-27 (6 min 48 s), with `FIGREPO` a detached copy of PR #8's head and
  `PUBLISHED` a second, read-only checkout. `legend_numbers.out` was regenerated after the division-rate and job-5
  summary checks were added to `check_legend_numbers.py`.
- `commits.out` and `run_scripts.sha256` were produced by the commands quoted in their headers.

Each line gives a claim from `README.md`, then the file or command that verified it. A path in the figures repo is relative to its root. "Read" means the claim comes from reading the file, not from running anything.

## Figure repo, workflows and data

- The head is `958e372ae92762d2ba15a16d0a063737fad42f5e` → `git log -1` in the copy, `tier1_build.out` line 1.
- The workflows and renderers per figure → `src/bfs_figures/workflows/figures/supp_figure_{8,9,10}.py`, `library/related_supplements.py` (`render`, numbers 8 and 9), `library/visualize/tracking_ooc.py` (`append_cpu_page`, `cpu_page`, `gpu_ladder_page`), `library/visualize/scaling_panels.py` (`VARIANTS` = C0, OOC, OOC_WIN), `workflows/production/build_supp_tables.py::table_s4` (read).
- The provenance versions v10, v5 and v3, built 2026-10-27 at `995c91b`, with 42, 76 and 2 inputs → `figures/provenance/supp_figure_{8,9,10}.json`, last `versions` entry.
- S8 page 2 reads `tracking_ooc_2026-10-22/points.csv` (fixed_objects, big155_ooc) and `tracking_fresh_2026-10-24/points.csv` (tvox_ooc). Page 3 reads `ladder.csv` and `fits.csv` (bfs syn, ctl1000k_r7, hoct_syn50k) → `tracking_ooc.py` lines 37–40, 89–90, 158–162.
- The build-time self-checks (frozen hashes, counts, volume, time, commit) → `library/performance_scaling.py`: `frozen_path`, `tracking_points`, `native_windows_points`, `segmentation_points` (read).
- 46 tracking rows, 33 plotted (27 complete, 2 incumbent, 4 limit); 78 segmentation rows, 58 plot-eligible; 29 drawn (C0 6 complete and 5 limit, OOC 14, OOC_WIN 4) → `legend_numbers.out`.
- `BUILD.json` hashes are git blob ids, not sha256 → `git hash-object figures/supp_figure_8.pdf figures/table_S4.csv` equals the `BUILD.json` entries.

## Tier 1

- Commands, timings and the environment (Python 3.13.12, mpl 3.11.1, numpy 2.5.2, pandas 2.3.3, scipy 1.18.1) → `tier1_build.out`. The first build in this session took S8 72 s, S9 43 s, S10 21 s and tables 2 s (session log).
- The PDFs, `table_S4.csv` and `supplementary_tables.md` are byte-identical to the published files → `tier1_compare.out`. A first build an hour earlier gave the same PDF and table hashes.
- SVG: the bytes differ, but they are identical after renaming the random `m`/`p` ids and blanking `<dc:date>` → `tier1_compare.out`, `compare_outputs.py`. The remaining diff consists of id lines and one `dc:date` line → `diff` of the page-2 SVGs.
- xlsx: all sheets are cell-identical, and the only differing zip member is `docProps/core.xml` (created/modified time) → `tier1_compare.out`; `unzip` of both files plus `diff -rq`.
- The build's own PNG of S9 equals the provenance record's `.png` sha (`cdb777f7…`). `figures/preview/*.png` differ from the build PNGs; they are written by `publish-figures`, which was not run → `sha256sum`.
- The S8–S10 files in the copy equal the read-only published checkout → `sha256sum` of both.

## Tier 2: frozen data against sources

- 914 + 7 + 21 + 6 snapshot files: the repo copies match `source_index.json` 948/948 → `verify_sources.out`.
- The sources on D:/F: match for 908/914 (10-05 snapshot) and 7/7, 21/21 and 6/6 (the 10-06 and 10-08 snapshots) → `verify_sources.out`.
- The six changed sources and the snapshot that froze each current version → a one-off Python comparison of their current sha256 with every `source_index.json` entry for the same path (session log). `segooc/analysis/{points,fits}.csv` and `analyze_ooc.py` equal the 10-06 corrected snapshot, and `xy64__OOC/result.json` equals the 10-06 Windows snapshot. `PLAN.md` and `PROGRESS.md` have mtimes of 2026-10-06 10:14 and 17:16 and appear in no later snapshot.
- Five saved masks, hashed in full: xy8 OOC, xy64, xy256 and xy512 (1,874,756,496 B), plus the C0 control. Sizes and sha256 match their index → `verify_sources.out` (`--masks`).
- The audit sources match: 79/79 (fresh queue), 32/32 (OOC CPU ladder, 28 distinct paths) and 44/44 (TRT) → `verify_sources.out`.
- The re-export of `tracking_ooc_2026-10-22` is 30/30 byte-identical; `trt_reproducibility_2026-10-22` is 2/2; `tracking_fresh_2026-10-24` is 80/84, and the other 4 are equal after CRLF→LF → `reexport.out`. The TRT re-export ran in `~/miniforge3/envs/bfs2` (Python 3.13.13, numpy 2.4.6, pandas 2.3.3, tifffile 2026.8.16), because the figure venv has no tifffile.
- `data/tracking_fresh_2026-10-24` is not `-text` in `.gitattributes`, while the other frozen snapshots are → `.gitattributes` (read).
- `data/performance/results.csv` equals `F:\BFS2_perf_benchmark_20260826\results.csv` after CRLF→LF (1,678 B on F:) → `rederive_s10.out`, last line.

## Tier 2: runs

**S8 A–I**

- The plotted runs started between 2026-09-30 09:32:59 and 2026-10-01 15:32:43 → `started` of the 33 plotted receipts (session log).
- All 19 datasets the plotted receipts name exist under their `--ctc-root` → session log.
- 51 receipts are frozen: BFS `11d392c0e` ×24, `91bb54089` ×7 and `175cfb187` ×4 (none plotted); HOCT under the `11d392c0e` tree ×15 and the `175cfb187` tree ×1 → `code_sha` counts over `raw/tracking/receipts/*/point.json`.
- The commands, `--scale` values, sequences and detections → `cmd` of the `bfs_ce16`, `bfs_trif_t8` and `hoct_ce16_f10` receipts.
- Launch chain: `runpoint.py` runs `python -` with stdin `bench_mon2.py` (lines 114–115), and `bench_mon2.py` runpy-runs `scripts/benchmark_ctc_tracking.py` (lines 1 and 105) → read.
- `harness_sha256` `8ddad759…` and `53b4ed60…` equal the first 16 hex digits of the sha256 of `scripts/benchmark_ctc_tracking.py` in `scaling_final` and in `u32_measure` → `sha256sum`.
- The generators: `make_scaled_ce2.py` (tiling, label offset, uint32 rule, `SRC`) and `make_trif_ladder.py` (points, frames T060–T079, `SRC`) → docstrings and `SRC =` lines (read). `gen_all.sh` → read.
- `analyze.py` writes `scaling_limits.csv` and `scaling_fits.csv` (lines 526–558), and `per_tile.py` writes `per_tile.csv` (line 17) → `grep`.
- The limits, incumbents and HOCT/SCIP behaviour, the u32 arms and "reproduced by a second, unmonitored run" → `scaling2/README.md`, frozen as `raw/tracking/README.md` (read). A pure-repeat number for x576 does not exist: `bfs_ce576_f10_u32__orphan_retry` has no `point.json`.

**S8 J–L**

- The ladder geometry, the reconstruction of missing zooms, the four-thread CPU protocol and RSS in GiB → `tracking_ooc_2026-10-22/source_audit.json` (`geometry`, `protocol`, `memory`).
- `/home/derekt/ooctrack_dev/ladder/` holds only `z3`, `z4` and `z8` → `ls`.
- The big155 and tvox numbers → `points.csv` of both folders and `legend_numbers.out`.
- Job 4's recipe (tile_r6, pad, zoom 3, 33×10×10, 3 frames, `track_ooc_ram_gb=16`), its rerun on `dff9f7f9d` and the deleted inputs → `tracking_fresh_2026-10-24/JOBS.md` (read). That `job4/tvox` holds only `tiles.json` → `ls`.
- The tvox runtime (14,423.7 s, 8,135.2 s CTC export, 43.37 GiB, 1,016,400 tracks, 308/8) → `job4/tvox_ooc_runtime.json`. The GPU peak of 1,956 MiB and idle of 383 MiB → `points.csv` (from `tvox_ooc.guard.json`).

**S8 M–P**

- The generator flags (`radius_um` 3.5, 7.0 for the control; `div_rate` 0.045, documented as attempts with crowded ones cancelled) → `job5/synth_*.json` `args`; `work/million2/gen_synth.py` line 164 (read).
- The realised division rates of 0.70–0.79% per object and frame → `legend_numbers.out` (6 FAIL lines; computed from `synth_*.json` `frames`).
- That `ladder.csv` says "crash" for `hoct_syn50k_nocap` while `summary.md` says "GPU limit (device): torch OutOfMemoryError" → `legend_numbers.out`, `job5/summary.md` line 14. `RuntimeError: CUDA error: out of memory` → `grep` of `fresh_2026-10-22/job5/runs/hoct_syn50k_nocap/run.log`.
- The fits and scores → `fits.csv`, `ladder.csv` (read and in `legend_numbers.out`).
- `analyze_m.py` writes `ladder.csv` and `fits.csv` → its usage line and lines 81 and 121 (`grep`).
- Job 2 ran 2026-10-22 23:07 to 10-23 04:18, all 10 sets IDENTICAL → `job2/summary.md`; `identity_gate.csv`.

**S9**

- Code per variant: C0 `71fa5d368`, OOC `fb976f7e7`, OOC_WIN `7285986cf` → the `code_sha` column of the rebuilt `segmentation_points_audited.csv`.
- The first plotted run of each variant: C0 2026-10-02 04:05 to 10-03 11:50, OOC 10-03 22:38 to 10-04 04:14, Windows 10-05 22:44 to 10-06 05:02 → `started` in the receipts (session log).
- The worktrees (`segscale_base` at `71fa5d368`, `segooc` at `7285986cf`) are clean → `git -C … log -1`, `status --porcelain --untracked-files=no`.
- The job specs (models `h2b_cpdino_wsl` and `caax_cpdino_wsl`, inputs, 780–781 params, the key parameter values) → `segscale/specs/s1_ds2__lat_T0200_xy8__C0__trt16.json`, `segooc/specs/ooc__s1_ds2__lat_T0200_xy64__OOC__trt16.json` and `ooc__s3__F3-H-S00_xy32__OOC__trt16.json`.
- The model manifest (`h2b_cpdino_f2` weights `61402296…`, engine `4a54a844…`; no hashes for the `_wsl` keys) → `segscale/models/manifest.json`.
- The `_wsl` weights: H2B `61402296…` (equal to `h2b_cpdino_f2` and Figure 2's cpdino), CAAX `b287c73d…` → `models.out` (`sha256sum`, 53 s).
- The two WSL engines `cb86ba64…` (617,422,564 B) and `824a13a8…` (617,943,756 B), and the `h2b_cpdino_f2` engine `4a54a844…` equal to `manifest.json` `engine_sha256` → `engine_hashes.out` (2026-10-27). These are the values the integrator found (`../verification_all/SUMMARY.md`, `integrator_2`).
- Volume metadata (sources, tiling, shape) → `segscale/volumes/lat_T0200_xy8.json` and `F3-H-S00_h2b_x4.json`.
- Windows: the venv, the code-copy path and the `win_queue.json` models and inputs → `segmentation_scaling_2026-10-06_windows/raw/protocols/{win_queue.json,win_queue.py.txt,win_ooc.py.txt}`.
- `ooc_7285986cf` against the commit: 372 non-cache files, 361 byte-equal and 11 `.bat` files equal after CRLF→LF → a per-file `cmp` with `git show 7285986cf:<path>` (session log).
- `expand_cells` has no effect at the run commits → `git show fb976f7e7:bfs2/segmentation/ooc.py` lines 64–68; `git show <c>:bfs2/segmentation/orchestrator.py` (reads `seg_boundary_mode`) for `fb976f7e7` and `71fa5d368`. Also `git log origin/main -S expand_cells -- bfs2`, which gives #796 = `740fc74c7` on 2026-10-05.
- `analyze_ooc.py` writes `points.csv`, `fits.csv` and `stages.csv` (lines 187, 259, 267) → `grep`.
- The exactness summary (149 comparisons, 46 distinct files, 0 changed voxels) → the rebuilt `exactness_summary.json`.
- The excluded contaminated C0 attempt `s3 / F3-H-S00_xy16` → `docs/performance-scaling-review.md` line 107 (read).
- The endpoint numbers → `docs/performance-scaling-review.md` (read) and `legend_numbers.out`.

**S10**

- Variants, input, models and hardware, P2 and the PR #717 note → `F:\BFS2_perf_benchmark_20260826\RESULTS.md` (read).
- The re-derived timers and object counts (8/8 match), and the denoise windows for P, Q and R → `rederive_s10.out`.
- No P2 log → `ls logs/`.
- The two S10 input TIFFs hash to `57914aa8…` / `fd68346a…` and are dated 2026-08-26 06:11 → `s10_inputs.out`. The same values are in `../fig1_platform/README.md` (Panel D).
- The 2.31.2 venv path → paths in `logs/seg_F_trt_roi_ds2.log`. Its versions (Python 3.14.5, bfs2 2.31.2, torch 2.12.1+cu132, TRT 10.16.1.11, cellpose 4.2.1.1) → `pyvenv.cfg` and the dist-info names.
- S10C conditions and counts (fresh-engine denoise 7.92–8.15 M voxels, segmentation 1–3; replays 0) → `comparisons.csv` groupby (session log) and `legend_numbers.out`.
- PyTorch 2.14.1+cu132 in the S10C runs → `repro_dntest/a/run.log` line 99. #834 = `f1d747833` → `git log origin/main --grep '(#834)'`.

## Commits and environments

- Commit existence, origin/main ancestry, remote refs, GitHub API answers, PRs and local branches → `commits.out`.
- Squash merges #777 `fe69ff6c1`, #780 `c68668b0d`, #803 `5960ac428`, #842 `2f8bea617` and #847 `60d2bcb7c` → `commits.out`.
- Env versions (`bfs2`, `bfs2-trt11`, `hoct`, the 2.34.0 and 2.31.2 venvs) → the dist-info directory names and `python -c 'import sys; print(sys.version)'` (session log). These are the versions today, not at run time.
- The run-harness sha256 manifest → `run_scripts.sha256` (122 files hashed on 2026-10-27).

## Run it yourself and code location (checked 2026-10-27)

- **The S10 A/B runs were `bfs batch`.** Each log opens with "Loading parameters from: F:\bfs_3.14t_ProcessingTest\configs\bench\<V>.csv", "Loading dataset from: …\paths_csv\file_list_20260825_115904.csv", "Filelist selection: keeping 1/379 rows where selected=True" and "Batch Processing Configuration … Stages: segment" (or `preprocess`) → `head` of `logs/seg_A_cp_default.log` and `logs/den_P_pytorch.log`.
- **Which CSV each run loaded.**
  - The archived `configs/seg_*.csv` are byte-identical to the `bench/` files → `cmp`. The `bench/` files have mtime 07:56:48–49, before the first run at 07:57:00.
  - The `bench/den_*.csv` files have mtime 09:20:07–09:20:20, before the denoise runs (first log lines 09:21:13, 09:22:43, 09:32:10, 09:33:47). Each equals its `*_092007`/`092015`/`092020` snapshot → `cmp`.
  - Without CR, each differs from the archived `configs/den_*.csv` only in `denoise_skip_if_exists` → `diff`.
- **The S10C arms were `bfs batch`.** "Batch Processing Configuration … Stages: preprocess" or "segment" → `run.log` of each arm. Each `configs/processing_parameters.csv` mtime equals or is at most 2 s before its log's first timestamp → `stat`, `grep -m1`.
- **Pinned copies** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/SOURCES.out` (0 mismatches). **Validation on main `f30b1d277`** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/tune_analyze.out` (22 analyses, every exit 0, 0 errors).
- **No `seg_tile_grid` row in the S10 CSVs** → `grep -c` (0). **No `seg_compile_model` on main** → `grep -rn seg_compile_model bfs2` at `f30b1d277` (no match). **Main requires `tensorrt>=11.1,<11.2`** → `pyproject.toml`.
- **The S9 runner usage line** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/work/segscale/runseg.py` docstring. **The two `ooc_run.py` copies are identical** → `ooc_run_hashes.out`.
- **The S9 OOC commits are on GitHub** as heads of `archive/s9-ooc-{fb976f7e7,7285986cf,e29bda9bc}`, and none is on `origin/main` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`; `git merge-base --is-ancestor`. `commits.out` (HTTP 422) records the state earlier on 2026-10-27, before these branches existed.
- **Track-page parity on main** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`. The Figure 6 GUI-vs-headless evidence is cited, not re-checked.

## Existing checks in the figures repo

- `tests/test_performance_scaling.py`: 7 passed → `existing_checks.out`.
- `scripts/verify_segmentation_scaling_reproduction.py` fails with `AssertionError: segmentation_scaling`, because the 10-08 review PDF differs from the current page. The audited and Windows tables are equal, and the exponents differ only by the review's F3/F5 rows → `existing_checks.out`.
- The failed run did not rewrite `docs/segmentation-scaling-reproduction.json` → `cmp` with a copy taken first.
- `scaling_panels.py` changed after the review PDF → `existing_checks.out`, git log lines.

## Not checked

- No GPU measurement was rerun.
- The raw ND2/CZI acquisitions behind the lattice and Nikon stacks were not hashed; only the tiled volumes' metadata and sources were read.
- The raw ND2 behind the S10 input was not hashed. The two input TIFFs themselves were (see S10 above).
- No pinned CSV was run, on main or otherwise.
- The 10-06 CPU-ladder environment and the S10C code commit could not be determined from the receipts.
- The Beaker teravoxel segmentation run was not queried.

## Checks on 2026-11-12 (BFS main 1f79d49aa)

These checks used CPU only and started no BFS process: no `bfs`, `python -m bfs2.cli` or pytest, because the S10
timing run held the machine. The README section [Status on BFS main 1f79d49aa](README.md#status-on-bfs-main-1f79d49aa-2026-11-12)
cites them.

**Current code and files.**

- BFS main is `1f79d49aa`, a clean checkout at `/mnt/c/dev/bfs_wt_main_1f79d49`.
  - `git diff --stat b41d11e6e 1f79d49aa -- bfs2 scripts pyproject.toml` is empty.
  - `reproducibility/` is absent there.
  - `scripts/benchmark_performance.py` and `scripts/benchmark_ctc_tracking.py` are unchanged from `2f8bea617`,
    `df2b8ce56` and `af631657c` (`git diff --quiet`).
- Which processing commits v2.40.0 (`af631657c`) contains → `git merge-base --is-ancestor <commit> af631657c`. It
  contains #872, #873, #879, #880, #882, #893 and #894, and not #897, #900, #902 or #903.
- Figures main.
  - `gh pr view 29` says MERGED at 2026-11-12T17:56:51Z as `3cc50a801`.
  - The GitHub contents API gives the same blob ids at `3cc50a801` as at `b9e05d5` for `supp_figure_{8,9,10}.pdf`,
    `table_S4.csv` and `supplementary_tables.xlsx`.
  - `scripts/stage_from_run.py`, `stage_s8_s9_from_run.py`, `stage_s10_from_run.py`, `rebuild_from_run.py`,
    `stage_trt_reproducibility.py` and `reduce_october_throughput.py` are the same blobs as at #29's head `db44e24`.
- The published sha256 and the commits that last changed each file → `git show origin/main:figures/<file> | sha256sum`
  and `git log origin/main -- figures/<file>` in a read-only figures worktree. The provenance versions → the last
  `versions` entry of `figures/provenance/supp_figure_{8,9,10}.json`.
- #29's combined-check verdicts for S8, S9, S10 and Tables S1–S4 → the body of figures PR #29 (read with `gh pr view`).
- The frozen snapshots are unchanged since `958e372ae` → `git rev-parse 958e372ae:<dir>` against `origin/main:<dir>`.
- Discrepancy 1 is still open → `.gitattributes` at #29's head has no `tracking_fresh` line.
- Discrepancy 7 is fixed → `figures/LEGENDS.md` line 630 on figures main, and `git log -S "of 4.5% attempted"`,
  which gives `3590b76`.

**Reruns and routes.**

- Beaker S10 routes, from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/` (read only):
  - status, workloads and run minutes → `regen_state.json`;
  - comparisons → `posts\s10ab_sweep_1.out` and `posts\s10c_segment_1.out`;
  - cluster (`ai1/octo-hub-aws-l40s`) and image → each delivery's `REGEN_REPORT.md` under
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/`, read with `cmd.exe /c type`.
- The `1f79d49aa` S10 run → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s10/launch_notes.txt` (read only; nothing else in that folder
  was opened). The missing S10 C rows → `D:\BFS_repro_main_20261111\write_handoffs.py`, function `s10`.
- The regen route files exist on this branch: `../regen/routes/validation.yaml` (`s10a_F`),
  `../regen/routes/fig6_s10_s11.yaml` (`s10ab_sweep`, `s10c_denoise`, `s10c_segment`) and their job scripts in
  `../regen/jobs/fig6_s10_s11/`. `s10c_trt.sh` writes a `run.log` per arm.
- CLI routing.
  - `bfs2/cli_parity.py` at `1f79d49aa` defines `batch`, `preprocess` (with `params_csv`) and `segment` (with
    `params_csv`) on `CSVParityBFS2CLI`.
  - `tune` is set as an instance attribute in `__init__`.
  - `BFS2CLI.batch` takes `params_csv, dataset_csv, stages, output_dir, gpu, verbose, shard_index, num_shards, force`.
  - Read, not run.
- `scripts/benchmark_performance.py` flags → its `argparse` block (read).
- `beaker_run.py` defaults to `--image latest` → its docstring and line 1368 (read).
- The archive branches `archive/s9-ooc-{fb976f7e7,7285986cf,e29bda9bc}` exist → `gh api
  repos/derekthirstrup/BFS/branches/<name>`. None is an ancestor of `1f79d49aa` → `git merge-base --is-ancestor`.
- WSL has no cgroup memory limit → `/sys/fs/cgroup/memory.max` reads `max`.

**Commits since df2b8ce56.** Each claim → `git show <commit>` (message and diff) at `1f79d49aa`.

- Parameter values in the pins → `awk` on the pinned CSVs and the October `base.csv`.
- The registry difference `df2b8ce56` → `1f79d49aa` (43 added, 0 removed, 0 default changes) → both
  `_default_params.py` loaded by path and compared.

**Parameter CSVs.**

- `verification/check_pins_registry.py` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/pins_registry_1f79d49aa.out`.
  - All 22 pins and the October `base.csv` (`f002d1ed…`, the same bytes as figures
    `data/performance/october_2026/project/configs/base.csv`): header and 4 columns, 0 enum problems, 0 duplicates.
  - The 40 unregistered rows of the S10 A/B CSVs and the October `base.csv` → `git grep -w` at `1f79d49aa` and
    `2f8bea617`, in the same file.
- `../common/pin_params.py paper_params/SOURCES.tsv --check` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/paper_params/SOURCES_check_2026-11-12.out`: 0 mismatches.
- `verification/rederive_s10.py /mnt/f/BFS2_perf_benchmark_20260826 <results_august_2026.csv>` gives output equal to
  `rederive_s10.out`, apart from the last line, which `run_all.sh` adds. That table is figures main's
  `results_august_2026.csv`, byte-equal to `958e372ae`'s `data/performance/results.csv` (`cmp`).

**The moved tree.**

- `D:\BFS_tracking_figure` is gone (`cmd.exe /c dir`). Its target is named in
  `D:\BFS_repro_main_20261111\_inputs\fetch.sh`, and the UNC listing shows the subfolders.
- All 122 harness hashes are equal, and the paper archive index agrees
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/harness_relocation_2026-11-12.out`.
- `verify_sources.py`, with and without `--map`, on a `git archive` of `958e372ae`'s snapshots
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/performance/verification/verify_sources_relocation_2026-11-12.out`.
  With the earlier code, run A would have ended in PASS with 905 sources and masks missing: a missing file was
  printed but not counted (read from the code, not run).
- `run_all.sh` → `bash -n`, and an empty `MAP=()` expansion under `set -u` (bash 5.2). The full script was not run,
  because it builds figures and runs pytest.

**Not checked on 2026-11-12.**

- No figure was built, staged or compared: the figure freeze, and the benchmark.
- No pinned CSV was run.
- `bfs tune analyze` was not rerun on `1f79d49aa`.
- The `1f79d49aa` S10 results do not exist yet.
