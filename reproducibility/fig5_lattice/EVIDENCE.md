# Figure 5 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

Each line gives a claim from `README.md`, then the file or command that verified it. Commands ran on
2026-10-27 in WSL on DT100426, all on CPU (`CUDA_VISIBLE_DEVICES=""`). The checks used:

- a detached copy of bfs-paper-figures at PR #8 head `958e372ae` (`<figrepo>`), and the published files
  of the same commit (`<figrepo>/figures`);
- the BFS tree of PR #841 at `872929ce1`;
- `~/miniforge3/envs/bfs2/bin/python` (pandas 2.3.3, numpy 2.4.6, py-ctcmetrics 1.3.3).

Everything on `D:` and `F:` was only read. The scripts are in `verification/pr8/`, and their `.out` files
record the runs. This file covers the PR #8 section. The v33 claims further down `README.md` were
verified by PR #841; their main check was re-run here (last section).

## Tier 1
- PDF/AI byte-identical to `figures/figure_5.pdf` (`6ffbf9fb…`). SVG equal after normalisation (136 raw
  differing lines, 120 ids). 44/44 numbers → `tier1.sh` → `tier1.out`. Build time 43 s and peak RSS 243 MB
  were measured with `/usr/bin/time -v` on a separate build of the same commit.
- The SVG normaliser is not vacuous: Figure 5's SVG against S7's SVG → exit 1 (run by hand, output not saved).
- `check_pr8_numbers.py` is not vacuous: one expected value changed 354 → 355 → 43/44, exit 1 (by hand).
- Build environment versions → `.venv/bin/python -c "import matplotlib, numpy, pandas"`, `uv --version`,
  `sha256sum uv.lock`.
- Fonts come from `/mnt/c/Windows/Fonts` → `src/bfs_figures/settings/style.py` lines 28–51. `fc-list`
  finds no Arial in WSL, so the Windows store is the source.
- Build guards (receipt status, candidate hash, reference hashes, geometry, daughter links, coverage) →
  `src/bfs_figures/library/lattice_rejoin_figure.py`, `current_tables`.
- The figure's inputs (58 files, hashed in the build record) → `results/2026-10-27/figure_5/provenance.json`,
  `inputs`.

## Tier 2
- The archived candidate equals the run's `tracking_data.json` (`f662bd0d…`). The archived HOCT equals
  `lattice_hoct/beadfilt/hoct` (`6a761e3c…`). The archived 2.37.2 JSON equals
  `rerun_2.37.2_dualgpu/tracked/…` (`1f05b908…`). 200/200 input masks match `run_receipt.json` in both
  folders. 0/5 of them equal the ruleE published masks → `hash_chain.py` → `hash_chain.out`.
- Step 3 code, branch, clean flag, host, Python and CUDA → `rerun_rejoin_lineage_fix_20261022_v2/performance_reports/provenance_run/*.json`.
  Overrides, source CSV sha and the time window → the archived `run_receipt.json`, `run_tracking.py.txt`,
  `resolved_request.json`. `run_tracking.py` sha `321b95dc…` and the run CSV sha `a82b024f…` → `sha256sum`.
- GPU 0 and 200 masks → the head of `run.log` ("devices=[0]", "Found 200 mask files").
- Step 2 version, platform, `git_commit None` and hostname →
  `rerun_2.37.2_dualgpu/performance_reports/provenance_run/provenance_tracking_run_20261021_202127_17742447.json`.
- `v2.37.2` = `3775e399a` → `git describe --tags 3775e399a`. The same commit is named in the figures repo's
  `docs/figure5-evaluation-methods.md`.
- Step 2 start/end/wall, stages, cpdino path, fresh TRT engine, torch/cellpose/Python, smoothing
  [2, 2, 2], GPU fragment merge, 200 segmentation calls, 373 tracks → `rerun_2.37.2_dualgpu/local_run.log`
  (`grep -a`: START, END, "Stages:", "loading model", "No cached engine", "torch version",
  "smoothing flows", "[fragment-merge]", `grep -c "segmentation_api_call completed"` = 200,
  "Tracking complete: 373 tracks").
- The step 2 input is the `/data/lattice_aics61_full/preprocessed/…` folder → the "Segmentation input:"
  log line. The D: copy has no `preprocessed/` → `ls`. `/home/derekt/bfs_local/lattice_aics61_full` does not
  exist → `ls`. The project path is from `review_update_2026-10-21/rerun_source.json`.
- The step 2 CSV equals the pinned training CSV except for the path rows and six extra rows → a key/value diff
  of the two CSVs (`csv.DictReader`, output transcribed into the README). Hashes `d37e9915…` / `afbb9a6f…` →
  `sha256sum`. The file-list difference (`tp_start,tp_end`) → `diff` of the two lists after CR removal.
- Five of the six extra keys are absent from the v2.37.2 registry file → `git show v2.37.2:bfs2/config/_default_params.py`
  searched for each key.
- 8ec5ffe75 → 2f8bea617 tracking diff (three changes in `orchestrator.py`) →
  `git diff 8ec5ffe75 2f8bea617 -- bfs2/tracking/`. `2f8bea617` is an ancestor of `origin/main` →
  `git merge-base --is-ancestor`.
- The scoring tables re-derive byte-identically (11/11) → `rescore.sh` → `rescore.out`. This runs the
  command from `rejoin_fix_full_2026-10-22/README.md`.
- HOCT follow-up 6/17 instead of 7/17 (track 369 excluded) → `docs/figure5-evaluation-methods.md`, section
  "Restored author-selected layout". The 6/17 itself → `joint_curated_checks.csv` of the build.
- Reviewer identity for the 2026-10-21 cases ("Derek's three-case napari comparison") →
  `review_update_2026-10-21/README.md`.

## Not verified
- That the step 2 input images equal the F: published preprocessed images (no record survives).
- The step 2 container image, launch command and mounts.
- That `2f8bea617` (main) reproduces `f662bd0d…`. A diff was read; no tracking was run.
- PDF byte identity on another machine or with other font files.

## v33 re-check (PR #841's check, re-run)
- `compute_fig5_numbers.py --arm published` with the archived partial-CTC inputs → 92/92 in figure and
  frozen mode, and `fig5_numbers.csv` byte-identical to `verification/published/fig5_numbers.csv` →
  `bash <BFS checkout>/reproducibility/fig5_lattice/verification/pr8/v33_rerun.sh <new dir>` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-10-27.out`. It ran in a clean
  shell (`env -i`) with `~/miniforge3/envs/bfs2/bin/python` 3.13.13. The `bfs2` it imported was the BFS checkout
  holding this folder, `872929ce1` plus the uncommitted 2026-10-27 work; the record prints it as `<BFS checkout>`.
- The record this replaces had `--out-dir <scratch>` in its header but `<scratch>/numbers/` in its body, and compared
  a third path. `v33_rerun.sh` runs one fixed command and prints what it compares.

## 2026-10-27 documentation fixes, and their checks
- **`tier1.sh` now syncs `--extra images` and runs its checks with `<figrepo>/.venv/bin/python`.** The figures build
  output is printed with `<figrepo>` for the checkout path. Re-run in a clean shell (uv chose Python 3.13.14):
  PDF/AI `6ffbf9fb…` byte-identical, SVG equal after 120 id renames, 44/44 numbers → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/tier1.out`.
  That file replaces the earlier record, which named a per-agent checkout; the results are the same.
- **`rescore.sh` now runs `uv run --frozen --extra images`.** Re-run: output equal to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/rescore.out`
  (11/11 IDENTICAL), by `diff`.
- **`hash_chain.py` as documented** (`python3 -I …/hash_chain.py <figrepo>`, from another directory): output equal
  to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/hash_chain.out`, by `diff`.
- **`inputs.json` paths.** The old WSL temporary-folder and per-agent-checkout prefixes were replaced by
  placeholders, and the parsed JSON is otherwise identical → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/inputs_json_normalised.out`. In the same
  file, the six archived partial-CTC files of the published arm hash to the `inputs.json` values. The temporary
  folder no longer holds the other arms' inputs → `ls` of the scratch folder the paths name (no `out/` or `mapped/`).
- **`8ec5ffe75` is on GitHub** as the head of `archive/fig5-tableS3-8ec5ffe75`, and so is `14a93ff8b` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`.
- **Run it yourself.**
  - The pinned CSVs and lists equal their sources without CR → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/SOURCES.out`.
  - Their D: hashes equal the README's (`afbb9a6f…`, `2eba8847…`, `87604657…`, `d37e9915…`, `a82b024f…`, `2c4e5fcd…`,
    `97a48a81…`) → the same file.
  - The two PR #8 CSVs are byte-identical to `../tables/paper_params/tracking/{rerun_2.37.2_dualgpu,rejoin_fix_20261022_v2}_processing_parameters.csv`
    → `cmp`.
  - Every row passes `tune analyze` on main `f30b1d277` with 0 errors → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/tune_analyze.out`.
  - `run_tracking.py` builds its request with `params_to_tracking_request(params, masks_dir=…, output_dir=…,
    channel='C1')` and calls `run_tracking` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2/run_tracking.py`
    (read).
  - The Track page builds its request with the same adapter →
    `bfs2/ui/streamlit_app/pages/track.py` L2994 at `f30b1d277`.
  - The parity test passed 12/12 → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out`.
  - `pr777_lattice` was run by `work/combined/m_run.py` → the `cmd` in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/monrun.json`
    and the first lines of its `run.log` (`latcheck ARM=pr777_lattice`, `bfs2 = /home/derekt/bfs_wt/pr777/...`).
  - **No stage was run with any pinned CSV.**

## Status on BFS main 1f79d49aa (checked 2026-11-12)

The checks ran on 2026-11-12 in WSL on DT100426, on the CPU, while a GPU benchmark held the GPUs. Nothing was
rerun on a GPU, nothing was written under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261111` or in the figures repo, and the figures repo
was read with `git show` only.

- **`D:\BFS_tracking_figure` moved** → `ls /mnt/d/BFS_tracking_figure` (no such folder); PowerShell
  `Get-ChildItem` of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` (created 2026-11-09
  07:21); `D:\BFS_repro_main_20261111\_inputs\fetch.sh` and `fetch.out` (the robocopy of 2026-11-11).
- **Figure 5 and Table S3 on figures main** → `git show origin/main:figures/figure_5.pdf | sha256sum`
  (`6ffbf9fb…`), the same for `table_S3.csv` (`ae60efee…`), and `git log origin/main -- figures/figure_5.pdf`
  (`2c5bf10`, 2026-10-22). PR #8 merged → `915f840` in `git log origin/main`.
- **Figures #30** → `git show --stat e2f44f3 5895d72` on `origin/feat/republish-current-main`. The candidate JSON
  there decompresses to `912eaaa7…`, `figure_5.pdf` is `6ffbf9fb…` and `table_S3.csv` is `82f09b98…` → `git show
  … | gunzip | sha256sum`.
- **The five cases on `1f79d49aa`** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/RUN_INFO.json`, `run_all.log` (all rc=0),
  each case's `run_receipt.json` (route, `code_sha`, `input_mask_check` 200 equal, `status` complete) and
  `compare\summary.md` (self-test, case table, object graphs, determinism, control, 80 flagged items).
- **The image hash list equals the 2026-10-31 one** → `inputs\preprocessed_images_sha256.json` of both runs,
  compared entry by entry by file name (200/200 equal).
- **The same JSONs as on `df2b8ce56`** → `sha256sum` of each case's `tracking_data.json` in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/tables3`: 5/5 equal.
- **#903 is the only tracking commit since `df2b8ce56`** → `git log df2b8ce56..1f79d49aa -- bfs2/tracking`;
  `track_reclaim_lag_frames` default 0 → `bfs2/config/_default_params.py` at `1f79d49aa`.
- **72/92 and its review cases** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig1_5_s7/dryrun/fig5_pubmasks_score_local_T3_4.out`
  (`df2b8ce56`) and the Beaker post `post_fig5_pubmasks\verify_frozen.log`, `verify_figure.log` (read on VAST).
- **Beaker (v2.40.0)** → `REGEN_REPORT.md`, `SHA256SUMS` and `post_tables3_compare\compare\summary.md` of
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_tableS3_cases_v2.40.0`, and `SHA256SUMS` of
  `…_tableS3_rejoin_fix_v2.40.0` (read with PowerShell); the queue's status column →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`.
- **Run 2's tree against main** → `git diff --stat cf593eaf4 1f79d49aa -- bfs2/` (14 files: no segmentation file;
  in preprocessing only `denoise_parallel.py`, the `selfcal_reference_tp` parser; in tracking #903) and
  `git merge-base --is-ancestor` for #880, #872, #873, #879, #882, #893 and #894 (all in `f0dec5b6e`).
- **The pinned CSV's denoise rows** → `grep` of `selfcal_reference_tp`, `denoise_use_tensorrt` and
  `denoise_method` in `paper_params/training/lattice_training_cellpose.csv` and the registry text of
  `selfcal_reference_tp` at `1f79d49aa`.
- **Pins on main** → `paper_params/check_pins_main.py` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/check_pins_1f79d49aa.out` (exit 0). Which
  unregistered rows main still reads → `grep` for each key in `bfs2/` at `1f79d49aa` (only `tp_start`, `tp_end`,
  `num_timepoints`, `preproc_output_folder` and `seg_workers`, the last only as a value `api.py` writes);
  `tp_start`/`tp_end` set the preprocessing range → `bfs2/cli.py` `batch`, the timepoint block.
- **Pin hashes** → `sha256sum` of each pin against `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/paper_params/SOURCES.out`, and of each source where it still
  exists (F:, or its copy under `D:\BFS_repro_main_20261111\_inputs`): 9/9 pins equal, 6 sources equal, 3 sources
  only on the archive.
- **Console routing** → `python -I -c` on `1f79d49aa`: `dir(BFS2Console())` holds `batch`, `tune`, `track`,
  `segment` and `preprocess`; the `batch` signature and `tune.analyze` signature printed.
- **The v33 check from frozen copies** → `verification/pr8/v33_rerun.sh` with `BFS_RUN`/`HOCT_RUN` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/verification/pr8/v33_rerun_2026-11-12.out`. The staged files hash to the `inputs.json` values (`e89811f9…`,
  `999974c8…`, `6a761e3c…`).
- **The hash-chain JSON links** → `sha256sum` of the four run JSONs under `D:\BFS_repro_main_20261111\_inputs`
  (`f662bd0d…`, `1f05b908…`, `ff9eb361…`, `e89811f9…`) and of the figures repo's archived copies after `gunzip`,
  including `hoct_tracking_data.json.gz` (`6a761e3c…`): all equal.
- **The Track page since `df2b8ce56`** → `git diff df2b8ce56 1f79d49aa -- bfs2/ui/streamlit_app/pages/track.py
  tests/test_ui/test_track_page_request_parity.py`.
- **`fragment_merge.py` since `df2b8ce56`** → `git diff df2b8ce56 1f79d49aa -- bfs2/segmentation/fragment_merge.py`
  (the host-RAM budget source only).
