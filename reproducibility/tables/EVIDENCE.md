# Supplementary Tables S1–S3 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** The scripts are in `verification/`. They run against a checkout of
bfs-paper-figures at PR #8's head (`958e372ae927`) through its locked `uv` environment. `tier1.sh` now syncs it
with `uv sync --frozen --extra images`: the tables do not need the extra, but a plain sync would remove it for the
other guides. Call the `*.sh` scripts with `bash`: a fresh clone does not keep the executable bit. The `python3 -I` scripts need only the standard library. Everything they read on F: and D: is
read-only. The `*.out` files record the runs of 2026-10-27, made in WSL with `CUDA_VISIBLE_DEVICES=""`.

Each line gives a claim from `README.md`, then the file or command that verified it.

## Builder and tier 1
- The builder, its inputs, `TITLES`, the S2 path-column drop and sort, the S3 merge and assertion, and
  `shown_in_figure_5` → `src/bfs_figures/workflows/production/build_supp_tables.py`.
- One command writes all six outputs to `results/supp_tables/` in about 2 s → the build log
  ("wrote S1 (8 rows), S2 (1600 rows), S3 (5 rows), S4 (238 rows)…"; real 1.75 s), and `tier1.out`.
- The four CSVs and the markdown are byte-identical to the published files. This was checked against both
  the read-only review copy and the figures repo's `figures/` → `tier1.sh`, plus the first build compared
  directly with `sha256sum`. Re-run on 2026-10-27 after the switch to `--extra images` (uv's Python 3.13.14):
  the same result → `tier1.out` (that run; the local checkout path is replaced by `<FIGREPO>`).
- The xlsx differs only in `docProps/core.xml` `created`/`modified`; the other 11 members are byte-identical
  → `xlsx_compare.py` (in `tier1.out`), and an earlier `unzip` + `diff -r` of both workbooks.
- Figure 5 of PR #8 reads `rejoin_fix_full_2026-10-22` → `CURRENT = "rejoin_fix_full_2026-10-22"` in
  `src/bfs_figures/library/lattice_rejoin_figure.py`, imported by `workflows/figures/figure_5.py`.

## Tables S1 and S2
- The three frozen `stack_scores.csv` equal their F: run tables, with sha256 `93fa47e2…`, `2516dfdd…` and
  `12a7ccae…` → `tables_check.py` → `tables_check.out` (section 1).
- The same hashes appear in the Figure 2 guide and in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/a6.out`
  → `grep` of `../fig2_h2b/README.md` and that file. The Figure 3 guide's equal-to-F: statement →
  `../fig3_caax/README.md`.
- S1, recomputed without the builder's code (scene count, model count, AP50 min/max), equals
  `figures/table_S1.csv` to 5e-7 on all 8 rows. Each min/max equals the per-model means in the Figure 2
  guide (4 dp) and the Figure 3 guide (6 dp) → `tables_check.out` (section 2).
- S2 has 1,600 rows (400 / 400 / 800) and no `*_path` column, and equals the sorted concatenation →
  `tables_check.out` (section 3).
- The `training` string is fixed and repeated on all 8 rows → the builder source and `table_S1.csv`.
- The Fig 2 H2B training set lists 200 slices from 23 volumes (no S4 or S13). Each CAAX cell training set
  lists 23 volumes (no S4 or S12) → `s1_training_sets.py` → `s1_training_sets.out`. The CAAX scene set
  also agrees with `../fig3_caax/README.md` ("all except S04 and S12").
- Nothing ties `_full/training_set.csv` to the `H2B_3D_compare_*` checkpoints except its location → a
  listing of `…_FineTunedModel/training/H2B_3D_compare_models_200_epoch/`, where `_full/` holds the
  training set and `model_<m>/` hold no `training_command.txt`.

## Table S3
- The five trackers, their per-column equality with `rejoin_fix_full_2026-10-22/comparison_metrics.csv`, the
  balance identity on every row, the divisions equal in both tables, and the Fig 5 pair →
  `tables_check.out` (section 4).
- The tracking JSON sources and their sha256:
  - BFS original `e89811f9…` equals `D:\…\pr777_lattice\…\tracking_data.json`;
  - HOCT `6a761e3c…` equals `D:\…\lattice_hoct\beadfilt\hoct\…`;
  - BFS rerun `1f05b908…` equals `D:\…\rerun_2.37.2_dualgpu\tracked\…`.

  → `gzip -dc <frozen>.json.gz | sha256sum` against `sha256sum` of the D: files. The recorded rerun source
  (`/home/derekt/bfs_local/…`, per `rerun_source.json`) no longer exists; the D: copy has the recorded hash.
- The BFS original and HOCT provenance (code `96dde40f8`, two-pass, published masks) →
  `../fig5_lattice/README.md` ("Where every Figure 5 number comes from").
- BFS rerun: 200 segmentation receipts and 1 tracking receipt on 2026-10-21, all with `bfs2_version 2.37.2`,
  `git_commit None`, `success True`, on WSL → `performance_reports/**/provenance_*.json` under
  `rerun_2.37.2_dualgpu`. `v2.37.2` is `3775e399a` → `git log -1 v2.37.2`.
- The merge- and rejoin-fix receipts: code `14a93ff8b` / `8ec5ffe75`, 200 input masks, source CSV
  `d37e9915…`, overrides, elapsed 4,225.56 s / 1,713.41 s → `run_receipt.json` in each folder;
  `s3_inputs.py` → `s3_inputs.out` (400/400 masks and both CSV hashes equal on D:).
- The archived `run_tracking.py.txt` and `resolved_request.json` are byte-equal to the D: copies →
  `s3_scripts.out`. What the script asserts and calls → `rejoin_fix_full_2026-10-22/run_tracking.py.txt`.
- The candidate JSON on D: equals the frozen `.json.gz` and `comparison_receipt.json`'s `candidate_sha256`,
  for both runs → `s3_rescore.sh` → `s3_rescore.out`.
- Re-scoring with `compare_tracking_merge_fix.py` gives 11/11 output files byte-identical (gz identical
  decompressed) for both runs, in 14 s → `s3_rescore.out`.
- The `review_update_2026-10-21` tables recompute byte-identically, 8/8 → `s3_review_update.py` →
  `s3_review_update.out`. The library chain is the one in `tests/test_lattice_rerun_review.py`, which
  passes → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/pytest.out`.
- `14a93ff8b` and `8ec5ffe75` are not ancestors of `origin/main` → `git merge-base --is-ancestor`. They were
  contained in `origin/fix/tracked-mask-lineage-consistency` (`git branch -r --contains` in this clone, whose
  remote-tracking ref is stale). **Re-checked 2026-10-27:** that branch is gone on GitHub (HTTP 404); both
  commits are in PR #842's commit list, and each is the head of `archive/fig5-tableS3-14a93ff8b` /
  `archive/fig5-tableS3-8ec5ffe75` → `verification/s3_code_public.sh`, `s3_code_public.out`.
- PR #842 merged on 2026-10-22 as `2f8bea617`, with head `504f3326…` (not in the local object store).
  `git diff --stat 8ec5ffe75 2f8bea617 -- bfs2/tracking` gives `orchestrator.py | 38 +25 −13` →
  `gh pr view 842`, `git diff --stat`.
- The annotation provenance (21 October review, 358 earlier rows) → `review_update_2026-10-21/README.md`.
- The stopped first attempt → `rejoin_fix_full_2026-10-22/README.md`, plus a listing of
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/exp/`.

## Not checked
- Regenerating any tracking JSON or the 2.37.2 masks (both need a GPU).
- Table S4's sources (the performance group).
- Whether any table text other than the numbers (`interpretation`, `scope`) is correct; only the
  `training` string was checked against the training sets.

## Run it yourself (2026-10-27)
- The three tracking CSVs and the file list equal their D: sources (the two fix-run CSVs after CRLF→LF), 4/4 →
  `verification/run_it_yourself/check.sh`, `check.out`, `paper_params/SOURCES.tsv`. The rejoin-fix CSV and the
  list have the same sha256 as the Figure 5 guide's `paper_params/pr8/step3_processing_parameters.csv` and
  `step2_lattice_filelist_full.csv`, and the rerun CSV as its `step2_processing_parameters.csv` → `sha256sum`.
- The fix-run CSVs differ from the rerun CSV only in the two image folders, `track_gpu_device(s)` and
  `track_gpu_auto_tune`, and the merge-fix image folders name `/home/derekt/bfs_local/…` → `check.out`; that
  folder does not exist on this workstation (`ls`).
- The BFS-rerun log shows `bfs batch` with "Stages: segment, track" and output `/data/lattice_aics61_full`, which
  does not exist here → `head` of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/local_run.log`, `ls /data`.
  Its receipts report `Linux-6.18.40.1-microsoft-standard-WSL2` → `provenance_tracking_run_20261021_202127_17742447.json`.
- `run_tracking.py` builds its request with `params_to_tracking_request(params, masks_dir=…, output_dir=…,
  channel='C1')` → `rejoin_fix_full_2026-10-22/run_tracking.py.txt`. `bfs batch` and the Track page use the same
  adapter, and `tests/test_ui/test_track_page_request_parity.py` passes 12/12 on main `f30b1d277` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/track_parity_pytest.out`, `gui_labels.out`.
- With `track_masks_folder` empty, `bfs batch` takes the first `segmented/` subfolder holding `*_cp_masks*.tif`
  → `_resolve_tracking_masks_dir`, `bfs2/cli.py` at `f30b1d277`. All three CSVs leave it empty → `grep`.
- 5 `tune analyze` runs, 0 errors; with the `/mnt/f/` copy of the list, the metadata check read the TIFF folder and
  reported no issues → `check.out`.
- Not done: no tracking or segmentation ran with these commands.

## BFS main 1f79d49aa (2026-11-12)
Claims of the README section "Status on BFS main 1f79d49aa". All checks are CPU, read only, made in WSL on DT100426
with `CUDA_VISIBLE_DEVICES=""` while a GPU benchmark ran. No BFS stage, CLI command, test or figure build was run;
the figures repo was read with `git show` / `git diff` / `git log` only.
- Published hashes on figures `main` (`b9e05d5`), #29 (`db44e24`), #30 (`5895d72`) and PR #8's head, the three source
  score tables' hashes, and every recomputation (S1 to 5e-7 with the corrected `training` text, S2 concatenation, S3
  merge and identity, S4 section row counts) → `verification/main_1f79d49aa/tables_main_check.py` →
  `tables_main_check.out` (0 failures on `main` and on #30).
- The history of each table file and the `training` fix → `git log origin/main -- figures/table_S*.csv` and
  `git log -S "all but S04 and S12" origin/main -- src/bfs_figures/workflows/production/build_supp_tables.py`
  (`3590b76`). PR #8 merged as `915f840` → `git log --merges origin/main`.
- Table S4's added columns (7 in #15 `a07d6f8`, `count_comparable` in #18 `8915153`) and section counts (single-stack
  12 → 11, segmentation scaling 78 → 79) → a `csv` read of `figures/table_S4.csv` at `df9b102`, `a07d6f8` and `8915153`.
- Each workbook sheet equals its CSV on `main` and #30; the two workbooks' `docProps/core.xml` dates →
  `verification/main_1f79d49aa/xlsx_sheets.py` → `xlsx_sheets.out`.
- Table S3's data on `main` equal PR #8's; #30 changes only `rejoin_fix_full_2026-10-22/` (7 files) →
  `git diff --stat 958e372ae927 origin/main -- data/lattice_tracking_2026-10-06` (empty) and the same against #30.
  The scorer's only change → `git diff 958e372ae927 origin/main -- scripts/compare_tracking_merge_fix.py`. What #30
  republished and why the other rows stay → `git show -s e2f44f3`, `git show -s 5895d72`.
- `D:\BFS_tracking_figure` is gone (`ls /mnt/d/BFS_tracking_figure`: no such file) and was moved to VAST →
  `D:\BFS_repro_main_20261111\_inputs\fetch.sh` (its header) and `fetch.out`; `Test-Path` of the VAST configs (True)
  and of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` (False) through `powershell.exe`.
- The four pins equal their VAST sources → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/sources_vast.out` (Get-FileHash).
- 400/400 receipt mask hashes and the source CSV hash at the 2026-11-11 copy → `s3_inputs_relocated.py` →
  `s3_inputs_relocated.out` (receipts from figures `main` by `git show`).
- The three tracking pins on the `1f79d49aa` registry → `../supp_s1_labelfree/verification/main_1f79d49aa/pins_check.py`
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/pins_check.out`. `hybrid` is an accepted older spelling → `TRACKING_METHODS` and its
  comment in `bfs2/types/requests.py` at `1f79d49aa`.
- The 1f79d49aa Table S3 rerun: environment → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/RUN_INFO.json`; the five JSON hashes →
  `sha256sum` of each case's `tracking_data.json`; the case table, determinism and control → `compare_run.log`; equal to
  the 2026-10-31 differences → `diff` of `compare\differences.csv` with `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/tables3/compare/differences.csv`.
- The v2.40.0 Beaker routes: workloads, deliveries, "post 1/2 exited 1" → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`,
  `regen_state.json`; the JSON identity → `posts\tableS3_rejoin_fix_1.out`; the five-case table → `posts\tableS3_cases_1.out`;
  `compare.py` exits 1 on any flagged difference → `sys.exit(1 if DIFFS else 0)` in `../regen_main/tables3/compare.py`;
  16/92 → `posts\tableS3_cases_2.out`.
- S10 C on Beaker v2.40.0 → `D:\BFS_regen_beaker_20261108\posts\s10c_segment_1.out` (delivered 2026-11-11T17:24Z).
- #903 adds `lag_frames=_flt_int("track_reclaim_lag_frames", 0)` → `git diff df2b8ce56 1f79d49aa -- bfs2/tracking/orchestrator.py`;
  the Track page's plane-count change is #879 → `git log -S "mask_plane_count(project_root" df2b8ce56..1f79d49aa`.
- The queue routes that name the moved folder → `grep -l /mnt/d/BFS_tracking_figure ../regen/routes/*.yaml`
  (`validation.yaml`, `fig1_5_s7.yaml`).
- Not checked: a tier-1 rebuild on `main` (the #30 rebuild is cited from its commit and the unchanged hashes), the
  S3 re-scoring scripts on `main`, `tune analyze`, the Track-page parity test, Table S4's sources.
