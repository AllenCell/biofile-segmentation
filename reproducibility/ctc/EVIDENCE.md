# CTC guide: evidence for the Figure S7 section

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

Each line gives a claim from the "Figure S7" section of `README.md`, then the check behind it. The checks
ran on 2026-10-27, on CPU, in WSL on DT100426. They used:

- a detached copy of bfs-paper-figures at PR #8 head `958e372ae` (`<figrepo>`);
- `~/miniforge3/envs/bfs2/bin/python`: py-ctcmetrics 1.3.3, pandas 2.3.3, numpy 2.4.6.

`F:`/`D:` were only read. The scripts are in `verification/s7/`, and their outputs are `tier1.out` and
`tier2_checks.out`. The rest of `README.md` was verified on 2026-10-13 (its "What was verified" section).

- **The S7 inputs** are `paired_scores.csv`, `metric_summary.csv`, `source_audit.json` and
  `published_panel_scores.csv` → `ctc_detail.render`, and the build record
  `results/2026-10-27/supp_figure_7/provenance.json` (4 inputs).
- **Build guard** (38 sequences, success, settings match) → `ctc_detail.render`.
- **Tier 1**: PDF/AI byte-identical (`9e30fe8c…`), SVG equal after normalisation (293 ids) → `tier1.sh` →
  `tier1.out`. Build time 32 s → `/usr/bin/time -v` on a separate build of the same commit.
- **Tier 1 re-recorded.** `tier1.sh` now syncs `--extra images`, checks the SVG with `<figrepo>/.venv/bin/python`
  and prints the checkout as `<figrepo>`. It was re-run on 2026-10-27 in a clean shell (`env -i`). The output
  differs from the earlier record only in that path, which had named a per-agent checkout; the hashes and the 293 ids
  are the same → `diff`, then `tier1.out` replaced.
- **The run's settings and folders**: BFS `2f8bea617`, tree, PY, PAR/TIMEOUT/THREADS, roots, OUT →
  `data/ctc_review_2026-10-22_current/run.sh`. The figures repo's `README.md` there says no segmentation
  was rerun and the GPU was not used.
- **The S7 tree**: the checkout `run.sh` names (`/home/derekt/bfs_wt/ctc_s7_20261022`) is at `2f8bea617` and clean
  → `git rev-parse HEAD`, `git status --short` (0 lines). The harness sha256 `e8d1c047…` equals `source_audit.json` →
  `sha256sum scripts/benchmark_ctc_tracking.py`.
- **Timing of the driver change**: `run_bfs.sh` was last changed in `872929ce1` (11:04) → `git log -1 --
  reproducibility/ctc/run_bfs.sh`. The run logs date from 14:15 to 14:31 → `ls -la` of the OUT folder.
- **Scoring path**: reuse for 37 sequences, fresh scoring for 1, and the previous run `repro_main_d41/ctc_lodo_cpu`
  → `source_audit.json` `validation`, `score_reuse_audit.csv`, `scripts/score_ctc_reusing_identical.py`
  (it reads `data_manifest.sha256` for the GT check). The temporary worktree that `run.sh` names does not exist →
  `ls`.
- **The scoring script that ran cannot be identified.**
  - The figures repo's copy has sha256 `3d950ed6…` and was added in `d64eef6`, committed 2026-10-22 14:34:43 →
    `git log -- scripts/score_ctc_reusing_identical.py`.
  - The S7 score files have mtime 14:31:31 → `ls --time-style=+%F_%T` of `supp7_validation_20261022/bfs_ctc`.
  - `source_audit.json` and `validation_receipt.json` record the harness hash but no hash for the scoring script →
    read.
- **The reused rows are the previous run's rows** → `verification/s7/reuse_vs_previous.py` →
  `reuse_vs_previous.out`, exit 0. All 38 rows match except PSC 01, and 9 of the 37 match without the round trip.
  The round trip is the one the scorer applies to the previous scores: lines 35 and 109 of the figures repo's copy,
  `read_csv(..., dtype={"sequence": str})` and `to_csv`. PSC 01 differs in 29 columns, which shows the comparison
  can fail.
- **Source score hashes** (4/4) → `tier2_checks.out` step 1.
- **The tables re-derive** (exact on paired scores, ≤ 3.83e-16 on the summary), and the negative control
  fails → step 2. The layout differences (`01` vs `1`, extra columns) → `head` of both files.
- **S7 CLB means and W/T/L** → `metric_summary.csv` rows with `metric == CLB`, and the `build_tables.py`
  console summary in step 2.
- **PSC 01 re-score** (301/301 receipt hashes, every metric equal after the pandas round trip; DET and LNK
  1 ulp off without it; 34 s) → step 3. The ulp difference was seen in a first version of the script that
  compared raw floats; its output was not saved.
- **PSC 01 history** (0.922232 at `175cfb187`, 0.921821 at `d41ef7154`) → the "Expected numbers" section of
  this README. 0.9221656506 → `changes_vs_previous.csv`. It is the only changed sequence → the same file.
- **C/D values equal their transcribed sources** (48 rows), and the panel file is byte-identical to the F:
  bundle → step 4. Source names, dates and URL → the source CSVs' `source`, `source_date` and `source_url`
  columns.
- **Package checks and their failure paths** → step 5.

## Run it yourself (checked 2026-10-27)

- **The harness builds its request with `params_to_tracking_request` and calls `bfs2.api.run_tracking`.** It
  starts from `app_default_params()`, which calls `ensure_default_params` → `scripts/benchmark_ctc_tracking.py`
  lines 179–233 (`app_default_params`, `run_bfs`) at main `f30b1d277`.
- **The Track page uses the same adapter** → `bfs2/ui/streamlit_app/pages/track.py` L2994, and
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out` (12 passed).
- **No Track-page run of a CTC sequence was made.**
- **Calling the drivers with `bash`.** Every `*.sh` in this folder is mode 755 on disk; git stores 644 here
  (`core.filemode=false`). `bash run_bfs.sh --dry-run` therefore works on a fresh clone. The integrator recorded
  that `./run_bfs.sh --dry-run` gave exit 126 on a `git archive` of PR #841 (`../verification_all/SUMMARY.md`,
  `integrator_1`).
- **`verification/check_dryrun.sh` now calls `run_bfs.sh` and `run_hoct.sh` with `bash`.** It had executed them
  directly, which needs the executable bit. Re-run in a clean shell: output equal to `check_dryrun.out` (38 + 40
  IDENTICAL), by `diff`. `verification/s7/tier2_checks.sh`, which runs it and a broken copy, was re-run after the
  change. Its output equals `tier2_checks.out` once the scratch path is written as `<scratch>`; the record also has
  one appended `exit 0` line.

## `check_dryrun.sh` fix made here (2026-10-27)

`check_dryrun.sh` reported `BFS CTC: commands DIFFER` whenever the caller had exported `PY` or `TIMEOUT`.
README step 3 itself exports `PY`. `run_bfs.sh` prints both values into every command, and the published
driver used `python` and 10800. The check now pins `PY=python TIMEOUT=10800` for its own dry run.
Verified:

- unset, `PY=…/bfs2/bin/python` and `TIMEOUT=21600` each → exit 0, 38 identical;
- a copy with `--broken-flag` added to the driver (and `PY` exported) → exit 1.

This was run by hand; the output was not saved. `tier2_checks.sh` step 5a repeats both cases and records
them.

## Exit-code fixes from `872929ce1`, confirmed
- `check_dryrun.sh` exits 1 on a mismatch → step 5a, broken copy.
- `build_tables.py` exits 1 on a missing reference table, and on a TRIF `method` column that does not match
  the tracker → step 5b.
- `models/SHA256SUMS` passes `sha256sum -c` → step 5c.
- `common/validate_compact.py` and `../fig6_liberali/curation/verify_override_run.py` are outside this
  folder and were **not** re-run here.

## Status on BFS main 1f79d49aa (checked 2026-11-12)

The checks ran on 2026-11-12 in WSL on DT100426, on the CPU, while a GPU benchmark held the GPUs. Nothing was
written under `D:` run folders or in the figures repo; the figures repo was read with `git show` only.

- **S7 on figures main** → `git show origin/main:figures/supp_figure_7.pdf | sha256sum` (`dca4a478…`);
  `git show --stat a503df4` (figures #27: the data folder, the build record "built at `ba49365` from a clean
  tree"); `data/ctc_review_2026-11-11_main/{README.md,run.sh,source_audit.json,metric_summary.csv}` at
  `origin/main`.
- **Four changed sequences, daughters, aggregates, W/T/L** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7/compare/report.txt`
  sections 2, 5 and 6, and the published `metric_summary.csv`; the same in the Beaker post
  `post_s7_score_r2\report.log` (read on VAST).
- **The cause is attributed two ways** → figures `data/ctc_review_2026-11-11_main/README.md` ("the likely cause …
  no run with it off isolates that", #849), the commit message of figures `e2f44f3` (#848), and
  `../regen_main/MAIN_2_39_RERUNS.md` "Figure S7". Both are tracking commits between `2f8bea617` and `df2b8ce56`, and
  #848 holds "fix(tracking): do not extend a track past its own division in gap closing" → `git log 2f8bea617..df2b8ce56
  -- bfs2/tracking` and `git show 60d807851` (its squashed commit list).
- **The cause is #848's gap-closing fix** (isolated on 2026-12-05, on the CPU; the README's "Cause" bullet now
  says this instead of the line above) → the workstation folder `D:\BFS_tracking_fix_paper_check_20261205`, which
  is not archived:
  - `trif_drift\compare\s7_four_sequences_gapfix.txt`. For each of the four sequences, the `2f8bea617` run against
    main `8a67368df` with `bfs2/tracking/gap_closing.py` at its content before #848: 0 differing lineage edges and
    the same `res_track.txt` sha256. Against main `8a67368df` unchanged: 3 edges only before the fix and 2 only
    after it (Fluo-N3DH-CE 01), 3 and 2 (Fluo-N2DL-HeLa 02), 12 and 10 (PhC-C2DL-PSC 01), 6 and 4
    (PhC-C2DL-PSC 02).
  - `trif_drift\patches\main_minus_gapfix.diff` is the reverted change. It is the reverse of
    `git diff 60d807851^ 60d807851 -- bfs2/tracking/gap_closing.py`, and that file has not changed on main since
    (`git rev-parse 60d807851:bfs2/tracking/gap_closing.py 8a67368df:bfs2/tracking/gap_closing.py`).
  - `trif_drift\compare\run_matrix.md` lists the runs (rows `s7_main_minus_gapfix.*`).
  - The whole CTC export, not only the lineage: sha256 of every file in the four `<seq>_RES` folders of
    `trif_drift\runs\s7_main_minus_gapfix\bfs` against the `2f8bea617` run
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/supp7_validation_20261022/bfs_ctc/bfs`).
    `res_track.txt` and all masks are identical (Fluo-N3DH-CE 01 195/195, Fluo-N2DL-HeLa 02 92/92, PhC-C2DL-PSC
    01 300/300, PhC-C2DL-PSC 02 300/300); `bfs_params.json` and `run_config.json` differ. The same comparison
    against `ctc\runs\main\bfs_ctc\bfs` (main `8a67368df` unchanged): 170/195, 37/92, 237/300 and 281/300 masks
    identical, and `res_track.txt` differs in all four. This was run by hand on 2026-12-05; the output was not
    saved.
  - `ctc\compare\all_summaries.txt`, first section: main `8a67368df` against the `1f79d49aa` run
    (`BFS_s7_main_20261111`), CTC export, `tracking_data.json` and tracked masks equal on 38/38 sequences.
  - #849 is on main `8a67368df` (`git merge-base --is-ancestor 1ad611a15 8a67368df`) and not in `2f8bea617`, so it
    is in the run that reproduces `2f8bea617`. No run varied #849 by itself.
- **59 settings** → `settings_changes.json` there and `report.txt` section 3.
- **Outputs equal the `df2b8ce56` rerun but for `bfs_params.json`** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7/compare_vs_oct30/outputs.txt`
  (9,569 files: 9,531 identical, 38 `bfs_params.json` differ).
- **Harness, trainer and shipped model unchanged on main** → `sha256sum scripts/benchmark_ctc_tracking.py` and
  `bfs2/tracking/models/tracking_scorer.json` in the `1f79d49aa` checkout; `git diff 2f8bea617 1f79d49aa --stat --
  scripts/benchmark_ctc_tracking.py scripts/train_tracking_scorer.py` (empty).
- **#903 is the only tracking commit since `df2b8ce56`** → `git log df2b8ce56..1f79d49aa -- bfs2/tracking`.
- **The published run and its environment** → figures `data/ctc_review_2026-11-11_main/run.sh` (`BFS_TREE`,
  `PY`, `TRIC_ROOT`, `OUT`, `PAR`) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_s7_main_20261111` (logs from 2026-11-11 08:36).
- **The second run** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7/RUN_INFO.json`, `commands\` and `run_s7.py` (`TRIC_ROOT` the
  `_inputs` copy).
- **`D:\BFS_tracking_figure` moved; the TRIC copies** → `ls`, the PowerShell listing of the archive folder, figures
  `run.sh` (the copies and their checks), and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/s7/compare/report.txt` section 4 (18,910
  input files as fed, 0 mismatches against the manifest, TRIC included).
- **The S7 tables re-derive from the published run** → `verification/s7/tier2_main.sh` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/ctc/verification/s7/tier2_main_1f79d49aa.out` (PASS; the second run: tables equal, score bytes differ).
- **Model and script hashes** → `cd models && sha256sum -c SHA256SUMS` (13 OK); `original_scripts` with the command
  in README "Files" (18 OK); `sha256sum -c` of `7c8158a6…` against main's `tracking_scorer.json` (OK).
- **Beaker** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_s7_ctc_v2.40.0/REGEN_REPORT.md` and its
  two posts (`post_s7_score\report.log` ends in the `FileNotFoundError` for `/data/s7_ctc/inputs/lodo/…`;
  `post_s7_score_r2\POST_RECEIPT.json` exit 0); queue status → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`.
- **#30 restages S7** → `git show origin/feat/republish-current-main:figures/supp_figure_7.pdf | sha256sum`
  (`dca4a478…`) and `git show --stat e2f44f3`.
