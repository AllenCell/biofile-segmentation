# Second clean-shell re-check, 2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/`)

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/verification_all/` (for example `critic.py`, `integrator_0.log`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/`.

**Headline: 117 of the 119 guide commands reproduce their records. One cannot run as the Figure 5 guide writes it but passes with the script's full path, and one Figure 4 check could only be partly rebuilt.** No figure regressed: every journal file except Figure 6 rebuilt with its published sha256.

## How it was run
- **Runner.** Each command ran through `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/run_job.sh` in a new process. The process saw only `PATH`, `HOME`, an empty `CUDA_VISIBLE_DEVICES` and `GIT_OPTIONAL_LOCKS=0`. Each log is `rerun2/<job>.out`, and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/status.txt` has every exit code and wall time.
- **Lanes.** `lane_a.sh` ran every command that uses the figures checkout's environment, one at a time. `lane_b.sh` ran the standard-library, conda, git and `gh` checks alongside it. `lane_d.sh` ran the `datasets_verification` checks.
- **Comparison.** `compare_records.sh` and `cmp_record.py` diff each output against the guide's record, ignoring paths, timestamps and wall times. The per-pair results are in `compare_records.txt`.
- **Figures checkout** (`/home/derekt/bfs_wt/figrep_fig1`, at 958e372):
  - I moved its `.venv/` and `results/` aside, rebuilt the environment from `uv.lock` (CPython 3.13.14), and built everything from an empty `results/`.
  - Afterwards I put the originals back. The checkout is `git status`-clean.
- **Published files.** Compared against `git archive 1e45cf4 figures`. That copy equals `figures/` at 958e372 file for file.
- **BFS main.** `/home/derekt/bfs_wt/main_repro` at f30b1d277, run with the bfs2-trt11 interpreter. It is still clean.
- **No GPU** was used.
- **Writes outside `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/`.** Nothing on C:, D:, F: or in any guide folder was written: a `find -newer` over `reproducibility/` showed only the Figure 6 workflow's own files. The exceptions:
  - The 2.5 GB scratch folder inside `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/` was deleted after the run.
  - Two temporary list files in `/dev/shm` were deleted within the same command.
  - Two working notes first went to my session scratchpad, then were moved and deleted with the scratch folder.
- **Local paths in the logs** are replaced with placeholders such as `<FIGREPO>` and `<BFS checkout>`.

## Pass/fail per command

| Result | Commands |
|---|---|
| **PASS, record reproduced** | **Fig 1:** tier 1 (`595f5056…` byte-identical, isolated rebuild passes); t2_reextract, meshes, classifier, sources (139 OK), perf_logs (43.76×/3.067×), params; pins 4/4; tune_analyze. **GA:** tier 1 (TIFF `2893228f…`; PDF differs only in `/CreationDate`); t2_abstract; pdf_date_check run with the arguments the guide now gives; pins; tune. |
| PASS | **Fig 2:** `run_all.sh` (a1–a12, g1, rescore, export, S2 and S3 checks all equal their records; Fig 2/S2/S3 tier-1 status 0); ef0a2c2_public (`archive/fig2-4-ef0a2c2b` = ef0a2c2b37f9…); f2_facts; gui_labels; nd2_s3; parity pytest (12 + 16 passed on main); check.sh (44 tune analyze, 0 errors). |
| PASS | **Fig 3:** tier1/build.sh (`b1aa692f…`, montage `2cd573c3…`, S4 `23a0d2bb…` and its pages identical; 6 SVGs equal after normalisation); raster compare (0 differing pixels); verify_crm with the report folder pre-created (PASS); fonts; compare_heads; rescore; export (7/7); reextract (72/72); npz_determinism; manifest_coverage; run_work_checks (24/24, differing only in dict/set order); check.sh (37 tune analyze, 0 errors). |
| PASS | **Fig 4:** tier1/run.sh (`fa28318d…`, `c13b1418…`, `e8401df4…`); hidden_drives; render_diff (0 pixels); restage_overlays; verify_figure4_overlays (PASS, but see gap 4); make_workspace plus a1–a10, pin, mask_locations, both rescores; g, g2, py; f2h_prep_windows; prep_checks.sh (6/6 equal, which closes the old "NOT RUNNABLE" item); gitattributes_check (17 files byte-exact); build_prep_index (7 pins and the index identical; my `diff -r` exits 1 only because of the new `.gitattributes`); check.sh (87 tune analyze, 0 errors). |
| PASS | **Fig 5:** tier1.sh (`6ffbf9fb…`, 44/44 numbers); hash_chain; rescore (11/11); v33_rerun.sh (byte-identical, 92/92); pins; tune; merge check with the full script path, on main f30b1d277 (198/200; T0165 and T0205 differ exactly as in the d41 record, and all 200 frame lines are equal once times are removed). |
| PASS | **CTC/S7:** s7 tier1 (`9e30fe8c…`); tier2_checks (including both negative controls); reuse_vs_previous; check_dryrun (38 + 40 identical); `models/SHA256SUMS`; published `build_tables.py` (REFERENCE: IDENTICAL); both dry runs; LODO `train` (10 json files, `lodo_division.csv` and `ship.json` `7c8158a6…` identical); `original_scripts` 18/18 copies and originals match. |
| PASS | **S1:** tier1 (`59064c66…`); restage (18/18); nellie; pytest (the same 7 passed); `figrepo_hashes.sha256` 2/2 and `model_hashes.out` 12/12, which closes the old `s1_10` FAIL; params; log_extract; timeline; megaseg_epoch; venv_vs_tag (exit 1 by design); check.sh (7 tune analyze). |
| PASS | **S5:** tier1 (`b5f4013e…`, review PDF `ee307ff6…`); pdf_fonts; masks_vs_figure3 (72/72); population; membrane_cnr; replay; legend_numbers and round_counts (both 0-line diffs, so the old stale record is fixed); facts; crops (56/56); pytest (69 passed). |
| PASS | **Tables:** tier1 (S1–S4 CSVs and `.md` byte-identical; xlsx differs only in timestamps); tables_check; s3_rescore; s3_review; s3_inputs; s1_training_sets; s3_code_public; check.sh. |
| PASS | **Performance:** `run_all.sh` exits 1 as documented. It now writes only to `SCRATCH`, and the records beside it are untouched. Also pins, and tune analyze (22 rows, 0 errors). |
| PASS | **Common and datasets:** track_parity (12 passed); archive_branches (all 6 heads as recorded); github_commits; verify_manifests; network_check (equal, but I ran it from a copy; see gap 5). |
| **NOT RUNNABLE AS WRITTEN (1)** | Fig 5 README "current main" merge check: `python - cpu all < reproducibility/fig5_lattice/masks/merge_check.py`. A main checkout has no `reproducibility/` folder ("No such file or directory"), and `python` is not specified. |
| **PARTIAL (1)** | Fig 4 `figrepo_state.out`: no command is recorded. Only its first 7 lines could be rebuilt, and they are equal. |

## Static checks

| Check | Result |
|---|---|
| Relative links | 29 `.md` files, 164 links (`link_check.py`, GitHub-style slugs): 0 broken. The integrator's `critic.py` would misreport anchors containing `_` and misses `*.log` files when checking for ignored files. |
| Scratch, /tmp and per-agent paths | No README or EVIDENCE contains a `/tmp`, scratchpad or per-agent verification-copy path. What is left is listed in gap 8. |
| `datasets.csv` spot-check (`dataset_spotcheck.py`) | 60 rows: all 37 that name Fig 6, plus 23 drawn by fixed seed and spread across hosts. 55 OK, 0 mismatches. 5 code rows were resolved with git and `gh`: S7's `175cfb187` and `dd9e9218` and figures commit `4011961` are on local branches only; the other two code rows are on GitHub archive branches. The "in progress" Fig 6 rows have grown, and the two "not yet created" rows are still missing, both as the CSV says. |
| `coverage.md` | A fresh `extract_paths.py` + `coverage.py` run gives exactly the committed set of paths outside `fig6_liberali/`. The Figure 6 guide gained 10 path mentions during the run: 6 map to rows, and 4 are drive roots in prose, an explained category. So there is no unexplained gap, but coverage needs regenerating once Figure 6 is final. |
| FORCE_ADD lists | They cover all 28 ignored files in guide folders exactly. They miss the 70 ignored `verification_all/*.log` files. All guide `*.sh` are mode 755 on disk, but git stores 100644 (`core.filemode=false`). |

## Remaining gaps (documentation)
1. **The index `README.md` is stale; no writer owned it.**
   - It still says the Fig 5, S1, S7, tables and performance scripts run a plain `uv sync`. None does now.
   - Fig 2 row: "20 of 21 checks; exception g1" — all are now equal.
   - Fig 4 row: says the `prep_runs`/`match_snapshots` arguments are unrecorded — they are now in `prep_checks.sh`.
   - S1 row: says `model_hashes.out` names a per-agent path — fixed.
   - S8 row: says `run_all.sh` had to be run from a copy — fixed.
   - S9 row and the commit table: say the out-of-core commits are not on GitHub (HTTP 422). They are now on `archive/s9-ooc-*`.
   - The ef0a2c2 row: says "the Fig 2/3/4/GA/S5 guides still call it unpushed" — they no longer do.
   - The `archive/fig5-tableS3-*` branches are not mentioned.
   - S10 row: says the input folder is unhashed — the hashes are now recorded.
   - The commit table lacks the local-only commits `175cfb187`, `dd9e9218` and figures `4011961`.
   - The packaging section does not mention the FORCE_ADD lists or the ignored logs.
2. **70 cited `verification_all/*.log` are in no FORCE_ADD list.** `SUMMARY.md` links all of them, and the index and the Fig 2 README/EVIDENCE cite `integrator_0.log` and `integrator_4.log`. The rerun2 logs are named `*.out`, so they are not ignored.
3. **Fig 5 merge-check command** needs the script's absolute path and a named interpreter that has bfs2's dependencies.
4. **Fig 4 `verify_figure4_overlays.py` rewrites the tracked `docs/figure4-overlay-verification.json`** in the figures repo, and the guide does not warn about it. I restored the committed bytes afterwards.
5. **`datasets_verification/network_check.sh` overwrites its own record** (`network_stat.tsv`), the same problem `performance/run_all.sh` used to have.
6. **Commands that are not written down:**
   - the rest of Fig 4 `figrepo_state.out`, and `f2h_producer_copy.out`, `runtime_hashes_check.out`, `pin_compare.out`;
   - the exact pytest lines behind the S1, S5 and Fig 2 parity records;
   - the `nd2_s3.out` loop;
   - a check for `ctc/original_scripts/SHA256SUMS`, which `sha256sum -c` cannot read.
7. **The CTC LODO rebuild** says "run from main", but its `--table` path exists only on the PR branch.
8. **Workstation paths that remain** (none is a scratch path; a colleague cannot open them):
   - 8 run checkouts under `/home/derekt/bfs_wt/`, each paired with its commit: ctc README:56 and EVIDENCE:25; fig5 README:74 and EVIDENCE:111; performance README:122–140.
   - An agent worktree on line 1 of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig5_lattice/masks/merge_check_main_d41_cpu_200.txt`.
   - `figrep_fig1` in the resolved-path column of `datasets_verification/path_occurrences.tsv` (2,289 rows) and `coverage_map.tsv` (47 rows).
   - The integrator's own logs and `SUMMARY.md`.
9. **Wording.**
   - The GA README's "5 bytes" of `/CreationDate` varies between builds; this pass saw 5 and 6.
   - Fig 2 README line 547 says the F: checkout `bfs-paper-figures-boundary-alignment` is "at 4011961". It is at `e55b851`.
10. **Figure 6** is not covered by this pass.

## What only the authors can resolve
- **Packaging.**
  - Commit the work; none of it is committed yet.
  - `git add -f` the 28 FORCE_ADD files and the 70 logs, or fix `.gitignore`: `ENV/` matches `env/` because of `core.ignorecase`, plus `original_scripts/` and `*.log`.
  - `git update-index --chmod=+x` the shell scripts.
- **Code only on this workstation.** Push archive branches or bundles for BFS `175cfb187` and `dd9e9218` and figures `4011961`.
- **Missing or unhashed data.**
  - The two Nikon1 2025-11-18 ND2s are gone from `\\allen` (S3 copies exist).
  - The four black references were not found.
  - The S1 raw ND2 is unhashed.
  - The Fig 5 step-2 input folder is deleted, and that run's container command was never recorded.
- **Provenance only the authors know.**
  - Which scoring script produced S7's scores.
  - The Fig 1 panel C file list.
  - The graphical-abstract runner's launch command.
  - The high-power preprocessing BFS versions.
  - The S3/S5 reviewers and annotators.
  - Fig 2's training masks and the legend's "23 volumes".
- **Manuscript and figures-repo fixes** (reported in the guides, not fixed):
  - Fig 3 legend "0–8 CNR" against the 0–7 axis.
  - S8 legend "4.5% dividing per frame" against 0.70–0.79% realised.
  - Table S1 training text for the Fig 3 rows.
  - The S1, S3 and S4 release manifests.
  - The `figures/matched_*_20260922*` folders.
  - The graphical-abstract PDF `CreationDate`.
  - `verify_figure4_overlays.py` writing a tracked file.
  - The three stale figures-repo verifiers (`verify_figure1_reproduction`, `verify_submission_defaults`, `verify_segmentation_scaling_reproduction`).
- **Decisions.**
  - The 19 `decide` rows in `datasets.csv`.
  - How the 476k absolute symlinks and the six F: worktrees should survive a copy to VAST.

## Not re-run
- **GPU or `\\allen` steps:**
  - all "Run it yourself" `bfs batch` runs and `run_one.sh`;
  - Fig 5 step 3, HOCT, and the GPU merge check;
  - the CTC tracking runs (dry-run only);
  - MegaSeg and the S8–S10 harnesses.
- **Commands that would write to F::** the Fig 4 prepare, supervise, score and stage scripts.
- **Long jobs no guide records as run today:**
  - the full 50-scene Fig 2/Fig 3 rescoring;
  - CTC `score.sh` end-to-end and `train_tracking_scorer.py label`;
  - the `data_manifest.sha256` check (TRIF alone is 371 GB);
  - the Fig 5 v33 steps before `compute_fig5_numbers.py`;
  - `walk_all.sh` and the 56 single-file hashes.

Everything is in /home/derekt/bfs_wt/reprodoc/reproducibility/verification_all/rerun2/ (126 `.out` logs, about 1.3 MB). The files to open first:
- status.txt
- compare_records.txt
- compare_records.sh
- cmp_record.py
- run_job.sh
- lane_a.sh, lane_b.sh, lane_d.sh
- link_check.py, path_scan.py, dataset_spotcheck.py
