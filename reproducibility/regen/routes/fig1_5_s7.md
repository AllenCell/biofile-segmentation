# Routes `fig1_5_s7`: Figure 1 (C), Figure 5 (published-masks arm), Table S3 and Supplementary Figure S7 on Beaker

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

[`fig1_5_s7.yaml`](fig1_5_s7.yaml) has four routes. They move the workstation regeneration of this group to Beaker on
the latest release (v2.40.0, image `derekt/bfs2-gpu-v2-40-0`, through `--image latest`). That regeneration is
`republish_v5/{tables3,s7}` (`jobs/tables3.jobs`, `s7/run_s7.py`) plus the Figure 1 guide's panel C commands. Every
input is uploaded from the workstation into the route's own run folder. The comparison and scoring steps run
afterwards on the workstation's CPU as `post` commands.
[`../jobs/fig1_5_s7/post_into.py`](../jobs/fig1_5_s7/post_into.py) delivers each post step's results into a new
subfolder of the delivered run folder, `<run folder>/post_<name>/`. That subfolder has its own `SHA256SUMS`, and
every file is hashed again on VAST.

Nothing in `beaker_run.py` or `regen.py` changed. Two job bodies that a plain `bfs batch` call cannot express use the
existing `plan --script` option. Their scripts are in [`../jobs/fig1_5_s7/`](../jobs/fig1_5_s7/).

| Route | Reproduces | Upload | Workspace peak | Node scratch peak | GPU slot |
|---|---|---|---|---|---|
| `tableS3_cases` | Table S3 rows "BFS rejoin fix", "BFS merge fix", "BFS rerun" (tracking half), "BFS original"; Figure 5's BFS arm and its 44 legend numbers; the Figure 5 published-masks arm, scored; Figure 1C's tracking inputs | 52.97 GB | ~62 GB (inputs + 5 cases × 1.64 GB) | ~9 GB | 5.5 h (5 tracking cases; one took 62.5 min on the L40S on 11-01) |
| `s7_ctc` | S7 and the CTC benchmark tables: BFS tracking of the 38 CTC sequences (19 public datasets) | 52.67 GB | ~54 GB | ~52 GB (the harness stages a copy of each sequence's images and detections, about 50 GB, plus ~1 GB of results) | 0.8 h, CPU only; the job still holds the slot |
| `fig1c_segment` | Figure 1C fluorescence and classification: nuclei + cell masks of scenes S0 and S8 | 0.69 GB | ~1.5 GB | ~2 GB | 0.3 h |
| `fig1c_classify` (same run folder, after `fig1c_segment`) | Figure 1C classification: features + random-forest phenotypes of S0/S8 | 1.3 MB | ~2 GB | ~2 GB | 0.2 h |

That is about **6.8 GPU-slot hours** in all, plus about 1.5 h of workstation CPU for the post steps. The
measurements:

- **Uploads:** measured by `plan` (`regen.py plan-all`, below).
- **Workspace peak:** uploads plus the finished outputs. Each route's job guard (`--min-data-free-gb` = uploads +
  `out_gb_est` + 50) is 112, 105, 52 and 51 GB.
- **Node scratch:** the job's working project, measured against the workstation run's folders. The largest,
  `s7_ctc`, fits in the ~239 GB free.
- **Fit with the largest other route:** the largest route here (62 GB) plus `fig3_F3L_pre` (386 GB) stays well inside
  the ~825 GB of workspace storage.

## `tableS3_cases`: the five Table S3 cases, one job

**The job.** It runs the five cases of `republish_v5/tables3` one after another. Each case tracks the very masks
its original run tracked, with the same source CSV, the same overrides and the same call.

- [`tables3_cases.sh`](../jobs/fig1_5_s7/tables3_cases.sh) is the `--script`.
- [`tables3_cases.py`](../jobs/fig1_5_s7/tables3_cases.py) is uploaded as an input. It is
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/tables3/bin/track_worker.py` with every path made a job
  input.
- The workstation's single image upload, 51.23 GB, serves all five cases.
- The published rule E masks (`F:\Lattice_20260626_AICS61_H2B_2.34_3.13\testing\ruleE_bridgefix_merged`, which the
  archive does not hold under that name) are uploaded since 2026-11-17 from the archive's copy of the workstation
  T3_4 case, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3/T3_4_original_pubmasks_main/segmented`:
  the same 200 file names and sha256 (its 00_index sha256 list gives the job's pin `6a270dd2…`), read by the job as
  `inputs/segmented/<variant>/stitched_with_metadata_S0/`. The podman check below ran before this, with the masks at
  `inputs/ruleE_bridgefix_merged/`.

| Case | Table S3 row | Route in the job | Masks | Code |
|---|---|---|---|---|
| `T3_1_rejoin_fix_main` | BFS rejoin fix (= Figure 5's BFS arm) | archived `run_tracking.py` call (`params_to_tracking_request` → `run_tracking`) | 2.37.2 rerun masks | image `/app/bfs2` |
| `T3_2_merge_fix_main` | BFS merge fix | same | same | image |
| `T3_3_rerun_track_main` | BFS rerun (tracking half) | `python -m bfs2.cli batch … --stages track` | same | image |
| `T3_4_original_pubmasks_main` | BFS original (= the Figure 5 guide's published-masks arm) | `bfs batch --stages track`, `lattice_training_cellpose.csv` | published rule E masks | image |
| `T3_5_ctl_rejoin_fix_8ec5ffe75` | control: the Figure 5 commit in this image's environment | as T3_1 | 2.37.2 rerun masks | uploaded `git archive 8ec5ffe75 bfs2` |

**T3_1 is here as well as in `tableS3_rejoin_fix`.** `tableS3_rejoin_fix` in `validation.yaml` is the same request
through `bfs batch`; the two were byte-identical on main. It is repeated here so that one run folder holds the
whole comparison. That gives the determinism check over cases 1–3, the Figure 5 legend numbers from case 1, and
Figure 1C's tracking inputs. It costs about 1 GPU hour. To drop it, delete its line in `tables3_cases.sh`.

**Checks in the job, recorded in each `run_receipt.json`:**

- **Hash pins:** every input is checked against a pin taken from the workstation run:
  - the 200 images, against the digest of `republish_v5/tables3/inputs/preprocessed_images_sha256.json`;
  - both mask sets, against the archived receipts' `input_masks` and T3_4's receipt;
  - the five source CSVs and file lists, by sha256;
  - the 8ec5ffe75 tree, file for file against `git archive`.
- **Image code identity:** the job records the sha256 of the image's sorted `bfs2/*.py` hash list. For v2.40.0 that
  is `0c1e680e…` (397 files), the same as `git archive f0dec5b6e bfs2` and `af631657c bfs2`.
- **Mask/JSON consistency:** each case checks its tracked masks against its tracking JSON, and runs the T210
  voxel audit.

**Where it differs from the workstation run:**

- **Image and mask folders** are `/data` paths, so the script route's written CSV differs from the original run's
  in those rows. Each deviation is listed in its receipt.
- **`project_root`, `raw`, `file_list_csv` and `csv_filepath`** name the case folder. The source CSV names
  `/data/lattice_aics61_full`, a protected folder of this workspace, and the job refuses any row that names a
  `/data` folder outside its own run.
- **`PYTHONDONTWRITEBYTECODE=1`** keeps `__pycache__` out of the uploaded tree.

**If the T3_5 control fails** (old code on the image's pandas 3.1 / numpy 2.5), the failure is recorded in its
receipt and in `tables3/SUMMARY.tsv`. It does not fail the job, so the four main cases are still delivered. A
failing main case does fail the job.

**Post 1, `post_tables3_compare`** ([`tables3_compare.py`](../jobs/fig1_5_s7/tables3_compare.py)). This runs
[`regen_main/tables3/compare.py`](../../regen_main/tables3/compare.py) unmodified, imported with its location
constants pointed at the run. First it checks the image's code digest against `git archive <RUN_INFO release_commit>
bfs2` and refuses to compare if they differ. It writes the same outputs as `republish_v5/tables3/compare`:

- `summary.md`, `differences.csv`;
- `table_S3_main.csv` (Table S3 on the release), `table_S3_side_by_side.csv`;
- `fig5_numbers_side_by_side.csv` (the 44 legend numbers);
- object diffs per case, determinism, the control, the review queue;
- Figure 1C's two tracking inputs (`candidate_tracking_data.json.gz`, `exclusion_transfer.csv`, staged from T3_1).

Exit 1 means differences or review items were found.

**Post 2, `post_fig5_pubmasks`** ([`fig5_pubmasks_score.sh`](../jobs/fig1_5_s7/fig5_pubmasks_score.sh)). This is the
Figure 5 guide's "3. Score" chain on T3_4:

- `build_partial_gt.py`: the 39-event partial CTC ground truth, rebuilt into the post's scratch;
- `partial_ctc_eval.py --official`;
- `map_review.py`: the reviewed `pr777_lattice` run onto this run;
- `compute_fig5_numbers.py --mode both`, scored against the archived bead-filtered HOCT arm;
- `verify_numbers.py`, frozen and figure mode, against the 92 published numbers.

## `s7_ctc`: S7's 38 CTC sequences

**The job.** [`s7_ctc.sh`](../jobs/fig1_5_s7/s7_ctc.sh) runs the reproduction package's own driver,
[`ctc/run_bfs.sh`](../../ctc/run_bfs.sh) `ctc`, with S7's settings:

- the app's default parameters;
- the LODO link models;
- `PAR=4`, a 6 h timeout per sequence, and `CUDA_VISIBLE_DEVICES=''` (CPU, as S7 and the workstation rerun ran).

The harness `scripts/benchmark_ctc_tracking.py` is uploaded from this checkout. It is byte-identical at v2.40.0 to
the copy S7 ran (`e8d1c047`), and the image has no `scripts/` folder. `BFS_TREE` is `$JOB/tree`, which holds the
harness and a symlink to the image's `/app/bfs2`, so `/app` itself is left as it is.

**Checks in the job** ([`s7_ctc.py`](../jobs/fig1_5_s7/s7_ctc.py) `check`, before tracking):

- every file of `<seq>/`, `<seq>_GT/` and `<seq>_ST/` of the 38 sequences must match the package's
  `data_manifest.sha256`, with nothing missing and nothing extra (as `run_s7.py preflight`);
- `run_bfs.sh` checks the link models against `datasets.csv`.

**What is delivered.** `collect` keeps the results in the workstation rerun's layout, `s7/bfs_ctc/bfs/<ds>/<seq>_RES/`
and `<seq>_RES_bfs_app/tracked/`, along with the logs, `timings.csv` and the receipts. The harness's staged copies of
the public inputs (`images/`, `detections/`, `_bfs_app/{images,masks}`) stay on the node disk, which the job deletes.

**Post, `post_s7_score`** ([`s7_score.sh`](../jobs/fig1_5_s7/s7_score.sh)). This step runs on the workstation
because the image has no py-ctcmetrics.

- It copies [`regen_main/s7/compare.py`](../../regen_main/s7/compare.py) and `guard.py`, with the `_RES` folders,
  into the post's scratch, because `compare.py` works inside its own folder.
- `compare.py score` runs the package's four `score.sh` commands (py-ctcmetrics 1.3.3, pandas 2.3.3) against the
  public ground truth on F:/D:.
- `report --inputs none` compares the rerun with the published S7, per sequence and in the rebuilt S7 tables. The
  input hashes were checked in the job, and the staged copies are not delivered.

## `fig1c_segment` → `fig1c_classify`: Figure 1 panel C

Panel C has never run on Beaker or headless; the guide lists it as "CPU-checked only". These two routes are its
first GPU run on main/release.

**Segmentation.** It uses the panel's pinned segmentation CSV, `processing_parameters_backup_pre_segmeasure_175354.csv`,
which is the closest backup and not a record (fig1_platform README).

- **Models:** the image's baked checkpoints, which are the published ones: nuclei `614022963be8`, cells
  `f9807c3daf11` (sha256 checked in the image).
- **`seg_tile_grid=cellpose`,** as the guide asks, because the pre-#806 tiling reproduces earlier masks.
- **Inputs:** the published denoised crops of S0 and S8 from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning`.
- **File list:** [`params/fig1c_file_list_S0_S8.csv`](../jobs/fig1_5_s7/params/fig1c_file_list_S0_S8.csv), the
  pinned 25-scene list reduced to the rows of scenes 0 and 8.

**Features and classification.** It uses the panel's feature CSV, with `cls_model_file` set to the classifier the
published run applied, `random_forest_classifier_20260814_084058.pkl` (sha256 `2c5d054f…`). The CSV itself names
another project's model.

**Post, `post_fig1c_compare`** ([`fig1c_compare.py`](../jobs/fig1_5_s7/fig1c_compare.py)). It compares the run with
the published project:

- masks (C1 nuclei, C0 cells; counts, IoU > 0.5 matches, Dice, owner-changed voxels);
- phenotype predictions: class counts, and the same class on matched cells.

`predictions.csv` has one row per cell label, so it maps by cells.

## Checked without submitting anything (2026-11-08/09)

Every record is in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig1_5_s7/dryrun/`.

| Check | Result | Record |
|---|---|---|
| `regen.py plan-all` on the four routes (a routes folder holding only this file); `regen.py list` on the real folder (17 routes, no route-file errors) | **4/4 pass** on v2.40.0. beaker-py parses every spec, no rewritten CSV names a workstation path, every input exists here, and `bash -n` passes on each `job.sh` | `plan_all_v2.40.0.out` |
| **The Table S3 job in the release image**: podman, CPU, `TABLES3_DRY=1` (every step up to the tracking call), inputs mounted read-only at their planned `/data/tableS3_cases/inputs/` names | **Inputs:** `check` passes (the images, both mask sets, the 4 CSVs and the 8ec5ffe75 tree, 411 files, all equal to their pins). **Cases:** all five prepare. **Imports:** bfs2 comes from `/app/bfs2` (digest `0c1e680e…` = `git archive f0dec5b6e`), and from the uploaded tree for T3_5. **Against the workstation cases:** the written CSVs differ only in the 6 path rows, and the resolved TrackingRequests (138 fields; 130 for 8ec5ffe75) only in paths and run ids. **Bug found:** a first attempt stopped on a missing `nvidia-smi` in the CPU container; that is now recorded, not fatal | `tables3_job_podman_dry.out` |
| `tables3_compare.py --local-baseline`: compare.py through the wrapper, on `republish_v5/tables3` | All five comparison outputs are **byte-identical** to `republish_v5/tables3/compare`: `summary.md`, `differences.csv`, the three CSV tables | `tables3_compare_local_baseline.out` |
| `tables3_compare.py` in Beaker mode on the dry-run case folders (a RUN_INFO naming v2.40.0 / `af631657c`) | The code-identity check passes, and the patched compare.py reads every case (none tracked, so nothing is scored) | `tables3_compare_beaker_mode_on_dry_cases.out` |
| `fig5_pubmasks_score.sh` on the workstation's T3_4 (main `df2b8ce56`) | **The chain runs end to end.** Strict CTC 38/39 (published 37/39). **`map_review`:** 5 cases need review (2 new later starts, 2 unreviewed divisions, 1 event not reproduced). **Numbers:** frozen mode gives 72/92 published numbers; figure mode refuses, as it should for a changed run. This is the baseline for the Beaker T3_4 | `fig5_pubmasks_score_local_T3_4.out` |
| **The S7 job body in the release image**: podman, CPU, inputs mounted read-only at their planned names; `run_bfs.sh ctc` replaced by its first two commands | **Inputs:** `check` passes (28,682 files, 51.5 GB, 379 s). **Commands:** `run_bfs.sh --dry-run` gives the workstation rerun's 38 commands with the job's paths. **Tracking:** Fluo-C3DH-A549 01 and 02, against `republish_v5/s7`, are byte-identical in all 30 masks, `res_track.txt` and `run_config.json`. `bfs_params.json` gains only the rows v2.40.0 added to the app defaults. **Collect:** the results are kept, not the staged inputs | `s7_job_podman.out` |
| `s7_score.sh` on the workstation rerun (`republish_v5/s7`; 46 min of CPU) | **Scores:** all four score files are byte-identical to the workstation rerun's (38/38 Valid). **Report:** every table in `compare/` is byte-identical, including the rebuilt S7 tables and the control. `report.txt` is the same text except the time stamp and the input-hash section, which `--inputs none` skips because the job checks the inputs | `s7_score_local_rerun.out` |
| **Fig 1C CPU checks.** `preflight_seg.py` logic on `fig1c_segment`'s plan (main's `migrate_params_csv`, `load_params_csv` and `validate_segmentation_config`, with input folders resolved). The repo's copy of the tool still looks under `/data/<run>/project`, so it was run from a copy fixed to the node-scratch project. Then `check_params.py` on both CSVs | **Preflight:** OK; both scenes have TIFFs, and the config is valid. **CSVs:** both load on main, with `seg_tile_grid=cellpose` | `fig1c_cpu_checks.out` |
| `fig1c_compare.py` on the published project against itself | Identical: masks of 310/332/354/385 objects; predictions 332 + 385 rows, all equal. Exit 0 | `fig1c_compare_selfcheck.out` |
| `post_into.py` against a stand-in `BFS_REPRO_LOCAL_ROOT` | **Delivery:** a post's results go into `<run>/post_test/` with their own `SHA256SUMS`, and a failing command's exit code is passed on. **Refusals:** a second post into the same subfolder is refused. **VAST:** UNC run folders resolve to their VAST name | (this table) |
| The image's baked segmentation checkpoints | `H2B_3D_compare_cpdino` `614022963be8…` and `cpsam_20250930_083829` `f9807c3daf11…`: the published ones | (this table) |

## Not covered here, and why

- **Figure 1B:** route `fig1_panel_b` in `validation.yaml`, already in the queue. It has no post step.
  [`fig1b_compare.sh`](../jobs/fig1_5_s7/fig1b_compare.sh) compares the eight S21 stage TIFFs the panel draws with the
  published run (`img_stats.py`), and can be run by hand through `post_into.py`. The command is in its header. It
  was not attached to the route because `validation.yaml` belongs to the running queue.
- **Figure 1D:** the eight S10 A rows. `s10a_F` (variant F) is in `validation.yaml`. The other variants belong to
  the S10 route group, which owns `republish_v5/s10` (archive_rows.tsv row 25), so no S10 route is added here; a
  duplicate route name would also stop the queue from loading. The Figure 1D timings are one run per variant, made
  with both GPUs idle (fig1_platform README, Gaps), so a cluster rerun is a new measurement, not a reproduction.
- **Figure 1C restaging** (the figures repo's `stage_nikon_platform_volumes.py`, `stage_platform_division.py`) is not
  run. The staging scripts refuse any source whose sha256 changed, which the release's masks will. The post steps
  compare the outputs with the published ones instead. For panel C tracking, `compare.py` reports whether the two
  staged inputs changed.
- **Figure 1C segments 2 of 25 scenes** (S0 and S8, the two the figure draws). Features and classification are per
  object, so the other 23 scenes do not change these two scenes' predictions.
- **HOCT:** Figure 5's HOCT arm, Table S3's HOCT row and S7's HOCT column are not rerun, as on the workstation. The
  archived HOCT runs stay the record (archive_rows.tsv rows 26 and 34). HOCT is not in the image and ran with SCIP
  (no Gurobi licence).
- **Figure 5 from raw** is excluded (it does not fit the workspace storage; the workstation run is used).
  **Table S3's segmentation half** (the 2.37.2 masks) is not regenerated either; those masks are the record (row 27).
- **TRIF** (S8 and Table S4, and the trif rows of S7's tables) belongs to the S8/S9/Table S4 group. S8/S9 keep their
  archived records. `s7_score.sh` rebuilds S7's tables with the published TRIF scores, as `compare.py` does.
- **Queue order.** `regen.py` reads route files in name order, so this file's routes come before `validation.yaml`'s
  once both are in the queue's checkout. Run them with `regen.py run --only <route>` if the validation routes must go
  first.
