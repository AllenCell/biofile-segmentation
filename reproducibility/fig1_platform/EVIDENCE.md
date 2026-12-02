# Figure 1 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

Each line gives a claim from `README.md`, then the file or command that checked it. FIGREPO is a detached copy of
bfs-paper-figures at PR #8 head `958e372ae92762d2ba15a16d0a063737fad42f5e`. PUBLISHED is a read-only copy of that
commit's `figures/` folder. All checks ran on 2026-10-27 in WSL on the workstation, CPU only
(`CUDA_VISIBLE_DEVICES=""`). F: and D: were read, never written. In the recorded outputs, local paths are replaced by
`<FIGREPO>`, `<PUBLISHED>`, `<tmp>` and `<isolated tmp copy>`.

**Re-running.** `<BFS>` is the root of the BFS checkout that holds this folder. Each command below names its
working directory where it needs one.

- Tier 1: `FIGREPO=<figures checkout> PUBLISHED=<its figures/ or a copy> OUT=<new dir> bash <BFS>/reproducibility/fig1_platform/verification/tier1/run.sh`.
  The script writes local paths as `<FIGREPO>`, `<PUBLISHED>` and `<isolated tmp copy>`.
- Tier 2. The working directory must be the figures checkout, because `uv run` uses that project's environment:

  ```bash
  cd <FIGREPO>
  uv run --frozen --extra images python <BFS>/reproducibility/fig1_platform/verification/tier2/t2_reextract.py $PWD
  uv run --frozen --extra images python <BFS>/reproducibility/fig1_platform/verification/tier2/t2_meshes.py $PWD
  uv run --frozen --extra images --with scikit-learn==1.9.0 \
      python <BFS>/reproducibility/fig1_platform/verification/tier2/t2_classifier_replay.py $PWD
  python3 -I <BFS>/reproducibility/fig1_platform/verification/tier2/t2_sources.py $PWD          # standard library only
  python3 -I <BFS>/reproducibility/fig1_platform/verification/tier2/t2_perf_logs.py $PWD /mnt/f/BFS2_perf_benchmark_20260826   # the August run: not archived
  python3 -I <BFS>/reproducibility/fig1_platform/verification/tier2/t2_params.py                # standard library only
  ```

  The earlier version of this list gave `verification/tier2/…` paths relative to this folder, while the working
  directory had to be FIGREPO, so it could not be typed as written. The absolute form was checked on 2026-10-27 in
  a clean shell (`env -i`): `t2_meshes.py`, `t2_perf_logs.py` and the abstract's `t2_abstract.py` printed output
  equal to their `.out` files. The only extra lines in the records are the timing and `exit=0` lines appended by
  hand. The integrator had already re-run all five original scripts (`../verification_all/SUMMARY.md`, rows
  `fig1_2`–`fig1_6`).
- Pinned CSVs: `python3 <BFS>/reproducibility/common/pin_params.py <BFS>/reproducibility/fig1_platform/paper_params/SOURCES.tsv --check`.
  To validate them, run `PY=<bfs2-trt11 python> bash <BFS>/reproducibility/common/tune_analyze_pins.sh <BFS>/reproducibility/fig1_platform/paper_params/PINS.tsv`
  from the root of a checkout of current main (main does not contain `reproducibility/` yet).

Each `.out` file is the output of the run that the guide cites.

## Figure, build and tier 1
- The PR #8 head is 958e372 and the published `figure_1.pdf` sha256 is `595f5056…`. The published PDF equals the
  FIGREPO copy → `git log -1`, `sha256sum` of both copies.
- v53 was built 2026-10-27 21:02 UTC at 995c91b, and its outputs equal the published files. The PDF was last
  changed in 1e8265a → `figures/provenance/figure_1.json` (last version), `git log -1 -- figures/figure_1.pdf`.
- Panel inputs (the 25 data files the build read) → the `inputs` list of the provenance record, and
  `t2_sources.out` lines `input[figure_1]`.
- Panel A order equals `PIPELINE_STAGES` → `STAGES` in `src/bfs_figures/library/visualize/platform_panels.py`, and
  `bfs2/config/stages.py` lines 14–22 in the BFS worktree (872929ce1).
- `--extra images` is required. With only `uv sync --frozen`, `figure-1` and `graphical-abstract` stop with
  `ModuleNotFoundError: No module named 'skimage'` → first build attempt (not archived), and `pyproject.toml`
  `[project.optional-dependencies].images`.
- PDF/AI byte-identical, pixel-identical at scale 2 and 4. Preview PNG pixel-identical. SVG equal after
  normalisation → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/compare.out` (`compare_builds.py`).
- SVG differences are `<dc:date>` and the random `p…`, `m…` and `image…` ids. The 21 embedded PNGs are
  byte-identical → `compare_builds.normalise_svg`, plus an interactive decode of every embedded PNG (not archived).
- The isolated rebuild is byte-identical with F:/D: reads blocked → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/crm_report.json`,
  `crm_verify.out`.
- Build times 82.8 s (first build) and 106.7 s (`run.sh`), peak RSS 3.7 GB → `/usr/bin/time` in the first build
  log (not archived) and `tier1/out/build.log`.
- Runtime versions and uv.lock sha256 → `tier1/out/env.txt`. Fonts and their sha256 → `crm_report.json` `runtime.fonts`;
  `sha256sum /mnt/c/Windows/Fonts/arial*.ttf`; `FONT_DIRECTORIES` in `src/bfs_figures/settings/style.py`. Earlier
  receipt (Python 3.13.14, uv.lock `33724792…`, same font hashes) → `docs/crm-reproduction-verification.json`.
- The `bfs` provenance field comes from the build machine's BFS checkout → `_bfs_version` in
  `src/bfs_figures/library/provenance.py`. No `bfs2` import → `grep -n "bfs2"` over `figure_1.py`, the
  `platform_*.py` modules, `settings/` and `provenance.py` (no hits).
- `verify_figure1_reproduction.py` fails on the missing tracking table →
  `tier1/out/verify_figure1_reproduction.out`, and the `data_paths` list in that script.

## Panel B
- Recipe hash, source paths, shapes, spacing, sampling, camera, windows and gammas → `metadata.json`
  `restoration_*` entries and `restoration_recipe`; `scripts/stage_figure1_restoration.py`.
- Every source sha256 and size matches → `tier2/t2_sources.out`. This covers the 8 stage TIFFs, 2 BR projections, 2
  QC CSVs and the project config.
- The 8 volumes rebuild array-identically → `tier2/t2_reextract.out`, section B.
- The raw and denoised C1 files are the Figure 2 F2-L-S21 inputs → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/a12.out` lines 6–7,
  with the same 16-hex prefixes as `t2_sources.out`.
- Run `run_20260624_163345_98844736` logs the S21 `save_raw`, `black_reference` (BR projections) and
  `z_attenuation` steps. Log sha256 `b4fbb18c…` → `grep S21` and `sha256sum` on
  `logs/bfs2_20260624_163344.jsonl`.
- The S21 stage TIFFs are dated 16:35–16:44 → `ls --time-style=+%F_%T` of the four stage folders.

## Panel C
- Scenes, z planes (100 → 50 µm, 76 → 38 µm), shapes, spacing, source paths and hashes, selection text, and 354 of
  385 rows → `nikon_platform.json`, `nikon_classifier.json`, `t2_sources.out`, and `t2_reextract.out`
  ("S8 labels in mask: 354; predictions for S8 T1: 385").
- Planes, volumes, display limits, phenotype CSV and visible class counts are reproduced → `t2_reextract.out`,
  section C. Meshes → `t2_meshes.out`.
- Classifier replay → `t2_classifier_replay.out` (scikit-learn 1.9.0, joblib 1.6.0, installed ephemerally by
  `uv run --with`).
- Segmentation runs, settings, BFS 2.30.1, `git_commit` null and no artifact checksums →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/CAAX_FineTuning/performance_reports/provenance_run/<scene>/provenance_run_20260809_{184915_ed95be99,164000_ae134cf7}.json`
  (`success`, `bfs2_version`, `request_params`, `artifact_checksums`).
- Mask mtimes match the run end times → `ls --time-style=+%F_%T` of the two segmented scene folders.
- Model hashes: nuclei `614022963be8…` (2.30.1 and 2.31.2 copies identical), cell `cpsam_20250930_083829`
  `f9807c3d…`, Figure 3 CPSAM `8ffcbad4…` → `sha256sum`. That the nuclei hash is the Figure 2 cpdino checkpoint →
  `../fig2_h2b/README.md` checkpoint table (`61402296…`).
- Feature and classification runs, BFS 2.31.0 → `provenance_run_20260825_{073725_bee206bd,075550_1a932f34}.json`.
  `predictions.csv` mtime 07:55:54 → `ls`.
- Class names → checkpoint `class_names` printed in `t2_classifier_replay.out`.
- Division selection, crops, planes and source paths → `platform_division.json`, `scripts/stage_platform_division.py`,
  `t2_reextract.out` (101 qualifying divisions).
- The tracking run is documented in the Figure 5 guide → `../fig5_lattice/README.md` line 64 (step 3, frozen as
  `candidate_tracking_data.json.gz`).

## Panel D
- Every segment-row number and the 43.8 / 3.07 folds → `tier2/t2_perf_logs.out`.
- The archived CSV is CRLF and equals the frozen CSV after LF conversion → `t2_perf_logs.out` (first two lines).
- Variant parameter differences → `t2_perf_logs.out` ("params X vs A").
- Variant A details:
  - flow smoothing `smoothing flows with ZYX sigma=[2.0, 0.0, 0.0]`, `mask_harmonization … mode=nuclei_by_cell`,
    input paths, shape (197, 810, 803), and both models → `logs/seg_A_cp_default.log`;
  - percentile stretch 1–90, batch 32, anisotropy, GPU 1 → `configs/seg_A_cp_default.csv`.
- Engine handling in F: cached nuclei plan, cell build 56.39 s, ONNX/plan cache under
  `C:\dev\BFS_main_build_opencv5\BFS\.trt_cache` → `logs/seg_F_trt_roi_ds2.log`.
- bfs2 imported from the 2.31.2 venv during denoise → `den_*.log` warning paths. Denoise `preprocessing_total`
  values; P2 has no log → `ls logs/`, `grep "completed in" den_*.log`.
- Install versions → dist-info folder names in `C:\dev\BFS2_2.31.2_3.14t\BFS\.venv\Lib\site-packages`,
  `pyvenv.cfg` (3.14.5 free-threaded), `bfs2-2.31.2.dist-info/direct_url.json` (installer wheel).
- Modified files:
  - `orchestrator.py` and `trt_compile.py` differ from `git show v2.31.2:…` and equal `git show c7a9e5de9:…` →
    sha256 comparison;
  - 13 files are newer than `bfs2-2.31.2.dist-info/METADATA`, 4 dated 08-25 and 9 dated 08-27 →
    `find … -newer … -printf '%T…'`.
- #714 is not in v2.31.2 and merged 2026-08-26 10:47; #717 added the script 2026-08-27 13:41 →
  `git log --grep '#714'`, `git merge-base --is-ancestor`, `git log --diff-filter=A -- scripts/benchmark_performance.py`.
- Input hashes (`57914aa8…`, `fd68346a…`) → `sha256sum` of the two LabelFree_Crop TIFFs. They equal the label-free
  example hashes in `metadata.json`.
- GPU snapshot ranges → `cat gpu_snapshots/*.txt`. Hardware, driver and the GPU 0 note → `RESULTS.md`.

## Run it yourself (checked 2026-10-27)
- **Pinned files equal their sources** once CR is removed. Source paths, source sha256, CRLF line counts and pinned
  sha256 → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/SOURCES.out`, written by `common/pin_params.py`. `--check` re-reads F:.
- **Panel B snapshot.**
  - It was written in the second the run started: its name and mtime are 2026-06-24 16:33:45, and the run id is
    `run_20260624_163345_98844736` → `ls --time-style=+%F_%T configs/`, and the log's `run_id`.
  - It is byte-identical to the 16:33:29 snapshot → `sha256sum`.
  - It agrees with every setting the log prints → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier2/t2_params.out`, section 1 (7 OK, 0 failures).
- **Panel C segmentation.**
  - No snapshot or backup has an mtime inside either run (16:40:00–17:00:33 and 18:49:15–18:53:07) → `ls` of
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` and its `configs/`.
  - The 92/97 and 90/97 agreements, the 5 and 7 differing fields, and the fact that S0 and S8 requests differ only
    in their input and id fields → `t2_params.out`, section 2.
  - Neither panel C CSV has a `seg_tile_grid` row → `grep -c '^seg_tile_grid'` (0).
  - Main fills missing rows from the registry, warns about `seg_tile_grid`, and defaults it to `anchored` →
    `migrate_params_csv` and `CHANGED_DEFAULTS` in `bfs2/config/params_io.py`, and `_default_params.py` (value
    `anchored`) at `f30b1d277`.
- **Panel C features.** The snapshot's time equals the run start, and its channels and input source equal the
  receipt → `t2_params.out`, section 3. The features log reads `Mode: CLI (headless)` →
  `performance_reports/ProcessingLogs/features_20260825T073725967963_174f59.log`.
- **The CSV's `file_list_csv` names `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Labelfree_8816_3D_BoundingBox/…`** → `grep ^file_list_csv`. The project
  list's mtime is 2026-08-09 10:34:31 → `ls`.
- **Validation on main** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/paper_params/tune_analyze.out`: `f30b1d277`, 0 modified tracked files, every row exit 0,
  0 errors.
- **`bfs batch` migrates its CSV in place** → `bfs2/cli.py` `BFS2CLI.batch` calls `migrate_params_csv(params_path)`
  before `load_params_csv`, at `f30b1d277`.
- **The GUI labels exist on main**:
  - "Change project", "Create Project Dir" and "Import Parameters CSV" → `bfs2/ui/streamlit_app/app.py`;
  - "Skip if exists" → `pages/{preprocessing,features,track}.py`;
  - "Skip if Exists" → `pages/segment.py`;
  - "Force Rerun All" → `pages/pipeline.py`.

  This was checked by `grep`. **No GUI run was made here.**
- **Track-page parity on main** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_main.out` (12 passed). The Figure 6 GUI-vs-headless
  evidence is cited, not re-checked.
- **Tier-1 scripts now write placeholders.** `run.sh` was changed to replace the local figures-checkout path and the
  verifier's temporary `bfs-crm-reproduction-*` folder itself, where the recorded files had been edited by hand. A
  clean-shell re-run gave the recorded results → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/rerun_2026-10-27.out`. The only differences are
  wall times, the uv-chosen Python (3.13.14 against 3.13.12), new SVG hashes and the abstract PDF's date.
  `figure_1.pdf` is still `595f5056…`.

## Not checked
- The ND2 acquisitions, the preprocessing of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` crops, any mask regeneration, the `wall_s` and
  `dims_processed` columns, and the denoise rows.
- Any run of the pinned CSVs: no stage was executed with them, on main or otherwise (no GPU was used).
- The panel B settings the log does not print, and which file list the 2026-08-09 segmentation runs loaded.

## Status on BFS main 1f79d49aa (checked 2026-11-12)

All checks ran in WSL on the CPU (`CUDA_VISIBLE_DEVICES=""`). A GPU benchmark was running, so no BFS stage was run,
and no figure was built, staged or published. Figures-repo files were read with
`git -C <figures worktree> show <ref>:<path>` from the fetched refs `origin/main` (`b9e05d5`),
`origin/feat/stage-all-figures` (#29, `db44e24`) and `origin/feat/republish-current-main` (#30, `5895d72`). The BFS
tree was the clean checkout of `1f79d49aa` at `/mnt/c/dev/bfs_wt_main_1f79d49`, which was left unmodified. The
records are in `verification/main_1f79d49aa/`.

- **Published page.**
  - Claim: `figure_1.pdf` on figures main is `8dec0673…`, v65, built at `5526b2c`. Its inputs differ from v53's only in
    `data/performance/results.csv`.
    Checked by: `sha256sum` of `git show origin/main:figures/figure_1.pdf`, and a diff of the `inputs` lists of the
    last versions of `figures/provenance/figure_1.json` at `958e372` and `origin/main`.
  - Claim: versions 58–65 and #30's v66 (`a7faaed`, bfs `1f79d49aa`, tracking `920d2ed8…`) all wrote the same PDF.
    Checked by: the same records, at `origin/main` and #30.
  - Claim: panel D draws the A–G rows of the October table, and the legend gives 28.4 / 3.18 / 2.46.
    Checked by: `figure_1.py` and `performance_ladder` in `platform_panels.py` at `origin/main`, and
    `data/performance/results.csv`.
- **What Figure 1 draws from `metadata.json`.**
  - Claim: `restoration_detail` reads only the 8 `restoration_*` entries.
    Checked by: `platform_panels.py` lines 157–182.
  - Claim: the 6 other non-S1 entries are read only by `multiscale_detail`, which only
    `scripts/review_figure1_dual_channel.py` calls.
    Checked by: `git grep multiscale_detail origin/main`.
  - Claim: S1 draws `tom20_denoised`, `megaseg` and `nellie`.
    Checked by: `label_free_structure.py`.
  - Claim: `stage_s1_from_run.py` (#29) replaces those 3 and keeps the other 14.
    Checked by: its docstring and the `kept` note.
- **Stagers.**
  - Claim: #29 has no `figure_1` stager.
    Checked by: `STAGERS` in `scripts/stage_from_run.py`.
  - Claim: `stage_s10_from_run.py` requires the S10C arms.
    Checked by: `stage()` → `reproducibility_frames()`, which raises when an arm is missing.
  - Claim: `stage_figure1_restoration.py` refuses changed sources.
    Checked by: its line 48, `Source changed from the approved volume`.
  - Claim: `stage_nikon_platform_volumes.py` has its project fixed and replays the classifier exactly.
    Checked by: `PROJECT =` and the `assert_array_equal` / `assert_allclose` calls.
  - Claim: `stage_figure1_examples.py` reads two named run receipts.
    Checked by: `stage_fluorescence`, `stage_label_free`.
- **Routes against main.**
  - Claim: the four Figure 1 CSVs have 4 columns, migrate and load on `1f79d49aa`, and build their requests. 43
    registry rows are new since `df2b8ce56`, none changed default, and none was removed. The paper pin inherits
    `zatt_debris_mask=True`, `zatt_debris_clamp_fit_end=True`, while `F2-L_main.csv` keeps both `False`. The rows that
    stay unregistered are read by nothing, or are the run's own `tp_start`/`tp_end`/`num_timepoints` = 1. `batch` is
    defined on `CSVParityBFS2CLI`. Every GUI label the guide names exists.
    Checked by: `route_check.py` → `route_check.out` (0 failures). Run without `-I`, because the `bfs2-t114` env finds
    `platformdirs` only in the user site, and a first run with `-I` failed the segmentation request on that import
    alone.
  - Claim: the pinned CSVs equal their F: sources.
    Checked by: `python3 -I ../common/pin_params.py paper_params/SOURCES.tsv --check`, which gave 0 mismatches.
  - Claim: between v2.40.0 and `1f79d49aa`, `bfs2/` changed only in #897, #900, #902 and #903 (plus the release bump).
    Checked by: `git log af631657c..1f79d49aa -- bfs2/`.
  - Claim: v2.40.0 contains #872, #873, #877, #879, #880, #882, #893 and #894.
    Checked by: `git merge-base --is-ancestor <commit> af631657c`.
  - Claim: #900 changes only the branch where `extent_authoritative and debris_mask and debris_clamp_fit_end` holds.
    Checked by: `git show 10021906b -- bfs2/preprocessing/`.
  - Claim: #902 has a blank default and applies to selfcal only, and panel B's pin has `denoise_method=constant`.
    Checked by: its commit message and the pin.
  - Claim: #877 added `profiling` to `PIPELINE_STAGES`.
    Checked by: `git diff df2b8ce56 1f79d49aa -- bfs2/config/stages.py`.
- **#893 and panel C.**
  - Claim: in the published table, Solidity equals Extent for every object, and the classifier reads 8 of the columns
    #893 changed.
    Checked by: `features_893_check.py` → `features_893_check.out`.
- **Panel B on Beaker v2.40.0.**
  - Claim: 6/8 S21 stage TIFFs are byte-identical, both denoised differ, and the two routes agree.
    Checked by: `beaker_v2.40.0_panel_b.out`, which compares the runs' `SHA256SUMS` on VAST (read with `cmd.exe /c
    findstr`) with `tier2/t2_sources.out`.
  - Claim: panel B ran BFS 2.22.3 @ `c5351fe1`.
    Checked by: `../fig2_h2b/README.md` (low power, provenance record `2aca943f…`), and
    `../regen_main/preprocessing/RESULTS.md` §1b. The panel B pin's source sha256 `f285dd13…` equals
    `F2-L_as_run_2.22.3_c5351fe1.csv`.
  - Claim: the eager-fp32 vs TensorRT figures are 1.9–2.4 vs 9.3–11.3 mean |Δ|.
    Checked by: RESULTS.md §4.4 item 3.
- **Panel C on Beaker v2.40.0, and tracking.**
  - Claim: the mask and phenotype numbers.
    Checked by: `beaker_v2.40.0_panel_c.out`, copied from `D:\BFS_regen_beaker_20261108\posts\fig1c_classify_1.out`.
  - Claim: the same `candidate_tracking_data.json.gz` `920d2ed8…` on Beaker v2.40.0, `df2b8ce56` and `1f79d49aa`.
    Checked by: the same file (from `tableS3_cases_1.out`), and the two workstation `compare/summary.md` files.
  - Claim: the queue's status of each route.
    Checked by: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md` (state of 2026-11-12T17:56Z).
- **Division example on `1f79d49aa`.**
  - Claim: the same parent, daughters, frames, planes, crops and centroids, and the T0104/T0105 masks byte-identical.
    Checked by: `division_replay.py` → `division_replay.out`, which also re-hashes the two F: lattice images.
- **Moved data.**
  - Claim: `D:\BFS_tracking_figure` is gone from D: and is at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/…`.
    Checked by: `ls /mnt/d`, and `D:\BFS_repro_main_20261111\_inputs\fetch.sh`.
  - Claim: the two division masks are there with their recorded sha256, and every other staging source exists.
    Checked by: `sources_exist.py` → `sources_exist.out` (PowerShell `Get-FileHash` for the two moved masks).
  - Claim: `regen/routes/fig1_5_s7.yaml` `RERUN` and `validation.yaml` `tableS3_rejoin_fix` name the old path.
    Checked by: the two route files and `ls`.
- **Panel C crops = F3-H.**
  - Claim: same acquisition and project as `fig3_caax` "High".
    Checked by: `../fig3_caax/README.md` lines 17 and 31, and `../regen_main/preprocessing/RESULTS.md` §1b, §B and §C
    (the F3-H rows).
- **Not checked on 2026-11-12.** A tier 1 rebuild of v65, `tune_analyze_pins.sh` (it runs `python -m bfs2.cli`), any
  GPU stage on `1f79d49aa`, the Beaker image `bfs2-gpu-v2-41-0`, and the denoised panel B images of the v2.40.0 run
  beyond their hashes.
