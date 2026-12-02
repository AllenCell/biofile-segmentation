# Figure 7 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** The scripts are in `verification/`. They read their inputs read-only and print to
stdout; each recorded output sits in `verification/runs/` under the script's name. The image and table
checks run with the Windows Python of the BFS 2.38.0 venv (`C:\dev\BFS2_2.38.0_3.13\BFS\.venv`, pandas 3.0.5,
tifffile, scikit-image), because WSL does not mount E: on this workstation. The figures-repo commands run from a
bfs-paper-figures checkout at PR #13's head through its locked `uv` environment. Every output was made on
DT100426 between 2026-11-06 and 2026-11-10.

Each line gives a claim from `README.md`, then the file or command that checked it.

## Inputs

- 379 scenes in the file list, one ND2 each, channels `0,1,3`, black reference `br_20260622.nd2` on every row
  → `file_lists.py` → `runs/file_lists.out`.
- Voxel 0.161888 / 0.5 µm, `blackref_mode=image` in both preprocessing projects, `denoise_cyto3`, `3d_flows` →
  `file_lists.out` and the two CSVs in `paper_params/`.
- 263 segmented scenes; every stage has C0 and C1 T0001 stacks of the mask's shape for all of them; 155–305
  planes → `stack_inventory.py` → `runs/stack_inventory.{out,csv}`.
- The other 116 scenes in the F: stage folders are different wells (none shares a well with a segmented scene),
  plus `SensorQC` in `BROffsetCorrected_Crop` → `extra_scenes.py` → `runs/extra_scenes.out`.
- Write times of each stage, which separate the July project from the August label-free project →
  `stage_dates.py` → `runs/stage_dates.out`.
- sha256 of the feature tables, the filtered tables, the superseded tables, the annotations, the parameter CSVs,
  the file lists and the driver; a sha256 for every mask file → `input_hashes.py` →
  `runs/input_hashes.tsv`, `mask_manifest.tsv`, `input_hashes.out`. The driver is hashed twice:
  `run_features_8816.py` is the guide's copy and `run_features_8816.as_run_20261107.py` is the copy the runs used.
  The two differ only in the check that `bfs2` comes from the pinned checkout, which was an `assert` and is now a
  `SystemExit` naming `BFS_CHECKOUT`.
- File lists of the six Figure 7 dataset rows (`datasets.csv`) → `refresh_rows.py` for the F: and D: rows,
  and `walk_fig7_roots.py` (Windows Python) for E:, which WSL does not mount here → `runs/walk_fig7_roots.out`
  and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/filelists/`. The F: and D: walks in that `.out` predate the last feature run. The
  rows' sizes come from the later `refresh_rows.py` walks.

## Black reference

- Raw − `BROffsetCorrected` is 85–154 per pixel (mean 100.3, sd 1.1–1.5) and identical across z for every pixel,
  in two normal scenes and one offset scene, both channels → `br_pixels.py` → `runs/br_pixels.out`.
- `BR_info.txt` in each scene folder names `br_20260622.nd2` (`Mode: Manual`) → read directly; the normal scene
  284 and the offset scene C10_98 are quoted in `runs/br_info.out`.
- The 57 offset scenes: in the 2026-10-31 black-reference table, raw − BR = 0.00 for all 57; 100.28 ± 0.17 for the
  other 206 (the new table: 100.29 ± 0.14 for the 57) → `scene_diffs.py` (`scene_diffs_*.csv` joined on scene) →
  `runs/raw_minus_br.out`.
- The July project's denoised stacks of the 57 scenes were made from different input from F:'s. Per-nucleus means
  of E: against F: denoised: correlation 0.99999999 and ratio IQR ≤ 0.0027 in six other scenes; 0.9999 and
  0.003–0.012 in six offset scenes → `denoise_groups.py` → `runs/denoise_groups.out`.

## Feature tables

- The denoised and three-stage reruns, their parameters, object counts and runtimes →
  `runs/features_run_{denoised,three}.out`; the denoised stage on F:'s denoise, the table in use →
  `runs/features_run_denoised_F.out` (full logs `.log.gz`).
- The F:-denoise table against the July-denoise table and against the 2026-10-28 table → `compare_features.py` →
  `runs/compare_denoised_F_vs_{july_denoise,2026-10-28}.out`; per-scene ratios, the 57 offset scenes against the
  rest, and every other scene above 1% → `denoise_F_vs_july.py` → `runs/denoise_F_vs_july.out`.
- The intensity-and-texture tables regenerated from the installed tables → `filter_classifier_features.py` (figures
  repo) → `runs/filter_classifier_features.out`.
- Full-table comparisons with the 2026-10-28/31 tables → `compare_features.py <new> <old> 284_3500008816_20260624_F3_284_S0`
  → `runs/compare_*.out`; the same without the 57 scenes (`COMPARE_EXCLUDE=<scene_diffs csv>`) →
  `compare_*_excl57.out`.
- Neighbour lists equal as sets, Zernike differences ≤ 8.2e-15 → `check_neighbors_zernike.py` →
  `runs/check_neighbors_zernike_*.out`.
- scikit-image agreement on scene 284 (569/569 for `ConvexArea`, `Solidity`, `FilledArea`) → the last three
  lines of every `compare_*.out`.
- Every installed table has the full CellProfiler set, with no column empty in every row: 635 `cp_` columns in each
  nuclei-only table and 1,270 in the denoised one, 286 and 572 of them Haralick texture. So BFS #904 (the v2.40.0
  image wrote only the 48 GPU columns) does not apply to them → the inline script recorded at the top of
  `runs/cp_columns.out`, reading each table in full.

## Classifiers and figure

- The sisters export is the earlier export plus the candidate sheet: `merge_sister_candidates.py` (figures repo,
  `944577e`) on copies of the two, rerun 2026-11-09, writes a CSV byte-identical to
  `mitotic_annotations_20261108_230541.csv` → `runs/merge_sister_candidates.out`; both files' sha256 →
  `runs/input_hashes.tsv`.
- `sisters_reviewed` was built on 2026-11-10 from the reviewed export; it was rebuilt from a fresh clone of `338bd72`
  the same day and every table compared with the committed one → `tier2/classifiers.sh` →
  `runs/tier2_sisters_reviewed.out`. No build script, and not the `classifier_features` module they import, changed
  between `944577e` and `338bd72` (`git diff --name-only` on the clone), so the earlier three rebuilds stand.
- `sisters` was built on 2026-11-08 from that export; it was rebuilt from a fresh clone of `944577e` on 2026-11-09
  and every table compared with the committed one → `tier2/classifiers.sh` → `runs/tier2_sisters.out`. `944577e`
  changes no script the other two builds run (its diff from `ab80d2a` adds the merge script, its test, the two
  sisters data folders and `figure_7.py`), so their `ab80d2a` rebuilds stand.
- The counts in open issue 5: the 10 anaphase pairs, and 18 of the 57 telophase labels where a classifier
  disagrees → `sister_cases_20261109_070504.csv` beside the review sheets (`render_sister_review.py`, with the
  candidate notes' model calls and `leaf3_sisters`' out-of-fold calls). What the review did with them →
  `sister_calls_reviewed_20261109_070504.csv` in the same folder, joined to that file on the case code.
- The reviewed export is the sisters export with the review calls applied: `merge_sister_review.py` (figures repo,
  `338bd72`) on copies of the two, rerun 2026-11-10, writes a CSV and JSON equal to
  `mitotic_annotations_20261110_150913` in everything but the `timestamp` of the 59 rows it marks; its printed
  counts are the ones the README gives (19 `bad_mask`, 5 uncalled, 22 relabelled, 37 confirmed) →
  `runs/merge_sister_review.out`; both files' sha256 → `runs/input_hashes.tsv`.
- The VAST archive holds every annotation file the headline needs (open issue 3): the 79 files added on 2026-11-10,
  each with the same sha256 and size on D: and on VAST → `runs/vast_annotations_copy.out`.
- Both new data versions of 2026-11-07 were built with `build_figure7_data.sh` and the pinned
  `mitotic_annotations_20261106_130659.csv`: `rerun_july_denoise` from the July-denoise table, and
  `features_rerun` (27 min) from the F:-denoise table after it was installed. Each was rebuilt again on
  2026-11-08 from a fresh clone of `ab80d2a`, and every table was compared with the committed one →
  `tier2/classifiers.sh` → `runs/tier2_{rerun_july_denoise,features_rerun}.out`.
- The denoised table's 8,993 extra rows are cells with no nucleus of their id (all 659 nuclei columns empty);
  17 annotations are such ids, all apoptotic, one of them a bad mask; in 16 of the 17 no nucleus centre lies
  inside the cell's bounding box → `no_nucleus_rows.py` → `runs/no_nucleus_rows.out`. The build drops the 16
  and logs them as having no nucleus → the build-log line quoted at the top of each `runs/tier2_*.out`.
- The scores, miss-rate and phase-recall numbers quoted in the README (introduction; open issue 2) → each
  version's `scores.csv`, `miss_rate_tests.csv` and `phase_recall_tests.csv` in the figures repo's `data/`.
- Every version's PDF sha256 → a build in the PR #13 worktree → `tier1/expected.sha256`. A fresh clone of
  `338bd72` from GitHub rebuilt all 19 PDFs (18 versions and the headline copy) byte for byte on 2026-11-10 →
  `tier1/run.sh` → `tier1/run.out`. The 16 older versions' hashes are those the `944577e` clone rebuilt on
  2026-11-09 (in `git log -p tier1/run.out`). The published `figures/figure_7.pdf` at `338bd72` has the headline's
  sha256 (`c21613f1…`) → `sha256sum` on the clone.
- No text collisions → `bfs-figures check-figure-layout` (figures repo), last run on the `338bd72` fresh-clone
  build. The one collision found on the first
  build, panel B's y label on its panel letter, was in every version since the second-pass build; it was fixed
  in `9d8d29c`.
- No p value in panel E overlaps a bracket → `panel_e_brackets.py` on the tier-1 fresh-clone build of `338bd72`
  → `runs/panel_e_brackets.out` (0 overlaps in all 18 versions). The same script on the earlier fresh-clone build
  of `f00e4a1` → `runs/panel_e_brackets_f00e4a1.out` (10 of 15 labels in every version). The layout check misses
  this: it compares text with text, and its text-on-graphic check counts the white background of every panel
  smaller than 12% of the page as plotted geometry, so it flags all 118 labels on panels A–G at 100%.

## BFS main 1f79d49aa (2026-11-12)

These back the README's "Status on BFS main 1f79d49aa". They ran on DT100426 under WSL, on the CPU only, while a
GPU benchmark ran. `main_status_checks.sh` runs all six; its output is `runs/main_status_checks_20261112.out`,
sections 1–6.

- No file under `bfs2/features`, `bfs2/io` or `pages/features.py` changed `978553873..1f79d49aa`; the bfs2 files
  that did change → `git diff --stat` (section 1).
- Both feature CSVs: 4 columns; 828 registered rows and 9 plugin rows on main → `registry_keys.py` (section 2).
  The same script lists the August preprocessing and July segmentation CSVs: 48 rows that `migrate_params_csv`
  removes, plus 2 and 7 rows that nothing registers (`seg_compile_model`, `seg_nellie_label_level`, …). Those two
  CSVs are records; no route feeds them to `bfs batch`.
- The driver's four `FeatureRequest`s are identical on `978553873` (`git archive`) and `1f79d49aa`, all 115
  fields; `HAS_CP_MEASURE` True on both, in `/home/derekt/envs/bfs2-t114` → `request_parity.py` (section 3).
- `figure_7.pdf` and `.ai` are `c21613f1…` at `338bd72`, `29ccf43`, `0287ef5`, `b9e05d5` and `db44e24` → `git show
  | sha256sum` (section 4). PR #29 was merged as `3cc50a8`, and the GitHub contents API gives the same blob there
  (`78a5fa28…`) as at `db44e24` for `figure_7.pdf`, `stage_fig7_from_run.py`, `build_figure7_data.sh`,
  `filter_classifier_features.py`, `figure_7.py` and the committed export → `gh api repos/derekthirstrup/bfs-paper-figures/contents/<path>?ref=3cc50a8…`,
  read 2026-11-12, not recorded in a file.
- The local copy of the July masks (`D:\BFS_regen_inputs_20261108\fig7\segmented\…`) matches `mask_manifest.tsv`,
  526/526 → `sha256sum -c` (section 5).
- The recorded inputs under 1 MB: 16 of 17 match; the segmentation CSV on E: is unreadable (drive failed), and its
  copy in `paper_params/` has the recorded hash (section 6).
- The Beaker attempts of `fig7_feat_raw` stopped at the storage guard: `data free: 157486415872 bytes (need
  212000000000)` and `124135931904`, then `not starting` → `beaker.log` in
  `/mnt/d/BFS_regen_beaker_20261108/stages/fig7_feat_raw{,__a2}/`; `regen_state.json` (status `failed`,
  `run_minutes` 0.0).
- `bfs batch` and `bfs features` cannot measure another stage under the denoised masks on main →
  `_resolve_features_raw_dir` and the features block of `_run_batch_pipeline` in `bfs2/cli.py`, and
  `CSVParityBFS2CLI.features` in `bfs2/cli_parity.py` at `1f79d49aa`, read, not run.
