# Figures 2, S2 and S3 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** `bash verification/run_all.sh` runs every check below in one go (call the scripts with `bash`: a fresh clone does not keep their executable bit): set `FIGREPO` to a figures checkout (AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`) and `WORKSPACE` to a new empty folder. The records below were made at `958e372ae9` (a past check); at `FIGREPO_COMMIT` (`8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`) the files that changed since (for example the PDFs redrawn by figures #20) no longer match their recorded hashes. The script builds the WORKSPACE itself with `verification/make_workspace.sh`, which copies `data/figure2_reference_options_2026-09-23/` and `data/figure2_matched/` to `data/data/`, `src/` and `scripts/` to `rescore/`, and the Figure 2 provenance and release manifest to `src/`. It then compares each new output with the recorded one, ignoring wall times, scratch paths and gzip-header hashes. Everything read on `F:` / `D:` is read-only. The `a*.py` checks run as `bash verification/run.sh <script>` with `~/miniforge3/envs/bfs2/bin/python -I` (Python 3.13.13, numpy 2.4.6, pandas 2.3.3, scipy 1.18.0, tifffile 2026.8.16, scikit-image 0.26.0; `rerun_2026-10-27/env.out`). The S2, S3 and tier-1 checks run in the figures repo's own `uv` environment.

**Paths in records (edited 2026-10-27).** `rescore/run.out` named the first run's temporary WORKSPACE, now `<WORKSPACE>`, and `rerun_2026-10-27/env.out` the home folder, now `~`; `panel_tables_diff.out` names the figures checkout as `<FIGREPO>`. Nothing else in a record was edited. `rescore/run.sh` and `export/run.sh` now name the conda interpreter as `$HOME/miniforge3/envs/bfs2/bin/python` instead of the literal home path.

The first set of checks (the sections from "Figure and data on the branch" to "Scoring and figure re-runs") was made for the previous version of the guide, against `origin/feat/performance-scaling-supplements` of `C:\dev\bfs-paper-figures` (head 1ad05aa78 at the time, read with `git show` / `git archive`). Their `*.out` files in `verification/` record those runs. **All of them were re-run on 2026-10-27 against the PR #8 head**; see the next section.

## Re-check on 2026-10-27 against figures PR #8 (head 958e372ae9)

- PR #8's head is `958e372ae92762d2ba15a16d0a063737fad42f5e`, branch `docs/manuscript-review-sync`, open → `gh api repos/derekthirstrup/bfs-paper-figures/pulls/8`. The FIGREPO copy has `git status` empty and HEAD equal to that sha → `tier1/run.out` line 1.
- Figure 2's data did not change between 1ad05aa78 and 958e372ae9. All 11 files of `matched_cpdino/`, plus `figure2_matched/{high_sections.npz,low_sections.npz,metadata.json}`, have equal git blobs → `git rev-parse <ref>:<path>` for both refs. The six `*_sections.npz` files and `alternative_models.json` are new: absent at 1ad05aa78, added in c92c3ba.
- The renderer changed only in `matched_reference.py` (the `CNR_LIMITS` low axis 0–6 → 0–5) and `nuclear_orthogonal.py` (`display_scale`, used by S2). `figure_2.py` changed only in its docstring → `git diff 1ad05aa78 HEAD -- <3 files>`. `CNR_LIMITS` arrived in 9e99b9a → `git log -S'CNR_LIMITS = '`.
- v19 (`11cbbaad…`) and v24 (`9241bcd2…`) differ only inside panel D low irradiance (x 97–171 mm, y 146–206 mm) → `tier1/page_diff_v19_v24.out`, plus visual inspection of both crops (same curves, axis 0–6 vs 0–5).
- The committed `figure_2.pdf`, `supp_figure_2*.pdf` and `supp_figure_3*.pdf` equal the read-only published copies byte for byte (the `figures/` folder of a second, read-only checkout of the same commit) → `sha256sum`. Provenance v22–v24 (Figure 2), v21–v22 (S2) and v19–v21 (S3) record those same PDF hashes → `figures/provenance/*.json`.
- **Tier 1.** All 12 `.pdf`/`.ai` outputs of `figure-2`, `supp-figure-2` and `supp-figure-3` are byte-identical to `figures/`. All 7 `.svg` files are identical after `svg_normalize.py`, and raw-different because of `<dc:date>` and random ids → `tier1/run.sh`, `tier1/run.out`. The negative control is `tier1/svg_negative_control.out`.
- The build needs `--extra images`. Without it, all three workflows exit with `ModuleNotFoundError: No module named 'skimage'` → first build attempt, 2026-10-27 (observed, not archived).
- Arial is registered by `use_crm_style` from `/mnt/c/Windows/Fonts` (hashes in `tier1/run.out`). A bare `findfont('Arial')` before registration fails, which is why the runner calls `use_crm_style`. The PDFs embed only ArialMT / Arial-BoldMT subsets → `pypdf` font listing of the three PDFs.
- Build times 36/86/28 s → `tier1/run.out`. Peak RSS 316/391/210 MB → `/usr/bin/time -v` of the first builds (not archived).
- Every earlier check reproduces its recorded output: a4, a9, a10 and a12 are equal to their pre-existing `*.out` apart from timing lines. a1–a12, g1, rescore and export are equal to `rerun_2026-10-27/*.out` on a second, fresh WORKSPACE → `run_all.out`. That file is the last `run_all.sh` run (2026-10-27, 580 s, exit 0, made after `g1.out` was re-recorded and after that day's interpreter-path edit of `rescore/run.sh` and `export/run.sh`). There, all 20 checks with a recorded output equal it and tier 1 passes (status 0); an earlier run the same day (366 s) gave the same result against the first `g1.out`. In it, and in `rerun_2026-10-27/rescore.out`, the scratch WORKSPACE path is replaced by `$WORKSPACE`.
- INDEX `source` for all 8 pins is `jobs/F2_<group>_00/runs/F2-H-S00/processing_parameters.csv`, and its LF hash equals `source_sha256`. a5's `->` column names the last identical CSV found by glob order, which is not the INDEX source → direct read of INDEX.json.
- `export()` needs `<destination>/scenes`. `export/run.sh` now links it to `F:\BFS_figure2_reference_options_20260923\scenes` and passes → `rerun_2026-10-27/export.out`. The re-exported `provenance.json` differs from the frozen one in the `.gz` hash and in key order → `diff` of the two after `json.tool`.
- The rescore `objects.csv.gz` files are identical after decompression for both scenes → `rerun_2026-10-27/rescore.out`, last two lines.
- `ef0a2c2b37f9` is public but not on main. Earlier on 2026-10-27, `gh api repos/derekthirstrup/BFS/commits/ef0a2c2b37f9a4fd5e45344a0dc69d41eb3f4b7e` returned HTTP 422 "No commit found" and `git branch -r --contains ef0a2c2b37f9` in the local clone printed nothing. Re-checked later the same day: branch `archive/fig2-4-ef0a2c2b` exists on GitHub with head `ef0a2c2b37f9a4fd5e45344a0dc69d41eb3f4b7e`, `git ls-remote` lists it, and the compare API gives `main...ef0a2c2` as diverged from merge base `aa987f199` → `verification/ef0a2c2_public.sh`, `rerun_2026-10-27/ef0a2c2_public.out`. The same output shows the commit object in the handoff clone, its worktree and `/mnt/c/dev/bfs_main/BFS`.
- `render_matched_benchmark.py` `d839ee15…` (figures repo) vs `c236c987…` (F:), `score_matched_benchmark.py` `6a028f7e…` (both) and `score_figure2_reference_options.py` `a0936909…` → `sha256sum` at 958e372ae9.
- All 25 high-irradiance scenes have a `_cp_masks.tif` in the Training `…_nuclei_train` folder (25 of 50 files). No train-split record was found in `…_FineTunedModel/training/H2B_3D_compare_models_200_epoch/` → `ls`. The legend's "23" is **not verified**.

## Figure S2
- The page order is CPSAM, CPSAM v2, cpdino, cpdino-ViT-B; panel A is F2-H-S24 and B is F2-L-S21; the pages are merged with pypdf; the SVG is page 1 → `src/bfs_figures/library/visualize/alternative_model_montages.py` (`MODELS`, `render`), `related_supplements.render`.
- The refusal checks (score-table sha, asset sha, source sha vs `stack_scores.csv`, `verify_image_identity` on the CPSAM page) → `load_model_views` in the same file.
- Asset hashes in the README table equal `sha256sum data/figure2_matched/*` and `alternative_models.json` → `sha256sum`.
- The 12 alternative masks are `jobs/F2_<model>_<input>_00/runs/{F2-H-S24,F2-L-S21}/nuclei.tif`, and neither scene is in the validated replacements → `alternative_models.json`; replacement list from `a3.py`.
- `stage_alternative_model_sections.py` takes no arguments, writes `data/figure2_matched/` and `data/figure3_matched_review/`, and applies `keep_ids` only for figure 3 → reading the script (added in c92c3ba).
- `np.savez_compressed` is deterministic: the same array saved 2 s apart gives the same sha256 → a one-line check in the figures venv (numpy 2.5.2).
- Re-staging the six files reproduces each `asset_sha256` byte for byte → `s2/restage.py`, `s2/restage.out`.
- All 22 sources of Figure 2 E/F and S2 match their recorded sha256, and their sections are array-equal to the frozen `.npz` → `s2/sections.py`, `s2/sections.out`.
- No display-time label filter exists for Figure 2 / S2 → `grep keep_ids|eligible` in `nuclear_orthogonal.py`, `stage_figure2_matched.py` and `alternative_model_montages.py` (no hits), plus the unfiltered re-extraction being exact.
- The committed `supp_figure_2.pdf` was last changed in e6349fc (2026-10-23), and the code in 88b746d → `git log -1 -- <path>`.

## Figure S3
- The renderer is `render_v2(2, panel_d="offset")`, using `restored_image` rows and paired objects. The page 1/page 2 panel mapping is the relabel loop → `related_supplements.render`, `boundary_alignment_panels.render_v2`.
- The S3 provenance record lists exactly the three frozen inputs in the README table → `figures/provenance/supp_figure_3.json` v21. Their sha256 → `sha256sum`.
- The manifest's 64 F2 prediction paths equal `stack_scores.csv`'s and match its sha256 (64/64). The references, and the images against `study.json`, are 8/8. The result-file counts are 128/128 and 64/64, there are 256 shift files and the shape table exists, and the metric script hash equals provenance → `s3/inputs.py`, `s3/inputs.out`.
- `run_matched_benchmark.py` sha `e5be6d84…` and `manifest.json` `9fc12705…` → `sha256sum`. Driver dates and log end times → `ls --time-style=full-iso optimized/ matched_benchmark_logs/`. The driver contents → `cat` of `run_workers.sh`, `run_jobs_v3.sh`, `run_offsets_v4.sh`, `rerun_offsets_after.sh`.
- No environment versions appear in any log → `head`/`tail` of `v4_A_gpu0.log`, `shift_h2b_a.log`. The scripts call `python` from `PATH`.
- `load_predictions` reads only `matched_benchmark_results` and `_raw_image`, and `attach_edge_ceiling` reads `_shifts` → `src/bfs_figures/workflows/production/boundary_alignment.py`.
- Shift-ceiling spacing: `SPACING = (0.5, 0.1625, 0.1625)` with no per-group lookup (`scripts/boundary_alignment_shift_ceiling.py` lines 37, 110, 114, 123), against `SPACING[group]` with F2-H 0.161888 (`optimized/run_matched_benchmark.py` line 117 and its `SPACING` dict). The 4011961 copy differs only by a reformatted `todo` list → `diff`.
- The 4011961 tables equal PR #8's (curves, summary, reference_objects and the four 2026-10-15 root tables). `provenance.json` differs by `n_in_figure` → `n_listed_for_figure` + `n_applied` → `git -C …/bfs-paper-figures-boundary-alignment show 4011961:<path> | sha256sum`, `diff`, `git show b6b4583`.
- `main()` writes `FULL_TABLES` under F: → `boundary_alignment.main` (`objects.to_csv(FULL_TABLES / …)`).
- The re-reduction is byte-identical with 26/161 exclusions applied → `s3/rereduce.py`, `s3/rereduce.out`. Its pandas `FutureWarning` appears on stderr (pandas 2.3.3).
- The exclusion list equals `apoptotic_debris/hand_reviewed_exclusions.csv`, with the reason and round counts, and 26 entries in the S3 stacks, all debris → `sha256sum`, pandas `value_counts`.
- Every legend number, and which definition reproduces it → `s3/legend_numbers.py`, `s3/legend_numbers.out`. For the median-of-models alternatives quoted in Discrepancy 13, see the same groupby with `.median()` per model, then `.median()` (run interactively on 2026-10-27).
- The S3 release manifest has 1,331 rows, about 1,246 CAAX/F3-looking, and 321 `pending_full_hash` → `csv` count over `release/manifests/by-figure/supp_figure_3.csv` (heuristic: `CAAX`, `/F3`, `F3-` or `_C0_` in `source_uri`).

## Figure and data on the branch
- Branch head is 1ad05aa78 → `git log -1 $R`.
- `figure_2.py` was last changed in 1350ecfd5, and the diff is docstring and legend only → `git log -1 -- <file>`, `git show 1350ecfd5`.
- The renderer is `matched_reference.render(2, …)`. Its tables are in `figure2_reference_options_2026-09-23/matched_cpdino`. `load_scores` asserts 400 rows, 25 per group and 50 self-comparisons → `src/matched_reference.py` (the extracted copy).
- The committed `figures/figure_2.pdf` sha256 is `11cbbaad…`. It was last changed in 79ab220 on 2026-09-24, and provenance v19 was built at 086a933 → `git show $R:figures/figure_2.pdf | sha256sum`, `git log -- figures/figure_2.pdf`, `src/prov_figure_2.json`.
- The submission-verification JSON records PDF `994381c9…` (v18), not v19 → `src/figure2-3-submission-verification.json`, `src/prov_figure_2.json`.
- The 0.743 line is the constant `INTER_ANNOTATOR_AP` → `git grep 0.743 $R -- src`.
- The E/F scenes are F2-H-S24 and F2-L-S21, with sections at z 50/170 (25/85 µm). Section sources and mask sha256 are in the metadata → `data/data/figure2_matched/metadata.json`, `src/stage_figure2_matched.py`.
- All table sha256 on the branch equal `provenance.json`/`validation.json` and the F: copies in `F:\BFS_figure2_reference_options_20260923\tables` → `sha256sum data/.../matched_cpdino/*`, `a10.py`.
- The binning rules (10 µm depth bins; CNR in 1-unit bins over [0,20); n ≥ 30) come from `panel_tables`. That function's source text is identical on F: (`c236c987…`) and at 958e372ae9 (`d839ee15…`) → `verification/panel_tables_diff.py`, `panel_tables_diff.out` (2026-10-27; it replaces the unarchived scratch script of the first check).
- The plotted x ranges are depth 5–105 in both powers, and CNR 1.5–12.5 (high) and 0.5–4.5 (low) → `a10.out`.
- Whole-file `render_matched_benchmark.py` differs between F: (`c236c987…`) and the branch (`d839ee15…`), while `score_matched_benchmark.py` is equal (`6a028f7e…`) → `sha256sum`.

## Study, jobs and inputs
- `study.json` sha256 is `8ed45d0b…` and equals the `study_sha256` recorded by the tables → `sha256sum F:/BFS_final_figures_20260921/study.json`, `validation.json`.
- There are 50 records, 25 high (1820 mW/cm²) and 25 low (224 mW/cm²), with spacings 0.5/0.161888 and 0.5/0.1625 → `a8.py`.
- The input paths per layer (Training copies for high, project `preprocessed` for low) → `a8.py`.
- There are 80 F2 jobs with 5 records each, and every record is covered 8 times → `a1.py`.
- 360 of the scored masks are in `jobs/` and 40 are in `diagnostics/` → `a3.py`.
- There are 40 F2 `validated_replacements` (H-S11, H-S12, H-S15, H-S21 and L-S23, 8 each), with reasons and corrected receipts → `a3.py`.
- The replacement parameter changes are `seg_roi_enable` and `seg_flow_enable_percentile_stretch` for H scenes, and stretch only for L-S23 → `a4.py`, which diffs the DIAG CSVs.
- All 400 receipts:
  - have exactly one eval call with identical kwargs;
  - use `TRTEngineModule`;
  - carry a checkpoint sha equal to `study.json`;
  - read an input path equal to the record layer.

  → `a9.py`
- The four checkpoint files hash to the `study.json` values → `a9.py`.
- The 400 prediction and 50 reference files match `stack_scores.csv` sha256, with 0 mismatches → `a9.py`.
- 100/100 input files still have the recorded size and mtime. Each (scene, input) has a single input sha across models. Full sha256 matched for H-S24 and L-S21, raw and restored → `a12.py`.
- The S24 Training copies are byte-equal to the `preprocessed/Raw_Crop` and `preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop` files → `a12.py`.
- The runner calls `run_nuclear_benchmark` → `orch.run_segmentation` with `nuclei_input_override`, a TRT engine assert and the code REPO `C:/dev/BFS_cell_fragment_harmonization/BFS` → `F:/BFS_final_figures_20260921/run_final_benchmark.py`, `run_nuclear_benchmark.py`.
- That REPO is at ef0a2c2b37f9, on branch `feat/cell-fragment-harmonization`, clean (`v2.33.0-40`), and its 3 file hashes equal `provenance/source_hashes.json` → `g1.sh`. **Re-recorded 2026-10-27:** the first record said ef0a2c2b3 was "Not a valid object name" in the bfs_main clone (`/mnt/c/dev/bfs_main/BFS`). That clone now holds it (`commit`, not an ancestor of d41ef7154), so `rerun_2026-10-27/g1.out` was replaced with the new output; every other line is unchanged.
- The inference venv is `C:\dev\BFS2_2.34.0_3.13\BFS\.venv` → the paths in `F:/…/logs/F2_cpdino_restored_00.log`.
- Venv versions: Python 3.13.13, torch 2.12.1+cu132, cellpose 4.2.1.1, TRT 10.16.1.11, numpy 2.5.2, tifffile 2026.9.9, scipy 1.18.1 → the dist-info names and `pyvenv.cfg`.
- Engine plan sha256: cpdino `4a54a844…`, cpsam `9cb2eb1a…`, cpsam_v2 `2c750137…`, cpdino-vitb `249137c0…`. Only cpdino has a regen_test copy → `sha256sum engines/*/…plan`, `regen_test/engines/SHA256SUMS.txt`.
- The `engine.json` backbone for cpdino is `dino_vitl` → `jobs/F2_cpdino_restored_00/provenance/engine.json`.
- The 400-case inference time sum is 27,141 s, with per-group medians → `a9.out`.

## Pinned CSVs
- Full sha256 of each `*_cellpose.csv`; all are LF → `sha256sum`, `file`.
- INDEX `source_sha256` equals the sha256 of the LF-normalised source CSV and not the raw CRLF file, for all 8 → `a5.py`.
- The pinned CSV differs from its source only by `seg_tile_grid=cellpose` and `seg_tile_grid_halo=False`. The anchored CSV differs from the pinned one only in `seg_tile_grid` → `a4.py`.
- Across all 50 record CSVs per group, the only differing keys are `project_root` and `seg_gpu_device(s)`, for all 8 groups → `a4.py`.
- b223645cc has no `seg_tile_grid`; #806 (50cc06109) is after it → `git grep -c seg_tile_grid b223645cc -- bfs2`, `merge-base`.
- d41ef7154 is 44 commits after b223645cc and changes `trt_compile.py`, `orchestrator.py` and `roi_detection.py` (#804, #806, #820, #825, #829). d41 has `TRT_ENGINE_VERSION = 4` → `git log b223645cc..d41ef7154 -- …`, `git show d41ef7154:bfs2/segmentation/trt_compile.py`.

## Regen test
- Published `nuclei.tif` equals the regenerated file in both voxel sha and file sha, for pubcode ef0a2c2b3, main_b223645cc and main_b223645cc_r2, on F2-H-S22/S23 and L-S08. The anchored runs are not equal → `a6.py`.
- All regen runs used platform `nt`, torch 2.12.1+cu132, cellpose 4.2.1.1, TRT 10.16.1.11 and plan `4a54a844…` → `a6.py`.
- The regen used pinned CSV sha `f46c024d…`, while the current one is `04809af8…` with mtime 2026-10-07 12:42 (result.json 11:43). The only content difference is the `seg_tile_grid_halo` row, plus a `channel_name_map` quoting artefact of regen.py's writer → `a6.py`, `a7.py`, `ls --full-iso`.
- Anchored results and timings → `D:/BFS_tracking_figure/regen_test/REPORT.md`, `PROGRESS.md` (read, not re-run).

## Preprocessing provenance
- The low-power run `run_20260624_163345_98844736` covers black_reference, z_attenuation and denoise for 25 scenes, completing at 16:44:27. Restored files are dated 16:42–16:44. No version appears in the log → `grep` of `logs/bfs2_20260624_163344.jsonl`, `ls --full-iso`.
- High-power preprocessed files are dated 2026-03-28/29, the project directories 2026-04-20, and the project logs start 2026-06-23 → `ls --full-iso`.
- Config sha and mtime: high `8013ce82…` (2026-07-04), low `8c8c0f2e…` (2026-06-29) → `sha256sum`, `ls`.
- The preprocessing chain settings in both configs: `blackref_mode=image`, `denoise_model=denoise_cyto3`, `denoise_input_source=br_attenuationcorrected` → `grep` of both CSVs.
- ND2 and BR paths → the `paths_csv/file_list_*.csv` heads and `src/release_figure_2.csv`, where the ND2s are `unavailable_in_this_environment`.
- Crop: low S0's `file_list_20260624_183009.csv` row equals the record shape. High S0 matches only `file_list_20260420_132929.csv`, not `file_list_20260423_144052.csv` → `awk` over the file lists, `a8.py` shapes.

## Reference
- The reference for each scene is the cpdino restored prediction; 50 rows are `self_reference` with `reference_sha256` equal to `prediction_sha256` → `stack_scores.csv`, `matched_reference.load_scores`.
- "Original fixed model-assisted reference; no new gold standard chosen" → `study.json` `figure2.reference` (`a2.py`).
- "model-derived references, not independent manual ground truth" → `F:/BFS_final_figures_20260921/EVALUATION_REUSE_AUDIT.md`.
- Retained references are 7,743 (high) and 4,675 (low). The filters are `keep_ids(minimum=2000, border=8)` → `a10.py`, `src/score_matched_benchmark.py`.
- No record of how the training `_cp_masks.tif` were made → the `Training/` folder listing, `FIGURES_AND_LEGENDS.md` (says only "derived from the fully preprocessed volumes"), and `git grep` for annotation wording. **Not verified.**

## Scoring and figure re-runs
- Two scenes were re-scored, and `stack_scores.csv` and `ap.csv` came out byte-identical, with `objects.csv` identical after decompression → `rescore/run.sh`, `rescore/run.out`, `gzip -dc | sha256sum`.
- `export()` was re-run over 50 archived scenes, and every table came out identical (`.gz` decompressed). `provenance.json` differs only in the gz hash → `export/run.sh`, `export/run.out`, `diff`.
- `model_summary` and the figure AP table recompute from `stack_scores`/`ap_per_stack` to within 1.1e-16. The headline values come from this step → `a10.py`.
- The figure rebuild in WSL is byte-identical to the committed PDF `11cbbaad…` and took 36 s → `build/run.sh` (venv `C:\dev\bfs-paper-figures\.venv`, Python 3.13.13, mpl 3.11.1).
- The scoring time sum over 50 scenes is 2,429 s → `scenes/*/complete.json`.

## Preprocessing provenance, added 2026-10-27
- The F2-L run's provenance record (`…\provenance_run\file_list_20260624_163324\provenance_run_20260624_163345_98844736.json`, sha256 `2aca943f…`) names BFS 2.22.3 at `c5351fe126d9…`, which is an ancestor of BFS `origin/main` → `verification/run_it_yourself/f2_facts.sh`, `f2_facts.out`.
- The F2-L snapshot equals the run's logged parameter block (639 values, 0 differ) → `../fig4_ablation/verification/runs_2026-10-27/prep_runs_F2-L.out`.
- The F2-H stage images were written in `F:\Project_3.13_WinInstaller_allscenes_gui` and copied with equal bytes and mtime (S24, all four stages) → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/f2h_producer_copy.out`. The three runs, their snapshots and how each image range was tied to a run → `../fig4_ablation/paper_params/preprocessing/INDEX_preprocessing.json`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/f2h_prep_windows.out`, `match_snapshots_F2-H.out`.
- All 100 Figure 2 inputs equal their receipts' `input_sha256` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_4.log` (the integrator's clean-shell run; read here, not repeated).

## Run it yourself (2026-10-27)
- Every file in `paper_params/` equals its source: the 8 segmentation pins byte for byte with `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig2/`, the 4 preprocessing pins byte for byte (CRLF) with their project snapshots, and the 2 file lists with their F: originals after CRLF→LF → `run_it_yourself/pin_sources.py` on `paper_params/SOURCES.tsv`, first section of `check.out`.
- `paper_params/segmentation/INDEX_fig2.json` holds the 8 `*_cellpose.csv` entries of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/INDEX.json` (sha256 `3d1b6caf…`), selected and written with `json.dump` → a Python one-liner over that file (2026-10-27).
- Without `paper_params/preprocessing/.gitattributes` (`*.csv -text`), the repository's `* text=auto eol=lf` would store those CRLF pins as LF and change their sha256 → `git hash-object --path=<a path outside that folder>` gives a different blob from `git hash-object --no-filters`, while with the folder's attribute both are equal (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/gitattributes_check.out`).
- The F2-H list's crop boxes reproduce the shapes of all four stage images for all 25 scenes, in the study project and in the project that wrote the images; the F2-L list does so in its project → `run_it_yourself/crop_vs_stages.py`, second section of `check.out`.
- The raw run read `file_list_20260325_181524.csv`; the two later F2-H runs name `file_paths_20260328_214841.csv`, which is absent → `INDEX_preprocessing.json` request `input_path`, and `f2_facts.out`.
- The raw and restored segmentation pins differ only in `project_root` and `seg_gpu_device(s)`, and all 8 name `seg_nuclei_input_source = Black Ref + Attenuation + Denoised` → `f2_facts.out`.
- `bfs batch` on main maps `Raw (no preprocessing)` to `Raw` (read as `Raw_Crop` with cropping on), migrates its parameter CSV in place, honours the file list's `selected` column, and writes masks under `<output dir>/segmented/<input folder>_<method>/` → `bfs2/cli.py` at `f30b1d277`, lines listed in `run_it_yourself/gui_labels.out`; the in-place write is `save_params_csv` at the end of `migrate_params_csv` (`bfs2/config/params_io.py`), skipped when nothing changed.
- `set_params.py` changes only the named rows, refuses a key the CSV lacks, and refuses to overwrite its input → a test run: a raw-arm copy of `F2_cpsam_raw_cellpose.csv` differs from the pin in one line (`diff`), and `nosuchkey=1` exits 1.
- `select_scenes.py` sets `selected` true only on the given scene indices → a test run on the F2-H list (4 of 25 rows selected).
- The GUI controls named in the steps (sidebar **Change project**, **Project Root**, **Create Project Dir**, **Import Parameters CSV**, **Import CSV…**; Load Data **Input Mode** / **CSV File of Paths** / **Upload CSV with file paths** / **Save & Mark Complete**; **Skip if exists** and **Save & Run Preprocessing**; **Segmentation Input Source**, **Skip if Exists** and **Save & Run Segmentation**; Pipeline **Pipeline Steps**, **Run Pipeline**, **Force Rerun All**, **Save & Run Pipeline**) exist at `f30b1d277` → `run_it_yourself/gui_labels.sh`, `gui_labels.out` (missing: 0). They were read in the source, not clicked in a running app.
- The CSV's `project_root` row does not move the GUI's project → `_SESSION_OWNED_PARAMS` in `bfs2/ui/streamlit_app/state.py` and its comment; `init_params` rewrites the row to the open project (`bfs2/ui/streamlit_app/params.py`).
- GUI and `bfs batch` build the same `TrackingRequest` from one CSV → `tests/test_ui/test_track_page_request_parity.py` on main `f30b1d277`: 12 passed; and the CLI, GUI and orchestrator resolve a segmentation input the same way → `tests/test_cli_gui_input_resolution_parity.py`: 16 passed (`run_it_yourself/track_parity_pytest.out`; run with `~/miniforge3/envs/bfs2`, the only local env with pytest, from the main checkout root with `bfs2.__file__` inside it). That record runs each file on its own and keeps the header lines and each summary line. The exact command line was not saved. The clean-shell re-check ran both files in one call, from the root of a main checkout at `f30b1d277`: `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 ~/miniforge3/envs/bfs2/bin/python -m pytest -q -p no:cacheprovider tests/test_ui/test_track_page_request_parity.py tests/test_cli_gui_input_resolution_parity.py`. It reported 28 passed, 12 + 16 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/fig2_parity_pytest.out`, which also shows `rootdir` inside that checkout). The parity tests on main were found with `git ls-files tests | grep -i parity`; none of the others compares GUI and batch requests for preprocessing or segmentation as a whole (read their docstrings). The Figure 6 GUI-vs-headless parity run is cited, not checked.
- 44 `tune analyze` runs on main, 0 errors. The 8 against the S3 list read the F2-H ND2's metadata and report no issues; every other finding is the INFO metadata line for the unreachable `\\allen` ND2 → `run_it_yourself/check.sh`, `check.out`. The F2-H ND2 answers an HTTP HEAD at its FMS S3 URL with 255,885,279,232 bytes, and the F2-L ND2 is not an FMS path → `run_it_yourself/nd2_s3.py`, `nd2_s3.out`. `nd2_s3.out` is one call per pinned file list, run from `reproducibility/`; the clean-shell re-check reproduced it with this loop (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/fig2_nd2_s3.out`): `for l in fig2_h2b/paper_params/file_lists/F2-H_file_list_20260325_181524.csv fig2_h2b/paper_params/file_lists/F2-L_file_list_20260624_163324.csv fig3_caax/paper_params/file_lists/F3-H_file_list_20260325_181524_cloud_nd2path.csv fig3_caax/paper_params/file_lists/F3-L_file_list_20260419_055854.csv supp_s1_labelfree/paper_params/file_lists/file_list_20260922_150745.csv tables/paper_params/file_lists/lattice_filelist_full.csv; do echo "== $l"; python3 -I fig2_h2b/verification/run_it_yourself/nd2_s3.py $l; done`. The `\\allen` and S3 lists name the same FMS path and the same 25 scene labels → `f2_facts.out`.
- Not done: no preprocessing or segmentation was run with these commands (GPU and `\\allen` access needed), and no output of main was compared with the published masks.

## Status on BFS main 1f79d49aa (2026-11-12)
CPU only; a timed GPU benchmark held the GPUs. The README section of the same name has the conclusions.
- The 8 two-column segmentation pins are refused by `migrate_params_csv` on `1f79d49aa`; the 24 `four_columns.py` copies (raw or restored arm; plain, F2-H replacement, F2-L-S23 replacement) and the `set_params.py` copies of the 4 preprocessing pins load with every row as set; every key is registered, removed by the migration or kept unregistered; every enumerated value is valid; the registry has 43 new rows since `df2b8ce56` and no changed default; the archived Beaker conversion equals a `1f79d49aa` one; both file lists have 25 rows with every crop cell → `run_it_yourself/check_1f79d49aa.py`, `check_1f79d49aa.out` (0 failures).
- Every GUI label and code anchor the steps name exists on `1f79d49aa` → `run_it_yourself/gui_labels.sh` (one pattern loosened for `_SESSION_OWNED_PARAMS`), `gui_labels_1f79d49aa.out`.
- The 8 segmentation pins are their F: job-00 CSVs plus `seg_tile_grid=cellpose` and `seg_tile_grid_halo=False`, and each source's LF sha256 equals `INDEX_fig2.json` → `run_it_yourself/pin_vs_job.py`, `pin_vs_job_2026-11-12.out`.
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` has left D:, so `pin_sources.py` (which now reports a missing source instead of stopping) finds the 8 D: sources missing, and the 6 other pinned files equal their F: sources → `run_it_yourself/pin_sources_2026-11-12.out`.
- The folder moved to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` (named in `D:\BFS_repro_main_20261111\_inputs\fetch.sh`); hashed from Windows there, the 8 segmentation pins equal their copies, `INDEX.json` is `3d1b6caf…`, and `regen_test` exists → `run_it_yourself/pin_sources_vast_2026-11-12.out`.
- The archived regeneration tools equal their manifests and originals → `run_it_yourself/tool_copies.py`, `tool_copies_2026-11-12.out`.
- The Beaker v2.40.0 regeneration of all 400 cases agrees with the published run within 0.0013 in every `model_summary.csv` mean; 1 mask file is identical (the empty F2-L-S01 cpsam raw) and 325 have the same object count → `beaker_v2.40.0/compare.py`, `compare.out`.
- Figures main's S3 tables have the regenerated hashes and reproduce the published S3 legend; raw/low is 0.893 pooled (89%) and 0.898 as the median of the four models → `s3/legend_numbers.py`, `s3/legend_numbers_figures_main_b9e05d5.out`.
- No commit in `df2b8ce56..1f79d49aa` changes a multi-plane, in-core `3d_flows` segmentation, and `bfs2/segmentation` is identical at `af631657c` (v2.40.0) and `1f79d49aa` → `git diff df2b8ce56 1f79d49aa -- bfs2/segmentation bfs2/config bfs2/utils` and `git diff --stat af631657c 1f79d49aa -- bfs2/segmentation` (read, not run).
- Not done: no tier-1 rebuild at figures main, no GPU run on `1f79d49aa`, no `bfs tune analyze`, and no comparison of the v2.40.0 deliveries `fig2_F2L_pre` and `fig2_cpsam_raw`.
