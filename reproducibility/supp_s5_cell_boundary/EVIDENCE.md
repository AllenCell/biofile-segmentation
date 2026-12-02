# Figure S5 and membrane perimeter review guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** Every script is in `verification/`. Set `FIGREPO` to a figures checkout at
`FIGREPO_COMMIT` that has run `uv sync --frozen --extra images` (the records below were made at bfs-paper-figures
PR #8 head `958e372ae927`, a past check; S5 was regenerated since, in figures #17). Set `WORK` to a new, empty scratch folder;
the scripts refuse a folder that already exists. Run each Python script with `$FIGREPO/.venv/bin/python -I`. Every
script only reads `F:` (`/mnt/f`), and writes only to `WORK`, or to `$FIGREPO/results` for `tier1.sh`. No GPU is used
(`CUDA_VISIBLE_DEVICES=""`). Call the `*.sh` scripts with `bash`: a fresh clone does not keep the executable bit.
The `*.out` files record the runs made for this guide on 2026-10-27, in WSL, from a checkout of PR #8 head and a
second, read-only checkout of the same commit for the published files. In the recorded outputs their local paths
are replaced by `<FIGREPO>` and `<PUBLISHED>`, and the temporary WORK folder (not kept) by `<WORK>`; nothing else
in an output was edited.

Each line gives a claim from `README.md`, then the file or command that verified it.

## Figure, code and data in the figures repo
- Checkout head is `958e372ae92762d2ba15a16d0a063737fad42f5e` → `git rev-parse HEAD`, `facts.out`, `tier1.out`.
- `supp-figure-5` → `related_supplements.render(5)` → `boundary_alignment_panels.render_v2(3, panel_d="offset")`.
  The paired panel is `boundary_paired.paired_panel`, and `perimeter_human_panels.append_human_page` adds page 3 →
  read in `src/bfs_figures/library/related_supplements.py` and `visualize/boundary_alignment_panels.py`
  (`render_v2`).
- `membrane-perimeter-review` → `perimeter_human_panels.render` (summary page plus 2 example pages) → read in
  `workflows/figures/membrane_perimeter_review.py` and `visualize/perimeter_human_panels.py`.
- Data files read by each figure → `figures/provenance/{supp_figure_5,membrane_perimeter_review}.json` `inputs`,
  and the `read_csv` / `record_read` calls in the renderers.
- S5 rows: A = `ridge_vs_z_centroid_um` and `abs_offset_lateral_vs_z_centroid_um`; B = the same `_vs_local_cnr`;
  C = `signed_offset_vs_local_cnr` in nm; E = `no_abs_offset_shared_median_um` and `roughness`. No S5 row uses
  `alignment_score` → `render_v2`, `violin_rows_v2(3)`, `SHAPE_V2`.
- The panel B/C x-axis is membrane-shell CNR → `CNR_LABEL_V2[3]`, and `boundary_alignment.attach_membrane_cnr`
  reads `figure3/membrane_shell.csv`.
- PSF lines come from `boundary_alignment_2026-09-28/figure3/provenance.json` (lateral 0.208, axial 0.868) →
  `psf_lines`, and that file.
- The frozen 2026-10-15 tables equal commit `4011961` (branch `backup/boundary-alignment-v2-prerebase`) for
  `reference_objects.csv.gz`, `curves.csv` and `excluded_objects.csv`. `provenance.json` differs only by the
  `n_listed_for_figure`/`n_applied` keys added in `b6b4583` → `facts.out`, plus `git diff` of that file.
- Published provenance: S5 v24 `41f5dccb…` (9fe4c15), v25 and v26 `b5f4013e…` (ce243f1, 995c91b); review v3 and v4
  `ee307ff6…` (9fe4c15, 995c91b). BFS field `2.32.0`/`458e2bfe` → `facts.out` (published build provenance).
- `figure_verification.json` records S5 `41f5dccb…` (v24) and review `ee307ff6…` →
  `reviews/perimeter-round2-human-2026-10-23/figure_verification.json`, compared with `facts.out`.

## Tier 1
- `uv sync --frozen` alone gives `ModuleNotFoundError: No module named 'skimage'` for both figures. With
  `--extra images` both build → the first build attempt in this session, and `pyproject.toml`
  `[project.optional-dependencies] images`.
- Package versions (Python 3.13.12, mpl 3.11.1, numpy 2.5.2, pandas 2.3.3, scikit-image 0.26.0, pypdf 6.16.2) →
  `tier1.out`. uv 0.12.1 → `uv --version`. `uv.lock` sha256 `fa624b00…` → `facts.out`.
- The style resolves Arial at `/mnt/c/Windows/Fonts/arial.ttf` (`5f9f2d81…`), with arialbd `3680a1bb…` → `tier1.out`
  (font line), `facts.out`, and `settings/style.py` `FONT_DIRECTORIES`.
- Both published PDFs embed ArialMT and Arial-BoldMT subsets, and their only metadata is `/Producer pypdf` →
  `pdf_fonts.out` (`pdf_fonts.py`).
- All 8 PDFs (bundle, `.ai` and pages) are byte-identical to the published files → `tier1.out` (IDENTICAL lines).
- The 6 SVGs differ in bytes and are equal after removing `<dc:date>` and renumbering ids → `tier1.out` (EQUAL lines),
  `svg_equal.py`. `svg.hashsalt` is `None` under the CRM style → `pdf_fonts.out`.
- Build times of 61–67 s and 30–47 s, and peak RSS of 214 and 294 MB → `/usr/bin/time -v` of the first builds, and
  the `tier1.out` timings.

## Shared inputs (Figure 3 masks and images)
- The metric manifest sha256 is `9fc12705…` and lists 8 CAAX stacks, each with raw/restored C0, reference and
  8 predictions → `masks_vs_figure3.out`, `facts.out`.
- All 72 masks have the sha256 of Figure 3's `stack_scores.csv`, and the paths are equal. H-S07 and L-S00 are
  under `BFS_CAAX_z_smoothing_20260919` → `masks_vs_figure3.out`.
- The 16 image sizes and sha256 → `masks_vs_figure3.out`.
- The Fig 3 mask code is `ef0a2c2`, on native Windows with the 2.34.0 venv → `../fig3_caax/README.md` (not
  re-verified here). It is public as branch `archive/fig2-4-ef0a2c2b` →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`.

## Population chain
- `metric_script_sha256` `414be59f…` equals the current F: file. That file's mtime is 2026-09-28 21:00. The v4
  offsets run went from 21:02:39 to 22:14:44, and the v3 run from 19:23:20 to 20:52:06 → `facts.out` (sha256,
  `ls --full-iso`, `jobs_v3.log`, `offsets_v4.log`).
- The alignment CSVs in `matched_benchmark_results/F3-H-S00` are dated 15:00–15:05, and the normal-offset CSVs
  21:15–21:18 → `facts.out` (`ls`).
- The runner flags (`--gpu --dtype float32 --min-free-gb 60 --offsets-only --search-um 1.5`), the scoring layout
  and the stacks → `run_jobs_v3.sh`, `run_offsets_v4.sh`, `run_workers.sh` (read).
- The logs record only `GPU acceleration enabled. Device: N`, with no package versions → `v4_A_gpu0.log` head in
  `facts.out`.
- There are 32 shift CSVs per CAAX stack, 256 in all. The shift script has `SPACING = (0.5, 0.1625, 0.1625)`, while
  `run_matched_benchmark.py` has per-group spacing with 0.161888 for H → `facts.out`.
- The shift-run logs are dated 2026-10-15 → `ls matched_benchmark_logs`.
- Shape cache `figure3_shape.csv.gz` is `6b627bf1…` (2026-10-15 13:32), and the pre-harmonisation cache is
  `0dc55202…` → `tier2_population.out`, `facts.out`.
- The membrane-shell CNR replay is byte-identical (`b90d8bc2…`) and took 158 s; the archived log records
  97 s in total → `tier2_membrane_cnr.out`, `F:\seg_boundary_alignment_score\logs\membrane_cnr.log`.
- The reduction replay gives `reference_objects.csv.gz`, `curves.csv`, `summary.csv` and `provenance.json`
  byte-identical in 48 s → `tier2_population.out`.
- `boundary_alignment.main` writes `FULL_TABLES/figure3_reference_objects_full_reviewed.csv.gz` on F: →
  `workflows/production/boundary_alignment.py` `main()`.
- The paired-change replay is byte-identical for all 5 files → `tier2_replay.out` (boundary_paired lines).
- The 128 exclusions split as 105 debris, 21 merge pieces and 2 parent debris. The listed figure-3 total is 699.
  Pass labels → `legend_numbers.out`.
- `excluded_objects.csv` (`de7f8efd…`) was first committed in `8377fba` on 2026-10-15, with no reviewer field →
  `facts.out`, and the file header `figure,stack,gt_label,reason,reviewed_in`.

## Human chain
- The 12 source hashes in `perimeter_human_2026-10-23/provenance.json` match the files → `facts.out` (MATCH lines).
- The frozen sheets and the round-1 manifest are byte-identical to F:. The round-2 `manifest.json.gz` decompresses
  to F:'s `manifest.json` (`ba867bff…`). The `.bak` hashes and times → `facts.out`.
- Statuses, timestamps, the one confidence value and the one note; no annotator column (the column list is
  printed) → `facts.out`.
- Round 1 was frozen at `2026-10-23T20:31:31Z` → `plan.json` in `facts.out`.
- The viewer is launched with `C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe`. The F: copies of
  `membrane_review_data.py`, `perimeter_review.py`, `score_perimeter_review.py` and `view_membrane_review.py` equal
  `scripts/` → `facts.out`.
- There are 24 and 32 crops, and all 56 pass the file-hash, array-hash and source-region checks (175 s,
  17.5 GB RSS) → `crops_vs_sources.out`.
- Round-2 rescoring is byte-identical for 3 CSVs plus `receipt.json`. Round-1 rescoring agrees on 2,304 rows to
  ≤ 4.4e-16; for CNR, 546 statuses are identical and 30 are blank → `unavailable` → `tier2_replay.out`.
- The staging replay is byte-identical for 10 files, and `examples.npz` holds identical arrays (56 arrays, same
  bytes) → `tier2_replay.out`.
- MB15_F3-H-S07_ref336 is the only excluded cell, with the note "mask fragmented" → `cell_identity_review.csv`,
  `provenance.json` `conditional_boundary_view`.
- The locator validation failed its gates (112/664 accepted, 8 errors > 1 µm) →
  `reviews/perimeter-round2-validation-2026-10-23/README.md` (read, not re-run; it needs
  `F:\BFS_membrane_context_trials_20261023`).
- `figures/membrane_perimeter_review*` and `supp_figure_5_page3` draw only human-based tables; no locator output
  enters them → `perimeter_human_panels.py` (`load_tables` reads `perimeter_human_2026-10-23` only), and
  `stage_perimeter_human_review.py`, whose docstring reads "never use automatic locations for mask error".

## Expected numbers
- Every row of the numbers table → `legend_numbers.out`. The definitions are written in `legend_numbers.py`.
  **Re-recorded 2026-10-27:** the first record ended with three lines that `legend_numbers.py` does not print
  (round 2: 32 planes, 768 guides, depth 55.02–85.21 µm; 4 round-2 planes with no located guide; round 1: 24
  planes, 576 guides), and the command behind them was not kept (`../verification_all/SUMMARY.md`, row `s5_7`).
  `verification/round_counts.py` now prints exactly those three lines from the committed manifests and the
  round-2 sheet (`round_counts.out`), and `legend_numbers.out` holds only the output of a fresh
  `legend_numbers.py` run, which is otherwise line-for-line equal to the first record.
- The figures-repo tests (`test_perimeter_human`, `test_boundary_paired`, `test_boundary_alignment`,
  `test_perimeter_review`, `test_perimeter_validation`, `test_perimeter_round2_validation`,
  `test_perimeter_sampling`, `test_crm_spec`): 69 passed → `figrepo_tests.out`. The command, from the figures
  checkout, is
  `uv run --frozen python -m pytest -q -p no:cacheprovider tests/test_perimeter_human.py tests/test_boundary_paired.py tests/test_boundary_alignment.py tests/test_perimeter_review.py tests/test_perimeter_validation.py tests/test_perimeter_round2_validation.py tests/test_perimeter_sampling.py tests/test_crm_spec.py`.
  It is the one the clean-shell re-check ran (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/s5_pytest.out`). Its output equals
  `figrepo_tests.out` except for the test time. The record also writes the checkout path as `<FIGREPO>` and ends
  with the exit status (`exit=0`).

## Run it yourself (2026-10-27)
- The only BFS-made inputs are the 72 Figure 3 masks and 16 images (section 2.0) → `masks_vs_figure3.out`; their
  run-it-yourself section is in `../fig3_caax/README.md`.
- The runner commands → `optimized/run_offsets_v4.sh` and `run_jobs_v3.sh` on F: (read, not run);
  `START_PERIMETER_REVIEW.cmd` names the 2.34.0 venv's `python.exe` and `view_membrane_review.py` (`facts.out`).
- No BFS GUI page or `bfs batch` stage computes these metrics → the runners are figures-repo or F: scripts, and
  `git grep` of `bfs2/` at BFS main `f30b1d277` finds none of `run_matched_benchmark`, `score_perimeter_human`
  and `view_membrane_review` (run 2026-10-27, no hits).

## Status on BFS main 1f79d49aa (2026-11-12)
The new scripts follow the rules at the top: CPU only, read only, and `main_tables.sh` refuses a `WORK` that exists.
`main_tables.sh` needs only a figures clone to run `git show` in, not a checkout of the ref. In its record, the
clone is `<FIGREPO>` and the scratch folder `<WORK>`.
- The 8 published PDFs are identical on figures `4955410`, `origin/main` (`b9e05d5`), `origin/feat/stage-all-figures`
  (`db44e24`) and `origin/feat/republish-current-main` (`5895d72`) → `git show <ref>:figures/<file> | sha256sum`,
  run for each file and ref.
- S5 provenance v38 (2026-11-04, figures `b74095b`, `dirty` false) records `5a2c2825…` → `git show
  origin/main:figures/provenance/supp_figure_5.json`, last four versions.
- `958e372` is an ancestor of figures `origin/main` → `git merge-base --is-ancestor`.
- The 13 tables on `b9e05d5`, the five reduction files equal to the run of record, and every legend number in the
  status section → `verification/main_tables.sh` → `main_tables_2026-11-12.out`.
- The 11 + 14 + 98 script copies equal their originals → `verification/script_copies.sh` on
  `../common/boundary_alignment_original_scripts/SHA256SUMS`, `../regen_main/s3s5/SHA256SUMS` and
  `../regen/jobs/fig2_4/v5/SHA256SUMS` → `script_copies_2026-11-12.out`.
- The #29 vendored `boundary_alignment_metric.py` and `run_matched_benchmark.py` are `414be59f…` and `e5be6d84…` →
  `git show origin/feat/stage-all-figures:scripts/vendor/boundary_alignment/<file> | sha256sum`.
- Beaker `fig3_rep_s5` against the run of record: 0/64 + 0/64 masks and 0/480 CSVs byte-identical, the three
  failed items, and the two voxel spot checks → `verification/beaker_fig3_rep_s5.sh` (with `mask_voxels.py`, run
  with the figures `.venv` Python) → `beaker_fig3_rep_s5_2026-11-12.out`.
- The delivered `fig3_rep_s5` project holds 400 cases with `cell.tif` and `DONE`, including the 50 + 50 F3-L cpsam
  and cpsam_v2 cases → `ls` of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_fig3_rep_s5_v2.40.0/republish_v5/fig3`.
- Route states, workloads, times and the post failure → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`,
  `regen_state.json`, `stages\fig3_rep_s5\{REGEN_REPORT.md,beaker.log}`, `stages\fig3_rep_L_cpsam{,_v2}\beaker.log`
  (`50 items ran clean, 0 failed`, `done, status 0`), `stages\s5_s18_h200\beaker_run.json`,
  `posts\fig3_rep_s5_1.out` and `post_work\fig2_4\logs\fig3_assembly.log` (`Segmentation fault`, after
  `scored 50/50`).
- The H200 rerun's route → `/home/derekt/bfs_wt/regen_queue` (`c68383654` plus uncommitted edits):
  `reproducibility/regen/routes/followups.yaml` and `jobs/fig2_4/cases/s5_s18_h200.txt` (`A`, `B`, `C` on
  F3-L-S18), read with `cat`. It is not on this branch (`grep -rn s5_s18_h200 ../regen/` finds nothing).
- In `post.py`, the S5 reduction (`reduce.py 3`) and `perimeter()` come after the Figure 3 assembly. `perimeter()`
  reads the assembly's `fig3/stage/.../stack_scores.csv` → `../regen/jobs/fig2_4/post.py`.
- BFS main: no hit in `bfs2/` for `run_matched_benchmark`, `score_perimeter_human`, `view_membrane_review`,
  `boundary_alignment_metric`, `meijering_gpu` or `cell_before_harmonization` → `git grep -l <name> 1f79d49aa --
  bfs2`. The orchestrator calls `harmonize_nuclei_cell_masks_fast` and saves its result, and the three wrapped
  functions are defined or imported at module level → `git show 1f79d49aa:bfs2/segmentation/orchestrator.py`
  (lines 67, 1650, 1953, 5102–5118).
- `_trt_in_channels` returns 2 for cells and 1 for nuclei on `1f79d49aa`. On `defadd9e6` it returned the same for
  `3d_flows`. `single_plane_method_updates` and `resolve_anisotropy_ratio` change only `n_planes == 1`, and the
  stitch thresholds feed only the 2D+stitched calls → `git diff defadd9e6 1f79d49aa --
  bfs2/segmentation/orchestrator.py bfs2/segmentation/cellpose_wrapper.py`, and `bfs2/config/voxel_sampling.py`.
- No `bfs2/segmentation/` commit in `af631657c..1f79d49aa`, and the only reader/writer pin that moved is tifffile →
  `git log af631657c..1f79d49aa -- bfs2/segmentation` and `git diff af631657c 1f79d49aa -- pyproject.toml
  install/requirements/requirements.txt`.
- The S5 restored image is `BROffsetCorrected_AttenuationCorrected_Denoised_Crop` → the `restored` paths in
  `../regen_main/s3s5/optimized/manifest.json`.
- The #29 stager requires the pre-harmonization segment rows and does not stage the human dataset →
  `scripts/stage_boundary_from_run.py` (`build`, `mask_of`, and the `notes` of `stage`) on
  `origin/feat/stage-all-figures`.
- `render_v2` keeps only `restored_image` rows. `curves.csv` and `summary.csv` hold `own_input`,
  `pre_harmonization` and `restored_image` rows, and `reference_objects.csv.gz` holds no `pre_harmonization` rows →
  `src/bfs_figures/library/visualize/boundary_alignment_panels.py` (`render_v2`), and `scoring.unique()` of the
  three tables.
- `bfs-figures supp-figure-5`, `membrane-perimeter-review`, `boundary-alignment-shape` and
  `boundary-alignment-reviewed` exist on figures `main`: each module defines `main()`, which is what
  `bfs_figures.cli.discover_workflows` requires.
- `seg_relabel_mode` is a registered parameter, and `relabel_mode == "none"` skips harmonization →
  `bfs2/config/_default_params.py`, and `bfs2/segmentation/orchestrator.py` lines 1693 and 5095.
