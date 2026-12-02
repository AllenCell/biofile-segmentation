# Figure 4 / Figure 4 montage / Figure S6 guide: evidence per claim

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** All of them are read-only on `F:` and `D:`, and none uses a GPU.

1. **Build a workspace** with `bash verification/make_workspace.sh`. It needs `FIGREPO` (a bfs-paper-figures checkout),
   `FIGREF` (the commit to read: `FIGREPO_COMMIT` now; the records below read PR #8 head `958e372ae927`) and `WORKSPACE` (a new folder). It copies the
   scripts there and writes `git show` extracts of the figures-repo files they read into `src/`: the committed
   tables, `mask_manifest.csv`, `crop_corrections.json`, `figures/provenance/figure_4.json`, the scoring scripts
   and `figure_4.py`.
2. **Run each check** with `WORKSPACE=… FIGREPO=… FIGREF=… bash verification/run.sh <script>.py`. That runs the
   bfs2 conda python (`~/miniforge3/envs/bfs2`, Python 3.13.13) with `-I` inside `WORKSPACE`. Call every `*.sh`
   with `bash`: a fresh clone does not keep the executable bit. The preprocessing scripts take their arguments
   directly: `f2h_prep_windows.py` none, `build_prep_index.py <output folder>`, and `prep_runs.py` /
   `match_snapshots.py` the arguments written out in `verification/prep_checks.sh`
   (`OUT=<new folder> bash verification/prep_checks.sh` runs all six calls and compares them with the records).
3. **The tier-1 and overlay scripts** in `verification/tier1/` run inside a figures-repo checkout's uv
   environment. `scripts/verify_figure4_overlays.py` overwrites the figures checkout's tracked
   `docs/figure4-overlay-verification.json`. Copy it out, then run
   `git -C <FIGREPO> restore docs/figure4-overlay-verification.json`.
4. **Four records had no saved command.** On 2026-10-27, commands were rebuilt from each record's own header and
   contents. Each one below was run from a clean shell, read-only, and reproduced the stated lines byte for byte.
   They are reconstructions, not the original command lines.
   - `runs_2026-10-27/figrepo_state.out`, lines 1–15 and 35–40:
     `FIGREPO=<figures checkout> bash $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/figrepo_state.sh`. The clean-shell re-check had run the first 7
     paths of lines 1–15 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/fig4_figrepo_state.out`). **Lines 16–34 and 41–51 cannot be
     reconstructed exactly.** Those are the drawing-code `git diff --stat`, log and diff, and the `unchanged docs/…`
     list. The paths given to the stat and the commits compared for the docs list were not recorded, and the record
     does not show them.
   - `runs_2026-10-27/pin_compare.out`: run `a3.py` and then `pin.py` through `run.sh` (step 2). Then, from this
     folder, run `python3 -I verification/pin_compare.py <WORKSPACE>/../paper_params paper_params`.
   - `runs_2026-10-27/runtime_hashes_check.out`:

     ```bash
     python3 -I -c "import json, hashlib; F='$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923'; r=json.load(open(F+'/provenance/runtime_hashes.json')); [print(n, 'recorded', h[:16], 'file', f[:16], 'EQUAL' if f == h else 'DIFFERS') for n, h in r.items() for f in [hashlib.sha256(open(F+'/'+n, 'rb').read()).hexdigest()]]"
     ```
   - `runs_2026-10-27/f2h_producer_copy.out` (reads 1.5 GB from F:, about 20 s):

     ```bash
     P=/mnt/f/Project_3.13_WinInstaller_allscenes_gui/preprocessed
     H="$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640/preprocessed"
     s=3500008161_20251118_Nikon1_25.23_40.6_S24
     for st in Raw_Crop BROffsetCorrected_Crop BROffsetCorrected_AttenuationCorrected_Crop BROffsetCorrected_AttenuationCorrected_Denoised_Crop; do
       a=$(sha256sum < "$P/$st/$s/${s}_C1_T0001.tif" | cut -c1-64); b=$(sha256sum < "$H/$st/$s/${s}_C1_T0001.tif" | cut -c1-64)
       echo "$st S24 C1 producer=$a F2-H=$b $([ "$a" = "$b" ] && echo IDENTICAL || echo DIFFERS)"
     done
     ```

Outputs of the 2026-10-27 run at PR #8 head are in `verification/runs_2026-10-27/` and `verification/tier1/*.out`. In three of them, local paths were replaced on 2026-10-27 and nothing else was edited: the scratch WORKSPACE in `a6.out` (`<WORKSPACE>`), this checkout in `build_prep_index.out` (`<BFS checkout>`), and the figures script's own temporary build tree in `tier1/verify_figure4_overlays.out` (`<isolated temp dir of the script>`).
`runs_2026-10-27/exit_codes.txt` lists every check with exit 0. The CSVs in `verification/`
(`recomputed_ap_curves.csv`, `recomputed_ap50_means.csv`, `pin_summary.json`, `rescore_sample.csv`) are from the
first run (2026-10-16, branch `1ad05aa78`). The 2026-10-27 run reproduced the first three byte-for-byte, and
`rescore_sample.csv` cell-for-cell apart from the `sec` timing column (`runs_2026-10-27/rescore_sample_2026-10-27.csv`).

**Changes to the scripts on 2026-10-27.** `rescore.py` and `a8.py` had read
`origin/feat/performance-scaling-supplements` in `/mnt/c/dev/bfs-paper-figures`. That ref has since moved, to
`046cc4d05`. Both scripts now read `FIGREPO`/`FIGREF`; their logic is unchanged (the repo's ruff-format hook also reflowed them; see `git diff`). `tier1/` was called `build/` when it ran; it was renamed because the repository `.gitignore` ignores every `build/` folder. `make_workspace.sh`,
`rescore_shown_restored.py`, `mask_locations.py`, the preprocessing scripts and `tier1/` are new.

Abbreviations: `F4` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923`, `FF` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`,
`ZS` = `/mnt/f/BFS_CAAX_z_smoothing_20260919`, and `FR` = the figures repo at `958e372ae927`.

## Published files and figures-repo state
- **Published hashes.** `sha256sum` of `figures/{figure_4,figure_4_montage,supp_figure_6}.{pdf,ai,svg}` in the
  read-only published copy and in `FR`. The two are equal, and each `.ai` equals its `.pdf`.
- **Page sizes.** 174 × 279 / 254 × 237 / 174 × 187 mm, from `pypdf` mediabox. The only PDF metadata is
  `/Producer: pypdf`.
- **Fig 4 data and scripts unchanged since `1ad05aa78`.** `git diff --quiet` for each path
  (`runs_2026-10-27/figrepo_state.out`).
- **Drawing changes since `b7f36a3`.** The only Fig 4 change is in `matched_ablation.py`, in commit `c92c3ba`:
  `ax.set_xticks(np.arange(0, xmax + 1, 50))` became `… 20)` (`figrepo_state.out`).
  - `related_supplements.py` and `settings/figures.py` also changed. `git diff -U0` puts the
    `related_supplements.py` hunks at new lines 25–28, 32–33, 59, 69–74 and 150–152. Those are the S2–S5, S8/S9
    and S1/S2 branches and `tracking_comparison`. None is in the S6 branch (new lines 104–117) or in the caption
    block S6 shares (118–146).
  - The S6 PDF hash is `e8401df4` both at v18 (`b7f36a3`) and in the 958e372 rebuild, so no change reaches S6.
- **Provenance history.** Fig 4 v20–22 are `0a40bf84`, v23–25 `fa28318d`. Montage v3–6 are `c13b1418`. S6 v18–19
  are `e8401df4` (`figrepo_state.out`).
- **Publishing commits.** `git log -- figures/<stem>.pdf`: Fig 4 `9e99b9a`, montage `79ab220`, S6 `cbc2069`.
- **Old vs new Fig 4 differ only in the E/F ticks.**
  - `tier1/render_diff.py`, pypdfium2 at 150 dpi: 7,066 differing pixels in two bands at y 140.7–144.1 and
    175.9–179.3 mm (`tier1/render_diff_fig4_old_vs_new.out`).
  - Visual check: crops of y 125–185 mm of both renders show only the depth-axis labels changing, from 0/50/100 to
    0/20/…/120 on the nuclei and cells rows of E and F (`tier1/figure_4_EF_crop_0a40bf84.png`,
    `tier1/figure_4_EF_crop_fa28318d.png`).
- **Stale verification records in the figures repo.**
  - `docs/crm-reproduction-verification.json` records Fig 4 as `0a40bf84` with `uv.lock` `33724792`.
  - The committed `docs/figure4-overlay-verification.json` (2026-09-24) records Fig 4 `78de005f` (provenance v19)
    and the montage `a647077b` (v2).

  Neither matches the published files (`figrepo_state.out`).

## Tier 1
- **Byte-identical rebuild.** `tier1/run.sh` with `FIGREPO=FR` (`tier1/run.out`): all three PDFs and `.ai` files
  equal both the published bytes and the expected hashes. The first interactive build that day gave the same
  hashes.
- **No acquisition drive needed.**
  - `tier1/hidden_drives.sh` (`tier1/hidden_drives.out`): inside `unshare -rm`, the five mounts are covered by
    tmpfs, `/mnt/f` shows 0 entries, the three builds succeed, and the PDF hashes are equal to published.
  - `scripts/verify_figure4_overlays.py` in `FR` (F: opens blocked by an audit hook; rebuild in an isolated copy):
    `PASS: both standard ablation outputs reproduce exactly with F-drive reads blocked`, with
    `layout_failures: []` for both. Record: `tier1/figure4-overlay-verification_2026-10-27.json`.
- **Rebuilt vs published pixels.** 0 differing pixels at 150 dpi (`tier1/render_diff_fig4_old_vs_new.out`, second
  block).
- **SVG normalisation.** `tier1/normalize_svg.py` strips `<dc:date>` and renumbers `id="…"` (and every reference to
  them) in order of first appearance. The normalised SVGs are equal for all three figures (`tier1/run.out`).
  `svg.hashsalt None` was printed from the build environment.
- **`--extra images` is required.** `tier1/plain_sync_missing_skimage.out`: `uv sync --frozen` removes
  scikit-image/tifffile/imagecodecs, all three commands then raise `ModuleNotFoundError: No module named 'skimage'`
  from `nuclear_orthogonal.py:16`, and re-syncing with the extra restores them. The README sentence is
  `FR/README.md` lines 298–301.
- **Build environment.** `uv run python -c` printed Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3,
  scipy 1.18.1, skimage 0.26.0, `pdf.fonttype 42`. `findfont` gives `/mnt/c/Windows/Fonts/arial.ttf` and
  `arialbd.ttf`, whose `sha256sum` equals the font list in `docs/crm-reproduction-verification.json`. `uv.lock`
  sha256 `fa624b00…` equals `git show HEAD:uv.lock | sha256sum`. pypdf 6.16.2 and pypdfium2 5.13.0 are from the
  `runtime` block of the overlay-verification record.
- **Font fallbacks.** `ACCEPTABLE_FAMILIES` in `FR/src/bfs_figures/settings/style.py`.
- **Build times and RSS.** `/usr/bin/time` around each first build: 35.9 / 29.9 / 30.5 s, max RSS 430 / 531 /
  507 MB. `run.out` prints the scripted times.

## Where numbers and images come from
- **Which tables `figure_4.py` reads.** `read_csv` of stack_scores, ap_per_stack and miss_volume_by_depth, then
  `render_tables` (`FR/src/bfs_figures/workflows/figures/figure_4.py`).
- **Panel definitions.** AP mean/SEM by `iou_threshold`, the 0.743 line, the n_reference ≥ 30 (E) and
  n_detected ≥ 30 (F) filters, and `check_coverage`: `FR/src/bfs_figures/library/visualize/matched_ablation.py`.
- **Montage and S6 inputs.** `figure_4_montage.py` and `related_supplements.render` branch `number == 6`: both call
  `check_coverage(stack_scores)`, then `load_example(figure, power, scores)` for (2, high), (2, low), (3, high),
  (3, low), then `stage_panel`. Their `provenance.json` inputs list `stack_scores.csv` + 4 `.npz` + `metadata.json`
  (`figures/provenance/{figure_4_montage,supp_figure_6}.json` v6 / v19).
- **`load_example` assertions.** `FR/src/bfs_figures/library/visualize/ablation_overlays.py` lines 24–58: the
  scores sha, the reference and prediction sha equal to the `stack_scores` rows, the label counts, and the asset
  sha.
- **Deep plane drawn.** `stage_panel` uses `info["sections"][len - 1]`. The deep z is 170 (H2B) and 190 (CAAX)
  with dz 0.5, which gives 85 / 95 µm (`metadata.json`).
- **Scale bars.** `bar(ax, ext, 20 if figure == 2 else 40)` for XY, and `10` for XZ/YZ (`ablation_overlays.py`).
- **Display windows.** `stage_figure4_overlays.py`: `np.percentile(..., [1, 99.5 if figure == 2 else 99.7])` over
  both saved XY planes.
- **Example table.** Paths, sha256 prefixes, label counts and `stage_scores` were read from
  `FR/data/figure4_overlays/metadata.json`. The irradiances in `metadata.json` are 1820 / 224 / 1120 / 140.
- **Committed tables equal F4/tables.** sha256 of stack_scores, ap_per_stack, miss_volume_by_depth, model_summary
  and coverage (`runs_2026-10-27/a6.out`), and of `reference_object_scores.csv.gz` (`a8.out`, `44bf74b2…`).
- **8,000 AP rows, 10 thresholds 0.50–0.95, 25 per group; AP@0.5 == ap50.** Diff 0 (`a6.out`).
- **252,784 object rows.** These equal the sum of n_reference (`a6.out`, `a10.out`).
- **Export path.** endpoint_frames + analysis/cases + apply_registered_repairs, and the depth formula:
  `scripts/score_figure4_ablation.py`, `scripts/audit_figure4_current.py::aggregate_volume` (in the workspace
  `src/`).

## Environments
- **The run's venv path.** `F4/supervisor.json` (python `C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe`).
- **Package versions.** dist-info names under `.venv/Lib/site-packages` and `pyvenv.cfg` (version_info 3.13.13),
  read 2026-10-16. Whether they are unchanged since the run is not verified.
- **bfs2 source assertion.** `run_nuclear_benchmark.py` and `publication_caax_worker.py` both carry
  `assert Path(bfs2.__file__)...is_relative_to(REPO)`, with REPO = `C:/dev/BFS_cell_fragment_harmonization/BFS`.
- **That checkout's state.** HEAD ef0a2c2b37f9, branch feat/cell-fragment-harmonization, `describe`
  v2.33.0-40-gef0a2c2b, 0 status lines, and the 3 file sha256 equal to `F4/provenance/source_hashes.json` and to
  the HEAD blobs: `runs_2026-10-27/g.out` (re-run 2026-10-27).
- **Not on main.** `branch -r --contains ef0a2c2` is empty, and `merge-base --is-ancestor` prints
  `NOT_ON_ORIGIN_MAIN` (`runs_2026-10-27/g2.out`; re-run later on 2026-10-27 with the same output, because that
  clone has not fetched). **Public since 2026-10-27:** GitHub branch `archive/fig2-4-ef0a2c2b` has head
  `ef0a2c2b37f9…` (`gh api`, `git ls-remote`) → `../fig2_h2b/verification/ef0a2c2_public.sh`,
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`.
- **Scoring env.** `runs_2026-10-27/py.out` (tifffile 2026.8.16, numpy 2.4.6, pandas 2.3.3). scipy 1.18.0 and
  skimage 0.26.0 were printed with `python -I -c`.
- **The provenance `bfs` field.** `_bfs_version()` in `FR/src/bfs_figures/library/provenance.py` reads
  `origin/main:.release-please-manifest.json` of `$BFS_REPO` or a default local checkout.

## Preprocessing (new 2026-10-27)
- **Image-to-run matching.** `prep_runs.py <project> <stem> <channel> [<snapshot>] [<record folder>]`, with the
  exact arguments in `verification/prep_checks.sh`.
  - F3-H: `runs_2026-10-27/prep_runs_F3-H.out`, 25 runs, one settings group, 100/100 matched.
  - F3-L: `prep_runs_F3-L.out`, 2 runs; run 1 matches 75 raw/br/br_atten images and run 2 matches 25 restored.
  - F2-L: `prep_runs_F2-L.out`, 1 run, 100/100.

  The run window is `started_at`–`completed_at` of `performance_reports/provenance_run/…/provenance_run_*.json`.
  The image time is `os.stat().st_mtime` of `preprocessed/<stage>/<scene>/<scene>_C{0|1}_T0001.tif`, using the
  channel Figure 4 reads.
- **BFS version and commit.** `bfs2_version` / `git_commit` of the same JSONs (`SETTINGS` lines): F2-L 2.22.3 /
  `c5351fe126d9…`; F3-L 2.8.0 / null; F3-H 2.30.1 / null.
  - `c5351fe1` on BFS main: `git merge-base --is-ancestor c5351fe1… origin/main` succeeds in the BFS repo, and
    `git tag --contains` lists `v2.23.0` first.
- **Snapshot equality.** `match_snapshots.py <log> <every processing_parameters*.csv in the project>`, one call per
  run log (3 for F2-H, 2 for F3-L, 1 for F3-H); each record is its cohort's calls concatenated.
  - F3-L: `runs_2026-10-27/match_snapshots_F3-L.out`. `…_063814.csv` and `…_071411.csv` differ from their run
    logs in 0 values.
  - F3-H: `match_snapshots_F3-H.out`. The best is 4 differing values (`br_path`, `file_list_csv`, `raw`, `scene`)
    for `processing_parameters_20260809_150911.csv` and its identical copy `…_backup_pre_models_163710.csv`.
  - F2-H: `match_snapshots_F2-H.out`. The run-named snapshots `…_20260328_232002`, `…_20260329_094350` and
    `…_20260329_114406` each differ in 0 values.
  - F2-L: the same comparison inside `prep_runs_F2-L.out` ("differing shared keys 0", 639 values).
- **F3-H logs identical except `scene`.** "keys that vary between logs: {'scene': '25 values'}"
  (`prep_runs_F3-H.out`).
- **F3-H request overrides `br_path`.** The request block of the F3-H log reads `black_reference_path =
  …br_20251118_Nikon1.nd2`, while the snapshot's `br_path` is `br_20260622.nd2`. That the request value is the one
  used is inferred from BFS passing request fields to the stage; it was not traced through the 2.30.1 code.
- **F2-H images are copies.** For S24, C1, all four stages: equal size and nanosecond mtime (`stat`), and equal
  sha256 (`runs_2026-10-27/f2h_producer_copy.out`). The other 24 scenes were not hashed.
- **F2-H run windows.** `f2h_prep_windows.py` (`runs_2026-10-27/f2h_prep_windows.out`): 14 logged runs, of which
  the restored and raw ranges fall inside one logged window each. The br and br_atten ranges, 09:43:55–09:46:25,
  fall after `run_20260329_094350` started, and that log has no `Duration`/`Status` lines.
- **Pins and index.** `build_prep_index.py paper_params/preprocessing` (`runs_2026-10-27/build_prep_index.out`).
  Each pin is a `shutil.copyfile` asserted equal by sha256, and the index records the source, log and provenance
  paths with sha256, the request parameters and the run fields. **Correction (2026-10-27):** the first version said
  "All seven sources are LF UTF-8 (`file -b`)". `file -b` here does not report line endings; every one of the seven
  sources, and so every pin, has CRLF line endings (`grep -c $'\r$'`: 563–691 lines each,
  `runs_2026-10-27/gitattributes_check.out`). The pins are byte copies, so their sha256 equals the CRLF sources'.
- **Shared settings.** Read from the pins (`blackref_*`, `zatt_*`, `denoise_*`, `const_ch*`, `crop_*`,
  `cp3_env_path`) and from the request blocks in `INDEX_preprocessing.json` (`z_attenuation_method=exp`,
  `denoise_model=denoise_cyto3`, BR paths, input paths).
- **Preprocessing durations.** `Duration:` lines of the logs, and the F3-H provenance start/end: 25 runs, 7.4–18.4
  min, at most 8 concurrent.
- **Earlier statements, checked again.**
  - Stage folder names and channels per arm come from the `prepare_figure4_ablation.py` STAGES and the endpoint
    `result.json` `input_path`.
  - The BR_info.txt contents were read from S0 of each project.
  - The QC_Diagnostics and `float_stats*.json` sidecars were listed with `ls`.
  - Preflight totals: 300 inputs, 83,457,418,643 bytes; 450 alignment rows, min br_atten correlation 0.991806, max
    offset spread 0.0 (`runs_2026-10-27/a7.out`).
  - 8 of the 300 inputs re-hash equal to `stage_inputs.json` (`a7.out`).

## Segmentation / pinned CSVs
- **Configuration groups.** Within each (figure, model, stage) group, the CSVs vary only in project_root,
  seg_gpu_device(s), seg_roi_enable and seg_flow_enable_percentile_stretch (`runs_2026-10-27/a3.out`). After
  excluding those, the CSVs are identical across the 4 stages, and cpsam vs cpdino differ only in the model path
  (`a4.out`).
- **Pins regenerated.**
  - `pin.py` writes the 20 pins and `INDEX_fig4.json` into `<workspace>/../paper_params`.
  - `runs_2026-10-27/pin_compare.out`: the 20 CSVs are byte-identical to `D:/BFS_tracking_figure/paper_params/fig4/`.
    The 10 committed `_cellpose` pins and `INDEX_fig4.json` are byte-identical to `paper_params/`, and the 20
    index keys and entries equal the fig4 entries of `D:/…/paper_params/INDEX.json`.
  - `pin_summary.json` is byte-identical to the committed one.
  - **2026-11-12.** `D:/BFS_tracking_figure/` is no longer on the workstation, so the comparison with D: cannot be
    repeated. `verification/main_1f79d49aa/pins_vs_job_csvs.py` checks the 10 committed `_cellpose` pins against
    the job CSVs `INDEX_fig4.json` names, which are still on F:. Each source's LF sha256 equals the index, and
    each pin is that text plus the two appended rows: 10/10 (`pins_vs_job_csvs.out`).
- **Pin format matches Figs 2/3.** CRLF→LF plus the 2 appended rows, with `source_sha256` taken of the LF text.
  Checked 2026-10-16 with `diff` and `sha256sum` of `FF/jobs/F2_cpsam_raw_00/.../processing_parameters.csv` vs
  `D:/.../fig2/F2_cpsam_raw_cellpose.csv` (the LF sha `885a9877…` equals the INDEX value; the raw bytes are
  `57cadaf1…`).
- **Key settings.** Thresholds, smoothing, min_size, percentiles, bf16, boundary mode and input_source come from
  `pin_summary.json`.
- **Actual Cellpose call arguments** (`runs_2026-10-27/a8.out`, `eval_calls` in `result.json`):
  - H2B: anisotropy 3.09, cellprob 0, flow3D_smooth [2,0,0], min_size 1000.
  - CAAX cell: cellprob −6, [2,0,0], min_size 2000, engine TRTEngineModule.
  - CAAX nuclei: cellprob −3, [1,0,0], min_size 200, niter 1000.
- **Checkpoint sha256.** `F4/provenance/checkpoint_hashes.json`; `study.json` model_sha256.
- **Engines.** All `.plan` files under `FF/engines` have mtime 2026-09-21 (`find -printf`).
- **Worker sha256 values.** `sha256sum F4/*.py` (`runs_2026-10-27/g.out` tail) equals
  `F4/provenance/runtime_hashes.json` for all 3 workers (`runs_2026-10-27/runtime_hashes_check.out`).
- **Mask locations.** `mask_locations.py` (`runs_2026-10-27/mask_locations.out`):
  - br/br_atten: 396 in F4 jobs, 2 in repairs, 2 in diagnostics;
  - raw/restored: 352 in FF jobs, 28 in FF diagnostics, 16 in ZS, 4 in F4 repairs.
- **F3-H-S10 correction.** `repairs/F3-H-S10_full_field/registered.json` (`changed_scientific_parameters`
  `[seg_roi_enable]`) and `repairs/applied.json` (8 cases), via `a8.out`. The ROI and centroid ranges are from
  `F4/diagnostics/F3-H-S10_roi_evidence.json` (read 2026-10-16).
- **Case accounting.** `F4/scoring_status.json`: new_cases 400, reused_endpoint_cases 396, corrected_cases 8. In
  `stack_scores.csv`, path matching gives 396 F4-job masks, 8 repair/diagnostic masks and 396 reused masks.

## Reference
- **Reference locations.** `mask_locations.py`: 89 scenes in FF jobs, 7 in FF diagnostics (scenes listed), and 4 in
  ZS (F3-H-S07, F3-H-S22, F3-L-S00, F3-L-S01).
- **Self-reference.** 99 self-reference rows, all with AP50 1.0. F3-H-S10 restored cpdino is non-self, with AP50 1.0
  (`a6.out`).
- **keep_ids rule.** Minimum 2000 voxels, border 8: `scripts/score_matched_benchmark.py`.
- **Retained reference totals per cohort.** `a10.out`.

## Overlay archives (montage, S6, Fig 4 G/H)
- **Re-stage.** `tier1/restage_overlays.sh` (`tier1/restage_overlays.out`, exit 0):
  - each scene × stage prints "source/score hashes verified", which means the asserts on the image sha, the mask
    sha and the label counts passed;
  - `compare_overlays.py` reports each `.npz` and `metadata.json` byte-identical, with 54 arrays per scene equal
    in dtype and values;
  - `ALL IDENTICAL`.
  An earlier interactive re-stage that day gave the same result. Time and RSS are from `/usr/bin/time`.
- **Re-scoring the drawn restored column.** `rescore_shown_restored.py` (`runs_2026-10-27/rescore_shown_restored.out`,
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/rescore_shown_restored.csv`): 4 cases, TP/FP/FN identical at all thresholds, counts equal,
  max |ΔAP| 1.1e-16. `rescore.py` covers the other 12 drawn cases (raw/br/br_atten of the four scenes, cpsam rows
  of `rescore_sample.csv`).

## Scoring checks and numbers
- **Recomputed summaries.** model_summary is reproduced to 1.1e-16, and miss_volume_by_depth to 1.4e-14 with exact
  counts (`a6.out`).
- **Mask hashes.** "hashed 801 mismatch 0" (`a6.out`).
- **Rescoring sample.** 27 cases: "ALL EXACT True" (`runs_2026-10-27/rescore.out`).
- **AP50 table.** `a6.out`; `recomputed_ap50_means.csv`.
- **Panel F maximum and restored-CPSAM ranges.** `a10.out`.
- **F3-H-S10 superseded vs current rows.** `a9.out`: 8 rows differ, the reference sha is unchanged, and the mean
  shifts are as stated.

## Discrepancies found (docs vs files)
- **First version of this guide (2026-10-16).**
  - It recorded `figure_4.pdf` as `0a40bf84…`, built at 086a933 (v20). That was true then; the published PDF is
    now `fa28318d…` (tick change, above).
  - It said all raw/restored masks and references were in `FF\jobs`. 48 masks and 11 references are elsewhere
    (`mask_locations.out`).
  - It said "400 new + 396 reused + 8 corrected", which is 804. The 8 corrections overlap the 400.
  - It said preprocessing settings were not recoverable. They are recoverable from the run logs and
    snapshots for F2-L and F3-L exactly, for F3-H up to 4 I/O keys, and for F2-H raw and restored.
- **Fig 2 guide.** It said the F2-L log "does not record the BFS version or commit" (corrected in that guide on 2026-10-27). The run's provenance JSON
  (`performance_reports/provenance_run/file_list_20260624_163324/provenance_run_20260624_163345_98844736.json`)
  records 2.22.3 / `c5351fe1`.
- **Figures repo.**
  - `README.md` says the `images` extra is needed only for workflows that read masks or volumes, but Fig 4, the
    montage and S6 need it.
  - `docs/crm-reproduction-verification.json` and `docs/figure4-overlay-verification.json` certify older PDFs.
  - The legends link the methods doc by branch name (`blob/feat/performance-scaling-supplements/…`), not by commit.
- **Earlier findings, still true.**
  - The reference is model-derived, not annotated.
  - The inference code is ef0a2c2, not the 2.34.0 venv's install.
  - The audit doc's restored-CPSAM high-cell range of 100.62–108.65% predates the F3-H-S10 correction; the final
    tables give 100.64–108.65%.
  - The Fig 2/3 INDEX note omits the roi/stretch variants.
  - The INDEX `source_sha256` is of the LF text.

## Run it yourself and packaging (2026-10-27)
- **The six preprocessing records reproduce from written-out arguments.** `prep_checks.sh` holds one call per record
  (the project root, file stem, channel, candidate snapshot and record folder of `prep_runs.py`; the run logs and
  candidate globs of `match_snapshots.py`). All six outputs are byte-identical to `runs_2026-10-27/` →
  `runs_2026-10-27/prep_checks.out`. The arguments were reconstructed from the records themselves (the log path in
  each `match_snapshots` header, the candidate paths and run ids in the bodies, and the cohort tables of
  `INDEX_preprocessing.json`); byte equality is the proof that they are the ones used.
- **CRLF pins stay byte-exact in git.** `paper_params/preprocessing/.gitattributes` sets `*.csv -text`. With it,
  `git hash-object --path=<pin>` equals `git hash-object --no-filters` for all 17 CRLF pins of the Figure 2, 3, 4 and
  S1 guides; hashed as if one folder up, outside the rule, every one would be converted →
  `gitattributes_check.sh`, `runs_2026-10-27/gitattributes_check.out`.
- **`paper_params/file_lists/`** holds the four cohorts' project file lists with CRLF converted to LF, and
  `paper_params/SOURCES.tsv` names the source of every pinned file; all 21 equal their sources →
  `verification/run_it_yourself/check.sh`, `check.out`.
- The crop boxes of the F2-H, F2-L and F3-L lists reproduce every stage shape; the F3-H list has none → `check.out`.
- All 10 F4 pins name `Black Ref + Attenuation + Denoised` as input → `INDEX_fig4.json` notes and `pin_summary.json`;
  the label of each arm and the folder it reads → `_source_to_folder` in `bfs2/cli.py` at `f30b1d277`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/gui_labels.out`).
- 87 `tune analyze` runs on main, 0 errors; the 17 against the F3-H list read the ND2 over S3 and report no issues →
  `check.out`.
- Not done: no preprocessing or segmentation ran with these commands, and no Figure 4 mask was regenerated.
