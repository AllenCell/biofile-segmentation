# Figure 3 guide: evidence per claim

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** The `*.sh` runners need `WORKSPACE` set to a folder holding the scripts in `verification/work/` and the `git show` copies of the branch files they read. The first runs, on 2026-10-16, used a temporary WORKSPACE that was not kept, so they cannot be repeated in their original folder; the `run.out` files record those runs as they happened. Everything they read on `F:` / `D:` is read-only. Call every script with `bash`: a fresh clone does not keep the executable bit.

`verification/rerun_2026-10-27/run_work_checks.sh` now builds that WORKSPACE itself, from a bfs-paper-figures checkout at PR #8 head (`FIGREPO=… WORKSPACE=<new dir> bash <BFS checkout>/reproducibility/fig3_caax/verification/rerun_2026-10-27/run_work_checks.sh`), and runs every `work/` script. It replaces the lost WORKSPACE of the first runs. Its 2026-10-27 outputs are in `rerun_2026-10-27/out/`. The section "PR #8 head and the montage/S4 extension" at the end lists the newer checks.

Each line pairs a claim with the file or command that verified it, on 2026-10-16. Abbreviations:

- `FR` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`
- `PF` = `git -C /mnt/c/dev/bfs-paper-figures show origin/feat/performance-scaling-supplements:<path>`
- `MC` = `data/figure3_reference_options_2026-09-23/matched_cpdino`
- `work/` = the scripts in `verification/work/` (`c.py` … `x.py`)

"Doc only" marks claims taken from a document and not independently re-measured.

## Dataset and inputs
- There are 50 records: 25 high (spacing 0.5/0.161888, 1120 mW/cm²) and 25 low (0.5/0.1625, 140 mW/cm²). Evidence: `FR/study.json` `figure3.records`, counted by `work/o.py`.
- The high-power scene names are `3500008161_20251118_Nikon1_25.23_40.6_S*` and the low-power ones are `…_3.15_40.6_S*`. Evidence: the records' `scene` field and the folder names.
- The original ND2 containers are an S3 URL (high) and a `\\allen\programs\…` path (low). Evidence: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/CAAX_FineTuning/file_list_20260325_181524_cloud_nd2path.csv` and `/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640/paths_csv/file_list_20260419_153449.csv`; `uniq -c` shows 25 rows each.
- Black references: `br_20251118_Nikon1.nd2` (high) and `br_20251119_Nikon1.nd2` (low). Evidence: `PF release/manifests/by-figure/figure_3.csv`, role `black_reference`.
- The high project's CSV `br_path` is `br_20260622.nd2`, and its `file_list_csv` points at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Labelfree_8816_3D_BoundingBox/…`. Evidence: `grep` of `processing_parameters_backup_pre_models_163710.csv` and `processing_parameters.csv`.
- Preprocessing ran 2026-08-09 15:54–16:28 (high) and 2026-04-19 06:38–07:45 (low). Evidence: stat of `preprocessed/*/*/*_T0001.tif` mtimes, `work/n.py`.
- The low-power `denoise_method` is `dynamic` in the 07:12 snapshot and `constant` in the current CSV. Evidence: `work/o.py` diff.
- The release manifest lists the preprocessed images as `pending_full_hash`. Evidence: the `PF release/manifests/by-figure/figure_3.csv` checksum_status column.
- The raw-arm input sha256 are recorded in project.json and asserted at run time. Evidence: `FR/jobs/F3_cpsam_raw_00/project.json` (`caax_raw`/`h2b_raw` sha256) and `FR/publication_caax_worker.py` L543–545.

## Figure build and provenance (as of `1ad05aa78`, 2026-10-16; for PR #8 head see the last section)
- Branch tip is `1ad05aa78`. Evidence: `git log -1 origin/feat/performance-scaling-supplements`.
- `figure_3.py` calls `matched_reference.render(3, …)`. Evidence: `PF src/bfs_figures/workflows/figures/figure_3.py`.
- The figure history (ca82e6e, 2026-10-12, the last change) touched only the legend docstring. Evidence: `git log -- figure_3.py`.
- The artwork is v18, built 2026-09-24 at 086a933 on `feat/matched-figure-benchmark` with BFS 2.32.0, and its PDF sha256 starts `057b9a70`. Evidence: `PF figures/provenance/figure_3.json` (last of 18 versions).
- The current `figures/figure_3.pdf` sha256 is `057b9a70…7734` and the montage is `2cd573c3…`. Evidence: `git show … | sha256sum`.
- The PDF was rebuilt byte- and pixel-identically at f7ddab32. Evidence: `PF docs/crm-reproduction-verification.json`, `figure_3` block.
- The pre-CRM build was `d76b2254`, equal to the selected review PDF. Runtime: Python 3.13.14, pandas 2.3.3, and so on, plus font hashes. Evidence: `PF docs/figure2-3-submission-verification.json`, and sha256 of the `PF reviews/…/figure_3_option_a_figure2_layout.pdf` = `d76b2254…`.
- The page reads the ap, depth_and_cnr and stack_scores CSVs plus three section files. Evidence: `matched_reference.render`/`load_scores` and the provenance v18 `inputs`.
- `load_scores` asserts 400 rows, 25 per group, 50 self-comparisons equal to 1, and one reference hash per scene. Evidence: `PF src/bfs_figures/library/visualize/matched_reference.py` L42–57.
- E/F shows S00 for both powers. The low-power E/F masks come from `BFS_CAAX_z_smoothing_20260919`. Evidence: `PF data/figure3_matched_review/metadata.json` `powers.*.metadata.sources`, `work/r.py`.

## Tables and numbers
- The 7 tables are byte-identical between the branch and `/mnt/f/BFS_figure3_reference_options_20260923/tables/`. Evidence: `work/p.sh`.
- The sha256 values equal those in `MC/provenance.json` and `MC/validation.json`.
- The scored source is `FR/study.json` with sha256 `8ed45d0b…`, unchanged. The scorer script sha256 `a19e48e4…` equals the branch copy. Evidence: `study_provenance.json`, and sha256 of `FR/study.json` and `PF scripts/score_figure3_reference_options.py`.
- `score_matched_benchmark.py` on the branch equals `FR/score_matched_benchmark.py` (sha256 `6a028f7e…`). `FR/provenance/publication_driver_hashes.json` lists `4c315f15…` and `540faea3…`, which do not match. Evidence: `work/p.sh` and sha256sum of the `FR` files.
- Every per-group mean in the README table, including the reference totals 7,150 and 12,030, comes from `MC/stack_scores.csv` via `work/q.py`.
- The means equal `MC/model_summary.csv`. Evidence: visual comparison of the `q.py` output against `model_summary.csv`.
- `…_ap.csv` at IoU 0.5 equals the scene-mean ap50, with a maximum absolute difference of 1.1e-16. The CPSAM values at 0.75 and 0.9 are listed by the same script. Evidence: `work/q.py`.
- `…_depth_and_cnr.csv` has 640 rows (200/200/120/120), with minimum n = 31. Evidence: `work/q.py`.
- The historical-reference CPSAM restored AP is 0.708351 (high) and 0.681729 (low). Doc only: `PF docs/figure3-reference-options-legend.md` and `docs/figure3-ap-and-crop-diagnosis-2026-09-23.md`.
- Scoring rules: ≥ 2000 voxels, 8 px from the XY border, thresholds arange(0.5, 1, 0.05), AP = tp/(tp+fp+fn) after linear_sum_assignment, and a CNR background of at least 20,000 voxels. Evidence: `FR/score_matched_benchmark.py` L23 and L58–157.
- `compare` and the self-comparison shortcut. Evidence: `PF scripts/score_figure3_reference_options.py` L79–92.
- The reverse-direction controls are 0.97971 and 0.980614. Evidence: `MC/validation.json`.

## Segmentation run
- The code checkout is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS` at HEAD `ef0a2c2…` on branch `feat/cell-fragment-harmonization`, and `git status` is clean. Evidence: `work/b.sh` (run in WSL, since the `.git` file points to the WSL gitdir).
- The 3 hashed sources equal `FR/provenance/source_hashes.json` and `FR/provenance/source/*`. Evidence: `work/b.sh` sha256.
- The drivers pin that repo on `sys.path` and assert `bfs2.__file__`. Evidence: `FR/run_final_benchmark.py` L13–19 and `FR/publication_caax_worker.py` L16–17 and L438–440.
- The z-smoothing study used the same commit and the same `orchestrator.py` hash. Evidence: `/mnt/f/BFS_CAAX_z_smoothing_20260919/provenance/code_version.json` and the sha256 of `provenance/source/*`.
- The interpreter was the Windows `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`. Evidence: `grep BFS2_2.3 FR/logs/F3_*.log` (site-packages warning lines).
- Library versions on 2026-10-07: cellpose 4.2.1.1, torch 2.12.1+cu132, TensorRT 10.16.1.11. Evidence: the `versions` field of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/regen_test/runs/fig3/*/pubcode_ef0a2c2b3/result.json`.
- The GPU is an RTX PRO 5000 Blackwell and the engines are TRT FP16. Evidence: the engine paths in `FR/logs/F3_cpdino_restored_15.log` (`…_sm120…_fp16.plan`), the regen `gpu_name`, and `seg_use_bfloat16=False` in every case CSV (`work/w.py`).
- The 5 checkpoint sha256 values equal `study.json figure3.model_sha256` and the nuclei engine receipt. Evidence: `sha256sum` of the 5 weight files, and `FR/jobs/F3_cpdino_restored_15/provenance/cpdino_{cell,nuclei}_engine.json`.
- The training labels come from `segmented/…_3d_flows`; 23/25 high-power scenes were used (no S04, S12) and no low-power scene. Evidence: `/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_{cpdino,cpsam}/training_command.txt` and `training_set.csv` (awk count), plus `model_cpdino-vitb/training_command.txt`.
- The label masks were written on 2026-08-09 between 16:55 and 18:53. The bracketing CSVs name `cpsam_20250930_083829`, CP −4, anisotropy 1. Evidence: `ls --time-style` of `segmented/*/*.tif`, and grep of `processing_parameters_backup_pre_models_163710.csv` and `…_pre_segmeasure_175354.csv`.
- No annotation/correction files were found under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning`. Evidence: `find -maxdepth 3 -iname '*annot*' -o '*correct*' -o '*curat*'`. This is a negative search, not proof.

## Pinned CSVs and the condition tag
- The pinned CSV sha256 values. Evidence: `work/d.py` (sha256 of each `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/*.csv`).
- Each pinned CSV equals its INDEX source plus `seg_tile_grid` and `seg_tile_grid_halo`. Evidence: `work/d.py` diff.
- INDEX `source_sha256` values match the LF-normalised source bytes for all 34 entries (fig2 16, fig3 16, fig5 2). None matches the raw bytes. Evidence: `work/e.py` and `work/x.py`.
- Diffs of all case CSVs against the pinned CSVs:
  - The 368 jobs differ only in tile_grid/halo, `project_root` and the GPU index. Evidence: `work/f.py`.
  - The 16 z-smoothing cases differ in the same keys. Evidence: `work/i.py`.
  - The 16 no-ROI cases also have `seg_roi_enable` `True` → `false`. Evidence: `work/i.py`.
- The 8 pinned CSVs differ among themselves only in `seg_model_cyto`, `project_root` and the GPU index, and raw equals restored. Evidence: `work/j.py`.
- The input is passed as explicit overrides. Evidence: `FR/publication_caax_worker.py` `input_paths` L148–153 and the `run_segmentation(… nuclei_input_override, cyto_input_override)` call at L588–600.
- `regen.py --input raw` uses `raw_image` (C0) plus its C1 sibling. Evidence: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/regen_test/tools/regen.py`.
- The tag `a3.09_p-6_normal`. Evidence: `condition_tag` in `FR/publication_caax_worker.py` L423–425 and `worker` L558–567.
- `anisotropy_ratio` is 3.0885465993241605. Evidence: the pinned CSV (`work/i.py` listing).
- All 400 receipts:
  - have cell `cellprob_threshold` −6 and anisotropy 3.09 in `eval_calls`. Evidence: `work/s.py` assertions.
  - share the parameter tuple (`expand_cells`, `cell_by_nuclei`, keep_unmatched true, merge false, −6, 3.09, ds 2, z 2, xy 0, nuclei −3, TRT true, bf16 False). Evidence: `work/w.py`.
  - carry a `boundary_expansion` audit. Evidence: `work/w.py`.
- The receipt's nuclei/cell kwargs (niter 1000/0, min_size 200/2000, flow_threshold 0, smoothing [1,0,0]/[2,0,0], batch 32). Evidence: `work/s.py` for `FR/jobs/F3_cpdino_restored_15/runs/cpdino/F3-H-S14/a3.09_p-6_normal/result.json`.
- The worker applies niter 0 → 200 in `CachedModel`. Evidence: `FR/publication_caax_worker.py` L391.

## Published mask locations
- The 368 / 16 / 16 path classes. Evidence: `work/g.py` on `MC/source_masks.json`.
- The 80 F3 jobs of 5 records each. Evidence: `work/c.py` (`study.json` jobs).
- There are 80 `finished/F3_*` markers and 19 `D_F3_*` markers, and 16 `diagnostics/D_F3_L*` dirs. Evidence: `ls | grep -c`.
- The sha256 of all 350 prediction masks and the 50 reference masks equal `source_masks.json` (400 ok, 0 bad). Evidence: `work/m.py`.
- The L-S14 and L-S24 `validated_replacements` entries (reason, corrected/original receipts, scope "all_models_both_inputs_for_scene"). Evidence: `work/h.py` on `FR/study.json`.
- The ROI z-range and centroid explanation. Doc only: `FR/WORKSTATE.md` L159 and L239.
- `supervisor.json` reads failed [0, 1], and the failed GPU-1 claim. Evidence: `FR/supervisor.json` and `FR/provenance/failed_import_claim_F3_cpsam_restored_00.json`. The explanation is doc only: `FR/WORKSTATE.md` L7.

## Reference and annotations
- The published reference is restored cpdino `cell.tif` (CP −6) per scene, and its reference sha256 equals the prediction sha256. Evidence: `MC/source_masks.json`, `PF scripts/score_figure3_reference_options.py` L63, and `matched_reference.load_scores` L55.
- `ANNOTATE_FIGURE3.csv` has 27,535 rows and 0 non-empty reviewer fields. Evidence: `work/t.py`.
- The sheets were blank throughout the run. Doc only: `FR/WORKSTATE.md` L34, L128, L182, L206.
- The reference-review package is blank. Evidence: `PF data/matched_benchmark_repair_2026-09-21/reference_review_validation.json` (`annotations_still_blank: true`).
- The 50 historical `CAAX_gt_cpdino_*` refs are byte-identical to `CAAX_eval_25stacks_*/preprocessed/model_cpdino/eval_masks`. Evidence: `work/m.py` (50/50).
- The historical eval commands used `--anisotropy 1`. Evidence: `/mnt/f/CAAX_FineTuning/training/training/CAAX_eval_25stacks_{high,low}/eval_command.txt`.
- The historical CP 0 is reconstructed, not logged. Doc only: `PF docs/figure3-cp-provenance-2026-09-23.md`.

## Regeneration and main
- The regen covered only F3-H-S14 and F3-L-S03, cpdino/restored. The file sha256 values equal the published `cell`, `cell_before_harmonization`, `nuclei` and `nuclei_before_harmonization` for main_b223645cc, main_b223645cc_r2 and pubcode_ef0a2c2b3. Evidence: `work/k.py` (sha256 of the `FR/jobs/F3_cpdino_restored_{15,25}/…` files against `regen_test/runs/fig3/*/*/result.json`) and `regen_test/cmp/fig3/*/*__vs_published.json`.
- "Only cpdino with restored input was run". Evidence: `regen_test/REPORT.md` (last section).
- The wrappers were none (main) and cached (pubcode). Evidence: the regen `result.json` `wrapper` field.
- The regen used pinned CSV sha256 `9624be68…`, which differs from the current `1a0350b1…`. Evidence: `work/k.py`.
- `seg_tile_grid` and `seg_tile_grid_halo` were first added in 50cc06109 (#806, 2026-10-07), after b223645cc. Evidence: `git log origin/main -S seg_tile_grid_halo` / `-S '"seg_tile_grid"'` and `git grep -c seg_tile_grid b223645cc -- bfs2` (no hits).
- b223645cc is an ancestor of origin/main. Evidence: `git merge-base --is-ancestor`.
- expand_cells first appears on main in 740fc74c7 (#796, 2026-10-05). Evidence: `git log origin/main -S expand_cells` in the BFS worktree.
- `BoundaryMode` includes `expand_cells` at d41ef7154. Evidence: `git grep expand_cells d41ef7154 -- bfs2/types/requests.py`.
- ef0a2c2 is not an ancestor of origin/main. On 2026-10-16 it was also absent from this BFS repo, and only the local `feat/cell-fragment-harmonization` branch in `/mnt/c/dev/BFS_gui_workstation_handoff/BFS` contained it. Evidence then: `git cat-file -t` (missing) and `git -C …handoff/BFS branch -a --contains ef0a2c2`. **Superseded on 2026-10-27:** it is now the head of the public branch `archive/fig2-4-ef0a2c2b`, and this repo has it as `origin/archive/fig2-4-ef0a2c2b` → `../fig2_h2b/verification/ef0a2c2_public.sh`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`.
- The engine plan sha256 values per model/role, and the regen engine copies, which match the published cpdino ones. Evidence: sha256 of `FR/engines/**/*.plan` and `regen_test/engines/SHA256SUMS.txt`.
- Guiding nuclei differ across model arms (H-S00 and H-S03 restored: cpsam = cpdino; cpsam_v2 differs by 32 and 104 foreground voxels; cpdino-vitb by 2296 and 5664). Evidence: `work/u.py` (bfs2 env tifffile) and the sha256 of `nuclei.tif` across 4 models.

## Runtime
- 400 cases: 18.52 h in total, median 124.4 s, max 824 s, plus per-group medians. Evidence: `work/s.py` (`seconds` in result.json).
- The rescoring took 2,703 scene-seconds, with wall time 11:38–11:44 on 2026-09-23. Evidence: `work/v.py`.

## PR #8 head and the montage/S4 extension (2026-10-27)

Abbreviations for this section:

- `FG` = a bfs-paper-figures checkout holding PR #8 head `958e372ae92762d2ba15a16d0a063737fad42f5e`
  (branch `docs/manuscript-review-sync`, confirmed with `gh api repos/derekthirstrup/bfs-paper-figures/pulls/8`).
- `PUB` = the committed `figures/` at that head.
- `v/` = this folder's `verification/`.

All checks ran on DT100426 in WSL, CPU only (`CUDA_VISIBLE_DEVICES=""`), with F: and D: read-only. In recorded outputs, the local path of the figure checkout used is replaced by `<FIGREPO>`; nothing else in an output file was edited. The published files compared against were a read-only copy of the same PR #8 head.

Folder map (`v/`):

| Folder | Contents |
|---|---|
| `work/` | the 2026-10-16 check scripts (unchanged) |
| `rerun_2026-10-27/` | `run_work_checks.sh` (builds the workspace from `FG`) and its outputs |
| `tier1/` | `build.sh`, `svg_canon.py`, `raster_compare.py`, `fonts.sh` and their outputs; the two figure-repo verification scripts' outputs; the panel-D crop |
| `sections/` | `reextract.py` (archive → committed npz), `npz_determinism.py` |
| `rescore/` | `rescore.py` (2 scenes), `export_tables.py` (all 7 tables) |
| `release/` | `manifest_coverage.py` |
| `pr8/` | `compare_heads.sh` (PR #8 head against `1ad05aa78`; moved to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/pr8/`) |

### Original checks re-run at PR #8 head
- Every `work/` script still exits 0 against the PR #8 data. Evidence: `v/rerun_2026-10-27/run_work_checks.out`, outputs in `v/rerun_2026-10-27/out/`. A second run differs only in Python set/dict print order and elapsed seconds (compared with `diff`).
- 400/400 published masks equal `source_masks.json`, and 50/50 historical references equal the `CAAX_eval_25stacks_*` eval masks. Evidence: `out/m.out`.
- The means, IoU-0.75/0.9 values, reference totals and minimum bin n in "Expected outputs" are unchanged. Evidence: `out/q.out`.
- The INDEX `source_sha256` LF convention still holds for all 16 fig3 entries. INDEX now also holds 20 fig4 entries, which follow the same convention. Evidence: `out/x.out`, `out/e.out`.
- Pinned-vs-case CSV diffs, receipt parameters, `boundary_expansion` audits, timings, the regen hashes, the ef0a2c2 checkout state and the blank annotation sheet are all unchanged. Evidence: `out/f.out`, `i.out`, `w.out`, `s.out`, `k.out`, `b.out`, `l.out`, `t.out`.

### What changed in the figure repository
- `1ad05aa78` is an ancestor of `958e372ae`. Every Figure 3 table, `source_masks.json`, `{high,low}_sections.npz` and `metadata.json` has the same sha256 at both. Evidence: `v/pr8/compare_heads.out`, "data, scripts and lock".
- The scorer, stager and section stager scripts are unchanged: `score_figure3_reference_options.py` `a19e48e4…`, `score_matched_benchmark.py` `6a028f7e…`, `stage_figure3_reference_options.py` `6b1d789f…`, `stage_figure3_orthogonal.py` `d2280d30…`. `stage_alternative_model_sections.py` and the six alternative-model npz files are new. Evidence: same.
- `figure_3.pdf` went from `057b9a70…` to `b1aa692f…` at provenance v21 (`9e99b9a`, 2026-10-22). The montage has been `2cd573c3…` since v4, and S4 has been `23a0d2bb…` since v21 (`a80b51d`). Evidence: `compare_heads.out`, "provenance history".
- The v21 code change is `CNR_LIMITS[3] = {"high": (0, 8), "low": (0, 7)}`, which replaced a shared `(0, 8)`. Evidence: `compare_heads.out`, "rendering code changes".
- The v18→v22 pixel changes are confined to x 97.4–169.2 mm, y 147.7–203.5 mm, the low-irradiance panel D. A visual crop shows the axis ending at 8 (v18, top) and at 7 (v22, bottom) over the same curves. Evidence: `v/tier1/figure3_v18_vs_v22_and_rebuild_raster.out`, `v/tier1/fig3_panelD_v18_top_v22_bottom.png`.
- S4 history: the old S4 was "Reference-free inter-model agreement…"; at `9e99b9a` it had `MODELS = ("cpsam_v2", "cpdino", "cpdino-vitb")`, and from `a80b51d` it has four models starting with `cpsam`. Evidence: `compare_heads.out`.
- The latest provenance input prefixes equal the committed files: 6, 4 and 11 inputs, 0 mismatches. Evidence: `compare_heads.out`.
- `BUILD.json` values are git blob SHA-1 (`git hash-object`). Evidence: `compare_heads.out`.
- The provenance `bfs` field is `2.32.0` at `458e2bfe`, and none of the three renderers imports `bfs2`. Evidence: `compare_heads.out`, and `grep -rn "import bfs2\|from bfs2" FG/src/bfs_figures/library/visualize/{matched_reference,cell_orthogonal,nuclear_orthogonal,alternative_model_montages}.py FG/src/bfs_figures/library/related_supplements.py`, which finds nothing.

### Tier 1 rebuild
- Plain `uv sync --frozen` then `bfs-figures figure-3` fails with `ModuleNotFoundError: No module named 'skimage'` (from `nuclear_orthogonal.py` line 16), and the montage and S4 fail the same way. Evidence: `v/tier1/no_images_extra.out`.
- After `uv sync --frozen --extra images`, every published PDF and AI file is reproduced byte for byte: `figure_3`, `figure_3_montage`, `supp_figure_4` and pages 1–4. Evidence: `v/tier1/build.out`, the `build.sh` run.
- Every page is pixel-identical at 100 dpi. Evidence: `figure3_v18_vs_v22_and_rebuild_raster.out`, second half.
- The six published SVGs differ in bytes only in `<dc:date>` and the random element ids. They are identical after `svg_canon.py` (456, 297, 297, 297, 297 and 297 ids). Evidence: `build.out`.
- Environment: uv 0.12.1 (`uv --version`), Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, plus the pandas, scipy, scikit-image, tifffile and pypdf versions in the README (`python -c` import of each in `FG/.venv`). `uv.lock` is `fa624b00…`, against the recorded `33724792…`. Evidence: `build.out` header, `compare_heads.out`.
- The four Arial files in `/mnt/c/Windows/Fonts` hash to the values recorded in `docs/figure2-3-submission-verification.json`. The style resolves to Arial, and the PDFs embed only ArialMT and Arial-BoldMT. Evidence: `v/tier1/fonts.out`, `compare_heads.out`.
- `verify_submission_defaults.py` fails at PR #8 head with `AssertionError: ('figure-2', 'review bytes differ')`. Its targets are the 2026-09-23 review pages `d76b2254…` and `1ee04b60…`. Evidence: `v/tier1/verify_submission_defaults.out`, `compare_heads.out`.
- The committed `docs/crm-reproduction-verification.json` records commit `f7ddab32` with Figure 3 baseline `057b9a70…`. Evidence: `compare_heads.out`.
- `verify_crm_reproduction.py --figures figure_3` (isolated tree, only the provenance inputs, F:/D: reads blocked by an audit hook) passes. The script writes its own temporary build tree, whose path is replaced by `<isolated temp dir of the script>` in the recorded output; the same applies to `verify_submission_defaults.out`. The rebuilt `b1aa692f…` equals the baseline, it is pixel-identical at 144 dpi, and there are 0 artwork-check errors. Evidence: `v/tier1/verify_crm_reproduction_figure_3.out` and `.json`; the report was written outside the checkout with `--report`, and its default path would overwrite the committed `docs/crm-reproduction-verification.json` (`--report` default in the script).
- Build times: figure-3 35/57/63 s, montage 38/55/90 s, S4 228/212/153 s over the three runs. Evidence: the first manual run (`time` of each command), and the `built in` lines of the two `build.sh` runs (`v/tier1/build.out` keeps the second).

### Tier 2: sections, scores and tables
- **Sections: 72/72 checks pass (64 content checks plus 8 npz byte checks), 270 s.** Covered: the study hash; every image and mask hash in `metadata.json` and `alternative_models.json`; eligible-label lists; crops; section specs; display limits; every array in all 8 npz files; and the bytes of each npz re-serialised with `np.savez_compressed`. numpy stamps zip entries 1980-01-01, so the bytes are deterministic, tested by `v/sections/npz_determinism.py` (same array saved twice 2 s apart: equal bytes, `date_time` (1980, 1, 1, 0, 0, 0); `npz_determinism.out`). Evidence: `v/sections/reextract.out`.
- The S4 page order, the page size (174 × 151 mm), the montage size (254 × 220 mm), the four depths and the cpdino-page captions are as stated. Evidence: `alternative_model_montages.render`, `matched_reference.render_cell_montage`, `cell_orthogonal.image_panel` (`selected = range(4)` / `(0, 3)`), and the page sizes in the raster output.
- The section-selection rules (historical-GT footprint crop, 25%/47% target, 5 µm window margins, 1/99.7 percentiles, `keep_ids` before slicing). Evidence: `FG/scripts/stage_figure3_orthogonal.py` `source_and_labels` / `select` / `main`.
- `metadata.json` `scoring_reference` reads "Fixed historical fine-tuned cpdino; unchanged" for both powers, and its `comparison` source is `CAAX_gt_cpdino_{high,low}`. Evidence: `compare_heads.out`.
- **Rescoring.** F3-H-S00 and F3-L-S14 give `stack_scores.csv` and `ap.csv` byte-identical to the archive, and `objects.csv.gz` identical after decompression. The reference CNR table was recomputed (`<out>/analysis/reference/<scene>` created fresh). Evidence: `v/rescore/rescore.out`.
- **Table export.** All 7 tables re-exported from the 50 archived scene folders are identical to `FG`'s committed tables. Evidence: `v/rescore/export.out`.
- **Release tags.** All 24 drawn source files are in `release/manifests/files.csv` with a recorded sha256 equal to the staging hash. The per-figure tags are missing for 6 (`figure_3`), 6 (`figure_3_montage`) and 21 (`supp_figure_4`) drawn files. Of the 400 scored masks, 0/400 are listed in `by-figure/figure_3.csv`, `figure_3_montage.csv` or `supp_figure_4.csv`, and 400/400 in `figure_3_matched_review.csv`. Evidence: `v/release/manifest_coverage.out`.
- The legend panel table says "shared 0–8 CNR range" (`figures/LEGENDS.md:117`, `figure_3.py:9`), and the README install line says the images extra is "needed only by the workflows that read masks or intensity volumes" (`README.md:300`). Evidence: `compare_heads.out`.

## Run it yourself and the 2026-10-27 fixes
- The `--report` folder of `verify_crm_reproduction.py` must exist: the script ends with `args.report.write_text(…)` (line 110 at 958e372ae) and creates no parent folder for it (its only `mkdir`, line 61, is for copied inputs). The integrator's first attempt crashed there after the build → `../verification_all/SUMMARY.md`, row `fig3_3`.
- Every pinned file equals its source, 13/13: the 8 segmentation pins byte for byte with `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/`, the 3 preprocessing pins byte for byte (CRLF) with their project snapshots, the 2 file lists after CRLF→LF → `verification/run_it_yourself/check.sh`, `check.out`. `segmentation/INDEX_fig3.json` holds the 8 matching entries of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/INDEX.json` (sha256 `3d1b6caf…`), written with `json.dump`. The CRLF pins are stored byte-exact → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/gitattributes_check.out`.
- The F3-L list's crop boxes reproduce the shapes of all four stage images of all 25 scenes; the F3-H list's crop columns are all empty, and its stage images have one shape per scene → `check.out` (crop section).
- All 25 rows of the F3-H list name `br_20251118_Nikon1.nd2`, and all 25 rows of the F3-L list `br_20251119_Nikon1.nd2`, with `tp` 1–1 and channels `0,1,3` on F3-H → a `csv.DictReader` read of both lists (2026-10-27). The F3-H runs cropped at 115% → `SETTINGS` line of `../fig4_ablation/verification/runs_2026-10-27/prep_runs_F3-H.out`.
- The worker gives raw H2B with raw CAAX, and denoised with denoised (`input_paths`, `F:\BFS_final_figures_20260921\publication_caax_worker.py` lines 148–153).
- The 8 pins carry `seg_skip_if_exists=true`, `seg_run_cyto=true`, and `Black Ref + Attenuation + Denoised` for both input sources → a `csv` read of the pins (2026-10-27).
- `bfs batch` takes `br_path`, `tp_start`, `tp_end`, `channels` and the crop columns from the file-list row → `per_row_columns` in `bfs2/cli.py` at `f30b1d277` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/gui_labels.out`). The GUI labels named in the section are listed in the same file.
- 37 `tune analyze` runs on main, 0 errors. The 19 whose list names an S3 URL (the F3-H list, and a copy of the F3-L list written by `nd2_s3.py`) read the ND2 metadata and report `[OK] No issues found`; the 18 against the `\\allen` F3-L list report only the INFO line for the unreachable file → `check.out`. The F3-L ND2 answers an HTTP HEAD at its FMS S3 URL (255,885,279,232 bytes) → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/nd2_s3.out`.
- Not done: no preprocessing or segmentation ran with these commands, and no output of main was compared with the published masks.

## Status on BFS main 1f79d49aa (2026-11-12)

Every check ran on the CPU in WSL on 2026-11-12, with `CUDA_VISIBLE_DEVICES=""` and `nice -n 19`. The figures repo
was read with `git show origin/<branch>:<path>` from a fetched clone and was never checked out. Each `.out` file in
`verification/main_1f79d49aa/` starts with its command.

- **Published files and their builds** (`985f7c95…`, `da069bc2…`, `f0efe371…` and the S4 pages; provenance v34, v19,
  v33). → `git show origin/main:figures/<file> | sha256sum`; `figures/provenance/{figure_3,figure_3_montage,supp_figure_4}.json`
  (last version); `git log -1 origin/main -- figures/<file>`.
- **#20 changed no data.** The code changes that reach these pages are the contour key and one legend line.
  → `git diff --stat 4955410 origin/main -- data/figure3_matched_review data/figure3_reference_options_2026-09-23`
  (empty); `git diff 4955410 origin/main -- src/bfs_figures/workflows/figures/figure_3.py`. On who calls the key:
  `git grep -n "shared_caption\|save_caption(" origin/main -- src`. S4's `alternative_model_montages` calls neither.
- **12 section sources, 12 S4 masks and 400 scored masks re-hash; the run of record's 21 staged files equal `data/`.**
  → `verification/main_1f79d49aa/figmain_hashes.sh` → `figmain_hashes.out`.
- **All 400 regenerated cases read this guide's pins, on `defadd9e6`, with only the ROI rows set.** →
  `pins_vs_republish.py` → `pins_vs_republish.out`.
- **The 8 pins' D: sources are gone; the other 5 pins equal their F: sources.** → `pin_sources.out`, from the Figure 2
  guide's `pin_sources.py`. That `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` is absent → `ls /mnt/d`. That the VAST archive index holds
  no `regen_test` or `paper_params` entry → `grep -c` on `/mnt/d/BFS_paper_2026_index_update_20261110/00_index/path_map.tsv`.
- **The pins through `bfs batch`'s migration on `1f79d49aa`** (registry rows, enumerated values, the #900 gate rows,
  the copies) → `check_pins.py` → `check_pins.out`, run from the clean `1f79d49aa` checkout with
  `/home/derekt/envs/bfs2-t114/bin/python -B`. It imports `bfs2.config`, never `bfs2.cli`.
- **Beaker chain against the run of record** (322/400 equal cell counts, max 3, 0 byte-identical) →
  `beaker_vs_republish.py` → `beaker_vs_republish.out`, from `result.json` only.
- **Beaker chain states** (two failed delivery checks, the assembly's exit 139) →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`, `regen_state.json`, `logs/fig3_rep_L_cpsam.log` (last
  line) and `post_work/fig2_4/logs/fig3_assembly.log` (last lines).
- **Commits since `df2b8ce56` and their reach.**
  - → `git log --oneline df2b8ce56..1f79d49aa -- bfs2/segmentation bfs2/preprocessing`; `git diff df2b8ce56 1f79d49aa --
    bfs2/segmentation/orchestrator.py` (`_trt_in_channels`, `single_plane_method_updates`, `_stitch_threshold_param`).
  - → `bfs2/segmentation/band_run3d.py::band_ram_budget` (anchored grid only) and `ooc_mode = memfix.enabled("ooc")`.
  - → `bfs2/preprocessing/z_attenuation.py` around `extent_authoritative` (the #900 gate).
  - → `git grep '^TRT_ENGINE_VERSION' <commit> -- bfs2/segmentation/trt_compile.py` at `defadd9e6`, `df2b8ce56` and
    `1f79d49aa`.
  - → `git log --oneline af631657c..1f79d49aa -- bfs2/segmentation` (empty); the v2.40.0 image's build commit is in
    the Beaker delivery's `RUN_INFO.json`.
- **The republish runner's params path and tree assert** → `tools/cases.jsonl` (field `params`) and
  `tools/republish_case.py` (`TREE_HEAD`, `tree_state`, `--cases`, `--out`) in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/`.
- **Discrepancy follow-up at `b9e05d5`.**
  - → `git show origin/main:src/bfs_figures/workflows/figures/figure_3.py` (panel table);
    `git log -S "0–7 (low)" origin/main` (`3590b76`).
  - → `git log -1 origin/main -- docs/crm-reproduction-verification.json`.
  - → `grep -c republish_v5` on `release/manifests/by-figure/{figure_3,figure_3_montage,supp_figure_4}.csv`.
  - → `metadata.json` `scoring_reference`.
- **The #29 stager** → `git show origin/feat/stage-all-figures:scripts/stage_fig3_from_run.py`; the byte-identical
  rebuild claim is commit `9251b00`'s message, not repeated here.

**Not run here (deferred):** the tier-1 builds at `b9e05d5`, `verification/run_it_yourself/check.sh` (`bfs tune
analyze`) on `1f79d49aa`, any GPU route, and the section re-extraction against figures main.
