# Figure 3 masks regenerated on BFS main: results

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/regen_main/fig3/` (for example `compare_all.py`, `compare_probes.py`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/`.

Area: Figure 3, the Figure 3E/F enlarged companion and Figure S4. All three draw on the same 400 published
`cell.tif` masks (4 cell models x raw/restored x 50 scenes). Work ran on 2026-10-27/28 on DT100426, on GPU 0
(`GPU-f59eb010-…`), except the republish validation on GPU 1. Outputs are in `D:\BFS_repro_main_20261027\fig3\`
(diagnosis) and `D:\BFS_repro_main_20261027\republish\` (republish), and these report files are in this folder.

**Status:** final for the diagnosis (2026-10-27, 21:30 PDT). **This folder does not hold the regenerated Figure 3 data.** The full regeneration of all 400 masks is the **republish run** (see "Republish run" below): main plus BFS PR #857 with `seg_roi_extend_dim_edges=False`, 400 jobs in `D:\BFS_repro_main_20261027\republish\jobs\fig3.jobs`, outputs in `D:\BFS_repro_main_20261027\republish\fig3\<case_id>\`, assembled by `D:\BFS_repro_main_20261027\republish\fig3\assemble.sh`. The `main_trt11` arm below is a diagnostic sample: 29 of 400 cases, stopped at 20:48 when the GPUs went to Figure 6, and it still has #825's ROI growth.

## Answer

1. **Main cannot reproduce the published Figure 3 masks bit for bit, for two separate reasons.**
2. **Code (36 of 100 scene/input pairs, 144 of 400 masks): #825 (`117f1e9c0`) grows the automatic ROI.**
   - The commit is *fix(segmentation): … keep dim tissue edges in the ROI*. It added
     `roi_detection._extend_bounds_for_dim_edges`, which `detect_roi_smart` always runs. Before BFS PR #857 no parameter
     turned it off; #857 adds `seg_roi_extend_dim_edges` (default `True`).
   - On the published Figure 3 inputs it grows the box for 36 of the 96 scene/input pairs that use the automatic ROI.
     That gives each of the 4 models a different network input region for those pairs, so all 144 of their masks change.
   - The commit message says this was intended and that it was replayed over the Figure 2/3 stacks ("mean ROI volume
     +3.4%"). It is an intended behaviour change. For the paper it was a reproducibility regression, because until
     #857 no setting restored the old box.
   - Proven on the published platform with the original engines, for F3-H-S00 restored cpdino (a Figure 3E/F
     reference mask):

     | Tree | Result |
     |---|---|
     | `020c13f90` (parent of #825) | byte-identical to the published mask |
     | `117f1e9c0` (#825) | differs from the published mask; byte-identical to main's output |
     | main `f30b1d277` | differs from the published mask |
     | main `f30b1d277` with only `_extend_bounds_for_dim_edges` disabled | byte-identical to the published mask |

   - The nuclei network input (sha256) was probed on main for all 100 scene/input pairs (the 4 published model arms
     always agree on it). It equals the published input for 64 pairs and differs for exactly the 36 that a CPU replay
     of the dim-edge growth predicts; there are 0 exceptions. With the growth disabled (`probe_main_nodim`: `--no-dim-edge-extension`, the identity patch that #857's `seg_roi_extend_dim_edges=False` now provides as a setting), all 36 of those inputs equal the published ones again (`probe_compare.csv` in this folder: 60 + 4 no-ROI pairs equal on main, 36 differ, 36/36 equal without the growth).
3. **Environment (all 400 masks): main requires TensorRT 11.1 and torch 2.14.1 (#804, `6dd9432d0`), and TensorRT 11
   cannot load the published TensorRT 10 plans.** Main therefore builds new engines, and every mask differs slightly.
   - It is deterministic: two runs, and an in-process recompute, gave identical files.
   - Even eager PyTorch differs between the two platforms (torch 2.12.1/Windows vs 2.14.1/Linux), by 48 cell and
     616 nuclear foreground voxels on F3-H-S14.
   - #804 is an intended dependency upgrade.
4. **Apart from those two causes, main's code reproduces the publication exactly.** On the published platform
   (Windows venv `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`: torch 2.12.1, TensorRT 10.16.1.11, cellpose 4.2.1.1) with the
   original `.plan` engines, main gave byte-identical files (all 4 mask files each) on all 5 cases where the ROI does
   not change or the patch is applied:
   - F3-H-S14 cpdino restored
   - F3-H-S00 cpsam raw (Figure 3E/F)
   - F3-L-S03 cpsam_v2 restored
   - F3-L-S14 cpdino-vitb raw (a no-ROI replacement)
   - F3-H-S00 cpdino restored, with the dim-edge growth disabled
5. **`seg_boundary_mode=expand_cells` runs on main.** `BOUNDARY_MODES` includes it, `run_segmentation` validates it with
   `as_literal`, and a typo raises `ValueError` instead of silently running "none" (#796, `740fc74c7`).
   `expand_cells_to_nuclei` has the same source in `ef0a2c2` and main. Every regenerated receipt carries its audit, and
   the log line `Cell boundary expansion: {…}`.

6. **Main + #857 with `seg_roi_extend_dim_edges=False` restores cause 1 completely.** The published ROI and network
   inputs come back exactly; the republish validation case (F3-H-S00 cpsam restored, a pair #825 changes) got the
   published box and eval inputs with no patching. What remains is cause 2 (TensorRT 11 engines), which is
   deterministic. The full regeneration is the republish run (400 jobs, "Republish run" below).

## Effect on the Figure 3 scores (diagnostic sample, superseded by the republish run)

Three scenes with all 8 `main_trt11` masks (F3-H-S00, F3-H-S14, F3-L-S00) were rescored with the figures
repository's own scorer (`score_regen.py`; the regenerated restored-cpdino mask is the reference, as published).
These numbers mix both causes: the ROI of F3-H-S00 restored and of both F3-L-S00 inputs grew under #825. They
only show the size of the change; the republish run replaces them.

| power | model | input | scenes | AP@0.5 published -> main (mean) | max abs delta | recall@0.5 published -> main | mean best IoU published -> main | references published -> main |
|---|---|---|---|---|---|---|---|---|
| high | cpdino | raw | 2 | 0.903321 -> 0.905664 | 0.0047 | 0.951741 -> 0.951741 | 0.849085 -> 0.848377 | 485 -> 485 |
| high | cpdino | restored | 2 | 1.000000 -> 1.000000 | 0.0000 | 1.000000 -> 1.000000 | 1.000000 -> 1.000000 | 485 -> 485 |
| high | cpdino-vitb | raw | 2 | 0.887854 -> 0.876789 | 0.0193 | 0.945664 -> 0.939982 | 0.835538 -> 0.831859 | 485 -> 485 |
| high | cpdino-vitb | restored | 2 | 0.963260 -> 0.969000 | 0.0061 | 0.988241 -> 0.988241 | 0.928546 -> 0.935753 | 485 -> 485 |
| high | cpsam | raw | 2 | 0.889059 -> 0.881839 | 0.0114 | 0.947678 -> 0.937537 | 0.850461 -> 0.841530 | 485 -> 485 |
| high | cpsam | restored | 2 | 0.970501 -> 0.974773 | 0.0054 | 0.986623 -> 0.986623 | 0.922567 -> 0.933986 | 485 -> 485 |
| high | cpsam_v2 | raw | 2 | 0.896701 -> 0.896721 | 0.0144 | 0.951741 -> 0.948900 | 0.853652 -> 0.849490 | 485 -> 485 |
| high | cpsam_v2 | restored | 2 | 0.976401 -> 0.986363 | 0.0168 | 0.989859 -> 0.995541 | 0.913353 -> 0.940203 | 485 -> 485 |
| low | cpdino | raw | 1 | 0.909516 -> 0.918239 | 0.0087 | 0.949511 -> 0.952692 | 0.765913 -> 0.765561 | 614 -> 613 |
| low | cpdino | restored | 1 | 1.000000 -> 1.000000 | 0.0000 | 1.000000 -> 1.000000 | 1.000000 -> 1.000000 | 614 -> 613 |
| low | cpdino-vitb | raw | 1 | 0.889231 -> 0.876923 | 0.0123 | 0.941368 -> 0.929853 | 0.747959 -> 0.738575 | 614 -> 613 |
| low | cpdino-vitb | restored | 1 | 0.974235 -> 0.980645 | 0.0064 | 0.985342 -> 0.991843 | 0.922407 -> 0.936070 | 614 -> 613 |
| low | cpsam | raw | 1 | 0.898596 -> 0.895476 | 0.0031 | 0.938111 -> 0.936378 | 0.766091 -> 0.747200 | 614 -> 613 |
| low | cpsam | restored | 1 | 0.980614 -> 0.974235 | 0.0064 | 0.988599 -> 0.986949 | 0.928229 -> 0.934801 | 614 -> 613 |
| low | cpsam_v2 | raw | 1 | 0.880551 -> 0.886646 | 0.0061 | 0.936482 -> 0.931485 | 0.775380 -> 0.757678 | 614 -> 613 |
| low | cpsam_v2 | restored | 1 | 0.974194 -> 0.977383 | 0.0032 | 0.983713 -> 0.986949 | 0.911402 -> 0.934732 | 614 -> 613 |

Per-case values: `score_delta_main_trt11.csv`. The largest single-scene AP@0.5 change is 0.019 (F3-H-S14
cpdino-vitb raw). F3-L-S00 lost one eligible reference cell (614 -> 613), so its denominators moved too.

## What ran

| Arm (folder under `D:\BFS_repro_main_20261027\fig3\`) | Code | Platform / engines | Cases |
|---|---|---|---|
| `main_trt11` | main `f30b1d277` (`/home/derekt/bfs_wt/main_repro`) | WSL, conda `bfs2-trt11` (torch 2.14.1+cu132, TensorRT 11.1.0.106, cellpose 4.2.1.1, numpy 2.5.4); engines **built by main** on 2026-10-27, then loaded | 29 of 400: all 8 arms of F3-H-S00, F3-H-S14 and F3-L-S00, and 5 arms of F3-L-S03 (16:35-20:48; the queue was stopped when the GPUs went to Figure 6) |
| `main_trt11_r2` | same | same, engines loaded | F3-H-S14 cpdino restored (determinism) |
| `main_win_orig` | main `f30b1d277` | Windows venv `BFS2_2.34.0_3.13` (torch 2.12.1+cu132, TensorRT 10.16.1.11), **original published plans** loaded unchanged | 5 cases (above) |
| `bisect_020c13f90`, `bisect_117f1e9c0` | parent of #825, #825 (detached worktrees) | as `main_win_orig` | F3-H-S00 cpdino restored |
| `main_win_orig_nodim` | main, with `_extend_bounds_for_dim_edges` replaced by the identity (`--no-dim-edge-extension`, test only) | as `main_win_orig` | F3-H-S00 cpdino restored |
| `eager_wsl`, `eager_win` | main | each platform, PyTorch eager (no TensorRT) | F3-H-S14 cpdino restored |
| `probe_main`, `probe_main_nodim` | main (with/without the dim-edge growth) | WSL, no inference: the harness stops at the first Cellpose eval and records its input | 100 / 36 scene-input pairs |

**Runner.** `regen_main_fig3.py` (this folder) is the guide's regen harness, `regen_test/tools/regen.py`, extended. That
harness mirrors the publication worker `F:\BFS_final_figures_20260921\publication_caax_worker.py`. They share:

- the inputs: restored = `h2b_denoised`/`caax_denoised`; raw = `raw_image` C0 and its C1 sibling, passed as
  `nuclei_input_override`/`cyto_input_override`;
- the parameters: the pinned `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/F3_<model>_<input>_cellpose.csv`, plus
  `seg_roi_enable=false` for F3-L-S14/L-S24, with the GPU index and `project_root` replaced;
- pre-loaded `CellposeModel(pretrained_model=…)` with `compile_model_trt`, refusing a non-TRT fallback;
- `--wrapper cached`, the publication's `CachedModel` network/dynamics split;
- the harmonisation capture and the publication's zstd writer;
- `bfs2.__file__` asserted to be inside the tree under test.

Additions, each recorded in every `result.json`:

- several cases per process;
- `--engine-mode build|original|eager`, recording whether each plan was **built** or **loaded**;
- a wait for 16 GB free on the GPU before each case;
- `--share-nuclei`, used for `main_trt11` only. The guiding-nuclei result is reused across the 4 arms of a
  scene/input only when the eval input sha256 and kwargs are equal, and Cellpose's in-place input normalisation is
  replayed. One reuse was recomputed and was bit-identical. The publication instead built one nuclear engine per arm.
- `--probe` (input only) and `--no-dim-edge-extension` (test patch).

One Cellpose API difference had to be absorbed: main's `eval_3d_flows` now passes `compute_masks=` to `model.eval`, which
the publication's wrapper did not expect. With `seg_memfix` empty (main's default and the pinned CSVs) it is always
`True`, so the split is the same.

**Engines.**

- **Built by main** (TensorRT 11, strongly typed fp16 export, `TRT_ENGINE_VERSION` 4, a timing cache saved beside each
  plan by #834): `D:\BFS_repro_main_20261027\fig3\engines\main_trt11\trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120\`.
  - There is one guiding-nuclei engine, `H2B_3D_compare_cpdino_c1_b32_384x384_fp16_v4.plan`, shared by every arm.
  - There are four cell engines. Plan sha256 values are in each `result.json` under `engines`.
  - The engines were built once (16:35–17:25) and only loaded afterwards. Engine kernels differ between builds unless
    the `.timing` file is replayed (#834). Keep that folder to rerun bit for bit on main.
- **Original** (TensorRT 10.16): copies of `F:\BFS_final_figures_20260921\engines\<model>_{nuclei,cell}\…\*.plan`,
  placed under the filename each tree expects. The sha256 values were checked equal to the source, and the plans were
  loaded, never rebuilt.

**Equivalent `bfs batch` command.** There is no exact equivalent:

- `bfs batch <params.csv> <dataset.csv> --stages segment` resolves its input from `seg_*_input_source` inside the
  project, so the raw arm cannot be expressed without copying `Raw_Crop` files under the folder that source names.
- It builds its own model pools, fitting the batch to the card (#843).
- It does not write `cell_before_harmonization`.

The nearest form, for the restored arm, is a new project holding a copy of the scene's
`BROffsetCorrected_AttenuationCorrected_Denoised_Crop` folder and the pinned CSV with `project_root` set to it. That was
**not run** here.

## Per-stack comparison (main_trt11 vs published)

Per-case CSVs are in `cmp/main_trt11/per_stack/<case>.csv`, one row per mask file, and all cases are in
`cmp/main_trt11/all.csv`. A copy is in this folder.

Columns:

- **identical:** voxel arrays equal.
- **labels differing:** published objects whose exact voxel set is not reproduced.
- **IoU of changed objects:** IoU of the one-to-one (Hungarian, IoU ≥ 0.5) partner, or 0 for no partner.
- **eval inputs equal:** whether the nuclei and cell Cellpose inputs have the sha256 recorded in the published receipt.

Cell masks (`cell.tif`, the scored masks):

| power | model | input | stacks | identical | eval inputs equal (nuc/cell) | fg voxels differing (sum / % of published fg) | published labels not reproduced exactly | mean IoU of changed | min IoU of changed | changed IoU<0.9 | unmatched pub/regen | splits/merges |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high | cpdino | raw | 2 | 0 | 2/2 | 18,744 / 0.0199% | 548 of 552 | 0.9964 | 0.0000 | 2 | 1/0 | 0/0 |
| high | cpdino | restored | 2 | 0 | 1/1 | 436,984 / 0.4440% | 560 of 562 | 0.9832 | 0.6134 | 3 | 0/1 | 0/0 |
| high | cpdino-vitb | raw | 2 | 0 | 2/2 | 1,076,224 / 1.1361% | 555 of 555 | 0.9564 | 0.0000 | 25 | 6/7 | 1/0 |
| high | cpdino-vitb | restored | 2 | 0 | 1/1 | 753,104 / 0.7580% | 570 of 570 | 0.9573 | 0.0000 | 29 | 5/2 | 0/0 |
| high | cpsam | raw | 2 | 0 | 2/2 | 3,076,928 / 3.1863% | 557 of 558 | 0.9419 | 0.0000 | 83 | 10/3 | 0/1 |
| high | cpsam | restored | 2 | 0 | 1/1 | 1,584,912 / 1.5779% | 564 of 566 | 0.9616 | 0.0000 | 27 | 4/3 | 0/0 |
| high | cpsam_v2 | raw | 2 | 0 | 2/2 | 4,039,736 / 4.1003% | 556 of 559 | 0.9337 | 0.0000 | 106 | 8/2 | 0/0 |
| high | cpsam_v2 | restored | 2 | 0 | 1/1 | 2,975,264 / 2.9108% | 565 of 566 | 0.9546 | 0.0000 | 75 | 1/2 | 0/0 |
| low | cpdino | raw | 2 | 0 | 1/1 | 1,115,712 / 0.5252% | 1,319 of 1,319 | 0.9809 | 0.0000 | 29 | 6/4 | 1/0 |
| low | cpdino | restored | 2 | 0 | 1/1 | 705,564 / 0.2995% | 1,348 of 1,349 | 0.9851 | 0.0000 | 14 | 3/0 | 0/0 |
| low | cpdino-vitb | raw | 1 | 0 | 0/0 | 1,619,932 / 1.5253% | 674 of 674 | 0.9338 | 0.0000 | 51 | 14/6 | 3/1 |
| low | cpdino-vitb | restored | 2 | 0 | 1/1 | 2,250,016 / 0.9413% | 1,351 of 1,351 | 0.9620 | 0.0000 | 44 | 6/9 | 0/0 |
| low | cpsam | raw | 1 | 0 | 0/0 | 7,128,596 / 6.3665% | 669 of 669 | 0.8948 | 0.0000 | 226 | 10/5 | 1/0 |
| low | cpsam | restored | 2 | 0 | 1/1 | 3,357,512 / 1.4009% | 1,350 of 1,352 | 0.9719 | 0.0000 | 44 | 2/2 | 0/0 |
| low | cpsam_v2 | raw | 1 | 0 | 0/0 | 10,082,480 / 8.6436% | 678 of 678 | 0.8609 | 0.0000 | 288 | 24/9 | 1/2 |
| low | cpsam_v2 | restored | 2 | 0 | 1/1 | 7,141,844 / 2.9332% | 1,346 of 1,348 | 0.9535 | 0.0000 | 160 | 6/3 | 0/0 |
| all | all | all | 29 | 0 | 17/17 | 47,363,552 / 2.0688% | 13,210 of 13,228 | 0.9559 | 0.0000 | 1206 | 106/58 | 7/4 |

The nuclei and cell eval inputs equal the published ones for 17 of 29 cases; the other 12 are exactly the cases whose ROI #825 grows. No regenerated mask is byte-identical to its published mask (TensorRT 11 engines, cause 2).

Split by whether #825 changes the ROI (`predict_roi.csv`):

| ROI under #825 | cases | eval inputs equal | fg voxels differing (% of published fg) | published labels not reproduced exactly | changed objects with IoU < 0.9 |
|---|---|---|---|---|---|
| unchanged (engine only) | 17 | 17 | 15,993,776 (1.395%) | 6,532 of 6,550 | 356 |
| grown | 12 | 0 | 31,369,776 (2.745%) | 6,678 of 6,678 | 850 |

Engine-only differences are much larger for the two SAM ViT-L models (cpsam, cpsam_v2: 1.6-8.6% of foreground
voxels) than for cpdino (0.02-1.0%), consistent with the published TensorRT 10 FP16 cpsam engines being
numerically off (the guide's TensorRT notes: an all-fp16 cpsam graph flips the cellprob sign on ~3.5% of pixels).

## Republish run (the full regeneration)

**This is where the republished Figure 3 data comes from.** Nothing above is staged.

- **Code.** `/home/derekt/bfs_wt/roi-optout` at `b93568b15` (BFS PR #857 on main `f30b1d277`), conda `bfs2-trt11`
  (torch 2.14.1+cu132, TensorRT 11.1.0.106, cellpose 4.2.1.1, numpy 2.5.4). Every case asserts that `bfs2.__file__`
  is in that tree, that HEAD is `b93568b15` and that `bfs2/` has no local changes, and records all three.
- **Entry point.** `D:\BFS_repro_main_20261027\republish\fig3\tools\republish_case.py`, derived from
  `regen_main_fig3.py` (this folder), which mirrors the publication worker. It calls
  `orchestrator.run_segmentation(..., nuclei_input_override=<H2B>, cyto_input_override=<CAAX>, nuclei_cp_model=...,
  cyto_cp_model=...)` with the publication's `CachedModel` network/dynamics split, harmonisation capture and zstd
  writer. Restored = `h2b_denoised`/`caax_denoised`; raw = `raw_image` C0 and its C1 sibling. One case per process.
- **Settings.** The pinned `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/F3_<model>_<input>_cellpose.csv`, unchanged,
  plus the case's `set` from `tools\cases.jsonl`: `seg_roi_extend_dim_edges=False` for all 400 cases, and
  `seg_roi_enable=false` for the 16 F3-L-S14/F3-L-S24 cases (the published validated replacements). The harness
  applies `set` with `params.update` right before `run_segmentation` (also replacing the GPU index with 0 of the
  scheduler's `CUDA_VISIBLE_DEVICES` and `project_root` with the case folder), asserts
  `get_param(params, "seg_roi_extend_dim_edges", True) is False`, and writes the full parameter set to
  `processing_parameters_used.csv` in the case folder.
- **Proof that the setting reaches the ROI detector.** The harness wraps `orchestrator.detect_roi_smart` (the name
  `run_segmentation` calls) and records the `extend_dim_edges` it receives and the box it returns. A case fails
  unless that is `False` and the box equals the box the published run logged (`predict_roi.csv`). On the validation
  case the log reads `ROI DETECTOR CALL extend_dim_edges=False -> (0, 121, 77, 465, 38, 422)`, the published box;
  #825 grows it to `(0, 153, 75, 497, 38, 422)` (x1.375). The nuclei network input is then `(121, 388, 384)` with the
  published sha256 `b409169f…`, the same input as the previous agents' `probe_main_nodim` probe.
- **Engines.** The 5 TensorRT 11 plans built by main on 2026-10-27 (`fig3\engines\main_trt11`, same model, batch 32,
  same tile sizes, same `TRT_ENGINE_VERSION` 4; #857 does not touch `trt_compile.py`) were copied, with their timing
  caches, to `D:\BFS_repro_main_20261027\republish\engines\<weights name>\trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120\`.
  Their sha256 values are pinned in `republish\fig3\engines.json`:

  | Role | Plan | sha256 |
  |---|---|---|
  | guiding nuclei (all arms) | `H2B_3D_compare_cpdino_c1_b32_384x384_fp16_v4.plan` | `e4e87121da25556639818a5ea1903520ced327065fdd2ef54859d0b94dbebf22` |
  | cpsam | `CAAX_cell_3D_compare_cpsam_c2_b32_256x256_fp16_v4.plan` | `5c658fb6f6a65be9cfd7ec901ad1030e94f49342acad92d9b6a7d0da88d14ff9` |
  | cpsam_v2 | `CAAX_cell_3D_compare_cpsam_v2_c2_b32_256x256_fp16_v4.plan` | `a8564d6af80e8bed3941e3bc0c32670be6a433642b8a5d61febb14835cd883b8` |
  | cpdino | `CAAX_cell_3D_compare_cpdino_c2_b32_384x384_fp16_v4.plan` | `bb8a499273e96110f080ecc39bfac1f3889cb41442951fe0108150deca6d27be` |
  | cpdino-vitb | `CAAX_cell_3D_compare_cpdino-vitb_c2_b32_384x384_fp16_v4.plan` | `2d503153063491dc7798473ab1b076dc06cd38f499e89d8e5879933003515172` |

  Every case checks the checkpoint sha256 against the plan's `weights.sha256`, checks the pinned plan sha256, loads
  it under a file lock, and fails if the plan was rebuilt or replaced or if the net is not a `TRTEngineModule`. No
  Figure 3 case builds an engine: the first case of each model loads the copied plan.
- **Per-case checks; `DONE` is written only if all pass.** The ROI check above; the nuclei and cell Cellpose eval
  inputs (sha256 and shape) and kwargs equal the published receipt's; the mask shape equals the record's. A finished
  case therefore differs from its published mask only by the TensorRT engine (cause 2).
- **Job list.** `D:\BFS_repro_main_20261027\republish\jobs\fig3.jobs`: 400 lines, one per published mask set, priority
  100-107 (CPSAM restored, CPSAM raw, the restored-cpdino reference, cpsam_v2 restored/raw, cpdino raw, cpdino-vitb
  restored/raw; S00 first within each). Estimates: 2,226 GPU-minutes in total (published per-case seconds x 1.25 +
  90 s for start-up and the two plan loads), 10 GB of GPU memory per job (measured ~7.4 GB).
- **Validation (one case, GPU 1, through its job command).** F3-H-S00 cpsam restored, 2026-10-27 20:59-21:08,
  on a GPU shared with Figure 6 (segmentation 444 s against 142 s published). Both engines loaded, not built. All
  checks passed. Compared with the published masks:

  | File | Objects (published / republished) | Foreground voxels differing | Objects not reproduced exactly | Mean / median IoU of those | IoU < 0.9 | Unmatched (pub / new) |
  |---|---|---|---|---|---|---|
  | `cell.tif` | 311 / 311 | 928,200 (1.66%) | 310 | 0.977 / 0.995 | 11 | 1 / 1 |
  | `nuclei.tif` | 302 / 302 | 4,344 (0.024%) | 234 | 0.998 / 0.9997 | 1 | 0 / 0 |

  Its scores against the published restored-cpdino reference (partial assembly): AP@0.5 0.9745 -> 0.9808, AP@0.9
  0.737 -> 0.873, AP@0.95 0.384 -> 0.527. The large change at strict IoU is consistent with the published TensorRT
  10 cpsam engine being numerically off. A second run gave byte-identical files (Nondeterminism above).
- **Assembly.** `D:\BFS_repro_main_20261027\republish\fig3\assemble.sh` (+ `tools\assemble.py`), CPU only, in the
  bfs-paper-figures environment at PR #8 head `958e372ae`. After all 400 cases are done it builds a stand-in study
  root of receipts that name the regenerated masks, rescores all 50 scenes with the repository's own
  `score_figure3_reference_options.score_scene` + `export()`, and stages `stage\figure3_reference_options_2026-09-23\matched_cpdino\`
  and `stage\figure3_matched_review\` (the repository's `stage_figure3_orthogonal.main` unchanged, plus the Figure 3
  half of `stage_alternative_model_sections.py`). It then runs the renderers' own loaders and asserts against the
  staged folder (read-only), and writes `change_report.csv`, `change_summary.md` and `republish_vs_main_trt11.csv`.
  - **Tested** with `--partial` (missing cases fall back to the published masks; outputs go to `*_partial_test`):
    221-384 s on 4 workers.
  - The 7 other F3-H-S00 cases, rescored fresh from their published masks, reproduced the published scores exactly.
    The only changed table rows are the regenerated case and the means and bins it enters.
  - All 11 renderer checks passed: `load_scores`, `verify_image_identity` and `load_model_views` for 4 models x 2
    powers.
  - The cross-check against `main_trt11` behaved as expected: the case differs, because #825 grows its ROI. After
    the full run, the 17 `main_trt11` cases whose ROI #825 leaves alone must come out byte-identical, which checks
    determinism across processes.

**What main + #857 with `seg_roi_extend_dim_edges=False` reproduces.**

- **The published ROI boxes and network inputs, exactly.** Across the 100 scene/input pairs (the probes), the
  growth was the only input difference. That was confirmed directly on the validation case: same box, same nuclei
  and cell eval inputs and kwargs.
- **On the published platform, byte-identical masks.** That is TensorRT 10.16 with the original plans.
  `main_win_orig_nodim` was byte-identical with the identical patch.
- **On main's own environment, masks that differ only by the TensorRT 11 engines.** The engine change moves every
  mask slightly and is deterministic. The republished Figure 3 is therefore a tolerance-equal reproduction. Its exact
  numbers are whatever `change_report.csv` reports after the full run.

## Root causes and proposed fixes

### 1. #825 `117f1e9c0` (2026-10-10): the dim-edge ROI growth (code; 36 scene/input pairs, 144 masks)

- **What changed.** `fix(segmentation): segment jobs survive leaving the page, use both GPUs for one file, and keep dim
  tissue edges in the ROI (#825)`. It added `roi_detection._extend_bounds_for_dim_edges`, which `detect_roi_smart` (and
  the out-of-core `ooc_roi.detect_roi`) apply to every box on a numpy volume. There is no parameter to skip it.
- **The commit message records the intent.** It says "detect_roi_smart … now grows each face of the finished box one
  plane at a time while the plane is still tissue against the background measured in the frame's corners". It also
  says "Replayed over the 100 Fig 2/3 reference stacks and 200 lattice timepoints: no stack loses any reference-mask
  coverage; mean ROI volume +3.4% (Fig)". The authors therefore knew that the Figure 2/3 ROIs would grow. The change
  is **intended**, but no switch was left to reproduce the published masks.
- **Which Figure 3 stacks.** The published ROI box of every scene/input is in `F:\BFS_final_figures_20260921\logs\F3_*.log`
  (`ROI detected: …`). `predict_roi.py` replays main's growth on main's own downsampled C0 input on the CPU
  (`predict_roi.csv`). Of the 96 pairs with the automatic ROI, 36 grow: 27 restored and 9 raw, 17 high and 19 low.
  - The growth is 0.1–83% of the box volume. F3-H-S15 restored grows most (x1.835) and F3-H-S00 restored by x1.375.
  - It hits **27 of the 50 restored cpdino reference masks**, so those scenes' scores move for all 8 predictions.
  - The 4 no-ROI pairs (F3-L-S14, F3-L-S24) are not affected.
- **Proof.**
  1. The nuclei Cellpose input on main (`--probe`, all 100 pairs) equals the published one exactly where the replay
     says the box does not grow (64/64), and differs where it does (36/36) (`probe_compare.csv`).
  2. With the growth disabled, all 36 changed inputs equal the published ones again.
  3. On the published platform with the original engines, F3-H-S00 restored cpdino gave these masks:
     - `020c13f90` (#825's parent): byte-identical to the published masks;
     - `117f1e9c0`: different from published, and byte-identical to main;
     - main with the growth disabled: byte-identical to the published masks.
- **Fix: BFS PR #857** (branch `fix/roi-dim-edge-opt-out`, head `b93568b15`, on main `f30b1d277`) adds the
  registered setting `seg_roi_extend_dim_edges` (default `True`, so main keeps #825's behaviour). `False` makes
  `roi_detection.detect_roi_smart` and `ooc_roi.detect_roi` return the box from before the growth; it is read in
  `orchestrator.run_segmentation` (in-RAM call, `orchestrator.py` ~3942) and in `_ooc_config` (out of core), and it is
  in `_default_params.py`, the packaged CSV and the Segment page.
  - Before #857 the patch was emulated here with `--no-dim-edge-extension` (the function replaced by the identity).
    That restored the published network input for 36/36 pairs, and byte-identical masks for F3-H-S00 restored on the
    published platform.
  - With #857 and `seg_roi_extend_dim_edges=False`, the republish validation case F3-H-S00 cpsam restored (a pair the
    growth changes, x1.375) got the published ROI box and the published nuclei and cell network inputs (sha256,
    shape, kwargs), with no patching (see "Republish run").
  - **Still open:** the 8 pinned `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/F3_*_cellpose.csv` do not carry the
    setting. The republish passes it as a per-case override (`set` in `cases.jsonl`). Pinning
    `seg_roi_extend_dim_edges,False` in those CSVs (and re-hashing `INDEX.json`) is left to the authors, so that a
    plain rerun of a pinned CSV on main reproduces the published box.

### 2. #804 `6dd9432d0` (2026-10-07): TensorRT 11.1 / torch 2.14.1 (environment; all 400 masks on main's own stack)

- **What changed.** `chore(deps): torch 2.14.1, torch-tensorrt 2.14, TensorRT 11.1, triton-windows 3.8 (#804)`. It
  "Ports the segmentation … TensorRT builders to TensorRT 11's strongly typed networks" and sets
  `TRT_ENGINE_VERSION = 4`. Under v4, cpsam fp16 engines are exported under autocast, and the placeholder ViT style
  is exported as zeros.
  - TensorRT 11 cannot deserialize the published TensorRT 10 plans. `_load_cached_engine` deletes such a plan and
    rebuilds, and the new filename (`…_v4.plan`) never matches the old one.
  - So on main's own stack every engine is rebuilt, with different kernels and a different precision layout from the
    published TensorRT 10 FP16-builder-flag plans.
- **Effect.** Every mask differs slightly, even where the network input is byte-identical. The per-stack numbers are in
  the tables above.
  - Example: F3-H-S14 cpdino restored, where the input is identical and the ROI is unchanged. 6,872 of 43.8 M
    foreground voxels differ (0.016%) and 251 of 253 objects change, with mean IoU 0.9992 and minimum 0.987. No object
    is lost or added.
  - Eager PyTorch (no TensorRT) on the two platforms already differs by 48 cell and 616 nuclear foreground voxels on
    that stack (torch 2.12.1/Windows vs 2.14.1/WSL). Each eager run is about as far from the published masks as main's
    TensorRT 11 run (7,728 / 7,696 vs 6,872 cell foreground voxels), because the published masks came from FP16
    TensorRT 10 engines.
- **Intended** (a dependency upgrade). It is not a regression in main's code. **Proposed handling:**
  1. For bit-exact Figure 3 masks, use the published platform. That is the Windows venv `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`
     (torch 2.12.1+cu132, TensorRT 10.16.1.11, cellpose 4.2.1.1, numpy 2.5.2), with copies of
     `F:\BFS_final_figures_20260921\engines\<model>_{nuclei,cell}` (and the z-smoothing study's engines for its 16
     masks). Main's code ran there unchanged and reproduced the published files byte for byte. Freeze that venv
     (`pip freeze` plus the wheel cache), because the guide notes it was never frozen.
  2. On main's own stack, accept tolerance-equal masks. Report the figure numbers rescored from them (below), and
     archive `D:\BFS_repro_main_20261027\fig3\engines\main_trt11\` (plans plus `.timing` caches). #834 replays the
     timing cache, so main can rebuild these exact engines and reproduce these masks bit for bit later.
  3. Optional: add the TensorRT version and plan sha256 to the pinned-CSV `INDEX.json`, so that "which engine" is
     part of the reproduction record.

## Nondeterminism

- **Same code + same engine is deterministic.** `main_trt11_r2` reran F3-H-S14 cpdino restored with the plans
  `main_trt11` had built (loaded, same sha256): all 4 mask files have identical voxel sha256.
- The `--share-nuclei` reuse was verified by recomputation: the first reuses were recomputed and were
  bit-identical to the previous arm's nuclei (`SHARED NUCLEI VERIFIED` in `logs/m11_main_trt11_all_scene_major.log`).
- On the published platform, main with the original TensorRT 10 plans gave byte-identical files on all 6 cases
  where the ROI does not change or the growth was disabled (`main_win_orig`, `main_win_orig_zs`,
  `main_win_orig_nodim`), so the published run itself was deterministic.
- Eager PyTorch is **not** the same across platforms (torch 2.12.1/Windows vs 2.14.1/WSL: 48 cell and 616
  nuclear foreground voxels on F3-H-S14), so bit-exactness needs the same engine, not only the same weights.
- **Republish path:** F3-H-S00 cpsam restored was run twice through the republish harness (main + #857, the setting
  False, the shared TensorRT 11 plans) on GPU 1: all 4 mask files are byte-identical between the two runs (file and
  voxel sha256), as are the eval inputs and the expand_cells audit.

## Coverage and how to finish

- **Diagnosis: complete.** Both causes are identified, bisected and proven (above). No further GPU work is
  needed for the diagnosis.
- **Regeneration: not done in this folder.** `main_trt11` covers 29/400 cases on main *with* #825's growth, so
  it is not the republished data and should not be staged.
- **The full regeneration is the republish run** below. To finish: the coordinator's scheduler runs
  `jobs/fig3.jobs` (400 lines), then `republish/fig3/assemble.sh` (CPU).

## Open questions for the authors

1. **The republished numbers will move by up to ~0.02 AP per scene** (engine-only, cause 2), more for the
   CPSAM models than for cpdino. Every Figure 3 number, the S4 masks and the 3E/F sections change slightly;
   `change_report.csv` lists them all. Accept, or keep the published masks with the published platform?
2. **One guiding-nuclei engine for all arms.** The publication built a separate nuclear engine per model job,
   and the cpsam_v2/cpdino-vitb nuclei differed from the cpsam/cpdino ones (guide). The republish uses one
   TensorRT 11 nuclear plan for all 400 cases, so all four arms of a scene/input get the same nuclei.
3. **The historical cpdinoGT masks are not regenerated.** They only choose the image-panel crop and the
   section cells (`stage_figure3_orthogonal.select`); they are fixed inputs and stay as published.
4. **F3-L-S14 / F3-L-S24 keep `seg_roi_enable=false`** (the published validated replacements).
5. Should `docs/current-manuscript-evidence.json` and the manuscript text be updated from the change report
   after the republish (it quotes the Figure 3 AP@0.5 means and the 7,150 / 12,030 reference counts)?

## Files

In this folder: `regen_main_fig3.py` (harness), `run_group.sh`, `queue.sh`, `make_cases.py`, `predict_roi.py`
(+ `.csv`, `.out`), `compare_all.py`, `compare_probes.py`, `summarize.py`, `score_regen.py`, `score_delta.py`,
and the evidence copies `main_trt11_vs_published_all.csv`, `probe_compare.csv`, `score_delta_main_trt11.csv`.

In `D:\BFS_repro_main_20261027\fig3\`: `manifest.csv` (the 400 cases), arm folders (`main_trt11`,
`main_trt11_r2`, `main_win_orig*`, `bisect_*`, `eager_*`, `probe_main*`), `cmp\<arm>\{all.csv,per_stack\}`,
`score_main_trt11\`, `engines\` (TensorRT 11 plans + timing caches built by main; the republish copies them),
`logs\`, `queues\`.

`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish/` in this folder: copies of the republish scripts (`republish_case.py`, `run_case.sh`, `make_jobs.py`,
`seed_engines.py`, `assemble.py`, `assemble.sh`) and `engines.json`, as they were when the job list was handed over.

Republish (`D:\BFS_repro_main_20261027\republish\`): `jobs\fig3.jobs`, `engines\<weights name>\`,
`fig3\engines.json`, `fig3\tools\` (`republish_case.py`, `run_case.sh`, `make_jobs.py`, `seed_engines.py`,
`assemble.py`, `cases.jsonl`), `fig3\assemble.sh`, `fig3\<case_id>\` (one per case).
