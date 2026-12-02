# Figure 2 (and S2, S3): published masks regenerated on BFS main

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/regen_main/fig2/` (for example `diag_tables.md`, `summary_main_vs_published.md`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/`.

> **STATUS (2026-10-27): final for the comparison.** This file records *why* main's masks differ from the published
> ones and what main reproduces. **It is not the regeneration of record.** The authors decided to regenerate Figures
> 2-4 on main and republish them. The full Figure 2 regeneration (all 400 masks, which include the 50 references) is
> the **republish run** in the last section. Its job list is `/mnt/d/BFS_repro_main_20261027/republish/jobs/fig2.jobs`
> and its outputs are in `/mnt/d/BFS_repro_main_20261027/republish/fig2/`.
> The comparison runs below covered 52 of the 400 cases on main f30b1d277, plus targeted diagnostics. The queued full
> run on f30b1d277 (`fig2/queue/pending/102..131`; step 101 was interrupted at 20:48) is superseded by the republish
> run and must not be resumed.

Main = `origin/main` **f30b1d277** (clean detached checkout `/home/derekt/bfs_wt/main_repro`). The republish code is
main + **#857** (branch `fix/roi-dim-edge-opt-out`, head **b93568b15**, `/home/derekt/bfs_wt/roi-optout`). It differs
from f30b1d277 only by the new `seg_roi_extend_dim_edges` setting (ROI code, parameter registry and UI).
The published masks are 400 predictions (50 records x 4 models x raw/restored). They were made by **ef0a2c2b37f9** on
native Windows (2.34.0 venv, torch 2.12.1+cu132, TensorRT 10.16.1.11) with TensorRT 10 plans built on 2026-09-21. The
50 references are the 50 restored-cpdino predictions among the 400. Figures S2 and S3 reuse 12 and 64 of these masks.

## Bottom line

1. **Two things change a Figure 2 mask on main. Nothing else does.**
   - **D0, #825 (117f1e9c0): the automatic ROI grows through dim edge tissue, and main has no way to turn this off.**
     It changes the network input of **9 of the 92** (scene, input) pairs that use the automatic ROI. That affects
     **36 of the 400 masks** (all 4 models of each pair). The pairs are F2-H-S03, S05, S08 and S14 restored; F2-H-S14
     and S17 raw; F2-L-S02 raw and restored; and F2-L-S17 restored
     (`/mnt/d/BFS_repro_main_20261027/republish/fig2/roi_census.csv`). **Fixed by #857:** with
     `seg_roi_extend_dim_edges=False`, main returns the published box.
   - **D1, #804 (6dd9432d0): TensorRT 10 -> 11.** Main's pinned environment (torch 2.14.1, TensorRT 11.1) cannot load
     the published TensorRT 10 plans. Main therefore builds its own engines, and that changes every mask (0 of 52
     voxel-identical). This dependency change was intended. For cpsam, cpsam_v2 and cpdino-vitb, it was the published
     TensorRT 10 FP16 engines that deviated from the fp32 network (see "Engines against the fp32 network").
2. **Apart from these two changes, main's code reproduces the published masks byte for byte.** Main f30b1d277 ran in
   the publication venv on the original TensorRT 10 plans. It gave file-identical `nuclei.tif` for **14/14** cases:
   all 4 models, raw and restored, normal ROI scenes and both kinds of validated replacement. The same harness on
   ef0a2c2b gave 3/3 (harness check). In main's own environment, the volume handed to Cellpose is byte-identical to the
   published one in **49/52** cases. The other 3 are exactly the #825 pairs among them (F2-L-S02 raw and restored,
   F2-H-S03 restored).
3. **Main + #857 with `seg_roi_extend_dim_edges=False` reproduces the published network input, including on a case
   that #825 changes.** F2-L-S02 cpsam restored ran with the published box `(0, 81, 40, 337, 39, 333)`. Main without
   the setting uses `(0, 81, 0, 337, 39, 342)`, a 17% larger box. The eval-input sha256 equals the published one. The
   mask differs from the published one only through the engine: 0.65% of foreground voxels differ up to relabelling,
   and all 110 objects are matched (see "Republish validation").
4. **The same code with the same engine on the same machine is deterministic.** Every repeat below was file-identical.
   A rebuilt TensorRT 11 engine is byte-identical when its timing cache is replayed (#834). The republished masks can
   therefore be reproduced from the archived plans and timing caches listed in the last section.

## What ran

| Run | Code | Environment | Engine | Purpose |
|---|---|---|---|---|
| `main_f30b1d277` (52 cases) | main f30b1d277 | WSL, conda `bfs2-trt11`: Python 3.13.16, torch 2.14.1+cu132, TensorRT 11.1.0.106, cellpose 4.2.1.1, numpy 2.5.4, scipy 1.18.1, tifffile 2026.9.20 | TensorRT 11 plans built by main's `compile_model_trt` (fp16, batch 32), one per model, then loaded | main vs published |
| `win_pubenv_main_origplan` (14) | main f30b1d277 | native Windows, publication venv `C:\dev\BFS2_2.34.0_3.13\BFS\.venv` (torch 2.12.1+cu132, TensorRT 10.16.1.11, cellpose 4.2.1.1, numpy 2.5.2) | the ORIGINAL plans (copies whose sha256 matches the guide) loaded into main's `TRTEngineModule` | code vs environment |
| `win_pubenv_ef0a2c2b_origplan` (3) | ef0a2c2b (worktree `/home/derekt/bfs_wt/bisect_fig2_ef0a2c2b`) | publication venv | original plan | harness check |
| `win_pubenv_ef0a2c2b_freshtrt10` (3) | ef0a2c2b | publication venv | a NEW TensorRT 10 build | is a TRT 10 rebuild reproducible? |
| `main_f30b1d277_rebuild_nocache` / `_rebuild_timingcache` (3+3) | main | bfs2-trt11 | a 2nd TRT 11 build without / with build 1's timing cache | #834 |
| `eager_wsl_main`, `eager_win_main`, `eager_strict_fp32_wsl_main` | main | both | none: PyTorch fp32 weights (TF32 set as cellpose/bfs2 set it; `strict`: TF32 off) | which engine is faithful |
| `fix_vitb_autocast` | main + 1-line patch (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/candidate_fix_vitb_autocast.diff`, uncommitted, worktree `bisect_fig2_f30b1d277`) | bfs2-trt11 | vitb exported under fp16 autocast like cpsam | candidate fix, rejected |
| ROI census (CPU) | main + #857 b93568b15 | bfs2-trt11, CUDA hidden | none | which ROIs #825 changes (all 92 pairs) |
| republish validation (2 runs) | main + #857 b93568b15 | bfs2-trt11 | republish engines (loaded) | the republish runner on one case, then a repeat |

All GPU work ran on GPU 1 only, one job at a time, and each step waited for >= 16 GiB free. Comparison outputs are in
`/mnt/d/BFS_repro_main_20261027/fig2/`; republish outputs are in `/mnt/d/BFS_repro_main_20261027/republish/fig2/`.

**Entry point.** The comparison harness `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/regen_fig2.py` and the republish runner
`/mnt/d/BFS_repro_main_20261027/republish/fig2/scripts/regen_case.py` both mirror the runner that made the published
masks, `F:\BFS_final_figures_20260921\run_nuclear_benchmark.run` (not `bfs batch`). Both:

- load the checkpoint through `CellposeModel(pretrained_model=...)` and assert it;
- call `compile_model_trt(..., batch_size=32, in_channels=1)` and refuse a PyTorch fallback;
- assert a single `eval` call and record its input sha256 and kwargs;
- call `orchestrator.run_segmentation(nuclei_input_override=<TIFF>, nuclei_cp_model=<wrapper>)` exactly as the runner
  did;
- write masks with the publication's writer (zstd 3 + predictor), so file sha256 is comparable.

**Parameters.** Each case uses the `processing_parameters.csv` its published run wrote. That file is the params dict
the runner passed, including the 40 replacement configurations from `diagnostics/`. Two rows that the pinned CSVs add
are appended (`seg_tile_grid=cellpose`, `seg_tile_grid_halo=False`); without them main uses #806's `anchored` grid.
`project_root` and the GPU index are rewritten. `cases.csv` lists the 400 cases; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/build_cases.py` asserts
each published receipt's input path and mask sha256.

## Results

### Main f30b1d277 (TensorRT 11) vs published, 52 cases (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/compare/main_vs_published_cases.csv`)

| power | model | input | cases | voxel-identical | median % fg voxels differing (up to relabel) | max % | objects pub->regen (sum) | unmatched IoU<0.5 (pub/regen) | median IoU of changed | min agreement AP50 |
|---|---|---|---|---|---|---|---|---|---|---|
| high | cpdino | raw | 7 | 0 | 0.0569 | 0.2573 | 2150 -> 2149 | 2/1 | 0.9996 | 0.9898 |
| high | cpdino | restored | 8 | 0 | 0.0299 | 1.9138 (H-S03, #825) | 2438 -> 2437 | 4/3 | 0.9997 | 0.9892 |
| high | cpdino-vitb | raw | 2 | 0 | 2.2626 | 2.5128 | 423 -> 424 | 0/1 | 0.9783 | 0.9965 |
| high | cpdino-vitb | restored | 2 | 0 | 2.2858 | 2.5701 | 423 -> 427 | 1/5 | 0.9837 | 0.9786 |
| high | cpsam | raw | 1 | 0 | 14.5955 | 14.5955 | 272 -> 260 | 18/6 | 0.9052 | 0.9137 |
| high | cpsam | restored | 1 | 0 | 0.3071 | 0.3071 | 283 -> 283 | 0/0 | 0.9982 | 1.0000 |
| high | cpsam_v2 | raw | 2 | 0 | 5.7796 | 10.0771 | 418 -> 406 | 22/10 | 0.9842 | 0.8955 |
| high | cpsam_v2 | restored | 2 | 0 | 0.8894 | 1.1970 | 428 -> 426 | 2/0 | 0.9960 | 0.9860 |
| low | cpdino | raw | 6 | 0 | 1.0299 | 7.2433 (L-S02, #825) | 303 -> 303 | 1/1 | 0.9938 | 0.9836 |
| low | cpdino | restored | 7 | 0 | 0.0420 | 4.8654 (L-S02, #825) | 775 -> 778 | 2/5 | 0.9996 | 0.9402 |
| low | cpdino-vitb | raw | 2 | 0 | 33.8981 | 40.5554 | 153 -> 135 | 40/22 | 0.7102 | 0.4848 |
| low | cpdino-vitb | restored | 2 | 0 | 2.6572 | 2.7779 | 190 -> 191 | 1/2 | 0.9815 | 0.9816 |
| low | cpsam | raw | 3 | 0 | 98.9019 | 100.0000 | 160 -> 35 | 150/25 | 0.0000 | 0.0000 |
| low | cpsam | restored | 3 | 0 | 1.0166 | 1.8084 | 280 -> 277 | 3/0 | 0.9955 | 0.9812 |
| low | cpsam_v2 | raw | 2 | 0 | 80.0252 | 92.6436 | 146 -> 34 | 127/15 | 0.0448 | 0.0615 |
| low | cpsam_v2 | restored | 2 | 0 | 1.5374 | 2.2759 | 189 -> 186 | 4/1 | 0.9913 | 0.9689 |

Total: **52 cases, 0 voxel-identical.** Objects went from 9,031 published to 8,751 regenerated. Unmatched at IoU 0.5:
377 published, 97 regenerated. Leaving out the three #825 cases, the 25 cpdino cases differ by a median of 0.044% of
foreground voxels (max 1.25%, low irradiance raw). The full table is `summary_main_vs_published.md`; per-object CSVs
are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/compare/`.

**Network input (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/eval_inputs/main_f30b1d277.csv`).** Of 52 receipts, the eval-input sha256 equals the published
receipt's in **49/52**. The kwargs are identical in 52/52 (main adds an explicit `compute_masks=True`, which is
Cellpose's default). All 3 differences come from #825 boxes:

| case | main eval shape | published eval shape |
|---|---|---|
| F2-L-S02 cpdino raw | `[89, 340, 332]` | `[89, 340, 331]` |
| F2-H-S03 cpdino restored | `[92, 809, 909]` | `[92, 784, 909]` |
| F2-L-S02 cpdino restored | `[81, 337, 303]` | `[81, 297, 294]` |

### Engines against the fp32 network (eager PyTorch, same code and inputs; `diag_tables.md`)

| case | objects: published / fp32 / main | % differing: published vs fp32 | main vs fp32 | main vs published | AP50 agreement with fp32: published / main |
|---|---|---|---|---|---|
| F2-L-S00 cpdino-vitb raw | 125 / 113 / 114 | 27.858 | 1.920 | 27.241 | 0.664 / 0.991 |
| F2-L-S00 cpdino-vitb restored | 161 / 161 / 162 | 2.549 | 0.488 | 2.778 | 0.988 / 0.994 |
| F2-L-S00 cpsam_v2 raw | 118 / 20 / 20 | 92.651 | 0.379 | 92.644 | 0.062 / 1.000 |
| F2-L-S00 cpsam_v2 restored | 160 / 157 / 157 | 2.283 | 0.027 | 2.276 | 0.969 / 1.000 |
| F2-L-S08 cpdino restored | 92 / 92 / 92 | 0.052 | 0.038 | 0.040 | 1.000 / 1.000 |
| F2-L-S08 cpsam raw | 66 / 9 / 9 | 98.904 | 1.059 | 98.902 | 0.014 / 1.000 |
| F2-L-S08 cpsam restored | 90 / 90 / 90 | 1.025 | 0.028 | 1.017 | 1.000 / 1.000 |
| F2-L-S23 cpdino-vitb raw | 28 / 20 / 21 | 41.151 | 2.617 | 40.555 | 0.500 / 0.952 |
| F2-L-S23 cpdino-vitb restored | 29 / 29 / 29 | 2.541 | 0.068 | 2.537 | 1.000 / 1.000 |
| F2-L-S08 cpsam raw, **strict fp32** (TF32 off) | 66 / 9 / - | 98.907 | strict vs TF32 eager: 0.688 | - | 0.014 / - |

### Same code, other environment or other engine build (cpdino, restored)

| comparison | case | voxel-identical | % differing | objects |
|---|---|---|---|---|
| main TRT 11, same engine, run twice | F2-H-S22 / F2-H-S23 / F2-L-S08 | True / True / True | 0 | 246 / 464 / 92 |
| eager fp32 (WSL), run twice | F2-L-S08 | True | 0 | 92 |
| eager fp32: publication venv (Windows, torch 2.12.1) vs bfs2-trt11 (WSL, torch 2.14.1) | F2-L-S08 | False | 0.007 | 92 -> 92 |
| publication code + env, a FRESH TensorRT 10 build vs the archived plan | F2-H-S22 / F2-L-S08 | False | 0.016 / 0.036 | unchanged |
| main, 2nd TensorRT 11 build without timing cache vs build 1 | F2-H-S22 / F2-L-S08 | False | 0.019 / 0.025 | unchanged |
| main, 3rd build replaying build 1's timing cache (#834) vs build 1 | F2-H-S22 / F2-L-S08 | True (plan byte-identical, `fedc398a`) | 0 | unchanged |

### Main's code on the publication environment and the ORIGINAL TensorRT 10 plans (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/compare/winmain_origplan_vs_published.log`)

14/14 cases were file-identical to the published files:

- F2-H-S21 cpdino-vitb raw and restored (replacement);
- F2-H-S22, F2-H-S23 and F2-L-S08 cpdino restored;
- F2-L-S00 cpdino-vitb raw;
- F2-L-S23 raw and restored for each of the four models (replacements).

The harness check with the publication code ef0a2c2b gave 3/3.

### Figure 2 numbers on the 52 regenerated cases (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scores/main_f30b1d277_summary.csv`)

This is the figure's own scorer on a partial set: only scenes whose regenerated reference exists.

- cpdino rows move by about 1e-3 or less.
- Restored rows of the other models move by |delta AP50| <~ 0.025.
- Raw rows of cpsam, cpsam_v2 and cpdino-vitb drop sharply at low irradiance, because main's engines follow fp32 there
  and the published engines did not. On the regenerated scenes, low cpsam raw AP50 goes from 0.274 to 0.008 and low
  cpsam_v2 raw from 0.485 to 0.090.

The complete before/after for every plotted number is the republish run's `change_report.csv`.

## Root causes, one per difference

### D0. #825 grows the automatic ROI through dim edge tissue (36 masks)

- **What.** `detect_roi_smart` grows the detected box face by face through dim tissue (`_extend_bounds_for_dim_edges`,
  applied after the GPU/CPU detector). Main has no setting to turn it off.
- **Root-cause commit.** **#825, 117f1e9c0.**
- **Proof.**
  1. A CPU census covered all 92 (scene, input) pairs that use the automatic ROI (`republish/fig2/scripts/roi_census.py`
     -> `roi_census.csv`). It took each published box from the published job log and applied the tree's own growth to
     the downsampled input. 9 boxes change (volume ratio 1.001-1.169): F2-H-S03, S05 and S08 restored; F2-H-S14 raw
     and restored; F2-H-S17 raw; F2-L-S02 raw and restored; F2-L-S17 restored. The 8 pairs of the replacement scenes
     H-S11, S12, S15 and S21 run without ROI and are unaffected.
  2. The three main runs among those pairs (above) have exactly those larger crops, and their masks show the largest
     cpdino differences (1.9-7.2%).
  3. The republish runner, run on F2-L-S02 cpsam restored with `seg_roi_extend_dim_edges=False`, got the published box
     and the published eval-input sha256 (see "Republish validation").
- **Effect.** Not wanted when reproducing published runs. **Fix: #857, b93568b15** adds `seg_roi_extend_dim_edges`
  (default True); the paper runs set it False. Figures 3 and 4 have the same cause (see their RESULTS).

### D1. TensorRT 10 plans -> TensorRT 11 engines (all 4 models; every regenerated mask)

- **What.** Main requires torch 2.14.1 + TensorRT 11.1 (`pyproject.toml`). TensorRT 11 cannot deserialize the archived
  TensorRT 10 plans, and a Windows plan does not load on Linux (`Platform specific tag mismatch`), so main builds its
  own engines. Main's builder exports a strongly typed fp16 ONNX graph: cpsam and cpsam_v2 under fp16 autocast, the
  dino nets all-fp16. The publication's TensorRT 10 builder instead set the FP16 builder flag on an fp32 graph.
- **Root-cause commit.** **#804, 6dd9432d0** (2026-10-07), `chore(deps): torch 2.14.1, torch-tensorrt 2.14, TensorRT
  11.1, triton-windows 3.8`: "Ports the segmentation, denoise and label-free TensorRT builders to TensorRT 11's
  strongly typed networks. Fixes found on GPU: ... wrong cpsam fp16 output, ...".
- **This change was intended. Evidence that it comes from the environment, not from a code regression:**
  - Main's code on the publication environment and the archived plans reproduces the published files byte for byte
    (14/14).
  - The network input is byte-identical except for D0.
  - For cpdino, the change is as large as TensorRT's own build-to-build noise. A fresh TensorRT 10 build of the
    PUBLICATION code in the PUBLICATION env differs from the archived plan by 0.016-0.036%.
  - For cpsam, cpsam_v2 and cpdino-vitb, main's engines agree with the fp32 network and the archived TensorRT 10
    engines do not. F2-L-S08 cpsam raw has 66 published objects, 9 in fp32 (TF32 on or off) and 9 on main. cpsam_v2
    F2-L-S00 raw has 118 / 20 / 20.
  - The models were fine-tuned on restored input. On raw low-irradiance volumes the cell-probability map sits near
    the 0 threshold, so engine rounding decides which voxels pass.
- **Effect on the figure.**
  - cpdino rows: AP and recall change by about 1e-3 or less.
  - Restored rows of the other models: small changes.
  - Raw rows of cpsam, cpsam_v2 and cpdino-vitb: large drops, largest at low irradiance. The qualitative claim
    (restoration rescues low-irradiance segmentation) gets stronger, but the raw curves in panels A/B and the low-raw
    curves in C/D change.
  - **Authors' decision (2026-10-27): republish on main** (last section).

### D2. TensorRT kernel choice per engine build (all models)

Two builds of the same ONNX graph on the same GPU choose different kernels. For cpdino this changed 0.019-0.025% of
foreground voxels with TensorRT 11 and 0.016-0.036% with TensorRT 10. Replaying the first build's timing cache gave a
byte-identical plan and file-identical masks. This is TensorRT behaviour, not a BFS commit; it is **addressed by #834,
f1d747833**. For the republish run, this means:

- the plans **and** their `.timing` files are archived with the republished masks (last section);
- every case of a model must load the same plan; the assembly refuses a model whose cases used different plans.

### D3. Floor: same fp32 network, different platform/torch

Eager fp32 in the publication venv (Windows, torch 2.12.1) and in bfs2-trt11 (WSL, torch 2.14.1), with the same code,
differ on 0.007% of foreground voxels on F2-L-S08 cpdino restored. This is not attributable to a BFS commit.

### Not a difference: the rest of main since ef0a2c2b

ef0a2c2b is 14 commits on a branch off aa987f199. Main is 102 commits past that merge base, with ~22k changed lines
under `bfs2/segmentation`, `bfs2/preprocessing` and `bfs2/utils`. Apart from D0, none of them changes a Figure 2 mask.
This was proven byte for byte on 14 cases in the publication env, and by the 49/52 identical network inputs.

- #806's `anchored` tile grid would change masks, but the published per-run CSVs plus the pinned rows set
  `seg_tile_grid=cellpose`. **A CSV without that row runs `anchored` on main.**
- #829 (manual ROI threshold) does not apply, because these runs use `seg_roi_threshold_method=robust`.

## Determinism

The same code with the same engine on the same machine is **deterministic**:

- main TRT 11 run twice: 3/3 file-identical;
- eager fp32 run twice: identical;
- the republish validation case run twice with the republish runner: file-identical (`385bfe34...`, next section);
- the Windows publication-env runs reproduced the published files on a different day, so the TensorRT 10 path is
  deterministic too.

A TensorRT 11 rebuild is byte-identical only when the timing cache is replayed (D2).

## What main + #857 with `seg_roi_extend_dim_edges=False` reproduces

- **The published network input of every case**: ROI box, crop, normalisation, downsampling and eval kwargs. This was
  shown for 49/52 cases on main and, for a #825 case, on main + #857 (validation below). The census shows that every
  other ROI is either unaffected by #825 or restored by the setting.
- **Not the published masks bit for bit**, because the published TensorRT 10 engines cannot run in main's environment
  (D1). Main's masks follow the fp32 network; the published low-irradiance raw cpsam, cpsam_v2 and vitb masks did not.
- **Its own masks exactly**, given the same plans and timing caches (D2, Determinism).

### Republish validation (F2-L-S02 cpsam restored, GPU 1, 2026-10-27 21:00 and 21:04)

| check | result |
|---|---|
| `seg_roi_extend_dim_edges` as the orchestrator reads it (`get_param`) | `False` |
| `detect_roi_smart` called with | `extend_dim_edges=False`, returning `(0, 81, 40, 337, 39, 333)`. With the growth on, the box would be `(0, 81, 0, 337, 39, 342)` (= census) |
| `ROI detected:` log line | `(0, 81, 40, 337, 39, 333) (63.1% of volume)`, the same box as the published job log |
| eval input | shape `[81, 297, 294]`, sha256 **identical to the published receipt** (main without #857: `[81, 337, 303]`) |
| engine | **loaded**, not built: `H2B_3D_compare_cpsam_c1_b32_256x256_fp16_v4.plan`, sha256 `d8400d0a...`; timing cache `61bf8c23...` unchanged |
| mask | 178x688x732 uint16, **110 objects** (published: 110). Against the published mask, 0.65% of foreground voxels differ up to relabelling, and every object is matched (agreement AP50 1.0, median IoU of changed objects 0.9965) |
| repeat run (`_determinism_r2/`) | **file-identical** (`385bfe3419f9...`, voxel sha256 `f1111ecd...`) |
| time | 240 s and 242 s per process while Figure 6 jobs kept GPU 1 at ~90% (eval 145-180 s; the published run took 14.8 s) |

## The republish run (the regeneration of record)

Everything is in `/mnt/d/BFS_repro_main_20261027/republish/`.

- **Job list** `jobs/fig2.jobs`. It is a TSV with the header
  `priority case_id model input est_minutes est_gpu_gb done_file command` and 400 lines, one per scene x model x
  input. The 50 references are the 50 `cpdino restored` lines.
  - Priorities: cpsam 200 for the Figure 2 E/F and S2 scenes (F2-H-S24, F2-L-S21) and 201 for the other 96;
    restored cpdino (the references) 300; cpsam_v2 310; cpdino-vitb 320; cpdino raw 330.
  - The estimate is 1,531 GPU-minutes: 2.5 x the published per-case seconds, plus 60 s start-up per process.
  - Each command exits 0 straight away when `<case>/DONE` exists, and does not set `CUDA_VISIBLE_DEVICES`. It runs
    `fig2/scripts/regen_case.py` from the tree root with `PYTHONPATH=/home/derekt/bfs_wt/roi-optout` and
    `--set seg_roi_extend_dim_edges=False`, logs to `fig2/<case_id>/run.log`, and writes `DONE` last.
- **Settings.** `fig2/scripts/make_jobs.py` checks every case's params against the pinned
  `fig2_h2b/paper_params/segmentation/F2_<model>_<input>_cellpose.csv`. The only differences are `project_root`, the
  GPU index, `seg_roi_extend_dim_edges=False`, and, for the 40 validated replacements, their documented rows
  (`fig2/params_check.csv`).
- **Engines.** They are in the shared folder `engines/<checkpoint name>/trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120/`,
  copied rather than rebuilt (`fig2/engines_SHA256SUMS_at_copy.txt`):

  | checkpoint | plan sha256 | timing cache sha256 | origin |
  |---|---|---|---|
  | H2B_3D_compare_cpsam | `d8400d0af0d7e421...` | `61bf8c234a318915...` | Figure 2 comparison build (main f30b1d277) |
  | H2B_3D_compare_cpsam_v2 | `dfa4b3d5a7e89c9f...` | `878649e3b436fa05...` | Figure 2 comparison build |
  | H2B_3D_compare_cpdino-vitb | `02320c2fe60c5adc...` | `76b3a86e052750f7...` | Figure 2 comparison build |
  | H2B_3D_compare_cpdino | `e4e87121da255566...` | `bc0e7478e8c24c15...` | Figure 3's TRT 11 build of the same checkpoint (`61402296...`). The Figure 3 agent placed it first, and it is shared so that Figures 2-4 use one cpdino engine. Figure 2's own build, `fedc398a...`, is the one in the tables above. |

- **Assembly.** `fig2/assemble.sh` (with `fig2/scripts/assemble_fig2.py`):
  1. checks every case and builds a shadow study root;
  2. re-scores with the figures repo's `score_figure2_reference_options.py` (958e372ae9);
  3. stages `fig2/stage/figure2_reference_options_2026-09-23/matched_cpdino/` and `fig2/stage/figure2_matched/`
     (Figure 2 E/F and S2);
  4. writes `fig2/change_report.csv`.

  Figure S3's per-object edge metrics need a GPU metric run first, so S3 is not assembled (see `fig2/README.md`).

  A plumbing test (`assemble.sh --partial`) scored 1 republished case with 399 published masks standing in for the
  rest. Every published table row except that case's came out unchanged, and all 8 staged E/F and S2 section files
  were byte-identical to the published ones. The change report listed 15 changed numbers, all from that one case.
- **Copies of the scripts and the README** are in `republish/` beside this file, with sha256 values in
  `republish/SHA256SUMS`. The run itself uses the `/mnt/d` copies.

## Side findings (not Figure 2 mask differences)

- **`bfs batch` cannot take the per-run or pinned CSVs as they are.**
  - They have only `Parameter,Value`, while `load_params_csv` requires `Stage,Description` (#207).
  - Adding the two columns empty then fails in `migrate_params_csv` on pandas 3 (`TypeError: Invalid value
    'analytics' for dtype 'float64'`, `bfs2/config/params_io.py:529`). The migrator reads the CSV without `dtype=str`
    (line 395), so an all-blank `Stage` column becomes float64. This is a real main bug on pandas 3 (CI pins 3.0.5)
    for any 4-column CSV with a blank Stage column. Proposed fix: read with `dtype=str, keep_default_na=False`, as
    `load_params_csv` does (line 147).
  - `bfs batch` also rewrites the params CSV in place, so it must never be pointed at an archived CSV.
- **Engine cache next to the checkpoints.** For custom weights, main caches engines in `<weights dir>/.trt_cache`
  unless `BFS2_TRT_CACHE_DIR` is set. For Figure 2 that is the read-only F: archive, which already holds
  `*_v4.failed.json` markers (2026-10-10, `ONNX parse failed ... Input file cannot be found`). With such a marker
  present and less free VRAM than it records, `should_skip_failed_build` skips TensorRT and the run falls back to
  PyTorch. The republish runner passes its own `cache_dir`; any `bfs batch` for Figure 2 must set
  `BFS2_TRT_CACHE_DIR`.
- **`compile_model_trt`'s build lock only works within one process** (`threading.Lock`). Two processes building the
  same plan race, and each `unlink`s the shared `.onnx`. The republish runner takes an `flock` on
  `<engine dir>/.build.lock`.

## Candidate fix tested and rejected

Exporting cpdino-vitb under fp16 autocast, as #804 does for cpsam (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/candidate_fix_vitb_autocast.diff`), does
not bring the vitb masks closer to fp32 than main already is. Against fp32: F2-L-S00 raw, patched 2.157% vs main
1.920%; F2-L-S23 raw, 2.534% vs 2.617%; restored cases within 0.02%. Main's all-fp16 vitb export is therefore not a
regression.

## Housekeeping

- **Worktrees left by the earlier Figure 2 agents** (not created in this pass):
  - `/home/derekt/bfs_wt/bisect_fig2_ef0a2c2b`: the publication code, used by the tables above;
  - `bisect_fig2_f30b1d277`: holds the uncommitted candidate-fix diff;
  - `bisect_fig2_50cc06109` and `bisect_fig2_6dd9432d0`: bisect steps 089a-c, which never ran.

  Remove them with `git worktree remove` once this record is accepted.
- **The comparison queue** `/mnt/d/BFS_repro_main_20261027/fig2/queue/` has no runner: step 101 was interrupted and
  102-131 are pending. The republish run supersedes the pending steps.
- **Rebuilding the tables in this file:** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/report_tables.sh` (comparison) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2/scripts/diag_tables.py`.
