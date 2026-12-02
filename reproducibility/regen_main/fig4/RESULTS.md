# Figure 4 masks regenerated on BFS main: results

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

Area: Figure 4, its G/H enlarged companion and Figure S6 (one dataset, one scoring table, 800 scored cases + the
original F3-H-S10 reference = 801 published masks). The comparison work ran 2026-10-27 on GPU 1
(`GPU-3f190142-…`) only, one job at a time, while Figure 6 held the GPUs. Comparison outputs are in
`D:\BFS_repro_main_20261027\fig4\` (`/mnt/d/...` in WSL); this folder holds the scripts and the per-case tables
(`cmp/`). Every number below comes from a file named next to it.

**STATUS (2026-10-27 21:55 PDT): the comparison is final. The full regeneration is NOT this work: it is the
republish run (section "Republish run"), whose 48 Figure 4 lines are in
`D:\BFS_repro_main_20261027\republish\jobs\fig4.jobs` and run under the coordinator's shared scheduler. Only its
validation line (`fig4_F3_cpsam_br_00`, 10 of the 404 cases) has run so far; it is DONE and the scheduler skips it.**

## Answer

1. **Main does not reproduce the published Figure 4 masks bit for bit. There are exactly two causes, and every
   difference found traces to one of them.**
2. **Cause 1, code: #825 (`117f1e9c0`) grows the automatic ROI, so 48 of the 404 Fig 4-only masks get a different
   network input.** Fixed by BFS PR #857 (`b93568b15`, branch `fix/roi-dim-edge-opt-out`): with
   `seg_roi_extend_dim_edges=False` the box is the pre-#825 one again (proof in "What main + #857 reproduces").
3. **Cause 2, environment: main requires TensorRT 11.1 / torch 2.14.1 (#804, `6dd9432d0`); TensorRT 11 cannot load
   the published TensorRT 10.16 plans, so main builds new engines, and that changes every mask.** For CPSAM the
   published engine was the inaccurate one; the republished masks use main's engines.
4. **Apart from those two causes main reproduces the publication exactly**: on the published platform with the
   original plans, main gave byte-identical masks for every tested case whose input #825 does not change.
5. **Same code + same engine is deterministic.** A fresh engine build without the saved timing cache is not.

## What was compared

| Comparison | Code / platform / engine | Cases | Result | Evidence |
|---|---|---|---|---|
| Network-input census (no network run) | main `f30b1d277`, WSL, GPU ROI | all 404 Fig 4-only cases | input sha256 = published `result.json` `eval_calls` sha256 for **356**, different for **48** (24 stack/stage pairs x 2 models: F2 br 10, br_atten 4; F3 br 22, br_atten 12; 21 scenes); every call's kwargs identical (main adds `compute_masks=True`, Cellpose's default) | `cmp/input_census_main_404.csv` |
| Census of the 48 at #825's parent | `020c13f90` | 48 | **48/48 equal to published** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/input_census_020c13f90_parent_of_825_48changed.csv` |
| Census of the 48 at #825 | `117f1e9c0` | 48 | **0/48 equal to published** (= main's inputs) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/input_census_117f1e9c0_825_48changed.csv` |
| Census, main with `_extend_bounds_for_dim_edges` = identity | main + monkeypatch | 48 | **48/48 equal to published** | `cmp/input_census_main_nodim_48changed.csv` |
| Probe self-check (published code) | `ef0a2c2` | 5 H2B + 2 CAAX | 7/7 equal (after emulating Cellpose's in-place float normalisation that the CAAX composite reuses) | `cmp/input_census_ef0a2c2_validate_{h2b,caax}.csv` |
| Masks, published code + platform + plans | `ef0a2c2`, Windows venv `C:\dev\BFS2_2.34.0_3.13` (torch 2.12.1, TRT 10.16.1.11), original plans | F2-L-S21 cpsam br | **identical** (108 objects, AP50 0.1596) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/win_ef0a2c2_orig_pilot_cases.csv` |
| Masks, main + published platform + plans | main `f30b1d277`, same Windows venv and plans | 6 H2B cpsam br (F2-H-S05, S11, S24, F2-L-S10, S21, S23) | **5 byte-identical; F2-H-S05 differs** and is a #825 case (ROI x 140 -> 139; 478 -> 478 objects, 295 exact, all IoU >= 0.947; AP50 0.7471 -> 0.7438). Re-checked 2026-10-27 21:20 from the run outputs: all 5 identical masks have the published input sha256, F2-H-S05 does not | `arms/win_main_orig/strat/F2_cpsam_br`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/win_main_orig_pilot_cases.csv` |
| Masks, main in its own env | main `f30b1d277`, WSL `bfs2-trt11` (torch 2.14.1, TRT 11.1), TRT 11 plans built by main | 6 cpsam br + 1 cpdino br | **0/7 identical**. cpdino F2-L-S21: 147 -> 147 objects, all matched (mean IoU 0.995), AP50 0.3916 -> 0.3916. cpsam: F2-H-S05 478 -> 442 objects (AP50 0.747 -> 0.692), F2-H-S11 147 -> 143 (0.851 -> 0.842), F2-H-S24 259 -> 250 (0.812 -> 0.700), F2-L-S10 83 -> 11 (0.162 -> 0.000), F2-L-S21 108 -> 30 (0.160 -> 0.004), F2-L-S23 30 -> 18 (0.818 -> 0.067) | `D:\…\fig4\cmp\main_trt11\main_trt11_cases.csv`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/main_trt11_pilot_cases.csv` |
| Masks, main eager fp32 (no TensorRT) | main, WSL | F2-L-S21 cpsam br | 30 objects, as TRT 11 (30/30 matched at IoU >= 0.95, not voxel identical); published 108 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/main_eager_vs_published_cases.csv`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/main_trt11_vs_eager_cases.csv` |
| Network outputs on identical input batches | eager fp32 vs TRT 11 vs published TRT 10 plan | 8 batches of F2-L-S21 cpsam br | TRT 11: mean abs(d cellprob) 0.0034, sign flips 0.003%, mean cellprob -9.341 vs -9.342. Published TRT 10.16 FP16 plan: 0.387, 0.090%, -9.023 vs -9.342 (cellprob ~0.3 logits high everywhere) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/probe_F2-L-S21_cpsam_br_eager_vs_trt11_vs_trt10.txt` |
| Determinism | TRT 11, same loaded plan, rerun | F2-L-S21 cpsam br | **identical** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/cmp/determinism_trt11_cases.csv` |
| Engine rebuild with the saved timing cache (#834) | TRT 11 | same | **identical** mask | `D:\…\fig4\cmp\rebuild_timingcache_vs_first_build` |
| Engine rebuild without the timing cache | TRT 11 | same | differs slightly: 30/30 objects matched, IoU >= 0.956, 3,552 voxels | `D:\…\fig4\cmp\rebuild_fresh_vs_first_build` |

Not completed: the Windows CAAX code-path check of main with the original plans (`win_main_orig/strat/F3_cpsam_br_codepath`)
stopped at 20:48 at 29% of F3-L-S14's network pass when its session ended; it wrote no mask. The CAAX code path of
main is covered instead by the input census (CAAX inputs equal for every case #825 does not touch) and by the republish
validation below (network inputs equal to the published ones for all ten records of a CAAX line).

## Root causes, with proof

**Cause 1: #825 `117f1e9c0`** (*fix(segmentation): segment jobs survive leaving the page, use both GPUs for one file,
and keep dim tissue edges in the ROI*) added `roi_detection._extend_bounds_for_dim_edges`, which
`detect_roi_smart` always applied. The parent gives the published input for 48/48 changed cases, #825 gives main's
input for 48/48, and main with only that function replaced by the identity gives the published input for 48/48 (table
above). The changed stacks include three drawn examples: F2-H-S05 (br, br_atten), F3-L-S00 br (Fig 4H), F3-H-S00
br_atten (companion/S6). PR #857 adds `seg_roi_extend_dim_edges` (default True); False skips the growth in both the
in-RAM and the out-of-core detector.

**Cause 2: #804 `6dd9432d0`** ports the TensorRT builders to TensorRT 11's strongly typed networks and fixes "wrong
cpsam fp16 output"; `TRT_ENGINE_VERSION = 4` ignores every TensorRT 10 plan. The published CPSAM plan (fp32 ONNX +
`BuilderFlag.FP16`, `ef0a2c2` `trt_compile._set_precision_flag`) raises cellprob by ~0.3 logits everywhere, which on a
low-SNR br input turns background into objects (108 published objects vs 30 from eager fp32 and from TRT 11). The
published CPSAM masks therefore carry an engine error; cpdino is barely affected.

## Nondeterminism check

Same code + same engine plan gave bitwise-equal masks twice: TRT 11 with the loaded plan (WSL) and the original TRT 10
plan (Windows), both F2-L-S21 cpsam br. Rebuilding an engine replays bit-exactly only with the saved timing cache; a
fresh build changes 3,552 voxels. The republish therefore loads ONE plan per model from a shared folder (every line
records the plan sha256 it loaded and refuses to finish if the plan changed during the run).

## What main + #857 with `seg_roi_extend_dim_edges=False` reproduces

Validated on the republish line `fig4_F3_cpsam_br_00` (published job `F3_cpsam_br_00`: CAAX, CPSAM, br stage,
F3-H-S00..S09), run through its own job command on GPU 1 (main + #857 `b93568b15`, WSL `bfs2-trt11`, TRT 11 plans
from the shared engine folder):

| Record | input = published (nuclei / cell) | ROI logged | main without #857 (census) | cell labels pub -> new | cell fg Dice | nuclei labels pub -> new | nuclei fg Dice |
|---|---|---|---|---|---|---|---|
| F3-H-S00 | yes / yes | (0, 107, 65, 465, 37, 422) | same | 318 -> 317 | 0.9857 | 296 -> 296 | 0.9998 |
| F3-H-S01 | yes / yes | (0, 96, 36, 447, 41, 404) | same | 291 -> 290 | 0.9854 | 276 -> 276 | 0.9995 |
| F3-H-S02 | yes / yes | (0, 91, 44, 388, 29, 386) | same | 215 -> 214 | 0.9875 | 207 -> 207 | 0.9997 |
| F3-H-S03 | yes / yes | (0, 104, 32, 446, 33, 458) | same | 358 -> 353 | 0.9858 | 318 -> 319 | 0.9996 |
| **F3-H-S04** (#825 case) | **yes / yes** | **(0, 93, 43, 418, 33, 408)** = no-growth probe | (0, 93, **41**, 418, 33, 408) | 266 -> 264 | 0.9873 | 249 -> 249 | 0.9998 |
| F3-H-S05 | yes / yes | (0, 101, 31, 446, 34, 423) | same | 288 -> 288 | 0.9864 | 280 -> 280 | 0.9995 |
| F3-H-S06 | yes / yes | (0, 102, 31, 416, 35, 459) | same | 416 -> 411 | 0.9877 | 367 -> 366 | 0.9997 |
| F3-H-S07 | yes / yes | (0, 109, 56, 459, 30, 435) | same | 342 -> 339 | 0.9890 | 327 -> 327 | 0.9998 |
| F3-H-S08 | yes / yes | (0, 106, 32, 455, 38, 470) | same | 351 -> 350 | 0.9861 | 343 -> 343 | 0.9998 |
| F3-H-S09 | yes / yes | (0, 97, 29, 404, 30, 395) | same | 279 -> 278 | 0.9902 | 272 -> 272 | 0.9997 |

- **10/10 network inputs equal the published ones**, for both the nuclear and the cell call, with identical call kwargs;
  **0/10 masks are voxel-identical** (new engines, cause 2). Both engines were LOADED from the shared folder (nuclei
  `e4e87121…`, cell `5c658fb6…`; none built). Scored against the published references, CPSAM br AP50 moves by at most
  0.008 per scene (mean 0.9123 -> 0.9131); the drawn F3-H-S00 br goes 0.9352 -> 0.9321
  (`D:\…\republish\fig4\assembly\test_partial\cases_compare.csv`).
- Peak GPU memory of the line, measured in-process: 10.7 GB (CUDA context 0.8, TensorRT 4.8, torch pool 2.5, CuPy
  pool 2.6); 46 min on GPU 1 while Figure 6 shared it (published: 19.8 min on a dedicated GPU).
- **The setting reaches the ROI detector.** F3-H-S04 is one of the 48 #825 cases: the run logged
  `ROI detected: (0, 93, 43, 418, 33, 408)`, the box of the no-growth probe and of the published run, where main
  without the setting logs `(0, 93, 41, 418, 33, 408)`; its network inputs (nuclear and cell) equal the published ones.
- **CPU-only probes cannot show this.** Without a GPU the ROI detector falls back to the CPU detector, which for
  F2-H-S05 br returns x0 = 139 with the setting False, with the growth patched out and with the growth on (all three
  `D:\…\fig4\input_probe\roi857_cpu_one*`); the published (GPU) detector gives 140 unextended and 139 grown. Only a
  GPU run is evidence.
- **Masks are not identical, as expected from cause 2** (new engines); see the table.

## Republish run (the full regeneration)

Everything below is under `D:\BFS_repro_main_20261027\republish\` (`/mnt/d/...`).

- **Job list `jobs/fig4.jobs`**: 48 lines, one per published Figure 4 mask set: the 40 published jobs (10 records each;
  the two `F3_*_10` jobs without F3-H-S10, whose ROI masks the registered full-field correction superseded before
  publication) and the 8 registered F3-H-S10 full-field corrections (R_ raw/br/restored, D_ br_atten): **404 cases**,
  every Fig 4-only mask. cpsam lines priority 200-223, cpdino 300-323; within each, lines holding a drawn example first,
  then the S10 corrections. Estimated 1,161 GPU-minutes (published seconds x 1.15 + startup).
- **The other 397 masks** (396 raw/restored predictions + the original F3-H-S10 reference; the 100 references are the
  restored cpdino masks) are Figure 2/3 masks. All 397 are lines of `jobs/fig2.jobs` (200) or `jobs/fig3.jobs` (197),
  matched by the published mask's sha256: `fig4/shared_masks.tsv`. They are not duplicated in `fig4.jobs`.
- **Runner** (`fig4/bin/`): `run_line.sh <case>` -> `republish_worker.py` -> the published workers
  (`run_nuclear_benchmark.run`, `publication_caax_worker.worker`, copied from this folder's `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/scripts/run/`). The
  published `project.json` is used unchanged except: records filtered to the line, `engine_cache_root` -> the shared
  engines, and three base_params rows `seg_tile_grid=cellpose`, `seg_tile_grid_halo=False` (the pin rows) and
  **`seg_roi_extend_dim_edges=False`** (set in `republish_worker.PIN_ADDITIONS`, recorded in every case's
  `project.json` and per-record `processing_parameters.csv`). `run_line.sh` refuses to start unless the tree is
  clean at `b93568b15`; the worker asserts `bfs2.__file__` is in `/home/derekt/bfs_wt/roi-optout`.
- **Engines**: `republish/engines/<weights basename>/trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120/`, one TensorRT 11
  plan + timing cache per model, seeded at 20:55 by the Figure 2/3 agents from their TRT 11 builds: H2B cpsam
  `d8400d0a…` (fig2 `main_f30b1d277`), H2B cpdino `e4e87121…`, CAAX cpsam `5c658fb6…`, CAAX cpdino `bb8a4992…`
  (fig3 `main_trt11`). The Fig 4 checkpoints have the same sha256 (`c5a5f0b2…`, `614022…`, `8ffcbad4…`, `b287c73d…`),
  so every Fig 4 line LOADS (`republish/fig4/engines.json`). The previous Fig 4 TRT 11 builds (`fig4/engines/trt11`,
  H2B cpsam `1fe7a33b…`, cpdino `42c1948f…`) were not copied: a seeded plan is never overwritten, so all figures load
  one plan per model. A missing plan would be built once, under an exclusive flock on `<model>/.build.lock`, by the
  first line that needs it, with the worker's exact `compile_model_trt` call.
- **Windows-only parts and how they map.** The published inference ran on native Windows
  (`C:\dev\BFS2_2.34.0_3.13\BFS\.venv`, TRT 10.16 plans from `F:\BFS_final_figures_20260921\engines`, one
  `run_final_benchmark.py supervise` process per GPU); the previous agent's `win_*` arms used that interpreter through
  WSL interop. The republish runs only on WSL: interpreter `/home/derekt/miniforge3/envs/bfs2-trt11/bin/python`,
  code `/home/derekt/bfs_wt/roi-optout` (cwd + first `PYTHONPATH` entry), Windows paths in the project files
  (`F:\…`, `C:\dev\BFS2_2.30.1_3.13\…` checkpoint) mapped by the workers' `local()` to `/mnt/f/…`, `/mnt/c/…`,
  `OMP/MKL/OPENBLAS_NUM_THREADS=4` as the supervisor set them, the GPU chosen by the scheduler's
  `CUDA_VISIBLE_DEVICES` (worker `--gpu 0`), and TRT 11 plans instead of the TRT 10 ones. No WSLENV, no
  `wslpath`, no Windows interpreter.
- **Assembly** `fig4/assemble.sh` (CPU): re-scores all 800 cases with the published scoring code (bfs-paper-figures
  `958e372`), stages `fig4/stage/{figure4_ablation_2026-09-23,figure4_overlays}/`, writes
  `fig4/assembly/final/{cases_compare.csv,change_report.csv}`, and draws the three figures in an isolated copy.
  Self-test: re-scoring 32 cases (F2-L-S21, F3-H-S00, F3-H-S04, F3-H-S10; Fig 2 and Fig 3 endpoints, new stages and
  all 8 registered S10 rows) from the published masks reproduced all six published tables byte for byte and the four
  reference caches byte for byte; the isolated figure copy rebuilt all three published PDFs byte for byte
  (`fig4/VALIDATION.md`).

## Files

- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/scripts/republish/` - copies of `republish/fig4/bin/` and `assemble.sh` as of this report.
- `cmp/` - per-case comparison tables and censuses cited above.
