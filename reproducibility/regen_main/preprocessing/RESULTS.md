# Preprocessing for Figures 2–4 on main: settings, byte comparisons, and what the republish uses

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/regen_main/preprocessing/` (for example `bisect_transitions.py`, `bisect_zatt.sh`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/`.

**Status: final (2026-10-27, 23:40 PDT).** This folder settles the preprocessing half of the Figure 2–4 republish.
**The republish itself is the mask regeneration run by the shared scheduler. It does not regenerate preprocessing:
it reads the published preprocessed stacks as frozen inputs, pinned by sha256 (§A).** Nothing in this folder has to
run for the republish.

Area: preprocessing for Figures 2–4. Four cohorts: F2-L and F2-H (Figure 2 and Figure 4), F3-L and F3-H (Figure 3 and
Figure 4). GPU 0 only, one job at a time, each job gated on ≥ 16 GB free. Nothing on F: was written.

**Code.**
- The republish tree is `/home/derekt/bfs_wt/roi-optout`: BFS PR #857 head `b93568b15`, which is main `f30b1d277`
  plus one commit.
- That commit adds `seg_roi_extend_dim_edges` (segmentation only) and its registry row.
  `git diff --stat f30b1d277 b93568b15 -- bfs2/preprocessing bfs2/io bfs2/api.py bfs2/adapters bfs2/utils bfs2/types`
  is empty.
- `bfs2/preprocessing/crop.py` imports `detect_roi_connected_components`, `detect_roi_gpu`,
  `detect_xy_bbox_mip_otsu`, `_object_count_z_bounds` and `_bandpass_blob_z_bounds` from `roi_detection`. #857
  changes none of them; it changes only `detect_roi_smart`, which preprocessing never calls.
- **Preprocessing on `b93568b15` is therefore the code of `f30b1d277`.** The final-pin runs (§C, from 22:12) ran on
  `roi-optout`. The earlier runs ran on `/home/derekt/bfs_wt/main_repro` at `f30b1d277`.
- Every receipt asserts `bfs2.__file__` lies inside the tree under test, and records the HEAD and `git status`.

## Answer in brief

With the final pins (§B), main + #857 regenerates the published stage images as follows. "Byte" means the TIFF file
is byte-identical. "Voxel" means the pixel arrays are identical and only the TIFF `ImageDescription` tag differs
(§4.5). The scenes are three per cohort.

| Cohort (figures) | raw | br (black ref) | br_atten (z-attenuation) | restored (denoise) |
|---|---|---|---|---|
| F2-L (Fig 2 low, Fig 4) | byte | byte | byte | **no**: GPU arithmetic, mean \|Δ\| 1.9–2.2 ADU |
| F2-H (Fig 2 high, Fig 4) | byte | **no**: the published run subtracted one BR frame, a reader bug fixed by #111; no setting restores it | voxel on the published br; not chained, because br differs | **no** |
| F3-L (Fig 3 low, Fig 4) | byte | byte | voxel | **no**: GPU arithmetic, mean \|Δ\| 0.12–0.29 ADU, as close as the original code re-run here |
| F3-H (Fig 3 high, Fig 4) | byte, once `crop_z_scatter_fallback=False` | byte | byte, once 2 more knobs are set | **no**: GPU arithmetic, mean \|Δ\| 0.12–0.27 ADU |

- **Every difference is traced to a named commit (§4).** Each one is a deliberate change with a stated rationale, and
  none is an unintended regression.
- **Most can be pinned away.** A CSV written before a parameter existed silently gets the new default on main. The
  final pins set 8 parameters back to the old behaviour, and they reproduce raw, br and br_atten byte- or voxel-exactly
  (§B, §C, §3).
- **Two cannot be pinned away.**
  - The F2-H black reference is a bug in the published run, and main's fixed reader cannot reproduce it.
  - The denoise output is not bit-reproducible, even on the code that made it. Re-run in WSL, each cohort's own
    commit gives mean \|Δ\| 0.08–0.33 ADU against the published stacks, because those were made with Windows
    CUDA/cuDNN/TensorRT builds.
- **Main is deterministic with the final pins.** The same pin and input give the same bytes in every stage. Eager
  denoise is deterministic only with `denoise_cudnn_benchmark=false`, which the pins now set (§3).
- **The two entry points agree.** `bfs batch` and the GUI path give byte-identical output for the same pin (§3).

## A. What the republish must do: use the published preprocessed stacks as frozen inputs

**Use every preprocessed stack Figures 2–4 read exactly as published.** Check them with:
```bash
sha256sum -c /home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/preprocessing/out/frozen_inputs.sha256   # 850 files, hashed 2026-10-27 20:51-21:11
```

`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/frozen_inputs.csv` has one row per file: cohort, scene, stage, channel, sha256, bytes, shape, and the
figure-record layers that read it. Those come from `F:/BFS_final_figures_20260921/study.json` (Figures 2 and 3) and
every `F:/BFS_figure4_ablation_20260923/jobs/*/project.json` (Figure 4, including its `ablation_h2b`/`ablation_caax`
br and br_atten inputs). Each row also records:

- the check against what `study.json` recorded at publication;
- the Figure 2 receipts' `input_sha256`;
- whether main regenerates it;
- the action.

- **Coverage.** All four stages (raw, br, br_atten, restored), scenes 0–24 and channels C0/C1 of every cohort, plus
  the 50 F2-H `Training/*_nuclei_train` copies that Figure 2 reads. That is 850 files and 234 GB, hashed in full on
  2026-10-27 (`hash_frozen_inputs.py`).
- **Every input is covered.** 650 of the 850 files are read by a figure record, and every preprocessed path any record
  names is in the list.
- **Nothing changed since publication.**
  - `study.json` records a size and mtime for 300 of the files, a sha256 for 100, or both: all are equal.
  - The Figure 2 receipts' `input_sha256` equals the file hash for all 100 Figure 2 inputs.
  - The 50 F2-H Training copies are byte-identical to the project's `preprocessed/` stage images (100 rows carry
    `identical_copy_of`).

**Why frozen inputs rather than regeneration.**
1. The restored (denoised) stage, which is the network input of every "restored" arm in Figures 2–4, cannot be
   regenerated bit for bit by any code on this machine (§4.4).
2. The published F2-H br, br_atten and restored stacks carry the single-frame black-reference bug (§4.3).
   Regenerating them on main would change the Figure 2 high-power inputs, which is a scientific change, not a
   reproduction.
3. Where main does reproduce a stage (raw/br/br_atten of F2-L, F3-L, F3-H; raw of F2-H), regeneration would give the
   same pixels, so the frozen copy loses nothing.

**What the paper's methods should say** (for the authors):
- The F2-H black-reference correction subtracted the first frame of the dark stack, not its median, because of the ND2
  reader bug fixed in #111 (`51cf1ed2d`, 2026-04-07). The difference is 2.4–2.6 ADU mean and ≤ 53 ADU max on the br
  stage.
- The published restored stacks were made on Windows GPU builds and match a WSL re-run of the same code only to
  ~0.3 ADU.

An optional job list for anyone who wants preprocessing regenerated on main anyway is in §D. It is **not** part of the
republish, and it is not queued.

## B. Final pins (main + #857), one per cohort

Each pin is the run's own as-run snapshot, byte-for-byte, except for the rows listed in the table. Rows that main
added after the run are appended with main's registry Stage/Description (`make_main_pin.py`, run from the
`roi-optout` root). The pins keep the original I/O and machine paths. `regen_cohort.sh` (via `make_project.py`)
changes only `raw`, `file_list_csv`, `project_root`, `br_path`, `cp3_python`, `cp3_env_path`, `gpu_device(s)`,
`gpu_slots_per_device` and `denoise_trt_cache_dir`, and lists each change in the project's `make_project.json`.

| Pin (`pins/`) | sha256 | Built from | Rows set (why) |
|---|---|---|---|
| `F2-L_main.csv` | `c86ddbb70486e95a…` | `F2-L_as_run_2.22.3_c5351fe1.csv` | `zatt_z_fit_end_auto=none`, `zatt_gain_taper=False`, `zatt_debris_mask=False`, `zatt_debris_clamp_fit_end=False`, `zatt_trust_crop_extent=False` (§4.1); `denoise_use_tensorrt=False`, `denoise_use_bfloat16=False`, `denoise_compile_model=False`, `denoise_cudnn_benchmark=false` (§4.4) |
| `F2-H_main.csv` | `3914a92b4bffde7b…` | `F2-H_as_run_restored_20260329_114406.csv` (the three F2-H snapshots have identical processing values) | `save_raw=true` (the raw run's value); the 5 z-attenuation rows; `denoise_use_tensorrt=False`, `denoise_cudnn_benchmark=false` |
| `F3-L_main.csv` | `b852bdaefa8bb3d1…` | `F3-L_as_run_B_restored_v2.8.0.csv` | the 5 z-attenuation rows; `denoise_use_tensorrt=False`, `denoise_cudnn_benchmark=false`. One pass replaces the published A-then-B pair: A and B differ only in denoise rows and in UI/state rows (`intensity_sample_count`, `preproc_output_folder`, `stages_completed`) |
| `F3-H_main.csv` | `9c626b65cfe3a7c0…` | `F3-H_logged_block_v2.30.1.csv` | `crop_z_scatter_fallback=False` (§4.2); `zatt_debris_clamp_fit_end=False`, `zatt_debris_area_max_um2=0` (§4.1); `denoise_cudnn_benchmark=false` (TensorRT was already off) |

The as-run pins (`*_as_run_*`, `F3-H_logged_block_v2.30.1.csv`) are kept beside them. §1b says how each was
recovered and proven.

`seg_roi_extend_dim_edges` is a segmentation parameter. Preprocessing never reads it, so it is not in these pins; the
figure workers' segmentation pins carry it.

## C. Byte comparison: final pins on the republish tree, chained from the raw ND2

Each cohort was run by the documented command, `regen_cohort.sh <cohort> <dir> <3 scenes> <entry>` (§D), on
`roi-optout` (`b93568b15`) from 22:12. Each run went from the raw ND2 (the local copy for F2-L, the FMS S3 URL for the
others) through all four stages, with that cohort's final pin and pinned file list, on GPU 0 with 2 slots. The output
was then byte-compared with the published stage images (`out/<cohort>_final_b93568b15.csv`; table
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/table_final_pins.md`). Projects: `/mnt/d/BFS_repro_main_20261027/preprocessing/<cohort>/final_b93568b15/`. Each
holds `DONE` (the sha256 of every output) and `run.log`.

| run | stage | ch | scenes | file-identical | voxel-identical | max abs diff (worst scene) | mean abs diff | fraction of voxels differing | Pearson r (min) |
|---|---|---|---|---|---|---|---|---|---|
| F2-L (`bfs batch`) | raw | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | raw | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | br | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | br | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | br_atten | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | br_atten | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L (`bfs batch`) | restored | C0 | S00,S08,S21 | 0/3 | 0/3 | 155 | 1.875 | 0.7992 | 0.9999997 |
| F2-L (`bfs batch`) | restored | C1 | S00,S08,S21 | 0/3 | 0/3 | 341 | 2.205 | 0.8117 | 0.9999999 |
| F2-H (GUI path) | raw | C0 | S22,S23,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-H (GUI path) | raw | C1 | S22,S23,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-H (GUI path) | br | C0 | S22,S23,S24 | 0/3 | 0/3 | 47 | 2.439 | 0.8155 | 0.9993748 |
| F2-H (GUI path) | br | C1 | S22,S23,S24 | 0/3 | 0/3 | 53 | 2.567 | 0.861 | 0.9978879 |
| F2-H (GUI path) | br_atten | C0 | S22,S23,S24 | 0/3 | 0/3 | 262 | 4.45 | 0.8097 | 0.9973864 |
| F2-H (GUI path) | br_atten | C1 | S22,S23,S24 | 0/3 | 0/3 | 170 | 3.627 | 0.8258 | 0.9952327 |
| F2-H (GUI path) | restored | C0 | S22,S23,S24 | 0/3 | 0/3 | 1.16e+04 | 93.63 | 0.558 | 0.9998519 |
| F2-H (GUI path) | restored | C1 | S22,S23,S24 | 0/3 | 0/3 | 1.044e+04 | 131.5 | 0.6198 | 0.9996173 |
| F3-L (GUI path, ND2 + scenes) | raw | C0 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | raw | C1 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | br | C0 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | br | C1 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | br_atten | C0 | S00,S14,S24 | 0/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | br_atten | C1 | S00,S14,S24 | 0/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L (GUI path, ND2 + scenes) | restored | C0 | S00,S14,S24 | 0/3 | 0/3 | 317 | 0.1224 | 0.1713 | 1 |
| F3-L (GUI path, ND2 + scenes) | restored | C1 | S00,S14,S24 | 0/3 | 0/3 | 207 | 0.2855 | 0.2941 | 1 |
| F3-H (`bfs batch`) | raw | C0 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | raw | C1 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | br | C0 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | br | C1 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | br_atten | C0 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | br_atten | C1 | S00,S01,S10 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-H (`bfs batch`) | restored | C0 | S00,S01,S10 | 0/3 | 0/3 | 235 | 0.1699 | 0.2127 | 1 |
| F3-H (`bfs batch`) | restored | C1 | S00,S01,S10 | 0/3 | 0/3 | 145 | 0.2003 | 0.1934 | 1 |

- **raw and br.** Byte-identical in every cohort, except F2-H br, which is the single-frame black-reference bug
  (§4.3). F3-H raw includes the crop: S00 and S10 again keep all 305 planes.
- **br_atten.** Byte-identical for F2-L and F3-H. Voxel-identical for F3-L, where only the TIFF `ImageDescription`
  differs (§4.5). For F2-H it differs, as it must, because its br differs. On the *published* F2-H br the same pin is
  voxel-identical (§3).
- **restored.** Not bit-identical anywhere.
  - **F3-L and F3-H** are at the level of the original code re-run in WSL: mean \|Δ\| 0.08–0.33 ADU, p99.99 ≤ 8,
    r = 1.0000000.
  - **F2-L** is 1.9–2.3 ADU (p99.99 ≤ 29). Its published stacks came from a default-precision (FP32/TF32) TensorRT
    engine that main cannot build. Eager fp32 is main's nearest backend; main's fp16 engine is 9–11 ADU (§4.4).
  - **F2-H** is 88–153 ADU, because its input br_atten differs (§4.3).
- **Timing.** The 3-scene wall times were F2-L 4.9 min (local ND2), F2-H 7.7, F3-L 17.4 and F3-H 22.2 (S3 reads).
- **F3-H exit code.** The F3-H runner exited 139 after completing (§D). The first version of `regen_cohort.sh`
  rejected that run because of a `grep -q` + `pipefail` bug, since fixed. Re-running the script skipped every stage,
  wrote `DONE` and left all 24 outputs byte-unchanged (DONE sha256 = compared sha256, 24/24).

## D. Commands to regenerate the preprocessed inputs on main

The inputs needed are listed in §1a: the raw ND2s (the local F2-L copy, or the FMS S3 URLs) and the three FMS
black-reference ND2s in `/mnt/d/BFS_repro_main_20261027/preprocessing/inputs/`.

**Headless (`bfs batch`).** `regen_cohort.sh` is the documented command, validated by §C:
```bash
R=/home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/preprocessing
CUDA_VISIBLE_DEVICES=0 bash $R/regen_cohort.sh F2-L <new project dir> all batch      # or 0,8,21 for chosen scenes
```

It does four things:
1. Builds the project from `pins/<cohort>_main.csv` and the pinned file list
   `fig4_ablation/paper_params/file_lists/<cohort>_file_list_*.csv`. The list carries the crop boxes the published run
   used; F3-H's list has none, so its crop is detected at preprocessing, as it was published.
2. Asserts `bfs2` imports from `BFS_TREE` (default `roi-optout`).
3. Runs, from the tree root:
   ```bash
   python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list_S….csv \
       --stages preprocess --output-dir <proj>
   ```
4. Writes `<proj>/DONE` (the sha256 of every stage image), but only when all of them exist. It exits 0 at once if
   `DONE` exists.

**Exit code 139.** Main's entry points sometimes segfault at interpreter teardown, after writing and
verifying every output. That happened in 4 of 9 main `bfs batch` runs here (all F3-H) and in 2 of 18 GUI-path runs. The script accepts rc 139 only when this attempt's log also holds
`preprocessing_total completed`. A scheduler that trusts the exit code alone will mark these runs failed.

**GUI path.** `regen_cohort.sh <cohort> <dir> <scenes> gui` runs `run_preprocess_main.py`. That script calls
`params_to_preprocess_request` + `api.run_preprocessing` exactly as the Preprocessing page's "Save & Run
Preprocessing" does (`pages/preprocessing.py`, `run_preprocessing_action`). By hand in the app:

1. `streamlit run BFS.py` from the tree root.
2. Sidebar → Project root → a new folder → **Create Project Dir**.
3. Parameters → **Import CSV…** (or drop the file on "Import Parameters CSV") → the project's
   `configs/processing_parameters.csv` that `regen_cohort.sh` (or `make_project.py`) wrote. It is the pin, with only
   the I/O and machine rows changed.
4. Load Data → input mode **CSV File of Paths** → the project's `paths_csv/file_list_S….csv`.
   - F3-L's published run used **Single Path** (the ND2) with scenes 0–24. That gives the same images, because the
     crop boxes come from `file_list_csv` either way.
   - **Do not press "Calculate Crop (This Scene)", "Calculate All Scenes" or "Crop (This File)".** The list already
     holds the published crop boxes, and Load Data keeps them. Re-detecting them on main changes the crop.
5. Preprocessing → **Save & Run Preprocessing**.

The click-through itself was not exercised tonight. The GUI-equivalent runner and `bfs batch` gave byte-identical
output for the same pin in all four stages (§3).

**Optional full regeneration (not part of the republish, not queued).**
`/mnt/d/BFS_repro_main_20261027/preprocessing/regen_preprocessing.jobs` is in the scheduler's TSV format (priority
900+). It holds one line per cohort with all 25 scenes, writes to `/mnt/d/BFS_repro_main_20261027/preprocessing/regen_full/<cohort>/`,
and logs to its `run.log`. Scaling the measured 3-scene wall times of §C (F2-L 4.9 min, F2-H 7.7, F3-L 17.4, F3-H 22.2)
to 25 scenes gives about 41, 64, 145 and 185 min. The three cohorts that read the ND2 over S3 are bound by the S3 read. The GPU estimate is
12 GB: 2 slots of eager CP3 denoise. The commands do not set `CUDA_VISIBLE_DEVICES`; the project pins
`gpu_device=0`, which is the first visible device.

---

# Evidence

## 0. What ran

- **Republish tree (final-pin runs, §C, and the last isolation runs):** `/home/derekt/bfs_wt/roi-optout` at
  `b93568b15` (#857), `git status` clean. Its preprocessing code equals `f30b1d277` (top of this file).
- **Main:** `/home/derekt/bfs_wt/main_repro` at `f30b1d277` (`v2.37.2-24`), `git status` clean. Python
  `/home/derekt/miniforge3/envs/bfs2-trt11/bin/python` (torch 2.14.1+cu132, TensorRT 11.1.0.106, numpy 2.5.4,
  tifffile 2026.9.20), always run from the checkout root; every receipt records `bfs2.__file__`, the HEAD and
  `git_clean`. CP3 denoise subprocess: `cp3_python=/home/derekt/miniforge3/envs/bfs2-cp3/bin/python`
  (cellpose 3.1.1.3, torch 2.14.1+cu132, TensorRT 11.1.0.106).
- **Entry points, as the published runs used them.** F2-H, F2-L and F3-L were GUI runs; F3-H was headless
  (`Mode: CLI (headless)` in its logs, 25 one-row `bfs batch` runs).
  - GUI-equivalent: `run_preprocess_main.py` calls `params_to_preprocess_request` + `api.run_preprocessing`
    exactly as `pages/preprocessing.py:3592` does on main (file-list input for F2-H/F2-L, ND2 + scene list for
    F3-L's single-path mode).
  - Headless: `python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <file list> --stages preprocess --output-dir <proj>`
    from the checkout root (F3-H). The same command is the `bfs batch` equivalent for every cohort.
  - Old commits: `run_preprocess_legacy.py` builds `PreprocessRequest(...)` field by field as the 2.8.0/2.22.3
    GUI pages did (they did not call the adapter), from detached worktrees `/home/derekt/bfs_wt/bisect_preprocessing_<sha>` (all 47 removed after use).
- **GPU:** `CUDA_VISIBLE_DEVICES=0`, one job at a time, each job gated on ≥ 16 GB free.
- **TensorRT:** main's denoise built one engine into `/mnt/d/BFS_repro_main_20261027/preprocessing/trt_cache/`
  (`denoise_cyto3_c1_b8_224x224_fp16_v4.plan` + `.timing`, built 16:47 in run F2-L/run1) and **loaded** it in every
  later main run. No engine in a shared cache was written.

## 1. Where the settings, inputs and code came from

### 1a. Inputs that still exist (the original paths mostly do not)

| Item | Original path in the run records | Status 2026-10-27 | Used here |
|---|---|---|---|
| F2-L raw ND2 | `\\allen\aics\lumenoid\assay_optimization\data\3500008568_Nikon1_20260501\3500008568_20260501_25_5.nd2` | present, 103,129,694,208 B (also FMS `b86a8816…`) | robocopy to `D:\…\inputs\F2-L_nd2\` |
| F2-H / F3-H raw ND2 (same file) | `\\allen\programs\allencell\data\proj0\643\…\3500008161_20251118_Nikon1_25.23_40.6.nd2` | UNC copy gone; FMS `f9bb3a26…` on S3, 255,885,279,232 B | read from S3 (as F3-H's own run did) |
| F3-L raw ND2 | `\\allen\programs\allencell\data\proj0\886\…\3500008161_20251118_Nikon1_3.15_40.6.nd2` | UNC copy gone; FMS `0f9671e4…` on S3 | read from S3 |
| Black references | `\\allen\aics\microscopy\PRODUCTION\OpticalControl\BlackReference\Nikon1\br_<date>\…` | **folder emptied 2026-10-12** | FMS copies: `br_20251118_Nikon1.nd2` (`28ffb93d…`, S3), `br_20251119_Nikon1.nd2` (`e61d077c…`, S3), `br_20260428.nd2` (`292c5b60…`, `\\allen\programs\…\74a\…`) |

The FMS copies were found with the file-explorer-service (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/fes_lookup.txt`; a search of C:, D:, E:, F: for `br_*.nd2` found none, only `br_median_*.npz` caches, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/local_br_file_search.txt`).
**Each FMS black reference reproduces the archived BR caches exactly**: main's `load_br_all_channels`
median of every channel equals `br_median_*.npz` in every project cache that holds it, including the
caches the published runs wrote or read (`out/br_median_*.out`).

### 1b. Settings and code per cohort

Run windows, logs and snapshots are those of `fig4_ablation/paper_params/preprocessing/INDEX_preprocessing.json`;
this work added the code identity and the F3-H exact block.

| Cohort | Settings (pin in `pins/`) | Code | How the code was identified |
|---|---|---|---|
| F2-L | `F2-L_as_run_2.22.3_c5351fe1.csv` (= Fig 4 pin `f285dd13…`; equals the run log's 639-value block) | `c5351fe1` (provenance_run JSON) | **Re-run at c5351fe1 in WSL: all 18 raw/br/br_atten images (3 scenes × 2 channels × 3 stages) file-sha256-identical to the published ones** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-L_legacy_c5351fe1_raw_br_bratten.csv`) |
| F3-L | `F3-L_as_run_A_raw_br_bratten_v2.8.0.csv`, `F3-L_as_run_B_restored_v2.8.0.csv` (= Fig 4 pins) | `v2.8.0` = `52c2ffbab` | provenance says 2.8.0 / no commit and `cp3_env_path=C:\dev\BFS2_main_2.8.0_WinInstaller\BFS\.venv-cp3`; all 170 `bfs2/*.py` in that install's site-packages hash to the blobs of tag v2.8.0 (0 mismatches), newest file = install time |
| F3-H | `F3-H_logged_block_v2.30.1.csv` — rebuilt from the run log of scene 0 (693 values; `build_pin_from_log.py`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/build_pin_F3-H.out`). The 25 logs differ only in `scene`; the pin leaves `scene` blank (the file list's `scene_index` supplies it) | `v2.30.1` = `5c3108eeb` | `cp3_env_path=C:\dev\BFS2_2.30.1_3.13\BFS\.venv-cp3`; all 267 installed files match tag v2.30.1 |
| F2-H | three snapshots, `F2-H_as_run_{raw,br_bratten,restored}_*.csv` (= Fig 4 pins). Their processing values are identical; they differ only in file lists, worker counts and `save_raw` | dev branch `claude/refactor-state-management-I4Dt5` in `C:\dev\bfs2_refactor-state-management-I4Dt5\BFS` | see below |

**F2-H code (no provenance record exists).** The evidence, all read-only:
- the three logs carry `seg_model_* = C:\dev\bfs2_refactor-state-management-I4Dt5\BFS\models\…`;
- that checkout's byte-code was compiled at the exact run starts: `raw_extraction.cpython-313.pyc`
  2026-03-28 23:20:02.62 (raw run logged 23:20:02.61), `black_reference.cpython-313.pyc` 2026-03-29
  09:43:51.06 (br run logged 09:43:50.89) (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-H_devcheckout_mtimes.out`);
- its reflog puts HEAD at `c8c7989` for both of those runs and at `2005f29` for the 11:44 restored run;
  `black_reference.py` was saved at 09:43:05 and committed in `342a93c` at 09:52, i.e. the br run ran
  uncommitted code that `342a93c` then recorded. `z_attenuation.py` and `io/remote_file_utils.py` were never
  modified in that checkout (mtime = checkout time 2026-03-26 08:37), so they equal every commit of the branch;
- all these commits exist in the BFS object store on `origin/claude/refactor-state-management-I4Dt5`.
The separately installed `C:\dev\BFS2_3.13_WInInstaller` (bfs2 2.0.0 wheel, installed 2026-03-24 14:48)
equals commit `91e3d0a6f` file-for-file, but nothing ties the F2-H runs to it.

**Records that carry no settings:** the stage TIFFs' tags hold only `{"shape": …, "axes": "ZYX"}` and
`Software: tifffile.py`; `float_stats*.json` hold statistics only; `configs/detected_crops.csv` (F3-H) has
no scene column and 29 rows for 25 scenes, so it cannot be matched to scenes.

### 1c. The recovered settings reproduce the published images on the code that made them

Re-running each cohort's pinned CSV at its own commit (WSL, GPU 0, `run_preprocess_legacy.py` for GUI runs,
that commit's own `bfs batch` for F3-H) and byte-comparing with the published stage images:

| Cohort | Commit | raw | br | br_atten | restored | Output |
|---|---|---|---|---|---|---|
| F2-L S00/S08/S21 | `c5351fe1` | 6/6 file-identical | 6/6 | 6/6 | (TensorRT run, §4.4) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-L_legacy_c5351fe1_raw_br_bratten.csv` |
| F3-L S00/S14/S24 | `v2.8.0` | 6/6 file-identical | 6/6 | 6/6 | tolerance only: mean \|Δ\| 0.08–0.33, p99.99 5, max ≤ 317 of 65535, r = 0.99999999 | `out/F3-L_legacy_v2.8.0_*.csv` |
| F3-H S00/S01/S10 | `v2.30.1` (`bfs batch`) | 6/6 file-identical (incl. the auto-detected crop) | 6/6 | 6/6 | tolerance only: mean \|Δ\| 0.12–0.28, p99.99 ≤ 7, max ≤ 135, r = 0.99999999 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F3-H_legacy_v2.30.1.csv` |
| F2-H S24 | raw `c8c7989`; br/br_atten `342a93c` (on the published raw); restored `2005f29` and `efdaf51` (on the published br_atten) | 2/2 file-identical | 2/2 | 2/2 | tolerance only, both commits give the same bytes: mean \|Δ\| 0.31, p99.99 ≤ 6, max ≤ 172, r = 0.99999999 | `out/F2-H_legacy_*.csv` |

So for all four cohorts the settings question is closed for raw, br and br_atten: the pins are the settings, byte for byte. (`c8c7989` itself cannot run the F2-H br stage here — it stops with `BR image (880, 895) does not match raw stack (385, 397)` and still reports success; `342a93c` is the commit that recorded the 09:43 working tree, and it reproduces the published br and br_atten.) The
restored (denoised) stage is not bit-reproducible even on the original code: the published runs used
Windows CUDA/cuDNN/TensorRT builds that this machine's WSL environments do not have (§4.4).

## 2. Main (f30b1d277) re-run from the raw ND2s, chained, with the AS-RUN pins (before the final pins)

Three stacks per cohort, all four stages, both analysed channels (C0 = 488 CAAX/cyto, C1 = 640 H2B; F2-L also
C3 for raw). Figure 2 reads C1; Figure 3 reads C0 (+ the C1 sibling for the cell models); Figure 4 reads C1
for F2 and C0 for F3. Per-image rows (file sha256 of both, pixel sha256, voxels differing, max/mean/p99.99
|Δ|, z-range of the differences, Pearson r) are in `out/<cohort>_run1*.csv`. "voxel-identical" means the
pixel arrays are equal; "file-identical" means the TIFF files are byte-equal (they always were when the
pixels were — the writer is unchanged).

| run | stage | ch | scenes | file-identical | voxel-identical | max abs diff (worst scene) | mean abs diff | fraction of voxels differing | Pearson r (min) |
|---|---|---|---|---|---|---|---|---|---|
| F2-L | raw | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L | raw | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L | raw | C3 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L | br | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L | br | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-L | br_atten | C0 | S00,S08,S21 | 0/3 | 0/3 | 645 | 6.116 | 0.4942 | 0.9623308 |
| F2-L | br_atten | C1 | S00,S08,S21 | 0/3 | 0/3 | 12 | 0.2424 | 0.1951 | 0.9984552 |
| F2-L | restored | C0 | S00,S08,S21 | 0/3 | 0/3 | 3.052e+04 | 427.4 | 0.9635 | 0.9633021 |
| F2-L | restored | C1 | S00,S08,S21 | 0/3 | 0/3 | 1.051e+04 | 294.2 | 0.9203 | 0.9965173 |
| F3-L | raw | C0 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L | raw | C1 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L | br | C0 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L | br | C1 | S00,S14,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F3-L | br_atten | C0 | S00,S14,S24 | 0/3 | 0/3 | 13 | 0.1098 | 0.1002 | 0.9993132 |
| F3-L | br_atten | C1 | S00,S14,S24 | 0/3 | 0/3 | 664 | 7.505 | 0.6036 | 0.7589667 |
| F3-L | restored | C0 | S00,S14,S24 | 0/3 | 0/3 | 6968 | 23.27 | 0.3481 | 0.9996744 |
| F3-L | restored | C1 | S00,S14,S24 | 0/3 | 0/3 | 6.536e+04 | 1415 | 0.6924 | 0.6329095 |
| F3-H | raw | C0 | S00,S01,S10 | 1/3 | 1/3 (2 shape differs) | 0 | 0 | 0 |  |
| F3-H | raw | C1 | S00,S01,S10 | 1/3 | 1/3 (2 shape differs) | 0 | 0 | 0 |  |
| F3-H | br | C0 | S00,S01,S10 | 1/3 | 1/3 (2 shape differs) | 0 | 0 | 0 |  |
| F3-H | br | C1 | S00,S01,S10 | 1/3 | 1/3 (2 shape differs) | 0 | 0 | 0 |  |
| F3-H | br_atten | C0 | S00,S01,S10 | 0/3 | 0/3 (2 shape differs) | 905 | 28.81 | 0.6088 | 0.8822515 |
| F3-H | br_atten | C1 | S00,S01,S10 | 0/3 | 0/3 (2 shape differs) | 9 | 0.2526 | 0.2016 | 0.9999515 |
| F3-H | restored | C0 | S00,S01,S10 | 0/3 | 0/3 (2 shape differs) | 2.871e+04 | 869.7 | 0.3274 | 0.9264548 |
| F3-H | restored | C1 | S00,S01,S10 | 0/3 | 0/3 (2 shape differs) | 1130 | 30.45 | 0.375 | 0.9999291 |
| F2-H | raw | C0 | S22,S23,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-H | raw | C1 | S22,S23,S24 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| F2-H | br | C0 | S22,S23,S24 | 0/3 | 0/3 | 47 | 2.439 | 0.8155 | 0.9993748 |
| F2-H | br | C1 | S22,S23,S24 | 0/3 | 0/3 | 53 | 2.567 | 0.861 | 0.9978879 |
| F2-H | br_atten | C0 | S22,S23,S24 | 0/3 | 0/3 | 6786 | 10.5 | 0.85 | 0.9589683 |
| F2-H | br_atten | C1 | S22,S23,S24 | 0/3 | 0/3 | 182 | 4.061 | 0.8297 | 0.9949626 |
| F2-H | restored | C0 | S22,S23,S24 | 0/3 | 0/3 | 5.904e+04 | 793.2 | 0.5567 | 0.952239 |
| F2-H | restored | C1 | S22,S23,S24 | 0/3 | 0/3 | 1.044e+04 | 299.1 | 0.6193 | 0.9981034 |

Projects: `/mnt/d/BFS_repro_main_20261027/preprocessing/{F2-L,F2-H,F3-L,F3-H}/run1/` (F3-L: run A with
the raw/br/br_atten pin, then run B with the restored pin in the same project, as the published runs did).
Commands:
```bash
cd /home/derekt/bfs_wt/main_repro            # every python runs from the checkout root
PY=/home/derekt/miniforge3/envs/bfs2-trt11/bin/python
R=/home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/preprocessing
# GUI-equivalent (F2-L, F2-H: file list; F3-L: ND2 + scenes)
CUDA_VISIBLE_DEVICES=0 $PY - <proj> <proj>/paths_csv/file_list_S0_S8_S21.csv < $R/run_preprocess_main.py
CUDA_VISIBLE_DEVICES=0 $PY - <proj> <S3 url of the 3.15 ND2> 0,14,24 < $R/run_preprocess_main.py
# headless (F3-H) — also the `bfs batch` equivalent for the others
CUDA_VISIBLE_DEVICES=0 $PY -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/<list>.csv --stages preprocess --output-dir <proj>
```
`make_project.py` writes `<proj>/configs/processing_parameters.csv` from a pin, changing only I/O and
machine keys (`raw`, `file_list_csv`, `project_root`, `br_path`, `cp3_python`, `cp3_env_path`,
`gpu_device(s)`, `denoise_trt_cache_dir`); each project's `make_project.json` lists every changed key with
its old and new value.

The main `bfs batch` F3-H run exited with status **139 (segfault) after** all three rows had written and
verified their outputs; two z-attenuation-only GUI-path runs on main also exited 139 after printing their
successful RESULT line (`/mnt/d/BFS_repro_main_20261027/preprocessing/chain2.log`, A and B). The v2.30.1
`bfs batch` run exited 0. Outputs were complete in all three cases; it does not affect any comparison here,
but a batch that reports 139 after success will look failed to a scheduler.

## 3. Determinism, entry-point parity and stage isolation

**Isolating a stage.** A project is seeded with copies of the *published* upstream stage images (`seed_stages.sh`).
Skip-if-exists leaves them alone, so only the next stage runs, on main. Each run's `seeded_sha256.txt` was re-checked
unchanged afterwards (F3-L, F2-H and F3-H z-attenuation runs checked; the others as in the previous pass).

**Determinism and parity** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/table_determinism.md`):

| run | stage | ch | scenes | file-identical | voxel-identical | max abs diff (worst scene) | mean abs diff | fraction of voxels differing | Pearson r (min) |
|---|---|---|---|---|---|---|---|---|---|
| main TensorRT fp16 (same engine), run 2 vs run 1 | raw, br, br_atten, restored | C0, C1 | S00,S08,S21 | 24/24 | 24/24 | 0 | 0 | 0 |  |
| main eager fp32, cuDNN benchmark on, run 2 vs run 1 | restored | C0 | S00,S08,S21 | 0/3 | 0/3 | 56 | 0.2284 | 0.235 | 1 |
| main eager fp32, cuDNN benchmark on, run 2 vs run 1 | restored | C1 | S00,S08,S21 | 0/3 | 0/3 | 99 | 0.874 | 0.6852 | 1 |
| main eager fp32, **cuDNN benchmark off**, run 2 vs run 1 | restored | C0 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| main eager fp32, **cuDNN benchmark off**, run 2 vs run 1 | restored | C1 | S00,S08,S21 | 3/3 | 3/3 | 0 | 0 | 0 |  |
| `bfs batch` vs GUI path (main, same as-run pin) | raw, br, br_atten, restored | C0, C1 | S00,S08,S21 | 24/24 | 24/24 | 0 | 0 | 0 |  |

- **Eager denoise without the pin is not deterministic.** The CP3 runner sets `torch.backends.cudnn.deterministic =
  False` and `cudnn.benchmark = denoise_cudnn_benchmark` (default true), so cuDNN autotuning picks convolution
  algorithms per run.
- **Turning autotuning off is enough.** With `denoise_cudnn_benchmark=false` (now in every final pin), two eager runs
  are byte-identical.
- **A TensorRT engine is deterministic for a fixed plan.**
- **Whether eager is closer to the published stacks does not depend on autotuning** (table below).

**F3-H uses the selfcal recast, so it was checked separately** (chain9). `F3-H_main.csv` was run on the published
br_atten (seeded) and compared with the chained final run, whose br_atten is byte-identical to the published one.
The restored stacks are byte-identical, 6/6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F3-H_final_pin_denoise_rep_vs_chained.csv`). With the final pins,
main is deterministic in every stage, for both recast modes used here (constant: F2-L, F2-H, F3-L; selfcal: F3-H),
and across entry points: the F2-L final `bfs batch` run equals the seeded GUI-path runs byte for byte
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-L_final_vs_iso_nobench.csv`).

**Z-attenuation on the published br** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/table_zatt_isolation.md`):

| run | stage | ch | scenes | file-identical | voxel-identical | max abs diff | mean abs diff |
|---|---|---|---|---|---|---|---|
| F2-L, main defaults (as-run pin) | br_atten | C0 / C1 | S00,S08,S21 | 0/3 / 0/3 | 0/3 / 0/3 | 645 / 12 | 6.116 / 0.2424 |
| F2-L, main + 5 z-attenuation rows | br_atten | C0, C1 | S00,S08,S21 | 6/6 | 6/6 | 0 | 0 |
| F3-L, main + 5 z-attenuation rows | br_atten | C0, C1 | S00,S14,S24 | 0/6 (`ImageDescription` only, §4.5) | 6/6 | 0 | 0 |
| F2-H, main + 5 z-attenuation rows | br_atten | C0, C1 | S22,S23,S24 | 0/6 (`ImageDescription` only) | 6/6 | 0 | 0 |
| F3-H, main + `zatt_debris_clamp_fit_end=False` + `crop_z_scatter_fallback=False` (chained, `bfs batch`) | br_atten | C0 / C1 | S00,S01,S10 | 0/3 / 0/3 | 0/3 / 0/3 | 438 / 35 | 0.25–2.71 |
| F3-H, `F3-H_main.csv` (adds `zatt_debris_area_max_um2=0`) on the published br | br_atten | C0, C1 | S00,S01,S10 | 6/6 | 6/6 | 0 | 0 |

The same chained F3-H run (`F3-H/main_candidate_pin`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F3-H_main_candidate_pin.csv`) gives raw and br
byte-identical on all 3 scenes, including S00 and S10, whose Z extent #788 had changed. The crop row alone fixes the
crop.

**Denoise on the published br_atten** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/table_denoise_isolation.md`):

| run (same input: the published br_atten) | ch | max abs diff | mean abs diff | Pearson r (min) |
|---|---|---|---|---|
| F2-L, **c5351fe1** (the code that made it, its own TensorRT builder, TRT 11.1 in WSL) | C0 / C1 | 86 / 84 | 0.236 / 0.327 | 1.0 |
| F2-L, main TensorRT fp16 (default) | C0 / C1 | 1033 / 1078 | 9.27 / 11.25 | 0.999994 |
| F2-L, main eager fp32, cuDNN benchmark on (two runs) | C0 / C1 | 145–176 / 276–296 | 1.88 / 2.41–2.43 | 0.9999997 |
| F2-L, main eager fp32, cuDNN benchmark off (final pin) | C0 / C1 | 155 / 341 | 1.875 / 2.205 | 0.9999997 |
| F2-H, main TensorRT fp16 (as-run pin; TRT unset → main default on) | C0 / C1 | 2812 / 1533 | 3.82 / 3.53 | 0.9999997 |
| F3-L, main TensorRT fp16 (as-run pin; TRT unset → on) | C0 / C1 | 4002 / 2368 | 1.45 / 3.42 | 0.9999996 |
| F3-H, main eager fp32 (pin had TRT off), cuDNN benchmark on | C0 / C1 | 264 / 100 | 0.175 / 3.98 | 0.9999966 |
| F3-H, `F3-H_main.csv` (cuDNN benchmark off) | C0 / C1 | 235 / 145 | 0.170 / 0.200 | 1.0 |
| for scale: the code that made each cohort, re-run in WSL (§1c) | | ≤ 317 | 0.08–0.33 | 0.99999999 |

- **F3-H with autotuning on.** Five of its six images are at the 0.1–0.3 ADU level. S10 C1 is the exception: mean
  \|Δ\| 11.4, signed −11.4. Its selfcal background mode came out 0.0195 against 0.0197 in the v2.30.1 re-run, and
  `out_min` came out 0.0855 against 0.0851 (run logs). The selfcal recast turns that small shift in the float
  output's histogram mode into an 11-ADU offset.
- **The shift is run-to-run arithmetic, not a code change.** With the final pin (`denoise_cudnn_benchmark=false`), the
  same scene gives mode 0.0197 and `out_min` 0.0851, the v2.30.1 values. Its mean \|Δ\| drops to 0.23 ADU (§C), and
  all six F3-H images are at 0.12–0.27 ADU.

## 4. Every difference, its commit, and whether it was intended

**Method: the z-attenuation bisect.**
- Per-commit runs of the F2-L S08 chain, denoise off, with the as-run pin (`bisect_zatt.sh`, `bisect_transitions.py`).
  Each commit's br_atten pixel hash was compared with the previous commit's and with the published one.
- Every first-parent main commit from `c5351fe1` to `f30b1d277` that touched `z_attenuation.py` was walked. Where a
  merge changed the output, the merged branch was walked commit by commit: PR #533 (10 commits) and PR #764
  (14 commits).
- The summaries are `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/bisect_transitions_F2-L.out`; the raw rows are `out/bisect_F2-L_S8_{firstparent,pr533,pr764}.csv`.
- Raw and br stayed equal to the published images at every commit tested.
- **The 47 detached bisect worktrees `/home/derekt/bfs_wt/bisect_preprocessing_<sha>` were removed** (about 21:55, all clean,
  none in use). The per-commit outputs stay in `/mnt/d/BFS_repro_main_20261027/preprocessing/bisect/`.

### 4.1 Z-attenuation (every cohort; br_atten and therefore restored)

On first-parent main the output changes **only** at merge `4a2487bac` (PR #533, 2026-07-16) and at squash
`23abf21e9` (PR #764, 2026-09-26). Inside them, these commits change it:

| Commit | Message (abridged) | Rows that restore the old behaviour | Effect |
|---|---|---|---|
| `5fbc5ded9` 2026-07-14 (PR #533) | occupancy z_fit_end + boundary taper, "so the out-of-focus slices above the objects are no longer boosted" | `zatt_z_fit_end_auto=none`, `zatt_gain_taper=False` | F2-L C0, C1 |
| `81fa67747` 2026-07-14 (PR #533) | z-atten occupancy fixes (background-robust noise; taper skipped at Z-1) | same | F2-L C0, C1 |
| `d8cf2a4cc` 2026-07-15 (PR #533) | occ_floor default 0.0005 → 0.01 | (moot once `zatt_z_fit_end_auto=none`) | F2-L C0 |
| `7ba8695cc` 2026-07-15 (PR #533) | mask compact apoptotic/mitotic objects from the fit signal ("default-on") | `zatt_debris_mask=False` | F2-L C0, C1 |
| `ae1bb772b` 2026-07-15 (PR #533) | trust the object-count crop Z extent (`zatt_trust_crop_extent`, default True) | `zatt_trust_crop_extent=False` | F2-L C0 |
| **`b877958b2`** 2026-09-11 (PR #764) | "z-attenuation debris masking, modality detection, path parity": clamps z_fit_end to the deepest non-debris slice (`zatt_debris_clamp_fit_end`, default True) and sizes the debris mask in µm² (`zatt_debris_area_max_um2`, default 20 µm² ≈ 763 px at 0.162 µm, superseding the 60 px `zatt_debris_area_max`) | `zatt_debris_clamp_fit_end=False`; and where the debris mask is on (F3-H), `zatt_debris_area_max_um2=0`, which falls back to the 60 px value | F2-L C0 max \|Δ\| 71 → 645, C1 changes; F3-H both rows |

- **How `b877958b2` was found.** It is the only commit of PR #764's 14 that changes the F2-L output
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/bisect_F2-L_S8_pr764.csv`: every later commit gives the same pixel hash).
- **F3-H needs only the PR #764 rows.** Its code (2.30.1) already contained PR #533, and its pin carries those rows at
  their 2.30.1 values (debris mask on). With the clamp off, main still differed (mean 0.25–2.7 ADU); adding
  `zatt_debris_area_max_um2=0` made all 6 images byte-identical (§3).
- **Intended.** Each commit message states the new behaviour as the goal, and each adds a registry parameter whose
  default turns it on.
- **The fix is in the pin, not the code.** What breaks reproducibility is only that a CSV written before a parameter
  existed silently gets the new default.

### 4.2 F3-H crop Z extent (2 of 3 scenes)

- **What differs.** Main crops S00 to z 0–241 and S10 to z 0–177. 2.30.1, and the published stacks, kept all 305
  planes. X/Y are identical, and S01 is identical in all three axes.
- **Cause: PR #788 (`348fb7d24`, 2026-09-27).** Its body says "#540 crop: Band-pass Z fallback, **only** when the
  object count spans the whole stack … `crop_z_scatter_fallback=False` restores the old behaviour". Main's log shows
  exactly that path ("Object-count Z-extent covers the FULL stack … Band-pass blob Z-extent: Z[0:241] of 305").
- **Intended.**
- **Fixed in the pin.** With `crop_z_scatter_fallback=False`, main logs "Object-count Z-extent override: Z[0:253] ->
  Z[0:305]", and raw and br are byte-identical on all 3 scenes (`F3-H/main_candidate_pin`).

### 4.3 F2-H black reference (F2-H only; br, and everything after it)

- **What the published images did.** The published F2-H `BROffsetCorrected_Crop` images subtract **the first frame
  (z = 0) of the black-reference stack**, not its median.
  - On S22, S23 and S24, `raw − pub` equals BR frame 0 at 100% of unclipped pixels in both channels, and no other
    frame matches.
  - The median of 305 frames and the mean match at only 13% (`f2h_br_frame0_check.py`,
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-H_br_frame0_check.out`).
- **Why.** The code that made them (`342a93c`, re-run here, byte-identical) read `br_20251118_Nikon1.nd2` as T=1, C=2,
  **Z=1**, so its "median projection" was one frame (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-H_br_median_at_commit.out`).
- **The fix: PR #111 (`51cf1ed2d`, 2026-04-07, "fix(io): parse ND2 timepoints/Z for single-scene files").** It makes
  the same file read as Z=305. The commit before it (`eb25cbb85`) reads Z=1; `51cf1ed2d` reads Z=305
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/F2-H_br_reader_bisect.out`).
- **Intended bug fix.** The published F2-H stage images carry the bug.
  - On main the br stage differs by at most 47–53 ADU, mean \|Δ\| 2.4–2.6 ADU, on 82–86% of voxels.
  - **No main setting reproduces it.**
- **Effect downstream.** On the *published* br, main + the 5 z-attenuation rows reproduces br_atten voxel for voxel
  (§3). Everything after br differs only because br differs.
- **Republish:** frozen inputs (§A).
- F2-L, F3-L and F3-H were preprocessed after the fix; their BR stages are byte-identical on main.

### 4.4 Denoise (every cohort; restored)

1. **Not bit-reproducible even on the original code.**
   - Every cohort's restored stage, re-run on its own commit in WSL, differs from the published one by GPU arithmetic
     only: mean \|Δ\| 0.08–0.33 ADU, r = 0.99999999 (§1c).
   - That includes F2-L at `c5351fe1` with its own TensorRT builder, which (like the published run) builds a
     default-precision engine under TensorRT 11: mean 0.24–0.33, max ≤ 86.
   - The published runs used Windows builds (torch 2.11.0+cu130 in the 2.8.0 install; 2.12.1+cu132 in the 2.30.1
     install and in the conda env `cp3_3.13`; TensorRT 11.0 for F2-L) that cannot run here.
2. **Backend default changed.**
   - `denoise_use_tensorrt` defaulted to False and is absent from the F2-H and F3-L pins. `c7a9e5de9` (PR #717,
     2026-08-27, "feat(config)!: default TensorRT on") made it True, so main denoises those cohorts with a TensorRT
     fp16 engine where the published runs used eager PyTorch.
   - **Intended.** Fix in the pin: `denoise_use_tensorrt=False`.
3. **F2-L's published engine was not what its file name says.**
   - The 2.22.3 builder (`trt_compile._set_precision_flag`) asks TensorRT for BF16/FP16 builder flags with `getattr`.
     TensorRT 11 has neither (the `cp3_3.13` env had tensorrt 11.0.0.114 from 2026-06-12), so it builds a
     default-precision FP32/TF32 engine.
   - The plan the run used, `…\denoise_cyto3_trt\…\denoise_cyto3_c1_b8_224x224_bf16.plan` (built 2026-06-23 18:22,
     the only plan in that cache before the run), is 27.3 MB. That is the size of fp32 weights (the model file is
     26.6 MB; main's fp16 plan is 14.4 MB).
   - Main exports an fp16 graph instead (TensorRT 11 is strongly typed; `TRT_ENGINE_VERSION` 4) and disables bf16
     under TensorRT (`7a314b4a7`, PR #767).
   - Main cannot build an fp32 TensorRT engine. The nearest main setting is eager fp32: mean \|Δ\| 1.9–2.4 against
     9.3–11.3 for main's fp16 engine (§3), so the final pin turns TensorRT off.
   - **This is a backend difference, not platform noise.** The code that made F2-L, with its own builder, gets
     0.24–0.33.
4. **Determinism.** Main's eager path autotunes cuDNN unless `denoise_cudnn_benchmark=false` (§3). The final pins set
   it; the published runs had it on.
   - With it off, main gives the same restored bytes run after run (F2-L 3 runs, F3-H 2 runs).
   - For F3-L and F3-H it is as close to the published stacks as their own code re-run here (§C).

### 4.5 TIFF `ImageDescription` on br_atten (F3-L, F2-H: voxel-identical, not byte-identical)

- **What differs.** v2.8.0 (F3-L) and the F2-H dev build wrote `ImageDescription = {"shape": […], "axes": "ZYX"}` into
  each br_atten TIFF. Main writes none. The pixels, compression (zstd), predictor, strip layout and page count are
  identical.
- **Cause: PR #440 (`70adbbdba`, 2026-06-10).** It made the streaming z-attenuation writer pass `metadata=None`,
  because "every chunk became its own series and imread() silently returned only the first z_apply_chunk slices".
- **Intended bug fix.**
- **No effect on any figure.** It changes no pixel, so no network input. F2-L (2.22.3) and F3-H (2.30.1) were written
  after it and are byte-identical.

## 5. Files

In `/home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/preprocessing/`:

- **`pins/`**: the four final pins `*_main.csv` (§B) and the as-run pins they were built from.
- **`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/`**: every comparison CSV (one row per image: both sha256, pixel sha256, voxels differing, max/mean/p99.99
  \|Δ\|, z-range, Pearson r, signed mean), the tables `table_*.md`, the bisect CSVs and the evidence `.out` files.
  It also holds `frozen_inputs.csv`, `frozen_inputs.sha256` and `published_stage_sha256.tsv` (§A).
- **Scripts:**
  - `regen_cohort.sh`: the regeneration command (§D).
  - `make_project.py`, `make_main_pin.py`.
  - `run_preprocess_main.py`: the GUI path. `run_preprocess_legacy.py`: old commits.
  - `seed_stages.sh`: stage isolation.
  - `compare_stage.py`, `compare_cohort.py`, `compare_pending.sh`, `summarize.py`: byte comparisons.
  - `hash_frozen_inputs.py`, `build_frozen_manifest.py`: the frozen-input manifest.
  - `bisect_zatt.sh`, `bisect_transitions.py`.
  - `br_median_*.py`, `f2h_br_frame0_check.py`, `build_pin_from_log.py`, `compare_zfit.py`.

In `/mnt/d/BFS_repro_main_20261027/preprocessing/`:

- every run project, with its configs, `make_project.json`, receipts and `run.log`;
- the chain scripts `chain*.sh` and their logs;
- `inputs/`: the local ND2 copies;
- `trt_cache/`;
- `frozen_inputs/`;
- `regen_preprocessing.jobs`.
