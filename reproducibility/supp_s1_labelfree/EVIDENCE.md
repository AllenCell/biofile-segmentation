# Figure S1 guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

**Re-running these checks.** Every script is in `verification/` and reads its inputs read-only. The
figures-repo scripts run from a checkout of bfs-paper-figures at PR #8's head (`958e372ae927`) as the
working directory, through its locked `uv` environment, synced with `uv sync --frozen --extra images` (staging
needs scikit-image, and a plain sync would remove it for the other guides). Call the `*.sh` scripts with `bash`:
a fresh clone does not keep the executable bit. The `python3 -I` scripts use only the standard library. Each `*.out` file is the output of the run
cited here, made on 2026-10-27 in WSL on DT100426 with `CUDA_VISIBLE_DEVICES=""`.

Each line gives a claim from `README.md`, then the file or command that verified it. "Figures repo" means
that checkout.

## Figure and build
- The workflow chain is `supp_figure_1.py` → `related_supplements.render(1)` → `label_free_structure.matched_views`
  → `src/bfs_figures/workflows/figures/supp_figure_1.py`, `library/related_supplements.py`.
- The published PDF and AI are the same bytes, `59064c66…`, and the SVG is `82f6115d…`. This was checked
  in both the read-only review copy of the published files and the figures repo → `sha256sum`, `tier1.out`.
- It is provenance v22, built 2026-10-27 at `995c91b`, and reads 15 inputs →
  `figures/provenance/supp_figure_1.json`, `figures/PROVENANCE.md`.
- `BUILD.json` records git blob ids, not sha256, and they match the committed files → `git hash-object figures/supp_figure_1.pdf`
  (`7f9209e9…`, equal to `BUILD.json`).
- The rebuild PDF/AI is byte-identical, twice after a plain `uv sync --frozen` (Python 3.13.12), and once more on
  2026-10-27 after `tier1.sh` was changed to `uv sync --frozen --extra images` (uv's Python 3.13.14, 49 s). The SVG
  skeleton is identical with the date masked and the random ids renamed, and the 15 embedded PNGs are
  byte-identical → `tier1.sh` → `tier1.out` (which now holds the last run); `svg_compare.py`.
- The SVG differences are `<dc:date>` and uuid-style element ids (`clip-path="url(#pf2f794aa3a)"` against
  `#p3ebbbf743d`) → a plain `diff` of the two SVGs, then `svg_compare.py` before and after id canonicalisation
  (the first version, without canonicalisation, failed on the ids alone).
- The build environment was Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2 and pillow 12.3.0; `uv.lock` is
  `fa624b00…` → `tier1.out`.
- The build takes 36–60 s → `time` on the first build, plus `tier1.out` ("build seconds: 60").
- `matched_views` raises on a scene/timepoint mismatch, the XY masks use alpha 0.5, the scale bars are
  10 µm (overview) and 2 µm (detail), and z index 45 is 13.5 µm → `label_free_structure.py`,
  `tom20_label_free.json` (`z_index`, `spacing_zyx_um`), `metadata.json` (`scale_bar_um`).
- The figures-repo tests for S1's data pass: `test_label_free_and_tom20_are_same_scene_and_physical_crop`,
  plus the platform-output tests in the same suite → `pytest.out`. The command, from the figures checkout, is
  `uv run --frozen python -m pytest -q -p no:cacheprovider -rA tests/test_label_free_structure.py tests/test_platform_outputs_review.py tests/test_lattice_rerun_review.py`.
  It is the one the clean-shell re-check ran: the same 7 `PASSED` lines and `7 passed`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/s1_pytest.out`). `pytest.out` keeps only the `PASSED` lines and the final count of
  that output. The filter that trimmed it was not saved.

## Frozen assets and their sources
- All 11 F: sources match the size and sha256 recorded in `tom20_label_free.json` and `metadata.json` →
  `s1_restage.py` → `s1_restage.out` (section 1).
- All 18 frozen assets match the hashes their JSON records → `s1_restage.out` (section 2).
- Re-staging with the figures repo's own `stage_tom20_label_free.main()` and
  `stage_figure1_examples.stage_structures()` (with `DEST` redirected) gives **18/18 `.npz` byte-identical**,
  a byte-identical `tom20_label_free.json`, and the three structure entries of `metadata.json` equal field
  by field → `s1_restage.out` (sections 3–4), 54 s.
- The counts (42 / 59 instances, the voxel totals, and Nellie 1,925 / 1,863 / 37) are fields of the
  re-staged JSON, which equals the frozen JSON → `tom20_label_free.json`, `metadata.json`, `s1_restage.out`.
- Nellie's input `…-ch0.ome.tif` is array-equal to the denoised C1 T0001. The labels file has 1,925 IDs
  and 379,496 voxels, its OME sizes are 0.16 / 0.16 / 0.3, its Creator is tifffile 2026.9.9, and it carries
  no version string → `nellie_input.py` → `nellie_input.out`.
- The staging scripts write into `data/platform_examples/` → `DEST = ROOT / "data/platform_examples"` in
  `scripts/stage_figure1_examples.py`, and the imported `DEST` in `stage_tom20_label_free.py`.

## Runs, parameters and environments
- The three run receipts are matched to the pinned CSVs: each run's `extra_params` equals its snapshot,
  with zero differing keys for the two preprocessing runs and only `_seg_allow_compartment_split` for the
  segmentation run. The four 13:2x snapshots share sha256 `5b4c7b6d…` → `s1_params.py` → `s1_params.out`.
- The `paper_params/*.csv` are byte copies of those snapshots → `paper_params/SHA256SUMS` against `sha256sum` of
  the F: files. **Correction (2026-10-27):** the first version said "with LF line endings", from `file`, which
  does not report line endings here. They have CRLF endings (728–729 lines each, `grep -c $'\r$'`), and
  `paper_params/.gitattributes` (`*.csv -text`) keeps git from converting them →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/gitattributes_check.out`.
- The segmentation settings (cpdino/cpdino, cellprob 0, flow 0, min sizes 100/200, `3d_flows`, downsample 2,
  anisotropy 1.846, `nuclei_by_cell`, `boundary_mode none`, TRT on, the two overrides) and bfs2 2.34.0 on
  Windows with no git commit → `s1_params.out`.
- The run windows and stages of the preprocessing runs → `s1_params.out`, and the receipt `summary_metrics`.
  Run 2's window comes from its receipt's `started_at` / `completed_at`.
- The file write times fall inside those windows → `s1_timeline.sh` → `s1_timeline.out`.
- Crop Z 0:71 / Y 31:772 / X 42:743; BR file and C1-only channel filter; Z-model exp; selfcal
  `out_max=0.9386`; CP3 TensorRT unavailable; label-free input `Raw_Crop`; run-3 rescale `(0,5.0)/(0,4.36)`;
  the two LF checkpoints and plans; skip-if-exists in run 3 → `s1_log_extract.py` → `s1_log_extract.out`.
  Run 1's first label-free rescale (`-0.704…`), run 2's rescale (`0.6949…`), z-attenuation restricted to 488,
  and the BR channel filter were read from the same JSONL with a timestamp-window filter during this session.
- The segmentation log: cpdino loaded from `C:\Users\derekt\.cellpose\models\cpdino` (archived at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/cpdino`), cached plans `cpdino_c1/c2_b32_384x384_fp16.plan`,
  per-compartment `flow3D_smooth=0`, and for T0001 "45 input nuclei -> 42 distinct output labels" plus
  "59 -> 59 matched cell objects". `mask_harmonization completed … timepoint=T0001` follows them; the
  61-cell lines are T0002 → `s1_log_extract.out`, plus the window dump read in session.
- The 2.34.0 venv: 302/304 `bfs2/*.py` equal both RECORD and `v2.34.0`, and `folder_naming.py` and
  `napari_viewer.py` differ → `venv_vs_tag.py` → `venv_vs_tag.out`.
- Those two files are byte-identical to `ba24b6827`, which is not an ancestor of `origin/main`, and the
  patched files' mtime is 2026-09-12 → `git show ba24b6827:<path> | sha256sum`, `git merge-base --is-ancestor`,
  `git branch -r --contains ba24b6827`, `ls --full-iso`.
- `v2.34.0` is `f809f08c6` → `git log -1 v2.34.0`.
- The venv package versions (cellpose 4.2.1.1, torch 2.12.1+cu132, tensorrt 10.16.1.11, monai 1.6.0,
  nellie 1.0.4; CP3 cellpose 3.1.1.3) → the `*.dist-info` directory names in both venvs.
- Model, weight and engine sha256 (cpdino, the LF checkpoints and plans, `denoise_cyto3`, MegaSeg
  `last.ckpt`, the cpdino plans, the receipts and the log) → `model_hashes.out` (plain `sha256sum`). The
  mtimes come from `ls --full-iso`. **Fixed 2026-10-27:** two of its lines named `tom20_label_free.json` and
  `metadata.json` inside a per-agent copy of the figures repo, so `sha256sum -c` failed on any other machine
  (`../verification_all/SUMMARY.md`, row `s1_10`). Those two lines now live in `figrepo_hashes.sha256` with
  repository-relative paths (`data/platform_examples/…`, checked from a figures checkout at 958e372ae927), and
  `model_hashes.out` keeps the 12 workstation paths on C: and F:. Both pass `sha256sum -c` →
  `model_hashes_check.out`.
- MegaSeg `last.ckpt` is epoch 750, step 48,815 → `megaseg_epoch.py` → `megaseg_epoch.out`.
- MegaSeg's receipt fields (runner `800ed2ad…`, code `b71fe6e2…`, checkpoint `bd9ebc62…`, settings, device,
  14.09 s, 970,853 voxels) → `metadata.json` `inference_provenance`, the same as `first_timepoint_receipt.json`
  and `request.json` on F:. The runner in the figures repo hashes to `800ed2ad…`, and the venv's
  `megaseg_prediction.py` still hashes to `b71fe6e2…` → `sha256sum`.
- The MegaSeg runner defaults and its output folder → `scripts/run_tom20_megaseg.py` (`add_argument` lines),
  and the output path in the receipt.
- The raw ND2 and BR paths → `request_params.input_path` and `extra_params.br_path` in the preprocessing
  receipts, plus `paths_csv/file_list_20260922_150745.csv`.
- The raw files are not reachable → `ls /mnt/allen/...` (no such file), and a `find` of `/mnt/f` and
  `/mnt/d` to depth 4 for `3500008832*.nd2` and `br_20260622*.nd2` (nothing found).
- No Nellie record → `grep -i nellie` over `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str/logs/*`: no hit in the 09-22 JSONL. The hits are
  in the 09-24 JSONL files and the MegaSeg log (`nellie_unchanged`), all written after the Nellie outputs.
  No receipt records a Nellie run.
- The GUI widget events appear in the same log → `ON_CHANGE: … widget` lines, for example at 2026-09-22T16:06:18.
- The release manifest has 0 rows for `3500008832` / `Tom20` and 15 `committed_render_input` rows →
  `csv` over `release/manifests/by-figure/supp_figure_1.csv`.

## Not checked
- Re-running any GPU step: preprocessing, label-free prediction, cpdino segmentation, MegaSeg or Nellie.
- Whether the two `ba24b6827` files change any output.
- Rendering on another OS, font set or matplotlib version.

## Run it yourself (2026-10-27)
- Every pinned file equals its source (5/5): the three run snapshots and `megaseg_source_processing_parameters_20260922.csv`
  byte for byte, the file list after CRLF→LF → `verification/run_it_yourself/check.sh`, `check.out`,
  `paper_params/SOURCES.tsv`. The MegaSeg CSV is the runner's `source_processing_parameters.csv` on F:, whose
  sha256 `67506af7…` is the receipt's `source_config` hash → `first_timepoint_receipt.json`.
- The MegaSeg runner reads `<project>/configs/processing_parameters.csv`, the denoised C1 T0001 and the Nellie
  labels (it checks their shape), refuses existing outputs, and writes `segmented/structure_megaseg_denoised/<scene>/`
  → `scripts/run_tom20_megaseg.py` at 958e372ae927. The GUI's MegaSeg path is
  `structure_segmentation` → `run_megaseg_segmentation` → `MegasegPredictor` (`bfs2/segmentation/` at `f30b1d277`).
- The segmentation pin has `seg_structure_enable=true`, `seg_structure_model=megaseg`, both input sources
  `Label-Free` and `tp` 1–100; the run snapshots have structure segmentation off → a `csv` read of the pins.
  `bfs batch` runs structure segmentation when `seg_structure_enable` is true → `bfs2/cli.py` lines 5629–5814 at `f30b1d277`.
- The raw ND2 answers an HTTP HEAD at its FMS S3 URL with 75,098,226,688 bytes and ETag
  `"3f387185f8ad3c96a817698d749ebec9-8953"` → `../fig2_h2b/verification/run_it_yourself/nd2_s3.py`, `nd2_s3.out`.
  The file was not downloaded or hashed.
- 7 `tune analyze` runs on main, 0 errors; the 3 against the S3 list read the ND2 metadata and report no issues →
  `check.out`.
- Not done: no BFS stage, MegaSeg or Nellie was run.

## BFS main 1f79d49aa (2026-11-12)
Claims of the README section "Status on BFS main 1f79d49aa". All checks are CPU, read only, made in WSL on DT100426
with `CUDA_VISIBLE_DEVICES=""` while a GPU benchmark ran; no BFS stage, CLI command or test was run.
- Published PDF `59064c66…` and the two JSON records identical on figures `958e372`, `main` (`b9e05d5`), #29 (`db44e24`)
  and #30 (`5895d72`); `data/platform_examples/` unchanged between them; provenance v33 on `main` and v34 on #30 →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/main_1f79d49aa/s1_main_checks.out` §4 (`git show`, `git diff --stat`).
- PR #8 merged as `915f840` on 2026-10-28 → `git log --merges origin/main` of the figures repo; `958e372` is an ancestor
  of `main` (`git merge-base --is-ancestor`).
- The 2026-11-11 rerun: commit, environment, GPU, step times → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/RUN_INFO.json`,
  `receipts\steps.tsv`, `receipts\env_compat_20261111T16*.json`. Its `run_s1.sh` differs from the archived one only in
  paths, `HEAD_EXPECTED` and `unset S1_SCHED_GPUS`; `make_params.py`, `cp3_python`, `receipt.py`,
  `run_tom20_megaseg.py` and `compare.py` have the archived sha256 → `diff` and `sha256sum` of both copies.
- Against the published run: OK 71 / DIFF 118 / MISSING 0 / INFO 27, the T0001–T0006 mask lines, MegaSeg and the
  display limits → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/compare_compat/compare.out` (sections C–H).
- Against the 2026-10-31 rerun: 605 identical / 400 different preprocessing files by folder, 200 masks different, the
  MegaSeg mask identical → `compare_vs_oct30\{preprocessed,segmented,megaseg}.{txt,csv}`, grouped in
  `s1_main_checks.out` §5.
- Engine plan sizes, the shared TensorRT/torch/Cellpose versions and engine version v8 → `s1_main_checks.out` §6 and
  the `*_meta.json` beside each plan. The engine-build code changed only by the import wrapper →
  `git diff df2b8ce56 1f79d49aa -- bfs2/preprocessing/lf_trt_compile.py bfs2/segmentation/trt_compile.py
  bfs2/utils/trt_cache.py` (§7, and the diff read in full).
- Fresh rebuild changes outputs, same engine and timing-cache replay do not (S10 C on Beaker v2.40.0) →
  `D:\BFS_regen_beaker_20261108\posts\s10c_segment_1.out`. A saved `.timing` is replayed with
  `ERROR_ON_TIMING_CACHE_MISS` → `bfs2/utils/trt_cache.py::build_with_timing_cache` at `1f79d49aa`.
- The v2.40.0 Beaker routes: workloads, delivery folders, "post 1 exited 1" →
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md` and `regen_state.json`; the robocopy failure →
  `D:\BFS_regen_beaker_20261108\posts\s1_megaseg_1.out` and `D:\BFS_regen_checks_20261108\_logs\2026-11-08_s1_megaseg_v2.40.0__workstation_checks__s1_compare.robocopy.log`;
  the comparison → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_runs/2026-11-08_s1_megaseg_v2.40.0/workstation_checks/s1_compare/compare/compare.out`.
- Commit effects: #872 → `git show fe77caf1f`; #900 → `git diff df2b8ce56 1f79d49aa -- bfs2/preprocessing/z_attenuation.py`
  (the changed block is inside `if extent_authoritative and debris_mask and debris_clamp_fit_end`); #902 → `git show
  c19af91cd` ("blank by default, so nothing changes unless it is set"); the compat rows → `pins_check.out`.
- The pins, MegaSeg CSV and compat CSVs on the `1f79d49aa` registry → `verification/main_1f79d49aa/pins_check.py` →
  `pins_check.out`. That the unregistered `seg_nellie_label_level` and `track_use_features` are read nowhere →
  `git grep -c '\b<key>\b' 1f79d49aa -- 'bfs2/*.py'` (no hit).
- `batch`, its flags, and `tune` on `CSVParityBFS2CLI` → `git show 1f79d49aa:bfs2/cli_parity.py` (`def batch`,
  `self.tune = self._base.tune`) and `bfs2/cli.py` (`def batch(... force: bool = False)`, `TuneCommands.analyze`,
  `_source_to_folder`).
- `SHA256SUMS` 4/4, sources 5/5, `model_hashes.out` 12/12 → `s1_main_checks.out` §1–3.
- The release manifest now lists the TOM20 sources → `git show origin/main:release/manifests/by-figure/supp_figure_1.csv`
  (36 rows, 21 naming `3500008832` or `Tom20`); `git log -S 3500008832_20260623_F7_10.nd2` gives `b26cd26` and `10423d3`.
- The #29 stager and the run folder it reads → `git show origin/feat/stage-all-figures:scripts/stage_s1_from_run.py`;
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/handoff.csv`.
- Not checked: `s1_restage.py` on figures `main` or #29; `bfs tune analyze`; the Track/Segment pages; any GPU step.
