# Figure S1 (label-free and structure segmentation): one TOM20 acquisition, T0001

**Dataset.** One Nikon acquisition of live cells with a transmitted-light channel and TOM20.

| Item | Value |
|---|---|
| Acquisition (original container) | `\\allen\programs\allencell\data\proj0\0b2\280\366\a62\182\dba\a48\128\e9d\faa\8b\3500008832_20260623_F7_10.nd2` (424 timepoints × 2 channels × 71 z; scene 0 "F7") |
| Black reference | `\\allen\aics\microscopy\PRODUCTION\OpticalControl\BlackReference\Nikon0\br_20260622\br_20260622.nd2` |
| Channels | C0 = `TL740` (brightfield), C1 = `488` (TOM20), from `channel_name_map` in the receipts |
| Scene / timepoint shown | `3500008832_20260623_F7_10_S0`, T0001 |
| Saved crop | Z 0:71, Y 31:772, X 42:743 of the 2048 × 2048 field, so 71 × 741 × 701 voxels (`configs\detected_crops.csv`) |
| Voxel (z, y, x) µm | 0.3, 0.1625, 0.1625 (`voxel_z_um`, `voxel_xy_um` in the receipts) |
| Project folder | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` in WSL; read-only) |

Neither ND2 can be reached from this workstation's WSL (`/mnt/allen` is empty), and no receipt of the published run
records their size or sha256. Both are public on S3 (open issue 1).

- **The black reference** was downloaded and hashed on 2026-10-30. Its medians equal the published run's.
- **The raw ND2 is still not hashed.**

Every file the figure was built from downstream of them is hashed below. The whole chain was rerun on BFS main
`df2b8ce56` on 2026-10-31 ([Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)), and again on BFS main
`1f79d49aa` (v2.41.0) on 2026-11-11. Neither rerun is published. The current status is in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

**Figure.** bfs-paper-figures PR #8 (`docs/manuscript-review-sync`, head `958e372ae927`; merged on 2026-10-28 as
`915f840`). The provenance named below is as of 2026-10-27. Figures `main` (`b9e05d5`) carries the same PDF bytes
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).

- Workflow `src/bfs_figures/workflows/figures/supp_figure_1.py` calls `related_supplements.render(1)`,
  which calls `library/visualize/label_free_structure.matched_views`.
- Published artwork: `figures/supp_figure_1.pdf` and `.ai` (the same bytes), sha256
  `59064c66e46a87320f7643eb75402c03869dbb391848d827738085dcf582f695`. This is provenance version 22,
  built 2026-10-27 at figures commit `995c91b` (`figures/provenance/supp_figure_1.json`).
- `figures/supp_figure_1.svg`: sha256 `82f6115d3c0902863908082654bd3ad0efef383ad91e624e792cf67d91816cd2`.

**What the figure shows.** These are workflow examples from one field, not an accuracy comparison
(legend: "not a paired accuracy comparison"). No score, reference or annotation enters S1.

## Regenerate: three tiers

- **Figures repository:** [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
  `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` (`FIGREPO_COMMIT`). Tier-1 commands run in `$FIGREPO` as
  `uv run --frozen --extra images bfs-figures <target>` ([setup](../QUICKSTART.md#1-set-up-once)).
- **Inputs:** under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`); raw acquisitions from their S3/FMS URLs
  ([`fetch_raw.py`](../fetch_raw.py)). [QUICKSTART.md](../QUICKSTART.md#3-every-display-item-three-tiers) has the same
  rows for every display item.
- **How to read the rest of this guide.** It was written on the workstation. The folders it names are given at
  their VAST location; a path that still begins with a drive letter is a workstation folder that was not archived,
  and no tier reads it. `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/<folder>` stands for a folder split across the figure group's kinds of subfolder.
  Commits of the earlier figures repository (`958e372`, `4955410`, `b9e05d5`, `3cc50a8` and others) and hashes of
  published files given for dates before 2026-11-16 record past checks; they are not instructions. Recorded outputs
  are cited at their VAST path under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. Sections that call the
  route from raw data "tier 2" use the earlier two-tier split; in the table below that route spans tiers 2 and 3.

| Item | Tier 1: committed tables (CPU) | Tier 2: processed outputs on VAST | Tier 3: full reprocessing |
|---|---|---|---|
| Figure S1 | `bfs-figures supp-figure-1`, 26 s; with the comparison: `verification/tier1.sh` | `verification/s1_restage.py` (CPU, 18 npz) and the `supp_figure_1` stager, from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1` (the complete rerun, with the Nellie label), `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1` (the `1f79d49aa` rerun and its `handoff.csv`; files byte-identical to another archived copy are not repeated) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` (the source files of the published panels) | Headless or Beaker `s1_run1`, `s1_run3`, `s1_segment`, `s1_megaseg`; the ND2 and black reference from S3. The MegaSeg checkpoint is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/dev/megaseg_checkpoint` |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/supp_figure_1.pdf` = `.ai` | `59064c66e46a87320f7643eb75402c03869dbb391848d827738085dcf582f695` |

## Where every element comes from

All frozen inputs are in `data/platform_examples/` of the figures repo. S1 reads 15 of its files, listed in
`figures/provenance/supp_figure_1.json`.

| Row / column | What is drawn | Frozen file | Source on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` | Staged by |
|---|---|---|---|---|
| 1, left | Brightfield, native XY plane z index 45 (45 × 0.3 = 13.5 µm), full 741 × 701 field, display 15201–55440 | `tom20_label_free_brightfield_xy.npz` | `preprocessed\Raw_Crop\<scene>\<scene>_C0_T0001.tif` | `scripts/stage_tom20_label_free.py` |
| 1, centre | Predicted nuclear (blue) and cell (gold) fluorescence, rendered as volumes with one shared camera | `tom20_label_free_{nuclei,cells}_volume.npz` | `preprocessed\LabelFree_Crop\<scene>\<scene>_C2_T0001.tif` (nuclei), `_C3_T0001.tif` (cells) | same |
| 2 and 3, left | Same plane of the predicted channel, with the instance labels at 50% opacity | `tom20_label_free_{nuclei,cells}_xy.npz` (`image` + `labels`) | `LabelFree_Crop` C2/C3 + `segmented\LabelFree_Crop_3d_flows\<scene>\<scene>_C{2,3}_T0001_cp_masks.tif` | same |
| 2 and 3, centre | Instance surfaces of all 42 nuclei and 59 cells | `tom20_label_free_{nuclei,cells}_3d.npz` | the two `_cp_masks.tif` | same, through `stage_instance_surfaces` |
| 1, right | Denoised TOM20, overview (71 × 512 × 512, Y 114:626, X 94:606) and detail (30 × 74 × 74 at Z 19:49, Y 319:393, X 219:293) | `tom20_overview_volume.npz`, `tom20_detail_volume.npz` | `preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\<scene>\<scene>_C1_T0001.tif` | `scripts/stage_figure1_examples.py::stage_structures` |
| 2, right | MegaSeg semantic mitochondria masks in the same overview and detail | `megaseg_{overview,detail}_3d.npz` | `segmented\structure_megaseg_denoised\<scene>\<scene>_C1_T0001_megaseg_masks.tif` | same |
| 3, right | Nellie mitochondria instances (1,863 IDs in the overview, 37 in the detail) | `nellie_{overview,detail}_3d.npz` | `preprocessed\…Denoised_Crop\<scene>\nellie_output\nellie_necessities\<scene>_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif` | same |
| cameras, crops, limits | elevation 30°, azimuth −60°, roll 12°; detail anchored on Nellie ID 387 (the label whose box centre is nearest 50% Z / 50% Y / 35% X) | `tom20_label_free.json`, `metadata.json` | — | both scripts |

`matched_views` refuses to render unless the label-free rows and the three TOM20 entries name the same
scene and timepoint. `tests/test_label_free_structure.py` checks the same thing.

## Step by step

### 0. Environments

| Use | Platform | Environment |
|---|---|---|
| Preprocessing, label-free prediction, label-free segmentation, MegaSeg | Native Windows 11 (`DT100426`), 2× NVIDIA RTX PRO 5000 Blackwell | venv `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`: Python 3.13.13, bfs2 **2.34.0** wheel (`git_commit` not recorded), torch 2.12.1+cu132, cellpose 4.2.1.1, tensorrt 10.16.1.11, monai 1.6.0, nellie 1.0.4. **Two files differ from the 2.34.0 wheel** (see below). |
| Denoise (Cellpose 3 subprocess) | same | `C:\dev\BFS2_2.34.0_3.13\BFS\.venv-cp3`: cellpose 3.1.1.3, torch 2.12.1+cu132. The log says TensorRT was not installed there, so denoise ran eager PyTorch. |
| Nellie | unknown | **Not recorded** (open issue 2). |
| Staging and figure build | WSL Ubuntu | figures repo `uv` environment from `uv.lock` (sha256 `fa624b0053ad6047…`). Re-checked here: Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, pillow 12.3.0; staging adds the `images` extra (scikit-image 0.26.0, tifffile 2026.8.23, imagecodecs 2026.8.16, scipy 1.18.1). |

**The 2.34.0 venv is not a clean 2.34.0 install.** Of the 304 `bfs2/*.py` files in its RECORD, 302 match both
the RECORD and `git show v2.34.0:<path>` (`f809f08c6`). The other two were replaced on 2026-09-12, ten days
before these runs:

- `bfs2/utils/folder_naming.py`
- `bfs2/visualization/napari_viewer.py`

Both are byte-identical to commit `ba24b6827` ("open a flat single-scene mask folder in napari"). That commit
is on `origin/feat/tiff-folder-lattice-pipeline`, not on `origin/main`. The patch adds a stage-input folder
resolver and the napari loader. No mask values are computed in either file, and every run below passed
explicit input overrides. So it plausibly does not change the S1 data, but nobody has tested that.

### 1. Preprocessing (two runs, 2026-09-22)

Both runs read the ND2 and wrote into `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str/preprocessed`. Each run's
`request_params.extra_params` equals, key for key, the project CSV snapshot written when it started. Those
snapshots are pinned in `paper_params/` as byte copies. They have CRLF line endings, as BFS wrote them, and
`paper_params/.gitattributes` keeps git from converting them (which would break `paper_params/SHA256SUMS`):

| Run | Receipt (`performance_reports\provenance_run\3500008832_20260623_F7_10\`) | Pinned CSV | Writes what S1 reads |
|---|---|---|---|
| `run_20260922_151550_979159aa`, 15:15:50–15:31:29 | `provenance_preprocess_run_20260922_151550_979159aa.json` (`db92d4e0…`) | `processing_parameters_20260922_151550.csv` (`2736a46206e91275…`) | `Raw_Crop` C0 T0001 (15:16:54) and the denoised C1 T0001 (15:26:21) |
| `run_20260922_155909_2033dd10`, 15:59:09–16:05:00 | `provenance_preprocess_run_20260922_155909_2033dd10.json` (`5e9276cd…`) | `processing_parameters_20260922_155909.csv` (`b137afa0…`) | `LabelFree_Crop` C2/C3 T0001 (15:59:16–17) |

What run 1 did, from its log (`logs\bfs2_20260922_150456.jsonl`, sha256 `e95d397a…`):

- **Crop.** Auto-crop on brightfield C0, 115% of the ROI: Z 0:71, Y 31:772, X 42:743.
- **Black reference.** Image-mode subtraction (`blackref_mode=image`) with `br_20260622.nd2`, applied to
  C1 only.
- **Z-attenuation.** C1 only, `zatt_z_model=exp`, time model `auto`, which resolved to `exp`.
- **Denoise.** Cellpose 3 `denoise_cyto3`, method `selfcal`, input `BROffsetCorrected_AttenuationCorrected_Crop`.
  The log records `out_max=0.9386 out_min(k=3.0)=0.0370` for the scene. It places the Cellpose model folder
  at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/Users/derekt/.cellpose/models` (its `denoise_cyto3_trt` cache is there). The `denoise_cyto3` file
  in that folder hashes to `2d787291…` now (mtime 2026-03-03), but the log does not name the weights file
  itself.

Run 1 also ran a label-free prediction, with rescale `{0: (-0.704, 0.165), 1: (-0.503, 0.749)}`. Run 2
(`run_20260922_154955_0fde6271`, 15:49:55–15:57:36) ran it again with `{0: (0.0, 0.695), 1: (0.0, 4.360)}`.
Run 3 is the one whose files survive: every `LabelFree_Crop` file is dated 15:59–16:05. In run 3, raw and
black reference hit skip-if-exists, and z-attenuation and denoise were skipped because their outputs existed.

What run 3's label-free prediction used:

- Input: `Raw_Crop` (brightfield).
- Rescale: constant, `{0: (0.0, 5.0), 1: (0.0, 4.360016822814941)}`.
- Model variant `Nikon_40x_WI_l1grad_boundary`, checkpoint-only DynUNet. Both weights files were hashed now
  (mtime 2026-09-10):

  | Output | Checkpoint | sha256 | Cached TensorRT FP16 plan |
  |---|---|---|---|
  | cell (C3) | `cell\c_l1gbdice_nogate_epoch092.ckpt` | `5ea96286…` | `lf_cell_16x256x256_fp16_b4_v5.plan` (`15dcbc2c…`) |
  | nuclei (C2) | `nuclei\n_l1gb_nogate_epoch090.ckpt` | `0c02e196…` | `lf_nuclei_64x160x160_fp16_b4_v5.plan` (`8ebc0438…`) |

### 2. Label-free nuclear and cell segmentation (2026-09-24)

There is one receipt, `provenance_run\3500008832_20260623_F7_10_S0\provenance_segmentation_run_20260924_132653_79cd0e1d.json`
(sha256 `79eb9980…`). It records run 13:26:53–13:27:24, `success: true`, bfs2 2.34.0 on Windows.
Its parameters equal the project snapshot `paper_params/processing_parameters_20260924_132637.csv`
(sha256 `5b4c7b6d794a6954…`), apart from the internal key `_seg_allow_compartment_split`, which exists only
in the receipt. The snapshots written at 13:21:08, 13:26:25 and 13:26:30 have the same bytes.

| Setting | Value |
|---|---|
| Models | built-in `cpdino` for both nuclei and cells (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/Users/derekt/.cellpose/models/cpdino`, sha256 `fad0dda2…`, hashed now, mtime 2026-06-21) |
| Inputs | `nuclei_input_override` = LabelFree_Crop C2 T0001, `cyto_input_override` = C3 T0001 |
| Method | `3d_flows` for both, `downsample=2`, anisotropy 1.846 (0.3 / 0.1625), ROI on |
| Thresholds | cellprob 0 and flow threshold 0 for both. min_size is 100 for nuclei and 200 for cells. The log's per-compartment line reads `flow3D_smooth=0`. |
| Harmonization | `relabel_mode=nuclei_by_cell`, `boundary_mode=none` |
| Engine | TensorRT FP16 plans `F:\Tom20_str\.trt_cache\…\cpdino_c1_b32_384x384_fp16.plan` (nuclei, `31fdac85…`) and `cpdino_c2_b32_384x384_fp16.plan` (cells, `814a24d0…`). These were built 2026-09-22 and loaded from cache. |

For T0001, the log records harmonization taking 45 input nuclei to 42 distinct output labels, and 59 matched
cell objects. The saved masks hold exactly 42 and 59 labels. Both mask files are dated 13:27:24, inside the
run window. The receipt stores no output hashes. Their current hashes are frozen in `tom20_label_free.json`
and match the files on F:. A second receipt ran T0002 at the same time, which is why the log interleaves two
timepoints.

### 3. TOM20 structure segmentation

**MegaSeg (2026-09-22 16:43:50–16:44:05).**

- Runner: `scripts/run_tom20_megaseg.py` in the figures repo. Its sha256 (`800ed2ad…`) equals the one in the
  receipt.
- Interpreter: the Windows 2.34.0 venv. It calls `bfs2.segmentation.megaseg_prediction`, whose file still
  hashes to the recorded `b71fe6e2…`.
- Checkpoint: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/dev/megaseg_checkpoint/last.ckpt`, sha256 `bd9ebc62…`, as recorded. Its Lightning
  `epoch` field is 750, matching the figure's "epoch 750".
- Settings: threshold 0.5, ROI 32 × 128 × 128, overlap 0.25, Gaussian blending, AMP, `cuda:1`.
- Records: receipt `segmented\structure_megaseg_denoised\<scene>\first_timepoint_receipt.json` (`a793dbc3…`),
  plus `request.json` and `source_processing_parameters.csv` beside it.
- Output: 970,853 foreground voxels.

The runner's defaults reproduce these settings: `--project F:/Tom20_str --checkpoint C:/dev/megaseg_checkpoint/last.ckpt --device cuda:1`.
**It writes into `<project>\segmented\structure_megaseg_denoised\`, so run it only against a copy of the
project.** It was not re-run here, because that needs a GPU.

**Nellie (2026-09-22, about 15:29–15:36).**

- The input is `nellie_output\nellie_necessities\…-Z0p3_Y0p16_X0p16-ch0.ome.tif`, written 15:28:58. It is
  array-equal to the denoised C1 T0001 stack.
- The instance labels file holds 1,925 positive IDs and 379,496 foreground voxels. Its OME pixel sizes are
  0.16 / 0.16 / 0.3 µm, against the project's 0.1625. The figure uses the project calibration.
- A second `Y1p0_X1p0` run in the same folder is not used.
- The OME `Creator` is `tifffile.py 2026.9.9`, the tifffile version of the 2.34.0 venv.
- **No log, receipt or command for the Nellie run was found** in the project. Its version and parameters
  are not recorded (open issue 2).

### 4. Staging the frozen assets (CPU)

The two staging scripts write directly into `data/platform_examples/` of the checkout they run from, and the
second one also rewrites `tom20_label_free.json`. Run them only in a scratch copy, or use the verification
harness, which redirects their output folder:

```bash
cd "$FIGREPO"                     # at $FIGREPO_COMMIT
CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images python \
    <BFS repo>/reproducibility/supp_s1_labelfree/verification/s1_restage.py <new empty dir>
```

The harness does four things:

- It re-hashes all 11 F: sources and the 18 frozen assets.
- It runs `stage_tom20_label_free.main()` and `stage_figure1_examples.stage_structures()` into
  `<new empty dir>`.
- It compares every `.npz`, array by array and byte by byte.
- It compares the regenerated JSON with the frozen JSON.

It takes about 1 minute on CPU. `stage_figure1_examples.main()` also stages Figure 1's other examples from
three more projects. Figure S1 uses only the `stage_structures` part.

### 5. Figure build (tier 1)

```bash
cd "$FIGREPO"                     # at $FIGREPO_COMMIT
uv sync --frozen --extra images
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures supp-figure-1   # -> results/<date>/supp_figure_1/supp_figure_1.{pdf,ai,svg}
# or, with the comparison:
FIGREPO=$PWD bash <BFS checkout>/reproducibility/supp_s1_labelfree/verification/tier1.sh
```

S1 itself builds without the `images` extra, but staging (step 4) needs it, and a plain `uv sync --frozen`
uninstalls scikit-image, which the Figure 1–4, S2–S6 and graphical-abstract builds in the same checkout need. The
build gave the same bytes both ways. The build needs no F: access and no GPU, and takes 36–60 s. `bfs-figures publish-figures` would promote the
result into `figures/`; it is not needed to check reproduction.

## Expected outputs and numbers

| Output | sha256 |
|---|---|
| `supp_figure_1.pdf` / `.ai` | `59064c66e46a87320f7643eb75402c03869dbb391848d827738085dcf582f695` (byte-identical on rebuild) |
| `supp_figure_1.svg` | differs on every build; see below |
| `data/platform_examples/tom20_label_free.json` | `b2bd983cb2e8ce590a281ae17b6eccbca27188173ccd64fff3eaac6018122449` |
| `data/platform_examples/metadata.json` | `c97a864e2b56195ea60121a5789c4828da2dce84672e349895f214124796a57b` |

F: sources, as frozen in the two JSON files and re-hashed here:

| File (under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str`) | Bytes | sha256 |
|---|---|---|
| `preprocessed\Raw_Crop\<scene>\<scene>_C0_T0001.tif` | 71,431,142 | `51e3b15899e90cfa28ded1981cc5a876a569a173d3d6bad189b0eeb475e2cf19` |
| `preprocessed\LabelFree_Crop\<scene>\<scene>_C2_T0001.tif` | 10,678,165 | `3a42bee40bb43f7811047619208f7ebb578302a8603eea248b82add432b14a18` |
| `preprocessed\LabelFree_Crop\<scene>\<scene>_C3_T0001.tif` | 13,828,477 | `ce7c9a78377fa564ff946a3bb086cd6e58686699f5f7fd672d536e40262b8cc4` |
| `segmented\LabelFree_Crop_3d_flows\<scene>\<scene>_C2_T0001_cp_masks.tif` | 216,631 | `3e1b27562d82b931b62034e7b4de7095fffcad766559636f3535e98791802532` |
| `segmented\LabelFree_Crop_3d_flows\<scene>\<scene>_C3_T0001_cp_masks.tif` | 374,743 | `a0deb97f453acb2654e6f4150ce16b3a75e91327b73d0d10376d245bf9f0fb36` |
| `preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\<scene>\<scene>_C1_T0001.tif` | 11,176,207 | `9666cbf0acaa1b0edf2aeb9756ab42a42e5c18fd6dcdcdeff1208ca6397e169c` |
| `segmented\structure_megaseg_denoised\<scene>\<scene>_C1_T0001_megaseg_masks.tif` | 524,490 | `c664537552f68ce251c049e80dfafd49315f53a22a6a837f25fef51ba7578839` |
| `…Denoised_Crop\<scene>\nellie_output\nellie_necessities\…-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif` | 147,541,683 | `32175bf8f586ca6290ab01f55d679a29013216b69f26c9b3ce7276568f846356` |
| `segmented\structure_megaseg_denoised\<scene>\first_timepoint_receipt.json` | 3,210 | `a793dbc39ed6c344c50b5837ecc489bf0e3aca3dcfccc92cbdeddc782bbe6855` |
| `performance_reports\provenance_run\<scene>\provenance_segmentation_run_20260924_132653_79cd0e1d.json` | 34,968 | `79eb998068a082a59a358b2c5512793850d16615c28784e0c3aa16aad119b96b` |
| `configs\detected_crops.csv` | 123 | `3ea69332854b760efc980f09d03566f465bc419c6e02472b591b30ec1d7fd0ef` |

Counts in the frozen assets, regenerated exactly from the sources:

- 42 nuclei (2,922,288 voxels) and 59 cells (8,507,480 voxels) in the full field.
- MegaSeg: 970,853 voxels in the full volume, 949,836 in the overview and 14,584 in the detail.
- Nellie: 1,925 IDs / 379,496 voxels in the full volume, 1,863 IDs in the overview and 37 in the detail.

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| Figure PDF/AI from frozen data | **Byte-identical** to the published `59064c66…`: rebuilt twice after a plain `uv sync --frozen` (WSL, Python 3.13.12, matplotlib 3.11.1), and again on 2026-10-27 after `uv sync --frozen --extra images` under uv's Python 3.13.14. Other runtimes and font installs were not tried. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/tier1.out` (the last run) |
| Figure SVG from frozen data | **Bytes differ on every build, drawn content identical.** matplotlib writes the build time into `<dc:date>`, and when `svg.hashsalt` is unset it draws element ids from `uuid4`. With the date masked and ids renamed in order of first appearance, the markup is identical, and all 15 embedded PNGs are byte-identical. | `verification/svg_compare.py`, `tier1.out` |
| Frozen assets from the F: sources | **Byte-identical.** All 18 `.npz` assets were regenerated by the figures repo's own staging code, and every array is equal. The two JSON records match exactly (`tom20_label_free.json` byte for byte; the three `metadata.json` entries field for field). | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/s1_restage.out` |
| F: sources against the recorded hashes | **All 11 match** in size and sha256 | `s1_restage.out` |
| Nellie input against the BFS denoised stack | **Array-equal** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/nellie_input.out` |
| Run parameters against the pinned CSVs | **Equal key for key** for all three runs (the segmentation run differs only in the receipt-internal key `_seg_allow_compartment_split`) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/s1_params.out` |
| Masks, label-free channels, denoised stack and MegaSeg mask from raw | **Not re-run** here (needs a GPU and the ND2, which is not reachable). They were rerun on BFS main on 2026-10-31 ([Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)). No repeat run exists, so bitwise reproducibility of any GPU step for S1 is unknown. The denoise used `selfcal` with an eager Cellpose 3 model. The label-free and cpdino steps used TensorRT FP16 plans that cannot be rebuilt bit-identically on another TensorRT version. | — |
| BFS main `df2b8ce56` (current main on 2026-10-31) | **Tested on 2026-10-31** ([Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)): crop, black-reference medians, raw and black-reference stacks identical; T0001 instance counts identical, Dice ≥ 0.9997; denoised and label-free stacks differ slightly. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s1/compare/compare.out` |
| BFS main `1f79d49aa` (current main on 2026-11-12) | **Tested on 2026-11-11** ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)): against the 2026-10-31 rerun, every preprocessing stack is byte-identical except the label-free channels; against the published run, T0001 has the published 42 nuclei and 59 cells, all matched. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/compare_compat/compare.out`, `compare_vs_oct30\` |

## Runtime and resources

Times come from the receipts.

| Step | Time |
|---|---|
| Preprocess run 1 | 15 min 39 s for all 100 timepoints. Denoise reported 23 s of eval on the first timepoint. |
| Preprocess run 3 | 5 min 50 s, mostly label-free prediction of 100 timepoints on 2 GPUs |
| Label-free segmentation of T0001 | 31.0 s |
| MegaSeg | 14.1 s |
| Staging (CPU) | about 1 min |
| Figure build (CPU) | 36–60 s |

## Run it yourself: GUI and headless

How to run each BFS stage behind Figure S1 with the GUI or `bfs batch` on BFS main `df2b8ce56` (v2.39.0), current
main when this section was written (2026-10-31). The same headless route ran on BFS main `1f79d49aa` on 2026-11-11.
What changes on that commit is in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).
The headless route **ran on a GPU on 2026-10-31** (route status below). Every CSV was checked with `bfs tune analyze`
(CPU), on main `f30b1d277` on 2026-10-27 (`verification/run_it_yourself/check.sh` → `check.out`) and again on
`df2b8ce56` on 2026-10-31 (`check_df2b8ce56.out`, the same findings). Every pinned file was compared with its
source. The helper scripts are the Figure 2 guide's
([`../fig2_h2b/verification/run_it_yourself/`](../fig2_h2b/verification/run_it_yourself/)). Why the CSV is copied
into the project, how the GUI treats `project_root`, and the GUI-vs-headless parity evidence are set out in the
[Figure 2 guide](../fig2_h2b/README.md#run-it-yourself-gui-and-headless).

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Preprocessing run 1 (crop, black reference, z attenuation, denoise) | CPU-checked only (the CSV: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | **executed on GPU** (2026-10-31, `df2b8ce56`, the commands below; `republish_v5\s1\compare_compat\compare.out`) | **executed on GPU** (2026-10-31, image of `df2b8ce56`, the compat CSVs; the ND2 copied into the workspace first). Raw, black-reference and attenuation stacks voxel-identical to headless |
| Preprocessing run 3 (label-free prediction) | CPU-checked only (the CSV) | **executed on GPU** (same run) | **executed on GPU** (same Beaker run, `--force` after the move). Differs from headless where the L40S builds its own engines: max 2,566, correlation 0.999997 |
| Label-free segmentation | CPU-checked only (the CSV) | **executed on GPU** (same run, T1–T100) | **executed on GPU** (same Beaker run, T1–T100). Nuclei 4,009 of 4,012 matched against headless, cells 5,503 of 5,600 ([record](../regen_main/beaker/README.md)) |
| MegaSeg | not available (figures-repo runner, not a BFS stage) | not available (figures-repo runner; it ran on GPU on 2026-10-31 on the rerun's denoised C1 T0001) | not available (no `bfs batch` step) |
| Nellie | not available (the run is unrecorded) | not available (the run is unrecorded; the published labels are reused) | not available |

- **What the rerun gave.** Crop, black-reference medians, raw and black-reference stacks are identical. The T0001
  instance counts are identical (42 nuclei, 59 cells), with Dice 0.99975 and 0.99973
  ([Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)).
- **The Beaker route** ran on 2026-10-31 on the image of `df2b8ce56` with the compat CSVs, the move and `--force`
  (Beaker, below). Its CPU stages are voxel-identical to the headless rerun, and `compare.py` against the published
  run gives every image, mask and render item the same status as the headless rerun does.
- **Raw inputs. Both are public, and nothing needs `\\allen`.**
  - The raw ND2 is at its FMS S3 URL. The rerun read it from there, and it is not hashed.
  - The black reference is at
    `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/28e/25e/983/159/08c/488/045/965/dde/313/4d/br_20260622.nd2`
    (sha256 `6af3118e…`, open issue 1).

| Stage | How the published data was made | Parameter CSV (`paper_params/`) | File list |
|---|---|---|---|
| Preprocessing run 1: crop, black reference, z attenuation, denoise | BFS 2.34.0 (the patched venv, step 0), 2026-09-22 15:15–15:31; how it was launched is not recorded (open issue 4) | `processing_parameters_20260922_151550.csv` | `file_lists/file_list_20260922_150745.csv` |
| Preprocessing run 3: label-free prediction (`LabelFree_Crop` C2/C3) | same build, 15:59–16:05; raw and black reference hit skip-if-exists, the other stages were skipped because their outputs existed | `processing_parameters_20260922_155909.csv` | same |
| Label-free nuclear and cell segmentation, T0001 | same build, 2026-09-24; the run passed the C2/C3 T0001 files as explicit input overrides | `processing_parameters_20260924_132637.csv` | same |
| MegaSeg | **Not BFS batch or the GUI.** The figures repo's `scripts/run_tom20_megaseg.py`, run with the 2.34.0 venv | `megaseg_source_processing_parameters_20260922.csv`: the project CSV the runner read (its receipt's `source_config`, sha256 `67506af7…`) | — |
| Nellie | Not recorded (open issue 2) | — | — |

- **Order.** Run 3 depends on run 1's outputs, so run the two preprocessing pins in that order in one project.
  Run 2 (15:49) wrote label-free channels that run 3 overwrote; it is not needed.
- **Two steps between run 1 and run 3 that the published run did not record.** The 2026-10-31 rerun needed both.
  1. **Move run 1's label-free outputs aside.** BFS skips label-free prediction when its outputs exist; this is
     unconditional since #85 and was so in 2.34.0. Without the move, run 3 rewrites nothing. The rerun moves run 1's
     `LabelFree_Crop` C2/C3 to `LabelFree_Crop_run1/`.
  2. **Pass `--force` if run 3 is repeated in one project.** `bfs batch` keeps per-stage completion checkpoints keyed
     on the params, and `--force` clears only that checkpoint. Every stage still skips existing outputs.
- **Timepoints.** The file list's row says T1–T100, as the published runs had it, and `bfs batch` takes `tp_start`
  and `tp_end` from the row. S1 draws T0001 only.
- **Segmentation input.** The segmentation pin names `Label-Free` for both nuclei and cells, so `bfs batch` reads
  `preprocessed/LabelFree_Crop` (`_source_to_folder` in `bfs2/cli.py`). The published run named T0001's files
  explicitly; a batch run segments every timepoint in that folder.
- **Structure segmentation.** The segmentation pin also has `seg_structure_enable=true` with `seg_structure_model=megaseg`,
  and `bfs batch --stages segment` then runs BFS's own structure segmentation as well. S1's MegaSeg mask did not
  come from that path: it was made two days earlier by the runner above. Pass `seg_structure_enable=false` to skip it.
- **Machine-specific rows.** The Cellpose 3 environment (`cp3_env_path`) and the label-free and MegaSeg weights
  are Windows paths (step 0 and step 1); change them on another machine, or set `cp3_python`.
- **Raw data without `\\allen`.** The ND2 is public on S3 (open issue 1). `python3 -I
  ../fig2_h2b/verification/run_it_yourself/nd2_s3.py <file list> <new list>` writes a list that names it by URL.
  The black reference is public too (open issue 1). Download it and set `br_path` (and the file list's `br_path`
  column) to the local copy.
- **What to expect.** Main is far past 2.34.0 (TensorRT 11, its own engine builds). No repeat of any S1 GPU step
  exists, so bit-identical output is not expected and was not tested.

### Headless

These are the commands that ran on GPU on 2026-10-31 on `df2b8ce56` (`republish_v5\s1\bin\run_s1.sh`, archived in
[`../regen_main/s1/`](../regen_main/s1/)), with its paths written as placeholders.

- **The CSVs** are made by `make_params.py` from this guide's pins. Every pinned line is kept byte for byte, apart
  from the rows `CHANGED_ROWS.tsv` lists:
  - the machine paths;
  - `seg_structure_enable=false`;
  - the rows that keep 2.34.0 behaviour on main (listed in
    [Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)).

  It writes them under `<s1>/params/compat/`. It points `br_path`, `cp3_python` and `label_free_model_dir` at
  `<s1>/inputs/br_20260622.nd2`, `<s1>/bin/cp3_python` and `<s1>/models/labelfree`, so put the downloaded black
  reference, a Cellpose 3 interpreter (or the rerun's `cp3_python` shim, which works around issue #869) and the two
  label-free checkpoints there.
  - **On `1f79d49aa` and later** issue #869 is fixed (#872, `fe77caf1f`). BFS now pins the Cellpose 3 subprocess to
    the parent's physical GPU itself. Use the plain Cellpose 3 interpreter, or keep the shim but leave
    `S1_SCHED_GPUS` unset; the shim then changes nothing. With `S1_SCHED_GPUS` set, the shim maps an
    already-physical id a second time, and on GPU 1 it exits 97 (the note in the 2026-11-11 `run_s1.sh`, which
    therefore runs with it unset).
- **The environment** also needs `monai` and `hydra-core` (with `omegaconf` and `antlr4`), which `bfs2-t114` lacks.

```bash
cd <BFS checkout at df2b8ce56 or 1f79d49aa>           # both ran these commands (2026-10-31, 2026-11-11)
python -c "import bfs2; print(bfs2.__file__)"        # must print a path inside this checkout
R=$PWD/reproducibility; S1=<work folder>
python -I $R/regen_main/s1/bin/make_params.py $R/supp_s1_labelfree/paper_params "$S1" "$PWD"   # -> $S1/params/compat/
P=$S1/project; SCENE=3500008832_20260623_F7_10_S0; mkdir -p "$P/configs" "$P/paths_csv"
# One row: the raw ND2's public S3 URL, the local black reference, T1-T100 (regen_main/s1/params/file_list_s1.csv
# with its br_path column pointed at your copy).
cp <file list> "$P/paths_csv/file_list_s1.csv"
run() {  # run <pin> <stages> [bfs batch args]: a fresh copy each time, because bfs batch migrates its CSV in place
  cp "$S1/params/compat/s1_$1.csv" "$P/configs/processing_parameters.csv"
  python -m bfs2.cli batch "$P/configs/processing_parameters.csv" "$P/paths_csv/file_list_s1.csv" \
      --stages "$2" --output-dir "$P" "${@:3}"
}
run processing_parameters_20260922_151550 preprocess              # run 1: crop, black reference, z attenuation, denoise
# Run 3 rewrites the label-free channels only if run 1's are gone (BFS skips label-free prediction when its outputs
# exist), a step the published run did not record. Move them aside; never delete:
mkdir -p "$P/preprocessed/LabelFree_Crop_run1/$SCENE"
mv "$P/preprocessed/LabelFree_Crop/$SCENE/"*_C[23]_T0*.tif "$P/preprocessed/LabelFree_Crop_run1/$SCENE/"
run processing_parameters_20260922_155909 preprocess --force      # run 3; --force clears only bfs batch's checkpoint
run processing_parameters_20260924_132637 segment                 # label-free segmentation, T1-T100
# -> $P/segmented/LabelFree_Crop_3d_flows/<scene>/<scene>_C{2,3}_T0001_cp_masks.tif (and the other timepoints)
```

- **Why `--force`.** The rerun's first two attempts at run 3 rewrote nothing: first because run 1's files were in
  place, then because the first attempt had left a completion checkpoint. In a fresh project, `--force` only makes
  run 3 independent of an earlier attempt. Every stage keeps its own skip-if-exists, so only label-free prediction
  recomputes.
- **The guide's pins as they are**, with only paths changed (`params/guide_literal/`), were written but not run. On
  main they would use the anchored tile grid, the grown ROI and main's z-attenuation defaults.

MegaSeg, from a bfs-paper-figures checkout, with a Python that imports `bfs2` and has a GPU (the runner refuses
to overwrite its outputs, and writes into `<project>/segmented/structure_megaseg_denoised/<scene>/`):

```bash
# The runner reads <project>/configs/processing_parameters.csv, so this replaces the project's CSV: do it last.
cp <BFS checkout>/reproducibility/supp_s1_labelfree/paper_params/megaseg_source_processing_parameters_20260922.csv \
   "$P/configs/processing_parameters.csv"     # the CSV the published run read; it needs the denoised C1 T0001
python scripts/run_tom20_megaseg.py --project "$P" --checkpoint <last.ckpt, sha256 bd9ebc62…> --device cuda:0
```

The runner also needs the Nellie instance labels of that stack in the project (it checks their shape against the
image). The Nellie run is not recorded, so those labels can only be copied from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str`.

On 2026-10-31 the rerun ran this runner on GPU, as a byte copy (`../regen_main/s1/bin/run_tom20_megaseg.py`,
`800ed2ad…`). It ran in a project of its own that held only:

- the rerun's denoised C1 T0001;
- the published Nellie labels;
- this CSV.

The result was MegaSeg Dice 0.9966 against the published mask.

### GUI

Follow the GUI steps of the [Figure 2 guide](../fig2_h2b/README.md#gui) with the S1 CSVs and file list: the two
preprocessing pins in order on the **Preprocessing** page, then the segmentation pin on the **Segment** page,
where **Nuclei Input Source** and **Cell Input Source** read `Label-Free`. The Segment page also offers
structure segmentation with a `megaseg` model. That goes through `structure_segmentation` →
`run_megaseg_segmentation`, which builds the same `MegasegPredictor` class but with the page's settings (it adds,
for example, `megaseg_min_volume_um3`), while the runner calls `MegasegPredictor.predict` directly. The two paths
were not compared, so this guide names no GUI equivalent for the published MegaSeg mask.

### Beaker

Since 2026-11-08 the same three runs, plus MegaSeg and `compare.py`, are queue routes (`s1_run1`, `s1_run3`,
`s1_segment`, `s1_megaseg`; [`../regen/routes/fig7_s1.md`](../regen/routes/fig7_s1.md#figure-s1)). They ran on the
v2.40.0 image on 2026-11-10/11; the results are in [the status section](#status-on-bfs-main-1f79d49aa-2026-11-12).
The commands below are the ones of 2026-10-31.

The three runs of the headless route, by `bfs batch` inside the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`; `beaker_run.py` now defaults to the latest release's image, so pass
`--image derekt/bfs2-gpu-main-df2b8ce56` to repeat these runs exactly) through [`../common/beaker_run.py`](../common/BEAKER.md),
in one run folder. `plan` is a dry run; `go` (or `run`, `status`, `collect`) follows it as in
[`../common/BEAKER.md`](../common/BEAKER.md#steps). They ran on 2026-10-31 (workloads `01M6ADJ1AK5S563NJDJFQAK7VM`,
`01M6AGEBT1AEHNHFEWCBT58FWV`, `01M6AH45DAC9QN73353S58A4VZ`; 34, 8 and 50 min on an L40S). The exact commands, including
the spec edit that moves run 1's label-free files aside, are in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s1/commands.sh`. What the route needs on current main:

- **The compat CSVs** of the headless route (`make_params.py` → `<s1>/params/compat/`), not the pins.
- **The raw ND2 copied into the workspace.** Its public S3 URL answers a workstation but returns HTTP 403 inside the
  cluster, and the workspace credentials cannot read that bucket either (diagnosis job in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s1/diag_network/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s1/diag_network/beaker_job.log`)). Stream it through
  a workstation into the run folder (75 GB, no local copy) and point the file list at its `/data` path.
- **Run 3 after moving run 1's `LabelFree_Crop` C2/C3 aside, with `--force`**, as in the headless route.

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; C=<s1>/params/compat; D=/data/s1_tom20
WS=s3://octo.hub.workspaces/workspaces/aihub-cell-bioimage-suite2
K=0b2/280/366/a62/182/dba/a48/128/e9d/faa/8b/3500008832_20260623_F7_10.nd2
aws s3 cp --no-sign-request --region us-west-2 s3://production.files.allencell.org/$K - \
  | aws --profile aihub-storage s3 cp - $WS/s1_tom20/inputs/3500008832_20260623_F7_10.nd2 --expected-size 75098226688
# <file list>: the headless list with the ND2 path set to $D/inputs/3500008832_20260623_F7_10.nd2
$B plan <stage>/s1_run1 --run s1_tom20 --stages preprocess --params $C/s1_processing_parameters_20260922_151550.csv \
    --filelist <file list> --upload <s1>/inputs/br_20260622.nd2 --upload <s1>/models/labelfree
SETS="--set br_path=$D/inputs/br_20260622.nd2 --set label_free_model_dir=$D/inputs/labelfree"
FL1=<stage>/s1_run1/project/paths_csv/file_list.csv                 # run 1's rewritten list
$B plan <stage>/s1_run3 --run s1_tom20 --stages preprocess --batch-arg=--force \
    --params $C/s1_processing_parameters_20260922_155909.csv --filelist $FL1 $SETS
# then add the move of run 1's LabelFree_Crop C2/C3 to LabelFree_Crop_run1/ before `bfs batch` in s1_run3/spec.yaml
$B plan <stage>/s1_segment --run s1_tom20 --stages segment \
    --params $C/s1_processing_parameters_20260924_132637.csv --filelist $FL1 $SETS
# Run the three in this order, each after the previous one's DONE_beaker_<name> marker exists; clean once at the end.
```

**What it gave**, against the headless rerun on the same commit: raw crop 200/200, black reference 200/200 and
BR + attenuation 100/100 voxel-identical, `detected_crops.csv` identical. The denoised stack (12.6% of voxels, max 554)
and the label-free prediction (max 2,566, correlation 0.999997) differ, because the L40S builds its own TensorRT
engines. Masks T1–T100: nuclei 4,012 against 4,011 (4,009 matched), cells 5,600 against 5,579 (5,503 matched).

The plans of 2026-10-28, made with this guide's pins on the image of `568fced4e`, are in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.out`.

The label-free variant the pins name, `Nikon_40x_WI_l1grad_boundary`, is baked into the image with the two
checkpoints `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/model_hashes.out` records (`5ea962862b5e…` cell, `0c02e196e8fc…` nuclei). The job runs
from `/app`, so `label_free_model_dir=models/labelfree` resolves there, as it does from a BFS checkout. MegaSeg is a
figures-repo script, not `bfs batch`, so it has no Beaker route.

### Validation (2026-10-27, repeated on `df2b8ce56` 2026-10-31)

On 2026-10-31 the same script against a clean checkout of `df2b8ce56` with `/home/derekt/envs/bfs2-t114/bin/python`
gave the same findings (`check_df2b8ce56.out`; only timestamps and paths differ).

`BFS=<BFS checkout> PY=<its python> WORK=<new folder> bash verification/run_it_yourself/check.sh`, run from this folder with the BFS main checkout and `~/miniforge3/envs/bfs2-trt11/bin/python` (`check.out`, 25 s, exit 0):

- 5/5 pinned files equal their sources: the three run snapshots and the MegaSeg CSV byte for byte (CRLF), and
  the file list after CRLF→LF.
- **7 `tune analyze` runs, 0 errors**: the two preprocessing pins (`--stages preprocess`), the segmentation pin
  and the MegaSeg CSV (`--stages segment`), against the project list; and the three run pins again against a copy
  of the list that names the ND2's S3 URL. Those three read the file's metadata and reported `[OK] No issues
  found`. The others report only the INFO line for the unreachable `\\allen` file.

### Rerun on BFS main df2b8ce56 (2026-10-31)

The whole chain was rerun on BFS main `df2b8ce56` (v2.39.0) in WSL with the `bfs2-t114` environment. It is one
scheduler job, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_reports/BFS_repro_main_20261027/republish_v5/s1/bin/run_s1.sh`, archived with its parameters and
comparison output in [`../regen_main/s1/`](../regen_main/s1/). The summary across all figures is in
[`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-s1).

**Steps.**

1. `bfs batch --stages preprocess` with run 1's pin. The raw ND2 is read from its S3 URL; the black reference is a
   local copy of the public file.
2. Run 1's `LabelFree_Crop` C2/C3 are moved to `LabelFree_Crop_run1/`. Then `bfs batch --stages preprocess --force`
   runs with run 3's pin.
3. `bfs batch --stages segment` with the segmentation pin and `seg_structure_enable=false`, for T1–T100.
4. MegaSeg with a byte copy of the figures-repo runner (`800ed2ad…`).
5. `compare.py` against the published sources and the frozen figure assets, T1–T6.

**Parameters.** `make_params.py` writes the CSVs from this guide's pins and lists every changed row with its reason
in `params/CHANGED_ROWS.tsv`.

- **Machine paths.** `project_root`, `br_path`, `label_free_model_dir` and `cp3_python`.
- **The guide's own change.** `seg_structure_enable=false`.
- **Rows that keep 2.34.0 behaviour on main.**
  - `denoise_use_tensorrt=False`: the published Cellpose 3 venv had no TensorRT, so its denoise ran eager.
  - `denoise_cudnn_benchmark=false`.
  - `crop_z_scatter_fallback=False` (#788).
  - `zatt_debris_clamp_fit_end=False`, `zatt_debris_area_max_um2=0` and `zatt_time_hi_pct=99.5` (#764).
  - `seg_tile_grid=cellpose` (#806).
  - `seg_roi_extend_dim_edges=False` (#825/#857).

`params/guide_literal/` has the CSVs with only the paths and `seg_structure_enable` changed; they were written but
not run. Every input, model and CSV is pinned in `params/INPUTS.sha256` and checked before the first step.

**What the first two attempts found** (`s1\logs\run_compat.log`):

1. **Run 3 rewrote nothing, exit 5.** BFS skips label-free prediction when its outputs exist, so run 3 left run
   1's C2/C3 in place. That also means the published run 3 can only have replaced run 1's files after they were
   removed by hand, a step that is not recorded.
2. **With the files moved, run 3 again rewrote nothing.** The completion checkpoint of the first attempt stopped it:
   "Stage: preprocess (0 remaining, 1 checkpointed)".

With `--force`, which clears only that checkpoint, run 3 rewrote all 100 C2 and 100 C3 files.

**Result** (`compare.out`: 71 OK, 118 DIFF, 0 MISSING, 27 INFO).

- **The DIFF lines.** 51 of them are receipt fields that are expected to differ: paths, run ids, the S3 URL, the GPU
  list, the compat rows. The other 67 are the data differences listed here.
- **Identical.**
  - The crop box: Z 0:71, Y 31:772, X 42:743.
  - Both black-reference medians.
  - Every `Raw_Crop` and `BROffsetCorrected_Crop` stack of T1–T6 (the same files).
  - The brightfield render input.
- **Z-attenuation.** T0001 is file-identical. T2–T6 differ in at most 0.67% of voxels by at most 3 counts; the
  z-fit and time-model QC tables differ.
- **Denoised C1.** 14–15% of voxels differ (Pearson r ≥ 0.99991).
- **Label-free C2/C3.** 13–18% of voxels differ, with mean |Δ| 2.7–5.1 (r ≥ 0.999998).
- **Masks, T0001.** 42 nuclei and 59 cells, the published counts. Foreground Dice 0.99975 and 0.99973; every object
  is matched at IoU 0.5.
- **Masks, T2–T6.** Dice 0.9996–0.99977. Cells differ by one object at T3 and at T5.
- **MegaSeg.** Dice 0.9966: 972,216 voxels against 970,853. The overview has 950,910 voxels against 949,836.
- **Nellie.** It was not rerun. The published labels are reused (open issue 2).
- **If S1 were replotted from the rerun.**
  - Display limits move by a few counts: nuclei 54,262 → 54,258, cells 51,098 → 51,110.
  - Surfaces change by less than 0.1% of their vertices.
  - The drawn cell plane (z = 45) has 40 labels instead of 41.

**Found while preparing it.**

- **BFS issue #869.** The Cellpose 3 denoise subprocess gets `CUDA_VISIBLE_DEVICES` set to the parent's *logical*
  device index, so under a scheduler or container it can run on the wrong GPU. The rerun's `bin/cp3_python` shim
  maps it back. (Fixed on main by #872, `fe77caf1f`, on 2026-10-31; see the headless route for the shim on
  `1f79d49aa`.)
- **Missing packages.** `monai` and `hydra-core` (with `omegaconf` and `antlr4`) are not in `bfs2-t114`. They were
  installed into `s1\pydeps` and put on `PYTHONPATH`.

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For S1: `s1_run1`, `s1_run3`, `s1_segment` and `s1_megaseg` were collected (`s1_megaseg`'s post step exited 1). The workstation comparison whose copy had failed is now on VAST at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_s1_megaseg_v2.40.0/workstation_checks/`. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0). Figure S1 was **rerun on it on 2026-11-11 and not republished**. The sections
above dated 2026-10-31 stay as the record of that date. This section is the status on current main.

### What is published

| Item | Published file on bfs-paper-figures `main` (`b9e05d5`) | Built from |
|---|---|---|
| Figure S1 | `supp_figure_1.pdf` / `.ai` `59064c66e46a8732…`, the bytes of the PR #8 build above | The 15 frozen files in `data/platform_examples/`, made from the BFS 2.34.0 runs of 2026-09-22/24 on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str` (step 0's patched venv), the MegaSeg runner of 2026-09-22 and the unrecorded Nellie run |

- **Unchanged since PR #8.** `git diff 958e372ae927 origin/main -- data/platform_examples/` is empty, and so are the
  diffs from `main` to the branches `feat/stage-all-figures` (#29, open when checked and merged on 2026-11-12 as
  `3cc50a8`) and `feat/republish-current-main` (#30, merged 2026-11-12 as `3fb4b1f`).
- **Rebuilt twice since, with the same bytes.** On `main` the newest provenance is v33 (2026-10-30, figures
  `5526b2c`). #30's rebuild is v34 (2026-11-12, figures `a7faaed`), and it wrote `59064c66…` again. The `bfs` block of
  each provenance names the BFS checkout present at build time (v34: `1f79d49aa`), not the BFS that made the data.
- **Not republished:** the reruns on `df2b8ce56` (2026-10-31), on the v2.40.0 Beaker image (2026-11-10/11) and on
  `1f79d49aa` (2026-11-11).

### The rerun on 1f79d49aa (2026-11-11)

- **What ran.** The [headless route](#headless) with the compat CSVs, the move of run 1's label-free files and
  `--force`, as one job: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/bin/run_s1.sh`. It is the archived
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s1/bin/run_s1.sh` with three changes: the paths, the expected
  HEAD, and `S1_SCHED_GPUS` left unset (#872, above). `make_params.py`, `cp3_python`, `compare.py` and the MegaSeg
  runner are byte copies of the archived ones.
- **Environment.** Clean tree `/mnt/c/dev/bfs_wt_main_1f79d49`, `bfs2-t114` (Python 3.13.16, torch 2.15.0+cu134,
  TensorRT 11.4.0.106, cellpose 4.2.1.1), the Cellpose 3 env `bfs2-cp3-t114`, GPU 1 of the workstation
  (`RUN_INFO.json`).
- **Time.** Run 1 3,039 s, run 3 923 s, segmentation 3,048 s, MegaSeg 219 s, compare 195 s (`receipts\steps.tsv`).

**Against the published run** (`compare_compat\compare.out`: OK 71, DIFF 118, MISSING 0, INFO 27, the same counts
as on 2026-10-31):

| What | Result |
|---|---|
| Crop box, black-reference medians, `Raw_Crop` and black-reference stacks T1–T6, the brightfield render input | **identical** |
| T0001 masks, the frame S1 draws | 42 nuclei and 59 cells, the published counts; every object matched at IoU 0.5 (F1 1); foreground Dice 0.99973 and 0.99972; mean matched IoU 0.9952 and 0.9935 |
| T0002–T0006 masks | Nuclei F1 1 at every timepoint. Cells F1 1 except T0003 0.990, **T0004 0.948** (55 of 58 matched; Dice 0.99688, nuclei Dice 0.99679) and T0005 0.983. On 2026-10-31 T0004 was 58 of 58 |
| MegaSeg | Dice 0.99655: 972,216 voxels against 970,853 |
| If S1 were replotted from this run | Display limits: nuclei 54,262 → 54,254, cells 51,098 → 51,110, denoised TOM20 29,507 → 29,575. The drawn cell plane (z = 45) has 40 labels instead of 41 |

**Against the 2026-10-31 rerun on `df2b8ce56`** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/compare_vs_oct30/`):

- **Byte-identical:** 605 of the 1,005 preprocessing files. That is every `Raw_Crop`, black-reference,
  black-reference + attenuation and denoised stack, and `detected_crops.csv`.
- **Different:** the other 400, all label-free channels: run 3's C2/C3 (`LabelFree_Crop`, 200) and run 1's
  (`LabelFree_Crop_run1`, 200). All 200 masks differ, because they segment those channels.
- **MegaSeg identical.** The mask is the same file. Only its receipt and `request.json` differ, because its input,
  the denoised C1, is identical.

**Why the label-free channels differ: likely the TensorRT engine build, not proven.**

- **Fresh engines in each run.** Both reruns built their own fp16 label-free engines in their own
  `BFS2_TRT_CACHE_DIR`.
- **Nothing else changed.** Both runs used TensorRT 11.4.0.106, torch 2.15.0+cu134, the same GPU model and engine
  version v8. Between the two commits the engine-build code changed only by #894's import wrapper.
- **The plans differ in size.** The cell and nuclei plans are 35.4 and 35.8 MB from 2026-10-31, against 39.5 and
  42.3 MB from 2026-11-11 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/main_1f79d49aa/s1_main_checks.out`, section 6).
- **This is how TensorRT behaves.** It times candidate kernels at every fresh build. S10 C measures the effect:
  a fresh rebuild changes the output, while the same saved engine or a timing-cache replay changes no voxel
  (Beaker, v2.40.0, 2026-11-11, `D:\BFS_regen_beaker_20261108\posts\s10c_segment_1.out`; performance guide).
- **The control agrees.** The Cellpose 3 denoise ran eager PyTorch in both runs (compat row
  `denoise_use_tensorrt=False`), and its output is byte-identical.
- **Not proven:** no run replayed the 2026-10-31 engines.

### The Beaker routes on v2.40.0 (2026-11-10/11)

`s1_run1`, `s1_run3`, `s1_segment` and `s1_megaseg` ran on image `derekt/bfs2-gpu-v2-40-0` (v2.40.0, `af631657c`).
The workloads were `01M720F3QX1TKD2X4T8YP2FWE0`, `01M7236W5RZVDY8D3ZNXY1ZN6Q`, `01M7251YQJWET1B8F0C34956Q4` and
`01M75WCV9FJWF0F78Y1DVVFH9Y`, and each delivered to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_<route>_v2.40.0`
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`).

- **Its comparison with the published run** gives OK 71, DIFF 139, MISSING 0, INFO 27. Per section, the statuses
  equal the workstation rerun's; the 21 extra DIFF lines are receipt fields such as paths and run ids.
- **Masks.** T0001 has 42 nuclei and 59 cells, all matched, with Dice 0.99949 and 0.99958. Cells F1 is 0.971 at T0003
  and 0.983 at T0005.
- **MegaSeg.** Dice 0.99654 (972,153 voxels).
- **Where the check is.** The queue reports "post 1 exited 1". That is the copy of the check to VAST, which failed
  (robocopy 16, "The network path was not found"), not the comparison. The check is therefore filed only locally,
  in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_s1_megaseg_v2.40.0/workstation_checks/s1_compare/`.

### Can a commit since df2b8ce56 change S1?

Not on the route as run. It was measured: the preprocessing is byte-identical to the `df2b8ce56` rerun except the
label-free channels, whose engine-build code did not change.

| Commit | Effect on S1 |
|---|---|
| #872 `fe77caf1f` (Cellpose 3 denoise pinned to the parent's physical GPU) | It chooses which GPU runs the denoise, not the values. It changes how the `cp3_python` shim must be used (headless route) |
| #900 `10021906b` (z-attenuation debris clamp, occupancy floor) | **None with the compat CSVs:** the code it changes runs only with `zatt_debris_clamp_fit_end=True` on an authoritative z extent, and the compat rows set it `False`. The attenuation stacks are byte-identical. The guide's literal pins have no row, so they would get the default `True`; they were not run |
| #902 `c19af91cd` (`selfcal_reference_tp`) | None: blank by default ("nothing changes unless it is set"), and no S1 pin sets it. The denoised stacks are byte-identical |
| #894 `978553873` (TensorRT guard on 3.14t) | None: `import tensorrt` becomes `import_tensorrt()` in the engine builders |
| #873 `a591df14a` (host-RAM budgets from the container limit) | Not expected: it sizes slabs and chunks under a memory limit (Beaker). The v2.40.0 Beaker routes include it |
| #880 `b7631c8e3` (crop box for headless TIFF inputs) | None: S1's input is an ND2 |
| #882 `b1f202f0a`, #879 `983639877` (2-D and 2D+stitched segmentation) | None: both S1 segmentations use `3d_flows` |
| #893, #897, #903 (features, classifier, tracking) | None: S1 uses none of them |

### Checks run on 2026-11-12 (CPU, read only)

| Check | Result | Record |
|---|---|---|
| The 4 S1 pins, the MegaSeg CSV and the 3 compat CSVs the route feeds `bfs batch`, against the registry of `1f79d49aa` | **7/7 pass**. All have 4 columns, and `migrate_params_csv` + `load_params_csv` accept them. Every enum value is valid: `3d_flows`, `nuclei_by_cell`, `denoise_cyto3`, `selfcal`, `image`, `exp`/`auto`, `megaseg`, `Label-Free`. The unregistered rows (`num_timepoints`, `tp_start`, `tp_end`, `preproc_output_folder`, `seg_nellie_label_level`, `track_use_features`) are kept as custom rows; the last two are read nowhere on main. The literal pins get migration's warning about the anchored tile grid; the compat CSVs set `seg_tile_grid=cellpose` | `verification/main_1f79d49aa/pins_check.py` → `pins_check.out` |
| `paper_params/SHA256SUMS`; the pins against their F: sources | 4/4 OK; 5/5 equal | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/main_1f79d49aa/s1_main_checks.out` §1–2 |
| `sha256sum -c verification/model_hashes.out` (cpdino, label-free checkpoints and published plans, MegaSeg checkpoint, cpdino plans, receipts, log) | 12/12 OK | same, §3 |
| The figures repo (`git show`, nothing checked out): the published PDF, the two JSON records, the staging scripts and the MegaSeg runner on `958e372`, `main`, #29 and #30 | PDF and JSON identical on all four. Runner identical. Staging scripts identical on `main`, changed on #29/#30 | same, §4 |
| The commands the route uses on `1f79d49aa` (`bfs2/cli.py`, `bfs2/cli_parity.py`) | `batch` (with `--stages`, `--output-dir`, `--force`) is defined on `CSVParityBFS2CLI`. `tune` is bound as an attribute, so `tune analyze` routes too. The `_source_to_folder` labels include `Label-Free` | this section |

### Routes

| Route | Tier | Status | Evidence and reason |
|---|---|---|---|
| Rebuild from frozen data: `bfs-figures supp-figure-1`, or `FIGREPO=<checkout at main> bash verification/tier1.sh` | 1 | verified on main | #30's build (figures `a7faaed`, 2026-11-12, BFS checkout `1f79d49aa`) wrote the published `59064c66…` again (provenance v34). The inputs are unchanged since PR #8. Not rebuilt here: a figure freeze is being discussed |
| Re-staging from F: (`verification/s1_restage.py`) | 1 | valid (static) | On figures `main` the staging scripts are those of `958e372`. The sources were re-hashed today (5 pins, 12 models and records). The harness itself was not rerun, because it runs in the figures uv environment. On #29/#30 the two staging scripts changed, and the harness has not been run against them |
| Headless, `bfs batch` with the compat CSVs, the move and `--force` ([Headless](#headless)) | 2 | verified on main | Ran on `1f79d49aa` on 2026-11-11 (above). Same results as on `df2b8ce56`, except the label-free channels |
| Headless with the literal pins (`params/guide_literal/`) | 2 | valid (static) | Migration accepts them on `1f79d49aa`. Not run. On main they would use the anchored tile grid, the grown ROI and main's z-attenuation defaults (including #900's clamp) |
| GUI ([GUI](#gui)) | 2 | valid (static) | The CSVs pass on `1f79d49aa`. No GUI session was made on any main commit |
| Beaker queue routes `s1_run1` → `s1_run3` → `s1_segment` → `s1_megaseg` | 2 | valid (static) | Executed on the v2.40.0 image on 2026-11-10/11 (above). Not counted as main: the image predates #897, #900, #902 and #903, none of which changes S1 (table above). No v2.41.0 image run exists |
| Beaker, the guide's `beaker_run.py` commands on image `df2b8ce56` ([Beaker](#beaker)) | 2 | valid (static) | Executed on 2026-10-31. Superseded by the queue routes |
| MegaSeg, figures-repo `run_tom20_megaseg.py` | 2 | verified on main | Ran on 2026-11-11 with `1f79d49aa`'s `bfs2`: the mask is byte-identical to the 2026-10-31 one, with Dice 0.99655 against the published mask |
| Nellie | 2 | not available | The run is unrecorded (open issue 2). The published labels are reused |
| From a run folder: figures #29 `scripts/stage_s1_from_run.py` (`stage_from_run.py --figure supp_figure_1`), then `rebuild_from_run.py` | 2 → 1 | valid (static) | On #29/#30, not on figures `main`. `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261111/s1/handoff.csv` names the three projects it reads. Not run: a figure freeze is being discussed |

### What remains

1. **A decision for the user: whether S1's label-free output must be reproducible bit for bit.** Not decided
   here. Two fresh TensorRT builds of the same label-free networks gave different label-free channels, with the same
   T0001 objects and a different T0004 cell match (F1 0.948).
   - **The published run cannot be rebuilt bitwise on main.** Its plans (`lf_*_fp16_b4_v5.plan`, TensorRT 10.16)
     are kept on the workstation (`model_hashes.out`), but an engine plan does not load across TensorRT versions.
   - **A main run can be made repeatable.** Archive its `BFS2_TRT_CACHE_DIR` with it. BFS reuses a saved plan, and
     `build_with_timing_cache` (`bfs2/utils/trt_cache.py`) replays a saved `.timing` exactly, or warns that it could
     not. Both reruns kept theirs (`<run>\trt_cache\`). This route is untested for S1.
   - **Or avoid TensorRT** for the label-free and cpdino steps, which is a different route from the published one.
2. **Republication.** S1 stays on the 2.34.0 run. Republishing from a main rerun would move the display limits and
   one drawn label (above).
3. **The raw ND2 sha256** (open issue 1) and **the Nellie run** (open issue 2) are still missing.
4. **Not rerun on `1f79d49aa`:** `bfs tune analyze` (`verification/run_it_yourself/check.sh`) and a GUI session.
   They wait until the GPU benchmark on this workstation finishes.
5. **The v2.40.0 Beaker comparison** is filed only on D: (above).

## Open issues

1. **The raw ND2 is not hashed; the black reference now is.** Neither is reachable through `\\allen` from WSL here.
   - **The raw ND2.** It is an FMS file, and FMS also serves it publicly at
     `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/0b2/280/366/a62/182/dba/a48/128/e9d/faa/8b/3500008832_20260623_F7_10.nd2`:
     75,098,226,688 bytes, S3 ETag `"3f387185f8ad3c96a817698d749ebec9-8953"`, last modified 2026-07-01
     (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/nd2_s3.out`, an HTTP HEAD). The ETag is a multipart checksum, not
     a sha256 of the file, and the 75 GB file was not downloaded to hash it. The 2026-10-31 rerun read it from that
     URL. Its T0001 C0 stack, cut to the published crop, equals the published `Raw_Crop` C0 T0001. The rerun's
     `Raw_Crop` stacks of T1–T6 are file-identical to the published ones. A sha256 is still missing.
   - **The black reference** is public at
     `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/28e/25e/983/159/08c/488/045/965/dde/313/4d/br_20260622.nd2`:
     5,118,656,512 bytes, sha256 `6af3118e15267e1734896e199b7d004374255faffbec9ac5090960e0e453812b` (downloaded
     2026-10-30; [`../regen_main/s1/params/INPUTS.sha256`](../regen_main/s1/params/INPUTS.sha256)). Its per-channel median over Z equals the published
     `br_median_br_20260622_480ae6da.npz` exactly (max |d| 0 for 488 and 640). The published run named
     `\\allen\aics\microscopy\PRODUCTION\OpticalControl\BlackReference\Nikon0\br_20260622\br_20260622.nd2`. That
     path was not hashed, so all that is shown is that it was this file or one with the same medians. The S10 rerun
     staged the same FMS file from `\\allen` and got the same sha256.
2. **The Nellie run is unrecorded.** There is no log line, receipt or command, so its version, its
   parameters and how it was launched are all unknown. It is consistent with the 2.34.0 venv (nellie 1.0.4,
   tifffile 2026.9.9), but that was not verified. Nellie was given 0.16 µm XY instead of the calibrated
   0.1625 µm; the figure records this.
3. **The 2.34.0 venv carries two files from `ba24b6827`,** which is not on main. Nothing indicates that
   they change S1's data, and nothing has tested it.
4. **No launch command is recorded for the BFS runs.** The receipts and CSVs give every parameter. The
   same log has GUI `ON_CHANGE` widget events (for example 2026-09-22 16:06), but it does not show how each
   run was started.
5. **The release manifest does not describe this S1.** `release/manifests/by-figure/supp_figure_1.csv`
   lists the 15 render inputs correctly. Its upstream rows (`original_acquisition`, `cnr_source`, …) are
   the historical S1 H2B irradiance sources, though, with no row for `3500008832_20260623_F7_10.nd2` or
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str`.
   **Resolved on figures `main` (checked 2026-11-12):** the manifest was regenerated in `b26cd26` (2026-10-28) and
   given FMS S3 URLs in #22 (`10423d3`, 2026-11-09). It now has 36 rows, 21 of them for this acquisition or
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str`, including the ND2 (`original_acquisition`, with its FMS URL) and `br_20260622.nd2`. The ND2's
   `sha256` column is still empty (issue 1).
6. **No receipt records output hashes.** The mask hashes above are the files' current hashes. Their write
   times sit inside the receipt windows, which is the only link between the files and the runs.
7. **Run 3's precondition is not recorded.** BFS skips label-free prediction when its outputs exist, so the
   published run 3 can only have replaced run 1's `LabelFree_Crop` C2/C3 after they were removed. Nothing records
   that removal (see [Rerun on BFS main](#rerun-on-bfs-main-df2b8ce56-2026-10-31)).
