# Graphical abstract: "Denoising is all you need"

**What it is.** A 1200 × 1200 px, 300 dpi RGB TIFF, plus a PDF of the same page. It shows three views of one colony
crop: raw CAAX, restored CAAX, and restored-input fine-tuned CPSAM cell labels with colours by label id. Below them
are three schematic icons (Measure / Classify / Track) that are not data. It is built by bfs-paper-figures
`bfs-figures graphical-abstract` (`src/bfs_figures/workflows/figures/graphical_abstract.py`).

**The image is the Figure 3 low-irradiance example.** Scene **F3-L-S00**:
- acquisition `3500008161_20251118_Nikon1_3.15_40.6.nd2`, 488 nm at 140 mW/cm²;
- native XY plane z = 190 (95 µm), section 3 of `data/figure3_matched_review/low_sections.npz`;
- the same plane Figure 3F draws.

The labels are model output, not ground truth.

Figures repo: PR #8 head **958e372ae92762d2ba15a16d0a063737fad42f5e**. The published files were provenance
version 18 (built 2026-10-27 21:10 UTC at `995c91b`). **Since 2026-10-30 they are version 21**, rebuilt from the Figure 3
section regenerated on BFS main `defadd9e6` (TIFF `1959a5e7…`, PDF `22292872…`; bfs-paper-figures #17, merge
`4955410`). The current files, routes and checks are in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). The rest of this guide describes version 18
and its 2026-10-27 checks:

| File | sha256 | Last changed |
|---|---|---|
| `figures/graphical_abstract.tif` | `2893228f911a8ca9952a7130fa792ec4c383a4e51bffcb34c782e366f252b6bf` | `2d8292c`, 2026-10-21 |
| `figures/graphical_abstract.pdf` | `8d5e110edabc53bbdb8299cd60c874525186febe3a6c26794c330379a8e87ed4` | `958e372`, 2026-10-27 |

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
| Graphical abstract | `bfs-figures graphical-abstract`, 3 s; with the comparison: `verification/run_tier1.sh` | Re-cut the tiles from the four renders: `BFS_ABSTRACT_RENDERS=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/bfs_movies uv run --frozen --extra images bfs-figures extract-abstract-tiles` (needs `ffmpeg`); compare `data/abstract_modalities/tiles.npz` and its sha256 in `metadata.json` | The renders were made from BFS outputs by scripts that are recorded nowhere |

The published abstract is the three-modality grid of figures #32 (2026-11-13), drawn from
`data/abstract_modalities/` (nine tiles cut from four BFS renders, with their sha256 in `metadata.json`). The
Figure 3 section chain that the rest of this guide describes built the abstract before #32. It is the record of
that version and no longer feeds the published file.

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/graphical_abstract.pdf` | `d8990d8e6675ef5e71ccb519bad13f720e9a28b7b918196633f43b87059b1d29` |
| `figures/graphical_abstract.tif` | `9e2082e16eb6960131fd6ae8e5f4a1fc2487495a414d2d2c5986e6ef90b979dd` |

## Tier 1: rebuild from the frozen data

```bash
cd "$FIGREPO"                          # at $FIGREPO_COMMIT
uv sync --frozen --extra images        # --extra images is required (scikit-image, tifffile)
uv run --frozen --extra images bfs-figures graphical-abstract
#   -> results/<date>/graphical_abstract/graphical_abstract.{pdf,tif,png}; about 3 s
sha256sum results/<date>/graphical_abstract/graphical_abstract.tif figures/graphical_abstract.tif   # compare with the published file
#   (2893228f… was the published TIFF of the section-based abstract checked on 2026-10-27, before figures #32)
```

Before figures #32 the build read only `data/figure3_matched_review/low_sections.npz` (`21f6887b…`) and `metadata.json` (`41b56614…`); since #32 it reads `data/abstract_modalities/` instead ([above](#regenerate-three-tiers)).
`load_views` refuses an npz whose sha256 differs from `metadata.json`. The tier-1 script rebuilds the abstract and
compares it with the published files, using the shared `../fig1_platform/verification/tier1/compare_builds.py`:

```bash
FIGREPO=<figures checkout> PUBLISHED=<its figures/ or a copy> OUT=<new dir> \
    bash <BFS checkout>/reproducibility/graphical_abstract/verification/run_tier1.sh
```

**Result:**

| Output | Status |
|---|---|
| TIFF (the journal file) | **Byte-identical** (`2893228f…`); 1200 × 1200, RGB, 300 dpi |
| PDF | Differs from the published bytes **only in `/CreationDate`**, the build timestamp. How many bytes differ depends on when it is built: 5 in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/compare.out`, and 4, 5 and 6 in other recorded builds (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/compare.out`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/ga_tier1.out`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/fig1_tier1.out`). Identical after masking that value. Pages pixel-identical at 144 and 288 dpi. |
| build PNG | `b92489a4…`, equal to the hash in the published provenance record |
| `preview/graphical_abstract.png` | Rendered from the rebuilt PDF by `publish_figures._render_preview`: **pixel-identical** |
| isolated rebuild (`scripts/verify_crm_reproduction.py`, F:/D: blocked) | pixel-identical; PDF bytes differ only by date (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/crm_report.json`) |

**Why the PDF can never be byte-identical** (true up to `958e372`; since figures `3590b76`, 2026-10-28,
`graphical_abstract.py` passes `metadata={"CreationDate": None}`, so the PDF is byte-stable).
`graphical_abstract.py` called `fig.savefig(pdf)` without fixing the metadata, so matplotlib writes the local build time as `/CreationDate`. The committed PDFs of 2026-10-21 (`cbc2069`)
and 2026-10-27 (`958e372`) also differ only in that field. Setting `SOURCE_DATE_EPOCH` makes the value fixed but
written in UTC (tested: `D:20261027211029Z`), so it still would not match the published `-07'00'` string. A fixed value needs a change in the
figures repo, for example `metadata={"CreationDate": None}`, which omits the field (tested). That is a decision for the authors. Figure 1's PDF is
assembled by a different path and is byte-stable.

Byte identity of the TIFF was shown with the runtime and Windows Arial fonts listed in
`../fig1_platform/README.md` (Tier 1). Other fonts were not tested.

## Tiers 2 and 3: raw data → BFS runs → the frozen sections (before figures #32)

The upstream chain is the Figure 3 chain. It is documented in `../fig3_caax/README.md`:
- the inputs are the archived crops of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640`;
- the masks come from the z-smoothing study, one of the 16 reused cases listed under "Where the 400 published masks
  are".

What the abstract uses, and what was re-checked here (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/t2_abstract.out`):

| Layer | Archived source | sha256 |
|---|---|---|
| raw | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed/Raw_Crop/3500008161_20251118_Nikon1_3.15_40.6_S0/…_C0_T0001.tif` | `7b1ca455…` |
| restored | `…\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\3500008161_20251118_Nikon1_3.15_40.6_S0\…_C0_T0001.tif` | `e176e43b…` |
| labels | `F:\BFS_CAAX_z_smoothing_20260919\restored\runs\cpsam\F3-L-S00\a3.09_p-6_normal_z2_xy0\cell.tif` | `bd933da7…` |
| scoring receipt of the labels | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921/analysis/cases/F3-L-S00/cpsam/restored/cell_by_nuclei_expand/complete.json` | `4ec0e7d8…` |

All six sources of the low-power section asset match their recorded sha256, as do the three receipts. The other
three sources are the raw-input CPSAM, the restored cpdino and the historical comparison mask, which the abstract
does not draw.

**Staging.** `scripts/stage_figure3_orthogonal.py --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921` (figures repo) takes
the native plane from each source. For the label layers it first zeroes every label outside the 3-D scoring
eligibility set (`score_matched_benchmark.keep_ids`, recorded as `eligible_labels`).

**Re-checked:**
- The raw, restored and filtered-label planes at z = 190 rebuilt from the archived TIFFs are **array-identical** to
  `raw_3_xy`, `restored_3_xy` and `restored_pred_3_xy`.
- The plane holds 83 labels before the eligibility filter and 80 after.
- The crop the abstract draws (largest connected label region × 1.24, centred) is y0 = 349, x0 = 229, 700 px
  (113.8 µm) square, with 80 labels in view.

**Legend settings, read from the run folder of `cell.tif`:**
- `result.json`: model cpsam, input restored, threshold −6, anisotropy 3.09, cell flow smoothing z/xy 2/0; the eval
  calls were CP −3 (guiding nuclei) then CP −6 (cells).
- `processing_parameters.csv`: `seg_downsample=2`, `seg_relabel_mode=cell_by_nuclei`,
  `seg_boundary_mode=expand_cells`, `seg_keep_unmatched=true`, `seg_use_tensorrt=true`.
- Models:
  - cells `F:/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_cpsam/models/models/CAAX_cell_3D_compare_cpsam`;
  - guiding nuclei `C:\dev\BFS2_2.30.1_3.13\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino`.

The Figure 3 guide gives the code commit, the environment and the TensorRT engines. The commit is `ef0a2c2`. It is
not on main, but since 2026-10-27 it is public on GitHub as branch `archive/fig2-4-ef0a2c2b`
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`). The local clone `C:\dev\BFS_gui_workstation_handoff\BFS` still holds it
too.

**Display.** The windows come from `metadata.json` `image_limits`: raw 90–200 and restored 0–48205. These are the
Figure 3 windows; the legend calls them condition-specific.

## Run it yourself: GUI and headless

**The abstract's labels came from a job runner, not from `bfs batch` or the GUI.** They are one case of the Figure 3
z-smoothing study, `F:\BFS_CAAX_z_smoothing_20260919`.

- **Runner.** `scripts/caax_smoothing_sweep.py` at `ef0a2c2`. Its `provenance/code_version.json` records that
  commit and the sha256 of the runner and of `bfs2/segmentation/orchestrator.py`.
- **Subcommands** (argparse in that file): `prepare --project <new root>`, then `supervise --project <new root>`,
  which starts one `series-worker --model <cpsam|cpdino> --gpu <n>` per model, then `report --project <new root>`.
  `prepare` refuses an existing root (`exist_ok=False`). It reads the two parameter-optimisation projects named in
  `SOURCES` (`F:/BFS_CAAX_parameter_optimization_20260919` and the raw one).
- **Not recorded.** The command line used on 2026-09-19 is not in `logs/` or `provenance/`. The runner was not
  run here.
- **Regenerated on BFS main (2026-10-29/30).** The Figure 3 regeneration on main `defadd9e6` covers this case:
  `F3-L-S00__cpsam__restored`, run on GPU by the Figure 3 job runner
  (`republish_v5\fig3\tools\run_case.sh F3-L-S00__cpsam__restored`, archived in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish/`; only paths differ, see
  [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run)). The abstract at bfs-paper-figures
  `4955410` is drawn from the regenerated Figure 3 section, with figures #19's label colours (TIFF `1959a5e7…`).

**The parameter CSV of this case** is the `processing_parameters.csv` that the runner wrote beside `cell.tif`
(`write_csv(dest / "processing_parameters.csv", …)` just before `run_segmentation`, `caax_parameter_sweep.py` at
`ef0a2c2`). It is pinned as `paper_params/z_smoothing_F3-L-S00_cpsam_restored_processing_parameters.csv`, with CR
removed; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/paper_params/SOURCES.out` has both sha256.

It does not hold everything the run used:

- **Format.** It is the `params` dict as two columns, `Parameter,Value`, not BFS's four-column CSV.
- **Model objects.** The runner sets the cell model's `invert` flag on the loaded model object (`False` here,
  `result.json`), and passes both loaded models to `run_segmentation` directly. Neither is in the CSV.
- **Tile grid.** It has no `seg_tile_grid` row, and current main would fill that row with `anchored`.

It passes `bfs tune analyze --stages segment` with no findings, on main `f30b1d277` (2026-10-27,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/paper_params/tune_analyze.out`) and on `df2b8ce56` (2026-10-31, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/paper_params/tune_analyze_df2b8ce56.out`). The
commands are in `../fig1_platform/README.md`, "Run it yourself". On current main a run would also need
`seg_tile_grid=cellpose` (the CSV has no such row) and `seg_roi_extend_dim_edges=False` (#825/#857), as every Figure 3
case of the regeneration set them.

**No per-stack GUI equivalent is given.** A Segment-page run with this CSV on the restored F3-L-S00 crop is
possible, but it is a different code path. The runner calls `orchestrator.run_segmentation` with explicit input
overrides and a model wrapper, and nobody has compared the two. For why the GUI and `bfs batch` agree where they
were compared, see `../fig1_platform/README.md`, "Run it yourself".

**Beaker.** The abstract's labels came from a job runner, so there is no `bfs batch` step to run on Beaker. The
tier-1 figure build needs no GPU and runs wherever the figures repo's environment does.

**Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31.**

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Segment (the abstract's cell labels) | not available (job runner; no per-stack GUI equivalent is given) | not available (job runner; the case's CSV passes `bfs tune analyze` on `df2b8ce56`) | not available (job runner, no `bfs batch` step) |

- **What ran on GPU.** The job runner, executed on GPU on 2026-10-29/30 on main `defadd9e6` (the Figure 3
  regeneration, above). Nothing that makes a mask changed between `defadd9e6` and `df2b8ce56`.
- **Raw inputs.** The F3-L ND2 is public on S3 (Figure 3 guide). Its black reference is not an FMS file and still
  needs `\\allen`. (Corrected 2026-11-12: `br_20251119_Nikon1.nd2` is an FMS file with a public S3 copy, as the Figure 3
  guide has said since 2026-11-01.)

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| TIFF from frozen data | **Byte-identical** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/compare.out` |
| PDF from frozen data | Identical except `/CreationDate`; pixel-identical | same |
| Sections from archived TIFFs | **Array-identical** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/t2_abstract.out` |
| Legend parameters | Match the run folder | `t2_abstract.out` |
| Masks from raw data | **Not regenerated** (as of 2026-10-27). The Figure 3 guide lists the 16 z-smoothing tuning-stack masks, this one included, as never regenerated. Since 2026-10-30 the abstract draws the case regenerated on main `defadd9e6` ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)) | `../fig3_caax/README.md`, Bit-exact table |

## Gaps

- The abstract inherits every Figure 3 gap: a model-derived reference, code (`ef0a2c2`) that is on an archive branch
  rather than on main (version 18; version 21's labels are main `defadd9e6`'s), and unrecorded preprocessing settings
  (see `../fig3_caax/README.md`).
- The launch command of the z-smoothing study that made the labels is not recorded (see "Run it yourself").
- The PDF timestamp cannot be reproduced without a change in the figures repo (above).

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For the abstract: `fig4_rep_F3_sam_atten`'s `post.py final`, which would have rebuilt it, exited 1. The published abstract has since been redrawn from renders (figures #32), so this chain no longer feeds it. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0 plus two commits that change no code). The "current main" statements earlier in this
guide are kept as of their dates. Every check below ran on the CPU on 2026-11-12. The outputs are in
[`verification/main_1f79d49aa/`](verification/main_1f79d49aa/) and in the Figure 3 guide's
[`verification/main_1f79d49aa/`](../fig3_caax/verification/main_1f79d49aa/).

### What is published (bfs-paper-figures main `b9e05d5`)

| File | sha256 | Built |
|---|---|---|
| `figures/graphical_abstract.tif` | `1959a5e704e0b53a7757f4d8b8d0afd7ce548a632f6b2147ed3d12540d85e3ca` | provenance v21, 2026-10-30 22:27 UTC at `5526b2c`; merged with #17 (`4955410`), with #19's label colours (`418613d`); unchanged since |
| `figures/graphical_abstract.pdf` | `22292872491b0c340e268bab0729e2442ea232f8231f3fe27528e6e5830f0eff` | the same build |

- **Inputs.** `low_sections.npz` `5abae632…` and `metadata.json` `844f6abf…`, the Figure 3 data of `10ec4ab`.
- **The section the abstract draws** (section 3, z = 190) has the same raw, restored and historical-comparison planes
  as version 18; all 36 image and comparison arrays of the asset are equal. Its restored-CPSAM label plane now holds 73
  eligible labels, against 80 in version 18
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/main_1f79d49aa/section_diff.out`).
- **The labels** are `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/F3-L-S00__cpsam__restored/cell.tif`, sha256
  `1aea0088…`, 682 cells. They were made on main `defadd9e6` by the Figure 3 job runner from the Figure 3 pin
  `F3_cpsam_restored_cellpose.csv` (`603916d8…`), with `seg_roi_extend_dim_edges=False`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/main_1f79d49aa/ga_case.out`).
  - That row matters for this case: with #825's ROI growth the box would end at z = 112 instead of the published 105
    (boxes `[0, 105, 121, 895, 44, 561]` and `[0, 112, …]`, as z, y and x ranges).
  - The z-smoothing CSV pinned in `paper_params/` belongs to version 18. It differs from the Figure 3 pin only in
    `project_root`, the GPU index and the two tile-grid rows the pin adds
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/main_1f79d49aa/pin_vs_fig3_pin.out`).
  - It still equals its F: source (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/main_1f79d49aa/pin_sources.out`).
- **The files still match.** The image, label and historical-comparison sources in `metadata.json` re-hash to their
  recorded sha256, and the run of record's staged section files equal `data/` at `b9e05d5`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/figmain_hashes.out`).

### Reruns on main

- **On main `defadd9e6`, 2026-10-29/30.** The case was regenerated as part of the Figure 3 run of record. No commit
  since then changes a `3d_flows` mask. The reasoning, commit by commit, is in
  [the Figure 3 guide](../fig3_caax/README.md#status-on-bfs-main-1f79d49aa-2026-11-12).
- **Beaker regen chain `fig3_rep` (image v2.40.0, L40S).** It gave 681 cells for this case, against 682
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/main_1f79d49aa/ga_case.out`). The abstract's Beaker rebuild is the `post final` step,
  which runs after the Figure 4 chain. That step has not run yet (`fig4_rep_F3_sam_atten` is pending), and the Figure 3
  assembly it needs crashed (Figure 3 guide).
- **Nothing was made on `1f79d49aa` itself.**

### Route status

| Route | Tier | Status | Evidence |
|---|---|---|---|
| `bfs-figures graphical-abstract` at figures main `b9e05d5` (`verification/run_tier1.sh` with `FIGREPO` and `PUBLISHED` at that commit) | 1 | verified_on_main | The regen `post final` dry run rebuilt `graphical_abstract.pdf` and `.tif` byte-identical to `4955410` ([`../regen/routes/fig2_4.md`](../regen/routes/fig2_4.md#post-dry-run)). The abstract is unchanged between `4955410` and `b9e05d5`. Since `3590b76` the PDF is byte-stable too. Not re-run here, because of the figure freeze and the S10 timing run. |
| From a plain BFS run folder: figures #29 (open when checked; merged 2026-11-12 as `3cc50a8`) `stage_from_run.py <run> --figure figure_3`, then `rebuild_from_run.py` | figure build | valid_static | The Figure 3 stager writes the abstract's section asset. Commit `9251b00` reports it rebuilds the abstract byte-identically from the republish masks laid out as BFS projects. That was not repeated here. |
| Figure 3 job runner, case `F3-L-S00__cpsam__restored` | 2 | fixed (command in the Figure 3 guide; not run, GPU) | The archived `cases.jsonl` names the pins under the gone `D:\BFS_tracking_figure`. Point a copy at `../fig3_caax/paper_params/segmentation/`. The runner runs only on `defadd9e6`. |
| `bfs batch`, F3-L cpsam restored arm, through `four_columns.py` with `seg_roi_extend_dim_edges=False` (the Figure 3 headless route), then the #29 stager | 2 | valid_static | The copy loads as set on `1f79d49aa` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/check_pins.out`). Not run for this arm. Before #29 this route did not exist ("not available" above). |
| GUI Segment page with the same copy | 2 | valid_static | The same CSV. Not run. The GUI writes the same project layout the stager reads. |
| The version-18 z-smoothing runner (`scripts/caax_smoothing_sweep.py` at `ef0a2c2`) | 2 | not_available | Not on main, and its launch command was never recorded (above). |
| Beaker | 2 | broken_open | There is no `bfs batch` route of its own. The regen chain `fig3_rep` holds the case, but its assembly crashed and `post final` is pending (Figure 3 guide). |

### What remains

- **No abstract was built from a `1f79d49aa` run**, and the case was not regenerated on `1f79d49aa` itself.
- **Tier 1 at `b9e05d5`** was not re-run here. That is a deferred check.
- **The Beaker rebuild** waits on the Figure 3 assembly and the Figure 4 chain. That belongs to the regen queue.
- **The version-18 runner's launch command** stays unrecorded. It no longer matters for the published file.
