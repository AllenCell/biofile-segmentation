# Figure 3 (CAAX membrane): whole-cell segmentation agreement, reproducible workflow and scoring

Covers **Figure 3**, the **Figure 3E/F enlarged companion** (`figure_3_montage`) and **Figure S4** (cell segmentation
montage across four depths), as first built in the earlier private figures repository (bfs-paper-figures PR #8 head
`958e372ae`); today they are built in AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`.

- **Tier 1** rebuilds all three from the frozen figure data: step 5, `verification/tier1/`.
- **Tier 2** traces raw data → BFS segmentation → scoring → frozen tables and sections: steps 1–4 and 6,
  `verification/sections/`, `verification/rescore/`.
- **What was re-checked on 2026-10-27:** every PDF rebuilt byte-identical; every committed section re-derived
  from the archived volumes; 2 scenes rescored and all tables re-exported identical; all 400 masks re-hashed.
- **Since 2026-10-30 the published pages are not the PR #8 build.** They are drawn from all 400 masks regenerated on
  BFS main `defadd9e6` (bfs-paper-figures #17, merge `4955410`). Figure 3 and the companion were redrawn on
  2026-11-08 with new contour keys and AP labels only (#20, `f3e7b1e`). The current files, routes and checks are in
  [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). The rest of this guide describes the
  PR #8 build and its 2026-10-27 checks, unless a section gives another date.

**Dataset.** Two single-timepoint Nikon1 acquisitions of the same cell line (plate 3500008161, 18 November 2025).
They used different wells at two 488 nm laser settings, with 640 nm at 40.6%. Each power has 25 scenes:

| Cohort | Record ids | Acquisition | Irradiance | Voxel (z, y, x) |
|---|---|---|---|---|
| High | `F3-H-S00`…`F3-H-S24` | `3500008161_20251118_Nikon1_25.23_40.6.nd2` (488 nm at 25.23%) | 1,120 mW/cm² | 0.5 × 0.161888 × 0.161888 µm |
| Low | `F3-L-S00`…`F3-L-S24` | `3500008161_20251118_Nikon1_3.15_40.6.nd2` (488 nm at 3.15%) | 140 mW/cm² | 0.5 × 0.1625 × 0.1625 µm |

Channel C0 is CAAX (membrane) and C1 is H2B (nuclei). A record id `F3-H-Sxx` is scene index xx.

**Original containers** (not opened here):

- High: `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/643/9cb/7ac/168/b52/9f8/64e/c91/a26/bb3/f9/3500008161_20251118_Nikon1_25.23_40.6.nd2`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/CAAX_FineTuning/file_list_20260325_181524_cloud_nd2path.csv`).
- Low: `\\allen\programs\allencell\data\proj0\886\6e2\b76\915\116\2eb\d4f\b9c\1e4\967\0f\3500008161_20251118_Nikon1_3.15_40.6.nd2`
  (`F:\Project_3.13_single tp_3.15%_488_40.7%_640\paths_csv\file_list_20260419_153449.csv`).

**What the figure starts from.** The segmentation inputs are the archived preprocessed crops. In WSL, `F:\` is `/mnt/f/`.

- High: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning/preprocessed/{Raw_Crop,BROffsetCorrected_AttenuationCorrected_Denoised_Crop}\<scene>\<scene>_C{0,1}_T0001.tif`
- Low: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed/{…same two folders…}`

**Figure build (the 2026-10-27 record).** The earlier private figures repository, bfs-paper-figures PR #8, branch
`docs/manuscript-review-sync`, head **`958e372ae92762d2ba15a16d0a063737fad42f5e`**. This guide covers three artworks
built there:

| Artwork | Command | Workflow → renderer | Published file sha256 | Provenance record |
|---|---|---|---|---|
| Figure 3 | `bfs-figures figure-3` | `workflows/figures/figure_3.py` → `library/visualize/matched_reference.py::render(3, …)` | `figure_3.pdf` = `.ai` `b1aa692f95ecfcb4ea532021db6eb0d03c7b5fb142fcd4f9dc458abd9dba0b68` | `figures/provenance/figure_3.json` v22, built 2026-10-27 at `995c91b` |
| Figure 3E/F enlarged companion | `bfs-figures figure-3-montage` | `figure_3_montage.py` → `matched_reference.py::render_cell_montage` | `figure_3_montage.pdf` = `.ai` `2cd573c34dc1e14b279a33e3660e7dee8bb196410f26900bcc47c888ad87e38e` | `figure_3_montage.json` v7 |
| Figure S4 (4 pages, one per model) | `bfs-figures supp-figure-4` | `supp_figure_4.py` → `library/related_supplements.py::render(4)` → `visualize/alternative_model_montages.py::render(3, …)` | `supp_figure_4.pdf` = `.ai` `23a0d2bb6d9878600b8a4c7b5ecc52d0f03e62aeeafaf7650b3aeaf7a7b04b3d` (page hashes in "Expected outputs") | `supp_figure_4.json` v22 |

- **Figure 3 changed once since the version-18 artwork (`057b9a70…`) that the first edition of this guide
  described.** Provenance v21 (`9e99b9a`, 2026-10-22) set `CNR_LIMITS[3] = {"high": (0, 8), "low": (0, 7)}` in
  `matched_reference.py`, so the low-irradiance panel D axis now ends at 7 instead of 8. Every data file the page
  reads is byte-identical between `1ad05aa78` and `958e372ae`, and a raster comparison of the v18 and v22 PDFs
  confines every changed pixel to that panel (x 97–169 mm, y 148–204 mm on the 174 × 279 mm page).
- The montage has been byte-identical since provenance v4 (2026-09-24).
- **S4 is a new supplement at PR #8.** The `supp_figure_4` of `1ad05aa78` was a different page (reference-free
  inter-model agreement, inputs `consensus_by_*.csv`). Provenance v18 (`b7f36a3`, 2026-10-22) first drew it from the
  Figure 3 sections alone. v19–v20 (`c92c3ba`, `9e99b9a`) added `alternative_models.json` and the three other
  models' sections, with `MODELS = ("cpsam_v2", "cpdino", "cpdino-vitb")`. By v21 (`a80b51d`, 2026-10-23) a CPSAM
  page had been added in front (`MODELS` has four entries), and the PDF has kept those bytes since.
- `figures/BUILD.json` lists git blob SHA-1 values, not sha256. The provenance records carry 16-character
  sha256 prefixes.
- The provenance records name BFS `2.32.0` at `458e2bfe`. That is the release version that
  `provenance._bfs_version` read from a local BFS checkout's `origin/main` at build time. These three artworks
  import no BFS code and run no inference.

**The scoring reference is model-derived, not manual.** Each scene's reference is the fine-tuned **cpdino**
prediction on **restored** input. It uses the same settings as every prediction and is held fixed across all four
models and both inputs. So restored cpdino is a literal self-comparison and scores 1.0 by construction. Every other
curve measures *agreement with cpdino*, not biological accuracy. No human annotation enters any Figure 3 number (§3).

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
| Figure 3 | `bfs-figures figure-3`, 20 s; with the comparison: `verification/tier1/build.sh` | In `$FIGREPO` (AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`): `uv run python scripts/rebuild_from_vast.py` re-derives into `results/from_vast/` the nine committed tables that are computed from processed outputs on VAST and reports each as identical or DIFFERENT (`--list` names them and their VAST sources). None of them is a Figure 3 table: Figure 3 and S4 read `data/figure3_matched_review` and `data/figure3_reference_options_2026-09-23`, which come from the BFS runs (tier 3). The Figure 3 republish outputs (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3`) feed two covered tables of other items: `boundary_alignment` (`data/boundary_alignment_2026-10-15`, Figures S3 and S5) and `figure4_overlays` (`data/figure4_overlays`, Figure 4 and S6). `uv run python scripts/rebuild.py` then builds the figures from the committed tables. Step 6 below re-extracts the sections from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning` and `…/inputs/Project_3.13_single tp_3.15%_488_40.7%_640`, and `verification/rescore/rescore.py` repeats the 2-scene rescore. The `figure_3` stager has not been fed from VAST (job-runner layout). [`../regen/jobs/fig2_4/v5/fig3/assemble.sh`](../regen/jobs/fig2_4/v5/fig3/assemble.sh) is the historical record of how the published Figure 3 data were first assembled: it needs the earlier private figures repository at `958e372` and workstation folders, so it is not a route | Headless or Beaker `fig3_F3L_pre`, `fig3_cpsam_raw`, `fig3_rep_H`, `fig3_rep_L_cpsam`, `fig3_rep_L_dino`. On the v2.40.0 queue `fig3_F3L_pre` and both `fig3_rep_L_cpsam` attempts failed |
| Figure 3E/F companion | `bfs-figures figure-3-montage`, 28 s | `verification/sections/reextract.py` (CPU); stager `figure_3` | as Figure 3 |
| Figure S4 | `bfs-figures supp-figure-4`, 94 s | `verification/sections/reextract.py` (CPU) for the 6 alternative-model npz; stager `figure_3` | as Figure 3 |
| Graphical abstract | see the [graphical abstract guide](../graphical_abstract/README.md#regenerate-three-tiers): since figures #32 it no longer draws a Figure 3 section | | |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_3.pdf` = `.ai` | `aab6d9f608f3597e7207864fe3ad4f2bf57c7254ee397758ebb2830055892729` |
| `figures/figure_3_montage.pdf` = `.ai` | `da069bc2f7f34076d328d64018489d5235d99aea9f9b1dbdee22f18498f495df` |
| `figures/supp_figure_4.pdf` = `.ai` | `f0efe371234b20bf08563c877834f265926ebbca04816098b97d87c63da872e1` |
| `figures/supp_figure_4_page1.pdf` | `544ef09cb9c8d9d54534204c0174bc96359a601c0375195efd41b86fe73ec3e2` |
| `figures/supp_figure_4_page2.pdf` | `a23320ca2bfaff868d840ae4a03d008c9933df5b982d07ce2c3e8dd3952052af` |
| `figures/supp_figure_4_page3.pdf` | `cb160ee9d6c3b8b9c029b19b49b40b0dd3902358b6ed67fb0fb7e5347c7352e2` |
| `figures/supp_figure_4_page4.pdf` | `49722ed7048a341f739a1793f0e9627b8d65bfda2dc2a081c4f8382981550072` |

## Where every number comes from

All tables are in bfs-paper-figures `data/figure3_reference_options_2026-09-23/matched_cpdino/`. They are
byte-identical to `F:\BFS_figure3_reference_options_20260923\tables\` (sha256 checked for all 7 files), and
identical at `1ad05aa78` and at PR #8 head `958e372ae`. On 2026-10-27 all 7 were re-exported from the 50 archived
scene folders with the repository's own `export()`, and every one came out identical (`.gz` compared after
decompression; step 4).

| Panel | What is plotted | Data file | Computed by |
|---|---|---|---|
| A, B | Mean whole-volume AP against IoU threshold 0.50–0.95, 25 scenes per power. Restored lines are solid and raw lines dashed. The grey 0.743 line is a contextual 2-D inter-annotator AP@0.5 from Pachitariu, Rariden and Stringer 2025; it is not our data. | `figure_3_cell_by_nuclei_expand_ap.csv` (160 rows) | Per scene: `score_matched_benchmark.ap_scores`, which computes AP = TP/(TP+FP+FN) after one-to-one Hungarian matching. Scenes are averaged by `render_matched_benchmark.panel_tables`. Both are called from `scripts/score_figure3_reference_options.py`. |
| C | Reference recall at best-overlap IoU ≥ 0.5, and mean best-overlap IoU including misses (as 0), against cell z-centroid. Bins are 10 µm and need n ≥ 30. | `figure_3_cell_by_nuclei_expand_depth_and_cnr.csv`, rows `accuracy_vs_z_centroid_um`, `mean_iou_vs_z_centroid_um` (200 + 200) | `score_figure3_reference_options.compare` gives the per-reference best IoU, then `panel_tables`. |
| D | The same two metrics against local intrinsic CNR of the raw CAAX image, in 1-unit bins with n ≥ 30. The axis runs 0–8 for high and 0–7 for low irradiance (provenance v21 onward; v18 drew 0–8 for both). The legend's panel table still says "shared 0–8 CNR range" (Discrepancies). | Same file, rows `accuracy_vs_local_cnr`, `mean_iou_vs_local_cnr` (120 + 120) | `score_matched_benchmark.reference_info`. Signal is the cell's mean raw intensity. Background is unlabelled voxels over the cell's z span, widened until at least 20,000 voxels. CNR = (signal − bg mean) / bg SD. |
| E, F | High and low S00: XY at z = 15 and 95 µm with native XZ/YZ. Magenta is the restored-cpdino reference, yellow is CPSAM on the row's input. | `data/figure3_matched_review/{high,low}_sections.npz` + `metadata.json` | `stage_figure3_orthogonal.py` (extraction) and `cell_orthogonal.image_panel`. `matched_reference.verify_image_identity` binds the displayed masks to the `stack_scores.csv` hashes. |
| page checks | 400 rows; 25 per power × model × input; 50 self-comparisons equal to 1; one reference hash per scene | `stack_scores.csv` | `matched_reference.load_scores` |

Shared scoring rules for predictions and references:

- An object is kept only if it has **≥ 2,000 native-grid voxels** and its bounding box lies **≥ 8 px inside the XY
  border** (`score_matched_benchmark.keep_ids`).
- AP thresholds are `np.arange(0.5, 1, 0.05)`.
- Reference counts after these filters are **7,150 (high) and 12,030 (low)**.

The figure page reads only `figure_3_cell_by_nuclei_expand_ap.csv`, `figure_3_cell_by_nuclei_expand_depth_and_cnr.csv`
and `stack_scores.csv`, plus the three `figure3_matched_review` files.

## Figure 3E/F enlarged companion and Figure S4

Neither page plots a number from the tables. Both draw native single-plane label contours over the S00 images,
and both use `stack_scores.csv` only to check that every displayed mask is the scored one.

| Page | What is drawn | Committed inputs (`data/…`) | Checks run by the renderer |
|---|---|---|---|
| Figure 3E/F companion (254 × 220 mm, 1 page) | High (E) and low (F) S00, z = 15, 45, 75, 95 µm, raw and restored rows. XY with native XZ/YZ details. Magenta is restored cpdino CP −6 (the scoring reference), yellow is CPSAM CP −6 on the row's input. Figure 3E/F shows 2 of these 4 planes (15 and 95 µm). | `figure3_matched_review/{high,low}_sections.npz`, `metadata.json`; `figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv` | `verify_image_identity(scores, info, "new_cpdino")` binds the reference and both CPSAM masks to their `stack_scores.csv` sha256 |
| Figure S4 (4 pages, 174 × 151 mm each) | One page per model, in this order: CPSAM, CPSAM v2, cpdino, cpdino-ViT-B. Each page has the same 4 planes for high (A) and low (B), raw and restored rows, against the same magenta restored-cpdino reference. On the cpdino page, the restored row is the reference compared with itself. | Page 1 uses the same files as the companion. Pages 2–4 add `figure3_matched_review/alternative_models.json` and `{cpsam_v2,cpdino,cpdino-vitb}_{high,low}_sections.npz`. | `load_model_views` checks the `stack_scores.csv` sha256 recorded in `alternative_models.json`, each npz sha256, and that each displayed prediction and reference sha256 equals its `stack_scores.csv` row |

**Masks drawn on S4 pages 2–4.** All are `cell.tif` files among the 400 published masks. sha256 prefixes are
shown; the full values are in `alternative_models.json`, and all 12 were re-hashed here. `FR` is
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`, `ZS` is `F:\BFS_CAAX_z_smoothing_20260919`, and every run folder is
`a3.09_p-6_normal` (or `a3.09_p-6_normal_z2_xy0` under `ZS`).

| Model | High S00 raw / restored | Low S00 raw / restored | npz sha256 (high / low) |
|---|---|---|---|
| cpsam_v2 | `FR/jobs/F3_cpsam_v2_{raw,restored}_00/…/F3-H-S00` `4c6103da…` / `2c12be3d…` | `FR/jobs/F3_cpsam_v2_{raw,restored}_00/…/F3-L-S00` `5f0cedec…` / `7f46f6b7…` | `1225d759…` / `a1f18117…` |
| cpdino | `FR/jobs/F3_cpdino_{raw,restored}_00/…/F3-H-S00` `f4ff5d20…` / `5af22e05…` | `ZS/{raw,restored}/runs/cpdino/F3-L-S00` `a20106b0…` / `d46ac9ad…` | `0d3a468b…` / `f5440eec…` |
| cpdino-vitb | `FR/jobs/F3_cpdino-vitb_{raw,restored}_00/…/F3-H-S00` `c2922de5…` / `1604f334…` | `FR/jobs/F3_cpdino-vitb_{raw,restored}_00/…/F3-L-S00` `c4ce05c9…` / `57814f27…` | `f1a94905…` / `061874d8…` |

The CPSAM page and the companion draw the masks named in `metadata.json`:

- High: raw `28f51050…` (`FR/jobs/F3_cpsam_raw_00`), restored `e5f10baf…`, reference `5af22e05…` (`F3_cpdino_restored_00`).
- Low: raw `c2db8aad…` (`ZS/raw/runs/cpsam`), restored `bd933da7…`, reference `d46ac9ad…` (`ZS/restored/runs/cpdino`).
- Images: high raw `f389053e…` / restored `a1e649df…`; low raw `7b1ca455…` / restored `e176e43b…`. These are the
  `Raw_Crop` and `BROffsetCorrected_AttenuationCorrected_Denoised_Crop` C0 TIFFs of each S00.

**How the sections were chosen** (`scripts/stage_figure3_orthogonal.py`, unchanged since `1ad05aa78`):

- **Crop.** The XY crop is the largest connected component of the all-z footprint of the *historical* cpdino-GT mask
  (`CAAX_gt_cpdino_{high,low}`, key `comparison`) plus a 10% margin.
- **Planes and cells.** Each depth's cell is the reference cell nearest a fixed point at 25% height and 47% width of
  that colony. No prediction agreement enters the choice.
- **Windows.** The XZ/YZ windows widen until they hold every centred label in every mask, plus 5 µm.
- **Display limits.** Percentiles 1 and 99.7 of the 4 XY planes for each image.
- **Labels.** Before slicing, each label volume keeps only the labels `keep_ids` retains (≥ 2,000 voxels, ≥ 8 px from
  the XY border), so the contours obey the same eligibility as the scores.
- **Other models.** `scripts/stage_alternative_model_sections.py` takes those same coordinates for the other three
  models and applies the same `keep_ids` filter.

The stager's `scoring_reference` text in `metadata.json` still reads "Fixed historical fine-tuned cpdino; unchanged".
That describes the selection mask, not the reference the pages now draw (Discrepancies).

## Step by step

### 0. Environments

- **Segmentation, as published.** The masks were made on native Windows with an NVIDIA RTX PRO 5000 Blackwell
  (sm_120), one inference slot per GPU, on 2026-09-21/22.
  - Interpreter: `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`, named in the warning lines of `logs\F3_*.log` (for example `…\.venv\Lib\site-packages\cellpose\dynamics.py:541`).
  - Code: the separate checkout `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS` at commit **`ef0a2c2b37f9a4fd5e45344a0dc69d41eb3f4b7e`**,
    branch `feat/cell-fragment-harmonization`. Its working tree is clean. The commit is not on BFS main, but it is
    public as the head of branch **`archive/fig2-4-ef0a2c2b`** of `derekthirstrup/BFS` (pushed 2026-10-27;
    `git fetch origin archive/fig2-4-ef0a2c2b`). The local clone `C:\dev\BFS_gui_workstation_handoff\BFS` is an
    alternate source (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`).
  - Both drivers put that checkout first on `sys.path`, and `publication_caax_worker.worker` asserts that
    `bfs2.__file__` lies inside it.
  - The 3 hashed source files (`provenance/source_hashes.json`) equal the current checkout and the copies in
    `provenance/source/`.
  - Library versions: cellpose 4.2.1.1, torch 2.12.1+cu132, TensorRT 10.16.1.11, numpy 2.5.2. These were recorded
    from that venv on 2026-10-07 (regen receipts). **The venv was not frozen at the time of the run.**
  - TensorRT FP16 engines (`seg_use_bfloat16=False`) are in `F:\BFS_final_figures_20260921\engines\<model>_{cell,nuclei}\…\*.plan`.
- **Scoring and figure, as recorded.** WSL, using the bfs-paper-figures uv environment: Python 3.13.14, numpy 2.5.2,
  matplotlib 3.11.1, pandas 2.3.3, scipy 1.18.1, `uv.lock` sha256 `33724792…`, and Arial font hashes. All of these
  are in `docs/figure2-3-submission-verification.json`. CPU only.
- **Figure build, as re-run here (2026-10-27).** WSL Ubuntu on DT100426, CPU only (`CUDA_VISIBLE_DEVICES=""`).
  - Environment: uv 0.12.1, `uv sync --frozen --extra images` in a checkout of PR #8 head. The `uv.lock` there has
    sha256 `fa624b0053ad6047f652483932b0d08b221974321f67b6abd94f122b3b94d902`, which differs from the `33724792…`
    recorded above.
  - Resolved versions: Python 3.13.12 (`.python-version` says `3.13`), matplotlib 3.11.1, numpy 2.5.2,
    pandas 2.3.3, scipy 1.18.1, scikit-image 0.26.0, tifffile 2026.8.23, pypdf 6.16.2.
  - **The `images` extra is required.** With plain `uv sync --frozen`, all three commands fail with
    `ModuleNotFoundError: No module named 'skimage'`.
  - **Fonts.** `settings/style.py` registers Arial from `/mnt/c/Windows/Fonts`. The four files there hash to the
    recorded values: `arial.ttf` `5f9f2d81…`, `arialbd.ttf` `3680a1bb…`, `ariali.ttf` `c30c71d6…`,
    `arialbi.ttf` `77a0b63c…`. The PDFs embed ArialMT and Arial-BoldMT subsets.
  - A machine without these files falls back to Liberation Sans. That case was not tested, and byte identity is
    not expected there.

### 1. Preprocessing (not re-run; the archived outputs are the inputs)

- **Restored** = black-reference offset subtraction → Z-attenuation correction → Cellpose 3 denoise
  (`denoise_cyto3`, 3-D, percentile 1–99) → 3-D crop. The folder is `BROffsetCorrected_AttenuationCorrected_Denoised_Crop`.
- **Raw** = the same crop with no correction (`Raw_Crop`).
- When it ran:
  - High: 2026-08-09 15:54–16:28 (file mtimes).
  - Low: 2026-04-19 06:38–07:45, roughly four months earlier, by an older BFS build.
- **The exact preprocessing settings are not reconstructable from the project CSVs.**
  - High: the CSV snapshot nearest the run (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/CAAX_FineTuning/processing_parameters_backup_pre_models_163710.csv`)
    names `denoise_method=selfcal`. But its `file_list_csv`/`raw` point at another project's file list
    (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Labelfree_8816_3D_BoundingBox/…`), and its `br_path` is `br_20260622.nd2`. The acquisition's own file list
    and the release manifest name `br_20251118_Nikon1.nd2`.
  - Low: the snapshot `configs\processing_parameters_20260419_071207.csv` says `denoise_method=dynamic`, while the
    current CSV says `constant`.
  - Which black reference and which denoise method each cohort actually used is **not verified**.
- Input image sha256s are not recorded for the restored arm. `release/manifests/by-figure/figure_3.csv` lists them
  as `pending_full_hash`, which is still true at PR #8 head. For the raw arm, `jobs/F3_*_raw_*/project.json` records
  the sha256 of each raw C0/C1 file, and the worker asserted them at run time.
- **Exception:** the S00 C0 images drawn in Figure 3E/F, the montage and S4 are hashed in
  `data/figure3_matched_review/metadata.json`. High restored is `a1e649df…` and low restored `e176e43b…`, and both
  raw files are hashed too. All four were re-verified on 2026-10-27 (step 6).

### 2. Segmentation (4 fine-tuned cell models × raw/restored × 50 scenes = 400 masks)

**Checkpoints.** sha256 was recomputed here and equals `study.json figure3.model_sha256` and the engine receipts.

| Model | Cell checkpoint (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning/training/training/…`) | sha256 |
|---|---|---|
| cpsam | `CAAX_cell_3D_compare_cpsam\models\models\CAAX_cell_3D_compare_cpsam` | `8ffcbad4…0a24` |
| cpsam_v2 | `CAAX_cell_3D_compare_models\model_cpsam_v2\models\models\CAAX_cell_3D_compare_cpsam_v2` | `79776ce9…45e7f8` |
| cpdino | `CAAX_cell_3D_compare_cpdino\models\models\CAAX_cell_3D_compare_cpdino` | `b287c73d…e0a9` |
| cpdino-vitb | `CAAX_cell_3D_compare_models\model_cpdino-vitb\models\models\CAAX_cell_3D_compare_cpdino-vitb` | `0ee92104…94d1` |
| guiding nuclei (all arms) | `C:\dev\BFS2_2.30.1_3.13\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino` | `61402296…7acc` |

**Training data and overlap.** All four cell models were fine-tuned with `bfs train … --masks-dir $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/CAAX_FineTuning/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows`
(`training_command.txt`). The training labels are therefore BFS outputs.

- They were written on 2026-08-09 between 16:55 and 18:53. The project-CSV snapshots on either side of that run
  (`processing_parameters_backup_pre_models_163710.csv`, `…_pre_segmeasure_175354.csv`) name cell model
  `cpsam_20250930_083829` at CP −4 with anisotropy 1, and `nuclei_by_cell`/`reassign` harmonization.
- No evidence of manual correction of those labels was found. The file mtimes match a batch run, and no annotation
  files were found. Correction is **not ruled out**, only not evidenced.
- `training_set.csv` uses **23 of the 25 high-power scenes** (all except S04 and S12) and no low-power scene.

**Pinned parameter CSVs.** These are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/`. Use the `*_cellpose.csv` files
to reproduce the published masks. The `*_anchored.csv` files are for new work only. (2026-11-12: that folder no
longer exists on D:. The byte copies in `paper_params/segmentation/` are what all 400 cases regenerated on main
read: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/pins_vs_republish.out`.)

| CSV | sha256 | INDEX `source` (`/mnt/f/BFS_final_figures_20260921/jobs/…`) |
|---|---|---|
| `F3_cpsam_raw_cellpose.csv` | `7c3d8129…ff36` | `F3_cpsam_raw_00/runs/cpsam/F3-H-S00/a3.09_p-6_normal/processing_parameters.csv` |
| `F3_cpsam_restored_cellpose.csv` | `603916d8…466a` | `F3_cpsam_restored_00/…` |
| `F3_cpsam_v2_raw_cellpose.csv` | `057c597f…0b67` | `F3_cpsam_v2_raw_00/…` |
| `F3_cpsam_v2_restored_cellpose.csv` | `36dd6f59…8545` | `F3_cpsam_v2_restored_00/…` |
| `F3_cpdino_raw_cellpose.csv` | `a7cba7b9…f8294` | `F3_cpdino_raw_00/…` |
| `F3_cpdino_restored_cellpose.csv` | `1a0350b1…7b00d` | `F3_cpdino_restored_00/…` |
| `F3_cpdino-vitb_raw_cellpose.csv` | `b2620d33…b150` | `F3_cpdino-vitb_raw_00/…` |
| `F3_cpdino-vitb_restored_cellpose.csv` | `7f6590e9…84b0e1` | `F3_cpdino-vitb_restored_00/…` |

**What the pinned CSVs differ in.**

- Against its INDEX source, each pinned CSV adds only two keys: `seg_tile_grid=cellpose` and `seg_tile_grid_halo=False`.
- Against all 400 published per-case CSVs, the differences are:
  - those two keys;
  - `project_root` and `seg_gpu_device(s)`;
  - `seg_roi_enable` (`True` → `false`) for the 16 L-S14/L-S24 replacements only.
- The eight CSVs differ from each other only in `seg_model_cyto` (plus `project_root` and the GPU index). **Raw and
  restored CSVs of a model are otherwise identical.** The input condition is not in the CSV: both name
  `seg_*_input_source = Black Ref + Attenuation + Denoised`. The worker passed the raw or restored files as explicit
  `nuclei_input_override` / `cyto_input_override`. A raw-arm rerun must do the same.
- **INDEX.json `source_sha256` is not the sha256 of the source file on disk.** It matches the source with CRLF
  converted to LF (the job CSVs are CRLF). This holds for all 16 fig3 entries, and the same convention applies to
  fig2 and fig5.

**What `a3.09_p-6_normal` means.** It comes from `publication_caax_worker.condition_tag`:

- **a3.09** is `seg_anisotropy_override_value=3.09`, which is 0.5 / 0.161888 = 3.0885 rounded (`anisotropy_ratio`).
- **p-6** is the **cell probability threshold** `seg_cell_cellprob_threshold=-6`. It is *not* a percentile.
- **normal** means CAAX is not intensity-inverted. The worker's `invert` phase inverts it, and no figure mask uses that phase.

The 16 reused tuning-stack masks carry the explicit suffix `_z2_xy0` (z/xy flow smoothing 2/0), which equals the
base-CSV values.

**Other settings fixed in every case.** All of these were checked in all 400 per-case CSVs and receipts:

- 2× downsampling, `3d_flows`, TensorRT on.
- Cell: min_size 2000 on the downsampled grid, flow_threshold 0, niter 0 (Cellpose's 200 was applied), smoothing z/xy 2/0.
- Guiding nuclei: CP −3, smoothing 1/0, niter 1000, min_size 200.
- Harmonization: `seg_relabel_mode=cell_by_nuclei`, `seg_boundary_mode=expand_cells`, `seg_keep_unmatched=true`,
  `seg_merge_cell_fragments=false`.
- All 400 `result.json` carry a `boundary_expansion` audit.
- Automatic ROI on, except the 16 replacements.

**Where the 400 published masks are.** Each mask is `cell.tif`; `cell_before_harmonization.tif`, `nuclei.tif` and
`nuclei_before_harmonization.tif` sit beside it. All 400 sha256 values (350 predictions plus 50 restored-cpdino masks that double as references) were
recomputed here and equal `source_masks.json`.

- 368 are in `F:\BFS_final_figures_20260921\jobs\F3_<model>_<input>_<NN>\runs\<model>\<record>\a3.09_p-6_normal\`.
  There are 80 jobs of 5 records each, and all 80 have a `finished\` marker.
- 16 are in `F:\BFS_CAAX_z_smoothing_20260919\{raw,restored}\runs\{cpsam,cpdino}\{F3-H-S07,F3-H-S22,F3-L-S00,F3-L-S01}\a3.09_p-6_normal_z2_xy0\`.
  These are the reused tuning-stack cases. That study records the same commit `ef0a2c2` and the same `orchestrator.py` hash.
- 16 are in `F:\BFS_final_figures_20260921\diagnostics\D_F3_LS{14,24}_<model>_<input>_no_roi\runs\…\a3.09_p-6_normal\`.
  These are the `study.json validated_replacements` for F3-L-S14 and F3-L-S24.
  - Reason, per WORKSTATE.md (not re-measured here): the automatic ROI (z from 118 µm in S14 and 112 µm in S24)
    excluded every retained reference centroid (≤ 87 µm), so the restored cell masks were empty.
  - Fix: `seg_roi_enable` was set to false for all 4 models and both inputs of each scene, whatever the resulting AP.
    Nothing else changed.
  - Evidence: `diagnostics\caax_roi_repairs\F3-L-S{14,24}_paired_scope.json`.
  - The original masks are kept.
- The INDEX note "Published masks: jobs/<group>_*/…" covers only the first 368.

**How it was run.** The driver is `F:\BFS_final_figures_20260921\run_final_benchmark.py supervise --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`.
The exact command line was not logged; `supervisor.json`, `gpu_{0,1}.json` and the `finished\` markers show it ran (`logs\scheduler_gpu0.log` is empty). It starts
one scheduler per GPU, and each claimed job calls `publication_caax_worker.worker(<job project>, <model>, gpu, "sweep")`.

The worker does the following:

1. It loads both models via `CellposeModel(pretrained_model=…)`.
2. It loads the cached `.plan` and refuses a non-TRT fallback.
3. It wraps each model in `CachedModel`, which runs `eval(compute_masks=False)` and then `_compute_masks`.
4. It calls `orchestrator.run_segmentation(…, nuclei_input_override=<H2B>, cyto_input_override=<CAAX>)`.
5. It writes the masks losslessly as zstd TIFFs.

**To regenerate a mask** (GPU; not run here), use the regen-test harness. It mirrors that worker and asserts
`bfs2.__file__`. `run_one.sh` hard-codes `--engines D:\…\regen_test\engines`, which holds only the cpdino engines.
For the other models, call `regen.py` directly with a **copy** of `F:\BFS_final_figures_20260921\engines`. Its
loader asserts that the plan is not rebuilt.

```bash
R=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test; P=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params
# restored input (the only arm ever regenerated):
$R/tools/run_one.sh win <BFS tree> <out> --figure 3 --record F3-H-S14 \
    --params $P/fig3/F3_cpdino_restored_cellpose.csv --model cpdino --input restored
# raw input: --input raw (uses Raw_Crop C0 + its C1 sibling); never tested
# F3-L-S14 / F3-L-S24 (any model/input): add --set seg_roi_enable=false
# publication worker's network/dynamics split: --wrapper cached (default none gave the same bytes on 2/2 stacks)
```

**2026-11-12: this harness moved to VAST.** `D:\BFS_tracking_figure` no longer exists on D:. Its `regen_test\` and
`paper_params\` folders are under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/`
(checked with Windows `Test-Path` on 2026-11-12: `regen_test\REPORT.md`, `cmp\`, `runs\`, `tools\run_one.sh` and
`paper_params\fig3\` all exist), although the archive index `00_index\path_map.tsv` of 2026-11-10 does not list them.
The evidence cited in "Bit-exact vs tolerance-equal" can be reread there. To run the commands above, copy the
harness back to a local disk and set `R` and `P` to the copy; WSL cannot read `\\allen` directly. To regenerate a
mask on main, use the republish runner ([Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)).

### 3. Reference / ground truth

- **Published reference.** It is each scene's own fine-tuned cpdino, restored-input, CP −6 `cell.tif` from step 2.
  These are the 50 `reference_path` entries in `source_masks.json`, all hash-verified. They are model output. There
  was **no manual annotation or correction**.
  - The Figure 3 review sheet `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS/review/segmentation/ANNOTATE_FIGURE3.csv`
    has 27,535 rows and 0 filled reviewer fields (verdict, issue type, notes, reviewer, …).
  - WORKSTATE.md records all annotation sheets as blank throughout the run.
- **Historical reference ("cpdinoGT").** It is used only in the archived alternatives and the earlier
  `data/matched_benchmark_complete_2026-09-22` tables, not in the published page. The files are
  `F:\CAAX_FineTuning\training\training\CAAX_gt_cpdino_{high,low}\<scene>\<scene>_C0_T0001_cp_masks.tif`.
  - **All 50 are byte-identical** to `CAAX_eval_25stacks_{high,low}\preprocessed\model_cpdino\eval_masks\`, which
    is the fine-tuned cpdino on restored input at anisotropy 1. Its CP is reconstructed as 0 from code defaults; it
    was not logged.
  - "cpdinoGT" therefore means "cpdino output used as GT". These masks were **not** seeded and then corrected:
    byte identity rules out any edit after the copy.
- Derek Thirstrup's annotations do not enter Figure 3. The only manual elements are review packages (blank) and the
  visual layout review.

### 4. Scoring (CPU)

The historical scorer ran first. `score_matched_benchmark.py --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921 --watch`
wrote the per-case receipts `analysis/cases/<record>/<model>/<input>/cell_by_nuclei_expand/complete.json`. Its
sha256 is `6a028f7e…`, which equals the copy on the branch. The matched-reference scorer reads those receipts.

These commands were run on 2026-10-27 from a checkout of the earlier private figures repository (bfs-paper-figures
PR #8 head `958e372ae`, or `1ad05aa78`; both scripts are byte-identical at the two commits). `$FIGREPO`
(AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`) has the same `stage_figure3_reference_options.py` (`6b1d789f…`)
and `score_matched_benchmark.py` (`6a028f7e…`), but its `score_figure3_reference_options.py` has changed since
(`ebae5d2a…`, against the recorded `a19e48e4…`), so a run there is not this recorded check. `scripts/rebuild_from_vast.py` on the clean repository
([table above](#regenerate-three-tiers)) does not cover `data/figure3_reference_options_2026-09-23`. The recorded commands:

```bash
uv run python scripts/score_figure3_reference_options.py --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921 \
    --output <NEW empty dir> --workers 8      # script sha256 a19e48e4…; refuses changed sources in a reused dir
uv run python scripts/stage_figure3_reference_options.py --source <that dir> --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921 \
    --output <dir>        # default output is data/figure3_reference_options_2026-09-23/matched_cpdino in the checkout
```

- The scorer scores exactly the published masks named in the receipts. It cannot point at regenerated masks without
  a new `study.json` and receipts.
- `stage_*` re-checks the following against the historical option:
  - all 400 prediction hashes and eligibility counts;
  - one reference per scene;
  - the raw-image hashes;
  - two earlier reverse-direction controls (F3-H-S07 0.979710, F3-L-S00 0.980614).

**Re-checked here (2026-10-27, CPU, PR #8 head; scripts in `verification/rescore/`).** The scripts at PR #8 head are
byte-identical to `1ad05aa78`: `score_figure3_reference_options.py` `a19e48e4…`, `score_matched_benchmark.py`
`6a028f7e…` (= the copy on F:) and `stage_figure3_reference_options.py` `6b1d789f…`.

- **Two scenes rescored from the published masks.** `rescore.py` calls the repository's own `score_scene` for
  F3-H-S00 (the image scene) and F3-L-S14 (a validated no-ROI replacement). It writes only to a new directory and
  recomputes the reference CNR table from the raw image instead of reusing the cache. `stack_scores.csv` and
  `ap.csv` are **byte-identical** to `F:\BFS_figure3_reference_options_20260923\scenes\<scene>\`, and
  `objects.csv.gz` is identical after decompression (only the gzip header differs). Times were 61 s and 181 s.
  The other 48 scenes were not rescored.
- **All tables re-exported.** `export_tables.py` links the 50 archived scene folders into a new directory and calls
  `export()`. All 7 tables equal the committed ones. `reference_object_scores.csv.gz` matches after
  decompression, so the `provenance.json` hash of it is not expected to match.

```bash
G=<BFS checkout>/reproducibility/fig3_caax      # these two need only the figures repo's .venv; any working directory
CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I $G/verification/rescore/rescore.py <figrepo> <new dir> F3-H-S00 F3-L-S14
CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I $G/verification/rescore/export_tables.py <figrepo> <new dir>
```

### 5. Tier 1: figure build from the frozen data (CPU, no F: access)

Run this in `$FIGREPO`, a checkout of AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`. Each command writes
`results/<today>/<stem>/` and never touches `figures/`. (The result below was recorded on 2026-10-27 in the earlier
private repository at PR #8 head `958e372ae`; the bytes expected at `FIGREPO_COMMIT` are in the table above.)

```bash
export CUDA_VISIBLE_DEVICES=""
uv sync --frozen --extra images        # the extra is required (scikit-image)
uv run --frozen bfs-figures figure-3            # 35-63 s
uv run --frozen bfs-figures figure-3-montage    # 38-90 s
uv run --frozen bfs-figures supp-figure-4       # 153-228 s; 4 page PDFs merged into supp_figure_4.pdf
# or all of it plus the comparison:
FIGREPO=$PWD bash <BFS checkout>/reproducibility/fig3_caax/verification/tier1/build.sh
```

`uv run` without `--extra images` keeps the extra that `uv sync --frozen --extra images` installed; only a plain
`uv sync --frozen` removes it.

**Result on 2026-10-27.** Every PDF and AI file is **byte-identical** to the published file at PR #8 head. That
covers `figure_3`, `figure_3_montage`, `supp_figure_4` and `supp_figure_4_page1`–`page4`. Rasterised at 100 dpi,
every page is pixel-identical (`raster_compare.py`).

**The SVGs differ in bytes, but only in two per-run fields:**

- the `<dc:date>` build timestamp;
- matplotlib's random element ids (`svg.hashsalt` is not fixed).

`svg_canon.py` drops the timestamp and renumbers the ids in order of first appearance. After that, all 6 published
SVGs are identical to the rebuilt ones: `figure_3`, `figure_3_montage`, `supp_figure_4` (= page 1) and
`supp_figure_4_page2`–`page4`. So an SVG sha256 can never be reproduced, and the SVG hashes in the provenance
records are not reproduction targets.

`uv run bfs-figures publish-figures <name>` copies a build into `figures/` and refreshes previews and legends. Run it
only when a new artwork is intended.

**Two older checks do not verify the current artwork:**

- **`scripts/verify_submission_defaults.py`** compares `figure-3` and `figure-3-montage` with the 2026-09-23 review
  pages. Those are `figure_3_option_a_figure2_layout.pdf` (`d76b2254…`) and `figure_3_all_depths_orthogonal.pdf`
  (`1ee04b60…`), not the current `b1aa692f…` and `2cd573c3…`. Its result at PR #8 head is in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/tier1/verify_submission_defaults.out`.
- **`docs/crm-reproduction-verification.json`** at PR #8 head still records the run at `f7ddab32`, with Figure 3
  `057b9a70…` (v18).

The current equivalent for Figure 3 is `scripts/verify_crm_reproduction.py --figures figure_3 --report <file>`. It
rebuilds the page in an isolated tree from only the inputs its provenance names, blocks reads from F: and D:, and
runs the CRM artwork checks. Two conditions apply:

- **Run it after `bfs-figures figure-3`.** It takes the newest `results/<date>/figure_3/` build and its
  `provenance.json` as the baseline. Equality with the *published* file follows from that build being
  byte-identical to it.
- **Give it `--report` outside the checkout**, or it overwrites the committed
  `docs/crm-reproduction-verification.json`. **The report's folder must already exist.** The script writes the
  file with `Path.write_text` and does not create its folder, so a missing folder crashes it after the whole
  isolated build (`fig3_3` in [`../verification_all/SUMMARY.md`](../verification_all/SUMMARY.md)).

```bash
cd "$FIGREPO"                                                 # at $FIGREPO_COMMIT
uv run --frozen --extra images bfs-figures figure-3            # the baseline it compares with
mkdir -p <new folder outside the checkout>
uv run --frozen --extra images python scripts/verify_crm_reproduction.py --figures figure_3 \
    --report <new folder outside the checkout>/verify_crm_reproduction_figure_3.json
```

**Result on 2026-10-27 (a past check, at bfs-paper-figures `958e372`): PASS.** The rebuild is byte-identical (`b1aa692f…`), pixel-identical at 144 dpi and has 0
artwork-check errors (`verification/tier1/verify_crm_reproduction_figure_3.{out,json}`). The script accepts only
Figures 1–6 and the abstract, so the montage and S4 have no isolated-rebuild check. They were rebuilt in the normal
checkout.

### 6. Tier 2 for the image panels: archived volumes → committed sections (CPU, reads the archived volumes on VAST)

The montage, S4 and Figure 3E/F all draw from 8 committed npz files. `verification/sections/reextract.py` imports
the repository's own stagers (`stage_figure3_orthogonal.source_and_labels` / `select`,
`stage_alternative_model_sections`'s `read_sections` + `keep_ids` filter) and repeats their work in memory against
F:. It writes nothing.

```bash
CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I \
    <BFS checkout>/reproducibility/fig3_caax/verification/sections/reextract.py <figrepo> $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921
```

**Result on 2026-10-27: 72/72 checks passed in 270 s.** That includes 8 byte checks: each re-extracted set,
re-serialised in memory with `np.savez_compressed`, has exactly the bytes of the committed npz.

- `study.json` still hashes to `metadata.json`'s `study_sha256` (`8ed45d0b…`).
- **Hashes.** All 6 sources per power were re-hashed and equal `metadata.json`: raw and restored C0 image,
  historical GT, CPSAM raw and restored, and restored cpdino. So do the 12 S4 masks and all 8 npz assets.
- **Eligible labels.** Each mask's list is recomputed and equal: high 379 / 318 / 311 / 309, and low
  767 / 603 / 612 / 614, for GT / CPSAM raw / CPSAM restored / cpdino.
- **Selection.** The XY crop (high `[52, 994, 0, 916]`, low `[151, 1261, 0, 1169]`) and all four section specs
  (z = 30, 90, 150, 190 planes, centre voxel, selected label, crop window) come out the same.
- **Arrays.** Every array in all 8 npz files is equal in dtype and value: 72 arrays per power for the main files
  and 24 per alternative-model file.
- **Display limits** are recomputed exactly: high raw [92, 734] and restored [0, 36708]; low raw [90, 200] and
  restored [0, 48205].

Upstream of these volumes the chain is the same as for the numbers: the masks come from step 2 and the images from
step 1.

## Expected outputs and numbers

From `stack_scores.csv`, recomputed here as means over 25 scenes. Curve values at IoU 0.5 in `…_ap.csv` equal
these to within 1.1e-16.

| Power | Model | AP@0.5 raw → restored | Recall@0.5 raw → restored | Mean best IoU raw → restored |
|---|---|---|---|---|
| high | cpsam | 0.898425 → 0.972065 | 0.945781 → 0.988228 | 0.842759 → 0.926528 |
| high | cpsam_v2 | 0.895675 → 0.966212 | 0.946310 → 0.983978 | 0.836026 → 0.911585 |
| high | cpdino | 0.913315 → 1 (self) | 0.953168 → 1 | 0.852094 → 1 |
| high | cpdino-vitb | 0.897743 → 0.969278 | 0.946187 → 0.991186 | 0.834705 → 0.931934 |
| low | cpsam | 0.834176 → 0.962215 | 0.902987 → 0.983970 | 0.756864 → 0.918223 |
| low | cpsam_v2 | 0.821187 → 0.951787 | 0.900233 → 0.980505 | 0.757610 → 0.906473 |
| low | cpdino | 0.859836 → 1 (self) | 0.919806 → 1 | 0.758415 → 1 |
| low | cpdino-vitb | 0.833454 → 0.961970 | 0.903026 → 0.984387 | 0.736436 → 0.921372 |

- CPSAM AP at stricter thresholds, from `figure_3_cell_by_nuclei_expand_ap.csv`:
  - High, restored / raw: 0.940743 / 0.767590 at IoU 0.75, and 0.749078 / 0.342648 at 0.9.
  - Low, restored / raw: 0.916289 / 0.584598 at IoU 0.75, and 0.715299 / 0.047213 at 0.9.
- References: 7,150 high and 12,030 low. The smallest plotted depth/CNR bin has n = 31.
- Artwork at PR #8 head `958e372ae`. Each `.ai` is a byte copy of its `.pdf`, and every value below was reproduced
  by the tier-1 build:

  | File | sha256 |
  |---|---|
  | `figure_3.pdf` / `.ai` | `b1aa692f95ecfcb4ea532021db6eb0d03c7b5fb142fcd4f9dc458abd9dba0b68` |
  | `figure_3_montage.pdf` / `.ai` | `2cd573c34dc1e14b279a33e3660e7dee8bb196410f26900bcc47c888ad87e38e` |
  | `supp_figure_4.pdf` / `.ai` (4 pages) | `23a0d2bb6d9878600b8a4c7b5ecc52d0f03e62aeeafaf7650b3aeaf7a7b04b3d` |
  | `supp_figure_4_page1.pdf` (CPSAM) | `36e969a0ebae98cc70b4ad7d9ce67683be6ac0e9f30d2be5b3bfd79d81a11b6c` |
  | `supp_figure_4_page2.pdf` (CPSAM v2) | `0f1dd70393d037bedb2eb3b57ab607829c315c42b7cbab299057c0b9b4832795` |
  | `supp_figure_4_page3.pdf` (cpdino) | `0fa54700b192da4f12e159e8c678dd8df8cbbf9b0edce52170c28423bdf3cf32` |
  | `supp_figure_4_page4.pdf` (cpdino-ViT-B) | `6d60c957c5f5a026aaffe5d18684abddf11d99a4b34b2f7d4e5c11fae6a823f2` |

  The earlier Figure 3 artwork, v18 (`057b9a70211228d2338bd86c00cf543f2ef385d109523c22eebc725cad1a7734`), is what
  `1ad05aa78` carries. It differs only in the low-irradiance panel D axis.
- Committed section assets (`data/figure3_matched_review/`), sha256 prefixes: `high_sections.npz` `bb001320…`,
  `low_sections.npz` `21f6887b…`, `metadata.json` `41b56614…`, `alternative_models.json` `a7fb5971…`. The other six
  npz files are listed with the S4 masks above.
- Under the historical reference, the same restored CPSAM masks give 0.708351 (high) and 0.681729 (low). The jump
  to about 0.97 comes from changing the scoring target, not from better masks (`docs/figure3-reference-options-legend.md`).

## Bit-exact vs tolerance-equal

| Statement | Status | Evidence |
|---|---|---|
| The published masks were rebuilt byte-identically from raw/restored images | **Only cpdino, restored input, 2 stacks (F3-H-S14, F3-L-S03)**: all 4 files (cell, cell_before_harmonization, nuclei, nuclei_before_harmonization) have identical file sha256. Native Windows 2.34.0 venv, original FP16 `.plan` engines. It held for main **b223645cc** (2 runs each, `--wrapper none`) and for the publication code ef0a2c2 (`--wrapper cached`). Nothing else was checked: the other 3 models, any raw input, the other 48 scenes, the 16 tuning-stack masks and the 16 S14/S24 replacements were never regenerated. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/regen_test/REPORT.md`, `cmp\fig3\*\main_b223645cc__*__vs_published.json`, `runs\fig3\*\*\result.json` |
| Current main d41ef7154 reproduces them (as of 2026-10-27) | **Since then:** all 400 were regenerated on main `defadd9e6` on 2026-10-29/30 and republished. They are not byte-identical to the published masks, by design: main builds TensorRT 11.4 engines that match PyTorch fp32 (#864). See [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). **On 2026-10-27: not tested.** b223645cc predates `seg_tile_grid` (#806, 50cc06109) and `seg_tile_grid_halo`. The regen used an earlier pinned CSV (sha256 `9624be68…`) without the halo key, so the current pinned CSVs (`seg_tile_grid=cellpose`) were never run. The paper_params README's "current BFS reproduces … bit for bit" generalises beyond that evidence. | regen `result.json` `params_csv_sha256`; `git log origin/main -S seg_tile_grid` |
| `expand_cells` is on main | Yes, since #796 (740fc74c7, 2026-10-05). The published masks were made **before** that, from commit ef0a2c2, which is not an ancestor of main. It was a local commit until 2026-10-27 and is now public as branch `archive/fig2-4-ef0a2c2b`; the local clone `C:\dev\BFS_gui_workstation_handoff\BFS` also has it. | `git log origin/main -S expand_cells`; `git merge-base --is-ancestor` (fails); `git branch -a --contains ef0a2c2`; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out` |
| Tables → page (Figure 3, PR #8) | **Byte-identical.** On 2026-10-27, `figure-3` rebuilt `b1aa692f…` (v22) from the committed inputs, and the page is pixel-identical at 100 dpi. The SVG is identical once timestamp and ids are normalised. Earlier: v18 `057b9a70` was rebuilt byte- and pixel-identically at f7ddab32, and the pre-CRM build (d76b2254) matched the selected review PDF. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/tier1/build.out`, `…_raster.out`; `docs/crm-reproduction-verification.json` (v18 run); `docs/figure2-3-submission-verification.json` (runtime + fonts) |
| Sections → montage and S4 pages | **Byte-identical**, both PDF and AI: montage `2cd573c3…`, S4 `23a0d2bb…` and all four page PDFs. All 5 pages are pixel-identical, and the SVGs are identical after normalisation. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/tier1/build.out`, `…_raster.out` |
| Archived volumes → committed sections | **Byte-identical**, re-extracted in memory with the repository's stagers. Covered: all 8 npz files (288 arrays, and the bytes after in-memory `np.savez_compressed`), the 2 crops, the 8 section specs, the eligible-label lists and the display limits. The stagers were not run as file writers. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/sections/reextract.out` |
| Masks → tables | The staged tables equal the F: tables exactly. The 50 self-comparisons equal 1 exactly, and the two reverse-direction controls agree within 1e-15. **Rescoring re-run here for 2 of 50 scenes** (F3-H-S00, F3-L-S14): the per-scene `stack_scores.csv` and `ap.csv` are byte-identical, and `objects.csv.gz` is identical after decompression. **Table export re-run over all 50 archived scenes:** all 7 tables identical. The original run took about 6 min wall time on 8 workers (2,703 CPU-scene-seconds). | `validation.json`; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/rescore/rescore.out`, `export.out`; `stage_figure3_reference_options.py` asserts |
| Guiding nuclei are identical across model arms | **No.** Each model job built its own nuclear TRT engine from the same weights. cpsam and cpdino jobs gave identical `nuclei.tif`. cpsam_v2 and cpdino-vitb differed: 32–5,664 foreground voxels, and one extra label in F3-H-S03 for vitb. Checked on 2 scenes only (H-S00, H-S03, restored). | engine plan hashes in `F:\…\engines`; nuclei.tif comparison run here |

## Runtime and resources

| Step | Measured | Source |
|---|---|---|
| Segmentation, 400 cases | 18.5 GPU-worker hours in total. Median per case: 124 s overall, 77–116 s high, 162–265 s low (by model). Maximum 824 s. One slot per GPU on 2 GPUs. | `seconds` in the 400 `result.json` |
| Matched-reference rescoring | 2,703 scene-seconds; wall time 2026-09-23 11:38–11:44 on 8 workers, with cached reference CNR tables | `F:\BFS_figure3_reference_options_20260923\scenes\*\complete.json` |
| Figure build (tier 1) | `figure-3` 35–63 s, `figure-3-montage` 38–90 s, `supp-figure-4` 153–228 s, over three runs on 2026-10-27 with other CPU checks running alongside. CPU only. | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/tier1/build.out` |
| Section re-extraction (tier 2, image panels) | 270–280 s for both scenes and all 8 npz files (two runs) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/sections/reextract.out` |
| Rescoring 2 scenes / re-exporting all tables | 61 s (F3-H-S00) + 181 s (F3-L-S14) / under 1 min | `verification/rescore/*.out` |

## Run it yourself: GUI and headless

How to run each BFS stage behind Figure 3 (and the companion, S4 and S5, which draw the same masks) with the GUI
or `bfs batch` on BFS main `df2b8ce56` (v2.39.0), current main when this section was written (2026-10-31). The
commands still apply on `1f79d49aa`; what changed is in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). The route status below says which ran on a GPU (F3-L
preprocessing headless and on Beaker, one segmentation group on Beaker) and which were checked on the CPU only. Every CSV and file list was checked with `bfs tune analyze` (CPU), on main `f30b1d277`
on 2026-10-27 (`verification/run_it_yourself/check.sh` → `check.out`) and again on `df2b8ce56` on 2026-10-31
(`check_df2b8ce56.out`, the same findings). Every pinned file was compared with its source. The helper scripts are the Figure 2 guide's
([`../fig2_h2b/verification/run_it_yourself/`](../fig2_h2b/verification/run_it_yourself/)), and the reasons
behind each rule below (why the CSV is copied, how the input is chosen) are given there.

| BFS stage | How the published data was made | Parameter CSV (`paper_params/`) | File list (`paper_params/file_lists/`) |
|---|---|---|---|
| Preprocessing, high power (F3-H) | 25 one-scene headless runs `run_20260809_*`, BFS 2.30.1, git commit not recorded | `preprocessing/F3-H_nearest_snapshot_20260809_150911.csv`: the nearest snapshot, not an exact one (step 1 and the [Figure 4 guide](../fig4_ablation/README.md#1-preprocessing-the-four-stage-images)) | `F3-H_file_list_20260325_181524_cloud_nd2path.csv` |
| Preprocessing, low power (F3-L) | Two GUI runs, BFS 2.8.0: raw/black reference/z attenuation `run_20260419_063814`, then denoise `run_20260419_071411` | `preprocessing/F3-L_raw_br_br_atten_run_20260419_063814.csv`, `F3-L_restored_run_20260419_071411.csv` | `F3-L_file_list_20260419_055854.csv` |
| Segmentation, 4 cell models × raw/restored | **Not `bfs batch` and not the GUI.** `run_final_benchmark.py` ran `publication_caax_worker.worker` from ef0a2c2: H2B and CAAX images passed as `nuclei_input_override` / `cyto_input_override`, cached TensorRT 10 FP16 plans, and the `CachedModel` network/dynamics split. The runner command, and the regen harness that mirrors it per stack, are in step 2 | `segmentation/F3_<model>_<input>_cellpose.csv` (byte copies of `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/`; `INDEX_fig3.json` holds their 8 index entries) | the same two lists |

- **The pins.** The preprocessing CSVs are byte copies (CRLF, kept byte-exact by `paper_params/preprocessing/.gitattributes`);
  the file lists are LF copies. `paper_params/SOURCES.tsv` names every source, and all 13 files equal them.
- **F3-H file list.** It names the ND2 by its public S3 URL, and every row's black reference is
  `br_20251118_Nikon1.nd2`, the file the runs' requests used (the snapshot's own `br_path` names another one).
  `bfs batch` takes `br_path`, `tp_*`, `channels` and the crop columns from the file-list row in preference to the
  CSV (`per_row_columns` in `bfs2/cli.py`). The crop columns are empty: each run cropped automatically (115%), so a
  new run crops again and may choose another box.
- **F3-L file list.** Its crop boxes reproduce the shapes of all four stage images of all 25 scenes.
- **Choosing the input.** The raw and restored pins of a model are identical apart from `project_root` and the GPU,
  and both name `Black Ref + Attenuation + Denoised` for nuclei and cells. The raw arm needs
  `seg_nuclei_input_source` **and** `seg_cell_input_source` set to `Raw (no preprocessing)`: the worker gave raw H2B
  and raw CAAX together (`publication_caax_worker.input_paths`). F3-L S14 and S24 (the validated replacements) also
  need `seg_roi_enable=false`, on those two scenes only.
- **Skip if exists.** These pins carry `seg_skip_if_exists=true`. It has no effect in a new project, but untick it
  (or set it false) before re-running into a project that already holds masks.
- **Not reproduced by `bfs batch`.** The worker loaded cached engines and split Cellpose's network from its mask
  dynamics (`CachedModel`). `bfs batch` builds its own engines and does neither. On 2 regenerated stacks the
  publication code gave the same bytes with and without the split (step 2), but main itself was never compared.
  Main also moved to TensorRT 11 and changed the ROI step (#825, #829), so bit-identical masks are not expected.
- **Machine-specific rows.** The pins name Windows paths for the checkpoints (step 2 table) and the Cellpose 3
  environment (`cp3_env_path`). Change them, or set `cp3_python`, on another machine.

The parity evidence for GUI and `bfs batch` (the tracking request test and the Figure 6 runs) is in the
[Figure 2 guide](../fig2_h2b/README.md#run-it-yourself-gui-and-headless).

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Preprocessing, F3-H and F3-L | CPU-checked only (the CSVs: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | **F3-L executed on GPU** (2026-11-01, workstation, the two pins in order below, 25/25 scenes; the baseline for the Beaker run). F3-H: CPU-checked only | **F3-L executed on GPU** (2026-11-01, image of `df2b8ce56`, workloads `01M6C4G3Y5YVRQS21VZJEM69RY` and `01M6C71VPVG7AGVZ3GB2EC89VD`, 25/25 scenes). Against the workstation run: raw crop, black reference and z-attenuation byte-identical, denoised correlation ≥ 0.9999996 ([record](../regen_main/beaker/README.md)). Against the published images: see the next list. F3-H: CPU-checked only |
| Segmentation, 4 models × raw/restored | CPU-checked only (the converted CSVs) | CPU-checked only (`four_columns.py` copies through `bfs batch`'s migration and `tune analyze` on `df2b8ce56`; not run) | **executed on GPU** (2026-10-31/11-01, image of `df2b8ce56`, one group: `fig3_cpsam_raw` with a `four_columns.py` copy, then F3-L-S14/S24 with `seg_roi_enable=false`). Against the job runner's masks on the same commit, 23 stacks: 11,288 of 11,289 cells matched, Dice ≥ 0.99984; S14/S24 605/605 cells ([record](../regen_main/beaker/README.md)) |

- **What ran on GPU: the job runner, not these routes.** All 400 Figure 3 cell masks, with their nuclei and the 50
  references, were regenerated on GPU on 2026-10-29/30 on main `defadd9e6`. Like the published runner, it passed
  the H2B and CAAX images as overrides, but with TensorRT 11.4 engines built once per checkpoint and pinned
  (`republish_v5\fig3\`). Nothing that makes a mask changed between `defadd9e6` and `df2b8ce56`. One case, as
  `jobs\fig3.jobs` ran it:

  ```bash
  bash $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/tools/run_case.sh F3-H-S00__cpsam__restored
  # -> /home/derekt/envs/bfs2-t114/bin/python republish_case.py in /home/derekt/bfs_wt/main_v5 (defadd9e6),
  #    seg_roi_extend_dim_edges=False, the engines pinned in republish_v5/fig3/engines.json
  ```

  - The runner is archived in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish/` (the v5 copy
    differs only in its tree, environment and paths), and the engine scripts in
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish_v5/`.
  - The results are in [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run).
- **Rows current main needs.** The segmentation pins carry `seg_tile_grid=cellpose`, and on `df2b8ce56` they also need
  `seg_roi_extend_dim_edges=False`. Without it, #825 grows the ROI on 144 of the 400 Figure 3 masks.
- **The pins are two-column CSVs.** `bfs batch` refuses them as they are, so the commands below convert them with
  `four_columns.py`. Why, and its check, are in the [Figure 2 guide](../fig2_h2b/README.md#headless-bfs-batch).
- **The Beaker image is now main `df2b8ce56`**, which includes #864. The first image, main `568fced4e`, predates it.
- **Raw inputs.** Both ND2s and both black references are FMS files with public S3 copies, so none needs `\\allen`:
  - the two ND2s (Validation, below);
  - F3-L: `br_20251119_Nikon1.nd2`, `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/74e/035/620/567/eac/dbb/14b/d42/77c/1d0/e6/br_20251119_Nikon1.nd2`
    (5,118,652,416 bytes);
  - F3-H: `br_20251118_Nikon1.nd2`, `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/906/09b/9b5/7c6/abe/688/b4d/9d7/93d/ffb/28/br_20251118_Nikon1.nd2`
    (5,118,652,416 bytes).

  An FMS file-name search found the black references on 2026-11-01; the `\\allen` folders the pins name are now
  empty. The URLs answer a workstation (HTTP 200) but return HTTP 403 inside the Beaker cluster (tested on the S1
  ND2, [`../regen_main/beaker/`](../regen_main/beaker/README.md#failed-attempts)), so a Beaker run uploads copies
  downloaded to the workstation (Beaker, below).
- **These pins on main do not reproduce the published z-attenuation.** They predate rows that main added later, and
  main fills those rows with its newer defaults. The 2026-11-01 run, on the workstation and on Beaker alike, gave
  the published raw crop (75/75) and black reference (50/50) byte for byte. Z-attenuation differs: max |diff| 10,547
  in C0, and correlation down to 0.716 in C1. The denoised stage differs with it.
  [`../regen_main/preprocessing/pins/F3-L_main.csv`](../regen_main/preprocessing/pins/F3-L_main.csv) is the published
  run's settings with those rows set back, in one pass in place of the two pins. On 3 scenes it gave voxel-identical
  z-attenuation ([`../regen_main/preprocessing/RESULTS.md`](../regen_main/preprocessing/RESULTS.md), §B and §C). It
  has not been run on all 25 scenes or on Beaker. Denoised output differs either way: it is GPU arithmetic (mean
  |diff| 0.12–0.29 ADU on those scenes).

### Headless (`bfs batch`)

```bash
cd <BFS checkout>
python -c "import bfs2; print(bfs2.__file__)"        # must print a path inside this checkout
G=$PWD/reproducibility/fig3_caax; T=$PWD/reproducibility/fig2_h2b/verification/run_it_yourself; PP=$G/paper_params
P=<new project folder>; mkdir -p "$P/configs"

# Preprocessing, F3-L: the two pins in order, in one project (GPU, Cellpose 3). The file list names the ND2 and black
# reference on \\allen; without it, download both (Raw inputs, above) and use a copy of the list whose path and br_path
# columns name the copies, as the 2026-11-01 run did ($BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig3_F3L_pre/params/local_file_list.csv):
for pin in F3-L_raw_br_br_atten_run_20260419_063814 F3-L_restored_run_20260419_071411; do
  python3 -I $T/set_params.py $PP/preprocessing/$pin.csv "$P/configs/processing_parameters.csv" \
      project_root="$P" cp3_python=<Cellpose 3 python>
  python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/F3-L_file_list_20260419_055854.csv \
      --stages preprocess --output-dir "$P"
done
# F3-H: the same with F3-H_nearest_snapshot_20260809_150911.csv and F3-H_file_list_20260325_181524_cloud_nd2path.csv.

# Segmentation of one group, here cpsam on raw input at low power, from existing stage images:
mkdir -p "$P/preprocessed"
ln -s "$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed/Raw_Crop" "$P/preprocessed/Raw_Crop"
python -I $T/four_columns.py $PP/segmentation/F3_cpsam_raw_cellpose.csv "$P/configs/processing_parameters.csv" \
    project_root="$P" "seg_nuclei_input_source=Raw (no preprocessing)" "seg_cell_input_source=Raw (no preprocessing)" \
    seg_roi_extend_dim_edges=False
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/F3-L_file_list_20260419_055854.csv \
    --stages segment --output-dir "$P"
# -> $P/segmented/Raw_Crop_3d_flows/<scene>/: one *_cp_masks.tif per segmented channel (C0 cells, C1 nuclei)
# Restored arm: link .../BROffsetCorrected_AttenuationCorrected_Denoised_Crop and pass only project_root="$P"
# seg_roi_extend_dim_edges=False.
# High power: link the folders of $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning/preprocessed and use the F3-H list.
# F3-L S14 and S24: select_scenes.py <F3-L list> <new list> 14,24 and add seg_roi_enable=false to four_columns.py.
```

### GUI

Follow the GUI steps of the [Figure 2 guide](../fig2_h2b/README.md#gui) with this guide's CSVs and file lists
(the `four_columns.py` copy for segmentation).
On the **Segment** page the cell models run too, so the page shows **Nuclei Input Source** and **Cell Input
Source**: set both to `Raw (no preprocessing)` for the raw arm, or leave both at `Black Ref + Attenuation +
Denoised` for the restored arm.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`, `beaker_run.py`'s default until 2026-11-07) through [`../common/beaker_run.py`](../common/BEAKER.md).
Since 2026-11-07 the default is the latest release's image (`--image latest`); pass
`--image derekt/bfs2-gpu-main-df2b8ce56` to repeat the runs below exactly.
`plan` is a dry run. `run`, `status`, `fetch` and `clean` follow it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The segmentation commands below ran on 2026-10-31/11-01 (workloads `01M69XGHA2W140WMB33W58RD29`, 176 min, and
`01M6BP095QWY9M0GJEB08SD7H6` for S14/S24, 22 min, on an L40S). Against the job runner's masks on the same commit,
23 stacks: cells 11,289 against 11,292 with 11,288 matched and Dice ≥ 0.99984, nuclei 10,650 of 10,674 matched;
S14/S24 with the ROI off: cells 605/605 and nuclei 569/569 matched. The 25-stack run alone gives S14/S24 with the ROI
on, which differs (375 against 379 and 218 against 226 cells). Exact commands and comparisons:
`../regen_main/beaker/fig3_cpsam_raw/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig3_cpsam_raw/commands.sh`),
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/commands.sh`). The preprocessing
commands ran on 2026-11-01 (workloads `01M6C4G3Y5YVRQS21VZJEM69RY`, 40 min, and `01M6C71VPVG7AGVZ3GB2EC89VD`, 35 min).
Against the workstation run of the same pins on the same commit, 25 scenes: raw crop 75/75, black reference 79/79
and z-attenuation 50/50 files byte-identical, and the same crop boxes; denoised 29.3% of voxels differ, max 3,044,
correlation ≥ 0.9999996, because each machine builds its own TensorRT engine
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig3_F3L_pre/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig3_F3L_pre/commands.sh`)). Uploading the ND2 took
16 min and fetching the 120 GB of outputs 15 min.

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/fig3_caax/paper_params
T=reproducibility/fig2_h2b/verification/run_it_yourself
# Preprocessing, F3-L: the two pins in order, in one run folder. <mount> is a folder that holds the ND2 and black
# reference at their \\allen paths (the run used a tree of symlinks to the downloaded copies). The first plan uploads
# them; the second reuses the first's rewritten file list, so the 255.9 GB ND2 is not uploaded twice. Run the second
# after the first's DONE_beaker_<name> marker exists.
A=F3-L_raw_br_br_atten_run_20260419_063814; R=F3-L_restored_run_20260419_071411
$B plan <stage>/fig3_F3L_$A --run fig3_F3L --stages preprocess --upload-from-filelist --alias '\\allen=<mount>' \
    --params $PP/preprocessing/$A.csv --filelist $PP/file_lists/F3-L_file_list_20260419_055854.csv
$B run <stage>/fig3_F3L_$A
$B plan <stage>/fig3_F3L_$R --run fig3_F3L --stages preprocess \
    --params $PP/preprocessing/$R.csv --filelist <stage>/fig3_F3L_$A/project/paths_csv/file_list.csv
$B run <stage>/fig3_F3L_$R
# Segmentation, cpsam on raw input at low power, from the archived stage images (43 GB uploaded).
# bfs batch refuses the two-column pin, so convert it first (from a df2b8ce56 checkout, which supplies Stage/Description):
python -I $T/four_columns.py $PP/segmentation/F3_cpsam_raw_cellpose.csv <work>/F3_cpsam_raw_cellpose_4col.csv \
    seg_roi_extend_dim_edges=False
P313="$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed"
$B plan <stage>/fig3_cpsam_raw --run fig3_cpsam_raw --stages segment --allow-local \
    --params <work>/F3_cpsam_raw_cellpose_4col.csv --filelist $PP/file_lists/F3-L_file_list_20260419_055854.csv \
    --project-dir "$P313/Raw_Crop=preprocessed/Raw_Crop" \
    --set "seg_nuclei_input_source=Raw (no preprocessing)" --set "seg_cell_input_source=Raw (no preprocessing)" \
    --set seg_model_nuc=/app/models/segmentation_models/nuclei/H2B_3D_compare_cpdino --upload-row seg_model_cyto \
    --set br_path= --set bead_path= --set cls_model_file=
$B run <stage>/fig3_cpsam_raw
# F3-L-S14 and S24, the validated replacements: the F3-L list cut to those two rows (as
# $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/F3-L_file_list_S14_S24.csv), one --project-dir per scene folder, and
# --set seg_roi_enable=false; the rest as above. Use their masks in place of the 25-stack run's S14/S24.
```

The nuclear model
the pin names is byte-identical to the image's copy (`614022963be8…`). The CAAX cell weights are
uploaded. The file list keeps its ND2 paths, because a segment-only run uses them only for the file name. The three
rows segmentation never reads are cleared.

### Validation (2026-10-27, repeated on `df2b8ce56` 2026-10-31)

On 2026-10-31 the same script against a clean checkout of `df2b8ce56` with `/home/derekt/envs/bfs2-t114/bin/python`
gave the same findings (`check_df2b8ce56.out`; only timestamps and paths differ).

On 2026-11-12 its first step could no longer pass: the 8 segmentation pins' sources under `D:\BFS_tracking_figure`
are gone (`pin_sources.py` reports them `GONE`; the other 5 pins equal their F: sources,
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/pin_sources.out`). `check.sh` now stops only on a pin that differs
from an existing source. It was not re-run on `1f79d49aa`, because its `tune analyze` calls would stall the S10 timing
run; the CPU checks that replace it are in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

`BFS=<BFS checkout> PY=<its python> WORK=<new folder> bash verification/run_it_yourself/check.sh`, run from this folder with the BFS main checkout and `~/miniforge3/envs/bfs2-trt11/bin/python` (`check.out`, 213 s, exit 0):

- 13/13 pinned files equal their sources.
- The F3-L list's crop boxes reproduce all 25 scenes' stage shapes. The F3-H list has no crop boxes (25 of 25
  empty), and its 25 scenes have one shape across the four stages.
- **Both ND2s are public on S3.** The F3-H list already names its ND2 by URL. The F3-L ND2's FMS path
  (`\\allen\programs\allencell\data\proj0\886\…`) is also served at
  `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/886/…` (HTTP 200, 255,885,279,232 bytes;
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/nd2_s3.out`). `nd2_s3.py <list> <new list>` writes a copy of a list
  that names the S3 URLs, so preprocessing can read the ND2 without `\\allen`. The black references are not named by
  FMS paths in the pins. (Correction, 2026-11-01: both are FMS files with public S3 copies; see Raw inputs, above.)
- **37 `tune analyze` runs, 0 errors**: the 3 preprocessing pins, the 8 segmentation pins (raw ones with both
  input sources set) against both lists and against the S3 copy of the F3-L list, and each with
  `seg_roi_enable=false` against the F3-L list.
  - The 19 runs whose list names an S3 URL read the ND2's metadata and reported `[OK] No issues found`: the
    anisotropy and channel indices of those CSVs agree with the files.
  - The 18 against the `\\allen` F3-L list report only the INFO line for the unreachable file.

## Discrepancies at bfs-paper-figures PR #8 head (found 2026-10-27)

None of these changes a number or a drawn mask. They are documentation and manifest defects for the authors.

1. **Figure 3 legend vs artwork, panel D.** The panel table in `figure_3.py` and `figures/LEGENDS.md` says
   "shared 0–8 CNR range". Since v21 the low-irradiance panel D axis runs 0–7 (`CNR_LIMITS[3]`), and only high
   runs 0–8. The legend prose does not give a range.
2. **Stale reproduction receipts.** `docs/crm-reproduction-verification.json` still certifies Figure 3 `057b9a70…`
   (v18, run at `f7ddab32`), not the published `b1aa692f…`. `scripts/verify_submission_defaults.py` compares with
   the 2026-09-23 review pages and fails at PR #8 head; its first failure is
   `AssertionError: ('figure-2', 'review bytes differ')`.
3. **`uv sync --frozen` alone cannot build these pages.** The `images` extra (scikit-image) is required, because
   `library/visualize/nuclear_orthogonal.py` imports `skimage.segmentation` at module level. The figure
   repository's README install step says the extra is "needed only by the workflows that read masks or intensity
   volumes", but these three pages read only committed npz files and still fail without it. Its per-figure build
   sections do say `uv sync --locked --extra images`.
4. **Per-figure release tags are incomplete.** Every source file the montage and S4 draw is in
   `release/manifests/files.csv` with a recorded sha256 equal to the staging hash. But:
   - none of the six high-power S00 files carries the `supp_figure_4` tag;
   - none of the masks drawn (CPSAM, restored cpdino, and the three S4 models) carries `figure_3`,
     `figure_3_montage` or `supp_figure_4`;
   - the 400 scored masks are listed only under `figure_3_matched_review`, 400/400.
   A per-figure subset of the release would therefore miss them (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/release/manifest_coverage.out`).
5. **`metadata.json` wording.** Its per-power `scoring_reference` field says "Fixed historical fine-tuned cpdino;
   unchanged". That is true of the mask used to *select* the crops and cells. Figure 3 is now scored against, and
   draws, restored cpdino CP −6 (`new_cpdino`).
6. **`uv.lock` drift.** The lock at PR #8 head (`fa624b00…`) is not the `33724792…` recorded in
   `docs/figure2-3-submission-verification.json`. The rebuild is byte-identical anyway, with Python 3.13.12
   against the recorded 3.13.14.

**Where these stand at bfs-paper-figures main `b9e05d5` (read 2026-11-12):**

- 1 is fixed. Since `3590b76` (2026-10-28) the panel table reads "CNR axes 0–8 (high) and 0–7 (low)".
- 2 is open. `docs/crm-reproduction-verification.json` still records the `f7ddab32` run (last changed 2026-09-24).
- 3 is open. The README install step still says the extra is "needed only by" mask- and volume-reading workflows.
- 4 is fixed for S4 only. Since `10ec4ab`, `supp_figure_4.csv` lists the 16 masks the pages draw and the high-power
  S00 images. `figure_3.csv` and `figure_3_montage.csv` still list none of the regenerated masks the pages draw.
- 5 is open. `metadata.json` still says "Fixed historical fine-tuned cpdino; unchanged".
- 6 was not re-checked.

## Gaps

- **Tier-1 environment coverage.** Byte identity was shown on one WSL workstation with the Windows Arial files.
  Other operating systems, other font files and the Liberation Sans fallback were not tested.
- **Reference independence.** The reference is a model's output, and so were the fine-tuning labels.
  - Figure 3 measures agreement with restored cpdino. The legend says so.
  - High-power scenes other than S04 and S12 were also in the training set.
- **Regeneration coverage** (as of 2026-10-27; since 2026-10-30 all 400 masks are regenerated on main, see
  [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)). Only cpdino/restored on 2 stacks was
  regenerated, and not on current main.
  - Raw-input regeneration needs explicit input overrides because the CSV does not encode the input.
  - Non-cpdino regeneration needs the F: engine copies.
- **Preprocessing** was not re-run (as of 2026-10-27; since then F3-L was re-run on main `df2b8ce56` on 2026-11-01,
  and both cohorts on 3 scenes with recovered pins on `b93568b15`, the #857 branch head; see the status section),
  and its exact settings and black reference are ambiguous (§1). Restored input
  images have no recorded sha256, with one exception: the S00 raw and restored C0 images of both powers are hashed
  in `data/figure3_matched_review/metadata.json`, and those four hashes were re-verified here.
- **Environment drift.** The Windows 2.34.0 venv was not frozen. The versions above are from 2026-10-07.
- **Code location.** The figure masks depend on `ef0a2c2`, which is not on main. It is public as the head of
  branch `archive/fig2-4-ef0a2c2b` on GitHub (pushed 2026-10-27). The clone `C:\dev\BFS_gui_workstation_handoff\BFS`
  also holds it; the checkout that ran it, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS`, is a worktree of that clone.
- **Driver hashes are stale.** `provenance/publication_driver_hashes.json` records `score_matched_benchmark.py` =
  `4c315f15…` and `render_matched_benchmark.py` = `540faea3…`. The files now on F: (and on the branch) hash
  `6a028f7e…` and `c236c987…`. The scorer was edited during the run and earlier copies were kept as
  `provenance/scorer_before_*`.
- **Supervisor status.** `supervisor.json` reads `failed` (exit codes [0, 1]). WORKSTATE explains this as the first
  GPU-1 scheduler failing on import and being replaced. All 80 F3 jobs and 16 replacement diagnostics finished.
- **Resolution.** The predictions are 2× downsampled. A separate two-scene control
  (`docs/figure3-resolution-regression-2026-09-23.md`) shows native resolution raising AP@0.5 by 0.08–0.09 at
  historical settings. It is not part of the figure.

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figures 3 and S4: `fig3_rep_H`, `fig3_rep_L_dino` and `fig3_rep_s5` were collected (`fig3_rep_s5`'s post step exited 1); `fig3_F3L_pre` (attempt 2) and both `fig3_rep_L_cpsam` attempts failed. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0 plus two commits that change no code). This section covers Figure 3, the Figure 3E/F
companion and Figure S4. The "current main" statements earlier in this guide are kept as of their dates. Every check
below ran on the CPU on 2026-11-12; their outputs are in [`verification/main_1f79d49aa/`](verification/main_1f79d49aa/).

### What is published (bfs-paper-figures main `b9e05d5`)

| Item | File, sha256 | Built | Data it draws |
|---|---|---|---|
| Figure 3 | `figure_3.pdf` = `.ai` `985f7c95e04a0b428e8640309946584ca4ad8448019615b68f078f965dfcc1b6` | provenance v34, 2026-11-04 at `b74095b`; merged in #20 (`f3e7b1e`, 2026-11-08) | `10ec4ab` (#17): the 400 masks regenerated on main `defadd9e6` |
| Figure 3E/F companion | `figure_3_montage.pdf` = `.ai` `da069bc2f7f34076d328d64018489d5235d99aea9f9b1dbdee22f18498f495df` | v19, 2026-11-09 at `34a0330`; merged in #20 | the same |
| Figure S4 | `supp_figure_4.pdf` = `.ai` `f0efe371234b20bf08563c877834f265926ebbca04816098b97d87c63da872e1`; pages `544ef09c…`, `a23320ca…`, `cb160ee9…`, `49722ed7…` | v33, 2026-10-30 at `5526b2c` (#17) | the same |

- **#20 changed artwork, not data.** It drew the contour-key swatches and unified the AP labels. Between `4955410` and
  `b9e05d5` no file under `data/figure3_*` changed. The code changes that reach these pages are #20's
  `segmentation_labels.add_contour_key`, drawn by Figure 3 and the companion but not by S4 or the abstract, and one
  legend line in `figure_3.py`. At `4955410` the two pages were `eb30e3c9…` and `0ca94265…`.
- **The data files** at `b9e05d5`: `stack_scores.csv` `80877f71…`, `figure_3_cell_by_nuclei_expand_ap.csv`
  `81c19ce4…`, `figure_3_cell_by_nuclei_expand_depth_and_cnr.csv` `5d48b05e…`, `high_sections.npz` `82ec6c3a…`,
  `low_sections.npz` `5abae632…`, `metadata.json` `844f6abf…`, `alternative_models.json` `0b147d8a…`.
- **What moved against the PR #8 build** is in [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run):
  cell AP50 moves by less than 0.02 in every arm, and the reference counts are 7,151 (high) and 12,029 (low).

### Reruns on main and their results

- **The run of record: all 400 masks, workstation, main `defadd9e6`, 2026-10-29/30.** It is
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/`, run by the job runner `tools\run_case.sh` (archived in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish/` and
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish_v5/`). Every case read the pin in
  `paper_params/segmentation/` byte for byte and set only `seg_roi_extend_dim_edges=False` (384 cases), plus
  `seg_roi_enable=false` for the 16 F3-L-S14/S24 cases. All 400 ran on `defadd9e6`
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/pins_vs_republish.out`).
- **The published files still match it.** The 12 section sources in `metadata.json` (4 images, the 2 historical
  cpdino masks, 6 regenerated masks), the 12 S4 masks in `alternative_models.json` and the 400 masks
  `stack_scores.csv` scored all re-hash to their recorded sha256. The run's staged data
  (`republish_v5\fig3\stage\`) equals `data/` at `b9e05d5`, 21 of 21 files
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/figmain_hashes.out`).
- **Beaker regen chain `fig3_rep` (image v2.40.0, L40S, 2026-11-10/12).** The five GPU workloads ran the same job
  runner (`regen/routes/fig2_4.yaml`) and exited 0. Their 400 cases set the same rows as the run of record. Each
  machine builds its own TensorRT engines, so no `cell.tif` is byte-identical (0/400). Cell counts are equal in 322
  of 400 stacks and differ by at most 3, 91 cells in all over 157,112. Nuclei counts are equal in 316
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/beaker_vs_republish.out`, from the receipts only). Two
  things are still open. Both belong to the regen queue session, and this guide only records them
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`):
  - `fig3_rep_L_cpsam` and `fig3_rep_L_cpsam_v2` ran at the same time in one run folder, and each job's `SHA256SUMS`
    replaced the other's, so both failed their delivery check. Their masks reached VAST with the chain's last
    delivery, `fig3_rep_s5`, which passed its check.
  - The chain's CPU assembly (post `fig3`) gathered the 400 masks and scored 50 of 50 scenes. Then `assemble.py`
    crashed with exit 139 (a segmentation fault) before it wrote `change_report.csv`. It has not been re-run.
- **Beaker validation route `fig3_cpsam_raw` (`bfs batch`, one group).** It ran again on the v2.40.0 image on
  2026-11-09 and was delivered and checksum-verified. The queue ran no comparison for it. The 2026-10-31 run on
  the `df2b8ce56` image matched 11,288 of 11,289 cells (above).
- **Preprocessing.**
  - F3-L with the two paper pins ran on `df2b8ce56` on 2026-11-01, on the workstation and on Beaker (above).
  - With the recovered pins `F3-L_main.csv` and `F3-H_main.csv`, 3 scenes per cohort ran on `b93568b15` (the #857
    branch head, not an ancestor of main). Raw crop and black reference were byte-identical. Z-attenuation was
    voxel-identical for F3-L and byte-identical for F3-H
    ([`../regen_main/preprocessing/RESULTS.md`](../regen_main/preprocessing/RESULTS.md), §C).
  - The Beaker route `fig3_F3L_pre` (`F3-L_main.csv`, image v2.40.0) failed on 2026-11-10: every FSx restore of the
    256 GB ND2 failed. A retry needs about 436 GB free on `/data`.
  - Nothing was preprocessed on `1f79d49aa`.
- **Not regenerated on `1f79d49aa` itself.** No mask, table or page was made on that commit. The next table explains
  why the `defadd9e6` masks stand for it.

### Can a commit since `df2b8ce56` change these outputs?

`defadd9e6..df2b8ce56` changed no segmentation, preprocessing or tracking code. For the commits after it, the pins
were loaded through `bfs batch`'s first two steps on `1f79d49aa`
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/check_pins.out`). That showed:

- the registry has 43 new rows, none removed and no changed default;
- the 16 `four_columns.py` copies, the 3 `set_params.py` copies and the abstract's CSV load with every row as set;
- every enumerated value is valid;
- there were 0 failures.

| Commit | What it changes | Effect on the Figure 3 routes |
|---|---|---|
| #879 `983639877`, #882 `b1f202f0a` | Single-plane TIFF inputs; `seg_*_stitch_threshold` for 2D+stitched | None. Every pin is `3d_flows` on 3-D stacks. `_trt_in_channels` still gives 2 for cells and 1 for nuclei. |
| #873 `a591df14a` | RAM budgets capped at a container's memory limit | None. The budgets size the anchored-grid and out-of-core blocks, and the pins use the `cellpose` grid on single stacks of 0.5–0.9 GiB per channel. |
| #894 `978553873` | How TensorRT is imported (a 3.14t guard) | None on Python 3.13. `TRT_ENGINE_VERSION` is 5 at `defadd9e6`, `df2b8ce56` and `1f79d49aa`. |
| #900 `10021906b` | The z-attenuation debris clamp loses its occupancy floor | **It can change z-attenuation with the paper's three preprocessing pins.** They predate the clamp, so main fills `zatt_debris_mask`, `zatt_debris_clamp_fit_end` and `zatt_trust_crop_extent` with `True`. It cannot change `F3-L_main.csv` or `F3-H_main.csv`, which set the clamp off. Not measured. Segmentation reads frozen stage images, so no mask changes. |
| #902 `c19af91cd` | `selfcal_reference_tp` | None. It is blank by default, and these are single-timepoint stacks (F3-H uses `selfcal`). |
| #872 `fe77caf1f` | The CP3 denoise runs on the parent's physical GPU | It changes which device runs the denoise, not its arithmetic. The denoise is GPU arithmetic and was never bit-identical across runs (above). |
| #880 `b7631c8e3` | A crop box for headless TIFF inputs | None. The inputs are ND2 files. |
| #903, #893, #897 | Tracking, features, classification | None |

The Beaker image v2.40.0 was built at `f0dec5b6e`. No segmentation commit falls between `f0dec5b6e` and `1f79d49aa`.

### Route status

| Route | Tier | Status | Evidence and what to do |
|---|---|---|---|
| `bfs-figures figure-3`, `figure-3-montage`, `supp-figure-4` at figures main `b9e05d5` (`verification/tier1/build.sh` with `FIGREPO` at that commit; it compares with that checkout's own `figures/`) | 1 | valid_static | The inputs the provenance names equal `data/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig3_caax/verification/main_1f79d49aa/figmain_hashes.out`). Not rebuilt here, because a figure freeze is being decided and the S10 timing run needs the machine idle. |
| From a plain BFS run folder: figures #29 (open when checked; merged 2026-11-12 as `3cc50a8`) `scripts/stage_from_run.py <run> --figure figure_3`, then `scripts/rebuild_from_run.py <run>` | figure build | valid_static | `stage_fig3_from_run.py` reads 16 segmentation projects (two cohorts × four models × raw and restored), one preprocessing project per cohort, and S14/S24 as `scenes` rows. It also reads the historical cpdino reference at the `/mnt/f` path `metadata.json` records; both files match. Commit `9251b00` on #29 reports that the republish masks, laid out as BFS projects, rebuild all four pages byte-identically. That was not repeated here. |
| Republish job runner, workstation (the run of record) | 2 | fixed (command below; not run, GPU) | The archived `tools\cases.jsonl` names the pins under `D:\BFS_tracking_figure\paper_params\fig3\`, which is gone, so `run_case.sh` would stop. Use a copy of `cases.jsonl` that names this guide's pins. The runner asserts that its tree is at `defadd9e6`, so it runs there, not on `1f79d49aa`. |
| `bfs batch` segmentation (`four_columns.py` copies) | 2 | valid_static | All 16 copies load with every row as set on `1f79d49aa`. One group executed on the `df2b8ce56` image and again on v2.40.0 (above). |
| GUI Segment page with the same copies | 2 | valid_static | The same CSVs. No GUI session was run. |
| Beaker validation `fig3_cpsam_raw` | 2 | verified_on_main | On the `df2b8ce56` image, 11,288 of 11,289 cells matched. It ran again on v2.40.0 with no comparison. Both images differ from `1f79d49aa` only by segmentation commits that do not reach a 3d_flows run (previous table). |
| Beaker regen chain `fig3_rep_H`, `_L_cpsam`, `_L_cpsam_v2`, `_L_dino`, `_s5` | 2 | broken_open | The GPU work is done and close to the run of record (above). Still open: two delivery checks failed, and the assembly crashed with exit 139. A re-plan of `fig3_rep_H` would also fail, because its upload list names the 8 pins under the gone `D:\BFS_tracking_figure` (the same bytes are in `paper_params/segmentation/`). |
| Preprocessing, F3-L, the two paper pins (`bfs batch`, workstation and Beaker) | 2 | valid_static | Executed on `df2b8ce56` (2026-11-01). It does not reproduce the published z-attenuation, and #900 can change it again on `1f79d49aa`. |
| Preprocessing, F3-H nearest snapshot (`bfs batch`) | 2 | valid_static | CPU-checked only. Prefer `F3-H_main.csv` (next row): the snapshot is not the run's settings, and #900 applies to it. |
| Preprocessing, `F3-L_main.csv` and `F3-H_main.csv` (`../regen_main/preprocessing/regen_cohort.sh <F3-L\|F3-H> <new dir> all batch`, with `BFS_TREE` set to a main checkout, `PY` and `CP3` to the environments matching main, `/home/derekt/envs/bfs2-t114` and `bfs2-cp3-t114`) | 2 | valid_static | 3 scenes per cohort on `b93568b15`: raw, black reference and z-attenuation equal the published stacks byte for byte (F3-L z-attenuation voxel for voxel). #900 cannot act. Not run on main. The script's default tree is `roi-optout`, and §D's example path names another session's checkout; use this checkout's copy. |
| Beaker `fig3_F3L_pre` (`F3-L_main.csv`) | 2 | broken_open | It failed on the FSx restore of the 256 GB ND2. A retry needs about 436 GB free on `/data`. This is a regen queue item. |
| Beaker preprocessing for F3-H | 2 | not_available | No route is defined. |
| Masks to tables and sections: `republish_v5\fig3\assemble.sh` (CPU), or the #29 stager | 2 | valid_static | The run of record's staged tables and sections equal `data/` at `b9e05d5`, 21/21 files. |
| `verification/sections/reextract.py`, `verification/rescore/*.py` | 2 (checks) | valid_static | They re-derive the PR #8 data (2026-10-27). They were not run against figures main. |

**Running the republish runner today** (GPU; not run). The tree, environment, engines and inputs are those of the
run of record, and they all still exist:

```bash
F=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/tools; G=<BFS checkout>/reproducibility/fig3_caax
sed "s#$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig3/#$G/paper_params/segmentation/#" $F/cases.jsonl > <work>/cases.jsonl
cd /home/derekt/bfs_wt/main_v5     # BFS main defadd9e6; republish_case.py refuses another HEAD or edits under bfs2/
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 \
  /home/derekt/envs/bfs2-t114/bin/python $F/republish_case.py --case F3-H-S00__cpsam__restored \
  --cases <work>/cases.jsonl --out <new folder>    # --out: writes there, no DONE file
```

### What remains

- **No mask was made on `1f79d49aa`.** The case for the `defadd9e6` masks standing for main is the code reading
  above, not a run. A `bfs batch` run of all 16 groups on main, staged with the #29 stager, would close it.
- **The Beaker chain** needs its assembly re-run, and a decision on the two failed delivery checks. That belongs to
  the regen queue session.
- **`D:\BFS_tracking_figure` is gone.** The pins survive here. The 2-stack bitwise regen harness and its `REPORT.md`
  do not, and are not in the VAST archive index.
- **Tier 1 at `b9e05d5`** was not run here. Neither was `verification/run_it_yourself/check.sh` (`bfs tune
  analyze`) on `1f79d49aa`.
- **Preprocessing.** #900's effect on the paper pins is unmeasured. The recovered pins have run on 3 scenes on a
  branch commit only.
- **The figures-repo discrepancies** 2–5 are listed above. Fixing them is for the authors.
